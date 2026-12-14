"""
Phase 4 Training Pipeline: Goal-Conditioned History-TQC with RLPD & 3-Stage Curriculum
High-Fidelity 6-DOF Multirotor Autonomous Trajectory Control & Generalization

Pipeline:
  1. Collect 45 expert trajectories via Phase 2 ZEM/ZEV across nominal, random 3D, and disturbed starts (< 5s)
  2. Prefill sb3_contrib.TQC ReplayBuffer (RLPD) + lightweight BC Actor warm-start (< 2s)
  3. Parallel SubprocVecEnv training with 3-Stage Curriculum:
       - Stage 1 (0%  - 25%): Nominal random 3D landings + benchmark mission
       - Stage 2 (25% - 60%): Arbitrary v0 + multi-waypoint transit + moving landing pad
       - Stage 3 (60% - 100%): Mass +-20% + 3D OU wind gusts + mid-flight payload drop
  4. Periodic evaluation on Nominal Benchmark + Random 3D + Disturbed OOD Suite
  5. Save best model to models/tqc_best.zip and learning curve to results/rl_training_curve.png

Author: Sungcheol Ha (KAIST Flight Dynamics & GNC Research Project)
"""

import os
import sys
import time
import json
import argparse
import yaml
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import polyak_update
from sb3_contrib import TQC
from sb3_contrib.common.utils import quantile_huber_loss

from envs.drone_gym_env import DroneGymEnv
from utils.demo_collector import collect_zem_zev_demos, prefill_replay_buffer


def load_configs():
    with open(os.path.join(PROJECT_ROOT, "configs/drone_params.yaml"), "r") as f:
        drone_cfg = yaml.safe_load(f)
    with open(os.path.join(PROJECT_ROOT, "configs/mission_params.yaml"), "r") as f:
        mission_cfg = yaml.safe_load(f)
    return drone_cfg, mission_cfg


def make_env(drone_cfg: dict, mission_cfg: dict, seed: int, stage: int = 1):
    def _init():
        env = DroneGymEnv(
            drone_cfg=drone_cfg,
            mission_cfg=mission_cfg,
            curriculum_stage=stage,
            history_len=5,
            enable_domain_rand=(stage >= 3),
            fixed_mission=False,
            use_cbf=False
        )
        env.reset(seed=seed)
        return env
    return _init


def bc_warmstart_actor(
    model: TQC,
    transitions: list,
    n_steps: int = 250,
    batch_size: int = 256,
    lr: float = 1e-3
) -> float:
    """
    Lightweight Behavioral Cloning warm-start on TQC Actor mean head using prior ZEM/ZEV demos.
    Preserves stochastic log_std for healthy online TQC exploration while eliminating early crashes.
    """
    if not transitions:
        return 0.0

    obs_all = np.stack([tr['obs'] for tr in transitions], axis=0).astype(np.float32)
    act_all = np.stack([tr['action'] for tr in transitions], axis=0).astype(np.float32)
    n_samples = len(obs_all)

    device = model.device
    actor = model.actor
    optimizer = torch.optim.Adam(
        list(actor.latent_pi.parameters()) + list(actor.mu.parameters()),
        lr=lr
    )
    rng = np.random.default_rng(42)

    actor.train()
    last_loss = 0.0
    for _ in range(n_steps):
        idx = rng.integers(0, n_samples, size=min(batch_size, n_samples))
        obs_t = torch.as_tensor(obs_all[idx], device=device)
        act_t = torch.as_tensor(act_all[idx], device=device)

        mean_actions, _, _ = actor.get_action_dist_params(obs_t)
        pred_actions = torch.tanh(mean_actions)
        loss = F.mse_loss(pred_actions, act_t)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        optimizer.step()
        last_loss = float(loss.item())

    return last_loss


def critic_warmstart(
    model: TQC,
    n_steps: int = 400,
    batch_size: int = 256
) -> float:
    """
    Offline Critic-only TD pre-training on prefilled ReplayBuffer while holding BC Actor frozen.
    Prevents the classic Offline-to-Online Critic Cold-Start Shock where untrained random Q-values
    corrupt the BC-initialized Actor during the first 10k online steps.
    """
    if model.replay_buffer.size() < batch_size:
        return 0.0

    last_loss = 0.0
    n_target_quantiles = model.critic.quantiles_total - model.top_quantiles_to_drop_per_net * model.critic.n_critics

    for _ in range(n_steps):
        replay_data = model.replay_buffer.sample(batch_size)
        with torch.no_grad():
            next_actions, next_log_prob = model.actor.action_log_prob(replay_data.next_observations)
            next_quantiles = model.critic_target(replay_data.next_observations, next_actions)
            next_quantiles, _ = torch.sort(next_quantiles.reshape(batch_size, -1))
            next_quantiles = next_quantiles[:, :n_target_quantiles]
            ent_coef = torch.exp(model.log_ent_coef.detach()) if model.ent_coef_optimizer is not None else model.ent_coef_tensor
            target_quantiles = next_quantiles - ent_coef * next_log_prob.reshape(-1, 1)
            target_quantiles = replay_data.rewards + (1 - replay_data.dones) * model.gamma * target_quantiles
            target_quantiles.unsqueeze_(dim=1)

        current_quantiles = model.critic(replay_data.observations, replay_data.actions)
        critic_loss = quantile_huber_loss(current_quantiles, target_quantiles, sum_over_quantiles=False)

        model.critic.optimizer.zero_grad()
        critic_loss.backward()
        model.critic.optimizer.step()
        polyak_update(model.critic.parameters(), model.critic_target.parameters(), model.tau)
        last_loss = float(critic_loss.item())

    return last_loss


def evaluate_policy_suite(model: TQC, drone_cfg: dict, mission_cfg: dict) -> dict:
    """
    Evaluates the current TQC policy across:
      1. Nominal benchmark mission (-10, 0, 10) -> (0, 0, 0)
      2. 6 Random 3D OOD landings
      3. 4 Disturbed landings (mass +-15%, wind 12 N)
    """
    env = DroneGymEnv(
        drone_cfg=drone_cfg,
        mission_cfg=mission_cfg,
        curriculum_stage=1,
        history_len=5,
        fixed_mission=False,
        use_cbf=False
    )

    def _run_one(options: dict, seed: int):
        obs, _ = env.reset(seed=seed, options=options)
        total_r = 0.0
        steps = 0
        info = {}
        for _ in range(env.max_steps):
            act, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(act)
            total_r += r
            steps += 1
            if term or trunc:
                break
        return {
            'success': bool(info.get('is_success', False)),
            'crash': bool(info.get('is_crash', False)),
            'pos_error': float(info.get('pos_error', 99.0)),
            'vel_error': float(info.get('vel_error', 99.0)),
            'flight_time': steps * env.dt_ctrl,
            'reward': float(total_r)
        }

    # 1. Standard Benchmark Mission
    nom = _run_one({
        'start_pos': [-10.0, 0.0, 10.0],
        'start_vel': [0.0, 0.0, 0.0],
        'target_pos': [0.0, 0.0, 0.0],
        'is_landing': True
    }, seed=1000)

    # 2. 6 Fixed-Seed Random 3D OOD Landings
    ood_cases = [
        {'start_pos': [8.0, 6.0, 9.0], 'start_vel': [0.0, 0.0, 0.0], 'target_pos': [0.0, 0.0, 0.0], 'is_landing': True},
        {'start_pos': [-6.0, -8.0, 7.0], 'start_vel': [1.0, 0.5, 0.0], 'target_pos': [1.0, -1.0, 0.0], 'is_landing': True},
        {'start_pos': [5.0, -5.0, 11.0], 'start_vel': [-1.0, 1.0, -0.5], 'target_pos': [-1.0, 2.0, 0.0], 'is_landing': True},
        {'start_pos': [0.0, 10.0, 6.0], 'start_vel': [0.5, -1.0, 0.0], 'target_pos': [0.0, 0.0, 0.0], 'is_landing': True},
        {'start_pos': [-4.0, 3.0, 4.0], 'start_vel': [0.0, 0.0, 0.0], 'target_pos': [2.0, -2.0, 0.0], 'is_landing': True},
        {'start_pos': [-9.0, 4.0, 8.0], 'start_vel': [0.0, 0.0, 0.0], 'target_pos': [0.0, 0.0, 0.0], 'is_landing': True},
    ]
    ood_res = [_run_one(c, seed=2000 + i) for i, c in enumerate(ood_cases)]

    # 3. 4 Disturbed (Mass + Wind) Landings
    dr_cases = [
        {'start_pos': [-10.0, 0.0, 10.0], 'target_pos': [0.0, 0.0, 0.0], 'mass': 36.0, 'wind_mean': [12.0, -8.0, 0.0], 'wind_sigma': 3.0, 'is_landing': True},
        {'start_pos': [-10.0, 0.0, 10.0], 'target_pos': [0.0, 0.0, 0.0], 'mass': 26.0, 'wind_mean': [-12.0, 10.0, 3.0], 'wind_sigma': 3.0, 'is_landing': True},
        {'start_pos': [7.0, -7.0, 9.0], 'target_pos': [0.0, 0.0, 0.0], 'mass': 35.0, 'wind_mean': [10.0, 10.0, -2.0], 'wind_sigma': 4.0, 'is_landing': True},
        {'start_pos': [-8.0, 5.0, 8.0], 'target_pos': [0.0, 0.0, 0.0], 'mass': 27.0, 'wind_mean': [-10.0, -10.0, 2.0], 'wind_sigma': 4.0, 'is_landing': True},
    ]
    dr_res = [_run_one(c, seed=3000 + i) for i, c in enumerate(dr_cases)]

    # 4. Multi-Waypoint + Moving Pad Generalization Probes
    mw_probe = _run_one({
        'start_pos': [-10.0, 0.0, 10.0],
        'start_vel': [0.0, 0.0, 0.0],
        'waypoints': [([-4.0, 4.0, 6.0], False), ([0.0, 0.0, 0.0], True)]
    }, seed=4000)
    mv_probe = _run_one({
        'start_pos': [-8.0, -3.0, 9.0],
        'start_vel': [0.0, 0.0, 0.0],
        'target_pos': [0.0, 0.0, 0.0],
        'target_vel': [0.7, 0.3, 0.0],
        'is_landing': True
    }, seed=4001)

    ood_succ = 100.0 * sum(r['success'] for r in ood_res) / len(ood_res)
    dr_succ = 100.0 * sum(r['success'] for r in dr_res) / len(dr_res)
    gen_bonus = (40.0 if mw_probe['success'] else 0.0) + (40.0 if mv_probe['success'] else 0.0)
    mean_err = float(np.mean([nom['pos_error']] + [r['pos_error'] for r in ood_res + dr_res]))
    mean_rew = float(np.mean([nom['reward']] + [r['reward'] for r in ood_res + dr_res]))

    # Composite selection score prioritizing Nominal + OOD + Wind/Mass DR + Multi-Mission
    score = (
        (100.0 if nom['success'] else 0.0)
        + 0.7 * ood_succ
        + 1.5 * dr_succ
        + gen_bonus
        - 20.0 * min(mean_err, 5.0)
        + (max(0.0, 10.0 - nom['flight_time']) * 2.0 if nom['success'] else 0.0)
    )

    return {
        'nominal': nom,
        'ood_success_pct': ood_succ,
        'dr_success_pct': dr_succ,
        'mw_success': mw_probe['success'],
        'mv_success': mv_probe['success'],
        'mean_pos_error': mean_err,
        'mean_reward': mean_rew,
        'composite_score': float(score)
    }


class CurriculumEvalCallback(BaseCallback):
    """
    Manages 3-stage curriculum transitions, periodic suite evaluations,
    best model checkpointing, and training telemetry logging.
    """

    def __init__(
        self,
        drone_cfg: dict,
        mission_cfg: dict,
        total_timesteps: int,
        eval_freq: int,
        save_dir: str,
        verbose: int = 1
    ):
        super().__init__(verbose)
        self.drone_cfg = drone_cfg
        self.mission_cfg = mission_cfg
        self.total_timesteps = total_timesteps
        self.eval_freq = eval_freq
        self.save_dir = save_dir
        self.stage2_min_step = int(0.25 * total_timesteps)
        self.stage2_max_step = int(0.45 * total_timesteps)
        self.stage3_min_step = int(0.55 * total_timesteps)
        self.stage3_max_step = int(0.70 * total_timesteps)
        self.current_stage = 1
        self.last_eval_step = 0
        self.best_score = -1e9
        self.history = []
        self.t_start = time.time()

    def _on_step(self) -> bool:
        steps = self.num_timesteps

        # Periodic evaluation + Performance-Gated Curriculum Promotion
        if steps - self.last_eval_step >= self.eval_freq or steps >= self.total_timesteps:
            self.last_eval_step = steps
            ev = evaluate_policy_suite(self.model, self.drone_cfg, self.mission_cfg)
            elapsed = time.time() - self.t_start
            nom = ev['nominal']

            record = {
                'timesteps': int(steps),
                'elapsed_s': round(elapsed, 1),
                'stage': self.current_stage,
                'nom_success': nom['success'],
                'nom_time': round(nom['flight_time'], 3),
                'nom_err': round(nom['pos_error'], 4),
                'nom_vel': round(nom['vel_error'], 4),
                'ood_success_pct': round(ev['ood_success_pct'], 1),
                'dr_success_pct': round(ev['dr_success_pct'], 1),
                'mean_reward': round(ev['mean_reward'], 2),
                'composite_score': round(ev['composite_score'], 2)
            }
            self.history.append(record)

            tag = ""
            if ev['composite_score'] > self.best_score:
                self.best_score = ev['composite_score']
                best_path = os.path.join(self.save_dir, "tqc_best.zip")
                self.model.save(best_path)
                tag = " [NEW BEST SAVED]"

            print(
                f"[Eval {steps:7d}/{self.total_timesteps} | Stg {self.current_stage} | {elapsed:5.0f}s] "
                f"Nom: {'PASS' if nom['success'] else 'FAIL'} "
                f"(T={nom['flight_time']:.2f}s, err={nom['pos_error']:.3f}m, v={nom['vel_error']:.3f}m/s) | "
                f"OOD:{ev['ood_success_pct']:5.1f}% | DR:{ev['dr_success_pct']:5.1f}% | "
                f"MW:{'Y' if ev['mw_success'] else 'N'} MV:{'Y' if ev['mv_success'] else 'N'} | "
                f"Score:{ev['composite_score']:6.1f}{tag}",
                flush=True
            )

            # Performance-gated promotion (promotes early when Stage mastered, or at fallback step)
            if self.current_stage == 1 and (
                (steps >= self.stage2_min_step and nom['success'] and ev['ood_success_pct'] >= 50.0)
                or steps >= self.stage2_max_step
            ):
                self.current_stage = 2
                self.training_env.env_method("set_curriculum_stage", 2)
                print(f"[Curriculum] >>> Promoted to STAGE 2 (Multi-Waypoint / Moving Pad / Random v0) at {steps:,} steps", flush=True)
            elif self.current_stage == 2 and (
                (steps >= self.stage3_min_step and nom['success'] and ev['ood_success_pct'] >= 65.0)
                or steps >= self.stage3_max_step
            ):
                self.current_stage = 3
                self.training_env.env_method("set_curriculum_stage", 3)
                print(f"[Curriculum] >>> Promoted to STAGE 3 (Full Domain Randomization: Mass +-20% & 3D OU Wind) at {steps:,} steps", flush=True)
        return True


def plot_learning_curve(history: list, out_path: str) -> None:
    if not history:
        return
    steps = [h['timesteps'] / 1000.0 for h in history]
    ood_s = [h['ood_success_pct'] for h in history]
    dr_s = [h['dr_success_pct'] for h in history]
    nom_err = [min(h['nom_err'], 2.0) for h in history]
    rew = [h['mean_reward'] for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].plot(steps, rew, 'b-o', linewidth=2, markersize=4)
    axes[0].set_title("Mean Evaluation Return (Suite)")
    axes[0].set_xlabel("Timesteps (x1,000)")
    axes[0].set_ylabel("Episode Reward")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(steps, ood_s, 'g-o', linewidth=2, markersize=4, label="Random 3D OOD (%)")
    axes[1].plot(steps, dr_s, 'r-s', linewidth=2, markersize=4, label="Wind+Mass DR (%)")
    axes[1].set_title("Generalization & Robustness Success Rate")
    axes[1].set_xlabel("Timesteps (x1,000)")
    axes[1].set_ylabel("Success Rate [%]")
    axes[1].set_ylim(-5, 105)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(steps, nom_err, 'm-^', linewidth=2, markersize=4, label="Nominal Pos Error")
    axes[2].axhline(0.05, color='k', linestyle='--', label="0.05 m Tolerance")
    axes[2].set_title("Nominal Mission Landing Error")
    axes[2].set_xlabel("Timesteps (x1,000)")
    axes[2].set_ylabel("Final Position Error [m]")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description="Train Phase 4 Goal-Conditioned History-TQC")
    parser.add_argument("--timesteps", type=int, default=180_000, help="Total environment timesteps")
    parser.add_argument("--n-envs", type=int, default=4, help="Number of parallel environments")
    parser.add_argument("--eval-freq", type=int, default=15_000, help="Evaluation frequency in total steps")
    parser.add_argument("--demo-episodes", type=int, default=50, help="Number of RLPD ZEM/ZEV demo episodes")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    drone_cfg, mission_cfg = load_configs()
    models_dir = os.path.join(PROJECT_ROOT, "models")
    results_dir = os.path.join(PROJECT_ROOT, "results")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    print("=" * 78)
    print(">>> Phase 4 Training: Goal-Conditioned History-TQC (RLPD + 3-Stage Curriculum)")
    print("=" * 78)
    print(f"Total Timesteps:  {args.timesteps:,} | Parallel Envs: {args.n_envs} | Seed: {args.seed}")
    print(f"Hardware:         CPU (arm64, torch threads={torch.get_num_threads()})")

    # 1. Create parallel vectorized environments
    if args.n_envs > 1:
        vec_env = SubprocVecEnv([
            make_env(drone_cfg, mission_cfg, seed=args.seed + i, stage=1)
            for i in range(args.n_envs)
        ])
    else:
        vec_env = DummyVecEnv([make_env(drone_cfg, mission_cfg, seed=args.seed, stage=1)])

    # 2. Instantiate TQC (Distributional Quantile Critics)
    model = TQC(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=3e-4,
        buffer_size=300_000,
        learning_starts=0,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=(1, "step"),
        gradient_steps=1,
        top_quantiles_to_drop_per_net=2,
        ent_coef="auto",
        policy_kwargs=dict(
            net_arch=[256, 256],
            n_critics=2,
            n_quantiles=25
        ),
        seed=args.seed,
        device="cpu",
        verbose=0
    )

    # 3. RLPD: Collect Phase 2 ZEM/ZEV expert demos & prefill ReplayBuffer
    t0 = time.time()
    print(f"\n[RLPD] Collecting {args.demo_episodes} ZEM/ZEV expert trajectories across 3D space...", flush=True)
    demos, demo_stats = collect_zem_zev_demos(
        drone_cfg, mission_cfg,
        n_episodes=args.demo_episodes,
        seed=args.seed,
        include_nominal_count=8,
        include_disturbed_count=10
    )
    added = prefill_replay_buffer(model, demos)
    bc_loss = bc_warmstart_actor(model, demos, n_steps=300, batch_size=256, lr=1e-3)
    critic_loss = critic_warmstart(model, n_steps=400, batch_size=256)
    print(
        f"[RLPD] Ready in {time.time() - t0:.1f}s: "
        f"{demo_stats['successful_episodes']}/{demo_stats['requested_episodes']} successful eps, "
        f"{added:,} transitions prefilled | BC MSE={bc_loss:.5f} | Critic Pretrain Loss={critic_loss:.3f}",
        flush=True
    )

    # Baseline evaluation right after RLPD + BC warm-start (Step 0)
    ev0 = evaluate_policy_suite(model, drone_cfg, mission_cfg)
    nom0 = ev0['nominal']
    print(
        f"[Eval       0/{args.timesteps} | Pre-RL ] "
        f"Nom: {'PASS' if nom0['success'] else 'FAIL'} "
        f"(T={nom0['flight_time']:.2f}s, err={nom0['pos_error']:.3f}m, v={nom0['vel_error']:.3f}m/s) | "
        f"OOD: {ev0['ood_success_pct']:5.1f}% | DR: {ev0['dr_success_pct']:5.1f}% | Score: {ev0['composite_score']:6.1f}",
        flush=True
    )

    # 4. Run 3-Stage Curriculum Online TQC Training
    callback = CurriculumEvalCallback(
        drone_cfg=drone_cfg,
        mission_cfg=mission_cfg,
        total_timesteps=args.timesteps,
        eval_freq=args.eval_freq,
        save_dir=models_dir
    )
    # Seed callback best score with initial evaluation
    callback.best_score = ev0['composite_score']
    model.save(os.path.join(models_dir, "tqc_best.zip"))

    print("\n[Train] Starting online TQC training...\n", flush=True)
    model.learn(total_timesteps=args.timesteps, callback=callback, progress_bar=False)

    final_path = os.path.join(models_dir, "tqc_final.zip")
    model.save(final_path)
    vec_env.close()

    # Save history & curve
    hist_path = os.path.join(results_dir, "rl_training_history.json")
    with open(hist_path, "w") as f:
        json.dump(callback.history, f, indent=2)
    curve_path = os.path.join(results_dir, "rl_training_curve.png")
    plot_learning_curve(callback.history, curve_path)

    print("\n" + "=" * 78)
    print(f"[DONE] Phase 4 TQC training completed! Best composite score: {callback.best_score:.1f}")
    print(f"  - Best model:     {os.path.join(models_dir, 'tqc_best.zip')}")
    print(f"  - Final model:    {final_path}")
    print(f"  - Learning curve: {curve_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()
