"""
RLPD (Reinforcement Learning with Prior Data) Expert Demo Collector
Generates high-quality 6-DOF trajectory transitions using Phase 2 ZEM/ZEV + SE(3)
and injects them directly into TQC/SAC ReplayBuffer to eliminate early random exploration.

Author: Sungcheol Ha (KAIST Flight Dynamics & GNC Research Project)
"""

from typing import List, Dict, Any, Tuple
import numpy as np

from envs.drone_gym_env import DroneGymEnv
from controllers.zem_zev_controller import ZEMZEVController


def collect_zem_zev_demos(
    drone_cfg: dict,
    mission_cfg: dict,
    n_episodes: int = 40,
    seed: int = 42,
    include_nominal_count: int = 8,
    include_disturbed_count: int = 8
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Collects expert (obs, next_obs, action, reward, done, info) transitions
    across nominal, random 3D, and mildly disturbed landing episodes using Phase 2 ZEM/ZEV.
    """
    env = DroneGymEnv(
        drone_cfg=drone_cfg,
        mission_cfg=mission_cfg,
        curriculum_stage=1,
        history_len=5,
        enable_domain_rand=False,
        fixed_mission=False,
        use_cbf=False
    )
    expert = ZEMZEVController(drone_cfg=drone_cfg, mission_cfg=mission_cfg)
    rng = np.random.default_rng(seed)

    transitions: List[Dict[str, Any]] = []
    success_count = 0

    for ep in range(n_episodes):
        # Mix nominal benchmark, random 3D landings, and mild-wind/mass variations
        if ep < include_nominal_count:
            options = {
                'start_pos': np.array([-10.0, 0.0, 10.0], dtype=np.float64),
                'start_vel': np.zeros(3, dtype=np.float64),
                'target_pos': np.zeros(3, dtype=np.float64),
                'is_landing': True
            }
        else:
            r_xy = float(rng.uniform(1.0, 12.0))
            z0 = float(rng.uniform(1.5, 11.5))
            theta = float(rng.uniform(-np.pi, np.pi))
            tx = float(rng.uniform(-3.0, 3.0))
            ty = float(rng.uniform(-3.0, 3.0))
            start_pos = np.array([tx + r_xy * np.cos(theta), ty + r_xy * np.sin(theta), z0], dtype=np.float64)
            target_pos = np.array([tx, ty, 0.0], dtype=np.float64)
            options = {
                'start_pos': start_pos,
                'start_vel': np.zeros(3, dtype=np.float64),
                'target_pos': target_pos,
                'is_landing': True
            }
            if ep >= n_episodes - include_disturbed_count:
                options['mass'] = 31.0 * float(rng.uniform(0.90, 1.10))
                options['wind_mean'] = rng.uniform(-6.0, 6.0, size=3)
                options['wind_sigma'] = 2.0

        obs, _ = env.reset(seed=int(seed + ep), options=options)
        expert.reset()
        expert.target_pos = env.target_pos.copy()

        ep_transitions: List[Dict[str, Any]] = []
        t = 0.0
        dt = env.dt_ctrl
        ep_success = False

        for _ in range(env.max_steps):
            state = env.sim.get_state_dict()
            ctrl_out = expert.compute_control(state, t=t, dt=dt)
            a_cmd = ctrl_out['a_cmd']
            act = env.inverse_accel_to_action(a_cmd)

            next_obs, reward, terminated, truncated, info = env.step(act)
            ep_transitions.append({
                'obs': obs.copy(),
                'next_obs': next_obs.copy(),
                'action': act.copy(),
                'reward': float(reward),
                'done': bool(terminated),
                'info': {'TimeLimit.truncated': bool(truncated)}
            })

            obs = next_obs
            t += dt
            if terminated or truncated:
                ep_success = bool(info.get('is_success', False))
                break

        # Only keep successful expert trajectories in prior replay buffer
        if ep_success:
            success_count += 1
            transitions.extend(ep_transitions)

    stats = {
        'requested_episodes': n_episodes,
        'successful_episodes': success_count,
        'total_transitions': len(transitions)
    }
    return transitions, stats


def prefill_replay_buffer(model: Any, transitions: List[Dict[str, Any]]) -> int:
    """
    Injects collected transitions into a Stable-Baselines3 / sb3-contrib ReplayBuffer,
    properly handling arbitrary vectorized n_envs >= 1.
    """
    if not transitions:
        return 0

    buf = model.replay_buffer
    n_envs = buf.n_envs
    n_usable = (len(transitions) // n_envs) * n_envs
    if n_usable == 0:
        return 0

    for i in range(0, n_usable, n_envs):
        chunk = transitions[i:i + n_envs]
        obs_b = np.stack([tr['obs'] for tr in chunk], axis=0)
        next_obs_b = np.stack([tr['next_obs'] for tr in chunk], axis=0)
        act_b = np.stack([tr['action'] for tr in chunk], axis=0)
        rew_b = np.array([tr['reward'] for tr in chunk], dtype=np.float32)
        done_b = np.array([tr['done'] for tr in chunk], dtype=np.float32)
        infos_b = [tr['info'] for tr in chunk]
        buf.add(obs_b, next_obs_b, act_b, rew_b, done_b, infos_b)

    return n_usable
