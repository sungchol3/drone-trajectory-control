"""
Phase 4 Evaluation: Goal-Conditioned History-TQC & SE(3) Flight Simulation
Comprehensive 4-Way Benchmark (PID vs ZEM/ZEV vs NMPC vs TQC) + OOD Generalization & Robustness Suite

Benchmarks:
  1. Nominal 4-Way Benchmark: (-10, 0, 10) -> (0, 0, 0) under identical mission_params.yaml criteria
  2. OOD Generalization Suite:
       - (A) 20 Unseen Random 3D Starting Points & Targets
       - (B) Multi-Waypoint Aerial Transit + Final Precision Landing
       - (C) Moving Landing Pad Tracking & Touchdown (v_pad != 0)
       - (D) Head-to-Head Disturbance Robustness (ZEM/ZEV vs NMPC vs History-TQC under Mass +-18% + 3D Wind)
  3. Automatic 3D Trajectory Plots, Telemetry Plots, and MP4 Video Export (--animate supported)

Author: Sungcheol Ha (KAIST Flight Dynamics & GNC Research Project)
"""

import os
import sys
import argparse
import yaml
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from envs.quadrotor_dynamics import Quadrotor6DOF
from controllers.rl_controller import RLFlightController
from controllers.zem_zev_controller import ZEMZEVController
from controllers.nmpc_controller import NMPCController
from utils.metrics import calculate_flight_metrics
from utils.visualization import plot_3d_trajectory, plot_flight_telemetry
from utils.animation import create_flight_animation


def load_configs():
    with open(os.path.join(PROJECT_ROOT, "configs/drone_params.yaml"), "r") as f:
        drone_cfg = yaml.safe_load(f)
    with open(os.path.join(PROJECT_ROOT, "configs/mission_params.yaml"), "r") as f:
        mission_cfg = yaml.safe_load(f)
    return drone_cfg, mission_cfg


def simulate_episode(
    controller,
    drone_cfg: dict,
    mission_cfg: dict,
    start_pos: np.ndarray,
    start_vel: np.ndarray,
    target_pos: np.ndarray,
    target_vel: np.ndarray = None,
    mass_override: float = None,
    wind_mean: np.ndarray = None,
    wind_sigma: float = 0.0,
    seed: int = 0
):
    """Runs a single closed-loop 6-DOF episode with any BaseController."""
    env = Quadrotor6DOF(drone_cfg)
    if mass_override is not None:
        env.set_physical_params(mass=mass_override)

    dt_sim = float(mission_cfg['timing']['dt_sim'])
    dt_ctrl = float(mission_cfg['timing']['dt_ctrl'])
    max_time = float(mission_cfg['timing']['max_time'])
    substeps = max(int(round(dt_ctrl / dt_sim)), 1)
    pos_tol = float(mission_cfg['landing_criteria']['pos_tolerance'])
    vel_tol = float(mission_cfg['landing_criteria']['vel_tolerance'])

    targ_p = np.asarray(target_pos, dtype=np.float64).copy()
    targ_v = np.zeros(3, dtype=np.float64) if target_vel is None else np.asarray(target_vel, dtype=np.float64).copy()
    w_mean = np.zeros(3, dtype=np.float64) if wind_mean is None else np.asarray(wind_mean, dtype=np.float64).copy()
    w_gust = np.zeros(3, dtype=np.float64)
    rng = np.random.default_rng(seed)

    state = env.reset(init_pos=start_pos, init_vel=start_vel)
    controller.reset()
    if hasattr(controller, "set_target"):
        controller.set_target(targ_p, targ_v, is_landing=True)
    elif hasattr(controller, "target_pos"):
        controller.target_pos = targ_p.copy()

    history = {
        'time': [], 'pos': [], 'vel': [], 'quat': [], 'euler': [],
        'omega': [], 'thrust': [], 'torque': [], 'phase': [], 'target_pos': []
    }

    t = 0.0
    success = False
    crashed = False
    v_last = state['v'].copy()
    control_out = controller.compute_control(state, t=t, dt=dt_ctrl)

    while t < max_time:
        euler = env.get_euler_angles()
        history['time'].append(t)
        history['pos'].append(state['p'].copy())
        history['vel'].append(state['v'].copy())
        history['quat'].append(state['q'].copy())
        history['euler'].append(euler.copy())
        history['omega'].append(state['omega'].copy())
        history['thrust'].append(control_out['thrust'])
        history['torque'].append(control_out['torque'].copy())
        history['phase'].append(control_out.get('phase', 1))
        history['target_pos'].append(targ_p.copy())

        p = state['p']
        v = state['v']
        dist = float(np.linalg.norm(p - targ_p))
        vel_err = float(np.linalg.norm(v - targ_v))

        # Common precision soft touchdown check
        if p[2] <= pos_tol and dist <= pos_tol and vel_err <= vel_tol:
            success = True
            break

        # Update wind & moving target
        if wind_sigma > 0.0:
            decay = np.exp(-dt_ctrl / 1.5)
            w_gust = decay * w_gust + wind_sigma * np.sqrt(1.0 - decay * decay) * rng.standard_normal(3)
        f_wind = np.clip(w_mean + w_gust, -30.0, 30.0) if (np.any(w_mean != 0.0) or wind_sigma > 0.0) else None

        if np.any(targ_v != 0.0):
            targ_p = targ_p + targ_v * dt_ctrl
            if hasattr(controller, "set_target"):
                controller.set_target(targ_p, targ_v, is_landing=True)
            elif hasattr(controller, "target_pos"):
                controller.target_pos = targ_p.copy()

        control_out = controller.compute_control(state, t=t, dt=dt_ctrl)

        sim_done = False
        for _ in range(substeps):
            v_last = state['v'].copy()
            state, sim_done, _ = env.step(control_out['u_raw'], dt=dt_sim, external_force=f_wind)
            if sim_done:
                break

        t += dt_ctrl
        if sim_done:
            dist_g = float(np.linalg.norm(state['p'] - targ_p))
            vel_g = float(np.linalg.norm(v_last - targ_v))
            if dist_g <= pos_tol and vel_g <= vel_tol:
                success = True
            else:
                crashed = True
            # Record terminal ground frame
            history['time'].append(t)
            history['pos'].append(state['p'].copy())
            history['vel'].append(v_last.copy())
            history['quat'].append(state['q'].copy())
            history['euler'].append(env.get_euler_angles().copy())
            history['omega'].append(state['omega'].copy())
            history['thrust'].append(control_out['thrust'])
            history['torque'].append(control_out['torque'].copy())
            history['phase'].append(2)
            history['target_pos'].append(targ_p.copy())
            break

    for k in history:
        history[k] = np.array(history[k])

    final_err = float(np.linalg.norm(history['pos'][-1] - history['target_pos'][-1]))
    final_vel = float(np.linalg.norm(history['vel'][-1] - targ_v))
    return {
        'success': success,
        'crashed': crashed,
        'flight_time': float(history['time'][-1]),
        'pos_error': final_err,
        'vel_error': final_vel,
        'touchdown_vz': float(history['vel'][-1, 2]),
        'min_altitude': float(np.min(history['pos'][:, 2])),
        'history': history
    }


def run_multi_waypoint_test(controller: RLFlightController, drone_cfg: dict, mission_cfg: dict, save_path: str):
    """Tests zero-shot multi-waypoint aerial transit + precision landing."""
    env = Quadrotor6DOF(drone_cfg)
    dt_sim = float(mission_cfg['timing']['dt_sim'])
    dt_ctrl = float(mission_cfg['timing']['dt_ctrl'])
    substeps = max(int(round(dt_ctrl / dt_sim)), 1)
    pos_tol = float(mission_cfg['landing_criteria']['pos_tolerance'])
    vel_tol = float(mission_cfg['landing_criteria']['vel_tolerance'])

    waypoints = [
        (np.array([-4.0, 4.0, 6.0]), False),
        (np.array([3.0, -3.0, 4.0]), False),
        (np.array([0.0, 0.0, 0.0]), True)
    ]
    start_pos = np.array([-10.0, 0.0, 10.0])
    state = env.reset(init_pos=start_pos, init_vel=np.zeros(3))
    controller.reset()

    wp_idx = 0
    targ_p, is_land = waypoints[wp_idx]
    controller.set_target(targ_p, np.zeros(3), is_landing=is_land)

    pos_log = [state['p'].copy()]
    t = 0.0
    passed_wps = 0
    landed = False
    v_last = np.zeros(3)

    while t < 30.0:
        p = state['p']
        v = state['v']
        dist = float(np.linalg.norm(p - targ_p))

        if not is_land and dist <= 0.35:
            passed_wps += 1
            wp_idx += 1
            targ_p, is_land = waypoints[wp_idx]
            controller.set_target(targ_p, np.zeros(3), is_landing=is_land)
        elif is_land and p[2] <= pos_tol and dist <= pos_tol and np.linalg.norm(v) <= vel_tol:
            landed = True
            break

        ctrl_out = controller.compute_control(state, t=t, dt=dt_ctrl)
        done = False
        for _ in range(substeps):
            v_last = state['v'].copy()
            state, done, _ = env.step(ctrl_out['u_raw'], dt=dt_sim)
            if done:
                break
        pos_log.append(state['p'].copy())
        t += dt_ctrl
        if done:
            if is_land and np.linalg.norm(state['p'] - targ_p) <= pos_tol and np.linalg.norm(v_last) <= vel_tol:
                landed = True
            break

    pos_arr = np.array(pos_log)
    # Save 3D multi-waypoint visualization
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(pos_arr[:, 0], pos_arr[:, 1], pos_arr[:, 2], 'b-', linewidth=2.2, label='TQC Trajectory')
    ax.scatter(*start_pos, color='g', s=80, marker='^', label='Start (-10, 0, 10)')
    for i, (wp, ld) in enumerate(waypoints):
        if not ld:
            wp_lbl = tuple(int(round(x)) for x in wp)
            ax.scatter(*wp, color='orange', s=90, marker='o', label=f'Waypoint {i+1} {wp_lbl}')
        else:
            ax.scatter(*wp, color='r', s=110, marker='*', label='Final Pad (0, 0, 0)')
    ax.set_xlabel('East X [m]')
    ax.set_ylabel('North Y [m]')
    ax.set_zlabel('Altitude Z [m]')
    ax.set_title(f'Phase 4 TQC Zero-Shot Multi-Waypoint + Landing (Time={t:.2f}s, Success={landed})')
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)

    return {
        'passed_wps': passed_wps,
        'total_aerial_wps': len(waypoints) - 1,
        'landed': landed,
        'flight_time': t,
        'final_error': float(np.linalg.norm(pos_arr[-1] - waypoints[-1][0]))
    }


def run_rl_evaluation(
    model_path: str,
    use_cbf: bool = True,
    animate: bool = False,
    no_anim: bool = False,
    skip_ood: bool = False,
    speed: float = 1.0,
    fps: int = 30
):
    drone_cfg, mission_cfg = load_configs()
    results_dir = os.path.join(PROJECT_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)

    print("\n" + "=" * 96)
    print(">>> Phase 4: Goal-Conditioned History-TQC + SE(3) Evaluation & 4-Way Benchmark")
    print("=" * 96)
    print(f"Model Checkpoint: {model_path} | CBF Safety Filter: {'ON' if use_cbf else 'OFF'}")

    rl_ctrl = RLFlightController(
        model_or_path=model_path,
        drone_cfg=drone_cfg,
        mission_cfg=mission_cfg,
        history_len=5,
        use_cbf=use_cbf,
        z_min=0.04,
        deterministic=True
    )

    # ------------------------------------------------------------------
    # 1. Nominal Standard Benchmark Mission (-10, 0, 10) -> (0, 0, 0)
    # ------------------------------------------------------------------
    start_pos = np.array(mission_cfg['waypoints']['start_pos'], dtype=np.float64)
    start_vel = np.array(mission_cfg['waypoints']['start_vel'], dtype=np.float64)
    target_pos = np.array(mission_cfg['waypoints']['target_pos'], dtype=np.float64)

    res_nom = simulate_episode(rl_ctrl, drone_cfg, mission_cfg, start_pos, start_vel, target_pos)
    history = res_nom['history']
    metrics = calculate_flight_metrics(history, mission_cfg)
    rl_stats = rl_ctrl.get_statistics()

    print("\n" + "-" * 96)
    print("         COMPREHENSIVE 4-WAY BENCHMARK: PID vs ZEM/ZEV vs NMPC vs History-TQC (Phase 4)")
    print("-" * 96)
    print(f"{'Performance Metric':<28} | {'Phase 1 PID':>12} | {'Phase 2 ZEM':>12} | {'Phase 3 NMPC':>13} | {'Phase 4 TQC':>13}")
    print("-" * 96)
    print(f"{'Total Flight Time [s]':<28} | {'13.66 s':>12} | {'4.94 s':>12} | {'5.02 s':>13} | {metrics['flight_time']:11.2f} s")
    print(f"{'Landing Position Error [m]':<28} | {'0.0483 m':>12} | {'0.0487 m':>12} | {'0.0497 m':>13} | {metrics['pos_error']:11.4f} m")
    print(f"{'Touchdown Velocity vz [m/s]':<28} | {'-0.1737':>12} | {'-0.1649':>12} | {'-0.1555':>13} | {metrics['touchdown_vz']:+13.4f}")
    print(f"{'Final Tilt Angle [deg]':<28} | {'0.00 deg':>12} | {'0.34 deg':>12} | {'0.20 deg':>13} | {metrics['final_tilt_deg']:9.2f} deg")
    print(f"{'Minimum Altitude z_min [m]':<28} | {'0.0483 m':>12} | {'0.0481 m':>12} | {'0.0487 m':>13} | {metrics['min_altitude']:11.4f} m")
    print(f"{'Control Effort [N^2*s]':<28} | {'1,307,237':>12} | {'495,970':>12} | {'621,136':>13} | {metrics['control_effort']:13,.0f}")
    print(f"{'Total Impulse [N*s]':<28} | {'21.83':>12} | {'14.75':>12} | {'52.97':>13} | {metrics['total_impulse']:13.2f}")
    print(f"{'Mean Inference Time [ms]':<28} | {'< 0.1 ms':>12} | {'< 0.1 ms':>12} | {'14.36 ms':>13} | {rl_stats['mean_inference_ms']:10.3f} ms")
    print(f"{'CBF Interventions':<28} | {'N/A':>12} | {'N/A':>12} | {'Hard OCP':>13} | {rl_stats['cbf_interventions']:8d} ({rl_stats['cbf_intervention_rate_pct']:.1f}%)")
    status_str = "SUCCESS" if res_nom['success'] else "FAILED"
    print(f"{'Mission Status':<28} | {'SUCCESS':>12} | {'SUCCESS':>12} | {'SUCCESS':>13} | {status_str:>13}")
    print("-" * 96)

    # Save nominal 3D plot, telemetry, and animation
    plot_3d_trajectory(history, mission_cfg=mission_cfg,
                       save_path=os.path.join(results_dir, "rl_tqc_3d.png"), show=False)
    plot_flight_telemetry(history, drone_cfg=drone_cfg, mission_cfg=mission_cfg,
                          metrics=metrics, save_path=os.path.join(results_dir, "rl_tqc_telemetry.png"), show=False)
    if not no_anim:
        anim_path = os.path.join(results_dir, "rl_tqc_animation.mp4")
        create_flight_animation(
            history=history, mission_cfg=mission_cfg, drone_cfg=drone_cfg,
            save_path=anim_path, show=animate, fps=fps, speed_multiplier=speed
        )
        print(f"[Animation] Saved to: {anim_path}")

    if skip_ood:
        return

    # ------------------------------------------------------------------
    # 2. OOD Generalization & Robustness Stress Suite
    # ------------------------------------------------------------------
    print("\n" + "=" * 96)
    print(">>> OOD GENERALIZATION & DISTURBANCE ROBUSTNESS SUITE")
    print("=" * 96)

    # (A) 20 Unseen Random 3D Starts & Targets
    rng = np.random.default_rng(777)
    rand_results = []
    for i in range(20):
        r_xy = float(rng.uniform(2.0, 12.0))
        z0 = float(rng.uniform(2.0, 12.0))
        th = float(rng.uniform(-np.pi, np.pi))
        tx, ty = float(rng.uniform(-4.0, 4.0)), float(rng.uniform(-4.0, 4.0))
        sp = np.array([tx + r_xy * np.cos(th), ty + r_xy * np.sin(th), z0])
        sv = rng.uniform(-1.5, 1.5, size=3)
        sv[2] = float(np.clip(sv[2], -0.8, 0.8))
        tp = np.array([tx, ty, 0.0])
        rand_results.append(simulate_episode(rl_ctrl, drone_cfg, mission_cfg, sp, sv, tp, seed=500 + i))
    rand_succ = sum(r['success'] for r in rand_results)
    rand_err = float(np.mean([r['pos_error'] for r in rand_results]))
    rand_time = float(np.mean([r['flight_time'] for r in rand_results]))
    print(f"[OOD-A] 20 Unseen Random 3D Landings:   {rand_succ:2d}/20 ({rand_succ*5:5.1f}%) | Mean Err: {rand_err:.4f} m | Mean Time: {rand_time:.2f} s")

    # (B) Multi-Waypoint Aerial Transit + Final Landing
    mw_path = os.path.join(results_dir, "rl_tqc_multiwaypoint_3d.png")
    mw_res = run_multi_waypoint_test(rl_ctrl, drone_cfg, mission_cfg, mw_path)
    print(
        f"[OOD-B] Multi-Waypoint + Soft Landing:  "
        f"WPs Passed={mw_res['passed_wps']}/{mw_res['total_aerial_wps']} | "
        f"Landed={'YES' if mw_res['landed'] else 'NO'} | Time={mw_res['flight_time']:.2f} s | Err={mw_res['final_error']:.4f} m"
    )

    # (C) Moving Landing Pad Tracking & Touchdown
    mv_res = simulate_episode(
        rl_ctrl, drone_cfg, mission_cfg,
        start_pos=np.array([-8.0, -3.0, 9.0]),
        start_vel=np.zeros(3),
        target_pos=np.array([0.0, 0.0, 0.0]),
        target_vel=np.array([0.7, 0.3, 0.0]),
        seed=888
    )
    print(
        f"[OOD-C] Moving Landing Pad (0.76 m/s):  "
        f"{'SUCCESS' if mv_res['success'] else 'FAILED'} | "
        f"Time={mv_res['flight_time']:.2f} s | Rel Pos Err={mv_res['pos_error']:.4f} m | Rel Vel={mv_res['vel_error']:.4f} m/s"
    )

    # (D) Severe Disturbance Head-to-Head: ZEM/ZEV vs NMPC vs History-TQC
    print("\n" + "-" * 96)
    print("   [OOD-D] HEAD-TO-HEAD DISTURBANCE ROBUSTNESS: ZEM/ZEV vs NMPC vs History-TQC")
    print("   (Severe Mass Variation +-18% + Persistent 3D Wind Gusts 15-18 N + Turbulence)")
    print("-" * 96)
    dist_scenarios = [
        ("Heavy +18% (36.6kg) + Crosswind", 36.6, np.array([15.0, -12.0, -3.0]), 4.0),
        ("Light -18% (25.4kg) + Headwind ", 25.4, np.array([-15.0, 12.0, 3.0]), 4.0),
        ("Nominal 31kg + Strong 18N Wind ", 31.0, np.array([18.0, 12.0, -4.0]), 5.0),
        ("Heavy +15% (35.7kg) + Updraft  ", 35.7, np.array([-14.0, -14.0, 5.0]), 4.0),
    ]

    zem_ctrl = ZEMZEVController(drone_cfg, mission_cfg)
    nmpc_ctrl = NMPCController(drone_cfg, mission_cfg)

    print(f"{'Disturbance Scenario':<33} | {'ZEM/ZEV':<18} | {'CasADi NMPC':<18} | {'History-TQC':<18}")
    print("-" * 96)
    counts = {'zem': 0, 'nmpc': 0, 'tqc': 0}
    for idx, (label, m_val, w_vec, w_sig) in enumerate(dist_scenarios):
        r_z = simulate_episode(zem_ctrl, drone_cfg, mission_cfg, start_pos, start_vel, target_pos,
                               mass_override=m_val, wind_mean=w_vec, wind_sigma=w_sig, seed=900 + idx)
        r_n = simulate_episode(nmpc_ctrl, drone_cfg, mission_cfg, start_pos, start_vel, target_pos,
                               mass_override=m_val, wind_mean=w_vec, wind_sigma=w_sig, seed=900 + idx)
        r_t = simulate_episode(rl_ctrl, drone_cfg, mission_cfg, start_pos, start_vel, target_pos,
                               mass_override=m_val, wind_mean=w_vec, wind_sigma=w_sig, seed=900 + idx)
        counts['zem'] += int(r_z['success'])
        counts['nmpc'] += int(r_n['success'])
        counts['tqc'] += int(r_t['success'])

        def _fmt(r):
            tag = "PASS" if r['success'] else ("CRASH" if r['crashed'] else "MISS")
            return f"{tag:5s} ({r['pos_error']:.2f}m)"

        print(f"{label:<33} | {_fmt(r_z):<18} | {_fmt(r_n):<18} | {_fmt(r_t):<18}")
    print("-" * 96)
    print(
        f"{'Disturbance Success Rate':<33} | "
        f"{counts['zem']}/4 ({counts['zem']*25:5.1f}%)       | "
        f"{counts['nmpc']}/4 ({counts['nmpc']*25:5.1f}%)       | "
        f"{counts['tqc']}/4 ({counts['tqc']*25:5.1f}%)"
    )
    print("=" * 96 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 4: Goal-Conditioned History-TQC Evaluation")
    parser.add_argument("--model", type=str, default=os.path.join(PROJECT_ROOT, "models/tqc_best.zip"))
    parser.add_argument("--no-cbf", action="store_true", help="Disable Exponential CBF safety filter")
    parser.add_argument("--animate", action="store_true", help="Show interactive macOS 3D animation window")
    parser.add_argument("--no-anim", action="store_true", help="Skip MP4 animation encoding")
    parser.add_argument("--skip-ood", action="store_true", help="Only run nominal 4-way benchmark")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    run_rl_evaluation(
        model_path=args.model,
        use_cbf=(not args.no_cbf),
        animate=args.animate,
        no_anim=args.no_anim,
        skip_ood=args.skip_ood,
        speed=args.speed,
        fps=args.fps
    )
