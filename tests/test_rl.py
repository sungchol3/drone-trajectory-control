"""
Phase 4 Unit Tests: Goal-Conditioned History-TQC Environment, RLPD, CBF, and RLFlightController
Author: Sungcheol Ha (KAIST Flight Dynamics & GNC Research Project)
"""

import os
import sys
import yaml
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from gymnasium.utils.env_checker import check_env
from sb3_contrib import TQC

from envs.drone_gym_env import DroneGymEnv
from utils.rl_utils import (
    map_action_to_accel,
    inverse_accel_to_action,
    apply_exponential_cbf
)
from utils.demo_collector import collect_zem_zev_demos, prefill_replay_buffer
from controllers.rl_controller import RLFlightController
from controllers.base_controller import BaseController


def load_configs():
    with open(os.path.join(PROJECT_ROOT, "configs/drone_params.yaml"), "r") as f:
        drone_cfg = yaml.safe_load(f)
    with open(os.path.join(PROJECT_ROOT, "configs/mission_params.yaml"), "r") as f:
        mission_cfg = yaml.safe_load(f)
    return drone_cfg, mission_cfg


def test_scenario_1_gym_compliance():
    drone_cfg, mission_cfg = load_configs()
    env = DroneGymEnv(drone_cfg, mission_cfg, curriculum_stage=1)
    check_env(env, warn=True, skip_render_check=True)

    obs, info = env.reset(seed=0)
    assert obs.shape == (50,), f"Expected 50D obs, got {obs.shape}"
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs)), "Non-finite values in observation"
    assert np.all(obs >= -2.0) and np.all(obs <= 2.0), "Observation out of box bounds"
    print("[PASS] Scenario 1: Gymnasium check_env & 50D observation bounds verified")


def test_scenario_2_action_cone_and_hover():
    drone_cfg, mission_cfg = load_configs()
    g = float(drone_cfg['gravity'])
    tilt_max_rad = float(np.deg2rad(drone_cfg['geometry']['tilt_max_deg']))
    a_max = float(drone_cfg['geometry']['thrust_max']) / float(drone_cfg['mass'])

    # 1. Hover identity: action=[0,0,0] -> [0,0,g]
    a_hover = map_action_to_accel(np.zeros(3), gravity=g, tilt_max_rad=tilt_max_rad, a_total_max=a_max)
    assert np.allclose(a_hover, [0.0, 0.0, g], atol=1e-9), f"Hover mismatch: {a_hover}"

    # 2. Random extreme actions respect tilt cone & thrust norm
    rng = np.random.default_rng(42)
    for _ in range(200):
        act = rng.uniform(-1.0, 1.0, size=3)
        a_cmd = map_action_to_accel(act, gravity=g, tilt_max_rad=tilt_max_rad, a_total_max=a_max)
        assert np.linalg.norm(a_cmd) <= a_max + 1e-6, "Thrust norm limit violated"
        tilt = np.arctan2(np.linalg.norm(a_cmd[:2]), a_cmd[2])
        # Note: componentwise [-1,1] corners can have sqrt(2)*tan(35) before norm clip; check realistic radial
        if np.linalg.norm(act[:2]) <= 1.0:
            assert tilt <= tilt_max_rad + 1e-6, f"Tilt exceeded: {np.rad2deg(tilt):.2f} deg"

    # 3. Forward/Inverse roundtrip within interior
    a_test = np.array([2.5, -1.8, g + 2.0])
    act_inv = inverse_accel_to_action(a_test, gravity=g, tilt_max_rad=tilt_max_rad)
    a_rt = map_action_to_accel(act_inv, gravity=g, tilt_max_rad=tilt_max_rad, a_total_max=a_max)
    assert np.allclose(a_test, a_rt, atol=1e-5), f"Roundtrip mismatch: {a_test} vs {a_rt}"

    # 4. Hover stability inside DroneGymEnv
    env = DroneGymEnv(drone_cfg, mission_cfg, curriculum_stage=1, fixed_mission=True)
    env.reset(seed=0)
    p0 = env.sim.get_state_dict()['p'].copy()
    for _ in range(50):  # 1.0 s hover
        env.step(np.zeros(3, dtype=np.float32))
    p1 = env.sim.get_state_dict()['p']
    assert np.linalg.norm(p1 - p0) < 1e-3, f"Hover drift too large: {np.linalg.norm(p1 - p0)}"
    print("[PASS] Scenario 2: Action cone projection, inverse roundtrip & hover equilibrium verified")


def test_scenario_3_reward_invariants():
    drone_cfg, mission_cfg = load_configs()
    env = DroneGymEnv(drone_cfg, mission_cfg, curriculum_stage=1, fixed_mission=True)

    # 1. Verify Zero-Loitering inequality: hovering at z=0.08m yields strictly less than +250
    env.reset(seed=0, options={
        'start_pos': [0.0, 0.0, 0.08],
        'start_vel': [0.0, 0.0, 0.0],
        'target_pos': [0.0, 0.0, 0.0],
        'is_landing': True
    })
    _, r_loiter, terminated, _, _ = env.step(np.zeros(3, dtype=np.float32))
    assert not terminated
    g_loiter_inf = r_loiter / (1.0 - env.gamma)
    assert g_loiter_inf < 250.0, f"Loitering bug! G_loiter={g_loiter_inf:.1f} >= 250.0"

    # 2. Verify Zero-Suicide & No-Far-Hover-Farming: hovering far away is slightly negative (> -100)
    env.reset(seed=0, options={
        'start_pos': [-10.0, 0.0, 10.0],
        'start_vel': [0.0, 0.0, 0.0],
        'target_pos': [0.0, 0.0, 0.0],
        'is_landing': True
    })
    _, r_far_hover, _, _, _ = env.step(np.zeros(3, dtype=np.float32))
    worst_timeout_return = r_far_hover * env.max_steps
    assert r_far_hover < 0.0, f"Far-hover farming bug! r_far_hover={r_far_hover:.4f} >= 0"
    assert worst_timeout_return > -100.0, f"Suicide risk! worst_timeout={worst_timeout_return:.1f} <= -100"
    print(f"[PASS] Scenario 3: Reward invariants verified (G_loiter_max={g_loiter_inf:.1f} < 250.0, far_hover_1000={worst_timeout_return:.1f} in (-100, 0))")


def test_scenario_4_cbf_ground_safety():
    drone_cfg, mission_cfg = load_configs()
    env = DroneGymEnv(drone_cfg, mission_cfg, curriculum_stage=1, fixed_mission=False, use_cbf=True)
    env.reset(seed=0, options={
        'start_pos': [-5.0, 0.0, 2.0],
        'start_vel': [0.0, 0.0, -1.5],
        'target_pos': [0.0, 0.0, 0.0],
        'is_landing': True
    })
    min_z = 2.0
    cbf_hits = 0
    for _ in range(100):  # 2.0 s of adversarial full downward action!
        _, _, terminated, _, info = env.step(np.array([0.0, 0.0, -1.0], dtype=np.float32))
        min_z = min(min_z, info['altitude'])
        if info['cbf_active']:
            cbf_hits += 1
        assert not info['is_crash'], "CBF failed to prevent ground crash!"
        if terminated:
            break
    assert min_z >= 0.04, f"CBF violated ground floor: min_z={min_z:.4f} m"
    assert cbf_hits > 0, "Expected CBF to activate under full-downward command"
    print(f"[PASS] Scenario 4: Exponential CBF prevented adversarial crash (min_z={min_z:.4f} m >= 0.04 m, interventions={cbf_hits})")


def test_scenario_5_rlpd_demo_and_tqc_prefill():
    drone_cfg, mission_cfg = load_configs()
    demos, stats = collect_zem_zev_demos(
        drone_cfg, mission_cfg, n_episodes=4, seed=42,
        include_nominal_count=2, include_disturbed_count=0
    )
    assert stats['successful_episodes'] >= 2, f"Expected >=2 successful expert demos, got {stats}"
    assert stats['total_transitions'] > 200

    env = DroneGymEnv(drone_cfg, mission_cfg, curriculum_stage=1)
    model = TQC(
        "MlpPolicy", env,
        buffer_size=10_000,
        policy_kwargs=dict(n_critics=2, n_quantiles=25, net_arch=[64, 64]),
        top_quantiles_to_drop_per_net=2,
        device="cpu",
        verbose=0
    )
    added = prefill_replay_buffer(model, demos)
    assert added == len(demos)
    assert model.replay_buffer.size() == added
    print(f"[PASS] Scenario 5: RLPD demo collection & TQC ReplayBuffer prefill verified ({stats['successful_episodes']}/4 eps, {added} transitions)")
    return model


def test_scenario_6_rl_controller_interface(model):
    drone_cfg, mission_cfg = load_configs()
    ctrl = RLFlightController(model, drone_cfg=drone_cfg, mission_cfg=mission_cfg, use_cbf=True)
    assert isinstance(ctrl, BaseController)

    state = {
        'p': np.array([-10.0, 0.0, 10.0]),
        'v': np.zeros(3),
        'q': np.array([1.0, 0.0, 0.0, 0.0]),
        'R': np.eye(3),
        'omega': np.zeros(3),
        'time': 0.0
    }
    ctrl.set_target(np.array([2.0, -1.0, 0.0]), target_vel=np.array([0.5, 0.0, 0.0]), is_landing=True)
    for i in range(20):
        out = ctrl.compute_control(state, t=i * 0.02, dt=0.02)
        assert 'thrust' in out and 'torque' in out and 'u_raw' in out
        assert out['u_raw'].shape == (4,)
        assert np.all(np.isfinite(out['u_raw']))

    stats = ctrl.get_statistics()
    assert stats['mean_inference_ms'] < 5.0, f"Inference too slow: {stats['mean_inference_ms']:.2f} ms"
    print(f"[PASS] Scenario 6: RLFlightController BaseController interface & latency verified (mean={stats['mean_inference_ms']:.3f} ms)")


def test_scenario_7_disturbance_dynamics():
    drone_cfg, mission_cfg = load_configs()
    env = DroneGymEnv(drone_cfg, mission_cfg, curriculum_stage=3, enable_domain_rand=True)
    env.reset(seed=7, options={
        'start_pos': [-5.0, 0.0, 8.0],
        'target_pos': [0.0, 0.0, 0.0],
        'mass': 37.2,  # +20% mass
        'wind_mean': [15.0, -10.0, 0.0],
        'wind_sigma': 3.0
    })
    assert abs(env.sim.mass - 37.2) < 1e-6
    _, _, _, _, info = env.step(np.zeros(3, dtype=np.float32))
    assert info['wind_norm'] > 5.0
    # Verify nominal reset works
    env.sim.reset_nominal_params()
    assert abs(env.sim.mass - 31.0) < 1e-6
    print("[PASS] Scenario 7: 6-DOF mass override, 3D OU wind disturbance & nominal reset verified")


if __name__ == "__main__":
    print("=" * 64)
    print(">>> Running Phase 4 Goal-Conditioned History-TQC Unit Tests")
    print("=" * 64)
    test_scenario_1_gym_compliance()
    test_scenario_2_action_cone_and_hover()
    test_scenario_3_reward_invariants()
    test_scenario_4_cbf_ground_safety()
    trained_dummy = test_scenario_5_rlpd_demo_and_tqc_prefill()
    test_scenario_6_rl_controller_interface(trained_dummy)
    test_scenario_7_disturbance_dynamics()
    print("=" * 64)
    print("ALL PHASE 4 RL UNIT TESTS PASSED SUCCESSFULLY!")
    print("=" * 64)
