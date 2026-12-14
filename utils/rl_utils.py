"""
Shared Pure-NumPy RL Utilities:
  - 50D Goal-Conditioned + History Observation Builder
  - Physics-Safe Hover-Centered 2nd-Order Cone Action Mapping & Exact Inverse
  - Closed-Form O(1) Exponential Control Barrier Function (CBF-QP) Ground Safety Filter

Shared identically between envs/drone_gym_env.py and controllers/rl_controller.py
to guarantee zero train/deployment discrepancy and clean acyclic imports.

Author: Sungcheol Ha (KAIST Flight Dynamics & GNC Research Project)
"""

from collections import deque
from typing import Dict, Tuple
import numpy as np


def map_action_to_accel(
    action: np.ndarray,
    gravity: float = 9.80665,
    tilt_max_rad: float = np.deg2rad(35.0),
    a_total_max: float = 600.0 / 31.0,
    az_delta_max: float = 7.5,
    axy_cap: float = 10.0
) -> np.ndarray:
    """
    Maps normalized action in [-1, 1]^3 to 3D inertial thrust acceleration [ax, ay, az] [m/s^2].
    action = [0, 0, 0] maps identically to static hover [0, 0, g].
    Enforces 2nd-order tilt cone and total thrust norm saturation.
    """
    act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    az_cmd = gravity + act[2] * az_delta_max
    az_cmd = max(az_cmd, 1.5)

    a_xy_max = min(axy_cap, az_cmd * np.tan(tilt_max_rad))
    ax_cmd = act[0] * a_xy_max
    ay_cmd = act[1] * a_xy_max

    # Enforce strict circular 2nd-order cone on lateral acceleration
    xy_norm = float(np.hypot(ax_cmd, ay_cmd))
    if xy_norm > a_xy_max and xy_norm > 1e-8:
        scale = a_xy_max / xy_norm
        ax_cmd *= scale
        ay_cmd *= scale

    a_cmd = np.array([ax_cmd, ay_cmd, az_cmd], dtype=np.float64)
    norm_a = float(np.linalg.norm(a_cmd))
    if norm_a > a_total_max:
        a_cmd *= (a_total_max / norm_a)
    return a_cmd


def inverse_accel_to_action(
    a_cmd: np.ndarray,
    gravity: float = 9.80665,
    tilt_max_rad: float = np.deg2rad(35.0),
    az_delta_max: float = 7.5,
    axy_cap: float = 10.0
) -> np.ndarray:
    """
    Exact inverse of map_action_to_accel for converting expert guidance accelerations
    (e.g., Phase 2 ZEM/ZEV) into normalized RL actions in [-1, 1]^3 for RLPD prefilling.
    """
    a = np.asarray(a_cmd, dtype=np.float64)
    az_clamped = float(np.clip(a[2], gravity - az_delta_max, gravity + az_delta_max))
    act_z = float(np.clip((az_clamped - gravity) / az_delta_max, -1.0, 1.0))

    a_xy_max = max(min(axy_cap, az_clamped * np.tan(tilt_max_rad)), 1e-6)
    act_x = float(np.clip(a[0] / a_xy_max, -1.0, 1.0))
    act_y = float(np.clip(a[1] / a_xy_max, -1.0, 1.0))
    return np.array([act_x, act_y, act_z], dtype=np.float32)


def apply_exponential_cbf(
    a_cmd: np.ndarray,
    pos: np.ndarray,
    vel: np.ndarray,
    target_pos: np.ndarray,
    is_landing: bool,
    gravity: float = 9.80665,
    z_min: float = 0.04,
    k1: float = 4.0,
    k2: float = 4.0,
    a_total_max: float = 600.0 / 31.0,
    tilt_max_rad: float = np.deg2rad(35.0)
) -> Tuple[np.ndarray, bool]:
    """
    Closed-form O(1) Exponential Control Barrier Function (CBF-QP) vertical safety filter:
        h(x) = z - z_floor >= 0
        h_ddot + k1 * h_dot + k2 * h >= 0  =>  a_z >= g - k1 * v_z - k2 * (z - z_floor)
    Returns (filtered_a_cmd, cbf_active_flag).
    """
    a_out = a_cmd.copy()
    r_xy = float(np.linalg.norm(pos[:2] - target_pos[:2]))

    if not is_landing:
        z_floor = max(z_min, 0.30)
    elif r_xy > 0.20:
        z_floor = max(z_min, 0.20)
    else:
        z_floor = z_min

    # Allow controlled soft touchdown descent once closely aligned over the pad
    if is_landing and r_xy <= 0.10 and pos[2] <= 0.15 and vel[2] >= -0.18:
        return a_out, False

    az_safe = gravity - k1 * vel[2] - k2 * (pos[2] - z_floor)
    cbf_active = False
    if a_out[2] < az_safe:
        a_out[2] = min(az_safe, a_total_max)
        a_xy_max = a_out[2] * np.tan(tilt_max_rad)
        xy_norm = float(np.linalg.norm(a_out[:2]))
        if xy_norm > a_xy_max and xy_norm > 1e-8:
            a_out[:2] *= (a_xy_max / xy_norm)
        norm_a = float(np.linalg.norm(a_out))
        if norm_a > a_total_max:
            a_out *= (a_total_max / norm_a)
        cbf_active = True

    return a_out, cbf_active


def compute_disturbance_residual(
    vel_curr: np.ndarray,
    vel_prev: np.ndarray,
    a_cmd_prev: np.ndarray,
    dt: float,
    d_hat_prev: np.ndarray,
    gravity: float = 9.80665,
    alpha: float = 0.35
) -> np.ndarray:
    """
    Causal onboard acceleration residual estimator (Implicit Disturbance Observer):
        a_meas = (v_t - v_{t-1}) / dt
        a_expected = a_cmd_{t-1} + [0, 0, -g]
        d_hat_t = (1 - alpha) * d_hat_{t-1} + alpha * (a_meas - a_expected)
    Uses strictly onboard velocity and commanded acceleration (zero privileged info)
    to expose mass mismatch and 3D wind forces with high SNR for History-TQC.
    """
    a_meas = (vel_curr - vel_prev) / max(dt, 1e-6)
    a_expected = a_cmd_prev + np.array([0.0, 0.0, -gravity], dtype=np.float64)
    raw_res = np.clip(a_meas - a_expected, -8.0, 8.0)
    return (1.0 - alpha) * d_hat_prev + alpha * raw_res


def build_observation(
    state: Dict[str, np.ndarray],
    target_pos: np.ndarray,
    target_vel: np.ndarray,
    prev_action: np.ndarray,
    is_landing: bool,
    history_deque: deque
) -> np.ndarray:
    """
    Constructs the normalized 50D observation vector (20D base + 5x6D history).
    """
    p = state['p']
    v = state['v']
    R = state['R']
    omega = state['omega']

    e_p = target_pos - p
    e_v = target_vel - v

    obs_base = np.concatenate([
        np.clip(e_p / 12.0, -1.5, 1.5),        # 3: Far-field goal error
        np.clip(e_p / 1.0, -1.0, 1.0),         # 3: Fine near-pad docking error
        np.clip(e_v / 6.0, -1.5, 1.5),         # 3: Relative velocity (supports moving pad)
        np.array([np.clip(p[2] / 12.0, 0.0, 1.5)], dtype=np.float64),  # 1: Ground altitude
        R[:, 2],                               # 3: Thrust axis b3 in inertial frame
        np.clip(omega / 4.0, -1.5, 1.5),       # 3: Body angular velocity
        np.clip(prev_action, -1.0, 1.0),       # 3: Previous normalized action
        np.array([1.0 if is_landing else 0.0], dtype=np.float64)       # 1: Landing mode flag
    ])

    obs_hist = np.concatenate(list(history_deque))  # 5 * 6 = 30D
    return np.concatenate([obs_base, obs_hist]).astype(np.float32)
