"""
Unified Hierarchical Deep RL (TQC / SAC) & SE(3) Geometric Flight Controller
Conforms strictly to BaseController for seamless 4-Way Benchmarking and OOD Missions.

Architecture:
  - High-level: Goal-Conditioned History-Aware TQC Policy (50 Hz, < 0.5 ms inference)
      * 50D normalized observation (dual-scale goal error + 5-step velocity/action history)
      * Physics-safe hover-centered 2nd-order cone acceleration mapping
      * Optional O(1) closed-form Exponential CBF ground safety filter (z >= 0.04 m)
  - Low-level: Lie Group SE(3) geometric attitude & torque tracking (200 Hz)
  - Generalization: Arbitrary 3D waypoints, multi-waypoint sequencing, moving pads, wind/mass DR

Author: Sungcheol Ha (KAIST Flight Dynamics & GNC Research Project)
"""

import time
from collections import deque
from typing import Dict, Any, Optional, Union
import numpy as np

from controllers.base_controller import BaseController
from controllers.geometric_controller import GeometricSE3Controller
from utils.rl_utils import (
    build_observation,
    map_action_to_accel,
    apply_exponential_cbf,
    compute_disturbance_residual
)


class RLFlightController(BaseController):
    """
    Deployment wrapper for trained TQC/SAC policies conforming to BaseController.
    """

    def __init__(
        self,
        model_or_path: Union[str, Any],
        drone_cfg: Optional[dict] = None,
        mission_cfg: Optional[dict] = None,
        history_len: int = 5,
        use_cbf: bool = True,
        use_dob: bool = True,
        dob_alpha: float = 0.35,
        z_min: float = 0.04,
        deterministic: bool = True
    ):
        # 1. Physical parameters
        self.mass: float = 31.0
        self.gravity: float = 9.80665
        self.thrust_max: float = 600.0
        self.thrust_min: float = 0.0
        self.tilt_max_deg: float = 35.0
        self.torque_max: np.ndarray = np.array([60.0, 60.0, 20.0], dtype=np.float64)
        self.J: np.ndarray = np.diag([1.25, 1.25, 2.50])

        if drone_cfg is not None:
            self.mass = float(drone_cfg.get('mass', 31.0))
            self.gravity = float(drone_cfg.get('gravity', 9.80665))
            geom = drone_cfg.get('geometry', {})
            self.thrust_max = float(geom.get('thrust_max', 600.0))
            self.thrust_min = float(geom.get('thrust_min', 0.0))
            self.tilt_max_deg = float(geom.get('tilt_max_deg', 35.0))
            torq_cfg = geom.get('torque_max', {})
            self.torque_max = np.array([
                float(torq_cfg.get('roll', 60.0)),
                float(torq_cfg.get('pitch', 60.0)),
                float(torq_cfg.get('yaw', 20.0))
            ], dtype=np.float64)
            iner = drone_cfg.get('inertia', {})
            self.J = np.diag([
                float(iner.get('Ixx', 1.25)),
                float(iner.get('Iyy', 1.25)),
                float(iner.get('Izz', 2.50))
            ])

        self.tilt_max_rad: float = float(np.deg2rad(self.tilt_max_deg))
        self.a_total_max: float = self.thrust_max / self.mass

        # 2. Target defaults
        self.target_pos = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.target_vel = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.is_landing: bool = True

        if mission_cfg is not None:
            wp = mission_cfg.get('waypoints', {})
            self.target_pos = np.array(wp.get('target_pos', [0.0, 0.0, 0.0]), dtype=np.float64)

        # 3. Load trained SB3 / sb3-contrib RL policy
        if isinstance(model_or_path, str):
            self.model = self._load_model(model_or_path)
        else:
            self.model = model_or_path

        # 4. Inner SE(3) Geometric Tracking Controller
        self.att_ctrl = GeometricSE3Controller(
            mass=self.mass,
            J=self.J,
            thrust_min=self.thrust_min,
            thrust_max=self.thrust_max,
            torque_max=self.torque_max,
            tilt_max_deg=self.tilt_max_deg
        )

        # 5. RL state, Disturbance Observer (DOB), & CBF safety filter settings
        self.history_len: int = int(history_len)
        self.use_cbf: bool = bool(use_cbf)
        self.use_dob: bool = bool(use_dob)
        self.dob_alpha: float = float(dob_alpha)
        self.z_min: float = float(z_min)
        self.deterministic: bool = bool(deterministic)

        self.prev_action = np.zeros(3, dtype=np.float64)
        self.prev_vel = np.zeros(3, dtype=np.float64)
        self.prev_a_cmd = np.array([0.0, 0.0, self.gravity], dtype=np.float64)
        self.d_hat = np.zeros(3, dtype=np.float64)
        self.history: deque = deque(maxlen=self.history_len)
        self.history_initialized: bool = False
        self.phase: int = 1

        # Diagnostics
        self.inference_times_ms: list = []
        self.cbf_interventions: int = 0
        self.total_calls: int = 0

        self.reset()

    @staticmethod
    def _load_model(model_path: str) -> Any:
        """Loads TQC (default) or falls back to SAC/PPO."""
        try:
            from sb3_contrib import TQC
            return TQC.load(model_path, device='cpu')
        except Exception:
            from stable_baselines3 import SAC
            return SAC.load(model_path, device='cpu')

    def reset(self) -> None:
        """Resets history buffer, previous action, disturbance estimator, and diagnostic counters."""
        self.prev_action = np.zeros(3, dtype=np.float64)
        self.prev_vel = np.zeros(3, dtype=np.float64)
        self.prev_a_cmd = np.array([0.0, 0.0, self.gravity], dtype=np.float64)
        self.d_hat = np.zeros(3, dtype=np.float64)
        self.history.clear()
        self.history_initialized = False
        self.phase = 1
        self.inference_times_ms = []
        self.cbf_interventions = 0
        self.total_calls = 0

    def set_target(
        self,
        target_pos: np.ndarray,
        target_vel: Optional[np.ndarray] = None,
        is_landing: bool = True
    ) -> None:
        """Dynamically updates target position, velocity (moving pad), and landing mode."""
        self.target_pos = np.asarray(target_pos, dtype=np.float64).copy()
        if target_vel is not None:
            self.target_vel = np.asarray(target_vel, dtype=np.float64).copy()
        else:
            self.target_vel = np.zeros(3, dtype=np.float64)
        self.is_landing = bool(is_landing)

    def _ensure_history_initialized(self, vel: np.ndarray) -> None:
        if not self.history_initialized:
            self.prev_vel = vel.copy()
            self.prev_a_cmd = np.array([0.0, 0.0, self.gravity], dtype=np.float64)
            self.d_hat = np.zeros(3, dtype=np.float64)
            entry = np.zeros(6, dtype=np.float64)
            self.history.clear()
            for _ in range(self.history_len):
                self.history.append(entry.copy())
            self.history_initialized = True

    def compute_control(
        self,
        state: Dict[str, np.ndarray],
        t: float,
        dt: float
    ) -> Dict[str, Any]:
        """
        Computes 4-DOF control commands [T, tau_x, tau_y, tau_z] conforming to BaseController.
        """
        pos = state['p']
        vel = state['v']
        R_curr = state['R']
        omega_curr = state['omega']

        if not self.history_initialized:
            self._ensure_history_initialized(vel)
        else:
            # Causal onboard Disturbance Observer (DOB) acceleration residual:
            # d_hat_t = (1-alpha)*d_hat_{t-1} + alpha*(a_meas - (a_cmd_total_{t-1} + g_W))
            # Contractive eigenvalue lambda = 1 - alpha*(m_nom/m_true) in (0, 1) for +-20% mass.
            self.d_hat = compute_disturbance_residual(
                vel_curr=vel,
                vel_prev=self.prev_vel,
                a_cmd_prev=self.prev_a_cmd,
                dt=dt,
                d_hat_prev=self.d_hat,
                gravity=self.gravity,
                alpha=self.dob_alpha if self.use_dob else 0.35
            )
            # When DOB feedforward cancels steady disturbance, residual seen by nominal policy is near zero
            d_obs = np.zeros(3, dtype=np.float64) if self.use_dob else self.d_hat
            d_norm = np.clip(d_obs / 4.0, -1.5, 1.5)
            self.history.append(np.concatenate([d_norm, self.prev_action]))

        # Build exact 50D observation matching DroneGymEnv
        obs = build_observation(
            state=state,
            target_pos=self.target_pos,
            target_vel=self.target_vel,
            prev_action=self.prev_action,
            is_landing=self.is_landing,
            history_deque=self.history
        )

        # Query RL Policy with latency profiling
        t0 = time.perf_counter()
        action_raw, _ = self.model.predict(obs, deterministic=self.deterministic)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        self.inference_times_ms.append(infer_ms)
        self.total_calls += 1

        act = np.clip(np.asarray(action_raw, dtype=np.float64).reshape(3), -1.0, 1.0)

        # Map normalized action -> nominal virtual safe cone thrust acceleration
        a_cmd = map_action_to_accel(
            action=act,
            gravity=self.gravity,
            tilt_max_rad=self.tilt_max_rad,
            a_total_max=self.a_total_max
        )

        # 1. Apply Closed-Form O(1) Exponential CBF in virtual nominal space FIRST
        #    (so CBF uses nominal g before DOB cancels mass/wind disturbances!)
        cbf_active = False
        if self.use_cbf:
            a_cmd, cbf_active = apply_exponential_cbf(
                a_cmd=a_cmd,
                pos=pos,
                vel=vel,
                target_pos=self.target_pos,
                is_landing=self.is_landing,
                gravity=self.gravity,
                z_min=self.z_min,
                a_total_max=self.a_total_max,
                tilt_max_rad=self.tilt_max_rad
            )
            if cbf_active:
                self.cbf_interventions += 1

        # 2. Causal Disturbance-Observer Feedforward Compensation (DOB-TQC):
        #    Cancels unknown mass mismatch (+-20%) & persistent 3D wind gusts in ~0.15s
        if self.use_dob:
            a_cmd = a_cmd - np.clip(self.d_hat, -6.0, 6.0)
            a_cmd[2] = max(a_cmd[2], 1.5)
            a_xy_max = a_cmd[2] * np.tan(self.tilt_max_rad)
            xy_norm = float(np.hypot(a_cmd[0], a_cmd[1]))
            if xy_norm > a_xy_max and xy_norm > 1e-8:
                a_cmd[0] *= (a_xy_max / xy_norm)
                a_cmd[1] *= (a_xy_max / xy_norm)
            norm_a = float(np.linalg.norm(a_cmd))
            if norm_a > self.a_total_max:
                a_cmd *= (self.a_total_max / norm_a)

        # Inner Loop: SE(3) Geometric Attitude & Thrust Tracking
        thrust, torque, debug_se3 = self.att_ctrl.compute_control(
            R_curr=R_curr,
            omega_curr=omega_curr,
            a_thrust_des=a_cmd,
            yaw_des=0.0
        )

        # Store previous state & actual applied inertial thrust acceleration (eliminates attitude lag from DOB!)
        self.prev_action = act.copy()
        self.prev_vel = vel.copy()
        self.prev_a_cmd = (thrust / self.mass) * R_curr[:, 2]

        # Phase indicator for telemetry plots (pure RL handles full descent without heuristic flare)
        r_xy = float(np.linalg.norm(pos[:2] - self.target_pos[:2]))
        if self.is_landing and pos[2] <= 0.80 and r_xy <= 0.30:
            self.phase = 2
        else:
            self.phase = 1

        u_raw = np.array([thrust, torque[0], torque[1], torque[2]], dtype=np.float64)
        return {
            'thrust': thrust,
            'torque': torque,
            'u_raw': u_raw,
            'phase': self.phase,
            'target_pos': self.target_pos.copy(),
            'a_cmd': a_cmd,
            'info': {
                'action_norm': act,
                'inference_time_ms': infer_ms,
                'cbf_active': cbf_active,
                'tilt_deg': debug_se3['tilt_deg'],
                'e_R': debug_se3['e_R'],
                'e_Omega': debug_se3['e_Omega']
            }
        }

    def get_statistics(self) -> Dict[str, Any]:
        """Returns runtime inference latency and CBF safety filter statistics."""
        times = self.inference_times_ms
        mean_ms = float(np.mean(times)) if times else 0.0
        max_ms = float(np.max(times)) if times else 0.0
        cbf_rate = (self.cbf_interventions / self.total_calls * 100.0) if self.total_calls > 0 else 0.0
        return {
            'total_calls': self.total_calls,
            'mean_inference_ms': mean_ms,
            'max_inference_ms': max_ms,
            'cbf_interventions': self.cbf_interventions,
            'cbf_intervention_rate_pct': cbf_rate
        }
