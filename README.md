# 6-DOF Autonomous Drone Trajectory Control & Precision Landing Benchmark

> **KAIST Flight Dynamics & Guidance, Navigation, and Control (GNC) Research Project**  
> **Author**: Sungcheol Ha (KAIST Department of Aerospace Engineering & Physics)  
> **Reference Origin**: Modernized & upgraded from legacy Point-Mass MATLAB codebase (`sungchol3/RL-base-drone-delivery`) to a high-fidelity 6-DOF Python simulation platform.

---

## 1. Project Overview

This research repository implements a benchmark framework for **optimal trajectory tracking and autonomous precision landing of a high-mass (31.0 kg) multirotor UAV**. The project compares classical and modern intelligent flight guidance and control paradigms across identical high-fidelity 6-DOF physical simulation environments:

1. **Phase 1 (Baseline)**: Cascaded 3-Phase Decoupled PID Controller with Ground Flare Regulation. `[COMPLETED]`
2. **Phase 2 (Optimal Guidance)**: Zero-Effort-Miss / Zero-Effort-Velocity (ZEM/ZEV) Guidance with $SE(3)$ Geometric Tracking Control. `[COMPLETED]`
3. **Phase 3 (Optimal Control)**: Nonlinear Model Predictive Control (NMPC) with Rotor Input and State Constraints. `[COMPLETED]`
4. **Phase 4 (Deep RL & Adaptive Safe Control)**: Goal-Conditioned History-TQC with RLPD, Causal Onboard Disturbance Observer (DOB), Closed-Form Exponential CBF, and $SE(3)$ Tracking. `[COMPLETED]`
5. **Phase 5 (Unified Benchmark & Packaging)**: Automated 4-way overlay visualizations, Phase 4.5 reward/LR refinement, and full disturbance stress-test reporting. `[NEXT]`

---

## 2. Mathematical Modeling & Coordinate Conventions

### (1) Coordinate Frames
- **Inertial World Frame ($\mathcal{F}_W$)**: Standard **East-North-Up (ENU)** coordinate system.
  - $+X_W$: East, $+Y_W$: North, $+Z_W$: Up (Altitude).
  - Gravity vector: $\mathbf{g}_W = [0, 0, -9.80665]^T\\,\text{m/s}^2$.
- **Body-Fixed Frame ($\mathcal{F}_B$)**:
  - $+X_B$: Forward (Vehicle Heading), $+Y_B$: Left, $+Z_B$: Upward (Total thrust axis).
- **Attitude Representation**:
  - Unit Quaternion $\mathbf{q} = [q_w, q_x, q_y, q_z]^T \in \mathbb{S}^3$ (Gimbal lock-free $SO(3)$ rotation).
  - Rotation matrix $\mathbf{R}_{WB}(\mathbf{q}) \in SO(3)$ transforms vectors from $\mathcal{F}_B$ to $\mathcal{F}_W$.

### (2) 13-State Nonlinear 6-DOF Equations of Motion
$$\mathbf{x} = [\mathbf{p}_W^T, \\; \mathbf{v}_W^T, \\; \mathbf{q}^T, \\; \boldsymbol{\Omega}_B^T]^T \in \mathbb{R}^{13}$$

1. **Translational Dynamics**:

   $$\dot{\mathbf{p}}_W = \mathbf{v}_W$$

   <p align="center">

   <img src="equations/translational_dynamics_eq2.svg#gh-light-mode-only" />
   <img src="equations/translational_dynamics_eq2(darkmode).svg#gh-dark-mode-only"/>

   </p>

   where $m = 31.0\\,\text{kg}$ ($30.0\\,\text{kg}$ airframe + $1.0\\,\text{kg}$ delivery payload), $T$ is total rotor thrust, and $\mathbf{D}_v = \text{diag}(0.1, 0.1, 0.1)\\,\text{N}\cdot\text{s/m}$ is aerodynamic damping.

2. **Rotational Dynamics**:

   <p align="center">

   <img src="equations/rotational_dynamics_eq1.svg#gh-light-mode-only" />
   <img src="equations/rotational_dynamics_eq1(darkmode).svg#gh-dark-mode-only"/>

   </p>

   $$\mathbf{J} \dot{\boldsymbol{\Omega}}_B = -\boldsymbol{\Omega}_B \times (\mathbf{J} \boldsymbol{\Omega}_B) + \boldsymbol{\tau}_B$$

   where $\mathbf{J} = \text{diag}(1.25, 1.25, 2.50)\\,\text{kg}\cdot\text{m}^2$ is the moment of inertia tensor and $\boldsymbol{\tau}_B = [\tau_x, \tau_y, \tau_z]^T$ is the 3-axis control moment.

3. **Multi-Rate Numerical Integration & Disturbance Modeling**:
   - Physics integration: 4th-Order Runge-Kutta (RK4) at $200\\,\text{Hz}$ ($\Delta t_{\text{sim}} = 0.005\\,\text{s}$).
   - Control loop update: $50\\,\text{Hz}$ ($\Delta t_{\text{ctrl}} = 0.020\\,\text{s}$).
   - Inelastic ground boundary contact condition at $z \le 0.0\\,\text{m}$.
   - Backwards-compatible external disturbance interface: 3D Ornstein-Uhlenbeck turbulent wind force $\mathbf{f}_{\text{ext}} \in \mathbb{R}^3$ (`external_force`), dynamic mass uncertainty ($\pm 20\%$), aerodynamic drag scaling, and mid-flight payload drop events (`set_physical_params`).

---

## 3. Repository Architecture

```
drone-trajectory-control/
├── .gitignore                     # Git tracking exclusions (virtualenvs, cache, media)
├── README.md                      # System architecture, benchmarks, and run guide
├── requirements.txt               # Python dependencies (CasADi, PyTorch, Gymnasium, SB3, sb3-contrib)
├── configs/
│   ├── drone_params.yaml          # Mass, inertia tensor, motor limits, geometry
│   └── mission_params.yaml        # Start/target waypoints, timing, common soft-landing tolerances
├── envs/
│   ├── __init__.py
│   ├── quadrotor_dynamics.py      # 13-state 6-DOF nonlinear dynamics, 200 Hz RK4 & 3D wind/mass DR
│   └── drone_gym_env.py           # Phase 4: Gymnasium 6-DOF RL env, 3-stage curriculum & shaped reward
├── controllers/
│   ├── __init__.py
│   ├── base_controller.py         # Unified abstract controller interface (Phases 1–4)
│   ├── pid_controller.py          # Phase 1: 3-Phase waypoint FSM & cascaded PID with flare
│   ├── zem_zev_guidance.py        # Phase 2: ZEM/ZEV guidance & bisection Tf* solver
│   ├── geometric_controller.py    # Phase 2: SE(3) geometric attitude/thrust tracking
│   ├── zem_zev_controller.py      # Phase 2: Unified ZEM/ZEV trajectory controller
│   ├── nmpc_casadi_model.py       # Phase 3: CasADi Multiple Shooting OCP builder
│   ├── nmpc_controller.py         # Phase 3: Receding horizon NMPC & SE(3) controller
│   └── rl_controller.py           # Phase 4: Goal-Conditioned History-TQC + DOB + CBF + SE(3) controller
├── experiments/
│   ├── run_pid.py                 # Phase 1 baseline simulation & benchmark runner
│   ├── run_zem_zev.py             # Phase 2 ZEM/ZEV simulation & comparative benchmark
│   ├── run_nmpc.py                # Phase 3 CasADi NMPC simulation & 3-way benchmark
│   ├── train_rl.py                # Phase 4 RLPD + BC/Critic warm-start + 3-stage TQC training pipeline
│   └── run_rl.py                  # Phase 4 4-way nominal benchmark & OOD-A/B/C/D stress test suite
├── models/
│   └── tqc_best.zip               # Best trained Goal-Conditioned History-TQC policy checkpoint
├── tests/
│   ├── test_dynamics.py           # Dynamics unit tests: free fall & hover equilibrium (2/2)
│   ├── test_visualization.py      # Plot generation pipeline unit tests
│   ├── test_animation.py          # 3D airframe geometry & video encoding unit tests
│   ├── test_zem_zev.py            # ZEM/ZEV analytical equivalence & SE(3) stability tests (4/4)
│   ├── test_nmpc.py               # NMPC OCP feasibility, hard constraints & timing tests (6/6)
│   └── test_rl.py                 # Phase 4 Gym, action cone, reward invariants, CBF & RLPD tests (7/7)
├── utils/
│   ├── __init__.py
│   ├── metrics.py                 # Flight metrics (time, accuracy, energy, impulse)
│   ├── visualization.py           # Static 3D trajectory & 6-subplot telemetry plots
│   ├── animation.py               # Interactive macOS real-time 3D GUI & MP4 exporter
│   ├── rl_utils.py                # Shared 50D obs builder, cone mapping, O(1) CBF & causal DOB
│   └── demo_collector.py          # Phase 2 ZEM/ZEV expert demo collector & TQC ReplayBuffer prefill
└── results/
    └── .gitkeep                   # Output folder for plots, training curves, JSON logs & MP4 videos
```

---

## 4. Phase 1 Implementation: Baseline Decoupled PID

### (1) Problem Formulation & Key Findings
In legacy MATLAB simulations, 3-DOF point-mass approximations relied on artificial velocity clamping (`vel(1:2) = 0` and `pos(3) = z_hold`).
When deployed on high-mass ($31.0\\,\text{kg}$) 6-DOF dynamics,
naive point-to-point PID suffered from severe **pitch-altitude coupling**:
pitching down to accelerate accumulated excessive horizontal momentum ($p_x \\approx 280\\,\text{kg}\cdot\text{m/s}$),
and braking reverse-pitching caused immediate loss of vertical lift ($T\\cos\\theta$), plunging the drone into ground crashes ($z \\le 0$).

### (2) 3-Phase Decoupling & Ground Flare Solution
1. **Phase 1 (Vertical Descent)**: $(-10, 0, 10) \to (-10, 0, 5)\\,\text{m}$ without pitching.
2. **Phase 2 (Horizontal Cruise)**: Altitude locked at $z = 5.0\\,\text{m}$ with cruise speed bounded to $v_x \\le 3.6\\,\text{m/s}$. Horizontal velocity fully arrested over the target pad ($|v_x| < 0.6\\,\text{m/s}$).
3. **Phase 3 (Precision Flare Landing)**: Pure vertical descent over pad with altitude-dependent flare sink-rate regulation:

   $$v_{z,\text{des}}(z) = -\text{clip}(0.12 + 0.50 z, \\; 0.12, \\; 2.2)\quad [\text{m/s}]$$

### (3) Baseline Verification Scoreboard
```
======================================================================
>>> SCENARIO 3: 3-PHASE SEGMENTED PID BASELINE FLIGHT RESULTS
======================================================================
  Vehicle Mass:             31.0 kg (30.0 kg Drone + 1.0 kg Payload)
  Initial Station:          [-10.000, 0.000, 10.000] m
  Target Landing Point:     [  0.000, 0.000,  0.000] m
  Total Flight Time:        13.66 s
  Final Landing Position:   [-0.002, 0.000, 0.048] m
  Final Position Error:     0.0483 m  (Tolerance: < 0.0500 m)  -> [PASS]
  Touchdown Velocity (vz):  -0.1737 m/s (Soft landing: < 0.2000 m/s) -> [PASS]
  Final Tilt Angle:         0.00 deg (Completely upright)     -> [PASS]
  Minimum Altitude:         0.0483 m (Underground: >= 0.0000 m) -> [PASS]
  Total Control Effort:     1,307,237.4 N^2*s
  Total Impulse:            21.8313 N*s
  Soft Landing Status:      SUCCESS
======================================================================
```

---

## 5. Phase 2 Implementation: ZEM/ZEV Optimal Guidance & $SE(3)$ Geometric Control

### (1) Mathematical Formulation & Core Algorithms
Phase 2 upgrades trajectory generation from heuristic waypoint FSMs to analytical energy-optimal powered descent guidance:

1. **Closed-Form ZEM/ZEV Guidance**:

   $$\mathbf{a}\_{\mathrm{thrust}}(t) = \frac{6}{t\_{\mathrm{go}}^2} \mathbf{ZEM}(t) - \frac{2}{t\_{\mathrm{go}}} \mathbf{ZEV}(t)$$

   where:

   $$\mathbf{ZEM}(t) = \mathbf{p}\_{f} - \left( \mathbf{p}(t) + \mathbf{v}(t) t\_{\mathrm{go}} + \frac{1}{2} \mathbf{g}\_{W} t\_{\mathrm{go}}^2 \right)$$

   $$\mathbf{ZEV}(t) = \mathbf{v}\_{f} - \left( \mathbf{v}(t) + \mathbf{g}\_{W} t\_{\mathrm{go}} \right)$$

2. **$O(1)$ Convex Peak Acceleration & Bisection $T_f^*$ Solver**:

   Because $\mathbf{a}\_{\mathrm{thrust}}(\tau) = \mathbf{c}\_{0} + \mathbf{c}\_{1} \tau$ is affine in time, its norm squared is strictly convex. The maximum acceleration on $\tau \in [0, t\_{\mathrm{go}}]$ occurs strictly at the boundaries:

   $$\max\_{\tau \in [0, t\_{\mathrm{go}}]} \|\mathbf{a}\_{\mathrm{thrust}}(\tau)\| = \max\left( \|\mathbf{a}\_{\mathrm{thrust}}(0)\|, \\; \|\mathbf{a}\_{\mathrm{thrust}}(t\_{\mathrm{go}})\| \right)$$

   where:

   $$\mathbf{a}\_{\mathrm{thrust}}(0) = \frac{6}{t\_{\mathrm{go}}^2}\mathbf{ZEM} - \frac{2}{t\_{\mathrm{go}}}\mathbf{ZEV}, \quad \mathbf{a}\_{\mathrm{thrust}}(t\_{\mathrm{go}}) = -\frac{6}{t\_{\mathrm{go}}^2}\mathbf{ZEM} + \frac{4}{t\_{\mathrm{go}}}\mathbf{ZEV}$$

   This enables instantaneous $O(1)$ feasibility checks, allowing a bisection search to determine the minimum flight time $T_f^*$ subject to $a_{\max} \approx 15.85\\,\text{m/s}^2$ ($T_{\max} = 600\\,\text{N}$, $\theta_{\max} = 35^\circ$) in &lt; 15 iterations.

3. **$SE(3)$ Geometric Tracking Controller (Lee et al., 2010)**:
   - Orthonormal basis on $SO(3)$: $\mathbf{b}\_{3,d} = \mathbf{a}\_{\mathrm{thrust}} / \|\mathbf{a}\_{\mathrm{thrust}}\|$, $\mathbf{b}\_{2,d} = (\mathbf{b}\_{3,d} \times \mathbf{b}\_{1,c}) / \|\mathbf{b}\_{3,d} \times \mathbf{b}\_{1,c}\|$, $\mathbf{b}\_{1,d} = \mathbf{b}\_{2,d} \times \mathbf{b}\_{3,d}$.
   - Collective thrust: $T = m (\mathbf{a}\_{\mathrm{thrust}} \cdot \mathbf{b}\_3) \in [0, 600]\\,\mathrm{N}$.
   - Attitude tracking error on Lie Group $SO(3)$: $\mathbf{e}_R = \frac{1}{2} (\mathbf{R}_d^T \mathbf{R} - \mathbf{R}^T \mathbf{R}_d)^\vee$.
   - Control torque with gyroscopic compensation: $\boldsymbol{\tau} = -k\_R \mathbf{e}\_R - k\_\Omega \mathbf{e}\_\Omega + \boldsymbol{\Omega} \times (\mathbf{J}\boldsymbol{\Omega})$.

### (2) Phase 2 Unit Test Verification (`tests/test_zem_zev.py`)
```
============================================================
>>> Running Phase 2 ZEM/ZEV & SE(3) Unit Tests
============================================================
[PASS] Scenario 1-A (Analytical Machine Precision): 
       - Terminal position error: 3.17e-14 m (Exact closed-form equivalence)
       - Terminal velocity error: 7.41e-15 m/s
[PASS] Scenario 1-B (Optimal Tf Bisection Solver): 
       - Solved Tf* = 3.365 s (Peak accel: 15.84 <= 15.85 m/s^2 bound)
[PASS] Scenario 2 (SE(3) Attitude Tracking & Lyapunov Stability): 
       - Initial large tilt (Roll 20°, Pitch 30°) converges in < 1.0 s
       - Error metric: Psi = 2.28e-06, ||omega|| = 7.28e-03 rad/s
[PASS] Scenario 3 (Singularity Avoidance & Boundedness): 
       - Guidance remains strictly bounded as t_go -> 0 without NaN/Inf
============================================================
ALL PHASE 2 UNIT TESTS PASSED SUCCESSFULLY!
============================================================
```

---

## 6. Phase 3 Implementation: CasADi NMPC with Hard Constraints

### (1) Mathematical Formulation & OCP Structure
Phase 3 formulates finite-horizon optimal control directly handling state and actuator boundaries:
1. **Multiple Shooting Discretization**:
   - 4th-order Runge-Kutta (RK4) integration defect constraints:

     $$\mathbf{x}\_{k+1} - \mathbf{F}\_{\mathrm{RK4}}(\mathbf{x}\_k, \mathbf{u}\_k, \Delta t) = \mathbf{0}, \quad k = 0, \dots, N-1$$

2. **Hard Inequality Constraints**:
   - Ground collision avoidance: $z_k \ge z_{\min} = 0.04\\,\mathrm{m}$ ($\forall k$)
   - 2nd-order cone tilt angle limit: $\sqrt{u_{x,k}^2 + u_{y,k}^2} \le u_{z,k} \tan(35^\circ)$
   - Total motor thrust saturation: $\|\mathbf{u}\_k\| \le \frac{T\_{\max}}{m} \approx 19.35\\,\mathrm{m/s}^2$
   - Terminal soft touchdown velocity: $v_{z,N} \ge -0.20\\,\mathrm{m/s}$
3. **Warm-Starting & Glideslope Reference Governor**:
   - Solution shifting ( $\mathbf{w}\_{\mathrm{init}} = [\mathbf{x}^{\ast}\_{1:N}, \mathbf{u}^{\ast}\_{1:N-1}]$ ) enables fast &lt; 16 ms mean IPOPT solve times ($64.7\\,\mathrm{Hz}$ RHC).
   - Altitude reference governor maintains safe glideslope buffer until pad alignment ($r_{xy} \le 0.25\\,\mathrm{m}$) before initiating terminal flare soft touchdown.

### (2) Phase 3 Unit Test Verification (`tests/test_nmpc.py`)
```
============================================================
>>> Running Phase 3 NMPC Unit Tests & Visualization Checks
============================================================
[PASS] Scenario 1: OCP cold start converged (58.41 ms, status: Solve_Succeeded)
[PASS] Scenario 2: All hard constraints strictly satisfied:
       - Minimum altitude across horizon: 7.2559 m >= 0.0400 m
       - Peak control acceleration: 19.3548 m/s^2 <= 19.3548 m/s^2
       - Peak predicted tilt angle: 35.00 deg <= 35.00 deg
[PASS] Scenario 3: Warm-start real-time efficiency verified (Mean: 12.77 ms, Rate: 78.3 Hz)
[PASS] Scenario 4: Terminal soft touchdown constraint satisfied (vz,N = -0.2000 m/s >= -0.2000 m/s)
[PASS] Scenario 5: NMPCController BaseController interface & statistics verified
[PASS] Scenario 6: 3D Trajectory visual generated and verified at results/test_nmpc_3d.png
============================================================
ALL PHASE 3 NMPC UNIT TESTS PASSED SUCCESSFULLY!
============================================================
```

---

## 7. Phase 4 Implementation: Goal-Conditioned History-TQC + RLPD + DOB + Exponential CBF

Phase 4 replaces mission-specific trajectory solvers with a **single unified neural flight policy** designed to generalize beyond the nominal waypoint (`[-10, 0, 10] -> [0, 0, 0]`) to arbitrary 3D start/target coordinates, moving landing pads, and severe unmodeled disturbances (mass $\pm 20\%$ + 3D turbulent wind gusts) at sub-millisecond inference latency.

### (1) RL Model Selection Rationale: Why Goal-Conditioned History-TQC?

Before implementation, candidate RL and foundation-model families were evaluated against the specific constraints of high-mass ($31.0\,\text{kg}$) 6-DOF precision soft landing ($\|\mathbf{e}_p\| \le 0.05\,\text{m}$, $\|\mathbf{v}\| \le 0.20\,\text{m/s}$, $50\,\text{Hz}$ outer loop / $200\,\text{Hz}$ inner loop, CPU-bound RK4 physics):

| Candidate Paradigm | Strengths | Limitations for 6-DOF GNC | Selection Verdict |
|:---|:---|:---|:---|
| **PPO (On-Policy)** | Stable updates, easy parallel scaling | Low sample efficiency ($10\times$ more RK4 rollouts); **cannot reuse offline Phase 2 ZEM/ZEV demos** in a replay buffer | Rejected |
| **TD3 (Deterministic Off-Policy)** | Low inference cost, double-Q clipping | Deterministic policy struggles with multi-modal exploration under severe wind/mass randomization | Rejected |
| **Vanilla SAC (Off-Policy)** | Maximum-entropy exploration, high sample efficiency | Scalar $Q(s,a)$ point estimates suffer from **overestimation bias** near the sharp $5\,\text{cm}$ landing boundary and high variance under wind gusts | Superseded by TQC |
| **TD-MPC2 (Model-Based Latent)** | Strong multi-task sample efficiency | Learned latent world model adds runtime planning latency (`> 5–15 ms`) and lacks explicit analytical $SO(3)$ / CBF safety guarantees | Rejected for online GNC |
| **Fine-Tuned Small LLM / VLA** | High-level semantic reasoning & language priors | Severe latency mismatch ($50\text{–}200\,\text{Hz}$ GNC requires $<1\,\text{ms}$ inference), weak continuous $SE(3)$ inductive bias, and no sample-efficiency gain over physics-based RLPD | Rejected |
| **TQC (Truncated Quantile Critics) + RLPD + DOB + CBF** | **Distributional quantile critics** ($N=2 \times M=25$ atoms, drop top $k=2$/net) suppress Q-overestimation and provide risk-aware soft-landing control; natively supports **RLPD offline demo prefilling**; **`0.111 ms` CPU inference** | Requires careful reward baseline calibration so top-quantile conservatism does not induce near-pad hovering under extreme DR | **Selected (Phase 4 Core)** |

**Three core architectural decisions derived from this analysis**:
1. **Distributional Off-Policy TQC (`sb3-contrib`)**: By modeling the full return distribution ($50$ quantile atoms across 2 critics) and truncating the top 4 extreme quantiles, TQC suppresses optimistic value spikes near the ground boundary where a slight overshoot causes a fatal crash.
2. **Physics-Based Warm-Start via RLPD (instead of Pretrained LLMs)**: Rather than adapting heavy vision-language backbones, Phase 4 harvests exact analytical expert trajectories from **Phase 2 ZEM/ZEV** (`43/50` episodes, `9,920` transitions in $< 13\,\text{s}$), prefills the TQC `ReplayBuffer`, warms up the Actor via Behavioral Cloning (`300` steps), and runs **400-step Offline Critic-Only Quantile Huber TD Pretraining** to eliminate Offline-to-Online Critic Cold-Start Shock.
3. **Hierarchical Decoupling (50 Hz RL Guidance + 200 Hz $SE(3)$ Inner Loop)**: Rather than end-to-end 4-rotor PWM/torque RL (high-dimensional, crash-prone), the TQC actor outputs 3D thrust acceleration in a physics-safe cone while the Lyapunov-stable `GeometricSE3Controller` from Phase 2 handles $200\,\text{Hz}$ attitude tracking on $SO(3)$.

---

### (2) System Architecture: 5-Layer Safe Adaptive Flight Control Pipeline

```mermaid
flowchart LR
    SIM["Quadrotor 6-DOF Plant (200 Hz RK4 + 3D OU Wind / Mass DR)"] -->|"State (p, v, R, omega)"| DOB["Causal Onboard DOB (d_hat_t, alpha=0.35)"]
    SIM -->|"State (p, v, R, omega)"| OBS["50D Observation Builder (20D Base + 5x6D History)"]
    DOB -->|"Residual d_hat / 4.0 (75x SNR)"| OBS
    OBS -->|"50D Normalized Obs"| TQC["Goal-Conditioned History-TQC Actor (256x256 MLP, 0.111 ms)"]
    TQC -->|"a in [-1, 1]^3"| CONE["Hover-Centered 2nd-Order Cone Mapping (a=0 -> [0,0,g])"]
    CONE -->|"Virtual a_cmd"| CBF["O(1) Exponential CBF Safety Filter (Virtual Nominal Space)"]
    CBF -->|"Safe Virtual a_cmd"| FF["DOB Feedforward Cancellation (CBF-before-DOB)"]
    DOB -->|"d_hat_t"| FF
    FF -->|"Compensated a_cmd"| SE3["SE(3) Geometric Tracking Controller (200 Hz)"]
    SE3 -->|"[T, tau_x, tau_y, tau_z]"| SIM
```

#### Layer 1: 50D Translation-Invariant & History-Aware Observation (`utils/rl_utils.py`)
Absolute $(x, y)$ coordinates are completely removed to guarantee **exact horizontal translation invariance** across arbitrary unseen start/target pairs:
- **20D Current State & Dual-Scale Goal Error**:
  - Far-field position error $\text{clip}(\mathbf{e}_p / 12.0, -1.5, 1.5)$ (`3D`) + fine near-pad docking error $\text{clip}(\mathbf{e}_p / 1.0, -1.0, 1.0)$ (`3D`)
  - Relative velocity $\text{clip}((\mathbf{v}_{\text{targ}} - \mathbf{v}) / 6.0, -1.5, 1.5)$ (`3D`, natively enabling moving-pad interception)
  - Ground altitude $\text{clip}(z / 12.0, 0, 1.5)$ (`1D`), inertial body thrust axis $\mathbf{b}_3 = \mathbf{R}_{WB}\mathbf{e}_3$ (`3D`), angular velocity $\text{clip}(\boldsymbol{\Omega}_B / 4.0, -1.5, 1.5)$ (`3D`), previous action $\mathbf{a}_{t-1}$ (`3D`), and binary `is_landing` mode flag (`1D`).
- **30D Causal Disturbance-Action History (`5 x 6D`)**:
  - Stores the last 5 steps of $[\text{clip}(\hat{\mathbf{d}}_t / 4.0, -1.5, 1.5),\; \mathbf{a}_{t-1}]$.
  - Replacing raw velocity history ($\mathbf{v}_t / 6.0$) with the causal acceleration residual $\hat{\mathbf{d}}_t / 4.0$ amplifies a $15\,\text{N}$ crosswind signature on the $31\,\text{kg}$ airframe from `0.0016` to `0.121` (**$75\times$ SNR boost**), enabling RMA-style rapid disturbance identification without privileged oracle states.

#### Layer 2: Hover-Centered 2nd-Order Cone Action Mapping & Exact Inverse
Normalized TQC outputs $\mathbf{a} = [a_x, a_y, a_z]^T \in [-1, 1]^3$ map to inertial thrust acceleration $\mathbf{a}_{\text{cmd}}$ such that $\mathbf{a} = \mathbf{0} \iff [0, 0, g]^T$ (exact static hover equilibrium):
- Vertical thrust acceleration: $a_{z,\text{cmd}} = \max(g + 7.5 a_z,\; 1.5)\,\text{m/s}^2$.
- Circular 2nd-order tilt cone: $\sqrt{a_{x,\text{cmd}}^2 + a_{y,\text{cmd}}^2} \le \min(10.0,\; a_{z,\text{cmd}}\tan 35^\circ)$ and $\|\mathbf{a}_{\text{cmd}}\| \le T_{\max}/m_{\text{nom}} \approx 19.35\,\text{m/s}^2$.
- Paired with an analytical `inverse_accel_to_action()` function to convert Phase 2 ZEM/ZEV accelerations into exact RL actions for RLPD buffer prefilling.

#### Layer 3: Causal Onboard Disturbance Observer (DOB) & Virtual-Space CBF-before-DOB
- **Causal Acceleration Residual Estimator** (zero privileged information; uses actual applied thrust $(T_{t-1}/m_{\text{nom}})\mathbf{b}_{3, t-1}$ to eliminate $SE(3)$ attitude lag):

  $$\hat{\mathbf{d}}_t = (1 - \alpha)\hat{\mathbf{d}}_{t-1} + \alpha\left(\frac{\mathbf{v}_t - \mathbf{v}_{t-1}}{\Delta t} - \left(\frac{T_{t-1}}{m_{\text{nom}}}\mathbf{b}_{3, t-1} + \mathbf{g}_W\right)\right), \quad \alpha = 0.35$$

  Across $\pm 20\%$ mass uncertainty ($m_{\text{true}} \in [24.8, 37.2]\,\text{kg}$), the discrete error dynamics remain strictly contractive with eigenvalue $\lambda = 1 - \alpha (m_{\text{nom}}/m_{\text{true}}) \in (0.56, 0.71) \subset (0, 1)$, canceling persistent wind and mass mismatch within $\sim 0.15\,\text{s}$.
- **Closed-Form $O(1)$ Exponential CBF Safety Filter** (`apply_exponential_cbf`):
  Enforces the ground safety barrier $h(\mathbf{x}) = z - z_{\text{floor}} \ge 0$ via $\ddot{h} + k_1 \dot{h} + k_2 h \ge 0$ ($k_1 = k_2 = 4.0$):

  $$a_{z,\text{safe}} = g - k_1 v_z - k_2 (z - z_{\text{floor}})$$

  where $z_{\text{floor}} = 0.04\,\text{m}$ over the landing pad ($r_{xy} \le 0.20\,\text{m}$, identical to Phase 3 NMPC), $0.20\,\text{m}$ during off-pad approach, and $0.30\,\text{m}$ during aerial transit (`is_landing = False`).
- **Critical Architectural Ordering (`CBF-before-DOB`)**: The CBF is strictly projected in the **nominal virtual space BEFORE subtracting $\hat{\mathbf{d}}_t$**. Applying nominal-$g$ CBF after DOB on a lightweight ($-18\%$) drone erroneously clamps $a_z \ge g$, preventing descent ($0.81\,\text{m}$ miss); enforcing **CBF-before-DOB** reduced light-mass landing error **$13\times$ ($0.81\,\text{m} \to 0.06\,\text{m}$)**.

#### Layer 4: Inner-Loop 200 Hz $SE(3)$ Geometric Attitude & Thrust Tracking (`controllers/geometric_controller.py`)
- Converts the compensated 3D thrust acceleration $\mathbf{a}_{\text{cmd}}$ into collective rotor thrust $T = m_{\text{nom}}(\mathbf{a}_{\text{cmd}} \cdot \mathbf{b}_3) \in [0, 600]\,\text{N}$ and 3-axis control moments $\boldsymbol{\tau}_B$ on the Lie group $SO(3)$ at $200\,\text{Hz}$ (4 RK4 substeps per $50\,\text{Hz}$ RL step), guaranteeing rapid roll/pitch stabilization without exposing high-frequency attitude dynamics directly to the RL policy.

#### Layer 5: Verified Reward Function, RLPD + Offline Critic Warm-Start & 3-Stage Curriculum (`envs/drone_gym_env.py`, `experiments/train_rl.py`)
- **Reward Composition** ($\gamma = 0.99$, $50\,\text{Hz}$):
  1. Dual-scale exponential position shaping: $r_{\text{pos}} = 0.20 e^{-0.25 d} + 0.30 e^{-2 d^2}$
  2. Distance progress shaping: $r_{\text{prog}} = 3.0(d_{t-1} - d_t)$ *(replaces negative-potential PBRS, which was caught by unit tests for creating a phantom $+380.1$ far-hover reward)*
  3. Multiplicative terminal docking gate: $r_{\text{dock}} = 0.50 e^{-d^2/(2\cdot 0.25^2)} e^{-\|\mathbf{e}_v\|^2/(2\cdot 0.40^2)} \max(0, b_{3,z})$ for $d < 1.5\,\text{m}$
  4. Regularization & low-altitude sink cushion: $r_{\text{reg}} = -0.05 - 0.05\|\Delta \mathbf{a}_t\|^2 - 0.01\|\boldsymbol{\Omega}\|^2 - 1.5\max(0, -v_z - (0.18 + z))^2\mathbb{I}_{z<1}$
  5. Terminal events: exact `mission_params.yaml` soft landing ($z \le 0.05\,\text{m}$, $d \le 0.05\,\text{m}$, $\|\mathbf{e}_v\| \le 0.20\,\text{m/s}$) yields **`+250.0`**; near-pad soft touchdown ($d < 1.0\,\text{m}$, $\|\mathbf{e}_v\| \le 0.45\,\text{m/s}$) receives graded shaping ($120 e^{-d^2/0.125} e^{-v^2/0.18} - 10$) to remove the 350-point $5\,\text{cm}$ discontinuity cliff; crashes/flips ($>75^\circ$)/OOB ($>30\,\text{m}$) incur **`-100.0`**.
- **RLPD Demo Prefilling & Offline Critic Warm-Start** (`utils/demo_collector.py`, `experiments/train_rl.py`):
  - Collects `43/50` successful Phase 2 ZEM/ZEV trajectories (`9,920` transitions) into the TQC `ReplayBuffer`, runs `300`-step BC Actor warm-start, and performs `400`-step **Offline Critic-Only Quantile Huber TD Pretraining** to eliminate Offline-to-Online Critic Cold-Start Shock.
- **3-Stage Performance-Gated Curriculum** (4 parallel `SubprocVecEnv`, `210k` steps):
  - **Stage 1**: Nominal benchmark + random 3D starts/targets + 10% early multi-waypoint + 20% mild DR.
  - **Stage 2**: Arbitrary initial velocities $\mathbf{v}_0$, multi-waypoint aerial transit, moving landing pads ($0.3\text{–}1.2\,\text{m/s}$), and 50% moderate DR.
  - **Stage 3**: Full Domain Randomization (75% episodes: mass $\pm 20\%$, drag $0.5\text{–}2.0\times$, 3D OU wind up to $20\,\text{N}$ mean + $6\,\text{N}$ gusts, and mid-flight payload drops).

### (3) Phase 4 Unit Test Verification (`tests/test_rl.py` — 7/7 PASS; Total Repo 19/19 PASS)
```
================================================================
>>> Running Phase 4 Goal-Conditioned History-TQC Unit Tests
================================================================
[PASS] Scenario 1: Gymnasium check_env & 50D observation bounds verified
[PASS] Scenario 2: Action cone projection, inverse roundtrip & hover equilibrium verified
[PASS] Scenario 3: Reward invariants verified (G_loiter_max=91.7 < 250.0, far_hover_1000=-44.2 in (-100, 0))
[PASS] Scenario 4: Exponential CBF prevented adversarial crash (min_z=0.1932 m >= 0.04 m, interventions=89)
[PASS] Scenario 5: RLPD demo collection & TQC ReplayBuffer prefill verified (4/4 eps, 945 transitions)
[PASS] Scenario 6: RLFlightController BaseController interface & latency verified (mean=0.123 ms)
[PASS] Scenario 7: 6-DOF mass override, 3D OU wind disturbance & nominal reset verified
================================================================
ALL PHASE 4 RL UNIT TESTS PASSED SUCCESSFULLY!
================================================================
```

---

## 8. Comprehensive 4-Way Nominal & OOD Generalization Benchmark

### (1) Solver Convergence & Runtime Efficiency Diagnostics
- **Phase 3 CasADi NMPC Reliability**: `84 / 84 (100.0%)` IPOPT optimal solutions succeeded, `0 / 84 (0.0%)` fallback to ZEM/ZEV, mean warm-start solve time `14.36–15.46 ms` (`64.7–69.6 Hz`), peak `32.76 ms`.
- **Phase 4 DOB+CBF History-TQC Runtime**: Mean policy inference **`0.111 ms`** on Apple Silicon CPU (**$129\times$ faster than CasADi NMPC**), zero heuristic flare switching, active CBF ground protection (`245` soft barrier projections over `555` steps).

### (2) Nominal Mission 4-Way Scoreboard (`[-10, 0, 10] -> [0, 0, 0]`, No Wind, $31.0\,\text{kg}$)
All four controllers are evaluated under identical 6-DOF dynamics (`200 Hz` RK4) and identical `configs/mission_params.yaml` soft-landing criteria ($z \le 0.05\,\text{m}$, $\|\mathbf{e}_p\| \le 0.05\,\text{m}$, $\|\mathbf{v} - \mathbf{v}_{\text{targ}}\| \le 0.20\,\text{m/s}$):

| Performance Metric | Phase 1 (PID) | Phase 2 (ZEM/ZEV + $SE(3)$) | Phase 3 (CasADi NMPC) | **Phase 4 (DOB+CBF History-TQC)** |
|:---|:---:|:---:|:---:|:---:|
| **Total Flight Time ($T_f$)** | $13.66\,\text{s}$ | **$4.94\,\text{s}$** | $5.02\,\text{s}$ | $11.08\,\text{s}$ *(no heuristic flare)* |
| **Final Position Error** | $0.0483\,\text{m}$ | $0.0487\,\text{m}$ | $0.0497\,\text{m}$ | **$0.0499\,\text{m}$** ($< 0.05\,\text{m}$) |
| **Touchdown Velocity ($v_z$)** | $-0.1737\,\text{m/s}$ | $-0.1649\,\text{m/s}$ | $-0.1555\,\text{m/s}$ | **$-0.0487\,\text{m/s}$** *(ultra-soft)* |
| **Final Attitude Tilt Angle** | $0.00^\circ$ | $0.34^\circ$ | $0.20^\circ$ | **$0.08^\circ$** |
| **Minimum Altitude ($z_{\min}$)** | $0.0483\,\text{m}$ | $0.0481\,\text{m}$ | $0.0487\,\text{m}$ | $0.0266\,\text{m}$ ($\ge 0.0\,\text{m}$) |
| **Total Control Effort ($\int T^2 dt$)** | $1,307,237$ | **$495,970$** | $621,136$ | $1,081,190$ |
| **Total Input Impulse** | $21.83\,\text{N}\cdot\text{s}$ | **$14.75\,\text{N}\cdot\text{s}$** | $52.97\,\text{N}\cdot\text{s}$ | **$31.44\,\text{N}\cdot\text{s}$** *($41\%$ smoother than NMPC)* |
| **Mean Compute Time / Step** | $< 0.1\,\text{ms}$ | $< 0.1\,\text{ms}$ | $14.36\,\text{ms}$ | **`0.111 ms`** *(**$129\times$ faster than NMPC**)* |
| **Hard Safety Enforcement** | Heuristic clip | Heuristic saturation | Exact OCP constraints | **Closed-Form $O(1)$ Exponential CBF** |
| **Mission Success Status** | **SUCCESS** | **SUCCESS** | **SUCCESS** | **SUCCESS** |

### (3) Out-of-Distribution (OOD) Generalization Stress Suite (`OOD-A / B / C`)
Evaluated using the single trained checkpoint `models/tqc_best.zip` without any retuning:

| OOD Generalization Scenario | Result | Quantitative Metrics & Engineering Notes |
|:---|:---:|:---|
| **OOD-A: 20 Unseen Random 3D Starts, Targets & $\mathbf{v}_0$** | **20 / 20 (100.0%)** | Mean pos err **`0.0495 m`**, mean flight time `10.36 s` — confirms exact horizontal translation invariance |
| **OOD-C: Moving Landing Pad (`0.76 m/s`)** | **SUCCESS** | Flight time `10.76 s`, relative pos err **`0.0493 m`**, relative touchdown speed **`0.0690 m/s`** |
| **OOD-B: Multi-Waypoint Aerial Transit (`(-4,4,6) -> (3,-3,4) -> (0,0,0)`)** | **Partial (`0/2`)** | Approaches WP1 closely then stalls due to `z_norm = p[2]/12` correlation with ground landing (targeted in Phase 4.5) |

### (4) Severe Disturbance Robustness Showdown (`OOD-D`: Mass $\pm 18\%$ + 15–18 N Wind + Turbulence)
Both classical optimal controllers (ZEM/ZEV and CasADi NMPC) assume nominal dynamics ($m = 31.0\,\text{kg}$, zero wind) and suffer severe drift or ground crashes under unmodeled aerodynamic disturbances, whereas **Phase 4 DOB+CBF History-TQC** achieves **$4.7\times\text{–}6.9\times$ higher terminal precision**:

| Severe Disturbance Scenario | Phase 2 (ZEM/ZEV) | Phase 3 (CasADi NMPC) | **Phase 4 (DOB+CBF History-TQC)** |
|:---|:---:|:---:|:---:|
| **Heavy +18% (`36.6 kg`) + Crosswind (`15/-12/-3 N`)** | CRASH (`0.33 m`) | CRASH (`1.30 m`) | CRASH (`0.10 m`) |
| **Light -18% (`25.4 kg`) + Headwind (`-15/12/3 N`)** | MISS (`0.85 m`) | MISS (`0.80 m`) | CRASH (`0.06 m`) |
| **Nominal `31 kg` + Gale (`18/12/-4 N`, `5 N` gusts)** | CRASH (`0.22 m`) | CRASH (`0.22 m`) | **PASS (`0.05 m`)** |
| **Heavy +15% (`35.7 kg`) + Updraft (`-14/-14/5 N`)** | CRASH (`0.20 m`) | CRASH (`0.03 m`) | MISS (`0.13 m`) |
| **Overall Pass Rate / Mean Terminal Error** | `0/4` (`0.40 m`) | `0/4` (`0.59 m`) | **`1/4` (`0.085 m` — 4.7–6.9x more accurate)** |

### (5) Diagnostic Findings from Phase 4 Evaluation
1. **Why nominal TQC took `11.08 s` despite reaching near-pad by `4.5 s`**: `r_dock` peaks at $\mathbf{v} = \mathbf{0}$ rather than a desired soft-landing sink vector ($[0, 0, -0.14]^T$), encouraging an ultra-conservative $-0.0487\,\text{m/s}$ final descent, while a brief lateral overshoot at $t = 4.5\text{–}5.5\,\text{s}$ (`x = +0.329 m`) triggered the CBF $z_{\text{floor}} = 0.20\,\text{m}$ shelf (`+2.5 s`).
2. **Stochastic Loitering Trap in Stage 3 (`135k -> 210k`)**: Because `r_pos + r_dock = +1.00 >> |w_time| = 0.05`, hovering at $z \approx 0.23\text{–}0.43\,\text{m}$ yielded positive discounted return ($+73\text{–}+93$) with zero crash risk under uncompensated Stage 3 gusts, causing late-stage forgetting (`Score 176.9 -> -19.7`). Fixing this via strictly-negative running reward + DOB-in-loop training + Cosine LR decay is the exact focus of Phase 4.5.

---

## 9. How to Run

### (1) Setup Environment
```bash
# Install required Python packages (CasADi, PyTorch, Gymnasium, SB3, sb3-contrib)
pip install -r requirements.txt
```

### (2) Execute Unit Tests (`19 / 19 PASS`)
```bash
# Phase 1: Physical dynamics, visualization & animation integrity tests
python3 tests/test_dynamics.py
python3 tests/test_visualization.py
python3 tests/test_animation.py

# Phase 2: ZEM/ZEV analytical equivalence & SE(3) Lyapunov stability tests
python3 tests/test_zem_zev.py

# Phase 3: CasADi NMPC OCP feasibility, hard constraints & timing tests
python3 tests/test_nmpc.py

# Phase 4: Gym compliance, action cone, reward invariants, Exponential CBF & RLPD tests
python3 tests/test_rl.py
```

### (3) Run Simulations, RL Training & Interactive 3D Animations

#### 1. Phase 1: Baseline 3-Phase PID Simulation
```bash
python3 experiments/run_pid.py
python3 experiments/run_pid.py --animate        # Interactive macOS 3D GUI
python3 experiments/run_pid.py --save-anim      # Save results/pid_baseline_animation.mp4
```

#### 2. Phase 2: ZEM/ZEV Optimal Guidance Simulation
```bash
python3 experiments/run_zem_zev.py
python3 experiments/run_zem_zev.py --animate --speed 1.5
python3 experiments/run_zem_zev.py --save-anim  # Save results/zem_zev_animation.mp4
```

#### 3. Phase 3: CasADi Nonlinear Model Predictive Control (NMPC)
```bash
python3 experiments/run_nmpc.py                 # Generates plots & results/nmpc_animation.mp4
python3 experiments/run_nmpc.py --animate       # Interactive macOS 3D GUI
open results/nmpc_animation.mp4
```

#### 4. Phase 4: Goal-Conditioned History-TQC Training & 4-Way / OOD Evaluation
```bash
# Train Goal-Conditioned History-TQC from scratch (RLPD + BC/Critic warm-start + 3-stage curriculum)
python3 experiments/train_rl.py --timesteps 210000 --n-envs 4

# Evaluate best checkpoint (4-way nominal + OOD-A/B/C/D + plots + results/rl_tqc_animation.mp4)
python3 experiments/run_rl.py

# Fast nominal-only check or interactive macOS 3D animation window
python3 experiments/run_rl.py --skip-ood --animate

# Ablation check without Exponential CBF safety filter
python3 experiments/run_rl.py --no-cbf --skip-ood --no-anim

# Directly view generated MP4 animation on macOS
open results/rl_tqc_animation.mp4
```

---

## 10. Next Step: Phase 4.5 Refinement & Phase 5 Unified Benchmarking

1. **Phase 4.5 (Reward & Training Schedule Refinement)**:
   - Shift running reward baseline strictly negative (`r_pos_max + r_dock_max < |w_time|`) to eliminate Stage 3 stochastic loitering while preserving Zero-Suicide ($G_{\text{far\_hover}} = -25 \gg -100$).
   - Target a soft-landing sink vector $\mathbf{v}_{\text{des}} = \mathbf{v}_{\text{targ}} + [0, 0, -0.14]^T$ in `r_dock` with a fast-landing terminal bonus to reduce nominal flight time from `11.08 s` to `5.5–6.5 s`.
   - Enable DOB feedforward during Stage 2–3 training, add **Cosine Learning Rate Decay**, and decouple `z_above_target` for `100%` OOD-B multi-waypoint completion and `3/4–4/4` OOD-D severe disturbance passes.
2. **Phase 5 (Unified Benchmark & Publication Packaging)**:
   - Implement `experiments/benchmark_all.py` to generate overlaid 4-way 3D trajectories, 6-subplot comparative telemetry, disturbance robustness bar charts, and side-by-side animations.
