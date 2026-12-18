"""Closed loop of the arm in MuJoCo, one step every millisecond:

    trajectory theta_d -> feedforward (inverse dynamics) + PID -> tau_req -> allocator -> act_target
    -> activation compensator -> u -> MuJoCo

1. Feedforward: the torque that follows theta_d (inverse dynamics).
2. Simulation: the run, its log and its analysis (metrics, replay, titles, video).
3. PID tuning: grid search of the gains (the PID itself and the poles of its loop: pid.py).

The allocator (OnlineSolver, NeuralNetwork, ...) is the only link with the muscles: a callable
get_activations(W, theta, theta_dot, tau_req) -> act_target, the activations of the controlled muscles.
The excitations u sent to MuJoCo come from ActivationCompensator (t_c_ms; None: u = act_target).
"""
import itertools
import time

import mujoco
import numpy as np
import pandas as pd

from src.model.activation_compensator import ActivationCompensator
from src.model.arm import HAND_BODY
from src.sim.pid import PID
from src.utils.html_generator import save_player_html
from src.utils.plotting import panel_frames, values_text
from src.utils.rendering import VIEWS, render_frames, side_by_side, sites_camera
from src.utils.video import frames_player, save_video

PER_DOF_COLUMNS = ["theta", "theta_meas", "theta_dot", "theta_d", "tau_req", "tau_ff", "tau_fb", "tau_I",
                   "tau_muscle", "tau_passive"]


# ======================================================================================================
# 1. Feedforward
# ======================================================================================================
def full_inertia(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Dense inertia matrix (nv, nv); the signature of mj_fullM changed in MuJoCo 4."""
    M = np.zeros((model.nv, model.nv))
    if hasattr(data, "qM"):
        mujoco.mj_fullM(model, M, data.qM)
    else:
        mujoco.mj_fullM(model, data, M)
    return M


def feedforward_torque(model: mujoco.MjModel, arm, traj) -> np.ndarray:
    """Torque (N, n) [Nm] the muscles must produce to follow theta_d: inverse dynamics projected on the DoFs,
        tau = B^T (M B theta_ddot + qfrc_bias - qfrc_passive)
    (inertia, Coriolis, gravity, joint damping). The constraint forces do no work along B, so they drop out.
    B is constant along the trajectory (linear couplings): no dB/dt term. The passive force of the muscles is
    in tau_0, so the allocator accounts for it. For the elbow (B = 1) this is mj_inverse."""
    data = mujoco.MjData(model)
    tau = np.empty_like(traj.theta_d)
    for k in range(len(traj.t)):
        q, B = arm.full_qpos(traj.theta_d[k])
        data.qpos[:] = q
        data.qvel[:] = B @ np.deg2rad(traj.theta_d_dot[k])
        mujoco.mj_forward(model, data)
        qacc = B @ np.deg2rad(traj.theta_d_ddot[k])
        tau[k] = B.T @ (full_inertia(model, data) @ qacc + data.qfrc_bias - data.qfrc_passive)
    return tau


# ======================================================================================================
# 2. Simulation
# ======================================================================================================
class Simulation:
    """One closed-loop run: the arm, the trajectory, the log (one row per step) and the parameters. Built by
    Simulation.run, or by simulation_io.load_simulations from a saved run."""

    def __init__(self, arm, traj, data: pd.DataFrame, params: dict, label: str = "solver"):
        self.arm = arm
        self.traj = traj
        self.data = data
        self.params = params        # W, p, K_P, K_I, K_D, delay_ms, feedforward, settled_start, t_c_ms
        self.label = label

    # ----- run -----
    @classmethod
    def run(cls, model: mujoco.MjModel, arm, allocator, W: float, traj, K_P, K_I, K_D, delay_ms: float = 0.0,
            feedforward: bool = True, settled_start: bool = True, t_c_ms: float | None = None,
            label: str = "solver", verbose: bool = True) -> "Simulation":
        """K_P [Nm/deg], K_I [Nm/(deg s)], K_D [Nm s/deg]: a number (same for every DoF) or one per DoF.
        feedforward: not for a step (infinite acceleration). settled_start: the activation states start at the
        solution of the first step (the arm already holds the start posture); otherwise at 0, and the arm moves
        until they rise. t_c_ms: time constant [ms] of the activations (ActivationCompensator; None: u = act_target).
        Controlled muscles: ctrl = u, the other muscles of the model: 0."""
        _check_run(model, arm, traj, feedforward)
        get_activations = _activation_function(allocator)
        n, idx, n_steps = arm.n_dofs, arm.muscle_indices, len(traj.t)
        tau_ff = feedforward_torque(model, arm, traj) if feedforward else np.zeros((n_steps, n))
        pid = PID(K_P, K_I, K_D, n, model.opt.timestep, traj.theta_d[0],
                  delay_steps=int(round(delay_ms / traj.resolution_ms)))

        # initial state: the start posture, the activations at rest or already holding it
        data = mujoco.MjData(model)
        data.qpos[:], _ = arm.full_qpos(traj.theta_d[0])
        if settled_start:
            data.act[idx] = get_activations(W, traj.theta_d[0], np.zeros(n), tau_ff[0])
        mujoco.mj_forward(model, data)
        compensator = ActivationCompensator(model, idx, data.act[idx], t_c_ms)

        has_hand = traj.hand_d is not None
        hand_id = model.body(HAND_BODY).id if has_hand else None
        columns = _log_columns(arm, has_hand)
        log = np.full((n_steps, len(columns)), np.nan)

        for k in range(n_steps):
            # 1. measure  2. torque: feedforward + PID  3. allocation: activations  4. excitations
            theta, theta_dot = arm.controlled_state(data.qpos, data.qvel)
            tau_fb = pid.step(theta, traj.theta_d[k])
            tau_req = tau_ff[k] + tau_fb
            act_target = np.asarray(get_activations(W, theta, theta_dot, tau_req), dtype=float).reshape(-1)
            if not np.all(np.isfinite(act_target)):
                if verbose:
                    print(f"[warning] NaN activations at t = {traj.t[k]:g} ms: simulation stopped")
                break
            u = compensator.get_u(act_target)
            data.ctrl[:] = 0.0
            data.ctrl[idx] = u

            # 5. log (torques of the muscles and passive torques projected on the DoFs)
            _, B = arm.full_qpos(theta)
            info = getattr(allocator, "last", None) or {}
            hand = [*data.xpos[hand_id], *traj.hand_d[k]] if has_hand else []
            log[k] = [*theta, *pid.theta_meas, *theta_dot, *traj.theta_d[k], *tau_req, *tau_ff[k], *tau_fb,
                      *pid.tau_I, *(B.T @ data.qfrc_actuator), *(B.T @ data.qfrc_passive),
                      info.get("rho", np.nan), info.get("saturated", np.nan), info.get("iterations", np.nan),
                      *hand, *act_target, *u, *data.act[idx]]

            # 6. MuJoCo: one step with these excitations
            mujoco.mj_step(model, data)

        df = pd.DataFrame(log, columns=columns)
        df.insert(0, "t", traj.t)
        df.insert(1, "phase", traj.phase)
        params = dict(W=float(W), p=getattr(allocator, "p_value", None), K_P=pid.K_P.tolist(),
                      K_I=pid.K_I.tolist(), K_D=pid.K_D.tolist(), delay_ms=float(delay_ms),
                      feedforward=bool(feedforward), settled_start=bool(settled_start), t_c_ms=t_c_ms)
        return cls(arm, traj, df, params, label)

    # ----- data -----
    @property
    def t(self) -> np.ndarray:
        return self.data["t"].to_numpy()

    @property
    def has_hand(self) -> bool:
        return "hand_x" in self.data

    def dofs(self, name: str) -> np.ndarray:
        """(N, n): the column name_<dof> of every DoF, e.g. dofs("theta")."""
        return self.data[[f"{name}_{d}" for d in self.arm.dof_names]].to_numpy()

    def muscles(self, prefix: str = "u") -> np.ndarray:
        """(N, M) of every controlled muscle: act_target (allocator), u (excitation sent) or act (activation
        state). Runs saved before the compensator have no act_target: there u is the allocator."""
        return self.data[[f"{prefix}_{m}" for m in self.arm.muscle_names]].to_numpy()

    @property
    def hand(self) -> np.ndarray:
        """Hand (N, n): its controlled coordinates (trajectory.HAND_AXES) [m] from the shoulder."""
        return self.arm.to_subject(self.data[["hand_x", "hand_y", "hand_z"]].to_numpy())[:, :self.traj.n_dofs]

    @property
    def hand_d(self) -> np.ndarray:
        """Reference of the hand (N, n), as hand. From the trajectory: also for simulations saved before the
        column hand_d_z."""
        return self.traj.hand_d_subject

    # ----- metrics -----
    def hand_error_mm(self) -> np.ndarray:
        """Distance [mm] between hand and reference: in the plane (planar arm), in space (spatial arm)."""
        return 1000 * np.linalg.norm(self.hand - self.hand_d, axis=1)

    def vertical_drift_mm(self) -> np.ndarray:
        """Height of the hand [mm] from its height at the start: how much the plane of the arm is not flat."""
        z = self.data["hand_z"].to_numpy()
        return 1000 * (z - z[0])

    def vertical_error_mm(self) -> np.ndarray:
        """Height of the hand [mm] from the height of the reference (the hand at theta_d)."""
        return 1000 * (self.data["hand_z"].to_numpy() - self.traj.hand_d[:, 2])

    def hand_speed_cm_s(self, reference: bool = False) -> np.ndarray:
        position = self.hand_d if reference else self.hand
        return 100 * np.linalg.norm(np.gradient(position, self.t / 1000.0, axis=0), axis=1)

    def summary(self) -> dict:
        """Errors on the angles (what the PIDs control) and, with a hand, on the hand."""
        valid = self.data.dropna(subset=[f"theta_{d}" for d in self.arm.dof_names])
        row = {}
        moving = valid["phase"].isin(["move", "locked"]).to_numpy()
        for j, d in enumerate(self.arm.dof_names):
            theta = valid[f"theta_{d}"].to_numpy()
            e = valid[f"theta_d_{d}"].to_numpy() - theta
            end, start = self.traj.theta_end_deg[j], self.traj.theta_start_deg[j]
            direction = np.sign(end - start) or 1.0
            row[f"final angle {d} [deg]"] = theta[-1]
            row[f"final error {d} [deg]"] = e[-1]
            row[f"overshoot {d} [deg]"] = max(0.0, np.max(direction * (theta - end))) if end != start else np.nan
            row[f"RMS error {d} [deg]"] = np.sqrt(np.mean(e ** 2))
            row[f"max error {d} [deg]"] = np.abs(e).max()
            if moving.any():
                row[f"RMS error move+locked {d} [deg]"] = np.sqrt(np.mean(e[moving] ** 2))
            row[f"final tau_req {d} [Nm]"] = valid[f"tau_req_{d}"].iloc[-1]
        if self.has_hand:
            error = self.hand_error_mm()
            row["max hand error [mm]"] = np.nanmax(error)
            row["final hand error [mm]"] = error[np.isfinite(error)][-1]
        if self.has_hand and self.traj.n_dofs == 2:       # out of the plane: only the planar arm has a plane
            row["max vertical error [mm]"] = np.nanmax(np.abs(self.vertical_error_mm()))
            row["z excursion [mm]"] = np.nanmax(self.vertical_drift_mm()) - np.nanmin(self.vertical_drift_mm())
        row["rho max"] = self.data["rho"].max()
        row["saturated steps"] = int(np.nansum(self.data["saturated"]))
        row["stopped at [ms]"] = valid["t"].iloc[-1] if len(valid) < len(self.data) else np.nan
        return row

    # ----- replay: allocators compared on the same inputs -----
    def replay(self, allocator) -> pd.DataFrame:
        """allocator fed open loop with the inputs logged in this run (W, angles, velocities, tau_req): the same
        inputs for every allocator, so only the allocation differs. Per step: u, the torque error
        |tau_0 + K·u - tau_req| [Nm] with tau_0, K of the arm (MuJoCo), rho and the time of the call [us].
        On saturated steps the error is the part of tau_req out of reach, for every allocator."""
        get_activations = _activation_function(allocator)
        valid = self.data.dropna(subset=[f"theta_{d}" for d in self.arm.dof_names])
        theta, theta_dot, tau_req = (valid[[f"{name}_{d}" for d in self.arm.dof_names]].to_numpy()
                                     for name in ("theta", "theta_dot", "tau_req"))
        W = self.params["W"]
        get_activations(W, theta[0], theta_dot[0], tau_req[0])          # first call: compilation, not timed
        u = np.empty((len(valid), self.arm.n_muscles))
        error, rho, time_us = (np.empty(len(valid)) for _ in range(3))
        for k in range(len(valid)):
            start = time.perf_counter()
            u[k] = np.asarray(get_activations(W, theta[k], theta_dot[k], tau_req[k])).reshape(-1)
            time_us[k] = 1e6 * (time.perf_counter() - start)
            rho[k] = (getattr(allocator, "last", None) or {}).get("rho", np.nan)
            tau_0, K = self.arm.get_tau0_K(theta[k], theta_dot[k])
            error[k] = np.linalg.norm(tau_0 + K @ u[k] - tau_req[k])
        df = pd.DataFrame(u, columns=[f"u_{m}" for m in self.arm.muscle_names])
        df.insert(0, "t", valid["t"].to_numpy())
        df.insert(1, "phase", valid["phase"].to_numpy())
        df.insert(2, "torque_err", error)
        df.insert(3, "rho", rho)
        df.insert(4, "time_us", time_us)
        return df

    # ----- titles -----
    @property
    def params_title(self) -> str:
        p = self.params
        title = f"W={p['W']:g}"
        if p.get("p") is not None:
            title += f", p={p['p']:g}"
        title += f", $K_P$={values_text(p['K_P'])}, $K_I$={values_text(p['K_I'])}, $K_D$={values_text(p['K_D'])}"
        if p["delay_ms"] > 0:
            title += f", delay={p['delay_ms']:g} ms"
        if p["feedforward"]:
            title += ", ff"
        if p.get("t_c_ms") is not None:
            title += f", $T_c$={p['t_c_ms']:g} ms"
        return title

    @property
    def title(self) -> str:
        return f"{self.traj.name} {self.traj.angles_text()}, {self.params_title}"

    def __repr__(self) -> str:
        return f"Simulation({self.label}: {self.title}, {len(self.data)} steps)"

    # ----- video and player -----
    def view_frames(self, model: mujoco.MjModel, step_ms: float = 1000.0 / 120.0, view="top",
                    height: int = 480, width: int = 480, panels: bool = True, show_phases: bool = True,
                    quality: str = "fast") -> tuple:
        """Frames of every view and of the plots, separately: ({name: frames}, t [ms]), one frame every step_ms
        of simulation. Views: the arm with the controlled muscles from light blue (activation 0) to red
        (activation 1) and, with a hand, its reference (black) and the target (green). "plots" (panels=True): the
        joint angles and the hand speed (with a hand), drawn up to the time of the frame.
        view: "top", "front", "side" (rendering.view_camera), the name of a camera of the model, or an MjvCamera,
        or a list of them. quality: "fast", "normal", "full" (rendering.QUALITY).
        The posture is rebuilt from the logged angles with Arm.full_qpos."""
        df = self.data.dropna(subset=[f"theta_{d}" for d in self.arm.dof_names])   # the run may stop early
        t = df["t"].to_numpy()
        t_frames = np.arange(t[0], t[-1] + 1e-9, step_ms)
        rows = np.clip(np.searchsorted(t, t_frames), 0, len(t) - 1)

        theta = df[[f"theta_{d}" for d in self.arm.dof_names]].to_numpy()[rows]
        qpos = np.array([self.arm.full_qpos(th)[0] for th in theta])
        act = df[[f"act_{m}" for m in self.arm.muscle_names]].to_numpy()[rows]
        idx = self.arm.muscle_indices
        if np.any(model.actuator_trntype[idx] != mujoco.mjtTrn.mjTRN_TENDON):
            act, tendons = None, None       # no tendon to colour
        else:
            tendons = model.actuator_trnid[idx, 0]

        steps = df.index.to_numpy()[rows]          # rows of the trajectory
        markers = [(self.traj.hand_d[steps], 0.010, (0.05, 0.05, 0.05, 1.0)),
                   (self.traj.hand_end, 0.014, (0.1, 0.75, 0.2, 0.8))] if self.has_hand else []

        views = list(view) if isinstance(view, (list, tuple)) else [view]
        layers = {}
        for i, v in enumerate(views):
            name = v if isinstance(v, str) else f"camera_{i}"
            layers[name] = render_frames(model, qpos, self._camera(v, model, qpos), height, width, act, tendons,
                                         markers, quality)
        if panels:
            layers["plots"] = panel_frames(t_frames, self._video_panels(df), title=self.title,
                                           spans=self.traj.spans if show_phases else None, height_px=height)
        return layers, t_frames

    def video_frames(self, model: mujoco.MjModel, step_ms: float = 1000.0 / 120.0, **kwargs) -> tuple:
        """The frames of view_frames side by side, as one image per time: (frames, t [ms]). kwargs: view,
        height, width, panels, show_phases, quality (see view_frames)."""
        layers, t = self.view_frames(model, step_ms=step_ms, **kwargs)
        return [side_by_side(images) for images in zip(*layers.values())], t

    def save_video(self, model: mujoco.MjModel, path: str, fps: int = 30, slowdown: float = 4.0,
                   hold_s: float = 1.0, **kwargs) -> None:
        """mp4. slowdown: 4 = 4 times slower than the simulation. kwargs: as view_frames."""
        frames, _ = self.video_frames(model, step_ms=1000.0 / fps / slowdown, **kwargs)
        save_video(frames, path, fps=fps, hold_s=hold_s)

    def player(self, model: mujoco.MjModel, step_ms: float = 10.0, fps: int = 30, **kwargs):
        """Player in the notebook with play / pause and a time slider, one frame every step_ms of simulation.
        Last line of a cell to show it (in a loop: display(...)). kwargs: as view_frames."""
        frames, t = self.video_frames(model, step_ms=step_ms, **kwargs)
        return frames_player(frames, t, fps=fps)

    def save_player(self, model: mujoco.MjModel, path: str, step_ms: float = 10.0, fps: int = 30, **kwargs) -> None:
        """The player as a standalone HTML file (open it in a browser, no Python needed), with every view and
        the plots kept apart: in the page, checkboxes show or hide each of them. kwargs: as view_frames."""
        layers, t = self.view_frames(model, step_ms=step_ms, **kwargs)
        save_player_html(layers, path, t, fps=fps, title=f"{self.traj.name} {self.traj.angles_text()}")

    def _camera(self, view, model: mujoco.MjModel, qpos):
        """"top", "front", "side" (Trajectory.camera; without a hand: on the sites of the model in the postures
        qpos), the name of a camera of the model, or an MjvCamera."""
        if not (isinstance(view, str) and view in VIEWS):
            return view
        return self.traj.camera(view) if self.has_hand else sites_camera(model, qpos, view, self.arm.subject_axes[1])

    def _video_panels(self, df) -> list:
        t = df["t"].to_numpy()
        panels = [dict(title=f"{d} angle", ylabel="[deg]", x=t,
                       curves=[(df[f"theta_d_{d}"].to_numpy(), r"$\theta_d$", "k", "--"),
                               (df[f"theta_{d}"].to_numpy(), "simulation", "C0", "-")])
                  for d in self.arm.dof_names]
        if not self.has_hand:
            return panels
        steps = df.index.to_numpy()
        hand, hand_d = self.hand[steps], self.hand_d[steps]
        speed = [100 * np.linalg.norm(np.gradient(p, t / 1000.0, axis=0), axis=1) for p in (hand_d, hand)]
        panels.append(dict(title="hand speed", ylabel="[cm/s]", x=t,
                           curves=[(speed[0], "reference", "k", "--"), (speed[1], "simulation", "C0", "-")]))
        return panels


def _check_run(model: mujoco.MjModel, arm, traj, feedforward: bool) -> None:
    """The trajectory fits the model (timestep) and the arm (DoFs); no feedforward for a step."""
    dt = model.opt.timestep
    if not np.isclose(traj.dt_s, dt):
        raise ValueError(f"trajectory resolution = {traj.resolution_ms:g} ms, MuJoCo timestep = {dt * 1000:g} ms")
    if traj.n_dofs != arm.n_dofs:
        raise ValueError(f"the trajectory has {traj.n_dofs} DoFs, the arm {arm.n_dofs}")
    if feedforward and traj.kind == "step":
        raise ValueError("no feedforward for a step: its acceleration is infinite")


def _activation_function(allocator):
    """get_activations(W, theta, theta_dot, tau_req) -> u: the method of an allocator object, or the allocator
    itself if it is a function."""
    return allocator.get_activations if hasattr(allocator, "get_activations") else allocator


def _log_columns(arm, has_hand: bool) -> list:
    """Columns of the log of Simulation.run, in the order of its rows (t and phase are added at the end)."""
    dofs, muscles = arm.dof_names, arm.muscle_names
    return ([f"{name}_{d}" for name in PER_DOF_COLUMNS for d in dofs] + ["rho", "saturated", "iterations"]
            + (["hand_x", "hand_y", "hand_z", "hand_d_x", "hand_d_y", "hand_d_z"] if has_hand else [])
            + [f"act_target_{m}" for m in muscles] + [f"u_{m}" for m in muscles] + [f"act_{m}" for m in muscles])


# ======================================================================================================
# 3. PID tuning
# ======================================================================================================
def pid_grid_search(model: mujoco.MjModel, arm, allocator, W: float, traj, K_P_values, K_I_values, K_D_values,
                    delay_ms: float = 0.0, feedforward: bool = True, settled_start: bool = True,
                    t_c_ms: float | None = None, last_ms: float = 200.0) -> pd.DataFrame:
    """Every combination of the gains (each value: a number for every DoF, or one per DoF). Errors on all the
    DoFs together: rms, overshoot (largest of the DoFs), final_err (mean |e| in the last last_ms).
    Sorted by rms; NaN if the run stopped."""
    n_last = int(round(last_ms / traj.resolution_ms))
    rows = []
    combos = list(itertools.product(K_P_values, K_I_values, K_D_values))
    for i, (kp, ki, kd) in enumerate(combos, 1):
        sim = Simulation.run(model, arm, allocator, W, traj, kp, ki, kd, delay_ms=delay_ms,
                             feedforward=feedforward, settled_start=settled_start, t_c_ms=t_c_ms, verbose=False)
        e = sim.dofs("theta_d") - sim.dofs("theta")
        if np.isnan(e).any():
            rms = overshoot = final_err = np.nan
        else:
            rms = np.sqrt(np.mean(e ** 2))
            direction = np.sign(traj.theta_end_deg - traj.theta_start_deg)
            overshoot = max(0.0, np.max(direction * (sim.dofs("theta") - traj.theta_end_deg)))
            final_err = np.mean(np.abs(e[-n_last:]))
        rows.append(dict(K_P=kp, K_I=ki, K_D=kd, rms=rms, overshoot=overshoot, final_err=final_err))
        print(f"\r{i}/{len(combos)}", end="")
    print()
    return pd.DataFrame(rows).sort_values("rms", na_position="last").reset_index(drop=True)
