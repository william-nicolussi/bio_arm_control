"""Activation dynamics of the MuJoCo muscles and its compensation.

    act' = (u - act) / T_a(u, act),   T_a = tau_act (0.5 + 1.5 act)    if u > act
                                      T_a = tau_deact / (0.5 + 1.5 act)  otherwise

u: excitation (ctrl, the command of the brain), act: activation (state of the muscle). MuJoCo integrates act with
Euler, one step every timestep, and the force of a step uses act before the update.
The allocator gives the activations needed now; ActivationCompensator gives the excitations that bring the
activations there, from an internal copy of the dynamics fed with the excitations sent (efference copy): the
activations of MuJoCo are never read.
"""
import mujoco
import numpy as np


def time_constant(u, act, tau_act, tau_deact) -> np.ndarray:
    """T_a(u, act) [s] of each muscle."""
    k = 0.5 + 1.5 * np.asarray(act)
    return np.where(np.asarray(u) > act, tau_act * k, tau_deact / k)


def step(act, u, dt: float, tau_act, tau_deact) -> np.ndarray:
    """Activations after one step of dt [s] with the excitations u (Euler, as MuJoCo)."""
    return act + dt * (u - act) / time_constant(u, act, tau_act, tau_deact)


class ActivationCompensator:
    """Excitations that bring the estimated activations act_hat to the target with time constant t_c_ms.
    t_c_ms = timestep: the target in one step, when the muscle can get there; None: no compensation
    (u = target, act follows it with T_a). The excitations are clipped to the range of the muscle, so a
    deactivation is never faster than u = u_min allows."""

    def __init__(self, model: mujoco.MjModel, idx, act0, t_c_ms: float | None = 5.0):
        idx = np.asarray(idx)
        if np.any(model.actuator_dyntype[idx] != mujoco.mjtDyn.mjDYN_MUSCLE):
            raise ValueError("ActivationCompensator: muscle actuators only")
        prm = model.actuator_dynprm[idx]
        if np.any(prm[:, 2] != 0):
            raise ValueError("ActivationCompensator: tausmooth > 0 is not supported")
        self.tau_act, self.tau_deact = prm[:, 0].copy(), prm[:, 1].copy()
        limited = model.actuator_ctrllimited[idx].astype(bool)
        self.u_min = np.where(limited, np.maximum(model.actuator_ctrlrange[idx, 0], 0.0), 0.0)
        self.u_max = np.where(limited, np.minimum(model.actuator_ctrlrange[idx, 1], 1.0), 1.0)
        self.dt = model.opt.timestep
        self.t_c_ms = t_c_ms
        self.act_hat = np.array(act0, dtype=float)

    def get_u(self, act_target) -> np.ndarray:
        """Excitations to send now; act_hat moves with them."""
        act_target = np.asarray(act_target, dtype=float).reshape(self.act_hat.shape)
        if self.t_c_ms is None:
            u = act_target
        else:
            t_c = max(self.t_c_ms / 1000.0, self.dt)
            act_next = self.act_hat + (act_target - self.act_hat) * self.dt / t_c
            tau = time_constant(act_next, self.act_hat, self.tau_act, self.tau_deact)
            u = self.act_hat + tau * (act_next - self.act_hat) / self.dt
        u = np.clip(u, self.u_min, self.u_max)
        self.act_hat = step(self.act_hat, u, self.dt, self.tau_act, self.tau_deact)
        return u
