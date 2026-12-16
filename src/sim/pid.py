from collections import deque

import numpy as np


class PID:
    
    def __init__(self, K_P, K_I, K_D, n_dofs: int, dt_s: float, theta_0, delay_steps: int = 0):
        self.K_P, self.K_I, self.K_D = (np.broadcast_to(np.asarray(g, dtype=float), (n_dofs,)).copy()
                                        for g in (K_P, K_I, K_D))
        self.dt = dt_s
        self._angles = deque([theta_0] * (delay_steps + 1), maxlen=delay_steps + 1)   # [0]: delay_steps ago
        self._refs = deque([theta_0] * (delay_steps + 1), maxlen=delay_steps + 1)
        self.e_int = np.zeros(n_dofs)
        self._e_prev = None

    @property
    def theta_meas(self) -> np.ndarray:
        """The measured angle the PID sees: the one of delay_steps steps ago."""
        return self._angles[0]

    @property
    def tau_I(self) -> np.ndarray:
        """Integral part of the last feedback torque [Nm]."""
        return self.K_I * self.e_int

    def step(self, theta, theta_d) -> np.ndarray:
        """Feedback torque [Nm] (n,) from the angle and the reference of this step."""
        self._angles.append(theta)
        self._refs.append(theta_d)
        e = self._refs[0] - self._angles[0]
        self.e_int += e * self.dt
        e_dot = np.zeros_like(e) if self._e_prev is None else (e - self._e_prev) / self.dt
        self._e_prev = e
        return self.K_P * e + self.K_I * self.e_int + self.K_D * e_dot


def closed_loop_poles(I: float, b: float, K_P: float, K_I: float, K_D: float, T_a: float) -> np.ndarray:
    """Poles of 1 + C G = 0 for one DoF: G = 1 / ((I s^2 + b s)(1 + s T_a)), C = K_P + K_I/s + K_D s,
    gains per degree as in Simulation.run."""
    den = np.polymul(np.polymul([1, 0], [I, b, 0]), [T_a, 1])
    return np.roots(np.polyadd(den, np.rad2deg([K_D, K_P, K_I])))
