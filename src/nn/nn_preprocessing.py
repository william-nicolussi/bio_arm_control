import numpy as np

from src.model.solver import torque_coordinates

CHUNK = 50_000      # rows per step: K of the muscle map is (N, n, M), bounded memory


class NnPreprocessing:
    """Features of the network, 3n + 2 values in [-1, 1]:
        [ W^(1/(p-1)) | angles | velocities | z (n) | rho ]
    W^(1/(p-1)): u_rest(W) has an infinite slope at W = 0, a finite one in this variable.
    Angles over range_deg and velocities over +-max_theta_dot are scaled to [-1, 1] (saturated outside).
    z = rho d / |d| is the torque inside its zonotope (tau_0, K from the muscle map), saturated at rho_max."""

    def __init__(self, muscle_map, range_deg, max_theta_dot: float, p: float, rho_max: float):
        self.muscle_map = muscle_map
        self.range_deg = np.asarray(range_deg, dtype=float)       # (n, 2) range of the training data
        self.max_theta_dot = float(max_theta_dot)
        self.p = float(p)
        self.rho_max = float(rho_max)

    @property
    def n_dofs(self) -> int:
        return len(self.range_deg)

    @property
    def n_features(self) -> int:
        return 3 * self.n_dofs + 2

    # ----- features -----
    def features(self, W, theta, theta_dot, tau) -> tuple:
        """Features X (N, 3n+2) float32 and rho of the requested torque (N,); inputs (N,) / (N, n)."""
        theta, theta_dot, tau = (np.atleast_2d(np.asarray(v, dtype=float)) for v in (theta, theta_dot, tau))
        W = np.broadcast_to(np.asarray(W, dtype=float).reshape(-1), (len(theta),))
        X = np.empty((len(theta), self.n_features), dtype="float32")
        rho = np.empty(len(theta))
        for start in range(0, len(theta), CHUNK):
            rows = slice(start, start + CHUNK)
            tau_0, K = self.muscle_map.get_tau0_K(theta[rows], theta_dot[rows])
            z, rho[rows] = torque_coordinates(tau_0, K, tau[rows], self.rho_max)
            X[rows] = self.join(W[rows], theta[rows], theta_dot[rows], z)
        return X, rho

    def join(self, W, theta, theta_dot, z) -> np.ndarray:
        """Features from the physical state and the torque coordinates z."""
        lo, hi = self.range_deg[:, 0], self.range_deg[:, 1]
        w = 2.0 * np.clip(W, 0.0, 1.0) ** (1.0 / (self.p - 1.0)) - 1.0
        a = 2.0 * (np.clip(theta, lo, hi) - lo) / (hi - lo) - 1.0
        v = np.clip(theta_dot / self.max_theta_dot, -1.0, 1.0)
        rho = np.linalg.norm(z, axis=1)
        return np.column_stack([w, a, v, z, 2.0 * rho / self.rho_max - 1.0]).astype("float32")

    def split(self, X) -> tuple:
        """Inverse of join: W (N,), theta (N, n), theta_dot (N, n), z (N, n)."""
        n = self.n_dofs
        lo, hi = self.range_deg[:, 0], self.range_deg[:, 1]
        X = np.asarray(X, dtype=float)
        W = ((X[:, 0] + 1.0) / 2.0) ** (self.p - 1.0)
        theta = lo + (X[:, 1:1 + n] + 1.0) / 2.0 * (hi - lo)
        theta_dot = X[:, 1 + n:1 + 2 * n] * self.max_theta_dot
        return W, theta, theta_dot, X[:, 1 + 2 * n:1 + 3 * n]

    # ----- metadata -----
    def to_dict(self) -> dict:
        return {"range_deg": self.range_deg.tolist(), "max_theta_dot": self.max_theta_dot,
                "p": self.p, "rho_max": self.rho_max}
