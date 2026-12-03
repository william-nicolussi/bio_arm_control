import os
import time

import numpy as np
import xarray as xr

from src.model.solver import OnlineSolver, torque_from_coordinates


class Dataset:
    """Labelled samples for the network.
    Per state (S): theta [deg], theta_dot [deg/s], tau_0 (S, n), K (S, n, M) from MuJoCo.
    Per sample (N): state index, W, requested torque tau (N, n) [Nm], u (N, M) of the solver,
    round that added it (0 = base dataset)."""

    def __init__(self, theta, theta_dot, tau_0, K, state, W, tau, u, rounds,
                 dof_names, muscle_names, p: float, rho_max: float):
        self.theta, self.theta_dot = np.asarray(theta, float), np.asarray(theta_dot, float)
        self.tau_0, self.K = np.asarray(tau_0, float), np.asarray(K, float)
        self.state = np.asarray(state, dtype=np.int64)
        self.W, self.tau = np.asarray(W, float), np.asarray(tau, float)
        self.u = np.asarray(u, dtype="float32")
        self.rounds = np.asarray(rounds, dtype=np.int64)
        self.dof_names, self.muscle_names = list(dof_names), list(muscle_names)
        self.p, self.rho_max = float(p), float(rho_max)

    def __len__(self) -> int:
        return len(self.state)

    @property
    def n_states(self) -> int:
        return len(self.theta)

    @property
    def megabytes(self) -> float:
        arrays = (self.theta, self.theta_dot, self.tau_0, self.K, self.state, self.W, self.tau, self.u, self.rounds)
        return sum(a.nbytes for a in arrays) / 1e6

    def sample_states(self) -> tuple:
        """theta, theta_dot, tau_0, K of every sample (N, ...)."""
        s = self.state
        return self.theta[s], self.theta_dot[s], self.tau_0[s], self.K[s]

    # ----- combine -----
    def append(self, other: "Dataset") -> "Dataset":
        cat = np.concatenate
        return Dataset(cat([self.theta, other.theta]), cat([self.theta_dot, other.theta_dot]),
                       cat([self.tau_0, other.tau_0]), cat([self.K, other.K]),
                       cat([self.state, other.state + self.n_states]), cat([self.W, other.W]),
                       cat([self.tau, other.tau]), cat([self.u, other.u]), cat([self.rounds, other.rounds]),
                       self.dof_names, self.muscle_names, self.p, self.rho_max)

    def subset(self, rows, round_: int = None) -> "Dataset":
        """The samples in rows, with only their states; round_ replaces their round."""
        states, state = np.unique(self.state[rows], return_inverse=True)
        rounds = self.rounds[rows] if round_ is None else np.full(len(state), round_)
        return Dataset(self.theta[states], self.theta_dot[states], self.tau_0[states], self.K[states],
                       state, self.W[rows], self.tau[rows], self.u[rows], rounds,
                       self.dof_names, self.muscle_names, self.p, self.rho_max)

    # ----- save / load -----
    def save_nc(self, path_nc: str) -> None:
        ds = xr.Dataset({"theta": (("state", "dof"), self.theta), "theta_dot": (("state", "dof"), self.theta_dot),
                         "tau_0": (("state", "dof"), self.tau_0), "K": (("state", "dof", "muscle"), self.K),
                         "state_index": (("sample",), self.state), "W": (("sample",), self.W),
                         "tau": (("sample", "dof"), self.tau), "u": (("sample", "muscle"), self.u),
                         "round": (("sample",), self.rounds)},
                        coords={"dof": self.dof_names, "muscle": self.muscle_names},
                        attrs={"p": self.p, "rho_max": self.rho_max})
        os.makedirs(os.path.dirname(os.path.abspath(path_nc)), exist_ok=True)
        ds.to_netcdf(path_nc + ".tmp")
        os.replace(path_nc + ".tmp", path_nc)
        print(f"Dataset saved in: {path_nc} ({len(self)} samples, {self.megabytes:.1f} MB)")

    @classmethod
    def load(cls, path_nc: str) -> "Dataset":
        with xr.open_dataset(path_nc) as ds:
            v = {name: ds[name].values for name in ds.data_vars}
            return cls(v["theta"], v["theta_dot"], v["tau_0"], v["K"], v["state_index"], v["W"], v["tau"],
                       v["u"], v["round"], [str(d) for d in ds["dof"].values],
                       [str(m) for m in ds["muscle"].values], ds.attrs["p"], ds.attrs["rho_max"])

    def __repr__(self) -> str:
        return (f"Dataset({len(self)} samples, {self.n_states} states, rounds {self.rounds.min()}..{self.rounds.max()}, "
                f"{self.megabytes:.1f} MB)")


class Sampler:
    """New labelled samples, drawn in the feature space of the network and mapped back to physical units:
    uniform (W^(1/(p-1)), angles, velocities, z uniform in the zonotope with edge_power = 1, more points near
    its boundary with edge_power > 1), or around given points. Labels: OnlineSolver with MuJoCo (exact tau_0, K)."""

    def __init__(self, arm, preprocessing, edge_power: float = 1.0, per_state: int = 20, seed: int = 0):
        self.arm = arm
        self.pre = preprocessing
        self.solver = OnlineSolver(arm, preprocessing.p, rho_max=preprocessing.rho_max)
        self.edge_power = edge_power
        self.per_state = per_state                   # samples sharing one state: one MuJoCo call
        self.rng = np.random.default_rng(seed)

    def uniform(self, n_samples: int, round_: int = 0) -> Dataset:
        n, rng = self.arm.n_dofs, self.rng
        n_states = int(np.ceil(n_samples / self.per_state))
        state = np.repeat(np.arange(n_states), self.per_state)[:n_samples]
        X = np.zeros((n_samples, self.pre.n_features))
        X[:, 0] = rng.uniform(-1.0, 1.0, n_samples)
        X[:, 1:1 + 2 * n] = rng.uniform(-1.0, 1.0, (n_states, 2 * n))[state]
        direction = rng.normal(size=(n_samples, n))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        rho = self.pre.rho_max * rng.uniform(size=n_samples) ** (1.0 / (n * self.edge_power))
        X[:, 1 + 2 * n:1 + 3 * n] = direction * rho[:, None]
        return self._label(X, state, round_)

    def around(self, X_centres, per_centre: int, sigma: float, round_: int) -> Dataset:
        """per_centre samples around every row of X_centres (features), Gaussian with std sigma in
        feature units; every new sample has its own state."""
        n = self.arm.n_dofs
        X = np.repeat(np.asarray(X_centres, float), per_centre, axis=0)
        X += sigma * self.rng.normal(size=X.shape)
        X[:, :1 + 2 * n] = np.clip(X[:, :1 + 2 * n], -1.0, 1.0)
        z = X[:, 1 + 2 * n:1 + 3 * n]
        X[:, 1 + 2 * n:1 + 3 * n] = z * np.minimum(1.0, self.pre.rho_max / np.linalg.norm(z, axis=1))[:, None]
        return self._label(X, np.arange(len(X)), round_)

    def _label(self, X, state, round_: int) -> Dataset:
        start = time.perf_counter()
        W, theta, theta_dot, z = self.pre.split(X)
        first = np.unique(state, return_index=True)[1]          # one row per state
        theta, theta_dot = theta[first], theta_dot[first]
        tau_0, K = zip(*(self.arm.get_tau0_K(a, b) for a, b in zip(theta, theta_dot)))
        tau_0, K = np.array(tau_0), np.array(K)
        tau = torque_from_coordinates(tau_0[state], K[state], z)
        u = np.array([self.solver.solve(tau_0[s], K[s], t, w) for s, t, w in zip(state, tau, W)])
        print(f"  {len(state)} samples labelled in {time.perf_counter() - start:.1f} s")
        return Dataset(theta, theta_dot, tau_0, K, state, W, tau, u, np.full(len(state), round_),
                       self.arm.dof_names, self.arm.muscle_names, self.pre.p, self.pre.rho_max)
