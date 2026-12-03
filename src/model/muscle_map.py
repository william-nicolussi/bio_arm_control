import itertools
import os

import numpy as np
import xarray as xr


def force_velocity(V, fvmax):
    """F_V of the MuJoCo muscle at the normalized velocity V (< 0 shortening): 0 at V <= -1, 1 at V = 0,
    fvmax at V >= fvmax - 1, two parabolas in between."""
    y = fvmax - 1.0
    return np.where(V <= -1.0, 0.0,
                    np.where(V <= 0.0, (V + 1.0) ** 2,
                             np.where(V <= y, fvmax - (y - V) ** 2 / y, fvmax)))


class MuscleMap:
    """tau_0 and K without MuJoCo, from tables on a uniform grid of the angles:
        tau_0(theta),  K(theta, theta_dot) = K(theta, 0) * F_V(V),  V = -r(theta)^T theta_dot / (L0 vmax).
    Only the angles need a table: the velocity enters through F_V, which is analytic.
    Same interface as Arm for OnlineSolver (n_dofs, get_tau0_K)."""

    def __init__(self, dof_names, muscle_names, axes, tau_0, k_0, r, v_scale, fvmax, model_name: str = ""):
        self.dof_names = tuple(dof_names)
        self.muscle_names = list(muscle_names)
        self.axes = [np.asarray(a, dtype=float) for a in axes]     # one uniform axis [deg] per DoF
        self.tau_0 = np.asarray(tau_0, dtype=float)                # (*grid, n)        [Nm]
        self.k_0 = np.asarray(k_0, dtype=float)                    # (*grid, n, M)     [Nm]   K at theta_dot = 0
        self.r = np.asarray(r, dtype=float)                        # (*grid, n, M)     [m]    moment arms
        self.v_scale = np.asarray(v_scale, dtype=float)            # (M,)              [m/s]  L0 * vmax
        self.fvmax = np.asarray(fvmax, dtype=float)                # (M,)
        self.model_name = model_name

        self.shape = np.array([len(a) for a in self.axes])
        if np.any(self.shape < 2):
            raise ValueError("every axis needs at least 2 points")
        for a in self.axes:
            if not np.allclose(np.diff(a), a[1] - a[0]):
                raise ValueError("the axes must be uniform")
        self.range_deg = np.array([[a[0], a[-1]] for a in self.axes])
        self._step = (self.range_deg[:, 1] - self.range_deg[:, 0]) / (self.shape - 1)
        # the three tables side by side: one interpolation per call
        grid = tuple(self.shape)
        self._table = np.concatenate([self.tau_0.reshape(grid + (-1,)), self.k_0.reshape(grid + (-1,)),
                                      self.r.reshape(grid + (-1,))], axis=-1)

    @classmethod
    def from_arm(cls, arm, points=81) -> "MuscleMap":
        """Tables read from MuJoCo on a uniform grid over the ranges of the DoFs: points per DoF (int or list)."""
        n = arm.n_dofs
        points = np.broadcast_to(np.asarray(points, dtype=int), (n,))
        axes = [np.linspace(lo, hi, p) for (lo, hi), p in zip(arm.range_deg, points)]
        shape = tuple(points)
        tau_0 = np.empty(shape + (n,))
        k_0 = np.empty(shape + (n, arm.n_muscles))
        r = np.empty_like(k_0)
        for index in np.ndindex(shape):
            theta = [axis[i] for axis, i in zip(axes, index)]
            tau_0[index], k_0[index] = arm.get_tau0_K(theta, np.zeros(n))
            r[index] = arm.get_moment_arms(theta)
        v_scale, fvmax = arm.muscle_velocity_scale()
        return cls(arm.dof_names, arm.muscle_names, axes, tau_0, k_0, r, v_scale, fvmax,
                   model_name=os.path.basename(arm.path_model))

    # ----- sizes -----
    @property
    def n_dofs(self) -> int:
        return len(self.dof_names)

    @property
    def n_muscles(self) -> int:
        return len(self.muscle_names)

    # ----- tau_0 and K -----
    def get_tau0_K(self, theta, theta_dot) -> tuple:
        """tau_0 (n,) and K (n, M) at one state, as Arm.get_tau0_K; theta [deg] and theta_dot [deg/s] (N, n)
        give (N, n) and (N, n, M). Angles outside the grid are saturated."""
        single = np.ndim(theta) == 1
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        theta_dot = np.atleast_2d(np.asarray(theta_dot, dtype=float))

        n, M = self.n_dofs, self.n_muscles
        values = self._interp(*self._cell(theta))
        tau_0 = values[:, :n]
        k_0 = values[:, n:n + n * M].reshape(-1, n, M)
        r = values[:, n + n * M:].reshape(-1, n, M)
        V = -np.einsum("knm,kn->km", r, np.deg2rad(theta_dot)) / self.v_scale
        K = k_0 * force_velocity(V, self.fvmax)[:, None, :]
        return (tau_0[0], K[0]) if single else (tau_0, K)

    def _cell(self, theta) -> tuple:
        """Lower node (N, n) of the cell of every point and position inside it (N, n) in [0, 1]."""
        x = np.clip((theta - self.range_deg[:, 0]) / self._step, 0.0, self.shape - 1)
        index = np.minimum(x.astype(int), self.shape - 2)
        return index, x - index

    def _interp(self, index, frac) -> np.ndarray:
        """Multilinear interpolation of the tables at N points: sum over the 2^n corners of the cell."""
        out = 0.0
        for corner in itertools.product((0, 1), repeat=self.n_dofs):
            corner = np.array(corner)
            weight = np.prod(np.where(corner, frac, 1.0 - frac), axis=1)
            out = out + weight[:, None] * self._table[tuple((index + corner).T)]
        return out

    # ----- check -----
    def errors(self, arm, theta, theta_dot) -> dict:
        """Errors [Nm] against MuJoCo at the states theta, theta_dot (N, n): for every point the largest
        |error| over the components of tau_0 and of K."""
        theta, theta_dot = np.atleast_2d(theta), np.atleast_2d(theta_dot)
        exact = [arm.get_tau0_K(a, b) for a, b in zip(theta, theta_dot)]
        tau_0, K = self.get_tau0_K(theta, theta_dot)
        return {"tau_0": np.abs(tau_0 - np.array([e[0] for e in exact])).max(axis=1),
                "K": np.abs(K - np.array([e[1] for e in exact])).max(axis=(1, 2))}

    # ----- save / load -----
    def save_nc(self, path_nc: str) -> None:
        grid = tuple(f"theta_{dof}" for dof in self.dof_names)
        coords = {**dict(zip(grid, self.axes)), "dof": list(self.dof_names), "muscle": self.muscle_names}
        ds = xr.Dataset({"tau_0": (grid + ("dof",), self.tau_0),
                         "k_0": (grid + ("dof", "muscle"), self.k_0),
                         "r": (grid + ("dof", "muscle"), self.r),
                         "v_scale": (("muscle",), self.v_scale),
                         "fvmax": (("muscle",), self.fvmax)},
                        coords=coords, attrs={"model_name": self.model_name})
        os.makedirs(os.path.dirname(os.path.abspath(path_nc)), exist_ok=True)
        ds.to_netcdf(path_nc + ".tmp")
        os.replace(path_nc + ".tmp", path_nc)         # a file on disk is always complete
        print(f"Muscle map saved in: {path_nc}")

    @classmethod
    def load(cls, path_nc: str) -> "MuscleMap":
        with xr.open_dataset(path_nc) as ds:
            dofs = [str(d) for d in ds["dof"].values]
            return cls(dofs, [str(m) for m in ds["muscle"].values],
                       [ds[f"theta_{dof}"].values for dof in dofs],
                       ds["tau_0"].values, ds["k_0"].values, ds["r"].values,
                       ds["v_scale"].values, ds["fvmax"].values, model_name=ds.attrs.get("model_name", ""))

    def __repr__(self) -> str:
        grid = " x ".join(str(s) for s in self.shape)
        return f"MuscleMap({self.n_dofs} DoFs, {self.n_muscles} muscles, grid {grid}, {self.model_name})"
