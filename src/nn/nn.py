import json
import os
import tempfile

import keras
import numpy as np
import pandas as pd
from scipy.special import erf, expit

from src.model.muscle_map import MuscleMap
from src.nn.nn_preprocessing import NnPreprocessing
from src.utils.metrics import compute_metrics, evaluate_samples, torque_errors
from src.utils.plotting import plot_cartesian, plot_parity

PREDICT_BATCH = 65536   # rows per step of the forward pass: bounded memory

# hidden functions in numpy, same as keras.activations (gelu: exact, with erf)
NUMPY_FUNCTION = {
    "relu": lambda x: np.maximum(x, 0.0),
    "gelu": lambda x: 0.5 * x * (1.0 + erf(x / np.sqrt(2.0))),
    "tanh": np.tanh,
    "silu": lambda x: x * expit(x),
    "sigmoid": expit,
}


HISTORY_CURVES = {"loss": "loss", "u_mse": "MSE u", "torque_mse": r"MSE torque [Nm$^2$]"}


def plot_histories(nets: dict, save_dir: str = None, show: bool = True) -> None:
    """Training of several networks {name: NeuralNetwork}, one plot per curve of HISTORY_CURVES (loss, MSE u,
    MSE torque) with one line per network; shorter trainings end earlier."""
    n = max(len(nn.history["epoch"]) for nn in nets.values())
    for key, label in HISTORY_CURVES.items():
        y = [np.pad(np.asarray(nn.history[key], float), (0, n - len(nn.history[key])), constant_values=np.nan)
             for nn in nets.values()]
        plot_cartesian(title=f"Training: {label}", x=np.arange(1, n + 1), y=y, labels=list(nets),
                       x_label="epoch", y_label=label, log_y=True, show=show,
                       save_path=None if save_dir is None else os.path.join(save_dir, f"training_{key}.png"))


def plot_torque_error_by(nets: dict, dataset, quantity: str = "rho", stat: str = "p95", bins: int = 20,
                         save_path: str = None, show: bool = True) -> None:
    """stat ("p95" or "mean") of the torque error in bins of quantity, one line per network {name: NeuralNetwork}.
    quantity: "rho", "W", a DoF name (angle) or "<dof>_dot" (velocity)."""
    first = next(iter(nets.values()))
    X, _ = first.predict_dataset(dataset)
    values, label = first._quantity(dataset, X, quantity)
    edges = np.linspace(values.min(), values.max(), bins + 1)
    plot_cartesian(title=f"Torque error ({stat}) against {label}", x=0.5 * (edges[1:] + edges[:-1]),
                   y=[_binned(nn.torque_errors(dataset)[1], values, edges)[stat] for nn in nets.values()],
                   labels=list(nets), x_label=label, y_label="torque error [Nm]", save_path=save_path, show=show)


def _binned(error, values, edges) -> dict:
    """Mean and p95 of error in the bins of values (NaN for an empty bin)."""
    which = np.clip(np.digitize(values, edges) - 1, 0, len(edges) - 2)
    groups = [error[which == b] for b in range(len(edges) - 1)]
    return {"mean": np.array([g.mean() if len(g) else np.nan for g in groups]),
            "p95": np.array([np.percentile(g, 95) if len(g) else np.nan for g in groups])}


def _to_builtin(value):
    """json.dump cannot write numpy types: numpy scalar -> Python number, array -> list."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


class NeuralNetwork:
    """Allocator (W, angle, velocity, torque) -> features (NnPreprocessing) -> MLP -> clip -> u.
    Same interface as OnlineSolver: get_activations and last (rho, saturated) for the logs of Simulation."""

    def __init__(self, nn_name: str, model: keras.Model, preprocessing: NnPreprocessing, muscle_names: list,
                 structure: dict, training: list = None, history: dict = None, metrics: dict = None):
        self.nn_name = nn_name
        self.model = model                      # Keras: features -> u_raw (no clip)
        self.pre = preprocessing
        self.muscle_names = list(muscle_names)
        self.structure = structure              # num_hidden_layers, hidden_units, hidden_function, seed
        self.training = training or []          # one dict per training call (one per round)
        self.history = history or {}            # one value per epoch: epoch, round, loss, ..., learning_rate
        self.metrics = metrics or {}            # e.g. {"test": {...}}
        self.last = {}
        self._layers = None                     # (kernel, bias) of the Dense layers, for the numpy forward pass

    @property
    def num_parameters(self) -> int:
        return self.model.count_params()

    @property
    def p_value(self) -> float:
        """p of the cost the network learnt: same name as OnlineSolver, read by Simulation."""
        return self.pre.p

    @property
    def rho_max(self) -> float:
        return self.pre.rho_max

    # ----- allocator -----
    def get_activations(self, W, theta, theta_dot, tau) -> np.ndarray:
        """u in [0, 1]: (M,) for one state (theta (n,)), (N, M) for theta (N, n)."""
        single = np.ndim(theta) == 1
        X, rho = self.pre.features(W, theta, theta_dot, tau)
        u = np.clip(self.predict_raw(X), 0.0, 1.0)
        self.last = dict(rho=float(rho[0]), saturated=bool(rho[0] >= self.pre.rho_max), iterations=np.nan)
        return u[0] if single else u

    def predict_raw(self, X) -> np.ndarray:
        """u_raw (before the clip) from the features X (N, F): forward pass in numpy, same result as the Keras
        model without its overhead per call (one controller step: tens of us instead of ms)."""
        if self._layers is None:
            self.sync_weights()
        hidden = NUMPY_FUNCTION[self.structure["hidden_function"]]
        X = np.asarray(X, dtype="float32")
        out = np.empty((len(X), self._layers[-1][1].shape[0]))
        for start in range(0, len(X), PREDICT_BATCH):
            h = X[start:start + PREDICT_BATCH]
            for kernel, bias in self._layers[:-1]:
                h = hidden(h @ kernel + bias)
            out[start:start + PREDICT_BATCH] = h @ self._layers[-1][0] + self._layers[-1][1]
        return out

    def sync_weights(self) -> None:
        """Read the weights of the Keras model for the numpy forward pass: after every training."""
        self._layers = [tuple(layer.get_weights()) for layer in self.model.layers
                        if isinstance(layer, keras.layers.Dense)]

    # ----- evaluation -----
    def predict_dataset(self, dataset) -> tuple:
        """Features X (N, F) and u = clip(u_raw) (N, M) at every sample of a dataset."""
        theta, theta_dot, _, _ = dataset.sample_states()
        X, _ = self.pre.features(dataset.W, theta, theta_dot, dataset.tau)
        return X, np.clip(self.predict_raw(X), 0.0, 1.0)

    def torque_errors(self, dataset) -> tuple:
        """Features X and torque error |K·(u_NN - u_solver)| [Nm] of every sample."""
        X, u = self.predict_dataset(dataset)
        return X, torque_errors(dataset.K[dataset.state], u, dataset.u)

    def evaluate(self, dataset) -> dict:
        """Errors on u and torque error on every sample of a dataset (e.g. the fixed test set)."""
        _, u = self.predict_dataset(dataset)
        return evaluate_samples(u, dataset.u, dataset.K[dataset.state])

    # ----- save / load -----
    def save(self, dir_nn: str) -> None:
        """{nn_name}.keras, _muscle_map.nc, _history.csv and _metadata.json (written last: a folder with
        a metadata file always holds a complete network)."""
        os.makedirs(dir_nn, exist_ok=True)
        files = {"model": f"{self.nn_name}.keras", "muscle_map": f"{self.nn_name}_muscle_map.nc",
                 "history": f"{self.nn_name}_history.csv"}
        self.model.save(os.path.join(dir_nn, files["model"]))
        self.pre.muscle_map.save_nc(os.path.join(dir_nn, files["muscle_map"]))
        pd.DataFrame(self.history).to_csv(os.path.join(dir_nn, files["history"]), index=False)

        metadata = {"nn_name": self.nn_name, "muscle_names": self.muscle_names,
                    "preprocessing": self.pre.to_dict(), "structure": self.structure,
                    "num_parameters": self.num_parameters, "training": self.training, "metrics": self.metrics,
                    "keras_version": keras.__version__, "keras_backend": keras.backend.backend(), "files": files}
        path_json = os.path.join(dir_nn, f"{self.nn_name}_metadata.json")
        with open(path_json + ".tmp", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=4, default=_to_builtin)
        os.replace(path_json + ".tmp", path_json)
        print(f"Neural network saved in: {dir_nn}")

    @classmethod
    def load(cls, dir_nn: str) -> "NeuralNetwork":
        json_files = [f for f in os.listdir(dir_nn) if f.endswith("_metadata.json")]
        if len(json_files) != 1:
            raise FileNotFoundError(f"Expected 1 '*_metadata.json' in {dir_nn}, found {json_files}")
        with open(os.path.join(dir_nn, json_files[0]), encoding="utf-8") as f:
            meta = json.load(f)
        files = meta["files"]
        model = keras.models.load_model(os.path.join(dir_nn, files["model"]), compile=False)
        muscle_map = MuscleMap.load(os.path.join(dir_nn, files["muscle_map"]))
        history = pd.read_csv(os.path.join(dir_nn, files["history"])).to_dict(orient="list")
        return cls(meta["nn_name"], model, NnPreprocessing(muscle_map, **meta["preprocessing"]),
                   meta["muscle_names"], meta["structure"], meta["training"], history, meta["metrics"])

    # ----- print -----
    def print_info(self) -> None:
        s = self.structure
        print(f"Neural network: {self.nn_name} ({self.num_parameters} param)")
        print(f"Structure: {s['num_hidden_layers']} x {s['hidden_units']} '{s['hidden_function']}', "
              f"seed {s['seed']}; {self.pre.n_features} features, {len(self.muscle_names)} outputs")
        print(f"Training: {len(self.training)} calls, {len(self.history.get('epoch', []))} epochs")
        for name, metrics in self.metrics.items():
            values = ", ".join(f"{k} {v:.4g}" for k, v in metrics.items() if isinstance(v, (int, float)))
            print(f"{name}: {values}")

    # ----- plots -----
    def plot_structure(self, save_path: str = None, show: bool = True) -> None:
        """Graph of the layers of the Keras model (features -> hidden layers -> u_raw; pre-processing and clip
        are outside the model). Needs pydot and Graphviz; without them use self.model.summary()."""
        to_file = save_path or os.path.join(tempfile.gettempdir(), f"{self.nn_name}_structure.png")
        os.makedirs(os.path.dirname(os.path.abspath(to_file)), exist_ok=True)
        image = keras.utils.plot_model(self.model, to_file=to_file, show_shapes=True, show_layer_names=True,
                                       show_layer_activations=True, rankdir="LR", dpi=150)
        if save_path is not None:
            print(f"Plot saved in: {save_path}")
        if show and image is not None:
            from IPython.display import display   # only in a notebook
            display(image)

    def plot_loss(self, save_path: str = None, show: bool = True) -> None:
        h = self.history
        plot_cartesian(title=f"{self.nn_name} ({self.num_parameters} param): training loss",
                       x=np.asarray(h["epoch"]), y=[np.asarray(h[k]) for k in ("loss", "u_mse", "torque_mse")],
                       labels=["loss", "MSE u", r"MSE torque [Nm$^2$]"], x_label="epoch", log_y=True,
                       spans=self._round_spans(), save_path=save_path, show=show)

    def plot_learning_rate(self, save_path: str = None, show: bool = True) -> None:
        plot_cartesian(title=f"{self.nn_name}: learning rate", x=np.asarray(self.history["epoch"]),
                       y=np.asarray(self.history["learning_rate"]), x_label="epoch", y_label="learning rate",
                       log_y=True, spans=self._round_spans(), save_path=save_path, show=show)

    def plot_parity(self, dataset, max_points: int = 20000, seed: int = 0,
                    save_path: str = None, show: bool = True) -> None:
        """u_NN against u of the solver, one panel per muscle; at most max_points random points drawn."""
        _, u = self.predict_dataset(dataset)
        metrics = compute_metrics(dataset.u, u)
        texts = [f"RMSE {a:.3f}   R² {b:.4f}" for a, b in zip(metrics["rmse_per_muscle"], metrics["r2_per_muscle"])]
        drawn = np.random.default_rng(seed).choice(len(u), size=min(max_points, len(u)), replace=False)
        M = u.shape[1]
        plot_parity(title=f"{self.nn_name} ({self.num_parameters} param): parity",
                    x=[[dataset.u[drawn, i] for i in range(M)]], y=[[u[drawn, i] for i in range(M)]],
                    subplot_titles=[f"u({i + 1}): {m}" for i, m in enumerate(self.muscle_names)],
                    texts=[texts], x_label="u solver", y_label="u NN", ncols=4, save_path=save_path, show=show)

    def plot_torque_error_by(self, dataset, quantity: str = "rho", bins: int = 20,
                             save_path: str = None, show: bool = True) -> None:
        """Mean and p95 of the torque error in bins of quantity: "rho" (requested torque), "W", or a DoF
        name for its angle ("<dof>") or velocity ("<dof>_dot")."""
        X, error = self.torque_errors(dataset)
        values, label = self._quantity(dataset, X, quantity)
        edges = np.linspace(values.min(), values.max(), bins + 1)
        binned = _binned(error, values, edges)
        plot_cartesian(title=f"{self.nn_name}: torque error against {label}", x=0.5 * (edges[1:] + edges[:-1]),
                       y=[binned["mean"], binned["p95"]], labels=["mean", "p95"], x_label=label,
                       y_label="torque error [Nm]", save_path=save_path, show=show)

    # ----- utils -----
    def _round_spans(self) -> list:
        """Grey band on the epochs of the odd rounds: where every round starts."""
        epoch, rounds = np.asarray(self.history["epoch"]), np.asarray(self.history["round"])
        return [(epoch[rounds == r].min() - 0.5, epoch[rounds == r].max() + 0.5, None, "tab:gray")
                for r in np.unique(rounds) if r % 2 == 1]

    def _quantity(self, dataset, X, quantity: str) -> tuple:
        n = self.pre.n_dofs
        if quantity == "rho":
            return (X[:, -1] + 1.0) / 2.0 * self.pre.rho_max, r"$\rho$"
        if quantity == "W":
            return dataset.W, "W"
        theta, theta_dot, _, _ = dataset.sample_states()
        for k, dof in enumerate(dataset.dof_names[:n]):
            if quantity == dof:
                return theta[:, k], f"{dof} [deg]"
            if quantity == f"{dof}_dot":
                return theta_dot[:, k], f"{dof} velocity [deg/s]"
        raise ValueError(f"quantity: 'rho', 'W', a DoF name or '<dof>_dot', got '{quantity}'")
