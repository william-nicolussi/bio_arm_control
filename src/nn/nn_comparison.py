"""Comparison of several networks saved by NeuralNetwork.save: one table with structure, training and
metrics, and plots with one series per network. The drawing is done by src/utils/plotting.py."""

import os

import numpy as np
import pandas as pd

from src.nn.nn import NeuralNetwork
from src.utils.metrics import compute_metrics
from src.utils.plotting import plot_cartesian, plot_parity


# ----- find and load -----
def find_nn_dirs(root: str) -> list:
    """Every folder under root (root included) that contains a *_metadata.json: one saved network each."""
    dirs = [folder.replace("\\", "/") for folder, _, files in os.walk(root)
            if any(f.endswith("_metadata.json") for f in files)]
    return sorted(dirs)


def load_nns(dirs: list) -> dict:
    """{name: NeuralNetwork} of the folders, in the same order. The name is nn_name, or the folder if two
    networks have the same nn_name. A folder that cannot be loaded is skipped with a warning."""
    nns = {}
    for dir_nn in dirs:
        try:
            nn = NeuralNetwork.load(dir_nn)
        except Exception as err:    # one broken folder must not stop the whole comparison
            print(f"[warning] {dir_nn} skipped: {type(err).__name__}: {err}")
            continue
        name = nn.nn_name if nn.nn_name not in nns else dir_nn
        nns[name] = nn
    print(f"{len(nns)}/{len(dirs)} networks loaded")
    return nns


# ----- table -----
def comparison_table(nns: dict, lut=None) -> pd.DataFrame:
    """One row per network: structure, training, final loss and the scalar metrics saved with it
    (train_*, val_*). With lut, also the metrics on its grid (lut_*), computed now."""
    rows = {}
    for name, nn in nns.items():
        row = {"layers": nn.num_hidden_layers, "units": nn.hidden_units,
               "hidden": nn.hidden_function, "output": nn.output_function,
               "params": nn.num_parameters, "epochs": nn.epochs, "lr": nn.learning_rate,
               "final loss": nn.history["loss"][-1]}
        row.update(_scalars("train", nn.train_metrics))
        row.update(_scalars("val", nn.validation_metrics))
        if lut is not None:
            row.update(_scalars("lut", nn.evaluate(lut)))
        rows[name] = row
    return pd.DataFrame.from_dict(rows, orient="index")


# ----- plots -----
def plot_histories(nns: dict, key: str = "loss", log_y: bool = True,
                   save_path: str = None, show: bool = True) -> None:
    """One curve per network of history[key] ("loss", "mae", "learning_rate") against the epoch.
    Networks trained for fewer epochs simply end earlier."""
    curves = {name: np.asarray(nn.history[key], dtype=float) for name, nn in nns.items() if key in nn.history}
    if not curves:
        raise ValueError(f"no network has '{key}' in its history")
    n_epochs = max(len(curve) for curve in curves.values())
    plot_cartesian(title=f"Training: {key}",
                   x=np.arange(1, n_epochs + 1),
                   y=[np.pad(curve, (0, n_epochs - len(curve)), constant_values=np.nan)
                      for curve in curves.values()],
                   labels=[f"{name} ({nns[name].num_parameters} param)" for name in curves],
                   x_label="epoch", y_label=key, log_y=log_y, legend_max_cols=2,
                   save_path=save_path, show=show)


def plot_parity_comparison(nns: dict, lut, w: float = None, velocity: float = None, raw: bool = False,
                           max_points: int = 5000, seed: int = 0,
                           save_path: str = None, show: bool = True) -> None:
    """u of every network against u of the LUT, one panel per muscle, one color per network.
    w, velocity: only the grid values nearest to them (None = all). raw=True: u_raw, the output before
    the clip, to see how much the clip corrects. RMSE on all the selected points; the same max_points
    random points are drawn for every network."""
    first = next(iter(nns.values()))
    if any(list(nn.muscles_names) != list(lut.muscles_names) for nn in nns.values()):
        raise ValueError("the networks and the LUT do not have the same muscles")

    # selection: one W and/or one velocity of the grid (None = all of them)
    iw, iv, selection = slice(None), slice(None), []
    if w is not None:
        iw = int(np.argmin(np.abs(lut.w - w)))
        selection.append(f"W = {lut.w[iw]:g}")
    if velocity is not None:
        iv = int(np.argmin(np.abs(lut.theta_dot - velocity)))
        selection.append(f"velocity = {lut.theta_dot[iv]:g} deg/s")
    n_outputs = lut.activations.shape[-1]
    u_target = lut.activations[iw, :, iv].reshape(-1, n_outputs)
    drawn = np.random.default_rng(seed).choice(len(u_target), size=min(max_points, len(u_target)),
                                               replace=False)

    x, y, labels, texts = [], [], [], []
    for name, nn in nns.items():
        u = nn._predict_grid(lut)                       # u_raw (n_W, A, V, T, M)
        if not raw:
            u = np.clip(u, 0.0, 1.0)
        u = u[iw, :, iv].reshape(-1, n_outputs)
        metrics = compute_metrics(u_target, u)
        x.append([u_target[drawn, i] for i in range(n_outputs)])
        y.append([u[drawn, i] for i in range(n_outputs)])
        labels.append(f"{name} ({nn.num_parameters} param)")
        texts.append([f"RMSE {rmse:.3f}" for rmse in metrics["rmse_per_muscle"]])

    # u_raw can go outside [0, 1]: the axes follow the data
    limits = (0.0, 1.0)
    if raw:
        drawn_values = np.concatenate([np.ravel(series) for series in y])
        limits = (min(0.0, float(drawn_values.min())), max(1.0, float(drawn_values.max())))

    plot_parity(title=f"Parity{' (u_raw)' if raw else ''}: {', '.join(selection) if selection else 'whole grid'}",
                x=x, y=y, labels=labels,
                subplot_titles=[f"u({i + 1}): {m}" for i, m in enumerate(first.muscles_names)],
                texts=texts, x_label="u LUT", y_label="u_raw NN" if raw else "u NN", limits=limits,
                save_path=save_path, show=show)


# ----- helpers -----
def _scalars(prefix: str, metrics: dict) -> dict:
    """Only the scalar metrics, with a prefix: the per-muscle vectors stay in the metadata files."""
    return {f"{prefix}_{name}": value for name, value in (metrics or {}).items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)}
