import json
import os
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from src.nn.nn import NeuralNetwork
from src.utils.metrics import torque_errors
from src.utils.plotting import plot_cartesian, plot_parity, plot_scatter

HISTORY_FILE = "active_learning.csv"
PARITY_DIR = "parity"           # one CSV per round: pool sample + selected points, for the plots


@dataclass
class ActiveLearningConfig:
    # stop: the first criterion met ends the loop
    max_rounds: int = 8              # 1. number of rounds
    target_p95_Nm: float = 0.2       # 2. p95 of the torque error on the test set reached
    min_improvement: float = 0.05    # 3. relative improvement of that p95 below min_improvement ...
    patience: int = 2                #    ... for patience rounds in a row
    max_megabytes: float = 100.0     # 4. the dataset would exceed this size
    # new points, every round
    pool_size: int = 50_000          # fresh labelled points where the error is measured
    hard_fraction: float = 0.02      # hardest part of the pool: added, and centres of new points
    per_hard: int = 10               # new samples around every centre
    sigma: float = 0.05              # std of the perturbation, feature units ([-1, 1])
    parity_samples: int = 5000       # random pool points saved every round (plus all the selected ones)
    add_points: bool = True          # False: control run, the same rounds of training without new points
    # training, every round, from the current weights
    epochs: int = 20
    batch_size: int = 1024
    learning_rate: float = 3e-4
    lr_final_factor: float = 1e-2
    torque_weight: float = 1e-3


def active_learning(generator, sampler, dataset, test, config: ActiveLearningConfig, dir_run: str,
                    verbose: int = 0) -> tuple:
    """Rounds of: torque error on a fresh pool -> the hardest points of the pool and samples around them are
    added to the dataset -> training from the current weights -> metrics on the fixed test set.
    generator.nn must already be trained on dataset (round 0). The pool chooses the points, the test set only
    measures. In dir_run: config.json, active_learning.csv (one row per round, rewritten every round),
    parity/round_XX.csv (pool of the round: solver against network, selected points marked),
    the best network (lowest test p95) and the final dataset.
    Returns (best network, also put in generator.nn, dataset, history DataFrame)."""
    os.makedirs(dir_run, exist_ok=True)
    with open(os.path.join(dir_run, "config.json"), "w") as f:
        json.dump(asdict(config), f, indent=4)
    nn = generator.nn
    dir_nn = os.path.join(dir_run, "best_network")

    metrics = nn.evaluate(test)
    rows = [_row(0, dataset, metrics, pool_errors=None, added=0, epochs=len(nn.history["epoch"]), seconds=0.0)]
    best, stale = metrics["torque_err_p95_Nm"], 0
    _save(nn, rows, dir_run, dir_nn, metrics)
    reason = "max_rounds"

    for r in range(1, config.max_rounds + 1):
        if best <= config.target_p95_Nm:
            reason = "target"
            break
        start = time.perf_counter()
        print(f"\n----- round {r} -----")
        pool = sampler.uniform(config.pool_size, round_=r)
        X, u_pool = nn.predict_dataset(pool)
        pool_errors = torque_errors(pool.K[pool.state], u_pool, pool.u)
        hard = np.argsort(pool_errors)[-max(1, int(config.hard_fraction * len(pool))):]
        _save_parity(dir_run, r, pool, X, u_pool, pool_errors, hard, config.parity_samples)
        if config.add_points:
            new = pool.subset(hard).append(sampler.around(X[hard], config.per_hard, config.sigma, round_=r))
            if dataset.megabytes + new.megabytes > config.max_megabytes:
                reason = "max_megabytes"
                break
            dataset = dataset.append(new)
        generator.train(dataset, config.epochs, config.batch_size, config.learning_rate, config.lr_final_factor,
                        config.torque_weight, verbose=verbose, round_=r)

        metrics = nn.evaluate(test)
        rows.append(_row(r, dataset, metrics, pool_errors, len(new) if config.add_points else 0,
                         len(nn.history["epoch"]),
                         time.perf_counter() - start))
        p95 = metrics["torque_err_p95_Nm"]
        print(f"pool p95 {rows[-1]['pool_torque_p95_Nm']:.3f} Nm (before training) | "
              f"test p95 {p95:.3f} Nm | {len(dataset)} samples, {dataset.megabytes:.1f} MB")
        stale = 0 if p95 < best * (1.0 - config.min_improvement) else stale + 1
        if p95 < best:
            best = p95
            _save(nn, rows, dir_run, dir_nn, metrics)
        else:
            _save(nn, rows, dir_run, None)
        if best <= config.target_p95_Nm:
            reason = "target"
            break
        if stale >= config.patience:
            reason = "no_improvement"
            break

    rows[-1]["stop"] = reason
    _save(nn, rows, dir_run, None)
    dataset.save_nc(os.path.join(dir_run, "dataset.nc"))
    print(f"\nActive learning stopped: {reason}. Best test p95 {best:.3f} Nm, network in {dir_nn}")
    generator.nn = NeuralNetwork.load(dir_nn)       # weights and history of the best round
    return generator.nn, dataset, pd.DataFrame(rows)


def _row(r: int, dataset, metrics: dict, pool_errors, added: int, epochs: int, seconds: float) -> dict:
    pool = {"pool_torque_p95_Nm": np.nan, "pool_torque_max_Nm": np.nan} if pool_errors is None else \
        {"pool_torque_p95_Nm": float(np.percentile(pool_errors, 95)), "pool_torque_max_Nm": float(pool_errors.max())}
    return {"round": r, "samples": len(dataset), "megabytes": round(dataset.megabytes, 2), "added": added,
            "epochs_total": epochs, **pool,
            "test_rmse_u": metrics["rmse"], "test_max_error_u": metrics["max_error"],
            "test_torque_mean_Nm": metrics["torque_err_mean_Nm"], "test_torque_p95_Nm": metrics["torque_err_p95_Nm"],
            "test_torque_max_Nm": metrics["torque_err_max_Nm"], "seconds": round(seconds, 1), "stop": ""}


def _save(nn, rows: list, dir_run: str, dir_nn: str = None, test_metrics: dict = None) -> None:
    pd.DataFrame(rows).to_csv(os.path.join(dir_run, HISTORY_FILE), index=False)
    if dir_nn is not None:
        nn.metrics["test"] = {k: v for k, v in test_metrics.items() if isinstance(v, float)}
        nn.save(dir_nn)


def _save_parity(dir_run: str, r: int, pool, X, u, errors, hard, n_samples: int) -> None:
    """Pool of round r, network before the training of the round: a random sample (in_sample) and every
    selected point (selected), with the inputs, and u and torque [Nm] of solver and network."""
    sample = np.random.default_rng(r).choice(len(pool), size=min(n_samples, len(pool)), replace=False)
    rows = np.union1d(sample, hard)
    theta, theta_dot, tau_0, K = pool.sample_states()
    tau_solver = tau_0[rows] + np.einsum("knm,km->kn", K[rows], pool.u[rows])
    tau_nn = tau_0[rows] + np.einsum("knm,km->kn", K[rows], u[rows])
    columns = {"in_sample": np.isin(rows, sample), "selected": np.isin(rows, hard),
               "torque_err_Nm": errors[rows], "W": pool.W[rows], "rho": (X[rows, -1] + 1.0) / 2.0 * pool.rho_max}
    for k, dof in enumerate(pool.dof_names):
        columns[dof], columns[f"{dof}_dot"] = theta[rows, k], theta_dot[rows, k]
        columns[f"tau_solver_{dof}"], columns[f"tau_nn_{dof}"] = tau_solver[:, k], tau_nn[:, k]
    for i, muscle in enumerate(pool.muscle_names):
        columns[f"u_solver_{muscle}"], columns[f"u_nn_{muscle}"] = pool.u[rows, i], u[rows, i]
    os.makedirs(os.path.join(dir_run, PARITY_DIR), exist_ok=True)
    pd.DataFrame(columns).to_csv(os.path.join(dir_run, PARITY_DIR, f"round_{r:02d}.csv"), index=False)


def load_parity(dir_run: str, round_: int) -> pd.DataFrame:
    return pd.read_csv(os.path.join(dir_run, PARITY_DIR, f"round_{round_:02d}.csv"))


def saved_rounds(dir_run: str) -> list:
    folder = os.path.join(dir_run, PARITY_DIR)
    return sorted(int(f[6:8]) for f in os.listdir(folder) if f.startswith("round_")) if os.path.isdir(folder) else []


def load_history(dir_run: str) -> pd.DataFrame:
    history = pd.read_csv(os.path.join(dir_run, HISTORY_FILE))
    history["stop"] = history["stop"].fillna("")
    return history


def plot_history(histories, title: str = "Active learning", save_dir: str = None, show: bool = True) -> None:
    """Test torque error (p95 and mean) and dataset size against the round, one line per run.
    histories: one DataFrame of load_history, or {name: DataFrame}."""
    histories = {title: histories} if isinstance(histories, pd.DataFrame) else histories
    n = max(len(h) for h in histories.values())
    for key, label, log_y in (("test_torque_p95_Nm", "test torque error p95 [Nm]", True),
                              ("test_torque_mean_Nm", "test torque error mean [Nm]", True),
                              ("megabytes", "dataset [MB]", False)):
        y = [np.pad(h[key].to_numpy(dtype=float), (0, n - len(h)), constant_values=np.nan) for h in histories.values()]
        plot_cartesian(title=f"{title}: {label}", x=np.arange(n), y=y, labels=list(histories), x_label="round",
                       y_label=label, log_y=log_y, show=show,
                       save_path=None if save_dir is None else os.path.join(save_dir, f"al_{key}.png"))


def plot_parity_round(dir_run: str, round_: int, muscles: list = None, title: str = None,
                      save_path: str = None, show: bool = True) -> None:
    """Round round_: u of the network (before the training of the round) against u of the solver on the pool,
    random sample and selected points in two colours. RMSE and R² on the random sample only (unbiased).
    muscles: names, default all of them."""
    df = load_parity(dir_run, round_)
    names = muscles or [c[len("u_solver_"):] for c in df.columns if c.startswith("u_solver_")]
    groups = [df["in_sample"].to_numpy(), df["selected"].to_numpy()]
    x = [[df[f"u_solver_{m}"].to_numpy()[g] for m in names] for g in groups]
    y = [[df[f"u_nn_{m}"].to_numpy()[g] for m in names] for g in groups]
    texts = [[], [""] * len(names)]
    for a, b in zip(x[0], y[0]):
        rmse = np.sqrt(np.mean((b - a) ** 2))
        texts[0].append(f"RMSE {rmse:.3f}   R² {1 - np.sum((b - a) ** 2) / np.sum((a - a.mean()) ** 2):.4f}")
    plot_parity(title=title or f"Round {round_}: pool against the network of round {round_ - 1}", x=x, y=y,
                labels=["pool (random sample)", "selected by the validator"], subplot_titles=names, texts=texts,
                x_label="u solver", y_label="u NN", point_size=4, alpha=0.4, ncols=min(4, len(names)),
                save_path=save_path, show=show)


def plot_errors_round(dir_run: str, round_: int, quantity: str = "rho", title: str = None,
                      save_path: str = None, show: bool = True) -> None:
    """Round round_: torque error of every saved pool point against quantity ("rho", "W", a DoF name,
    "<dof>_dot"), selected points in another colour: the validator takes the errors above a threshold."""
    df = load_parity(dir_run, round_)
    groups = [df["in_sample"].to_numpy() & ~df["selected"].to_numpy(), df["selected"].to_numpy()]
    plot_scatter(title=title or f"Round {round_}: torque error of the network of round {round_ - 1}",
                 x=[df[quantity].to_numpy()[g] for g in groups], y=[df["torque_err_Nm"].to_numpy()[g] for g in groups],
                 labels=["pool (random sample)", "selected by the validator"], x_label=quantity,
                 y_label="torque error [Nm]", log_y=True, save_path=save_path, show=show)


def plot_selection_by(dir_run: str, quantity: str = "rho", bins: int = 20, rounds: list = None,
                      title: str = None, save_path: str = None, show: bool = True) -> None:
    """Where the validator adds points: share [%] of the selected points in bins of quantity ("rho", "W", a DoF
    name, "<dof>_dot"), one curve per round, against the share of the pool (dashed)."""
    rounds = rounds or saved_rounds(dir_run)
    if not rounds:
        print(f"{dir_run}: no parity files (run made before they were saved): nothing to plot")
        return
    frames = {r: load_parity(dir_run, r) for r in rounds}
    values = np.concatenate([df[quantity].to_numpy() for df in frames.values()])
    edges = np.linspace(values.min(), values.max(), bins + 1)

    def share(v):
        return 100.0 * np.histogram(v, edges)[0] / max(len(v), 1)

    first = frames[rounds[0]]
    y = [share(first.loc[first["in_sample"], quantity].to_numpy())]
    y += [share(df.loc[df["selected"], quantity].to_numpy()) for df in frames.values()]
    plot_cartesian(title=title or f"Points added by the validator, by {quantity}", x=0.5 * (edges[1:] + edges[:-1]),
                   y=y, labels=["pool"] + [f"selected, round {r}" for r in rounds],
                   colors=["k"] + [f"C{i}" for i in range(len(rounds))], linestyles=["--"] + ["-"] * len(rounds),
                   x_label=quantity, y_label="share of the points [%]", save_path=save_path, show=show)
