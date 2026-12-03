import time

import keras
import numpy as np

from src.nn.nn import NeuralNetwork

HIDDEN_FUNCTION = {
    "relu": keras.activations.relu,
    "gelu": keras.activations.gelu,
    "tanh": keras.activations.tanh,
    "silu": keras.activations.silu,
    "sigmoid": keras.activations.sigmoid,
}


class LearningRateLogger(keras.callbacks.Callback):
    """Learning rate at the end of every epoch: with a schedule Keras does not log it."""

    def __init__(self):
        super().__init__()
        self.values = []

    def on_epoch_end(self, epoch, logs=None):
        lr = self.model.optimizer.learning_rate
        self.values.append(float(keras.ops.convert_to_numpy(lr)))


class TrainingData(keras.utils.PyDataset):
    """Shuffled batches (features, [u | K]): K is stored once per state and copied only into the batch."""

    def __init__(self, X, u, K, state, batch_size: int, seed: int, **kwargs):
        super().__init__(**kwargs)
        self.X, self.u, self.state = X, u, state
        self.K = K.reshape(len(K), -1).astype("float32")
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(len(X))

    def __len__(self) -> int:
        return int(np.ceil(len(self.X) / self.batch_size))

    def __getitem__(self, i):
        rows = self.order[i * self.batch_size:(i + 1) * self.batch_size]
        return self.X[rows], np.concatenate([self.u[rows], self.K[self.state[rows]]], axis=1)

    def on_epoch_end(self):
        self.order = self.rng.permutation(len(self.X))


def losses(n: int, M: int, torque_weight: float) -> tuple:
    """loss = MSE(u_raw, u) + torque_weight * MSE(K·(clip(u_raw) - u)) [Nm^2]; y = [u | K flattened]."""
    ops = keras.ops

    def u_mse(y, u_raw):
        return ops.mean(ops.square(u_raw - y[:, :M]))

    def torque_mse(y, u_raw):
        K = ops.reshape(y[:, M:], (-1, n, M))
        du = ops.clip(u_raw, 0.0, 1.0) - y[:, :M]
        return ops.mean(ops.square(ops.sum(K * du[:, None, :], axis=-1)))

    def loss(y, u_raw):
        return u_mse(y, u_raw) + torque_weight * torque_mse(y, u_raw)

    return loss, u_mse, torque_mse


class NnGenerator:
    """Builds the MLP and trains it. Every call of train continues from the current weights, so the same
    network can be trained in rounds on a growing dataset (active learning)."""

    def __init__(self, preprocessing, muscle_names: list):
        self.pre = preprocessing
        self.muscle_names = list(muscle_names)
        self.nn = None

    def define_structure_nn(self, num_hidden_layers: int, hidden_units: int, hidden_function: str = "relu",
                            seed: int = 42, nn_name: str = "nn") -> NeuralNetwork:
        if hidden_function not in HIDDEN_FUNCTION:
            raise ValueError(f"hidden_function must be one of {list(HIDDEN_FUNCTION)}, got '{hidden_function}'")
        keras.utils.set_random_seed(seed)       # same seed -> same initial weights
        inputs = keras.Input(shape=(self.pre.n_features,), name="features")
        h = inputs
        for i in range(num_hidden_layers):
            h = keras.layers.Dense(hidden_units, activation=HIDDEN_FUNCTION[hidden_function], name=f"hidden_{i}")(h)
        u_raw = keras.layers.Dense(len(self.muscle_names), name="u_raw")(h)      # linear: clip outside

        structure = dict(num_hidden_layers=num_hidden_layers, hidden_units=hidden_units,
                         hidden_function=hidden_function, seed=seed)
        self.nn = NeuralNetwork(nn_name, keras.Model(inputs, u_raw), self.pre, self.muscle_names, structure)
        print(f"Structure: {num_hidden_layers} x {hidden_units} '{hidden_function}', "
              f"{self.pre.n_features} features -> {len(self.muscle_names)} outputs ({self.nn.num_parameters} param)")
        return self.nn

    def train(self, dataset, epochs: int, batch_size: int, learning_rate: float, lr_final_factor: float = 1e-2,
              torque_weight: float = 1e-3, verbose: int = 2, round_: int = None) -> NeuralNetwork:
        """Train on every sample of dataset, from the current weights: new Adam, cosine decay of the learning
        rate from learning_rate to learning_rate * lr_final_factor. The epochs are logged with round_
        (default: the last round of the dataset)."""
        if self.nn is None:
            raise RuntimeError("No network: call define_structure_nn() first")
        start = time.perf_counter()
        round_ = int(dataset.rounds.max()) if round_ is None else round_
        theta, theta_dot, _, _ = dataset.sample_states()
        X, _ = self.pre.features(dataset.W, theta, theta_dot, dataset.tau)
        data = TrainingData(X, dataset.u, dataset.K, dataset.state, batch_size, seed=len(self.nn.training))

        schedule = keras.optimizers.schedules.CosineDecay(learning_rate, decay_steps=epochs * len(data),
                                                          alpha=lr_final_factor)
        loss, u_mse, torque_mse = losses(self.pre.n_dofs, len(self.muscle_names), torque_weight)
        self.nn.model.compile(optimizer=keras.optimizers.Adam(learning_rate=schedule), loss=loss,
                              metrics=[u_mse, torque_mse])
        lr_logger = LearningRateLogger()
        fit = self.nn.model.fit(data, epochs=epochs, callbacks=[lr_logger], verbose=verbose).history
        self.nn.sync_weights()                  # the numpy forward pass uses the new weights

        # history: epochs numbered across all the calls
        h = self.nn.history
        first = len(h.get("epoch", [])) + 1
        new = {"epoch": list(range(first, first + epochs)), "round": [round_] * epochs,
               **{k: [float(v) for v in fit[k]] for k in ("loss", "u_mse", "torque_mse")},
               "learning_rate": lr_logger.values}
        for key, values in new.items():
            h.setdefault(key, []).extend(values)
        self.nn.training.append(dict(round=round_, samples=len(dataset), epochs=epochs,
                                     batch_size=batch_size, learning_rate=learning_rate,
                                     lr_final_factor=lr_final_factor, torque_weight=torque_weight,
                                     seconds=round(time.perf_counter() - start, 1)))
        print(f"Trained on {len(dataset)} samples, {epochs} epochs: final loss {h['loss'][-1]:.3e} "
              f"({time.perf_counter() - start:.0f} s)")
        return self.nn
