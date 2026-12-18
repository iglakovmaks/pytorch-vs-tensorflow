"""Compare eager training loops and a traced TensorFlow step on the same small CPU workload."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ["OMP_NUM_THREADS"] = "1"

import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import sklearn
import tensorflow as tf
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

tf.config.set_visible_devices([], "GPU")
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

SEED, EPOCHS, BATCH, RATE, RUNS = 42, 20, 64, 0.1, 6


def prepare():
    rng = np.random.default_rng(SEED)
    X, y = load_digits(return_X_y=True)
    X = X.astype("float32") / 16
    x, xt, y, yt = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    weights = [
        rng.normal(0, np.sqrt(2 / 64), (64, 32)).astype("float32"),
        np.zeros(32, dtype="float32"),
        rng.normal(0, np.sqrt(2 / 32), (32, 10)).astype("float32"),
        np.zeros(10, dtype="float32"),
    ]
    batches = []
    for _ in range(EPOCHS):
        order = rng.permutation(len(y))
        for i in range(0, len(y), BATCH):
            idx = order[i:i + BATCH]
            batches.append((x[idx], y[idx]))
    return batches, xt, yt, weights


def pytorch(weights):
    model = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
    with torch.no_grad():
        for param, value in zip(model.parameters(), weights):
            param.copy_(torch.from_numpy(value.T))
    optimizer = torch.optim.SGD(model.parameters(), lr=RATE)
    loss_fn = nn.CrossEntropyLoss()

    def step(x, y):
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()

    @torch.no_grad()
    def predict(x):
        return model(x).numpy()

    return step, predict


def tensorflow(weights, *, trace=False):
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(64,)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(10),
    ])
    model.set_weights(weights)
    optimizer = tf.keras.optimizers.SGD(learning_rate=RATE)
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    def step(x, y):
        with tf.GradientTape() as tape:
            loss = loss_fn(y, model(x, training=True))
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))

    if trace:
        # Trace once per model, outside timing. Both full and short batches
        # use this same graph. No momentum or learning rate schedule is used.
        step = tf.function(step, input_signature=[
            tf.TensorSpec([None, 64], tf.float32), tf.TensorSpec([None], tf.int64)
        ])
        step(tf.zeros((BATCH, 64)), tf.zeros(BATCH, dtype=tf.int64))
        model.set_weights(weights)
        optimizer.iterations.assign(0)

    def predict(x):
        return model(x, training=False).numpy()

    return step, predict


def benchmark():
    batches, xt, yt, weights = prepare()
    engines = {
        "PyTorch": (pytorch, torch.from_numpy),
        "TensorFlow": (tensorflow, tf.convert_to_tensor),
        "tf.function": (lambda w: tensorflow(w, trace=True), tf.convert_to_tensor),
    }
    prepared = {}
    initial = []
    for name, (build, convert) in engines.items():
        data = [(convert(x), convert(y)) for x, y in batches]
        test = convert(xt)
        prepared[name] = data, test
        step, predict = build(weights)
        initial.append(predict(test))
        for x, y in data[:10]:
            step(x, y)
    for logits in initial[1:]:
        np.testing.assert_allclose(initial[0], logits, atol=1e-5, rtol=1e-5)

    times = {key: [] for key in engines}
    performance = {}
    labels = {}
    for trial in range(RUNS):
        order = list(engines)
        start_index = trial % len(order)
        order = order[start_index:] + order[:start_index]
        for name in order:
            step, predict = engines[name][0](weights)
            data, test = prepared[name]
            start = perf_counter()
            for x, y in data:
                step(x, y)
            seconds = perf_counter() - start
            times[name].append(seconds)
            pred = predict(test).argmax(axis=1)
            if name in labels:
                np.testing.assert_array_equal(labels[name], pred)
            labels[name] = pred
            performance[name] = {
                "correct": int((pred == yt).sum()),
                "accuracy": float((pred == yt).mean()),
                "seconds": times[name],
                "median_seconds": median(times[name]),
            }
    return {
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "tensorflow": tf.__version__, "keras": tf.keras.__version__,
                     "numpy": np.__version__, "scikit-learn": sklearn.__version__},
        "system": [platform.system(), platform.release(), platform.machine()],
        "seed": SEED, "epochs": EPOCHS, "batch": BATCH, "lr": RATE,
        "steps": len(batches), "test_size": len(yt),
        "disagreements_vs_pytorch": {k: int((labels["PyTorch"] != v).sum())
                                      for k, v in labels.items() if k != "PyTorch"},
        "results": performance,
    }


if __name__ == "__main__":
    report = json.dumps(benchmark(), indent=2)
    print(report)
    Path(__file__).with_name("results.json").write_text(report + "\n")
