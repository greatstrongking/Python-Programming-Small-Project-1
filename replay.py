"""Task 4 extension: replay the 301 saved classifier states as an animation.

The saved arrays are a softmax model over standardized petal measurements:
``logits = z @ weights[e] + biases[e]``. This script rebuilds the supplied
train/validation split and scaler, checks the saved states against the recorded
accuracy history, then writes three outputs:

- ``outputs/learning_replay.gif``  — one frame every 10 epochs
- ``outputs/replay_keyframes.png`` — six epochs as a static contact sheet
- ``outputs/replay_curves.png``    — train/validation accuracy with the
  keyframes and the best epoch marked

No model is trained here: every frame comes from the saved weights and biases.
"""
from pathlib import Path
import csv

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import draw_frame

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
KEY_EPOCHS = (0, 10, 25, 50, 125, 300)


def load_split():
    """Rebuild exactly the split and scaler that main.py uses."""
    iris = load_iris()
    X = iris.data[:, 2:4]
    y = iris.target
    train, val = train_test_split(
        np.arange(len(y)), test_size=0.3, stratify=y, random_state=42)
    scaler = StandardScaler().fit(X[train])
    return X, y, train, val, scaler


def load_states():
    saved = np.load(ROOT / "data" / "learning_states.npz")
    with open(ROOT / "data" / "learning_history.csv", encoding="utf-8") as handle:
        history = list(csv.DictReader(handle))
    return saved["weights"], saved["biases"], history


def build_mesh():
    """The same probe limits as main.py, in raw centimetres."""
    xx, yy = np.meshgrid(np.linspace(0.6, 7.3, 160), np.linspace(-0.1, 2.8, 120))
    return xx, yy, np.c_[xx.ravel(), yy.ravel()]


def state_at(epoch, weights, biases, scaler, history):
    return {
        "weights": weights[epoch],
        "biases": biases[epoch],
        "scaler": scaler,
        "epoch": epoch,
        "val_accuracy": float(history[epoch]["val_accuracy"]),
    }


def accuracy(weights, biases, scaler, X, y, rows):
    """Accuracy of every saved epoch on the given rows."""
    z = scaler.transform(X[rows])
    return (z @ weights + biases).argmax(1) == y[rows]


def check_history(weights, biases, scaler, X, y, train, val, history):
    """The saved states must reproduce the recorded training history."""
    expected_train = np.array([float(r["train_accuracy"]) for r in history])
    expected_val = np.array([float(r["val_accuracy"]) for r in history])
    got_train = np.array([accuracy(weights[e], biases[e], scaler, X, y, train).mean()
                          for e in range(len(history))])
    got_val = np.array([accuracy(weights[e], biases[e], scaler, X, y, val).mean()
                        for e in range(len(history))])
    diff = max(np.abs(got_train - expected_train).max(),
               np.abs(got_val - expected_val).max())
    print(f"history check: {len(history)} epochs, max accuracy difference {diff:.2e}")
    if diff > 1e-6:
        raise SystemExit("saved states do not reproduce learning_history.csv")
    return got_train, got_val


def render_frame(ax, epoch, weights, biases, scaler, history, grid, shape, X, y):
    draw_frame(ax, state_at(epoch, weights, biases, scaler, history),
               grid, shape, X, y)
    ax.tick_params(labelsize=7)
    ax.set_xlabel(ax.get_xlabel(), fontsize=8)
    ax.set_ylabel(ax.get_ylabel(), fontsize=8)


def keyframes(weights, biases, scaler, history, grid, shape, X, y):
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.4), layout="constrained")
    for ax, epoch in zip(axes.ravel(), KEY_EPOCHS):
        render_frame(ax, epoch, weights, biases, scaler, history, grid, shape, X, y)
    fig.savefig(OUT / "replay_keyframes.png", dpi=150)
    plt.close(fig)
    print("SAVED replay_keyframes.png")


def curves(history):
    epochs = np.array([float(r["epoch"]) for r in history])
    train_acc = np.array([float(r["train_accuracy"]) for r in history])
    val_acc = np.array([float(r["val_accuracy"]) for r in history])
    best = int(np.argmax(val_acc))

    fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
    ax.plot(epochs, train_acc, color="#4C72B0", lw=1.6, label="train accuracy")
    ax.plot(epochs, val_acc, color="#DD8452", lw=1.6, label="validation accuracy")
    ax.scatter([epochs[best]], [val_acc[best]], s=40, color="#C44E52", zorder=5)
    ax.annotate(f"best val {val_acc[best]:.3f} @ epoch {int(epochs[best])}",
                xy=(epochs[best], val_acc[best]), xytext=(epochs[best] + 8, 0.72),
                fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.8))
    for epoch in KEY_EPOCHS:
        ax.axvline(epoch, color="#888888", lw=0.6, alpha=0.45)
    ax.set_xlim(0, epochs.max() + 4)
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy")
    ax.set_title("Saved-state replay: accuracy per epoch")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(alpha=0.2)
    fig.savefig(OUT / "replay_curves.png", dpi=160)
    plt.close(fig)
    print("SAVED replay_curves.png")
    return best, val_acc[best], train_acc[-1], val_acc[-1]


def animation(weights, biases, scaler, history, grid, shape, X, y):
    frames = list(range(0, len(history), 10))
    fig, ax = plt.subplots(figsize=(5.6, 4.3), layout="constrained")

    def update(epoch):
        ax.clear()
        render_frame(ax, epoch, weights, biases, scaler, history, grid, shape, X, y)

    ani = FuncAnimation(fig, update, frames=frames, blit=False)
    ani.save(OUT / "learning_replay.gif", writer=PillowWriter(fps=6), dpi=85)
    plt.close(fig)
    print(f"SAVED learning_replay.gif ({len(frames)} frames)")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X, y, train, val, scaler = load_split()
    weights, biases, history = load_states()
    xx, yy, grid = build_mesh()
    shape = xx.shape

    check_history(weights, biases, scaler, X, y, train, val, history)
    keyframes(weights, biases, scaler, history, grid, shape, X, y)
    best, best_val, final_train, final_val = curves(history)
    animation(weights, biases, scaler, history, grid, shape, X, y)

    print(f"best epoch {best}: val {best_val:.4f}")
    print(f"epoch 300: train {final_train:.4f}, val {final_val:.4f}")
    for name in ("learning_replay.gif", "replay_keyframes.png", "replay_curves.png"):
        size = (OUT / name).stat().st_size
        print(f"  {name}: {size:,} bytes")


if __name__ == "__main__":
    main()
