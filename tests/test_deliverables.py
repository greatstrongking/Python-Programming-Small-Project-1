"""End-to-end checks for the Project 2 submission.

Run with ``python -m pytest tests -q`` or ``python tests/test_deliverables.py``.
They only touch behaviour a reader can see: the six core figures are produced,
the replay reproduces the recorded training history, and the replay outputs
exist. No internal function names or private state are asserted.
"""
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CORE_FIGURES = (
    "logistic_regions",
    "logistic_probabilities",
    "forest_regions",
    "forest_probabilities",
    "boundary_3d",
    "probability_3d",
)
REPLAY_OUTPUTS = ("learning_replay.gif", "replay_keyframes.png", "replay_curves.png")


def _run(script, *args):
    """Run a script, sending its output to a normal file (pipes/temp handles can fail here)."""
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "output.log"
        with open(log, "w", encoding="utf-8") as handle:
            result = subprocess.run(
                [sys.executable, str(ROOT / script), *args],
                cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, timeout=180,
            )
        return result.returncode, log.read_text(encoding="utf-8", errors="replace")


def test_main_completed_writes_six_readable_figures():
    with tempfile.TemporaryDirectory() as tmp:
        code, output = _run("main.py", "--completed", "--out", tmp)
        assert code == 0, output
        for name in CORE_FIGURES:
            path = Path(tmp) / f"{name}.png"
            assert path.exists(), f"missing {name}.png"
            assert path.stat().st_size > 10_000, f"{name}.png is suspiciously small"
            pixels = np.asarray(Image.open(path).convert("L"))
            assert pixels.std() > 10, f"{name}.png looks blank"


def test_replay_reproduces_recorded_history():
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    iris = load_iris()
    features, labels = iris.data[:, 2:4], iris.target
    train, val = train_test_split(
        np.arange(len(labels)), test_size=0.3, stratify=labels, random_state=42)
    scaler = StandardScaler().fit(features[train])

    saved = np.load(ROOT / "data" / "learning_states.npz")
    weights, biases = saved["weights"], saved["biases"]
    with open(ROOT / "data" / "learning_history.csv", encoding="utf-8") as handle:
        history = list(csv.DictReader(handle))

    for rows, column in ((train, "train_accuracy"), (val, "val_accuracy")):
        standardized = scaler.transform(features[rows])
        computed = np.array([
            ((standardized @ weights[e] + biases[e]).argmax(axis=1) == labels[rows]).mean()
            for e in range(len(history))
        ])
        recorded = np.array([float(row[column]) for row in history])
        assert np.abs(computed - recorded).max() < 1e-9


def test_replay_writes_its_outputs():
    code, output = _run("replay.py")
    assert code == 0, output
    for name in REPLAY_OUTPUTS:
        path = ROOT / "outputs" / name
        assert path.exists() and path.stat().st_size > 10_000, f"missing or tiny {name}"


def test_boundary_reports_zero_petal_width_coefficient():
    """A plane parallel to x4 cannot be solved for x4; the error must be explicit."""
    from types import SimpleNamespace

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.datasets import load_iris

    from tasks import plot_boundary_3d

    iris = load_iris()
    mask = iris.target > 0
    features = iris.data[mask][:, [1, 2, 3]]
    labels = iris.target[mask]
    model = SimpleNamespace(
        coef_=np.array([[1.0, 2.0, 0.0]]),
        intercept_=np.array([0.5]),
        classes_=np.array([1, 2]),
    )

    figure = plt.figure()
    axes = figure.add_subplot(projection="3d")
    try:
        try:
            plot_boundary_3d(axes, model, features, labels)
        except ValueError:
            pass
        else:
            raise AssertionError("expected a ValueError for a zero x4 coefficient")
    finally:
        plt.close(figure)


if __name__ == "__main__":
    test_main_completed_writes_six_readable_figures()
    test_replay_reproduces_recorded_history()
    test_replay_writes_its_outputs()
    print("all deliverable checks passed")
