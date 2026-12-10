"""Complete the four original visualization tasks. Keep plotting separate from fitting.

The supplied ``main.py`` fits the models and owns the data pipeline; everything
here only draws. Every function returns ``None`` and paints on the axes it is
given, so the caller controls figure size, layout and saving.
"""
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

# Iris species in label order 0, 1, 2 — used for legends because
# ``plot_regions`` is not given ``class_names`` by the caller.
SPECIES = ("setosa", "versicolor", "virginica")

# Solid colours for observed flowers (tab10 blue/orange/green) and the pale
# versions used for predicted regions, so both figures share one palette.
CLASS_COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c")
REGION_COLORS = ("#c6dbef", "#fdd0a2", "#c7e9c0")
PROB_CMAPS = ("Blues", "Oranges", "Greens")

PETAL_LENGTH = "Petal length $x_3$ (cm)"
PETAL_WIDTH = "Petal width $x_4$ (cm)"
SEPAL_WIDTH = "Sepal width $x_2$ (cm)"


def _flower_handles(names=SPECIES, ids=None):
    """Legend handles for observed flowers, coloured by class id (not list index)."""
    ids = range(len(names)) if ids is None else ids
    return [
        Line2D([], [], linestyle="", marker="o", markersize=6,
               markerfacecolor=CLASS_COLORS[class_id], markeredgecolor="#333333",
               label=name)
        for class_id, name in zip(ids, names)
    ]


# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y,
                 title="Predicted class regions and observed flowers",
                 show_legend=True, point_size=26):
    """Filled predicted-class regions plus the measured flowers.

    ``title=None`` leaves the title to the caller; ``show_legend=False`` and a
    smaller ``point_size`` keep multi-panel figures readable. The Task 4 replay
    reuses this function for every frame instead of duplicating the drawing.
    """
    levels = np.arange(-0.5, len(SPECIES) + 0.5, 1.0)
    ax.contourf(xx, yy, region, levels=levels,
                colors=REGION_COLORS, alpha=0.75, zorder=1)
    for k in range(len(SPECIES)):
        mask = y == k
        ax.scatter(X[mask, 0], X[mask, 1], s=point_size, c=CLASS_COLORS[k],
                   edgecolors="#333333", linewidths=0.4, zorder=3)
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.set_xlabel(PETAL_LENGTH, fontsize=12)
    ax.set_ylabel(PETAL_WIDTH, fontsize=12)
    ax.tick_params(labelsize=10)
    if title:
        ax.set_title(title, fontsize=14)
    if show_legend:
        ax.legend(handles=_flower_handles(), loc="upper left", fontsize=10,
                  title="observed", title_fontsize=10, framealpha=0.95)
    ax.grid(alpha=0.2)


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """One panel per species, all with the same fixed 0..1 colour scale."""
    levels = np.linspace(0.0, 1.0, 11)
    for k, (ax, name) in enumerate(zip(axes, class_names)):
        field = probabilities[:, :, k]
        filled = ax.contourf(xx, yy, field, levels=levels,
                             cmap=PROB_CMAPS[k % len(PROB_CMAPS)])
        ax.contour(xx, yy, field, levels=[0.5], colors="#333333",
                   linewidths=0.8, linestyles="--")
        colorbar = ax.figure.colorbar(filled, ax=ax, ticks=[0, 0.25, 0.5, 0.75, 1])
        colorbar.set_label(f"P({name})", fontsize=10)
        colorbar.ax.tick_params(labelsize=9)
        ax.set_xlim(xx.min(), xx.max())
        ax.set_ylim(yy.min(), yy.max())
        ax.set_xlabel(PETAL_LENGTH, fontsize=11)
        ax.set_ylabel(PETAL_WIDTH, fontsize=11)
        ax.tick_params(labelsize=9)
        ax.set_title(f"P({name})", fontsize=12)


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    """Observed flowers and the plane where the binary probability is 0.5.

    The supplied model is fitted in raw feature units, so the plane equation
    ``c2*x2 + c3*x3 + c4*x4 + b = 0`` is solved for x4 directly.
    """
    coef = model.coef_[0]
    intercept = model.intercept_[0]
    classes = list(model.classes_)
    names = [SPECIES[c] for c in classes]
    pad = 0.35

    x2 = np.linspace(X[:, 0].min() - pad, X[:, 0].max() + pad, 30)
    x3 = np.linspace(X[:, 1].min() - pad, X[:, 1].max() + pad, 30)
    g2, g3 = np.meshgrid(x2, x3)
    if abs(coef[2]) < 1e-12:
        raise ValueError("petal width has a zero coefficient: the plane is "
                         "parallel to the x4 axis and cannot be solved for it")
    g4 = -(intercept + coef[0] * g2 + coef[1] * g3) / coef[2]
    # Draw only the part of the plane inside the plotted petal-width range.
    z_lo, z_hi = X[:, 2].min() - pad, X[:, 2].max() + pad
    g4 = np.ma.masked_outside(g4, z_lo, z_hi)

    ax.plot_surface(g2, g3, g4, color="#9e9e9e", alpha=0.45,
                    linewidth=0, antialiased=True, shade=True, zorder=1)
    for cls in classes:
        mask = y == cls
        ax.scatter(X[mask, 0], X[mask, 1], X[mask, 2], s=26,
                   c=CLASS_COLORS[cls], edgecolors="#333333", linewidths=0.35,
                   depthshade=False, zorder=3)
    ax.set_xlim(x2.min(), x2.max())
    ax.set_ylim(x3.min(), x3.max())
    ax.set_zlim(z_lo, z_hi)
    ax.set_xlabel(SEPAL_WIDTH, labelpad=8, fontsize=11)
    ax.set_ylabel(PETAL_LENGTH, labelpad=8, fontsize=11)
    ax.set_zlabel(PETAL_WIDTH, labelpad=8, fontsize=11)
    ax.tick_params(labelsize=9)
    ax.set_title(r"Decision plane at $P(\mathrm{%s}) = 0.5$" % names[-1],
                 fontsize=13)
    ax.legend(handles=_flower_handles(names, classes), loc="upper left", fontsize=9)
    ax.view_init(elev=18, azim=-42)
    ax.set_box_aspect((1.0, 1.0, 0.85))
    equation = (f"${coef[0]:+.2f}\\,x_2 {coef[1]:+.2f}\\,x_3 "
                f"{coef[2]:+.2f}\\,x_4 {intercept:+.2f} = 0$")
    ax.text2D(0.98, 0.97, equation, transform=ax.transAxes, fontsize=9,
              ha="right", va="top",
              bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85))


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    """Probe the three-feature space on a grid and colour it by one probability."""
    classes = list(model.classes_)
    names = [SPECIES[c] for c in classes]
    target = names[-1]
    column = classes.index(classes[-1])  # probability column of the named class

    pad = 0.25
    n = 14
    axis2 = np.linspace(X[:, 0].min() - pad, X[:, 0].max() + pad, n)
    axis3 = np.linspace(X[:, 1].min() - pad, X[:, 1].max() + pad, n)
    axis4 = np.linspace(X[:, 2].min() - pad, X[:, 2].max() + pad, n)
    g2, g3, g4 = np.meshgrid(axis2, axis3, axis4, indexing="ij")
    probe = np.column_stack([g2.ravel(), g3.ravel(), g4.ravel()])
    probability = model.predict_proba(probe)[:, column]

    scatter = ax.scatter(probe[:, 0], probe[:, 1], probe[:, 2],
                         c=probability, cmap="viridis", vmin=0.0, vmax=1.0,
                         s=9, alpha=0.22, linewidths=0, depthshade=False)
    markers = ("o", "^", "s")
    for cls in classes:
        mask = y == cls
        ax.scatter(X[mask, 0], X[mask, 1], X[mask, 2], s=32,
                   facecolors="none", edgecolors=CLASS_COLORS[cls],
                   linewidths=0.9, depthshade=False, zorder=4)
    colorbar = ax.figure.colorbar(scatter, ax=ax, shrink=0.65, pad=0.12,
                                  ticks=[0, 0.25, 0.5, 0.75, 1])
    colorbar.set_label(f"P({target})", fontsize=10)
    colorbar.ax.tick_params(labelsize=9)

    ax.set_xlim(axis2.min(), axis2.max())
    ax.set_ylim(axis3.min(), axis3.max())
    ax.set_zlim(axis4.min(), axis4.max())
    ax.set_xlabel(SEPAL_WIDTH, labelpad=8, fontsize=11)
    ax.set_ylabel(PETAL_LENGTH, labelpad=8, fontsize=11)
    ax.set_zlabel(PETAL_WIDTH, labelpad=8, fontsize=11)
    ax.tick_params(labelsize=9)
    ax.set_title(r"Model probability $P(\mathrm{%s})$ on a 3D probe grid" % target,
                 fontsize=13)
    handles = _flower_handles(names, classes)
    for handle, marker in zip(handles, markers):
        handle.set_marker(marker)
        handle.set_markerfacecolor("none")
        handle.set_markersize(7)
    ax.legend(handles=handles, loc="upper left", fontsize=9, title="observed",
              title_fontsize=9)
    ax.view_init(elev=20, azim=-52)
    ax.set_box_aspect((1.0, 1.0, 0.85))


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    """Paint one saved epoch without refitting.

    ``state`` is a dict with the saved ``weights`` (2, 3) and ``biases`` (3,),
    the ``scaler`` that produced the standardized inputs, the ``epoch`` number
    and its ``val_accuracy``. ``grid`` holds raw petal coordinates, so the axes
    stay in centimetres while the model sees standardized measurements.
    """
    standardized = state["scaler"].transform(grid)
    region = (standardized @ state["weights"] + state["biases"]).argmax(1)
    plot_regions(ax, grid[:, 0].reshape(shape), grid[:, 1].reshape(shape),
                 region.reshape(shape), X, y,
                 title=f"epoch {state['epoch']} · val acc {state['val_accuracy']:.3f}",
                 show_legend=False, point_size=14)
