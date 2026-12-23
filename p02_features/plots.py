"""Every figure in the report and the deck, on P1's plot style.

What it is: one function per figure. Each takes finished numbers and returns
the saved file's path, so no result is computed inside a plot.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from p01_phoneline.plots import DIVERGING_CMAP, SERIES_COLORS, SPECTRO_CMAP, setup_style
from p02_features import OUTPUT_DIR

BLUE, ORANGE, GREEN, PURPLE = SERIES_COLORS
TEN_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#c23b72",
              "#8a6d1f", "#4aa8c0", "#7f8794", "#b3261e", "#0b1f45"]


FILTERBANK_TOLERANCE = 1e-6       # the parity limit in the spec; also the smallest colour scale shown


def figure(rows: int = 1, cols: int = 1, size: tuple[float, float] = (10.0, 3.2), **options):
    import matplotlib.pyplot as plt

    setup_style()
    return plt.subplots(rows, cols, figsize=size, squeeze=False, **options)


def save(fig, name: str) -> Path:
    import matplotlib.pyplot as plt

    path = OUTPUT_DIR / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def heatmap(fig, ax, matrix: np.ndarray, title: str, cmap=SPECTRO_CMAP, label: str = "", **limits) -> None:
    image = ax.imshow(matrix, origin="lower", aspect="auto", cmap=cmap, interpolation="nearest", **limits)
    ax.set_title(title, loc="left")
    ax.grid(False)
    fig.colorbar(image, ax=ax, pad=0.01, fraction=0.05).set_label(label)


def filterbank_overlay(bin_hz, ours: dict, theirs: dict, name: str) -> Path:
    """Our triangles, librosa's on top as dots, and the difference underneath."""
    fig, axes = figure(2, len(ours), (11, 5.6))
    for column, scale in enumerate(ours):
        top, bottom = axes[0, column], axes[1, column]
        for row in range(0, len(ours[scale]), 6):
            top.plot(bin_hz, ours[scale][row], color=BLUE, linewidth=1.2, label="ours" if row == 0 else None)
            top.plot(bin_hz, theirs[scale][row], ".", color=ORANGE, markersize=2.5,
                     label="librosa" if row == 0 else None)
        top.set_title(f"{scale}: every 6th of {len(ours[scale])} triangles", loc="left")
        top.set_xlabel("frequency (Hz)")
        top.legend()
        difference = np.abs(ours[scale] - theirs[scale])
        heatmap(fig, bottom, difference, f"absolute difference (max {difference.max():.1e})", label="weight",
                vmin=0.0, vmax=max(float(difference.max()), FILTERBANK_TOLERANCE))
        bottom.set_xlabel("frequency bin")
        bottom.set_ylabel("mel band")
    return save(fig, name)


def logmel_triplet(ours, theirs, name: str, their_name: str, unit: str) -> Path:
    fig, axes = figure(3, 1, (10, 7))
    heatmap(fig, axes[0, 0], ours, "ours", label=unit)
    heatmap(fig, axes[1, 0], theirs, their_name, label=unit)
    heatmap(fig, axes[2, 0], np.abs(ours - theirs), f"absolute difference (max {np.abs(ours - theirs).max():.1e})",
            label=unit)
    for ax in axes[:, 0]:
        ax.set_ylabel("mel band")
    axes[2, 0].set_xlabel("frame (10 ms each)")
    return save(fig, name)


def mfcc_per_digit(averages: np.ndarray) -> Path:
    """One small image per digit; coefficient 0 (loudness) is left out so the rest is visible."""
    fig, axes = figure(2, 5, (11, 4.4), sharex=True, sharey=True)
    limit = np.abs(averages[:, 1:]).max()
    for digit, ax in enumerate(axes.flat):
        ax.imshow(averages[digit, 1:], origin="lower", aspect="auto", cmap=DIVERGING_CMAP,
                  vmin=-limit, vmax=limit, extent=(0, 1, 0.5, 12.5))
        ax.set_title(f"digit {digit}", loc="left")
        ax.grid(False)
    for ax in axes[1]:
        ax.set_xlabel("time (start to end)")
    for ax in axes[:, 0]:
        ax.set_ylabel("MFCC number")
    return save(fig, "mfcc_per_digit")


def components_vs_dct(components: np.ndarray, basis: np.ndarray, cosines: np.ndarray) -> Path:
    fig, axes = figure(2, 4, (11, 4.6), sharex=True, sharey=True)
    for k, ax in enumerate(axes.flat):
        sign = np.sign(components[k] @ basis[k]) or 1.0
        ax.plot(sign * components[k], color=BLUE, label="learned (PCA)")
        ax.plot(basis[k], color=ORANGE, linestyle="--", label="fixed (DCT)")
        ax.set_title(f"direction {k + 1}: |cos| {cosines[k, k]:.2f}", loc="left")
    axes[0, 0].legend()
    for ax in axes[1]:
        ax.set_xlabel("mel band")
    return save(fig, "pca_vs_dct")


def variance_and_error(ratio: np.ndarray, pca_errors, dct_errors, marked: int) -> Path:
    fig, axes = figure(1, 2, (10.5, 3.6))
    counts = np.arange(1, len(ratio) + 1)
    axes[0, 0].plot(counts, 100 * np.cumsum(ratio), color=BLUE)
    axes[0, 0].axvline(marked, color=ORANGE, linestyle="--")
    axes[0, 0].set_title("variance explained", loc="left")
    axes[0, 0].set_ylabel("percent")
    axes[0, 1].plot(counts[:len(pca_errors)], pca_errors, color=BLUE, label="learned (PCA)")
    axes[0, 1].plot(counts[:len(dct_errors)], dct_errors, color=ORANGE, linestyle="--", label="fixed (DCT)")
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_title("error after going down to k numbers and back", loc="left")
    axes[0, 1].set_ylabel("mean squared error (dB²)")
    axes[0, 1].legend()
    for ax in axes[0]:
        ax.set_xlabel("numbers kept per frame")
    return save(fig, "pca_variance")


def scatter_by(points: np.ndarray, labels: dict[str, np.ndarray], name: str) -> Path:
    """The same 2-D points, coloured by each labelling in turn."""
    fig, axes = figure(1, len(labels), (11, 4.6))
    for ax, (title, values) in zip(axes[0], labels.items()):
        for color, value in zip(TEN_COLORS, np.unique(values)):
            chosen = values == value
            ax.scatter(points[chosen, 0], points[chosen, 1], s=5, color=color, label=str(value), alpha=0.7)
        ax.set_title(f"coloured by {title}", loc="left")
        ax.set_xlabel("direction 1")
        ax.legend(markerscale=2.5, ncols=2, fontsize=7.5)
    axes[0, 0].set_ylabel("direction 2")
    return save(fig, name)


def confusion(matrices: dict[str, tuple[np.ndarray, np.ndarray]], name: str) -> Path:
    fig, axes = figure(1, len(matrices), (5.2 * len(matrices), 4.6))
    for ax, (title, (matrix, classes)) in zip(axes[0], matrices.items()):
        ax.imshow(matrix, cmap=SPECTRO_CMAP)
        for (row, column), count in np.ndenumerate(matrix):
            if count:
                ax.text(column, row, count, ha="center", va="center", fontsize=8,
                        color="white" if count > matrix.max() / 2 else "#111827")
        ax.set_xticks(range(len(classes)), classes, rotation=45 if len(str(classes[0])) > 1 else 0)
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("predicted")
        ax.set_ylabel("truth")
        ax.set_title(title, loc="left")
        ax.grid(False)
    return save(fig, name)


def score_strips(results_by_protocol: dict, name: str = "machine_scores") -> Path:
    """Each test clip's distance, one strip per machine, with the threshold."""
    fig, axes = figure(1, len(results_by_protocol), (11, 4.2))
    rng = np.random.default_rng(0)
    for ax, (title, results) in zip(axes[0], results_by_protocol.items()):
        for row, r in enumerate(results):
            for shift, color, scores, label in ((0.15, BLUE, r.good_scores, "good"),
                                                (-0.15, ORANGE, r.faulty_scores, "faulty")):
                jitter = rng.uniform(-0.09, 0.09, len(scores))
                ax.scatter(np.maximum(scores, 1e-6), row + shift + jitter, s=6, color=color, alpha=0.6,
                           label=label if row == 0 else None)
            ax.plot([r.threshold] * 2, [row - 0.32, row + 0.32], color="#111827", linewidth=1.6,
                    label="threshold" if row == 0 else None)
        ax.set_xscale("log")
        ax.set_yticks(range(len(results)), [f"fan {r.machine_id}" for r in results])
        ax.set_xlabel("distance from the good-unit centroid")
        ax.set_title(title, loc="left")
        ax.legend(fontsize=7.5)
    return save(fig, name)


def roc_curves(results_by_protocol: dict, far: float, name: str = "machine_roc") -> Path:
    from p02_features.metrics import roc_curve

    fig, axes = figure(1, len(results_by_protocol), (10.5, 4.4))
    for ax, (title, results) in zip(axes[0], results_by_protocol.items()):
        for color, r in zip(SERIES_COLORS, results):
            false_alarm, detection = roc_curve(r.good_scores, r.faulty_scores)
            ax.plot(false_alarm, detection, color=color, label=f"fan {r.machine_id}: AUC {r.auc:.2f}")
        ax.plot([0, 1], [0, 1], color="#9aa3af", linestyle=":", label="guessing")
        ax.axvline(far, color="#111827", linewidth=0.8, linestyle="--")
        ax.set_title(title, loc="left")
        ax.set_xlabel("false-alarm rate")
        ax.set_ylabel("detection rate")
        ax.legend(loc="lower right")
    return save(fig, name)


def machine_map(points: np.ndarray, faulty: np.ndarray, marked: dict[str, np.ndarray], title: str,
                name: str = "machine_map") -> Path:
    fig, axes = figure(1, 1, (7.6, 5))
    ax = axes[0, 0]
    ax.scatter(*points[~faulty].T, s=10, color=BLUE, alpha=0.5, label="good clips")
    ax.scatter(*points[faulty].T, s=10, color=ORANGE, alpha=0.5, label="faulty clips")
    for (label, point), color in zip(marked.items(), (BLUE, ORANGE)):
        ax.scatter(*point, s=130, color=color, edgecolor="#111827", linewidth=1.6, zorder=3)
        ax.annotate(label, point, xytext=(9, 7), textcoords="offset points", weight="bold")
    ax.scatter(*marked_origin(), marker="+", s=140, color="#111827", label="centre of the good clips")
    ax.set_xlabel("direction 1")
    ax.set_ylabel("direction 2")
    ax.set_title(title, loc="left")
    ax.legend()
    return save(fig, name)


def marked_origin() -> tuple[float, float]:
    """PCA centres its data, so the mean of the good clips is the point (0, 0)."""
    return 0.0, 0.0


def two_logmels(panels: dict[str, np.ndarray], name: str) -> Path:
    fig, axes = figure(1, len(panels), (11, 3.4), sharey=True)
    low, high = min(p.min() for p in panels.values()), max(p.max() for p in panels.values())
    for ax, (title, matrix) in zip(axes[0], panels.items()):
        heatmap(fig, ax, matrix, title, label="dB", vmin=low, vmax=high)
        ax.set_xlabel("frame (10 ms each)")
    axes[0, 0].set_ylabel("mel band")
    return save(fig, name)
