"""Detector metrics: ROC curve, AUC, detection at a fixed false-alarm rate, bootstrap intervals.

What it is: a detector gives each clip a score (higher = more suspicious). A
threshold turns scores into alarms.
  - detection rate: share of faulty units flagged.
  - false-alarm rate: share of good units flagged.
  - AUC: the chance that a random faulty unit scores above a random good one.

Why it exists: "accuracy" hides the trade a factory cares about. Every false
alarm sends a good unit to rework, so the false-alarm rate is fixed first.
Deck slide: "Pick the threshold".
"""
from __future__ import annotations

import numpy as np

N_BOOTSTRAP = 1000


# [S13] ROC: lower the threshold one clip at a time
def roc_curve(good: np.ndarray, faulty: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """False-alarm and detection rates at every distinct threshold, from (0, 0) to (1, 1)."""
    thresholds = np.unique(np.concatenate([good, faulty]))[::-1]
    false_alarm = [0.0] + [float(np.mean(good >= t)) for t in thresholds]
    detection = [0.0] + [float(np.mean(faulty >= t)) for t in thresholds]
    return np.array(false_alarm), np.array(detection)


def auc(good: np.ndarray, faulty: np.ndarray) -> float:
    """P(faulty score > good score), counting ties as half."""
    difference = np.asarray(faulty)[:, None] - np.asarray(good)[None, :]
    return float(np.mean((difference > 0) + 0.5 * (difference == 0)))


def detection_at(good: np.ndarray, faulty: np.ndarray, max_false_alarm: float) -> float:
    """Best detection rate whose false-alarm rate on these same clips stays within the limit."""
    false_alarm, detection = roc_curve(good, faulty)
    return float(detection[false_alarm <= max_false_alarm + 1e-12].max())


def bootstrap_interval(groups: list[tuple[np.ndarray, np.ndarray]], statistic, seed: int = 0,
                       n_rounds: int = N_BOOTSTRAP) -> tuple[float, float]:
    """95% interval of the mean over groups of statistic(good, faulty), resampling clips in each group.

    It treats clips as independent. Neighbouring clips are not quite, so the true
    uncertainty is somewhat wider than this interval.
    """
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_rounds):
        values.append(np.mean([statistic(rng.choice(good, len(good)), rng.choice(faulty, len(faulty)))
                               for good, faulty in groups]))
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))
