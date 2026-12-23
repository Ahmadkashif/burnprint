"""The good-unit detector: average the good units, alarm when a clip is too far away.

What it is:
  1. centroid  = mean direction of the good clips' 78-d embeddings.
  2. score     = cosine distance from the centroid.
  3. threshold = the score that only 10% of other good clips exceed.
No faulty clip is used to fit anything, because a factory has few of them.

Two protocols, fixed before any result was seen:
  - "known":   centroid and threshold come from the same machine's earlier clips.
  - "heldout": they come from the other three machines. Has it learned "good
    fan", or only "this fan"?

Why it exists: it is the simplest anomaly detector there is, and every fancier
one has to beat it.
Deck slides: "A centroid of good units", "Pick the threshold", "Two ways to test it".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from p02_features.embed import Scaler, distances, l2_normalize
from p02_features.metrics import auc, bootstrap_interval, detection_at

PROTOCOLS = ("heldout", "known")
SCORERS = ("embedding", "loudness")
DEFAULT_FAR = 0.10


class GoodUnitDetector:
    def __init__(self, metric: str = "cosine", scale: str = "none"):
        self.metric, self.scale = metric, scale

    # [S14] fit: average the good units
    def fit(self, good_vectors: np.ndarray) -> "GoodUnitDetector":
        self.scaler = Scaler().fit(good_vectors) if self.scale == "zscore" else None
        usable = self._prepare(good_vectors)
        usable = l2_normalize(usable) if self.metric == "cosine" else usable
        self.centroid = usable.mean(axis=0, keepdims=True)
        return self

    def _prepare(self, vectors: np.ndarray) -> np.ndarray:
        return self.scaler.transform(vectors) if self.scaler else vectors

    # [S14] score: distance from that average
    def score(self, vectors: np.ndarray) -> np.ndarray:
        return distances(self._prepare(vectors), self.centroid, self.metric)[:, 0]

    # [S14] threshold: from good clips the centroid has not seen
    def calibrate(self, good_vectors: np.ndarray, false_alarm_rate: float = DEFAULT_FAR) -> "GoodUnitDetector":
        self.threshold = float(np.quantile(self.score(good_vectors), 1.0 - false_alarm_rate))
        return self


class LoudnessDetector:
    """The sanity check: how far is this clip's level (dBFS) from the average good level?"""

    def fit(self, good_levels: np.ndarray) -> "LoudnessDetector":
        self.typical = float(np.mean(good_levels))
        return self

    def score(self, levels: np.ndarray) -> np.ndarray:
        return np.abs(levels - self.typical)

    calibrate = GoodUnitDetector.calibrate


@dataclass
class MachineResult:
    """What one machine's test clips scored."""
    machine_id: str
    threshold: float
    good_scores: np.ndarray
    faulty_scores: np.ndarray

    @property
    def detection(self) -> float:
        return float(np.mean(self.faulty_scores > self.threshold))

    @property
    def false_alarm(self) -> float:
        return float(np.mean(self.good_scores > self.threshold))

    @property
    def auc(self) -> float:
        return auc(self.good_scores, self.faulty_scores)

    def detection_at(self, false_alarm_rate: float) -> float:
        return detection_at(self.good_scores, self.faulty_scores, false_alarm_rate)


def training_machines(machine_ids: np.ndarray, target: str, protocol: str) -> np.ndarray:
    """Mask of clips the detector may learn from (before the split and label are applied)."""
    if protocol == "known":
        return machine_ids == target
    if protocol == "heldout":
        return machine_ids != target
    raise ValueError(f"protocol must be one of {PROTOCOLS}, got {protocol!r}")


# [S15] the whole experiment for one machine
def evaluate_machine(data: dict[str, np.ndarray], target: str, protocol: str, metric: str = "cosine",
                     scale: str = "none", scorer: str = "embedding", far: float = DEFAULT_FAR) -> MachineResult:
    """`data` holds vectors, levels, machine_id, split and label (0 good, 1 faulty), one row per clip."""
    learn = training_machines(data["machine_id"], target, protocol) & (data["label"] == 0)
    test = (data["machine_id"] == target) & (data["split"] == "test")
    values = data["levels"] if scorer == "loudness" else data["vectors"]
    detector = LoudnessDetector() if scorer == "loudness" else GoodUnitDetector(metric, scale)
    detector.fit(values[learn & (data["split"] == "centroid")])
    detector.calibrate(values[learn & (data["split"] == "threshold")], far)
    return MachineResult(target, detector.threshold,
                         good_scores=detector.score(values[test & (data["label"] == 0)]),
                         faulty_scores=detector.score(values[test & (data["label"] == 1)]))


def evaluate(data: dict[str, np.ndarray], protocol: str, **options) -> list[MachineResult]:
    return [evaluate_machine(data, m, protocol, **options) for m in np.unique(data["machine_id"])]


def summarise(results: list[MachineResult], far: float = DEFAULT_FAR) -> dict[str, float | tuple]:
    """Average over machines, with 95% bootstrap intervals for detection and AUC."""
    pairs = [(r.good_scores, r.faulty_scores) for r in results]
    auc_interval = bootstrap_interval(pairs, auc)
    # shift each machine's scores so its own threshold sits at 0, then count
    shifted = [(r.good_scores - r.threshold, r.faulty_scores - r.threshold) for r in results]
    return {"detection": float(np.mean([r.detection for r in results])),
            "detection_interval": bootstrap_interval(shifted, lambda good, faulty: np.mean(faulty > 0)),
            "false_alarm": float(np.mean([r.false_alarm for r in results])),
            "false_alarm_interval": bootstrap_interval(shifted, lambda good, faulty: np.mean(good > 0)),
            "auc": float(np.mean([r.auc for r in results])), "auc_interval": auc_interval,
            "detection_at_far": float(np.mean([r.detection_at(far) for r in results]))}
