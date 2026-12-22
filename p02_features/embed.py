"""One vector per clip: the 78-d embedding, cosine distance and nearest-centroid matching.

What it is: stack 13 MFCC, their deltas and delta-deltas (39 rows), then take
each row's mean and standard deviation over time. Any clip, long or short,
becomes 78 numbers. The class average of those vectors is a centroid; a new
clip gets the label of the closest one.

Why it exists in a voice agent: "is this the same speaker?", "is this the wake
word?" and "does this machine sound right?" are all distance questions. P4 and
P6 must beat this baseline to justify a trained model.

Deck slides: "78 numbers per clip", "Cosine or Euclidean", "Digits and speakers".
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace  # noqa: F401  (replace is used by callers)

import numpy as np

from p02_features import ASR_RATE_HZ, HOP_MS, N_MFCC, PHONE_RATE_HZ, WINDOW_MS
from p02_features.logmel import log_mel
from p02_features.mfcc import cmvn, deltas, mfcc_from_logmel, preemphasis

METRICS = ("cosine", "euclidean")
NORM_FLOOR = 1e-12


@dataclass(frozen=True)
class FeatureConfig:
    """Every setting that changes the features. Stored next to them, so a cache explains itself."""
    sr: int = PHONE_RATE_HZ
    n_fft: int = PHONE_RATE_HZ * WINDOW_MS // 1000
    hop: int = PHONE_RATE_HZ * HOP_MS // 1000
    n_mels: int = 40
    fmax: float = PHONE_RATE_HZ / 2
    n_mfcc: int = N_MFCC
    delta_width: int = 2
    top_db: float = 80.0
    pre_emphasis: float = 0.0

    def as_dict(self) -> dict:
        return asdict(self)


FSDD_CONFIG = FeatureConfig()
WIDEBAND_CONFIG = FeatureConfig(sr=ASR_RATE_HZ, n_fft=400, hop=160, n_mels=80, fmax=ASR_RATE_HZ / 2)


def clip_logmel(x: np.ndarray, config: FeatureConfig, fault: str = "none") -> np.ndarray:
    x = preemphasis(x, config.pre_emphasis) if config.pre_emphasis else x
    return log_mel(x, config.sr, config.n_fft, config.hop, config.n_mels, "db",
                   fmax=config.fmax, top_db=config.top_db, fault=fault)


# [S10] any clip becomes 78 numbers: mean and std over time of 39 rows
def pool(mfcc_frames: np.ndarray, cmvn_mode: str = "none", delta_width: int = 2) -> np.ndarray:
    """13 x n_frames MFCC -> 78-d vector: 39 means, then 39 standard deviations."""
    static = cmvn(mfcc_frames, cmvn_mode)
    first = deltas(static, delta_width)
    second = deltas(first, delta_width)
    rows = np.vstack([static, first, second])
    return np.concatenate([rows.mean(axis=1), rows.std(axis=1)])


def embed(x: np.ndarray, config: FeatureConfig = FSDD_CONFIG, cmvn_mode: str = "none") -> np.ndarray:
    """Waveform (at config.sr) to its 78-d embedding, not L2-normalized."""
    return pool(mfcc_from_logmel(clip_logmel(x, config), config.n_mfcc), cmvn_mode, config.delta_width)


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each vector to length 1, so only its direction is left."""
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), NORM_FLOOR)


# [S11] cosine distance: 1 minus the dot product of unit vectors
def distances(vectors: np.ndarray, centroids: np.ndarray, metric: str = "cosine") -> np.ndarray:
    """n_vectors x n_centroids matrix of distances."""
    if metric == "cosine":
        return 1.0 - l2_normalize(vectors) @ l2_normalize(centroids).T
    if metric == "euclidean":
        return np.linalg.norm(vectors[:, None, :] - centroids[None, :, :], axis=-1)
    raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")


class Scaler:
    """Optional z-score: subtract the training mean, divide by the training std."""

    def fit(self, vectors: np.ndarray) -> "Scaler":
        self.mean, self.std = vectors.mean(axis=0), np.maximum(vectors.std(axis=0), 1e-6)
        return self

    def transform(self, vectors: np.ndarray) -> np.ndarray:
        return (vectors - self.mean) / self.std


# [S11] nearest centroid: average each class, then pick the closest average
class NearestCentroid:
    def __init__(self, metric: str = "cosine"):
        self.metric = metric

    def fit(self, vectors: np.ndarray, labels: np.ndarray) -> "NearestCentroid":
        """Cosine averages unit vectors, so a loud clip does not outvote a quiet one."""
        self.classes = np.unique(labels)
        usable = l2_normalize(vectors) if self.metric == "cosine" else vectors
        self.centroids = np.stack([usable[labels == c].mean(axis=0) for c in self.classes])
        return self

    def predict(self, vectors: np.ndarray) -> np.ndarray:
        return self.classes[np.argmin(distances(vectors, self.centroids, self.metric), axis=1)]


def confusion_matrix(truth: np.ndarray, predicted: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Rows are the truth, columns the prediction."""
    position = {c: i for i, c in enumerate(classes)}
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    np.add.at(matrix, ([position[t] for t in truth], [position[p] for p in predicted]), 1)
    return matrix
