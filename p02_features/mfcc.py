"""MFCC: the discrete cosine transform of a log-mel frame, plus deltas and CMVN.

What it is:
  - dct_matrix(n): the orthonormal DCT-II. Row k is a cosine with k half-waves.
  - mfcc: keep the first 13 rows' dot products with each log-mel frame.
  - deltas: how fast each coefficient changes, by a straight-line fit over frames.
  - cmvn: subtract each coefficient's mean over the clip (and divide by its std).

Why it exists in a voice agent: neighbouring mel bands rise and fall together.
The DCT packs that shared movement into a few nearly independent numbers, which
Gaussian and centroid models need. Deep networks learn their own mixing, so
they read log-mel directly.

Array layout: features x frames.
Deck slides: "The DCT basis", "Deltas and CMVN".
"""
from __future__ import annotations

import numpy as np

CMVN_MODES = ("none", "mean", "meanvar")
STD_FLOOR = 1e-8


# [S7] the DCT as a matrix: rows are cosines of rising frequency
def dct_matrix(n: int) -> np.ndarray:
    """Orthonormal DCT-II, n x n: D[k, m] = sqrt(2/n) cos(pi k (2m + 1) / 2n), first row / sqrt(2)."""
    k = np.arange(n)[:, None]
    m = np.arange(n)[None, :]
    basis = np.sqrt(2.0 / n) * np.cos(np.pi * k * (2 * m + 1) / (2 * n))
    basis[0] /= np.sqrt(2.0)
    return basis


# [S7] MFCC = first rows of the DCT times log-mel
def mfcc_from_logmel(log_mel_db: np.ndarray, n_mfcc: int = 13, lifter: float = 0.0) -> np.ndarray:
    """n_mfcc x n_frames. lifter > 0 boosts the higher coefficients by a half sine."""
    coefficients = dct_matrix(log_mel_db.shape[0])[:n_mfcc] @ log_mel_db
    if lifter > 0:
        k = np.arange(1, n_mfcc + 1)
        coefficients = coefficients * (1.0 + lifter / 2.0 * np.sin(np.pi * k / lifter))[:, None]
    return coefficients


def mfcc(x: np.ndarray, n_mfcc: int = 13, lifter: float = 0.0, pre_emphasis: float = 0.0,
         **log_mel_options) -> np.ndarray:
    """Waveform to MFCC. Extra options go to logmel.log_mel (always mode 'db')."""
    from p02_features.logmel import log_mel

    x = preemphasis(x, pre_emphasis) if pre_emphasis else x
    return mfcc_from_logmel(log_mel(x, mode="db", **log_mel_options), n_mfcc, lifter)


def preemphasis(x: np.ndarray, coefficient: float = 0.97) -> np.ndarray:
    """y[n] = x[n] - a x[n-1]: a first difference, which lifts high frequencies."""
    x = np.asarray(x, dtype=np.float64)
    return np.append(x[:1], x[1:] - coefficient * x[:-1])


# [S8] deltas: slope of a least-squares line through 2 * width + 1 frames
def deltas(features: np.ndarray, width: int = 2) -> np.ndarray:
    """Sum of n (c[t+n] - c[t-n]) over n = 1..width, divided by 2 sum n^2. Edges repeat the end frame."""
    padded = np.pad(features, ((0, 0), (width, width)), mode="edge")
    n_frames = features.shape[1]
    total = np.zeros_like(features, dtype=np.float64)
    for n in range(1, width + 1):
        ahead = padded[:, width + n:width + n + n_frames]
        behind = padded[:, width - n:width - n + n_frames]
        total += n * (ahead - behind)
    return total / (2.0 * sum(n * n for n in range(1, width + 1)))


# [S8] CMVN: remove the clip's average, which is where a fixed channel hides
def cmvn(features: np.ndarray, mode: str = "meanvar") -> np.ndarray:
    """Per-clip normalisation of each coefficient over time."""
    if mode not in CMVN_MODES:
        raise ValueError(f"cmvn mode must be one of {CMVN_MODES}, got {mode!r}")
    if mode == "none":
        return features
    centred = features - features.mean(axis=1, keepdims=True)
    if mode == "mean":
        return centred
    return centred / np.maximum(features.std(axis=1, keepdims=True), STD_FLOOR)
