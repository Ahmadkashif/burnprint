"""Principal component analysis through the singular value decomposition.

What it is: centre the data, take the SVD, and read off the directions along
which the data varies most. Row k of `components` is the k-th direction, and
its explained variance is s_k^2 / (n - 1), an eigenvalue of the covariance.

Why it exists in a voice agent: PCA shows what a feature encodes (plot the
first two directions, colour by digit or speaker) and how few numbers would do.
Run on log-mel frames, it lands close to the DCT, which explains MFCC.

Array layout: samples x features, because PCA treats each frame as one sample.
Deck slides: "Change of basis", "Learned directions next to the DCT", "How many numbers are enough".
"""
from __future__ import annotations

import numpy as np


class PCA:
    # [S9] centre, decompose, read the directions
    def fit(self, samples: np.ndarray) -> "PCA":
        samples = np.asarray(samples, dtype=np.float64)
        self.mean = samples.mean(axis=0)
        _, singular_values, directions = np.linalg.svd(samples - self.mean, full_matrices=False)
        self.components = directions
        self.explained_variance = singular_values ** 2 / (len(samples) - 1)
        self.explained_ratio = self.explained_variance / self.explained_variance.sum()
        return self

    def transform(self, samples: np.ndarray, n_components: int = 2) -> np.ndarray:
        return (np.asarray(samples) - self.mean) @ self.components[:n_components].T

    # [S9] go down to k numbers and back up; what is lost is the reconstruction error
    def reconstruct(self, samples: np.ndarray, n_components: int) -> np.ndarray:
        return self.mean + self.transform(samples, n_components) @ self.components[:n_components]


def basis_reconstruct(samples: np.ndarray, basis: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """Keep only the part of each centred sample that lies along the rows of `basis`."""
    return mean + (samples - mean) @ basis.T @ basis


def mean_squared_error(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))


def cosine_table(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """|cosine| between every row of one unit-length basis and every row of another (sign is arbitrary)."""
    return np.abs(first @ second.T)
