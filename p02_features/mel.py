"""The mel scale and the triangular mel filterbank, matching librosa.

What it is:
  - hz_to_mel, mel_to_hz: two conventions, "htk" (one log formula) and
    "slaney" (straight line below 1 kHz, logarithmic above).
  - mel_filterbank: a (n_mels x n_fft/2 + 1) matrix of triangles. One matrix
    multiply turns every frame's spectrum into mel bands at once.

Why it exists in a voice agent: ears separate 200 from 300 Hz easily and
7,200 from 7,300 Hz hardly at all. Mel bands spend detail where hearing does,
and shrink 201 frequency bins to the 80 numbers per frame that Whisper reads.

Deck slides: "The mel scale", "Build a filterbank", "One matrix multiply".
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

SCALES = ("slaney", "htk")

# Slaney's scale: 3 mels per 200 Hz up to 1 kHz, then 27 log-spaced steps per factor of 6.4
SLANEY_HZ_PER_MEL = 200.0 / 3.0
SLANEY_KNEE_HZ = 1000.0
SLANEY_KNEE_MEL = SLANEY_KNEE_HZ / SLANEY_HZ_PER_MEL
SLANEY_LOG_STEP = np.log(6.4) / 27.0
HTK_SLOPE = 2595.0
HTK_KNEE_HZ = 700.0


# [S4] Hz to mel, both conventions
def hz_to_mel(freq_hz, htk: bool = False) -> np.ndarray:
    freq_hz = np.asarray(freq_hz, dtype=np.float64)
    if htk:
        return HTK_SLOPE * np.log10(1.0 + freq_hz / HTK_KNEE_HZ)
    linear = freq_hz / SLANEY_HZ_PER_MEL
    above_knee = SLANEY_KNEE_MEL + np.log(np.maximum(freq_hz, SLANEY_KNEE_HZ) / SLANEY_KNEE_HZ) / SLANEY_LOG_STEP
    return np.where(freq_hz >= SLANEY_KNEE_HZ, above_knee, linear)


def mel_to_hz(mel, htk: bool = False) -> np.ndarray:
    mel = np.asarray(mel, dtype=np.float64)
    if htk:
        return HTK_KNEE_HZ * (10.0 ** (mel / HTK_SLOPE) - 1.0)
    linear = mel * SLANEY_HZ_PER_MEL
    above_knee = SLANEY_KNEE_HZ * np.exp(SLANEY_LOG_STEP * (mel - SLANEY_KNEE_MEL))
    return np.where(mel >= SLANEY_KNEE_MEL, above_knee, linear)


def mel_points_hz(n_mels: int, fmin: float, fmax: float, htk: bool = False) -> np.ndarray:
    """n_mels + 2 corner frequencies, evenly spaced in mel: triangle i uses points i, i+1, i+2."""
    ends = hz_to_mel([fmin, fmax], htk)
    return mel_to_hz(np.linspace(ends[0], ends[1], n_mels + 2), htk)


# [S5] the filterbank: one triangle per row
@lru_cache(maxsize=32)
def mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float = 0.0, fmax: float | None = None,
                   htk: bool = False, norm: str | None = "slaney") -> np.ndarray:
    """Return the (n_mels x n_fft // 2 + 1) weights that turn a power spectrum into mel bands.

    norm="slaney" scales each triangle to the same area, so wide high bands do
    not collect more energy just for being wide. norm=None leaves every peak at 1.
    The result is cached and read-only.
    """
    if norm not in ("slaney", None):
        raise ValueError(f"norm must be 'slaney' or None, got {norm!r}")
    fmax = sr / 2.0 if fmax is None else fmax
    bin_hz = np.arange(n_fft // 2 + 1) * sr / n_fft
    corners = mel_points_hz(n_mels, fmin, fmax, htk)
    left, centre, right = corners[:-2, None], corners[1:-1, None], corners[2:, None]
    rising = (bin_hz - left) / (centre - left)       # 0 at the left corner, 1 at the centre
    falling = (right - bin_hz) / (right - centre)    # 1 at the centre, 0 at the right corner
    weights = np.maximum(0.0, np.minimum(rising, falling))
    if norm == "slaney":
        weights *= 2.0 / (right - left)
    weights.setflags(write=False)
    return weights


def empty_bands(weights: np.ndarray) -> int:
    """Triangles so narrow that no frequency bin falls inside them (they always read silence)."""
    return int(np.sum(weights.max(axis=1) == 0.0))
