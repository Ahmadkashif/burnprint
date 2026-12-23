"""Log-mel spectrograms in two conventions: librosa's decibels and Whisper's scaling.

What it is: waveform -> P1's STFT -> power -> mel filterbank -> logarithm.
  - mode "db":      10 log10(power), floored 80 dB under the loudest cell.
  - mode "whisper": log10(power), floored 8 under the loudest cell, then
    (x + 4) / 4, and the last frame dropped. This is the exact input Whisper
    was trained on; anything else quietly costs accuracy.

Why it exists in a voice agent: this matrix is what the recognizer sees. A
wrong window, log or mel scale raises no error. It only makes transcripts worse.

Array layout: features x frames (n_mels rows), like librosa and Whisper.
Deck slides: "Why the log", "Whisper's version", "Parity".
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from p01_phoneline.fourier import fourier_rows
from p01_phoneline.stft import frame, padded_window, stft
from p02_features.mel import mel_filterbank

POWER_FLOOR = 1e-10           # keeps log10 away from zero
DEFAULT_TOP_DB = 80.0
WHISPER_RANGE = 8.0           # 8 units of log10(power) = 80 dB
MODES = ("db", "whisper")


@lru_cache(maxsize=8)
def dft_columns(n_fft: int) -> np.ndarray:
    """P1's DFT matrix, transposed. Building it costs more than using it, so keep it for the next clip."""
    columns = fourier_rows(0, n_fft // 2 + 1, n_fft).T
    columns.flags.writeable = False
    return columns


def power_spectrogram(x: np.ndarray, n_fft: int = 400, hop: int = 160, pad: str = "constant",
                      engine: str = "matrix", dtype: str = "float64") -> np.ndarray:
    """|STFT|^2 of centred frames, shape (n_fft // 2 + 1) x n_frames.

    pad="constant" (zeros) is librosa's rule, pad="reflect" is Whisper's.
    float64 runs P1's from-scratch STFT. float32 repeats the same steps in
    single precision, to mirror the arithmetic inside Whisper.
    """
    padded = np.pad(np.asarray(x, dtype=dtype), n_fft // 2, mode=pad)
    if dtype == "float64" and engine == "matrix":       # P1's STFT with its DFT matrix kept between clips
        spectra = frame(padded, n_fft, hop) * padded_window("hann", n_fft, n_fft) @ dft_columns(n_fft)
        return (np.abs(spectra) ** 2).T
    if dtype == "float64":
        return np.abs(stft(padded, n_fft, hop, center=False, engine=engine)) ** 2
    window = padded_window("hann", n_fft, n_fft).astype(np.float32)
    spectra = np.fft.rfft(frame(padded, n_fft, hop) * window, axis=-1)
    return (np.abs(spectra) ** 2).T


def power_to_db(power: np.ndarray, top_db: float | None = DEFAULT_TOP_DB) -> np.ndarray:
    """10 log10(power), with cells more than top_db under the loudest raised to that floor."""
    level_db = 10.0 * np.log10(np.maximum(power, POWER_FLOOR))
    return level_db if top_db is None else np.maximum(level_db, level_db.max() - top_db)


# [S6] Whisper's scaling
def whisper_scale(mel_power: np.ndarray, log=np.log10) -> np.ndarray:
    log_mel_power = log(np.maximum(mel_power, POWER_FLOOR))
    floored = np.maximum(log_mel_power, log_mel_power.max() - WHISPER_RANGE)
    return (floored + 4.0) / 4.0


# [S6] the whole front end in four lines: STFT, filterbank, log, scale
def log_mel(x: np.ndarray, sr: int = 16_000, n_fft: int = 400, hop: int = 160, n_mels: int = 80,
            mode: str = "db", fmin: float = 0.0, fmax: float | None = None, htk: bool = False,
            norm: str | None = "slaney", top_db: float | None = DEFAULT_TOP_DB,
            engine: str = "matrix", dtype: str = "float64", fault: str = "none") -> np.ndarray:
    """Log-mel spectrogram, n_mels x n_frames. `fault` switches on one deliberate mistake."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    htk = not htk if fault == "wrong-scale" else htk
    sr = 2 * sr if fault == "wrong-rate" else sr       # the samples are fine, the label is wrong
    log = np.log if fault == "ln" else np.log10
    power = power_spectrogram(x, n_fft, hop, "reflect" if mode == "whisper" else "constant", engine, dtype)
    if mode == "whisper" and fault != "keep-last-frame":
        power = power[:, :-1]
    mel_power = mel_filterbank(sr, n_fft, n_mels, fmin, fmax, htk, norm).astype(dtype) @ power
    if mode == "whisper":
        return whisper_scale(mel_power, log)
    level_db = power_to_db(mel_power, top_db)
    return level_db * np.log(10.0) if fault == "ln" else level_db


def pad_or_trim(x: np.ndarray, n_samples: int) -> np.ndarray:
    """Whisper always reads exactly 30 s: cut longer audio, pad shorter audio with zeros."""
    return np.pad(x[:n_samples], (0, max(0, n_samples - len(x))))
