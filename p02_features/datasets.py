"""Where the speech clips live, and who is speaking in each one.

What it is: lists of FSDD clips (digit, speaker, take, official split) and a
few LibriSpeech clips from different speakers.

Why it exists: a file name like `7_jackson_0.wav` carries the label, the
speaker and the split. Parsing it once, in one place, prevents split mistakes.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from p01_phoneline.io import load_audio
from p01_phoneline.resample import resample_to
from p02_features import DATA_DIR

FSDD_DIR = DATA_DIR / "fsdd" / "recordings"
LIBRISPEECH_DIR = DATA_DIR / "LibriSpeech" / "dev-clean"
FSDD_TEST_TAKES = 5       # official rule: takes 0 to 4 are the test set


@dataclass(frozen=True)
class DigitClip:
    path: Path
    digit: int
    speaker: str
    take: int

    @property
    def split(self) -> str:
        return "test" if self.take < FSDD_TEST_TAKES else "train"


def parse_digit_name(path: Path) -> DigitClip:
    digit, speaker, take = path.stem.split("_")
    return DigitClip(path, int(digit), speaker, int(take))


def fsdd_clips() -> list[DigitClip]:
    paths = sorted(FSDD_DIR.glob("*.wav"))
    if not paths:
        raise FileNotFoundError(f"no FSDD clips in {FSDD_DIR}; clone "
                                "https://github.com/Jakobovski/free-spoken-digit-dataset into data/fsdd")
    return [parse_digit_name(p) for p in paths]


def librispeech_clips(count: int = 3) -> list[Path]:
    """The first clip of each of the first `count` speakers (16 kHz FLAC)."""
    speakers = sorted(p for p in LIBRISPEECH_DIR.glob("*") if p.is_dir())[:count]
    if len(speakers) < count:
        raise FileNotFoundError(f"need LibriSpeech dev-clean in {LIBRISPEECH_DIR}")
    return [sorted(s.glob("*/*.flac"))[0] for s in speakers]


def load_at_rate(path: Path, rate_hz: int) -> np.ndarray:
    """Read any WAV or FLAC and resample it with P1's filter if its rate differs."""
    x, file_rate_hz = load_audio(path)
    x = x.astype(np.float64)
    return x if file_rate_hz == rate_hz else resample_to(x, file_rate_hz, rate_hz)
