"""Shared fixtures. Tests that need ./data skip with a reason when it is missing."""
from __future__ import annotations

import numpy as np
import pytest

from p01_phoneline.io import load_audio
from p01_phoneline.samples import SAMPLES_DIR
from p02_features.store import load_store, store_path

P1_CLIPS = ["libri_652-129742-0000", "libri_1272-128104-0000", "libri_2412-153947-0002"]


@pytest.fixture(scope="session")
def voices() -> list[np.ndarray]:
    """Three LibriSpeech clips (16 kHz, three speakers) that ship with P1."""
    return [load_audio(SAMPLES_DIR / f"{name}.flac")[0].astype(np.float64) for name in P1_CLIPS]


@pytest.fixture(scope="session")
def voice(voices) -> np.ndarray:
    return voices[0]


def store_or_skip(name: str):
    if not store_path(name).exists():
        pytest.skip(f"{store_path(name).name} is not built; see README, 'Data'")
    return load_store(name)


@pytest.fixture(scope="session")
def fsdd():
    return store_or_skip("fsdd")


@pytest.fixture(scope="session")
def fans():
    return store_or_skip("mimii_fan")
