"""[V] Whisper mode: same shape and values as openai-whisper, in float32 like Whisper itself."""
import numpy as np
import pytest

from p02_features.logmel import log_mel, pad_or_trim

whisper = pytest.importorskip("whisper")


def reference(x):
    return whisper.log_mel_spectrogram(x.astype(np.float32)).numpy()


@pytest.mark.parametrize("clip", [0, 1, 2])
@pytest.mark.parametrize("padded", [False, True])
def test_matches_whisper(voices, clip, padded):
    x = pad_or_trim(voices[clip], 480_000) if padded else voices[clip]
    ours, theirs = log_mel(x, mode="whisper", dtype="float32"), reference(x)
    assert ours.shape == theirs.shape
    assert not padded or ours.shape == (80, 3000)
    assert np.abs(ours - theirs).max() < 1e-4


@pytest.mark.parametrize("fault, frames", [("wrong-scale", 0), ("ln", 0), ("keep-last-frame", 1)])
def test_faults_are_visible(voice, fault, frames):
    broken, healthy = log_mel(voice, mode="whisper", fault=fault), log_mel(voice, mode="whisper")
    assert broken.shape[1] - healthy.shape[1] == frames
    if not frames:
        assert np.abs(broken - healthy).max() > 0.1
