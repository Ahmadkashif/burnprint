"""[V] Log-mel in dB matches librosa, and each fault visibly breaks it."""
import librosa
import numpy as np
import pytest

from p01_phoneline.stft import stft
from p02_features.faults import LOGMEL_FAULTS
from p02_features.logmel import log_mel, power_spectrogram


@pytest.mark.parametrize("n_fft, hop, n_mels", [(400, 160, 80), (512, 128, 40)])
def test_matches_librosa(voice, n_fft, hop, n_mels):
    power = librosa.feature.melspectrogram(y=voice, sr=16_000, n_fft=n_fft, hop_length=hop, n_mels=n_mels)
    ours = log_mel(voice, 16_000, n_fft, hop, n_mels)
    assert ours.shape == power.shape
    assert np.abs(ours - librosa.power_to_db(power)).max() < 1e-3


def test_cached_matrix_equals_p1_stft(voice):
    padded = np.pad(voice, 200)
    assert np.array_equal(power_spectrogram(voice), np.abs(stft(padded, 400, 160, center=False)) ** 2)


def test_matrix_and_numpy_engines_agree(voice):
    assert np.allclose(power_spectrogram(voice), power_spectrogram(voice, engine="numpy"), rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("fault", [f for f in LOGMEL_FAULTS if f != "none"])
def test_faults_change_the_output(voice, fault):
    assert np.abs(log_mel(voice, fault=fault) - log_mel(voice)).max() > 1.0
