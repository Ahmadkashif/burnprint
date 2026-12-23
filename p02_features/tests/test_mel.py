"""[V] Mel scale and filterbank match librosa."""
import librosa
import numpy as np
import pytest

from p02_features.mel import empty_bands, hz_to_mel, mel_filterbank, mel_to_hz


@pytest.mark.parametrize("htk", [True, False])
def test_scale_matches_librosa_and_inverts(htk):
    freqs = np.linspace(0, 8000, 500)
    assert np.allclose(hz_to_mel(freqs, htk), librosa.hz_to_mel(freqs, htk=htk), atol=1e-9)
    assert np.allclose(mel_to_hz(hz_to_mel(freqs, htk), htk), freqs, atol=1e-8)


@pytest.mark.parametrize("htk", [True, False])
@pytest.mark.parametrize("norm", ["slaney", None])
@pytest.mark.parametrize("sr, n_fft, n_mels", [(16_000, 400, 80), (8_000, 200, 40), (16_000, 512, 128)])
def test_filterbank_matches_librosa(htk, norm, sr, n_fft, n_mels):
    ours = mel_filterbank(sr, n_fft, n_mels, htk=htk, norm=norm)
    theirs = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, htk=htk, norm=norm)
    assert ours.shape == (n_mels, n_fft // 2 + 1)
    assert np.abs(ours - theirs).max() < 1e-6


def test_forty_bands_at_8k_have_no_empty_triangle():
    assert empty_bands(mel_filterbank(8_000, 200, 40)) == 0
