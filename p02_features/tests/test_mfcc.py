"""[V] DCT, MFCC, deltas and CMVN."""
import librosa
import numpy as np
import pytest
import scipy.fft

from p02_features.mfcc import cmvn, dct_matrix, deltas, mfcc, preemphasis


@pytest.mark.parametrize("n", [8, 40, 80])
def test_dct_is_orthonormal_and_matches_scipy(n):
    basis = dct_matrix(n)
    assert np.abs(basis @ basis.T - np.eye(n)).max() < 1e-10
    assert np.allclose(basis, scipy.fft.dct(np.eye(n), type=2, norm="ortho", axis=0), atol=1e-12)


@pytest.mark.parametrize("lifter", [0, 22])
def test_mfcc_matches_librosa(voice, lifter):
    theirs = librosa.feature.mfcc(y=voice, sr=16_000, n_mfcc=13, n_fft=400, hop_length=160, n_mels=80, lifter=lifter)
    assert np.abs(mfcc(voice, lifter=lifter) - theirs).max() < 1e-3


@pytest.mark.parametrize("width", [2, 4])
def test_deltas_match_librosa_inside_the_clip(voice, width):
    c = mfcc(voice)
    theirs = librosa.feature.delta(c, width=2 * width + 1)
    assert np.allclose(deltas(c, width)[:, width:-width], theirs[:, width:-width], atol=1e-8)


def test_delta_of_a_ramp_is_its_slope():
    assert np.allclose(deltas(3.0 * np.arange(10.0)[None, :])[0, 2:-2], 3.0)


def test_cmvn_modes(voice):
    c = mfcc(voice)
    assert np.allclose(cmvn(c, "mean").mean(axis=1), 0, atol=1e-9)
    assert np.allclose(cmvn(c, "meanvar").std(axis=1), 1)
    assert cmvn(c, "none") is c


def test_cmvn_removes_a_gain_change(voice):
    quiet = cmvn(mfcc(voice, top_db=None), "mean")
    loud = cmvn(mfcc(4.0 * voice, top_db=None), "mean")
    assert np.abs(quiet - loud).max() < 1e-6


def test_preemphasis_is_a_first_difference():
    assert np.allclose(preemphasis(np.array([1.0, 1.0, 1.0]), 0.97), [1.0, 0.03, 0.03])
