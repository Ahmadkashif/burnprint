"""PCA by SVD agrees with scikit-learn, and reconstruction behaves."""
import numpy as np
import sklearn.decomposition

from p02_features.mfcc import dct_matrix
from p02_features.pca import PCA, basis_reconstruct, mean_squared_error


def cloud():
    rng = np.random.default_rng(0)
    return rng.normal(size=(400, 12)) @ rng.normal(size=(12, 12)) + 5.0


def test_matches_scikit_learn_up_to_sign():
    samples = cloud()
    ours, theirs = PCA().fit(samples), sklearn.decomposition.PCA().fit(samples)
    assert np.allclose(ours.explained_variance, theirs.explained_variance_)
    assert np.allclose(np.abs(np.sum(ours.components * theirs.components_, axis=1)), 1.0)


def test_error_falls_to_zero_and_pca_beats_any_other_basis():
    samples = cloud()
    pca, basis = PCA().fit(samples), dct_matrix(12)
    errors = [mean_squared_error(samples, pca.reconstruct(samples, k)) for k in range(1, 13)]
    assert np.all(np.diff(errors) < 0) and errors[-1] < 1e-20
    for k in range(1, 12):
        assert errors[k - 1] <= mean_squared_error(samples, basis_reconstruct(samples, basis[:k], pca.mean))
