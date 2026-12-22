"""Embedding, distances, nearest centroid, and the FSDD baselines."""
import numpy as np
import sklearn.metrics

from p02_features.embed import NearestCentroid, confusion_matrix, distances, embed, pool, WIDEBAND_CONFIG
from p02_features.run_fsdd import classify, folds
from p02_features.store import embeddings_with


def test_embedding_has_78_numbers_for_any_length(voice):
    assert embed(voice, WIDEBAND_CONFIG).shape == embed(voice[:4_000], WIDEBAND_CONFIG).shape == (78,)


def test_full_cmvn_empties_26_of_the_78_numbers():
    vector = pool(np.random.default_rng(0).normal(size=(13, 50)), "meanvar")
    assert np.allclose(vector[:13], 0, atol=1e-12) and np.allclose(vector[39:52], 1)


def test_cosine_ignores_length_and_euclidean_does_not():
    a, centre = np.array([[1.0, 2.0]]), np.array([[2.0, 1.0]])
    assert np.allclose(distances(a, centre), distances(10 * a, centre))
    assert not np.allclose(distances(a, centre, "euclidean"), distances(10 * a, centre, "euclidean"))


def test_nearest_centroid_and_confusion_matrix():
    vectors = np.array([[1, 0.1], [1, -0.1], [0.1, 1], [-0.1, 1]], dtype=float)
    labels = np.array(["a", "a", "b", "b"])
    guess = NearestCentroid().fit(vectors, labels).predict(np.array([[2.0, 0.0], [0.0, 3.0], [3.0, 1.0]]))
    assert guess.tolist() == ["a", "b", "a"]
    truth = np.array(["a", "b", "b"])
    assert np.array_equal(confusion_matrix(truth, guess, np.array(["a", "b"])),
                          sklearn.metrics.confusion_matrix(truth, guess))


def accuracy(store, target, cmvn_mode="none", split="official"):
    vectors = embeddings_with(store, cmvn_mode)
    truth, guess, _ = classify(vectors, vectors, store[target], folds(store, split), "cosine", "none")
    return np.mean(truth == guess)


def test_digits_and_speakers_are_well_above_chance(fsdd):
    """The headline recipe from PLAN.md: no CMVN, no scaling, cosine."""
    assert accuracy(fsdd, "digit") > 3 * 0.10
    assert accuracy(fsdd, "speaker") > 2 / 6


def test_cmvn_costs_digit_accuracy_on_one_shared_microphone(fsdd):
    """A finding, not a goal: mean CMVN without scaling scores 29.7%, which misses the 3x-chance floor."""
    assert 2 * 0.10 < accuracy(fsdd, "digit", "mean") < accuracy(fsdd, "digit")
