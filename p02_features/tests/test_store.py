"""The cached stores: round trip, format checks, official split, and extraction speed."""
import json
import os

import numpy as np
import pytest

from p02_features import store as stores
from p02_features.datasets import FSDD_DIR
from p02_features.embed import FSDD_CONFIG, clip_logmel

TIME_LIMIT_S = 60.0


def small_store(tmp_path, version=stores.FORMAT_VERSION):
    rng = np.random.default_rng(0)
    signals = [rng.normal(size=n) * 0.1 for n in (2_000, 5_000, 1_200)]
    arrays = stores.extract(signals, FSDD_CONFIG)
    arrays |= {"clip_id": np.array(["a", "b", "c"]), "split": np.array(["train", "train", "test"]),
               "digit": np.arange(3), "speaker": np.array(["x", "y", "x"]), "take": np.arange(3)}
    path = tmp_path / "small.npz"
    description = json.dumps({"format_version": version, "name": "small", "kind": "fsdd", **FSDD_CONFIG.as_dict()})
    np.savez(path, config_json=np.array(description), **arrays)
    return path, signals


def test_round_trip_and_layout(tmp_path):
    path, signals = small_store(tmp_path)
    store = stores.load_store(path=path)
    assert stores.check_store(store) == []
    for i, x in enumerate(signals):
        logmel = stores.clip_features(store, "logmel", i)
        assert np.allclose(logmel, clip_logmel(x, FSDD_CONFIG).T, atol=1e-4)      # frames x features
        assert stores.clip_features(store, "mfcc", i).shape == (len(logmel), 13)


def test_wrong_version_is_refused(tmp_path):
    path, _ = small_store(tmp_path, version=stores.FORMAT_VERSION + 1)
    with pytest.raises(ValueError, match="format version"):
        stores.load_store(path=path)


def test_recomputed_embedding_equals_the_cached_one(tmp_path):
    store = stores.load_store(path=small_store(tmp_path)[0])
    from p02_features.embed import pool
    again = np.stack([pool(stores.clip_features(store, "mfcc", i).T) for i in range(3)])
    assert np.allclose(again, store["embedding"], atol=1e-3)


def test_fsdd_store_is_complete(fsdd):
    assert stores.check_store(fsdd) == []
    assert len(fsdd) == 3_000
    assert np.sum(fsdd["split"] == "test") == 300
    assert np.array_equal(fsdd["split"] == "test", fsdd["take"] < 5)
    assert len(np.unique(fsdd["speaker"])) == 6


def test_fan_store_is_complete(fans):
    assert stores.check_store(fans) == []
    assert len(fans) == 1_600
    assert set(fans["split"][fans["label"] == 1]) == {"test"}


@pytest.mark.slow
def test_all_of_fsdd_extracts_within_a_minute(tmp_path):
    """[E] Run alone with: ./vl -m pytest p02_features -m slow -s"""
    if not FSDD_DIR.exists():
        pytest.skip("FSDD is not in ./data")
    load = os.getloadavg()[0]
    _, seconds = stores.build_fsdd(path=tmp_path / "timed.npz")
    print(f"\n3,000 FSDD clips in {seconds:.1f} s, load average at start {load:.1f}, shared machine")
    assert seconds < TIME_LIMIT_S
