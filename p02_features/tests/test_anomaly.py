"""The good-unit detector learns from good clips only, and never from the machine it is tested on."""
import numpy as np
import pytest
import sklearn.metrics

from p02_features import anomaly, metrics
from p02_features.faults import add_gain, dirty_good_set
from p02_features.logmel import log_mel
from p02_features.embed import WIDEBAND_CONFIG, embed


def toy_data(seed=0):
    """Two machines, good clips around one direction, faulty clips around another."""
    rng, rows = np.random.default_rng(seed), []
    for machine in ("00", "02"):
        for split, label, count in (("centroid", 0, 40), ("threshold", 0, 40), ("test", 0, 40), ("test", 1, 40)):
            centre = np.array([1.0, 0.0, 0.0]) if label == 0 else np.array([0.6, 0.8, 0.0])
            rows += [(centre + rng.normal(size=3) * 0.1, -30.0, machine, split, label) for _ in range(count)]
    columns = list(zip(*rows))
    return dict(zip(("vectors", "levels", "machine_id", "split", "label"), map(np.array, columns)))


def test_separable_faults_are_found_in_both_protocols():
    for protocol in anomaly.PROTOCOLS:
        summary = anomaly.summarise(anomaly.evaluate(toy_data(), protocol))
        assert summary["auc"] > 0.99 and summary["detection"] > 0.95
        assert summary["false_alarm"] < 0.3


@pytest.mark.parametrize("protocol", anomaly.PROTOCOLS)
def test_only_permitted_clips_reach_the_detector(protocol):
    """Scramble every clip the detector must not learn from; threshold and good scores must not move."""
    data = toy_data()
    before = anomaly.evaluate_machine(data, "00", protocol)
    mine = data["machine_id"] == "00"
    allowed = (mine if protocol == "known" else ~mine) & (data["label"] == 0) & (data["split"] != "test")
    being_scored = mine & (data["split"] == "test") & (data["label"] == 0)
    changed = {**data, "vectors": data["vectors"].copy()}
    changed["vectors"][~allowed & ~being_scored] = 99.0
    after = anomaly.evaluate_machine(changed, "00", protocol)
    assert after.threshold == before.threshold
    assert np.array_equal(after.good_scores, before.good_scores)


def test_auc_and_roc_match_scikit_learn():
    rng = np.random.default_rng(1)
    good, faulty = rng.normal(size=80).round(1), rng.normal(0.7, size=60).round(1)     # rounding makes ties
    truth, scores = np.r_[np.zeros(80), np.ones(60)], np.r_[good, faulty]
    assert np.isclose(metrics.auc(good, faulty), sklearn.metrics.roc_auc_score(truth, scores))
    false_alarm, detection = metrics.roc_curve(good, faulty)
    assert np.isclose(np.trapezoid(detection, false_alarm), metrics.auc(good, faulty))


def test_detection_at_a_limit():
    good, faulty = np.arange(10.0), np.array([8.5, 9.5, 20.0, 1.0])
    assert metrics.detection_at(good, faulty, 0.10) == 0.75     # one false alarm allowed: threshold 8.5
    assert metrics.detection_at(good, faulty, 0.0) == 0.5


def test_gain_shortcut_equals_real_gain(voice):
    quiet = 0.1 * voice[:32_000]
    louder = embed(quiet * 10 ** (12 / 20), WIDEBAND_CONFIG)
    assert np.allclose(add_gain(embed(quiet, WIDEBAND_CONFIG)[None], 80)[0], louder, atol=1e-6)
    assert log_mel(quiet).max() > -80       # the power floor plays no part here


def test_dirty_good_set_moves_faults_out_of_the_test_set():
    data = toy_data()
    data["row"] = np.arange(len(data["label"]))
    dirty = dirty_good_set(data)
    assert len(set(dirty["row"].tolist())) == len(dirty["row"])
    was_faulty = data["label"][dirty["row"]] == 1
    hidden = was_faulty & (dirty["label"] == 0)
    assert hidden.sum() == 2 * (8 + 8)
    assert "test" not in set(dirty["split"][hidden])


def test_fan_splits_do_not_share_blocks(fans):
    good = fans["label"] == 0
    for machine in np.unique(fans["machine_id"]):
        here = good & (fans["machine_id"] == machine)
        blocks = [set(fans["block"][here & (fans["split"] == s)]) for s in ("centroid", "threshold", "test")]
        assert [len(b) for b in blocks] == [6, 3, 3]
        assert len(set.union(*blocks)) == 12
