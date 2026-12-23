"""CLI handlers for the burner tester: evaluate the good-unit detector, or score one WAV.

What it is: the commands machine, ablation, levels and score.

Why it exists: this is the customer's question. Train on good units only, then
ask how many faulty ones are caught when 1 good unit in 10 may be flagged.
Deck slides: "Pick the threshold", "The result", "Loudness is not enough", "Break it".
"""
from __future__ import annotations

import json

import numpy as np

from p02_features import OUTPUT_DIR, plots
from p02_features.anomaly import GoodUnitDetector, evaluate, summarise
from p02_features.console import heading, kv, print_table, short_path
from p02_features.embed import embed
from p02_features.faults import GAIN_DB, add_gain, dirty_good_set
from p02_features.store import embeddings_with, load_store, store_config

PROTOCOL_TITLES = {"heldout": "A. Held-out machine (learned from the other three)",
                   "known": "B. Known machine (learned from its own good clips)"}


def machine_data(machine_type: str = "fan", cmvn_mode: str = "none", good_clips: int | None = None) -> dict:
    """The arrays the detector needs, one row per clip."""
    store = load_store(f"mimii_{machine_type}")
    data = {"vectors": embeddings_with(store, cmvn_mode), "levels": store["level_dbfs"].astype(np.float64),
            "machine_id": store["machine_id"], "split": store["split"], "label": store["label"],
            "clip_id": store["clip_id"]}
    if good_clips:
        data = keep_first_good(data, good_clips)
    return data


def keep_first_good(data: dict, good_clips: int) -> dict:
    """Use only the first `good_clips` centroid clips of each machine: how few good units are enough?"""
    keep = np.ones(len(data["label"]), dtype=bool)
    for machine in np.unique(data["machine_id"]):
        members = np.flatnonzero((data["machine_id"] == machine) & (data["split"] == "centroid"))
        keep[members[good_clips:]] = False
    return {key: value[keep] for key, value in data.items()}


def apply_fault(data: dict, fault: str, cmvn_mode: str, n_mels: int) -> dict:
    if fault == "dirty-good":
        return dirty_good_set(data)
    if fault == "gain":
        test, changed = data["split"] == "test", dict(data)
        changed["levels"] = data["levels"] + GAIN_DB * test
        if cmvn_mode == "none":      # with CMVN the gain is already gone
            changed["vectors"] = np.where(test[:, None], add_gain(data["vectors"], n_mels), data["vectors"])
        return changed
    return data


def percent(value: float) -> str:
    return f"{100 * value:.1f}"


def interval(low_high: tuple[float, float], scale: float = 100.0, digits: int = 1) -> str:
    return f"{scale * low_high[0]:.{digits}f} to {scale * low_high[1]:.{digits}f}"


def print_results(title: str, results: list, summary: dict, far: float) -> None:
    heading(title)
    rows = [(f"fan {r.machine_id}", f"{r.threshold:.5f}", percent(r.detection), percent(r.false_alarm),
             f"{r.auc:.3f}", percent(r.detection_at(far))) for r in results]
    rows.append(("mean", "-", percent(summary["detection"]), percent(summary["false_alarm"]),
                 f"{summary['auc']:.3f}", percent(summary["detection_at_far"])))
    print_table(["machine", "threshold", "detected %", "false alarms %", "AUC", f"detected % if FA were {far:.0%}"],
                rows)
    print(f"95% intervals: detected {interval(summary['detection_interval'])} %, false alarms "
          f"{interval(summary['false_alarm_interval'])} %, AUC {interval(summary['auc_interval'], 1.0, 3)}")


def run_machine(args) -> None:
    protocols = ["heldout", "known"] if args.protocol == "both" else [args.protocol]
    data = machine_data(args.type, args.cmvn, args.good_clips)
    n_mels = load_store(f"mimii_{args.type}").config["n_mels"]
    data = apply_fault(data, args.inject, args.cmvn, n_mels)
    heading(f"Good-unit detector on MIMII {args.type}s: scorer {args.scorer}, metric {args.metric}, "
            f"CMVN {args.cmvn}, scale {args.scale}, fault: {args.inject}")
    test = data["split"] == "test"
    kv("test clips", f"{np.sum(test & (data['label'] == 0))} good, {np.sum(test & (data['label'] == 1))} faulty")
    kv("target false-alarm rate", f"{args.far:.0%}")
    options = dict(metric=args.metric, scale=args.scale, scorer=args.scorer, far=args.far)
    by_protocol, summaries = {}, {}
    for protocol in protocols:
        results = evaluate(data, protocol, **options)
        by_protocol[PROTOCOL_TITLES[protocol]] = results
        summaries[protocol] = summarise(results, args.far)
        print_results(PROTOCOL_TITLES[protocol], results, summaries[protocol], args.far)
    if args.save:
        print("plots:", short_path(plots.score_strips(by_protocol, f"machine_scores{args.save}")) + ",",
              short_path(plots.roc_curves(by_protocol, args.far, f"machine_roc{args.save}")))
        save_scores(by_protocol, summaries, args.save)


def save_scores(by_protocol: dict, summaries: dict, suffix: str) -> None:
    """Per-clip scores for the deck's threshold slider, plus the summary numbers."""
    letters = {title: key for key, title in PROTOCOL_TITLES.items()}
    detail = {letters[title]: {r.machine_id: {"threshold": r.threshold, "good": r.good_scores.round(6).tolist(),
                                              "faulty": r.faulty_scores.round(6).tolist()} for r in results}
              for title, results in by_protocol.items()}
    path = OUTPUT_DIR / f"machine_scores{suffix}.json"
    path.write_text(json.dumps({"summary": summaries, "scores": detail}) + "\n")
    print("saved:", short_path(path))


MEAN_MFCC0 = 0       # position of the clip's average level in the 78 numbers

# The ablation table: change one choice at a time. Row 1 is the headline, fixed in PLAN.md.
ABLATIONS = [("78-d, cosine (headline)", {}), ("loudness only", {"scorer": "loudness"}),
             ("78-d without its level number *", {"drop_level": True}),
             ("CMVN mean only", {"cmvn": "mean"}), ("CMVN mean and variance", {"cmvn": "meanvar"}),
             ("euclidean", {"metric": "euclidean"}), ("z-score, cosine", {"scale": "zscore"}),
             ("z-score, euclidean", {"scale": "zscore", "metric": "euclidean"})]


def run_ablation(args) -> None:
    heading(f"One change at a time, MIMII {args.type}s, target false-alarm rate {args.far:.0%}")
    rows = []
    for name, change in ABLATIONS:
        change = dict(change)
        data = machine_data(args.type, change.pop("cmvn", "none"))
        if change.pop("drop_level", False):
            data["vectors"] = np.delete(data["vectors"], MEAN_MFCC0, axis=1)
        row = [name]
        for protocol in ("heldout", "known"):
            s = summarise(evaluate(data, protocol, far=args.far, **change), args.far)
            row += [percent(s["detection"]), percent(s["false_alarm"]), f"{s['auc']:.3f}"]
        rows.append(row)
    print_table(["features", "A detected %", "A false al. %", "A AUC", "B detected %", "B false al. %", "B AUC"], rows)
    print("A = held-out machine, B = known machine. Averages over 4 machines.")
    print("* added after seeing the loudness result; every other row was planned before any result.")


def run_levels(args) -> None:
    """Loudness block by block, in recording order: is level a sign of the fault or of the recording day?"""
    data, store = machine_data(args.type), load_store(f"mimii_{args.type}")
    heading(f"Median level of each block of clips, MIMII {args.type}s, dBFS, in file order")
    for machine in np.unique(data["machine_id"]):
        here = data["machine_id"] == machine
        for label, name in enumerate(("good", "faulty")):
            mine = here & (data["label"] == label)
            medians = [float(np.median(data["levels"][mine & (store["block"] == b)]))
                       for b in np.unique(store["block"][mine])]
            print(f"fan {machine} {name:<7}" + " ".join(f"{m:6.1f}" for m in medians)
                  + f"   spread {max(medians) - min(medians):.1f} dB")


def train_detector(data: dict, machine: str, far: float, protocol: str = "known") -> GoodUnitDetector:
    from p02_features.anomaly import training_machines

    learn = training_machines(data["machine_id"], machine, protocol) & (data["label"] == 0)
    detector = GoodUnitDetector().fit(data["vectors"][learn & (data["split"] == "centroid")])
    return detector.calibrate(data["vectors"][learn & (data["split"] == "threshold")], far)


def run_score(args) -> None:
    from p02_features.datasets import load_at_rate

    store = load_store(f"mimii_{args.type}")
    config = store_config(store)
    detector = train_detector(machine_data(args.type), args.machine, args.far, args.protocol)
    distance = float(detector.score(embed(load_at_rate(args.wav, config.sr), config)[None, :])[0])
    heading(f"{short_path(args.wav)} against good {args.type} {args.machine} ({args.protocol} protocol)")
    kv("distance from the good-unit centroid", f"{distance:.5f}")
    kv("threshold", f"{detector.threshold:.5f}")
    kv("verdict", "FAULTY" if distance > detector.threshold else "GOOD")
