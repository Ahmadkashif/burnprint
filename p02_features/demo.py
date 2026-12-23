"""Live demo: a good fan and a faulty fan, from sound to verdict in eight steps.

    ./vl -m p02_features demo                        pause after each step, play audio
    ./vl -m p02_features demo --no-pause --no-play   print everything in one go
    ./vl -m p02_features demo --machine 04           another fan
    ./vl -m p02_features demo --protocol heldout     learn "good" from the other fans only
    ./vl -m p02_features demo --input my.wav         score your own recording as the suspect

What it is: the whole project on two clips. Clips are not cherry-picked: each
one has the median distance of its class, so half its class scores higher and
half lower. If the typical faulty clip passes, the demo shows it passing.

Why it exists: the customer's best technician hears a bad unit but cannot
explain it. This shows a rule anyone can check: distance from "good".
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from p01_phoneline import player
from p01_phoneline.io import write_wav
from p02_features import OUTPUT_DIR, plots
from p02_features.anomaly import evaluate, summarise
from p02_features.console import kv, print_table, short_path
from p02_features.datasets import load_at_rate
from p02_features.embed import clip_logmel, l2_normalize, pool
from p02_features.mfcc import mfcc_from_logmel
from p02_features.mimii import machine_dir
from p02_features.pca import PCA
from p02_features.run_machine import PROTOCOL_TITLES, machine_data, percent, train_detector
from p02_features.store import level_dbfs, load_store, store_config

DEMO_DIR = OUTPUT_DIR / "demo"
LISTEN_SECONDS = 5.0
PLAYBACK_GAIN_DB = 20.0      # the fans were recorded near -46 dBFS, too quiet for laptop speakers
TOTAL_STEPS = 8
ROW_NAMES = [f"{stat} of {kind}{k}" for stat in ("mean", "std")
             for kind in ("MFCC ", "delta ", "delta-delta ") for k in range(13)]


def listening_copy(x: np.ndarray, rate_hz: int) -> np.ndarray:
    """The first seconds, turned up by one fixed gain. Scoring always uses the untouched clip."""
    return np.clip(x[:int(LISTEN_SECONDS * rate_hz)] * 10 ** (PLAYBACK_GAIN_DB / 20), -1.0, 1.0)


class Stepper:
    def __init__(self, pause: bool, play: bool):
        self.pause, self.play, self.number = pause and sys.stdin.isatty(), play and player.can_play(), 0

    def start(self, title: str, what: str) -> None:
        if self.number and self.pause:
            input("\n  press Enter for the next step ")
        self.number += 1
        print(f"\n{'=' * 78}\n STEP {self.number} of {TOTAL_STEPS}  {title}\n{'=' * 78}\n{what}")

    def listen(self, label: str, x: np.ndarray, rate_hz: int) -> None:
        path = write_wav(DEMO_DIR / f"{label.replace(' ', '_')}.wav", listening_copy(x, rate_hz), rate_hz)
        print(f"  audio: {short_path(path)}   (first {LISTEN_SECONDS:.0f} s, played {PLAYBACK_GAIN_DB:.0f} dB louder)")
        if self.play:
            print("  playing ...")
            player.play(path)


def median_clip(scores: np.ndarray, members: np.ndarray) -> int:
    """The clip whose score is the middle one of its class."""
    order = members[np.argsort(scores[members], kind="stable")]
    return int(order[(len(order) - 1) // 2])


def verdict(distance: float, threshold: float) -> str:
    return "FAULTY" if distance > threshold else "GOOD"


class Case:
    """One clip on its way from sound to verdict."""

    def __init__(self, name: str, path: Path, config, detector):
        self.name, self.path = name, path
        self.x = load_at_rate(path, config.sr)
        self.logmel = clip_logmel(self.x, config)
        self.mfcc = mfcc_from_logmel(self.logmel, config.n_mfcc)
        self.vector = pool(self.mfcc, "none", config.delta_width)
        self.distance = float(detector.score(self.vector[None, :])[0])


def pick_cases(args, data: dict, detector, config) -> tuple[list[Case], Case | None]:
    """A typical good clip, a typical faulty clip (or your file), and a faulty clip that slips through."""
    here = (data["machine_id"] == args.machine) & (data["split"] == "test")
    good, faulty = np.flatnonzero(here & (data["label"] == 0)), np.flatnonzero(here & (data["label"] == 1))
    scores = detector.score(data["vectors"])

    def case(name: str, index: int) -> Case:
        return Case(name, machine_dir(args.type) / f"{data['clip_id'][index]}.wav", config, detector)

    suspect = (Case("your recording", args.input, config, detector) if args.input
               else case("faulty fan", median_clip(scores, faulty)))
    missed = faulty[scores[faulty] <= detector.threshold]
    slipped = case("missed fault", median_clip(scores, missed)) if len(missed) else None
    return [case("good fan", median_clip(scores, good)), suspect], slipped


def show_numbers(cases: list[Case]) -> None:
    good, suspect = (l2_normalize(c.vector) for c in cases)
    largest = np.argsort(-np.abs(good - suspect))[:5]
    print_table(["of the 78 numbers, the 5 that differ most", cases[0].name, cases[1].name],
                [(ROW_NAMES[i], float(cases[0].vector[i]), float(cases[1].vector[i])) for i in largest])


def show_map(args, data: dict, cases: list[Case]) -> None:
    here = data["machine_id"] == args.machine
    learned = here & (data["label"] == 0) & (data["split"] == "centroid")
    pca = PCA().fit(l2_normalize(data["vectors"][learned]))
    test = here & (data["split"] == "test")
    points = pca.transform(l2_normalize(data["vectors"][test]))
    marked = {c.name: pca.transform(l2_normalize(c.vector)[None, :])[0] for c in cases}
    path = plots.machine_map(points, data["label"][test] == 1, marked,
                             f"{args.type} {args.machine}: test clips on the two main directions of good clips")
    kv("share of the good clips' variation on this map", f"{100 * pca.explained_ratio[:2].sum():.0f}", "%")
    print("  plot:", short_path(path))


def run_demo(args) -> None:
    store = load_store(f"mimii_{args.type}")
    config, data = store_config(store), machine_data(args.type)
    detector = train_detector(data, args.machine, args.far, args.protocol)
    cases, slipped = pick_cases(args, data, detector, config)
    step = Stepper(not args.no_pause, not args.no_play)
    source = "its own earlier good clips" if args.protocol == "known" else "good clips of the OTHER machines"
    print(f"Fan {args.machine} from MIMII (public recordings of fans, not burners).")
    print(f"The detector learned 'good' from {source}. It has never seen a faulty clip.")

    for case, title in zip(cases, ("A good unit", "The unit under test")):
        step.start(title, f"{case.name}: {short_path(case.path)}")
        kv("level", f"{level_dbfs(case.x):.1f}", "dBFS")
        step.listen(case.name, case.x, config.sr)

    step.start("Sound to log-mel", "Each 25 ms of sound becomes 80 band levels, 100 times a second.")
    kv("samples in", len(cases[0].x))
    kv("log-mel out (bands x frames)", " x ".join(map(str, cases[0].logmel.shape)))
    print("  plot:", short_path(plots.two_logmels({c.name: c.logmel for c in cases}, "machine_logmels")))

    step.start("Log-mel to 78 numbers", "13 MFCC, their slopes and the slopes of the slopes: mean and std of each.")
    show_numbers(cases)

    step.start("Where the clips land", "A flat map of the 78 numbers, fitted on good clips only.")
    show_map(args, data, cases)

    step.start("The verdict", f"Threshold: only {args.far:.0%} of other good clips sit further out.")
    print_table(["unit", "distance", "threshold", "verdict"],
                [(c.name, f"{c.distance:.5f}", f"{detector.threshold:.5f}", verdict(c.distance, detector.threshold))
                 for c in cases])

    step.start("Where it fails", "A faulty unit that the rule calls good.")
    if slipped:
        kv("clip", short_path(slipped.path))
        kv("distance", f"{slipped.distance:.5f} (threshold {detector.threshold:.5f})")
        step.listen(slipped.name, slipped.x, config.sr)
    else:
        print(f"  None on this machine: every faulty test clip of fan {args.machine} is over the threshold.")

    step.start("The score", f"All 4 fans, target false-alarm rate {args.far:.0%}.")
    rows = []
    for scorer, name in (("embedding", "78 numbers"), ("loudness", "loudness only")):
        for protocol in ("heldout", "known"):
            s = summarise(evaluate(data, protocol, scorer=scorer, far=args.far), args.far)
            rows.append((name, PROTOCOL_TITLES[protocol], percent(s["detection"]), percent(s["false_alarm"]),
                         f"{s['auc']:.3f}"))
    print_table(["detector", "test", "detected %", "false alarms %", "AUC"], rows)
    print("\nOn these recordings a plain level meter beats the 78 numbers. See `levels` for why to doubt both.")
