"""Cut the short clips that ship with the repo, so the deck has sound without the dataset.

What it is: three 5-second fan clips and one spoken digit, written to samples/.
Fan clips are picked by rule, not by ear: the clip with the middle distance of
its group (good, faulty and missed, faulty and caught) on fan 00.

Why it exists: these files stay under CC BY-SA 4.0, so NOTICE.md and
SOURCES.txt must say exactly where each came from and what was changed.
"""
from __future__ import annotations

import shutil

import numpy as np

from p01_phoneline.io import write_wav
from p02_features import SAMPLES_DIR
from p02_features.console import print_table
from p02_features.datasets import FSDD_DIR, load_at_rate
from p02_features.demo import LISTEN_SECONDS, PLAYBACK_GAIN_DB, listening_copy, median_clip, verdict
from p02_features.mimii import machine_dir
from p02_features.run_machine import machine_data, train_detector

FAN = "00"
DIGIT_CLIP = "7_jackson_0.wav"


def run_samples(args) -> None:
    data = machine_data("fan")
    detector = train_detector(data, FAN, 0.10, "known")
    scores = detector.score(data["vectors"])
    test = (data["machine_id"] == FAN) & (data["split"] == "test")
    faulty, over = data["label"] == 1, scores > detector.threshold
    groups = {"fan_good": test & ~faulty, "fan_faulty_missed": test & faulty & ~over,
              "fan_faulty_caught": test & faulty & over}
    rows = []
    SAMPLES_DIR.mkdir(exist_ok=True)
    for name, members in groups.items():
        index = median_clip(scores, np.flatnonzero(members))
        x = load_at_rate(machine_dir("fan") / f"{data['clip_id'][index]}.wav", 16_000)
        write_wav(SAMPLES_DIR / f"{name}.wav", listening_copy(x, 16_000), 16_000)
        rows.append((f"{name}.wav", f"MIMII 6_dB_fan {data['clip_id'][index]}.wav", f"{scores[index]:.5f}",
                     verdict(scores[index], detector.threshold)))
    shutil.copyfile(FSDD_DIR / DIGIT_CLIP, SAMPLES_DIR / "digit_seven.wav")
    rows.append(("digit_seven.wav", f"FSDD {DIGIT_CLIP}", "-", "-"))
    print_table(["file", "source", "distance", "verdict"], rows)
    print(f"Fan clips: channel 1 of 8, first {LISTEN_SECONDS:.0f} s, raised by {PLAYBACK_GAIN_DB:.0f} dB. "
          f"Threshold {detector.threshold:.5f}, set on the original full clips.")
