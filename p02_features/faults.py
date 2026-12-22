"""Every deliberate mistake the CLI can inject, in one place.

What it is: the --inject names, what each one simulates, and the faults that
act on whole feature sets. The three front-end faults that sit inside the
log-mel code (wrong-scale, ln, keep-last-frame) are switched on in logmel.py.

Why it exists: none of these mistakes raises an error in production. You learn
to recognise the symptom by causing it on purpose.
Deck slide: "Break it".
"""
from __future__ import annotations

import numpy as np

from p02_features import SEED

LOGMEL_FAULTS = ("none", "wrong-scale", "ln", "wrong-rate")
WHISPER_FAULTS = ("none", "wrong-scale", "ln", "keep-last-frame")
MFCC_FAULTS = ("none", "wrong-scale")
DIGIT_FAULTS = ("none", "wrong-rate", "gain")
MACHINE_FAULTS = ("none", "gain", "dirty-good")

GAIN_DB = 12.0
DIRTY_FRACTION = 0.2       # share of the "good" training clips that are really faulty


# [S16] a louder microphone moves exactly one MFCC
def add_gain(embeddings: np.ndarray, n_mels: int, gain_db: float = GAIN_DB) -> np.ndarray:
    """The embedding of the same clips recorded gain_db louder.

    Gain adds gain_db to every log-mel band. The DCT sends a constant to
    coefficient 0 only, where it becomes gain_db * sqrt(n_mels). No other
    number changes, as long as the audio does not clip.
    """
    louder = embeddings.copy()
    louder[:, 0] += gain_db * np.sqrt(n_mels)
    return louder


def dirty_good_set(data: dict[str, np.ndarray], fraction: float = DIRTY_FRACTION,
                   seed: int = SEED) -> dict[str, np.ndarray]:
    """Pass off some faulty clips as good training clips, the way a sloppy good-unit recording day would.

    Each machine gives up faulty clips to its centroid and threshold sets. They
    leave the test set, so the detector is never tested on a clip it learned from.
    """
    rng = np.random.default_rng(seed)
    split, label, keep = data["split"].copy(), data["label"].copy(), np.ones(len(data["label"]), dtype=bool)
    for machine in np.unique(data["machine_id"]):
        here = data["machine_id"] == machine
        spare = rng.permutation(np.flatnonzero(here & (data["label"] == 1)))
        for part in ("centroid", "threshold"):
            members = np.flatnonzero(here & (data["label"] == 0) & (data["split"] == part))
            swap = int(round(fraction * len(members)))
            keep[rng.choice(members, swap, replace=False)] = False
            moved, spare = spare[:swap], spare[swap:]
            split[moved], label[moved] = part, 0
    return {key: value[keep] for key, value in {**data, "split": split, "label": label}.items()}
