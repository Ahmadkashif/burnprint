"""Export the small real arrays that the deck's live widgets draw.

What it is: one command, deck-data, that writes outputs/deck_data.js.

Why it exists: the sliders in the deck move over measured data, not made-up
curves, and this file shows where each array came from. Deck slides: "Why the
log", "The DCT, live", "PCA, live", "Pick the threshold".
"""
from __future__ import annotations

import json

import numpy as np

from p02_features import OUTPUT_DIR, SEED
from p02_features.console import kv, short_path
from p02_features.datasets import librispeech_clips, load_at_rate
from p02_features.logmel import log_mel
from p02_features.store import load_store

EXCERPT_FRAMES = slice(60, 200)       # 1.4 s of speech, 10 ms per frame
CLOUD_BANDS = (8, 12)                 # two nearby mel bands: loud in one usually means loud in the other
CLOUD_POINTS = 300


def speech_excerpt() -> dict:
    """An unclamped log-mel excerpt, so the deck can apply its own top_db."""
    path = librispeech_clips(1)[0]
    logmel = log_mel(load_at_rate(path, 16_000), top_db=None)
    excerpt = logmel[:, EXCERPT_FRAMES]
    return {"clip": path.stem, "peak_db": round(float(logmel.max()), 1), "db": excerpt.T.round(1).tolist()}


def band_cloud() -> dict:
    frames = load_store("fsdd")["logmel"]
    picks = np.random.default_rng(SEED).choice(len(frames), CLOUD_POINTS, replace=False)
    return {"bands": CLOUD_BANDS, "points": frames[picks][:, CLOUD_BANDS].round(1).tolist()}


def run_deck_data(args) -> None:
    data = {"speech": speech_excerpt(), "cloud": band_cloud()}
    scores = OUTPUT_DIR / "machine_scores_headline.json"
    if scores.exists():
        data["machine"] = json.loads(scores.read_text())
    path = OUTPUT_DIR / "deck_data.js"
    path.write_text("window.P02 = " + json.dumps(data, separators=(",", ":")) + ";\n")
    kv("saved " + short_path(path), path.stat().st_size / 1e3, "kB")
