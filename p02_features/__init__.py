"""P2 Feature Factory (Burnprint): log-mel, MFCC, PCA and cosine embeddings from scratch.

What it is: the front end that turns a waveform into the numbers a speech
model reads, plus the simplest useful things you can do with those numbers:
name a spoken digit, name a speaker, and flag a machine that sounds wrong.

Why it exists in a voice agent: Whisper reads log-mel, classic recognizers
read MFCC, and every "does this sound like that?" feature (speaker ID, wake
words, anomaly alarms) starts from an embedding and a distance.

Array layout: library functions return features x frames, like librosa.
The cached stores on disk use frames x features, like most model code.
"""
from __future__ import annotations

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
STORE_DIR = DATA_DIR / "p02_features"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
SAMPLES_DIR = Path(__file__).resolve().parent / "samples"

ASR_RATE_HZ = 16_000
PHONE_RATE_HZ = 8_000
WINDOW_MS = 25
HOP_MS = 10
N_MFCC = 13
EMBEDDING_SIZE = 6 * N_MFCC      # mean and std of 13 MFCC, 13 deltas, 13 delta-deltas
SEED = 0
