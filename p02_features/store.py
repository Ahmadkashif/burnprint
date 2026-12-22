"""The cached feature stores that P3 to P6 read.

What it is: every clip's MFCC, log-mel and 78-d embedding in one .npz file.
Clips differ in length, so all frames are stacked and `offsets` marks where
each clip starts: clip i is mfcc[offsets[i]:offsets[i + 1]].

    from p02_features.store import load_store, clip_features
    store = load_store("fsdd")
    store["embedding"]                  # 3000 x 78, not L2-normalized
    clip_features(store, "mfcc", 0)     # frames x 13 for the first clip

Why it exists: features take a minute to compute and are used hundreds of
times. The file carries its own settings and a format version, so a stale
cache fails loudly instead of feeding wrong numbers to a model.

Layout: features on disk are frames x features. PLAN.md lists every key.
Deck slide: "78 numbers per clip".
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from p02_features import STORE_DIR
from p02_features.datasets import fsdd_clips, load_at_rate
from p02_features.embed import FSDD_CONFIG, WIDEBAND_CONFIG, FeatureConfig, clip_logmel, pool
from p02_features.mfcc import mfcc_from_logmel

FORMAT_VERSION = 1
SHARED_KEYS = {"mfcc", "logmel", "offsets", "embedding", "clip_id", "split", "config_json"}
EXTRA_KEYS = {"fsdd": {"digit", "speaker", "take"},
              "machine": {"machine_id", "label", "block", "level_dbfs"}}
STORE_NAMES = ("fsdd", "fsdd_16k", "mimii_fan", "mimii_pump")


class Store:
    """Read-only access by key. Each array is read from disk once, on first use."""

    def __init__(self, path: Path):
        self.path = path
        self._file = np.load(path, allow_pickle=False)
        self._arrays: dict[str, np.ndarray] = {}
        self.config = json.loads(str(self._file["config_json"]))

    def __getitem__(self, key: str) -> np.ndarray:
        if key not in self._arrays:
            self._arrays[key] = self._file[key]
        return self._arrays[key]

    def keys(self) -> list[str]:
        return list(self._file.files)

    def __len__(self) -> int:
        return len(self["clip_id"])


def store_path(name: str) -> Path:
    return STORE_DIR / f"{name}_v{FORMAT_VERSION}.npz"


def load_store(name: str = "fsdd", path: Path | None = None) -> Store:
    """Open a store and check that this code can read it. Names: fsdd, fsdd_16k, mimii_fan, mimii_pump."""
    path = path or store_path(name)
    if not path.exists():
        kind = "machine" if name.startswith("mimii") else "fsdd"
        raise FileNotFoundError(f"{path} is missing; build it with: ./vl -m p02_features store build --set {kind}")
    store = Store(path)
    found = store.config.get("format_version")
    if found != FORMAT_VERSION:
        raise ValueError(f"{path} has format version {found}, this code reads {FORMAT_VERSION}; rebuild it")
    missing = (SHARED_KEYS | EXTRA_KEYS[store.config["kind"]]) - set(store.keys())
    if missing:
        raise ValueError(f"{path} lacks {sorted(missing)}; rebuild it")
    return store


def clip_features(store: Store, key: str, index: int) -> np.ndarray:
    """One clip's frames x features array from a stacked key ('mfcc' or 'logmel')."""
    start, stop = store["offsets"][index], store["offsets"][index + 1]
    return store[key][start:stop]


def store_config(store: Store) -> FeatureConfig:
    fields = FeatureConfig.__dataclass_fields__
    return FeatureConfig(**{k: v for k, v in store.config.items() if k in fields})


def embeddings_with(store: Store, cmvn_mode: str) -> np.ndarray:
    """The 78-d embeddings again, under another CMVN setting, from the cached MFCCs."""
    if cmvn_mode == "none":
        return store["embedding"].astype(np.float64)
    width = store.config["delta_width"]
    return np.stack([pool(clip_features(store, "mfcc", i).T.astype(np.float64), cmvn_mode, width)
                     for i in range(len(store))])


# [S12] stack every clip's frames and remember where each clip starts
def extract(signals, config: FeatureConfig) -> dict[str, np.ndarray]:
    """Features for an iterable of waveforms. The loop is over clips, never over frames."""
    all_mfcc, all_logmel, vectors, lengths = [], [], [], []
    for x in signals:
        logmel = clip_logmel(x, config)
        coefficients = mfcc_from_logmel(logmel, config.n_mfcc)
        vectors.append(pool(coefficients, "none", config.delta_width))
        all_mfcc.append(coefficients.T.astype(np.float32))
        all_logmel.append(logmel.T.astype(np.float32))
        lengths.append(logmel.shape[1])
    return {"mfcc": np.concatenate(all_mfcc), "logmel": np.concatenate(all_logmel),
            "offsets": np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
            "embedding": np.stack(vectors).astype(np.float32)}


def save_store(name: str, kind: str, config: FeatureConfig, arrays: dict[str, np.ndarray],
               path: Path | None = None) -> Path:
    path = path or store_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    description = json.dumps({"format_version": FORMAT_VERSION, "name": name, "kind": kind, **config.as_dict()})
    partial = path.with_suffix(".partial.npz")
    np.savez(partial, config_json=np.array(description), **arrays)
    partial.rename(path)
    return path


def build_fsdd(sr: int = 8_000, limit: int | None = None, path: Path | None = None) -> tuple[Path, float]:
    """Read, extract and save FSDD. Returns the file and the seconds it took."""
    config = FSDD_CONFIG if sr == FSDD_CONFIG.sr else WIDEBAND_CONFIG
    name = "fsdd" if sr == FSDD_CONFIG.sr else "fsdd_16k"
    clips = fsdd_clips()[:limit]
    started = time.perf_counter()
    arrays = extract((load_at_rate(c.path, config.sr) for c in clips), config)
    arrays |= {"clip_id": np.array([c.path.stem for c in clips]), "split": np.array([c.split for c in clips]),
               "digit": np.array([c.digit for c in clips], dtype=np.int64),
               "speaker": np.array([c.speaker for c in clips]),
               "take": np.array([c.take for c in clips], dtype=np.int64)}
    saved = save_store(name, "fsdd", config, arrays, path)
    return saved, time.perf_counter() - started


def level_dbfs(x: np.ndarray) -> float:
    """RMS level relative to full scale."""
    return float(10.0 * np.log10(np.maximum(np.mean(np.square(x)), 1e-12)))


def build_machine(machine_type: str = "fan", path: Path | None = None) -> tuple[Path, float]:
    from p02_features.mimii import read_manifest

    rows = read_manifest(machine_type)
    started, levels = time.perf_counter(), []

    def signals():
        for row in rows:
            x = load_at_rate(row["path"], WIDEBAND_CONFIG.sr)
            levels.append(level_dbfs(x))
            yield x

    arrays = extract(signals(), WIDEBAND_CONFIG)
    arrays |= {"clip_id": np.array([r["clip"].removesuffix(".wav") for r in rows]),
               "split": np.array([r["split"] for r in rows]),
               "machine_id": np.array([r["machine_id"] for r in rows]),
               "label": np.array([int(r["label"] == "faulty") for r in rows], dtype=np.int64),
               "block": np.array([r["block"] for r in rows], dtype=np.int64),
               "level_dbfs": np.array(levels, dtype=np.float32)}
    saved = save_store(f"mimii_{machine_type}", "machine", WIDEBAND_CONFIG, arrays, path)
    return saved, time.perf_counter() - started


def check_store(store: Store) -> list[str]:
    """Consistency problems, as sentences. An empty list means the store is sound."""
    problems, n, offsets = [], len(store), store["offsets"]
    if len(offsets) != n + 1 or offsets[0] != 0 or np.any(np.diff(offsets) <= 0):
        problems.append("offsets do not describe the clips")
    if offsets[-1] != len(store["mfcc"]) or offsets[-1] != len(store["logmel"]):
        problems.append("offsets do not match the stacked frames")
    if store["embedding"].shape != (n, 6 * store.config["n_mfcc"]):
        problems.append("embedding has the wrong shape")
    for key in ("mfcc", "logmel", "embedding"):
        if not np.all(np.isfinite(store[key])):
            problems.append(f"{key} holds NaN or infinity")
    if len(set(store["clip_id"].tolist())) != n:
        problems.append("clip_id repeats")
    return problems
