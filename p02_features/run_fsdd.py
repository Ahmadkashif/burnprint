"""CLI handlers on spoken digits: the store, PCA, and the digit and speaker baselines.

What it is: the commands store, pca, digits and speakers.

Why it exists: these numbers are the bar for P4 and P6. A trained network that
cannot beat "closest average" is not worth its complexity.
Deck slides: "Learned directions next to the DCT", "How many numbers are
enough", "Digits and speakers", "Speaker leakage", "Break it".
"""
from __future__ import annotations

import json
import os

import numpy as np

from p02_features import OUTPUT_DIR, SEED, plots
from p02_features.console import heading, kv, print_table, short_path
from p02_features.embed import NearestCentroid, Scaler, confusion_matrix, embed, replace
from p02_features.mfcc import cmvn, dct_matrix
from p02_features.pca import PCA, basis_reconstruct, cosine_table, mean_squared_error
from p02_features.store import clip_features, embeddings_with, load_store, store_config

RANDOM_TEST_SHARE = 0.1
SHOWN_DIRECTIONS = 8


def run_store(args) -> int:
    from p02_features import store as stores

    if args.action == "build":
        load = os.getloadavg()[0]
        path, seconds = (stores.build_fsdd(args.sr) if args.set == "fsdd" else stores.build_machine(args.type))
        kv("built", short_path(path))
        kv("time to read, extract and save", f"{seconds:.1f} s (load average at start {load:.1f}, shared machine)")
    name = f"mimii_{args.type}" if args.set == "machine" else "fsdd" if args.sr == 8_000 else "fsdd_16k"
    store = load_store(name)
    heading(f"Store {name}, format version {store.config['format_version']}")
    print_table(["key", "shape", "type"],
                [(k, " x ".join(map(str, store[k].shape)) or "scalar", str(store[k].dtype)) for k in store.keys()])
    print("config:", json.dumps(store.config))
    kv("size on disk", store.path.stat().st_size / 1e6, "MB")
    problems = stores.check_store(store)
    kv("consistency check", "passed" if not problems else "; ".join(problems))
    return 1 if problems else 0


# ---------------------------------------------------------------- PCA

def frames_of(store, clip_numbers: np.ndarray) -> np.ndarray:
    return np.concatenate([clip_features(store, "logmel", i) for i in clip_numbers]).astype(np.float64)


def average_mfcc_images(store, n_steps: int = 40) -> np.ndarray:
    """Average MFCC image per digit: stretch every clip to n_steps frames, then average."""
    images = np.zeros((10, store.config["n_mfcc"], n_steps))
    for i, digit in enumerate(store["digit"]):
        c = cmvn(clip_features(store, "mfcc", i).T, "mean")
        picks = np.linspace(0, c.shape[1] - 1, n_steps).round().astype(int)
        images[digit] += c[:, picks]
    return images / np.bincount(store["digit"])[:, None, None]


def run_pca(args) -> None:
    store = load_store("fsdd")
    rng = np.random.default_rng(args.seed)
    train, test = np.flatnonzero(store["split"] == "train"), np.flatnonzero(store["split"] == "test")
    chosen = rng.choice(train, min(args.utterances, len(train)), replace=False)
    fit_frames, new_frames = frames_of(store, chosen), frames_of(store, test)
    pca, k = PCA().fit(fit_frames), args.components
    basis = dct_matrix(fit_frames.shape[1])
    heading(f"PCA on {len(fit_frames)} log-mel frames from {len(chosen)} training clips (seed {args.seed})")
    cumulative = 100 * np.cumsum(pca.explained_ratio)
    print_table(["directions kept", "variance explained %"],
                [(n, float(cumulative[n - 1])) for n in sorted({1, 2, 4, 8, k, 20, 30, 40})])

    cosines = cosine_table(pca.components[:SHOWN_DIRECTIONS], basis[:SHOWN_DIRECTIONS])
    heading("|cosine| between learned directions (rows) and DCT rows (columns)")
    print_table(["PCA"] + [f"DCT{j}" for j in range(SHOWN_DIRECTIONS)],
                [(f"dir{i + 1}", *map(float, row)) for i, row in enumerate(cosines)])
    share = np.sum((pca.components[:k] @ basis[:k].T) ** 2) / k
    kv(f"overlap of the two {k}-d subspaces (1 = the same)", f"{share:.3f}")

    heading(f"Down to {k} numbers per frame and back: mean squared error (dB^2)")
    rows = [(label, mean_squared_error(f, pca.reconstruct(f, k)),
             mean_squared_error(f, basis_reconstruct(f, basis[:k], pca.mean)), float(np.mean((f - pca.mean) ** 2)))
            for label, f in (("training frames", fit_frames), ("official test frames", new_frames))]
    print_table(["frames", "PCA", "DCT", "keeping only the mean"], rows)

    counts = range(1, len(basis))       # with all 40 kept the error is zero, which a log axis cannot show
    paths = [plots.components_vs_dct(pca.components, basis, cosines),
             plots.variance_and_error(pca.explained_ratio, [mean_squared_error(new_frames, pca.reconstruct(new_frames, n))
                                                            for n in counts],
                                      [mean_squared_error(new_frames, basis_reconstruct(new_frames, basis[:n], pca.mean))
                                       for n in counts], k),
             plots.mfcc_per_digit(average_mfcc_images(store))]
    vectors = embeddings_with(store, "mean")
    points = PCA().fit(vectors).transform(vectors)
    paths.append(plots.scatter_by(points, {"digit": store["digit"], "speaker": store["speaker"]}, "embedding_scatter"))
    print("plots:", ", ".join(short_path(p) for p in paths))


# ---------------------------------------------------------------- nearest centroid

def folds(store, split: str, seed: int = SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """(training mask, test mask) pairs. speaker-out makes one fold per speaker."""
    if split == "official":
        test = store["split"] == "test"
        return [(~test, test)]
    if split == "random":
        test = np.random.default_rng(seed).random(len(store)) < RANDOM_TEST_SHARE
        return [(~test, test)]
    return [(store["speaker"] != s, store["speaker"] == s) for s in np.unique(store["speaker"])]


def classify(vectors, test_vectors, labels, split_folds, metric: str, scale: str) -> tuple[np.ndarray, np.ndarray, list]:
    """Pooled truth and predictions over the folds, plus each fold's accuracy."""
    truth, predicted, per_fold = [], [], []
    for train, test in split_folds:
        scaler = Scaler().fit(vectors[train]) if scale == "zscore" else None
        prepare = scaler.transform if scaler else (lambda v: v)
        model = NearestCentroid(metric).fit(prepare(vectors[train]), labels[train])
        guess = model.predict(prepare(test_vectors[test]))
        truth.append(labels[test])
        predicted.append(guess)
        per_fold.append(float(np.mean(guess == labels[test])))
    return np.concatenate(truth), np.concatenate(predicted), per_fold


def faulty_test_vectors(store, vectors: np.ndarray, fault: str, cmvn_mode: str) -> np.ndarray:
    """The vectors the test side sees when something is wrong with its audio."""
    if fault == "none":
        return vectors
    if fault == "gain":
        from p02_features.faults import add_gain

        return vectors if cmvn_mode != "none" else add_gain(vectors, store.config["n_mels"])
    from p02_features.datasets import FSDD_DIR, load_at_rate

    healthy = store_config(store)
    wrong = replace(healthy, sr=2 * healthy.sr, n_fft=2 * healthy.n_fft, hop=2 * healthy.hop)
    changed = vectors.copy()
    for i in np.flatnonzero(store["split"] == "test"):
        x = load_at_rate(FSDD_DIR / f"{store['clip_id'][i]}.wav", healthy.sr)   # 8 kHz samples, labelled 16 kHz
        changed[i] = embed(x, wrong, cmvn_mode)
    return changed


def run_centroids(args, target: str) -> None:
    store = load_store("fsdd")
    labels = store[target]
    chance = 1.0 / len(np.unique(labels))
    split = getattr(args, "split")
    if args.inject == "wrong-rate" and split != "official":
        raise SystemExit("--inject wrong-rate changes the official test clips; use it with --split official")
    split_folds = folds(store, split)
    heading(f"Nearest centroid, {target} ID, split {split}, fault: {args.inject}")
    rows, matrices, saved = [], {}, {}
    for mode in args.cmvn:
        vectors = embeddings_with(store, mode)
        seen_at_test = faulty_test_vectors(store, vectors, args.inject, mode)
        for metric in args.metric:
            for scale in args.scale:
                truth, guess, per_fold = classify(vectors, seen_at_test, labels, split_folds, metric, scale)
                accuracy = float(np.mean(truth == guess))
                spread = f"{100 * min(per_fold):.1f} to {100 * max(per_fold):.1f}" if len(per_fold) > 1 else "-"
                rows.append((metric, mode, scale, len(truth), f"{100 * accuracy:.1f}", spread))
                saved[f"{metric}|{mode}|{scale}"] = accuracy
                classes = np.unique(labels)
                matrices[f"{target}: {metric}, CMVN {mode}, scale {scale}"] = (confusion_matrix(truth, guess, classes), classes)
    print_table(["metric", "CMVN", "scale", "test clips", "accuracy %", "per speaker %"], rows)
    kv("chance", f"{100 * chance:.1f}", "%")
    if args.inject == "none":
        first_two = dict(list(matrices.items())[:2])
        print("plot:", short_path(plots.confusion(first_two, f"confusion_{target}_{split}")))
        record_baselines(target, split, saved)
    if getattr(args, "input", None):
        classify_file(args, store, target)


def record_baselines(target: str, split: str, accuracies: dict[str, float]) -> None:
    """Merge results into outputs/fsdd_baselines.json, which P4 and P6 compare against."""
    path = OUTPUT_DIR / "fsdd_baselines.json"
    known = json.loads(path.read_text()) if path.exists() else {}
    known.setdefault(f"{target}/{split}", {}).update({k: round(v, 4) for k, v in accuracies.items()})
    path.write_text(json.dumps(known, indent=2, sort_keys=True) + "\n")
    print("saved:", short_path(path), "(key: metric|cmvn|scale)")


def classify_file(args, store, target: str) -> None:
    """Your own recording: an out-of-distribution check with no label to score against."""
    from p02_features.datasets import load_at_rate

    config, mode, metric, scale = store_config(store), args.cmvn[0], args.metric[0], args.scale[0]
    vectors = embeddings_with(store, mode)
    vector = embed(load_at_rate(args.input, config.sr), config, mode)[None, :]
    if scale == "zscore":
        scaler = Scaler().fit(vectors)
        vectors, vector = scaler.transform(vectors), scaler.transform(vector)
    guess = NearestCentroid(metric).fit(vectors, store[target]).predict(vector)[0]
    kv(f"{short_path(args.input)} sounds most like {target}", f"{guess} ({metric}, CMVN {mode}, scale {scale})")


def run_digits(args) -> None:
    run_centroids(args, "digit")


def run_speakers(args) -> None:
    run_centroids(args, "speaker")
