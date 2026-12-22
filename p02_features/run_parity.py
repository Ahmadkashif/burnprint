"""CLI handlers that check our front end against librosa, SciPy and Whisper.

What it is: the commands filterbank, logmel, whisper and mfcc. Each prints the
largest difference between our numbers and the reference library's.

Why it exists: "from scratch" only counts if it matches. A front end that is
nearly right makes a recognizer slightly worse, and nothing ever says so.
Deck slides: "One matrix multiply", "Parity", "The DCT basis", "Break it".
"""
from __future__ import annotations

import numpy as np

from p02_features import plots
from p02_features.console import heading, kv, print_table, short_path
from p02_features.datasets import librispeech_clips, load_at_rate
from p02_features.logmel import log_mel, pad_or_trim
from p02_features.mel import empty_bands, hz_to_mel, mel_filterbank

THIRTY_SECONDS = 30 * 16_000


def max_difference(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).max())


def run_filterbank(args) -> None:
    import librosa

    norm = None if args.norm == "none" else args.norm
    fmax = args.fmax or args.sr / 2
    heading(f"Mel filterbank: {args.n_mels} bands, n_fft {args.n_fft}, {args.sr} Hz, norm {args.norm}")
    ours, theirs, rows = {}, {}, []
    for scale in args.scale:
        htk = scale == "htk"
        ours[scale] = mel_filterbank(args.sr, args.n_fft, args.n_mels, args.fmin, fmax, htk, norm)
        theirs[scale] = librosa.filters.mel(sr=args.sr, n_fft=args.n_fft, n_mels=args.n_mels, fmin=args.fmin,
                                            fmax=fmax, htk=htk, norm=norm, dtype=np.float64)
        rows.append((scale, "x".join(map(str, ours[scale].shape)), f"{hz_to_mel(1000.0, htk):.2f}",
                     f"{max_difference(ours[scale], theirs[scale]):.1e}", empty_bands(ours[scale]),
                     int(np.sum(np.count_nonzero(ours[scale], axis=1) == 1))))
    print_table(["scale", "matrix", "1000 Hz in mel", "max diff vs librosa", "empty bands", "one-bin bands"], rows)
    path = plots.filterbank_overlay(np.arange(args.n_fft // 2 + 1) * args.sr / args.n_fft, ours, theirs,
                                    f"filterbank_{args.sr // 1000}k_{args.n_mels}")
    print("plot:", short_path(path))


def load_input(args) -> np.ndarray:
    return load_at_rate(args.input or librispeech_clips(1)[0], args.sr)


def run_logmel(args) -> None:
    import librosa

    x = load_input(args)
    options = dict(sr=args.sr, n_fft=args.n_fft, hop=args.hop, n_mels=args.n_mels)
    heading(f"Log-mel, mode {args.mode}, fault: {args.inject}")
    ours = log_mel(x, mode=args.mode, top_db=args.top_db, fault=args.inject, **options)
    kv("audio", f"{len(x)} samples, {len(x) / args.sr:.2f} s")
    kv("shape (mel bands x frames)", " x ".join(map(str, ours.shape)))
    if args.mode == "whisper":
        reference = log_mel(x, mode="whisper", **options)
        name = "our own healthy Whisper-mode output"
    else:
        power = librosa.feature.melspectrogram(y=x, sr=args.sr, n_fft=args.n_fft, hop_length=args.hop,
                                               n_mels=args.n_mels)
        reference, name = librosa.power_to_db(power, top_db=args.top_db), "librosa"
    kv(f"max difference vs {name}", f"{max_difference(ours, reference):.2e}", "dB" if args.mode == "db" else "")
    unit = "dB" if args.mode == "db" else "scaled"
    print("plot:", short_path(plots.logmel_triplet(ours, reference, f"logmel_{args.mode}" + ("" if args.inject == "none" else f"_{args.inject}"), name, unit)))


def whisper_reference(x: np.ndarray) -> np.ndarray:
    import whisper

    return whisper.log_mel_spectrogram(x.astype(np.float32)).numpy()


def run_whisper(args) -> None:
    heading(f"Whisper parity on {args.clips} LibriSpeech clips, {args.dtype}, fault: {args.inject}")
    rows = []
    for path in librispeech_clips(args.clips):
        x = load_at_rate(path, 16_000)
        for label, audio in ((f"{len(x) / 16_000:.1f} s", x), ("padded to 30 s", pad_or_trim(x, THIRTY_SECONDS))):
            ours = log_mel(audio, mode="whisper", dtype=args.dtype, fault=args.inject)
            theirs = whisper_reference(audio)
            same = ours.shape == theirs.shape
            shared = min(ours.shape[1], theirs.shape[1])
            difference = max_difference(ours[:, :shared], theirs[:, :shared])
            rows.append((path.stem, label, "x".join(map(str, ours.shape)), "yes" if same else "NO",
                         f"{difference:.1e}"))
            if not rows[1:] and args.inject == "none":
                plots.logmel_triplet(ours[:, :shared], theirs[:, :shared], f"whisper_parity_{args.dtype}", "openai-whisper",
                                     "scaled")
    print_table(["clip", "length", "our shape", "same shape", "max diff"], rows)
    kv("largest difference", max(rows, key=lambda r: float(r[-1]))[-1])


def run_mfcc(args) -> None:
    import librosa

    from p02_features.mfcc import cmvn, dct_matrix, deltas, mfcc

    x = load_input(args)
    heading(f"MFCC: {args.n_mfcc} of {args.n_mels} coefficients, fault: {args.inject}")
    basis = dct_matrix(args.n_mels)
    kv("largest entry of |D D^T - I|", f"{max_difference(basis @ basis.T, np.eye(args.n_mels)):.1e}")
    ours = mfcc(x, args.n_mfcc, args.lifter, args.preemphasis, sr=args.sr, n_fft=args.n_fft, hop=args.hop,
                n_mels=args.n_mels, fault=args.inject)
    theirs = librosa.feature.mfcc(y=x, sr=args.sr, n_mfcc=args.n_mfcc, n_fft=args.n_fft, hop_length=args.hop,
                                  n_mels=args.n_mels, lifter=args.lifter)
    kv("shape (coefficients x frames)", " x ".join(map(str, ours.shape)))
    kv("max difference vs librosa.feature.mfcc", f"{max_difference(ours, theirs):.1e}")
    slope = deltas(ours, args.delta_width)
    reference = librosa.feature.delta(ours, width=2 * args.delta_width + 1)
    inside = slice(args.delta_width, -args.delta_width)
    kv("deltas vs librosa.feature.delta, inner frames", f"{max_difference(slope[:, inside], reference[:, inside]):.1e}")
    normal = cmvn(ours, args.cmvn)
    heading(f"First coefficients over the clip, CMVN {args.cmvn}")
    print_table(["MFCC", "mean before", "std before", "mean after", "std after"],
                [(k, float(ours[k].mean()), float(ours[k].std()), round(float(normal[k].mean()), 9) + 0.0,
                  float(normal[k].std())) for k in range(min(5, args.n_mfcc))])
