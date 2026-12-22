"""Command-line interface: `./vl -m p02_features <subcommand> [flags]`.

    front end    filterbank, logmel, whisper, mfcc
    speech       store, pca, digits, speakers, record
    machines     fetch-machine, machine, ablation, levels, score
    tools        demo, samples, deck-data, all

Why it exists: you change behaviour only through these flags, never by editing
code. `./vl -m p02_features <subcommand> --help` lists them. `all` reruns every
command the deck shows and saves its printout to outputs/log_<name>.txt.
"""
from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path

from p02_features import N_MFCC, OUTPUT_DIR, SEED, STORE_DIR, anomaly, embed, faults, mel, mfcc, mimii
from p02_features import logmel as logmel_module

VOICE_DIR = STORE_DIR / "voice"      # your recordings stay in ./data, which git ignores
SPLITS = ("official", "speaker-out", "random")
SCALES = ("none", "zscore")

# name -> arguments. `all` runs these; the deck quotes their logs.
ALL_RUNS: dict[str, list[str]] = {
    "filterbank": ["filterbank"],
    "filterbank_8k_80": ["filterbank", "--sr", "8000", "--n-fft", "200", "--n-mels", "80", "--scale", "slaney"],
    "filterbank_8k_40": ["filterbank", "--sr", "8000", "--n-fft", "200", "--n-mels", "40", "--scale", "slaney"],
    "logmel": ["logmel"],
    "whisper": ["whisper", "--dtype", "float32"],
    "whisper_float64": ["whisper", "--dtype", "float64"],
    "mfcc": ["mfcc", "--cmvn", "meanvar"],
    "store_info": ["store", "verify"],
    "pca": ["pca"],
    "digits": ["digits", "--cmvn", "none", "mean", "meanvar", "--metric", "cosine", "euclidean",
               "--scale", "none", "zscore"],
    "digits_random": ["digits", "--split", "random"],
    "digits_speaker_out": ["digits", "--split", "speaker-out", "--cmvn", "none", "mean", "meanvar",
                           "--scale", "none", "zscore"],
    "speakers": ["speakers", "--cmvn", "none", "mean", "meanvar", "--metric", "cosine", "euclidean",
                 "--scale", "none", "zscore"],
    "machine": ["machine", "--save", "_headline"],
    "machine_loudness": ["machine", "--scorer", "loudness"],
    "ablation": ["ablation"],
    "levels": ["levels"],
    "machine_5_good": ["machine", "--good-clips", "5"],
    "demo_heldout": ["demo", "--no-play", "--no-pause", "--protocol", "heldout"],
    "demo": ["demo", "--no-play", "--no-pause"],
    "break_wrong_scale": ["whisper", "--clips", "1", "--inject", "wrong-scale"],
    "break_ln": ["whisper", "--clips", "1", "--inject", "ln"],
    "break_last_frame": ["whisper", "--clips", "1", "--inject", "keep-last-frame"],
    "break_wrong_rate": ["digits", "--inject", "wrong-rate"],
    "break_gain_digits": ["digits", "--inject", "gain", "--cmvn", "none", "mean"],
    "break_gain": ["machine", "--inject", "gain"],
    "break_dirty_good": ["machine", "--inject", "dirty-good"],
}


def add_frame_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--input", type=Path, default=None, help="WAV or FLAC (default: a LibriSpeech clip)")
    p.add_argument("--sr", type=int, default=16_000, help="resample to this rate first, in Hz")
    p.add_argument("--n-fft", type=int, default=400, help="window in samples (400 = 25 ms at 16 kHz)")
    p.add_argument("--hop", type=int, default=160, help="step in samples (160 = 10 ms at 16 kHz)")
    p.add_argument("--n-mels", type=int, default=80)


def add_front_end(sub) -> None:
    p = sub.add_parser("filterbank", help="mel triangles vs librosa.filters.mel")
    p.add_argument("--sr", type=int, default=16_000)
    p.add_argument("--n-fft", type=int, default=400)
    p.add_argument("--n-mels", type=int, default=80)
    p.add_argument("--fmin", type=float, default=0.0)
    p.add_argument("--fmax", type=float, default=None, help="top frequency in Hz (default: half the rate)")
    p.add_argument("--scale", nargs="+", choices=mel.SCALES, default=list(mel.SCALES))
    p.add_argument("--norm", choices=("slaney", "none"), default="slaney")

    p = sub.add_parser("logmel", help="log-mel vs librosa, or Whisper mode with a fault")
    add_frame_flags(p)
    p.add_argument("--mode", choices=logmel_module.MODES, default="db")
    p.add_argument("--top-db", type=float, default=80.0, help="dynamic range kept, in dB")
    p.add_argument("--inject", choices=faults.LOGMEL_FAULTS, default="none")

    p = sub.add_parser("whisper", help="Whisper mode vs openai-whisper on LibriSpeech")
    p.add_argument("--clips", type=int, default=3)
    p.add_argument("--dtype", choices=("float32", "float64"), default="float32",
                   help="float32 mirrors Whisper's own arithmetic")
    p.add_argument("--inject", choices=faults.WHISPER_FAULTS, default="none")

    p = sub.add_parser("mfcc", help="DCT, MFCC, deltas and CMVN vs librosa")
    add_frame_flags(p)
    p.add_argument("--n-mfcc", type=int, default=N_MFCC)
    p.add_argument("--delta-width", type=int, default=2, help="frames on each side of the slope fit")
    p.add_argument("--cmvn", choices=mfcc.CMVN_MODES, default="meanvar")
    p.add_argument("--preemphasis", type=float, default=0.0, help="for example 0.97; librosa has no match for it")
    p.add_argument("--lifter", type=float, default=0.0)
    p.add_argument("--inject", choices=faults.MFCC_FAULTS, default="none")


def add_centroid_flags(p: argparse.ArgumentParser, splits: tuple[str, ...]) -> None:
    p.add_argument("--metric", nargs="+", choices=embed.METRICS, default=["cosine"])
    p.add_argument("--cmvn", nargs="+", choices=mfcc.CMVN_MODES, default=["none"])
    p.add_argument("--scale", nargs="+", choices=SCALES, default=["none"])
    p.add_argument("--split", choices=splits, default="official")
    p.add_argument("--inject", choices=faults.DIGIT_FAULTS, default="none")
    p.add_argument("--input", type=Path, default=None, help="also classify your own recording")


def add_speech(sub) -> None:
    p = sub.add_parser("store", help="build or check a cached feature store")
    p.add_argument("action", choices=("build", "verify"))
    p.add_argument("--set", choices=("fsdd", "machine"), default="fsdd")
    p.add_argument("--sr", type=int, choices=(8_000, 16_000), default=8_000, help="FSDD only")
    p.add_argument("--type", choices=mimii.MACHINE_TYPES, default="fan", help="machine only")

    p = sub.add_parser("pca", help="PCA vs DCT on log-mel frames")
    p.add_argument("--utterances", type=int, default=1000)
    p.add_argument("--components", type=int, default=N_MFCC)
    p.add_argument("--seed", type=int, default=SEED)

    add_centroid_flags(sub.add_parser("digits", help="nearest-centroid digit ID"), SPLITS)
    # no speaker-out: a speaker who is absent from training cannot be named
    add_centroid_flags(sub.add_parser("speakers", help="nearest-centroid speaker ID"), ("official", "random"))

    p = sub.add_parser("record", help="record yourself saying a digit (kept in ./data, never committed)")
    p.add_argument("--seconds", type=float, default=2.0)
    p.add_argument("--out", type=Path, default=VOICE_DIR / "my_digit.wav")


def add_machines(sub) -> None:
    p = sub.add_parser("fetch-machine", help="download a slice of MIMII (resumable)")
    p.add_argument("--type", choices=mimii.MACHINE_TYPES, default="fan")
    p.add_argument("--good", type=int, default=300, help="good clips per machine (multiple of 25)")
    p.add_argument("--faulty", type=int, default=100, help="faulty clips per machine (multiple of 10)")
    p.add_argument("--dry-run", action="store_true", help="print the exact size, fetch nothing")
    p.add_argument("--verify-only", action="store_true", help="recheck the clips on disk")

    p = sub.add_parser("machine", help="good-unit detector: detection rate, false alarms, AUC")
    p.add_argument("--type", choices=mimii.MACHINE_TYPES, default="fan")
    p.add_argument("--protocol", choices=("both", *anomaly.PROTOCOLS), default="both")
    p.add_argument("--far", type=float, default=anomaly.DEFAULT_FAR, help="target false-alarm rate")
    p.add_argument("--scorer", choices=anomaly.SCORERS, default="embedding")
    p.add_argument("--metric", choices=embed.METRICS, default="cosine")
    p.add_argument("--cmvn", choices=mfcc.CMVN_MODES, default="none")
    p.add_argument("--scale", choices=SCALES, default="none")
    p.add_argument("--good-clips", type=int, default=None, help="centroid clips per machine (default: all 150)")
    p.add_argument("--inject", choices=faults.MACHINE_FAULTS, default="none")
    p.add_argument("--save", default="", metavar="SUFFIX", help="also save plots and scores under this suffix")

    p = sub.add_parser("ablation", help="the detector with one choice changed at a time")
    p.add_argument("--type", choices=mimii.MACHINE_TYPES, default="fan")
    p.add_argument("--far", type=float, default=anomaly.DEFAULT_FAR)

    p = sub.add_parser("levels", help="loudness block by block: fault, or recording day?")
    p.add_argument("--type", choices=mimii.MACHINE_TYPES, default="fan")

    p = sub.add_parser("score", help="distance and verdict for one WAV")
    p.add_argument("wav", type=Path)
    add_detector_flags(p)


def add_detector_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--type", choices=mimii.MACHINE_TYPES, default="fan")
    p.add_argument("--machine", choices=("00", "02", "04", "06"), default="00")
    p.add_argument("--protocol", choices=anomaly.PROTOCOLS, default="known")
    p.add_argument("--far", type=float, default=anomaly.DEFAULT_FAR)


def add_tools(sub) -> None:
    p = sub.add_parser("demo", help="LIVE DEMO: a good and a faulty fan, from sound to verdict")
    add_detector_flags(p)
    p.add_argument("--input", type=Path, default=None, help="score this WAV instead of the faulty clip")
    p.add_argument("--no-play", action="store_true")
    p.add_argument("--no-pause", action="store_true")
    sub.add_parser("samples", help="cut the four short clips that ship with the repo")
    sub.add_parser("deck-data", help="export the arrays behind the deck's sliders")
    p = sub.add_parser("all", help="rerun the deck's commands and save each printout")
    p.add_argument("--only", nargs="*", default=None, help="only runs whose name starts with one of these")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="./vl -m p02_features", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for add in (add_front_end, add_speech, add_machines, add_tools):
        add(sub)
    return parser


def run_record(args) -> int:
    from p01_phoneline import player

    from p02_features.console import short_path

    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"say one digit now ({args.seconds:.0f} s) ...")
    if not player.record(args.out, args.seconds, 16_000):
        print("cannot record: arecord is missing or no microphone is available")
        return 1
    print("wrote", short_path(args.out))
    print(f"next: ./vl -m p02_features digits --input {short_path(args.out)}")
    return 0


class Tee:
    """Write to the terminal and to a log file at the same time."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def run_all(args) -> None:
    for name, argv in ALL_RUNS.items():
        if args.only and not any(name.startswith(prefix) for prefix in args.only):
            continue
        with open(OUTPUT_DIR / f"log_{name}.txt", "w") as log, contextlib.redirect_stdout(Tee(sys.stdout, log)):
            print("$ ./vl -m p02_features " + " ".join(argv))
            main(argv)


def handler_for(command: str):
    """Import only what the command needs, so --help stays fast."""
    from p02_features import deck_data, demo, run_fsdd, run_machine, run_parity, samples

    return {"filterbank": run_parity.run_filterbank, "logmel": run_parity.run_logmel,
            "whisper": run_parity.run_whisper, "mfcc": run_parity.run_mfcc,
            "store": run_fsdd.run_store, "pca": run_fsdd.run_pca, "digits": run_fsdd.run_digits,
            "speakers": run_fsdd.run_speakers, "record": run_record, "fetch-machine": mimii.run_fetch,
            "machine": run_machine.run_machine, "ablation": run_machine.run_ablation,
            "levels": run_machine.run_levels,
            "score": run_machine.run_score, "demo": demo.run_demo, "deck-data": deck_data.run_deck_data,
            "samples": samples.run_samples, "all": run_all}[command]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        return handler_for(args.command)(args) or 0
    except FileNotFoundError as error:
        print(f"missing data: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
