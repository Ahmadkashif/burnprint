# Burnprint

Flags a burner that sounds wrong, the way the best test technician hears it.

P2 of a 20-build voice AI portfolio: **Feature Factory**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** End-of-line test technicians at commercial foodservice equipment makers (Middleby-scale plants).

**The problem, in their words** (paraphrased from research notes): "Our test technician knows by the sound of a burner that a unit isn't right, even inside limits, and nobody else can."

**Status:** Built. The features match the reference libraries. The fault detector is a weak baseline, and a level meter beats it.

## Results

| Public fan recordings (MIMII), target 10% false alarms | Faults found | False alarms | AUC |
|---|---|---|---|
| 78 numbers, a fan it never heard | 34.2% | 28.3% | 0.649 |
| 78 numbers, a fan it knows | 62.5% | 10.7% | 0.864 |
| Loudness only, a fan it never heard | 79.5% | 24.3% | 0.781 |
| Loudness only, a fan it knows | 85.2% | 10.3% | 0.934 |

- Largest difference from Whisper's own log-mel: 0.000018 (limit 0.0001).
- Spoken digits by nearest average: 84.0% on known voices, 60.6% on a new voice. Chance is 10%.

**No burner was recorded.** These results are about fans, and they do not show that this works in a factory. `REPORT.md` has every table and its limits.

## Run it

From this folder:

```
./vl -m p02_features fetch-machine         # once: 2.93 GB transfer, 0.51 GB kept, resumable
./vl -m p02_features store build --set fsdd       # once: cache the digit features
./vl -m p02_features store build --set machine    # once: cache the fan features
./vl -m p02_features demo                  # good fan, faulty fan, verdict, with sound
./vl -m p02_features all                   # every table in REPORT.md
./vl -m pytest p02_features -q
```

`./vl -m p02_features --help` lists the commands. Each command's `--help` lists its flags.

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use Python 3.12 with numpy, scipy, matplotlib, librosa, scikit-learn, openai-whisper, pytest and torch (CPU), and put P1's package `p01_phoneline` (the toneline repo) on the path.

## Data

- Digits: Free Spoken Digit Dataset in `data/`. Speech: LibriSpeech dev-clean.
- Fans: `fetch-machine --type fan` reads only the needed byte ranges of the MIMII zip and saves to `data/mimii_fan_6dB/`. `--type pump` does the same for pumps, into `data/mimii_pump_6dB/`. Pumps were not fetched or tested in this build.
- `record` saves your own voice under `data/p02_features/voice/`, which git ignores. No result on the owner's voice has been measured.

## Use the cached features

```python
from p02_features.store import load_store
fans = load_store("mimii_fan")     # or "fsdd"
fans["embedding"].shape            # (1600, 78)
```

Clip `i` owns frames `offsets[i]:offsets[i + 1]` of `mfcc` and `logmel`. The file carries a format version, and an old file fails on load.

## Read more

- `REPORT.md`: every result, with limits.
- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p02.html`
- `CLAUDE.md`: the rules the building agent follows.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.

## Contributing

Commits and pull requests follow `~/Desktop/code/GITHUB-WORKFLOW.md`. Read it before any git or GitHub command.
