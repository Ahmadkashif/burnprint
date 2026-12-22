# Plan: P2 Feature Factory (Burnprint)

Status: waiting for approval. No build code is written and nothing is installed or downloaded yet.
Numbers marked "checked" were read from the source on 22 Dec 2026. Numbers marked "estimate" have not been measured.

## a. Scope

**From the spec**

1. Mel scale (HTK and Slaney) and triangular filterbanks, matching librosa.
2. Log-mel in two modes: `db` (matches librosa) and `whisper` (matches `whisper.log_mel_spectrogram`).
3. MFCC: DCT-II matrix from the formula, 13 coefficients, deltas, CMVN.
4. PCA through `np.linalg.svd`: explained variance, reconstruction, comparison with the DCT basis.
5. 78-d utterance embedding (mean and std of 13 MFCC + delta + delta-delta), cosine distance, nearest centroid.
6. Digit ID and speaker ID baselines on the official FSDD split, with confusion matrices.
7. A cached FSDD feature store for P3 to P6.
8. `REPORT.md` with the spec's plots and tables.

**Customer add-on from the brief**

Score a machine by its cosine distance to a good-unit centroid. Fit the centroid and the threshold on good clips only. Report detection rate at a fixed false-alarm rate, and ROC AUC, on held-out machines.

The sound set is MIMII fans at 6 dB SNR (section d). It fits the licence and size limits, so the synthetic burner proxy is not built.

**Not in scope:** the spec's stretch goals, and the 4-machine-type version of MIMII.

### How the machine task is evaluated

MIMII public 1.0 has four fan product models: `id_00`, `id_02`, `id_04`, `id_06`. Two protocols answer different questions. Both are fixed here, before any result is seen.

| Protocol | Centroid and threshold come from | Scored on | Question |
|---|---|---|---|
| **A. Held-out machine (headline, as the brief asks)** | good clips of 3 machines | all test clips of the 4th machine, rotated over all 4 | Does it work on a machine it has never heard? |
| **B. Known machine** | good clips of the same machine, earlier blocks | good clips from later blocks, plus faulty clips | Does it work once you have recorded good examples of this product? |

- Good clips are split by contiguous block of file numbers, never at random. Neighbouring 10 s clips may come from one recording, and a random split could leak it. Per machine: 150 clips for the centroid, 75 for the threshold, 75 for the test.
- The threshold is the 90th percentile of good-clip distances on the threshold clips, so the target false-alarm rate is 10%. The report gives the false-alarm rate actually reached on test clips next to the detection rate. With 75 good test clips per machine, one clip is 1.3 points, so every rate gets a bootstrap 95% interval.
- Headline features: the 78-d embedding as the spec defines it, L2-normalized, no scaling. Everything else is a labelled ablation.
- Two sanity checks: a loudness-only detector (RMS level), to see if the embedding only hears volume, and per-dimension z-scoring with good-unit statistics.
- Protocol A may land near chance, because the product models may differ from each other more than good differs from faulty. If so, that is the finding, and it goes in the headline.

## b. Files and modules

```
p02_features/
  __init__.py      constants: rates, window, hop, mel and MFCC defaults
  __main__.py      argparse CLI
  mel.py           hz_to_mel, mel_to_hz, mel_filterbank(sr, n_fft, n_mels, fmin, fmax, htk, norm)
  logmel.py        power STFT from P1, power_to_db, log_mel(mode="db" or "whisper")
  mfcc.py          dct_matrix, mfcc, deltas, cmvn
  pca.py           PCA by SVD: fit, transform, inverse, explained variance
  embed.py         embed (78-d), l2_normalize, cosine, euclidean, NearestCentroid, confusion matrix
  store.py         build, load and verify the cached feature stores
  datasets.py      FSDD and LibriSpeech file lists, official split, speaker IDs
  mimii.py         fetch a slice of MIMII by HTTP range requests; manifest and split
  anomaly.py       good-unit centroid, threshold, protocols A and B
  metrics.py       ROC, AUC, detection at a fixed false-alarm rate, bootstrap interval
  faults.py        every --inject fault in one place
  plots.py         all figures
  console.py       headings and tables
  demo.py          the live demo
  run_parity.py    handlers: filterbank, logmel, whisper, mfcc
  run_fsdd.py      handlers: pca, digits, speakers, cmvn
  run_machine.py   handlers: machine, score
  tests/           see section f
  outputs/         real stdout (*.txt) and plots
REPORT.md          the written findings
```

P1 supplies `stft`, `frame`, `resample_to`, `load_audio`, `write_wav` and `player`. P1's `stft` pads with zeros and Whisper pads by reflection, so `logmel.py` does the reflect padding and calls P1 with `center=False`.

## c. CLI

`./vl -m p02_features <subcommand>`

| Subcommand | Flags |
|---|---|
| `demo` | `--machine 00,02,04,06`, `--protocol known,heldout`, `--input WAV`, `--no-play`, `--no-pause` |
| `filterbank` | `--sr --n-fft --n-mels --fmin --fmax --scale htk,slaney --norm slaney,none` |
| `logmel` | `--input --mode db,whisper --n-fft --hop --n-mels --top-db --inject` |
| `whisper` | `--clips N --pad-30s --inject` |
| `mfcc` | `--input --n-mfcc --n-mels --delta-width --cmvn none,mean,meanvar --preemphasis --lifter --inject` |
| `pca` | `--utterances 1000 --components 13 --seed` |
| `digits`, `speakers` | `--metric cosine,euclidean --cmvn none,mean,meanvar --split official,speaker-out,random --scale none,zscore --inject` |
| `store` | `build,verify`, `--set fsdd,machine`, `--sr 8000,16000`, `--type fan,pump` |
| `fetch-machine` | `--good 300 --faulty 100 --dry-run` (prints the exact bytes first) |
| `machine` | `--protocol both,known,heldout --far 0.10 --metric --cmvn --scale --good-clips N --inject` |
| `score` | `WAV --machine 00 --far 0.10` |
| `record` | `--seconds --out` (own voice saying digits) |
| `all` | `--only NAME` (reruns each deck command and saves its stdout) |

`speakers` does not offer `--split speaker-out`, because a speaker who is absent from training cannot be named.

**Faults (`--inject`)**

| Fault | Where | What it shows |
|---|---|---|
| `wrong-scale` | logmel, whisper, mfcc | HTK filters where Slaney is expected |
| `ln` | logmel, whisper | natural log where log10 is expected |
| `keep-last-frame` | whisper | 3001 frames instead of 3000 |
| `wrong-rate` | logmel, digits | 8 kHz audio read as 16 kHz |
| `gain` | digits, machine | the microphone is 12 dB louder on test clips |
| `dirty-good` | machine | faulty clips are mixed into the good set |

Speaker leakage is shown with `--split official` against `--split speaker-out`, so it needs no fault.

## d. Data and downloads

**Already in `./data` (checked)**

| Set | Used for | Licence |
|---|---|---|
| FSDD: 3,000 clips, 6 speakers x 500, 1,312 s in total, 300 official test clips | digits, speakers, PCA, store | CC BY-SA 4.0 |
| LibriSpeech dev-clean | 3 clips for Whisper parity | CC BY 4.0 |

**Candidates for machine sound (checked on Zenodo)**

| Set | Licence | Size | Verdict |
|---|---|---|---|
| **MIMII, 6 dB fan** (record 3384388) | CC BY-SA 4.0 | 10.16 GB zip | **Use a slice** |
| MIMII DG fan (6529888) | record says CC BY 4.0, its description says CC BY-NC-SA 4.0 | 0.93 GB | Rejected: licence conflict |
| MIMII DUE fan (4740355) | CC BY-NC-SA 4.0 | 1.07 GB | Rejected: non-commercial |
| DCASE 2020 Task 2 fan (3678171) | CC BY-NC-SA 4.0 | 1.35 GB | Rejected: non-commercial |
| ToyADMOS (3351307) | other, non-commercial | multi-part archives, mostly 8.5 GB a part | Rejected: licence and size |

**The slice.** Zenodo answers byte-range requests (checked), so `fetch-machine` reads the zip's index and downloads only the clips it needs.

- 300 good and 100 faulty clips from each of the 4 machines: 1,600 clips. Good clips come from evenly spaced contiguous blocks. The archive has 1,011 to 1,033 good and 348 to 407 faulty clips per machine (checked).
- Transfer: about 2.9 GB (estimate from the average compressed clip size).
- The clips are 10 s, 16 kHz, 8 channels. Only channel 1 is kept: about 0.5 GB on disk (estimate).
- Clips are streamed and converted one at a time, so the 8-channel audio is never stored.
- Why fans: a burner has a blower and broadband roar, so a fan is the nearest of MIMII's four machine types. It is still not a burner.

Stored in `data/mimii_fan_6dB/id_XX/{good,faulty}/NNNNNNNN.wav`, with `manifest.csv` (`clip, machine_id, label, block, split, source_name, crc32`) and `SOURCE.txt` (URL, licence, citation). P4 can use the WAVs or the feature store.

**What gets committed.** No dataset, no feature store. At most three short MIMII clips and one FSDD clip for the demo and deck, listed in `NOTICE.md` with source, licence and changes made.

### Feature store format (P3 to P6 read this)

Two files: `data/p02_features/fsdd_v1.npz` and `data/p02_features/mimii_fan_v1.npz`. Plain arrays only, so they load with `allow_pickle=False`.

Clips have different lengths. Frames of all clips are stacked into one long array, and `offsets` says where each clip starts. Clip `i` is `mfcc[offsets[i]:offsets[i + 1]]`. **Every feature array is frames x features.**

| Key | Shape | Type | Meaning |
|---|---|---|---|
| `mfcc` | total_frames x 13 | float32 | MFCC, no CMVN |
| `logmel` | total_frames x n_mels | float32 | log-mel in dB, `top_db` 80 per clip |
| `offsets` | n_clips + 1 | int64 | first frame of each clip |
| `embedding` | n_clips x 78 | float32 | mean then std of [MFCC, delta, delta-delta], **not** L2-normalized |
| `clip_id` | n_clips | unicode | file name without extension |
| `split` | n_clips | unicode | FSDD: `train`, `test`. Machine: `centroid`, `threshold`, `test` |
| `digit`, `speaker`, `take` | n_clips | int64, unicode, int64 | FSDD only |
| `machine_id`, `label`, `block` | n_clips | unicode, int64, int64 | machine only; label 0 good, 1 faulty |
| `level_dbfs` | n_clips | float32 | machine only; RMS level, for the loudness-only check |
| `config_json` | scalar | unicode | every feature setting, plus the format version |

| Setting | FSDD | Machine |
|---|---|---|
| Sample rate | 8,000 Hz | 16,000 Hz |
| Window, hop | 200, 80 samples (25 ms, 10 ms) | 400, 160 samples (25 ms, 10 ms) |
| Mel bands, top frequency | 40, 4,000 Hz | 80, 8,000 Hz |

FSDD uses 40 bands because at 8 kHz a 200-sample window gives only 101 frequency bins, so narrow triangles have little to average: 21 of 80 bands would rest on a single bin, against 0 of 40 (measured; the first version of this plan guessed that some bands would be empty, and none are). `store build --sr 16000` writes a separate `fsdd_16k_v1.npz`.

`from p02_features.store import load_store, clip_features` is the supported way in. FSDD's official split keeps all six speakers on both sides, so P4 and P6 must use the `speaker` array for leave-one-speaker-out.

## e. Packages to install

None. Everything needed is in the shared environment (checked): numpy 2.5.4, scipy 1.18.1, matplotlib 3.11.2, librosa 1.0.0, openai-whisper 20250625, scikit-learn 1.9.1, soundfile 0.14.0, torch 2.15.0+cpu, pytest 9.2.0. The MIMII fetch uses the Python standard library.

## f. Tests

| Acceptance criterion | Test | Could be xfail? |
|---|---|---|
| Filterbank vs librosa, max difference < 1e-6, HTK and Slaney | `test_mel.py` | No |
| Log-mel dB vs librosa, < 1e-3 dB | `test_logmel.py` | Unlikely |
| Whisper mode: same shape, 80 x 3000 for 30 s, < 1e-4 on 3 clips | `test_whisper.py` | Possibly. Whisper computes in float32 and this build in float64, and the quietest cells sit 80 dB down |
| DCT: D·Dᵀ − I below 1e-10; DCT vs `scipy.fft.dct` | `test_mfcc.py` | No |
| MFCC vs librosa, < 1e-3 | `test_mfcc.py` | Unlikely |
| Deltas vs `librosa.feature.delta(width=5)`, interior frames only (edges use a different rule) | `test_mfcc.py` | No |
| PCA vs scikit-learn, up to sign; top-13 variance and PC-vs-DCT table reported | `test_pca.py` | No threshold set |
| Digit ID well above 10%, speaker ID well above 16.7% | `test_embed.py` (test floor: 3x chance for digits, 2x for speakers) | Unlikely |
| All 3,000 FSDD files in about 60 s, no per-frame loops | `test_store.py`, marked `slow` | Possibly, when four workers share the cores |

Added tests:

- `test_store.py`: round trip, offsets, 300 test clips, no pickles.
- `test_anomaly.py`: AUC vs scikit-learn; faulty clips never reach the centroid or threshold; splits do not overlap; the held-out machine never reaches training.
- `test_mimii.py`: the range reader against a small local zip, with no network.
- `test_cli.py`: every subcommand parses, and every fault changes the output.

Tests that need `./data` skip with a clear message when it is missing. No detection rate or AUC has a pass mark. The number is reported as it comes out.

## g. The demo, minute by minute

`./vl -m p02_features demo`, about 4 minutes with audio. Enter moves to the next step.

| Time | Step | See | Hear |
|---|---|---|---|
| 0:00 | 1. A good fan | machine, clip name, level | 5 s good clip |
| 0:30 | 2. A faulty fan | the same facts beside the good ones | 5 s faulty clip |
| 1:00 | 3. Sound to log-mel | shapes at each stage; side-by-side log-mel plot | |
| 1:30 | 4. Log-mel to 78 numbers | the MFCC and embedding values that differ most | |
| 2:00 | 5. The map | PCA plot, fitted on good clips, both units marked | |
| 2:30 | 6. The verdict | distance, threshold, GOOD or FAULTY for each | |
| 3:00 | 7. Where it fails | a faulty clip that passes | 5 s missed clip |
| 3:30 | 8. The score | detection rate, false-alarm rate and AUC for both protocols | |

The good and faulty clips are the ones with the median distance in their class, so the demo does not cherry-pick. If the median faulty clip gets the wrong verdict, the demo shows that. The demo uses protocol B by default and says so on screen. Step 8 always shows both.

## h. Deck outline

29 slides at `study-track/tours/p02.html`, on `deck.css` and `deck.js`. (W) marks a live canvas widget.

| Chapter | Slides | Real numbers shown |
|---|---|---|
| Start | 1 title and customer; 2 watch it run; 3 where P2 sits | tests passed, demo time, lines of code |
| Mel | 4 why mel; 5 mel scale (W); 6 filterbank builder (W); 7 one matrix multiply | max difference vs librosa, both scales |
| Log-mel | 8 why the log (W: clamp and top_db); 9 Whisper's version; 10 parity heatmap | max difference on 3 clips, shapes |
| MFCC | 11 DCT basis (W: rebuild a frame from k coefficients); 12 deltas and CMVN; 13 average MFCC per digit | orthonormality error, difference vs librosa |
| PCA | 14 change of basis (W: rotate a 2-D cloud); 15 components vs DCT; 16 variance and reconstruction | top-13 variance, cosine table, MSE for each |
| Embeddings | 17 78 numbers; 18 cosine vs Euclidean (W); 19 digits and speakers; 20 speaker leakage | accuracies, confusion matrices, official vs speaker-out |
| Burnprint | 21 good-unit centroid (W: threshold slider over real test distances); 22 listen and judge; 23 the result, both protocols | detection rate, false-alarm rate, AUC, intervals |
| Own it | 24 break it; 25 map of the code; 26 numbers to know; 27 defend it; 28 quiz; 29 your day | outputs of the fault runs |

If it runs long, slides 7, 13 and 20 merge into their neighbours. The result slide states the limits: public fan recordings with factory noise mixed in, not burners; and no evidence for the 6% rework figure.

## i. Compute

All times are estimates until measured, on cores 0 to 7. Nothing in this project needs a GPU, and nothing is trained by gradient descent.

| Command | Estimate |
|---|---|
| `fetch-machine` | depends on the connection: 2.9 GB is about 4 min at 100 Mbit/s. Resumable |
| `store build --set machine` (1,600 clips, 4.4 h of audio) | 1 to 3 min |
| `store build --set fsdd` (3,000 clips, 22 min of audio) | under 1 min |
| `pca`, `digits`, `speakers`, `machine` from the store | under 20 s each |
| Full test run | about 1 min |
| Demo without audio | under 15 s |

If the machine store goes over 3 minutes, it is built one machine per command. The fetch is network-bound and may pass 3 minutes, so it runs once, as four resumable parts.

## j. Risks and open questions

**Risks**

1. **Held-out machines may score near chance.** Reported as is, beside protocol B.
2. **A machine is a product model here, not a second unit of the same model.** Nothing in this set tests "a new unit of a known model", which is what an end-of-line technician does. Neither protocol answers it fully, and the deck says so.
3. **Factory noise.** MIMII mixes in background noise, so the detector may partly hear the room. The 6 dB version has the least noise of the three.
4. **CMVN and pooling cancel out.** Mean-and-variance CMVN per clip forces the 13 static means to 0 and the 13 static stds to 1, so 26 of the 78 numbers stop carrying information. The comparison therefore also has a mean-only version, and the deck explains this.
5. **The first MFCC tracks loudness** and is large, so it can dominate cosine distance. The z-score and loudness-only checks measure this.
6. **Whisper parity at 1e-4** may be tight (section f).

**Questions for the orchestrator**

1. Is a 2.9 GB transfer for 0.5 GB kept acceptable? A half slice (150 good, 50 faulty per machine) is about 1.5 GB, with wider intervals.
2. P4 needs healthy vs failing on held-out machines. Is fans only enough, or should this build also fetch pumps? The same slice of pumps would add about 2.9 GB, which goes over the 5 GB cap, so pumps would need the half slice.
3. Is it fine to commit up to three MIMII clips (CC BY-SA 4.0, credited in `NOTICE.md`) so the deck and demo have audio?
4. The spec asks for the owner's own voice as an out-of-distribution digit check. No recording exists here. The plan ships `record` and leaves that result marked "not measured" until the owner records one. Is that all right?

## k. Build order

| Milestone | Done when |
|---|---|
| M1 Mel scale and filterbank | matches librosa in both modes |
| M2 Log-mel | matches librosa and Whisper |
| M3 MFCC, deltas, CMVN | matches librosa and SciPy |
| M4 FSDD store | 3,000 clips cached, verified and timed. P3 to P6 are unblocked |
| M5 PCA | component vs DCT table and reconstruction errors saved |
| M6 Digit and speaker baselines | accuracies and confusion matrices saved for P4 |
| M7 MIMII slice and machine store | manifest and checksums verified. P4 is unblocked |
| M8 Good-unit detector | both protocols, ablations and intervals saved |
| M9 CLI faults and demo | every fault shows its symptom; the demo runs end to end |
| M10 `REPORT.md`, README, `NOTICE.md`, deck | every number traced to a file in `outputs/` |
| M11 Full test run, push, PR | tests pass, finish report sent |
