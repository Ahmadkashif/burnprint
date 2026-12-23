# Burnprint: results

What was built, what was measured, and what the numbers do not show. Every figure comes from a run saved in `p02_features/outputs/`. The build ran on 8 CPU cores of a machine shared with three other builds.

**In short**

- The from-scratch features match librosa and Whisper.
- On a fan it has never heard, the 78-number detector is close to guessing: 34.2% of faults found with 28.3% false alarms, AUC 0.649.
- On a fan it knows, it finds 62.5% of faults with 10.7% false alarms, AUC 0.864.
- A loudness-only check beats it in both tests. The features did not earn their place on this data.
- No burner was recorded. These are public recordings of industrial fans.

## 1. Do the front ends match the libraries?

| Check | Largest difference | Limit in the spec | Log |
|---|---|---|---|
| Mel filterbank vs `librosa.filters.mel`, Slaney and HTK | 0 (bit for bit) | 1e-6 | `log_filterbank.txt` |
| Log-mel in dB vs librosa | 4.05e-07 dB | 1e-3 dB | `log_logmel.txt` |
| Whisper mode vs `openai-whisper`, 3 clips, as recorded and padded to 30 s | 1.8e-05, same shape (80 x 3000 for 30 s) | 1e-4 | `log_whisper.txt` |
| DCT matrix, D Dᵀ minus I | 7.1e-15 | 1e-10 | `log_mfcc.txt` |
| MFCC vs `librosa.feature.mfcc` | 3.8e-07 | 1e-3 | `log_mfcc.txt` |

Whisper parity holds in float32 (Whisper's own precision) and in float64. PCA agrees with scikit-learn up to sign (`tests/test_pca.py`).

![Our triangles, librosa's as dots, and the difference](p02_features/outputs/filterbank_16k_80.png)
![Our log-mel, Whisper's, and the difference](p02_features/outputs/whisper_parity_float32.png)

## 2. Learned directions next to the DCT

PCA on 44,150 log-mel frames from 1,000 FSDD training clips (40 bands, 8 kHz, seed 0). Log: `log_pca.txt`.

- 13 of 40 directions hold **97.49%** of the variance. The first alone holds 75.61%.
- The first two directions match DCT rows 0 and 1 with |cosine| 0.99 and 0.98. Directions 3 and 4 match rows 2 and 3 at 0.87 and 0.89. After that single directions mix.
- As a group, the 13 learned directions and the first 13 DCT rows overlap 0.927 (1 means the same space).

| 13 numbers per frame, then back: mean squared error (dB²) | PCA | DCT | Mean only |
|---|---|---|---|
| Training frames | 6.62 | 7.86 | 263.29 |
| Official test frames | 6.44 | 7.77 | 264.89 |

**Why the DCT was used.** It is close to the best basis for speech, it needs no training data, and it gives numbers that move almost independently, which older Gaussian models needed. **Why deep nets take log-mel directly.** They can learn their own mixing, and convolutions need neighbouring bands to stay neighbours. The DCT breaks that order, and dropping rows loses detail.

![First eight directions beside the first eight DCT rows](p02_features/outputs/pca_vs_dct.png)
![Variance explained and reconstruction error](p02_features/outputs/pca_variance.png)
![Average MFCC picture per digit](p02_features/outputs/mfcc_per_digit.png)

## 3. Digits and speakers by nearest average

300 official test clips. Logs: `log_digits.txt`, `log_speakers.txt`. All values are saved for P4 and P6 in `fsdd_baselines.json`.

| Metric | CMVN | Scaling | Digit % (chance 10) | Speaker % (chance 16.7) |
|---|---|---|---|---|
| cosine | none | none | 47.0 | 86.0 |
| euclidean | none | none | 32.0 | 89.3 |
| cosine | none | z-score | **84.0** | **91.0** |
| euclidean | none | z-score | 84.0 | 89.0 |
| cosine | mean | none | 29.7 | 52.3 |
| cosine | mean | z-score | 66.0 | 76.3 |
| cosine | mean and variance | none | 48.3 | 55.3 |
| cosine | mean and variance | z-score | 57.3 | 63.0 |

- **Scaling matters more than the metric.** MFCC 0 is far larger than the deltas, so without scaling it decides the distance.
- **CMVN hurts here.** Training and test share each speaker's microphone, so there is no channel change to remove, and the averages it deletes carry the vowel and the voice. Mean CMVN without scaling scores 29.7%, just under the three-times-chance floor this project set for its headline recipe.
- **Full CMVN before pooling empties 26 of the 78 numbers.** The 13 averages become 0 and the 13 spreads become 1.
- Twelve recipes were compared on the same test set, so the best one is slightly flattered.

**Speaker leakage.** With the test speaker left out of training, cosine with z-scoring falls from 84.0% to **60.6%** (45.2 to 79.6% by speaker), and the raw recipe from 47.0% to 38.6%. Log: `log_digits_speaker_out.txt`.

![Digit confusion matrices, official split](p02_features/outputs/confusion_digit_official.png)
![Speaker confusion matrices](p02_features/outputs/confusion_speaker_official.png)
![Two-dimensional map by digit and by speaker](p02_features/outputs/embedding_scatter.png)

**The owner's own voice: not measured.** No recording existed at build time. `record` makes one, and `digits --input FILE` classifies it.

## 4. Good-unit detector on fans

**Data.** MIMII, 6 dB fan set: 4 fans, 300 good and 100 faulty 10 s clips each, channel 1 only. Factory noise is mixed in. The fetch sent 2.93 GB, kept 0.51 GB, and checked all 1,600 clips by CRC-32 (`log_fetch_machine.txt`, `log_fetch_verify.txt`).

**Method, fixed in `PLAN.md` before any result.** 78 numbers per clip, cosine distance to the average of good clips, no scaling, no CMVN. Good clips are split by contiguous blocks: 150 for the average, 75 for the threshold, 75 for the test. All 100 faulty clips are in the test. The threshold aims at 10% false alarms.

| | Faults found % | False alarms % | AUC |
|---|---|---|---|
| **A. Held-out fan**, mean of 4 | **34.2** (31.5 to 37.0) | **28.3** (26.3 to 30.7) | **0.649** (0.609 to 0.690) |
| fan 00 | 100.0 | 100.0 | 0.661 |
| fan 02 | 14.0 | 10.7 | 0.577 |
| fan 04 | 16.0 | 1.3 | 0.764 |
| fan 06 | 7.0 | 1.3 | 0.592 |
| **B. Known fan**, mean of 4 | **62.5** (58.2 to 67.0) | **10.7** (7.3 to 14.3) | **0.864** (0.837 to 0.892) |
| fan 00 | 48.0 | 9.3 | 0.770 |
| fan 02 | 73.0 | 9.3 | 0.917 |
| fan 04 | 46.0 | 14.7 | 0.818 |
| fan 06 | 83.0 | 9.3 | 0.952 |

Log: `log_machine.txt`. In test A a different fan is often further from the average than a fault is, so a threshold learned on other fans does not carry over.

![Distances and thresholds](p02_features/outputs/machine_scores_headline.png)
![ROC curves](p02_features/outputs/machine_roc_headline.png)

## 5. One change at a time

| Features | A found % | A false % | A AUC | B found % | B false % | B AUC |
|---|---|---|---|---|---|---|
| 78 numbers, cosine (headline) | 34.2 | 28.3 | 0.649 | 62.5 | 10.7 | 0.864 |
| loudness only | 79.5 | 24.3 | 0.781 | 85.2 | 10.3 | 0.934 |
| 78 numbers without the level number * | 28.0 | 27.7 | 0.565 | 54.5 | 9.3 | 0.833 |
| mean CMVN | 19.8 | 11.7 | 0.589 | 25.0 | 8.3 | 0.674 |
| mean and variance CMVN | 15.3 | 12.3 | 0.538 | 21.7 | 11.7 | 0.615 |
| Euclidean | 44.8 | 48.0 | 0.730 | 71.5 | 10.3 | 0.878 |
| z-score, cosine | 0.0 | 0.0 | 0.696 | 7.8 | 10.3 | 0.497 |
| z-score, Euclidean | 30.8 | 53.7 | 0.403 | 66.0 | 15.7 | 0.856 |

\* Added after the loudness result was seen. The other rows were planned. Logs: `log_ablation.txt`, `log_machine_loudness.txt`.

**Why to doubt the loudness result too.** Good clips stay within 1 dB from block to block. Faulty clips jump by up to 9 dB, in groups (`log_levels.txt`). Each jump could be a different fault, or a fan or microphone that was set up again. The files do not say.

**Broken on purpose (known fans).**

- Microphone 12 dB louder at test time: false alarms go from 10.7% to 99.0%.
- 45 faulty clips per fan hidden in the good sets: faults found fall from 62.5% to 26.8%. That run tests on the 55 faulty clips left per fan.
- 5 good clips for the average instead of 150: faults found fall to 57.0%. The threshold still uses 75 clips.

## 6. Feature store

3,000 digit clips took 6.5, 7.6 and 1.9 s in three runs, median **6.5 s**, against a 60 s target (`log_store_timing.txt`). Load average was 12 to 13 at the start of each run, so the machine was not quiet. Building and saving the 1,600-clip fan store took 19.9 s.

## 7. What this does not show

- Nothing about burners. Nobody recorded one.
- Nothing about a new unit of a known model, which is the technician's real job. Each MIMII fan is a different product model.
- The intervals are too narrow. They treat clips as independent, and neighbouring clips can be near copies. There are only four fans.
- No comparison with a technician, and no effect on rework. The 6% rework figure in the brief is an estimate from research notes.
- The next step is a burner recording plan: fixed microphone and gain, good units over several days, and faulty units recorded on the same days as good ones.
