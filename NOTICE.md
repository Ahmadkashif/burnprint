# Third-party material

The code and docs in this repo are MIT-licensed (see `LICENSE`). The files below come from other people's datasets and **are not covered by the MIT licence**. They keep their original licence, and so does anything you make from them.

## Audio clips in `p02_features/samples/`

| File | Source | Licence | What was changed |
|---|---|---|---|
| `fan_good.wav`, `fan_faulty_missed.wav`, `fan_faulty_caught.wav` | MIMII Dataset, public 1.0, 6 dB fan archive. Harsh Purohit, Ryo Tanabe, Kenji Ichige, Takashi Endo, Yuki Nikaido, Kaori Suefusa, Yohei Kawaguchi (Hitachi, Ltd.). https://zenodo.org/records/3384388 | CC BY-SA 4.0 | Trimmed to the first 5 s; channel 1 of 8 only; raised by 20 dB |
| `digit_seven.wav` | Free Spoken Digit Dataset, Zohar Jackson and contributors. https://github.com/Jakobovski/free-spoken-digit-dataset | CC BY-SA 4.0 | None |

`p02_features/samples/SOURCES.txt` names the original file behind each clip. The study-track deck carries copies of the same clips in `study-track/assets/p02/audio/`, under the same licence.

## Plots and numbers made from datasets

| Files | Made from | Licence of the source |
|---|---|---|
| `outputs/machine_*`, `outputs/*fan*`, the `machine` part of `outputs/deck_data.js` | MIMII (above) | CC BY-SA 4.0 |
| `outputs/confusion_*`, `outputs/pca_*`, `outputs/mfcc_per_digit.png`, `outputs/embedding_scatter.png`, `outputs/fsdd_baselines.json`, the `cloud` part of `outputs/deck_data.js` | Free Spoken Digit Dataset (above) | CC BY-SA 4.0 |
| `outputs/logmel_db.png`, `outputs/whisper_parity_*.png`, the `speech` part of `outputs/deck_data.js` | LibriSpeech dev-clean. Vassil Panayotov, Guoguo Chen, Daniel Povey, Sanjeev Khudanpur. https://www.openslr.org/12 | CC BY 4.0 |

Creative Commons licences: https://creativecommons.org/licenses/by-sa/4.0/ and https://creativecommons.org/licenses/by/4.0/

The full datasets are downloaded at build time into `./data` and are never committed.

## Telemetry in onnxruntime

The shared environment has onnxruntime 1.31.1, which includes a client for Microsoft's telemetry collector and keeps a device ID and an event queue in `~/.cache/Microsoft/DeveloperTools/.onnxruntime/`. `./vl` sets `ORT_DISABLE_TELEMETRY=1`, so any run here that loads onnxruntime, directly or through another library, leaves it off. In a test with a fresh cache folder, that setting stopped it writing either file. Runs made before 24 December 2026 did not have it set.
