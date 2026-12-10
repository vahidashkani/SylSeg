# SylSeg

[![PyPI](https://img.shields.io/pypi/v/sylseg)](https://pypi.org/project/SylSeg/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://pypi.org/project/SylSeg/)
[![Downloads](https://img.shields.io/pypi/dm/sylseg)](https://pypi.org/project/SylSeg/)
[![Documentation Status](https://readthedocs.org/projects/sylseg/badge/?version=latest)](https://sylseg.readthedocs.io/en/latest/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Syllable Segmentation with Foundation Models**

SylSeg detects syllable onset and offset times using foundation models and signal processing. It supports offline segmentation and online microphone or WAV replay inference.


## Installation

Python 3.10 or newer is required.

Install SylSeg from PyPI:

```bash
pip install sylseg
```

To upgrade SylSeg:

```bash
pip install --upgrade sylseg
```

To install the development version from GitHub:

```bash
python -m pip install "git+https://github.com/vahidashkani/SylSeg.git@dev"
```

## Configuration (v0.2.0)

```bash
sylseg-config --offline
sylseg-config --online
```

Edit the generated `offline.yaml` and `online.yaml` files. Use `--output PATH` for a custom destination and `--force` to overwrite an existing file.

## Offline inference

```python
from sylseg import process_subject, OfflineConfig

config = OfflineConfig.from_yaml("offline.yaml")
onsets, offsets = process_subject(WAV_FOLDER="recording.wav", config=config)
```

Single-file mode returns two arrays in seconds and does not save files. For batch inference:

```python
results = process_subject(
    WAV_FOLDER="/path/to/wavs",
    INPUT_TSV_PATH="/path/to/sub-01.tsv",
    OUTPUT_FOLDER="/path/to/results",
    MODEL_VERSION="20260701",
)
```

The TSV requires `subject`, `run`, `trial`, `syllable`, `wav_file` columns for one subject. Use filenames such as `sub-01_run-01_trial-01.wav` and list-format labels such as `["pa", "ta"]`. Batch mode saves a subject TSV and returns a DataFrame.

<img width="575" height="306" alt="Input TSV example" src="https://github.com/user-attachments/assets/390064fa-b621-4bc0-be44-b0d599080555" />

## Online inference

```bash
python -m sylseg.online_inference --config online.yaml --wav recording.wav --model-version 20260701 --expected-syllables 11
```

Use 16 kHz mono PCM16 audio and set the expected count for your trial. Replay does not send UDP. For live microphone use, configure the experiment controller, UDP and calibration settings in `online.yaml` before running without `--wav`. Outgoing UDP is disabled by default; live mode still creates a controller listener.

```bash
python -m sylseg.online_inference --help
python -m sylseg.online_inference --self-test
```

## Checkpoints

```python
import sylseg
print(sylseg.list_checkpoint_versions())
path = sylseg.download_checkpoint(version="20260701")
```

Weights are downloaded from [Hugging Face](https://huggingface.co/vahidashkanichenarlog/segmentation) and cached locally. Both inference modes support dated versions, `latest`, and explicit local checkpoints. For cache-only retrieval use `LOCAL_FILES_ONLY=True` in offline inference or `--local-files-only` online, with an exact version. Online checkpoint cache-only mode does not guarantee that separate Whisper resources are cached. Offline `local_files_only` is also passed to the Whisper loaders.

## Documentation

https://sylseg.readthedocs.io/en/latest/

## License

SylSeg is licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.
