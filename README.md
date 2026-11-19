<h1 align="center">LongCap</h1>

<p align="center"><b>Hour-Scale Timestamped Audio Captioning via Chunk-wise Processing</b></p>

<p align="center">
Jinchuan Tian, Sen Chen, Wenbin Huang, Chao Weng, Zhengwei Huang, Jiatong Shi, Yichen Lu, Haoran Wang, Shinji Watanabe, and Cong Zhou
</p>

<p align="center">
<a href="https://arxiv.org/abs/2611.11125">Paper (arXiv)</a> · <a href="https://jctian98.github.io/longcap/">Demo</a> · <a href="docs/quickstart.md">Quickstart</a> · <a href="https://huggingface.co/JinchuanTian/LongCap-35B-A3B-FP8">Model (FP8)</a> · <a href="https://huggingface.co/JinchuanTian/LongCap-35B-A3B">Model (BF16)</a> · <a href="https://huggingface.co/datasets/JinchuanTian/LongCapBench-TAC-Long">Benchmark</a>
</p>

<p align="center">
<a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
<img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-blue">
</p>

**LongCap** describes what happens in a recording, from a short clip to hours of audio, as a timeline of events. This repository contains its inference code: a vLLM server and a client that you install with pip, plus a Docker image as an alternative.

## What LongCap does

<p align="center"><img src="docs/assets/tac_format.png" width="100%" alt="LongCap output: a timeline of speech, music, and sound events"></p>

- **Timestamped audio captioning.** LongCap locates the speech, music, and sound events in a recording, gives its start and end times, and describes it with structured attributes, such as the transcript and speaker traits for speech, the instruments and mood for music, or the source and setting for a sound, plus a short caption. Overlapping events are described separately.
- **Speech recognition with speaker diarization.** LongCap transcribes speech and labels who speaks when.
- **Long recordings.** LongCap works on short clips and on recordings an hour or longer, such as full films, shows, and meetings.

Attribute names and values are written in Chinese, while transcripts keep the spoken language; [`attribute_keys.json`](https://huggingface.co/JinchuanTian/LongCap-35B-A3B-FP8/blob/main/attribute_keys.json) gives the English name of every key.

## How to use it

LongCap runs as a GPU server and a client. Install both in a Python environment, or use the Docker image for the server; the [Quickstart](docs/quickstart.md) covers both. With the server running, use either task:

```bash
# Timestamped audio captioning
longcap caption --audio recording.wav \
  --model ./models/LongCap-35B-A3B-FP8 --output ./outputs/caption

# Speech recognition with speaker diarization
longcap diarize --audio recording.wav \
  --model ./models/LongCap-35B-A3B-FP8 --output ./outputs/diarization
```

Captioning writes timestamped events with their attributes to `outputs/caption/predictions/predictions.jsonl`; diarization writes timestamped segments with speaker labels and text to `outputs/diarization/predictions/diarization.jsonl`. The [inference guide](docs/inference.md) covers batches, resume, and output files, and the [Docker guide](docs/DOCKER.md) covers running LongCap in a container.

| Release | Description |
| --- | --- |
| [LongCap-35B-A3B-FP8](https://huggingface.co/JinchuanTian/LongCap-35B-A3B-FP8) | Model weights in FP8; recommended, runs on a single GPU |
| [LongCap-35B-A3B](https://huggingface.co/JinchuanTian/LongCap-35B-A3B) | Model weights in BF16; needs two GPUs |
| [LongCapBench-TAC-Long](https://huggingface.co/datasets/JinchuanTian/LongCapBench-TAC-Long) | Human-annotated long-form benchmark |

## Disclaimer

LongCap is a research release, intended for research use. It is not a product or a hosted service and has not been validated for production use. Like other AI models, it can make mistakes: it may miss or invent events, give wrong timestamps, mistranscribe speech, or mislabel speakers. Attributes such as a speaker's gender, age, or emotion are inferred from audio and may be wrong or biased. Review outputs before relying on them, and do not use them to identify people or to make decisions about them. You are responsible for how you use the model and its outputs, including having the right to process the audio you provide. The software and weights are provided "as is", without warranty of any kind, under the Apache License 2.0.

## Citation

```bibtex
@misc{tian2026longcap,
  title = {LongCap: Hour-Scale Timestamped Audio Captioning via Chunk-wise Processing},
  author = {Tian, Jinchuan and Chen, Sen and Huang, Wenbin and Weng, Chao and Huang, Zhengwei and Shi, Jiatong and Lu, Yichen and Wang, Haoran and Watanabe, Shinji and Zhou, Cong},
  year = {2026},
  eprint = {2611.11125},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL},
  doi = {10.48550/arXiv.2611.11125},
  url = {https://arxiv.org/abs/2611.11125}
}
```

## Contact

Jinchuan Tian and Shinji Watanabe, Carnegie Mellon University: [jinchuat@andrew.cmu.edu](mailto:jinchuat@andrew.cmu.edu), [swatanab@andrew.cmu.edu](mailto:swatanab@andrew.cmu.edu). For bugs and usage questions, please open a [GitHub issue](https://github.com/jctian98/longcap-code/issues).

## Acknowledgments and license

We thank Xinying Hu, Shuangshuang He, and Zhuoqun Liu for their expert annotation work, and Anuttacon for its support of this work. The inference code is built on [ESPnet](https://github.com/espnet/espnet) and [vLLM](https://github.com/vllm-project/vllm). The code, model weights, and benchmark are released under the [Apache License 2.0](LICENSE); see [third-party notices](docs/THIRD_PARTY_NOTICES.md).
