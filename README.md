# End-of-turn detection for conversational voice agents

**An experimental study of self-supervised speech representations, prosody, model compression and incremental turn-taking decisions.**

A voice agent should respond when a user has finished speaking, not whenever they pause. In this project, we investigate whether pretrained speech representations can distinguish a completed conversational turn from an incomplete one, and how far a clip-level classifier can take us towards a practical turn-taking system.

From a simple classifier, progressively introduce temporal modelling and fine-tuning, investigate explicit prosodic signals, benchmark existing approaches, compress the model and finally test incremental decision policies. 

This README follows that experimental journey, with commands to rerun each stage.

## Key findings

- Frozen layer-9 HuBERT representations with a GRU achieved **0.890 macro-F1 and 0.954 AUROC** on 400 development clips, improving on mean-pooling plus logistic regression (0.840 F1).
- Explicit prosody improved default-threshold F1 to 0.900, but HuBERT alone had better low-FPR discrimination; partial fine-tuning did not improve best development F1.
- On 400 held-out clips, FP32 achieved **0.890 macro-F1**; dynamic INT8 achieved **0.870 macro-F1**, reducing storage by 65.77% in the notebook benchmark.
- VAD-gated incremental replay showed promising trigger rates in a small pilot; real-time performance and actual interruption rates remain unvalidated.

![Reported clip-level development metrics](results/development.png)

<!-- All reported results come from the original notebook's saved outputs. This repository is a refactoring, not a new replication. See [experimental provenance and limitations](docs/EXPERIMENTS.md). -->

## Getting started

### Problem formulation

Given the audio available up to a decision point, estimate the probability that the current turn is complete:

- **HOLD (0):** The turn is incomplete; the agent should continue listening.
- **YIELD (1):** The turn is complete; the agent may respond.

The initial task is **binary clip classification**. Later experiments replay audio incrementally to investigate how the probabilities behave over time. Clip labels alone do not establish the true time at which a turn becomes complete.

The project uses the following evaluation metrics:

| Metric | What it measures |
|---|---|
| Accuracy | Fraction of correctly classified clips |
| Macro-F1 | Mean F1 across the two classes, giving them equal weight |
| AUROC | How well completion scores discriminate the two classes across thresholds |
| False-positive rate (FPR) | Fraction of incomplete clips classified as complete |
| Endpoint recall (TPR) | Fraction of completed clips classified as complete |
| Median / p95 inference latency | Typical and high-end computation time per model call |

<!-- FPR is a **proxy** for unwanted interruptions, not a measured real-world interruption rate. Thresholds can trade recall against this risk. -->

### Setup

Clone this repository and enter its root directory:

```bash
git clone https://github.com/YOUR_USERNAME/turn-taking-detection.git
cd turn-taking-detection

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[speech]"

turntaking --help
python -m unittest discover -s tests -v
```

<!-- Replace `YOUR_USERNAME` with the repository owner's GitHub username. Python 3.10–3.12 is targeted. On Windows, activate with `.venv\Scripts\activate`. Run subsequent commands from the root directory.

A CUDA GPU is recommended for HuBERT extraction and fine-tuning; replace `--device cuda` with `--device cpu` if necessary. CPU INT8 experiments require a supported PyTorch quantised backend. The package ranges in [pyproject.toml](pyproject.toml) are compatibility targets rather than a fully tested lockfile. Hugging Face model and dataset downloads require network access and any relevant access permissions. -->

**Want to inspect the results without training?** Open [notebooks/results_exploration.ipynb](notebooks/results_exploration.ipynb) or browse the aggregate [results](results/) directory. The core package can also be installed with `python -m pip install -e .` if speech dependencies are not required.



<!-- ## Installation

Python 3.10–3.12. Run from the repository root. A CUDA-enabled GPU is recommended for extraction and fine-tuning. Dynamic INT8 inference uses CPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[speech]"
turntaking --help
```

The core metrics and policy can be installed separately with `pip install -e .`. Speech extras require model downloads. Exact original package versions were not available; the ranges in pyproject are compatibility targets, not a tested lockfile. -->

## Data

This experiment used a balanced English subset of the [Smart Turn v3.2 training dataset](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-train) and [test dataset](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-test): 1,600 train, 400 dev, 400 test. 

I used an English subset of the Pipecat [Smart Turn v3.2 train](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-train) and [test](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-test) datasets. 

I initially inspected the language, endpoint label and synthetic-data metadata, then created balanced partitions of audio clips.

### Dataset statistics

| Split | HOLD | YIELD | Total clips | Total audio |
|---|---:|---:|---:|---:|
| Train | 800 | 800 | 1,600 | 4.33 h |
| Development | 200 | 200 | 400 | 1.08 h |
| Test | 200 | 200 | 400 | 1.07 h |
| Total | 1,200 | 1,200 | 2,400 | 6.48 h |

<!-- Use your original manifests where possible; format and licensing notes are in [data/README.md](data/README.md). Alternatively, the new sampling script builds a comparable subset (not the exact original sample). Upstream dataset access, terms, and schema must be checked before running. -->

```bash
turntaking prepare
turntaking audit



turntaking prepare --data data --train-per-class 800 --dev-per-class 200 --test-per-class 200
turntaking audit --data data

```
Example manifest record:

```json
{"utterance_id":"example-001","audio_path":"data/audio/train/example-001.wav","label":0,"duration":9.7,"source":"example"}
```
**Implementation:** [data.py](src/turntaking/data.py).

## Extract HuBERT representations
Using [HuBERT Base](https://huggingface.co/facebook/hubert-base-ls960), kept the encoder frozen, and extracted its layer-9 hidden representations from the most recent four seconds of each recording. 
### Reproduce

```bash
turntaking extract --data data --out features/layer9 --layer 9 --context 4 --device cuda
```

Inspect the saved feature files and updated manifests:

```bash
python - <<'PY'
from turntaking.data import read_manifest
import numpy as np
rows = read_manifest("features/layer9/train.jsonl")
x = np.load(rows[0]["feature_path"])
print("Number of training clips:", len(rows))
print("Feature shape:", x.shape)
print("Label:", rows[0]["label"])
assert x.ndim == 2 and x.shape[1] == 768
PY
```
**Implementation:** [features.py](src/turntaking/features.py).

## Train and evaluate
### Architecture
Experiments supports linear probing, prosody-only and fusion GRUs, and supervised adaptation of encoder layers 7–9. The VAD gate is optional; the diagram shows the gated inference path.

### Reference baselines

```bash
turntaking baseline --mode rms
turntaking baseline --mode silero
turntaking baseline --mode smart4
turntaking baseline --mode smart8
```

Smart Turn is a useful reference.
```bash
turntaking extract --device cuda --prosody
turntaking train --mode linear --out runs/linear
turntaking train --mode hubert --device cuda --out runs/hubert
turntaking train --mode prosody --out runs/prosody
turntaking train --mode combined --device cuda --out runs/combined
turntaking train --mode finetune --features data --checkpoint runs/hubert/best.pt --device cuda --out runs/finetune
```

**Implementation:** [models.py](src/turntaking/models.py), [train.py](src/turntaking/train.py).

## Deployment-oriented experiments

```bash
turntaking evaluate --checkpoint runs/hubert/best.pt --out runs/fp32
turntaking evaluate --checkpoint runs/hubert/best.pt --int8 --out runs/int8
turntaking evaluate --checkpoint runs/hubert/best.pt --context 2 --out runs/context2
turntaking benchmark --checkpoint runs/hubert/best.pt --audio path/to/clip.wav
turntaking benchmark --checkpoint runs/hubert/best.pt --int8 --audio path/to/clip.wav
```

Choose the threshold from the matching configuration's `metrics.json` under `policy.threshold`. For example, the historical INT8 threshold was approximately 0.925314; do not assume it is valid for newly trained models.

```bash
turntaking stream --checkpoint runs/hubert/best.pt --int8 \
  --audio path/to/clip.wav --threshold 0.925314 --chunk 0.2 \
  --min-context 2 --vad --min-pause 0.6 --consecutive 1 --out runs/trace.csv
```

<!-- This replays a local recording in 200 ms chunks using only available audio, emits probabilities and decisions with per-inference timings, and skips model calls when the optional VAD gate is closed. It is not a microphone server or production real-time agent. -->

## Reported results

### Development set (400 clips)

| Model | Accuracy | Macro-F1 | AUROC |
|---|---:|---:|---:|
| RMS silence | .570 | .553 | .569 |
| Silero + silence | .593 | .533 | .516 |
| HuBERT + linear | .840 | .840 | .933 |
| Prosody + GRU | .808 | .807 | .881 |
| HuBERT + GRU | .890 | .890 | .954 |
| HuBERT + prosody + GRU | .900 | .900 | .943 |
| Smart Turn (4 s) | .923 | .922 | .966 |
| Smart Turn (8 s) | .958 | .957 | .986 |

### Held-out clip classification (400 clips)

| Model | Threshold | Macro-F1 | AUROC | FPR | Endpoint recall |
|---|---:|---:|---:|---:|---:|
| FP32 | .5 | .890 | .944 | 8.5% | 86.5% |
| FP32 | dev-selected | .820 | .944 | 7.0% | 71.5% |
| INT8 | .5 | .870 | .943 | 8.5% | 82.5% |
| INT8 | dev-selected | .788 | .943 | 5.5% | 64.0% |

<!-- The development FPR constraint did not transfer exactly to test. A false-positive clip prediction is an interruption-risk proxy, not a measured real-world interruption. -->

![Reported context–latency trade-off](results/context.png)

<!-- Median CPU latency for FP32 versus INT8 in the reported controlled benchmark was 1505 ms vs 840 ms; neither met the 200 ms chunk interval. In a 20-clip development pilot, VAD gating with 600 ms pause, 2 s minimum context, and one confident prediction triggered on 1/10 incomplete clips and 9/10 completed clips. These limited observations do not establish true response delay or streaming accuracy. -->

## Repository layout

- `src/turntaking/`: manifests, representations, models, training, baselines, metrics, incremental inference and policies
- `tests/`: lightweight metric, policy and manifest tests
- `results/`: historical aggregate metrics and plots
- `notebooks/`: lightweight results exploration
<!-- - `docs/EXPERIMENTS.md`: experimental evidence, caveats and roadmap -->

```bash
python -m unittest discover -s tests -v
```

## Acknowledgements and release notes

Experiments used pretrained [HuBERT](https://huggingface.co/facebook/hubert-base-ls960), [Silero VAD](https://github.com/snakers4/silero-vad), and [Smart Turn](https://huggingface.co/pipecat-ai/smart-turn-v3).
