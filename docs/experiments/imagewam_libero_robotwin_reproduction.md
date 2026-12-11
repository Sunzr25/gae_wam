# ImageWAM 4B reproduction: LIBERO and RoboTwin 2.0

Run all commands from:

```bash
cd /data/user/mask3dimagewam/maskimagewam
```

## LIBERO, 8-GPU training

```bash
bash scripts/flux2/run_train_flux2_libero_8gpu_starflow.sh
```

The wrapper locks the FLUX.2 language contract to:

- Qwen3 cache format: `qwen3_flux2`
- dataset context length: `512`
- model context length: `512`
- training text encoder: disabled (precomputed Qwen3 states are required)

The previous run used a 128-token data cache while the model was configured
for 512 tokens. The wrapper validates all 40 required `len512` cache entries
before launching training.

## RoboTwin 2.0, one-time CPU/single-GPU preparation

```bash
bash scripts/setup/prepare_robotwin2_repro.sh
```

This validates the unified LeRobot-v3 dataset, pins LeRobot v0.4.4, creates
the official clean-50 episode split, computes ImageWAM statistics, creates
train/validation v3 index caches, writes the language manifest, and creates
the 14-dimensional FLUX.2 action initialization if it is missing.

Prepared protocol:

- 50 benchmark tasks
- 50 clean demonstrations per task (2,500 total)
- seed-42 split: 2,475 train / 25 validation episodes
- 2,416 unique language prompts
- three cameras and 14-dimensional action/state

## RoboTwin 2.0, 8-GPU training

```bash
bash scripts/flux2/run_train_flux2_robotwin_8gpu.sh
```

On the first run, the wrapper creates the missing 512-token Qwen3 cache on
all eight GPUs in compact lossless form, validates it, then launches training.
Subsequent runs skip Qwen encoding when prompt coverage is already complete.

To generate/validate the Qwen cache and stop before training:

```bash
PREPARE_ONLY=true bash scripts/flux2/run_train_flux2_robotwin_8gpu.sh
```

To train on all 550 demonstrations per task instead of the benchmark clean-50
protocol:

```bash
USE_CLEAN_ROBOTWIN=false bash scripts/flux2/run_train_flux2_robotwin_8gpu.sh
```

The all-550 setting is not the official clean-50 leaderboard training protocol
and requires a much larger language cache.

## Evaluation after training

LIBERO:

```bash
CKPT_PATH=/path/to/step_xxxxxx.pt \
DATASET_STATS_PATH=/path/to/run/dataset_stats.json \
bash scripts/flux2/run_eval_flux2_libero_8gpu_starflow.sh
```

RoboTwin:

```bash
CKPT_PATH=/path/to/step_xxxxxx.pt \
DATASET_STATS_PATH=/path/to/run/dataset_stats.json \
NUM_GPUS=8 \
USE_CLEAN_ROBOTWIN=true \
bash scripts/flux2/run_eval_flux2_robotwin.sh
```

RoboTwin simulator evaluation additionally requires the official SAPIEN/Vulkan
environment and extracted RoboTwin assets; these are not required for training
from the downloaded LeRobot dataset.
