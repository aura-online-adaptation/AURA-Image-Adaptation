# AURA Image Adaptation

Official implementation of:

**Online Learning via Learned Latent Bayesian Tracking**

This repository contains the image test-time adaptation experiments for AURA.

The wireless neural receiver experiments are maintained separately:
https://github.com/aura-online-adaptation/AURA-Receiver

## Overview

AURA (Adaptive Update through Representation Adaptation) is a gradient-free Bayesian test-time adaptation (TTA) method that performs online adaptation via extended Kalman filtering in a learned low-dimensional latent space over selected model parameters.

AURA (`methods/aura.py`) jointly adapts the FC layer and BatchNorm affine parameters grouped by network stage. AURA includes an offline meta-learning stage (`offline_train_aura.py`) that learns a low-dimensional latent representation for the adaptable model parameters from non-stationary trajectories. At test time, this learned representation is kept fixed, and online adaptation is performed by updating only the latent state using the EKF-style Bayesian update. This separation between offline representation learning and lightweight online adaptation is a central part of the method.

## Repository layout

```text
methods/
  aura.py            # AURA (FC + BN, primary contribution)
  base.py            # TTAMethod base class
  {tent,roid,cotta,sar,santa,eata,...}.py   # baselines
  ekf_fc.py          # parameter-space EKF baseline
  sgd_base.py        # Online GD reference (gradient-based reference point)
cfgs/
  {cifar10_c,cifar100_c,imagenet_c,mnist_c,...}/
    aura.yaml        # AURA config for that dataset
    offline_aura.yaml      # offline meta-training config (where applicable)
    {tent,roid,...}.yaml   # baselines
conf.py              # YACS config schema
test_time.py         # main online-evaluation entry point
offline_train_aura.py# offline meta-learning of the latent representation
scripts/
  results/           # paper main-table experiment runners
  ablations/         # paper ablation runners
  run.sh             # canonical sweep over datasets × methods × seeds
  measure_complexity.py / plot_pareto.py / plot_pareto_streaming.py
  run_complexity.sh / run_clip.sh
```

## Setup

```bash
conda env create -f environment.yml
conda activate tta
```

CIFAR-10-C / CIFAR-100-C / ImageNet-C and the corresponding pre-trained backbones are fetched automatically by RobustBench on first run.

### MNIST one-time prep

MNIST is not handled by RobustBench. Two artifacts are needed:

1. **MNIST-C dataset.** Download from <https://github.com/google-research/mnist-c> and place it so that `data/mnist_c/<corruption>/{train,test}_{images,labels}.npy` exists. In particular, `data/mnist_c/identity/` is used for clean training.
2. **Source ResNet-18 backbone.** Train once:
   ```bash
   python scripts/train_mnist_resnet18.py
   ```
   This writes `ckpt/resnet18_mnist.pth`, which the MNIST cfgs reference via `MODEL.CKPT_PATH`. Override the dataset root with `MNIST_C_IDENTITY_DIR=/path/to/mnist_c/identity` if needed.

### Offline meta-training of the latent representation

The CIFAR-10 AURA configs ship with `OFFLINE_CKPT: ""`, i.e., cold-start. To reproduce the paper's offline-AURA result on CIFAR-10:

```bash
./scripts/prepare_offline.sh
```

The script trains the latent representation and prints the timestamped checkpoint directory it produced. Paste that path into `OFFLINE_CKPT` of `cfgs/cifar10_c/aura.yaml` before running the online evaluation.

## Running Experiments

### Online evaluation

```bash
# AURA
python test_time.py --cfg cfgs/cifar10_c/aura.yaml

# Override any cfg key on the CLI
python test_time.py --cfg cfgs/cifar10_c/aura.yaml AURA.LATENT_DIM 128 RNG_SEED 2
```
### Data Protocol: Gradual Mixed Corruptions

The `gradual_mixed_corruption` setting defines a non-stationary test stream with a continuously evolving data distribution. At each time step, samples are generated from a mixture of corruption types selected from a predefined corruption set. The mixture weights change over time according to the schedule specified in `cfg.MIXED_GRADUAL`, so the observed domain gradually drifts throughout the evaluation rather than remaining fixed.

This protocol is controlled by the set of active corruptions, their severity, the number of frames in the stream, and the schedule used to update the mixture weights over time.

Data generation illustration at time $t$ for corruption set of size 2:
<p align="center">
  <img src="figures/gradual_mixed_corruption.png" width="420">
</p>

Key configuration parameters in `cfg.MIXED_GRADUAL`:

- `CORRUPTION_TYPES`: corruption types included in the mixture.
- `SEVERITY`: corruption severity level.
- `FRAMES`: number of time steps in the evaluation stream.
- `SCHEDULE_TYPE`: rule used to evolve the mixture weights(random or timeline).
- `RANDOM_MAX_STEP` / `WAYPOINT_SPEED`: parameters controlling the rate and smoothness of the distribution drift.

### Reproducing the paper results

The exact runners used to generate the tables and figures live under `scripts/results/` and `scripts/ablations/`:

| Script | What it produces |
|---|---|
| `scripts/results/r0_mnist.sh` | MNIST-C main-table results |
| `scripts/results/r1_datasets.sh` and `r1_trimmed.sh` | Main table across CIFAR-10-C / CIFAR-100-C / ImageNet-C |
| `scripts/results/r2_continual.sh` | Continual-shift comparison |
| `scripts/results/r3_pareto.sh` | Error vs. latency Pareto |
| `scripts/results/r4_schedules.sh` | Different non-stationary schedules |
| `scripts/results/r5_domaingen.sh` | Cross-domain generalization of the offline meta-trained representation |
| `scripts/ablations/a1_latent_dim.sh` and `a1_c100_highlatent.sh` | Latent-dimension sweep |
| `scripts/ablations/a2_stage.sh` | BN stage selection ablation |
| `scripts/ablations/a3_bn_group.sh` | BN grouping (`shared_all_bn` vs. `per_stage_bn`) |
| `scripts/ablations/a4_offline.sh` and `a4_warm_*.sh` | Offline-vs.-cold-start ablation |
| `scripts/ablations/a5_pseudolabel.sh` | Pseudo-label noise sensitivity |
| `scripts/ablations/a6_sensitivity.sh` | Hyperparameter sensitivity |
| `scripts/ablations/a7_batch.sh` | Batch-size effect |
| `scripts/ablations/a8_cache.sh` | Backbone caching speedup |
| `scripts/ablations/a_efficiency.sh` | Wall-clock efficiency comparison |
| `scripts/run_complexity.sh` and `scripts/measure_complexity.py` | Per-update wall-clock complexity used in the paper's complexity analysis |

Each runner expects the working directory to be the repo root and writes logs under `logs/` and results under `ckpt/gradual_mixed_results/<method>/<timestamp>/`, containing `acc_per_batch.npy`, `alpha_schedule.npy`, `config.txt`, `dataset_meta.json`, and, when `TIMING.ENABLED=True`, `timing.json`.

## Core hyperparameters

`cfg.AURA`:

| Key | Default | Description |
|---|---|---|
| `LATENT_DIM` | 64 | Latent state dimension |
| `OBS_COV_SCALE` | 0.1 | Observation-noise scale |
| `GAMMA` | 0.999 | OU reversion strength toward source initialization |
| `INIT_COV_SCALE` | 0.01 | Initial diagonal covariance magnitude |
| `BN_GROUPING_MODE` | `shared_all_bn` | `shared_all_bn` or `per_stage_bn` |
| `STAGE_SELECTION` | `["stage_3"]` | Which network stages contribute BN parameters, e.g., `["fc","stage_1"]` |
| `OFFLINE_CKPT` | `""` | Path to offline-trained latent map (`""` = cold-start) |
| `JACOBIAN_MODE` | `auto` | `auto` / `jacrev` / `jacfwd` |
| `JAC_CHUNK_SIZE` | 0 | Chunk over output dimension to bound peak memory, e.g., ImageNet |

## Notes

- Method registration is via `@ADAPTATION_REGISTRY.register()` on the class; `cfg.MODEL.ADAPTATION` selects the method (`aura`, `tent`, `roid`, …).
- Timing is measured only when `cfg.TIMING.ENABLED=True` and is written alongside accuracy results.
- `jacrev` scales with `num_classes`; for ImageNet (1000 classes), consider `JACOBIAN_MODE: jacfwd` or set `JAC_CHUNK_SIZE > 0`.

## Acknowledgements and References

This repository builds upon the following codebase:
<https://github.com/mariodoebler/test-time-adaptation/tree/main/classification>

If you use any of the baseline implementations included in this repository, please consider citing the corresponding original works.

The Bayesian online update used in AURA builds on ideas from Bayesian Online Natural Gradient (BONG). If relevant, please consider citing:

```bibtex
@article{jones2024bayesian,
    title={Bayesian online natural gradient ({BONG})},
    author={Jones, Matt and Chang, Peter and Murphy, Kevin},
    journal={Advances in Neural Information Processing Systems},
    volume={37},
    pages={131104--131153},
    year={2024}
}
```