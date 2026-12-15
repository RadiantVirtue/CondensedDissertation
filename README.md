# Gradient Geometry and Credit Assignment in PPO and Rainbow DQN

Code accompanying the dissertation *Characterizing Gradient Geometry and Credit Assignment in PPO and Rainbow DQN* (condensed version).

The dissertation trains PPO and Rainbow DQN on [Crafter](https://github.com/danijar/crafter) (5 seeds each, 3M steps). At each saved checkpoint it freezes the policy, plays evaluation episodes and splits them into **success** and **failure** groups by Episode Progress Score (EPS). It then compares the gradients each group induces (Opposition Score, Coherence, Moment-of-Reward analysis) and relates them to activation-space structure and Representational Similarity Analysis (RSA).

This repository holds the code that produced the reported results, plus the PPO analysis results and the figures used in the condensed dissertation. It does **not** hold model checkpoints (see [What is and isn't included](#what-is-and-isnt-included)).

---

## Fast Run

1. **Check the code runs** (no GPU, no training, about 25 s):
   ```bash
   pip install -r requirements.txt
   python -m pytest tests -q          # 39 tests, synthetic data
   ```
2. **Look at the figures** used in the condensed dissertation: [figures/](figures/) (see `figures/README.txt`).
3. **Read the core of the method**, in this order:

   | File | What it does | Dissertation |
   |---|---|---|
   | [analyze_checkpoint.py](analyze_checkpoint.py) | The whole per-checkpoint pipeline: sample, partition, gradients, activations, RSA, JSON | Ch. 6 (6.9–6.11) |
   | [shared/thresholding.py](shared/thresholding.py), [shared/achievements.py](shared/achievements.py) | EPS scoring and success/failure partitioning | 6.3, 6.5 |
   | [shared/metrics.py](shared/metrics.py), [shared/gradient_utils.py](shared/gradient_utils.py) | Opposition Score, Coherence, cosine utilities | 4.2 |
   | [ppo/gradients.py](ppo/gradients.py) | PPO group gradients (SB3 `evaluate_actions`, GAE) | 6.9.1, B.3 |
   | [rainbow/gradients.py](rainbow/gradients.py) | Rainbow `G_uniform`, `G_IS`, `G_reward`, with reconstructed IS weights | 6.10.1, B.4 |
   | [rainbow/moment_of_reward.py](rainbow/moment_of_reward.py) | MORA: sub-partition by reward sign | 4.3 |
   | [rainbow/weight_delta.py](rainbow/weight_delta.py) | cos(G, Δθ) validation across checkpoints | 6.10.2, A.1.1 |
   | [shared/rsa.py](shared/rsa.py), [rainbow/rsa.py](rainbow/rsa.py) | RDM construction and RSA alignment | 4.4, 6.11 |

---

## Setup

Developed and checked on **Python 3.9.13** (Windows 11). The package versions in [requirements.txt](requirements.txt) are the ones installed when the repository was assembled, and `pytest` passes with them.

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`--device cuda` is available on the analysis scripts that take a `--device` flag (e.g. `run_pipeline.py`). All scripts are run from the repository root.

---

## Repository layout

```
analyze_checkpoint.py        Core analysis pipeline (imported by nearly everything)
wrappers.py                  Crafter env wrapper: EPS, achievement tracking
train_and_analyze.py         Thin dispatcher: --algorithm ppo|rainbow
analyze_range.py             Batch-analyse a range of checkpoints

ppo/                         PPO (Stable-Baselines3 CnnPolicy)
  train.py                     training, periodic + achievement-triggered checkpoints
  train_and_analyze.py         train + analyse every checkpoint (main PPO entry point)
  train_and_analyze_no_gae.py  TD(0) ablation (A.2.5)
  sampling.py gradients.py activations.py checkpoint_gen.py

rainbow/                     Rainbow DQN (agent adapted from Kaixhin/Rainbow)
  train.py                     training
  train_and_analyze.py         train + analyse (main Rainbow entry point)
  agent.py model.py memory.py  agent, NoisyLinear/dueling net, prioritised replay
  sampling.py gradients.py activations.py rsa.py
  moment_of_reward.py          MORA analysis
  mora_tracker.py              optional MORA-informed priority hook (Sec. 8.2 proposal); off by default
  weight_delta.py              cos(G, Δθ) validation
  scalar_dqn.py                non-distributional ablation (A.2.1)

shared/                      Algorithm-agnostic: EPS, partitioning, metrics, RSA, activations,
                             report + plotting infrastructure (graphing.py is large: plotting helpers)

run_corrected_analysis.py    Phase B: re-analyse Rainbow checkpoints
run_pipeline.py              Post-training analysis phases B-I (see below)
run_rainbow_full_pipeline.py Train all Rainbow seeds and run the phases end to end
run_centroid_decomposition.py  Centroid decomposition (A.1.3)

experiments/                 Ablation drivers called by run_pipeline.py
scripts/mora_variance_check.py
tests/                       39 synthetic-data tests (no env, no training)

figures/                     Figures used by the condensed dissertation (+ README.txt)
ppo_experiment_root/  experiment_root_no_gae/     PPO / no-GAE per-checkpoint analysis JSONs
ablation_results/             centroid-decomposition results (PPO and Rainbow)
```

Section numbers in script docstrings follow the full dissertation, and the condensed version keeps them (Ch. 7 headings are retitled, numbers are unchanged).

---

## Reproducing results

### 1. Train and analyse

```bash
python ppo/train_and_analyze.py                         # 5 seeds, 3M steps, analyse every checkpoint
python rainbow/train_and_analyze.py
python ppo/train_and_analyze.py --seeds 1 2 3 --total_timesteps 500_000   # smaller run
python ppo/train.py --total_timesteps 3_000_000 --experiment_root my_run  # train only
```

Each seed writes `<experiment_root>/seed_N/checkpoints/...` (a periodic checkpoint every 50k steps, plus one at the first unlock of each of the 22 achievements) and `analysis_logs/<algo>/<checkpoint>.json`.

The full-length runs are the expensive part (3M steps × 5 seeds × 2 algorithms, then 1,000 evaluation episodes per checkpoint). Use a small `--total_timesteps` and one seed to check the pipeline works end to end.

### 2. Re-analyse existing checkpoints

```bash
python analyze_checkpoint.py --help          # single checkpoint
python run_corrected_analysis.py --experiment_root rainbow_experiment_root --output_root corrected_analysis_results
```

### 3. Robustness and ablation analyses

```bash
python run_pipeline.py                  # phases B C D G H
python run_pipeline.py --only B C       # a subset
```

| Phase | What | In the condensed dissertation? |
|---|---|---|
| B | Corrected Rainbow analysis on `checkpoint_live.pt` (feeds C, H) | Yes: main Rainbow results, MORA, weight-delta |
| C | Scalar (non-distributional) DQN ablation | Yes: A.2.1 |
| D | Fixed-threshold partitioning | Yes: A.2.2 |
| G | PPO cross-seed gradient similarity | Yes: A.2.3 |
| H | Frozen vs growing-stimulus RSA | Yes: A.2.4 |

The PPO no-GAE ablation (A.2.5) is run with `ppo/train_and_analyze_no_gae.py`, not through `run_pipeline.py`.

### 4. Figures

The figure-generation scripts are not part of this repository. The figures the condensed dissertation uses are provided as PDFs in [figures/](figures/), laid out so that the folder's contents can be placed next to the `.tex` file (see `figures/README.txt`).

---

## What is and isn't included

| Included | Where |
|---|---|
| All training and analysis code | as above |
| PPO analysis JSONs (5 seeds), plus no-GAE (5 seeds) | `ppo_experiment_root/`, `experiment_root_no_gae/` |
| Centroid-decomposition results | `ablation_results/` |
| Rainbow re-analysis: 300 JSONs (5 seeds x 60 periodic checkpoints, 500 evaluation episodes) | `rainbow_v2/seed_N/analysis_logs/rainbow/` |
| Step-zero (random-initialisation) baseline analyses, PPO and Rainbow, seeds 1-5 | `step_zero_results/` |
| Figures used by the condensed dissertation | `figures/` |

| **Not** included | Why |
|---|---|
| Model checkpoints (`.pt`) | About 25 GB across all runs. Retrain, or request them. |
| The dissertation's original per-checkpoint Rainbow analysis JSONs | Never committed and not recoverable. They are replaced by the re-analysis in `rainbow_v2/` (see below). The older `rainbow_experiment_root` run was left out: it is pre-fix and does not match the dissertation. |
| Figure-generation scripts | Not needed for the condensed version; the finished figures are in `figures/` |
| Minigrid, SAC and the external baseline | Removed from the condensed dissertation |
| Hyperparameter-sweep, old-vs-corrected comparison, smoke-test and MORA-priority training scripts | Not reported in the condensed dissertation (the MORA-informed priority in 8.2 is a proposal only) |

**Rainbow re-analysis (`rainbow_v2/`).** The original Rainbow analysis outputs were lost, so the 300 periodic checkpoints of the dissertation's Rainbow run were re-analysed with this code, at 500 evaluation episodes instead of the dissertation's 1,000, to keep the cost down. Compared with the dissertation's plotted 5-seed curves:
* **Opposition score reproduces closely:** the 5-seed mean lies inside the dissertation's plotted band at 58 of 60 checkpoints, the curves correlate at 0.98, and the value at 3,000,000 steps is 0.303 (dissertation: 0.313).
* **Coherence has the same shape but a lower level** (success and failure curves correlate at 0.97-0.98; failure coherence at 3,000,000 steps is about 0.40 against about 0.54). The coherence batch size is `max(5, group_size // 10)`, so halving the evaluation episodes roughly halves the batch size, which is the suspected cause. This has not been confirmed by a rerun at 1,000 episodes.
* The 10 checkpoints for seed 1 at steps 150k and 850k were run at 1,000 episodes; all others at 500.

**Verification:** the bundled PPO and no-GAE analysis data and the centroid-decomposition data were used to regenerate the corresponding dissertation figures (PPO coherence and activation panels, PPO RSA alignment, no-GAE, PPO cross-seed, centroid decomposition). The regenerated figures match the dissertation's originals pixel for pixel.

---

## Notes on provenance

* This code is the `further-work` branch of the original `PPOSAC-tracker` development repository. A later refactor (`entity-protocol-refactor`) was **not** used for the reported results and is not included.
* Three small fixes were made when assembling this repository. None changes any analysis logic.
  1. `shared/reporting.py`: an over-indented line (a `SyntaxError`) that stopped every script importing `shared.reporting` from loading.
  2. `tests/test_rainbow_pipeline.py`: the stubbed `evaluate_frozen_policy` was out of date (missing the `eps_weight` argument and the third return value), which made 6 tests fail.
  3. `ppo/sampling.py`: `partition()` now accepts and forwards `fixed_thresholds`, as the Rainbow version already did. `analyze_checkpoint.py` passes this argument, so PPO analysis raised a `TypeError` without it.
* Script docstrings still say "run from `PPOSAC-tracker/`". Read that as "run from this repository's root".
* `shared/networks.py` and `shared/model.py` are intentional empty placeholders left from the removal of the earlier `torch_ac` PPO model.
