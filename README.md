# Physics-Guided Diffusion Posteriors for Gray–Scott Parameter Inference

Code, configs and result summaries for estimating the feed and kill rates **(F, k)** of the Gray–Scott
reaction–diffusion system from **sparse, noisy observations of one species (v)**, using a diffusion-model (DDPM)
prior with physics-guided posterior sampling.

The model returns a full posterior over (F, k) and also reconstructs the hidden species u, which is never observed.
The comparison set is conventional least-squares baselines, a CNN ensemble, a PINN and a CNN→PINN hybrid. Every
method sees identical observations.

![Methods comparison](figures/fig3_methods.png)

## Problem

Gray–Scott on a 64×64 periodic grid (explicit Euler, 5-point Laplacian, Du = 0.16, Dv = 0.08, dt = dx = 1):

```
u_t = Du ∇²u − u v² + F (1 − u)
v_t = Dv ∇²v + u v² − (F + k) v
```

Target: (F, k) in the box F ∈ [0.020, 0.035], k ∈ [0.045, 0.065]. Input: steady-state v observed on a random
pixel mask (3–100 % coverage) with 1–10 % relative noise.

## Method

1. **Dataset.** A pilot sweep maps the pattern morphologies, then the generator samples parameters stratified by
   morphology. Every field is then integrated until it is a genuine steady state ("polishing"), verified by a
   +100k-step continuation test. The final set has 6,258 fields (spots, spot arrays, stripes, labyrinths, holes, …).
   Splits are blocked in (F, k): an interpolation test set and an out-of-distribution test set of held-out
   parameter blocks with a buffer ring around them.
2. **Prior.** A 2-channel (u, v) DDPM is trained on clean steady-state fields, with D4 + circular-shift
   augmentation (an exact symmetry of the PDE).
3. **Posterior sampling.** Guided DDIM sampling in the style of DPS (Chung et al., 2023). Each reverse step adds
   an observation term and (arm A1) a Gray–Scott stationarity-residual term. (F, k) is read out from each
   posterior sample, which yields a sample-based posterior.
4. **Ablation.** A0 = observation guidance only; A1 = + physics; A2 = + a smoothness control; A3 = + a
   random-direction control. All arms take steps of exactly the same size, so only the direction differs.
   Hyperparameters were tuned on the validation split only. The test protocol was fixed before any test run.

## Main results

The table shows the mean paired difference in box-normalized error (95 % cluster-bootstrap CI over fields).
Negative values mean A1 is better.

| Split | A1 − A0 (physics vs none) | A1 − A2 (physics vs smoothness) | A1 − A3 (physics vs random dir.) |
|---|---|---|---|
| test_interp | −0.0086 [−0.0123, −0.0052] | −0.0965 [−0.1040, −0.0884] | −0.0087 [−0.0124, −0.0054] |
| test_ood    | −0.0095 [−0.0109, −0.0082] | −0.1363 [−0.1472, −0.1249] | −0.0098 [−0.0112, −0.0084] |

- Physics guidance improves both (F, k) and the reconstruction of the never-observed u.
- The DDPM has the lowest median error at sparse coverage with 1 % noise (10 % coverage on both splits, and
  3 % coverage in-distribution). The PINN is best with dense, low-noise data. The CNN ensemble is best at high noise.
- At equal sample counts, the DDPM and the CNN ensemble have similar interval coverage. Both are overconfident
  out of distribution.

The full per-condition, calibration and per-morphology tables are in [`figures/tables.md`](figures/tables.md).

| | |
|---|---|
| ![Physics attribution](figures/fig1_attribution.png) | ![Calibration](figures/fig5_calibration.png) |
| ![Posterior samples](figures/fig6_samples.png) | ![Dataset](figures/fig0_dataset.png) |

## Repository layout

| File | Purpose |
|---|---|
| `gray_scott.py` | Forward simulator, pilot sweep, morphology descriptors, stratified dataset generation, splits |
| `polish_dataset.py` | GPU continuation of every field to a true steady state, plus the acceptance test |
| `inverse_task.py` | Shared observation operator and least-squares baselines (with smoothing and block bootstrap) |
| `cnn.py`, `pinn.py`, `phase3_common.py`, `run_phase3.py` | CNN ensemble, PINN and CNN→PINN baselines |
| `ddpm.py`, `ddpm_eval.py`, `run_phase4.py` | DDPM prior: U-Net, training, DDPM/DDIM samplers, distribution checks |
| `posterior.py`, `run_phase5.py` | Guided posterior sampling, the A0–A3 ablation, validation-only tuning, test evaluation |
| `run_shift.py` | Robustness to a structured sensor-grid observation operator |
| `phase6_analysis.py`, `phase6_figures.py`, `phase7_checks.py` | Paired analysis, figures, tables, calibration and u-error checks |
| `audit_dataset.py`, `run_audit.py`, `continuation_check.py` | Dataset and evaluation audits |
| `reproduce_table2.py`, `make_supplement.py` | Recompute the main table from per-field results; build an anonymous supplement |
| `test_*.py` | Unit and integration tests (small fixtures `*.npz` included) |
| `models/` | Frozen configs (tuned on validation only) |
| `results/` | Summary JSONs for every method and split |
| `figures/` | Paper figures and generated tables |

## Setup

```bash
pip install -r requirements.txt
```

For the GPU stages, install a CUDA build of PyTorch. The experiments ran on a single RTX 4060 Laptop GPU (8 GB).

## Reproducing

The dataset (~GBs) and the model checkpoints are not in the repo. Regenerate them as follows:

```bash
# 1. data
python gray_scott.py --verify
python gray_scott.py --all --out-dir gs_output_v11_resid
python polish_dataset.py run    --dataset gs_output_v11_resid/gs_dataset.npz --out gs_output_v12
python polish_dataset.py verify --dataset gs_output_v12/gs_dataset.npz
D=gs_output_v12/gs_dataset.npz

# 2. baselines
python run_audit.py --dataset $D --out audit_out
python run_phase3.py train-cnn --dataset $D --out-dir models
python run_phase3.py eval-cnn  --dataset $D --out-dir models --results results
python run_phase3.py tune-pinn --dataset $D --out-dir models
python run_phase3.py eval-pinn --dataset $D --out-dir models --results results

# 3. diffusion prior and posterior
python run_phase4.py train --dataset $D
python run_phase5.py tune  --dataset $D
python run_phase5.py eval  --dataset $D --arms A0,A1,A2
python run_phase5.py compare --dataset $D

# 4. analysis and figures
python phase6_analysis.py --dataset $D
python phase6_figures.py  --dataset $D
python phase7_checks.py   --dataset $D
```

Each script's docstring lists its options.

## Tests

The tests are plain scripts. Run them from the repo root:

```bash
for t in test_*.py; do python "$t"; done
```

All of them run on CPU with the included fixtures, except `test_phase5.py`, which needs the generated dataset
(`python test_phase5.py --dataset gs_output_v12/gs_dataset.npz`).

## Limitations

- Fixed diffusivities, grid size and periodic boundaries. Only stationary patterns inside one (F, k) box are covered.
- Morphology labels are heuristic metadata, never a target.
- The posterior is an approximate guided posterior, not an exact Bayesian one. Its intervals are overconfident
  out of distribution.
- A wrong-physics control (guidance with mis-specified diffusivities) was not run.

## License

MIT. See [LICENSE](LICENSE).
