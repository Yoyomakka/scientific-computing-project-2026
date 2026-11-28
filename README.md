# From Local Residuals to Terminal Accuracy

Author: **Tianhao Zhang, New York University**. Scientific Computing course project, November 2026.

Public repository: https://github.com/Yoyomakka/scientific-computing-project-2026

This package implements and audits Euler--Heun local-defect monitors, pilot-estimated terminal propagation, full-cost comparisons and held-out parameter reuse. Archived diffusion-ODE measurements supply the application background. It contains source, frozen protocols, data, actual numerical random tables, independent verifiers, vector figures and report sources.

## Complete reproduction

Clone the public repository, then use Python 3.12 (tested with 3.12.14):

```bash
git clone https://github.com/Yoyomakka/scientific-computing-project-2026.git
cd scientific-computing-project-2026
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python RUNME.py --output reproduced_results
```

On Windows use .venv\Scripts\python. Dependency installation needs registry access. Afterwards RUNME uses only included files: no network, GPU, model weights, HPC account or external research checkout. Keep the environment on an internal/native filesystem if an external disk creates AppleDouble metadata.

Tested: macOS 27.0.1 ARM64, Apple M6, 16 GiB RAM; NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2. A complete local run took approximately 14 seconds; allow a few minutes on other machines or for first font-cache creation. This is an observed runtime, not a speedup claim.

RUNME recomputes both scalar phases and actual transfer batches, reproduces archived GPU statistics, independently verifies trajectories/costs/information boundaries, regenerates every report figure/table, and assembles portable report inputs. REPRODUCTION_CHECKS.json contains deterministic hashes. Repeated runs replace files in the chosen output. --skip-figures is diagnostic-only, not full report reproduction.

## Actual fixed numerical random tables

New ODE/transfer experiments are deterministic. Archived bootstrap analyses read all actual integer choices in random_tables/bootstrap_indices.npz: 100,000 rows per study, of shapes (100000,12), (100000,128), (100000,128), totaling 26.8 million integers. The analysis verifies file and uncompressed-array SHA-256 hashes, then reads the rows directly; it does not construct an RNG.

CSV files show only the first 20 rows; the NPZ contains every row. manifest.json records shapes, hashes and manufacturing seeds. prepare_random_tables.py is an optional one-time manufacturing/audit utility preserving the historical PCG64 draw order. RUNME never calls it, and it refuses to silently overwrite the frozen table.

## Design and interpretation

protocol.json records phase 1. protocol_goal.json fixed cases, parameters, M, budgets, primary displayed cases and holdout rules before new outcomes. protocol_goal_freeze.json records the local design hash, not a public preregistration. diagnostic_common_grid.json transparently records an added supplementary measurement after the first run; primary policies/endpoints did not change.

All new problems use [0,1]: decay; y'=(-1+b*t^2)y for b=3,6,9,12; logistic for r=2,5,10. Core steppers, pilots, propagation and monitor inversion are implemented here. SciPy DOP853 checks analytic answers; RK23 is an additional library reference.

Deployable construction receives only an RHS, analytic Jacobian and initial value. Exact answers/propagation are evaluation-only. M=32 is primary; every specified pilot sensitivity and infeasible budget remains recorded.

RHS-only and conservative RHS-plus-Jacobian costs are both reported. Pricing an analytic scalar Jacobian as one RHS is a stated model, not a universal equivalence. Actual callback counts are separate. No scalar wall-time acceleration is claimed.

Transfer calibrates b=9, freezes the monitor, then tests b=3,6,12. Three cyclic, separately charged batches balance targets at each K. Repeated deterministic solves are repeated uses, not independent statistical samples. Fresh pilots rebuild on each target; frozen pilots are charged once per batch. Per-target losses remain visible.

The goal oracle optimizes an absolute leading proxy, not a universal finite-grid terminal-error bound under signed cancellation. Heun is a strong baseline. Null/adverse results are retained. Euler analysis is not a UniPC theorem.

## Report/output mapping

All following paths are under reproduced_results/:

| Report item | Generated source |
|---|---|
| Figure 1: archived endpoint contrasts | phase2/figures/06_archived_gpu_contrasts.pdf |
| Figure 2: propagation | phase2/figures/03_propagation_estimation.pdf |
| Figure 3: local/terminal tradeoff | phase2/figures/01_local_terminal_tradeoff.pdf |
| Figure 4: full fresh cost | phase2/figures/02_full_cost.pdf |
| Figure 5: held-out reuse | phase2/figures/04_heldout_transfer.pdf |
| Figure 6: signed error prediction | phase2/figures/05_endpoint_prediction.pdf |
| Tables 1--3 and numeric text | phase2/report_numbers.json and report/numbers.tex |
| All cases and sensitivities | phase2/*.csv and three NPZ trajectory/pilot archives |
| Independent checks | phase1/verification.json, phase2/verification.json, REPRODUCTION_CHECKS.json |

All plots have vector PDF and PNG previews. Supplementary figures show RHS-only costs, signed coefficients, all eight archived endpoint contrasts and six phase-1 figures. Endpoint errors are absolute; local defects start at exact states and are not divided by step width. node_max_error uses each numerical grid's nodes; common_grid_max_error includes linear-interpolation error on 1,001 common times.

## Report, presentation and publication

Editable source: report/main.tex. Prepared PDF: output/pdf/project_Tianhao_Zhang.pdf. RUNME assembles a portable report with recomputed values/figures under output/report/. Typeset that copy with standard LaTeX or Tectonic; TeX is optional for numerical/figure reproduction.

publication.json supplies the public repository URL displayed on the report's first page. presentation/ contains the timed English whiteboard talk, Chinese preparation notes and remaining submission actions.

## Archived GPU scope

prior_gpu/manifest.json records lineage and hashes for held-out RK4, calibration replication and residual-tilt studies. RUNME reproduces 11 adjusted intervals, six arm means and report contrasts from archived per-case measurements. It does not regenerate images, rerun image-network metrics or re-extract latent tensors. Original generation seeds/cohorts remain in the protocols. RK4 local targets and UniPC-200 image references are distinct studies.

The earlier 94.38 allocated CUDA GPU-hour total covers the whole rebuttal program. All new scalar/transfer work is CPU-only. Timing/path metadata are separate from deterministic numerical hashes. Local byte/array equality is tested with pinned dependencies; analytic tolerances are checked independently, because cross-hardware bit equality is not guaranteed.

## References

Bindel & Goodman (2009), Principles of Scientific Computing, Chs. 3,8.
Shampine & Reichelt (1997), The MATLAB ODE Suite, doi:10.1137/S1064827594276424.
Utumi, Takaki & Kawai (1996), Optimal Time Step Control, doi:10.1137/S003614299426358X.
Cao & Petzold (2004), Adjoint error estimation/global control, doi:10.1137/S1064827503420969.
Official SciPy documentation: https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html
