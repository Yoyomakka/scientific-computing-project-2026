# Time Grids for Diffusion Sampling

**Tianhao Zhang · New York University · December 2026**

**[Download the experiment ZIP](https://github.com/Yoyomakka/scientific-computing-project-2026/archive/refs/heads/main.zip)** · [中文复现指南](README_zh.md)

## Run the full study on your computer

Extract the ZIP, open a terminal in `scientific-computing-project-2026-main` and run this command with **Python 3.12** (including pip and venv).

```sh
python3.12 run.py full
```

This is the only manual download. On first use the launcher creates isolated environments and fetches the published code, input arrays and about **19.6 GB of model files** from GitHub, Hugging Face and PyTorch. It checks their SHA-256 hashes. You need internet access to these hosts and PyPI. Allow about **80 GB of free disk space** for this mode and preferably **32 GB or more of system RAM** for SDXL. These are planning estimates.

The main experiment uses one local NVIDIA GPU if PyTorch detects CUDA. Otherwise it uses the **local CPU**, including on Apple Silicon. No account or scheduler is needed. Use `--device cpu` to force CPU or `--device cuda` to require CUDA. If a GPU runs out of memory, start a new CPU run with a different `--output`. The reuse experiment always uses CPU. Plan for over 930,000 guided model calls in the main study. A CPU run may take weeks or longer.

| Goal | Command from the extracted folder |
| --- | --- |
| Preview the run without downloading anything | `python3.12 run.py full --plan` |
| Try both real models first, using the same weight cache | `python3.12 run.py full --smoke` |
| Continue an interrupted full run on the same device | `python3.12 run.py full --resume` |
| Rerun only the scalar ODE experiments | `python3.12 run.py ode` |
| Rebuild paper statistics from released measurements | `python3.12 run.py quick` |
| Independently check all archived PNGs and latents, then rebuild paper statistics | `python3.12 run.py raw` |

The smoke test downloads the full weights, uses one technical input per model, takes five solver steps, replays the last two, decodes a PNG and checks LPIPS self-distance. See `runs/smoke/diffusion/smoke/{sd15,sdxl}/check.json`. It does not enter the study sample. Run `full` separately to begin the study.

**Estimate runtime from your smoke test.** In each model’s smoke folder, open the latest `calls-*.csv`. Subtract the first `unix_time` from the last and divide by six. Call the two mean step times in seconds `s15` and `sXL`. A rough time in days for the denoiser alone is `(658747 × s15 + 273723 × sXL) / 86400`. This counts the technical checks, calibration and held-out runs before sharing identical trajectories. It excludes decoding, LPIPS, restarts and the additional 9,984 CPU calls for reuse. Short tests are especially noisy when memory is tight.

During a full run, look under `runs/full/diffusion/evidence/local/calls.jsonl` for started and completed attempts. The latest attempt’s `calls.csv` under `runs/full/diffusion/results/` records completed model calls. The file is buffered and may remain empty until the first long call finishes. An individual SDXL call can take over a minute on a memory-constrained Mac.

### What a full run computes

1. Solve both scalar ODE phases and check the reference tables and arrays.
2. Load the published prompts, Gaussian tensors and bootstrap indices. Run technical checks and 128 calibration cases, then fit and lock the grids.
3. Generate SD1.5 and SDXL outputs for 768 and 192 held-out cases, including the 400-call references. Measure latent error, RGB error and LPIPS, verify the 26,016 method rows and rebuild the main plots.
4. Reuse the grids on the same 48 prompts for both models. Compute 576 fresh CPU endpoints across six conditions per model and prompt. The larger reuse counts are cost scenarios. They do not add measured prompts.

Look for `runs/full/FULL_RESULTS.json` with `"passed": true` after both experiments finish. See `runs/full/diffusion/results/paired.csv`, `runs/full/diffusion/figures/` and `runs/full/grid_reuse/contrasts.csv`. This check confirms completeness and internal consistency. It does not certify numerical identity to the published run. CPU inference uses float32 arithmetic on rounded U-Net weights with float16 step boundaries. Different hardware, precision and kernels may change trajectories, grids and statistics. The local route omits the original cross-GPU replay audit. It keeps the published paper separate from newly measured results.

The default cache is `downloads/`. Use `--cache DIR` to relocate it or `--models-dir DIR` for the launcher’s model cache. Interrupted model downloads can resume. Reuse the same paths, code and device with `--resume`. Completed trajectories are verified before reuse and an unfinished trajectory starts over. Use `--output DIR` for a new run. Keep one writer per cache and output directory.

## Verify published numbers and rebuild PDFs

`quick` is also the default when no mode is supplied. It downloads two verified archives (about 269 MB), reruns both ODE stages, checks the saved reuse endpoints, recomputes 12 primary and 10 reuse comparisons, checks 44 printed values and redraws the English and Chinese SVGs. Read `runs/quick/CHECKS.json`. The ODE-only check is in `runs/ode/ode/REFERENCE_COMPARISON.json`.

`raw` automatically prepares two numerical environments and downloads about 20 GB of archives. Allow about 80 GB of working space. It checks the original calibration records, all 960 cases, 26,016 PNGs and corresponding latents, the saved replay groups and model inventories. It recomputes latent and RGB losses, aggregates saved LPIPS measurements and passes the rebuilt table to the seven-page analysis. See `runs/raw/raw/REPRODUCTION_VERIFIED.json` and `runs/raw/paper_check/CHECKS.json`. Both archive modes skip new neural inference.

Add `--pdf` to `quick` or `raw` to compile the four published editions on macOS with Arial, Heiti SC and Songti SC. For example, `python3.12 run.py quick --pdf --output paper_check` writes PDFs under `paper_check/paper/pdf/`. If Tectonic is on PATH, `raw --pdf` also compiles the original six-page report. For these checks use a fresh output directory each time.

### Tested scope

On an Apple Silicon Mac, `full --smoke` generated a 512×512 SD1.5 image and a 1024×1024 SDXL image. With weights and the environment cached, the smoke test took 11 minutes 39 seconds. Both replays matched exactly and both LPIPS self-distances were zero. A separate CPU LPIPS check on 56 archived method rows differed from the original GPU measurements by at most 8.95 × 10⁻⁸.

On this 16 GB machine the six measured intervals per model averaged 3.0 seconds per SD1.5 call and 61.3 seconds per SDXL call. The formula above gives roughly 220 days of denoising on this host. This extrapolation is sensitive to swapping. It is not an observed completion time.

With the ZIPs cached, `raw --pdf` took 14 minutes 11 seconds. The maximum absolute difference across 57,408 recomputed loss values was about 4.44 × 10⁻¹⁶. All 35 rendered pages matched the published editions at 144 dpi. The [local checks](v3/LOCAL_CHECKS.json) cover the complete archived dataset and two short generation tests. A fresh 960-case run on this Mac and the single-GPU path have not been tested end to end.

## Paper and data

[English paper](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_EN.pdf) · [中文论文](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_ZH.pdf) · [Bilingual PDF](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_EN_ZH.pdf) · [Slides](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/NYU_Time_Grids_for_ODEs_EN.pptx)

How should a solver spend a fixed number of calls? The seven-page paper studies local defects and endpoint propagation in scalar ODEs, then tests fixed time grids on 768 SD1.5 cases and 192 SDXL cases. At 15 calls, three of the twelve adjusted intervals favor propagation, four favor a comparator, and five include zero. These comparisons measure latent mean squared error against a 400-call reference from the same solver. They do not measure human preference.

| Material | Files |
| --- | --- |
| Seven-page paper | [Complete paper bundle](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_New_Examples.zip) with four PDFs, Typst, Python, example images, measured data and both LaTeX projects |
| English LaTeX | [Full text](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_EN_Full_LaTeX.zip) · [Paragraph initials only](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_EN_Initials_LaTeX.zip) · [Initials PDF](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_EN_Initials.pdf) |
| Grid reuse | [Code and 576 endpoints](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/RET_Grid_Reuse_Data.zip) · [Study report](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/RET_Grid_Reuse_NYUSH.pdf) · [Vector figure](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/RET_Grid_Reuse_Figure.pdf) · [PNG](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/RET_Grid_Reuse_Figure.png) |
| Scalar experiments | [Offline Apple Silicon package](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/RET_ODE_Mac.zip) for ARM64 Python 3.12. Extract it and open `Run_ODE.command`. |
| Verification | [SHA-256 checksums](v3/SHA256SUMS.txt) · [Twelve primary comparisons](v3/primary.csv) · [Ten reuse comparisons](v3/reuse.csv) · [Image provenance](v3/example_sources.csv) |
| Original measurements | [expanded-v2](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/tag/expanded-v2) contains the raw outputs, input tables, scientific source and Linux wheels. |

## Original report and source

The [six-page report](project_Tianhao_Zhang.pdf) and its locked archives remain available. `RUNME.py` verifies the original raw study against [RELEASE_MANIFEST.json](RELEASE_MANIFEST.json). `reproduce_v3.py` verifies the seven-page revision. The launcher calls these tools and keeps local adaptations in [v3/local](v3/local) and the output directory. The published inputs, original source hashes and archived results stay unchanged.

The original scalar implementation is available at [50cd4e7](https://github.com/Yoyomakka/scientific-computing-project-2026/tree/50cd4e7c3bfa530b3786cf5601eaf71f6288eae2). Its `PACKAGE_MANIFEST.json` describes that historical commit.

## Optional cluster submission

Only use this mode to request the original two-GPU Slurm workflow and the subsequent CPU reuse jobs. On a Linux x86-64 submission host with a shared filesystem, replace all site-specific values. The example assumes two RTX 3080 Ti GPUs, CUDA 11.8, a GRES label of `3080ti`, and a shared Python 3.11.17 executable in addition to the Python 3.12 launcher.

```sh
python3.12 run.py cluster --submit --account YOUR_ACCOUNT --gpu-partition YOUR_GPU_PARTITION --cpu-partition YOUR_CPU_PARTITION --gpu-python /shared/bin/python3.11 --gres 3080ti
```

This installs the archived Linux wheels and submits jobs that consume the specified allocation. The original workflow includes fresh-environment replays and independent verification. Reuse jobs depend on successful completion of the main workflow. Inspect `runs/cluster/diffusion/evidence/submissions.json` and `runs/cluster/grid_reuse/submissions.json` for job IDs. Submission does not imply completion. No jobs are submitted without `cluster --submit`.
