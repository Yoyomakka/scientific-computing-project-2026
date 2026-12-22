# Time Grids for Diffusion Sampling

**Tianhao Zhang · New York University · December 2026**

[English paper](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_EN.pdf) · [中文论文](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_ZH.pdf) · [Bilingual PDF](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_EN_ZH.pdf) · [Slides](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/NYU_Time_Grids_for_ODEs_EN.pptx) · [中文复现说明](README_zh.md)

How should a solver spend a fixed number of calls? The seven-page paper studies local defects and endpoint propagation in scalar ODEs, then tests fixed time grids on 768 SD1.5 cases and 192 SDXL cases. At 15 calls, three of the twelve adjusted intervals favor propagation, four favor a comparator, and five include zero. These comparisons measure latent mean squared error against a 400-call reference from the same solver. They do not measure human preference.

## Downloads

| Material | Files |
| --- | --- |
| Seven-page paper | [Complete paper bundle](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_New_Examples.zip) with four PDFs, Typst, Python, example images, measured data and both LaTeX projects |
| English LaTeX | [Full text](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_EN_Full_LaTeX.zip) · [Paragraph initials only](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_EN_Initials_LaTeX.zip) · [Initials PDF](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_EN_Initials.pdf) |
| Grid reuse | [Code and 576 endpoints](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/RET_Grid_Reuse_Data.zip) · [Study report](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/RET_Grid_Reuse_NYUSH.pdf) · [Vector figure](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/RET_Grid_Reuse_Figure.pdf) · [PNG](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/RET_Grid_Reuse_Figure.png) |
| Scalar experiments | [Offline Apple Silicon package](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/RET_ODE_Mac.zip) for ARM64 Python 3.12. Extract it and open `Run_ODE.command`. |
| Verification | [SHA-256 checksums](v3/SHA256SUMS.txt) · [Twelve primary comparisons](v3/primary.csv) · [Ten reuse comparisons](v3/reuse.csv) · [Image provenance](v3/example_sources.csv) |
| Original measurements | [expanded-v2](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/tag/expanded-v2) contains the raw outputs, input tables, scientific source and Linux wheels. |

## Reproduce the seven-page study

From a fresh checkout, use Python 3.12 with pip and venv available.

```sh
python3.12 reproduce_v3.py
```

The script checks the two [expanded-v3 archives](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/tag/expanded-v3) it needs against the published hashes, creates a temporary environment and reruns both ODE stages. It rebuilds the grids, recomputes the 12 primary comparisons from released measurements, checks the 576 saved reuse endpoints against archived references, and recalculates the 10 reuse comparisons. It checks 44 printed table entries and generates English and Chinese SVGs. See `reproduced_v3/CHECKS.json` for the results.

| Option | Effect |
| --- | --- |
| `--ode-only` | Solve the ODEs and compare with the reference tables and arrays. Skip the paper and reuse downloads. |
| `--pdf` | Also compile all four editions into `paper/pdf` in the output directory. Tested on macOS with Arial, Heiti SC and Songti SC. |
| `--artifacts DIR` | Use a local directory containing the paper and reuse ZIPs. Missing files download automatically. |
| `--output DIR` | Use a new directory on each run. The default is `reproduced_v3`. |
| `--python PATH` | Supply an existing Python 3.12 environment with `requirements-scalar.lock` installed. PDF compilation also needs `v3/requirements-paper.txt`. |
| `--raw-output DIR` | Read the main paired table from a verified six-page raw rebuild, e.g. `python3.12 reproduce_v3.py --raw-output reproduced_course --pdf --output paper_from_raw`. |

The grid reuse study is a follow-up on an existing subset. The same 48 prompts are used for both models. Its 576 CPU trajectories cover two 15-call grids and four native budgets per model and prompt. Large reuse counts are cost scenarios. They do not increase the number of measured prompts. The [reuse archive](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/RET_Grid_Reuse_Data.zip) includes CPU Slurm scripts and instructions for new runs.

The quick check uses archived measurements and endpoints. To check every raw PNG and latent, use the original route below. Fresh model inference and LPIPS measurements require the separate GPU workflow and externally downloaded model weights.

## Original six-page course report

Read the [six-page report](project_Tianhao_Zhang.pdf). At 15 deployment calls, 3/12 adjusted primary intervals favor propagation, 4/12 favor its comparator, and 5/12 span zero. The historical shape has lower MSE in all four adjusted comparisons with propagation. After charging propagation's full construction cost, its mean MSE is lower than the native control in 0/4 comparisons. The report and supplied analysis retain these unfavorable results.

`RUNME.py` is the entry point for **the original six-page report**. It verifies and imports the source capsule and raw artifacts listed in `RELEASE_MANIFEST.json`, reruns both scalar phases, independently checks raw calibration interventions and the 200/400-reference latent/RGB losses, rebuilds every primary and secondary statistic, and regenerates report figures, numerical tables and TeX. Supply Tectonic to also compile the PDF.

Use the maintained `main` checkout for this entry point. Its interpreter-path correction preserves the selected virtual environments, including relative paths and paths with spaces. The 23 scientific archives under `expanded-v2` remain unchanged; the repository-root manifest binds the maintained wrapper's SHA-256.

## Rebuild from the supplied raw outputs

Use Python 3.12 and separate environments because the original scalar and diffusion plotting environments have different exact NumPy/Matplotlib versions. From a fresh clone:

```sh
python3.12 -m venv scalar_env
scalar_env/bin/python -m pip install -r requirements-scalar.lock
python3.12 -m venv report_env
report_env/bin/python -m pip install -r requirements-report.lock
python3.12 RUNME.py \
  --scalar-python scalar_env/bin/python \
  --analysis-python report_env/bin/python \
  --tex-engine /ABS/PATH/TO/tectonic \
  --output reproduced_course
```

The output path must be new. Downloaded ZIPs are retained in `downloaded_artifacts/`; imported sources and data are in `course_workspace/`. Existing ZIPs are reused only after checking their size and SHA-256. To reuse a separately downloaded, complete artifact directory, add `--artifacts /ABS/ARTIFACTS`. `--prepare-only` fetches and verifies the material without running numerical analysis. Raw outputs are large: consult the exact byte counts in the release manifest and allow space for the archives, imported data and clean reproduction copy.

The fast route reaggregates the supplied full-resolution LPIPS measurements. It independently recomputes all latent/RGB losses and statistics; it does **not** rerun the LPIPS network or generate new diffusion images. `REPRODUCTION_VERIFIED.json` records the actual verification scope, every non-identical floating statistic, and the comparisons to the original complete analysis. Scalar deterministic CSVs/arrays are checked against their supplied references. Neural statistics must agree within `rtol=1e-12, atol=1e-13`, with all qualitative conclusions unchanged.

The same entry point also checks every recorded worker model inventory and independently compares all 60 supplied fresh-replay raw groups and 56 method-metric records with the original artifacts. The capsule retains the 147-file clean-source copy, reconstructed byte for byte against the actual HPC preparation inventory, and the two actual replay metric outputs. These checks read existing results and perform no new GPU inference. Installation wheels are independently hashed when included with `--include-wheels`.

## Regenerate images, calibration and neural metrics

The GPU route starts from the published model revisions and actual input tables. After `RUNME.py --prepare-only --include-wheels`, follow `course_workspace/diffusion/README.md` and `README_zh.md`. `GET_MODEL_ASSETS.py` downloads the exact public model and metric files and verifies their SHA-256. An independent empty-cache acquisition of all 34 required files is recorded in the capsule. Model weights are fetched from their official sources rather than being redistributed in this release.

Use `PREPARE_REPLICA_PORTABLE.py` and `course_workspace/diffusion/README_PORTABLE.md` to make a new same-science Slurm copy with your account and absolute site paths. The portable entry point handles AppleDouble metadata on removable filesystems and preserves the original locked preparer. Then run `RUN_FULL_REPRODUCTION.py` there. The observed stack is Python 3.11.17, PyTorch 2.7.0+cu118, Diffusers 0.38.0 and RTX 3080 Ti GPUs, with four CPU threads per process; `requirements-gpu-observed.lock` contains all 70 exact dependencies. The released wheel assets support offline compute nodes. The GPU chain includes technical checks, calibration and grid locking, all 960 cases, all metrics, fresh-environment fixed-case replays, independent verification and packaging. Resource accounting includes failed attempts; the technical estimate and actual allocation must be distinguished. See the complete accounting evidence for measured time.

Actual float32 Gaussian tensors and actual bootstrap index arrays are included. Reproduction reads those arrays; seeds alone are not used as a substitute for input tables. Each inference trajectory checks that Torch CPU/CUDA RNG states remain unchanged. This is not a claim that Python/NumPy RNG state was empirically checked.

The native-grid arm uses the same explicit-coefficient UniPC adapter as the alternative grids. A one-ULP stock/adapted sigma conversion difference on the observed AVX512 host is documented; identical-coefficient transition checks and full-case GPU replays establish the tested boundary. Do not interpret the record as universal bit identity across arbitrary GPU or library versions.

## Source and history

Scientific source files and actual inputs are in the SHA-256 inventoried source capsule linked by `RELEASE_MANIFEST.json`; every generated raw archive is a release asset. The capsule separates `scalar/`, `diffusion/` and `course/` and includes the complete rendering source and verification tools. `SOURCE_MANIFEST.json` at the capsule root inventories those files. The maintained outer entry point is tracked separately at the repository root; `course/public_release/RUNME.py` inside the frozen capsule is the original release-builder template. Run the maintained root entry point for the virtual-environment correction. Private correspondence, proposal provenance and course-site downloads are excluded.

The original scalar implementation remains available at commit [`50cd4e7`](https://github.com/Yoyomakka/scientific-computing-project-2026/tree/50cd4e7c3bfa530b3786cf5601eaf71f6288eae2). Files retained at the repository root from that version are historical; its `PACKAGE_MANIFEST.json` describes that original commit. The current root `RUNME.py` and `RELEASE_MANIFEST.json` define the expanded reproduction route.
