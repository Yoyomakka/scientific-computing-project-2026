# 扩散采样的时间网格

**Tianhao Zhang · 纽约大学 · 2026 年 12 月**

**[下载实验 ZIP](https://github.com/Yoyomakka/scientific-computing-project-2026/archive/refs/heads/main.zip)** · [English](README.md)

## 一键复现七页报告

本项目研究时间网格如何影响标量常微分方程与扩散采样的终点误差。默认命令根据 960 个配对案例和 576 条网格复用轨迹的测量结果，重建报告的**图 1 至图 10 和表 1、表 2**。

1. 克隆仓库或解压上方 ZIP，在含 `RUNME.py` 的根目录打开终端。
2. 使用带 pip 和 venv 的 **Python 3.12**。首次运行须能访问 GitHub 和 PyPI，无需显卡、模型权重、计算账号或 TeX。
3. 在仓库根目录执行下面这一条命令。

```sh
python3.12 RUNME.py
```

4. 看到 `Seven-page study checks passed.` 后，检查 `runs/quick/CHECKS.json` 中的 `"passed": true`。首次运行需要下载约 269 MB 的两个数据包并安装依赖，建议预留几分钟。重复运行可用 `python3.12 RUNME.py --output runs/repeat`，请指定尚不存在的目录，避免覆盖旧结果。

| `runs/quick/` 中的文件 | 论文对应内容 |
| --- | --- |
| `figures/fig01_*.pdf` 至 `figures/fig10_*.pdf` | 按图号导出的 10 张图。六张统计图为矢量 PDF。图 3、5、6、9 用 15 张原始模型输出配上矢量文字。 |
| `tables/table1_endpoint_errors.csv` | 第 2 页表 1，含等计算量一列 |
| `tables/table2_matched_budgets.csv` | 第 6 页表 2，含两种匹配预算下的调用次数 |
| `typeset-tables.csv` | 44 个数值各自的计算值、刊印值与一致性检查 |
| `paper/src/figures/primary.csv` 和 `paper/src/figures/reuse.csv` | 图 8 的 12 组主比较和图 10 的 10 组复用比较 |
| `CHECKS.json` | 文件名、表格核验、轨迹终点数与标量数组对比 |

### 数据来源与运行环境

默认 `quick` 模式重新求解两阶段标量 ODE，从校准数据重新拟合网格，用 26,016 行已发布方法记录复算统计量，校验 15 张示例图片的哈希，从保存的 576 个复用终点重新计算误差，并生成图表。此过程直接使用已测得的模型输出。要从原始图像和潜变量复核损失，可用 `raw`。要重新运行模型推理，可用 `full`。

- **数据。** [公开发布页](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/tag/expanded-v3)提供 `Time_Grids_New_Examples.zip`（校准数据、逐例记录、绘图源码和示例图像）及 `RET_Grid_Reuse_Data.zip`（网格定义、终点数组和分析代码）。解压前自动核对 [SHA-256](v3/SHA256SUMS.txt)。主实验使用 COCO 2017 验证集提示词、SD1.5 和 SDXL。模型版本与求解器设置可查看结果目录下的 `paper/src/data/settings.json`。
- **随机性。** 输入数组和提示词自助抽样索引均已固定。复用实验使用 NumPy 种子 `20261220`，按组分层进行 100,000 次配对重采样。标量计算使用仓库中的参考输入和[固定随机表](random_tables)。
- **默认依赖。** 程序创建临时环境并自动安装 [requirements.txt](requirements.txt)，含 NumPy 2.5.5、SciPy 1.18.1、Matplotlib 3.11.2 和 Typst 0.15.2。请保留 Python 断言。复核环境为 macOS 27.0.1、Apple Silicon、16 GB 内存、Python 3.12.14。其他系统的替代字体可能使标签外观略有不同。
- **原始测量。** 主实验使用 Linux x86-64、Python 3.11.17、RTX 3080 Ti、CUDA 11.8、PyTorch 2.7.0+cu118 和 Diffusers 0.38.0。复用实验在 CPU 上进行单精度运算，步间保留半精度，参照原始 GPU 运行 400 次的终点。
- **其他模式。** [原始数据复核](requirements-report.lock)、[可选论文编译](v3/requirements-paper.txt)和[本机模型推理](v3/requirements-local.txt)分别使用独立的依赖清单。启动程序自动选择版本。原有 `run.py` 命令仍可用。

## 其他核验方式

只跑标量实验时，执行 `python3.12 RUNME.py ode`，结果见 `runs/ode/ode/REFERENCE_COMPARISON.json`。

`python3.12 RUNME.py raw` 自动创建两套数值环境，下载约 20 GB 归档，建议预留约 80 GB 空间。程序复核原始校准记录、960 个案例的 26,016 张 PNG 与对应潜变量、已保存的重放结果和模型清单，重算潜变量与 RGB 误差，汇总原有 LPIPS，再将重建的主表用于七页稿。查看 `runs/raw/raw/REPRODUCTION_VERIFIED.json` 和 `runs/raw/paper_check/CHECKS.json`。这两种核对模式都不重新推理。

在有 Arial、华文黑体和宋体的 Mac 上，给 `quick` 或 `raw` 加 `--pdf` 可编译四种论文 PDF。例如 `python3.12 RUNME.py quick --pdf --output paper_check` 将 PDF 放入 `paper_check/paper/pdf/`。若 PATH 中有 Tectonic，`raw --pdf` 还会编译原始六页报告。重复核对时请选择新的输出目录。

## 可选的本机全量推理

如需对全部案例重新进行模型推理，在同一目录执行以下命令。

```sh
python3.12 RUNME.py full
```

首次启动时，程序自动创建独立环境，下载原始代码、输入数组和约 **19.6 GB 模型文件**，并按清单核对 SHA-256。需要能访问 GitHub、PyPI、Hugging Face 和 PyTorch 下载站。建议为全量模式预留约 **80 GB 磁盘空间**，运行 SDXL 建议有 **32 GB 或更多内存**。这些是规划建议。

主实验优先使用 PyTorch 检测到的一张本机 NVIDIA 显卡。没有可用 CUDA 时自动使用**本机 CPU**，Apple 芯片的 Mac 也走 CPU。无需申请计算账号。可加 `--device cpu` 强制用 CPU，或加 `--device cuda` 要求使用 CUDA。如果显存不足，请用 `--device cpu --output 新目录` 另起一轮。网格复用实验始终在 CPU 上运行。主实验有 93 万多次引导模型调用，纯 CPU 可能需要数周或更久。

| 目的 | 在解压目录运行 |
| --- | --- |
| 只看计划，不下载文件 | `python3.12 RUNME.py full --plan` |
| 先用两个真实模型做短测试 | `python3.12 RUNME.py full --smoke` |
| 同一设备上继续中断的全量实验 | `python3.12 RUNME.py full --resume` |
| 只跑函数与标量 ODE 实验 | `python3.12 RUNME.py ode` |
| 用已发布的测量值复算论文结果 | `python3.12 RUNME.py quick` |
| 逐张复核归档图像和潜变量，再复算论文结果 | `python3.12 RUNME.py raw` |

短测试同样需要完整模型权重，之后全量运行会复用缓存。两个模型各取一个技术测试输入，运行 5 步，再重放最后 2 步，解码 PNG 并检查图像与自身的 LPIPS 距离。记录在 `runs/smoke/diffusion/smoke/{sd15,sdxl}/check.json`。测试样本不计入主实验。要开始正式实验，另外运行上面的 `full` 命令。

**先估算自己电脑上的耗时。** 在每个模型的短测试目录中打开最新的 `calls-*.csv`。用最后一行与第一行的 `unix_time` 之差除以 6，得到平均每步秒数，分别记作 `s15` 和 `sXL`。仅去噪计算的粗略天数为 `(658747 × s15 + 273723 × sXL) / 86400`。这个估算按技术检查、校准和测试的计划调用数计算，尚未扣除相同轨迹的合并，也不含解码、LPIPS、重试和复用实验额外的 9,984 次 CPU 调用。内存紧张时，短测估计的波动较大。

**查看进度。** 全量运行时，`runs/full/diffusion/evidence/local/calls.jsonl` 记录每次计算的启动和完成情况。在 `runs/full/diffusion/results/` 下找到当前计算目录中的 `calls.csv`，可以查看已完成的模型调用。文件按批写入，首次计算时可能暂时为空。内存紧张的 Mac 上，单次 SDXL 调用就可能超过一分钟。

### 全量模式做哪些计算

1. 重新求解两阶段标量 ODE，核对参考表和数组。
2. 读取公开的提示词、初始高斯张量和自助抽样索引。执行技术检查和 128 个校准案例，拟合并锁定网格。
3. 重新生成 SD1.5 的 768 个案例和 SDXL 的 192 个案例，含 400 次调用的参考解。重新测量潜变量误差、RGB 误差和 LPIPS，验证 26,016 行方法记录，重绘主实验图表。
4. 在两种模型上复用同一批 48 条提示词，每个模型和提示词计算 6 种条件，共重新求解 576 条 CPU 轨迹。更大的复用次数只用于分摊校准成本，未增加实测样本。

完成后检查 `runs/full/FULL_RESULTS.json` 中的 `"passed": true`。主实验表、图和复用比较分别在 `runs/full/diffusion/results/paired.csv`、`runs/full/diffusion/figures/` 和 `runs/full/grid_reuse/contrasts.csv`。通过表示本次结果完整且内部核验通过。CPU 使用经过半精度舍入的 U-Net 权重做单精度运算，求解器步间保留半精度。硬件、精度和算子不同，轨迹、网格与统计量可能变化。单机流程不做原实验的跨显卡重放，也不会把新结果写进论文原表。

默认缓存为 `downloads/`。可用 `--cache 目录` 改位置，或用 `--models-dir 目录` 指向本程序的模型缓存。模型文件支持断点续传。恢复时保留原代码、设备和路径，加上 `--resume`。程序核验已完成的轨迹，中途停止的单条轨迹从头算。需要独立重复时用 `--output 新目录`。请避免多个进程同时写同一个缓存或结果目录。

### 实测范围

在上述 Mac 上从干净克隆运行 `python3.12 RUNME.py`，使用空下载目录并关闭 pip 缓存，耗时 45 秒。两张表的 44 个数值在报告精度下全部吻合，标量实验的 14 个 CSV 逐字节相同，7,758 个数组完全相同。实际时间取决于硬件与网速。

在 Apple 芯片的 Mac 上，`full --smoke` 用 CPU 实际生成了 512×512 的 SD1.5 图片和 1024×1024 的 SDXL 图片各一张。缓存好模型和环境后，短测试用时 11 分 39 秒。两个模型的重放结果均完全一致，图片与自身的 LPIPS 距离均为 0。另用 56 条已归档的方法记录重测 LPIPS，与原显卡测量值的最大差异小于 8.95 × 10⁻⁸。

这台 16 GB Mac 上，每种模型各测了 6 个调用间隔，SD1.5 平均每步约 3.0 秒，SDXL 约 61.3 秒。代入上面的公式，仅去噪计算就约需 220 天。这是受内存交换影响的短测外推，全量生成没有在这台电脑上跑完。

使用已缓存的压缩包，`raw --pdf` 耗时 14 分 11 秒。重算的 57,408 个误差值与原值的最大差异小于 4.45 × 10⁻¹⁶，四份 PDF 共 35 页按 144 dpi 渲染后与发布版逐页一致。[本地核验记录](v3/LOCAL_CHECKS.json)覆盖全部归档数据和两个模型的短测试。单卡路径尚未做过完整实测。

## 七页论文与实验文件

[英文全文](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_EN.pdf) · [中文全文](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_ZH.pdf) · [中英对照](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_EN_ZH.pdf) · [18 页英文 PPT](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/NYU_Time_Grids_for_ODEs_EN.pptx)

- [论文完整包](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_New_Examples.zip)内含四种 PDF、两套 LaTeX、Typst 排版源文件、图表程序、逐例数据和示例图片。
- 可分别下载[英文全文 LaTeX](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_EN_Full_LaTeX.zip)、[英文段首字母版 LaTeX](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_EN_Initials_LaTeX.zip) 和[段首字母版 PDF](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_EN_Initials.pdf)。LaTeX 工程可用 XeLaTeX 编译。
- 网格复用补充实验提供[代码及 576 条轨迹终点](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/RET_Grid_Reuse_Data.zip)、[实验报告](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/RET_Grid_Reuse_NYUSH.pdf)、[矢量图](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/RET_Grid_Reuse_Figure.pdf)和 [PNG](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/RET_Grid_Reuse_Figure.png)。
- [Mac 标量实验离线包](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/RET_ODE_Mac.zip)适用于已安装 ARM64 Python 3.12 的 Apple Silicon 电脑。解压后双击 `Run_ODE.command`。
- [查看发布文件校验值](v3/SHA256SUMS.txt)或查阅[主实验 12 组比较](v3/primary.csv)、[复用实验 10 组比较](v3/reuse.csv)及[图像来源](v3/example_sources.csv)。

[原六页报告](project_Tianhao_Zhang.pdf)和 [expanded-v2 原始归档](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/tag/expanded-v2)保留不变。当前 [RUNME.py](RUNME.py) 默认复现七页报告。旧脚本逐字节保留为 [archive_v2.py](archive_v2.py)，由原始数据复核流程调用，仍与[原始发布清单](RELEASE_MANIFEST.json)匹配。本地适配代码在 [v3/local](v3/local)，新结果写入独立目录。

## 可选的集群提交方式

仅当需要原双卡流程和后续 CPU 复用作业时使用。需要有共享文件系统的 Linux x86-64 提交节点、Slurm、两张 RTX 3080 Ti、CUDA 11.8，以及 Python 3.12 和共享路径上的 Python 3.11.17。请将账号、分区、显卡资源名和解释器路径换成本校配置。

```sh
python3.12 RUNME.py cluster --submit --account YOUR_ACCOUNT --gpu-partition YOUR_GPU_PARTITION --cpu-partition YOUR_CPU_PARTITION --gpu-python /shared/bin/python3.11 --gres 3080ti
```

程序会安装归档的 Linux 依赖并提交作业，消耗指定账号的计算额度。原始流程含独立环境重放和复核，网格复用作业在主流程成功结束后启动。可在 `runs/cluster/diffusion/evidence/submissions.json` 和 `runs/cluster/grid_reuse/submissions.json` 查看作业号。提交成功不代表实验已完成。只有显式指定 `cluster --submit` 才提交作业。
