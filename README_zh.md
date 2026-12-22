# 扩散采样的时间网格

**Tianhao Zhang · 纽约大学 · 2026 年 12 月**

**[下载实验 ZIP](https://github.com/Yoyomakka/scientific-computing-project-2026/archive/refs/heads/main.zip)** · [English](README.md)

## 在自己的电脑上重跑全部实验

解压后在 `scientific-computing-project-2026-main` 文件夹打开终端。安装好 **Python 3.12**（含 pip 和 venv）后，只需运行一条命令。

```sh
python3.12 run.py full
```

只需手动下载上面的 ZIP。首次启动时，程序自动创建独立环境，下载原始代码、输入数组和约 **19.6 GB 模型文件**，并按清单核对 SHA-256。需要能访问 GitHub、PyPI、Hugging Face 和 PyTorch 下载站。建议为全量模式预留约 **80 GB 磁盘空间**，运行 SDXL 建议有 **32 GB 或更多内存**。这些是规划建议。

主实验优先使用 PyTorch 检测到的一张本机 NVIDIA 显卡。没有可用 CUDA 时自动使用**本机 CPU**，Apple 芯片的 Mac 也走 CPU。无需申请计算账号。可加 `--device cpu` 强制用 CPU，或加 `--device cuda` 要求使用 CUDA。如果显存不足，请用 `--device cpu --output 新目录` 另起一轮。网格复用实验始终在 CPU 上运行。主实验有 93 万多次引导模型调用，纯 CPU 可能需要数周或更久。

| 目的 | 在解压目录运行 |
| --- | --- |
| 只看计划，不下载文件 | `python3.12 run.py full --plan` |
| 先用两个真实模型做短测试 | `python3.12 run.py full --smoke` |
| 同一设备上继续中断的全量实验 | `python3.12 run.py full --resume` |
| 只跑函数与标量 ODE 实验 | `python3.12 run.py ode` |
| 用已发布的测量值复算论文结果 | `python3.12 run.py quick` |
| 逐张复核归档图像和潜变量，再复算论文结果 | `python3.12 run.py raw` |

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

## 核对已发布结果并生成论文 PDF

不指定模式时默认执行 `quick`。程序自动下载并校验两个压缩包（约 269 MB），重跑 ODE，复核保存的网格复用终点，复算 12 组主实验和 10 组复用比较，核对两张表中 44 个数值并重绘中英文 SVG。查看 `runs/quick/CHECKS.json`。只跑函数实验时，核对记录位于 `runs/ode/ode/REFERENCE_COMPARISON.json`。

`raw` 自动创建两套数值环境，下载约 20 GB 归档，建议预留约 80 GB 空间。程序复核原始校准记录、960 个案例的 26,016 张 PNG 与对应潜变量、已保存的重放结果和模型清单，重算潜变量与 RGB 误差，汇总原有 LPIPS，再将重建的主表用于七页稿。查看 `runs/raw/raw/REPRODUCTION_VERIFIED.json` 和 `runs/raw/paper_check/CHECKS.json`。这两种核对模式都不重新推理。

在有 Arial、华文黑体和宋体的 Mac 上，给 `quick` 或 `raw` 加 `--pdf` 可编译四种论文 PDF。例如 `python3.12 run.py quick --pdf --output paper_check` 将 PDF 放入 `paper_check/paper/pdf/`。若 PATH 中有 Tectonic，`raw --pdf` 还会编译原始六页报告。重复核对时请选择新的输出目录。

### 实测范围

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

[原六页报告](project_Tianhao_Zhang.pdf)和 [expanded-v2 原始归档](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/tag/expanded-v2)保留不变。原始复核入口为 `RUNME.py`，七页稿复核入口为 `reproduce_v3.py`。本地适配代码在 [v3/local](v3/local)，新结果写入独立目录。

## 可选的集群提交方式

仅当需要原双卡流程和后续 CPU 复用作业时使用。需要有共享文件系统的 Linux x86-64 提交节点、Slurm、两张 RTX 3080 Ti、CUDA 11.8，以及 Python 3.12 和共享路径上的 Python 3.11.17。请将账号、分区、显卡资源名和解释器路径换成本校配置。

```sh
python3.12 run.py cluster --submit --account YOUR_ACCOUNT --gpu-partition YOUR_GPU_PARTITION --cpu-partition YOUR_CPU_PARTITION --gpu-python /shared/bin/python3.11 --gres 3080ti
```

程序会安装归档的 Linux 依赖并提交作业，消耗指定账号的计算额度。原始流程含独立环境重放和复核，网格复用作业在主流程成功结束后启动。可在 `runs/cluster/diffusion/evidence/submissions.json` 和 `runs/cluster/grid_reuse/submissions.json` 查看作业号。提交成功不代表实验已完成。只有显式指定 `cluster --submit` 才提交作业。
