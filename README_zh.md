# 扩散采样的时间网格

**Tianhao Zhang · 纽约大学 · 2026 年 12 月**

[英文全文](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_EN.pdf) · [中文全文](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_ZH.pdf) · [中英对照](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_EN_ZH.pdf) · [18 页英文 PPT](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/NYU_Time_Grids_for_ODEs_EN.pptx) · [English](README.md)

## 七页论文与实验文件

- [论文完整包](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_New_Examples.zip)内含四种 PDF、两套 LaTeX、Typst 排版源文件、图表程序、逐例数据和示例图片。
- 可分别下载[英文全文 LaTeX](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_EN_Full_LaTeX.zip)、[英文段首字母版 LaTeX](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_EN_Initials_LaTeX.zip) 和[段首字母版 PDF](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/Time_Grids_EN_Initials.pdf)。LaTeX 工程可用 XeLaTeX 编译。
- 网格复用补充实验提供[代码及 576 条轨迹终点](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/RET_Grid_Reuse_Data.zip)、[实验报告](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/RET_Grid_Reuse_NYUSH.pdf)、[矢量图](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/RET_Grid_Reuse_Figure.pdf)和 [PNG](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/RET_Grid_Reuse_Figure.png)。
- [Mac 标量实验离线包](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/download/expanded-v3/RET_ODE_Mac.zip)适用于已安装 ARM64 Python 3.12 的 Apple Silicon 电脑。解压后双击 `Run_ODE.command`。
- [查看发布文件校验值](v3/SHA256SUMS.txt)或查阅[主实验 12 组比较](v3/primary.csv)、[复用实验 10 组比较](v3/reuse.csv)及[图像来源](v3/example_sources.csv)。

## 快速复现

在仓库根目录运行以下命令。需 Python 3.12、pip 和 venv。

```sh
python3.12 reproduce_v3.py
```

脚本下载并核验两个压缩包，创建临时环境，重新求解两阶段标量 ODE，从已发布的 960 个案例指标重算主实验区间，并用保存的 576 条轨迹终点复核网格复用结果。脚本同时核对两张表中的 44 个数值，重绘中英文矢量图。结果见 `reproduced_v3/CHECKS.json`。

只重跑函数实验可加 `--ode-only`。在具备 Arial、华文黑体和宋体的 Mac 上加 `--pdf` 可编译全部四种 PDF。再次运行时用 `--output 新目录名`。已下载论文包和复用包时，可用 `--artifacts 目录名` 指向两个 ZIP 所在目录。

补充分析采用原测试集中的 48 条提示词，两种模型共享相同提示词。每个模型比较两种网格和四个默认步数条件。较大的复用次数仅用于估算校准成本的分摊。主实验和补充实验分别进行多重比较校正。

## 原始数据复核与模型推理

[原六页报告](project_Tianhao_Zhang.pdf)及其 [expanded-v2 原始归档](https://github.com/Yoyomakka/scientific-computing-project-2026/releases/tag/expanded-v2)仍可使用。按照[原始数据复现步骤](README.md#rebuild-from-the-supplied-raw-outputs)建立两套独立环境并运行 `RUNME.py`，可逐张检查 26,016 张图片和对应潜变量。完成后可用以下命令将主实验的重建结果用于七页稿。

```sh
python3.12 reproduce_v3.py --raw-output reproduced_course --pdf --output paper_from_raw
```

快速复现和原始数据复核均使用已有模型输出。若需重新生成图片或重新测量 LPIPS，请使用[单独的 GPU 流程](README.md#regenerate-images-calibration-and-neural-metrics)，按指定模型版本下载权重并配置 Slurm。补充实验的 CPU 推理方法见复用包中的 README。
