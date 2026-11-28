# 从局部残差到终点精度：Scientific Computing 项目

作者：Tianhao Zhang，纽约大学。更新：2026-11-28。

公开仓库：https://github.com/Yoyomakka/scientific-computing-project-2026

本包以既有 AISTATS 扩散 ODE 测量作背景，自实现并检验 Euler–Heun 局部误差、pilot 估计的终点传播、完整成本及跨参数复用。代码、协议、数据、实际随机数值表、独立验证器、矢量图和报告源均已包含。

## 完整复现

从公开仓库克隆，使用 Python 3.12：
```bash
git clone https://github.com/Yoyomakka/scientific-computing-project-2026.git
cd scientific-computing-project-2026
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python RUNME.py --output reproduced_results
```

Windows 使用 .venv\Scripts\python。安装依赖需要网络，正式运行不需要网络、GPU、模型权重、HPC 账号或其他科研目录。建议将虚拟环境放在内部原生文件系统。

测试：Python 3.12.14、NumPy 2.5.5、SciPy 1.18.1、Matplotlib 3.11.2；Apple M6、16 GiB RAM、macOS 27.0.1 ARM64。完整数值与绘图一次约 14 秒，其他电脑及首次字体缓存可预留几分钟。这不是墙钟加速比测量。

入口执行两阶段 ODE、留出参数批次、GPU 统计和独立核验，重生成报告全部图表/表格、可移植 TeX 输入，并写 REPRODUCTION_CHECKS.json。重复运行覆盖指定输出；--skip-figures 仅供调试。

## 完整实际随机数表

新增 ODE、迁移无随机数。既有 bootstrap 读取 random_tables/bootstrap_indices.npz，含三项研究各全部 100,000 行索引，形状 (100000,12)、(100000,128)、(100000,128)，共 2,680 万个整数。

程序校验文件及数组 SHA-256 后直接读取，不仅保存 seed，也不在分析时生成抽样。CSV 仅展示前 20 行，全部数据在 NPZ。manifest 记录形状、哈希和制表种子。prepare_random_tables.py 是一次性制表/审计工具，保留原 PCG64 顺序，RUNME 不调用，也拒绝静默覆盖现有表。

## 设计、信息和成本边界

protocol.json 为原阶段协议；protocol_goal.json 在新结果前固定方程、参数、M、预算、主展示案例及留出规则。protocol_goal_freeze.json 为本地冻结哈希，不是公开预注册。diagnostic_common_grid.json 如实标记首次运行后新增的补充公共网格测量，未改变主终点或参数。

问题族：指数衰减；y'=(-1+b*t^2)y（b=3、6、9、12）；logistic（r=2、5、10），均有解析解。核心算法为本程序实现，SciPy 作参考。构造网格只接收 RHS/Jacobian/初值，无法读取精确解；解析解及真实传播只作测量/oracle。

主 M=32；全部敏感性、不利结果和不可行预算保留。同时报 RHS-only 和 RHS+Jacobian，将解析标量 Jacobian 定价为一次 RHS 是声明的模型，不是普适等价。实际回调分别计数。

迁移仅在 b=9 校准，冻结后测试 b=3、6、12；三个独立计费循环偏移批次使每个 K 的目标参数权重一致。重复确定性方程是重复使用，不是独立统计样本。平均改善和个体变差同时报告。

终点 oracle 针对绝对主项代理，不是符号抵消情况下的有限网格最优下界。保留 Heun 强基线；Euler 分析不作为 UniPC 定理。

## 输出、报告与讲稿

phase1 是原 ODE/GPU 统计，phase2 是新传播/非线性/迁移。报告图 1–6 依次对应 phase2/figures 中：
06_archived_gpu_contrasts、03_propagation_estimation、01_local_terminal_tradeoff、
02_full_cost、04_heldout_transfer、05_endpoint_prediction，均含矢量 PDF 和 PNG。

表 1–3 与正文数值来自 phase2/report_numbers.json 和 report/numbers.tex。所有目标/敏感性保留在 CSV，轨迹在三个 NPZ。补充图包含 RHS-only、符号变化、全部 GPU 差值及原阶段六组图。

终点误差为绝对值；局部误差从精确起点计算且不除步长。node_max_error 在各自节点测量；common_grid_max_error 用 1001 个统一时刻的线性插值，包含插值误差。

report/main.tex 为可编辑报告；PDF 在 output/pdf/project_Tianhao_Zhang.pdf。RUNME 会在输出/report 中生成带重新计算数值和图件的可移植源。另用常规 LaTeX 或 Tectonic 可重编译；数值/图件复现不要求 TeX。presentation 提供英文计时讲稿和中文准备说明。

公开网址统一读 publication.json，报告第一页显示上述真实公开仓库链接。

## GPU 范围

prior_gpu/manifest.json 记录来源和哈希。入口从归档逐案例数据复算 11 个调整后区间、六个均值和差值图；不重新生成图像、不运行图像指标网络、不提取原张量。原生成种子和面板仍在协议，RK4 局部参考与 UniPC-200 图像参考不合并。

此前 94.38 CUDA GPU 小时为整轮 rebuttal，不是本次课程新增用量。新实验全部 CPU 完成。计时/路径元数据与确定性数值哈希分开；固定本地环境检查字节/数组一致，同时独立核验解析容差，不承诺所有硬件的浮点位级一致。
