# 航空发动机压气机叶片加工偏差的多变量关联模式识别与质量一致性评价

田孜乐、杨非特 · 清华大学《人工智能与质量管理》课程项目 · 2026 年秋季

**2026 年 12 月 12 日更新。** 已将连续偏差模式、沿叶高的空间比较和五截面回测纳入同一套实验。利用最近六处同项读数，留出平方误差相对训练均值下降 88.69%。连续隐去三处后，两端降幅仅为 41.65%。五截面峰值择优提高了实际峰值捕捉率，但其余 56 项的重构误差高于等距参照。现场复核制度仍需独立验证。

| 阅读入口 | 内容 |
|---|---|
| [研究报告](report/研究报告.md) | 已完成的工作、实验发现、分析推论及待验证问题，附逐项证据 |
| [扩展实验设计](report/扩展实验设计.md) | 联合密度计算、整截面遮蔽、同等成本的选点比较及高斯参照模拟 |
| [课堂展示 PDF](Project%20Slides%20-田孜乐、杨非特.pdf) | 新版题名，17 页主讲与 4 页答辩备查，16∶9 画幅 |
| [课堂答辩提要](report/课堂答辩提要.md) | 解释分组证据、复核候选、边界读数和推广条件，附对应页码与实验表 |
| [原摘要题名放映稿](report/课堂展示_原摘要题名.pdf) | 仅封面题名与新版不同，保留同一组实验结果和页码 |
| [模型与公差实验详表](report/模型与公差实验详表.md) · [跨指标回归对照](method_review/方法取舍与补充实验.md) | GMM、分组稳定性、原始公差及整类遮蔽实验 |
| [Overleaf 源码包](report/课堂展示_Overleaf.zip) | 可编辑的中文 Beamer 文稿、演讲提示与用到的矢量图 |
| [数据来源、字段与文献](docs/数据与文献.md) | 两个 DOI、原始文件、单位、公差和引用依据 |
| [原始文件校验清单](data/provenance/manifest.json) | V2 下载链接、字节数、本次下载计算的 SHA-256 |
| [实验参数](results/run_config.json) · [独立复核](results/verification.json) · [打包后重跑记录](results/reproduction_check.json) | 运行环境、随机种子、叶片级划分与复核结果 |

## 从原始文件重跑

完整复现包已含 V2 两份原件。以下为 Windows PowerShell 命令，在项目根目录执行。本次使用 64 位 CPython 3.13.13。其他系统将解释器路径换为虚拟环境的 `bin/python`。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 run.py
.\.venv\Scripts\python.exe -X utf8 verify.py
```

主程序先验原件 SHA-256，再产生长表、宽表、统计结果、模型表和图。计算无须联网。程序固定随机种子并限制数值库使用单线程。数表以 UTF-8 BOM 的 CSV 保存，图表输出 PNG 与矢量 PDF。中文绘图使用系统安装的微软雅黑、思源黑体或 Noto Sans CJK SC 等字体，可通过 `BLADE_PLOT_FONT` 指定已安装的字体族。没有中文字体时，可先用 `run.py --numbers-only` 完成全部数值实验，装好字体后用 `run.py --figures-only` 绘图。不同平台的字体和数值库可能带来图形外观或浮点末位差异。

如仅保留代码和清单，可恢复原件后重跑。下载脚本请求官方 V2 文件清单，按清单内的 SHA-256 核对文件。它也可检查已有文件。

```powershell
.\.venv\Scripts\python.exe -X utf8 src/fetch_data.py
```

## 结果定位

| 研究步骤 | 输出与复核方法 |
|---|---|
| 数据层级 | [长表](data/processed/measurements.csv)记录叶片、字段和 Excel 行列号。[宽表](data/processed/blades.csv)为按叶片编号对齐的 100 × 91 矩阵 |
| 单项统计与公差 | [截面统计](results/tables/section_profiles.csv)含均值、样本 SD、中位数、分位数和公差占用量。[触界记录](results/tables/limit_records.csv)可回到原单元格 |
| 空间相关 | [91 × 91 Pearson 矩阵](results/tables/correlation.csv)、[相邻截面](results/tables/adjacent_pairs.csv)及[根尖配对差](results/tables/root_tip_paired.csv) |
| PCA | [方差与置换参照](results/tables/pca_variance.csv)、[单位特征向量](results/tables/pca_coefficients.csv)、[相关载荷](results/tables/pca_correlation_loadings.csv)、[得分](results/tables/pca_scores.csv)、[字段保留方差](results/tables/pca_field_retention.csv) |
| GMM | [逐参数、逐种子结果](results/tables/gmm_candidate_fits.csv)、[同维度选择](results/tables/gmm_winners.csv)、[主模型参数](results/selected_parameters.json)、[强制多成分后验](results/tables/alternative_posteriors.csv)。两份 profiles 表为后验加权的原始量纲均值与标准差 |
| 模型验证 | [每折的训练选择与留出指标](results/tables/cv_folds.csv)、[逐片预测密度](results/tables/cv_predictions.csv)、[GMM 与 K-means 的子样本稳定性](results/tables/subsample_stability.csv) |
| 空间关联 | [连续变化的物理量](method_review/tables/direction_summary.csv)、[相同输入数量下的对照](method_review/tables/matched_inputs.csv)、[近处与远处](results/tables/spatial_features.csv)、[连续遮蔽](results/tables/spatial_summary.csv)、[H1 逐处移除](results/tables/root_gap_summary.csv) |
| 五截面设计 | [峰值与重构并列比较](results/tables/design_summary.csv)、[逐折组合](results/tables/design_folds.csv)、[逐片对照](results/tables/design_paired_blades.csv)、[全部候选](results/tables/design_candidates.csv) |
| 质量解释 | [全部字段的尾部公差占用率与排名稳定性](results/tables/tolerance_priority.csv)、[逐片 T²、SPE 和公差占用率](results/tables/blade_diagnostics.csv) |
| 缩放与维数 | [八种设置](results/tables/projection_summary.csv)、[按训练折和实际维数去重的 BIC 比较](results/tables/projection_unique_fits.csv)、[逐成分参数](results/tables/projection_components.csv)、[逐片同尺度对数密度](results/tables/projection_oof.csv) |
| 分组证据 | [实测值和校正尾概率](results/tables/gaussian_null_summary.csv)与[独立存放的模拟参照](results/tables/gaussian_null_simulations.csv) |
| 遮蔽实验 | [15 种估计的误差](results/tables/masked_summary.csv)、[逐字段结果](results/tables/masked_by_field.csv)、[每片原始测量与留出估计](results/tables/masked_predictions.csv) |
| 复核优先级 | [尾部分位数与删片敏感性](results/tables/tail_rank_sensitivity.csv)、[六种规则与三档截面数](results/tables/inspection_summary.csv)、[每折截面选择](results/tables/inspection_folds.csv)、[袋外对照](results/tables/inspection_oob_comparison.csv) |

`verify.py` 直接解析原始 XLSX 内的 XML，逐格核对长表与宽表，并用协方差特征分解复核 PCA。根据留出编号反推每折训练叶片，复算主实验 500 个得分。扩展核验用完整协方差矩阵重算 7,960 个对数密度，用精度矩阵复核 591,500 个条件估计，另以带截距回归核对全部 45,500 个相邻截面估计，并复核 19,710 条选点误差。上述数字包含同一叶片在不同重复、指标或模型下的多次计算。实测叶片始终为 100 片。

新版另在原始单位下复算 364,000 项近、远截面回归估计和 15,330 项 H1 估计，核查 70,785 条训练折候选组合记录和 7,665 次五截面留出评价。[跨指标复核](method_review/tables/audit.json)独立检查了两类六输入估计、岭回归和主成分变化量。

本轮已在相同环境下从空目录离线重跑，116 份数据处理结果、参数、数表、图件和验证输出逐字节一致。该比较不含手写报告及带编译时间的课堂 PDF。若需逐字节检查，在本地使用相同环境运行 `python src/package_project.py`，再执行 `python src/check_package.py`。后者从 ZIP 只提取输入文件到新目录，执行完整分析和独立核验，核对各项输出及 SHA-256，成功后写出 [重跑记录](results/reproduction_check.json)。最后再执行一次打包命令收录记录。跨平台复现优先参考数值核验，系统标识、中文字体和数值库可能影响文件哈希。

## 展示文件

[Beamer 源文稿](report/overleaf/main.tex)可以用 XeLaTeX 编译，也可以在本地用 Tectonic 编译。Overleaf 源码包可直接上传，选择 XeLaTeX 后编译 `main.tex`。各页讲述提示写在 `\note{}` 中。课堂用稿采用课程接受的 PDF 格式。在源文稿开头把单独一行的 `\originaltitlefalse` 换成 `\originaltitletrue` 即可按原摘要题名编译。已定摘要沿用原版，摘要提交记录和助教审核状态由项目组确认。

若同时更新两份放映稿，将原题名版本保存为 `report/课堂展示_原摘要题名.pdf`。需要重新打包时，运行 `python src/package_project.py --overleaf-only` 更新独立 Overleaf 包。把重新编译的课堂 PDF 保存为项目根目录下的 `Project Slides -田孜乐、杨非特.pdf` 后，运行 `python src/package_project.py` 生成完整课程 ZIP。

原始数据与本项目重排的数据及衍生图表采用 CC BY-SA 4.0。数据作者为 Limin Gao、Yue Dan、Haohao Wang、Ruiyu Li、Guang Yang。生成式人工智能参与资料核验、代码实现与执行、绘图及文稿起草。[数据 DOI](https://doi.org/10.57760/sciencedb.27122) · [论文 DOI](https://doi.org/10.1038/s41597-026-06846-8) · [许可](https://creativecommons.org/licenses/by-sa/4.0/)
