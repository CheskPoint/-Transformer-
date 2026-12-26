# P4 正式训练验收与成果清单

**通过，15/15 组完成。** 对应工作区《GroceryViT_Codex_实验实施方案》和批准的 P4 完整方案。训练代码 eee8754。正式数据仅来自 P1 清单中的 train 与 val，未加载 test 图像、提取测试特征或选择阈值。止于 P4。

## 验收

| 项目 | 状态 | 证据 |
|---|---|---|
| 调度、M5 和缓存保护 | 通过 | [9 项测试](p4/unit.log)涵盖同分最早、配对顺序、解冻与缓存限制、联合损失、映射和统计 |
| 小规模集成 | 通过 | [5 模型各 2 轮](p4/integration.log)，真实 train/val 各 18 张。第一轮后主动返回并重建模型与优化器，从 last 开始第二轮，随后再次调用核验完成标记并跳过 |
| 正式队列 | 通过 | [执行事件](../results/runs/p4-v1/events.log)与[逐轮日志](p4/formal.log)。每组 2640 张训练、296 张验证、20 轮、每轮 165 次参数更新及 19 批验证，合计 49500 步，未提前停止 |
| 缓存 | 通过 | ResNet18 和 DeiT 各一份训练及验证缓存，三种子复用，M2/M3 共享。M4/M5 禁止使用整网缓存 |
| M4 与 M5 | 通过 | 三对初始主干与细头参数哈希、解冻清单一致。全模型同种子对应轮次顺序哈希相同，20 轮排列各异。两模型每轮检查最后一个 block 和最终 norm 的 14 个主干张量梯度、参数变化和其余冻结状态 |
| 最佳与末轮检查点 | 通过 | [30 份检查点复核](p4/checkpoints.log)，各组 last 3300 步，best 步数等于最佳轮次乘 165，15 份纯权重与 best 逐张量相同 |
| 验证预测与指标 | 通过 | [复算日志](p4/summary.log)。重载最佳模型预测，每组 296 行，共 4440 行。逐样本对齐 ID 和真值，从 logits 复算两级概率与预测，使用 sklearn 复算指标及 30 张混淆矩阵 |
| 失败重试 | 已实现，正式队列未触发 | 异常记录堆栈，等待 3 秒，最多额外重试 2 次，耗尽则退出。未注入故障。整进程退出后重新运行相同命令，自动跳过已核验组，从最近完整轮恢复，未完成轮重做 |
| 未通过项 | 无 | 正式队列一次完成，无重试或改参 |
| 测试集、分级阈值、P5 | 未执行 | 阶段边界 |

[正式计划](../results/runs/p4-v1/plan.json)记录超参数、数据与权重摘要。CPU 8 线程，workers 0，batch 16。AdamW 分类头 1e−3、微调主干 1e−5，weight decay 1e−4，双头粗 CE 权重 0.5。无增强、调度器或早停。训练排列由独立 Torch Generator 按 seed × 10000 + 轮次产生。每轮选择迄今最高验证细类 Accuracy，严格同分保留最早轮。每轮原子保存含历史、随机状态和 AdamW 的 last，再同步 best。M4/M5 按同一规则分别选轮，不强制同一轮。

## 验证结果

下表按 seed 42、43、44 的最佳检查点统计，百分数为均值 ± 样本标准差（分母 n−1）。Accuracy 包含全部 296 张。Macro 指标只平均有真实支持的 60 个细类、37 个粗类，单类零分母记 0，缺失的 21 个细类和 6 个粗类仍保留预测列。单头聚合父类概率，双头直接输出粗类。未校准或应用分级规则。

| 模型 | 最佳轮 42/43/44 | 细 Accuracy | 细 Macro-F1 | 粗 Accuracy | 粗 Macro-F1 |
|---|---|---:|---:|---:|---:|
| M1 | 15/11/8 | 66.89 ± 1.47 | 66.09 ± 1.52 | 78.38 ± 1.22 | 73.92 ± 2.04 |
| M2 | 20/13/15 | 70.83 ± 1.70 | 71.21 ± 2.09 | 83.33 ± 1.73 | 80.52 ± 3.05 |
| M3 | 20/13/15 | 70.83 ± 1.70 | 71.21 ± 2.09 | 81.31 ± 0.70 | 78.10 ± 1.22 |
| M4 | 15/8/18 | 73.20 ± 0.85 | 73.43 ± 0.70 | 83.45 ± 1.22 | 81.19 ± 1.16 |
| M5 | 14/8/18 | 72.30 ± 0.59 | 72.49 ± 0.24 | 84.57 ± 0.85 | 81.98 ± 1.30 |

- M2/M3 各配对的最佳细 logits 完全相同。冻结时辅助头没有更新共享主干。M1/M2 的预训练来源也有差异。
- M4 对 M5 的细 Accuracy 逐种子多命中 1、3、4 张，配对差 +0.90 ± 0.52 个百分点，细 Macro-F1 差 +0.94 ± 0.76 个百分点。粗 Accuracy 差 −1.13 ± 1.86 个百分点，粗输出机制也不同。仅三对种子，且同一验证集参与选轮，不能据此断言泛化增益或统计显著性。末轮训练准确率接近 100%，验证集仍有明显差距。
- [逐组表](../results/summary/p4-v1/runs.csv)、[均值及标准差](../results/summary/p4-v1/comparison.csv)含两级 Accuracy、Macro Precision/Recall/F1、一致率、参数量、耗时、权重与内存。[M4 减 M5](../results/summary/p4-v1/M4_minus_M5.csv)为原始比例差。表格 CSV 使用 0–1 数值。

## 资源和图表

队列从日志本机时间 20:55:38 到 22:35:19，约 99 分 42 秒，含全量提取、训练、验证、检查点和最佳模型导出，不含单元测试、集成验证及汇总。低于 P3 估算的 108 分钟。Windows 累计工作集峰值 915091456 字节（872.70 MiB），各轮另有批末 RSS 采样，未将累计峰值解释为独立模型峰值。正式产物 797 个文件约 1.284 GB，另有汇总 20 个文件与集成验证 91 个文件。

| 模型 | 每种子平均训练 s | 每种子平均验证 s | 一次性全量提取 s | 可训练参数 |
|---|---:|---:|---:|---:|
| M1 | 4.98 | 0.23 | 53.32 | 41553 |
| M2 | 5.37 | 0.30 | 43.84 | 15633 |
| M3 | 6.66 | 0.31 | 共享 M2 | 23932 |
| M4 | 874.07 | 85.31 | 在线 | 469180 |
| M5 | 873.11 | 84.74 | 在线 | 460881 |

上表累计每组 20 轮训练及验证循环，含数据加载与检查，另列冻结提取时间，不含保存与导出。效率图检查发现柱顶默认仅标注验证段，已调整为合计并复查，未更改实测数据。

- [训练与验证曲线](../results/summary/p4-v1/curves.png) 保留各 seed 原始轨迹与逐轮均值。双头损失含粗 CE，量纲与单头有差异。
- [验证性能](../results/summary/p4-v1/performance.png) 与 [CPU 效率](../results/summary/p4-v1/efficiency.png) 分别展示指标波动与计时，后者各面板独立纵轴。
- [细混淆矩阵](../results/summary/p4-v1/fine_confusion.png) 和 [粗混淆矩阵](../results/summary/p4-v1/coarse_confusion.png) 按行真列预测，颜色用平方根刻度。每模型累加三份验证计数共 888 次，来自同一组 296 张图。原始矩阵见各运行目录，汇总目录另有 10 份合计矩阵 CSV。

## 归档与复现

[验证数据交接索引](../results/summary/p4-v1/validation_index.csv)逐组列出文件夹、最佳轮次和 SHA-256。每组 predictions.csv 的 logits 前 81 项按 fine_idx 排序，M3/M4 后 43 项为独立粗 logits；单头没有粗 logits，按 [labels.json](../results/audit/official-v2/labels.json) 父类索引聚合细 softmax。coarse_probs 保存 43 维分布。完整逐样本数据对应每组最佳检查点，其余轮保留逐批及逐轮日志。

[运行目录](../results/runs/p4-v1/)按模型与种子组织，含 config、initial、epoch_log、每轮 train/val 批日志、updates、complete、metrics、predictions、混淆矩阵、best.pt、last.pt、weights.pt。缓存及权重按原项目规范保留本地，Git 保存代码、配置、文本、图表和 [SHA-256 清单](artifact-sha256.csv)。迁移项目时需另行复制本地二进制。运行记录附于 records/p4/。

新增 configs/p4.yaml、src/formal.py、scripts/p4_train.py、scripts/p4_summary.py、scripts/p4_plots.py、scripts/p4_checkpoints.py、tests/test_p4.py。扩展 src/models.py、src/feature_cache.py、src/smoke_data.py、src/smoke_train.py 并限定旧 P2/P3 入口仍只运行原四模型。沿用现有虚拟环境。复现实验需使用新输出目录，恢复现有进度则使用同一目录。以下命令在 GroceryViT 下执行。

~~~powershell
$env:PYTHONUTF8=1
$env:MPLCONFIGDIR=Join-Path $PWD '.matplotlib'
$py='.venv/Scripts/python.exe'
& $py -m pytest -v tests/test_p4.py tests/test_p3.py tests/test_classification.py
& $py -u -m scripts.p4_train --smoke --output-dir results/verification/p4-v1
& $py -u -m scripts.p4_train --output-dir results/runs/p4-v1
& $py -u -m scripts.p4_summary results/runs/p4-v1 results/summary/p4-v1
& $py -u -m scripts.p4_checkpoints results/runs/p4-v1 results/summary/p4-v1
~~~
