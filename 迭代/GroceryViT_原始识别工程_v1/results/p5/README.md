# GroceryViT P5 数据索引

从仓库根目录使用 Python 读取。完整口径见 [预注册](../../configs/p5.md)，所有实际参数与权重摘要见 [锁定文件](../../configs/p5.lock.json)。[类别表](../audit/official-v2/labels.json) 按从零开始的 fine_idx、coarse_idx 排列。

## 逐样本数据

- test/manifest.csv 为官方顺序。每个模型和种子的同名文件按此行序对应。M4_42.npy 是 float32 原始 logits，列 0–80 为细类，M3/M4 另含列 81–123 的独立粗 logits。M1/M2/M5 只有 81 列。val 的原始 logits 复用 ../runs/p4-v1/模型/种子/predictions.csv。
- test 或 val 目录内，M4_42.npz 等包含 raw_fine、raw_coarse、scaled_fine、scaled_coarse 四个完整 float64 概率数组。单头的两个粗分布分别来自对应细分布求和，温度变化可能改变粗 argmax。
- M4_42.csv 等保存 sample_id、原图相对路径、真实索引、raw 和 scaled 的两级预测 f/c、最大概率 pf/pc、父类一致标志和 S0–S4 输出。*_type 取 fine、coarse、reject。*_fine、*_coarse 的 -1 表示该层未输出，细类输出附带官方父类。reject 表示“不确定，建议重新拍摄”。路径相对 ../GroceryStoreDataset-master/dataset（从仓库根目录起算）。
- M4_42_raw_fine.csv 等无表头矩阵的行列为真实和预测类别索引。每组每阶段分别提供细、粗矩阵。

~~~python
import numpy as np
import pandas as pd
from pathlib import Path

root = Path('results/p5/test')
run = root / 'M4_42'
rows = pd.read_csv(run.with_suffix('.csv'))
logits = np.load(run.with_suffix('.npy'))
with np.load(run.with_suffix('.npz')) as prob:
    assert np.array_equal(prob['scaled_fine'].argmax(1), rows.scaled_f)
assert rows.sample_id.equals(pd.read_csv(root/'manifest.csv').sample_id)
~~~

## 统计表与图表

- parameters.csv 的大写 T_f、T_c 为温度，小写 tf、tc 为决策阈值。met 表示验证约束是否达到。S0 不适用。search.csv 逐行列出验证候选，selected 标出使用项。每组含 1 个 S0、10 个 S1 和各 100 个 S2/S3/S4。
- classification、classes、calibration、strategies、curves 各有逐组表、_summary 三种子统计、_paired 同种子 M4−M5、_paired_summary 配对差统计。均值按种子等权，std 为样本标准差，count 为非空种子数。原始比例在 0 到 1 之间。空单元格表示不适用或分母为零。bins.csv 为可靠性图各箱的样本数、平均置信度和实际正确率。
- strategies 中 n_f、n_c、n_reject 为路由计数，correct_f、correct_c 分别是细类和仅粗类正确数。fine_acc、coarse_acc 以各自输出数为分母。correct_rate 为两种正确数之和除全部，error_rate 为错误数除全部，risk 为错误数除非拒识数。consistency 为路由前父类一致比例。
- curves 中 diagonal 同时改变两阈值，fixed_fine 固定每组锁定的细阈值只改变粗阈值。两者 S1 只变细阈值，S0 的 0 是无阈值占位符。每个点分别对三种子的覆盖率和风险求平均。S2/S3 在相同粗阈值下覆盖一致，回退比例可能不同。测试曲线只用于描述。
- [图源索引](figures/sources.csv) 列出每幅图对应表。可靠性图各箱按种子样本数合并，ECE 统计仍逐种子计算。混淆总图按模型累加 3 次预测，共 7455 次，来自同一批 2485 张图。
- cases/counts.csv 记录每组每类符合条件的总数，0 表示没有。cases/index.csv 按清单顺序选首例，配对差异保留双方记录。各类型可能共享图像，图像按 sample_id 去重，原始字节未重编码。高置信错误与细粗冲突按校准后路由前预测判定，不一定最终输出细类。
