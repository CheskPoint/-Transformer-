# GroceryViT P6 数据字典

所有路径以 GroceryViT 为起点。配置见 [P6](../../configs/p6.json) 与 [P5 锁](../../configs/p5.lock.json)。模型顺序 M1–M5，种子 42、43、44。所有测试按 P5 官方顺序，在每个条件下对相同的 2485 张图评价。通用索引为 condition、model、seed、sample_id。图像的真实标签及类别索引见 [P1 类表](../audit/official-v2/labels.json)。

## 图像条件与分块

- [manifest.csv](manifest.csv) 记录七条件下的路径、标签、原始 SHA-256、归一化前张量 SHA-256 和实际扰动参数。张量按 RGB、CHW、float32、小端连续字节计算摘要。图像 EXIF 校正、转 RGB、双线性抗锯齿直接缩放 224×224，缩放至 [0,1] 后单独施加一种扰动，再执行 P5 的通道标准化。
- Clean 不再执行分类。亮度按通道乘 0.6 或 1.4 后截断。高斯模糊使用反射填充和 2 ceil(3σ)+1 边长，σ=1、2 分别对应 7 和 13。遮挡将正方形内部 RGB 置零，边长分别为 71 和 112 像素，实际面积 5041/50176 和 12544/50176。以字符串 2026:sample_id 的 SHA-256 前两个大端无符号 64 位整数分别对 225−边长取余，得到左上角 x、y，区间左闭右开。两面积使用同一哈希但允许位置不同，不保证嵌套。
- chunks/条件/起始行.npz 为原子写入的推理分块。起始行从 0 计，每块至多 128 张。ids 与 hashes 对应标识和张量摘要，signature 为配置和前向程序摘要拼接。以 M4_42 等为键保存 float32 logits，前 81 列细类，M3/M4 另有 43 列独立粗 logits。M1/M2/M5 粗概率从对应细概率按父类聚合。
- predictions/条件/模型_种子.csv 逐样本列出原始及校准预测和最大概率、父类一致性、各策略路由与最终类别。未输出索引记 -1，reject 表示“不确定，建议重新拍摄”。同名 npz 键为 raw_fine、raw_coarse、scaled_fine、scaled_coarse。Clean 的 csv、npy、npz 均在 [P5 测试目录](../p5/test)，无需复制。

~~~python
from scripts.p6_metrics import read_chunks, records
import pandas as pd
import numpy as np

condition = 'Blur-Strong'
name = 'M4_42'
chunks = read_chunks(condition)
frame = pd.read_csv(records(condition,name))
assert chunks['ids'].tolist() == frame.sample_id.tolist()
assert np.array_equal(chunks[name][:,:81].argmax(1),frame.raw_f)
~~~

## 结果表

- classification、classes 分别为校准前完整类别集上的模型和类别统计。81/43 类均有真实支持，单类无预测时精确率计零。每类 recall 为该真类的命中率。所有 *_drop_pp 是同一模型、种子、层级和类别的 Clean 减当前条件，乘 100，负数表示该条件更高。原始率为 0–1。
- strategies 复用 P5 S0–S4。n_f、n_c、n_reject、correct_f、correct_c 为各路支持数和分层正确数。fine_acc、coarse_acc 仅除对应路由数。correct_rate 和 error_rate 分别为正确与错误输出除全部，risk 为已输出错误率。coverage 是两种已输出比例之和。consistency 在路由前计算，条件指标零分母留空。粗回退命中不计入细命中。
- changes 按层级记录从原始到当前的 lost、gained、retained、both_wrong。transitions 的 avoided 为 S0 细预测错误、S4 仅粗输出且正确。fine_lost 是原来细正确现在细错，分解为 lost_rescued 正确粗回退、lost_rejected 拒识、lost_wrong_output 仍输出错误。high_conf_wrong 是校准细概率至少 0.95 的错误细预测。可通过 sample_id 连接两份逐样本 CSV 定位。
- confusions 按真实类→预测类列出非零错误计数，top10 按模型及条件累加三种子，同数时依真实和预测名称排序。7455 次预测来自相同的 2485 张图。_summary 对三种子等权计算 mean、样本 std 和有效 count。_paired 为相同种子 M4 减 M5，差值保留各字段原单位。
- speed/efficiency.csv 逐组列出参数、磁盘字节、训练及推理时延。speed/M*_*.csv 按次记录，含预热标志。speed/summary.csv 中 *_mean 是三组均值，训练总秒数使用 train_s_sum，参数、峰值和延迟只看均值与标准差，不累加。speed/extraction.csv 每个冻结主干只记一次，M4/M5 在线提取包含在 P4 训练循环。P4 invocation_s 包括训练、验证及保存等附加开销。max_batch_rss_mib 来自 P4，peak_wset_mib 为 P6 独立计时进程的 Windows 峰值工作集，含解释器和库。
- [案例证据](cases/evidence.csv) 同时给出主展示模型与同种子 M4、M5 记录，primary 指示图中主展示项。original 为原图副本，preview 为实际张量四舍五入到 8 位的展示图。原始浮点数据由配置和原图重建，图像展示不参与推理。图表数据见 [来源索引](figures/sources.csv)。
