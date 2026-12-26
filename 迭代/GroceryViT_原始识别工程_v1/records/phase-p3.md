# P3 小规模真实训练验收

执行依据与 P0—P2 同一方案，SHA-256 未变。基线 c5dbfcd，训练代码 3e9dfd0，实际配置 [identity.json](../results/runs/p3-v2/identity.json)。仅用于 smoke。未读取正式测试图像，未使用测试标签做任何决策。复用 P1 审计清单完整性校验，按 train、val 过滤后抽样。

| 项目 | 结论 | 验收依据 |
|---|---|---|
| 真实分层子集 | 通过 | seed 42，每细类随机抽 train 2、val 1，再固定乱序。训练 162 张覆盖 81/43，验证 60 张覆盖 60/37。逐图 SHA-256 与父类映射核验 |
| M1—M4 在线训练和验证 | 通过 | 各 11 步 AdamW、4 批验证，尾批分别 2、12；所有批次有限，验证全模块 eval 且关闭梯度 |
| 参数及损失 | 通过 | 非零有限梯度，AdamW 步数一致，可训练张量逐个有变化。冻结参数及缓冲逐元素不变。用 log_softmax 与 NLL 独立复算 CE 及联合损失 |
| 缓存及在线对照 | 通过 | M1—M3 各另跑一轮缓存训练，逐批拼接对照，训练及验证 logits 最大绝对差均为 0；M3 读取 M2 两个缓存，M4 全程在线 |
| 保存、重载及续训 | 通过 | 每个模型独立保存纯权重与完整检查点，重建模型和优化器，恢复第 1 轮、最佳轮与细类 Accuracy、Python/NumPy/Torch CPU 随机状态；连续和重载分支各执行第 2 轮首批，第 12 步后模型和 AdamW 状态完全一致。分支不计入一轮结果 |
| 单图与批量 | 通过 | 重载后对 Mango_001.jpg 及首批 16 张真实 val 图前向，单图相对原批最大绝对差 ≤9.54e−7，整批差为 0。全验证集预测按 ID 对齐 |
| 指标及一致性 | 通过 | SciPy 从真实 logits 复算两级分布，scikit-learn 1.9.0 复算 8 组指标及矩阵，6 项相关 pytest 通过 |
| 性能及设计复核 | 通过 | [预算建议](p3/budget.md)，可安排正式训练，待另行启动 |
| 未通过 | 无遗留 | v1 启动错误已修复并由 v2 验证 |
| 调度器状态恢复 | 未执行（不适用） | 固定学习率，无调度器 |
| M5、P4、正式测试、阈值选择 | 未执行 | 阶段边界，未启动 |

## 实测

原始输入 [B,3,224,224]，特征 [B,512] 或 [B,192]，细 logits [B,81]，仅双头增加粗 logits [B,43]。M1—M4 冻结不变的状态张量数依次为 120、150、150、136。M4 最后一个 block 及末端 norm 共 14 个主干张量更新，另有 4 个头张量。[汇总](../results/runs/p3-v2/summary.json)保存逐参数最大改变量、模式计时、维度与缓存键。

| 模型 | 在线训练/验证 s | 在线训练批中位 ms | 缓存训练/验证 s | 缓存训练批中位 ms | 训练批末 RSS 最大值 在线/缓存 MiB | 权重/检查点 MB |
|---|---:|---:|---:|---:|---:|---:|
| M1 | 2.7795 / 0.9742 | 270.17 | 0.0890 / 0.0031 | 1.74 | 594 / 559 | 44.95 / 45.30 |
| M2 | 2.3681 / 0.8555 | 229.14 | 0.0189 / 0.0037 | 1.56 | 668 / 612 | 22.22 / 22.36 |
| M3 | 2.4787 / 0.8627 | 240.88 | 0.0380 / 0.0033 | 2.06 | 664 / 646 | 22.25 / 22.46 |
| M4 | 2.9270 / 0.8648 | 280.03 | — | — | 642 / — | 22.25 / 26.04 |

单进程 [运行计时](../results/runs/p3-v2/complete.json) 27.456 秒（入口内，含额外对照、恢复和文件操作，不含导入和独立预检），Windows peak_wset 762138624 字节。批末 RSS 受同进程内存复用与模型顺序影响，不能视为各模型独立峰值。在线秒数含加载、哈希、预处理和检查，缓存秒数不含建缓存。222 张图读图至特征提取 ResNet18 共 4.157 秒，53.41 张/s，文件合计 480130 字节；DeiT 共 3.278 秒，67.73 张/s，195970 字节。首次建缓存另有写盘和读回，原始时间见 summary。小样本单轮没有保证节时，重复多轮时可摊薄开销。

| 模型 | 训练/验证 loss | 细 Accuracy | 粗 Accuracy | 粗 Macro-F1 | 预测父类一致 |
|---|---:|---:|---:|---:|---:|
| M1 | 5.0750 / 4.3061 | 2/60 | 7/60 | 0.01433 | 15/60 |
| M2 | 4.9273 / 4.6403 | 0/60 | 9/60 | 0.04675 | 24/60 |
| M3 | 6.9759 / 6.5297 | 0/60 | 3/60 | 0.01448 | 5/60 |
| M4 | 6.9699 / 6.5129 | 0/60 | 3/60 | 0.01448 | 5/60 |

Accuracy 分母 60。Macro Precision、Recall、F1 分别对有真实支持的固定 60 细类、37 粗类取算术平均，单类零分母记 0。混淆矩阵按连续索引排列，行真列预测，保留 81×81 和 43×43 全尺寸，缺类预测仍计错。[缺类原始 ID](../results/runs/p3-v2/coverage.json)与各类支持数可查。单头粗预测来自按父类求和，双头来自粗头。父类一致指细预测的父类等于粗预测。细类低命中、预测不一致均原样保留，不用于推断优劣。均衡抽样改变类别频率，每个验证细类只有一张。

## 问题及归档

- [v1](p3/v1.log) 在训练前尝试读取 RGBTransform 未提供的 spec，终端中文路径有编码损坏。改为核对构建数据集所用 PreprocessSpec，启用 UTF-8 后改用新目录 [v2](p3/v2.log)。原目录未覆盖。
- P2 缓存未显式标注数据提交、子集、标签映射与架构变体。P3 格式 v2 将这些字段与权重、预处理、维度、设备、依赖版本共同入键，加载再核对样本顺序、标签、形状和有限值。M2/M3 共享键故意排除分类头。
- 新增 configs/p3_smoke.yaml、configs/p4_recommendation.yaml、scripts/p3_probe.py、scripts/p3_smoke.py、scripts/p3_review.py、src/metrics.py、src/smoke_data.py、src/smoke_train.py、src/smoke_verify.py、tests/test_p3.py。修改 src/feature_cache.py、README、归档索引。原始记录见 [probe](p3/probe.log)、[pytest](p3/pytest.log)、[指标复核](p3/review.log)。
- [运行目录](../results/runs/p3-v2/) 含 train.csv、val.csv 和 M1 至 M4 各自的 42 子目录。每个模型保留 config、epoch_log、逐批日志、metrics、两级混淆矩阵、predictions、single、resume、weights.pt、epoch1.pt。双头 logits 按细后粗拼接。文本结果纳入 Git；二进制与原数据沿用本地归档，见 [SHA-256 索引](artifact-sha256.csv)。复制仓库时须另带本地产物。
- 仅检验轮末断点及下一批确定性，未验证跨设备或轮中任意位置恢复。P4 仍需实现全量多轮调度与最佳检查点管理，禁止直接将此 smoke 入口当作正式训练器。

## 实际命令

在 GroceryViT 下使用项目虚拟环境。独立复算使用环境中已有的 SciPy 和 scikit-learn。复跑时指定新目录，保留已有结果。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
& $py -u -m scripts.p3_probe
& $py -u -m scripts.p3_smoke --output-dir results/runs/p3-v1
$env:PYTHONUTF8='1'
& $py -u -m scripts.p3_smoke --output-dir results/runs/p3-v2
& $py -m scripts.p3_review results/runs/p3-v2
& $py -m pytest -v tests/test_p3.py tests/test_classification.py
~~~
