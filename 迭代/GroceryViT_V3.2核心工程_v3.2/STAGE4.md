# GroceryViT V3.2 第四阶段记录

## P0 结论

只使用官方 train 2640 张、val 296 张。上次中断前已有完整 P0，本次加载 18 个头，逐个核验源权重、配置、标签顺序和三种温度的预测，54 组均与存档相符。原 P0 新训 Projection 与 Projection-Sibling 的 43/44、ArcFace 的 42/43/44，共 7 次，用时 38.90 秒，主干 0 次，旧嵌入 9,019,392 字节。其余 11 个直接复用。Seed42 的 ArcFace 属于已完成的三种子实验。各次验证使用同一批图片，不能合并成 888 个独立样本。

|模型|Raw Top-1|Fixed Top-1|Grid Top-1 ± 样本标准差|Grid ECE|NLL|Brier|FCC|Wrong Rate|293 张策略风险|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Linear|84.12|84.57|84.57 ± 0.70|8.46|0.587|0.266|33.11|4.84|4.89|
|Cosine|84.57|84.91|84.68 ± 0.52|8.18|0.585|0.261|34.01|5.18|5.23|
|Sibling|84.80|85.02|84.91 ± 0.70|7.69|0.585|0.260|34.01|5.18|5.23|
|Projection|84.46|84.23|84.23 ± 0.70|4.97|0.532|0.240|35.47|4.62|4.66|
|Projection-Sibling|85.14|84.91|85.02 ± 0.52|4.78|0.507|0.236|35.59|4.28|4.32|
|ArcFace|84.46|84.91|84.91 ± 1.09|7.79|0.587|0.260|34.46|5.52|5.57|

除 NLL、Brier 外上表均为百分数。后六列为 Grid。策略沿用 base，所有行覆盖 293/296（98.99%）。Wrong Rate 以总样本数为分母，293 张策略风险以接受数为分母。FCC 沿用 fine_correct_coverage。Utility2 不可行的行保留原始标记，不能解释为零风险。Grid 在 val 上重选温度及策略，只作开发集比较。

|Grid|细 Top-3 %|细 Macro-F1 %（出现类）|多子类 %|同父错/跨父错均值|Melon %|Yoghurt %|其他 %|可训参数|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Linear|96.62|84.33|77.84|30.67/15.00|50|43.33|90.49|62289|
|Cosine|96.51|84.19|78.63|29.33/16.00|50|45|90.49|62208|
|Sibling|96.73|84.44|79.02|28.67/16.00|50|46.67|90.63|62208|
|Projection|96.73|83.78|77.65|30.00/16.67|48.33|50|89.71|457984|
|Projection-Sibling|97.30|84.61|79.02|27.67/16.67|50|46.67|90.76|457984|
|ArcFace|96.85|84.57|78.63|29.33/15.33|50|45|90.76|124416|

粗类 Top-1 95.27%、Top-3 99.32%、出现类 Macro-F1 94.29%。完整逐种子表见 runs32/Stage4_Check/verified.csv，含两种 Macro-F1、校准、同覆盖率细类风险、Singleton、Utility2、F42 旧阈值、配对统计、耗时及来源目录。各文件夹按 raw/fixed/grid 保存预测、变更、混淆矩阵、父类明细和风险曲线。P0 均值见 runs32/Stage4_Low/means.csv，显著性判断只读逐种子的 p 和区间。

- Projection-Sibling 保留为校准和选择性输出候选。相对 Sibling 的 Grid 新增正确/新增错误依次为 3/5、6/7、8/4，精确 McNemar p 为 0.727、1.000、0.388。Top-1 平均仅高 0.11 pp。Grid Wrong Rate 三次均降低，Fixed 均值却从 4.50% 到 4.62%，不能外推到锁温部署。
- Projection 保留为校准对照。ArcFace 用 K=2 的最大余弦，训练时只对目标角加 0.1 弧度，scale=32。相对 Cosine 的 Grid 净正确数为 −1、+3、0，波动大且策略错误率更高，暂不进入主线。

## 局部特征及专家

F42 冻结，原始 resize 518×518。网格按输入和 patch 尺寸动态计算，排除前缀，本机 37×37×384。一次 forward_features 同存 CLS、CLS+Mean 和两种自适应平均池化，另存 FP16 原始空间 Token。训练仅按索引读取内存映射分片。每片 SHA256，缓存键锁定权重、原缓存、manifest、划分、网格、精度及尺寸。输入改变时须单独重算粗类并评估，当前训练入口拒绝不同 aspect 及不完整划分。

区域局部向量用 LayerNorm → 256 → GELU → 384，拼接 CLS 后统一为 768。SingleAttention 用线性打分，MultiQuery4 复用 4 头注意力，每头 A=softmax(QKᵀ/√dₖ)，局部为 AV，4 个查询输出拼接降维。共用 LayerNorm、256 维残差投影、GELU、Dropout 0.1、归一化和余弦头。参数预算不同，分类头输入和损失相同。Mean/Region2/Region3/Single/MQ4 输入为 768/1920/3840/CLS+Patch/CLS+Patch，可训参数依次 459520、954752、1450112、459904、1642624。

沿用层次 NLL + 0.5 全类 CE。MQ4-Sibling 另加 0.25 倍同父最难负类 hinge，margin 0.2。P4 分别在 Mean 上改为 Dropout 0.3、辅助 CE 平滑 0.05、AdamW decay 0.01 或在投影后按 Beta(0.2,0.2) 同步混合嵌入与标签。基准 batch 16、最多 30 轮、耐心 5。未组合正则项。

专家只对所属训练子集拟合线性层，冻结局部表示，分别 3076 和 4614 参数。每个专家只训一次，共用到四种模式与三个 α。对每个父类的条件分布分别计算 r′=(1−α)r_base+αr_expert，p′=q_F42·r′。α∈{0.25,0.5,1}。双专家不确定性模式在原始父类内前两名差≤0.2 时才调用该专家，无真实父类输入。温度作用于两套细 logits 后再混合。相同温度下未触发样本和其他父类保持原分布，Grid 重新选温可能改变其他父类条件概率。粗类按相同粗温核验，聚合误差容限 1e−10。全量验证使用所有 296 张。

## 数据审核与资源

见 runs32/Stage4_Review 下 counts.json、images.csv 和 review.jpg。甜瓜 train/val 为 154/20，酸奶 181/20。375 张文件的哈希、目录标签和父类映射通过核查。缩略图按行展示每类前两张训练样本及验证样本，未逐张人工确认全部训练标签。甜瓜中多个品种同框，网纹、条纹、色温及手持距离变化明显。酸奶可见相似黄盒、蓝盖，货架背景、手部遮挡及俯视会隐藏口味文字和图案。54、55 类各有 26、42 张训练图，验证为 0，不能据此评判这两类泛化。甜瓜长短边比均值 1.021、最大 1.333，酸奶全部 1，当前不优先改缩放。

8 张真实样本 CPU 四线程，单图前向 8 次共 5.255 秒，进程峰值 654 MiB，分片 8,646,201 字节。恢复和跨目录复用均为零新增前向。F42 嵌入最大差 0，FP16 Token 最大绝对差 0.00754，逐值 rtol=0.0006、atol=0.0001 通过。重池化 Mean/2×2/3×3 最大差依次为 0.0000705、0.000153、0.000289。全量约 2.96 GiB，复用后剩 2928 次前向，按样本外推约 32 分钟，不含额外 I/O 及启动。batch 16 的 FP32 Patch 约 32 MiB，另有激活、梯度和映射页，未实测全量训练峰值及耗时。

未运行真实全量 P1–P4，不能报告局部头、专家或正则化的真实精度。未启用两视图、Letterbox、OCR、SupCon、LoRA、EMA 或解冻。独立域尚无新数据，未拟合目标域温度或评估未知类。

## 文件和命令

续接文件 stage4_low.py、src/stage3.py、src/spatial.py、tests/test_stage4.py、configs/stage4/S4-ArcFace.json。新增 stage4.py、stage4_domain.py、src/local_pool.py、src/local_stage.py 和 configs/stage4 其余独立配置。src/risk.py 增加可选专家融合。复用 stage3.py、src/pooling.py、src/stage3_eval.py 和历史结果。未覆盖旧实验。

从项目根目录执行以下低成本命令。verify 与 audit 要求新目录，sample 校验已有缓存并跳过有效分片。

~~~powershell
Set-Location .\GroceryViT_V3.2_Core
$stamp = Get-Date -Format yyyyMMdd_HHmmss
python stage4.py verify --out "runs32/Stage4_Check_$stamp"
python stage4.py audit --out "runs32/Stage4_Review_$stamp"
python stage4.py sample
python -m pytest -q
~~~

独立实拍可复制 extra_v32.csv 表头，填写 path、fine_id、split、source、entity、batch、true_label。按商品实体和拍摄批次同时隔离，split 支持 extra_train、calibration、extra_val、extra_test、unknown_val、unknown_test。未知类留空 fine_id 并填 true_label。仅 calibration 用于目标域校准，留出集锁定。校验命令为 python stage4_domain.py .\field.csv。接口能检查分组和重复文件，无法鉴定伪造来源或已改名的官方图片。

以下命令仅供确认成本后逐步执行。全量提取中断后原命令续跑。先跑 Seed42，按实际结果选择专家基座和复验候选。输出目录必须不存在。

~~~powershell
$cache = 'runs32/Stage4_full'
python -u stage4.py full --cache $cache --reuse runs32/Stage4_sample8 --confirm-cost
$seed = 42
$run = "runs32/Stage4_$seed"
python stage4.py fit --cache $cache --variant Mean --seed $seed --out "$run/Mean" --confirm-cost
foreach ($v in 'Region2','Region3','SingleAttention','MultiQuery4') {
  python stage4.py fit --cache $cache --variant $v --seed $seed --base "$run/Mean" --out "$run/$v" --confirm-cost
  if ($LASTEXITCODE) { throw $v }
}
python stage4.py fit --cache $cache --variant MultiQuery4-Sibling --seed $seed --base "$run/MultiQuery4" --out "$run/MultiQuery4-Sibling" --confirm-cost
$selected = 'MultiQuery4'  # 示例，按筛选结果选择
python stage4.py experts --cache $cache --seed $seed --base "$run/$selected" --out "$run/Experts-$selected" --confirm-cost
$v = 'Dropout'  # 单项替换为 Smoothing、Decay 或 Manifold
python stage4.py fit --cache $cache --variant $v --seed $seed --base "$run/Mean" --out "$run/$v" --confirm-cost
~~~

43/44 仅对保留的候选及其匹配基准更换 seed 和 run 后执行。精度差使用同种子、同温度模式的配对结果，禁止用官方 test 或 web_v1 选参。
