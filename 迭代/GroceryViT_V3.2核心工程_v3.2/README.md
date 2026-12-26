# GroceryViT V3.2 Core · HEGL-ViT

这是基于本地 GroceryViT_V3 的增量实现。旧版 GLH-DINOv2、DeiT、F42、F1 和 F1-Control 仍在原目录。V3.2 使用独立的 runs32 和 cache32。本次只做功能验证。候选配置、示例阈值和温度均未进行正式实验筛选。

- [算法、参数、互斥与修改记录](IMPLEMENTATION.md)
- [测试范围、实测记录与限制](VERIFICATION.md)
- [旧版说明](README_V31.md) 中的历史相对路径按原工程目录解释。旧版辅助脚本需要原数据和运行目录。

## Windows / VSCode

将本目录、GroceryViT_V3 和 GroceryStoreDataset-master 放在同一父目录。用 VSCode 打开本目录，选择装有 PyTorch 的 Python。下列 PowerShell 例子均从本目录运行。压缩包不附带权重、数据集或环境。只有独立单测不需外部文件。

~~~powershell
python -m pip install -r requirements.txt
python -m pytest -q
python verify_local.py
$D = '..\GroceryStoreDataset-master'
$F = '..\GroceryViT_V3\runs\GLH-DINOv2-F42'
$W = '..\GroceryViT_V3\weights\vit_small_patch14_dinov2.lvd142m.safetensors'
$I = (Get-ChildItem '..\GroceryViT_V3\smoke_data\train' -Recurse -Filter *.jpg | Select-Object -First 1).FullName
python main.py --device cpu --threads 4 predict --run $F --image $I
~~~

verify_local.py 需要本机旧工程、F42、smoke_data 和 web_v1。它仅做单图前向、旧缓存样例对照与清单审核。无需重新下载权重。生产命令的全局参数 --device cpu/cuda/auto 与 --threads 放在子命令之前。默认 auto，CUDA 需要匹配的 PyTorch 环境。

## 分阶段运行

以下为后续实验命令，交付时未执行正式训练、校准或全量评价。每个新实验使用空的新目录。audit 会遍历校验文件和跨集 SHA，需预留时间。calibrate 只重估策略并在新目录保存快照，不更新模型参数。V32-Base 通过这个入口复用 F42，直接 train 同一配置则会重新训练分类头。

~~~powershell
python main.py audit --data $D
python main.py calibrate --data $D --run $F --config configs/V32-Base.json --out runs32/Base
python main.py calibrate --data $D --run $F --config configs/V32-Utility.json --out runs32/Utility
python main.py calibrate --data $D --run $F --config configs/V32-Cal.json --out runs32/Cal
python main.py calibrate --data $D --run $F --config configs/V32-Singleton.json --out runs32/Singleton
python main.py calibrate --data $D --run $F --config configs/V32-KNN.json --out runs32/KNN
python main.py predict --run runs32/KNN --image $I
~~~

首次构建训练库前可复用本机历史缓存。该命令只迁移键完全相符的分片，缺项从训练图像补提。先运行它可让同配置 KNN、Gate、Proto、MultiProto、Joint、OOD、Fusion 共用新缓存。

~~~powershell
$c = Get-Content configs/V32-Gate.json -Raw | ConvertFrom-Json
$c | Add-Member -NotePropertyName migrate -NotePropertyValue '../GroceryViT_V3/runs/feature_cache'
$c | ConvertTo-Json -Depth 8 | Set-Content configs/local-gate.json -Encoding utf8
python main.py calibrate --data $D --run $F --config configs/local-gate.json --out runs32/Gate
~~~

先看 locked.json 的 validation_target_met。为 false 时两阈值设为 2，全部拒识。检查 threshold_search.json 的支持数与约束。不要用 test 或 web_v1 放宽要求。开发集优先使用独立 calibration，官方 val 同时用于模型选择和拟合时有乐观偏差。

|顺序|配置文件名省略 V32- 和 .json|操作与对照|
|---|---|---|
|1|Base、Utility、Cal、Separate、Bootstrap、Singleton、KNN、Proto、MultiProto、Gate、Joint、Fusion、OOD|用 calibrate 从同一 F42 派生。先单因素，再考虑组合。Joint 对 Gate，MultiProto 对 Proto|
|2|Cosine、Sibling、ArcFace、Aug、Manifold、CrossFit|train。Sibling 对 Cosine，ArcFace 是独立候选。CrossFit 另训折内头|
|3|MQPool、Projection、SupCon|MQPool 需要原始 Token。SupCon 对 Projection|
|4|Aspect、Low、Resolution、Cascade、TTA、Mixup、CutMix、Domain|224、336 和 518 分开适配。Cascade 可从 Low 校准，TTA 可从 F42 校准|
|5|RegF1、RegF1-Continue、LoRA、EMA|仅在前序证据支持时运行。Continue 取旧最佳权重，RegF1 从预训练主干和新头开始。EMA 默认冻结主干|
|待定|Final|final_pending 默认拦截。验证后复制已证实有效的配置，明确组合再启用|

~~~powershell
python main.py --device cpu --threads 4 train --data $D --config configs/V32-Cosine.json --weights $W --out runs32/Cosine
python main.py train --data $D --config configs/V32-Sibling.json --weights $W --out runs32/Sibling
python main.py train --data $D --config configs/V32-MQPool.json --weights $W --out runs32/MQ
python main.py predict --run runs32/MQ --image $I --attention-map queries.png
python main.py train --data $D --config configs/V32-Low.json --weights $W --out runs32/Low
python main.py calibrate --data $D --run runs32/Low --config configs/V32-Cascade.json --out runs32/Cascade
python main.py train --data $D --config configs/V32-RegF1-Continue.json --out runs32/Continue
python main.py train --data $D --config configs/V32-LoRA.json --weights $W --out runs32/LoRA
~~~

如有中断，保留原配置、数据路径和同一 extra 文件，使用已有 last.pt 从完整轮末恢复。尚未完成首轮时没有 last.pt，可换新输出目录并复用同级缓存。恢复示例只适用于中断的训练。

~~~powershell
python main.py train --data $D --out runs32/Cosine --resume
~~~

## 外部数据与锁定评价

先复制 extra_v32.csv 并填真实记录。path 相对 CSV，fine_id 用 classes.csv 官方整数，未知类留空并填写 true_label。source、entity、batch、license 必填，verified 仅接受 yes、true 或 1。实体和拍摄批次均不能跨集。文件名或行号不能替代真实商品实体。额外训练图只放 extra_train，开发 extra_val，独立标定 calibration，最终 extra_test。未知类分 unknown_val 与 unknown_test。不得导入已看过的 web_v1。旧 extra 模板仍适用于旧流程。

~~~powershell
$E = '.\my_photos.csv'
python main.py audit --data $D --extra $E
python main.py train --data $D --extra $E --config configs/V32-Domain.json --weights $W --out runs32/Domain
python main.py evaluate --data $D --extra $E --run runs32/Domain --split extra_val
python main.py evaluate --data $D --extra $E --run runs32/Domain --split unknown_val
~~~

仅在最终方案冻结后执行以下命令。先评价同域已知集，再评价对应未知集。后者读取同锁已知预测，以最近细类原型距离为异常分数。无检索库或缺少已知对照时 AUROC 等为 null。每个评价目录只能新建一次。

~~~powershell
python main.py evaluate --data $D --extra $E --run runs32/Domain --split extra_test
python main.py evaluate --data $D --extra $E --run runs32/Domain --split unknown_test
python main.py evaluate --data $D --extra $E --run runs32/Domain --split test
~~~

独立校准 F42 时使用不含 extra_train 的 CSV，在策略 JSON 中设 cal_split 为 calibration，并给 calibrate 和 evaluate 传同一 --extra。需要新增候选参数时，在 JSON 顶层修改或添加 [参数表](IMPLEMENTATION.md) 中的键。训练 CLI 的旧 --mixup 留给 V3.1，新版使用 mix。不要将训练库、原始 CSV、路径预测或权重放进公开提交包。

