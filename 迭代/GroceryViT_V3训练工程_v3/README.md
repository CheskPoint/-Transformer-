# GroceryViT V3 · GLH-ViT

独立的 Windows / Python / PyTorch 工程。V2 数据、运行目录、权重和网站均无需修改。本包只含代码、配置和功能测试记录，未训练商品模型。先在 VSCode 打开本目录，在 PowerShell 选用已有解释器。

## 离线功能测试

```powershell
$py = "..\GroceryViT\.venv\Scripts\python.exe"
$data = "..\GroceryStoreDataset-master\dataset"
& $py -m pytest -q
& $py main.py train --help
```

也可使用 Python 3.11–3.13 新建环境，执行 `python -m venv .venv`、`$py = ".\.venv\Scripts\python.exe"`、`& $py -m pip install -r requirements.txt`。CUDA 需安装匹配的 PyTorch 和 torchvision。全局参数放在子命令前面，支持 `--device cpu|cuda|auto` 和 `--threads 4`。测试没有网络依赖，使用随机初始化、随机张量及临时合成图片。

## 以后决定启动实验时使用

下面的 audit 会解码并做全量文件校验。train 会审计、训练、早停，最后在官方验证集校准。每次新实验用空闲的输出路径。命令中的本地权重是对应 timm 主干的预训练文件，需要自行指定实际路径。没有本地文件时，只有主动将 `--weights 文件` 换成 `--allow-download` 才会授权 timm 使用缓存或下载，尤其注意 DINOv2 的体积。勿用 V2 的完整分类器作为预训练主干。

```powershell
& $py main.py audit --data $data
& $py main.py --device cpu train --config configs/V3-A.json --data $data --out runs/A42 --weights .\weights\deit_tiny.pth
& $py main.py --device cpu train --config configs/V3-F.json --data $data --out runs/F42 --weights .\weights\dinov2_small.pth
# 仅在 A42 中断后使用
& $py main.py --device cpu train --data $data --out runs/A42 --resume
# 独立对比 TTA，保留 A42 原始锁定文件
& $py main.py calibrate --run runs/A42 --out runs/A42_tta --data $data --tta adaptive_tta --calibration nll
& $py main.py predict --run runs/A42_tta --image ".\实拍\商品 01.jpg"
& $py main.py evaluate --run runs/A42_tta --data $data --extra .\extra.csv --split extra_test
& $py main.py evaluate --run runs/A42_tta --data $data --extra .\extra.csv --split unknown_test
```

训练、恢复、校准时如有实拍数据请始终提供相同的 `--extra`。评价必须显式选择一个集合，支持 extra_val、extra_test、unknown_test 和 test。已评价的输出目录不会覆盖。官方 test 已用于历史评价，不用于调参。最终应用性能优先用未参与开发的新实体和批次检验。

## 实验顺序及配置

建议先做 A、F，比较验证集细分类、分级错误率、覆盖率以及 CPU 耗时。需要隔离主干影响时补做 F-control。后续按成本选择，种子 42、43、44 分目录运行。每个 JSON 都可复制修改。命令行同名参数优先，例如 `--pool attention --lr 1e-5 --weight-decay 1e-3 --warmup 2 --seed 43`。未指定配置的 train 默认 A。

| 配置 | 对照与变化 |
|---|---|
| V2-Repro | DeiT-Tiny、CLS、末两层和最终 norm、原增强、原损失概率下限、余弦退火。沿用 V3 验证流程，旧阈值不复用 |
| V3-A | 以基准为参照，CLS 与 patch 均值融合，使用稳定对数损失。严格单因素比较时把基准副本的 legacy_floor 设为 false |
| V3-B / C / D | 逐步在前一组上加辅助平滑 0.05、Dropout 0.1、适度增强 |
| V3-E | D 上渐进解冻，默认第 3、7 轮分别开放末 1、2 层 |
| V3-F / F-control | 分别用冻结 DINOv2 和冻结 DeiT-Tiny，均值融合、确定性输入、按需缓存 |
| V3-G | E 增加 adaptive_tta，已有 E 时可直接 calibrate 更改策略 |
| V3-H | E 增加有上限的难例采样，独立于 G |

## 代码变化及开关

- `src/model.py` 复用原分类头与一致性判断。cls 直接取首 Token，mean 和 attention 跳过主干全部 prefix，拼接后 LayerNorm，projection 为 0 禁用降维。single 兼容 flat，粗概率由细类聚合。dual 独立双头，不保证边缘一致。hier 按父类做稳定的条件归一化，加粗类 log_softmax。细类联合 NLL 加 aux 倍全局细类交叉熵，仅辅助项平滑。父类边缘相等仍可能出现 Top-1 冲突。
- `src/config.py` 按本机 timm 1.0.32 注册表核对。来源为 Hugging Face 的 timm/deit_tiny_patch16_224.fb_in1k、timm/deit_small_patch16_224.fb_in1k、timm/vit_small_patch14_dinov2.lvd142m。arch 分别为 deit、deit_small、dinov2，原生输入边长 224、224、518。动态读取维度、插值和归一化，保留 V2 方形缩放。DeiT-Tiny 均值融合从 192 维变为 384 维。
- `src/train.py` 使用 AdamW，默认 batch 8、20 轮、patience 5、head_lr 0.001、lr 0.00003、clip 1。weight_decay 可选 0.0001、0.001、0.01。warmup 默认 0 以保留基准，可设 2 后接余弦退火。unfreeze 为 0 时全冻结，正数固定开放末若干层，progressive 由 stages 控制。提前把未来解冻层放入参数组，冻结期间无梯度且保持 eval。断点以完整 epoch 为界，保存模型、优化器、调度器、早停计数、采样权重和 Python、NumPy、Torch、CUDA 随机状态。不同设备与版本不保证逐位复现。
- hard 用训练样本最近一次损失、逆频次平方根和验证集各类混淆率加权，默认 cap 3。每轮记录抽取次数、类别分布和混淆矩阵，未抽到的样本沿用上次记录。mixup 默认 0，可设 0.2，粗标签从细类软标签求和。为避免错误归因，hard 与 Mixup 互斥。
- `src/features.py` 仅在冻结、augment 为 none 且无 Mixup 时按需缓存训练特征。键含版本、主干及实际权重摘要、训练清单、预处理、池化与 Token 结构。注意力保存池化前 Token，磁盘开销较大。验证仍从图像前向。缓存位于运行目录的同级 feature_cache。
- `src/data.py` 统一 EXIF 转正、RGB、插值、归一化。original 保留原翻转，moderate 轻度仿射、亮度对比度、模糊和小面积擦除，默认不翻转。flip 可显式开关。官方文件清单为 2640 / 296 / 2485，81 细类、43 粗类。audit 实际读取并校验类别、文件、路径、跨集合 SHA-256 和实拍分组。正式训练仅取 train 与 extra_train，审计和清单计算会读取其他集合文件，不向优化器传入测试样本。
- `src/policy.py` 首视图原始任一最大概率低于 trigger 或父类冲突时，自适应策略增加 1.04、1.09 倍中心裁剪，tta_flip 可加翻转。fixed_tta 始终追加，single_view 不追加。各视图等权平均两级概率。raw、grid、nll 分别为单位温度、网格和 LBFGS 优化融合后 NLL。每个视图先用粗类与条件细类温度重建联合分布。校准仅用官方 val。温度不会反向改变首视图触发条件。
- 阈值搜索要求细类和回退各至少 30 个样本，默认准确率各 90%。可设 wilson_floor 约束 95% Wilson 下界，默认 0。最大化覆盖率减 error_cost 倍错误输出率，平局优先较高的最差下界。margin 为最小前两名差值，entropy 为最大自然对数熵，agreement 为最低视图一致比例，单视图一致比例为 1。粗类不合格时拒识，细类不合格或父类冲突时最多回退。无达标组合时标记 validation_target_met=false，两级阈值用 2 禁止输出。低置信度拒识不能证明模型具备开放集识别能力。
- `src/eval.py` 与 main.py 保留原指标及混淆矩阵，增加 Top-3、按置信度排序的风险曲线，第 k 项对应覆盖率 k/N。NLL、10 箱 ECE、Brier 分粗细记录。计时为单图预处理完成后至各视图 logits 回传 CPU，包含触发判断，排除磁盘读取和后续校准搜索。记录前向次数、触发率、中位数、P95 和参数量。查看 history.csv、val_metrics.json、threshold_search.json、locked.json 与评价目录下的 metrics.json、predictions.csv。未迁移旧版自动绘图。

## 实拍与局限

按 extra_template.csv 填写。path 相对 CSV 或绝对路径，fine_id 为官方原始 ID，split 使用 extra_train、extra_val、extra_test、unknown_test，source、entity、batch 必填。未知商品留空 fine_id，true_label 填实际名称，仅统计误接受率。按商品实体及拍摄批次预先分组，同一实体或批次不得跨集合。为避免撞名请使用全局唯一标识。允许评价时追加此前为空的独立评价集合，必须保留已登记集合及原有元数据。旧版只有 group 的 CSV 需补齐字段。字节哈希无法检出去重编码或近似构图，请另行核查。

V2-Repro 用于训练基准回归，V2 历史运行仍通过原工程读取。新锁绑定 V3 权重与配置。官方验证集较小，难例采样、选模和校准共享验证集，Wilson 区间也未校正多次搜索。没有独立实拍结果前不能据此推断上线表现。
