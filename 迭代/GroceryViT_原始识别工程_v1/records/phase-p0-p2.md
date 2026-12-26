# GroceryViT P0—P2 验收记录

执行依据为工作区同级的 `GroceryViT_Codex_实验实施方案.md`，SHA-256 为 `5286ebee1ab4782c815f10cc4899907a26b973b6cb4c59c91c906c855e6f1bf1`。任务附带的 Downloads 路径在本机不存在，使用工作区内的方案文件。所有相对执行命令均以前文所示 `GroceryViT` 为工作目录。

## P0 环境与来源

- 实际完成与验证。AMD Ryzen 7 8745H 提供 8 核 16 线程。初次检查记录总 RAM 19.81 GiB、可用 RAM 约 9.60 GiB，项目盘可用约 186.96 GiB。AMD Radeon 780M，PyTorch CPU 版 CUDA 不可用。Python 3.13.9、PyTorch 2.12.1+cpu、torchvision 0.27.1+cpu、timm 1.0.32 可用，张量乘法及 torchvision NMS 均已执行。
- 原始工作区无 Git 仓库。新建项目目录内的独立本地 Git 仓库，原始数据位于仓库外。通过项目虚拟环境复用可用的 CPU 依赖，仅在该虚拟环境安装 timm 和 safetensors。
- 从 ZIP 注释取得 commit，并重新下载 GitHub 固定提交归档。对 5,421 张自然图像、4 个标签/划分文件和 1 个许可证做逐成员 SHA-256 对照。两个 ZIP 的包装校验值各自记录，参与核验的 5,426 个成员完全一致。GitHub Commit API 探测返回 HTTP 403，固定提交的 codeload 与 raw 端点可访问。ResNet18 IMAGENET1K_V1 和非蒸馏 DeiT-Tiny 权重均下载并校验，后续验证从本地文件加载。[官方提交](https://github.com/marcusklasson/GroceryStoreDataset/commit/fc80ba90f803d79d0383df52c5a4ac5de99ff6fc)
- 新增 `requirements.txt`、`scripts/check_env.py`、`src/sources.py`、`src/io_utils.py` 和项目 Git 忽略规则。证据为 [安装日志](p0/install.log)、[初次环境快照](p0/preflight/environment.json)、[逐成员校验表](p0/preflight/official_member_sha256.json)、[完整依赖快照](p0/preflight-v2/pip-freeze.txt)、[复查快照](p0/preflight-v2/environment.json) 和 [复查日志](p0/preflight-v2.log)。
- 问题与下一阶段。设备预算以 CPU 为准，先审计实际解压目录和官方标签。

```powershell
git init --initial-branch=main
python -m venv --system-site-packages .venv
$GroceryPython = '.\.venv\Scripts\python.exe'
& $GroceryPython -m pip install --no-deps timm==1.0.32 safetensors==0.8.0
& $GroceryPython -m scripts.check_env --archive '../GroceryStoreDataset-master.zip' --data-root '../GroceryStoreDataset-master/dataset' --output-dir records/p0/preflight
& $GroceryPython -m scripts.check_env --archive '../GroceryStoreDataset-master.zip' --data-root '../GroceryStoreDataset-master/dataset' --output-dir records/p0/preflight-v2
```

## P1 官方数据审计

| 官方集合 | 有效图像 | 覆盖细类 | 覆盖粗类 |
|---|---:|---:|---:|
| train | 2,640 | 81 | 43 |
| val | 296 | 60 | 37 |
| test | 2,485 | 81 | 43 |
| 共计 | 5,421 | 81 | 43 |

- 实际完成与验证。按官方 CSV 列名解析标签，由原始 ID 生成连续索引与父类映射。逐图校验相对于 dataset 根目录的路径、官方 SHA-256 和完整 JPEG 解码，记录 RGB 模式和尺寸。无无效行、冲突、跨集合相同路径或相同图像 SHA-256；官方划分全部保留。验证集缺少 21 个细类与 6 个粗类，具体原始 ID 在审计 JSON。
- 第一轮使用 dHash 距离 ≤3，第二轮扩大至 ≤6，两个版本都没有跨集合近重复候选，两轮清单及标签哈希一致。人工复核队列为空。感知哈希筛查受算法和阈值限制。
- 新增 `src/data_audit.py`、`scripts/audit_data.py`、`tests/test_data_audit.py`。文件包括 [manifest](../results/audit/official-v2/manifest.csv)、[类别与层次](../results/audit/official-v2/labels.json)、[审计](../results/audit/official-v2/audit.json)、[细类图](../results/audit/official-v2/fine_class_distribution.png)、[粗类图](../results/audit/official-v2/coarse_class_distribution.png)、[尺寸图](../results/audit/official-v2/image_dimensions.png)、[初次日志](p1/audit.log) 和 [扩大阈值日志](p1/audit-v2.log)。
- 问题与下一阶段。官网历史介绍与固定提交清单的总数和粗类数有差异，使用本地逐图复核的固定版本。P2 仅从 train 读取图像。后续 P3 使用官方 val，继续保留 test 供正式评估。[官方历史介绍](https://marcusklasson.github.io/GroceryStoreDataset/)

```powershell
$env:MPLCONFIGDIR = Join-Path $PWD '.matplotlib'
& $GroceryPython -m scripts.audit_data --data-root '../GroceryStoreDataset-master/dataset' --provenance-dir records/p0/preflight --output-dir results/audit/official
& $GroceryPython -m scripts.audit_data --data-root '../GroceryStoreDataset-master/dataset' --provenance-dir records/p0/preflight --dhash-max-distance 6 --output-dir results/audit/official-v2
```

第一轮运行时默认 dHash 距离上限为 3。使用当前代码复跑第一轮时需加 `--dhash-max-distance 3` 并指定新输出目录。

## P2 核心模块

| 模型 | 两张真实图像的特征形状 | 细/粗 logits 维数 | 参数总量 | 可训练参数 |
|---|---|---|---:|---:|
| M1 | [2, 512] | 81 / — | 11,218,065 | 41,553 |
| M2 | [2, 192] | 81 / — | 5,540,049 | 15,633 |
| M3 | [2, 192] | 81 / 43 | 5,548,348 | 23,932 |
| M4 | [2, 192] | 81 / 43 | 5,548,348 | 469,180 |

- 实际完成与验证。四个模型均使用已校验的真实预训练权重和来自官方 train 的图像。前向、两级维度、概率归一化、交叉熵反向、主干和头的梯度覆盖通过。M1–M3 的主干在 eval 且无梯度，M4 的最后一个编码器块与最终归一化层进入 train 并接收梯度。M2–M4 的细头初始化逐元素一致。
- 测试结果。20 项通过。手写 MHSA 在 `[2,5,12]` 与 `[2,197,192]` 上的输出与注意力权重最大绝对差均为 0，容差 `atol=rtol=1e-5`，另检验行和、非负、有限数值和梯度。M3 重载前后两级 logits 最大绝对差均为 0。M2 写出的两张训练图特征由 M3 离线复用，与其本次前向特征及分类输出逐元素一致。
- CPU 预检使用 4 线程、batch 8，区分本地读图及预处理与内存张量完整模型前向。按 2 次预热、5 次测量的中位数外推，官方 train+val 的特征提取约需 ResNet18 75 秒、共享 DeiT 68 秒，FP32 特征张量约 7.9 MiB（两主干合计）。本估算基于少量重复样本，真实耗时需在 P3 校准。正式推理计时、完整训练和部分微调预算尚未测量。
- 新增 `configs/p2_core.yaml`、`src/attention.py`、`src/dataset.py`、`src/transforms.py`、`src/models.py`、`src/losses.py`、`src/hierarchy.py`、`src/feature_cache.py`、`src/checkpoint.py`、`scripts/verify_core.py` 与对应单元测试。产物为 [核心验收与原始计时](../results/verification/p2-core-v2/core_verification.json)、[结构验证检查点](../results/verification/p2-core-v2/m3_p2_pretrained_backbone_untrained_heads.pt)、[最终 pytest 日志](p2/pytest-final.log)、[初次核心日志](p2/core.log)、[含真实共享特征缓存的复查日志](p2/core-v2.log) 和 [主要产物 SHA-256](artifact-sha256.csv)。
- 问题与下一阶段。P2 的检查点包含预训练主干和初始分类头，优化器步数为 0。P3 待验收后执行真实 train/val 子集一轮训练，验证可恢复训练、真实预测和实测资源开销。P4—P7 的正式训练、测试、分级阈值选择、鲁棒性和真实失败分析均待后续阶段。

```powershell
& $GroceryPython -m pytest -v -s
& $GroceryPython -m scripts.verify_core --config configs/p2_core.yaml --data-root '../GroceryStoreDataset-master/dataset' --audit-dir results/audit/official-v2 --output-dir results/verification/p2-core
& $GroceryPython -m scripts.verify_core --config configs/p2_core.yaml --data-root '../GroceryStoreDataset-master/dataset' --audit-dir results/audit/official-v2 --output-dir results/verification/p2-core-v2
```
