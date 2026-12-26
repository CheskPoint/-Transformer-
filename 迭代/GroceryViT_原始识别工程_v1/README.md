# 识物 · Grocery Vision

[打开本机应用](http://127.0.0.1:8795/) · [交付报告](docs/DELIVERY_REPORT.md) · [使用指南](docs/USER_GUIDE.md) · [用户验收清单](docs/ACCEPTANCE_CHECKLIST.md)

在 Windows 双击 [start.bat](start.bat) 启动，使用 [check.bat](check.bat) 检查、[stop.bat](stop.bat) 停止。本机应用接入 P5 锁定模型和 P6 实验档案，默认手动保存。原始模型权重需与仓库一并保留。仅适用于已知商品的辅助识别。

![首页](docs/screens/home.png)

## 原始研究项目说明

下面保留开发应用前的阶段性说明。后续进展见 [P5](records/phase-p5.md) 和 [P6](records/phase-p6.md)。

# GroceryViT

《基于轻量化视觉 Transformer 的视障辅助商品细粒度分类与层次化识别研究》

本项目用于单张、以一个商品为主体的图像分类。已完成 P0—P4，包括四种模型的小规模真实训练与恢复验证。P2 使用预训练主干和新初始化的商品分类头，真实训练图像仅用于前向、反向、计时和保存重载验证。

## Windows PowerShell

在 `GroceryViT` 目录运行。复用本机已安装、能正确导入的 CPU 版 PyTorch 和 torchvision 时，可采用本次实际安装方式。

```powershell
python -m venv --system-site-packages .venv
$GroceryPython = '.\.venv\Scripts\python.exe'
& $GroceryPython -m pip install --no-deps timm==1.0.32 safetensors==0.8.0
```

新环境可单独创建 `.venv`，先安装配套 CPU wheel，再安装项目依赖。本机版本见 [P0 运行记录](records/p0/preflight-v2/environment.json) 和 [pip freeze](records/p0/preflight-v2/pip-freeze.txt)。

```powershell
python -m venv .venv
$GroceryPython = '.\.venv\Scripts\python.exe'
& $GroceryPython -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.12.1+cpu' 'torchvision==0.27.1+cpu'
& $GroceryPython -m pip install -r requirements.txt
```

## 复现 P0—P2

以下默认数据位于项目的同级目录。请将输出路径指向新的目录，以保留既有结果。P0 下载并核验两种权重及固定提交的官方归档，P1 和 P2 使用本地文件，可离线运行。

```powershell
$GroceryPython = '.\.venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$env:MPLCONFIGDIR = Join-Path $PWD '.matplotlib'
$GroceryData = '../GroceryStoreDataset-master/dataset'
$GroceryP0 = 'records/p0/repro'
$GroceryP1 = 'results/audit/repro'
$GroceryP2 = 'results/verification/repro'

& $GroceryPython -m scripts.check_env --archive '../GroceryStoreDataset-master.zip' --data-root $GroceryData --output-dir $GroceryP0
& $GroceryPython -m scripts.audit_data --data-root $GroceryData --provenance-dir $GroceryP0 --dhash-max-distance 6 --output-dir $GroceryP1
& $GroceryPython -m pytest -v -s
& $GroceryPython -m scripts.verify_core --config configs/p2_core.yaml --data-root $GroceryData --audit-dir $GroceryP1 --output-dir $GroceryP2
```

从已有 [P0 成果目录](records/p0/preflight) 复用官方成员校验表时，可直接从 P1 开始。P2 默认从 `data/weights/` 读取 `resnet18-f37072fd.pth` 与 `deit-tiny-fb-in1k.safetensors`，下载地址及 SHA-256 记录在 [环境预检](records/p0/preflight/environment.json)。两种主干都要求通过文件校验。

## 数据、模型与证据

- 数据使用固定提交 `fc80ba90f803d79d0383df52c5a4ac5de99ff6fc` 的自然图像和原始标签清单。仓库采用 MIT 许可证。第三方商品展示图及描述不进入实验输入。[官方版本](https://github.com/marcusklasson/GroceryStoreDataset/tree/fc80ba90f803d79d0383df52c5a4ac5de99ff6fc) · [官方许可证](https://github.com/marcusklasson/GroceryStoreDataset/blob/fc80ba90f803d79d0383df52c5a4ac5de99ff6fc/LICENSE) · [数据论文](https://arxiv.org/abs/1901.00711)
- `results/audit/official-v2/` 存有清单、连续索引、父类映射、数据审计、各集合类别计数和三张分布图。验证集只覆盖 60/81 个细类和 37/43 个粗类。后续验证指标需明确列出可评价的标签集合。
- 模型使用同一预处理。读取原图后应用 EXIF 方向、转 RGB、双线性直接缩放至 224×224、缩放像素值到 0–1，并使用两种预训练配置共有的 ImageNet 均值与标准差。实验划分由审计后的清单决定，DataLoader 默认使用 `num_workers=0`。[ResNet18 权重](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) · [DeiT-Tiny 权重](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k/tree/80e968688553f219e4a86f940ed945a23709c16f) · [DeiT 论文](https://proceedings.mlr.press/v139/touvron21a.html)
- M1 为 ResNet18 单细头，M2 为 DeiT-Tiny 单细头，M3 为 DeiT-Tiny 粗细双头。M1–M3 主干冻结并保持 eval。M4 在 M3 基础上仅解冻最后一个编码器块和最终归一化层，支持配置为最后两个块。M2–M4 的细头使用同一 seed 独立初始化。完全冻结时，粗头损失只更新粗头。
- 手写 MHSA 作为独立模块，在两种张量形状上与复制参数后的 PyTorch 实现比对。主模型前向沿用 timm 的原生自注意力。
- `results/verification/p2-core-v2/` 存有四个模型的真实前向、反向、模式与参数量记录，以及 M3 保存重载和 M2/M3 两张真实图像的缓存对齐结果。P2 检查点的商品头处于初始状态，`optimizer_steps=0`。
- `records/` 保存实际安装、执行日志和阶段验收索引。见 [P0—P2 阶段记录](records/phase-p0-p2.md) 与 [主要产物 SHA-256](records/artifact-sha256.csv)。

## 阶段边界

P3 已完成。详见 [P3 验收、复现命令及证据](records/phase-p3.md) 和 [P4 预算建议](records/p3/budget.md)。P4 已完成 15 组正式训练，详见 [验收和成果清单](records/phase-p4.md)、[验证指标](results/summary/p4-v1/comparison.csv) 和 [验证预测索引](results/summary/p4-v1/validation_index.csv)。正式测试集仍隔离，P5 尚未启动。
