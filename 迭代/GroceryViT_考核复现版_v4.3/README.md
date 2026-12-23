# GroceryViT 课程实践技术包

项目使用视觉 Transformer 识别商品细类与粗类，支持可复现的冻结主干训练、独立测试和本机演示。正式结果和原始实验材料来自已有记录。

## 本机验证

Windows x64 使用 Python 3.13.9 和 PyTorch 2.12.1+cpu。完整解压后在本文件所在目录打开 PowerShell。有对应环境时可直接执行。

~~~powershell
python course/qkv.py
python course/verify_results.py
python reproduce.py official-scores
~~~

第一条验证自写多头注意力的维度、计算及反向传播。后两条复算封存的逐样本结果和官方预测分数。要用原图抽查已冻结的模型，可执行 `python reproduce.py official-smoke` 和 `python reproduce.py web-smoke`。正式评测命令为 `python reproduce.py official-images` 和 `python reproduce.py web`。官方复跑重新推理 DINOv2 系模型，并沿用原协议的 DeiT logits 与 ResNet18 概率。评测写入 `reproduced`，重复运行可用 `--out` 指定新目录。

~~~powershell
python course/app.py
~~~

打开 [本机网站](http://127.0.0.1:8795/) 或 [研究室](http://127.0.0.1:8795/#/study)。网页使用已有构建产物，可查看六模型对比、训练曲线、测试与真实错例。首次部署时在解压目录安装锁定依赖。

~~~powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install --index-url https://download.pytorch.org/whl/cpu --no-deps 'torch==2.12.1+cpu' 'torchvision==0.27.1+cpu'
& $py -m pip install -r requirements-windows.txt
& $py course/app.py
~~~

## 冻结主干训练与独立测试

`training/` 是已经用于 F42 的 V3 训练程序及配置。预训练模型为 [timm 的 DINOv2 ViT-S/14](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m)。原始 `model.safetensors` 的 SHA-256 为 `04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081`。下载或复制该文件到当前目录后执行以下命令。原工作区的同源文件位于 `GroceryViT_V3/weights/vit_small_patch14_dinov2.lvd142m.safetensors`。

~~~powershell
$data = 'shared/archive/GroceryStoreDataset-master/dataset'
python training/main.py --device cpu train --data $data --config training/configs/V3-F.json --weights model.safetensors --out reproduced/F42-train
python training/main.py --device cpu evaluate --data $data --run reproduced/F42-train --split test
~~~

训练采用官方 2,640 张训练图与 296 张验证图，分类头学习率 0.001，batch 8，最多 20 轮，种子 42。训练输出目录须为新目录，缓存与新结果写入 `reproduced`。独立测试使用 2,485 张测试图。打包的模型权重支持直接演示和评测。

## 考核证据位置

| 项目 | 主要文件或入口 |
| --- | --- |
| 数据与预处理 | [数据集许可与来源](shared/archive/GroceryStoreDataset-master/README.md)、官方三划分及 [原始训练数据处理代码](training/src/data.py)、[网络集逐图许可和清单](shared/archive/GroceryViT_V3.2_Core/web_v2/release/manifest.csv) |
| 自主编写核心模块 | [ManualMHSA](shared/archive/GroceryViT/src/attention.py)、[独立 Q/K/V 验证](course/qkv.py)、[与 PyTorch 对照的测试](shared/archive/GroceryViT/tests/test_attention.py) |
| 算法结构 | [模型与张量路径](evidence/模型结构.md)、[局部池化与专家代码](shared/archive/GroceryViT_V3.2_Core/src/local_pool.py) |
| 训练和控制实验 | [证据索引](course/evidence/index.json)、[早期基线训练曲线](evidence/curves-baseline.png)、[局部头第 42 种子训练曲线](evidence/curves-local-seed42.png) |
| 指标及效率 | [课程结果总表](course/results.csv)、[封存协议和评价说明](course/selection.md)、研究室中的逐种子指标和 CPU 耗时 |
| 失败案例及运行截图 | [三例分析与证据](evidence/失败案例.md)、[识别演示截图](evidence/scan.png)、[实验中心截图](evidence/experiments.png) |
| 技术决策和代码轨迹 | [初期实验方案](evidence/初期实验实施方案.md)、[六条技术决策](course/decisions.json)、[原 Git 变更记录](evidence/代码变更记录.txt) |

对照包括早期 M1 ResNet18 与 M2 DeiT 的同口径分类，M2 冻结与 M5 末块微调，以及同一 F42 特征下 SingleAttention 与 MultiQuery4 的局部池化。不同 CNN 和 ViT 的预训练来源有差异。阶段及模型名可在研究室中按证据索引筛选。

课程另有单独提交材料及个人附录要求。小组成员应据实补充自己的报告版本、独立实践总结、分工和原始 AI 使用记录。
