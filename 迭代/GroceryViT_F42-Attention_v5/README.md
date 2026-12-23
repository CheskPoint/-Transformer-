# GroceryViT 课程实践技术包 · F42-Attention

在本机课程实践目录双击「启动新版网站.cmd」，或在解压目录运行下方命令。识别、批量识别和同图对比的默认模型为 F42-Attention，设置中可切换到旧版甜瓜专家或快速 DeiT。新版本的记录保存在 course/local-attention，旧版本的足迹和收藏留在原目录，可用旧版的备份与导入功能自行迁移。技术包不含个人记录。

- [验收清单](考核验收.md)　[指标与取舍](course/selection.md)　[官方排名](course/course25/official-test.csv)　[三种子复验](course/course25/seeds.csv)
- [研究室](http://127.0.0.1:8795/#/study)　[原始数据与图表](http://127.0.0.1:8795/#/study/2)　[主模型错例](http://127.0.0.1:8795/#/study/4)

## 新版验证与推理

~~~powershell
python course/verify25.py
python course/replay25.py test --smoke
python course/replay25.py web --smoke
python course/app.py
~~~

verify25 从逐图记录核算 12 方案及三种子结果。replay25 去掉 --smoke 后按原始图片重算，test 为 2,485 张，web 为 130 张已知和 40 张未知。安装依赖见下方。运行网站前可执行 python reproduce.py verify 校验文件。开发测试可运行 python course/check.py。浏览器验证另需 Playwright 和 Chrome，在隔离测试端口启动网站后运行 python course/browser_test.py 端口号 与 python course/recognition_browser.py 端口号。测试会创建演示记录，建议用环境变量 GROCERY_STATE 指向临时目录。

## 复现全部训练

解压 retrain-source.zip 到新目录 work，按下列命令放入配套数据并构建局部头所需的特征。该压缩包含训练源码、配置、初始化权重与旧版缓存，正式批次的原始日志在 course/course25。已有环境可直接复核结果，无需重训。完整重训耗时较长。

~~~powershell
Expand-Archive retrain-source.zip -DestinationPath work
Copy-Item shared/archive/GroceryStoreDataset-master work -Recurse
Copy-Item shared/archive/GroceryViT_V3/runs/GLH-DINOv2-F42 work/GroceryViT_V3/runs -Recurse
Set-Location work
python Train-Course.py --plan
Push-Location GroceryViT_V3.2_Core
python stage4.py full --cache runs32/Stage4_full --confirm-cost
Pop-Location
python Train-Course.py
python supplement.py extract
python supplement.py train
python supplement.py score
python robust81.py
~~~

仅复现主模型可从 retrain-source.zip 提取 GroceryViT_V3/weights 中的 DINOv2 权重，将其命名为 model.safetensors，直接使用下方训练命令。

## 旧版功能与验证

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

打开 [本机网站](http://127.0.0.1:8795/) 或 [研究室](http://127.0.0.1:8795/#/study)。网页使用已有构建产物，可查看七模型即时对比、12 方案重训表、训练曲线、测试与真实错例。首次部署时在解压目录安装锁定依赖。

~~~powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install --index-url https://download.pytorch.org/whl/cpu --no-deps 'torch==2.12.1+cpu' 'torchvision==0.27.1+cpu'
& $py -m pip install -r requirements-windows.txt
& $py course/app.py
~~~

## 冻结主干训练与独立测试

`training/` 是用于 F42-Attention 的 V3 训练程序及配置。预训练模型为 [timm 的 DINOv2 ViT-S/14](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m)。原始 `model.safetensors` 的 SHA-256 为 `04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081`。下载或复制该文件到当前目录后执行以下命令。原工作区的同源文件位于 `GroceryViT_V3/weights/vit_small_patch14_dinov2.lvd142m.safetensors`。

~~~powershell
$data = 'shared/archive/GroceryStoreDataset-master/dataset'
python training/main.py --device cpu train --data $data --config training/configs/V3-F.json --weights model.safetensors --pool attention --epochs 25 --patience 0 --seed 42 --head-lr 0.001 --out reproduced/F42-train
python training/main.py --device cpu evaluate --data $data --run reproduced/F42-train --split test
~~~

训练采用官方 2,640 张训练图与 296 张验证图，分类头学习率 0.001，batch 8，固定 25 轮，种子 42。训练输出目录须为新目录，缓存与新结果写入 `reproduced`。独立测试使用 2,485 张测试图。打包的模型权重支持直接演示和评测。

## 考核证据位置

| 项目 | 主要文件或入口 |
| --- | --- |
| 数据与预处理 | [数据集许可与来源](shared/archive/GroceryStoreDataset-master/README.md)、官方三划分及 [原始训练数据处理代码](training/src/data.py)、[网络集逐图许可和清单](shared/archive/GroceryViT_V3.2_Core/web_v2/release/manifest.csv) |
| 自主编写核心模块 | [ManualMHSA](shared/archive/GroceryViT/src/attention.py)、[独立 Q/K/V 验证](course/qkv.py)、[与 PyTorch 对照的测试](shared/archive/GroceryViT/tests/test_attention.py) |
| 算法结构 | [模型与张量路径](evidence/模型结构.md)、[局部池化与专家代码](shared/archive/GroceryViT_V3.2_Core/src/local_pool.py) |
| 训练和控制实验 | [证据索引](course/evidence/index.json)、[早期基线训练曲线](evidence/curves-baseline.png)、[局部头第 42 种子训练曲线](evidence/curves-local-seed42.png) |
| 指标及效率 | [课程结果总表](course/results.csv)、[封存协议和评价说明](course/selection.md)、研究室中的逐种子指标和 CPU 耗时 |
| 失败案例及运行截图 | [新版三例](course/selection.md)、[旧版三例](evidence/失败案例.md)、[识别演示截图](evidence/scan.png)、[实验中心截图](evidence/experiments.png) |
| 技术决策和代码轨迹 | [初期实验方案](evidence/初期实验实施方案.md)、[技术决策记录](course/decisions.json)、[原 Git 变更记录](evidence/代码变更记录.txt) |

对照包括早期 M1 ResNet18 与 M2 DeiT 的同口径分类，M2 冻结与 M5 末块微调，以及同一 F42 特征下 SingleAttention 与 MultiQuery4 的局部池化。不同 CNN 和 ViT 的预训练来源有差异。阶段及模型名可在研究室中按证据索引筛选。

课程另有单独提交材料及个人附录要求。小组成员应据实补充自己的报告版本、独立实践总结、分工和原始 AI 使用记录。
