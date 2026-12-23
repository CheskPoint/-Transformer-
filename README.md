# GroceryViT 课程实践 · v1–v5

本仓库按开发顺序收录十个版本。最终版为 F42-Attention。源码和小型结果位于主分支，模型、特征和较大的运行数据位于[本次 Release](https://github.com/CheskPoint/-Transformer-/releases/tag/groceryvit-editions)。

| 版本 | 项目目录 | 运行资料 | 清单中的数据文件数 |
|---|---|---|---:|
| v1 | [GroceryViT_原始课程工程_v1](迭代/GroceryViT_原始课程工程_v1/) | P0–P6 运行、15 组模型与预测 | 508 |
| v2 | [GroceryViT_独立重训练_v2](迭代/GroceryViT_独立重训练_v2/) | 独立重训与冒烟验证 | 23 |
| v3 | [GroceryViT_V3训练工程_v3](迭代/GroceryViT_V3训练工程_v3/) | V3 训练与验证 | 2,762 |
| v3.1 | [GroceryViT_V3.1核心实验_v3.1](迭代/GroceryViT_V3.1核心实验_v3.1/) | V3.1 对照实验和跨域评测表 | 2,774 |
| v3.2 | [GroceryViT_V3.2核心工程_v3.2](迭代/GroceryViT_V3.2核心工程_v3.2/) | V3.2 五阶段实验、候选模型与结果 | 1,350 |
| v4 | [GroceryViT_课程基础版_v4](迭代/GroceryViT_课程基础版_v4/) | 基础课程演示与评测 | 311 |
| v4.1 | [GroceryViT_课程网页版_v4.1](迭代/GroceryViT_课程网页版_v4.1/) | 网页演示与评测 | 311 |
| v4.2 | [GroceryViT_课程模型对比版_v4.2](迭代/GroceryViT_课程模型对比版_v4.2/) | 多模型对照结果 | 311 |
| v4.3 | [GroceryViT_考核复现版_v4.3](迭代/GroceryViT_考核复现版_v4.3/) | 考核复现与独立评测 | 5,441 |
| v5 | [GroceryViT_F42-Attention_v5](迭代/GroceryViT_F42-Attention_v5/) | 25 轮训练、三种学习率、三种子复验 | 14,041 |

## 还原与运行

在仓库根目录使用 Python 3.13.9。只运行最终版网站时，先运行下列命令。脚本下载 v5 需要的分包并核验文件哈希，已还原的文件可复用。

```powershell
python restore_data.py --version v5
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu --no-deps torch==2.12.1+cpu torchvision==0.27.1+cpu
.\.venv\Scripts\python.exe -m pip install -r .\迭代\GroceryViT_F42-Attention_v5\requirements-windows.txt
.\启动新版网站.cmd
```

完整恢复全部版本使用 `python restore_data.py`。也可通过 `--version dataset v1 v3.1 v3.2 v5` 选择课程批量训练所需版本。已有下载包时加 `--assets 本地ZIP文件夹`。Windows 训练环境执行 `.\初始化工作区.ps1` 建立早期代码所需的相对路径，安装相应版本的训练依赖后，以 `.\.venv\Scripts\python.exe Train-Course.py --plan` 查看 36 项计划。新训练使用 `--tag 新批次名` 独立保存输出。

在最终版目录运行 `python reproduce.py verify-public` 可核验公开文件和官方数据；`python course/verify25.py` 可从已分发的逐图预测复算指标。完整网络原图校验需自行备齐获准使用的样本。

## 公开范围

各版保留源码、配置、可分发模型、指标、逐样本预测和实验结果。大型数据按照 SHA-256 去重，ZIP 中的对象按清单还原到各自版本。网页本地数据库、密钥、上传记录、依赖环境、现场采集记录和未经逐图核实的网络评测图片不随本次发布分发。网络评测仍可查看已发表的数值结果；从图像重新运行该部分需要自行准备获准使用的图片。正式数据清单收录 Grocery Store Dataset 的训练、验证、测试拆分；数据来源和许可随共用数据保存。

公开版的文件完整性清单对应本次发布的文件。历史报告中的绝对路径、旧版压缩包名称和本机目录结构用于描述原实验。

上一版的 [808 MB F42-Attention 交付包](https://github.com/CheskPoint/-Transformer-/releases/tag/f42-attention-final) 保留在历史 Release 中。

## 历史编号对照

| 原归档序号 | 发布版本 | 本次变化 |
|---|---|---|
| 1 | v1 | P0–P6 商品识别实验与本机应用 |
| 2 | v2 | 独立工程，支持 flat、dual 和 hier 层次分类训练 |
| 3 | v3 | GLH-ViT 训练体系，接入 DINOv2 和冻结特征 |
| 4 | v3.1 | 沿用 V3 工程，新增 F1 对照与跨域评测 |
| 5 | v3.2 | V3 增量核心，增加池化、校准、检索与阶段实验 |
| 6 | v4 | 封装为可运行的课程交付包，默认 SingleAttention+Melon |
| 7 | v4.1 | 扩展网页、摄像头和多图识别 |
| 8 | v4.2 | 扩展多模型对照与测试中心 |
| 9 | v4.3 | 增加冻结训练复现、独立评测与验收材料 |
| 10 | v5 | 默认模型换为 F42-Attention，25 轮重训并以三个种子复验 |

[逐版改进记录](迭代/版本改进记录.md)
