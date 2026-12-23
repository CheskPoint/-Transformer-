# GroceryViT Retrain — 独立重训练工程

目标：保留原课程项目和 P0–P6 数据不动，独立验证更强的商品识别模型。此包是源代码，不包含正式训练权重、官方图片或已取得的准确率。当前环境无 timm，DeiT 预训练加载及真实训练需在你的电脑验证。原系统的源码未提供，不能直接替换原项目的权重或接口。

## 1. 为什么重训
截图显示细类 Golden-Delicious (金冠苹果) 与粗类 Pear (梨) 不一致。独立双头可能产生这种矛盾，拒识不是程序必然故障；数据域变化、多商品构图、预处理及权重映射也可能影响准确率，尚未证实原因。官方 classes.csv 将 Golden-Delicious 映射到 Apple。新版提供 flat (细分类概率聚合)、dual (原理上的独立双头基线)、hier (层次概率分解) 三种模式。层次模型 p(f)=q(parent(f))*p(f|parent(f))，父类下的细类概率和等于 q。全局最可能细类的父类仍可能与最大粗类不同，因此输出时仍进行一致性判断，不强行认定类别。hier 损失为联合分布 NLL + 0.5*全局细类交叉熵。使用真实图片在线增强、默认微调最后两个编码器及最终 norm、AdamW、不同主干/头学习率、余弦调度、早停、验证集温度与阈值选择。不是保证精度提升。

## 2. 在 Windows VSCode 开始
解压到独立目录，VSCode 打开 `GroceryViT_Retrain` 文件夹。使用原先已验证可运行的 Python 环境（优先），执行 `python -c "import torch,torchvision,timm; print(torch.__version__,torchvision.__version__,timm.__version__)"`。
如果希望新建环境：
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
在 VSCode 选择 `.venv\Scripts\python.exe` 为解释器，再使用以下 `python` 命令（或将 python 换成完整解释器路径）。PyTorch/CUDA 安装按 https://pytorch.org/get-started/locally/ 选择匹配版本，不盲目升级已工作的旧环境。首次运行需能获取预训练权重，失败会报错，不会自动使用随机权重。

## 3. 使用已有数据
直接指定旧项目的数据目录或它的 dataset 子目录，不复制、不删除原图。应包含 classes.csv/train.txt/val.txt/test.txt 和对应图片。示例路径是占位符，请替换为真实绝对路径。
官方：https://github.com/marcusklasson/GroceryStoreDataset
下载：https://github.com/marcusklasson/GroceryStoreDataset/archive/refs/heads/master.zip
预训练：https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k

```powershell
python main.py audit --data "D:\你的数据目录\GroceryStoreDataset\dataset"
python -m pytest -q
```
审计动态解析原始标签并检查图片、跨集合完全相同文件及路径。不是感知哈希检查，沿用之前已审计的数据版本；新增实拍需自行确认近重复、同一商品和连续拍摄的组不跨集合。

## 4. 先运行真实的一轮训练，再正式训练
以下示例以 CPU 为主。每个运行输出目录必须不存在，避免覆盖旧结果。默认在线训练，不使用冻结特征缓存，耗时比旧冻结训练可能更长。先观察实际每轮耗时和内存；初始参数未经真实数据验证。
```powershell
python main.py --device cpu train --data "D:\你的数据目录\GroceryStoreDataset\dataset" --out runs/smoke --epochs 1 --batch 8 --unfreeze 2
```
这是一轮真实训练流程验证，不是正式实验。通过后：
```powershell
python main.py --device cpu train --data "D:\你的数据目录\GroceryStoreDataset\dataset" --out runs/hier42 --epochs 20 --batch 8 --unfreeze 2 --seed 42
```
若机器支持 CUDA，可使用 `--device cuda`（位于 train 前）；内存不足将 batch 改为4。若计算资源不足可以使用 `--unfreeze 1`，相应对照组同样修改。初次训练不承诺耗时。训练保存 best.pt/last.pt，但此版尚未提供优化器状态恢复，不是完整断点续训；中断后不能声称精确恢复，正式实验用新目录重跑。所有模式使用一致预处理及增强。脚本默认根据验证集 fine accuracy 选最优 epoch，并在验证集选择温度、阈值。若验证集 90% 双输出准确率且各至少10张的候选目标未达成，使用预先声明的 0.90/0.90 保守备选阈值并标记未达标；该阈值不保证实际正确率。

## 5. 对照实验
`--mode flat` 单头概率聚合；`--mode dual` 独立双头；`--mode hier` 新模型。`--arch resnet --mode flat --unfreeze 1` CNN对照。DeiT 对照需保持相同解冻层、seed、batch、epochs、增强和训练预算；训练机制差异可能影响有效计算预算。把 `--out` 改为 runs/flat42、runs/dual42 等。正式重复建议 seeds 42/43/44，各自新目录。原 P4/P5/P6 成果不要覆盖；如果要对比旧测试性能，明确旧测试已经看过，新实验不再是完全未触碰的测试。当前程序不自动生成跨运行均值表，使用各运行的 metrics.json 汇总。

## 6. 独立测试和单图识别
先锁定全部候选模型和选择标准，再执行评价，不要根据测试结果反调阈值。由于旧项目已经做过官方测试，新实拍留出测试集尤其重要。
```powershell
python main.py --device cpu evaluate --data "D:\你的数据目录\GroceryStoreDataset\dataset" --run runs/hier42
python main.py --device cpu predict --run runs/hier42 --image "D:\你的图片.jpg"
```
输出：训练曲线、history.csv、验证集 logits、阈值搜索、locked.json、各级指标、测试逐样本预测、混淆矩阵及完整概率。预测输出是 JSON，包括最终结果、候选、父类、置信度、推理时间（不含加载及预处理）。用英文原始标签避免翻译错误。测试目录已经存在会报错，保留现有结果，勿随意删除。模型只识别官方已知类别，不是开放集检测。

## 7. 改善自己拍摄图片的识别能力（重点）
仅重复训练同一官方数据集，未必能解决真实购物环境差异。应补充真实实拍数据，特别是苹果、梨、柠檬等易混淆类，采集不同商店/背景/灯光/角度；尽量以单件或同类商品为主体。细类标签必须有可靠依据（品种标签、包装等），不能凭外观猜。无法确认品种的样本暂不加入本版训练（本版要求明确细类标签）。从官方 classes.csv 确认原始 fine_id；填写 extra_template.csv，另存为 extra.csv，路径相对于 CSV 目录（也可使用绝对路径），split 为 train/val/test，group 为同一商品、同次连续拍摄或同一近重复组标识，组不允许跨 split。新增数据按采集组划分，保持额外 test 真正独立。训练使用官方 train+extra train，校准及选权重只使用官方 val；extra val/test 单独输出指标。若后续使用 extra val 调参，extra test 继续隔离。所有审计、训练、evaluate 命令必须统一传入 `--extra "D:\你的实拍目录\extra.csv"`。不要将已用于调参或排查的截图图片当作全新盲测。不要泄漏他人隐私。额外数据带来的效果须实测。

## 8. 验证范围
当前包运行了本地 4 项单元测试（见 verification.txt），包括 MHSA 等价性、概率边缘一致性、分级逻辑和 ResNet 随机初始化反向传播。无正式商品数据和 DeiT 权重，因此没有正式训练准确率。若 smoke 失败，保留完整终端输出并排查，不使用模拟指标替代。独立 MHSA 不替换 timm 正式 attention。此包只做训练/评估/命令行推理；不包含旧网页或部署适配。后续接入网页应遵循新模型结构及锁定参数，不能直接覆盖旧 checkpoint。
