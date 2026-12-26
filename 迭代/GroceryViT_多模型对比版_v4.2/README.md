# GroceryViT · 识物与视觉实验平台

演示版提供单张、摄像头和多图识别。默认高精度模式使用 SingleAttention+Melon seed 42，启动时加载并核对权重。快速模式使用 DeiT-A42。F42、F1、SingleAttention 和 ResNet18 可在模型对比及测试中心使用，M1–M5 保存在早期基准实验中。网页仅在本机运行。

## 运行

以本文件所在目录为起点。Windows x64、Python 3.13.9、CPU，使用与封存环境一致的版本。直接解压到较短路径（例如 D:\Grocery），不要从压缩包中双击运行。原电脑可直接双击 course/start.bat，或在 PowerShell 中运行以下命令。新环境先用同版本 Python 安装 shared/requirements.txt，内含 PyTorch 2.12.1 和 torchvision 0.27.1。运行时要求对应的 CPU 构建，见 candidates.json 的 versions。前端已经构建，推理不需要 Node 或联网。

~~~powershell
python -B -X utf8 course/freeze.py
python -B -X utf8 course/app.py
~~~

打开 [识物首页](http://127.0.0.1:8795/) 或 [原研究室](http://127.0.0.1:8795/#/study)。Ctrl+C 停止。端口被占用时，运行前在当前终端设置 $env:GROCERY_PORT='18795'，再访问对应端口。旧工程入口保留用于备份，请勿同时抢占 8795。日志、数据库、足迹图片和备份密钥只写入 course/local，初始为空。默认不自动保存，足迹支持手动保存，设置中可选自动保存、是否保存图片、隐私模式及语音。不会自动导入旧数据库。

~~~powershell
python -B -X utf8 course/app.py shared/archive/GroceryStoreDataset-master/dataset/val/Fruit/Avocado/Avocado_003.jpg
python -B -X utf8 course/app.py shared/archive/GroceryStoreDataset-master/dataset/val/Fruit/Avocado/Avocado_003.jpg DeiT-A42
python -B -X utf8 course/check.py
python -B -X utf8 course/parity.py
python -B -X utf8 course/qkv.py
python -B -X utf8 course/verify_results.py
~~~

check.py 使用临时数据库，验收六模型同图、F42 主干计算复用、两种日常模式与原版预测一致、异常请求、足迹、29 图开发批测和正式重跑保护。parity.py 比对迁移前的 27 组开发集参考。verify_results.py 从逐样本导出重新核算。使用单独端口和临时数据目录启动验收实例后，可执行 `python -B -X utf8 course/browser_test.py 18795` 核验综合表与源文件一致，并验收各实验页面。另可运行 `python -B -X utf8 course/recognition_browser.py 18795`，用 Chrome、Playwright、模拟摄像头与语音接口检查上传、重新识别、裁剪旋转和批量识别。可在独立终端执行以下自主注意力单测。

~~~powershell
Push-Location shared/archive/GroceryViT
python -B -m pytest -p no:cacheprovider -q tests/test_attention.py
Pop-Location
~~~

## 页面

|入口|用途|
|---|---|
|[识别](http://127.0.0.1:8795/#/scan) 与 [简易模式](http://127.0.0.1:8795/#/easy)|单张上传、相机、旋转裁剪、两种日常模式、Top-5、粗类回退、拒识与语音。普通识别页可选择多张图片逐张执行，结果在本页查看。语音需本机已安装中文语音包。|
|[同图对比](http://127.0.0.1:8795/#/study/1)|选择至少两个模型，查看即时预测、参数和文件大小。每行耗时包含解码、变换、主干及分类计算，首次加载单独计入单张识别的全程耗时。共用主干只运行一次，其耗时计入各对应模型的行。|
|[研究室](http://127.0.0.1:8795/#/study) 与 [实验中心](http://127.0.0.1:8795/#/study/2)|研究室综合表可切换细类、粗类、单种子和多种子，分别展示官方分类、web_v2 跨域与未知误接收、CPU 耗时。ResNet18 无 web_v2 封存结果，耗时引用历史 P6。早期基准可展开查看原 M1–M5 图表。实验中心按阶段、数据集和指标查看及导出训练曲线、混淆矩阵、风险覆盖与历史实验。|
|[测试中心](http://127.0.0.1:8795/#/study/3)|开发验证 296 张或 29 张重复错例。单任务运行，显示进度、细类正确/错误、耗时和指标。可取消，已完成与取消记录均用唯一文件名保存。官方与 web_v2 已有正式结果，Web 拒绝重复执行，无调参入口。|
|[错误案例](http://127.0.0.1:8795/#/study/4)|查看 29 张 Grid 重复错例及网络已知类错误，按 Melon、Yoghurt 等筛选。插画仅用于图鉴与识别结果。|
|[技术决策](http://127.0.0.1:8795/#/study/5)|沿问题、改进、实现、结果、利弊和决策追溯实验。|
|[足迹](http://127.0.0.1:8795/#/journal)|查询、导出、纠错和删除已保存记录。图鉴、收藏、语音与无障碍设置继续使用原站。|

## 文件与资源

- [模型核验](course/audit.md)、[模型选择与正式评价](course/selection.md)、[证据索引](course/evidence/index.json)。
- shared 提供模型推理、评价、任务、站点和公共资源。shared/site 是原 Vue、FastAPI 与 SQLite 站点的集成版，shared/web 是研究室新增页面。shared/archive 的历史目录名用于保持锁定路径兼容。提交包仅提取运行必需文件和证据。大权重已包含，无需访问原训练目录。course/snapshot.json 记录发布快照摘要。请勿自动转换锁定文件行尾。
- 本地完整版保留原始封存记录。对外版本将 3 个 experts.json 中的 base 绝对路径相对化，重新生成部署清单及摘要。Stage5/source-candidates.json 保留评测时的原清单，原协议摘要与评测回执对应。未改变模型张量、变换、门限、类别映射或统计。official.py、network.py、baseline.py 是正式流程证据，未携带完整历史输入，不是日常测试入口。
- 数据来源为 [Grocery Store Dataset](https://github.com/marcusklasson/GroceryStoreDataset/tree/fc80ba90f803d79d0383df52c5a4ac5de99ff6fc)，附原许可和引文。附开发集原图。完整训练和官方测试数据可从该版本取得，按原相对路径补入 shared/archive/GroceryStoreDataset-master/dataset/train 与 test，使用 manifest 核对；请不要覆盖已有数据。网络照片的原始链接、署名、许可、哈希和来源组在 shared/archive/GroceryViT_V3.2_Core/web_v2/release/manifest.csv 中，仅收录展示所需的已知类原图，不打包抓取池。各图遵循各自许可。
- 本地完整版和 GitHub 最终工程还提供 project 研发入口及 [后续清单](project/README.md)，独立压缩包不包含 project。原工程备份、训练中间文件、私人数据和历史缓存不随仓库发布。

从最终 GitHub 检出目录可以运行 `python -B -X utf8 package_course.py` 重建独立 ZIP。首次部署请先安装 shared/requirements.txt 中的依赖。 ZIP 包含编译好的原站前端，从源码构建可在 shared/site/frontend 运行 `npm ci` 和 `npm run build`。
