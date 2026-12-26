# 识物开发前审计 · 2026-12-13

基线 main 982dc13，git status 无修改。递归检查仓库、相邻 GroceryStoreDataset-master（5717 文件）、环境和 Git 跟踪文件。原项目包含 configs、data、records、results、scripts、src、tests，未发现原生网站、数据库或 Node 工程。保留原 .venv，使用 Windows Python 3.13.9，系统包可见。torch 2.12.1+cpu，CUDA 不可用，torchvision 0.27.1、timm 1.0.32、Pillow 11.1.0、FastAPI 0.136.1、Uvicorn 0.46.0、Pydantic 2.12.5、Playwright 1.65.2、Node 24.14.0、npm 11.9.0。SQLAlchemy 与 Alembic 需补装，Chrome 和 Edge 均在。

- src/models.py 定义 M1 ResNet18、M2/M3 冻结 DeiT-Tiny、M4/M5 解冻最后一个编码块及 norm。M3/M4 双头，其余由细类概率聚合。src/formal.py 和 scripts/p4_train.py 负责训练。results/runs/p4-v1 下找到 15 份 weights.pt，沿用 scripts/p6_run.py 的纯状态字典加载方法，先核对 SHA-256 再以 weights_only=True 加载。
- results/audit/official-v2/labels.json 含 81 个细类与 43 个父类。src/transforms.py 执行 EXIF 方向、RGB、抗锯齿双线性直缩 224、除 255、ImageNet 均值和标准差。直接复用 src/selective.py、configs/p5.lock.json 的逐种子温度及 S4。
- P4 逐轮日志与验证表、P5 分类/校准/路由和混淆矩阵、P6 环境变化/效率/失败案例与 13 幅图可直接索引。M4 验证细准确率三种子 72.30%、73.99%、73.31%，按已锁主模型及验证值选择 M4/43。P6 实测 M4 CPU 单图前向中位数均值 15.54 ms，适合本地运行。未基于测试表现调参。
- 新增应用数据库、受控原图存储、本机 API、前端、原创插画和测试。旧训练与实验不改写，不运行新训练。分类模型没有检测坐标，浏览器取景与裁剪不表示定位。
