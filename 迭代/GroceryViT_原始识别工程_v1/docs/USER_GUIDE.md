# 识物 · 本机使用指南

## 打开应用

在 GroceryViT 目录双击 [start.bat](../start.bat)，保留启动窗口。应用初始化 SQLite、核验并加载默认权重，健康检查通过后打开 [识物](http://127.0.0.1:8795/)。首次加载模型可能需要十几秒。双击 [check.bat](../check.bat) 可检查 15 份权重、插画、数据库、默认模型和网页构建。用 [stop.bat](../stop.bat) 结束本项目服务。再次启动时沿用已保存数据。

PowerShell 命令在 GroceryViT 根目录执行。

~~~powershell
.\check.bat
.\start.bat
# 可在第二个终端运行
.\stop.bat
~~~

若端口已占用，可在同一终端将 $env:VISION_PORT 设为其他空闲端口再运行启动与停止命令。VISION_STORAGE 可另设数据目录，启动和停止必须指向同一位置。不要让多个进程共用同一数据目录。后台不需要浏览器弹窗时用 .venv/Scripts/python.exe start_app.py --no-browser。只监听本机回环地址。

## 日常操作

1. 首页选「开始识别」，选择或拖入一张照片，或授权浏览器使用摄像头后拍照。一次只拍一件，尽量清晰、居中。支持静态 JPEG、PNG、WebP，最大 12 MiB、1600 万像素、任一边不超过 8192 像素。
2. 可顺时针旋转，或点「手动裁剪」拖出矩形。也可输入左、上、宽、高再应用。坐标相对于旋转后的原始像素。再次裁剪时以完整旋转图为基准。预览框只代表取景范围。
3. 点「开始识别」。确认具体商品、仅确认大类和建议重拍是三种不同输出。展开模型候选查看前五项和分数。分数不保证正确，食品安全、过敏原和药品请另行核实。
4. 默认手动保存。点「保存记录」后可纠错、写备注、收藏记录。签名在当前服务进程一小时内有效。未保存时离开页面会丢失本次结果。关闭保留原图后仍可查看结果，但不能从足迹重识别。保留原图时会保留 EXIF 和裁剪外内容。
5. 「足迹」按本机日期、商品名、模型或备注查找，支持翻页和排序。筛选后的 JSON、CSV 导出包含所有匹配页。JSON 含完整候选和最新纠错，CSV 是便于查看的摘要。重新识别使用当前模型和原来的旋转、裁剪设置，保存时生成新记录。删除需确认。
6. 在「图鉴」按中英文名、大类或具体品种筛选，点爱心收藏。商品详情的相关预测按细类第一候选匹配，包括曾回退或拒识的记录。收藏记录和收藏商品独立管理。
7. 「简易模式」支持键盘 Tab、Shift+Tab、Enter、空格及大按钮。「设置」可改字体、对比度、动效、本机语音、语速与播报。启用语音后，简易模式会主动朗读结果或错误。浏览器未提供本地中文语音时会提示，请在操作系统安装语音包。点「保存设置」生效。
8. 「研究室」可切换模型、种子和分类层级，导出当前图表 PNG 或下载对应实验 JSON。候选和案例来源见 [模型接入说明](MODEL_INTEGRATION.md)。

## 数据和备份

本地用户数据在 storage。隐私模式阻止新识别结果持久化，关闭自动保存。已有足迹、手动收藏图鉴、已下载的导出和备份仍在。对多人共用的系统账户，请注意同一账户内其他程序仍可读取本地文件。

「设置 → 备份 ZIP」下载完整业务数据和原图。ZIP 未加密，请安全保管。恢复会替换业务数据，先验证签名、表和原图哈希，再在 storage/exports 保留恢复前快照。恢复需要生成备份时的 storage/backup.key。迁移时先停止服务，私下单独复制该密钥到新安装的空 storage 目录，再启动并导入 ZIP。丢失密钥后不能直接恢复签名备份。不要把旧密钥覆盖到已有其他用户记录的目录。完整离线迁移可在停服后复制整个正式数据目录，不复制 service.json。清空足迹不会删除已有备份。

## 环境复建

当前 Windows 实机使用现有 .venv，无需重新安装。另机需同时迁移本地模型文件，Git 本身不含大权重。保留 results/runs/p4-v1/M*/种子/weights.pt 以及已跟踪的 configs、results、src、scripts。浏览器自动化另需相邻 GroceryStoreDataset-master/dataset 和已安装 Chrome。

以下仅供新建环境。使用 Python 3.13.9、Node 24.14.0、npm 11.9.0，详见 [实际版本](tests/versions.log)。CPU 版按原项目方式安装匹配的 PyTorch wheels。

~~~powershell
py -3.13 -m venv .venv
.venv/Scripts/python.exe -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python.exe -m pip install -r backend/requirements.txt
Set-Location frontend
npm ci
npm run build
Set-Location ..
.\check.bat
.\start.bat
~~~

修改前端后重新执行 npm run build。若构建目录不存在，启动器尝试在 frontend 下执行 npm ci 和 npm run build。安装依赖可能需要访问软件包仓库。日常操作使用本地资源。
