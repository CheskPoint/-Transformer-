# 识物测试记录 · 2026-12-13

Windows、Python 3.13.9、PyTorch CPU、Chrome 158.0.8127.109。服务正式端口 8795，浏览器测试用 8876，进程重启用 8877。修改和清空数据的测试均使用独立 SQLite 与文件目录。实际版本见 [环境日志](tests/versions.log)。

|检查|实测结果|证据|
|---|---|---|
|模型及环境|15 份权重哈希、默认 CPU 加载、43 张大类及 81 张细类插画正确|[check](tests/check.log)|
|Python|45 项通过，含原 32 项与应用 13 项|[pytest](tests/pytest.log)|
|前端核心|搜索、插画索引、分数格式化 3 项通过|[Vitest](tests/vitest.log)|
|构建|严格 TypeScript 检查与生产构建通过。研究模块大于 500 KB，保留 Vite 提醒|[build](tests/build.log)|
|独立进程恢复|PID 18676 停止，PID 13260 读回原始字节、结果、备注、收藏、设置|[restart](tests/restart.log)|
|Chrome|完整业务链、相机模拟、权限拒绝、拖放、旋转和裁剪、隐私、自动保存、备份恢复、图表导出通过，无捕获的 console error 或页面异常|[browser](tests/browser.log)|
|可访问性|axe-core 在 18 个页面状态运行 WCAG A/AA 相关规则，未报告违规。另测正文、次级文字、强调色、主按钮对比度均不低于 4.5。键盘进入简易识别，360 px 宽下测试 28 px 字体|[axe](tests/axe.json)|
|正式运行|首页 HTTP 200，M4_43 对一张 P5 商品图片细类输出 0，分数 0.9959565465，P5 为 0.9959565724，识别后记录数仍为 0|[production](tests/production.json)|

## 实际覆盖范围

- Python 对照 7 个真实样本运行组合，覆盖 M1–M5 和默认模型三种路由。与 P5 逐行对照粗细预测索引、温度校准结果和最终路由，分数绝对容差 2×10⁻⁵。检查损坏数据、超限、未知权重、忙状态、跨来源、签名篡改、重复提交、分页、排序、日期、按类过滤、图片去重、外键级联和隐私限制。
- Chrome 选择真实数据集照片，识别、保存、刷新、备注、搜索、收藏、纠错、下载 JSON、备份、清空测试历史、恢复、比对照片、重新识别、批量删除。另测自动保存纯结果和单条删除。研究室切换 7 个视图及不同种子，验证下载 PNG 文件头和 JSON 运行 ID。摄像头由 Chrome 虚拟视频设备提供画面，未用该画面充当正式识别证据。
- 备份测试覆盖 ZIP 多余路径、无效文件、写入异常时的事务回滚、恢复前自动备份。未进行全量安全渗透或压力测试。
- 实际启动、检查、停止、再次启动均已执行。正式目录只做非保存推理检查。测试数据与备份密钥未提交。

## 发现和处理

首次类型检查修复了搜索时误传 Ref。首轮浏览器检查发现空路由转换为商品 0，已区分空值。第二轮发现无实体 DELETE 请求被上传限制误拒，已放行无正文 DELETE。第三轮的摄像头等待代码与内容安全策略冲突，改成读取视频就绪属性，保留原安全策略。早期 Windows 本机连接关闭曾出现一次连接重置日志，最终完整运行未复现。截图检查后隐藏了重复原生文件控件，调整纸袋插画与保存按钮位置，增加占位文字对比度。旧端口 8765 被其他进程占用，保留该进程并统一修改为 8795。最终浏览器日志见上表。

## 复核命令

~~~powershell
$env:PYTHONUTF8=1
.venv/Scripts/python.exe -m scripts.vision_art --check
.venv/Scripts/python.exe -m pytest -q
Set-Location frontend
npm test
npm run build
Set-Location ..
.venv/Scripts/python.exe -m scripts.vision_browser
~~~

浏览器测试需 8876 空闲、已安装 Chrome、frontend/node_modules 和正式构建，使用 storage/e2e- 随机子目录。复核时会更新测试截图与 axe.json。另有 scripts/vision_restart.py，使用专门的 storage/restart-check-01 测试目录及 8877 端口，首次 seed 后停止服务，再启动后用 verify 对照。已留存测试证据，seed 拒绝覆盖此前期望文件。

## 截图

|页面|桌面 1440×960|移动视口 390×844|
|---|---|---|
|首页|[桌面](screens/home.png)|[移动](screens/mobile-home.png)|
|识别|[桌面](screens/scan.png)|[移动](screens/mobile-scan.png)|
|图鉴|[桌面](screens/atlas.png)|[移动](screens/mobile-atlas.png)|
|商品详情|[桌面](screens/atlas-5.png)|[移动](screens/mobile-atlas-5.png)|
|收藏|[桌面](screens/stars.png)|[移动](screens/mobile-stars.png)|
|简易模式|[桌面](screens/easy.png)|[移动](screens/mobile-easy.png)|
|研究室|[桌面](screens/study.png)|[移动](screens/mobile-study.png)|
|设置|[桌面](screens/settings.png)|[移动](screens/mobile-settings.png)|

另见 [真实识别结果](screens/result.png) 和 [隔离测试足迹](screens/journal.png)。移动截图来自浏览器视口模拟。此检查不构成全面无障碍符合性声明。
