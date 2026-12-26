# 应用架构

Grocery Vision 是本地单用户模块化单体。start_app.py 创建仅绑定 127.0.0.1 的套接字，初始化数据库和 FastAPI，启动 Uvicorn，验证健康端点后打开浏览器。已占用时不杀进程。停止请求校验服务名称、地址和仅本机文件记录的随机令牌。持久化数据与启动令牌不进入 Git。

- frontend/src 使用 Vue 3、TypeScript、Pinia 和散列路由。Home 为入口，Scan 与简易模式共用同一识别流程，Result 与 Correction 在历史中复用。Atlas、Journal、Settings 与延迟加载的 Study 分别处理图鉴、足迹和收藏、偏好及研究图表。
- backend/app.py 处理本机 Host 和同源检查、写入请求头、文件大小、参数校验及业务接口。backend/store.py 管理 SQLite 事务、备份、缩略图和去重。backend/research.py 按注册模型读取实际 P4–P6 文件。无公网服务、账号、外部推理或遥测。
- model_registry/service.py 复用 src 的分类器、预处理和分级逻辑。一次仅接受一个推理任务，在工作线程执行，超时后底层前向可能仍运行，互斥锁防止叠加。模型缓存上限两个。普通查询独立处理。
- 原图先在浏览器内预览。识别提交原始二进制与旋转裁剪参数，服务器在内存解码。返回带时间戳和签名的结果，保存时再按设置附带匹配原图。隐私模式不签发可保存票据。应用不使用临时上传目录。
- 扩展到联网或多用户前，需新增认证授权、租户归属、TLS、密钥管理、配额、跨进程同步和隐私审查。当前同源与本机限制不替代身份认证。

[接口](API.md) · [存储](DATABASE.md) · [推理](MODEL_INTEGRATION.md) · [设计](DESIGN_SYSTEM.md)
