# 本机 API v1

[OpenAPI 文件](openapi.json) · [运行时接口描述](http://127.0.0.1:8795/openapi.json)

基地址为 http://127.0.0.1:8795/api/v1。正常响应的 data 字段承载业务值，错误响应为 error.code、error.message。图片、导出和 ZIP 直接返回文件内容。所有写操作必须携带 X-Vision 请求头，值为 1。浏览器需同源，禁止跨站调用。二进制请求提交原始文件字节，不用 multipart。除二进制外使用 UTF-8 JSON。

|方法与路径|约定|
|---|---|
|GET /health、/models|应用版本、设备和默认模型状态，模型注册表列出权重摘要及加载状态|
|GET /categories、/products、/products/{idx}|官方大类和双语品种。id 从 0 开始，产品 parent 指向大类|
|POST /recognize|原始图像字节，查询 model、rotation、crop。角度为 0/90/180/270，裁剪为逗号分隔的 x,y,w,h。返回 result 和 signature|
|POST /records|提交原封不动的 result、signature，另可传入原图 Base64 的 image。仅签名有效且与摘要匹配时写入，201 返回 UUID。结果保存上限一小时，服务重启后旧签名失效|
|GET /records|q、category、product、day、offset、old、starred、page、limit。日期为 YYYY-MM-DD，偏移为浏览器 getTimezoneOffset 分钟数。页码从 1 开始，每页 1–100 条，返回 items 和 total|
|GET、PATCH、DELETE /records/{rid}|读取记录、更新 note（至多 1000 字符）、删除记录|
|POST /records/{rid}/corrections|提交实际品种 product，保留模型原预测|
|POST /remove、DELETE /records?confirm=true|前者提交 ids 数组批量删除 1–500 条，后者清空历史|
|GET /images/{key}|按哈希读取已引用原图，thumb=true 读取缩略图|
|GET、POST /favorites|读取列表或提交 product、record 二选一。DELETE /favorites/{idx} 使用收藏行 ID|
|GET、PATCH /settings|读取 value、size、count，写入完整偏好对象。隐私模式会关闭自动保存|
|GET /experiments?model=M4_43|选定运行的训练、指标、混淆、速度、案例、来源。GET /cases/{name} 只允许固定案例 PNG|
|GET /export?fmt=json|可选 csv，沿用历史筛选，不受分页限制|
|POST /backup、/restore|下载 ZIP 或发送签名备份的原始 ZIP 字节，恢复后返回安全副本名|

错误包含 403 来源或隐私限制、404 资源不存在、409 重复或过期、413 容量超限、422 参数或解码错误、429 忙、503 模型异常、504 识别超时。GET 查询可以重试，保存请求请先查记录，避免把一次操作变成多次推理。

~~~powershell
$base='http://127.0.0.1:8795/api/v1'
Invoke-RestMethod "$base/health"
Invoke-RestMethod "$base/recognize?model=M4_43" -Method Post -Headers @{'X-Vision'='1'} -InFile 'photo.jpg' -ContentType 'image/jpeg'
~~~

上例只识别，不持久化。
