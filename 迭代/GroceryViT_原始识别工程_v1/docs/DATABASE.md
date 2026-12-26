# 数据库与恢复

SQLite 位于 storage/vision.db。由 backend/migrations/env.py 和 versions/initial.py 通过 Alembic 升级到 001，结构定义见 backend/schema.py。应用启用外键、5 秒忙等待、secure_delete，单进程写操作在同一互斥区及事务中完成。启动及备份时运行 integrity_check、foreign_key_check 和图片摘要核对。

|表|作用与约束|
|---|---|
|categories、products|官方索引为主键，products.parent 引用父类|
|model_versions、experiment_runs|模型种子键、权重摘要、最佳轮、实验来源|
|image_assets|SHA-256 唯一标识原始字节，记录相对文件名、正向尺寸与格式|
|recognition_records|每次推理独立 UUID，时间、模型、粗细预测索引、原图引用、备注和不可变预测 JSON|
|predictions|前五候选，记录及品种组合唯一|
|favorites|商品与记录二选一的外键，分别唯一|
|corrections|追加用户纠错和时间，展示最新项，不改原预测|
|settings|单用户偏好 JSON，由 Pydantic 校验|

外键、识别时间与图像引用建立索引。删除记录级联删除候选、记录收藏及其纠错，按剩余引用清理原图与缩略图。文件名固定为十六进制哈希加受控后缀，不使用上传文件名。原图保留原文件字节，缩略图为 JPEG。

ZIP 为逻辑快照，包含 data.json 和按哈希去重的原图。静态目录、模型和类别由应用及原实验管理，缩略图恢复时重建。清单经 HMAC-SHA256 验证，密钥单独保存在 backup.key。仅接受当前版本、无压缩且未加密的精确白名单条目，限制总有效载荷 240 MiB、清单 32 MiB、图片 10000 张，不调用通用解压。恢复前写安全快照，事务失败回滚并回收无引用文件。系统突然断电或磁盘损坏仍需离线备份。
