# 研发分支

此目录运行独立的模型研发代码，直接使用 ../shared 中的冻结底座、数据与推理接口。源码和配置允许在 project 内修改，重新训练、实验日志、校准结果和产品数据只写 project/runs、project/runs32、project/local 或新建的研发目录。不要在共享归档中启动训练，也不要原地改写大文件。归档与旧备份中的大文件可能是同一 NTFS 文件的硬链接。新的共享版本应另建路径并只变更研发入口；课程提交包保留独立副本。

在 project 目录运行（Windows PowerShell）。

~~~powershell
python -B -X utf8 app.py
python -B -X utf8 app.py ../shared/archive/GroceryStoreDataset-master/dataset/val/Fruit/Avocado/Avocado_003.jpg F42
python -B -m pytest -q -p no:cacheprovider tests/test_core.py tests/test_v32.py
python -B -X utf8 stage3.py check
~~~

服务默认监听 127.0.0.1 的 8796 端口，使用 project/local。识别、研究室概览、收藏与足迹和公共实现共用。新增研发结果使用 project/evidence/index.json 声明，每条应包含 stage、split、title、source、file、sha256，文件必须放在本目录 evidence 内，UTF-8 CSV 或 JSON。研发记录不自动进入课设。

## 资源与代码

- 工作区完整版保留 shared/archive 下五组源数据，含 V3 的 weights、runs/feature_cache，V3.2 的 runs32、Stage4_full、web_v2、候选配置、未采用方案，旧网站与早期实验。项目侧独立保留 src、configs 和阶段脚本。stage3.py check 使用共享阶段一校验集缓存和 V3 训练特征，验证时无需重新训练。
- 最终发布版不携带研发过程目录或旧缓存。若需执行 stage2/3 缓存复核，从本地归档按原相对路径接入 GroceryViT_V3/runs/feature_cache，以及 GroceryViT_V3.2_Core/runs32/Stage1_01 的 cache32 和 V32-Base。不要覆盖现有锁定文件。阶段四全量空间特征按需接入新的研发目录，未附上数 GB 缓存。旧报告脚本需要对应研发阶段的输出树。缺少这些资源时不应把失败当作实验结论。
- 完整数据获取地址和版本见根目录说明。预训练底座使用 timm 的 vit_small_patch14_dinov2.lvd142m 与 deit_tiny_patch16_224.fb_in1k。可用本机原权重，并将路径传给研发训练命令的 --weights。不要在推理时下载或替换冻结权重。

## 研发清单

|方向|现有实现|待核实事项|
|---|---|---|
|检索、KNN、原型、OOD|src/retrieval.py、risk.py、utility2.py 和对应 V32 配置|未知类误接受、跨域风险及额外内存|
|Cosine、Sibling、Projection、ArcFace、SupCon|src/stage3.py、losses.py 与 configs|等预算比较和多种子稳定性，保留负结果|
|局部池化和专家|src/local_pool.py、pooling.py、spatial.py|MultiQuery 代价、同父类错误与专家过拟合|
|Adaptive TTA、LoRA、EMA|src/views.py、adapters.py、train.py|推理预算和迁移收益，尚无统一部署验证|
|目标域适配|stage4_domain.py、校准配置和历史协议|按实体与采集批次隔离目标域，当前没有独立门店确认|
|OCR|尚无识别模块|待评估文字可读性、品牌与口味，不声称已有 OCR|
|产品系统|共用网站、语音、图鉴、SQLite、备份和任务状态|用户试用、权限与分发测试另行安排|

