# GroceryViT 跨域验证交付

**数据与协议已封存，尚未正式评价。** [技术决策和版本表](复盘.md) · [逐图审核](review.html) · [发布清单](release/manifest.csv) · [网络协议](PROTOCOL.md) · [锁文件](release/protocol.json) · [原实拍协议](../runs32/Stage5/第五阶段交付.md)

|用途|图片|来源代理组|Commons|Open Images|覆盖|
|---|---:|---:|---:|---:|---|
|已知留出|130|106|115|15|35 个细类，26 个父类，常规 60、相似 40、复杂 30|
|未知留出|40|40|21|19|草莓 12、葡萄 10、西兰花 6、红毛丹 5、蓝莓 4、火龙果 3|
|预留校准|30|29|17|13|18 个细类，本版禁用拟合|

入选图片 47,885,635 字节。已知留出含 Melon 19 张，其中 Cantaloupe 5、Galia 2、Honeydew 4、Watermelon 8。另有 Orange 7、Mango 8。**没有经核实的 Yoghurt 或其他包装 SKU**。主要混淆的两个甜瓜品种共 7 张，不能据此确认专家的推广价值。照片包括市场、货架、切开、手持、强光、遮挡、局部和棚拍风格，无已确认电商渠道图片。未知类限蔬果，来源差异与品类差异混杂。

## 审核依据

1. classes.csv 中 81 个 ID、类名和父类逐项核对候选锁。用来源标题、描述或人工框标签与图像互证。拒收标题写 Galia 而描述写 Casaba、标为橙子却说明为青柠、混放主体不明确的图片。Yoggi Yalla、散装酸奶或未确认口味与版本的 Arla 不强贴 SKU。品种依赖来源及目视证据，未经采购记录或第二位标注者独立确认。
2. [候选署名表](release/credits.csv) 有 518 份元数据。[入围复核](release/screen.csv) 209 张，按作者跨集合冲突排除 9 张，余 200 张。未入围的仅作暂存，无双人审核。Fruits-360 的 46 张受控背景候选全部未入选。draft、draft2、draft3、history 是中间文件，引用以 release、tables 为准。相同作者按一个实体代理组隔离，无法证明不同账号所摄商品实体完全独立。保留原实拍协议。
3. [历史筛查](staging_history.csv) 覆盖训练 2640、验证 296、官方测试 2485、iconic 81、web_v1 72，共 5574 张，SHA-256 精确重复 0，近似触发 3 张。[内部筛查](staging_pairs.csv) 518 张两两比对，精确重复 0，近似触发 4 对。触发均为未入选白底候选。EXIF 修正后的原图、水平镜像和中心 80% 裁剪，64 位 dHash ≤6 或 pHash ≤8 即标记。历史端用原图，内部两端均扩展。入选 200 张对历史最小距离分别 9、10，内部最小 11、12。仍可能漏检重裁、同物换角度和跨账号转载。[指纹](fingerprints.py) · [全池筛查](pool_audit.py) · [清单审核](audit.py) · [只读笔记](audit.ipynb)
4. pool 保留站点提供的 JPEG 和 Open Images 发布版本，禁止直接按目录批量评价。原图与下载 URL、落地页、许可、作者、署名和实际 SHA-256 分列。Open Images 的 sha1_original 字段用 md5: 前缀标识上游 OriginalMD5，下载校验统一用 sha256。CC0 35 张、CC BY 86 张、CC BY-SA 79 张。逐图保留署名、许可和改动说明，衍生材料核查同方式共享要求。未对外发布，来源记录不能证明第三方权利全部清理。参见 [Commons 复用指引](https://commons.wikimedia.org/wiki/Commons:Reusing_content_outside_Wikimedia)、[Open Images 元信息](https://storage.googleapis.com/openimages/web/download_v7.html)、[Fruits-360 试选来源](https://github.com/fruits-360/fruits-360-100x100)。

## PowerShell

在原环境运行以下只读检查。

```powershell
Set-Location -LiteralPath 'C:\Users\local-user\Desktop\课程实践\GroceryViT_V3.2_Core'
python -B -X utf8 .\web_v2\verify.py
python -B -X utf8 .\web_v2\protocol.py Check
```

封存摘要为 218fdbfaa5f9cc229ada86a3af1234b7f2a715487b053b0e8c3cc900902962f7。图片解码、哈希、集合隔离、221 个历史来源摘要、分类头均值复算、Stage5 的 51 个文件及运行版本、两个补充模型的权重和配置摘要均通过。无确认开关的 Evaluate 已被拦截。未验证正式前向、端到端统计写盘与实际推理耗时。

**以下仅供用户确认后在同一目录执行，本次没有运行。**

```powershell
python -B -X utf8 .\web_v2\protocol.py Evaluate --confirm-evaluation
```

预计 170 张 × 9 个实例，共 1530 次独立 CPU 前向。校准集不进模型。诊断模式共享同实例同图的 logits。结果只写入新的 release/results。
