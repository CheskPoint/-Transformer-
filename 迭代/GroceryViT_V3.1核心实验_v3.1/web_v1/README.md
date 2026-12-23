# GroceryViT 网络图片测试 v1

[逐图报告](report.html) · [图片及标签清单](web.csv)

来源为 [Nattakarn/fruit-and-vegetable-image-recognition](https://huggingface.co/datasets/Nattakarn/fruit-and-vegetable-image-recognition/tree/dcd4a762672597eb73c630fc9017e8ae93401dc7/data) 的 test 分片。清单记录原文件链接、从零开始的行号、来源标签、项目细类及图片 SHA-256。保留原始图片字节。未核实逐图转载授权，仅供本地研究。

按标签和图片内容人工筛选，先固定清单再运行模型。每类 4 张，共 18 个细类、17 个粗类。甜椒按明确颜色分为红、绿两类。排除品种无法核实的苹果、梨等及多色混合甜椒。未覆盖品牌包装。样本不代表 81 类全量性能或手机实拍表现。无法排除与预训练语料重叠。

与官方训练、验证和测试图像对照，未发现 SHA-256 重复或 64 位水平 dHash 汉明距离不超过 6 的近似图。未用官方测试集表现选图、训练、调参或校准。

在 V3 根目录执行 python evaluate_web.py 会复用已有匹配结果。真实拍摄另用 real_v31.csv 和 extra_test。

细类准确率与 Macro-F1 使用所有图片的校准后细类第一候选，Macro-F1 仅平均有样本的类别。细类正确覆盖率、错误输出率及正确输出率均以 72 为分母。粗类输出只在粗类层级判对错。总体覆盖率为输出任一层级结果的比例。
