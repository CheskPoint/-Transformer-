# HEGL-ViT 实现与实验边界

## 修改记录

|位置|V3.1|V3.2|
|---|---|---|
|main.py、config.py、options.py|命令行和旧模式|保留五个命令。v32=true 进入新增校验。calibrate --config 导入同结构权重并建立独立锁。predict --attention-map 保存最后一次前向的查询热图|
|model.py、pooling.py、losses.py|CLS、CLS 拼接均值或单查询、Linear|共享 embedding，增加多查询、残差投影、独立余弦头、间隔和对比学习|
|policy.py、risk.py、diagnostics.py|分级阈值、网格与连续温度|稳定对数融合、独立约束、折叠前后统计、风险前沿和 TTA 差值|
|retrieval.py、inference.py|分类与固定触发条件|训练库、原型、距离、冲突处理、逐样本自适应视图|
|features.py、train.py、adapters.py|懒加载逐图特征、验证集混淆参与采样|合并分片、验证复用、折外预测、训练损失采样、EMA、LoRA。历史 hard 重新训练也只读取训练信号|
|data.py、views.py、eval.py|Resize、旧实拍格式、基础指标|独立校准与未知集、等比视图、可靠性分箱、类别支持、分层与域外指标|

### 层次概率和效用

对于父类 g(j)，细类概率为 softmax(c/Tc)[g(j)] × softmax(f/Tf 在同一父类内)[j]。原始联合 NLL 已含粗类项。训练主损失为联合负对数似然加 aux × 全细类交叉熵。smooth 在辅助头生效。软标签按父映射求和，联合软交叉熵中的粗类部分等价于对该聚合软标签做交叉熵。

calibration 支持 raw、grid、nll、weighted、separate。连续优化用 LBFGS，T=exp(clamp(u,−3,3))，双精度计算。weighted 优化 NLLfine+(beta−1)×NLLcoarse，beta 可试 1、1.5、2。单视图独立温度的两个项可分离，改变 beta 未必改变最优解。separate 先固定 Tf 优化 Tc，再固定 Tc 优化条件项。多个视图或检索混合时两项可耦合。raw 仅指未缩放温度。cal_split 只允许 val、extra_val 或 calibration。bootstrap 为固定拟合温度后有放回重搜阈值次数，输出每次可行性及阈值，不估计训练不确定性。

utility=false 保留 Coverage−error_cost×WrongRate。开启时 J=wf×Cf+wc×Cc−error_cost×R，其中 Cf、Cc、R 分别是细类正确、粗类正确回退和错误输出占全体比例。Utility 示例为 1、0.5、3。fine_target、coarse_target 各默认 0.9。min_support 分级检查，wilson_floor 为双侧 95% Wilson 下界要求。min_coverage、min_fine、max_wrong 分别限制覆盖、细类正确覆盖、总错误率。margin 比较前两名差，entropy 为 H/log(K) 上限，agreement 为各层视图第一候选与融合候选一致率下限。singleton 在粗类可靠性和所有启用的证据门通过后提升唯一子类。before_fold 保留相同阈值下原始统计，分类 Top-1 不重写。

threshold_search.json 保存完整网格、可行标识和效用。pareto.json 是全部非空候选的覆盖率与选择性错误率前沿，含不满足约束的探索点。operating_points.json 在固定覆盖下限或风险上限取可达最佳值，不做插值。val_metrics.json 含细粗 Top-1、Top-3、宏平均、支持、混淆、风险序列、NLL、十箱 ECE、可靠性曲线点和多类 Brier。multi_accuracy 分母为全部真实多子类样本，multi_parent_correct_accuracy 只看细类预测落在正确父类的多子类样本。高置信错判统计线取 0.9。无样本的条件比率输出 null。

### 证据与自适应推理

branch 支持 classifier_only、knn_only、prototype_only、evidence_gate、probability_fusion。特征取共享投影后且分类 Dropout 前的向量，检索统一 L2 归一化。k 可试 3、5、10、20。vote 支持 uniform、cosine 和 temperature，分别使用等权、归一化 max(1+s,ε)、softmax(s/knn_temp)。prototypes 为 1、2、3，类别有 n 张时最多取 max(1,⌊n/2⌋) 个中心，对单位向量求均值或 KMeans 后再归一化。每类取最近中心。proto_weight 将原型分数按比例混入近邻证据，默认 0。alpha 是最终细类概率中检索分支占比，可试 0.1、0.2、0.3。粗类始终从最终细类求和。纯检索的分数没有分类温度，未独立验证前不可解释为准确率。

bank.pt 只含 train 和获准的 extra_train 的特征、标签、路径、哈希和聚类配置，加载后重建中心。不得在更换模型、预处理或投影后搬用旧库。锁中记录权重、配置和库哈希。Bank.query 的 exclude 接收每个查询的 SHA，训练集自查询必须传它，同哈希全部排除且重新计算原型。剩余数据缺类或 k 过大时报错。评估命令不提供训练集自评入口。

conflict 可为 ignore、fallback、reject。evidence_gate 默认要求细类投票相符，否则只能在粗类投票一致时回退。ood 是可同时指定多个门的字典。nearest、kth、mean_distance、prototype、predicted 均为 1−cos 距离上限，proto_margin 为次近类距离减最近类距离的下限。OOD 配置中的 0.4 只演示接口。已知类跨域错分与未知类检测分开报告。未知为正类，AUPR 用平均精度 AP，FPR95 取召回达到 95% 的首个 ROC 点。

tta 为 single_view、fixed_tta、adaptive_tta。triggers 是 confidence、margin、entropy、hierarchy、conflict、distance 的子集，任一触发即可。首次原图用未校准分布和原图检索证据，分别对应 trigger、trigger_margin、trigger_entropy、父子不一致、检索冲突和 trigger_distance。tta_views 可用 letterbox、zoom、local、flip、high。zoom 放大 1.2 倍，local 取左上 90%，high 用同权重 518 输入，低分辨率训练后须为级联重新标定。翻转遵守首次预测对应白名单。首次前向复用，检索只取原图。geometric=false 为算术平均，true 为联合细类对数均值后 softmax。温度通过最终融合流程拟合，不反馈给触发器。tta_delta.json 固定同一温度与阈值，比较首视图与完整流程，不能替代两个独立校准的实验。计时包含模型、证据和额外视图处理，不含首图加载与最终离线搜索。cached_first_view 为真时首视图走缓存，不能拿来代表部署延迟。

### 缓存、采样与模型

- cache 仅对冻结主干开放。V3.2 冻结且确定的验证集也会自动缓存。migrate 指向旧 feature_cache 父目录，按旧主干及清单键查找，旧文件缺少独立校验和，限可信旧目录。shard 默认 32，MQPool 用 8。half 开启时逐样本验证 FP16 回读误差，容差 atol=1e−4、rtol=6e−4。训练时恢复 FP32。分片先写 partial 再原子替换，缺少或不符 SHA 的分片重建。不要并发写同一缓存键。
- size 支持 224、336、518，动态位置插值由本地 timm 完成。aspect 支持 resize、center、letterbox，按 EXIF 转正后 RGB 和模型归一化。letterbox 额外通道只传递有效区域，骨干只读取 RGB，池化剔除全填充 Patch。骨干自注意力仍可能受填充影响。crop 开启轻度随机裁剪。flip_ids 是 labels.json 从零开始的内部细类索引白名单，默认为空，包装敏感商品建议保持禁翻。moderate 包含轻微仿射、亮度对比度、模糊及小面积擦除。
- views 包含原图。额外视图按 seed+1009×样本序号+视图号 固定，余数 1 做亮度对比度，2 做轻裁剪，0 做亮度对比度和白名单随机翻转。每轮从缓存抽取，不能视作每轮重新增强。训练读取 training_cache.json、validation_cache.json、bank_cache.json 和 history.csv 核对构建、读取、训练和验证耗时。构建时间含写盘，mmap 缺页也可能进入训练耗时。environment.json 与推理 performance 记录参数、进程内存和前向统计。
- folds≥2 为训练集按 SHA 分组的分层交叉拟合。每折仅重训固定表征上的新头，固定轮数，输出折外 logits。限制为单视图、冻结 CLS 或均值特征、无检索、无初始化续训、无目标域和 EMA。折外头与最终早停头不同，需另行验证迁移误差。balanced 开启训练类别频率反比采样。hard 按频率平方根和最近训练损失重采样，cap 截断。oof_run 可指定同训练清单的 CrossFit 目录，折外错例再加权。balanced 与 hard 互斥。
- fine_head 支持 linear、cosine、arc，coarse_head 支持 linear、cosine。余弦分数为 scale×单位向量点积，scale 可试 16、32、64。arc 的 centers 个子中心取最大相似度，训练时只对真类用 cos(min(π,acos(clamp(s))+angle))，建议 2 或 3 个中心，角度 0.1 或 0.2 弧度。
- sibling 是间隔损失权重。对有效多子类样本平均 max(0,sibling_margin+最大同父负类余弦−真类余弦)。仅配余弦或子中心头。supcon 是对比损失权重，同类为正样本，同父异类在分母加倍，温度 0.1。无正样本返回可导零，必须有可训练表征。mix 可选 none、image、cutmix、manifold，mix_alpha 默认 0.2。CutMix 最多替换四分之一面积并按裁剪实面积重算。manifold 在固定融合表征、投影前混合。图像混合禁用缓存和填充通道。所有混合与 arc、sibling、supcon、hard 互斥。
- pool 支持 cls、mean、attention、multi。后两者需要完整 Token。multi 在去掉特殊 Token 后做多头 softmax(QKᵀ/√d)V。queries 默认 4，heads 默认 4，position 可加二维坐标。拼接各查询经 Linear 后再拼 CLS，diversity 惩罚注意力行间余弦相似。观察热图不能证明因果。bottleneck>0 使用 LayerNorm → Linear → GELU → Dropout → Linear，可设 residual 和 normalize，与旧 projection 互斥。
- RegF1 使用 AdamW、分组 lr 与 head_lr、warmup、余弦衰减、clip 和 patience。rank>0 在最后 lora_blocks 个块的 attn.qkv 和 attn.proj 注入 (lora_alpha/rank)BA，lora_drop 默认 0.05。与缓存和解冻互斥。adapter.pt 含头及适配器，使用 src.adapters.load_adapter 在完全一致的基础权重和配置上恢复，merge 在 eval 下原位合并用于推理。生产预测优先用带锁完整权重。ema 取 0 关闭或 0.99、0.999，优化器更新后对可训练参数滑动平均，复制 buffers。普通权重决定早停，ema 子目录单独选最佳轮和校准。

### CPU 空间预算

按 F42 的 2640 张训练和 296 张验证、384 维 Token、1 个 CLS 估算。单视图 CLS+均值 FP32 训练约 7.73 MiB，验证约 0.87 MiB，训练三视图约 23.20 MiB。原始 Token FP16 的净负载为 N×(1+Patch 数)×384×2 字节。224、336、518 训练分别约 0.49、1.09、2.59 GiB，518 验证约 0.29 GiB。FP32 翻倍。518 的 8 张 FP16 分片约 8.03 MiB。还需预留归一化、临时文件、模型、优化器、映射页、梯度和检查点空间。每个独立运行都有模型快照。LoRA 减少可训练参数，真实时间以本机记录为准。

