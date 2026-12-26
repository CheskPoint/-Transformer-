# GroceryViT V3.2 第三阶段运行说明

只完成准备和功能测试。尚未训练真实 S3 分类头。官方 val 已反复用于模型选择、早停及温度和阈值搜索，所有结果只作开发验证。第二阶段已看过的 test、web_v1 不参与筛选。

## 在 VSCode PowerShell 中运行

在本工程下操作。默认动作 Check 仅读取 F42 和缓存，创建随机细类头用于计数，不执行优化器更新。脚本只使用本机 CPU，四线程。应先选择已安装 torch、timm 等依赖的 Python。

~~~powershell
Set-Location ".\迭代\GroceryViT_V3.2核心工程_v3.2"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\V32-Stage3.ps1 -Action Check
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\V32-Stage3.ps1 -Action Test
~~~

正式训练由用户手动发起。五组顺序运行并自动汇总。每次使用新的批次目录，不覆盖旧结果。以下命令尚未用真实训练数据执行。

~~~powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\V32-Stage3.ps1 -Action Train -Batch Stage3_42 -Seed 42
~~~

查看汇总。Summary 不加载权重也不训练。CSV 的比率为 0 至 1，时间为秒，ms_per_sample 除外。

~~~powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\V32-Stage3.ps1 -Action Summary -Batch Stage3_42
Import-Csv .\runs32\Stage3_42\summary.csv | Where-Object mode -eq 'raw' | Format-Table experiment,fine_accuracy,multi_accuracy,sibling_errors,F42_net,gap
Import-Csv .\runs32\Stage3_42\summary.csv | Where-Object mode -eq 'grid' | Format-Table experiment,fine_accuracy,fine_ece_10,base_fine_correct_coverage,base_wrong_rate,base_coverage
~~~

只有候选有价值时才手动复验。以下仅以 Sibling 为例，Linear 自动加入作为同种子对照。模型可选 Linear、Cosine、Sibling、Projection、Projection-Sibling。原始 JSON 保持 seed 42，替换种子使用命令参数。

~~~powershell
python -B stage3.py train --out runs32/Stage3_43 --seed 43 --models Cosine Sibling
python -B stage3.py train --out runs32/Stage3_44 --seed 44 --models Cosine Sibling
~~~

单独对选定的头比较 HierFusion。将 Source 替换为实际筛出的目录。每次从冻结后的当前细类投影重建训练库，只使用官方训练集，不复用 F42 空间的检索库。固定 K=10、α=0.2，父类内独立检索。comparison.csv 同时列出该头与融合版本。训练集自检索会泄漏真值，融合结果的训练差距列留空。核心头都独立报告训练差距。

~~~powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\V32-Stage3.ps1 -Action Compare -Source .\runs32\Stage3_42\S3-Sibling -Batch Stage3_Sibling_K10
~~~

### 独立实拍

复用 extra_v32.csv 表头，另建 photos_s3.csv。将已核验的 extra_val 和 extra_test 放在同一清单，按商品实体与批次隔离，不使用官方或已看过的网络图片。path 相对 CSV，fine_id 用官方整数，source、entity、batch、license 填真实信息，verified 仅接受 yes、true 或 1。SHA-256 检查跨集及官方清单重复，不能识别近重复。实拍若没有已有缓存，必须提取新图像特征。因此 External 单独要求 -ExtractExtra，仅处理指定集合，不重新拟合任何温度或阈值。该入口评估基础 S3 头，未实现组合检索版本的实拍部署。

~~~powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\V32-Stage3.ps1 -Action External -Source .\runs32\Stage3_42\S3-Sibling -Batch Stage3_PhotosVal -Extra .\photos_s3.csv -Split extra_val -ExtractExtra
~~~

仅在选定模型、独立验证完成且决定冻结方案后，才进行一次最终实拍评价。

~~~powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\V32-Stage3.ps1 -Action External -Source .\runs32\Stage3_42\S3-Sibling -Batch Stage3_PhotosTest -Extra .\photos_s3.csv -Split extra_test -ExtractExtra
~~~

## 实现与控制变量

五份 JSON 位于 configs/stage3，专供 stage3.py。以原 V32-Base 为共同配置，stage3_fine_only 标志阻止误用旧 main.py 的共享投影训练入口。使用 stage2.inputs 校验 F42 权重、标签、数据清单、特征键、验证分片 SHA 和 logits，按训练索引读取旧 2640 个张量到内存。冻结后共享的 h 是原始 CLS + PatchMean 经过 F42 已训练 LayerNorm 的 768 维向量。缓存异常直接停止，不调用主干补提。旧逐图训练缓存没有逐文件 SHA，仍需信任原缓存来源。

|实验|细类头|细类独立投影|Sibling 权重|训练参数|
|---|---|---|---:|---:|
|Linear|Linear，偏置初值 0|无|0|62,289|
|Cosine|Cosine|无|0|62,208|
|Sibling|Cosine|无|0.25|62,208|
|Projection|Cosine|768→256→768|0|457,984|
|Projection-Sibling|Cosine|768→256→768|0.25|457,984|

相同种子下复用同一初始化规则和相同初值 W ~ N(0, 0.02²)。不复制 F42 细类权重。独立随机数生成器生成每轮相同的样本排列，不受 Dropout 消耗影响。投影为 h 加上 LN → Linear → GELU → Dropout(0.1) → Linear 的输出，再 L2 归一化。末层权重标准差 0.0001，偏置为零。细类投影只接收 detach 后的 h。训练粗类 logits 只计算一次，验证直接复用第一阶段原始粗类 logits。验证每种温度的父概率与原粗类 softmax 和最终细类聚合一致。F42 粗类和主干不在优化器内。实际部署参数量不包含被替换的原细类头。

沿用原 Cosine、Projection、Grocery.loss、training_loss、AdamW 及 Warmup + Cosine。分类总损失为联合层次 NLL 加 0.5 倍辅助细类交叉熵，再按配置加兄弟类损失。兄弟类项只平均有效多子类样本，使用 logits 除以 32 后的余弦分数，m=0.2。无有效样本返回可导零。禁止混合标签、ArcFace、SupCon、解冻、LoRA、EMA 和共享投影进入核心配置。顺序训练每组最多 30 轮，batch 64，LR 0.001，weight decay 0.001，2 轮预热，裁剪 1.0。按未校准验证 Fine Top-1 严格提高保存最佳轮，持平取最早，连续 5 轮未提高早停。每组上限相同，实际轮数可能不同。中断后换新目录重新运行，未实现 S3 轮内续训。

## 结果解释

- raw 取 Tf=Tc=1。fixed 取 F42 锁定温度 2、1。grid 复用九点网格优化验证 NLL，要求粗类温度与 F42 一致。各温度均独立应用 Base 阈值搜索，另存固定 F42 阈值 0.98、0.4。若策略不可行，阈值置 2 全拒识。Utility2 只使用已注册主约束。Singleton 只在同一 Base 阈值上统计折叠结果。无标签推理只用 logits 和已锁定规则。
- 先比较 raw，再看 fixed 和 grid。F42 配对基准在 raw 下使用未校准 F42，在其余模式使用 F42 已锁定温度。Linear 及同因素对照按相同模式配对。McNemar 双侧精确检验和 2000 次逐图配对 Bootstrap 输出准确率差置信区间，未做多重校正，不能消除验证集选择偏差。parent_correct_acc 使用粗类 Top-1 命中作为条件。多子类逐父类结果见 parents.csv。
- risk.csv 是细类置信度排序的同覆盖率错误风险，并列取平均。policy_risk_at_293 为可行分级阈值恰好输出 293 张时的最低选择性错误率，无法达到时留空。分类风险和分级输出风险不可混报。
- 每组有 history.csv、training.png、norms.json、best_head.pt、locked.json、results.csv/json。每种模式有逐样本 samples.csv、changes.csv、两级混淆矩阵、predictions.pt、risk.csv、metrics.json 和开发集阈值表。变化值 +1 是纠正、−1 是新增错误。训练曲线以 eval 模式的基础损失比较，含间隔的训练目标另记 objective。
- source.json 记录两套共享缓存读取、预检耗时和范数。每行的缓存时间是该批共享值，不能按行相加。val_inference_s 是整批缓存特征细类前向时间，融合时含查询，不含主干、读取和拟合。wall_seconds.txt 是 PowerShell 进程墙钟。磁盘上的 best_head.pt 只含独立细类分支，依赖原 F42，不适用于旧 main.py predict。
- 固定输入张量合计 9,019,392 字节，约 8.60 MiB。F42 参数约 84.5 MiB，最大细类头约 1.75 MiB，含梯度和 AdamW 两个矩约 7 MiB。还需 Python、PyTorch、F42 检查点、临时张量和绘图空间。现有旧缓存读取受文件系统影响，不估算正式训练耗时。
- 仅当重复种子显示同父类错误和准确率稳定改善且校准、输出风险可接受时，优先保留简单 Cosine + Sibling。若同父类混淆仍突出，再单独评估多子中心 ArcFace、具备可训练投影的 SupCon，最后考虑 MultiQuery。SupCon 无正样本时梯度为零，固定向量本身无法优化。MultiQuery 必须使用原始 Token。518 下按 1370×384 个数/图估算，FP16 训练约 2.59 GiB、验证约 0.29 GiB；现有池化缓存无法恢复 Token，需要额外 2936 次图像级主干提取，先另测 CPU 成本。当前未启用上述候选。

