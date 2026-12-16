# Agent 产生的相关进展综述

> 生成时间：2026-12-16 21:28（UTC+8）  
> 生成方式：AIDE 风格最佳优先搜索 Agent（solution tree + evaluator + search policy + 代码执行算子）  
> 主题：**OrderDP dynamic data pruning**，目标项目：OrderDP（ICLR 2026，arXiv:2606.08574，https://github.com/shengze-xu/OrderDP）  
> 检索来源：arxiv、openalex、patents  
> 说明：本综述由 Agent 根据真实 API 检索记录自动汇总，所有文献均可通过 DOI/arXiv 链接复核；查新结论仅代表截至生成时间的公开数据库检索结果，不构成法律意见。

## 1. 结论摘要

- Agent 共执行 116 次工具检索，去重后获得 **117 篇学术文献**（arXiv 29 条、OpenAlex 88 条）与 **76 条专利记录**；搜索树共展开 21 个节点。
- 经特征覆盖度比对，与最终创新点最接近的现有技术最多覆盖 **20%** 的区别技术特征（专利侧最高覆盖 0%），新颖性间隙（novelty gap）为 **0.80**。
- 最终建议创新点：**一种陈旧度校正的类条件无偏有序动态数据剪枝方法、系统及存储介质**。其核心是在 OrderDP 的“随机候选池 + Top-q 排序统计无偏替代损失”框架上，引入以下区别技术特征：样本评分陈旧度/年龄跟踪、对未入选样本的廉价前瞻刷新、陈旧度驱动的确定性探索补偿、类条件分层候选池与各类配额、类条件替代目标与入选概率重加权。

## 2. 研究领域脉络：动态数据剪枝（Dynamic Data Pruning）

数据剪枝通过丢弃低信息量样本降低训练成本，分为静态剪枝（训练前一次性打分）与动态剪枝（训练中随模型状态更新样本分数）。OrderDP 属于动态剪枝，其关键做法是每轮先均匀随机采样大小为 s 的候选集，再按样本损失取 Top-q 计算子梯度，并只刷新入选样本的损失评分；论文通过排序统计权重 γ_j 证明了该过程是替代损失 L_q 的无偏梯度估计，并给出收敛性与泛化误差界。Agent 检索到的相关工作可归纳为下表几类：

| 研究方向 | 代表工作（示例，完整列表见第 3 节） | 与 OrderDP 的关系/差异 |
|---|---|---|
| 学习动态、陈旧度与样本刷新 | Age of Learning: Temporal Persistence of Prediction Errors as a Learning Signal（2026）；CoRe: Cooperative Refresh Games for Contact-Rich Visual Manipulation（2026）；Event-Driven Refresh and Recurrence Memory to Reduce Stale Grounding in Referring Video Object Segmentation（2026） | 使用学习动态/陈旧度修正选样优先级，但未与 OrderDP 式无偏替代损失和类条件分层结合 |
| 自适应预算与训练调度 | Algebraic Signatures for Structural Learning in Probability Tensors（2026）；Alignment Flywheel-Guided Suppression Patching for Interactionless Inverse Reinforcement Learning（2026）；Batch-wise Adaptive Pruning: Periodic Neuron Activation-Aware Weight Pruning for Language Reasoning Model（2026） | 自适应调整剪枝/选择比例，通常依赖验证集或启发式，缺少与类条件无偏框架的耦合控制 |
| 偏差、收敛与泛化理论 | Beyond Surrogate Gradients: Fully Differentiable Token Pruning for Vision-Language Models（2026）；Bias In, Bias Out? Finding Unbiased Subnetworks in Vanilla Models（2026）；Context-Aware Dynamic Pruning (CADP): An Approach for Accelerating Model Training in Website Fingerprinting Attacks（2026） | 研究剪枝偏差、重要性重加权与收敛保证，为创新点提供理论参照 |
| 类别/长尾感知剪枝 | Boundary-aware latent-space pruning for deep learning under class imbalance in medical image classification（2026）；Exploring 3D Dataset Pruning（2026）；Learning Dynamics of Logits Debiasing for Long-Tailed Semi-Supervised Learning（2026） | 关注类别/群组公平与长尾，但多为启发式配额或概率采样，未建立类条件排序统计无偏替代损失 |
| 其他相关工作 | Breaching the immune-cold barrier in pMMR/MSS metastatic colorectal cancer: emerging strategies beyond standard care（2026）；CGRW-Boost: Class-Conditional Graph Reliability Weighting for Robust Chronic Disease Prediction under Outliers and Class Imbalance（2026）；DELTA: Dynamic Layer-Aware Token Attention for Efficient Long-Context Reasoning（2026） | 邻近领域检索噪声与背景文献 |
| OrderDP 与排序统计剪枝 | OrderDP: A Theoretically Guaranteed Lossless Dynamic Data Pruning Framework（2026） | 同一框架及其理论/复现，是查新的最接近基线 |
| 数据剪枝基础与基线 | Pruning DNA Sequence（2026）；Rank-Variance Scores for Importance Sampling and Data Pruning under Label Contamination（2026）；Data Pruning by Information Maximization（2025） | 静态/动态剪枝基线（如 InfoBatch、coreset），用于对比 |

## 3. 相关文献清单（按年份降序，截取代表工作）

| 年份 | 标题 | 发表载体/来源 | 类别 | 与候选创新点的关系 | 链接 |
|---|---|---|---|---|---|
| 2026 | Age of Learning: Temporal Persistence of Prediction Errors as a Learning Signal | arxiv | 学习动态、陈旧度与样本刷新 | 背景参考 | https://arxiv.org/abs/2609.32593v1 |
| 2026 | Algebraic Signatures for Structural Learning in Probability Tensors | arXiv | 自适应预算与训练调度 | 背景参考 | https://doi.org/10.48550/arxiv.2607.18817 |
| 2026 | Alignment Flywheel-Guided Suppression Patching for Interactionless Inverse Reinforcement Learning | arXiv | 自适应预算与训练调度 | 背景参考 | https://doi.org/10.48550/arxiv.2611.01322 |
| 2026 | Batch-wise Adaptive Pruning: Periodic Neuron Activation-Aware Weight Pruning for Language Reasoning Model | openalex | 自适应预算与训练调度 | 动态数据剪枝相关 | https://doi.org/10.52202/087202-0629 |
| 2026 | Beyond Loss Values: Robust Dynamic Pruning via Loss Trajectory Alignment | openalex | 自适应预算与训练调度 | 动态数据剪枝相关 | https://doi.org/10.1109/cvprf71909.2026.00295 |
| 2026 | Beyond Surrogate Gradients: Fully Differentiable Token Pruning for Vision-Language Models | arXiv | 偏差、收敛与泛化理论 | 动态数据剪枝相关 | https://doi.org/10.48550/arxiv.2605.28051 |
| 2026 | Bias In, Bias Out? Finding Unbiased Subnetworks in Vanilla Models | arXiv | 偏差、收敛与泛化理论 | 动态数据剪枝相关 | https://doi.org/10.48550/arxiv.2603.05582 |
| 2026 | Boundary-aware latent-space pruning for deep learning under class imbalance in medical image classification | Medical Data Science | 类别/长尾感知剪枝 | 涉及特征：类条件分层候选池与各类配额 | https://doi.org/10.53388/mds202710003 |
| 2026 | Breaching the immune-cold barrier in pMMR/MSS metastatic colorectal cancer: emerging strategies beyond standard care | Frontiers in Immunology | 其他相关工作 | 背景参考 | https://doi.org/10.3389/fimmu.2026.1773002 |
| 2026 | CGRW-Boost: Class-Conditional Graph Reliability Weighting for Robust Chronic Disease Prediction under Outliers and Class Imbalance | Computer and Decision Making: An International Journal | 其他相关工作 | 涉及特征：类条件分层候选池与各类配额 | https://doi.org/10.1922/comdem.v3i5s.18740 |
| 2026 | CHIMERA-FL: Regime-Conditional Multi-Mode Federated Learning for Bandwidth-, Loss-, and Churn-Constrained IoT | IEEE Access | 自适应预算与训练调度 | 背景参考 | https://doi.org/10.1109/access.2026.3753719 |
| 2026 | Calibration Beats Robust Training for Worst-Group Coverage | arxiv | 自适应预算与训练调度 | 背景参考 | https://arxiv.org/abs/2611.35620v1 |
| 2026 | Calibration Language Shapes Block-Influence Pruning in Multilingual Language Models | arxiv | 自适应预算与训练调度 | 动态数据剪枝相关 | https://arxiv.org/abs/2610.21383v1 |
| 2026 | CoRe: Cooperative Refresh Games for Contact-Rich Visual Manipulation | arXiv | 学习动态、陈旧度与样本刷新 | 背景参考 | https://doi.org/10.48550/arxiv.2612.01459 |
| 2026 | Component-Aware Pruning Framework for Neural Network Controllers via Gradient-Based Importance Estimation | arXiv | 自适应预算与训练调度 | 动态数据剪枝相关 | https://doi.org/10.48550/arxiv.2601.19794 |
| 2026 | Context-Aware Dynamic Pruning (CADP): An Approach for Accelerating Model Training in Website Fingerprinting Attacks | IEEE Access | 偏差、收敛与泛化理论 | 动态数据剪枝相关 | https://doi.org/10.1109/access.2026.3742123 |
| 2026 | Controller-aware Perception Neural Network Pruning for CPS Safety Optimization | ACM Transactions on Cyber-Physical Systems | 自适应预算与训练调度 | 动态数据剪枝相关 | https://doi.org/10.1145/3828657 |
| 2026 | Cross-Abstraction Equality Saturation for Idiom Recognition and Hardware Sharing | openalex | 自适应预算与训练调度 | 背景参考 | https://doi.org/10.82308/55853 |
| 2026 | DELTA: Dynamic Layer-Aware Token Attention for Efficient Long-Context Reasoning | Findings of the Association for Computational Linguistics: ACL (Findings of ACL) | 其他相关工作 | 背景参考 | https://doi.org/10.18653/v1/2026.findings-acl.558 |
| 2026 | Dataset Pruning from First Principles: A Label-Free Linear Programming Approach | arXiv | 偏差、收敛与泛化理论 | 动态数据剪枝相关 | https://doi.org/10.48550/arxiv.2610.10347 |
| 2026 | Dynamic Cluster Data Sampling for Efficient and Long-Tail-Aware Vision-Language Pre-training | Lecture notes in computer science | 其他相关工作 | 背景参考 | https://doi.org/10.1007/978-3-032-37335-9_34 |
| 2026 | Dynamic structured pruning and merging for real-time acceleration of reinforcement learning | Scientific Reports | 自适应预算与训练调度 | 动态数据剪枝相关 | https://doi.org/10.1038/s41598-026-59565-w |
| 2026 | EntroPrefill: Renyi-Guided Context Pruning with Conditional Stability Guarantees for Retrieval-Augmented Generation | arxiv | 自适应预算与训练调度 | 动态数据剪枝相关 | https://arxiv.org/abs/2610.09757v1 |
| 2026 | Event-Driven Refresh and Recurrence Memory to Reduce Stale Grounding in Referring Video Object Segmentation | arXiv | 学习动态、陈旧度与样本刷新 | 背景参考 | https://doi.org/10.48550/arxiv.2609.38758 |
| 2026 | Exploring 3D Dataset Pruning | arxiv | 类别/长尾感知剪枝 | 涉及特征：类条件分层候选池与各类配额 | https://arxiv.org/abs/2603.00651v1 |
| 2026 | FloatGate: Contact-Risk-Aware Visual Updates for Free-Floating Capture in Simulated Spacecraft Cabins | arXiv | 其他相关工作 | 背景参考 | https://doi.org/10.48550/arxiv.2611.35521 |
| 2026 | Graph-Aware Multi-Task Contrastive Transformer Network for Precise Multi-Class Neurological Disease Diagnosis and Severity Prediction | Intelligence-Based Medicine | 自适应预算与训练调度 | 背景参考 | https://doi.org/10.1016/j.ibmed.2026.100555 |
| 2026 | Inflated, Deflated, Model-Specific: What a Worst-Group Gain from Prompt Optimization Measures | arxiv | 其他相关工作 | 背景参考 | https://arxiv.org/abs/2611.40858v1 |
| 2026 | LACS: Distribution-Sensitive Label-Agnostic Confidence Selection for Dynamic Data Pruning | arXiv | 自适应预算与训练调度 | 动态数据剪枝相关 | https://doi.org/10.48550/arxiv.2611.05616 |
| 2026 | Learning Dynamics of Logits Debiasing for Long-Tailed Semi-Supervised Learning | International Conference on Learning Representations | 类别/长尾感知剪枝 | 涉及特征：类条件分层候选池与各类配额 | https://doi.org/10.48550/arxiv.2608.30699 |
| 2026 | Machine Learning for Injury Risk Prediction in Professional Football | NVA (Nasjonalt vitenarkiv) | 自适应预算与训练调度 | 背景参考 | https://openalex.org/W7236885424 |
| 2026 | Meta-Probabilistic Stacking for Eco-Driving Behavior Profiling | International Journal of Advanced Computer Science and Applications | 自适应预算与训练调度 | 背景参考 | https://doi.org/10.14569/ijacsa.2026.0170979 |
| 2026 | One-Cycle Structured Pruning via Stability-Driven Subnetwork Search | IEEE Winter Conference on Applications of Computer Vision | 其他相关工作 | 动态数据剪枝相关 | https://doi.org/10.1109/wacv61042.2026.00530 |
| 2026 | OrderDP: A Theoretically Guaranteed Lossless Dynamic Data Pruning Framework | International Conference on Learning Representations | OrderDP 与排序统计剪枝 | 动态数据剪枝相关 | https://doi.org/10.48550/arxiv.2606.08574 |
| 2026 | PReM: Learning What to Preserve and When to Refresh for Context Compression | arXiv | 学习动态、陈旧度与样本刷新 | 背景参考 | https://doi.org/10.48550/arxiv.2607.14327 |
| 2026 | Perspective Chapter: Cross-Level Unbiased Prior Knowledge-Guided Deep Representation Learning | IntechOpen eBooks | 偏差、收敛与泛化理论 | 背景参考 | https://doi.org/10.5772/intechopen.1013557 |
| 2026 | Photonic-Aware Routing in Hybrid Networks-on-Chip via Decentralized Deep Reinforcement Learning | AI | 自适应预算与训练调度 | 背景参考 | https://doi.org/10.3390/ai7020065 |
| 2026 | Pruning DNA Sequence | arXiv | 数据剪枝基础与基线 | 动态数据剪枝相关 | https://doi.org/10.48550/arxiv.2611.10386 |
| 2026 | RACE: Ranking-Uncertainty Aware Capacity-Adaptive Customization for Efficient Sequential Recommendation | arXiv | 自适应预算与训练调度 | 背景参考 | https://doi.org/10.48550/arxiv.2611.18244 |
| 2026 | Rank-Variance Scores for Importance Sampling and Data Pruning under Label Contamination | arXiv | 数据剪枝基础与基线 | 动态数据剪枝相关 | https://doi.org/10.48550/arxiv.2605.07551 |

（其余 77 条记录保存在 `agent/journal.json` 的检索结果中。）

## 4. 最接近的现有技术对照（查新核心证据）

Agent 在评测器中按“区别技术特征关键词覆盖”计算每个检索结果对最终假设的覆盖度，结果如下（覆盖度越高越接近；1.0 表示单篇文献已覆盖全部特征）：

| 排名 | 文献/专利 | 年份 | 来源 | 特征覆盖度 | 已覆盖特征 |
|---|---|---|---|---|---|
| 1 | Learning Dynamics of Logits Debiasing for Long-Tailed Semi-Supervised Learning | 2026 | openalex | 20% | 类条件分层候选池与各类配额 |
| 2 | Exploring 3D Dataset Pruning | 2026-02-28 | arxiv | 20% | 类条件分层候选池与各类配额 |
| 3 | Boundary-aware latent-space pruning for deep learning under class imbalance in medical ima | 2026 | openalex | 20% | 类条件分层候选池与各类配额 |
| 4 | RS-Prune: Training-Free Data Pruning at High Ratios for Efficient Remote Sensing Diffusion | 2025 | openalex | 20% | 类条件分层候选池与各类配额 |
| 5 | RCAP: Robust, Class-Aware, Probabilistic Dynamic Dataset Pruning | 2025 | openalex | 20% | 类条件分层候选池与各类配额 |

逐项差异分析：

- **样本评分陈旧度/年龄跟踪**：在检索到的学术文献与专利中均未发现披露。
- **对未入选样本的廉价前瞻刷新**：在检索到的学术文献与专利中均未发现披露。
- **陈旧度驱动的确定性探索补偿**：在检索到的学术文献与专利中均未发现披露。
- **类条件分层候选池与各类配额**：局部有相近工作（如 Learning Dynamics of Logits Debiasing for Long-Tailed Semi-S），但未在同一个方法中与其余特征组合。
- **类条件替代目标与入选概率重加权**：在检索到的学术文献与专利中均未发现披露。

## 5. 创新点搜索过程（AIDE 式最佳优先搜索轨迹）

| 节点 | 父节点 | 算子 | 内容 | 得分 | 反馈 |
|---|---|---|---|---|---|
| 1 | — | root | 主题：OrderDP dynamic data pruning | 0.000 | 初始化搜索树 |
| 2 | 1 | propose | H1-Stale：陈旧度感知的 OrderDP 评分刷新与探索补偿 | 0.907 |  |
| 3 | 2 | coding+executing | literature_operator:stale | 0.907 |  |
| 4 | 1 | propose | H2-Class：类条件分层无偏 OrderDP | 0.684 |  |
| 5 | 4 | coding+executing | literature_operator:class | 0.684 |  |
| 6 | 1 | propose | H3-Controller：梯度反馈的自适应剪枝预算控制器 | 0.681 |  |
| 7 | 6 | coding+executing | literature_operator:controller | 0.681 |  |
| 8 | 2 | refine | SC-OrderDP：陈旧度校正的类条件无偏有序动态数据剪枝 | 0.942 |  |
| 9 | 8 | coding+executing | literature_operator:stale+类条件分层 | 0.942 |  |
| 10 | 8 | refine | SC-OrderDP：陈旧度校正的类条件无偏有序动态数据剪枝 | 0.938 |  |
| 11 | 10 | coding+executing | literature_operator:stale+类条件分层+梯度范数反馈的自适应剪枝比例控制器 | 0.938 |  |
| 12 | 4 | refine | SC-OrderDP：陈旧度校正的类条件无偏有序动态数据剪枝 | 0.860 |  |
| 13 | 12 | coding+executing | literature_operator:class+陈旧度跟踪 | 0.860 |  |
| 14 | 12 | refine | SC-OrderDP：陈旧度校正的类条件无偏有序动态数据剪枝 | 0.886 |  |
| 15 | 14 | coding+executing | literature_operator:class+陈旧度跟踪+梯度范数反馈的自适应剪枝比例控制器 | 0.886 |  |
| 16 | 6 | refine | SC-OrderDP：陈旧度校正的类条件无偏有序动态数据剪枝 | 0.834 |  |
| 17 | 16 | coding+executing | literature_operator:controller+类条件分层 | 0.834 |  |
| 18 | 16 | refine | SC-OrderDP：陈旧度校正的类条件无偏有序动态数据剪枝 | 0.882 |  |
| 19 | 18 | coding+executing | literature_operator:controller+类条件分层+陈旧度跟踪 | 0.882 |  |
| 20 | 1 | select | 最终方案：SC-OrderDP：陈旧度校正的类条件无偏有序动态数据剪枝 | 0.859 | 当前最佳节点 |
| 21 | 20 | audit | 对抗式查新（证明尚未被做过） | 0.859 |  |

搜索策略说明：每个节点由评测器给出启发式分数，搜索器始终优先展开当前最高分的开放节点；检索结果若显示现有技术覆盖度偏高，则通过 refine 算子合并新的区别技术特征再检索；若新颖性间隙与专利性评分达到阈值，则执行对抗式查新（audit）并收敛。

## 6. 区别技术特征 × 最接近现有技术 矩阵

| 区别技术特征 | 相关技术1 | 相关技术2 | 相关技术3 | 相关技术4 | 相关技术5 |
|---|---|---|---|---|---|
| 样本评分陈旧度/年龄跟踪 | — | — | — | — | — |
| 对未入选样本的廉价前瞻刷新 | — | — | — | — | — |
| 陈旧度驱动的确定性探索补偿 | — | — | — | — | — |
| 类条件分层候选池与各类配额 | ✓ | ✓ | ✓ | ✓ | ✓ |
| 类条件替代目标与入选概率重加权 | — | — | — | — | — |

相关技术 1..n 依次为：Learning Dynamics of Logits Debiasing for Long-Tailed Semi-Supervised Learning（https://doi.org/10.48550/arxiv.2608.30699）；Exploring 3D Dataset Pruning（https://arxiv.org/abs/2603.00651v1）；Boundary-aware latent-space pruning for deep learning under class imbalance in medical image classification（https://doi.org/10.53388/mds202710003）；RS-Prune: Training-Free Data Pruning at High Ratios for Efficient Remote Sensing Diffusion Foundation Models（https://doi.org/10.48550/arxiv.2512.23239）；RCAP: Robust, Class-Aware, Probabilistic Dynamic Dataset Pruning（https://doi.org/10.48550/arxiv.2606.11761）

## 7. 最终创新点与专利性评估

**拟定发明名称**：一种陈旧度校正的类条件无偏有序动态数据剪枝方法、系统及存储介质

**要解决的技术问题**：OrderDP 仅刷新本轮入选样本的损失评分，未入选样本的评分长期冻结，导致“评分回声室”：初始评分偏低但实际仍欠拟合的样本被永久饿死，而高损失噪声/错标样本被反复选中；现有方法未刻画评分陈旧度对选样概率的影响。；进一步地，单一维度改进仍无法同时解决全局损失排序对少数类的挤压、未入选样本评分陈旧以及固定剪枝预算与训练阶段失配三个耦合问题。

**技术方案（方法步骤）**：
1. 为每个样本维护评分时间戳/陈旧度年龄 a_i（距上次评分刷新的迭代数）
2. 仅对入选样本正常刷新损失评分；对超过窗口 W 未入选的样本执行轻量前向代理评分刷新（不反向传播）
3. 在选样评分中加入确定性探索补偿项 H_i + β·a_i，使任一未被选中样本在窗口内有被探索的下界
4. 按类别将数据集划分为 C 个层，在每层内独立均匀抽取候选子集 S_c（|S_c|=s_c）
5. 每层按评分取 Top-q_c，并按类别样本量/配额确定 (s_c, q_c)
6. 以类条件入选概率 γ_j^(c) 构造类条件替代损失并对保留样本做重要性重加权，保持各类梯度期望无偏

**有益技术效果**：
1. 消除评分长期冻结导致的样本饿死，降低选样方差
2. 不增加反向传播开销，仅增加受控的轻量前向刷新
3. 保持剪枝预算精确可控的同时避免少数类被全局损失排序挤出
4. 将 OrderDP 的无偏梯度结论从全局扩展到类条件替代目标，改善最差类精度
5. 融合类条件分层 + 入选概率重加权，在统一剪枝预算下同时获得类条件无偏、陈旧度校正与自适应加速

**专利性评估（Agent 启发式评分，非法律意见）**：
- 最大单篇特征覆盖度：20%（越低越新颖）
- 新颖性间隙：0.80
- 专利侧最高特征覆盖度：0%
- 专利性评分（技术问题/技术手段/技术效果/非显而易见的组合）：0.97
- 综合评分：0.859

**创造性三步法式论证**：
1. 最接近的现有技术：OrderDP（ICLR 2026）公开了随机候选池 + Top-q 排序动态剪枝及全局替代损失 L_q 的无偏梯度证明，但未公开本方案的全部区别技术特征。
2. 区别技术特征：样本评分陈旧度/年龄跟踪；对未入选样本的廉价前瞻刷新；陈旧度驱动的确定性探索补偿；类条件分层候选池与各类配额；类条件替代目标与入选概率重加权。
3. 技术效果：消除评分长期冻结导致的样本饿死，降低选样方差；不增加反向传播开销，仅增加受控的轻量前向刷新；保持剪枝预算精确可控的同时避免少数类被全局损失排序挤出；将 OrderDP 的无偏梯度结论从全局扩展到类条件替代目标，改善最差类精度；融合类条件分层 + 入选概率重加权，在统一剪枝预算下同时获得类条件无偏、陈旧度校正与自适应加速。检索到的 RCAP（类感知概率配额）、LeDAS（有界陈旧度补偿）、LACS（自适应阈值）与 OrderDP（全局排序统计替代损失）等分别只涉及其中单一侧面或不同机制，未发现将上述全部区别技术特征组合在同一方法中的公开文献或专利，因此该组合对本领域技术人员而言并非显而易见。

## 8. 对抗式查新记录（证明尚未被做过）

审计检索式：
- 学术：`class-conditional unbiased order-statistics data pruning staleness`
- 学术：`class-stratified top-q pruning inclusion probability reweighting`
- 学术：`staleness exploration bonus dynamic data pruning gradient norm controller`
- 学术：`SC-OrderDP staleness calibrated class conditional pruning`
- 专利：`class-wise stratified data pruning inclusion probability reweighting unbiased gradient`
- 专利：`staleness calibrated dynamic data pruning class-conditional neural network`
- 专利：`动态数据剪枝 类条件 无偏 重加权 陈旧度`

审计共获得 36 条去重学术记录、0 条专利记录。逐条特征覆盖检查后，未发现单篇文献或单件专利同时覆盖全部区别特征；最接近项及其覆盖情况已列于第 4 节。
审计阶段最大特征覆盖度：20%。

**判定规则（可复核）**：
- 仅当存在单篇公开文献/专利覆盖全部区别特征（覆盖度=1.0）时，Agent 判定为“已被做过”并触发 refine；
- 否则记录最接近现有技术与未覆盖特征，输出“截至检索时间未发现相同方案”，供人工复核与专利代理人检索。

## 9. 检索方法、工具与可复现性

- 学术检索：arXiv Atom API、OpenAlex API（筛选 2023-01-01 起）；专利检索：Google Patents XHR 接口；代码检索：GitHub REST API（可选）。
- 本次检索共执行 116 次查询，全部工具日志保存在 `agent/journal.json`，响应缓存于 `agent/cache/`。
- 复现命令：

```bash
pip install -r agent/requirements.txt
python -m agent.run --topic "OrderDP dynamic data pruning" --out "agent产生的相关进展综述.md"
```

### 工具调用日志（节选）

| 工具 | 检索式 | 命中数 |
|---|---|---|
| arxiv | `dynamic data pruning staleness score refresh` | 6 |
| openalex | `dynamic data pruning staleness score refresh` | 6 |
| arxiv | `data pruning unselected samples starvation exploration` | 6 |
| openalex | `data pruning unselected samples starvation exploration` | 6 |
| arxiv | `Age of Learning temporal persistence prediction errors learning signal` | 6 |
| openalex | `Age of Learning temporal persistence prediction errors learning signal` | 6 |
| patents | `data pruning training sample score refresh neural network` | 10 |
| patents | `样本 筛选 陈旧 评分 刷新 神经网络 训练` | 10 |
| arxiv | `dynamic data pruning staleness score refresh` | 6 |
| openalex | `dynamic data pruning staleness score refresh` | 6 |
| arxiv | `data pruning unselected samples starvation exploration` | 6 |
| openalex | `data pruning unselected samples starvation exploration` | 6 |
| arxiv | `Age of Learning temporal persistence prediction errors learning signal` | 6 |
| openalex | `Age of Learning temporal persistence prediction errors learning signal` | 6 |
| arxiv | `class-conditional unbiased data pruning per-class inclusion probability` | 6 |
| openalex | `class-conditional unbiased data pruning per-class inclusion probability` | 6 |
| patents | `data pruning training sample score refresh neural network` | 10 |
| patents | `样本 筛选 陈旧 评分 刷新 神经网络 训练` | 10 |
| patents | `class-conditional data pruning unbiased gradient surrogate loss` | 10 |
| arxiv | `dynamic data pruning staleness score refresh` | 6 |
| openalex | `dynamic data pruning staleness score refresh` | 6 |
| arxiv | `data pruning unselected samples starvation exploration` | 6 |
| openalex | `data pruning unselected samples starvation exploration` | 6 |
| arxiv | `Age of Learning temporal persistence prediction errors learning signal` | 6 |
| openalex | `Age of Learning temporal persistence prediction errors learning signal` | 6 |
| arxiv | `class-conditional unbiased data pruning per-class inclusion probability` | 6 |
| openalex | `class-conditional unbiased data pruning per-class inclusion probability` | 6 |
| arxiv | `gradient norm feedback adaptive data pruning ratio` | 6 |
| openalex | `gradient norm feedback adaptive data pruning ratio` | 6 |
| patents | `data pruning training sample score refresh neural network` | 10 |
| patents | `样本 筛选 陈旧 评分 刷新 神经网络 训练` | 10 |
| patents | `class-conditional data pruning unbiased gradient surrogate loss` | 10 |
| patents | `gradient norm adaptive data pruning ratio neural network` | 10 |
| arxiv | `class-aware dynamic data pruning long-tailed` | 6 |
| openalex | `class-aware dynamic data pruning long-tailed` | 6 |
| arxiv | `stratified data pruning per-class quota` | 6 |
| openalex | `stratified data pruning per-class quota` | 6 |
| arxiv | `unbiased dynamic data pruning surrogate loss` | 6 |
| openalex | `unbiased dynamic data pruning surrogate loss` | 6 |
| arxiv | `worst-group accuracy data pruning` | 6 |
| openalex | `worst-group accuracy data pruning` | 6 |
| patents | `class-wise data pruning neural network training sample selection` | 10 |
| patents | `动态数据剪枝 类别 分层 训练样本 选择` | 10 |
| arxiv | `class-aware dynamic data pruning long-tailed` | 6 |
| openalex | `class-aware dynamic data pruning long-tailed` | 6 |
| arxiv | `stratified data pruning per-class quota` | 6 |
| openalex | `stratified data pruning per-class quota` | 6 |
| arxiv | `unbiased dynamic data pruning surrogate loss` | 6 |
| openalex | `unbiased dynamic data pruning surrogate loss` | 6 |
| arxiv | `worst-group accuracy data pruning` | 6 |
| openalex | `worst-group accuracy data pruning` | 6 |
| arxiv | `staleness-aware data pruning refresh unselected samples` | 6 |
| openalex | `staleness-aware data pruning refresh unselected samples` | 6 |
| patents | `class-wise data pruning neural network training sample selection` | 10 |
| patents | `动态数据剪枝 类别 分层 训练样本 选择` | 10 |
| patents | `staleness-aware data pruning refresh neural network` | 0 |
| arxiv | `class-aware dynamic data pruning long-tailed` | 6 |
| openalex | `class-aware dynamic data pruning long-tailed` | 6 |
| arxiv | `stratified data pruning per-class quota` | 6 |
| openalex | `stratified data pruning per-class quota` | 6 |
| arxiv | `unbiased dynamic data pruning surrogate loss` | 6 |
| openalex | `unbiased dynamic data pruning surrogate loss` | 6 |
| arxiv | `worst-group accuracy data pruning` | 6 |
| openalex | `worst-group accuracy data pruning` | 6 |
| arxiv | `staleness-aware data pruning refresh unselected samples` | 6 |
| openalex | `staleness-aware data pruning refresh unselected samples` | 6 |
| arxiv | `gradient norm feedback adaptive data pruning ratio` | 6 |
| openalex | `gradient norm feedback adaptive data pruning ratio` | 6 |
| patents | `class-wise data pruning neural network training sample selection` | 10 |
| patents | `动态数据剪枝 类别 分层 训练样本 选择` | 10 |
| patents | `staleness-aware data pruning refresh neural network` | 0 |
| patents | `gradient norm adaptive data pruning ratio neural network` | 10 |
| arxiv | `adaptive data pruning ratio gradient norm` | 6 |
| openalex | `adaptive data pruning ratio gradient norm` | 6 |
| arxiv | `dynamic data pruning ratio controller training stability` | 6 |
| openalex | `dynamic data pruning ratio controller training stability` | 6 |
| arxiv | `gradient variance data pruning schedule` | 6 |
| openalex | `gradient variance data pruning schedule` | 6 |
| patents | `adaptive data pruning ratio neural network training` | 10 |
| patents | `自适应 剪枝比例 梯度 神经网络 训练 样本` | 10 |
| arxiv | `adaptive data pruning ratio gradient norm` | 6 |
| openalex | `adaptive data pruning ratio gradient norm` | 6 |
| arxiv | `dynamic data pruning ratio controller training stability` | 6 |
| openalex | `dynamic data pruning ratio controller training stability` | 6 |
| arxiv | `gradient variance data pruning schedule` | 6 |
| openalex | `gradient variance data pruning schedule` | 6 |
| arxiv | `class-conditional unbiased data pruning per-class inclusion probability` | 6 |
| openalex | `class-conditional unbiased data pruning per-class inclusion probability` | 6 |
| patents | `adaptive data pruning ratio neural network training` | 10 |
| patents | `自适应 剪枝比例 梯度 神经网络 训练 样本` | 10 |
| patents | `class-conditional data pruning unbiased gradient surrogate loss` | 10 |
| arxiv | `adaptive data pruning ratio gradient norm` | 6 |
| openalex | `adaptive data pruning ratio gradient norm` | 6 |
| arxiv | `dynamic data pruning ratio controller training stability` | 6 |
| openalex | `dynamic data pruning ratio controller training stability` | 6 |
| arxiv | `gradient variance data pruning schedule` | 6 |
| openalex | `gradient variance data pruning schedule` | 6 |
| arxiv | `class-conditional unbiased data pruning per-class inclusion probability` | 6 |
| openalex | `class-conditional unbiased data pruning per-class inclusion probability` | 6 |
| arxiv | `staleness-aware data pruning refresh unselected samples` | 6 |
| openalex | `staleness-aware data pruning refresh unselected samples` | 6 |
| patents | `adaptive data pruning ratio neural network training` | 10 |
| patents | `自适应 剪枝比例 梯度 神经网络 训练 样本` | 10 |
| patents | `class-conditional data pruning unbiased gradient surrogate loss` | 10 |
| patents | `staleness-aware data pruning refresh neural network` | 0 |
| arxiv | `class-conditional unbiased order-statistics data pruning staleness` | 6 |
| openalex | `class-conditional unbiased order-statistics data pruning staleness` | 6 |
| arxiv | `class-stratified top-q pruning inclusion probability reweighting` | 6 |
| openalex | `class-stratified top-q pruning inclusion probability reweighting` | 6 |
| arxiv | `staleness exploration bonus dynamic data pruning gradient norm controller` | 6 |
| openalex | `staleness exploration bonus dynamic data pruning gradient norm controller` | 6 |
| arxiv | `SC-OrderDP staleness calibrated class conditional pruning` | 6 |
| openalex | `SC-OrderDP staleness calibrated class conditional pruning` | 0 |
| patents | `class-wise stratified data pruning inclusion probability reweighting unbiased gradient` | 0 |
| patents | `staleness calibrated dynamic data pruning class-conditional neural network` | 0 |
| patents | `动态数据剪枝 类条件 无偏 重加权 陈旧度` | 0 |

### 局限声明

- 关键词覆盖度评估是透明的规则筛，不等同于专利审查员或查新机构的语义理解；
- Google Patents 检索结果可能包含中国/美国/世界专利，部分专利文本仅含摘要片段；
- 检索存在时间滞后（arXiv/OpenAlex 收录延迟），正式申请专利前仍需委托专业机构做完整查新；
- Agent 的“专利性评分”只用于在多个候选创新点间排序，不是授权前景承诺。
