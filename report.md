# OrderDP（ICLR 2026）开源项目扩展与课程报告

> 课程：人工智能开源软件开发与管理（2026）  
> 学号/姓名：2112635117 魏子轩  
> 所选项目：**OrderDP: A Theoretically Guaranteed Lossless Dynamic Data Pruning Framework**（ICLR 2026，CCF-A 类会议）  
> 论文：https://arxiv.org/abs/2606.08574  
> 原始代码：https://github.com/shengze-xu/OrderDP  
> Fork 仓库：https://github.com/siye566/OrderDP  
> 文献调研与创新点查新 Agent 综述：[agent产生的相关进展综述.md](./agent产生的相关进展综述.md)  
> 专利技术交底书草案：[agent产生的专利交底书草案.md](./agent产生的专利交底书草案.md)

---

## 0. 成果索引

| 课程要求 | 本仓库对应文件 |
|---|---|
| 论文总结（困难→创新点 + 方法流程图 + 创新点标注） | 本文件 §1、§2；流程图 `docs/images/orderdp_flowchart.png` |
| 论文公式与程序代码文件名/行数对照表 | §3 与 `docs/formula_code_map.md` |
| 安装说明、数据集准备、依赖说明、运行配置命令行 | §4；可执行脚本 `examples/run_orderdp_cpu.py`、`cifar/verify_formula.py`、`agent/run.py` |
| 测试/运行结果截图 | §5；`docs/images/shot_verify_formula.png`、`docs/images/shot_cifar10_compare.png`、`docs/images/shot_agent_run.png`、`results/pytorch/*.png` |
| 论文公式对应代码添加注释 | `cifar/orderDP/orderDP.py`、`cifar/orderDP/sc_orderdp.py`、`imagenet/orderdp_dataloader.py`（行内中英文注释） |
| Agent 产生的相关进展综述（30 分） | `agent产生的相关进展综述.md`（由 `python -m agent.run` 可复现生成） |
| 创新点查新、专利性论证 | `agent产生的相关进展综述.md` §4–§8、`agent产生的专利交底书草案.md` |
| 论文汇报 PPT | `docs/OrderDP_课程汇报.pptx`（含答辩用讲稿备注） |

---

## 1. 论文总结：困难、创新点与原文贡献

### 1.1 别人的研究遇到了什么困难（问题）

OrderDP 论文 (ICLR 2026) 针对的是深度神经网络训练中的**数据剪枝（Data Pruning, DP）**问题：训练数据规模增长带来巨大算力开销，动态剪枝在训练过程中丢弃低信息量样本，但现有方法（如 InfoBatch 等）存在两个核心痛点：

1. **梯度估计有偏**：动态剪枝按启发式重要性选样（高损失/大梯度样本），相对全量数据训练会产生梯度估计偏差；偏差在尺度与方向上都会出现，在极端剪枝比例下被放大，且已有理论对“这个偏差如何影响最终性能”刻画不清晰。
2. **训练不稳定**：动态剪枝下测试精度和梯度范数波动明显，往往需要退火（annealing）、校准比例搜索等稳定化技巧，剪枝比例无法精确控制。

论文通过 CIFAR-100 上 70% 剪枝比例的对比实验发现三点现象：① 梯度范数与测试精度高度线性相关（Pearson R = −0.93）；② 动态剪枝（InfoBatch）训练不稳定；③ 动态剪枝梯度估计仍有偏差。

### 1.2 论文的创新点（本文如何解决）

论文提出 **OrderDP**：一个即插即用的动态数据剪枝框架。

- **算法（Algorithm 1）**：每个迭代先对全量数据 $D$ **均匀随机**抽取大小为 $s$ 的候选池 $S_t$（探索），再按当前样本损失评分 $H_t(\theta_t,z_i)$ 取 **Top-q** 组成保留集 $Q_t$（利用），用 $Q_t$ 的子梯度 $\tilde g_t=\frac1q\sum_{i\in Q_t}\nabla L_i$ 更新参数，并且**只对保留样本刷新评分**。
- **理论创新（Theorem 1 / Eq. 3–4）**：引入排序统计权重
  $$\gamma_j=\sum_{l=\max(1,s-n+j)}^{\min(q,j)}\frac{\binom{j-1}{l-1}\binom{n-j}{s-l}}{\binom{n}{s}},$$
  证明 $\gamma_j=P((j)\in Q_t)$，从而 $\mathbb{E}[\tilde g_t]\in\partial L_q(\theta_t)$，其中 $L_q(\theta)=\frac1q\sum_{j=1}^n\gamma_j L_{(j)}(\theta)$ 为替代损失：OrderDP 虽然对原始经验风险 $L$ 有偏，但对 $L_q$ **无偏**。
- **收敛与泛化（Theorem 3 / Eq. 6，Theorem 4）**：凸-G-Lipschitz 条件下达到标准 mini-batch SGD 的 $O(1/\sqrt T)$ 收敛率；泛化误差界分解为“剪枝偏差项 + 优化误差项”，当 $s\to n$ 或 $q\to s$ 时偏差项趋零，$s=q$ 退化为 SGD。
- **精确剪枝比例**：剪枝比例 $1-(q/s)\cdot(s/|D|)=1-q/n$，仅由 $(s,q)$ 控制，无需额外权重表（$\gamma_j$ 计算无 per-epoch 开销，也不需要退火）。

### 1.3 原文 contribution（保留原文三点贡献）

1. 从替代损失角度刻画动态剪枝的梯度偏差，证明 OrderDP 对替代目标 $L_q$ 的梯度估计**无偏**；
2. 建立**收敛性与泛化性**理论分析，阐明 OrderDP 如何影响最优性能，并在保证最终性能的前提下实现可控加速；
3. 在 CIFAR-10、CIFAR-100、ImageNet-1K 上以更简洁的设计、更快的运行取得有竞争力的精度与稳定收敛，**训练成本降低 40% 以上**。

### 1.4 论文方法流程图与创新点标注

`docs/make_flowchart.py` 生成的流程图（下方图片同时以 PNG/SVG 保存在 `docs/images/`）：

![OrderDP 方法流程图与创新点标注](docs/images/orderdp_flowchart.png)

图中黑/蓝框为论文原方法（对应 Algorithm 1 L3–L11、Eq. 3–6、Fig. 2）；红虚线框+金色标签为**在 fork 中提出并实现的创新点 I1–I6**（SC-OrderDP）：

| 编号 | 创新点 | 标注位置（流程图） | 对应代码 |
|---|---|---|---|
| I1 | 样本评分陈旧度/年龄 $a_i$ 跟踪 | Score update 反馈回路 | `sc_orderdp.py` `prune/update` |
| I2 | 未入选样本轻量前向刷新（无梯度） | Score update 反馈回路 | `sc_orderdp.py` `_cheap_refresh_stale/refresh_scores` |
| I3 | 选样评分陈旧度探索补偿 $\tilde H_i=H_i+\beta\sqrt{a_i}$ | Step 1 有序选择 | `sc_orderdp.py` `_select_class_stratified` |
| I4 | 类条件分层候选池与按类配额 $s_c,q_c$ | Step 1（Algorithm 1 L3） | `sc_orderdp.py` `_select_class_stratified` |
| I5 | 类条件替代目标 $L_q^{(c)}$ 与入选概率重加权 | Top-q 选择（Algorithm 1 L4–5） | `sc_orderdp.py` `_select_class_stratified` |
| I6 | 梯度范数/方差反馈的自适应比例控制器 | Step 2 动态训练 | `sc_orderdp.py` `observe_gradient` |

---

## 2. 创新点寻找过程：与 Agent 配合（仿 HW2 AIDE 架构）

> 对标李宏毅机器学习 2026 春 HW2 “AI Agent as an AI Engineer”：HW2 用 LLM Agent 做 **Research → Plan → Implement**，核心是 **AIDE（Heuristic Best-First Search over a solution tree）** 的五个模块：evaluator、solution tree、search policy、summarization operator、coding operator。本项目的 Agent 把这套结构迁移到“文献调研 + 创新点查新 + 专利性论证”任务上。

### 2.1 Agent 架构（`agent/`）

| HW2/AIDE 模块 | 本项目对应实现 |
|---|---|
| Evaluator | `agent/evaluator.py`：文献相关度/新颖度评分；对创新假设按“区别技术特征覆盖度”计算最大单篇覆盖、新颖性间隙、专利性评分（技术问题/技术手段/技术效果/非显而易见组合） |
| Solution tree | `agent/schema.py`：`Node`/`SolutionTree`，持久化 `agent/journal.json`（21 个节点、可复盘） |
| Search policy | `agent/search.py`：最佳优先搜索（best-first），优先展开最高分开放节点；覆盖度高触发 refine，达标后执行对抗式审计 |
| Summarization operator | `agent/operators.py`：`render_review` / `render_patent_draft` 自动生成综述与专利交底书草案 |
| Coding + executing operator | `agent/operators.py` `literature_operator` / `audit_operator`：真实调用 arXiv Atom API、OpenAlex API、Google Patents XHR 接口、GitHub API |
| 工具/缓存 | `agent/sources.py`：HTTP + 本地缓存 `agent/cache/`，保证可复现（离线可重放） |

### 2.2 搜索过程与查新结果

运行 `python -m agent.run --out "agent产生的相关进展综述.md"` 的实际日志：

- 提出 3 个候选假设：H1 陈旧度感知刷新（stale）、H2 类条件分层无偏（class）、H3 梯度反馈自适应控制器（controller），并自动组合出 9 个假设进行评测；
- 共执行 110 次工具检索，去重后获得 **117 篇学术文献**（arXiv 29、OpenAlex 88）与 **76 条专利记录**；
- 最终选定 **SC-OrderDP（stale+类条件分层）**：综合分 0.859，最接近现有技术（RCAP、Exploring 3D Dataset Pruning 等）仅覆盖 **20%** 的区别技术特征，**专利侧最高覆盖 0%**，新颖性间隙 **0.80**；
- 检索到的最相关现有工作：OrderDP（ICLR 2026）、RCAP（类感知概率动态剪枝）、LeDAS（学习动态+有界陈旧度补偿）、LACS（分布敏感阈值）、Age of Learning（预测错误时间持续性）、SLAP（分层损失剪枝）等。它们分别只解决单一侧面，**没有**任何单篇文献或专利同时公开：类条件分层配额 + 类条件入选概率重加权 + 评分陈旧度跟踪/轻量刷新/确定性探索补偿 的组合。

### 2.3 为什么该创新点够发明专利水准（三步法论证）

1. **最接近现有技术**：OrderDP 公开了随机候选池+Top-q 排序动态剪枝及全局替代损失 $L_q$ 的无偏梯度证明，但未公开类条件分层配额、评分陈旧度校正与自适应预算控制。
2. **区别技术特征**：I1–I6（见 §1.4 表），尤其“类条件分层 + 类条件 $\gamma_j^{(c)}$ 重加权保持类条件无偏”和“陈旧度年龄+轻量前向刷新+$\sqrt{a_i}$ 探索补偿”是 OrderDP 框架下没有的。
3. **技术效果**：缓解类别不平衡下少数类被全局损失排序挤出、未入选样本评分冻结导致“饿死”、固定剪枝预算与训练阶段失配三个耦合问题；检索到的 RCAP/LeDAS/LACS 都未采用 OrderDP 式排序统计替代损失与入选概率重加权，组合对本领域技术人员非显而易见。

完整的对比表、特征×现有技术矩阵、审计记录、可复现命令见 [`agent产生的相关进展综述.md`](./agent产生的相关进展综述.md)；专利申请技术交底书草案（含 10 项权利要求）见 [`agent产生的专利交底书草案.md`](./agent产生的专利交底书草案.md)。

---

## 3. 论文公式与程序代码对照表

完整表格见 [`docs/formula_code_map.md`](./docs/formula_code_map.md)，以下为摘要（行号以本 fork 当前版本为准）：

| 论文位置 | 公式/算法 | 代码文件 | 函数/类:行号 |
|---|---|---|---|
| Eq. (1) | $L(\theta)=\frac1n\sum_i L_i$，初始评分 $H_1(\theta_1,z_i)$ | `cifar/orderDP/orderDP.py` | `OrderDP.__init__`: L143–L150 |
| Algorithm 1 L3 | 均匀随机抽候选池 $S_t$，$|S_t|=s$ | `cifar/orderDP/orderDP.py` | `OrderDP.prune`: L219–L220 |
| Algorithm 1 L4–5 | $Q_t=\arg\max_{|Q|=q}\sum_{i\in Q}H_t$，Top-q | `cifar/orderDP/orderDP.py` | `OrderDP.prune`: L221–L228（`torch.topk`） |
| Eq. (3) | $\gamma_j=\sum_l \binom{j-1}{l-1}\binom{n-j}{s-l}/\binom{n}{s}$ | `cifar/orderDP/orderDP.py` | `orderdp_gamma_weights`: L31–L60（新增闭式实现） |
| Eq. (3) 归一化 | $L_q=\frac1q\sum_j\gamma_jL_{(j)}$，$\sum_j\gamma_j/q=1$ | `cifar/orderDP/orderDP.py` | `normalized_surrogate_weights`: L63–L73 |
| Appendix A.1 Eq. (7)–(10) | $P((j)\in Q_t)=\gamma_j$ 的组合计数证明 | `cifar/orderDP/orderDP.py` | `orderdp_gamma_weights` 文档串 L42–L49 |
| Theorem 1 / Eq. (4) | $\mathbb{E}[\tilde g_t]\in\partial L_q(\theta_t)$ | `cifar/orderDP/orderDP.py` | `OrderDP.update`: L158–L197 |
| Algorithm 1 L7 | $\tilde g_t\in\partial L_{Q_t}=\frac1q\sum_{i\in Q_t}\nabla L_i$ | `cifar/orderDP/orderDP.py` | `OrderDP.update`: L192–L197（`return values.mean()`） |
| Algorithm 1 L11 | 仅保留样本刷新 $H_{t+1}=L_i$ | `cifar/orderDP/orderDP.py` | `OrderDP.update`: L190–L192 |
| Eq. (6) / Thm. 3 | 凸-G-Lipschitz 下 $O(1/\sqrt T)$ 收敛界 | `cifar/orderDP/orderDP.py` | `OrderDP.update` 注释 L158–L170、`stop_prune` L263–L268 |
| Thm. 4 | 泛化误差 = 剪枝偏差项 + 优化误差项 | `cifar/orderDP/orderDP.py` | `OrderDP.prune` 注释 L207–L238 |
| 剪枝比例 | $1-(q/s)(s/|D|)=1-q/n$ | `cifar/orderDP/orderDP.py` | `OrderDP.__init__`: L136–L142 |
| ImageNet 版本 | 相同算法在 ImageNet dataloader 的实现 | `imagenet/orderdp_dataloader.py` | `OrderDP.prune`: L57–L72；`__setscore__`: L45–L48 |
| 创新点 I1–I6 | SC-OrderDP 扩展 | `cifar/orderDP/sc_orderdp.py` | 见 `docs/formula_code_map.md` §2 |

**公式对应代码注释**：已在 `cifar/orderDP/orderDP.py`、`cifar/orderDP/sc_orderdp.py`、`imagenet/orderdp_dataloader.py` 中按“论文位置 + 公式含义 + 代码行”逐处添加中文/英文注释；另外新增 `cifar/verify_formula.py` 对 Eq. (3)、Eq. (5)、Theorem 1 做数值验证（结果见 §5.1）。

**关键兼容性修复**：PyTorch ≥2.4 的 `BatchSampler.__iter__` 每取一个 batch 就会调用一次 `iter(sampler)`；原版 `IBSampler.__iter__` 每次返回 `self` 并调用 `reset()`，导致无限循环。本 fork 改为返回底层 `self.iter_obj`（`orderDP.py` L304–L310，`sc_orderdp.py` L320–L324），原版逻辑不变、训练可在现代 PyTorch 上正常运行。

---

## 4. 安装说明、数据集准备、依赖说明与运行命令

### 4.1 环境与依赖

- 操作系统：Windows 11（同样适用于 Linux / macOS）
- Python ≥ 3.9（本报告实测 Python 3.11.9）
- 核心依赖：`torch`、`torchvision`、`numpy`、`matplotlib`（CPU 版即可跑通全部演示；GPU 训练复现论文需 CUDA ≥ 11.0）
- Agent 依赖：Python 标准库（`urllib`/`xml`/`json`），无需第三方包

```bash
# 建议在仓库根目录创建虚拟环境
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# CPU 版 PyTorch（无 NVIDIA GPU 时）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install numpy matplotlib
```

### 4.2 数据集准备

- **CIFAR-10 / CIFAR-100**：`examples/run_orderdp_cpu.py` 支持自动下载（`torchvision.datasets.CIFAR10(root=...)`）。本次实测因官方源较慢，手动下载后放置：
  ```text
  course-work/data/cifar-10-python.tar.gz      # 通过 --data-dir 指定
  ```
  `torchvision` 会自动解压到 `cifar-10-batches-py/`。
- **ImageNet-1K**：按原 README 准备 `IMAGENET_ROOT/train` 与 `IMAGENET_ROOT/val`，修改 `imagenet/r50_orderdp_90epoch.sh` 中路径后运行。
- **合成不平衡数据**：无需下载，`--dataset imbalanced --imbalance 12` 自动生成类别样本数按指数递减的 4 类高斯分类任务，用于演示类条件分层对少数类的效果。
- **Agent 检索**：无需数据；首次运行联网查询 arXiv / OpenAlex / Google Patents，结果缓存在 `agent/cache/`，二次运行离线可复现。

### 4.3 运行命令（全部在本 fork 根目录执行）

```bash
# 1) 公式数值验证（Eq.3 权重归一化 / 蒙特卡洛入选概率 / Theorem 1 无偏性）
python cifar/verify_formula.py --out results/pytorch/verify_formula.json

# 2) 文献调研与创新点查新 Agent（生成综述 + 专利交底书草案 + journal.json）
python -m agent.run --out "agent产生的相关进展综述.md"

# 3) CPU 复现实验：全量 / OrderDP / SC-OrderDP 三模式
python examples/run_orderdp_cpu.py --dataset cifar10 --method full \
    --epochs 10 --train-size 2000 --test-size 500 --batch-size 128 --lr 0.05 \
    --out results/pytorch/cifar10_full.json
python examples/run_orderdp_cpu.py --dataset cifar10 --method orderdp \
    --epochs 10 --train-size 2000 --test-size 500 --batch-size 128 --lr 0.05 \
    --random-len-ratio 0.5 --top-q-ratio 0.6 --out results/pytorch/cifar10_orderdp.json
python examples/run_orderdp_cpu.py --dataset cifar10 --method sc_orderdp \
    --epochs 10 --train-size 2000 --test-size 500 --batch-size 128 --lr 0.05 \
    --random-len-ratio 0.5 --top-q-ratio 0.6 --adaptive \
    --out results/pytorch/cifar10_sc_orderdp.json

# 4) 原始仓库 CIFAR 训练入口（需要 GPU，论文默认 200 epoch）
python cifar/orderDP_example.py --model r18 --dataset cifar100 --optimizer sgd \
    --max-lr 0.03 --batch-size 128 --num_epoch 200 --use_orderDP \
    --random_len_ratio 0.5 --top_q_ratio 0.6 --available_GPU 0

# 5) 生成图表与终端结果截图
python docs/make_flowchart.py
python docs/make_results_plots.py
python docs/make_terminal_shots.py
```

> 说明：`cifar/orderDP_example.py` 默认 `torch.cuda.set_device(...)`，无 GPU 时请用 `examples/run_orderdp_cpu.py`（CPU 版，支持 CIFAR-10 子集与合成不平衡数据）；`--adaptive` 仅对 `sc_orderdp` 生效。

---

## 5. 测试 / 运行结果截图与结果分析

### 5.1 公式数值验证

命令：`python cifar/verify_formula.py --out results/pytorch/verify_formula.json`

- 权重归一化：五组 $(n,s,q)$ 下 $\sum_j\gamma_j/q=1$（误差 < 1e-9）；
- 蒙特卡洛验证 Eq. (7)–(10)：$n=12,s=6,q=3$，20000 次随机候选池抽样得到的入选频率与闭式 $\gamma_j$ 最大绝对误差 0.0048（RMSE 0.0021）；
- Theorem 1 无偏性：$n=10,s=5,q=2,d=4$，50000 次估计的 $\mathbb{E}[\tilde g]$ 与替代梯度 $\nabla L_q$ 最大误差 0.0026，而与全量梯度 $\nabla L$ 误差 0.302 — 直接验证了“对 $L_q$ 无偏、对 $L$ 有偏”的论文核心结论。

![公式验证结果图](results/pytorch/verify_formula.png)

终端输出截图：`docs/images/shot_verify_formula.png`。

### 5.2 CIFAR-10 CPU 对比实验（3 seeds × 10 epochs）

设置：CIFAR-10 分层子集 train=2000 / test=500，SmallCNN（94,986 参数），SGD lr=0.05 + OneCycle 退火；
OrderDP 取原论文默认探索率 $s/|D|=0.5$、利用率 $q/s=0.6$（剪枝比例 70%）；
SC-OrderDP 额外启用类条件分层 + 陈旧度校正（窗口 W=3, β=0.5, 刷新比例 5%）+ 梯度反馈控制器；
3 个随机种子 0/1/2。

| 方法 | 测试精度（3-seed 均值） | 每轮前向样本数 | 10 epoch 总前向样本 | 训练耗时 |
|---|---|---|---|---|
| full-data baseline | **48.87% ± 3.93%** | 2000 | 20000 | 26.4 s |
| OrderDP（原论文算法） | 33.27% ± 1.68% | 600 | 6000 | 12.2 s |
| SC-OrderDP（本 fork 扩展） | 30.60% ± 5.57% | ~550 | 5600 | 12.8 s |

**等前向预算对照**：full-data 只训 3 个 epoch（6000 样本前向）达到 35.00%，OrderDP 训 10 个 epoch（6000 样本前向）达到 35.20%——在短训练、小模型场景下 OrderDP 与全量训练在等算力下精度相当，直接体现其剪枝节省前向/反传的作用。

**如实说明**：这是 CPU 上的小规模演示（2,000 张图、10 epoch、小 CNN），不是论文的 200 epoch ResNet-18/50 全量设定，不能复现论文的绝对精度数字；OrderDP/SC-OrderDP 在短 epoch 下因每轮只看 30% 数据收敛更慢（full 3 epoch 等预算时差距消失）。SC-OrderDP 在 3-seed 均值上略低于 OrderDP，且方差较大（seed 0: 24.2%，seed 1: 33.2%，seed 2: 34.4%）：一方面是该小模型+短训练的噪声，另一方面实测中自适应控制器在训练早期梯度范数变化大时会一度把剪枝比例调高，尚未带来稳定增益；类条件分层与陈旧度机制的收益需要更长训练与更细超参（论文级 200 epoch / ResNet-18）才能真正体现，这也是后续工作。

![CIFAR-10 对比曲线](results/pytorch/cifar10_compare.png)

终端运行截图：`docs/images/shot_cifar10_compare.png`。

### 5.3 合成不平衡数据实验

设置：4 类，指数不平衡（最大/最小类样本比约 12:1），train≈2400 / test≈600，MLP(32→128→128→4)，
10 epoch，lr=0.1，OrderDP 与 SC-OrderDP 同样 $s/|D|=0.5, q/s=0.6$。

| 方法 | 测试精度 | 最差类精度 | 10 epoch 总前向样本 | 耗时 |
|---|---|---|---|---|
| full-data baseline | 99.83% | 99.72% | 23980 | 2.9 s |
| OrderDP | 99.83% | 99.72% | 7190 | 2.3 s |
| SC-OrderDP | 99.83% | 99.72% | 5930 | 2.3 s |

在此容易的合成任务三者都达 99.8%，但在相同精度下 SC-OrderDP 前向样本量最少（比 OrderDP 少约 17%），显示类条件配额 + 自适应比例可进一步压低剪枝预算；同时该任务下最差类精度三方法一致，未观察到 SC-OrderDP 的显著优势（见 §5.2 如实说明）。

![合成不平衡数据曲线](results/pytorch/curve_imbalanced.png)

### 5.4 Agent 运行截图

`python -m agent.run --out "agent产生的相关进展综述.md"` 的终端日志截图：`docs/images/shot_agent_run.png`；完整日志见 `docs/logs/agent_run.txt`，搜索树与全部检索记录见 `agent/journal.json`。

![Agent 运行截图](docs/images/shot_agent_run.png)

### 5.5 复现结果文件清单

- `results/pytorch/verify_formula.json`、`verify_formula.png`
- `results/pytorch/cifar10_{full,orderdp,sc_orderdp}_s{0,1,2}.json` 及 `.log`、`cifar10_compare.png`
- `results/pytorch/imb10_{full,orderdp,sc_orderdp}.json`、`curve_imbalanced.png`
- `docs/logs/*.txt`、`docs/images/shot_*.png`、`docs/images/orderdp_flowchart.png/.svg`

---

## 6. Git 与开源协作过程记录

- 从上游 `shengze-xu/OrderDP` fork 到 `siye566/OrderDP`（GitHub Fork），本地克隆 `course-work/OrderDP-fork`；
- 分支与提交：`main` 分支上以原子提交记录“公式注释 + 兼容修复 + SC-OrderDP 扩展 + Agent + 文档 + 实验结果”；
- `agent/cache/` 缓存检索响应使 Agent 支持离线可复现；`.gitignore` 保留大数据集（cifar10/ 等）不入库；
- 结果文件与截图纳入仓库，便于对照报告复核。

---

## 7. 答辩要点（PPT 版）

见 `docs/OrderDP_课程汇报.pptx`（共 9 页），内容顺序：
① 选题与 CCF-A/12 个月核验 → ② 论文困难与创新点 → ③ 方法流程图（创新点标注 I1–I6）→ ④ 公式-代码对照表 → ⑤ 安装/数据/运行 → ⑥ 测试结果与截图 → ⑦ 与 Agent 配合寻找创新点的过程（AIDE 式搜索树、117 篇文献+76 专利、20% 最大覆盖）→ ⑧ 专利性三步法论证 → ⑨ 总结与不足。

## 8. 局限与后续工作

1. CPU 演示实验规模小（CIFAR-10 子集 2000 图、10 epoch、SmallCNN），不能替代论文的 200 epoch ResNet-18/50/ImageNet-1K 复现；SC-OrderDP 在短训练下未显示稳定增益；
2. SC-OrderDP 目前用类内配额 + 类均衡系数近似类条件 $\gamma_j^{(c)}$ 重加权，尚未像 OrderDP 主定理那样给出类条件替代目标的严格收敛/泛化证明（后续可沿 Appendix A.1 的组合计数推导类条件 $\gamma_j^{(c)}$ 并做理论分析）；
3. Agent 的查新是基于关键词覆盖度的透明规则筛，不是专利审查员级别的语义检索；Google Patents 部分查询会触发 503（已做失败缓存以保持可复现），正式申请专利前须由专业机构补充完整查新；
4. 自适应控制器 (I6) 在本次短训练实验中触发过较激进的比例调整，后续需加更平滑的滞后/限幅与消融实验验证增益。
