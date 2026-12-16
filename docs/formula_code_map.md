# 论文公式与程序代码文件名 / 行数对照表

- 论文：**OrderDP: A Theoretically Guaranteed Lossless Dynamic Data Pruning Framework**（ICLR 2026）
- 论文链接：https://arxiv.org/abs/2606.08574
- 原始代码：https://github.com/shengze-xu/OrderDP
- Fork 代码：https://github.com/siye566/OrderDP
- 行号基准：本 fork 中已加注释的版本（commit 见仓库 `git log`）

## 1. 核心公式 / 算法 ↔ 代码对照

| 论文位置 | 公式 / 算法内容 | 代码文件 | 函数 / 类 | 行号 | 说明 |
|---|---|---|---|---|---|
| Eq. (1) | 经验风险 $L(\theta)=\frac{1}{n}\sum_{i=1}^n L_i(\theta,z_i)$ | `cifar/orderDP/orderDP.py` | `OrderDP.__init__` | L143–L150 | `self.scores = torch.ones(n)*3` 保存 $H_1(\theta_1,z_i)=L_i$ 作为初始评分 |
| Algorithm 1 L3 | 均匀随机抽候选池 $S_t\subset D,\ |S_t|=s$ | `cifar/orderDP/orderDP.py` | `OrderDP.prune` | L219–L220 | `np.random.choice(n, self.random_len, replace=False)`（无放回探索） |
| Algorithm 1 L4–5 | $Q_t=\arg\max_{|Q|=q}\sum_{i\in Q}H_t(\theta_t,z_i)$，取 Top-q | `cifar/orderDP/orderDP.py` | `OrderDP.prune` | L221–L228 | `torch.topk(self.scores[selected_indices], self.top_q, largest=True)` |
| Eq. (3) | 排序统计权重 $\gamma_j=\sum_{l=\max(1,s-n+j)}^{\min(q,j)}\frac{\binom{j-1}{l-1}\binom{n-j}{s-l}}{\binom{n}{s}}$ | `cifar/orderDP/orderDP.py` | `orderdp_gamma_weights` | L31–L60 | 新增的闭式实现（原仓库中被注释掉未启用，见原 `compute_expression`） |
| Eq. (3) 归一化 | 替代损失 $L_q(\theta)=\frac{1}{q}\sum_j\gamma_j L_{(j)}(\theta)$，$\sum_j\gamma_j/q=1$ | `cifar/orderDP/orderDP.py` | `normalized_surrogate_weights` | L63–L73 | 返回 $\gamma_j/q$ 概率权重，Appendix A.2 结论的代码化 |
| Appendix A.1 Eq. (7)–(10) | 证明 $P((j)\in Q_t)=\gamma_j$（Theorem 1 的证明） | `cifar/orderDP/orderDP.py` | `orderdp_gamma_weights` 文档串 | L42–L49 | 注释说明组合计数推导与代码的对应关系 |
| Theorem 1 / Eq. (4) | $\mathbb{E}[\tilde g_t]\in\partial L_q(\theta_t)$，对替代目标无偏 | `cifar/orderDP/orderDP.py` | `OrderDP.update` | L158–L197 | 每批返回 `values.mean()` = $\frac1q\sum_{i\in Q_t}\nabla L_i$；均值梯度即子梯度 |
| Algorithm 1 L7 | $\tilde g_t\in\partial L_{Q_t}(\theta_t)=\frac1q\sum_{i\in Q_t}\nabla L_i(\theta_t,z_i)$ | `cifar/orderDP/orderDP.py` | `OrderDP.update` | L192–L197 | 损失以 `reduction='none'` 计算，`values.mean()` 后 `backward()` |
| Algorithm 1 L11 | 仅保留样本刷新评分：$H_{t+1}=L_i$ if $i\in Q_t$，否则 $H_{t+1}=H_t$ | `cifar/orderDP/orderDP.py` | `OrderDP.update` | L190–L192 | `self.scores[indices.cpu().long()] = loss_val.cpu()` 只更新当前批次索引 |
| Algorithm 1 L9 | $\theta_{t+1}=\theta_t-\eta_t\tilde g_t$ | `cifar/orderDP_example.py` | `train_orderDP` / `train_normal` | 原文 L259–L330（参见 fork 内该文件） | `scaler.step(optimizer)` / `optimizer.step()`，配合 OneCycleLR 调度 |
| Eq. (6) / Theorem 3 | 凸-G-Lipschitz 假设下 $\min_{t\le T}\mathbb{E}[L_q(\theta_t)-L_q(\theta^*)]\le\frac{\eta_{\max}(\|\theta_1-\theta^*\|^2+G^2\sum\eta_t^2)}{2\eta_{\min}\sum\eta_t}$ | `cifar/orderDP/orderDP.py` | `OrderDP.update` / `OrderDP.stop_prune` | L158–L170, L263–L268 | 代码中通过 `update()` 的子梯度无偏保证定理条件；`stop_prune` 保留发布版退火兼容开关（论文算法本身无需退火） |
| Theorem 4 | 泛化误差界 = 剪枝偏差项 $\sqrt{2C_sB\ldots}-Q_n$ + 优化误差项 | `cifar/orderDP/orderDP.py` | `OrderDP.prune` / `OrderDP.__init__` | L128–L137, L207–L238 | 注释说明 $s=q$ 时退化为 SGD、偏差消失；$q\to s$ 偏差减小 |
| Sec. 2.1 剪枝比例 | 精确剪枝比例 $1-(q/s)(s/|D|)=1-q/n$ | `cifar/orderDP/orderDP.py` | `OrderDP.__init__` | L136–L142 | `random_len=int(r*|D|)`、`top_q=int(q_ratio*random_len)`，乘积决定比例 |
| Fig. 9–11 样本使用统计 | 统计每个样本被选中的次数分布 | `cifar/orderDP/orderDP.py` | `OrderDP.prune` / `get_sample_usage` | L230–L237, L257–L260 | `self.sample_usage[idx] += 1`、`self.num_pruned_samples` |
| Algorithm 1 整体循环 | 每个 epoch 调用一次 `prune()`，按 epoch 重置采样 | `cifar/orderDP/orderDP.py` | `IBSampler.reset/__iter__` | L284–L310 | 兼容 PyTorch≥2.4 的 BatchSampler 修复（`__iter__` 返回 `iter_obj` 而非 `self`） |
| Eq. (3) 对应 ImageNet 实现 | 与 CIFAR 版等价的 ImageNet 数据加载与 Top-q 选择 | `imagenet/orderdp_dataloader.py` | `OrderDP.prune` / `__setscore__` | L57–L72, L45–L48 | `np.random.choice` + `torch.topk`；`__setscore__` 对应 Algorithm 1 L11 |
| Eq. (3) 对应 ImageNet 训练 | ImageNet 训练入口 | `imagenet/prune_experiment_orderdp.py` | — | L1–L529 | 与 CIFAR 训练脚本一致地调用 OrderDP dataloader |

## 2. 本 fork 新增的公式验证与扩展（SC-OrderDP）对照

| 公式 / 概念 | 代码文件 | 函数 / 类 | 行号 | 说明 |
|---|---|---|---|---|
| Eq. (3) 数值校验、定理 1 蒙特卡洛无偏性校验 | `cifar/verify_formula.py` | `check_normalization` / `check_monte_carlo` / `check_unbiasedness` | L31–L125 | 输出 `results/pytorch/verify_formula.json` |
| Eq. (5) / Prop. 2 渐近分布 $\gamma(z)=\sum_{l=1}^q z^{l-1}(1-z)^{s-l}\frac{s!}{(l-1)!(s-l)!}$、$1-\gamma(z)/s$ 为 Beta(q,s−q) CDF | `cifar/orderDP/orderDP.py` | `normalized_surrogate_weights` 文档串 | L63–L73 | 论文式 (5) 的说明注释 |
| 类条件替代损失 $L_q^{(c)}$ 与类内 $\gamma_j^{(c)}$ 重加权（创新点 I5） | `cifar/orderDP/sc_orderdp.py` | `SC_OrderDP._select_class_stratified` | L176–L238 | 按类别分层抽样、类内 Top-q、按 $n_c/(C\cdot q_c)$ 保持类均衡 |
| 陈旧度年龄 $a_i$（I1） | `cifar/orderDP/sc_orderdp.py` | `SC_OrderDP.prune` / `update` | L90–L94, L113–L126, L263–L292 | 每轮 `age += 1`，入选样本 `age[idx]=0` |
| 未入选样本轻量前向刷新（I2） | `cifar/orderDP/sc_orderdp.py` | `_cheap_refresh_stale` / `refresh_scores` | L240–L261 | 窗口 $a_i\ge W$ 的样本按比例做 `torch.no_grad()` 前向刷新 |
| 探索补偿评分 $\tilde H_i=H_i+\beta\sqrt{a_i}$（I3） | `cifar/orderDP/sc_orderdp.py` | `_select_class_stratified` / `_select_global` | L180–L184, L234 | 仅在选样评分中使用，不改变反传目标 |
| 梯度反馈自适应控制器（I6） | `cifar/orderDP/sc_orderdp.py` | `SC_OrderDP.observe_gradient` | L130–L174 | EMA 梯度范数变化率阈值调整探索率 $\rho=s/|D|$ 与利用率 $\kappa=q/s$ |
| 对比实验入口（full / OrderDP / SC-OrderDP 三模式） | `examples/run_orderdp_cpu.py` | `train` | L1–L360 | CPU 可运行，CIFAR-10 子集与合成不平衡数据双数据集 |
| 方法流程图（创新点 I1–I6 标注） | `docs/make_flowchart.py` | `main` | L1–L130 | 输出 `docs/images/orderdp_flowchart.png/.svg` |
| 实验结果作图 | `docs/make_results_plots.py` | `plot_curves` / `plot_formula` / `plot_cifar` | L1–L190 | 输出 `results/pytorch/*.png` |
| 文献调研 + 查新 Agent | `agent/`（`sources.py`/`evaluator.py`/`operators.py`/`schema.py`/`search.py`/`run.py`） | `ResearchAgent.run` | 见各文件 | AIDE 风格 solution tree + best-first search + 评测器 + 工具执行算子 |

## 3. 行号复核命令

```bash
# 查看关键公式所在行
grep -n -E "def orderdp_gamma_weights|def normalized_surrogate_weights|self.scores\[indices|return values.mean|torch.topk|np.random.choice" cifar/orderDP/orderDP.py
# 查看创新点所在行
grep -n -E "class SC_OrderDP|def _select_class_stratified|def observe_gradient|def _cheap_refresh_stale|def refresh_scores" cifar/orderDP/sc_orderdp.py
```
