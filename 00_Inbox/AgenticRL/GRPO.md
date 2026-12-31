---
tags:
  - 强化学习
aliases:
  - GRPO
  - 组相对策略优化
publish: false
---

# 组相对策略优化

**组相对策略优化** (Group Relative Policy Optimization, GRPO) 是 DeepSeek 团队于 2024 年在 [DeepSeekMath](https://arxiv.org/abs/2402.03300)[^1] 中提出的一种策略梯度算法，最初用于降低数学推理模型在强化学习阶段的显存与计算开销。让 GRPO 受到广泛关注的，是次年发布的 [DeepSeek-R1](https://www.nature.com/articles/s41586-025-09422-z)[^2]。

2024 年，OpenAI 的 [o1](https://openai.com/index/learning-to-reason-with-llms/) 展示了长思维链推理的潜力。给模型更多时间思考，它就能解出更多复杂的数学和编程问题。然而，o1 的模型权重并未公开，调用 API 的费用也相当高。2025 年 1 月，DeepSeek 发布了使用 GRPO 进行强化学习的 R1。根据 DeepSeek 公布的评测结果，R1 在多项数学与编程任务上的表现与 o1 相当，在 AIME 2024 和 LiveCodeBench 上甚至略有领先，而每百万输出 token 的 API 价格仅为 2.19 美元，约为当时 o1 的 1/27。[^3] DeepSeek 还公开了模型权重，并详细介绍了奖励设计、数据构造与策略优化的过程。**R1 由此为开源社区提供了一条训练高性能推理模型的可行路线，GRPO 正是其中的核心算法。**

在经典的 [[00_Inbox/AgenticRL/RLHF|RLHF]] 中，奖励模型可以为一条完整的回答打分。但仅凭这个分数，我们很难判断**这次回答比模型在同一问题上的通常表现好多少**。利用 [[00_Inbox/强化学习/PPO|PPO]] 更新策略时，我们通常会额外训练一个价值网络 (Critic)，根据问题和已经生成的内容预测后续的期望回报，进而估计每个 token 的优势。对于大语言模型而言，这会带来可观的显存与计算开销。

对于同一个问题，**能否让模型多回答几次，用这组回答的平均得分作为比较的基准？** 这正是 GRPO 的出发点。在只对完整回答打分的情况下，GRPO 根据每条回答在组内的相对表现估计优势，再沿用 PPO 的裁剪代理目标更新策略，从而省去了额外的价值网络。

## 组相对优势估计

> [!todo] 一道题只有一个基线，如何用它指导每个 token 的学习？
> 价值网络会随着回答的生成不断更新对后续回报的预期，组内平均奖励却只反映模型在这道题上的整体表现。先从完整回答的策略梯度解释为什么可以共享基线，再讨论如何利用同一问题的多次采样估计它。
>
> 参考 [[00_Inbox/强化学习/REINFORCE算法#引入基线|REINFORCE 的基线]]、[DeepSeekMath §4.1.1](https://arxiv.org/pdf/2402.03300#page=13)。

### 完整回答的策略梯度

> [!todo] 为什么一次评分可以用于更新整条回答？
> 从 RLHF 式 (3) 暂时取 $\beta=0$，固定问题 $x$，只在回答结束时给出奖励 $R(x,y)$。先把完整回答 $y$ 视为一次采样，引入只依赖于问题的基线 $b(x)$，再利用自回归分解展开 $\nabla_\theta\log\pi_\theta(y\mid x)$。
>
> 用一个 tip 说明各个 token 共享的是 $R(x,y)-b(x)$ 这个权重。每个位置的对数概率梯度仍然不同，也不能据此判断每一步对最终结果的贡献。这里保留求和，等构造代理目标时再讨论长度平均。
>
> 参考 [[00_Inbox/AgenticRL/RLHF#奖励函数的构造|RLHF 的奖励函数]]、[[00_Inbox/强化学习/REINFORCE算法#从轨迹概率到动作概率|轨迹概率的分解]]、[Back to Basics §2.2](https://arxiv.org/pdf/2402.14740#page=5)。

### 利用组内采样估计基线

> [!todo] 如何知道模型在这道题上通常能获得多少奖励？
> 对同一个 $x$，从采样策略独立生成 $K$ 条回答 $y_i$，记 $R_i=R(x,y_i)$。从期望奖励引出样本均值 $\overline R$，得到 $R_i-\overline R$。说明为什么要分题比较，以及该均值与初始状态价值的联系。
>
> 支线回应 REINFORCE 的基线条件。组均值包含当前回答，令 $\overline R_{-i}$ 为其余回答的均值，推导 $R_i-\overline R=\frac{K-1}{K}(R_i-\overline R_{-i})$。借此介绍 RLOO，并限定梯度缩放结论的适用范围。
>
> 参考 [Back to Basics §2.3](https://arxiv.org/pdf/2402.14740#page=6)、[Berkeley Scalable AI 第 14 讲](https://scalable-ai.eecs.berkeley.edu/F2026/assets/lecture_slides/lecture14.pdf#page=11)、[RLHF Book 第 6 章](https://rlhfbook.com/c/06-policy-gradients)。

### 组内奖励标准化

> [!todo] 减去平均奖励之后，为什么还要除以标准差？
> 固定同一组回答，分别考察给所有奖励加上常数、乘以正数会发生什么。由此区分中心化与尺度调整，再给出原始 GRPO 的组相对优势 $\hat A_{i,t}=\hat A_i$。说明组内同分时如何处理零标准差。
>
> 用 definition 独立定义结果监督下的优势估计，注明采样方式、组大小和标准差约定。用 info 简述过程监督如何累加后续步骤的奖励，交代何时同一回答中的 token 不再共享优势。
>
> 参考 [DeepSeekMath §4.1.2–4.1.3](https://arxiv.org/pdf/2402.03300#page=14)、[DeepSeek-R1 §2.1–2.2](https://arxiv.org/pdf/2501.12948#page=3)。

## GRPO 的优化目标

> [!todo] 得到组相对优势之后，PPO 的哪些部分可以继续使用？
> 从 PPO 式 (14) 出发，依次说明优势来自哪里、在哪个粒度进行裁剪、如何汇总不同长度的回答。最后把第一节暂时略去的 KL 正则项加回来。
>
> 参考 [[00_Inbox/强化学习/PPO#PPO-Clip 的优化目标|PPO-Clip 的优化目标]]、[DeepSeekMath 式 (3)](https://arxiv.org/pdf/2402.03300#page=13)。

### 从 PPO 到 GRPO

> [!todo] 同一回答中的 token 共享优势，裁剪时也共用一个概率比吗？
> 将状态与动作写为 $s_{i,t}=(x,y_{i,<t})$ 和 $a_{i,t}=y_{i,t}$，沿用 PPO 的记号 $w_{i,t}(\theta)$。先写单个 token 的裁剪项，再按原论文对每条回答的 $T_i$ 个 token 取平均，最后对组内 $K$ 条回答取平均。
>
> 对照第一节的求和，点明 $1/T_i$ 是额外的加权选择。用 tip 区分回答级评分、token 级裁剪和损失聚合，避免把完整回答的概率比直接代入单步裁剪项。
>
> 参考 [DeepSeekMath §4.1.1](https://arxiv.org/pdf/2402.03300#page=13)、[DeepSeek-V3.2 式 (5)–(6)](https://arxiv.org/pdf/2512.02556#page=7)。

### KL 正则化

> [!todo] 为什么不沿用 RLHF 中的做法，将 KL 惩罚计入奖励？
> 对照两种写法，说明将 KL 项单独放入目标后，组内比较只使用任务奖励。用 tip 区分用于计算裁剪权重的旧策略 $\pi_{\text{old}}$ 和用于衡量策略偏移的参考策略 $\pi_{\text{ref}}$。
>
> 分两条支线讨论。先在给定前缀、从当前策略采样的条件下推导 $k_3$ 估计量，再区分估计 KL 的值与估计其梯度。结合旧策略采样，解释 DeepSeek-V3.2 为什么增加重要性权重。
>
> 参考 [[00_Inbox/AgenticRL/RLHF#奖励函数的构造|RLHF 的 KL 惩罚]]、[DeepSeekMath 式 (4)](https://arxiv.org/pdf/2402.03300#page=14)、[KL 梯度估计中的常见问题](https://arxiv.org/abs/2506.09477)、[DeepSeek-V3.2 式 (7)](https://arxiv.org/pdf/2512.02556#page=7)。

### GRPO 的完整优化目标

> [!todo] 如何把组内优势、裁剪和 KL 正则化合并为一个目标？
> 用 definition 给出 DeepSeekMath 中结果监督版 GRPO 的最大化目标。完整注明问题分布、采样策略、组大小、回答长度、优势、概率比和超参数。标出同一批数据中哪些量保持固定，哪些量随 $\theta$ 改变。
>
> 参考 [DeepSeekMath §4.1](https://arxiv.org/pdf/2402.03300#page=13)、[Understanding GRPO: PPO without the Critic](https://huggingface.co/blog/garg-aayush/derive-grpo-loss)。以原论文的逐 token 写法为准。

## GRPO 的算法实现

> [!todo] 一批问题如何变成可以反复使用的训练数据？
> 按采样、评分、组内计算优势、分批更新的顺序组织。对照 PPO 说明省去价值网络后少了哪些计算，又增加了哪些采样开销。
>
> 参考 [[00_Inbox/强化学习/PPO#PPO 的算法实现|PPO 的算法实现]]、[DeepSeekMath 算法 1](https://arxiv.org/pdf/2402.03300#page=14)。

### 训练数据集的构造

> [!todo] 哪一步必须保留同一问题下的所有回答？
> 从 $B$ 个问题、每题 $K$ 条回答出发，追踪奖励、组内统计量与优势的对应关系。说明何时可以打乱回答、划分 Mini-batch，以及如何保存或重算旧策略和参考策略的对数概率。
>
> 参考 [Thinking Machines 的首个 RL 训练循环](https://tinker-docs.thinkingmachines.ai/tutorials/basics/first-rl/)、[Stanford CS336 作业 5](https://github.com/stanford-cs336/assignment5-alignment)。注意前者只减去组内均值。

### 策略网络的更新

> [!todo] 如何从一批变长回答计算策略损失？
> 根据当前策略重新计算每个生成位置的对数概率，说明如何对齐预测位置与目标 token、屏蔽 Prompt 和 Padding、按有效回答长度聚合损失。指出优势与旧策略、参考策略的对数概率不参与反向传播。
>
> 用 tip 联系 PPO 中第一次更新与后续更新的区别。用 info 对照实现中的奖励缩放、KL 系数和损失聚合选项，避免将框架的默认配置当作原始算法。
>
> 参考 [[00_Inbox/强化学习/PPO#训练数据集的构造|PPO 的训练数据]]、[TRL GRPOTrainer](https://huggingface.co/docs/trl/en/grpo_trainer)、[GRPO 消融实验](https://huggingface.co/blog/garg-aayush/grpo-from-scratch)。

### GRPO 的算法流程

> [!todo] 一轮采样、一次参数更新与参考策略更新分别发生在什么时候？
> 用 pseudo 写出结果监督下的训练循环，标明旧策略快照、组内评分与多次参数更新的位置。将原论文中更新奖励模型和参考策略的外层迭代放入支线，说明与固定奖励函数训练的区别。
>
> 参考 [DeepSeekMath 算法 1 与 §4.1.4](https://arxiv.org/pdf/2402.03300#page=14)、[DeepSeek-R1 §2.1](https://arxiv.org/pdf/2501.12948#page=3)。

## 算法总结与局限

> [!todo] 省去价值网络之后，哪些选择仍然影响学习效果？
> 先用 summary 串联组内比较、优势估计与策略更新。正文只讨论从原始目标中能直接观察到的四个问题，后续方法放在 info 中，具体推导留给后续笔记。
>
> - **组内同分**。所有回答都答对或都答错时，任务奖励还能提供怎样的相对学习信号？联系 [DAPO §3.2](https://arxiv.org/pdf/2503.14476#page=5) 的动态采样。
> - **问题权重**。除以组内标准差如何改变不同问题的相对权重？对照 [Dr. GRPO §3.1](https://arxiv.org/pdf/2503.20783#page=6) 与 [Why GRPO Needs Normalization](https://arxiv.org/abs/2601.23135) 的分析条件。
> - **回答长度**。先对每条回答取平均与对所有有效 token 取平均，分别给了哪些样本更大的权重？对照 [Dr. GRPO §3.2](https://arxiv.org/pdf/2503.20783#page=6) 和 [DAPO §3.3](https://arxiv.org/pdf/2503.14476#page=6)。
> - **裁剪粒度**。整条回答共享一个分数时，逐 token 裁剪与按序列裁剪有何区别？引向 [GSPO §4.1](https://arxiv.org/pdf/2507.18071#page=3)。

[^1]: Zhihong Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. arXiv:2402.03300, 2024.

[^2]: Daya Guo et al. *DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning*. Nature 645, 633–638, 2025. [模型权重与评测结果](https://github.com/deepseek-ai/DeepSeek-R1#4-evaluation-results)中的对照模型为 OpenAI o1-1217。

[^3]: 按 [DeepSeek-R1 发布公告](https://api-docs.deepseek.com/news/news250120/)与 [OpenAI o1 定价](https://developers.openai.com/api/docs/models/o1)计算，两者每百万输出 token 分别为 2.19 美元和 60 美元。这里比较的是 API 输出单价，单次任务的费用还取决于实际消耗的输入和输出 token 数量。
