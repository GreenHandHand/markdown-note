---
tags:
  - 强化学习
aliases:
  - GRPO
  - 组相对策略优化
publish: false
---

# 组相对策略优化

**组相对策略优化** (Group Relative Policy Optimization, GRPO) 是 DeepSeek 团队在 [DeepSeekMath](https://arxiv.org/abs/2402.03300)[^1] 中提出的一种策略梯度算法，后来也用于 [DeepSeek-R1-Zero 和 DeepSeek-R1](https://www.nature.com/articles/s41586-025-09422-z) 的强化学习训练。

在经典的 [[00_Inbox/AgenticRL/RLHF|RLHF]] 中，奖励模型可以为一条完整的回答打分。但仅凭这个分数，我们很难判断**这次回答比模型在同一问题上的通常表现好多少**。利用 [[00_Inbox/强化学习/PPO|PPO]] 更新策略时，我们通常会额外训练一个价值网络 (Critic)，根据问题和已经生成的内容预测后续的期望回报，进而估计每个 token 的优势。对于大语言模型而言，这会带来可观的显存与计算开销。

对于同一个问题，**能否让模型多回答几次，用这组回答的平均得分作为比较的基准？** 这正是 GRPO 的出发点。在只对完整回答打分的情况下，GRPO 根据每条回答在组内的相对表现估计优势，再沿用 PPO 的裁剪代理目标更新策略，从而省去了额外的价值网络。

[^1]: Zhihong Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. arXiv:2402.03300, 2024.
