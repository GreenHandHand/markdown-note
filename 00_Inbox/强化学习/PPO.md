---
tags:
  - 强化学习
aliases:
  - PPO
  - 近端策略优化
---

# 近端策略优化

**近端策略优化** (Proximal Policy Optimization, [PPO](https://arxiv.org/abs/1707.06347)[^1]) 是 Schulman 等人于 2017 年提出的一类策略梯度算法，也是大语言模型对齐中常用的强化学习方法。在 InstructGPT 的 [[00_Inbox/AgenticRL/RLHF|人类反馈强化学习]] (RLHF) 阶段，OpenAI 首先利用人类对不同回答的偏好训练奖励模型，再根据奖励模型的评分，利用 PPO 调整语言模型的生成策略。

在 [[00_Inbox/强化学习/REINFORCE算法|REINFORCE]] 等策略梯度算法中，智能体利用当前策略与环境交互，根据采样得到的轨迹估计期望回报关于策略参数的梯度，再沿着梯度方向更新参数。由于梯度只反映了期望回报在当前参数附近的变化，即使梯度估计完全准确，一次过大的更新也可能使期望回报下降。那么，**知道了策略更新的方向，我们应该沿着这个方向走多远？**

一个自然的想法是通过减小学习率来控制参数的更新幅度。然而，对于由神经网络表示的策略，同样大小的参数更新，可能只使某些状态下的动作概率发生微小变化，却使另一些状态下的动作概率发生剧烈变化。PPO 的基本思想是**直接根据动作概率的变化来控制策略更新的幅度**。在利用同一批数据进行多次更新的过程中，PPO 始终以采样时的策略为参照，尽量避免新策略偏离原策略过远。

## 策略梯度算法的局限

回顾之前学习过的 REINFORCE、Actor-Critic 算法与广义优势估计，我们主要关注的是如何更加准确、高效地估计策略梯度。然而，即使我们已经获得了较为可靠的梯度估计，在实际利用梯度更新策略时，仍然面临两个问题：
- **训练稳定性**：策略梯度只能反映目标函数在当前参数附近的变化情况，过大的策略更新可能导致策略性能显著下降。
- **采样效率**：在之前的算法中，每批采样数据通常只用于一次策略更新，随后便需要重新与环境交互，难以充分利用已经获得的数据。

PPO 希望在控制策略更新幅度的同时，利用同一批采样数据进行多次策略更新。为此，我们首先从采样效率的问题入手。

### 采样分布的变化

在常规的监督学习中，我们通常会利用同一批训练数据进行多轮训练 (Epoch)，以充分利用已经获得的数据。那么，**为什么不能利用同一批轨迹多次更长策略网络？**

在 REINFORCE、Actor-Critic 算法中，虽然我们采用了不同的方式估计优势函数，但最终构造的策略网络损失函数都具有相同的形式。对于单个时间步，有
$$
\mathcal{L}_{\pi,t}(\theta)=-\gamma^{t}\operatorname{sg}(\hat{A}_{t})\log \pi_{\theta}(a_{t}\mid s_{t})
$$
在实际训练过程中，我们不断重复以下三个步骤：
1. **轨迹采样**：利用当前策略与环境交互，采集一批轨迹。
2. **优势估计**：根据采样得到的轨迹，计算各个时间步的优势估计。
3. **策略更新**：构造损失函数，通过梯度下降更新策略网络的参数。

### 采样分布的变化

回顾之前 [[00_Inbox/强化学习/REINFORCE算法#从策略梯度到损失函数|REINFORCE 损失函数的构造过程]]，我们构造上述损失函数的目的是利用自动微分机制计算策略梯度。这一估计有一个重要的前提，即**用于估计梯度的轨迹应当由当前策略采样得到。**

假设我们使用策略 $\pi_{\theta_{\text{old}}}$ 采集了一批轨迹，并尝试利用这批轨迹进行多次策略更新。
- 第一次更新时，当前策略就是采样策略，满足策略梯度估计的要求。
- 第二次更新时，当前策略已经变为 $\pi_{\theta}$，而已有的轨迹仍然服从旧策略 $\pi_{\theta_{\text{old}}}$ 所决定的轨迹分布。

由于策略本身决定了训练数据的采样分布，直接重复使用已有的轨迹通常会使策略梯度的估计产生偏差。这也是之前讨论过的 [[00_Inbox/强化学习/REINFORCE算法#^7874da|On-policy]] 性质。

## 重要性采样

现在，我们可以更加完整地认识传统策略梯度算法所面临的两个问题。
- **训练稳定性 (Training Stability)**：策略梯度只能反映目标函数在当前参数附近的变化情况，过大的策略更新可能导致策略性能显著下降。
- **采样效率 (Sample Efficiency)**：受 On-policy 性质的限制，每批采样数据通常只用于一次策略更新，难以充分利用与环境交互所获得的信息。

因此，我们希望能够在控制策略更新幅度的同时，利用同一批采样数据进行多次策略更新。

那么，既然我们已经知道重复利用数据所带来的偏差源于采样分布的变化，能否对旧策略采样得到的数据进行适当的修正，使其能够用于估计新策略的梯度？

这就引出了概率统计中的一种常用方法，**重要性采样** (Importance Sampling, IS)。

### 重要性采样的基本思想

让我们暂时脱离强化学习的背景，考虑一个更加一般的问题。

假设我们希望计算函数 $f(x)$ 在概率分布 $p(x)$ 下的期望 $\mathbb{E}_{x \sim p}[f(x)]$。根据之前学习过的蒙特卡洛方法，我们可以从分布 $p(x)$ 中独立采样 $N$ 个样本，利用样本均值估计这一期望。
$$
\mathbb{E}_{x\sim p}[f(x)]\approx \dfrac{1}{N}\sum\limits_{i=1}^{N} f(x_{i}),\qquad x_{i}\sim p(x)
$$
然而，如果我们无法直接从分布 $p(x)$ 中采样，手中只有从另一个分布 $q(x)$ 中采样得到的数据，能否利用这些数据估计原本的期望？

回顾期望的定义，我们可以对其进行一个简单的数学变换。
$$
\begin{align}
\mathbb{E}_{x\sim p}[f(x)]&=\int p(x)f(x)\text{d}x \\
&=\int q(x)\dfrac{p(x)}{q(x)}f(x)\text{d}x \\
&=\mathbb{E}_{x\sim q}\left[ \dfrac{p(x)}{q(x)}f(x) \right]
\end{align}\tag{1}
$$
经过这样的变换，我们就将一个在分布 $p(x)$ 下的期望，转化为了一个在分布 $q(x)$ 下的期望。因此，只需要对从 $q(x)$ 中采样得到的每一个样本赋予相应的权重，就可以利用这些样本估计原本的期望。

> [!definition|Definition] 重要性采样
> 重要性采样 (Importance Sampling, IS) 是一种通过对采样得到的样本进行加权，利用一个概率分布下的样本估计另一个概率分布下期望的方法。
> $$
> \mathbb{E}_{x\sim p}[f(x)]\approx\dfrac{1}{N}\sum\limits_{i=1}^{N} \dfrac{p(x_{i})}{q(x_{i})}f(x_{i}),\qquad x_{i}\sim q(x)
> $$
> 其中，$p(x)$ 称为**目标分布** (Target Distribution)，$q(x)$ 称为**采样分布** (Sampling Distribution)，$w(x)=\dfrac{p(x)}{q(x)}$ 称为**重要性权重** (Importance Weight)。

重要性权重的含义非常直观：
- 当 $p(x)>q(x)$ 时，样本 $x$ 在采样分布中出现的频率低于目标分布，因此需要增大该样本的权重。
- 当 $p(x)<q(x)$ 时，样本 $x$ 在采样分布中出现的频率高于目标分布，因此需要减小该样本的权重。

通过这样的方式，我们就能够修正采样分布与目标分布之间的差异。

> [!note]- 重要性采样的成立条件
> 在上述推导中，我们引入了 $\dfrac{p(x)}{q(x)}$，因此需要保证对于所有满足 $p(x)>0$ 的位置，都有 $q(x)>0$，即
> $$
> \operatorname{supp}(p)\subseteq \operatorname{supp}(q)
> $$
> 直观地理解，如果某个事件在目标分布下有可能发生，却永远无法从采样分布中采样得到，那么无论如何调整已有样本的权重，都无法恢复这部分缺失的信息。

### 利用旧策略估计策略梯度

现在，让我们回到策略梯度的估计问题。

之前我们已经知道，直接利用旧策略采样得到的轨迹估计新策略的梯度通常会产生偏差。而有了重要性采样之后，我们就可以将新策略对应的轨迹分布 $p_{\theta}(\tau)$ 作为目标分布，将旧策略对应的轨迹分布 $p_{\theta_{\text{old}}}(\tau)$ 作为采样分布。

> [!tip] 重要性采样使得我们可以基于一个分布估计另一个分布的期望。

沿用 [[00_Inbox/强化学习/REINFORCE算法#利用采样轨迹估计策略梯度|REINFORCE 算法]] 中的记号，用 $g_{\theta}(\tau)$ 表示单条轨迹对应的策略梯度估计。根据式 $\ref{eq:1}$，可以得到
$$
\begin{align}
\nabla_{\theta}J(\theta)&=\mathbb{E}_{\tau \sim p_{\theta}}[g_{\theta}(\tau)] \\
&=\mathbb{E}_{\tau \sim p_{\theta_{\text{old}}}}\left[ \dfrac{p_{\theta}(\tau)}{p_{\theta_{\text{old}}}(\tau)}g_{\theta}(\tau) \right]
\end{align}\tag{2}
$$
这样一来，我们只需要计算每条轨迹对应的重要性权重，就可以利用旧策略采样得到的数据估计新策略的梯度。

那么，**如何计算一条轨迹在新旧策略下的概率比值？**

回顾之前 [[00_Inbox/强化学习/REINFORCE算法#策略梯度的推导|策略梯度的推导]]，一条轨迹的生成概率由初始状态分布、策略以及环境的状态转移和奖励机制共同决定。更新策略参数不会改变初始状态分布和环境，因此在计算轨迹的概率比值时，这两部分可以直接抵消，于是有
$$
w_{\theta}(\tau)=\dfrac{p_{\theta}(\tau)}{p_{\theta_{\text{old}}}(\tau)}=\prod_{t=0}^{T-1}\dfrac{\pi_{\theta}(a_{t}\mid s_{t})}{\pi_{\theta_{\text{old}}}(a_{t}\mid s_{t})}\tag{3}
$$

> [!note] 轨迹概率比值的推导
> 根据轨迹生成概率的定义，有
> $$
> p_{\theta}(\tau)=\rho_{0}(s_{0})\prod\limits_{t=0}^{T-1} \pi_{\theta}(a_{t}\mid s_{t})P(s_{t+1},r_{t}\mid s_{t},a_{t})
> $$
> 对于同一条轨迹 $\tau$，分别计算其在新旧策略下的生成概率，可以得到
> $$
> \begin{align}
> \dfrac{p_{\theta}(\tau)}{p_{\theta_{\text{old}}}(\tau)}&=\dfrac{\rho_{0}(s_{0})\prod\limits_{t=0}^{T-1}\pi_{\theta}(a_{t}\mid s_{t})P(s_{t+1},r_{t}\mid s_{t},a_{t}) }{\rho_{0}(s_{0})\prod\limits_{t=0}^{T-1} \pi_{\theta_{\text{old}}}(a_{t}\mid s_{t})P(s_{t+1},r_{t}\mid s_{t},a_{t})} \\
> &=\prod\limits_{t=0}^{T-1} \dfrac{\pi_{\theta}(a_{t}\mid s_{t})}{\pi_{\theta_{\text{old}}}(a_{t}\mid s_{t})}
> \end{align}
> $$
> 因此，即使我们不知道环境的状态转移概率，也能够计算出每条轨迹的重要性权重。

对于单个时间步，我们将新旧策略在同一状态下选择同一动作的概率比值称为**单步重要性权重**，记为 $w_{t}(\theta)$。
$$
w_{t}(\theta)=\dfrac{\pi_{\theta}(a_{t}\mid s_{t})}{\pi_{\theta_{\text{old}}}(a_{t}\mid s_{t})}\tag{4}
$$

> [!tip] 符号约定
> PPO 原论文使用 $r_{t}(\theta)$ 表示新旧策略的动作概率比值。为与即时奖励 $r_{t}$ 区分，本文沿用重要性采样中的记号，用 $w_{t}(\theta)$ 表示单步重要性权重，用 $w_{\theta}(\tau)$ 表示整条轨迹的重要性权重。

将式 $\ref{eq:3}$ 和式 $\ref{eq:4}$ 代入式 $\ref{eq:2}$，就可以得到利用旧策略估计新策略梯度的表达式：
$$
\nabla_{\theta}J(\theta)=\mathbb{E}_{\tau \sim p_{\theta_{\text{old}}}}\left[ \left( \prod\limits_{t=0}^{T-1} w_{t}(\theta) \right) g_{\theta}(\tau) \right] \tag{5}
$$
至此，我们已经从数学上解决了新旧策略采样分布不一致的问题。当重要性采样的成立条件得到满足时，即使使用旧策略采样得到的轨迹，我们仍然能够构造出新策略梯度的无偏估计。

### 重要性采样的局限

既然重要性采样已经解决了采样分布不一致的问题，那么为什么我们还要引入其他方法？

观察式 $\ref{eq:5}$ 可以发现，每条轨迹的重要性权重由轨迹中所有时间步的动作概率比值连乘得到。
$$
w_{\theta}(\tau)=w_{0}(\theta)w_{1}(\theta)\cdots w_{T-1}(\theta)
$$
即使新旧策略在每个时间步的概率差异并不大，经过大量的连乘之后，这些差异也可能被显著放大。
- 对于重要性权重接近 $0$ 的轨迹，其对梯度估计的贡献几乎可以忽略。
- 对于重要性权重非常大的轨迹，其对梯度估计的贡献可能远远超过其他轨迹，甚至主导整个策略的更新。

这意味着，即使我们采集了大量的轨迹，最终的梯度估计也可能主要取决于其中极少数轨迹，从而导致梯度估计的方差过大。随着轨迹长度的增加以及新旧策略之间差异的扩大，这一问题通常会更加严重。

> [!note]- 为什么重要性采样可能导致方差过大？
> 考虑利用分布 $q(x)$ 下的样本估计 $\mu=\mathbb{E}_{x\sim p}[f(x)]$，记重要性权重为 $w(x)=\dfrac{p(x)}{q(x)}$。对于单个样本，其加权估计的方差为
> $$
> \begin{align}
> \operatorname{Var}_{q}[w(x)f(x)]&=\mathbb{E}_{q}[w^{2}(x)f^{2}(x)]-\mu^{2} \\
> &=\int\dfrac{p^{2}(x)}{q(x)}f^{2}(x)\text{d}x-\mu^{2}
> \end{align}
> $$
> 当某些对目标期望具有较大贡献的样本在采样分布下出现的概率非常小时，$\dfrac{p^{2}(x)}{q(x)}$ 就可能非常大，进而导致估计的方差增大。
>
> 因此，重要性采样虽然能够保证估计的无偏性，但并不保证估计具有较低的方差。

现在，我们面临的问题更加明确了。为了准确地修正整条轨迹的采样分布，我们需要计算所有时间步的动作概率比值的乘积，这恰恰是导致估计方差过大的原因。

**那么，能否只利用单个时间步的动作概率比值，就实现对策略的有效改进？**

## 策略优化的代理目标

在上一节中，我们尝试利用重要性采样，直接估计新策略的梯度。然而，为了准确地修正整条轨迹的采样分布，我们不得不计算所有时间步的重要性权重的乘积，由此带来了较大的估计方差。

那么，为了改进当前策略，我们是否一定要准确地估计新策略的梯度？

让我们回到最初的 [[00_Inbox/强化学习/REINFORCE算法#策略优化的目标|策略优化问题]]。我们希望通过调整策略参数 $\theta$，使智能体获得更高的期望累积回报。假设当前策略为 $\pi_{\theta_{\text{old}}}$，那么对于一个新的候选策略 $\pi_{\theta}$，我们真正关心的是**新策略相对于旧策略能够带来多大的性能提升**，即
$$
J(\theta)-J(\theta_{\text{old}})
$$
由于旧策略的性能 $J(\theta_{\text{old}})$ 是一个固定的常量，因此最大化上述差值与最大化 $J(\theta)$ 是完全等价的。

如果我们能够利用旧策略采集的数据，构造一个能够近似反映这一性能差异的目标函数，那么就可以通过优化这个目标函数来改进策略。**为此，我们首先需要了解，两个策略之间的性能差异究竟由什么决定？**

### 策略的性能差异

回顾之前在 [[00_Inbox/强化学习/REINFORCE算法#优势函数|优势函数]] 中学习过的内容。对于旧策略 $\pi_{\theta_{\text{old}}}$，其优势函数定义为
$$
A^{\pi_{\theta_{\text{old}}}}(s_{t},a_{t})=Q^{\pi_{\theta_{\text{old}}}}(s_{t},a_{t})-V^{\pi_{\theta_{\text{old}}}}(s_{t})
$$
仔细观察这一定义，可以发现其中两个价值函数恰好描述了两种不同的决策方式：
- $V^{\pi_{\theta_{\text{old}}}}(s_{t})$ 表示从状态 $s_{t}$ 出发，始终按照旧策略选择动作所获得的期望回报。
- $Q^{\pi_{\theta_{\text{old}}}}(s_{t},a_{t})$ 表示从状态 $s_{t}$ 出发，先执行动作 $a_{t}$，随后按照旧策略选择动作所获得的期望回报。

如果此时的动作 $a_{t}$ 是由新策略选择的，那么优势函数就能够描述仅将这一步的决策替换为新策略所带来的期望回报变化。

一个自然的想法是，既然我们能够利用优势函数评价替换一步决策所带来的收益，那么将每一步决策都逐渐替换为新策略，是否就能得到两个策略之间的整体性能差异？

事实上，这正是**性能差异引理** (Performance Difference Lemma) 所描述的内容。

> [!definition|Lemma] 性能差异引理
> 对于具有相同初始状态分布的两个策略 $\pi_{\theta_{\text{old}}}$ 和 $\pi_{\theta}$，它们之间的期望累积回报之差可以表示为
> $$
> J(\theta)-J(\theta_{\text{old}})=\mathbb{E}_{\tau \sim p_{\theta}}\left[ \sum_{t=0}^{T-1}\gamma^{t}A^{\pi_{\theta_{\text{old}}}}(s_{t},a_{t}) \right] \tag{6}
> $$
> 即新旧策略之间的差异，等于沿着新策略产生的轨迹，对旧策略的优势函数进行折扣累加后取期望。

> [!tip]- 为什么可以将每一步的优势直接累加？
> 假设我们希望将旧策略逐步替换为新策略。
>
> 最初，智能体始终按照旧策略行动。随后，我们依次将第一个动作、第二个动作、第三个动作的决策方式替换为新策略，直到整条轨迹都按照新策略生成。
>
> 考虑时刻 $t$ 的决策。此时，前 $t$ 步决策已经由新策略完成，而从当前状态开始，智能体仍然按照旧策略行动。
>
> 此时，如果只将当前这一步的决策替换为新策略，之后依然按照旧策略行动，那么这一步替换所带来的期望回报变化，恰好可以利用旧策略的优势函数进行评价。
>
> 由于每次替换都建立在前一次替换的基础上，将这些变化折扣累加，就得到了从旧策略逐渐替换为新策略所带来的整体性能变化。
>
> 这也解释了为什么性能差异引理中的**状态与动作由新策略产生，而优势函数由旧策略决定**。

> [!tip] 如何利用新策略的轨迹计算旧策略的优势？
> 回顾优势函数的定义
> $$
> A^{\pi_{\text{old}}}(s,a)=Q^{\pi_{\text{old}}}(s,a)-V^{\pi_{\text{old}}}(s)
> $$
> 当旧策略确定之后，它所对应的优势函数也就随之确定了。对于任意给定的状态–动作对 $(s,a)$，我们都可以讨论它在旧策略下的优势，**无论这个动作实际上是由哪个策略选择的**。
>
> 因此，在性能差异引理中，我们可以先利用新策略生成一条轨迹，再将其中每个状态–动作对 $(s_{t},a_{t})$ 代入旧策略的优势函数进行评价。
>
> 这一过程相当于在每个时间步都询问一个问题：*在当前状态下，如果执行新策略选择的这个动作，随后继续按照旧策略行动，相比于直接按照旧策略行动，预期回报会变化多少？*
>
> 将这些期望回报的变化折扣累加，并对新策略产生的轨迹取期望，就得到了新旧策略之间的性能差异。

> [!note]- 性能差异引理的推导
> 为了简化符号，记 $\pi_{\text{old}}=\pi_{\theta_{\text{old}}},\pi=\pi_{\theta}$。
>
> 根据之前学习过的 [[00_Inbox/强化学习/马尔科夫决策过程#贝尔曼期望方程|贝尔曼期望方程]]，我们可以将旧策略的优势函数展开为
> $$
> \begin{align}
> A^{\pi_{\text{old}}}(s_{t},a_{t})&=Q^{\pi_{\text{old}}}(s_{t},a_{t})-V^{\pi_{\text{old}}}(s_{t}) \\
> &=\mathbb{E}[r_{t}+\gamma V^{\pi_{\text{old}}}(s_{t+1})-V^{\pi_{\text{old}}}(s_{t})\mid s_{t},a_{t}]
> \end{align}
> $$
> 注意，在给定状态 $s_{t}$ 和动作 $a_{t}$ 的情况下，即时奖励与下一状态的分布由环境决定，与该动作是由哪个策略选择的无关。因此，我们可以沿着新策略产生的轨迹，对上述优势函数进行折扣累加并取期望。
> $$
> \begin{align}
> &\mathbb{E}_{\tau \sim p_{\theta}}\left[ \sum_{t=0}^{T-1}\gamma^{t}A^{\pi_{\text{old}}}(s_{t},a_{t}) \right]  \\
> =&\mathbb{E}_{\tau \sim p_{\theta}}\left[ \sum_{t=0}^{T-1}\gamma^{t}(r_{t}+\gamma V^{\pi_{\text{old}}}(s_{t+1})-V^{\pi_{\text{old}}}(s_{t})) \right]  \\
> =&\mathbb{E}_{\tau \sim p_{\theta}}\left[ \sum_{t=0}^{T-1}\gamma^{t}r_{t}+\gamma^{T}V^{\pi_{\text{old}}}(s_{T})-V^{\pi_{\text{old}}}(s_{0}) \right]
> \end{align}
> $$
> 这里利用了之前在 [[00_Inbox/强化学习/GAE#多步优势估计|多步优势估计]] 中讨论过的性质，相邻时间步的状态价值项可以相互抵消。
>
> 对于一条完整的轨迹，终止状态的价值 $V^{\pi_{\text{old}}}(s_{T})=0$。此外，由于新旧策略具有相同的初始状态分布，因此
> $$
> \begin{align}
> \mathbb{E}_{\tau \sim p_{\theta}}\left[ \sum_{t=0}^{T-1}\gamma^{t}r_{t} \right] &=J(\theta) \\
> \mathbb{E}_{s_{0}\sim \rho_{0}}[V^{\pi_{\text{old}}}(s_{0})]&=J(\theta_{\text{old}})
> \end{align}
> $$
> 将其代入上式，即可得到式 $\ref{eq:6}$。

> [!note]- 如何利用旧策略的价值网络进行估计？
> 假设我们已经拥有旧策略对应的价值网络 $V_{\omega}(s)\approx V^{\pi_{\text{old}}}(s)$。
>
> 在利用新策略与环境交互得到一次状态转移 $(s_{t},a_{t},r_{t},s_{t+1})$ 之后，我们可以沿用之前 [[00_Inbox/强化学习/Actor-Critic算法|Actor-Critic 算法]] 中的时序差分方法估计旧策略的优势。
> $$
> \hat{A}_{t}=r_{t}+\gamma V_{\omega}(s_{t+1})-V_{\omega}(s_{t})
> $$
> 其中，即时奖励 $r_{t}$ 和状态转移 $s_{t}\to s_{t+1}$ 来自新策略与环境的实际交互，而执行当前动作之后的剩余回报由旧策略的价值网络 $V_{\omega}(\cdot)$ 进行估计。
>
> 由于给定状态和动作之后，环境的奖励和状态转移分布与策略无关，因此当价值网络准确时，仍然有
> $$
> \mathbb{E}[\hat{A}_{t}\mid s_{t},a_{t}]=A^{\pi_{\text{old}}}(s_{t},a_{t})
> $$
> 需要注意的是，如果直接使用新策略后续采样得到的实际回报替代旧策略的价值预测，那么后续决策也将受到新策略的影响，此时估计的含义就发生了变化。

性能差异引理为我们提供了一个非常有价值的结论。**即使我们不知道新策略的价值函数，只要掌握了旧策略的优势函数，就能够通过新策略的决策行为评价策略的改进程度。**

而在之前的 Actor-Critic 算法和 GAE 中，我们已经学习了如何利用旧策略采集的轨迹，估计其中每个状态–动作对所对应的优势。如果能够直接利用这些已有的优势估计，我们就可以在不重新与环境交互的情况下评价策略。

不过，观察式 $\ref{eq:6}$ 可以发现，我们仍然面临一个问题：
- **优势函数** $A^{\pi_{\theta_{\text{old}}}}(s_{t},a_{t})$ 由旧策略决定。
- **轨迹分布** $p_{\theta}(\tau)$ 却由新策略决定。

如果直接利用重要性采样修正整个轨迹分布，我们又回到了上一节讨论的高方差问题上。那么，能否进一步将新策略对状态访问分布和动作选择分布的影响分开考虑？

### 代理目标的构造

观察式 $\ref{eq:6}$ 可以发现，虽然我们需要对整条轨迹求期望，但是对于其中的每一个时间步，优势函数 $A^{\pi_{\text{old}}}(s_{t},a_{t})$ 的取值仅由当前的状态和动作决定。

因此，我们可以将问题进一步简化，分别考虑每个时间步上 $(s_{t},a_{t})$ 的联合概率分布。根据条件概率的定义，有
$$
P_{t}^{\pi}(s_{t},a_{t})=P_{t}^{\pi}(s_{t})\pi(a_{t}\mid s_{t})
$$
这样做的好处在于，我们可以将新策略对采样分布的影响分为两个部分，并分别进行处理：
- 动作选择分布。给定状态 $s_{t}$ 后，将其输入策略网络，就可以直接得到智能体选择各个动作的概率。
- 状态访问分布。智能体在第 $t$ 个时间步到达状态 $s_{t}$ 的概率，取决于此前的动作选择以及环境的状态转移，通常无法通过策略网络直接获得。

为了简化符号，记 $\pi_{\text{old}}=\pi_{\theta_{\text{old}}},\pi=\pi_{\theta}$。将性能差异引理中的期望按照上述两个分布展开，可以得到
$$
\begin{align}
J(\theta)-J(\theta_{\text{old}})&=\mathbb{E}_{\tau \sim p_{\theta}}\left[ \sum_{t=0}^{T-1}\gamma^{t}A^{\pi_{\text{old}}}(s_{t},a_{t}) \right]  \\
&=\sum_{t=0}^{T-1}\gamma^{t}\mathbb{E}_{s_{t}\sim P_{t}^{\pi}}\left[ \mathbb{E}_{a_{t}\sim \pi(\cdot\mid s_{t})}\left[ A^{\pi_{\text{old}}} (s_{t},a_{t})\right]  \right]
\end{align}\tag{7}
$$

> [!tip] 策略网络能够告诉我们什么？
> 给定一个状态 $s_{t}$，策略网络能够告诉我们**到达这个状态之后，智能体有多大的概率选择某个动作。**
>
> 然而，它无法直接告诉我们**智能体有多大的概率能够到达这个状态**。

#### 修正动作选择分布

我们首先考虑比较容易处理的动作选择分布。

由于给定状态 $s_{t}$ 后，新旧策略选择动作 $a_{t}$ 的概率都可以直接计算，因此，我们可以利用之前的 [[#重要性采样]]，将新策略下的动作期望转化为旧策略下的动作期望。
$$
\begin{align}
&\mathbb{E}_{a_{t}\sim \pi(\cdot\mid s_{t})}[A^{\pi_{\text{old}}}(s_{t},a_{t})] \\
=&\mathbb{E}_{a_{t}\sim \pi_{\text{old}}(\cdot\mid s_{t})}\left[ \dfrac{\pi_{\theta}(a_{t}\mid s_{t})}{\pi_{\theta_{\text{old}}}(a_{t}\mid s_{t})}A^{\pi_{\text{old}}}(s_{t},a_{t}) \right]
\end{align}
$$
将其代入式 $\ref{eq:7}$ 得到
$$
\begin{align}
&J(\theta)-J(\theta_{\text{old}}) \\
=&\sum_{t=0}^{T-1}\gamma^{t}\mathbb{E}_{s_{t}\sim P_{t}^{\pi}}\left[ \mathbb{E}_{a_{t}\sim \pi_{\text{old}}(\cdot\mid s_{t})}\left[ w_{t}(\theta)A^{\pi_{\text{old}}}(s_{t},a_{t}) \right]  \right] \tag{8}
\end{align}
$$
此时，我们已经可以直接利用旧策略采样得到的动作进行估计，而且每个时间步只需要计算当前动作对应的重要性权重 $w_{t}(\theta)$。

不过，观察式 $\ref{eq:8}$ 可以发现，外层期望仍然依赖于新策略的状态访问分布 $P^{\pi}_{t}$。

> [!tip] 为什么单步重要性采样只能修正动作选择分布？
> 假设我们已经利用旧策略采集了一批轨迹。对于其中的每一个状态，我们都可以根据新旧策略的动作概率比值，调整不同动作在期望估计中的权重。
>
> 然而，即使我们能够准确地计算出新策略在每个状态下会如何选择动作，仍然不知道**如果真正执行新策略，这些状态分别会以多大的概率被访问**。
>
> 因此，单步重要性采样能够修正给定状态下各个动作的相对权重，却没有修正不同状态在期望中的相对权重。

#### 近似状态访问分布

对于状态访问分布，如果我们希望准确地知道新策略访问各个状态的概率，就需要考虑此前所有的动作选择以及环境的状态转移。在环境模型未知的情况下，通常需要重新利用新策略与环境交互。

这又回到了我们最开始希望解决的采样效率问题。

不过，考虑一次幅度较小的策略更新。如果新旧策略在各个状态下选择动作的概率都十分接近，那么在有限的交互步数内，它们所产生的状态访问分布通常也比较接近。因此，我们可以做出一个近似，**暂时忽略策略更新对状态访问分布的影响**。
$$
P_{t}^{\pi}(s_{t})\approx P_{t}^{\pi_{\text{old}}}(s_{t})
$$

将这一近似代入式 $\ref{eq:8}$，可以发现，此时状态和动作均由旧策略采样得到。因此，我们可以重新将其写为关于旧策略轨迹分布的期望。
$$
\begin{align}
&J(\theta)-J(\theta_{\text{old}}) \\
\approx& \sum_{t=0}^{T-1}\gamma^{t}\mathbb{E}_{s_{t}\sim P_{t}^{\pi_{\text{old}}}}\left[ \mathbb{E}_{a_{t}\sim \pi_{\text{old}}(\cdot\mid s_{t})}\left[ w_{t}(\theta)A^{\pi_{\text{old}}}(s_{t},a_{t}) \right]  \right]  \\
=&\mathbb{E}_{\tau \sim p_{\theta_{\text{old}}}}\left[ \sum_{t=0}^{T-1}\gamma^{t}w_{t}(\theta)A^{\pi_{\text{old}}}(s_{t},a_{t}) \right]
\end{align}\tag{9}
$$
至此，我们就得到了一个可以完全利用旧策略采样数据进行估计的优化目标。由于这个目标是对原始策略性能差异的近似，因此我们将其称为**代理目标** (Surrogate Objective)。

> [!definition|Definition] 代理目标
> $$
> L^{\text{CPI}}(\theta)=\mathbb{E}_{\tau \sim p_{\theta_{\text{old}}}}\left[ \sum_{t=0}^{T-1}\gamma^{t}w_{t}(\theta)A^{\pi_{\text{old}}}(s_{t},a_{t}) \right]
> $$
> 其中 $w_{t}(\theta)=\dfrac{\pi_{\theta}(a_{t}\mid s_{t})}{\pi_{\theta_{\text{old}}}(a_{t}\mid s_{t})}$。

^e612d5

> [!note]- 为什么代理目标在旧策略参数附近是合理的近似？
> 在构造代理目标的过程中，我们忽略了策略更新对状态访问分布的影响。那么，这一近似是否会改变最初的策略更新方向？
>
> 首先，当 $\theta=\theta_{\text{old}}$ 时，新旧策略完全相同，因此所有时间步的重要性权重 $w_{t}(\theta_{\text{old}})=1$。根据之前 [[00_Inbox/强化学习/REINFORCE算法#^bd9441|优势函数的性质]]，在给定状态下，按照当前策略选择动作所获得的期望优势为 $0$。因此
> $$
> L^{\text{CPI}}(\theta_{\text{old}})=0=J(\theta_{\text{old}})-J(\theta_{\text{old}})
> $$
> 这意味着，在旧策略参数处，代理目标与真实的策略性能差异具有相同的函数值。
>
> 接下来，我们进一步考察代理目标的梯度。由于采样轨迹和优势函数均由旧策略决定，整个代理目标中只有重要性权重 $w_{t}(\theta)$ 与待优化的参数 $\theta$ 有关。
>
> 利用之前学习过的 [[00_Inbox/强化学习/REINFORCE算法#利用 Log-derivative Trick 改写梯度|Log-derivative Trick]]，可以得到
> $$
> \begin{align}
> \nabla_{\theta}w_{t}(\theta)&=\dfrac{\nabla_{\theta}\pi_{\theta}(a_{t}\mid s_{t})}{\pi_{\theta_{\text{old}}}(a_{t}\mid s_{t})} \\
> &=w_{t}(\theta)\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t})
> \end{align}
> $$
> 将其代入代理目标的梯度，并令 $\theta=\theta_{\text{old}}$，此时 $w_{t}(\theta)=1$，于是有
> $$
> \begin{align}
> &\nabla_{\theta}L^{\text{CPI}}(\theta)\big|_{\theta=\theta_{\text{old}}} \\
> =&\mathbb{E}_{\tau \sim p_{\theta_{\text{old}}}}\left[ \sum_{t=0}^{T-1}\gamma^{t}A^{\pi_{\text{old}}}(s_{t},a_{t})\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t})\big|_{\theta=\theta_{\text{old}}} \right]  \\
> =&\nabla_{\theta}J(\theta)\big|_{\theta=\theta_{\text{old}}}
> \end{align}
> $$
> 可以发现，我们恰好重新得到了之前学习过的策略梯度公式。
>
> 因此，在旧策略参数处，代理目标与真实的策略性能差异具有相同的函数值和一阶导数，即二者在该点**一阶等价**。
>
> 直观地理解，如果我们从旧策略出发进行一次梯度更新，那么优化代理目标与直接优化原始目标所得到的梯度完全相同。随着策略参数逐渐偏离旧策略参数，这种一致性便不再得到保证。

^b3f466

现在，让我们重新观察这个代理目标。在利用旧策略完成一次采样之后，我们已经拥有了以下信息。
- 采样得到的状态与动作 $(s_{t},a_{t})$。
- 旧策略选择对应动作的概率 $\pi_{\theta_{\text{old}}}(a_{t}\mid s_{t})$。
- 利用 GAE 等方法计算得到的优势估计 $\hat{A}_{t}$。

在整个优化过程中，这些量都可以保持不变。每次更新策略参数之后，我们只需要重新计算新策略选择相应动作的概率 $\pi_{\theta}(a_{t}\mid s_{t})$，就能够得到更新后的代理目标及其梯度。

这使得我们可以在不重新与环境交互的情况下，利用同一批采样数据进行多次策略更新。

> [!summary] 代理目标的构造
> 在整个推导过程中，我们对新旧策略之间的两种分布差异进行了不同的处理。
> - **动作选择分布**：利用单步重要性权重 $w_{t}(\theta)$ 对动作选择分布进行修正。
> - **状态访问分布**：假设新旧策略足够接近，直接利用旧策略的状态访问分布进行近似。
>
> 其中，只有第二步引入了分布近似，第一步在满足重要性采样条件时是严格成立的数学变换。

现在，我们终于可以回答上一节提出的问题。通过引入代理目标，我们只需要计算单个时间步的动作概率比值，就能利用已有的采样数据改进策略，避免了整条轨迹的重要性权重连乘所带来的高方差问题。

不过，随着我们反复利用同一批数据优化代理目标，新策略可能逐渐偏离采样时的旧策略，两者之间的状态访问分布也可能产生越来越大的差异。

那么，我们应该如何控制策略更新的幅度，使得代理目标仍然能够可靠地反映策略性能的变化？

### 策略更新的幅度

回顾代理目标的构造过程，我们通过忽略策略更新对状态访问分布的影响，得以利用旧策略采集的数据对新策略进行评价。

然而，随着策略的不断更新，智能体选择动作的概率也在不断变化，而这些变化又会进一步影响智能体后续访问的状态。此时，代理目标仍然按照旧策略访问各个状态的频率评价新策略，就可能高估或低估某些状态下的决策对整体性能的影响。

因此，当新旧策略之间的差异过大时，即使代理目标得到了提高，真实的期望回报也可能下降。

为了使代理目标能够可靠地反映策略性能的变化，我们需要在优化代理目标的同时，限制新策略与旧策略之间的差异。

#### 如何衡量策略之间的差异

一个自然的想法是直接限制网络参数的变化。例如，限制新旧策略参数之间的欧氏距离
$$
\lVert \theta-\theta_{\text{old}} \rVert _{2}\leqslant \epsilon
$$
然而，对于由神经网络表示的策略，参数与输出的动作概率之间存在复杂的非线性关系。相同幅度的参数更新，在某些状态下几乎不会改变智能体的行为，在另一些状态下却可能使其选择动作的概率发生显著变化。

而回顾之前对状态访问分布所做的近似，其成立的依据恰恰是新旧策略在各个状态下选择动作的概率足够接近。

因此，我们可以**直接衡量新旧策略在相同状态下产生的动作概率分布之间的差异。**

对于两个概率分布，常用的一种衡量方式是 **KL 散度** (Kullback-Leibler Divergence)。给定状态 $s_{t}$，新旧策略之间的 KL 散度为
$$
D_{\text{KL}}(\pi_{\text{old}}(\cdot\mid s_{t})\Vert\pi_{\theta}(\cdot\mid s_{t}))=\mathbb{E}_{a\sim \pi_{\text{old}}(\cdot\mid s_{t})}\left[ \log\dfrac{\pi_{\text{old}}(a\mid s_{t})}{\pi_{\theta}(a\mid s_{t})} \right] \tag{10}
$$
当两个策略在状态 $s_{t}$ 下的动作概率分布完全相同时，KL 散度为 $0$。随着两个分布之间的差异增大，KL 散度也可以反映这种偏离程度。

> [!tip] KL 散度与重要性权重的关系
> 回顾之前定义的单步重要性权重
> $$
> w_{t}(\theta)=\dfrac{\pi_{\theta}(a_{t}\mid s_{t})}{\pi_{\text{old}}(a_{t}\mid s_{t})}
> $$
> 将其代入 KL 散度的定义，可以得到
> $$
> D_{\text{KL}}(\pi_{\text{old}}(\cdot\mid s_{t})\Vert \pi_{\theta}(\cdot\mid s_{t}))=-\mathbb{E}_{a_{t}\sim \pi_{\text{old}}(\cdot\mid s_{t})}[\log w_{t}(\theta)]
> $$
> 因此，之前的重要性权重与这里的 KL 散度实际上都是建立在新旧策略的动作概率比值之上。前者描述某个具体动作的概率发生了怎样的变化，后者则从整个动作分布的角度衡量策略的变化。

在实际训练过程中，我们通常无法遍历所有可能的状态，因此可以利用旧策略采集到的状态，计算新旧策略之间的平均 KL 散度，从而衡量整体的策略更新幅度。

> [!note] 为什么减小学习率仍然不够？
> 在利用同一批采样数据进行多次更新时，假设策略参数依次发生如下变化：
> $$
> \theta_{\text{old}}\to\theta_{1}\to\theta_{2}\to\cdots\to\theta_{K}
> $$
> 减小学习率可以减小每次参数更新的步长，但即使相邻两次更新之间的变化都很小，经过多次更新之后，最终得到的策略仍然可能与采样时的策略存在较大的差异。
>
> 而在构造代理目标时，我们始终使用的是 $\pi_{\theta_{\text{old}}}$ 的状态访问分布。因此，我们需要关注的是**当前策略与采样时的旧策略之间的差异**，而不仅仅是相邻两次更新之间的差异。

#### 信赖域策略优化

既然我们可以利用 KL 散度衡量新旧策略之间的差异，那么一种直接的做法就是为这个差异设置一个上限，在允许的策略变化范围内，寻找能够使得代理目标最大化的策略。

这就是**信赖域策略优化** (Trust Region Policy Optimization, [TRPO](https://proceedings.mlr.press/v37/schulman15.html)[^2]) 的基本思想。

> [!info]- 信赖域策略优化 (Trust Region Policy Optimization, TRPO)
> TRPO 是 Schulman 等人于 2015 年提出的一种策略优化算法。其核心思想是，将策略的优化范围限制在旧策略附近的一个区域内，使得代理目标能够较好地近似真实的策略性能变化。这个区域称为**信赖域** (Trust Region)。
>
> 在实际算法中，TRPO 采用如下带约束的优化目标
> $$
> \begin{aligned}
> \underset{\theta}{\operatorname{maximize}}\quad
> & \hat{\mathbb{E}}_t\left[w_t(\theta)\hat{A}_t\right] \\
> \text{subject to}\quad
> & \hat{\mathbb{E}}_t\left[
> D_{\mathrm{KL}}\left(
> \pi_{\theta_{\mathrm{old}}}(\cdot\mid s_t)
> \,\Vert\,\pi_\theta(\cdot\mid s_t)
> \right)\right]\leq\delta
> \end{aligned}
> $$
> 其中，$\delta$ 是控制信赖域大小的超参数，$\hat{\mathbb{E}}_{t}$ 表示对旧策略采样得到的时间步取经验平均。这里沿用 PPO 原论文的经验目标写法，对各时间步等权平均，不额外乘以式 $\ref{eq:9}$ 中的 $\gamma^t$。
>
> 这一优化问题同时考虑了两个目标。
> - **提高策略性能**。通过最大化代理目标，寻找能够获得更高期望回报的策略。
> - **限制策略变化**。通过约束新旧策略之间的平均 KL 散度，避免新策略过于偏离旧策略。
>
> 为了近似求解这个带约束的优化问题，TRPO 在旧策略参数处对代理目标进行一阶泰勒展开，对 KL 散度进行二阶泰勒展开，随后利用共轭梯度法求解更新方向，并通过线搜索确定满足约束且能够提高代理目标的更新步长。

> [!info]- 关于 TRPO 的进一步学习
> TRPO 还涉及两个值得进一步讨论的问题。
> - 如何从理论上建立代理目标、策略之间的差异与真实策略性能之间的联系？
> - 如何利用自然策略梯度、Fisher 信息矩阵与共轭梯度法，高效求解带约束的策略优化问题？
>
> 这两个问题涉及 TRPO 的理论依据与求解方法，这里不再展开。相关内容可以进一步参考原论文 [Trust Region Policy Optimization](https://arxiv.org/abs/1502.05477)。

TRPO 为我们提供了一种非常自然的策略优化思路，但是显式引入 KL 散度约束也增加了优化问题的求解难度。相比于之前可以直接利用梯度下降和自动微分机制实现的策略梯度算法，TRPO 需要额外处理二阶导数相关的计算以及带约束优化问题。

那么，我们能否通过修改代理目标本身，抑制过大的策略更新，同时仍然使用普通的一阶优化算法完成训练？这就引出了**近端策略优化** (Proximal Policy Optimization, PPO)。

## 近端策略优化

回顾 TRPO 的优化目标，我们希望在最大化代理目标 $L^{\text{CPI}}(\theta)$ 的同时，限制新旧策略之间的 KL 散度。然而，显式引入这一约束使得我们难以直接利用常规的一阶优化算法求解。

一个自然的想法是，能否将限制策略变化的要求直接体现在目标函数中？

在 PPO 的原论文中，作者提出了两种解决思路。
- PPO-Penalty。将新旧策略之间的 KL 散度作为惩罚项加入代理目标，使得过大的策略变化会带来额外的惩罚。
- PPO-Clip。直接修改代理目标的形式，使得策略在发生一定程度的变化之后，继续沿相同方向更新所能得到的收益受到限制。

通过这两种方式，我们都可以将原本带有显式约束的优化问题转化为无约束优化问题，从而直接利用梯度下降与自动微分机制完成训练。

> [!note] PPO-Penalty
> 回顾 [[00_Inbox/机器学习/机器学习概述#经验风险最小化与结构风险最小化|结构风险最小化]]、[[00_Inbox/深度学习/多层感知机#权重衰减|正则化方法]]，当我们希望限制模型参数的大小时，可以将参数的范数也作为惩罚项加入损失函数。
>
> 类似地，我们也可以将新旧策略之间的平均 KL 散度作为惩罚项，得到
> $$
> L^{\text{KL-penalty}}(\theta)=\hat{\mathbb{E}}_{t}\left[w_t(\theta)\hat A_t-\beta D_{\text{KL}}(\pi_{\text{old}}(\cdot\mid s_{t})\Vert \pi_{\theta}(\cdot\mid s_{t}))\right]
> $$
> 其中，$\beta$ 用于控制 KL 散度的惩罚强度。随着新策略逐渐偏离旧策略，KL 散度所带来的惩罚也会相应增大，从而抑制过大的策略更新。

在这两种方法中，PPO-Clip 具有更加简单的实现方式，并且在原论文的实验中取得了更好的表现。因此，接下来我们重点讨论 PPO-Clip 的设计与实现。

### 裁剪代理目标

回顾之前构造的代理目标，暂时忽略轨迹求和、折扣因子与样本平均，只考虑单个时间步对代理目标的贡献。
$$
L_{t}^{\text{CPI}}(\theta)=w_{t}(\theta)\hat{A}_{t}=\dfrac{\pi_{\theta}(a_{t}\mid s_{t})}{\pi_{\text{old}}(a_{t}\mid s_{t})}\hat{A}_{t}\tag{11}
$$
在利用同一批采样数据进行多次策略更新时，旧策略选择动作的概率 $\pi_{\text{old}}(a_{t}\mid s_{t})$ 与优势估计 $\hat{A}_{t}$ 都保持不变。因此，最大化上述目标对策略产生的影响取决于优势估计的符号。
- 当 $\hat{A}_{t}>0$ 时，增大 $w_{t}(\theta)$ 可以提高代理目标，因此我们倾向于增大动作 $a_{t}$ 的选择概率。
- 当 $\hat{A}_{t}<0$ 时，减小 $w_{t}(\theta)$ 可以提高代理目标，因此我们倾向于减小动作 $a_{t}$ 的选择概率。

> [!tip] 可以看看 [[00_Inbox/强化学习/REINFORCE算法#策略梯度的直观理解|策略梯度的直观理解]]，和这里的结论是一致的。

然而，观察式 $\ref{eq:11}$，无论当前动作选择的概率相对于旧策略发生了多大的变化，只要继续沿着上述方向调整，代理目标就仍然能够得到提高。

因此，在反复利用同一批数据进行优化时，代理目标本身会持续鼓励策略朝着提高已有样本目标值的方向更新，即使此时新旧策略之间已经存在较大的差异。

#### 对重要性权重进行裁剪

回顾式 $\ref{eq:4}$ 中重要性权重 $w_{t}(\theta)$ 的定义，当新旧策略完全相同时，有 $w_{t}(\theta)=1$。随着动作选择概率的变化，$w_{t}(\theta)$ 也会逐渐偏离 $1$。既然我们希望限制新旧策略之间的变化，那么一个直接的想法就是，**当动作选择概率的变化已经达到一定程度时，不再通过继续改变该动作的概率来提高代理目标**。

为此，我们引入一个超参数 $\epsilon$，对重要性权重进行**裁剪** (Clipping)，将其限制在 $[1-\epsilon,1+\epsilon]$ 的范围内。
$$
\operatorname{clip}(w_{t}(\theta),1-\epsilon,1+\epsilon)=\begin{cases}
1-\epsilon, & w_{t}(\theta)<1-\epsilon \\
w_{t}(\theta), & 1-\epsilon \leqslant w_{t}(\theta) \leqslant 1+\epsilon \\
1+\epsilon, & w_{t}(\theta)>1+\epsilon
\end{cases}
$$
将裁剪后的重要性权重代入原来的代理目标，可以得到
$$
L_{t}^{\text{double}}(\theta)=\operatorname{clip}(w_{t}(\theta),1-\epsilon,1+\epsilon)\hat{A}_{t}\tag{12}
$$
此时，一旦重要性权重超出了裁剪区间，裁剪后的权重就会保持不变，继续沿着相同方向调整动作概率也无法进一步提高这一项的目标值。

> [!tip] 裁剪的是相对变化幅度
> 由于重要性权重描述的是新旧策略选择同一动作的概率比值，因此裁剪区间 $[1-\epsilon,1+\epsilon]$ 对应的是动作概率相对于旧策略的变化幅度。
>
> 例如，当 $\epsilon=0.2$ 时，裁剪区间对应于旧策略动作概率的 80% 到 120%。这里限制的是目标函数中使用的概率比值，并没有直接限制策略网络输出的动作概率。

#### 为什么仅仅进行裁剪还不够？

上述方法看起来已经实现了我们的目标。回顾我们引入裁剪的目标，当一个动作的选择概率已经按照优势函数所指示的方向发生了足够大的变化时，我们希望停止鼓励这一变化。

现在，假设某个动作的优势估计 $\hat{A}_{t}>0$，这意味着我们希望提高该动作的选择概率。让我们分别考察裁剪区间 $[1-\epsilon,1+\epsilon]$ 的两个边界。
- **上界裁剪**。当 $w_{t}(\theta)>1+\epsilon$ 时，该动作的选择概率已经提高了足够多。此时，停止鼓励它继续增大，符合我们引入裁剪操作的目的。
- **下界裁剪**。当 $w_{t}(\theta)<1-\epsilon$ 时，该动作的选择概率已经低于原来的水平。此时，我们仍然希望提高它的选择概率，然而，由于裁剪后的目标函数已经变为常量，该样本所提供的梯度也变为了 $0$。

这意味着，对于一个本应该提高选择概率的动作，当其选择概率反而大幅下降时，我们却失去了纠正这一变化的梯度。

> [!note] 为什么动作概率的变化方向可能与优势所指示的方向相反？
> 在实际训练中，不同状态的动作概率通常由同一个策略网络计算，而每次参数更新使用的是一批样本共同计算得到的梯度。
>
> 因此，虽然某个样本提供的梯度倾向于提高对应动作的选择概率，但其他样本提供的梯度仍然可能使该动作的选择概率下降。我们无法保证每次参数更新都能够同时提高所有样本的目标值。

因此，对于优势为正的动作，我们实际上只需要保留上界裁剪。同理，对于优势为负的动作，我们只需要保留下界裁剪。

> [!summary] 单侧裁剪
> - 当 $\hat{A}_{t}>0$ 时，我们希望提高动作的选择概率，因此只需要限制概率的过度增大。
> - 当 $\hat{A}_{t}<0$ 时，我们希望降低动作的选择概率，因此只需要限制概率的过度减小。
>
> 当动作概率朝着与优势所指示方向的相反方向变化时，应当保留原有的梯度。

#### PPO-Clip 的优化目标

根据上述分析，我们可以直接写出期望得到的裁剪代理目标。
$$
L_{t}^{\text{Clip}}(\theta)=\begin{cases}
\min(w_{t}(\theta),1+\epsilon)\hat{A}_{t}, & \hat{A}_{t}\geqslant 0 \\
\max(w_{t}(\theta),1-\epsilon)\hat{A}_{t}, & \hat{A}_{t}< 0
\end{cases}\tag{13}
$$
观察式 $\ref{eq:13}$ 可以发现，虽然我们根据优势的正负分别采用了 $\min$ 和 $\max$ 操作，但是由于不等式两边同乘一个负数会改变不等号的方向，当我们将 $\hat{A}_{t}$ 移入两个函数的内部时，就可以统一使用 $\min$ 操作。
$$
L_{t}^{\text{Clip}}(\theta)=\begin{cases}
\min\left( w_{t}(\theta)\hat{A}_{t},(1+\epsilon)\hat{A}_{t} \right) , & \hat{A}_{t}\geqslant 0 \\
\min\left( w_{t}(\theta)\hat{A}_{t},(1-\epsilon)\hat{A}_{t} \right) , & \hat{A}_{t}< 0
\end{cases}
$$
这也使得我们可以从另一个角度理解裁剪操作。无论优势估计的符号如何，我们实际上都在为单个样本能够贡献的代理目标值设置一个上限。

回顾式 $\ref{eq:11}$ 和式 $\ref{eq:12}$ 中裁剪前后的两个代理目标，恰好可以通过取二者的较小值来实现这一操作。
$$
L_{t}^{\text{Clip}}(\theta)=\min\left( L_{t}^{\text{CPI}}(\theta),L_{t}^{\text{double}}(\theta) \right)
$$

> [!note]- 为什么取较小值就能够实现单侧裁剪？
> 当 $\hat{A}_{t}\geqslant 0$ 时，有
> $$
> \begin{align}
> &\min\left( w_{t}(\theta)\hat{A}_{t},\operatorname{clip}(w_{t}(\theta),1-\epsilon,1+\epsilon)\hat{A}_{t} \right)  \\
> =&\min\left( w_{t}(\theta),\operatorname{clip}(w_{t}(\theta),1-\epsilon,1+\epsilon) \right)\hat{A}_{t}  \\
> =&\min(w_{t}(\theta),1+\epsilon) \hat{A}_{t}
> \end{align}
> $$
> 当 $\hat{A}_{t}<0$ 时，由于提取负数需要改变大小关系，因此有
> $$
> \begin{align}
> &\min\left( w_{t}(\theta)\hat{A}_{t},\operatorname{clip}(w_{t}(\theta),1-\epsilon,1+\epsilon)\hat{A}_{t} \right)  \\
> =&\max(w_{t}(\theta),\operatorname{clip}(w_{t}(\theta),1-\epsilon,1+\epsilon))\hat{A}_{t} \\
> =&\max(w_{t}(\theta),1-\epsilon)\hat{A}_{t}
> \end{align}
> $$
> 两种情况均与式 $\ref{eq:13}$ 一致。

至此，我们就得到了 PPO 原论文中提出的**裁剪代理目标** (Clipped Surrogate Objective)。

> [!definition|Definition] 裁剪代理目标
> $$
> L^{\text{Clip}}(\theta)=\hat{\mathbb{E}}_{t}\left[ \min\left( w_{t}(\theta)\hat{A}_{t},\operatorname{clip}(w_{t}(\theta),1-\epsilon,1+\epsilon)\hat{A}_{t} \right)  \right] \tag{14}
> $$
> 其中，$\epsilon$ 是控制裁剪范围的超参数，$\hat{\mathbb{E}}_{t}$ 表示对采样得到的时间步取经验平均。

> [!note] 裁剪后的代理目标
> 在之前的推导中，我们从期望折扣累积回报出发，因此不同时间步对代理目标的贡献还需要乘以对应的折扣权重 $\gamma^{t}$。裁剪后的 [[#^e612d5|代理目标]] 可以写为
> $$
> \mathbb{E}_{\tau \sim p_{\theta_{\text{old}}}}\left[ \sum_{t=0}^{T-1}\gamma^{t}L_{t}^{\text{Clip}}(\theta) \right]
> $$
> 在 PPO 的常见实现中，我们通常直接对采样得到的时间步取经验平均，不再额外使用 $\gamma^{t}$ 对各个时间步进行加权。后续的算法实现也将沿用这一方式。
>
> 需要注意的是，这一处理改变了不同时间步在优化目标中的相对权重。与此同时，我们仍然会在计算回报与优势估计时使用折扣因子 $\gamma$。

现在，让我们从策略梯度的角度，重新观察裁剪代理目标。

回顾之前在推导 [[#^b3f466|代理目标与原始目标的一阶等价性]] 时得到的结论，单步重要性权重的梯度为
$$
\nabla_{\theta}w_{t}(\theta)=w_{t}(\theta)\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t})
$$
因此，对于未经裁剪的代理目标，单个时间步所提供的策略梯度为
$$
\nabla_{\theta}L_{t}^{\text{CPI}}(\theta)=w_{t}(\theta)\hat{A}_{t}\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t})
$$
而根据式 $\ref{eq:13}$，当动作的选择概率已经沿着优势估计所指示的方向发生了足够大的变化时，裁剪代理目标就会变为常量。因此，忽略分段函数边界处不可导的情况，有
$$
\nabla_{\theta}L_{t}^{\text{Clip}}(\theta)=\begin{cases}
0, & \hat{A}_{t}>0,w_{t}(\theta)>1+\epsilon \\
0, & \hat{A}_{t}<0,w_{t}(\theta)<1-\epsilon \\
\nabla_{\theta}L_{t}^{\text{CPI}}(\theta), & \text{其他情况}
\end{cases}\tag{15}
$$
与之前学习过的策略梯度算法相比，PPO 对每个样本所提供的策略梯度进行了两项调整：
- **重要性加权**：利用新旧策略之间的动作概率比值，修正动作选择分布的变化。
- **裁剪**：当某个动作的选择概率已经沿着优势估计所指示的方向发生了足够大的变化时，停止利用该样本进一步推动策略更新。

> [!note] 裁剪能否严格限制策略的变化？
> 观察式 $\ref{eq:15}$ 可以发现，当某个样本触发裁剪时，其所提供的策略梯度变为了 $0$。那么，这是否意味着该动作的选择概率不会再发生变化？
>
> 回顾式 $\ref{eq:14}$，在实际训练过程中，我们优化的是一批样本对应的裁剪代理目标。对于包含 $N$ 个样本的 Batch，有
> $$
> \nabla_{\theta}L^{\text{Clip}}(\theta)=\dfrac{1}{N}\sum_{i=1}^{N}\nabla_{\theta}L_{i}^{\text{Clip}}(\theta)
> $$
> 由于不同样本共享同一个策略网络的参数，即使某个样本已经停止提供梯度，其他样本引起的参数更新仍然可能改变该动作的选择概率。
>
> 此外，当某个样本触发裁剪后，继续沿着原来的方向改变动作概率，既不会提高该样本的目标值，也不会降低其目标值。因此，该样本同样不会提供将概率比值拉回裁剪区间的梯度。
>
> **PPO 限制了进一步改变动作概率所能获得的优化收益，但无法保证动作概率比值始终处于裁剪区间内。**

至此，我们已经完成了 PPO 策略优化目标的构造。接下来，我们将结合之前学习过的 [[00_Inbox/强化学习/Actor-Critic算法|Actor-Critic 算法]] 与 [[00_Inbox/强化学习/GAE|广义优势估计]]，进一步讨论 PPO 的完整算法流程。

## PPO 的算法实现

回顾之前的 [[00_Inbox/强化学习/GAE#Actor-Critic with GAE 算法流程|Actor-Critic with GAE 算法]]，我们首先利用当前策略与环境交互，采集一段轨迹，随后利用采样得到的数据计算梯度，完成一次网络参数的更新。

而在引入裁剪代理目标之后，我们已经可以利用同一批采样数据进行多次策略更新。这使得我们能够采用与监督学习类似的训练方式。

具体而言，在每次完成采样之后，我们可以将采集到的交互数据组织为一个训练数据集 $\mathcal{D}$，随后进行多轮训练。
- **Mini-batch**：随机打乱训练数据集，将其划分为若干个小批次，每次利用其中一个小批次的数据计算损失函数并更新网络参数。
- **Epoch**：完整遍历一次训练数据集称为一轮训练。在一轮训练结束之后，我们可以重新打乱数据集，进行下一轮训练。

直到完成预设的训练轮数之后，我们才会丢弃当前的数据集，重新利用更新后的策略与环境交互，采集新一批数据。

> [!tip] 从什么时候开始，我们使用的是旧策略的数据？
> 假设我们利用策略 $\pi_{\theta_{\text{old}}}$ 采集了一批数据，并将其划分为若干个 Mini-batch。在处理第一个 Mini-batch 时，当前策略与采样策略完全相同，因此所有样本的重要性权重为 $1$，裁剪操作也不会发挥作用。
>
> 然而，在完成第一次参数更新之后，当前策略已经发生了变化。此时，即使我们尚未完成第一个 Epoch，剩余 Mini-batch 中的样本也已经来自旧策略。
>
> 因此，在之后的每一次参数更新中，我们都需要计算当前策略相对于**采样时的旧策略**的重要性权重。

现在，我们已经了解了 PPO 的基本训练方式。那么，面对与环境交互得到的轨迹，我们应该如何构造一个能够用于上述训练过程的数据集？

### 训练数据集的构造

在监督学习中，一个训练样本通常由输入数据和对应的监督信号组成。给定一个训练样本，我们就能够通过当前网络的预测结果与监督信号计算损失函数。

类似地，在 PPO 中，我们也希望将每个时间步的交互数据组织为一个训练样本，使得我们可以从数据集中随机抽取若干个样本，直接用于策略网络与价值网络的训练。

为此，我们可以分别考察两个网络在训练时需要哪些信息。

#### 策略网络

回顾式 $\ref{eq:14}$ 中的裁剪代理目标，对于单个时间步，有
$$
L_{t}^{\text{Clip}}(\theta)=\min\left( w_{t}(\theta)\hat{A}_{t},\operatorname{clip}(w_{t}(\theta),1-\epsilon,1+\epsilon)\hat{A}_{t} \right)
$$
其中 $w_{t}(\theta)=\pi_{\theta}(a_{t}\mid s_{t}) / \pi_{\text{old}}(a_{t}\mid s_{t})$。

观察上述表达式，在给定状态 $s_{t}$ 和动作 $a_{t}$ 的情况下，我们可以直接利用当前策略网络计算 $\pi_{\theta}(a_{t}\mid s_{t})$。而另外两个量都与采样时的旧策略有关。
- **旧策略的动作概率** $\pi_{\text{old}}(a_{t}\mid s_{t})$ 可以在采样动作时直接记录。
- **旧策略的优势估计** $\hat{A}_{t}$ 可以在完成轨迹采样之后，利用 [[00_Inbox/强化学习/GAE#广义优势估计的递推计算|GAE 的递推计算]] 统一计算。

由于在同一批数据的训练过程中，作为比较基准的旧策略始终保持不变，因此这两个量只需要计算一次。

> [!note] 为什么在实际实现中通常保存动作的对数概率？
> 在实际实现中，我们通常保存旧策略选择动作的对数概率
> $$
> \mathscr{l}_{t}^{\text{old}}=\log \pi_{\text{old}}(a_{t}\mid s_{t})
> $$
> 利用对数的运算性质，可以将重要性权重的计算改写为
> $$
> w_{t}(\theta)=\exp \left( \log \pi_{\theta}(a_{t}\mid s_{t})-\mathscr{l}_{t}^{\text{old}} \right)
> $$
> 这样可以避免直接计算两个极小概率的比值，提高数值计算的稳定性。
>
> 此外，由于计算重要性权重只需要知道旧策略选择已采样动作的概率，因此，对于 PPO-Clip 的基本实现，我们甚至不需要额外保存一份完整的旧策略网络。

#### 价值网络

价值网络的训练方式与之前的 [[00_Inbox/强化学习/GAE#价值网络的学习目标|Actor-Critic with GAE 算法]] 一致。给定状态 $s_{t}$，我们希望利用当前价值网络的预测结果 $V_{\omega}(s_{t})$ 拟合对应的 λ-return。

因此，我们只需要在计算优势估计的同时，额外保存每个时间步对应的价值目标 $\hat{G}_{t}^{\lambda}$。这样，我们就同时得到了策略网络训练所需要的优势估计与价值网络训练所需要的学习目标。

> [!tip] 为了防止你记不得递推公式了，这里直接给出来
> 记采样时价值网络对状态 $s_{t}$ 的预测结果为 $v_{t}=V_{\omega_{\text{old}}}(s_{t})$。根据之前学习过的 GAE 递推公式，在完成采样之后，按照时间逆序计算
> $$
> \begin{align}
> \delta_{t}&=r_{t}+\gamma v_{t+1}-v_{t} \\
> \hat{A}_{t}&=\delta_{t}+\gamma\lambda \hat{A}_{t+1} \\
> \hat{G}_{t}^{\lambda}&=\hat{A}_{t}+v_{t}
> \end{align}\tag{16}
> $$

#### 构造训练样本

综合上述分析，对于每一个时间步，我们最终需要保存的信息为
$$
\left( s_{t},a_{t},\mathscr{l}_{t}^{\text{old}},\hat{A}_{t},\hat{G}_{t}^{\lambda} \right)
$$
其中
- $(s_{t},a_{t})$ 为状态与动作。
- 旧策略的动作对数概率 $\mathscr{l}_{t}^{\text{old}}$ 与优势估计 $\hat{A}_{t}$ 用于优化策略网络。
- 价值目标 $\hat{G}_{t}^{\lambda}$ 用于优化价值网络。

将所有时间步对应的训练样本收集起来，就得到了本次采样对应的训练数据集。
$$
\mathcal{D}=\left\{ (s_{i},a_{i},\mathscr{l}_{i}^{\text{old}},\hat{A}_{i},\hat{G}_{i}^{\lambda}) \right\} _{i=1}^{N}
$$
在之后的多轮训练过程中，数据集 $\mathcal{D}$ 始终保持不变。每次从中抽取一个 Mini-batch，我们只需要利用当前策略网络和价值网络重新计算动作概率与状态价值预测，就可以完成损失函数的计算。

> [!tip] 为什么可以打乱轨迹中的时间步？
> 在计算 GAE 时，当前时间步的优势估计依赖于后续时间步的 TD 误差，因此必须保留轨迹的时间顺序。
>
> 然而，在完成优势估计与价值目标的计算之后，训练所需要的后续奖励和状态转移信息已经包含在 $\hat{A}_{t}$ 与 $\hat{G}_{t}^{\lambda}$ 中。对于普通的前馈策略网络，此时每个样本都可以独立地计算损失函数。
>
> 因此，我们需要先按照轨迹的时间顺序完成优势估计与价值目标的计算，再打乱数据集进行 Mini-batch 训练。

### PPO 的完整训练目标

从训练数据集 $\mathcal{D}$ 中随机抽取一个包含 $M$ 个样本的 Mini-batch，记为 $\mathcal{B}$。现在，我们希望利用这 $M$ 个样本完成一次策略网络与价值网络的参数更新。

#### 策略网络与价值网络的损失函数

回顾之前学习过的 [[00_Inbox/强化学习/GAE#Actor-Critic with GAE 算法流程|Actor-Critic with GAE 算法]]，我们已经分别构造了策略网络与价值网络的损失函数。引入 PPO 之后，价值网络的学习目标并未发生变化，我们只需要将原来的策略优化目标替换为式 $\ref{eq:14}$ 中的裁剪代理目标。由于我们希望最大化裁剪代理目标，因此取其负值作为策略网络的损失函数。
$$
\begin{align}
\mathcal{L}_{\pi}(\theta)&=-\dfrac{1}{M}\sum_{i\in \mathcal{B}}\min\left( w_{i}(\theta)\hat{A}_{i},\operatorname{clip}(w_{i}(\theta),1-\epsilon,1+\epsilon)\hat{A}_{i} \right)  \\
\mathcal{L}_{V}(\omega)&=\dfrac{1}{2M}\sum_{i\in \mathcal{B}}\left( \hat{G}_{i}^{\lambda}-V_{\omega}(s_{i}) \right) ^{2}
\end{align}\tag{17}
$$
其中，重要性权重 $w_{i}(\theta)$ 由当前策略的动作对数概率与采样时保存的动作对数概率计算得到。
$$
w_{i}(\theta)=\exp \left( \log \pi_{\theta}(a_{i}\mid s_{i})-\mathscr{l}_{i}^{\text{old}} \right)
$$

> [!tip] 哪些量需要参与梯度计算？
> 由于 $\mathscr{l}_{i}^{\text{old}}$、$\hat{A}_{i}$ 与 $\hat{G}_{i}^{\lambda}$ 都是预先计算并保存在训练数据集中的常量，因此这里省略了之前使用的梯度阻断符号 $\operatorname{sg}(\cdot)$。
>
> 在上述的两个损失函数中，只有当前网络计算得到的 $\log \pi_{\theta}(a_{i}\mid s_{i})$ 与 $V_{\omega}(s_{i})$ 需要参与梯度计算。

#### 熵正则化

随着策略网络的不断更新，智能体会逐渐倾向于选择那些能够获得较高回报的动作。然而，如果在训练早期，某些动作的选择概率就已经非常接近于 $0$，那么智能体在之后与环境交互的过程中就很难再尝试这些动作，也就很难发现它们可能带来的更高回报。

因此，我们希望在优化策略的同时，**鼓励智能体保留一定的探索能力**。

在信息论中，我们利用熵 (Entropy) 来衡量一个概率分布的不确定性。对于离散动作空间，给定 $s$，策略分布的熵为
$$
\mathcal{H}(\pi_{\theta}(\cdot\mid s))=-\sum_{a\in \mathcal{A}}\pi_{\theta}(a\mid s)\log \pi_{\theta}(a\mid s)\tag{18}
$$
各个动作的选择概率越接近，策略分布的熵越大。当策略选择某个动作的概率趋近于 $1$ 时，策略分布的熵逐渐趋近于 $0$。

因此，我们可以将策略分布的熵作为一个额外的正则项加入优化目标，鼓励策略在训练过程中保持一定的随机性。这种方法称为**熵正则化** (Entropy Regularization)。

> [!tip] 对于一个 Mini-batch，我们计算各个状态对应的策略分布的平均熵 $\mathcal{H}(\theta)$。

#### 完整的损失函数

综合上述三个部分，就得到了 PPO 算法中常用的完整损失函数。
$$
\mathcal{L}^{\text{PPO}}(\theta,\omega)=\mathcal{L}_{\pi}(\theta)+c_{1}\mathcal{L}_{V}(\omega)-c_{2}\mathcal{H}(\theta)\tag{19}
$$
在每次 Mini-batch 训练过程中，我们只需要对上述损失函数进行一次反向传播，即可利用梯度下降算法更新网络参数。

> [!note]- 为什么要将两个网络的损失函数合并？
> 在之前的 Actor-Critic 算法中，我们通常假设策略网络与价值网络具有各自独立的参数，因此可以分别计算损失函数并更新网络参数。
>
> 然而，在实际实现中，两个网络也可以共享一部分用于提取状态特征的网络参数，仅在最后分别使用不同的输出层预测动作分布与状态价值。
>
> 此时，共享参数的更新需要同时考虑策略网络与价值网络提供的梯度。将两个损失函数合并之后，我们就可以利用一次反向传播完成梯度计算，并通过 $c_{1}$ 调整价值损失对共享参数更新的影响。
>
> 如果两个网络完全独立，我们也可以沿用之前的方式，分别使用两个优化器进行参数更新。

### PPO 的算法流程

至此，我们已经得到了 PPO 算法所需要的全部内容。

回顾之前的 [[00_Inbox/强化学习/GAE#Actor-Critic with GAE 算法流程|Actor-Critic with GAE 算法]]，我们在每次采集一段交互数据、完成优势估计之后，就会利用这些数据进行一次参数更新，随后重新与环境交互。

而在 PPO 中，**一次采样可以对应多次参数更新**。因此，我们可以将整个训练流程分为以下三个阶段：
1. **采集交互数据**。保持网络参数不变，利用当前策略与环境交互，采集 $N$ 个时间步的数据，同时记录动作的对数概率与状态价值预测。
2. **构造训练数据集**。按照轨迹的时间逆序计算广义优势估计与 λ-return，将每个时间步的交互数据组织为一个训练样本。
3. **多轮参数更新**。对训练数据进行 $K$ 个 Epoch 的训练，每个 Epoch 开始时重新打乱数据集，并划分为若干个大小为 $M$ 的 Mini-batch，依次计算损失函数并更新网络参数。

完成上述三个阶段之后，丢弃当前数据集，利用更新后的策略重新与环境交互，开始下一轮采样。完整的算法流程如下。

```pseudo
\begin{algorithm}
\caption{Proximal Policy Optimization (PPO-Clip)}
\begin{algorithmic}
\Input 学习率 $\alpha$，折扣因子 $\gamma$，GAE 参数 $\lambda$
\Input 裁剪参数 $\epsilon$，损失权重 $c_1,c_2$
\Input 采样步数 $N$，Mini-batch 大小 $M$，训练轮数 $K$
\Output 策略网络参数 $\theta$，价值网络参数 $\omega$

\State 初始化策略网络参数 $\theta$ 与价值网络参数 $\omega$
\State 初始化环境，获得初始状态 $s$

\While{未满足训练终止条件}

    \State 初始化采样缓冲区 $\mathcal R\leftarrow\emptyset$
    \State 初始化训练数据集 $\mathcal D\leftarrow\emptyset$

    \For{$i=1,2,\ldots,N$}
        \State $a\sim\pi_\theta(\cdot\mid s)$
        \State $\mathscr{l}^{\text{old}}\leftarrow\log\pi_\theta(a\mid s)$
        \State $v\leftarrow V_\omega(s)$
        \State 执行动作 $a$，获得奖励 $r$ 和下一状态 $s'$
        \State 将 $(s,a,r,s',\mathscr{l}^{\text{old}},v)$ 及终止、截断标记存入 $\mathcal R$
        \State $s\leftarrow s'$
        \If{当前回合结束}
            \State 重新初始化环境，获得初始状态 $s$
        \EndIf
    \EndFor

    \For{$\mathcal R$ 中的每段轨迹}
        \State 令 $\hat A_T\leftarrow 0$，自然终止时 $v_T\leftarrow 0$，截断时 $v_T\leftarrow V_\omega(s_T)$
        \State 根据式 $(16)$ 逆序计算 $\hat A_t$ 与 $\hat G_t^\lambda$
        \State 将各时间步的 $(s_t,a_t,\mathscr{l}_t^{\text{old}},\hat A_t,\hat G_t^\lambda)$ 加入 $\mathcal D$
    \EndFor

    \For{$k=1,2,\ldots,K$}
        \State 随机打乱 $\mathcal D$，划分为大小为 $M$ 的 Mini-batch
        \For{每个 Mini-batch $\mathcal B$}
            \State 利用当前策略计算 $\log\pi_\theta(a_i\mid s_i)$ 与策略熵
            \State $w_i(\theta)\leftarrow\exp(\log\pi_\theta(a_i\mid s_i)-\mathscr{l}_i^{\text{old}})$
            \State 利用当前价值网络计算 $V_\omega(s_i)$
            \State 根据式 $(19)$ 计算 $\mathcal L^{\text{PPO}}(\theta,\omega)$
            \State $(\theta,\omega)\leftarrow(\theta,\omega)-\alpha\nabla_{(\theta,\omega)}\mathcal L^{\text{PPO}}$
        \EndFor
    \EndFor

\EndWhile

\Return $\theta,\omega$
\end{algorithmic}
\end{algorithm}
```

> [!tip] 一次采样究竟可以进行多少次参数更新？
> 假设每次采样得到 $N$ 个训练样本，Mini-batch 的大小为 $M$，且 $N$ 能够被 $M$ 整除，那么每个 Epoch 需要进行 $N/M$ 次参数更新。
>
> 因此，在完成 $K$ 个 Epoch 的训练之后，网络参数一共更新了
> $$
> K\times\dfrac{N}{M}
> $$
> 次，而每个训练样本都被使用了 $K$ 次。
>
> 在这整个过程中，当前策略随着每次参数更新而不断变化，但用于计算重要性权重的旧策略始终是最初采集这批数据时的策略。

## 算法总结与局限

回顾之前学习过的策略梯度算法，在每次完成策略更新之后，由于策略本身决定了训练数据的采样分布，我们通常需要重新与环境交互，才能继续估计当前策略的梯度。

为了更加充分地利用已经采集到的数据，我们引入了重要性采样，并借助性能差异引理构造了一个能够利用旧策略采样数据进行优化的代理目标。在此基础上，PPO 进一步通过裁剪操作抑制过大的策略更新，使得我们能够利用同一批采样数据进行多轮 Mini-batch 训练。

> [!summary] 近端策略优化 (PPO-Clip)
> $$
> L^{\text{Clip}}(\theta)=\hat{\mathbb{E}}_{t}\left[ \min\left( w_{t}(\theta)\hat{A}_{t},\operatorname{clip}(w_{t}(\theta),1-\epsilon,1+\epsilon)\hat{A}_{t} \right)  \right]
> $$
> 其中，$w_{t}(\theta)=\dfrac{\pi_{\theta}(a_{t}\mid s_{t})}{\pi_{\theta_{\text{old}}}(a_{t}\mid s_{t})}$。
> - **重要性采样**：利用新旧策略选择同一动作的概率比值，修正动作选择分布的变化。
> - **代理目标**：利用旧策略的状态访问分布近似新策略的状态访问分布，避免计算整条轨迹的重要性权重。
> - **裁剪操作**：当动作概率已经沿着优势估计所指示的方向发生了足够大的变化时，停止鼓励该动作的概率进一步变化。

现在，让我们重新回到最开始提出的问题。PPO 在提高采样效率的同时，利用裁剪机制改善了策略训练的稳定性。然而，这两个问题实际上并没有得到完全独立的解决。

一方面，为了更加充分地利用采样数据，我们希望能够利用同一批数据进行尽可能多次的策略更新。另一方面，随着策略更新次数的增加，当前策略可能逐渐偏离采样时的旧策略，使得我们在构造代理目标时所做的近似越来越不准确。

因此，我们能够在多大程度上复用已有的采样数据，很大程度上取决于我们能否有效地控制策略更新的幅度。

那么，PPO 中的裁剪机制能否很好地完成这一任务？

回顾之前对裁剪代理目标的梯度分析，裁剪操作仅仅消除了部分样本继续推动策略更新的梯度，并不能阻止其他样本引起的参数更新进一步改变这些动作的选择概率。因此，即使引入了裁剪机制，我们仍然需要谨慎地选择学习率、裁剪范围以及训练轮数。

然而，如果为了保证训练的稳定性而选择过小的裁剪范围，即使某些动作具有较大的优势估计，它们也可能在选择概率仅仅发生了微小变化之后就停止提供梯度，从而限制策略的学习效率。

这意味着，在 PPO 中，我们仍然需要在充分利用采样数据、提高策略的学习效率与保证训练稳定性之间进行权衡。

> [!info] PPO 的进一步改进
> 如何更加有效地控制策略更新的幅度，是 PPO 提出之后的一个重要研究方向。
> - [TRGPPO](https://proceedings.neurips.cc/paper/2019/file/a666587afda6e89aec274a3657558a27-Paper.pdf)[^3] 根据旧策略的动作概率与信赖域约束，自适应地调整不同动作的裁剪范围。
> - [Truly PPO](https://proceedings.mlr.press/v115/wang20b/wang20b.pdf)[^4] 引入回退机制，在策略偏离过远时提供纠正这一变化的梯度。
> - [ESPO](https://arxiv.org/abs/2202.00079)[^5] 直接监控策略的变化程度，通过提前停止更新取代裁剪操作。
>
> 此外，[GePPO](https://proceedings.neurips.cc/paper/2021/file/63c4b1baf3b4460fa9936b1a20919bec-Paper.pdf)[^6] 等方法进一步拓展了 PPO 对历史采样数据的利用能力。

---

至此，我们已经完成了从 REINFORCE 到近端策略优化的整个学习过程。从最初利用采样得到的累积回报估计策略梯度，到引入价值网络与广义优势估计，再到利用裁剪代理目标控制策略更新的幅度，我们逐渐建立起了一套较为完整的策略优化方法。

随着大语言模型的发展，PPO 也被广泛应用于语言模型的训练。在以 [InstructGPT](https://proceedings.neurips.cc/paper_files/paper/2022/file/b1efde53be364a73914f58805a001731-Paper-Conference.pdf)[^7] 为代表的 [[00_Inbox/AgenticRL/RLHF|人类反馈强化学习 (RLHF)]] 中，研究人员利用从人类偏好中学习到的奖励函数，通过 PPO 优化语言模型的生成策略。

此外，大语言模型自身的特点也为策略梯度算法的发展提供了新的思路。DeepSeek 在 [DeepSeekMath](https://arxiv.org/abs/2402.03300)[^8] 中提出的 [[00_Inbox/AgenticRL/GRPO|组相对策略优化 (GRPO)]] 便是在保留 PPO 裁剪代理目标的基础上，利用针对同一问题生成的多个回答之间的相对表现估计优势，从而省去了额外训练价值网络的开销。

[^1]: John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov. *Proximal Policy Optimization Algorithms*. arXiv:1707.06347, 2017.

[^2]: John Schulman, Sergey Levine, Pieter Abbeel, Michael Jordan, Philipp Moritz. *Trust Region Policy Optimization*. ICML 2015.

[^3]: Yuhui Wang, Hao He, Xiaoyang Tan, Yaozhong Gan. *Trust Region-Guided Proximal Policy Optimization*. NeurIPS 2019.

[^4]: Yuhui Wang, Hao He, Xiaoyang Tan. *Truly Proximal Policy Optimization*. UAI 2019 (PMLR 115, 2020).

[^5]: Mingfei Sun, Vitaly Kurin, Guoqing Liu, Sam Devlin, Tao Qin, Katja Hofmann, Shimon Whiteson. *You May Not Need Ratio Clipping in PPO*. arXiv:2202.00079, 2022.

[^6]: James Queeney, Ioannis Ch. Paschalidis, Christos G. Cassandras. *Generalized Proximal Policy Optimization with Sample Reuse*. NeurIPS 2021.

[^7]: Long Ouyang, Jeffrey Wu, Xu Jiang, Diogo Almeida, Carroll Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, John Schulman, Jacob Hilton, Fraser Kelton, Luke Miller, Maddie Simens, Amanda Askell, Peter Welinder, Paul F. Christiano, Jan Leike, Ryan Lowe. *Training language models to follow instructions with human feedback*. NeurIPS 2022.

[^8]: Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, Y. K. Li, Y. Wu, Daya Guo. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. arXiv:2402.03300, 2024.
