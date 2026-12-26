---
tags:
  - 强化学习
publish: true
date: 2026-12-23
slug: 59eac157e8399e76
---

# REINFORCE 算法

在强化学习中，[[00_Inbox/强化学习/时序差分算法#Q-learning 算法|Q-learning]]、[[00_Inbox/强化学习/DQN算法|DQN]] 等基于价值 (Value-based) 的方法通过学习状态或状态 - 动作的价值函数，评估不同动作能够带来的预期回报，并根据价值估计指导动作选择。这类方法将策略学习建立在价值函数之上：对于给定状态，智能体可以通过选择具有较高估计价值的动作来改善自身行为。

除了通过价值函数间接确定策略，我们还可以直接对策略进行参数化，学习一个从状态到动作的映射。例如，使用神经网络表示随机策略 $\pi_{\theta}(a\mid s)$，输入当前状态，输出各个动作的概率分布，再根据这个分布采样动作。这种直接学习策略的方法称为**基于策略 (Policy-based)** 的方法。它能够显式表示随机策略，也避免了在选择动作时必须对动作价值进行最大化搜索，对于连续或复杂动作空间具有重要意义。

当策略由参数 $\theta$ 决定时，我们希望通过调整这些参数，使智能体与环境交互后获得更高的期望累积回报。然而，策略的动作来自概率采样，奖励可能在若干步之后才出现，我们通常也没有已知的、可微的环境模型。因此，一个关键的问题是：**如何计算期望回报关于策略参数的梯度，从而直接优化策略？**

**策略梯度 (Policy Gradient)** 方法正是围绕这一问题建立的。它通过对参数化策略的期望回报求梯度，从而改善策略的更新方向。其中，REINFORCE 是最基础的蒙特卡洛策略梯度算法之一：它利用策略生成的轨迹及实际获得的奖励，构造策略梯度的采样估计，从而直接更新策略参数。

> [!note] 基于价值的方法与策略梯度方法
> - **基于价值的方法** (Value-based)：以 Q-learning、DQN 为代表，主要学习状态 - 动作价值函数 $Q(s,a)$，估计在某个状态下采取不同动作能够获得的预期回报。动作通常根据价值估计进行选择，例如使用 $\arg\max_{a}Q(s,a)$，并通过 $\epsilon$-greedy 等机制进行探索。策略的改善主要通过价值函数的更新间接实现。
> - **策略梯度方法** (Policy Gradient)：直接参数化策略 $\pi_{\theta}(a\mid s)$，使用梯度方法优化策略参数 $\theta$，使策略获得更高的期望累积回报。对于随机策略，模型输出动作的概率分布，并根据该分布采样动作，因此能够直接学习随机性的决策行为。

## 策略优化的目标

策略梯度方法直接优化参数化的策略。假设我们使用参数为 $\theta$ 的可微随机策略 $\pi_{\theta}$，其中 $\theta$ 是参数化模型的参数。对于给定状态 $s$，策略 $\pi_{\theta}(a\mid s)$ 描述智能体选择动作 $a$ 的概率。

> [!note]
> 这里最常见的方式是使用神经网络作为参数化策略：
> - 对于离散动作空间，可以利用神经网络输出各个动作的概率分布。对于给定状态 $s$，策略 $\pi_{\theta}(a\mid s)$ 描述智能体选择动作 $a$ 的概率。
> - 对于连续动作空间，可以通过神经网络参数化一个连续概率分布。$\pi_{\theta}(a\mid s)$ 通常表示概率密度，而非某个精确动作值的概率。

我们的目标是找到一组最优参数 $\theta^{*}$，使得策略在环境中能够获得尽可能高的期望累积回报。这里简单回顾累积回报的定义：

> [!definition|Definition] 折扣累积回报 (Discounted Return)
> 考虑智能体从初始状态 $s_{0}$ 开始与环境进行交互。每一步根据当前策略采样动作 $a_{t}$，环境执行动作后返回奖励 $r_{t}$，并转移到下一个状态 $s_{t+1}$。经过 $T$ 个时间步后，我们可以得到一条完整的轨迹 (trajectory)：
> $$
> \tau=(s_{0},a_{0},r_{0},s_{1},a_{1},r_{1},\cdots,s_{T-1},a_{T-1},r_{T-1},s_{T}) 
> $$
> 对于这条轨迹，定义**折扣累积回报 (Discounted Return)** 为
> $$
> R(\tau)=\sum\limits_{t=0}^{T-1}\gamma^{t}r_{t} 
> $$
> 其中 $\gamma \in[0,1]$ 是折扣因子，用于控制未来奖励在当前优化目标中的权重。当 $\gamma=1$ 时，累积回报就是整条轨迹上所有即时奖励之和。

由于策略通过概率分布采样动作，并且环境的状态转移也可能具有随机性，因此即使从相同的初始状态出发，多次执行同一策略也可能产生不同的轨迹和累积回报。为了衡量一个策略的整体表现，我们需要考虑它与环境交互时所有可能产生的轨迹，并计算这些轨迹上的期望累积回报。

> [!definition|Definition] 策略优化的目标
> 假设 $p_{\theta}(\tau)$ 表示策略 $\pi_{\theta}$ 产生轨迹 $\tau$ 的概率分布。由于轨迹中的动作由策略决定，而状态转移由环境决定，因此这一分布同时受到策略和环境动态的影响。我们可以将策略的优化目标定义为：
> $$
> J(\theta)=\mathbb{E}_{\tau \sim p_{\theta}}[R(\tau)] \tag{1}
> $$
> 其中 $\theta$ 是需要优化的策略参数，$p_{\theta}(\tau)$ 是当前策略与环境共同决定的轨迹概率分布，$R(\tau)$ 是轨迹 $\tau$ 的折扣累积回报，$J(\theta)$ 是策略在环境中能够获得的**期望累积回报**。
>
> 策略优化的目标可以定义为
> $$
> \theta^{*}=\arg\max_{\theta}J(\theta) 
> $$

对于一个由神经网络参数化的策略，我们希望像普通深度学习任务一样通过计算目标函数关于参数的梯度来更新策略：
$$
\theta \leftarrow \theta + \alpha \nabla_{\theta}J(\theta) 
$$
然而，式 $\ref{eq:1}$ 中的期望是关于轨迹分布 $p_{\theta}(\tau)$ 计算的，而这个分布本身也依赖于需要优化的参数 $\theta$。当策略参数发生变化时，智能体选择动作的概率会改变，进而影响后续状态的访问概率以及能够获得的奖励。因此，**策略参数通过改变轨迹的概率分布，间接影响期望累积回报**。这引出了策略梯度需要解决的核心问题：**如何对一个采样分布本身依赖于参数 $\theta$ 的期望回报目标求梯度？**

> [!note] 策略优化和监督学习的区别
> 在常规监督学习中，训练数据通常来自一个固定的数据集，我们通过最小化模型预测与目标标签之间的损失函数来更新参数。
>
> 但是在策略优化中，训练样本由当前策略与环境交互产生，**数据的概率分布本身依赖于策略参数**。策略参数的更新不仅改变模型对已有状态的动作分布，也会改变未来采样得到的轨迹。因此，策略梯度需要考虑参数对采样分布的影响。

## 策略梯度的推导

前面我们已经定义了策略优化的目标
$$
J(\theta)=\mathbb{E}_{\tau \sim p_{\theta}}[R(\tau)] 
$$
我们希望最大化上面的式子，一种常见的方式是通过梯度上升来更新策略参数 $\theta$，使策略获得更高的期望回报。因此，首先需要解决的问题是：**如何计算期望回报关于策略参数的梯度 $\nabla_{\theta}J(\theta)$？**

### 从期望回报到概率分布的梯度

为了理解这个问题，我们首先将策略梯度展开。对于离散轨迹空间，期望可以表示为加权求和；对于连续轨迹空间，可以表示为积分。为了统一性，我们这里使用积分符号：
$$
J(\theta)=\int p_{\theta}(\tau)R(\tau)\text{d}\tau 
$$
观察这个表达式，可以发现策略参数 $\theta$ 通过轨迹概率分布 $p_{\theta}(\tau)$ 影响目标函数。对于一条已经确定的轨迹，累积回报 $R(\tau)$ 由轨迹中的奖励决定，不直接依赖策略参数。因此，对目标函数求梯度，可以得到
$$
\begin{align}
\nabla_{\theta}J(\theta)&=\nabla_{\theta}\int p_{\theta}(\tau)R(\tau)\text{d}\tau \\
&=\int \nabla_{\theta}p_{\theta}(\tau)R(\tau)\text{d}\tau
\end{align} 
$$

> [!tip] 这里使用了积分号下求导（费曼积分法），假设满足交换求导与积分次序的条件。

在上式中，我们可以发现**策略通过改变不同轨迹发生的概率，影响整体的期望回报**。例如，如果一条轨迹能够获得较高的累积回报，那么提高这条轨迹的发生概率，就可能改善策略的整体表现。

上式还需要计算整条轨迹的概率梯度 $\nabla_{\theta}p_{\theta}(\tau)$。轨迹概率由多个时间步的动作选择和环境状态转移共同决定，在实际强化学习任务中，我们通常无法直接计算环境状态转移概率，更难对整个环境交互过程进行反向传播。

在强化学习中，我们拥有一种重要的能力：**虽然无法枚举所有轨迹，也不一定知道每条轨迹的概率，但我们可以使用当前策略与环境交互，采样得到轨迹。** 接下来，我们尝试将策略梯度改写成可以通过采样估计的形式。

### 利用 Log-derivative Trick 改写梯度

既然可以从 $p_{\theta}$ 中采样，那么一种自然的想法是利用蒙特卡洛方法估计梯度。蒙特卡洛方法能够估计某个函数在概率分布下的期望，例如
$$
\mathbb{E}_{\tau \sim p_{\theta}}[f(\tau)]\approx \dfrac{1}{N}\sum\limits_{i=1}^{N}f(\tau_{i}) 
$$
其中，采样轨迹满足 $\tau_{i}\sim p_{\theta}$。因此，我们希望将原本的梯度改写成期望的形式：
$$
\nabla_{\theta}J(\theta)=\int R(\tau)\nabla_{\theta}p_{\theta}(\tau)\text{d}\tau \implies \nabla_{\theta }J(\theta)=\int p_{\theta}(\tau)f_{\theta}(\tau)\text{d}\tau 
$$
这样，只要能够计算每条采样轨迹的 $f_{\theta}(\tau)$，就能够估计整个梯度。

为了完成这一转换，我们使用 Log-derivative Trick：
$$
\begin{align}
\nabla_{\theta}J(\theta)&=\int \nabla_{\theta}p_{\theta}(\tau)R(\tau)\text{d}\tau \\
&=\int p_{\theta}(\tau)\nabla_{\theta }\log p_{\theta}(\tau)R(\tau)\text{d}\tau \\
&=\mathbb{E}_{\tau \sim p_{\theta}}[R(\tau)\nabla_{\theta}\log p_{\theta}(\tau)]
\end{align} 
$$

> [!note] Log-derivative Trick
> 对于一个可微且取值为正的概率函数 $p_{\theta}(z)$，根据对数求导法则有：
> $$
> \nabla_{\theta}\log p_{\theta}(z)=\dfrac{\nabla_{\theta}p_{\theta}(z)}{p_{\theta}(z)} 
> $$
> 于是得到恒等式
> $$
> \nabla_{\theta}p_{\theta}(z)=p_{\theta}(z)\nabla_{\theta}\log p_{\theta}(z) 
> $$
> 该技巧称为 **Log-derivative Trick**，也称为 Likelihood Ratio Trick。它允许我们将概率分布本身的梯度，转换为概率分布与其对数概率梯度的乘积。

如何理解这个结果？我们考虑变换之前和变换之后的式子：
- **变换之前**：外部是关于 $\tau$ 的积分，需要考虑所有的轨迹，并以轨迹概率的梯度作为积分的权重。
- **变换之后**：外层是关于轨迹分布的期望，我们可以直接从 $p_{\theta}$ 中采样，并利用样本平均估计期望。在这个过程中，**我们不需要显式计算每条采样轨迹的概率 $p_{\theta}(\tau)$。**

原本我们需要计算的是回报加权的概率梯度 $R(\tau)\nabla_{\theta}p_{\theta}(\tau)$ 的积分，通过前面的推导，我们将它转换为了一个期望，期望中的梯度项变成了 $\nabla_{\theta}\log p_{\theta}(\tau)$。

### 从轨迹概率到动作概率

通过 Log-derivative Trick，我们已经将策略梯度改写为
$$
\nabla_{\theta}J(\theta)=\mathbb{E}_{\tau \sim p_{\theta}}[R(\tau)\nabla_{\theta}\log p_{\theta}(\tau)] 
$$
这一结果使我们能够利用蒙特卡洛采样估计策略梯度。然而，想要真正计算这个期望，还需要解决一个问题：**对于一条已经采样得到的轨迹，如何计算其中的 $\nabla_{\theta}\log p_{\theta}(\tau)$？**

回顾一条轨迹的生成过程。智能体从初始状态 $s_{0}$ 出发，根据策略 $\pi_{\theta}(a_{t}\mid s_{t})$ 采样动作，环境再根据联合分布 $P(s_{t+1},r_{t}\mid s_{t},a_{t})$ 产生下一个状态和即时奖励。根据马尔可夫性质，整条轨迹的概率可以分解为
$$
p_{\theta}(\tau)=\rho_{0}(s_{0})\prod\limits_{t=0}^{T-1}\pi_{\theta}(a_{t}\mid s_{t})P(s_{t+1},r_{t}\mid s_{t},a_{t}) 
$$
对其取对数，得到
$$
\log p_{\theta}(\tau)=\log \rho_{0}(s_{0})+\sum\limits_{t=0}^{T-1}\log \pi_{\theta}(a_{t}\mid s_{t})+\sum\limits_{t=0}^{T-1}\log P(s_{t+1},r_{t}\mid s_{t},a_{t}) 
$$
在经典的强化学习问题中，我们假设初始状态分布 $\rho_{0}$、环境的状态转移和奖励机制 $P$ 不依赖于策略参数，只有策略 $\pi_{\theta}$ 显式依赖于参数 $\theta$。因此对轨迹的对数概率求梯度时，与参数无关的两类项的梯度均为零：
$$
\nabla_{\theta}\log p_{\theta}(\tau)=\sum\limits_{t=0}^{T-1}\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t}) 
$$
这意味着，**整条轨迹的对数概率梯度，等于轨迹中每一步动作的对数概率梯度之和。** 由于 $\pi_{\theta}$ 是由神经网络等可微模型参数化的策略，因此我们可以直接利用自动微分工具计算 $\nabla_{\theta}\log p_{\theta}(\tau)$。

> [!tip] 对每条轨迹，将各步所选动作的对数概率梯度求和，再乘以该轨迹的回报 $R(\tau)$。对这些结果取样本平均，就得到了策略梯度的估计。

### 策略梯度公式

现在回顾整个推导过程。我们最初希望计算期望累积回报关于策略参数的梯度 $\nabla_{\theta}J(\theta)$，但是直接求导面临两个困难：
1. 期望涉及所有可能轨迹的概率对策略参数的导数，无法直接枚举。
2. 轨迹概率包含通常未知的环境转移和奖励分布，难以直接计算其梯度。

为了解决第一个问题，我们利用 Log-derivative Trick 将梯度转换为关于轨迹分布的期望：
$$
\nabla_{\theta}J(\theta)=\mathbb{E}_{\tau \sim p_{\theta}}[R(\tau)\nabla_{\theta}\log p_{\theta}(\tau)] 
$$
这样就可以利用蒙特卡洛方法估计期望。

为了解决第二个问题，我们进一步分解了轨迹概率，发现：
$$
\nabla_{\theta}\log p_{\theta}(\tau)=\sum\limits_{t=0}^{T-1}\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t}) 
$$
将其代入前面的表达式，最终得到：
$$
\nabla_{\theta}J(\theta)=\mathbb{E}_{\tau \sim p_{\theta}}\left[R(\tau) \sum\limits_{t=0}^{T-1}\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t}) \right] \tag{2}
$$
这就是最基本的策略梯度表达式。它表明，我们可以通过当前策略与环境交互，获得轨迹及其累积回报，再利用策略网络计算每一步所选动作的对数概率梯度，从而估计整个策略的优化方向。整个过程中，无需显式计算完整的轨迹概率，也无须知道环境的状态转移模型。

## REINFORCE 算法

在上一节中，我们经过了一系列的数学推导，最终得到了策略梯度公式：
$$
\nabla_{\theta}J(\theta)=\mathbb{E}_{\tau \sim p_{\theta}}\left[ R(\tau)\sum\limits_{t=0}^{T-1}\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t}) \right] 
$$
现在我们知道如何从理论上来计算策略梯度，但是如果我们想要实现一个能够训练的强化学习算法，还需要解决一个问题：**如何利用智能体与环境交互得到的有限数据，估计上述期望？**

> [!note] 回顾蒙特卡洛方法
> 实际上，我们在之前学习 [[00_Inbox/强化学习/马尔科夫决策过程|马尔科夫决策过程]] 的时候，就已经遇到过类似的问题了。当时我们希望计算某个状态的价值函数：
> $$
> V^{\pi}(s)=\mathbb{E}_{\pi}\left[ G_{t}\mid S_{t}=s \right] 
> $$
> 由于环境的状态转移概率未知，我们无法直接计算这个期望。但是，我们可以让智能体遵循策略 $\pi$ 与环境进行交互，获得多次从状态 $s$ 出发的累积回报，并利用样本均值估计状态价值：
> $$
> V^{\pi}(s)\approx \dfrac{1}{N}\sum\limits_{i=1}^{N}G_{t}^{(i)} 
> $$
> 这就是我们之前学习过的蒙特卡洛方法。

现在观察策略梯度公式可以发现，它具有完全相同的数学结构，只不过这次我们希望估计的随机变量发生了变化。简便起见，我们定义：
$$
g_{\theta}(\tau)=R(\tau)\sum\limits_{t=0}^{T-1}\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t}) 
$$
于是策略梯度可以简写为
$$
\nabla_{\theta}J(\theta)=\mathbb{E}_{\tau \sim p_{\theta}}[g_{\theta}(\tau)] 
$$
因此，我们自然可以将之前的蒙特卡洛方法应用到策略梯度的计算中，使用样本均值来估计这个期望。这个方法我们称为 REINFORCE 算法。

### 利用采样轨迹估计策略梯度

假设我们固定当前的 $\theta$，让智能体独立地与环境进行 $N$ 次完整交互，得到 $N$ 条轨迹：
$$
\tau^{(i)}\overset{\mathrm{i.i.d.}}{\sim}p_{\theta},\qquad i=1,\ldots,N 
$$
其中，$T_i$ 表示第 $i$ 条轨迹的长度。对于任意一条轨迹 $\tau^{(i)}$，我们都可以获得两类信息：
- **环境提供的信息**：每个时间步获得的即时奖励，因此可以计算累积回报 $R(\tau^{(i)})$。
- **策略提供的信息**：每个时间步所选择动作的概率，因此可以通过自动微分计算对应的对数概率梯度。

这意味着对于任何一条采样的轨迹，我们都可以完整地计算 $g_{\theta}(\tau^{(i)})$。于是，根据蒙特卡洛方法，我们可以得到
$$
\begin{align}
\nabla_{\theta}J(\theta)&=\mathbb{E}_{\tau \sim p_{\theta}}[g_{\theta}(\tau)] \\
&\approx \dfrac{1}{N}\sum\limits_{i=1}^{N}g_{\theta}(\tau^{(i)}) \\
&=\dfrac{1}{N}\sum\limits_{i=1}^{N}R(\tau^{(i)})\sum\limits_{t=0}^{T_i-1}\nabla_{\theta}\log \pi_{\theta}(a_{t}^{(i)}\mid s_{t}^{(i)})
\end{align} 
$$
我们将这个近似梯度记为 $\hat{g}(\theta)$：
$$
\hat{g}(\theta)=\dfrac{1}{N}\sum\limits_{i=1}^{N}R(\tau^{(i)})\sum\limits_{t=0}^{T_i-1}\nabla_{\theta}\log \pi_{\theta}(a_{t}^{(i)}\mid s_{t}^{(i)}) \tag{3}
$$
得到梯度估计之后，我们就可以用梯度上升更新策略参数：
$$
\theta\leftarrow \theta+\alpha \hat{g}(\theta) 
$$
这就是最基本的 REINFORCE 算法。

> [!note]- 一些统计性质
> 可以证明这个梯度估计是无偏的：
> $$
> \begin{align}
> \mathbb{E}[\hat{g}(\theta)]&=\mathbb{E}\left[ \dfrac{1}{N}\sum\limits_{i=1}^{N}g_{\theta}(\tau^{(i)}) \right]  \\
> &=\dfrac{1}{N}\sum\limits_{i=1}^{N}\mathbb{E}_{\tau^{(i)} \sim p_{\theta}}[g_{\theta}(\tau^{(i)})] \\
> &=\dfrac{1}{N}\sum\limits_{i=1}^{N}\nabla_{\theta}J(\theta) \\
> &=\nabla_{\theta}J(\theta)
> \end{align} 
> $$
>
> 假设各分量的方差有限，以梯度的第 $j$ 个分量为例，有
> $$
> \begin{align}
> \operatorname{Var}[\hat{g}_{j}(\theta)]&=\operatorname{Var}\left[ \dfrac{1}{N}\sum\limits_{i=1}^{N}g_{\theta,j}(\tau^{(i)}) \right]  \\
> &=\dfrac{1}{N^{2}}\sum\limits_{i=1}^{N}\operatorname{Var}[g_{\theta,j}(\tau^{(i)})] \\
> &=\dfrac{1}{N}\operatorname{Var}[g_{\theta,j}(\tau)]
> \end{align} 
> $$
> 这意味着增加独立采样的轨迹数量可以减小梯度估计的方差，得到更加稳定的估计。

> [!tip] 为什么需要关心梯度的期望？
> 在实际训练过程中，我们利用采样得到的梯度估计更新模型参数，因此一次参数更新所产生的变化量为
> $$
> \Delta\theta=\alpha \hat{g}(\theta) 
> $$
> 由于每次与环境交互所产生的轨迹具有随机性，即使当前策略参数完全相同，不同的采样结果也可能产生不同的梯度，进而使模型参数沿着不同的方向进行更新。
>
> 因此，为了理解一个算法在整体上如何引导模型学习，我们可以固定当前策略参数，考察所有可能的采样结果所产生的参数更新量的期望。根据前面得到的无偏性，有
> $$
> \begin{align}
> \mathbb{E}[\Delta\theta]&=\alpha \mathbb{E}[\hat{g}(\theta)] \\
> &=\alpha \nabla_{\theta}J(\theta)
> \end{align} 
> $$
> 这意味着，虽然单次采样得到的参数更新方向可能存在偏差，但是在期望意义下，REINFORCE 所产生的参数更新方向与真实策略梯度的方向一致。
>
> 因此，**通过分析梯度估计的期望，我们就能够理解算法平均会引导模型朝着怎样的方向进行学习**。

> [!tip] REINFORCE 算法属于 On-policy 算法
> REINFORCE 算法必须使用当前的策略进行采样。假设我们使用旧策略 $\pi_{\theta_{\text{old}}}$ 采样得到了一批轨迹，然后更新了策略参数，得到了新的策略 $\pi_{\theta}$。现在，我们希望继续利用这批旧轨迹计算新策略的梯度，这意味着我们实际估计的是 $\mathbb{E}_{\tau \sim p_{\theta_{\text{old}}}}[g_{\theta}(\tau)]$，由于两个轨迹分布通常是不同的（因为经过了更新），因此一般有
> $$
> \mathbb{E}_{\tau \sim p_{\theta_{\text{old}}}}[g_{\theta}(\tau)]\neq \nabla_{\theta}J(\theta) 
> $$
> 这意味着直接重复使用旧策略采样的数据通常会使上述梯度估计产生偏差。因此，标准 REINFORCE 算法属于 on-policy 算法，每次更新策略之后，通常需要重新与环境交互，采集符合当前策略分布的数据。

^7874da

### 策略梯度的直观理解

回顾式 $\ref{eq:3}$ 中的 REINFORCE 梯度估计，可以发现每个时间步对梯度的贡献都具有相同的结构：
$$
\underbrace{R(\tau)}_{\text{from environment}}\underbrace{\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t})}_{\text{from policy}} 
$$
其中 $R(\tau)$ 由智能体与环境交互获得，描述这条轨迹最终取得的结果。$\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t})$ 由策略网络计算，描述改变策略参数对当前动作选择概率的影响。

为了能更加直观地考察这个梯度的作用，我们对问题进行简化。考虑一个只需要进行一次决策的强化学习问题：

*智能体在固定状态 $s$ 下选择一个动作，环境根据动作返回一个奖励 $r$，随后交互结束。*

为了进一步简化分析，我们只考虑一次采样对梯度的贡献，即令 $N=1$。由于整个交互过程只包含一个时间步，此时轨迹的累积回报就是智能体执行该动作后获得的即时奖励，因此式 $\ref{eq:3}$ 可以简化为
$$
\hat{g}(\theta)=r\nabla_{\theta}\log \pi_{\theta}(a\mid s) \tag{4}
$$

> [!tip] 这个简化后的问题实际上就是**多臂老虎机**。

#### 从监督学习的角度理解策略梯度

观察上面的表达式，我们可以发现环境提供的奖励 $r$ 是一个标量，它能够改变梯度的大小和方向（正负），而具体的梯度向量则由策略网络提供。

为了理解策略梯度的作用，我们首先暂时**忽略**式 $\ref{eq:4}$ 中的奖励 $r$，单独考虑下面这一项：
$$
\nabla_{\theta}\log \pi_{\theta}(a\mid s) 
$$
我们知道，对于一个由神经网络参数化的离散随机策略，网络通常会输出每个动作对应的概率。
因此，从网络结构上来看，这样的策略网络与我们在监督学习中使用的多分类网络，具有非常相似的形式。然而，在监督学习中，我们通常拥有外部提供的正确标签，可以通过衡量模型预测与真实标签之间的差异来更新网络参数。而在强化学习中，环境通常只会对智能体采取的动作给出奖励，并不会直接告诉智能体应该采取哪个动作。

于是，我们可以站在监督学习的角度提出这样的问题：**策略网络的监督信号来自什么？**

> [!note]- 回顾监督学习中的多分类问题
> 参考 [[00_Inbox/深度学习/深度学习概念与感知机#Softmax 回归|Softmax 回归]]，假设我们使用一个神经网络解决一个 $K$ 分类问题。对于给定的输入 $x$，神经网络首先输出一个 $K$ 维向量，即 logits：
> $$
> \boldsymbol{z}=f_{\theta}(x)=\begin{bmatrix} z_{1}&z_{2} & \cdots & z_{K} \end{bmatrix}^{\top} 
> $$
> 随后，经过 Softmax 函数，将其转化为一个概率分布：
> $$
> p_{i}=\dfrac{\exp(z_{i})}{\sum\limits_{j=1}^{K}\exp(z_{j})} 
> $$
> 其中 $p_{i}$ 表示模型认为输入 $x$ 属于第 $i$ 个类别的概率。
>
> 假设我们使用 One-hot 向量 $\boldsymbol{y}$ 表示正确的类别标签，那么可以利用交叉熵损失衡量模型预测与真实标签之间的差异：
> $$
> \mathcal{L}_{\text{CE}}(\boldsymbol{y},\boldsymbol{p})=-\sum\limits_{i=1}^{K}y_{i}\log p_{i} 
> $$
> 为了观察这个损失函数如何影响神经网络的输出，我们对 logits 求梯度 [^1]，可以得到
> $$
> \nabla_{\boldsymbol{z}}\mathcal{L}_{\text{CE}}=\boldsymbol{p}-\boldsymbol{y} 
> $$
> 在监督学习中，我们通常使用梯度下降来优化损失函数，因此我们会减去这个梯度
> $$
> -\nabla_{\boldsymbol{z}}\mathcal{L}_{\text{CE}}=\boldsymbol{y}-\boldsymbol{p} 
> $$
> 如果我们观察一下这个结果，可以发现，其中 $\boldsymbol{y}$ 是目标概率分布，$\boldsymbol{p}$ 是当前的预测分布。这个表达式具有非常直观的意义：对于每个类别，如果模型当前预测的概率低于目标概率，那么对应的 logit 将获得一个正向的更新信号；反之，则获得一个负向的更新信号。
>
> 从这个角度来理解监督学习，也就是**外部提供的标签确定了模型需要学习的目标分布，而目标分布与当前预测分布之间的差异为模型提供了参数更新的信号。**

> [!tip]- 关于 Softmax 与交叉熵损失的梯度推导
> 这里展开推导一下交叉熵损失和 Softmax 一起使用时，我们可以得到的梯度。~~最终的结果是两个向量之差，非常神奇吧？~~
>
> 回顾交叉熵损失函数的定义：
> $$
> \mathcal{L}_{\text{CE}}(\boldsymbol{y},\boldsymbol{p})=-\sum\limits_{i=1}^{K}y_{i}\log p_{i} 
> $$
> 如果直接对模型的预测概率 $p_{i}$ 求偏导，可以得到
> $$
> \dfrac{\partial \mathcal{L}_{\text{CE}}}{\partial p_{i}}=-\dfrac{y_{i}}{p_{i}} 
> $$
> 然而，在使用 Softmax 的分类网络中，预测概率 $\boldsymbol{p}$ 由网络输出的 logits $\boldsymbol{z}$ 经过 Softmax 函数计算得到。由于每个类别的预测概率都依赖于所有类别的 logits，因此在计算交叉熵关于 logits 的梯度时，还需要考虑 Softmax 函数的影响。
>
> 将 Softmax 函数代入交叉熵损失，可以得到
> $$
> \begin{align}
> \mathcal{L}_{\text{CE}}&=-\sum\limits_{i=1}^{K}y_{i}\log\dfrac{\exp(z_{i})}{\sum_{j=1}^{K}\exp(z_{j})} \\
> &=-\sum\limits_{i=1}^{K}y_{i}\left( z_{i}-\log \sum\limits_{j=1}^{K}\exp(z_{j}) \right)  \\
> &=-\sum\limits_{i=1}^{K}y_{i}z_{i}+\left( \sum\limits_{i=1}^{K}y_{i} \right) \log \sum\limits_{j=1}^{K}\exp(z_{j})
> \end{align} 
> $$
> 由于 $\boldsymbol{y}$ 是一个概率分布，满足 $\sum_{i=1}^{K}y_{i}=1$，因此上式可以进一步化简为
> $$
> \mathcal{L}_{\text{CE}}=-\sum\limits_{i=1}^{K}y_{i}z_{i}+\log \sum\limits_{j=1}^{K}\exp(z_{j}) 
> $$
> 对任意一个 logit $z_{k}$ 求偏导，可以得到
> $$
> \begin{align}
> \dfrac{\partial \mathcal{L}_{\text{CE}}}{\partial z_{k}}&=-y_{k}+\dfrac{\exp(z_{k})}{\sum_{j=1}^{K}\exp(z_{j})} \\
> &=-y_{k}+p_{k} \\
> &=p_{k}-y_{k}
> \end{align} 
> $$
> 将其写成向量的形式，最终得到
> $$
> \nabla_{\boldsymbol{z}}\mathcal{L}_{\text{CE}}=\boldsymbol{p}-\boldsymbol{y} 
> $$
> 值得注意的是，整个推导过程中，我们只使用了目标分布满足归一化条件这一性质，并在求导时将其视为常量。因此，即使 $\boldsymbol{y}$ 是一个软标签 (Soft Label)，上述梯度公式仍然成立。

现在，我们将强化学习中的策略网络视为一个分类器。对于给定状态 $s$，策略网络输出一个 $K$ 维的 logits 向量，并通过 Softmax 函数将其转换为动作的概率分布：
$$
p_{i}=\pi_{\theta}(a_{i}\mid s)=\dfrac{\exp(z_{i})}{\sum\limits_{j=1}^{K}\exp(z_{j})} 
$$
按照监督学习的思路，如果我们可以获得当前状态下的最优动作，就可以直接将这个动作作为分类标签，通过最小化交叉熵损失来训练策略网络。然而，在强化学习中，我们通常并不知道当前状态下哪个动作是最优的。

回顾智能体与环境的交互过程，虽然我们无法直接获得正确的动作标签，但是我们知道智能体在当前状态下实际选择了哪个动作，以及执行这个动作之后获得了怎样的奖励。

这使得我们可以产生一个自然的想法：能否将智能体自身采样得到的动作作为监督学习的标签，再利用环境提供的奖励来评价这一标签？

为了验证这一想法，我们仍然暂时忽略奖励的作用，首先考虑将采样动作作为标签进行监督学习会得到怎样的结果。假设智能体根据当前策略 $\pi_{\theta}(\cdot\mid s)$ 采样到了动作 $a_{k}$，我们使用 One-hot 向量 $\boldsymbol{e}_{k}$ 表示这个动作，其中
$$
(\boldsymbol{e}_{k})_{i}=\begin{cases}
1, & i=k \\
0, & i\neq k
\end{cases} 
$$
将 $\boldsymbol{e}_{k}$ 作为监督学习中的类别标签，利用交叉熵损失衡量当前策略的输出与这个标签之间的差异，可以得到
$$
\begin{align}
\mathcal{L}_{\text{CE}}(\boldsymbol{e}_{k},\boldsymbol{p})&=-\sum\limits_{i=1}^{K}(\boldsymbol{e}_{k})_{i}\log p_{i} \\
&=-\log p_{k} \\
&=-\log \pi_{\theta}(a_{k}\mid s)
\end{align} 
$$
如果我们像普通的监督学习任务一样，通过梯度下降来最小化这个交叉熵损失，那么对应的参数更新方向为
$$
\begin{align}
-\nabla_{\theta}\mathcal{L}_{\text{CE}}&=-\nabla_{\theta}[-\log \pi_{\theta}(a_{k}\mid s)] \\
&=\nabla_{\theta}\log \pi_{\theta}(a_{k}\mid s)
\end{align} 
$$
这里出现了一个非常有意思的结果。**当我们将策略自身采样得到的动作作为标签进行监督学习时，得到的参数更新方向恰好就是前面推导得到的策略梯度中由策略网络提供的部分。**

重新引入环境提供的奖励 $r_{k}$，我们便可以将单步决策问题中的 REINFORCE 梯度估计写成
$$
\begin{align}
\hat{g}(\theta)&=r_{k}\nabla_{\theta}\log \pi_{\theta}(a_{k}\mid s) \\
&=-r_{k}\nabla_{\theta}\mathcal{L}_{\text{CE}}(\boldsymbol{e}_{k},\boldsymbol{p})
\end{align} 
$$
进一步地，利用前面得到的交叉熵关于 logits 的梯度公式，我们可以将监督学习和策略梯度的更新信号统一写为
$$
\begin{array}{cc}
\text{监督学习} & \boldsymbol{y}-\boldsymbol{p} \\
\text{策略梯度} & r_{k}(\boldsymbol{e}_{k}-\boldsymbol{p})
\end{array} 
$$
通过这个表达式，我们可以更加直观地理解 REINFORCE 的学习过程。
- 在监督学习中，外部提供的标签 $\boldsymbol{y}$ 决定了模型需要学习的目标；
- 在强化学习中，智能体首先根据当前策略采样一个动作，并将这个动作作为标签 $\boldsymbol{e}_{k}$，然后环境通过奖励 $r_{k}$ 对这个动作进行评价。
	- 当奖励为正时，策略网络倾向于提高这个动作的选择概率；
	- 当奖励为负时，策略网络倾向于降低这个动作的选择概率。
	- 同时，奖励的绝对值决定了这个样本在这次梯度估计中的权重。

因此，从单个样本的梯度形式来看，我们可以将 REINFORCE 理解为一种**使用自身采样结果作为标签、使用环境奖励作为权重的带权对数似然优化方法**。

然而，这种理解也引入了一个新的问题。在监督学习中，外部提供的标签通常包含模型尚未掌握的信息，因此模型能够通过拟合这些标签来改善自身的预测。但是在 REINFORCE 中，我们用于训练的标签恰好来自模型自身的预测分布。

> [!Question]
> 如果我们暂时去掉环境提供的奖励，仅仅使用模型自身采样得到的结果作为标签进行训练，模型能够从中学习到新的信息吗？

#### 模型能否通过自身采样进行学习？

> [!tldr] 直接用当前策略采样的动作作为标签，交叉熵梯度的期望为零。

在上一节中，我们发现，如果暂时忽略环境提供的奖励，那么策略网络的训练过程就可以理解为，将自身采样得到的动作作为标签，通过最小化交叉熵损失进行监督学习。然而，由于这些标签本来就来自模型当前的预测分布，因此一个自然的问题是，模型能否通过拟合自身产生的标签获得新的信息？

回顾交叉熵损失提供的梯度信号。对于给定的状态 $s$，假设当前策略输出的概率分布为 $\boldsymbol{p}$，采样得到的动作 $a_{k}$ 对应的 One-hot 向量为 $\boldsymbol{e}_{k}$，那么单次采样得到的梯度为
$$
\nabla_{\boldsymbol{z}}\log \pi_{\theta}(a_{k}\mid s)=\boldsymbol{e}_{k}-\boldsymbol{p} 
$$
由于每次采样得到的动作具有随机性，不同的采样结果会产生不同的梯度。因此，为了考察这种学习方式在整体上会使策略如何变化，我们需要考虑所有可能的采样结果所产生的期望梯度。

注意到动作 $a_{k}$ 被采样到的概率为 $p_{k}$，因此采样得到的标签的期望为
$$
\mathbb{E}_{k\sim \boldsymbol{p}}[\boldsymbol{e}_{k}]=\sum_{k=1}^{K}p_{k}\boldsymbol{e}_{k}=\boldsymbol{p} 
$$
这意味着，模型通过自身采样产生的目标分布，在期望意义上恰好等于模型当前的预测分布。由于监督学习中梯度信号来自目标分布与当前预测分布之间的差异，因此可以预见，当模型仅仅学习自身的采样结果时，其期望梯度为零。具体而言，就是
$$
\begin{align}
\mathbb{E}_{a\sim \pi_{\theta}(\cdot\mid s)}[\nabla_{\boldsymbol{z}}\log \pi_{\theta}(a\mid s)]&=\mathbb{E}_{k\sim \boldsymbol{p}}[\boldsymbol{e}_{k}-\boldsymbol{p}] \\
&=\mathbb{E}_{k\sim \boldsymbol{p}}[\boldsymbol{e}_{k}]-\boldsymbol{p} \\
&=\boldsymbol{p}-\boldsymbol{p} \\
&=\boldsymbol{0}
\end{align} 
$$
虽然单次采样仍然可能产生非零的梯度，使模型参数发生变化，但是在期望意义下，不同采样结果产生的梯度恰好相互抵消。因此，仅仅依靠当前策略自身的采样结果进行学习，无法为策略提供一个系统性的改进方向。

> [!info] 对数概率梯度的零期望性质 (Expected Grad-Log-Prob Lemma)
> 该结论实际上是概率论中一个更加一般的数学性质。对于任意满足相应正则条件的参数化概率分布 $p_{\theta}(x)$，利用 Log-derivative Trick，可以得到
> $$
> \begin{align}
> \mathbb{E}_{x\sim p_{\theta}}[\nabla_{\theta}\log p_{\theta}(x)]&=\int p_{\theta}(x)\nabla_{\theta}\log p_{\theta}(x)\mathrm{d}x \\
> &=\int \nabla_{\theta}p_{\theta}(x)\mathrm{d}x \\
> &=\nabla_{\theta}\int p_{\theta}(x)\mathrm{d}x \\
> &=\nabla_{\theta}1 \\
> &=\boldsymbol{0}
> \end{align} 
> $$
> 该性质源于概率分布的归一化条件，在允许交换求导与积分次序等条件下成立，与具体的参数化方式无关。因此，对于任意给定状态 $s$，同样有
> $$
> \mathbb{E}_{a\sim \pi_{\theta}(\cdot\mid s)}[\nabla_{\theta}\log \pi_{\theta}(a\mid s)]=\boldsymbol{0} 
> $$
> 这一性质在后续 Reward-to-go 和 Baseline 的推导中将发挥重要作用。

^9558d8

现在，我们重新考虑环境提供的奖励。如果环境对所有的动作都给予相同的奖励 $r_{k}=c$，那么即使引入奖励，策略梯度的期望仍然为零：
$$
\mathbb{E}_{a\sim \pi_{\theta}(\cdot\mid s)}[c\nabla_{\theta}\log \pi_{\theta}(a\mid s)]=c\mathbb{E}_{a\sim \pi_{\theta}(\cdot\mid s)}[\nabla_{\theta}\log \pi_{\theta}(a\mid s)]=\boldsymbol{0} 
$$
由此可以发现，在当前的单步决策问题中，环境提供的奖励只有能够反映不同动作之间的期望收益差异时，才可能为策略提供有效的学习信号。那么，当不同动作对应的奖励存在差异时，这些奖励是如何改变原本相互抵消的梯度，从而引导策略学习的？

#### 奖励如何引导策略学习？

在上一节中，我们发现，当模型仅仅学习自身采样得到的标签时 (相当于所有动作的 reward 都相同)，由于目标分布与当前预测分布在期望意义下完全一致，因此无法获得有效的学习信号。现在，我们重新引入环境提供的奖励，考察它会如何影响这一过程。

我们继续考虑之前的单步决策问题。假设智能体执行动作 $a_{k}$ 后获得了奖励 $r_{k}$，为了简化分析，我们暂时假设每个动作对应的奖励都是确定且非负的。^[这里假设奖励非负，是为了在后面的推导中将经过奖励加权的结果解释为一个合法的概率分布。REINFORCE 算法本身允许负奖励。] 回顾之前从式 $\ref{eq:4}$ 出发得到的 REINFORCE 关于 logits 的梯度估计：
$$
\hat{\boldsymbol{g}}_{z}=r_{k}(\boldsymbol{e}_{k}-\boldsymbol{p}) 
$$

从监督学习的角度来看，奖励 $r_{k}$ 相当于为每一个采样得到的训练样本赋予一个权重。虽然我们仍然按照当前策略的概率分布采样动作，但是不同动作产生的梯度在训练过程中所占据的权重发生了变化。为了观察这种变化，我们重新计算引入奖励之后的期望梯度
$$
\begin{align}
\mathbb{E}_{k\sim \boldsymbol{p}}[\hat{\boldsymbol{g}}_{z}]&=\sum_{k=1}^{K}p_{k}r_{k}(\boldsymbol{e}_{k}-\boldsymbol{p}) \\
&=\sum_{k=1}^{K}p_{k}r_{k}\boldsymbol{e}_{k}-\left( \sum_{k=1}^{K}p_{k}r_{k} \right) \boldsymbol{p}
\end{align} 
$$

> [!tip] 采样概率与奖励分别起到了什么作用？
> 回顾期望的定义，计算一个随机变量的期望，本质上就是按照不同结果发生的概率，对这些结果进行加权求和。因此，即使我们没有显式地为训练样本设置权重，采样概率本身也决定了不同样本在期望梯度中所占据的权重。
>
> 对比引入奖励前后的期望梯度
> - 引入奖励前：$\sum\limits_{k=1}^{K}p_{k}(\boldsymbol{e}_{k}-\boldsymbol{p})$，$p_{k}$ 是采样概率。
> - 引入奖励后：$\sum\limits_{k=1}^{K}p_{k}r_{k}(\boldsymbol{e}_{k}-\boldsymbol{p})$，$p_{k}$ 是采样概率，$r_{k}$ 是奖励权重。
>
> 其中，$p_{k}$ 决定了动作 $a_{k}$ 在大量采样中出现的频率，而 $r_{k}$ 决定了每次采样到这个动作时，它产生的梯度会被放大或缩小多少。两者共同决定了动作 $a_{k}$ 对期望梯度的贡献。
>
> 因此，我们也可以将 $p_{k}r_{k}$ 理解为动作 $a_{k}$ 经过奖励加权之后，在训练过程中所具有的权重。

观察上面的表达式，可以发现，在引入奖励之后，每个动作对应的权重由原来的 $p_{k}$ 变为了 $p_{k}r_{k}$。为了更直观地比较不同动作在训练过程中所占据的相对权重，我们可以计算每个动作的权重占总权重的比例。

注意到所有动作的权重之和恰好是当前策略的期望奖励，也就是 $\overline{r}=\sum_{k=1}^{K}p_{k}r_{k}$。假设 $\overline{r}>0$^[没什么特别的原因，只是需要分母不为零]，因此对每个动作的权重进行归一化可以得到
$$
q_{k}=\dfrac{p_{k}r_{k}}{\sum_{j=1}^{K}p_{j}r_{j}}=\dfrac{p_{k}r_{k}}{\overline{r}} 
$$
这里的 $\boldsymbol{q}$ 就是 $\boldsymbol{p}$ 经过奖励重新加权得到的概率分布。

> [!note]- 如何理解这个重新加权的概率分布？
> 在引入奖励之前，动作 $a_{k}$ 在训练样本中出现的频率由当前策略的概率 $p_{k}$ 决定。如果每个样本具有相同的权重，那么一个动作出现得越频繁，它在训练中所占据的比重也就越大。
>
> 然而，在引入奖励之后，即使一个动作很少被采样到，只要它每次被采样时都能获得较高的奖励，那么它在训练过程中所占据的比重就可能远高于它实际出现的频率。反过来，一个经常被采样到的动作，如果只能获得较低的奖励，那么它在训练过程中所占据的比重就会低于它实际出现的频率。
>
> 对于 $p_{k}>0$ 的动作，根据 $\boldsymbol{q}$ 的定义，有
> $$
> \dfrac{q_{k}}{p_{k}}=\dfrac{r_{k}}{\overline{r}} 
> $$
> 其中，$p_{k}$ 描述这个动作在原始采样分布中所占的比例，$q_{k}$ 描述它在经过奖励加权之后所占的比例。两者的比值恰好等于这个动作获得的奖励与当前策略平均奖励的比值。基于该比值，有：
> - 当 $r_{k}>\overline{r}$ 时，有 $q_{k}>p_{k}$。
> - 当 $r_{k}=\overline{r}$ 时，有 $q_{k}=p_{k}$。
> - 当 $r_{k}<\overline{r}$ 时，有 $q_{k}<p_{k}$。
>
> 因此，如果一个动作能够获得高于平均水平的奖励，那么它在训练中所占据的比重就会高于它在采样中出现的频率；反之，则会低于它在采样中出现的频率。
>
> **从这个角度来看，奖励使得模型能够在自身产生的训练数据中，赋予表现较好的动作更多的权重**。

现在，我们已经得到了一个描述不同动作在训练过程中相对权重的概率分布 $\boldsymbol{q}$。利用这个分布，我们可以将原来的期望梯度重写为
$$
\begin{align}
\mathbb{E}_{k\sim \boldsymbol{p}}[\hat{\boldsymbol{g}}_{z}]&=\sum_{k=1}^{K}p_{k}r_{k}(\boldsymbol{e}_{k}-\boldsymbol{p}) \\
&=\overline{r}\sum_{k=1}^{K}q_{k}(\boldsymbol{e}_{k}-\boldsymbol{p}) \\
&=\overline{r}\mathbb{E}_{k\sim \boldsymbol{q}}[\boldsymbol{e}_{k}-\boldsymbol{p}]
\end{align} 
$$
观察这个结果可以发现，在期望梯度的意义下，按照原始策略 $\boldsymbol{p}$ 采样动作并使用奖励对样本进行加权，与直接按照新的分布 $\boldsymbol{q}$ 采样动作进行学习，两者仅相差一个整体的缩放系数 $\overline{r}$，不会改变更新的方向。

基于上一节中得到的结论，按照某个概率分布采样得到的 One-hot 向量，其期望恰好等于该概率分布本身。因此我们可以进一步化简
$$
\begin{align}
\mathbb{E}_{k\sim \boldsymbol{p}}[\hat{\boldsymbol{g}}_{z}]&=\overline{r}\left( \sum_{k=1}^{K}q_{k}\boldsymbol{e}_{k}-\boldsymbol{p} \right) \\
&=\overline{r}\left( \mathbb{E}_{k\sim \boldsymbol{q}}[\boldsymbol{e}_{k}]-\boldsymbol{p} \right)  \\
&=\overline{r}(\boldsymbol{q}-\boldsymbol{p})
\end{align} 
$$

> [!tip]
> 这里出现了一个非常有意思的结果。回顾我们之前的监督学习中交叉熵损失提供的更新信号：
> $$
> -\nabla_{\boldsymbol{z}}\mathcal{L}_{\text{CE}}=\boldsymbol{y}-\boldsymbol{p} 
> $$
> 可以发现，除了一个整体的缩放系数 $\overline{r}$ 之外，策略梯度与监督学习具有完全相同的数学结构，而其中经过奖励重新加权得到的概率分布 $\boldsymbol{q}$，恰好承担了监督学习中的目标分布 $\boldsymbol{y}$ 的作用。

现在，我们可以重新回到本节最开始提出的问题：**在没有外部提供的正确标签的情况下，策略网络的监督信号究竟来自哪里？**
- 在监督学习中，外部提供的标签直接确定了模型需要学习的目标分布。
- 在上述单步决策问题中，奖励改变了各个采样动作的相对权重，隐式地构造出目标分布 $\boldsymbol{q}$。该分布下的期望奖励不低于当前策略的期望奖励。

> [!tip] 从训练数据的角度理解策略梯度
> - 在监督学习中，我们通常拥有一个外部提供的训练数据集，数据集中的标签反映了我们希望模型学习的目标。通过不断拟合这些标签，模型的预测分布逐渐接近数据集中的目标分布。
> - 在强化学习中，我们可以让模型自己生成训练数据。然而，如果直接使用这些数据进行监督学习，那么模型生成什么样的数据，它就会学习什么样的分布。由于这些数据本身就来自模型当前的预测分布，因此模型在期望意义下只是在重复学习自己已经掌握的内容。
> - 环境提供的奖励改变了这一过程。虽然训练数据仍然由模型自身生成，但是我们可以根据环境的评价，赋予其中表现较好的样本更高的权重，赋予表现较差的样本更低的权重。经过这样的调整，模型实际拟合的目标分布就会更加倾向于那些能够获得较高奖励的动作。
>
>   因此，我们可以将这一过程理解为：**模型首先根据自身已有的能力生成训练数据，环境对这些数据进行评价，模型再根据评价结果，有选择地学习自己生成的数据**。

> [!note]- 奖励加权在什么条件下能严格提高期望奖励？
> 在上述假设下，我们可以直接比较两个分布的期望奖励：
> $$
> \begin{align}
> J(\boldsymbol{p})&=\sum_{k=1}^{K}p_{k}r_{k}=\mathbb{E}_{\boldsymbol{p}}[r] \\
> J(\boldsymbol{q})&=\sum_{k=1}^{K}q_{k}r_{k}=\dfrac{\mathbb{E}_{\boldsymbol{p}}[r^{2}]}{\mathbb{E}_{\boldsymbol{p}}[r]}
> \end{align} 
> $$
> 做差比较
> $$
> \begin{align}
> J(\boldsymbol{q})-J(\boldsymbol{p})&=\dfrac{\mathbb{E}_{\boldsymbol{p}}[r^{2}]-\mathbb{E}^{2}_{\boldsymbol{p}}[r]}{\mathbb{E}_{\boldsymbol{p}}[r]} \\
> &=\dfrac{\operatorname{Var}_{\boldsymbol{p}}[r]}{\overline{r}}\geqslant 0
> \end{align} 
> $$
> 因此，只要当前策略下的奖励方差大于零，重新加权后的目标分布就具有严格更高的期望奖励。

### Reward-to-go

在前面的推导中，我们已经得到了最基本的 REINFORCE 算法。通过与环境交互获得完整的轨迹，智能体可以利用实际获得的累积回报构造策略梯度的蒙特卡洛估计，并据此更新策略参数。然而，尽管这种梯度估计具有无偏性，由于轨迹的生成过程具有随机性，不同采样结果所产生的梯度仍可能存在较大的差异。

根据前面对梯度估计统计性质的分析，我们可以通过增加采样轨迹的数量来降低估计的方差，但这也意味着需要更多的环境交互和计算开销。那么，除了增加采样数量之外，我们能否通过改进梯度估计的方式，在保持无偏性的同时降低梯度估计的方差？

Reward-to-go 就是这样一种改进方法。它利用动作与奖励之间的时间因果关系，移除当前动作无法影响的历史奖励，从而减少这些奖励对梯度估计的干扰。

#### 从累积回报到 Reward-to-go

回顾式 $\ref{eq:2}$ 中得到的策略梯度公式，将累积回报 $R(\tau)$ 放入求和符号的内部，可以得到
$$
\nabla_{\theta}J(\theta)=\mathbb{E}_{\tau \sim p_{\theta}}\left[ \sum_{t=0}^{T-1}R(\tau)\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t}) \right] 
$$
观察整个表达式，可以发现，对于同一条轨迹中的所有动作，无论它们发生在哪一个时间步，我们都使用了整条轨迹的累积回报 $R(\tau)$ 作为其梯度的权重。然而，由于智能体与环境之间的交互具有时间上的先后顺序，不同时间步的动作能够影响的奖励范围实际上并不相同。

对于任意时间步 $t$ 而言，我们可以将轨迹的累积回报划分为两个部分：
$$
R(\tau)=\sum_{k=0}^{t-1}\gamma^{k}r_{k}+\sum_{k=t}^{T-1}\gamma^{k}r_{k} 
$$
其中，前一项为过去的奖励，后一项为当前及未来的奖励。当智能体在状态 $s_{t}$ 下选择动作 $a_{t}$ 时，过去的奖励 $r_{0},\cdots,r_{t-1}$ 已经确定了。无论智能体接下来选择什么动作，都无法改变这些已经获得的奖励。因此，从评价当前动作的角度来看，过去的奖励并不能帮助我们区分当前状态下不同动作的好坏。

Reward-to-go 的想法就是，**既然当前动作无法影响过去已经获得的奖励，那么在计算这个动作对应的梯度时，我们是否可以直接移除这部分奖励，同时保持原始策略梯度不变？**

实际上，回顾前面得到的对数概率梯度的 [[#^9558d8|零期望性质]]，当所有动作对应的奖励相同时，它们所产生的梯度在期望意义下恰好相互抵消。因此，过去的奖励对当前动作所对应的期望梯度的贡献为零，即
$$
\mathbb{E}_{\tau \sim p_{\theta}}\left[ \left( \sum_{k=0}^{t-1}\gamma^{k}r_{k} \right) \nabla_{\theta}  \log \pi_{\theta}(a_{t}\mid s_{t})\right] = \boldsymbol{0} 
$$

> [!note]- 详细推导
> 为了简化推导，记过去已经获得的折扣奖励之和为 $R_{<t}=\sum_{k=0}^{t-1}\gamma^{k}r_{k}$，当前动作的对数概率梯度为 $\boldsymbol{u}_{t}=\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t})$。
>
> 考虑智能体在选择动作 $a_{t}$ 之前已经存在的交互历史：
> $$
> H_{t}=(s_{0},a_{0},r_{0},\cdots,s_{t-1},a_{t-1},r_{t-1},s_{t}) 
> $$
> 当给定历史 $H_{t}$ 时，过去的奖励 $R_{<t}$ 已经确定，因此可以将其提取到条件期望之外：
> $$
> \mathbb{E}_{\tau \sim p_{\theta}}[R_{<t}\boldsymbol{u}_{t}\mid H_{t}]=R_{<t}\mathbb{E}_{\tau \sim p_{\theta}}[\boldsymbol{u}_{t}\mid H_{t}] 
> $$
> 由于当前的状态 $s_{t}$ 已经确定，而下一个动作 $a_{t}$ 是根据策略 $\pi_{\theta}(\cdot\mid s_{t})$ 采样得到的^[由于采用马尔可夫策略，给定当前状态 $s_{t}$ 后，动作的条件分布不再依赖于更早的交互历史，即 $p_{\theta}(a_{t}\mid H_{t})=\pi_{\theta}(a_{t}\mid s_{t})$]，因此利用对数概率梯度的零期望性质，有
> $$
> \begin{align}
> \mathbb{E}_{\tau \sim p_{\theta}}[\boldsymbol{u}_{t}\mid H_{t}]&=\mathbb{E}_{a_{t}\sim \pi_{\theta}(\cdot\mid s_{t})}[\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t})] \\
> &=\boldsymbol{0}
> \end{align} 
> $$
> 由于上述结论对于任意可能的交互历史都成立，根据全期望公式，进一步对所有可能的历史求期望可以得到
> $$
> \begin{align}
> \mathbb{E}_{\tau \sim p_{\theta}}[R_{<t}\boldsymbol{u}_{t}]&=\mathbb{E}_{H_{t}\sim p_{\theta}(H_{t})}[\mathbb{E}_{\tau \sim p_{\theta}}[R_{<t}\boldsymbol{u}_{t}\mid H_{t}]] \\
> &=\boldsymbol{0}
> \end{align} 
> $$
> 这里使用条件期望是因为过去的奖励与当前动作可能存在统计上的相关性，只有在固定交互历史之后，我们才能将过去的奖励视为与当前动作选择无关的常量。

利用上述性质，我们可以在保持原始策略梯度不变的情况下，将每个动作对应的回报权重中早于该动作发生的奖励移除，得到
$$
\begin{align}
\nabla_{\theta}J(\theta)&=\mathbb{E}_{\tau \sim p_{\theta}}\left[ \sum_{t=0}^{T-1}R(\tau)\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t}) \right]  \\
&=\mathbb{E}_{\tau \sim p_{\theta}}\left[ \sum_{t=0}^{T-1}\left( \sum_{k=t}^{T-1}\gamma^{k}r_{k} \right) \nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t})  + \sum_{t=0}^{T-1}\left( \sum_{k=0}^{t-1}\gamma^{k}r_{k} \right) \nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t})\right]\\
&=\mathbb{E}_{\tau \sim p_{\theta}}\left[ \sum_{t=0}^{T-1}\left( \sum_{k=t}^{T-1}\gamma^{k}r_{k} \right) \nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t}) \right]
\end{align} 
$$
此时，每个动作对应的回报权重仅包含当前及未来获得的奖励。回顾我们在 [[00_Inbox/强化学习/马尔科夫决策过程#回报|马尔科夫决策过程]] 中定义的回报 $G_{t}$，它恰好描述了智能体从当前时刻开始获得的折扣奖励，我们将其称为 Reward-to-go。

> [!definition|Definition] Reward-to-go
> 对于一条长度为 $T$ 的轨迹，从时间步 $t$ 开始直到轨迹结束所获得的折扣累积回报称为 **Reward-to-go**，定义为
> $$
> G_{t}=\sum_{k=t}^{T-1}\gamma^{k-t}r_{k} 
> $$
> 其中 $\gamma$ 为折扣因子。

根据定义，我们可以将移除过去奖励之后的回报权重写为
$$
\sum_{k=t}^{T-1}\gamma^{k}r_{k}=\gamma^{t}\sum_{k=t}^{T-1}\gamma^{k-t}r_{k}=\gamma^{t}G_{t} 
$$
将其代入策略梯度公式，可以得到
$$
\nabla_{\theta}J(\theta)=\mathbb{E}_{\tau \sim p_{\theta}}\left[ \sum_{t=0}^{T-1}\gamma^{t}G_{t}\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t}) \right] \tag{5}
$$

> [!tip]
> 在原始优化目标中，我们从轨迹的起始时刻开始计算折扣。而在定义 $G_{t}$ 时，我们从时间步 $t$ 开始定义折扣，此时同一个奖励对应的权重变为了 $\gamma^{k-t}$。为了保持原始优化目标不变，我们需要额外乘上 $\gamma^{t}$，使得 $\gamma^{t}\gamma^{k-t}=\gamma^{k}$。

代入 REINFORCE 算法中，我们得到了 Reward-to-go 改进后的 REINFORCE 梯度估计：
$$
\hat{g}(\theta)=\dfrac{1}{N}\sum_{i=1}^{N}\sum_{t=0}^{T_{i}-1}\gamma^{t}G_{t}^{(i)}\nabla_{\theta}\log \pi_{\theta}(a_{t}^{(i)}\mid s_{t}^{(i)}) \tag{6}
$$
与原始的 REINFORCE 算法相比，使用 Reward-to-go 之后，我们仍然需要采样完整的轨迹，但在计算每个动作对应的梯度时，只使用当前时间步及之后的奖励作为学习信号。

> [!note] Reward-to-go 对梯度估计方差的影响
> 虽然过去的奖励对当前动作的期望梯度贡献为零，但是在有限次采样的情况下，这些奖励所产生的梯度并不一定能够恰好相互抵消。因此，移除过去的奖励通常有助于减少梯度估计中的随机波动。
>
> 为了更加直观地理解这一点，我们暂时假设所有即时奖励均为非负数，并考虑时间步 $t$ 对某一个参数分量的梯度贡献。记对应的对数概率梯度分量为 $u_{t}$，则使用 Reward-to-go 前后的梯度估计分别为
> $$
> \begin{align}
> \hat{g}_{t}&=R(\tau)u_{t} \\
> \hat{g}^{\text{RTG}}_{t}&=\gamma^{t}G_{t}u_{t}
> \end{align} 
> $$
> 由于所有的奖励均为非负数，移除过去的奖励之后，剩余的累积回报不会超过原始累积回报，即
> $$
> 0\leqslant \gamma^{t}G_{t} \leqslant R(\tau) 
> $$
> 因此，对于任意一条采样得到的轨迹，都有
> $$
> (\hat{g}^{\text{RTG}}_{t})^{2} \leqslant \hat{g}^{2}_{t} 
> $$
> 又根据前面的证明，两种梯度估计具有相同的期望。因此，利用方差的定义，可以得到
> $$
> \begin{align}
> \operatorname{Var}[\hat{g}_{t}^{\text{RTG}}]&=\mathbb{E}\left[ (\hat{g}_{t}^{\text{RTG}})^{2} \right] -\mathbb{E}\left[ \hat{g}_{t}^{\text{RTG}} \right] ^{2} \\
> &\leqslant \mathbb{E}[\hat{g}_{t}^{2}]-\mathbb{E}[\hat{g}_{t}]^{2} \\
> &=\operatorname{Var}[\hat{g}_{t}]
> \end{align} 
> $$
> 由此可以发现，在上述条件下，Reward-to-go 通过移除过去的奖励，使单个时间步的梯度估计保持期望不变，二阶矩不增，因而方差也不会增加。*当奖励允许为负数时，Reward-to-go 不一定改善方差*。

## REINFORCE 的算法实现

通过前面的推导，我们已经得到了式 $\ref{eq:6}$ 中使用 Reward-to-go 的 REINFORCE 梯度估计：
$$
\hat{g}(\theta)=\dfrac{1}{N}\sum_{i=1}^{N}\sum_{t=0}^{T_{i}-1}\gamma^{t}G_{t}^{(i)}\nabla_{\theta}\log \pi_{\theta}(a_{t}^{(i)}\mid s_{t}^{(i)}) 
$$
在理论上，只需要利用这个梯度估计进行梯度上升，就能够完成一次策略参数的更新。然而，在实际的深度学习框架中，我们通常通过构造一个标量损失函数，利用自动微分机制计算损失函数关于网络参数的梯度，再由优化器完成参数更新。

因此，为了利用现有的深度学习框架实现 REINFORCE 算法，我们还需要解决一个问题：**如何将已经推导得到的策略梯度转化为一个可以直接进行反向传播的损失函数？**

### 从策略梯度到损失函数

由于大多数深度学习框架默认使用梯度下降进行参数更新，而我们的目标是最大化期望累积回报，因此，我们希望构造一个损失函数，使其满足
$$
-\nabla_{\theta}\mathcal{L}(\theta)=\hat{g}(\theta) 
$$
回顾之前 [[#从监督学习的角度理解策略梯度]] 一节的推导，我们可以将采样得到的动作视为监督学习中的标签，将该动作对应的回报视为样本权重。

对于离散动作，将时间步 $t$ 采样到的动作 $a_{t}$ 作为类别标签，对应的交叉熵损失为
$$
\mathcal{L}_{\text{CE}}(\theta)=-\log \pi_{\theta}(a_{t}\mid s_{t}) 
$$
进一步，使用该动作对应的折扣回报 $\gamma^{t}G_{t}$ 对交叉熵损失进行加权，可以得到
$$
\mathcal{L}_{t}(\theta)=-\gamma^{t}G_{t}\log \pi_{\theta}(a_{t}\mid s_{t}) 
$$
在给定采样结果的情况下，将 $\gamma^{t}G_{t}$ 视为常量，对上述损失函数求导，有
$$
\nabla_{\theta}\mathcal{L}_{t}(\theta)=-\gamma^{t}G_{t}\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t}) 
$$
可以发现，这恰好是策略梯度估计中时间步 $t$ 对应的梯度贡献的相反数。

因此，对每条轨迹中所有时间步的损失求和，再对采样得到的 $N$ 条轨迹取平均，就可以得到 REINFORCE 的损失函数
$$
\mathcal{L}_{\text{REINFORCE}}(\theta)=-\dfrac{1}{N}\sum_{i=1}^{N}\sum_{t=0}^{T_{i}-1}\gamma^{t}G_{t}^{(i)}\log \pi_{\theta}(a_{t}^{(i)}\mid s_{t}^{(i)}) \tag{7}
$$
至此，我们可以利用深度学习框架提供的自动微分机制，通过最小化上述损失函数完成策略参数的更新。

> [!tip]- 如何高效计算每个时间步对应的回报？
> 回顾我们在 [[00_Inbox/强化学习/马尔科夫决策过程#价值函数|推导贝尔曼方程]] 时使用的回报递推关系：
> $$
> G_{t}=r_{t}+\gamma G_{t+1} 
> $$
> 对于一条长度为 $T$ 的完整轨迹，令 $G_{T}=0$，从最后一个时间步开始向前递推，即可在 $\mathcal{O}(T)$ 的时间复杂度内计算出所有时间步对应的回报。

> [!question] 为什么在反向传播时可以将采样得到的回报视为常量？
> 在实际交互过程中，智能体采取的动作会影响后续的状态以及获得的奖励，因此回报 $G_{t}$ 显然会受到策略参数 $\theta$ 的影响。那么，为什么在计算损失函数的梯度时，我们可以直接将其视为常量？
>
> 回顾从式 $\ref{eq:1}$ 到式 $\ref{eq:2}$ 的推导，我们希望计算期望累积回报关于策略参数的梯度。由于策略参数通过改变不同轨迹出现的概率影响期望回报，我们利用 Log-derivative Trick 得到了
> $$
> \begin{align}
> \nabla_{\theta}J(\theta)&=\nabla_{\theta}\mathbb{E}_{\tau \sim p_{\theta}}[R(\tau)] \\
> &=\mathbb{E}_{\tau \sim p_{\theta}}[R(\tau)\nabla_{\theta}\log p_{\theta}(\tau)]
> \end{align} 
> $$
> 进一步，将轨迹概率分解为各个时间步的动作概率和环境转移概率，并移除过去奖励对梯度的贡献，我们得到了公式 $\ref{eq:5}$ 中的策略梯度。
>
> 观察上述推导可以发现，我们在对期望累积回报求导的过程中，已经考虑了策略参数对轨迹分布的影响，并将其转化为了动作的对数概率梯度。此时，回报 $\gamma^{t}G_{t}$ 仅作为各个时间步梯度的权重出现在了梯度算子之外。
>
> 而我们现在构造损失函数的目的，就是利用自动微分机制复现上述已经推导得到的梯度。因此，在给定采样轨迹的情况下，我们只需要对动作的对数概率进行求导，并将其对应的回报作为固定的权重。
>
> **换句话说，策略参数对期望回报的影响，已经在推导策略梯度的过程中得到了体现**。

> [!note] REINFORCE 损失函数的含义
> REINFORCE 的损失函数是为了获得正确的策略梯度而构造的代理损失函数 (Surrogate Loss)。我们关心的是它在当前采样策略参数处的梯度，其数值本身并不直接反映策略的优劣。因此，在实际训练过程中，通常需要通过平均累积回报来评估策略的表现。

### REINFORCE 算法流程

至此，我们已经完成了 REINFORCE 算法的全部推导。回顾整个学习过程，智能体首先利用当前策略与环境进行交互，获得一批完整的轨迹。随后，根据每条轨迹中实际获得的奖励，计算各个时间步对应的回报，并将其作为学习信号，指导策略网络的参数更新。

整个训练过程可以划分为三个阶段。

1. 轨迹采样 (Trajectory Sampling)：固定当前的策略参数 $\theta$，让智能体独立地与环境进行 $N$ 次完整交互。在每个时间步 $t$，根据当前状态 $s_{t}$ 从策略网络输出的概率分布中采样动作 $a_{t}$，并记录环境反馈的奖励 $r_{t}$，直至到达最终状态。  
   由此，得到一批采样轨迹  
$$
\mathcal{D}=\left\{ \tau^{(1)},\tau^{(2)},\cdots,\tau^{(N)} \right\} ,\qquad \tau^{(i)}\sim p_{\theta} 
$$
2. 回报计算 (Return Computation)：对于每一条采样得到的轨迹，计算各个时间步对应的 Reward-to-go，作为评价该时间步所采取动作的依据。  
$$
G_{t}^{(i)}=\sum_{k=t}^{T_{i}-1}\gamma^{k-t}r_{k}^{(i)} 
$$
3. 策略更新 (Policy Update)：利用采样得到的状态、动作以及对应的回报，根据公式 $\ref{eq:7}$ 构造策略网络的损失函数。通过反向传播计算损失函数关于策略参数的梯度，并通过梯度下降更新策略参数。  
$$
\theta\leftarrow \theta-\alpha \nabla_{\theta}\mathcal{L}_{\text{REINFORCE}}(\theta) 
$$
   在完成一次参数更新后，使用更新后的策略重新与环境交互，重复上述过程，直至满足训练终止条件。

```pseudo
\begin{algorithm}
\caption{REINFORCE with Reward-to-go}
\begin{algorithmic}
\Input 学习率 $\alpha$，折扣因子 $\gamma$，采样轨迹数量 $N$
\Output 策略参数 $\theta$

\State 初始化策略网络参数 $\theta$

\While{未满足训练终止条件}
    \State 使用当前策略 $\pi_\theta$ 采样 $N$ 条完整轨迹 $\mathcal{D}$
    \State $\mathcal{L} \leftarrow 0$

    \For{每条轨迹 $\tau \in \mathcal{D}$}
        \State $G \leftarrow 0$
        \For{$t = T-1, T-2, \ldots, 0$}
            \State $G \leftarrow r_t + \gamma G$
            \State $\mathcal{L} \leftarrow \mathcal{L} - \gamma^t G \log \pi_\theta(a_t \mid s_t)$
        \EndFor
    \EndFor

    \State $\mathcal{L} \leftarrow \dfrac{1}{N}\mathcal{L}$
    \State $\theta \leftarrow \theta - \alpha \nabla_\theta \mathcal{L}$
\EndWhile

\Return $\theta$
\end{algorithmic}
\end{algorithm}
```

## Baseline 与 Advantage

通过引入 Reward-to-go，我们移除了当前动作无法影响的历史奖励。然而，即使仅考虑当前以及未来的奖励，智能体获得的回报仍然受到其所处状态的影响。在一个有利的状态下，即使选择了相对较差的动作，也可能获得较高的回报。

因此，一个自然的想法是引入一个用于衡量动作相对表现的参考值，称为**基线** (Baseline)。当我们以当前策略在该状态下的期望回报作为基线时，一个动作相对于这一基线所能带来的额外期望收益，就称为该动作的**优势** (Advantage)。

### 从期望梯度到 Baseline

回顾之前在 [[#奖励如何引导策略学习？]] 一节中讨论的单步决策问题，我们通过对策略分布进行奖励加权，得到了目标分布 $\boldsymbol{q}$，并将 REINFORCE 关于 logits 的期望梯度表示为
$$
\mathbb{E}_{k\sim \boldsymbol{p}}[\hat{\boldsymbol{g}}_{z}]=\overline{r}(\boldsymbol{q}-\boldsymbol{p}) 
$$
将 $q_{k}=p_{k}r_{k}/\overline{r}$ 代回上式，观察其中任意一个分量，有
$$
\mathbb{E}[\hat{g}_{z_{k}}]=\overline{r}(q_{k}-p_{k})=p_{k}(r_{k}-\overline{r}) 
$$
可以发现，尽管 REINFORCE 在计算采样梯度时直接使用了动作获得的绝对奖励，但在期望意义下，真正决定每个 logit 更新方向的是该动作相对于当前策略平均表现的好坏。

既然原始的 REINFORCE 算法已经能够根据动作的相对表现进行学习，那么我们为什么还需要额外引入一个基线呢？

> [!tip] 如何理解这个问题？
> 考虑对原来的环境进行一个简单的修改。假设我们将所有动作能获得的奖励同时增加一个常数 $C$，即
> $$
> r'_{k}=r_{k}+C 
> $$
> 由于所有动作的奖励都增加了相同的数值，动作之间的优劣关系没有发生任何变化。根据前面的推导，此时的期望梯度为
> $$
> \begin{align}
> \mathbb{E}[\hat{g}'_{z_{k}}]&=p_{k}(r'_{k}-\overline{r}')  \\
> &=p_{k}[(r_{k}+C)-(\overline{r}+C)] \\
> &=p_{k}(r_{k}-\overline{r})
> \end{align} 
> $$
> 因此，对于当前的单步决策问题，奖励的整体平移不会改变策略的优化方向，甚至不会改变梯度的大小。

为了回答这一问题，我们可以回到实际训练过程中使用的采样梯度，可以发现一个非常有意思的现象：
$$
\begin{align}
\hat{\boldsymbol{g}}'_{z}&=(r_{k}+C)(\boldsymbol{e}_{k}-\boldsymbol{p}) \\
&=r_{k}(\boldsymbol{e}_{k}-\boldsymbol{p})+C(\boldsymbol{e}_{k}-\boldsymbol{p}) \\
&=\hat{\boldsymbol{g}}_{z}+C(\boldsymbol{e}_{k}-\boldsymbol{p})
\end{align} 
$$
观察上述结果，可以发现，我们仅仅改变了奖励的数值起点，既没有改变动作之间的优劣关系，也没有改变真实的策略梯度，但是可以通过增大 $|C|$，使采样梯度产生任意大的随机波动。

> [!example]- 一个极端情况
> 假设所有动作都能获得完全相同的奖励 $C$。此时，无论智能体采取什么动作，都无法改变最终获得的奖励，因此真实的策略梯度为零。
>
> 然而，每次采样仍然会产生如下梯度：
> $$
> \hat{\boldsymbol{g}}_{z}=C(\boldsymbol{e}_{k}-\boldsymbol{p}) 
> $$
> 对于一个非退化的随机策略，梯度估计的方差与 $C^{2}$ 成正比。换句话说，**尽管环境没有提供任何能够帮助智能体改善策略的信息，智能体仍然可能产生幅度非常大的参数更新。**

回顾之前在 [[#模型能否通过自身采样进行学习？]] 一节中讨论的情形，即使用相同的权重对模型自身采样得到的动作进行监督学习的情形，改变这个常数不会改变策略梯度的期望：
$$
\mathbb{E}_{k\sim \boldsymbol{p}}[C(\boldsymbol{e}_{k}-\boldsymbol{p})]=C(\boldsymbol{p}-\boldsymbol{p})=\boldsymbol{0} 
$$
然而，在有限次采样的情况下，不同动作出现的频率并不一定恰好等于当前策略赋予它们的概率，因此这些梯度也未必恰好相互抵消。

**原始 REINFORCE 算法依靠大量采样，使所有动作共有的奖励产生的梯度在平均意义下相互抵消。那么，我们能否在计算每一次采样梯度时，就提前消除这部分奖励的影响？**

一种自然的方式是直接使用动作获得的奖励与当前策略期望奖励之间的差值作为梯度的权重。我们可以在保持梯度估计无偏的情况下直接移除期望奖励，得到一个与原始梯度估计具有相同期望的新估计：
$$
\hat{\boldsymbol{g}}_{z}^{\text{new}}=(r_{k}-\overline{r})(\boldsymbol{e}_{k}-\boldsymbol{p}) 
$$

我们将这种在计算策略梯度时，从回报中减去的、用于衡量动作相对表现的参考值称为**基线** (Baseline)。

> [!tip] 注意，我们在证明被移除部分的期望为零时，实际上只利用了 $\overline{r}$ 与当前采样动作无关这一性质，并没有利用它是期望奖励的事实。这意味着，我们还可以选择其他与当前动作无关的参考值作为基线。

### 引入基线

现在我们将上一节的结论推广到多步决策问题中。回顾式 $\ref{eq:5}$ 中使用 Reward-to-go 得到的策略梯度公式：
$$
\nabla_{\theta}J(\theta)=\mathbb{E}_{\tau \sim p_{\theta}}\left[ \sum_{t=0}^{T-1}\gamma^{t}G_{t}\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t}) \right] 
$$
在之前的单步决策问题中，我们始终在同一个状态下比较不同动作的表现，因此可以使用一个固定的期望奖励 $\overline{r}$ 作为基线。然而，在多步决策问题中，不同状态下能够获得的期望回报可能存在较大的差异。

因此，我们可以引入一个关于当前状态的函数 $b(s_{t})$ 作为基线，使用 $G_{t}-b(s_{t})$ 替代原来的回报 $G_{t}$。

> [!tip]- 为什么选择 $b(s_{t})$ 作为基线？
> 一方面，我们希望基线能够随着当前状态的变化而变化，使智能体在不同状态下拥有各自的评价标准。
>
> 另一方面，在给定状态的情况下，我们希望使用同一个标准评价所有可能采取的动作，从而保留不同动作之间的相对收益差异。
>
> 因此，一个自然的选择就是使用仅依赖于当前状态的函数 $b(s_{t})$ 作为基线。

由于在给定状态 $s_{t}$ 的情况下，$b(s_{t})$ 与当前采样动作 $a_{t}$ 无关，利用[[#^9558d8|对数概率梯度的零期望性质]]，有
$$
\begin{align}
&\mathbb{E}_{a_{t}\sim \pi_{\theta}(\cdot\mid s_{t})}\left[ b(s_{t})\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t}) \right]   \\
&=b(s_{t})\mathbb{E}_{a_{t}\sim \pi_{\theta}(\cdot\mid s_{t})}\left[ \nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t}) \right] = \boldsymbol{0}
\end{align} 
$$
由于上述结论对于任意状态均成立，根据全期望公式，我们可以得到引入基线之后的策略梯度公式为
$$
\nabla_{\theta}J(\theta)=\mathbb{E}_{\tau \sim p_{\theta}}\left[ \sum_{t=0}^{T-1}\gamma^{t}(G_{t}-b(s_{t}))\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t}) \right] \tag{8}
$$

> [!tip]
> 从表达式可以看出来，原来的 REINFORCE 算法实际上也隐含地选择了一个基线，它始终以零作为评价所有状态下动作表现的参考值。而之前关于奖励整体平移的讨论已经表明，奖励的零点往往取决于环境的设计，并不一定是一个合理的参考值。

至此，我们证明了引入状态基线不会改变原始策略梯度的期望。这意味着我们可以在不改变原始优化目标的情况下，自由地调整这一参考值，以改善梯度估计的统计性质。**那么，我们应该如何选择基线 $b(s_{t})$，才能尽可能降低梯度估计的方差？**

#### 如何选择基线

为了简化分析，我们首先考虑在给定状态 $s_{t}$ 的情况下，如何最小化单个时间步所产生的梯度估计的方差。记当前动作的对数概率梯度为
$$
\boldsymbol{u}_{t}=\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t}) 
$$
暂时忽略与基线选择无关的折扣系数 $\gamma^{t}$，则式 $\ref{eq:8}$ 中单个时间步的梯度估计可以表示为
$$
\hat{\boldsymbol{g}}_{t}^{b}=(G_{t}-b(s_{t}))\boldsymbol{u}_{t}=G_{t}\boldsymbol{u}_{t}-b(s_{t})\boldsymbol{u}_{t} 
$$
观察这个表达式^[注意，这里考察的是时间步 $t$ 在给定状态 $s_{t}$ 下的梯度估计。]，可以发现，虽然在给定状态的情况下，减去一个常数 $b(s_{t})$ 并不会改变回报 $G_{t}$ 的方差，但是由于 $\boldsymbol{u}_{t}$ 仍然随着采样动作的变化而变化，我们实际上是从原始梯度估计中减去了另一个具有零期望的随机向量。因此，通过合理地选择基线，我们就有可能使两者的随机波动相互抵消。

**那么，什么样的基线能够使梯度估计的方差最小呢？**

> [!note]- 如何衡量向量的方差？
> 我们一般使用随机变量 $\boldsymbol{X}$ 各个分量的方差之和来估计向量整体的波动程度，即
> $$
> \begin{align}
> \operatorname{Var}[\boldsymbol{X}]&=\sum_{i=1}^{d}\operatorname{Var}[X_{i}]  \\
> &=\sum_{i=1}^{d}\left( \mathbb{E}[X_{i}^{2}]-\mathbb{E}^{2}[X_{i}] \right)  \\
> &=\mathbb{E}\left[ \lVert \boldsymbol{X} \rVert _{2}^{2} \right] - \lVert \mathbb{E}[\boldsymbol{X}] \rVert _{2}^{2}
> \end{align} 
> $$
> 这也等价于随机向量 $\boldsymbol{X}$ 的协方差矩阵的迹。

我们可以写出这个梯度估计的方差：
$$
\operatorname{Var}[\hat{\boldsymbol{g}}_{t}^{b}\mid s_{t}]=\mathbb{E}\left[ \lVert \hat{\boldsymbol{g}}_{t}^{b} \rVert_{2}^{2} \mid s_{t} \right] -\lVert \mathbb{E}[\hat{\boldsymbol{g}}_{t}^{b}\mid s_{t}] \rVert _{2}^{2} 
$$
注意到，我们已经证明了引入基线不会改变梯度估计的期望，因此上式中的第二项与基线的选择无关。这意味着，最小化梯度估计的方差等价于最小化梯度估计的二阶矩。

于是我们可以得到如下关于基线的优化目标：
$$
\begin{align}
b^{*}(s_{t})&=\arg\min_{b}\mathbb{E}\left[ \lVert (G_{t}-b)\boldsymbol{u}_{t} \rVert _{2}^{2}\mid s_{t} \right]  \\
&=\arg\min_{b}\mathbb{E}[(G_{t}-b)^{2}\lVert \boldsymbol{u}_{t} \rVert _{2}^{2}\mid s_{t}]
\end{align} 
$$

> [!tip]
> 观察这个优化目标，可以发现这是一个加权最小二乘问题。我们希望找到一个基线 $b$，使得其尽可能接近实际获得的回报 $G_{t}$，而每个采样结果所对应的权重，恰好是该动作的对数概率梯度的模长的平方。

上述优化目标有解析解，对 $b$ 求导并令导数为零^[$b$ 不是随机变量，因此可以提出来]，可以得到
$$
\mathbb{E}\left[ -2(G_{t}-b)\lVert \boldsymbol{u}_{t} \rVert _{2}^{2} \mid s_{t}\right] =0 
$$
当 $\mathbb{E}[\lVert\boldsymbol{u}_{t}\rVert_{2}^{2}\mid s_{t}]>0$ 时，整理得到
$$
b^{*}(s_{t})=\dfrac{\mathbb{E}\left[ G_{t}\lVert \boldsymbol{u}_{t} \rVert ^{2}_{2}\mid s_{t} \right] }{\mathbb{E}\left[ \lVert \boldsymbol{u}_{t} \rVert _{2}^{2}\mid s_{t} \right] } 
$$
可以发现，最优基线是对当前状态下所有可能获得的回报，按照对应的对数概率梯度的模长平方进行加权平均得到的结果。

> [!note]- 最优基线的方差收益
> 我们使用 $\hat{\boldsymbol{g}}^{0}_{t}$ 表示原始梯度估计，使用 $\hat{\boldsymbol{g}}_{t}^{b}$ 表示使用基线的梯度估计。由于引入基线不会改变梯度估计的期望，因此根据方差的定义有：
> $$
> \begin{align}
> \operatorname{Var}[\hat{\boldsymbol{g}}_{t}^{b}\mid s_{t}] - \operatorname{Var}[\hat{\boldsymbol{g}}_{t}^{0}\mid s_{t}]&=\mathbb{E}\left[ ((G_{t}-b)^{2}-G_{t}^{2})\lVert \boldsymbol{u}_{t} \rVert _{2}^{2}\mid s_{t} \right] \\
> &=b^{2}\mathbb{E}\left[ \lVert \boldsymbol{u}_{t} \rVert _{2}^{2}\mid s_{t} \right] - 2b\mathbb{E}\left[ G_{t}\lVert \boldsymbol{u}_{t} \rVert _{2}^{2}\mid s_{t} \right]
> \end{align} 
> $$
> 这是一个关于 $b$ 的二次函数，我们可以求最值。当二次项系数大于零时，通过配方可以得到
> $$
> \operatorname{Var}[\hat{\boldsymbol{g}}_{t}^{b}\mid s_{t}]=\operatorname{Var}[\hat{\boldsymbol{g}}_{t}^{b^{*}}\mid s_{t}]+(b-b^{*})^{2}\mathbb{E}\left[ \lVert \boldsymbol{u}_{t} \rVert _{2}^{2} \mid s_{t}\right] 
> $$
> 其中 $b^{*}$ 就是前面推导得到的最优基线^[实际上通过这里的二次函数最值也可以求出来 $b^{*}$，就不展开写了]。因此，只要 $\lvert b-b^{*} \rvert<\lvert b^{*} \rvert$，就有
> $$
> \operatorname{Var}[\hat{\boldsymbol{g}}_{t}^{b}\mid s_{t}] < \operatorname{Var}[\hat{\boldsymbol{g}}_{t}^{0}\mid s_{t}] 
> $$

虽然我们已经得到了理论上的最优基线，但在实际训练过程中，估计这一基线需要额外考虑每个采样动作对应的策略网络参数梯度，增加了计算的复杂度。回到上一节的结论，原始的 REINFORCE 算法实际上始终选择了零作为基线。因此，我们并不需要精确地获得最优基线。只要能找到一个比零更加接近最优基线的参考值^[当然，我们希望尽可能地接近最优值]，就能够降低当前状态下单步梯度估计的方差。

如果我们暂时忽略不同动作之间的对数概率梯度模长的差异，认为在给定状态的情况下 $\lVert \boldsymbol{u}_{t} \rVert_{2}^{2}$ 近似为常数，那么最优基线可以近似为
$$
\begin{align}
b^{*}(s_{t})&=\dfrac{\mathbb{E}\left[ G_{t}\lVert \boldsymbol{u}_{t} \rVert _{2}^{2}\mid s_{t} \right] }{\mathbb{E}\left[ \lVert \boldsymbol{u}_{t} \rVert ^{2}_{2}\mid s_{t} \right] } \\
&\approx \mathbb{E}[G_{t}\mid s_{t}] \\
&=V^{\pi}(s_{t})
\end{align} 
$$
这一结果恰好对应了我们在 [[00_Inbox/强化学习/马尔科夫决策过程#状态价值函数|马尔科夫决策过程]] 中定义的**状态价值函数** (State Value Function)，即智能体从当前状态出发，遵循当前策略所能获得的期望回报。

> [!note]- 状态价值函数什么时候是最优基线？
> 我们前面做了一个简化，忽略了 $\lVert \boldsymbol{u}_{t} \rVert$ 的影响，发现最优基线可以近似为 $V^{\pi}(s_{t})$。那么我们到底和精确的最优基线差了多少？
>
> 利用协方差的定义，我们可以将最优基线进一步写为
> $$
> b^{*}(s_{t})=V^{\pi}(s_{t})+\dfrac{\operatorname{Cov}(G_{t},\lVert \boldsymbol{u}_{t} \rVert _{2}^{2}\mid s_{t})}{\mathbb{E}\left[ \lVert \boldsymbol{u}_{t} \rVert _{2}^{2} \mid s_{t}\right]} 
> $$
> 因此，当回报与对数概率梯度的模长平方在给定的状态下不相关时，状态价值函数恰好就是最优基线。*不过，这里讨论的是单个时间步的梯度估计，整条轨迹的梯度估计还需要额外考虑不同时间步之间的协方差*。

因此，在实际应用中，我们通常选择状态价值函数 $V^{\pi}(s_{t})$ 作为基线，并使用
$$
G_{t}-V^{\pi}(s_{t}) 
$$
作为评价当前动作表现的学习信号。

> [!info] 最小方差基线就是最好的基线吗？
> 在之前的推导中，我们以最小化梯度估计的方差为目标，得到了理论上的最优基线 $b^{*}$，并使用状态价值函数 $V^{\pi}(s_{t})$ 对其进行近似。然而，这里实际上存在两个值得进一步研究的问题。
> 1. **我们能否更加准确且高效地估计最优基线？**\
> 由于状态价值函数忽略了不同动作对应的梯度长度差异，因此即使能够精确地获得状态价值函数，也不一定能够得到最优的方差缩减效果。已有研究尝试直接学习最优基线，或通过近似梯度模长来降低其计算开销。这一问题在目前的大语言模型强化学习中仍然受到关注。^[Keane & Gao, Variance Reduction for Score Functions Using Optimal Baselines, 2022.] ^[Li et al., The Optimal Token Baseline: Variance Reduction for Long-Horizon LLM-RL, ICML 2026.]
> 2. **即使能够精确地获得最优基线，它是否一定能够带来最好的学习效果？**  
> 回顾之前得到的梯度方差表达式，如果我们分别选择两个基线
> $$
> b_{1}=b^{*}+\epsilon,\qquad b_{2}=b^{*}-\epsilon 
> $$
> 那么，在相同的状态和策略下，两者产生的梯度估计具有完全相同的期望和方差。然而，已有研究发现，这两个基线仍然可能产生截然不同的学习动态，甚至影响策略能否收敛到最优解。^[Chung et al., Beyond Variance Reduction: Understanding the True Impact of Baselines on Policy Optimization, ICML 2021.]  
> 实际上，基线的选择还会影响策略的探索行为以及参数更新的激进程度，这些性质无法仅通过梯度估计的方差来描述。^[Mei et al., The Role of Baselines in Policy Gradient Optimization, NeurIPS 2022.]  
> 因此，我们之前得到的**最优基线**仅仅是给定策略下，使单步梯度估计方差最小的基线。而强化学习最终关心的是经过一系列参数更新之后，策略能够获得多高的期望回报。
> 
> 至于从策略的学习效率与最终收益出发，如何定义和选择一个真正意义上的最优基线，还是一个有待解决的问题。

### 优势函数

当我们选择状态价值函数 $V^{\pi}(s_{t})$ 作为基线时，REINFORCE 在每个时间步所使用的学习信号变为了
$$
G_{t}-V^{\pi}(s_{t}) 
$$
其中，$G_{t}$ 是智能体实际获得的回报，而 $V^{\pi}(s_{t})$ 是智能体从当前状态出发，遵循当前策略所能获得的期望回报。这一差值描述了智能体实际获得的回报与做出决策之前的预期之间的差异。

然而，由于环境状态转移以及后续动作具有随机性，即使在相同状态下采取相同的动作，最终获得的回报仍然可能存在较大的差异。因此，一次采样所获得的回报不能准确反映当前动作对未来收益的贡献。

为了消除后续随机性对动作评价的影响，我们可以进一步考虑在给定当前状态 $s_{t}$ 和动作 $a_{t}$ 的情况下，上述学习信号的期望：
$$
\begin{align}
\mathbb{E}_{\pi}\left[ G_{t}-V^{\pi}(s_{t})\mid s_{t},a_{t} \right] &=\mathbb{E}_{\pi}\left[ G_{t}\mid s_{t},a_{t} \right] - V^{\pi}(s_{t})  \\
&=Q^{\pi}(s_{t},a_{t})-V^{\pi}(s_{t})
\end{align} 
$$
注意到，这里恰好出现了我们在马尔科夫决策过程中定义的两个价值函数。
- [[00_Inbox/强化学习/马尔科夫决策过程#状态价值函数|状态价值函数]] $V^{\pi}(s_{t})$ 描述在当前状态下直接遵循策略 $\pi$ 所能获得的期望回报。
- [[00_Inbox/强化学习/马尔科夫决策过程#动作价值函数|动作价值函数]] $Q^{\pi}(s_{t},a_{t})$ 描述了在当前状态下，选择某个特定动作，随后遵循策略 $\pi$ 所能获得的期望回报。

因此，两者之间的差值恰好反映了在确定当前采取的动作之后，智能体对未来回报的预期发生了多大的变化。我们将这一变化称为该动作的优势。

> [!definition|Definition] 优势函数 (Advantage Function)
> 对于给定策略 $\pi$，定义状态 $s$ 下选取动作 $a$ 的优势函数为
> $$
> A^{\pi}(s,a)=Q^{\pi}(s,a)-V^{\pi}(s) 
> $$
> 优势函数描述了在状态 $s$ 下，动作 $a$ 相对于当前策略平均表现的好坏。
> - 当 $A^{\pi}(s,a)> 0$ 时，采取该动作能够获得高于当前策略平均水平的期望回报。
> - 当 $A^{\pi}(s,a)<0$ 时，采取该动作所能获得的期望回报低于当前策略的平均水平。
> - 当 $A^{\pi}(s,a)=0$ 时，采取该动作所能获得的期望回报与当前策略的平均水平一致。

^bd9441

根据上述定义，我们可以将引入状态价值函数作为基线之后的学习信号进一步分解为
$$
\begin{align}
G_{t}-V^{\pi}(s_{t})&=Q^{\pi}(s_{t},a_{t})-V^{\pi}(s_{t})+G_{t}-Q^{\pi}(s_{t},a_{t}) \\
&=\underbrace{A^{\pi}(s_{t},a_{t})}_{\text{当前动作优势}}+\underbrace{G_{t}-Q^{\pi}(s_{t},a_{t})}_{\text{回报的随机波动}}
\end{align} 
$$
其中，根据 [[00_Inbox/强化学习/马尔科夫决策过程#动作价值函数|动作价值函数]] 的定义，第二项在给定状态和动作下的条件期望为零。因此，令 $\hat{A}_{t}=G_{t}-V^{\pi}(s_{t})$，有
$$
\mathbb{E}_{\pi}[\hat{A}_{t}\mid s_{t},a_{t}]=A^{\pi}(s_{t},a_{t}) 
$$
由此可以发现，当我们使用状态价值函数作为基线时，REINFORCE 实际上已经在利用蒙特卡洛方法对优势函数进行了无偏估计。

> [!tip] 优势函数的零期望性质
> 回顾状态价值函数与动作价值函数之间的关系：
> $$
> V^{\pi}(s)=\mathbb{E}_{a\sim \pi(\cdot\mid s)}[Q^{\pi}(s,a)] 
> $$
> 因此，对于任意给定的状态 $s$，有
> $$
> \begin{align}
> \mathbb{E}_{a\sim \pi(\cdot\mid s)}[A^{\pi}(s,a)]&=\mathbb{E}_{a\sim \pi(\cdot\mid s)}[Q^{\pi}(s,a)]-V^{\pi}(s) \\
> &=0
> \end{align} 
> $$
> 这一性质是符合直觉的，如果我们使用当前策略的平均水平作为评价标准，那么按照当前策略采样动作所能获得的平均优势自然为零。

回到式 $\ref{eq:8}$，令 $b(s_{t})=V^{\pi}(s_{t})$，可以得到
$$
\begin{align}
\nabla_{\theta}J(\theta)&=\mathbb{E}_{\tau \sim p_{\theta}}\left[ \sum_{t=0}^{T-1}\gamma^{t}(G_{t}-V^{\pi}(s_{t}))\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t}) \right]  \\
&=\mathbb{E}_{\tau \sim p_{\theta}}\left[ \sum_{t=0}^{T-1}\gamma^{t}\hat{A}_{t}\boldsymbol{u}_{t} \right]
\end{align} 
$$
在给定状态 $s_{t}$ 和动作 $a_{t}$ 的情况下，动作的对数概率梯度$\boldsymbol{u}_{t}$ 已经确定，因此有
$$
\begin{align}
\mathbb{E}_{\pi}[\hat{A}_{t}\boldsymbol{u}_{t}\mid s_{t},a_{t}]&=\mathbb{E}_{\pi}[\hat{A}_{t}\mid s_{t},a_{t}]\boldsymbol{u}_{t} \\
&=A^{\pi}(s_{t},a_{t})\boldsymbol{u}_{t}
\end{align} 
$$
利用全期望公式，进一步对状态和动作求期望，就可以得到使用优势函数表示的策略梯度公式：
$$
\nabla_{\theta}J(\theta)=\mathbb{E}_{\tau \sim p_{\theta}}\left[ \sum_{t=0}^{T-1}\gamma^{t}A^{\pi}(s_{t},a_{t})\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t}) \right] 
$$
从这个表达式中，我们可以更加直观地理解策略梯度的学习机制。对于具有正优势的动作，策略梯度提供鼓励选择该动作的更新信号；对于具有负优势的动作，策略梯度则提供了抑制该选择的更新信号。而优势的绝对值决定了这一信号的权重。

> [!note] 从单步决策到多步决策
> 回顾之前在 [[#从期望梯度到 Baseline]] 中得到的关于 logits 的期望梯度：
> $$
> \mathbb{E}[\hat{g}_{z_{k}}]=p_{k}(r_{k}-\overline{r}) 
> $$
> 对于多步决策问题，在给定状态 $s$ 的情况下，沿用之前的 Softmax 策略参数化方式，并暂时忽略外部的折扣系数，可以得到
> $$
> \begin{align}
> \mathbb{E}[\hat{g}_{z_{k}}\mid s]&=p_{k}(Q^{\pi}(s,a_{k})-V^{\pi}(s)) \\
> &=p_{k}A^{\pi}(s,a_{k})
> \end{align} 
> $$
> 可以发现，单步决策问题中的动作奖励 $r_{k}$ 和平均奖励 $\overline{r}$ 在多步决策问题中分别对应了动作价值函数 $Q^{\pi}(s,a_{k})$ 和状态价值函数 $V^{\pi}(s)$。
>
> **优势函数实际上就是单步决策问题中相对奖励 $r_{k}-\overline{r}$ 在多步决策问题中的自然推广。**

### REINFORCE with Baseline 算法

根据前面的推导，我们可以使用状态价值函数 $V^{\pi}(s_{t})$ 作为基线，并利用实际采样得到的回报构造优势函数的蒙特卡洛估计：
$$
\hat{A}_{t}=G_{t}-V^{\pi}(s_{t}) 
$$
其中，$G_{t}$ 可以通过与环境交互获得的奖励直接计算。然而，由于我们通常无法获得环境的状态转移概率，也无法枚举当前策略下所有可能产生的轨迹，因此难以直接计算状态价值函数 $V^{\pi}(s_{t})$。

#### 利用蒙特卡洛方法估计状态价值函数

回顾我们在 [[00_Inbox/强化学习/马尔科夫决策过程#蒙特卡洛方法|蒙特卡洛方法]] 中学习的内容，根据状态价值函数的定义，有
$$
V^{\pi}(s_{t})=\mathbb{E}_{\pi}[G_{t}\mid s_{t}] 
$$
因此，对于任意一个状态 $s$，我们可以通过多次访问该状态，并对每次访问之后获得的回报取平均，来估计该状态的价值：
$$
V^{\pi}(s)\approx\dfrac{1}{N(s)}\sum_{i=1}^{N(s)}G^{(i)}(s) 
$$
其中，$N(s)$ 表示状态 $s$ 被访问的次数，$G^{(i)}(s)$ 表示第 $i$ 次访问该状态之后获得的回报。

然而，当状态空间非常庞大或者连续时，智能体可能很难多次访问完全相同的状态。与之前在 [[00_Inbox/强化学习/DQN算法|DQN算法]] 中遇到的问题类似，我们可以使用函数近似的方法，通过一个参数为 $\omega$ 的神经网络 $V_{\omega}(s)$ 来拟合状态价值函数，称为**价值网络**(Value Network)。

现在的问题是，**我们应该如何利用实际采样得到的回报来训练价值网络？**

根据 [[00_Inbox/强化学习/马尔科夫决策过程#状态价值函数|状态价值函数]] 的定义，$V^{\pi}(s_{t})$ 是给定状态 $s_{t}$ 时回报的条件期望。回顾最优基线的推导，去掉梯度模长平方这一权重，均方误差的最优解恰好就是这个条件期望。
$$
V^{\pi}(s_{t})=\arg\min_{v}\mathbb{E}_{\pi}[(G_{t}-v)^{2}\mid s_{t}] 
$$
简单来说，直接将采样得到的回报 $G_{t}$ 作为监督学习的目标，通过最小化均方误差来训练价值网络。

对于使用当前策略 $\pi_{\theta}$ 采样得到的 $N$ 条完整轨迹，我们可以构造价值网络的损失函数：
$$
\mathcal{L}_{V}(\omega)=\dfrac{1}{2N}\sum_{i=1}^{N}\sum_{t=0}^{T_{i}-1}\left( G_{t}^{(i)}-V_{\omega}(s_{t}^{(i)}) \right) ^{2} \tag{9}
$$
通过梯度下降最小化上述损失函数，即可利用采样轨迹学习当前策略对应的状态价值函数。

#### 策略网络与价值网络的联合训练

在引入价值网络之后，我们可以使用 $V_{\omega}(s_{t})$ 近似真实的状态价值函数，从而得到优势函数的估计：
$$
\hat{A}_{t}=G_{t}-V_{\omega}(s_{t}) 
$$
将其代入之前得到的策略网络损失函数 $\ref{eq:7}$ 中可以得到：
$$
\mathcal{L}_{\pi}(\theta)=-\dfrac{1}{N}\sum_{i=1}^{N}\sum_{t=0}^{T_{i}-1}\gamma^{t}\hat{A}_{t}^{(i)}\log \pi_{\theta}(a_{t}^{(i)}\mid s_{t}^{(i)}) \tag{10}
$$
观察策略网络的损失函数 $\ref{eq:10}$ 与价值网络的损失函数 $\ref{eq:9}$，暂时忽略轨迹求和和样本平均，分别计算单个时间步对应的梯度：
$$
\begin{align}
-\nabla_{\theta}\mathcal{L}_{\pi,t}&=\gamma^{t}\underbrace{(G_{t}-V_{\omega}(s_{t}))}_{\hat{A}_{t}}\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t}) \\
-\nabla_{\omega}\mathcal{L}_{V,t}&=\underbrace{(G_{t}-V_{\omega}(s_{t}))}_{\hat{A}_{t}}\nabla_{\omega}V_{\omega}(s_{t})
\end{align} 
$$
这里出现了一个非常有意思的结果。尽管两个网络具有不同的学习目标，它们却可以利用完全相同的回报预测误差进行学习。
- 对于**价值网络**，这一差值描述了实际回报与预测回报之间的误差，指导网络修正对当前状态价值的估计。
- 对于**策略网络**，这一差值描述了实际回报相对于当前预期的好坏，指导网络调整当前动作的选择概率。

因此，智能体可以利用同一次环境交互的结果，同时学习应该如何做出决策，以及应该如何评价自己所处的状态。

> [!question]- 价值网络的估计误差是否会导致策略梯度产生偏差？
> 当价值网络尚未准确拟合价值函数时，有
> $$
> \begin{align}
> \mathbb{E}_{\pi}[\hat{A}_{t}\mid s_{t},a_{t}]&=Q^{\pi}(s_{t},a_{t})-V_{\omega}(s_{t}) \\
> &=A^{\pi}(s_{t},a_{t})+V^{\pi}(s_{t})-V_{\omega}(s_{t})
> \end{align} 
> $$
> 因此，当 $V_{\omega}(s_{t})\neq V^{\pi}(s_{t})$ 时， $\hat{A}_{t}$ 已经不再是优势函数的无偏估计。
>
> 然而，基于我们在 [[#引入基线]] 时的推导，只要价值函数在动作采样之前已经确定，其预测结果不依赖于当前采样动作，就仍然满足
> $$
> \mathbb{E}_{a_{t}\sim \pi_{\theta}(\cdot\mid s_{t})}[V_{\omega}(s_{t})\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t})]=\boldsymbol{0} 
> $$
> 因此，即使价值网络存在估计误差，策略梯度估计仍然能够保持无偏性。

^70e0f4

#### REINFORCE with Baseline

与之前使用 Reward-to-go 的 REINFORCE 算法相比，引入基线后，智能体仍然需要使用当前策略与环境交互，采样完整的轨迹并计算每个时间步对应的累积回报。

不同之处在于，现在我们需要额外维护一个价值网络 $V_{\omega}(s)$，并利用同一批采样数据分别更新策略网络与价值网络。

具体而言，对于每个时间步 $t$，首先利用当前的价值网络计算优势函数的估计：
$$
\hat{A}_{t}=G_{t}-V_{\omega}(s_{t}) 
$$
随后，将 $\hat{A}_{t}$ 作为策略网络的学习信号，同时将 $G_{t}$ 作为价值网络的监督学习信号，分别根据式 $\ref{eq:10}$ 和式 $\ref{eq:9}$ 构造损失函数，并通过梯度下降更新两个网络的参数。

完整的算法流程如下：

```pseudo
\begin{algorithm}
\caption{REINFORCE with Baseline}
\begin{algorithmic}
\Input 学习率 $\alpha_\theta,\alpha_\omega$，折扣因子 $\gamma$，采样轨迹数量 $N$
\Output 策略网络参数 $\theta$，价值网络参数 $\omega$

\State 初始化策略网络参数 $\theta$ 与价值网络参数 $\omega$

\While{未满足训练终止条件}
    \State 使用当前策略 $\pi_\theta$ 采样 $N$ 条完整轨迹 $\mathcal{D}$
    \State $\mathcal{L}_\pi \leftarrow 0,\quad \mathcal{L}_V \leftarrow 0$

    \For{每条轨迹 $\tau \in \mathcal{D}$}
        \State $G \leftarrow 0$
        \For{$t = T-1,T-2,\ldots,0$}
            \State $G \leftarrow r_t+\gamma G$
            \State $\hat{A}_t \leftarrow G-V_\omega(s_t)$
            \State $\mathcal{L}_\pi \leftarrow \mathcal{L}_\pi-\gamma^t\hat{A}_t\log\pi_\theta(a_t\mid s_t)$
            \State $\mathcal{L}_V \leftarrow \mathcal{L}_V+\frac{1}{2}(G-V_\omega(s_t))^2$
        \EndFor
    \EndFor

    \State $\mathcal{L}_\pi \leftarrow \frac{1}{N}\mathcal{L}_\pi$
    \State $\mathcal{L}_V \leftarrow \frac{1}{N}\mathcal{L}_V$
    \State $\theta \leftarrow \theta-\alpha_\theta\nabla_\theta\mathcal{L}_\pi$
    \State $\omega \leftarrow \omega-\alpha_\omega\nabla_\omega\mathcal{L}_V$
\EndWhile

\Return $\theta,\omega$
\end{algorithmic}
\end{algorithm}
```

> [!tip] 策略网络与价值网络之间的梯度传播
> 虽然策略网络的损失函数中包含了价值网络的输出，但是在更新策略网络时，我们只希望将优势估计 $\hat{A}_{t}$ 作为动作对数概率梯度的权重。因此，在实际实现中，通常需要将优势估计从计算图中分离，避免策略损失额外影响价值网络的训练。
>
> 以下 PyTorch 代码将 $N$ 条轨迹的有效时间步按相同顺序展平，各条轨迹的折扣权重 `discounts` 均从 $\gamma^{0}$ 开始。
>
> ```python
> advantages = returns - values
> policy_loss = -(discounts * advantages.detach() * log_probs).sum() / N
> value_loss = 0.5 * advantages.pow(2).sum() / N
> ```

## 算法分析

> [!summary] 从累积回报到优势函数
> 回顾整个 REINFORCE 算法的推导过程。我们最初利用整条轨迹的累积回报 $R(\tau)$ 来评价每一个动作，随后引入了 Reward-to-go、Baseline 以及 Advantage，不断改进策略梯度的估计方式。
>
> 对于任意一个时间步 $t$，我们可以将整条轨迹的累积回报分解为
> $$
> \begin{align}
> R(\tau)&=R_{<t}+\gamma^{t}G_{t} \\
> &=R_{<t}+\gamma^{t}V^{\pi}(s_{t})+\gamma^{t}(G_{t}-V^{\pi}(s_{t})) \\
> &=\underbrace{R_{<t}}_{\footnotesize\text{过去的奖励}}+\gamma^{t}\underbrace{V^{\pi}(s_{t})}_{\footnotesize\text{当前状态的价值}} +\gamma^{t}\underbrace{A^{\pi}(s_{t},a_{t})}_{\footnotesize\text{当前动作的优势}} +\gamma^{t}\underbrace{(G_{t}-Q^{\pi}(s_{t},a_{t}))}_{\footnotesize\text{回报的随机波动}}
> \end{align} 
> $$
> 其中，$R_{<t}=\sum_{k=0}^{t-1}\gamma^{k}r_{k}$ 表示当前动作发生之前已经获得的折扣奖励之和。
> - Reward-to-go：利用动作与奖励之间的时间因果关系，移除当前动作无法影响的历史奖励。
> - Baseline：以状态价值函数为基线，移除智能体在选择当前动作之前就已经能够预期的收益。
> - Advantage：给定状态和动作，对 $G_{t}-V^{\pi}(s_{t})$ 取条件期望，就得到该动作的优势。
>
> 根据前面的推导，过去的奖励、当前状态的价值以及回报的随机波动 $G_{t}-Q^{\pi}(s_{t},a_{t})$ 对当前动作的期望梯度贡献均为零。因此，对于任意时间步 $t$，都有
> $$
> \begin{align}
> \mathbb{E}[R(\tau)\boldsymbol{u}_{t}]&=\mathbb{E}[\gamma^{t}G_{t}\boldsymbol{u}_{t}] \\
> &=\mathbb{E}[\gamma^{t}(G_{t}-V^{\pi}(s_{t}))\boldsymbol{u}_{t}] \\
> &=\mathbb{E}[\gamma^{t}A^{\pi}(s_{t},a_{t})\boldsymbol{u}_{t}]
> \end{align} 
> $$
> 在整个过程中，我们始终没有改变最初的策略优化目标。**从累积回报到优势函数的推导，实际上就是逐步分离回报中对当前动作的期望梯度没有贡献的部分，从而更加准确地识别策略学习所需要的信号。**

在 REINFORCE with Baseline 中，我们用 $G_{t}-V_{\omega}(s_{t})$ 估计优势。即使价值网络能够准确地预测状态价值，优势估计中仍然存在来自环境以及后续动作选择的随机性。因此，REINFORCE 通常存在梯度估计方差较大的问题。

此外，由于需要计算完整的累积回报，智能体必须等待整条轨迹采样结束之后才能更新策略。而受 On-policy 性质的限制，每次策略更新之后，通常又需要重新与环境交互，进一步限制了算法的采样效率。

然而，在引入基线的过程中，我们实际上已经训练了一个能够预测未来回报的价值网络。那么，既然我们已经能够预测未来的回报，为什么还需要等待这些奖励实际发生之后，才能评价当前的动作？

这个问题将我们带回了之前学习过的 [[00_Inbox/强化学习/时序差分算法|时序差分]] 方法，并由此引出 [[00_Inbox/强化学习/Actor-Critic算法|Actor-Critic 算法]]。

[^1]: 在实际训练中，我们需要更新的是神经网络的参数 $\theta$。基于链式法则，有
	$$
	\nabla_{\theta}\mathcal{L}=\left( \dfrac{\partial \boldsymbol{z}}{\partial \theta} \right) ^{\top}\nabla_{\boldsymbol{z}}\mathcal{L} 
	$$
	其中，$\nabla_{\boldsymbol{z}}\mathcal{L}$ 描述损失函数对网络输出提供的梯度信号，而前面的雅可比矩阵则由具体的神经网络结构决定。因此，通过分析 logits 的梯度，我们可以暂时忽略具体的网络结构，直接观察不同学习方法向神经网络提供了什么样的训练信号。
