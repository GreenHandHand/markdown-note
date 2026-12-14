---
tags:
  - 强化学习
---

# REINFORCE 算法

在强化学习中，[[00_Inbox/强化学习/时序差分算法#Q-learning 算法|Q-learning]]、[[00_Inbox/强化学习/DQN算法|DQN]] 等基于价值 (Value-based) 的方法通过学习状态或状态 - 动作的价值函数，评估不同动作能够带来的预期回报，并根据价值估计指导动作选择。这类方法将策略学习建立在价值函数之上：对于给定状态，智能体可以通过选择具有较高估计价值的动作来改善自身行为。

除了通过价值函数间接确定策略，我们还可以直接对策略进行参数化，学习一个从状态到动作的映射。例如，使用神经网络表示随机策略 $\pi_{\theta}(a\mid s)$，输入当前状态，输出各个动作的概率分布，再根据这个分布采样动作。这种直接学习策略的方法称为**基于策略 (Policy-based)** 的方法。它能够显式表示随机策略，也避免了在选择动作时必须对动作价值进行最大化搜索，对于连续或复杂动作空间具有重要意义。

当策略由参数 $\theta$ 决定时，我们希望通过调整这些参数，使智能体与环境交互后获得更高的期望累计回报。然而，策略的动作来自概率采样，奖励可能在若干步之后才出现，我们通常也没有已知的、可微的环境模型。因此，一个关键的问题是：**如何计算期望回报关于策略参数的梯度，从而直接优化策略？**

**策略梯度 (Policy Gradient)** 方法正是围绕这一问题建立的。它通过对参数化策略的期望回报求梯度，从而改善策略的更新方向。其中，REINFORCE 是最基础的蒙特卡洛策略梯度算法之一：它利用策略生成的轨迹及实际获得的奖励，构造策略梯度的采样估计，从而直接更新策略参数。

> [!note] 基于价值的方法与策略梯度方法
> - **基于价值的方法** (Value-based)：以 Q-learning、DQN 为代表，主要学习状态 - 动作价值函数 $Q(s,a)$，估计在某个状态下采取不同动作能够获得的预期回报。动作通常根据价值估计进行选择，例如使用 $\arg\max_{a}Q(s,a)$，并通过 $\epsilon-$greedy 等机制进行探索。策略的改善主要通过价值函数的更新间接实现。
> - **策略梯度方法** (Policy Gradient)：直接参数化策略 $\pi_{\theta}(a\mid s)$，使用梯度方法优化策略参数 $\theta$，使策略获得更高的期望累计回报。对于随机策略，模型输出动作的概率分布，并根据该分布采样动作，因此能够直接学习随机性的决策行为。

## 策略优化的目标

策略梯度方法直接优化参数化的策略。假设我们使用参数为 $\theta$ 的可微随机策略 $\pi_{\theta}$，其中 $\theta$ 是参数化模型的参数。对于给定状态 $s$，策略 $\pi_{\theta}(a\mid s)$ 描述智能体选择动作 $a$ 的概率。

> [!note]
> 这里最常见的方式是使用神经网络作为参数化策略：
> - 对于离散动作空间，可以利用神经网络输出各个动作的概率分布。对于给定状态 $s$，策略 $\pi_{\theta}(a\mid s)$ 描述智能体选择动作 $a$ 的概率。
> - 对于连续动作空间，可以通过神经网络参数化一个连续概率分布。$\pi_{\theta}(a\mid s)$ 通常表示概率密度，而非某个精确动作值的概率。

我们的目标是找到一组最优参数 $\theta^{*}$，使得策略在环境中能够获得尽可能高的期望累计回报。这里简单回顾累计回报的定义：

> [!definition|Definition] 累计折扣回报 (Discounted Return)
>  考虑智能体从初始状态 $s_{0}$ 开始与环境进行交互。每一步根据当前策略采样动作 $a_{t}$，环境执行动作后返回奖励 $r_{t}$，并转移到下一个状态 $s_{t+1}$。经过 $T$ 个时间步后，我们可以得到一条完整的轨迹 (trajectory)：
>  $$
> \tau=(s_{0},a_{0},r_{0},s_{1},a_{1},r_{1},\cdots,s_{T-1},a_{T-1},r_{T-1},s_{T})
> $$
> 对于这条轨迹，定义**折扣累计回报 (Discounted Return)** 为
> $$
> R(\tau)=\sum\limits_{t=0}^{T-1}\gamma^{t}r_{t}
> $$
> 其中 $\gamma \in[0,1]$ 是折扣因子，用于控制未来奖励在当前优化目标中的权重。当 $\gamma=1$ 时，累计回报就是整条轨迹上所有即时奖励之和。

由于策略通过概率分布采样动作，并且环境的状态转移也可能具有随机性，因此即使从相同的初始状态出发，多次执行同一策略也可能产生不同的轨迹和累计回报。为了衡量一个策略的整体表现，我们需要考虑它与环境交互时所有可能产生的轨迹，并计算这些轨迹上的期望累计回报。

> [!definition|Definition] 策略优化的目标
> 假设 $p_{\theta}(\tau)$ 表示策略 $\pi_{\theta}$ 产生轨迹 $\tau$ 的概率分布。由于轨迹中的动作由策略决定，而状态转移由环境决定，因此这一分布同时受到策略和环境动态的影响。我们可以将策略的优化目标定义为：
> $$
> J(\theta)=\mathbb{E}_{\tau \sim p_{\theta}}[R(\tau)]\tag{1}
> $$
> 其中 $\theta$ 是需要优化的策略参数，$p_{\theta}(\tau)$ 是当前策略与环境共同决定的轨迹概率分布，$R(\tau)$ 是轨迹 $\tau$ 的折扣累计回报，$J(\theta)$ 是策略在环境中能够获得的**期望累计回报**。
>
> 策略优化的目标可以定义为
> $$
> \theta^{*}=\arg\max_{\theta}J(\theta)
> $$

对于一个由神经网络参数化的策略，我们希望像普通深度学习任务一样通过计算目标函数关于参数的梯度来更新策略：
$$
\theta \leftarrow \theta + \alpha \nabla_{\theta}J(\theta)
$$
然而，式 (1) 中的期望是关于轨迹分布 $p_{\theta}(\tau)$ 计算的，而这个分布本身也依赖于需要优化的参数 $\theta$。当策略参数发生变化时，智能体选择动作的概率会改变，进而影响后续状态的访问概率以及能够获得的奖励。因此，**策略参数通过改变轨迹的概率分布，间接影响期望累计回报**。这引出了策略梯度需要解决的核心问题：**如何对一个采样分布本身依赖于参数 $\theta$ 的期望回报目标求梯度？**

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
观察这个表达式，可以发现策略参数 $\theta$ 通过轨迹概率分布 $p_{\theta}(\tau)$ 影响目标函数。对于一条已经确定的轨迹，累计回报 $R(\tau)$ 由轨迹中的奖励决定，不直接依赖策略参数。因此，对目标函数求梯度，可以得到
$$
\begin{align}
\nabla_{\theta}J(\theta)&=\nabla_{\theta}\int p_{\theta}(\tau)R(\tau)\text{d}\tau \\
&=\int \nabla_{\theta}p_{\theta}(\tau)R(\tau)\text{d}\tau
\end{align}
$$

> [!tip] 这里使用了积分号下求导（费曼积分法），假设满足交换求导与积分次序的条件。

在上式中，我们可以发现**策略通过改变不同轨迹发生的概率，影响整体的期望回报**。例如，如果一条轨迹能够获得较高的累计回报，那么提高这条轨迹的发生概率，就可能改善策略的整体表现。

但是上式中也出现了一个新的问题，我们需要计算整条轨迹的概率梯度 $\nabla_{\theta}p_{\theta}(\tau)$。但是，轨迹概率由多个时间步的动作选择和环境状态转移共同决定，在实际强化学习任务中，我们通常无法直接计算环境状态转移概率，更难对整个环境交互过程进行反向传播。

但是在强化学习中，我们拥有一种重要的能力：**虽然无法枚举所有轨迹，也不一定知道每条轨迹的概率，但我们可以使用当前策略与环境交互，采样得到轨迹。** 接下来我们将尝试将策略梯度进行改写，使得我们可以利用这个能力进行计算。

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

原本我们需要计算的是概率分布的梯度 $\nabla_{\theta}p_{\theta}(\tau)$ 的积分，通过前面的推导，我们将它转换为了一个期望，期望中的梯度项变成了 $\nabla_{\theta}\log p_{\theta}(\tau)$。

### 从轨迹概率到动作概率

通过 Log-derivative Trick，我们已经将策略梯度改写为
$$
\nabla_{\theta}J(\theta)=\mathbb{E}_{\tau \sim p_{\theta}}[R(\tau)\nabla_{\theta}\log p_{\theta}(\tau)]
$$
这一结果使我们能够利用蒙特卡洛采样估计策略梯度。然而，想要真正计算这个期望，还需要解决一个问题：**对于一条已经采样得到的轨迹，如何计算其中的 $\nabla_{\theta}\log p_{\theta}(\tau)$？**

回顾一条轨迹的生成过程。智能体从初始状态 $s_{0}$ 出发，根据策略 $\pi_{\theta}(a_{t}\mid s_{t})$ 采样动作，环境再根据状态转移概率 $P(s_{t+1}\mid s_{t},a_{t})$ 产生下一个状态。根据马尔可夫性质，整条轨迹的概率可以分解为
$$
p_{\theta}(\tau)=\rho_{0}(s_{0})\prod\limits_{t=0}^{T-1}\pi_{\theta}(a_{t}\mid s_{t})P(s_{t+1},r_{t}\mid s_{t},a_{t})
$$
对其取对数，得到
$$
\log p_{\theta}(\tau)=\log \rho_{0}(s_{0})+\sum\limits_{t=0}^{T-1}\log \pi_{\theta}(a_{t}\mid s_{t})+\sum\limits_{t=0}^{T-1}\log P(s_{t+1},r_{t}\mid s_{t},a_{t})
$$
在经典的强化学习问题中，我们假设初始状态分布 $\rho_{0}$ 、环境的状态转移和奖励机制 $P$ 不依赖于策略参数，只有策略 $\pi_{\theta}$ 显式依赖于参数 $\theta$。因此对轨迹的对数概率求梯度时，前两类与参数无关的项的梯度均为零：
$$
\nabla_{\theta}\log p_{\theta}(\tau)=\sum\limits_{t=0}^{T-1}\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t})
$$
这意味着，**整条轨迹的对数概率梯度，等于轨迹中每一步动作的对数概率梯度之和。** 由于 $\pi_{\theta}$ 是由神经网络等可微模型参数化的策略，因此我们可以直接利用自动微分工具计算 $\nabla_{\theta}\log p_{\theta}(\tau)$。

> [!tip] 推导完毕，我们现在可以利用轨迹中每一步动作的对数概率梯度之和，来估计策略梯度，从而更新策略了！

### 策略梯度公式

现在回顾整个推导过程。我们最初希望计算期望累计回报关于策略参数的梯度 $\nabla_{\theta}J(\theta)$，但是直接求导面临两个困难：
1. 期望涉及所有可能的轨迹的导数，无法直接枚举。
2. 轨迹概率同时包含策略和环境动态，无法直接求导。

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
\nabla_{\theta}J(\theta)=\mathbb{E}_{\tau \sim p_{\theta}}\left[R(\tau) \sum\limits_{t=0}^{T-1}\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t}) \right] 
$$
这就是最基本的策略梯度表达式。它表明，我们可以通过当前策略与环境交互，获得轨迹及其累计回报，再利用策略网络计算每一步所选动作的对数概率梯度，从而估计整个策略的优化方向。整个过程中，无需显式计算完整的轨迹概率，也无须知道环境的状态转移模型。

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
\hat{g}(\theta)=\dfrac{1}{N}\sum\limits_{i=1}^{N}R(\tau^{(i)})\sum\limits_{t=0}^{T_i-1}\nabla_{\theta}\log \pi_{\theta}(a_{t}^{(i)}\mid s_{t}^{(i)})\tag{3}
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
> 假设各分量的方差有限，对梯度的每个分量分别计算方差，可以得到
> $$
> \begin{align}
> D[\hat{g}(\theta)]&=D\left[ \dfrac{1}{N}\sum\limits_{i=1}^{N}g_{\theta}(\tau^{(i)}) \right]  \\
> &=\dfrac{1}{N^{2}}\sum\limits_{i=1}^{N}D[g_{\theta}(\tau^{(i)})] \\
> &=\dfrac{1}{N}D[g_{\theta}(\tau)]
> \end{align}
> $$
> 这意味着增加独立采样的轨迹数量可以减小梯度估计的方差，得到更加稳定的估计。

> [!tip] REINFORCE 算法属于 On-policy 算法
> REINFORCE 算法必须使用当前的策略进行采样。假设我们使用旧策略 $\pi_{\theta_{\text{old}}}$ 采样得到了一批轨迹，然后更新了策略参数，得到了新的策略 $\pi_{\theta}$。现在，我们希望继续利用这批旧轨迹计算新策略的梯度，这意味着我们实际估计的是 $\mathbb{E}_{\tau \sim p_{\theta_{\text{old}}}}[g_{\theta}(\tau)]$，由于两个轨迹分布通常是不同的（因为经过了更新），因此一般有
> $$
> \mathbb{E}_{\tau \sim p_{\theta_{\text{old}}}}[g_{\theta}(\tau)]\neq \nabla_{\theta}J(\theta)
> $$
> 这意味着直接重复使用旧策略采样的数据会使上述梯度估计产生偏差。因此，标准 REINFORCE 算法属于 on-policy 算法，每次更新策略之后，通常需要重新与环境交互，采集符合当前策略分布的数据。

### 策略梯度的直观理解

回顾式 $\ref{eq:3}$，我们已经得到了 REINFORCE 梯度，观察这个表达式，我们可以发现每个时间步对梯度的贡献都具有相同的结构：
$$
\underbrace{R(\tau)}_{\text{from environment}}\underbrace{\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t})}_{\text{from policy}}
$$
其中 $R(\tau)$ 由智能体与环境交互获得，描述这条轨迹最终取得的结果。$\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t})$ 由策略网络计算，描述改变策略参数对档期那动作选择概率的影响。

为了能更加直观地考察这个梯度的作用，我们对问题进行简化。考虑一个只需要进行一次决策的强化学习问题：

*智能体在固定状态 $s$ 下选择一个动作，环境根据动作返回一个奖励 $r$，随后交互结束。*

我们暂时排除状态转移、折扣因子以及不同时间步之间的影响，专注于研究策略本身的学习过程。于是，式 $\ref{eq:3}$ 可以写成
$$
\hat{g}(\theta)=r\nabla_{\theta}\log \pi_{\theta}(a\mid s)
$$

> [!tip] 这个简单化的问题实际上就是**多臂老虎机**。

#### 从监督学习的角度理解策略梯度



## Baseline 与 Advantage

## 算法分析
