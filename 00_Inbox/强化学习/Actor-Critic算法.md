---
tags:
  - 强化学习
publish: true
date: 2026-12-23
slug: a0a6662713609690
---

# Actor-Critic 算法

在 [[00_Inbox/强化学习/REINFORCE算法#REINFORCE with Baseline 算法|REINFORCE with Baseline]] 算法中，我们已经训练了一个能够预测未来回报的价值网络，但仅仅将其作为基线，仍然需要等待整条轨迹采样结束才能评价当前动作。此外，实际采样得到的回报还会受到后续动作选择以及环境随机性的影响，导致梯度估计的方差较大。

一个自然的想法是，**既然价值网络能够预测未来的回报，我们能否利用这一预测提前评价当前动作？**

Actor-Critic (AC) 是一类将策略学习与价值估计相结合的强化学习方法。其中，Actor 负责学习策略并选择动作，Critic 负责估计价值，为 Actor 的策略更新提供评价信号。

## 从蒙特卡洛到时序差分

回顾之前在 [[00_Inbox/强化学习/REINFORCE算法#策略网络与价值网络的联合训练|REINFORCE with Baseline]] 中对优势函数的蒙特卡洛估计：
$$
\hat{A}_{t}^{\text{MC}}=G_{t}-V_{\omega}(s_{t})
$$
将回报 $G_{t}$ 展开一步可以得到
$$
\hat{A}_{t}^{\text{MC}}=r_{t}+\gamma G_{t+1}-V_{\omega}(s_{t})
$$
注意到，在智能体执行动作 $a_{t}$ 之后，我们就已经获得了即时奖励 $r_{t}$ 和下一状态 $s_{t+1}$，此时唯一未知的就是剩余回报 $G_{t+1}$。

而这恰好就是价值网络所预测的内容。因此，我们可以利用 $V_{\omega}(s_{t+1})$ 来估计 $G_{t+1}$，得到
$$
\hat{A}_{t}^{\text{TD}}=r_{t}+\gamma V_{\omega}(s_{t+1})-V_{\omega}(s_{t})\tag{1}
$$
这个值恰好就是 [[00_Inbox/强化学习/时序差分算法#时序差分|时序差分算法]] 中的**时序差分误差** (TD Error)，记为 $\delta_{t}$。

> [!tip]- 为什么可以使用状态价值函数来估计回报？
> 回顾 [[00_Inbox/强化学习/马尔科夫决策过程#状态价值函数|状态价值函数]] 的定义：
> $$
> V^{\pi}(s_{t})=\mathbb{E}_{\pi}[G_{t}\mid s_{t}]
> $$
> 状态价值函数描述了智能体从状态 $s_{t}$ 出发，遵循策略 $\pi$ 所能够获得的期望回报。
>
> 因此，当我们已经知道下一状态 $s_{t+1}$ 时，尽管无法确定之后实际获得的回报 $G_{t+1}$，却可以利用其条件期望对它进行估计：
> $$
> \mathbb{E}_{\pi}[G_{t+1}\mid s_{t+1}]=V^{\pi}(s_{t+1})\approx V_{\omega}(s_{t+1})
> $$
> 事实上，我们在 REINFORCE with Baseline 中训练价值网络的目的，正是让它具备这样的预测能力。

通过这种方式，智能体只需要与环境交互一步，就可以获得对当前动作的优势估计，并据此更新策略。

> [!tip] 直观理解
> - 在执行动作之前，采取当前策略时，我们对未来回报的预期为 $V_{\omega}(s_{t})$。
> - 在执行动作之后，我们获得了即时奖励 $r_{t}$，并根据新的状态重新估计采取当前策略可以得到的剩余回报，此时对原有回报的估计变为 $r_{t}+\gamma V_{\omega}(s_{t+1})$。
>
> 两者之差描述了执行这一步动作之后，观察到的结果相对于原先的预期发生了怎样的变化。也就是
> $$
> \delta_{t}=\underbrace{r_{t}+\gamma V_{\omega}(s_{t+1})}_{\small\text{动作执行后的估计}} - \underbrace{V_{\omega}(s_{t})}_{\small\text{动作执行前的估计}}
> $$
> 当 $\delta_{t}>0$ 时，结果好于预期；当 $\delta_{t}<0$ 时，结果差于预期。这与 [[00_Inbox/强化学习/REINFORCE算法#^bd9441|优势函数的性质]] 是一致的。

> [!note] 为什么 TD 误差可以用来估计优势函数？
> 首先，假设价值网络能够准确地表示当前策略对应的状态价值函数，即 $V_{\omega}=V^{\pi}$。此时，TD 误差为
> $$
> \delta_{t}=r_{t}+\gamma V^{\pi}(s_{t+1})-V^{\pi}(s_{t})
> $$
> 回顾 [[00_Inbox/强化学习/马尔科夫决策过程#贝尔曼期望方程|动作价值函数的贝尔曼期望方程]]：
> $$
> Q^{\pi}(s_{t},a_{t})=\mathbb{E}_{\pi}[r_{t}+\gamma V^{\pi}(s_{t+1})\mid s_{t},a_{t}]
> $$
> 因此，给定当前状态 $s_{t}$ 和动作 $a_{t}$，对 TD 误差取条件期望，可以得到
> $$
> \begin{align}
> \mathbb{E}_{\pi}[\delta_{t}\mid s_{t},a_{t}]&=\mathbb{E}_{\pi}[r_{t}+\gamma V^{\pi}(s_{t+1})\mid s_{t},a_{t}]-V^{\pi}(s_{t}) \\
> &=Q^{\pi}(s_{t},a_{t})-V^{\pi}(s_{t}) \\
> &=A^{\pi}(s_{t},a_{t})
> \end{align}
> $$
> 这意味着，当状态价值函数估计准确时，**TD 误差是优势函数的无偏估计。**
>
> *与蒙特卡洛估计类似，单次采样的 TD 误差仍然可能受到环境随机性的影响。即使一个动作具有正优势，某次执行该动作得到的 TD 误差也可能为负*。

> [!Question]- 价值网络的估计误差是否会导致策略梯度产生偏差？
> 在 [[00_Inbox/强化学习/REINFORCE算法#^70e0f4|REINFORCE with Baseline]] 中，我们曾经证明，即使价值网络无法准确地估计状态价值函数，只要基线与当前采样动作无关，就不会改变策略梯度的期望。 **那么，这一性质在 Actor-Critic 中是否仍然成立？**
>
> 假设价值网络的估计误差为
> $$
> \varepsilon(s)=V_{\omega}(s)-V^{\pi}(s)
> $$
> 将其代入 TD 误差，可以得到
> $$
> \begin{align}
> \delta_{t}&=r_{t}+\gamma V_{\omega}(s_{t+1})-V_{\omega}(s_{t}) \\
> &=r_{t}+\gamma V^{\pi}(s_{t+1})-V^{\pi}(s_{t})+\gamma\varepsilon(s_{t+1})-\varepsilon(s_{t})
> \end{align}
> $$
> 可以发现，此时价值网络的估计误差是通过两个不同的位置影响策略梯度。
> 1. **当前状态的估计误差 $\varepsilon(s_{t})$**  
> 与之前的基线完全相同，这一项与当前采样动作无关。根据 [[00_Inbox/强化学习/REINFORCE算法#^9558d8|对数概率梯度的零期望性质]]，有
> $$
> \mathbb{E}_{a_{t}\sim \pi_{\theta}(\cdot\mid s_{t})}[\varepsilon(s_{t})\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t})\mid s_{t}]=\boldsymbol{0}
> $$
> 因此，这一部分不会引入策略梯度偏差。
> 2. **下一状态的估计误差 $\varepsilon(s_{t+1})$**  
> 由于下一状态 $s_{t+1}$ 的分布与当前选择的动作 $a_{t}$ 有关，我们通常无法保证
> $$
> \mathbb{E}_{\pi}[\varepsilon(s_{t+1})\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t})\mid s_{t}]=\boldsymbol{0}
> $$
> 因此，这一部分可能引入策略梯度偏差。但是随着价值网络的逐渐准确，由价值估计引入的偏差也会相应减小。

^acb1a5

## Actor-Critic 算法

回顾 [[00_Inbox/强化学习/REINFORCE算法#策略网络与价值网络的联合训练|REINFORCE with Baseline]] 中策略网络与价值网络的更新方式，对于单个时间步，有
$$
\begin{align}
-\nabla_{\theta}\mathcal{L}_{\pi,t}&=\gamma^{t}\underbrace{(G_{t}-V_{\omega}(s_{t}))}_{\hat{A}_{t}^{\text{MC}}}\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t}) \\
-\nabla_{\omega}\mathcal{L}_{V,t}&=\underbrace{(G_{t}-V_{\omega}(s_{t}))}_{\hat{A}_{t}^{\text{MC}}}\nabla_{\omega}V_{\omega}(s_{t})
\end{align}
$$
在上一节中，我们利用式 $\ref{eq:1}$ 中的 TD 误差 $\hat{A}_{t}^{\text{TD}}$ 代替了蒙特卡洛方法得到的优势估计 $\hat{A}_{t}^{\text{MC}}$，使得策略网络可以在每一步交互之后进行更新。

既然我们已经得到了优势函数 $A^{\pi}(s_{t},a_{t})$ 的时序差分估计，那么我们是否可以直接将上述两个更新公式中的蒙特卡洛估计替换为时序差分估计？

答案是可以，我们替换之后可以得到
$$
\begin{align}
\theta&\leftarrow \theta+\alpha_{\theta}\gamma^{t}\delta_{t}\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t}) \\
\omega &\leftarrow \omega+\alpha_{\omega}\delta_{t}\nabla_{\omega}V_{\omega}(s_{t})
\end{align}\tag{2}
$$
其中 $\delta_{t}=r_{t}+\gamma V_{\omega}(s_{t+1})-V_{\omega}(s_{t})$。

此时，两个网络的更新都只需要一次与环境的交互 $(s_{t},a_{t},r_{t},s_{t+1})$ 即可完成。这就是最基本的单步 Actor-Critic 算法。

### 价值网络的学习目标

让我们进一步观察价值网络的更新公式 $\ref{eq:2}$，将其中的 TD 误差展开：
$$
\omega\leftarrow \omega+ \alpha_{\omega}\left( \underbrace{r_{t}+\gamma V_{\omega}(s_{t+1})}_{\text{学习目标}}-V_{\omega}(s_{t}) \right) \nabla_{\omega}V_{\omega}(s_{t})
$$
可以发现，价值网络仍然在利用预测误差修正自身对当前价值的估计。与 [[00_Inbox/强化学习/REINFORCE算法#利用蒙特卡洛方法估计状态价值函数|REINFORCE with Baseline]] 相比，其学习目标发生了变化：
$$
G_{t}=r_{t}+\gamma G_{t+1}\implies y_{t}=r_{t}+\gamma V_{\omega}(s_{t+1})
$$
我们将这一新的学习目标称为**时序差分目标** (TD Target)。

> [!definition|Definition] 时序差分目标
> 我们定义**时序差分目标** (TD Target) 为
> $$
> y_{t}=r_{t}+\gamma V_{\omega}(s_{t+1})
> $$
> 特别地，当 $s_{t+1}$ 为终止状态时，之后不再产生奖励，因此令 $V_{\omega}(s_{t+1})=0$。

将 [[00_Inbox/强化学习/REINFORCE算法#利用蒙特卡洛方法估计状态价值函数|价值网络的损失函数]] 中的目标 $G_{t}$ 替换为 TD Target，可以得到
$$
\mathcal{L}_{V,t}(\omega)=\dfrac{1}{2}(r_{t}+\gamma V_{\omega}(s_{t+1})-V_{\omega}(s_{t}))^{2}\tag{3}
$$
在更新价值网络时，将 TD Target 视为常量，对上述损失函数求梯度，有
$$
-\nabla_{\omega}\mathcal{L}_{V,t}=(r_{t}+\gamma V_{\omega}(s_{t+1})-V_{\omega}(s_{t}))\nabla_{\omega}V_{\omega}(s_{t})
$$

> [!info] 自举
> 注意到，此时价值网络的学习目标中包含了价值网络自身的预测结果。这种利用已有价值估计来更新其他价值估计的方法称为**自举** (Bootstrapping)。事实上，我们在 [[00_Inbox/强化学习/时序差分算法#Sarsa 算法|Sarsa]]、[[00_Inbox/强化学习/时序差分算法#Q-learning 算法|Q-learning]] 以及 [[00_Inbox/强化学习/DQN算法|DQN算法]] 中都采用了这种思想。

> [!note]- 为什么可以利用价值网络自身的预测结果来训练价值网络？
> 回顾 [[00_Inbox/强化学习/马尔科夫决策过程#贝尔曼期望方程|状态价值函数的贝尔曼期望方程]]：
> $$
> V^{\pi}(s_{t})=\mathbb{E}_{\pi}[r_{t}+\gamma V^{\pi}(s_{t+1})\mid s_{t}]
> $$
> 这意味着，当前状态的价值与下一状态的价值之间存在着一定的递推关系。
>
> 即使我们无法直接获取真实的状态价值，也可以利用实际观测到的奖励和已有的下一状态价值估计，构造一个新的学习目标，并据此修正当前状态的价值估计。
>
> 事实上，这与我们之前在 [[00_Inbox/强化学习/动态规划算法#策略评估|动态规划算法]] 中学习过的策略评估具有相同的思想：
> $$
> V_{k+1}(s)=\mathbb{E}_{\pi}[r_{t}+\gamma V_{k}(s_{t+1})\mid s_{t}=s]
> $$
> 动态规划利用已知的环境模型计算上述期望，而时序差分方法则通过与环境交互，对这一期望进行采样估计。

> [!tip] 价值网络的两种作用
> 重新观察 TD 误差：
> $$
> \delta_{t}=r_{t}+\gamma V_{\omega}(s_{t+1})-V_{\omega}(s_{t})
> $$
> 在 REINFORCE with Baseline 中，价值网络仅用于提供基线。而在 Actor-Critic 中，我们进一步利用了价值网络预测未来回报的能力。
> - $V_{\omega}(s_{t})$ 提供动作执行前的评价基准，用于衡量当前动作的相对表现。
> - $V_{\omega}(s_{t+1})$ 估计动作执行后的剩余回报，使得我们可以在一次交互之后完成对当前动作的评价。
>
> 这一变化使得策略网络和价值网络都可以进行在线更新。

### 损失函数与梯度传播

回顾式 $\ref{eq:2}$ 中两个网络的参数更新公式：
$$
\begin{align}
\theta&\leftarrow \theta+\alpha_{\theta}\gamma^{t}\delta_{t}\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t}) \\
\omega &\leftarrow \omega+\alpha_{\omega}\delta_{t}\nabla_{\omega}V_{\omega}(s_{t})
\end{align}
$$
对于单个时间步 $t$，我们可以分别构造策略网络和价值网络的损失函数：
$$
\begin{align}
\mathcal{L}_{\pi,t}(\theta)&=-\gamma^{t}\delta_{t}\log \pi_{\theta}(a_{t}\mid s_{t}) \\
\mathcal{L}_{V,t}(\omega)&=\dfrac{1}{2}(y_{t}-V_{\omega}(s_{t}))^{2}
\end{align}
$$
其中 $y_{t}=r_{t}+\gamma V_{\omega}(s_{t+1}),\quad \delta_{t}=y_{t}-V_{\omega}(s_{t})$。

需要注意的是，与 [[00_Inbox/强化学习/REINFORCE算法#利用蒙特卡洛方法估计状态价值函数|REINFORCE with Baseline]] 不同，此时价值网络的学习目标 $y_{t}$ 也依赖于价值网络自身的参数 $\omega$。因此，在利用自动微分机制计算梯度时，我们需要额外考虑这一部分的梯度传播。

> [!Question] 为什么要阻断 TD Target 的梯度传播？
> 将价值网络的损失函数 $\ref{eq:3}$ 展开：
> $$
> \mathcal{L}_{V,t}=\dfrac{1}{2}(r_{t}+\gamma V_{\omega}(s_{t+1})-V_{\omega}(s_{t}))^{2}
> $$
> 如果直接对 $\omega$ 求梯度，根据链式法则，可以得到
> $$
> \begin{align}
> -\nabla_{\omega}\mathcal{L}_{V,t}&=\delta_{t}(\nabla_{\omega}V_{\omega}(s_{t})-\gamma \nabla_{\omega}V_{\omega}(s_{t+1})) \\
> &=\underbrace{\delta_{t}\nabla_{\omega}V_{\omega}(s_{t})}_{\footnotesize\text{当前状态的价值估计}}-\underbrace{\gamma\delta_{t}\nabla_{\omega}V_{\omega}(s_{t+1})}_{\footnotesize\text{下一状态的价值估计}}
> \end{align}
> $$
> 可以发现，此时价值网络可以通过两种方式来减小预测误差：
> 1. 调整当前状态的价值估计，使其更加接近学习目标；
> 2. 调整下一状态的价值估计，使学习目标反过来接近当前预测。
>
> **那么，通过调整学习目标来减小预测误差，是否也能提高网络的预测准确性呢？**
>
> 回顾 [[00_Inbox/强化学习/REINFORCE算法#利用蒙特卡洛方法估计状态价值函数|REINFORCE with Baseline]] 中价值网络的训练过程。即使价值网络已经能够准确地预测状态价值，由于环境以及后续动作选择的随机性，实际采样得到的回报 $G_{t}$ 与预测值 $V_{\omega}(s_{t})$ 之间仍然可能存在误差。
>
> 这种误差来自回报自身的随机性，价值网络无法通过调整自身的参数来消除它。然而，在引入自举之后，学习目标 $y_{t}=r_{t}+\gamma V_{\omega}(s_{t+1})$ 也依赖于价值网络自身的参数。这意味着，价值网络可以通过调整下一状态的价值估计，减小学习目标本身的随机波动。
>
> 此时，即使价值网络已经准确学习到了真实的状态价值函数，继续最小化上述损失函数，仍然可能使得价值估计偏离正确的结果。
>
> > [!note]- 从均方误差的角度理解
> > 在 REINFORCE with Baseline 中，给定当前状态 $s_{t}$，有
> > $$
> > \mathbb{E}_{\pi}[(G_{t}-V_{\omega}(s_{t}))^{2}\mid s_{t}]=(V^{\pi}(s_{t})-V_{\omega}(s_{t}))^{2}+\operatorname{Var}_{\pi}(G_{t}\mid s_{t})
> > $$
> > 由于第二项与参数 $\omega$ 无关，因此最小化均方误差等价于最小化价值估计误差。将学习目标替换为 TD Target，进行相同的分解：
> > $$
> > \mathbb{E}_{\pi}[(y_{t}-V_{\omega}(s_{t}))^{2}\mid s_{t}]=(\mathbb{E}_{\pi}[y_{t}\mid s_{t}]-V_{\omega}(s_{t}))^{2}+\operatorname{Var}_{\pi}(y_{t}\mid s_{t})
> > $$
> > 此时，第二项 $\operatorname{Var}_{\pi}(r_{t}+\gamma V_{\omega}(s_{t+1})\mid s_{t})$ 同样依赖于参数 $\omega$。
> >
> > 即使 $V_{\omega}=V^{\pi}$，根据贝尔曼期望方程，第一项已经为零，但第二项对 $\omega$ 的梯度却未必为零。因此，**真实的状态价值函数未必是均方 TD 误差的最优解。**
>
> 因此，在每次更新时，我们将 TD Target 视为常量，仅对当前状态的价值预测求导：
> $$
> -\nabla_{\omega}\mathcal{L}_{V,t}=\delta_{t}\nabla_{\omega}V_{\omega}(s_{t})
> $$
> 这种忽略学习目标对参数依赖的梯度计算方法称为**半梯度方法** (Semi-gradient Method)。

为了更加准确地描述梯度的传播方式，我们引入**停止梯度算子** (Stop Gradient)，记为 $\operatorname{sg}(\cdot)$。该算子在前向传播时保持输入的数值不变，在反向传播时阻断梯度的传播。

利用这一算子，可以将两个网络的损失函数更加准确地写为
$$
\begin{align}
\mathcal{L}_{\pi,t}(\theta)&=-\gamma^{t}\operatorname{sg}(\delta_{t})\log \pi_{\theta}(a_{t}\mid s_{t}) \\
\mathcal{L}_{V,t}(\omega)&=\dfrac{1}{2}(\operatorname{sg}(y_{t})-V_{\omega}(s_{t}))^{2}
\end{align}\tag{4}
$$

> [!tip] 策略网络与价值网络之间的梯度传播
> 尽管两个网络都利用 TD 误差进行学习，但是二者需要阻断梯度的位置有所不同。
> - **策略网络**：将整个 TD 误差作为优势估计，仅用于对动作的对数概率梯度进行加权。
> - **价值网络**：将 TD Target 作为固定的学习目标，保留当前状态价值预测的梯度。
>
> 在 PyTorch 中，可以通过 `detach()` 方法实现停止梯度操作。
>
> ```python
> td_target = rewards + gamma * next_values.detach()
> td_error = td_target - values
>
> policy_loss = -(discounts * td_error.detach() * log_probs).mean()
> value_loss = 0.5 * td_error.pow(2).mean()
> ```
> 其中，`discounts` 表示各时间步对应的折扣权重 $\gamma^{t}$，终止状态对应的 `next_values` 已置为零。

### Actor-Critic 算法流程

在 [[00_Inbox/强化学习/REINFORCE算法#REINFORCE with Baseline|REINFORCE with Baseline]] 中，我们需要首先采样完整的轨迹，再按照时间逆序计算每个时间步对应的回报，最后更新两个网络的参数。

而在单步 Actor-Critic 算法中，每次与环境交互之后，我们就可以利用即时奖励和下一状态的价值估计构造 TD Target，进而计算 TD 误差，并根据式 $\ref{eq:4}$ 分别更新策略网络与价值网络。

完整的算法流程如下。

```pseudo
\begin{algorithm}
\caption{One-step Actor-Critic}
\begin{algorithmic}
\Input 学习率 $\alpha_\theta,\alpha_\omega$，折扣因子 $\gamma$
\Output 策略网络参数 $\theta$，价值网络参数 $\omega$

\State 初始化策略网络参数 $\theta$ 与价值网络参数 $\omega$

\While{未满足训练终止条件}
    \State 初始化环境，获得初始状态 $s_0$
    \State $t \leftarrow 0$

    \While{$s_t$ 不是终止状态}
        \State $a_t \sim \pi_\theta(\cdot\mid s_t)$
        \State 执行动作 $a_t$，获得奖励 $r_t$ 和下一状态 $s_{t+1}$

        \If{$s_{t+1}$ 为终止状态}
            \State $y_t \leftarrow r_t$
        \Else
            \State $y_t \leftarrow r_t+\gamma V_\omega(s_{t+1})$
        \EndIf

        \State $\delta_t \leftarrow y_t-V_\omega(s_t)$

        \State $\mathcal{L}_{\pi,t}\leftarrow-\gamma^t\operatorname{sg}(\delta_t)\log\pi_\theta(a_t\mid s_t)$
        \State $\mathcal{L}_{V,t}\leftarrow\frac{1}{2}(\operatorname{sg}(y_t)-V_\omega(s_t))^2$

        \State $\theta \leftarrow \theta-\alpha_\theta\nabla_\theta\mathcal{L}_{\pi,t}$
        \State $\omega \leftarrow \omega-\alpha_\omega\nabla_\omega\mathcal{L}_{V,t}$

        \State $t \leftarrow t+1$
    \EndWhile
\EndWhile

\Return $\theta,\omega$
\end{algorithmic}
\end{algorithm}
```

> [!note] Actor-Critic 是否必须在每一步交互之后更新参数？
> 引入自举之后，我们已经可以在每一步交互之后获得训练两个网络所需要的信号，但是这并不意味着必须立即更新网络参数。
>
> 在实际的深度强化学习中，为了提高计算效率以及降低单次采样带来的梯度波动，我们通常会收集多个时间步的交互数据，或者通过多个并行环境采样，再利用这些数据构造批量损失函数，统一更新网络参数。
>
> 即使采样得到的轨迹尚未结束，我们仍然可以利用采样片段末尾状态的价值估计来构造学习目标。这也是自举带来的一个重要优势。

## 算法分析

在本章的开始，我们指出了 [[00_Inbox/强化学习/REINFORCE算法#算法分析|REINFORCE 算法]] 存在的两个问题：
- 一方面，智能体需要等待整条轨迹采样结束才能更新策略。
- 另一方面，实际采样得到的回报容易受到后续交互过程中随机性的影响，导致梯度估计具有较大的方差。

通过引入自举，Actor-Critic 算法已经解决了第一个问题。那么，对于第二个问题，**利用价值函数来估计剩余回报，究竟能在多大程度上降低估计的方差？**

### 时序差分估计对于方差的影响

首先，假设价值网络能够准确地表示当前策略对应的状态价值函数，即 $V_{\omega}=V^{\pi}$。回顾 [[00_Inbox/强化学习/REINFORCE算法#REINFORCE with Baseline 算法|REINFORCE with Baseline]] 中对优势函数的蒙特卡洛估计，我们可以将其进一步分解为
$$
\begin{align}
\hat{A}_{t}^{\text{MC}}&=G_{t}-V^{\pi}(s_{t}) \\
&=r_{t}+\gamma G_{t+1}-V^{\pi}(s_{t}) \\
&=\underbrace{r_{t}+\gamma V^{\pi}(s_{t+1})-V^{\pi}(s_{t})}_{\footnotesize\text{TD 误差}} + \gamma\underbrace{(G_{t+1}-V^{\pi}(s_{t+1}))}_{\footnotesize\text{剩余回报的随机波动}}
\end{align}
$$
注意到，第一项恰好就是我们在 Actor-Critic 算法中得到的时序差分估计。因此，有
$$
\hat{A}_{t}^{\text{MC}}=\hat{A}_{t}^{\text{TD}}+\gamma(G_{t+1}-V^{\pi}(s_{t+1}))\tag{5}
$$
记一次与环境的交互为 $X_{t}=(s_{t},a_{t},r_{t},s_{t+1})$。给定 $X_{t}$ 后，时序差分估计 $\hat{A}_{t}^{\text{TD}}$ 已经确定，唯一尚未确定的部分就是剩余回报 $G_{t+1}$。

根据 [[00_Inbox/强化学习/马尔科夫决策过程#马尔科夫性质|马尔科夫性质]] 以及状态价值函数的定义，有
$$
\mathbb{E}_{\pi}[G_{t+1}\mid X_{t}]=\mathbb{E}_{\pi}[G_{t+1}\mid s_{t+1}]=V^{\pi}(s_{t+1})
$$
因此，对上述分解式 $\ref{eq:5}$ 两边同时取条件期望，可以得到
$$
\mathbb{E}_{\pi}[\hat{A}_{t}^{\text{MC}}\mid X_{t}]=\hat{A}_{t}^{\text{TD}}
$$
这意味着，时序差分估计恰好是给定一步环境交互后，蒙特卡洛估计的条件期望。

通过这种方式，我们保留了当前动作与环境交互所产生的随机性，同时消除了后续交互过程中随机性对优势估计的影响。

> [!tip] 直观理解
> 给定当前状态 $s_{t}$ 和动作 $a_{t}$，回报 $G_{t}$ 的随机性主要来自两个部分：
> - 执行当前动作时，环境产生的即时奖励 $r_{t}$ 和下一状态 $s_{t+1}$ 的随机性。
> - 到达下一状态之后，智能体后续的动作选择以及环境状态转移所产生的随机性。
>
> 蒙特卡洛估计保留了这两部分的随机性，而时序差分估计仅保留了第一部分。

> [!note] 时序差分估计能够降低多少方差？
> 这里要用到全方差公式，形式如下：
> $$
> \operatorname{Var}(X)=\operatorname{Var}(\mathbb{E}[X\mid Y]) + \mathbb{E}[\operatorname{Var}(X\mid Y)]
> $$
> 根据全方差公式，有
> $$
> \begin{align}
> &\operatorname{Var}_{\pi}(\hat{A}_{t}^{\text{MC}}\mid s_{t},a_{t}) \\
> =&\operatorname{Var}_{\pi}\left( \mathbb{E}_{\pi}[\hat{A}_{t}^{\text{MC}}\mid X_{t}] \mid s_{t},a_{t}\right) \\
> &\quad + \mathbb{E}_{\pi}\left[ \operatorname{Var}_{\pi}(\hat{A}_{t}^{\text{MC}}\mid X_{t})\mid s_{t},a_{t} \right]
> \end{align}
> $$
> 根据之前的推导，给定 $X_{t}$ 后，有
> $$
> \begin{align}
> \mathbb{E}_{\pi}[\hat{A}_{t}^{\text{MC}}\mid X_{t}]&=\hat{A}_{t}^{\text{TD}} \\
> \operatorname{Var}_{\pi}(\hat{A}_{t}^{\text{MC}}\mid X_{t})&=\operatorname{Var}_{\pi}(r_{t}+\gamma G_{t+1}-V^{\pi}(s_{t})\mid X_{t}) \\
> &=\gamma^{2}\operatorname{Var}_{\pi}(G_{t+1}\mid X_{t}) \\
> &=\gamma^{2}\operatorname{Var}_{\pi}(G_{t+1}\mid s_{t+1})
> \end{align}
> $$
> 将其代入全方差公式中，得到
> $$
> \begin{align}
> &\operatorname{Var}_{\pi}(\hat{A}_{t}^{\text{MC}}\mid s_{t},a_{t}) \\
> =&\operatorname{Var}_{\pi}(\hat{A}_{t}^{\text{TD}}\mid s_{t},a_{t}) \\
> &\quad + \gamma^{2} \mathbb{E}_{\pi}\left[ \operatorname{Var}_{\pi}(G_{t+1}\mid s_{t+1})\mid s_{t},a_{t} \right]
> \end{align}
> $$
> 由于方差具有非负性，因此
> $$
> \operatorname{Var}_{\pi}(\hat{A}_{t}^{\text{TD}}\mid s_{t},a_{t}) \leqslant \operatorname{Var}_{\pi}(\hat{A}_{t}^{\text{MC}}\mid s_{t},a_{t})
> $$

### 偏差与方差的权衡

在上述分析中，我们始终假设价值网络能够准确地表示真实的状态价值函数。然而，在实际训练过程中，价值网络本身也需要通过与环境交互进行学习。

那么，当价值网络存在估计误差时，引入自举又会带来怎样的影响？

让我们重新观察两种优势估计方式。
$$
\begin{align}
\hat{A}_{t}^{\text{MC}}&=r_{t}+\gamma G_{t+1}-V_{\omega}(s_{t}) \\
\hat{A}_{t}^{\text{TD}}&=r_{t}+\gamma V_{\omega}(s_{t+1})-V_{\omega}(s_{t})
\end{align}
$$
两者唯一的区别在于对剩余回报的估计方式。以真实的状态价值 $V^{\pi}(s_{t+1})$ 为参考，我们可以分别将这两项分解为
$$
\begin{align}
G_{t+1}&=V^{\pi}(s_{t+1})+\underbrace{(G_{t+1}-V^{\pi}(s_{t+1}))}_{\footnotesize\text{采样误差}} \\
V_{\omega}(s_{t+1})&=V^{\pi}(s_{t+1})+\underbrace{(V_{\omega}(s_{t+1})-V^{\pi}(s_{t+1}))}_{\footnotesize\text{价值估计误差}}
\end{align}
$$
可以发现，引入自举，实际上是利用价值网络的估计误差替代了剩余回报的采样误差。
- 对于蒙特卡洛估计，尽管单次采样得到的回报可能具有较大的波动，但给定下一状态，其采样误差的期望为零。
- 对于时序差分估计，我们消除了后续采样带来的随机波动，但价值网络的估计误差却可能具有系统性的偏差。

根据 [[#^acb1a5|之前的分析]]，由于下一状态的分布与当前动作有关，这一估计误差可能进一步导致策略梯度产生偏差。

因此，当价值网络足够准确时，我们通常可以通过引入较小的偏差，换取估计方差的显著降低。这就是强化学习中常见的**偏差与方差的权衡** (Bias-Variance Trade-off)。

> [!summary] 从 REINFORCE 到 Actor-Critic
> 回顾整个算法的推导过程，我们始终在尝试更加准确地评价当前动作对未来回报的影响。
> - [[00_Inbox/强化学习/REINFORCE算法#Reward-to-go|Reward-to-go]]：移除当前动作无法影响的历史奖励。
> - [[00_Inbox/强化学习/REINFORCE算法#引入基线|Baseline]]：移除执行当前动作之前就已经能够预期的收益。
> - Bootstrapping：利用价值网络对未来回报的预测，减少后续交互过程中随机性对当前动作评价的影响。
>
> 前两种方法在保持策略梯度期望不变的情况下改善了估计方式。而自举进一步使我们能够提前评价当前动作，代价是策略梯度估计的准确性开始依赖于价值网络的预测能力。

---

在蒙特卡洛方法中，我们需要采样完整的轨迹来计算回报。而在单步 Actor-Critic 算法中，我们仅采样一步就开始利用价值网络预测剩余回报。

实际上，这两种方法分别代表了两种极端的选择。那么，我们能否在两者之间取得折中，先与环境交互若干步，再利用价值网络预测剩余回报，从而更加灵活地权衡估计的偏差与方差？

这一问题将我们引向接下来的 [[00_Inbox/强化学习/GAE|广义优势估计]] 算法。
