---
tags:
  - 强化学习
---

# Actor-Critic 算法

在 [[00_Inbox/强化学习/REINFORCE算法#REINFORCE with Baseline 算法|REINFORCE with Baseline]] 算法中，我们已经训练了一个能够预测未来回报的价值网络，但仅仅将其作为基线，仍然需要等待整条轨迹采样结束才能评价当前动作。此外，实际采样得到的回报还会受到后续动作选择以及环境随机性的影响，导致梯度估计的方差较大。

一个自然的想法是，**既然价值网络能够预测未来的回报，我们能否利用这一预测提前评价当前动作？**

Actor-Critic (AC) 是一类将策略学习与价值估计相结合的强化学习方法。其中，Actor 负责学习策略并选择动作，Critic 负责估计价值，为 Actor 的策略更新提供评价信号。

## 从蒙特卡洛到时序差分

回顾之前在 [[00_Inbox/强化学习/REINFORCE算法#REINFORCE with Baseline 算法|REINFORCE with Baseline]] 中对优势函数的蒙特卡洛估计：
$$
\hat{A}_{t}^{\text{MC}}=G_{t}-V_{\omega}(s_{t})
$$
将回报 $G_{t}$ 展开一步可以得到
$$
\hat{A}_{t}^{\text{MC}}=r_{t}+\gamma G_{t+1}-V_{\omega}(s_{t})
$$
注意到，在智能体执行动作 $a_{t}$ 之后，我们就已经获得了即时奖励 $r_{t}$ 和下一状态 $s_{t+1}$，此时唯一未知的就是剩余回报 $G_{t+1}$。

二者恰好就是价值网络所预测的内容。因此，我们可以利用 $V_{\omega}(s_{t+1})$ 来估计 $G_{t+1}$，得到
$$
\hat{A}_{t}^{\text{TD}}=r_{t}+\gamma V_{\omega}(s_{t+1})-V_{\omega}(s_{t})\tag{1}
$$
这个值恰好就是 [[00_Inbox/强化学习/时序差分算法|时序差分算法]] 中的**时序差分误差** (TD Error)，记为 $\delta_{t}$。

> [!tip]- 为什么可以使用状态价值函数来估计回报？
> 回顾状态价值函数的定义：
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
> 当 $\delta_{t}>0$ 时，结果好于预期；当 $\delta_{t}<0$ 时，结果差于预期。这与[[00_Inbox/强化学习/REINFORCE算法#^bd9441|优势函数的性质]] 是一致的。

> [!note] 为什么 TD 误差可以用来估计优势函数？
> 首先，假设价值网络能够准确的表示当前策略对应的状态价值函数，即 $V_{\omega}=V^{\pi}$。此时，TD 误差为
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
> \mathbb{E}_{\pi}[\delta_{t}\mid s_{t},a_{t}]&=\mathbb{E}[r_{t}+\gamma V^{\pi}(s_{t+1})\mid s_{t},a_{t}]-V^{\pi}(s_{t}) \\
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
> 与之前的基线完全相同，这一项与当前采样动作无关。根据 [[00_Inbox/强化学习/REINFORCE算法#^9558d8|对数概率的零期望性质]]，有
> $$
>   \mathbb{E}_{a_{t}\sim \pi_{\theta}}[\varepsilon(s_{t})\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t})\mid s_{t}]=0
>   $$
> 因此，这一部分不会引入策略梯度偏差。
> 2. **下一状态的估计误差 $\varepsilon(s_{t+1})$**  
> 由于下一状态 $s_{t+1}$ 的分布与当前选择的动作 $a_{t}$ 有关，我们通常无法保证
> $$
>   \mathbb{E}_{\pi}[\varepsilon(s_{t+1})\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t})\mid s_{t}]=0
>   $$
> 因此，这一部分可能引入策略梯度偏差。但是随着价值网络的逐渐准确，由价值估计引入的偏差也会相应减小。

## Actor-Critic 算法

回顾 [[00_Inbox/强化学习/REINFORCE算法#REINFORCE with Baseline 算法|REINFORCE with Baseline]] 中策略网络与价值网络的更新方式，对于单个时间步，有
$$
\begin{align}
-\nabla_{\theta}\mathcal{L}_{\pi,t}&=\gamma^{t}\underbrace{(G_{t}-V_{\omega}(s_{t}))}_{\hat{A}_{t}^{\text{MC}}}\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t}) \\
-\nabla_{\omega}\mathcal{L}_{V,t}&=\underbrace{(G_{t}-V_{\omega}(s_{t}))}_{\hat{A}_{t}^{\text{MC}}}\nabla_{\omega}V_{\omega}(s_{t})
\end{align}
$$
在上一节中，我们利用 TD 误差 $\hat{A}_{t}^{\text{TD}}$ 代替了蒙特卡洛方法得到的优势估计 $\hat{A}^{\text{MC}}_{t}$，使得策略网络可以在每一步交互之后进行更新。

既然我们已经得到了优势函数 $A^{\pi}(s_{t},a-t)$ 的时序差分估计，那么我们是否可以直接将上述两个更新公式中的蒙特卡洛估计替换为时序差分估计？

答案是可以，我们替换之后可以得到
$$
\begin{align}
\theta&\leftarrow \theta+\alpha_{\theta}\gamma^{t}\delta_{t}\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t}) \\
\omega &\leftarrow \omega+\alpha_{\omega}\delta_{t}\nabla_{\omega}V_{\omega}(s_{t})
\end{align}\tag{3}
$$
其中 $\delta_{t}=r_{t}+\gamma V_{\omega}(s_{t+1})-V_{\omega}(s_{t})$。

此时，两个网络的更新都只需要一次与环境的交互 $(s_{t},a_{t},r_{t},s_{t+1})$ 即可完成。这就是最基本的单步 Actor-Critic 算法。

### 价值网络的学习目标

让我们进一步观察价值网络的更新公式 $\ref{eq:3}$，将其中的 TD 误差展开：
$$
\omega\leftarrow \omega+ \alpha_{\omega}\left( \underbrace{r_{t}+\gamma V_{\omega}(s_{t+1})}_{\text{学习目标}}-V_{\omega}(s_{t}) \right) \nabla_{\omega}V_{\omega}(s_{t})
$$
可以发现，价值网络仍然在利用预测误差修正自身对当前价值的估计。与 [[00_Inbox/强化学习/REINFORCE算法#REINFORCE with Baseline 算法|REINFORCE with Baseline]] 相比，其学习目标发生了变化：
$$
G_{t}=r_{t}+\gamma G_{t+1}\implies y_{t}=r_{t}+\gamma V_{\omega}(s_{t+1})
$$
我们将这一新的学习目标称为**时序差分目标** (TD Target)。

> [!definition|Definition] 时序差分目标
> 我们定义**时序差分目标** (TD Target) 为
> $$
> y_{t}=r_{t}+\gamma V_{\omega}(s_{t+1})
> $$
> 特别的，当 $s_{t+1}$ 为终止状态时，之后不再产生奖励，因此令 $V_{\omega}(s_{t+1})=0$。

将价值网络的损失函数中的目标 $G_{t}$ 替换为 TD Target，可以得到
$$
\mathcal{L}_{V,t}(\omega)=\dfrac{1}{2}(r_{t}+\gamma V_{\omega}(s_{t+1})-V_{\omega}(s_{t}))^{2}\tag{2}
$$
在更新价值网络时，将 TD Target 视为常量，对上述损失函数求梯度，有
$$
-\nabla_{\omega}\mathcal{L}_{V,t}=(r_{t}+\gamma V_{\omega}(s_{t+1})-V_{\omega}(s_{t}))\nabla_{\omega}V_{\omega}(s_{t})
$$

> [!info] 自举
> 注意到，此时价值网络的学习目标中包含了价值网络自身的预测结果。这种利用已有价值估计来更新其他价值估计的方法称为**自举** (Bootstrapping)。事实上，我们在 [[00_Inbox/强化学习/时序差分算法#Sarsa 算法|Sarsa]]、[[00_Inbox/强化学习/时序差分算法#Q-learning 算法|Q-learning]] 以及 [[00_Inbox/强化学习/DQN算法|DQN算法]] 都采用了这种思想。

> [!note]- 为什么可以利用价值网络自身的预测结果来训练价值网络？
> 回顾状态价值函数的贝尔曼期望方程：
> $$
> V^{\pi}(s_{t})=\mathbb{E}_{\pi}[r_{t}+\gamma V^{\pi}(s_{t+1})\mid s_{t}]
> $$
> zhe'yi
