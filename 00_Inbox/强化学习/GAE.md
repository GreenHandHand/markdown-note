---
tags:
  - 强化学习
aliases:
  - GAE
  - 广义优势估计
publish: true
date: 2026-12-30
slug: gae
---

# 广义优势估计

在 [[00_Inbox/强化学习/Actor-Critic算法|Actor-Critic算法]] 中，我们通过引入自举，利用价值网络对未来回报的预测代替实际采样得到的剩余回报，使得智能体可以在每一步交互之后更新策略，同时减少后续交互中随机性对优势估计的影响。然而，自举也使得策略梯度的估计开始受到价值网络预测误差的影响。当价值网络尚未充分训练时，过度依赖其预测结果可能会引入较大的偏差。

回顾之前学习过的两种优势估计方法，蒙特卡洛方法需要采样完整的轨迹，而单步时序差分方法仅采样一步就开始利用价值网络预测剩余回报。实际上，这两种方式代表了两种极端的选择。

那么，我们能否在两者之间取得折中，先与环境交互若干步，再利用价值网络预测剩余回报，从而更加灵活地权衡估计的偏差与方差？

**广义优势估计** (Generalized Advantage Estimation, GAE) 就是一种通过对不同采样步数的优势估计进行加权组合，从而调节估计偏差与方差的方法。

## 多步回报

回顾之前在 [[00_Inbox/强化学习/Actor-Critic算法#价值网络的学习目标|Actor-Critic算法]] 中构造时序差分目标的过程。我们将回报 $G_{t}$ 展开一步，保留实际获得的即时奖励 $r_{t}$，并利用价值网络预测剩余回报 $G_{t+1}$。
$$
y_{t}=r_{t}+\gamma V_{\omega}(s_{t+1})
$$
如果智能体与环境再交互一步，我们就能获得实际的奖励 $r_{t+1}$，此时只需要利用价值网络预测从状态 $s_{t+2}$ 开始的剩余回报。类似地，只要继续与环境交互，我们就可以不断推迟自举发生的位置。
$$
\begin{align}
G_{t}&=r_{t}+\gamma G_{t+1} \\
&=r_{t}+\gamma r_{t+1}+\gamma^{2}G_{t+2} \\
&=r_{t}+\gamma r_{t+1}+\gamma^{2}r_{t+2}+\gamma^{3}G_{t+3} \\
&\vdots \\
&=\sum_{k=0}^{n-1}\gamma^{k}r_{t+k}+\gamma^{n}G_{t+n}
\end{align}
$$
因此，当我们已经获得了前 $n$ 步的实际奖励时，就可以利用 $V_{\omega}(s_{t+n})$ 估计剩余回报 $G_{t+n}$，从而得到对 $G_{t}$ 的 $n$ 步估计。

> [!definition|Definition] $n$ 步回报 ($n$-step Return)
> 从时间步 $t$ 开始，智能体与环境交互 $n$ 步，并利用价值函数估计剩余回报，定义 $n$ 步回报为
> $$
> \hat{G}_{t}^{(n)}=\sum_{k=0}^{n-1}\gamma^{k}r_{t+k}+\gamma^{n}V_{\omega}(s_{t+n})\tag{1}
> $$
> 其中，$1\leqslant n\leqslant T-t$，$T$ 为轨迹的终止时刻，且 $V_{\omega}(s_{T})=0$。

随着采样步数 $n$ 的增加，我们将利用更多实际获得的奖励来估计回报。当 $n=1$ 时，我们仅保留第一步的实际奖励，得到的就是之前使用的[[00_Inbox/强化学习/Actor-Critic算法#从蒙特卡洛到时序差分|单步时序差分回报]]。而当 $n=T-t$ 时，智能体已经到达终止状态，此时不再需要利用价值网络预测剩余回报，得到的就是完整的[[00_Inbox/强化学习/REINFORCE算法#REINFORCE with Baseline|蒙特卡洛回报]]。
$$
\begin{align}
\hat{G}_{t}^{(1)}&=r_{t}+\gamma V_{\omega}(s_{t+1}) \\
\hat{G}_{t}^{(2)}&=r_{t}+\gamma r_{t+1}+\gamma^{2}V_{\omega}(s_{t+2}) \\
\hat{G}_{t}^{(3)}&=r_{t}+\gamma r_{t+1}+\gamma^{2}r_{t+2}+\gamma^{3}V_{\omega}(s_{t+3}) \\
&\vdots \\
\hat{G}_{t}^{(T-t)}&=r_{t}+\gamma r_{t+1}+\cdots+\gamma^{T-t-1}r_{T-1}=G_{t}
\end{align}
$$

> [!tip]- 回顾多步 Sarsa 算法
> 事实上，我们在之前的 [[00_Inbox/强化学习/时序差分算法#多步 Sarsa 算法|多步 Sarsa 算法]] 中已经使用过相同的思想。
>
> 在多步 Sarsa 算法中，我们同样先与环境交互 $n$ 步，再利用动作价值函数估计剩余回报，构造学习目标：
> $$
> y_{t}=\sum_{k=0}^{n-1}\gamma^{k}r_{t+k}+\gamma^{n}Q(s_{t+n},a_{t+n})
> $$
> 两者的主要区别在于自举时使用的价值函数。

### 多步优势估计

我们构造多步回报的最终目的是改进策略梯度中对优势函数的估计。根据 [[00_Inbox/强化学习/REINFORCE算法#优势函数|优势函数]] 的定义：
$$
A^{\pi}(s_{t},a_{t})=Q^{\pi}(s_{t},a_{t})-V^{\pi}(s_{t})
$$
我们需要知道在当前状态下执行某个动作所能获得的期望回报，也就是动作价值函数 $Q^{\pi}(s_{t},a_{t})$。

然而，由于采样步数的不同，我们现在可以得到多种形式的回报估计。为什么这些回报都可以用于估计同一个动作价值？

根据 [[00_Inbox/强化学习/马尔科夫决策过程#贝尔曼期望方程|贝尔曼期望方程]] 的递归展开，每展开一次贝尔曼期望方程，我们就多考虑一步奖励，并利用更远处的状态价值描述剩余的期望回报。无论展开多少次，等式左侧所描述的动作价值始终不变。
$$
\begin{align}
Q^{\pi}(s_{t},a_{t})&= \mathbb{E}_{\pi}[r_{t}+\gamma V^{\pi}(s_{t+1})\mid s_{t},a_{t}]\\
&=\mathbb{E}_{\pi}[r_{t}+\gamma r_{t+1}+\gamma^{2}V^{\pi}(s_{t+2})\mid s_{t},a_{t}] \\
&\vdots \\
&=\mathbb{E}_{\pi}\left[ \sum_{k=0}^{n-1}\gamma^{k}r_{t+k}+\gamma^{n}V^{\pi}(s_{t+n}) \mid s_{t},a_{t}\right] 
\end{align}
$$
对比式 $\ref{eq:1}$ 可以发现，当价值网络能够准确地预测状态价值时，无论在第几步进行自举，$n$ 步回报都是动作价值函数 $Q^{\pi}(s_{t},a_{t})$ 的无偏估计。

因此，我们可以沿用之前构造优势估计的方式，利用 $n$ 步回报估计动作价值函数，并减去当前状态的价值估计，从而得到 $n$ 步优势估计。
$$
\begin{align}
\hat{A}_{t}^{(n)}&=\hat{G}_{t}^{(n)}-V_{\omega}(s_{t}) \\
&=\sum_{k=0}^{n-1}\gamma^{k}r_{t+k}+\gamma^{n}V_{\omega}(s_{t+n})-V_{\omega}(s_{t})
\end{align}\tag{2}
$$

### 采样步数的选择

现在，对于同一个状态 $s_{t}$ 和动作 $a_{t}$，我们已经可以利用不同步数的回报来估计它的优势。那么，应该如何选择一个合适的采样步数 $n$？

根据之前在 [[00_Inbox/强化学习/Actor-Critic算法#偏差与方差的权衡|Actor-Critic算法]] 中的分析，自举实际上是利用价值网络的估计误差替代了剩余回报的采样误差。因此，改变自举发生的位置，也就改变了这两种误差对优势估计的影响。

当采样步数较小时，我们主要依赖价值网络对未来回报的预测，后续交互过程中产生的随机波动对当前优势估计的影响较小。然而，一旦价值网络的预测存在误差，这些误差也可能直接影响我们对当前动作的评价。

随着采样步数的增加，越来越多的实际奖励参与到回报的计算中，价值网络只需要预测更远处的剩余回报。当 $\gamma<1$ 且价值估计误差有界时，自举偏差的上界随采样步数 $n$ 按 $\gamma^n$ 衰减。与此同时，更多的实际奖励也会带来额外的采样波动。

这意味着，采样步数 $n$ 为我们提供了一种调节优势估计偏差与方差的方式。

> [!note]- 采样步数越多，自举偏差通常越小
> 假设价值网络的估计误差为 $\varepsilon(s)=V_{\omega}(s)-V^{\pi}(s)$，将其代入式 $\ref{eq:1}$，并利用之前得到的[[00_Inbox/强化学习/马尔科夫决策过程#贝尔曼期望方程|贝尔曼期望方程]] 的递归展开，有
> $$
> \begin{align}
> &\mathbb{E}_{\pi}[\hat{G}_{t}^{(n)}\mid s_{t},a_{t}] \\
> =&\mathbb{E}_{\pi}\left[ \sum_{k=0}^{n-1}\gamma^{k}r_{t+k}+\gamma^{n}V^{\pi}(s_{t+n})+\gamma^{n}\varepsilon(s_{t+n})\mid s_{t},a_{t} \right]  \\
> =&Q^{\pi}(s_{t},a_{t})+\gamma^{n}\mathbb{E}_{\pi}[\varepsilon(s_{t+n})\mid s_{t},a_{t}]
> \end{align}
> $$
> 因此，利用 $n$ 步回报估计动作价值函数时，自举引入的偏差等于自举位置的价值估计误差在给定 $s_t,a_t$ 下的条件期望乘以 $\gamma^n$。
>
> 假设价值网络的估计误差存在统一的上界，即对于任意状态 $s$，都有 $\lvert \varepsilon(s) \rvert\leqslant \varepsilon_{\text{max}}$，则
> $$
> \Big\lvert \mathbb{E}_{\pi}[\hat{G}_{t}^{(n)}\mid s_{t},a_{t}]-Q^{\pi}(s_{t},a_{t}) \Big\rvert \leqslant \gamma^{n}\varepsilon_{\text{max}}
> $$
> 可以发现，当 $\gamma<1$ 时，自举引入的偏差上界随着采样步数的增加呈现指数衰减。
>
> *需要注意，实际的偏差还取决于价值网络在不同状态下的预测误差，因此不一定随着 $n$ 的增加而单调减小。此外，在估计优势函数时，还存在当前状态的基线误差 $-\varepsilon(s_{t})$，这一项与采样步数无关。*

> [!note]- 采样步数越多，估计方差通常越大
> 沿用之前在 [[00_Inbox/强化学习/Actor-Critic算法#时序差分估计对于方差的影响|Actor-Critic算法]] 中的分析，假设 $V_{\omega}=V^{\pi}$，并约定轨迹终止后的奖励和状态价值均为零。
>
> 记从时间步 $t$ 开始，连续 $n$ 步与环境交互所获得的信息为
> $$
> X_{t}^{(n)}=(s_{t},a_{t},r_{t},\cdots,s_{t+n-1},a_{t+n-1},r_{t+n-1},s_{t+n})
> $$
> 与之前单步时序差分估计的推导类似，给定前 $n$ 步的交互信息，蒙特卡洛优势估计的条件期望恰好就是 $n$ 步优势估计：
> $$
> \mathbb{E}_{\pi}[\hat{A}_{t}^{\text{MC}}\mid X_{t}^{(n)}]=\hat{A}_{t}^{(n)}
> $$
> 由于前 $n+1$ 步的交互信息包含了前 $n$ 步的全部信息，根据全期望公式，有
> $$
> \begin{align}
> \mathbb{E}_{\pi}[\hat{A}_{t}^{(n+1)}\mid X_{t}^{(n)}]&=\mathbb{E}_{\pi}\left[ \mathbb{E}_{\pi}[\hat{A}_{t}^{\text{MC}}\mid X_{t}^{(n+1)}]\mid X_{t}^{(n)} \right]  \\
> &=\hat{A}_{t}^{(n)}
> \end{align}
> $$
> 进一步利用全方差公式，可以得到
> $$
> \begin{align}
> &\operatorname{Var}_{\pi}(\hat{A}_{t}^{(n+1)}\mid s_{t},a_{t}) \\
> =&\operatorname{Var}_{\pi}(\hat{A}_{t}^{(n)}\mid s_{t},a_{t})+\mathbb{E}_{\pi}\left[ \operatorname{Var}_{\pi}(\hat{A}_{t}^{(n+1)}\mid X_{t}^{(n)})\mid s_{t},a_{t} \right] 
> \end{align}
> $$
> 由于方差具有非负性，因此
> $$
> \operatorname{Var}_{\pi}(\hat{A}_{t}^{(n)}\mid s_{t},a_{t})\leqslant\operatorname{Var}_{\pi}(\hat{A}_{t}^{(n+1)}\mid s_{t},a_{t})
> $$
> 这意味着，当价值函数估计准确时，随着采样步数的增加，优势估计的方差单调不减。

然而，在实际训练过程中，我们很难事先确定一个合适的采样步数。价值网络的预测能力会随着训练不断变化，环境本身的随机性也会影响不同步数优势估计的准确程度。

另一方面，对于一条已经采样完成的轨迹，我们实际上拥有计算各种不同步数优势估计所需的全部信息。

**既然不同步数的优势估计各有优劣，我们是否可以将它们组合起来，共同评价当前动作？**

## 广义优势估计

对于同一条采样轨迹上的某个时间步 $t$，我们可以分别在之后的各个时间步进行自举，从而得到一系列对当前动作优势的估计
$$
\hat{A}_{t}^{(1)},\hat{A}_{t}^{(2)},\cdots,\hat{A}_{t}^{(T-t)}
$$
这些优势估计描述的都是当前动作相对于当前策略平均表现的好坏，区别在于它们利用了多少实际获得的奖励，以及在什么位置开始依赖价值网络的预测。

因此，一种自然的想法是对这些优势估计进行加权平均。当我们为较短步数的优势估计分配更多权重时，最终结果将会更加依赖价值网络的预测。而当我们为较长步数的优势估计分配更多权重时，实际采样得到的奖励将会发挥更大的作用。

然而，如果为每一种采样步数分别设置一个权重，那么随着轨迹长度的增加，我们需要确定的参数也会越来越多。我们希望能够通过一种简单的方式控制这些权重的分配。

### 指数加权

让我们重新考虑选择采样步数的过程。

当智能体与环境交互一步之后，我们可以直接利用当前获得的信息进行自举，也可以继续与环境交互，利用更多实际获得的奖励来估计回报。每当我们决定继续交互一步，便会再次面临相同的选择。

我们可以将这一过程应用于权重的分配。假设初始的总权重为 1，每经过一个时间步，就将剩余权重中的一部分分配给当前步数的优势估计，并将其余部分留给更长步数的优势估计。

为此，引入参数 $\lambda \in[0,1]$，每次将剩余权重的 $1-\lambda$ 分配给当前步数的优势估计，保留比例为 $\lambda$ 的权重继续向后分配。当智能体到达终止状态时，将所有剩余权重分配给完整的蒙特卡洛优势估计。

记从当前时间步到轨迹终止所剩余的步数为 $N=T-t$，则不同步数的优势估计所获得的权重依次为
$$
\begin{align}
w_{1}&=1-\lambda \\
w_{2}&=\lambda(1-\lambda) \\
w_{3}&=\lambda^{2}(1-\lambda) \\
&\vdots \\
w_{N-1}&=\lambda^{N-2}(1-\lambda) \\
w_{N}&=\lambda^{N-1}
\end{align}
$$
利用上述权重对不同步数的优势估计进行加权平均，就得到了**广义优势估计**。

> [!definition|Definition] 广义优势估计 (Generalized Advantage Estimation, GAE)
> 给定一条终止于时间步 $T$ 的完整采样轨迹，记 $N=T-t$，广义优势估计定义为
> $$
> \hat{A}_{t}^{\text{GAE}(\gamma,\lambda)}=(1-\lambda)\sum_{n=1}^{N-1}\lambda^{n-1}\hat{A}_{t}^{(n)}+\lambda^{N-1}\hat{A}_{t}^{(N)}\tag{3}
> $$
> 其中 $\lambda \in[0,1]$ 用于控制不同采样步数的优势估计在加权组合中所占的比例。

可以发现，我们只需要调整一个参数 $\lambda$，就可以控制整个权重分布。当 $\lambda$ 较小时，大部分权重会在较早的时间步被分配出去，而当 $\lambda$ 较大时，更多的权重会被保留给较长步数的优势估计。

> [!note]- 为什么最后一项的权重需要单独处理？
> 假设我们不考虑轨迹的终止，将权重分配的过程无限地进行下去。当 $0\leqslant\lambda <1$ 时，第 $n$ 步优势估计所获得的权重为 $w_{n}=(1-\lambda)\lambda^{n-1}$，所有权重之和恰好为 1。
>
> 然而，对于一条有限的采样轨迹，当智能体到达终止状态之后，即使继续增加采样步数，也不会再获得新的奖励。因此，所有满足 $n\geqslant N$ 的优势估计都等于蒙特卡洛优势估计。
>
> 将这些相同的优势估计合并，就可以得到
> $$
> \begin{align}
> w_{N}&=\sum_{n=N}^{\infty}(1-\lambda)\lambda^{n-1} \\
> &=(1-\lambda)\lambda^{N-1}\sum_{k=0}^{\infty}\lambda^{k} \\
> &=\lambda^{N-1}
> \end{align}
> $$
> 因此，最后一项实际上承接了所有尚未分配的权重。当 $\lambda=1$ 时，全部权重都分配给最后一项。

### 多步优势估计与 TD 误差

虽然我们已经得到了广义优势估计的定义，但仅仅从加权平均的形式出发，还很难直观地理解它究竟是如何利用轨迹中的交互信息的。

注意到，对于同一条轨迹上的两种优势估计，采样步数较长的优势估计包含了采样步数较短的优势估计所使用的全部实际奖励。随着采样步数的增加，我们始终在已有信息的基础上，利用新获得的交互信息重新估计剩余回报。

那么，**每多与环境交互一步，新获得的信息究竟会如何改变我们对当前动作的评价？**

考虑 $n$ 步优势估计与 $n+1$ 步优势估计。在计算 $n$ 步优势估计时，我们利用 $V_{\omega}(s_{t+n})$ 预测从时间步 $t+n$ 开始的剩余回报。当智能体再与环境交互一步之后，我们获得了实际的即时奖励 $r_{t+n}$ 和下一状态 $s_{t+n+1}$，此时对同一段剩余回报的估计就变成了 $r_{t+n}+\gamma V_{\omega}(s_{t+n+1})$。

由于两种优势估计共享前 $n$ 步的实际奖励以及相同的基线，因此，两者之间的差异完全来自对这段剩余回报的重新估计。根据式 $\ref{eq:2}$，对于 $n$ 步和 $n+1$ 步优势估计，分别有
$$
\begin{align}
\hat{A}_{t}^{(n)}&=\sum_{k=0}^{n-1}\gamma^{k}r_{t+k}+\gamma^{n}V_{\omega}(s_{t+n})-V_{\omega}(s_{t}) \\
\hat{A}_{t}^{(n+1)}&=\sum_{k=0}^{n-1}\gamma^{k}r_{t+k} + \gamma^{n}r_{t+n}+\gamma^{n+1}V_{\omega}(s_{t+n+1})-V_{\omega}(s_{t})
\end{align}
$$
将两式相减，可以得到
$$
\begin{align}
\hat{A}_{t}^{(n+1)}-\hat{A}_{t}^{(n)}&=\gamma^{n}(r_{t+n}+\gamma V_{\omega}(s_{t+n+1})-V_{\omega}(s_{t+n})) \\
&=\gamma^{n}\delta_{t+n}
\end{align}
$$
可以发现，前后两次预测的差值恰好就是我们之前在 [[00_Inbox/强化学习/Actor-Critic算法#从蒙特卡洛到时序差分|Actor-Critic 算法]] 中定义的 TD 误差。由于这一修正发生在距离当前动作 $n$ 个时间步之后，因此，它对当前优势估计的影响还需要乘以相应的折扣系数 $\gamma^{n}$。

由此，我们得到了不同步数优势估计之间的递推关系
$$
\hat{A}_{t}^{(n+1)}=\hat{A}_{t}^{(n)}+\gamma^{n}\delta_{t+n}\tag{4}
$$
**每多与环境交互一步，我们就可以利用新获得的 TD 误差，对之前的优势估计进行一次修正。**

> [!tip] 如何理解这一修正过程？
> 在计算 $n$ 步优势估计时，我们利用 $V_{\omega}(s_{t+n})$ 预测从时间步 $t+n$ 开始的剩余回报。
>
> 当智能体与环境再交互一步之后，我们获得了即时奖励 $r_{t+n}$ 和下一状态 $s_{t+n+1}$，此时对同一段剩余回报的估计变为
> $$
> r_{t+n}+\gamma V_{\omega}(s_{t+n+1})
> $$
> 根据 [[00_Inbox/强化学习/Actor-Critic算法#从蒙特卡洛到时序差分|TD 误差的定义]]，前后两次估计的差值恰好就是 $\delta_{t+n}$。
>
> 由于这一修正发生在距离当前动作 $n$ 个时间步之后，因此它对当前优势估计的影响还需要乘以相应的折扣系数 $\gamma^{n}$。

回顾单步优势估计 $\hat{A}_{t}^{(1)}=\delta_{t}$，利用式 $\ref{eq:4}$ 递归展开，可以发现，任意步数的优势估计都可以表示为从当前时间步开始的一系列 TD 误差的折扣和。
$$
\begin{align}
\hat{A}_{t}^{(1)}&=\delta_{t} \\
\hat{A}_{t}^{(2)}&=\delta_{t}+\gamma\delta_{t+1} \\
\hat{A}_{t}^{(3)}&=\delta_{t}+\gamma\delta_{t+1}+\gamma^{2}\delta_{t+2} \\
&\vdots \\
\hat{A}_{t}^{(n)}&=\sum_{k=0}^{n-1}\gamma^{k}\delta_{t+k}
\end{align}\tag{5}
$$
特别地，当我们利用整条轨迹中剩余的所有交互信息进行修正时，就得到了之前在 [[00_Inbox/强化学习/REINFORCE算法#REINFORCE with Baseline|REINFORCE with Baseline]] 中使用的蒙特卡洛优势估计。
$$
\hat{A}_{t}^{\text{MC}}=G_{t}-V_{\omega}(s_{t})=\sum_{k=0}^{T-t-1}\gamma^{k}\delta_{t+k}
$$

> [!note]- 这一等式是否要求价值网络能够准确地预测状态价值？
> 上述推导没有使用 $V_{\omega}=V^{\pi}$ 这一假设。只要在计算各个时间步的 TD 误差时使用同一个固定的价值函数，中间状态的价值估计就会在求和的过程中相互抵消。
>
> 将式 $\ref{eq:5}$ 中的 TD 误差展开，有
> $$
> \begin{align}
> \sum_{k=0}^{n-1}\gamma^{k}\delta_{t+k}&=\sum_{k=0}^{n-1}\gamma^{k}(r_{t+k}+\gamma V_{\omega}(s_{t+k+1})-V_{\omega}(s_{t+k})) \\
> &=\sum_{k=0}^{n-1}\gamma^{k}r_{t+k}+\sum_{k=1}^{n}\gamma^{k}V_{\omega}(s_{t+k})-\sum_{k=0}^{n-1}\gamma^{k}V_{\omega}(s_{t+k}) \\
> &=\sum_{k=0}^{n-1}\gamma^{k}r_{t+k}+\gamma^{n}V_{\omega}(s_{t+n})-V_{\omega}(s_{t}) \\
> &=\hat{A}_{t}^{(n)}
> \end{align}
> $$
> 可以发现，最终的结果仅保留了当前状态与自举位置的价值估计。当自举位置为终止状态时，由于 $V_{\omega}(s_{T})=0$，最终就只剩下了实际获得的回报与当前状态的基线。

### 广义优势估计的等价表示

现在，让我们重新考虑对不同步数优势估计进行加权平均的过程。

根据式 $\ref{eq:5}$，当前时间步的 TD 误差 $\delta_{t}$ 参与了所有步数的优势估计，而下一个时间步的 TD 误差 $\delta_{t+1}$ 仅参与了两步以上的优势估计。随着时间步的增加，包含相应 TD 误差的优势估计也越来越少。

因此，当我们对不同步数的优势估计进行加权平均时，每一个 TD 误差最终获得的权重，就取决于包含该 TD 误差的优势估计所占的总权重。

回顾之前指数加权的构造过程。我们在每一个时间步都保留了比例为 $\lambda$ 的权重，用于之后更长步数的优势估计。经过 $k$ 次权重分配之后，剩余的权重恰好为 $\lambda^{k}$，而这些权重所对应的优势估计，恰好都包含了时间步 $t+k$ 的 TD 误差。

这意味着，除了原本的折扣系数 $\gamma^{k}$ 之外，$\delta_{t+k}$ 还会额外获得一个权重 $\lambda^{k}$。

由此，我们得到了广义优势估计的另一种等价表示。

> [!definition|Definition] 广义优势估计的 TD 误差表示
> 广义优势估计可以表示为当前及未来时间步 TD 误差的指数加权和。
> $$
> \hat{A}_{t}^{\text{GAE}(\gamma,\lambda)}=\sum_{k=0}^{T-t-1}(\gamma\lambda)^{k}\delta_{t+k}\tag{6}
> $$
> 其中，$\delta_{t}=r_{t}+\gamma V_{\omega}(s_{t+1})-V_{\omega}(s_{t})$ 为时间步 $t$ 的 TD 误差。

> [!note]- 从不同步数优势估计的加权组合推导 TD 误差表示
> 为了更一般地描述这个过程，首先考虑任意一组满足 $w_{n}\geqslant 0$ 且 $\sum_{n=1}^{N}w_{n}=1$ 的权重。
>
> 将式 $\ref{eq:5}$ 代入不同步数优势估计的加权组合，并交换求和顺序，有
> $$
> \begin{align}
> \hat{A}_{t}&=\sum_{n=1}^{N}w_{n}\hat{A}_{t}^{(n)} \\
> &=\sum_{n=1}^{N}w_{n}\sum_{k=0}^{n-1}\gamma^{k}\delta_{t+k} \\
> &=\sum_{k=0}^{N-1}\left( \sum_{n=k+1}^{N}w_{n} \right) \gamma^{k}\delta_{t+k}
> \end{align}
> $$
> 由于 $\delta_{t+k}$ 仅包含在采样步数大于 $k$ 的优势估计中，因此，交换求和顺序之后，内层求和的范围从 $k+1$ 到 $N$。
>
> 记 $h_{k}=\sum_{n=k+1}^{N}w_{n}$，则任意不同步数的优势估计的加权组合都可以表示为
> $$
> \hat{A}_{t}=\sum_{k=0}^{N-1}h_{k}\gamma^{k}\delta_{t+k}
> $$
> 其中，$1=h_{0}\geqslant h_{1}\geqslant \cdots \geqslant h_{N-1} \geqslant 0$。
>
> 对于 GAE，根据式 $\ref{eq:3}$ 中定义的权重，利用等比数列求和公式，可以得到
> $$
> \begin{align}
> h_{k}&=\sum_{n=k+1}^{N-1}(1-\lambda)\lambda^{n-1}+\lambda^{N-1} \\
> &=(\lambda^{k}-\lambda^{N-1})+\lambda^{N-1} \\
> &=\lambda^{k}
> \end{align}
> $$
> 将其代回，就得到了
> $$
> \hat{A}_{t}^{\text{GAE}(\gamma,\lambda)}=\sum_{k=0}^{N-1}(\gamma\lambda)^{k}\delta_{t+k}
> $$

> [!tip]- 从 TD 误差的角度理解固定步数的优势估计
> 当我们仅使用 $n$ 步优势估计时，相当于令 $w_{n}=1$，其余权重为 $0$。此时
> $$
> h_{k}=\begin{cases}
> 1, & k<n \\ 0,  & k\geqslant n
> \end{cases}
> $$
> 因此，固定步数的优势估计会在某个时间步之后直接截断所有的 TD 误差，而 GAE 则通过指数衰减的方式逐步减小后续 TD 误差的影响。

至此，我们可以从两个不同的角度理解广义优势估计。

> [!summary] 广义优势估计的两种等价表示
> - 从**多步回报**的角度来看，GAE 对不同自举位置的优势估计进行加权平均，通过调整不同步数的权重，控制优势估计对实际采样与价值网络预测的依赖程度。
> - 从**TD 误差**的角度来看，GAE 以单步时序差分估计为基础，利用后续交互产生的 TD 误差不断修正对当前动作的评价，并通过指数衰减控制这些修正的影响程度。

### 参数 $\lambda$ 的作用

回顾我们最初引入多步回报的目的。单步时序差分估计过于依赖价值网络的预测，而蒙特卡洛估计又容易受到后续交互中随机性的影响。通过调整采样步数 $n$，我们可以在这两种估计方式之间取得折中。

在广义优势估计中，参数 $\lambda$ 发挥着与采样步数 $n$ 类似的作用。根据之前得到的两种等价表示，增大 $\lambda$ 意味着为较长步数的优势估计分配更多权重，同时也意味着允许距离当前时刻更远的 TD 误差对当前动作的评价产生更大的影响。

特别地，对于一条完整的采样轨迹，在式 $\ref{eq:6}$ 中分别令 $\lambda=0$ 和 $\lambda=1$，可以得到
$$
\begin{align}
\hat{A}_{t}^{\text{GAE}(\gamma,0)}&=\delta_{t} \\
&=r_{t}+\gamma V_{\omega}(s_{t+1})-V_{\omega}(s_{t}) \\
&=\hat{A}_{t}^{\text{TD}} \\[1em]
\hat{A}_{t}^{\text{GAE}(\gamma,1)}&=\sum_{k=0}^{T-t-1}\gamma^{k}\delta_{t+k} \\
&=G_{t}-V_{\omega}(s_{t}) \\
&=\hat{A}_{t}^{\text{MC}}
\end{align}
$$
可以发现，当 $\lambda=0$ 时，GAE 退化为之前在 Actor-Critic 中使用的单步时序差分估计。而当 $\lambda=1$ 时，GAE 恰好就是 REINFORCE with Baseline 中使用的蒙特卡洛估计。

结合之前在 [[#采样步数的选择]] 中的分析，我们就可以理解 $\lambda$ 是如何影响优势估计的偏差与方差的。
- 当 $\lambda$ 较小时，优势估计更加依赖价值网络的预测，通常具有较小的方差，但也更容易受到价值网络预测误差的影响。
- 当 $\lambda$ 较大时，优势估计可以更多地依赖实际采样得到的奖励，通常能够减小自举引入的偏差，但也可能引入更大的采样方差。

因此，通过调整 $\lambda$，我们可以在单步时序差分估计与蒙特卡洛估计之间进行连续的过渡，从而更加灵活地权衡优势估计的偏差与方差。

> [!Question]- 如果价值网络已经完全准确，还需要增加 $\lambda$ 吗？
> 假设价值网络能够准确预测状态价值，即 $V_{\omega}=V^{\pi}$。根据之前的分析，此时不同步数的优势估计都是优势函数的无偏估计，而随着采样步数的增加，优势估计的方差单调不减。
>
> 从 TD 误差的角度来看，由于价值函数已经准确地预测了未来的期望回报，因此，后续实际发生的交互结果与之前预测之间的差异，在期望意义下恰好为零。根据贝尔曼期望方程，对于任意 $k\geqslant 1$，有
> $$
> \begin{align}
> &\mathbb{E}_{\pi}[\delta_{t+k}\mid s_{t},a_{t}] \\
> &=\mathbb{E}_{\pi}[\mathbb{E}_{\pi}[\delta_{t+k}\mid s_{t+k}]\mid s_{t},a_{t}] \\
> &=\mathbb{E}_{\pi}\left[ \mathbb{E}_{\pi}[r_{t+k}+\gamma V^{\pi}(s_{t+k+1})\mid s_{t+k}]-V^{\pi}(s_{t+k})\mid s_{t},a_{t} \right]  \\
> &=0
> \end{align}
> $$
> 这意味着，继续利用未来的 TD 误差进行修正，并不会改变当前优势估计的期望，却可能引入额外的随机波动。
>
> 因此，在价值函数完全准确的理想情况下，仅从优势估计的偏差和方差来看，选择 $\lambda=0$ 就已经足够了。实际训练中，我们需要利用更多的交互信息，主要是因为价值网络的预测仍然存在偏差。

> [!Question] 既然有了折扣因子 $\gamma$，为什么还需要 $\lambda$？
> 观察 GAE 的表达式 $\ref{eq:6}$，可以发现 $\gamma$ 与 $\lambda$ 以乘积的形式共同决定了未来 TD 误差的衰减程度。那么，我们是否可以直接减小 $\gamma$ 来达到相同的效果？
>
> 回顾折扣回报的定义，$\gamma$ 决定了未来奖励在当前回报中的重要程度。改变 $\gamma$ 会直接改变我们所关心的回报，进而改变对应的价值函数和优势函数，甚至可能改变最优策略。
>
> 而当我们减小 $\lambda$ 时，虽然未来实际获得的奖励对当前优势估计的直接影响有所减弱，但与此同时，我们也更加依赖价值网络对这些未来收益的预测。
>
> 特别地，即使令 $\lambda=0$，我们仍然可以通过 $V_{\omega}(s_{t+1})$ 考虑当前动作对长期收益的影响。只要价值网络能够准确地预测这些收益，我们就可以得到无偏的优势估计。
>
> 因此，$\gamma$ 决定了我们希望智能体在多大程度上重视未来的收益，而 $\lambda$ 决定了我们在估计这些收益时，在多大程度上依赖实际采样与价值网络的预测。

## GAE 的算法实现

到目前为止，我们已经知道如何利用广义优势估计来评价当前动作。在实际训练过程中，我们通常会利用策略网络与环境进行交互，采集一段轨迹，然后计算轨迹上每一个时间步的优势估计，并据此更新策略网络。

然而，根据广义优势估计的定义，计算任意一个时间步的优势都需要考虑之后所有时间步的 TD 误差。如果直接按照定义逐个计算，那么对于一条长度为 $T$ 的轨迹，我们需要重复计算大量相同的内容，整个过程的时间复杂度为 $\mathcal{O}(T^{2})$。

注意到，相邻两个时间步的优势估计共享了几乎所有后续的交互信息。我们能否利用这一性质，在一次遍历中计算出整条轨迹的优势估计？

### 广义优势估计的递推计算

为了简化表示，接下来我们将 $\hat{A}_{t}^{\text{GAE}(\gamma,\lambda)}$ 简记为 $\hat{A}_{t}$。

回顾式 $\ref{eq:6}$，将当前时间步的 TD 误差单独提取出来，可以发现剩余部分恰好就是下一时间步的优势估计乘以 $\gamma\lambda$。
$$
\begin{align}
\hat{A}_{t}&=\sum_{k=0}^{T-t-1}(\gamma\lambda)^{k}\delta_{t+k} \\
&=\delta_{t}+\sum_{k=1}^{T-t-1}(\gamma\lambda)^{k}\delta_{t+k} \\
&=\delta_{t}+\gamma\lambda \sum_{k=0}^{T-t-2}(\gamma\lambda)^{k}\delta_{t+1+k} \\
&=\delta_{t}+\gamma\lambda \hat{A}_{t+1}
\end{align}
$$
因此，只要我们已经计算出了下一时间步的优势估计，就可以结合当前的 TD 误差，直接得到当前时间步的优势估计。

> [!definition|Definition] 广义优势估计的递推公式
> $$
> \begin{align}
> \delta_{t}&=r_{t}+\gamma V_{\omega}(s_{t+1})-V_{\omega}(s_{t}) \\
> \hat{A}_{t}&=\delta_{t}+\gamma\lambda \hat{A}_{t+1}
> \end{align}\tag{7}
> $$
> 对于一条完整的采样轨迹，令 $V_{\omega}(s_{T})=0$，并初始化 $\hat{A}_{T}=0$。

与之前计算 [[00_Inbox/强化学习/REINFORCE算法#REINFORCE 算法流程|Reward-to-go]] 的过程类似，我们可以从轨迹的最后一个时间步开始，按照时间顺序反向遍历整条轨迹。每个时间步只需要进行一次常数时间的计算，因此计算整条轨迹优势估计的时间复杂度降低到了 $\mathcal{O}(T)$。

### 价值网络的学习目标

回顾之前在 [[00_Inbox/强化学习/Actor-Critic算法|Actor-Critic算法]] 中得到的策略网络与价值网络的更新公式，将其中的单步优势估计 $\delta_{t}$ 替换为广义优势估计 $\hat{A}_{t}$，可以得到
$$
\begin{align}
\theta&\leftarrow\theta+\alpha_{\theta}\gamma^{t}\hat{A}_{t}\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t}) \\
\omega&\leftarrow \omega+\alpha_{\omega}\hat{A}_{t}\nabla_{\omega}V_{\omega}(s_{t})
\end{align}\tag{8}
$$
让我们进一步观察价值网络的更新公式。根据式 $\ref{eq:3}$，将其中的广义优势估计展开，并利用 $\sum_{n=1}^{N}w_{n}=1$，有
$$
\begin{align}
\omega&\leftarrow \omega+\alpha_{\omega}\left( \sum_{n=1}^{N}w_{n}\hat{A}_{t}^{(n)} \right) \nabla_{\omega}V_{\omega}(s_{t}) \\
	&=\omega+\alpha_{\omega}\left( \sum_{n=1}^{N}w_{n}\left( \hat{G}_{t}^{(n)}-V_{\omega}(s_{t}) \right)  \right)\nabla_{\omega}V_{\omega}(s_{t}) \\
	&=\omega+\alpha_{\omega}\left( \underbrace{\sum_{n=1}^{N}w_{n}\hat{G}_{t}^{(n)}}_{\text{学习目标}}-V_{\omega}(s_{t}) \right) \nabla_{\omega}V_{\omega}(s_{t})
\end{align}
$$
可以发现，随着我们将单步优势估计替换为不同步数优势估计的加权平均，价值网络的学习目标也由单步目标变为了不同步数回报的加权平均。我们将这一新的学习目标称为 **λ-return**。

> [!definition|Definition] λ-return
> 对于一条完整的采样轨迹，记 $N=T-t$，定义 λ-return 为
> $$
> \begin{align}
> \hat{G}_{t}^{\lambda}&=\sum_{n=1}^{N}w_{n}\hat{G}_{t}^{(n)} \\
> &=(1-\lambda)\sum_{n=1}^{N-1}\lambda^{n-1}\hat{G}_{t}^{(n)}+\lambda^{N-1}G_{t}
> \end{align}\tag{9}
> $$

在实际计算过程中，由于 $\hat{A}_{t}=\hat{G}_{t}^{\lambda}-V_{\omega}(s_{t})$，因此只需要将之前计算得到的广义优势估计加上对应的状态价值预测，就可以直接得到价值网络的学习目标：
$$
\hat{G}_{t}^{\lambda}=\hat{A}_{t}+V_{\omega}(s_{t})
$$

> [!note] λ-return 的递推形式
> 与广义优势估计类似，λ-return 同样具有递推形式。根据之前得到的 GAE 递推公式，利用 $\hat{A}_{t}=\hat{G}_{t}^{\lambda}-V_{\omega}(s_{t})$，有
> $$
> \begin{align}
> \hat{G}_{t}^{\lambda}&=\hat{A}_{t}+V_{\omega}(s_{t}) \\
> &=\delta_{t}+\gamma\lambda \hat{A}_{t+1}+V_{\omega}(s_{t}) \\
> &=r_{t}+\gamma V_{\omega}(s_{t+1})+\gamma\lambda \left( \hat{G}_{t+1}^{\lambda}-V_{\omega}(s_{t+1}) \right)  \\
> &=r_{t}+\gamma \left[ (1-\lambda)V_{\omega}(s_{t+1})+\lambda \hat{G}_{t+1}^{\lambda} \right] 
> \end{align}
> $$
> 回顾之前构造多步回报的过程。当智能体获得即时奖励 $r_{t}$ 并到达下一状态 $s_{t+1}$ 时，我们需要决定如何估计剩余回报 $G_{t+1}$。我们既可以直接利用价值网络进行预测，也可以继续与环境交互，利用之后实际获得的奖励进行估计。
>
> 观察上面的表达式可以发现，λ-return 实际上是在每一个时间步都对这两种估计进行了一次加权平均。
> - 当 $\lambda=0$ 时，我们完全采用价值网络的预测，此时得到的就是单步时序差分目标。
> - 当 $\lambda=1$ 时，上式退化为 $\hat{G}_{t}^{\lambda}=r_{t}+\gamma \hat{G}_{t+1}^{\lambda}$，恰好就是之前计算蒙特卡洛回报时使用的递推关系。
>
> 这也从另一个角度解释了指数权重的来源。**距离当前时刻越远的交互信息，需要经过越多次这样的加权平均，才能影响当前的回报估计。**

> [!note]- 使用 GAE 时，价值网络一定要采用 λ-return 吗？
> GAE 只规定了如何估计动作的优势。这里沿用 Actor-Critic 中两个网络共享同一回报预测误差的做法，因此，价值网络对应的学习目标就是 λ-return。
>
> 如果单独为价值网络选择学习目标，也可以用完整轨迹的蒙特卡洛回报 $G_t$ 训练价值网络，同时继续用 GAE 更新策略网络。

### 损失函数与梯度传播

在确定了价值网络的学习目标之后，我们就可以沿用之前 [[00_Inbox/强化学习/Actor-Critic算法#损失函数与梯度传播|Actor-Critic 算法]] 中构造损失函数的方式。将策略网络损失函数中的 TD 误差 $\delta_{t}$ 替换为广义优势估计 $\hat{A}_{t}$，同时将价值网络损失函数中的 TD Target 替换为 λ-return，得到
$$
\begin{align}
\mathcal{L}_{\pi,t}(\theta)&=-\gamma^{t}\operatorname{sg}(\hat{A}_{t})\log \pi_{\theta}(a_{t}\mid s_{t}) \\
\mathcal{L}_{V,t}(\omega)&=\dfrac{1}{2}\left( \operatorname{sg}(\hat{G}_{t}^{\lambda})-V_{\omega}(s_{t}) \right)^{2}
\end{align}\tag{10}
$$
由于广义优势估计与 λ-return 中都包含了价值网络的预测结果，因此，在计算损失函数时，我们仍然需要阻断相应的梯度传播。

在实际实现过程中，我们可以在更新网络参数之前，统一计算整条采样轨迹对应的优势估计与价值网络的学习目标，并在之后的参数更新过程中将二者视为常量。

### 轨迹终止与采样截断

在之前的推导中，我们始终假设已经获得了一条完整的采样轨迹，并在反向递推时令终止状态的价值 $V_{\omega}(s_{T})=0$。然而，在实际训练中，我们通常只与环境交互固定的步数，随后便利用采集到的数据更新网络参数。

假设我们规定每次最多与环境交互 $K$ 步，随后利用这段交互数据更新网络参数。此时，一段轨迹的采样过程可能由于以下两种原因结束：
- **轨迹终止** (Termination)：智能体到达了环境所定义的终止状态，之后不再产生任何奖励，因此剩余回报为 $0$。
- **采样截断** (Truncation)：由于采样步数限制等外部原因，我们停止了当前的采样过程，但环境中的交互仍然可以继续。此时，我们需要利用价值网络预测剩余回报。

记 $T$ 为当前采样片段的结束时刻，则有
$$
\hat{G}_{T}^{\lambda}=\begin{cases}
0, & \text{轨迹终止} \\
V_{\omega}(s_{T}), & \text{采样截断}
\end{cases}
$$
由于 $\hat{A}_{T}=\hat{G}_{T}^{\lambda}-V_{\omega}(s_{T})$，且终止状态的价值为 $0$，无论哪种情况，广义优势估计的递推初始值均为 $\hat{A}_{T}=0$。

### Actor-Critic with GAE 算法流程

在之前的单步 Actor-Critic 算法中，智能体每与环境交互一步，就可以利用当前获得的 TD 误差更新策略网络与价值网络。

引入 GAE 之后，由于当前动作的优势估计需要利用后续多个时间步的 TD 误差，我们通常会先使用当前策略采集一段轨迹，再按照时间逆序计算各个时间步对应的广义优势估计与 λ-return，最后统一更新两个网络的参数。

记当前采样片段的起始时刻为 $b$，结束时刻为 $T$，片段中包含 $T-b$ 个时间步的交互数据。根据式 $\ref{eq:10}$，对各个时间步的损失取平均，可以得到两个网络对应的损失函数：
$$
\begin{align}
\mathcal{L}_{\pi}(\theta)&=-\dfrac{1}{T-b}\sum_{t=b}^{T-1}\gamma^{t}\operatorname{sg}(\hat{A}_{t})\log \pi_{\theta}(a_{t}\mid s_{t}) \\
\mathcal{L}_{V}(\omega)&=\dfrac{1}{2(T-b)}\sum_{t=b}^{T-1}\left( \operatorname{sg}(\hat{G}_{t}^{\lambda})-V_{\omega}(s_{t}) \right) ^{2}
\end{align}\tag{11}
$$

完整的算法流程如下。

```pseudo
\begin{algorithm}
\caption{Actor-Critic with GAE}
\begin{algorithmic}
\Input 学习率 $\alpha_\theta,\alpha_\omega$，折扣因子 $\gamma$，参数 $\lambda$，采样步数 $K$
\Output 策略网络参数 $\theta$，价值网络参数 $\omega$

\State 初始化策略网络参数 $\theta$ 与价值网络参数 $\omega$
\State 初始化环境，获得初始状态 $s_0$
\State $t\leftarrow 0$

\While{未满足训练终止条件}
    \State $b\leftarrow t$

    \While{$t-b<K$ 且 $s_t$ 不是终止状态}
        \State $a_t\sim\pi_\theta(\cdot\mid s_t)$
        \State 执行动作 $a_t$，获得奖励 $r_t$ 和下一状态 $s_{t+1}$
        \State $t\leftarrow t+1$
    \EndWhile

    \State $T\leftarrow t$
    \State $\hat A_T\leftarrow 0$

    \If{$s_T$ 为终止状态}
        \State $v_T\leftarrow 0$
    \Else
        \State $v_T\leftarrow V_\omega(s_T)$
    \EndIf

    \For{$i=T-1,T-2,\ldots,b$}
        \State $v_i\leftarrow V_\omega(s_i)$
        \State $\delta_i\leftarrow r_i+\gamma v_{i+1}-v_i$
        \State $\hat A_i\leftarrow\delta_i+\gamma\lambda\hat A_{i+1}$
        \State $\hat G_i^\lambda\leftarrow\hat A_i+v_i$
    \EndFor

    \State 根据式 $(11)$ 计算 $\mathcal L_\pi$ 与 $\mathcal L_V$
    \State $\theta\leftarrow\theta-\alpha_\theta\nabla_\theta\mathcal L_\pi$
    \State $\omega\leftarrow\omega-\alpha_\omega\nabla_\omega\mathcal L_V$

    \If{$s_T$ 为终止状态}
        \State 重新初始化环境，获得初始状态 $s_0$
        \State $t\leftarrow 0$
    \EndIf
\EndWhile

\Return $\theta,\omega$
\end{algorithmic}
\end{algorithm}
```

> [!note] 为什么采样过程中需要保持网络参数不变？
> 之前推导 GAE 的等价表示时，我们利用了相邻时间步之间状态价值相互抵消的性质。这要求计算同一段轨迹的优势估计时，对同一个状态使用一致的价值预测。
>
> 此外，策略梯度的估计要求采样轨迹来自相同的策略分布。因此，在上述算法中，我们先利用固定的策略网络完成当前片段的采样，再利用同一组价值网络参数计算所有时间步的优势估计与学习目标，最后统一更新网络参数。

## 算法分析

在 Actor-Critic 算法中，我们利用状态价值函数提前估计未来的回报，降低了优势估计对方差，但也引入了价值函数估计不准确所带来的偏差。

广义优势估计通过对不同步数的优势估计进行指数加权，将蒙特卡洛估计与一步时序差分估计统一到了同一个框架下，使得我们可以通过调整 $\lambda$，灵活地权衡优势估计的偏差与方差。

> [!summary] 广义优势估计
> $$
> \hat{A}_{t}^{\text{GAE}(\gamma,\lambda)}=\sum_{k=0}^{T-t-1}(\gamma\lambda)^{k}\delta_{t+k}
> $$
> 其中，$\delta_{t}=r_{t}+\gamma V_{\omega}(s_{t+1})-V_{\omega}(s_{t})$。
> - 当 $\lambda$ 较小时，优势估计更加依赖价值函数的预测，通常具有较低的方差。
> - 当 $\lambda$ 较大时，优势估计更多地依赖实际采样得到的奖励，能够减小价值函数估计误差所引入的偏差。

不过，GAE 只是为我们提供了一种权衡偏差与方差的方式。具体应该在多大程度上相信价值函数的预测，仍然取决于价值函数的准确程度以及环境本身的随机性。因此，$\lambda$ 的选取通常仍然需要依靠经验。

---

现在，让我们重新回顾一下最开始得到的策略梯度公式：
$$
\nabla_{\theta}J(\theta)=\mathbb{E}_{\tau \sim \pi_{\theta}}\left[ \sum_{t=0}^{T-1}\gamma^{t}A^{\pi_{\theta}}(s_{t},a_{t})\nabla_{\theta}\log \pi_{\theta}(a_{t}\mid s_{t}) \right] 
$$
从 REINFORCE 算法到广义优势估计，我们花费了大量的篇幅讨论如何利用采样得到的轨迹，更加准确、高效地估计其中的优势函数 $A^{\pi_{\theta}}(s_{t},a_{t})$。

而在得到策略梯度的估计之后，我们一直采用最简单的梯度上升法来更新策略参数。
$$
\theta\leftarrow\theta+\alpha \nabla_{\theta}J(\theta)
$$
策略梯度告诉了我们，在当前策略下，沿着怎样的方向调整参数能够提高期望回报。但即使我们能够准确地计算出策略梯度，仍然有一个问题没有得到解决。

**沿着这个方向，我们应该走多远？**

梯度描述的是目标函数在当前位置附近的变化情况。当策略参数发生较大的变化时，原本能够提高期望回报的更新方向，也可能使得策略的性能下降。

因此，接下来我们将从策略优化的角度，讨论如何利用已有的采样数据，更加稳定、高效地改进当前策略。
