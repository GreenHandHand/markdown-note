---
tags:
  - 强化学习
aliases:
  - GAE
  - 广义优势估计
---

# 广义优势估计

在 [[00_Inbox/强化学习/Actor-Critic算法|Actor-Critic算法]] 中，我们通过引入自举，利用价值网络对未来回报的预测代替实际采样得到的剩余回报，使得智能体可以在每一步交互之后更新策略，同时减少后续交互中随机性对优势估计的影响。然而，自举也使得策略梯度的估计开始受到价值网络预测误差的影响。当价值网络尚未充分训练时，过度依赖其预测结果可能会引入较大的偏差。

回顾之前学习过的两种优势估计方法，蒙特卡洛方法需要采样完整的轨迹，而单步时序差分方法仅采样一步就开始利用价值网络预测剩余回报。那么，我们能否在两者之间取得折中，先与环境交互若干步，再利用价值网络预测剩余回报，从而更加灵活地权衡估计的偏差与方差？

**广义优势估计** (Generalized Advantage Estimation, GAE) 是一种通过对不同采样步数的优势估计进行加权组合，从而调节估计偏差与方差的方法。

## 多步回报

回顾之前在 [[00_Inbox/强化学习/Actor-Critic算法#价值网络的学习目标|Actor-Critic算法]] 中得到的时序差分目标：
$$
y_{t}=r_{t}+\gamma V_{\omega}(s_{t+1})
$$
在构造这一学习目标时，我们将回报 $G_{t}$ 展开一步，并利用价值网络预测剩余回报 $G_{t+1}$。

如果我们与环境再交互一步，就可以进一步将 $G_{t+1}$ 展开，得到
$$
\begin{align}
G_{t}&=r_{t}+\gamma G_{t+1} \\
&=r_{t}+\gamma r_{t+1}+\gamma^{2}G_{t+2}
\end{align}
$$
此时，我们已经获得了前两步的实际奖励，只需要利用价值网络预测剩余回报 $G_{t+2}$，即可得到对 $G_{t}$ 的两步估计：
$$
\hat{G}_{t}^{(2)}=r_{t}+\gamma r_{t+1}+\gamma^{2}V_{\omega}(s_{t+2})
$$
将这一过程推广到任意 $n$ 步，就得到了**多步回报** (Multi-step Return)。

> [!definition|Definition] $n$ 步回报 ($n$-step Return)
> 从时间步 $t$ 开始，智能体与环境交互 $n$ 步，并利用价值函数估计剩余回报，定义 $n$ 步回报为
> $$
> \hat{G}_{t}^{(n)}=\sum_{k=0}^{n-1}\gamma^{k}r_{t+k}+\gamma^{n}V_{\omega}(s_{t+n})\tag{1}
> $$
> 其中，$1\leqslant n\leqslant T-t$，$T$ 为轨迹的终止时刻，且 $V_{\omega}(s_{T})=0$。

随着采样步数 $n$ 的增加，我们将利用更多实际获得的奖励来估计回报，并相应地推迟自举发生的位置。
$$
\begin{align}
\hat{G}_{t}^{(1)}&=r_{t}+\gamma V_{\omega}(s_{t+1}) \\
\hat{G}_{t}^{(2)}&=r_{t}+\gamma r_{t+1}+\gamma^{2}V_{\omega}(s_{t+2}) \\
\hat{G}_{t}^{(3)}&=r_{t}+\gamma r_{t+1}+\gamma^{2}r_{t+2}+\gamma^{3}V_{\omega}(s_{t+3}) \\
&\vdots \\
\hat{G}_{t}^{(T-t)}&=r_{t}+\gamma r_{t+1}+\cdots+\gamma^{T-t-1}r_{T-1}
\end{align}
$$
可以发现，之前学习过的 [[00_Inbox/强化学习/Actor-Critic算法#从蒙特卡洛到时序差分|单步时序差分回报]]与[[00_Inbox/强化学习/REINFORCE算法#REINFORCE with Baseline|蒙特卡洛回报]] 恰好是多步回报的两个特例。
- 当 $n=1$ 时，$\hat{G}_{t}^{(1)}=r_{t}+\gamma V_{\omega}(s_{t+1})$，即单步时序差分目标。
- 当 $n=T-t$ 时，$\hat{G}_{t}^{(T-t)}=G_{t}$ 时，即蒙特卡洛回报。

> [!tip]- 回顾多步 Sarsa 算法
> 事实上，我们在之前的 [[00_Inbox/强化学习/时序差分算法#多步 Sarsa 算法|多步 Sarsa 算法]] 中已经使用过相同的思想。
>
> 在多步 Sarsa 算法中，我们同样先与环境交互 $n$ 步，再利用动作价值函数估计剩余回报，构造学习目标：
> $$
> y_{t}=\sum_{k=0}^{n-1}\gamma^{k}r_{t+k}+\gamma^{n}Q(s_{t+n},a_{t+n})
> $$
> 两者的主要区别在于自举时使用的价值函数。

### 多步优势估计

我们构造多步回报的最终目的，是利用它来改进策略梯度中对优势函数的估计。

回顾 [[00_Inbox/强化学习/REINFORCE算法#优势函数|优势函数]] 的定义：
$$
A^{\pi}(s_{t},a_{t})=Q^{\pi}(s_{t},a_{t})-V^{\pi}(s_{t})
$$
根据 [[00_Inbox/强化学习/马尔科夫决策过程#贝尔曼期望方程|贝尔曼期望方程]] 的递归展开，有
$$
Q^{\pi}(s_{t},a_{t})=\mathbb{E}_{\pi}\left[ \sum_{k=0}^{n-1}\gamma^{k}r_{t+k}+\gamma^{n}V^{\pi}(s_{t+n}) \mid s_{t},a_{t}\right] 
$$
对比式 $\ref{eq:1}$ 可以发现，当价值网络能够准确地预测状态价值时，无论进行多少步自举，$n$ 步回报都是动作价值函数 $Q^{\pi}(s_{t},a_{t})$ 的无偏估计。

因此，我们可以利用 $n$ 步回报估计动作价值函数，并减去当前状态的价值估计，从而得到 $n$ 步优势估计。
$$
\begin{align}
\hat{A}_{t}^{(n)}&=\hat{G}_{t}^{(n)}-V_{\omega}(s_{t}) \\
&=\sum_{k=0}^{n-1}\gamma^{k}r_{t+k}+\gamma^{n}V_{\omega}(s_{t+n})-V_{\omega}(s_{t})
\end{align}\tag{2}
$$
根据之前在 [[00_Inbox/强化学习/Actor-Critic算法#偏差与方差的权衡|Actor-Critic算法]] 中的分析，自举实际上是利用价值网络的估计误差替代了剩余回报的采样误差。

因此，通过调整采样步数 $n$，我们就可以改变这两种误差对优势估计的影响，从而在偏差与方差之间进行权衡。

> [!note]- 采样步数如何影响自举引入的偏差？
> 假设价值网络的估计误差为
> $$
> \varepsilon(s)=V_{\omega}(s)-V^{\pi}(s)
> $$
> 将其代入式 $\ref{eq:1}$，替换其中的 $V_{\omega}$ 可以得到
> $$
> \hat{G}_{t}^{(n)}=\sum_{k=0}^{n-1}\gamma^{k}r_{t+k}+\gamma^{n}V^{\pi}(s_{t+n})+\gamma^{n}\varepsilon(s_{t+n})
> $$
> 根据 [[00_Inbox/强化学习/马尔科夫决策过程#贝尔曼期望方程|贝尔曼期望方程]] 的递归展开，有
> $$
> Q^{\pi}(s_{t},a_{t})=\mathbb{E}_{\pi}\left[ \sum_{k=0}^{n-1}\gamma^{k}r_{t+k}+\gamma^{n}V^{\pi}(s_{t+n})\mid s_{t},a_{t} \right] 
> $$
> 因此，利用 $n$ 步回报估计动作价值函数所产生的偏差为
> $$
> \mathbb{E}_{\pi}[\hat{G}_{t}^{(n)}\mid s_{t},a_{t}]-Q^{\pi}(s_{t},a_{t})=\gamma^{n}\mathbb{E}_{\pi}[\varepsilon(s_{t+n})\mid s_{t},a_{t}]
> $$
> 假设价值网络的估计误差存在统一的上界，即对于任意状态 $s$，都有 $\lvert \varepsilon(s) \rvert\leqslant \varepsilon_{\text{max}}$，则
> $$
> \lvert \mathbb{E}_{\pi}[\hat{G}_{t}^{(n)}\mid s_{t},a_{t}]-Q^{\pi}(s_{t},a_{t}) \rvert \leqslant \gamma^{n}\varepsilon_{\text{max}}
> $$
> 可以发现，当 $\gamma<1$ 时，自举引入的偏差上界随着采样步数的增加呈现指数衰减。
>
> *需要注意，这里描述的是偏差的上界。实际的偏差还取决于价值网络在不同状态下的估计误差，因此不一定随着 $n$ 的增加而单调减小。*

> [!note]- 采样步数如何影响优势估计的方差？
> 沿用之前在 [[00_Inbox/强化学习/Actor-Critic算法#时序差分估计对于方差的影响|Actor-Critic算法]] 中的分析，首先假设 $V_{\omega}=V^{\pi}$。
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

现在，对于同一个状态 $s_{t}$ 和动作 $a_{t}$，我们已经得到了一系列具有不同偏差与方差特性的优势估计：
$$
\hat{A}_{t}^{(1)},\hat{A}_{t}^{(2)},\cdots,\hat{A}_{t}^{(T-t)}
$$
一个自然的问题是，**我们应该如何选择一个合适的采样步数 $n$？**

在回答这个问题之前，让我们先考虑一个更加基本的问题：**当我们与环境多交互一步时，新获得的信息是如何改变之前对当前动作的评价的？**

## 广义优势估计

实际上，对于同一条采样轨迹，我们可以同时计算出多种不同步数的优势估计。既然不同步数的优势估计具有不同的偏差与方差特性，那么，我们能否将它们进行加权组合，从而更加灵活地权衡偏差与方差？

为了确定如何组合这些优势估计，我们首先需要理解它们之间的联系。当我们与环境交互一步时，新获得的信息是如何改变之前对当前动作的评价的？

### 多步优势估计与 TD 误差

考虑同一条采样轨迹上的 $n$ 步优势估计与 $n+1$ 步优势估计。由于两者共享前 $n$ 步的交互信息，因此，通过比较它们之间的差值，我们就可以知道新增的一步交互究竟为当前动作的评价提供了什么信息。

根据式 $\ref{eq:2}$，对于 $n$ 步和 $n+1$ 步优势估计，分别有
$$
\begin{align}
\hat{A}_{t}^{(n)}&=\sum_{k=0}^{n-1}\gamma^{k}r_{t+k}+\gamma^{n}V_{\omega}(s_{t+n})-V_{\omega}(s_{t}) \\
\hat{A}_{t}^{(n+1)}&=\sum_{k=0}^{n-1}\gamma^{k}r_{t+k} + \gamma^{n}r_{t+n}+\gamma^{n+1}V_{\omega}(s_{t+n-1})-V_{\omega}(s_{t})
\end{align}
$$
将两式相减，可以得到
$$
\begin{align}
\hat{A}_{t}^{(n+1)}-\hat{A}_{t}^{(n)}&=\gamma^{n}(r_{t+n}+\gamma V_{\omega}(s_{t+n-1})-V_{\omega}(s_{t+n})) \\
&=\gamma^{n}\delta_{t+n}
\end{align}
$$
注意到，两者之间的差值恰好就是时间步 $t+n$ 对应的 TD 误差乘以折扣系数 $\gamma^{n}$。

因此有递推
$$
\hat{A}_{t}^{(n+1)}=\hat{A}_{t}^{(n)}+\gamma^{n}\delta_{t+n}\tag{3}
$$
这意味着，每多与环境交互一步，我们就可以利用新获得的 TD 误差，对之前的优势估计进行一次修正。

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

回顾单步优势估计 $\hat{A}_{t}^{(1)}=\delta_{t}$，利用式 $\ref{eq:3}$ 递归展开，可以得到
$$
\begin{align}
\hat{A}_{t}^{(1)}&=\delta_{t} \\
\hat{A}_{t}^{(2)}&=\delta_{t}+\gamma\delta_{t+1} \\
\hat{A}_{t}^{(3)}&=\delta_{t}+\gamma\delta_{t+1}+\gamma^{2}\delta_{t+1} \\
&\vdots \\
\hat{A}_{t}^{(n)}&=\delta_{t}+\gamma\delta_{t+1}+\cdots+\gamma^{n}\delta_{t+n-1}
\end{align}
$$
由此，我们得到了多步优势估计的另一种等价表示
$$
\hat{A}_{t}^{(n)}=\sum_{k=0}^{n-1}\gamma^{k}\delta_{t+k}\tag{4}
$$
特别地，当 $n=T-t$ 时，有
$$
\hat{A}_{t}^{\text{MC}}=G_{t}-V_{\omega}(s_{t})=\sum_{k=0}^{T-t-1}\gamma^{k}\delta_{t+k}
$$
可以发现，即使是之前在 REINFORCE with Baseline 中使用的蒙特卡洛优势估计，也可以表示为后续所有时间步 TD 误差的折扣和。

> [!note]- 这一等式是否要求价值网络能够准确地预测状态价值？
> 上述推导没有使用 $V_{\omega}=V^{\pi}$ 这一假设，仅仅利用了不同时间步之间价值估计的相互抵消。
>
> 将式 $\ref{eq:4}$ 中的 TD 误差展开，有
> $$
> \begin{align}
> \sum_{k=0}^{n-1}\gamma^{k}\delta_{t+k}&=\sum_{k=0}^{n-1}\gamma^{k}(r_{t+k}+\gamma V_{\omega}(s_{t+k+1})-V_{\omega}(s_{t+k})) \\
> &=\sum_{k=0}^{n-1}\gamma^{k}r_{t+k}+\sum_{k=1}^{n}\gamma^{k}V_{\omega}(s_{t+k})-\sum_{k=0}^{n-1}\gamma^{k}V_{\omega}(s_{t+k}) \\
> &=\sum_{k=0}^{n-1}\gamma^{k}r_{t+k}+\gamma^{n}V_{\omega}(s_{t+n})-V_{\omega}(s_{t}) \\
> &=\hat{A}_{t}^{(n)}
> \end{align}
> $$
> 因此，只要在计算各个时间步的 TD 误差时使用同一个固定的价值函数，上述等式就成立。

### 不同步数优势估计的加权组合

重新观察式 $\ref{eq:4}$，可以发现，不同步数的优势估计实际上共享了大量相同的 TD 误差。
$$
\begin{align}
\hat{A}_{t}^{(1)}&=\delta_{t} \\
\hat{A}_{t}^{(2)}&=\delta_{t}+\gamma\delta_{t+1} \\
\hat{A}_{t}^{(3)}&=\delta_{t}+\gamma\delta_{t+1}+\gamma^{2}\delta_{t+2} \\
&\vdots
\end{align}
$$
当我们选择一个固定的采样步数 $n$ 时，实际上就确定了利用前 $n$ 个时间步的 TD 误差来估计当前动作的优势，而之后的 TD 误差将不再参与计算。

那么，我们能否更加灵活地控制不同时间步的 TD 误差对当前优势估计的影响？

考虑将不同步数的优势估计进行加权平均。为了简化表示，记 $N=T-t$，则有
$$
\hat{A}_{t}=\sum_{n=1}^{N}w_{n}\hat{A}_{t}^{(n)}\tag{5}
$$
其中，$w_{n}$ 表示 $n$ 步优势估计所占的权重，满足 $w_{n}\geqslant 0,\sum_{n=1}^{N}w_{n}=1$。

根据式 $\ref{eq:4}$，将各个优势估计展开，并合并相同的 TD 误差，可以得到

$$
\begin{align}
\hat{A}_{t}=&(w_{1}+w_{2}+\cdots+w_{N})\delta_{t} \\
&+(w_{2}+\cdots+w_{N})\gamma\delta_{t+1} \\
&+(w_{3}+\cdots+w_{N})\gamma^{2}\delta_{t+2} \\
&\cdots \\
&+w_{N}\gamma^{N}\delta_{t+N-1}
\end{align}
$$
可以发现，$\delta_{t+k}$ 仅包含在采样步数大于 $k$ 的 优势估计中，因此，它在加权组合中获得的额外权重为
$$
h_{k}=\sum_{n=k+1}^{N}w_{n}
$$
于是，式 $\ref{eq:5}$ 可以重新写为
$$
\hat{A}_{t}=\sum_{k=0}^{N-1}h_{k}\gamma^{k}\delta_{t+k}
$$
由于各个优势估计的权重均非负，且权重之和为 1，因此有
$$
1=h_{0}\geqslant h_{1}\geqslant \cdots\geqslant h_{N-1}\geqslant 0
$$
这意味着，对不同步数的优势估计进行加权平均，等价于在原有折扣因子 $\gamma$ 的基础上，进一步衰减未来 TD 误差对当前优势估计的影响。

> [!tip] 如何理解固定步数的优势估计？
> 当我们仅使用 $n$ 步优势估计时，相当于另 $w_{n}=1$，其余权重均为 $0$，此时
> $$
> h_{k}=\begin{cases}
> 1, & k<n \\ 0,  & k\geqslant n
> \end{cases}
> $$
> 因此，固定步数的优势估计会在某一个时间步之后直接截断所有的 TD 误差，而加权组合允许我们逐步减小后续 TD 误差的权重。
