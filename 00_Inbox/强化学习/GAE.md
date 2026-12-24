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

回顾 [[00_Inbox/强化学习/REINFORCE算法#优势函数|优势函数]] 的定义：
$$
A^{\pi}(s_{t},a_{t})=Q^{\pi}(s_{t},a_{t})-V^{\pi}(s_{t})
$$
与之前的推导类似，我们可以利用 $n$ 步回报来估计价值函数，并减去当前状态的价值估计，从而得到 $n$ 步优势估计：
$$
\begin{align}
\hat{A}_{t}^{(n)}&=\hat{G}_{t}^{(n)}-V_{\omega}(s_{t}) \\
&=\sum_{k=0}^{n-1}\gamma^{k}r_{t+k}+\gamma^{n}V_{\omega}(s_{t+n})-V_{\omega}(s_{t})
\end{align}\tag{2}
$$
根据之前在 [[00_Inbox/强化学习/Actor-Critic算法#偏差与方差的权衡|Actor-Critic算法]] 中的分析，自举实际上是利用价值网络的估计误差替代了剩余回报的采样误差。

因此，通过调整采样步数 $n$，我们就可以改变这两种误差对优势估计的影响，从而在偏差与方差之间进行权衡。

> [!note] 采样步数如何影响自举引入的偏差？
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
> 因此，利用 $n$ 步回报估计动作价值函数所参数的偏差为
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
