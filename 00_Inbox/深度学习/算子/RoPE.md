---
publish: true
date: 2026-05-21
slug: rope
---

# RoPE

Transformer 中的自注意机制用于理解序列词元之间的关系。自注意力是一种集合操作，这意味着它是排列等变的。如果我们不通过位置编码来丰富自注意力，许多重要的关系无法被说明。

在语言中，许多内在的含义是通过词语的位置来决定的，我们称为语法。如果没有任何位置编码，经过多头自注意力操作后，同一个词元在不同位置的输出是相同的，尽管这些词元代表的是不同的实体。

> [!note] 理想的位置编码
> 1. 每个位置的编码唯一：每个位置都有一个唯一的编码，无论的序列的长度如何，该编码保持一致。*位置 5 的词元应该具有相同的编码，无论当前的序列长度是 10 还是 1000*。
> 2. 两个编码位置之间的关系成线性：位置之间的关系应该是数学上简单的，如果我们知道了位置 p 的编码，应该很容易计算 p+k 的编码。这便于模型学习位置模式。
> 3. 可以泛化到比训练中遇到的序列更长的序列：为了增加模型在现实世界的实用性，它们应该能够泛化到训练分布之外。
> 4. 有模型可以学习的确定性过程生成：如果我们的位置编码可以从确定性的过程中得出，那么将是理想的。这使得模型更加有效的学习我们编码方案背后的机制。
> 5. 可以拓展到多个维度：随着多模态模型的普及，位置编码能否自然地从 1D 拓展到 nD 至关重要。这使得模型可以处理图像、脑补扫描等二维和四维的数据。

## 绝对位置编码

### 整数位置编码

最朴素的想法是将词元的位置整数添加到每个 token 的嵌入分量中，值的范围从 $0\to L$，其中 $L$ 是当前序列的长度。

> [!example]
> 设词嵌入的维度是 4，当前的 token 在序列中的位置是 5，则整数位置编码的思路如下：
> $$
> \begin{array}{c|cccc}
> \text{token embedding} & -0.002 & 0.015 & -0.33 & -0.015 \\
> + \\
> \text{position encoding} & 5 & 5 & 5 & 5 \\
> \end{array}
> $$

很明显，这样简单朴素的方法会带来问题。位置编码的大小远大于输入的实际值，这意味着信噪比比较低，模型很难将语义信息和位置编码区分开。一个自然的后续改进是使用倒数 $\dfrac{1}{N}$。这将会把值限制在 0 和 1 之间。但是这不满足位置编码的唯一性。

### 二进制位置编码

观察前面的整数位置编码，我们实际上是将位置信息重复 `embedding dimension` 次。一个合理的想法是将位置的二进制直接作为位置编码，因为二进制本质上是已经规范化的。`embedding dimension` 嵌入维度大小的词向量最多允许长度为 $2^{e-1}$ 的二进制位置编码。

> [!example]
> 设词嵌入的维度是 4，当前的 token 在序列中的位置是 5，则二进制位置编码的思路如下：
> $$
> \begin{array}{c|cccc}
> \text{token embedding} & -0.002 & 0.015 & -0.33 & -0.015 \\
> + \\
> \text{position encoding} & 1(2^{0}) & 0(2^{1}) & 1(2^{2}) & 0(2^{3}) \\
> \end{array}
> $$

二进制自带很多好的性质，例如二进制是循环的，当溢出时会回到最小值。这样我们可以解决值域的问题，并且获得在不同长度序列下都一致的唯一编码。

但是二进制是离散的，也就说在位置编码空间中，二进制位置编码非常跳跃，这是不可导的。优化过程中更喜欢平滑、连续和可预测的变化。

> [!note] 二进制位置编码曲线图
> ![[98_Assets/RoPE.png]]

### 正弦位置编码

我们需要一种可导的、连续的位置嵌入方式，从二进制的波形特性，很自然的可以联想到三角函数。就如二进制位置编码一样，我们只需要为每个 `embedding dimension` 计算一个分量，就可以表述位置的变化，并且这个变化是连续的。

> [!tip]- 尝试从二进制推导到正弦函数
> 让我们用正弦函数来尝试拟合一下二进制的曲线，使用一个固定的公式来表达每个位置的位置编码向量如何计算。
>
> 先定义位置整数 $n=1,2,\cdots$，对于二进制位置编码而言，如果 $i = 0$ 表示最低位 bit，那么第 $i$ 个 bit 的周期就是:
> $$
> T_{i}=2^{i+1}
> $$
> 如果按照从低位到高位的顺序编号，则周期关系应该写为：
> $$
> T_{i+1}=2T_{i}
> $$
> 也就是下一个分量的周期应该是当前分量周期的两倍。这是等比数列，首项 $T_{0}=2$，即
> $$
> T_{i} = 2^{i}, \quad i=0,1,2,\cdots
> $$
>
> 将方波替换值域相同的正弦波，则可以令
> $$
> f_{i}(n) = \dfrac{1}{r}\sin \left( \dfrac{2\pi n}{T_{i}} \right) + \dfrac{1}{2}
> $$
> 由于二进制从最小值 0 开始，因此我们还需要将正弦波进行平移：
> $$
> f_{i}(n) = \dfrac{1}{2}\sin \left( \dfrac{2\pi n}{T_{i}} - \dfrac{\pi}{2}\right) + \dfrac{1}{2}
> $$
> 代入 $T_{i}$ 得到
> $$
> f_{i}(n) = \dfrac{1}{2}\sin \left( \dfrac{\pi n}{2^{i}} - \dfrac{\pi}{2} \right) + \dfrac{1}{2}
> $$
> 该曲线如下：
>
> ![[98_Assets/RoPE-1.png]]
>
> 我们的推导已经很接近正弦位置编码了，实际使用中的正弦位置编码还带有一些特殊的性质。

这种方法在 **Attention is all you need** 论文中被提出，称为 Sinusoidal 编码，其公式如下：
$$
\begin{align}
\text{PE}_{(pos, 2i)} &= \sin \left( \dfrac{pos}{10000^{2i/d}} \right)  \\
\text{PE}_{(pos, 2i+1)} &= \cos \left( \dfrac{pos}{10000^{2i/d}} \right) 
\end{align}
$$
其中 $pos$ 是 token 的索引位置，$i$ 是位置编码向量的分量索引，$d$ 是模型维度，$10000$ 是基波长，它根据分量索引被拉伸或者压缩。

> [!tip] 这里的 10000 是通过实验确定的值，含义不重要。

> [!note] 为什么要对奇数位置使用 sin，对偶数位置使用 cos
> 我们希望两个位置编码之间具有线性关系，让模型可以简单学习位置信息。正弦余弦对具有一种特殊的性质。
>
> 假设一个正弦和余弦组成的序列对，每个序列对应一个频率 $\omega_{i}$，我们的目标是找到一个线性变换矩阵 $\mathbf{M}$，该矩阵可以将这些正弦函数按照固定偏移量 $k$ 进行位移：
>
> $$
> \mathbf{M} \cdot
> \begin{bmatrix}
> \sin(\omega_{i}p) \\
> \cos(\omega_{i}p)
> \end{bmatrix}
> =
> \begin{bmatrix}
> \sin(\omega_{i}(p+k)) \\
> \cos(\omega_{i}(p+k))
> \end{bmatrix}
> $$
> 这里的 $\omega_{i}$ 遵循维度索引 $i$ 减小的等比级数，这里定义为：
> $$
> \omega_{i}=\dfrac{1}{10000^{2i/d}}
> $$
> 为了得到这个变换矩阵，我们将后面的项展开：
> $$
> \mathbf{M} \cdot
> \begin{bmatrix}
> \sin(\omega_{i}p) \\
> \cos(\omega_{i}p)
> \end{bmatrix}
> =
> \begin{bmatrix}
> \sin(\omega_{i}p)\cos(\omega_{i}k) + \cos(\omega_{i}p)\sin(\omega_{i}k) \\
> \cos(\omega_{i}p)\cos(\omega_{i}k)-\sin(\omega_{i}p)\sin(\omega_{i}k)
> \end{bmatrix}
> $$
> 通过待定系数法可以得到 $\mathbf{M}$ 为：
> $$
> \mathbf{M}_{k} = 
> \begin{bmatrix}
> \cos(\omega_{i}k) & \sin(\omega_{i}k) \\
> -\sin(\omega_{i}k) & \cos(\omega_{i}k)
> \end{bmatrix}
> $$
> 这个结果的意义在于：对于固定的相对偏移 $k$，从位置 $p$ 的编码到位置 $p+k$ 的编码，可以通过一个只依赖 $k$ 的线性变换完成。该变换与具体位置 $p$ 无关。
> 因此，正弦位置编码虽然是绝对位置编码，但它保留了清晰的相对位置结构。两个位置之间的相对距离 $k$ 可以表现为同一频率空间中的相位旋转。模型不需要为每一个绝对位置单独记忆一张表，而可以利用这种线性关系学习位置之间的相对差距。

## 相对位置编码

从前面的推导我们得到，正弦位置编码实际上就带有了一些相对位置信息。而 RoPE 则提供了一个更加优雅的视角，从**乘性**的视角上注入位置信息。

### 旋转位置编码

旋转位置编码 (Rotary Positional Encoding，简称 RoPE)。

与正弦位置编码类似，我们先将向量 $\mathbf{q}$ 和 $\mathbf{k}$ 分解为二维的对，不同于逐渐减小频率的正弦函数生成向量相加来编码绝对位置，RoPE 通过对每一对分量应用旋转矩阵来编码相对位置。

> [!note] 直观理解 RoPE 的流程
> 令 $\mathbf{q}$ 或者 $\mathbf{k}$ 为位置 $p$ 处的输入向量（这里以 $\mathbf{q}$ 为例），
> 1. 我们将 $\mathbf{q}$ 中的元素两两为一组，看作二维平面上的一个点（原文中使用复数的视角）
> 2. 对于每个组，按照该组的绝对位置，将其旋转一个方向。旋转方向取决于且仅取决于绝对位置。*因此常规的做法是先计算出所有位置的旋转矩阵，然后在计算时直接使用。*
> 3. 之后用这个 Q, K 进行 Attention 计算，就自动包含相对位置关系了。

> [!note]- 推导
> 考虑到 self-attention 的形式为
> $$
> \text{Attn}(Q, K, V) = \text{softmax}\left( \dfrac{QK^{T}}{\sqrt{ d_{k} }} \right) V
> $$
> 我们希望可以将位置信息编码进入 $Q$, $K$ 中，并保证他们的点积可以只依赖相对位置。
>
> 先考虑二维情况，对于一组 qk 向量，此时 $\mathbf{q}=\left[ q_{1},q_{2} \right]^{T}, \mathbf{k}=\left[ k_{1},k_{2} \right]^{T}$。 由于是二维向量，因此可以在复数域上进行求解，我们将 $q, k$ 写成复数的形式。
> $$
> \begin{align}
> q &= q_{1} + q_{2}i  \\
> k &= k_{1} + k_{2}i
> \end{align}
> $$
> RoPE 的目标就是通过绝对位置编码来实现相对位置编码，为了达到这个目的，我们假设 $f$ 运算可以为 $q,k$ 添加位置信息，也就是：
> $$
> \begin{cases}
> q_{m} = f(q, m)  \\
> k_{n} = f(k, n)
> \end{cases}
> $$
> 由于 $Q, K$ 在 Attention 中进行的是内积操作，因此我们希望内积运算的结果可以带有相对位置信息，因此假设存在恒等关系：
> $$
> \langle f(q, m), f(k, n) \rangle = g(q, k, m - n)
> $$
> 我们的目标是求出该恒等式的一个（尽可能简单的）解。求解这个方程会用到初始值，我们设 $f(q, 0) = q, f(k, 0)=k$，也就是不加位置编码时就是自身。
>
> 在复数中，内积可以由下面的公式计算：
> $$
> \langle q, k \rangle = \mathrm{Re}\left[ qk^{*}\right]
> $$
> 其中 $\mathrm{Re}[]$ 代表复数的实部，$k^{*}$ 表示 $k$ 的共轭复数。为了简单起见，我们考虑一个更强的条件：
> $$
> f(q, m) f^{*}(k, n)=g(q, k, m-n) \tag{目标恒等式}
> $$
> 然后可以用复数的指数形式（极坐标）改写：
>
> $$
> \begin{align}
> f(q, m) &= R_{f}(q, m)e^{i\Theta_{f}(q, m)} \\
> f(k, n) &= R_{f}(k, n)e^{i\Theta_{f}(k, n)} \\
> g(q, k, m-n) &= R_{g}(q, k, m-n)e^{i\Theta_{g}(q, k, m-n)}
> \end{align}
> $$
> 其中 $R_{f}(q, m)$ 是复数 $f(q, m)$ 的模长，$\Theta_{f}(q, m)$ 是复数 $f(q, m)$ 的相位角。
>
> 代入目标恒等式中，可以得到
> $$
> R_{f}(q, m)R_{f}(k, n)e^{i(\Theta_{f}(q, m) - \Theta_{f}(k, n))} = R_{g}(q, k, m-n)e^{i\Theta_{g}(q,k,m-n)}
> $$
> 这是两个复数，恒等式成立的条件是实部和虚部都相等，也就是：
> $$
> \begin{cases}
> R_{f}(q, m)R_{f}(k, n) = R_{g}(q, k, m-n) \\
> \Theta_{f}(q, m) - \Theta_{f}(k, n) = \Theta_{g}(q, k, m-n)
> \end{cases}
> $$
> 对于第一个方程，当 $m=n$ 时，有
> $$
> \begin{align}
> m=n &\implies R_{f}(q, m)R_{f}(k, m) = R_{g}(q, k, 0) \\
> m=0, n=0 &\implies R_{f}(q, 0)R_{f}(k, 0) = R_{g}(q, k, 0) = \lVert q \rVert \lVert k \rVert  \\
> \end{align}
> $$
> 于是有
> $$
> R_{f}(q, m)R_{f}(k, n) = \lVert q \rVert \lVert k \rVert 
> $$
>
> 所以我们可以很简单的设 $R_{f}(q, m) = \lVert q \rVert, R_{f}(k, m) = \lVert k \rVert$，使得上式成立，也就是 $f$ 的模长不依赖于位置编码 $m$。
>
> 对于第二个方程，同样使 $m=n$ 得到
> $$
> \Theta_{f}(q, m) - \Theta_{f}(k, m) = \Theta_{g}(q, k, 0) = \Theta_{f}(q, 0) - \Theta_{f}(k, 0) = \Theta(q) - \Theta(k)
> $$
> 其中最后一个等号同样来自初始条件。进行一些简单变换得到
> $$
> \Theta_{f}(q, m) - \Theta(q) = \Theta(k, m) - \Theta(k)
> $$
> 也就是说 $\Theta_{f}(x, m) - \Theta(x)$ 是一个只与 $m$ 相关，而与 $x$ 无关的函数，记该函数为 $\varphi(m)$，满足 $\Theta_{f}(q, m) = \Theta(q) + \varphi (m)$。
>
> 令 $n=m-1$ 得到
> $$
> \Theta_{f}(q, m) - \Theta_{f}(k, m-1) = \Theta_{g}(q, k, 1)
> $$
> 代入 $\varphi(m)$ 得到
>
> $$
> \varphi(m) - \varphi(m-1) = \Theta_{g}(q, k, 1) + \Theta(k) - \Theta(q)
> $$
> 当 $q, k$ 确定时，方程右边是与 $m$ 无关的常数，因此 $\left\{ \varphi(m) \right\}$ 是一个等差数列，记方程右边为 $\theta$，解得：
> $$
> \varphi(m)=m\theta
> $$
>
> 综上，可以得到二维情况下的 RoPE 的编码形式为
> $$
> f(q, m) = R_{f}(q, m)e^{i\Theta_{f}(q, m)} = \lVert q \rVert e^{i(\Theta(q) + m\theta)} = qe^{im\theta}
> $$
> 根据复数乘法的几何一样，这相当于将 $q$ 向量旋转 $m\theta$。可以将其写作矩阵乘法的形式：
> $$
> f(q, m) = \begin{pmatrix}
> \cos m\theta & -\sin m\theta \\
> \sin m\theta & \cos m\theta
> \end{pmatrix} \begin{pmatrix}
> q_{0} \\ q_{1}
> \end{pmatrix}
> $$

由于内积满足线性叠加性，因此任意偶数维度的 RoPE 都可以表示为二维形式的拼接，因此 RoPE 的计算公式为：
$$
\underbrace{
\begin{pmatrix}
\cos m\theta_{0} & -\sin m\theta_{0} & 0 & 0 & \cdots & 0 & 0 \\
\sin m\theta_{0} & \cos m\theta_{0} & 0 & 0 & \cdots & 0 & 0 \\
0 & 0 & \cos m\theta_{1} & -\sin m\theta_{1} & \cdots & 0 & 0 \\
0 & 0 & \sin m\theta_{1} & \cos m\theta_{1}  & \cdots & 0 & 0 \\
\vdots & \vdots & \vdots & \vdots & \ddots & \vdots & \vdots \\
0 & 0 & 0 & 0 & \cdots & \cos m\theta_{d/2-1} & -\sin m\theta_{d/2-1} \\
0 & 0 & 0 & 0 & \cdots & \sin m\theta_{d/2-1} & \cos m\theta_{d/2-1}
\end{pmatrix}
}_{_{\mathcal{R}_{m}}}
\begin{pmatrix}
q_{0} \\ q_{1} \\ q_{2} \\ q_{3} \\ \vdots \\ q_{d-2} \\ q_{d-1}
\end{pmatrix}
$$

> [!note] 一些性质
> 从推导过程可以看出，$\mathcal{R}_{m}$ 矩阵有一些比较好的性质：
> 1. $\mathcal{R}_{m}$ 是一个正交矩阵，其中每个矩阵块都是一个旋转矩阵，因此它不会改变向量的模长，通常不会改变原模型的稳定性。
> 2. $(\mathcal{R}_{m}q)^{T}(\mathcal{R}_{n}k) = q^{T}\mathcal{R}_{m}^{T}\mathcal{R}_{n}k=q^{T}\mathcal{R}_{n-m}k$
> 3. 该矩阵是一个稀疏矩阵。

通常实现上我们不会使用矩阵乘法，而是分成两次逐元素相乘，也就是：
$$
\begin{pmatrix}
q_{0} \\ q_{1} \\ q_{2} \\ q_{3} \\ \vdots \\ q_{d-2} \\ q_{d-1}
\end{pmatrix} \otimes 
\begin{pmatrix}
\cos m\theta_{0} \\ \cos m\theta_{0} \\ \cos m\theta_{1} \\ \cos m\theta_{1} \\ \vdots \\ \cos m\theta_{d/2-1} \\ \cos m\theta_{d/2-1}
\end{pmatrix} + 
\begin{pmatrix}
-q_{1} \\ q_{0} \\ -q_{3} \\ q_{2} \\ \vdots \\ -q_{d-1} \\ q_{d-2}
\end{pmatrix} \otimes 
\begin{pmatrix}
\sin m\theta_{0} \\ \sin m\theta_{0} \\ \sin m\theta_{1} \\ \sin m\theta_{1} \\ \vdots \\ \sin m\theta_{d/2-1} \\ \sin m\theta_{d/2-1}
\end{pmatrix}
$$

> [!note] 初始值
> RoPE 沿用了 Sinusoidal 位置编码的角度，即 $1/10000^{2i/d}$。

> [!note] RoPE 的局限与后续改进
> RoPE 通过对 `Q/K` 施加位置相关的旋转，使 attention score 带有相对位置信息。这个设计在常规上下文长度内效果稳定，因此被 LLaMA 等模型广泛采用。
>
> 它的主要局限出现在长上下文场景。RoPE 的旋转角度会随着位置索引持续增大。当推理长度明显超过训练长度时，部分频率维度会进入训练阶段很少见到的相位区域，导致模型对远距离 token 的位置关系判断变差。表现上可能出现困惑度升高、长距离检索能力下降，或者短上下文能力受到影响。
>
> 另一个问题来自周期性。RoPE 由多组不同频率的旋转分量组成，位置足够远时，不同 token 在某些频率维度上可能出现相近相位。此时位置区分能力会下降。调整 RoPE base 可以改变频率分布，但通常会带来短距离分辨率和长距离外推能力之间的权衡。
>
> 后续改进大多围绕长上下文扩展展开：
>
> - **Position Interpolation**：将更长的位置范围压缩到模型原本熟悉的位置区间内，降低外推难度。
> - **NTK-aware scaling**：调整 RoPE 的 base 或频率分布，使不同维度的旋转频率更适合长上下文。
> - **YaRN**：对不同频率维度采用不同缩放强度，尽量保留高频局部信息，同时扩展低频长距离能力。
> - **LongRoPE**：使用更细粒度的非均匀缩放和搜索策略，进一步扩展上下文长度。
>
> 简单说，RoPE 的问题主要来自训练长度和推理长度之间的分布差异。后续方法通常通过调整位置尺度、频率分布或训练策略来缓解这一问题。
