---
title: Backprop Formula Sheet — every chain, every standard case
summary: Find any weight gradient in three moves, then follow one worked 2-2-2 network through four output/loss cases, with the output-error table, zero-gradient shortcuts and traps.
tags: [deep-learning, derivations, calculus, backpropagation, revision, quiz-1]
color: green
order: 2
---

$$
\newcommand{\Lc}{\mathcal{L}}
\newcommand{\pd}[2]{\frac{\partial #1}{\partial #2}}
\newcommand{\sig}{\sigma}
$$

# Backprop Formula Sheet — every chain, every standard case

> [!NOTE]
> A companion to [Backpropagation & Optimisation — Derivations](backpropagation-and-optimisation.md). That note derives the rules; this one is the **do-it-fast** version: one index convention, one routine, and one numeric network pushed through every standard output/loss pairing. Week 3 of the course notes ([Week 3](../iitm-bs/weekly-notes/week-3.md)) has the full theory.

## 1. Shortcut: find any $\pd{\Lc}{W_{ijk}}$ in three moves

**Reading the index.** $W_{ijk}$ lives in layer $i$, goes **to** neuron $j$ (row $j$ of $W_i$) and comes **from** neuron $k$ (column $k$).

$$
\boxed{\;\pd{\Lc}{W_{ijk}} \;=\; \underbrace{\delta_{i,j}}_{\text{error at the receiver}} \times \underbrace{h_{i-1,k}}_{\text{activation of the sender}}\;}
\qquad \delta_{i,j}=\pd{\Lc}{a_{i,j}},\quad h_0 = x .
$$

> [!TIP]
> **Three moves**
> 1. **Output error.** $\delta_L = \pd{\Lc}{a_L}$ from [Table A](#7-table-a-output-error-for-every-pair) (softmax + CE gives $\hat y - e_\ell$).
> 2. **Output-layer weight ($i=L$)?** Answer $=\delta_{L,j}\,h_{L-1,k}$. Done.
> 3. **Hidden-layer weight ($i<L$)?** Walk the error back one layer at a time:
>    $\delta_{i,j} = g'(a_{i,j})\sum_m W_{i+1,m,j}\,\delta_{i+1,m}$ (**column $j$** of $W_{i+1}$ dotted with $\delta_{i+1}$), then multiply by the sender $h_{i-1,k}$.

**The whole matrix at once.** $\nabla W_i = \delta_i\, h_{i-1}^{\top}$ is a **multiplication table**: row $j$ is $\delta_{i,j}$, column $k$ is $h_{i-1,k}$, each entry is the product. Every entry in row $j$ shares the factor $\delta_{i,j}$; every entry in column $k$ shares $h_{i-1,k}$. If $x=(1,1)$, each row of $\nabla W_1$ has two equal entries.

### 1.1 The local derivatives every chain is built from

| Piece | Value | Why |
|---|---|---|
| $\pd{a_{i,j}}{W_{ijk}}$ | $h_{i-1,k}$ | $a_{i,j}=\sum_k W_{ijk}h_{i-1,k}+b_{i,j}$ |
| $\pd{a_{i,j}}{b_{i,j}}$ | $1$ | bias is added directly |
| $\pd{a_{i+1,m}}{h_{i,j}}$ | $W_{i+1,m,j}$ | $h_{i,j}$ feeds every neuron $m$ of the next layer |
| $\pd{h_{i,j}}{a_{i,j}}$ | $g'(a_{i,j})$ | sigmoid: $h(1-h)$; tanh: $1-h^2$; ReLU: 0 or 1 |
| $\pd{\Lc}{a_L}$ | $\delta_L$ (Table A) | depends on output + loss |

### 1.2 General chains, written out

**Output layer (2-layer net):**

$$
\pd{\Lc}{W_{2jk}} = \pd{\Lc}{a_{2j}}\pd{a_{2j}}{W_{2jk}} = \delta_{2j}\,h_{1k}
$$

**Hidden layer (2-layer net):**

$$
\pd{\Lc}{W_{1jk}}
= \Bigl[\sum_m \pd{\Lc}{a_{2m}}\pd{a_{2m}}{h_{1j}}\Bigr]\pd{h_{1j}}{a_{1j}}\pd{a_{1j}}{W_{1jk}}
= \Bigl[\sum_m \delta_{2m}W_{2mj}\Bigr]\,h_{1j}(1-h_{1j})\,x_k
$$

**First layer of a 3-layer net:**

$$
\pd{\Lc}{W_{1jk}}
= \sum_m\Bigl[\sum_n \delta_{3n}W_{3nm}\Bigr]h_{2m}(1-h_{2m})\,W_{2mj}\;h_{1j}(1-h_{1j})\,x_k
$$

> [!IMPORTANT]
> **Why the $\Sigma$?** $h_{1j}$ feeds **every** output, so the weight reaches $\Lc$ along several paths, and the chain rule **adds** them. An output-layer weight has exactly one path.

## 2. Sample network and forward pass (used by every case below)

Running example: $x=(1,1)$, **no biases**.

$$
W_1=\begin{bmatrix}1&0\\-1&1\end{bmatrix},\qquad
W_2=\begin{bmatrix}2&-1\\0&1\end{bmatrix}
$$

Row $j$ holds the weights *into* neuron $j$, so $W_{111}=1,\ W_{112}=0,\ W_{121}=-1,\ W_{122}=1$ and similarly for $W_2$.

<div class="fig" role="img" aria-label="Running 2-2-2 network with every weight labelled">
<svg viewBox="0 0 470 192" width="658" style="font-family:var(--font)" aria-hidden="true">
<line x1="57" y1="52" x2="155" y2="52" style="stroke:var(--fg-2);stroke-width:1.1"/>
<polygon points="155.0,52.0 149.0,55.0 149.0,49.0" style="fill:var(--fg-2)"/>
<text x="101.1" y="47" text-anchor="middle" style="fill:var(--fg);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px">W₁₁₁ = 1</text>
<line x1="54.6" y1="123.3" x2="157.8" y2="62.2" style="stroke:var(--fg-2);stroke-width:1.1"/>
<polygon points="157.8,62.2 154.2,67.8 151.1,62.7" style="fill:var(--fg-2)"/>
<text x="73.2" y="107.3" text-anchor="middle" style="fill:var(--fg);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px">W₁₁₂ = 0</text>
<line x1="54.6" y1="60.7" x2="157.8" y2="121.8" style="stroke:var(--fg-2);stroke-width:1.1"/>
<polygon points="157.8,121.8 151.1,121.3 154.2,116.2" style="fill:var(--fg-2)"/>
<text x="73.2" y="67.7" text-anchor="middle" style="fill:var(--fg);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px">W₁₂₁ = −1</text>
<line x1="57" y1="132" x2="155" y2="132" style="stroke:var(--fg-2);stroke-width:1.1"/>
<polygon points="155.0,132.0 149.0,135.0 149.0,129.0" style="fill:var(--fg-2)"/>
<text x="101.1" y="127" text-anchor="middle" style="fill:var(--fg);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px">W₁₂₂ = 1</text>
<line x1="192" y1="52" x2="295" y2="52" style="stroke:var(--fg-2);stroke-width:1.1"/>
<polygon points="295.0,52.0 289.0,55.0 289.0,49.0" style="fill:var(--fg-2)"/>
<text x="238.3" y="47" text-anchor="middle" style="fill:var(--fg);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px">W₂₁₁ = 2</text>
<line x1="189.8" y1="123.6" x2="297.6" y2="61.9" style="stroke:var(--fg-2);stroke-width:1.1"/>
<polygon points="297.6,61.9 293.9,67.5 290.9,62.3" style="fill:var(--fg-2)"/>
<text x="209.2" y="107.5" text-anchor="middle" style="fill:var(--fg);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px">W₂₁₂ = −1</text>
<line x1="189.8" y1="60.4" x2="297.6" y2="122.1" style="stroke:var(--fg-2);stroke-width:1.1"/>
<polygon points="297.6,122.1 290.9,121.7 293.9,116.5" style="fill:var(--fg-2)"/>
<text x="209.2" y="67.5" text-anchor="middle" style="fill:var(--fg);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px">W₂₂₁ = 0</text>
<line x1="192" y1="132" x2="295" y2="132" style="stroke:var(--fg-2);stroke-width:1.1"/>
<polygon points="295.0,132.0 289.0,135.0 289.0,129.0" style="fill:var(--fg-2)"/>
<text x="238.3" y="127" text-anchor="middle" style="fill:var(--fg);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px">W₂₂₂ = 1</text>
<line x1="331.1" y1="57.5" x2="413.1" y2="85.5" style="stroke:var(--fg-2);stroke-width:1.1"/>
<polygon points="413.1,85.5 406.5,86.4 408.4,80.7" style="fill:var(--fg-2)"/>
<line x1="331.1" y1="126.5" x2="413.1" y2="98.5" style="stroke:var(--fg-2);stroke-width:1.1"/>
<polygon points="413.1,98.5 408.4,103.3 406.5,97.6" style="fill:var(--fg-2)"/>
<circle cx="40" cy="52" r="17" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="40" y="56" text-anchor="middle" style="font-size:9px;fill:var(--fg)">x₁</text>
<text x="40" y="83" text-anchor="middle" style="font-size:8.5px;fill:var(--fg)">x₁ = 1</text>
<circle cx="40" cy="132" r="17" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="40" y="136" text-anchor="middle" style="font-size:9px;fill:var(--fg)">x₂</text>
<text x="40" y="163" text-anchor="middle" style="font-size:8.5px;fill:var(--fg)">x₂ = 1</text>
<circle cx="175" cy="52" r="17" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="175" y="56" text-anchor="middle" style="font-size:10px;font-weight:700;fill:var(--fg)">σ</text>
<text x="175" y="29" text-anchor="middle" style="font-size:8.5px;fill:var(--fg)">a₁₁ → h₁₁</text>
<circle cx="175" cy="132" r="17" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="175" y="136" text-anchor="middle" style="font-size:10px;font-weight:700;fill:var(--fg)">σ</text>
<text x="175" y="163" text-anchor="middle" style="font-size:8.5px;fill:var(--fg)">a₁₂ → h₁₂</text>
<circle cx="315" cy="52" r="17" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="315" y="56" text-anchor="middle" style="font-size:10px;font-weight:700;fill:var(--fg)">O</text>
<text x="315" y="29" text-anchor="middle" style="font-size:8.5px;fill:var(--fg)">a₂₁ → ŷ₁</text>
<circle cx="315" cy="132" r="17" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="315" y="136" text-anchor="middle" style="font-size:10px;font-weight:700;fill:var(--fg)">O</text>
<text x="315" y="163" text-anchor="middle" style="font-size:8.5px;fill:var(--fg)">a₂₂ → ŷ₂</text>
<circle cx="432" cy="92" r="17" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="432" y="97" text-anchor="middle" style="font-size:13px;font-weight:700;fill:var(--fg)">𝓛</text>
<text x="175" y="187" text-anchor="middle" style="fill:var(--fg-2);font-size:8.5px">hidden layer 1 (sigmoid)</text>
<text x="315" y="187" text-anchor="middle" style="fill:var(--fg-2);font-size:8.5px">output layer 2</text>
</svg>
<p class="fig-cap">Running example: x = (1, 1), no biases. W₁ = [[1, 0], [−1, 1]], W₂ = [[2, −1], [0, 1]]; row j = weights into neuron j. W<sub>ijk</sub> = layer i, to neuron j, from neuron k.</p>
</div>

> [!TIP]
> **Habit:** write $a$, $h$ and $\sigma'$ for every neuron *before* any backward step. Every backward factor is then read straight off this table.

### 2.1 Forward pass, line by line

| Quantity | Working | Value |
|---|---|---|
| $a_{11}$ | $W_{111}x_1+W_{112}x_2 = 1\cdot1+0\cdot1$ | $1$ |
| $a_{12}$ | $W_{121}x_1+W_{122}x_2 = (-1)\cdot1+1\cdot1$ | $0$ |
| $h_{11}$ | $\sigma(1)$ | $0.7311$ |
| $h_{12}$ | $\sigma(0)$ | $0.5$ |
| $\sigma'(a_{11})$ | $h_{11}(1-h_{11}) = 0.7311\times0.2689$ | $0.1966$ |
| $\sigma'(a_{12})$ | $0.5\times0.5$ | $0.25$ |
| $a_{21}$ | $2(0.7311)+(-1)(0.5)$ | $0.9621$ |
| $a_{22}$ | $0\cdot(0.7311)+1\cdot(0.5)$ | $0.5$ |

## 3. Case A: sigmoid hidden, softmax output, cross-entropy (true class $\ell=1$)

### 3.1 Output questions

| Asked | Working | Answer |
|---|---|---|
| Exponentials | $e^{0.9621},\ e^{0.5}$; sum | $2.6172,\ 1.6487;\ 4.2660$ |
| $\hat y$ | $2.6172/4.2660,\ 1.6487/4.2660$ | $(0.6135,\ 0.3865)$ |
| Predicted class | $\arg\max\hat y$ | class 1 |
| Loss $\Lc$ | $-\ln\hat y_\ell=-\ln0.6135$ | $0.4885$ |
| $\pd{\Lc}{\hat y}$ | $-e_\ell/\hat y_\ell$ | $(-1.630,\ 0)$ |
| $\delta_2=\pd{\Lc}{a_2}$ | $\hat y-e_1=(0.6135-1,\ 0.3865-0)$ | $(-0.3865,\ 0.3865)$ |

> [!NOTE]
> Check: $\delta_2$ sums to 0. Only the true class's entry is negative, so gradient descent raises the true logit and lowers the others. **Output rule used:** softmax + CE gives $\delta_2=\hat y-e_\ell$, with **no $\sigma'$ factor** at the output.

### 3.2 Output-layer weight $\pd{\Lc}{W_{211}}$ (one path)

The path is $W_{211}\to a_{21}\to\Lc$.

<div class="fig" role="img" aria-label="Single path from W211 to the loss">
<svg viewBox="0 0 470 192" width="658" style="font-family:var(--font)" aria-hidden="true">
<line x1="57" y1="52" x2="155" y2="52" style="stroke:var(--muted);stroke-width:1.1"/>
<polygon points="155.0,52.0 149.0,55.0 149.0,49.0" style="fill:var(--muted)"/>
<text x="101.1" y="47" text-anchor="middle" style="fill:var(--muted);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px">W₁₁₁ = 1</text>
<line x1="54.6" y1="123.3" x2="157.8" y2="62.2" style="stroke:var(--muted);stroke-width:1.1"/>
<polygon points="157.8,62.2 154.2,67.8 151.1,62.7" style="fill:var(--muted)"/>
<text x="73.2" y="107.3" text-anchor="middle" style="fill:var(--muted);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px">W₁₁₂ = 0</text>
<line x1="54.6" y1="60.7" x2="157.8" y2="121.8" style="stroke:var(--muted);stroke-width:1.1"/>
<polygon points="157.8,121.8 151.1,121.3 154.2,116.2" style="fill:var(--muted)"/>
<text x="73.2" y="67.7" text-anchor="middle" style="fill:var(--muted);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px">W₁₂₁ = −1</text>
<line x1="57" y1="132" x2="155" y2="132" style="stroke:var(--muted);stroke-width:1.1"/>
<polygon points="155.0,132.0 149.0,135.0 149.0,129.0" style="fill:var(--muted)"/>
<text x="101.1" y="127" text-anchor="middle" style="fill:var(--muted);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px">W₁₂₂ = 1</text>
<line x1="192" y1="52" x2="295" y2="52" style="stroke:var(--blue-ink);stroke-width:2.6"/>
<polygon points="295.0,52.0 289.0,55.0 289.0,49.0" style="fill:var(--blue-ink)"/>
<text x="238.3" y="47" text-anchor="middle" style="fill:var(--fg);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px;font-weight:700">W₂₁₁ = 2</text>
<line x1="189.8" y1="123.6" x2="297.6" y2="61.9" style="stroke:var(--muted);stroke-width:1.1"/>
<polygon points="297.6,61.9 293.9,67.5 290.9,62.3" style="fill:var(--muted)"/>
<text x="209.2" y="107.5" text-anchor="middle" style="fill:var(--muted);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px">W₂₁₂ = −1</text>
<line x1="189.8" y1="60.4" x2="297.6" y2="122.1" style="stroke:var(--muted);stroke-width:1.1"/>
<polygon points="297.6,122.1 290.9,121.7 293.9,116.5" style="fill:var(--muted)"/>
<text x="209.2" y="67.5" text-anchor="middle" style="fill:var(--muted);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px">W₂₂₁ = 0</text>
<line x1="192" y1="132" x2="295" y2="132" style="stroke:var(--muted);stroke-width:1.1"/>
<polygon points="295.0,132.0 289.0,135.0 289.0,129.0" style="fill:var(--muted)"/>
<text x="238.3" y="127" text-anchor="middle" style="fill:var(--muted);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px">W₂₂₂ = 1</text>
<line x1="331.1" y1="57.5" x2="413.1" y2="85.5" style="stroke:var(--blue-ink);stroke-width:2.6"/>
<polygon points="413.1,85.5 406.5,86.4 408.4,80.7" style="fill:var(--blue-ink)"/>
<line x1="331.1" y1="126.5" x2="413.1" y2="98.5" style="stroke:var(--muted);stroke-width:1.1"/>
<polygon points="413.1,98.5 408.4,103.3 406.5,97.6" style="fill:var(--muted)"/>
<circle cx="40" cy="52" r="17" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="40" y="56" text-anchor="middle" style="font-size:9px;fill:var(--fg)">x₁</text>
<text x="40" y="83" text-anchor="middle" style="font-size:8.5px;fill:var(--fg)">x₁ = 1</text>
<circle cx="40" cy="132" r="17" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="40" y="136" text-anchor="middle" style="font-size:9px;fill:var(--fg)">x₂</text>
<text x="40" y="163" text-anchor="middle" style="font-size:8.5px;fill:var(--fg)">x₂ = 1</text>
<circle cx="175" cy="52" r="17" style="fill:var(--blue);stroke:var(--fg-2);stroke-width:1.8"/>
<text x="175" y="56" text-anchor="middle" style="font-size:10px;font-weight:700;fill:var(--fg)">σ</text>
<text x="175" y="29" text-anchor="middle" style="font-size:8.5px;fill:var(--fg)">a₁₁ → h₁₁</text>
<circle cx="175" cy="132" r="17" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="175" y="136" text-anchor="middle" style="font-size:10px;font-weight:700;fill:var(--fg)">σ</text>
<text x="175" y="163" text-anchor="middle" style="font-size:8.5px;fill:var(--fg)">a₁₂ → h₁₂</text>
<circle cx="315" cy="52" r="17" style="fill:var(--blue);stroke:var(--fg-2);stroke-width:1.8"/>
<text x="315" y="56" text-anchor="middle" style="font-size:10px;font-weight:700;fill:var(--fg)">O</text>
<text x="315" y="29" text-anchor="middle" style="font-size:8.5px;fill:var(--fg)">a₂₁ → ŷ₁</text>
<circle cx="315" cy="132" r="17" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="315" y="136" text-anchor="middle" style="font-size:10px;font-weight:700;fill:var(--fg)">O</text>
<text x="315" y="163" text-anchor="middle" style="font-size:8.5px;fill:var(--fg)">a₂₂ → ŷ₂</text>
<circle cx="432" cy="92" r="17" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="432" y="97" text-anchor="middle" style="font-size:13px;font-weight:700;fill:var(--fg)">𝓛</text>
<text x="175" y="187" text-anchor="middle" style="fill:var(--fg-2);font-size:8.5px">hidden layer 1 (sigmoid)</text>
<text x="315" y="187" text-anchor="middle" style="fill:var(--fg-2);font-size:8.5px">output layer 2</text>
</svg>
<p class="fig-cap">Path for ∂𝓛/∂W₂₁₁: one path, W₂₁₁ → a₂₁ → 𝓛.</p>
</div>


$$
\pd{\Lc}{W_{211}}=\pd{\Lc}{a_{21}}\pd{a_{21}}{W_{211}}=\delta_{21}\,h_{11}=(-0.3865)(0.7311)=\mathbf{-0.2825}
$$

The rest of the row follow the same rule: $\delta_{21}h_{12}=-0.1932$, $\delta_{22}h_{11}=0.2825$, $\delta_{22}h_{12}=0.1932$.

$$
\nabla W_2=\delta_2 h_1^{\top}=\begin{bmatrix}-0.2825&-0.1932\\0.2825&0.1932\end{bmatrix},\qquad
\nabla b_2=\delta_2=(-0.3865,\ 0.3865)
$$

### 3.3 Hidden-layer weight $\pd{\Lc}{W_{111}}$ (two paths, added)

$W_{111}\to a_{11}\to h_{11}$, and then $h_{11}$ feeds **both** outputs.

<div class="fig" role="img" aria-label="Two paths from W111 to the loss">
<svg viewBox="0 0 470 192" width="658" style="font-family:var(--font)" aria-hidden="true">
<line x1="57" y1="52" x2="155" y2="52" style="stroke:var(--blue-ink);stroke-width:2.6"/>
<polygon points="155.0,52.0 149.0,55.0 149.0,49.0" style="fill:var(--blue-ink)"/>
<text x="101.1" y="47" text-anchor="middle" style="fill:var(--fg);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px;font-weight:700">W₁₁₁ = 1</text>
<line x1="54.6" y1="123.3" x2="157.8" y2="62.2" style="stroke:var(--muted);stroke-width:1.1"/>
<polygon points="157.8,62.2 154.2,67.8 151.1,62.7" style="fill:var(--muted)"/>
<text x="73.2" y="107.3" text-anchor="middle" style="fill:var(--muted);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px">W₁₁₂ = 0</text>
<line x1="54.6" y1="60.7" x2="157.8" y2="121.8" style="stroke:var(--muted);stroke-width:1.1"/>
<polygon points="157.8,121.8 151.1,121.3 154.2,116.2" style="fill:var(--muted)"/>
<text x="73.2" y="67.7" text-anchor="middle" style="fill:var(--muted);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px">W₁₂₁ = −1</text>
<line x1="57" y1="132" x2="155" y2="132" style="stroke:var(--muted);stroke-width:1.1"/>
<polygon points="155.0,132.0 149.0,135.0 149.0,129.0" style="fill:var(--muted)"/>
<text x="101.1" y="127" text-anchor="middle" style="fill:var(--muted);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px">W₁₂₂ = 1</text>
<line x1="192" y1="52" x2="295" y2="52" style="stroke:var(--blue-ink);stroke-width:2.6"/>
<polygon points="295.0,52.0 289.0,55.0 289.0,49.0" style="fill:var(--blue-ink)"/>
<text x="238.3" y="47" text-anchor="middle" style="fill:var(--fg);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px;font-weight:700">W₂₁₁ = 2</text>
<line x1="189.8" y1="123.6" x2="297.6" y2="61.9" style="stroke:var(--muted);stroke-width:1.1"/>
<polygon points="297.6,61.9 293.9,67.5 290.9,62.3" style="fill:var(--muted)"/>
<text x="209.2" y="107.5" text-anchor="middle" style="fill:var(--muted);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px">W₂₁₂ = −1</text>
<line x1="189.8" y1="60.4" x2="297.6" y2="122.1" style="stroke:var(--blue-ink);stroke-width:2.6"/>
<polygon points="297.6,122.1 290.9,121.7 293.9,116.5" style="fill:var(--blue-ink)"/>
<text x="209.2" y="67.5" text-anchor="middle" style="fill:var(--fg);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px;font-weight:700">W₂₂₁ = 0</text>
<line x1="192" y1="132" x2="295" y2="132" style="stroke:var(--muted);stroke-width:1.1"/>
<polygon points="295.0,132.0 289.0,135.0 289.0,129.0" style="fill:var(--muted)"/>
<text x="238.3" y="127" text-anchor="middle" style="fill:var(--muted);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px">W₂₂₂ = 1</text>
<line x1="331.1" y1="57.5" x2="413.1" y2="85.5" style="stroke:var(--blue-ink);stroke-width:2.6"/>
<polygon points="413.1,85.5 406.5,86.4 408.4,80.7" style="fill:var(--blue-ink)"/>
<line x1="331.1" y1="126.5" x2="413.1" y2="98.5" style="stroke:var(--blue-ink);stroke-width:2.6"/>
<polygon points="413.1,98.5 408.4,103.3 406.5,97.6" style="fill:var(--blue-ink)"/>
<circle cx="40" cy="52" r="17" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="40" y="56" text-anchor="middle" style="font-size:9px;fill:var(--fg)">x₁</text>
<text x="40" y="83" text-anchor="middle" style="font-size:8.5px;fill:var(--fg)">x₁ = 1</text>
<circle cx="40" cy="132" r="17" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="40" y="136" text-anchor="middle" style="font-size:9px;fill:var(--fg)">x₂</text>
<text x="40" y="163" text-anchor="middle" style="font-size:8.5px;fill:var(--fg)">x₂ = 1</text>
<circle cx="175" cy="52" r="17" style="fill:var(--blue);stroke:var(--fg-2);stroke-width:1.8"/>
<text x="175" y="56" text-anchor="middle" style="font-size:10px;font-weight:700;fill:var(--fg)">σ</text>
<text x="175" y="29" text-anchor="middle" style="font-size:8.5px;fill:var(--fg)">a₁₁ → h₁₁</text>
<circle cx="175" cy="132" r="17" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="175" y="136" text-anchor="middle" style="font-size:10px;font-weight:700;fill:var(--fg)">σ</text>
<text x="175" y="163" text-anchor="middle" style="font-size:8.5px;fill:var(--fg)">a₁₂ → h₁₂</text>
<circle cx="315" cy="52" r="17" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="315" y="56" text-anchor="middle" style="font-size:10px;font-weight:700;fill:var(--fg)">O</text>
<text x="315" y="29" text-anchor="middle" style="font-size:8.5px;fill:var(--fg)">a₂₁ → ŷ₁</text>
<circle cx="315" cy="132" r="17" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="315" y="136" text-anchor="middle" style="font-size:10px;font-weight:700;fill:var(--fg)">O</text>
<text x="315" y="163" text-anchor="middle" style="font-size:8.5px;fill:var(--fg)">a₂₂ → ŷ₂</text>
<circle cx="432" cy="92" r="17" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="432" y="97" text-anchor="middle" style="font-size:13px;font-weight:700;fill:var(--fg)">𝓛</text>
<text x="175" y="187" text-anchor="middle" style="fill:var(--fg-2);font-size:8.5px">hidden layer 1 (sigmoid)</text>
<text x="315" y="187" text-anchor="middle" style="fill:var(--fg-2);font-size:8.5px">output layer 2</text>
</svg>
<p class="fig-cap">Paths for ∂𝓛/∂W₁₁₁: W₁₁₁ → a₁₁ → h₁₁, then h₁₁ feeds both outputs, so two paths reach 𝓛 and are added.</p>
</div>


$$
\pd{\Lc}{W_{111}}=\Bigl[\pd{\Lc}{a_{21}}\pd{a_{21}}{h_{11}}+\pd{\Lc}{a_{22}}\pd{a_{22}}{h_{11}}\Bigr]\pd{h_{11}}{a_{11}}\pd{a_{11}}{W_{111}}
$$

| Step | Working | Value |
|---|---|---|
| $\pd{\Lc}{h_{11}}$ | $\delta_{21}W_{211}+\delta_{22}W_{221}=(-0.3865)(2)+(0.3865)(0)$ (column 1 of $W_2$ $\cdot\,\delta_2$) | $-0.7730$ |
| $\sigma'(a_{11})$ | from the forward table | $0.1966$ |
| $\delta_{11}$ | $-0.7730\times0.1966$ | $-0.1520$ |
| $\pd{a_{11}}{W_{111}}$ | $x_1$ | $1$ |
| $\pd{\Lc}{W_{111}}$ | $-0.1520\times1$ | $\mathbf{-0.1520}$ |

**The other hidden neuron.** $\pd{\Lc}{h_{12}}=\delta_{21}W_{212}+\delta_{22}W_{222}=(-0.3865)(-1)+(0.3865)(1)=0.7730$, so $\delta_{12}=0.7730\times0.25=0.1932$. Then $\pd{\Lc}{W_{121}}=0.1932$, $\pd{\Lc}{W_{112}}=\delta_{11}x_2=-0.1520$, $\pd{\Lc}{W_{122}}=0.1932$.

$$
\nabla W_1=\delta_1x^{\top}=\begin{bmatrix}-0.1520&-0.1520\\0.1932&0.1932\end{bmatrix},\quad
\nabla b_1=\delta_1=(-0.1520,\ 0.1932)
$$

$$
\pd{\Lc}{x}=W_1^{\top}\delta_1=\bigl(1(-0.1520)+(-1)(0.1932),\ 0+1(0.1932)\bigr)=(-0.3452,\ 0.1932)
$$

### 3.4 One gradient-descent step ($\eta=1$) and the new loss

$$
W_2\leftarrow W_2-\eta\nabla W_2=\begin{bmatrix}2.2825&-0.8068\\-0.2825&0.8068\end{bmatrix},\qquad
W_1\leftarrow W_1-\eta\nabla W_1=\begin{bmatrix}1.1520&0.1520\\-1.1932&0.8068\end{bmatrix}
$$

Re-running the forward pass gives $\Lc=\mathbf{0.2275}$ (it was $0.4885$). With $\eta=0.5$ it is $0.3360$.

## 4. Case B: sigmoid outputs with ½ squared error (target $y=(1,0)$)

| Asked | Working | Answer |
|---|---|---|
| $\hat y$ | $\sigma(a_2)=(\sigma(0.9621),\sigma(0.5))$ | $(0.7235,\ 0.6225)$ |
| Loss | $\tfrac12[(0.7235-1)^2+(0.6225-0)^2]=\tfrac12(0.0765+0.3875)$ | $0.2319$ |
| $\pd{\Lc}{\hat y}$ | $\hat y-y$ | $(-0.2765,\ 0.6225)$ |
| $\pd{\hat y}{a_2}$ | $\hat y(1-\hat y)$ | $(0.2000,\ 0.2350)$ |
| $\delta_2$ | $(\hat y-y)\odot\hat y(1-\hat y)$ | $(-0.0553,\ 0.1463)$ |

> [!WARNING]
> Loss written **without** the ½ means **double every number**. Loss averaged over the $k=2$ outputs, $\frac1k\sum(\hat y-y)^2$, means multiply the ½-version by $2/k=1$. Read the loss before computing anything.

> [!NOTE]
> Compare Case A: same network and target, but the extra $\hat y(1-\hat y)$ factor makes the output error about **7× smaller** here ($-0.055$ vs $-0.387$). This is why classification uses cross-entropy.

**Gradients with chains.**

- $\pd{\Lc}{W_{211}}=\pd{\Lc}{\hat y_1}\pd{\hat y_1}{a_{21}}\pd{a_{21}}{W_{211}}=(-0.2765)(0.2000)(0.7311)=\mathbf{-0.0404}$
- $\pd{\Lc}{W_{222}}=(0.6225)(0.2350)(0.5)=\mathbf{0.0731}$
- $\pd{\Lc}{h_{11}}=\delta_{21}W_{211}+\delta_{22}W_{221}=(-0.0553)(2)+(0.1463)(0)=-0.1106$, so $\delta_{11}=-0.1106\times0.1966=-0.0217$ and $\pd{\Lc}{W_{111}}=\mathbf{-0.0217}$
- $\pd{\Lc}{h_{12}}=(-0.0553)(-1)+(0.1463)(1)=0.2016$, so $\delta_{12}=0.2016\times0.25=0.0504$ and $\pd{\Lc}{W_{121}}=\mathbf{0.0504}$

$$
\nabla W_2=\begin{bmatrix}-0.0404&-0.0276\\0.1069&0.0731\end{bmatrix},\qquad
\nabla W_1=\begin{bmatrix}-0.0217&-0.0217\\0.0504&0.0504\end{bmatrix}
$$

## 5. Case C: regression, linear single output, ½ squared error (target $y=2$)

Single-output version, used for regression and binary classification: $z=v_1h_{11}+v_2h_{12}$ with $v=(2,-1)$; same $W_1$ and $x$.

<div class="fig" role="img" aria-label="Single-output network for regression and binary classification">
<svg viewBox="0 0 470 192" width="658" style="font-family:var(--font)" aria-hidden="true">
<line x1="57" y1="52" x2="155" y2="52" style="stroke:var(--fg-2);stroke-width:1.1"/>
<polygon points="155.0,52.0 149.0,55.0 149.0,49.0" style="fill:var(--fg-2)"/>
<text x="101.1" y="47" text-anchor="middle" style="fill:var(--fg);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px">W₁₁₁ = 1</text>
<line x1="54.6" y1="123.3" x2="157.8" y2="62.2" style="stroke:var(--fg-2);stroke-width:1.1"/>
<polygon points="157.8,62.2 154.2,67.8 151.1,62.7" style="fill:var(--fg-2)"/>
<text x="73.2" y="107.3" text-anchor="middle" style="fill:var(--fg);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px">W₁₁₂ = 0</text>
<line x1="54.6" y1="60.7" x2="157.8" y2="121.8" style="stroke:var(--fg-2);stroke-width:1.1"/>
<polygon points="157.8,121.8 151.1,121.3 154.2,116.2" style="fill:var(--fg-2)"/>
<text x="73.2" y="67.7" text-anchor="middle" style="fill:var(--fg);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px">W₁₂₁ = −1</text>
<line x1="57" y1="132" x2="155" y2="132" style="stroke:var(--fg-2);stroke-width:1.1"/>
<polygon points="155.0,132.0 149.0,135.0 149.0,129.0" style="fill:var(--fg-2)"/>
<text x="101.1" y="127" text-anchor="middle" style="fill:var(--fg);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px">W₁₂₂ = 1</text>
<line x1="191.3" y1="56.7" x2="295.8" y2="86.5" style="stroke:var(--fg-2);stroke-width:1.1"/>
<polygon points="295.8,86.5 289.2,87.7 290.9,82.0" style="fill:var(--fg-2)"/>
<text x="238.3" y="66.1" text-anchor="middle" style="fill:var(--fg);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px">v₁ = 2</text>
<line x1="191.3" y1="127.3" x2="295.8" y2="97.5" style="stroke:var(--fg-2);stroke-width:1.1"/>
<polygon points="295.8,97.5 290.9,102.0 289.2,96.3" style="fill:var(--fg-2)"/>
<text x="238.3" y="108.9" text-anchor="middle" style="fill:var(--fg);stroke:var(--surface);stroke-width:3;paint-order:stroke;font-size:9.3px">v₂ = −1</text>
<line x1="332" y1="92" x2="412" y2="92" style="stroke:var(--fg-2);stroke-width:1.1"/>
<polygon points="412.0,92.0 406.0,95.0 406.0,89.0" style="fill:var(--fg-2)"/>
<circle cx="40" cy="52" r="17" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="40" y="56" text-anchor="middle" style="font-size:9px;fill:var(--fg)">x₁</text>
<text x="40" y="83" text-anchor="middle" style="font-size:8.5px;fill:var(--fg)">x₁ = 1</text>
<circle cx="40" cy="132" r="17" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="40" y="136" text-anchor="middle" style="font-size:9px;fill:var(--fg)">x₂</text>
<text x="40" y="163" text-anchor="middle" style="font-size:8.5px;fill:var(--fg)">x₂ = 1</text>
<circle cx="175" cy="52" r="17" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="175" y="56" text-anchor="middle" style="font-size:10px;font-weight:700;fill:var(--fg)">σ</text>
<text x="175" y="29" text-anchor="middle" style="font-size:8.5px;fill:var(--fg)">a₁₁ → h₁₁</text>
<circle cx="175" cy="132" r="17" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="175" y="136" text-anchor="middle" style="font-size:10px;font-weight:700;fill:var(--fg)">σ</text>
<text x="175" y="163" text-anchor="middle" style="font-size:8.5px;fill:var(--fg)">a₁₂ → h₁₂</text>
<circle cx="315" cy="92" r="17" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="315" y="96" text-anchor="middle" style="font-size:10px;font-weight:700;fill:var(--fg)">O</text>
<text x="315" y="123" text-anchor="middle" style="font-size:8.5px;fill:var(--fg)">z → ŷ</text>
<circle cx="432" cy="92" r="17" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="432" y="97" text-anchor="middle" style="font-size:13px;font-weight:700;fill:var(--fg)">𝓛</text>
<text x="175" y="187" text-anchor="middle" style="fill:var(--fg-2);font-size:8.5px">hidden layer 1 (sigmoid)</text>
<text x="315" y="187" text-anchor="middle" style="fill:var(--fg-2);font-size:8.5px">output layer 2</text>
</svg>
<p class="fig-cap">Single-output version: z = v₁h₁₁ + v₂h₁₂ with v = (2, −1); same W₁ and x.</p>
</div>


| Asked | Working | Answer |
|---|---|---|
| $\hat y=z$ | $v_1h_{11}+v_2h_{12}=2(0.7311)-0.5$ | $0.9621$ |
| Loss | $\tfrac12(0.9621-2)^2$ | $0.5386$ |
| $\delta=\pd{\Lc}{z}$ | $\hat y-y$ (linear output: $g'=1$) | $-1.0379$ |

- $\pd{\Lc}{v_1}=\delta\,h_{11}=(-1.0379)(0.7311)=\mathbf{-0.7588}$
- $\pd{\Lc}{v_2}=\delta\,h_{12}=(-1.0379)(0.5)=\mathbf{-0.5189}$
- $\pd{\Lc}{W_{111}}=\delta\cdot v_1\cdot\sigma'(a_{11})\cdot x_1=(-1.0379)(2)(0.1966)(1)=\mathbf{-0.4081}$ (one output, so one path, **no $\Sigma$**)
- $\pd{\Lc}{W_{121}}=\delta\cdot v_2\cdot\sigma'(a_{12})\cdot x_1=(-1.0379)(-1)(0.25)(1)=\mathbf{0.2595}$

> [!WARNING]
> $\pd{z}{h_{12}}=v_2=-1$ carries the minus sign. $\pd{a_{12}}{W_{121}}=x_1$ is just the input, **never** "$-x$".

## 6. Case D: binary classification, sigmoid single output, binary cross-entropy ($y=0$)

| Asked | Working | Answer |
|---|---|---|
| $z,\ \hat y$ | $z=0.9621$ (as Case C); $\hat y=\sigma(z)$ | $0.7235$ |
| Loss | $-[y\ln\hat y+(1-y)\ln(1-\hat y)]=-\ln(1-0.7235)$ | $1.2857$ |
| $\pd{\Lc}{\hat y}$ | $-y/\hat y+(1-y)/(1-\hat y)=1/0.2765$ | $3.617$ |
| $\pd{\hat y}{z}$ | $\hat y(1-\hat y)$ | $0.2000$ |
| $\delta=\pd{\Lc}{z}$ | $3.617\times0.2000$ (equals $\hat y-y$, the shortcut) | $0.7235$ |

> [!WARNING]
> With $y=0$ the loss is $-\ln(1-\hat y)$, **not** $-\ln\hat y$. Positive gradients here mean gradient descent lowers the weights and pushes $\hat y$ toward 0.

- $\pd{\Lc}{v_1}=\delta h_{11}=0.7235\times0.7311=\mathbf{0.5290}$, $\ \pd{\Lc}{v_2}=0.7235\times0.5=\mathbf{0.3618}$
- $\pd{\Lc}{W_{111}}=\delta\,v_1\,\sigma'(a_{11})\,x_1=0.7235\times2\times0.1966\times1=\mathbf{0.2845}$
- $\pd{\Lc}{W_{121}}=\delta\,v_2\,\sigma'(a_{12})\,x_1=0.7235\times(-1)\times0.25\times1=\mathbf{-0.1809}$

### 6.1 All four cases side by side

| Case | $\delta$ at output | $\pd{\Lc}{(\text{first output weight})}$ | $\pd{\Lc}{W_{111}}$ |
|---|---|---|---|
| A softmax + CE | $\hat y-e_\ell$ | $-0.2825$ | $-0.1520$ |
| B sigmoid + ½SE | $(\hat y-y)\hat y(1-\hat y)$ | $-0.0404$ | $-0.0217$ |
| C linear + ½SE | $\hat y-y$ | $-0.7588$ | $-0.4081$ |
| D sigmoid + BCE | $\hat y-y$ | $0.5290$ | $0.2845$ |

## 7. Table A: output error for every pair

$\delta_L=\pd{\Lc}{a_L}$ for each output function and loss.

| Output $O$ | Loss | $\delta_L$ | Notes |
|---|---|---|---|
| **Softmax** | **Cross-entropy** $-\ln\hat y_\ell$ | $\hat y-e_\ell$ | $k$ classes. Sums to 0. True-class entry is $\hat y_\ell-1$. |
| **Sigmoid** (1 output) | **Binary CE** | $\hat y-y$ | $\sigma'$ cancels the $1/\hat y$ from the log. |
| Sigmoid ($k$ outputs) | sum of $k$ BCEs | $\hat y-y$ element-wise | multi-label |
| **Linear** | **½ squared error** | $\hat y-y$ | No ½: $2(\hat y-y)$. Mean over $k$: $\tfrac2k(\hat y-y)$. Mean over $N$ examples: also $\div N$. |
| **Sigmoid** | **½ squared error** | $(\hat y-y)\odot\hat y(1-\hat y)$ | extra factor, so small gradient when saturated |
| Tanh | ½ squared error | $(\hat y-y)\odot(1-\hat y^2)$ | |
| ReLU | ½ squared error | $(\hat y-y)\odot\mathbb{1}[a_L>0]$ | |
| Softmax | ½ squared error | $J(\hat y-y)$, $J=\operatorname{diag}(\hat y)-\hat y\hat y^{\top}$ | $\delta_i=\hat y_i\bigl[(\hat y_i-y_i)-\sum_j\hat y_j(\hat y_j-y_j)\bigr]$ |

**Where these come from.**

$$
\begin{aligned}
\text{CE + softmax:}\quad & \pd{\Lc}{\hat y}=-\frac{e_\ell}{\hat y_\ell},\qquad \pd{\hat y_j}{a_i}=\hat y_j(\mathbb{1}[i=j]-\hat y_i)\\
&\Rightarrow\ \pd{\Lc}{a_i}=-\frac1{\hat y_\ell}\,\hat y_\ell(\mathbb{1}[i=\ell]-\hat y_i)=\hat y_i-\mathbb{1}[i=\ell]\\[4pt]
\text{BCE + sigmoid:}\quad & \pd{\Lc}{\hat y}=\frac{\hat y-y}{\hat y(1-\hat y)},\quad\times\ \sigma'=\hat y(1-\hat y)\ \Rightarrow\ \hat y-y
\end{aligned}
$$

| $g$ | $g'$ in terms of $h$ | max |
|---|---|---|
| sigmoid | $h(1-h)$ | $0.25$ at $a=0$ |
| tanh | $1-h^2$ | $1$ at $a=0$ |
| ReLU | $1$ if $a>0$, else $0$ | $1$ |
| linear | $1$ | $1$ |

| $a$ | 0 | 0.5 | 1 | $\ln3$ | 2 | 3 |
|---|---|---|---|---|---|---|
| $\sigma(a)$ | 0.5 | .622 | .731 | .75 | .881 | .953 |
| $\sigma'(a)$ | .25 | .235 | .197 | .1875 | .105 | .045 |
| $\tanh'(a)$ | 1 | .786 | .420 | .36 | .071 | .010 |

$\sigma(-a)=1-\sigma(a)$, and $\sigma'$ and $\tanh'$ are symmetric in $a$.

## 8. Output-side exam questions and how to answer them

| Question | Method | Example |
|---|---|---|
| Loss from given logits | softmax, then $-\ln$ of the true-class probability | Case A: $0.4885$ |
| Loss when all logits equal / all weights 0 | $\hat y=1/k\Rightarrow\Lc=\ln k$ (the input does not matter) | $k=4$: $1.386$ |
| Loss when output-layer rows are identical | equal logits give $\ln k$ (not "insufficient info") | $k=5$: $1.609$ |
| $\pd{\Lc}{\hat y}$ | CE: $-1/\hat y_\ell$ at $\ell$, 0 elsewhere · ½SE: $\hat y-y$ · BCE: $\frac{\hat y-y}{\hat y(1-\hat y)}$ | Case A: $(-1.630,\ 0)$ |
| $\pd{\Lc}{a_L}$ (output gradient) | Table A | Case A: $(-0.3865,\ 0.3865)$ |
| Which logit goes up after GD? | negative $\delta$ entries rise (true class); positive fall | $a_{21}$ rises |
| Logit needed for $\hat y_1=p$ | $e^{a_1}=\frac{p}{1-p}\times(\text{sum of other exponentials})$ | $a=[a_1,1,0]$, $p=0.6\Rightarrow1.72$ |
| Add $c$ to every logit | softmax unchanged, so loss and $\delta$ unchanged | |
| Loss after one update | update all $W$, re-run the forward pass | Case A, $\eta=1$: $0.2275$ |
| Prediction / accuracy | $\arg\max\hat y$ (softmax) or $\hat y\ge0.5$ (sigmoid) | Case D: $\hat y=.72\Rightarrow$ class 1 (wrong) |
| Valid output vector? | softmax: each in $(0,1)$, sums to 1 · sigmoid: each in $(0,1)$ | |

## 9. Shortcuts, zero cases and traps

### 9.1 Instant answers

- **$\hat y_\ell=1$** (softmax + CE) $\Rightarrow\delta_L=0\Rightarrow$ every gradient is 0.
- **Equal logits** $\Rightarrow\delta_L=1/k-e_\ell$ (true class $1/k-1$, others $1/k$).
- **$x_k=0$** $\Rightarrow$ column $k$ of $\nabla W_1$ is all zeros.
- **ReLU off** ($a\le0$) $\Rightarrow$ zero gradient for its incoming *and* outgoing weights.
- **$W_{i+1}=0$** $\Rightarrow\delta_i=0\Rightarrow$ earlier layers are frozen this step; $W_{i+1}$ itself still updates.
- **Identical neurons** $\Rightarrow$ identical (non-zero) gradients $\Rightarrow$ they stay identical.
- **Bias gradient** equals the $\delta$ of that neuron (the sender activation is 1).
- **Cancellation:** if column $j$ of $W_{i+1}$ dotted with $\delta_{i+1}$ is 0, then $\delta_{i,j}=0$.
- **Deep scalar chain:** $\pd{\Lc}{w_i}=\delta_L\times\prod(\text{weight}\times\text{slope})$ for each layer crossed, $\times\,h_{i-1}$. It shrinks by at most $0.25\lvert w\rvert$ per sigmoid layer.
- **Paths** from $x_k$ to $\Lc$ equal the product of the widths of all later layers.

### 9.2 Traps

> [!CAUTION]
> - Going back uses the **column** of $W$ (the transpose), not the row.
> - $\delta_{i-1}$ uses $g'$ of layer $i-1$, the layer you are *entering*.
> - **No** extra $\sigma'$ at a softmax + CE or sigmoid + BCE output.
> - ½ or not; sum or mean over outputs/examples (factors $2$, $1/k$, $1/N$).
> - $W_{ijk}$: *to* $j$, *from* $k$. Bias is index 0 when $x_0=1$.
> - Minus signs live in the weight values, never in $\pd{a}{W}$ = input.
> - Keep 4 decimals in the forward pass; answer ranges are narrow.
> - "New weight" is $W-\eta\times\text{gradient}$; "gradient" alone is not the update.

> [!EXAMPLE]
> **Exam routine.** Forward table ($a$, $h$, $\sigma'$) $\to$ $\delta_L$ from Table A $\to$ output weight $=\delta\times$ sender $\to$ hidden: $\delta_{i,j}=\sigma'\times(\text{column }j\text{ of }W_{i+1})\cdot\delta_{i+1}$ $\to$ $\times$ sender $\to$ sign, zero and shape checks.
