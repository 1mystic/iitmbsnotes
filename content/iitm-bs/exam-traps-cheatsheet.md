---
title: Deep Learning · Quiz 1 Exam Traps Cheat Sheet (Weeks 1–4)
summary: Quiz 1 (Weeks 1–4) in one page: the slips that cost marks, key formulas, true/false verdicts, question variants from past papers, numbers to know and a 20-question self-test.
tags: [deep-learning, quiz-1, revision]
color: red
order: 5
---

# Exam traps cheat-sheet

> [!CAUTION]
> Read the question for the **number of inputs**, the **loss convention** (½ or not, sum or mean) and the **update convention** before you reach for a formula.

## Rapid-fire exam traps

- **[!]** $\ge0$ vs $>0$ decides what happens at $\mathbf{w}^\top\mathbf{x}=0$.
- **[!]** Is the point actually misclassified *before* you update?
- **[!]** 0/1 labels (two rules) or $\pm1$ ($\mathbf{w}+y\mathbf{x}$)?
- **[!]** Bias present? $x_0=1$? Counted in the parameters?
- **[!]** Loss with ½ or without? Sum or mean?
- **[!]** Transpose $W$ when going backward.
- **[!]** $\sigma'=h(1-h)$ and $\tanh'=1-h^2$. Don't swap them.
- **[!]** Equal output rows give $\ln k$, whatever the input.
- **[!]** Momentum: is $\eta$ inside $u$ or outside? Sign $+$ or $-$?
- **[!]** NAG: look-ahead is $w-\gamma u_{t-1}$, using the formula *as printed*.
- **[!]** Vanilla GD is **1** update per epoch, not $N$.
- **[!]** Exact (perceptron, Boolean) vs approximate (sigmoid, continuous).
- **[!]** A partial last batch counts unless the question says it is dropped.
- **[!]** Schedule index starts at 0, so the last update is $T-1$.
- **[!]** Interval answers: closed at the firing row, open at the non-firing row.
- **[!]** "Always", "never", "single … all" statements are usually false.

## Week 1: neurons, perceptron, PLA

### History and biology

| When | Event and why it matters |
|---|---|
| 1870s–1900s | Reticular theory (Golgi) vs **neuron doctrine** (Cajal). The doctrine wins and inspires artificial neurons |
| 1943 | **McCulloch & Pitts** neuron: Boolean threshold unit, **no learning** |
| 1958 | **Rosenblatt perceptron**: real weights, **learned** by PLA |
| 1969 | **Minsky & Papert**: one perceptron can't do XOR, leading to the AI winter |
| 1986 | **Backpropagation** popularised (Rumelhart, Hinton, Williams) |
| 1989 | **Universal approximation theorem**: 1 hidden layer of sigmoids approximates any continuous function |
| 2006 | Unsupervised layer-wise **pre-training** (Hinton), the deep revival |
| 2012 → | AlexNet / ImageNet, GPUs, better optimisers (Adam…) and activations (ReLU…) |

| Biological part | Role | Artificial |
|---|---|---|
| Dendrites | receive signals | inputs $x_i$ |
| Synapse | connection strength | weights $w_i$ |
| **Soma** | **processes / integrates**, decides to fire | $g$ (sum) + $f$ (threshold) |
| Axon | carries output | output $y$ |

**[!]** "Which part processes information?" is the **soma**, not the dendrites (receive) or the synapse (connect).

### McCulloch–Pitts (MP) neuron

$g(\mathbf{x})=\sum x_i$ with $x_i\in\{0,1\}$ and all weights effectively 1. The neuron outputs $y=1$ iff $g(\mathbf{x})\ge\theta$ **and no inhibitory input is 1** (one active inhibitory input forces $y=0$). The boundary $\sum x_i=\theta$ is a hyperplane, so only linearly separable functions are possible.

| Function ($n$ inputs) | Wiring | $\theta$ |
|---|---|---|
| AND | all excitatory | $n$ |
| OR | all excitatory | $1$ |
| NOR | all **inhibitory** | $0$ |
| $x_1\wedge\neg x_2$ | $x_1$ excitatory, $x_2$ inhibitory | $1$ |
| Constant 1 / constant 0 | excitatory | $0$ / $>n$ |
| Chained ANDs $\text{AND}(\text{AND}(x_1,x_2),x_3)\dots$ | equals one AND neuron | $n$ |
| XOR, XNOR, NAND | impossible with one MP neuron | |

**Counting firing tuples** (all excitatory): $\#\text{fire}(\theta)=\sum_{k=\theta}^{n}\binom nk$ and $\#\text{zeros}=2^n-\#\text{fire}$.

| $n$ | $\binom nk$, $k=0..n$ | $\#$fire for $\theta=0,1,2,\dots$ |
|:---:|---|---|
| 4 | 1 4 6 4 1 | 16 15 11 5 1 0 |
| 5 | 1 5 10 10 5 1 | 32 31 26 16 6 1 0 |
| 6 | 1 6 15 20 15 6 1 | 64 63 57 42 22 7 1 0 |
| 7 | 1 7 21 35 35 21 7 1 | 128 127 120 99 64 29 8 1 0 |

- **[!]** A count not in the list means **no $\theta$** (answer $-1$). $\theta>n$ never fires.
- With 1 inhibitory input among $n$: it must be 0, so count over the other $n-1$ inputs.
- **Images ($5\times5$ is 25 inputs):** an all-excitatory neuron sees only the **number of black pixels**. With class-1 count $c_1$ and class-0 count $c_0$, a valid $\theta$ satisfies $c_0<\theta\le c_1$. If $c_1<c_0$ it is impossible without inhibitory inputs.
- With both of 2 inputs connected, one MP neuron gives only **9 of the 16** two-input functions ($0$, $1$, OR, AND, $\neg x_1$, $\neg x_2$, $x_1\wedge\neg x_2$, $\neg x_1\wedge x_2$, NOR).

| MP statement | Verdict |
|---|---|
| Learns $\theta$ from data | F |
| Inputs are Boolean | T |
| Must have inhibitory inputs to implement a Boolean function | F |
| Always a linear decision boundary | T |
| One neuron does AND and OR simultaneously | F |
| A single MP neuron represents all linearly separable functions | F |
| Every linearly separable function has *some* MP neuron | T |
| Networks of MP neurons are more powerful | T |

**Geometry.** Inputs are corners of the $n$-cube $\{0,1\}^n$ and the plane $\sum x_i=\theta$ cuts it. Linearly separable functions: $n=1$: 4 of 4 · $n=2$: **14 of 16** · $n=3$: **104 of 256**. Most functions are **not** separable as $n$ grows.

| | MP neuron | Perceptron | Sigmoid neuron |
|---|---|---|---|
| Inputs | Boolean | real | real |
| Weights | fixed (1), inhibitory veto | real, learned | real, learned |
| Output | 0/1 step | 0/1 step | $(0,1)$ smooth |
| Learning | none (hand-set $\theta$) | PLA | gradient descent |
| Boundary | linear | linear | linear (one neuron) |

### Counting and thresholds (basics)

**[!]** The number of Boolean functions of $n$ inputs is $2^{2^n}$, not $2^n$ and not $n^2$.

| Inputs $n$ | Wrong answer | Right answer |
|:---:|:---:|:---:|
| 2 | 4 | 16 |
| 3 | 8 | 256 |
| 4 | 16 | 65 536 |

**[!]** An MP neuron fires when the sum is **greater than or equal to** $\theta$. An off-by-one on the inequality flips AND and OR.

**[!]** In the perceptron, bias $b=-\theta$. Moving the threshold across the inequality changes its sign.

### Perceptron

$y=1$ iff $\sum_{i=1}^n w_ix_i\ge\theta$, which with $x_0=1$ and $w_0=-\theta$ is $y=1$ iff $\mathbf{w}^\top\mathbf{x}\ge0$. Inputs may be real; only the output is binary.

<div class="fig" role="img" aria-label="Perceptron decision boundary perpendicular to w">
<svg viewBox="0 0 300 118" width="600" style="font-family:var(--font)" aria-hidden="true">
<line x1="26" y1="100" x2="294" y2="100" style="stroke:var(--fg-2);stroke-width:.8"/>
<line x1="26" y1="100" x2="26" y2="6" style="stroke:var(--fg-2);stroke-width:.8"/>
<line x1="64.3" y1="100" x2="64.3" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="64.3" y="109" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">-2</text>
<line x1="140.9" y1="100" x2="140.9" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="140.9" y="109" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">0</text>
<line x1="217.4" y1="100" x2="217.4" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="217.4" y="109" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">2</text>
<line x1="294" y1="100" x2="294" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="294" y="109" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">4</text>
<line x1="26" y1="85.5" x2="294" y2="85.5" style="stroke:var(--line);stroke-width:.5"/>
<text x="23" y="88.5" text-anchor="end" style="fill:var(--fg);font-size:7.5px">-2</text>
<line x1="26" y1="56.6" x2="294" y2="56.6" style="stroke:var(--line);stroke-width:.5"/>
<text x="23" y="59.6" text-anchor="end" style="fill:var(--fg);font-size:7.5px">0</text>
<line x1="26" y1="27.7" x2="294" y2="27.7" style="stroke:var(--line);stroke-width:.5"/>
<text x="23" y="30.7" text-anchor="end" style="fill:var(--fg);font-size:7.5px">2</text>
<polygon points="26,71.1 294,20.5 294,6 26,6" style="fill:var(--blue)"/>
<polyline points="26,71.1 294,20.5" style="fill:none;stroke:var(--blue-ink);stroke-width:1.8"/>
<circle cx="179.1" cy="27.7" r="3.6" style="fill:var(--fg-2)"/>
<circle cx="102.6" cy="42.2" r="3.6" style="fill:var(--fg-2)"/>
<rect x="214" y="67.7" width="6.8" height="6.8" style="fill:var(--surface);stroke:var(--fg-2);stroke-width:1.3"/>
<rect x="60.9" y="82.1" width="6.8" height="6.8" style="fill:var(--surface);stroke:var(--fg-2);stroke-width:1.3"/>
<rect x="252.3" y="38.8" width="6.8" height="6.8" style="fill:var(--surface);stroke:var(--fg-2);stroke-width:1.3"/>
<line x1="179.1" y1="42.2" x2="158.1" y2="26.2" style="stroke:var(--blue-ink);stroke-width:1.8"/>
<polygon points="158.1,26.2 164.7,27.5 161.1,32.3" style="fill:var(--blue-ink)"/>
<text x="29.8" y="13.2" text-anchor="start" style="fill:var(--fg);font-size:8px;font-weight:700">wᵀx ≥ 0 (class +)</text>
<text x="186.8" y="92.8" text-anchor="start" style="fill:var(--fg);font-size:8px">wᵀx = 0 ⟂ w</text>
<text x="161.9" y="25.5" text-anchor="start" style="fill:var(--fg);font-size:9px;font-weight:700">w</text>
</svg>
<p class="fig-cap">The boundary wᵀx = 0 is perpendicular to w; w points to the positive side. ● = +, □ = −.</p>
</div>


- **[!]** The weight vector $\mathbf{w}$ is *perpendicular* to the decision boundary $\mathbf{w}^\top\mathbf{x}=0$, not parallel to it. It points to the positive side.
- **[!]** XOR is not separable by *one* line, but two perceptrons in a layer solve it.
- **[?]** What is the smallest network that computes XOR?

**Bias range for a gate** (fires iff $w_0+w_1x_1+w_2x_2\ge0$). One inequality per row (output 0 means $<0$, output 1 means $\ge0$). Shortcut: $\max(\text{0-row sums})<-w_0\le\min(\text{1-row sums})$. If the max 0-row is $\ge$ the min 1-row, **no $w_0$ exists**.

- AND with $\mathbf{w}=(2,3)$: 0-rows $0,2,3$; 1-row $5$, so $\mathbf{-5\le w_0<-3}$.
- OR with negative weights, or NAND with positive weights, is **impossible**. NAND needs **negative** input weights and a positive bias.

> [!WARNING]
> The closed end comes from "$\ge$" (the fire row), the open end from "$<$" (the no-fire row). Read whether the rule is $\ge0$ or $>0$.

### Perceptron Learning Algorithm (PLA)

**[Exam]** $x\in P$ and $\mathbf{w}^\top\mathbf{x}<0\Rightarrow\mathbf{w}\leftarrow\mathbf{w}+\mathbf{x}$. $x\in N$ and $\mathbf{w}^\top\mathbf{x}\ge0\Rightarrow\mathbf{w}\leftarrow\mathbf{w}-\mathbf{x}$. With $\pm1$ labels: $\mathbf{w}\leftarrow\mathbf{w}+y\,\mathbf{x}$ **only on a mistake** (with rate $\eta$: $\mathbf{w}+\eta y\mathbf{x}$).

```python
if y * (w @ x) <= 0:
    w = w + y * x
```

- Each update changes $\mathbf{w}^\top\mathbf{x}$ (for that $\mathbf{x}$) by $\pm\lVert\mathbf{x}\rVert^2$.
- **Convergence theorem:** linearly separable data gives a finite number of updates. Not separable (XOR) means it never stops.
- Converged means a **full epoch with zero updates**. Re-check every point with the final $\mathbf{w}$.
- $\mathbf{w}=0$ makes every $\mathbf{w}^\top\mathbf{x}=0$, so everything is predicted **positive**; the first negative point triggers the update.
- The final $\mathbf{w}$ depends on **initialisation and visiting order**; any separator has zero error.
- No bias means the boundary passes through the origin, and the origin is always classed positive (the $\ge$ rule).
- Positive scaling of $\mathbf{w}$ changes nothing; $\mathbf{w}\to-\mathbf{w}$ flips every prediction (boundary points stay $+$).
- A line drawn without $\mathbf{w}$'s direction gives **insufficient information** to count errors.

**Why the update works.** A misclassified $x\in P$ has $\mathbf{w}^\top\mathbf{x}<0$ (angle $>90^\circ$). After $\mathbf{w}\leftarrow\mathbf{w}+\mathbf{x}$ we get $(\mathbf{w}+\mathbf{x})^\top\mathbf{x}=\mathbf{w}^\top\mathbf{x}+\lVert\mathbf{x}\rVert^2$, which is larger, so the angle shrinks toward $<90^\circ$. For $x\in N$ the angle grows. One update may not be enough if $\lVert\mathbf{x}\rVert^2$ is small.

**Convergence proof in four lines.** Normalise $\lVert p\rVert=1$ and negate the negatives (so every point needs $\mathbf{w}^\top p\ge0$). Let $\mathbf{w}^*$ be a unit separator with $\mathbf{w}^{*\top}p\ge\delta>0$.

1. Each update: $\mathbf{w}^{*\top}\mathbf{w}_{k+1}=\mathbf{w}^{*\top}\mathbf{w}_k+\mathbf{w}^{*\top}p\ge\dots\ge k\delta$.
2. $\lVert\mathbf{w}_{k+1}\rVert^2=\lVert\mathbf{w}_k\rVert^2+2\mathbf{w}_k^\top p+1\le\lVert\mathbf{w}_k\rVert^2+1$ (a mistake means $\mathbf{w}_k^\top p<0$), so $\lVert\mathbf{w}_k\rVert^2\le k$.
3. $\cos\beta=\mathbf{w}^{*\top}\mathbf{w}_k/\lVert\mathbf{w}_k\rVert\ge k\delta/\sqrt k=\sqrt k\,\delta$.
4. $\cos\beta\le1$ gives $\mathbf{k\le1/\delta^2}$ updates. General form: $k\le R^2/\gamma^2$ with $R=\max\lVert\mathbf{x}\rVert$ and margin $\gamma$.

A bigger margin $\delta$ means fewer updates; $\delta=0$ (not separable) gives no bound and may loop forever.

**Angle questions.** $\cos\alpha=\mathbf{w}^\top\mathbf{x}/(\lVert\mathbf{w}\rVert\lVert\mathbf{x}\rVert)$. We want $\alpha<90^\circ$ for $x\in P$ and $\alpha>90^\circ$ for $x\in N$.

- $\mathbf{w}=(2,1)$, $\mathbf{x}=(1,3)\in N$: $\mathbf{w}^\top\mathbf{x}=5\ge0$, so $\mathbf{w}\leftarrow(1,-2)$ and $\cos=-5/\sqrt{50}$, i.e. **135°**.
- $\mathbf{w}^\top\mathbf{x}=0$ with $x\in P$ is already correct: **no update, angle stays 90°**.
- "Angle between final and initial $\mathbf{w}$" needs only the two end vectors.
- **Feature map:** $+$ inside $x_2>x_1^2$, $-$ outside. Mapping to $(x_1^2,x_2)$ makes it a straight line, so PLA converges *after* the map, not before.

## Week 2: representation power, sigmoid neuron, gradient descent

### MLP representation power (perceptron networks)

- **#Boolean functions of $n$ inputs $=2^{2^n}$** ($n=0$: 2, $n=2$: 16, $n=3$: 256).
- **Any** Boolean function of $n$ inputs is **1 hidden layer of $2^n$ perceptrons + 1 output perceptron** (sufficient, not necessary). It is an exact representation; the catch is it is exponential in $n$.
- Course construction (inputs $\pm1$, $n=2$): hidden neuron $i$ has weights equal to its pattern's signs and **bias $-2$ ($=-n$)**, so it fires for **exactly one** input (one-hot). The output fires iff $w_i\ge w_0$ for the active neuron $i$, giving 4 independent conditions.
- XOR: $w_1<w_0$, $w_2\ge w_0$, $w_3\ge w_0$, $w_4<w_0$. Neurons with $w_i=0$ (where allowed) can be **pruned**.
- Free output weights mean any $w_0$ works. Fixed weights mean $w_0$ is an interval.
- Of the 16 two-input functions, only XOR and XNOR are not linearly separable.
- $n=3$ gives 8 hidden perceptrons, each with weights equal to one $\pm1$ pattern and bias $-3$; exactly one fires per input. Any of the 256 functions is a choice of which $w_i\ge w_0$.
- **XOR via OR + AND hidden units:** $h_1=\text{step}(x_1+x_2-0.5)$ (OR) and $h_2=\text{step}(x_1+x_2-1.5)$ (AND). Codes: $(0,0),(1,0),(1,1)$. With $y=\text{step}(w_0+w_1h_1+w_2h_2)$ we need $w_0<0$, $w_0+w_1\ge0$, $w_0+w_1+w_2<0$.

> [!WARNING]
> Check rows that don't involve the unknown first; if one already fails, the answer is "no value". An XOR network has 3 neurons and 2 lines but only **2 regions** (positive/negative).

### Sigmoid neuron

$\sigma(z)=\dfrac1{1+e^{-z}}$ with $z=\mathbf{w}^\top\mathbf{x}+b$; $\sigma'=\sigma(1-\sigma)\le\tfrac14$; $\sigma(-z)=1-\sigma(z)$. **Logit:** $\sigma(z)=p\Rightarrow z=\ln\frac p{1-p}$.

| $z$ | 0 | $\ln3=1.099$ | 1 | 2 | 3 | $-\ln3$ | $-2$ |
|---|---|---|---|---|---|---|---|
| $\sigma(z)$ | 0.5 | 0.75 | 0.731 | 0.881 | 0.953 | 0.25 | 0.119 |

- For $\sigma(wx+b)$ the **centre ($\sigma=0.5$) is at $x=-b/w$** and the slope there is $w/4$.
- **$b\uparrow$ (with $w>0$) shifts the curve LEFT**; $\lvert w\rvert\uparrow$ makes it steeper; $w<0$ makes it fall; large $w$ approaches a step (the perceptron).
- $\sigma(x+a)$ lies left of $\sigma(x+b)$ iff $a>b$.

<div class="fig" role="img" aria-label="Sigmoid curves with different w and b">
<svg viewBox="0 0 300 112" width="600" style="font-family:var(--font)" aria-hidden="true">
<line x1="26" y1="94" x2="294" y2="94" style="stroke:var(--fg-2);stroke-width:.8"/>
<line x1="26" y1="94" x2="26" y2="6" style="stroke:var(--fg-2);stroke-width:.8"/>
<line x1="70.7" y1="94" x2="70.7" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="70.7" y="103" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">-4</text>
<line x1="115.3" y1="94" x2="115.3" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="115.3" y="103" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">-2</text>
<line x1="160" y1="94" x2="160" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="160" y="103" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">0</text>
<line x1="204.7" y1="94" x2="204.7" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="204.7" y="103" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">2</text>
<line x1="249.3" y1="94" x2="249.3" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="249.3" y="103" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">4</text>
<line x1="26" y1="94" x2="294" y2="94" style="stroke:var(--line);stroke-width:.5"/>
<text x="23" y="97" text-anchor="end" style="fill:var(--fg);font-size:7.5px">0</text>
<line x1="26" y1="50" x2="294" y2="50" style="stroke:var(--line);stroke-width:.5"/>
<text x="23" y="53" text-anchor="end" style="fill:var(--fg);font-size:7.5px">0.5</text>
<line x1="26" y1="6" x2="294" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="23" y="9" text-anchor="end" style="fill:var(--fg);font-size:7.5px">1</text>
<text x="29" y="14" text-anchor="start" style="fill:var(--fg);font-size:8px">σ</text>
<polyline points="26,93.8 28.2,93.8 30.5,93.7 32.7,93.7 34.9,93.7 37.2,93.6 39.4,93.6 41.6,93.6 43.9,93.5 46.1,93.5 48.3,93.4 50.6,93.3 52.8,93.3 55,93.2 57.3,93.1 59.5,93 61.7,92.9 64,92.8 66.2,92.7 68.4,92.6 70.7,92.4 72.9,92.3 75.1,92.1 77.4,91.9 79.6,91.7 81.8,91.4 84.1,91.2 86.3,90.9 88.5,90.6 90.8,90.2 93,89.8 95.2,89.4 97.5,89 99.7,88.5 101.9,87.9 104.2,87.3 106.4,86.7 108.6,86 110.9,85.2 113.1,84.4 115.3,83.5 117.6,82.6 119.8,81.5 122,80.4 124.3,79.2 126.5,77.9 128.7,76.6 131,75.2 133.2,73.6 135.4,72 137.7,70.3 139.9,68.6 142.1,66.7 144.4,64.8 146.6,62.8 148.8,60.8 151.1,58.7 153.3,56.6 155.5,54.4 157.8,52.2 160,50 162.2,47.8 164.5,45.6 166.7,43.4 168.9,41.3 171.2,39.2 173.4,37.2 175.6,35.2 177.9,33.3 180.1,31.4 182.3,29.7 184.6,28 186.8,26.4 189,24.8 191.3,23.4 193.5,22.1 195.7,20.8 198,19.6 200.2,18.5 202.4,17.4 204.7,16.5 206.9,15.6 209.1,14.8 211.4,14 213.6,13.3 215.8,12.7 218.1,12.1 220.3,11.5 222.5,11 224.8,10.6 227,10.2 229.2,9.8 231.5,9.4 233.7,9.1 235.9,8.8 238.2,8.6 240.4,8.3 242.6,8.1 244.9,7.9 247.1,7.7 249.3,7.6 251.6,7.4 253.8,7.3 256,7.2 258.3,7.1 260.5,7 262.7,6.9 265,6.8 267.2,6.7 269.4,6.7 271.7,6.6 273.9,6.5 276.1,6.5 278.4,6.4 280.6,6.4 282.8,6.4 285.1,6.3 287.3,6.3 289.5,6.3 291.8,6.2 294,6.2" style="fill:none;stroke:var(--muted);stroke-width:1.2;stroke-dasharray:3 2"/>
<polyline points="26,94 28.2,94 30.5,94 32.7,94 34.9,94 37.2,94 39.4,94 41.6,94 43.9,94 46.1,94 48.3,94 50.6,94 52.8,94 55,94 57.3,94 59.5,94 61.7,94 64,94 66.2,94 68.4,94 70.7,94 72.9,94 75.1,94 77.4,94 79.6,94 81.8,94 84.1,94 86.3,94 88.5,94 90.8,94 93,94 95.2,94 97.5,94 99.7,94 101.9,94 104.2,94 106.4,94 108.6,94 110.9,94 113.1,94 115.3,94 117.6,94 119.8,94 122,93.9 124.3,93.9 126.5,93.9 128.7,93.9 131,93.9 133.2,93.9 135.4,93.8 137.7,93.8 139.9,93.7 142.1,93.7 144.4,93.6 146.6,93.5 148.8,93.4 151.1,93.3 153.3,93.1 155.5,92.9 157.8,92.7 160,92.4 162.2,92.1 164.5,91.7 166.7,91.2 168.9,90.6 171.2,89.8 173.4,89 175.6,87.9 177.9,86.7 180.1,85.2 182.3,83.5 184.6,81.5 186.8,79.2 189,76.6 191.3,73.6 193.5,70.3 195.7,66.7 198,62.8 200.2,58.7 202.4,54.4 204.7,50 206.9,45.6 209.1,41.3 211.4,37.2 213.6,33.3 215.8,29.7 218.1,26.4 220.3,23.4 222.5,20.8 224.8,18.5 227,16.5 229.2,14.8 231.5,13.3 233.7,12.1 235.9,11 238.2,10.2 240.4,9.4 242.6,8.8 244.9,8.3 247.1,7.9 249.3,7.6 251.6,7.3 253.8,7.1 256,6.9 258.3,6.7 260.5,6.6 262.7,6.5 265,6.4 267.2,6.3 269.4,6.3 271.7,6.2 273.9,6.2 276.1,6.1 278.4,6.1 280.6,6.1 282.8,6.1 285.1,6.1 287.3,6.1 289.5,6 291.8,6 294,6" style="fill:none;stroke:var(--blue-ink);stroke-width:2"/>
<polyline points="26,89.8 28.2,89.4 30.5,89 32.7,88.5 34.9,87.9 37.2,87.3 39.4,86.7 41.6,86 43.9,85.2 46.1,84.4 48.3,83.5 50.6,82.6 52.8,81.5 55,80.4 57.3,79.2 59.5,77.9 61.7,76.6 64,75.2 66.2,73.6 68.4,72 70.7,70.3 72.9,68.6 75.1,66.7 77.4,64.8 79.6,62.8 81.8,60.8 84.1,58.7 86.3,56.6 88.5,54.4 90.8,52.2 93,50 95.2,47.8 97.5,45.6 99.7,43.4 101.9,41.3 104.2,39.2 106.4,37.2 108.6,35.2 110.9,33.3 113.1,31.4 115.3,29.7 117.6,28 119.8,26.4 122,24.8 124.3,23.4 126.5,22.1 128.7,20.8 131,19.6 133.2,18.5 135.4,17.4 137.7,16.5 139.9,15.6 142.1,14.8 144.4,14 146.6,13.3 148.8,12.7 151.1,12.1 153.3,11.5 155.5,11 157.8,10.6 160,10.2 162.2,9.8 164.5,9.4 166.7,9.1 168.9,8.8 171.2,8.6 173.4,8.3 175.6,8.1 177.9,7.9 180.1,7.7 182.3,7.6 184.6,7.4 186.8,7.3 189,7.2 191.3,7.1 193.5,7 195.7,6.9 198,6.8 200.2,6.7 202.4,6.7 204.7,6.6 206.9,6.5 209.1,6.5 211.4,6.4 213.6,6.4 215.8,6.4 218.1,6.3 220.3,6.3 222.5,6.3 224.8,6.2 227,6.2 229.2,6.2 231.5,6.2 233.7,6.2 235.9,6.1 238.2,6.1 240.4,6.1 242.6,6.1 244.9,6.1 247.1,6.1 249.3,6.1 251.6,6.1 253.8,6.1 256,6.1 258.3,6.1 260.5,6 262.7,6 265,6 267.2,6 269.4,6 271.7,6 273.9,6 276.1,6 278.4,6 280.6,6 282.8,6 285.1,6 287.3,6 289.5,6 291.8,6 294,6" style="fill:none;stroke:var(--yellow-ink);stroke-width:1.4;stroke-dasharray:6 2"/>
<polyline points="26,6 28.2,6 30.5,6 32.7,6 34.9,6 37.2,6 39.4,6 41.6,6 43.9,6 46.1,6 48.3,6 50.6,6 52.8,6 55,6 57.3,6 59.5,6 61.7,6 64,6 66.2,6 68.4,6 70.7,6 72.9,6 75.1,6 77.4,6 79.6,6 81.8,6 84.1,6 86.3,6 88.5,6 90.8,6 93,6 95.2,6 97.5,6 99.7,6 101.9,6 104.2,6 106.4,6.1 108.6,6.1 110.9,6.1 113.1,6.2 115.3,6.2 117.6,6.3 119.8,6.4 122,6.5 124.3,6.7 126.5,7 128.7,7.3 131,7.7 133.2,8.3 135.4,9.1 137.7,10.2 139.9,11.5 142.1,13.3 144.4,15.6 146.6,18.5 148.8,22.1 151.1,26.4 153.3,31.4 155.5,37.2 157.8,43.4 160,50 162.2,56.6 164.5,62.8 166.7,68.6 168.9,73.6 171.2,77.9 173.4,81.5 175.6,84.4 177.9,86.7 180.1,88.5 182.3,89.8 184.6,90.9 186.8,91.7 189,92.3 191.3,92.7 193.5,93 195.7,93.3 198,93.5 200.2,93.6 202.4,93.7 204.7,93.8 206.9,93.8 209.1,93.9 211.4,93.9 213.6,93.9 215.8,94 218.1,94 220.3,94 222.5,94 224.8,94 227,94 229.2,94 231.5,94 233.7,94 235.9,94 238.2,94 240.4,94 242.6,94 244.9,94 247.1,94 249.3,94 251.6,94 253.8,94 256,94 258.3,94 260.5,94 262.7,94 265,94 267.2,94 269.4,94 271.7,94 273.9,94 276.1,94 278.4,94 280.6,94 282.8,94 285.1,94 287.3,94 289.5,94 291.8,94 294,94" style="fill:none;stroke:var(--green-ink);stroke-width:1.2;stroke-dasharray:1.5 1.5"/>
<circle cx="204.7" cy="50" r="2.6" style="fill:var(--fg-2)"/>
<line x1="206.9" y1="57" x2="222.9" y2="57" style="stroke:var(--fg-2);stroke-width:1.2;stroke-dasharray:3 2"/>
<text x="226.9" y="60" text-anchor="start" style="fill:var(--fg);font-size:7.6px">σ(x)</text>
<line x1="206.9" y1="67" x2="222.9" y2="67" style="stroke:var(--blue-ink);stroke-width:2"/>
<text x="226.9" y="70" text-anchor="start" style="fill:var(--fg);font-size:7.6px">σ(2x−4): centre 2</text>
<line x1="206.9" y1="77" x2="222.9" y2="77" style="stroke:var(--yellow-ink);stroke-width:1.4;stroke-dasharray:6 2"/>
<text x="226.9" y="80" text-anchor="start" style="fill:var(--fg);font-size:7.6px">σ(x+3): b↑, left</text>
<line x1="206.9" y1="87" x2="222.9" y2="87" style="stroke:var(--green-ink);stroke-width:1.2;stroke-dasharray:1.5 1.5"/>
<text x="226.9" y="90" text-anchor="start" style="fill:var(--fg);font-size:7.6px">σ(−3x): w
<0, falls</text>
</svg>
<p class="fig-cap">Centre at x = −b/w, slope there w/4. Bigger b shifts left, bigger |w| is steeper, negative w falls.</p>
</div>

- **Fit from 2 points:** take the logit of each $y$ and solve the linear system. $(1,0.119),(3,0.881)$ gives $w=2$, $b=-4$.
- **Identify a plot:** direction (sign of $w$), then centre ($-b/w$), then $\sigma(b)$ at $x=0$, then steepness $w/4$.
- Zero loss on one pair $(x,y)$ only means $wx+b=\text{logit}(y)$: infinitely many $(w,b)$, so "true parameters recovered" is **False**.
- A single sigmoid neuron still has a **hyperplane** decision boundary.

### Loss and gradient for a sigmoid neuron

$\mathcal L=\tfrac12(f-y)^2$ with $f=\sigma(wx+b)$:

$$
\nabla_w=(f-y)\,f(1-f)\,x,\qquad \nabla_b=(f-y)\,f(1-f).
$$

- Without the ½ (MSE): multiply by 2. Mean over $N$ points: average the per-point gradients.
- $w=b=0$ gives $f=0.5$ and $f(1-f)=0.25$, the most common starting point. For $(x,y)=(2,0.8)$: $\nabla_w=(0.5-0.8)(0.25)(2)=-0.15$.
- Over $N$ points: $\nabla_w=\sum_i(f_i-y_i)f_i(1-f_i)x_i$ and $\nabla_b=\sum_i(f_i-y_i)f_i(1-f_i)$.
- Algorithm: $t\leftarrow0$; init $w,b$; while $t<\text{max\_iter}$: $w\leftarrow w-\eta\nabla_w$, $b\leftarrow b-\eta\nabla_b$, $t\leftarrow t+1$.
- The step shrinks as $f$ saturates ($f(1-f)\to0$). $\sigma'\approx0$ when $\lvert z\rvert>3$: gradients vanish and GD crawls on plateaus. Stacking $L$ sigmoid layers multiplies by $\le0.25$ each.

<div class="fig" role="img" aria-label="Sigmoid and its derivative with saturated regions">
<svg viewBox="0 0 300 112" width="600" style="font-family:var(--font)" aria-hidden="true">
<line x1="26" y1="94" x2="294" y2="94" style="stroke:var(--fg-2);stroke-width:.8"/>
<line x1="26" y1="94" x2="26" y2="6" style="stroke:var(--fg-2);stroke-width:.8"/>
<line x1="70.7" y1="94" x2="70.7" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="70.7" y="103" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">-4</text>
<line x1="115.3" y1="94" x2="115.3" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="115.3" y="103" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">-2</text>
<line x1="160" y1="94" x2="160" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="160" y="103" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">0</text>
<line x1="204.7" y1="94" x2="204.7" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="204.7" y="103" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">2</text>
<line x1="249.3" y1="94" x2="249.3" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="249.3" y="103" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">4</text>
<line x1="26" y1="94" x2="294" y2="94" style="stroke:var(--line);stroke-width:.5"/>
<text x="23" y="97" text-anchor="end" style="fill:var(--fg);font-size:7.5px">0</text>
<line x1="26" y1="72" x2="294" y2="72" style="stroke:var(--line);stroke-width:.5"/>
<text x="23" y="75" text-anchor="end" style="fill:var(--fg);font-size:7.5px">0.25</text>
<line x1="26" y1="50" x2="294" y2="50" style="stroke:var(--line);stroke-width:.5"/>
<text x="23" y="53" text-anchor="end" style="fill:var(--fg);font-size:7.5px">0.5</text>
<line x1="26" y1="6" x2="294" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="23" y="9" text-anchor="end" style="fill:var(--fg);font-size:7.5px">1</text>
<text x="294" y="91" text-anchor="end" style="fill:var(--fg);font-size:8px">z</text>
<polyline points="26,93.8 28.2,93.8 30.5,93.7 32.7,93.7 34.9,93.7 37.2,93.6 39.4,93.6 41.6,93.6 43.9,93.5 46.1,93.5 48.3,93.4 50.6,93.3 52.8,93.3 55,93.2 57.3,93.1 59.5,93 61.7,92.9 64,92.8 66.2,92.7 68.4,92.6 70.7,92.4 72.9,92.3 75.1,92.1 77.4,91.9 79.6,91.7 81.8,91.4 84.1,91.2 86.3,90.9 88.5,90.6 90.8,90.2 93,89.8 95.2,89.4 97.5,89 99.7,88.5 101.9,87.9 104.2,87.3 106.4,86.7 108.6,86 110.9,85.2 113.1,84.4 115.3,83.5 117.6,82.6 119.8,81.5 122,80.4 124.3,79.2 126.5,77.9 128.7,76.6 131,75.2 133.2,73.6 135.4,72 137.7,70.3 139.9,68.6 142.1,66.7 144.4,64.8 146.6,62.8 148.8,60.8 151.1,58.7 153.3,56.6 155.5,54.4 157.8,52.2 160,50 162.2,47.8 164.5,45.6 166.7,43.4 168.9,41.3 171.2,39.2 173.4,37.2 175.6,35.2 177.9,33.3 180.1,31.4 182.3,29.7 184.6,28 186.8,26.4 189,24.8 191.3,23.4 193.5,22.1 195.7,20.8 198,19.6 200.2,18.5 202.4,17.4 204.7,16.5 206.9,15.6 209.1,14.8 211.4,14 213.6,13.3 215.8,12.7 218.1,12.1 220.3,11.5 222.5,11 224.8,10.6 227,10.2 229.2,9.8 231.5,9.4 233.7,9.1 235.9,8.8 238.2,8.6 240.4,8.3 242.6,8.1 244.9,7.9 247.1,7.7 249.3,7.6 251.6,7.4 253.8,7.3 256,7.2 258.3,7.1 260.5,7 262.7,6.9 265,6.8 267.2,6.7 269.4,6.7 271.7,6.6 273.9,6.5 276.1,6.5 278.4,6.4 280.6,6.4 282.8,6.4 285.1,6.3 287.3,6.3 289.5,6.3 291.8,6.2 294,6.2" style="fill:none;stroke:var(--red-ink);stroke-width:1.3;stroke-dasharray:4 2"/>
<polyline points="26,93.8 28.2,93.8 30.5,93.7 32.7,93.7 34.9,93.7 37.2,93.6 39.4,93.6 41.6,93.6 43.9,93.5 46.1,93.5 48.3,93.4 50.6,93.4 52.8,93.3 55,93.2 57.3,93.1 59.5,93 61.7,92.9 64,92.8 66.2,92.7 68.4,92.6 70.7,92.4 72.9,92.3 75.1,92.1 77.4,91.9 79.6,91.7 81.8,91.5 84.1,91.2 86.3,91 88.5,90.7 90.8,90.4 93,90 95.2,89.6 97.5,89.2 99.7,88.8 101.9,88.3 104.2,87.8 106.4,87.3 108.6,86.7 110.9,86.1 113.1,85.4 115.3,84.8 117.6,84 119.8,83.3 122,82.5 124.3,81.7 126.5,80.9 128.7,80 131,79.2 133.2,78.3 135.4,77.5 137.7,76.7 139.9,75.9 142.1,75.2 144.4,74.5 146.6,73.9 148.8,73.3 151.1,72.9 153.3,72.5 155.5,72.2 157.8,72.1 160,72 162.2,72.1 164.5,72.2 166.7,72.5 168.9,72.9 171.2,73.3 173.4,73.9 175.6,74.5 177.9,75.2 180.1,75.9 182.3,76.7 184.6,77.5 186.8,78.3 189,79.2 191.3,80 193.5,80.9 195.7,81.7 198,82.5 200.2,83.3 202.4,84 204.7,84.8 206.9,85.4 209.1,86.1 211.4,86.7 213.6,87.3 215.8,87.8 218.1,88.3 220.3,88.8 222.5,89.2 224.8,89.6 227,90 229.2,90.4 231.5,90.7 233.7,91 235.9,91.2 238.2,91.5 240.4,91.7 242.6,91.9 244.9,92.1 247.1,92.3 249.3,92.4 251.6,92.6 253.8,92.7 256,92.8 258.3,92.9 260.5,93 262.7,93.1 265,93.2 267.2,93.3 269.4,93.4 271.7,93.4 273.9,93.5 276.1,93.5 278.4,93.6 280.6,93.6 282.8,93.6 285.1,93.7 287.3,93.7 289.5,93.7 291.8,93.8 294,93.8" style="fill:none;stroke:var(--blue-ink);stroke-width:2.2"/>
<rect x="26" y="6" width="67" height="88" fill-opacity=".07" style="fill:var(--fg-2)"/>
<rect x="227" y="6" width="67" height="88" fill-opacity=".07" style="fill:var(--fg-2)"/>
<text x="59.5" y="45.6" text-anchor="middle" style="fill:var(--fg);font-size:7.6px">saturated</text>
<text x="260.5" y="45.6" text-anchor="middle" style="fill:var(--fg);font-size:7.6px">saturated</text>
<line x1="30.5" y1="10.4" x2="46.5" y2="10.4" style="stroke:var(--red-ink);stroke-width:1.3;stroke-dasharray:4 2"/>
<text x="50.5" y="13.4" text-anchor="start" style="fill:var(--fg);font-size:7.6px">σ(z)</text>
<line x1="30.5" y1="20.4" x2="46.5" y2="20.4" style="stroke:var(--blue-ink);stroke-width:2.2"/>
<text x="50.5" y="23.4" text-anchor="start" style="fill:var(--fg);font-size:7.6px">σ′(z) = σ(1−σ), peak 0.25</text>
</svg>
<p class="fig-cap">σ′ ≈ 0 when |z| &gt; 3: gradients vanish and GD crawls on plateaus. Peak σ′ = 0.25 at z = 0.</p>
</div>


> [!NOTE]
> The error surface of a sigmoid neuron has **flat plateaus** where $\sigma$ saturates (gradient $\approx0$, GD crawls) and **steep cliffs** near the centre (big steps). Bad initialisation (large $\lvert w\rvert$) starts you on a plateau.

### Gradient descent: why $-\nabla$ (Taylor)

$\mathcal L(\theta+\eta u)\approx\mathcal L(\theta)+\eta\,u^\top\nabla\mathcal L$ for small $\eta$, so we need $u^\top\nabla\mathcal L<0$. Since $u^\top\nabla\mathcal L=\lVert u\rVert\lVert\nabla\mathcal L\rVert\cos\beta$ is most negative at **$\beta=180^\circ$**, $\theta_{t+1}=\theta_t-\eta\nabla\mathcal L$.

| Angle to $\nabla$ | Effect on loss (first order) |
|---|---|
| $180^\circ$ | steepest decrease ($-\lVert\nabla\rVert$ per unit step) |
| $90^\circ<\beta<180^\circ$ | **decreases, but not by the maximum** |
| $90^\circ$ | no first-order change |
| $<90^\circ$ | increases |

- GD minimises the first-order term in a **small neighbourhood** (local, not global). Shapes: $\mathcal L$ scalar, $\nabla\mathcal L$ vector, $\nabla^2\mathcal L$ (Hessian) matrix.
- Useful expansions: $e^{2w}\approx1+2w+2w^2$ at 0, $\ln(1+w)\approx w-w^2/2$, $\sigma(z)\approx\tfrac12+z/4$ (near 0 only).
- **Second order:** $\mathcal L(\theta+\eta u)\approx\mathcal L(\theta)+\eta u^\top\nabla\mathcal L+\tfrac{\eta^2}2u^\top Hu$. Dropping the $\eta^2$ term is valid only for **small $\eta$**.
- 1-D: $\mathcal L'(w^*)=0$ and $\mathcal L''(w^*)>0$ means a minimum; $\mathcal L''<0$ a maximum; $\mathcal L''=0$ means the test fails (saddle or plateau possible).
- Convex (e.g. $aw^2+bw+c$, $a>0$): one global minimum at $w=-b/(2a)$, found by GD with a small enough $\eta$. Neural-net losses are **non-convex**.
- The step actually taken is $\eta\lVert\nabla\mathcal L\rVert$: large on steep slopes, tiny on flat regions, for the same $\eta$.

**Contour plots.** A contour line joins points with the **same function value**. Lines close together mean **steep**; far apart means gentle. The gradient is $\perp$ to the contour. Elongated ellipses make GD zig-zag across the narrow direction. For a walk A→B→C, count the stretches crossing dense contours, ascending vs descending.

**Non-convex curves (one GD step).** The sign of the slope gives the direction (always downhill). Compare $\eta\lvert\text{slope}\rvert$ with the distance to the minimum to decide "towards" or "past". Steep walls give big jumps that can cross into another basin.

### Representation power of sigmoid networks: towers

- **Universal approximation:** 1 hidden layer of sigmoids approximates **any continuous** function to any precision (approximate, not exact).
- **Tower** $=\sigma(w(x-a))-\sigma(w(x-b))$ with large $w$, so **2 hidden neurons per tower**.
- **1-D: $N$ towers need $2N+1$ neurons** (one shared output neuron). A tower of height $h$ on $[a,b]$ is $h\cdot(g-f)$ with $g$ stepping at $a$ and $f$ stepping at $b$.

<div class="fig" role="img" aria-label="Two steep sigmoids subtracted form a tower">
<svg viewBox="0 0 300 82" width="600" style="font-family:var(--font)" aria-hidden="true">
<line x1="26" y1="64" x2="294" y2="64" style="stroke:var(--fg-2);stroke-width:.8"/>
<line x1="26" y1="64" x2="26" y2="6" style="stroke:var(--fg-2);stroke-width:.8"/>
<line x1="93" y1="64" x2="93" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="93" y="73" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">-0.5</text>
<line x1="126.5" y1="64" x2="126.5" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="126.5" y="73" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">-0.25</text>
<line x1="160" y1="64" x2="160" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="160" y="73" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">0</text>
<line x1="193.5" y1="64" x2="193.5" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="193.5" y="73" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">0.25</text>
<line x1="227" y1="64" x2="227" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="227" y="73" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">0.5</text>
<line x1="26" y1="61.4" x2="294" y2="61.4" style="stroke:var(--line);stroke-width:.5"/>
<text x="23" y="64.4" text-anchor="end" style="fill:var(--fg);font-size:7.5px">0</text>
<line x1="26" y1="10.1" x2="294" y2="10.1" style="stroke:var(--line);stroke-width:.5"/>
<text x="23" y="13.1" text-anchor="end" style="fill:var(--fg);font-size:7.5px">1</text>
<polyline points="26,61.4 26.7,61.4 27.3,61.4 28,61.4 28.7,61.4 29.4,61.4 30,61.4 30.7,61.4 31.4,61.4 32,61.4 32.7,61.4 33.4,61.4 34,61.4 34.7,61.4 35.4,61.4 36,61.4 36.7,61.4 37.4,61.4 38.1,61.4 38.7,61.4 39.4,61.4 40.1,61.4 40.7,61.4 41.4,61.4 42.1,61.4 42.8,61.4 43.4,61.4 44.1,61.4 44.8,61.4 45.4,61.4 46.1,61.4 46.8,61.4 47.4,61.4 48.1,61.4 48.8,61.4 49.5,61.4 50.1,61.4 50.8,61.4 51.5,61.4 52.1,61.4 52.8,61.4 53.5,61.4 54.1,61.4 54.8,61.4 55.5,61.4 56.1,61.4 56.8,61.4 57.5,61.4 58.2,61.4 58.8,61.4 59.5,61.4 60.2,61.4 60.8,61.4 61.5,61.4 62.2,61.4 62.9,61.4 63.5,61.4 64.2,61.4 64.9,61.4 65.5,61.4 66.2,61.4 66.9,61.4 67.5,61.4 68.2,61.4 68.9,61.4 69.5,61.4 70.2,61.4 70.9,61.4 71.6,61.4 72.2,61.4 72.9,61.4 73.6,61.4 74.2,61.4 74.9,61.4 75.6,61.4 76.2,61.4 76.9,61.4 77.6,61.4 78.3,61.4 78.9,61.4 79.6,61.4 80.3,61.4 80.9,61.4 81.6,61.4 82.3,61.4 83,61.4 83.6,61.4 84.3,61.4 85,61.4 85.6,61.4 86.3,61.4 87,61.4 87.6,61.4 88.3,61.4 89,61.4 89.7,61.4 90.3,61.4 91,61.4 91.7,61.4 92.3,61.4 93,61.4 93.7,61.4 94.3,61.4 95,61.4 95.7,61.4 96.4,61.4 97,61.4 97.7,61.4 98.4,61.4 99,61.4 99.7,61.4 100.4,61.4 101,61.4 101.7,61.4 102.4,61.4 103,61.4 103.7,61.4 104.4,61.4 105.1,61.4 105.7,61.4 106.4,61.4 107.1,61.4 107.7,61.4 108.4,61.4 109.1,61.4 109.8,61.4 110.4,61.4 111.1,61.4 111.8,61.4 112.4,61.4 113.1,61.4 113.8,61.4 114.4,61.3 115.1,61.3 115.8,61.2 116.5,61.2 117.1,61.1 117.8,60.9 118.5,60.7 119.1,60.4 119.8,59.9 120.5,59.3 121.1,58.5 121.8,57.4 122.5,55.8 123.1,53.8 123.8,51.3 124.5,48.1 125.2,44.4 125.8,40.2 126.5,35.8 127.2,31.3 127.8,27.1 128.5,23.4 129.2,20.3 129.9,17.7 130.5,15.7 131.2,14.2 131.9,13 132.5,12.2 133.2,11.6 133.9,11.2 134.5,10.9 135.2,10.6 135.9,10.5 136.6,10.4 137.2,10.3 137.9,10.2 138.6,10.2 139.2,10.2 139.9,10.2 140.6,10.1 141.2,10.1 141.9,10.1 142.6,10.1 143.2,10.1 143.9,10.1 144.6,10.1 145.3,10.1 145.9,10.1 146.6,10.1 147.3,10.1 147.9,10.1 148.6,10.1 149.3,10.1 149.9,10.1 150.6,10.1 151.3,10.1 152,10.1 152.6,10.1 153.3,10.1 154,10.1 154.6,10.1 155.3,10.1 156,10.1 156.7,10.1 157.3,10.1 158,10.1 158.7,10.1 159.3,10.1 160,10.1 160.7,10.1 161.3,10.1 162,10.1 162.7,10.1 163.3,10.1 164,10.1 164.7,10.1 165.4,10.1 166,10.1 166.7,10.1 167.4,10.1 168,10.1 168.7,10.1 169.4,10.1 170,10.1 170.7,10.1 171.4,10.1 172.1,10.1 172.7,10.1 173.4,10.1 174.1,10.1 174.7,10.1 175.4,10.1 176.1,10.1 176.8,10.1 177.4,10.1 178.1,10.1 178.8,10.1 179.4,10.1 180.1,10.1 180.8,10.1 181.4,10.1 182.1,10.1 182.8,10.1 183.5,10.1 184.1,10.1 184.8,10.1 185.5,10.1 186.1,10.1 186.8,10.1 187.5,10.1 188.1,10.1 188.8,10.1 189.5,10.1 190.2,10.1 190.8,10.1 191.5,10.1 192.2,10.1 192.8,10.1 193.5,10.1 194.2,10.1 194.8,10.1 195.5,10.1 196.2,10.1 196.8,10.1 197.5,10.1 198.2,10.1 198.9,10.1 199.5,10.1 200.2,10.1 200.9,10.1 201.5,10.1 202.2,10.1 202.9,10.1 203.5,10.1 204.2,10.1 204.9,10.1 205.6,10.1 206.2,10.1 206.9,10.1 207.6,10.1 208.2,10.1 208.9,10.1 209.6,10.1 210.2,10.1 210.9,10.1 211.6,10.1 212.3,10.1 212.9,10.1 213.6,10.1 214.3,10.1 214.9,10.1 215.6,10.1 216.3,10.1 217,10.1 217.6,10.1 218.3,10.1 219,10.1 219.6,10.1 220.3,10.1 221,10.1 221.6,10.1 222.3,10.1 223,10.1 223.7,10.1 224.3,10.1 225,10.1 225.7,10.1 226.3,10.1 227,10.1 227.7,10.1 228.3,10.1 229,10.1 229.7,10.1 230.3,10.1 231,10.1 231.7,10.1 232.4,10.1 233,10.1 233.7,10.1 234.4,10.1 235,10.1 235.7,10.1 236.4,10.1 237,10.1 237.7,10.1 238.4,10.1 239.1,10.1 239.7,10.1 240.4,10.1 241.1,10.1 241.7,10.1 242.4,10.1 243.1,10.1 243.8,10.1 244.4,10.1 245.1,10.1 245.8,10.1 246.4,10.1 247.1,10.1 247.8,10.1 248.4,10.1 249.1,10.1 249.8,10.1 250.5,10.1 251.1,10.1 251.8,10.1 252.5,10.1 253.1,10.1 253.8,10.1 254.5,10.1 255.1,10.1 255.8,10.1 256.5,10.1 257.1,10.1 257.8,10.1 258.5,10.1 259.2,10.1 259.8,10.1 260.5,10.1 261.2,10.1 261.8,10.1 262.5,10.1 263.2,10.1 263.9,10.1 264.5,10.1 265.2,10.1 265.9,10.1 266.5,10.1 267.2,10.1 267.9,10.1 268.5,10.1 269.2,10.1 269.9,10.1 270.5,10.1 271.2,10.1 271.9,10.1 272.6,10.1 273.2,10.1 273.9,10.1 274.6,10.1 275.2,10.1 275.9,10.1 276.6,10.1 277.2,10.1 277.9,10.1 278.6,10.1 279.3,10.1 279.9,10.1 280.6,10.1 281.3,10.1 281.9,10.1 282.6,10.1 283.3,10.1 283.9,10.1 284.6,10.1 285.3,10.1 286,10.1 286.6,10.1 287.3,10.1 288,10.1 288.6,10.1 289.3,10.1 290,10.1 290.7,10.1 291.3,10.1 292,10.1 292.7,10.1 293.3,10.1 294,10.1" style="fill:none;stroke:var(--red-ink);stroke-width:1.1;stroke-dasharray:4 2"/>
<polyline points="26,61.4 26.7,61.4 27.3,61.4 28,61.4 28.7,61.4 29.4,61.4 30,61.4 30.7,61.4 31.4,61.4 32,61.4 32.7,61.4 33.4,61.4 34,61.4 34.7,61.4 35.4,61.4 36,61.4 36.7,61.4 37.4,61.4 38.1,61.4 38.7,61.4 39.4,61.4 40.1,61.4 40.7,61.4 41.4,61.4 42.1,61.4 42.8,61.4 43.4,61.4 44.1,61.4 44.8,61.4 45.4,61.4 46.1,61.4 46.8,61.4 47.4,61.4 48.1,61.4 48.8,61.4 49.5,61.4 50.1,61.4 50.8,61.4 51.5,61.4 52.1,61.4 52.8,61.4 53.5,61.4 54.1,61.4 54.8,61.4 55.5,61.4 56.1,61.4 56.8,61.4 57.5,61.4 58.2,61.4 58.8,61.4 59.5,61.4 60.2,61.4 60.8,61.4 61.5,61.4 62.2,61.4 62.9,61.4 63.5,61.4 64.2,61.4 64.9,61.4 65.5,61.4 66.2,61.4 66.9,61.4 67.5,61.4 68.2,61.4 68.9,61.4 69.5,61.4 70.2,61.4 70.9,61.4 71.6,61.4 72.2,61.4 72.9,61.4 73.6,61.4 74.2,61.4 74.9,61.4 75.6,61.4 76.2,61.4 76.9,61.4 77.6,61.4 78.3,61.4 78.9,61.4 79.6,61.4 80.3,61.4 80.9,61.4 81.6,61.4 82.3,61.4 83,61.4 83.6,61.4 84.3,61.4 85,61.4 85.6,61.4 86.3,61.4 87,61.4 87.6,61.4 88.3,61.4 89,61.4 89.7,61.4 90.3,61.4 91,61.4 91.7,61.4 92.3,61.4 93,61.4 93.7,61.4 94.3,61.4 95,61.4 95.7,61.4 96.4,61.4 97,61.4 97.7,61.4 98.4,61.4 99,61.4 99.7,61.4 100.4,61.4 101,61.4 101.7,61.4 102.4,61.4 103,61.4 103.7,61.4 104.4,61.4 105.1,61.4 105.7,61.4 106.4,61.4 107.1,61.4 107.7,61.4 108.4,61.4 109.1,61.4 109.8,61.4 110.4,61.4 111.1,61.4 111.8,61.4 112.4,61.4 113.1,61.4 113.8,61.4 114.4,61.4 115.1,61.4 115.8,61.4 116.5,61.4 117.1,61.4 117.8,61.4 118.5,61.4 119.1,61.4 119.8,61.4 120.5,61.4 121.1,61.4 121.8,61.4 122.5,61.4 123.1,61.4 123.8,61.4 124.5,61.4 125.2,61.4 125.8,61.4 126.5,61.4 127.2,61.4 127.8,61.4 128.5,61.4 129.2,61.4 129.9,61.4 130.5,61.4 131.2,61.4 131.9,61.4 132.5,61.4 133.2,61.4 133.9,61.4 134.5,61.4 135.2,61.4 135.9,61.4 136.6,61.4 137.2,61.4 137.9,61.4 138.6,61.4 139.2,61.4 139.9,61.4 140.6,61.4 141.2,61.4 141.9,61.4 142.6,61.4 143.2,61.4 143.9,61.4 144.6,61.4 145.3,61.4 145.9,61.4 146.6,61.4 147.3,61.4 147.9,61.4 148.6,61.4 149.3,61.4 149.9,61.4 150.6,61.4 151.3,61.4 152,61.4 152.6,61.4 153.3,61.4 154,61.4 154.6,61.4 155.3,61.4 156,61.4 156.7,61.4 157.3,61.4 158,61.4 158.7,61.4 159.3,61.4 160,61.4 160.7,61.4 161.3,61.4 162,61.4 162.7,61.4 163.3,61.4 164,61.4 164.7,61.4 165.4,61.4 166,61.4 166.7,61.4 167.4,61.4 168,61.4 168.7,61.4 169.4,61.4 170,61.4 170.7,61.4 171.4,61.4 172.1,61.4 172.7,61.4 173.4,61.4 174.1,61.4 174.7,61.4 175.4,61.4 176.1,61.4 176.8,61.4 177.4,61.4 178.1,61.4 178.8,61.4 179.4,61.4 180.1,61.4 180.8,61.4 181.4,61.3 182.1,61.3 182.8,61.2 183.5,61.2 184.1,61.1 184.8,60.9 185.5,60.7 186.1,60.4 186.8,59.9 187.5,59.3 188.1,58.5 188.8,57.4 189.5,55.8 190.2,53.8 190.8,51.3 191.5,48.1 192.2,44.4 192.8,40.2 193.5,35.8 194.2,31.3 194.8,27.1 195.5,23.4 196.2,20.3 196.8,17.7 197.5,15.7 198.2,14.2 198.9,13 199.5,12.2 200.2,11.6 200.9,11.2 201.5,10.9 202.2,10.6 202.9,10.5 203.5,10.4 204.2,10.3 204.9,10.2 205.6,10.2 206.2,10.2 206.9,10.2 207.6,10.1 208.2,10.1 208.9,10.1 209.6,10.1 210.2,10.1 210.9,10.1 211.6,10.1 212.3,10.1 212.9,10.1 213.6,10.1 214.3,10.1 214.9,10.1 215.6,10.1 216.3,10.1 217,10.1 217.6,10.1 218.3,10.1 219,10.1 219.6,10.1 220.3,10.1 221,10.1 221.6,10.1 222.3,10.1 223,10.1 223.7,10.1 224.3,10.1 225,10.1 225.7,10.1 226.3,10.1 227,10.1 227.7,10.1 228.3,10.1 229,10.1 229.7,10.1 230.3,10.1 231,10.1 231.7,10.1 232.4,10.1 233,10.1 233.7,10.1 234.4,10.1 235,10.1 235.7,10.1 236.4,10.1 237,10.1 237.7,10.1 238.4,10.1 239.1,10.1 239.7,10.1 240.4,10.1 241.1,10.1 241.7,10.1 242.4,10.1 243.1,10.1 243.8,10.1 244.4,10.1 245.1,10.1 245.8,10.1 246.4,10.1 247.1,10.1 247.8,10.1 248.4,10.1 249.1,10.1 249.8,10.1 250.5,10.1 251.1,10.1 251.8,10.1 252.5,10.1 253.1,10.1 253.8,10.1 254.5,10.1 255.1,10.1 255.8,10.1 256.5,10.1 257.1,10.1 257.8,10.1 258.5,10.1 259.2,10.1 259.8,10.1 260.5,10.1 261.2,10.1 261.8,10.1 262.5,10.1 263.2,10.1 263.9,10.1 264.5,10.1 265.2,10.1 265.9,10.1 266.5,10.1 267.2,10.1 267.9,10.1 268.5,10.1 269.2,10.1 269.9,10.1 270.5,10.1 271.2,10.1 271.9,10.1 272.6,10.1 273.2,10.1 273.9,10.1 274.6,10.1 275.2,10.1 275.9,10.1 276.6,10.1 277.2,10.1 277.9,10.1 278.6,10.1 279.3,10.1 279.9,10.1 280.6,10.1 281.3,10.1 281.9,10.1 282.6,10.1 283.3,10.1 283.9,10.1 284.6,10.1 285.3,10.1 286,10.1 286.6,10.1 287.3,10.1 288,10.1 288.6,10.1 289.3,10.1 290,10.1 290.7,10.1 291.3,10.1 292,10.1 292.7,10.1 293.3,10.1 294,10.1" style="fill:none;stroke:var(--green-ink);stroke-width:1.1;stroke-dasharray:1.5 1.5"/>
<polyline points="26,61.4 26.7,61.4 27.3,61.4 28,61.4 28.7,61.4 29.4,61.4 30,61.4 30.7,61.4 31.4,61.4 32,61.4 32.7,61.4 33.4,61.4 34,61.4 34.7,61.4 35.4,61.4 36,61.4 36.7,61.4 37.4,61.4 38.1,61.4 38.7,61.4 39.4,61.4 40.1,61.4 40.7,61.4 41.4,61.4 42.1,61.4 42.8,61.4 43.4,61.4 44.1,61.4 44.8,61.4 45.4,61.4 46.1,61.4 46.8,61.4 47.4,61.4 48.1,61.4 48.8,61.4 49.5,61.4 50.1,61.4 50.8,61.4 51.5,61.4 52.1,61.4 52.8,61.4 53.5,61.4 54.1,61.4 54.8,61.4 55.5,61.4 56.1,61.4 56.8,61.4 57.5,61.4 58.2,61.4 58.8,61.4 59.5,61.4 60.2,61.4 60.8,61.4 61.5,61.4 62.2,61.4 62.9,61.4 63.5,61.4 64.2,61.4 64.9,61.4 65.5,61.4 66.2,61.4 66.9,61.4 67.5,61.4 68.2,61.4 68.9,61.4 69.5,61.4 70.2,61.4 70.9,61.4 71.6,61.4 72.2,61.4 72.9,61.4 73.6,61.4 74.2,61.4 74.9,61.4 75.6,61.4 76.2,61.4 76.9,61.4 77.6,61.4 78.3,61.4 78.9,61.4 79.6,61.4 80.3,61.4 80.9,61.4 81.6,61.4 82.3,61.4 83,61.4 83.6,61.4 84.3,61.4 85,61.4 85.6,61.4 86.3,61.4 87,61.4 87.6,61.4 88.3,61.4 89,61.4 89.7,61.4 90.3,61.4 91,61.4 91.7,61.4 92.3,61.4 93,61.4 93.7,61.4 94.3,61.4 95,61.4 95.7,61.4 96.4,61.4 97,61.4 97.7,61.4 98.4,61.4 99,61.4 99.7,61.4 100.4,61.4 101,61.4 101.7,61.4 102.4,61.4 103,61.4 103.7,61.4 104.4,61.4 105.1,61.4 105.7,61.4 106.4,61.4 107.1,61.4 107.7,61.4 108.4,61.4 109.1,61.4 109.8,61.4 110.4,61.4 111.1,61.4 111.8,61.4 112.4,61.4 113.1,61.4 113.8,61.4 114.4,61.3 115.1,61.3 115.8,61.2 116.5,61.2 117.1,61.1 117.8,60.9 118.5,60.7 119.1,60.4 119.8,59.9 120.5,59.3 121.1,58.5 121.8,57.4 122.5,55.8 123.1,53.8 123.8,51.3 124.5,48.1 125.2,44.4 125.8,40.2 126.5,35.8 127.2,31.3 127.8,27.1 128.5,23.4 129.2,20.3 129.9,17.7 130.5,15.7 131.2,14.2 131.9,13 132.5,12.2 133.2,11.6 133.9,11.2 134.5,10.9 135.2,10.6 135.9,10.5 136.6,10.4 137.2,10.3 137.9,10.2 138.6,10.2 139.2,10.2 139.9,10.2 140.6,10.1 141.2,10.1 141.9,10.1 142.6,10.1 143.2,10.1 143.9,10.1 144.6,10.1 145.3,10.1 145.9,10.1 146.6,10.1 147.3,10.1 147.9,10.1 148.6,10.1 149.3,10.1 149.9,10.1 150.6,10.1 151.3,10.1 152,10.1 152.6,10.1 153.3,10.1 154,10.1 154.6,10.1 155.3,10.1 156,10.1 156.7,10.1 157.3,10.1 158,10.1 158.7,10.1 159.3,10.1 160,10.1 160.7,10.1 161.3,10.1 162,10.1 162.7,10.1 163.3,10.1 164,10.1 164.7,10.1 165.4,10.1 166,10.1 166.7,10.1 167.4,10.1 168,10.1 168.7,10.1 169.4,10.1 170,10.1 170.7,10.1 171.4,10.1 172.1,10.1 172.7,10.1 173.4,10.1 174.1,10.1 174.7,10.1 175.4,10.1 176.1,10.1 176.8,10.1 177.4,10.1 178.1,10.1 178.8,10.1 179.4,10.1 180.1,10.2 180.8,10.2 181.4,10.2 182.1,10.2 182.8,10.3 183.5,10.4 184.1,10.5 184.8,10.6 185.5,10.9 186.1,11.2 186.8,11.6 187.5,12.2 188.1,13 188.8,14.2 189.5,15.7 190.2,17.7 190.8,20.3 191.5,23.4 192.2,27.1 192.8,31.3 193.5,35.8 194.2,40.2 194.8,44.4 195.5,48.1 196.2,51.3 196.8,53.8 197.5,55.8 198.2,57.4 198.9,58.5 199.5,59.3 200.2,59.9 200.9,60.4 201.5,60.7 202.2,60.9 202.9,61.1 203.5,61.2 204.2,61.2 204.9,61.3 205.6,61.3 206.2,61.4 206.9,61.4 207.6,61.4 208.2,61.4 208.9,61.4 209.6,61.4 210.2,61.4 210.9,61.4 211.6,61.4 212.3,61.4 212.9,61.4 213.6,61.4 214.3,61.4 214.9,61.4 215.6,61.4 216.3,61.4 217,61.4 217.6,61.4 218.3,61.4 219,61.4 219.6,61.4 220.3,61.4 221,61.4 221.6,61.4 222.3,61.4 223,61.4 223.7,61.4 224.3,61.4 225,61.4 225.7,61.4 226.3,61.4 227,61.4 227.7,61.4 228.3,61.4 229,61.4 229.7,61.4 230.3,61.4 231,61.4 231.7,61.4 232.4,61.4 233,61.4 233.7,61.4 234.4,61.4 235,61.4 235.7,61.4 236.4,61.4 237,61.4 237.7,61.4 238.4,61.4 239.1,61.4 239.7,61.4 240.4,61.4 241.1,61.4 241.7,61.4 242.4,61.4 243.1,61.4 243.8,61.4 244.4,61.4 245.1,61.4 245.8,61.4 246.4,61.4 247.1,61.4 247.8,61.4 248.4,61.4 249.1,61.4 249.8,61.4 250.5,61.4 251.1,61.4 251.8,61.4 252.5,61.4 253.1,61.4 253.8,61.4 254.5,61.4 255.1,61.4 255.8,61.4 256.5,61.4 257.1,61.4 257.8,61.4 258.5,61.4 259.2,61.4 259.8,61.4 260.5,61.4 261.2,61.4 261.8,61.4 262.5,61.4 263.2,61.4 263.9,61.4 264.5,61.4 265.2,61.4 265.9,61.4 266.5,61.4 267.2,61.4 267.9,61.4 268.5,61.4 269.2,61.4 269.9,61.4 270.5,61.4 271.2,61.4 271.9,61.4 272.6,61.4 273.2,61.4 273.9,61.4 274.6,61.4 275.2,61.4 275.9,61.4 276.6,61.4 277.2,61.4 277.9,61.4 278.6,61.4 279.3,61.4 279.9,61.4 280.6,61.4 281.3,61.4 281.9,61.4 282.6,61.4 283.3,61.4 283.9,61.4 284.6,61.4 285.3,61.4 286,61.4 286.6,61.4 287.3,61.4 288,61.4 288.6,61.4 289.3,61.4 290,61.4 290.7,61.4 291.3,61.4 292,61.4 292.7,61.4 293.3,61.4 294,61.4" style="fill:none;stroke:var(--blue-ink);stroke-width:2.4"/>
<text x="157.3" y="38.3" text-anchor="middle" style="fill:var(--fg);font-size:8.2px;font-weight:700">h₁ − h₂</text>
</svg>
<p class="fig-cap">Two steep sigmoids subtracted = one tower (2 hidden neurons). N towers share one output: 2N + 1.</p>
</div>

- Hard-threshold towers are **exactly 0** outside their interval; sigmoid towers are only $\approx0$.
- 2-D: walls in $x_1$ and $x_2$ are added then thresholded, which needs more neurons and layers. 2024 T1 key: 100 towers, 3 hidden layers gives **801** (8 per tower + 1).

> [!WARNING]
> $3N$ (one output per tower) is wrong; the output is shared, so it is $2N+1$. Perceptron networks are **exact** for Boolean functions; sigmoid networks are **approximate** for continuous functions.

## Week 3: feedforward nets, losses, backpropagation

### Structure and notation

$a_i=W_ih_{i-1}+b_i$, $h_i=g(a_i)$, $h_0=x$, $\hat y=h_L=O(a_L)$. If layer $i$ has $m$ neurons and layer $i-1$ has $p$, then **$W_i\in\mathbb R^{m\times p}$** and $b_i\in\mathbb R^m$. **Row $j$ holds the weights coming INTO neuron $j$**; $W_{i,jk}$ goes from neuron $k$ (layer $i-1$) to neuron $j$ (layer $i$).

| Task | Output $O$ | Loss |
|---|---|---|
| Regression | linear | squared error |
| Binary classification | sigmoid | binary cross-entropy |
| $k$-class classification | softmax | cross-entropy $-\ln\hat y_\ell$ |

- **Softmax:** $\hat y_j=e^{a_j}/\sum_ke^{a_k}$. **CE:** $\mathcal L=-\ln\hat y_\ell$ ($\ell$ = true class). **BCE:** $\mathcal L=-[y\ln\hat y+(1-y)\ln(1-\hat y)]$.
- Softmax is unchanged by adding a constant to all logits; entries lie in $(0,1)$ and **sum to 1**.
- **Equal logits give $\hat y=1/k$ and $\mathcal L=\ln k$** ($\ln2=0.693$, $\ln3=1.099$, $\ln4=1.386$, $\ln5=1.609$, $\ln10=2.303$).
- Equal logits happen when: all parameters are 0; all inputs are 0 and biases 0; all output-weight rows are identical (e.g. all 1, no bias), **regardless of input**. So the answer is not "insufficient info".
- **Inverse softmax:** $e^{a_1}=\frac p{1-p}\sum(\text{other }e^a)$. With $a=[a_1,1,0]$ and $\hat y_1=0.6$, $a_1=1.72$.
- Regression from a classifier: 1 output, linear, MSE. Softmax with 1 output is always 1.
- **Representation power:** towers (sums of sigmoid differences) build any continuous function, so an FFN with enough hidden neurons approximates **any** function or decision region. "Enough" can be enormous; depth helps represent the same function with fewer neurons in practice. Without a non-linear $g$, depth adds nothing (linear collapse).

### Parameter counting

A layer $p\to m$ has $pm$ weights + $m$ biases. Total is the sum over layers.

| Network | Count |
|---|---|
| $10\to5\to5\to1$ with bias | $55+30+6=\mathbf{91}$ |
| $20\to10\to10\to5$ no bias | $\mathbf{350}$ |
| $50\to64\to32\to10$ | with bias $3264+2080+330=\mathbf{5674}$; without $5568$ |
| $784\to256\to10$ with bias | $200\,960+2\,570=\mathbf{203\,530}$ |
| Image $30\times30$ (900 inputs), $3\times100$ hidden, 2 classes | **2 outputs** (not 1), giving $\mathbf{110\,502}$ |

**Paths** from one input to the loss equal the product of widths of all **later** layers ($6\to4\to4\to3$: $4\cdot4\cdot3=48$).

**"Inappropriate vector" checks.** Right **length** for that layer? Range: $\sigma\in(0,1)$, $\tanh\in(-1,1)$, ReLU $\ge0$, softmax in $(0,1)$ and **sums to 1**. Pre-activations $a_i$ can be any real.

### Backpropagation

| Rule | Formula |
|---|---|
| Output (softmax + CE) | $\nabla_{a_L}\mathcal L=-(e_\ell-\hat y)=\hat y-e_\ell$ |
| Weights | $\nabla_{W_i}\mathcal L=\nabla_{a_i}\mathcal L\;h_{i-1}^\top$ |
| Bias | $\nabla_{b_i}\mathcal L=\nabla_{a_i}\mathcal L$ |
| Through weights | $\nabla_{h_{i-1}}\mathcal L=W_i^\top\nabla_{a_i}\mathcal L$ (**transpose!**) |
| Through activation | $\nabla_{a_{i-1}}\mathcal L=\nabla_{h_{i-1}}\mathcal L\odot g'(a_{i-1})$ |
| Single entry | $\partial\mathcal L/\partial W_{i,jk}=(\nabla_{a_i}\mathcal L)_j\,(h_{i-1})_k$: error at receiver × activation at sender |

| Output + loss | $\partial\mathcal L/\partial(\text{output pre-activation})$ |
|---|---|
| Softmax + CE | $\hat y-e_\ell$ (entries sum to 0) |
| Sigmoid + BCE | $\hat y-y$ |
| Linear + ½ squared error | $\hat y-y$ |
| Sigmoid + ½ squared error | $(\hat y-y)\,\hat y(1-\hat y)$ (extra factor) |

| $g$ | $g'$ | max $g'$ |
|---|---|---|
| sigmoid | $h(1-h)$ | 0.25 at 0 |
| tanh | $1-h^2$ | 1 at 0 |
| ReLU | 1 if $a>0$ else 0 | 1 |
| linear | 1 | 1 |

**Derivations worth knowing (one line each).**

- $\sigma'$: $\sigma=(1+e^{-z})^{-1}\Rightarrow\sigma'=e^{-z}/(1+e^{-z})^2=\sigma(1-\sigma)$.
- Softmax Jacobian: $\partial\hat y_j/\partial a_i=\hat y_j(\mathbb 1[i=j]-\hat y_i)$.
- CE: $\partial\mathcal L/\partial\hat y=-\frac1{\hat y_\ell}e_\ell\Rightarrow\partial\mathcal L/\partial a_i=\hat y_i-\mathbb 1[i=\ell]$.
- Element form: $\partial\mathcal L/\partial h_{ij}=\sum_m(\partial\mathcal L/\partial a_{i+1,m})\,W_{i+1,m,j}$ (sum over every neuron $j$ feeds).
- Chain rule over paths: $\partial p/\partial z=\sum_m(\partial p/\partial q_m)(\partial q_m/\partial z)$.
- **Shape rule:** $\nabla W_i$ has the same shape as $W_i$ ($m\times p$) $=(m\times1)(1\times p)$. If shapes don't match, you forgot a transpose.
- **Gradient check:** $\bigl(\mathcal L(\theta+\epsilon)-\mathcal L(\theta-\epsilon)\bigr)/(2\epsilon)$ with $\epsilon\approx10^{-6}$ should match backprop.

> [!TIP]
> **Recipe:** forward pass (store every $a$, $h$) $\to$ output gradient $\to$ for each layer from the top: $\nabla W=\nabla a\,h^\top$, $\nabla h=W^\top\nabla a$, $\nabla a=\nabla h\odot g'$ $\to$ GD step $W\leftarrow W-\eta\nabla W$.

<div class="fig" role="img" aria-label="Forward and backward pass through the layers">
<svg viewBox="0 0 300 92" width="600" style="font-family:var(--font)" aria-hidden="true">
<rect x="2" y="30" width="44" height="22" rx="3" style="fill:var(--surface);stroke:var(--fg-2);stroke-width:1.2"/>
<text x="24" y="45" text-anchor="middle" style="fill:var(--fg);font-size:7.8px;font-weight:700">h₀ = x</text>
<rect x="80" y="30" width="44" height="22" rx="3" style="fill:var(--surface);stroke:var(--fg-2);stroke-width:1.2"/>
<text x="102" y="45" text-anchor="middle" style="fill:var(--fg);font-size:7.8px;font-weight:700">a₁ → h₁</text>
<rect x="158" y="30" width="44" height="22" rx="3" style="fill:var(--surface);stroke:var(--fg-2);stroke-width:1.2"/>
<text x="180" y="45" text-anchor="middle" style="fill:var(--fg);font-size:7.8px;font-weight:700">a₂ → h₂</text>
<rect x="236" y="30" width="44" height="22" rx="3" style="fill:var(--surface);stroke:var(--fg-2);stroke-width:1.2"/>
<text x="258" y="45" text-anchor="middle" style="fill:var(--fg);font-size:7.8px;font-weight:700">a_L → ŷ</text>
<line x1="46" y1="36" x2="78" y2="36" style="stroke:var(--fg-2);stroke-width:1.2"/>
<polygon points="78.0,36.0 72.0,39.0 72.0,33.0" style="fill:var(--fg-2)"/>
<line x1="80" y1="47" x2="48" y2="47" style="stroke:var(--fg-2);stroke-width:1.2;stroke-dasharray:3 2"/>
<polygon points="48.0,47.0 54.0,44.0 54.0,50.0" style="fill:var(--fg-2)"/>
<line x1="124" y1="36" x2="156" y2="36" style="stroke:var(--fg-2);stroke-width:1.2"/>
<polygon points="156.0,36.0 150.0,39.0 150.0,33.0" style="fill:var(--fg-2)"/>
<line x1="158" y1="47" x2="126" y2="47" style="stroke:var(--fg-2);stroke-width:1.2;stroke-dasharray:3 2"/>
<polygon points="126.0,47.0 132.0,44.0 132.0,50.0" style="fill:var(--fg-2)"/>
<line x1="202" y1="36" x2="234" y2="36" style="stroke:var(--fg-2);stroke-width:1.2"/>
<polygon points="234.0,36.0 228.0,39.0 228.0,33.0" style="fill:var(--fg-2)"/>
<line x1="236" y1="47" x2="204" y2="47" style="stroke:var(--fg-2);stroke-width:1.2;stroke-dasharray:3 2"/>
<polygon points="204.0,47.0 210.0,44.0 210.0,50.0" style="fill:var(--fg-2)"/>
<text x="150" y="18" text-anchor="middle" style="fill:var(--fg);font-size:8.2px">forward: a = Wh + b,  h = g(a)</text>
<text x="150" y="70" text-anchor="middle" style="fill:var(--fg);font-size:8.2px">backward: ∇h = Wᵀ∇a,  ∇a = ∇h ⊙ g′(a),  ∇W = ∇a hᵀ</text>
<text x="256" y="84" text-anchor="middle" style="fill:var(--fg);font-size:8.2px;font-weight:700">start: ŷ − e_ℓ</text>
</svg>
<p class="fig-cap">The forward pass stores every a and h; the backward pass reuses them layer by layer, starting from ŷ − e<sub>ℓ</sub>.</p>
</div>


> [!EXAMPLE]
> **Worked check.** $x=(1,1)$, $W_1=\begin{bmatrix}1&0\\-1&1\end{bmatrix}$, $W_2=\begin{bmatrix}2&-1\\0&1\end{bmatrix}$, sigmoid hidden, softmax, $\ell=1$: $a_1=(1,0)$, $h_1=(0.731,0.5)$, $a_2=(0.962,0.5)$, $\hat y=(0.614,0.386)$, $\mathcal L=0.489$; $\nabla a_2=(-0.386,0.386)$; $\nabla h_1=(-0.773,0.773)$; $\nabla a_1=(-0.152,0.193)$. The full walk-through is in the [Backprop Formula Sheet](../granular-dl-concepts/backprop-formula-sheet.md).

**Scalar networks: chain each path.** For $\hat y=w_3\sigma(w_1x)+w_4\sigma(w_2x)$ with ½ squared error, $\partial\mathcal L/\partial w_1=(\hat y-y)\,w_3\,h_1(1-h_1)\,x$. The factor is $x$ (not $-x$) even if $w_2$ is negative. With a sigmoid output and BCE: $\partial\mathcal L/\partial w_1=(\hat y-y)\,v_1\,h_1(1-h_1)\,x$. For multiple paths, **sum** the products over every path. "$\ln3$" questions: $\sigma(\pm\ln3)=0.75/0.25$ and $\sigma'=0.1875$.

### Vanishing gradients and why cross-entropy

Each sigmoid layer multiplies the backward signal by $\sigma'\le0.25$, so through $L$ layers it is at most **$0.25^L$** ($L=3$: 0.016; $L=5$: 0.001) times the weights. Early layers learn slowly.

With a sigmoid output, $y=1$ and a badly wrong $\hat y=0.01$: squared error gives $\partial\mathcal L/\partial z=(\hat y-y)\hat y(1-\hat y)=\mathbf{-0.0098}$, while BCE gives $\hat y-y=\mathbf{-0.99}$. CE keeps learning when the output saturates, which is why classification uses CE.

### Initialisation, symmetry, collapse

- **$W_2=0$ (last layer):** $\nabla W_2=\nabla a_2h_1^\top\ne0$, so $W_2$ changes; but $\nabla h_1=W_2^\top\nabla a_2=0$, so **$W_1$ is unchanged** on step 1.
- **Identical neurons** (same $w$, $b$): same output, same gradient, so they never differ and behave like **one neuron**. Gradients are equal, **not zero**.
- All $W_1=0$ makes every $h=0.5$, so the output is constant for any input (4 hidden, $W_2$ all 50, $b_2=10$ gives 110).
- **Linear activations** everywhere collapse to one affine map, so $\text{softmax}(Wx+b)$ gives linear boundaries only. Neural-network boundaries are **not always non-linear**.
- **$\text{ReLU}(\alpha z)=\alpha\,\text{ReLU}(z)$ for $\alpha>0$ only.** Scale first-layer $(w,b)$ by $\alpha$ and divide the next weight by $\alpha$: unchanged iff ReLU and $\alpha>0$. For sigmoid it changes.

## Week 4: optimisers, batching, schedules

### Vanilla (batch) GD on quadratics

$w_{t+1}=w_t-\eta\nabla\mathcal L(w_t)$, with the gradient over all $N$ points, so 1 update per epoch. For $\mathcal L=aw^2$: $w_{t+1}=(1-2a\eta)\,w_t$, which converges iff $\mathbf{0<\eta<1/a}$. For $\mathcal L=(w-c)^2$: $w_{t+1}-c=(1-2\eta)(w_t-c)$.

<div class="fig" role="img" aria-label="Loss curves of gradient descent on w squared for several learning rates">
<svg viewBox="0 0 300 108" width="600" style="font-family:var(--font)" aria-hidden="true">
<line x1="26" y1="90" x2="294" y2="90" style="stroke:var(--fg-2);stroke-width:.8"/>
<line x1="26" y1="90" x2="26" y2="6" style="stroke:var(--fg-2);stroke-width:.8"/>
<line x1="26" y1="90" x2="26" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="26" y="99" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">0</text>
<line x1="115.3" y1="90" x2="115.3" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="115.3" y="99" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">2</text>
<line x1="204.7" y1="90" x2="204.7" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="204.7" y="99" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">4</text>
<line x1="294" y1="90" x2="294" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="294" y="99" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">6</text>
<line x1="26" y1="90" x2="294" y2="90" style="stroke:var(--line);stroke-width:.5"/>
<text x="23" y="93" text-anchor="end" style="fill:var(--fg);font-size:7.5px">0</text>
<line x1="26" y1="64.2" x2="294" y2="64.2" style="stroke:var(--line);stroke-width:.5"/>
<text x="23" y="67.2" text-anchor="end" style="fill:var(--fg);font-size:7.5px">2</text>
<line x1="26" y1="38.3" x2="294" y2="38.3" style="stroke:var(--line);stroke-width:.5"/>
<text x="23" y="41.3" text-anchor="end" style="fill:var(--fg);font-size:7.5px">4</text>
<line x1="26" y1="12.5" x2="294" y2="12.5" style="stroke:var(--line);stroke-width:.5"/>
<text x="23" y="15.5" text-anchor="end" style="fill:var(--fg);font-size:7.5px">6</text>
<text x="29" y="14" text-anchor="start" style="fill:var(--fg);font-size:8px">loss w²</text>
<polyline points="26,38.3 70.7,56.9 115.3,68.8 160,76.4 204.7,81.3 249.3,84.4 294,86.4" style="fill:none;stroke:var(--blue-ink);stroke-width:1.8"/>
<polyline points="26,38.3 70.7,81.7 115.3,88.7 160,89.8 204.7,90 249.3,90 294,90" style="fill:none;stroke:var(--red-ink);stroke-width:1.6;stroke-dasharray:5 2"/>
<polyline points="26,38.3 70.7,90 115.3,90 160,90 204.7,90 249.3,90 294,90" style="fill:none;stroke:var(--green-ink);stroke-width:1.6;stroke-dasharray:1.5 1.5"/>
<polyline points="26,38.3 70.7,15.6 115.3,7.3 160,7.3 204.7,7.3 249.3,7.3 294,7.3" style="fill:none;stroke:var(--yellow-ink);stroke-width:1.4;stroke-dasharray:6 2 1.5 2"/>
<line x1="124.3" y1="21.5" x2="140.3" y2="21.5" style="stroke:var(--blue-ink);stroke-width:1.8"/>
<text x="144.3" y="24.5" text-anchor="start" style="fill:var(--fg);font-size:7.6px">η=0.1 and η=0.9 (r=±0.8): same curve</text>
<line x1="124.3" y1="31.5" x2="140.3" y2="31.5" style="stroke:var(--red-ink);stroke-width:1.6;stroke-dasharray:5 2"/>
<text x="144.3" y="34.5" text-anchor="start" style="fill:var(--fg);font-size:7.6px">η=0.3 (r=0.4)</text>
<line x1="124.3" y1="41.5" x2="140.3" y2="41.5" style="stroke:var(--green-ink);stroke-width:1.6;stroke-dasharray:1.5 1.5"/>
<text x="144.3" y="44.5" text-anchor="start" style="fill:var(--fg);font-size:7.6px">η=0.5 (r=0): one step</text>
<line x1="124.3" y1="51.5" x2="140.3" y2="51.5" style="stroke:var(--yellow-ink);stroke-width:1.4;stroke-dasharray:6 2 1.5 2"/>
<text x="144.3" y="54.5" text-anchor="start" style="fill:var(--fg);font-size:7.6px">η=1.1 (r=−1.2): diverges</text>
</svg>
<p class="fig-cap">𝓛 = w², w₀ = 2: each step multiplies w by r = 1 − 2η. Converges iff |r| &lt; 1.</p>
</div>


| Factor $r=1-2a\eta$ | Behaviour |
|---|---|
| $0<r<1$ | smooth, monotone convergence |
| $r=0$ | minimum in **one** step ($\eta=1/(2a)$) |
| $-1<r<0$ | oscillates (sign flips) but converges |
| $r=-1$ | bounces $\pm w_0$ forever |
| $r<-1$ | diverges |

- Loss $\propto r^{2t}$, so $\eta=0.1$ and $\eta=0.9$ on $w^2$ give the **same loss curve**.
- $w^2$ with $\eta=0.3$: loss $\times0.16$ per step ($4\to0.64\to0.10$). $\eta=1.1$: $\times1.44$ ($4\to5.76\to8.29$).
- $x^2+y^2$ with $\eta=0.2$: factor $0.6$ per coordinate; 2 steps give $0.36$.
- Small $\eta$ is slow; large $\eta$ oscillates or diverges. "Vanilla GD never oscillates" is **False**.

### Momentum

- **Lecture form:** $u_t=\gamma u_{t-1}+\eta\nabla w_t$, $w_{t+1}=w_t-u_t$.
- **Notes form:** $u_t=\beta u_{t-1}+\nabla w_t$, $w_{t+1}=w_t-\eta u_t$ (with $u_{-1}=0$).
- **History:** $u_t=\sum_{\tau=0}^{t}\beta^{t-\tau}\nabla w_\tau$. A constant gradient $g$ gives a step that tends to **$\eta g/(1-\beta)$**.
- Step multiplier $1/(1-\beta)$: ×2 ($\beta=0.5$), ×5 (0.8), ×10 (0.9), ×100 (0.99).
- Momentum takes big steps on gentle slopes, **overshoots** and oscillates, yet still converges faster than GD. Larger $\beta$ means larger, longer oscillations. $\beta=0$ is vanilla GD.
- **Two-step-to-minimum:** with $\nabla=kw$ and $c=\eta k$, $w_2=[(1-c)^2-c\beta]\,w_0$, so $\beta=(1-c)^2/c$. For $x^2+y^2$, $\eta=0.2$: $c=0.4$ and $\beta=0.9$.
- The other sign convention ($u=\beta u-\nabla$, $w=w+\eta u$) gives the same numbers; just track signs.

| Step (constant $\nabla=1$, $\beta=0.9$) | 0 | 1 | 2 | 3 | 4 | $\infty$ |
|---|---|---|---|---|---|---|
| $u_t=\beta u_{t-1}+1$ | 1 | 1.9 | 2.71 | 3.44 | 4.10 | 10 |

> [!NOTE]
> Momentum is an exponentially weighted average of past gradients. Directions that agree step after step accumulate; directions that flip sign cancel. It overshoots for the same reason: the stored velocity takes time to reverse. It helps most on elongated contours (steep in one direction, flat in the other).

<div class="fig" role="img" aria-label="GD zig-zag versus momentum on elongated contours">
<svg viewBox="0 0 300 105" width="600" style="font-family:var(--font)" aria-hidden="true">
<ellipse cx="150" cy="52.5" rx="34.6" ry="10.5" style="fill:none;stroke:var(--line);stroke-width:.8"/>
<ellipse cx="150" cy="52.5" rx="69.1" ry="20.9" style="fill:none;stroke:var(--line);stroke-width:.8"/>
<ellipse cx="150" cy="52.5" rx="103.7" ry="31.4" style="fill:none;stroke:var(--line);stroke-width:.8"/>
<ellipse cx="150" cy="52.5" rx="138.2" ry="41.8" style="fill:none;stroke:var(--line);stroke-width:.8"/>
<polyline points="20.4,17.6 26.2,80.4 31.8,30.2 37.1,70.4 42.2,38.2 47.1,63.9 51.7,43.4 56.1,59.8 60.3,46.6 64.4,57.2 68.2,48.8 71.9,55.5 75.4,50.1 78.8,54.4 82,51 85,53.7 88,51.5" style="fill:none;stroke:var(--green-ink);stroke-width:1.4;stroke-dasharray:1.5 1.5"/>
<polyline points="20.4,17.6 23.3,48.3 27.8,70.4 33.1,67.9 38.9,52.8 44.9,43.5 50.7,45.8 56.4,53.1 61.9,56.9 67.2,55.3 72.1,51.9 76.8,50.4 81.2,51.3 85.4,52.9 89.3,53.5 93,53 96.5,52.2" style="fill:none;stroke:var(--blue-ink);stroke-width:2.0"/>
<circle cx="150" cy="52.5" r="2.5" style="fill:var(--fg-2)"/>
<line x1="11.8" y1="82.7" x2="27.8" y2="82.7" style="stroke:var(--green-ink);stroke-width:1.4;stroke-dasharray:1.5 1.5"/>
<text x="31.8" y="85.7" text-anchor="start" style="fill:var(--fg);font-size:7.6px">GD: zig-zags across the steep axis, crawls along the flat one</text>
<line x1="11.8" y1="92.7" x2="27.8" y2="92.7" style="stroke:var(--blue-ink);stroke-width:2"/>
<text x="31.8" y="95.7" text-anchor="start" style="fill:var(--fg);font-size:7.6px">momentum: sideways swings cancel, forward pushes add</text>
</svg>
<p class="fig-cap">Elongated contours: GD zig-zags across the steep axis; momentum's sideways swings cancel while forward pushes add.</p>
</div>


### Nesterov Accelerated Gradient (NAG)

- **Look ahead:** $w_{\text{look}}=w_t-\gamma u_{t-1}$. Then $u_t=\gamma u_{t-1}+\eta\nabla\mathcal L(w_{\text{look}})$ and $w_{t+1}=w_t-u_t$.
- Notes form: $u_t=\beta u_{t-1}+\nabla(w_t-\beta u_{t-1})$, $w_{t+1}=w_t-\eta u_t$. **Use whatever the question prints.**
- Key difference from momentum: the gradient is taken at the **look-ahead point** ("look before you leap"). It gives smaller overshoots and fewer U-turns, but is not always faster ($\gamma=0.5$ on $(w-4)^2$: momentum 5-step loss $0.0011$ vs NAG $0.151$).
- $(w-4)^2$, $\eta=0.1$, $\gamma=0.9$: momentum peaks at $6.84$, NAG at $5.33$.

<div class="fig" role="img" aria-label="Trajectories of GD, momentum and NAG on (w-4) squared">
<svg viewBox="0 0 300 108" width="600" style="font-family:var(--font)" aria-hidden="true">
<line x1="26" y1="90" x2="294" y2="90" style="stroke:var(--fg-2);stroke-width:.8"/>
<line x1="26" y1="90" x2="26" y2="6" style="stroke:var(--fg-2);stroke-width:.8"/>
<line x1="26" y1="90" x2="26" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="26" y="99" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">0</text>
<line x1="93" y1="90" x2="93" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="93" y="99" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">5</text>
<line x1="160" y1="90" x2="160" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="160" y="99" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">10</text>
<line x1="227" y1="90" x2="227" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="227" y="99" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">15</text>
<line x1="294" y1="90" x2="294" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="294" y="99" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">20</text>
<line x1="26" y1="90" x2="294" y2="90" style="stroke:var(--line);stroke-width:.5"/>
<text x="23" y="93" text-anchor="end" style="fill:var(--fg);font-size:7.5px">0</text>
<line x1="26" y1="67.6" x2="294" y2="67.6" style="stroke:var(--line);stroke-width:.5"/>
<text x="23" y="70.6" text-anchor="end" style="fill:var(--fg);font-size:7.5px">2</text>
<line x1="26" y1="45.2" x2="294" y2="45.2" style="stroke:var(--line);stroke-width:.5"/>
<text x="23" y="48.2" text-anchor="end" style="fill:var(--fg);font-size:7.5px">4</text>
<line x1="26" y1="22.8" x2="294" y2="22.8" style="stroke:var(--line);stroke-width:.5"/>
<text x="23" y="25.8" text-anchor="end" style="fill:var(--fg);font-size:7.5px">6</text>
<text x="29" y="14" text-anchor="start" style="fill:var(--fg);font-size:8px">w</text>
<polyline points="26,45.2 294,45.2" style="fill:none;stroke:var(--muted);stroke-width:0.8;stroke-dasharray:2 2"/>
<polyline points="26,90 39.4,81 52.8,73.9 66.2,68.1 79.6,63.6 93,59.9 106.4,56.9 119.8,54.6 133.2,52.7 146.6,51.2 160,50 173.4,49 186.8,48.3 200.2,47.7 213.6,47.2 227,46.8 240.4,46.5 253.8,46.2 267.2,46 280.6,45.8 294,45.7" style="fill:none;stroke:var(--green-ink);stroke-width:1.4;stroke-dasharray:1.5 1.5"/>
<polyline points="26,90 39.4,81 52.8,65.8 66.2,48 79.6,31.4 93,19.2 106.4,13.4 119.8,14.6 133.2,21.8 146.6,32.9 160,45.4 173.4,56.6 186.8,64.4 200.2,67.6 213.6,66 227,60.4 240.4,52.3 253.8,43.6 267.2,36.1 280.6,31.2 294,29.6" style="fill:none;stroke:var(--blue-ink);stroke-width:2"/>
<polyline points="26,90 39.4,81 52.8,67.4 66.2,53.2 79.6,41.3 93,33.6 106.4,30.3 119.8,30.9 133.2,34.2 146.6,38.8 160,43.4 173.4,47 186.8,49.3 200.2,50.1 213.6,49.7 227,48.5 240.4,47 253.8,45.5 267.2,44.4 280.6,43.8 294,43.6" style="fill:none;stroke:var(--red-ink);stroke-width:1.6;stroke-dasharray:5 2"/>
<line x1="154.6" y1="9.4" x2="170.6" y2="9.4" style="stroke:var(--green-ink);stroke-width:1.4;stroke-dasharray:1.5 1.5"/>
<text x="174.6" y="12.4" text-anchor="start" style="fill:var(--fg);font-size:7.6px">vanilla GD</text>
<line x1="154.6" y1="19.4" x2="170.6" y2="19.4" style="stroke:var(--blue-ink);stroke-width:2"/>
<text x="174.6" y="22.4" text-anchor="start" style="fill:var(--fg);font-size:7.6px">momentum (peaks 6.84)</text>
<line x1="154.6" y1="29.4" x2="170.6" y2="29.4" style="stroke:var(--red-ink);stroke-width:1.6;stroke-dasharray:5 2"/>
<text x="174.6" y="32.4" text-anchor="start" style="fill:var(--fg);font-size:7.6px">NAG (peaks 5.33)</text>
</svg>
<p class="fig-cap">(w−4)², η = 0.1, γ = 0.9: momentum overshoots most, NAG brakes earlier, GD never overshoots.</p>
</div>

- $\gamma=0$ makes both reduce to vanilla GD. NAG is not restricted to convex problems.
- If the slope at the look-ahead point has already flipped, the correction starts one step earlier, which gives damped oscillation.

| Trajectory looks like | Algorithm |
|---|---|
| smooth, no overshoot, slow on flats | Vanilla GD |
| big overshoots, many U-turns | Momentum |
| smaller overshoots, damped | NAG |

**Trace** $(w-4)^2$, $w_0=0$, $\eta=0.1$, $\gamma=0.5$: GD $0.8,\ 1.44,\ 1.95$ · Momentum $0.8,\ 1.84,\ 2.79$ · NAG $0.8,\ 1.76,\ 2.59$.

### Batch vs stochastic vs mini-batch

**Updates per epoch:** vanilla/batch $=1$ · SGD $=N$ · mini-batch $=\lceil N/B\rceil$. Total updates are updates per epoch × epochs. Epochs = total batches $\div\lceil N/B\rceil$.

- Use only the **training split**: $10\,000\times80\%=8\,000$, $B=32$, 100 epochs gives $25\,000$ updates.
- Non-integer $N/B$ gives an extra partial batch (unless told to drop it): $1050/100\Rightarrow11$.
- 10 000 batches of 20 on $N=1000$ is 50 per epoch, so **200 epochs**.
- 1 000 classes × 32, class-pure batches of 32, 32 epochs gives 32 000; SGD gives 1 024 000. Batch composition doesn't change the count.
- The SGD gradient is a noisy, unbiased estimate; there is no guarantee each step lowers the loss.
- Variance of the mini-batch gradient $\propto1/B$ (std $\propto1/\sqrt B$): $B$ 32 → 128 gives variance $\tfrac14$.
- Batch GD is impractical for huge $N$ because **each update needs a full pass** (cost), not mainly RAM.

<div class="fig" role="img" aria-label="Paths of batch, mini-batch and stochastic gradient descent">
<svg viewBox="0 0 300 80" width="600" style="font-family:var(--font)" aria-hidden="true">
<ellipse cx="236.4" cy="29.8" rx="4" ry="4" style="fill:var(--fg-2)"/>
<ellipse cx="236.4" cy="29.8" rx="16.8" ry="8.4" style="fill:none;stroke:var(--line);stroke-width:.8"/>
<ellipse cx="236.4" cy="29.8" rx="33.6" ry="16.8" style="fill:none;stroke:var(--line);stroke-width:.8"/>
<ellipse cx="236.4" cy="29.8" rx="50.4" ry="25.2" style="fill:none;stroke:var(--line);stroke-width:.8"/>
<polyline points="20.4,12.8 80.9,17.6 124.4,21 155.8,23.5 178.4,25.2 194.6,26.5 206.3,27.4 214.7,28.1 220.8,28.6 225.2,28.9 228.3,29.2 230.6,29.3 232.2,29.5 233.4,29.6 234.2,29.6" style="fill:none;stroke:var(--blue-ink);stroke-width:2"/>
<polyline points="20.4,12.8 80.9,22.3 124.4,16.9 155.8,26.9 178.4,22.3 194.6,29 206.3,25.3 214.7,29.9 220.8,27 225.2,30.2 228.3,28.1 230.6,30.3 232.2,28.7 233.4,30.2 234.2,29.1" style="fill:none;stroke:var(--red-ink);stroke-width:1.4;stroke-dasharray:5 2"/>
<polyline points="20.4,12.8 80.9,29.8 124.4,10.6 155.8,32.3 178.4,17.7 194.6,32.9 206.3,22 214.7,32.7 220.8,24.6 225.2,32.3 228.3,26.3 230.6,31.8 232.2,27.4 233.4,31.3 234.2,28.1" style="fill:none;stroke:var(--green-ink);stroke-width:1.3;stroke-dasharray:1.5 1.5"/>
<line x1="14.6" y1="54.3" x2="30.6" y2="54.3" style="stroke:var(--blue-ink);stroke-width:2"/>
<text x="34.6" y="57.3" text-anchor="start" style="fill:var(--fg);font-size:7.6px">batch GD: exact ∇, 1 update/epoch</text>
<line x1="14.6" y1="64.3" x2="30.6" y2="64.3" style="stroke:var(--red-ink);stroke-width:1.4;stroke-dasharray:5 2"/>
<text x="34.6" y="67.3" text-anchor="start" style="fill:var(--fg);font-size:7.6px">mini-batch: ⌈N/B⌉ updates, var ∝ 1/B</text>
<line x1="14.6" y1="74.3" x2="30.6" y2="74.3" style="stroke:var(--green-ink);stroke-width:1.3;stroke-dasharray:1.5 1.5"/>
<text x="34.6" y="77.3" text-anchor="start" style="fill:var(--fg);font-size:7.6px">SGD: N noisy updates/epoch</text>
</svg>
<p class="fig-cap">Smaller batches: more updates per epoch, noisier path.</p>
</div>


| Convergence statement | Verdict |
|---|---|
| Batch GD always reaches the global optimum | F |
| Convex loss, suitable $\eta$: batch GD guaranteed, SGD not | T |
| SGD computes the true gradient | F |
| Batch GD, smooth loss, small enough $\eta$: every step decreases the loss | T |
| Momentum can overshoot a narrow valley | T |

| Term | Meaning |
|---|---|
| Epoch | one pass over all $N$ training points |
| Step / iteration / update | one parameter update |
| Batch size $B$ | points used per update ($B=N$ batch, $B=1$ SGD) |

**Momentum on mini-batch linear regression.** $J=\frac1{2m}\sum(wx-y)^2$ gives $\nabla J=\frac1m\sum(wx_i-y_i)x_i$. For batch $\{(1,2),(2,4)\}$ and $w=1$: $\nabla=-2.5$. The optimum is $w^*=\sum xy/\sum x^2$.

### Learning-rate schedules

- **Step decay:** $\eta\times k$ every few epochs (e.g. halve every 5), or halve when validation error rises.
- **Exponential:** $\eta_t=\eta_0e^{-kt}$. **1/t:** $\eta_t=\eta_0/(1+kt)$.
- **[!]** $t$ counts **updates** and starts at 0, so the **last update uses $t=T-1$**.
- 12 samples, vanilla GD, 4 epochs is 4 updates, so $\eta_3=0.8e^{-0.6}=0.439$. SGD with 5 samples for 2 epochs is 10 updates, so the last $t=9$.

<div class="fig" role="img" aria-label="Step, exponential and 1/t learning-rate schedules">
<svg viewBox="0 0 300 105" width="600" style="font-family:var(--font)" aria-hidden="true">
<line x1="26" y1="87" x2="294" y2="87" style="stroke:var(--fg-2);stroke-width:.8"/>
<line x1="26" y1="87" x2="26" y2="6" style="stroke:var(--fg-2);stroke-width:.8"/>
<line x1="26" y1="87" x2="26" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="26" y="96" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">0</text>
<line x1="93" y1="87" x2="93" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="93" y="96" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">5</text>
<line x1="160" y1="87" x2="160" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="160" y="96" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">10</text>
<line x1="227" y1="87" x2="227" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="227" y="96" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">15</text>
<line x1="294" y1="87" x2="294" y2="6" style="stroke:var(--line);stroke-width:.5"/>
<text x="294" y="96" text-anchor="middle" style="fill:var(--fg);font-size:7.5px">20</text>
<line x1="26" y1="87" x2="294" y2="87" style="stroke:var(--line);stroke-width:.5"/>
<text x="23" y="90" text-anchor="end" style="fill:var(--fg);font-size:7.5px">0</text>
<line x1="26" y1="50.2" x2="294" y2="50.2" style="stroke:var(--line);stroke-width:.5"/>
<text x="23" y="53.2" text-anchor="end" style="fill:var(--fg);font-size:7.5px">0.25</text>
<line x1="26" y1="13.4" x2="294" y2="13.4" style="stroke:var(--line);stroke-width:.5"/>
<text x="23" y="16.4" text-anchor="end" style="fill:var(--fg);font-size:7.5px">0.5</text>
<text x="294" y="84" text-anchor="end" style="fill:var(--fg);font-size:8px">t</text>
<text x="29" y="14" text-anchor="start" style="fill:var(--fg);font-size:8px">η</text>
<polyline points="26,13.4 29.4,13.4 32.7,13.4 36,13.4 39.4,13.4 42.8,13.4 46.1,13.4 49.5,13.4 52.8,13.4 56.2,13.4 59.5,13.4 62.9,13.4 66.2,13.4 69.6,13.4 72.9,13.4 76.2,13.4 79.6,13.4 82.9,13.4 86.3,13.4 89.7,13.4 93,50.2 96.4,50.2 99.7,50.2 103,50.2 106.4,50.2 109.8,50.2 113.1,50.2 116.5,50.2 119.8,50.2 123.1,50.2 126.5,50.2 129.9,50.2 133.2,50.2 136.6,50.2 139.9,50.2 143.2,50.2 146.6,50.2 149.9,50.2 153.3,50.2 156.7,50.2 160,68.6 163.3,68.6 166.7,68.6 170,68.6 173.4,68.6 176.8,68.6 180.1,68.6 183.5,68.6 186.8,68.6 190.2,68.6 193.5,68.6 196.8,68.6 200.2,68.6 203.5,68.6 206.9,68.6 210.2,68.6 213.6,68.6 217,68.6 220.3,68.6 223.7,68.6 227,77.8 230.3,77.8 233.7,77.8 237,77.8 240.4,77.8 243.8,77.8 247.1,77.8 250.5,77.8 253.8,77.8 257.1,77.8 260.5,77.8 263.9,77.8 267.2,77.8 270.5,77.8 273.9,77.8 277.2,77.8 280.6,77.8 283.9,77.8 287.3,77.8 290.7,77.8 294,82.4" style="fill:none;stroke:var(--blue-ink);stroke-width:2"/>
<polyline points="26,13.4 29.4,16.1 32.7,18.7 36,21.2 39.4,23.6 42.8,26 46.1,28.2 49.5,30.4 52.8,32.4 56.2,34.5 59.5,36.4 62.9,38.3 66.2,40 69.6,41.8 72.9,43.4 76.2,45 79.6,46.6 82.9,48.1 86.3,49.5 89.7,50.9 93,52.2 96.4,53.5 99.7,54.7 103,55.9 106.4,57.1 109.8,58.2 113.1,59.2 116.5,60.2 119.8,61.2 123.1,62.2 126.5,63.1 129.9,64 133.2,64.8 136.6,65.6 139.9,66.4 143.2,67.2 146.6,67.9 149.9,68.6 153.3,69.3 156.7,69.9 160,70.6 163.3,71.2 166.7,71.8 170,72.3 173.4,72.9 176.8,73.4 180.1,73.9 183.5,74.4 186.8,74.8 190.2,75.3 193.5,75.7 196.8,76.1 200.2,76.5 203.5,76.9 206.9,77.3 210.2,77.6 213.6,78 217,78.3 220.3,78.6 223.7,78.9 227,79.2 230.3,79.5 233.7,79.8 237,80.1 240.4,80.3 243.8,80.6 247.1,80.8 250.5,81 253.8,81.3 257.1,81.5 260.5,81.7 263.9,81.9 267.2,82.1 270.5,82.2 273.9,82.4 277.2,82.6 280.6,82.7 283.9,82.9 287.3,83 290.7,83.2 294,83.3" style="fill:none;stroke:var(--red-ink);stroke-width:1.5;stroke-dasharray:5 2"/>
<polyline points="26,13.4 29.4,18.5 32.7,23 36,26.9 39.4,30.4 42.8,33.4 46.1,36.2 49.5,38.7 52.8,41 56.2,43 59.5,44.9 62.9,46.7 66.2,48.2 69.6,49.7 72.9,51.1 76.2,52.3 79.6,53.5 82.9,54.6 86.3,55.7 89.7,56.6 93,57.5 96.4,58.4 99.7,59.2 103,60 106.4,60.7 109.8,61.4 113.1,62 116.5,62.7 119.8,63.2 123.1,63.8 126.5,64.3 129.9,64.9 133.2,65.3 136.6,65.8 139.9,66.3 143.2,66.7 146.6,67.1 149.9,67.5 153.3,67.9 156.7,68.2 160,68.6 163.3,68.9 166.7,69.3 170,69.6 173.4,69.9 176.8,70.2 180.1,70.5 183.5,70.7 186.8,71 190.2,71.2 193.5,71.5 196.8,71.7 200.2,72 203.5,72.2 206.9,72.4 210.2,72.6 213.6,72.8 217,73 220.3,73.2 223.7,73.4 227,73.6 230.3,73.8 233.7,74 237,74.1 240.4,74.3 243.8,74.5 247.1,74.6 250.5,74.8 253.8,74.9 257.1,75.1 260.5,75.2 263.9,75.4 267.2,75.5 270.5,75.6 273.9,75.8 277.2,75.9 280.6,76 283.9,76.1 287.3,76.3 290.7,76.4 294,76.5" style="fill:none;stroke:var(--green-ink);stroke-width:1.4;stroke-dasharray:1.5 1.5"/>
<line x1="166.7" y1="13.4" x2="182.7" y2="13.4" style="stroke:var(--blue-ink);stroke-width:2"/>
<text x="186.7" y="16.4" text-anchor="start" style="fill:var(--fg);font-size:7.6px">step decay: halve every 5</text>
<line x1="166.7" y1="23.4" x2="182.7" y2="23.4" style="stroke:var(--red-ink);stroke-width:1.5;stroke-dasharray:5 2"/>
<text x="186.7" y="26.4" text-anchor="start" style="fill:var(--fg);font-size:7.6px">exponential: η₀e^(−kt)</text>
<line x1="166.7" y1="33.4" x2="182.7" y2="33.4" style="stroke:var(--green-ink);stroke-width:1.4;stroke-dasharray:1.5 1.5"/>
<text x="186.7" y="36.4" text-anchor="start" style="fill:var(--fg);font-size:7.6px">1/t: η₀/(1+kt)</text>
</svg>
<p class="fig-cap">η₀ = 0.5. All three shrink η as training proceeds (annealing): big steps early, fine steps near the minimum.</p>
</div>

- **LR strategies:** step decay, exponential, 1/t, line search. Momentum and SGD are **optimisers**, not LR strategies.
- Tuning: try $\eta$ on a log scale ($10^{-4}\dots1$), then refine. **Line search:** try several $\eta$ each step and keep the lowest-loss $w$.
- Momentum schedule (Sutskever et al. 2013): $\beta_t=\min\bigl(1-2^{-1-\log_2(\lfloor t/250\rfloor+1)},\ \beta_{\max}\bigr)$ with $\beta_{\max}\in\{0.999,0.995,0.99,0.9,0\}$. Recognise only.
- Why schedules: a large constant $\eta$ overshoots near the minimum, a small one is slow early. Decay gives a fast start and a fine finish (annealing). Ideally $\eta$ is small where gradients are large and large where they are small; adaptive methods do this later in the course.
- Why not just raise $\eta$ instead of using momentum: on steep slopes the large gradient times large $\eta$ blows up.

**Reading loss curves.** Smooth but slow means $\eta$ too small · fast and smooth is good · zig-zag or rising means $\eta$ too large · bigger momentum means bigger oscillations.

## Numbers to know

| $z$ | 0 | 0.5 | 1 | 1.5 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|---|---|
| $\sigma(z)$ | 0.5 | 0.622 | 0.731 | 0.818 | 0.881 | 0.953 | 0.982 | 0.993 |
| $\sigma'(z)$ | 0.25 | 0.235 | 0.197 | 0.149 | 0.105 | 0.045 | 0.018 | 0.007 |

$\sigma(-z)=1-\sigma(z)$ and $\sigma'$ is symmetric. $\sigma(\ln3)=0.75$, $\sigma(\ln9)=0.9$, $\sigma(\ln k)=k/(k+1)$.

| $x$ | $-3$ | $-2$ | $-1$ | $-0.5$ | 0.5 | 1 | 2 | 3 |
|---|---|---|---|---|---|---|---|---|
| $e^x$ | 0.050 | 0.135 | 0.368 | 0.607 | 1.649 | 2.718 | 7.389 | 20.09 |

| $\ln$ | $2=0.693$ | $3=1.099$ | $4=1.386$ | $5=1.609$ | $10=2.303$ |
|---|---|---|---|---|---|
| $\sqrt{\ }$ | $2=1.414$ | $3=1.732$ | $5=2.236$ | $8=2.828$ | $10=3.162$ |

| $\cos$ | $30^\circ=.866$ | $45^\circ=.707$ | $60^\circ=.5$ | $120^\circ=-.5$ | $135^\circ=-.707$ |
|---|---|---|---|---|---|

| Count | Formula | $n=2/3/4$ |
|---|---|---|
| Input rows | $2^n$ | 4 / 8 / 16 |
| Boolean functions | $2^{2^n}$ | 16 / 256 / 65 536 |
| Separable functions | (no formula) | 14 / 104 / 1 882 |
| Momentum gain | $1/(1-\beta)$ | $\beta=.5\to2$, $.8\to5$, $.9\to10$ |

## Solve-it procedures

> [!TIP]
> **PLA trace:** write a table (point, $y$, $\mathbf{w}$, $\mathbf{w}^\top\mathbf{x}$, pred, action), apply the $\ge$ rule, update only on mistakes, then after the pass re-check every point with the final $\mathbf{w}$.
>
> **Backprop numeric:** forward ($a$, $h$ for every layer) $\to$ output gradient ($\hat y-e_\ell$ or $\hat y-y$) $\to$ $\nabla W=\nabla a\,h^\top$ $\to$ $\nabla h=W^\top\nabla a$ $\to$ $\odot\,g'$ $\to$ repeat $\to$ confirm the loss falls after the step.
>
> **Optimiser trace:** copy the printed update rule, build a table ($t$, $w$, look-ahead, $\nabla$, $u$, $w_{\text{new}}$), set $u_{-1}=0$, watch the signs.
>
> **Statement multi-select:** look for quantifiers (always/single/all), exact vs approximate, learned vs fixed, true gradient vs estimate.
>
> **Graph matching:** sign (direction), centre/intercept, one easy value, steepness or oscillation amount.

## Question variants from past papers

| Variant | Deciding move | Seen in |
|---|---|---|
| $\theta$ from "fires on $M$ tuples" | tail sums of Pascal's row; not in list gives $-1$ | 25T2 |
| MP inhibitory count (NOR) | inputs that must be 0 in every firing row | 25T3 |
| Two images, one MP neuron | count black pixels; $c_0<\theta\le c_1$ | 23T3 |
| Bias interval / no bias | $\max$ 0-row $<-w_0\le\min$ 1-row | 25T3, W1 GA |
| PLA trace / converged? | $\mathbf{w}\cdot\mathbf{x}=0$ counts positive; re-check all with the final $\mathbf{w}$ | 26T1, 26T2 |
| Train, then classify a new point | run PLA to a clean epoch, then $\text{sign}(\mathbf{w}^\top\mathbf{x})$ | 24T1 |
| Angle after update / vs initial | check the mistake first; $\cos=\mathbf{w}^\top\mathbf{x}/\lVert\mathbf{w}\rVert\lVert\mathbf{x}\rVert$ | 23T1, 23T2, 26T2 |
| Count correctly classified | origin is always $+$ without bias | 23T2 |
| $2^n$ vs $2^{2^n}$ | hidden = rows; functions = labelings | W1 GA, 24T2 |
| Valid $w_0$ in 4-neuron net | fixed weights give an interval; free gives any | W2 GA |
| Sigmoid from plot / 2 points | direction, centre $-b/w$, $\sigma(b)$, logits | 24T2, W2 PA |
| Shift / steepness | $b\uparrow$ shifts left; $w\uparrow$ is steeper | 24T1, 25T2 |
| GD step on sigmoid neuron | $(f-y)f(1-f)x$; ½ or not? | 26T1, 26T2 |
| Angle 90°–180° to $\nabla$ | decreases, not maximally | 24T2 |
| Towers count | $2N+1$ (1-D); shared output | W2 GA, 24T1 |
| Parameter count | $\sum(pm+m)$; 2 classes means 2 outputs | all years |
| Inappropriate vectors | length + range + softmax sums to 1 | 22T3, 23T3 |
| Paths to loss | product of later-layer widths | 23T1 |
| Softmax / CE value | uniform gives $\ln k$; inverse via $p/(1-p)$ | 24T1, 25T2, 26T2 |
| Full backprop (2×2) | $\hat y-e$, $\nabla W=\nabla a\,h^\top$, $W^\top$, $\odot\,\sigma'$ | handout, 26T2 |
| Zero / symmetric init | $W_2=0$ freezes $W_1$ on step 1; identical neurons act as one | 25T3, 26T2 |
| ReLU rescaling | $\alpha>0$ only | 26T1 |
| GD on quadratic, X/Y curves | factor $1-2a\eta$ | 25T2, 26T2 |
| Momentum $\beta$ for $w_2=0$ | $\beta=(1-c)^2/c$, $c=\eta k$ | 25T2 |
| Momentum / NAG trace | apply the printed convention exactly | 25T3, 26T1 |
| Match $\beta$ to curves | bigger $\beta$ gives more oscillation | 26T2 |
| Trajectory ↔ GD/Mom/NAG | smooth / big overshoot / damped | 24T1 |
| Updates / epochs | $1$, $N$, $\lceil N/B\rceil$; train split only | all years |
| Batch size vs variance | $\propto1/B$ | 24T2 |
| LR at last update | $t=T-1$ | 26T1 |

## Quick self-test

| # | Question | Answer |
|:---:|---|---|
| 1 | MP, 6 excitatory inputs, fires on 7 tuples. $\theta$? | 5 |
| 2 | Perceptron AND with $\mathbf{w}=(1,1)$: range of $w_0$? | $-2\le w_0<-1$ |
| 3 | $\pm1$ PLA: $\mathbf{w}=(1,1)$, $\mathbf{x}=(-2,1)$, $y=+1$. New $\mathbf{w}$? | $(-1,2)$ |
| 4 | 4 inputs: number of Boolean functions; sufficient hidden size? | 65 536; 16 |
| 5 | $\sigma(wx+b)$ through $(0,0.269),(1,0.731)$? | $w=2$, $b=-1$ |
| 6 | $w=b=0$, $x=1$, $y=1$, ½ loss. $\nabla_b$? | $-0.125$ |
| 7 | 1-D function, 25 towers. Neurons? | 51 |
| 8 | $3\to4\to2$ with bias. Parameters? | 26 |
| 9 | Logits $[0,\ln3]$, true class 1. CE? | $\ln4=1.386$ |
| 10 | $\hat y=(0.2,0.5,0.3)$, true class 2. $\nabla a_L$? | $(0.2,-0.5,0.3)$ |
| 11 | Max $\sigma'$ factor through 3 sigmoid layers? | $0.25^3=0.016$ |
| 12 | $\mathcal L=2w^2$, $\eta=0.2$: factor $r$? Converges for? | $0.2$; $\eta<0.5$ |
| 13 | Notes momentum, $\beta=0.5$, $\eta=1$, gradients 4 then 2. Total move? | $-8$ |
| 14 | $N=600$, $B=64$, 3 epochs. Updates? | 30 |
| 15 | $\eta_t=0.1/(1+t)$, 5 updates. Last $\eta$? | 0.02 |
| 16 | NAG: $w=1$, $\gamma=0.9$, $u_{t-1}=-0.5$. Look-ahead? | 1.45 |
| 17 | Sigmoid + BCE, $\hat y=0.9$, $y=0$. $\partial\mathcal L/\partial z$? | 0.9 |
| 18 | $B$: 50 → 200. Gradient variance ×? | ¼ |
| 19 | Paths from $x_1$ in $5\to3\to3\to2$? | 18 |
| 20 | ReLU net, scale first layer by $\alpha=-1$, divide next by $-1$. Same output? | No |

> [!NOTE]
> Companion to the Solved Workbook (Book 1) and Guidebook 2. Worked numbers were re-computed in code; past-paper results match the official answer keys.
