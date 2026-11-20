---
title: Week 7 (Deep Learning Revival, Pre-training, Optimization vs Regularization, Activations, Maxout, GELU and SiLU)
summary: Week 7 from first principles in lesson order: why deep networks were hard to train and the 2006 revival, greedy layer-wise unsupervised pre-training, whether pre-training is optimisation or regularisation, better activation functions, maxout, and GELU to SiLU, with past-paper traces. Initialization and batch norm are in the Week 7 supplementary sheet.
tags: [deep-learning, quiz-2, week-7]
color: blue
order: 7
---

# Deep Learning : Illustrated Notes for Week 7


## Contents

- **Week 7 — Deep learning revival, unsupervised pre-training, optimization or regularization, better activation functions, maxout, GELU to SiLU** ✓
  - 7.0 Week-7 map
  - 7.1 Deep learning revival
  - 7.2 Unsupervised pre-training
  - 7.3 Optimization or regularization?
  - 7.4 Better activation functions
  - 7.5 MaxOut
  - 7.6 GELU to SiLU
  - 7.7 Week-7 exam toolkit & practice set

> [!NOTE]
> Sections now follow the lesson plan (L7.1–L7.6). Better weight initialization and batch normalization (previously §7.4–§7.5) are not in this week's lesson plan; they are kept unchanged in **Week 7 Supplementary: Initialization and Batch Norm**, listed between Week 7 and Week 8.

---

## 7.0 Week-7 map

**[Intuition]** Until about 2006, networks with more than two or three hidden layers simply did not train well. The gradient reaching the early layers was tiny (or huge), so those layers learned almost nothing. Week 7 is the toolkit that fixed this, in historical order:

1. **Pre-training** (2006): give every layer a good starting point, one layer at a time.
2. **Better activations** (ReLU and family): stop the gradient from shrinking at every layer.
3. **Better initialization** (Xavier, He): start with weights that keep signals at a sensible size. *(Week 7 supplementary sheet.)*
4. **Batch normalization** (2015): keep each layer's inputs at a sensible size *during* training. *(Week 7 supplementary sheet.)*
5. **Better activations, continued**: maxout (§7.5) and the smooth gates GELU and SiLU (§7.6).

<div class="fig" role="img" aria-label="Fixes for deep networks">
<svg viewBox="0 0 700 116" width="700" style="font-family:var(--font)" aria-hidden="true">
<rect x="0" y="30" width="150" height="56" rx="8" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.5"/>
<text x="75" y="47.5" text-anchor="middle" style="fill:var(--red-ink);font-size:11.5px;font-weight:700">Deep nets won't train</text>
<text x="75" y="62" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">vanishing / exploding</text>
<text x="75" y="76.5" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">gradients</text>
<line x1="150" y1="50" x2="184.3" y2="31" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="188,29 184.1,34.4 181.4,29.4" style="fill:var(--line-strong)"/>
<line x1="150" y1="66" x2="184.2" y2="83.1" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="188,85 181.3,84.9 183.9,79.7" style="fill:var(--line-strong)"/>
<rect x="190" y="6" width="245" height="46" rx="8" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="312.5" y="25.8" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">1 · Pre-training (2006)</text>
<text x="312.5" y="40.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">layer by layer, unsupervised</text>
<rect x="445" y="6" width="245" height="46" rx="8" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="567.5" y="25.8" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">2 · Better activations</text>
<text x="567.5" y="40.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">ReLU family, maxout</text>
<rect x="190" y="62" width="245" height="46" rx="8" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="312.5" y="81.8" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">3 · Better initialisation</text>
<text x="312.5" y="96.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">Xavier, He keep signal size</text>
<rect x="445" y="62" width="245" height="46" rx="8" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="567.5" y="81.8" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">4 · Batch norm (2015)</text>
<text x="567.5" y="96.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">re-standardise each layer</text>
</svg>
<p class="fig-cap">The Week 7 toolkit, in historical order: each tool attacks the same problem of signals and gradients that shrink or blow up with depth.</p>
</div>

> [!TIP]
> **Everyday pictures for the whole week.**
> - **Vanishing gradient** is a message whispered down a long line of people: each one passes on only a quarter of what they heard.
> - **Pre-training** is building a tower one floor at a time, letting each floor settle before adding the next, then levelling the whole thing at the end.
> - **Initialization** is tuning the volume of every speaker in a chain so the signal neither fades out nor blasts.
> - **Batch norm** is a sound engineer at every floor, re-centring and re-scaling the signal before it goes up.

---

## 7.1 Deep learning revival (why deep networks were hard to train, and what changed)

### 7.1.1 A short history: winter, revival, explosion

**[Intuition]** Neural networks are old. What changed around 2006–2012 was not the idea of a layered network but our ability to *train deep ones*. Read the timeline as three waves: optimism, winter, revival.

<div class="fig" role="img" aria-label="Timeline of neural networks from 1943 to 2015">
<svg viewBox="0 0 700 262" width="700" style="font-family:var(--font)" aria-hidden="true">
<line x1="56" y1="130" x2="108.5" y2="130" style="stroke:var(--green-ink);stroke-width:6;stroke-linecap:round"/>
<line x1="108.5" y1="130" x2="161" y2="130" style="stroke:var(--green-ink);stroke-width:6;stroke-linecap:round"/>
<line x1="161" y1="130" x2="213.5" y2="130" style="stroke:var(--red-ink);stroke-width:6;stroke-linecap:round"/>
<line x1="213.5" y1="130" x2="266" y2="130" style="stroke:var(--green-ink);stroke-width:6;stroke-linecap:round"/>
<line x1="266" y1="130" x2="318.5" y2="130" style="stroke:var(--red-ink);stroke-width:6;stroke-linecap:round"/>
<line x1="318.5" y1="130" x2="371" y2="130" style="stroke:var(--red-ink);stroke-width:6;stroke-linecap:round"/>
<line x1="371" y1="130" x2="423.5" y2="130" style="stroke:var(--blue-ink);stroke-width:6;stroke-linecap:round"/>
<line x1="423.5" y1="130" x2="476" y2="130" style="stroke:var(--blue-ink);stroke-width:6;stroke-linecap:round"/>
<line x1="476" y1="130" x2="528.5" y2="130" style="stroke:var(--blue-ink);stroke-width:6;stroke-linecap:round"/>
<line x1="528.5" y1="130" x2="581" y2="130" style="stroke:var(--blue-ink);stroke-width:6;stroke-linecap:round"/>
<line x1="581" y1="130" x2="633.5" y2="130" style="stroke:var(--blue-ink);stroke-width:6;stroke-linecap:round"/>
<line x1="56" y1="126" x2="56" y2="106" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<text x="56" y="66" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">1943</text>
<text x="56" y="80" text-anchor="middle" style="fill:var(--fg);font-size:10px;font-weight:600">McCulloch-Pitts</text>
<text x="56" y="93" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:400">neuron model</text>
<circle cx="56" cy="130" r="5" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<line x1="108.5" y1="134" x2="108.5" y2="154" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<text x="108.5" y="170" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">1958</text>
<text x="108.5" y="184" text-anchor="middle" style="fill:var(--fg);font-size:10px;font-weight:600">Perceptron</text>
<text x="108.5" y="197" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:400">(Rosenblatt)</text>
<circle cx="108.5" cy="130" r="5" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<line x1="161" y1="126" x2="161" y2="106" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<text x="161" y="66" text-anchor="middle" style="fill:var(--red-ink);font-size:11.5px;font-weight:700">1969</text>
<text x="161" y="80" text-anchor="middle" style="fill:var(--fg);font-size:10px;font-weight:600">Minsky-Papert</text>
<text x="161" y="93" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:400">limits of perceptron</text>
<circle cx="161" cy="130" r="5" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<line x1="213.5" y1="134" x2="213.5" y2="154" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<text x="213.5" y="170" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">1986</text>
<text x="213.5" y="184" text-anchor="middle" style="fill:var(--fg);font-size:10px;font-weight:600">Backprop</text>
<text x="213.5" y="197" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:400">popularised</text>
<circle cx="213.5" cy="130" r="5" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<line x1="266" y1="126" x2="266" y2="106" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<text x="266" y="66" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">1989</text>
<text x="266" y="80" text-anchor="middle" style="fill:var(--fg);font-size:10px;font-weight:600">Universal</text>
<text x="266" y="93" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:400">approximation</text>
<circle cx="266" cy="130" r="5" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<line x1="318.5" y1="134" x2="318.5" y2="154" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<text x="318.5" y="170" text-anchor="middle" style="fill:var(--red-ink);font-size:11.5px;font-weight:700">1990s</text>
<text x="318.5" y="184" text-anchor="middle" style="fill:var(--fg);font-size:10px;font-weight:600">SVMs win; deep</text>
<text x="318.5" y="197" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:400">nets will not train</text>
<circle cx="318.5" cy="130" r="5" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<line x1="371" y1="126" x2="371" y2="106" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<text x="371" y="66" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">2006</text>
<text x="371" y="80" text-anchor="middle" style="fill:var(--fg);font-size:10px;font-weight:600">Greedy layer-wise</text>
<text x="371" y="93" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:400">pre-training</text>
<circle cx="371" cy="130" r="5" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<line x1="423.5" y1="134" x2="423.5" y2="154" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<text x="423.5" y="170" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">2009</text>
<text x="423.5" y="184" text-anchor="middle" style="fill:var(--fg);font-size:10px;font-weight:600">ImageNet</text>
<text x="423.5" y="197" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:400">dataset</text>
<circle cx="423.5" cy="130" r="5" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<line x1="476" y1="126" x2="476" y2="106" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<text x="476" y="66" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">2010</text>
<text x="476" y="80" text-anchor="middle" style="fill:var(--fg);font-size:10px;font-weight:600">Glorot &amp; Bengio:</text>
<text x="476" y="93" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:400">init, why hard</text>
<circle cx="476" cy="130" r="5" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<line x1="528.5" y1="134" x2="528.5" y2="154" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<text x="528.5" y="170" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">2011</text>
<text x="528.5" y="184" text-anchor="middle" style="fill:var(--fg);font-size:10px;font-weight:600">ReLU</text>
<text x="528.5" y="197" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:400">(Glorot et al.)</text>
<circle cx="528.5" cy="130" r="5" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<line x1="581" y1="126" x2="581" y2="106" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<text x="581" y="66" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">2012</text>
<text x="581" y="80" text-anchor="middle" style="fill:var(--fg);font-size:10px;font-weight:600">AlexNet, GPUs,</text>
<text x="581" y="93" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:400">dropout</text>
<circle cx="581" cy="130" r="5" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<line x1="633.5" y1="134" x2="633.5" y2="154" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<text x="633.5" y="170" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">2014-15</text>
<text x="633.5" y="184" text-anchor="middle" style="fill:var(--fg);font-size:10px;font-weight:600">Adam, BatchNorm,</text>
<text x="633.5" y="197" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:400">ResNet</text>
<circle cx="633.5" cy="130" r="5" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<line x1="170" y1="248" x2="192" y2="248" style="stroke:var(--green-ink);stroke-width:6;stroke-linecap:round"/>
<text x="198" y="252" text-anchor="start" style="fill:var(--green-ink);font-size:11px;font-weight:600">optimism</text>
<line x1="300" y1="248" x2="322" y2="248" style="stroke:var(--red-ink);stroke-width:6;stroke-linecap:round"/>
<text x="328" y="252" text-anchor="start" style="fill:var(--red-ink);font-size:11px;font-weight:600">winter</text>
<line x1="430" y1="248" x2="452" y2="248" style="stroke:var(--blue-ink);stroke-width:6;stroke-linecap:round"/>
<text x="458" y="252" text-anchor="start" style="fill:var(--blue-ink);font-size:11px;font-weight:600">revival and explosion</text>
</svg>
<p class="fig-cap">Read left to right. Green stretches are waves of optimism, red stretches are winters (the perceptron's limits, then the 1990s when deep nets would not train and SVMs dominated) and the blue stretch is the revival that starts with greedy layer-wise pre-training in 2006. The events after 2006 are the tools of this week: better initialisation, ReLU, dropout, BatchNorm and residual connections, plus data (ImageNet) and GPUs.</p>
</div>

| Year | Event | Why it matters for this week |
|---|---|---|
| 1943 | McCulloch and Pitts: a threshold neuron | the first mathematical neuron |
| 1958 | Rosenblatt's perceptron | a learning rule for a single neuron |
| 1969 | Minsky and Papert, *Perceptrons* | a single layer cannot compute XOR. Funding and interest collapse: the first **winter** |
| 1986 | Rumelhart, Hinton and Williams popularise backpropagation | multi-layer nets become trainable in principle |
| 1989 | Universal approximation (Cybenko, also Hornik) | one hidden layer is enough to *represent* any continuous function, but says nothing about *finding* the weights |
| 1990s to 2005 | Deep nets are hard to train; SVMs and kernel methods dominate | the second **winter**: gradients vanish (§7.1.2), and deep nets do worse than shallow ones |
| 2006 | Hinton and Salakhutdinov; Hinton, Osindero and Teh; Bengio et al.: greedy layer-wise pre-training | the **revival**: deep nets can be trained if each layer starts well (§7.2) |
| 2009 | ImageNet dataset | millions of labelled images: data at last |
| 2010 | Glorot and Bengio: why deep nets are hard to train | studies saturation and initialisation |
| 2011 | ReLU for deep nets (Glorot, Bordes, Bengio) | no saturation for $x>0$ (§7.4) |
| 2012 | AlexNet on GPUs, with dropout | wins ImageNet by a wide margin: the **explosion** |
| 2014 to 2015 | Adam, batch normalisation, ResNet | optimiser, normalisation, architecture fixes |

**Three ingredients of the revival.**

1. **Better training tricks.** Pre-training first; later better activations (ReLU), better initialisation, dropout, batch norm, better optimisers. Each one attacks the same enemy: a gradient that is too small, too large or badly scaled in the early layers.
2. **Data.** A deep net has millions of parameters. With a few thousand examples it overfits; with ImageNet-sized data it does not.
3. **Compute.** GPUs made the matrix products behind a forward and backward pass about an order of magnitude or more faster, so experiments that took weeks took days.

> [!NOTE]
> Take away the order of events, not only the dates: the *tricks* came first (2006 to 2011), and the data and GPUs let them show their full effect (2012). Each lecture of this week is one tool from that toolbox: pre-training (L7.2, L7.3), activation functions (L7.4 to L7.6).

> [!TIP]
> **Exam angle.** A quiz will not ask for dates. It asks *why* deep nets failed before 2006 (vanishing gradients, bad starting point, too little data and compute) and *which tool fixes which symptom*.

### 7.1.2 [Derivation] The gradient is a long product

For a chain of sigmoid layers $h_{i}=\sigma(a_i)$, $a_i=w_ih_{i-1}$ (one unit per layer, to see the pattern), backprop (Week 3) gives
$$\frac{\partial\mathcal L}{\partial w_1}=\frac{\partial\mathcal L}{\partial h_L}\prod_{i=2}^{L}\Big(\sigma'(a_i)\,w_i\Big)\cdot\sigma'(a_1)\,h_0.$$
Every layer contributes a factor $\sigma'(a_i)w_i$. Since $\sigma'\le\frac14$:
- with $|w_i|\le1$, each factor is at most $\frac14$: the gradient **vanishes** exponentially with depth;
- with large $|w_i|$, factors can exceed 1: the gradient **explodes**.

**[Ex]** 10 sigmoid layers, weights 1, best case $\sigma'=0.25$ everywhere: $0.25^{10}\approx9.5\times10^{-7}$. The first layer learns a million times slower than the last.

**[Exam] End-term multi-select (sigmoid network, cross-entropy).**

| Statement | Verdict |
|---|---|
| The gradient at each layer depends on the gradient propagated from the layer above | ✓ (chain rule) |
| Since $\sigma'(z)\le0.25$, repeated multiplication can shrink gradients toward zero | ✓ |
| A very large gradient can cause huge weight updates and unstable training | ✓ (exploding) |
| Small gradients always make the loss decrease | ✗ (they make learning crawl; they guarantee nothing) |

<div class="fig" role="img" aria-label="Vanishing gradients">
<svg viewBox="0 0 700 200" width="700" style="font-family:var(--font)" aria-hidden="true">
<rect x="46" y="28" width="67.5" height="140" rx="0" style="fill:var(--red);stroke:none;stroke-width:1.2;opacity:0.3"/>
<rect x="248.5" y="28" width="67.5" height="140" rx="0" style="fill:var(--red);stroke:none;stroke-width:1.2;opacity:0.3"/>
<line x1="46" y1="168" x2="316" y2="168" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="134.7" x2="316" y2="134.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="101.3" x2="316" y2="101.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="34.7" x2="316" y2="34.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="28" x2="46" y2="168" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="113.5" y1="28" x2="113.5" y2="168" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="181" y1="28" x2="181" y2="168" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="248.5" y1="28" x2="248.5" y2="168" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="316" y1="28" x2="316" y2="168" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="28" x2="46" y2="168" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="46" y1="168" x2="316" y2="168" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="46" y="181" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">-8</text>
<text x="113.5" y="181" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">-4</text>
<text x="181" y="181" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="248.5" y="181" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">4</text>
<text x="316" y="181" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">8</text>
<text x="40" y="171.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="40" y="138.2" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0.25</text>
<text x="40" y="104.8" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0.5</text>
<text x="40" y="38.2" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">1</text>
<text x="181" y="194" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">pre-activation a</text>
<text x="181" y="14" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">sigmoid and its slope</text>
<polyline points="46,168 48.3,167.9 50.5,167.9 52.8,167.9 55,167.9 57.3,167.9 59.5,167.9 61.8,167.9 64,167.9 66.3,167.9 68.5,167.8 70.8,167.8 73,167.8 75.3,167.7 77.5,167.7 79.8,167.7 82,167.6 84.3,167.6 86.5,167.5 88.8,167.4 91,167.4 93.3,167.3 95.5,167.2 97.8,167 100,166.9 102.3,166.8 104.5,166.6 106.8,166.4 109,166.2 111.3,165.9 113.5,165.6 115.8,165.3 118,164.9 120.3,164.5 122.5,164 124.8,163.4 127,162.8 129.3,162.1 131.5,161.3 133.8,160.4 136,159.3 138.3,158.2 140.5,156.9 142.8,155.5 145,153.9 147.3,152.1 149.5,150.1 151.8,148 154,145.6 156.3,143 158.5,140.2 160.8,137.1 163,133.9 165.3,130.4 167.5,126.7 169.8,122.8 172,118.7 174.3,114.5 176.5,110.2 178.8,105.8 181,101.3 183.3,96.9 185.5,92.5 187.8,88.2 190,84 192.3,79.9 194.5,76 196.8,72.3 199,68.8 201.3,65.5 203.5,62.5 205.8,59.7 208,57.1 210.3,54.7 212.5,52.5 214.8,50.6 217,48.8 219.3,47.2 221.5,45.8 223.8,44.5 226,43.3 228.3,42.3 230.5,41.4 232.8,40.6 235,39.9 237.3,39.3 239.5,38.7 241.8,38.2 244,37.8 246.3,37.4 248.5,37.1 250.8,36.8 253,36.5 255.3,36.3 257.5,36.1 259.8,35.9 262,35.8 264.3,35.6 266.5,35.5 268.8,35.4 271,35.3 273.3,35.2 275.5,35.2 277.8,35.1 280,35 282.3,35 284.5,35 286.8,34.9 289,34.9 291.3,34.9 293.5,34.8 295.8,34.8 298,34.8 300.3,34.8 302.5,34.8 304.8,34.8 307,34.7 309.3,34.7 311.5,34.7 313.8,34.7 316,34.7" fill="none" style="stroke:var(--blue-ink);stroke-width:2.4;stroke-linejoin:round;stroke-linecap:round"/>
<polyline points="46,168 48.3,167.9 50.5,167.9 52.8,167.9 55,167.9 57.3,167.9 59.5,167.9 61.8,167.9 64,167.9 66.3,167.9 68.5,167.8 70.8,167.8 73,167.8 75.3,167.7 77.5,167.7 79.8,167.7 82,167.6 84.3,167.6 86.5,167.5 88.8,167.4 91,167.4 93.3,167.3 95.5,167.2 97.8,167.1 100,166.9 102.3,166.8 104.5,166.6 106.8,166.4 109,166.2 111.3,165.9 113.5,165.6 115.8,165.3 118,165 120.3,164.5 122.5,164.1 124.8,163.6 127,163 129.3,162.3 131.5,161.6 133.8,160.8 136,159.9 138.3,158.9 140.5,157.8 142.8,156.7 145,155.4 147.3,154 149.5,152.5 151.8,151 154,149.4 156.3,147.7 158.5,146 160.8,144.3 163,142.6 165.3,141 167.5,139.5 169.8,138.1 172,136.9 174.3,136 176.5,135.3 178.8,134.8 181,134.7 183.3,134.8 185.5,135.3 187.8,136 190,136.9 192.3,138.1 194.5,139.5 196.8,141 199,142.6 201.3,144.3 203.5,146 205.8,147.7 208,149.4 210.3,151 212.5,152.5 214.8,154 217,155.4 219.3,156.7 221.5,157.8 223.8,158.9 226,159.9 228.3,160.8 230.5,161.6 232.8,162.3 235,163 237.3,163.6 239.5,164.1 241.8,164.5 244,165 246.3,165.3 248.5,165.6 250.8,165.9 253,166.2 255.3,166.4 257.5,166.6 259.8,166.8 262,166.9 264.3,167.1 266.5,167.2 268.8,167.3 271,167.4 273.3,167.4 275.5,167.5 277.8,167.6 280,167.6 282.3,167.7 284.5,167.7 286.8,167.7 289,167.8 291.3,167.8 293.5,167.8 295.8,167.9 298,167.9 300.3,167.9 302.5,167.9 304.8,167.9 307,167.9 309.3,167.9 311.5,167.9 313.8,167.9 316,168" fill="none" style="stroke:var(--red-ink);stroke-width:2.4;stroke-linejoin:round;stroke-linecap:round"/>
<line x1="46" y1="134.7" x2="316" y2="134.7" style="stroke:var(--red-ink);stroke-width:1;stroke-linecap:round;stroke-dasharray:4 3"/>
<text x="52.8" y="48" text-anchor="start" style="fill:var(--blue-ink);font-size:10.5px;font-weight:700">σ(a)</text>
<text x="191.1" y="128.7" text-anchor="start" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">σ′ ≤ 0.25</text>
<text x="79.8" y="85.3" text-anchor="middle" style="fill:var(--red-ink);font-size:10px;font-weight:700">saturated</text>
<text x="282.3" y="128" text-anchor="middle" style="fill:var(--red-ink);font-size:10px;font-weight:700">saturated</text>
<line x1="430" y1="168" x2="670" y2="168" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="430" y1="123.6" x2="670" y2="123.6" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="430" y1="79.1" x2="670" y2="79.1" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="430" y1="34.7" x2="670" y2="34.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="430" y1="28" x2="430" y2="168" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="478" y1="28" x2="478" y2="168" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="526" y1="28" x2="526" y2="168" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="574" y1="28" x2="574" y2="168" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="622" y1="28" x2="622" y2="168" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="670" y1="28" x2="670" y2="168" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="430" y1="28" x2="430" y2="168" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="430" y1="168" x2="670" y2="168" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="430" y="181" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="478" y="181" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">2</text>
<text x="526" y="181" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">4</text>
<text x="574" y="181" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">6</text>
<text x="622" y="181" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">8</text>
<text x="670" y="181" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">10</text>
<text x="424" y="171.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">1e-6</text>
<text x="424" y="127.1" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">1e-4</text>
<text x="424" y="82.6" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">1e-2</text>
<text x="424" y="38.2" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">1</text>
<text x="550" y="194" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">layers L</text>
<text x="392" y="98" text-anchor="middle" transform="rotate(-90 392 98)" style="fill:var(--muted);font-size:10.5px;font-weight:400">gradient factor</text>
<text x="550" y="14" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">gradient reaching layer 1</text>
<polyline points="430,34.7 670,34.7" fill="none" style="stroke:var(--green-ink);stroke-width:2.4;stroke-linejoin:round;stroke-linecap:round"/>
<polyline points="430,34.7 454,48.1 478,61.4 502,74.8 526,88.2 550,101.6 574,115 598,128.3 622,141.7 646,155.1 670,168.5" fill="none" style="stroke:var(--red-ink);stroke-width:2.6;stroke-linejoin:round;stroke-linecap:round"/>
<circle cx="430" cy="34.7" r="3" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.4"/>
<circle cx="454" cy="48.1" r="3" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.4"/>
<circle cx="478" cy="61.4" r="3" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.4"/>
<circle cx="502" cy="74.8" r="3" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.4"/>
<circle cx="526" cy="88.2" r="3" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.4"/>
<circle cx="550" cy="101.6" r="3" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.4"/>
<circle cx="574" cy="115" r="3" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.4"/>
<circle cx="598" cy="128.3" r="3" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.4"/>
<circle cx="622" cy="141.7" r="3" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.4"/>
<circle cx="646" cy="155.1" r="3" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.4"/>
<circle cx="670" cy="168.5" r="3" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.4"/>
<text x="670" y="28.7" text-anchor="end" style="fill:var(--green-ink);font-size:10.5px;font-weight:700">ReLU on: factor 1</text>
<text x="670" y="114.7" text-anchor="end" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">0.25¹⁰ ≈ 9.5e-7</text>
<text x="545.2" y="72.4" text-anchor="start" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">sigmoid, best case</text>
<circle r="4.5" style="fill:var(--fg)"><animateMotion dur="6s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.8;1" path="M430,34.7 L454,48.1 L478,61.4 L502,74.8 L526,88.2 L550,101.6 L574,115 L598,128.3 L622,141.7 L646,155.1 L670,168.5"/></circle>
</svg>
<p class="fig-cap">Left: the sigmoid slope never exceeds 0.25 and is almost 0 in the saturated tails. Right: every sigmoid layer multiplies the gradient by at most 0.25, so after 10 layers the first one learns a million times slower.</p>
</div>

---

## 7.2 Unsupervised pre-training (greedy layer-wise)

### 7.2.1 The procedure (Hinton et al. 2006; Bengio et al. 2007)

Train the network **one layer at a time, unsupervised**, then fine-tune everything with labels.

1. Train an autoencoder (Week 9) on the inputs $\mathbf x$: $\mathbf x\to\mathbf h_1\to\hat{\mathbf x}$. Keep the encoder.
2. Compute $\mathbf h_1$ for every training example. Train a second autoencoder on these codes: $\mathbf h_1\to\mathbf h_2\to\hat{\mathbf h}_1$. Keep its encoder.
3. Repeat for as many layers as wanted ("greedy": each layer is optimised on its own, never revisited during this phase).
4. Stack the encoders, add an output layer, and **fine-tune the whole network** with backprop on the labelled task.

<div class="fig" role="img" aria-label="Greedy layer-wise pre-training">
<svg viewBox="0 0 700 94" width="700" style="font-family:var(--font)" aria-hidden="true">
<rect x="0" y="6" width="118" height="48" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="59" y="26.8" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">AE 1</text>
<text x="59" y="41.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">x → h₁ → x̂</text>
<rect x="145.5" y="6" width="118" height="48" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="204.5" y="26.8" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">AE 2</text>
<text x="204.5" y="41.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">h₁ → h₂ → ĥ₁</text>
<rect x="291" y="6" width="118" height="48" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="350" y="26.8" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">AE 3</text>
<text x="350" y="41.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">h₂ → h₃ → ĥ₂</text>
<rect x="436.5" y="6" width="118" height="48" rx="8" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.5"/>
<text x="495.5" y="26.8" text-anchor="middle" style="fill:var(--yellow-ink);font-size:11.5px;font-weight:700">Stack encoders</text>
<text x="495.5" y="41.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">+ output layer</text>
<rect x="582" y="6" width="118" height="48" rx="8" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="641" y="26.8" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">Fine-tune all</text>
<text x="641" y="41.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">backprop with labels</text>
<line x1="118" y1="30" x2="141.3" y2="30" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="145.5,30 139.5,32.9 139.5,27.1" style="fill:var(--line-strong)"/>
<line x1="263.5" y1="30" x2="286.8" y2="30" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="291,30 285,32.9 285,27.1" style="fill:var(--line-strong)"/>
<line x1="409" y1="30" x2="432.3" y2="30" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="436.5,30 430.5,32.9 430.5,27.1" style="fill:var(--line-strong)"/>
<line x1="554.5" y1="30" x2="577.8" y2="30" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="582,30 576,32.9 576,27.1" style="fill:var(--line-strong)"/>
<line x1="0" y1="68" x2="409" y2="68" style="stroke:var(--blue-ink);stroke-width:2;stroke-linecap:round"/>
<text x="204.5" y="84" text-anchor="middle" style="fill:var(--blue-ink);font-size:10.5px;font-weight:700">unsupervised, greedy: each layer is trained on its own</text>
<line x1="436.5" y1="68" x2="700" y2="68" style="stroke:var(--green-ink);stroke-width:2;stroke-linecap:round"/>
<text x="568.3" y="84" text-anchor="middle" style="fill:var(--green-ink);font-size:10.5px;font-weight:700">supervised</text>
<circle r="4" style="fill:var(--fg)"><animateMotion dur="6s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.8;1" path="M118,30 L582,30"/></circle>
</svg>
<p class="fig-cap">Each autoencoder trains on the codes of the one before it; then the encoders are stacked, an output layer is added, and everything is fine-tuned with labels.</p>
</div>

**[Ex] Counting.** A 784 → 500 → 250 → 10 classifier, untied autoencoders:

| Stage | Network | Parameters |
|---|---|---|
| AE 1 | 784 → 500 → 784 | $784\cdot500+500+500\cdot784+784=785{,}284$ |
| AE 2 | 500 → 250 → 500 | $500\cdot250+250+250\cdot500+500=250{,}750$ |
| Fine-tune | 784 → 500 → 250 → 10 | encoders kept, decoders thrown away, new 250 → 10 layer added |

---

## 7.3 Optimization or regularization?

### 7.3.1 Two explanations

| View | Claim | Supporting observation |
|---|---|---|
| **Better optimization** | pre-training starts the weights in a region where the loss is easier to descend | pre-trained deep nets reach lower **training** error |
| **Better regularization** | pre-training restricts weights to a region tied to the input distribution, like a prior | pre-trained nets generalise better for the same training error |

Studies (Erhan et al. 2010) found evidence for both. The lasting lesson: **where you start matters** and the problem is mostly optimization (§7.3.2–§7.3.4 weigh the two explanations in detail; the balance depends on width and depth). Better activations, initializations, normalization and optimizers (Weeks 4–5) now make pre-training unnecessary for most supervised nets, but the idea lives on in modern pre-trained models.

### 7.3.2 Hypothesis A: pre-training is better optimisation

**[Intuition]** The loss surface of a deep net is full of poor regions. Start at a random point and gradient descent either crawls (vanishing gradient) or settles in a poor valley. Pre-training is a clever *starting point*: each layer has already learned to reconstruct its input, so the weights begin in a region from which the supervised loss is easy to descend.

**What the hypothesis predicts.**

- Compare the same deep network with and without pre-training, after training to convergence.
- Optimisation view: the pre-trained network reaches a **lower training error**. The un-pre-trained one is simply stuck higher up.
- The effect should be strongest when the optimisation problem is hardest: many layers, limited width per layer (little room to compensate for a bad start).

**Evidence reported** (Erhan et al., 2010, and the course lecture): for deep nets with a limited number of units per layer, pre-trained nets reach lower training error than randomly initialised ones. Visualising the learning trajectories also shows that the two kinds of starts end up in different regions of weight space.

> [!NOTE]
> Optimisation here means *finding a better minimum of the training loss*, not merely faster convergence.

### 7.3.3 Hypothesis B: pre-training is a regulariser

**[Intuition]** Unsupervised pre-training on $\mathbf x$ alone teaches the layers *what typical inputs look like*, which is information about $p(\mathbf x)$. The supervised phase then only moves the weights within the region that pre-training chose. That region encodes a **prior**: "useful features of the input are also useful for the label". A prior restricts the hypothesis set, which is exactly what a regulariser does, so the effect shows up in the **gap** between training and test error rather than in the training error itself.

**What the hypothesis predicts.**

- Training error similar with and without pre-training, but **lower test error** with pre-training.
- Benefit larger for networks with *more* layers and units (more capacity to restrain).
- Benefit **smaller or negative for small networks**: a regulariser reduces effective capacity, and a network that already underfits does not need that.
- Benefit grows when there is a lot of *unlabelled* data compared with labelled data, because the prior is learnt from it.

<div class="fig" role="img" aria-label="Schematic: training and test error with and without pre-training, small and large networks">
<svg viewBox="0 0 700 290" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="200" y="34" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">small net</text>
<line x1="70" y1="216" x2="330" y2="216" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="182" x2="330" y2="182" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="148" x2="330" y2="148" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="114" x2="330" y2="114" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="80" x2="330" y2="80" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="46" x2="330" y2="46" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="216" x2="330" y2="216" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="70" y1="46" x2="70" y2="216" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="63" y="220" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.00</text>
<text x="63" y="186" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.05</text>
<text x="63" y="152" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.10</text>
<text x="63" y="118" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.15</text>
<text x="63" y="84" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.20</text>
<text x="63" y="50" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.25</text>
<text x="34" y="131" text-anchor="middle" transform="rotate(-90 34 131)" style="fill:var(--fg-2);font-size:11px;font-weight:400">error</text>
<rect x="102.5" y="148" width="38" height="68" rx="2" opacity="0.85" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.2"/>
<text x="121.5" y="143" text-anchor="middle" style="fill:var(--fg);font-size:10.5px;font-weight:600">0.10</text>
<rect x="161" y="120.8" width="38" height="95.2" rx="2" opacity="0.85" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.2"/>
<text x="180" y="115.8" text-anchor="middle" style="fill:var(--fg);font-size:10.5px;font-weight:600">0.14</text>
<text x="148.8" y="232" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:600">training</text>
<rect x="232.5" y="107.2" width="38" height="108.8" rx="2" opacity="0.85" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.2"/>
<text x="251.5" y="102.2" text-anchor="middle" style="fill:var(--fg);font-size:10.5px;font-weight:600">0.16</text>
<rect x="291" y="86.8" width="38" height="129.2" rx="2" opacity="0.85" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.2"/>
<text x="310" y="81.8" text-anchor="middle" style="fill:var(--fg);font-size:10.5px;font-weight:600">0.19</text>
<text x="278.8" y="232" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:600">test</text>
<text x="530" y="34" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">large net</text>
<line x1="400" y1="216" x2="660" y2="216" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="400" y1="182" x2="660" y2="182" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="400" y1="148" x2="660" y2="148" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="400" y1="114" x2="660" y2="114" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="400" y1="80" x2="660" y2="80" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="400" y1="46" x2="660" y2="46" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="400" y1="216" x2="660" y2="216" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="400" y1="46" x2="400" y2="216" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="393" y="220" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.00</text>
<text x="393" y="186" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.05</text>
<text x="393" y="152" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.10</text>
<text x="393" y="118" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.15</text>
<text x="393" y="84" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.20</text>
<text x="393" y="50" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.25</text>
<rect x="432.5" y="202.4" width="38" height="13.6" rx="2" opacity="0.85" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.2"/>
<text x="451.5" y="197.4" text-anchor="middle" style="fill:var(--fg);font-size:10.5px;font-weight:600">0.02</text>
<rect x="491" y="202.4" width="38" height="13.6" rx="2" opacity="0.85" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.2"/>
<text x="510" y="197.4" text-anchor="middle" style="fill:var(--fg);font-size:10.5px;font-weight:600">0.02</text>
<text x="478.8" y="232" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:600">training</text>
<rect x="562.5" y="120.8" width="38" height="95.2" rx="2" opacity="0.85" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.2"/>
<text x="581.5" y="115.8" text-anchor="middle" style="fill:var(--fg);font-size:10.5px;font-weight:600">0.14</text>
<rect x="621" y="148" width="38" height="68" rx="2" opacity="0.85" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.2"/>
<text x="640" y="143" text-anchor="middle" style="fill:var(--fg);font-size:10.5px;font-weight:600">0.10</text>
<text x="608.8" y="232" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:600">test</text>
<rect x="190" y="262" width="14" height="10" rx="2" opacity="0.85" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1"/>
<text x="210" y="271" text-anchor="start" style="fill:var(--fg-2);font-size:11px;font-weight:400">without pre-training</text>
<rect x="360" y="262" width="14" height="10" rx="2" opacity="0.85" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1"/>
<text x="380" y="271" text-anchor="start" style="fill:var(--fg-2);font-size:11px;font-weight:400">with pre-training</text>
<text x="560" y="271" text-anchor="start" style="fill:var(--muted);font-size:11px;font-weight:400;font-style:italic">(illustrative values)</text>
</svg>
<p class="fig-cap">Schematic only: the numbers are invented to show the pattern the studies reported, not measurements. Left, a small network: pre-training restricts it (like any regulariser), so both errors are slightly worse. Right, a large network: both versions reach the same low training error, but the pre-trained one has the lower test error. That gap at equal training error is the regularisation evidence. For deep narrow networks the optimisation evidence is lower training error with pre-training.</p>
</div>

### 7.3.4 Putting the observations together

Neither story alone explains everything.

| Observation | Fits | Reasoning |
|---|---|---|
| deep, narrow net: pre-trained reaches lower **training** error | optimisation | a better start finds a lower minimum |
| same training error, lower **test** error with pre-training | regularisation | the prior removes poor solutions that fit the training set equally well |
| a large (wide) net trained **without** pre-training reaches low training error too, so the benefit then shows only on test error | regularisation | with enough capacity, optimisation is easy; what remains is generalisation |
| pre-training hurts a small net, on both train and test error | regularisation | restricts an already limited model (higher bias) |
| pre-training helps more as depth grows | both | deeper nets are harder to optimise **and** have more capacity to overfit |
| pre-training and L1/L2 do **not** give the same improvement | regularisation (data-dependent) | pre-training is a *specific* prior, built from $p(\mathbf x)$, not a generic penalty |

**[!] Traps.**

- "Lower training error with pre-training" is evidence for **optimisation**, not regularisation.
- "Same training error, better test error" is evidence for **regularisation**, not optimisation.
- Both can hold at once, and the course answer to "is it optimisation or regularisation?" is: **both, and it depends on width and depth.**

### 7.3.5 Decision table

| If the experiment says | The explanation is | Why |
|---|---|---|
| lower training error with pre-training | optimisation | better starting basin |
| equal training error, lower test error | regularisation | prior over weights |
| pre-training helps more for deeper nets | both (stronger for optimisation) | harder landscape and larger capacity |
| pre-training hurts narrow nets | regularisation | capacity is reduced |
| wide net reaches low training error without pre-training | optimisation is not the bottleneck | any gain left is on test error |
| unlabelled data improves results | regularisation (a prior from $p(\mathbf x)$) | extra information, not extra fitting power |

```mermaid
flowchart TD
  Q(("Pre-trained vs random init:<br/>what changed?")):::q --> TR(("training error<br/>lower")):::core
  Q --> TE(("training error equal,<br/>test error lower")):::core
  TR --> OP(("Optimisation:<br/>better basin")):::good
  TE --> RG(("Regularisation:<br/>prior from p(x)")):::good
  OP --> W(("deep narrow nets")):::warn
  RG --> L(("large nets, much<br/>unlabelled data")):::warn
  classDef core fill:#E6ECF5,stroke:#1F3A60,stroke-width:3px,color:#1F3A60,font-weight:bold
  classDef good fill:#E3F1EE,stroke:#14645A,stroke-width:3px,color:#14645A,font-weight:bold
  classDef q fill:#EEE8F5,stroke:#5A3C82,stroke-width:3px,color:#5A3C82,font-weight:bold
  classDef warn fill:#F6E6E6,stroke:#962828,stroke-width:3px,color:#962828,font-weight:bold
```

### 7.3.6 What we learned, and what became of it

1. **Where you start matters.** The same architecture can fail or succeed depending on the initial weights. This is the real lesson of 2006.
2. **Make optimisation easy directly.** Better activations (ReLU family, §7.4 to §7.6), better initialisation and normalisation (see the Week-7 supplementary note, §S7.1 initialisation / §S7.2 batch norm) and better optimisers (Weeks 4 and 5) fix the optimisation problem at its root. With them, most supervised networks train well from random initialisation, so *greedy layer-wise* pre-training is rarely used today.
3. **The regularisation idea survived.** Pre-training on lots of unlabelled (or generic) data and then fine-tuning on a small labelled set is the standard recipe of modern **self-supervised** models (language models, vision models). The objective changed (predict masked or next tokens rather than reconstruct a layer's input), the logic did not: learn a good representation of the inputs first, specialise afterwards.

### 7.3.7 [Exam] Quiz-style multi-select

*A deep network is trained with and without unsupervised pre-training. Which observations support the **regularisation** explanation?*

(a) The pre-trained network reaches a lower training error.
(b) Both networks reach the same training error, the pre-trained one has lower test error.
(c) Pre-training helps less (or hurts) when the network is small.
(d) The un-pre-trained network is stuck in a plateau of the training loss.
(e) Replacing pre-training by an L2 penalty gives the same gain.

| Option | Verdict | Reason |
|---|---|---|
| (a) | ✗ | lower training error is the optimisation signature |
| (b) | ✓ | same fit, better generalisation: a prior |
| (c) | ✓ | a regulariser lowers capacity, which hurts a small model |
| (d) | ✗ | failure to descend the training loss is optimisation |
| (e) | ✗ | if a generic penalty did the same, the data-dependent prior $p(\mathbf x)$ would not be needed; the reported finding is that it does not |

<details><summary><b>Try it yourself</b>: a paper reports that adding more hidden units to the un-pre-trained network removes most of the pre-training gain on the training error but leaves a gap on the test error. Which explanation does each half support?</summary>

The training-error half supports **optimisation**: the gain disappears when the network is wide enough that a bad start no longer traps it. The remaining test-error gap supports **regularisation**: the prior from $p(\mathbf x)$ still restricts the weights to better solutions. The honest conclusion is that both effects exist and their balance depends on width and depth.

</details>

---

## 7.4 Better activation functions

### 7.4.1 Why non-linear at all

Without non-linear activations, $W_L\cdots W_2W_1\mathbf x$ is one matrix times $\mathbf x$: any depth collapses into a **linear** model (Week 2). The question is *which* non-linearity trains best.

### 7.4.2 Sigmoid: three problems

1. **Saturation.** At large $|a|$, $\sigma'(a)\approx0$: the neuron's weights stop updating.
2. **Not zero-centred.** Outputs are always positive. For a neuron fed by sigmoid outputs $h_j>0$, $\partial\mathcal L/\partial w_j=\delta\cdot h_j$: **every** weight gradient has the **same sign** as $\delta$. In 2-D the update can only point into the first or third quadrant, so reaching a target that needs one weight up and the other down takes a zig-zag.
3. **Costly:** $e^{-a}$ per neuron.

**[Ex] Same-sign gradients.** $\mathbf h=(0.6,0.9)$, $\delta=-0.5$: gradients $(-0.3,-0.45)$, both negative, so both weights increase together, even if the optimum wants one up and one down.

<div class="fig" role="img" aria-label="Why zero-centred outputs matter">
<svg viewBox="0 0 700 190" width="700" style="font-family:var(--font)" aria-hidden="true">
<rect x="87.5" y="24" width="112.5" height="65" rx="0" style="fill:var(--green);stroke:none;stroke-width:1.2;opacity:0.55"/>
<rect x="50" y="89" width="37.5" height="65" rx="0" style="fill:var(--green);stroke:none;stroke-width:1.2;opacity:0.55"/>
<rect x="50" y="24" width="37.5" height="65" rx="0" style="fill:var(--red);stroke:none;stroke-width:1.2;opacity:0.4"/>
<rect x="87.5" y="89" width="112.5" height="65" rx="0" style="fill:var(--red);stroke:none;stroke-width:1.2;opacity:0.4"/>
<line x1="50" y1="154" x2="200" y2="154" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="89" x2="200" y2="89" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="24" x2="200" y2="24" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="24" x2="50" y2="154" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="87.5" y1="24" x2="87.5" y2="154" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="125" y1="24" x2="125" y2="154" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="162.5" y1="24" x2="162.5" y2="154" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="200" y1="24" x2="200" y2="154" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="24" x2="50" y2="154" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="50" y1="154" x2="200" y2="154" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="50" y="167" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">-1</text>
<text x="87.5" y="167" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="125" y="167" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">1</text>
<text x="162.5" y="167" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">2</text>
<text x="200" y="167" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">3</text>
<text x="44" y="157.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">-2</text>
<text x="44" y="92.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="44" y="27.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">2</text>
<text x="125" y="180" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">w₁</text>
<text x="18" y="89" text-anchor="middle" transform="rotate(-90 18 89)" style="fill:var(--muted);font-size:10.5px;font-weight:400">w₂</text>
<text x="125" y="14" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">update direction when all h &gt; 0</text>
<text x="143.8" y="43.5" text-anchor="middle" style="fill:var(--green-ink);font-size:10.5px;font-weight:700">allowed</text>
<text x="143.8" y="144.3" text-anchor="middle" style="fill:var(--red-ink);font-size:10px;font-weight:700">target is here</text>
<polyline points="87.5,89 125,82.5 121.3,108.5 151.3,105.3 147.5,124.8 162.5,121.5" fill="none" style="stroke:var(--fg);stroke-width:2.2;stroke-linejoin:round;stroke-linecap:round"/>
<circle cx="87.5" cy="89" r="4" style="fill:var(--surface);stroke:var(--fg);stroke-width:1.8"/>
<polygon points="162.5,114.5 168.5,121.5 162.5,128.5 156.5,121.5" style="fill:var(--red-ink)"/>
<circle r="3.8" style="fill:var(--fg)"><animateMotion dur="6s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.8;1" path="M87.5,89 L125,82.5 L121.3,108.5 L151.3,105.3 L147.5,124.8 L162.5,121.5"/></circle>
<line x1="330" y1="140" x2="460" y2="140" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="330" y1="97.1" x2="460" y2="97.1" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="330" y1="54.3" x2="460" y2="54.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="330" y1="40" x2="330" y2="140" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="330" y1="140" x2="460" y2="140" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="324" y="143.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">-0.6</text>
<text x="324" y="100.6" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">-0.3</text>
<text x="324" y="57.8" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0.0</text>
<text x="296" y="90" text-anchor="middle" transform="rotate(-90 296 90)" style="fill:var(--muted);font-size:10.5px;font-weight:400">∂L/∂wⱼ</text>
<text x="395" y="14" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">same δ, same sign</text>
<rect x="343" y="54.3" width="39" height="42.9" rx="3" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.5"/>
<text x="362.5" y="153" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">h₁ = 0.6</text>
<text x="362.5" y="109.1" text-anchor="middle" style="fill:var(--red-ink);font-size:10px;font-weight:700">-0.3</text>
<rect x="408" y="54.3" width="39" height="64.3" rx="3" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.5"/>
<text x="427.5" y="153" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">h₂ = 0.9</text>
<text x="427.5" y="130.6" text-anchor="middle" style="fill:var(--red-ink);font-size:10px;font-weight:700">-0.45</text>
<text x="490" y="70" text-anchor="start" style="fill:var(--fg);font-size:11px;font-weight:700">∂L/∂wⱼ = δ · hⱼ</text>
<text x="490" y="88" text-anchor="start" style="fill:var(--muted);font-size:10.5px;font-weight:400">hⱼ &gt; 0 for every j, so</text>
<text x="490" y="101" text-anchor="start" style="fill:var(--muted);font-size:10.5px;font-weight:400">all weights go up together</text>
<text x="490" y="114" text-anchor="start" style="fill:var(--muted);font-size:10.5px;font-weight:400">or down together (δ = −0.5 here).</text>
</svg>
<p class="fig-cap">Because sigmoid outputs are positive, a neuron's weight gradients all share the sign of δ. To reach a target that needs one weight up and one down, the path must zig-zag through the two allowed quadrants.</p>
</div>

**[Exam] Quiz 2.** A sigmoid layer whose weights grow so that $a=15$: $\sigma'(15)=\sigma(15)(1-\sigma(15))\approx3.1\times10^{-7}\approx0$. **The neuron has saturated** (not 0.25, which is the maximum, at $a=0$).

### 7.4.3 tanh

$\tanh(a)=2\sigma(2a)-1\in(-1,1)$, $\tanh'(a)=1-\tanh^2(a)$, maximum 1 at $a=0$.
- ✓ **zero-centred** (fixes problem 2), larger maximum gradient than sigmoid.
- ✗ still **saturates** for large $|a|$.

### 7.4.4 ReLU

$$f(a)=\max(0,a),\qquad f'(a)=\begin{cases}1&a>0\\0&a<0\end{cases}$$
- ✓ **no saturation** for $a>0$; gradient passes through unchanged.
- ✓ **cheap** (a comparison), and converges much faster in practice (about 6× in AlexNet's experiments).
- ✗ not zero-centred.
- ✗ **dead neurons:** if a unit's pre-activation is negative for **every** input, its gradient is always 0 and it never recovers.

**[Ex] How a neuron dies.** Inputs in $[0,1]^2$, $\mathbf w=(0.5,0.3)$. After a large update the bias becomes $b=-10$. The largest possible pre-activation is $0.5+0.3-10=-9.2<0$, so the unit outputs 0 and has gradient 0 for every input, forever. Remedies: initialise $b$ to a small positive value (e.g. 0.01), use a smaller learning rate, or use a leaky variant.

**[Exam] Quiz 2.** ReLU unit with $a=15$ for most examples, then a large negative bias update drives $a<0$ for all future inputs: **$f'(a)=0$; the neuron stops updating and may stay "dead" permanently.**

### 7.4.5 Leaky ReLU, Parametric ReLU, ELU

| Name | $f(a)$ | $f'(a)$ for $a<0$ | Note |
|---|---|---|---|
| Leaky ReLU | $\max(0.01a,\,a)$ | 0.01 | never fully dead |
| Parametric ReLU | $\max(\alpha a,\,a)$, $\alpha$ **learned** | $\alpha$ | the slope is a parameter |
| ELU | $a$ if $a>0$, else $\alpha(e^{a}-1)$ | $\alpha e^{a}$ | smooth; outputs mean closer to 0; needs $e^a$ |

**[Exam] Quiz 2 (Leaky ReLU, $\alpha=0.1$).** $w_1=2$, $w_2=-3$, $x_1=4$, $x_2=3$, no bias.

| Line | Calculation | Result |
|---|---|---|
| 1 | $a=2(4)+(-3)(3)$ | **−1** |
| 2 | $f(a)=\max(0.1\times(-1),\,-1)$ | **−0.1** |
| 3 | why Leaky ReLU here | a small non-zero gradient (0.1) flows when $a<0$, avoiding permanently dead neurons |

**[Exam] End-term (PReLU, $\alpha=0.1$).** $\mathbf x=(3,-2)$, $\mathbf w=(0.5,1.5)$, $b=0.5$: $z=1.5-3+0.5=-1$, so $f(z)=0.1\times(-1)=$ **−0.1**.

### 7.4.6 All activations at a glance

| $a$ | −2 | 0 | 2 |
|---|---|---|---|
| sigmoid $\sigma(a)$ | 0.119 | 0.5 | 0.881 |
| $\sigma'(a)$ | 0.105 | **0.25** | 0.105 |
| tanh | −0.964 | 0 | 0.964 |
| $\tanh'$ | 0.071 | **1** | 0.071 |
| ReLU | 0 | 0 | 2 |
| Leaky ReLU (0.01) | −0.02 | 0 | 2 |
| ELU ($\alpha=1$) | −0.865 | 0 | 2 |

| Activation | Zero-centred | Saturates | Dead units | Cost |
|---|---|---|---|---|
| sigmoid | ✗ | ✓ (both sides) | ✗ | exp |
| tanh | ✓ | ✓ (both sides) | ✗ | exp |
| ReLU | ✗ | ✗ (for $a>0$) | ✓ | cheapest |
| Leaky / PReLU | ≈ | ✗ | ✗ | cheap |
| ELU | ≈ (mean near 0) | only toward $-\alpha$ | ✗ | exp |
| maxout | depends | ✗ | ✗ | $k\times$ params |

(Good to know beyond the course list: modern transformers often use **GELU** $a\,\Phi(a)$ and **SiLU/Swish** $a\,\sigma(a)$, smooth ReLU-like curves.)

<div class="fig" role="img" aria-label="Activation functions and their derivatives">
<svg viewBox="0 0 700 182" width="700" style="font-family:var(--font)" aria-hidden="true">
<line x1="34" y1="30" x2="34" y2="122" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="34" y1="122" x2="138" y2="122" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="34" y="135" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">-4</text>
<text x="86" y="135" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="138" y="135" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">4</text>
<text x="28" y="117.8" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="28" y="41.2" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">1</text>
<text x="86" y="18" text-anchor="middle" style="fill:var(--fg);font-size:11.5px;font-weight:700">sigmoid</text>
<line x1="34" y1="114.3" x2="138" y2="114.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="86" y1="30" x2="86" y2="122" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<polyline points="34,113 34.7,112.9 35.3,112.8 35.9,112.8 36.6,112.7 37.3,112.6 37.9,112.5 38.6,112.4 39.2,112.3 39.9,112.3 40.5,112.2 41.2,112 41.8,111.9 42.5,111.8 43.1,111.7 43.8,111.6 44.4,111.4 45.1,111.3 45.7,111.2 46.4,111 47,110.9 47.7,110.7 48.3,110.5 49,110.4 49.6,110.2 50.3,110 50.9,109.8 51.6,109.6 52.2,109.4 52.9,109.2 53.5,109 54.2,108.7 54.8,108.5 55.5,108.2 56.1,108 56.8,107.7 57.4,107.4 58.1,107.2 58.7,106.9 59.4,106.6 60,106.3 60.7,106 61.3,105.7 62,105.3 62.6,105 63.3,104.7 63.9,104.3 64.6,104 65.2,103.6 65.9,103.3 66.5,102.9 67.2,102.5 67.8,102.2 68.4,101.8 69.1,101.4 69.8,101.1 70.4,100.7 71.1,100.3 71.7,100 72.4,99.6 73,99.3 73.7,98.9 74.3,98.6 74.9,98.3 75.6,97.9 76.3,97.6 76.9,97.3 77.6,97.1 78.2,96.8 78.9,96.5 79.5,96.3 80.2,96.1 80.8,95.9 81.4,95.7 82.1,95.6 82.8,95.5 83.4,95.4 84.1,95.3 84.7,95.2 85.4,95.2 86,95.2 86.7,95.2 87.3,95.2 88,95.3 88.6,95.4 89.3,95.5 89.9,95.6 90.6,95.7 91.2,95.9 91.9,96.1 92.5,96.3 93.2,96.5 93.8,96.8 94.5,97.1 95.1,97.3 95.8,97.6 96.4,97.9 97.1,98.3 97.7,98.6 98.4,98.9 99,99.3 99.6,99.6 100.3,100 101,100.3 101.6,100.7 102.3,101.1 102.9,101.4 103.6,101.8 104.2,102.2 104.9,102.5 105.5,102.9 106.2,103.3 106.8,103.6 107.5,104 108.1,104.3 108.8,104.7 109.4,105 110.1,105.3 110.7,105.7 111.4,106 112,106.3 112.7,106.6 113.3,106.9 114,107.2 114.6,107.4 115.3,107.7 115.9,108 116.6,108.2 117.2,108.5 117.9,108.7 118.5,109 119.2,109.2 119.8,109.4 120.5,109.6 121.1,109.8 121.8,110 122.4,110.2 123.1,110.4 123.7,110.5 124.4,110.7 125,110.9 125.7,111 126.3,111.2 127,111.3 127.6,111.4 128.3,111.6 128.9,111.7 129.6,111.8 130.2,111.9 130.9,112 131.5,112.2 132.1,112.3 132.8,112.3 133.5,112.4 134.1,112.5 134.8,112.6 135.4,112.7 136.1,112.8 136.7,112.8 137.4,112.9 138,113" fill="none" style="stroke:var(--red-ink);stroke-width:1.8;stroke-linejoin:round;stroke-linecap:round;stroke-dasharray:4 3"/>
<polyline points="34,113 34.7,112.9 35.3,112.8 35.9,112.7 36.6,112.7 37.3,112.6 37.9,112.5 38.6,112.4 39.2,112.3 39.9,112.2 40.5,112.1 41.2,112 41.8,111.9 42.5,111.7 43.1,111.6 43.8,111.5 44.4,111.3 45.1,111.2 45.7,111 46.4,110.9 47,110.7 47.7,110.5 48.3,110.3 49,110.1 49.6,109.9 50.3,109.7 50.9,109.5 51.6,109.3 52.2,109 52.9,108.8 53.5,108.5 54.2,108.2 54.8,108 55.5,107.7 56.1,107.3 56.8,107 57.4,106.7 58.1,106.3 58.7,106 59.4,105.6 60,105.2 60.7,104.8 61.3,104.4 62,103.9 62.6,103.5 63.3,103 63.9,102.5 64.6,102 65.2,101.5 65.9,100.9 66.5,100.3 67.2,99.8 67.8,99.2 68.4,98.5 69.1,97.9 69.8,97.3 70.4,96.6 71.1,95.9 71.7,95.2 72.4,94.5 73,93.7 73.7,93 74.3,92.2 74.9,91.4 75.6,90.6 76.3,89.7 76.9,88.9 77.6,88 78.2,87.2 78.9,86.3 79.5,85.4 80.2,84.5 80.8,83.6 81.4,82.6 82.1,81.7 82.8,80.8 83.4,79.8 84.1,78.9 84.7,77.9 85.4,77 86,76 86.7,75 87.3,74.1 88,73.1 88.6,72.2 89.3,71.2 89.9,70.3 90.6,69.4 91.2,68.4 91.9,67.5 92.5,66.6 93.2,65.7 93.8,64.8 94.5,64 95.1,63.1 95.8,62.3 96.4,61.4 97.1,60.6 97.7,59.8 98.4,59 99,58.3 99.6,57.5 100.3,56.8 101,56.1 101.6,55.4 102.3,54.7 102.9,54.1 103.6,53.5 104.2,52.8 104.9,52.2 105.5,51.7 106.2,51.1 106.8,50.5 107.5,50 108.1,49.5 108.8,49 109.4,48.5 110.1,48.1 110.7,47.6 111.4,47.2 112,46.8 112.7,46.4 113.3,46 114,45.7 114.6,45.3 115.3,45 115.9,44.7 116.6,44.3 117.2,44 117.9,43.8 118.5,43.5 119.2,43.2 119.8,43 120.5,42.7 121.1,42.5 121.8,42.3 122.4,42.1 123.1,41.9 123.7,41.7 124.4,41.5 125,41.3 125.7,41.1 126.3,41 127,40.8 127.6,40.7 128.3,40.5 128.9,40.4 129.6,40.3 130.2,40.1 130.9,40 131.5,39.9 132.1,39.8 132.8,39.7 133.5,39.6 134.1,39.5 134.8,39.4 135.4,39.3 136.1,39.3 136.7,39.2 137.4,39.1 138,39" fill="none" style="stroke:var(--blue-ink);stroke-width:2.6;stroke-linejoin:round;stroke-linecap:round"/>
<text x="86" y="152" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">saturates · not 0-centred</text>
<line x1="170" y1="30" x2="170" y2="122" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="170" y1="122" x2="274" y2="122" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="170" y="135" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">-4</text>
<text x="222" y="135" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="274" y="135" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">4</text>
<text x="164" y="117.8" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">-1</text>
<text x="164" y="79.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="164" y="41.2" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">1</text>
<text x="222" y="18" text-anchor="middle" style="fill:var(--fg);font-size:11.5px;font-weight:700">tanh</text>
<line x1="170" y1="76" x2="274" y2="76" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="222" y1="30" x2="222" y2="122" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<polyline points="170,75.9 170.7,75.9 171.3,75.9 172,75.9 172.6,75.9 173.3,75.9 173.9,75.9 174.6,75.9 175.2,75.9 175.9,75.9 176.5,75.9 177.2,75.8 177.8,75.8 178.5,75.8 179.1,75.8 179.8,75.8 180.4,75.7 181.1,75.7 181.7,75.7 182.4,75.7 183,75.6 183.7,75.6 184.3,75.5 185,75.5 185.6,75.4 186.3,75.4 186.9,75.3 187.6,75.2 188.2,75.2 188.9,75.1 189.5,75 190.2,74.9 190.8,74.8 191.5,74.6 192.1,74.5 192.8,74.3 193.4,74.2 194.1,74 194.7,73.8 195.4,73.5 196,73.3 196.7,73 197.3,72.7 198,72.4 198.6,72 199.3,71.6 199.9,71.2 200.6,70.7 201.2,70.2 201.9,69.7 202.5,69.1 203.2,68.4 203.8,67.7 204.5,67 205.1,66.1 205.8,65.3 206.4,64.3 207.1,63.3 207.7,62.2 208.4,61.1 209,59.9 209.7,58.6 210.3,57.3 211,56 211.6,54.6 212.3,53.1 212.9,51.7 213.6,50.2 214.2,48.7 214.9,47.3 215.5,45.9 216.2,44.5 216.8,43.2 217.5,42 218.1,40.9 218.8,40 219.4,39.2 220.1,38.5 220.7,38 221.4,37.8 222,37.7 222.7,37.8 223.3,38 224,38.5 224.6,39.2 225.3,40 225.9,40.9 226.6,42 227.2,43.2 227.9,44.5 228.5,45.9 229.2,47.3 229.8,48.7 230.5,50.2 231.1,51.7 231.8,53.1 232.4,54.6 233.1,56 233.7,57.3 234.4,58.6 235,59.9 235.7,61.1 236.3,62.2 237,63.3 237.6,64.3 238.3,65.3 238.9,66.1 239.6,67 240.2,67.7 240.9,68.4 241.5,69.1 242.2,69.7 242.8,70.2 243.5,70.7 244.1,71.2 244.8,71.6 245.4,72 246.1,72.4 246.7,72.7 247.4,73 248,73.3 248.7,73.5 249.3,73.8 250,74 250.6,74.2 251.3,74.3 251.9,74.5 252.6,74.6 253.2,74.8 253.9,74.9 254.5,75 255.2,75.1 255.8,75.2 256.5,75.2 257.1,75.3 257.8,75.4 258.4,75.4 259.1,75.5 259.7,75.5 260.4,75.6 261,75.6 261.7,75.7 262.3,75.7 263,75.7 263.6,75.7 264.3,75.8 264.9,75.8 265.6,75.8 266.2,75.8 266.9,75.8 267.5,75.9 268.2,75.9 268.8,75.9 269.5,75.9 270.1,75.9 270.8,75.9 271.4,75.9 272.1,75.9 272.7,75.9 273.4,75.9 274,75.9" fill="none" style="stroke:var(--red-ink);stroke-width:1.8;stroke-linejoin:round;stroke-linecap:round;stroke-dasharray:4 3"/>
<polyline points="170,114.3 170.7,114.3 171.3,114.3 172,114.3 172.6,114.3 173.3,114.3 173.9,114.3 174.6,114.3 175.2,114.3 175.9,114.3 176.5,114.3 177.2,114.3 177.8,114.2 178.5,114.2 179.1,114.2 179.8,114.2 180.4,114.2 181.1,114.2 181.7,114.2 182.4,114.2 183,114.1 183.7,114.1 184.3,114.1 185,114.1 185.6,114.1 186.3,114 186.9,114 187.6,114 188.2,113.9 188.9,113.9 189.5,113.8 190.2,113.8 190.8,113.7 191.5,113.6 192.1,113.6 192.8,113.5 193.4,113.4 194.1,113.3 194.7,113.2 195.4,113.1 196,113 196.7,112.8 197.3,112.7 198,112.5 198.6,112.3 199.3,112.1 199.9,111.9 200.6,111.6 201.2,111.3 201.9,111 202.5,110.7 203.2,110.3 203.8,109.9 204.5,109.5 205.1,109 205.8,108.5 206.4,108 207.1,107.3 207.7,106.7 208.4,106 209,105.2 209.7,104.4 210.3,103.5 211,102.5 211.6,101.5 212.3,100.3 212.9,99.2 213.6,97.9 214.2,96.6 214.9,95.2 215.5,93.7 216.2,92.2 216.8,90.6 217.5,88.9 218.1,87.2 218.8,85.4 219.4,83.6 220.1,81.7 220.7,79.8 221.4,77.9 222,76 222.7,74.1 223.3,72.2 224,70.3 224.6,68.4 225.3,66.6 225.9,64.8 226.6,63.1 227.2,61.4 227.9,59.8 228.5,58.3 229.2,56.8 229.8,55.4 230.5,54.1 231.1,52.8 231.8,51.7 232.4,50.5 233.1,49.5 233.7,48.5 234.4,47.6 235,46.8 235.7,46 236.3,45.3 237,44.7 237.6,44 238.3,43.5 238.9,43 239.6,42.5 240.2,42.1 240.9,41.7 241.5,41.3 242.2,41 242.8,40.7 243.5,40.4 244.1,40.1 244.8,39.9 245.4,39.7 246.1,39.5 246.7,39.3 247.4,39.2 248,39 248.7,38.9 249.3,38.8 250,38.7 250.6,38.6 251.3,38.5 251.9,38.4 252.6,38.4 253.2,38.3 253.9,38.2 254.5,38.2 255.2,38.1 255.8,38.1 256.5,38 257.1,38 257.8,38 258.4,37.9 259.1,37.9 259.7,37.9 260.4,37.9 261,37.9 261.7,37.8 262.3,37.8 263,37.8 263.6,37.8 264.3,37.8 264.9,37.8 265.6,37.8 266.2,37.8 266.9,37.7 267.5,37.7 268.2,37.7 268.8,37.7 269.5,37.7 270.1,37.7 270.8,37.7 271.4,37.7 272.1,37.7 272.7,37.7 273.4,37.7 274,37.7" fill="none" style="stroke:var(--blue-ink);stroke-width:2.6;stroke-linejoin:round;stroke-linecap:round"/>
<text x="222" y="152" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">zero-centred · saturates</text>
<line x1="306" y1="30" x2="306" y2="122" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="306" y1="122" x2="410" y2="122" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="306" y="135" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">-4</text>
<text x="358" y="135" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="410" y="135" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">4</text>
<text x="300" y="113.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="300" y="73.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">2</text>
<text x="300" y="33.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">4</text>
<text x="358" y="18" text-anchor="middle" style="fill:var(--fg);font-size:11.5px;font-weight:700">ReLU</text>
<line x1="306" y1="110" x2="410" y2="110" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="358" y1="30" x2="358" y2="122" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<polyline points="306,110 306.7,110 307.3,110 308,110 308.6,110 309.3,110 309.9,110 310.6,110 311.2,110 311.9,110 312.5,110 313.2,110 313.8,110 314.5,110 315.1,110 315.8,110 316.4,110 317.1,110 317.7,110 318.4,110 319,110 319.7,110 320.3,110 321,110 321.6,110 322.3,110 322.9,110 323.6,110 324.2,110 324.9,110 325.5,110 326.2,110 326.8,110 327.5,110 328.1,110 328.8,110 329.4,110 330.1,110 330.7,110 331.4,110 332,110 332.7,110 333.3,110 334,110 334.6,110 335.3,110 335.9,110 336.6,110 337.2,110 337.9,110 338.5,110 339.2,110 339.8,110 340.5,110 341.1,110 341.8,110 342.4,110 343.1,110 343.7,110 344.4,110 345,110 345.7,110 346.3,110 347,110 347.6,110 348.3,110 348.9,110 349.6,110 350.2,110 350.9,110 351.5,110 352.2,110 352.8,110 353.5,110 354.1,110 354.8,110 355.4,110 356.1,110 356.7,110 357.4,110 358,110 358.7,90 359.3,90 360,90 360.6,90 361.3,90 361.9,90 362.6,90 363.2,90 363.9,90 364.5,90 365.2,90 365.8,90 366.5,90 367.1,90 367.8,90 368.4,90 369.1,90 369.7,90 370.4,90 371,90 371.7,90 372.3,90 373,90 373.6,90 374.3,90 374.9,90 375.6,90 376.2,90 376.9,90 377.5,90 378.2,90 378.8,90 379.5,90 380.1,90 380.8,90 381.4,90 382.1,90 382.7,90 383.4,90 384,90 384.7,90 385.3,90 386,90 386.6,90 387.3,90 387.9,90 388.6,90 389.2,90 389.9,90 390.5,90 391.2,90 391.8,90 392.5,90 393.1,90 393.8,90 394.4,90 395.1,90 395.7,90 396.4,90 397,90 397.7,90 398.3,90 399,90 399.6,90 400.3,90 400.9,90 401.6,90 402.2,90 402.9,90 403.5,90 404.2,90 404.8,90 405.5,90 406.1,90 406.8,90 407.4,90 408.1,90 408.7,90 409.4,90 410,90" fill="none" style="stroke:var(--red-ink);stroke-width:1.8;stroke-linejoin:round;stroke-linecap:round;stroke-dasharray:4 3"/>
<polyline points="306,110 306.7,110 307.3,110 308,110 308.6,110 309.3,110 309.9,110 310.6,110 311.2,110 311.9,110 312.5,110 313.2,110 313.8,110 314.5,110 315.1,110 315.8,110 316.4,110 317.1,110 317.7,110 318.4,110 319,110 319.7,110 320.3,110 321,110 321.6,110 322.3,110 322.9,110 323.6,110 324.2,110 324.9,110 325.5,110 326.2,110 326.8,110 327.5,110 328.1,110 328.8,110 329.4,110 330.1,110 330.7,110 331.4,110 332,110 332.7,110 333.3,110 334,110 334.6,110 335.3,110 335.9,110 336.6,110 337.2,110 337.9,110 338.5,110 339.2,110 339.8,110 340.5,110 341.1,110 341.8,110 342.4,110 343.1,110 343.7,110 344.4,110 345,110 345.7,110 346.3,110 347,110 347.6,110 348.3,110 348.9,110 349.6,110 350.2,110 350.9,110 351.5,110 352.2,110 352.8,110 353.5,110 354.1,110 354.8,110 355.4,110 356.1,110 356.7,110 357.4,110 358,110 358.7,109 359.3,108 360,107 360.6,106 361.3,105 361.9,104 362.6,103 363.2,102 363.9,101 364.5,100 365.2,99 365.8,98 366.5,97 367.1,96 367.8,95 368.4,94 369.1,93 369.7,92 370.4,91 371,90 371.7,89 372.3,88 373,87 373.6,86 374.3,85 374.9,84 375.6,83 376.2,82 376.9,81 377.5,80 378.2,79 378.8,78 379.5,77 380.1,76 380.8,75 381.4,74 382.1,73 382.7,72 383.4,71 384,70 384.7,69 385.3,68 386,67 386.6,66 387.3,65 387.9,64 388.6,63 389.2,62 389.9,61 390.5,60 391.2,59 391.8,58 392.5,57 393.1,56 393.8,55 394.4,54 395.1,53 395.7,52 396.4,51 397,50 397.7,49 398.3,48 399,47 399.6,46 400.3,45 400.9,44 401.6,43 402.2,42 402.9,41 403.5,40 404.2,39 404.8,38 405.5,37 406.1,36 406.8,35 407.4,34 408.1,33 408.7,32 409.4,31 410,30" fill="none" style="stroke:var(--blue-ink);stroke-width:2.6;stroke-linejoin:round;stroke-linecap:round"/>
<text x="358" y="152" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">no saturation · can die</text>
<line x1="442" y1="30" x2="442" y2="122" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="442" y1="122" x2="546" y2="122" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="442" y="135" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">-4</text>
<text x="494" y="135" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="546" y="135" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">4</text>
<text x="436" y="110.2" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="436" y="71.8" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">2</text>
<text x="436" y="33.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">4</text>
<text x="494" y="18" text-anchor="middle" style="fill:var(--fg);font-size:11.5px;font-weight:700">Leaky (0.1)</text>
<line x1="442" y1="106.7" x2="546" y2="106.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="494" y1="30" x2="494" y2="122" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<polyline points="442,104.8 442.7,104.8 443.3,104.8 444,104.8 444.6,104.8 445.3,104.8 445.9,104.8 446.6,104.8 447.2,104.8 447.9,104.8 448.5,104.8 449.2,104.8 449.8,104.8 450.5,104.8 451.1,104.8 451.8,104.8 452.4,104.8 453.1,104.8 453.7,104.8 454.4,104.8 455,104.8 455.7,104.8 456.3,104.8 457,104.8 457.6,104.8 458.3,104.8 458.9,104.8 459.6,104.8 460.2,104.8 460.9,104.8 461.5,104.8 462.2,104.8 462.8,104.8 463.5,104.8 464.1,104.8 464.8,104.8 465.4,104.8 466.1,104.8 466.7,104.8 467.4,104.8 468,104.8 468.7,104.8 469.3,104.8 470,104.8 470.6,104.8 471.3,104.8 471.9,104.8 472.6,104.8 473.2,104.8 473.9,104.8 474.5,104.8 475.2,104.8 475.8,104.8 476.5,104.8 477.1,104.8 477.8,104.8 478.4,104.8 479.1,104.8 479.7,104.8 480.4,104.8 481,104.8 481.7,104.8 482.3,104.8 483,104.8 483.6,104.8 484.3,104.8 484.9,104.8 485.6,104.8 486.2,104.8 486.9,104.8 487.5,104.8 488.2,104.8 488.8,104.8 489.5,104.8 490.1,104.8 490.8,104.8 491.4,104.8 492.1,104.8 492.7,104.8 493.4,104.8 494,104.8 494.7,87.5 495.3,87.5 496,87.5 496.6,87.5 497.3,87.5 497.9,87.5 498.6,87.5 499.2,87.5 499.9,87.5 500.5,87.5 501.2,87.5 501.8,87.5 502.5,87.5 503.1,87.5 503.8,87.5 504.4,87.5 505.1,87.5 505.7,87.5 506.4,87.5 507,87.5 507.7,87.5 508.3,87.5 509,87.5 509.6,87.5 510.3,87.5 510.9,87.5 511.6,87.5 512.2,87.5 512.9,87.5 513.5,87.5 514.2,87.5 514.8,87.5 515.5,87.5 516.1,87.5 516.8,87.5 517.4,87.5 518.1,87.5 518.7,87.5 519.4,87.5 520,87.5 520.7,87.5 521.3,87.5 522,87.5 522.6,87.5 523.3,87.5 523.9,87.5 524.6,87.5 525.2,87.5 525.9,87.5 526.5,87.5 527.2,87.5 527.8,87.5 528.5,87.5 529.1,87.5 529.8,87.5 530.4,87.5 531.1,87.5 531.7,87.5 532.4,87.5 533,87.5 533.7,87.5 534.3,87.5 535,87.5 535.6,87.5 536.3,87.5 536.9,87.5 537.6,87.5 538.2,87.5 538.9,87.5 539.5,87.5 540.2,87.5 540.8,87.5 541.5,87.5 542.1,87.5 542.8,87.5 543.4,87.5 544.1,87.5 544.7,87.5 545.4,87.5 546,87.5" fill="none" style="stroke:var(--red-ink);stroke-width:1.8;stroke-linejoin:round;stroke-linecap:round;stroke-dasharray:4 3"/>
<polyline points="442,114.3 442.7,114.2 443.3,114.1 444,114 444.6,114 445.3,113.9 445.9,113.8 446.6,113.7 447.2,113.6 447.9,113.5 448.5,113.4 449.2,113.3 449.8,113.2 450.5,113.1 451.1,113 451.8,112.9 452.4,112.8 453.1,112.7 453.7,112.6 454.4,112.5 455,112.4 455.7,112.3 456.3,112.2 457,112.1 457.6,112 458.3,111.9 458.9,111.8 459.6,111.7 460.2,111.7 460.9,111.6 461.5,111.5 462.2,111.4 462.8,111.3 463.5,111.2 464.1,111.1 464.8,111 465.4,110.9 466.1,110.8 466.7,110.7 467.4,110.6 468,110.5 468.7,110.4 469.3,110.3 470,110.2 470.6,110.1 471.3,110 471.9,109.9 472.6,109.8 473.2,109.7 473.9,109.6 474.5,109.5 475.2,109.4 475.8,109.4 476.5,109.3 477.1,109.2 477.8,109.1 478.4,109 479.1,108.9 479.7,108.8 480.4,108.7 481,108.6 481.7,108.5 482.3,108.4 483,108.3 483.6,108.2 484.3,108.1 484.9,108 485.6,107.9 486.2,107.8 486.9,107.7 487.5,107.6 488.2,107.5 488.8,107.4 489.5,107.3 490.1,107.2 490.8,107.1 491.4,107.1 492.1,107 492.7,106.9 493.4,106.8 494,106.7 494.7,105.7 495.3,104.8 496,103.8 496.6,102.8 497.3,101.9 497.9,100.9 498.6,100 499.2,99 499.9,98 500.5,97.1 501.2,96.1 501.8,95.2 502.5,94.2 503.1,93.3 503.8,92.3 504.4,91.3 505.1,90.4 505.7,89.4 506.4,88.5 507,87.5 507.7,86.5 508.3,85.6 509,84.6 509.6,83.7 510.3,82.7 510.9,81.8 511.6,80.8 512.2,79.8 512.9,78.9 513.5,77.9 514.2,77 514.8,76 515.5,75 516.1,74.1 516.8,73.1 517.4,72.2 518.1,71.2 518.7,70.3 519.4,69.3 520,68.3 520.7,67.4 521.3,66.4 522,65.5 522.6,64.5 523.3,63.5 523.9,62.6 524.6,61.6 525.2,60.7 525.9,59.7 526.5,58.8 527.2,57.8 527.8,56.8 528.5,55.9 529.1,54.9 529.8,54 530.4,53 531.1,52 531.7,51.1 532.4,50.1 533,49.2 533.7,48.2 534.3,47.3 535,46.3 535.6,45.3 536.3,44.4 536.9,43.4 537.6,42.5 538.2,41.5 538.9,40.5 539.5,39.6 540.2,38.6 540.8,37.7 541.5,36.7 542.1,35.8 542.8,34.8 543.4,33.8 544.1,32.9 544.7,31.9 545.4,31 546,30" fill="none" style="stroke:var(--blue-ink);stroke-width:2.6;stroke-linejoin:round;stroke-linecap:round"/>
<text x="494" y="152" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">never dead</text>
<line x1="578" y1="30" x2="578" y2="122" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="578" y1="122" x2="682" y2="122" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="578" y="135" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">-4</text>
<text x="630" y="135" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="682" y="135" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">4</text>
<text x="572" y="118.7" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">-1</text>
<text x="572" y="101.6" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="572" y="67.6" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">2</text>
<text x="572" y="33.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">4</text>
<text x="630" y="18" text-anchor="middle" style="fill:var(--fg);font-size:11.5px;font-weight:700">ELU (α = 1)</text>
<line x1="578" y1="98.1" x2="682" y2="98.1" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="630" y1="30" x2="630" y2="122" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<polyline points="578,97.8 578.7,97.8 579.3,97.8 580,97.8 580.6,97.8 581.3,97.7 581.9,97.7 582.6,97.7 583.2,97.7 583.9,97.7 584.5,97.6 585.2,97.6 585.8,97.6 586.5,97.6 587.1,97.5 587.8,97.5 588.4,97.5 589.1,97.4 589.7,97.4 590.4,97.3 591,97.3 591.7,97.3 592.3,97.2 593,97.2 593.6,97.1 594.3,97.1 594.9,97 595.6,96.9 596.2,96.9 596.9,96.8 597.5,96.7 598.2,96.7 598.8,96.6 599.5,96.5 600.1,96.4 600.8,96.4 601.4,96.3 602.1,96.2 602.7,96.1 603.4,96 604,95.8 604.7,95.7 605.3,95.6 606,95.5 606.6,95.3 607.3,95.2 607.9,95 608.6,94.9 609.2,94.7 609.9,94.5 610.5,94.3 611.2,94.2 611.8,93.9 612.5,93.7 613.1,93.5 613.8,93.3 614.4,93 615.1,92.8 615.7,92.5 616.4,92.2 617,91.9 617.7,91.6 618.3,91.2 619,90.9 619.6,90.5 620.3,90.1 620.9,89.7 621.6,89.3 622.2,88.8 622.9,88.3 623.5,87.8 624.2,87.3 624.8,86.7 625.5,86.1 626.1,85.5 626.8,84.9 627.4,84.2 628.1,83.5 628.7,82.7 629.4,81.9 630,81.1 630.7,81.1 631.3,81.1 632,81.1 632.6,81.1 633.3,81.1 633.9,81.1 634.6,81.1 635.2,81.1 635.9,81.1 636.5,81.1 637.2,81.1 637.8,81.1 638.5,81.1 639.1,81.1 639.8,81.1 640.4,81.1 641.1,81.1 641.7,81.1 642.4,81.1 643,81.1 643.7,81.1 644.3,81.1 645,81.1 645.6,81.1 646.3,81.1 646.9,81.1 647.6,81.1 648.2,81.1 648.9,81.1 649.5,81.1 650.2,81.1 650.8,81.1 651.5,81.1 652.1,81.1 652.8,81.1 653.4,81.1 654.1,81.1 654.7,81.1 655.4,81.1 656,81.1 656.7,81.1 657.3,81.1 658,81.1 658.6,81.1 659.3,81.1 659.9,81.1 660.6,81.1 661.2,81.1 661.9,81.1 662.5,81.1 663.2,81.1 663.8,81.1 664.5,81.1 665.1,81.1 665.8,81.1 666.4,81.1 667.1,81.1 667.7,81.1 668.4,81.1 669,81.1 669.7,81.1 670.3,81.1 671,81.1 671.6,81.1 672.3,81.1 672.9,81.1 673.6,81.1 674.2,81.1 674.9,81.1 675.5,81.1 676.2,81.1 676.8,81.1 677.5,81.1 678.1,81.1 678.8,81.1 679.4,81.1 680.1,81.1 680.7,81.1 681.4,81.1 682,81.1" fill="none" style="stroke:var(--red-ink);stroke-width:1.8;stroke-linejoin:round;stroke-linecap:round;stroke-dasharray:4 3"/>
<polyline points="578,114.9 578.7,114.9 579.3,114.8 580,114.8 580.6,114.8 581.3,114.8 581.9,114.8 582.6,114.7 583.2,114.7 583.9,114.7 584.5,114.7 585.2,114.6 585.8,114.6 586.5,114.6 587.1,114.6 587.8,114.5 588.4,114.5 589.1,114.5 589.7,114.4 590.4,114.4 591,114.3 591.7,114.3 592.3,114.2 593,114.2 593.6,114.1 594.3,114.1 594.9,114 595.6,114 596.2,113.9 596.9,113.9 597.5,113.8 598.2,113.7 598.8,113.6 599.5,113.6 600.1,113.5 600.8,113.4 601.4,113.3 602.1,113.2 602.7,113.1 603.4,113 604,112.9 604.7,112.8 605.3,112.6 606,112.5 606.6,112.4 607.3,112.2 607.9,112.1 608.6,111.9 609.2,111.7 609.9,111.6 610.5,111.4 611.2,111.2 611.8,111 612.5,110.8 613.1,110.5 613.8,110.3 614.4,110.1 615.1,109.8 615.7,109.5 616.4,109.2 617,108.9 617.7,108.6 618.3,108.3 619,107.9 619.6,107.5 620.3,107.1 620.9,106.7 621.6,106.3 622.2,105.8 622.9,105.4 623.5,104.9 624.2,104.3 624.8,103.8 625.5,103.2 626.1,102.6 626.8,101.9 627.4,101.2 628.1,100.5 628.7,99.8 629.4,99 630,98.1 630.7,97.3 631.3,96.4 632,95.6 632.6,94.7 633.3,93.9 633.9,93 634.6,92.2 635.2,91.3 635.9,90.5 636.5,89.6 637.2,88.8 637.8,87.9 638.5,87.1 639.1,86.2 639.8,85.4 640.4,84.5 641.1,83.7 641.7,82.8 642.4,82 643,81.1 643.7,80.3 644.3,79.4 645,78.6 645.6,77.7 646.3,76.9 646.9,76 647.6,75.1 648.2,74.3 648.9,73.4 649.5,72.6 650.2,71.7 650.8,70.9 651.5,70 652.1,69.2 652.8,68.3 653.4,67.5 654.1,66.6 654.7,65.8 655.4,64.9 656,64.1 656.7,63.2 657.3,62.4 658,61.5 658.6,60.7 659.3,59.8 659.9,59 660.6,58.1 661.2,57.3 661.9,56.4 662.5,55.6 663.2,54.7 663.8,53.9 664.5,53 665.1,52.1 665.8,51.3 666.4,50.4 667.1,49.6 667.7,48.7 668.4,47.9 669,47 669.7,46.2 670.3,45.3 671,44.5 671.6,43.6 672.3,42.8 672.9,41.9 673.6,41.1 674.2,40.2 674.9,39.4 675.5,38.5 676.2,37.7 676.8,36.8 677.5,36 678.1,35.1 678.8,34.3 679.4,33.4 680.1,32.6 680.7,31.7 681.4,30.9 682,30" fill="none" style="stroke:var(--blue-ink);stroke-width:2.6;stroke-linejoin:round;stroke-linecap:round"/>
<text x="630" y="152" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">smooth · mean near 0</text>
<line x1="260" y1="170" x2="284" y2="170" style="stroke:var(--blue-ink);stroke-width:2.6;stroke-linecap:round"/>
<text x="290" y="174" text-anchor="start" style="fill:var(--blue-ink);font-size:10.5px;font-weight:400">f(a)</text>
<line x1="340" y1="170" x2="364" y2="170" style="stroke:var(--red-ink);stroke-width:1.8;stroke-linecap:round;stroke-dasharray:4 3"/>
<text x="370" y="174" text-anchor="start" style="fill:var(--red-ink);font-size:10.5px;font-weight:400">f′(a)</text>
</svg>
<p class="fig-cap">Solid: activation. Dashed: its derivative. Only sigmoid and tanh squash the gradient in both tails; ReLU passes it unchanged for a > 0 but is 0 for a < 0 (leaky ReLU shown with slope 0.1 so it is visible).</p>
</div>

### 7.4.7 [Ex] The dead network: forward pass

**[Exam] Quiz 2.** A deep network has ReLU hidden layers and a sigmoid output unit. Every weight is 1, every bias is 0 and the input is negative. What is the output?

*Concrete version.* 10 hidden layers of 4 ReLU units, a sigmoid output, input $\mathbf x=(-3,\,1,\,-2,\,0)$.

| Line | Calculation | Result |
|---|---|---|
| 1 | layer 1, every unit: $a=-3+1-2+0$ | $-4$ |
| 2 | $h=\mathrm{ReLU}(-4)$ | 0 for all 4 units |
| 3 | layer 2: $a=0+0+0+0$ | 0 |
| 4 | $h=\mathrm{ReLU}(0)$ | 0 |
| 5 | layers 3 to 10 repeat line 3 and 4 | 0 |
| 6 | output unit: $a=0$, $\hat y=\sigma(0)$ | **0.5** |

The Quiz-2 version: 50 inputs of $-0.5$ give $a_1=-25$, $\mathrm{ReLU}(-25)=0$ and the output is again $\sigma(0)=0.5$.

**Gradients.** Every hidden unit has $a=-4<0$ in layer 1 so $\mathrm{ReLU}'=0$ and all hidden weights receive a gradient of exactly 0. For layers 2 and up, $\mathrm{ReLU}'(0)$ is 0 by convention and the incoming $h=0$ makes the product zero anyway. Even the output weights get $0$, because their gradient is $(\hat y-y)\,\sigma'(0)\,h=0$ with $h=0$. Only the output **bias** has a non-zero gradient, $0.25(\hat y-y)$. The network cannot recover.

> [!WARNING]
> **Trap:** "the output is 0". With a *sigmoid* output the answer is $\sigma(0)=0.5$. The 0 is the output of the last *hidden* layer. If the output unit is linear or ReLU, then the answer is 0.

### 7.4.8 [Ex] A chain of ReLU neurons

**[Exam] Quiz 2.** A one-input chain of $n$ neurons with no biases: $h_i=\mathrm{ReLU}(w_i h_{i-1})$, $h_0=x$, $\hat y=h_n$. When every pre-activation is positive, $\mathrm{ReLU}$ acts as the identity, so
$$\hat y=w_1w_2\cdots w_n\,x,\qquad \frac{\partial\hat y}{\partial w_i}=\frac{\hat y}{w_i},\qquad \frac{\partial\mathcal L}{\partial w_i}=(\hat y-y)\frac{\hat y}{w_i}\ \text{ for }\mathcal L=\tfrac12(\hat y-y)^2.$$
If all weights equal $k$: $\hat y=k^nx$.

<div class="fig" role="img" aria-label="A chain of four ReLU neurons: all weights positive, and with one negative weight">
<svg viewBox="0 0 700 300" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="14" y="32" text-anchor="start" style="fill:var(--green-ink);font-size:12px;font-weight:700">all weights 1.5</text>
<text x="38" y="74" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">x = 1</text>
<line x1="64" y1="70" x2="101.5" y2="70" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="105,70 98,66.5 98,73.5" style="fill:var(--line-strong)"/>
<text x="84.5" y="62" text-anchor="middle" style="fill:var(--fg-2);font-size:10.5px;font-weight:600">w₁ = 1.5</text>
<circle cx="130" cy="70" r="24" style="fill:var(--surface-2);stroke:var(--green-ink);stroke-width:2"/>
<text x="130" y="74" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">1.5</text>
<text x="130" y="104" text-anchor="middle" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">a = 1.5</text>
<line x1="155" y1="70" x2="216.5" y2="70" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="220,70 213,66.5 213,73.5" style="fill:var(--line-strong)"/>
<text x="187.5" y="62" text-anchor="middle" style="fill:var(--fg-2);font-size:10.5px;font-weight:600">w₂ = 1.5</text>
<circle cx="245" cy="70" r="24" style="fill:var(--surface-2);stroke:var(--green-ink);stroke-width:2"/>
<text x="245" y="74" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">2.25</text>
<text x="245" y="104" text-anchor="middle" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">a = 2.25</text>
<line x1="270" y1="70" x2="331.5" y2="70" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="335,70 328,66.5 328,73.5" style="fill:var(--line-strong)"/>
<text x="302.5" y="62" text-anchor="middle" style="fill:var(--fg-2);font-size:10.5px;font-weight:600">w₃ = 1.5</text>
<circle cx="360" cy="70" r="24" style="fill:var(--surface-2);stroke:var(--green-ink);stroke-width:2"/>
<text x="360" y="74" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">3.375</text>
<text x="360" y="104" text-anchor="middle" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">a = 3.375</text>
<line x1="385" y1="70" x2="446.5" y2="70" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="450,70 443,66.5 443,73.5" style="fill:var(--line-strong)"/>
<text x="417.5" y="62" text-anchor="middle" style="fill:var(--fg-2);font-size:10.5px;font-weight:600">w₄ = 1.5</text>
<circle cx="475" cy="70" r="24" style="fill:var(--surface-2);stroke:var(--green-ink);stroke-width:2"/>
<text x="475" y="74" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">5.0625</text>
<text x="475" y="104" text-anchor="middle" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">a = 5.0625</text>
<line x1="615" y1="70" x2="621.5" y2="70" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="625,70 618,66.5 618,73.5" style="fill:var(--line-strong)"/>
<text x="666" y="74" text-anchor="middle" style="fill:var(--fg);font-size:11.5px;font-weight:700">ŷ = 5.0625</text>
<text x="14" y="162" text-anchor="start" style="fill:var(--red-ink);font-size:12px;font-weight:700">w₂ = −1.5</text>
<text x="38" y="204" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">x = 1</text>
<line x1="64" y1="200" x2="101.5" y2="200" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="105,200 98,196.5 98,203.5" style="fill:var(--line-strong)"/>
<text x="84.5" y="192" text-anchor="middle" style="fill:var(--fg-2);font-size:10.5px;font-weight:600">w₁ = 1.5</text>
<circle cx="130" cy="200" r="24" style="fill:var(--surface-2);stroke:var(--green-ink);stroke-width:2"/>
<text x="130" y="204" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">1.5</text>
<text x="130" y="234" text-anchor="middle" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">a = 1.5</text>
<line x1="155" y1="200" x2="216.5" y2="200" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="220,200 213,196.5 213,203.5" style="fill:var(--line-strong)"/>
<text x="187.5" y="192" text-anchor="middle" style="fill:var(--fg-2);font-size:10.5px;font-weight:600">w₂ = -1.5</text>
<circle cx="245" cy="200" r="24" style="fill:var(--red);stroke:var(--red-ink);stroke-width:2"/>
<text x="245" y="204" text-anchor="middle" style="fill:var(--red-ink);font-size:11px;font-weight:700">0</text>
<text x="245" y="234" text-anchor="middle" style="fill:var(--red-ink);font-size:10.5px;font-weight:600">a = -2.25</text>
<text x="245" y="174" text-anchor="middle" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">ReLU(−2.25) = 0</text>
<line x1="270" y1="200" x2="331.5" y2="200" style="stroke:var(--muted);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="335,200 328,196.5 328,203.5" style="fill:var(--muted)"/>
<text x="302.5" y="192" text-anchor="middle" style="fill:var(--fg-2);font-size:10.5px;font-weight:600">w₃ = 1.5</text>
<circle cx="360" cy="200" r="24" style="fill:var(--surface);stroke:var(--muted);stroke-width:2"/>
<text x="360" y="204" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:700">0</text>
<text x="360" y="234" text-anchor="middle" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">a = 0</text>
<line x1="385" y1="200" x2="446.5" y2="200" style="stroke:var(--muted);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="450,200 443,196.5 443,203.5" style="fill:var(--muted)"/>
<text x="417.5" y="192" text-anchor="middle" style="fill:var(--fg-2);font-size:10.5px;font-weight:600">w₄ = 1.5</text>
<circle cx="475" cy="200" r="24" style="fill:var(--surface);stroke:var(--muted);stroke-width:2"/>
<text x="475" y="204" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:700">0</text>
<text x="475" y="234" text-anchor="middle" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">a = 0</text>
<line x1="615" y1="200" x2="621.5" y2="200" style="stroke:var(--muted);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="625,200 618,196.5 618,203.5" style="fill:var(--muted)"/>
<text x="666" y="204" text-anchor="middle" style="fill:var(--red-ink);font-size:11.5px;font-weight:700">ŷ = 0</text>
<text x="350" y="285" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400;font-style:italic">a = pre-activation, the circle shows h = ReLU(a)</text>
</svg>
<p class="fig-cap">Each circle is a ReLU neuron with one input and no bias, so h = max(0, w·previous). Top: all weights 1.5 and x = 1 give 1.5, 2.25, 3.375 and ŷ = 5.0625 = 1.5⁴ · x. Bottom: changing only w₂ to −1.5 makes the second pre-activation −2.25, ReLU outputs 0, and every later neuron receives 0, so ŷ = 0 and no gradient reaches w₁ to w₄ except through the live part of the chain.</p>
</div>

*Numbers.* $n=4$, all $w_i=1.5$, $x=1$, target $y=3$.

| Line | Calculation | Result |
|---|---|---|
| 1 | $h_1,h_2,h_3,h_4=1.5,\ 2.25,\ 3.375,\ 5.0625$ | all positive: formula valid |
| 2 | $\hat y=1.5^4\times1$ | 5.0625 |
| 3 | $\partial\hat y/\partial w_1=\hat y/w_1=5.0625/1.5$ | 3.375 ($=1.5^3$ ✓) |
| 4 | $\partial\mathcal L/\partial w_1=(5.0625-3)\times3.375$ | **6.9609** |
| 5 | update with $\eta=0.1$: $w_1\leftarrow1.5-0.69609$ | 0.8039 |

Note how a product of $n$ weights makes the gradient explode when $k>1$ and vanish when $k<1$. This is the §7.1.2 product, now with $\mathrm{ReLU}'=1$ in place of $\sigma'\le\frac14$.

**The "$\hat y=0$ with every $w_i\neq0$" question.** For $x>0$ and all $w_i>0$ we get $\hat y>0$. So $\hat y=0$ means some pre-activation was $\le0$, which requires a **negative weight** somewhere (or $x\le0$). In the figure, $w_2=-1.5$ gives $a_2=-2.25$ and $h_2=0$: everything after it is 0. Then $\partial\mathcal L/\partial w_i=0$ for **all** $i$: weights before the cut have no effect on $\hat y$ (it is locally constant at 0), weights after the cut multiply a zero input.

> [!WARNING]
> **[!] Traps.** (1) $\partial\hat y/\partial w_1=\hat y/w_1$ holds only while the chain is alive. (2) "All weights non-zero" does not make the gradient non-zero. (3) $\hat y/w_1$ is *not* $\hat y$ times anything involving $x$: it equals $w_2\cdots w_nx$.

### 7.4.9 Ranges of the derivatives

| Activation | $f'$ range | Maximum at | Small or zero when |
|---|---|---|---|
| sigmoid | $(0,\ \tfrac14]$ | $a=0$ ($\sigma'=0.25$) | $\lvert a\rvert$ large: $\sigma'(15)=3.06\times10^{-7}$ |
| tanh | $(0,\ 1]$ | $a=0$ ($\tanh'=1$) | $\lvert a\rvert$ large |
| ReLU | $\{0,\ 1\}$ | any $a>0$ | $a<0$: exactly 0 (dead) |
| Leaky ReLU, slope $\alpha$ | $\{\alpha,\ 1\}$ | $a>0$ | never 0 |
| ELU ($\alpha=1$) | $(0,\ 1]$ | $a\ge0$ (value 1; for $a<0$ it is $\alpha e^{a}<\alpha$) | $a\to-\infty$ (slowly) |

Consequences for a product of $L$ layer factors: sigmoid gives at most $0.25^L$ (for $L=6$: $2.4\times10^{-4}$; for $L=8$: $1.5\times10^{-5}$) times the weights; ReLU gives factors of exactly 1 along active paths.

### 7.4.10 Not zero-centred: the same-sign argument

A neuron in layer $l+1$ receives the sigmoid outputs $\mathbf h\in(0,1)^n$ of layer $l$. The gradient for its weights is $\partial\mathcal L/\partial w_i=\delta\,h_i$, where $\delta=\partial\mathcal L/\partial a$ is **one number for the whole neuron**. Since every $h_i>0$, **all components of the gradient share the sign of $\delta$**.

*Example.* $\delta=-0.3$, $\mathbf h=(0.7,\,0.2)$: $\nabla_{\mathbf w}=(-0.21,\,-0.06)$. Both components are negative, so gradient descent increases both weights.

In the $(w_1,w_2)$ plane every update therefore points into the first quadrant (both increase) or the third quadrant (both decrease). If the ideal change is "increase $w_1$, decrease $w_2$" (second or fourth quadrant), the optimiser has to **zig-zag**: it alternates between quadrant-1 and quadrant-3 steps. Zero-centred activations (tanh, or ReLU variants with negative outputs such as leaky ReLU, ELU) allow $h_i$ of both signs, so the components can differ in sign.

> [!WARNING]
> **[!] Trap.** Not being zero-centred does *not* cause vanishing gradients; it slows and zig-zags the updates. And ReLU is not zero-centred either (its outputs are $\ge0$): it wins on other grounds (no saturation for $a>0$, cheap).

### 7.4.11 Reasoning drills: choosing the activation

| Requirement | Choose | Why |
|---|---|---|
| "no vanishing **and** no dead neurons" | Leaky ReLU, ELU, maxout | derivative never exactly 0 and not squashed for $a>0$ |
| cheapest, plain feed-forward net | ReLU | one comparison |
| output must be a probability in $(0,1)$ | sigmoid on the **output** only | hidden layers use others |
| negative outputs wanted, smooth, zero-mean-ish | ELU, tanh | negative saturation pushes the mean towards 0 |
| learn the negative slope | PReLU | $\partial f/\partial\alpha=a$ for $a<0$ |

<details><summary><b>Try it yourself</b>: in a 20-layer all-sigmoid net the first-layer weights barely change after 100 epochs, while the last layer's do. Name the phenomenon and two activation fixes.</summary>

Vanishing gradient: the first-layer gradient is a product of about 19 factors each at most $\sigma'\le0.25$ (and of weights), so it is tiny, while the last layer's has almost none. Fixes: ReLU (derivative 1 for $a>0$), and Leaky ReLU or ELU if dead units are also a concern.

</details>

---

## 7.5 MaxOut

### 7.5.1 The maxout unit

A maxout unit takes the **max over $k$ affine functions** of its input:
$$h=\max_{j=1..k}\big(\mathbf w_j^\top\mathbf x+b_j\big).$$
- ReLU is maxout with pieces $(\mathbf w^\top\mathbf x+b)$ and $0$; Leaky ReLU is pieces $(\mathbf w^\top\mathbf x+b)$ and $0.01(\mathbf w^\top\mathbf x+b)$. So maxout **generalises** them, and with enough pieces can approximate any convex function.
- No saturation, no dead units (some piece is always the max and passes gradient).
- Cost: $k$ times the parameters ($k=2$ doubles them).

<div class="fig" role="img" aria-label="Maxout">
<svg viewBox="0 0 700 190" width="700" style="font-family:var(--font)" aria-hidden="true">
<line x1="46" y1="156" x2="306" y2="156" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="112.7" x2="306" y2="112.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="69.3" x2="306" y2="69.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="26" x2="306" y2="26" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="26" x2="46" y2="156" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="176" y1="26" x2="176" y2="156" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="306" y1="26" x2="306" y2="156" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="26" x2="46" y2="156" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="46" y1="156" x2="306" y2="156" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="46" y="169" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">-3</text>
<text x="176" y="169" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="306" y="169" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">3</text>
<text x="40" y="159.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">-2</text>
<text x="40" y="116.2" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="40" y="72.8" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">2</text>
<text x="40" y="29.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">4</text>
<text x="176" y="14" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">maxout: max of k = 3 affine pieces</text>
<polyline points="46,45.5 50.3,48.1 54.7,50.7 59,53.3 63.3,55.9 67.7,58.5 72,61.1 76.3,63.7 80.7,66.3 85,68.9 89.3,71.5 93.7,74.1 98,76.7 102.3,79.3 106.7,81.9 111,84.5 115.3,87.1 119.7,89.7 124,92.3 128.3,94.9 132.7,97.5 137,100.1 141.3,102.7 145.7,105.3 150,107.9 154.3,110.5 158.7,113.1 163,115.7 167.3,118.3 171.7,120.9 176,123.5 180.3,126.1 184.7,128.7 189,131.3 193.3,133.9 197.7,136.5 202,139.1 206.3,141.7 210.7,144.3 215,146.9 219.3,149.5 223.7,152.1 228,154.7" fill="none" style="stroke:var(--blue-ink);stroke-width:1.6;stroke-linejoin:round;stroke-linecap:round;stroke-dasharray:5 3;opacity:0.9"/>
<polyline points="46,125.7 50.3,125.2 54.7,124.8 59,124.4 63.3,123.9 67.7,123.5 72,123.1 76.3,122.6 80.7,122.2 85,121.8 89.3,121.3 93.7,120.9 98,120.5 102.3,120 106.7,119.6 111,119.2 115.3,118.7 119.7,118.3 124,117.9 128.3,117.4 132.7,117 137,116.6 141.3,116.1 145.7,115.7 150,115.3 154.3,114.8 158.7,114.4 163,114 167.3,113.5 171.7,113.1 176,112.7 180.3,112.2 184.7,111.8 189,111.4 193.3,110.9 197.7,110.5 202,110.1 206.3,109.6 210.7,109.2 215,108.8 219.3,108.3 223.7,107.9 228,107.5 232.3,107 236.7,106.6 241,106.2 245.3,105.7 249.7,105.3 254,104.9 258.3,104.4 262.7,104 267,103.6 271.3,103.1 275.7,102.7 280,102.3 284.3,101.8 288.7,101.4 293,101 297.3,100.5 301.7,100.1 306,99.7" fill="none" style="stroke:var(--yellow-ink);stroke-width:1.6;stroke-linejoin:round;stroke-linecap:round;stroke-dasharray:5 3;opacity:0.9"/>
<polyline points="124,154.7 128.3,152.1 132.7,149.5 137,146.9 141.3,144.3 145.7,141.7 150,139.1 154.3,136.5 158.7,133.9 163,131.3 167.3,128.7 171.7,126.1 176,123.5 180.3,120.9 184.7,118.3 189,115.7 193.3,113.1 197.7,110.5 202,107.9 206.3,105.3 210.7,102.7 215,100.1 219.3,97.5 223.7,94.9 228,92.3 232.3,89.7 236.7,87.1 241,84.5 245.3,81.9 249.7,79.3 254,76.7 258.3,74.1 262.7,71.5 267,68.9 271.3,66.3 275.7,63.7 280,61.1 284.3,58.5 288.7,55.9 293,53.3 297.3,50.7 301.7,48.1 306,45.5" fill="none" style="stroke:var(--red-ink);stroke-width:1.6;stroke-linejoin:round;stroke-linecap:round;stroke-dasharray:5 3;opacity:0.9"/>
<polyline points="46,45.5 47.3,46.3 48.6,47.1 49.9,47.8 51.2,48.6 52.5,49.4 53.8,50.2 55.1,51 56.4,51.7 57.7,52.5 59,53.3 60.3,54.1 61.6,54.9 62.9,55.6 64.2,56.4 65.5,57.2 66.8,58 68.1,58.8 69.4,59.5 70.7,60.3 72,61.1 73.3,61.9 74.6,62.7 75.9,63.4 77.2,64.2 78.5,65 79.8,65.8 81.1,66.6 82.4,67.3 83.7,68.1 85,68.9 86.3,69.7 87.6,70.5 88.9,71.2 90.2,72 91.5,72.8 92.8,73.6 94.1,74.4 95.4,75.1 96.7,75.9 98,76.7 99.3,77.5 100.6,78.3 101.9,79 103.2,79.8 104.5,80.6 105.8,81.4 107.1,82.2 108.4,82.9 109.7,83.7 111,84.5 112.3,85.3 113.6,86.1 114.9,86.8 116.2,87.6 117.5,88.4 118.8,89.2 120.1,90 121.4,90.7 122.7,91.5 124,92.3 125.3,93.1 126.6,93.9 127.9,94.6 129.2,95.4 130.5,96.2 131.8,97 133.1,97.8 134.4,98.5 135.7,99.3 137,100.1 138.3,100.9 139.6,101.7 140.9,102.4 142.2,103.2 143.5,104 144.8,104.8 146.1,105.6 147.4,106.3 148.7,107.1 150,107.9 151.3,108.7 152.6,109.5 153.9,110.2 155.2,111 156.5,111.8 157.8,112.6 159.1,113.4 160.4,114.1 161.7,114.1 163,114 164.3,113.8 165.6,113.7 166.9,113.6 168.2,113.4 169.5,113.3 170.8,113.2 172.1,113.1 173.4,112.9 174.7,112.8 176,112.7 177.3,112.5 178.6,112.4 179.9,112.3 181.2,112.1 182.5,112 183.8,111.9 185.1,111.8 186.4,111.6 187.7,111.5 189,111.4 190.3,111.2 191.6,111.1 192.9,111 194.2,110.8 195.5,110.7 196.8,110.6 198.1,110.2 199.4,109.5 200.7,108.7 202,107.9 203.3,107.1 204.6,106.3 205.9,105.6 207.2,104.8 208.5,104 209.8,103.2 211.1,102.4 212.4,101.7 213.7,100.9 215,100.1 216.3,99.3 217.6,98.5 218.9,97.8 220.2,97 221.5,96.2 222.8,95.4 224.1,94.6 225.4,93.9 226.7,93.1 228,92.3 229.3,91.5 230.6,90.7 231.9,90 233.2,89.2 234.5,88.4 235.8,87.6 237.1,86.8 238.4,86.1 239.7,85.3 241,84.5 242.3,83.7 243.6,82.9 244.9,82.2 246.2,81.4 247.5,80.6 248.8,79.8 250.1,79 251.4,78.3 252.7,77.5 254,76.7 255.3,75.9 256.6,75.1 257.9,74.4 259.2,73.6 260.5,72.8 261.8,72 263.1,71.2 264.4,70.5 265.7,69.7 267,68.9 268.3,68.1 269.6,67.3 270.9,66.6 272.2,65.8 273.5,65 274.8,64.2 276.1,63.4 277.4,62.7 278.7,61.9 280,61.1 281.3,60.3 282.6,59.5 283.9,58.8 285.2,58 286.5,57.2 287.8,56.4 289.1,55.6 290.4,54.9 291.7,54.1 293,53.3 294.3,52.5 295.6,51.7 296.9,51 298.2,50.2 299.5,49.4 300.8,48.6 302.1,47.8 303.4,47.1 304.7,46.3 306,45.5" fill="none" style="stroke:var(--fg);stroke-width:3;stroke-linejoin:round;stroke-linecap:round"/>
<text x="301.7" y="41.2" text-anchor="end" style="fill:var(--fg);font-size:10.5px;font-weight:700">convex, no dead zone</text>
<line x1="420" y1="156" x2="670" y2="156" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="420" y1="123.5" x2="670" y2="123.5" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="420" y1="91" x2="670" y2="91" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="420" y1="58.5" x2="670" y2="58.5" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="420" y1="26" x2="670" y2="26" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="420" y1="26" x2="420" y2="156" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="545" y1="26" x2="545" y2="156" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="670" y1="26" x2="670" y2="156" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="420" y1="26" x2="420" y2="156" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="420" y1="156" x2="670" y2="156" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="420" y="169" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">-3</text>
<text x="545" y="169" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="670" y="169" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">3</text>
<text x="414" y="159.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">-1</text>
<text x="414" y="127" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="414" y="94.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">1</text>
<text x="414" y="62" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">2</text>
<text x="414" y="29.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">3</text>
<text x="545" y="14" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">ReLU and Leaky ReLU are special cases</text>
<polyline points="420,133.3 426.3,132.8 432.5,132.3 438.8,131.8 445,131.3 451.3,130.8 457.5,130.3 463.8,129.8 470,129.4 476.3,128.9 482.5,128.4 488.8,127.9 495,127.4 501.3,126.9 507.5,126.4 513.8,125.9 520,125.5 526.3,125 532.5,124.5 538.8,124 545,123.5 551.3,123 557.5,122.5 563.8,122 570,121.6 576.3,121.1 582.5,120.6 588.8,120.1 595,119.6 601.3,119.1 607.5,118.6 613.8,118.1 620,117.7 626.3,117.2 632.5,116.7 638.8,116.2 645,115.7 651.3,115.2 657.5,114.7 663.8,114.2 670,113.8" fill="none" style="stroke:var(--line-strong);stroke-width:1.2;stroke-linejoin:round;stroke-linecap:round;stroke-dasharray:5 3"/>
<polyline points="507.5,152.8 513.8,147.9 520,143 526.3,138.1 532.5,133.3 538.8,128.4 545,123.5 551.3,118.6 557.5,113.8 563.8,108.9 570,104 576.3,99.1 582.5,94.3 588.8,89.4 595,84.5 601.3,79.6 607.5,74.8 613.8,69.9 620,65 626.3,60.1 632.5,55.3 638.8,50.4 645,45.5 651.3,40.6 657.5,35.8 663.8,30.9 670,26" fill="none" style="stroke:var(--line-strong);stroke-width:1.2;stroke-linejoin:round;stroke-linecap:round;stroke-dasharray:5 3"/>
<polyline points="420,133.3 422.5,133.1 425,132.9 427.5,132.7 430,132.5 432.5,132.3 435,132.1 437.5,131.9 440,131.7 442.5,131.5 445,131.3 447.5,131.1 450,130.9 452.5,130.7 455,130.5 457.5,130.3 460,130.1 462.5,129.9 465,129.7 467.5,129.5 470,129.4 472.5,129.2 475,129 477.5,128.8 480,128.6 482.5,128.4 485,128.2 487.5,128 490,127.8 492.5,127.6 495,127.4 497.5,127.2 500,127 502.5,126.8 505,126.6 507.5,126.4 510,126.2 512.5,126 515,125.8 517.5,125.6 520,125.5 522.5,125.3 525,125.1 527.5,124.9 530,124.7 532.5,124.5 535,124.3 537.5,124.1 540,123.9 542.5,123.7 545,123.5 547.5,121.6 550,119.6 552.5,117.7 555,115.7 557.5,113.8 560,111.8 562.5,109.9 565,107.9 567.5,106 570,104 572.5,102.1 575,100.1 577.5,98.2 580,96.2 582.5,94.3 585,92.3 587.5,90.4 590,88.4 592.5,86.5 595,84.5 597.5,82.6 600,80.6 602.5,78.7 605,76.7 607.5,74.8 610,72.8 612.5,70.9 615,68.9 617.5,66.9 620,65 622.5,63 625,61.1 627.5,59.1 630,57.2 632.5,55.3 635,53.3 637.5,51.4 640,49.4 642.5,47.5 645,45.5 647.5,43.6 650,41.6 652.5,39.6 655,37.7 657.5,35.8 660,33.8 662.5,31.8 665,29.9 667.5,27.9 670,26" fill="none" style="stroke:var(--blue-ink);stroke-width:2.8;stroke-linejoin:round;stroke-linecap:round;stroke-dasharray:6 3"/>
<polyline points="420,123.5 422.5,123.5 425,123.5 427.5,123.5 430,123.5 432.5,123.5 435,123.5 437.5,123.5 440,123.5 442.5,123.5 445,123.5 447.5,123.5 450,123.5 452.5,123.5 455,123.5 457.5,123.5 460,123.5 462.5,123.5 465,123.5 467.5,123.5 470,123.5 472.5,123.5 475,123.5 477.5,123.5 480,123.5 482.5,123.5 485,123.5 487.5,123.5 490,123.5 492.5,123.5 495,123.5 497.5,123.5 500,123.5 502.5,123.5 505,123.5 507.5,123.5 510,123.5 512.5,123.5 515,123.5 517.5,123.5 520,123.5 522.5,123.5 525,123.5 527.5,123.5 530,123.5 532.5,123.5 535,123.5 537.5,123.5 540,123.5 542.5,123.5 545,123.5 547.5,121.6 550,119.6 552.5,117.7 555,115.7 557.5,113.8 560,111.8 562.5,109.9 565,107.9 567.5,106 570,104 572.5,102.1 575,100.1 577.5,98.2 580,96.2 582.5,94.3 585,92.3 587.5,90.4 590,88.4 592.5,86.5 595,84.5 597.5,82.6 600,80.6 602.5,78.7 605,76.7 607.5,74.8 610,72.8 612.5,70.9 615,68.9 617.5,66.9 620,65 622.5,63 625,61.1 627.5,59.1 630,57.2 632.5,55.3 635,53.3 637.5,51.4 640,49.4 642.5,47.5 645,45.5 647.5,43.6 650,41.6 652.5,39.6 655,37.7 657.5,35.8 660,33.8 662.5,31.8 665,29.9 667.5,27.9 670,26" fill="none" style="stroke:var(--green-ink);stroke-width:2.8;stroke-linejoin:round;stroke-linecap:round"/>
<text x="540.8" y="45.5" text-anchor="end" style="fill:var(--green-ink);font-size:10.5px;font-weight:700">ReLU = max(0, x)</text>
<text x="540.8" y="61.8" text-anchor="end" style="fill:var(--blue-ink);font-size:10.5px;font-weight:700">Leaky = max(0.1x, x)</text>
</svg>
<p class="fig-cap">A maxout unit takes the largest of k linear pieces, so it can model any convex shape. ReLU is the two-piece case (0 and x). Gradient flows only through the winning piece.</p>
</div>
- **Gradient flows only through the winning piece**; the losing pieces get 0 for that example.

**[Exam] End-term (ReLU vs maxout).** 2 inputs, 2 hidden units, linear output with weights $(1,1)$, all biases 0, $\mathbf x=(1,2)$.

| Line | Scenario A: ReLU, $W=\begin{bmatrix}1&-2\\-1&1\end{bmatrix}$ | Result |
|---|---|---|
| 1 | $W\mathbf x=(1-4,\ -1+2)$ | $(-3,\ 1)$ |
| 2 | ReLU | $(0,\ 1)$ |
| 3 | $\hat y_A=0+1$ | **1** |
| 4 | $\nabla_{w_{11}}\mathcal L$: unit 1 has $a=-3<0$, so ReLU$'=0$ | **0** |

| Line | Scenario B: maxout, unit 1 pieces $G^{(1)}=\begin{bmatrix}1&-2\\-1&1\end{bmatrix}$, unit 2 pieces $G^{(2)}=\begin{bmatrix}-1&2\\1&-1\end{bmatrix}$ | Result |
|---|---|---|
| 5 | unit 1: $\max(1-4,\ -1+2)=\max(-3,1)$ | 1 |
| 6 | unit 2: $\max(-1+4,\ 1-2)=\max(3,-1)$ | 3 |
| 7 | $\hat y_B=1+3$ | **4** |
| 8 | does maxout unit 1 get a gradient? | **Yes**: through its winning piece $(-1,1)$, even though it sees the same pre-activations that killed ReLU unit 1 |

### 7.5.2 Counting parameters

A maxout unit with $k$ pieces owns $k$ full weight vectors and $k$ biases. A layer with $n_{\text{in}}$ inputs and $n_{\text{out}}$ maxout units has
$$k\,(n_{\text{in}}\,n_{\text{out}}+n_{\text{out}})\ \text{parameters}.$$

| Layer $100\to50$ | Parameters | Calculation |
|---|---|---|
| ReLU | 5,050 | $100\times50+50$ |
| maxout, $k=2$ | 10,100 | $2\times5050$ |
| maxout, $k=3$ | 15,150 | $3\times5050$ |

Another view: a ReLU layer with 100 units also has $10{,}100$ parameters ($100\times100+100$), but then the *next* layer needs 100 inputs. The maxout layer with 50 units and $k=2$ has the same cost and feeds only 50 numbers on, so the following layer is half the size. For $784\to100$: ReLU $78{,}500$, maxout $k=3$ $235{,}500$.

### 7.5.3 Maxout approximates any convex function

Each piece is a hyperplane, the max of hyperplanes is **convex** and piecewise linear, and finer pieces fit a convex curve more closely. Tangents of a convex function lie *below* it, so a maxout of tangents under-approximates it.

<div class="fig" role="img" aria-label="Maxout with k = 2, 3 and 5 linear pieces approximating x squared">
<svg viewBox="0 0 700 270" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="135.5" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">k = 2: max gap 1.00</text>
<line x1="48" y1="186.7" x2="223" y2="186.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="48" y1="160" x2="223" y2="160" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="48" y1="133.3" x2="223" y2="133.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="48" y1="106.7" x2="223" y2="106.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="48" y1="80" x2="223" y2="80" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="48" y1="53.3" x2="223" y2="53.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="48" y1="40" x2="48" y2="200" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="91.8" y1="40" x2="91.8" y2="200" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="135.5" y1="40" x2="135.5" y2="200" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="179.2" y1="40" x2="179.2" y2="200" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="223" y1="40" x2="223" y2="200" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="48" y1="160" x2="223" y2="160" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="48" y1="200" x2="223" y2="200" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="48" y1="40" x2="48" y2="200" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="48" y="215" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">-2</text>
<text x="91.8" y="215" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">-1</text>
<text x="135.5" y="215" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="179.2" y="215" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="223" y="215" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="41" y="190.7" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">-1</text>
<text x="41" y="164" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="41" y="137.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="41" y="110.7" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="41" y="84" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">3</text>
<text x="41" y="57.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">4</text>
<text x="135.5" y="231" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">x</text>
<polyline points="48,80 146.4,200" fill="none" opacity="0.9" style="stroke:var(--yellow-ink);stroke-width:1.3;stroke-linejoin:round"/>
<polyline points="124.6,200 223,80" fill="none" opacity="0.9" style="stroke:var(--yellow-ink);stroke-width:1.3;stroke-linejoin:round"/>
<polyline points="48,53.3 48.4,54.4 48.9,55.5 49.3,56.5 49.8,57.6 50.2,58.6 50.6,59.6 51.1,60.7 51.5,61.7 51.9,62.7 52.4,63.7 52.8,64.7 53.3,65.7 53.7,66.7 54.1,67.7 54.6,68.7 55,69.7 55.4,70.7 55.9,71.7 56.3,72.6 56.8,73.6 57.2,74.6 57.6,75.5 58.1,76.5 58.5,77.4 58.9,78.3 59.4,79.3 59.8,80.2 60.2,81.1 60.7,82 61.1,82.9 61.6,83.8 62,84.7 62.4,85.6 62.9,86.5 63.3,87.4 63.7,88.3 64.2,89.1 64.6,90 65.1,90.9 65.5,91.7 65.9,92.6 66.4,93.4 66.8,94.3 67.2,95.1 67.7,95.9 68.1,96.8 68.6,97.6 69,98.4 69.4,99.2 69.9,100 70.3,100.8 70.8,101.6 71.2,102.4 71.6,103.2 72.1,103.9 72.5,104.7 72.9,105.5 73.4,106.2 73.8,107 74.2,107.7 74.7,108.5 75.1,109.2 75.6,109.9 76,110.7 76.4,111.4 76.9,112.1 77.3,112.8 77.8,113.5 78.2,114.2 78.6,114.9 79.1,115.6 79.5,116.3 79.9,117 80.4,117.7 80.8,118.3 81.2,119 81.7,119.7 82.1,120.3 82.6,121 83,121.6 83.4,122.2 83.9,122.9 84.3,123.5 84.8,124.1 85.2,124.7 85.6,125.3 86.1,125.9 86.5,126.5 86.9,127.1 87.4,127.7 87.8,128.3 88.2,128.9 88.7,129.5 89.1,130 89.6,130.6 90,131.2 90.4,131.7 90.9,132.3 91.3,132.8 91.8,133.3 92.2,133.9 92.6,134.4 93.1,134.9 93.5,135.4 93.9,135.9 94.4,136.4 94.8,136.9 95.2,137.4 95.7,137.9 96.1,138.4 96.6,138.9 97,139.3 97.4,139.8 97.9,140.3 98.3,140.7 98.8,141.2 99.2,141.6 99.6,142.1 100.1,142.5 100.5,142.9 100.9,143.4 101.4,143.8 101.8,144.2 102.2,144.6 102.7,145 103.1,145.4 103.6,145.8 104,146.2 104.4,146.6 104.9,146.9 105.3,147.3 105.8,147.7 106.2,148 106.6,148.4 107.1,148.7 107.5,149.1 107.9,149.4 108.4,149.7 108.8,150.1 109.2,150.4 109.7,150.7 110.1,151 110.6,151.3 111,151.6 111.4,151.9 111.9,152.2 112.3,152.5 112.8,152.8 113.2,153.1 113.6,153.3 114.1,153.6 114.5,153.9 114.9,154.1 115.4,154.4 115.8,154.6 116.2,154.8 116.7,155.1 117.1,155.3 117.6,155.5 118,155.7 118.4,155.9 118.9,156.1 119.3,156.3 119.8,156.5 120.2,156.7 120.6,156.9 121.1,157.1 121.5,157.3 121.9,157.4 122.4,157.6 122.8,157.8 123.2,157.9 123.7,158.1 124.1,158.2 124.6,158.3 125,158.5 125.4,158.6 125.9,158.7 126.3,158.8 126.8,158.9 127.2,159 127.6,159.1 128.1,159.2 128.5,159.3 128.9,159.4 129.4,159.5 129.8,159.5 130.2,159.6 130.7,159.7 131.1,159.7 131.6,159.8 132,159.8 132.4,159.9 132.9,159.9 133.3,159.9 133.8,160 134.2,160 134.6,160 135.1,160 135.5,160 135.9,160 136.4,160 136.8,160 137.2,160 137.7,159.9 138.1,159.9 138.6,159.9 139,159.8 139.4,159.8 139.9,159.7 140.3,159.7 140.8,159.6 141.2,159.5 141.6,159.5 142.1,159.4 142.5,159.3 142.9,159.2 143.4,159.1 143.8,159 144.2,158.9 144.7,158.8 145.1,158.7 145.6,158.6 146,158.5 146.4,158.3 146.9,158.2 147.3,158.1 147.8,157.9 148.2,157.8 148.6,157.6 149.1,157.4 149.5,157.3 149.9,157.1 150.4,156.9 150.8,156.7 151.2,156.5 151.7,156.3 152.1,156.1 152.6,155.9 153,155.7 153.4,155.5 153.9,155.3 154.3,155.1 154.8,154.8 155.2,154.6 155.6,154.4 156.1,154.1 156.5,153.9 156.9,153.6 157.4,153.3 157.8,153.1 158.2,152.8 158.7,152.5 159.1,152.2 159.6,151.9 160,151.6 160.4,151.3 160.9,151 161.3,150.7 161.8,150.4 162.2,150.1 162.6,149.7 163.1,149.4 163.5,149.1 163.9,148.7 164.4,148.4 164.8,148 165.2,147.7 165.7,147.3 166.1,146.9 166.6,146.6 167,146.2 167.4,145.8 167.9,145.4 168.3,145 168.8,144.6 169.2,144.2 169.6,143.8 170.1,143.4 170.5,142.9 170.9,142.5 171.4,142.1 171.8,141.6 172.2,141.2 172.7,140.7 173.1,140.3 173.6,139.8 174,139.3 174.4,138.9 174.9,138.4 175.3,137.9 175.8,137.4 176.2,136.9 176.6,136.4 177.1,135.9 177.5,135.4 177.9,134.9 178.4,134.4 178.8,133.9 179.2,133.3 179.7,132.8 180.1,132.3 180.6,131.7 181,131.2 181.4,130.6 181.9,130 182.3,129.5 182.8,128.9 183.2,128.3 183.6,127.7 184.1,127.1 184.5,126.5 184.9,125.9 185.4,125.3 185.8,124.7 186.2,124.1 186.7,123.5 187.1,122.9 187.6,122.2 188,121.6 188.4,121 188.9,120.3 189.3,119.7 189.8,119 190.2,118.3 190.6,117.7 191.1,117 191.5,116.3 191.9,115.6 192.4,114.9 192.8,114.2 193.2,113.5 193.7,112.8 194.1,112.1 194.6,111.4 195,110.7 195.4,109.9 195.9,109.2 196.3,108.5 196.8,107.7 197.2,107 197.6,106.2 198.1,105.5 198.5,104.7 198.9,103.9 199.4,103.2 199.8,102.4 200.2,101.6 200.7,100.8 201.1,100 201.6,99.2 202,98.4 202.4,97.6 202.9,96.8 203.3,95.9 203.8,95.1 204.2,94.3 204.6,93.4 205.1,92.6 205.5,91.7 205.9,90.9 206.4,90 206.8,89.1 207.2,88.3 207.7,87.4 208.1,86.5 208.6,85.6 209,84.7 209.4,83.8 209.9,82.9 210.3,82 210.8,81.1 211.2,80.2 211.6,79.3 212.1,78.3 212.5,77.4 212.9,76.5 213.4,75.5 213.8,74.6 214.2,73.6 214.7,72.6 215.1,71.7 215.6,70.7 216,69.7 216.4,68.7 216.9,67.7 217.3,66.7 217.8,65.7 218.2,64.7 218.6,63.7 219.1,62.7 219.5,61.7 219.9,60.7 220.4,59.6 220.8,58.6 221.2,57.6 221.7,56.5 222.1,55.5 222.6,54.4 223,53.3" fill="none" style="stroke:var(--fg-2);stroke-width:1.8;stroke-linejoin:round;stroke-dasharray:5 4"/>
<polyline points="48,80 48.4,80.5 48.9,81.1 49.3,81.6 49.8,82.1 50.2,82.7 50.6,83.2 51.1,83.7 51.5,84.3 51.9,84.8 52.4,85.3 52.8,85.9 53.3,86.4 53.7,86.9 54.1,87.5 54.6,88 55,88.5 55.4,89.1 55.9,89.6 56.3,90.1 56.8,90.7 57.2,91.2 57.6,91.7 58.1,92.3 58.5,92.8 58.9,93.3 59.4,93.9 59.8,94.4 60.2,94.9 60.7,95.5 61.1,96 61.6,96.5 62,97.1 62.4,97.6 62.9,98.1 63.3,98.7 63.7,99.2 64.2,99.7 64.6,100.3 65.1,100.8 65.5,101.3 65.9,101.9 66.4,102.4 66.8,102.9 67.2,103.5 67.7,104 68.1,104.5 68.6,105.1 69,105.6 69.4,106.1 69.9,106.7 70.3,107.2 70.8,107.7 71.2,108.3 71.6,108.8 72.1,109.3 72.5,109.9 72.9,110.4 73.4,110.9 73.8,111.5 74.2,112 74.7,112.5 75.1,113.1 75.6,113.6 76,114.1 76.4,114.7 76.9,115.2 77.3,115.7 77.8,116.3 78.2,116.8 78.6,117.3 79.1,117.9 79.5,118.4 79.9,118.9 80.4,119.5 80.8,120 81.2,120.5 81.7,121.1 82.1,121.6 82.6,122.1 83,122.7 83.4,123.2 83.9,123.7 84.3,124.3 84.8,124.8 85.2,125.3 85.6,125.9 86.1,126.4 86.5,126.9 86.9,127.5 87.4,128 87.8,128.5 88.2,129.1 88.7,129.6 89.1,130.1 89.6,130.7 90,131.2 90.4,131.7 90.9,132.3 91.3,132.8 91.8,133.3 92.2,133.9 92.6,134.4 93.1,134.9 93.5,135.5 93.9,136 94.4,136.5 94.8,137.1 95.2,137.6 95.7,138.1 96.1,138.7 96.6,139.2 97,139.7 97.4,140.3 97.9,140.8 98.3,141.3 98.8,141.9 99.2,142.4 99.6,142.9 100.1,143.5 100.5,144 100.9,144.5 101.4,145.1 101.8,145.6 102.2,146.1 102.7,146.7 103.1,147.2 103.6,147.7 104,148.3 104.4,148.8 104.9,149.3 105.3,149.9 105.8,150.4 106.2,150.9 106.6,151.5 107.1,152 107.5,152.5 107.9,153.1 108.4,153.6 108.8,154.1 109.2,154.7 109.7,155.2 110.1,155.7 110.6,156.3 111,156.8 111.4,157.3 111.9,157.9 112.3,158.4 112.8,158.9 113.2,159.5 113.6,160 114.1,160.5 114.5,161.1 114.9,161.6 115.4,162.1 115.8,162.7 116.2,163.2 116.7,163.7 117.1,164.3 117.6,164.8 118,165.3 118.4,165.9 118.9,166.4 119.3,166.9 119.8,167.5 120.2,168 120.6,168.5 121.1,169.1 121.5,169.6 121.9,170.1 122.4,170.7 122.8,171.2 123.2,171.7 123.7,172.3 124.1,172.8 124.6,173.3 125,173.9 125.4,174.4 125.9,174.9 126.3,175.5 126.8,176 127.2,176.5 127.6,177.1 128.1,177.6 128.5,178.1 128.9,178.7 129.4,179.2 129.8,179.7 130.2,180.3 130.7,180.8 131.1,181.3 131.6,181.9 132,182.4 132.4,182.9 132.9,183.5 133.3,184 133.8,184.5 134.2,185.1 134.6,185.6 135.1,186.1 135.5,186.7 135.9,186.1 136.4,185.6 136.8,185.1 137.2,184.5 137.7,184 138.1,183.5 138.6,182.9 139,182.4 139.4,181.9 139.9,181.3 140.3,180.8 140.8,180.3 141.2,179.7 141.6,179.2 142.1,178.7 142.5,178.1 142.9,177.6 143.4,177.1 143.8,176.5 144.2,176 144.7,175.5 145.1,174.9 145.6,174.4 146,173.9 146.4,173.3 146.9,172.8 147.3,172.3 147.8,171.7 148.2,171.2 148.6,170.7 149.1,170.1 149.5,169.6 149.9,169.1 150.4,168.5 150.8,168 151.2,167.5 151.7,166.9 152.1,166.4 152.6,165.9 153,165.3 153.4,164.8 153.9,164.3 154.3,163.7 154.8,163.2 155.2,162.7 155.6,162.1 156.1,161.6 156.5,161.1 156.9,160.5 157.4,160 157.8,159.5 158.2,158.9 158.7,158.4 159.1,157.9 159.6,157.3 160,156.8 160.4,156.3 160.9,155.7 161.3,155.2 161.8,154.7 162.2,154.1 162.6,153.6 163.1,153.1 163.5,152.5 163.9,152 164.4,151.5 164.8,150.9 165.2,150.4 165.7,149.9 166.1,149.3 166.6,148.8 167,148.3 167.4,147.7 167.9,147.2 168.3,146.7 168.8,146.1 169.2,145.6 169.6,145.1 170.1,144.5 170.5,144 170.9,143.5 171.4,142.9 171.8,142.4 172.2,141.9 172.7,141.3 173.1,140.8 173.6,140.3 174,139.7 174.4,139.2 174.9,138.7 175.3,138.1 175.8,137.6 176.2,137.1 176.6,136.5 177.1,136 177.5,135.5 177.9,134.9 178.4,134.4 178.8,133.9 179.2,133.3 179.7,132.8 180.1,132.3 180.6,131.7 181,131.2 181.4,130.7 181.9,130.1 182.3,129.6 182.8,129.1 183.2,128.5 183.6,128 184.1,127.5 184.5,126.9 184.9,126.4 185.4,125.9 185.8,125.3 186.2,124.8 186.7,124.3 187.1,123.7 187.6,123.2 188,122.7 188.4,122.1 188.9,121.6 189.3,121.1 189.8,120.5 190.2,120 190.6,119.5 191.1,118.9 191.5,118.4 191.9,117.9 192.4,117.3 192.8,116.8 193.2,116.3 193.7,115.7 194.1,115.2 194.6,114.7 195,114.1 195.4,113.6 195.9,113.1 196.3,112.5 196.8,112 197.2,111.5 197.6,110.9 198.1,110.4 198.5,109.9 198.9,109.3 199.4,108.8 199.8,108.3 200.2,107.7 200.7,107.2 201.1,106.7 201.6,106.1 202,105.6 202.4,105.1 202.9,104.5 203.3,104 203.8,103.5 204.2,102.9 204.6,102.4 205.1,101.9 205.5,101.3 205.9,100.8 206.4,100.3 206.8,99.7 207.2,99.2 207.7,98.7 208.1,98.1 208.6,97.6 209,97.1 209.4,96.5 209.9,96 210.3,95.5 210.8,94.9 211.2,94.4 211.6,93.9 212.1,93.3 212.5,92.8 212.9,92.3 213.4,91.7 213.8,91.2 214.2,90.7 214.7,90.1 215.1,89.6 215.6,89.1 216,88.5 216.4,88 216.9,87.5 217.3,86.9 217.8,86.4 218.2,85.9 218.6,85.3 219.1,84.8 219.5,84.3 219.9,83.7 220.4,83.2 220.8,82.7 221.2,82.1 221.7,81.6 222.1,81.1 222.6,80.5 223,80" fill="none" style="stroke:var(--blue-ink);stroke-width:3;stroke-linejoin:round"/>
<circle cx="91.8" cy="133.3" r="3" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="179.2" cy="133.3" r="3" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<text x="360.5" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">k = 3: max gap 0.44</text>
<line x1="273" y1="186.7" x2="448" y2="186.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="273" y1="160" x2="448" y2="160" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="273" y1="133.3" x2="448" y2="133.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="273" y1="106.7" x2="448" y2="106.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="273" y1="80" x2="448" y2="80" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="273" y1="53.3" x2="448" y2="53.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="273" y1="40" x2="273" y2="200" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="316.8" y1="40" x2="316.8" y2="200" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="360.5" y1="40" x2="360.5" y2="200" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="404.2" y1="40" x2="404.2" y2="200" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="448" y1="40" x2="448" y2="200" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="273" y1="160" x2="448" y2="160" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="273" y1="200" x2="448" y2="200" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="273" y1="40" x2="273" y2="200" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="273" y="215" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">-2</text>
<text x="316.8" y="215" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">-1</text>
<text x="360.5" y="215" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="404.2" y="215" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="448" y="215" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="266" y="190.7" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">-1</text>
<text x="266" y="164" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="266" y="137.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="266" y="110.7" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="266" y="84" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">3</text>
<text x="266" y="57.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">4</text>
<text x="360.5" y="231" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">x</text>
<polyline points="273,65.2 355.9,200" fill="none" opacity="0.9" style="stroke:var(--yellow-ink);stroke-width:1.3;stroke-linejoin:round"/>
<polyline points="273,160 448,160" fill="none" opacity="0.9" style="stroke:var(--yellow-ink);stroke-width:1.3;stroke-linejoin:round"/>
<polyline points="365.1,200 448,65.2" fill="none" opacity="0.9" style="stroke:var(--yellow-ink);stroke-width:1.3;stroke-linejoin:round"/>
<polyline points="273,53.3 273.4,54.4 273.9,55.5 274.3,56.5 274.8,57.6 275.2,58.6 275.6,59.6 276.1,60.7 276.5,61.7 276.9,62.7 277.4,63.7 277.8,64.7 278.2,65.7 278.7,66.7 279.1,67.7 279.6,68.7 280,69.7 280.4,70.7 280.9,71.7 281.3,72.6 281.8,73.6 282.2,74.6 282.6,75.5 283.1,76.5 283.5,77.4 283.9,78.3 284.4,79.3 284.8,80.2 285.2,81.1 285.7,82 286.1,82.9 286.6,83.8 287,84.7 287.4,85.6 287.9,86.5 288.3,87.4 288.8,88.3 289.2,89.1 289.6,90 290.1,90.9 290.5,91.7 290.9,92.6 291.4,93.4 291.8,94.3 292.2,95.1 292.7,95.9 293.1,96.8 293.6,97.6 294,98.4 294.4,99.2 294.9,100 295.3,100.8 295.8,101.6 296.2,102.4 296.6,103.2 297.1,103.9 297.5,104.7 297.9,105.5 298.4,106.2 298.8,107 299.2,107.7 299.7,108.5 300.1,109.2 300.6,109.9 301,110.7 301.4,111.4 301.9,112.1 302.3,112.8 302.8,113.5 303.2,114.2 303.6,114.9 304.1,115.6 304.5,116.3 304.9,117 305.4,117.7 305.8,118.3 306.2,119 306.7,119.7 307.1,120.3 307.6,121 308,121.6 308.4,122.2 308.9,122.9 309.3,123.5 309.8,124.1 310.2,124.7 310.6,125.3 311.1,125.9 311.5,126.5 311.9,127.1 312.4,127.7 312.8,128.3 313.2,128.9 313.7,129.5 314.1,130 314.6,130.6 315,131.2 315.4,131.7 315.9,132.3 316.3,132.8 316.8,133.3 317.2,133.9 317.6,134.4 318.1,134.9 318.5,135.4 318.9,135.9 319.4,136.4 319.8,136.9 320.2,137.4 320.7,137.9 321.1,138.4 321.6,138.9 322,139.3 322.4,139.8 322.9,140.3 323.3,140.7 323.8,141.2 324.2,141.6 324.6,142.1 325.1,142.5 325.5,142.9 325.9,143.4 326.4,143.8 326.8,144.2 327.2,144.6 327.7,145 328.1,145.4 328.6,145.8 329,146.2 329.4,146.6 329.9,146.9 330.3,147.3 330.8,147.7 331.2,148 331.6,148.4 332.1,148.7 332.5,149.1 332.9,149.4 333.4,149.7 333.8,150.1 334.2,150.4 334.7,150.7 335.1,151 335.6,151.3 336,151.6 336.4,151.9 336.9,152.2 337.3,152.5 337.8,152.8 338.2,153.1 338.6,153.3 339.1,153.6 339.5,153.9 339.9,154.1 340.4,154.4 340.8,154.6 341.2,154.8 341.7,155.1 342.1,155.3 342.6,155.5 343,155.7 343.4,155.9 343.9,156.1 344.3,156.3 344.8,156.5 345.2,156.7 345.6,156.9 346.1,157.1 346.5,157.3 346.9,157.4 347.4,157.6 347.8,157.8 348.2,157.9 348.7,158.1 349.1,158.2 349.6,158.3 350,158.5 350.4,158.6 350.9,158.7 351.3,158.8 351.8,158.9 352.2,159 352.6,159.1 353.1,159.2 353.5,159.3 353.9,159.4 354.4,159.5 354.8,159.5 355.2,159.6 355.7,159.7 356.1,159.7 356.6,159.8 357,159.8 357.4,159.9 357.9,159.9 358.3,159.9 358.8,160 359.2,160 359.6,160 360.1,160 360.5,160 360.9,160 361.4,160 361.8,160 362.2,160 362.7,159.9 363.1,159.9 363.6,159.9 364,159.8 364.4,159.8 364.9,159.7 365.3,159.7 365.8,159.6 366.2,159.5 366.6,159.5 367.1,159.4 367.5,159.3 367.9,159.2 368.4,159.1 368.8,159 369.2,158.9 369.7,158.8 370.1,158.7 370.6,158.6 371,158.5 371.4,158.3 371.9,158.2 372.3,158.1 372.8,157.9 373.2,157.8 373.6,157.6 374.1,157.4 374.5,157.3 374.9,157.1 375.4,156.9 375.8,156.7 376.2,156.5 376.7,156.3 377.1,156.1 377.6,155.9 378,155.7 378.4,155.5 378.9,155.3 379.3,155.1 379.8,154.8 380.2,154.6 380.6,154.4 381.1,154.1 381.5,153.9 381.9,153.6 382.4,153.3 382.8,153.1 383.2,152.8 383.7,152.5 384.1,152.2 384.6,151.9 385,151.6 385.4,151.3 385.9,151 386.3,150.7 386.8,150.4 387.2,150.1 387.6,149.7 388.1,149.4 388.5,149.1 388.9,148.7 389.4,148.4 389.8,148 390.2,147.7 390.7,147.3 391.1,146.9 391.6,146.6 392,146.2 392.4,145.8 392.9,145.4 393.3,145 393.8,144.6 394.2,144.2 394.6,143.8 395.1,143.4 395.5,142.9 395.9,142.5 396.4,142.1 396.8,141.6 397.2,141.2 397.7,140.7 398.1,140.3 398.6,139.8 399,139.3 399.4,138.9 399.9,138.4 400.3,137.9 400.8,137.4 401.2,136.9 401.6,136.4 402.1,135.9 402.5,135.4 402.9,134.9 403.4,134.4 403.8,133.9 404.2,133.3 404.7,132.8 405.1,132.3 405.6,131.7 406,131.2 406.4,130.6 406.9,130 407.3,129.5 407.8,128.9 408.2,128.3 408.6,127.7 409.1,127.1 409.5,126.5 409.9,125.9 410.4,125.3 410.8,124.7 411.2,124.1 411.7,123.5 412.1,122.9 412.6,122.2 413,121.6 413.4,121 413.9,120.3 414.3,119.7 414.8,119 415.2,118.3 415.6,117.7 416.1,117 416.5,116.3 416.9,115.6 417.4,114.9 417.8,114.2 418.2,113.5 418.7,112.8 419.1,112.1 419.6,111.4 420,110.7 420.4,109.9 420.9,109.2 421.3,108.5 421.8,107.7 422.2,107 422.6,106.2 423.1,105.5 423.5,104.7 423.9,103.9 424.4,103.2 424.8,102.4 425.2,101.6 425.7,100.8 426.1,100 426.6,99.2 427,98.4 427.4,97.6 427.9,96.8 428.3,95.9 428.8,95.1 429.2,94.3 429.6,93.4 430.1,92.6 430.5,91.7 430.9,90.9 431.4,90 431.8,89.1 432.2,88.3 432.7,87.4 433.1,86.5 433.6,85.6 434,84.7 434.4,83.8 434.9,82.9 435.3,82 435.8,81.1 436.2,80.2 436.6,79.3 437.1,78.3 437.5,77.4 437.9,76.5 438.4,75.5 438.8,74.6 439.2,73.6 439.7,72.6 440.1,71.7 440.6,70.7 441,69.7 441.4,68.7 441.9,67.7 442.3,66.7 442.8,65.7 443.2,64.7 443.6,63.7 444.1,62.7 444.5,61.7 444.9,60.7 445.4,59.6 445.8,58.6 446.2,57.6 446.7,56.5 447.1,55.5 447.6,54.4 448,53.3" fill="none" style="stroke:var(--fg-2);stroke-width:1.8;stroke-linejoin:round;stroke-dasharray:5 4"/>
<polyline points="273,65.2 273.4,65.9 273.9,66.6 274.3,67.3 274.8,68 275.2,68.7 275.6,69.5 276.1,70.2 276.5,70.9 276.9,71.6 277.4,72.3 277.8,73 278.2,73.7 278.7,74.4 279.1,75.1 279.6,75.9 280,76.6 280.4,77.3 280.9,78 281.3,78.7 281.8,79.4 282.2,80.1 282.6,80.8 283.1,81.5 283.5,82.3 283.9,83 284.4,83.7 284.8,84.4 285.2,85.1 285.7,85.8 286.1,86.5 286.6,87.2 287,87.9 287.4,88.7 287.9,89.4 288.3,90.1 288.8,90.8 289.2,91.5 289.6,92.2 290.1,92.9 290.5,93.6 290.9,94.3 291.4,95.1 291.8,95.8 292.2,96.5 292.7,97.2 293.1,97.9 293.6,98.6 294,99.3 294.4,100 294.9,100.7 295.3,101.5 295.8,102.2 296.2,102.9 296.6,103.6 297.1,104.3 297.5,105 297.9,105.7 298.4,106.4 298.8,107.1 299.2,107.9 299.7,108.6 300.1,109.3 300.6,110 301,110.7 301.4,111.4 301.9,112.1 302.3,112.8 302.8,113.5 303.2,114.3 303.6,115 304.1,115.7 304.5,116.4 304.9,117.1 305.4,117.8 305.8,118.5 306.2,119.2 306.7,119.9 307.1,120.7 307.6,121.4 308,122.1 308.4,122.8 308.9,123.5 309.3,124.2 309.8,124.9 310.2,125.6 310.6,126.3 311.1,127.1 311.5,127.8 311.9,128.5 312.4,129.2 312.8,129.9 313.2,130.6 313.7,131.3 314.1,132 314.6,132.7 315,133.5 315.4,134.2 315.9,134.9 316.3,135.6 316.8,136.3 317.2,137 317.6,137.7 318.1,138.4 318.5,139.1 318.9,139.9 319.4,140.6 319.8,141.3 320.2,142 320.7,142.7 321.1,143.4 321.6,144.1 322,144.8 322.4,145.5 322.9,146.3 323.3,147 323.8,147.7 324.2,148.4 324.6,149.1 325.1,149.8 325.5,150.5 325.9,151.2 326.4,151.9 326.8,152.7 327.2,153.4 327.7,154.1 328.1,154.8 328.6,155.5 329,156.2 329.4,156.9 329.9,157.6 330.3,158.3 330.8,159.1 331.2,159.8 331.6,160 332.1,160 332.5,160 332.9,160 333.4,160 333.8,160 334.2,160 334.7,160 335.1,160 335.6,160 336,160 336.4,160 336.9,160 337.3,160 337.8,160 338.2,160 338.6,160 339.1,160 339.5,160 339.9,160 340.4,160 340.8,160 341.2,160 341.7,160 342.1,160 342.6,160 343,160 343.4,160 343.9,160 344.3,160 344.8,160 345.2,160 345.6,160 346.1,160 346.5,160 346.9,160 347.4,160 347.8,160 348.2,160 348.7,160 349.1,160 349.6,160 350,160 350.4,160 350.9,160 351.3,160 351.8,160 352.2,160 352.6,160 353.1,160 353.5,160 353.9,160 354.4,160 354.8,160 355.2,160 355.7,160 356.1,160 356.6,160 357,160 357.4,160 357.9,160 358.3,160 358.8,160 359.2,160 359.6,160 360.1,160 360.5,160 360.9,160 361.4,160 361.8,160 362.2,160 362.7,160 363.1,160 363.6,160 364,160 364.4,160 364.9,160 365.3,160 365.8,160 366.2,160 366.6,160 367.1,160 367.5,160 367.9,160 368.4,160 368.8,160 369.2,160 369.7,160 370.1,160 370.6,160 371,160 371.4,160 371.9,160 372.3,160 372.8,160 373.2,160 373.6,160 374.1,160 374.5,160 374.9,160 375.4,160 375.8,160 376.2,160 376.7,160 377.1,160 377.6,160 378,160 378.4,160 378.9,160 379.3,160 379.8,160 380.2,160 380.6,160 381.1,160 381.5,160 381.9,160 382.4,160 382.8,160 383.2,160 383.7,160 384.1,160 384.6,160 385,160 385.4,160 385.9,160 386.3,160 386.8,160 387.2,160 387.6,160 388.1,160 388.5,160 388.9,160 389.4,160 389.8,159.8 390.2,159.1 390.7,158.3 391.1,157.6 391.6,156.9 392,156.2 392.4,155.5 392.9,154.8 393.3,154.1 393.8,153.4 394.2,152.7 394.6,151.9 395.1,151.2 395.5,150.5 395.9,149.8 396.4,149.1 396.8,148.4 397.2,147.7 397.7,147 398.1,146.3 398.6,145.5 399,144.8 399.4,144.1 399.9,143.4 400.3,142.7 400.8,142 401.2,141.3 401.6,140.6 402.1,139.9 402.5,139.1 402.9,138.4 403.4,137.7 403.8,137 404.2,136.3 404.7,135.6 405.1,134.9 405.6,134.2 406,133.5 406.4,132.7 406.9,132 407.3,131.3 407.8,130.6 408.2,129.9 408.6,129.2 409.1,128.5 409.5,127.8 409.9,127.1 410.4,126.3 410.8,125.6 411.2,124.9 411.7,124.2 412.1,123.5 412.6,122.8 413,122.1 413.4,121.4 413.9,120.7 414.3,119.9 414.8,119.2 415.2,118.5 415.6,117.8 416.1,117.1 416.5,116.4 416.9,115.7 417.4,115 417.8,114.3 418.2,113.5 418.7,112.8 419.1,112.1 419.6,111.4 420,110.7 420.4,110 420.9,109.3 421.3,108.6 421.8,107.9 422.2,107.1 422.6,106.4 423.1,105.7 423.5,105 423.9,104.3 424.4,103.6 424.8,102.9 425.2,102.2 425.7,101.5 426.1,100.7 426.6,100 427,99.3 427.4,98.6 427.9,97.9 428.3,97.2 428.8,96.5 429.2,95.8 429.6,95.1 430.1,94.3 430.5,93.6 430.9,92.9 431.4,92.2 431.8,91.5 432.2,90.8 432.7,90.1 433.1,89.4 433.6,88.7 434,87.9 434.4,87.2 434.9,86.5 435.3,85.8 435.8,85.1 436.2,84.4 436.6,83.7 437.1,83 437.5,82.3 437.9,81.5 438.4,80.8 438.8,80.1 439.2,79.4 439.7,78.7 440.1,78 440.6,77.3 441,76.6 441.4,75.9 441.9,75.1 442.3,74.4 442.8,73.7 443.2,73 443.6,72.3 444.1,71.6 444.5,70.9 444.9,70.2 445.4,69.5 445.8,68.7 446.2,68 446.7,67.3 447.1,66.6 447.6,65.9 448,65.2" fill="none" style="stroke:var(--blue-ink);stroke-width:3;stroke-linejoin:round"/>
<circle cx="302.2" cy="112.6" r="3" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="360.5" cy="160" r="3" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="418.8" cy="112.6" r="3" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<text x="585.5" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">k = 5: max gap 0.16</text>
<line x1="498" y1="186.7" x2="673" y2="186.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="498" y1="160" x2="673" y2="160" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="498" y1="133.3" x2="673" y2="133.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="498" y1="106.7" x2="673" y2="106.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="498" y1="80" x2="673" y2="80" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="498" y1="53.3" x2="673" y2="53.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="498" y1="40" x2="498" y2="200" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="541.8" y1="40" x2="541.8" y2="200" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="585.5" y1="40" x2="585.5" y2="200" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="629.2" y1="40" x2="629.2" y2="200" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="673" y1="40" x2="673" y2="200" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="498" y1="160" x2="673" y2="160" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="498" y1="200" x2="673" y2="200" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="498" y1="40" x2="498" y2="200" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="498" y="215" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">-2</text>
<text x="541.8" y="215" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">-1</text>
<text x="585.5" y="215" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="629.2" y="215" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="673" y="215" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="491" y="190.7" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">-1</text>
<text x="491" y="164" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="491" y="137.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="491" y="110.7" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="491" y="84" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">3</text>
<text x="491" y="57.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">4</text>
<text x="585.5" y="231" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">x</text>
<polyline points="498,57.6 571,200" fill="none" opacity="0.9" style="stroke:var(--yellow-ink);stroke-width:1.3;stroke-linejoin:round"/>
<polyline points="498,91.7 609,200" fill="none" opacity="0.9" style="stroke:var(--yellow-ink);stroke-width:1.3;stroke-linejoin:round"/>
<polyline points="498,160 673,160" fill="none" opacity="0.9" style="stroke:var(--yellow-ink);stroke-width:1.3;stroke-linejoin:round"/>
<polyline points="562,200 673,91.7" fill="none" opacity="0.9" style="stroke:var(--yellow-ink);stroke-width:1.3;stroke-linejoin:round"/>
<polyline points="600,200 673,57.6" fill="none" opacity="0.9" style="stroke:var(--yellow-ink);stroke-width:1.3;stroke-linejoin:round"/>
<polyline points="498,53.3 498.4,54.4 498.9,55.5 499.3,56.5 499.8,57.6 500.2,58.6 500.6,59.6 501.1,60.7 501.5,61.7 501.9,62.7 502.4,63.7 502.8,64.7 503.2,65.7 503.7,66.7 504.1,67.7 504.6,68.7 505,69.7 505.4,70.7 505.9,71.7 506.3,72.6 506.8,73.6 507.2,74.6 507.6,75.5 508.1,76.5 508.5,77.4 508.9,78.3 509.4,79.3 509.8,80.2 510.2,81.1 510.7,82 511.1,82.9 511.6,83.8 512,84.7 512.4,85.6 512.9,86.5 513.3,87.4 513.8,88.3 514.2,89.1 514.6,90 515.1,90.9 515.5,91.7 515.9,92.6 516.4,93.4 516.8,94.3 517.2,95.1 517.7,95.9 518.1,96.8 518.6,97.6 519,98.4 519.4,99.2 519.9,100 520.3,100.8 520.8,101.6 521.2,102.4 521.6,103.2 522.1,103.9 522.5,104.7 522.9,105.5 523.4,106.2 523.8,107 524.2,107.7 524.7,108.5 525.1,109.2 525.6,109.9 526,110.7 526.4,111.4 526.9,112.1 527.3,112.8 527.8,113.5 528.2,114.2 528.6,114.9 529.1,115.6 529.5,116.3 529.9,117 530.4,117.7 530.8,118.3 531.2,119 531.7,119.7 532.1,120.3 532.6,121 533,121.6 533.4,122.2 533.9,122.9 534.3,123.5 534.8,124.1 535.2,124.7 535.6,125.3 536.1,125.9 536.5,126.5 536.9,127.1 537.4,127.7 537.8,128.3 538.2,128.9 538.7,129.5 539.1,130 539.6,130.6 540,131.2 540.4,131.7 540.9,132.3 541.3,132.8 541.8,133.3 542.2,133.9 542.6,134.4 543.1,134.9 543.5,135.4 543.9,135.9 544.4,136.4 544.8,136.9 545.2,137.4 545.7,137.9 546.1,138.4 546.6,138.9 547,139.3 547.4,139.8 547.9,140.3 548.3,140.7 548.8,141.2 549.2,141.6 549.6,142.1 550.1,142.5 550.5,142.9 550.9,143.4 551.4,143.8 551.8,144.2 552.2,144.6 552.7,145 553.1,145.4 553.6,145.8 554,146.2 554.4,146.6 554.9,146.9 555.3,147.3 555.8,147.7 556.2,148 556.6,148.4 557.1,148.7 557.5,149.1 557.9,149.4 558.4,149.7 558.8,150.1 559.2,150.4 559.7,150.7 560.1,151 560.6,151.3 561,151.6 561.4,151.9 561.9,152.2 562.3,152.5 562.8,152.8 563.2,153.1 563.6,153.3 564.1,153.6 564.5,153.9 564.9,154.1 565.4,154.4 565.8,154.6 566.2,154.8 566.7,155.1 567.1,155.3 567.6,155.5 568,155.7 568.4,155.9 568.9,156.1 569.3,156.3 569.8,156.5 570.2,156.7 570.6,156.9 571.1,157.1 571.5,157.3 571.9,157.4 572.4,157.6 572.8,157.8 573.2,157.9 573.7,158.1 574.1,158.2 574.6,158.3 575,158.5 575.4,158.6 575.9,158.7 576.3,158.8 576.8,158.9 577.2,159 577.6,159.1 578.1,159.2 578.5,159.3 578.9,159.4 579.4,159.5 579.8,159.5 580.2,159.6 580.7,159.7 581.1,159.7 581.6,159.8 582,159.8 582.4,159.9 582.9,159.9 583.3,159.9 583.8,160 584.2,160 584.6,160 585.1,160 585.5,160 585.9,160 586.4,160 586.8,160 587.2,160 587.7,159.9 588.1,159.9 588.6,159.9 589,159.8 589.4,159.8 589.9,159.7 590.3,159.7 590.8,159.6 591.2,159.5 591.6,159.5 592.1,159.4 592.5,159.3 592.9,159.2 593.4,159.1 593.8,159 594.2,158.9 594.7,158.8 595.1,158.7 595.6,158.6 596,158.5 596.4,158.3 596.9,158.2 597.3,158.1 597.8,157.9 598.2,157.8 598.6,157.6 599.1,157.4 599.5,157.3 599.9,157.1 600.4,156.9 600.8,156.7 601.2,156.5 601.7,156.3 602.1,156.1 602.6,155.9 603,155.7 603.4,155.5 603.9,155.3 604.3,155.1 604.8,154.8 605.2,154.6 605.6,154.4 606.1,154.1 606.5,153.9 606.9,153.6 607.4,153.3 607.8,153.1 608.2,152.8 608.7,152.5 609.1,152.2 609.6,151.9 610,151.6 610.4,151.3 610.9,151 611.3,150.7 611.8,150.4 612.2,150.1 612.6,149.7 613.1,149.4 613.5,149.1 613.9,148.7 614.4,148.4 614.8,148 615.2,147.7 615.7,147.3 616.1,146.9 616.6,146.6 617,146.2 617.4,145.8 617.9,145.4 618.3,145 618.8,144.6 619.2,144.2 619.6,143.8 620.1,143.4 620.5,142.9 620.9,142.5 621.4,142.1 621.8,141.6 622.2,141.2 622.7,140.7 623.1,140.3 623.6,139.8 624,139.3 624.4,138.9 624.9,138.4 625.3,137.9 625.8,137.4 626.2,136.9 626.6,136.4 627.1,135.9 627.5,135.4 627.9,134.9 628.4,134.4 628.8,133.9 629.2,133.3 629.7,132.8 630.1,132.3 630.6,131.7 631,131.2 631.4,130.6 631.9,130 632.3,129.5 632.8,128.9 633.2,128.3 633.6,127.7 634.1,127.1 634.5,126.5 634.9,125.9 635.4,125.3 635.8,124.7 636.2,124.1 636.7,123.5 637.1,122.9 637.6,122.2 638,121.6 638.4,121 638.9,120.3 639.3,119.7 639.8,119 640.2,118.3 640.6,117.7 641.1,117 641.5,116.3 641.9,115.6 642.4,114.9 642.8,114.2 643.2,113.5 643.7,112.8 644.1,112.1 644.6,111.4 645,110.7 645.4,109.9 645.9,109.2 646.3,108.5 646.8,107.7 647.2,107 647.6,106.2 648.1,105.5 648.5,104.7 648.9,103.9 649.4,103.2 649.8,102.4 650.2,101.6 650.7,100.8 651.1,100 651.6,99.2 652,98.4 652.4,97.6 652.9,96.8 653.3,95.9 653.8,95.1 654.2,94.3 654.6,93.4 655.1,92.6 655.5,91.7 655.9,90.9 656.4,90 656.8,89.1 657.2,88.3 657.7,87.4 658.1,86.5 658.6,85.6 659,84.7 659.4,83.8 659.9,82.9 660.3,82 660.8,81.1 661.2,80.2 661.6,79.3 662.1,78.3 662.5,77.4 662.9,76.5 663.4,75.5 663.8,74.6 664.2,73.6 664.7,72.6 665.1,71.7 665.6,70.7 666,69.7 666.4,68.7 666.9,67.7 667.3,66.7 667.8,65.7 668.2,64.7 668.6,63.7 669.1,62.7 669.5,61.7 669.9,60.7 670.4,59.6 670.8,58.6 671.2,57.6 671.7,56.5 672.1,55.5 672.6,54.4 673,53.3" fill="none" style="stroke:var(--fg-2);stroke-width:1.8;stroke-linejoin:round;stroke-dasharray:5 4"/>
<polyline points="498,57.6 498.4,58.5 498.9,59.3 499.3,60.2 499.8,61 500.2,61.9 500.6,62.7 501.1,63.6 501.5,64.4 501.9,65.3 502.4,66.1 502.8,67 503.2,67.8 503.7,68.7 504.1,69.5 504.6,70.4 505,71.3 505.4,72.1 505.9,73 506.3,73.8 506.8,74.7 507.2,75.5 507.6,76.4 508.1,77.2 508.5,78.1 508.9,78.9 509.4,79.8 509.8,80.6 510.2,81.5 510.7,82.3 511.1,83.2 511.6,84.1 512,84.9 512.4,85.8 512.9,86.6 513.3,87.5 513.8,88.3 514.2,89.2 514.6,90 515.1,90.9 515.5,91.7 515.9,92.6 516.4,93.4 516.8,94.3 517.2,95.1 517.7,96 518.1,96.9 518.6,97.7 519,98.6 519.4,99.4 519.9,100.3 520.3,101.1 520.8,102 521.2,102.8 521.6,103.7 522.1,104.5 522.5,105.4 522.9,106.2 523.4,107.1 523.8,107.9 524.2,108.8 524.7,109.7 525.1,110.5 525.6,111.4 526,112.2 526.4,113.1 526.9,113.9 527.3,114.8 527.8,115.6 528.2,116.5 528.6,117.3 529.1,118.2 529.5,119 529.9,119.9 530.4,120.7 530.8,121.6 531.2,122.5 531.7,123.3 532.1,124.2 532.6,125 533,125.9 533.4,126.3 533.9,126.7 534.3,127.1 534.8,127.6 535.2,128 535.6,128.4 536.1,128.9 536.5,129.3 536.9,129.7 537.4,130.1 537.8,130.6 538.2,131 538.7,131.4 539.1,131.8 539.6,132.3 540,132.7 540.4,133.1 540.9,133.5 541.3,134 541.8,134.4 542.2,134.8 542.6,135.3 543.1,135.7 543.5,136.1 543.9,136.5 544.4,137 544.8,137.4 545.2,137.8 545.7,138.2 546.1,138.7 546.6,139.1 547,139.5 547.4,139.9 547.9,140.4 548.3,140.8 548.8,141.2 549.2,141.7 549.6,142.1 550.1,142.5 550.5,142.9 550.9,143.4 551.4,143.8 551.8,144.2 552.2,144.6 552.7,145.1 553.1,145.5 553.6,145.9 554,146.3 554.4,146.8 554.9,147.2 555.3,147.6 555.8,148.1 556.2,148.5 556.6,148.9 557.1,149.3 557.5,149.8 557.9,150.2 558.4,150.6 558.8,151 559.2,151.5 559.7,151.9 560.1,152.3 560.6,152.7 561,153.2 561.4,153.6 561.9,154 562.3,154.5 562.8,154.9 563.2,155.3 563.6,155.7 564.1,156.2 564.5,156.6 564.9,157 565.4,157.4 565.8,157.9 566.2,158.3 566.7,158.7 567.1,159.1 567.6,159.6 568,160 568.4,160 568.9,160 569.3,160 569.8,160 570.2,160 570.6,160 571.1,160 571.5,160 571.9,160 572.4,160 572.8,160 573.2,160 573.7,160 574.1,160 574.6,160 575,160 575.4,160 575.9,160 576.3,160 576.8,160 577.2,160 577.6,160 578.1,160 578.5,160 578.9,160 579.4,160 579.8,160 580.2,160 580.7,160 581.1,160 581.6,160 582,160 582.4,160 582.9,160 583.3,160 583.8,160 584.2,160 584.6,160 585.1,160 585.5,160 585.9,160 586.4,160 586.8,160 587.2,160 587.7,160 588.1,160 588.6,160 589,160 589.4,160 589.9,160 590.3,160 590.8,160 591.2,160 591.6,160 592.1,160 592.5,160 592.9,160 593.4,160 593.8,160 594.2,160 594.7,160 595.1,160 595.6,160 596,160 596.4,160 596.9,160 597.3,160 597.8,160 598.2,160 598.6,160 599.1,160 599.5,160 599.9,160 600.4,160 600.8,160 601.2,160 601.7,160 602.1,160 602.6,160 603,160 603.4,159.6 603.9,159.1 604.3,158.7 604.8,158.3 605.2,157.9 605.6,157.4 606.1,157 606.5,156.6 606.9,156.2 607.4,155.7 607.8,155.3 608.2,154.9 608.7,154.5 609.1,154 609.6,153.6 610,153.2 610.4,152.7 610.9,152.3 611.3,151.9 611.8,151.5 612.2,151 612.6,150.6 613.1,150.2 613.5,149.8 613.9,149.3 614.4,148.9 614.8,148.5 615.2,148.1 615.7,147.6 616.1,147.2 616.6,146.8 617,146.3 617.4,145.9 617.9,145.5 618.3,145.1 618.8,144.6 619.2,144.2 619.6,143.8 620.1,143.4 620.5,142.9 620.9,142.5 621.4,142.1 621.8,141.7 622.2,141.2 622.7,140.8 623.1,140.4 623.6,139.9 624,139.5 624.4,139.1 624.9,138.7 625.3,138.2 625.8,137.8 626.2,137.4 626.6,137 627.1,136.5 627.5,136.1 627.9,135.7 628.4,135.3 628.8,134.8 629.2,134.4 629.7,134 630.1,133.5 630.6,133.1 631,132.7 631.4,132.3 631.9,131.8 632.3,131.4 632.8,131 633.2,130.6 633.6,130.1 634.1,129.7 634.5,129.3 634.9,128.9 635.4,128.4 635.8,128 636.2,127.6 636.7,127.1 637.1,126.7 637.6,126.3 638,125.9 638.4,125 638.9,124.2 639.3,123.3 639.8,122.5 640.2,121.6 640.6,120.7 641.1,119.9 641.5,119 641.9,118.2 642.4,117.3 642.8,116.5 643.2,115.6 643.7,114.8 644.1,113.9 644.6,113.1 645,112.2 645.4,111.4 645.9,110.5 646.3,109.7 646.8,108.8 647.2,107.9 647.6,107.1 648.1,106.2 648.5,105.4 648.9,104.5 649.4,103.7 649.8,102.8 650.2,102 650.7,101.1 651.1,100.3 651.6,99.4 652,98.6 652.4,97.7 652.9,96.9 653.3,96 653.8,95.1 654.2,94.3 654.6,93.4 655.1,92.6 655.5,91.7 655.9,90.9 656.4,90 656.8,89.2 657.2,88.3 657.7,87.5 658.1,86.6 658.6,85.8 659,84.9 659.4,84.1 659.9,83.2 660.3,82.3 660.8,81.5 661.2,80.6 661.6,79.8 662.1,78.9 662.5,78.1 662.9,77.2 663.4,76.4 663.8,75.5 664.2,74.7 664.7,73.8 665.1,73 665.6,72.1 666,71.3 666.4,70.4 666.9,69.5 667.3,68.7 667.8,67.8 668.2,67 668.6,66.1 669.1,65.3 669.5,64.4 669.9,63.6 670.4,62.7 670.8,61.9 671.2,61 671.7,60.2 672.1,59.3 672.6,58.5 673,57.6" fill="none" style="stroke:var(--blue-ink);stroke-width:3;stroke-linejoin:round"/>
<circle cx="515.5" cy="91.7" r="3" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="550.5" cy="142.9" r="3" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="585.5" cy="160" r="3" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="620.5" cy="142.9" r="3" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="655.5" cy="91.7" r="3" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<line x1="170" y1="250" x2="192" y2="250" style="stroke:var(--fg-2);stroke-width:1.8;stroke-linecap:round;stroke-dasharray:5 4"/>
<text x="197" y="254" text-anchor="start" style="fill:var(--fg-2);font-size:11px;font-weight:600">x²</text>
<line x1="240" y1="250" x2="262" y2="250" style="stroke:var(--yellow-ink);stroke-width:1.5;stroke-linecap:round"/>
<text x="267" y="254" text-anchor="start" style="fill:var(--fg-2);font-size:11px;font-weight:600">tangent pieces</text>
<line x1="380" y1="250" x2="402" y2="250" style="stroke:var(--blue-ink);stroke-width:3;stroke-linecap:round"/>
<text x="407" y="254" text-anchor="start" style="fill:var(--blue-ink);font-size:11px;font-weight:600">maxout output</text>
<circle cx="525" cy="250" r="3" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<text x="534" y="254" text-anchor="start" style="fill:var(--green-ink);font-size:11px;font-weight:600">tangent points</text>
</svg>
<p class="fig-cap">Dashed: f(x) = x² on [−2, 2]. Thin lines: the tangent pieces 2a·x − a² (one per piece, tangent points a at the centres of k equal sub-intervals). Thick: their maximum, the maxout output. It always sits below the parabola (tangents of a convex function lie underneath it) and the worst gap, at the joins between sub-intervals, is (2/k)²: 1, 0.44 and 0.16 for k = 2, 3, 5.</p>
</div>

*Worked: $f(x)=x^2$ on $[-2,2]$.* The tangent at $a$ is $2a\,x-a^2$. Put $k$ tangent points at the centres of $k$ equal sub-intervals of width $4/k$.

| $k$ | Tangent points $a$ | Pieces | Worst gap |
|---|---|---|---|
| 2 | $-1,\ 1$ | $-2x-1,\ 2x-1$ | $(2/2)^2=1$ at $x=0$ |
| 3 | $-\tfrac43,\ 0,\ \tfrac43$ | $-\tfrac83x-\tfrac{16}9,\ 0,\ \tfrac83x-\tfrac{16}9$ | $(2/3)^2=0.444$ at $x=\pm\tfrac23$ |
| 5 | $-1.6,-0.8,0,0.8,1.6$ | $\pm3.2x-2.56,\ \pm1.6x-0.64,\ 0$ | $(2/5)^2=0.16$ at $x=\pm0.4$ etc. |

Why $(2/k)^2$: on a sub-interval of half-width $h=2/k$ around $a$, $x^2-(2ax-a^2)=(x-a)^2$, largest at the ends, $h^2$. The gap shrinks like $1/k^2$. A convex function only: a maxout unit cannot make an "S" shape alone, but the next layer can combine several.

### 7.5.4 Why maxout was designed for dropout

Dropout (Week 6) multiplies hidden outputs by random 0/1 masks. Goodfellow et al. (2013) built maxout as the activation that works well with it: dropout trains a huge ensemble of thinned nets that share weights, and maxout's piecewise-linear structure keeps the averaged ensemble close to what the weight-scaled single net computes. In practice a maxout unit also never dies, so a dropped neighbour does not push it into a dead state. For the exam, remember the *pairing*, not the proof.

### 7.5.5 [Exam] Maxout vs ReLU with dropout: expected output

Same setting as the end-term question, new numbers. 2 inputs, 2 hidden units, linear output with weights $(1,1)$, biases 0, $\mathbf x=(2,1)$.

| Line | Calculation | Result |
|---|---|---|
| 1 | ReLU net, $W=\begin{bmatrix}1&1\\-1&0.5\end{bmatrix}$: $W\mathbf x=(2+1,\ -2+0.5)$ | $(3,\ -1.5)$ |
| 2 | ReLU | $(3,\ 0)$ |
| 3 | $\hat y_{\text{ReLU}}=3+0$ | **3** |
| 4 | maxout unit 1, pieces $(1,1),(-1,0.5)$: $\max(3,-1.5)$ | 3 |
| 5 | maxout unit 2, pieces $(0,1),(1,-3)$: $\max(1,\ -1)$ | 1 |
| 6 | $\hat y_{\text{maxout}}=3+1$ | **4** |

Now apply dropout to the hidden units, each kept with probability $\tfrac12$ (no rescaling during training).

| Line | Calculation | Result |
|---|---|---|
| 7 | ReLU net: $E[\hat y]=\tfrac12\times3+\tfrac12\times0$ | **1.5** |
| 8 | maxout net: the four masks give $4,\ 3,\ 1,\ 0$, each with probability $\tfrac14$ | $E[\hat y]=\tfrac{8}{4}=$ **2** |
| 9 | ratio to the no-dropout output | $\tfrac12$ in both cases |

Dropout halves the expected output (the expectation is linear in the masks). At test time, we multiply the weights by $\tfrac12$ instead of sampling, which reproduces the same expected value.

> [!WARNING]
> **[!] Trap.** Maxout is not "more dropout-friendly" because of anything numerical here: both nets halve. The difference is that maxout has the larger, never-dead outputs (4 against 3), and twice the parameters.

### 7.5.6 [Ex] Gradient routing to the winning piece

A single maxout unit (scalar input) with two pieces, followed by a weight $v=2$: $\hat y=v\,h$, $h=\max(z_1,z_2)$, $z_j=w_jx+b_j$, $\mathcal L=\tfrac12(\hat y-y)^2$. Take $x=2$, $(w_1,b_1)=(1,0.5)$, $(w_2,b_2)=(-0.5,1.5)$, $y=3$, $\eta=0.05$.

| Line | Calculation | Result |
|---|---|---|
| 1 | $z_1=1\times2+0.5$ | 2.5 |
| 2 | $z_2=-0.5\times2+1.5$ | 0.5 |
| 3 | $h=\max(2.5,0.5)$: piece 1 wins | 2.5 |
| 4 | $\hat y=2\times2.5$, $\mathcal L=\tfrac12(5-3)^2$ | 5, 2 |
| 5 | $\partial\mathcal L/\partial\hat y=\hat y-y$ | 2 |
| 6 | $\partial\mathcal L/\partial h=v\times2$ | 4 |
| 7 | winner: $\partial\mathcal L/\partial w_1=4\times x$, $\partial\mathcal L/\partial b_1=4$ | 8, 4 |
| 8 | loser: $\partial\mathcal L/\partial w_2,\ \partial\mathcal L/\partial b_2$ | **0, 0** |
| 9 | update piece 1: $w_1=1-0.05\times8$, $b_1=0.5-0.05\times4$ | 0.6, 0.3 |
| 10 | new $z_1=0.6\times2+0.3$, new $\hat y=2\times1.5$ | 1.5, 3 (loss 0) |

The gradient is the derivative of $\max$: 1 for the winning piece, 0 for the others. Ties are measure-zero. Contrast with ReLU: the "other piece" there is the constant 0, so a loss can only reach the weights while $a>0$.

<details><summary><b>Try it yourself</b>: with the same unit, what changes if $x=-2$?</summary>

$z_1=1\times(-2)+0.5=-1.5$ and $z_2=-0.5\times(-2)+1.5=2.5$. Now piece 2 wins: $h=2.5$, $\hat y=5$, the gradient flows to $(w_2,b_2)$ with $\partial\mathcal L/\partial w_2=4\times(-2)=-8$ and $\partial\mathcal L/\partial b_2=4$, and piece 1 gets 0. Different inputs train different pieces: that is how the unit learns a convex shape.

</details>

---

## 7.6 GELU to SiLU

### 7.6.1 Motivation: gates

**[Intuition]** Think of an activation as $f(x)=x\cdot\text{gate}(x)$.

- **ReLU**: the gate is $\mathbf 1[x>0]$. A **hard, deterministic** gate decided by the sign of $x$.
- **Dropout**: the gate is a random 0/1 mask, kept with a fixed probability, **independent of the input**.
- **GELU** (Gaussian Error Linear Unit) combines them: multiply $x$ by a mask $m\sim\mathrm{Bernoulli}(\Phi(x))$, where $\Phi$ is the standard normal CDF. Large inputs are almost surely kept, very negative ones almost surely dropped, in between it is a coin flip. Replace the random mask by its expectation:
$$\mathrm{E}[x\,m]=x\,\Phi(x)=\mathrm{GELU}(x).$$

<div class="fig" role="img" aria-label="GELU as an input-dependent keep-probability">
<svg viewBox="0 0 700 300" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="187" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">gate: P(keep x)</text>
<line x1="52" y1="230" x2="322" y2="230" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="52" y1="143.6" x2="322" y2="143.6" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="52" y1="57.3" x2="322" y2="57.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="52" y1="40" x2="52" y2="230" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="119.5" y1="40" x2="119.5" y2="230" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="187" y1="40" x2="187" y2="230" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="254.5" y1="40" x2="254.5" y2="230" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="322" y1="40" x2="322" y2="230" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="52" y1="230" x2="322" y2="230" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="52" y1="40" x2="52" y2="230" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="52" y="245" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">-4</text>
<text x="119.5" y="245" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">-2</text>
<text x="187" y="245" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="254.5" y="245" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="322" y="245" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">4</text>
<text x="45" y="234" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="45" y="147.6" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.5</text>
<text x="45" y="61.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="187" y="261" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">x</text>
<polyline points="52,230 52.7,230 53.4,230 54,230 54.7,230 55.4,230 56,230 56.7,230 57.4,230 58.1,230 58.8,230 59.4,230 60.1,230 60.8,230 61.5,230 62.1,230 62.8,230 63.5,230 64.1,230 64.8,230 65.5,230 66.2,230 66.8,230 67.5,230 68.2,230 68.9,230 69.6,230 70.2,230 70.9,230 71.6,230 72.2,230 72.9,230 73.6,230 74.3,230 75,230 75.6,230 76.3,230 77,230 77.6,230 78.3,230 79,230 79.7,230 80.4,230 81,230 81.7,230 82.4,230 83,230 83.7,230 84.4,230 85.1,230 85.8,230 86.4,230 87.1,230 87.8,230 88.4,230 89.1,230 89.8,230 90.5,230 91.2,230 91.8,230 92.5,230 93.2,230 93.9,230 94.5,230 95.2,230 95.9,230 96.6,230 97.2,230 97.9,230 98.6,230 99.3,230 99.9,230 100.6,230 101.3,230 102,230 102.6,230 103.3,230 104,230 104.6,230 105.3,230 106,230 106.7,230 107.4,230 108,230 108.7,230 109.4,230 110,230 110.7,230 111.4,230 112.1,230 112.8,230 113.4,230 114.1,230 114.8,230 115.4,230 116.1,230 116.8,230 117.5,230 118.2,230 118.8,230 119.5,230 120.2,230 120.8,230 121.5,230 122.2,230 122.9,230 123.6,230 124.2,230 124.9,230 125.6,230 126.2,230 126.9,230 127.6,230 128.3,230 129,230 129.6,230 130.3,230 131,230 131.6,230 132.3,230 133,230 133.7,230 134.4,230 135,230 135.7,230 136.4,230 137,230 137.7,230 138.4,230 139.1,230 139.8,230 140.4,230 141.1,230 141.8,230 142.4,230 143.1,230 143.8,230 144.5,230 145.2,230 145.8,230 146.5,230 147.2,230 147.8,230 148.5,230 149.2,230 149.9,230 150.6,230 151.2,230 151.9,230 152.6,230 153.2,230 153.9,230 154.6,230 155.3,230 156,230 156.6,230 157.3,230 158,230 158.6,230 159.3,230 160,230 160.7,230 161.4,230 162,230 162.7,230 163.4,230 164,230 164.7,230 165.4,230 166.1,230 166.8,230 167.4,230 168.1,230 168.8,230 169.4,230 170.1,230 170.8,230 171.5,230 172.2,230 172.8,230 173.5,230 174.2,230 174.9,230 175.5,230 176.2,230 176.9,230 177.6,230 178.2,230 178.9,230 179.6,230 180.2,230 180.9,230 181.6,230 182.3,230 183,230 183.6,230 184.3,230 185,230 185.6,230 186.3,230 187,230 187.7,57.3 188.4,57.3 189,57.3 189.7,57.3 190.4,57.3 191,57.3 191.7,57.3 192.4,57.3 193.1,57.3 193.8,57.3 194.4,57.3 195.1,57.3 195.8,57.3 196.5,57.3 197.1,57.3 197.8,57.3 198.5,57.3 199.2,57.3 199.8,57.3 200.5,57.3 201.2,57.3 201.9,57.3 202.5,57.3 203.2,57.3 203.9,57.3 204.6,57.3 205.2,57.3 205.9,57.3 206.6,57.3 207.3,57.3 207.9,57.3 208.6,57.3 209.3,57.3 210,57.3 210.6,57.3 211.3,57.3 212,57.3 212.6,57.3 213.3,57.3 214,57.3 214.7,57.3 215.4,57.3 216,57.3 216.7,57.3 217.4,57.3 218,57.3 218.7,57.3 219.4,57.3 220.1,57.3 220.8,57.3 221.4,57.3 222.1,57.3 222.8,57.3 223.4,57.3 224.1,57.3 224.8,57.3 225.5,57.3 226.2,57.3 226.8,57.3 227.5,57.3 228.2,57.3 228.8,57.3 229.5,57.3 230.2,57.3 230.9,57.3 231.6,57.3 232.2,57.3 232.9,57.3 233.6,57.3 234.2,57.3 234.9,57.3 235.6,57.3 236.3,57.3 237,57.3 237.6,57.3 238.3,57.3 239,57.3 239.6,57.3 240.3,57.3 241,57.3 241.7,57.3 242.4,57.3 243,57.3 243.7,57.3 244.4,57.3 245,57.3 245.7,57.3 246.4,57.3 247.1,57.3 247.8,57.3 248.4,57.3 249.1,57.3 249.8,57.3 250.4,57.3 251.1,57.3 251.8,57.3 252.5,57.3 253.2,57.3 253.8,57.3 254.5,57.3 255.2,57.3 255.8,57.3 256.5,57.3 257.2,57.3 257.9,57.3 258.6,57.3 259.2,57.3 259.9,57.3 260.6,57.3 261.2,57.3 261.9,57.3 262.6,57.3 263.3,57.3 264,57.3 264.6,57.3 265.3,57.3 266,57.3 266.6,57.3 267.3,57.3 268,57.3 268.7,57.3 269.4,57.3 270,57.3 270.7,57.3 271.4,57.3 272,57.3 272.7,57.3 273.4,57.3 274.1,57.3 274.8,57.3 275.4,57.3 276.1,57.3 276.8,57.3 277.4,57.3 278.1,57.3 278.8,57.3 279.5,57.3 280.2,57.3 280.8,57.3 281.5,57.3 282.2,57.3 282.8,57.3 283.5,57.3 284.2,57.3 284.9,57.3 285.6,57.3 286.2,57.3 286.9,57.3 287.6,57.3 288.2,57.3 288.9,57.3 289.6,57.3 290.3,57.3 291,57.3 291.6,57.3 292.3,57.3 293,57.3 293.6,57.3 294.3,57.3 295,57.3 295.7,57.3 296.4,57.3 297,57.3 297.7,57.3 298.4,57.3 299,57.3 299.7,57.3 300.4,57.3 301.1,57.3 301.8,57.3 302.4,57.3 303.1,57.3 303.8,57.3 304.5,57.3 305.1,57.3 305.8,57.3 306.5,57.3 307.2,57.3 307.8,57.3 308.5,57.3 309.2,57.3 309.8,57.3 310.5,57.3 311.2,57.3 311.9,57.3 312.6,57.3 313.2,57.3 313.9,57.3 314.6,57.3 315.2,57.3 315.9,57.3 316.6,57.3 317.3,57.3 318,57.3 318.6,57.3 319.3,57.3 320,57.3 320.6,57.3 321.3,57.3 322,57.3" fill="none" style="stroke:var(--fg-2);stroke-width:1.8;stroke-linejoin:round;stroke-dasharray:5 4"/>
<polyline points="52,143.6 52.7,143.6 53.4,143.6 54,143.6 54.7,143.6 55.4,143.6 56,143.6 56.7,143.6 57.4,143.6 58.1,143.6 58.8,143.6 59.4,143.6 60.1,143.6 60.8,143.6 61.5,143.6 62.1,143.6 62.8,143.6 63.5,143.6 64.1,143.6 64.8,143.6 65.5,143.6 66.2,143.6 66.8,143.6 67.5,143.6 68.2,143.6 68.9,143.6 69.6,143.6 70.2,143.6 70.9,143.6 71.6,143.6 72.2,143.6 72.9,143.6 73.6,143.6 74.3,143.6 75,143.6 75.6,143.6 76.3,143.6 77,143.6 77.6,143.6 78.3,143.6 79,143.6 79.7,143.6 80.4,143.6 81,143.6 81.7,143.6 82.4,143.6 83,143.6 83.7,143.6 84.4,143.6 85.1,143.6 85.8,143.6 86.4,143.6 87.1,143.6 87.8,143.6 88.4,143.6 89.1,143.6 89.8,143.6 90.5,143.6 91.2,143.6 91.8,143.6 92.5,143.6 93.2,143.6 93.9,143.6 94.5,143.6 95.2,143.6 95.9,143.6 96.6,143.6 97.2,143.6 97.9,143.6 98.6,143.6 99.3,143.6 99.9,143.6 100.6,143.6 101.3,143.6 102,143.6 102.6,143.6 103.3,143.6 104,143.6 104.6,143.6 105.3,143.6 106,143.6 106.7,143.6 107.4,143.6 108,143.6 108.7,143.6 109.4,143.6 110,143.6 110.7,143.6 111.4,143.6 112.1,143.6 112.8,143.6 113.4,143.6 114.1,143.6 114.8,143.6 115.4,143.6 116.1,143.6 116.8,143.6 117.5,143.6 118.2,143.6 118.8,143.6 119.5,143.6 120.2,143.6 120.8,143.6 121.5,143.6 122.2,143.6 122.9,143.6 123.6,143.6 124.2,143.6 124.9,143.6 125.6,143.6 126.2,143.6 126.9,143.6 127.6,143.6 128.3,143.6 129,143.6 129.6,143.6 130.3,143.6 131,143.6 131.6,143.6 132.3,143.6 133,143.6 133.7,143.6 134.4,143.6 135,143.6 135.7,143.6 136.4,143.6 137,143.6 137.7,143.6 138.4,143.6 139.1,143.6 139.8,143.6 140.4,143.6 141.1,143.6 141.8,143.6 142.4,143.6 143.1,143.6 143.8,143.6 144.5,143.6 145.2,143.6 145.8,143.6 146.5,143.6 147.2,143.6 147.8,143.6 148.5,143.6 149.2,143.6 149.9,143.6 150.6,143.6 151.2,143.6 151.9,143.6 152.6,143.6 153.2,143.6 153.9,143.6 154.6,143.6 155.3,143.6 156,143.6 156.6,143.6 157.3,143.6 158,143.6 158.6,143.6 159.3,143.6 160,143.6 160.7,143.6 161.4,143.6 162,143.6 162.7,143.6 163.4,143.6 164,143.6 164.7,143.6 165.4,143.6 166.1,143.6 166.8,143.6 167.4,143.6 168.1,143.6 168.8,143.6 169.4,143.6 170.1,143.6 170.8,143.6 171.5,143.6 172.2,143.6 172.8,143.6 173.5,143.6 174.2,143.6 174.9,143.6 175.5,143.6 176.2,143.6 176.9,143.6 177.6,143.6 178.2,143.6 178.9,143.6 179.6,143.6 180.2,143.6 180.9,143.6 181.6,143.6 182.3,143.6 183,143.6 183.6,143.6 184.3,143.6 185,143.6 185.6,143.6 186.3,143.6 187,143.6 187.7,143.6 188.4,143.6 189,143.6 189.7,143.6 190.4,143.6 191,143.6 191.7,143.6 192.4,143.6 193.1,143.6 193.8,143.6 194.4,143.6 195.1,143.6 195.8,143.6 196.5,143.6 197.1,143.6 197.8,143.6 198.5,143.6 199.2,143.6 199.8,143.6 200.5,143.6 201.2,143.6 201.9,143.6 202.5,143.6 203.2,143.6 203.9,143.6 204.6,143.6 205.2,143.6 205.9,143.6 206.6,143.6 207.3,143.6 207.9,143.6 208.6,143.6 209.3,143.6 210,143.6 210.6,143.6 211.3,143.6 212,143.6 212.6,143.6 213.3,143.6 214,143.6 214.7,143.6 215.4,143.6 216,143.6 216.7,143.6 217.4,143.6 218,143.6 218.7,143.6 219.4,143.6 220.1,143.6 220.8,143.6 221.4,143.6 222.1,143.6 222.8,143.6 223.4,143.6 224.1,143.6 224.8,143.6 225.5,143.6 226.2,143.6 226.8,143.6 227.5,143.6 228.2,143.6 228.8,143.6 229.5,143.6 230.2,143.6 230.9,143.6 231.6,143.6 232.2,143.6 232.9,143.6 233.6,143.6 234.2,143.6 234.9,143.6 235.6,143.6 236.3,143.6 237,143.6 237.6,143.6 238.3,143.6 239,143.6 239.6,143.6 240.3,143.6 241,143.6 241.7,143.6 242.4,143.6 243,143.6 243.7,143.6 244.4,143.6 245,143.6 245.7,143.6 246.4,143.6 247.1,143.6 247.8,143.6 248.4,143.6 249.1,143.6 249.8,143.6 250.4,143.6 251.1,143.6 251.8,143.6 252.5,143.6 253.2,143.6 253.8,143.6 254.5,143.6 255.2,143.6 255.8,143.6 256.5,143.6 257.2,143.6 257.9,143.6 258.6,143.6 259.2,143.6 259.9,143.6 260.6,143.6 261.2,143.6 261.9,143.6 262.6,143.6 263.3,143.6 264,143.6 264.6,143.6 265.3,143.6 266,143.6 266.6,143.6 267.3,143.6 268,143.6 268.7,143.6 269.4,143.6 270,143.6 270.7,143.6 271.4,143.6 272,143.6 272.7,143.6 273.4,143.6 274.1,143.6 274.8,143.6 275.4,143.6 276.1,143.6 276.8,143.6 277.4,143.6 278.1,143.6 278.8,143.6 279.5,143.6 280.2,143.6 280.8,143.6 281.5,143.6 282.2,143.6 282.8,143.6 283.5,143.6 284.2,143.6 284.9,143.6 285.6,143.6 286.2,143.6 286.9,143.6 287.6,143.6 288.2,143.6 288.9,143.6 289.6,143.6 290.3,143.6 291,143.6 291.6,143.6 292.3,143.6 293,143.6 293.6,143.6 294.3,143.6 295,143.6 295.7,143.6 296.4,143.6 297,143.6 297.7,143.6 298.4,143.6 299,143.6 299.7,143.6 300.4,143.6 301.1,143.6 301.8,143.6 302.4,143.6 303.1,143.6 303.8,143.6 304.5,143.6 305.1,143.6 305.8,143.6 306.5,143.6 307.2,143.6 307.8,143.6 308.5,143.6 309.2,143.6 309.8,143.6 310.5,143.6 311.2,143.6 311.9,143.6 312.6,143.6 313.2,143.6 313.9,143.6 314.6,143.6 315.2,143.6 315.9,143.6 316.6,143.6 317.3,143.6 318,143.6 318.6,143.6 319.3,143.6 320,143.6 320.6,143.6 321.3,143.6 322,143.6" fill="none" style="stroke:var(--yellow-ink);stroke-width:1.8;stroke-linejoin:round;stroke-dasharray:2 3"/>
<polyline points="52,230 52.7,230 53.4,230 54,230 54.7,230 55.4,230 56,230 56.7,230 57.4,230 58.1,230 58.8,230 59.4,230 60.1,230 60.8,230 61.5,230 62.1,230 62.8,230 63.5,230 64.1,230 64.8,230 65.5,230 66.2,230 66.8,230 67.5,230 68.2,230 68.9,230 69.6,230 70.2,230 70.9,229.9 71.6,229.9 72.2,229.9 72.9,229.9 73.6,229.9 74.3,229.9 75,229.9 75.6,229.9 76.3,229.9 77,229.9 77.6,229.9 78.3,229.9 79,229.9 79.7,229.9 80.4,229.9 81,229.9 81.7,229.8 82.4,229.8 83,229.8 83.7,229.8 84.4,229.8 85.1,229.8 85.8,229.8 86.4,229.8 87.1,229.7 87.8,229.7 88.4,229.7 89.1,229.7 89.8,229.7 90.5,229.6 91.2,229.6 91.8,229.6 92.5,229.6 93.2,229.5 93.9,229.5 94.5,229.5 95.2,229.4 95.9,229.4 96.6,229.4 97.2,229.3 97.9,229.3 98.6,229.2 99.3,229.2 99.9,229.1 100.6,229.1 101.3,229 102,229 102.6,228.9 103.3,228.9 104,228.8 104.6,228.7 105.3,228.7 106,228.6 106.7,228.5 107.4,228.4 108,228.3 108.7,228.2 109.4,228.1 110,228 110.7,227.9 111.4,227.8 112.1,227.7 112.8,227.6 113.4,227.5 114.1,227.3 114.8,227.2 115.4,227.1 116.1,226.9 116.8,226.8 117.5,226.6 118.2,226.4 118.8,226.3 119.5,226.1 120.2,225.9 120.8,225.7 121.5,225.5 122.2,225.3 122.9,225 123.6,224.8 124.2,224.6 124.9,224.3 125.6,224.1 126.2,223.8 126.9,223.5 127.6,223.2 128.3,222.9 129,222.6 129.6,222.3 130.3,222 131,221.6 131.6,221.3 132.3,220.9 133,220.5 133.7,220.1 134.4,219.7 135,219.3 135.7,218.9 136.4,218.5 137,218 137.7,217.5 138.4,217.1 139.1,216.6 139.8,216.1 140.4,215.5 141.1,215 141.8,214.4 142.4,213.9 143.1,213.3 143.8,212.7 144.5,212.1 145.2,211.4 145.8,210.8 146.5,210.1 147.2,209.4 147.8,208.8 148.5,208 149.2,207.3 149.9,206.6 150.6,205.8 151.2,205 151.9,204.2 152.6,203.4 153.2,202.6 153.9,201.8 154.6,200.9 155.3,200 156,199.1 156.6,198.2 157.3,197.3 158,196.3 158.6,195.4 159.3,194.4 160,193.4 160.7,192.4 161.4,191.4 162,190.3 162.7,189.3 163.4,188.2 164,187.1 164.7,186 165.4,184.9 166.1,183.8 166.8,182.6 167.4,181.5 168.1,180.3 168.8,179.1 169.4,177.9 170.1,176.7 170.8,175.5 171.5,174.3 172.2,173 172.8,171.7 173.5,170.5 174.2,169.2 174.9,167.9 175.5,166.6 176.2,165.3 176.9,164 177.6,162.7 178.2,161.4 178.9,160 179.6,158.7 180.2,157.3 180.9,156 181.6,154.6 182.3,153.3 183,151.9 183.6,150.5 184.3,149.1 185,147.8 185.6,146.4 186.3,145 187,143.6 187.7,142.3 188.4,140.9 189,139.5 189.7,138.1 190.4,136.8 191,135.4 191.7,134 192.4,132.7 193.1,131.3 193.8,129.9 194.4,128.6 195.1,127.3 195.8,125.9 196.5,124.6 197.1,123.3 197.8,122 198.5,120.7 199.2,119.4 199.8,118.1 200.5,116.8 201.2,115.5 201.9,114.3 202.5,113 203.2,111.8 203.9,110.6 204.6,109.4 205.2,108.2 205.9,107 206.6,105.8 207.3,104.6 207.9,103.5 208.6,102.4 209.3,101.3 210,100.2 210.6,99.1 211.3,98 212,96.9 212.6,95.9 213.3,94.9 214,93.9 214.7,92.9 215.4,91.9 216,90.9 216.7,90 217.4,89.1 218,88.2 218.7,87.3 219.4,86.4 220.1,85.5 220.8,84.7 221.4,83.8 222.1,83 222.8,82.2 223.4,81.5 224.1,80.7 224.8,80 225.5,79.2 226.2,78.5 226.8,77.8 227.5,77.1 228.2,76.5 228.8,75.8 229.5,75.2 230.2,74.6 230.9,74 231.6,73.4 232.2,72.8 232.9,72.3 233.6,71.7 234.2,71.2 234.9,70.7 235.6,70.2 236.3,69.7 237,69.3 237.6,68.8 238.3,68.4 239,67.9 239.6,67.5 240.3,67.1 241,66.7 241.7,66.4 242.4,66 243,65.6 243.7,65.3 244.4,65 245,64.7 245.7,64.3 246.4,64 247.1,63.8 247.8,63.5 248.4,63.2 249.1,63 249.8,62.7 250.4,62.5 251.1,62.2 251.8,62 252.5,61.8 253.2,61.6 253.8,61.4 254.5,61.2 255.2,61 255.8,60.8 256.5,60.7 257.2,60.5 257.9,60.4 258.6,60.2 259.2,60.1 259.9,59.9 260.6,59.8 261.2,59.7 261.9,59.6 262.6,59.4 263.3,59.3 264,59.2 264.6,59.1 265.3,59 266,58.9 266.6,58.9 267.3,58.8 268,58.7 268.7,58.6 269.4,58.5 270,58.5 270.7,58.4 271.4,58.3 272,58.3 272.7,58.2 273.4,58.2 274.1,58.1 274.8,58.1 275.4,58 276.1,58 276.8,57.9 277.4,57.9 278.1,57.9 278.8,57.8 279.5,57.8 280.2,57.8 280.8,57.7 281.5,57.7 282.2,57.7 282.8,57.7 283.5,57.6 284.2,57.6 284.9,57.6 285.6,57.6 286.2,57.6 286.9,57.5 287.6,57.5 288.2,57.5 288.9,57.5 289.6,57.5 290.3,57.5 291,57.5 291.6,57.4 292.3,57.4 293,57.4 293.6,57.4 294.3,57.4 295,57.4 295.7,57.4 296.4,57.4 297,57.4 297.7,57.4 298.4,57.4 299,57.4 299.7,57.3 300.4,57.3 301.1,57.3 301.8,57.3 302.4,57.3 303.1,57.3 303.8,57.3 304.5,57.3 305.1,57.3 305.8,57.3 306.5,57.3 307.2,57.3 307.8,57.3 308.5,57.3 309.2,57.3 309.8,57.3 310.5,57.3 311.2,57.3 311.9,57.3 312.6,57.3 313.2,57.3 313.9,57.3 314.6,57.3 315.2,57.3 315.9,57.3 316.6,57.3 317.3,57.3 318,57.3 318.6,57.3 319.3,57.3 320,57.3 320.6,57.3 321.3,57.3 322,57.3" fill="none" style="stroke:var(--blue-ink);stroke-width:2.8;stroke-linejoin:round"/>
<circle cx="220.8" cy="84.7" r="4" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="228.8" y="102.7" text-anchor="start" style="fill:var(--blue-ink);font-size:10.5px;font-weight:700">Φ(1) = 0.841</text>
<text x="58" y="137.6" text-anchor="start" style="fill:var(--yellow-ink);font-size:10.5px;font-weight:700">dropout: 0.5</text>
<text x="58" y="51.3" text-anchor="start" style="fill:var(--fg-2);font-size:10.5px;font-weight:700">ReLU: step</text>
<text x="523" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">expected output E[x·m]</text>
<line x1="388" y1="205.2" x2="658" y2="205.2" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="388" y1="163.9" x2="658" y2="163.9" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="388" y1="122.6" x2="658" y2="122.6" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="388" y1="81.3" x2="658" y2="81.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="388" y1="40" x2="658" y2="40" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="388" y1="40" x2="388" y2="230" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="455.5" y1="40" x2="455.5" y2="230" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="523" y1="40" x2="523" y2="230" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="590.5" y1="40" x2="590.5" y2="230" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="658" y1="40" x2="658" y2="230" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="388" y1="205.2" x2="658" y2="205.2" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="388" y1="230" x2="658" y2="230" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="388" y1="40" x2="388" y2="230" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="388" y="245" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">-4</text>
<text x="455.5" y="245" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">-2</text>
<text x="523" y="245" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="590.5" y="245" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="658" y="245" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">4</text>
<text x="381" y="209.2" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="381" y="167.9" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="381" y="126.6" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="381" y="85.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">3</text>
<text x="381" y="44" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">4</text>
<text x="523" y="261" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">x</text>
<polyline points="388,205.2 388.7,205.2 389.4,205.2 390,205.2 390.7,205.2 391.4,205.2 392,205.2 392.7,205.2 393.4,205.2 394.1,205.2 394.8,205.2 395.4,205.2 396.1,205.2 396.8,205.2 397.4,205.2 398.1,205.2 398.8,205.2 399.5,205.2 400.2,205.2 400.8,205.2 401.5,205.2 402.2,205.2 402.8,205.2 403.5,205.2 404.2,205.2 404.9,205.2 405.6,205.2 406.2,205.2 406.9,205.2 407.6,205.2 408.2,205.2 408.9,205.2 409.6,205.2 410.3,205.2 411,205.2 411.6,205.2 412.3,205.2 413,205.2 413.6,205.2 414.3,205.2 415,205.2 415.7,205.2 416.4,205.2 417,205.2 417.7,205.2 418.4,205.2 419,205.2 419.7,205.2 420.4,205.2 421.1,205.2 421.8,205.2 422.4,205.2 423.1,205.2 423.8,205.2 424.4,205.2 425.1,205.2 425.8,205.2 426.5,205.2 427.2,205.2 427.8,205.2 428.5,205.2 429.2,205.2 429.8,205.2 430.5,205.2 431.2,205.2 431.9,205.2 432.6,205.2 433.2,205.2 433.9,205.2 434.6,205.2 435.2,205.2 435.9,205.2 436.6,205.2 437.3,205.2 438,205.2 438.6,205.2 439.3,205.2 440,205.2 440.6,205.2 441.3,205.2 442,205.2 442.7,205.2 443.4,205.2 444,205.2 444.7,205.2 445.4,205.2 446,205.2 446.7,205.2 447.4,205.2 448.1,205.2 448.8,205.2 449.4,205.2 450.1,205.2 450.8,205.2 451.4,205.2 452.1,205.2 452.8,205.2 453.5,205.2 454.2,205.2 454.8,205.2 455.5,205.2 456.2,205.2 456.8,205.2 457.5,205.2 458.2,205.2 458.9,205.2 459.6,205.2 460.2,205.2 460.9,205.2 461.6,205.2 462.2,205.2 462.9,205.2 463.6,205.2 464.3,205.2 465,205.2 465.6,205.2 466.3,205.2 467,205.2 467.6,205.2 468.3,205.2 469,205.2 469.7,205.2 470.4,205.2 471,205.2 471.7,205.2 472.4,205.2 473,205.2 473.7,205.2 474.4,205.2 475.1,205.2 475.8,205.2 476.4,205.2 477.1,205.2 477.8,205.2 478.4,205.2 479.1,205.2 479.8,205.2 480.5,205.2 481.2,205.2 481.8,205.2 482.5,205.2 483.2,205.2 483.8,205.2 484.5,205.2 485.2,205.2 485.9,205.2 486.6,205.2 487.2,205.2 487.9,205.2 488.6,205.2 489.2,205.2 489.9,205.2 490.6,205.2 491.3,205.2 492,205.2 492.6,205.2 493.3,205.2 494,205.2 494.6,205.2 495.3,205.2 496,205.2 496.7,205.2 497.4,205.2 498,205.2 498.7,205.2 499.4,205.2 500,205.2 500.7,205.2 501.4,205.2 502.1,205.2 502.8,205.2 503.4,205.2 504.1,205.2 504.8,205.2 505.4,205.2 506.1,205.2 506.8,205.2 507.5,205.2 508.2,205.2 508.8,205.2 509.5,205.2 510.2,205.2 510.8,205.2 511.5,205.2 512.2,205.2 512.9,205.2 513.6,205.2 514.2,205.2 514.9,205.2 515.6,205.2 516.2,205.2 516.9,205.2 517.6,205.2 518.3,205.2 519,205.2 519.6,205.2 520.3,205.2 521,205.2 521.6,205.2 522.3,205.2 523,205.2 523.7,204.4 524.4,203.6 525,202.7 525.7,201.9 526.4,201.1 527,200.3 527.7,199.4 528.4,198.6 529.1,197.8 529.8,197 530.4,196.1 531.1,195.3 531.8,194.5 532.4,193.7 533.1,192.8 533.8,192 534.5,191.2 535.2,190.3 535.8,189.5 536.5,188.7 537.2,187.9 537.8,187 538.5,186.2 539.2,185.4 539.9,184.6 540.6,183.7 541.2,182.9 541.9,182.1 542.6,181.3 543.2,180.4 543.9,179.6 544.6,178.8 545.3,178 546,177.1 546.6,176.3 547.3,175.5 548,174.7 548.6,173.8 549.3,173 550,172.2 550.7,171.3 551.4,170.5 552,169.7 552.7,168.9 553.4,168 554,167.2 554.7,166.4 555.4,165.6 556.1,164.7 556.8,163.9 557.4,163.1 558.1,162.3 558.8,161.4 559.4,160.6 560.1,159.8 560.8,159 561.5,158.1 562.2,157.3 562.8,156.5 563.5,155.7 564.2,154.8 564.8,154 565.5,153.2 566.2,152.3 566.9,151.5 567.6,150.7 568.2,149.9 568.9,149 569.6,148.2 570.2,147.4 570.9,146.6 571.6,145.7 572.3,144.9 573,144.1 573.6,143.3 574.3,142.4 575,141.6 575.6,140.8 576.3,140 577,139.1 577.7,138.3 578.4,137.5 579,136.7 579.7,135.8 580.4,135 581,134.2 581.7,133.3 582.4,132.5 583.1,131.7 583.8,130.9 584.4,130 585.1,129.2 585.8,128.4 586.4,127.6 587.1,126.7 587.8,125.9 588.5,125.1 589.2,124.3 589.8,123.4 590.5,122.6 591.2,121.8 591.8,121 592.5,120.1 593.2,119.3 593.9,118.5 594.6,117.7 595.2,116.8 595.9,116 596.6,115.2 597.2,114.3 597.9,113.5 598.6,112.7 599.3,111.9 600,111 600.6,110.2 601.3,109.4 602,108.6 602.6,107.7 603.3,106.9 604,106.1 604.7,105.3 605.4,104.4 606,103.6 606.7,102.8 607.4,102 608,101.1 608.7,100.3 609.4,99.5 610.1,98.7 610.8,97.8 611.4,97 612.1,96.2 612.8,95.3 613.4,94.5 614.1,93.7 614.8,92.9 615.5,92 616.2,91.2 616.8,90.4 617.5,89.6 618.2,88.7 618.8,87.9 619.5,87.1 620.2,86.3 620.9,85.4 621.6,84.6 622.2,83.8 622.9,83 623.6,82.1 624.2,81.3 624.9,80.5 625.6,79.7 626.3,78.8 627,78 627.6,77.2 628.3,76.3 629,75.5 629.6,74.7 630.3,73.9 631,73 631.7,72.2 632.4,71.4 633,70.6 633.7,69.7 634.4,68.9 635,68.1 635.7,67.3 636.4,66.4 637.1,65.6 637.8,64.8 638.4,64 639.1,63.1 639.8,62.3 640.4,61.5 641.1,60.7 641.8,59.8 642.5,59 643.2,58.2 643.8,57.3 644.5,56.5 645.2,55.7 645.8,54.9 646.5,54 647.2,53.2 647.9,52.4 648.6,51.6 649.2,50.7 649.9,49.9 650.6,49.1 651.2,48.3 651.9,47.4 652.6,46.6 653.3,45.8 654,45 654.6,44.1 655.3,43.3 656,42.5 656.6,41.7 657.3,40.8 658,40" fill="none" style="stroke:var(--fg-2);stroke-width:1.8;stroke-linejoin:round;stroke-dasharray:5 4"/>
<polyline points="388,205.2 388.7,205.2 389.4,205.2 390,205.2 390.7,205.2 391.4,205.2 392,205.2 392.7,205.2 393.4,205.2 394.1,205.2 394.8,205.2 395.4,205.2 396.1,205.2 396.8,205.2 397.4,205.2 398.1,205.2 398.8,205.2 399.5,205.2 400.2,205.2 400.8,205.2 401.5,205.2 402.2,205.2 402.8,205.2 403.5,205.2 404.2,205.2 404.9,205.3 405.6,205.3 406.2,205.3 406.9,205.3 407.6,205.3 408.2,205.3 408.9,205.3 409.6,205.3 410.3,205.3 411,205.3 411.6,205.3 412.3,205.3 413,205.3 413.6,205.3 414.3,205.3 415,205.3 415.7,205.3 416.4,205.3 417,205.3 417.7,205.3 418.4,205.3 419,205.3 419.7,205.4 420.4,205.4 421.1,205.4 421.8,205.4 422.4,205.4 423.1,205.4 423.8,205.4 424.4,205.4 425.1,205.4 425.8,205.5 426.5,205.5 427.2,205.5 427.8,205.5 428.5,205.5 429.2,205.5 429.8,205.5 430.5,205.6 431.2,205.6 431.9,205.6 432.6,205.6 433.2,205.6 433.9,205.7 434.6,205.7 435.2,205.7 435.9,205.7 436.6,205.8 437.3,205.8 438,205.8 438.6,205.9 439.3,205.9 440,205.9 440.6,206 441.3,206 442,206 442.7,206.1 443.4,206.1 444,206.1 444.7,206.2 445.4,206.2 446,206.3 446.7,206.3 447.4,206.4 448.1,206.4 448.8,206.5 449.4,206.5 450.1,206.6 450.8,206.6 451.4,206.7 452.1,206.8 452.8,206.8 453.5,206.9 454.2,207 454.8,207 455.5,207.1 456.2,207.2 456.8,207.2 457.5,207.3 458.2,207.4 458.9,207.5 459.6,207.6 460.2,207.6 460.9,207.7 461.6,207.8 462.2,207.9 462.9,208 463.6,208.1 464.3,208.2 465,208.3 465.6,208.3 466.3,208.4 467,208.5 467.6,208.6 468.3,208.7 469,208.8 469.7,208.9 470.4,209 471,209.1 471.7,209.3 472.4,209.4 473,209.5 473.7,209.6 474.4,209.7 475.1,209.8 475.8,209.9 476.4,210 477.1,210.1 477.8,210.2 478.4,210.3 479.1,210.4 479.8,210.5 480.5,210.6 481.2,210.7 481.8,210.8 482.5,210.9 483.2,211 483.8,211.1 484.5,211.2 485.2,211.3 485.9,211.4 486.6,211.5 487.2,211.5 487.9,211.6 488.6,211.7 489.2,211.8 489.9,211.8 490.6,211.9 491.3,212 492,212 492.6,212.1 493.3,212.1 494,212.1 494.6,212.2 495.3,212.2 496,212.2 496.7,212.2 497.4,212.2 498,212.2 498.7,212.2 499.4,212.2 500,212.2 500.7,212.2 501.4,212.1 502.1,212.1 502.8,212 503.4,211.9 504.1,211.9 504.8,211.8 505.4,211.7 506.1,211.6 506.8,211.5 507.5,211.3 508.2,211.2 508.8,211.1 509.5,210.9 510.2,210.7 510.8,210.6 511.5,210.4 512.2,210.2 512.9,210 513.6,209.7 514.2,209.5 514.9,209.2 515.6,209 516.2,208.7 516.9,208.4 517.6,208.1 518.3,207.8 519,207.5 519.6,207.1 520.3,206.8 521,206.4 521.6,206 522.3,205.6 523,205.2 523.7,204.8 524.4,204.4 525,203.9 525.7,203.5 526.4,203 527,202.5 527.7,202 528.4,201.5 529.1,201 529.8,200.4 530.4,199.9 531.1,199.3 531.8,198.7 532.4,198.2 533.1,197.6 533.8,196.9 534.5,196.3 535.2,195.7 535.8,195 536.5,194.4 537.2,193.7 537.8,193 538.5,192.3 539.2,191.6 539.9,190.9 540.6,190.2 541.2,189.5 541.9,188.7 542.6,188 543.2,187.2 543.9,186.5 544.6,185.7 545.3,184.9 546,184.1 546.6,183.3 547.3,182.5 548,181.7 548.6,180.8 549.3,180 550,179.2 550.7,178.3 551.4,177.5 552,176.6 552.7,175.8 553.4,174.9 554,174 554.7,173.1 555.4,172.2 556.1,171.4 556.8,170.5 557.4,169.6 558.1,168.7 558.8,167.8 559.4,166.9 560.1,165.9 560.8,165 561.5,164.1 562.2,163.2 562.8,162.3 563.5,161.4 564.2,160.4 564.8,159.5 565.5,158.6 566.2,157.6 566.9,156.7 567.6,155.8 568.2,154.9 568.9,153.9 569.6,153 570.2,152.1 570.9,151.1 571.6,150.2 572.3,149.3 573,148.3 573.6,147.4 574.3,146.5 575,145.5 575.6,144.6 576.3,143.7 577,142.8 577.7,141.8 578.4,140.9 579,140 579.7,139.1 580.4,138.1 581,137.2 581.7,136.3 582.4,135.4 583.1,134.5 583.8,133.5 584.4,132.6 585.1,131.7 585.8,130.8 586.4,129.9 587.1,129 587.8,128.1 588.5,127.2 589.2,126.3 589.8,125.4 590.5,124.5 591.2,123.6 591.8,122.7 592.5,121.8 593.2,120.9 593.9,120 594.6,119.1 595.2,118.3 595.9,117.4 596.6,116.5 597.2,115.6 597.9,114.7 598.6,113.9 599.3,113 600,112.1 600.6,111.2 601.3,110.4 602,109.5 602.6,108.6 603.3,107.8 604,106.9 604.7,106 605.4,105.2 606,104.3 606.7,103.5 607.4,102.6 608,101.7 608.7,100.9 609.4,100 610.1,99.2 610.8,98.3 611.4,97.5 612.1,96.6 612.8,95.8 613.4,94.9 614.1,94.1 614.8,93.2 615.5,92.4 616.2,91.5 616.8,90.7 617.5,89.9 618.2,89 618.8,88.2 619.5,87.3 620.2,86.5 620.9,85.7 621.6,84.8 622.2,84 622.9,83.1 623.6,82.3 624.2,81.5 624.9,80.6 625.6,79.8 626.3,79 627,78.1 627.6,77.3 628.3,76.5 629,75.6 629.6,74.8 630.3,74 631,73.1 631.7,72.3 632.4,71.5 633,70.6 633.7,69.8 634.4,69 635,68.1 635.7,67.3 636.4,66.5 637.1,65.7 637.8,64.8 638.4,64 639.1,63.2 639.8,62.3 640.4,61.5 641.1,60.7 641.8,59.9 642.5,59 643.2,58.2 643.8,57.4 644.5,56.5 645.2,55.7 645.8,54.9 646.5,54.1 647.2,53.2 647.9,52.4 648.6,51.6 649.2,50.8 649.9,49.9 650.6,49.1 651.2,48.3 651.9,47.4 652.6,46.6 653.3,45.8 654,45 654.6,44.1 655.3,43.3 656,42.5 656.6,41.7 657.3,40.8 658,40" fill="none" style="stroke:var(--blue-ink);stroke-width:2.8;stroke-linejoin:round"/>
<polyline points="482.5,230 483.2,229.6 483.8,229.2 484.5,228.8 485.2,228.3 485.9,227.9 486.6,227.5 487.2,227.1 487.9,226.7 488.6,226.3 489.2,225.9 489.9,225.5 490.6,225 491.3,224.6 492,224.2 492.6,223.8 493.3,223.4 494,223 494.6,222.6 495.3,222.2 496,221.7 496.7,221.3 497.4,220.9 498,220.5 498.7,220.1 499.4,219.7 500,219.3 500.7,218.8 501.4,218.4 502.1,218 502.8,217.6 503.4,217.2 504.1,216.8 504.8,216.4 505.4,216 506.1,215.5 506.8,215.1 507.5,214.7 508.2,214.3 508.8,213.9 509.5,213.5 510.2,213.1 510.8,212.7 511.5,212.2 512.2,211.8 512.9,211.4 513.6,211 514.2,210.6 514.9,210.2 515.6,209.8 516.2,209.3 516.9,208.9 517.6,208.5 518.3,208.1 519,207.7 519.6,207.3 520.3,206.9 521,206.5 521.6,206 522.3,205.6 523,205.2 523.7,204.8 524.4,204.4 525,204 525.7,203.6 526.4,203.2 527,202.7 527.7,202.3 528.4,201.9 529.1,201.5 529.8,201.1 530.4,200.7 531.1,200.3 531.8,199.8 532.4,199.4 533.1,199 533.8,198.6 534.5,198.2 535.2,197.8 535.8,197.4 536.5,197 537.2,196.5 537.8,196.1 538.5,195.7 539.2,195.3 539.9,194.9 540.6,194.5 541.2,194.1 541.9,193.7 542.6,193.2 543.2,192.8 543.9,192.4 544.6,192 545.3,191.6 546,191.2 546.6,190.8 547.3,190.3 548,189.9 548.6,189.5 549.3,189.1 550,188.7 550.7,188.3 551.4,187.9 552,187.5 552.7,187 553.4,186.6 554,186.2 554.7,185.8 555.4,185.4 556.1,185 556.8,184.6 557.4,184.2 558.1,183.7 558.8,183.3 559.4,182.9 560.1,182.5 560.8,182.1 561.5,181.7 562.2,181.3 562.8,180.8 563.5,180.4 564.2,180 564.8,179.6 565.5,179.2 566.2,178.8 566.9,178.4 567.6,178 568.2,177.5 568.9,177.1 569.6,176.7 570.2,176.3 570.9,175.9 571.6,175.5 572.3,175.1 573,174.7 573.6,174.2 574.3,173.8 575,173.4 575.6,173 576.3,172.6 577,172.2 577.7,171.8 578.4,171.3 579,170.9 579.7,170.5 580.4,170.1 581,169.7 581.7,169.3 582.4,168.9 583.1,168.5 583.8,168 584.4,167.6 585.1,167.2 585.8,166.8 586.4,166.4 587.1,166 587.8,165.6 588.5,165.2 589.2,164.7 589.8,164.3 590.5,163.9 591.2,163.5 591.8,163.1 592.5,162.7 593.2,162.3 593.9,161.8 594.6,161.4 595.2,161 595.9,160.6 596.6,160.2 597.2,159.8 597.9,159.4 598.6,159 599.3,158.5 600,158.1 600.6,157.7 601.3,157.3 602,156.9 602.6,156.5 603.3,156.1 604,155.7 604.7,155.2 605.4,154.8 606,154.4 606.7,154 607.4,153.6 608,153.2 608.7,152.8 609.4,152.3 610.1,151.9 610.8,151.5 611.4,151.1 612.1,150.7 612.8,150.3 613.4,149.9 614.1,149.5 614.8,149 615.5,148.6 616.2,148.2 616.8,147.8 617.5,147.4 618.2,147 618.8,146.6 619.5,146.2 620.2,145.7 620.9,145.3 621.6,144.9 622.2,144.5 622.9,144.1 623.6,143.7 624.2,143.3 624.9,142.8 625.6,142.4 626.3,142 627,141.6 627.6,141.2 628.3,140.8 629,140.4 629.6,140 630.3,139.5 631,139.1 631.7,138.7 632.4,138.3 633,137.9 633.7,137.5 634.4,137.1 635,136.7 635.7,136.2 636.4,135.8 637.1,135.4 637.8,135 638.4,134.6 639.1,134.2 639.8,133.8 640.4,133.3 641.1,132.9 641.8,132.5 642.5,132.1 643.2,131.7 643.8,131.3 644.5,130.9 645.2,130.5 645.8,130 646.5,129.6 647.2,129.2 647.9,128.8 648.6,128.4 649.2,128 649.9,127.6 650.6,127.2 651.2,126.7 651.9,126.3 652.6,125.9 653.3,125.5 654,125.1 654.6,124.7 655.3,124.3 656,123.8 656.6,123.4 657.3,123 658,122.6" fill="none" style="stroke:var(--yellow-ink);stroke-width:1.8;stroke-linejoin:round;stroke-dasharray:2 3"/>
<circle cx="556.8" cy="170.5" r="4" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="548.8" y="164.5" text-anchor="end" style="fill:var(--blue-ink);font-size:10.5px;font-weight:700">0.841</text>
<line x1="130" y1="282" x2="152" y2="282" style="stroke:var(--fg-2);stroke-width:2.6;stroke-linecap:round;stroke-dasharray:5 4"/>
<text x="158" y="286" text-anchor="start" style="fill:var(--fg-2);font-size:11px;font-weight:600">ReLU</text>
<line x1="265" y1="282" x2="287" y2="282" style="stroke:var(--yellow-ink);stroke-width:2.6;stroke-linecap:round;stroke-dasharray:2 3"/>
<text x="293" y="286" text-anchor="start" style="fill:var(--yellow-ink);font-size:11px;font-weight:600">dropout (x/2)</text>
<line x1="400" y1="282" x2="422" y2="282" style="stroke:var(--blue-ink);stroke-width:2.6;stroke-linecap:round"/>
<text x="428" y="286" text-anchor="start" style="fill:var(--blue-ink);font-size:11px;font-weight:600">GELU: x·Φ(x)</text>
</svg>
<p class="fig-cap">Left: the probability that a unit is kept. ReLU's gate is a hard step at 0 (keep if x &gt; 0). Dropout's gate is a constant 0.5 whatever the input. GELU's gate is Φ(x), the standard normal CDF: close to 0 for very negative x, 0.5 at x = 0 and close to 1 for large x. Right: multiplying the input by its gate gives the expected output x·Φ(x), a smooth version of ReLU. Example: at x = 1 the unit is kept with probability 0.841 and the expected output is 0.841.</p>
</div>

### 7.6.2 Definitions

GELU (Gaussian Error Linear Unit) was introduced by Hendrycks and Gimpel (2016); SiLU by Elfwing et al. (2017), and the same function was rediscovered as Swish by Ramachandran et al. (2017) through an automated search.

| Name | Formula |
|---|---|
| GELU (exact) | $\mathrm{GELU}(x)=x\,\Phi(x)=\tfrac x2\big(1+\mathrm{erf}(x/\sqrt2)\big)$ |
| GELU, tanh approximation | $0.5\,x\Big(1+\tanh\big(\sqrt{2/\pi}\,(x+0.044715\,x^3)\big)\Big)$ |
| GELU, sigmoid approximation | $x\,\sigma(1.702\,x)$ |
| SiLU (Sigmoid Linear Unit) | $\mathrm{SiLU}(x)=x\,\sigma(x)$ (Elfwing et al., 2017) |
| Swish | $\mathrm{Swish}_\beta(x)=x\,\sigma(\beta x)$ (Ramachandran et al., 2017); $\beta=1$ is SiLU |

**Swish limits.** $\beta=0$: $\sigma(0)=\tfrac12$, so $\mathrm{Swish}_0(x)=x/2$, a linear function. $\beta\to\infty$: $\sigma(\beta x)\to\mathbf 1[x>0]$, so it becomes **ReLU**. So $\beta$ interpolates between linear and ReLU. Likewise $x\sigma(1.702x)$ is a sigmoid that mimics $\Phi$ (SiLU's gate is the logistic, GELU's the Gaussian CDF).

### 7.6.3 [Derivation] Derivatives

**GELU.** Product rule with $\Phi'(x)=\varphi(x)=\tfrac1{\sqrt{2\pi}}e^{-x^2/2}$:
$$\mathrm{GELU}'(x)=\Phi(x)+x\,\varphi(x).$$

**SiLU.** Product rule with $\sigma'=\sigma(1-\sigma)$:
$$\mathrm{SiLU}'(x)=\sigma(x)+x\,\sigma(x)(1-\sigma(x))=\sigma(x)\big(1+x(1-\sigma(x))\big).$$

Both equal $\tfrac12$ at $x=0$. For large positive $x$ the gate $\to1$ and the derivative $\to1$; for large negative $x$ both $\to0$ (slowly, not exactly).

### 7.6.4 Shape and properties

<div class="fig" role="img" aria-label="ReLU, GELU and SiLU and their derivatives">
<svg viewBox="0 0 700 300" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="187" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">f(x)</text>
<line x1="52" y1="205.2" x2="322" y2="205.2" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="52" y1="163.9" x2="322" y2="163.9" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="52" y1="122.6" x2="322" y2="122.6" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="52" y1="81.3" x2="322" y2="81.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="52" y1="40" x2="322" y2="40" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="52" y1="40" x2="52" y2="230" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="119.5" y1="40" x2="119.5" y2="230" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="187" y1="40" x2="187" y2="230" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="254.5" y1="40" x2="254.5" y2="230" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="322" y1="40" x2="322" y2="230" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="52" y1="205.2" x2="322" y2="205.2" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="52" y1="230" x2="322" y2="230" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="52" y1="40" x2="52" y2="230" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="52" y="245" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">-4</text>
<text x="119.5" y="245" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">-2</text>
<text x="187" y="245" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="254.5" y="245" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="322" y="245" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">4</text>
<text x="45" y="209.2" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="45" y="167.9" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="45" y="126.6" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="45" y="85.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">3</text>
<text x="45" y="44" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">4</text>
<text x="187" y="261" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">x</text>
<polyline points="52,205.2 52.7,205.2 53.4,205.2 54,205.2 54.7,205.2 55.4,205.2 56,205.2 56.7,205.2 57.4,205.2 58.1,205.2 58.8,205.2 59.4,205.2 60.1,205.2 60.8,205.2 61.5,205.2 62.1,205.2 62.8,205.2 63.5,205.2 64.1,205.2 64.8,205.2 65.5,205.2 66.2,205.2 66.8,205.2 67.5,205.2 68.2,205.2 68.9,205.2 69.6,205.2 70.2,205.2 70.9,205.2 71.6,205.2 72.2,205.2 72.9,205.2 73.6,205.2 74.3,205.2 75,205.2 75.6,205.2 76.3,205.2 77,205.2 77.6,205.2 78.3,205.2 79,205.2 79.7,205.2 80.4,205.2 81,205.2 81.7,205.2 82.4,205.2 83,205.2 83.7,205.2 84.4,205.2 85.1,205.2 85.8,205.2 86.4,205.2 87.1,205.2 87.8,205.2 88.4,205.2 89.1,205.2 89.8,205.2 90.5,205.2 91.2,205.2 91.8,205.2 92.5,205.2 93.2,205.2 93.9,205.2 94.5,205.2 95.2,205.2 95.9,205.2 96.6,205.2 97.2,205.2 97.9,205.2 98.6,205.2 99.3,205.2 99.9,205.2 100.6,205.2 101.3,205.2 102,205.2 102.6,205.2 103.3,205.2 104,205.2 104.6,205.2 105.3,205.2 106,205.2 106.7,205.2 107.4,205.2 108,205.2 108.7,205.2 109.4,205.2 110,205.2 110.7,205.2 111.4,205.2 112.1,205.2 112.8,205.2 113.4,205.2 114.1,205.2 114.8,205.2 115.4,205.2 116.1,205.2 116.8,205.2 117.5,205.2 118.2,205.2 118.8,205.2 119.5,205.2 120.2,205.2 120.8,205.2 121.5,205.2 122.2,205.2 122.9,205.2 123.6,205.2 124.2,205.2 124.9,205.2 125.6,205.2 126.2,205.2 126.9,205.2 127.6,205.2 128.3,205.2 129,205.2 129.6,205.2 130.3,205.2 131,205.2 131.6,205.2 132.3,205.2 133,205.2 133.7,205.2 134.4,205.2 135,205.2 135.7,205.2 136.4,205.2 137,205.2 137.7,205.2 138.4,205.2 139.1,205.2 139.8,205.2 140.4,205.2 141.1,205.2 141.8,205.2 142.4,205.2 143.1,205.2 143.8,205.2 144.5,205.2 145.2,205.2 145.8,205.2 146.5,205.2 147.2,205.2 147.8,205.2 148.5,205.2 149.2,205.2 149.9,205.2 150.6,205.2 151.2,205.2 151.9,205.2 152.6,205.2 153.2,205.2 153.9,205.2 154.6,205.2 155.3,205.2 156,205.2 156.6,205.2 157.3,205.2 158,205.2 158.6,205.2 159.3,205.2 160,205.2 160.7,205.2 161.4,205.2 162,205.2 162.7,205.2 163.4,205.2 164,205.2 164.7,205.2 165.4,205.2 166.1,205.2 166.8,205.2 167.4,205.2 168.1,205.2 168.8,205.2 169.4,205.2 170.1,205.2 170.8,205.2 171.5,205.2 172.2,205.2 172.8,205.2 173.5,205.2 174.2,205.2 174.9,205.2 175.5,205.2 176.2,205.2 176.9,205.2 177.6,205.2 178.2,205.2 178.9,205.2 179.6,205.2 180.2,205.2 180.9,205.2 181.6,205.2 182.3,205.2 183,205.2 183.6,205.2 184.3,205.2 185,205.2 185.6,205.2 186.3,205.2 187,205.2 187.7,204.4 188.4,203.6 189,202.7 189.7,201.9 190.4,201.1 191,200.3 191.7,199.4 192.4,198.6 193.1,197.8 193.8,197 194.4,196.1 195.1,195.3 195.8,194.5 196.5,193.7 197.1,192.8 197.8,192 198.5,191.2 199.2,190.3 199.8,189.5 200.5,188.7 201.2,187.9 201.9,187 202.5,186.2 203.2,185.4 203.9,184.6 204.6,183.7 205.2,182.9 205.9,182.1 206.6,181.3 207.3,180.4 207.9,179.6 208.6,178.8 209.3,178 210,177.1 210.6,176.3 211.3,175.5 212,174.7 212.6,173.8 213.3,173 214,172.2 214.7,171.3 215.4,170.5 216,169.7 216.7,168.9 217.4,168 218,167.2 218.7,166.4 219.4,165.6 220.1,164.7 220.8,163.9 221.4,163.1 222.1,162.3 222.8,161.4 223.4,160.6 224.1,159.8 224.8,159 225.5,158.1 226.2,157.3 226.8,156.5 227.5,155.7 228.2,154.8 228.8,154 229.5,153.2 230.2,152.3 230.9,151.5 231.6,150.7 232.2,149.9 232.9,149 233.6,148.2 234.2,147.4 234.9,146.6 235.6,145.7 236.3,144.9 237,144.1 237.6,143.3 238.3,142.4 239,141.6 239.6,140.8 240.3,140 241,139.1 241.7,138.3 242.4,137.5 243,136.7 243.7,135.8 244.4,135 245,134.2 245.7,133.3 246.4,132.5 247.1,131.7 247.8,130.9 248.4,130 249.1,129.2 249.8,128.4 250.4,127.6 251.1,126.7 251.8,125.9 252.5,125.1 253.2,124.3 253.8,123.4 254.5,122.6 255.2,121.8 255.8,121 256.5,120.1 257.2,119.3 257.9,118.5 258.6,117.7 259.2,116.8 259.9,116 260.6,115.2 261.2,114.3 261.9,113.5 262.6,112.7 263.3,111.9 264,111 264.6,110.2 265.3,109.4 266,108.6 266.6,107.7 267.3,106.9 268,106.1 268.7,105.3 269.4,104.4 270,103.6 270.7,102.8 271.4,102 272,101.1 272.7,100.3 273.4,99.5 274.1,98.7 274.8,97.8 275.4,97 276.1,96.2 276.8,95.3 277.4,94.5 278.1,93.7 278.8,92.9 279.5,92 280.2,91.2 280.8,90.4 281.5,89.6 282.2,88.7 282.8,87.9 283.5,87.1 284.2,86.3 284.9,85.4 285.6,84.6 286.2,83.8 286.9,83 287.6,82.1 288.2,81.3 288.9,80.5 289.6,79.7 290.3,78.8 291,78 291.6,77.2 292.3,76.3 293,75.5 293.6,74.7 294.3,73.9 295,73 295.7,72.2 296.4,71.4 297,70.6 297.7,69.7 298.4,68.9 299,68.1 299.7,67.3 300.4,66.4 301.1,65.6 301.8,64.8 302.4,64 303.1,63.1 303.8,62.3 304.5,61.5 305.1,60.7 305.8,59.8 306.5,59 307.2,58.2 307.8,57.3 308.5,56.5 309.2,55.7 309.8,54.9 310.5,54 311.2,53.2 311.9,52.4 312.6,51.6 313.2,50.7 313.9,49.9 314.6,49.1 315.2,48.3 315.9,47.4 316.6,46.6 317.3,45.8 318,45 318.6,44.1 319.3,43.3 320,42.5 320.6,41.7 321.3,40.8 322,40" fill="none" style="stroke:var(--fg-2);stroke-width:1.8;stroke-linejoin:round;stroke-dasharray:5 4"/>
<polyline points="52,205.2 52.7,205.2 53.4,205.2 54,205.2 54.7,205.2 55.4,205.2 56,205.2 56.7,205.2 57.4,205.2 58.1,205.2 58.8,205.2 59.4,205.2 60.1,205.2 60.8,205.2 61.5,205.2 62.1,205.2 62.8,205.2 63.5,205.2 64.1,205.2 64.8,205.2 65.5,205.2 66.2,205.2 66.8,205.2 67.5,205.2 68.2,205.2 68.9,205.3 69.6,205.3 70.2,205.3 70.9,205.3 71.6,205.3 72.2,205.3 72.9,205.3 73.6,205.3 74.3,205.3 75,205.3 75.6,205.3 76.3,205.3 77,205.3 77.6,205.3 78.3,205.3 79,205.3 79.7,205.3 80.4,205.3 81,205.3 81.7,205.3 82.4,205.3 83,205.3 83.7,205.4 84.4,205.4 85.1,205.4 85.8,205.4 86.4,205.4 87.1,205.4 87.8,205.4 88.4,205.4 89.1,205.4 89.8,205.5 90.5,205.5 91.2,205.5 91.8,205.5 92.5,205.5 93.2,205.5 93.9,205.5 94.5,205.6 95.2,205.6 95.9,205.6 96.6,205.6 97.2,205.6 97.9,205.7 98.6,205.7 99.3,205.7 99.9,205.7 100.6,205.8 101.3,205.8 102,205.8 102.6,205.9 103.3,205.9 104,205.9 104.6,206 105.3,206 106,206 106.7,206.1 107.4,206.1 108,206.1 108.7,206.2 109.4,206.2 110,206.3 110.7,206.3 111.4,206.4 112.1,206.4 112.8,206.5 113.4,206.5 114.1,206.6 114.8,206.6 115.4,206.7 116.1,206.8 116.8,206.8 117.5,206.9 118.2,207 118.8,207 119.5,207.1 120.2,207.2 120.8,207.2 121.5,207.3 122.2,207.4 122.9,207.5 123.6,207.6 124.2,207.6 124.9,207.7 125.6,207.8 126.2,207.9 126.9,208 127.6,208.1 128.3,208.2 129,208.3 129.6,208.3 130.3,208.4 131,208.5 131.6,208.6 132.3,208.7 133,208.8 133.7,208.9 134.4,209 135,209.1 135.7,209.3 136.4,209.4 137,209.5 137.7,209.6 138.4,209.7 139.1,209.8 139.8,209.9 140.4,210 141.1,210.1 141.8,210.2 142.4,210.3 143.1,210.4 143.8,210.5 144.5,210.6 145.2,210.7 145.8,210.8 146.5,210.9 147.2,211 147.8,211.1 148.5,211.2 149.2,211.3 149.9,211.4 150.6,211.5 151.2,211.5 151.9,211.6 152.6,211.7 153.2,211.8 153.9,211.8 154.6,211.9 155.3,212 156,212 156.6,212.1 157.3,212.1 158,212.1 158.6,212.2 159.3,212.2 160,212.2 160.7,212.2 161.4,212.2 162,212.2 162.7,212.2 163.4,212.2 164,212.2 164.7,212.2 165.4,212.1 166.1,212.1 166.8,212 167.4,211.9 168.1,211.9 168.8,211.8 169.4,211.7 170.1,211.6 170.8,211.5 171.5,211.3 172.2,211.2 172.8,211.1 173.5,210.9 174.2,210.7 174.9,210.6 175.5,210.4 176.2,210.2 176.9,210 177.6,209.7 178.2,209.5 178.9,209.2 179.6,209 180.2,208.7 180.9,208.4 181.6,208.1 182.3,207.8 183,207.5 183.6,207.1 184.3,206.8 185,206.4 185.6,206 186.3,205.6 187,205.2 187.7,204.8 188.4,204.4 189,203.9 189.7,203.5 190.4,203 191,202.5 191.7,202 192.4,201.5 193.1,201 193.8,200.4 194.4,199.9 195.1,199.3 195.8,198.7 196.5,198.2 197.1,197.6 197.8,196.9 198.5,196.3 199.2,195.7 199.8,195 200.5,194.4 201.2,193.7 201.9,193 202.5,192.3 203.2,191.6 203.9,190.9 204.6,190.2 205.2,189.5 205.9,188.7 206.6,188 207.3,187.2 207.9,186.5 208.6,185.7 209.3,184.9 210,184.1 210.6,183.3 211.3,182.5 212,181.7 212.6,180.8 213.3,180 214,179.2 214.7,178.3 215.4,177.5 216,176.6 216.7,175.8 217.4,174.9 218,174 218.7,173.1 219.4,172.2 220.1,171.4 220.8,170.5 221.4,169.6 222.1,168.7 222.8,167.8 223.4,166.9 224.1,165.9 224.8,165 225.5,164.1 226.2,163.2 226.8,162.3 227.5,161.4 228.2,160.4 228.8,159.5 229.5,158.6 230.2,157.6 230.9,156.7 231.6,155.8 232.2,154.9 232.9,153.9 233.6,153 234.2,152.1 234.9,151.1 235.6,150.2 236.3,149.3 237,148.3 237.6,147.4 238.3,146.5 239,145.5 239.6,144.6 240.3,143.7 241,142.8 241.7,141.8 242.4,140.9 243,140 243.7,139.1 244.4,138.1 245,137.2 245.7,136.3 246.4,135.4 247.1,134.5 247.8,133.5 248.4,132.6 249.1,131.7 249.8,130.8 250.4,129.9 251.1,129 251.8,128.1 252.5,127.2 253.2,126.3 253.8,125.4 254.5,124.5 255.2,123.6 255.8,122.7 256.5,121.8 257.2,120.9 257.9,120 258.6,119.1 259.2,118.3 259.9,117.4 260.6,116.5 261.2,115.6 261.9,114.7 262.6,113.9 263.3,113 264,112.1 264.6,111.2 265.3,110.4 266,109.5 266.6,108.6 267.3,107.8 268,106.9 268.7,106 269.4,105.2 270,104.3 270.7,103.5 271.4,102.6 272,101.7 272.7,100.9 273.4,100 274.1,99.2 274.8,98.3 275.4,97.5 276.1,96.6 276.8,95.8 277.4,94.9 278.1,94.1 278.8,93.2 279.5,92.4 280.2,91.5 280.8,90.7 281.5,89.9 282.2,89 282.8,88.2 283.5,87.3 284.2,86.5 284.9,85.7 285.6,84.8 286.2,84 286.9,83.1 287.6,82.3 288.2,81.5 288.9,80.6 289.6,79.8 290.3,79 291,78.1 291.6,77.3 292.3,76.5 293,75.6 293.6,74.8 294.3,74 295,73.1 295.7,72.3 296.4,71.5 297,70.6 297.7,69.8 298.4,69 299,68.1 299.7,67.3 300.4,66.5 301.1,65.7 301.8,64.8 302.4,64 303.1,63.2 303.8,62.3 304.5,61.5 305.1,60.7 305.8,59.9 306.5,59 307.2,58.2 307.8,57.4 308.5,56.5 309.2,55.7 309.8,54.9 310.5,54.1 311.2,53.2 311.9,52.4 312.6,51.6 313.2,50.8 313.9,49.9 314.6,49.1 315.2,48.3 315.9,47.4 316.6,46.6 317.3,45.8 318,45 318.6,44.1 319.3,43.3 320,42.5 320.6,41.7 321.3,40.8 322,40" fill="none" style="stroke:var(--blue-ink);stroke-width:2.6;stroke-linejoin:round"/>
<polyline points="52,208.2 52.7,208.2 53.4,208.3 54,208.3 54.7,208.4 55.4,208.4 56,208.5 56.7,208.5 57.4,208.6 58.1,208.6 58.8,208.7 59.4,208.7 60.1,208.8 60.8,208.8 61.5,208.9 62.1,208.9 62.8,209 63.5,209 64.1,209.1 64.8,209.1 65.5,209.2 66.2,209.2 66.8,209.3 67.5,209.3 68.2,209.4 68.9,209.5 69.6,209.5 70.2,209.6 70.9,209.6 71.6,209.7 72.2,209.8 72.9,209.8 73.6,209.9 74.3,209.9 75,210 75.6,210.1 76.3,210.1 77,210.2 77.6,210.3 78.3,210.3 79,210.4 79.7,210.5 80.4,210.5 81,210.6 81.7,210.7 82.4,210.7 83,210.8 83.7,210.9 84.4,210.9 85.1,211 85.8,211.1 86.4,211.2 87.1,211.2 87.8,211.3 88.4,211.4 89.1,211.5 89.8,211.5 90.5,211.6 91.2,211.7 91.8,211.8 92.5,211.8 93.2,211.9 93.9,212 94.5,212.1 95.2,212.2 95.9,212.2 96.6,212.3 97.2,212.4 97.9,212.5 98.6,212.6 99.3,212.6 99.9,212.7 100.6,212.8 101.3,212.9 102,213 102.6,213.1 103.3,213.1 104,213.2 104.6,213.3 105.3,213.4 106,213.5 106.7,213.5 107.4,213.6 108,213.7 108.7,213.8 109.4,213.9 110,214 110.7,214 111.4,214.1 112.1,214.2 112.8,214.3 113.4,214.4 114.1,214.4 114.8,214.5 115.4,214.6 116.1,214.7 116.8,214.8 117.5,214.8 118.2,214.9 118.8,215 119.5,215.1 120.2,215.1 120.8,215.2 121.5,215.3 122.2,215.4 122.9,215.4 123.6,215.5 124.2,215.6 124.9,215.6 125.6,215.7 126.2,215.8 126.9,215.8 127.6,215.9 128.3,215.9 129,216 129.6,216.1 130.3,216.1 131,216.2 131.6,216.2 132.3,216.3 133,216.3 133.7,216.4 134.4,216.4 135,216.4 135.7,216.5 136.4,216.5 137,216.6 137.7,216.6 138.4,216.6 139.1,216.6 139.8,216.7 140.4,216.7 141.1,216.7 141.8,216.7 142.4,216.7 143.1,216.7 143.8,216.7 144.5,216.7 145.2,216.7 145.8,216.7 146.5,216.7 147.2,216.7 147.8,216.7 148.5,216.6 149.2,216.6 149.9,216.6 150.6,216.5 151.2,216.5 151.9,216.4 152.6,216.4 153.2,216.3 153.9,216.3 154.6,216.2 155.3,216.1 156,216 156.6,216 157.3,215.9 158,215.8 158.6,215.7 159.3,215.6 160,215.5 160.7,215.3 161.4,215.2 162,215.1 162.7,215 163.4,214.8 164,214.7 164.7,214.5 165.4,214.3 166.1,214.2 166.8,214 167.4,213.8 168.1,213.6 168.8,213.4 169.4,213.2 170.1,213 170.8,212.8 171.5,212.6 172.2,212.3 172.8,212.1 173.5,211.8 174.2,211.6 174.9,211.3 175.5,211.1 176.2,210.8 176.9,210.5 177.6,210.2 178.2,209.9 178.9,209.6 179.6,209.3 180.2,208.9 180.9,208.6 181.6,208.3 182.3,207.9 183,207.5 183.6,207.2 184.3,206.8 185,206.4 185.6,206 186.3,205.6 187,205.2 187.7,204.8 188.4,204.4 189,203.9 189.7,203.5 190.4,203 191,202.6 191.7,202.1 192.4,201.6 193.1,201.2 193.8,200.7 194.4,200.2 195.1,199.7 195.8,199.2 196.5,198.6 197.1,198.1 197.8,197.6 198.5,197 199.2,196.5 199.8,195.9 200.5,195.3 201.2,194.7 201.9,194.2 202.5,193.6 203.2,193 203.9,192.4 204.6,191.7 205.2,191.1 205.9,190.5 206.6,189.9 207.3,189.2 207.9,188.6 208.6,187.9 209.3,187.2 210,186.6 210.6,185.9 211.3,185.2 212,184.5 212.6,183.8 213.3,183.1 214,182.4 214.7,181.7 215.4,181 216,180.3 216.7,179.5 217.4,178.8 218,178 218.7,177.3 219.4,176.5 220.1,175.8 220.8,175 221.4,174.3 222.1,173.5 222.8,172.7 223.4,171.9 224.1,171.1 224.8,170.3 225.5,169.5 226.2,168.7 226.8,167.9 227.5,167.1 228.2,166.3 228.8,165.5 229.5,164.7 230.2,163.8 230.9,163 231.6,162.2 232.2,161.4 232.9,160.5 233.6,159.7 234.2,158.8 234.9,158 235.6,157.1 236.3,156.3 237,155.4 237.6,154.6 238.3,153.7 239,152.8 239.6,152 240.3,151.1 241,150.2 241.7,149.4 242.4,148.5 243,147.6 243.7,146.7 244.4,145.8 245,145 245.7,144.1 246.4,143.2 247.1,142.3 247.8,141.4 248.4,140.5 249.1,139.6 249.8,138.7 250.4,137.8 251.1,136.9 251.8,136.1 252.5,135.2 253.2,134.3 253.8,133.4 254.5,132.5 255.2,131.6 255.8,130.7 256.5,129.7 257.2,128.8 257.9,127.9 258.6,127 259.2,126.1 259.9,125.2 260.6,124.3 261.2,123.4 261.9,122.5 262.6,121.6 263.3,120.7 264,119.8 264.6,118.9 265.3,118 266,117.1 266.6,116.1 267.3,115.2 268,114.3 268.7,113.4 269.4,112.5 270,111.6 270.7,110.7 271.4,109.8 272,108.9 272.7,108 273.4,107.1 274.1,106.2 274.8,105.3 275.4,104.3 276.1,103.4 276.8,102.5 277.4,101.6 278.1,100.7 278.8,99.8 279.5,98.9 280.2,98 280.8,97.1 281.5,96.2 282.2,95.3 282.8,94.4 283.5,93.5 284.2,92.6 284.9,91.7 285.6,90.8 286.2,89.9 286.9,89 287.6,88.1 288.2,87.2 288.9,86.3 289.6,85.4 290.3,84.5 291,83.6 291.6,82.7 292.3,81.8 293,80.9 293.6,80 294.3,79.1 295,78.2 295.7,77.3 296.4,76.4 297,75.5 297.7,74.7 298.4,73.8 299,72.9 299.7,72 300.4,71.1 301.1,70.2 301.8,69.3 302.4,68.4 303.1,67.5 303.8,66.7 304.5,65.8 305.1,64.9 305.8,64 306.5,63.1 307.2,62.2 307.8,61.4 308.5,60.5 309.2,59.6 309.8,58.7 310.5,57.8 311.2,57 311.9,56.1 312.6,55.2 313.2,54.3 313.9,53.4 314.6,52.6 315.2,51.7 315.9,50.8 316.6,49.9 317.3,49.1 318,48.2 318.6,47.3 319.3,46.5 320,45.6 320.6,44.7 321.3,43.8 322,43" fill="none" style="stroke:var(--green-ink);stroke-width:2.6;stroke-linejoin:round"/>
<circle cx="143.9" cy="216.7" r="3.8" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="161.6" cy="212.2" r="3.8" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="523" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">f′(x)</text>
<line x1="388" y1="192" x2="658" y2="192" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="388" y1="128.7" x2="658" y2="128.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="388" y1="65.3" x2="658" y2="65.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="388" y1="40" x2="388" y2="230" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="455.5" y1="40" x2="455.5" y2="230" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="523" y1="40" x2="523" y2="230" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="590.5" y1="40" x2="590.5" y2="230" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="658" y1="40" x2="658" y2="230" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="388" y1="192" x2="658" y2="192" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="388" y1="230" x2="658" y2="230" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="388" y1="40" x2="388" y2="230" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="388" y="245" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">-4</text>
<text x="455.5" y="245" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">-2</text>
<text x="523" y="245" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="590.5" y="245" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="658" y="245" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">4</text>
<text x="381" y="196" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="381" y="132.7" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.5</text>
<text x="381" y="69.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="523" y="261" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">x</text>
<polyline points="388,192 388.7,192 389.4,192 390,192 390.7,192 391.4,192 392,192 392.7,192 393.4,192 394.1,192 394.8,192 395.4,192 396.1,192 396.8,192 397.4,192 398.1,192 398.8,192 399.5,192 400.2,192 400.8,192 401.5,192 402.2,192 402.8,192 403.5,192 404.2,192 404.9,192 405.6,192 406.2,192 406.9,192 407.6,192 408.2,192 408.9,192 409.6,192 410.3,192 411,192 411.6,192 412.3,192 413,192 413.6,192 414.3,192 415,192 415.7,192 416.4,192 417,192 417.7,192 418.4,192 419,192 419.7,192 420.4,192 421.1,192 421.8,192 422.4,192 423.1,192 423.8,192 424.4,192 425.1,192 425.8,192 426.5,192 427.2,192 427.8,192 428.5,192 429.2,192 429.8,192 430.5,192 431.2,192 431.9,192 432.6,192 433.2,192 433.9,192 434.6,192 435.2,192 435.9,192 436.6,192 437.3,192 438,192 438.6,192 439.3,192 440,192 440.6,192 441.3,192 442,192 442.7,192 443.4,192 444,192 444.7,192 445.4,192 446,192 446.7,192 447.4,192 448.1,192 448.8,192 449.4,192 450.1,192 450.8,192 451.4,192 452.1,192 452.8,192 453.5,192 454.2,192 454.8,192 455.5,192 456.2,192 456.8,192 457.5,192 458.2,192 458.9,192 459.6,192 460.2,192 460.9,192 461.6,192 462.2,192 462.9,192 463.6,192 464.3,192 465,192 465.6,192 466.3,192 467,192 467.6,192 468.3,192 469,192 469.7,192 470.4,192 471,192 471.7,192 472.4,192 473,192 473.7,192 474.4,192 475.1,192 475.8,192 476.4,192 477.1,192 477.8,192 478.4,192 479.1,192 479.8,192 480.5,192 481.2,192 481.8,192 482.5,192 483.2,192 483.8,192 484.5,192 485.2,192 485.9,192 486.6,192 487.2,192 487.9,192 488.6,192 489.2,192 489.9,192 490.6,192 491.3,192 492,192 492.6,192 493.3,192 494,192 494.6,192 495.3,192 496,192 496.7,192 497.4,192 498,192 498.7,192 499.4,192 500,192 500.7,192 501.4,192 502.1,192 502.8,192 503.4,192 504.1,192 504.8,192 505.4,192 506.1,192 506.8,192 507.5,192 508.2,192 508.8,192 509.5,192 510.2,192 510.8,192 511.5,192 512.2,192 512.9,192 513.6,192 514.2,192 514.9,192 515.6,192 516.2,192 516.9,192 517.6,192 518.3,192 519,192 519.6,192 520.3,192 521,192 521.6,192 522.3,192 523,192 523.7,65.3 524.4,65.3 525,65.3 525.7,65.3 526.4,65.3 527,65.3 527.7,65.3 528.4,65.3 529.1,65.3 529.8,65.3 530.4,65.3 531.1,65.3 531.8,65.3 532.4,65.3 533.1,65.3 533.8,65.3 534.5,65.3 535.2,65.3 535.8,65.3 536.5,65.3 537.2,65.3 537.8,65.3 538.5,65.3 539.2,65.3 539.9,65.3 540.6,65.3 541.2,65.3 541.9,65.3 542.6,65.3 543.2,65.3 543.9,65.3 544.6,65.3 545.3,65.3 546,65.3 546.6,65.3 547.3,65.3 548,65.3 548.6,65.3 549.3,65.3 550,65.3 550.7,65.3 551.4,65.3 552,65.3 552.7,65.3 553.4,65.3 554,65.3 554.7,65.3 555.4,65.3 556.1,65.3 556.8,65.3 557.4,65.3 558.1,65.3 558.8,65.3 559.4,65.3 560.1,65.3 560.8,65.3 561.5,65.3 562.2,65.3 562.8,65.3 563.5,65.3 564.2,65.3 564.8,65.3 565.5,65.3 566.2,65.3 566.9,65.3 567.6,65.3 568.2,65.3 568.9,65.3 569.6,65.3 570.2,65.3 570.9,65.3 571.6,65.3 572.3,65.3 573,65.3 573.6,65.3 574.3,65.3 575,65.3 575.6,65.3 576.3,65.3 577,65.3 577.7,65.3 578.4,65.3 579,65.3 579.7,65.3 580.4,65.3 581,65.3 581.7,65.3 582.4,65.3 583.1,65.3 583.8,65.3 584.4,65.3 585.1,65.3 585.8,65.3 586.4,65.3 587.1,65.3 587.8,65.3 588.5,65.3 589.2,65.3 589.8,65.3 590.5,65.3 591.2,65.3 591.8,65.3 592.5,65.3 593.2,65.3 593.9,65.3 594.6,65.3 595.2,65.3 595.9,65.3 596.6,65.3 597.2,65.3 597.9,65.3 598.6,65.3 599.3,65.3 600,65.3 600.6,65.3 601.3,65.3 602,65.3 602.6,65.3 603.3,65.3 604,65.3 604.7,65.3 605.4,65.3 606,65.3 606.7,65.3 607.4,65.3 608,65.3 608.7,65.3 609.4,65.3 610.1,65.3 610.8,65.3 611.4,65.3 612.1,65.3 612.8,65.3 613.4,65.3 614.1,65.3 614.8,65.3 615.5,65.3 616.2,65.3 616.8,65.3 617.5,65.3 618.2,65.3 618.8,65.3 619.5,65.3 620.2,65.3 620.9,65.3 621.6,65.3 622.2,65.3 622.9,65.3 623.6,65.3 624.2,65.3 624.9,65.3 625.6,65.3 626.3,65.3 627,65.3 627.6,65.3 628.3,65.3 629,65.3 629.6,65.3 630.3,65.3 631,65.3 631.7,65.3 632.4,65.3 633,65.3 633.7,65.3 634.4,65.3 635,65.3 635.7,65.3 636.4,65.3 637.1,65.3 637.8,65.3 638.4,65.3 639.1,65.3 639.8,65.3 640.4,65.3 641.1,65.3 641.8,65.3 642.5,65.3 643.2,65.3 643.8,65.3 644.5,65.3 645.2,65.3 645.8,65.3 646.5,65.3 647.2,65.3 647.9,65.3 648.6,65.3 649.2,65.3 649.9,65.3 650.6,65.3 651.2,65.3 651.9,65.3 652.6,65.3 653.3,65.3 654,65.3 654.6,65.3 655.3,65.3 656,65.3 656.6,65.3 657.3,65.3 658,65.3" fill="none" style="stroke:var(--fg-2);stroke-width:1.8;stroke-linejoin:round;stroke-dasharray:5 4"/>
<polyline points="388,192.1 388.7,192.1 389.4,192.1 390,192.1 390.7,192.1 391.4,192.1 392,192.1 392.7,192.1 393.4,192.1 394.1,192.1 394.8,192.1 395.4,192.1 396.1,192.2 396.8,192.2 397.4,192.2 398.1,192.2 398.8,192.2 399.5,192.2 400.2,192.2 400.8,192.2 401.5,192.3 402.2,192.3 402.8,192.3 403.5,192.3 404.2,192.3 404.9,192.4 405.6,192.4 406.2,192.4 406.9,192.4 407.6,192.5 408.2,192.5 408.9,192.5 409.6,192.6 410.3,192.6 411,192.6 411.6,192.7 412.3,192.7 413,192.7 413.6,192.8 414.3,192.8 415,192.9 415.7,192.9 416.4,193 417,193 417.7,193.1 418.4,193.2 419,193.2 419.7,193.3 420.4,193.4 421.1,193.4 421.8,193.5 422.4,193.6 423.1,193.7 423.8,193.8 424.4,193.9 425.1,194 425.8,194 426.5,194.2 427.2,194.3 427.8,194.4 428.5,194.5 429.2,194.6 429.8,194.7 430.5,194.9 431.2,195 431.9,195.1 432.6,195.3 433.2,195.4 433.9,195.6 434.6,195.7 435.2,195.9 435.9,196 436.6,196.2 437.3,196.4 438,196.6 438.6,196.8 439.3,197 440,197.2 440.6,197.4 441.3,197.6 442,197.8 442.7,198 443.4,198.2 444,198.4 444.7,198.7 445.4,198.9 446,199.1 446.7,199.4 447.4,199.6 448.1,199.9 448.8,200.1 449.4,200.4 450.1,200.6 450.8,200.9 451.4,201.2 452.1,201.4 452.8,201.7 453.5,202 454.2,202.2 454.8,202.5 455.5,202.8 456.2,203.1 456.8,203.3 457.5,203.6 458.2,203.9 458.9,204.2 459.6,204.4 460.2,204.7 460.9,204.9 461.6,205.2 462.2,205.4 462.9,205.7 463.6,205.9 464.3,206.2 465,206.4 465.6,206.6 466.3,206.8 467,207 467.6,207.2 468.3,207.4 469,207.5 469.7,207.7 470.4,207.8 471,207.9 471.7,208.1 472.4,208.1 473,208.2 473.7,208.3 474.4,208.3 475.1,208.3 475.8,208.3 476.4,208.3 477.1,208.2 477.8,208.2 478.4,208.1 479.1,208 479.8,207.8 480.5,207.6 481.2,207.4 481.8,207.2 482.5,206.9 483.2,206.7 483.8,206.3 484.5,206 485.2,205.6 485.9,205.2 486.6,204.7 487.2,204.2 487.9,203.7 488.6,203.1 489.2,202.6 489.9,201.9 490.6,201.3 491.3,200.5 492,199.8 492.6,199 493.3,198.2 494,197.3 494.6,196.4 495.3,195.5 496,194.5 496.7,193.5 497.4,192.4 498,191.3 498.7,190.2 499.4,189 500,187.8 500.7,186.6 501.4,185.3 502.1,184 502.8,182.6 503.4,181.2 504.1,179.7 504.8,178.3 505.4,176.8 506.1,175.2 506.8,173.6 507.5,172 508.2,170.4 508.8,168.7 509.5,167 510.2,165.3 510.8,163.5 511.5,161.7 512.2,159.9 512.9,158.1 513.6,156.2 514.2,154.4 514.9,152.5 515.6,150.5 516.2,148.6 516.9,146.7 517.6,144.7 518.3,142.7 519,140.7 519.6,138.7 520.3,136.7 521,134.7 521.6,132.7 522.3,130.7 523,128.7 523.7,126.6 524.4,124.6 525,122.6 525.7,120.6 526.4,118.6 527,116.6 527.7,114.6 528.4,112.6 529.1,110.7 529.8,108.7 530.4,106.8 531.1,104.9 531.8,103 532.4,101.1 533.1,99.2 533.8,97.4 534.5,95.6 535.2,93.8 535.8,92.1 536.5,90.3 537.2,88.6 537.8,86.9 538.5,85.3 539.2,83.7 539.9,82.1 540.6,80.6 541.2,79.1 541.9,77.6 542.6,76.1 543.2,74.7 543.9,73.4 544.6,72.1 545.3,70.8 546,69.5 546.6,68.3 547.3,67.1 548,66 548.6,64.9 549.3,63.8 550,62.8 550.7,61.8 551.4,60.9 552,60 552.7,59.1 553.4,58.3 554,57.5 554.7,56.8 555.4,56.1 556.1,55.4 556.8,54.8 557.4,54.2 558.1,53.6 558.8,53.1 559.4,52.6 560.1,52.2 560.8,51.7 561.5,51.4 562.2,51 562.8,50.7 563.5,50.4 564.2,50.1 564.8,49.9 565.5,49.7 566.2,49.5 566.9,49.4 567.6,49.3 568.2,49.2 568.9,49.1 569.6,49 570.2,49 570.9,49 571.6,49 572.3,49.1 573,49.1 573.6,49.2 574.3,49.3 575,49.4 575.6,49.5 576.3,49.6 577,49.8 577.7,50 578.4,50.1 579,50.3 579.7,50.5 580.4,50.7 581,50.9 581.7,51.2 582.4,51.4 583.1,51.6 583.8,51.9 584.4,52.1 585.1,52.4 585.8,52.6 586.4,52.9 587.1,53.2 587.8,53.4 588.5,53.7 589.2,54 589.8,54.3 590.5,54.5 591.2,54.8 591.8,55.1 592.5,55.4 593.2,55.6 593.9,55.9 594.6,56.2 595.2,56.4 595.9,56.7 596.6,57 597.2,57.2 597.9,57.5 598.6,57.7 599.3,58 600,58.2 600.6,58.4 601.3,58.7 602,58.9 602.6,59.1 603.3,59.3 604,59.6 604.7,59.8 605.4,60 606,60.2 606.7,60.4 607.4,60.6 608,60.8 608.7,60.9 609.4,61.1 610.1,61.3 610.8,61.5 611.4,61.6 612.1,61.8 612.8,61.9 613.4,62.1 614.1,62.2 614.8,62.3 615.5,62.5 616.2,62.6 616.8,62.7 617.5,62.8 618.2,63 618.8,63.1 619.5,63.2 620.2,63.3 620.9,63.4 621.6,63.5 622.2,63.6 622.9,63.7 623.6,63.7 624.2,63.8 624.9,63.9 625.6,64 626.3,64 627,64.1 627.6,64.2 628.3,64.2 629,64.3 629.6,64.3 630.3,64.4 631,64.5 631.7,64.5 632.4,64.5 633,64.6 633.7,64.6 634.4,64.7 635,64.7 635.7,64.7 636.4,64.8 637.1,64.8 637.8,64.8 638.4,64.9 639.1,64.9 639.8,64.9 640.4,65 641.1,65 641.8,65 642.5,65 643.2,65 643.8,65.1 644.5,65.1 645.2,65.1 645.8,65.1 646.5,65.1 647.2,65.1 647.9,65.1 648.6,65.2 649.2,65.2 649.9,65.2 650.6,65.2 651.2,65.2 651.9,65.2 652.6,65.2 653.3,65.2 654,65.2 654.6,65.2 655.3,65.2 656,65.3 656.6,65.3 657.3,65.3 658,65.3" fill="none" style="stroke:var(--blue-ink);stroke-width:2.6;stroke-linejoin:round"/>
<polyline points="388,198.7 388.7,198.8 389.4,198.8 390,198.9 390.7,199 391.4,199.1 392,199.2 392.7,199.3 393.4,199.4 394.1,199.4 394.8,199.5 395.4,199.6 396.1,199.7 396.8,199.8 397.4,199.9 398.1,200 398.8,200.1 399.5,200.2 400.2,200.3 400.8,200.3 401.5,200.4 402.2,200.5 402.8,200.6 403.5,200.7 404.2,200.8 404.9,200.9 405.6,201 406.2,201.1 406.9,201.2 407.6,201.3 408.2,201.4 408.9,201.5 409.6,201.6 410.3,201.6 411,201.7 411.6,201.8 412.3,201.9 413,202 413.6,202.1 414.3,202.2 415,202.3 415.7,202.4 416.4,202.5 417,202.6 417.7,202.6 418.4,202.7 419,202.8 419.7,202.9 420.4,203 421.1,203.1 421.8,203.2 422.4,203.2 423.1,203.3 423.8,203.4 424.4,203.5 425.1,203.6 425.8,203.6 426.5,203.7 427.2,203.8 427.8,203.8 428.5,203.9 429.2,204 429.8,204 430.5,204.1 431.2,204.1 431.9,204.2 432.6,204.3 433.2,204.3 433.9,204.4 434.6,204.4 435.2,204.4 435.9,204.5 436.6,204.5 437.3,204.5 438,204.6 438.6,204.6 439.3,204.6 440,204.6 440.6,204.6 441.3,204.6 442,204.6 442.7,204.6 443.4,204.6 444,204.6 444.7,204.6 445.4,204.6 446,204.6 446.7,204.5 447.4,204.5 448.1,204.4 448.8,204.4 449.4,204.3 450.1,204.3 450.8,204.2 451.4,204.1 452.1,204 452.8,203.9 453.5,203.8 454.2,203.7 454.8,203.6 455.5,203.5 456.2,203.4 456.8,203.2 457.5,203.1 458.2,202.9 458.9,202.8 459.6,202.6 460.2,202.4 460.9,202.2 461.6,202 462.2,201.8 462.9,201.6 463.6,201.3 464.3,201.1 465,200.8 465.6,200.6 466.3,200.3 467,200 467.6,199.7 468.3,199.4 469,199 469.7,198.7 470.4,198.4 471,198 471.7,197.6 472.4,197.2 473,196.8 473.7,196.4 474.4,196 475.1,195.5 475.8,195.1 476.4,194.6 477.1,194.1 477.8,193.6 478.4,193.1 479.1,192.6 479.8,192 480.5,191.5 481.2,190.9 481.8,190.3 482.5,189.7 483.2,189.1 483.8,188.5 484.5,187.8 485.2,187.2 485.9,186.5 486.6,185.8 487.2,185.1 487.9,184.3 488.6,183.6 489.2,182.8 489.9,182.1 490.6,181.3 491.3,180.5 492,179.6 492.6,178.8 493.3,178 494,177.1 494.6,176.2 495.3,175.3 496,174.4 496.7,173.5 497.4,172.5 498,171.6 498.7,170.6 499.4,169.6 500,168.6 500.7,167.6 501.4,166.6 502.1,165.6 502.8,164.5 503.4,163.4 504.1,162.4 504.8,161.3 505.4,160.2 506.1,159.1 506.8,157.9 507.5,156.8 508.2,155.7 508.8,154.5 509.5,153.3 510.2,152.2 510.8,151 511.5,149.8 512.2,148.6 512.9,147.4 513.6,146.2 514.2,144.9 514.9,143.7 515.6,142.5 516.2,141.2 516.9,140 517.6,138.8 518.3,137.5 519,136.2 519.6,135 520.3,133.7 521,132.5 521.6,131.2 522.3,129.9 523,128.7 523.7,127.4 524.4,126.1 525,124.9 525.7,123.6 526.4,122.3 527,121.1 527.7,119.8 528.4,118.6 529.1,117.3 529.8,116.1 530.4,114.8 531.1,113.6 531.8,112.4 532.4,111.2 533.1,109.9 533.8,108.7 534.5,107.5 535.2,106.3 535.8,105.2 536.5,104 537.2,102.8 537.8,101.7 538.5,100.5 539.2,99.4 539.9,98.3 540.6,97.2 541.2,96.1 541.9,95 542.6,93.9 543.2,92.8 543.9,91.8 544.6,90.7 545.3,89.7 546,88.7 546.6,87.7 547.3,86.7 548,85.8 548.6,84.8 549.3,83.9 550,82.9 550.7,82 551.4,81.1 552,80.2 552.7,79.4 553.4,78.5 554,77.7 554.7,76.9 555.4,76.1 556.1,75.3 556.8,74.5 557.4,73.7 558.1,73 558.8,72.3 559.4,71.6 560.1,70.9 560.8,70.2 561.5,69.5 562.2,68.9 562.8,68.2 563.5,67.6 564.2,67 564.8,66.4 565.5,65.8 566.2,65.3 566.9,64.7 567.6,64.2 568.2,63.7 568.9,63.2 569.6,62.7 570.2,62.2 570.9,61.8 571.6,61.4 572.3,60.9 573,60.5 573.6,60.1 574.3,59.7 575,59.3 575.6,59 576.3,58.6 577,58.3 577.7,58 578.4,57.6 579,57.3 579.7,57.1 580.4,56.8 581,56.5 581.7,56.3 582.4,56 583.1,55.8 583.8,55.5 584.4,55.3 585.1,55.1 585.8,54.9 586.4,54.8 587.1,54.6 587.8,54.4 588.5,54.3 589.2,54.1 589.8,54 590.5,53.8 591.2,53.7 591.8,53.6 592.5,53.5 593.2,53.4 593.9,53.3 594.6,53.2 595.2,53.1 595.9,53.1 596.6,53 597.2,52.9 597.9,52.9 598.6,52.8 599.3,52.8 600,52.8 600.6,52.7 601.3,52.7 602,52.7 602.6,52.7 603.3,52.7 604,52.7 604.7,52.7 605.4,52.7 606,52.7 606.7,52.7 607.4,52.7 608,52.8 608.7,52.8 609.4,52.8 610.1,52.9 610.8,52.9 611.4,52.9 612.1,53 612.8,53 613.4,53.1 614.1,53.1 614.8,53.2 615.5,53.2 616.2,53.3 616.8,53.4 617.5,53.4 618.2,53.5 618.8,53.6 619.5,53.6 620.2,53.7 620.9,53.8 621.6,53.9 622.2,53.9 622.9,54 623.6,54.1 624.2,54.2 624.9,54.3 625.6,54.3 626.3,54.4 627,54.5 627.6,54.6 628.3,54.7 629,54.8 629.6,54.9 630.3,55 631,55 631.7,55.1 632.4,55.2 633,55.3 633.7,55.4 634.4,55.5 635,55.6 635.7,55.7 636.4,55.8 637.1,55.9 637.8,56 638.4,56.1 639.1,56.2 639.8,56.2 640.4,56.3 641.1,56.4 641.8,56.5 642.5,56.6 643.2,56.7 643.8,56.8 644.5,56.9 645.2,57 645.8,57.1 646.5,57.2 647.2,57.3 647.9,57.4 648.6,57.4 649.2,57.5 649.9,57.6 650.6,57.7 651.2,57.8 651.9,57.9 652.6,58 653.3,58.1 654,58.2 654.6,58.2 655.3,58.3 656,58.4 656.6,58.5 657.3,58.6 658,58.7" fill="none" style="stroke:var(--green-ink);stroke-width:2.6;stroke-linejoin:round"/>
<line x1="200" y1="282" x2="222" y2="282" style="stroke:var(--fg-2);stroke-width:2.6;stroke-linecap:round;stroke-dasharray:5 4"/>
<text x="228" y="286" text-anchor="start" style="fill:var(--fg-2);font-size:11px;font-weight:600">ReLU</text>
<line x1="310" y1="282" x2="332" y2="282" style="stroke:var(--blue-ink);stroke-width:2.6;stroke-linecap:round"/>
<text x="338" y="286" text-anchor="start" style="fill:var(--blue-ink);font-size:11px;font-weight:600">GELU</text>
<line x1="420" y1="282" x2="442" y2="282" style="stroke:var(--green-ink);stroke-width:2.6;stroke-linecap:round"/>
<text x="448" y="286" text-anchor="start" style="fill:var(--green-ink);font-size:11px;font-weight:600">SiLU</text>
</svg>
<p class="fig-cap">Left: the three functions. GELU and SiLU follow ReLU for large |x| but are smooth, dip slightly below zero (SiLU to −0.278 at x ≈ −1.28, GELU to −0.170 at x ≈ −0.75) and rise again. Right: derivatives. ReLU jumps from 0 to 1; GELU and SiLU change smoothly, are non-zero for moderately negative x, and overshoot 1 (to about 1.09) before settling at 1.</p>
</div>

| Property | GELU / SiLU |
|---|---|
| smooth ($C^\infty$) | yes, no kink at 0 (ReLU has one) |
| monotonic | **no**: dips below zero then rises |
| bounded below | yes: SiLU $\ge-0.278$, GELU $\ge-0.170$ |
| unbounded above | yes, $\approx x$ for large $x$ |
| non-zero gradient for negative $x$ | yes for moderate $x$ (e.g. SiLU$'(-1)=0.072$); tends to 0 for very negative $x$ |
| minimum | SiLU at $x\approx-1.278$, value $-0.278$; GELU at $x\approx-0.752$, value $-0.170$ |

**Value table** (computed; ReLU$'(0)$ taken as 0):

| $x$ | ReLU | GELU | SiLU | ReLU$'$ | GELU$'$ | SiLU$'$ |
|---|---|---|---|---|---|---|
| $-3$ | 0 | $-0.0040$ | $-0.1423$ | 0 | $-0.0119$ | $-0.0881$ |
| $-2$ | 0 | $-0.0455$ | $-0.2384$ | 0 | $-0.0852$ | $-0.0908$ |
| $-1$ | 0 | $-0.1587$ | $-0.2689$ | 0 | $-0.0833$ | $0.0723$ |
| $-0.5$ | 0 | $-0.1543$ | $-0.1888$ | 0 | $0.1325$ | $0.2600$ |
| $0$ | 0 | $0$ | $0$ | 0 | $0.5$ | $0.5$ |
| $0.5$ | 0.5 | $0.3457$ | $0.3112$ | 1 | $0.8675$ | $0.7400$ |
| $1$ | 1 | $0.8413$ | $0.7311$ | 1 | $1.0833$ | $0.9277$ |
| $2$ | 2 | $1.9545$ | $1.7616$ | 1 | $1.0852$ | $1.0908$ |
| $3$ | 3 | $2.9960$ | $2.8577$ | 1 | $1.0119$ | $1.0881$ |

Read the table: GELU is the closer of the two to ReLU for $\lvert x\rvert\ge2$ (it keeps closer to the identity), SiLU is the more spread out. Both have derivatives **above 1** for moderate positive $x$ (up to about 1.09). At $x=-1$ the SiLU derivative is *positive* (it is to the right of its minimum at $-1.278$) while the GELU derivative is *negative* (its minimum is at $-0.752$, to the right of $-1$).

**Where used.** GELU in transformer models such as BERT and GPT; SiLU/Swish in many convolutional architectures (for example EfficientNet and YOLO variants) and in modern language-model feed-forward blocks. Cost: one exponential (SiLU) or an erf/tanh (GELU) per unit, compared with one comparison for ReLU.

### 7.6.5 [Ex] Line by line

**GELU(1).**

| Line | Calculation | Result |
|---|---|---|
| 1 | $\Phi(1)$ | 0.8413 |
| 2 | $\mathrm{GELU}(1)=1\times0.8413$ | **0.8413** |
| 3 | tanh form: $\sqrt{2/\pi}(1+0.044715)=0.7979\times1.044715$ | 0.8335 |
| 4 | $0.5\times1\times(1+\tanh(0.8335))$ | 0.8412 |
| 5 | sigmoid form $1\times\sigma(1.702)$ | 0.8458 |
| 6 | errors | $1\times10^{-4}$ (tanh), $4.5\times10^{-3}$ (sigmoid) |

**SiLU(−1) and derivative.**

| Line | Calculation | Result |
|---|---|---|
| 1 | $\sigma(-1)=1/(1+e)$ | 0.2689 |
| 2 | $\mathrm{SiLU}(-1)=-1\times0.2689$ | **$-0.2689$** |
| 3 | $1-\sigma(-1)$ | 0.7311 |
| 4 | $1+x(1-\sigma)=1-0.7311$ | 0.2689 |
| 5 | $\mathrm{SiLU}'(-1)=0.2689\times0.2689$ | **0.0723** |

**One SiLU neuron, forward and backward.** $x=-1$, $w=1.5$, $b=0.5$, output $\hat y=h=\mathrm{SiLU}(a)$, target $y=0.5$, $\mathcal L=\tfrac12(\hat y-y)^2$.

| Line | Calculation | Result |
|---|---|---|
| 1 | $a=1.5\times(-1)+0.5$ | $-1$ |
| 2 | $h=\mathrm{SiLU}(-1)$ (from above) | $-0.2689$ |
| 3 | $\mathcal L=\tfrac12(-0.2689-0.5)^2$ | 0.2956 |
| 4 | $\partial\mathcal L/\partial h=h-y$ | $-0.7689$ |
| 5 | $\partial h/\partial a=\mathrm{SiLU}'(-1)$ | 0.0723 |
| 6 | $\partial\mathcal L/\partial a=-0.7689\times0.0723$ | $-0.0556$ |
| 7 | $\partial\mathcal L/\partial w=-0.0556\times x$ | $+0.0556$ |
| 8 | $\partial\mathcal L/\partial b=-0.0556\times1$ | $-0.0556$ |

A ReLU neuron with $a=-1$ would give $h=0$ and gradient 0 here. The SiLU neuron still learns, though slowly (the factor 0.0723).

### 7.6.6 Comparison of all activations of the week

| Activation | Zero-centred | Saturates | Dead units | Smooth | Monotonic | Cost |
|---|---|---|---|---|---|---|
| sigmoid | no | both ends | no (but $\sigma'\to0$) | yes | yes | exp |
| tanh | yes | both ends | no | yes | yes | exp |
| ReLU | no | no (for $a>0$) | **yes** | no (kink) | yes | cheapest |
| Leaky ReLU / PReLU | roughly | no | no | no (kink) | yes | cheap |
| ELU | roughly (negative side) | negative side | no | yes ($\alpha=1$) | yes | exp |
| maxout | no | no | no | no | not as a function of the pieces | $k\times$ params |
| GELU | no | negative side | no (tiny gradient far left) | yes | **no** | erf or tanh |
| SiLU/Swish | no | negative side | no (tiny gradient far left) | yes | **no** | exp |

### 7.6.7 [Exam] Traps

1. SiLU is **not** monotonic: it dips to $-0.278$. A statement "output always $\ge0$" is false.
2. GELU is the **expected** gated output; it is deterministic in use, no random mask at inference.
3. $\mathrm{Swish}_\beta$ with $\beta\to\infty$ becomes ReLU, with $\beta=0$ it becomes $x/2$ (not 0).
4. Neither GELU nor SiLU is bounded above, but both are bounded below.
5. Non-zero gradient for negative $x$ does not mean positive: GELU$'(-1)=-0.083<0$.
6. "Which has no dead neurons and no vanishing gradient?" In a quiz this is Leaky ReLU, ELU, maxout; GELU/SiLU are fine in practice but their gradient does decay for very negative inputs (GELU$'(-5)\approx-7\times10^{-6}$).

<details><summary><b>Try it yourself</b>: compute $\mathrm{Swish}_2(1)$ and decide whether it is closer to SiLU(1) or to ReLU(1).</summary>

$\mathrm{Swish}_2(1)=1\times\sigma(2)=0.8808$. $\mathrm{SiLU}(1)=\sigma(1)=0.7311$ and $\mathrm{ReLU}(1)=1$. The distances are $0.1497$ and $0.1192$, so it is slightly closer to ReLU, as expected for a larger $\beta$.

</details>

---

## 7.7 Week-7 exam toolkit & practice set

**Diagram — Week 7 at a glance**

<div class="fig" role="img" aria-label="Week 7 at a glance">
<svg viewBox="0 0 700 110" width="700" style="font-family:var(--font)" aria-hidden="true">
<rect x="0" y="4" width="190" height="82" rx="8" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.5"/>
<text x="95" y="34.5" text-anchor="middle" style="fill:var(--red-ink);font-size:11.5px;font-weight:700">Gradient = Π σ′(aᵢ) wᵢ</text>
<text x="95" y="49" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">σ′ ≤ ¼: vanishes</text>
<text x="95" y="63.5" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">(or explodes if w is large)</text>
<line x1="190" y1="45" x2="236.2" y2="21.9" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="240,20 235.9,25.3 233.3,20.1" style="fill:var(--line-strong)"/>
<line x1="190" y1="45" x2="235.8" y2="45" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="240,45 234,47.9 234,42.1" style="fill:var(--line-strong)"/>
<line x1="190" y1="45" x2="236.2" y2="68.1" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="240,70 233.3,69.9 235.9,64.7" style="fill:var(--line-strong)"/>
<rect x="242" y="0" width="458" height="32" rx="8" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="471" y="12.9" text-anchor="middle" style="fill:var(--green-ink);font-size:11px;font-weight:700">Activations</text>
<text x="471" y="26.9" text-anchor="middle" style="fill:var(--fg-2);font-size:9.5px;font-weight:500">ReLU f′ ∈ {0, 1} · Leaky αa · maxout: max of k pieces</text>
<rect x="242" y="38" width="458" height="32" rx="8" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="471" y="50.9" text-anchor="middle" style="fill:var(--green-ink);font-size:11px;font-weight:700">Initialisation</text>
<text x="471" y="64.9" text-anchor="middle" style="fill:var(--fg-2);font-size:9.5px;font-weight:500">Var(s) = n·Var(w)·Var(x) · Xavier 1/n · He 2/n</text>
<rect x="242" y="76" width="458" height="32" rx="8" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="471" y="88.9" text-anchor="middle" style="fill:var(--green-ink);font-size:11px;font-weight:700">Batch norm</text>
<text x="471" y="102.9" text-anchor="middle" style="fill:var(--fg-2);font-size:9.5px;font-weight:500">x̂ = (x − μ_B)/√(σ_B² + ε) · y = γx̂ + β · test: running averages</text>
</svg>
<p class="fig-cap">Week 7 on one line.</p>
</div>

### 7.7.1 Recognition rules
| See | Think |
|---|---|
| many sigmoid layers, gradient at layer 1 | product of factors $\le\frac14$: vanishing |
| $\lvert a\rvert$ large with sigmoid/tanh | saturated, $\sigma'\approx0$ |
| "all weight gradients of a neuron have the same sign" | inputs all positive (sigmoid outputs): not zero-centred |
| ReLU with $a<0$ for **every** input | dead neuron, $f'=0$ forever |
| Leaky / PReLU with numbers | compute $a$ first; if $a<0$ output $\alpha a$ |
| maxout | evaluate every piece, take the max; gradient only to the winner |
| "all weights 1, negative input, ReLU layers, sigmoid output" | first layer outputs 0, everything after is 0, $\hat y=\sigma(0)=0.5$, all hidden gradients 0 |
| chain of ReLU neurons, all pre-activations $>0$ | $\hat y=\prod w_i\cdot x$; $\partial\hat y/\partial w_i=\hat y/w_i$; all weights $k$: $k^nx$ |
| chain with $\hat y=0$ and all $w_i\ne0$ | a pre-activation was negative (a negative weight cut the chain); all gradients 0 |
| "early layers barely update" | vanishing gradient: product of $\sigma'\le0.25$ |
| "all updates of a neuron have the same sign" | inputs all positive (sigmoid outputs): not zero-centred, zig-zag |
| derivative range questions | $\sigma'\in(0,\frac14]$, $\tanh'\in(0,1]$, ReLU$'\in\{0,1\}$, leaky $\{\alpha,1\}$ |
| "no vanishing and no dead neurons" | Leaky ReLU, ELU, maxout |
| pre-trained, lower **training** error | optimisation explanation |
| equal training error, lower **test** error | regularisation explanation |
| pre-training hurts a small net | regularisation (reduced capacity) |
| maxout layer parameters | $k\times$(ReLU layer) |
| maxout vs ReLU with dropout (keep $\frac12$) | expected output is half the no-dropout output in both |
| maxout backprop | gradient only to the winning piece |
| $x\sigma(\beta x)$ | Swish; $\beta=1$ SiLU; $\beta=0$ gives $x/2$; $\beta\to\infty$ gives ReLU |
| $x\Phi(x)$ | GELU, expected value of $x$ times a Bernoulli($\Phi(x)$) gate |
| activation with small negative dip, smooth, non-monotonic | GELU, SiLU |

### 7.7.2 Formula sheet
| Formula | Use |
|---|---|
| $\frac{\partial\mathcal L}{\partial w_1}\propto\prod_i\sigma'(a_i)w_i$ | vanishing / exploding |
| $\sigma'(a)=\sigma(1-\sigma)\le\frac14$, $\tanh'=1-\tanh^2\le1$ | saturation |
| $\max(0,a)$, $\max(\alpha a,a)$, ELU $\alpha(e^a-1)$ | ReLU family |
| $h=\max_j(\mathbf w_j^\top\mathbf x+b_j)$ | maxout |
| $\hat y=\prod_{i=1}^nw_i\cdot x,\ \ \partial\hat y/\partial w_i=\hat y/w_i,\ \ \partial\mathcal L/\partial w_i=(\hat y-y)\hat y/w_i$ | ReLU chain (all alive) |
| $\partial\mathcal L/\partial w_i=\delta\,h_i$, $h_i>0\Rightarrow$ same sign for all $i$ | non-zero-centred inputs |
| $k\,(n_{\text{in}}n_{\text{out}}+n_{\text{out}})$ | maxout layer parameters |
| tangent of $x^2$ at $a$: $2ax-a^2$; gap $(2/k)^2$ on $[-2,2]$ | maxout as convex approximator |
| $\mathrm{GELU}(x)=x\Phi(x)$, $\mathrm{GELU}'=\Phi(x)+x\varphi(x)$ | GELU |
| $\mathrm{SiLU}(x)=x\sigma(x)$, $\mathrm{SiLU}'=\sigma(x)(1+x(1-\sigma(x)))$ | SiLU |
| $\mathrm{GELU}\approx0.5x(1+\tanh(\sqrt{2/\pi}(x+0.044715x^3)))\approx x\sigma(1.702x)$ | approximations |
| $\mathrm{Swish}_\beta=x\sigma(\beta x)$; $\beta=0\to x/2$, $\beta\to\infty\to$ ReLU | Swish family |
| $\min\mathrm{SiLU}\approx-0.278$ at $-1.278$; $\min\mathrm{GELU}\approx-0.170$ at $-0.752$ | minima |

### 7.7.3 Practice set
1. A sigmoid unit has $a=-15$. What is $\sigma'(a)$ and what does it mean for learning?
2. Upper bound on the factor contributed by 6 sigmoid layers (weights of magnitude ≤ 1) to the first layer's gradient.
3. Leaky ReLU with slope 0.01: weights $(1,-2,0.5)$, inputs $(2,3,4)$, bias 0. Output and local derivative?
4. PReLU with $\alpha=0.25$, $z=-4$. Output? If $\alpha$ is learnable, what is $\partial f/\partial\alpha$ here?
5. Maxout unit with pieces $(1,1)$, $(2,-1)$, $(-1,2)$ (no biases), input $\mathbf x=(1,1)$. Output, and which piece gets the gradient?
6. A ReLU unit has $\mathbf w=(1,1)$, $b=-5$, inputs in $[0,2]^2$. Alive or dead?
7. True/False: (a) Initialising all weights to 0.01 works because it is not zero. (b) BN adds two learnable parameters per unit. (c) Pre-training is supervised.
8. A 40-layer net has 20 ReLU units per layer, a sigmoid output, all weights 1, all biases 0. The input has 20 components, each $-0.3$. Find the output. Which parameters get a non-zero gradient?
9. A chain of 5 ReLU neurons (no bias), all $w_i=2$, $x=0.5$, target $y=10$, $\mathcal L=\frac12(\hat y-y)^2$. Find $\hat y$, $\partial\hat y/\partial w_3$ and $\partial\mathcal L/\partial w_1$.
10. In the chain of Q12 you observe $\hat y=0$ although every $w_i\ne0$ and $x=0.5$. What can you conclude, and what is $\partial\mathcal L/\partial w_1$?
11. Compute $\mathrm{Swish}_\beta(x)$ for (i) $\beta=0$, $x=4$; (ii) $\beta=10$, $x=-1$; (iii) $\beta=10$, $x=1$. What do (ii) and (iii) suggest?
12. Compute GELU(1) exactly, with the tanh approximation and with $x\sigma(1.702x)$. Also GELU($-1$).
13. Compute GELU$'(0)$, SiLU$'(0)$ and SiLU$'(-1)$. Is the derivative of SiLU positive at every negative $x$?
14. Parameter counts for a layer $784\to100$: ReLU, maxout $k=3$. And the ratio.
15. Multi-select: which activations have **neither** vanishing gradient on the positive side **nor** dead units? (a) sigmoid (b) tanh (c) ReLU (d) Leaky ReLU (e) ELU (f) maxout.
16. Classify each as optimisation (O) or regularisation (R) evidence: (i) a deep narrow net reaches lower training error when pre-trained; (ii) equal training error, lower test error; (iii) pre-training hurts a small net; (iv) the un-pre-trained net's loss plateaus in the first epochs.
17. A maxout unit has pieces $(w_1,b_1)=((1,-1),0)$ and $(w_2,b_2)=((0.5,0.5),0.5)$, input $\mathbf x=(2,1)$, output weight 3, target $y=4$, $\mathcal L=\frac12(\hat y-y)^2$. Find $\hat y$ and every gradient.

### 7.7.4 Answers
1. $\sigma'(-15)\approx3.1\times10^{-7}$: saturated; the unit's weights barely update.
2. $0.25^6\approx2.4\times10^{-4}$.
3. $a=2-6+2=-2$; output $-0.02$; derivative $0.01$.
4. $f=0.25\times(-4)=-1$; $\partial f/\partial\alpha=z=-4$.
5. Pieces give $1+1=2$, $2-1=1$, $-1+2=1$: output 2; only piece 1's weights get a gradient for this input.
6. Largest pre-activation $2+2-5=-1<0$: dead.
7. (a) False: equal values still give symmetry (and may be badly scaled). (b) True ($\gamma,\beta$). (c) False: layer-wise phase is unsupervised; only fine-tuning uses labels.
8. Layer 1: $a=20\times(-0.3)=-6$, ReLU gives 0 for every unit, all later layers get $a=0$, output $\sigma(0)=0.5$. Only the output bias has a non-zero gradient ($0.25(\hat y-y)$); all weights get 0.
9. $\hat y=2^5\times0.5=16$; $\partial\hat y/\partial w_3=16/2=8$; $\partial\mathcal L/\partial w_1=(16-10)\times8=48$.
10. Some pre-activation was $\le0$, which needs a negative weight somewhere (with $x>0$, all positive weights would give $\hat y>0$). The chain is cut, $\hat y$ is locally constant, so every $\partial\mathcal L/\partial w_i=0$ including $w_1$.
11. (i) $4\times\frac12=2$ (a line of slope $\frac12$). (ii) $-1\times\sigma(-10)=-4.5\times10^{-5}\approx0$. (iii) $\sigma(10)=0.99995\approx1$. Large $\beta$ gives ReLU ($0$ for $x<0$, $x$ for $x>0$).
12. Exact $0.8413$; tanh form $0.8412$; sigmoid form $0.8458$. GELU$(-1)=-0.1587$.
13. GELU$'(0)=\Phi(0)=0.5$; SiLU$'(0)=0.5$; SiLU$'(-1)=0.0723$. No: SiLU$'(-2)=-0.0908<0$ (negative left of its minimum at $-1.278$).
14. ReLU: $784\times100+100=78{,}500$; maxout: $3\times78{,}500=235{,}500$; ratio 3.
15. (d), (e), (f).
16. (i) O, (ii) R, (iii) R, (iv) O.
17. $z_1=2-1=1$; $z_2=1+0.5+0.5=2$; $h=2$ (piece 2); $\hat y=6$; $\partial\mathcal L/\partial\hat y=2$, $\partial\mathcal L/\partial h=6$; $\nabla\mathbf w_2=6\times(2,1)=(12,6)$, $\partial b_2=6$; piece 1: all gradients 0; output weight: $2\times h=4$.

### 7.7.5 Worked solutions, line by line


**Q8.**

| Line | Calculation | Result |
|---|---|---|
| 1 | layer-1 pre-activation $20\times1\times(-0.3)$ | $-6$ |
| 2 | ReLU | 0 (all 20 units) |
| 3 | layers 2 to 40: $a=\sum1\times0$ | 0, so $h=0$ |
| 4 | output $\sigma(0)$ | 0.5 |
| 5 | $\partial\mathcal L/\partial w$ for any hidden weight contains $\mathrm{ReLU}'(a)$ or $h_{\text{prev}}$ | both 0 |
| 6 | output bias gradient $(\hat y-y)\sigma'(0)$ | $0.25(\hat y-y)$, the only non-zero one |

**Q9.**

| Line | Calculation | Result |
|---|---|---|
| 1 | $h_1,\dots,h_5=1,\ 2,\ 4,\ 8,\ 16$ | all positive |
| 2 | $\hat y=2^5\times0.5$ | 16 |
| 3 | $\partial\hat y/\partial w_3=\hat y/w_3=16/2$ | 8 |
| 4 | $\hat y-y=16-10$ | 6 |
| 5 | $\partial\mathcal L/\partial w_1=6\times16/2$ | **48** |

**Q12.**

| Line | Calculation | Result |
|---|---|---|
| 1 | $\Phi(1)=\tfrac12(1+\mathrm{erf}(0.7071))$ | 0.8413 |
| 2 | GELU(1) $=1\times0.8413$ | 0.8413 |
| 3 | $\sqrt{2/\pi}(1+0.044715)=0.7979\times1.044715$ | 0.8335 |
| 4 | $0.5(1+\tanh0.8335)=0.5(1+0.6824)$ | 0.8412 |
| 5 | $\sigma(1.702)=1/(1+e^{-1.702})$ | 0.8458 |
| 6 | GELU$(-1)=-\Phi(-1)=-0.1587$ | $-0.1587$ |

**Q17.**

| Line | Calculation | Result |
|---|---|---|
| 1 | $z_1=1\times2+(-1)\times1+0$ | 1 |
| 2 | $z_2=0.5\times2+0.5\times1+0.5$ | 2 |
| 3 | $h=\max(1,2)$, winner: piece 2 | 2 |
| 4 | $\hat y=3\times2$ | 6 |
| 5 | $\partial\mathcal L/\partial\hat y=6-4$ | 2 |
| 6 | $\partial\mathcal L/\partial h=3\times2$ | 6 |
| 7 | $\partial\mathcal L/\partial\mathbf w_2=6\times(2,1)$, $\partial\mathcal L/\partial b_2=6$ | $(12,6)$, 6 |
| 8 | piece 1 (loser) | 0 |
| 9 | output weight: $\partial\mathcal L/\partial v=2\times h$ | 4 |

### 7.7.6 Reasoning drills (new variants the exam can throw)

-2. **"Replace sigmoid by tanh in a 50-layer net. Is vanishing gone?"** No. $\tanh'\le1$, with equality only at 0, so deep products still shrink for any non-zero pre-activation, and tanh saturates like sigmoid. It is better centred, not cured.
-1. **"A ReLU net has every input negative and every weight positive. What does it do?"** The first layer outputs 0 and the net is dead: all gradients 0. A negative bias would make it worse; a large positive bias (here $\ge$ the size of the weighted sum) would revive it.
0. **"Leaky ReLU with $\alpha=1$?"** $f(a)=a$ everywhere: the network is linear and the depth is wasted. With $\alpha=0$ it is ReLU.
1. **"Swish with $\beta=1$ versus SiLU?"** Identical functions.
2. **"Which $k$ and which pieces turn maxout into ReLU?"** $k=2$, pieces $\mathbf w^\top\mathbf x+b$ and the constant $0$ (a piece with $\mathbf w=\mathbf 0$, $b=0$).
3. **"Does GELU suffer from a vanishing gradient?"** On the active side the derivative is about 1, so no shrinking product there. For very negative inputs it does vanish ($\mathrm{GELU}'(-5)\approx-7\times10^{-6}$), but this is a soft tail, not a hard dead zone.
