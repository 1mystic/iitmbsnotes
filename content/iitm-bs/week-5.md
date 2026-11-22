---
title: Week 5 (Adaptive Learning Rates: AdaGrad, RMSProp, AdaDelta, Adam, AdaMax, MaxProp, NAdam, LR Schemes)
summary: Week 5 from first principles: why one global learning rate fails, AdaGrad, RMSProp, AdaDelta, Adam and bias correction, AdaMax and MaxProp (the L∞ family), NAdam, and every learning-rate scheme (decay, warm-up, cyclical, cosine restarts, line search) with exam traces.
tags: [deep-learning, quiz-2, week-5]
color: blue
order: 5
---

# Deep Learning : Illustrated Notes for Week 5

## Contents

- **Week 5 — Gradient descent with adaptive learning rates** ✓
  - 5.0 Week-5 map
  - 5.1 Gradient descent with adaptive learning rate
  - 5.2 AdaGrad
  - 5.3 RMSProp
  - 5.4 AdaDelta
  - 5.5 Adam
  - 5.6 AdaMax and MaxProp
  - 5.7 NAdam
  - 5.8 Learning rate schemes
  - 5.9 Comparison of all optimisers
  - 5.10 Week-5 exam toolkit & practice set

---

## 5.0 Week-5 map

**[Intuition]** Week 4 improved *which direction* we step in (momentum and NAG add history to the gradient). Week 5 improves *how far* we step, **separately for every parameter**. The complaint is always the same: one global learning rate $\eta$ is too big for some weights and too small for others.

<div class="fig" role="img" aria-label="Week 5 map: the family tree of adaptive optimisers">
<svg viewBox="0 0 700 196" width="700" style="font-family:var(--font)" aria-hidden="true">
<rect x="0" y="74" width="118" height="50" rx="8" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.5"/>
<text x="59" y="96.8" text-anchor="middle" style="fill:var(--red-ink);font-size:11.5px;font-weight:700">One η for all</text>
<text x="59" y="111.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">(Week 4 GD, NAG)</text>
<rect x="150" y="10" width="118" height="50" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="209" y="32.8" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">AdaGrad</text>
<text x="209" y="47.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">v += g²</text>
<rect x="300" y="10" width="118" height="50" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="359" y="32.8" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">RMSProp</text>
<text x="359" y="47.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">v = βv + (1−β)g²</text>
<rect x="450" y="10" width="118" height="50" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="509" y="32.8" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">AdaDelta</text>
<text x="509" y="47.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">η replaced by √u</text>
<rect x="300" y="74" width="118" height="50" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="359" y="96.8" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">MaxProp</text>
<text x="359" y="111.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">v = max(βv, |g|)</text>
<rect x="450" y="74" width="118" height="50" rx="8" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="509" y="96.8" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">Adam</text>
<text x="509" y="111.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">m̂ / √v̂</text>
<rect x="582" y="50" width="118" height="46" rx="8" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="641" y="70.8" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">AdaMax</text>
<text x="641" y="85.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">Adam + L∞</text>
<rect x="582" y="104" width="118" height="46" rx="8" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="641" y="124.8" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">NAdam</text>
<text x="641" y="139.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">Adam + Nesterov</text>
<rect x="150" y="138" width="268" height="50" rx="8" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.5"/>
<text x="284" y="160.8" text-anchor="middle" style="fill:var(--yellow-ink);font-size:11.5px;font-weight:700">Learning-rate schemes</text>
<text x="284" y="175.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">step · exp · 1/t · warm-up · cyclic · cosine · line search</text>
<line x1="118" y1="92" x2="146.3" y2="43" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="148,40 141.5,44.3 147.5,47.8" style="fill:var(--line-strong)"/>
<line x1="268" y1="35" x2="294.5" y2="35" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="298,35 291,31.5 291,38.5" style="fill:var(--line-strong)"/>
<line x1="418" y1="35" x2="444.5" y2="35" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="448,35 441,31.5 441,38.5" style="fill:var(--line-strong)"/>
<line x1="359" y1="60" x2="359" y2="68.5" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="359,72 362.5,65 355.5,65" style="fill:var(--line-strong)"/>
<line x1="418" y1="99" x2="444.5" y2="99" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="448,99 441,95.5 441,102.5" style="fill:var(--line-strong)"/>
<line x1="568" y1="92" x2="577.9" y2="78.8" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="580,76 573,79.5 578.6,83.7" style="fill:var(--line-strong)"/>
<line x1="568" y1="106" x2="578.1" y2="121.1" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="580,124 579,116.2 573.2,120.1" style="fill:var(--line-strong)"/>
<line x1="118" y1="110" x2="146.1" y2="155" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="148,158 147.3,150.2 141.3,153.9" style="fill:var(--line-strong)"/>
<text x="208" y="72" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">never forgets ⇒ η → 0</text>
<text x="510" y="72" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">+ momentum</text>
<text x="510" y="140" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400"></text>
</svg>
<p class="fig-cap">Every method this week answers one complaint about the one before it. Blue boxes rescale the step by gradient history, green ones add momentum on top, yellow ones change the global η over time.</p>
</div>

| Lecture | Question it answers | One-line answer |
|---|---|---|
| 5.1 | Why would one $\eta$ ever be wrong? | sparse features and ill-conditioned valleys need different step sizes per weight |
| 5.2 AdaGrad | How do we give each weight its own rate? | divide by the root of its accumulated squared gradients |
| 5.3 RMSProp | AdaGrad's rate dies. Fix? | use an exponentially decaying average instead of a sum |
| 5.4 AdaDelta | Can we get rid of $\eta$ entirely? | use the running size of past *updates* as the numerator |
| 5.5 Adam | Can we have momentum **and** adaptive rates? | first moment / root of second moment, both bias-corrected |
| 5.6 AdaMax, MaxProp | Why the $L^2$ norm of past gradients? | the $L^\infty$ norm (a running max) gives steps that never exceed $\eta$ |
| 5.7 NAdam | Can Adam look ahead like NAG? | apply the Nesterov trick to Adam's first moment |
| 5.8 LR schemes | How should the *global* $\eta$ change over time? | decay, warm up, cycle, restart, or search for it |

> [!TIP]
> **Everyday pictures for the whole week.**
> - **AdaGrad is a tyre that wears down**: every kilometre driven (every squared gradient) makes the next one slower, forever.
> - **RMSProp is a short memory**: it only remembers the road of the last few kilometres, so it can speed up again on a new, flat road.
> - **AdaDelta is a hiker who matches their stride to their recent strides**, without anyone telling them a stride length.
> - **Adam is RMSProp with a heavy ball** inside, plus a correction for having started from rest.
> - **AdaMax / MaxProp remember the biggest recent shove** instead of the average one, so one freak gust cannot throw them off a cliff.

**How to read this week.** Every optimiser is written as *state update* + *weight update*. For each one you will find: the motivation, the formulas, a line-by-line trace on the bowl $\mathcal L=w^2$ (gradient $2w$), the exam-style question it generates and the trap that question hides. §5.9 races all of them on one problem; §5.10 is the toolkit.

---

---

## 5.1 Gradient descent with adaptive learning rate

### 5.1.1 The problem: sparse features get starved

Take one sigmoid neuron with two inputs, $\hat y=\sigma(w_1x_1+w_2x_2+b)$, trained with squared error. Backprop (Week 3) gives for each weight

$$\frac{\partial\mathcal L}{\partial w_i}=\underbrace{(\hat y-y)\,\hat y(1-\hat y)}_{\text{same for every weight}}\cdot x_i .$$

The gradient of $w_i$ is **proportional to its input $x_i$**. Now suppose $x_1$ is **dense** (non-zero in almost every example: "age", "pixel brightness") but $x_2$ is **sparse** (non-zero in a few examples only: "the word *pneumonia* appears", "the user is from Mizoram").

- In every example where $x_2=0$, the gradient of $w_2$ is **exactly 0**: $w_2$ does not move.
- With one global $\eta$, $w_2$ gets an update only in the rare examples that contain it. Over an epoch it travels a tiny fraction of the distance $w_1$ travels.
- But rare features are often the **most informative** ones. We would like $w_2$ to take a **bigger** step whenever its gradient finally shows up.

<div class="fig" role="img" aria-label="A sparse and a dense feature under plain gradient descent and AdaGrad">
<svg viewBox="0 0 700 270" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="185" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">gradient received per step</text>
<line x1="50" y1="220" x2="320" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="70" x2="320" y2="70" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="40" x2="50" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="140" y1="40" x2="140" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="230" y1="40" x2="230" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="320" y1="40" x2="320" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="220" x2="320" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="50" y1="40" x2="50" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="50" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="140" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">12</text>
<text x="230" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">24</text>
<text x="320" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">36</text>
<text x="43" y="224" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="43" y="74" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="185" y="251" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">step t</text>
<rect x="54.5" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="62" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="69.5" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="77" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="84.5" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="92" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="95.2" y="70" width="3" height="150" rx="1" style="fill:var(--red);stroke:var(--red-ink);stroke-width:0.5"/>
<rect x="99.5" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="107" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="114.5" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="122" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="129.5" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="137" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="140.2" y="70" width="3" height="150" rx="1" style="fill:var(--red);stroke:var(--red-ink);stroke-width:0.5"/>
<rect x="144.5" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="152" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="159.5" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="167" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="174.5" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="182" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="185.2" y="70" width="3" height="150" rx="1" style="fill:var(--red);stroke:var(--red-ink);stroke-width:0.5"/>
<rect x="189.5" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="197" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="204.5" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="212" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="219.5" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="227" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="230.2" y="70" width="3" height="150" rx="1" style="fill:var(--red);stroke:var(--red-ink);stroke-width:0.5"/>
<rect x="234.5" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="242" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="249.5" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="257" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="264.5" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="272" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="275.2" y="70" width="3" height="150" rx="1" style="fill:var(--red);stroke:var(--red-ink);stroke-width:0.5"/>
<rect x="279.5" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="287" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="294.5" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="302" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="309.5" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="317" y="70" width="3" height="150" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<rect x="320.2" y="70" width="3" height="150" rx="1" style="fill:var(--red);stroke:var(--red-ink);stroke-width:0.5"/>
<rect x="150" y="46" width="10" height="10" rx="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:0.5"/>
<text x="165" y="55" text-anchor="start" style="fill:var(--blue-ink);font-size:11px;font-weight:600">dense x₁</text>
<rect x="230" y="46" width="10" height="10" rx="1" style="fill:var(--red);stroke:var(--red-ink);stroke-width:0.5"/>
<text x="245" y="55" text-anchor="start" style="fill:var(--red-ink);font-size:11px;font-weight:600">sparse x₂</text>
<text x="540" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">distance travelled by each weight</text>
<line x1="405" y1="220" x2="675" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="175" x2="675" y2="175" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="130" x2="675" y2="130" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="85" x2="675" y2="85" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="40" x2="675" y2="40" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="40" x2="405" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="495" y1="40" x2="495" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="585" y1="40" x2="585" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="675" y1="40" x2="675" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="220" x2="675" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="405" y1="40" x2="405" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="405" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="495" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">12</text>
<text x="585" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">24</text>
<text x="675" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">36</text>
<text x="398" y="224" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="398" y="179" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="398" y="134" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="398" y="89" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">3</text>
<text x="398" y="44" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">4</text>
<text x="540" y="251" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">step t</text>
<polyline points="405,220 412.5,215.5 420,211 427.5,206.5 435,202 442.5,197.5 450,193 457.5,188.5 465,184 472.5,179.5 480,175 487.5,170.5 495,166 502.5,161.5 510,157 517.5,152.5 525,148 532.5,143.5 540,139 547.5,134.5 555,130 562.5,125.5 570,121 577.5,116.5 585,112 592.5,107.5 600,103 607.5,98.5 615,94 622.5,89.5 630,85 637.5,80.5 645,76 652.5,71.5 660,67 667.5,62.5 675,58" fill="none" style="stroke:var(--blue-ink);stroke-width:2;stroke-linejoin:round;stroke-dasharray:5 4"/>
<polyline points="405,220 412.5,220 420,220 427.5,220 435,220 442.5,220 450,215.5 457.5,215.5 465,215.5 472.5,215.5 480,215.5 487.5,215.5 495,211 502.5,211 510,211 517.5,211 525,211 532.5,211 540,206.5 547.5,206.5 555,206.5 562.5,206.5 570,206.5 577.5,206.5 585,202 592.5,202 600,202 607.5,202 615,202 622.5,202 630,197.5 637.5,197.5 645,197.5 652.5,197.5 660,197.5 667.5,197.5 675,193" fill="none" style="stroke:var(--red-ink);stroke-width:2;stroke-linejoin:round;stroke-dasharray:5 4"/>
<polyline points="405,220 412.5,206.5 420,197 427.5,189.2 435,182.4 442.5,176.4 450,170.9 457.5,165.8 465,161 472.5,156.5 480,152.2 487.5,148.1 495,144.2 502.5,140.5 510,136.9 517.5,133.4 525,130 532.5,126.8 540,123.6 547.5,120.5 555,117.5 562.5,114.5 570,111.6 577.5,108.8 585,106.1 592.5,103.4 600,100.7 607.5,98.1 615,95.6 622.5,93.1 630,90.6 637.5,88.2 645,85.8 652.5,83.4 660,81.1 667.5,78.8 675,76.6" fill="none" style="stroke:var(--blue-ink);stroke-width:2.6;stroke-linejoin:round"/>
<polyline points="405,220 412.5,220 420,220 427.5,220 435,220 442.5,220 450,206.5 457.5,206.5 465,206.5 472.5,206.5 480,206.5 487.5,206.5 495,197 502.5,197 510,197 517.5,197 525,197 532.5,197 540,189.2 547.5,189.2 555,189.2 562.5,189.2 570,189.2 577.5,189.2 585,182.4 592.5,182.4 600,182.4 607.5,182.4 615,182.4 622.5,182.4 630,176.4 637.5,176.4 645,176.4 652.5,176.4 660,176.4 667.5,176.4 675,170.9" fill="none" style="stroke:var(--red-ink);stroke-width:2.6;stroke-linejoin:round"/>
<circle r="5" style="fill:var(--fg)"><animateMotion dur="7s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.8;1" path="M405,220 L412.5,220 L420,220 L427.5,220 L435,220 L442.5,220 L450,206.5 L457.5,206.5 L465,206.5 L472.5,206.5 L480,206.5 L487.5,206.5 L495,197 L502.5,197 L510,197 L517.5,197 L525,197 L532.5,197 L540,189.2 L547.5,189.2 L555,189.2 L562.5,189.2 L570,189.2 L577.5,189.2 L585,182.4 L592.5,182.4 L600,182.4 L607.5,182.4 L615,182.4 L622.5,182.4 L630,176.4 L637.5,176.4 L645,176.4 L652.5,176.4 L660,176.4 L667.5,176.4 L675,170.9"/></circle>
<text x="671" y="52" text-anchor="end" style="fill:var(--blue-ink);font-size:10.5px;font-weight:700">GD dense</text>
<text x="671" y="207" text-anchor="end" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">GD sparse</text>
<text x="645" y="102.6" text-anchor="end" style="fill:var(--blue-ink);font-size:10.5px;font-weight:700">AdaGrad dense</text>
<text x="671" y="164.9" text-anchor="end" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">AdaGrad sparse</text>
</svg>
<p class="fig-cap">Left: a dense feature receives a gradient at every step, a sparse feature only every sixth step. Right: with one global η, the sparse weight travels a sixth as far (dashed). AdaGrad divides each weight by the root of its own history, so the rare feature takes much larger steps when its gradient does arrive (solid).</p>
</div>

**[Intuition]** *A shared classroom microphone.* The loud student (dense feature) speaks every minute; the quiet one (sparse feature) speaks once an hour. A teacher who gives everyone the same "weight" for each sentence hears the loud student 60 times more. An adaptive teacher keeps a tally of how much each student has already said and listens **more carefully** to the one who rarely speaks.

### 5.1.2 The second problem: ill-conditioned valleys

Week 4 (§4.1.2) showed the other face of the same issue: on $f=\tfrac12(25x^2+y^2)$ one $\eta$ must be smaller than $2/25$ for the steep $x$ direction, which makes the flat $y$ direction crawl. A per-coordinate rate $\eta_x\approx1/25$, $\eta_y\approx1$ would remove the zig-zag completely.

| Situation | What a single $\eta$ does | What we want |
|---|---|---|
| sparse feature | rarely updated, travels far less | larger rate when it does get a gradient |
| dense feature | updated every step | a rate that shrinks as evidence accumulates |
| steep direction | must be small to avoid divergence | small rate |
| flat direction | crawls | large rate |

### 5.1.3 The design rule

> **Decay the learning rate of each parameter in proportion to its update history.** More (and bigger) past gradients ⇒ smaller rate; few or small past gradients ⇒ larger rate.

Every method of this week is an instance of one template:

$$v_t=\text{(some running summary of past } g^2\text{ or } |g|\text{)},\qquad w_{t+1}=w_t-\frac{\eta}{\sqrt{v_t}+\epsilon}\,(\text{gradient or its momentum}).$$

The ratio $\eta/\sqrt{v_t}$ is the **effective learning rate** of that weight at step $t$. Exam questions ask about it constantly ("is it monotone?", "can it increase?", "what is it at iteration 3?").

> [!WARNING]
> **What is *not* adaptive.** A schedule (step decay, exponential decay, cosine) changes the **global** $\eta$ over time; every weight still shares it. SGD, momentum and NAG also use one shared $\eta$. Only methods that divide by a **per-parameter** history are "adaptive learning-rate" methods: AdaGrad, RMSProp, AdaDelta, Adam, AdaMax, MaxProp, NAdam.

**[Exam] Quiz 2 pattern.** *"Features $f_1,f_3$ are sparse and $f_2$ is dense. Under vanilla gradient descent, which weights are updated more slowly?"* The sparse ones ($w_1,w_3$): their gradients are zero in most examples. *"Under AdaGrad?"* Their accumulated $v$ stays small, so their effective rate decays **slowly** and they catch up.

<details>
<summary><b>Try it yourself</b>: in a batch of 100 examples, x₂ is non-zero in 4 of them. With plain GD, how many of the 100 per-example gradients of w₂ are zero?</summary>

96. The gradient is proportional to $x_2$, so it vanishes whenever $x_2=0$. Averaged over the batch, $w_2$'s gradient is about $4/100$ of what it would be for a dense feature of the same size.

</details>

### 5.1.4 The adaptive family at a glance

**[Intuition]** Give **each parameter its own effective learning rate**, computed from the history of **its own** gradients. Steep directions get small steps; flat or rarely-updated ones get larger steps.

```mermaid
flowchart LR
  AG(("AdaGrad<br/>v += g²")):::q -- "v never shrinks<br/>⇒ rate → 0" --> RP(("RMSProp<br/>v = βv + (1−β)g²")):::q
  RP -- "needs η,<br/>biased early" --> AD(("AdaDelta<br/>no η")):::core
  RP -- "+ momentum<br/>+ bias correction" --> AM(("Adam")):::good
  AM -- "L∞ norm" --> AX(("AdaMax")):::core
  AM -- "+ look-ahead" --> NA(("NAdam")):::core
  classDef core fill:#E6ECF5,stroke:#1F3A60,stroke-width:3px,color:#1F3A60,font-weight:bold
  classDef good fill:#E3F1EE,stroke:#14645A,stroke-width:3px,color:#14645A,font-weight:bold
  classDef q fill:#EEE8F5,stroke:#5A3C82,stroke-width:3px,color:#5A3C82,font-weight:bold
```

---

## 5.2 AdaGrad

**Motivation:** a **sparse** feature (non-zero in few examples) rarely gets a gradient, so under a global $\eta$ it barely learns. **Rule:** decay each parameter's rate in proportion to how much it has already been updated.

$$v_t=v_{t-1}+(\nabla w_t)^2,\qquad w_{t+1}=w_t-\frac{\eta}{\sqrt{v_t+\epsilon}}\,\nabla w_t.$$

<div class="fig" role="img" aria-label="Plot of AdaGrad effective learning rates for a dense and a sparse feature">
<svg viewBox="0 0 700 262" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="355" y="26" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">learning rate AdaGrad uses at each update (η = 1, every gradient = 1)</text>
<line x1="60" y1="216" x2="650" y2="216" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="60" y1="138.7" x2="650" y2="138.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="60" y1="61.5" x2="650" y2="61.5" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="60" y1="46" x2="60" y2="216" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="207.5" y1="46" x2="207.5" y2="216" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="355" y1="46" x2="355" y2="216" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="502.5" y1="46" x2="502.5" y2="216" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="650" y1="46" x2="650" y2="216" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="60" y1="216" x2="650" y2="216" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="60" y1="46" x2="60" y2="216" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="60" y="231" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="207.5" y="231" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">5</text><text x="355" y="231" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">10</text><text x="502.5" y="231" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">15</text><text x="650" y="231" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">20</text><text x="53" y="220" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="53" y="142.7" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.5</text><text x="53" y="65.5" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<polyline points="89.5,61.5 119,106.7 148.5,126.8 178,138.7 207.5,146.9 237,152.9 266.5,157.6 296,161.4 325.5,164.5 355,167.1 384.5,169.4 414,171.4 443.5,173.1 473,174.7 502.5,176.1 532,177.4 561.5,178.5 591,179.6 620.5,180.5 650,181.4" fill="none" style="stroke:var(--red-ink);stroke-width:2.6"/>
<circle cx="89.5" cy="61.5" r="3" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="119" cy="106.7" r="3" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="148.5" cy="126.8" r="3" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="178" cy="138.7" r="3" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="207.5" cy="146.9" r="3" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="237" cy="152.9" r="3" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="266.5" cy="157.6" r="3" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="296" cy="161.4" r="3" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="325.5" cy="164.5" r="3" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="355" cy="167.1" r="3" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="384.5" cy="169.4" r="3" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="414" cy="171.4" r="3" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="443.5" cy="173.1" r="3" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="473" cy="174.7" r="3" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="502.5" cy="176.1" r="3" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="532" cy="177.4" r="3" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="561.5" cy="178.5" r="3" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="591" cy="179.6" r="3" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="620.5" cy="180.5" r="3" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="650" cy="181.4" r="3" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<line x1="148.5" y1="61.5" x2="148.5" y2="216" style="stroke:var(--green-ink);stroke-width:1.3;stroke-linecap:round;stroke-dasharray:3 3"/>
<circle cx="148.5" cy="61.5" r="6.5" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<text x="148.5" y="50.5" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">1.00</text>
<line x1="384.5" y1="106.7" x2="384.5" y2="216" style="stroke:var(--green-ink);stroke-width:1.3;stroke-linecap:round;stroke-dasharray:3 3"/>
<circle cx="384.5" cy="106.7" r="6.5" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<text x="384.5" y="95.7" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">0.71</text>
<line x1="591" y1="126.8" x2="591" y2="216" style="stroke:var(--green-ink);stroke-width:1.3;stroke-linecap:round;stroke-dasharray:3 3"/>
<circle cx="591" cy="126.8" r="6.5" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<text x="591" y="115.8" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">0.58</text>
<text x="195.7" y="89.3" text-anchor="start" style="fill:var(--red-ink);font-size:11.5px;font-weight:700">dense: updated every step,</text>
<text x="195.7" y="104.3" text-anchor="start" style="fill:var(--red-ink);font-size:11.5px;font-weight:700">its rate decays like 1/√t</text>
<text x="222.2" y="197.5" text-anchor="start" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">sparse: only 3 updates, rate stays large</text>
<text x="355" y="252" text-anchor="middle" style="fill:var(--fg-2);font-size:11.5px;font-weight:400">training step t</text>
</svg>
<p class="fig-cap">AdaGrad divides by the root of everything a parameter has accumulated. A dense feature piles up squared gradients every step, so its rate falls fast. A rare feature has accumulated little, so when its gradient finally arrives it still gets a large step: exactly the behaviour a sparse feature needs.</p>
</div>

**[Ex]** *End-term.* $f=\tfrac12(25x^2+y^2)$, $(1,1)$, $\eta=0.1$, $\epsilon=10^{-8}$.

- First gradient $(25,1)$ ⇒ $v_x=625$, $v_y=1$.
- Effective rates: $\eta_x=0.1/25=0.004$, $\eta_y=0.1/1=0.1$; sum $=\mathbf{0.104}$.
- The rate along $x$ is **reduced 25 times** (the course's correct option); $y$ is unchanged.
- Trajectory: $(0.9,0.9)\to(0.833,0.833)\to(0.780,0.780)$. No divergence, and both coordinates move **identically**.

**Line by line** (same function, start $(1,1)$, $\eta=0.1$, $\epsilon\approx0$). Each step adds the squared gradient to $v$ and divides by its root:

| step | gradient $(g_x,g_y)$ | $v_x$ | $v_y$ | step in $x$: $\eta g_x/\sqrt{v_x}$ | step in $y$ | new $(x,y)$ |
|---|---|---|---|---|---|---|
| 1 | (25, 1) | 625 | 1 | 0.100 | 0.100 | (0.900, 0.900) |
| 2 | (22.5, 0.9) | 1131.25 | 1.81 | 0.067 | 0.067 | (0.833, 0.833) |
| 3 | (20.83, 0.833) | 1565.04 | 2.504 | 0.053 | 0.053 | (0.780, 0.780) |

Both coordinates take the **same** step every time even though their gradients differ 25-fold, because each is divided by the root of its own history. That is the scaling invariance.

**[Intuition]** Dividing by the root of the accumulated squares makes AdaGrad **invariant to per-coordinate scaling**: a coordinate 25× steeper gets a 25× smaller rate. Shortcut: the first AdaGrad step is $\eta\,\text{sign}(g)$ in every coordinate.

**[!] Flaw:** $v_t$ only grows. For dense features the rate decays like $1/\sqrt t$ toward 0 and learning can stall.

### 5.2.1 [Exam] AdaGrad by hand, two past-paper traces

The paper's convention: step $t$ uses $v_t=v_{t-1}+(\nabla w_t)^2$ **including the current gradient**, $v_{-1}=0$, $\epsilon=0$.

**Trace 1 (Quiz 2).** $\mathcal L=w^2$, $\eta=1$, $w_0=2$.

| $t$ | $w_t$ | $\nabla w_t=2w_t$ | $v_t$ | $\eta/\sqrt{v_t}$ | $w_{t+1}=w_t-\frac{\eta}{\sqrt{v_t}}\nabla w_t$ |
|---|---|---|---|---|---|
| 0 | 2 | 4 | 16 | 0.25 | $2-0.25\times4=$ **1** |
| 1 | 1 | 2 | 20 | 0.2236 | $1-0.2236\times2=$ **0.5528** |
| 2 | 0.5528 | 1.1056 | 21.2223 | 0.2171 | 0.3128 |

So $w_1=1$, $v_1=20$, $w_2\approx0.553$.

**Trace 2 (Quiz 2).** $\mathcal L=w^3+2w$ (so $\nabla=3w^2+2$), $\eta=0.5$, $w_0=2$.

| $t$ | $w_t$ | $\nabla w_t$ | $v_t$ | $\eta/\sqrt{v_t}$ | $w_{t+1}$ |
|---|---|---|---|---|---|
| 0 | 2 | $3(4)+2=14$ | 196 | 0.0357 | $2-0.5\times14/14=$ **1.5** |
| 1 | 1.5 | $3(2.25)+2=$ **8.75** | $196+76.5625=$ **272.5625** | 0.0303 | $1.5-0.5\times8.75/16.51=$ **1.235** |
| 2 | 1.235 | 6.5757 | 315.80 | 0.0281 | 1.050 |

**[Intuition] The first AdaGrad step is always $\eta\cdot\mathrm{sign}(g)$.** At $t=0$, $v_0=g_0^2$, so the step is $\eta g_0/|g_0|$. In trace 1 the step is exactly $1$, in trace 2 exactly $0.5$, whatever the size of the gradient. A quick sanity check for any answer.

<div class="fig" role="img" aria-label="AdaGrad by hand on L = w squared with eta 1, and its effective learning rate">
<svg viewBox="0 0 700 262" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="185" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">position wₜ</text>
<line x1="50" y1="220" x2="320" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="138.2" x2="320" y2="138.2" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="56.4" x2="320" y2="56.4" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="40" x2="50" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="117.5" y1="40" x2="117.5" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="185" y1="40" x2="185" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="252.5" y1="40" x2="252.5" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="320" y1="40" x2="320" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="220" x2="320" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="50" y1="40" x2="50" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="50" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="117.5" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">3</text>
<text x="185" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">6</text>
<text x="252.5" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">9</text>
<text x="320" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">12</text>
<text x="43" y="224" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="43" y="142.2" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="43" y="60.4" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="185" y="251" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">step t</text>
<polyline points="50,56.4 72.5,138.2 95,174.8 117.5,194.4 140,205.4 162.5,211.7 185,215.2 207.5,217.3 230,218.4 252.5,219.1 275,219.5 297.5,219.7 320,219.8" fill="none" style="stroke:var(--green-ink);stroke-width:2.6;stroke-linejoin:round"/>
<circle cx="50" cy="56.4" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="72.5" cy="138.2" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="95" cy="174.8" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="117.5" cy="194.4" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="140" cy="205.4" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="162.5" cy="211.7" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="185" cy="215.2" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="207.5" cy="217.3" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="230" cy="218.4" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="252.5" cy="219.1" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="275" cy="219.5" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="297.5" cy="219.7" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="320" cy="219.8" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle r="5" style="fill:var(--fg)"><animateMotion dur="7.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.8;1" path="M50,56.4 L72.5,138.2 L95,174.8 L117.5,194.4 L140,205.4 L162.5,211.7 L185,215.2 L207.5,217.3 L230,218.4 L252.5,219.1 L275,219.5 L297.5,219.7 L320,219.8"/></circle>
<text x="76.5" y="130.2" text-anchor="start" style="fill:var(--green-ink);font-size:11px;font-weight:700">w₁ = 1</text>
<text x="99" y="166.8" text-anchor="start" style="fill:var(--green-ink);font-size:11px;font-weight:700">w₂ = 0.553</text>
<text x="540" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">effective rate η/√vₜ</text>
<line x1="405" y1="220" x2="675" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="160" x2="675" y2="160" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="100" x2="675" y2="100" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="40" x2="675" y2="40" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="40" x2="405" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="478.6" y1="40" x2="478.6" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="576.8" y1="40" x2="576.8" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="675" y1="40" x2="675" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="220" x2="675" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="405" y1="40" x2="405" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="405" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="478.6" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">4</text>
<text x="576.8" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">8</text>
<text x="675" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">12</text>
<text x="398" y="224" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.0</text>
<text x="398" y="164" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.1</text>
<text x="398" y="104" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.2</text>
<text x="398" y="44" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.3</text>
<text x="540" y="251" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">step t</text>
<polyline points="405,70 429.5,85.8 454.1,89.8 478.6,90.9 503.2,91.3 527.7,91.4 552.3,91.5 576.8,91.5 601.4,91.5 625.9,91.5 650.5,91.5 675,91.5" fill="none" style="stroke:var(--blue-ink);stroke-width:2.6;stroke-linejoin:round"/>
<circle cx="405" cy="70" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="429.5" cy="85.8" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="454.1" cy="89.8" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="478.6" cy="90.9" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="503.2" cy="91.3" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="527.7" cy="91.4" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="552.3" cy="91.5" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="576.8" cy="91.5" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="601.4" cy="91.5" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="625.9" cy="91.5" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="650.5" cy="91.5" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="675" cy="91.5" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="411" y="66" text-anchor="start" style="fill:var(--blue-ink);font-size:11px;font-weight:700">1/√16 = 0.25</text>
<text x="470" y="80" text-anchor="start" style="fill:var(--blue-ink);font-size:11px;font-weight:700">1/√20 = 0.224</text>
</svg>
<p class="fig-cap">The exam trace (L = w², η = 1, w₀ = 2). The first step jumps exactly to w = 1 (η·sign g), then the accumulated v keeps growing, so the effective rate η/√v only falls and the steps shrink: AdaGrad never overshoots here, it just slows down.</p>
</div>

### 5.2.2 Facts the papers keep asking

| Statement | Verdict | Reason |
|---|---|---|
| AdaGrad's effective rate is monotonically non-increasing | ✓ | $v_t$ only adds non-negative terms |
| It can stay **constant** | ✓ | when $g=0$, $v$ does not change (the Quiz-2 "gradients 10, 0, 0" trace) |
| It can increase | ✗ | that needs a $v$ that can shrink (RMSProp) |
| It oscillates around the minimum | ✗ | it slows down and stalls instead |
| Sparse features' rates decay slowly | ✓ | their $v$ grows only when they appear |
| It is invariant to rescaling one coordinate | ✓ | a coordinate $c$ times steeper gets a rate $c$ times smaller |

**[Derivation] Why the dense rate decays like $1/\sqrt t$.** If a weight sees gradients of roughly constant size $|g|$, then $v_t\approx(t+1)g^2$, so the effective rate is $\eta/(|g|\sqrt{t+1})$ and the step is about $\eta/\sqrt{t+1}$. The total distance after $T$ steps grows like $\eta\sum1/\sqrt t\approx2\eta\sqrt T$: still unbounded (so AdaGrad can reach a far-away minimum on a convex problem), but painfully slowly. On non-convex deep-net losses, where we may need to travel a long way after a plateau, that $1/\sqrt t$ is the flaw RMSProp fixes.

<details>
<summary><b>Try it yourself</b>: AdaGrad, η = 0.3, gradients 3, 0, 4 for one weight. Effective rate at each step?</summary>

$v=9\Rightarrow0.3/3=0.1$; $v=9\Rightarrow0.1$ (unchanged, the gradient was 0); $v=25\Rightarrow0.3/5=0.06$.

</details>

---

## 5.3 RMSProp

**Fix:** replace the sum by an **exponentially decaying average**, so old gradients are forgotten.

$$v_t=\beta v_{t-1}+(1-\beta)(\nabla w_t)^2,\qquad w_{t+1}=w_t-\frac{\eta}{\sqrt{v_t+\epsilon}}\,\nabla w_t.$$

The effective rate can now go **down or up**.

**[Ex]** *Oversized first step.* $\beta=0.9$: $v_1=0.1g^2$, so the step is $\eta/\sqrt{0.1}\approx3.16\eta$ (in sign direction). On the bowl from $(1,1)$ with $\eta=0.1$: $0.684\to0.499\to0.369$ (both coordinates). Because $v$ starts at 0, early estimates of $\mathbb E[g^2]$ are biased **low**, inflating early steps.

**Line by line** (same start, $\beta=0.9$, $\eta=0.1$, looking at the $x$ coordinate). Because $v$ starts at 0, the first average is only $0.1g^2$, so the first step is oversized:

| step | gradient $g_x$ | $v_x=0.9v+0.1g^2$ | step $\eta g_x/\sqrt{v_x}$ | new $x$ |
|---|---|---|---|---|
| 1 | 25 | 62.5 | 0.316 | 0.684 |
| 2 | 17.1 | 85.5 | 0.185 | 0.499 |
| 3 | 12.5 | 92.5 | 0.130 | 0.369 |

**[Ex]** *Quiz 2: a gradient that stops.* $\beta=0.9$, $\eta_0=0.01$, $\epsilon=0$, gradients $10,0,0$.

| | iteration 1 | iteration 2 | iteration 3 |
|---|---|---|---|
| RMSProp $v_t$ | 10 | 9 | 8.1 |
| RMSProp rate $\eta_0/\sqrt{v_t}$ | 0.00316 | 0.00333 | **0.0035** |
| AdaGrad $v_t$ | 100 | 100 | 100 |
| AdaGrad rate | 0.001 | 0.001 | **0.001 (constant)** |

When gradients stop, RMSProp **forgets** and its rate **rises**; AdaGrad's rate never rises.

<div class="fig" role="img" aria-label="Two plots comparing the effective learning rates of AdaGrad and RMSProp">
<svg viewBox="0 0 700 252" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="190" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">(a) steady gradient g = 1</text>
<text x="525" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">(b) gradient stops after step 1</text>
<line x1="55" y1="210" x2="325" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="164.3" x2="325" y2="164.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="118.6" x2="325" y2="118.6" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="72.9" x2="325" y2="72.9" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="50" x2="55" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="138.8" y1="50" x2="138.8" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="231.9" y1="50" x2="231.9" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="325" y1="50" x2="325" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="210" x2="325" y2="210" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="55" y1="50" x2="55" y2="210" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="55" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1</text><text x="138.8" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">10</text><text x="231.9" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">20</text><text x="325" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">30</text><text x="48" y="214" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="48" y="168.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.01</text><text x="48" y="122.6" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.02</text><text x="48" y="76.9" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.03</text>
<line x1="395" y1="210" x2="655" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="395" y1="160" x2="655" y2="160" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="395" y1="110" x2="655" y2="110" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="395" y1="60" x2="655" y2="60" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="395" y1="50" x2="395" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="475.7" y1="50" x2="475.7" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="565.3" y1="50" x2="565.3" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="655" y1="50" x2="655" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="395" y1="210" x2="655" y2="210" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="395" y1="50" x2="395" y2="210" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="395" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1</text><text x="475.7" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">10</text><text x="565.3" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">20</text><text x="655" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">30</text><text x="388" y="214" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="388" y="164" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.005</text><text x="388" y="114" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.01</text><text x="388" y="64" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.015</text>
<polyline points="55,164.3 64.3,177.7 73.6,183.6 82.9,187.1 92.2,189.6 101.6,191.3 110.9,192.7 120.2,193.8 129.5,194.8 138.8,195.5 148.1,196.2 157.4,196.8 166.7,197.3 176,197.8 185.3,198.2 194.7,198.6 204,198.9 213.3,199.2 222.6,199.5 231.9,199.8 241.2,200 250.5,200.3 259.8,200.5 269.1,200.7 278.4,200.9 287.8,201 297.1,201.2 306.4,201.4 315.7,201.5 325,201.7" fill="none" style="stroke:var(--red-ink);stroke-width:2.8;stroke-linejoin:round;stroke-linecap:round"/>
<polyline points="55,65.4 64.3,105.1 73.6,122.2 82.9,132 92.2,138.6 101.6,143.2 110.9,146.7 120.2,149.4 129.5,151.6 138.8,153.4 148.1,154.8 157.4,156 166.7,157.1 176,157.9 185.3,158.7 194.7,159.4 204,159.9 213.3,160.4 222.6,160.8 231.9,161.2 241.2,161.6 250.5,161.9 259.8,162.1 269.1,162.3 278.4,162.6 287.8,162.7 297.1,162.9 306.4,163 315.7,163.2 325,163.3" fill="none" style="stroke:var(--blue-ink);stroke-width:2.8;stroke-linejoin:round;stroke-linecap:round"/>
<polyline points="395,200 404,200 412.9,200 421.9,200 430.9,200 439.8,200 448.8,200 457.8,200 466.7,200 475.7,200 484.7,200 493.6,200 502.6,200 511.6,200 520.5,200 529.5,200 538.4,200 547.4,200 556.4,200 565.3,200 574.3,200 583.3,200 592.2,200 601.2,200 610.2,200 619.1,200 628.1,200 637.1,200 646,200 655,200" fill="none" style="stroke:var(--red-ink);stroke-width:2.8;stroke-linejoin:round;stroke-linecap:round"/>
<polyline points="395,178.4 404,176.7 412.9,174.9 421.9,173 430.9,171 439.8,168.8 448.8,166.6 457.8,164.3 466.7,161.8 475.7,159.2 484.7,156.4 493.6,153.5 502.6,150.5 511.6,147.3 520.5,143.9 529.5,140.3 538.4,136.5 547.4,132.6 556.4,128.4 565.3,124 574.3,119.3 583.3,114.4 592.2,109.2 601.2,103.8 610.2,98 619.1,92 628.1,85.6 637.1,78.9 646,71.8 655,64.3" fill="none" style="stroke:var(--blue-ink);stroke-width:2.8;stroke-linejoin:round;stroke-linecap:round"/>
<text x="321" y="193.7" text-anchor="end" style="fill:var(--red-ink);font-size:11px;font-weight:700">AdaGrad → 0</text>
<text x="321" y="155.3" text-anchor="end" style="fill:var(--blue-ink);font-size:11px;font-weight:700">RMSProp settles at η₀</text>
<text x="651" y="192" text-anchor="end" style="fill:var(--red-ink);font-size:11px;font-weight:700">AdaGrad: constant</text>
<text x="651" y="56.3" text-anchor="end" style="fill:var(--blue-ink);font-size:11px;font-weight:700">RMSProp: rises</text>
<text x="190" y="238" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">step t</text>
<text x="525" y="238" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">step t</text>
</svg>
<p class="fig-cap">Effective rate η₀/√v with η₀ = 0.01, β = 0.9. (a) With a steady gradient AdaGrad keeps decaying while RMSProp levels off at η₀. (b) When the gradient stops, AdaGrad remembers it forever (constant rate) but RMSProp forgets, so its rate climbs: the numbers of the Quiz 2 table.</p>
</div>

<div class="fig" role="img" aria-label="Log-scale plot of how fast the RMSProp learning rate recovers for different beta values">
<svg viewBox="0 0 640 270" width="640" style="font-family:var(--font)" aria-hidden="true">
<text x="280" y="26" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">RMSProp: how fast the rate grows after the gradient stops</text>
<line x1="60" y1="216" x2="500" y2="216" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="60" y1="159.3" x2="500" y2="159.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="60" y1="102.7" x2="500" y2="102.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="60" y1="46" x2="500" y2="46" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="60" y1="46" x2="60" y2="216" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="152.6" y1="46" x2="152.6" y2="216" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="268.4" y1="46" x2="268.4" y2="216" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="384.2" y1="46" x2="384.2" y2="216" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="500" y1="46" x2="500" y2="216" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="60" y1="216" x2="500" y2="216" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="60" y1="46" x2="60" y2="216" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="60" y="231" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1</text><text x="152.6" y="231" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">5</text><text x="268.4" y="231" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">10</text><text x="384.2" y="231" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">15</text><text x="500" y="231" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">20</text><text x="53" y="220" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1×</text><text x="53" y="163.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">10×</text><text x="53" y="106.7" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">100×</text><text x="53" y="50" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1000×</text>
<polyline points="60,216 83.2,207.5 106.3,198.9 129.5,190.4 152.6,181.9 175.8,173.4 198.9,164.8 222.1,156.3 245.3,147.8 268.4,139.2 291.6,130.7 314.7,122.2 337.9,113.6 361.1,105.1 384.2,96.6 407.4,88.1 430.5,79.5 453.7,71 476.8,62.5 500,53.9" fill="none" style="stroke:var(--red-ink);stroke-width:2.8;stroke-linejoin:round;stroke-linecap:round"/>
<text x="508" y="57.9" text-anchor="start" style="fill:var(--red-ink);font-size:11px;font-weight:700">β = 0.5:  ×724</text>
<polyline points="60,216 83.2,214.7 106.3,213.4 129.5,212.1 152.6,210.8 175.8,209.5 198.9,208.2 222.1,206.9 245.3,205.6 268.4,204.3 291.6,203 314.7,201.7 337.9,200.4 361.1,199.1 384.2,197.8 407.4,196.6 430.5,195.3 453.7,194 476.8,192.7 500,191.4" fill="none" style="stroke:var(--yellow-ink);stroke-width:2.8;stroke-linejoin:round;stroke-linecap:round"/>
<text x="508" y="195.4" text-anchor="start" style="fill:var(--yellow-ink);font-size:11px;font-weight:700">β = 0.9:  ×2.72</text>
<polyline points="60,216 83.2,215.9 106.3,215.8 129.5,215.6 152.6,215.5 175.8,215.4 198.9,215.3 222.1,215.1 245.3,215 268.4,214.9 291.6,214.8 314.7,214.6 337.9,214.5 361.1,214.4 384.2,214.3 407.4,214.1 430.5,214 453.7,213.9 476.8,213.8 500,213.7" fill="none" style="stroke:var(--green-ink);stroke-width:2.8;stroke-linejoin:round;stroke-linecap:round"/>
<text x="508" y="217.7" text-anchor="start" style="fill:var(--green-ink);font-size:11px;font-weight:700">β = 0.99:  ×1.1</text>
<text x="280" y="256" text-anchor="middle" style="fill:var(--fg-2);font-size:11.5px;font-weight:400">steps after the gradient disappears</text>
<text x="280" y="268" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">each step multiplies the rate by 1/√β</text>
</svg>
<p class="fig-cap">β is RMSProp's memory length. With β = 0.99 it remembers the old big gradient for ~100 steps and the rate barely moves; with β = 0.5 it forgets within a couple of steps and the rate explodes (×724 after 19 steps). Smaller β adapts faster but is noisier.</p>
</div>

<details>
<summary><b>Try it yourself</b>: by what factor does RMSProp's rate grow per step while the gradient is 0 (β = 0.9)?</summary>

$v$ shrinks by a factor $\beta=0.9$ per step and the rate is $\eta_0/\sqrt v$, so it grows by $1/\sqrt{0.9}=1.054$, about 5.4 % per step. Check against the table: $0.00316\times1.054=0.00333$, then $0.00333\times1.054=0.00351$. ✓

</details>

### 5.3.1 Why RMSProp can oscillate around the minimum

AdaGrad's rate dies; RMSProp's rate **cannot** die, because $v_t$ only remembers roughly the last $1/(1-\beta)$ squared gradients. Near a minimum the gradients shrink, $v_t$ shrinks with them, and the effective rate $\eta/\sqrt{v_t}$ **rises**. The step $\eta g/\sqrt v$ is then roughly $\eta\cdot\mathrm{sign}(g)$: a step of fixed size that does not shrink with the gradient. The weight is kicked past the minimum, the gradient changes sign, and the process repeats.

<div class="fig" role="img" aria-label="RMSProp keeps bouncing around the minimum while AdaGrad settles">
<svg viewBox="0 0 700 262" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="185" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">position wₜ</text>
<line x1="50" y1="220" x2="320" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="168.6" x2="320" y2="168.6" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="104.3" x2="320" y2="104.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="40" x2="320" y2="40" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="40" x2="50" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="140" y1="40" x2="140" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="230" y1="40" x2="230" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="320" y1="40" x2="320" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="168.6" x2="320" y2="168.6" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="50" y1="220" x2="320" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="50" y1="40" x2="50" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="50" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="140" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">20</text>
<text x="230" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">40</text>
<text x="320" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">60</text>
<text x="43" y="224" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">-0.4</text>
<text x="43" y="172.6" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="43" y="108.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.5</text>
<text x="43" y="44" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="185" y="251" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">step t</text>
<polyline points="50,40 54.5,65.7 59,81.8 63.5,93.8 68,103.4 72.5,111.3 77,118 81.5,123.8 86,128.9 90.5,133.3 95,137.1 99.5,140.5 104,143.6 108.5,146.2 113,148.6 117.5,150.7 122,152.6 126.5,154.3 131,155.8 135.5,157.2 140,158.4 144.5,159.5 149,160.4 153.5,161.3 158,162 162.5,162.7 167,163.3 171.5,163.9 176,164.4 180.5,164.8 185,165.2 189.5,165.6 194,165.9 198.5,166.2 203,166.4 207.5,166.6 212,166.8 216.5,167 221,167.2 225.5,167.3 230,167.5 234.5,167.6 239,167.7 243.5,167.8 248,167.9 252.5,167.9 257,168 261.5,168.1 266,168.1 270.5,168.2 275,168.2 279.5,168.2 284,168.3 288.5,168.3 293,168.3 297.5,168.4 302,168.4 306.5,168.4 311,168.4 315.5,168.4 320,168.5" fill="none" style="stroke:var(--blue-ink);stroke-width:2.2;stroke-linejoin:round"/>
<polyline points="50,40 54.5,76.4 59,102.3 63.5,123.6 68,141.4 72.5,155.5 77,164.7 81.5,168.6 86,168.6 90.5,168.6 95,168.6 99.5,168.5 104,168.8 108.5,167.2 113,181.8 117.5,146 122,179.5 126.5,160.1 131,178.5 135.5,155.2 140,183.3 144.5,155.3 149,180.7 153.5,156.3 158,181.5 162.5,155.4 167,181.6 171.5,155.8 176,181.3 180.5,155.7 185,181.5 189.5,155.7 194,181.4 198.5,155.7 203,181.4 207.5,155.7 212,181.4 216.5,155.7 221,181.4 225.5,155.7 230,181.4 234.5,155.7 239,181.4 243.5,155.7 248,181.4 252.5,155.7 257,181.4 261.5,155.7 266,181.4 270.5,155.7 275,181.4 279.5,155.7 284,181.4 288.5,155.7 293,181.4 297.5,155.7 302,181.4 306.5,155.7 311,181.4 315.5,155.7 320,181.4" fill="none" style="stroke:var(--red-ink);stroke-width:2.2;stroke-linejoin:round"/>
<circle r="5" style="fill:var(--fg)"><animateMotion dur="8s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.8;1" path="M50,40 L54.5,76.4 L59,102.3 L63.5,123.6 L68,141.4 L72.5,155.5 L77,164.7 L81.5,168.6 L86,168.6 L90.5,168.6 L95,168.6 L99.5,168.5 L104,168.8 L108.5,167.2 L113,181.8 L117.5,146 L122,179.5 L126.5,160.1 L131,178.5 L135.5,155.2 L140,183.3 L144.5,155.3 L149,180.7 L153.5,156.3 L158,181.5 L162.5,155.4 L167,181.6 L171.5,155.8 L176,181.3 L180.5,155.7 L185,181.5 L189.5,155.7 L194,181.4 L198.5,155.7 L203,181.4 L207.5,155.7 L212,181.4 L216.5,155.7 L221,181.4 L225.5,155.7 L230,181.4 L234.5,155.7 L239,181.4 L243.5,155.7 L248,181.4 L252.5,155.7 L257,181.4 L261.5,155.7 L266,181.4 L270.5,155.7 L275,181.4 L279.5,155.7 L284,181.4 L288.5,155.7 L293,181.4 L297.5,155.7 L302,181.4 L306.5,155.7 L311,181.4 L315.5,155.7 L320,181.4"/></circle>
<line x1="202" y1="50" x2="224" y2="50" style="stroke:var(--red-ink);stroke-width:2.5;stroke-linecap:round"/>
<text x="230" y="54" text-anchor="start" style="fill:var(--red-ink);font-size:11px;font-weight:600">RMSProp β=0.5</text>
<line x1="202" y1="65" x2="224" y2="65" style="stroke:var(--blue-ink);stroke-width:2.5;stroke-linecap:round"/>
<text x="230" y="69" text-anchor="start" style="fill:var(--blue-ink);font-size:11px;font-weight:600">AdaGrad</text>
<text x="540" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">effective rate η/√v (clipped at 3)</text>
<line x1="405" y1="220" x2="675" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="160" x2="675" y2="160" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="100" x2="675" y2="100" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="40" x2="675" y2="40" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="40" x2="405" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="495" y1="40" x2="495" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="585" y1="40" x2="585" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="675" y1="40" x2="675" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="220" x2="675" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="405" y1="40" x2="405" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="405" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="495" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">20</text>
<text x="585" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">40</text>
<text x="675" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">60</text>
<text x="398" y="224" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="398" y="164" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="398" y="104" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="398" y="44" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">3</text>
<text x="540" y="251" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">step t</text>
<polyline points="405,211.5 409.5,211.6 414,210.3 418.5,208.1 423,204.5 427.5,198.8 432,190.2 436.5,177.8 441,160.3 445.5,135.6 450,100.6 454.5,51.2 459,40 463.5,40 468,138.8 472.5,175.4 477,166.7 481.5,155.1 486,149.5 490.5,156.9 495,163.1 499.5,162.4 504,159.7 508.5,158.5 513,159.4 517.5,160.4 522,160.5 526.5,160 531,159.8 535.5,159.9 540,160 544.5,160.1 549,160 553.5,160 558,160 562.5,160 567,160 571.5,160 576,160 580.5,160 585,160 589.5,160 594,160 598.5,160 603,160 607.5,160 612,160 616.5,160 621,160 625.5,160 630,160 634.5,160 639,160 643.5,160 648,160 652.5,160 657,160 661.5,160 666,160 670.5,160" fill="none" style="stroke:var(--red-ink);stroke-width:2;stroke-linejoin:round"/>
<polyline points="405,214 409.5,215.3 414,215.9 418.5,216.2 423,216.3 427.5,216.5 432,216.6 436.5,216.6 441,216.7 445.5,216.7 450,216.7 454.5,216.8 459,216.8 463.5,216.8 468,216.8 472.5,216.8 477,216.8 481.5,216.8 486,216.8 490.5,216.8 495,216.8 499.5,216.8 504,216.8 508.5,216.8 513,216.8 517.5,216.8 522,216.8 526.5,216.8 531,216.8 535.5,216.9 540,216.9 544.5,216.9 549,216.9 553.5,216.9 558,216.9 562.5,216.9 567,216.9 571.5,216.9 576,216.9 580.5,216.9 585,216.9 589.5,216.9 594,216.9 598.5,216.9 603,216.9 607.5,216.9 612,216.9 616.5,216.9 621,216.9 625.5,216.9 630,216.9 634.5,216.9 639,216.9 643.5,216.9 648,216.9 652.5,216.9 657,216.9 661.5,216.9 666,216.9 670.5,216.9" fill="none" style="stroke:var(--blue-ink);stroke-width:2.2;stroke-linejoin:round"/>
</svg>
<p class="fig-cap">L = w², η = 0.2, start w = 1. RMSProp (β = 0.5, short memory) reaches the bottom quickly, but as the gradient shrinks it forgets the old large gradients, v falls, the effective rate climbs back, and the weight is kicked out again: it rattles around ±0.1 forever. AdaGrad's rate only falls, so it creeps in without oscillating.</p>
</div>

| Assertion / reason (Quiz 2 style) | Verdict |
|---|---|
| **A:** RMSProp can oscillate around the minimum | ✓ true: the rate does not decay to 0 |
| **R:** RMSProp is sensitive to the initial learning rate $\eta_0$ | ✓ true on its own… |
| Is R the correct explanation of A? | ✗ the oscillation comes from $v$ forgetting (rate rising near the minimum), not from the choice of $\eta_0$ |

**Who oscillates around the minimum?** Momentum, NAG (less), RMSProp, Adam (and its variants). **AdaGrad does not**: its rate only falls, so it creeps in. Plain GD with a small enough $\eta$ does not either.

**Cures:** a decaying global schedule on top of RMSProp (§5.8), or a smaller $\eta$, or a longer memory ($\beta$ closer to 1).

### 5.3.2 The role of β, in one table

| $\beta$ | memory (≈ $1/(1-\beta)$ steps) | first step (from $v=0$) | behaviour |
|---|---|---|---|
| 0 | 1 step | $\eta\,\mathrm{sign}(g)$ | pure sign descent, very jumpy |
| 0.5 | 2 | $\eta g/\sqrt{0.5g^2}=1.41\eta$ | forgets fast, rattles near the minimum |
| 0.9 | 10 | $3.16\eta$ | course default |
| 0.99 | 100 | $10\eta$ | smooth but slow to react |
| → 1 | ∞ | huge | behaves more and more like AdaGrad (up to a scale) |

**[Exam] "All four statements about β are true" (Quiz 2).** Larger $\beta$ ⇒ longer memory, smoother $v$; smaller $\beta$ ⇒ reacts faster to new gradients; $\beta$ controls how fast past squared gradients are forgotten; with $\beta=0$ only the current gradient matters.

### 5.3.3 RMSProp + momentum = Adam

If we feed RMSProp's denominator not the raw gradient but a **momentum** (moving average) of it, we get the core of Adam (§5.5). The exam phrases this as: *"Which optimiser combines RMSProp and momentum?"* **Adam.**

<details>
<summary><b>Try it yourself</b>: RMSProp, β = 0.9, η₀ = 0.01, ε = 0, gradients 10, 0, 0, 0. Effective rate at iteration 4?</summary>

$v=10,\ 9,\ 8.1,\ 7.29$ (the first $v$ is $0.1\times100=10$, then multiply by 0.9 each step). Rate $=0.01/\sqrt{7.29}=0.01/2.7=0.0037$. It keeps rising by $1/\sqrt{0.9}\approx1.054$ per zero-gradient step.

</details>

---

## 5.4 AdaDelta

RMSProp still needs a hand-tuned $\eta$. AdaDelta replaces $\eta$ with a running average of past **updates**:

$$v_t=\beta v_{t-1}+(1-\beta)(\nabla w_t)^2,\qquad \Delta w_t=-\frac{\sqrt{u_{t-1}+\epsilon}}{\sqrt{v_t+\epsilon}}\,\nabla w_t,$$
$$w_{t+1}=w_t+\Delta w_t,\qquad u_t=\beta u_{t-1}+(1-\beta)(\Delta w_t)^2.$$

- **No learning rate** to choose.
- First step (with $u_{-1}=0$): $\lvert\Delta w\rvert\approx\sqrt\epsilon/\sqrt{1-\beta}$; with $\epsilon=10^{-6}$, $\beta=0.9$ that is about **0.0032**. It starts cautiously and grows its steps as update history builds.
- If gradients shrink while past updates were large, $\sqrt u/\sqrt v$ grows: the rate adapts **upward**.

### 5.4.1 [Derivation] Where the numerator comes from: units

Zeiler's argument (2012). Think of $w$ as measured in metres and the loss as unitless. Then a gradient has units of $1/\text{m}$.

| Method | update $\Delta w$ | units of $\Delta w$ |
|---|---|---|
| SGD | $-\eta g$ | $1/\text{m}$ (wrong unless $\eta$ secretly carries $\text{m}^2$) |
| AdaGrad / RMSProp | $-\eta\,g/\sqrt{v}$ | unitless (wrong unless $\eta$ carries m) |
| Newton | $-g/H$ ($H$ = curvature, $1/\text{m}^2$) | **m** ✓ |
| AdaDelta | $-\frac{\sqrt{u_{t-1}}}{\sqrt{v_t}}g$, $u$ = running average of $(\Delta w)^2$ | $\frac{\text{m}}{1/\text{m}}\cdot\frac1{\text{m}}=$ **m** ✓ |

So AdaDelta puts the **running size of past updates** in the numerator. That makes the update have the units of $w$ (like Newton's method), and it removes $\eta$: there is nothing left to tune except $\beta$ and $\epsilon$.

### 5.4.2 Line by line on $\mathcal L=w^2$

$w_0=1$, $\beta=0.9$, $\epsilon=10^{-6}$, $u_{-1}=v_{-1}=0$.

| $t$ | $g_t=2w_t$ | $v_t=0.9v+0.1g^2$ | $\Delta w_t=-\frac{\sqrt{u_{t-1}+\epsilon}}{\sqrt{v_t+\epsilon}}g_t$ | $w_{t+1}$ | $u_t=0.9u+0.1\Delta w^2$ |
|---|---|---|---|---|---|
| 0 | 2.000 | 0.400 | $-\frac{0.001}{0.632}\times2=-0.00316$ | 0.99684 | $1.0\times10^{-6}$ |
| 1 | 1.994 | 0.757 | $-0.00324$ | 0.99360 | $1.95\times10^{-6}$ |
| 2 | 1.987 | 1.077 | $-0.00329$ | 0.99031 | $2.84\times10^{-6}$ |
| 3 | 1.981 | 1.361 | $-0.00333$ | 0.98698 | $3.66\times10^{-6}$ |

<div class="fig" role="img" aria-label="AdaDelta on L = w squared: position and effective learning rate">
<svg viewBox="0 0 700 262" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="185" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">position wₜ</text>
<line x1="50" y1="220" x2="320" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="134.3" x2="320" y2="134.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="48.6" x2="320" y2="48.6" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="40" x2="50" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="117.5" y1="40" x2="117.5" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="185" y1="40" x2="185" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="252.5" y1="40" x2="252.5" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="320" y1="40" x2="320" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="220" x2="320" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="50" y1="40" x2="50" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="50" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="117.5" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">100</text>
<text x="185" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">200</text>
<text x="252.5" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">300</text>
<text x="320" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">400</text>
<text x="43" y="224" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="43" y="138.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.5</text>
<text x="43" y="52.6" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="185" y="251" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">step t</text>
<polyline points="50,48.6 52.7,50.8 55.4,53.1 58.1,55.5 60.8,57.9 63.5,60.3 66.2,62.7 68.9,65.1 71.6,67.5 74.3,69.9 77,72.3 79.7,74.8 82.4,77.2 85.1,79.6 87.8,82 90.5,84.4 93.2,86.9 95.9,89.3 98.6,91.7 101.3,94.1 104,96.5 106.7,98.9 109.4,101.3 112.1,103.6 114.8,106 117.5,108.4 120.2,110.7 122.9,113.1 125.6,115.4 128.3,117.7 131,120 133.7,122.3 136.4,124.6 139.1,126.9 141.8,129.2 144.5,131.4 147.2,133.7 149.9,135.9 152.6,138.1 155.3,140.3 158,142.5 160.7,144.6 163.4,146.8 166.1,148.9 168.8,151 171.5,153.1 174.2,155.1 176.9,157.2 179.6,159.2 182.3,161.2 185,163.2 187.7,165.2 190.4,167.1 193.1,169 195.8,170.9 198.5,172.8 201.2,174.7 203.9,176.5 206.6,178.3 209.3,180 212,181.8 214.7,183.5 217.4,185.2 220.1,186.9 222.8,188.5 225.5,190.1 228.2,191.7 230.9,193.2 233.6,194.7 236.3,196.2 239,197.6 241.7,199 244.4,200.4 247.1,201.7 249.8,203 252.5,204.3 255.2,205.5 257.9,206.7 260.6,207.9 263.3,209 266,210 268.7,211 271.4,212 274.1,212.9 276.8,213.8 279.5,214.6 282.2,215.4 284.9,216.1 287.6,216.8 290.3,217.4 293,217.9 295.7,218.4 298.4,218.8 301.1,219.1 303.8,219.4 306.5,219.6 309.2,219.8 311.9,219.9 314.6,219.9 317.3,220 320,220" fill="none" style="stroke:var(--green-ink);stroke-width:2.6;stroke-linejoin:round"/>
<circle r="5" style="fill:var(--fg)"><animateMotion dur="7.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.8;1" path="M50,48.6 L52.7,50.8 L55.4,53.1 L58.1,55.5 L60.8,57.9 L63.5,60.3 L66.2,62.7 L68.9,65.1 L71.6,67.5 L74.3,69.9 L77,72.3 L79.7,74.8 L82.4,77.2 L85.1,79.6 L87.8,82 L90.5,84.4 L93.2,86.9 L95.9,89.3 L98.6,91.7 L101.3,94.1 L104,96.5 L106.7,98.9 L109.4,101.3 L112.1,103.6 L114.8,106 L117.5,108.4 L120.2,110.7 L122.9,113.1 L125.6,115.4 L128.3,117.7 L131,120 L133.7,122.3 L136.4,124.6 L139.1,126.9 L141.8,129.2 L144.5,131.4 L147.2,133.7 L149.9,135.9 L152.6,138.1 L155.3,140.3 L158,142.5 L160.7,144.6 L163.4,146.8 L166.1,148.9 L168.8,151 L171.5,153.1 L174.2,155.1 L176.9,157.2 L179.6,159.2 L182.3,161.2 L185,163.2 L187.7,165.2 L190.4,167.1 L193.1,169 L195.8,170.9 L198.5,172.8 L201.2,174.7 L203.9,176.5 L206.6,178.3 L209.3,180 L212,181.8 L214.7,183.5 L217.4,185.2 L220.1,186.9 L222.8,188.5 L225.5,190.1 L228.2,191.7 L230.9,193.2 L233.6,194.7 L236.3,196.2 L239,197.6 L241.7,199 L244.4,200.4 L247.1,201.7 L249.8,203 L252.5,204.3 L255.2,205.5 L257.9,206.7 L260.6,207.9 L263.3,209 L266,210 L268.7,211 L271.4,212 L274.1,212.9 L276.8,213.8 L279.5,214.6 L282.2,215.4 L284.9,216.1 L287.6,216.8 L290.3,217.4 L293,217.9 L295.7,218.4 L298.4,218.8 L301.1,219.1 L303.8,219.4 L306.5,219.6 L309.2,219.8 L311.9,219.9 L314.6,219.9 L317.3,220 L320,220"/></circle>
<text x="540" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">effective rate √uₜ₋₁ / √vₜ (log scale)</text>
<line x1="405" y1="220" x2="675" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="148" x2="675" y2="148" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="76" x2="675" y2="76" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="40" x2="405" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="472.5" y1="40" x2="472.5" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="540" y1="40" x2="540" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="607.5" y1="40" x2="607.5" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="675" y1="40" x2="675" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="220" x2="675" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="405" y1="40" x2="405" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="405" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="472.5" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">100</text>
<text x="540" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">200</text>
<text x="607.5" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">300</text>
<text x="675" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">400</text>
<text x="398" y="224" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.001</text>
<text x="398" y="152" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.01</text>
<text x="398" y="80" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.1</text>
<text x="540" y="251" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">step t</text>
<polyline points="405,205.7 407.7,203.4 410.4,202.4 413.1,201.6 415.8,200.9 418.5,200.3 421.2,199.7 423.9,199.1 426.6,198.6 429.3,198.1 432,197.5 434.7,197 437.4,196.5 440.1,196 442.8,195.5 445.5,194.9 448.2,194.4 450.9,193.9 453.6,193.4 456.3,192.8 459,192.3 461.7,191.8 464.4,191.3 467.1,190.7 469.8,190.2 472.5,189.6 475.2,189.1 477.9,188.6 480.6,188 483.3,187.4 486,186.9 488.7,186.3 491.4,185.7 494.1,185.2 496.8,184.6 499.5,184 502.2,183.4 504.9,182.8 507.6,182.2 510.3,181.5 513,180.9 515.7,180.3 518.4,179.6 521.1,179 523.8,178.3 526.5,177.6 529.2,177 531.9,176.3 534.6,175.5 537.3,174.8 540,174.1 542.7,173.3 545.4,172.6 548.1,171.8 550.8,171 553.5,170.2 556.2,169.4 558.9,168.5 561.6,167.6 564.3,166.8 567,165.9 569.7,164.9 572.4,164 575.1,163 577.8,162 580.5,160.9 583.2,159.9 585.9,158.7 588.6,157.6 591.3,156.4 594,155.2 596.7,154 599.4,152.6 602.1,151.3 604.8,149.9 607.5,148.4 610.2,146.9 612.9,145.3 615.6,143.6 618.3,141.8 621,140 623.7,138 626.4,136 629.1,133.8 631.8,131.5 634.5,129.1 637.2,126.4 639.9,123.7 642.6,120.7 645.3,117.4 648,114 650.7,110.2 653.4,106.2 656.1,101.9 658.8,97.2 661.5,92.2 664.2,86.8 666.9,81.2 669.6,75.3 672.3,69.3" fill="none" style="stroke:var(--blue-ink);stroke-width:2.4;stroke-linejoin:round"/>
<text x="411" y="199.7" text-anchor="start" style="fill:var(--blue-ink);font-size:11px;font-weight:700">0.0016</text>
<text x="669" y="60.7" text-anchor="end" style="fill:var(--blue-ink);font-size:11px;font-weight:700">0.15</text>
</svg>
<p class="fig-cap">AdaDelta (β = 0.9, ε = 10⁻⁶, no η) on L = w² from w = 1. Left: the weight walks to 0 at an almost constant speed (steps stay near 0.003) and then brakes. Right (log scale): the effective rate √u/√v starts at only 0.0016, set by √ε, and keeps rising as the gradients shrink, reaching 0.15 by step 400. Nobody chose a learning rate.</p>
</div>

**What the trace teaches.**
- **No $\eta$ appears anywhere.** The first step size is set by $\sqrt\epsilon$: $|\Delta w_0|=\frac{\sqrt\epsilon}{\sqrt{(1-\beta)g^2}}|g|=\frac{\sqrt\epsilon}{\sqrt{1-\beta}}=\frac{10^{-3}}{0.316}=0.0032$, independent of $g$.
- The **effective rate** $\sqrt{u_{t-1}+\epsilon}/\sqrt{v_t+\epsilon}$ starts at only $0.0016$ and keeps **rising** ($0.0026$ at step 100, $0.0099$ at step 300, $0.15$ at step 400): as the gradient shrinks near the minimum, $v$ shrinks faster than $u$. AdaDelta's rate can go **up**.
- The **step** itself stays almost constant (about $0.003$ to $0.0035$ for the first 200 steps), because a rising rate multiplies a falling gradient. The weight walks to the minimum at a steady pace and only brakes at the very end.
- A slow, safe start is the price of having no learning rate.

### 5.4.3 [Exam] Quiz-2 statements on AdaDelta

| Statement | Verdict | Why |
|---|---|---|
| "In steep regions both $v_t$ and $u_t$ decrease, preventing the rate from collapsing" | ✗ | in steep regions gradients are large, so $v_t$ **grows** |
| "In low-curvature regions $v_t$ decreases, so the rate $\sqrt u/\sqrt v$ rises" | ✓ | small gradients shrink $v$ |
| "The numerator uses only the current gradients" | ✗ | it is built from past **updates** $\Delta w^2$ |
| "It does not need a learning rate" | ✓ | $\eta$ is replaced by $\sqrt{u_{t-1}+\epsilon}$ |
| "It is sensitive to the initial learning rate $\eta_0$" | ✗ | there is no $\eta_0$ |

> [!WARNING]
> **Index trap.** The numerator uses $u_{t-1}$ (the history **before** this step), the denominator uses $v_t$ (which already includes the current gradient). Swapping them changes every number in the trace.

<details>
<summary><b>Try it yourself</b>: with β = 0.95 and ε = 10⁻⁶, how big is AdaDelta's first step?</summary>

$\sqrt\epsilon/\sqrt{1-\beta}=10^{-3}/\sqrt{0.05}=10^{-3}/0.2236=0.0045$, whatever the gradient.

</details>

---

## 5.5 Adam (Adaptive Moments)

Momentum (first moment) + RMSProp (second moment) + **bias correction**:

$$m_t=\beta_1m_{t-1}+(1-\beta_1)\nabla w_t,\qquad v_t=\beta_2v_{t-1}+(1-\beta_2)(\nabla w_t)^2,$$
$$\hat m_t=\frac{m_t}{1-\beta_1^{\,t}},\qquad \hat v_t=\frac{v_t}{1-\beta_2^{\,t}},\qquad w_{t+1}=w_t-\frac{\eta}{\sqrt{\hat v_t}+\epsilon}\,\hat m_t,$$

with typical $\beta_1=0.9$, $\beta_2=0.999$, and $t=1,2,\dots$ (starting at 1).

**[Derivation] Why bias correction?** Unroll: $m_t=(1-\beta_1)\sum_{\tau=1}^t\beta_1^{\,t-\tau}g_\tau$. If the gradients have a steady mean $\mathbb E[g]$:
$$\mathbb E[m_t]=\mathbb E[g](1-\beta_1)\frac{1-\beta_1^{\,t}}{1-\beta_1}=(1-\beta_1^{\,t})\,\mathbb E[g].$$
So $m_t$ underestimates by exactly $1-\beta_1^t$; dividing fixes it. Same for $v_t$ with $\beta_2$. It matters most early: at $t=1$ with $\beta_2=0.999$ the factor is 0.001.

<div class="fig" role="img" aria-label="Plots of raw and bias-corrected Adam moment estimates">
<svg viewBox="0 0 700 252" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="190" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">first moment, β₁ = 0.9, g = 1</text>
<text x="525" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">second moment, β₂ = 0.999, g = 1</text>
<line x1="55" y1="210" x2="325" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="140.4" x2="325" y2="140.4" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="70.9" x2="325" y2="70.9" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="50" x2="55" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="111.8" y1="50" x2="111.8" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="182.9" y1="50" x2="182.9" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="253.9" y1="50" x2="253.9" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="325" y1="50" x2="325" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="210" x2="325" y2="210" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="55" y1="50" x2="55" y2="210" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="55" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1</text><text x="111.8" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">5</text><text x="182.9" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">10</text><text x="253.9" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">15</text><text x="325" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">20</text><text x="48" y="214" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="48" y="144.4" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.5</text><text x="48" y="74.9" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<line x1="395" y1="210" x2="655" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="395" y1="140.4" x2="655" y2="140.4" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="395" y1="70.9" x2="655" y2="70.9" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="395" y1="50" x2="395" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="449.7" y1="50" x2="449.7" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="518.2" y1="50" x2="518.2" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="586.6" y1="50" x2="586.6" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="655" y1="50" x2="655" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="395" y1="210" x2="655" y2="210" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="395" y1="50" x2="395" y2="210" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="395" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1</text><text x="449.7" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">5</text><text x="518.2" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">10</text><text x="586.6" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">15</text><text x="655" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">20</text><text x="388" y="214" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="388" y="144.4" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.5</text><text x="388" y="74.9" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<polyline points="55,196.1 69.2,183.6 83.4,172.3 97.6,162.2 111.8,153 126.1,144.8 140.3,137.4 154.5,130.8 168.7,124.8 182.9,119.4 197.1,114.5 211.3,110.2 225.5,106.2 239.7,102.7 253.9,99.5 268.2,96.7 282.4,94.1 296.6,91.8 310.8,89.7 325,87.8" fill="none" style="stroke:var(--red-ink);stroke-width:2.8;stroke-linejoin:round;stroke-linecap:round"/>
<polyline points="55,70.9 69.2,70.9 83.4,70.9 97.6,70.9 111.8,70.9 126.1,70.9 140.3,70.9 154.5,70.9 168.7,70.9 182.9,70.9 197.1,70.9 211.3,70.9 225.5,70.9 239.7,70.9 253.9,70.9 268.2,70.9 282.4,70.9 296.6,70.9 310.8,70.9 325,70.9" fill="none" style="stroke:var(--green-ink);stroke-width:2.8;stroke-linejoin:round;stroke-linecap:round;stroke-dasharray:6 4"/>
<polyline points="395,209.9 408.7,209.7 422.4,209.6 436.1,209.4 449.7,209.3 463.4,209.2 477.1,209 490.8,208.9 504.5,208.8 518.2,208.6 531.8,208.5 545.5,208.3 559.2,208.2 572.9,208.1 586.6,207.9 600.3,207.8 613.9,207.7 627.6,207.5 641.3,207.4 655,207.2" fill="none" style="stroke:var(--red-ink);stroke-width:2.8;stroke-linejoin:round;stroke-linecap:round"/>
<polyline points="395,70.9 408.7,70.9 422.4,70.9 436.1,70.9 449.7,70.9 463.4,70.9 477.1,70.9 490.8,70.9 504.5,70.9 518.2,70.9 531.8,70.9 545.5,70.9 559.2,70.9 572.9,70.9 586.6,70.9 600.3,70.9 613.9,70.9 627.6,70.9 641.3,70.9 655,70.9" fill="none" style="stroke:var(--green-ink);stroke-width:2.8;stroke-linejoin:round;stroke-linecap:round;stroke-dasharray:6 4"/>
<circle cx="55" cy="196.1" r="5" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<text x="64" y="200.1" text-anchor="start" style="fill:var(--red-ink);font-size:11px;font-weight:700">t = 1: only 0.1 of the truth</text>
<circle cx="395" cy="209.9" r="5" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<text x="404" y="201.9" text-anchor="start" style="fill:var(--red-ink);font-size:11px;font-weight:700">t = 1: only 0.001</text>
<text x="321" y="62.9" text-anchor="end" style="fill:var(--green-ink);font-size:11px;font-weight:700">corrected m̂ = 1</text>
<text x="651" y="62.9" text-anchor="end" style="fill:var(--green-ink);font-size:11px;font-weight:700">corrected v̂ = 1</text>
<text x="211.3" y="101.5" text-anchor="middle" style="fill:var(--red-ink);font-size:11px;font-weight:700">raw m_t</text>
<text x="545.5" y="193.3" text-anchor="middle" style="fill:var(--red-ink);font-size:11px;font-weight:700">raw v_t</text>
<text x="190" y="238" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">step t</text>
<text x="525" y="238" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">step t</text>
</svg>
<p class="fig-cap">Because m and v start at 0 they under-estimate early on, by exactly 1 − βᵗ. For the second moment (β₂ = 0.999) that is a factor of 0.001 at the first step. Dividing by 1 − βᵗ restores the true value (green) from step 1.</p>
</div>

**[Ex]** $\mathcal L=w^2$, $w_0=1$, $\eta=0.1$, defaults, $\epsilon\approx0$.

| $t$ | $g$ | $m_t$ | $v_t$ | $\hat m_t$ | $\hat v_t$ | step | $w_t$ |
|---|---|---|---|---|---|---|---|
| 1 | 2.0 | 0.2 | 0.004 | 2.000 | 4.000 | 0.1000 | **0.9000** |
| 2 | 1.8 | 0.36 | 0.007236 | 1.895 | 3.620 | 0.0996 | **0.8004** |

**Line by line, row $t=1$** ($g=2w_0=2$, $m_0=v_0=0$):

| Quantity | Calculation | Value |
|---|---|---|
| $m_1$ | $0.9\times0+0.1\times2$ | 0.2 |
| $v_1$ | $0.999\times0+0.001\times2^2$ | 0.004 |
| $\hat m_1$ | $0.2/(1-0.9^1)=0.2/0.1$ | 2.0 |
| $\hat v_1$ | $0.004/(1-0.999^1)=0.004/0.001$ | 4.0 |
| step | $\eta\hat m_1/\sqrt{\hat v_1}=0.1\times2/2$ | 0.1 |
| new $w$ | $1-0.1$ | 0.9 |

<div class="fig" role="img" aria-label="Three plots showing how the Adam learning rate and decay rates change its path">
<svg viewBox="0 0 700 270" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="135" y="28" text-anchor="middle" style="fill:var(--fg);font-size:11.5px;font-weight:700">η (β₁ = 0.9, β₂ = 0.999)</text>
<line x1="55" y1="198.6" x2="215" y2="198.6" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="152.9" x2="215" y2="152.9" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="107.1" x2="215" y2="107.1" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="61.4" x2="215" y2="61.4" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="50" x2="55" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="135" y1="50" x2="135" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="215" y1="50" x2="215" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="152.9" x2="215" y2="152.9" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="55" y1="210" x2="215" y2="210" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="55" y1="50" x2="55" y2="210" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="55" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="135" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">30</text><text x="215" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">60</text><text x="48" y="202.6" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">-0.4</text><text x="48" y="156.9" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="48" y="111.1" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.4</text><text x="48" y="65.4" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.8</text>
<polyline points="55,55.7 57.7,56.9 60.3,58 63,59.1 65.7,60.3 68.3,61.4 71,62.6 73.7,63.7 76.3,64.8 79,66 81.7,67.1 84.3,68.2 87,69.3 89.7,70.5 92.3,71.6 95,72.7 97.7,73.8 100.3,74.9 103,76 105.7,77.1 108.3,78.2 111,79.3 113.7,80.4 116.3,81.4 119,82.5 121.7,83.6 124.3,84.6 127,85.7 129.7,86.7 132.3,87.8 135,88.8 137.7,89.8 140.3,90.8 143,91.8 145.7,92.8 148.3,93.8 151,94.8 153.7,95.8 156.3,96.8 159,97.7 161.7,98.7 164.3,99.6 167,100.6 169.7,101.5 172.3,102.4 175,103.3 177.7,104.2 180.3,105.1 183,106 185.7,106.9 188.3,107.7 191,108.6 193.7,109.4 196.3,110.3 199,111.1 201.7,111.9 204.3,112.7 207,113.5 209.7,114.3 212.3,115.1 215,115.8" fill="none" style="stroke:var(--blue-ink);stroke-width:2.2;stroke-linejoin:round"/>
<line x1="63" y1="232" x2="77" y2="232" style="stroke:var(--blue-ink);stroke-width:3;stroke-linecap:round"/>
<text x="81" y="236" text-anchor="start" style="fill:var(--fg-2);font-size:10px;font-weight:400">0.01</text>
<polyline points="55,55.7 57.7,59.1 60.3,62.6 63,66 65.7,69.4 68.3,72.8 71,76.2 73.7,79.5 76.3,82.9 79,86.2 81.7,89.5 84.3,92.7 87,95.9 89.7,99.1 92.3,102.2 95,105.3 97.7,108.4 100.3,111.3 103,114.2 105.7,117.1 108.3,119.8 111,122.5 113.7,125.2 116.3,127.7 119,130.1 121.7,132.5 124.3,134.8 127,136.9 129.7,139 132.3,141 135,142.9 137.7,144.6 140.3,146.3 143,147.9 145.7,149.3 148.3,150.7 151,151.9 153.7,153 156.3,154.1 159,155 161.7,155.8 164.3,156.6 167,157.2 169.7,157.8 172.3,158.2 175,158.6 177.7,158.9 180.3,159.2 183,159.3 185.7,159.4 188.3,159.5 191,159.4 193.7,159.4 196.3,159.3 199,159.1 201.7,158.9 204.3,158.7 207,158.4 209.7,158.2 212.3,157.9 215,157.5" fill="none" style="stroke:var(--green-ink);stroke-width:2.2;stroke-linejoin:round"/>
<line x1="103" y1="232" x2="117" y2="232" style="stroke:var(--green-ink);stroke-width:3;stroke-linecap:round"/>
<text x="121" y="236" text-anchor="start" style="fill:var(--fg-2);font-size:10px;font-weight:400">0.03</text>
<polyline points="55,55.7 57.7,67.1 60.3,78.5 63,89.8 65.7,100.8 68.3,111.7 71,122.1 73.7,132.1 76.3,141.6 79,150.3 81.7,158.1 84.3,165 87,170.8 89.7,175.4 92.3,178.9 95,181.2 97.7,182.4 100.3,182.6 103,181.9 105.7,180.4 108.3,178.2 111,175.5 113.7,172.4 116.3,168.9 119,165.3 121.7,161.6 124.3,158 127,154.6 129.7,151.4 132.3,148.5 135,146 137.7,144 140.3,142.4 143,141.4 145.7,140.8 148.3,140.7 151,141.1 153.7,141.8 156.3,142.8 159,144.2 161.7,145.7 164.3,147.3 167,149 169.7,150.7 172.3,152.3 175,153.8 177.7,155.1 180.3,156.2 183,157.1 185.7,157.7 188.3,158.1 191,158.2 193.7,158.1 196.3,157.8 199,157.3 201.7,156.7 204.3,155.9 207,155.1 209.7,154.3 212.3,153.5 215,152.7" fill="none" style="stroke:var(--yellow-ink);stroke-width:2.2;stroke-linejoin:round"/>
<line x1="143" y1="232" x2="157" y2="232" style="stroke:var(--yellow-ink);stroke-width:3;stroke-linecap:round"/>
<text x="161" y="236" text-anchor="start" style="fill:var(--fg-2);font-size:10px;font-weight:400">0.1</text>
<polyline points="55,55.7 57.7,90 60.3,123.1 63,153.4 65.7,178.1 68.3,194.7 71,202.3 73.7,202.4 76.3,196.7 79,187 81.7,174.9 84.3,161.9 87,149.3 89.7,138.3 92.3,129.9 95,124.8 97.7,123.1 100.3,124.7 103,128.9 105.7,135.2 108.3,142.6 111,150.5 113.7,157.8 116.3,164 119,168.5 121.7,170.8 124.3,171 127,169.2 129.7,165.8 132.3,161.2 135,156.2 137.7,151.2 140.3,146.8 143,143.5 145.7,141.7 148.3,141.3 151,142.3 153.7,144.5 156.3,147.6 159,151 161.7,154.3 164.3,157.2 167,159.2 169.7,160.2 172.3,160.2 175,159.3 177.7,157.5 180.3,155.3 183,153 185.7,150.8 188.3,149.2 191,148.2 193.7,147.9 196.3,148.4 199,149.5 201.7,150.9 204.3,152.5 207,154 209.7,155.2 212.3,156 215,156.2" fill="none" style="stroke:var(--red-ink);stroke-width:2.2;stroke-linejoin:round"/>
<line x1="183" y1="232" x2="197" y2="232" style="stroke:var(--red-ink);stroke-width:3;stroke-linecap:round"/>
<text x="201" y="236" text-anchor="start" style="fill:var(--fg-2);font-size:10px;font-weight:400">0.3</text>
<text x="135" y="258" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">step t  (y-coordinate)</text>
<text x="350" y="28" text-anchor="middle" style="fill:var(--fg);font-size:11.5px;font-weight:700">β₁ (η = 0.05)</text>
<line x1="270" y1="198.6" x2="430" y2="198.6" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="270" y1="152.9" x2="430" y2="152.9" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="270" y1="107.1" x2="430" y2="107.1" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="270" y1="61.4" x2="430" y2="61.4" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="270" y1="50" x2="270" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="350" y1="50" x2="350" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="430" y1="50" x2="430" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="270" y1="152.9" x2="430" y2="152.9" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="270" y1="210" x2="430" y2="210" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="270" y1="50" x2="270" y2="210" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="270" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="350" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">30</text><text x="430" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">60</text><text x="263" y="202.6" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">-0.4</text><text x="263" y="156.9" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="263" y="111.1" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.4</text><text x="263" y="65.4" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.8</text>
<polyline points="270,55.7 272.7,61.4 275.3,67 278,72.3 280.7,77.5 283.3,82.5 286,87.3 288.7,91.9 291.3,96.3 294,100.5 296.7,104.5 299.3,108.2 302,111.8 304.7,115.2 307.3,118.4 310,121.4 312.7,124.2 315.3,126.8 318,129.3 320.7,131.5 323.3,133.6 326,135.5 328.7,137.3 331.3,138.9 334,140.4 336.7,141.8 339.3,143 342,144.1 344.7,145.1 347.3,146 350,146.8 352.7,147.6 355.3,148.2 358,148.8 360.7,149.3 363.3,149.8 366,150.2 368.7,150.5 371.3,150.8 374,151.1 376.7,151.3 379.3,151.6 382,151.7 384.7,151.9 387.3,152 390,152.2 392.7,152.3 395.3,152.3 398,152.4 400.7,152.5 403.3,152.5 406,152.6 408.7,152.6 411.3,152.7 414,152.7 416.7,152.7 419.3,152.7 422,152.8 424.7,152.8 427.3,152.8 430,152.8" fill="none" style="stroke:var(--blue-ink);stroke-width:2.2;stroke-linejoin:round"/>
<line x1="278" y1="232" x2="292" y2="232" style="stroke:var(--blue-ink);stroke-width:3;stroke-linecap:round"/>
<text x="296" y="236" text-anchor="start" style="fill:var(--fg-2);font-size:10px;font-weight:400">0</text>
<polyline points="270,55.7 272.7,61.4 275.3,67.1 278,72.6 280.7,78.1 283.3,83.3 286,88.4 288.7,93.3 291.3,98 294,102.4 296.7,106.7 299.3,110.7 302,114.4 304.7,118 307.3,121.3 310,124.4 312.7,127.3 315.3,130 318,132.4 320.7,134.7 323.3,136.7 326,138.6 328.7,140.3 331.3,141.9 334,143.3 336.7,144.5 339.3,145.6 342,146.6 344.7,147.5 347.3,148.2 350,148.9 352.7,149.5 355.3,150 358,150.4 360.7,150.8 363.3,151.1 366,151.4 368.7,151.7 371.3,151.9 374,152 376.7,152.2 379.3,152.3 382,152.4 384.7,152.5 387.3,152.6 390,152.6 392.7,152.7 395.3,152.7 398,152.7 400.7,152.8 403.3,152.8 406,152.8 408.7,152.8 411.3,152.8 414,152.8 416.7,152.8 419.3,152.8 422,152.8 424.7,152.8 427.3,152.9 430,152.9" fill="none" style="stroke:var(--green-ink);stroke-width:2.2;stroke-linejoin:round"/>
<line x1="318" y1="232" x2="332" y2="232" style="stroke:var(--green-ink);stroke-width:3;stroke-linecap:round"/>
<text x="336" y="236" text-anchor="start" style="fill:var(--fg-2);font-size:10px;font-weight:400">0.5</text>
<polyline points="270,55.7 272.7,61.4 275.3,67.1 278,72.8 280.7,78.5 283.3,84.1 286,89.6 288.7,95.1 291.3,100.5 294,105.9 296.7,111.1 299.3,116.2 302,121.1 304.7,125.9 307.3,130.5 310,134.9 312.7,139.1 315.3,143 318,146.7 320.7,150.1 323.3,153.3 326,156.2 328.7,158.7 331.3,161 334,162.9 336.7,164.6 339.3,166 342,167 344.7,167.8 347.3,168.3 350,168.6 352.7,168.6 355.3,168.4 358,168.1 360.7,167.5 363.3,166.8 366,166 368.7,165 371.3,164 374,162.8 376.7,161.7 379.3,160.5 382,159.3 384.7,158.1 387.3,157 390,155.9 392.7,154.8 395.3,153.8 398,152.9 400.7,152.1 403.3,151.3 406,150.7 408.7,150.1 411.3,149.6 414,149.3 416.7,149 419.3,148.8 422,148.7 424.7,148.7 427.3,148.8 430,148.9" fill="none" style="stroke:var(--yellow-ink);stroke-width:2.2;stroke-linejoin:round"/>
<line x1="358" y1="232" x2="372" y2="232" style="stroke:var(--yellow-ink);stroke-width:3;stroke-linecap:round"/>
<text x="376" y="236" text-anchor="start" style="fill:var(--fg-2);font-size:10px;font-weight:400">0.9</text>
<polyline points="270,55.7 272.7,61.4 275.3,67.1 278,72.8 280.7,78.5 283.3,84.2 286,89.9 288.7,95.5 291.3,101.1 294,106.7 296.7,112.3 299.3,117.8 302,123.2 304.7,128.5 307.3,133.8 310,139 312.7,144.1 315.3,149 318,153.8 320.7,158.5 323.3,162.9 326,167.2 328.7,171.3 331.3,175.2 334,178.8 336.7,182.2 339.3,185.3 342,188.1 344.7,190.7 347.3,193.1 350,195.1 352.7,196.9 355.3,198.4 358,199.7 360.7,200.8 363.3,201.6 366,202.2 368.7,202.5 371.3,202.7 374,202.7 376.7,202.5 379.3,202.1 382,201.6 384.7,200.9 387.3,200.1 390,199.1 392.7,198 395.3,196.8 398,195.5 400.7,194.1 403.3,192.6 406,191 408.7,189.3 411.3,187.5 414,185.7 416.7,183.8 419.3,181.9 422,179.9 424.7,177.9 427.3,175.8 430,173.7" fill="none" style="stroke:var(--red-ink);stroke-width:2.2;stroke-linejoin:round"/>
<line x1="398" y1="232" x2="412" y2="232" style="stroke:var(--red-ink);stroke-width:3;stroke-linecap:round"/>
<text x="416" y="236" text-anchor="start" style="fill:var(--fg-2);font-size:10px;font-weight:400">0.99</text>
<text x="350" y="258" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">step t  (y-coordinate)</text>
<text x="565" y="28" text-anchor="middle" style="fill:var(--fg);font-size:11.5px;font-weight:700">β₂ (η = 0.05)</text>
<line x1="485" y1="198.6" x2="645" y2="198.6" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="485" y1="152.9" x2="645" y2="152.9" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="485" y1="107.1" x2="645" y2="107.1" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="485" y1="61.4" x2="645" y2="61.4" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="485" y1="50" x2="485" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="565" y1="50" x2="565" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="645" y1="50" x2="645" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="485" y1="152.9" x2="645" y2="152.9" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="485" y1="210" x2="645" y2="210" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="485" y1="50" x2="485" y2="210" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="485" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="565" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">30</text><text x="645" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">60</text><text x="478" y="202.6" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">-0.4</text><text x="478" y="156.9" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="478" y="111.1" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.4</text><text x="478" y="65.4" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.8</text>
<polyline points="485,55.7 487.7,61.4 490.3,67.1 493,72.8 495.7,78.5 498.3,84.2 501,89.9 503.7,95.6 506.3,101.2 509,106.8 511.7,112.4 514.3,117.9 517,123.3 519.7,128.7 522.3,133.9 525,139.1 527.7,144.1 530.3,148.9 533,153.5 535.7,157.7 538.3,161.7 541,165.3 543.7,168.4 546.3,170.9 549,173 551.7,174.5 554.3,175.4 557,175.8 559.7,175.6 562.3,175 565,174 567.7,172.6 570.3,170.8 573,168.8 575.7,166.5 578.3,164.1 581,161.5 583.7,158.8 586.3,156.2 589,153.5 591.7,151 594.3,148.7 597,146.7 599.7,145 602.3,143.7 605,142.8 607.7,142.4 610.3,142.5 613,143 615.7,143.8 618.3,145.1 621,146.5 623.7,148.2 626.3,150 629,151.9 631.7,153.7 634.3,155.3 637,156.8 639.7,157.9 642.3,158.6 645,158.8" fill="none" style="stroke:var(--blue-ink);stroke-width:2.2;stroke-linejoin:round"/>
<line x1="493" y1="232" x2="507" y2="232" style="stroke:var(--blue-ink);stroke-width:3;stroke-linecap:round"/>
<text x="511" y="236" text-anchor="start" style="fill:var(--fg-2);font-size:10px;font-weight:400">0.9</text>
<polyline points="485,55.7 487.7,61.4 490.3,67.1 493,72.8 495.7,78.5 498.3,84.1 501,89.7 503.7,95.2 506.3,100.6 509,105.9 511.7,111.2 514.3,116.3 517,121.3 519.7,126.1 522.3,130.7 525,135.2 527.7,139.4 530.3,143.4 533,147.2 535.7,150.7 538.3,153.9 541,156.8 543.7,159.4 546.3,161.7 549,163.7 551.7,165.4 554.3,166.7 557,167.8 559.7,168.5 562.3,169 565,169.2 567.7,169.1 570.3,168.9 573,168.4 575.7,167.7 578.3,166.9 581,165.9 583.7,164.9 586.3,163.7 589,162.5 591.7,161.2 594.3,159.9 597,158.6 599.7,157.4 602.3,156.1 605,155 607.7,153.9 610.3,152.8 613,151.9 615.7,151.1 618.3,150.3 621,149.7 623.7,149.2 626.3,148.8 629,148.5 631.7,148.4 634.3,148.3 637,148.3 639.7,148.4 642.3,148.6 645,148.8" fill="none" style="stroke:var(--green-ink);stroke-width:2.2;stroke-linejoin:round"/>
<line x1="533" y1="232" x2="547" y2="232" style="stroke:var(--green-ink);stroke-width:3;stroke-linecap:round"/>
<text x="551" y="236" text-anchor="start" style="fill:var(--fg-2);font-size:10px;font-weight:400">0.99</text>
<polyline points="485,55.7 487.7,61.4 490.3,67.1 493,72.8 495.7,78.5 498.3,84.1 501,89.6 503.7,95.1 506.3,100.5 509,105.9 511.7,111.1 514.3,116.2 517,121.1 519.7,125.9 522.3,130.5 525,134.9 527.7,139.1 530.3,143 533,146.7 535.7,150.1 538.3,153.3 541,156.2 543.7,158.7 546.3,161 549,162.9 551.7,164.6 554.3,166 557,167 559.7,167.8 562.3,168.3 565,168.6 567.7,168.6 570.3,168.4 573,168.1 575.7,167.5 578.3,166.8 581,166 583.7,165 586.3,164 589,162.8 591.7,161.7 594.3,160.5 597,159.3 599.7,158.1 602.3,157 605,155.9 607.7,154.8 610.3,153.8 613,152.9 615.7,152.1 618.3,151.3 621,150.7 623.7,150.1 626.3,149.6 629,149.3 631.7,149 634.3,148.8 637,148.7 639.7,148.7 642.3,148.8 645,148.9" fill="none" style="stroke:var(--yellow-ink);stroke-width:2.2;stroke-linejoin:round"/>
<line x1="573" y1="232" x2="587" y2="232" style="stroke:var(--yellow-ink);stroke-width:3;stroke-linecap:round"/>
<text x="591" y="236" text-anchor="start" style="fill:var(--fg-2);font-size:10px;font-weight:400">0.999</text>
<text x="565" y="258" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">step t  (y-coordinate)</text>
</svg>
<p class="fig-cap">Adam on the ravine (y is the slow coordinate; the target is y = 0). Left: a bigger η crosses the valley faster but rings around the floor, and a tiny η crawls. Middle: β₁ is momentum, and β₁ = 0.99 overshoots (to y = −0.37). Right: a smaller β₂ forgets old gradient sizes faster and so reacts sooner.</p>
</div>

<details>
<summary><b>Try it yourself</b>: why is Adam's first step exactly η·sign(g)?</summary>

At $t=1$ the corrected estimates are $\hat m_1=g$ and $\hat v_1=g^2$, so the step is $\eta g/\sqrt{g^2}=\eta\,g/\lvert g\rvert=\eta\,\mathrm{sign}(g)$ whatever the size of $g$. (Try $g=2000$: the step is still 0.1.)

</details>

- **Without** correction the first step would be $0.1\cdot0.2/\sqrt{0.004}=0.316$: over 3× too large.
- **With** correction the first step is exactly $\eta\,\text{sign}(g)$. Adam's step is roughly $\eta$ regardless of gradient scale. On the bowl: $(1,1)\to(0.9,0.9)\to(0.800,0.800)\to(0.702,0.702)$.

### 5.5.1 [Exam] What goes wrong without bias correction

Quiz 2 asks this as a concept question, and the numbers make it obvious. Constant gradient $g=1$, $\beta_1=0.9$, $\beta_2=0.999$:

| $t$ | $m_t$ | $v_t$ | raw step $m_t/\sqrt{v_t}$ (×η) | corrected $\hat m_t/\sqrt{\hat v_t}$ (×η) |
|---|---|---|---|---|
| 1 | 0.1 | 0.001 | **3.162** | 1 |
| 2 | 0.19 | 0.001999 | 4.250 | 1 |
| 3 | 0.271 | 0.002997 | 4.950 | 1 |
| 4 | 0.3439 | 0.003994 | 5.442 | 1 |
| 5 | 0.4095 | 0.004990 | 5.797 | 1 |

<div class="fig" role="img" aria-label="Adam step size with and without bias correction for a constant gradient">
<svg viewBox="0 0 640 262" width="640" style="font-family:var(--font)" aria-hidden="true">
<text x="330" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">step size in units of η</text>
<line x1="70" y1="220" x2="590" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="175" x2="590" y2="175" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="130" x2="590" y2="130" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="85" x2="590" y2="85" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="40" x2="590" y2="40" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="40" x2="70" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="149.3" y1="40" x2="149.3" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="237.5" y1="40" x2="237.5" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="325.6" y1="40" x2="325.6" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="413.7" y1="40" x2="413.7" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="501.9" y1="40" x2="501.9" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="590" y1="40" x2="590" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="220" x2="590" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="70" y1="40" x2="70" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="70" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="149.3" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">10</text>
<text x="237.5" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">20</text>
<text x="325.6" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">30</text>
<text x="413.7" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">40</text>
<text x="501.9" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">50</text>
<text x="590" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">60</text>
<text x="63" y="224" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="63" y="179" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="63" y="134" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">4</text>
<text x="63" y="89" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">6</text>
<text x="63" y="44" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">8</text>
<text x="330" y="251" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">iteration t</text>
<polyline points="70,148.8 78.8,124.4 87.6,108.6 96.4,97.6 105.3,89.6 114.1,83.7 122.9,79.5 131.7,76.5 140.5,74.4 149.3,73.1 158.1,72.4 166.9,72.2 175.8,72.4 184.6,72.9 193.4,73.6 202.2,74.5 211,75.6 219.8,76.9 228.6,78.2 237.5,79.6 246.3,81 255.1,82.5 263.9,84 272.7,85.6 281.5,87.1 290.3,88.7 299.2,90.2 308,91.7 316.8,93.2 325.6,94.7 334.4,96.2 343.2,97.6 352,99 360.8,100.4 369.7,101.7 378.5,103.1 387.3,104.4 396.1,105.6 404.9,106.9 413.7,108.1 422.5,109.3 431.4,110.4 440.2,111.5 449,112.6 457.8,113.7 466.6,114.7 475.4,115.8 484.2,116.8 493.1,117.7 501.9,118.7 510.7,119.6 519.5,120.5 528.3,121.4 537.1,122.2 545.9,123.1 554.7,123.9 563.6,124.7 572.4,125.4 581.2,126.2 590,127" fill="none" style="stroke:var(--red-ink);stroke-width:2.6;stroke-linejoin:round"/>
<circle r="5" style="fill:var(--fg)"><animateMotion dur="7.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.8;1" path="M70,148.8 L78.8,124.4 L87.6,108.6 L96.4,97.6 L105.3,89.6 L114.1,83.7 L122.9,79.5 L131.7,76.5 L140.5,74.4 L149.3,73.1 L158.1,72.4 L166.9,72.2 L175.8,72.4 L184.6,72.9 L193.4,73.6 L202.2,74.5 L211,75.6 L219.8,76.9 L228.6,78.2 L237.5,79.6 L246.3,81 L255.1,82.5 L263.9,84 L272.7,85.6 L281.5,87.1 L290.3,88.7 L299.2,90.2 L308,91.7 L316.8,93.2 L325.6,94.7 L334.4,96.2 L343.2,97.6 L352,99 L360.8,100.4 L369.7,101.7 L378.5,103.1 L387.3,104.4 L396.1,105.6 L404.9,106.9 L413.7,108.1 L422.5,109.3 L431.4,110.4 L440.2,111.5 L449,112.6 L457.8,113.7 L466.6,114.7 L475.4,115.8 L484.2,116.8 L493.1,117.7 L501.9,118.7 L510.7,119.6 L519.5,120.5 L528.3,121.4 L537.1,122.2 L545.9,123.1 L554.7,123.9 L563.6,124.7 L572.4,125.4 L581.2,126.2 L590,127"/></circle>
<polyline points="70,197.5 78.8,197.5 87.6,197.5 96.4,197.5 105.3,197.5 114.1,197.5 122.9,197.5 131.7,197.5 140.5,197.5 149.3,197.5 158.1,197.5 166.9,197.5 175.8,197.5 184.6,197.5 193.4,197.5 202.2,197.5 211,197.5 219.8,197.5 228.6,197.5 237.5,197.5 246.3,197.5 255.1,197.5 263.9,197.5 272.7,197.5 281.5,197.5 290.3,197.5 299.2,197.5 308,197.5 316.8,197.5 325.6,197.5 334.4,197.5 343.2,197.5 352,197.5 360.8,197.5 369.7,197.5 378.5,197.5 387.3,197.5 396.1,197.5 404.9,197.5 413.7,197.5 422.5,197.5 431.4,197.5 440.2,197.5 449,197.5 457.8,197.5 466.6,197.5 475.4,197.5 484.2,197.5 493.1,197.5 501.9,197.5 510.7,197.5 519.5,197.5 528.3,197.5 537.1,197.5 545.9,197.5 554.7,197.5 563.6,197.5 572.4,197.5 581.2,197.5 590,197.5" fill="none" style="stroke:var(--green-ink);stroke-width:2.6;stroke-linejoin:round"/>
<circle cx="70" cy="148.8" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="105.3" cy="89.6" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<text x="76" y="142.8" text-anchor="start" style="fill:var(--red-ink);font-size:11px;font-weight:700">3.16</text>
<text x="111.3" y="83.6" text-anchor="start" style="fill:var(--red-ink);font-size:11px;font-weight:700">5.80</text>
<text x="586" y="119" text-anchor="end" style="fill:var(--red-ink);font-size:11px;font-weight:700">no correction: m/√v</text>
<text x="586" y="189.5" text-anchor="end" style="fill:var(--green-ink);font-size:11px;font-weight:700">with correction: m̂/√v̂ = 1</text>
</svg>
<p class="fig-cap">Constant gradient g = 1, β₁ = 0.9, β₂ = 0.999. Without correction the step is m/√v: 3.16η at t = 1, 5.8η at t = 5 and a peak of 6.6η at t = 12, because √v starts even further below its true value than m does; it then drifts down very slowly. With correction the step is exactly η from the very first iteration.</p>
</div>

**Why too large, not too small?** Both moments start at 0 and under-estimate, but by different factors: $m_t$ is short by $1-\beta_1^t$ (0.1 at $t=1$), $v_t$ by $1-\beta_2^t$ (0.001 at $t=1$). The step divides by $\sqrt{v_t}$, short by $\sqrt{0.001}=0.0316$, which hurts far more than $m$'s 0.1: $0.1/0.0316=3.16$. **Without correction the first steps are several times too large**; that is the option the key marks.

| Concept question | Answer |
|---|---|
| Why does Adam need bias correction? | $m$ and $v$ start at 0, so early moving averages are under-estimated |
| What does $\hat m_t$ divide by? | $1-\beta_1^t$ (and $\hat v_t$ by $1-\beta_2^t$) |
| When does the correction matter? | early on; $1-\beta^t\to1$ as $t$ grows (for $\beta_2=0.999$ it takes thousands of steps) |
| Which optimiser = RMSProp + momentum? | Adam |
| Is Adam's learning rate per parameter? | yes (divided by each weight's own $\sqrt{\hat v}$) |

### 5.5.2 [Exam] A moving-average trace

The papers also ask for the moving average on its own, for example $v_t=\beta v_{t-1}+(1-\beta)g_t^2$ with $\beta=0.5$, $v_0=0$ and $g_1^2=1$. Work it row by row: $v_1=0.5\cdot0+0.5\cdot1=0.5$, then $v_2=0.5\cdot0.5+0.5\cdot g_2^2$, and so on. With $g_2^2=1$ you get $0.75$, and if the next squared gradient is $1.4$, $v_3=0.5\cdot0.75+0.5\cdot1.4=1.075$. Always read whether the question wants $v$ (the state) or $\eta/\sqrt v$ (the rate).

---

## 5.6 AdaMax and MaxProp

**AdaMax:** replace Adam's $L^2$-type $\sqrt{v_t}$ with the $L^\infty$ norm (a max):
$$v_t=\max\big(\beta_2v_{t-1},\ \lvert\nabla w_t\rvert\big),\qquad w_{t+1}=w_t-\frac{\eta}{v_t+\epsilon}\,\hat m_t.$$
- No bias correction for $v$: a max is not dragged toward the zero start.
- Robust when a gradient goes to zero for a while (sparse inputs).
- On $w^2$ (same settings): $w_1=0.9$, $w_2=0.805$.

### 5.6.1 [Derivation] From $L^2$ to $L^p$ to $L^\infty$

Adam's denominator is (a bias-corrected version of) an exponentially weighted **$L^2$ norm** of the past gradients:
$$\sqrt{v_t}=\Big((1-\beta_2)\sum_{\tau\le t}\beta_2^{\,t-\tau}g_\tau^2\Big)^{1/2}.$$
Nothing forces the exponent 2. Replace it by $p$:
$$v_t=\beta_2^{\,p}v_{t-1}+(1-\beta_2^{\,p})|g_t|^p,\qquad\text{denominator }v_t^{1/p}=\Big((1-\beta_2^{\,p})\sum_{\tau}\big(\beta_2^{\,t-\tau}|g_\tau|\big)^p\Big)^{1/p}.$$
Large $p$ is numerically unstable for finite $p$, but the limit $p\to\infty$ is clean. The $L^p$ norm of a vector tends to its **largest entry**, and $(1-\beta_2^p)^{1/p}\to1$, so
$$u_t=\lim_{p\to\infty}v_t^{1/p}=\max_\tau\big(\beta_2^{\,t-\tau}|g_\tau|\big)=\boxed{\max\big(\beta_2\,u_{t-1},\ |g_t|\big)}.$$
That recursion is all AdaMax and MaxProp need: **remember the largest recent gradient, letting it fade by $\beta$ per step.**

### 5.6.2 MaxProp: RMSProp with the max norm

$$u_t=\max\big(\beta u_{t-1},\ |\nabla w_t|\big),\qquad w_{t+1}=w_t-\frac{\eta}{u_t+\epsilon}\,\nabla w_t.$$

**Line by line** on $\mathcal L=w^2$, $w_0=1$, $\eta=0.1$, $\beta=0.9$:

| $t$ | $g_t$ | $\beta u_{t-1}$ | $u_t=\max(\cdot,\vert g_t\vert )$ | step $\eta g/u$ | $w_{t+1}$ |
|---|---|---|---|---|---|
| 1 | 2.000 | 0 | 2.000 | 0.1000 | 0.9000 |
| 2 | 1.800 | 1.800 | 1.800 | 0.1000 | 0.8000 |
| 3 | 1.600 | 1.620 | **1.620** (the memory wins) | 0.0988 | 0.7012 |
| 4 | 1.402 | 1.458 | 1.458 | 0.0962 | 0.6050 |

**[Intuition] Steps never exceed η.** Because $u_t\ge|g_t|$ by construction, $|\Delta w|=\eta|g_t|/u_t\le\eta$. When the gradient shrinks (row 3 onward), the faded max is larger than the current $|g|$ and the step shrinks smoothly: MaxProp slows down near the minimum on its own.

### 5.6.3 AdaMax: Adam with the max norm

Keep Adam's first moment (with its bias correction), replace the second moment by the max:
$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad \hat m_t=\frac{m_t}{1-\beta_1^{\,t}},\quad u_t=\max(\beta_2u_{t-1},|g_t|),\quad w_{t+1}=w_t-\frac{\eta}{u_t+\epsilon}\hat m_t.$$

**Line by line** ($\mathcal L=w^2$, $w_0=1$, $\eta=0.1$, $\beta_1=0.9$, $\beta_2=0.999$):

| $t$ | $g_t$ | $m_t$ | $\hat m_t$ | $u_t$ | step $\eta\hat m_t/u_t$ | $w_t$ |
|---|---|---|---|---|---|---|
| 1 | 2.000 | 0.200 | 2.000 | 2.000 | 0.1000 | 0.9000 |
| 2 | 1.800 | 0.360 | 1.895 | 1.998 | 0.0948 | 0.8052 |
| 3 | 1.610 | 0.485 | 1.790 | 1.996 | 0.0897 | 0.7155 |

**Why no bias correction for $u$?** A running **max** is not dragged towards its zero starting value: $u_1=\max(0,|g_1|)=|g_1|$ is already the right size. Only averages (Adam's $m$ and $v$) need the $1/(1-\beta^t)$ fix.

<div class="fig" role="img" aria-label="Denominators of RMSProp, the Lp family and MaxProp after a gradient spike">
<svg viewBox="0 0 700 270" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="185" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">denominator</text>
<line x1="50" y1="220" x2="320" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="163.8" x2="320" y2="163.8" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="107.5" x2="320" y2="107.5" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="51.2" x2="320" y2="51.2" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="40" x2="50" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="112.3" y1="40" x2="112.3" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="181.5" y1="40" x2="181.5" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="250.8" y1="40" x2="250.8" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="320" y1="40" x2="320" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="220" x2="320" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="50" y1="40" x2="50" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="50" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="112.3" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">10</text>
<text x="181.5" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">20</text>
<text x="250.8" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">30</text>
<text x="320" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">40</text>
<text x="43" y="224" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="43" y="167.8" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="43" y="111.5" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="43" y="55.2" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">3</text>
<text x="185" y="251" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">step t</text>
<polyline points="50,218.2 56.9,217.5 63.8,217.1 70.8,216.7 77.7,216.4 84.6,216.1 91.5,215.9 98.5,215.8 105.4,215.6 112.3,166.5 119.2,169.2 126.2,171.8 133.1,174.2 140,176.5 146.9,178.7 153.8,180.8 160.8,182.8 167.7,184.6 174.6,186.4 181.5,188.1 188.5,189.7 195.4,191.2 202.3,192.6 209.2,193.9 216.2,195.2 223.1,196.4 230,197.5 236.9,198.6 243.8,199.6 250.8,200.6 257.7,201.5 264.6,202.4 271.5,203.2 278.5,203.9 285.4,204.7 292.3,205.3 299.2,206 306.2,206.6 313.1,207.2 320,207.7" fill="none" style="stroke:var(--blue-ink);stroke-width:2.4;stroke-linejoin:round"/>
<polyline points="50,214.4 56.9,214.4 63.8,214.4 70.8,214.4 77.7,214.4 84.6,214.4 91.5,214.4 98.5,214.4 105.4,214.4 112.3,51.2 119.2,68.1 126.2,83.3 133.1,97 140,109.3 146.9,120.4 153.8,130.3 160.8,139.3 167.7,147.4 174.6,154.6 181.5,161.2 188.5,167 195.4,172.3 202.3,177.1 209.2,181.4 216.2,185.3 223.1,188.7 230,191.9 236.9,194.7 243.8,197.2 250.8,199.5 257.7,201.5 264.6,203.4 271.5,205 278.5,206.5 285.4,207.9 292.3,209.1 299.2,210.2 306.2,211.2 313.1,212.1 320,212.8" fill="none" style="stroke:var(--red-ink);stroke-width:2.4;stroke-linejoin:round"/>
<line x1="206" y1="50" x2="228" y2="50" style="stroke:var(--blue-ink);stroke-width:2.5;stroke-linecap:round"/>
<text x="234" y="54" text-anchor="start" style="fill:var(--blue-ink);font-size:11px;font-weight:600">L²: √v (RMSProp)</text>
<line x1="206" y1="65" x2="228" y2="65" style="stroke:var(--red-ink);stroke-width:2.5;stroke-linecap:round"/>
<text x="234" y="69" text-anchor="start" style="fill:var(--red-ink);font-size:11px;font-weight:600">L∞: max (MaxProp)</text>
<text x="540" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">step size in units of η</text>
<line x1="405" y1="220" x2="675" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="167.1" x2="675" y2="167.1" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="114.1" x2="675" y2="114.1" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="61.2" x2="675" y2="61.2" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="40" x2="405" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="467.3" y1="40" x2="467.3" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="536.5" y1="40" x2="536.5" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="605.8" y1="40" x2="605.8" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="675" y1="40" x2="675" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="220" x2="675" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="405" y1="40" x2="405" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="405" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="467.3" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">10</text>
<text x="536.5" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">20</text>
<text x="605.8" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">30</text>
<text x="675" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">40</text>
<text x="398" y="224" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="398" y="171.1" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="398" y="118.1" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="398" y="65.2" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">3</text>
<text x="540" y="251" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">step t</text>
<polyline points="405,52.6 411.9,98.5 418.8,118.3 425.8,129.7 432.7,137.3 439.6,142.7 446.5,146.7 453.5,149.8 460.4,152.4 467.3,53.1 474.2,214.1 481.2,213.8 488.1,213.5 495,213.2 501.9,212.8 508.8,212.4 515.8,212 522.7,211.6 529.6,211.1 536.5,210.7 543.5,210.2 550.4,209.7 557.3,209.1 564.2,208.6 571.2,208 578.1,207.4 585,206.7 591.9,206.1 598.8,205.4 605.8,204.6 612.7,203.9 619.6,203.1 626.5,202.3 633.5,201.4 640.4,200.6 647.3,199.7 654.2,198.8 661.2,197.8 668.1,196.8 675,195.8" fill="none" style="stroke:var(--blue-ink);stroke-width:2.4;stroke-linejoin:round"/>
<polyline points="405,167.1 411.9,167.1 418.8,167.1 425.8,167.1 432.7,167.1 439.6,167.1 446.5,167.1 453.5,167.1 460.4,167.1 467.3,167.1 474.2,218 481.2,217.8 488.1,217.6 495,217.3 501.9,217 508.8,216.7 515.8,216.3 522.7,215.9 529.6,215.4 536.5,214.9 543.5,214.4 550.4,213.8 557.3,213.1 564.2,212.3 571.2,211.4 578.1,210.5 585,209.4 591.9,208.2 598.8,206.9 605.8,205.5 612.7,203.9 619.6,202.1 626.5,200.1 633.5,197.9 640.4,195.4 647.3,192.7 654.2,189.7 661.2,186.3 668.1,182.5 675,178.4" fill="none" style="stroke:var(--red-ink);stroke-width:2.4;stroke-linejoin:round"/>
<circle r="5" style="fill:var(--fg)"><animateMotion dur="7.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.8;1" path="M405,167.1 L411.9,167.1 L418.8,167.1 L425.8,167.1 L432.7,167.1 L439.6,167.1 L446.5,167.1 L453.5,167.1 L460.4,167.1 L467.3,167.1 L474.2,218 L481.2,217.8 L488.1,217.6 L495,217.3 L501.9,217 L508.8,216.7 L515.8,216.3 L522.7,215.9 L529.6,215.4 L536.5,214.9 L543.5,214.4 L550.4,213.8 L557.3,213.1 L564.2,212.3 L571.2,211.4 L578.1,210.5 L585,209.4 L591.9,208.2 L598.8,206.9 L605.8,205.5 L612.7,203.9 L619.6,202.1 L626.5,200.1 L633.5,197.9 L640.4,195.4 L647.3,192.7 L654.2,189.7 L661.2,186.3 L668.1,182.5 L675,178.4"/></circle>
<text x="409" y="48.6" text-anchor="start" style="fill:var(--blue-ink);font-size:11px;font-weight:700">3.16</text>
<text x="473.3" y="53.1" text-anchor="start" style="fill:var(--blue-ink);font-size:11px;font-weight:700">3.15</text>
<line x1="405" y1="167.1" x2="675" y2="167.1" style="stroke:var(--red-ink);stroke-width:1;stroke-linecap:round;stroke-dasharray:3 3"/>
<text x="673" y="161.1" text-anchor="end" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">max-based step ≤ η</text>
</svg>
<p class="fig-cap">Gradients are 0.1 except one spike of 3 at step 10. Left: the denominator √v (RMSProp, L²) jumps less than the spike and then decays, while the max-based denominator (L∞, MaxProp/AdaMax) jumps to exactly 3 and decays geometrically. Right: the resulting step sizes. With the max, a step can never exceed η (|g|/v ≤ 1), so the spike cannot catapult the weight.</p>
</div>

### 5.6.4 When the max norm helps

| Situation | $L^2$ denominator (RMSProp / Adam) | $L^\infty$ denominator (MaxProp / AdaMax) |
|---|---|---|
| one huge gradient spike | $\sqrt v$ jumps by only $\sqrt{1-\beta}$ of the spike; the step at the spike is about $3\eta$ | $u$ jumps to the spike; step exactly $\eta$ |
| long run of zero gradients (sparse feature), then a gradient | $v$ has decayed towards 0, so the first new step is large | $u$ also decays, but the new $\vert g\vert $ resets it, so the step is at most $\eta$ |
| gradients of steady size | similar behaviour | similar behaviour |

**[Exam] One-liners.** "Adam's $v_t$ is $L^2$-based; AdaMax uses the $L^\infty$ norm" ✓. "AdaMax needs bias correction for $u_t$" ✗. "MaxProp is to RMSProp what AdaMax is to Adam" ✓.

<details>
<summary><b>Try it yourself</b>: MaxProp, β = 0.5, gradients 4, 1, 1 (η = 1). Steps?</summary>

$u=4$ ⇒ step $4/4=1$. $u=\max(2,1)=2$ ⇒ step $1/2=0.5$. $u=\max(1,1)=1$ ⇒ step $1$. The memory of the big gradient fades in two steps, after which the step is back to $\eta$.

</details>

---

## 5.7 NAdam

**NAdam:** Adam + Nesterov look-ahead. Blend the corrected momentum with the current bias-corrected gradient:
$$w_{t+1}=w_t-\frac{\eta}{\sqrt{\hat v_t}+\epsilon}\left(\beta_1\hat m_t+\frac{(1-\beta_1)\nabla w_t}{1-\beta_1^{\,t}}\right).$$
(Course notes index the correction terms slightly differently; what is tested is the idea: **Adam + NAG**.)

### 5.7.1 [Derivation] Rewriting NAG so that it fits inside Adam

Week 4's NAG evaluates the gradient at a look-ahead point, which is awkward for Adam (we would need $\hat m$ at a point we have not reached). Dozat's trick: **apply the look-ahead to the momentum instead of the weights.**

| Step | Classic momentum | NAG, rewritten |
|---|---|---|
| gradient | $g_t=\nabla\mathcal L(w_t)$ | $g_t=\nabla\mathcal L(w_t)$ (no look-ahead point any more) |
| momentum | $m_t=\beta m_{t-1}+g_t$ | $m_t=\beta m_{t-1}+g_t$ |
| update | $w_{t+1}=w_t-\eta\,m_t$ | $w_{t+1}=w_t-\eta\,\big(\beta m_t+g_t\big)$ |

The rewritten NAG uses the momentum **one step ahead** ($\beta m_t$ is the push the next step will certainly get) plus the current gradient. That is exactly the "look before you leap" of §4.3, moved from the weights into the update.

Now do the same inside Adam. Replace $m$ by its bias-corrected version and divide by $\sqrt{\hat v}$:

$$\boxed{w_{t+1}=w_t-\frac{\eta}{\sqrt{\hat v_t}+\epsilon}\Big(\beta_1\hat m_t+\frac{(1-\beta_1)\,g_t}{1-\beta_1^{\,t}}\Big)}$$

Compare with Adam's $\hat m_t=\frac{\beta_1m_{t-1}+(1-\beta_1)g_t}{1-\beta_1^t}$: NAdam replaces the **old** momentum $m_{t-1}$ by the **new** one $\hat m_t$, so the step already contains the next step's momentum.

### 5.7.2 Line by line on $\mathcal L=w^2$

$w_0=1$, $\eta=0.1$, $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon\approx0$.

| Quantity | $t=1$ | $t=2$ |
|---|---|---|
| $g_t=2w$ | 2.000 | 1.620 |
| $m_t=0.9m+0.1g$ | 0.200 | 0.342 |
| $v_t=0.999v+0.001g^2$ | 0.004 | 0.00662 |
| $\hat m_t=m_t/(1-0.9^t)$ | 2.000 | 1.800 |
| $\hat v_t=v_t/(1-0.999^t)$ | 4.000 | 3.312 |
| look-ahead numerator $0.9\hat m_t+\frac{0.1g_t}{1-0.9^t}$ | $1.8+2.0=3.8$ | $1.62+0.853=2.473$ |
| step $\eta\times\text{numerator}/\sqrt{\hat v_t}$ | $0.1\times3.8/2=0.190$ | $0.1\times2.473/1.820=0.136$ |
| $w_{t+1}$ | **0.810** | **0.674** |

Adam's first two steps are $0.100$ and $0.0996$ (§5.5): NAdam moves almost twice as far at the start, because it counts both the current gradient and the momentum it is about to have.

<div class="fig" role="img" aria-label="Momentum, NAG, Adam and NAdam on L = w squared">
<svg viewBox="0 0 700 262" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="185" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">history: momentum vs NAG</text>
<line x1="50" y1="190" x2="320" y2="190" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="140" x2="320" y2="140" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="90" x2="320" y2="90" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="40" x2="320" y2="40" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="40" x2="50" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="140" y1="40" x2="140" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="230" y1="40" x2="230" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="320" y1="40" x2="320" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="140" x2="320" y2="140" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="50" y1="220" x2="320" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="50" y1="40" x2="50" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="50" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="140" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">10</text>
<text x="230" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">20</text>
<text x="320" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">30</text>
<text x="43" y="194" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">-0.5</text>
<text x="43" y="144" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="43" y="94" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.5</text>
<text x="43" y="44" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="185" y="251" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">step t</text>
<polyline points="50,40 59,60 68,94 77,133.8 86,170.9 95,198 104,210.9 113,208.3 122,192.3 131,167.4 140,139.6 149,114.6 158,97.2 167,90.1 176,93.7 185,106.2 194,124.2 203,143.6 212,160.3 221,171.3 230,174.9 239,171.2 248,161.6 257,148.7 266,135.3 275,124.2 284,117.3 293,115.7 302,119.1 311,126.4 320,135.6" fill="none" style="stroke:var(--blue-ink);stroke-width:2.2;stroke-linejoin:round"/>
<polyline points="50,40 59,60 68,90.4 77,122.2 86,148.7 95,166 104,173.3 113,171.8 122,164.5 131,154.2 140,144 149,135.9 158,130.8 167,129 176,129.9 185,132.6 194,136 203,139.2 212,141.7 221,143.2 230,143.6 239,143.2 248,142.2 257,141.1 266,140.1 275,139.3 284,138.9 293,138.8 302,139 311,139.3 320,139.7" fill="none" style="stroke:var(--green-ink);stroke-width:2.4;stroke-linejoin:round"/>
<circle r="5" style="fill:var(--fg)"><animateMotion dur="7.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.8;1" path="M50,40 L59,60 L68,90.4 L77,122.2 L86,148.7 L95,166 L104,173.3 L113,171.8 L122,164.5 L131,154.2 L140,144 L149,135.9 L158,130.8 L167,129 L176,129.9 L185,132.6 L194,136 L203,139.2 L212,141.7 L221,143.2 L230,143.6 L239,143.2 L248,142.2 L257,141.1 L266,140.1 L275,139.3 L284,138.9 L293,138.8 L302,139 L311,139.3 L320,139.7"/></circle>
<line x1="204" y1="50" x2="226" y2="50" style="stroke:var(--blue-ink);stroke-width:2.5;stroke-linecap:round"/>
<text x="232" y="54" text-anchor="start" style="fill:var(--blue-ink);font-size:11px;font-weight:600">momentum</text>
<line x1="204" y1="65" x2="226" y2="65" style="stroke:var(--green-ink);stroke-width:2.5;stroke-linecap:round"/>
<text x="232" y="69" text-anchor="start" style="fill:var(--green-ink);font-size:11px;font-weight:600">NAG</text>
<text x="540" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">adaptive: Adam vs NAdam</text>
<line x1="405" y1="220" x2="675" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="168.6" x2="675" y2="168.6" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="104.3" x2="675" y2="104.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="40" x2="675" y2="40" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="40" x2="405" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="495" y1="40" x2="495" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="585" y1="40" x2="585" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="675" y1="40" x2="675" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="168.6" x2="675" y2="168.6" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="405" y1="220" x2="675" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="405" y1="40" x2="405" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="405" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="495" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">10</text>
<text x="585" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">20</text>
<text x="675" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">30</text>
<text x="398" y="224" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">-0.4</text>
<text x="398" y="172.6" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="398" y="108.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.5</text>
<text x="398" y="44" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="540" y="251" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">step t</text>
<polyline points="405,40 414,52.9 423,65.7 432,78.4 441,90.9 450,103.3 459,115.3 468,127 477,138.2 486,148.8 495,158.8 504,167.9 513,176.1 522,183.4 531,189.6 540,194.6 549,198.5 558,201.3 567,203 576,203.7 585,203.4 594,202.3 603,200.5 612,198.1 621,195.1 630,191.8 639,188.2 648,184.4 657,180.5 666,176.6 675,172.9" fill="none" style="stroke:var(--red-ink);stroke-width:2.2;stroke-linejoin:round"/>
<polyline points="405,40 414,64.4 423,81.9 432,97 441,110.7 450,123.3 459,135.1 468,145.9 477,155.7 486,164.6 495,172.4 504,179.1 513,184.6 522,188.9 531,192.2 540,194.3 549,195.5 558,195.7 567,195.1 576,193.9 585,192 594,189.7 603,187.1 612,184.2 621,181.2 630,178.2 639,175.3 648,172.4 657,169.8 666,167.5 675,165.5" fill="none" style="stroke:var(--green-ink);stroke-width:2.4;stroke-linejoin:round"/>
<circle r="5" style="fill:var(--fg)"><animateMotion dur="7.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.8;1" path="M405,40 L414,64.4 L423,81.9 L432,97 L441,110.7 L450,123.3 L459,135.1 L468,145.9 L477,155.7 L486,164.6 L495,172.4 L504,179.1 L513,184.6 L522,188.9 L531,192.2 L540,194.3 L549,195.5 L558,195.7 L567,195.1 L576,193.9 L585,192 L594,189.7 L603,187.1 L612,184.2 L621,181.2 L630,178.2 L639,175.3 L648,172.4 L657,169.8 L666,167.5 L675,165.5"/></circle>
<line x1="559" y1="50" x2="581" y2="50" style="stroke:var(--red-ink);stroke-width:2.5;stroke-linecap:round"/>
<text x="587" y="54" text-anchor="start" style="fill:var(--red-ink);font-size:11px;font-weight:600">Adam</text>
<line x1="559" y1="65" x2="581" y2="65" style="stroke:var(--green-ink);stroke-width:2.5;stroke-linecap:round"/>
<text x="587" y="69" text-anchor="start" style="fill:var(--green-ink);font-size:11px;font-weight:600">NAdam</text>
</svg>
<p class="fig-cap">All start at w = 1 with η = 0.1 and β (or β₁) = 0.9. Left: NAG's look-ahead cuts the overshoot of momentum. Right: Adam moves by about η per step and overshoots to −0.27; NAdam applies the same look-ahead to Adam's first moment, gets there faster and overshoots less (−0.21).</p>
</div>

| Optimiser | uses history of $g$ | per-parameter rate | look-ahead |
|---|---|---|---|
| Momentum | ✓ | ✗ | ✗ |
| NAG | ✓ | ✗ | ✓ |
| RMSProp | (of $g^2$) | ✓ | ✗ |
| Adam | ✓ | ✓ | ✗ |
| **NAdam** | ✓ | ✓ | ✓ |

**[Exam] "Which optimiser combines Nesterov momentum with adaptive moment estimation?"** NAdam. (Adam alone has no look-ahead; NAG alone has no adaptive rate.)

### 5.7.3 [Ex] Quiz-2 statements on adaptive optimisers

| Statement | Verdict | Why |
|---|---|---|
| AdaGrad's rate decays slowly for **sparse** features | ✓ | their $v$ grows rarely |
| AdaGrad's rate decays slowly for **dense** features | ✗ | dense features accumulate fastest |
| RMSProp's rate is guaranteed non-increasing | ✗ | it rises when gradients shrink |
| AdaDelta is sensitive to the initial rate $\eta_0$ | ✗ | it has no $\eta_0$ |
| Adam's $v_t$ is $L^2$-based; AdaMax uses $L^\infty$ | ✓ | definition |

---

## 5.8 Learning rate schemes

Adaptive methods tune rates **per parameter**; schedules tune the global $\eta$ **over time**.

| Schedule | Formula | Example ($\eta_0=0.1$) |
|---|---|---|
| Step decay | halve every $k$ epochs | $k=10$, epoch 25 ⇒ $0.1\cdot0.5^2=0.025$ |
| Exponential | $\eta_t=\eta_0e^{-kt}$ | $k=0.1$, $t=10$ ⇒ $0.0368$ |
| $1/t$ decay | $\eta_t=\eta_0/(1+kt)$ | $k=0.1$, $t=10$ ⇒ $0.05$ |
| Warm-up | start small, increase linearly for $k$ steps | tames large early gradients |

<div class="fig" role="img" aria-label="Plot of three learning-rate decay schedules and a warm-up ramp">
<svg viewBox="0 0 640 316" width="640" style="font-family:var(--font)" aria-hidden="true">
<line x1="60" y1="255" x2="580" y2="255" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="60" y1="208.3" x2="580" y2="208.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="60" y1="161.5" x2="580" y2="161.5" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="60" y1="114.8" x2="580" y2="114.8" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="60" y1="68" x2="580" y2="68" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="60" y1="40" x2="60" y2="255" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="190" y1="40" x2="190" y2="255" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="320" y1="40" x2="320" y2="255" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="450" y1="40" x2="450" y2="255" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="580" y1="40" x2="580" y2="255" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="60" y1="255" x2="580" y2="255" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="60" y1="40" x2="60" y2="255" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="60" y="270" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="190" y="270" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">10</text><text x="320" y="270" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">20</text><text x="450" y="270" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">30</text><text x="580" y="270" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">40</text><text x="53" y="259" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="53" y="212.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.025</text><text x="53" y="165.5" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.05</text><text x="53" y="118.8" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.075</text><text x="53" y="72" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.1</text>
<polyline points="60,68 63.2,68 66.5,68 69.8,68 73,68 76.2,68 79.5,68 82.8,68 86,68 89.2,68 92.5,68 95.8,68 99,68 102.2,68 105.5,68 108.8,68 112,68 115.2,68 118.5,68 121.8,68 125,68 128.2,68 131.5,68 134.8,68 138,68 141.2,68 144.5,68 147.8,68 151,68 154.2,68 157.5,68 160.8,68 164,68 167.2,68 170.5,68 173.8,68 177,68 180.2,68 183.5,68 186.8,68 190,161.5 193.2,161.5 196.5,161.5 199.8,161.5 203,161.5 206.2,161.5 209.5,161.5 212.8,161.5 216,161.5 219.2,161.5 222.5,161.5 225.8,161.5 229,161.5 232.2,161.5 235.5,161.5 238.8,161.5 242,161.5 245.2,161.5 248.5,161.5 251.8,161.5 255,161.5 258.2,161.5 261.5,161.5 264.8,161.5 268,161.5 271.2,161.5 274.5,161.5 277.8,161.5 281,161.5 284.2,161.5 287.5,161.5 290.8,161.5 294,161.5 297.2,161.5 300.5,161.5 303.8,161.5 307,161.5 310.2,161.5 313.5,161.5 316.8,161.5 320,208.3 323.2,208.3 326.5,208.3 329.8,208.3 333,208.3 336.2,208.3 339.5,208.3 342.8,208.3 346,208.3 349.2,208.3 352.5,208.3 355.8,208.3 359,208.3 362.2,208.3 365.5,208.3 368.8,208.3 372,208.3 375.2,208.3 378.5,208.3 381.8,208.3 385,208.3 388.2,208.3 391.5,208.3 394.8,208.3 398,208.3 401.2,208.3 404.5,208.3 407.8,208.3 411,208.3 414.2,208.3 417.5,208.3 420.8,208.3 424,208.3 427.2,208.3 430.5,208.3 433.8,208.3 437,208.3 440.2,208.3 443.5,208.3 446.8,208.3 450,231.6 453.2,231.6 456.5,231.6 459.8,231.6 463,231.6 466.2,231.6 469.5,231.6 472.8,231.6 476,231.6 479.2,231.6 482.5,231.6 485.8,231.6 489,231.6 492.2,231.6 495.5,231.6 498.8,231.6 502,231.6 505.2,231.6 508.5,231.6 511.8,231.6 515,231.6 518.2,231.6 521.5,231.6 524.8,231.6 528,231.6 531.2,231.6 534.5,231.6 537.8,231.6 541,231.6 544.2,231.6 547.5,231.6 550.8,231.6 554,231.6 557.2,231.6 560.5,231.6 563.8,231.6 567,231.6 570.2,231.6 573.5,231.6 576.8,231.6" fill="none" style="stroke:var(--blue-ink);stroke-width:2.8;stroke-linejoin:round;stroke-linecap:round"/>
<polyline points="60,68 63.2,72.7 66.5,77.2 69.8,81.6 73,85.8 76.2,90 79.5,94.1 82.8,98.1 86,101.9 89.2,105.7 92.5,109.4 95.8,113 99,116.5 102.2,119.9 105.5,123.3 108.8,126.5 112,129.7 115.2,132.8 118.5,135.8 121.8,138.7 125,141.6 128.2,144.4 131.5,147.1 134.8,149.8 138,152.4 141.2,154.9 144.5,157.4 147.8,159.8 151,162.2 154.2,164.5 157.5,166.7 160.8,168.9 164,171 167.2,173.1 170.5,175.1 173.8,177.1 177,179 180.2,180.9 183.5,182.7 186.8,184.5 190,186.2 193.2,187.9 196.5,189.6 199.8,191.2 203,192.8 206.2,194.3 209.5,195.8 212.8,197.3 216,198.7 219.2,200.1 222.5,201.4 225.8,202.8 229,204 232.2,205.3 235.5,206.5 238.8,207.7 242,208.9 245.2,210 248.5,211.1 251.8,212.2 255,213.3 258.2,214.3 261.5,215.3 264.8,216.3 268,217.3 271.2,218.2 274.5,219.1 277.8,220 281,220.8 284.2,221.7 287.5,222.5 290.8,223.3 294,224.1 297.2,224.9 300.5,225.6 303.8,226.3 307,227 310.2,227.7 313.5,228.4 316.8,229.1 320,229.7 323.2,230.3 326.5,230.9 329.8,231.5 333,232.1 336.2,232.7 339.5,233.2 342.8,233.8 346,234.3 349.2,234.8 352.5,235.3 355.8,235.8 359,236.3 362.2,236.7 365.5,237.2 368.8,237.6 372,238 375.2,238.5 378.5,238.9 381.8,239.3 385,239.7 388.2,240 391.5,240.4 394.8,240.8 398,241.1 401.2,241.5 404.5,241.8 407.8,242.1 411,242.4 414.2,242.7 417.5,243 420.8,243.3 424,243.6 427.2,243.9 430.5,244.2 433.8,244.5 437,244.7 440.2,245 443.5,245.2 446.8,245.5 450,245.7 453.2,245.9 456.5,246.1 459.8,246.4 463,246.6 466.2,246.8 469.5,247 472.8,247.2 476,247.4 479.2,247.6 482.5,247.8 485.8,247.9 489,248.1 492.2,248.3 495.5,248.4 498.8,248.6 502,248.8 505.2,248.9 508.5,249.1 511.8,249.2 515,249.4 518.2,249.5 521.5,249.6 524.8,249.8 528,249.9 531.2,250 534.5,250.1 537.8,250.3 541,250.4 544.2,250.5 547.5,250.6 550.8,250.7 554,250.8 557.2,250.9 560.5,251 563.8,251.1 567,251.2 570.2,251.3 573.5,251.4 576.8,251.5" fill="none" style="stroke:var(--red-ink);stroke-width:2.8;stroke-linejoin:round;stroke-linecap:round"/>
<polyline points="60,68 63.2,72.6 66.5,76.9 69.8,81.1 73,85 76.2,88.8 79.5,92.4 82.8,95.9 86,99.2 89.2,102.4 92.5,105.4 95.8,108.4 99,111.2 102.2,113.9 105.5,116.5 108.8,119 112,121.5 115.2,123.8 118.5,126.1 121.8,128.2 125,130.4 128.2,132.4 131.5,134.4 134.8,136.3 138,138.2 141.2,139.9 144.5,141.7 147.8,143.4 151,145 154.2,146.6 157.5,148.2 160.8,149.7 164,151.1 167.2,152.6 170.5,153.9 173.8,155.3 177,156.6 180.2,157.9 183.5,159.1 186.8,160.3 190,161.5 193.2,162.7 196.5,163.8 199.8,164.9 203,166 206.2,167 209.5,168 212.8,169 216,170 219.2,171 222.5,171.9 225.8,172.8 229,173.7 232.2,174.6 235.5,175.4 238.8,176.3 242,177.1 245.2,177.9 248.5,178.7 251.8,179.5 255,180.2 258.2,181 261.5,181.7 264.8,182.4 268,183.1 271.2,183.8 274.5,184.5 277.8,185.1 281,185.8 284.2,186.4 287.5,187 290.8,187.6 294,188.2 297.2,188.8 300.5,189.4 303.8,190 307,190.5 310.2,191.1 313.5,191.6 316.8,192.2 320,192.7 323.2,193.2 326.5,193.7 329.8,194.2 333,194.7 336.2,195.2 339.5,195.6 342.8,196.1 346,196.6 349.2,197 352.5,197.5 355.8,197.9 359,198.3 362.2,198.8 365.5,199.2 368.8,199.6 372,200 375.2,200.4 378.5,200.8 381.8,201.2 385,201.6 388.2,202 391.5,202.3 394.8,202.7 398,203.1 401.2,203.4 404.5,203.8 407.8,204.1 411,204.5 414.2,204.8 417.5,205.1 420.8,205.5 424,205.8 427.2,206.1 430.5,206.4 433.8,206.8 437,207.1 440.2,207.4 443.5,207.7 446.8,208 450,208.3 453.2,208.6 456.5,208.8 459.8,209.1 463,209.4 466.2,209.7 469.5,210 472.8,210.2 476,210.5 479.2,210.7 482.5,211 485.8,211.3 489,211.5 492.2,211.8 495.5,212 498.8,212.3 502,212.5 505.2,212.7 508.5,213 511.8,213.2 515,213.5 518.2,213.7 521.5,213.9 524.8,214.1 528,214.4 531.2,214.6 534.5,214.8 537.8,215 541,215.2 544.2,215.4 547.5,215.6 550.8,215.8 554,216.1 557.2,216.3 560.5,216.5 563.8,216.6 567,216.8 570.2,217 573.5,217.2 576.8,217.4" fill="none" style="stroke:var(--green-ink);stroke-width:2.8;stroke-linejoin:round;stroke-linecap:round"/>
<polyline points="60,236.3 63.2,232.1 66.5,227.9 69.8,223.7 73,219.5 76.2,215.3 79.5,211.1 82.8,206.9 86,202.7 89.2,198.4 92.5,194.2 95.8,190 99,185.8 102.2,181.6 105.5,177.4 108.8,173.2 112,169 115.2,164.8 118.5,160.6 121.8,156.4 125,152.2 128.2,148 131.5,143.8 134.8,139.6 138,135.3 141.2,131.1 144.5,126.9 147.8,122.7 151,118.5 154.2,114.3 157.5,110.1 160.8,105.9 164,101.7 167.2,97.5 170.5,93.3 173.8,89.1 177,84.9 180.2,80.7 183.5,76.5 186.8,72.3 190,68" fill="none" style="stroke:var(--yellow-ink);stroke-width:3.2;stroke-linejoin:round;stroke-linecap:round;stroke-dasharray:7 5"/>
<circle cx="385" cy="208.3" r="5" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="190" cy="186.2" r="5" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="190" cy="161.5" r="5" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<text x="101.6" y="198.9" text-anchor="start" style="fill:var(--yellow-ink);font-size:11px;font-weight:700">warm-up ramp</text>
<text x="101.6" y="212.9" text-anchor="start" style="fill:var(--yellow-ink);font-size:11px;font-weight:700">0.01 → 0.1</text>
<line x1="40" y1="302" x2="62" y2="302" style="stroke:var(--blue-ink);stroke-width:3;stroke-linecap:round"/><text x="68" y="306" text-anchor="start" style="fill:var(--fg-2);font-size:11.5px;font-weight:400">step decay (halve / 10)</text><line x1="202" y1="302" x2="224" y2="302" style="stroke:var(--red-ink);stroke-width:3;stroke-linecap:round"/><text x="230" y="306" text-anchor="start" style="fill:var(--fg-2);font-size:11.5px;font-weight:400">exponential e^(−0.1t)</text><line x1="364" y1="302" x2="386" y2="302" style="stroke:var(--green-ink);stroke-width:3;stroke-linecap:round"/><text x="392" y="306" text-anchor="start" style="fill:var(--fg-2);font-size:11.5px;font-weight:400">1 / (1 + 0.1t)</text><line x1="526" y1="302" x2="548" y2="302" style="stroke:var(--yellow-ink);stroke-width:3;stroke-linecap:round"/><text x="554" y="306" text-anchor="start" style="fill:var(--fg-2);font-size:11.5px;font-weight:400">warm-up ramp</text>
<text x="320" y="284" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">step / epoch t</text>
</svg>
<p class="fig-cap">All start from η₀ = 0.1; the dots mark the worked examples (step decay 0.025 at t = 25, exponential 0.0368 and 1/t decay 0.05 at t = 10). Step decay drops in stairs, exponential decay falls fast then flattens, 1/t decay falls fast then lingers. The dashed warm-up ramp is a prefix: it starts small so large early gradients cannot throw the first steps off, then hands over to a decay.</p>
</div>

### 5.8.1 Cyclical (triangular)

$\eta$ rises linearly from $\eta_{\min}$ to $\eta_{\max}$ over $\mu$ steps, then falls back over $\mu$ steps (period $2\mu$):
$$\eta_t=\eta_{\min}+(\eta_{\max}-\eta_{\min})\max\Big(0,\ 1-\Big|\tfrac t\mu-2\big\lfloor1+\tfrac{t}{2\mu}\big\rfloor+1\Big|\Big).$$

**[Ex]** $\mu=10$, range $[0.001,0.01]$: $t=5\Rightarrow0.0055$; $t=10\Rightarrow0.01$ (peak); $t=20\Rightarrow0.001$ (trough).

**Line by line for $t=5$** ($\mu=10$, $\eta_{\min}=0.001$, $\eta_{\max}=0.01$):

| Step | Calculation | Value |
|---|---|---|
| cycle index | $\lfloor1+t/(2\mu)\rfloor=\lfloor1+5/20\rfloor$ | 1 |
| position in the triangle | $\lvert t/\mu-2\cdot1+1\rvert=\lvert0.5-1\rvert$ | 0.5 |
| height | $\max(0,\,1-0.5)$ | 0.5 |
| rate | $0.001+(0.01-0.001)\times0.5$ | **0.0055** |

<details>
<summary><b>Try it yourself</b>: what is η at t = 15?</summary>

$\lfloor1+15/20\rfloor=1$, then $\lvert1.5-2+1\rvert=0.5$, height $0.5$, rate $0.0055$: the falling half of the triangle gives the same value as $t=5$ on the rising half, by symmetry.

</details>

**[Ex]** *Quiz 2.* $\eta_{\min}=0.001$, $\eta_{\max}=0.1$, $\mu=500$. When is $\eta_t=\eta_{\min}$?

- $t=0$: $\lfloor1\rfloor=1$, $\lvert0-2+1\rvert=1$ ⇒ minimum.
- $t=500$: $\lfloor1.5\rfloor=1$, $\lvert1-2+1\rvert=0$ ⇒ maximum.
- $t=1000$: $\lfloor2\rfloor=2$, $\lvert2-4+1\rvert=1$ ⇒ minimum.

Minima at $t\in\{0,1000,2000,\dots\}$. **Trick:** $\mu$ is the **half**-cycle; test $t=0$ and $t=\mu$ to orient yourself.

### 5.8.2 Cosine annealing with warm restarts

$$\eta_t=\eta_{\min}+\frac{\eta_{\max}-\eta_{\min}}{2}\Big(1+\cos\frac{\pi\,(t\bmod(T+1))}{T}\Big).$$

**[Ex]** $\eta_{\max}=0.1$, $\eta_{\min}=0.001$, $T=50$: $t=0\Rightarrow0.1$; $t=25\Rightarrow0.0505$; $t=50\Rightarrow0.001$; $t=51\Rightarrow0.1$ (**restart**).

**Line by line for $t=25$** ($\eta_{\max}=0.1$, $\eta_{\min}=0.001$, $T=50$): $\cos\frac{\pi\cdot25}{50}=\cos\frac\pi2=0$, so $\eta=0.001+\frac{0.099}{2}(1+0)=0.0505$, exactly halfway down. At $t=51$ we get $51\bmod51=0$, $\cos0=1$ and the rate jumps back to $0.1$.

<div class="fig" role="img" aria-label="Plots of a cyclical learning rate and a cosine annealing schedule with restarts">
<svg viewBox="0 0 700 252" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="185" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">cyclical (triangular), μ = 10</text>
<text x="520" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">cosine annealing with restarts, T = 50</text>
<line x1="55" y1="210" x2="315" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="143.3" x2="315" y2="143.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="76.7" x2="315" y2="76.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="50" x2="55" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="120" y1="50" x2="120" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="185" y1="50" x2="185" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="250" y1="50" x2="250" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="315" y1="50" x2="315" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="210" x2="315" y2="210" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="55" y1="50" x2="55" y2="210" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="55" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="120" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">10</text><text x="185" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">20</text><text x="250" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">30</text><text x="315" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">40</text><text x="48" y="214" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="48" y="147.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.005</text><text x="48" y="80.7" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.01</text>
<line x1="385" y1="210" x2="655" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="385" y1="137.3" x2="655" y2="137.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="385" y1="64.5" x2="655" y2="64.5" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="385" y1="50" x2="385" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="473.8" y1="50" x2="473.8" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="562.7" y1="50" x2="562.7" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="651.5" y1="50" x2="651.5" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="385" y1="210" x2="655" y2="210" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="385" y1="50" x2="385" y2="210" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="385" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="473.8" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">51</text><text x="562.7" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">102</text><text x="651.5" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">153</text><text x="378" y="214" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="378" y="141.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.05</text><text x="378" y="68.5" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.1</text>
<polyline points="55,196.7 56.6,193.7 58.2,190.7 59.9,187.7 61.5,184.7 63.1,181.7 64.8,178.7 66.4,175.7 68,172.7 69.6,169.7 71.2,166.7 72.9,163.7 74.5,160.7 76.1,157.7 77.8,154.7 79.4,151.7 81,148.7 82.6,145.7 84.2,142.7 85.9,139.7 87.5,136.7 89.1,133.7 90.8,130.7 92.4,127.7 94,124.7 95.6,121.7 97.2,118.7 98.9,115.7 100.5,112.7 102.1,109.7 103.8,106.7 105.4,103.7 107,100.7 108.6,97.7 110.2,94.7 111.9,91.7 113.5,88.7 115.1,85.7 116.8,82.7 118.4,79.7 120,76.7 121.6,79.7 123.2,82.7 124.9,85.7 126.5,88.7 128.1,91.7 129.8,94.7 131.4,97.7 133,100.7 134.6,103.7 136.2,106.7 137.9,109.7 139.5,112.7 141.1,115.7 142.8,118.7 144.4,121.7 146,124.7 147.6,127.7 149.2,130.7 150.9,133.7 152.5,136.7 154.1,139.7 155.8,142.7 157.4,145.7 159,148.7 160.6,151.7 162.2,154.7 163.9,157.7 165.5,160.7 167.1,163.7 168.8,166.7 170.4,169.7 172,172.7 173.6,175.7 175.2,178.7 176.9,181.7 178.5,184.7 180.1,187.7 181.8,190.7 183.4,193.7 185,196.7 186.6,193.7 188.2,190.7 189.9,187.7 191.5,184.7 193.1,181.7 194.8,178.7 196.4,175.7 198,172.7 199.6,169.7 201.2,166.7 202.9,163.7 204.5,160.7 206.1,157.7 207.8,154.7 209.4,151.7 211,148.7 212.6,145.7 214.2,142.7 215.9,139.7 217.5,136.7 219.1,133.7 220.8,130.7 222.4,127.7 224,124.7 225.6,121.7 227.2,118.7 228.9,115.7 230.5,112.7 232.1,109.7 233.8,106.7 235.4,103.7 237,100.7 238.6,97.7 240.2,94.7 241.9,91.7 243.5,88.7 245.1,85.7 246.8,82.7 248.4,79.7 250,76.7 251.6,79.7 253.2,82.7 254.9,85.7 256.5,88.7 258.1,91.7 259.8,94.7 261.4,97.7 263,100.7 264.6,103.7 266.2,106.7 267.9,109.7 269.5,112.7 271.1,115.7 272.8,118.7 274.4,121.7 276,124.7 277.6,127.7 279.2,130.7 280.9,133.7 282.5,136.7 284.1,139.7 285.8,142.7 287.4,145.7 289,148.7 290.6,151.7 292.2,154.7 293.9,157.7 295.5,160.7 297.1,163.7 298.8,166.7 300.4,169.7 302,172.7 303.6,175.7 305.2,178.7 306.9,181.7 308.5,184.7 310.1,187.7 311.8,190.7 313.4,193.7 315,196.7" fill="none" style="stroke:var(--blue-ink);stroke-width:2.8;stroke-linejoin:round;stroke-linecap:round"/>
<polyline points="385,64.5 386.7,64.7 388.5,65.1 390.2,65.8 392,66.8 393.7,68.1 395.5,69.6 397.2,71.4 398.9,73.5 400.7,75.8 402.4,78.3 404.2,81.1 405.9,84.1 407.6,87.3 409.4,90.7 411.1,94.2 412.9,98 414.6,101.9 416.4,105.9 418.1,110 419.8,114.3 421.6,118.6 423.3,123.1 425.1,127.5 426.8,132 428.5,136.5 430.3,141.1 432,145.6 433.8,150 435.5,154.5 437.3,158.8 439,163.1 440.7,167.2 442.5,171.2 444.2,175.1 446,178.9 447.7,182.4 449.5,185.8 451.2,189 452.9,192 454.7,194.8 456.4,197.3 458.2,199.6 459.9,201.7 461.6,203.5 463.4,205 465.1,206.3 466.9,207.3 468.6,208 470.4,208.4 472.1,208.5 473.8,64.5 475.6,64.7 477.3,65.1 479.1,65.8 480.8,66.8 482.5,68.1 484.3,69.6 486,71.4 487.8,73.5 489.5,75.8 491.3,78.3 493,81.1 494.7,84.1 496.5,87.3 498.2,90.7 500,94.2 501.7,98 503.5,101.9 505.2,105.9 506.9,110 508.7,114.3 510.4,118.6 512.2,123.1 513.9,127.5 515.6,132 517.4,136.5 519.1,141.1 520.9,145.6 522.6,150 524.4,154.5 526.1,158.8 527.8,163.1 529.6,167.2 531.3,171.2 533.1,175.1 534.8,178.9 536.5,182.4 538.3,185.8 540,189 541.8,192 543.5,194.8 545.3,197.3 547,199.6 548.7,201.7 550.5,203.5 552.2,205 554,206.3 555.7,207.3 557.5,208 559.2,208.4 560.9,208.5 562.7,64.5 564.4,64.7 566.2,65.1 567.9,65.8 569.6,66.8 571.4,68.1 573.1,69.6 574.9,71.4 576.6,73.5 578.4,75.8 580.1,78.3 581.8,81.1 583.6,84.1 585.3,87.3 587.1,90.7 588.8,94.2 590.5,98 592.3,101.9 594,105.9 595.8,110 597.5,114.3 599.3,118.6 601,123.1 602.7,127.5 604.5,132 606.2,136.5 608,141.1 609.7,145.6 611.5,150 613.2,154.5 614.9,158.8 616.7,163.1 618.4,167.2 620.2,171.2 621.9,175.1 623.6,178.9 625.4,182.4 627.1,185.8 628.9,189 630.6,192 632.4,194.8 634.1,197.3 635.8,199.6 637.6,201.7 639.3,203.5 641.1,205 642.8,206.3 644.5,207.3 646.3,208 648,208.4 649.8,208.5 651.5,64.5 653.3,64.7 655,65.1" fill="none" style="stroke:var(--red-ink);stroke-width:2.8;stroke-linejoin:round;stroke-linecap:round"/>
<circle r="5" style="fill:var(--fg)"><animateMotion dur="8.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.85;1" path="M55,196.7 L56.6,193.7 L58.2,190.7 L59.9,187.7 L61.5,184.7 L63.1,181.7 L64.8,178.7 L66.4,175.7 L68,172.7 L69.6,169.7 L71.2,166.7 L72.9,163.7 L74.5,160.7 L76.1,157.7 L77.8,154.7 L79.4,151.7 L81,148.7 L82.6,145.7 L84.2,142.7 L85.9,139.7 L87.5,136.7 L89.1,133.7 L90.8,130.7 L92.4,127.7 L94,124.7 L95.6,121.7 L97.2,118.7 L98.9,115.7 L100.5,112.7 L102.1,109.7 L103.8,106.7 L105.4,103.7 L107,100.7 L108.6,97.7 L110.2,94.7 L111.9,91.7 L113.5,88.7 L115.1,85.7 L116.8,82.7 L118.4,79.7 L120,76.7 L121.6,79.7 L123.2,82.7 L124.9,85.7 L126.5,88.7 L128.1,91.7 L129.8,94.7 L131.4,97.7 L133,100.7 L134.6,103.7 L136.2,106.7 L137.9,109.7 L139.5,112.7 L141.1,115.7 L142.8,118.7 L144.4,121.7 L146,124.7 L147.6,127.7 L149.2,130.7 L150.9,133.7 L152.5,136.7 L154.1,139.7 L155.8,142.7 L157.4,145.7 L159,148.7 L160.6,151.7 L162.2,154.7 L163.9,157.7 L165.5,160.7 L167.1,163.7 L168.8,166.7 L170.4,169.7 L172,172.7 L173.6,175.7 L175.2,178.7 L176.9,181.7 L178.5,184.7 L180.1,187.7 L181.8,190.7 L183.4,193.7 L185,196.7 L186.6,193.7 L188.2,190.7 L189.9,187.7 L191.5,184.7 L193.1,181.7 L194.8,178.7 L196.4,175.7 L198,172.7 L199.6,169.7 L201.2,166.7 L202.9,163.7 L204.5,160.7 L206.1,157.7 L207.8,154.7 L209.4,151.7 L211,148.7 L212.6,145.7 L214.2,142.7 L215.9,139.7 L217.5,136.7 L219.1,133.7 L220.8,130.7 L222.4,127.7 L224,124.7 L225.6,121.7 L227.2,118.7 L228.9,115.7 L230.5,112.7 L232.1,109.7 L233.8,106.7 L235.4,103.7 L237,100.7 L238.6,97.7 L240.2,94.7 L241.9,91.7 L243.5,88.7 L245.1,85.7 L246.8,82.7 L248.4,79.7 L250,76.7 L251.6,79.7 L253.2,82.7 L254.9,85.7 L256.5,88.7 L258.1,91.7 L259.8,94.7 L261.4,97.7 L263,100.7 L264.6,103.7 L266.2,106.7 L267.9,109.7 L269.5,112.7 L271.1,115.7 L272.8,118.7 L274.4,121.7 L276,124.7 L277.6,127.7 L279.2,130.7 L280.9,133.7 L282.5,136.7 L284.1,139.7 L285.8,142.7 L287.4,145.7 L289,148.7 L290.6,151.7 L292.2,154.7 L293.9,157.7 L295.5,160.7 L297.1,163.7 L298.8,166.7 L300.4,169.7 L302,172.7 L303.6,175.7 L305.2,178.7 L306.9,181.7 L308.5,184.7 L310.1,187.7 L311.8,190.7 L313.4,193.7 L315,196.7"/></circle>
<circle r="5" style="fill:var(--fg)"><animateMotion dur="8.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.85;1" path="M385,64.5 L386.7,64.7 L388.5,65.1 L390.2,65.8 L392,66.8 L393.7,68.1 L395.5,69.6 L397.2,71.4 L398.9,73.5 L400.7,75.8 L402.4,78.3 L404.2,81.1 L405.9,84.1 L407.6,87.3 L409.4,90.7 L411.1,94.2 L412.9,98 L414.6,101.9 L416.4,105.9 L418.1,110 L419.8,114.3 L421.6,118.6 L423.3,123.1 L425.1,127.5 L426.8,132 L428.5,136.5 L430.3,141.1 L432,145.6 L433.8,150 L435.5,154.5 L437.3,158.8 L439,163.1 L440.7,167.2 L442.5,171.2 L444.2,175.1 L446,178.9 L447.7,182.4 L449.5,185.8 L451.2,189 L452.9,192 L454.7,194.8 L456.4,197.3 L458.2,199.6 L459.9,201.7 L461.6,203.5 L463.4,205 L465.1,206.3 L466.9,207.3 L468.6,208 L470.4,208.4 L472.1,208.5 L473.8,64.5 L475.6,64.7 L477.3,65.1 L479.1,65.8 L480.8,66.8 L482.5,68.1 L484.3,69.6 L486,71.4 L487.8,73.5 L489.5,75.8 L491.3,78.3 L493,81.1 L494.7,84.1 L496.5,87.3 L498.2,90.7 L500,94.2 L501.7,98 L503.5,101.9 L505.2,105.9 L506.9,110 L508.7,114.3 L510.4,118.6 L512.2,123.1 L513.9,127.5 L515.6,132 L517.4,136.5 L519.1,141.1 L520.9,145.6 L522.6,150 L524.4,154.5 L526.1,158.8 L527.8,163.1 L529.6,167.2 L531.3,171.2 L533.1,175.1 L534.8,178.9 L536.5,182.4 L538.3,185.8 L540,189 L541.8,192 L543.5,194.8 L545.3,197.3 L547,199.6 L548.7,201.7 L550.5,203.5 L552.2,205 L554,206.3 L555.7,207.3 L557.5,208 L559.2,208.4 L560.9,208.5 L562.7,64.5 L564.4,64.7 L566.2,65.1 L567.9,65.8 L569.6,66.8 L571.4,68.1 L573.1,69.6 L574.9,71.4 L576.6,73.5 L578.4,75.8 L580.1,78.3 L581.8,81.1 L583.6,84.1 L585.3,87.3 L587.1,90.7 L588.8,94.2 L590.5,98 L592.3,101.9 L594,105.9 L595.8,110 L597.5,114.3 L599.3,118.6 L601,123.1 L602.7,127.5 L604.5,132 L606.2,136.5 L608,141.1 L609.7,145.6 L611.5,150 L613.2,154.5 L614.9,158.8 L616.7,163.1 L618.4,167.2 L620.2,171.2 L621.9,175.1 L623.6,178.9 L625.4,182.4 L627.1,185.8 L628.9,189 L630.6,192 L632.4,194.8 L634.1,197.3 L635.8,199.6 L637.6,201.7 L639.3,203.5 L641.1,205 L642.8,206.3 L644.5,207.3 L646.3,208 L648,208.4 L649.8,208.5 L651.5,64.5 L653.3,64.7 L655,65.1"/></circle>
<circle cx="55" cy="196.7" r="3.6" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="120" cy="76.7" r="3.6" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="185" cy="196.7" r="3.6" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="250" cy="76.7" r="3.6" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="315" cy="196.7" r="3.6" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="120" y="67.7" text-anchor="middle" style="fill:var(--blue-ink);font-size:10.5px;font-weight:700">peak 0.01</text>
<line x1="473.8" y1="208.5" x2="473.8" y2="64.5" style="stroke:var(--muted);stroke-width:1.2;stroke-linecap:round;stroke-dasharray:4 4"/>
<text x="477.8" y="76.5" text-anchor="start" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">restart</text>
<line x1="562.7" y1="208.5" x2="562.7" y2="64.5" style="stroke:var(--muted);stroke-width:1.2;stroke-linecap:round;stroke-dasharray:4 4"/>
<text x="566.7" y="76.5" text-anchor="start" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">restart</text>
<text x="185" y="238" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">step t</text>
<text x="520" y="238" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">step t</text>
</svg>
<p class="fig-cap">Two schedules that raise the rate again. Cyclical: a triangle wave whose half-period is μ (peak at t = μ). Cosine annealing glides down along half a cosine and then jumps back to η_max (at t = 51, 102, …) to kick the parameters out of flat regions and saddle points.</p>
</div>

**[Intuition]** Why raise the rate again? Much of training difficulty comes from **saddle points** and plateaus (gradient ≈ 0, not a minimum). With an ever-decreasing rate, by the time the parameters reach a saddle the rate is too small to escape. Periodic increases give the needed **kick**.

### 5.8.3 The three families of learning-rate schemes

The course groups everything into three families. Knowing which family a method belongs to answers half the multi-select questions.

| Family | Examples | Who changes η | Per parameter? |
|---|---|---|---|
| **Epoch-based** (fixed schedules) | step decay, exponential decay, $1/t$ decay | a formula of the epoch / step | ✗ |
| **Adaptive** | AdaGrad, RMSProp, AdaDelta, Adam, AdaMax, MaxProp, NAdam | each weight's gradient history | ✓ |
| **Cyclical** | triangular, cosine annealing, warm restarts | a periodic formula | ✗ |

Two more tools sit next to these: **warm-up** (start small, ramp up; used with Adam on large models) and **line search** (choose η afresh at every step by trying a few values).

### 5.8.4 Performance-based annealing ("halve η when validation stalls")

Instead of a fixed formula, watch the **validation** loss:
1. After each epoch compute the validation loss.
2. If it has not improved for $k$ epochs (or it went **up** compared with the previous epoch), multiply η by 0.5 (and optionally go back to the best weights).
3. Continue; stop when η becomes tiny.

<div class="fig" role="img" aria-label="Performance-based schedule: halve the learning rate when validation loss stops improving">
<svg viewBox="0 0 700 250" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="185" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">validation loss</text>
<line x1="50" y1="210" x2="320" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="125" x2="320" y2="125" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="40" x2="320" y2="40" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="40" x2="50" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="140" y1="40" x2="140" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="230" y1="40" x2="230" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="320" y1="40" x2="320" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="210" x2="320" y2="210" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="50" y1="40" x2="50" y2="210" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="50" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="140" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">20</text>
<text x="230" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">40</text>
<text x="320" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">60</text>
<text x="43" y="214" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.2</text>
<text x="43" y="129" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.6</text>
<text x="43" y="44" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="185" y="241" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">epoch</text>
<polyline points="50,63.5 54.5,76.8 59,90.2 63.5,97.2 68,103.8 72.5,113.6 77,117.8 81.5,113.6 86,120.7 90.5,122.5 95,117.2 99.5,122.6 104,120.1 108.5,133 113,139 117.5,148.6 122,148.6 126.5,149.8 131,155 135.5,154.9 140,156.8 144.5,162.9 149,157.8 153.5,159.8 158,162.6 162.5,169.9 167,166.5 171.5,172.6 176,172.6 180.5,172.9 185,175.4 189.5,174.6 194,179.7 198.5,176.7 203,180.1 207.5,176.2 212,176.9 216.5,183.7 221,183.5 225.5,182.9 230,176.6 234.5,183.5 239,183.7 243.5,187.8 248,187 252.5,188.8 257,189.7 261.5,188.1 266,188.4 270.5,185.9 275,189.2 279.5,188.1 284,189.4 288.5,188.9 293,192 297.5,196.6 302,190.9 306.5,190.2 311,190.9 315.5,194.4" fill="none" style="stroke:var(--blue-ink);stroke-width:2.2;stroke-linejoin:round"/>
<circle r="5" style="fill:var(--fg)"><animateMotion dur="7.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.8;1" path="M50,63.5 L54.5,76.8 L59,90.2 L63.5,97.2 L68,103.8 L72.5,113.6 L77,117.8 L81.5,113.6 L86,120.7 L90.5,122.5 L95,117.2 L99.5,122.6 L104,120.1 L108.5,133 L113,139 L117.5,148.6 L122,148.6 L126.5,149.8 L131,155 L135.5,154.9 L140,156.8 L144.5,162.9 L149,157.8 L153.5,159.8 L158,162.6 L162.5,169.9 L167,166.5 L171.5,172.6 L176,172.6 L180.5,172.9 L185,175.4 L189.5,174.6 L194,179.7 L198.5,176.7 L203,180.1 L207.5,176.2 L212,176.9 L216.5,183.7 L221,183.5 L225.5,182.9 L230,176.6 L234.5,183.5 L239,183.7 L243.5,187.8 L248,187 L252.5,188.8 L257,189.7 L261.5,188.1 L266,188.4 L270.5,185.9 L275,189.2 L279.5,188.1 L284,189.4 L288.5,188.9 L293,192 L297.5,196.6 L302,190.9 L306.5,190.2 L311,190.9 L315.5,194.4"/></circle>
<text x="540" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">learning rate η</text>
<line x1="405" y1="210" x2="675" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="132.7" x2="675" y2="132.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="55.5" x2="675" y2="55.5" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="40" x2="405" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="495" y1="40" x2="495" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="585" y1="40" x2="585" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="675" y1="40" x2="675" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="405" y1="210" x2="675" y2="210" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="405" y1="40" x2="405" y2="210" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="405" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="495" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">20</text>
<text x="585" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">40</text>
<text x="675" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">60</text>
<text x="398" y="214" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.00</text>
<text x="398" y="136.7" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.05</text>
<text x="398" y="59.5" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.10</text>
<text x="540" y="241" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">epoch</text>
<polyline points="405,55.5 409.5,55.5 409.5,55.5 414,55.5 414,55.5 418.5,55.5 418.5,55.5 423,55.5 423,55.5 427.5,55.5 427.5,55.5 432,55.5 432,55.5 436.5,55.5 436.5,55.5 441,55.5 441,55.5 445.5,55.5 445.5,55.5 450,55.5 450,55.5 454.5,55.5 454.5,55.5 459,55.5 459,55.5 463.5,55.5 463.5,132.7 468,132.7 468,132.7 472.5,132.7 472.5,132.7 477,132.7 477,132.7 481.5,132.7 481.5,132.7 486,132.7 486,132.7 490.5,132.7 490.5,132.7 495,132.7 495,132.7 499.5,132.7 499.5,132.7 504,132.7 504,132.7 508.5,132.7 508.5,132.7 513,132.7 513,132.7 517.5,132.7 517.5,171.4 522,171.4 522,171.4 526.5,171.4 526.5,171.4 531,171.4 531,171.4 535.5,171.4 535.5,171.4 540,171.4 540,171.4 544.5,171.4 544.5,171.4 549,171.4 549,171.4 553.5,171.4 553.5,171.4 558,171.4 558,171.4 562.5,171.4 562.5,171.4 567,171.4 567,171.4 571.5,171.4 571.5,171.4 576,171.4 576,171.4 580.5,171.4 580.5,171.4 585,171.4 585,171.4 589.5,171.4 589.5,190.7 594,190.7 594,190.7 598.5,190.7 598.5,190.7 603,190.7 603,190.7 607.5,190.7 607.5,190.7 612,190.7 612,190.7 616.5,190.7 616.5,190.7 621,190.7 621,190.7 625.5,190.7 625.5,190.7 630,190.7 630,200.3 634.5,200.3 634.5,200.3 639,200.3 639,200.3 643.5,200.3 643.5,200.3 648,200.3 648,200.3 652.5,200.3 652.5,200.3 657,200.3 657,200.3 661.5,200.3 661.5,200.3 666,200.3 666,200.3 670.5,200.3 670.5,205.2 675,205.2" fill="none" style="stroke:var(--red-ink);stroke-width:2.4;stroke-linejoin:round"/>
</svg>
<p class="fig-cap">An illustrative run. Validation loss (blue) is checked every epoch; when it has not improved for 3 epochs, η (red, right panel) is halved. Each drop of η lets the loss fall to a new, lower level: the idea behind 'reduce on plateau' and the course's rule 'halve η if the validation error goes up'.</p>
</div>

**[Intuition]** A big η is good far from the minimum and bad near it: the loss stops improving because the steps keep overshooting a narrow bowl. Halving η is like switching from long strides to short steps once you hear water under your boots.

### 5.8.5 Backtracking line search

At each step, pick the **largest** $\eta$ from a decreasing list ($\eta_0,\ \rho\eta_0,\ \rho^2\eta_0,\dots$, typically $\rho=0.5$) that satisfies the **sufficient-decrease (Armijo) condition**:
$$J(w-\eta g)\ \le\ J(w)-c\,\eta\,\lVert g\rVert^2,\qquad 0<c<1.$$
"Sufficient" means the loss must drop by at least a fraction $c$ of what the straight tangent line promises, so tiny lucky improvements are not accepted.

**[Ex]** $J(w)=w^2$, $w=1$ (so $g=2$, $\lVert g\rVert^2=4$), $c=0.5$, try $\eta=1,0.5,0.25,\dots$

| try | $w-\eta g$ | $J(w-\eta g)$ | bound $J(w)-c\eta\lVert g\rVert^2$ | accept? |
|---|---|---|---|---|
| $\eta=1$ | $-1$ | 1 | $1-0.5\cdot1\cdot4=-1$ | ✗ ($1>-1$) |
| $\eta=0.5$ | 0 | 0 | $1-0.5\cdot0.5\cdot4=0$ | ✓ ($0\le0$) |

Stop at the first success: $\eta=0.5$, which here lands exactly on the minimum.

<div class="fig" role="img" aria-label="Backtracking line search on J(w) = w squared from w = 1">
<svg viewBox="0 0 640 280" width="640" style="font-family:var(--font)" aria-hidden="true">
<text x="320" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">J(w − η g) against the step size η</text>
<line x1="70" y1="216.4" x2="570" y2="216.4" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="148.6" x2="570" y2="148.6" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="80.7" x2="570" y2="80.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="40" x2="70" y2="230" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="183.6" y1="40" x2="183.6" y2="230" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="297.3" y1="40" x2="297.3" y2="230" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="410.9" y1="40" x2="410.9" y2="230" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="524.5" y1="40" x2="524.5" y2="230" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="148.6" x2="570" y2="148.6" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="70" y1="230" x2="570" y2="230" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="70" y1="40" x2="70" y2="230" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="70" y="245" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="183.6" y="245" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0.25</text>
<text x="297.3" y="245" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0.5</text>
<text x="410.9" y="245" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0.75</text>
<text x="524.5" y="245" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="63" y="220.4" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">-1</text>
<text x="63" y="152.6" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="63" y="84.7" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="320" y="261" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">step size η</text>
<polyline points="70,80.7 74.5,83.4 79.1,86 83.6,88.6 88.2,91.1 92.7,93.6 97.3,96 101.8,98.4 106.4,100.7 110.9,102.9 115.5,105.1 120,107.3 124.5,109.4 129.1,111.4 133.6,113.4 138.2,115.3 142.7,117.2 147.3,119 151.8,120.8 156.4,122.5 160.9,124.1 165.5,125.7 170,127.3 174.5,128.8 179.1,130.2 183.6,131.6 188.2,132.9 192.7,134.2 197.3,135.4 201.8,136.6 206.4,137.7 210.9,138.8 215.5,139.8 220,140.7 224.5,141.6 229.1,142.5 233.6,143.3 238.2,144 242.7,144.7 247.3,145.3 251.8,145.9 256.4,146.4 260.9,146.8 265.5,147.2 270,147.6 274.5,147.9 279.1,148.1 283.6,148.3 288.2,148.5 292.7,148.5 297.3,148.6 301.8,148.5 306.4,148.5 310.9,148.3 315.5,148.1 320,147.9 324.5,147.6 329.1,147.2 333.6,146.8 338.2,146.4 342.7,145.9 347.3,145.3 351.8,144.7 356.4,144 360.9,143.3 365.5,142.5 370,141.6 374.5,140.7 379.1,139.8 383.6,138.8 388.2,137.7 392.7,136.6 397.3,135.4 401.8,134.2 406.4,132.9 410.9,131.6 415.5,130.2 420,128.8 424.5,127.3 429.1,125.7 433.6,124.1 438.2,122.5 442.7,120.8 447.3,119 451.8,117.2 456.4,115.3 460.9,113.4 465.5,111.4 470,109.4 474.5,107.3 479.1,105.1 483.6,102.9 488.2,100.7 492.7,98.4 497.3,96 501.8,93.6 506.4,91.1 510.9,88.6 515.5,86 520,83.4 524.5,80.7 529.1,78 533.6,75.2 538.2,72.3 542.7,69.4 547.3,66.5 551.8,63.5 556.4,60.4 560.9,57.3 565.5,54.1 570,50.9" fill="none" style="stroke:var(--blue-ink);stroke-width:2.6;stroke-linejoin:round"/>
<polyline points="70,80.7 74.5,82.1 79.1,83.4 83.6,84.8 88.2,86.1 92.7,87.5 97.3,88.9 101.8,90.2 106.4,91.6 110.9,92.9 115.5,94.3 120,95.6 124.5,97 129.1,98.4 133.6,99.7 138.2,101.1 142.7,102.4 147.3,103.8 151.8,105.1 156.4,106.5 160.9,107.9 165.5,109.2 170,110.6 174.5,111.9 179.1,113.3 183.6,114.6 188.2,116 192.7,117.4 197.3,118.7 201.8,120.1 206.4,121.4 210.9,122.8 215.5,124.1 220,125.5 224.5,126.9 229.1,128.2 233.6,129.6 238.2,130.9 242.7,132.3 247.3,133.6 251.8,135 256.4,136.4 260.9,137.7 265.5,139.1 270,140.4 274.5,141.8 279.1,143.1 283.6,144.5 288.2,145.9 292.7,147.2 297.3,148.6 301.8,149.9 306.4,151.3 310.9,152.6 315.5,154 320,155.4 324.5,156.7 329.1,158.1 333.6,159.4 338.2,160.8 342.7,162.1 347.3,163.5 351.8,164.9 356.4,166.2 360.9,167.6 365.5,168.9 370,170.3 374.5,171.6 379.1,173 383.6,174.4 388.2,175.7 392.7,177.1 397.3,178.4 401.8,179.8 406.4,181.1 410.9,182.5 415.5,183.9 420,185.2 424.5,186.6 429.1,187.9 433.6,189.3 438.2,190.6 442.7,192 447.3,193.4 451.8,194.7 456.4,196.1 460.9,197.4 465.5,198.8 470,200.1 474.5,201.5 479.1,202.9 483.6,204.2 488.2,205.6 492.7,206.9 497.3,208.3 501.8,209.6 506.4,211 510.9,212.4 515.5,213.7 520,215.1 524.5,216.4 529.1,217.8 533.6,219.1 538.2,220.5 542.7,221.9 547.3,223.2 551.8,224.6 556.4,225.9 560.9,227.3 565.5,228.6 570,230" fill="none" style="stroke:var(--yellow-ink);stroke-width:2;stroke-linejoin:round;stroke-dasharray:6 4"/>
<circle cx="524.5" cy="80.7" r="5" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="297.3" cy="148.6" r="5" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<text x="516.5" y="72.7" text-anchor="end" style="fill:var(--red-ink);font-size:11px;font-weight:700">η = 1: J = 1 &gt; −1  ✗</text>
<text x="311.3" y="188.6" text-anchor="start" style="fill:var(--green-ink);font-size:11px;font-weight:700">η = 0.5: J = 0 ≤ 0  ✓</text>
<text x="119.1" y="66.8" text-anchor="start" style="fill:var(--yellow-ink);font-size:10.5px;font-weight:700">Armijo line J(w) − cηg²</text>
</svg>
<p class="fig-cap">The curve is the loss after a step of size η along −g (here J(1 − 2η)). The dashed line is the Armijo bound J(w) − c·η·g² with c = 0.5. Backtracking tries η = 1 (above the line, rejected), halves to η = 0.5 (on or below the line, accepted) and stops: the largest tried step that gives a sufficient decrease.</p>
</div>

**[Exam] Quiz-2 pattern.** The paper gives the candidate steps and the two sides of the inequality already computed for each candidate, for example "0.8: $-4\le-8$?" and "0.4: $-6\le-4$?". The first is false, the second true, so the answer is **0.4**, the largest candidate that passes. Read the inequality direction carefully: the loss after the step must be **at most** the bound.

> [!WARNING]
> **Line-search traps.** (1) It is not adaptive per parameter; the same η is used for every weight in that step. (2) It costs extra loss evaluations per step. (3) "Largest η that passes" is the rule. Do not keep shrinking after the first success.

### 5.8.6 Warm-up, in numbers

Linear warm-up for $k$ steps: $\eta_t=\eta_{\max}\cdot\frac{t}{k}$ for $t\le k$, then hand over to a decay (often cosine). With $\eta_{\max}=0.001$, $k=1000$: $\eta_{100}=0.0001$, $\eta_{500}=0.0005$, $\eta_{1000}=0.001$.

**Why warm up?** At the start the weights are random, gradients are large and badly scaled, and Adam's $\hat v$ is estimated from very few samples. A small η for the first few hundred steps keeps those unreliable early updates from throwing the network into a bad region.

### 5.8.7 [Exam] Purpose of warm restarts

*"Why does cosine annealing jump back to $\eta_{\max}$?"* The periodic large learning rate helps the parameters **escape sharp minima and saddle regions** and explore a different basin; the following low-η phase then settles into it. Restarts are a global schedule, **not** a per-parameter adaptation.

---

## 5.9 Comparison of all optimisers

| Method | Key idea | Fixes | Weakness |
|---|---|---|---|
| GD / SGD | $-\eta\nabla$ | — | one rate for all; noisy (SGD) |
| Momentum | EMA of gradients | plateaus, zig-zag | overshoot |
| NAG | gradient at look-ahead | overshoot | still one global rate |
| AdaGrad | divide by $\sqrt{\sum g^2}$ | sparse features, scaling | rate decays to 0 |
| RMSProp | divide by $\sqrt{\text{EMA}(g^2)}$ | AdaGrad's decay | needs $\eta$; biased early |
| AdaDelta | update-EMA / gradient-EMA | removes $\eta$ | slow start |
| Adam | momentum + RMSProp + correction | all of the above | can still overshoot |
| AdaMax | $L^\infty$ denominator | zero-gradient stretches | niche |
| NAdam | Adam + NAG | overshoot | slightly more complex |

### 5.9.1 All the optimisers on one problem

Everything so far used a small toy problem per method. Here every optimiser of Weeks 4 and 5 runs on the *same* narrow valley, $f(x,y)=\tfrac12(100x^2+y^2)$ (curvature 100× steeper across than along), so you can compare them directly. Each gets its best setting from a small grid search, scored by the average final distance over four different start points and rejecting runs that wander outside the start box; the animation shows one of those starts.

<div class="fig" role="img" aria-label="Animation: nine optimisers each descending the same narrow valley">
<svg viewBox="0 0 700 735" width="700" style="font-family:var(--font)" aria-hidden="true">
<defs><clipPath id="rav-clip-0"><rect x="34" y="72" width="180" height="145"/></clipPath><clipPath id="rav-clip-1"><rect x="260" y="72" width="180" height="145"/></clipPath><clipPath id="rav-clip-2"><rect x="486" y="72" width="180" height="145"/></clipPath><clipPath id="rav-clip-3"><rect x="34" y="304" width="180" height="145"/></clipPath><clipPath id="rav-clip-4"><rect x="260" y="304" width="180" height="145"/></clipPath><clipPath id="rav-clip-5"><rect x="486" y="304" width="180" height="145"/></clipPath><clipPath id="rav-clip-6"><rect x="34" y="536" width="180" height="145"/></clipPath><clipPath id="rav-clip-7"><rect x="260" y="536" width="180" height="145"/></clipPath><clipPath id="rav-clip-8"><rect x="486" y="536" width="180" height="145"/></clipPath></defs>
<text x="350" y="20" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">every optimiser of the week on the same ravine f = ½(100x² + y²), 60 steps, start (0.3, 0.85)</text>
<text x="124" y="46" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:700">GD</text>
<text x="124" y="61" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">η = 0.019</text>
<rect x="34" y="72" width="180" height="145" rx="0" style="fill:none;stroke:var(--line);stroke-width:1"/>
<g clip-path="url(#rav-clip-0)">
<line x1="34" y1="174" x2="214" y2="174" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<polygon points="128.3,174 128.3,171.3 128.1,168.6 128,166 127.7,163.5 127.4,161.2 127.1,159.1 126.7,157.2 126.2,155.7 125.7,154.4 125.2,153.4 124.7,152.8 124.1,152.6 123.6,152.7 123,153.1 122.5,153.9 122,155 121.5,156.4 121.1,158.1 120.7,160.1 120.4,162.3 120.1,164.7 119.9,167.3 119.8,169.9 119.7,172.7 119.7,175.4 119.8,178.1 119.9,180.8 120.1,183.4 120.4,185.8 120.7,188 121.1,189.9 121.5,191.7 122,193.1 122.5,194.2 123,195 123.6,195.4 124.1,195.5 124.7,195.2 125.2,194.6 125.7,193.7 126.2,192.4 126.7,190.8 127.1,189 127.4,186.9 127.7,184.6 128,182.1 128.1,179.5 128.3,176.8 128.3,174" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="133.6,174 133.5,167.9 133.3,161.9 132.9,156 132.3,150.5 131.7,145.3 130.9,140.6 130,136.5 129,133 127.9,130.1 126.7,128 125.5,126.6 124.3,126 123.1,126.2 121.9,127.2 120.7,129 119.6,131.5 118.5,134.6 117.6,138.5 116.7,142.9 116,147.8 115.4,153.2 114.9,158.9 114.6,164.9 114.4,171 114.4,177.1 114.6,183.2 114.9,189.2 115.4,194.9 116,200.2 116.7,205.2 117.6,209.6 118.5,213.4 119.6,216.6 120.7,219.1 121.9,220.9 123.1,221.8 124.3,222 125.5,221.5 126.7,220.1 127.9,218 129,215.1 130,211.6 130.9,207.5 131.7,202.8 132.3,197.6 132.9,192.1 133.3,186.2 133.5,180.2 133.6,174" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="139.2,174 139,164.3 138.7,154.8 138,145.5 137.2,136.8 136.1,128.6 134.9,121.2 133.4,114.7 131.9,109.1 130.1,104.6 128.3,101.2 126.4,99.1 124.5,98.1 122.5,98.4 120.6,100 118.8,102.8 117,106.7 115.3,111.7 113.8,117.8 112.5,124.8 111.3,132.6 110.3,141.1 109.6,150.1 109.1,159.5 108.9,169.2 108.9,178.9 109.1,188.6 109.6,198 110.3,207 111.3,215.5 112.5,223.3 113.8,230.3 115.3,236.3 117,241.4 118.8,245.3 120.6,248.1 122.5,249.6 124.5,249.9 126.4,249 128.3,246.8 130.1,243.5 131.9,239 133.4,233.4 134.9,226.9 136.1,219.5 137.2,211.3 138,202.5 138.7,193.3 139,183.7 139.2,174" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="143.2,174 143,161.8 142.5,149.7 141.8,138 140.7,126.9 139.4,116.6 137.8,107.2 135.9,98.9 133.9,91.9 131.8,86.2 129.5,81.9 127.1,79.2 124.6,78 122.2,78.4 119.7,80.4 117.4,83.9 115.1,88.9 113,95.2 111.1,102.9 109.4,111.8 107.9,121.6 106.7,132.4 105.8,143.8 105.2,155.7 104.9,167.9 104.9,180.2 105.2,192.4 105.8,204.3 106.7,215.7 107.9,226.4 109.4,236.3 111.1,245.2 113,252.8 115.1,259.2 117.4,264.2 119.7,267.7 122.2,269.7 124.6,270.1 127.1,268.9 129.5,266.1 131.8,261.9 133.9,256.2 135.9,249.1 137.8,240.9 139.4,231.5 140.7,221.2 141.8,210.1 142.5,198.4 143,186.3 143.2,174" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polyline points="188.3,82.7 66.1,84.5 176.1,86.2 77.1,87.8 166.2,89.5 86,91.1 158.2,92.7 93.3,94.2 151.7,95.7 99.1,97.2 146.4,98.7 103.8,100.1 142.2,101.5 107.7,102.9 138.7,104.2 110.8,105.6 135.9,106.9 113.3,108.1 133.6,109.4 115.3,110.6 131.8,111.8 117,113 130.3,114.2 118.3,115.3 129.1,116.4 119.4,117.5 128.2,118.6 120.3,119.6 127.4,120.7 121,121.7 126.7,122.7 121.5,123.7 126.2,124.6 122,125.6 125.8,126.5 122.4,127.4 125.4,128.3 122.7,129.1 125.2,130 122.9,130.8 125,131.7 123.1,132.5 124.8,133.2 123.3,134 124.6,134.8 123.4,135.5 124.5,136.3 123.5,137 124.4,137.7 123.6,138.4 124.3,139.1 123.7,139.7 124.3,140.4 123.8,141 124.2,141.6 123.8,142.3 124.2,142.9 123.8,143.4 124.1,144 123.9,144.6 124.1,145.2" fill="none" style="stroke:var(--muted);stroke-width:1.6;stroke-linejoin:round"/>
<circle cx="124" cy="174" r="3.5" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="188.3" cy="82.7" r="3.5" style="fill:var(--fg);stroke:var(--fg);stroke-width:1"/>
<circle r="5" style="fill:var(--muted)"><animateMotion dur="9.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.9;1" path="M188.3,82.7 L66.1,84.5 L176.1,86.2 L77.1,87.8 L166.2,89.5 L86,91.1 L158.2,92.7 L93.3,94.2 L151.7,95.7 L99.1,97.2 L146.4,98.7 L103.8,100.1 L142.2,101.5 L107.7,102.9 L138.7,104.2 L110.8,105.6 L135.9,106.9 L113.3,108.1 L133.6,109.4 L115.3,110.6 L131.8,111.8 L117,113 L130.3,114.2 L118.3,115.3 L129.1,116.4 L119.4,117.5 L128.2,118.6 L120.3,119.6 L127.4,120.7 L121,121.7 L126.7,122.7 L121.5,123.7 L126.2,124.6 L122,125.6 L125.8,126.5 L122.4,127.4 L125.4,128.3 L122.7,129.1 L125.2,130 L122.9,130.8 L125,131.7 L123.1,132.5 L124.8,133.2 L123.3,134 L124.6,134.8 L123.4,135.5 L124.5,136.3 L123.5,137 L124.4,137.7 L123.6,138.4 L124.3,139.1 L123.7,139.7 L124.3,140.4 L123.8,141 L124.2,141.6 L123.8,142.3 L124.2,142.9 L123.8,143.4 L124.1,144 L123.9,144.6 L124.1,145.2"/></circle>
</g>
<text x="124" y="236" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:700">|y| &lt; 0.1: not within 60 steps</text>
<text x="124" y="251" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">avg distance at 60: 0.25</text>
<text x="350" y="46" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:700">Momentum</text>
<text x="350" y="61" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">η = 0.015, β = 0.8</text>
<rect x="260" y="72" width="180" height="145" rx="0" style="fill:none;stroke:var(--line);stroke-width:1"/>
<g clip-path="url(#rav-clip-1)">
<line x1="260" y1="174" x2="440" y2="174" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<polygon points="354.3,174 354.3,171.3 354.1,168.6 354,166 353.7,163.5 353.4,161.2 353.1,159.1 352.7,157.2 352.2,155.7 351.7,154.4 351.2,153.4 350.7,152.8 350.1,152.6 349.6,152.7 349,153.1 348.5,153.9 348,155 347.5,156.4 347.1,158.1 346.7,160.1 346.4,162.3 346.1,164.7 345.9,167.3 345.8,169.9 345.7,172.7 345.7,175.4 345.8,178.1 345.9,180.8 346.1,183.4 346.4,185.8 346.7,188 347.1,189.9 347.5,191.7 348,193.1 348.5,194.2 349,195 349.6,195.4 350.1,195.5 350.7,195.2 351.2,194.6 351.7,193.7 352.2,192.4 352.7,190.8 353.1,189 353.4,186.9 353.7,184.6 354,182.1 354.1,179.5 354.3,176.8 354.3,174" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="359.6,174 359.5,167.9 359.3,161.9 358.9,156 358.3,150.5 357.7,145.3 356.9,140.6 356,136.5 355,133 353.9,130.1 352.7,128 351.5,126.6 350.3,126 349.1,126.2 347.9,127.2 346.7,129 345.6,131.5 344.5,134.6 343.6,138.5 342.7,142.9 342,147.8 341.4,153.2 340.9,158.9 340.6,164.9 340.4,171 340.4,177.1 340.6,183.2 340.9,189.2 341.4,194.9 342,200.2 342.7,205.2 343.6,209.6 344.5,213.4 345.6,216.6 346.7,219.1 347.9,220.9 349.1,221.8 350.3,222 351.5,221.5 352.7,220.1 353.9,218 355,215.1 356,211.6 356.9,207.5 357.7,202.8 358.3,197.6 358.9,192.1 359.3,186.2 359.5,180.2 359.6,174" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="365.2,174 365,164.3 364.7,154.8 364,145.5 363.2,136.8 362.1,128.6 360.9,121.2 359.4,114.7 357.9,109.1 356.1,104.6 354.3,101.2 352.4,99.1 350.5,98.1 348.5,98.4 346.6,100 344.8,102.8 343,106.7 341.3,111.7 339.8,117.8 338.5,124.8 337.3,132.6 336.3,141.1 335.6,150.1 335.1,159.5 334.9,169.2 334.9,178.9 335.1,188.6 335.6,198 336.3,207 337.3,215.5 338.5,223.3 339.8,230.3 341.3,236.3 343,241.4 344.8,245.3 346.6,248.1 348.5,249.6 350.5,249.9 352.4,249 354.3,246.8 356.1,243.5 357.9,239 359.4,233.4 360.9,226.9 362.1,219.5 363.2,211.3 364,202.5 364.7,193.3 365,183.7 365.2,174" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="369.2,174 369,161.8 368.5,149.7 367.8,138 366.7,126.9 365.4,116.6 363.8,107.2 361.9,98.9 359.9,91.9 357.8,86.2 355.5,81.9 353.1,79.2 350.6,78 348.2,78.4 345.7,80.4 343.4,83.9 341.1,88.9 339,95.2 337.1,102.9 335.4,111.8 333.9,121.6 332.7,132.4 331.8,143.8 331.2,155.7 330.9,167.9 330.9,180.2 331.2,192.4 331.8,204.3 332.7,215.7 333.9,226.4 335.4,236.3 337.1,245.2 339,252.8 341.1,259.2 343.4,264.2 345.7,267.7 348.2,269.7 350.6,270.1 353.1,268.9 355.5,266.1 357.8,261.9 359.9,256.2 361.9,249.1 363.8,240.9 365.4,231.5 366.7,221.2 367.8,210.1 368.5,198.4 369,186.3 369.2,174" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polyline points="414.3,82.7 317.9,84.1 288.9,86.6 357.4,89.8 401.1,93.7 359.4,98 312,102.6 331.1,107.3 374.7,112.1 372.6,116.9 337,121.6 328,126.1 353.8,130.4 368.7,134.5 352.6,138.4 335.8,142.1 343.7,145.5 359.5,148.6 357.9,151.5 344.8,154.2 342.1,156.6 351.8,158.8 356.8,160.8 350.6,162.6 344.7,164.2 347.9,165.6 353.6,166.9 352.7,168 347.9,169 347.2,169.9 350.8,170.6 352.5,171.3 350.1,171.8 348,172.3 349.3,172.7 351.4,173.1 350.9,173.4 349.2,173.6 349,173.8 350.3,174 350.9,174.1 350,174.2 349.3,174.3 349.8,174.4 350.5,174.4 350.3,174.5 349.7,174.5 349.6,174.5 350.1,174.5 350.3,174.5 350,174.5 349.7,174.4 349.9,174.4 350.2,174.4 350.1,174.4 349.9,174.4 349.9,174.3 350.1,174.3 350.1,174.3 350,174.3 349.9,174.2" fill="none" style="stroke:var(--blue-ink);stroke-width:1.6;stroke-linejoin:round"/>
<circle cx="350" cy="174" r="3.5" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="414.3" cy="82.7" r="3.5" style="fill:var(--fg);stroke:var(--fg);stroke-width:1"/>
<circle r="5" style="fill:var(--blue-ink)"><animateMotion dur="9.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.9;1" path="M414.3,82.7 L317.9,84.1 L288.9,86.6 L357.4,89.8 L401.1,93.7 L359.4,98 L312,102.6 L331.1,107.3 L374.7,112.1 L372.6,116.9 L337,121.6 L328,126.1 L353.8,130.4 L368.7,134.5 L352.6,138.4 L335.8,142.1 L343.7,145.5 L359.5,148.6 L357.9,151.5 L344.8,154.2 L342.1,156.6 L351.8,158.8 L356.8,160.8 L350.6,162.6 L344.7,164.2 L347.9,165.6 L353.6,166.9 L352.7,168 L347.9,169 L347.2,169.9 L350.8,170.6 L352.5,171.3 L350.1,171.8 L348,172.3 L349.3,172.7 L351.4,173.1 L350.9,173.4 L349.2,173.6 L349,173.8 L350.3,174 L350.9,174.1 L350,174.2 L349.3,174.3 L349.8,174.4 L350.5,174.4 L350.3,174.5 L349.7,174.5 L349.6,174.5 L350.1,174.5 L350.3,174.5 L350,174.5 L349.7,174.4 L349.9,174.4 L350.2,174.4 L350.1,174.4 L349.9,174.4 L349.9,174.3 L350.1,174.3 L350.1,174.3 L350,174.3 L349.9,174.2"/></circle>
</g>
<text x="350" y="236" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:700">|y| &lt; 0.1 at step 24</text>
<text x="350" y="251" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">avg distance at 60: 0.0018</text>
<text x="576" y="46" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:700">NAG</text>
<text x="576" y="61" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">η = 0.01, β = 0.9</text>
<rect x="486" y="72" width="180" height="145" rx="0" style="fill:none;stroke:var(--line);stroke-width:1"/>
<g clip-path="url(#rav-clip-2)">
<line x1="486" y1="174" x2="666" y2="174" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<polygon points="580.3,174 580.3,171.3 580.1,168.6 580,166 579.7,163.5 579.4,161.2 579.1,159.1 578.7,157.2 578.2,155.7 577.7,154.4 577.2,153.4 576.7,152.8 576.1,152.6 575.6,152.7 575,153.1 574.5,153.9 574,155 573.5,156.4 573.1,158.1 572.7,160.1 572.4,162.3 572.1,164.7 571.9,167.3 571.8,169.9 571.7,172.7 571.7,175.4 571.8,178.1 571.9,180.8 572.1,183.4 572.4,185.8 572.7,188 573.1,189.9 573.5,191.7 574,193.1 574.5,194.2 575,195 575.6,195.4 576.1,195.5 576.7,195.2 577.2,194.6 577.7,193.7 578.2,192.4 578.7,190.8 579.1,189 579.4,186.9 579.7,184.6 580,182.1 580.1,179.5 580.3,176.8 580.3,174" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="585.6,174 585.5,167.9 585.3,161.9 584.9,156 584.3,150.5 583.7,145.3 582.9,140.6 582,136.5 581,133 579.9,130.1 578.7,128 577.5,126.6 576.3,126 575.1,126.2 573.9,127.2 572.7,129 571.6,131.5 570.5,134.6 569.6,138.5 568.7,142.9 568,147.8 567.4,153.2 566.9,158.9 566.6,164.9 566.4,171 566.4,177.1 566.6,183.2 566.9,189.2 567.4,194.9 568,200.2 568.7,205.2 569.6,209.6 570.5,213.4 571.6,216.6 572.7,219.1 573.9,220.9 575.1,221.8 576.3,222 577.5,221.5 578.7,220.1 579.9,218 581,215.1 582,211.6 582.9,207.5 583.7,202.8 584.3,197.6 584.9,192.1 585.3,186.2 585.5,180.2 585.6,174" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="591.2,174 591,164.3 590.7,154.8 590,145.5 589.2,136.8 588.1,128.6 586.9,121.2 585.4,114.7 583.9,109.1 582.1,104.6 580.3,101.2 578.4,99.1 576.5,98.1 574.5,98.4 572.6,100 570.8,102.8 569,106.7 567.3,111.7 565.8,117.8 564.5,124.8 563.3,132.6 562.3,141.1 561.6,150.1 561.1,159.5 560.9,169.2 560.9,178.9 561.1,188.6 561.6,198 562.3,207 563.3,215.5 564.5,223.3 565.8,230.3 567.3,236.3 569,241.4 570.8,245.3 572.6,248.1 574.5,249.6 576.5,249.9 578.4,249 580.3,246.8 582.1,243.5 583.9,239 585.4,233.4 586.9,226.9 588.1,219.5 589.2,211.3 590,202.5 590.7,193.3 591,183.7 591.2,174" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="595.2,174 595,161.8 594.5,149.7 593.8,138 592.7,126.9 591.4,116.6 589.8,107.2 587.9,98.9 585.9,91.9 583.8,86.2 581.5,81.9 579.1,79.2 576.6,78 574.2,78.4 571.7,80.4 569.4,83.9 567.1,88.9 565,95.2 563.1,102.9 561.4,111.8 559.9,121.6 558.7,132.4 557.8,143.8 557.2,155.7 556.9,167.9 556.9,180.2 557.2,192.4 557.8,204.3 558.7,215.7 559.9,226.4 561.4,236.3 563.1,245.2 565,252.8 567.1,259.2 569.4,264.2 571.7,267.7 574.2,269.7 576.6,270.1 579.1,268.9 581.5,266.1 583.8,261.9 585.9,256.2 587.9,249.1 589.8,240.9 591.4,231.5 592.7,221.2 593.8,210.1 594.5,198.4 595,186.3 595.2,174" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polyline points="640.3,82.7 576,83.7 576,85.4 576,87.8 576,90.8 576,94.3 576,98.3 576,102.5 576,107 576,111.7 576,116.5 576,121.4 576,126.2 576,131 576,135.7 576,140.3 576,144.7 576,149 576,153 576,156.8 576,160.3 576,163.6 576,166.7 576,169.4 576,172 576,174.3 576,176.3 576,178.1 576,179.6 576,180.9 576,182 576,182.9 576,183.7 576,184.2 576,184.6 576,184.8 576,184.9 576,184.9 576,184.8 576,184.6 576,184.3 576,183.9 576,183.5 576,183 576,182.5 576,181.9 576,181.4 576,180.8 576,180.2 576,179.7 576,179.1 576,178.5 576,178 576,177.5 576,177 576,176.5 576,176 576,175.6 576,175.2 576,174.9 576,174.5" fill="none" style="stroke:var(--blue-ink);stroke-width:1.6;stroke-linejoin:round"/>
<circle cx="576" cy="174" r="3.5" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="640.3" cy="82.7" r="3.5" style="fill:var(--fg);stroke:var(--fg);stroke-width:1"/>
<circle r="5" style="fill:var(--blue-ink)"><animateMotion dur="9.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.9;1" path="M640.3,82.7 L576,83.7 L576,85.4 L576,87.8 L576,90.8 L576,94.3 L576,98.3 L576,102.5 L576,107 L576,111.7 L576,116.5 L576,121.4 L576,126.2 L576,131 L576,135.7 L576,140.3 L576,144.7 L576,149 L576,153 L576,156.8 L576,160.3 L576,163.6 L576,166.7 L576,169.4 L576,172 L576,174.3 L576,176.3 L576,178.1 L576,179.6 L576,180.9 L576,182 L576,182.9 L576,183.7 L576,184.2 L576,184.6 L576,184.8 L576,184.9 L576,184.9 L576,184.8 L576,184.6 L576,184.3 L576,183.9 L576,183.5 L576,183 L576,182.5 L576,181.9 L576,181.4 L576,180.8 L576,180.2 L576,179.7 L576,179.1 L576,178.5 L576,178 L576,177.5 L576,177 L576,176.5 L576,176 L576,175.6 L576,175.2 L576,174.9 L576,174.5"/></circle>
</g>
<text x="576" y="236" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:700">|y| &lt; 0.1 at step 21</text>
<text x="576" y="251" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">avg distance at 60: 0.0042</text>
<text x="124" y="278" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:700">AdaGrad</text>
<text x="124" y="293" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">η = 0.2</text>
<rect x="34" y="304" width="180" height="145" rx="0" style="fill:none;stroke:var(--line);stroke-width:1"/>
<g clip-path="url(#rav-clip-3)">
<line x1="34" y1="406" x2="214" y2="406" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<polygon points="128.3,406 128.3,403.3 128.1,400.6 128,398 127.7,395.5 127.4,393.2 127.1,391.1 126.7,389.2 126.2,387.7 125.7,386.4 125.2,385.4 124.7,384.8 124.1,384.6 123.6,384.7 123,385.1 122.5,385.9 122,387 121.5,388.4 121.1,390.1 120.7,392.1 120.4,394.3 120.1,396.7 119.9,399.3 119.8,401.9 119.7,404.7 119.7,407.4 119.8,410.1 119.9,412.8 120.1,415.4 120.4,417.8 120.7,420 121.1,421.9 121.5,423.7 122,425.1 122.5,426.2 123,427 123.6,427.4 124.1,427.5 124.7,427.2 125.2,426.6 125.7,425.7 126.2,424.4 126.7,422.8 127.1,421 127.4,418.9 127.7,416.6 128,414.1 128.1,411.5 128.3,408.8 128.3,406" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="133.6,406 133.5,399.9 133.3,393.9 132.9,388 132.3,382.5 131.7,377.3 130.9,372.6 130,368.5 129,365 127.9,362.1 126.7,360 125.5,358.6 124.3,358 123.1,358.2 121.9,359.2 120.7,361 119.6,363.5 118.5,366.6 117.6,370.5 116.7,374.9 116,379.8 115.4,385.2 114.9,390.9 114.6,396.9 114.4,403 114.4,409.1 114.6,415.2 114.9,421.2 115.4,426.9 116,432.2 116.7,437.2 117.6,441.6 118.5,445.4 119.6,448.6 120.7,451.1 121.9,452.9 123.1,453.8 124.3,454 125.5,453.5 126.7,452.1 127.9,450 129,447.1 130,443.6 130.9,439.5 131.7,434.8 132.3,429.6 132.9,424.1 133.3,418.2 133.5,412.2 133.6,406" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="139.2,406 139,396.3 138.7,386.8 138,377.5 137.2,368.8 136.1,360.6 134.9,353.2 133.4,346.7 131.9,341.1 130.1,336.6 128.3,333.2 126.4,331.1 124.5,330.1 122.5,330.4 120.6,332 118.8,334.8 117,338.7 115.3,343.7 113.8,349.8 112.5,356.8 111.3,364.6 110.3,373.1 109.6,382.1 109.1,391.5 108.9,401.2 108.9,410.9 109.1,420.6 109.6,430 110.3,439 111.3,447.5 112.5,455.3 113.8,462.3 115.3,468.3 117,473.4 118.8,477.3 120.6,480.1 122.5,481.6 124.5,481.9 126.4,481 128.3,478.8 130.1,475.5 131.9,471 133.4,465.4 134.9,458.9 136.1,451.5 137.2,443.3 138,434.5 138.7,425.3 139,415.7 139.2,406" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="143.2,406 143,393.8 142.5,381.7 141.8,370 140.7,358.9 139.4,348.6 137.8,339.2 135.9,330.9 133.9,323.9 131.8,318.2 129.5,313.9 127.1,311.2 124.6,310 122.2,310.4 119.7,312.4 117.4,315.9 115.1,320.9 113,327.2 111.1,334.9 109.4,343.8 107.9,353.6 106.7,364.4 105.8,375.8 105.2,387.7 104.9,399.9 104.9,412.2 105.2,424.4 105.8,436.3 106.7,447.7 107.9,458.4 109.4,468.3 111.1,477.2 113,484.8 115.1,491.2 117.4,496.2 119.7,499.7 122.2,501.7 124.6,502.1 127.1,500.9 129.5,498.1 131.8,493.9 133.9,488.2 135.9,481.1 137.8,472.9 139.4,463.5 140.7,453.2 141.8,442.1 142.5,430.4 143,418.3 143.2,406" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polyline points="188.3,314.7 145.4,336.2 131.9,349.3 126.9,358.8 125.1,366.2 124.4,372.2 124.2,377.2 124.1,381.3 124,384.9 124,387.8 124,390.4 124,392.6 124,394.4 124,396 124,397.4 124,398.6 124,399.6 124,400.5 124,401.3 124,401.9 124,402.5 124,403 124,403.4 124,403.8 124,404.1 124,404.3 124,404.6 124,404.8 124,404.9 124,405.1 124,405.2 124,405.3 124,405.4 124,405.5 124,405.6 124,405.6 124,405.7 124,405.7 124,405.8 124,405.8 124,405.9 124,405.9 124,405.9 124,405.9 124,405.9 124,405.9 124,406 124,406 124,406 124,406 124,406 124,406 124,406 124,406 124,406 124,406 124,406 124,406 124,406 124,406 124,406" fill="none" style="stroke:var(--yellow-ink);stroke-width:1.6;stroke-linejoin:round"/>
<circle cx="124" cy="406" r="3.5" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="188.3" cy="314.7" r="3.5" style="fill:var(--fg);stroke:var(--fg);stroke-width:1"/>
<circle r="5" style="fill:var(--yellow-ink)"><animateMotion dur="9.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.9;1" path="M188.3,314.7 L145.4,336.2 L131.9,349.3 L126.9,358.8 L125.1,366.2 L124.4,372.2 L124.2,377.2 L124.1,381.3 L124,384.9 L124,387.8 L124,390.4 L124,392.6 L124,394.4 L124,396 L124,397.4 L124,398.6 L124,399.6 L124,400.5 L124,401.3 L124,401.9 L124,402.5 L124,403 L124,403.4 L124,403.8 L124,404.1 L124,404.3 L124,404.6 L124,404.8 L124,404.9 L124,405.1 L124,405.2 L124,405.3 L124,405.4 L124,405.5 L124,405.6 L124,405.6 L124,405.7 L124,405.7 L124,405.8 L124,405.8 L124,405.9 L124,405.9 L124,405.9 L124,405.9 L124,405.9 L124,405.9 L124,406 L124,406 L124,406 L124,406 L124,406 L124,406 L124,406 L124,406 L124,406 L124,406 L124,406 L124,406 L124,406 L124,406 L124,406"/></circle>
</g>
<text x="124" y="468" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:700">|y| &lt; 0.1 at step 13</text>
<text x="124" y="483" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">avg distance at 60: 0.0003</text>
<text x="350" y="278" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:700">RMSProp</text>
<text x="350" y="293" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">η = 0.03, β = 0.9</text>
<rect x="260" y="304" width="180" height="145" rx="0" style="fill:none;stroke:var(--line);stroke-width:1"/>
<g clip-path="url(#rav-clip-4)">
<line x1="260" y1="406" x2="440" y2="406" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<polygon points="354.3,406 354.3,403.3 354.1,400.6 354,398 353.7,395.5 353.4,393.2 353.1,391.1 352.7,389.2 352.2,387.7 351.7,386.4 351.2,385.4 350.7,384.8 350.1,384.6 349.6,384.7 349,385.1 348.5,385.9 348,387 347.5,388.4 347.1,390.1 346.7,392.1 346.4,394.3 346.1,396.7 345.9,399.3 345.8,401.9 345.7,404.7 345.7,407.4 345.8,410.1 345.9,412.8 346.1,415.4 346.4,417.8 346.7,420 347.1,421.9 347.5,423.7 348,425.1 348.5,426.2 349,427 349.6,427.4 350.1,427.5 350.7,427.2 351.2,426.6 351.7,425.7 352.2,424.4 352.7,422.8 353.1,421 353.4,418.9 353.7,416.6 354,414.1 354.1,411.5 354.3,408.8 354.3,406" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="359.6,406 359.5,399.9 359.3,393.9 358.9,388 358.3,382.5 357.7,377.3 356.9,372.6 356,368.5 355,365 353.9,362.1 352.7,360 351.5,358.6 350.3,358 349.1,358.2 347.9,359.2 346.7,361 345.6,363.5 344.5,366.6 343.6,370.5 342.7,374.9 342,379.8 341.4,385.2 340.9,390.9 340.6,396.9 340.4,403 340.4,409.1 340.6,415.2 340.9,421.2 341.4,426.9 342,432.2 342.7,437.2 343.6,441.6 344.5,445.4 345.6,448.6 346.7,451.1 347.9,452.9 349.1,453.8 350.3,454 351.5,453.5 352.7,452.1 353.9,450 355,447.1 356,443.6 356.9,439.5 357.7,434.8 358.3,429.6 358.9,424.1 359.3,418.2 359.5,412.2 359.6,406" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="365.2,406 365,396.3 364.7,386.8 364,377.5 363.2,368.8 362.1,360.6 360.9,353.2 359.4,346.7 357.9,341.1 356.1,336.6 354.3,333.2 352.4,331.1 350.5,330.1 348.5,330.4 346.6,332 344.8,334.8 343,338.7 341.3,343.7 339.8,349.8 338.5,356.8 337.3,364.6 336.3,373.1 335.6,382.1 335.1,391.5 334.9,401.2 334.9,410.9 335.1,420.6 335.6,430 336.3,439 337.3,447.5 338.5,455.3 339.8,462.3 341.3,468.3 343,473.4 344.8,477.3 346.6,480.1 348.5,481.6 350.5,481.9 352.4,481 354.3,478.8 356.1,475.5 357.9,471 359.4,465.4 360.9,458.9 362.1,451.5 363.2,443.3 364,434.5 364.7,425.3 365,415.7 365.2,406" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="369.2,406 369,393.8 368.5,381.7 367.8,370 366.7,358.9 365.4,348.6 363.8,339.2 361.9,330.9 359.9,323.9 357.8,318.2 355.5,313.9 353.1,311.2 350.6,310 348.2,310.4 345.7,312.4 343.4,315.9 341.1,320.9 339,327.2 337.1,334.9 335.4,343.8 333.9,353.6 332.7,364.4 331.8,375.8 331.2,387.7 330.9,399.9 330.9,412.2 331.2,424.4 331.8,436.3 332.7,447.7 333.9,458.4 335.4,468.3 337.1,477.2 339,484.8 341.1,491.2 343.4,496.2 345.7,499.7 348.2,501.7 350.6,502.1 353.1,500.9 355.5,498.1 357.8,493.9 359.9,488.2 361.9,481.1 363.8,472.9 365.4,463.5 366.7,453.2 367.8,442.1 368.5,430.4 369,418.3 369.2,406" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polyline points="414.3,314.7 394,324.9 382.1,331.9 373.7,337.5 367.5,342.3 362.8,346.6 359.3,350.5 356.6,354.1 354.6,357.4 353.1,360.5 352.1,363.5 351.3,366.3 350.8,369 350.5,371.5 350.3,373.9 350.2,376.2 350.1,378.5 350,380.6 350,382.6 350,384.5 350,386.3 350,388.1 350,389.7 350,391.3 350,392.7 350,394.1 350,395.4 350,396.6 350,397.7 350,398.8 350,399.7 350,400.6 350,401.4 350,402.1 350,402.7 350,403.3 350,403.8 350,404.2 350,404.6 350,404.9 350,405.1 350,405.3 350,405.5 350,405.6 350,405.7 350,405.8 350,405.9 350,405.9 350,406 350,406 350,406 350,406 350,406 350,406 350,406 350,406 350,406 350,406 350,406 350,406 350,406" fill="none" style="stroke:var(--yellow-ink);stroke-width:1.6;stroke-linejoin:round"/>
<circle cx="350" cy="406" r="3.5" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="414.3" cy="314.7" r="3.5" style="fill:var(--fg);stroke:var(--fg);stroke-width:1"/>
<circle r="5" style="fill:var(--yellow-ink)"><animateMotion dur="9.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.9;1" path="M414.3,314.7 L394,324.9 L382.1,331.9 L373.7,337.5 L367.5,342.3 L362.8,346.6 L359.3,350.5 L356.6,354.1 L354.6,357.4 L353.1,360.5 L352.1,363.5 L351.3,366.3 L350.8,369 L350.5,371.5 L350.3,373.9 L350.2,376.2 L350.1,378.5 L350,380.6 L350,382.6 L350,384.5 L350,386.3 L350,388.1 L350,389.7 L350,391.3 L350,392.7 L350,394.1 L350,395.4 L350,396.6 L350,397.7 L350,398.8 L350,399.7 L350,400.6 L350,401.4 L350,402.1 L350,402.7 L350,403.3 L350,403.8 L350,404.2 L350,404.6 L350,404.9 L350,405.1 L350,405.3 L350,405.5 L350,405.6 L350,405.7 L350,405.8 L350,405.9 L350,405.9 L350,406 L350,406 L350,406 L350,406 L350,406 L350,406 L350,406 L350,406 L350,406 L350,406 L350,406 L350,406 L350,406"/></circle>
</g>
<text x="350" y="468" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:700">|y| &lt; 0.1 at step 26</text>
<text x="350" y="483" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">avg distance at 60: 0.0027</text>
<text x="576" y="278" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:700">AdaDelta</text>
<text x="576" y="293" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">β = 0.9, ε = 1e-4 (no η)</text>
<rect x="486" y="304" width="180" height="145" rx="0" style="fill:none;stroke:var(--line);stroke-width:1"/>
<g clip-path="url(#rav-clip-5)">
<line x1="486" y1="406" x2="666" y2="406" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<polygon points="580.3,406 580.3,403.3 580.1,400.6 580,398 579.7,395.5 579.4,393.2 579.1,391.1 578.7,389.2 578.2,387.7 577.7,386.4 577.2,385.4 576.7,384.8 576.1,384.6 575.6,384.7 575,385.1 574.5,385.9 574,387 573.5,388.4 573.1,390.1 572.7,392.1 572.4,394.3 572.1,396.7 571.9,399.3 571.8,401.9 571.7,404.7 571.7,407.4 571.8,410.1 571.9,412.8 572.1,415.4 572.4,417.8 572.7,420 573.1,421.9 573.5,423.7 574,425.1 574.5,426.2 575,427 575.6,427.4 576.1,427.5 576.7,427.2 577.2,426.6 577.7,425.7 578.2,424.4 578.7,422.8 579.1,421 579.4,418.9 579.7,416.6 580,414.1 580.1,411.5 580.3,408.8 580.3,406" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="585.6,406 585.5,399.9 585.3,393.9 584.9,388 584.3,382.5 583.7,377.3 582.9,372.6 582,368.5 581,365 579.9,362.1 578.7,360 577.5,358.6 576.3,358 575.1,358.2 573.9,359.2 572.7,361 571.6,363.5 570.5,366.6 569.6,370.5 568.7,374.9 568,379.8 567.4,385.2 566.9,390.9 566.6,396.9 566.4,403 566.4,409.1 566.6,415.2 566.9,421.2 567.4,426.9 568,432.2 568.7,437.2 569.6,441.6 570.5,445.4 571.6,448.6 572.7,451.1 573.9,452.9 575.1,453.8 576.3,454 577.5,453.5 578.7,452.1 579.9,450 581,447.1 582,443.6 582.9,439.5 583.7,434.8 584.3,429.6 584.9,424.1 585.3,418.2 585.5,412.2 585.6,406" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="591.2,406 591,396.3 590.7,386.8 590,377.5 589.2,368.8 588.1,360.6 586.9,353.2 585.4,346.7 583.9,341.1 582.1,336.6 580.3,333.2 578.4,331.1 576.5,330.1 574.5,330.4 572.6,332 570.8,334.8 569,338.7 567.3,343.7 565.8,349.8 564.5,356.8 563.3,364.6 562.3,373.1 561.6,382.1 561.1,391.5 560.9,401.2 560.9,410.9 561.1,420.6 561.6,430 562.3,439 563.3,447.5 564.5,455.3 565.8,462.3 567.3,468.3 569,473.4 570.8,477.3 572.6,480.1 574.5,481.6 576.5,481.9 578.4,481 580.3,478.8 582.1,475.5 583.9,471 585.4,465.4 586.9,458.9 588.1,451.5 589.2,443.3 590,434.5 590.7,425.3 591,415.7 591.2,406" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="595.2,406 595,393.8 594.5,381.7 593.8,370 592.7,358.9 591.4,348.6 589.8,339.2 587.9,330.9 585.9,323.9 583.8,318.2 581.5,313.9 579.1,311.2 576.6,310 574.2,310.4 571.7,312.4 569.4,315.9 567.1,320.9 565,327.2 563.1,334.9 561.4,343.8 559.9,353.6 558.7,364.4 557.8,375.8 557.2,387.7 556.9,399.9 556.9,412.2 557.2,424.4 557.8,436.3 558.7,447.7 559.9,458.4 561.4,468.3 563.1,477.2 565,484.8 567.1,491.2 569.4,496.2 571.7,499.7 574.2,501.7 576.6,502.1 579.1,500.9 581.5,498.1 583.8,493.9 585.9,488.2 587.9,481.1 589.8,472.9 591.4,463.5 592.7,453.2 593.8,442.1 594.5,430.4 595,418.3 595.2,406" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polyline points="640.3,314.7 633.5,318.1 626.9,321.6 620.8,324.9 615.1,328.3 610,331.5 605.4,334.7 601.4,337.8 597.8,340.8 594.6,343.7 591.9,346.6 589.5,349.3 587.5,351.9 585.7,354.5 584.2,356.9 582.8,359.3 581.7,361.6 580.8,363.7 580,365.8 579.3,367.9 578.7,369.8 578.2,371.7 577.8,373.4 577.5,375.2 577.2,376.8 576.9,378.4 576.7,379.9 576.6,381.3 576.5,382.7 576.3,384.1 576.3,385.3 576.2,386.5 576.2,387.7 576.1,388.8 576.1,389.9 576.1,390.9 576,391.8 576,392.8 576,393.6 576,394.5 576,395.3 576,396 576,396.7 576,397.4 576,398.1 576,398.7 576,399.3 576,399.8 576,400.3 576,400.8 576,401.3 576,401.7 576,402.1 576,402.5 576,402.9 576,403.2 576,403.5 576,403.8 576,404 576,404.3 576,404.5" fill="none" style="stroke:var(--yellow-ink);stroke-width:1.6;stroke-linejoin:round"/>
<circle cx="576" cy="406" r="3.5" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="640.3" cy="314.7" r="3.5" style="fill:var(--fg);stroke:var(--fg);stroke-width:1"/>
<circle r="5" style="fill:var(--yellow-ink)"><animateMotion dur="9.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.9;1" path="M640.3,314.7 L633.5,318.1 L626.9,321.6 L620.8,324.9 L615.1,328.3 L610,331.5 L605.4,334.7 L601.4,337.8 L597.8,340.8 L594.6,343.7 L591.9,346.6 L589.5,349.3 L587.5,351.9 L585.7,354.5 L584.2,356.9 L582.8,359.3 L581.7,361.6 L580.8,363.7 L580,365.8 L579.3,367.9 L578.7,369.8 L578.2,371.7 L577.8,373.4 L577.5,375.2 L577.2,376.8 L576.9,378.4 L576.7,379.9 L576.6,381.3 L576.5,382.7 L576.3,384.1 L576.3,385.3 L576.2,386.5 L576.2,387.7 L576.1,388.8 L576.1,389.9 L576.1,390.9 L576,391.8 L576,392.8 L576,393.6 L576,394.5 L576,395.3 L576,396 L576,396.7 L576,397.4 L576,398.1 L576,398.7 L576,399.3 L576,399.8 L576,400.3 L576,400.8 L576,401.3 L576,401.7 L576,402.1 L576,402.5 L576,402.9 L576,403.2 L576,403.5 L576,403.8 L576,404 L576,404.3 L576,404.5"/></circle>
</g>
<text x="576" y="468" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:700">|y| &lt; 0.1 at step 41</text>
<text x="576" y="483" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">avg distance at 60: 0.0143</text>
<text x="124" y="510" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:700">Adam</text>
<text x="124" y="525" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">η = 0.1</text>
<rect x="34" y="536" width="180" height="145" rx="0" style="fill:none;stroke:var(--line);stroke-width:1"/>
<g clip-path="url(#rav-clip-6)">
<line x1="34" y1="638" x2="214" y2="638" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<polygon points="128.3,638 128.3,635.3 128.1,632.6 128,630 127.7,627.5 127.4,625.2 127.1,623.1 126.7,621.2 126.2,619.7 125.7,618.4 125.2,617.4 124.7,616.8 124.1,616.6 123.6,616.7 123,617.1 122.5,617.9 122,619 121.5,620.4 121.1,622.1 120.7,624.1 120.4,626.3 120.1,628.7 119.9,631.3 119.8,633.9 119.7,636.7 119.7,639.4 119.8,642.1 119.9,644.8 120.1,647.4 120.4,649.8 120.7,652 121.1,653.9 121.5,655.7 122,657.1 122.5,658.2 123,659 123.6,659.4 124.1,659.5 124.7,659.2 125.2,658.6 125.7,657.7 126.2,656.4 126.7,654.8 127.1,653 127.4,650.9 127.7,648.6 128,646.1 128.1,643.5 128.3,640.8 128.3,638" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="133.6,638 133.5,631.9 133.3,625.9 132.9,620 132.3,614.5 131.7,609.3 130.9,604.6 130,600.5 129,597 127.9,594.1 126.7,592 125.5,590.6 124.3,590 123.1,590.2 121.9,591.2 120.7,593 119.6,595.5 118.5,598.6 117.6,602.5 116.7,606.9 116,611.8 115.4,617.2 114.9,622.9 114.6,628.9 114.4,635 114.4,641.1 114.6,647.2 114.9,653.2 115.4,658.9 116,664.2 116.7,669.2 117.6,673.6 118.5,677.4 119.6,680.6 120.7,683.1 121.9,684.9 123.1,685.8 124.3,686 125.5,685.5 126.7,684.1 127.9,682 129,679.1 130,675.6 130.9,671.5 131.7,666.8 132.3,661.6 132.9,656.1 133.3,650.2 133.5,644.2 133.6,638" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="139.2,638 139,628.3 138.7,618.8 138,609.5 137.2,600.8 136.1,592.6 134.9,585.2 133.4,578.7 131.9,573.1 130.1,568.6 128.3,565.2 126.4,563.1 124.5,562.1 122.5,562.4 120.6,564 118.8,566.8 117,570.7 115.3,575.7 113.8,581.8 112.5,588.8 111.3,596.6 110.3,605.1 109.6,614.1 109.1,623.5 108.9,633.2 108.9,642.9 109.1,652.6 109.6,662 110.3,671 111.3,679.5 112.5,687.3 113.8,694.3 115.3,700.3 117,705.4 118.8,709.3 120.6,712.1 122.5,713.6 124.5,713.9 126.4,713 128.3,710.8 130.1,707.5 131.9,703 133.4,697.4 134.9,690.9 136.1,683.5 137.2,675.3 138,666.5 138.7,657.3 139,647.7 139.2,638" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="143.2,638 143,625.8 142.5,613.7 141.8,602 140.7,590.9 139.4,580.6 137.8,571.2 135.9,562.9 133.9,555.9 131.8,550.2 129.5,545.9 127.1,543.2 124.6,542 122.2,542.4 119.7,544.4 117.4,547.9 115.1,552.9 113,559.2 111.1,566.9 109.4,575.8 107.9,585.6 106.7,596.4 105.8,607.8 105.2,619.7 104.9,631.9 104.9,644.2 105.2,656.4 105.8,668.3 106.7,679.7 107.9,690.4 109.4,700.3 111.1,709.2 113,716.8 115.1,723.2 117.4,728.2 119.7,731.7 122.2,733.7 124.6,734.1 127.1,732.9 129.5,730.1 131.8,725.9 133.9,720.2 135.9,713.1 137.8,704.9 139.4,695.5 140.7,685.2 141.8,674.1 142.5,662.4 143,650.3 143.2,638" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polyline points="188.3,546.7 166.9,557.5 146.1,568.2 126.8,578.7 110.7,589.2 99.1,599.3 92.8,609.2 91.4,618.6 93.9,627.4 99.1,635.6 106.1,643 114,649.4 122.1,654.9 129.6,659.2 135.8,662.5 140.2,664.7 142.6,665.8 142.9,666 141.4,665.3 138.3,663.9 134.2,661.9 129.5,659.3 124.7,656.4 120.2,653.1 116.5,649.7 113.9,646.3 112.6,642.9 112.6,639.6 113.7,636.6 115.9,633.9 118.7,631.6 121.8,629.7 124.8,628.3 127.5,627.3 129.6,626.7 130.9,626.6 131.2,627 130.8,627.6 129.5,628.6 127.8,629.9 125.7,631.3 123.7,632.8 121.8,634.4 120.4,636 119.6,637.5 119.4,638.9 119.7,640.2 120.6,641.2 121.9,642 123.3,642.6 124.6,643 125.8,643.1 126.6,643 127,642.7 126.9,642.2 126.5,641.6 125.8,640.9 124.8,640.2 123.9,639.4 123,638.6 122.4,637.9" fill="none" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linejoin:round"/>
<circle cx="124" cy="638" r="3.5" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="188.3" cy="546.7" r="3.5" style="fill:var(--fg);stroke:var(--fg);stroke-width:1"/>
<circle r="5" style="fill:var(--green-ink)"><animateMotion dur="9.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.9;1" path="M188.3,546.7 L166.9,557.5 L146.1,568.2 L126.8,578.7 L110.7,589.2 L99.1,599.3 L92.8,609.2 L91.4,618.6 L93.9,627.4 L99.1,635.6 L106.1,643 L114,649.4 L122.1,654.9 L129.6,659.2 L135.8,662.5 L140.2,664.7 L142.6,665.8 L142.9,666 L141.4,665.3 L138.3,663.9 L134.2,661.9 L129.5,659.3 L124.7,656.4 L120.2,653.1 L116.5,649.7 L113.9,646.3 L112.6,642.9 L112.6,639.6 L113.7,636.6 L115.9,633.9 L118.7,631.6 L121.8,629.7 L124.8,628.3 L127.5,627.3 L129.6,626.7 L130.9,626.6 L131.2,627 L130.8,627.6 L129.5,628.6 L127.8,629.9 L125.7,631.3 L123.7,632.8 L121.8,634.4 L120.4,636 L119.6,637.5 L119.4,638.9 L119.7,640.2 L120.6,641.2 L121.9,642 L123.3,642.6 L124.6,643 L125.8,643.1 L126.6,643 L127,642.7 L126.9,642.2 L126.5,641.6 L125.8,640.9 L124.8,640.2 L123.9,639.4 L123,638.6 L122.4,637.9"/></circle>
</g>
<text x="124" y="700" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:700">|y| &lt; 0.1 at step 8</text>
<text x="124" y="715" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">avg distance at 60: 0.0198</text>
<text x="350" y="510" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:700">AdaMax</text>
<text x="350" y="525" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">η = 0.2</text>
<rect x="260" y="536" width="180" height="145" rx="0" style="fill:none;stroke:var(--line);stroke-width:1"/>
<g clip-path="url(#rav-clip-7)">
<line x1="260" y1="638" x2="440" y2="638" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<polygon points="354.3,638 354.3,635.3 354.1,632.6 354,630 353.7,627.5 353.4,625.2 353.1,623.1 352.7,621.2 352.2,619.7 351.7,618.4 351.2,617.4 350.7,616.8 350.1,616.6 349.6,616.7 349,617.1 348.5,617.9 348,619 347.5,620.4 347.1,622.1 346.7,624.1 346.4,626.3 346.1,628.7 345.9,631.3 345.8,633.9 345.7,636.7 345.7,639.4 345.8,642.1 345.9,644.8 346.1,647.4 346.4,649.8 346.7,652 347.1,653.9 347.5,655.7 348,657.1 348.5,658.2 349,659 349.6,659.4 350.1,659.5 350.7,659.2 351.2,658.6 351.7,657.7 352.2,656.4 352.7,654.8 353.1,653 353.4,650.9 353.7,648.6 354,646.1 354.1,643.5 354.3,640.8 354.3,638" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="359.6,638 359.5,631.9 359.3,625.9 358.9,620 358.3,614.5 357.7,609.3 356.9,604.6 356,600.5 355,597 353.9,594.1 352.7,592 351.5,590.6 350.3,590 349.1,590.2 347.9,591.2 346.7,593 345.6,595.5 344.5,598.6 343.6,602.5 342.7,606.9 342,611.8 341.4,617.2 340.9,622.9 340.6,628.9 340.4,635 340.4,641.1 340.6,647.2 340.9,653.2 341.4,658.9 342,664.2 342.7,669.2 343.6,673.6 344.5,677.4 345.6,680.6 346.7,683.1 347.9,684.9 349.1,685.8 350.3,686 351.5,685.5 352.7,684.1 353.9,682 355,679.1 356,675.6 356.9,671.5 357.7,666.8 358.3,661.6 358.9,656.1 359.3,650.2 359.5,644.2 359.6,638" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="365.2,638 365,628.3 364.7,618.8 364,609.5 363.2,600.8 362.1,592.6 360.9,585.2 359.4,578.7 357.9,573.1 356.1,568.6 354.3,565.2 352.4,563.1 350.5,562.1 348.5,562.4 346.6,564 344.8,566.8 343,570.7 341.3,575.7 339.8,581.8 338.5,588.8 337.3,596.6 336.3,605.1 335.6,614.1 335.1,623.5 334.9,633.2 334.9,642.9 335.1,652.6 335.6,662 336.3,671 337.3,679.5 338.5,687.3 339.8,694.3 341.3,700.3 343,705.4 344.8,709.3 346.6,712.1 348.5,713.6 350.5,713.9 352.4,713 354.3,710.8 356.1,707.5 357.9,703 359.4,697.4 360.9,690.9 362.1,683.5 363.2,675.3 364,666.5 364.7,657.3 365,647.7 365.2,638" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="369.2,638 369,625.8 368.5,613.7 367.8,602 366.7,590.9 365.4,580.6 363.8,571.2 361.9,562.9 359.9,555.9 357.8,550.2 355.5,545.9 353.1,543.2 350.6,542 348.2,542.4 345.7,544.4 343.4,547.9 341.1,552.9 339,559.2 337.1,566.9 335.4,575.8 333.9,585.6 332.7,596.4 331.8,607.8 331.2,619.7 330.9,631.9 330.9,644.2 331.2,656.4 331.8,668.3 332.7,679.7 333.9,690.4 335.4,700.3 337.1,709.2 339,716.8 341.1,723.2 343.4,728.2 345.7,731.7 348.2,733.7 350.6,734.1 353.1,732.9 355.5,730.1 357.8,725.9 359.9,720.2 361.9,713.1 363.8,704.9 365.4,695.5 366.7,685.2 367.8,674.1 368.5,662.4 369,650.3 369.2,638" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polyline points="414.3,546.7 371.4,568.2 343.6,587.1 327.6,603.4 320.6,617.4 320.1,629.1 324,638.8 330.5,646.7 338.1,652.8 345.9,657.3 352.8,660.4 358.5,662.3 362.6,663.2 365,663.1 365.8,662.3 365.1,660.8 363.3,658.9 360.6,656.5 357.4,654 353.9,651.3 350.6,648.5 347.6,645.7 345.1,643.1 343.2,640.6 342,638.3 341.6,636.3 341.8,634.5 342.6,633 343.8,631.7 345.4,630.8 347.1,630.2 348.9,629.8 350.5,629.6 352,629.7 353.1,630 354,630.4 354.4,631 354.5,631.8 354.3,632.6 353.8,633.4 353.1,634.3 352.2,635.2 351.3,636 350.3,636.9 349.5,637.7 348.7,638.4 348.2,639 347.8,639.5 347.6,640 347.6,640.3 347.7,640.6 348.1,640.8 348.5,640.9 349,640.9 349.5,640.8 350,640.7 350.4,640.5 350.8,640.3 351.1,640 351.2,639.8 351.3,639.5" fill="none" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linejoin:round"/>
<circle cx="350" cy="638" r="3.5" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="414.3" cy="546.7" r="3.5" style="fill:var(--fg);stroke:var(--fg);stroke-width:1"/>
<circle r="5" style="fill:var(--green-ink)"><animateMotion dur="9.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.9;1" path="M414.3,546.7 L371.4,568.2 L343.6,587.1 L327.6,603.4 L320.6,617.4 L320.1,629.1 L324,638.8 L330.5,646.7 L338.1,652.8 L345.9,657.3 L352.8,660.4 L358.5,662.3 L362.6,663.2 L365,663.1 L365.8,662.3 L365.1,660.8 L363.3,658.9 L360.6,656.5 L357.4,654 L353.9,651.3 L350.6,648.5 L347.6,645.7 L345.1,643.1 L343.2,640.6 L342,638.3 L341.6,636.3 L341.8,634.5 L342.6,633 L343.8,631.7 L345.4,630.8 L347.1,630.2 L348.9,629.8 L350.5,629.6 L352,629.7 L353.1,630 L354,630.4 L354.4,631 L354.5,631.8 L354.3,632.6 L353.8,633.4 L353.1,634.3 L352.2,635.2 L351.3,636 L350.3,636.9 L349.5,637.7 L348.7,638.4 L348.2,639 L347.8,639.5 L347.6,640 L347.6,640.3 L347.7,640.6 L348.1,640.8 L348.5,640.9 L349,640.9 L349.5,640.8 L350,640.7 L350.4,640.5 L350.8,640.3 L351.1,640 L351.2,639.8 L351.3,639.5"/></circle>
</g>
<text x="350" y="700" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:700">|y| &lt; 0.1 at step 5</text>
<text x="350" y="715" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">avg distance at 60: 0.0135</text>
<text x="576" y="510" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:700">NAdam</text>
<text x="576" y="525" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">η = 0.1</text>
<rect x="486" y="536" width="180" height="145" rx="0" style="fill:none;stroke:var(--line);stroke-width:1"/>
<g clip-path="url(#rav-clip-8)">
<line x1="486" y1="638" x2="666" y2="638" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<polygon points="580.3,638 580.3,635.3 580.1,632.6 580,630 579.7,627.5 579.4,625.2 579.1,623.1 578.7,621.2 578.2,619.7 577.7,618.4 577.2,617.4 576.7,616.8 576.1,616.6 575.6,616.7 575,617.1 574.5,617.9 574,619 573.5,620.4 573.1,622.1 572.7,624.1 572.4,626.3 572.1,628.7 571.9,631.3 571.8,633.9 571.7,636.7 571.7,639.4 571.8,642.1 571.9,644.8 572.1,647.4 572.4,649.8 572.7,652 573.1,653.9 573.5,655.7 574,657.1 574.5,658.2 575,659 575.6,659.4 576.1,659.5 576.7,659.2 577.2,658.6 577.7,657.7 578.2,656.4 578.7,654.8 579.1,653 579.4,650.9 579.7,648.6 580,646.1 580.1,643.5 580.3,640.8 580.3,638" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="585.6,638 585.5,631.9 585.3,625.9 584.9,620 584.3,614.5 583.7,609.3 582.9,604.6 582,600.5 581,597 579.9,594.1 578.7,592 577.5,590.6 576.3,590 575.1,590.2 573.9,591.2 572.7,593 571.6,595.5 570.5,598.6 569.6,602.5 568.7,606.9 568,611.8 567.4,617.2 566.9,622.9 566.6,628.9 566.4,635 566.4,641.1 566.6,647.2 566.9,653.2 567.4,658.9 568,664.2 568.7,669.2 569.6,673.6 570.5,677.4 571.6,680.6 572.7,683.1 573.9,684.9 575.1,685.8 576.3,686 577.5,685.5 578.7,684.1 579.9,682 581,679.1 582,675.6 582.9,671.5 583.7,666.8 584.3,661.6 584.9,656.1 585.3,650.2 585.5,644.2 585.6,638" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="591.2,638 591,628.3 590.7,618.8 590,609.5 589.2,600.8 588.1,592.6 586.9,585.2 585.4,578.7 583.9,573.1 582.1,568.6 580.3,565.2 578.4,563.1 576.5,562.1 574.5,562.4 572.6,564 570.8,566.8 569,570.7 567.3,575.7 565.8,581.8 564.5,588.8 563.3,596.6 562.3,605.1 561.6,614.1 561.1,623.5 560.9,633.2 560.9,642.9 561.1,652.6 561.6,662 562.3,671 563.3,679.5 564.5,687.3 565.8,694.3 567.3,700.3 569,705.4 570.8,709.3 572.6,712.1 574.5,713.6 576.5,713.9 578.4,713 580.3,710.8 582.1,707.5 583.9,703 585.4,697.4 586.9,690.9 588.1,683.5 589.2,675.3 590,666.5 590.7,657.3 591,647.7 591.2,638" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polygon points="595.2,638 595,625.8 594.5,613.7 593.8,602 592.7,590.9 591.4,580.6 589.8,571.2 587.9,562.9 585.9,555.9 583.8,550.2 581.5,545.9 579.1,543.2 576.6,542 574.2,542.4 571.7,544.4 569.4,547.9 567.1,552.9 565,559.2 563.1,566.9 561.4,575.8 559.9,585.6 558.7,596.4 557.8,607.8 557.2,619.7 556.9,631.9 556.9,644.2 557.2,656.4 557.8,668.3 558.7,679.7 559.9,690.4 561.4,700.3 563.1,709.2 565,716.8 567.1,723.2 569.4,728.2 571.7,731.7 574.2,733.7 576.6,734.1 579.1,732.9 581.5,730.1 583.8,725.9 585.9,720.2 587.9,713.1 589.8,704.9 591.4,695.5 592.7,685.2 593.8,674.1 594.5,662.4 595,650.3 595.2,638" fill="none" style="stroke:var(--line-strong);stroke-width:1"/>
<polyline points="640.3,546.7 599.6,567.1 577,581.6 563.4,593.9 556.9,605 555.7,615.1 557.8,624.2 562,632.3 566.9,639.4 571.9,645.4 576.3,650.3 579.7,654.1 581.9,656.8 582.8,658.4 582.6,659.1 581.6,658.9 580.1,658 578.3,656.6 576.7,654.6 575.2,652.4 574.2,649.9 573.7,647.3 573.6,644.7 573.8,642.1 574.3,639.7 575,637.6 575.6,635.7 576.2,634.2 576.6,633 576.8,632.1 576.9,631.6 576.8,631.4 576.6,631.5 576.3,631.9 576.1,632.5 575.9,633.2 575.8,634 575.7,634.9 575.7,635.9 575.8,636.8 575.8,637.6 575.9,638.4 576,639 576.1,639.5 576.1,639.9 576.1,640.1 576.1,640.2 576.1,640.2 576,640.1 576,639.9 576,639.6 576,639.3 576,639 576,638.7 576,638.3 576,638 576,637.8 576,637.6 576,637.4 576,637.3 576,637.3" fill="none" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linejoin:round"/>
<circle cx="576" cy="638" r="3.5" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="640.3" cy="546.7" r="3.5" style="fill:var(--fg);stroke:var(--fg);stroke-width:1"/>
<circle r="5" style="fill:var(--green-ink)"><animateMotion dur="9.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.9;1" path="M640.3,546.7 L599.6,567.1 L577,581.6 L563.4,593.9 L556.9,605 L555.7,615.1 L557.8,624.2 L562,632.3 L566.9,639.4 L571.9,645.4 L576.3,650.3 L579.7,654.1 L581.9,656.8 L582.8,658.4 L582.6,659.1 L581.6,658.9 L580.1,658 L578.3,656.6 L576.7,654.6 L575.2,652.4 L574.2,649.9 L573.7,647.3 L573.6,644.7 L573.8,642.1 L574.3,639.7 L575,637.6 L575.6,635.7 L576.2,634.2 L576.6,633 L576.8,632.1 L576.9,631.6 L576.8,631.4 L576.6,631.5 L576.3,631.9 L576.1,632.5 L575.9,633.2 L575.8,634 L575.7,634.9 L575.7,635.9 L575.8,636.8 L575.8,637.6 L575.9,638.4 L576,639 L576.1,639.5 L576.1,639.9 L576.1,640.1 L576.1,640.2 L576.1,640.2 L576,640.1 L576,639.9 L576,639.6 L576,639.3 L576,639 L576,638.7 L576,638.3 L576,638 L576,637.8 L576,637.6 L576,637.4 L576,637.3 L576,637.3"/></circle>
</g>
<text x="576" y="700" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:700">|y| &lt; 0.1 at step 7</text>
<text x="576" y="715" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">avg distance at 60: 0.0030</text>
</svg>
<p class="fig-cap">Each optimiser gets its best setting from a small grid search (scored by the average final distance over four different start points, rejecting runs that wander outside the start box), then all nine are replayed together. White dot: start. Red dot: minimum. Notice that AdaGrad, RMSProp and AdaDelta head almost straight for the minimum (per-coordinate scaling flattens the ravine), while GD, momentum and NAG feel the steep walls.</p>
</div>

<div class="fig" role="img" aria-label="Bar charts comparing the optimisers on speed to the valley floor and final accuracy">
<svg viewBox="0 0 700 321" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="110" y="24" text-anchor="end" style="fill:var(--fg-2);font-size:11.5px;font-weight:700">optimiser</text>
<text x="255" y="24" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">steps until |y| &lt; 0.1  (fewer = better)</text>
<text x="545" y="24" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">distance at step 60  (log scale, lower = better)</text>
<text x="110" y="66" text-anchor="end" style="fill:var(--fg);font-size:12px;font-weight:600">GD</text>
<rect x="130" y="54" width="200" height="18" rx="3" style="fill:var(--muted);stroke:var(--muted);stroke-width:1"/>
<text x="336" y="67" text-anchor="start" style="fill:var(--fg);font-size:11px;font-weight:700">&gt; 60</text>
<rect x="450" y="54" width="169.5" height="18" rx="3" style="fill:var(--muted);stroke:var(--muted);stroke-width:1"/>
<text x="625.5" y="67" text-anchor="start" style="fill:var(--fg);font-size:11px;font-weight:700">0.25</text>
<text x="110" y="93" text-anchor="end" style="fill:var(--fg);font-size:12px;font-weight:600">Momentum</text>
<rect x="130" y="81" width="80" height="18" rx="3" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="216" y="94" text-anchor="start" style="fill:var(--fg);font-size:11px;font-weight:700">24</text>
<rect x="450" y="81" width="62.5" height="18" rx="3" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="518.5" y="94" text-anchor="start" style="fill:var(--fg);font-size:11px;font-weight:700">0.0018</text>
<text x="110" y="120" text-anchor="end" style="fill:var(--fg);font-size:12px;font-weight:600">NAG</text>
<rect x="130" y="108" width="70" height="18" rx="3" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="206" y="121" text-anchor="start" style="fill:var(--fg);font-size:11px;font-weight:700">21</text>
<rect x="450" y="108" width="81.4" height="18" rx="3" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="537.4" y="121" text-anchor="start" style="fill:var(--fg);font-size:11px;font-weight:700">0.0042</text>
<text x="110" y="147" text-anchor="end" style="fill:var(--fg);font-size:12px;font-weight:600">AdaGrad</text>
<rect x="130" y="135" width="43.3" height="18" rx="3" style="fill:var(--yellow-ink);stroke:var(--yellow-ink);stroke-width:1"/>
<text x="179.3" y="148" text-anchor="start" style="fill:var(--fg);font-size:11px;font-weight:700">13</text>
<rect x="450" y="135" width="20.6" height="18" rx="3" style="fill:var(--yellow-ink);stroke:var(--yellow-ink);stroke-width:1"/>
<text x="476.6" y="148" text-anchor="start" style="fill:var(--fg);font-size:11px;font-weight:700">0.0003</text>
<text x="110" y="174" text-anchor="end" style="fill:var(--fg);font-size:12px;font-weight:600">RMSProp</text>
<rect x="130" y="162" width="86.7" height="18" rx="3" style="fill:var(--yellow-ink);stroke:var(--yellow-ink);stroke-width:1"/>
<text x="222.7" y="175" text-anchor="start" style="fill:var(--fg);font-size:11px;font-weight:700">26</text>
<rect x="450" y="162" width="71.5" height="18" rx="3" style="fill:var(--yellow-ink);stroke:var(--yellow-ink);stroke-width:1"/>
<text x="527.5" y="175" text-anchor="start" style="fill:var(--fg);font-size:11px;font-weight:700">0.0027</text>
<text x="110" y="201" text-anchor="end" style="fill:var(--fg);font-size:12px;font-weight:600">AdaDelta</text>
<rect x="130" y="189" width="136.7" height="18" rx="3" style="fill:var(--yellow-ink);stroke:var(--yellow-ink);stroke-width:1"/>
<text x="272.7" y="202" text-anchor="start" style="fill:var(--fg);font-size:11px;font-weight:700">41</text>
<rect x="450" y="189" width="107.8" height="18" rx="3" style="fill:var(--yellow-ink);stroke:var(--yellow-ink);stroke-width:1"/>
<text x="563.8" y="202" text-anchor="start" style="fill:var(--fg);font-size:11px;font-weight:700">0.0143</text>
<text x="110" y="228" text-anchor="end" style="fill:var(--fg);font-size:12px;font-weight:600">Adam</text>
<rect x="130" y="216" width="26.7" height="18" rx="3" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<text x="162.7" y="229" text-anchor="start" style="fill:var(--fg);font-size:11px;font-weight:700">8</text>
<rect x="450" y="216" width="114.9" height="18" rx="3" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<text x="570.9" y="229" text-anchor="start" style="fill:var(--fg);font-size:11px;font-weight:700">0.0198</text>
<text x="110" y="255" text-anchor="end" style="fill:var(--fg);font-size:12px;font-weight:600">AdaMax</text>
<rect x="130" y="243" width="16.7" height="18" rx="3" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<text x="152.7" y="256" text-anchor="start" style="fill:var(--fg);font-size:11px;font-weight:700">5</text>
<rect x="450" y="243" width="106.5" height="18" rx="3" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<text x="562.5" y="256" text-anchor="start" style="fill:var(--fg);font-size:11px;font-weight:700">0.0135</text>
<text x="110" y="282" text-anchor="end" style="fill:var(--fg);font-size:12px;font-weight:600">NAdam</text>
<rect x="130" y="270" width="23.3" height="18" rx="3" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<text x="159.3" y="283" text-anchor="start" style="fill:var(--fg);font-size:11px;font-weight:700">7</text>
<rect x="450" y="270" width="73.7" height="18" rx="3" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<text x="529.7" y="283" text-anchor="start" style="fill:var(--fg);font-size:11px;font-weight:700">0.0030</text>
<line x1="450" y1="46" x2="450" y2="295" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="130" y1="46" x2="130" y2="295" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="450" y="309" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">1e-4</text>
<text x="550" y="309" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">1e-2</text>
<text x="650" y="309" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">1</text>
</svg>
<p class="fig-cap">Same runs as the previous figure. Adam and AdaMax reach the valley floor fastest (their step is about η whatever the gradient size) but then keep jittering at roughly that step size, so their final distance (0.0198 and 0.0135) is larger than that of AdaGrad, RMSProp or momentum (0.0003 to 0.0027). NAdam is fast and fairly precise. AdaDelta starts slowly, as the notes warned, and GD with its tiny safe rate has still not crossed the valley floor after 60 steps.</p>
</div>

| Method | Tuned setting | Steps until $\lvert y\rvert<0.1$ | Avg distance at step 60 |
|---|---|---|---|
| GD | η = 0.019 | > 60 | 0.2452 |
| Momentum | η = 0.015, β = 0.8 | 24 | 0.0018 |
| NAG | η = 0.01, β = 0.9 | 21 | 0.0042 |
| AdaGrad | η = 0.2 | 13 | 0.0003 |
| RMSProp | η = 0.03, β = 0.9 | 26 | 0.0027 |
| AdaDelta | β = 0.9, ε = 1e-4 (no η) | 41 | 0.0143 |
| Adam | η = 0.1 | 8 | 0.0198 |
| AdaMax | η = 0.2 | 5 | 0.0135 |
| NAdam | η = 0.1 | 7 | 0.0030 |

**What the comparison teaches** (and what it does not):

- **GD** is capped by the steep direction ($\eta<2/100=0.02$), so it crawls along the floor: not even at $\lvert y\rvert<0.1$ after 60 steps.
- **Momentum and NAG** convert history into speed and arrive in about 21 to 24 steps, but their paths zig-zag first; NAG's brake makes it ring a little less.
- **AdaGrad, RMSProp and AdaDelta** rescale each coordinate by its own gradient history, so the ravine disappears and their paths run almost straight at the minimum. AdaDelta starts slowly (no learning rate to give it a push).
- **Adam, AdaMax and NAdam** take steps of about size $\eta$ whatever the gradient: they reach the valley floor fastest (5 to 8 steps), but that fixed step size makes them jitter around the minimum. Pairing them with a decaying schedule (§5.8) is the standard cure.
- This is one tuned quadratic. On real networks the ranking changes with the data and the tuning, so use the table to understand *how* each method behaves, not to crown a winner.

**Run it yourself.** The three most important updates in plain Python, on the same valley (no libraries needed):

```python
import math

def gd(x, y, gx, gy, s, t, eta=0.019):
    return x - eta * gx, y - eta * gy

def momentum(x, y, gx, gy, s, t, eta=0.015, beta=0.8):
    s["ux"] = beta * s.get("ux", 0) + gx          # velocity = beta * old velocity + gradient
    s["uy"] = beta * s.get("uy", 0) + gy
    return x - eta * s["ux"], y - eta * s["uy"]

def adam(x, y, gx, gy, s, t, eta=0.1, b1=0.9, b2=0.999, eps=1e-8):
    new = []
    for k, g, w in (("x", gx, x), ("y", gy, y)):
        s["m" + k] = b1 * s.get("m" + k, 0) + (1 - b1) * g        # first moment
        s["v" + k] = b2 * s.get("v" + k, 0) + (1 - b2) * g * g    # second moment
        m_hat = s["m" + k] / (1 - b1 ** t)                         # bias correction
        v_hat = s["v" + k] / (1 - b2 ** t)
        new.append(w - eta * m_hat / (math.sqrt(v_hat) + eps))
    return new

for name, step in (("GD", gd), ("Momentum", momentum), ("Adam", adam)):
    x, y, s = 0.3, 0.85, {}                  # start point
    for t in range(1, 61):
        x, y = step(x, y, 100 * x, y, s, t)  # gradient of 0.5*(100*x**2 + y**2)
        if t in (10, 30, 60):
            print(name, t, round(y, 3))
```

| Method | $y$ at step 10 | $y$ at step 30 | $y$ at step 60 |
|---|---|---|---|
| GD | 0.702 | 0.478 | 0.269 |
| Momentum | 0.489 | 0.032 | -0.002 |
| Adam | -0.046 | 0.06 | 0.001 |

(The target is $y=0$; Adam is quick but, as expected, hovers around the floor.)

---

## 5.10 Week-5 exam toolkit & practice set

**Diagram — Week 5 at a glance**

```mermaid
flowchart TD
  P(("One η for all<br/>sparse vs dense")):::warn --> AG(("AdaGrad<br/>v += g²")):::q
  AG -- "rate only falls" --> RP(("RMSProp<br/>v = βv+(1−β)g²")):::q
  RP -- "no η" --> AD(("AdaDelta<br/>√u / √v")):::core
  RP -- "+ momentum<br/>+ bias corr." --> AM(("Adam")):::good
  RP -- "L∞" --> MP(("MaxProp")):::core
  AM -- "L∞" --> AX(("AdaMax")):::core
  AM -- "+ Nesterov" --> NA(("NAdam")):::good
  P --> SC(("Schedules:<br/>decay · warm-up ·<br/>cyclic · cosine · line search")):::q
  classDef core fill:#E6ECF5,stroke:#1F3A60,stroke-width:3px,color:#1F3A60,font-weight:bold
  classDef good fill:#E3F1EE,stroke:#14645A,stroke-width:3px,color:#14645A,font-weight:bold
  classDef q fill:#EEE8F5,stroke:#5A3C82,stroke-width:3px,color:#5A3C82,font-weight:bold
  classDef warn fill:#F6E6E6,stroke:#962828,stroke-width:3px,color:#962828,font-weight:bold
```

### 5.10.1 Recognition rules

| See | Think |
|---|---|
| AdaGrad first step | effective rate $\eta/\lvert g_1\rvert$; reduced by $\sqrt{v}$ |
| "rate only decreases" | AdaGrad; "can increase" ⇒ RMSProp / AdaDelta |
| "no learning rate" | AdaDelta; "max / $L^\infty$" ⇒ AdaMax |
| Adam first step | $\eta\,\text{sign}(g)$ (with correction) |
| stuck at a saddle with decaying $\eta$ | cyclical / cosine restarts |
| sparse vs dense features under plain GD | sparse weights are updated more slowly (gradient ∝ input) |
| "adaptive learning rate" multi-select | AdaGrad, RMSProp, AdaDelta, Adam, AdaMax, MaxProp, NAdam; **not** SGD, momentum, NAG, step/exp decay, cosine |
| "oscillates around the minimum" | momentum, NAG, RMSProp, Adam; **not** AdaGrad |
| AdaGrad trace | $v_t$ includes the current $g_t^2$; first step $=\eta\,\mathrm{sign}(g_0)$ |
| AdaDelta statements | numerator = past **updates**; no $\eta$; $v$ grows in steep regions |
| Adam without bias correction | first steps several times too large ($3.16\eta$ at $t=1$) |
| "RMSProp + momentum" | Adam; "Adam + Nesterov" ⇒ NAdam |
| "max of past gradients" | $u=\max(\beta u,\vert g\vert )$: MaxProp (RMSProp) / AdaMax (Adam); step $\le\eta$ |
| line search with candidates | largest η satisfying $J(w-\eta g)\le J(w)-c\eta\lVert g\rVert^2$ |
| warm restarts / cyclical | escape sharp minima / saddles; global, not per-parameter |

### 5.10.2 Formula sheet

| Formula | Method |
|---|---|
| $v\mathrel{+}=g^2$, step $\eta g/\sqrt{v+\epsilon}$ | AdaGrad |
| $v=\beta v+(1-\beta)g^2$ | RMSProp |
| $\Delta w=-\frac{\sqrt{u_{t-1}+\epsilon}}{\sqrt{v_t+\epsilon}}g$ | AdaDelta |
| $\hat m=\frac m{1-\beta_1^t}$, $\hat v=\frac v{1-\beta_2^t}$, step $\frac{\eta\hat m}{\sqrt{\hat v}+\epsilon}$ | Adam |
| $v=\max(\beta_2v,\lvert g\rvert)$ | AdaMax |
| $\eta_{\min}+\frac{\eta_{\max}-\eta_{\min}}2(1+\cos\frac{\pi(t\bmod(T+1))}{T})$ | cosine restarts |
| $\frac{\partial\mathcal L}{\partial w_i}\propto x_i$ | why sparse features starve |
| $u_t=\max(\beta u_{t-1},\vert g_t\vert )$, step $\eta g/u$ | MaxProp |
| $u_t=\max(\beta_2u_{t-1},\vert g_t\vert )$, step $\eta\hat m/u$ | AdaMax |
| $w\leftarrow w-\frac{\eta}{\sqrt{\hat v}+\epsilon}\big(\beta_1\hat m_t+\frac{(1-\beta_1)g_t}{1-\beta_1^t}\big)$ | NAdam |
| $\vert \Delta w_0\vert =\sqrt\epsilon/\sqrt{1-\beta}$ | AdaDelta's first step |
| $J(w-\eta g)\le J(w)-c\eta\lVert g\rVert^2$ | backtracking (Armijo) |
| $\eta_t=\eta_{\max}t/k$, $t\le k$ | linear warm-up |

### 5.10.3 Practice set

1. AdaGrad with gradients 3 then 4, $\eta=1$: effective rates at steps 1 and 2?
2. RMSProp with $\beta=0.99$: how many times larger than $\eta$ is the first step?
3. Adam with $\beta_1=0.9$: bias-correction divisor for $m$ at $t=3$?
4. Cosine annealing, $\eta_{\max}=0.2$, $\eta_{\min}=0$, $T=100$: $\eta$ at $t=25$ and $t=101$?
5. Plain GD on a sigmoid neuron: $x_1$ is non-zero in every example, $x_2$ in 1 example out of 20. Which weight's gradient is zero more often, and how would AdaGrad change the picture?
6. AdaGrad on $\mathcal L=w^2$ with $\eta=0.5$, $w_0=4$ (paper convention: $v_t$ includes $g_t^2$). Find $w_1$, $v_1$ and $w_2$.
7. RMSProp, $\beta=0.8$, $\eta_0=0.02$, $\epsilon=0$, gradients $5,0,0$. Effective rate at iterations 1 and 3. Does it rise or fall?
8. AdaDelta with $\beta=0.9$, $\epsilon=10^{-4}$. Size of the very first step? Does it depend on the gradient?
9. Adam, constant gradient $g=2$, $\beta_1=0.9$, $\beta_2=0.999$, no bias correction. First step as a multiple of η? With correction?
10. MaxProp, $\beta=0.9$, $\eta=0.1$, gradients $1,\ 10,\ 1,\ 1$. Steps at each iteration. Compare with RMSProp's step at iteration 2 ($\beta=0.9$, $v_0=0$).
11. NAdam's first step on $\mathcal L=w^2$ from $w_0=1$ with $\eta=0.1$, $\beta_1=0.9$, $\beta_2=0.999$. Compare with Adam's.
12. Backtracking: $J(w)=(w-3)^2$, $w=0$, $c=0.5$, candidates $\eta=1,0.5,0.25$. Which η is chosen?
13. Multi-select: which have a per-parameter learning rate? (a) NAG (b) RMSProp (c) cosine annealing (d) AdaDelta (e) MaxProp (f) step decay.
14. Creative: your Adam run makes good progress, then the training loss rattles up and down without improving. Give two different fixes from this week and the reason each works.

### 5.10.4 Answers

1. $1/3$ and $1/\sqrt{9+16}=1/5$.
2. $1/\sqrt{0.01}=10$.
3. $1-0.9^3=0.271$.
4. $0.1(1+\cos\tfrac\pi4)=0.1707$; $t=101$ restarts at $0.2$.
5. $w_2$'s gradient is zero in 19 of 20 examples (it is proportional to $x_2$). AdaGrad keeps $v_2$ small, so when $x_2$ appears $w_2$ takes a large step (first one $=\eta\,\mathrm{sign}(g)$).
6. $g_0=8$, $v_0=64$, $w_1=4-0.5\cdot8/8=3.5$; $g_1=7$, $v_1=64+49=113$; $w_2=3.5-0.5\cdot7/\sqrt{113}=3.5-0.329=3.171$.
7. $v_1=0.2\cdot25=5\Rightarrow0.02/\sqrt5=0.00894$; $v_3=5\cdot0.8^2=3.2\Rightarrow0.02/\sqrt{3.2}=0.0112$. It **rises**.
8. $\sqrt{10^{-4}}/\sqrt{0.1}=0.01/0.316=0.0316$, independent of the gradient.
9. $m_1=0.2$, $v_1=0.004$: $0.2/\sqrt{0.004}=3.16\eta$ (same ratio as for $g=1$: the scale of $g$ cancels). With correction exactly $\eta$.
10. $u=1,10,9,8.1$: steps $0.1,\ 0.1,\ 0.0111,\ 0.0123$. RMSProp at iteration 2: $v=0.9\cdot0.1+0.1\cdot100=10.09$, step $0.1\cdot10/3.18=0.315$, three times η.
11. NAdam: $0.1\cdot(0.9\cdot2+0.1\cdot2/0.1)/2=0.19$, so $w_1=0.81$. Adam: $0.1$, so $w_1=0.9$.
12. $g=-6$, $\lVert g\rVert^2=36$, $J(0)=9$. $\eta=1$: $J(6)=9$ vs $9-18=-9$ ✗. $\eta=0.5$: $J(3)=0$ vs $9-9=0$ ✓. Chosen: $\eta=0.5$.
13. (b), (d), (e).
14. (i) Add a decaying or cosine schedule on η (Adam's step is about η whatever the gradient, so it keeps jittering at that size until η shrinks). (ii) Reduce-on-plateau: halve η when validation loss stalls. Also possible: a larger batch (less gradient noise) or AMS-style / smaller β₂ choices, but the schedule is the course answer.

### 5.10.5 Worked solutions, line by line

**Q4.** Cosine annealing with $\eta_{\max}=0.2$, $\eta_{\min}=0$, $T=100$.

| Line | Calculation | Result |
|---|---|---|
| $t=25$ | $\cos\frac{\pi\cdot25}{100}=\cos\frac\pi4=0.7071$ | |
| | $\eta=0+\frac{0.2}{2}(1+0.7071)$ | $0.1707$ |
| $t=101$ | $101\bmod(T+1)=101\bmod101=0$, so $\cos0=1$ | restart: $\eta=0.2$ |

**Q6.** AdaGrad on $\mathcal L=w^2$, $\eta=0.5$, $w_0=4$.

| Line | Calculation | Result |
|---|---|---|
| 1 | $g_0=2\times4$ | 8 |
| 2 | $v_0=0+8^2$ | 64 |
| 3 | $w_1=4-0.5\times8/\sqrt{64}$ | 3.5 (first step $=\eta\,\mathrm{sign}\,g$ ✓) |
| 4 | $g_1=2\times3.5$ | 7 |
| 5 | $v_1=64+49$ | 113 |
| 6 | $w_2=3.5-0.5\times7/10.630$ | 3.171 |

**Q10.** MaxProp vs RMSProp on a spike.

| $t$ | $g$ | MaxProp $u=\max(0.9u,\vert g\vert )$ | MaxProp step $0.1g/u$ | RMSProp $v=0.9v+0.1g^2$ | RMSProp step $0.1g/\sqrt v$ |
|---|---|---|---|---|---|
| 1 | 1 | 1 | 0.1 | 0.1 | 0.316 |
| 2 | 10 | 10 | 0.1 | 10.09 | 0.315 |
| 3 | 1 | 9 | 0.0111 | 9.181 | 0.033 |
| 4 | 1 | 8.1 | 0.0123 | 8.363 | 0.035 |

The max-based step never exceeds η = 0.1; both methods become cautious for several steps after the spike, because they remember it.

**Q12.**

| Line | Calculation | Result |
|---|---|---|
| 1 | $g=J'(0)=2(0-3)$ | $-6$ |
| 2 | $\eta=1$: $w-\eta g=6$, $J=9$; bound $9-0.5\cdot1\cdot36=-9$ | $9>-9$ ✗ |
| 3 | $\eta=0.5$: $w-\eta g=3$, $J=0$; bound $9-0.5\cdot0.5\cdot36=0$ | $0\le0$ ✓ stop |
| 4 | chosen step | $\eta=0.5$ (it lands on the minimum) |

### 5.10.6 Reasoning drills (new variants the exam can throw)

These have no past-paper twin. Each tests whether you understand *why* a method behaves as it does, not just its formula.

1. **"Gradients are scaled by 1000 (the loss was multiplied by 1000). Which optimisers' steps change?"** SGD, momentum, NAG: steps ×1000. AdaGrad, RMSProp, Adam (after the first step), AdaMax, MaxProp: essentially unchanged, because numerator and denominator both scale by 1000. AdaDelta: unchanged as well (its numerator is built from updates). *Reason:* dividing by a gradient norm makes the step scale-free.
2. **"A weight's gradient is exactly 0 for 50 steps, then 1. Rank AdaGrad, RMSProp and MaxProp by the size of the first non-zero step."** AdaGrad's rate stays where it was. RMSProp's $v$ has decayed by $\beta^{50}$, so its step can be huge. MaxProp's $u$ resets to $|g|=1$, so its step is exactly η.
3. **"Adam with $\beta_1=0$."** It becomes RMSProp with bias correction on $v$. **"Adam with $\beta_2\to1$ and no correction."** The denominator barely moves from 0 for a long time, so the early steps explode.
4. **"Why does NAdam's first step exceed Adam's?"** Its numerator adds the momentum the next step will certainly carry ($\beta_1\hat m_t$) to the bias-corrected current gradient, so it moves roughly $1+\beta_1$ times further at $t=1$.
5. **"Can AdaGrad diverge on a convex quadratic?"** No. Every step is at most η in size (because $v_t\ge g_t^2$), and the effective rate $\eta/\sqrt{v_t}$ only falls, so after a few steps it drops below the stability limit $2/\lambda$ of Week 4 and the iterates converge. A huge η can make the first few steps overshoot, but it cannot make the error grow forever.
