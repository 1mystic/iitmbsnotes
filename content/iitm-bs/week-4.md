---
title: Week 4 (GD Variants: Momentum, NAG, Stochastic & Mini-batch GD)
summary: Week 4 from first principles: an exact analysis of GD on a quadratic, momentum, Nesterov accelerated gradient, stochastic and mini-batch gradient descent, and choosing the learning rate. Adaptive methods and schedules continue in Week 5.
tags: [deep-learning, quiz-1, week-4]
color: blue
order: 4
---

# Deep Learning : Illustrated Notes for Week 4

## Contents

- **Week 4 — GD variants: momentum, NAG, stochastic and mini-batch GD** ✓
  - 4.0 Week-4 map
  - 4.1 GD on a quadratic: exact analysis
  - 4.2 Momentum-based GD
  - 4.3 Nesterov accelerated gradient
  - 4.4 Stochastic and mini-batch GD
  - 4.5 Week-4 exam toolkit & practice set

> [!NOTE]
> The adaptive-learning-rate methods (AdaGrad, RMSProp, AdaDelta, Adam, AdaMax, NAdam), the learning-rate schedules and the all-optimiser comparison that used to be §4.5–§4.7 have moved to **Week 5**, where the course lesson plan puts them.

---


## 4.0 Week-4 map

**[Intuition]** Backprop (Week 3) tells us the gradient. Week 4 is about **what to do with it**. Plain gradient descent has three weaknesses, and each family of methods fixes one:

| Weakness of plain GD | Fix |
|---|---|
| crawls on gentle slopes and plateaus | **momentum**, **NAG** (use gradient history) |
| one exact gradient needs the whole dataset | **stochastic / mini-batch GD** |
| one learning rate for all directions | **adaptive** methods (AdaGrad, RMSProp, AdaDelta, Adam, …) and **schedules** (Week 5) |

```mermaid
flowchart LR
  GD(("Vanilla<br/>GD")):::core --> M(("Momentum")):::good
  M --> N(("NAG")):::good
  GD --> S(("SGD /<br/>mini-batch")):::core
  GD --> AG(("AdaGrad")):::q
  AG --> RP(("RMSProp")):::q
  RP --> AD(("AdaDelta")):::q
  RP --> AM(("Adam")):::warn
  M --> AM
  AM --> AX(("AdaMax")):::q
  AM --> NA(("NAdam")):::q
  N --> NA
  classDef core fill:#E6ECF5,stroke:#1F3A60,stroke-width:3px,color:#1F3A60,font-weight:bold
  classDef good fill:#E3F1EE,stroke:#14645A,stroke-width:3px,color:#14645A,font-weight:bold
  classDef q fill:#EEE8F5,stroke:#5A3C82,stroke-width:3px,color:#5A3C82,font-weight:bold
  classDef warn fill:#F6E6E6,stroke:#962828,stroke-width:3px,color:#962828,font-weight:bold
```

> [!TIP]
> **Everyday pictures for the whole week.**
> - **Gradient descent is a hiker in thick fog**, feeling the slope under their boots and stepping downhill.
> - **Momentum is a heavy ball**: it keeps rolling the way it was already going, so it speeds up on long slopes (and can roll past the bottom).
> - **NAG is the ball peeking ahead** before it commits, so it brakes earlier.
> - **SGD and mini-batches are asking a few locals for directions** instead of surveying the whole country: cheaper, a little noisy.
> - **Adaptive methods (Week 5) are different shoes for different terrain**: small careful steps on cliffs, big strides on flat ground.
> - **Schedules (Week 5) are a walking plan**: stride out at the start, slow down near the goal.

**How to read this week.** Each section answers one weakness of plain GD, in this order: how GD behaves on a bowl (§4.1), fixes that use gradient history (§4.2 and §4.3) and the cost of computing the gradient on all the data (§4.4). Per-parameter rates (adaptive methods), rates that change over time (schedules) and the race of every optimiser on one problem follow in Week 5. Each method comes with an animated plot, a line-by-line example and a "try it yourself". Whenever a formula looks heavy, rerun it on the one-dimensional bowl $\mathcal L=w^2$ first.

---

## 4.1 Gradient descent on a quadratic: an exact analysis

### 4.1.1 One dimension

Near any minimum $w^*$ a smooth loss looks like a bowl: $\mathcal L(w)\approx\tfrac\lambda2(w-w^*)^2$, where $\lambda$ is the **curvature**. Then $\mathcal L'(w)=\lambda(w-w^*)$, and for the error $e_t=w_t-w^*$:

$$e_{t+1}=e_t-\eta\lambda e_t=(1-\eta\lambda)\,e_t\quad\Longrightarrow\quad e_t=(1-\eta\lambda)^t e_0.$$

Everything depends on the **iteration factor** $r=1-\eta\lambda$:

| Range of $\eta$ | $r$ | Behaviour |
|---|---|---|
| $0<\eta<1/\lambda$ | $0<r<1$ | monotone convergence |
| $\eta=1/\lambda$ | $0$ | exact minimum in one step |
| $1/\lambda<\eta<2/\lambda$ | $-1<r<0$ | oscillating convergence |
| $\eta=2/\lambda$ | $-1$ | bounces forever |
| $\eta>2/\lambda$ | $r<-1$ | oscillating **divergence** |

**Rule:** GD on a bowl of curvature $\lambda$ converges iff $0<\eta<2/\lambda$. For $\mathcal L=cw^2$, $\lambda=2c$.

**Line by line.** Take the simplest bowl, $\mathcal L=w^2$ (so $\lambda=2$), start at $w_0=1$ and run four steps for five learning rates. Every step just multiplies the error by $r=1-2\eta$:

| $\eta$ | $r=1-2\eta$ | $w_1$ | $w_2$ | $w_3$ | $w_4$ | Behaviour |
|---|---|---|---|---|---|---|
| 0.1 | 0.8 | 0.8 | 0.64 | 0.512 | 0.410 | monotone convergence |
| 0.5 | 0 | 0 | 0 | 0 | 0 | exact in one step ($\eta=1/\lambda$) |
| 0.75 | −0.5 | −0.5 | 0.25 | −0.125 | 0.0625 | oscillating convergence |
| 1.0 | −1 | −1 | 1 | −1 | 1 | bounces forever |
| 1.1 | −1.2 | −1.2 | 1.44 | −1.728 | 2.074 | oscillating divergence |

<div class="fig" role="img" aria-label="Five small plots of the gradient descent error for increasing learning rates">
<svg viewBox="0 0 700 228" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="99" y="24" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:700">η = 0.1</text>
<text x="99" y="40" text-anchor="middle" style="fill:var(--muted);font-size:11.5px;font-weight:400">r = 0.8</text>
<line x1="40" y1="163.4" x2="158" y2="163.4" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="40" y1="116" x2="158" y2="116" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="40" y1="68.6" x2="158" y2="68.6" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="40" y1="56" x2="40" y2="176" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="158" y1="56" x2="158" y2="176" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="40" y1="116" x2="158" y2="116" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="40" y1="176" x2="158" y2="176" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="40" y1="56" x2="40" y2="176" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="40" y="191" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="158" y="191" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">7</text><text x="33" y="167.4" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">-3</text><text x="33" y="120" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="33" y="72.6" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">3</text>
<polyline points="40,100.2 56.9,103.4 73.7,105.9 90.6,107.9 107.4,109.5 124.3,110.8 141.1,111.9 158,112.7" fill="none" style="stroke:var(--green-ink);stroke-width:2.5;stroke-linejoin:round"/>
<circle cx="40" cy="100.2" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="56.9" cy="103.4" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="73.7" cy="105.9" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="90.6" cy="107.9" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="107.4" cy="109.5" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="124.3" cy="110.8" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="141.1" cy="111.9" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="158" cy="112.7" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle r="5" style="fill:var(--fg)"><animateMotion dur="7.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.8;1" path="M40,100.2 L56.9,103.4 L73.7,105.9 L90.6,107.9 L107.4,109.5 L124.3,110.8 L141.1,111.9 L158,112.7"/></circle>
<text x="99" y="198" text-anchor="middle" style="fill:var(--green-ink);font-size:11px;font-weight:700">monotone</text>
<text x="99" y="214" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">time t →</text>
<text x="233" y="24" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:700">η = 0.5</text>
<text x="233" y="40" text-anchor="middle" style="fill:var(--muted);font-size:11.5px;font-weight:400">r = 0</text>
<line x1="174" y1="163.4" x2="292" y2="163.4" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="174" y1="116" x2="292" y2="116" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="174" y1="68.6" x2="292" y2="68.6" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="174" y1="56" x2="174" y2="176" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="292" y1="56" x2="292" y2="176" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="174" y1="116" x2="292" y2="116" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="174" y1="176" x2="292" y2="176" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="174" y1="56" x2="174" y2="176" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="174" y="191" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="292" y="191" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">7</text><text x="167" y="167.4" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">-3</text><text x="167" y="120" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="167" y="72.6" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">3</text>
<polyline points="174,100.2 190.9,116 207.7,116 224.6,116 241.4,116 258.3,116 275.1,116 292,116" fill="none" style="stroke:var(--green-ink);stroke-width:2.5;stroke-linejoin:round"/>
<circle cx="174" cy="100.2" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="190.9" cy="116" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="207.7" cy="116" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="224.6" cy="116" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="241.4" cy="116" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="258.3" cy="116" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="275.1" cy="116" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="292" cy="116" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle r="5" style="fill:var(--fg)"><animateMotion dur="7.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.8;1" path="M174,100.2 L190.9,116 L207.7,116 L224.6,116 L241.4,116 L258.3,116 L275.1,116 L292,116"/></circle>
<text x="233" y="198" text-anchor="middle" style="fill:var(--green-ink);font-size:11px;font-weight:700">exact in 1 step</text>
<text x="233" y="214" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">time t →</text>
<text x="367" y="24" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:700">η = 0.75</text>
<text x="367" y="40" text-anchor="middle" style="fill:var(--muted);font-size:11.5px;font-weight:400">r = -0.5</text>
<line x1="308" y1="163.4" x2="426" y2="163.4" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="308" y1="116" x2="426" y2="116" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="308" y1="68.6" x2="426" y2="68.6" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="308" y1="56" x2="308" y2="176" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="426" y1="56" x2="426" y2="176" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="308" y1="116" x2="426" y2="116" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="308" y1="176" x2="426" y2="176" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="308" y1="56" x2="308" y2="176" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="308" y="191" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="426" y="191" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">7</text><text x="301" y="167.4" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">-3</text><text x="301" y="120" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="301" y="72.6" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">3</text>
<polyline points="308,100.2 324.9,123.9 341.7,112.1 358.6,118 375.4,115 392.3,116.5 409.1,115.8 426,116.1" fill="none" style="stroke:var(--green-ink);stroke-width:2.5;stroke-linejoin:round"/>
<circle cx="308" cy="100.2" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="324.9" cy="123.9" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="341.7" cy="112.1" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="358.6" cy="118" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="375.4" cy="115" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="392.3" cy="116.5" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="409.1" cy="115.8" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="426" cy="116.1" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle r="5" style="fill:var(--fg)"><animateMotion dur="7.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.8;1" path="M308,100.2 L324.9,123.9 L341.7,112.1 L358.6,118 L375.4,115 L392.3,116.5 L409.1,115.8 L426,116.1"/></circle>
<text x="367" y="198" text-anchor="middle" style="fill:var(--green-ink);font-size:11px;font-weight:700">zig-zag, shrinks</text>
<text x="367" y="214" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">time t →</text>
<text x="501" y="24" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:700">η = 1</text>
<text x="501" y="40" text-anchor="middle" style="fill:var(--muted);font-size:11.5px;font-weight:400">r = -1</text>
<line x1="442" y1="163.4" x2="560" y2="163.4" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="442" y1="116" x2="560" y2="116" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="442" y1="68.6" x2="560" y2="68.6" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="442" y1="56" x2="442" y2="176" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="560" y1="56" x2="560" y2="176" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="442" y1="116" x2="560" y2="116" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="442" y1="176" x2="560" y2="176" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="442" y1="56" x2="442" y2="176" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="442" y="191" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="560" y="191" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">7</text><text x="435" y="167.4" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">-3</text><text x="435" y="120" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="435" y="72.6" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">3</text>
<polyline points="442,100.2 458.9,131.8 475.7,100.2 492.6,131.8 509.4,100.2 526.3,131.8 543.1,100.2 560,131.8" fill="none" style="stroke:var(--yellow-ink);stroke-width:2.5;stroke-linejoin:round"/>
<circle cx="442" cy="100.2" r="3.2" style="fill:var(--yellow-ink);stroke:var(--yellow-ink);stroke-width:1"/>
<circle cx="458.9" cy="131.8" r="3.2" style="fill:var(--yellow-ink);stroke:var(--yellow-ink);stroke-width:1"/>
<circle cx="475.7" cy="100.2" r="3.2" style="fill:var(--yellow-ink);stroke:var(--yellow-ink);stroke-width:1"/>
<circle cx="492.6" cy="131.8" r="3.2" style="fill:var(--yellow-ink);stroke:var(--yellow-ink);stroke-width:1"/>
<circle cx="509.4" cy="100.2" r="3.2" style="fill:var(--yellow-ink);stroke:var(--yellow-ink);stroke-width:1"/>
<circle cx="526.3" cy="131.8" r="3.2" style="fill:var(--yellow-ink);stroke:var(--yellow-ink);stroke-width:1"/>
<circle cx="543.1" cy="100.2" r="3.2" style="fill:var(--yellow-ink);stroke:var(--yellow-ink);stroke-width:1"/>
<circle cx="560" cy="131.8" r="3.2" style="fill:var(--yellow-ink);stroke:var(--yellow-ink);stroke-width:1"/>
<circle r="5" style="fill:var(--fg)"><animateMotion dur="7.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.8;1" path="M442,100.2 L458.9,131.8 L475.7,100.2 L492.6,131.8 L509.4,100.2 L526.3,131.8 L543.1,100.2 L560,131.8"/></circle>
<text x="501" y="198" text-anchor="middle" style="fill:var(--yellow-ink);font-size:11px;font-weight:700">bounces forever</text>
<text x="501" y="214" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">time t →</text>
<text x="635" y="24" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:700">η = 1.1</text>
<text x="635" y="40" text-anchor="middle" style="fill:var(--muted);font-size:11.5px;font-weight:400">r = -1.2</text>
<line x1="576" y1="163.4" x2="694" y2="163.4" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="576" y1="116" x2="694" y2="116" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="576" y1="68.6" x2="694" y2="68.6" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="576" y1="56" x2="576" y2="176" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="694" y1="56" x2="694" y2="176" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="576" y1="116" x2="694" y2="116" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="576" y1="176" x2="694" y2="176" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="576" y1="56" x2="576" y2="176" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="576" y="191" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="694" y="191" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">7</text><text x="569" y="167.4" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">-3</text><text x="569" y="120" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="569" y="72.6" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">3</text>
<polyline points="576,100.2 592.9,134.9 609.7,93.3 626.6,143.3 643.4,83.3 660.3,155.3 677.1,68.9 694,172.6" fill="none" style="stroke:var(--red-ink);stroke-width:2.5;stroke-linejoin:round"/>
<circle cx="576" cy="100.2" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="592.9" cy="134.9" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="609.7" cy="93.3" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="626.6" cy="143.3" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="643.4" cy="83.3" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="660.3" cy="155.3" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="677.1" cy="68.9" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="694" cy="172.6" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle r="5" style="fill:var(--fg)"><animateMotion dur="7.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.8;1" path="M576,100.2 L592.9,134.9 L609.7,93.3 L626.6,143.3 L643.4,83.3 L660.3,155.3 L677.1,68.9 L694,172.6"/></circle>
<text x="635" y="198" text-anchor="middle" style="fill:var(--red-ink);font-size:11px;font-weight:700">zig-zag, grows</text>
<text x="635" y="214" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">time t →</text>
</svg>
<p class="fig-cap">The error after t steps is rᵗ·e₀ with r = 1 − ηλ (here L = w², λ = 2, so r = 1 − 2η). The sign of r decides whether the error zig-zags; its size decides whether it shrinks. Only |r| < 1, i.e. 0 < η < 2/λ = 1, converges.</p>
</div>

<details>
<summary><b>Try it yourself</b>: which η finds the minimum of L = 5w² in exactly one step?</summary>

The curvature is $\lambda=2c=10$, and the one-step rate is $\eta=1/\lambda=0.1$. Check: $w_1=w_0-\eta\cdot10w_0=w_0(1-1)=0$.

</details>

### 4.1.2 Several dimensions: ill-conditioning

For $\mathcal L=\tfrac12\sum_i\lambda_i w_i^2$, each coordinate has its own factor $1-\eta\lambda_i$.

- One $\eta$ must satisfy $\eta<2/\lambda_{\max}$ (the **steepest** direction).
- Then the **flattest** direction crawls with factor $1-\eta\lambda_{\min}\approx1$.
- Result: **zig-zag** across the steep walls while inching along the valley floor.

**[Ex]** *End-term.* $f(x,y)=\tfrac12(25x^2+y^2)$ from $(1,1)$, $\eta=0.1$.

- $\nabla f=(25x,\ y)=(25,1)$.
- $x_1=1-2.5=-1.5$, $y_1=1-0.1=0.9$, so $x_1+y_1=\mathbf{-0.6}$.
- Factors: $r_x=1-0.1(25)=-1.5$ (**diverges**: $1,-1.5,2.25,-3.375,\dots$); $r_y=0.9$ (converges).
- Largest safe rate: $\eta<2/25=0.08$. Even at $\eta=0.07$, $y$ still shrinks only by 0.93 per step.

**Line by line** for the end-term function, once with a rate that is too big and once with a safe one. Each coordinate has its own factor, $r_x=1-25\eta$ and $r_y=1-\eta$:

| step $t$ | $\eta=0.1$: $x_t$ | $y_t$ | $\eta=0.07$: $x_t$ | $y_t$ |
|---|---|---|---|---|
| 0 | 1 | 1 | 1 | 1 |
| 1 | −1.5 | 0.9 | −0.75 | 0.93 |
| 2 | 2.25 | 0.81 | 0.5625 | 0.865 |
| 3 | −3.375 | 0.729 | −0.4219 | 0.804 |
| 4 | 5.063 | 0.656 | 0.3164 | 0.748 |

With $\eta=0.1$ the factors are $r_x=-1.5$ (growing) and $r_y=0.9$; with $\eta=0.07$ they are $r_x=-0.75$ and $r_y=0.93$.

<div class="fig" role="img" aria-label="Contour plot of an elongated bowl with the gradient descent zig-zag path, and x and y over time">
<svg viewBox="0 0 700 290" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="185" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">η = 0.07 (safe): path on f = ½(25x² + y²)</text>
<line x1="50" y1="227.8" x2="320" y2="227.8" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="50" y1="153.7" x2="320" y2="153.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="50" y1="79.6" x2="320" y2="79.6" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="62.3" y1="50" x2="62.3" y2="250" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="185" y1="50" x2="185" y2="250" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="307.7" y1="50" x2="307.7" y2="250" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="50" y1="250" x2="320" y2="250" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="50" y1="50" x2="50" y2="250" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="62.3" y="265" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">-1</text><text x="185" y="265" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="307.7" y="265" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1</text><text x="43" y="231.8" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="43" y="157.7" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.5</text><text x="43" y="83.6" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<polygon points="189.9,227.8 189.9,224.6 189.8,221.5 189.7,218.5 189.5,215.5 189.2,212.7 188.9,210.1 188.6,207.7 188.2,205.5 187.8,203.5 187.4,201.9 186.9,200.5 186.4,199.4 185.9,198.7 185.4,198.2 184.9,198.2 184.3,198.4 183.8,199 183.3,199.9 182.9,201.1 182.4,202.7 182,204.5 181.6,206.5 181.2,208.9 180.9,211.4 180.6,214.1 180.4,217 180.3,220 180.2,223.1 180.1,226.2 180.1,229.4 180.2,232.5 180.3,235.6 180.4,238.6 180.6,241.4 180.9,244.2 181.2,246.7 181.6,249 182,251.1 182.4,252.9 182.9,254.4 183.3,255.7 183.8,256.6 184.3,257.1 184.9,257.4 185.4,257.3 185.9,256.9 186.4,256.1 186.9,255.1 187.4,253.7 187.8,252 188.2,250.1 188.6,247.9 188.9,245.4 189.2,242.8 189.5,240 189.7,237.1 189.8,234 189.9,230.9 189.9,227.8" fill="none" style="stroke:var(--line-strong);stroke-width:1.2"/>
<polygon points="196,227.8 195.9,220.7 195.7,213.8 195.4,207 195,200.4 194.5,194.1 193.8,188.3 193.1,182.8 192.2,177.9 191.3,173.6 190.3,169.8 189.3,166.7 188.2,164.3 187,162.7 185.9,161.7 184.7,161.5 183.5,162.1 182.4,163.4 181.3,165.5 180.2,168.2 179.2,171.6 178.2,175.7 177.3,180.3 176.5,185.5 175.9,191.2 175.3,197.2 174.8,203.7 174.4,210.3 174.2,217.2 174,224.3 174,231.3 174.2,238.3 174.4,245.2 174.8,251.9 175.3,258.3 175.9,264.4 176.5,270.1 177.3,275.2 178.2,279.9 179.2,283.9 180.2,287.4 181.3,290.1 182.4,292.1 183.5,293.4 184.7,294 185.9,293.8 187,292.9 188.2,291.2 189.3,288.8 190.3,285.7 191.3,282 192.2,277.6 193.1,272.7 193.8,267.3 194.5,261.4 195,255.2 195.4,248.6 195.7,241.8 195.9,234.8 196,227.8" fill="none" style="stroke:var(--line-strong);stroke-width:1.2"/>
<polygon points="204,227.8 203.9,215.6 203.6,203.5 203.1,191.7 202.3,180.4 201.4,169.5 200.3,159.3 199,149.9 197.5,141.4 195.9,133.9 194.2,127.4 192.4,122.1 190.5,117.9 188.5,115 186.5,113.4 184.5,113.1 182.5,114 180.5,116.3 178.6,119.8 176.7,124.6 174.9,130.5 173.3,137.5 171.7,145.6 170.4,154.5 169.2,164.3 168.1,174.9 167.3,186 166.7,197.6 166.2,209.5 166,221.7 166,233.9 166.2,246 166.7,258 167.3,269.6 168.1,280.7 169.2,291.2 170.4,301 171.7,310 173.3,318 174.9,325.1 176.7,331 178.6,335.7 180.5,339.3 182.5,341.5 184.5,342.5 186.5,342.2 188.5,340.5 190.5,337.6 192.4,333.5 194.2,328.2 195.9,321.7 197.5,314.1 199,305.6 200.3,296.2 201.4,286 202.3,275.2 203.1,263.8 203.6,252 203.9,240 204,227.8" fill="none" style="stroke:var(--line-strong);stroke-width:1.2"/>
<polygon points="216,227.8 215.9,207.9 215.3,188.2 214.5,168.9 213.3,150.3 211.7,132.6 209.9,116 207.8,100.7 205.4,86.8 202.8,74.4 200,63.9 197.1,55.1 194,48.4 190.8,43.6 187.5,41 184.2,40.4 180.9,42 177.6,45.7 174.5,51.5 171.4,59.3 168.5,68.9 165.8,80.4 163.3,93.5 161.1,108.2 159.1,124.2 157.4,141.4 156.1,159.5 155,178.5 154.3,198 154,217.8 154,237.8 154.3,257.6 155,277.1 156.1,296 157.4,314.2 159.1,331.4 161.1,347.4 163.3,362 165.8,375.2 168.5,386.6 171.4,396.3 174.5,404.1 177.6,409.8 180.9,413.5 184.2,415.1 187.5,414.6 190.8,411.9 194,407.2 197.1,400.4 200,391.7 202.8,381.1 205.4,368.8 207.8,354.9 209.9,339.5 211.7,322.9 213.3,305.2 214.5,286.6 215.3,267.4 215.9,247.7 216,227.8" fill="none" style="stroke:var(--line-strong);stroke-width:1.2"/>
<polyline points="307.7,79.6 93,90 254,99.6 133.2,108.6 223.8,117 155.9,124.7 206.8,131.9 168.6,138.6 197.3,144.9 175.8,150.7 191.9,156.1 179.8,161.1 188.9,165.8 182.1,170.1 187.2,174.1" fill="none" style="stroke:var(--red-ink);stroke-width:2;stroke-linejoin:round"/>
<circle cx="307.7" cy="79.6" r="2.8" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="93" cy="90" r="2.8" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="254" cy="99.6" r="2.8" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="133.2" cy="108.6" r="2.8" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="223.8" cy="117" r="2.8" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="155.9" cy="124.7" r="2.8" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="206.8" cy="131.9" r="2.8" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="168.6" cy="138.6" r="2.8" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="197.3" cy="144.9" r="2.8" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="175.8" cy="150.7" r="2.8" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="191.9" cy="156.1" r="2.8" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="179.8" cy="161.1" r="2.8" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="188.9" cy="165.8" r="2.8" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="182.1" cy="170.1" r="2.8" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="187.2" cy="174.1" r="2.8" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle r="5.5" style="fill:var(--fg)"><animateMotion dur="8.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.85;1" path="M307.7,79.6 L93,90 L254,99.6 L133.2,108.6 L223.8,117 L155.9,124.7 L206.8,131.9 L168.6,138.6 L197.3,144.9 L175.8,150.7 L191.9,156.1 L179.8,161.1 L188.9,165.8 L182.1,170.1 L187.2,174.1"/></circle>
<text x="303.7" y="69.6" text-anchor="end" style="fill:var(--fg-2);font-size:11px;font-weight:600">start (1, 1)</text>
<text x="195" y="205.6" text-anchor="start" style="fill:var(--green-ink);font-size:11px;font-weight:700">minimum</text>
<circle cx="185" cy="227.8" r="4.5" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<text x="185" y="276" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">zig-zag across the steep walls (x), crawl along the floor (y)</text>
<text x="530" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">η = 0.1: x explodes, y crawls</text>
<line x1="405" y1="221.4" x2="655" y2="221.4" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="405" y1="135.7" x2="655" y2="135.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="405" y1="50" x2="655" y2="50" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="405" y1="50" x2="405" y2="250" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="455" y1="50" x2="455" y2="250" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="505" y1="50" x2="505" y2="250" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="555" y1="50" x2="555" y2="250" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="605" y1="50" x2="605" y2="250" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="655" y1="50" x2="655" y2="250" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="405" y1="135.7" x2="655" y2="135.7" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="405" y1="250" x2="655" y2="250" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="405" y1="50" x2="405" y2="250" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="405" y="265" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="455" y="265" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1</text><text x="505" y="265" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">2</text><text x="555" y="265" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">3</text><text x="605" y="265" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">4</text><text x="655" y="265" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">5</text><text x="398" y="225.4" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">-6</text><text x="398" y="139.7" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="398" y="54" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">6</text>
<polyline points="405,121.4 455,157.1 505,103.6 555,183.9 605,63.4 655,244.2" fill="none" style="stroke:var(--red-ink);stroke-width:2.6;stroke-linejoin:round"/>
<circle cx="405" cy="121.4" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="455" cy="157.1" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="505" cy="103.6" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="555" cy="183.9" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="605" cy="63.4" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="655" cy="244.2" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<polyline points="405,121.4 455,122.9 505,124.1 555,125.3 605,126.3 655,127.3" fill="none" style="stroke:var(--blue-ink);stroke-width:2.6;stroke-linejoin:round"/>
<circle cx="405" cy="121.4" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="455" cy="122.9" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="505" cy="124.1" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="555" cy="125.3" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="605" cy="126.3" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="655" cy="127.3" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle r="5" style="fill:var(--fg)"><animateMotion dur="8.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.85;1" path="M405,121.4 L455,157.1 L505,103.6 L555,183.9 L605,63.4 L655,244.2"/></circle>
<text x="649" y="236.1" text-anchor="end" style="fill:var(--red-ink);font-size:11px;font-weight:700">x: −7.6</text>
<text x="649" y="119.3" text-anchor="end" style="fill:var(--blue-ink);font-size:11px;font-weight:700">y: 0.59</text>
<text x="530" y="286" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">step t</text>
</svg>
<p class="fig-cap">Left: even with a safe rate the path bounces between the steep walls (x flips sign every step) while creeping towards the minimum along the shallow direction. Right: just above the safe limit (η = 0.1 > 2/25 = 0.08) the steep coordinate grows by 1.5× every step and the run blows up.</p>
</div>

**What the picture says.** The valley is steep across (x) and shallow along (y). A rate that is safe for x ($\eta<0.08$) is far too timid for y: after four steps y has only gone from 1 to 0.75, and even the safe rate makes x flip sign every step. This tug of war is the reason for everything that follows in this week.

<details>
<summary><b>Try it yourself</b>: can we fix the crawl by raising η just for y?</summary>

Not with one global learning rate: raising η to speed up y pushes the x factor $1-25\eta$ beyond $-1$ and x diverges. The cures are to add history (momentum, §4.2) or to give every coordinate its own rate (adaptive methods, Week 5 §5.2).

</details>

```mermaid
flowchart LR
  E(("η too big for<br/>steep direction")):::warn --> Z(("Zig-zag /<br/>divergence")):::warn
  F(("η safe for steep<br/>⇒ tiny for flat")):::q --> C(("Crawl along<br/>valley floor")):::q
  Z --> FIX(("Fix: per-direction<br/>rates or momentum")):::good
  C --> FIX
  classDef good fill:#E3F1EE,stroke:#14645A,stroke-width:3px,color:#14645A,font-weight:bold
  classDef q fill:#EEE8F5,stroke:#5A3C82,stroke-width:3px,color:#5A3C82,font-weight:bold
  classDef warn fill:#F6E6E6,stroke:#962828,stroke-width:3px,color:#962828,font-weight:bold
```

---

## 4.2 Momentum-based gradient descent

### 4.2.1 Idea

A ball rolling downhill **accumulates velocity**; it does not crawl on gentle slopes. Momentum keeps a running history of gradients and moves along it.

$$\mathbf u_t=\beta\,\mathbf u_{t-1}+\nabla\mathbf w_t,\qquad \mathbf w_{t+1}=\mathbf w_t-\eta\,\mathbf u_t,\qquad \mathbf u_{-1}=\mathbf 0,\ 0\le\beta<1.$$

(Equivalent textbook form: $\text{update}_t=\gamma\,\text{update}_{t-1}+\eta\nabla\mathbf w_t$, $\mathbf w_{t+1}=\mathbf w_t-\text{update}_t$.)

**[Intuition]** *Push a heavy ball.* Plain GD has no inertia: each step looks only at the slope under its feet. Momentum remembers the last push: the new velocity is $\beta$ times the old velocity plus the new slope, and the ball moves by that velocity. With $\beta=0$ there is no memory and we are back to plain GD.

**Line by line**, the recursion with a constant gradient $g=1$ and $\beta=0.9$ (starting from $u_{-1}=0$):

| $t$ | calculation $u_t=\beta u_{t-1}+g$ | $u_t$ |
|---|---|---|
| 0 | $0.9\times0+1$ | 1 |
| 1 | $0.9\times1+1$ | 1.9 |
| 2 | $0.9\times1.9+1$ | 2.71 |
| 3 | $0.9\times2.71+1$ | 3.439 |
| 4 | $0.9\times3.439+1$ | 4.095 |

The velocity keeps growing towards $g/(1-\beta)=10$ (proved in the next section). Each step builds on the previous velocity, the same "ask the layer below" recursion as the forward pass of Week 3.

### 4.2.2 [Derivation] What $\mathbf u_t$ really is

Unroll the recursion:
$$\mathbf u_t=\nabla\mathbf w_t+\beta\nabla\mathbf w_{t-1}+\beta^2\nabla\mathbf w_{t-2}+\cdots=\sum_{\tau=0}^{t}\beta^{\,t-\tau}\nabla\mathbf w_\tau.$$

- An **exponentially weighted sum** of all past gradients; recent ones count most.
- **Constant gradient $\mathbf g$:** $\mathbf u_t\to\mathbf g/(1-\beta)$. With $\beta=0.9$ steps become **10× larger** on consistent slopes.
- **Alternating gradients** (zig-zag directions) partly cancel. Momentum is a **low-pass filter** on the gradient.

<div class="fig" role="img" aria-label="Bar chart of exponential weights and plot of momentum velocity for steady and alternating gradients">
<svg viewBox="0 0 700 252" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="185" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">weight of the gradient k steps ago (β = 0.9)</text>
<line x1="50" y1="205" x2="322" y2="205" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<rect x="56" y="55" width="22" height="150" rx="3" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="67" y="50" text-anchor="middle" style="fill:var(--fg);font-size:9.5px;font-weight:700">1.00</text>
<text x="67" y="219" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<rect x="83" y="70" width="22" height="135" rx="3" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="94" y="65" text-anchor="middle" style="fill:var(--fg);font-size:9.5px;font-weight:700">0.90</text>
<text x="94" y="219" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">1</text>
<rect x="110" y="83.5" width="22" height="121.5" rx="3" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="121" y="78.5" text-anchor="middle" style="fill:var(--fg);font-size:9.5px;font-weight:700">0.81</text>
<text x="121" y="219" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">2</text>
<rect x="137" y="95.6" width="22" height="109.4" rx="3" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="148" y="90.6" text-anchor="middle" style="fill:var(--fg);font-size:9.5px;font-weight:700">0.73</text>
<text x="148" y="219" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">3</text>
<rect x="164" y="106.6" width="22" height="98.4" rx="3" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="175" y="101.6" text-anchor="middle" style="fill:var(--fg);font-size:9.5px;font-weight:700">0.66</text>
<text x="175" y="219" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">4</text>
<rect x="191" y="116.4" width="22" height="88.6" rx="3" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="202" y="111.4" text-anchor="middle" style="fill:var(--fg);font-size:9.5px;font-weight:700">0.59</text>
<text x="202" y="219" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">5</text>
<rect x="218" y="125.3" width="22" height="79.7" rx="3" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="229" y="120.3" text-anchor="middle" style="fill:var(--fg);font-size:9.5px;font-weight:700">0.53</text>
<text x="229" y="219" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">6</text>
<rect x="245" y="133.3" width="22" height="71.7" rx="3" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="256" y="128.3" text-anchor="middle" style="fill:var(--fg);font-size:9.5px;font-weight:700">0.48</text>
<text x="256" y="219" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">7</text>
<rect x="272" y="140.4" width="22" height="64.6" rx="3" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="283" y="135.4" text-anchor="middle" style="fill:var(--fg);font-size:9.5px;font-weight:700">0.43</text>
<text x="283" y="219" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">8</text>
<rect x="299" y="146.9" width="22" height="58.1" rx="3" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="310" y="141.9" text-anchor="middle" style="fill:var(--fg);font-size:9.5px;font-weight:700">0.39</text>
<text x="310" y="219" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">9</text>
<text x="186" y="238" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">k = 0 is the newest gradient</text>
<text x="535" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">velocity u_t</text>
<line x1="410" y1="181.2" x2="660" y2="181.2" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="410" y1="121.5" x2="660" y2="121.5" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="410" y1="61.9" x2="660" y2="61.9" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="410" y1="50" x2="410" y2="205" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="493.3" y1="50" x2="493.3" y2="205" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="576.7" y1="50" x2="576.7" y2="205" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="660" y1="50" x2="660" y2="205" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="410" y1="181.2" x2="660" y2="181.2" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="410" y1="205" x2="660" y2="205" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="410" y1="50" x2="410" y2="205" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="410" y="220" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="493.3" y="220" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">10</text><text x="576.7" y="220" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">20</text><text x="660" y="220" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">30</text><text x="403" y="185.2" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="403" y="125.5" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">5</text><text x="403" y="65.9" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">10</text>
<line x1="410" y1="61.9" x2="660" y2="61.9" style="stroke:var(--muted);stroke-width:1.2;stroke-linecap:round;stroke-dasharray:5 4"/>
<polyline points="410,169.2 418.3,158.5 426.7,148.8 435,140.2 443.3,132.3 451.7,125.3 460,119 468.3,113.2 476.7,108.1 485,103.5 493.3,99.3 501.7,95.6 510,92.2 518.3,89.2 526.7,86.5 535,84 543.3,81.8 551.7,79.8 560,78 568.3,76.4 576.7,75 585,73.7 593.3,72.5 601.7,71.4 610,70.5 618.3,69.6 626.7,68.9 635,68.2 643.3,67.5 651.7,67" fill="none" style="stroke:var(--green-ink);stroke-width:2.8"/>
<polyline points="410,169.2 418.3,182.3 426.7,170.3 435,183.3 443.3,171.2 451.7,184.1 460,171.9 468.3,184.7 476.7,172.4 485,185.2 493.3,172.9 501.7,185.7 510,173.3 518.3,186 526.7,173.6 535,186.3 543.3,173.8 551.7,186.5 560,174 568.3,186.7 576.7,174.2 585,186.8 593.3,174.3 601.7,186.9 610,174.4 618.3,187 626.7,174.5 635,187.1 643.3,174.6 651.7,187.2" fill="none" style="stroke:var(--red-ink);stroke-width:2.2"/>
<circle r="5" style="fill:var(--fg)"><animateMotion dur="8.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.8;1" path="M410,169.2 L418.3,158.5 L426.7,148.8 L435,140.2 L443.3,132.3 L451.7,125.3 L460,119 L468.3,113.2 L476.7,108.1 L485,103.5 L493.3,99.3 L501.7,95.6 L510,92.2 L518.3,89.2 L526.7,86.5 L535,84 L543.3,81.8 L551.7,79.8 L560,78 L568.3,76.4 L576.7,75 L585,73.7 L593.3,72.5 L601.7,71.4 L610,70.5 L618.3,69.6 L626.7,68.9 L635,68.2 L643.3,67.5 L651.7,67"/></circle>
<circle r="4.5" style="fill:var(--fg)"><animateMotion dur="8.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.8;1" path="M410,169.2 L418.3,182.3 L426.7,170.3 L435,183.3 L443.3,171.2 L451.7,184.1 L460,171.9 L468.3,184.7 L476.7,172.4 L485,185.2 L493.3,172.9 L501.7,185.7 L510,173.3 L518.3,186 L526.7,173.6 L535,186.3 L543.3,173.8 L551.7,186.5 L560,174 L568.3,186.7 L576.7,174.2 L585,186.8 L593.3,174.3 L601.7,186.9 L610,174.4 L618.3,187 L626.7,174.5 L635,187.1 L643.3,174.6 L651.7,187.2"/></circle>
<text x="656" y="54.9" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:700">10 = 1/(1 − β)</text>
<text x="422.5" y="85.8" text-anchor="start" style="fill:var(--green-ink);font-size:11px;font-weight:700">steady g = 1: u → 10</text>
<text x="422.5" y="198.4" text-anchor="start" style="fill:var(--red-ink);font-size:11px;font-weight:700">alternating g: u stays near ±0.5</text>
<text x="535" y="248" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">step t</text>
</svg>
<p class="fig-cap">Momentum is a weighted memory: the newest gradient counts fully, older ones fade by a factor 0.9 per step (left). A consistent slope keeps adding up (u → 10g), but a zig-zag that alternates sign cancels itself out (right): momentum is a low-pass filter.</p>
</div>

<details>
<summary><b>Try it yourself</b>: constant gradient g = 2 and β = 0.5. What does the velocity approach?</summary>

$u\to g/(1-\beta)=2/0.5=4$. Check: $u_0=2$, $u_1=0.5\times2+2=3$, $u_2=3.5$, $u_3=3.75$, then 3.875, 3.94, and so on towards 4. With $\beta=0.9$ it would approach 20.

</details>

### 4.2.3 [Ex] Momentum overshoots

$\mathcal L=w^2$ (gradient $2w$), $w_0=1$, $\eta=0.1$, $\beta=0.9$.

| $t$ | $\nabla w_t$ | $u_t$ | $w_{t+1}$ (momentum) | $w_{t+1}$ (vanilla, $\times0.8$) |
|---|---|---|---|---|
| 0 | 2.000 | 2.000 | 0.800 | 0.800 |
| 1 | 1.600 | 3.400 | 0.460 | 0.640 |
| 2 | 0.920 | 3.980 | 0.062 | 0.512 |
| 3 | 0.124 | 3.706 | **−0.309** | 0.410 |

**[Intuition]** Momentum reaches the neighbourhood of 0 in 3 steps where vanilla GD is still at 0.51. But it arrives with large velocity and **overshoots**, then oscillates before settling: fast, with "U-turns".

**How to read one row** (here $t=1$, so $w_1=0.8$ and $u_0=2$): the gradient at the current point is $2w=1.6$; the new velocity is $u_1=0.9\times2+1.6=3.4$; the new position is $w_2=0.8-0.1\times3.4=0.46$. The velocity (3.4) is *larger* than the gradient (1.6): the history keeps pushing.

### 4.2.4 Why momentum oscillates (heavy-ball equation)

On $\tfrac\lambda2(w-w^*)^2$, eliminating $u$ gives
$$e_{t+1}=(1+\beta-\eta\lambda)\,e_t-\beta\,e_{t-1}.$$
Solutions behave like $r^t$ with $r^2-(1+\beta-\eta\lambda)r+\beta=0$. If the roots are complex, $\lvert r\rvert=\sqrt\beta$: a **damped oscillation decaying like $\sqrt\beta^{\,t}$**. Larger $\beta$ means longer ringing.

**[Ex]** *Quiz 1: match curves to $\beta$.* $\mathcal L=(w-5)^2$, $w_0=-5$, $\eta=0.04$, so $\eta\lambda=0.08$.

| $\beta$ | roots | $\lvert r\rvert$ | Curve |
|---|---|---|---|
| 0 | 0.92 | 0.92 | **S**: smooth, monotone |
| 0.5 | 0.774, 0.646 (real) | 0.774 | **T**: fastest, no oscillation |
| 0.9 | complex | 0.949 | **U**: damped oscillation |
| 0.99 | complex | 0.995 | **V**: oscillates 140+ steps |

**Fast exam reasoning:** $\beta=0$ is plain GD ⇒ no oscillation; more momentum ⇒ more overshoot and longer ringing.

<div class="fig" role="img" aria-label="Plot of four momentum settings approaching a minimum">
<svg viewBox="0 0 640 300" width="640" style="font-family:var(--font)" aria-hidden="true">
<line x1="55" y1="240.5" x2="555" y2="240.5" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="192.7" x2="555" y2="192.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="145" x2="555" y2="145" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="97.3" x2="555" y2="97.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="49.5" x2="555" y2="49.5" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="40" x2="55" y2="250" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="180" y1="40" x2="180" y2="250" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="305" y1="40" x2="305" y2="250" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="430" y1="40" x2="430" y2="250" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="555" y1="40" x2="555" y2="250" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="192.7" x2="555" y2="192.7" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="55" y1="250" x2="555" y2="250" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="55" y1="40" x2="55" y2="250" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="55" y="265" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="180" y="265" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">40</text><text x="305" y="265" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">80</text><text x="430" y="265" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">120</text><text x="555" y="265" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">160</text><text x="48" y="244.5" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">-5</text><text x="48" y="196.7" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="48" y="149" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">5</text><text x="48" y="101.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">10</text><text x="48" y="53.5" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">15</text>
<line x1="55" y1="145" x2="555" y2="145" style="stroke:var(--muted);stroke-width:1.4;stroke-linecap:round;stroke-dasharray:6 5"/>
<text x="561" y="149" text-anchor="start" style="fill:var(--muted);font-size:11px;font-weight:700">w* = 5</text>
<polyline points="55,240.5 58.1,232.8 61.2,225.8 64.4,219.3 67.5,213.4 70.6,207.9 73.8,202.9 76.9,198.2 80,194 83.1,190.1 86.2,186.5 89.4,183.1 92.5,180.1 95.6,177.3 98.8,174.7 101.9,172.3 105,170.1 108.1,168.1 111.2,166.3 114.4,164.6 117.5,163 120.6,161.6 123.8,160.2 126.9,159 130,157.9 133.1,156.9 136.2,155.9 139.4,155 142.5,154.2 145.6,153.5 148.8,152.8 151.9,152.2 155,151.6 158.1,151.1 161.2,150.6 164.4,150.2 167.5,149.7 170.6,149.4 173.8,149 176.9,148.7 180,148.4 183.1,148.1 186.2,147.9 189.4,147.6 192.5,147.4 195.6,147.2 198.8,147.1 201.9,146.9 205,146.7 208.1,146.6 211.2,146.5 214.4,146.4 217.5,146.2 220.6,146.1 223.8,146.1 226.9,146 230,145.9 233.1,145.8 236.2,145.8 239.4,145.7 242.5,145.6 245.6,145.6 248.8,145.5 251.9,145.5 255,145.5 258.1,145.4 261.2,145.4 264.4,145.4 267.5,145.3 270.6,145.3 273.8,145.3 276.9,145.3 280,145.2 283.1,145.2 286.2,145.2 289.4,145.2 292.5,145.2 295.6,145.2 298.8,145.1 301.9,145.1 305,145.1 308.1,145.1 311.2,145.1 314.4,145.1 317.5,145.1 320.6,145.1 323.8,145.1 326.9,145.1 330,145.1 333.1,145.1 336.2,145.1 339.4,145 342.5,145 345.6,145 348.8,145 351.9,145 355,145 358.1,145 361.2,145 364.4,145 367.5,145 370.6,145 373.8,145 376.9,145 380,145 383.1,145 386.2,145 389.4,145 392.5,145 395.6,145 398.8,145 401.9,145 405,145 408.1,145 411.2,145 414.4,145 417.5,145 420.6,145 423.8,145 426.9,145 430,145 433.1,145 436.2,145 439.4,145 442.5,145 445.6,145 448.8,145 451.9,145 455,145 458.1,145 461.2,145 464.4,145 467.5,145 470.6,145 473.8,145 476.9,145 480,145 483.1,145 486.2,145 489.4,145 492.5,145 495.6,145 498.8,145 501.9,145 505,145 508.1,145 511.2,145 514.4,145 517.5,145 520.6,145 523.8,145 526.9,145 530,145 533.1,145 536.2,145 539.4,145 542.5,145 545.6,145 548.8,145 551.9,145 555,145" fill="none" style="stroke:var(--muted);stroke-width:2.6;stroke-linejoin:round;stroke-linecap:round"/>
<polyline points="55,240.5 58.1,232.8 61.2,222 64.4,210.4 67.5,199.4 70.6,189.5 73.8,181 76.9,173.9 80,168 83.1,163.2 86.2,159.4 89.4,156.3 92.5,153.9 95.6,151.9 98.8,150.4 101.9,149.2 105,148.3 108.1,147.6 111.2,147 114.4,146.5 117.5,146.2 120.6,145.9 123.8,145.7 126.9,145.6 130,145.4 133.1,145.3 136.2,145.3 139.4,145.2 142.5,145.2 145.6,145.1 148.8,145.1 151.9,145.1 155,145.1 158.1,145 161.2,145 164.4,145 167.5,145 170.6,145 173.8,145 176.9,145 180,145 183.1,145 186.2,145 189.4,145 192.5,145 195.6,145 198.8,145 201.9,145 205,145 208.1,145 211.2,145 214.4,145 217.5,145 220.6,145 223.8,145 226.9,145 230,145 233.1,145 236.2,145 239.4,145 242.5,145 245.6,145 248.8,145 251.9,145 255,145 258.1,145 261.2,145 264.4,145 267.5,145 270.6,145 273.8,145 276.9,145 280,145 283.1,145 286.2,145 289.4,145 292.5,145 295.6,145 298.8,145 301.9,145 305,145 308.1,145 311.2,145 314.4,145 317.5,145 320.6,145 323.8,145 326.9,145 330,145 333.1,145 336.2,145 339.4,145 342.5,145 345.6,145 348.8,145 351.9,145 355,145 358.1,145 361.2,145 364.4,145 367.5,145 370.6,145 373.8,145 376.9,145 380,145 383.1,145 386.2,145 389.4,145 392.5,145 395.6,145 398.8,145 401.9,145 405,145 408.1,145 411.2,145 414.4,145 417.5,145 420.6,145 423.8,145 426.9,145 430,145 433.1,145 436.2,145 439.4,145 442.5,145 445.6,145 448.8,145 451.9,145 455,145 458.1,145 461.2,145 464.4,145 467.5,145 470.6,145 473.8,145 476.9,145 480,145 483.1,145 486.2,145 489.4,145 492.5,145 495.6,145 498.8,145 501.9,145 505,145 508.1,145 511.2,145 514.4,145 517.5,145 520.6,145 523.8,145 526.9,145 530,145 533.1,145 536.2,145 539.4,145 542.5,145 545.6,145 548.8,145 551.9,145 555,145" fill="none" style="stroke:var(--green-ink);stroke-width:2.6;stroke-linejoin:round;stroke-linecap:round"/>
<polyline points="55,240.5 58.1,232.8 61.2,218.9 64.4,200.5 67.5,179.5 70.6,157.8 73.8,137.3 76.9,119.4 80,105.4 83.1,95.9 86.2,91.3 89.4,91.5 92.5,95.9 95.6,103.9 98.8,114.3 101.9,126.1 105,138.3 108.1,149.7 111.2,159.7 114.4,167.5 117.5,172.7 120.6,175.2 123.8,175 126.9,172.4 130,167.9 133.1,162 136.2,155.4 139.4,148.5 142.5,142.1 145.6,136.6 148.8,132.3 151.9,129.4 155,128.1 158.1,128.2 161.2,129.7 164.4,132.3 167.5,135.6 170.6,139.3 173.8,143.1 176.9,146.7 180,149.8 183.1,152.2 186.2,153.8 189.4,154.5 192.5,154.4 195.6,153.5 198.8,152.1 201.9,150.2 205,148.1 208.1,146 211.2,144 214.4,142.2 217.5,140.9 220.6,140 223.8,139.6 226.9,139.7 230,140.2 233.1,141.1 236.2,142.1 239.4,143.3 242.5,144.5 245.6,145.6 248.8,146.6 251.9,147.3 255,147.8 258.1,148 261.2,148 264.4,147.7 267.5,147.2 270.6,146.6 273.8,145.9 276.9,145.3 280,144.6 283.1,144.1 286.2,143.7 289.4,143.4 292.5,143.3 295.6,143.3 298.8,143.5 301.9,143.8 305,144.1 308.1,144.5 311.2,144.9 314.4,145.2 317.5,145.5 320.6,145.7 323.8,145.9 326.9,145.9 330,145.9 333.1,145.8 336.2,145.7 339.4,145.5 342.5,145.3 345.6,145.1 348.8,144.9 351.9,144.7 355,144.6 358.1,144.5 361.2,144.5 364.4,144.5 367.5,144.5 370.6,144.6 373.8,144.7 376.9,144.8 380,145 383.1,145.1 386.2,145.2 389.4,145.2 392.5,145.3 395.6,145.3 398.8,145.3 401.9,145.3 405,145.2 408.1,145.1 411.2,145.1 414.4,145 417.5,145 420.6,144.9 423.8,144.9 426.9,144.8 430,144.8 433.1,144.8 436.2,144.9 439.4,144.9 442.5,144.9 445.6,145 448.8,145 451.9,145 455,145.1 458.1,145.1 461.2,145.1 464.4,145.1 467.5,145.1 470.6,145.1 473.8,145.1 476.9,145 480,145 483.1,145 486.2,145 489.4,145 492.5,145 495.6,144.9 498.8,144.9 501.9,144.9 505,145 508.1,145 511.2,145 514.4,145 517.5,145 520.6,145 523.8,145 526.9,145 530,145 533.1,145 536.2,145 539.4,145 542.5,145 545.6,145 548.8,145 551.9,145 555,145" fill="none" style="stroke:var(--blue-ink);stroke-width:2.6;stroke-linejoin:round;stroke-linecap:round"/>
<polyline points="55,240.5 58.1,232.8 61.2,218.2 64.4,197.9 67.5,173.6 70.6,147.2 73.8,120.9 76.9,96.8 80,76.8 83.1,62.5 86.2,54.9 89.4,54.5 92.5,61.5 95.6,75 98.8,94 101.9,116.9 105,141.8 108.1,166.7 111.2,189.6 114.4,208.8 117.5,222.6 120.6,230.1 123.8,230.7 126.9,224.5 130,211.9 133.1,194.1 136.2,172.6 139.4,149.1 142.5,125.5 145.6,103.7 148.8,85.4 151.9,72 155,64.7 158.1,63.8 161.2,69.4 164.4,81.1 167.5,97.7 170.6,117.9 173.8,140.1 176.9,162.5 180,183.3 183.1,200.7 186.2,213.6 189.4,220.8 192.5,221.9 195.6,216.8 198.8,206.1 201.9,190.5 205,171.5 208.1,150.5 211.2,129.3 214.4,109.6 217.5,92.9 220.6,80.5 223.8,73.5 226.9,72.2 230,76.7 233.1,86.7 236.2,101.2 239.4,119.1 242.5,138.9 245.6,159 248.8,177.7 251.9,193.7 255,205.6 258.1,212.5 261.2,214 264.4,209.9 267.5,200.7 270.6,187.1 273.8,170.3 276.9,151.6 280,132.6 283.1,114.8 286.2,99.5 289.4,88.1 292.5,81.3 295.6,79.7 298.8,83.3 301.9,91.9 305,104.5 308.1,120.3 311.2,137.9 314.4,155.9 317.5,172.9 320.6,187.4 323.8,198.4 326.9,205.1 330,206.8 333.1,203.6 336.2,195.7 339.4,183.9 342.5,169 345.6,152.4 348.8,135.4 351.9,119.3 355,105.4 358.1,94.8 361.2,88.4 364.4,86.5 367.5,89.3 370.6,96.6 373.8,107.7 376.9,121.6 380,137.3 383.1,153.4 386.2,168.7 389.4,182 392.5,192.1 395.6,198.4 398.8,200.3 401.9,197.9 405,191.2 408.1,180.8 411.2,167.7 414.4,153 417.5,137.7 420.6,123.2 423.8,110.5 426.9,100.8 430,94.7 433.1,92.6 436.2,94.8 439.4,101 442.5,110.6 445.6,122.9 448.8,136.8 451.9,151.3 455,165.1 458.1,177.1 461.2,186.5 464.4,192.4 467.5,194.5 470.6,192.7 473.8,187 476.9,178 480,166.5 483.1,153.3 486.2,139.7 489.4,126.6 492.5,115.1 495.6,106.1 498.8,100.3 501.9,98.1 505,99.8 508.1,105 511.2,113.4 514.4,124.2 517.5,136.6 520.6,149.5 523.8,161.9 526.9,172.9 530,181.5 533.1,187.1 536.2,189.3 539.4,187.9 542.5,183.1 545.6,175.3 548.8,165.2 551.9,153.5 555,141.3" fill="none" style="stroke:var(--red-ink);stroke-width:2.6;stroke-linejoin:round;stroke-linecap:round"/>
<circle cx="134" cy="174.9" r="9" style="fill:var(--panel);stroke:var(--muted);stroke-width:2"/>
<text x="134" y="179.4" text-anchor="middle" style="fill:var(--muted);font-size:12px;font-weight:700">S</text>
<circle cx="58.8" cy="179" r="9" style="fill:var(--panel);stroke:var(--green-ink);stroke-width:2"/>
<text x="58.8" y="183.5" text-anchor="middle" style="fill:var(--green-ink);font-size:12px;font-weight:700">T</text>
<circle cx="107.4" cy="85.5" r="9" style="fill:var(--panel);stroke:var(--blue-ink);stroke-width:2"/>
<text x="107.4" y="90" text-anchor="middle" style="fill:var(--blue-ink);font-size:12px;font-weight:700">U</text>
<circle cx="86.2" cy="39.9" r="9" style="fill:var(--panel);stroke:var(--red-ink);stroke-width:2"/>
<text x="86.2" y="44.4" text-anchor="middle" style="fill:var(--red-ink);font-size:12px;font-weight:700">V</text>
<line x1="70" y1="288" x2="92" y2="288" style="stroke:var(--muted);stroke-width:3;stroke-linecap:round"/><text x="98" y="292" text-anchor="start" style="fill:var(--fg-2);font-size:11.5px;font-weight:400">S: β = 0</text><line x1="200" y1="288" x2="222" y2="288" style="stroke:var(--green-ink);stroke-width:3;stroke-linecap:round"/><text x="228" y="292" text-anchor="start" style="fill:var(--fg-2);font-size:11.5px;font-weight:400">T: β = 0.5</text><line x1="330" y1="288" x2="352" y2="288" style="stroke:var(--blue-ink);stroke-width:3;stroke-linecap:round"/><text x="358" y="292" text-anchor="start" style="fill:var(--fg-2);font-size:11.5px;font-weight:400">U: β = 0.9</text><line x1="460" y1="288" x2="482" y2="288" style="stroke:var(--red-ink);stroke-width:3;stroke-linecap:round"/><text x="488" y="292" text-anchor="start" style="fill:var(--fg-2);font-size:11.5px;font-weight:400">V: β = 0.99</text>
<text x="305" y="288" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">step t</text>
</svg>
<p class="fig-cap">L = (w − 5)², w₀ = −5, η = 0.04. S (β = 0) is plain GD: smooth but slow. T (β = 0.5) is the fastest and never overshoots. U (β = 0.9) rings with a slowly shrinking swing, and V (β = 0.99) is still ringing after 140 steps. More momentum means longer ringing.</p>
</div>

**What happens as β changes?** The roots $r$ of $r^2-(1+\beta-\eta\lambda)r+\beta=0$ are real exactly when $(1+\beta-\eta\lambda)^2\ge4\beta$, which for $\eta\lambda=0.08$ means $\beta\le0.514$ (practice question 9). Real roots give a smooth approach with no overshoot; complex roots give ringing that decays like $\sqrt\beta$ per step. So raising $\beta$ first speeds things up and then slows them down again:

<div class="fig" role="img" aria-label="Two plots of momentum settling time and overshoot as the momentum coefficient varies">
<svg viewBox="0 0 700 260" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="190" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">steps to settle vs β</text>
<text x="525" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">overshoot past the minimum vs β</text>
<line x1="55" y1="220" x2="325" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="146.1" x2="325" y2="146.1" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="72.2" x2="325" y2="72.2" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="50" x2="55" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="122.5" y1="50" x2="122.5" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="190" y1="50" x2="190" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="257.5" y1="50" x2="257.5" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="325" y1="50" x2="325" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="55" y1="220" x2="325" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="55" y1="50" x2="55" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="55" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="122.5" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0.25</text><text x="190" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0.5</text><text x="257.5" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0.75</text><text x="325" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1</text><text x="48" y="224" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">10</text><text x="48" y="150.1" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">100</text><text x="48" y="76.2" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1000</text>
<line x1="395" y1="220" x2="655" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="395" y1="135" x2="655" y2="135" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="395" y1="50" x2="655" y2="50" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="395" y1="50" x2="395" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="460" y1="50" x2="460" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="525" y1="50" x2="525" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="590" y1="50" x2="590" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="655" y1="50" x2="655" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="395" y1="220" x2="655" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="395" y1="50" x2="395" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="395" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="460" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0.25</text><text x="525" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0.5</text><text x="590" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0.75</text><text x="655" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1</text><text x="388" y="224" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="388" y="139" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">5</text><text x="388" y="54" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">10</text>
<polyline points="55,160.4 61.8,161.4 68.5,162.5 75.2,163 82,164.1 88.8,165.3 95.5,166.5 102.2,167.7 109,168.3 115.8,169.6 122.5,171 129.2,172.4 136,173.9 142.8,175.5 149.5,177.1 156.2,178.9 163,180.7 169.8,182.7 176.5,185.8 183.2,188.1 190,191.9 196.8,196.2 203.5,203 210.2,196.2 217,193.3 223.8,194.7 230.5,194.7 237.2,186.9 244,184.7 250.8,184.7 257.5,177.1 264.2,176.3 271,169.6 277.8,169 284.5,162.5 291.2,153.7 298,146.1 304.8,136.7 311.5,123.8 318.2,100.1 318.2,100.1 322.3,70.6" fill="none" style="stroke:var(--blue-ink);stroke-width:2.8;stroke-linejoin:round"/>
<polyline points="395,220 401.5,220 408,220 414.5,220 421,220 427.5,220 434,220 440.5,220 447,220 453.5,220 460,220 466.5,220 473,220 479.5,220 486,220 492.5,220 499,220 505.5,220 512,220 518.5,220 525,220 531.5,220 538,219.8 544.5,219 551,217.2 557.5,214.5 564,210.9 570.5,206.6 577,201.2 583.5,195.3 590,188.1 596.5,180.1 603,171.3 609.5,161.5 616,150.6 622.5,138.4 629,124.4 635.5,108.9 642,91.6 648.5,72.1 648.5,72.1 652.4,58.9" fill="none" style="stroke:var(--red-ink);stroke-width:2.8;stroke-linejoin:round"/>
<line x1="193.8" y1="50" x2="193.8" y2="220" style="stroke:var(--muted);stroke-width:1.3;stroke-linecap:round;stroke-dasharray:5 4"/>
<line x1="528.6" y1="50" x2="528.6" y2="220" style="stroke:var(--muted);stroke-width:1.3;stroke-linecap:round;stroke-dasharray:5 4"/>
<circle cx="203.5" cy="203" r="5.5" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<text x="211.5" y="225" text-anchor="start" style="fill:var(--green-ink);font-size:11px;font-weight:700">fastest: β = 0.55 (17 steps)</text>
<text x="188.8" y="61.1" text-anchor="end" style="fill:var(--fg-2);font-size:10.5px;font-weight:700">β = 0.514: critical</text>
<text x="523.6" y="61.9" text-anchor="end" style="fill:var(--fg-2);font-size:10.5px;font-weight:700">β = 0.514</text>
<text x="522.6" y="201.3" text-anchor="end" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">no overshoot below this</text>
<circle r="5" style="fill:var(--fg)"><animateMotion dur="9.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.85;1" path="M55,160.4 L61.8,161.4 L68.5,162.5 L75.2,163 L82,164.1 L88.8,165.3 L95.5,166.5 L102.2,167.7 L109,168.3 L115.8,169.6 L122.5,171 L129.2,172.4 L136,173.9 L142.8,175.5 L149.5,177.1 L156.2,178.9 L163,180.7 L169.8,182.7 L176.5,185.8 L183.2,188.1 L190,191.9 L196.8,196.2 L203.5,203 L210.2,196.2 L217,193.3 L223.8,194.7 L230.5,194.7 L237.2,186.9 L244,184.7 L250.8,184.7 L257.5,177.1 L264.2,176.3 L271,169.6 L277.8,169 L284.5,162.5 L291.2,153.7 L298,146.1 L304.8,136.7 L311.5,123.8 L318.2,100.1 L318.2,100.1 L322.3,70.6"/></circle>
<circle r="5" style="fill:var(--fg)"><animateMotion dur="9.0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.85;1" path="M395,220 L401.5,220 L408,220 L414.5,220 L421,220 L427.5,220 L434,220 L440.5,220 L447,220 L453.5,220 L460,220 L466.5,220 L473,220 L479.5,220 L486,220 L492.5,220 L499,220 L505.5,220 L512,220 L518.5,220 L525,220 L531.5,220 L538,219.8 L544.5,219 L551,217.2 L557.5,214.5 L564,210.9 L570.5,206.6 L577,201.2 L583.5,195.3 L590,188.1 L596.5,180.1 L603,171.3 L609.5,161.5 L616,150.6 L622.5,138.4 L629,124.4 L635.5,108.9 L642,91.6 L648.5,72.1 L648.5,72.1 L652.4,58.9"/></circle>
<text x="190" y="246" text-anchor="middle" style="fill:var(--fg-2);font-size:11.5px;font-weight:400">momentum β</text>
<text x="525" y="246" text-anchor="middle" style="fill:var(--fg-2);font-size:11.5px;font-weight:400">momentum β</text>
</svg>
<p class="fig-cap">The same problem as the "match the curves" quiz (L = (w − 5)², η = 0.04), sweeping β from 0 to 0.99. More momentum helps only up to a point: settling time falls until β ≈ 0.55 (just beyond the critical value 0.514, where the roots become complex), then rises again as the overshoot and ringing grow. Past β = 0.9 it takes hundreds of steps.</p>
</div>

<details>
<summary><b>Try it yourself</b>: you are told "β = 0.7 on this problem". Smooth or ringing, and roughly how many steps?</summary>

$0.7>0.514$, so the roots are complex and the path rings (it overshoots by about 1.1). The sweep says it settles in about 30 steps: faster than $\beta=0$ (64 steps) but slower than $\beta\approx0.55$ (17 steps).

</details>

---

## 4.3 Nesterov Accelerated Gradient (NAG)

### 4.3.1 Idea: look before you leap

Momentum computes the gradient at the current point, **then** adds the large history step. By the time it notices the slope has reversed, it is already past the minimum. NAG takes the history step **tentatively**, measures the gradient **there**, and corrects:

$$\mathbf w_{\text{look}}=\mathbf w_t-\eta\beta\,\mathbf u_{t-1},\qquad \mathbf u_t=\beta\,\mathbf u_{t-1}+\nabla\mathcal L(\mathbf w_{\text{look}}),\qquad \mathbf w_{t+1}=\mathbf w_t-\eta\,\mathbf u_t.$$

```mermaid
flowchart LR
  W(("w_t")):::base --> L(("look-ahead<br/>w_t − ηβu")):::q
  L --> G(("gradient at<br/>look-ahead")):::warn
  G --> U(("u_t = βu + g")):::core
  U --> N(("w_{t+1} =<br/>w_t − ηu_t")):::good
  classDef base fill:#F7F7F9,stroke:#464646,stroke-width:3px,color:#1F1F1F,font-weight:bold
  classDef core fill:#E6ECF5,stroke:#1F3A60,stroke-width:3px,color:#1F3A60,font-weight:bold
  classDef good fill:#E3F1EE,stroke:#14645A,stroke-width:3px,color:#14645A,font-weight:bold
  classDef q fill:#EEE8F5,stroke:#5A3C82,stroke-width:3px,color:#5A3C82,font-weight:bold
  classDef warn fill:#F6E6E6,stroke:#962828,stroke-width:3px,color:#962828,font-weight:bold
```

<div class="fig" role="img" aria-label="Schematic of Nesterov look-ahead versus momentum on a parabola">
<svg viewBox="0 0 640 316" width="640" style="font-family:var(--font)" aria-hidden="true">
<line x1="50" y1="220" x2="590" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="50" y1="125" x2="590" y2="125" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="50" y1="30" x2="590" y2="30" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="80" y1="30" x2="80" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="200" y1="30" x2="200" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="320" y1="30" x2="320" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="440" y1="30" x2="440" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="560" y1="30" x2="560" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="50" y1="220" x2="590" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="50" y1="30" x2="50" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="80" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">-0.4</text><text x="200" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">-0.2</text><text x="320" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="440" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0.2</text><text x="560" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0.4</text><text x="43" y="224" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="43" y="129" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.1</text><text x="43" y="34" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.2</text>
<polyline points="56,36.1 61.9,44.3 67.9,52.2 73.8,60 79.7,67.7 85.7,75.1 91.6,82.3 97.5,89.4 103.5,96.3 109.4,103 115.3,109.5 121.3,115.8 127.2,121.9 133.1,127.8 139.1,133.6 145,139.2 150.9,144.6 156.9,149.8 162.8,154.8 168.7,159.6 174.7,164.3 180.6,168.7 186.5,173 192.4,177.1 198.4,181 204.3,184.7 210.2,188.2 216.2,191.6 222.1,194.7 228,197.7 234,200.5 239.9,203.1 245.8,205.5 251.8,207.7 257.7,209.8 263.6,211.6 269.6,213.3 275.5,214.8 281.4,216.1 287.4,217.2 293.3,218.1 299.2,218.9 305.2,219.4 311.1,219.8 317,220 323,220 328.9,219.8 334.8,219.4 340.8,218.9 346.7,218.1 352.6,217.2 358.6,216.1 364.5,214.8 370.4,213.3 376.4,211.6 382.3,209.8 388.2,207.7 394.2,205.5 400.1,203.1 406,200.5 412,197.7 417.9,194.7 423.8,191.6 429.8,188.2 435.7,184.7 441.6,181 447.6,177.1 453.5,173 459.4,168.7 465.3,164.3 471.3,159.6 477.2,154.8 483.1,149.8 489.1,144.6 495,139.2 500.9,133.6 506.9,127.8 512.8,121.9 518.7,115.8 524.7,109.5 530.6,103 536.5,96.3 542.5,89.4 548.4,82.3 554.3,75.1 560.3,67.7 566.2,60 572.1,52.2 578.1,44.3 584,36.1" fill="none" style="stroke:var(--line-strong);stroke-width:3;stroke-linejoin:round;stroke-linecap:round"/>
<line x1="375.8" y1="218.6" x2="477.8" y2="161.2" style="stroke:var(--red-ink);stroke-width:2.5;stroke-linecap:round"/>
<line x1="204.2" y1="191.5" x2="306.2" y2="226.4" style="stroke:var(--green-ink);stroke-width:2.5;stroke-linecap:round"/>
<line x1="426.8" y1="182.9" x2="426.8" y2="101.2" style="stroke:var(--muted);stroke-width:1.2;stroke-linecap:round;stroke-dasharray:3 3"/>
<line x1="255.2" y1="201.9" x2="255.2" y2="101.2" style="stroke:var(--muted);stroke-width:1.2;stroke-linecap:round;stroke-dasharray:3 3"/>
<circle cx="426.8" cy="189.9" r="7" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="255.2" cy="208.9" r="7" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<line x1="423.8" y1="101.2" x2="266.2" y2="101.2" style="stroke:var(--fg-2);stroke-width:2.4;stroke-linecap:round"/><polygon points="258.2,101.2 266.2,96.8 266.2,105.7" style="fill:var(--fg-2)"/>
<text x="341" y="92.2" text-anchor="middle" style="fill:var(--fg-2);font-size:11.5px;font-weight:700">history step  ηβu = 0.286</text>
<text x="428.8" y="215.9" text-anchor="middle" style="fill:var(--red-ink);font-size:11.5px;font-weight:700">w_t</text>
<text x="253.2" y="234.9" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">look-ahead</text>
<circle cx="60" cy="250" r="6" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<text x="72" y="254" text-anchor="start" style="fill:var(--fg-2);font-size:12px;font-weight:400">current w_t = 0.178:  slope here +0.356  →  "keep rolling"</text>
<circle cx="60" cy="272" r="6" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<text x="72" y="276" text-anchor="start" style="fill:var(--fg-2);font-size:12px;font-weight:400">look-ahead w = −0.108:  slope there −0.217  →  "brake!"</text>
<text x="320" y="304" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:700">lands at  −0.144 (momentum)   vs   −0.087 (NAG)</text>
</svg>
<p class="fig-cap">Both methods start from the identical state (w = 0.178, previous velocity 3.181). Momentum reads the slope where it stands (+0.356) and keeps pushing. NAG first takes the history step, reads the slope there (−0.217, already uphill on the far side) and brakes.</p>
</div>

**Line by line from the shared state** ($w=0.178$, previous velocity $u_{t-1}=3.181$, $\eta=0.1$, $\beta=0.9$, $\mathcal L=w^2$):

| Step | Momentum | NAG |
|---|---|---|
| where is the gradient read? | at $w=0.178$ | at $w_{\text{look}}=0.178-0.09\times3.181=-0.108$ |
| gradient there ($2w$) | $+0.356$ | $-0.217$ |
| new velocity $u=\beta u_{t-1}+g$ | $0.9\times3.181+0.356=3.219$ | $0.9\times3.181-0.217=2.646$ |
| new position $w-\eta u$ | $0.178-0.322=-0.144$ | $0.178-0.265=-0.087$ |

NAG saw trouble ahead and trimmed the velocity by 0.57; momentum, blind to it, pushed further past the minimum.

<details>
<summary><b>Try it yourself</b>: what does NAG become if β = 0?</summary>

With $\beta=0$ the look-ahead step $\eta\beta\mathbf u_{t-1}$ is zero, so the look-ahead point *is* the current point, and NAG is exactly plain gradient descent (and so is momentum). Look-ahead only matters when there is history to look ahead with.

</details>

### 4.3.2 [Ex] NAG on the same bowl

$\mathcal L=w^2$, $w_0=1$, $\eta=0.1$, $\beta=0.9$:

| $t$ | $w_{\text{look}}=w_t-0.09u_{t-1}$ | gradient at look | $u_t$ | $w_{t+1}$ |
|---|---|---|---|---|
| 0 | 1.000 | 2.000 | 2.000 | 0.800 |
| 1 | 0.620 | 1.240 | 3.040 | 0.496 |
| 2 | 0.222 | 0.445 | 3.181 | 0.178 |
| 3 | −0.108 | −0.217 | 2.646 | **−0.087** |

**[Intuition]** At $t=3$ the look-ahead point is already past 0, so NAG sees a **negative** gradient and brakes ($u$ falls from 3.18 to 2.65). Overshoot: **−0.087** vs momentum's −0.309. Smaller U-turns, faster settling.

**[!]** The look-ahead uses $\eta\beta\mathbf u_{t-1}$, not $\eta\mathbf u_{t-1}$.

<div class="fig" role="img" aria-label="Animation: three balls rolling into a parabola and their positions over time">
<svg viewBox="0 0 700 284" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="165" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">balls on the bowl L = w²</text>
<line x1="40" y1="220" x2="290" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="40" y1="106.7" x2="290" y2="106.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="60.8" y1="50" x2="60.8" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="165" y1="50" x2="165" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="269.2" y1="50" x2="269.2" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="40" y1="220" x2="290" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="40" y1="50" x2="40" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="60.8" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">-1</text><text x="165" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="269.2" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1</text><text x="33" y="224" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="33" y="110.7" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<polyline points="40,56.8 43.2,65 46.3,72.9 49.5,80.6 52.7,88.2 55.8,95.5 59,102.6 62.2,109.5 65.3,116.2 68.5,122.7 71.6,129 74.8,135 78,140.9 81.1,146.5 84.3,152 87.5,157.2 90.6,162.2 93.8,167 97,171.6 100.1,176 103.3,180.2 106.5,184.2 109.6,188 112.8,191.5 115.9,194.9 119.1,198 122.3,200.9 125.4,203.7 128.6,206.2 131.8,208.5 134.9,210.6 138.1,212.4 141.3,214.1 144.4,215.6 147.6,216.8 150.8,217.9 153.9,218.7 157.1,219.3 160.3,219.8 163.4,220 166.6,220 169.7,219.8 172.9,219.3 176.1,218.7 179.2,217.9 182.4,216.8 185.6,215.6 188.7,214.1 191.9,212.4 195.1,210.6 198.2,208.5 201.4,206.2 204.6,203.7 207.7,200.9 210.9,198 214.1,194.9 217.2,191.5 220.4,188 223.5,184.2 226.7,180.2 229.9,176 233,171.6 236.2,167 239.4,162.2 242.5,157.2 245.7,152 248.9,146.5 252,140.9 255.2,135 258.4,129 261.5,122.7 264.7,116.2 267.8,109.5 271,102.6 274.2,95.5 277.3,88.2 280.5,80.6 283.7,72.9 286.8,65 290,56.8" fill="none" style="stroke:var(--line-strong);stroke-width:2.5;stroke-linejoin:round;stroke-linecap:round"/>
<circle r="6" cx="269.2" cy="106.7" style="fill:var(--muted);stroke:var(--panel);stroke-width:1.5"><animate attributeName="cx" values="269.2;248.3;231.7;218.3;207.7;199.1;192.3;186.8;182.5;179;176.2;173.9;172.2;170.7;169.6;168.7;167.9;167.3;166.9;166.5;166.2;166;165.8;165.6;165.5;165.5" keyTimes="0;0.0375;0.075;0.1125;0.15;0.1875;0.225;0.2625;0.3;0.3375;0.375;0.4125;0.45;0.4875;0.525;0.5625;0.6;0.6375;0.675;0.7125;0.75;0.7875;0.825;0.8625;0.9;1" dur="10.0s" repeatCount="indefinite"/><animate attributeName="cy" values="106.7;147.5;173.6;190.3;201;207.8;212.2;215;216.8;218;218.7;219.2;219.5;219.7;219.8;219.9;219.9;219.9;220;220;220;220;220;220;220;220" keyTimes="0;0.0375;0.075;0.1125;0.15;0.1875;0.225;0.2625;0.3;0.3375;0.375;0.4125;0.45;0.4875;0.525;0.5625;0.6;0.6375;0.675;0.7125;0.75;0.7875;0.825;0.8625;0.9;1" dur="10.0s" repeatCount="indefinite"/></circle>
<circle r="7" cx="269.2" cy="106.7" style="fill:var(--blue-ink);stroke:var(--panel);stroke-width:1.5"><animate attributeName="cx" values="269.2;248.3;212.9;171.5;132.9;104.5;91.1;93.9;110.5;136.4;165.5;191.5;209.6;217;213.3;200.2;181.5;161.3;143.9;132.4;128.6;132.5;142.5;156;169.9;169.9" keyTimes="0;0.0375;0.075;0.1125;0.15;0.1875;0.225;0.2625;0.3;0.3375;0.375;0.4125;0.45;0.4875;0.525;0.5625;0.6;0.6375;0.675;0.7125;0.75;0.7875;0.825;0.8625;0.9;1" dur="10.0s" repeatCount="indefinite"/><animate attributeName="cy" values="106.7;147.5;196;219.6;209.2;181.8;163;167.2;189;211.5;220;212.7;199.2;191.8;195.7;207;217.2;219.9;215.3;208.9;206.2;209;214.7;219.1;219.7;219.7" keyTimes="0;0.0375;0.075;0.1125;0.15;0.1875;0.225;0.2625;0.3;0.3375;0.375;0.4125;0.45;0.4875;0.525;0.5625;0.6;0.6375;0.675;0.7125;0.75;0.7875;0.825;0.8625;0.9;1" dur="10.0s" repeatCount="indefinite"/></circle>
<circle r="6" cx="269.2" cy="106.7" style="fill:var(--green-ink);stroke:var(--panel);stroke-width:1.5"><animate attributeName="cx" values="269.2;248.3;216.7;183.5;156;137.9;130.4;131.8;139.5;150.2;160.8;169.3;174.5;176.4;175.5;172.7;169.2;165.8;163.2;161.7;161.3;161.7;162.7;163.8;164.9;164.9" keyTimes="0;0.0375;0.075;0.1125;0.15;0.1875;0.225;0.2625;0.3;0.3375;0.375;0.4125;0.45;0.4875;0.525;0.5625;0.6;0.6375;0.675;0.7125;0.75;0.7875;0.825;0.8625;0.9;1" dur="10.0s" repeatCount="indefinite"/><animate attributeName="cy" values="106.7;147.5;192.1;216.4;219.1;212.3;207.5;208.5;213.2;217.7;219.8;219.8;219;218.6;218.9;219.4;219.8;220;220;219.9;219.9;219.9;219.9;220;220;220" keyTimes="0;0.0375;0.075;0.1125;0.15;0.1875;0.225;0.2625;0.3;0.3375;0.375;0.4125;0.45;0.4875;0.525;0.5625;0.6;0.6375;0.675;0.7125;0.75;0.7875;0.825;0.8625;0.9;1" dur="10.0s" repeatCount="indefinite"/></circle>
<text x="515" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">position w_t over time</text>
<line x1="370" y1="211.3" x2="660" y2="211.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="370" y1="141.5" x2="660" y2="141.5" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="370" y1="71.8" x2="660" y2="71.8" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="370" y1="50" x2="370" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="442.5" y1="50" x2="442.5" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="515" y1="50" x2="515" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="587.5" y1="50" x2="587.5" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="660" y1="50" x2="660" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="370" y1="141.5" x2="660" y2="141.5" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="370" y1="220" x2="660" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="370" y1="50" x2="370" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="370" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="442.5" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">6</text><text x="515" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">12</text><text x="587.5" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">18</text><text x="660" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">24</text><text x="363" y="215.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">-0.8</text><text x="363" y="145.5" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="363" y="75.8" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.8</text>
<line x1="370" y1="141.5" x2="660" y2="141.5" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<polyline points="370,54.4 382.1,71.8 394.2,85.7 406.2,96.9 418.3,105.8 430.4,113 442.5,118.7 454.6,123.3 466.7,126.9 478.8,129.8 490.8,132.2 502.9,134 515,135.5 527.1,136.7 539.2,137.7 551.2,138.5 563.3,139.1 575.4,139.6 587.5,140 599.6,140.3 611.7,140.5 623.8,140.7 635.8,140.9 647.9,141 660,141.1" fill="none" style="stroke:var(--muted);stroke-width:2.6;stroke-linejoin:round;stroke-linecap:round"/>
<polyline points="370,54.4 382.1,71.8 394.2,101.4 406.2,136.1 418.3,168.4 430.4,192.1 442.5,203.3 454.6,201.1 466.7,187.1 478.8,165.4 490.8,141.2 502.9,119.4 515,104.2 527.1,98 539.2,101.2 551.2,112.1 563.3,127.8 575.4,144.7 587.5,159.2 599.6,168.8 611.7,172 623.8,168.7 635.8,160.4 647.9,149.1 660,137.4" fill="none" style="stroke:var(--blue-ink);stroke-width:2.8;stroke-linejoin:round;stroke-linecap:round"/>
<polyline points="370,54.4 382.1,71.8 394.2,98.3 406.2,126 418.3,149.1 430.4,164.2 442.5,170.5 454.6,169.3 466.7,162.9 478.8,154 490.8,145.1 502.9,138 515,133.6 527.1,132 539.2,132.8 551.2,135.1 563.3,138 575.4,140.9 587.5,143 599.6,144.3 611.7,144.7 623.8,144.3 635.8,143.5 647.9,142.5 660,141.6" fill="none" style="stroke:var(--green-ink);stroke-width:2.8;stroke-linejoin:round;stroke-linecap:round"/>
<circle cx="442.5" cy="203.3" r="4" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="450.5" y="217.3" text-anchor="start" style="fill:var(--blue-ink);font-size:10.5px;font-weight:700">momentum dips to −0.71</text>
<circle cx="442.5" cy="170.5" r="4" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<text x="469.1" y="174.5" text-anchor="start" style="fill:var(--green-ink);font-size:10.5px;font-weight:700">NAG dips to −0.33</text>
<line x1="200" y1="270" x2="222" y2="270" style="stroke:var(--muted);stroke-width:3;stroke-linecap:round"/><text x="228" y="274" text-anchor="start" style="fill:var(--fg-2);font-size:11.5px;font-weight:400">vanilla GD</text><line x1="330" y1="270" x2="352" y2="270" style="stroke:var(--blue-ink);stroke-width:3;stroke-linecap:round"/><text x="358" y="274" text-anchor="start" style="fill:var(--fg-2);font-size:11.5px;font-weight:400">momentum</text><line x1="460" y1="270" x2="482" y2="270" style="stroke:var(--green-ink);stroke-width:3;stroke-linecap:round"/><text x="488" y="274" text-anchor="start" style="fill:var(--fg-2);font-size:11.5px;font-weight:400">NAG</text>
<text x="515" y="257" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">step t</text>
</svg>
<p class="fig-cap">The same bowl (L = w², η = 0.1, β = 0.9). Vanilla GD (grey) slows as the slope flattens, momentum (blue) arrives fast but sails past the bottom and rings, and NAG (green) brakes earlier so its overshoot is less than half as deep.</p>
</div>

**Read the animation.** The grey ball (vanilla GD) never leaves the right side: its steps shrink with the slope. The blue ball (momentum) builds up speed, shoots past 0 to −0.71 and has to turn around again and again. The green ball (NAG) is already braking when it crosses 0 and only dips to −0.33. After 24 steps NAG is within 0.001 of the minimum, vanilla GD within 0.005, and momentum (still ringing) within 0.05: speed is not the same as settling.

---

## 4.4 Stochastic and mini-batch gradient descent

### 4.4.1 The cost problem

The true gradient is a sum over all $N$ examples: $\nabla\mathcal L=\sum_i\nabla\mathcal L_i$. One exact step = one full pass over the data.

| Method | Examples per update | Updates per epoch | Gradient quality |
|---|---|---|---|
| Batch (vanilla) GD | $N$ | 1 | exact |
| Mini-batch GD | $B$ | $\lceil N/B\rceil$ | noisy, variance $\propto1/B$ |
| Stochastic GD | 1 | $N$ | very noisy |

- **Epoch** = one pass over the entire data. **Step** = one parameter update.
- The mini-batch gradient is an **unbiased estimate** of the true gradient. If per-example gradients have variance $s^2$, the average of $B$ has variance $s^2/B$.

<div class="fig" role="img" aria-label="Bars showing how many updates one epoch takes for batch, mini-batch and stochastic gradient descent">
<svg viewBox="0 0 700 270" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="350" y="22" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">one epoch over N = 1000 examples</text>
<text x="30" y="64" text-anchor="start" style="fill:var(--fg);font-size:12px;font-weight:700">batch GD</text>
<text x="30" y="78" text-anchor="start" style="fill:var(--muted);font-size:11px;font-weight:400">1 update</text>
<rect x="130" y="50" width="540" height="34" rx="6" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:2"/>
<text x="400" y="72" text-anchor="middle" style="fill:var(--blue-ink);font-size:12px;font-weight:700">all 1000 examples → 1 exact gradient</text>
<text x="30" y="134" text-anchor="start" style="fill:var(--fg);font-size:12px;font-weight:700">mini-batch</text>
<text x="30" y="148" text-anchor="start" style="fill:var(--muted);font-size:11px;font-weight:400">B = 64: 16 updates</text>
<rect x="130" y="112" width="32.6" height="40" rx="5" style="fill:var(--green);stroke:var(--green-ink);stroke-width:2"/>
<text x="146.3" y="136" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">64</text>
<text x="146.3" y="106" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">1</text>
<rect x="129" y="111" width="34.6" height="42" rx="6" opacity="0" style="fill:none;stroke:var(--red-ink);stroke-width:3"><animate attributeName="opacity" values="0;0;1;1;0;0" keyTimes="0;0.05;0.0625;0.1063;0.1188;1" dur="8.0s" repeatCount="indefinite"/></rect>
<rect x="166.6" y="112" width="32.6" height="40" rx="5" style="fill:var(--green);stroke:var(--green-ink);stroke-width:2"/>
<text x="182.9" y="136" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">64</text>
<text x="182.9" y="106" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">2</text>
<rect x="165.6" y="111" width="34.6" height="42" rx="6" opacity="0" style="fill:none;stroke:var(--red-ink);stroke-width:3"><animate attributeName="opacity" values="0;0;1;1;0;0" keyTimes="0;0.1;0.1125;0.1562;0.1688;1" dur="8.0s" repeatCount="indefinite"/></rect>
<rect x="203.2" y="112" width="32.6" height="40" rx="5" style="fill:var(--green);stroke:var(--green-ink);stroke-width:2"/>
<text x="219.5" y="136" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">64</text>
<text x="219.5" y="106" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">3</text>
<rect x="202.2" y="111" width="34.6" height="42" rx="6" opacity="0" style="fill:none;stroke:var(--red-ink);stroke-width:3"><animate attributeName="opacity" values="0;0;1;1;0;0" keyTimes="0;0.15;0.1625;0.2063;0.2188;1" dur="8.0s" repeatCount="indefinite"/></rect>
<rect x="239.8" y="112" width="32.6" height="40" rx="5" style="fill:var(--green);stroke:var(--green-ink);stroke-width:2"/>
<text x="256.1" y="136" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">64</text>
<text x="256.1" y="106" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">4</text>
<rect x="238.8" y="111" width="34.6" height="42" rx="6" opacity="0" style="fill:none;stroke:var(--red-ink);stroke-width:3"><animate attributeName="opacity" values="0;0;1;1;0;0" keyTimes="0;0.2;0.2125;0.2563;0.2688;1" dur="8.0s" repeatCount="indefinite"/></rect>
<rect x="276.4" y="112" width="32.6" height="40" rx="5" style="fill:var(--green);stroke:var(--green-ink);stroke-width:2"/>
<text x="292.7" y="136" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">64</text>
<text x="292.7" y="106" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">5</text>
<rect x="275.4" y="111" width="34.6" height="42" rx="6" opacity="0" style="fill:none;stroke:var(--red-ink);stroke-width:3"><animate attributeName="opacity" values="0;0;1;1;0;0" keyTimes="0;0.25;0.2625;0.3063;0.3187;1" dur="8.0s" repeatCount="indefinite"/></rect>
<rect x="313" y="112" width="32.6" height="40" rx="5" style="fill:var(--green);stroke:var(--green-ink);stroke-width:2"/>
<text x="329.3" y="136" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">64</text>
<text x="329.3" y="106" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">6</text>
<rect x="312" y="111" width="34.6" height="42" rx="6" opacity="0" style="fill:none;stroke:var(--red-ink);stroke-width:3"><animate attributeName="opacity" values="0;0;1;1;0;0" keyTimes="0;0.3;0.3125;0.3563;0.3688;1" dur="8.0s" repeatCount="indefinite"/></rect>
<rect x="349.6" y="112" width="32.6" height="40" rx="5" style="fill:var(--green);stroke:var(--green-ink);stroke-width:2"/>
<text x="365.9" y="136" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">64</text>
<text x="365.9" y="106" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">7</text>
<rect x="348.6" y="111" width="34.6" height="42" rx="6" opacity="0" style="fill:none;stroke:var(--red-ink);stroke-width:3"><animate attributeName="opacity" values="0;0;1;1;0;0" keyTimes="0;0.35;0.3625;0.4063;0.4188;1" dur="8.0s" repeatCount="indefinite"/></rect>
<rect x="386.2" y="112" width="32.6" height="40" rx="5" style="fill:var(--green);stroke:var(--green-ink);stroke-width:2"/>
<text x="402.5" y="136" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">64</text>
<text x="402.5" y="106" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">8</text>
<rect x="385.2" y="111" width="34.6" height="42" rx="6" opacity="0" style="fill:none;stroke:var(--red-ink);stroke-width:3"><animate attributeName="opacity" values="0;0;1;1;0;0" keyTimes="0;0.4;0.4125;0.4563;0.4688;1" dur="8.0s" repeatCount="indefinite"/></rect>
<rect x="422.8" y="112" width="32.6" height="40" rx="5" style="fill:var(--green);stroke:var(--green-ink);stroke-width:2"/>
<text x="439.1" y="136" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">64</text>
<text x="439.1" y="106" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">9</text>
<rect x="421.8" y="111" width="34.6" height="42" rx="6" opacity="0" style="fill:none;stroke:var(--red-ink);stroke-width:3"><animate attributeName="opacity" values="0;0;1;1;0;0" keyTimes="0;0.45;0.4625;0.5062;0.5188;1" dur="8.0s" repeatCount="indefinite"/></rect>
<rect x="459.4" y="112" width="32.6" height="40" rx="5" style="fill:var(--green);stroke:var(--green-ink);stroke-width:2"/>
<text x="475.7" y="136" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">64</text>
<text x="475.7" y="106" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">10</text>
<rect x="458.4" y="111" width="34.6" height="42" rx="6" opacity="0" style="fill:none;stroke:var(--red-ink);stroke-width:3"><animate attributeName="opacity" values="0;0;1;1;0;0" keyTimes="0;0.5;0.5125;0.5563;0.5687;1" dur="8.0s" repeatCount="indefinite"/></rect>
<rect x="496" y="112" width="32.6" height="40" rx="5" style="fill:var(--green);stroke:var(--green-ink);stroke-width:2"/>
<text x="512.3" y="136" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">64</text>
<text x="512.3" y="106" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">11</text>
<rect x="495" y="111" width="34.6" height="42" rx="6" opacity="0" style="fill:none;stroke:var(--red-ink);stroke-width:3"><animate attributeName="opacity" values="0;0;1;1;0;0" keyTimes="0;0.55;0.5625;0.6063;0.6188;1" dur="8.0s" repeatCount="indefinite"/></rect>
<rect x="532.6" y="112" width="32.6" height="40" rx="5" style="fill:var(--green);stroke:var(--green-ink);stroke-width:2"/>
<text x="548.9" y="136" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">64</text>
<text x="548.9" y="106" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">12</text>
<rect x="531.6" y="111" width="34.6" height="42" rx="6" opacity="0" style="fill:none;stroke:var(--red-ink);stroke-width:3"><animate attributeName="opacity" values="0;0;1;1;0;0" keyTimes="0;0.6;0.6125;0.6563;0.6688;1" dur="8.0s" repeatCount="indefinite"/></rect>
<rect x="569.2" y="112" width="32.6" height="40" rx="5" style="fill:var(--green);stroke:var(--green-ink);stroke-width:2"/>
<text x="585.5" y="136" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">64</text>
<text x="585.5" y="106" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">13</text>
<rect x="568.2" y="111" width="34.6" height="42" rx="6" opacity="0" style="fill:none;stroke:var(--red-ink);stroke-width:3"><animate attributeName="opacity" values="0;0;1;1;0;0" keyTimes="0;0.65;0.6625;0.7063;0.7188;1" dur="8.0s" repeatCount="indefinite"/></rect>
<rect x="605.8" y="112" width="32.6" height="40" rx="5" style="fill:var(--green);stroke:var(--green-ink);stroke-width:2"/>
<text x="622.2" y="136" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">64</text>
<text x="622.2" y="106" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">14</text>
<rect x="604.8" y="111" width="34.6" height="42" rx="6" opacity="0" style="fill:none;stroke:var(--red-ink);stroke-width:3"><animate attributeName="opacity" values="0;0;1;1;0;0" keyTimes="0;0.7;0.7125;0.7563;0.7688;1" dur="8.0s" repeatCount="indefinite"/></rect>
<rect x="642.5" y="112" width="32.6" height="40" rx="5" style="fill:var(--green);stroke:var(--green-ink);stroke-width:2"/>
<text x="658.8" y="136" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">64</text>
<text x="658.8" y="106" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">15</text>
<rect x="641.5" y="111" width="34.6" height="42" rx="6" opacity="0" style="fill:none;stroke:var(--red-ink);stroke-width:3"><animate attributeName="opacity" values="0;0;1;1;0;0" keyTimes="0;0.75;0.7625;0.8063;0.8188;1" dur="8.0s" repeatCount="indefinite"/></rect>
<rect x="679.1" y="112" width="20.4" height="40" rx="5" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:2"/>
<text x="689.2" y="136" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">40</text>
<text x="689.2" y="106" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">16</text>
<rect x="678.1" y="111" width="22.4" height="42" rx="6" opacity="0" style="fill:none;stroke:var(--red-ink);stroke-width:3"><animate attributeName="opacity" values="0;0;1;1;0;0" keyTimes="0;0.8;0.8125;0.8563;0.8688;1" dur="8.0s" repeatCount="indefinite"/></rect>
<text x="30" y="204" text-anchor="start" style="fill:var(--fg);font-size:12px;font-weight:700">SGD</text>
<text x="30" y="218" text-anchor="start" style="fill:var(--muted);font-size:11px;font-weight:400">1000 updates</text>
<line x1="130" y1="206" x2="670" y2="206" style="stroke:var(--red-ink);stroke-width:30;stroke-dasharray:1.6 1.4;opacity:.6"/>
<rect x="225" y="194" width="350" height="24" rx="8" style="fill:var(--panel);stroke:var(--line-strong);stroke-width:1.5"/>
<text x="400" y="211" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">one update per example (a thousand thin slices)</text>
<text x="350" y="256" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">⌈1000 / 64⌉ = ⌈15.625⌉ = 16 updates:  15 full batches of 64 and a last batch of only 40</text>
</svg>
<p class="fig-cap">The ceiling in ⌈N/B⌉ is the short last batch: 15 × 64 = 960 examples leave 40 over, and those 40 still get their own update. The red frame sweeps the 16 updates of one epoch.</p>
</div>

**Why mini-batch gradients are unbiased, with numbers.** Suppose four examples have gradients $2,\ 4,\ 6,\ 8$, so the true (full-batch) gradient is their mean, $5$.

| Method | What it uses | Possible values | Average over all choices |
|---|---|---|---|
| batch | all 4 examples | 5 | 5 |
| SGD ($B=1$) | one example | 2, 4, 6, 8 | 5 |
| mini-batch ($B=2$) | one of the 6 pairs | 3, 4, 5, 5, 6, 7 | 5 |

Every method is right *on average*; they differ in how far a single draw can be from 5. One example can be off by 3, a pair by at most 2: bigger batches have a narrower spread.

### 4.4.2 [Ex] Counting updates

| Data | Answer |
|---|---|
| $N=100{,}000$, vanilla GD | **1** per epoch |
| same, $B=50$ | $100000/50=$ **2000** |
| $N=1000$, $B=64$ | $\lceil15.625\rceil=$ **16** (last batch has 40) |
| $N=50{,}000$, $B=128$, 3 epochs | $\lceil390.6\rceil\times3=$ **1173** |

**[!]** Never round down; SGD's count equals $N$.

### 4.4.3 Batch size trade-off

**[Ex]** *End-term:* batch 32 → 128, same data and $\eta$.

| Statement | Verdict |
|---|---|
| lower-variance gradient estimate, fewer updates per epoch | ✓ |
| higher variance | ✗ |
| updates per epoch increase 4× | ✗ (they decrease 4×) |
| guarantees a better minimum | ✗ |

**[Ex]** *Quiz 1 (multi-select).*

| Statement | Verdict |
|---|---|
| SGD ($B=1$) computes the true gradient each step | ✗ (one example only) |
| Mini-batch: one epoch = $\lceil N/B\rceil$ updates | ✓ |
| Momentum can overshoot a narrow valley | ✓ |
| Batch GD decreases the loss each step for small enough $\eta$ on a smooth loss | ✓ |

**[Intuition]** The noise of small batches is not all bad: it can shake parameters out of shallow minima and saddle regions. But a single stochastic step is **not** guaranteed to reduce the total loss. Momentum and NAG work with mini-batches unchanged, and their averaging also smooths the noise.

<div class="fig" role="img" aria-label="Bar chart of gradient noise versus batch size and simulated noisy descent paths">
<svg viewBox="0 0 700 282" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="160" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">gradient noise ∝ 1/√B</text>
<line x1="50" y1="220" x2="270" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<rect x="62" y="70" width="30" height="150" rx="3" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<text x="77" y="65" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">1</text>
<text x="77" y="236" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">B=1</text>
<rect x="103" y="145" width="30" height="75" rx="3" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<text x="118" y="140" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">0.5</text>
<text x="118" y="236" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">B=4</text>
<rect x="144" y="182.5" width="30" height="37.5" rx="3" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<text x="159" y="177.5" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">0.25</text>
<text x="159" y="236" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">B=16</text>
<rect x="185" y="201.2" width="30" height="18.8" rx="3" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<text x="200" y="196.2" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">0.125</text>
<text x="200" y="236" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">B=64</text>
<rect x="226" y="210.6" width="30" height="9.4" rx="3" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<text x="241" y="205.6" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">0.0625</text>
<text x="241" y="236" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">B=256</text>
<text x="505" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">simulated SGD runs, L = w², start w = 1</text>
<line x1="350" y1="186" x2="660" y2="186" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="350" y1="129.3" x2="660" y2="129.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="350" y1="72.7" x2="660" y2="72.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="350" y1="50" x2="350" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="427.5" y1="50" x2="427.5" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="505" y1="50" x2="505" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="582.5" y1="50" x2="582.5" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="660" y1="50" x2="660" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="350" y1="129.3" x2="660" y2="129.3" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="350" y1="220" x2="660" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="350" y1="50" x2="350" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="350" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="427.5" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">10</text><text x="505" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">20</text><text x="582.5" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">30</text><text x="660" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">40</text><text x="343" y="190" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">-1</text><text x="343" y="133.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="343" y="76.7" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<polyline points="350,72.7 357.8,79.7 365.5,98.3 373.2,100.6 381,101 388.8,90.9 396.5,94.9 404.2,120.7 412,129.7 419.8,147.2 427.5,147.9 435.2,150.9 443,149.7 450.8,117.3 458.5,134.3 466.2,141.9 474,147.9 481.8,115.4 489.5,88.5 497.2,81.6 505,83.2 512.8,97.6 520.5,103.2 528.2,117.3 536,108.7 543.8,118.1 551.5,127.1 559.2,116.3 567,148.1 574.8,153.8 582.5,169.3 590.2,150.7 598,133.9 605.8,127.1 613.5,125.8 621.2,137.2 629,139.9 636.8,130.1 644.5,113.7 652.2,108 660,133" fill="none" style="stroke:var(--red-ink);stroke-width:2.2;stroke-linejoin:round;stroke-linecap:round"/>
<polyline points="350,72.7 357.8,82.9 365.5,94.4 373.2,100.4 381,104.8 388.8,105.8 396.5,109.6 404.2,118.3 412,122.3 419.8,128.1 427.5,129.4 435.2,131.1 443,131.5 450.8,124 458.5,128.7 466.2,131 474,132.8 481.8,124.9 489.5,118.4 497.2,116.8 505,117.3 512.8,121 520.5,122.5 528.2,126.1 536,124 543.8,126.4 551.5,128.6 559.2,126 567,133.9 574.8,135.4 582.5,139.3 590.2,134.6 598,130.4 605.8,128.8 613.5,128.4 621.2,131.3 629,132 636.8,129.5 644.5,125.4 652.2,124 660,130.2" fill="none" style="stroke:var(--yellow-ink);stroke-width:2.2;stroke-linejoin:round;stroke-linecap:round"/>
<polyline points="350,72.7 357.8,83.7 365.5,93.4 373.2,100.3 381,105.8 388.8,109.5 396.5,113.3 404.2,117.7 412,120.4 419.8,123.3 427.5,124.8 435.2,126.1 443,127 450.8,125.7 458.5,127.3 466.2,128.2 474,129 481.8,127.3 489.5,125.8 497.2,125.6 505,125.8 512.8,126.9 520.5,127.3 528.2,128.3 536,127.8 543.8,128.4 551.5,129 559.2,128.4 567,130.4 574.8,130.8 582.5,131.8 590.2,130.6 598,129.6 605.8,129.2 613.5,129.1 621.2,129.8 629,130 636.8,129.4 644.5,128.3 652.2,128 660,129.6" fill="none" style="stroke:var(--green-ink);stroke-width:2.2;stroke-linejoin:round;stroke-linecap:round"/>
<line x1="360" y1="270" x2="382" y2="270" style="stroke:var(--red-ink);stroke-width:3;stroke-linecap:round"/><text x="388" y="274" text-anchor="start" style="fill:var(--fg-2);font-size:11.5px;font-weight:400">B = 1</text><line x1="450" y1="270" x2="472" y2="270" style="stroke:var(--yellow-ink);stroke-width:3;stroke-linecap:round"/><text x="478" y="274" text-anchor="start" style="fill:var(--fg-2);font-size:11.5px;font-weight:400">B = 16</text><line x1="540" y1="270" x2="562" y2="270" style="stroke:var(--green-ink);stroke-width:3;stroke-linecap:round"/><text x="568" y="274" text-anchor="start" style="fill:var(--fg-2);font-size:11.5px;font-weight:400">B = 256</text>
<text x="505" y="250" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">step t</text>
</svg>
<p class="fig-cap">Left: averaging B per-example gradients divides the noise (standard deviation) by √B. Right: an illustrative simulation (true gradient 2w plus noise of size 3/√B, fixed random seed). Small batches keep jittering around the minimum; large batches settle.</p>
</div>

<details>
<summary><b>Try it yourself</b>: N = 2550 and B = 100. How many updates per epoch, and how big is the last batch?</summary>

$\lceil2550/100\rceil=\lceil25.5\rceil=26$ updates. Twenty-five full batches use 2500 examples, so the last batch has $2550-2500=50$.

</details>

### 4.4.4 Choosing $\eta$ in practice

- **Log-scale search:** try $10^{-4},10^{-3},10^{-2},10^{-1}$ for a few epochs; keep the fastest one that does not blow up; refine around it.
- **Line search:** at each step try several $\eta$ along $-\nabla\mathcal L$ and keep the best. More evaluations per step, but a safe, large move.

<div class="fig" role="img" aria-label="Plot of loss after twenty steps against the learning rate on a log scale">
<svg viewBox="0 0 640 290" width="640" style="font-family:var(--font)" aria-hidden="true">
<line x1="70" y1="240" x2="570" y2="240" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="70" y1="206.7" x2="570" y2="206.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="70" y1="173.3" x2="570" y2="173.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="70" y1="140" x2="570" y2="140" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="70" y1="106.7" x2="570" y2="106.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="70" y1="73.3" x2="570" y2="73.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="70" y1="40" x2="570" y2="40" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="70" y1="40" x2="70" y2="240" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="186.3" y1="40" x2="186.3" y2="240" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="302.6" y1="40" x2="302.6" y2="240" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="418.8" y1="40" x2="418.8" y2="240" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="535.1" y1="40" x2="535.1" y2="240" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/><line x1="70" y1="240" x2="570" y2="240" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><line x1="70" y1="40" x2="70" y2="240" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/><text x="70" y="255" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1e-4</text><text x="186.3" y="255" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1e-3</text><text x="302.6" y="255" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1e-2</text><text x="418.8" y="255" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1e-1</text><text x="535.1" y="255" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1</text><text x="63" y="244" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">-8</text><text x="63" y="210.7" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">-6</text><text x="63" y="177.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">-4</text><text x="63" y="144" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">-2</text><text x="63" y="110.7" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text><text x="63" y="77.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">2</text><text x="63" y="44" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">4</text>
<line x1="70" y1="106.7" x2="570" y2="106.7" style="stroke:var(--muted);stroke-width:1.3;stroke-linecap:round;stroke-dasharray:5 4"/>
<polyline points="70,106.7 71.9,106.7 73.9,106.7 75.8,106.7 77.7,106.7 79.7,106.7 81.6,106.7 83.5,106.7 85.4,106.7 87.4,106.7 89.3,106.8 91.2,106.8 93.2,106.8 95.1,106.8 97,106.8 99,106.8 100.9,106.8 102.8,106.8 104.7,106.8 106.7,106.8 108.6,106.8 110.5,106.8 112.5,106.8 114.4,106.8 116.3,106.8 118.3,106.8 120.2,106.8 122.1,106.8 124.1,106.8 126,106.8 127.9,106.8 129.8,106.9 131.8,106.9 133.7,106.9 135.6,106.9 137.6,106.9 139.5,106.9 141.4,106.9 143.4,106.9 145.3,106.9 147.2,106.9 149.2,106.9 151.1,107 153,107 154.9,107 156.9,107 158.8,107 160.7,107 162.7,107 164.6,107 166.5,107.1 168.5,107.1 170.4,107.1 172.3,107.1 174.2,107.1 176.2,107.1 178.1,107.2 180,107.2 182,107.2 183.9,107.2 185.8,107.2 187.8,107.3 189.7,107.3 191.6,107.3 193.6,107.3 195.5,107.4 197.4,107.4 199.3,107.4 201.3,107.4 203.2,107.5 205.1,107.5 207.1,107.5 209,107.6 210.9,107.6 212.9,107.6 214.8,107.7 216.7,107.7 218.6,107.8 220.6,107.8 222.5,107.9 224.4,107.9 226.4,108 228.3,108 230.2,108.1 232.2,108.1 234.1,108.2 236,108.2 238,108.3 239.9,108.3 241.8,108.4 243.7,108.5 245.7,108.6 247.6,108.6 249.5,108.7 251.5,108.8 253.4,108.9 255.3,108.9 257.3,109 259.2,109.1 261.1,109.2 263.1,109.3 265,109.4 266.9,109.5 268.8,109.7 270.8,109.8 272.7,109.9 274.6,110 276.6,110.1 278.5,110.3 280.4,110.4 282.4,110.6 284.3,110.7 286.2,110.9 288.1,111.1 290.1,111.2 292,111.4 293.9,111.6 295.9,111.8 297.8,112 299.7,112.2 301.7,112.4 303.6,112.6 305.5,112.9 307.5,113.1 309.4,113.4 311.3,113.6 313.2,113.9 315.2,114.2 317.1,114.5 319,114.8 321,115.1 322.9,115.5 324.8,115.8 326.8,116.2 328.7,116.5 330.6,116.9 332.5,117.3 334.5,117.8 336.4,118.2 338.3,118.7 340.3,119.2 342.2,119.6 344.1,120.2 346.1,120.7 348,121.3 349.9,121.9 351.9,122.5 353.8,123.1 355.7,123.8 357.6,124.4 359.6,125.2 361.5,125.9 363.4,126.7 365.4,127.5 367.3,128.3 369.2,129.2 371.2,130.1 373.1,131.1 375,132.1 376.9,133.1 378.9,134.2 380.8,135.3 382.7,136.5 384.7,137.7 386.6,139 388.5,140.3 390.5,141.7 392.4,143.2 394.3,144.7 396.3,146.3 398.2,147.9 400.1,149.7 402,151.5 404,153.4 405.9,155.4 407.8,157.4 409.8,159.6 411.7,161.9 413.6,164.3 415.6,166.8 417.5,169.4 419.4,172.1 421.4,175 423.3,178 425.2,181.2 427.1,184.5 429.1,188 431,191.7 432.9,195.6 434.9,199.7 436.8,204 438.7,208.5 440.7,213.3 442.6,218.4 444.5,223.7 446.4,229.4 448.4,235.4 450.3,240 452.2,240 454.2,240 456.1,240 458,240 460,240 461.9,240 463.8,240 465.8,240 467.7,240 469.6,240 471.5,240 473.5,240 475.4,240 477.3,240 479.3,240 481.2,240 483.1,240 485.1,240 487,240 488.9,240 490.8,240 492.8,240 494.7,240 496.6,240 498.6,240 500.5,240 502.4,240 504.4,240 506.3,240 508.2,240 510.2,240 512.1,240 514,240 515.9,240 517.9,240 519.8,240 521.7,240 523.7,240 525.6,228.5 527.5,201.4 529.5,175.6 531.4,151.1 533.3,127.6 535.3,105.1 537.2,83.5 539.1,62.5 541,42.3 543,22.7 544.9,3.6 546.8,-15 548.8,-33.1 550.7,-50.8 552.6,-68.1 554.6,-85.1 556.5,-101.7 558.4,-118 560.3,-134 562.3,-149.8 564.2,-165.3 566.1,-180.6 568.1,-195.6 570,-210.5" fill="none" style="stroke:var(--blue-ink);stroke-width:3;stroke-linejoin:round;stroke-linecap:round"/>
<text x="180.5" y="101" text-anchor="middle" style="fill:var(--yellow-ink);font-size:11.5px;font-weight:700">too small:</text>
<text x="180.5" y="117" text-anchor="middle" style="fill:var(--yellow-ink);font-size:11.5px;font-weight:700">barely moves</text>
<text x="451.4" y="223.3" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">sweet spot (loss ≈ 0)</text>
<text x="525.1" y="98.7" text-anchor="end" style="fill:var(--red-ink);font-size:11.5px;font-weight:700">η = 1: bounces</text>
<text x="525.1" y="56.7" text-anchor="end" style="fill:var(--red-ink);font-size:11.5px;font-weight:700">η &gt; 1: diverges</text>
<text x="320" y="276" text-anchor="middle" style="fill:var(--fg-2);font-size:12px;font-weight:400">learning rate η (log scale)</text>
<text x="22" y="140" text-anchor="middle" style="fill:var(--fg-2);font-size:12px;font-weight:600" transform="rotate(-90 22 140)">log₁₀(loss after 20 steps)</text>
</svg>
<p class="fig-cap">A log-scale learning-rate search on L = w² (so λ = 2): the loss after 20 steps. Tiny rates barely move, the minimum is at η = 1/λ = 0.5 (exact in one step), η = 1 = 2/λ bounces forever, and anything larger diverges. This is the U-shape you look for in practice.</p>
</div>

---

## 4.5 Week-4 exam toolkit & practice set

**Diagram — Week 4 at a glance**

```mermaid
flowchart TD
  Q(("Bowl: e ← (1−ηλ)e<br/>η < 2/λ_max")):::core --> MOM(("Momentum:<br/>u = βu + g")):::good
  MOM --> NAG(("NAG: gradient<br/>at look-ahead")):::good
  Q --> MB(("Mini-batch:<br/>⌈N/B⌉ steps/epoch")):::core
  Q --> ADA(("Week 5: per-coordinate<br/>η / √v")):::q
  ADA --> ADAM(("Adam: m̂ / √v̂<br/>first step η·sign g")):::warn
  Q --> SCH(("Week 5 schedules:<br/>decay, cyclic, cosine")):::q
  classDef core fill:#E6ECF5,stroke:#1F3A60,stroke-width:3px,color:#1F3A60,font-weight:bold
  classDef good fill:#E3F1EE,stroke:#14645A,stroke-width:3px,color:#14645A,font-weight:bold
  classDef q fill:#EEE8F5,stroke:#5A3C82,stroke-width:3px,color:#5A3C82,font-weight:bold
  classDef warn fill:#F6E6E6,stroke:#962828,stroke-width:3px,color:#962828,font-weight:bold
```

### 4.5.1 Recognition rules

| See | Think |
|---|---|
| quadratic loss + given $\eta$ | factor $1-\eta\lambda_i$ per coordinate; $\lvert\cdot\rvert>1$ diverges |
| "which coordinate diverges" | the one with the largest curvature |
| "match curves to $\beta$" | more ringing = larger $\beta$; none = $\beta=0$ |
| "updates per epoch" | batch 1, SGD $N$, mini-batch $\lceil N/B\rceil$ |
| "larger batch" | lower variance, fewer updates, no better-minimum guarantee |
| NAG | gradient at $\mathbf w_t-\eta\beta\mathbf u_{t-1}$ |

### 4.5.2 Formula sheet

| Formula | Method |
|---|---|
| $e_{t+1}=(1-\eta\lambda)e_t$; $\eta<2/\lambda$ | GD on a bowl |
| $\mathbf u_t=\beta\mathbf u_{t-1}+\nabla\mathbf w_t$, $\mathbf w\leftarrow\mathbf w-\eta\mathbf u_t$ | momentum |
| gradient at $\mathbf w_t-\eta\beta\mathbf u_{t-1}$ | NAG |

### 4.5.3 Practice set

1. $\mathcal L=(w-3)^2$, $w_0=0$, $\eta=0.25$. Find $w_1,w_2$.
2. $f=\tfrac12(4x^2+y^2)$ from $(1,1)$, $\eta=0.4$: which coordinate oscillates? Does it converge?
3. $N=50{,}000$, $B=128$: updates in one epoch?
4. Show that with a constant gradient $g$, momentum's velocity approaches $g/(1-\beta)$.
5. For $\eta\lambda=0.08$, for which $\beta$ does momentum **not** oscillate?
6. Creative: your training loss falls quickly, then the curve becomes jagged and flat. Name two changes from this week that could help, and why.

### 4.5.4 Answers

1. Error factor $1-0.5=0.5$: $w_1=1.5$, $w_2=2.25$.
2. $r_x=1-1.6=-0.6$: oscillates but converges; $r_y=0.6$.
3. $\lceil390.625\rceil=391$.
4. Fixed point of $u=\beta u+g$ gives $u(1-\beta)=g$.
5. Real roots need $(0.92+\beta)^2\ge4\beta$, i.e. $\beta\le0.514$.
6. For example: a **decaying or cosine schedule** (smaller steps reduce the jitter near the minimum), a **larger batch** (lower-variance gradients), or **momentum/Adam** (average out noise). Restarts help if the flat region is a saddle.

### 4.5.5 Worked solutions, line by line

**Q1.** $\mathcal L=(w-3)^2$, $w_0=0$, $\eta=0.25$.

| Line | Calculation | Result |
|---|---|---|
| 1 | gradient at $w_0$: $2(w_0-3)=2(0-3)$ | $-6$ |
| 2 | step: $w_1=w_0-\eta g=0-0.25\times(-6)$ | $w_1=1.5$ |
| 3 | gradient at $w_1$: $2(1.5-3)$ | $-3$ |
| 4 | step: $w_2=1.5-0.25\times(-3)$ | $w_2=2.25$ |
| 5 | check with the factor: error $3\to1.5\to0.75$, each step times $1-\eta\lambda=0.5$ | ✓ |

**Q2.** $f=\tfrac12(4x^2+y^2)$, $\eta=0.4$. The curvatures are $\lambda_x=4$ and $\lambda_y=1$, so $r_x=1-0.4\times4=-0.6$ and $r_y=1-0.4\times1=0.6$. Both have $\lvert r\rvert<1$, so both coordinates converge; $x$ flips sign each step (oscillates), $y$ does not.
