---
title: "Week 7 Supplementary: Weight Initialization and Batch Normalization"
summary: Supplementary sheet, kept between Week 7 and Week 8. Zero-init symmetry, how weight variance scales the signal, Xavier and He initialization, and batch normalization (transform, test-time running averages, why it helps), with worked examples. Moved unchanged from the old Week 7 notes; not in the Week 7 lesson plan.
tags: [deep-learning, supplementary, week-7]
color: yellow
order: 7.5
---

# Week 7 Supplementary: Weight Initialization and Batch Normalization

> [!NOTE]
> **Why this is a separate sheet.** These sections used to be §7.4–§7.5 of the Week 7 notes, but the Week 7 lesson plan (L7.1–L7.6) does not list them. They are kept here unchanged, renumbered §S7.1–§S7.2, together with their recognition rules, formulas and practice questions. They are still worth knowing: ResNet (Week 8, §8.7) relies on He initialization and batch norm.

## Contents

- S7.1 Better weight initialization
- S7.2 Batch normalization
- S7.3 Exam toolkit & practice set (initialization and batch norm)

---

## S7.1 Better weight initialization

### S7.1.1 Zero (or equal) initialization: the symmetry problem

If all weights into a layer start equal, every unit in that layer computes the **same** output, receives the **same** gradient, gets the **same** update, and stays identical forever. A layer of 500 units behaves like one unit.

**[Ex] Watch the symmetry survive.** $\mathbf x=(1,2)$, two sigmoid hidden units with all weights $0.5$, linear output with weights $(1,1)$, target $y=0$, loss $\frac12(\hat y-y)^2$.

| Line | Calculation | Result |
|---|---|---|
| 1 | pre-activations $0.5+1$ for both units | $(1.5,\ 1.5)$ |
| 2 | $\mathbf h=\sigma(1.5)$ | $(0.8176,\ 0.8176)$ |
| 3 | $\hat y=0.8176+0.8176$ | 1.635 |
| 4 | output-weight gradients $(\hat y-y)h_j$ | $(1.337,\ 1.337)$: equal |
| 5 | hidden-weight gradients, row $j$: $(\hat y-y)v_j\,h_j(1-h_j)\,\mathbf x$ | rows $(0.244,\ 0.488)$ and $(0.244,\ 0.488)$: equal |

After the update the two units are still identical, and they will be at every later step. **Random initialization breaks the symmetry.**

### S7.1.2 [Derivation] How weight size scales the signal

Pre-activation of a unit with $n$ inputs: $s=\sum_{i=1}^n w_ix_i$. Assume $w_i$ and $x_i$ independent, zero mean. Then
$$\mathrm{Var}(w_ix_i)=\mathbb E[w_i^2]\,\mathbb E[x_i^2]=\mathrm{Var}(w)\,\mathrm{Var}(x),\qquad \mathrm{Var}(s)=n\,\mathrm{Var}(w)\,\mathrm{Var}(x).$$
Each layer multiplies the variance by $n\,\mathrm{Var}(w)$:

| Choice | Factor per layer | After many layers |
|---|---|---|
| $n\,\mathrm{Var}(w)<1$ (too small) | shrinks | activations → 0; gradients vanish |
| $n\,\mathrm{Var}(w)>1$ (too large) | grows | tanh/sigmoid saturate; or values explode |
| $n\,\mathrm{Var}(w)=1$ | 1 | signal size preserved ✓ |

**[Ex] Too small.** $n=500$, $w\sim\mathcal N(0,0.01^2)$: factor on the standard deviation $\sqrt{500\times10^{-4}}=0.224$ per layer; after 10 layers $0.224^{10}\approx3\times10^{-7}$.
**[Ex] Too large.** $n=100$, $w\sim\mathcal N(0,1)$: standard deviation multiplied by $\sqrt{100}=10$ per layer; after 5 layers $10^5$. Every tanh unit is pinned at ±1.

### S7.1.3 Xavier (Glorot) initialization: for tanh / sigmoid

Set $n\,\mathrm{Var}(w)=1$:
$$\boxed{\mathrm{Var}(w)=\frac1{n_{\text{in}}}}\quad\Longrightarrow\quad w\sim\frac{\mathcal N(0,1)}{\sqrt{n_{\text{in}}}}.$$
Balancing the backward pass too gives Glorot's compromise $\mathrm{Var}(w)=\frac{2}{n_{\text{in}}+n_{\text{out}}}$, often used as a uniform distribution $U\big[-\sqrt{6/(n_{\text{in}}+n_{\text{out}})},\ +\sqrt{6/(n_{\text{in}}+n_{\text{out}})}\big]$.

### S7.1.4 He initialization: for ReLU

ReLU zeroes the negative half of $s$. For $s$ symmetric about 0, $\mathbb E[\mathrm{ReLU}(s)^2]=\frac12\mathrm{Var}(s)$: the second moment is **halved** at every layer. Compensate with a factor 2:
$$\boxed{\mathrm{Var}(w)=\frac{2}{n_{\text{in}}}}\quad\Longrightarrow\quad w\sim\mathcal N(0,1)\cdot\sqrt{\frac2{n_{\text{in}}}}.$$

**[Ex]**

| $n_{\text{in}}$ | Xavier std $1/\sqrt n$ | He std $\sqrt{2/n}$ |
|---|---|---|
| 256 | 0.0625 | 0.0884 |
| 400 | 0.05 | 0.0707 |
| 512 | 0.0442 | 0.0625 |

<div class="fig" role="img" aria-label="Weight initialisation and signal size">
<svg viewBox="0 0 700 196" width="700" style="font-family:var(--font)" aria-hidden="true">
<line x1="54" y1="155.2" x2="344" y2="155.2" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="54" y1="122.9" x2="344" y2="122.9" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="54" y1="90.6" x2="344" y2="90.6" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="54" y1="58.3" x2="344" y2="58.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="54" y1="26" x2="344" y2="26" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="54" y1="26" x2="54" y2="166" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="112" y1="26" x2="112" y2="166" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="170" y1="26" x2="170" y2="166" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="228" y1="26" x2="228" y2="166" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="286" y1="26" x2="286" y2="166" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="344" y1="26" x2="344" y2="166" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="54" y1="26" x2="54" y2="166" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="54" y1="166" x2="344" y2="166" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="54" y="179" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="112" y="179" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">2</text>
<text x="170" y="179" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">4</text>
<text x="228" y="179" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">6</text>
<text x="286" y="179" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">8</text>
<text x="344" y="179" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">10</text>
<text x="48" y="158.7" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">1e-6</text>
<text x="48" y="126.4" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">1e-3</text>
<text x="48" y="94.1" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">1</text>
<text x="48" y="61.8" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">1e3</text>
<text x="48" y="29.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">1e6</text>
<text x="199" y="192" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">layer</text>
<text x="12" y="96" text-anchor="middle" transform="rotate(-90 12 96)" style="fill:var(--muted);font-size:10.5px;font-weight:400">activation std</text>
<text x="199" y="14" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">signal size per layer is f^L, f = √(n·Var(w))</text>
<polyline points="54,90.6 55.5,91 56.9,91.3 58.4,91.7 59.8,92 61.3,92.4 62.7,92.7 64.2,93.1 65.6,93.4 67.1,93.8 68.5,94.1 70,94.5 71.4,94.8 72.9,95.2 74.3,95.5 75.8,95.9 77.2,96.2 78.7,96.6 80.1,96.9 81.6,97.3 83,97.6 84.5,98 85.9,98.3 87.4,98.7 88.8,99 90.3,99.4 91.7,99.7 93.2,100.1 94.6,100.4 96.1,100.8 97.5,101.1 99,101.5 100.4,101.8 101.9,102.2 103.3,102.5 104.8,102.9 106.2,103.2 107.7,103.6 109.1,103.9 110.6,104.3 112,104.6 113.5,105 114.9,105.3 116.4,105.7 117.8,106 119.3,106.4 120.7,106.7 122.2,107.1 123.6,107.4 125.1,107.8 126.5,108.1 128,108.5 129.4,108.8 130.9,109.2 132.3,109.5 133.8,109.9 135.2,110.2 136.7,110.6 138.1,110.9 139.6,111.3 141,111.6 142.5,112 143.9,112.3 145.4,112.7 146.8,113 148.3,113.4 149.7,113.7 151.2,114.1 152.6,114.4 154.1,114.8 155.5,115.1 157,115.5 158.4,115.8 159.9,116.2 161.3,116.5 162.8,116.9 164.2,117.2 165.7,117.6 167.1,117.9 168.6,118.3 170,118.6 171.5,119 172.9,119.3 174.4,119.7 175.8,120 177.3,120.4 178.7,120.7 180.1,121.1 181.6,121.4 183.1,121.8 184.5,122.1 186,122.5 187.4,122.8 188.9,123.2 190.3,123.5 191.8,123.9 193.2,124.2 194.7,124.6 196.1,124.9 197.6,125.3 199,125.6 200.5,126 201.9,126.3 203.4,126.7 204.8,127 206.3,127.4 207.7,127.7 209.2,128.1 210.6,128.4 212.1,128.8 213.5,129.1 215,129.5 216.4,129.8 217.9,130.2 219.3,130.5 220.8,130.9 222.2,131.2 223.7,131.5 225.1,131.9 226.6,132.2 228,132.6 229.5,132.9 230.9,133.3 232.4,133.6 233.8,134 235.3,134.3 236.7,134.7 238.2,135 239.6,135.4 241.1,135.7 242.5,136.1 244,136.4 245.4,136.8 246.9,137.1 248.3,137.5 249.8,137.8 251.2,138.2 252.7,138.5 254.1,138.9 255.6,139.2 257,139.6 258.5,139.9 259.9,140.3 261.4,140.6 262.8,141 264.3,141.3 265.7,141.7 267.2,142 268.6,142.4 270.1,142.7 271.5,143.1 273,143.4 274.4,143.8 275.9,144.1 277.3,144.5 278.8,144.8 280.2,145.2 281.7,145.5 283.1,145.9 284.6,146.2 286,146.6 287.5,146.9 288.9,147.3 290.4,147.6 291.8,148 293.3,148.3 294.7,148.7 296.2,149 297.6,149.4 299,149.7 300.5,150.1 302,150.4 303.4,150.8 304.9,151.1 306.3,151.5 307.8,151.8 309.2,152.2 310.7,152.5 312.1,152.9 313.5,153.2 315,153.6 316.5,153.9 317.9,154.3 319.4,154.6 320.8,155 322.3,155.3 323.7,155.7 325.2,156 326.6,156.4 328.1,156.7 329.5,157.1 331,157.4 332.4,157.8 333.9,158.1 335.3,158.5 336.8,158.8 338.2,159.2 339.7,159.5 341.1,159.9 342.5,160.2 344,160.6" fill="none" style="stroke:var(--red-ink);stroke-width:2.6;stroke-linejoin:round;stroke-linecap:round"/>
<polyline points="54,90.6 55.5,90.6 56.9,90.6 58.4,90.6 59.8,90.6 61.3,90.6 62.7,90.6 64.2,90.6 65.6,90.6 67.1,90.6 68.5,90.6 70,90.6 71.4,90.6 72.9,90.6 74.3,90.6 75.8,90.6 77.2,90.6 78.7,90.6 80.1,90.6 81.6,90.6 83,90.6 84.5,90.6 85.9,90.6 87.4,90.6 88.8,90.6 90.3,90.6 91.7,90.6 93.2,90.6 94.6,90.6 96.1,90.6 97.5,90.6 99,90.6 100.4,90.6 101.9,90.6 103.3,90.6 104.8,90.6 106.2,90.6 107.7,90.6 109.1,90.6 110.6,90.6 112,90.6 113.5,90.6 114.9,90.6 116.4,90.6 117.8,90.6 119.3,90.6 120.7,90.6 122.2,90.6 123.6,90.6 125.1,90.6 126.5,90.6 128,90.6 129.4,90.6 130.9,90.6 132.3,90.6 133.8,90.6 135.2,90.6 136.7,90.6 138.1,90.6 139.6,90.6 141,90.6 142.5,90.6 143.9,90.6 145.4,90.6 146.8,90.6 148.3,90.6 149.7,90.6 151.2,90.6 152.6,90.6 154.1,90.6 155.5,90.6 157,90.6 158.4,90.6 159.9,90.6 161.3,90.6 162.8,90.6 164.2,90.6 165.7,90.6 167.1,90.6 168.6,90.6 170,90.6 171.5,90.6 172.9,90.6 174.4,90.6 175.8,90.6 177.3,90.6 178.7,90.6 180.1,90.6 181.6,90.6 183.1,90.6 184.5,90.6 186,90.6 187.4,90.6 188.9,90.6 190.3,90.6 191.8,90.6 193.2,90.6 194.7,90.6 196.1,90.6 197.6,90.6 199,90.6 200.5,90.6 201.9,90.6 203.4,90.6 204.8,90.6 206.3,90.6 207.7,90.6 209.2,90.6 210.6,90.6 212.1,90.6 213.5,90.6 215,90.6 216.4,90.6 217.9,90.6 219.3,90.6 220.8,90.6 222.2,90.6 223.7,90.6 225.1,90.6 226.6,90.6 228,90.6 229.5,90.6 230.9,90.6 232.4,90.6 233.8,90.6 235.3,90.6 236.7,90.6 238.2,90.6 239.6,90.6 241.1,90.6 242.5,90.6 244,90.6 245.4,90.6 246.9,90.6 248.3,90.6 249.8,90.6 251.2,90.6 252.7,90.6 254.1,90.6 255.6,90.6 257,90.6 258.5,90.6 259.9,90.6 261.4,90.6 262.8,90.6 264.3,90.6 265.7,90.6 267.2,90.6 268.6,90.6 270.1,90.6 271.5,90.6 273,90.6 274.4,90.6 275.9,90.6 277.3,90.6 278.8,90.6 280.2,90.6 281.7,90.6 283.1,90.6 284.6,90.6 286,90.6 287.5,90.6 288.9,90.6 290.4,90.6 291.8,90.6 293.3,90.6 294.7,90.6 296.2,90.6 297.6,90.6 299,90.6 300.5,90.6 302,90.6 303.4,90.6 304.9,90.6 306.3,90.6 307.8,90.6 309.2,90.6 310.7,90.6 312.1,90.6 313.5,90.6 315,90.6 316.5,90.6 317.9,90.6 319.4,90.6 320.8,90.6 322.3,90.6 323.7,90.6 325.2,90.6 326.6,90.6 328.1,90.6 329.5,90.6 331,90.6 332.4,90.6 333.9,90.6 335.3,90.6 336.8,90.6 338.2,90.6 339.7,90.6 341.1,90.6 342.5,90.6 344,90.6" fill="none" style="stroke:var(--green-ink);stroke-width:2.6;stroke-linejoin:round;stroke-linecap:round"/>
<polyline points="54,90.6 55.5,90.1 56.9,89.5 58.4,89 59.8,88.5 61.3,87.9 62.7,87.4 64.2,86.8 65.6,86.3 67.1,85.8 68.5,85.2 70,84.7 71.4,84.2 72.9,83.6 74.3,83.1 75.8,82.5 77.2,82 78.7,81.5 80.1,80.9 81.6,80.4 83,79.8 84.5,79.3 85.9,78.8 87.4,78.2 88.8,77.7 90.3,77.2 91.7,76.6 93.2,76.1 94.6,75.5 96.1,75 97.5,74.5 99,73.9 100.4,73.4 101.9,72.8 103.3,72.3 104.8,71.8 106.2,71.2 107.7,70.7 109.1,70.2 110.6,69.6 112,69.1 113.5,68.5 114.9,68 116.4,67.5 117.8,66.9 119.3,66.4 120.7,65.8 122.2,65.3 123.6,64.8 125.1,64.2 126.5,63.7 128,63.2 129.4,62.6 130.9,62.1 132.3,61.5 133.8,61 135.2,60.5 136.7,59.9 138.1,59.4 139.6,58.8 141,58.3 142.5,57.8 143.9,57.2 145.4,56.7 146.8,56.2 148.3,55.6 149.7,55.1 151.2,54.5 152.6,54 154.1,53.5 155.5,52.9 157,52.4 158.4,51.8 159.9,51.3 161.3,50.8 162.8,50.2 164.2,49.7 165.7,49.2 167.1,48.6 168.6,48.1 170,47.5 171.5,47 172.9,46.5 174.4,45.9 175.8,45.4 177.3,44.8 178.7,44.3 180.1,43.8 181.6,43.2 183.1,42.7 184.5,42.2 186,41.6 187.4,41.1 188.9,40.5 190.3,40 191.8,39.5 193.2,38.9 194.7,38.4 196.1,37.8 197.6,37.3 199,36.8 200.5,36.2 201.9,35.7 203.4,35.2 204.8,34.6 206.3,34.1 207.7,33.5 209.2,33 210.6,32.5 212.1,31.9 213.5,31.4 215,30.8 216.4,30.3 217.9,29.8 219.3,29.2 220.8,28.7 222.2,28.2 223.7,27.6 225.1,27.1 226.6,26.5 228,26 229.5,25.5" fill="none" style="stroke:var(--yellow-ink);stroke-width:2.6;stroke-linejoin:round;stroke-linecap:round"/>
<text x="344" y="130.5" text-anchor="end" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">3e-7 after 10 layers</text>
<text x="340" y="83.6" text-anchor="end" style="fill:var(--green-ink);font-size:10.5px;font-weight:700">preserved</text>
<text x="100.4" y="31.6" text-anchor="start" style="fill:var(--yellow-ink);font-size:10.5px;font-weight:700">explodes: tanh saturates</text>
<text x="62.7" y="144.5" text-anchor="start" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">vanishes</text>
<line x1="460" y1="152" x2="680" y2="152" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="460" y1="96" x2="680" y2="96" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="460" y1="40" x2="680" y2="40" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="460" y1="40" x2="460" y2="152" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="460" y1="152" x2="680" y2="152" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="454" y="155.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0.00</text>
<text x="454" y="99.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0.05</text>
<text x="454" y="43.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0.10</text>
<text x="420" y="96" text-anchor="middle" transform="rotate(-90 420 96)" style="fill:var(--muted);font-size:10.5px;font-weight:400">std of w</text>
<text x="570" y="16" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">weight std: Xavier vs He</text>
<rect x="468.8" y="82" width="27.9" height="70" rx="3" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.4"/>
<rect x="499.7" y="53" width="27.9" height="99" rx="3" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.4"/>
<text x="498.2" y="165" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">n = 256</text>
<text x="482.7" y="78" text-anchor="middle" style="fill:var(--blue-ink);font-size:9px;font-weight:700">0.0625</text>
<text x="513.6" y="49" text-anchor="middle" style="fill:var(--green-ink);font-size:9px;font-weight:700">0.0884</text>
<rect x="542.1" y="96" width="27.9" height="56" rx="3" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.4"/>
<rect x="573" y="72.8" width="27.9" height="79.2" rx="3" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.4"/>
<text x="571.5" y="165" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">n = 400</text>
<text x="556.1" y="92" text-anchor="middle" style="fill:var(--blue-ink);font-size:9px;font-weight:700">0.05</text>
<text x="586.9" y="68.8" text-anchor="middle" style="fill:var(--green-ink);font-size:9px;font-weight:700">0.0707</text>
<rect x="615.5" y="102.5" width="27.9" height="49.5" rx="3" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.4"/>
<rect x="646.3" y="82" width="27.9" height="70" rx="3" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.4"/>
<text x="644.8" y="165" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">n = 512</text>
<text x="629.4" y="98.5" text-anchor="middle" style="fill:var(--blue-ink);font-size:9px;font-weight:700">0.0442</text>
<text x="660.3" y="78" text-anchor="middle" style="fill:var(--green-ink);font-size:9px;font-weight:700">0.0625</text>
<rect x="468" y="172" width="10" height="10" rx="0" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="482" y="181" text-anchor="start" style="fill:var(--muted);font-size:10.5px;font-weight:400">Xavier √(1/n)</text>
<rect x="576" y="172" width="10" height="10" rx="0" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.2"/>
<text x="590" y="181" text-anchor="start" style="fill:var(--muted);font-size:10.5px;font-weight:400">He √(2/n), ReLU</text>
</svg>
<p class="fig-cap">Left: each layer multiplies the signal std by √(n·Var(w)); only a factor of 1 survives depth. Right: the standard deviations that give factor 1 (Xavier, tanh) or compensate ReLU halving the second moment (He).</p>
</div>

<details>
<summary><b>Try it yourself</b>: n = 100 inputs, Var(x) = 1, Var(w) = 0.04. Var(s)? What Var(w) would keep it at 1?</summary>

$\mathrm{Var}(s)=100\times0.04\times1=4$. To keep it at 1: $\mathrm{Var}(w)=1/100=0.01$ (Xavier), i.e. std 0.1.

</details>

---

## S7.2 Batch normalization

### S7.2.1 Motivation

Good initialization makes the activations well-scaled **at the start**. During training the weights change, so the distribution of every layer's inputs keeps shifting ("internal covariate shift"), and layers deep in the network keep chasing a moving target. **Batch norm** re-standardises each unit's pre-activation on every mini-batch, throughout training.

### S7.2.2 The transform (one unit, one mini-batch of $m$ values $x_1..x_m$)

$$\mu_B=\frac1m\sum_ix_i,\qquad \sigma_B^2=\frac1m\sum_i(x_i-\mu_B)^2,$$
$$\hat x_i=\frac{x_i-\mu_B}{\sqrt{\sigma_B^2+\epsilon}},\qquad \boxed{y_i=\gamma\,\hat x_i+\beta}$$
- $\hat x$ has mean 0 and variance 1 over the batch.
- $\gamma,\beta$ are **learned** (one pair per unit). They let the network choose any mean and scale; with $\gamma=\sqrt{\sigma_B^2+\epsilon}$ and $\beta=\mu_B$ it recovers the original values. So BN never reduces what the network can represent.
- Applied to pre-activations, before the non-linearity (course placement). The layer's own bias becomes redundant (any bias is subtracted with $\mu_B$; $\beta$ takes its role).
- BN is differentiable, so backprop passes through it (including through $\mu_B$ and $\sigma_B$).

### S7.2.3 [Ex] Batch norm, line by line

One unit, batch of pre-activations $(2,4,6,8)$, $\gamma=2$, $\beta=1$, $\epsilon\approx0$.

| Line | Calculation | Result |
|---|---|---|
| 1 | $\mu_B=(2+4+6+8)/4$ | 5 |
| 2 | $\sigma_B^2=\frac{9+1+1+9}{4}$ | 5 |
| 3 | $\sqrt{\sigma_B^2}$ | 2.236 |
| 4 | $\hat x=(x-5)/2.236$ | $(-1.342,\ -0.447,\ 0.447,\ 1.342)$ |
| 5 | $y=2\hat x+1$ | $(-1.683,\ 0.106,\ 1.894,\ 3.683)$ |
| 6 | check | $y$ has mean $\beta=1$ and std $\gamma=2$ ✓ |

### S7.2.4 Test time

At test time there may be a single example, so no batch statistics. Use **running averages** collected during training, e.g. with momentum 0.9:
$$\mu_{\text{run}}\leftarrow0.9\,\mu_{\text{run}}+0.1\,\mu_B,\qquad \sigma^2_{\text{run}}\leftarrow0.9\,\sigma^2_{\text{run}}+0.1\,\sigma_B^2.$$
**[Ex]** $\mu_{\text{run}}=0$, first batch mean 5 ⇒ $0.5$; next batch mean 7 ⇒ $0.9(0.5)+0.1(7)=1.15$.

### S7.2.5 Why it helps

| Effect | Reason |
|---|---|
| larger learning rates are safe | activations cannot drift to huge values |
| less sensitive to initialization | each layer is re-standardised anyway |
| fewer saturated units | pre-activations kept near the sigmoid/tanh centre |
| mild **regularization** | $\mu_B,\sigma_B$ depend on which examples share the batch: a small noise, a cousin of dropout |

**[!] Traps.**
- Learnable parameters per unit: **2** ($\gamma,\beta$); the running mean and variance are stored statistics, **not** learned by gradient.
- Statistics are computed **per unit across the batch**, not across units of one example (that is layer norm).
- Tiny batches give noisy $\mu_B,\sigma_B$; with batch size 1, $\hat x$ is always 0.

<div class="fig" role="img" aria-label="Batch normalisation on one unit">
<svg viewBox="0 0 700 166" width="700" style="font-family:var(--font)" aria-hidden="true">
<line x1="163" y1="22" x2="163" y2="144" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="209.1" y1="22" x2="209.1" y2="144" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="255.2" y1="22" x2="255.2" y2="144" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="301.3" y1="22" x2="301.3" y2="144" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="347.4" y1="22" x2="347.4" y2="144" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="393.5" y1="22" x2="393.5" y2="144" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="439.6" y1="22" x2="439.6" y2="144" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="485.7" y1="22" x2="485.7" y2="144" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="531.7" y1="22" x2="531.7" y2="144" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="577.8" y1="22" x2="577.8" y2="144" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="623.9" y1="22" x2="623.9" y2="144" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="670" y1="22" x2="670" y2="144" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="140" y1="34" x2="670" y2="34" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="140" y1="84" x2="670" y2="84" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="140" y1="134" x2="670" y2="134" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="163" y="158" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">-2</text>
<text x="209.1" y="158" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">-1</text>
<text x="255.2" y="158" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="301.3" y="158" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">1</text>
<text x="347.4" y="158" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">2</text>
<text x="393.5" y="158" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">3</text>
<text x="439.6" y="158" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">4</text>
<text x="485.7" y="158" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">5</text>
<text x="531.7" y="158" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">6</text>
<text x="577.8" y="158" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">7</text>
<text x="623.9" y="158" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">8</text>
<text x="670" y="158" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">9</text>
<text x="6" y="32" text-anchor="start" style="fill:var(--blue-ink);font-size:11px;font-weight:700">raw pre-activations</text>
<text x="6" y="46" text-anchor="start" style="fill:var(--muted);font-size:10px;font-weight:400">μ = 5, σ² = 5</text>
<text x="6" y="82" text-anchor="start" style="fill:var(--yellow-ink);font-size:11px;font-weight:700">standardised x̂</text>
<text x="6" y="96" text-anchor="start" style="fill:var(--muted);font-size:10px;font-weight:400">μ = 0, σ = 1</text>
<text x="6" y="132" text-anchor="start" style="fill:var(--green-ink);font-size:11px;font-weight:700">y = 2x̂ + 1</text>
<text x="6" y="146" text-anchor="start" style="fill:var(--muted);font-size:10px;font-weight:400">μ = β = 1, σ = γ = 2</text>
<line x1="347.4" y1="34" x2="193.4" y2="84" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round;stroke-dasharray:3 3"/>
<line x1="193.4" y1="84" x2="177.6" y2="134" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round;stroke-dasharray:3 3"/>
<circle cx="347.4" cy="34" r="5.5" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.8"/>
<circle cx="193.4" cy="84" r="5.5" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.8"/>
<circle cx="177.6" cy="134" r="5.5" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.8"/>
<circle r="3" style="fill:var(--fg)"><animateMotion dur="6s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.7;1" path="M347.4,34 L193.4,84 L177.6,134"/></circle>
<line x1="439.6" y1="34" x2="234.6" y2="84" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round;stroke-dasharray:3 3"/>
<line x1="234.6" y1="84" x2="260.1" y2="134" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round;stroke-dasharray:3 3"/>
<circle cx="439.6" cy="34" r="5.5" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.8"/>
<circle cx="234.6" cy="84" r="5.5" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.8"/>
<circle cx="260.1" cy="134" r="5.5" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.8"/>
<circle r="3" style="fill:var(--fg)"><animateMotion dur="6s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.7;1" path="M439.6,34 L234.6,84 L260.1,134"/></circle>
<line x1="531.7" y1="34" x2="275.8" y2="84" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round;stroke-dasharray:3 3"/>
<line x1="275.8" y1="84" x2="342.5" y2="134" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round;stroke-dasharray:3 3"/>
<circle cx="531.7" cy="34" r="5.5" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.8"/>
<circle cx="275.8" cy="84" r="5.5" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.8"/>
<circle cx="342.5" cy="134" r="5.5" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.8"/>
<circle r="3" style="fill:var(--fg)"><animateMotion dur="6s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.7;1" path="M531.7,34 L275.8,84 L342.5,134"/></circle>
<line x1="623.9" y1="34" x2="317" y2="84" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round;stroke-dasharray:3 3"/>
<line x1="317" y1="84" x2="425" y2="134" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round;stroke-dasharray:3 3"/>
<circle cx="623.9" cy="34" r="5.5" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.8"/>
<circle cx="317" cy="84" r="5.5" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.8"/>
<circle cx="425" cy="134" r="5.5" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.8"/>
<circle r="3" style="fill:var(--fg)"><animateMotion dur="6s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.7;1" path="M623.9,34 L317,84 L425,134"/></circle>
<line x1="485.7" y1="24" x2="485.7" y2="44" style="stroke:var(--blue-ink);stroke-width:2;stroke-linecap:round"/>
<line x1="255.2" y1="74" x2="255.2" y2="94" style="stroke:var(--yellow-ink);stroke-width:2;stroke-linecap:round"/>
<line x1="301.3" y1="124" x2="301.3" y2="144" style="stroke:var(--green-ink);stroke-width:2;stroke-linecap:round"/>
</svg>
<p class="fig-cap">The worked batch (2, 4, 6, 8): subtract the mean and divide by the standard deviation, then rescale with the learned γ = 2 and shift β = 1. The vertical bars mark each row's mean.</p>
</div>

---

## S7.3 Exam toolkit & practice set (initialization and batch norm)

### S7.3.1 Recognition rules

| See | Think |
|---|---|
| "all weights initialised to the same value" | symmetry, units stay identical |
| "variance of pre-activation" | $n\,\mathrm{Var}(w)\,\mathrm{Var}(x)$ |
| tanh/sigmoid init | Xavier $1/n$ (or $2/(n_{\text{in}}+n_{\text{out}})$) |
| ReLU init | He $2/n$ |
| BN with a batch of numbers | mean, population variance ($\div m$), standardise, then $\gamma\hat x+\beta$ |
| BN at test time | running averages, not the test batch |

### S7.3.2 Formula sheet

| Formula | Use |
|---|---|
| $\mathrm{Var}(s)=n\,\mathrm{Var}(w)\,\mathrm{Var}(x)$ | init analysis |
| Xavier $\mathrm{Var}(w)=\frac1{n_{\text{in}}}$ or $\frac2{n_{\text{in}}+n_{\text{out}}}$; He $\frac2{n_{\text{in}}}$ | initialization |
| $\hat x=\frac{x-\mu_B}{\sqrt{\sigma_B^2+\epsilon}}$, $y=\gamma\hat x+\beta$ | batch norm |

### S7.3.3 Practice set

1. Xavier and He standard deviations for $n_{\text{in}}=200$.
2. Batch $(3,3,6,12)$, $\gamma=0.5$, $\beta=2$. Batch-norm outputs.
3. Creative: a 20-layer tanh network initialised with $w\sim\mathcal N(0,1)$ and 300 inputs per layer barely trains. Explain with numbers and give two fixes from this week.

### S7.3.4 Answers

1. Xavier $1/\sqrt{200}=0.0707$; He $\sqrt{2/200}=0.1$.
2. $\mu=6$, $\sigma^2=13.5$, $\sigma=3.674$; $\hat x=(-0.816,-0.816,0,1.633)$; $y=(1.592,1.592,2,2.816)$.
3. Per-layer std factor $\sqrt{300\times1}\approx17.3$: pre-activations are huge, every tanh saturates at ±1, $\tanh'\approx0$, gradients vanish. Fixes: Xavier init ($\mathrm{Var}(w)=1/300$, std 0.058), and batch norm; switching to ReLU with He init also works.

### S7.3.5 Worked solutions, line by line

**Q2.**

| Line | Calculation | Result |
|---|---|---|
| 1 | $\mu_B=(3+3+6+12)/4$ | 6 |
| 2 | deviations $-3,-3,0,6$; squares $9,9,0,36$ | sum 54 |
| 3 | $\sigma_B^2=54/4$ | 13.5 |
| 4 | $\sigma_B$ | 3.674 |
| 5 | $\hat x=$ deviations $/3.674$ | $(-0.816,\ -0.816,\ 0,\ 1.633)$ |
| 6 | $y=0.5\hat x+2$ | $(1.592,\ 1.592,\ 2,\ 2.816)$ |


**Q3.**

| Line | Calculation | Result |
|---|---|---|
| 1 | $\mathrm{Var}(s)=300\times1\times\mathrm{Var}(x)$ | $300\,\mathrm{Var}(x)$ |
| 2 | std factor $\sqrt{300}$ | 17.3 per layer |
| 3 | typical $\lvert a\rvert$ | ≫ 3, so $\tanh(a)\approx\pm1$ |
| 4 | $\tanh'(a)=1-\tanh^2(a)$ | ≈ 0 at every layer |
| 5 | Xavier: $\mathrm{Var}(w)=1/300$ | factor 1 per layer ✓ |

---
