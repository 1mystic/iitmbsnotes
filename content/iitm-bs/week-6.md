---
title: Week 6 (Regularization: Bias-Variance, Train vs Test Error, L2, Augmentation, Noise, Early Stopping, Ensembles, Dropout)
summary: Week 6 from first principles in lesson order: bias and variance, training vs test error, estimating the true error from test data, true error vs model complexity (Stein's lemma), L2 (and L1), augmentation and parameter sharing, noise at inputs and outputs, early stopping, ensembles and dropout, with past-paper traces.
tags: [deep-learning, quiz-2, week-6]
color: blue
order: 6
---

# Deep Learning : Illustrated Notes for Week 6


## Contents

- **Week 6 — Bias-variance trade-off, train vs test error, L2 regularization, dataset augmentation and parameter sharing, injecting noise, early stopping, ensembles, dropout** ✓
  - 6.0 Week-6 map
  - 6.1 Introduction to bias and variance
  - 6.2 Training error vs test error
  - 6.3 Estimate error from test data
  - 6.4 True error vs model complexity
  - 6.5 L2 regularization
  - 6.6 Dataset augmentation and parameter sharing
  - 6.7 Injecting noise at inputs
  - 6.8 Injecting noise at outputs
  - 6.9 Early stopping
  - 6.10 Ensemble methods
  - 6.11 Dropout
  - 6.12 Week-6 exam toolkit & practice set

---

## 6.0 Week-6 map

**[Intuition]** Deep networks have millions of parameters, often more than training examples. They can fit the training set perfectly, including its noise, and then do badly on new data. That is **overfitting**, or in this week's language, **high variance**. Every technique this week is a different way to buy lower variance at the price of a little bias.

| Technique | Where it acts | One-line idea |
|---|---|---|
| L2 | loss | penalise large weights |
| Augmentation | data | more (label-preserving) examples |
| Sharing / tying | architecture | fewer free parameters |
| Input noise | data | equivalent to L2 for linear models |
| Output noise | labels | do not chase 100% confidence |
| Early stopping | training time | stop before memorising |
| Ensembles | many models | average out independent errors |
| Dropout | architecture during training | a cheap ensemble of $2^n$ thinned nets |

<div class="fig" role="img" aria-label="Regularisation techniques">
<svg viewBox="0 0 700 116" width="700" style="font-family:var(--font)" aria-hidden="true">
<rect x="0" y="34" width="130" height="48" rx="8" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.5"/>
<text x="65" y="54.8" text-anchor="middle" style="fill:var(--red-ink);font-size:11.5px;font-weight:700">Overfitting</text>
<text x="65" y="69.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">= high variance</text>
<line x1="130" y1="52" x2="159.6" y2="31.4" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="163,29 159.7,34.8 156.4,30.1" style="fill:var(--line-strong)"/>
<line x1="130" y1="66" x2="159.4" y2="82.9" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="163,85 156.4,84.5 159.2,79.5" style="fill:var(--line-strong)"/>
<rect x="165" y="6" width="125" height="46" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="227.5" y="25.8" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">L2 / weight decay</text>
<text x="227.5" y="40.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">penalise big w</text>
<rect x="300" y="6" width="125" height="46" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="362.5" y="25.8" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">Augmentation</text>
<text x="362.5" y="40.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">more label-safe data</text>
<rect x="435" y="6" width="125" height="46" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="497.5" y="25.8" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">Sharing / tying</text>
<text x="497.5" y="40.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">fewer free weights</text>
<rect x="570" y="6" width="125" height="46" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="632.5" y="25.8" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">Noise in / out</text>
<text x="632.5" y="40.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">≡ L2 · smoothing</text>
<rect x="165" y="62" width="125" height="46" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="227.5" y="81.8" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">Early stopping</text>
<text x="227.5" y="96.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">≈ L2, α ≈ 1/(ηt)</text>
<rect x="300" y="62" width="125" height="46" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="362.5" y="81.8" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">Ensembles</text>
<text x="362.5" y="96.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">V/k + (k−1)C/k</text>
<rect x="435" y="62" width="125" height="46" rx="8" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="497.5" y="81.8" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">Dropout</text>
<text x="497.5" y="96.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">2ⁿ thinned nets</text>
<text x="632" y="82" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">each trades a little bias</text>
<text x="632" y="95" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">for much lower variance</text>
</svg>
<p class="fig-cap">Every technique this week buys lower variance at the price of slightly higher bias; dropout is a cheap ensemble of 2ⁿ thinned networks.</p>
</div>

> [!TIP]
> **Everyday pictures for the whole week.**
> - **Bias** is a dart player whose aim is off; **variance** is a dart player with shaky hands.
> - **L2** is a budget: every unit of weight costs something, so only weights that really help survive.
> - **Early stopping** is leaving the exam hall when you have written the good answers, before you start "correcting" them into mistakes.
> - **Ensembles** are asking several doctors and averaging their opinions. **Dropout** is a team where any member may be absent, so nobody can rely on one star player.

---

## 6.1 Introduction to bias and variance

### 6.1.1 Setup (the course's thought experiment)

The truth is $y=f(x)+\varepsilon$, $\varepsilon\sim\mathcal N(0,\sigma^2)$. Draw **many different training sets** from this distribution and fit the same model family to each. At a fixed test point $x$, each fit gives a prediction $\hat f(x)$; the predictions vary from one training set to another.

- **Bias:** how far the **average** prediction is from the truth, $\mathrm{Bias}=\mathbb E[\hat f(x)]-f(x)$.
- **Variance:** how much the predictions **scatter** around their own average, $\mathrm{Var}=\mathbb E\big[(\hat f(x)-\mathbb E[\hat f(x)])^2\big]$.

| Model | Bias | Variance | Picture |
|---|---|---|---|
| Simple (e.g. degree-1 polynomial on a curve) | **high** | low | all fits similar, all wrong in the same way |
| Complex (e.g. degree-25 polynomial) | low | **high** | fits wiggle wildly from one training set to the next |

### 6.1.2 [Derivation] The decomposition

Expected squared error at a new point $(x,y)$:
$$\mathbb E\big[(y-\hat f)^2\big]=\mathbb E\big[(f+\varepsilon-\hat f)^2\big]=\mathbb E\big[(f-\hat f)^2\big]+\sigma^2,$$
because $\varepsilon$ has mean 0 and is independent of $\hat f$ (the test noise was not used for training), so the cross term vanishes. Now add and subtract $\mathbb E[\hat f]$:
$$\mathbb E\big[(f-\hat f)^2\big]=\big(f-\mathbb E[\hat f]\big)^2+\mathbb E\big[(\hat f-\mathbb E[\hat f])^2\big]+\underbrace{2\big(f-\mathbb E\hat f\big)\,\mathbb E\big[\mathbb E\hat f-\hat f\big]}_{=0}.$$
$$\boxed{\mathbb E\big[(y-\hat f)^2\big]=\mathrm{Bias}^2+\mathrm{Variance}+\sigma^2}$$
$\sigma^2$ is the **irreducible error**: no model can beat the noise.

### 6.1.3 [Ex] Bias and variance from four fits

Truth $f(x_0)=3$, noise $\sigma^2=0.5$. Four models trained on four datasets predict $2,4,3,5$ at $x_0$.

| Line | Calculation | Result |
|---|---|---|
| 1 | $\mathbb E[\hat f]=(2+4+3+5)/4$ | 3.5 |
| 2 | $\mathrm{Bias}^2=(3.5-3)^2$ | 0.25 |
| 3 | $\mathrm{Var}=\frac{(-1.5)^2+0.5^2+(-0.5)^2+1.5^2}{4}$ | 1.25 |
| 4 | check: $\mathbb E[(\hat f-f)^2]=\frac{1+1+0+4}{4}$ | $1.5=0.25+1.25$ ✓ |
| 5 | expected test error $=0.25+1.25+0.5$ | **2.0** |

<div class="fig" role="img" aria-label="Bias-variance decomposition">
<svg viewBox="0 0 700 218" width="700" style="font-family:var(--font)" aria-hidden="true">
<line x1="46" y1="170" x2="356" y2="170" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="100" x2="356" y2="100" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="30" x2="356" y2="30" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="30" x2="46" y2="170" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="201" y1="30" x2="201" y2="170" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="356" y1="30" x2="356" y2="170" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="30" x2="46" y2="170" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="46" y1="170" x2="356" y2="170" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="46" y="183" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">simple</text>
<text x="201" y="183" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400"></text>
<text x="356" y="183" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">complex</text>
<text x="40" y="173.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="40" y="103.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">2</text>
<text x="40" y="33.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">4</text>
<text x="201" y="196" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">model complexity</text>
<text x="12" y="100" text-anchor="middle" transform="rotate(-90 12 100)" style="fill:var(--muted);font-size:10.5px;font-weight:400">error</text>
<text x="201" y="16" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">the U-shaped test error (illustrative)</text>
<rect x="46" y="30" width="157.4" height="140" rx="0" style="fill:var(--yellow);stroke:none;stroke-width:1.2;opacity:0.25"/>
<rect x="203.4" y="30" width="152.6" height="140" rx="0" style="fill:var(--red);stroke:none;stroke-width:1.2;opacity:0.2"/>
<text x="124.7" y="44" text-anchor="middle" style="fill:var(--yellow-ink);font-size:10.5px;font-weight:700">high bias</text>
<text x="279.7" y="44" text-anchor="middle" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">high variance</text>
<polyline points="46,58 48.6,63 51.2,67.8 53.8,72.4 56.3,76.8 58.9,80.9 61.5,84.9 64.1,88.7 66.7,92.4 69.3,95.9 71.8,99.2 74.4,102.4 77,105.4 79.6,108.3 82.2,111 84.8,113.7 87.3,116.2 89.9,118.6 92.5,120.9 95.1,123.1 97.7,125.2 100.3,127.2 102.8,129.1 105.4,131 108,132.7 110.6,134.4 113.2,136 115.8,137.5 118.3,139 120.9,140.4 123.5,141.7 126.1,143 128.7,144.2 131.3,145.3 133.8,146.4 136.4,147.5 139,148.5 141.6,149.5 144.2,150.4 146.8,151.3 149.3,152.1 151.9,152.9 154.5,153.7 157.1,154.4 159.7,155.1 162.3,155.8 164.8,156.4 167.4,157 170,157.6 172.6,158.1 175.2,158.7 177.8,159.2 180.3,159.7 182.9,160.1 185.5,160.6 188.1,161 190.7,161.4 193.3,161.8 195.8,162.2 198.4,162.5 201,162.8 203.6,163.2 206.2,163.5 208.8,163.8 211.3,164 213.9,164.3 216.5,164.6 219.1,164.8 221.7,165 224.3,165.3 226.8,165.5 229.4,165.7 232,165.9 234.6,166.1 237.2,166.2 239.8,166.4 242.3,166.6 244.9,166.7 247.5,166.9 250.1,167 252.7,167.1 255.3,167.3 257.8,167.4 260.4,167.5 263,167.6 265.6,167.7 268.2,167.8 270.8,167.9 273.3,168 275.9,168.1 278.5,168.2 281.1,168.3 283.7,168.3 286.3,168.4 288.8,168.5 291.4,168.6 294,168.6 296.6,168.7 299.2,168.7 301.8,168.8 304.3,168.9 306.9,168.9 309.5,169 312.1,169 314.7,169 317.3,169.1 319.8,169.1 322.4,169.2 325,169.2 327.6,169.2 330.2,169.3 332.8,169.3 335.3,169.3 337.9,169.4 340.5,169.4 343.1,169.4 345.7,169.5 348.3,169.5 350.8,169.5 353.4,169.5 356,169.5" fill="none" style="stroke:var(--blue-ink);stroke-width:1.8;stroke-linejoin:round;stroke-linecap:round;stroke-dasharray:5 3"/>
<polyline points="46,169.6 48.6,169.6 51.2,169.5 53.8,169.5 56.3,169.5 58.9,169.5 61.5,169.4 64.1,169.4 66.7,169.4 69.3,169.4 71.8,169.3 74.4,169.3 77,169.3 79.6,169.2 82.2,169.2 84.8,169.2 87.3,169.1 89.9,169.1 92.5,169 95.1,169 97.7,168.9 100.3,168.9 102.8,168.8 105.4,168.8 108,168.7 110.6,168.7 113.2,168.6 115.8,168.6 118.3,168.5 120.9,168.4 123.5,168.3 126.1,168.3 128.7,168.2 131.3,168.1 133.8,168 136.4,167.9 139,167.8 141.6,167.7 144.2,167.6 146.8,167.5 149.3,167.4 151.9,167.2 154.5,167.1 157.1,167 159.7,166.8 162.3,166.7 164.8,166.5 167.4,166.4 170,166.2 172.6,166 175.2,165.8 177.8,165.7 180.3,165.4 182.9,165.2 185.5,165 188.1,164.8 190.7,164.5 193.3,164.3 195.8,164 198.4,163.7 201,163.4 203.6,163.1 206.2,162.8 208.8,162.5 211.3,162.1 213.9,161.7 216.5,161.4 219.1,160.9 221.7,160.5 224.3,160.1 226.8,159.6 229.4,159.1 232,158.6 234.6,158.1 237.2,157.5 239.8,156.9 242.3,156.3 244.9,155.7 247.5,155 250.1,154.3 252.7,153.6 255.3,152.8 257.8,152 260.4,151.1 263,150.3 265.6,149.3 268.2,148.4 270.8,147.4 273.3,146.3 275.9,145.2 278.5,144 281.1,142.8 283.7,141.5 286.3,140.2 288.8,138.8 291.4,137.3 294,135.8 296.6,134.2 299.2,132.5 301.8,130.7 304.3,128.9 306.9,127 309.5,125 312.1,122.9 314.7,120.6 317.3,118.3 319.8,115.9 322.4,113.4 325,110.7 327.6,107.9 330.2,105 332.8,102 335.3,98.8 337.9,95.4 340.5,91.9 343.1,88.3 345.7,84.4 348.3,80.4 350.8,76.2 353.4,71.8 356,67.2" fill="none" style="stroke:var(--red-ink);stroke-width:1.8;stroke-linejoin:round;stroke-linecap:round;stroke-dasharray:5 3"/>
<polyline points="46,64.3 48.6,69.6 51.2,74.6 53.8,79.4 56.3,83.9 58.9,88.2 61.5,92.3 64.1,96.2 66.7,99.8 69.3,103.3 71.8,106.7 74.4,109.8 77,112.8 79.6,115.7 82.2,118.4 84.8,120.9 87.3,123.4 89.9,125.7 92.5,127.9 95.1,130 97.7,131.9 100.3,133.8 102.8,135.6 105.4,137.3 108,138.9 110.6,140.4 113.2,141.9 115.8,143.3 118.3,144.6 120.9,145.8 123.5,147 126.1,148.1 128.7,149.2 131.3,150.2 133.8,151.2 136.4,152.1 139,153 141.6,153.8 144.2,154.6 146.8,155.3 149.3,156 151.9,156.7 154.5,157.3 157.1,157.9 159.7,158.5 162.3,159 164.8,159.5 167.4,160 170,160.5 172.6,160.9 175.2,161.4 177.8,161.8 180.3,162.1 182.9,162.5 185.5,162.9 188.1,163.2 190.7,163.5 193.3,163.8 195.8,164.1 198.4,164.3 201,164.6 203.6,164.8 206.2,165 208.8,165.2 211.3,165.5 213.9,165.6 216.5,165.8 219.1,166 221.7,166.2 224.3,166.3 226.8,166.5 229.4,166.6 232,166.8 234.6,166.9 237.2,167 239.8,167.1 242.3,167.2 244.9,167.3 247.5,167.4 250.1,167.5 252.7,167.6 255.3,167.7 257.8,167.8 260.4,167.9 263,167.9 265.6,168 268.2,168.1 270.8,168.1 273.3,168.2 275.9,168.2 278.5,168.3 281.1,168.3 283.7,168.4 286.3,168.4 288.8,168.5 291.4,168.5 294,168.6 296.6,168.6 299.2,168.6 301.8,168.7 304.3,168.7 306.9,168.7 309.5,168.8 312.1,168.8 314.7,168.8 317.3,168.8 319.8,168.9 322.4,168.9 325,168.9 327.6,168.9 330.2,168.9 332.8,169 335.3,169 337.9,169 340.5,169 343.1,169 345.7,169 348.3,169.1 350.8,169.1 353.4,169.1 356,169.1" fill="none" style="stroke:var(--green-ink);stroke-width:2.2;stroke-linejoin:round;stroke-linecap:round"/>
<polyline points="46,40.1 48.6,45.1 51.2,49.8 53.8,54.4 56.3,58.8 58.9,62.9 61.5,66.9 64.1,70.7 66.7,74.3 69.3,77.7 71.8,81 74.4,84.2 77,87.2 79.6,90 82.2,92.7 84.8,95.3 87.3,97.8 89.9,100.2 92.5,102.5 95.1,104.6 97.7,106.7 100.3,108.6 102.8,110.5 105.4,112.3 108,114 110.6,115.6 113.2,117.1 115.8,118.6 118.3,119.9 120.9,121.3 123.5,122.5 126.1,123.7 128.7,124.8 131.3,125.9 133.8,126.9 136.4,127.9 139,128.8 141.6,129.7 144.2,130.5 146.8,131.2 149.3,132 151.9,132.6 154.5,133.3 157.1,133.9 159.7,134.4 162.3,135 164.8,135.4 167.4,135.9 170,136.3 172.6,136.7 175.2,137 177.8,137.3 180.3,137.6 182.9,137.9 185.5,138.1 188.1,138.3 190.7,138.4 193.3,138.6 195.8,138.7 198.4,138.7 201,138.8 203.6,138.8 206.2,138.8 208.8,138.7 211.3,138.6 213.9,138.5 216.5,138.4 219.1,138.3 221.7,138.1 224.3,137.8 226.8,137.6 229.4,137.3 232,137 234.6,136.6 237.2,136.3 239.8,135.8 242.3,135.4 244.9,134.9 247.5,134.4 250.1,133.8 252.7,133.2 255.3,132.6 257.8,131.9 260.4,131.2 263,130.4 265.6,129.6 268.2,128.7 270.8,127.8 273.3,126.8 275.9,125.8 278.5,124.7 281.1,123.6 283.7,122.4 286.3,121.1 288.8,119.8 291.4,118.4 294,116.9 296.6,115.4 299.2,113.8 301.8,112 304.3,110.3 306.9,108.4 309.5,106.4 312.1,104.4 314.7,102.2 317.3,99.9 319.8,97.5 322.4,95 325,92.4 327.6,89.7 330.2,86.8 332.8,83.8 335.3,80.6 337.9,77.3 340.5,73.8 343.1,70.2 345.7,66.4 348.3,62.4 350.8,58.2 353.4,53.9 356,49.3" fill="none" style="stroke:var(--fg);stroke-width:2.8;stroke-linejoin:round;stroke-linecap:round"/>
<line x1="203.4" y1="30" x2="203.4" y2="170" style="stroke:var(--fg-2);stroke-width:1.2;stroke-linecap:round;stroke-dasharray:3 3"/>
<circle cx="203.4" cy="138.8" r="4.5" style="fill:var(--surface);stroke:var(--fg);stroke-width:2"/>
<text x="210.4" y="130.8" text-anchor="start" style="fill:var(--fg);font-size:10.5px;font-weight:700">best</text>
<text x="352.9" y="46.7" text-anchor="end" style="fill:var(--fg);font-size:10.5px;font-weight:700">test</text>
<text x="352.9" y="162.1" text-anchor="end" style="fill:var(--green-ink);font-size:10.5px;font-weight:700">train</text>
<text x="98.7" y="142" text-anchor="start" style="fill:var(--blue-ink);font-size:10.5px;font-weight:700">Bias²</text>
<text x="306.4" y="141.4" text-anchor="end" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">Var</text>
<text x="555" y="16" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">four fits at x₀ (worked example)</text>
<line x1="430" y1="86" x2="680" y2="86" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="430" y1="83" x2="430" y2="89" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="430" y="101" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">1</text>
<line x1="480" y1="83" x2="480" y2="89" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="480" y="101" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">2</text>
<line x1="530" y1="83" x2="530" y2="89" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="530" y="101" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">3</text>
<line x1="580" y1="83" x2="580" y2="89" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="580" y="101" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">4</text>
<line x1="630" y1="83" x2="630" y2="89" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="630" y="101" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">5</text>
<line x1="680" y1="83" x2="680" y2="89" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="680" y="101" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">6</text>
<line x1="530" y1="50" x2="530" y2="86" style="stroke:var(--green-ink);stroke-width:2;stroke-linecap:round"/>
<text x="526" y="46" text-anchor="end" style="fill:var(--green-ink);font-size:10.5px;font-weight:700">truth 3</text>
<line x1="555" y1="50" x2="555" y2="86" style="stroke:var(--yellow-ink);stroke-width:2;stroke-linecap:round"/>
<text x="559" y="46" text-anchor="start" style="fill:var(--yellow-ink);font-size:10.5px;font-weight:700">mean 3.5</text>
<circle cx="480" cy="72" r="5" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.8"/>
<circle cx="530" cy="72" r="5" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.8"/>
<circle cx="580" cy="72" r="5" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.8"/>
<circle cx="630" cy="72" r="5" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.8"/>
<line x1="480" y1="114" x2="630" y2="114" style="stroke:var(--red-ink);stroke-width:1.5;stroke-linecap:round"/>
<line x1="480" y1="110" x2="480" y2="118" style="stroke:var(--red-ink);stroke-width:1.5;stroke-linecap:round"/>
<line x1="630" y1="110" x2="630" y2="118" style="stroke:var(--red-ink);stroke-width:1.5;stroke-linecap:round"/>
<text x="555" y="130" text-anchor="middle" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">spread: Var = 1.25</text>
<rect x="430" y="150" width="31.3" height="22" rx="0" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="445.6" y="165" text-anchor="middle" style="fill:var(--blue-ink);font-size:10px;font-weight:700">0.25</text>
<text x="445.6" y="186" text-anchor="middle" style="fill:var(--blue-ink);font-size:10.5px;font-weight:700">Bias²</text>
<rect x="461.3" y="150" width="156.3" height="22" rx="0" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.5"/>
<text x="539.4" y="165" text-anchor="middle" style="fill:var(--red-ink);font-size:10px;font-weight:700">1.25</text>
<text x="539.4" y="186" text-anchor="middle" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">Var</text>
<rect x="617.5" y="150" width="62.5" height="22" rx="0" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.5"/>
<text x="648.8" y="165" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:700">0.5</text>
<text x="648.8" y="186" text-anchor="middle" style="fill:var(--fg-2);font-size:10.5px;font-weight:700">σ²</text>
<text x="555" y="204" text-anchor="middle" style="fill:var(--fg);font-size:10.5px;font-weight:700">Bias² + Var + σ² = 2.0 expected test error</text>
</svg>
<p class="fig-cap">Left: as complexity grows, bias² falls and variance rises, so test error is U-shaped while training error keeps falling. Right: four fits give mean 3.5 for truth 3, so Bias² = 0.25, Var = 1.25, and with σ² = 0.5 the expected error is 2.0.</p>
</div>

**[Exam] Quiz 2.** A degree-25 polynomial is fit to data $y=f(x)+\varepsilon$; the training set is then enlarged with more samples from the same distribution, model unchanged. Effect?
- ✓ **Variance tends to decrease, bias stays about the same.** More data pins down the wiggly fit (less scatter between datasets), but the family of degree-25 polynomials, and hence how close its *average* fit can get to $f$, is unchanged.
- ✗ "Bias decreases significantly": bias depends on the model family, not the amount of data.
- ✗ "Both become zero": $\sigma^2$ is irreducible, and finite data leaves some variance.
- ✗ "No effect": variance clearly drops.

### 6.1.4 The U-shaped test error

As complexity grows, training error keeps falling, while test error first falls (bias dropping) and then rises (variance exploding). The best model sits at the bottom of the test-error U. Regularization lets us use a complex model but pull it back toward that bottom.

### 6.1.5 [Exam] Bias and variance of a fitted line at one point

The past papers give a handful of fitted models and ask for the bias and variance **at one input**. Recipe: list the predictions, take their mean, compare it with the truth, then measure the spread.

**[Ex] Quiz 2.** The truth is $y=1$ at $x=2$. Three lines trained on three samples predict $\hat f_1(2)=1.1$, $\hat f_2(2)=0.9$, $\hat f_3(2)=1.0$.

<div class="fig" role="img" aria-label="Three straight-line fits and their predictions at x = 2">
<svg viewBox="0 0 640 270" width="640" style="font-family:var(--font)" aria-hidden="true">
<text x="320" y="24" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">predictions of three fitted models</text>
<line x1="70" y1="226" x2="570" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="139.6" x2="570" y2="139.6" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="53.3" x2="570" y2="53.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="36" x2="70" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="195" y1="36" x2="195" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="320" y1="36" x2="320" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="445" y1="36" x2="445" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="570" y1="36" x2="570" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="226" x2="570" y2="226" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="70" y1="36" x2="70" y2="226" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="70" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="195" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="320" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="445" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">3</text>
<text x="570" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">4</text>
<text x="63" y="230" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="63" y="143.6" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="63" y="57.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="320" y="257" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">x</text>
<polyline points="70,226 570,53.3" fill="none" style="stroke:var(--fg-2);stroke-width:2;stroke-linejoin:round;stroke-dasharray:6 4"/>
<polyline points="70,226 570,36" fill="none" style="stroke:var(--blue-ink);stroke-width:2.2;stroke-linejoin:round"/>
<polyline points="70,208.7 570,87.8" fill="none" style="stroke:var(--green-ink);stroke-width:2.2;stroke-linejoin:round"/>
<polyline points="70,217.4 570,61.9" fill="none" style="stroke:var(--yellow-ink);stroke-width:2.2;stroke-linejoin:round"/>
<line x1="320" y1="226" x2="320" y2="36" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round;stroke-dasharray:3 3"/>
<circle cx="320" cy="131" r="4.5" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="320" cy="148.3" r="4.5" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="320" cy="139.6" r="4.5" style="fill:var(--yellow-ink);stroke:var(--yellow-ink);stroke-width:1"/>
<circle cx="320" cy="139.6" r="3" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<line x1="82.5" y1="40.6" x2="104.5" y2="40.6" style="stroke:var(--blue-ink);stroke-width:2.2;stroke-linecap:round"/>
<text x="110.5" y="44.6" text-anchor="start" style="fill:var(--blue-ink);font-size:11px;font-weight:600">f̂₁: predicts 1.1 at x = 2</text>
<line x1="82.5" y1="56.6" x2="104.5" y2="56.6" style="stroke:var(--green-ink);stroke-width:2.2;stroke-linecap:round"/>
<text x="110.5" y="60.6" text-anchor="start" style="fill:var(--green-ink);font-size:11px;font-weight:600">f̂₂: predicts 0.9</text>
<line x1="82.5" y1="72.6" x2="104.5" y2="72.6" style="stroke:var(--yellow-ink);stroke-width:2.2;stroke-linecap:round"/>
<text x="110.5" y="76.6" text-anchor="start" style="fill:var(--yellow-ink);font-size:11px;font-weight:600">f̂₃: predicts 1.0</text>
<line x1="82.5" y1="88.6" x2="104.5" y2="88.6" style="stroke:var(--fg-2);stroke-width:2.2;stroke-linecap:round;stroke-dasharray:6 4"/>
<text x="110.5" y="92.6" text-anchor="start" style="fill:var(--fg-2);font-size:11px;font-weight:600">truth f(x) = x/2: f(2) = 1</text>
</svg>
<p class="fig-cap">Three lines fitted on three different training samples. At x = 2 they predict 1.1, 0.9 and 1.0, while the truth is f(2) = 1. Their mean is exactly 1, so the bias is 0; their spread around that mean, (0.1² + 0.1² + 0²)/3 = 0.0067, is the variance.</p>
</div>

| Line | Calculation | Result |
|---|---|---|
| 1 | mean prediction $\bar f(2)=\frac{1.1+0.9+1.0}{3}$ | 1.0 |
| 2 | bias $=\bar f(2)-f(2)=1.0-1$ | **0** |
| 3 | deviations from the mean | $0.1,\ -0.1,\ 0$ |
| 4 | variance $=\frac{0.1^2+0.1^2+0^2}{3}$ | **0.0067** |

> [!WARNING]
> **Population, not sample variance.** The course divides by the number of models $k$ (here 3), not by $k-1$. Dividing by 2 would give 0.01, a wrong option that the paper likes to include.

### 6.1.6 [Exam] Variance averaged over several test points

When the paper gives the predictions of several models at **several** test points, compute the variance **at each point separately** (spread of the models there), then average over the points. Never pool all predictions into one list: that mixes the variation **between points** (which is the signal) with the variation **between models** (which is the variance).

**[Ex]** Three models, three test points:

| test point | model A | model B | model C | mean | variance at this point |
|---|---|---|---|---|---|
| $x_1$ | 2 | 3 | 4 | 3 | $\frac{1+0+1}{3}=0.667$ |
| $x_2$ | 5 | 6 | 7 | 6 | $0.667$ |
| $x_3$ | 1 | 2 | 3 | 2 | $0.667$ |
| **average** | | | | | **0.667** |

Pooling all nine numbers instead would give a variance of $3.556=2.889+0.667$: the extra $2.889$ is just the spread of the point means $3,6,2$ (the signal), not disagreement between models.

**[Intuition]** Variance asks "*if I had trained on a different sample, how different would my prediction **here** be?*" It is always a statement about one input at a time.

<details>
<summary><b>Try it yourself</b>: truth 4; four models predict 3, 5, 6, 2. Bias², variance and (with σ² = 0.5) the expected squared error?</summary>

Mean $4$, so bias² $=0$. Deviations $-1,1,2,-2$, squares $1,1,4,4$, variance $=10/4=2.5$. Expected error $=0+2.5+0.5=3.0$. A model can be unbiased and still bad, because of variance.

</details>

---

## 6.2 Training error vs test error

### 6.2.1 Three datasets, three errors

We fit $\hat f$ on a **training set** of $n$ points, $\{(x_i,y_i)\}_{i=1}^n$. Then:

| Quantity | Formula | Uses data the model has… |
|---|---|---|
| training error | $\mathrm{train}_{err}=\frac1n\sum_{i=1}^n\big(\hat f(x_i)-y_i\big)^2$ | **seen** (it was fitted on it) |
| test error | $\mathrm{test}_{err}=\frac1m\sum_{j=n+1}^{n+m}\big(\hat f(x_j)-y_j\big)^2$ | **never seen** |
| true (expected) error | $\mathbb E\big[(\hat f(x)-y)^2\big]$ over the whole distribution | (the thing we actually care about) |

The **true error** cannot be computed (we do not have the whole distribution). The two empirical errors are our only windows onto it. The question of §6.2–§6.4 is: *which window is honest?*

### 6.2.2 What happens as the model gets more complex

| Model complexity ↑ | training error | test error |
|---|---|---|
| very simple (degree 1 on a curve) | high | high (underfitting, high bias) |
| just right | low | **lowest** |
| very complex (degree 25) | **≈ 0** (it can pass through every point) | high (overfitting, high variance) |

Training error **always** falls as complexity grows: a bigger model can do everything a smaller one can and more. Test error falls and then rises again: the U-shape of §6.1.4. So a low training error, on its own, proves nothing about generalisation.

### 6.2.3 Reading the curves (the most common Quiz-2 picture)

<div class="fig" role="img" aria-label="Four training-curve shapes and their diagnosis">
<svg viewBox="0 0 700 214" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="100" y="24" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">good fit</text>
<line x1="30" y1="156" x2="170" y2="156" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="30" y1="36" x2="30" y2="156" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="100" y="187" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">epochs</text>
<polyline points="30,68.3 33.6,78.8 37.2,87.9 40.8,95.6 44.4,102.2 47.9,107.9 51.5,112.8 55.1,117 58.7,120.6 62.3,123.7 65.9,126.3 69.5,128.6 73.1,130.5 76.7,132.2 80.3,133.6 83.8,134.8 87.4,135.9 91,136.8 94.6,137.5 98.2,138.2 101.8,138.7 105.4,139.2 109,139.7 112.6,140 116.2,140.3 119.7,140.6 123.3,140.8 126.9,141 130.5,141.2 134.1,141.3 137.7,141.4 141.3,141.5 144.9,141.6 148.5,141.7 152.1,141.8 155.6,141.8 159.2,141.9 162.8,141.9 166.4,141.9 170,142" fill="none" style="stroke:var(--blue-ink);stroke-width:2.2;stroke-linejoin:round"/>
<polyline points="30,66.5 33.6,76.3 37.2,84.8 40.8,92.1 44.4,98.3 47.9,103.6 51.5,108.2 55.1,112.1 58.7,115.5 62.3,118.4 65.9,120.8 69.5,122.9 73.1,124.8 76.7,126.3 80.3,127.7 83.8,128.8 87.4,129.8 91,130.6 94.6,131.4 98.2,132 101.8,132.5 105.4,133 109,133.3 112.6,133.7 116.2,134 119.7,134.2 123.3,134.4 126.9,134.6 130.5,134.8 134.1,134.9 137.7,135 141.3,135.1 144.9,135.2 148.5,135.3 152.1,135.3 155.6,135.4 159.2,135.4 162.8,135.5 166.4,135.5 170,135.5" fill="none" style="stroke:var(--red-ink);stroke-width:2.2;stroke-linejoin:round;stroke-dasharray:5 3"/>
<text x="272" y="24" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">overfitting</text>
<line x1="202" y1="156" x2="342" y2="156" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="202" y1="36" x2="202" y2="156" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="272" y="187" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">epochs</text>
<polyline points="202,68.3 205.6,80.2 209.2,90.3 212.8,99 216.4,106.5 219.9,112.9 223.5,118.4 227.1,123.1 230.7,127.1 234.3,130.6 237.9,133.5 241.5,136.1 245.1,138.3 248.7,140.1 252.3,141.7 255.8,143.1 259.4,144.3 263,145.3 266.6,146.2 270.2,146.9 273.8,147.6 277.4,148.1 281,148.6 284.6,149 288.2,149.3 291.7,149.6 295.3,149.9 298.9,150.1 302.5,150.3 306.1,150.4 309.7,150.6 313.3,150.7 316.9,150.8 320.5,150.9 324.1,150.9 327.6,151 331.2,151.1 334.8,151.1 338.4,151.1 342,151.2" fill="none" style="stroke:var(--blue-ink);stroke-width:2.2;stroke-linejoin:round"/>
<polyline points="202,68.3 205.6,78.6 209.2,86.9 212.8,93.8 216.4,99.3 219.9,103.8 223.5,107.5 227.1,110.5 230.7,113 234.3,115 237.9,116.6 241.5,117.9 245.1,119 248.7,119.8 252.3,120.2 255.8,119.7 259.4,119.1 263,118.4 266.6,117.7 270.2,116.9 273.8,116 277.4,115.1 281,114.2 284.6,113.2 288.2,112.3 291.7,111.3 295.3,110.3 298.9,109.3 302.5,108.2 306.1,107.2 309.7,106.2 313.3,105.1 316.9,104.1 320.5,103 324.1,102 327.6,100.9 331.2,99.9 334.8,98.8 338.4,97.7 342,96.7" fill="none" style="stroke:var(--yellow-ink);stroke-width:2.2;stroke-linejoin:round;stroke-dasharray:5 3"/>
<text x="444" y="24" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">underfitting</text>
<line x1="374" y1="156" x2="514" y2="156" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="374" y1="36" x2="374" y2="156" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="444" y="187" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">epochs</text>
<polyline points="374,68.3 377.6,74 381.2,78.6 384.8,82.3 388.4,85.4 391.9,87.8 395.5,89.9 399.1,91.5 402.7,92.9 406.3,94 409.9,94.9 413.5,95.6 417.1,96.2 420.7,96.7 424.3,97 427.8,97.4 431.4,97.6 435,97.8 438.6,98 442.2,98.2 445.8,98.3 449.4,98.4 453,98.4 456.6,98.5 460.2,98.5 463.7,98.6 467.3,98.6 470.9,98.6 474.5,98.7 478.1,98.7 481.7,98.7 485.3,98.7 488.9,98.7 492.5,98.7 496.1,98.7 499.6,98.7 503.2,98.8 506.8,98.8 510.4,98.8 514,98.8" fill="none" style="stroke:var(--blue-ink);stroke-width:2.2;stroke-linejoin:round"/>
<polyline points="374,66.5 377.6,71.6 381.2,75.8 384.8,79.2 388.4,82 391.9,84.2 395.5,86.1 399.1,87.6 402.7,88.8 406.3,89.8 409.9,90.6 413.5,91.3 417.1,91.8 420.7,92.2 424.3,92.6 427.8,92.9 431.4,93.1 435,93.3 438.6,93.5 442.2,93.6 445.8,93.7 449.4,93.8 453,93.9 456.6,93.9 460.2,94 463.7,94 467.3,94 470.9,94 474.5,94.1 478.1,94.1 481.7,94.1 485.3,94.1 488.9,94.1 492.5,94.1 496.1,94.1 499.6,94.1 503.2,94.1 506.8,94.1 510.4,94.1 514,94.1" fill="none" style="stroke:var(--red-ink);stroke-width:2.2;stroke-linejoin:round;stroke-dasharray:5 3"/>
<text x="616" y="24" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">η too high</text>
<line x1="546" y1="156" x2="686" y2="156" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="546" y1="36" x2="546" y2="156" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="616" y="187" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">epochs</text>
<polyline points="546,100.6 549.6,95.6 553.2,91 556.8,87.5 560.4,85.9 563.9,86.5 567.5,89.2 571.1,93.6 574.7,98.7 578.3,103.4 581.9,106.5 585.5,107.2 589.1,104.9 592.7,99.6 596.3,92.2 599.8,83.6 603.4,75.4 607,69.1 610.6,65.8 614.2,66.2 617.8,70.4 621.4,77.4 625,86 628.6,94.5 632.2,100.9 635.7,103.8 639.3,102.3 642.9,96.3 646.5,86.5 650.1,74.6 653.7,62.6 657.3,52.6 660.9,46.4 664.5,45.4 668.1,49.7 671.6,58.6 675.2,70.3 678.8,82.7 682.4,93.1 686,99.4" fill="none" style="stroke:var(--blue-ink);stroke-width:2.2;stroke-linejoin:round"/>
<line x1="260" y1="200" x2="282" y2="200" style="stroke:var(--blue-ink);stroke-width:2.2;stroke-linecap:round"/>
<text x="287" y="204" text-anchor="start" style="fill:var(--blue-ink);font-size:11px;font-weight:600">training loss</text>
<line x1="390" y1="200" x2="412" y2="200" style="stroke:var(--yellow-ink);stroke-width:2.2;stroke-linecap:round;stroke-dasharray:5 3"/>
<text x="417" y="204" text-anchor="start" style="fill:var(--fg-2);font-size:11px;font-weight:600">validation loss</text>
</svg>
<p class="fig-cap">Read the gap and the level. Good fit: both curves low and close. Overfitting: training loss keeps falling while validation turns up (high variance). Underfitting: both plateau high (high bias). Learning rate too high: the loss jumps around or grows.</p>
</div>

| What you see | Diagnosis | Cure (this week and Week 7) |
|---|---|---|
| train ↓, validation ≈ train, both low | good fit | nothing; maybe stop early |
| train ↓↓ (near 0), validation turns **up** | overfitting = low bias, **high variance** | more data, augmentation, L2, dropout, early stopping, ensembles |
| both plateau **high**, close together | underfitting = **high bias** | more capacity (wider/deeper net *with* non-linearities), polynomial features, train longer |
| loss jumps around or **increases** with epochs | learning rate too high | lower η, schedule (Week 5) |

**[Exam] "99 % training accuracy, 50 % test accuracy. What helps?"** That is overfitting. Regularise: augmentation, dropout, L2, early stopping, more data. Adding layers or polynomial features makes it worse.

**[Exam] "A model with high training *and* test error. What increases its capacity?"** A two-layer network **with** ReLU (or any non-linearity), or polynomial features. Not: L2/L1 (they *reduce* capacity), not stacking linear layers without activations (still a linear model, Week 3 §3.1.5).

### 6.2.4 [Exam] Reading a table of models

A typical question gives training and test errors of several models:

| Model | train error | test error | Reading |
|---|---|---|---|
| A | 0.30 | 0.32 | both high, small gap ⇒ underfits (high bias) |
| B | 0.02 | 0.25 | lowest train, large gap ⇒ **overfits** (high variance) |
| C | 0.08 | 0.10 | low and close ⇒ **best generalisation** |

- "The model with the lowest training error generalises best" ✗ (B).
- "B overfits" ✓; "C is the best choice" ✓.
- "A's high training error alone proves underfitting" ✗ (you must also compare it with the test error and with what the task allows).

### 6.2.5 Validation set: tuning without cheating

Hyper-parameters ($\lambda$, dropout rate, depth, epochs) must be chosen with data **other than the test set**, otherwise the test error stops being an honest estimate (we would be fitting to it). Split the data three ways:

```mermaid
flowchart LR
  D(("All labelled<br/>data")):::base --> TR(("Training set<br/>fit weights")):::core
  D --> VA(("Validation set<br/>choose λ, epochs,<br/>architecture")):::q
  D --> TE(("Test set<br/>report once")):::good
  classDef base fill:#F7F7F9,stroke:#464646,stroke-width:3px,color:#1F1F1F,font-weight:bold
  classDef core fill:#E6ECF5,stroke:#1F3A60,stroke-width:3px,color:#1F3A60,font-weight:bold
  classDef good fill:#E3F1EE,stroke:#14645A,stroke-width:3px,color:#14645A,font-weight:bold
  classDef q fill:#EEE8F5,stroke:#5A3C82,stroke-width:3px,color:#5A3C82,font-weight:bold
```

**[Exam] "Choose λ from cross-validation results."** Pick the λ with the **lowest validation loss**. The lowest *training* loss is always at λ = 0 (no penalty), which says nothing about generalisation.

| λ | train loss | validation loss |
|---|---|---|
| 0 | **0.05** | 0.40 |
| 0.01 | 0.09 | 0.22 |
| 0.1 | 0.15 | **0.18** ← choose |
| 1 | 0.35 | 0.37 |

<details>
<summary><b>Try it yourself</b>: why does the training loss in the λ table only go up as λ grows?</summary>

The regularised optimum trades data fit for small weights. With λ = 0 the optimiser minimises the data loss alone, so any λ > 0 can only give a data loss that is equal or larger. (The *penalised* objective $\mathcal L+\lambda\Omega$ is also always $\ge\mathcal L$.)

</details>

---

## 6.3 Estimate error from test data

### 6.3.1 [Derivation] Splitting the expected error of one point

Use the setup of §6.1: $y=f(x)+\varepsilon$, $\mathbb E[\varepsilon]=0$, $\mathrm{Var}(\varepsilon)=\sigma^2$, and write $\hat f=\hat f(x)$, $f=f(x)$. For any point,
$$(\hat f-y)^2=(\hat f-f-\varepsilon)^2=(\hat f-f)^2+\varepsilon^2-2\varepsilon(\hat f-f).$$
Take expectations:
$$\boxed{\mathbb E\big[(\hat f-y)^2\big]=\underbrace{\mathbb E\big[(\hat f-f)^2\big]}_{\text{true error (what we want)}}+\sigma^2-2\,\underbrace{\mathbb E\big[\varepsilon(\hat f-f)\big]}_{\text{covariance term}}}$$
The left side is what we can **measure** (average squared error on some data). The right side has what we want, a constant $\sigma^2$, and one troublesome term. Everything depends on whether that covariance term is zero.

### 6.3.2 On test points the covariance term vanishes

A test point $(x_j,y_j)$ was **not** used to fit $\hat f$. So its noise $\varepsilon_j$ is independent of $\hat f(x_j)-f(x_j)$, and
$$\mathbb E\big[\varepsilon_j(\hat f_j-f_j)\big]=\mathbb E[\varepsilon_j]\cdot\mathbb E[\hat f_j-f_j]=0\cdot(\ldots)=0.$$
Therefore, by the law of large numbers,
$$\underbrace{\frac1m\sum_{j=1}^m(\hat f_j-y_j)^2}_{\text{empirical test error}}\ \approx\ \mathbb E\big[(\hat f-f)^2\big]+\sigma^2\qquad(m\text{ large}).$$
**The empirical test error is an unbiased estimate of the true error, up to the irreducible constant $\sigma^2$.** That is the whole justification for holding out a test set.

<div class="fig" role="img" aria-label="Test-set estimates of the true error converge as the test set grows">
<svg viewBox="0 0 640 286" width="640" style="font-family:var(--font)" aria-hidden="true">
<text x="320" y="24" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">estimated error vs number of test points m (log scale)</text>
<line x1="70" y1="236" x2="570" y2="236" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="178.9" x2="570" y2="178.9" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="121.7" x2="570" y2="121.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="64.6" x2="570" y2="64.6" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="36" x2="70" y2="236" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="207" y1="36" x2="207" y2="236" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="344" y1="36" x2="344" y2="236" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="481" y1="36" x2="481" y2="236" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="236" x2="570" y2="236" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="70" y1="36" x2="70" y2="236" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="70" y="251" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="207" y="251" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">8</text>
<text x="344" y="251" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">32</text>
<text x="481" y="251" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">128</text>
<text x="63" y="240" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="63" y="182.9" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.2</text>
<text x="63" y="125.7" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.4</text>
<text x="63" y="68.6" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.6</text>
<text x="320" y="267" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">test points m</text>
<polygon points="70,51.2 160.5,36 229,44.4 297.5,83.5 366,99.6 434.5,108.4 503,118.6 571.5,127.3 571.5,158.6 503,166.6 434.5,172 366,185.8 297.5,195.7 229,204.6 160.5,216.4 70,229.3" fill="var(--blue)" opacity="0.55" style="stroke:var(--blue-ink);stroke-width:0.8;stroke-linejoin:round"/>
<polyline points="70,146 160.5,152 229,145.1 297.5,144.7 366,147 434.5,142.9 503,143.7 571.5,143.9" fill="none" style="stroke:var(--blue-ink);stroke-width:2.6;stroke-linejoin:round"/>
<circle cx="70" cy="146" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="160.5" cy="152" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="229" cy="145.1" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="297.5" cy="144.7" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="366" cy="147" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="434.5" cy="142.9" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="503" cy="143.7" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="571.5" cy="143.9" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<line x1="70" y1="144.3" x2="570" y2="144.3" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round;stroke-dasharray:6 4"/>
<line x1="70" y1="226.8" x2="570" y2="226.8" style="stroke:var(--red-ink);stroke-width:1.6;stroke-linecap:round;stroke-dasharray:6 4"/>
<text x="566" y="138.3" text-anchor="end" style="fill:var(--green-ink);font-size:11px;font-weight:700">true error 0.321</text>
<text x="566" y="220.8" text-anchor="end" style="fill:var(--red-ink);font-size:11px;font-weight:700">training error 0.032 (optimistic)</text>
</svg>
<p class="fig-cap">A degree-6 polynomial fitted on 15 noisy points (σ = 0.3). Its training error is 0.032, far below its true error 0.321. Estimates from m fresh test points (400 repeats per m) are centred on the true error: the shaded band (10th–90th percentile) shrinks like 1/√m. Fresh data is an unbiased judge; the training data is not.</p>
</div>

### 6.3.3 How many test points? (the size of the window)

Each test point contributes one independent squared error $e_j=(\hat f_j-y_j)^2$. The average of $m$ independent values has standard deviation $\mathrm{sd}(e)/\sqrt m$. So:

| test points $m$ | relative noise of the estimate |
|---|---|
| 25 | $1/5=20\%$ of $\mathrm{sd}(e)$ |
| 100 | 10 % |
| 10,000 | 1 % |

Quadrupling the test set halves the uncertainty. The estimate is honest for any $m$, but precise only for large $m$.

**[Ex]** A test set of $m=4$ points gives squared errors $0.2,\ 0.5,\ 0.1,\ 0.4$, and $\sigma^2=0.1$ is known. Empirical test error $=1.2/4=0.3$, so the estimate of $\mathbb E[(\hat f-f)^2]$ is $0.3-0.1=0.2$. With only four points this estimate is rough; with 400 points it would be trustworthy.

### 6.3.4 Why the same trick fails on training points

For a **training** point, $\hat f$ was fitted **using** $y_i=f_i+\varepsilon_i$. If $\varepsilon_i$ happens to be large and positive, a flexible model bends upwards to follow it, so $\hat f_i-f_i$ is also positive: the two are **positively correlated**, the covariance term is **positive**, and
$$\text{training error}=\text{true error}+\sigma^2-2(\text{positive})\ \Longrightarrow\ \text{training error is too optimistic}.$$
How optimistic? That is the subject of §6.4.

> [!TIP]
> **One sentence to remember.** *A test point's noise is a stranger to the model; a training point's noise is an old friend the model has learned to agree with.*

<details>
<summary><b>Try it yourself</b>: a model memorises the training set (f̂(xᵢ) = yᵢ exactly). What is its training error, and what does the covariance term equal?</summary>

Training error $=0$. Then $0=\mathbb E[(\hat f-f)^2]+\sigma^2-2\,\mathbb E[\varepsilon(\hat f-f)]$, and since $\hat f_i-f_i=\varepsilon_i$, the covariance term is $\mathbb E[\varepsilon^2]=\sigma^2$ and the true error part is $\sigma^2$ too: $0=\sigma^2+\sigma^2-2\sigma^2$ ✓. The training error says 0; the truth is $2\sigma^2$ on fresh data.

</details>

---

## 6.4 True error vs model complexity

### 6.4.1 [Derivation] The gap, via Stein's lemma

Write $\hat f_i=\hat f(x_i)$, $f_i=f(x_i)$, $y_i=f_i+\varepsilon_i$. For any point,
$$\mathbb E[(\hat f_i-y_i)^2]=\mathbb E[(\hat f_i-f_i)^2]+\sigma^2-2\,\mathbb E[\varepsilon_i(\hat f_i-f_i)].$$
- **Test point:** $\varepsilon_i$ was not seen in training, so it is independent of $\hat f_i$ and the last term is 0.
- **Training point:** $\hat f_i$ was fit using $y_i$, so it is correlated with $\varepsilon_i$. **Stein's lemma** (for Gaussian noise) gives $\mathbb E[\varepsilon_i(\hat f_i-f_i)]=\sigma^2\,\mathbb E\big[\partial\hat f_i/\partial y_i\big]$.

Putting the two together (averaging over $m$ training points):
$$\boxed{\text{true error}=\text{training error}+\frac{2\sigma^2}{m}\sum_{i=1}^m\frac{\partial\hat f(x_i)}{\partial y_i}}$$

**[Intuition]** $\partial\hat f(x_i)/\partial y_i$ asks: *if I nudge one training label, how much does the model's prediction at that point follow?* A model that memorises ($\hat f(x_i)=y_i$) has derivative 1 everywhere: maximum optimism. A very rigid model barely reacts: small gap. So **the more a model can bend to individual labels, the more its training error underestimates its true error.** Regularization reduces that sensitivity.

**[Ex]** For ordinary least squares with $p$ parameters, $\sum_i\partial\hat f(x_i)/\partial y_i=p$ (the trace of the "hat" matrix). With $\sigma^2=1$, $m=100$, $p=10$: gap $=2\cdot1\cdot10/100=0.2$. Double the parameters, double the gap.

### 6.4.2 Reading the formula: the gap *is* model complexity

$$\text{true error}=\text{empirical train error}+\text{small constant}+\underbrace{\frac{2\sigma^2}{n}\sum_{i=1}^n\frac{\partial\hat f(x_i)}{\partial y_i}}_{\Omega(\text{model complexity})}$$

The sum $\sum_i\partial\hat f(x_i)/\partial y_i$ measures **how much the model's predictions follow its own training labels**. That is a precise meaning of "complexity":

| Model | $\partial\hat f(x_i)/\partial y_i$ | $\sum_i$ | gap $\frac{2\sigma^2}{n}\sum$ |
|---|---|---|---|
| constant predictor $\hat f=\bar y$ (the mean label) | $1/n$ | 1 | $2\sigma^2/n$ (tiny) |
| least squares with $p$ parameters | (diagonal of the hat matrix) | $p$ | $2\sigma^2p/n$ |
| memoriser / 1-nearest-neighbour | 1 | $n$ | $2\sigma^2$ (huge) |

<div class="fig" role="img" aria-label="Training error, true error and the complexity gap against the number of parameters">
<svg viewBox="0 0 640 290" width="640" style="font-family:var(--font)" aria-hidden="true">
<text x="320" y="24" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">expected errors vs model complexity</text>
<line x1="70" y1="236" x2="570" y2="236" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="173.5" x2="570" y2="173.5" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="111" x2="570" y2="111" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="48.5" x2="570" y2="48.5" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="36" x2="70" y2="236" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="175.3" y1="36" x2="175.3" y2="236" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="306.8" y1="36" x2="306.8" y2="236" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="438.4" y1="36" x2="438.4" y2="236" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="570" y1="36" x2="570" y2="236" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="236" x2="570" y2="236" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="70" y1="36" x2="70" y2="236" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="70" y="251" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="175.3" y="251" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">5</text>
<text x="306.8" y="251" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">10</text>
<text x="438.4" y="251" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">15</text>
<text x="570" y="251" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">20</text>
<text x="63" y="240" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="63" y="177.5" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="63" y="115" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="63" y="52.5" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">3</text>
<text x="320" y="267" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">number of parameters p</text>
<polyline points="70,66.4 96.3,95.8 122.6,115.8 148.9,129.2 175.3,137.9 201.6,143.4 227.9,146.6 254.2,148.2 280.5,148.7 306.8,148.4 333.2,147.6 359.5,146.4 385.8,145 412.1,143.3 438.4,141.5 464.7,139.7 491.1,137.7 517.4,135.8 543.7,133.7 570,131.7" fill="none" style="stroke:var(--red-ink);stroke-width:2.6;stroke-linejoin:round"/>
<circle cx="70" cy="66.4" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="96.3" cy="95.8" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="122.6" cy="115.8" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="148.9" cy="129.2" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="175.3" cy="137.9" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="201.6" cy="143.4" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="227.9" cy="146.6" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="254.2" cy="148.2" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="280.5" cy="148.7" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="306.8" cy="148.4" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="333.2" cy="147.6" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="359.5" cy="146.4" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="385.8" cy="145" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="412.1" cy="143.3" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="438.4" cy="141.5" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="464.7" cy="139.7" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="491.1" cy="137.7" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="517.4" cy="135.8" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="543.7" cy="133.7" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="570" cy="131.7" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<polyline points="70,70.6 96.3,104.2 122.6,128.3 148.9,145.8 175.3,158.7 201.6,168.4 227.9,175.7 254.2,181.5 280.5,186.2 306.8,190.1 333.2,193.5 359.5,196.4 385.8,199.1 412.1,201.6 438.4,204 464.7,206.3 491.1,208.6 517.4,210.8 543.7,212.9 570,215" fill="none" style="stroke:var(--blue-ink);stroke-width:2.6;stroke-linejoin:round"/>
<circle cx="70" cy="70.6" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="96.3" cy="104.2" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="122.6" cy="128.3" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="148.9" cy="145.8" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="175.3" cy="158.7" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="201.6" cy="168.4" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="227.9" cy="175.7" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="254.2" cy="181.5" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="280.5" cy="186.2" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="306.8" cy="190.1" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="333.2" cy="193.5" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="359.5" cy="196.4" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="385.8" cy="199.1" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="412.1" cy="201.6" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="438.4" cy="204" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="464.7" cy="206.3" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="491.1" cy="208.6" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="517.4" cy="210.8" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="543.7" cy="212.9" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="570" cy="215" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<polyline points="70,231.8 96.3,227.7 122.6,223.5 148.9,219.3 175.3,215.2 201.6,211 227.9,206.8 254.2,202.7 280.5,198.5 306.8,194.3 333.2,190.2 359.5,186 385.8,181.8 412.1,177.7 438.4,173.5 464.7,169.3 491.1,165.2 517.4,161 543.7,156.8 570,152.7" fill="none" style="stroke:var(--yellow-ink);stroke-width:2;stroke-linejoin:round;stroke-dasharray:5 4"/>
<polyline points="70,131 96.3,162.5 122.6,184.6 148.9,200 175.3,210.8 201.6,218.4 227.9,223.6 254.2,227.4 280.5,229.9 306.8,231.8 333.2,233 359.5,233.9 385.8,234.5 412.1,235 438.4,235.3 464.7,235.5 491.1,235.7 517.4,235.8 543.7,235.8 570,235.9" fill="none" style="stroke:var(--fg-2);stroke-width:1.6;stroke-linejoin:round;stroke-dasharray:2 3"/>
<line x1="280.5" y1="236" x2="280.5" y2="36" style="stroke:var(--green-ink);stroke-width:1.4;stroke-linecap:round;stroke-dasharray:4 3"/>
<text x="286.5" y="44.5" text-anchor="start" style="fill:var(--green-ink);font-size:11px;font-weight:700">best p = 9</text>
<text x="566" y="123.7" text-anchor="end" style="fill:var(--red-ink);font-size:11px;font-weight:700">true error</text>
<text x="566" y="231" text-anchor="end" style="fill:var(--blue-ink);font-size:11px;font-weight:700">training error</text>
<text x="566" y="144.7" text-anchor="end" style="fill:var(--yellow-ink);font-size:11px;font-weight:700">gap 2σ²p/n</text>
<text x="154.9" y="194" text-anchor="start" style="fill:var(--fg-2);font-size:11px;font-weight:600">bias²</text>
</svg>
<p class="fig-cap">Least squares with p parameters, n = 30 points, σ² = 1 (bias² falling as 2.4·0.7ᵖ). Expected training error is bias² + σ²(1 − p/n) and keeps falling; expected true error is bias² + σ²(1 + p/n). The gap between them is exactly 2σ²p/n, the Stein term: it grows with model complexity. The best model (p = 9) sits at the bottom of the true-error U.</p>
</div>

### 6.4.3 The conclusion that motivates all of regularisation

Since we can only minimise what we can compute, and the training error hides a complexity penalty, we should minimise **both together**:

$$\boxed{\min_\theta\ \underbrace{\mathcal L_{\text{train}}(\theta)}_{\text{fit the data}}+\underbrace{\Omega(\theta)}_{\text{stay simple}}}$$

Every remaining section of this week is a different choice of $\Omega$, or a procedure that acts like one:

| Section | How it limits complexity |
|---|---|
| §6.5 L2 / L1 | explicit penalty $\frac\alpha2\lVert w\rVert^2$ or $\lambda\lVert w\rVert_1$ |
| §6.6 augmentation, sharing | more effective data; fewer free parameters |
| §6.7–§6.8 noise | implicit penalty (input noise = L2 for linear models); bounded targets |
| §6.9 early stopping | limits how far the weights travel (≈ L2) |
| §6.10–§6.11 ensembles, dropout | average away the variance |

**[Ex]** $\sigma^2=0.25$, $n=200$ points, least squares with $p=40$ parameters, training error $0.18$. Estimated true error ≈ $0.18+\frac{2\times0.25\times40}{200}=0.18+0.10=0.28$. Cutting the model to $p=10$ shrinks the penalty to $0.025$; it is worth it if the training error rises by less than $0.075$.

<details>
<summary><b>Try it yourself</b>: why is the constant predictor's derivative ∂f̂(xᵢ)/∂yᵢ equal to 1/n?</summary>

$\hat f(x)=\bar y=\frac1n\sum_k y_k$ for every $x$, so nudging one label $y_i$ by $\delta$ moves every prediction, including $\hat f(x_i)$, by $\delta/n$.

</details>

---

## 6.5 L2 regularization

### 6.5.1 Objective and update

$$\tilde{\mathcal L}(\mathbf w)=\mathcal L(\mathbf w)+\frac\alpha2\lVert\mathbf w\rVert^2,\qquad \nabla\tilde{\mathcal L}=\nabla\mathcal L+\alpha\mathbf w,$$
$$\mathbf w_{t+1}=\mathbf w_t-\eta\nabla\mathcal L(\mathbf w_t)-\eta\alpha\mathbf w_t=\underbrace{(1-\eta\alpha)}_{\text{decay}}\mathbf w_t-\eta\nabla\mathcal L(\mathbf w_t).$$
Every step first **shrinks** the weights by a constant factor, then takes the usual step: hence the name **weight decay**.

**[Exam] End-term.** $J(w)=L(w)+\frac\lambda2w^2$, $w_t=3$, $\partial L/\partial w=4$, $\lambda=0.1$, $\eta=0.05$:

| Line | Calculation | Result |
|---|---|---|
| 1 | $\nabla J=\nabla L+\lambda w=4+0.1\times3$ | 4.3 |
| 2 | $w_{t+1}=3-0.05\times4.3$ | **2.785** |
| 3 | check with the decay form: $(1-0.005)\times3-0.05\times4$ | $2.985-0.2=2.785$ ✓ |

### 6.5.2 [Derivation] Where L2 moves the optimum

Let $\mathbf w^*$ minimise the unregularized loss. Near it, a second-order Taylor expansion (gradient is 0 at a minimum) gives
$$\mathcal L(\mathbf w)\approx\mathcal L(\mathbf w^*)+\tfrac12(\mathbf w-\mathbf w^*)^\top H(\mathbf w-\mathbf w^*),\qquad \nabla\mathcal L(\mathbf w)\approx H(\mathbf w-\mathbf w^*).$$
At the regularized optimum $\tilde{\mathbf w}$: $H(\tilde{\mathbf w}-\mathbf w^*)+\alpha\tilde{\mathbf w}=0$, so
$$\tilde{\mathbf w}=(H+\alpha I)^{-1}H\,\mathbf w^*.$$
Diagonalise $H=Q\Lambda Q^\top$ ($Q$ orthogonal, $\Lambda=\mathrm{diag}(\lambda_i)$):
$$\tilde{\mathbf w}=Q(\Lambda+\alpha I)^{-1}\Lambda\,Q^\top\mathbf w^*\quad\Longrightarrow\quad\boxed{\text{component }i\text{ is scaled by }\frac{\lambda_i}{\lambda_i+\alpha}}$$

| Direction | $\lambda_i$ vs $\alpha$ | factor $\frac{\lambda_i}{\lambda_i+\alpha}$ | meaning |
|---|---|---|---|
| high curvature (loss cares a lot) | $\lambda_i\gg\alpha$ | ≈ 1 | kept |
| low curvature (loss barely cares) | $\lambda_i\ll\alpha$ | ≈ 0 | shrunk away |
| no regularization | $\alpha=0$ | 1 | $\tilde{\mathbf w}=\mathbf w^*$ |

**Effective number of parameters** $=\sum_i\frac{\lambda_i}{\lambda_i+\alpha}<n$: L2 quietly switches off the directions the data does not support.

**[Ex]** Eigenvalues $10,1,0.1$, $\alpha=1$: factors $0.909,\ 0.5,\ 0.091$; effective parameters $\approx1.5$ instead of 3.

**[Ex] 1-D check.** $\mathcal L=(w-4)^2$ (so $H=2$, $w^*=4$), $\alpha=2$. Formula: $\tilde w=\frac{2}{2+2}\cdot4=2$. Direct: minimise $(w-4)^2+w^2$: $2(w-4)+2w=0\Rightarrow w=2$ ✓.

<div class="fig" role="img" aria-label="L2 regularisation geometry">
<svg viewBox="0 0 700 226" width="700" style="font-family:var(--font)" aria-hidden="true">
<line x1="46" y1="170" x2="296" y2="170" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="103.3" x2="296" y2="103.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="36.7" x2="296" y2="36.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="71.1" y1="30" x2="71.1" y2="170" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="154.4" y1="30" x2="154.4" y2="170" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="237.8" y1="30" x2="237.8" y2="170" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="30" x2="46" y2="170" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="46" y1="170" x2="296" y2="170" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="71.1" y="183" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">0.1</text>
<text x="154.4" y="183" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">1</text>
<text x="237.8" y="183" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">10</text>
<text x="40" y="173.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="40" y="106.8" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0.5</text>
<text x="40" y="40.2" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">1</text>
<text x="171" y="196" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">curvature λᵢ of the direction</text>
<text x="12" y="100" text-anchor="middle" transform="rotate(-90 12 100)" style="fill:var(--muted);font-size:10.5px;font-weight:400">factor kept</text>
<text x="171" y="16" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">L2 scales each direction by λᵢ / (λᵢ + α)</text>
<polyline points="46,163.7 47.6,163.4 49.1,163.1 50.7,162.8 52.3,162.5 53.8,162.2 55.4,161.9 56.9,161.6 58.5,161.2 60.1,160.8 61.6,160.5 63.2,160.1 64.8,159.7 66.3,159.3 67.9,158.8 69.4,158.4 71,157.9 72.6,157.4 74.1,156.9 75.7,156.4 77.3,155.9 78.8,155.3 80.4,154.7 81.9,154.1 83.5,153.5 85.1,152.9 86.6,152.2 88.2,151.6 89.8,150.9 91.3,150.2 92.9,149.4 94.4,148.7 96,147.9 97.6,147.1 99.1,146.2 100.7,145.4 102.3,144.5 103.8,143.6 105.4,142.7 106.9,141.7 108.5,140.7 110.1,139.7 111.6,138.7 113.2,137.7 114.8,136.6 116.3,135.5 117.9,134.4 119.4,133.3 121,132.1 122.6,130.9 124.1,129.7 125.7,128.5 127.3,127.2 128.8,126 130.4,124.7 131.9,123.4 133.5,122.1 135.1,120.7 136.6,119.4 138.2,118 139.8,116.7 141.3,115.3 142.9,113.9 144.4,112.5 146,111.1 147.6,109.6 149.1,108.2 150.7,106.8 152.3,105.3 153.8,103.9 155.4,102.5 156.9,101 158.5,99.6 160.1,98.1 161.6,96.7 163.2,95.3 164.8,93.9 166.3,92.5 167.9,91.1 169.4,89.7 171,88.3 172.6,87 174.1,85.6 175.7,84.3 177.3,83 178.8,81.7 180.4,80.4 181.9,79.1 183.5,77.9 185.1,76.7 186.6,75.5 188.2,74.3 189.8,73.2 191.3,72 192.9,70.9 194.4,69.8 196,68.8 197.6,67.7 199.1,66.7 200.7,65.7 202.3,64.7 203.8,63.8 205.4,62.9 206.9,62 208.5,61.1 210.1,60.3 211.6,59.4 213.2,58.6 214.8,57.8 216.3,57.1 217.9,56.4 219.4,55.6 221,54.9 222.6,54.3 224.1,53.6 225.7,53 227.3,52.4 228.8,51.8 230.4,51.2 231.9,50.7 233.5,50.1 235.1,49.6 236.6,49.1 238.2,48.7 239.8,48.2 241.3,47.7 242.9,47.3 244.4,46.9 246,46.5 247.6,46.1 249.1,45.7 250.7,45.4 252.2,45 253.8,44.7 255.4,44.4 256.9,44.1 258.5,43.8 260.1,43.5 261.6,43.2 263.2,43 264.8,42.7 266.3,42.5 267.9,42.2 269.4,42 271,41.8 272.6,41.6 274.1,41.4 275.7,41.2 277.3,41 278.8,40.8 280.4,40.7 281.9,40.5 283.5,40.3 285.1,40.2 286.6,40 288.2,39.9 289.8,39.8 291.3,39.6 292.9,39.5 294.4,39.4 296,39.3" fill="none" style="stroke:var(--blue-ink);stroke-width:2.6;stroke-linejoin:round;stroke-linecap:round"/>
<polyline points="46,125.6 47.6,124.3 49.1,123 50.7,121.6 52.3,120.3 53.8,118.9 55.4,117.6 56.9,116.2 58.5,114.8 60.1,113.4 61.6,112 63.2,110.6 64.8,109.2 66.3,107.7 67.9,106.3 69.4,104.9 71,103.4 72.6,102 74.1,100.5 75.7,99.1 77.3,97.7 78.8,96.2 80.4,94.8 81.9,93.4 83.5,92 85.1,90.6 86.6,89.2 88.2,87.9 89.8,86.5 91.3,85.2 92.9,83.8 94.4,82.5 96,81.3 97.6,80 99.1,78.7 100.7,77.5 102.3,76.3 103.8,75.1 105.4,73.9 106.9,72.8 108.5,71.6 110.1,70.5 111.6,69.5 113.2,68.4 114.8,67.4 116.3,66.4 117.9,65.4 119.4,64.4 121,63.5 122.6,62.6 124.1,61.7 125.7,60.8 127.3,60 128.8,59.2 130.4,58.4 131.9,57.6 133.5,56.8 135.1,56.1 136.6,55.4 138.2,54.7 139.8,54.1 141.3,53.4 142.9,52.8 144.4,52.2 146,51.6 147.6,51 149.1,50.5 150.7,50 152.3,49.5 153.8,49 155.4,48.5 156.9,48 158.5,47.6 160.1,47.2 161.6,46.8 163.2,46.4 164.8,46 166.3,45.6 167.9,45.3 169.4,44.9 171,44.6 172.6,44.3 174.1,44 175.7,43.7 177.3,43.4 178.8,43.1 180.4,42.9 181.9,42.6 183.5,42.4 185.1,42.1 186.6,41.9 188.2,41.7 189.8,41.5 191.3,41.3 192.9,41.1 194.4,40.9 196,40.8 197.6,40.6 199.1,40.4 200.7,40.3 202.3,40.1 203.8,40 205.4,39.9 206.9,39.7 208.5,39.6 210.1,39.5 211.6,39.4 213.2,39.2 214.8,39.1 216.3,39 217.9,38.9 219.4,38.8 221,38.8 222.6,38.7 224.1,38.6 225.7,38.5 227.3,38.4 228.8,38.4 230.4,38.3 231.9,38.2 233.5,38.1 235.1,38.1 236.6,38 238.2,38 239.8,37.9 241.3,37.9 242.9,37.8 244.4,37.8 246,37.7 247.6,37.7 249.1,37.6 250.7,37.6 252.2,37.6 253.8,37.5 255.4,37.5 256.9,37.4 258.5,37.4 260.1,37.4 261.6,37.4 263.2,37.3 264.8,37.3 266.3,37.3 267.9,37.2 269.4,37.2 271,37.2 272.6,37.2 274.1,37.2 275.7,37.1 277.3,37.1 278.8,37.1 280.4,37.1 281.9,37.1 283.5,37 285.1,37 286.6,37 288.2,37 289.8,37 291.3,37 292.9,37 294.4,36.9 296,36.9" fill="none" style="stroke:var(--green-ink);stroke-width:2.2;stroke-linejoin:round;stroke-linecap:round;stroke-dasharray:6 4"/>
<text x="183" y="119.3" text-anchor="start" style="fill:var(--blue-ink);font-size:10.5px;font-weight:700">α = 1</text>
<text x="58.2" y="87.3" text-anchor="start" style="fill:var(--green-ink);font-size:10.5px;font-weight:700">α = 0.1</text>
<circle cx="237.8" cy="48.8" r="4.5" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.8"/>
<text x="244.8" y="64.8" text-anchor="start" style="fill:var(--blue-ink);font-size:10px;font-weight:700">0.909</text>
<circle cx="154.4" cy="103.3" r="4.5" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.8"/>
<text x="161.4" y="117.3" text-anchor="start" style="fill:var(--blue-ink);font-size:10px;font-weight:700">0.5</text>
<circle cx="71.1" cy="157.9" r="4.5" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.8"/>
<text x="78.1" y="171.9" text-anchor="start" style="fill:var(--blue-ink);font-size:10px;font-weight:700">0.091</text>
<line x1="380" y1="177.8" x2="550" y2="177.8" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="380" y1="107" x2="550" y2="107" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="380" y1="36.2" x2="550" y2="36.2" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="394.2" y1="22" x2="394.2" y2="192" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="465" y1="22" x2="465" y2="192" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="535.8" y1="22" x2="535.8" y2="192" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="380" y1="22" x2="380" y2="192" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="380" y1="192" x2="550" y2="192" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="394.2" y="205" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="465" y="205" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">1</text>
<text x="535.8" y="205" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">2</text>
<text x="374" y="181.3" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="374" y="110.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">1</text>
<text x="374" y="39.7" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">2</text>
<text x="465" y="218" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">u: steep (λ = 4)</text>
<text x="350" y="107" text-anchor="middle" transform="rotate(-90 350 107)" style="fill:var(--muted);font-size:10.5px;font-weight:400">v: flat (λ = 1)</text>
<text x="465" y="14" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">weight space, α swept 0 → 12</text>
<ellipse cx="465" cy="107" rx="14.2" ry="28.3" style="fill:none;stroke:var(--blue-ink);stroke-width:1.3;opacity:0.5"/>
<ellipse cx="465" cy="107" rx="22.7" ry="45.4" style="fill:none;stroke:var(--blue-ink);stroke-width:1.3;opacity:0.9"/>
<ellipse cx="465" cy="107" rx="38.8" ry="77.6" style="fill:none;stroke:var(--blue-ink);stroke-width:1.3;opacity:0.5"/>
<polyline points="459.5,191.7 460.3,187.1 460.8,182.5 461,177.8 460.8,173.2 460.3,168.5 459.5,163.9 458.4,159.4 456.9,155 455.2,150.7 453.1,146.5 450.8,142.4 448.2,138.6 445.3,134.9 442.2,131.4 438.9,128.2 435.3,125.2 431.5,122.5 427.6,120 423.4,117.8 419.2,115.9 414.8,114.3 410.3,113 405.8,112.1 401.1,111.4 396.5,111.1 391.8,111.1 387.2,111.4 382.6,112.1" fill="none" style="stroke:var(--red-ink);stroke-width:1.5;stroke-linejoin:round;stroke-linecap:round;stroke-dasharray:4 3"/>
<polyline points="465,107 460.8,121.2 457.1,130.6 453.8,137.4 450.8,142.4 448.1,146.4 445.7,149.5 443.4,152.1 441.4,154.2 439.5,156 437.8,157.6 436.1,158.9 434.6,160.1 433.2,161.2 431.9,162.1 430.7,162.9 429.6,163.7 428.5,164.3 427.5,165 426.5,165.5 425.6,166 424.8,166.5 424,166.9 423.2,167.3 422.5,167.7 421.8,168.1 421.2,168.4 420.5,168.7 419.9,169 419.4,169.2 418.8,169.5 418.3,169.7 417.8,170 417.3,170.2 416.8,170.4 416.4,170.6 416,170.8 415.6,170.9 415.2,171.1 414.8,171.2 414.4,171.4 414,171.5 413.7,171.7 413.4,171.8 413.1,171.9 412.7,172.1 412.4,172.2 412.2,172.3 411.9,172.4" fill="none" style="stroke:var(--green-ink);stroke-width:2.4;stroke-linejoin:round;stroke-linecap:round"/>
<circle cx="465" cy="107" r="5" style="fill:var(--green);stroke:var(--green-ink);stroke-width:2"/>
<text x="473" y="101" text-anchor="start" style="fill:var(--green-ink);font-size:11px;font-weight:700">w*</text>
<circle cx="450.8" cy="142.4" r="5" style="fill:var(--red);stroke:var(--red-ink);stroke-width:2"/>
<text x="458.8" y="156.4" text-anchor="start" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">w̃ (α = 1)</text>
<circle r="4" style="fill:var(--fg)"><animateMotion dur="6s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.8;1" path="M465,107 L460.8,121.2 L457.1,130.6 L453.8,137.4 L450.8,142.4 L448.1,146.4 L445.7,149.5 L443.4,152.1 L441.4,154.2 L439.5,156 L437.8,157.6 L436.1,158.9 L434.6,160.1 L433.2,161.2 L431.9,162.1 L430.7,162.9 L429.6,163.7 L428.5,164.3 L427.5,165 L426.5,165.5 L425.6,166 L424.8,166.5 L424,166.9 L423.2,167.3 L422.5,167.7 L421.8,168.1 L421.2,168.4 L420.5,168.7 L419.9,169 L419.4,169.2 L418.8,169.5 L418.3,169.7 L417.8,170 L417.3,170.2 L416.8,170.4 L416.4,170.6 L416,170.8 L415.6,170.9 L415.2,171.1 L414.8,171.2 L414.4,171.4 L414,171.5 L413.7,171.7 L413.4,171.8 L413.1,171.9 L412.7,172.1 L412.4,172.2 L412.2,172.3 L411.9,172.4"/></circle>
<text x="566" y="70" text-anchor="start" style="fill:var(--fg-2);font-size:10.5px;font-weight:700">flat direction v</text>
<text x="566" y="83" text-anchor="start" style="fill:var(--muted);font-size:10.5px;font-weight:400">shrinks first,</text>
<text x="566" y="96" text-anchor="start" style="fill:var(--muted);font-size:10.5px;font-weight:400">steep u barely moves</text>
<text x="566" y="124" text-anchor="start" style="fill:var(--red-ink);font-size:10.5px;font-weight:400">dashed circle ‖w‖ = ‖w̃‖</text>
<text x="566" y="137" text-anchor="start" style="fill:var(--muted);font-size:10.5px;font-weight:400">touches the loss contour</text>
<text x="566" y="150" text-anchor="start" style="fill:var(--muted);font-size:10.5px;font-weight:400">at w̃ (tangent)</text>
</svg>
<p class="fig-cap">Left: L2 keeps steep directions (λ ≫ α) and removes flat ones. Right: for a loss with Hessian diag(4, 1) the regularised optimum slides from w* toward 0 as α grows; at α = 1 it is w̃ = (0.8, 0.5).</p>
</div>

<details>
<summary><b>Try it yourself</b>: w = 2, ∂L/∂w = −1, η = 0.1, α = 0.5. New w?</summary>

$\nabla\tilde{\mathcal L}=-1+0.5\times2=0$, so $w$ stays at 2: the loss gradient and the decay exactly balance. That is what a regularized optimum looks like.

</details>

### 6.5.3 [Exam] L2 on a symmetric quadratic

**[Ex] Quiz 2.** $\mathcal L_D(\mathbf w)=(w_1-1)^2+(w_2-1)^2$, regularised $\tilde{\mathcal L}=\mathcal L_D+\frac\lambda2\lVert\mathbf w\rVert^2$.

| Line | Calculation | Result |
|---|---|---|
| 1 | unregularised minimiser: $\nabla\mathcal L_D=0$ | $\mathbf w_D^*=(1,1)$ |
| 2 | regularised: $2(w_i-1)+\lambda w_i=0$ | $w_i^*=\frac{2}{2+\lambda}$ |
| 3 | want $\mathbf w^*=(0.5,0.5)$: $\frac2{2+\lambda}=0.5$ | $\lambda=$ **2** |
| 4 | norms: $\lVert\mathbf w^*\rVert=\frac{2\sqrt2}{2+\lambda}$ vs $\lVert\mathbf w_D^*\rVert=\sqrt2$ | smaller for every $\lambda>0$ |
| 5 | "is there a $\lambda>0$ with $\lVert\mathbf w^*\rVert>\lVert\mathbf w^*_D\rVert$?" | **No**: L2 only shrinks |

This is §6.5.2's factor $\frac{\lambda_i}{\lambda_i+\alpha}$ with Hessian eigenvalues $\lambda_i=2$ and $\alpha=\lambda$. When the Hessian is $cI$ the rule becomes $\mathbf w^*=\frac{c}{c+\alpha}\mathbf w_D^*$; with the loss written as $\frac12\lVert\mathbf w-\mathbf w_D^*\rVert^2$ (so $c=1$) it is the guide's $\mathbf w_D^*/(1+\lambda)$.

### 6.5.4 L1 regularisation, and why it gives zeros

$$\tilde{\mathcal L}=\mathcal L(\mathbf w)+\lambda\lVert\mathbf w\rVert_1=\mathcal L(\mathbf w)+\lambda\sum_i|w_i|,\qquad \nabla\tilde{\mathcal L}=\nabla\mathcal L+\lambda\,\mathrm{sign}(\mathbf w).$$

**[Derivation] One coordinate.** Take $\mathcal L=\frac12(w-a)^2$. With L2 ($\frac\alpha2w^2$): $w^*=\frac{a}{1+\alpha}$, never exactly 0 unless $a=0$. With L1 ($\lambda|w|$), set the (sub)gradient to zero: for $w>0$, $w-a+\lambda=0\Rightarrow w=a-\lambda$, valid only if $a>\lambda$; similarly for $w<0$. Otherwise the best choice is $w=0$:
$$w^*=\mathrm{sign}(a)\,\max(|a|-\lambda,\ 0)\qquad\text{(soft thresholding).}$$

| $a$ (unregularised optimum) | L2, $\alpha=1$: $a/2$ | L1, $\lambda=1$: $\mathrm{sign}(a)\max(\vert a\vert -1,0)$ |
|---|---|---|
| 3 | 1.5 | 2 |
| 0.8 | 0.4 | **0** |
| −0.5 | −0.25 | **0** |

L2 shrinks everything **proportionally**; L1 subtracts a **constant** and clips small weights to **exactly zero**.

<div class="fig" role="img" aria-label="Geometry of L2 and L1 regularisation">
<svg viewBox="0 0 700 270" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="180" y="26" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">L2: ‖w‖² ≤ t (circle)</text>
<line x1="40" y1="150" x2="320" y2="150" style="stroke:var(--line-strong);stroke-width:1.2;stroke-linecap:round"/>
<line x1="180" y1="40" x2="180" y2="250" style="stroke:var(--line-strong);stroke-width:1.2;stroke-linecap:round"/>
<text x="316" y="166" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">w₁</text>
<text x="190" y="50" text-anchor="start" style="fill:var(--muted);font-size:11px;font-weight:400">w₂</text>
<circle cx="180" cy="150" r="50" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.8" opacity="0.9"/>
<ellipse cx="260.0" cy="55.0" rx="27.8" ry="15.6" transform="rotate(-30 260.0 55.0)" style="fill:none;stroke:var(--blue-ink);stroke-width:1.4;opacity:0.9"/>
<ellipse cx="260.0" cy="55.0" rx="55.7" ry="31.2" transform="rotate(-30 260.0 55.0)" style="fill:none;stroke:var(--blue-ink);stroke-width:1.4;opacity:0.75"/>
<ellipse cx="260.0" cy="55.0" rx="79.5" ry="44.5" transform="rotate(-30 260.0 55.0)" style="fill:none;stroke:var(--blue-ink);stroke-width:1.4;opacity:1.0"/>
<circle cx="260" cy="55" r="4.5" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="268" y="47" text-anchor="start" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">w*</text>
<circle cx="202.8" cy="105.5" r="5" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<text x="212.8" y="127.5" text-anchor="start" style="fill:var(--red-ink);font-size:11px;font-weight:700">w̃: both ≠ 0</text>
<text x="520" y="26" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">L1: |w₁| + |w₂| ≤ t (diamond)</text>
<line x1="380" y1="150" x2="660" y2="150" style="stroke:var(--line-strong);stroke-width:1.2;stroke-linecap:round"/>
<line x1="520" y1="40" x2="520" y2="250" style="stroke:var(--line-strong);stroke-width:1.2;stroke-linecap:round"/>
<text x="656" y="166" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">w₁</text>
<text x="530" y="50" text-anchor="start" style="fill:var(--muted);font-size:11px;font-weight:400">w₂</text>
<polygon points="570,150 520,100 470,150 520,200" fill="var(--green)" opacity="0.9" style="stroke:var(--green-ink);stroke-width:1.8;stroke-linejoin:round"/>
<ellipse cx="600.0" cy="55.0" rx="31.7" ry="17.7" transform="rotate(-30 600.0 55.0)" style="fill:none;stroke:var(--blue-ink);stroke-width:1.4;opacity:0.9"/>
<ellipse cx="600.0" cy="55.0" rx="63.3" ry="35.5" transform="rotate(-30 600.0 55.0)" style="fill:none;stroke:var(--blue-ink);stroke-width:1.4;opacity:0.75"/>
<ellipse cx="600.0" cy="55.0" rx="90.5" ry="50.7" transform="rotate(-30 600.0 55.0)" style="fill:none;stroke:var(--blue-ink);stroke-width:1.4;opacity:1.0"/>
<circle cx="600" cy="55" r="4.5" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="608" y="47" text-anchor="start" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">w*</text>
<circle cx="526.2" cy="106.2" r="5" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<text x="516.2" y="98.2" text-anchor="end" style="fill:var(--red-ink);font-size:11px;font-weight:700">w̃ on a corner: w₁ = 0</text>
</svg>
<p class="fig-cap">The ellipses are contours of the data loss around its minimiser w* (dot). The regularised optimum is where the smallest contour touches the constraint region. Left: the L2 ball is round, so the contact point has both weights shrunk but non-zero. Right: the L1 diamond has corners on the axes, and contours usually touch a corner first, setting w₁ exactly to 0: sparsity.</p>
</div>

| | L2 (weight decay) | L1 |
|---|---|---|
| penalty | $\frac\alpha2\sum w_i^2$ | $\lambda\sum\vert w_i\vert $ |
| gradient of penalty | $\alpha w$ (shrinks big weights hardest) | $\lambda\,\mathrm{sign}(w)$ (same push on every weight) |
| typical result | many small, non-zero weights | **sparse** weights, automatic feature selection |
| risk | — | too large λ removes useful features ⇒ underfits |

**[Exam] Quiz 2 observations.** "L1 drives some weights to exactly zero, which can cause underfitting if too many useful features are removed" ✓. "L2 drives weights exactly to zero" ✗ (it only shrinks them). "Adding Σw² to the loss" is **L2**; "Σ|w|" is **L1**. "The regularised loss is never smaller than the plain loss at the same weights" ✓ (the penalty is ≥ 0).

> [!WARNING]
> **Regularising an underfitting model makes it worse.** L1 and L2 reduce effective capacity. If both training and test errors are high, the cure is capacity, not a penalty.

<details>
<summary><b>Try it yourself</b>: w = 0.3, ∂L/∂w = 0.2, η = 0.5, L1 with λ = 0.1. One gradient step?</summary>

$\nabla=0.2+0.1\cdot\mathrm{sign}(0.3)=0.3$, so $w\leftarrow0.3-0.5\times0.3=0.15$. With L2 at $\alpha=0.1$ it would be $0.3-0.5(0.2+0.03)=0.185$.

</details>

---

## 6.6 Dataset augmentation and parameter sharing

### 6.6.1 Dataset augmentation

Create new training examples by applying transformations that **do not change the label**: rotations, shifts, crops, flips, scaling, colour/brightness changes, small noise. More (realistic) data ⇒ lower variance (§6.1.3).

**[!]** The transform must preserve the label. Flipping a "6" vertically makes a "9"; rotating a "b" can make a "q". Choose transforms that respect the task.

### 6.6.2 Parameter sharing and tying

- **Sharing:** the same weights are used at many places. CNNs (Week 8) use one small filter across the whole image, so a layer needs hundreds of parameters instead of millions.
- **Tying:** two parts of a network are forced to have related weights, e.g. autoencoder decoder $W^*=W^\top$ (Week 9).

Both reduce the number of **free** parameters, which reduces variance.

### 6.6.3 Augmentation, in pictures and in rules

<div class="fig" role="img" aria-label="Label-preserving and label-breaking augmentations of a handwritten 6">
<svg viewBox="0 0 700 176" width="700" style="font-family:var(--font)" aria-hidden="true">
<rect x="37" y="27" width="84" height="97" rx="4" style="fill:var(--surface);stroke:var(--line-strong);stroke-width:1"/>
<rect x="53" y="30" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="66" y="30" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="79" y="30" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="40" y="43" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="40" y="56" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="40" y="69" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="53" y="69" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="66" y="69" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="79" y="69" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="40" y="82" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="92" y="82" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="40" y="95" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="92" y="95" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="53" y="108" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="66" y="108" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="79" y="108" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<text x="79" y="141" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:600">original: 6</text>
<rect x="172" y="27" width="84" height="97" rx="4" style="fill:var(--surface);stroke:var(--line-strong);stroke-width:1"/>
<rect x="201" y="30" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="214" y="30" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="227" y="30" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="188" y="43" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="188" y="56" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="188" y="69" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="201" y="69" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="214" y="69" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="227" y="69" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="188" y="82" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="240" y="82" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="188" y="95" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="240" y="95" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="201" y="108" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="214" y="108" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="227" y="108" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<text x="214" y="141" text-anchor="middle" style="fill:var(--green-ink);font-size:11px;font-weight:600">shift right → 6 ✓</text>
<rect x="307" y="27" width="84" height="97" rx="4" style="fill:var(--surface);stroke:var(--line-strong);stroke-width:1"/>
<rect x="323" y="30" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="336" y="30" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="349" y="30" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="375" y="30" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="310" y="43" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="310" y="56" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="349" y="56" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="310" y="69" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="323" y="69" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="336" y="69" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="349" y="69" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="310" y="82" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="362" y="82" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="310" y="95" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="336" y="95" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="362" y="95" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="323" y="108" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="336" y="108" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="349" y="108" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="375" y="108" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<text x="349" y="141" text-anchor="middle" style="fill:var(--green-ink);font-size:11px;font-weight:600">pixel noise → 6 ✓</text>
<rect x="442" y="27" width="84" height="97" rx="4" style="fill:var(--surface);stroke:var(--line-strong);stroke-width:1"/>
<rect x="458" y="30" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="471" y="30" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="484" y="30" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="497" y="30" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="445" y="43" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="458" y="43" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="445" y="56" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="458" y="56" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="445" y="69" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="458" y="69" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="471" y="69" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="484" y="69" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="497" y="69" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="445" y="82" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="458" y="82" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="497" y="82" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="510" y="82" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="445" y="95" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="458" y="95" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="497" y="95" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="510" y="95" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="458" y="108" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="471" y="108" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="484" y="108" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<rect x="497" y="108" width="12" height="12" rx="1.5" style="fill:var(--blue-ink)"/>
<text x="484" y="141" text-anchor="middle" style="fill:var(--green-ink);font-size:11px;font-weight:600">thicker stroke → 6 ✓</text>
<rect x="577" y="27" width="84" height="97" rx="4" style="fill:var(--surface);stroke:var(--red-ink);stroke-width:1.4"/>
<rect x="606" y="30" width="12" height="12" rx="1.5" style="fill:var(--red-ink)"/>
<rect x="619" y="30" width="12" height="12" rx="1.5" style="fill:var(--red-ink)"/>
<rect x="632" y="30" width="12" height="12" rx="1.5" style="fill:var(--red-ink)"/>
<rect x="593" y="43" width="12" height="12" rx="1.5" style="fill:var(--red-ink)"/>
<rect x="645" y="43" width="12" height="12" rx="1.5" style="fill:var(--red-ink)"/>
<rect x="593" y="56" width="12" height="12" rx="1.5" style="fill:var(--red-ink)"/>
<rect x="645" y="56" width="12" height="12" rx="1.5" style="fill:var(--red-ink)"/>
<rect x="606" y="69" width="12" height="12" rx="1.5" style="fill:var(--red-ink)"/>
<rect x="619" y="69" width="12" height="12" rx="1.5" style="fill:var(--red-ink)"/>
<rect x="632" y="69" width="12" height="12" rx="1.5" style="fill:var(--red-ink)"/>
<rect x="645" y="69" width="12" height="12" rx="1.5" style="fill:var(--red-ink)"/>
<rect x="645" y="82" width="12" height="12" rx="1.5" style="fill:var(--red-ink)"/>
<rect x="645" y="95" width="12" height="12" rx="1.5" style="fill:var(--red-ink)"/>
<rect x="606" y="108" width="12" height="12" rx="1.5" style="fill:var(--red-ink)"/>
<rect x="619" y="108" width="12" height="12" rx="1.5" style="fill:var(--red-ink)"/>
<rect x="632" y="108" width="12" height="12" rx="1.5" style="fill:var(--red-ink)"/>
<text x="619" y="141" text-anchor="middle" style="fill:var(--red-ink);font-size:11px;font-weight:600">rotate 180° → 9 ✗</text>
</svg>
<p class="fig-cap">Augmentation multiplies the data with transforms that keep the label: shift, small noise, thicker strokes (and small rotations, crops, brightness changes). A 180° rotation turns the 6 into a 9, so for digit recognition it creates wrongly labelled data.</p>
</div>

| Task | Label-preserving transforms | Dangerous transforms |
|---|---|---|
| digit / character recognition | small shifts, small rotations (±15°), thickness, elastic distortions, noise | 180° rotation (6↔9), horizontal flip (b↔d) |
| natural-image classification | horizontal flips, crops, scaling, colour jitter, brightness | vertical flip for scenes (sky below ground) |
| speech | added background noise, small speed or pitch changes | large pitch shift (changes the speaker) |
| text | synonym replacement, back-translation | random word swaps that change the meaning |

**Why it regularises.** More (realistic) training examples reduce variance (§6.1); and the network is told explicitly that the transformed input has the same label, i.e. it learns the **invariance** instead of memorising pixel positions.

### 6.6.4 [Exam] Counting what sharing and tying save

**Tied autoencoder (Quiz 2).** $m$ inputs, a hidden layer with $0.3m$ units (no biases).

| Network | weights stored | count |
|---|---|---|
| untied | $W_1\in\mathbb R^{0.3m\times m}$ and $W_2\in\mathbb R^{m\times0.3m}$ | $0.3m^2+0.3m^2=0.6m^2$ |
| tied ($W_2=W_1^\top$) | only $W_1$ | $0.3m^2$ |
| ratio $n_1/n_2$ | | **2** (e.g. $m=10$: 60/30) |

**Sharing in a convolution (Week 8 preview).** A $32\times32$ grey image mapped to a $30\times30$ map: a fully connected layer needs $1024\times900=921{,}600$ weights; one shared $3\times3$ filter needs **9**. Same output size, 100,000 times fewer free parameters.

---

## 6.7 Injecting noise at inputs

### 6.7.1 [Derivation] Noise = L2 for a linear model

Model $\hat y=\sum_iw_ix_i$. Train on noisy inputs $\tilde x_i=x_i+\varepsilon_i$, $\varepsilon_i\sim\mathcal N(0,\sigma^2)$ independent. The prediction becomes $\tilde y=\hat y+\sum_iw_i\varepsilon_i$, and
$$\mathbb E\big[(\tilde y-y)^2\big]=\mathbb E\big[(\hat y-y)^2\big]+2\,\mathbb E\Big[(\hat y-y)\sum_iw_i\varepsilon_i\Big]+\mathbb E\Big[\Big(\sum_iw_i\varepsilon_i\Big)^2\Big].$$
- Middle term: the noise is independent with mean 0, so it is **0**.
- Last term: $\sum_iw_i^2\mathbb E[\varepsilon_i^2]+\sum_{i\ne j}w_iw_j\mathbb E[\varepsilon_i]\mathbb E[\varepsilon_j]=\sigma^2\sum_iw_i^2$.

$$\boxed{\mathbb E\big[(\tilde y-y)^2\big]=\mathbb E\big[(\hat y-y)^2\big]+\sigma^2\lVert\mathbf w\rVert^2}$$
Training with Gaussian input noise **is** L2 regularization with $\alpha/2=\sigma^2$ (for linear models; approximately for others). The denoising autoencoder of Week 9 is the same idea.

**[Ex]** $\mathbf w=(2,-1)$, $\sigma^2=0.1$: implicit penalty $0.1\times(4+1)=0.5$.

---

## 6.8 Injecting noise at outputs (label smoothing)

Hard one-hot targets push the network to output probability exactly 1, which needs logits going to infinity: overconfidence and large weights. **Soft targets** with $k$ classes and a small $\varepsilon$:
$$y_{\text{correct}}=1-\varepsilon,\qquad y_{\text{other}}=\frac{\varepsilon}{k-1}.$$

**[Ex]** $k=10$, $\varepsilon=0.1$: correct $0.9$, each other class $0.1/9=0.0111$.

Prediction gives the correct class $0.7$ and $0.0333$ to each of the others:

| Target | Cross-entropy | Minimised when |
|---|---|---|
| hard $(1,0,\dots)$ | $-\ln0.7=0.357$ | $p_{\text{correct}}\to1$ (logits → ∞) |
| smoothed $(0.9,0.011,\dots)$ | $-[0.9\ln0.7+9(0.0111)\ln0.0333]=0.661$ | $p_{\text{correct}}=0.9$ exactly |

The smoothed target has a **finite** optimum, so the weights have no reason to grow without bound.

### 6.8.1 [Exam] Cross-entropy with a soft target

**[Ex] Quiz 2.** Five classes, smoothed target $\mathbf y=(0.9,\ 0.025,\ 0.025,\ 0.025,\ 0.025)$, prediction $\hat{\mathbf y}=(0.6,\ 0.1,\ 0.1,\ 0.1,\ 0.1)$.

| Line | Calculation | Result |
|---|---|---|
| 1 | $\mathcal L=-\sum_iy_i\ln\hat y_i$ | (every class contributes now) |
| 2 | true class: $-0.9\ln0.6=0.9\times0.5108$ | 0.4597 |
| 3 | other four: $-4\times0.025\ln0.1=0.1\times2.3026$ | 0.2303 |
| 4 | total | **0.690** |
| 5 | compare: hard one-hot target | $-\ln0.6=0.511$ |

<div class="fig" role="img" aria-label="Hard one-hot target, smoothed target and a prediction">
<svg viewBox="0 0 640 240" width="640" style="font-family:var(--font)" aria-hidden="true">
<text x="320" y="24" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">probability per class</text>
<line x1="70" y1="196" x2="570" y2="196" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="119.8" x2="570" y2="119.8" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="43.6" x2="570" y2="43.6" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="70" y1="196" x2="570" y2="196" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="70" y1="36" x2="70" y2="196" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="63" y="200" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="63" y="123.8" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.5</text>
<text x="63" y="47.6" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<rect x="88" y="43.6" width="18" height="152.4" rx="2" style="fill:var(--panel);stroke:var(--fg-2);stroke-width:1.2"/>
<rect x="110" y="58.9" width="18" height="137.1" rx="2" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.2"/>
<rect x="132" y="104.6" width="18" height="91.4" rx="2" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="120" y="212" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">class 1</text>
<rect x="188" y="196" width="18" height="0.5" rx="2" style="fill:var(--panel);stroke:var(--fg-2);stroke-width:1.2"/>
<rect x="210" y="192.2" width="18" height="3.8" rx="2" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.2"/>
<rect x="232" y="180.8" width="18" height="15.2" rx="2" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="220" y="212" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">class 2</text>
<rect x="288" y="196" width="18" height="0.5" rx="2" style="fill:var(--panel);stroke:var(--fg-2);stroke-width:1.2"/>
<rect x="310" y="192.2" width="18" height="3.8" rx="2" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.2"/>
<rect x="332" y="180.8" width="18" height="15.2" rx="2" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="320" y="212" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">class 3</text>
<rect x="388" y="196" width="18" height="0.5" rx="2" style="fill:var(--panel);stroke:var(--fg-2);stroke-width:1.2"/>
<rect x="410" y="192.2" width="18" height="3.8" rx="2" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.2"/>
<rect x="432" y="180.8" width="18" height="15.2" rx="2" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="420" y="212" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">class 4</text>
<rect x="488" y="196" width="18" height="0.5" rx="2" style="fill:var(--panel);stroke:var(--fg-2);stroke-width:1.2"/>
<rect x="510" y="192.2" width="18" height="3.8" rx="2" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.2"/>
<rect x="532" y="180.8" width="18" height="15.2" rx="2" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="520" y="212" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">class 5</text>
<rect x="330" y="50" width="10" height="10" rx="2" style="fill:var(--panel);stroke:var(--fg-2);stroke-width:1"/>
<text x="346" y="59" text-anchor="start" style="fill:var(--fg-2);font-size:11px;font-weight:600">hard target</text>
<rect x="330" y="66" width="10" height="10" rx="2" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1"/>
<text x="346" y="75" text-anchor="start" style="fill:var(--green-ink);font-size:11px;font-weight:600">smoothed ε = 0.1</text>
<rect x="330" y="82" width="10" height="10" rx="2" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1"/>
<text x="346" y="91" text-anchor="start" style="fill:var(--blue-ink);font-size:11px;font-weight:600">prediction ŷ</text>
</svg>
<p class="fig-cap">Five classes, true class 1. The hard target asks for probability 1; the smoothed target (ε = 0.1) asks for 0.9 and 0.025 elsewhere. For the prediction (0.6, 0.1, 0.1, 0.1, 0.1) the cross-entropy is 0.511 against the hard target and 0.690 against the soft one; the soft loss is minimised when the prediction equals the soft target itself.</p>
</div>

**[Derivation] The gradient keeps a finite target.** For softmax outputs, $\partial\mathcal L/\partial z_i=\hat y_i-y_i$ whatever target vector $\mathbf y$ we use (Week 3). With a hard target the gradient at the true class is $\hat y-1<0$ until $\hat y$ reaches 1, which needs an infinite logit. With the soft target it is $\hat y-0.9$, which is **zero** once $\hat y=0.9$: the network has a finite goal and no reason to grow its weights without bound.

| Term | Meaning |
|---|---|
| soft target | a probabilistic (non-0/1) label, e.g. 0.9 / 0.025 / … |
| label smoothing | building that soft target from a one-hot label with a small ε |
| "noise at the output" | the course's name for the same idea: the label is treated as possibly wrong with probability ε |

---

## 6.9 Early stopping

### 6.9.1 The procedure

Track validation error during training. Keep the best weights so far. If validation error has not improved for **$p$ epochs** (patience), stop and return the best weights.

**[Ex]** Validation errors by epoch: $0.50,\,0.42,\,0.38,\,0.37,\,0.39,\,0.38,\,0.40,\,0.41$, patience $p=3$.

| Epoch | Val error | Best so far | Epochs without improvement |
|---|---|---|---|
| 1 | 0.50 | 0.50 (ep 1) | 0 |
| 2 | 0.42 | 0.42 (ep 2) | 0 |
| 3 | 0.38 | 0.38 (ep 3) | 0 |
| 4 | 0.37 | **0.37 (ep 4)** | 0 |
| 5 | 0.39 | 0.37 | 1 |
| 6 | 0.38 | 0.37 | 2 |
| 7 | 0.40 | 0.37 | **3 ⇒ stop** |

Training stops after epoch 7 and returns the **epoch-4** weights. (Epoch 6 improved on epoch 5 but not on the best, so it does not reset the counter.)

### 6.9.2 [Derivation] Early stopping behaves like L2

Take the quadratic loss of §6.5.2, start from $\mathbf w_0=\mathbf 0$, run GD with rate $\eta$. In the eigenbasis each component evolves independently (Week 4, §4.1):
$$(Q^\top\mathbf w_t)_i=\big[1-(1-\eta\lambda_i)^t\big](Q^\top\mathbf w^*)_i.$$
Compare L2: $(Q^\top\tilde{\mathbf w})_i=\frac{\lambda_i}{\lambda_i+\alpha}(Q^\top\mathbf w^*)_i=\big[1-\frac{\alpha}{\lambda_i+\alpha}\big](Q^\top\mathbf w^*)_i$.

They match when $(1-\eta\lambda_i)^t=\frac{\alpha}{\lambda_i+\alpha}$. Take logs and use $\ln(1+x)\approx x$ for small $\eta\lambda_i$ and small $\lambda_i/\alpha$: $-t\eta\lambda_i\approx-\lambda_i/\alpha$, so
$$\boxed{\alpha\approx\frac{1}{\eta\,t}}$$
**Stopping after $t$ steps ≈ L2 with strength $1/(\eta t)$.** Stop earlier ⇒ stronger regularization.

**[Ex]** $\eta=0.01$, $t=1000\Rightarrow\alpha\approx0.1$. Compare the kept fraction per direction:

| $\lambda_i$ | early stopping $1-(1-\eta\lambda)^t$ | L2 $\frac{\lambda}{\lambda+0.1}$ |
|---|---|---|
| 10 (steep) | 1.000 | 0.990 |
| 0.05 (flat) | 0.394 | 0.333 |

Same pattern: steep directions are learned fully, flat directions are held back because GD has not had time to travel along them.

<div class="fig" role="img" aria-label="Early stopping">
<svg viewBox="0 0 700 206" width="700" style="font-family:var(--font)" aria-hidden="true">
<rect x="196" y="30" width="112.5" height="140" rx="0" style="fill:var(--red);stroke:none;stroke-width:1.2;opacity:0.28"/>
<line x1="46" y1="170" x2="346" y2="170" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="106.4" x2="346" y2="106.4" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="42.7" x2="346" y2="42.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="64.8" y1="30" x2="64.8" y2="170" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="102.3" y1="30" x2="102.3" y2="170" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="139.8" y1="30" x2="139.8" y2="170" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="177.3" y1="30" x2="177.3" y2="170" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="214.8" y1="30" x2="214.8" y2="170" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="252.3" y1="30" x2="252.3" y2="170" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="289.8" y1="30" x2="289.8" y2="170" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="327.3" y1="30" x2="327.3" y2="170" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="30" x2="46" y2="170" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="46" y1="170" x2="346" y2="170" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="64.8" y="183" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">1</text>
<text x="102.3" y="183" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">2</text>
<text x="139.8" y="183" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">3</text>
<text x="177.3" y="183" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">4</text>
<text x="214.8" y="183" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">5</text>
<text x="252.3" y="183" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">6</text>
<text x="289.8" y="183" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">7</text>
<text x="327.3" y="183" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">8</text>
<text x="40" y="173.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0.00</text>
<text x="40" y="109.9" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0.25</text>
<text x="40" y="46.2" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0.50</text>
<text x="196" y="196" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">epoch</text>
<text x="12" y="100" text-anchor="middle" transform="rotate(-90 12 100)" style="fill:var(--muted);font-size:10.5px;font-weight:400">error</text>
<text x="196" y="16" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">validation error and patience p = 3</text>
<text x="252.3" y="43" text-anchor="middle" style="fill:var(--red-ink);font-size:10px;font-weight:700">no new best for 3 epochs</text>
<polyline points="64.8,55.5 102.3,86 139.8,106.4 177.3,121.6 214.8,134.4 252.3,144.5 289.8,152.2 327.3,157.3" fill="none" style="stroke:var(--green-ink);stroke-width:2;stroke-linejoin:round;stroke-linecap:round;stroke-dasharray:5 3"/>
<polyline points="64.8,42.7 102.3,63.1 139.8,73.3 177.3,75.8 214.8,70.7 252.3,73.3 289.8,68.2 327.3,65.6" fill="none" style="stroke:var(--fg);stroke-width:2.6;stroke-linejoin:round;stroke-linecap:round"/>
<circle cx="64.8" cy="42.7" r="3.6" style="fill:var(--surface);stroke:var(--fg);stroke-width:1.6"/>
<circle cx="102.3" cy="63.1" r="3.6" style="fill:var(--surface);stroke:var(--fg);stroke-width:1.6"/>
<circle cx="139.8" cy="73.3" r="3.6" style="fill:var(--surface);stroke:var(--fg);stroke-width:1.6"/>
<circle cx="177.3" cy="75.8" r="6" style="fill:var(--green);stroke:var(--green-ink);stroke-width:2.2"/>
<circle cx="214.8" cy="70.7" r="3.6" style="fill:var(--surface);stroke:var(--fg);stroke-width:1.6"/>
<circle cx="252.3" cy="73.3" r="3.6" style="fill:var(--surface);stroke:var(--fg);stroke-width:1.6"/>
<circle cx="289.8" cy="68.2" r="3.6" style="fill:var(--surface);stroke:var(--fg);stroke-width:1.6"/>
<circle cx="327.3" cy="65.6" r="3.6" style="fill:var(--surface);stroke:var(--fg);stroke-width:1.6"/>
<text x="177.3" y="101.8" text-anchor="middle" style="fill:var(--green-ink);font-size:10.5px;font-weight:700">best 0.37: return these weights</text>
<text x="289.8" y="59.2" text-anchor="middle" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">stop</text>
<text x="109.8" y="40.7" text-anchor="start" style="fill:var(--fg);font-size:10.5px;font-weight:700">validation</text>
<text x="267.3" y="162.4" text-anchor="middle" style="fill:var(--green-ink);font-size:10px;font-weight:700">training (illustrative)</text>
<circle r="4" style="fill:var(--fg)"><animateMotion dur="6s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.8;1" path="M64.8,42.7 L102.3,63.1 L139.8,73.3 L177.3,75.8 L214.8,70.7 L252.3,73.3 L289.8,68.2 L327.3,65.6"/></circle>
<line x1="440" y1="170" x2="680" y2="170" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="440" y1="103.3" x2="680" y2="103.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="440" y1="36.7" x2="680" y2="36.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="440" y1="30" x2="440" y2="170" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="512.7" y1="30" x2="512.7" y2="170" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="585.4" y1="30" x2="585.4" y2="170" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="658.1" y1="30" x2="658.1" y2="170" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="440" y1="30" x2="440" y2="170" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="440" y1="170" x2="680" y2="170" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="440" y="183" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">0.01</text>
<text x="512.7" y="183" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">0.1</text>
<text x="585.4" y="183" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">1</text>
<text x="658.1" y="183" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">10</text>
<text x="434" y="173.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="434" y="106.8" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0.5</text>
<text x="434" y="40.2" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">1</text>
<text x="560" y="196" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">curvature λᵢ</text>
<text x="406" y="100" text-anchor="middle" transform="rotate(-90 406 100)" style="fill:var(--muted);font-size:10.5px;font-weight:400">fraction learned</text>
<text x="560" y="16" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">early stopping ≈ L2 with α = 1/(ηt)</text>
<polyline points="440,157.3 441.2,156.8 442.4,156.4 443.6,155.9 444.8,155.3 446,154.8 447.2,154.3 448.4,153.7 449.6,153.1 450.8,152.5 452,151.9 453.2,151.2 454.4,150.5 455.6,149.8 456.8,149.1 458,148.4 459.2,147.6 460.4,146.8 461.6,146 462.8,145.2 464,144.3 465.2,143.4 466.4,142.5 467.6,141.6 468.8,140.6 470,139.6 471.2,138.6 472.4,137.5 473.6,136.4 474.8,135.3 476,134.2 477.2,133 478.4,131.8 479.6,130.6 480.8,129.3 482,128 483.2,126.7 484.4,125.3 485.6,123.9 486.8,122.5 488,121.1 489.2,119.6 490.4,118.1 491.6,116.5 492.8,114.9 494,113.4 495.2,111.7 496.4,110.1 497.6,108.4 498.8,106.7 500,105 501.2,103.2 502.4,101.4 503.6,99.7 504.8,97.9 506,96 507.2,94.2 508.4,92.4 509.6,90.5 510.8,88.7 512,86.8 513.2,84.9 514.4,83.1 515.6,81.2 516.8,79.3 518,77.5 519.2,75.7 520.4,73.9 521.6,72.1 522.8,70.3 524,68.5 525.2,66.8 526.4,65.1 527.6,63.5 528.8,61.9 530,60.3 531.2,58.8 532.4,57.3 533.6,55.8 534.8,54.4 536,53.1 537.2,51.8 538.4,50.6 539.6,49.4 540.8,48.3 542,47.3 543.2,46.3 544.4,45.3 545.6,44.5 546.8,43.7 548,42.9 549.2,42.2 550.4,41.6 551.6,41 552.8,40.4 554,39.9 555.2,39.5 556.4,39.1 557.6,38.8 558.8,38.4 560,38.2 561.2,37.9 562.4,37.7 563.6,37.5 564.8,37.4 566,37.3 567.2,37.1 568.4,37 569.6,37 570.8,36.9 572,36.9 573.2,36.8 574.4,36.8 575.6,36.8 576.8,36.7 578,36.7 579.2,36.7 580.4,36.7 581.6,36.7 582.8,36.7 584,36.7 585.2,36.7 586.4,36.7 587.6,36.7 588.8,36.7 590,36.7 591.2,36.7 592.4,36.7 593.6,36.7 594.8,36.7 596,36.7 597.2,36.7 598.4,36.7 599.6,36.7 600.8,36.7 602,36.7 603.2,36.7 604.4,36.7 605.6,36.7 606.8,36.7 608,36.7 609.2,36.7 610.4,36.7 611.6,36.7 612.8,36.7 614,36.7 615.2,36.7 616.4,36.7 617.6,36.7 618.8,36.7 620,36.7 621.2,36.7 622.4,36.7 623.6,36.7 624.8,36.7 626,36.7 627.2,36.7 628.4,36.7 629.6,36.7 630.8,36.7 632,36.7 633.2,36.7 634.4,36.7 635.6,36.7 636.8,36.7 638,36.7 639.2,36.7 640.4,36.7 641.6,36.7 642.8,36.7 644,36.7 645.2,36.7 646.4,36.7 647.6,36.7 648.8,36.7 650,36.7 651.2,36.7 652.4,36.7 653.6,36.7 654.8,36.7 656,36.7 657.2,36.7 658.4,36.7 659.6,36.7 660.8,36.7 662,36.7 663.2,36.7 664.4,36.7 665.6,36.7 666.8,36.7 668,36.7 669.2,36.7 670.4,36.7 671.6,36.7 672.8,36.7 674,36.7 675.2,36.7 676.4,36.7 677.6,36.7 678.8,36.7 680,36.7" fill="none" style="stroke:var(--fg);stroke-width:2.6;stroke-linejoin:round;stroke-linecap:round"/>
<polyline points="440,157.9 441.2,157.5 442.4,157 443.6,156.6 444.8,156.1 446,155.6 447.2,155.1 448.4,154.6 449.6,154.1 450.8,153.5 452,153 453.2,152.4 454.4,151.8 455.6,151.2 456.8,150.6 458,150 459.2,149.3 460.4,148.6 461.6,147.9 462.8,147.2 464,146.5 465.2,145.8 466.4,145 467.6,144.2 468.8,143.4 470,142.6 471.2,141.8 472.4,140.9 473.6,140 474.8,139.1 476,138.2 477.2,137.3 478.4,136.4 479.6,135.4 480.8,134.4 482,133.4 483.2,132.4 484.4,131.4 485.6,130.3 486.8,129.2 488,128.2 489.2,127.1 490.4,125.9 491.6,124.8 492.8,123.7 494,122.5 495.2,121.4 496.4,120.2 497.6,119 498.8,117.8 500,116.6 501.2,115.3 502.4,114.1 503.6,112.9 504.8,111.6 506,110.4 507.2,109.1 508.4,107.9 509.6,106.6 510.8,105.3 512,104.1 513.2,102.8 514.4,101.5 515.6,100.3 516.8,99 518,97.8 519.2,96.5 520.4,95.2 521.6,94 522.8,92.8 524,91.5 525.2,90.3 526.4,89.1 527.6,87.9 528.8,86.7 530,85.5 531.2,84.3 532.4,83.2 533.6,82 534.8,80.9 536,79.8 537.2,78.7 538.4,77.6 539.6,76.5 540.8,75.5 542,74.4 543.2,73.4 544.4,72.4 545.6,71.4 546.8,70.5 548,69.5 549.2,68.6 550.4,67.7 551.6,66.8 552.8,65.9 554,65 555.2,64.2 556.4,63.4 557.6,62.6 558.8,61.8 560,61 561.2,60.3 562.4,59.6 563.6,58.8 564.8,58.1 566,57.5 567.2,56.8 568.4,56.2 569.6,55.5 570.8,54.9 572,54.4 573.2,53.8 574.4,53.2 575.6,52.7 576.8,52.1 578,51.6 579.2,51.1 580.4,50.7 581.6,50.2 582.8,49.7 584,49.3 585.2,48.9 586.4,48.4 587.6,48 588.8,47.7 590,47.3 591.2,46.9 592.4,46.6 593.6,46.2 594.8,45.9 596,45.6 597.2,45.3 598.4,45 599.6,44.7 600.8,44.4 602,44.1 603.2,43.8 604.4,43.6 605.6,43.3 606.8,43.1 608,42.9 609.2,42.7 610.4,42.4 611.6,42.2 612.8,42 614,41.8 615.2,41.7 616.4,41.5 617.6,41.3 618.8,41.1 620,41 621.2,40.8 622.4,40.7 623.6,40.5 624.8,40.4 626,40.3 627.2,40.1 628.4,40 629.6,39.9 630.8,39.8 632,39.6 633.2,39.5 634.4,39.4 635.6,39.3 636.8,39.2 638,39.1 639.2,39.1 640.4,39 641.6,38.9 642.8,38.8 644,38.7 645.2,38.6 646.4,38.6 647.6,38.5 648.8,38.4 650,38.4 651.2,38.3 652.4,38.2 653.6,38.2 654.8,38.1 656,38.1 657.2,38 658.4,38 659.6,37.9 660.8,37.9 662,37.8 663.2,37.8 664.4,37.8 665.6,37.7 666.8,37.7 668,37.6 669.2,37.6 670.4,37.6 671.6,37.5 672.8,37.5 674,37.5 675.2,37.4 676.4,37.4 677.6,37.4 678.8,37.4 680,37.3" fill="none" style="stroke:var(--blue-ink);stroke-width:2.2;stroke-linejoin:round;stroke-linecap:round;stroke-dasharray:6 4"/>
<text x="678" y="103.3" text-anchor="end" style="fill:var(--fg);font-size:10px;font-weight:700">early stop</text>
<text x="678" y="115.3" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">η = 0.01, t = 1000</text>
<text x="678" y="143.3" text-anchor="end" style="fill:var(--blue-ink);font-size:10px;font-weight:700">L2 (α = 0.1)</text>
<circle cx="490.8" cy="117.5" r="4" style="fill:var(--surface);stroke:var(--fg);stroke-width:1.8"/>
<circle cx="490.8" cy="125.6" r="4" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.8"/>
<text x="498.8" y="136" text-anchor="start" style="fill:var(--muted);font-size:10px;font-weight:400">0.394 vs 0.333 at λ = 0.05</text>
</svg>
<p class="fig-cap">Left: the worked patience example. Training stops after epoch 7 and returns the epoch-4 weights. Right: stopping gradient descent after t steps learns steep directions fully and holds flat ones back, just like L2 with α ≈ 1/(ηt).</p>
</div>

---

## 6.10 Ensemble methods

### 6.10.1 Idea

Train several models and combine them (average for regression, vote/average probabilities for classification). Ways to get different models: **bagging** (each model trained on a bootstrap sample, i.e. $m$ examples drawn **with replacement**), different architectures, hyperparameters, features or random initialisations.

### 6.10.2 [Derivation] When averaging helps

Model $i$ has error $\varepsilon_i$ at a test point with $\mathbb E[\varepsilon_i^2]=V$ and $\mathbb E[\varepsilon_i\varepsilon_j]=C$ ($i\ne j$). The ensemble's error is $\frac1k\sum_i\varepsilon_i$:
$$\mathrm{mse}_{\text{ens}}=\mathbb E\Big[\Big(\frac1k\sum_i\varepsilon_i\Big)^2\Big]=\frac1{k^2}\Big[\underbrace{kV}_{i=j\text{ terms}}+\underbrace{k(k-1)C}_{i\ne j\text{ terms}}\Big]=\boxed{\frac Vk+\frac{k-1}{k}C}$$

| Errors are | $C$ | $\mathrm{mse}_{\text{ens}}$ | Verdict |
|---|---|---|---|
| perfectly correlated | $V$ | $V$ | no gain at all |
| independent | 0 | $V/k$ | error falls like $1/k$ |
| anti-correlated | $<0$ | below $V/k$ | best case |

**[Ex]** $k=5$, $V=1$: $C=0\Rightarrow0.2$; $C=0.5\Rightarrow0.1+0.4=0.6$; $C=1\Rightarrow1$.

**[Exam] Quiz 2** ($V=12$).
- $k=2$, fixed $V$: which $C\in[-V,V]$ minimises the mse? $\mathrm{mse}=6+\frac C2$, increasing in $C$, so **$C=-V$**, giving $6-6=0$ (the two errors cancel exactly).
- $k\to\infty$ with $C=C_0>0$: $\frac Vk\to0$ and $\frac{k-1}{k}\to1$, so $\mathrm{mse}\to\mathbf{C_0}$. Correlated errors are a floor that no number of models can break.

<div class="fig" role="img" aria-label="Ensemble error">
<svg viewBox="0 0 700 200" width="700" style="font-family:var(--font)" aria-hidden="true">
<line x1="46" y1="168" x2="306" y2="168" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="101.3" x2="306" y2="101.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="34.7" x2="306" y2="34.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="28" x2="46" y2="168" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="100.7" y1="28" x2="100.7" y2="168" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="169.2" y1="28" x2="169.2" y2="168" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="237.6" y1="28" x2="237.6" y2="168" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="306" y1="28" x2="306" y2="168" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="28" x2="46" y2="168" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="46" y1="168" x2="306" y2="168" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="46" y="181" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">1</text>
<text x="100.7" y="181" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">5</text>
<text x="169.2" y="181" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">10</text>
<text x="237.6" y="181" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">15</text>
<text x="306" y="181" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">20</text>
<text x="40" y="171.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="40" y="104.8" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0.5</text>
<text x="40" y="38.2" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">1</text>
<text x="176" y="194" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">number of models k</text>
<text x="12" y="98" text-anchor="middle" transform="rotate(-90 12 98)" style="fill:var(--muted);font-size:10.5px;font-weight:400">ensemble mse</text>
<text x="176" y="14" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">mse = V/k + (k − 1)C/k   (V = 1)</text>
<polyline points="46,34.7 48.2,52.9 50.3,66.7 52.5,77.6 54.7,86.4 56.8,93.6 59,99.6 61.2,104.8 63.3,109.2 65.5,113 67.7,116.4 69.8,119.4 72,122 74.2,124.4 76.3,126.5 78.5,128.5 80.7,130.3 82.8,131.9 85,133.4 87.2,134.7 89.3,136 91.5,137.2 93.7,138.3 95.8,139.3 98,140.2 100.2,141.1 102.3,141.9 104.5,142.7 106.7,143.5 108.8,144.2 111,144.8 113.2,145.4 115.3,146 117.5,146.6 119.7,147.1 121.8,147.6 124,148.1 126.2,148.6 128.3,149 130.5,149.4 132.7,149.8 134.8,150.2 137,150.6 139.2,150.9 141.3,151.3 143.5,151.6 145.7,151.9 147.8,152.2 150,152.5 152.2,152.8 154.3,153 156.5,153.3 158.7,153.6 160.8,153.8 163,154 165.2,154.3 167.3,154.5 169.5,154.7 171.7,154.9 173.8,155.1 176,155.3 178.2,155.5 180.3,155.7 182.5,155.9 184.7,156 186.8,156.2 189,156.4 191.2,156.5 193.3,156.7 195.5,156.8 197.7,157 199.8,157.1 202,157.2 204.2,157.4 206.3,157.5 208.5,157.6 210.7,157.8 212.8,157.9 215,158 217.2,158.1 219.3,158.2 221.5,158.4 223.7,158.5 225.8,158.6 228,158.7 230.2,158.8 232.3,158.9 234.5,159 236.7,159.1 238.8,159.2 241,159.3 243.2,159.3 245.3,159.4 247.5,159.5 249.7,159.6 251.8,159.7 254,159.8 256.2,159.8 258.3,159.9 260.5,160 262.7,160.1 264.8,160.2 267,160.2 269.2,160.3 271.3,160.4 273.5,160.4 275.7,160.5 277.8,160.6 280,160.6 282.2,160.7 284.3,160.8 286.5,160.8 288.7,160.9 290.8,160.9 293,161 295.2,161.1 297.3,161.1 299.5,161.2 301.7,161.2 303.8,161.3 306,161.3" fill="none" style="stroke:var(--green-ink);stroke-width:2.4;stroke-linejoin:round;stroke-linecap:round"/>
<text x="312" y="165.3" text-anchor="start" style="fill:var(--green-ink);font-size:10.5px;font-weight:700">C = 0</text>
<polyline points="46,34.7 48.2,48.3 50.3,58.7 52.5,66.9 54.7,73.4 56.8,78.9 59,83.4 61.2,87.2 63.3,90.5 65.5,93.4 67.7,96 69.8,98.2 72,100.2 74.2,102 76.3,103.6 78.5,105 80.7,106.4 82.8,107.6 85,108.7 87.2,109.7 89.3,110.7 91.5,111.5 93.7,112.4 95.8,113.1 98,113.8 100.2,114.5 102.3,115.1 104.5,115.7 106.7,116.3 108.8,116.8 111,117.3 113.2,117.7 115.3,118.2 117.5,118.6 119.7,119 121.8,119.4 124,119.7 126.2,120.1 128.3,120.4 130.5,120.7 132.7,121 134.8,121.3 137,121.6 139.2,121.9 141.3,122.1 143.5,122.4 145.7,122.6 147.8,122.8 150,123 152.2,123.2 154.3,123.5 156.5,123.6 158.7,123.8 160.8,124 163,124.2 165.2,124.4 167.3,124.5 169.5,124.7 171.7,124.8 173.8,125 176,125.1 178.2,125.3 180.3,125.4 182.5,125.6 184.7,125.7 186.8,125.8 189,125.9 191.2,126.1 193.3,126.2 195.5,126.3 197.7,126.4 199.8,126.5 202,126.6 204.2,126.7 206.3,126.8 208.5,126.9 210.7,127 212.8,127.1 215,127.2 217.2,127.3 219.3,127.3 221.5,127.4 223.7,127.5 225.8,127.6 228,127.7 230.2,127.8 232.3,127.8 234.5,127.9 236.7,128 238.8,128 241,128.1 243.2,128.2 245.3,128.2 247.5,128.3 249.7,128.4 251.8,128.4 254,128.5 256.2,128.6 258.3,128.6 260.5,128.7 262.7,128.7 264.8,128.8 267,128.8 269.2,128.9 271.3,128.9 273.5,129 275.7,129 277.8,129.1 280,129.1 282.2,129.2 284.3,129.2 286.5,129.3 288.7,129.3 290.8,129.4 293,129.4 295.2,129.5 297.3,129.5 299.5,129.5 301.7,129.6 303.8,129.6 306,129.7" fill="none" style="stroke:var(--blue-ink);stroke-width:2.4;stroke-linejoin:round;stroke-linecap:round"/>
<text x="312" y="133.7" text-anchor="start" style="fill:var(--blue-ink);font-size:10.5px;font-weight:700">C = 0.25</text>
<polyline points="46,34.7 48.2,43.8 50.3,50.7 52.5,56.1 54.7,60.5 56.8,64.1 59,67.1 61.2,69.7 63.3,71.9 65.5,73.8 67.7,75.5 69.8,77 72,78.3 74.2,79.5 76.3,80.6 78.5,81.6 80.7,82.5 82.8,83.3 85,84 87.2,84.7 89.3,85.3 91.5,85.9 93.7,86.5 95.8,87 98,87.4 100.2,87.9 102.3,88.3 104.5,88.7 106.7,89.1 108.8,89.4 111,89.7 113.2,90 115.3,90.3 117.5,90.6 119.7,90.9 121.8,91.1 124,91.4 126.2,91.6 128.3,91.8 130.5,92 132.7,92.2 134.8,92.4 137,92.6 139.2,92.8 141.3,93 143.5,93.1 145.7,93.3 147.8,93.4 150,93.6 152.2,93.7 154.3,93.9 156.5,94 158.7,94.1 160.8,94.2 163,94.4 165.2,94.5 167.3,94.6 169.5,94.7 171.7,94.8 173.8,94.9 176,95 178.2,95.1 180.3,95.2 182.5,95.3 184.7,95.3 186.8,95.4 189,95.5 191.2,95.6 193.3,95.7 195.5,95.7 197.7,95.8 199.8,95.9 202,96 204.2,96 206.3,96.1 208.5,96.2 210.7,96.2 212.8,96.3 215,96.3 217.2,96.4 219.3,96.5 221.5,96.5 223.7,96.6 225.8,96.6 228,96.7 230.2,96.7 232.3,96.8 234.5,96.8 236.7,96.9 238.8,96.9 241,97 243.2,97 245.3,97.1 247.5,97.1 249.7,97.1 251.8,97.2 254,97.2 256.2,97.3 258.3,97.3 260.5,97.3 262.7,97.4 264.8,97.4 267,97.4 269.2,97.5 271.3,97.5 273.5,97.6 275.7,97.6 277.8,97.6 280,97.7 282.2,97.7 284.3,97.7 286.5,97.7 288.7,97.8 290.8,97.8 293,97.8 295.2,97.9 297.3,97.9 299.5,97.9 301.7,97.9 303.8,98 306,98" fill="none" style="stroke:var(--yellow-ink);stroke-width:2.4;stroke-linejoin:round;stroke-linecap:round"/>
<text x="312" y="102" text-anchor="start" style="fill:var(--yellow-ink);font-size:10.5px;font-weight:700">C = 0.5</text>
<polyline points="46,34.7 48.2,34.7 50.3,34.7 52.5,34.7 54.7,34.7 56.8,34.7 59,34.7 61.2,34.7 63.3,34.7 65.5,34.7 67.7,34.7 69.8,34.7 72,34.7 74.2,34.7 76.3,34.7 78.5,34.7 80.7,34.7 82.8,34.7 85,34.7 87.2,34.7 89.3,34.7 91.5,34.7 93.7,34.7 95.8,34.7 98,34.7 100.2,34.7 102.3,34.7 104.5,34.7 106.7,34.7 108.8,34.7 111,34.7 113.2,34.7 115.3,34.7 117.5,34.7 119.7,34.7 121.8,34.7 124,34.7 126.2,34.7 128.3,34.7 130.5,34.7 132.7,34.7 134.8,34.7 137,34.7 139.2,34.7 141.3,34.7 143.5,34.7 145.7,34.7 147.8,34.7 150,34.7 152.2,34.7 154.3,34.7 156.5,34.7 158.7,34.7 160.8,34.7 163,34.7 165.2,34.7 167.3,34.7 169.5,34.7 171.7,34.7 173.8,34.7 176,34.7 178.2,34.7 180.3,34.7 182.5,34.7 184.7,34.7 186.8,34.7 189,34.7 191.2,34.7 193.3,34.7 195.5,34.7 197.7,34.7 199.8,34.7 202,34.7 204.2,34.7 206.3,34.7 208.5,34.7 210.7,34.7 212.8,34.7 215,34.7 217.2,34.7 219.3,34.7 221.5,34.7 223.7,34.7 225.8,34.7 228,34.7 230.2,34.7 232.3,34.7 234.5,34.7 236.7,34.7 238.8,34.7 241,34.7 243.2,34.7 245.3,34.7 247.5,34.7 249.7,34.7 251.8,34.7 254,34.7 256.2,34.7 258.3,34.7 260.5,34.7 262.7,34.7 264.8,34.7 267,34.7 269.2,34.7 271.3,34.7 273.5,34.7 275.7,34.7 277.8,34.7 280,34.7 282.2,34.7 284.3,34.7 286.5,34.7 288.7,34.7 290.8,34.7 293,34.7 295.2,34.7 297.3,34.7 299.5,34.7 301.7,34.7 303.8,34.7 306,34.7" fill="none" style="stroke:var(--red-ink);stroke-width:2.4;stroke-linejoin:round;stroke-linecap:round"/>
<text x="312" y="38.7" text-anchor="start" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">C = 1</text>
<text x="155.5" y="149" text-anchor="start" style="fill:var(--green-ink);font-size:10px;font-weight:400">independent errors: 1/k</text>
<text x="51.5" y="27.7" text-anchor="start" style="fill:var(--red-ink);font-size:10px;font-weight:400">perfectly correlated: no gain</text>
<line x1="420" y1="168" x2="670" y2="168" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="420" y1="100.8" x2="670" y2="100.8" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="420" y1="33.6" x2="670" y2="33.6" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="420" y1="28" x2="420" y2="168" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="482.5" y1="28" x2="482.5" y2="168" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="545" y1="28" x2="545" y2="168" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="607.5" y1="28" x2="607.5" y2="168" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="670" y1="28" x2="670" y2="168" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="420" y1="28" x2="420" y2="168" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="420" y1="168" x2="670" y2="168" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="420" y="181" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">-12</text>
<text x="482.5" y="181" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">-6</text>
<text x="545" y="181" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="607.5" y="181" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">6</text>
<text x="670" y="181" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">12</text>
<text x="414" y="171.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="414" y="104.3" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">6</text>
<text x="414" y="37.1" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">12</text>
<text x="545" y="194" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">error covariance C  (V = 12)</text>
<text x="386" y="98" text-anchor="middle" transform="rotate(-90 386 98)" style="fill:var(--muted);font-size:10.5px;font-weight:400">mse</text>
<text x="545" y="14" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">which C is best?</text>
<polyline points="420,168 424.2,165.8 428.3,163.5 432.5,161.3 436.7,159 440.8,156.8 445,154.6 449.2,152.3 453.3,150.1 457.5,147.8 461.7,145.6 465.8,143.4 470,141.1 474.2,138.9 478.3,136.6 482.5,134.4 486.7,132.2 490.8,129.9 495,127.7 499.2,125.4 503.3,123.2 507.5,121 511.7,118.7 515.8,116.5 520,114.2 524.2,112 528.3,109.8 532.5,107.5 536.7,105.3 540.8,103 545,100.8 549.2,98.6 553.3,96.3 557.5,94.1 561.7,91.8 565.8,89.6 570,87.4 574.2,85.1 578.3,82.9 582.5,80.6 586.7,78.4 590.8,76.2 595,73.9 599.2,71.7 603.3,69.4 607.5,67.2 611.7,65 615.8,62.7 620,60.5 624.2,58.2 628.3,56 632.5,53.8 636.7,51.5 640.8,49.3 645,47 649.2,44.8 653.3,42.6 657.5,40.3 661.7,38.1 665.8,35.8 670,33.6" fill="none" style="stroke:var(--blue-ink);stroke-width:2.4;stroke-linejoin:round;stroke-linecap:round"/>
<text x="575.4" y="77.8" text-anchor="end" style="paint-order:stroke;stroke:var(--surface,#fff);stroke-width:3px;stroke-linejoin:round; fill:var(--blue-ink);font-size:10.5px;font-weight:700">k = 2</text>
<polyline points="503.3,168 506.1,165.8 508.9,163.5 511.7,161.3 514.4,159 517.2,156.8 520,154.6 522.8,152.3 525.6,150.1 528.3,147.8 531.1,145.6 533.9,143.4 536.7,141.1 539.4,138.9 542.2,136.6 545,134.4 547.8,132.2 550.6,129.9 553.3,127.7 556.1,125.4 558.9,123.2 561.7,121 564.4,118.7 567.2,116.5 570,114.2 572.8,112 575.6,109.8 578.3,107.5 581.1,105.3 583.9,103 586.7,100.8 589.4,98.6 592.2,96.3 595,94.1 597.8,91.8 600.6,89.6 603.3,87.4 606.1,85.1 608.9,82.9 611.7,80.6 614.4,78.4 617.2,76.2 620,73.9 622.8,71.7 625.6,69.4 628.3,67.2 631.1,65 633.9,62.7 636.7,60.5 639.4,58.2 642.2,56 645,53.8 647.8,51.5 650.6,49.3 653.3,47 656.1,44.8 658.9,42.6 661.7,40.3 664.4,38.1 667.2,35.8 670,33.6" fill="none" style="stroke:var(--yellow-ink);stroke-width:2.4;stroke-linejoin:round;stroke-linecap:round"/>
<text x="568" y="108" text-anchor="end" style="paint-order:stroke;stroke:var(--surface,#fff);stroke-width:3px;stroke-linejoin:round; fill:var(--yellow-ink);font-size:10.5px;font-weight:700">k = 4</text>
<polyline points="531.1,168 533.4,165.8 535.7,163.5 538.1,161.3 540.4,159 542.7,156.8 545,154.6 547.3,152.3 549.6,150.1 551.9,147.8 554.3,145.6 556.6,143.4 558.9,141.1 561.2,138.9 563.5,136.6 565.8,134.4 568.1,132.2 570.5,129.9 572.8,127.7 575.1,125.4 577.4,123.2 579.7,121 582,118.7 584.4,116.5 586.7,114.2 589,112 591.3,109.8 593.6,107.5 595.9,105.3 598.2,103 600.6,100.8 602.9,98.6 605.2,96.3 607.5,94.1 609.8,91.8 612.1,89.6 614.4,87.4 616.8,85.1 619.1,82.9 621.4,80.6 623.7,78.4 626,76.2 628.3,73.9 630.6,71.7 633,69.4 635.3,67.2 637.6,65 639.9,62.7 642.2,60.5 644.5,58.2 646.9,56 649.2,53.8 651.5,51.5 653.8,49.3 656.1,47 658.4,44.8 660.7,42.6 663.1,40.3 665.4,38.1 667.7,35.8 670,33.6" fill="none" style="stroke:var(--red-ink);stroke-width:2.4;stroke-linejoin:round;stroke-linecap:round"/>
<text x="566" y="128" text-anchor="end" style="paint-order:stroke;stroke:var(--surface,#fff);stroke-width:3px;stroke-linejoin:round; fill:var(--red-ink);font-size:10.5px;font-weight:700">k = 10</text>
<polyline points="545,168 548.1,164.6 551.3,161.3 554.4,157.9 557.5,154.6 560.6,151.2 563.8,147.8 566.9,144.5 570,141.1 573.1,137.8 576.3,134.4 579.4,131 582.5,127.7 585.6,124.3 588.8,121 591.9,117.6 595,114.2 598.1,110.9 601.3,107.5 604.4,104.2 607.5,100.8 610.6,97.4 613.8,94.1 616.9,90.7 620,87.4 623.1,84 626.3,80.6 629.4,77.3 632.5,73.9 635.6,70.6 638.8,67.2 641.9,63.8 645,60.5 648.1,57.1 651.3,53.8 654.4,50.4 657.5,47 660.6,43.7 663.8,40.3 666.9,37 670,33.6" fill="none" style="stroke:var(--green-ink);stroke-width:2.4;stroke-linejoin:round;stroke-linecap:round;stroke-dasharray:6 4"/>
<text x="667.9" y="141.1" text-anchor="end" style="fill:var(--green-ink);font-size:10.5px;font-weight:700">k → ∞: mse = C</text>
<circle cx="420" cy="168" r="4.5" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:2"/>
<text x="428" y="156" text-anchor="start" style="paint-order:stroke;stroke:var(--surface,#fff);stroke-width:3px;stroke-linejoin:round; fill:var(--blue-ink);font-size:10px;font-weight:700">errors cancel: 0</text>
</svg>
<p class="fig-cap">Left: averaging helps only as far as the errors are uncorrelated; correlation C is a floor. Right: for the Quiz-2 values (V = 12) the best case is C = −V with two models, and with many models the mse tends to C.</p>
</div>

### 6.10.3 Bagging: where the different models come from

Bagging (*bootstrap aggregating*) trains model $k$ on a **bootstrap sample**: $m$ examples drawn **with replacement** from the $m$ training examples. The models differ because they see different data.

<div class="fig" role="img" aria-label="A bootstrap sample and the probability that an example is left out">
<svg viewBox="0 0 700 250" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="160" y="26" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">one bootstrap sample (m = 10)</text>
<rect x="30" y="46" width="22" height="22" rx="4" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="41" y="61" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="32" y="80" width="18" height="18" rx="3" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1"/>
<rect x="56" y="46" width="22" height="22" rx="4" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="67" y="61" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">2</text>
<text x="67" y="94" text-anchor="middle" style="fill:var(--red-ink);font-size:13px;font-weight:700">–</text>
<rect x="82" y="46" width="22" height="22" rx="4" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="93" y="61" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">3</text>
<text x="93" y="94" text-anchor="middle" style="fill:var(--red-ink);font-size:13px;font-weight:700">–</text>
<rect x="108" y="46" width="22" height="22" rx="4" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="119" y="61" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">4</text>
<text x="119" y="94" text-anchor="middle" style="fill:var(--red-ink);font-size:13px;font-weight:700">–</text>
<rect x="134" y="46" width="22" height="22" rx="4" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="145" y="61" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">5</text>
<rect x="136" y="80" width="18" height="18" rx="3" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1"/>
<rect x="160" y="46" width="22" height="22" rx="4" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="171" y="61" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">6</text>
<rect x="162" y="80" width="18" height="18" rx="3" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1"/>
<rect x="186" y="46" width="22" height="22" rx="4" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="197" y="61" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">7</text>
<rect x="188" y="80" width="18" height="18" rx="3" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1"/>
<rect x="212" y="46" width="22" height="22" rx="4" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="223" y="61" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">8</text>
<rect x="214" y="80" width="18" height="18" rx="3" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1"/>
<rect x="238" y="46" width="22" height="22" rx="4" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="249" y="61" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">9</text>
<rect x="240" y="80" width="18" height="18" rx="3" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1"/>
<rect x="264" y="46" width="22" height="22" rx="4" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="275" y="61" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">10</text>
<rect x="266" y="80" width="18" height="18" rx="3" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1"/>
<rect x="266" y="102" width="18" height="18" rx="3" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1"/>
<rect x="266" y="124" width="18" height="18" rx="3" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1"/>
<rect x="266" y="146" width="18" height="18" rx="3" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1"/>
<text x="160" y="170" text-anchor="middle" style="fill:var(--red-ink);font-size:11px;font-weight:600">left out: 3 of 10 examples</text>
<text x="160" y="186" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:600">drawn twice or more: 1</text>
<text x="525" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">P(example never drawn) = (1 − 1/m)ᵐ</text>
<line x1="380" y1="200" x2="670" y2="200" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="380" y1="146.7" x2="670" y2="146.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="380" y1="101.9" x2="670" y2="101.9" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="380" y1="40" x2="670" y2="40" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="380" y1="40" x2="380" y2="200" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="433.3" y1="40" x2="433.3" y2="200" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="492.4" y1="40" x2="492.4" y2="200" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="551.6" y1="40" x2="551.6" y2="200" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="610.8" y1="40" x2="610.8" y2="200" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="670" y1="40" x2="670" y2="200" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="380" y1="200" x2="670" y2="200" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="380" y1="40" x2="380" y2="200" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="380" y="215" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="433.3" y="215" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">10</text>
<text x="492.4" y="215" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">20</text>
<text x="551.6" y="215" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">30</text>
<text x="610.8" y="215" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">40</text>
<text x="670" y="215" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">50</text>
<text x="373" y="204" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="373" y="150.7" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.2</text>
<text x="373" y="105.9" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.368</text>
<text x="373" y="44" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0.6</text>
<text x="525" y="231" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">dataset size m</text>
<polyline points="380,200 385.9,133.3 391.8,121 397.8,115.6 403.7,112.6 409.6,110.7 415.5,109.4 421.4,108.4 427.3,107.6 433.3,107 439.2,106.5 445.1,106.1 451,105.8 456.9,105.5 462.9,105.3 468.8,105 474.7,104.9 480.6,104.7 486.5,104.5 492.4,104.4 498.4,104.3 504.3,104.2 510.2,104.1 516.1,104 522,103.9 528,103.8 533.9,103.7 539.8,103.7 545.7,103.6 551.6,103.6 557.6,103.5 563.5,103.5 569.4,103.4 575.3,103.4 581.2,103.3 587.1,103.3 593.1,103.2 599,103.2 604.9,103.2 610.8,103.1 616.7,103.1 622.7,103.1 628.6,103.1 634.5,103 640.4,103 646.3,103 652.2,103 658.2,102.9 664.1,102.9 670,102.9" fill="none" style="stroke:var(--blue-ink);stroke-width:2.6;stroke-linejoin:round"/>
<line x1="380" y1="101.9" x2="670" y2="101.9" style="stroke:var(--red-ink);stroke-width:1.4;stroke-linecap:round;stroke-dasharray:5 4"/>
<text x="666" y="95.9" text-anchor="end" style="fill:var(--red-ink);font-size:11px;font-weight:700">1/e ≈ 0.368</text>
</svg>
<p class="fig-cap">Left: a bootstrap sample of 10 drawn with replacement from 10 examples (seeded). Some examples appear twice or three times, others not at all, so every bagged model sees a different dataset. Right: the chance that a given example is never drawn, (1 − 1/m)ᵐ, quickly approaches 1/e ≈ 0.368: each model trains on about 63% of the distinct examples.</p>
</div>

**[Derivation] 63 % rule.** The chance that a given example is not picked in one draw is $1-\frac1m$; in $m$ independent draws it is $(1-\frac1m)^m\to e^{-1}\approx0.368$. So each bootstrap sample contains about **63.2 %** of the distinct examples; the rest (≈ 36.8 %, the "out-of-bag" examples) can serve as a free validation set for that model.

**[Ex]** $m=4$: $(3/4)^4=0.316$; $m=10$: $0.9^{10}=0.349$; $m=1000$: $0.368$.

| Way to build an ensemble | What differs between members | Effect on correlation $C$ |
|---|---|---|
| bagging | training data (bootstrap) | lower $C$ |
| different architectures | function class | lower $C$ |
| different random initialisations | starting point | some decorrelation (useful for deep nets) |
| same model, same data, same seed | nothing | $C=V$: no gain |

**[Reasoning]** Ensembles reduce **variance**, not bias: if every member is biased the same way, the average is biased too. That is why bagging works best with **low-bias, high-variance** members (deep trees, big networks).

---

## 6.11 Dropout

### 6.11.1 The procedure

**Training:** at every step, keep each unit (input or hidden) **independently with probability $p$** (the retention probability) and remove it with probability $1-p$, together with its connections. Do forward and backward passes on this **thinned** network; only the surviving weights get gradient updates. Draw a fresh mask at the next step.

**Testing:** use the full network, with each unit's outgoing weights **multiplied by $p$** (weight scaling), so every unit's expected contribution matches training.

| Quantity | Formula |
|---|---|
| expected number of active units (layer of $n$) | $np$ |
| number of distinct thinned networks | $2^n$ (each unit in or out) |
| test-time weights | $p\,W$ |
| "inverted dropout" (common in code) | divide by $p$ during training, no scaling at test |

**[Exam] Quiz 2.** $n=10$ units, $p=0.7$: expected active units $=10\times0.7=$ **7**; thinned sub-networks $=$ **$2^{10}$** (not $10$, $10^2$ or $10!$).

### 6.11.2 [Ex] Why weights are scaled by $p$ at test time

Two hidden units with outputs $h=(2,4)$, outgoing weights $(1,1)$, $p=0.5$. Enumerate the four equally likely masks:

| Mask | Output |
|---|---|
| both dropped | 0 |
| only unit 1 | 2 |
| only unit 2 | 4 |
| both kept | 6 |
| **average** | **3** |

The full network would output $6$. Scaling the weights by $p=0.5$ gives $0.5\times6=3$: it reproduces the **average over all thinned networks** in a single pass (exactly so for a linear output; an excellent approximation otherwise).

### 6.11.3 Why dropout works

- **Ensemble view:** each step trains a different one of $2^n$ thinned networks; they all **share** weights, so it is an ensemble of exponentially many models at the cost of one. Test-time scaling approximates averaging them.
- **No co-adaptation:** a unit cannot rely on specific other units being present, so it must learn features that are useful on their own. (Course example: a "nose detector" cannot depend on the "eye detector" always firing; the network learns redundant evidence.)
- **Noise view:** dropout injects multiplicative noise into hidden units, a cousin of §6.7.

<div class="fig" role="img" aria-label="Dropout">
<svg viewBox="0 0 700 188" width="700" style="font-family:var(--font)" aria-hidden="true">
<line x1="40" y1="58" x2="118" y2="41" opacity="1" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;0.12;1"/></line>
<line x1="40" y1="58" x2="118" y2="75" opacity="0.12" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="0.12;1;1"/></line>
<line x1="40" y1="58" x2="118" y2="109" opacity="1" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;1;0.12"/></line>
<line x1="40" y1="58" x2="118" y2="143" opacity="1" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;1;1"/></line>
<line x1="40" y1="92" x2="118" y2="41" opacity="1" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;0.12;1"/></line>
<line x1="40" y1="92" x2="118" y2="75" opacity="0.12" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="0.12;1;1"/></line>
<line x1="40" y1="92" x2="118" y2="109" opacity="1" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;1;0.12"/></line>
<line x1="40" y1="92" x2="118" y2="143" opacity="1" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;1;1"/></line>
<line x1="40" y1="126" x2="118" y2="41" opacity="1" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;0.12;1"/></line>
<line x1="40" y1="126" x2="118" y2="75" opacity="0.12" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="0.12;1;1"/></line>
<line x1="40" y1="126" x2="118" y2="109" opacity="1" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;1;0.12"/></line>
<line x1="40" y1="126" x2="118" y2="143" opacity="1" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;1;1"/></line>
<line x1="118" y1="41" x2="196" y2="41" opacity="1" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;0.12;0.12"/></line>
<line x1="118" y1="41" x2="196" y2="75" opacity="1" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;0.12;1"/></line>
<line x1="118" y1="41" x2="196" y2="109" opacity="0.12" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="0.12;0.12;1"/></line>
<line x1="118" y1="41" x2="196" y2="143" opacity="1" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;0.12;1"/></line>
<line x1="118" y1="75" x2="196" y2="41" opacity="0.12" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="0.12;1;0.12"/></line>
<line x1="118" y1="75" x2="196" y2="75" opacity="0.12" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="0.12;0.12;1"/></line>
<line x1="118" y1="75" x2="196" y2="109" opacity="0.12" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="0.12;1;1"/></line>
<line x1="118" y1="75" x2="196" y2="143" opacity="0.12" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="0.12;1;1"/></line>
<line x1="118" y1="109" x2="196" y2="41" opacity="1" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;1;0.12"/></line>
<line x1="118" y1="109" x2="196" y2="75" opacity="1" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;0.12;0.12"/></line>
<line x1="118" y1="109" x2="196" y2="109" opacity="0.12" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="0.12;1;0.12"/></line>
<line x1="118" y1="109" x2="196" y2="143" opacity="1" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;1;0.12"/></line>
<line x1="118" y1="143" x2="196" y2="41" opacity="1" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;1;0.12"/></line>
<line x1="118" y1="143" x2="196" y2="75" opacity="1" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;0.12;1"/></line>
<line x1="118" y1="143" x2="196" y2="109" opacity="0.12" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="0.12;1;1"/></line>
<line x1="118" y1="143" x2="196" y2="143" opacity="1" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;1;1"/></line>
<line x1="196" y1="41" x2="274" y2="75" opacity="1" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;1;0.12"/></line>
<line x1="196" y1="41" x2="274" y2="109" opacity="1" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;1;0.12"/></line>
<line x1="196" y1="75" x2="274" y2="75" opacity="1" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;0.12;1"/></line>
<line x1="196" y1="75" x2="274" y2="109" opacity="1" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;0.12;1"/></line>
<line x1="196" y1="109" x2="274" y2="75" opacity="0.12" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="0.12;1;1"/></line>
<line x1="196" y1="109" x2="274" y2="109" opacity="0.12" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="0.12;1;1"/></line>
<line x1="196" y1="143" x2="274" y2="75" opacity="1" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;1;1"/></line>
<line x1="196" y1="143" x2="274" y2="109" opacity="1" style="stroke:var(--line-strong);stroke-width:1.2"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;1;1"/></line>
<circle cx="40" cy="58" r="10" opacity="1" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.8"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;1;1"/></circle>
<circle cx="40" cy="92" r="10" opacity="1" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.8"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;1;1"/></circle>
<circle cx="40" cy="126" r="10" opacity="1" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.8"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;1;1"/></circle>
<circle cx="118" cy="41" r="10" opacity="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.8"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;0.12;1"/></circle>
<circle cx="118" cy="75" r="10" opacity="0.12" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.8"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="0.12;1;1"/></circle>
<circle cx="118" cy="109" r="10" opacity="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.8"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;1;0.12"/></circle>
<circle cx="118" cy="143" r="10" opacity="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.8"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;1;1"/></circle>
<circle cx="196" cy="41" r="10" opacity="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.8"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;1;0.12"/></circle>
<circle cx="196" cy="75" r="10" opacity="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.8"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;0.12;1"/></circle>
<circle cx="196" cy="109" r="10" opacity="0.12" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.8"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="0.12;1;1"/></circle>
<circle cx="196" cy="143" r="10" opacity="1" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.8"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;1;1"/></circle>
<circle cx="274" cy="75" r="10" opacity="1" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.8"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;1;1"/></circle>
<circle cx="274" cy="109" r="10" opacity="1" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.8"><animate attributeName="opacity" dur="6s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3333;0.6667" values="1;1;1"/></circle>
<text x="157" y="16" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">training: a new thinned net every step</text>
<text x="40" y="176" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">input</text>
<text x="118" y="176" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">hidden 1</text>
<text x="196" y="176" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">hidden 2</text>
<text x="274" y="176" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">output</text>
<line x1="446" y1="152" x2="676" y2="152" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="446" y1="104" x2="676" y2="104" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="446" y1="56" x2="676" y2="56" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="446" y1="40" x2="446" y2="152" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="446" y1="152" x2="676" y2="152" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="440" y="155.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="440" y="107.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">3</text>
<text x="440" y="59.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">6</text>
<text x="416" y="96" text-anchor="middle" transform="rotate(-90 416 96)" style="fill:var(--muted);font-size:10.5px;font-weight:400">output</text>
<text x="561" y="16" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">p = 0.5, h = (2, 4): output of each mask</text>
<rect x="457.5" y="152" width="34.5" height="0" rx="3" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="474.8" y="165" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">none</text>
<text x="474.8" y="148" text-anchor="middle" style="fill:var(--blue-ink);font-size:10px;font-weight:700">0</text>
<rect x="515" y="120" width="34.5" height="32" rx="3" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="532.3" y="165" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">unit 1</text>
<text x="532.3" y="116" text-anchor="middle" style="fill:var(--blue-ink);font-size:10px;font-weight:700">2</text>
<rect x="572.5" y="88" width="34.5" height="64" rx="3" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="589.8" y="165" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">unit 2</text>
<text x="589.8" y="84" text-anchor="middle" style="fill:var(--blue-ink);font-size:10px;font-weight:700">4</text>
<rect x="630" y="56" width="34.5" height="96" rx="3" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="647.3" y="165" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">both</text>
<text x="647.3" y="52" text-anchor="middle" style="fill:var(--blue-ink);font-size:10px;font-weight:700">6</text>
<line x1="446" y1="104" x2="676" y2="104" style="stroke:var(--green-ink);stroke-width:1.8;stroke-linecap:round;stroke-dasharray:6 4"/>
<text x="450" y="99" text-anchor="start" style="fill:var(--green-ink);font-size:10px;font-weight:700">average 3</text>
</svg>
<p class="fig-cap">Left: three consecutive training steps keep different random subsets of units (the picture cycles through masks). Right: the average over all four masks is 3, and weight scaling reproduces it in one pass (p × 6 = 0.5 × 6).</p>
</div>

**[!] Traps.**
- $p$ here is the probability of **keeping** a unit. Some sources (and PyTorch) parametrise by the drop rate $1-p$; read the question.
- No dropout at test time; only the scaling.
- Typical values: $p\approx0.8$ for inputs, $0.5$ for hidden units.

### 6.11.4 [Exam] Expected output with dropout at test time

A Quiz-2 trap: before you scale or average anything, **do the forward pass**. Inverted or not, a unit whose pre-activation is negative outputs 0 through ReLU, and nothing that dropout does can change that.

**[Ex]** One hidden ReLU unit with pre-activation $a=-0.5$ feeds a sigmoid output, $\hat y=\sigma(v\,h)$, dropout with $p=0.5$ on the hidden unit.

| Line | Calculation | Result |
|---|---|---|
| 1 | $h=\mathrm{ReLU}(-0.5)$ | 0 |
| 2 | test time: $h\times p$ (or full net with scaled weights) | still 0 |
| 3 | $\hat y=\sigma(v\cdot0)=\sigma(0)$ | **0.5** |

Whatever $v$ and $p$ are, the answer is 0.5.

### 6.11.5 Inverted dropout, in numbers

Code libraries usually scale **during training** instead of at test time: keep each unit with probability $p$ and divide the kept outputs by $p$. Then the expected output during training already equals the full output, and the test-time network is used as is.

**[Ex]** $h=(2,4)$, outgoing weights $(1,1)$, $p=0.5$, training mask keeps unit 2 only: inverted dropout passes $(0,\ 4/0.5)=(0,8)$, output $8$. Averaged over the four masks: $\frac{0+4+8+12}{4}=6$, which is exactly the full network's output, so at test time nothing is scaled.

| | standard (course) dropout | inverted dropout |
|---|---|---|
| training | keep with prob. $p$, no scaling | keep with prob. $p$, **divide by $p$** |
| test | all units on, weights $\times p$ | all units on, **no scaling** |
| expected output | equal in both | equal in both |

### 6.11.6 Backprop through dropout, and the facts the papers test

The mask multiplies the forward signal, so it multiplies the backward gradient too: a dropped unit passes **zero gradient** in that iteration, and its incoming and outgoing weights get no update from that example. Next iteration it may be kept, and then it learns again.

| Statement (Quiz 2) | Verdict |
|---|---|
| the keep probability can be chosen differently per layer | ✓ (e.g. 0.8 inputs, 0.5 hidden) |
| dropout makes the **weights** sparse | ✗ (the *activations* are randomly zeroed; the weights stay dense) |
| a unit dropped once never gets updated again | ✗ (it is updated whenever it is kept) |
| at inference all units are on and outputs scaled by $p$ | ✓ |
| dropout trains an ensemble of $2^n$ weight-sharing networks | ✓ |

<details>
<summary><b>Try it yourself</b>: a layer of 8 units with p = 0.75. Expected active units, and the inverted-dropout scale factor?</summary>

$8\times0.75=6$ active on average; kept outputs are divided by $0.75$ (multiplied by $1.333$).

</details>

---

## 6.12 Week-6 exam toolkit & practice set

**Diagram — Week 6 at a glance**

<div class="fig" role="img" aria-label="Week 6 at a glance">
<svg viewBox="0 0 700 84" width="700" style="font-family:var(--font)" aria-hidden="true">
<rect x="0" y="6" width="160" height="70" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="80" y="30.5" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">Error</text>
<text x="80" y="45" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">Bias² + Var + σ²</text>
<text x="80" y="59.5" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">more data ⇒ Var ↓</text>
<rect x="180" y="6" width="160" height="70" rx="8" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="260" y="30.5" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">L2 / weight decay</text>
<text x="260" y="45" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">w ← (1 − ηα)w − η∇L</text>
<text x="260" y="59.5" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">factor λᵢ/(λᵢ + α)</text>
<rect x="360" y="6" width="160" height="70" rx="8" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.5"/>
<text x="440" y="30.5" text-anchor="middle" style="fill:var(--yellow-ink);font-size:11.5px;font-weight:700">Early stop ≈ L2</text>
<text x="440" y="45" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">α ≈ 1/(ηt)</text>
<text x="440" y="59.5" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">input noise σ² ≡ L2</text>
<rect x="540" y="6" width="160" height="70" rx="8" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.5"/>
<text x="620" y="30.5" text-anchor="middle" style="fill:var(--red-ink);font-size:11.5px;font-weight:700">Ensemble</text>
<text x="620" y="45" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">V/k + (k − 1)C/k</text>
<text x="620" y="59.5" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">Dropout: np · 2ⁿ · × p</text>
</svg>
<p class="fig-cap">Week 6 on one line.</p>
</div>

### 6.12.1 Recognition rules


| See | Think |
|---|---|
| several model predictions at one point + true value | bias = mean − truth; variance = spread around the mean |
| "more training data, same model" | variance ↓, bias unchanged |
| "more complex model" | bias ↓, variance ↑ |
| "why training error is optimistic" | $+\frac{2\sigma^2}{m}\sum\partial\hat f_i/\partial y_i$ |
| L2 gradient step with numbers | $w-\eta(\nabla L+\alpha w)$ |
| Hessian eigenvalues + $\alpha$ | factors $\lambda_i/(\lambda_i+\alpha)$ |
| Gaussian input noise on a linear model | L2 with penalty $\sigma^2\lVert\mathbf w\rVert^2$ |
| soft targets | $1-\varepsilon$ and $\varepsilon/(k-1)$ |
| patience question | count epochs since the **best** value; return the best epoch's weights |
| "early stopping equivalent L2" | $\alpha\approx1/(\eta t)$ |
| $V$, $C$, $k$ ensemble | $V/k+(k-1)C/k$; $k\to\infty\Rightarrow C$ |
| dropout counts | $np$ active, $2^n$ thinned nets, test weights $\times p$ |
| fitted models' predictions at **one** $x$ | mean → bias; population variance ($\div k$) |
| predictions at **several** test points | variance per point, then average; never pool |
| train ↓↓ while validation ↑ | overfitting (high variance) |
| both curves high and flat | underfitting (high bias): add capacity, not L2 |
| loss grows with epochs | learning rate too high |
| "choose λ" | lowest **validation** loss |
| "why is the test error an honest estimate?" | test noise is independent of $\hat f$ ⇒ covariance term 0 |
| "true error = train error + ?" | $\frac{2\sigma^2}{n}\sum_i\partial\hat f(x_i)/\partial y_i$ = complexity |
| symmetric quadratic + L2 | $w^*=\frac{c}{c+\lambda}w_D^*$; never larger than $w_D^*$ |
| L1 vs L2 | L1 ⇒ exact zeros (sparsity, can underfit); L2 ⇒ shrinks |
| tied vs untied autoencoder | untied/tied parameter ratio 2 |
| soft-target cross-entropy | sum over **all** classes $-\sum y_i\ln\hat y_i$ |
| bootstrap | each model sees ≈ 63 % of distinct examples |
| ReLU pre-activation negative + dropout | output 0 regardless ⇒ σ(0) = 0.5 |
| "dropout gives sparse weights" | false |

### 6.12.2 Formula sheet


| Formula | Use |
|---|---|
| $\mathbb E[(y-\hat f)^2]=\mathrm{Bias}^2+\mathrm{Var}+\sigma^2$ | decomposition |
| $\text{true}=\text{train}+\frac{2\sigma^2}{m}\sum_i\frac{\partial\hat f(x_i)}{\partial y_i}$ | Stein's lemma gap |
| $\mathbf w\leftarrow(1-\eta\alpha)\mathbf w-\eta\nabla\mathcal L$ | weight decay |
| $\tilde{\mathbf w}=Q(\Lambda+\alpha I)^{-1}\Lambda Q^\top\mathbf w^*$ | L2 optimum |
| $\mathbb E[(\tilde y-y)^2]=\mathbb E[(\hat y-y)^2]+\sigma^2\lVert\mathbf w\rVert^2$ | input noise |
| $(1-\eta\lambda_i)^t\approx\frac{\alpha}{\lambda_i+\alpha}$, $\alpha\approx\frac1{\eta t}$ | early stopping ≈ L2 |
| $\mathrm{mse}_{\text{ens}}=\frac Vk+\frac{k-1}kC$ | ensembles |
| $np$, $2^n$, $pW$ | dropout |
| $\mathbb E[(\hat f-y)^2]=\mathbb E[(\hat f-f)^2]+\sigma^2-2\mathbb E[\varepsilon(\hat f-f)]$ | error of one point |
| $\frac1m\sum_{\text{test}}(\hat f-y)^2\approx\mathbb E[(\hat f-f)^2]+\sigma^2$ | test estimate |
| $\min_\theta\mathcal L_{\text{train}}+\Omega(\theta)$ | regularised objective |
| $w^*=\mathrm{sign}(a)\max(\vert a\vert -\lambda,0)$ | L1 soft threshold |
| $(1-\frac1m)^m\to e^{-1}$ | bootstrap left-out fraction |

### 6.12.3 Practice set


1. True $f(x_0)=5$, $\sigma^2=1$. Five models predict $4,6,5,7,8$. Bias², variance, expected test error?
2. Hessian eigenvalues 9 and 1, $\alpha=1$, $Q^\top\mathbf w^*=(10,10)$. Find $Q^\top\tilde{\mathbf w}$ and the effective number of parameters.
3. $w=1.5$, $\partial L/\partial w=2$, $\alpha=0.2$, $\eta=0.1$. One L2-regularized GD step.
4. Linear model $\mathbf w=(3,4)$ trained with input noise $\sigma^2=0.04$. Implicit penalty?
5. Validation errors: $0.9,0.7,0.6,0.62,0.58,0.59,0.60,0.61,0.57$, patience 3. When does training stop and which epoch's weights are returned?
6. Ensemble with $k=4$, $V=8$, $C=2$. mse? What if $C=0$?
7. A layer has 20 units, retention $p=0.8$. Expected active units, number of thinned networks, test-time weight factor?
8. Label smoothing with $k=5$, $\varepsilon=0.2$. Target vector for class 2?
9. GD with $\eta=0.001$ is stopped after 500 steps. Equivalent L2 strength?
10. Least squares with $p=10$ parameters, $m=50$ points, $\sigma^2=0.5$. Expected gap between true and training error?
11. Multi-select: which reduce variance? (a) more data (b) larger polynomial degree (c) dropout (d) L2 (e) bagging.
12. Creative: training accuracy 99.8%, validation accuracy 81%, and validation loss started rising at epoch 12 of 60. Diagnose and give a fix from four different sections of this week.
13. Truth $y=3$ at $x=1$. Four models predict $2.8,\ 3.4,\ 3.0,\ 2.8$. Bias and variance (4 d.p.)?
14. Model P: train 0.01, test 0.40. Model Q: train 0.35, test 0.38. Model R: train 0.10, test 0.12. Which overfits, which underfits, which would you deploy? Give one fix for each of P and Q.
15. Test-set squared errors $0.3,0.1,0.4,0.2,0.5$ and $\sigma^2=0.05$. Estimate $\mathbb E[(\hat f-f)^2]$.
16. Least squares with $p=12$, $n=60$, $\sigma^2=0.5$, training error 0.4. Estimated true error?
17. $\mathcal L_D=(w_1-2)^2+(w_2+2)^2$ with $\frac\lambda2\lVert\mathbf w\rVert^2$. Find $\mathbf w^*$ as a function of λ, and λ for which $\mathbf w^*=(1,-1)$.
18. Soft thresholding with $\lambda=0.5$: unregularised optima $a=(1.2,\ -0.3,\ 0.5,\ -2)$. L1 solution? L2 ($\frac\alpha2w^2$ with $\alpha=1$, loss $\frac12(w-a)^2$) solution?
19. Soft target with 4 classes, $\varepsilon=0.2$ (spread evenly over the 3 wrong classes), prediction $(0.7,0.1,0.1,0.1)$ for true class 1. Cross-entropy?
20. A dataset has 20 examples. Probability that example 7 is absent from one bootstrap sample?

### 6.12.4 Answers


1. Mean 6, Bias² $=1$; Var $=\frac{4+0+1+1+4}{5}=2$; error $=1+2+1=4$.
2. Factors $\frac9{10}=0.9$, $\frac12=0.5$ ⇒ $(9,5)$; effective parameters $1.4$.
3. $1.5-0.1(2+0.2\times1.5)=1.5-0.23=1.27$.
4. $0.04\times(9+16)=1$.
5. Best 0.58 at epoch 5; epochs 6, 7, 8 do not beat it ⇒ stop after epoch 8, return epoch-5 weights (the 0.57 at epoch 9 is never seen).
6. $2+\frac34\times2=3.5$; with $C=0$: $2$.
7. $16$; $2^{20}$; $0.8$.
8. $(0.05,\ 0.8,\ 0.05,\ 0.05,\ 0.05)$.
9. $\alpha\approx1/(0.001\times500)=2$.
10. $\frac{2\times0.5\times10}{50}=0.2$.
11. (a), (c), (d), (e).
12. Overfitting (high variance). Fixes: early stopping around epoch 12 (§6.9), L2/weight decay (§6.5), dropout (§6.11), data augmentation (§6.6); ensembles (§6.10) also work.
13. Mean $=12/4=3.0$ ⇒ bias $0$. Deviations $-0.2,0.4,0,-0.2$; squares $0.04,0.16,0,0.04$; variance $0.24/4=0.06$.
14. P overfits (fix: dropout, L2, augmentation, early stopping, more data). Q underfits (fix: more capacity or non-linear features). Deploy R.
15. Mean $1.5/5=0.3$; minus $\sigma^2$: $0.25$.
16. $0.4+\frac{2\times0.5\times12}{60}=0.4+0.2=0.6$.
17. $2(w_1-2)+\lambda w_1=0\Rightarrow w_1=\frac{4}{2+\lambda}$; $w_2=\frac{-4}{2+\lambda}$. $\frac4{2+\lambda}=1\Rightarrow\lambda=2$.
18. L1: $(0.7,\ 0,\ 0,\ -1.5)$. L2: $a/2=(0.6,\ -0.15,\ 0.25,\ -1)$.
19. Target $(0.8,\ 0.0667,\ 0.0667,\ 0.0667)$. $\mathcal L=-0.8\ln0.7-3(0.0667)\ln0.1=0.2853+0.4605=0.746$.
20. $(19/20)^{20}=0.358$.

### 6.12.5 Worked solutions, line by line


**Q1.**

| Line | Calculation | Result |
|---|---|---|
| 1 | mean $(4+6+5+7+8)/5$ | 6 |
| 2 | Bias² $(6-5)^2$ | 1 |
| 3 | deviations from 6: $-2,0,-1,1,2$; squares $4,0,1,1,4$ | sum 10 |
| 4 | Var $10/5$ | 2 |
| 5 | error $1+2+\sigma^2$ | 4 |

**Q5.**

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| val | 0.90 | 0.70 | 0.60 | 0.62 | 0.58 | 0.59 | 0.60 | 0.61 |
| best | 0.90 | 0.70 | 0.60 | 0.60 | **0.58** | 0.58 | 0.58 | 0.58 |
| no-improve count | 0 | 0 | 0 | 1 | 0 | 1 | 2 | **3 ⇒ stop** |

Patience is counted from the **last improvement of the best value** (epoch 5), so the counter reset at epoch 5.

**Q6.** $\frac Vk=\frac84=2$; $\frac{k-1}{k}C=\frac34\times2=1.5$; total $3.5$. With independent errors ($C=0$) it would be $2$, a factor $k=4$ below a single model's $8$; the correlation costs the extra $1.5$.

**Q17.**

| Line | Calculation | Result |
|---|---|---|
| 1 | $\partial/\partial w_1$: $2(w_1-2)+\lambda w_1=0$ | $w_1(2+\lambda)=4$ |
| 2 | $\partial/\partial w_2$: $2(w_2+2)+\lambda w_2=0$ | $w_2(2+\lambda)=-4$ |
| 3 | $\mathbf w^*$ | $\frac{1}{2+\lambda}(4,-4)=\frac{2}{2+\lambda}\mathbf w_D^*$ |
| 4 | $\frac{4}{2+\lambda}=1$ | $\lambda=2$ |

**Q19.**

| Line | Calculation | Result |
|---|---|---|
| 1 | soft target $1-\varepsilon=0.8$; others $0.2/3$ | $(0.8,0.0667,0.0667,0.0667)$ |
| 2 | $-0.8\ln0.7=0.8\times0.3567$ | 0.2853 |
| 3 | $-3\times0.0667\times\ln0.1=0.2\times2.3026$ | 0.4605 |
| 4 | sum | 0.746 |

### 6.12.6 Reasoning drills (new variants the exam can throw)

1. **"Doubling the training set: what happens to training error, test error and the gap?"** Training error usually **rises** a little (harder to fit more points exactly), test error falls (variance ↓), and the Stein gap $2\sigma^2p/n$ halves.
2. **"A model has zero training error. What do you know about its true error?"** Nothing good: the covariance term may be as large as it can be (memorisation). Only a held-out estimate tells you.
3. **"Why is it wrong to pick the dropout rate using the test set?"** The test set then becomes part of training (model selection), and its error is no longer an unbiased estimate (§6.3.2 requires independence).
4. **"An ensemble of 10 identical copies of the same trained network."** $C=V$, so mse $=V$: no improvement at all.
5. **"Gaussian noise on the inputs of a deep ReLU net is *exactly* L2."** False: the equivalence is exact only for linear models (§6.7.1); for deep nets it is an approximation.
6. **"Label smoothing changes the argmax prediction of a trained net."** Usually not; it changes how **confident** the net is, and keeps the logits finite.
