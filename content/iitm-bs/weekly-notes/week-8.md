---
title: Week 8 (CNNs: Convolution, Sizes, LeNet to ResNet, Visualising and Fooling CNNs)
summary: Week 8 from first principles in lesson order: why CNNs, the convolution operation, output-size arithmetic, sparse connectivity and weight sharing, pooling and backprop, ImageNet architectures (LeNet, AlexNet, ZF-Net, VGG, GoogLeNet, ResNet), then looking inside a CNN (patches, filters, occlusion, saliency, guided backprop, optimising images, inversion, Deep Dream, Deep Art) and fooling it.
tags: [deep-learning, quiz-2, week-8]
color: blue
order: 8
---

# Deep Learning : Illustrated Notes for Week 8


## Contents

- **Week 8 — Convolutional neural networks, ImageNet architectures, visualising and fooling CNNs** ✓
  - 8.0 Week-8 map
  - 8.1 Introduction to convolutional neural networks
  - 8.2 The convolution operation
  - 8.3 Relation between input size, output size and filter size
  - 8.4 Convolutional neural networks
  - 8.5 Convolutional neural networks (contd.): pooling and backprop
  - 8.6 CNNs: success stories on ImageNet
  - 8.7 Image classification continued (GoogLeNet and ResNet)
  - 8.8 Visualizing patches which maximally activate a neuron
  - 8.9 Visualizing filters of a CNN
  - 8.10 Occlusion experiments
  - 8.11 Finding influence of input pixels using backpropagation
  - 8.11b Guided backpropagation
  - 8.12 Optimization over images
  - 8.13 Create images from embeddings
  - 8.14 Deep Dream
  - 8.15 Deep Art
  - 8.16 Fooling deep convolutional neural networks
  - 8.17 Week-8 exam toolkit & practice set

---

## 8.0 Week-8 map

**[Intuition]** A fully connected layer treats an image as a long list of unrelated numbers. It ignores two facts that every photograph obeys: **nearby pixels belong together** and **the same pattern can appear anywhere**. A convolution builds both facts into the architecture: each unit looks at a small neighbourhood, and every position uses the same small detector. The rest of the week is what follows from that: how to size the layers, how to train them, which architectures won ImageNet, and finally how to look inside a trained CNN and how to fool it.

<div class="fig" role="img" aria-label="Week 8 map: from the convolution operation to visualising and fooling CNNs">
<svg viewBox="0 0 700 150" width="700" style="font-family:var(--font)" aria-hidden="true">
<rect x="0" y="10" width="128" height="52" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="64" y="33.8" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">8.1 Why CNNs</text>
<text x="64" y="48.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">images ≠ vectors</text>
<rect x="143" y="10" width="128" height="52" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="207" y="33.8" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">8.2 Convolution</text>
<text x="207" y="48.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">one filter, slid</text>
<rect x="286" y="10" width="128" height="52" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="350" y="33.8" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">8.3 Sizes</text>
<text x="350" y="48.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">(W−F+2P)/S + 1</text>
<rect x="429" y="10" width="128" height="52" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="493" y="33.8" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">8.4–8.5 CNN layers</text>
<text x="493" y="48.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">sparse · shared · pool</text>
<rect x="572" y="10" width="128" height="52" rx="8" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="636" y="33.8" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">8.6–8.7 ImageNet</text>
<text x="636" y="48.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">LeNet → ResNet</text>
<rect x="143" y="88" width="271" height="52" rx="8" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.5"/>
<text x="278.5" y="111.8" text-anchor="middle" style="fill:var(--yellow-ink);font-size:11.5px;font-weight:700">8.8–8.15 Look inside</text>
<text x="278.5" y="126.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">patches · filters · occlusion · gradients · dream · art</text>
<rect x="429" y="88" width="271" height="52" rx="8" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.5"/>
<text x="564.5" y="111.8" text-anchor="middle" style="fill:var(--red-ink);font-size:11.5px;font-weight:700">8.16 Fool it</text>
<text x="564.5" y="126.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">x + ε·sign(∇ₓL) flips the label</text>
<line x1="128" y1="36" x2="137.5" y2="36" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="141,36 134,32.5 134,39.5" style="fill:var(--line-strong)"/>
<line x1="271" y1="36" x2="280.5" y2="36" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="284,36 277,32.5 277,39.5" style="fill:var(--line-strong)"/>
<line x1="414" y1="36" x2="423.5" y2="36" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="427,36 420,32.5 420,39.5" style="fill:var(--line-strong)"/>
<line x1="557" y1="36" x2="566.5" y2="36" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="570,36 563,32.5 563,39.5" style="fill:var(--line-strong)"/>
<line x1="590" y1="62" x2="403.5" y2="85.6" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="400,86 407.4,88.6 406.5,81.7" style="fill:var(--line-strong)"/>
<line x1="429" y1="114" x2="419.5" y2="114" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="416,114 423,117.5 423,110.5" style="fill:var(--line-strong)"/>
</svg>
<p class="fig-cap">The week in three blocks. Blue: the building blocks (convolution, sizes, sparse connectivity, sharing, pooling, backprop). Green: the ImageNet architectures built from them. Yellow: looking inside a trained CNN (patches, filters, occlusion, gradients, guided backprop, optimising images, Deep Dream, Deep Art) and breaking it (adversarial examples).</p>
</div>

> [!TIP]
> **Everyday pictures for the whole week.**
> - **A convolution filter is a stamp-sized magnifying glass** slid over the whole picture, asking the same question ("is there a vertical edge here?") at every spot.
> - **Pooling is squinting:** keep the strongest signal in each small window, forget exactly where it was.
> - **Visualisation is asking a trained detective what clues they look for**: show them many photos and see which ones make them react (§8.8), or cover parts of the photo and see when they lose the case (§8.10).
> - **An adversarial example is an optical illusion built for the network**: invisible to us, decisive for it (§8.16).

**How to read this week.** §8.1–§8.5 are the arithmetic the exam tests most (shapes, parameters, gradients through conv and pooling). §8.6–§8.7 are the architectures, with their parameter counts. §8.8–§8.16 are the "look inside" lectures: each one is a single idea (an activation, a gradient or an optimisation over the *input*) that you should be able to state, compute on a tiny example and recognise in a multiple-choice question.

---

---

## 8.1 Introduction to convolutional neural networks

### 8.1.1 Why not a fully connected network on images?

A $224\times224$ colour image is a vector of $224\cdot224\cdot3=150{,}528$ numbers. A fully connected first layer with only 1000 hidden units needs
$$150{,}528\times1000\approx1.5\times10^8\ \text{weights}$$
for **one** layer. Three problems follow:

| Problem | Why it hurts |
|---|---|
| far too many parameters | slow, memory-hungry, and (Week 6) a huge model on limited data overfits |
| no notion of neighbourhood | the pixel order could be shuffled and the network would not notice; it must *learn* that pixel 1001 is next to pixel 1002 |
| no translation sharing | a cat in the top-left and a cat in the bottom-right excite completely different weights; each position must be learned separately |

### 8.1.2 From hand-made features to learned filters

Before deep learning, image pipelines were: hand-designed **feature extractors** (edge detectors such as Sobel, then SIFT, HOG) followed by a classifier (SVM). An edge detector *is* a small kernel slid over the image, for example the vertical-edge Sobel filter
$$\begin{bmatrix}-1&0&1\\-2&0&2\\-1&0&1\end{bmatrix}.$$
**The CNN idea:** keep the sliding-kernel structure, but **learn the kernel values by backprop** instead of designing them, and stack many such layers so that later kernels combine earlier ones.

```mermaid
flowchart LR
  A(("Image<br/>pixels")):::base --> B(("Hand-made<br/>features<br/>(Sobel, SIFT, HOG)")):::warn --> C(("Classifier<br/>(SVM)")):::core
  A2(("Image<br/>pixels")):::base --> D(("Learned conv<br/>filters, many<br/>layers")):::good --> E(("Classifier<br/>(softmax)")):::core
  classDef base fill:#F7F7F9,stroke:#464646,stroke-width:3px,color:#1F1F1F,font-weight:bold
  classDef core fill:#E6ECF5,stroke:#1F3A60,stroke-width:3px,color:#1F3A60,font-weight:bold
  classDef good fill:#E3F1EE,stroke:#14645A,stroke-width:3px,color:#14645A,font-weight:bold
  classDef warn fill:#F6E6E6,stroke:#962828,stroke-width:3px,color:#962828,font-weight:bold
```

### 8.1.3 The three ideas a CNN is built on

<div class="fig" role="img" aria-label="Fully connected versus convolutional connections, and their parameter counts">
<svg viewBox="0 0 700 250" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="100" y="24" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">fully connected</text>
<line x1="40" y1="50" x2="160" y2="80" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<line x1="40" y1="80" x2="160" y2="80" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<line x1="40" y1="110" x2="160" y2="80" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<line x1="40" y1="140" x2="160" y2="80" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<line x1="40" y1="170" x2="160" y2="80" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<line x1="40" y1="200" x2="160" y2="80" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<line x1="40" y1="50" x2="160" y2="110" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<line x1="40" y1="80" x2="160" y2="110" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<line x1="40" y1="110" x2="160" y2="110" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<line x1="40" y1="140" x2="160" y2="110" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<line x1="40" y1="170" x2="160" y2="110" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<line x1="40" y1="200" x2="160" y2="110" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<line x1="40" y1="50" x2="160" y2="140" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<line x1="40" y1="80" x2="160" y2="140" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<line x1="40" y1="110" x2="160" y2="140" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<line x1="40" y1="140" x2="160" y2="140" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<line x1="40" y1="170" x2="160" y2="140" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<line x1="40" y1="200" x2="160" y2="140" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<line x1="40" y1="50" x2="160" y2="170" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<line x1="40" y1="80" x2="160" y2="170" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<line x1="40" y1="110" x2="160" y2="170" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<line x1="40" y1="140" x2="160" y2="170" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<line x1="40" y1="170" x2="160" y2="170" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<line x1="40" y1="200" x2="160" y2="170" style="stroke:var(--line-strong);stroke-width:1;stroke-linecap:round"/>
<circle cx="40" cy="50" r="8" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.6"/>
<circle cx="40" cy="80" r="8" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.6"/>
<circle cx="40" cy="110" r="8" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.6"/>
<circle cx="40" cy="140" r="8" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.6"/>
<circle cx="40" cy="170" r="8" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.6"/>
<circle cx="40" cy="200" r="8" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.6"/>
<circle cx="160" cy="80" r="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.6"/>
<circle cx="160" cy="110" r="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.6"/>
<circle cx="160" cy="140" r="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.6"/>
<circle cx="160" cy="170" r="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.6"/>
<text x="40" y="238" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">6 inputs</text>
<text x="160" y="238" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">4 outputs</text>
<text x="100" y="222" text-anchor="middle" style="fill:var(--red-ink);font-size:11px;font-weight:700">24 weights</text>
<text x="310" y="24" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">convolution (F = 3)</text>
<line x1="250" y1="50" x2="370" y2="80" style="stroke:var(--blue-ink);stroke-width:2.2;stroke-linecap:round"/>
<line x1="250" y1="80" x2="370" y2="80" style="stroke:var(--green-ink);stroke-width:2.2;stroke-linecap:round"/>
<line x1="250" y1="110" x2="370" y2="80" style="stroke:var(--red-ink);stroke-width:2.2;stroke-linecap:round"/>
<line x1="250" y1="80" x2="370" y2="110" style="stroke:var(--blue-ink);stroke-width:2.2;stroke-linecap:round"/>
<line x1="250" y1="110" x2="370" y2="110" style="stroke:var(--green-ink);stroke-width:2.2;stroke-linecap:round"/>
<line x1="250" y1="140" x2="370" y2="110" style="stroke:var(--red-ink);stroke-width:2.2;stroke-linecap:round"/>
<line x1="250" y1="110" x2="370" y2="140" style="stroke:var(--blue-ink);stroke-width:2.2;stroke-linecap:round"/>
<line x1="250" y1="140" x2="370" y2="140" style="stroke:var(--green-ink);stroke-width:2.2;stroke-linecap:round"/>
<line x1="250" y1="170" x2="370" y2="140" style="stroke:var(--red-ink);stroke-width:2.2;stroke-linecap:round"/>
<line x1="250" y1="140" x2="370" y2="170" style="stroke:var(--blue-ink);stroke-width:2.2;stroke-linecap:round"/>
<line x1="250" y1="170" x2="370" y2="170" style="stroke:var(--green-ink);stroke-width:2.2;stroke-linecap:round"/>
<line x1="250" y1="200" x2="370" y2="170" style="stroke:var(--red-ink);stroke-width:2.2;stroke-linecap:round"/>
<circle cx="250" cy="50" r="8" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.6"/>
<circle cx="250" cy="80" r="8" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.6"/>
<circle cx="250" cy="110" r="8" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.6"/>
<circle cx="250" cy="140" r="8" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.6"/>
<circle cx="250" cy="170" r="8" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.6"/>
<circle cx="250" cy="200" r="8" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.6"/>
<circle cx="370" cy="80" r="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.6"/>
<circle cx="370" cy="110" r="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.6"/>
<circle cx="370" cy="140" r="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.6"/>
<circle cx="370" cy="170" r="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.6"/>
<text x="250" y="238" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">6 inputs</text>
<text x="370" y="238" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">4 outputs</text>
<text x="310" y="222" text-anchor="middle" style="fill:var(--green-ink);font-size:11px;font-weight:700">3 shared weights</text>
<text x="590" y="28" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">32×32 → 30×30</text>
<line x1="510" y1="210" x2="670" y2="210" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="510" y1="157.7" x2="670" y2="157.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="510" y1="105.4" x2="670" y2="105.4" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="510" y1="53.1" x2="670" y2="53.1" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="510" y1="210" x2="670" y2="210" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="510" y1="40" x2="510" y2="210" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="503" y="214" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">10^0</text>
<text x="503" y="161.7" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">10^2</text>
<text x="503" y="109.4" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">10^4</text>
<text x="503" y="57.1" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">10^6</text>
<rect x="530" y="54" width="40" height="156" rx="3" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.2"/>
<text x="550" y="48" text-anchor="middle" style="fill:var(--red-ink);font-size:11px;font-weight:700">921,600</text>
<text x="550" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">FC</text>
<rect x="610" y="185" width="40" height="25" rx="3" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.2"/>
<text x="630" y="179" text-anchor="middle" style="fill:var(--green-ink);font-size:11px;font-weight:700">9</text>
<text x="630" y="225" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">conv</text>
</svg>
<p class="fig-cap">Left: a fully connected layer joins every input to every output (6 × 4 = 24 weights). Middle: a convolution with a 3-wide filter joins each output to 3 neighbouring inputs only (sparse connectivity), and all outputs reuse the same 3 weights, drawn in the same three colours (weight sharing). Right: for a 32 × 32 image mapped to a 30 × 30 map, 921,600 weights against 9 (log scale).</p>
</div>

| Idea | What it means | What it buys |
|---|---|---|
| **sparse connectivity** (local receptive field) | each output unit sees only an $F\times F$ patch | weights per unit fall from $n$ to $F^2D$ |
| **weight sharing** | every position uses the same filter | parameters independent of image size; a feature learned at one place is detected everywhere (translation **equivariance**) |
| **pooling** (sub-sampling) | summarise small windows | smaller maps, a little translation **invariance** |

### 8.1.4 A hierarchy of features

Stacking layers grows the **receptive field**: a unit in layer 2 sees a $3\times3$ patch of layer 1, each of which sees a $3\times3$ patch of the image, so it depends on a $5\times5$ region of pixels. Deeper units see larger regions and combine simpler patterns into more abstract ones:

| Depth | Typical detector (as revealed by §8.8–§8.9) |
|---|---|
| layer 1 | oriented edges, colour blobs |
| layers 2–3 | corners, textures, simple shapes |
| layers 4–5 | object parts (eyes, wheels, faces) |
| last layers | whole objects and classes |

**[Exam] One-liners.** "A conv layer's parameter count depends on the image size" ✗ (only on $F$, input depth and number of filters). "Two stacked 3×3 convs see a 5×5 region" ✓. "Pooling has learnable parameters" ✗.

<details>
<summary><b>Try it yourself</b>: a 100 × 100 grey image, a fully connected layer of 100 units vs a conv layer of 100 filters of size 5 × 5 (no biases). Parameters of each?</summary>

FC: $10{,}000\times100=10^6$. Conv: $100\times(5\cdot5\cdot1)=2500$, i.e. 400 times fewer, and it still produces 100 full feature maps ($96\times96$ each).

</details>

---

## 8.2 The convolution operation

### 8.2.1 1-D

A weighted sum of a few neighbouring inputs, with the **same** weights at every position:
$$s_t=\sum_{a}x_{t+a}\,w_a.$$
(Strictly, convolution flips the kernel, $\sum_ax_{t-a}w_a$; deep-learning libraries compute the unflipped version, cross-correlation, and still call it convolution. Since the weights are learned, it makes no difference.)

**[Ex]** $\mathbf x=(1,2,3,4,5)$, $\mathbf w=(1,0,-1)$: $s=(1-3,\ 2-4,\ 3-5)=(-2,-2,-2)$. A constant slope gives a constant response: this filter is a slope detector.

### 8.2.2 2-D

$$S_{ij}=\sum_{a}\sum_{b}I_{i+a,\,j+b}\,K_{a,b}.$$
Slide the $F\times F$ kernel over the image; at each position multiply element-wise and add.

**[Ex] A vertical-edge filter.** $I=\begin{bmatrix}1&2&0&1\\0&1&3&1\\2&1&0&2\\1&0&1&3\end{bmatrix}$, $K=\begin{bmatrix}1&0&-1\\1&0&-1\\1&0&-1\end{bmatrix}$ (left column minus right column), stride 1, no padding.

| Position | left column sum | right column sum | $S$ |
|---|---|---|---|
| top-left | $1+0+2=3$ | $0+3+0=3$ | 0 |
| top-right | $2+1+1=4$ | $1+1+2=4$ | 0 |
| bottom-left | $0+2+1=3$ | $3+0+1=4$ | −1 |
| bottom-right | $1+1+0=2$ | $1+2+3=6$ | −4 |

$S=\begin{bmatrix}0&0\\-1&-4\end{bmatrix}$: strongest response where the right side is much brighter than the left.

<div class="fig" role="img" aria-label="Sliding a convolution kernel">
<svg viewBox="0 0 700 190" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="94" y="28" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">image 4 × 4</text>
<rect x="30" y="40" width="30" height="30" rx="3" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1;opacity:0.43000000000000005"/>
<text x="45" y="60" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">1</text>
<rect x="62" y="40" width="30" height="30" rx="3" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1;opacity:0.7100000000000001"/>
<text x="77" y="60" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">2</text>
<rect x="94" y="40" width="30" height="30" rx="3" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1;opacity:0.15"/>
<text x="109" y="60" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">0</text>
<rect x="126" y="40" width="30" height="30" rx="3" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1;opacity:0.43000000000000005"/>
<text x="141" y="60" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">1</text>
<rect x="30" y="72" width="30" height="30" rx="3" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1;opacity:0.15"/>
<text x="45" y="92" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">0</text>
<rect x="62" y="72" width="30" height="30" rx="3" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1;opacity:0.43000000000000005"/>
<text x="77" y="92" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">1</text>
<rect x="94" y="72" width="30" height="30" rx="3" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1;opacity:0.9900000000000001"/>
<text x="109" y="92" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">3</text>
<rect x="126" y="72" width="30" height="30" rx="3" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1;opacity:0.43000000000000005"/>
<text x="141" y="92" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">1</text>
<rect x="30" y="104" width="30" height="30" rx="3" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1;opacity:0.7100000000000001"/>
<text x="45" y="124" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">2</text>
<rect x="62" y="104" width="30" height="30" rx="3" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1;opacity:0.43000000000000005"/>
<text x="77" y="124" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">1</text>
<rect x="94" y="104" width="30" height="30" rx="3" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1;opacity:0.15"/>
<text x="109" y="124" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">0</text>
<rect x="126" y="104" width="30" height="30" rx="3" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1;opacity:0.7100000000000001"/>
<text x="141" y="124" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">2</text>
<rect x="30" y="136" width="30" height="30" rx="3" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1;opacity:0.43000000000000005"/>
<text x="45" y="156" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">1</text>
<rect x="62" y="136" width="30" height="30" rx="3" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1;opacity:0.15"/>
<text x="77" y="156" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">0</text>
<rect x="94" y="136" width="30" height="30" rx="3" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1;opacity:0.43000000000000005"/>
<text x="109" y="156" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">1</text>
<rect x="126" y="136" width="30" height="30" rx="3" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1;opacity:0.9900000000000001"/>
<text x="141" y="156" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">3</text>
<rect x="30" y="40" width="94" height="94" rx="4" style="fill:none;stroke:var(--blue-ink);stroke-width:1;opacity:0.25;stroke-dasharray:3 3"/>
<rect x="62" y="40" width="94" height="94" rx="4" style="fill:none;stroke:var(--blue-ink);stroke-width:1;opacity:0.25;stroke-dasharray:3 3"/>
<rect x="30" y="72" width="94" height="94" rx="4" style="fill:none;stroke:var(--blue-ink);stroke-width:1;opacity:0.25;stroke-dasharray:3 3"/>
<rect x="62" y="72" width="94" height="94" rx="4" style="fill:none;stroke:var(--blue-ink);stroke-width:1;opacity:0.25;stroke-dasharray:3 3"/>
<rect x="30" y="40" width="94" height="94" rx="4" style="fill:var(--blue);fill-opacity:0.12;stroke:var(--blue-ink);stroke-width:3"><animate attributeName="x" dur="8s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3;0.5;0.8" values="30;62;30;62"/><animate attributeName="y" dur="8s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3;0.5;0.8" values="40;40;72;72"/></rect>
<text x="172" y="112" text-anchor="middle" style="fill:var(--muted);font-size:20px;font-weight:700">⊛</text>
<text x="238" y="50" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">kernel 3 × 3</text>
<rect x="196" y="62" width="26" height="26" rx="3" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="209" y="80" text-anchor="middle" style="fill:var(--green-ink);font-size:11px;font-weight:700">1</text>
<rect x="224" y="62" width="26" height="26" rx="3" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="237" y="80" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:700">0</text>
<rect x="252" y="62" width="26" height="26" rx="3" style="fill:var(--red);stroke:var(--line-strong);stroke-width:1"/>
<text x="265" y="80" text-anchor="middle" style="fill:var(--red-ink);font-size:11px;font-weight:700">-1</text>
<rect x="196" y="90" width="26" height="26" rx="3" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="209" y="108" text-anchor="middle" style="fill:var(--green-ink);font-size:11px;font-weight:700">1</text>
<rect x="224" y="90" width="26" height="26" rx="3" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="237" y="108" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:700">0</text>
<rect x="252" y="90" width="26" height="26" rx="3" style="fill:var(--red);stroke:var(--line-strong);stroke-width:1"/>
<text x="265" y="108" text-anchor="middle" style="fill:var(--red-ink);font-size:11px;font-weight:700">-1</text>
<rect x="196" y="118" width="26" height="26" rx="3" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="209" y="136" text-anchor="middle" style="fill:var(--green-ink);font-size:11px;font-weight:700">1</text>
<rect x="224" y="118" width="26" height="26" rx="3" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="237" y="136" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:700">0</text>
<rect x="252" y="118" width="26" height="26" rx="3" style="fill:var(--red);stroke:var(--line-strong);stroke-width:1"/>
<text x="265" y="136" text-anchor="middle" style="fill:var(--red-ink);font-size:11px;font-weight:700">-1</text>
<text x="302" y="112" text-anchor="middle" style="fill:var(--muted);font-size:20px;font-weight:700">=</text>
<text x="370" y="50" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">output 2 × 2</text>
<rect x="330" y="66" width="37" height="37" rx="4" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1;opacity:1"/>
<text x="348.5" y="90" text-anchor="middle" style="fill:var(--muted);font-size:12px;font-weight:700">0</text>
<rect x="370" y="66" width="37" height="37" rx="4" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1;opacity:1"/>
<text x="388.5" y="90" text-anchor="middle" style="fill:var(--muted);font-size:12px;font-weight:700">0</text>
<rect x="330" y="106" width="37" height="37" rx="4" style="fill:var(--red);stroke:var(--line-strong);stroke-width:1;opacity:0.47"/>
<text x="348.5" y="130" text-anchor="middle" style="fill:var(--red-ink);font-size:12px;font-weight:700">-1</text>
<rect x="370" y="106" width="37" height="37" rx="4" style="fill:var(--red);stroke:var(--line-strong);stroke-width:1;opacity:0.98"/>
<text x="388.5" y="130" text-anchor="middle" style="fill:var(--red-ink);font-size:12px;font-weight:700">-4</text>
<rect x="330" y="66" width="37" height="37" rx="4" style="fill:none;stroke:var(--blue-ink);stroke-width:3"><animate attributeName="x" dur="8s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3;0.5;0.8" values="330;370;330;370"/><animate attributeName="y" dur="8s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3;0.5;0.8" values="66;66;106;106"/></rect>
<text x="450" y="96" text-anchor="start" opacity="1" style="fill:var(--fg);font-size:11.5px;font-weight:700">top-left: left column 3, right column 3 → 0<animate attributeName="opacity" dur="8s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3;0.5;0.8" values="1;0;0;0"/></text>
<text x="450" y="96" text-anchor="start" opacity="0" style="fill:var(--fg);font-size:11.5px;font-weight:700">top-right: 4 − 4 → 0<animate attributeName="opacity" dur="8s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3;0.5;0.8" values="0;1;0;0"/></text>
<text x="450" y="96" text-anchor="start" opacity="0" style="fill:var(--fg);font-size:11.5px;font-weight:700">bottom-left: 3 − 4 → −1<animate attributeName="opacity" dur="8s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3;0.5;0.8" values="0;0;1;0"/></text>
<text x="450" y="96" text-anchor="start" opacity="0" style="fill:var(--fg);font-size:11.5px;font-weight:700">bottom-right: 2 − 6 → −4<animate attributeName="opacity" dur="8s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3;0.5;0.8" values="0;0;0;1"/></text>
<text x="450" y="72" text-anchor="start" style="fill:var(--muted);font-size:10.5px;font-weight:400">window sum, left column minus right column:</text>
<text x="450" y="124" text-anchor="start" style="fill:var(--fg-2);font-size:11px;font-weight:400">output size = (4 − 3 + 0) / 1 + 1 = 2</text>
<text x="450" y="140" text-anchor="start" style="fill:var(--muted);font-size:10.5px;font-weight:400">the same 9 weights are used at every position</text>
</svg>
<p class="fig-cap">The vertical-edge example: a 3 × 3 window slides over the 4 × 4 image with stride 1 and no padding; each position gives one output number. The window cycles through the four positions.</p>
</div>

### 8.2.3 Depth

For an input of depth $D_1$ (e.g. 3 for RGB), every filter is $F\times F\times D_1$: it always spans the **full depth**. One filter produces **one** 2-D feature map. $K$ filters stacked give an output of depth $K$.

<div class="fig" role="img" aria-label="Convolution depth">
<svg viewBox="0 0 700 164" width="700" style="font-family:var(--font)" aria-hidden="true">
<polygon points="20,38 50,20 120,20 90,38" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.3;opacity:1"/>
<polygon points="90,38 120,20 120,90 90,108" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.3;opacity:0.8"/>
<rect x="20" y="38" width="70" height="70" rx="0" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="65" y="144" text-anchor="middle" style="fill:var(--blue-ink);font-size:10.5px;font-weight:700">input  W₁ × H₁ × D₁</text>
<text x="122" y="26" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">D₁</text>
<line x1="150" y1="76" x2="201.8" y2="76" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="206,76 200,78.9 200,73.1" style="fill:var(--line-strong)"/>
<text x="178" y="66" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:700">K filters</text>
<polygon points="220,24 250,6 274,6 244,24" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.3;opacity:1"/>
<polygon points="244,24 274,6 274,30 244,48" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.3;opacity:0.8"/>
<rect x="220" y="24" width="24" height="24" rx="0" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<polygon points="220,62 250,44 274,44 244,62" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.3;opacity:1"/>
<polygon points="244,62 274,44 274,68 244,86" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.3;opacity:0.8"/>
<rect x="220" y="62" width="24" height="24" rx="0" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.5"/>
<polygon points="220,100 250,82 274,82 244,100" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.3;opacity:1"/>
<polygon points="244,100 274,82 274,106 244,124" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.3;opacity:0.8"/>
<rect x="220" y="100" width="24" height="24" rx="0" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.5"/>
<text x="250" y="144" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:700">each F × F × D₁</text>
<text x="250" y="157" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">(full input depth)</text>
<line x1="312" y1="76" x2="383.8" y2="76" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="388,76 382,78.9 382,73.1" style="fill:var(--line-strong)"/>
<text x="350" y="66" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:700">one map each</text>
<polygon points="442,38 450,33 506,33 498,38" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.3;opacity:0.95"/>
<polygon points="498,38 506,33 506,89 498,94" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.3;opacity:0.76"/>
<rect x="442" y="38" width="56" height="56" rx="0" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.5"/>
<polygon points="426,46 434,41 490,41 482,46" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.3;opacity:0.95"/>
<polygon points="482,46 490,41 490,97 482,102" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.3;opacity:0.76"/>
<rect x="426" y="46" width="56" height="56" rx="0" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.5"/>
<polygon points="410,54 418,49 474,49 466,54" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.3;opacity:0.95"/>
<polygon points="466,54 474,49 474,105 466,110" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.3;opacity:0.76"/>
<rect x="410" y="54" width="56" height="56" rx="0" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="458" y="144" text-anchor="middle" style="fill:var(--green-ink);font-size:10.5px;font-weight:700">output  W₂ × H₂ × K</text>
<text x="630" y="76" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">depth = number of filters,</text>
<text x="630" y="90" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">never the input depth</text>
</svg>
<p class="fig-cap">Every filter spans the full input depth and produces one 2-D feature map; K filters stacked give an output of depth K.</p>
</div>

---

## 8.3 Relation between input size, output size and filter size (padding, stride)

### 8.3.1 [Derivation] The output-size formula

Pad the input with $P$ zeros on each side: width $W_1+2P$. A filter of width $F$ can start at positions $0,S,2S,\dots$ as long as it fits, i.e. start $\le W_1+2P-F$. The number of starting positions is
$$\boxed{W_2=\frac{W_1-F+2P}{S}+1,\qquad H_2=\frac{H_1-F+2P}{S}+1,\qquad D_2=K}$$
(take the floor if the division is not exact).

| Special case | Result |
|---|---|
| "same" output size with $S=1$ | $P=\frac{F-1}{2}$ ($F=3\Rightarrow P=1$, $F=5\Rightarrow P=2$, $F=7\Rightarrow P=3$) |
| no padding, $S=1$ | each layer shrinks by $F-1$ |
| stride 2 | output roughly halves |

### 8.3.2 [Exam] Quiz 2 and end-term, solved

| Question | Working | Answer |
|---|---|---|
| $48\times48\times3$, $7\times7$ kernel, $S=1$: padding for same size | $\frac{48-7+2P}{1}+1=48\Rightarrow2P=6$ | $P=$ **3** |
| same input, $P=0$, $S=1$, $K=4$: output shape | $\frac{48-7}{1}+1=42$; depth $=K$ | **$42\times42\times4$** |
| parameters of that layer | $4\times(7\cdot7\cdot3+1)=4\times148$ | **592** |
| $300\times300\times6$, ten $15\times15\times6$ kernels, $P=0$, output $96\times96\times10$: stride | $\frac{300-15}{S}+1=96\Rightarrow285/S=95$ | $S=$ **3** |

**[!] Trap.** The output depth is the number of **filters**, never the input depth (the $42\times42\times3$ option is wrong).

---

## 8.4 Convolutional neural networks: sparse connectivity and weight sharing

### 8.4.1 Counting

$$\boxed{\#\text{params}=K\,(F\cdot F\cdot D_1+1)}$$
($F\cdot F\cdot D_1$ weights per filter plus one bias per filter.) It does **not** depend on the image size.

**[Ex] Conv vs fully connected.** $32\times32\times3$ input to a $28\times28\times6$ output.

| Layer | Parameters |
|---|---|
| fully connected | $3072\times4704\approx14.45$ million |
| six $5\times5\times3$ filters | $6\times(75+1)=456$ |

### 8.4.2 Why it works

- **Sparse connectivity:** each output looks at only an $F\times F$ patch (local structure: neighbouring pixels are related).
- **Weight sharing:** the same filter is applied everywhere (a feature useful in one corner is useful in another).
- **Receptive field grows with depth:** a unit in layer 2 sees $3\times3$ units of layer 1, each of which sees $3\times3$ pixels, so it sees a $5\times5$ patch of the image. Deep layers see large regions while every layer stays local.

<div class="fig" role="img" aria-label="Receptive field and weight sharing">
<svg viewBox="0 0 700 172" width="700" style="font-family:var(--font)" aria-hidden="true">
<line x1="144" y1="24" x2="106" y2="66" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="144" y1="24" x2="144" y2="66" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="144" y1="24" x2="182" y2="66" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="182" y1="24" x2="144" y2="66" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="182" y1="24" x2="182" y2="66" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="182" y1="24" x2="220" y2="66" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="220" y1="24" x2="182" y2="66" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="220" y1="24" x2="220" y2="66" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="220" y1="24" x2="258" y2="66" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="106" y1="66" x2="68" y2="108" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="106" y1="66" x2="106" y2="108" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="106" y1="66" x2="144" y2="108" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="144" y1="66" x2="106" y2="108" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="144" y1="66" x2="144" y2="108" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="144" y1="66" x2="182" y2="108" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="182" y1="66" x2="144" y2="108" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="182" y1="66" x2="182" y2="108" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="182" y1="66" x2="220" y2="108" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="220" y1="66" x2="182" y2="108" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="220" y1="66" x2="220" y2="108" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="220" y1="66" x2="258" y2="108" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="258" y1="66" x2="220" y2="108" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="258" y1="66" x2="258" y2="108" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="258" y1="66" x2="296" y2="108" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="68" y1="108" x2="30" y2="150" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="68" y1="108" x2="68" y2="150" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="68" y1="108" x2="106" y2="150" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="106" y1="108" x2="68" y2="150" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="106" y1="108" x2="106" y2="150" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="106" y1="108" x2="144" y2="150" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="144" y1="108" x2="106" y2="150" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="144" y1="108" x2="144" y2="150" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="144" y1="108" x2="182" y2="150" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="182" y1="108" x2="144" y2="150" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="182" y1="108" x2="182" y2="150" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="182" y1="108" x2="220" y2="150" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="220" y1="108" x2="182" y2="150" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="220" y1="108" x2="220" y2="150" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="220" y1="108" x2="258" y2="150" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="258" y1="108" x2="220" y2="150" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="258" y1="108" x2="258" y2="150" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="258" y1="108" x2="296" y2="150" style="stroke:var(--green-ink);stroke-width:1.6;stroke-linecap:round"/>
<line x1="296" y1="108" x2="258" y2="150" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="296" y1="108" x2="296" y2="150" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="296" y1="108" x2="334" y2="150" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<circle cx="144" cy="24" r="7" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1.2"/>
<circle cx="182" cy="24" r="7" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.8"/>
<circle cx="220" cy="24" r="7" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1.2"/>
<circle cx="106" cy="66" r="7" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1.2"/>
<circle cx="144" cy="66" r="7" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.8"/>
<circle cx="182" cy="66" r="7" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.8"/>
<circle cx="220" cy="66" r="7" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.8"/>
<circle cx="258" cy="66" r="7" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1.2"/>
<circle cx="68" cy="108" r="7" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1.2"/>
<circle cx="106" cy="108" r="7" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.8"/>
<circle cx="144" cy="108" r="7" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.8"/>
<circle cx="182" cy="108" r="7" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.8"/>
<circle cx="220" cy="108" r="7" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.8"/>
<circle cx="258" cy="108" r="7" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.8"/>
<circle cx="296" cy="108" r="7" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1.2"/>
<circle cx="30" cy="150" r="7" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1.2"/>
<circle cx="68" cy="150" r="7" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.8"/>
<circle cx="106" cy="150" r="7" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.8"/>
<circle cx="144" cy="150" r="7" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.8"/>
<circle cx="182" cy="150" r="7" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.8"/>
<circle cx="220" cy="150" r="7" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.8"/>
<circle cx="258" cy="150" r="7" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.8"/>
<circle cx="296" cy="150" r="7" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.8"/>
<circle cx="334" cy="150" r="7" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1.2"/>
<text x="350" y="28" text-anchor="start" style="fill:var(--muted);font-size:10.5px;font-weight:400">conv 3</text>
<text x="350" y="70" text-anchor="start" style="fill:var(--muted);font-size:10.5px;font-weight:400">conv 2</text>
<text x="350" y="112" text-anchor="start" style="fill:var(--muted);font-size:10.5px;font-weight:400">conv 1</text>
<text x="350" y="154" text-anchor="start" style="fill:var(--muted);font-size:10.5px;font-weight:400">input</text>
<text x="12" y="22" text-anchor="start" style="fill:var(--green-ink);font-size:10.5px;font-weight:700">top unit sees</text>
<text x="12" y="35" text-anchor="start" style="fill:var(--green-ink);font-size:10.5px;font-weight:700">7 inputs</text>
<text x="584" y="16" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">parameters, 32×32×3 → 28×28×6</text>
<text x="500" y="57" text-anchor="end" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">fully connected</text>
<rect x="508" y="40" width="114.6" height="24" rx="4" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.5"/>
<text x="628.6" y="57" text-anchor="start" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">14,450,000</text>
<text x="500" y="101" text-anchor="end" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">6 conv filters 5×5×3</text>
<rect x="508" y="84" width="42.5" height="24" rx="4" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="556.5" y="101" text-anchor="start" style="fill:var(--green-ink);font-size:10.5px;font-weight:700">456</text>
<text x="584" y="150" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">log scale: ≈ 31,000× fewer</text>
</svg>
<p class="fig-cap">Left: three stacked 3-wide layers (1-D for clarity): every unit is local, yet the top unit depends on 7 inputs; n stacked 3 × 3 layers see (2n + 1) × (2n + 1). Right: sharing one small filter everywhere slashes the parameter count.</p>
</div>

---

## 8.5 Convolutional neural networks (contd.): pooling, parameter counts and backprop

### 8.5.1 Pooling

Summarise each small window; applied to each depth slice separately; **no parameters**. Output size $\frac{W_1-F}{S}+1$ (floor), depth unchanged.

**[Ex]** $2\times2$ pooling, stride 2, on $\begin{bmatrix}1&3&2&1\\4&6&5&0\\3&1&1&2\\0&2&4&8\end{bmatrix}$:

| Window | values | max | average |
|---|---|---|---|
| top-left | 1, 3, 4, 6 | 6 | 3.5 |
| top-right | 2, 1, 5, 0 | 5 | 2 |
| bottom-left | 3, 1, 0, 2 | 3 | 1.5 |
| bottom-right | 1, 2, 4, 8 | 8 | 3.75 |

Max pooling: $\begin{bmatrix}6&5\\3&8\end{bmatrix}$; average pooling: $\begin{bmatrix}3.5&2\\1.5&3.75\end{bmatrix}$. Pooling gives a little **translation invariance** (a feature shifted by one pixel often lands in the same window).

<div class="fig" role="img" aria-label="Max and average pooling">
<svg viewBox="0 0 700 158" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="80" y="14" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">input 4 × 4</text>
<rect x="20" y="20" width="28" height="28" rx="3" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="34" y="39" text-anchor="middle" style="fill:var(--green-ink);font-size:11px;font-weight:400">1</text>
<rect x="50" y="20" width="28" height="28" rx="3" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="64" y="39" text-anchor="middle" style="fill:var(--green-ink);font-size:11px;font-weight:400">3</text>
<rect x="80" y="20" width="28" height="28" rx="3" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="94" y="39" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:400">2</text>
<rect x="110" y="20" width="28" height="28" rx="3" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="124" y="39" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:400">1</text>
<rect x="20" y="50" width="28" height="28" rx="3" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="34" y="69" text-anchor="middle" style="fill:var(--green-ink);font-size:11px;font-weight:400">4</text>
<rect x="50" y="50" width="28" height="28" rx="3" style="fill:var(--green);stroke:var(--green-ink);stroke-width:2.4"/>
<text x="64" y="69" text-anchor="middle" style="fill:var(--green-ink);font-size:11px;font-weight:700">6</text>
<rect x="80" y="50" width="28" height="28" rx="3" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:2.4"/>
<text x="94" y="69" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">5</text>
<rect x="110" y="50" width="28" height="28" rx="3" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="124" y="69" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:400">0</text>
<rect x="20" y="80" width="28" height="28" rx="3" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:2.4"/>
<text x="34" y="99" text-anchor="middle" style="fill:var(--yellow-ink);font-size:11px;font-weight:700">3</text>
<rect x="50" y="80" width="28" height="28" rx="3" style="fill:var(--yellow);stroke:var(--line-strong);stroke-width:1"/>
<text x="64" y="99" text-anchor="middle" style="fill:var(--yellow-ink);font-size:11px;font-weight:400">1</text>
<rect x="80" y="80" width="28" height="28" rx="3" style="fill:var(--red);stroke:var(--line-strong);stroke-width:1"/>
<text x="94" y="99" text-anchor="middle" style="fill:var(--red-ink);font-size:11px;font-weight:400">1</text>
<rect x="110" y="80" width="28" height="28" rx="3" style="fill:var(--red);stroke:var(--line-strong);stroke-width:1"/>
<text x="124" y="99" text-anchor="middle" style="fill:var(--red-ink);font-size:11px;font-weight:400">2</text>
<rect x="20" y="110" width="28" height="28" rx="3" style="fill:var(--yellow);stroke:var(--line-strong);stroke-width:1"/>
<text x="34" y="129" text-anchor="middle" style="fill:var(--yellow-ink);font-size:11px;font-weight:400">0</text>
<rect x="50" y="110" width="28" height="28" rx="3" style="fill:var(--yellow);stroke:var(--line-strong);stroke-width:1"/>
<text x="64" y="129" text-anchor="middle" style="fill:var(--yellow-ink);font-size:11px;font-weight:400">2</text>
<rect x="80" y="110" width="28" height="28" rx="3" style="fill:var(--red);stroke:var(--line-strong);stroke-width:1"/>
<text x="94" y="129" text-anchor="middle" style="fill:var(--red-ink);font-size:11px;font-weight:400">4</text>
<rect x="110" y="110" width="28" height="28" rx="3" style="fill:var(--red);stroke:var(--red-ink);stroke-width:2.4"/>
<text x="124" y="129" text-anchor="middle" style="fill:var(--red-ink);font-size:11px;font-weight:700">8</text>
<rect x="18" y="18" width="62" height="62" rx="5" style="fill:none;stroke:var(--fg);stroke-width:2.2"><animate attributeName="x" dur="8s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3;0.5;0.8" values="18;78;18;78"/><animate attributeName="y" dur="8s" repeatCount="indefinite" calcMode="discrete" keyTimes="0;0.3;0.5;0.8" values="18;18;78;78"/></rect>
<line x1="150" y1="74" x2="191.8" y2="74" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="196,74 190,76.9 190,71.1" style="fill:var(--line-strong)"/>
<text x="248" y="14" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">max pooling</text>
<rect x="206" y="28" width="42" height="42" rx="5" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="227" y="53" text-anchor="middle" style="fill:var(--green-ink);font-size:12px;font-weight:700">6</text>
<rect x="250" y="28" width="42" height="42" rx="5" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="271" y="53" text-anchor="middle" style="fill:var(--blue-ink);font-size:12px;font-weight:700">5</text>
<rect x="206" y="72" width="42" height="42" rx="5" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.5"/>
<text x="227" y="97" text-anchor="middle" style="fill:var(--yellow-ink);font-size:12px;font-weight:700">3</text>
<rect x="250" y="72" width="42" height="42" rx="5" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.5"/>
<text x="271" y="97" text-anchor="middle" style="fill:var(--red-ink);font-size:12px;font-weight:700">8</text>
<text x="388" y="14" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">average pooling</text>
<rect x="346" y="28" width="42" height="42" rx="5" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="367" y="53" text-anchor="middle" style="fill:var(--green-ink);font-size:12px;font-weight:700">3.5</text>
<rect x="390" y="28" width="42" height="42" rx="5" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="411" y="53" text-anchor="middle" style="fill:var(--blue-ink);font-size:12px;font-weight:700">2</text>
<rect x="346" y="72" width="42" height="42" rx="5" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.5"/>
<text x="367" y="97" text-anchor="middle" style="fill:var(--yellow-ink);font-size:12px;font-weight:700">1.5</text>
<rect x="390" y="72" width="42" height="42" rx="5" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.5"/>
<text x="411" y="97" text-anchor="middle" style="fill:var(--red-ink);font-size:12px;font-weight:700">3.75</text>
<text x="480" y="52" text-anchor="start" style="fill:var(--fg);font-size:11.5px;font-weight:700">no parameters</text>
<text x="480" y="70" text-anchor="start" style="fill:var(--muted);font-size:10.5px;font-weight:400">2 × 2 window, stride 2, per depth slice</text>
<text x="480" y="94" text-anchor="start" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">size: ⌊(W₁ − F)/S⌋ + 1</text>
<text x="480" y="108" text-anchor="start" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">15 → ⌊(15 − 2)/2⌋ + 1 = 7</text>
<text x="480" y="132" text-anchor="start" style="fill:var(--muted);font-size:10.5px;font-weight:400">a feature shifted by one pixel often</text>
<text x="480" y="145" text-anchor="start" style="fill:var(--muted);font-size:10.5px;font-weight:400">lands in the same window</text>
</svg>
<p class="fig-cap">The pooling example: each 2 × 2 window of the input (outlined square cycles through them) gives one number. Bold cells are the maxima.</p>
</div>

### 8.5.2 [Exam] End-term: total parameters of a small CNN

Input $32\times32\times3$ → Conv1 (16 filters $3\times3$, $S=1$, $P=0$) → MaxPool $2\times2$/2 → Conv2 (32 filters $3\times3$, $S=1$, $P=0$) → MaxPool $2\times2$/2 → FC 64 → output 10.

| Layer | Output shape | Parameters |
|---|---|---|
| Conv1 | $30\times30\times16$ | $16(3\cdot3\cdot3+1)=448$ |
| MaxPool | $15\times15\times16$ | 0 |
| Conv2 | $13\times13\times32$ | $32(3\cdot3\cdot16+1)=4640$ |
| MaxPool | $\lfloor13/2\rfloor=6$: $6\times6\times32=1152$ | 0 |
| FC | 64 | $64(1152+1)=73{,}792$ |
| Output | 10 | $10(64+1)=650$ |
| **Total** | | **79,530** |

**[!] Traps:** the conv2 filter depth is 16 (the previous layer's depth), not 3; the pool after a 13-wide map floors to 6; the FC layer holds 93% of all parameters.

### 8.5.3 Backpropagation through a convolution

#### Rule

A convolution is a fully connected layer with most weights forced to 0 and the rest **shared**. A shared weight's gradient is the **sum** of its contributions at every position where it was used:
$$\frac{\partial\mathcal L}{\partial w_{ab}}=\sum_{i,j}\frac{\partial\mathcal L}{\partial o_{ij}}\cdot\underbrace{f'(z_{ij})}_{\text{activation}}\cdot\underbrace{I_{i+a,\,j+b}}_{\text{input under }w_{ab}}.$$
A weight gets **zero** gradient if it only ever sits on zero inputs, or only on positions where ReLU is off.

### 8.5.4 [Exam] Quiz 2, solved

$I=\begin{bmatrix}0&0&0\\0&0&0\\1&1&1\end{bmatrix}$, filter $\begin{bmatrix}w_1&w_2\\w_3&w_4\end{bmatrix}$, $S=1$, $P=0$, ReLU after, no bias.

| Line | Calculation | Result |
|---|---|---|
| 1 | $z_{11}=z_{12}=$ (top two rows are all 0) | 0 |
| 2 | $z_{21}=z_{22}=w_1\cdot0+w_2\cdot0+w_3\cdot1+w_4\cdot1$ | $w_3+w_4>0$ |
| 3 | inputs under $w_1,w_2$ at every position | always 0 ⇒ gradient **0** |
| 4 | inputs under $w_3,w_4$ in the bottom row of outputs | 1 ⇒ can be non-zero |
| 5 | non-zero gradient possible for | **$w_3,\ w_4$** |
| 6 | $\frac{\partial\mathcal L}{\partial w_3}=\sum_{ij}\frac{\partial\mathcal L}{\partial o_{ij}}f'(z_{ij})I_{\cdot}$ with all $\frac{\partial\mathcal L}{\partial o_{ij}}=1$ | $0+0+1\cdot1\cdot1+1\cdot1\cdot1=$ **2** |

### 8.5.5 [Ex] A variant with ReLU switching some positions off

$I=\begin{bmatrix}1&0&2\\0&0&0\\3&1&0\end{bmatrix}$, $K=\begin{bmatrix}1&-1\\1&1\end{bmatrix}$, ReLU, all $\partial\mathcal L/\partial o_{ij}=1$.

| Line | Calculation | Result |
|---|---|---|
| 1 | $z=\begin{bmatrix}1&-2\\4&1\end{bmatrix}$ | top-right position is off (ReLU' = 0) |
| 2 | sum the input patches of the three active positions: $\begin{bmatrix}1&0\\0&0\end{bmatrix}+\begin{bmatrix}0&0\\3&1\end{bmatrix}+\begin{bmatrix}0&0\\1&0\end{bmatrix}$ | $\nabla K=\begin{bmatrix}1&0\\4&1\end{bmatrix}$ |

### 8.5.6 [Exam] Forward and backward through conv → pool → sigmoid

A favourite 10-mark question chains a convolution, a pooling layer and a sigmoid, then asks for the forward values and one kernel gradient. The routing rules:

| Layer | Forward | Backward (what each input receives) |
|---|---|---|
| sum / linear | $\hat y=\sum$ elements | 1 to every element |
| max pool | max of the window | **all** of the upstream gradient to the **arg-max** cell, 0 to the rest |
| average pool ($k\times k$) | mean of the window | $1/k^2$ of the upstream gradient to every cell |
| ReLU | $\max(0,a)$ | pass where $a>0$, block where $a\le0$ |
| sigmoid | $\sigma(a)$ | multiply by $\sigma(a)(1-\sigma(a))$ |
| conv weight $K_{ab}$ | $A_{ij}=\sum_{a,b}K_{ab}X_{i+a,j+b}$ | $\frac{\partial\mathcal L}{\partial K_{ab}}=\sum_{i,j}\frac{\partial\mathcal L}{\partial A_{ij}}X_{i+a,j+b}$ |

**[Ex] Max pool.** $X=\begin{bmatrix}1&0&2&1\\0&1&0&2\\1&2&1&0\\0&1&0&1\end{bmatrix}$, $K=\begin{bmatrix}1&0&-1\\0&1&0\\-1&0&1\end{bmatrix}$, stride 1, then a $2\times2$ max pool over the whole $2\times2$ map, then $\hat y=\sigma(\cdot)$.

<div class="fig" role="img" aria-label="Forward and backward pass through convolution, max pooling and a sigmoid">
<svg viewBox="0 0 700 210" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="80" y="33" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">input X</text>
<rect x="20" y="40" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="35" y="59" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">1</text>
<rect x="50" y="40" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="65" y="59" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="80" y="40" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="95" y="59" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">2</text>
<rect x="110" y="40" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="125" y="59" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">1</text>
<rect x="20" y="70" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="35" y="89" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">0</text>
<rect x="50" y="70" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="65" y="89" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="80" y="70" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="95" y="89" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">0</text>
<rect x="110" y="70" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="125" y="89" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">2</text>
<rect x="20" y="100" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="35" y="119" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="50" y="100" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="65" y="119" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">2</text>
<rect x="80" y="100" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="95" y="119" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="110" y="100" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="125" y="119" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="20" y="130" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="35" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">0</text>
<rect x="50" y="130" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="65" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="80" y="130" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="95" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">0</text>
<rect x="110" y="130" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="125" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">1</text>
<text x="158" y="105" text-anchor="middle" style="fill:var(--fg);font-size:20px;font-weight:700">⊛</text>
<text x="222" y="48" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">kernel K</text>
<rect x="180" y="55" width="28" height="28" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="194" y="73" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">1</text>
<rect x="208" y="55" width="28" height="28" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="222" y="73" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="236" y="55" width="28" height="28" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="250" y="73" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">-1</text>
<rect x="180" y="83" width="28" height="28" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="194" y="101" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="208" y="83" width="28" height="28" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="222" y="101" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">1</text>
<rect x="236" y="83" width="28" height="28" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="250" y="101" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="180" y="111" width="28" height="28" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="194" y="129" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">-1</text>
<rect x="208" y="111" width="28" height="28" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="222" y="129" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="236" y="111" width="28" height="28" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="250" y="129" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">1</text>
<line x1="272" y1="97" x2="296.5" y2="97" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="300,97 293,93.5 293,100.5" style="fill:var(--line-strong)"/>
<text x="342" y="63" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">A = X ⊛ K</text>
<rect x="310" y="70" width="32" height="32" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="326" y="90" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="342" y="70" width="32" height="32" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="358" y="90" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">-3</text>
<rect x="310" y="102" width="32" height="32" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="326" y="122" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">2</text>
<rect x="342" y="102" width="32" height="32" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="358" y="122" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<line x1="380" y1="102" x2="404.5" y2="102" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="408,102 401,98.5 401,105.5" style="fill:var(--line-strong)"/>
<rect x="412" y="80" width="98" height="46" rx="8" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="461" y="100.8" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">max-pool</text>
<text x="461" y="115.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">max(A) = 2</text>
<line x1="510" y1="102" x2="534.5" y2="102" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="538,102 531,98.5 531,105.5" style="fill:var(--line-strong)"/>
<rect x="542" y="80" width="140" height="46" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="612" y="100.8" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">ŷ = σ(2) = 0.881</text>
<text x="612" y="115.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">σ′(2) = 0.105</text>
<text x="350" y="190" text-anchor="middle" style="fill:var(--red-ink);font-size:11.5px;font-weight:600">backward: ∂ŷ/∂K = 0.105 × (highlighted 3 × 3 patch of X) → ∂ŷ/∂K₀₀ = 0.105 × 0 = 0</text>
</svg>
<p class="fig-cap">Forward: the 3 × 3 kernel K on the 4 × 4 input X gives the 2 × 2 map A; max pooling keeps 2 (bottom-left); ŷ = σ(2) = 0.881. Backward: the whole gradient goes to the arg-max position only, so ∂ŷ/∂K is σ′(2) = 0.105 times the input patch under that position (highlighted). Its top-left pixel is 0, so ∂ŷ/∂K₀₀ = 0.</p>
</div>

| Line | Calculation | Result |
|---|---|---|
| 1 | output size $(4-3)/1+1$ | $2\times2$ |
| 2 | $A_{00}=1\cdot1+0\cdot(-1)\cdots$ (top-left patch $\odot K$, summed) | 0 |
| 3 | $A_{01}$ (top-right patch) | $-3$ |
| 4 | $A_{10}$ (bottom-left patch) | 2 |
| 5 | $A_{11}$ (bottom-right patch) | 0 |
| 6 | max pool | 2 (position $(1,0)$) |
| 7 | $\hat y=\sigma(2)$ | **0.881** |
| 8 | $\partial\hat y/\partial A_{10}=\sigma(2)(1-\sigma(2))$; other $A_{ij}$ get 0 | 0.105 |
| 9 | $\partial\hat y/\partial K_{ab}=0.105\cdot X_{1+a,\,b}$ (patch under position $(1,0)$) | $0.105\times\begin{bmatrix}0&1&0\\1&2&1\\0&1&0\end{bmatrix}$ |
| 10 | $\partial\hat y/\partial K_{00}=0.105\times X_{10}=0.105\times0$ | **0** |

**[Ex] Average pool variant.** Same $A$, but average pooling and the loss $\mathcal L=\frac12(\hat y-1)^2$ with $\hat y=\sigma(\bar A)$.

| Line | Calculation | Result |
|---|---|---|
| 1 | $\bar A=(0-3+2+0)/4$ | $-0.25$ |
| 2 | $\hat y=\sigma(-0.25)$ | 0.4378 |
| 3 | $\mathcal L=\frac12(0.4378-1)^2$ | 0.1580 |
| 4 | $\partial\mathcal L/\partial\bar A=(\hat y-1)\,\hat y(1-\hat y)$ | $-0.5622\times0.2461=-0.1384$ |
| 5 | each $A_{ij}$ receives $\frac14$ of it | $-0.0346$ |
| 6 | $\partial\mathcal L/\partial K_{00}=-0.0346\times(X_{00}+X_{01}+X_{10}+X_{11})=-0.0346\times2$ | **−0.0692** |

<div class="fig" role="img" aria-label="How max pooling and average pooling route the gradient">
<svg viewBox="0 0 700 196" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="90" y="33" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">feature map H</text>
<rect x="30" y="40" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="45" y="59" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">3</text>
<rect x="60" y="40" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="75" y="59" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">1</text>
<rect x="90" y="40" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="105" y="59" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="120" y="40" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="135" y="59" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">2</text>
<rect x="30" y="70" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="45" y="89" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">2</text>
<rect x="60" y="70" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="75" y="89" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="90" y="70" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="105" y="89" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">4</text>
<rect x="120" y="70" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="135" y="89" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">1</text>
<rect x="30" y="100" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="45" y="119" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">1</text>
<rect x="60" y="100" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="75" y="119" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">1</text>
<rect x="90" y="100" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="105" y="119" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">2</text>
<rect x="120" y="100" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="135" y="119" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">5</text>
<rect x="30" y="130" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="45" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="60" y="130" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="75" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">2</text>
<rect x="90" y="130" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="105" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">3</text>
<rect x="120" y="130" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="135" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">1</text>
<text x="330" y="33" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">∂ŷ/∂H, max pool</text>
<rect x="270" y="40" width="30" height="30" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="285" y="59" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="300" y="40" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="315" y="59" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="330" y="40" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="345" y="59" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="360" y="40" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="375" y="59" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="270" y="70" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="285" y="89" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="300" y="70" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="315" y="89" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="330" y="70" width="30" height="30" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="345" y="89" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="360" y="70" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="375" y="89" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="270" y="100" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="285" y="119" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="300" y="100" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="315" y="119" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="330" y="100" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="345" y="119" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="360" y="100" width="30" height="30" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="375" y="119" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="270" y="130" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="285" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="300" y="130" width="30" height="30" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="315" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="330" y="130" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="345" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="360" y="130" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="375" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<text x="570" y="33" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">∂ŷ/∂H, average pool</text>
<rect x="510" y="40" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="525" y="59" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">¼</text>
<rect x="540" y="40" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="555" y="59" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">¼</text>
<rect x="570" y="40" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="585" y="59" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">¼</text>
<rect x="600" y="40" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="615" y="59" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">¼</text>
<rect x="510" y="70" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="525" y="89" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">¼</text>
<rect x="540" y="70" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="555" y="89" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">¼</text>
<rect x="570" y="70" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="585" y="89" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">¼</text>
<rect x="600" y="70" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="615" y="89" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">¼</text>
<rect x="510" y="100" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="525" y="119" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">¼</text>
<rect x="540" y="100" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="555" y="119" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">¼</text>
<rect x="570" y="100" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="585" y="119" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">¼</text>
<rect x="600" y="100" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="615" y="119" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">¼</text>
<rect x="510" y="130" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="525" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">¼</text>
<rect x="540" y="130" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="555" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">¼</text>
<rect x="570" y="130" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="585" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">¼</text>
<rect x="600" y="130" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="615" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">¼</text>
<text x="90" y="182" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">max of each 2×2 window shaded</text>
<text x="330" y="182" text-anchor="middle" style="fill:var(--green-ink);font-size:10.5px;font-weight:600">∂ŷ/∂H₀₀ = 1 (3 is its window's max)</text>
<text x="570" y="182" text-anchor="middle" style="fill:var(--fg-2);font-size:10.5px;font-weight:600">every cell gets 1/k² = 1/4</text>
</svg>
<p class="fig-cap">An upstream gradient of 1 arrives at each pooled output. Max pooling sends all of it to the arg-max cell of its window and 0 to the other three. Average pooling (2 × 2) splits it evenly: 1/4 to every cell. A ReLU before the pool would further block cells whose pre-activation was negative.</p>
</div>

> [!WARNING]
> **Max-pool trap.** "∂L/∂H₀₀" is the full upstream gradient (often 1) **only if** $H_{00}$ is the maximum of its window. If another cell of that window is larger, the answer is 0.

### 8.5.7 [Exam] Quick shape and count questions

| Question type | Recipe | Example |
|---|---|---|
| find the stride | solve $\lfloor(W-F+2P)/S\rfloor+1=W_2$ | MRI $500\times500\times10$, 5 filters $20\times20$, output 241: $(500-20)/S=240\Rightarrow S=$ **2** |
| parameters, no bias | $F\cdot F\cdot D_{in}\cdot K$ | $20\cdot20\cdot10\cdot5=$ **20,000** |
| "same" padding, $S=1$ | $P=(F-1)/2$ | $7\times7$ ⇒ $P=3$ |
| does a bigger image change the parameters? | no: only $F$, $D_{in}$, $K$ | $64\times64$ vs $128\times128$ input: same weights, bigger maps |
| feature-map **volume** | $W_2\times H_2\times K$ (not parameters!) | $42\times42\times4=7056$ values |
| 1-D convolution | slide, multiply, add | $x=(1,2,0,-1,3,1)$, $k=(1,-1)$: outputs $-1,2,1,-4,2$, sum **0** |

**[Exam] Conv vs fully connected.** "Which layer has fewer parameters for the same output?" Always the conv layer, because of sharing. For an $n$-pixel input and $m$ outputs a FC layer costs $n\cdot m$; a conv layer costs $F^2D_{in}K$ whatever $n$ is.

---

## 8.6 CNNs: success stories on ImageNet (LeNet, AlexNet, ZF-Net, VGGNet)

ImageNet (ILSVRC) top-5 error, as on the classic chart: AlexNet 16.4% (2012) → ZF-Net 11.7% (2013) → VGG 7.3% and GoogLeNet 6.7% (2014) → ResNet 3.6% (2015).

<div class="fig" role="img" aria-label="Architectures compared">
<svg viewBox="0 0 700 192" width="700" style="font-family:var(--font)" aria-hidden="true">
<line x1="46" y1="160" x2="308" y2="160" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="123.9" x2="308" y2="123.9" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="87.8" x2="308" y2="87.8" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="51.7" x2="308" y2="51.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="30" x2="46" y2="160" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="46" y1="160" x2="308" y2="160" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="40" y="163.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="40" y="127.4" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">5</text>
<text x="40" y="91.3" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">10</text>
<text x="40" y="55.2" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">15</text>
<text x="12" y="95" text-anchor="middle" transform="rotate(-90 12 95)" style="fill:var(--muted);font-size:10.5px;font-weight:400">top-5 error (%)</text>
<text x="177" y="16" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">ImageNet top-5 error</text>
<rect x="55.4" y="41.6" width="33.5" height="118.4" rx="3" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="72.2" y="37.6" text-anchor="middle" style="fill:var(--blue-ink);font-size:10px;font-weight:700">16.4</text>
<text x="72.2" y="173" text-anchor="middle" style="fill:var(--fg-2);font-size:9.5px;font-weight:400">AlexNet</text>
<text x="72.2" y="185" text-anchor="middle" style="fill:var(--muted);font-size:9.5px;font-weight:400">2012</text>
<rect x="107.8" y="75.5" width="33.5" height="84.5" rx="3" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="124.6" y="71.5" text-anchor="middle" style="fill:var(--blue-ink);font-size:10px;font-weight:700">11.7</text>
<text x="124.6" y="173" text-anchor="middle" style="fill:var(--fg-2);font-size:9.5px;font-weight:400">ZF-Net</text>
<text x="124.6" y="185" text-anchor="middle" style="fill:var(--muted);font-size:9.5px;font-weight:400">2013</text>
<rect x="160.2" y="107.3" width="33.5" height="52.7" rx="3" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="177" y="103.3" text-anchor="middle" style="fill:var(--blue-ink);font-size:10px;font-weight:700">7.3</text>
<text x="177" y="173" text-anchor="middle" style="fill:var(--fg-2);font-size:9.5px;font-weight:400">VGG</text>
<text x="177" y="185" text-anchor="middle" style="fill:var(--muted);font-size:9.5px;font-weight:400">2014</text>
<rect x="212.6" y="111.6" width="33.5" height="48.4" rx="3" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="229.4" y="107.6" text-anchor="middle" style="fill:var(--blue-ink);font-size:10px;font-weight:700">6.7</text>
<text x="229.4" y="173" text-anchor="middle" style="fill:var(--fg-2);font-size:9.5px;font-weight:400">GoogLeNet</text>
<text x="229.4" y="185" text-anchor="middle" style="fill:var(--muted);font-size:9.5px;font-weight:400">2014</text>
<rect x="265" y="134" width="33.5" height="26" rx="3" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="281.8" y="130" text-anchor="middle" style="fill:var(--green-ink);font-size:10px;font-weight:700">3.6</text>
<text x="281.8" y="173" text-anchor="middle" style="fill:var(--fg-2);font-size:9.5px;font-weight:400">ResNet</text>
<text x="281.8" y="185" text-anchor="middle" style="fill:var(--muted);font-size:9.5px;font-weight:400">2015</text>
<line x1="46" y1="123.2" x2="308" y2="123.2" style="stroke:var(--red-ink);stroke-width:1.4;stroke-linecap:round;stroke-dasharray:5 3"/>
<text x="313" y="122.2" text-anchor="start" style="fill:var(--red-ink);font-size:10px;font-weight:700">human</text>
<text x="313" y="134.2" text-anchor="start" style="fill:var(--red-ink);font-size:10px;font-weight:700">≈ 5.1%</text>
<text x="565" y="16" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">parameters (millions, log scale)</text>
<text x="472" y="45" text-anchor="end" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">LeNet-5</text>
<rect x="480" y="30" width="29.6" height="20" rx="4" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="515.6" y="45" text-anchor="start" style="fill:var(--blue-ink);font-size:10.5px;font-weight:700">0.06</text>
<text x="472" y="73" text-anchor="end" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">GoogLeNet</text>
<rect x="480" y="58" width="105.6" height="20" rx="4" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="591.6" y="73" text-anchor="start" style="fill:var(--green-ink);font-size:10.5px;font-weight:700">≈ 6</text>
<text x="472" y="101" text-anchor="end" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">AlexNet</text>
<rect x="480" y="86" width="144.1" height="20" rx="4" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="630.1" y="101" text-anchor="start" style="fill:var(--blue-ink);font-size:10.5px;font-weight:700">≈ 62</text>
<text x="472" y="129" text-anchor="end" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">ResNet-152</text>
<rect x="480" y="114" width="143.6" height="20" rx="4" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="629.6" y="129" text-anchor="start" style="fill:var(--green-ink);font-size:10.5px;font-weight:700">≈ 60</text>
<text x="472" y="157" text-anchor="end" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">VGG-16</text>
<rect x="480" y="142" width="157.3" height="20" rx="4" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="643.3" y="157" text-anchor="start" style="fill:var(--blue-ink);font-size:10.5px;font-weight:700">≈ 138</text>
</svg>
<p class="fig-cap">Left: ImageNet error fell every year from AlexNet to ResNet, which beat the commonly quoted human figure. Right: more depth did not mean more parameters; GoogLeNet and ResNet are far leaner than VGG.</p>
</div>

### 8.6.1 LeNet-5 (handwritten digits)

| Layer | Output | Parameters |
|---|---|---|
| input | $32\times32\times1$ | |
| C1: 6 filters $5\times5$ | $28\times28\times6$ | $6(25+1)=156$ |
| S2: pool $2\times2$/2 | $14\times14\times6$ | 0 |
| C3: 16 filters $5\times5\times6$ | $10\times10\times16$ | $16(150+1)=2416$ |
| S4: pool $2\times2$/2 | $5\times5\times16=400$ | 0 |
| F5: 120 | 120 | $120(401)=48{,}120$ |
| F6: 84 | 84 | $84(121)=10{,}164$ |
| output: 10 | 10 | $10(85)=850$ |
| total | | ≈ 61.7 K (≈ 60 K in the original, which connected C3 to only some S2 maps) |

The template every later CNN follows: **conv → pool → conv → pool → fully connected**.

### 8.6.2 AlexNet (2012)

| Layer | Output | Parameters |
|---|---|---|
| input | $227\times227\times3$ | |
| conv1: 96 @ $11\times11$, $S=4$ | $\frac{227-11}{4}+1=55$: $55\times55\times96$ | $96(363+1)=34{,}944$ |
| max pool $3\times3$, $S=2$ | $27\times27\times96$ | 0 |
| conv2: 256 @ $5\times5$, $P=2$ | $27\times27\times256$ | 614,656 |
| max pool $3\times3$/2 | $13\times13\times256$ | 0 |
| conv3: 384 @ $3\times3$, $P=1$ | $13\times13\times384$ | 885,120 |
| conv4: 384 @ $3\times3$, $P=1$ | $13\times13\times384$ | 1,327,488 |
| conv5: 256 @ $3\times3$, $P=1$ | $13\times13\times256$ | 884,992 |
| max pool $3\times3$/2 | $6\times6\times256=9216$ | 0 |
| FC6, FC7: 4096 each | 4096 | 37,752,832 and 16,781,312 |
| FC8: 1000 | 1000 | 4,097,000 |
| total | | ≈ 62.4 M (conv ≈ 3.7 M, FC ≈ 58.6 M) |

(Counted without the original two-GPU split, which halved some conv layers' connections; the method is what is tested.)

**What made it work:** ReLU instead of tanh, dropout in the FC layers, heavy data augmentation, overlapping max pooling, training on GPUs (plus local response normalisation, since dropped from practice).

### 8.6.3 ZF-Net (2013)

Same skeleton as AlexNet, tuned by **visualising** what each layer learned: first layer $7\times7$ filters with stride 2 (instead of $11\times11$, stride 4) to keep more fine detail, and more filters in conv3–conv5 (512, 1024, 512).

### 8.6.4 VGGNet (2014)

Only $3\times3$ convolutions (stride 1, padding 1) and $2\times2$ max pools (stride 2); 16 or 19 weight layers; about **138 M** parameters, most in the first FC layer ($7\cdot7\cdot512\cdot4096\approx102.8$ M).

**[Derivation] Why stack $3\times3$.** Two stacked $3\times3$ layers see a $5\times5$ patch; three see $7\times7$ (in general $n$ stacked $3\times3$ layers see $(2n+1)\times(2n+1)$). With $C$ channels in and out:

| Same receptive field | Weights | $C=64$ |
|---|---|---|
| one $5\times5$ | $25C^2$ | 102,400 |
| two $3\times3$ | $2\cdot9C^2=18C^2$ | 73,728 |
| one $7\times7$ | $49C^2$ | 200,704 |
| three $3\times3$ | $27C^2$ | 110,592 |

Fewer parameters **and** more non-linearities (a ReLU after each layer).

---

## 8.7 Image classification continued (GoogLeNet and ResNet)

### 8.7.1 GoogLeNet (2014): the inception module

**Problem:** which filter size is best at each layer? **Answer:** use $1\times1$, $3\times3$, $5\times5$ convolutions and $3\times3$ max pooling **in parallel** and concatenate their outputs along depth.
**Problem 2:** that is very expensive. **Fix: $1\times1$ convolutions** to shrink the depth first.

**[Intuition] A $1\times1$ convolution** looks at one pixel at a time but across **all** $D_1$ channels: it is a small fully connected layer applied at every pixel, mapping depth $D_1\to K$ (with a ReLU). It changes depth without touching width or height.

**[Ex] The bottleneck saves 10×.** Input $28\times28\times192$, want $28\times28\times32$ from a $5\times5$ conv (same padding).

| Route | Multiplications | Parameters |
|---|---|---|
| direct $5\times5\times192$, 32 filters | $28\cdot28\cdot32\cdot(5\cdot5\cdot192)=120.4$ M | $32(4800+1)=153{,}632$ |
| $1\times1$ to 16 channels, then $5\times5$ to 32 | $28\cdot28\cdot16\cdot192=2.4$ M + $28\cdot28\cdot32\cdot(5\cdot5\cdot16)=10.0$ M $=12.4$ M | $3088+12{,}832=15{,}920$ |

Other ideas: **global average pooling** at the end ($7\times7\times1024\to1024$) instead of a huge FC layer (which would need $7\cdot7\cdot1024\cdot1000\approx50$ M weights); auxiliary classifiers in the middle to inject gradient; 22 layers with about 12× fewer parameters than AlexNet.

<div class="fig" role="img" aria-label="Inception module">
<svg viewBox="0 0 700 152" width="700" style="font-family:var(--font)" aria-hidden="true">
<rect x="0" y="52" width="72" height="48" rx="8" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.5"/>
<text x="36" y="72.9" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:700">previous</text>
<text x="36" y="86.9" text-anchor="middle" style="fill:var(--fg-2);font-size:9.5px;font-weight:500">layer</text>
<line x1="72" y1="76" x2="106.1" y2="22.9" style="stroke:var(--line-strong);stroke-width:1.3;stroke-linecap:round"/>
<polygon points="108,20 107.3,25.5 103.3,22.9" style="fill:var(--line-strong)"/>
<line x1="72" y1="76" x2="104.9" y2="57.7" style="stroke:var(--line-strong);stroke-width:1.3;stroke-linecap:round"/>
<polygon points="108,56 104.8,60.5 102.5,56.3" style="fill:var(--line-strong)"/>
<line x1="72" y1="76" x2="104.8" y2="90.6" style="stroke:var(--line-strong);stroke-width:1.3;stroke-linecap:round"/>
<polygon points="108,92 102.5,92.2 104.4,87.8" style="fill:var(--line-strong)"/>
<line x1="72" y1="76" x2="106" y2="125.1" style="stroke:var(--line-strong);stroke-width:1.3;stroke-linecap:round"/>
<polygon points="108,128 103.2,125.3 107.1,122.5" style="fill:var(--line-strong)"/>
<rect x="110" y="6" width="230" height="28" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="225" y="23.9" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">1×1 conv</text>
<rect x="110" y="42" width="104" height="28" rx="8" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.5"/>
<text x="162" y="59.9" text-anchor="middle" style="fill:var(--yellow-ink);font-size:11px;font-weight:700">1×1 reduce</text>
<line x1="214" y1="56" x2="232.5" y2="56" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="236,56 231,58.4 231,53.6" style="fill:var(--line-strong)"/>
<rect x="236" y="42" width="104" height="28" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="288" y="59.9" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">3×3 conv</text>
<rect x="110" y="78" width="104" height="28" rx="8" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.5"/>
<text x="162" y="95.9" text-anchor="middle" style="fill:var(--yellow-ink);font-size:11px;font-weight:700">1×1 reduce</text>
<line x1="214" y1="92" x2="232.5" y2="92" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="236,92 231,94.4 231,89.6" style="fill:var(--line-strong)"/>
<rect x="236" y="78" width="104" height="28" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="288" y="95.9" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">5×5 conv</text>
<rect x="110" y="114" width="104" height="28" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="162" y="131.9" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">3×3 max pool</text>
<line x1="214" y1="128" x2="232.5" y2="128" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="236,128 231,130.4 231,125.6" style="fill:var(--line-strong)"/>
<rect x="236" y="114" width="104" height="28" rx="8" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.5"/>
<text x="288" y="131.9" text-anchor="middle" style="fill:var(--yellow-ink);font-size:11px;font-weight:700">1×1 conv</text>
<line x1="340" y1="20" x2="370.3" y2="73" style="stroke:var(--line-strong);stroke-width:1.3;stroke-linecap:round"/>
<polygon points="372,76 367.4,72.8 371.6,70.5" style="fill:var(--line-strong)"/>
<line x1="340" y1="56" x2="369" y2="74.1" style="stroke:var(--line-strong);stroke-width:1.3;stroke-linecap:round"/>
<polygon points="372,76 366.5,75.4 369,71.3" style="fill:var(--line-strong)"/>
<line x1="340" y1="92" x2="368.9" y2="77.6" style="stroke:var(--line-strong);stroke-width:1.3;stroke-linecap:round"/>
<polygon points="372,76 368.6,80.4 366.5,76.1" style="fill:var(--line-strong)"/>
<line x1="340" y1="128" x2="370.2" y2="79" style="stroke:var(--line-strong);stroke-width:1.3;stroke-linecap:round"/>
<polygon points="372,76 371.4,81.5 367.3,79" style="fill:var(--line-strong)"/>
<rect x="374" y="40" width="96" height="72" rx="8" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="422" y="72.8" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">concatenate</text>
<text x="422" y="87.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">along depth</text>
<text x="600" y="14" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">multiplications, 5×5 to 32 maps</text>
<rect x="540" y="34" width="44" height="96" rx="3" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.5"/>
<text x="562" y="29" text-anchor="middle" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">120.4 M</text>
<text x="562" y="144" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">direct</text>
<rect x="630" y="120.1" width="44" height="9.9" rx="3" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="652" y="115.1" text-anchor="middle" style="fill:var(--green-ink);font-size:10.5px;font-weight:700">12.4 M</text>
<text x="652" y="144" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">1×1 bottleneck</text>
<text x="652" y="60" text-anchor="middle" style="fill:var(--green-ink);font-size:10.5px;font-weight:700">≈ 10× fewer</text>
</svg>
<p class="fig-cap">Four filter sizes run in parallel and are concatenated along depth. Yellow 1×1 convolutions shrink the depth first, cutting the cost of the 5×5 branch about tenfold.</p>
</div>

### 8.7.2 ResNet (2015): residual connections

**The puzzle.** A 56-layer plain CNN had **higher training error** than a 20-layer one. Not overfitting (that would show only in test error): the deeper net was simply harder to optimise. Yet a deeper net could in principle copy the shallow one and set its extra layers to the identity, so the problem is that layers find it hard to learn the identity.

**The fix.** Let a block learn only the **change** it makes:
$$\boxed{\mathbf y=F(\mathbf x)+\mathbf x}$$
If the identity is best, the block only needs $F(\mathbf x)=0$, which is easy (weights near 0).

**[Derivation] Gradients flow through the shortcut.** $\dfrac{\partial\mathbf y}{\partial\mathbf x}=\dfrac{\partial F}{\partial\mathbf x}+I$. Even if $\partial F/\partial\mathbf x$ is tiny, the identity term carries the gradient straight back, so stacking many blocks does not make it vanish (contrast with the product of factors $\le\frac14$ in Week 7).

<div class="fig" role="img" aria-label="Residual block">
<svg viewBox="0 0 700 124" width="700" style="font-family:var(--font)" aria-hidden="true">
<circle cx="26" cy="76" r="14" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.8"/>
<text x="26" y="80" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">x</text>
<line x1="40" y1="76" x2="61.8" y2="76" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="66,76 60,78.9 60,73.1" style="fill:var(--line-strong)"/>
<rect x="68" y="54" width="126" height="44" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="131" y="79.9" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">conv · BN · ReLU</text>
<line x1="194" y1="76" x2="215.8" y2="76" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="220,76 214,78.9 214,73.1" style="fill:var(--line-strong)"/>
<rect x="222" y="54" width="90" height="44" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="267" y="79.9" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">conv · BN</text>
<line x1="312" y1="76" x2="329.8" y2="76" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="334,76 328,78.9 328,73.1" style="fill:var(--line-strong)"/>
<circle cx="350" cy="76" r="15" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:2"/>
<text x="350" y="81" text-anchor="middle" style="fill:var(--yellow-ink);font-size:18px;font-weight:700">+</text>
<line x1="365" y1="76" x2="387.8" y2="76" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="392,76 386,78.9 386,73.1" style="fill:var(--line-strong)"/>
<rect x="394" y="58" width="56" height="36" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="422" y="79.9" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">ReLU</text>
<line x1="450" y1="76" x2="469.8" y2="76" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="474,76 468,78.9 468,73.1" style="fill:var(--line-strong)"/>
<circle cx="490" cy="76" r="14" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.8"/>
<text x="490" y="80" text-anchor="middle" style="fill:var(--green-ink);font-size:12px;font-weight:700">y</text>
<path d="M26,62 V28 H350 V59" fill="none" style="stroke:var(--green-ink);stroke-width:2.4;stroke-linecap:round;stroke-linejoin:round"/>
<polygon points="350,60 347.1,54 352.9,54" style="fill:var(--green-ink)"/>
<text x="188" y="22" text-anchor="middle" style="fill:var(--green-ink);font-size:10.5px;font-weight:700">identity shortcut</text>
<text x="190" y="114" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">F(x)</text>
<circle r="4" style="fill:var(--green-ink)"><animateMotion dur="5s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.8;1" path="M26,62 V28 H350 V60"/></circle>
<rect x="530" y="10" width="164" height="46" rx="8" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.5"/>
<text x="612" y="29.7" text-anchor="middle" style="fill:var(--yellow-ink);font-size:12px;font-weight:700">y = F(x) + x</text>
<text x="612" y="44.7" text-anchor="middle" style="fill:var(--fg-2);font-size:10.5px;font-weight:500">∂y/∂x = ∂F/∂x + I</text>
<rect x="530" y="66" width="164" height="46" rx="8" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="612" y="85.8" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">F(x) = 0 ⇒ identity</text>
<text x="612" y="100.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">easy to learn</text>
</svg>
<p class="fig-cap">The block only learns the change F(x). Even if ∂F/∂x is tiny, the identity term in ∂y/∂x carries the gradient straight back, so depth no longer makes it vanish.</p>
</div>

Other ingredients: batch norm after every conv, He initialization (Week 7), no dropout, global average pooling, **bottleneck blocks** ($1\times1$ reduce → $3\times3$ → $1\times1$ expand) in the deeper versions, 152 layers. ResNet-50's last convolutional block outputs a $7\times7\times2048$ feature map: 49 spatial locations, each a 2048-dimensional vector (used later in the course for attention over image regions).

### 8.7.3 Side by side

| Net | Year | Depth | Key idea | Params |
|---|---|---|---|---|
| LeNet-5 | 1998 | 7 | conv-pool-conv-pool-FC template | ≈ 60 K |
| AlexNet | 2012 | 8 | ReLU, dropout, augmentation, GPUs | ≈ 60 M |
| ZF-Net | 2013 | 8 | smaller first filter/stride, chosen by visualisation | ≈ AlexNet |
| VGG-16 | 2014 | 16 | only 3×3 convs, deep and uniform | ≈ 138 M |
| GoogLeNet | 2014 | 22 | inception, 1×1 bottlenecks, global avg pool | ≈ 5–7 M |
| ResNet | 2015 | 152 | residual (skip) connections | ≈ 60 M (ResNet-152) |

### 8.7.4 [Exam] Counting an Inception module

**[Ex] Quiz 2.** Input depth 192. Four parallel branches (no biases): B1 $1\times1$, 64 filters; B2 $1\times1$ reduce to 96 then $3\times3$, 128 filters; B3 $1\times1$ reduce to 16 then $5\times5$, 32 filters; B4 $3\times3$ max pool then $1\times1$, 32 filters.

| Branch | Layer | $F\cdot F\cdot D_{in}\cdot K$ | Parameters |
|---|---|---|---|
| B1 | $1\times1$ | $1\cdot1\cdot192\cdot64$ | 12,288 |
| B2 | $1\times1$ reduce | $1\cdot1\cdot192\cdot96$ | 18,432 |
| B2 | $3\times3$ | $3\cdot3\cdot96\cdot128$ | 110,592 |
| B3 | $1\times1$ reduce | $1\cdot1\cdot192\cdot16$ | 3,072 |
| B3 | $5\times5$ | $5\cdot5\cdot16\cdot32$ | 12,800 |
| B4 | max pool | — | 0 |
| B4 | $1\times1$ after pool | $1\cdot1\cdot192\cdot32$ | 6,144 |
| **total** | | | **163,328** |

Output depth (concatenation) $=64+128+32+32=256$; spatial size unchanged ("same" padding everywhere).

<div class="fig" role="img" aria-label="Parameters of each branch of an Inception module">
<svg viewBox="0 0 700 250" width="700" style="font-family:var(--font)" aria-hidden="true">
<line x1="190" y1="30" x2="190" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="343.3" y1="30" x2="343.3" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="496.7" y1="30" x2="496.7" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="650" y1="30" x2="650" y2="220" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="190" y1="220" x2="650" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="190" y1="30" x2="190" y2="220" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="190" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0k</text>
<text x="343.3" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">40k</text>
<text x="496.7" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">80k</text>
<text x="650" y="235" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">120k</text>
<rect x="190" y="35" width="47.1" height="22" rx="3" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="182" y="50" text-anchor="end" style="fill:var(--fg-2);font-size:11px;font-weight:600">B1 1×1 (64)</text>
<text x="243.1" y="50" text-anchor="start" style="fill:var(--blue-ink);font-size:11px;font-weight:700">12,288</text>
<rect x="190" y="66.7" width="70.7" height="22" rx="3" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.2"/>
<text x="182" y="81.7" text-anchor="end" style="fill:var(--fg-2);font-size:11px;font-weight:600">B2 1×1 reduce (96)</text>
<text x="266.7" y="81.7" text-anchor="start" style="fill:var(--yellow-ink);font-size:11px;font-weight:700">18,432</text>
<rect x="190" y="98.3" width="423.9" height="22" rx="3" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="182" y="113.3" text-anchor="end" style="fill:var(--fg-2);font-size:11px;font-weight:600">B2 3×3 (128)</text>
<text x="619.9" y="113.3" text-anchor="start" style="fill:var(--blue-ink);font-size:11px;font-weight:700">110,592</text>
<rect x="190" y="130" width="11.8" height="22" rx="3" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.2"/>
<text x="182" y="145" text-anchor="end" style="fill:var(--fg-2);font-size:11px;font-weight:600">B3 1×1 reduce (16)</text>
<text x="207.8" y="145" text-anchor="start" style="fill:var(--yellow-ink);font-size:11px;font-weight:700">3,072</text>
<rect x="190" y="161.7" width="49.1" height="22" rx="3" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="182" y="176.7" text-anchor="end" style="fill:var(--fg-2);font-size:11px;font-weight:600">B3 5×5 (32)</text>
<text x="245.1" y="176.7" text-anchor="start" style="fill:var(--blue-ink);font-size:11px;font-weight:700">12,800</text>
<rect x="190" y="193.3" width="23.6" height="22" rx="3" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.2"/>
<text x="182" y="208.3" text-anchor="end" style="fill:var(--fg-2);font-size:11px;font-weight:600">B4 pool → 1×1 (32)</text>
<text x="219.6" y="208.3" text-anchor="start" style="fill:var(--green-ink);font-size:11px;font-weight:700">6,144</text>
</svg>
<p class="fig-cap">The Quiz-2 Inception module on a 192-channel input (no biases). The 3 × 3 branch dominates; the 1 × 1 'reduce' convolutions in front of the 3 × 3 and 5 × 5 convolutions keep their cost small. Total 163,328 parameters; output depth 64 + 128 + 32 + 32 = 256.</p>
</div>

**Bookkeeping rules.** (1) The input depth of a $3\times3$ or $5\times5$ conv is the **reduce** layer's filter count (96, 16), not 192. (2) Pooling branches have 0 parameters but their $1\times1$ conv does not. (3) Concatenation adds depths; it adds no parameters.

### 8.7.5 [Exam] Bottleneck (serial) vs Inception-style (parallel)

**[Ex] Quiz 2.** Input depth 128. Module A (serial): $1\times1$, $128\to32$, then $3\times3$, $32\to128$. Module B (parallel): path 1 $1\times1$, $128\to32$; path 2 $3\times3$, $128\to128$; concatenate. No biases.

| Module | Layer | Parameters |
|---|---|---|
| A | $1\times1$: $128\cdot32$ | 4,096 |
| A | $3\times3$: $9\cdot32\cdot128$ | 36,864 |
| A | **total** | **40,960** |
| B | path 1, $1\times1$: $128\cdot32$ | 4,096 |
| B | path 2, $3\times3$: $9\cdot128\cdot128$ | 147,456 |
| B | **total** | **151,552** (output depth $32+128=160$) |

**Role of the $1\times1$ in A:** a **bottleneck**. It shrinks the depth from 128 to 32 before the expensive $3\times3$, making that conv 4× cheaper ($9\cdot32\cdot128$ instead of $9\cdot128\cdot128$). The same trick is the ResNet bottleneck block ($1\times1$ reduce → $3\times3$ → $1\times1$ expand).

**[Exam] ResNet one-liner.** The skip connection is an **element-wise addition** $\mathbf y=F(\mathbf x)+\mathbf x$ (not concatenation, which is Inception/DenseNet). It requires $F(\mathbf x)$ and $\mathbf x$ to have the same shape (otherwise a $1\times1$ projection on the shortcut).

<details>
<summary><b>Try it yourself</b>: ResNet bottleneck on depth 256: 1×1 to 64, 3×3 64→64, 1×1 back to 256 (no biases). Parameters? Compare with two plain 3×3 convs 256→256.</summary>

$256\cdot64+9\cdot64\cdot64+64\cdot256=16{,}384+36{,}864+16{,}384=69{,}632$. Two plain $3\times3$: $2\cdot9\cdot256\cdot256=1{,}179{,}648$, about 17 times more.

</details>

---

## 8.8 Visualizing patches which maximally activate a neuron

**[Intuition]** A trained CNN is a black box with millions of weights. The cheapest way to ask "what is this neuron looking for?" is to **show it a lot of images and look at the ones it likes best**. Like asking a student which exam questions made them light up: after enough questions, a pattern appears.

### 8.8.1 The procedure

1. Choose one neuron: a layer, a channel $c$ and a position $(i,j)$ in that channel (for example one unit of **pool5** in AlexNet, §8.6).
2. Run a large set of images through the network (up to that layer) and record that unit's activation $a(\text{img})$ for each.
3. Sort the images by $a$ and keep the top $k$.
4. For each top image, cut out the **receptive field** of the unit: the patch of the input that can influence it (§8.2). Show the $k$ patches side by side.

<div class="fig" role="img" aria-label="Finding the patches that maximally activate one neuron">
<svg viewBox="0 0 700 230" width="700" style="font-family:var(--font)" aria-hidden="true">
<rect x="0" y="20" width="120" height="56" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="60" y="45.8" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">Many images</text>
<text x="60" y="60.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">e.g. 100 000</text>
<rect x="150" y="20" width="130" height="56" rx="8" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="215" y="45.8" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">CNN up to pool5</text>
<text x="215" y="60.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">weights fixed</text>
<rect x="310" y="20" width="160" height="56" rx="8" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.5"/>
<text x="390" y="45.8" text-anchor="middle" style="fill:var(--yellow-ink);font-size:11.5px;font-weight:700">pick one unit</text>
<text x="390" y="60.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">channel c, position (i, j)</text>
<rect x="500" y="20" width="200" height="56" rx="8" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.5"/>
<text x="600" y="45.8" text-anchor="middle" style="fill:var(--red-ink);font-size:11.5px;font-weight:700">activation a(img)</text>
<text x="600" y="60.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">one number per image</text>
<line x1="120" y1="48" x2="144.5" y2="48" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="148,48 141,44.5 141,51.5" style="fill:var(--line-strong)"/>
<line x1="280" y1="48" x2="304.5" y2="48" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="308,48 301,44.5 301,51.5" style="fill:var(--line-strong)"/>
<line x1="470" y1="48" x2="494.5" y2="48" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="498,48 491,44.5 491,51.5" style="fill:var(--line-strong)"/>
<text x="350" y="108" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">sort the images by a(img), keep the top k</text>
<rect x="60" y="124" width="80" height="56" rx="4" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1.2"/>
<rect x="74" y="134" width="52" height="36" rx="3" opacity="0.5" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="100" y="156" text-anchor="middle" style="fill:var(--blue-ink);font-size:10.5px;font-weight:600">patch</text>
<text x="100" y="198" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:600">a = 9.4</text>
<text x="100" y="192" text-anchor="middle" style="fill:var(--fg);font-size:1px;font-weight:400"></text>
<rect x="180" y="124" width="80" height="56" rx="4" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1.2"/>
<rect x="194" y="134" width="52" height="36" rx="3" opacity="0.5" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="220" y="156" text-anchor="middle" style="fill:var(--blue-ink);font-size:10.5px;font-weight:600">patch</text>
<text x="220" y="198" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:600">a = 8.8</text>
<text x="220" y="192" text-anchor="middle" style="fill:var(--fg);font-size:1px;font-weight:400"></text>
<rect x="300" y="124" width="80" height="56" rx="4" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1.2"/>
<rect x="314" y="134" width="52" height="36" rx="3" opacity="0.5" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="340" y="156" text-anchor="middle" style="fill:var(--blue-ink);font-size:10.5px;font-weight:600">patch</text>
<text x="340" y="198" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:600">a = 8.1</text>
<text x="340" y="192" text-anchor="middle" style="fill:var(--fg);font-size:1px;font-weight:400"></text>
<rect x="420" y="124" width="80" height="56" rx="4" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1.2"/>
<rect x="434" y="134" width="52" height="36" rx="3" opacity="0.5" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="460" y="156" text-anchor="middle" style="fill:var(--blue-ink);font-size:10.5px;font-weight:600">patch</text>
<text x="460" y="198" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:600">a = 7.7</text>
<text x="460" y="192" text-anchor="middle" style="fill:var(--fg);font-size:1px;font-weight:400"></text>
<rect x="540" y="124" width="80" height="56" rx="4" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1.2"/>
<rect x="554" y="134" width="52" height="36" rx="3" opacity="0.5" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.2"/>
<text x="580" y="156" text-anchor="middle" style="fill:var(--blue-ink);font-size:10.5px;font-weight:600">patch</text>
<text x="580" y="198" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:600">a = 7.2</text>
<text x="580" y="192" text-anchor="middle" style="fill:var(--fg);font-size:1px;font-weight:400"></text>
<text x="350" y="222" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">each tile = the receptive-field patch of the unit, cut from that image</text>
</svg>
<p class="fig-cap">Run many images through the network, record the value of one chosen unit (for example one pool5 channel at one position) for each image, sort, and cut out the input patch that unit sees (its receptive field). The top few patches show what the neuron is about.</p>
</div>

Girshick et al. (2014, the R-CNN paper) did exactly this for pool5 units. Typical findings: one unit fires on faces, another on text, another on dog heads, another on red-and-white textured blobs. Units in early layers fire on edges and colour blobs; units in deeper layers fire on parts and then whole objects, because their receptive fields are larger and they combine earlier units (§8.5, §8.7).

### 8.8.2 Receptive-field size, layer by layer

For a stack of layers, let $r_l$ be the receptive field after layer $l$ and $j_l$ the **jump** (distance in input pixels between two neighbouring units of layer $l$). With filter size $F_l$ and stride $S_l$:

$$r_l=r_{l-1}+(F_l-1)\,j_{l-1},\qquad j_l=j_{l-1}\,S_l,\qquad r_0=1,\ j_0=1 .$$

That is the same as $r_l=r_{l-1}+(F_l-1)\prod_{m<l}S_m$.

**[Ex]** Three $3\times3$ convolutions, stride 1 (the VGG idea of §8.7): every jump is 1, so $r=3,5,7$. Three $3\times3$ convs see a $7\times7$ patch, the same as one $7\times7$ filter.

**Line by line** (conv 3/1, pool 2/2, conv 3/1, pool 2/2, conv 3/1):

| Line | Layer | Calculation | $r$ | jump $j$ |
|---|---|---|---|---|
| 1 | conv $3$, $S=1$ | $1+2\cdot1$ | 3 | 1 |
| 2 | pool $2$, $S=2$ | $3+1\cdot1$ | 4 | 2 |
| 3 | conv $3$, $S=1$ | $4+2\cdot2$ | 8 | 2 |
| 4 | pool $2$, $S=2$ | $8+1\cdot2$ | 10 | 4 |
| 5 | conv $3$, $S=1$ | $10+2\cdot4$ | 18 | 4 |

Once a layer has stride 2, every later $3\times3$ conv adds $2\times2=4$ pixels, not 2. That is why strides and pooling make receptive fields grow fast.

For AlexNet (conv1 $11/4$, pool $3/2$, conv2 $5/1$, pool $3/2$, conv3–5 $3/1$, pool5 $3/2$) the recursion gives $11,19,51,67,99,131,163,195$. A pool5 unit therefore sees a $195\times195$ patch of the $227\times227$ input: almost the whole image, which is why its top patches look like whole objects.

<div class="fig" role="img" aria-label="Receptive field growth with depth for AlexNet and for a plain stack of 3 by 3 convolutions">
<svg viewBox="0 0 700 270" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="260" y="24" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">receptive field r (pixels)</text>
<line x1="60" y1="226" x2="460" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="60" y1="180.8" x2="460" y2="180.8" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="60" y1="135.5" x2="460" y2="135.5" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="60" y1="90.3" x2="460" y2="90.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="60" y1="45" x2="460" y2="45" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="60" y1="36" x2="60" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="117.1" y1="36" x2="117.1" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="174.3" y1="36" x2="174.3" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="231.4" y1="36" x2="231.4" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="288.6" y1="36" x2="288.6" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="345.7" y1="36" x2="345.7" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="402.9" y1="36" x2="402.9" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="460" y1="36" x2="460" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="60" y1="226" x2="460" y2="226" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="60" y1="36" x2="60" y2="226" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="60" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="117.1" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="174.3" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">3</text>
<text x="231.4" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">4</text>
<text x="288.6" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">5</text>
<text x="345.7" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">6</text>
<text x="402.9" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">7</text>
<text x="460" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">8</text>
<text x="53" y="230" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="53" y="184.8" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">50</text>
<text x="53" y="139.5" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">100</text>
<text x="53" y="94.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">150</text>
<text x="53" y="49" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">200</text>
<text x="260" y="257" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">layer index</text>
<polyline points="60,216 117.1,208.8 174.3,179.9 231.4,165.4 288.6,136.4 345.7,107.5 402.9,78.5 460,49.6" fill="none" style="stroke:var(--red-ink);stroke-width:2.6;stroke-linejoin:round"/>
<circle cx="60" cy="216" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="117.1" cy="208.8" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="174.3" cy="179.9" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="231.4" cy="165.4" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="288.6" cy="136.4" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="345.7" cy="107.5" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="402.9" cy="78.5" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="460" cy="49.6" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<polyline points="60,223.3 117.1,221.5 174.3,219.7 231.4,217.9 288.6,216 345.7,214.2 402.9,212.4 460,210.6" fill="none" style="stroke:var(--blue-ink);stroke-width:2.6;stroke-linejoin:round"/>
<circle cx="60" cy="223.3" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="117.1" cy="221.5" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="174.3" cy="219.7" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="231.4" cy="217.9" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="288.6" cy="216" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="345.7" cy="214.2" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="402.9" cy="212.4" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="460" cy="210.6" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="55" y="211" text-anchor="end" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">11</text>
<text x="169.3" y="174.9" text-anchor="end" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">51</text>
<text x="283.6" y="131.4" text-anchor="end" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">99</text>
<text x="455" y="44.6" text-anchor="end" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">195</text>
<text x="455" y="204.6" text-anchor="end" style="fill:var(--blue-ink);font-size:10.5px;font-weight:700">17</text>
<text x="490" y="52" text-anchor="start" style="fill:var(--fg);font-size:11.5px;font-weight:700">AlexNet layers (F / stride)</text>
<text x="490" y="72" text-anchor="start" style="fill:var(--fg-2);font-size:11px;font-weight:500">1  conv1 11/4   r = 11</text>
<text x="490" y="89" text-anchor="start" style="fill:var(--fg-2);font-size:11px;font-weight:500">2  pool 3/2   r = 19</text>
<text x="490" y="106" text-anchor="start" style="fill:var(--fg-2);font-size:11px;font-weight:500">3  conv2 5/1   r = 51</text>
<text x="490" y="123" text-anchor="start" style="fill:var(--fg-2);font-size:11px;font-weight:500">4  pool 3/2   r = 67</text>
<text x="490" y="140" text-anchor="start" style="fill:var(--fg-2);font-size:11px;font-weight:500">5  conv3 3/1   r = 99</text>
<text x="490" y="157" text-anchor="start" style="fill:var(--fg-2);font-size:11px;font-weight:500">6  conv4 3/1   r = 131</text>
<text x="490" y="174" text-anchor="start" style="fill:var(--fg-2);font-size:11px;font-weight:500">7  conv5 3/1   r = 163</text>
<text x="490" y="191" text-anchor="start" style="fill:var(--red-ink);font-size:11px;font-weight:700">8  pool5 3/2   r = 195</text>
<line x1="490" y1="214" x2="510" y2="214" style="stroke:var(--blue-ink);stroke-width:2.5;stroke-linecap:round"/>
<text x="516" y="218" text-anchor="start" style="fill:var(--blue-ink);font-size:11px;font-weight:600">eight 3×3 convs, stride 1</text>
</svg>
<p class="fig-cap">Receptive field (side of the input patch one unit sees) against layer index. The plain stack of 3×3 stride-1 convolutions (blue) grows by only 2 per layer; AlexNet (red) grows much faster because its strides and pooling multiply the 'jump' between neighbouring units, reaching 195 pixels at pool5.</p>
</div>

> [!TIP]
> To remember the formula: *each new layer adds $(F-1)$ steps, but a "step" is as long as the product of all earlier strides.*

> [!WARNING]
> **[!] Traps.** (1) The receptive field is a *theoretical* maximum; the effective region that really drives the unit is smaller and centred. (2) Padding does not change $r$. (3) Only the *first* layer's patch equals the filter size; do not report $F$ for a deeper layer. (4) Top-$k$ patches show correlation with the activation, not proof that the neuron "detects" that concept.

<details>
<summary><b>Try it yourself</b>: conv 5/1, pool 2/2, conv 3/1, conv 3/1. What is the receptive field after the last layer?</summary>

&nbsp;

$r=5$; pool: $5+1\cdot1=6$ (jump 2); conv: $6+2\cdot2=10$; conv: $10+2\cdot2=14$. Answer: $14\times14$.

</details>

---

---

## 8.9 Visualizing filters of a CNN

**[Intuition]** A first-layer neuron is a dot product with a small patch. Which patch makes a dot product largest? The one that **points the same way as the weights**. So the filter, drawn as a picture, *is* the pattern the neuron wants.

### 8.9.1 [Derivation] The best unit-norm input is the filter itself

A neuron computes $a=\mathbf w^\top\mathbf x$. Without a constraint the maximum is infinite (scale $\mathbf x$ up), so fix $\|\mathbf x\|=1$. By the Cauchy–Schwarz inequality

$$\mathbf w^\top\mathbf x=\|\mathbf w\|\,\|\mathbf x\|\cos\theta\le\|\mathbf w\|,$$

with equality exactly when $\theta=0$, i.e. when $\mathbf x$ points along $\mathbf w$:

$$\mathbf x^*=\frac{\mathbf w}{\|\mathbf w\|},\qquad \mathbf w^\top\mathbf x^*=\|\mathbf w\| .$$

(Lagrangian route: maximise $\mathbf w^\top\mathbf x-\mu(\mathbf x^\top\mathbf x-1)$; setting the gradient to zero gives $\mathbf w=2\mu\mathbf x$, so $\mathbf x\propto\mathbf w$.) So to see what a neuron likes, **draw its weights as an image**.

### 8.9.2 What the first layer shows

Reshape each first-layer filter ($11\times11\times3$ in AlexNet) into an image. Learned filters are mostly **oriented edge / Gabor-like detectors** at many angles and frequencies, plus **colour blobs** (opponent colours). Zeiler & Fergus (2014) used these pictures to spot dead filters and aliasing from the large stride of AlexNet's conv1, which led to ZF-Net's smaller $7\times7$, stride-2 first layer (§8.6).

<div class="fig" role="img" aria-label="Synthetic oriented-edge filters and the unit-norm input that excites a 3 by 3 Sobel-like filter most">
<svg viewBox="0 0 700 262" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="135" y="22" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">first-layer filters look like this</text>
<rect x="20" y="36" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="31" y="36" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="42" y="36" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="53" y="36" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.3"/>
<rect x="64" y="36" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="75" y="36" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="86" y="36" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="20" y="47" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="31" y="47" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.33"/>
<rect x="42" y="47" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="53" y="47" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.54"/>
<rect x="64" y="47" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="75" y="47" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.33"/>
<rect x="86" y="47" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="20" y="58" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="31" y="58" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.47"/>
<rect x="42" y="58" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="53" y="58" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.85"/>
<rect x="64" y="58" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="75" y="58" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.47"/>
<rect x="86" y="58" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="20" y="69" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="31" y="69" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.54"/>
<rect x="42" y="69" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="53" y="69" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="1.0"/>
<rect x="64" y="69" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="75" y="69" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.54"/>
<rect x="86" y="69" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="20" y="80" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="31" y="80" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.47"/>
<rect x="42" y="80" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="53" y="80" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.85"/>
<rect x="64" y="80" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="75" y="80" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.47"/>
<rect x="86" y="80" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="20" y="91" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="31" y="91" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.33"/>
<rect x="42" y="91" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="53" y="91" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.54"/>
<rect x="64" y="91" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="75" y="91" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.33"/>
<rect x="86" y="91" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="20" y="102" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="31" y="102" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="42" y="102" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="53" y="102" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.3"/>
<rect x="64" y="102" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="75" y="102" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="86" y="102" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<text x="58" y="120" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">0°</text>
<rect x="108" y="36" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.17"/>
<rect x="119" y="36" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.17"/>
<rect x="130" y="36" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.25"/>
<rect x="141" y="36" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.25"/>
<rect x="152" y="36" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="163" y="36" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.21"/>
<rect x="174" y="36" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="108" y="47" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.2"/>
<rect x="119" y="47" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="130" y="47" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.46"/>
<rect x="141" y="47" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="152" y="47" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.46"/>
<rect x="163" y="47" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="174" y="47" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.2"/>
<rect x="108" y="58" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.17"/>
<rect x="119" y="58" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.45"/>
<rect x="130" y="58" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.46"/>
<rect x="141" y="58" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.64"/>
<rect x="152" y="58" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.63"/>
<rect x="163" y="58" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.26"/>
<rect x="174" y="58" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.27"/>
<rect x="108" y="69" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.24"/>
<rect x="119" y="69" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.51"/>
<rect x="130" y="69" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.3"/>
<rect x="141" y="69" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="1.0"/>
<rect x="152" y="69" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.3"/>
<rect x="163" y="69" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.51"/>
<rect x="174" y="69" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.24"/>
<rect x="108" y="80" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.27"/>
<rect x="119" y="80" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.26"/>
<rect x="130" y="80" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.63"/>
<rect x="141" y="80" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.64"/>
<rect x="152" y="80" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.46"/>
<rect x="163" y="80" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.45"/>
<rect x="174" y="80" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.17"/>
<rect x="108" y="91" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.2"/>
<rect x="119" y="91" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="130" y="91" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.46"/>
<rect x="141" y="91" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="152" y="91" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.46"/>
<rect x="163" y="91" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="174" y="91" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.2"/>
<rect x="108" y="102" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="119" y="102" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.21"/>
<rect x="130" y="102" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="141" y="102" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.25"/>
<rect x="152" y="102" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.25"/>
<rect x="163" y="102" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.17"/>
<rect x="174" y="102" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.17"/>
<text x="146" y="120" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">30°</text>
<rect x="196" y="36" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.17"/>
<rect x="207" y="36" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.2"/>
<rect x="218" y="36" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.17"/>
<rect x="229" y="36" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.24"/>
<rect x="240" y="36" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.27"/>
<rect x="251" y="36" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.2"/>
<rect x="262" y="36" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="196" y="47" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.17"/>
<rect x="207" y="47" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="218" y="47" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.45"/>
<rect x="229" y="47" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.51"/>
<rect x="240" y="47" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.26"/>
<rect x="251" y="47" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="262" y="47" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.21"/>
<rect x="196" y="58" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.25"/>
<rect x="207" y="58" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.46"/>
<rect x="218" y="58" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.46"/>
<rect x="229" y="58" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.3"/>
<rect x="240" y="58" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.63"/>
<rect x="251" y="58" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.46"/>
<rect x="262" y="58" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="196" y="69" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.25"/>
<rect x="207" y="69" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="218" y="69" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.64"/>
<rect x="229" y="69" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="1.0"/>
<rect x="240" y="69" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.64"/>
<rect x="251" y="69" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="262" y="69" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.25"/>
<rect x="196" y="80" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="207" y="80" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.46"/>
<rect x="218" y="80" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.63"/>
<rect x="229" y="80" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.3"/>
<rect x="240" y="80" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.46"/>
<rect x="251" y="80" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.46"/>
<rect x="262" y="80" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.25"/>
<rect x="196" y="91" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.21"/>
<rect x="207" y="91" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="218" y="91" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.26"/>
<rect x="229" y="91" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.51"/>
<rect x="240" y="91" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.45"/>
<rect x="251" y="91" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="262" y="91" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.17"/>
<rect x="196" y="102" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="207" y="102" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.2"/>
<rect x="218" y="102" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.27"/>
<rect x="229" y="102" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.24"/>
<rect x="240" y="102" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.17"/>
<rect x="251" y="102" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.2"/>
<rect x="262" y="102" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.17"/>
<text x="234" y="120" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">60°</text>
<rect x="20" y="126" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="31" y="126" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="42" y="126" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="53" y="126" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="64" y="126" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="75" y="126" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="86" y="126" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="20" y="137" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="31" y="137" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.33"/>
<rect x="42" y="137" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.47"/>
<rect x="53" y="137" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.54"/>
<rect x="64" y="137" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.47"/>
<rect x="75" y="137" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.33"/>
<rect x="86" y="137" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="20" y="148" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="31" y="148" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="42" y="148" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="53" y="148" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="64" y="148" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="75" y="148" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="86" y="148" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="20" y="159" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.3"/>
<rect x="31" y="159" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.54"/>
<rect x="42" y="159" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.85"/>
<rect x="53" y="159" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="1.0"/>
<rect x="64" y="159" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.85"/>
<rect x="75" y="159" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.54"/>
<rect x="86" y="159" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.3"/>
<rect x="20" y="170" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="31" y="170" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="42" y="170" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="53" y="170" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="64" y="170" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="75" y="170" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="86" y="170" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="20" y="181" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="31" y="181" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.33"/>
<rect x="42" y="181" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.47"/>
<rect x="53" y="181" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.54"/>
<rect x="64" y="181" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.47"/>
<rect x="75" y="181" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.33"/>
<rect x="86" y="181" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="20" y="192" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="31" y="192" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="42" y="192" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="53" y="192" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="64" y="192" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="75" y="192" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="86" y="192" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<text x="58" y="210" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">90°</text>
<rect x="108" y="126" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="119" y="126" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.2"/>
<rect x="130" y="126" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.27"/>
<rect x="141" y="126" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.24"/>
<rect x="152" y="126" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.17"/>
<rect x="163" y="126" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.2"/>
<rect x="174" y="126" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.17"/>
<rect x="108" y="137" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.21"/>
<rect x="119" y="137" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="130" y="137" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.26"/>
<rect x="141" y="137" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.51"/>
<rect x="152" y="137" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.45"/>
<rect x="163" y="137" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="174" y="137" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.17"/>
<rect x="108" y="148" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="119" y="148" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.46"/>
<rect x="130" y="148" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.63"/>
<rect x="141" y="148" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.3"/>
<rect x="152" y="148" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.46"/>
<rect x="163" y="148" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.46"/>
<rect x="174" y="148" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.25"/>
<rect x="108" y="159" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.25"/>
<rect x="119" y="159" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="130" y="159" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.64"/>
<rect x="141" y="159" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="1.0"/>
<rect x="152" y="159" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.64"/>
<rect x="163" y="159" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="174" y="159" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.25"/>
<rect x="108" y="170" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.25"/>
<rect x="119" y="170" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.46"/>
<rect x="130" y="170" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.46"/>
<rect x="141" y="170" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.3"/>
<rect x="152" y="170" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.63"/>
<rect x="163" y="170" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.46"/>
<rect x="174" y="170" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="108" y="181" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.17"/>
<rect x="119" y="181" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="130" y="181" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.45"/>
<rect x="141" y="181" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.51"/>
<rect x="152" y="181" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.26"/>
<rect x="163" y="181" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="174" y="181" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.21"/>
<rect x="108" y="192" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.17"/>
<rect x="119" y="192" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.2"/>
<rect x="130" y="192" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.17"/>
<rect x="141" y="192" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.24"/>
<rect x="152" y="192" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.27"/>
<rect x="163" y="192" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.2"/>
<rect x="174" y="192" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<text x="146" y="210" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">120°</text>
<rect x="196" y="126" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="207" y="126" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.21"/>
<rect x="218" y="126" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="229" y="126" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.25"/>
<rect x="240" y="126" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.25"/>
<rect x="251" y="126" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.17"/>
<rect x="262" y="126" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.17"/>
<rect x="196" y="137" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.2"/>
<rect x="207" y="137" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="218" y="137" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.46"/>
<rect x="229" y="137" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="240" y="137" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.46"/>
<rect x="251" y="137" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="262" y="137" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.2"/>
<rect x="196" y="148" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.27"/>
<rect x="207" y="148" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.26"/>
<rect x="218" y="148" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.63"/>
<rect x="229" y="148" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.64"/>
<rect x="240" y="148" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.46"/>
<rect x="251" y="148" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.45"/>
<rect x="262" y="148" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.17"/>
<rect x="196" y="159" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.24"/>
<rect x="207" y="159" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.51"/>
<rect x="218" y="159" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.3"/>
<rect x="229" y="159" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="1.0"/>
<rect x="240" y="159" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.3"/>
<rect x="251" y="159" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.51"/>
<rect x="262" y="159" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.24"/>
<rect x="196" y="170" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.17"/>
<rect x="207" y="170" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.45"/>
<rect x="218" y="170" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.46"/>
<rect x="229" y="170" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.64"/>
<rect x="240" y="170" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.63"/>
<rect x="251" y="170" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.26"/>
<rect x="262" y="170" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.27"/>
<rect x="196" y="181" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.2"/>
<rect x="207" y="181" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="218" y="181" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.46"/>
<rect x="229" y="181" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<rect x="240" y="181" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.46"/>
<rect x="251" y="181" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="262" y="181" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.2"/>
<rect x="196" y="192" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.17"/>
<rect x="207" y="192" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.17"/>
<rect x="218" y="192" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.25"/>
<rect x="229" y="192" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.25"/>
<rect x="240" y="192" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.22"/>
<rect x="251" y="192" width="11" height="11" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.21"/>
<rect x="262" y="192" width="11" height="11" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<text x="234" y="210" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">150°</text>
<text x="351" y="53" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">filter w</text>
<rect x="300" y="60" width="34" height="34" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="317" y="81" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">1</text>
<rect x="334" y="60" width="34" height="34" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="351" y="81" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">2</text>
<rect x="368" y="60" width="34" height="34" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="385" y="81" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">1</text>
<rect x="300" y="94" width="34" height="34" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="317" y="115" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="334" y="94" width="34" height="34" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="351" y="115" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="368" y="94" width="34" height="34" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="385" y="115" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="300" y="128" width="34" height="34" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="317" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">-1</text>
<rect x="334" y="128" width="34" height="34" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="351" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">-2</text>
<rect x="368" y="128" width="34" height="34" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="385" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">-1</text>
<text x="481" y="53" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">x* = w/‖w‖</text>
<rect x="430" y="60" width="34" height="34" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="447" y="81" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">0.29</text>
<rect x="464" y="60" width="34" height="34" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="481" y="81" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">0.58</text>
<rect x="498" y="60" width="34" height="34" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="515" y="81" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">0.29</text>
<rect x="430" y="94" width="34" height="34" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="447" y="115" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">0</text>
<rect x="464" y="94" width="34" height="34" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="481" y="115" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">0</text>
<rect x="498" y="94" width="34" height="34" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="515" y="115" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">0</text>
<rect x="430" y="128" width="34" height="34" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="447" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">-0.29</text>
<rect x="464" y="128" width="34" height="34" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="481" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">-0.58</text>
<rect x="498" y="128" width="34" height="34" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="515" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">-0.29</text>
<text x="611" y="53" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">u = other unit patch</text>
<rect x="560" y="60" width="34" height="34" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="577" y="81" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0.41</text>
<rect x="594" y="60" width="34" height="34" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="611" y="81" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0.41</text>
<rect x="628" y="60" width="34" height="34" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="645" y="81" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0.41</text>
<rect x="560" y="94" width="34" height="34" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="577" y="115" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="594" y="94" width="34" height="34" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="611" y="115" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="628" y="94" width="34" height="34" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="645" y="115" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="560" y="128" width="34" height="34" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="577" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">-0.41</text>
<rect x="594" y="128" width="34" height="34" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="611" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">-0.41</text>
<rect x="628" y="128" width="34" height="34" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="645" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">-0.41</text>
<text x="351" y="186" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:600">‖w‖² = 12</text>
<text x="481" y="186" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">wᵀx* = 3.464</text>
<text x="611" y="186" text-anchor="middle" style="fill:var(--fg-2);font-size:11.5px;font-weight:700">wᵀu = 3.266</text>
<text x="481" y="206" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">no unit-norm input can beat ‖w‖ (Cauchy–Schwarz)</text>
<text x="481" y="224" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">equality only when x is parallel to w</text>
</svg>
<p class="fig-cap">Left: six 7×7 Gabor-like filters (blue = positive weight, red = negative, opacity = size), the kind of oriented edge detectors that AlexNet's first layer learns. Right: for the filter w, the unit-norm input w/‖w‖ gives activation ‖w‖ = 3.46, more than the nearby unit-norm patch u (3.27), because u is not exactly parallel to w.</p>
</div>

**Line by line.** $\mathbf w=\begin{pmatrix}1&2&1\\0&0&0\\-1&-2&-1\end{pmatrix}$ (a vertical-gradient edge detector), unit-norm competitor $\mathbf u=\frac1{\sqrt6}\begin{pmatrix}1&1&1\\0&0&0\\-1&-1&-1\end{pmatrix}$:

| Line | Calculation | Result |
|---|---|---|
| 1 | $\|\mathbf w\|^2=1+4+1+0+0+0+1+4+1$ | 12 |
| 2 | $\|\mathbf w\|=\sqrt{12}$ | 3.464 |
| 3 | $\mathbf x^*=\mathbf w/3.464$ | $(0.289,0.577,0.289;\,0,0,0;\,-0.289,-0.577,-0.289)$ |
| 4 | activation $\mathbf w^\top\mathbf x^*=12/3.464$ | **3.464** $=\|\mathbf w\|$ |
| 5 | $\mathbf w^\top\mathbf u=(1+2+1+1+2+1)/\sqrt6=8/2.449$ | 3.266 |
| 6 | $\cos\theta=3.266/3.464$ | 0.943 (smaller, because $\mathbf u$ is not parallel to $\mathbf w$) |
| 7 | a uniform patch $\frac13\mathbf 1$ | $0$ (the weights sum to 0: flat regions give no response) |

> [!NOTE]
> **Only layer 1 is directly interpretable.** A deeper filter does not act on pixels but on the *feature maps* of the layer below, so its weights, drawn as an image, mean nothing to the eye. For deeper layers we need the tools of 8.8, 8.11 and 8.12.

> [!WARNING]
> **[!] Traps.** (1) The statement "the filter is the maximising input" needs the **unit-norm constraint**; without it there is no maximum. (2) It ignores the bias and the ReLU (monotone, so the argmax is unchanged for the active case). (3) It is exact for a single linear unit only. (4) "Visualising filters" for layer 3 or 5 this way is not meaningful.

<details>
<summary><b>Try it yourself</b>: <span class="m" data-tex="\mathbf w=(1,-2,2)"><code class="m-raw">\mathbf w=(1,-2,2)</code></span>. Give the unit-norm input that maximises <span class="m" data-tex="\mathbf w^\top\mathbf x"><code class="m-raw">\mathbf w^\top\mathbf x</code></span> and the maximum value. What does <span class="m" data-tex="\mathbf x=(1,0,0)"><code class="m-raw">\mathbf x=(1,0,0)</code></span> give?</summary>

&nbsp;

$\|\mathbf w\|=3$, so $\mathbf x^*=(\tfrac13,-\tfrac23,\tfrac23)$ and the maximum is $3$. $\mathbf x=(1,0,0)$ has unit norm but gives only $1$.

</details>

---

---

## 8.10 Occlusion experiments

**[Intuition]** To find out whether a witness mattered, ask what happens to the verdict **when they leave the room**. Slide a grey square over the picture; wherever covering it makes the network lose confidence in the true class, the covered region was doing the work.

### 8.10.1 The procedure (Zeiler & Fergus 2014)

1. Pick an image and its true class $c$.
2. For every position of a grey (or mean-coloured) square of side $p$, with stride $s$, paste it over the image.
3. Run a forward pass and record the probability $P(c\mid\text{occluded image})$.
4. Plot these values as a heat map (one value per position). **Low probability = important region.**

Findings: for a dog picture, covering the dog's face makes $P(\text{dog})$ fall sharply, covering the background hardly changes it; the same method also showed that deeper feature maps respond to objects, not to the surrounding context.

**Cost.** One forward pass per position. For an $W\times W$ image, patch $p$, stride $s$ the number of positions is

$$\Big(\frac{W-p}{s}+1\Big)^2 .$$

| Image | Patch | Stride | Positions = forward passes |
|---|---|---|---|
| $224$ | $32$ | $8$ | $25^2=625$ |
| $224$ | $32$ | $1$ | $193^2=37{,}249$ |
| $227$ | $11$ | $4$ | $55^2=3025$ |

A smaller stride gives a finer map but costs quadratically more.

### 8.10.2 [Ex] A toy model you can do by hand

Let the "network" be a linear scorer $S(\mathbf x)=\sum w_{ij}x_{ij}$ on a $4\times4$ image. The weights are $1$ on the central $2\times2$ block (rows 1–2, columns 1–2, counting from 0), $0.5$ on the pixel $(0,3)$ and $0$ elsewhere. The image has pixel $=1$ on the central block and on $(0,3)$, otherwise $0$. Probability: $p=\sigma(S-3)$. Occluder: $2\times2$ patch set to $0$, stride 1, so $3\times3=9$ positions.

<div class="fig" role="img" aria-label="Occlusion experiment on a 4 by 4 toy image with a 2 by 2 occluder">
<svg viewBox="0 0 700 290" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="100" y="53" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">image x (object = 1)</text>
<rect x="20" y="60" width="40" height="40" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="40" y="84" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="60" y="60" width="40" height="40" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="80" y="84" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="100" y="60" width="40" height="40" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="120" y="84" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="140" y="60" width="40" height="40" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="160" y="84" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="20" y="100" width="40" height="40" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="40" y="124" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="60" y="100" width="40" height="40" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="80" y="124" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="100" y="100" width="40" height="40" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="120" y="124" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="140" y="100" width="40" height="40" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="160" y="124" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="20" y="140" width="40" height="40" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="40" y="164" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="60" y="140" width="40" height="40" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="80" y="164" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="100" y="140" width="40" height="40" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="120" y="164" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="140" y="140" width="40" height="40" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="160" y="164" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="20" y="180" width="40" height="40" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="40" y="204" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="60" y="180" width="40" height="40" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="80" y="204" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="100" y="180" width="40" height="40" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="120" y="204" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="140" y="180" width="40" height="40" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="160" y="204" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<text x="100" y="240" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:600">score S = 4.5, p = 0.82</text>
<line x1="190" y1="130" x2="231.5" y2="130" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="235,130 228,126.5 228,133.5" style="fill:var(--line-strong)"/>
<text x="212" y="118" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">slide</text>
<text x="334" y="63" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">drop in score (darker = more important)</text>
<rect x="250" y="70" width="56" height="56" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.36"/>
<text x="278" y="102.7" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:500">1</text>
<rect x="306" y="70" width="56" height="56" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.57"/>
<text x="334" y="102.7" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:500">2</text>
<rect x="362" y="70" width="56" height="56" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.47"/>
<text x="390" y="102.7" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:500">1.5</text>
<rect x="250" y="126" width="56" height="56" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.57"/>
<text x="278" y="158.7" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:500">2</text>
<rect x="306" y="126" width="56" height="56" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="1.0"/>
<text x="334" y="158.7" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:500">4</text>
<rect x="362" y="126" width="56" height="56" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.57"/>
<text x="390" y="158.7" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:500">2</text>
<rect x="250" y="182" width="56" height="56" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.36"/>
<text x="278" y="214.7" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:500">1</text>
<rect x="306" y="182" width="56" height="56" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.57"/>
<text x="334" y="214.7" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:500">2</text>
<rect x="362" y="182" width="56" height="56" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.36"/>
<text x="390" y="214.7" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:500">1</text>
<text x="554" y="63" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">true-class p</text>
<rect x="470" y="70" width="56" height="56" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="498" y="102.7" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:500">0.62</text>
<rect x="526" y="70" width="56" height="56" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="554" y="102.7" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:500">0.38</text>
<rect x="582" y="70" width="56" height="56" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="610" y="102.7" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:500">0.50</text>
<rect x="470" y="126" width="56" height="56" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="498" y="158.7" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:500">0.38</text>
<rect x="526" y="126" width="56" height="56" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="554" y="158.7" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:600">0.08</text>
<rect x="582" y="126" width="56" height="56" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="610" y="158.7" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:500">0.38</text>
<rect x="470" y="182" width="56" height="56" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="498" y="214.7" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:500">0.62</text>
<rect x="526" y="182" width="56" height="56" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="554" y="214.7" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:500">0.38</text>
<rect x="582" y="182" width="56" height="56" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="610" y="214.7" text-anchor="middle" style="fill:var(--fg);font-size:13px;font-weight:500">0.62</text>
<text x="334" y="255" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">position = top-left corner of the patch</text>
<text x="554" y="255" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">lowest p ⇒ the region mattered</text>
</svg>
<p class="fig-cap">Left: the toy image (object block plus one extra bright pixel). Middle: the drop in the true-class score when a 2×2 patch with its top-left corner at each of the nine positions is blanked out; the darkest cell (drop 4) is the position that covers most of the object. Right: the true-class probability σ(score − 3) at those positions, lowest where the object is hidden.</p>
</div>

**Line by line.**

| Line | Calculation | Result |
|---|---|---|
| 1 | clean score $S=4\cdot1+0.5\cdot1$ | 4.5 |
| 2 | clean probability $\sigma(4.5-3)=\sigma(1.5)$ | 0.818 |
| 3 | patch at $(1,1)$ covers the whole block: $S=4.5-4$ | 0.5, $p=\sigma(-2.5)=0.076$ |
| 4 | patch at $(0,0)$ covers 1 block pixel: $S=4.5-1$ | 3.5, $p=0.622$ |
| 5 | patch at $(0,2)$ covers rows 0–1, columns 2–3: one block pixel $(1,2)$ and the extra pixel $(0,3)$: $S=4.5-1-0.5$ | 3.0, $p=\sigma(0)=0.5$ |
| 6 | patch at $(2,2)$ covers 1 block pixel | $S=3.5$, $p=0.622$ |
| 7 | all nine drops $4.5-S$ | $\begin{pmatrix}1&2&1.5\\2&4&2\\1&2&1\end{pmatrix}$ |

The heat map peaks at the centre: covering the object destroys the score, covering the lone extra pixel costs only $0.5$.

> [!WARNING]
> **[!] Traps.** (1) Use the probability (or score) of the **true class**, not the maximum probability. (2) Low value = important. Questions often invert this. (3) The result depends on patch size and fill value; a patch that is too small shows nothing, a grey patch can itself be seen as an object. (4) It needs one forward pass per position, so it is slow compared with the gradient method of 8.11 (one backward pass). (5) A probability can **rise** when a distracting region is hidden.

<details>
<summary><b>Try it yourself</b>: <span class="m" data-tex="224\times224"><code class="m-raw">224\times224</code></span> image, patch <span class="m" data-tex="64"><code class="m-raw">64</code></span>, stride <span class="m" data-tex="16"><code class="m-raw">16</code></span>. How many forward passes? What if the stride is <span class="m" data-tex="8"><code class="m-raw">8</code></span>?</summary>

&nbsp;

$(224-64)/16+1=11$, so $11^2=121$ passes. Stride 8: $(224-64)/8+1=21$, so $441$ passes (3.6 times more).

</details>

---

---

## 8.11 Finding influence of input pixels using backpropagation

**[Intuition]** Occlusion asks "what if this pixel were gone?" for every position, with many forward passes. Calculus answers a nearby question for **all pixels at once**: "if I nudge this pixel a little, how much does the output move?" That is the gradient, and backpropagation already computes it.

### 8.11.1 The idea (Simonyan et al. 2013)

Take the neuron (or class score) $h$ you care about and compute

$$\frac{\partial h}{\partial x_{ij}}\quad\text{for every pixel }(i,j)$$

with **one backward pass** (the same chain rule as §8.5, continued all the way to the input). Show $|\partial h/\partial x_{ij}|$ as an image: bright pixels are those whose change moves $h$ most. For a colour image take the maximum over the three channels. Use the **unnormalised class score** $S_c$ (see §8.12 for why).

### 8.11.2 [Derivation] A tiny network

One neuron: $h=\mathrm{ReLU}(z)$, $z=\mathbf w^\top\mathbf x$. Then

$$\frac{\partial h}{\partial x_k}=\mathrm{ReLU}'(z)\,w_k=\begin{cases}w_k&z>0\\0&z\le0\end{cases}.$$

So for one active neuron the saliency map is just $\mathbf w$: it does **not depend on $\mathbf x$** inside the active region. For a conv layer (§8.5) each active output position $(i,j)$ adds a copy of the filter $K$ onto the input window it read:

$$\frac{\partial S}{\partial x_{pq}}=\sum_{(i,j)\text{ active}}K_{p-i,\,q-j}\quad\text{for }S=\sum_{ij}\mathrm{ReLU}(z_{ij}).$$

### 8.11.3 [Ex] A gradient image by hand

$x=\begin{pmatrix}1&0&2\\3&1&0\\0&2&1\end{pmatrix}$, $K=\begin{pmatrix}1&-1\\2&0\end{pmatrix}$, stride 1, no padding, $S=\sum\mathrm{ReLU}(z)$.

| Line | Calculation | Result |
|---|---|---|
| 1 | $z_{00}=1\cdot1+0\cdot(-1)+3\cdot2+1\cdot0$ | 7 (active) |
| 2 | $z_{01}=0-2+2+0$ | 0 (ReLU$'(0)=0$ by convention: off) |
| 3 | $z_{10}=3-1+0+0$ | 2 (active) |
| 4 | $z_{11}=1-0+4+0$ | 5 (active) |
| 5 | $S=7+0+2+5$ | 14 |
| 6 | add $K$ on windows $(0,0),(1,0),(1,1)$ | $\dfrac{\partial S}{\partial x}=\begin{pmatrix}1&-1&0\\3&0&-1\\2&2&0\end{pmatrix}$ |

Check: pixel $(1,0)$ lies in window $(0,0)$ at $K_{10}=2$ and in window $(1,0)$ at $K_{00}=1$, total $3$ ✓. Saliency $|\cdot|$ is largest at $(1,0)$.

<div class="fig" role="img" aria-label="Gradient saliency for a one-filter convolution with ReLU and sum">
<svg viewBox="0 0 700 250" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="80" y="49" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">x</text>
<rect x="20" y="56" width="40" height="40" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="40" y="80" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">1</text>
<rect x="60" y="56" width="40" height="40" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="80" y="80" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="100" y="56" width="40" height="40" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="120" y="80" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">2</text>
<rect x="20" y="96" width="40" height="40" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="40" y="120" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">3</text>
<rect x="60" y="96" width="40" height="40" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="80" y="120" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">1</text>
<rect x="100" y="96" width="40" height="40" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="120" y="120" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="20" y="136" width="40" height="40" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="40" y="160" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="60" y="136" width="40" height="40" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="80" y="160" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">2</text>
<rect x="100" y="136" width="40" height="40" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="120" y="160" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">1</text>
<text x="150" y="106" text-anchor="middle" style="fill:var(--fg-2);font-size:22px;font-weight:400">∗</text>
<text x="210" y="69" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">K</text>
<rect x="170" y="76" width="40" height="40" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="190" y="100" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="210" y="76" width="40" height="40" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="230" y="100" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">-1</text>
<rect x="170" y="116" width="40" height="40" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="190" y="140" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">2</text>
<rect x="210" y="116" width="40" height="40" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="230" y="140" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">0</text>
<text x="270" y="106" text-anchor="middle" style="fill:var(--fg-2);font-size:22px;font-weight:400">=</text>
<text x="330" y="69" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">z (before ReLU)</text>
<rect x="290" y="76" width="40" height="40" style="fill:var(--yellow);stroke:var(--line-strong);stroke-width:1"/>
<text x="310" y="100" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">7</text>
<rect x="330" y="76" width="40" height="40" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="350" y="100" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="290" y="116" width="40" height="40" style="fill:var(--yellow);stroke:var(--line-strong);stroke-width:1"/>
<text x="310" y="140" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">2</text>
<rect x="330" y="116" width="40" height="40" style="fill:var(--yellow);stroke:var(--line-strong);stroke-width:1"/>
<text x="350" y="140" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">5</text>
<text x="330" y="180" text-anchor="middle" style="fill:var(--red-ink);font-size:11px;font-weight:600">z₀₁ = 0 ⇒ ReLU′ = 0</text>
<line x1="385" y1="106" x2="436.5" y2="106" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="440,106 433,102.5 433,109.5" style="fill:var(--line-strong)"/>
<text x="412" y="124" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">backward pass</text>
<text x="525" y="49" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">∂S/∂x</text>
<rect x="465" y="56" width="40" height="40" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.43"/>
<text x="485" y="80" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">1</text>
<rect x="505" y="56" width="40" height="40" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.43"/>
<text x="525" y="80" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">-1</text>
<rect x="545" y="56" width="40" height="40" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<text x="565" y="80" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="465" y="96" width="40" height="40" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="1.0"/>
<text x="485" y="120" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">3</text>
<rect x="505" y="96" width="40" height="40" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<text x="525" y="120" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="545" y="96" width="40" height="40" style="fill:var(--red-ink);stroke:var(--surface);stroke-width:1" opacity="0.43"/>
<text x="565" y="120" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">-1</text>
<rect x="465" y="136" width="40" height="40" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.72"/>
<text x="485" y="160" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">2</text>
<rect x="505" y="136" width="40" height="40" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.72"/>
<text x="525" y="160" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">2</text>
<rect x="545" y="136" width="40" height="40" style="fill:var(--blue-ink);stroke:var(--surface);stroke-width:1" opacity="0.15"/>
<text x="565" y="160" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<text x="525" y="195" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:600">|∂S/∂x| is the saliency map</text>
<text x="525" y="212" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">pixel (1,0) = 3 matters most</text>
</svg>
<p class="fig-cap">A 3×3 image x, a 2×2 filter K and the pre-activations z. The position with z = 0 is switched off, so only three of the four windows pass gradient back. Each window adds a copy of K to the pixel gradient; the result (right, red = negative) tells how much each pixel would change the score S = Σ ReLU(z) if nudged.</p>
</div>

### 8.11.4 Why the maps are noisy

- ReLU networks are **piecewise linear**: the gradient is the slope of the *local* linear piece, which can flip sign from one pixel to the next and jump when a unit switches on or off.
- A pixel can matter a lot (removing it kills the class) yet have **zero gradient** because the unit is saturated or ReLU-off at this input. Occlusion (8.10) would catch it; the gradient does not.
- Gradients explain a *tiny* change, not "what is the evidence in the image".
- Averaging the maps over several noisy copies of the image smooths them; guided backpropagation (8.11b) is the course's sharper alternative.

> [!WARNING]
> **[!] Traps.** (1) Gradient is with respect to the **input**, not the weights; the network is not updated. (2) One backward pass for **all** pixels, versus one forward pass **per position** for occlusion. (3) Use $|\text{grad}|$ for the map, since the sign says only the direction of change. (4) For an active ReLU network the map of a single neuron is the same for every input in that linear region.

<details>
<summary><b>Try it yourself</b>: <span class="m" data-tex="h=\mathrm{ReLU}(\mathbf w^\top\mathbf x)"><code class="m-raw">h=\mathrm{ReLU}(\mathbf w^\top\mathbf x)</code></span>, <span class="m" data-tex="\mathbf w=(2,-1,3)"><code class="m-raw">\mathbf w=(2,-1,3)</code></span>. Gradient at <span class="m" data-tex="\mathbf x=(2,1,1)"><code class="m-raw">\mathbf x=(2,1,1)</code></span> and at <span class="m" data-tex="\mathbf x=(0,3,0)"><code class="m-raw">\mathbf x=(0,3,0)</code></span>?</summary>

&nbsp;

$z=4-1+3=6>0$: gradient $=\mathbf w=(2,-1,3)$; the third pixel is most salient. $z=-3<0$: ReLU is off, gradient $=(0,0,0)$.

</details>

---

---

## 8.11b Guided backpropagation

**[Intuition]** The plain gradient mixes two kinds of evidence: pixels that *help* the neuron and pixels that *hurt* it. We mostly want to know what the neuron **likes**. Guided backprop edits the backward pass through every ReLU so that only "positive evidence along active paths" is carried back, which gives crisper pictures. Springenberg et al. (2014) introduced it.

### 8.11b.1 Three rules for one ReLU

Let $f$ be the ReLU's forward input and $R_{l+1}$ the gradient arriving from above.

| Method | Rule for $R_l$ | Keeps |
|---|---|---|
| Standard backprop | $(f>0)\cdot R_{l+1}$ | positions that were active in the forward pass |
| Deconvnet (Zeiler & Fergus) | $(R_{l+1}>0)\cdot R_{l+1}$ | positive incoming values, ignores $f$ |
| Guided backprop | $(f>0)\cdot(R_{l+1}>0)\cdot R_{l+1}$ | both conditions |

### 8.11b.2 [Ex] The classic $3\times3$ example

$f=\begin{pmatrix}1&-1&5\\2&-5&-7\\-3&2&4\end{pmatrix}$, so the forward output is $\begin{pmatrix}1&0&5\\2&0&0\\0&2&4\end{pmatrix}$. Incoming gradient $R=\begin{pmatrix}-2&3&-1\\6&-3&1\\2&-1&3\end{pmatrix}$.

<div class="fig" role="img" aria-label="Backward pass through a ReLU: standard backprop, deconvnet and guided backprop">
<svg viewBox="0 0 700 262" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="68" y="43" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">forward input f</text>
<rect x="14" y="50" width="36" height="36" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="32" y="72" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="50" y="50" width="36" height="36" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="68" y="72" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">-1</text>
<rect x="86" y="50" width="36" height="36" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="104" y="72" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">5</text>
<rect x="14" y="86" width="36" height="36" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="32" y="108" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">2</text>
<rect x="50" y="86" width="36" height="36" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="68" y="108" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">-5</text>
<rect x="86" y="86" width="36" height="36" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="104" y="108" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">-7</text>
<rect x="14" y="122" width="36" height="36" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="32" y="144" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">-3</text>
<rect x="50" y="122" width="36" height="36" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="68" y="144" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">2</text>
<rect x="86" y="122" width="36" height="36" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="104" y="144" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">4</text>
<text x="208" y="43" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">incoming R</text>
<rect x="154" y="50" width="36" height="36" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="172" y="72" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">-2</text>
<rect x="190" y="50" width="36" height="36" style="fill:var(--yellow);stroke:var(--line-strong);stroke-width:1"/>
<text x="208" y="72" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">3</text>
<rect x="226" y="50" width="36" height="36" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="244" y="72" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">-1</text>
<rect x="154" y="86" width="36" height="36" style="fill:var(--yellow);stroke:var(--line-strong);stroke-width:1"/>
<text x="172" y="108" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">6</text>
<rect x="190" y="86" width="36" height="36" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="208" y="108" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">-3</text>
<rect x="226" y="86" width="36" height="36" style="fill:var(--yellow);stroke:var(--line-strong);stroke-width:1"/>
<text x="244" y="108" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="154" y="122" width="36" height="36" style="fill:var(--yellow);stroke:var(--line-strong);stroke-width:1"/>
<text x="172" y="144" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">2</text>
<rect x="190" y="122" width="36" height="36" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="208" y="144" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">-1</text>
<rect x="226" y="122" width="36" height="36" style="fill:var(--yellow);stroke:var(--line-strong);stroke-width:1"/>
<text x="244" y="144" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">3</text>
<text x="348" y="43" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">backprop</text>
<rect x="294" y="50" width="36" height="36" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="312" y="72" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">-2</text>
<rect x="330" y="50" width="36" height="36" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="348" y="72" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="366" y="50" width="36" height="36" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="384" y="72" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">-1</text>
<rect x="294" y="86" width="36" height="36" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="312" y="108" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">6</text>
<rect x="330" y="86" width="36" height="36" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="348" y="108" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="366" y="86" width="36" height="36" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="384" y="108" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="294" y="122" width="36" height="36" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="312" y="144" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="330" y="122" width="36" height="36" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="348" y="144" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">-1</text>
<rect x="366" y="122" width="36" height="36" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="384" y="144" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">3</text>
<text x="488" y="43" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">deconvnet</text>
<rect x="434" y="50" width="36" height="36" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="452" y="72" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="470" y="50" width="36" height="36" style="fill:var(--red);stroke:var(--line-strong);stroke-width:1"/>
<text x="488" y="72" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">3</text>
<rect x="506" y="50" width="36" height="36" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="524" y="72" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="434" y="86" width="36" height="36" style="fill:var(--red);stroke:var(--line-strong);stroke-width:1"/>
<text x="452" y="108" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">6</text>
<rect x="470" y="86" width="36" height="36" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="488" y="108" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="506" y="86" width="36" height="36" style="fill:var(--red);stroke:var(--line-strong);stroke-width:1"/>
<text x="524" y="108" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="434" y="122" width="36" height="36" style="fill:var(--red);stroke:var(--line-strong);stroke-width:1"/>
<text x="452" y="144" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">2</text>
<rect x="470" y="122" width="36" height="36" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="488" y="144" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="506" y="122" width="36" height="36" style="fill:var(--red);stroke:var(--line-strong);stroke-width:1"/>
<text x="524" y="144" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">3</text>
<text x="628" y="43" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">guided</text>
<rect x="574" y="50" width="36" height="36" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="592" y="72" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="610" y="50" width="36" height="36" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="628" y="72" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="646" y="50" width="36" height="36" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="664" y="72" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="574" y="86" width="36" height="36" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="592" y="108" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">6</text>
<rect x="610" y="86" width="36" height="36" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="628" y="108" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="646" y="86" width="36" height="36" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="664" y="108" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="574" y="122" width="36" height="36" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="592" y="144" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="610" y="122" width="36" height="36" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="628" y="144" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">0</text>
<rect x="646" y="122" width="36" height="36" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="664" y="144" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">3</text>
<text x="68" y="178" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">(f &gt; 0) blue</text>
<text x="208" y="178" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">(R &gt; 0) yellow</text>
<text x="348" y="178" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">(f&gt;0)·R</text>
<text x="488" y="178" text-anchor="middle" style="fill:var(--red-ink);font-size:11.5px;font-weight:700">(R&gt;0)·R</text>
<text x="628" y="178" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">(f&gt;0)(R&gt;0)·R</text>
<text x="350" y="214" text-anchor="middle" style="fill:var(--fg-2);font-size:11.5px;font-weight:400">guided keeps only paths that were active going forward and push the neuron up going backward</text>
<text x="350" y="234" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">non-zero cells: 5 for backprop, 5 for deconvnet, 2 for guided</text>
</svg>
<p class="fig-cap">Same forward input f and same incoming gradient R, three different backward rules. Highlighted cells are non-zero. Standard backprop keeps the positions that were active in the forward pass (f &gt; 0); the deconvnet keeps positive incoming values; guided backprop keeps only positions satisfying both, so only the two cells where f &gt; 0 and R &gt; 0 survive.</p>
</div>

**Line by line** (cell by cell, row-major):

| Cell | $f$ | $R$ | backprop $(f>0)R$ | deconvnet $(R>0)R$ | guided |
|---|---|---|---|---|---|
| (0,0) | 1 | −2 | −2 | 0 | 0 |
| (0,1) | −1 | 3 | 0 | 3 | 0 |
| (0,2) | 5 | −1 | −1 | 0 | 0 |
| (1,0) | 2 | 6 | 6 | 6 | **6** |
| (1,1) | −5 | −3 | 0 | 0 | 0 |
| (1,2) | −7 | 1 | 0 | 1 | 0 |
| (2,0) | −3 | 2 | 0 | 2 | 0 |
| (2,1) | 2 | −1 | −1 | 0 | 0 |
| (2,2) | 4 | 3 | 3 | 3 | **3** |

Results: backprop $\begin{pmatrix}-2&0&-1\\6&0&0\\0&-1&3\end{pmatrix}$, deconvnet $\begin{pmatrix}0&3&0\\6&0&1\\2&0&3\end{pmatrix}$, guided $\begin{pmatrix}0&0&0\\6&0&0\\0&0&3\end{pmatrix}$.

**Why sharper.** A cell survives guided backprop only if the unit was **on** in the forward pass *and* increasing it would **increase** the neuron above. Negative contributions (suppressors) and paths through units that never fired are removed at every layer, so the surviving pixels are those that positively explain the activation. Deconvnet ignores whether the unit fired, so it can reconstruct patterns the image never contained. Guided backprop is not a true gradient any more; it is a modified backward rule.

> [!WARNING]
> **[!] Traps.** (1) The three rules differ **only** in the ReLU masks; the weights and the convolutions are used in the same way. (2) Guided is the *intersection* of the other two masks. If all $f>0$, guided $=$ deconvnet; if all $R>0$, guided $=$ standard backprop. (3) The forward pass is the same for all three. (4) Which cells survive depends on both signs; do not mask using $f$ alone.

<details>
<summary><b>Try it yourself</b>: <span class="m" data-tex="f=\begin{pmatrix}2&amp;-1\\-3&amp;4\end{pmatrix}"><code class="m-raw">f=\begin{pmatrix}2&amp;-1\\-3&amp;4\end{pmatrix}</code></span>, <span class="m" data-tex="R=\begin{pmatrix}-1&amp;2\\5&amp;3\end{pmatrix}"><code class="m-raw">R=\begin{pmatrix}-1&amp;2\\5&amp;3\end{pmatrix}</code></span>. Give all three results.</summary>

&nbsp;

Backprop $\begin{pmatrix}-1&0\\0&3\end{pmatrix}$; deconvnet $\begin{pmatrix}0&2\\5&3\end{pmatrix}$; guided $\begin{pmatrix}0&0\\0&3\end{pmatrix}$.

</details>

---

---

## 8.12 Optimization over images

**[Intuition]** In training we fix the image and change the weights to lower the loss. Visualisation **swaps the roles**: freeze the weights and change the **pixels** to make a chosen output large. The image that grows is "what the network thinks class $c$ looks like".

### 8.12.1 Class-model visualisation (Simonyan et al. 2013)

$$\mathbf x^*=\arg\max_{\mathbf x}\ S_c(\mathbf x)-\lambda\|\mathbf x\|_2^2 .$$

Algorithm: start from the zero image (or the mean image), repeat $\mathbf x\leftarrow\mathbf x+\eta\big(\nabla_{\mathbf x}S_c-2\lambda\mathbf x\big)$; the gradient comes from the same backward pass as 8.11. The weights never change.

<div class="fig" role="img" aria-label="Class-model visualisation: gradient ascent on the image with the weights fixed">
<svg viewBox="0 0 700 262" width="700" style="font-family:var(--font)" aria-hidden="true">
<rect x="10" y="20" width="120" height="46" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="70" y="40.8" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">image x</text>
<text x="70" y="55.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">start: zero image</text>
<rect x="10" y="100" width="120" height="46" rx="8" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="70" y="120.8" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">network</text>
<text x="70" y="135.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">weights frozen</text>
<rect x="10" y="180" width="120" height="46" rx="8" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.5"/>
<text x="70" y="200.8" text-anchor="middle" style="fill:var(--yellow-ink);font-size:11.5px;font-weight:700">score S_c(x)</text>
<text x="70" y="215.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">not the softmax</text>
<line x1="70" y1="66" x2="70" y2="94.5" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="70,98 73.5,91 66.5,91" style="fill:var(--line-strong)"/>
<line x1="70" y1="146" x2="70" y2="174.5" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="70,178 73.5,171 66.5,171" style="fill:var(--line-strong)"/>
<line x1="130" y1="203" x2="175" y2="203" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<line x1="175" y1="203" x2="175" y2="43" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<line x1="175" y1="43" x2="135.5" y2="43" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="132,43 139,46.5 139,39.5" style="fill:var(--line-strong)"/>
<text x="236" y="120" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:600">x ← x + η(∇ₓS_c − 2λx)</text>
<text x="525" y="24" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">objective S − λ‖x‖² (η = 0.1)</text>
<line x1="380" y1="206" x2="670" y2="206" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="380" y1="160.7" x2="670" y2="160.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="380" y1="115.3" x2="670" y2="115.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="380" y1="70" x2="670" y2="70" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="380" y1="36" x2="380" y2="206" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="452.5" y1="36" x2="452.5" y2="206" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="525" y1="36" x2="525" y2="206" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="597.5" y1="36" x2="597.5" y2="206" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="670" y1="36" x2="670" y2="206" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="380" y1="206" x2="670" y2="206" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="380" y1="36" x2="380" y2="206" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="380" y="221" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="452.5" y="221" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">3</text>
<text x="525" y="221" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">6</text>
<text x="597.5" y="221" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">9</text>
<text x="670" y="221" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">12</text>
<text x="373" y="210" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="373" y="164.7" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="373" y="119.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">4</text>
<text x="373" y="74" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">6</text>
<text x="525" y="237" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">ascent step t</text>
<polyline points="380,206 404.2,175.9 428.3,151.4 452.5,131.7 476.7,115.6 500.8,102.7 525,92.1 549.2,83.6 573.3,76.7 597.5,71.1 621.7,66.6 645.8,63 670,60" fill="none" style="stroke:var(--green-ink);stroke-width:2.6;stroke-linejoin:round"/>
<circle cx="380" cy="206" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="404.2" cy="175.9" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="428.3" cy="151.4" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="452.5" cy="131.7" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="476.7" cy="115.6" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="500.8" cy="102.7" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="525" cy="92.1" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="549.2" cy="83.6" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="573.3" cy="76.7" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="597.5" cy="71.1" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="621.7" cy="66.6" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="645.8" cy="63" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="670" cy="60" r="3.2" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<line x1="380" y1="47.3" x2="670" y2="47.3" style="stroke:var(--red-ink);stroke-width:1.5;stroke-linecap:round;stroke-dasharray:5 4"/>
<text x="670" y="42.3" text-anchor="end" style="fill:var(--red-ink);font-size:10.5px;font-weight:600">maximum 7</text>
<text x="410.2" y="189.9" text-anchor="start" style="fill:var(--green-ink);font-size:10.5px;font-weight:700">1.33</text>
<text x="458.5" y="145.7" text-anchor="start" style="fill:var(--green-ink);font-size:10.5px;font-weight:700">3.28</text>
</svg>
<p class="fig-cap">Left: the loop. The image is the only thing that changes; the gradient of the class score S_c with respect to the pixels is added to the image after a small L2 shrink. Right: for the linear toy S = wᵀx with ‖w‖² = 14 and λ = 0.5, the objective S − λ‖x‖² climbs from 0 towards its maximum 7, reached at x* = w/(2λ) = w.</p>
</div>

**Why $S_c$ and not the softmax probability?** The probability $P_c=e^{S_c}/\sum_k e^{S_k}$ can be raised by *lowering the other scores*, so the optimiser may never make the picture look like class $c$. Numbers: scores $(3,1)$ give $P_1=0.881$; keep $S_1=3$ but push the other score to $-1$ and $P_1=0.982$ with no change in what class 1 "sees".

**Regularisers.** Without them the result is high-frequency noise that fools the net. L2 (as above) keeps pixel values small; later work (Yosinski et al. 2015) adds periodic Gaussian blur, random jitter / shifts and clipping to get natural-looking pictures.

### 8.12.2 [Ex] A linear toy with the closed form

$S(\mathbf x)=\mathbf w^\top\mathbf x$, $\mathbf w=(2,-1,3)$, $\|\mathbf w\|^2=14$, $\lambda=0.5$. The gradient of $\mathbf w^\top\mathbf x-\lambda\|\mathbf x\|^2$ is $\mathbf w-2\lambda\mathbf x=0$, so

$$\mathbf x^*=\frac{\mathbf w}{2\lambda}=\mathbf w=(2,-1,3),\qquad J^*=\|\mathbf w\|^2/(4\lambda)=7 .$$

The solution points along the weights, as in 8.9. Gradient ascent from $\mathbf x_0=0$ with $\eta=0.1$:

| Step | $\mathbf x$ | gradient $\mathbf w-\mathbf x$ | $J=\mathbf w^\top\mathbf x-\tfrac12\|\mathbf x\|^2$ |
|---|---|---|---|
| 0 | $(0,0,0)$ | $(2,-1,3)$ | 0 |
| 1 | $0.1\mathbf w=(0.2,-0.1,0.3)$ | $0.9\mathbf w$ | 1.33 |
| 2 | $0.19\mathbf w=(0.38,-0.19,0.57)$ | $0.81\mathbf w$ | 2.407 |
| 3 | $0.271\mathbf w=(0.542,-0.271,0.813)$ | $0.729\mathbf w$ | 3.280 |

In general $\mathbf x_t=(1-0.9^t)\mathbf w\to\mathbf w$. Each step closes 10% of the remaining gap.

> [!WARNING]
> **[!] Traps.** (1) Maximise the **score** $S_c$, not the softmax probability. (2) The weights are frozen; the **image** is the variable. (3) Without the regulariser the image is unrecognisable noise. (4) Start at zero (or mean) image, not at a real photo, otherwise you visualise that photo. (5) The sign: ascent (maximise), minus the penalty.

<details>
<summary><b>Try it yourself</b>: <span class="m" data-tex="S=\mathbf w^\top\mathbf x"><code class="m-raw">S=\mathbf w^\top\mathbf x</code></span>, <span class="m" data-tex="\mathbf w=(4,-2)"><code class="m-raw">\mathbf w=(4,-2)</code></span>, <span class="m" data-tex="\lambda=0.25"><code class="m-raw">\lambda=0.25</code></span>, <span class="m" data-tex="\eta=0.5"><code class="m-raw">\eta=0.5</code></span>, start <span class="m" data-tex="0"><code class="m-raw">0</code></span>. Closed form and the first two ascent steps?</summary>

&nbsp;

$\mathbf x^*=\mathbf w/(2\lambda)=(8,-4)$. Gradient $\mathbf w-0.5\mathbf x$. Step 1: $\mathbf x=0.5\mathbf w=(2,-1)$. Step 2: gradient $(3,-1.5)$, $\mathbf x=(3.5,-1.75)$.

</details>

---

---

## 8.13 Create images from embeddings

**[Intuition]** A deep layer compresses an image into a vector $\phi(\mathbf x)$. How much of the picture is still in it? Try to **rebuild an image whose embedding equals the given one**. What comes back shows what the layer kept and what it threw away.

### 8.13.1 Inverting a representation (Mahendran & Vedaldi 2015)

Given $\phi_0=\phi(\mathbf x_0)$ (for example the fc7 vector of a photo) find

$$\mathbf x^*=\arg\min_{\mathbf x}\ \|\phi(\mathbf x)-\phi_0\|^2+\lambda\,\mathcal R(\mathbf x),$$

by gradient descent on the pixels (same machinery as 8.12). Regularisers $\mathcal R$: the $\alpha$-norm $\|\mathbf x\|_\alpha^\alpha$ (keeps pixel values in range) and **total variation** (prefers smooth, edge-sparse images).

Findings: from early conv layers the reconstruction is almost the original photo; from deep layers (fc6, fc7) colours, exact positions and textures are lost and **objects, parts and layout survive in warped form**. Deeper = more invariant, more semantic, less pixel-accurate.

### 8.13.2 [Ex] Many images, one embedding

Let $\phi(\mathbf x)=A\mathbf x$ with $A=\begin{pmatrix}1&0&1\\0&1&1\end{pmatrix}$ (3 inputs to 2 outputs, so information must be lost). Original $\mathbf x_0=(3,1,2)$, so $\phi_0=(5,3)$.

<div class="fig" role="img" aria-label="Inverting a representation: many images share one embedding, a regulariser picks one">
<svg viewBox="0 0 700 270" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="160" y="24" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">images with φ(x) = 4</text>
<line x1="50" y1="226" x2="270" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="183.8" x2="270" y2="183.8" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="141.6" x2="270" y2="141.6" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="99.3" x2="270" y2="99.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="57.1" x2="270" y2="57.1" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="36" x2="50" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="98.9" y1="36" x2="98.9" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="147.8" y1="36" x2="147.8" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="196.7" y1="36" x2="196.7" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="245.6" y1="36" x2="245.6" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="226" x2="270" y2="226" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="50" y1="36" x2="50" y2="226" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="50" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="98.9" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="147.8" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="196.7" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">3</text>
<text x="245.6" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">4</text>
<text x="43" y="230" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="43" y="187.8" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="43" y="145.6" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="43" y="103.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">3</text>
<text x="43" y="61.1" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">4</text>
<text x="160" y="257" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">x₁</text>
<text x="14" y="131" text-anchor="middle" transform="rotate(-90 14 131)" style="fill:var(--fg-2);font-size:11px;font-weight:400">x₂</text>
<line x1="50" y1="57.1" x2="245.6" y2="226" style="stroke:var(--blue-ink);stroke-width:2.6;stroke-linecap:round"/>
<polyline points="204.6,223.3 204.3,218.1 203.9,212.9 203.1,207.7 202.2,202.5 201,197.4 199.6,192.3 197.9,187.2 196.1,182.2 194,177.3 191.6,172.5 189.1,167.7 186.3,163 183.4,158.5 180.2,154 176.8,149.6 173.3,145.4 169.5,141.3 165.6,137.3 161.4,133.5 157.2,129.8 152.7,126.2 148.1,122.8 143.3,119.5 138.4,116.5 133.4,113.6 128.2,110.8 122.9,108.3 117.5,105.9 112,103.7 106.4,101.7 100.7,99.9 94.9,98.2 89.1,96.8 83.2,95.6 77.2,94.6 71.2,93.7 65.2,93.1 59.2,92.7 53.1,92.5" fill="none" style="stroke:var(--muted);stroke-width:1.2;stroke-linejoin:round;stroke-dasharray:4 4"/>
<circle cx="196.7" cy="183.8" r="4.5" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<text x="203.7" y="177.8" text-anchor="start" style="fill:var(--red-ink);font-size:10.5px;font-weight:600">original (3,1)</text>
<circle cx="147.8" cy="141.6" r="4.5" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<text x="139.8" y="135.6" text-anchor="end" style="fill:var(--green-ink);font-size:10.5px;font-weight:600">min-norm (2,2)</text>
<text x="365" y="63" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">flat</text>
<rect x="320" y="70" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="335" y="89" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">2</text>
<rect x="350" y="70" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="365" y="89" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">2</text>
<rect x="380" y="70" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="395" y="89" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">2</text>
<rect x="320" y="100" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="335" y="119" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">2</text>
<rect x="350" y="100" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="365" y="119" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">2</text>
<rect x="380" y="100" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="395" y="119" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">2</text>
<rect x="320" y="130" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="335" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">2</text>
<rect x="350" y="130" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="365" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">2</text>
<rect x="380" y="130" width="30" height="30" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1"/>
<text x="395" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:500">2</text>
<text x="365" y="190" text-anchor="middle" style="fill:var(--green-ink);font-size:12px;font-weight:700">TV = 0</text>
<text x="491" y="63" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">edge</text>
<rect x="446" y="70" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="461" y="89" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="476" y="70" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="491" y="89" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="506" y="70" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="521" y="89" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">3</text>
<rect x="446" y="100" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="461" y="119" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="476" y="100" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="491" y="119" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="506" y="100" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="521" y="119" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">3</text>
<rect x="446" y="130" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="461" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="476" y="130" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="491" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="506" y="130" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="521" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">3</text>
<text x="491" y="190" text-anchor="middle" style="fill:var(--yellow-ink);font-size:12px;font-weight:700">TV = 6</text>
<text x="617" y="63" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">checker</text>
<rect x="572" y="70" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="587" y="89" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="602" y="70" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="617" y="89" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">3</text>
<rect x="632" y="70" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="647" y="89" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="572" y="100" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="587" y="119" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">3</text>
<rect x="602" y="100" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="617" y="119" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="632" y="100" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="647" y="119" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">3</text>
<rect x="572" y="130" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="587" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="602" y="130" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="617" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">3</text>
<rect x="632" y="130" width="30" height="30" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="647" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<text x="617" y="190" text-anchor="middle" style="fill:var(--red-ink);font-size:12px;font-weight:700">TV = 24</text>
<text x="500" y="226" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">TV = Σ |neighbour differences| (right and down)</text>
</svg>
<p class="fig-cap">Left: a toy embedding φ(x) = x₁ + x₂ = 4. Every point on the blue line gives the same embedding; the original image (3, 1) is one of them, and the minimum-norm solution (2, 2) is another, closer to the origin. Right: total variation of three 3×3 images: smooth 0, a single edge 6, a checkerboard 24, so the TV penalty prefers the smooth ones.</p>
</div>

| Line | Calculation | Result |
|---|---|---|
| 1 | $\phi_0=A\mathbf x_0$ | $(3+2,\ 1+2)=(5,3)$ |
| 2 | null space: $A\mathbf n=0\Rightarrow n_1=-n_3,\ n_2=-n_3$ | $\mathbf n=(1,1,-1)$ |
| 3 | every $\mathbf x_0+t\mathbf n$ has the same $\phi$; e.g. $t=1$ | $(4,2,1)\to(5,3)$ ✓ |
| 4 | $AA^\top=\begin{pmatrix}2&1\\1&2\end{pmatrix}$, inverse $\tfrac13\begin{pmatrix}2&-1\\-1&2\end{pmatrix}$ | |
| 5 | $(AA^\top)^{-1}\phi_0=\tfrac13(10-3,\,-5+6)$ | $(7/3,\,1/3)$ |
| 6 | $\mathbf x^+=A^\top(\cdot)$ (pseudoinverse) | $(7/3,\,1/3,\,8/3)$ |
| 7 | $\|\mathbf x^+\|^2=(49+1+64)/9$ vs $\|\mathbf x_0\|^2$ | 12.67 < 14 |
| 8 | $\mathbf x_0-\mathbf x^+$ | $\tfrac23(1,1,-1)$, parallel to $\mathbf n$ ✓ |

The minimum-norm solution reproduces $\phi_0$ exactly but is **not** the original. A CNN's $\phi$ is nonlinear and loses much more, so many images map to (nearly) the same vector; the regulariser chooses a natural-looking one.

**Total variation** (anisotropic form: sum of absolute differences between horizontal and vertical neighbours; Mahendran & Vedaldi use a $\beta$-power version):

| Image | TV |
|---|---|
| constant $\begin{pmatrix}2&2&2\\2&2&2\\2&2&2\end{pmatrix}$ | 0 |
| one vertical edge, columns $(1,1,3)$ in every row | 3 rows $\times\vert 3-1\vert =6$ |
| checkerboard $\begin{pmatrix}1&3&1\\3&1&3\\1&3&1\end{pmatrix}$ | $12$ neighbour pairs $\times2=24$ |

> [!WARNING]
> **[!] Traps.** (1) The problem is **ill-posed**: the answer is one of many, and the regulariser decides which. (2) A good match in embedding space does not mean a good match in pixel space. (3) Deeper layer = blurrier, more abstract reconstruction. (4) We optimise the *image*; $\phi$'s weights stay fixed. (5) Without a regulariser the pixels can drift out of the valid range.

<details>
<summary><b>Try it yourself</b>: <span class="m" data-tex="A=\begin{pmatrix}1&amp;1&amp;0\\0&amp;1&amp;1\end{pmatrix}"><code class="m-raw">A=\begin{pmatrix}1&amp;1&amp;0\\0&amp;1&amp;1\end{pmatrix}</code></span>, <span class="m" data-tex="\phi_0=(2,4)"><code class="m-raw">\phi_0=(2,4)</code></span>. Dimension of the null space and the minimum-norm <span class="m" data-tex="\mathbf x"><code class="m-raw">\mathbf x</code></span>?</summary>

&nbsp;

Null space has dimension $3-2=1$. $AA^\top=\begin{pmatrix}2&1\\1&2\end{pmatrix}$; $(AA^\top)^{-1}\phi_0=\tfrac13(4-4,\,-2+8)=(0,2)$; $\mathbf x^+=A^\top(0,2)=(0,2,2)$. Check $A\mathbf x^+=(2,4)$ ✓.

</details>

---

---

## 8.14 Deep Dream

**[Intuition]** Ask the network "what do you see in this picture?" and then **change the picture so that it sees more of it**. Repeat. If a cloud vaguely resembles a dog, the next picture has a clearer dog, which the network sees even better, and so on. A feedback loop that amplifies whatever the chosen layer already detects. (Mordvintsev et al. 2015.)

### 8.14.1 The algorithm

1. Choose a layer and run the image forward to get its activations $\mathbf h$.
2. Define the objective $\mathcal L=\tfrac12\|\mathbf h\|^2$. Then $\dfrac{\partial\mathcal L}{\partial\mathbf h}=\mathbf h$: **the gradient we inject at the layer equals the activations themselves**, so large activations are pushed up most.
3. Backpropagate that gradient to the pixels: $\partial\mathcal L/\partial\mathbf x$.
4. **Gradient ascent** on the image: $\mathbf x\leftarrow\mathbf x+\eta\,\partial\mathcal L/\partial\mathbf x$ (in practice the step is normalised by the mean absolute gradient).
5. Repeat.

```mermaid
flowchart LR
  X(("image x")):::core --> N(("CNN up to<br/>chosen layer")):::good
  N --> H(("activations h")):::q
  H -- "L = ½‖h‖²<br/>∂L/∂h = h" --> B(("backprop to<br/>the pixels")):::warn
  B -- "x ← x + η ∂L/∂x" --> X
  classDef core fill:#E6ECF5,stroke:#1F3A60,stroke-width:3px,color:#1F3A60,font-weight:bold
  classDef good fill:#E3F1EE,stroke:#14645A,stroke-width:3px,color:#14645A,font-weight:bold
  classDef q fill:#EEE8F5,stroke:#5A3C82,stroke-width:3px,color:#5A3C82,font-weight:bold
  classDef warn fill:#F6E6E6,stroke:#962828,stroke-width:3px,color:#962828,font-weight:bold
```

**Layer choice.** Low layers amplify strokes, edges and textures. Higher layers amplify parts and objects: eyes, faces, dog heads. Tricks that make the pictures usable: **octaves** (run on the image at several scales, finest last), random **jitter** (shift the image before each step), clipping to the valid pixel range.

Difference from 8.12: there the start is a blank image and the target a class score; here the start is a real photo and the target is "whatever this layer already responds to".

### 8.14.2 [Ex] One layer by hand

$h=\mathrm{ReLU}(W\mathbf x)$ with $W=\begin{pmatrix}1&-1\\2&1\\-1&-1\end{pmatrix}$, start $\mathbf x=(1,2)$, $\eta=0.1$. The gradient is $\partial\mathcal L/\partial\mathbf x=W^\top\big(\mathbf h\odot\mathbb 1[\mathbf z>0]\big)$, which equals $W^\top\mathbf h$ because inactive units already have $h=0$.

| Step | $\mathbf x$ | $\mathbf z=W\mathbf x$ | $\mathbf h$ | $\mathcal L$ | $W^\top\mathbf h$ |
|---|---|---|---|---|---|
| 0 | $(1,2)$ | $(-1,4,-3)$ | $(0,4,0)$ | 8 | $(8,4)$ |
| 1 | $(1.8,2.4)$ | $(-0.6,6,-4.2)$ | $(0,6,0)$ | 18 | $(12,6)$ |
| 2 | $(3.0,3.0)$ | $(0,9,-6)$ | $(0,9,0)$ | 40.5 | $(18,9)$ |
| 3 | $(4.8,3.9)$ | $(0.9,13.5,-8.7)$ | $(0.9,13.5,0)$ | 91.53 | $(27.9,12.6)$ |

(Step 0 check: $z_2=2\cdot1+1\cdot2=4$; $W^\top(0,4,0)=4\cdot(2,1)=(8,4)$; new $\mathbf x=(1,2)+0.1(8,4)=(1.8,2.4)$ ✓.)

<div class="fig" role="img" aria-label="Deep Dream amplification on a tiny ReLU layer">
<svg viewBox="0 0 700 270" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="185" y="24" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">image coordinates (x₁, x₂)</text>
<line x1="50" y1="226" x2="320" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="162.7" x2="320" y2="162.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="99.3" x2="320" y2="99.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="36" x2="320" y2="36" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="36" x2="50" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="113.5" y1="36" x2="113.5" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="177.1" y1="36" x2="177.1" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="240.6" y1="36" x2="240.6" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="304.1" y1="36" x2="304.1" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="50" y1="226" x2="320" y2="226" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="50" y1="36" x2="50" y2="226" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="50" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="113.5" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="177.1" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">4</text>
<text x="240.6" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">6</text>
<text x="304.1" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">8</text>
<text x="43" y="230" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="43" y="166.7" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="43" y="103.3" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">4</text>
<text x="43" y="40" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">6</text>
<text x="185" y="257" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">x₁</text>
<text x="14" y="131" text-anchor="middle" transform="rotate(-90 14 131)" style="fill:var(--fg-2);font-size:11px;font-weight:400">x₂</text>
<polyline points="81.8,162.7 107.2,150 145.3,131 202.5,102.5 291.1,62.6" fill="none" style="stroke:var(--blue-ink);stroke-width:2.4;stroke-linejoin:round"/>
<circle cx="81.8" cy="162.7" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="107.2" cy="150" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="145.3" cy="131" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="202.5" cy="102.5" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<circle cx="291.1" cy="62.6" r="3.2" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="77.8" y="178.7" text-anchor="start" style="fill:var(--blue-ink);font-size:10.5px;font-weight:700">t=0</text>
<text x="103.2" y="166" text-anchor="end" style="fill:var(--blue-ink);font-size:10.5px;font-weight:700">t=1</text>
<text x="141.3" y="147" text-anchor="end" style="fill:var(--blue-ink);font-size:10.5px;font-weight:700">t=2</text>
<text x="198.5" y="118.5" text-anchor="end" style="fill:var(--blue-ink);font-size:10.5px;font-weight:700">t=3</text>
<text x="287.1" y="78.6" text-anchor="end" style="fill:var(--blue-ink);font-size:10.5px;font-weight:700">t=4</text>
<text x="535" y="24" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">objective ½‖h‖²</text>
<line x1="400" y1="226" x2="670" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="400" y1="184.7" x2="670" y2="184.7" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="400" y1="143.4" x2="670" y2="143.4" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="400" y1="102.1" x2="670" y2="102.1" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="400" y1="60.8" x2="670" y2="60.8" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="400" y1="36" x2="400" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="467.5" y1="36" x2="467.5" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="535" y1="36" x2="535" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="602.5" y1="36" x2="602.5" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="670" y1="36" x2="670" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="400" y1="226" x2="670" y2="226" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="400" y1="36" x2="400" y2="226" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="400" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="467.5" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="535" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="602.5" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">3</text>
<text x="670" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">4</text>
<text x="393" y="230" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="393" y="188.7" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">50</text>
<text x="393" y="147.4" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">100</text>
<text x="393" y="106.1" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">150</text>
<text x="393" y="64.8" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">200</text>
<text x="535" y="257" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">step t</text>
<polyline points="400,219.4 467.5,211.1 535,192.5 602.5,150.4 670,52.7" fill="none" style="stroke:var(--red-ink);stroke-width:2.6;stroke-linejoin:round"/>
<circle cx="400" cy="219.4" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="467.5" cy="211.1" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="535" cy="192.5" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="602.5" cy="150.4" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="670" cy="52.7" r="3.2" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<text x="406" y="211.4" text-anchor="start" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">8</text>
<text x="473.5" y="203.1" text-anchor="start" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">18</text>
<text x="541" y="184.5" text-anchor="start" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">40.5</text>
<text x="594.5" y="146.4" text-anchor="end" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">91.53</text>
<text x="662" y="48.7" text-anchor="end" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">209.81</text>
</svg>
<p class="fig-cap">h = ReLU(Wx) with the objective ½‖h‖². Left: the image x moves along the gradient and drifts to larger values. Right: the objective grows roughly geometrically (8, 18, 40.5, 91.5, 210), because each step makes the active units even more active; at step 3 a second unit switches on. Real Deep Dream normalises the step to stop this blow-up.</p>
</div>

The objective roughly doubles each step: the strong unit becomes stronger (amplification). At step 3 the first unit wakes up as well. Without normalisation and clipping the image would blow up, hence the normalised step in practice.

> [!WARNING]
> **[!] Traps.** (1) It is **gradient ascent** (plus sign), unlike training. (2) The injected gradient equals the activation: $\partial(\tfrac12\|\mathbf h\|^2)/\partial\mathbf h=\mathbf h$. (3) The weights stay fixed; the image changes. (4) Which layer you choose decides the character of the dream. (5) Deep Dream starts from a real image, class visualisation (8.12) from a blank one.

<details>
<summary><b>Try it yourself</b>: with the <span class="m" data-tex="W"><code class="m-raw">W</code></span> above, one step from <span class="m" data-tex="\mathbf x=(1,2)"><code class="m-raw">\mathbf x=(1,2)</code></span> with <span class="m" data-tex="\eta=0.25"><code class="m-raw">\eta=0.25</code></span>. New <span class="m" data-tex="\mathbf x"><code class="m-raw">\mathbf x</code></span> and new <span class="m" data-tex="\mathcal L"><code class="m-raw">\mathcal L</code></span>?</summary>

&nbsp;

Gradient $(8,4)$, so $\mathbf x=(1+2,\,2+1)=(3,3)$. $\mathbf z=(0,9,-6)$, $\mathbf h=(0,9,0)$, $\mathcal L=40.5$ (up from 8).

</details>

---

---

## 8.15 Deep Art

**[Intuition]** A painting has a **what** (the objects and layout) and a **how** (brush strokes, colour palette, texture). Gatys et al. (2015) separate the two inside a CNN: deep feature maps carry the "what", correlations between channels carry the "how". Build a new image that has the content of a photo and the style of a painting.

### 8.15.1 The pipeline

<div class="fig" role="img" aria-label="Neural style transfer pipeline">
<svg viewBox="0 0 700 300" width="700" style="font-family:var(--font)" aria-hidden="true">
<rect x="0" y="14" width="110" height="44" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="55" y="33.8" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">content c</text>
<text x="55" y="48.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">photo</text>
<rect x="0" y="118" width="110" height="44" rx="8" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.5"/>
<text x="55" y="137.8" text-anchor="middle" style="fill:var(--yellow-ink);font-size:11.5px;font-weight:700">generated x</text>
<text x="55" y="152.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">start: noise or c</text>
<rect x="0" y="222" width="110" height="44" rx="8" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.5"/>
<text x="55" y="241.8" text-anchor="middle" style="fill:var(--red-ink);font-size:11.5px;font-weight:700">style s</text>
<text x="55" y="256.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">painting</text>
<rect x="160" y="100" width="140" height="80" rx="8" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="230" y="137.8" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">frozen CNN φ</text>
<text x="230" y="152.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">(VGG conv layers)</text>
<text x="230" y="165.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">features per layer</text>
<line x1="110" y1="36" x2="156.5" y2="136.8" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="158,140 158.2,132.2 151.9,135.1" style="fill:var(--line-strong)"/>
<line x1="110" y1="140" x2="154.5" y2="140" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="158,140 151,136.5 151,143.5" style="fill:var(--line-strong)"/>
<line x1="110" y1="244" x2="156.5" y2="143.2" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="158,140 151.9,144.9 158.2,147.8" style="fill:var(--line-strong)"/>
<rect x="360" y="4" width="170" height="64" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="445" y="33.8" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">content loss</text>
<text x="445" y="48.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">‖φ_l(x) − φ_l(c)‖²</text>
<text x="445" y="61.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">deep layer</text>
<rect x="360" y="110" width="170" height="64" rx="8" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.5"/>
<text x="445" y="139.8" text-anchor="middle" style="fill:var(--red-ink);font-size:11.5px;font-weight:700">style loss</text>
<text x="445" y="154.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">Σ_l w_l ‖G_l(x) − G_l(s)‖²</text>
<text x="445" y="167.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">Gram matrices, many layers</text>
<line x1="300" y1="120" x2="355.9" y2="46.8" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="358,44 351,47.4 356.5,51.7" style="fill:var(--line-strong)"/>
<line x1="300" y1="150" x2="354.5" y2="146.2" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="358,146 350.8,143 351.3,150" style="fill:var(--line-strong)"/>
<rect x="570" y="60" width="130" height="70" rx="8" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.5"/>
<text x="635" y="92.8" text-anchor="middle" style="fill:var(--yellow-ink);font-size:11.5px;font-weight:700">L = αL_c + βL_s</text>
<text x="635" y="107.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">weighted sum</text>
<line x1="530" y1="39" x2="565.6" y2="77.4" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="568,80 565.8,72.5 560.7,77.2" style="fill:var(--line-strong)"/>
<line x1="530" y1="145" x2="565.4" y2="114.3" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="568,112 560.4,113.9 565,119.2" style="fill:var(--line-strong)"/>
<line x1="635" y1="130" x2="635" y2="285" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<line x1="635" y1="285" x2="135" y2="285" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<line x1="135" y1="285" x2="135" y2="154" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<line x1="135" y1="154" x2="115.5" y2="154" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="112,154 119,157.5 119,150.5" style="fill:var(--line-strong)"/>
<text x="385" y="278" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:600">∂L/∂x by backprop, then x ← x − η ∂L/∂x (only the pixels change)</text>
</svg>
<p class="fig-cap">Three images go through the same frozen CNN. The content loss compares feature maps of x and the content image c at one deep layer; the style loss compares Gram matrices of x and the style image s at several layers. The total loss is back-propagated to the pixels of x, which are updated; no weight changes.</p>
</div>

Pass the content image $c$, the style image $s$ and the image being built $x$ (start from noise or from $c$) through the same frozen network (VGG). Then:

**Content loss** at one deep layer $l$ (Gatys et al. used conv4_2):
$$\mathcal L_{\text{content}}=\|\phi_l(x)-\phi_l(c)\|^2 .$$

**Style loss.** Let $V_l\in\mathbb R^{P\times C}$ be the feature map of layer $l$ with the $P=H\cdot W$ positions as rows and the $C$ channels as columns. The Gram matrix is

$$G_l=V_l^\top V_l,\qquad (G_l)_{ij}=\sum_{k=1}^{P}V_{ki}V_{kj},$$

a $C\times C$ matrix that says how strongly channel $i$ and channel $j$ fire **together**. Then

$$\mathcal L_{\text{style}}=\sum_l w_l\,\|G_l(x)-G_l(s)\|^2 \quad(\text{many layers, e.g. conv1\_1 to conv5\_1}).$$

**Total.** $\mathcal L=\alpha\mathcal L_{\text{content}}+\beta\mathcal L_{\text{style}}$ and gradient descent on the **pixels of $x$**: $x\leftarrow x-\eta\,\partial\mathcal L/\partial x$. (The paper also divides by constants such as $4C^2P^2$; the idea is unchanged.) The ratio $\alpha/\beta$ trades fidelity to the photo against fidelity to the painting.

### 8.15.2 [Ex] A Gram matrix by hand

A $2\times2$ feature map with 2 channels. Channel A is $\begin{pmatrix}1&2\\0&1\end{pmatrix}$, channel B is $\begin{pmatrix}0&1\\3&1\end{pmatrix}$. Flatten the positions row by row, so $V=\begin{pmatrix}1&0\\2&1\\0&3\\1&1\end{pmatrix}$ ($P=4$, $C=2$).

<div class="fig" role="img" aria-label="A Gram matrix of a 2 by 2 by 2 feature map, and its blindness to position">
<svg viewBox="0 0 700 250" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="84" y="53" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">V (positions × channels)</text>
<rect x="50" y="60" width="34" height="34" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="67" y="81" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="84" y="60" width="34" height="34" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="101" y="81" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">0</text>
<rect x="50" y="94" width="34" height="34" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="67" y="115" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">2</text>
<rect x="84" y="94" width="34" height="34" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="101" y="115" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="50" y="128" width="34" height="34" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="67" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">0</text>
<rect x="84" y="128" width="34" height="34" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="101" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">3</text>
<rect x="50" y="162" width="34" height="34" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="67" y="183" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="84" y="162" width="34" height="34" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1"/>
<text x="101" y="183" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<text x="118" y="218" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">rows p₁…p₄, columns ch A, ch B</text>
<text x="150" y="130" text-anchor="middle" style="fill:var(--fg-2);font-size:22px;font-weight:400">→</text>
<text x="240" y="79" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">G = VᵀV</text>
<rect x="190" y="86" width="50" height="50" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="215" y="116" text-anchor="middle" style="fill:var(--fg);font-size:14px;font-weight:600">6</text>
<rect x="240" y="86" width="50" height="50" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="265" y="116" text-anchor="middle" style="fill:var(--fg);font-size:14px;font-weight:600">3</text>
<rect x="190" y="136" width="50" height="50" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="215" y="166" text-anchor="middle" style="fill:var(--fg);font-size:14px;font-weight:600">3</text>
<rect x="240" y="136" width="50" height="50" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="265" y="166" text-anchor="middle" style="fill:var(--fg);font-size:14px;font-weight:600">11</text>
<text x="240" y="218" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">symmetric, C × C</text>
<text x="434" y="53" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">V with rows reversed</text>
<rect x="400" y="60" width="34" height="34" style="fill:var(--yellow);stroke:var(--line-strong);stroke-width:1"/>
<text x="417" y="81" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="434" y="60" width="34" height="34" style="fill:var(--yellow);stroke:var(--line-strong);stroke-width:1"/>
<text x="451" y="81" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="400" y="94" width="34" height="34" style="fill:var(--yellow);stroke:var(--line-strong);stroke-width:1"/>
<text x="417" y="115" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">0</text>
<rect x="434" y="94" width="34" height="34" style="fill:var(--yellow);stroke:var(--line-strong);stroke-width:1"/>
<text x="451" y="115" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">3</text>
<rect x="400" y="128" width="34" height="34" style="fill:var(--yellow);stroke:var(--line-strong);stroke-width:1"/>
<text x="417" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">2</text>
<rect x="434" y="128" width="34" height="34" style="fill:var(--yellow);stroke:var(--line-strong);stroke-width:1"/>
<text x="451" y="149" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="400" y="162" width="34" height="34" style="fill:var(--yellow);stroke:var(--line-strong);stroke-width:1"/>
<text x="417" y="183" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">1</text>
<rect x="434" y="162" width="34" height="34" style="fill:var(--yellow);stroke:var(--line-strong);stroke-width:1"/>
<text x="451" y="183" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:600">0</text>
<text x="520" y="130" text-anchor="middle" style="fill:var(--fg-2);font-size:22px;font-weight:400">→</text>
<text x="610" y="79" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">same G</text>
<rect x="560" y="86" width="50" height="50" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="585" y="116" text-anchor="middle" style="fill:var(--fg);font-size:14px;font-weight:600">6</text>
<rect x="610" y="86" width="50" height="50" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="635" y="116" text-anchor="middle" style="fill:var(--fg);font-size:14px;font-weight:600">3</text>
<rect x="560" y="136" width="50" height="50" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="585" y="166" text-anchor="middle" style="fill:var(--fg);font-size:14px;font-weight:600">3</text>
<rect x="610" y="136" width="50" height="50" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1"/>
<text x="635" y="166" text-anchor="middle" style="fill:var(--fg);font-size:14px;font-weight:600">11</text>
</svg>
<p class="fig-cap">Four positions by two channels. G = VᵀV sums, over positions, the product of channel i and channel j: G₁₁ = 1+4+0+1 = 6, G₁₂ = 0+2+0+1 = 3, G₂₂ = 0+1+9+1 = 11. Reversing the order of the positions (centre) gives exactly the same G (right), so the Gram matrix keeps which channels fire together but not where.</p>
</div>

| Line | Calculation | Result |
|---|---|---|
| 1 | $G_{11}=1^2+2^2+0^2+1^2$ | 6 |
| 2 | $G_{12}=1\cdot0+2\cdot1+0\cdot3+1\cdot1$ | 3 |
| 3 | $G_{22}=0+1+9+1$ | 11 |
| 4 | $G=\begin{pmatrix}6&3\\3&11\end{pmatrix}$ (symmetric) | |
| 5 | reverse the order of the rows of $V$ | $G$ unchanged |
| 6 | other image with $V'=\mathbf 1_{4\times2}$: $G'=\begin{pmatrix}4&4\\4&4\end{pmatrix}$ | |
| 7 | $\|G'-G\|^2=2^2+(-1)^2+(-1)^2+7^2$ | 55 (a style loss) |

**Why the Gram matrix discards layout.** The sum over $k$ runs over all positions, and a sum does not care about order: permuting rows of $V$ leaves $G$ alone. So $G$ records *which features co-occur* (strokes of this colour with swirls of that kind) but not *where*. That is exactly texture. The content loss compares the feature maps position by position, so it **does** keep layout.

> [!WARNING]
> **[!] Traps.** (1) Style uses Gram matrices (channel correlations); content uses the raw feature maps. (2) $G$ is $C\times C$, whatever the image size. (3) Content from a **deep** layer, style from **many** layers. (4) We optimise the image pixels, not the CNN weights. (5) Large $\alpha/\beta$ gives something close to the photo, small gives mostly texture.

<details>
<summary><b>Try it yourself</b>: <span class="m" data-tex="V=\begin{pmatrix}1&amp;2\\3&amp;0\\0&amp;1\end{pmatrix}"><code class="m-raw">V=\begin{pmatrix}1&amp;2\\3&amp;0\\0&amp;1\end{pmatrix}</code></span> (3 positions, 2 channels). Compute <span class="m" data-tex="G"><code class="m-raw">G</code></span>. How many entries does a Gram matrix of a 512-channel layer have?</summary>

&nbsp;

$G_{11}=1+9+0=10$, $G_{12}=2+0+0=2$, $G_{22}=4+0+1=5$: $G=\begin{pmatrix}10&2\\2&5\end{pmatrix}$. For 512 channels: $512^2=262{,}144$, independent of $H$ and $W$.

</details>

---

---

## 8.16 Fooling deep convolutional neural networks

**[Intuition]** Humans and CNNs can disagree wildly. Add a pattern too faint for you to see and the network confidently calls a panda a gibbon; or draw wavy noise a person calls "static" and the network calls it "cheetah" at 99%. These are **adversarial examples** (Szegedy et al. 2013).

### 8.16.1 Why it happens: linearity in high dimensions (Goodfellow et al. 2014)

For a linear score $\mathbf w^\top\mathbf x$ add a perturbation $\boldsymbol\eta$ with every coordinate at most $\epsilon$. The score changes by $\mathbf w^\top\boldsymbol\eta$, largest for $\boldsymbol\eta=\epsilon\,\mathrm{sign}(\mathbf w)$:

$$\mathbf w^\top\boldsymbol\eta=\epsilon\sum_i|w_i|=\epsilon\|\mathbf w\|_1\approx\epsilon\cdot n\cdot\overline{|w|}.$$

Each pixel changes by an invisible amount, but the effects **add up across $n$ inputs**. With $n=224\cdot224\cdot3=150{,}528$, $\epsilon=1/255=0.0039$ and $\overline{|w|}=0.01$:

$$0.0039\times150{,}528\times0.01\approx 5.9 ,$$

enough to move a logit by several units. For $n=3$ the same $\epsilon$ moves it by $0.0001$. Deep nets are piecewise linear (ReLU), so this argument applies approximately to them too. A random sign pattern of the same size moves the score only by about $\epsilon\sqrt n\,\sqrt{\overline{w^2}}\approx0.015$: it is the **alignment** with $\mathrm{sign}(\mathbf w)$ that does the damage.

### 8.16.2 FGSM and a worked flip

**Fast gradient sign method:** $\mathbf x_{\text{adv}}=\mathbf x+\epsilon\,\mathrm{sign}\big(\nabla_{\mathbf x}\mathcal L(\mathbf x,y)\big)$. One backward pass (8.11), one step, increases the loss for the true label $y$.

<div class="fig" role="img" aria-label="Why a tiny perturbation can flip a linear classifier">
<svg viewBox="0 0 700 280" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="165" y="24" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">2-D decision boundary</text>
<line x1="45" y1="188" x2="285" y2="188" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="45" y1="112" x2="285" y2="112" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="45" y1="36" x2="285" y2="36" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="93" y1="36" x2="93" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="189" y1="36" x2="189" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="285" y1="36" x2="285" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="45" y1="188" x2="285" y2="188" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="45" y1="226" x2="285" y2="226" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="45" y1="36" x2="45" y2="226" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="93" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="189" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="285" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="38" y="192" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="38" y="116" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">1</text>
<text x="38" y="40" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="165" y="257" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">x₁</text>
<text x="9" y="131" text-anchor="middle" transform="rotate(-90 9 131)" style="fill:var(--fg-2);font-size:11px;font-weight:400">x₂</text>
<line x1="45" y1="200.7" x2="285" y2="74" style="stroke:var(--line-strong);stroke-width:2;stroke-linecap:round"/>
<text x="283" y="70" text-anchor="end" style="fill:var(--muted);font-size:10.5px;font-weight:400">s = 0</text>
<text x="237" y="207" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">s &gt; 0</text>
<text x="112.2" y="58.8" text-anchor="middle" style="fill:var(--red-ink);font-size:11px;font-weight:700">s &lt; 0</text>
<circle cx="189" cy="150" r="4.5" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="196" y="154" text-anchor="start" style="fill:var(--blue-ink);font-size:10.5px;font-weight:600">x (s=1.0)</text>
<circle cx="160.2" cy="127.2" r="4.5" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<text x="153.2" y="121.2" text-anchor="end" style="fill:var(--red-ink);font-size:10.5px;font-weight:600">x+η (s=−0.5)</text>
<line x1="186" y1="148" x2="165.9" y2="131.4" style="stroke:var(--red-ink);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="163.2,129.2 166.4,136.4 170.8,131" style="fill:var(--red-ink)"/>
<text x="535" y="24" text-anchor="middle" style="fill:var(--fg);font-size:12.5px;font-weight:700">score shift ε‖w‖₁ against n</text>
<line x1="400" y1="226" x2="670" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="400" y1="167.5" x2="670" y2="167.5" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="400" y1="109.1" x2="670" y2="109.1" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="400" y1="50.6" x2="670" y2="50.6" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="400" y1="36" x2="400" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="489.7" y1="36" x2="489.7" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="579.4" y1="36" x2="579.4" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="669.1" y1="36" x2="669.1" y2="226" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="400" y1="226" x2="670" y2="226" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="400" y1="36" x2="400" y2="226" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="400" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="489.7" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">50</text>
<text x="579.4" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">100</text>
<text x="669.1" y="241" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">150</text>
<text x="393" y="230" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<text x="393" y="171.5" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">2</text>
<text x="393" y="113.1" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">4</text>
<text x="393" y="54.6" text-anchor="end" style="fill:var(--muted);font-size:11px;font-weight:400">6</text>
<text x="535" y="257" text-anchor="middle" style="fill:var(--fg-2);font-size:11px;font-weight:400">n (thousands of inputs)</text>
<polyline points="400,226 670,53.5" fill="none" style="stroke:var(--red-ink);stroke-width:2.6;stroke-linejoin:round"/>
<circle cx="670" cy="53.5" r="4.5" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<text x="662" y="45.5" text-anchor="end" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">n = 150 528: 5.9</text>
<circle cx="400" cy="226" r="3.5" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="414.3" y="199.7" text-anchor="start" style="fill:var(--blue-ink);font-size:10.5px;font-weight:600">n = 3: 0.0001</text>
</svg>
<p class="fig-cap">Left: a 2-D classifier s = 2x₁ − 3x₂ + 0.5. The point (1, 0.5) has s = 1.0; moving every coordinate by only ε = 0.3 in the direction −sign(w) gives (0.7, 0.8) with s = −0.5 and the label flips. Right: the change in the score, ε·‖w‖₁ = ε·n·mean|w| (ε = 1/255, mean|w| = 0.01), grows linearly with the number of inputs n; at n = 224·224·3 it is 5.9.</p>
</div>

**Line by line** (2-D linear classifier $s=2x_1-3x_2+0.5$, $s>0$ means class $+$, true label $+$, $\mathbf x=(1,0.5)$, $\epsilon=0.3$):

| Line | Calculation | Result |
|---|---|---|
| 1 | clean score $2\cdot1-3\cdot0.5+0.5$ | $1.0>0$, correct |
| 2 | $\nabla_{\mathbf x}\mathcal L$ points opposite to $\mathbf w$ for label $+$, so $\mathrm{sign}=(-1,+1)$ | |
| 3 | $\mathbf x_{\text{adv}}=(1-0.3,\ 0.5+0.3)$ | $(0.7,0.8)$ |
| 4 | new score $1.4-2.4+0.5$ | $-0.5<0$, **flipped** |
| 5 | predicted change $-\epsilon\|\mathbf w\|_1=-0.3\cdot5$ | $-1.5$ ✓ ($1.0-1.5=-0.5$) |

The case study of Goodfellow et al.: a panda classified at 57.7% becomes a "gibbon" at 99.3% after adding $0.007\cdot\mathrm{sign}(\nabla)$ (recalled from the paper; treat the figures as indicative).

### 8.16.3 Fooling images and defences

Nguyen et al. (2015) ran the *opposite* of a perturbation: starting from noise or an evolved pattern they optimised an image **until the network gave it a class with over 99% confidence** although humans see abstract patterns or noise. It is 8.12 without the regulariser that forces naturalness.

Why it matters: safety (stop signs, medical images), security (spoofing filters), and evidence that nets learn *discriminative shortcuts* rather than human concepts. Adversarial examples often transfer between models.

**Defences.** The standard one is **adversarial training**: generate adversarial examples during training (e.g. FGSM) and include them with the correct label. Others: input transformations, ensembles, detection. Many early defences that only hide the gradient have been broken; adversarial training is the robust baseline.

> [!WARNING]
> **[!] Traps.** (1) The perturbation size $\epsilon$ is per **pixel** and tiny; the effect comes from the **dimension** $n$. (2) FGSM uses the **sign** of the input gradient, not the gradient. (3) The sign is $+$ for attacks that *increase the loss of the true class*; for a targeted attack you descend the loss of the target. (4) A fooling image is classified confidently but looks meaningless; an adversarial example looks normal but is classified wrongly. (5) More confident does not mean more correct.

<details>
<summary><b>Try it yourself</b>: <span class="m" data-tex="n=1000"><code class="m-raw">n=1000</code></span> inputs, <span class="m" data-tex="\overline{|w|}=0.02"><code class="m-raw">\overline{|w|}=0.02</code></span>, <span class="m" data-tex="\epsilon=0.01"><code class="m-raw">\epsilon=0.01</code></span>. Score shift? Same with <span class="m" data-tex="n=100{,}000"><code class="m-raw">n=100{,}000</code></span>?</summary>

&nbsp;

$0.01\cdot1000\cdot0.02=0.2$; with $n=100{,}000$: $20$. Same $\epsilon$, 100 times more inputs, 100 times the shift.

</details>

---

---

## 8.17 Week-8 exam toolkit & practice set

**Diagram — Week 8 at a glance**

<div class="fig" role="img" aria-label="Week 8 at a glance">
<svg viewBox="0 0 700 94" width="700" style="font-family:var(--font)" aria-hidden="true">
<rect x="0" y="4" width="164" height="82" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="82" y="27.3" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">Word vectors</text>
<text x="82" y="41.8" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">PMI = log p(w,c)/p(w)p(c)</text>
<text x="82" y="56.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">PPMI = max(PMI, 0)</text>
<text x="82" y="70.8" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">SVD: W_word = UΣ</text>
<rect x="178.7" y="4" width="164" height="82" rx="8" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="260.7" y="27.3" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">Prediction</text>
<text x="260.7" y="41.8" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">CBOW: ∂L/∂u = (ŷ − y)v</text>
<text x="260.7" y="56.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">neg. sampling, counts^¾</text>
<text x="260.7" y="70.8" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">hier. softmax: log₂|V|</text>
<rect x="357.3" y="4" width="164" height="82" rx="8" style="fill:var(--yellow);stroke:var(--yellow-ink);stroke-width:1.5"/>
<text x="439.3" y="27.3" text-anchor="middle" style="fill:var(--yellow-ink);font-size:11.5px;font-weight:700">Convolution</text>
<text x="439.3" y="41.8" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">size (W − F + 2P)/S + 1</text>
<text x="439.3" y="56.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">params K(F²D + 1)</text>
<text x="439.3" y="70.8" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">pooling: 0 parameters</text>
<rect x="536" y="4" width="164" height="82" rx="8" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.5"/>
<text x="618" y="27.3" text-anchor="middle" style="fill:var(--red-ink);font-size:11.5px;font-weight:700">Architectures</text>
<text x="618" y="41.8" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">VGG: stacked 3×3</text>
<text x="618" y="56.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">inception: 1×1 bottleneck</text>
<text x="618" y="70.8" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">ResNet: y = F(x) + x</text>
</svg>
<p class="fig-cap">Week 8 on one line.</p>
</div>

### 8.17.1 Recognition rules

| See | Think |
|---|---|
| conv output size | $(W_1-F+2P)/S+1$, depth $=K$ |
| "same padding" | $P=(F-1)/2$ for $S=1$ |
| parameter count | $K(F\cdot F\cdot D_1+1)$; pooling 0; FC $=(\text{in}+1)\times\text{out}$ |
| which filter weights get gradient | the ones that ever sit on non-zero inputs at active (ReLU on) positions |
| $1\times1$ convolution | changes depth only; bottleneck |
| "two $3\times3$ vs one $5\times5$" | same receptive field, $18C^2$ vs $25C^2$ |
| deeper plain net has higher **training** error | degradation (optimisation), fixed by residual blocks |
| conv → max pool → σ, "∂ŷ/∂K₀₀" | gradient only through the arg-max position; $\sigma'\times$ the input pixel under $K_{00}$ there |
| average pool $k\times k$ backward | every cell gets $1/k^2$ of the upstream gradient |
| "find the stride" | solve $(W-F+2P)/S+1=W_2$ |
| bigger input image, same layer | same parameters, bigger feature maps |
| "feature-map volume" | $W_2H_2K$ (values), not parameters |
| Inception count | reduce layers set the depth of the $3\times3$/$5\times5$; pool branch 0; concat adds depths |
| "role of the 1×1 conv" | bottleneck: cut depth before an expensive conv |
| ResNet skip | element-wise addition, same shape |
| "which patches excite this neuron" | top-$k$ activating images, cut to the unit's receptive field (Girshick et al. 2014) |
| receptive field through layers | $r_l=r_{l-1}+(F_l-1)\prod_{m<l}S_m$; pooling and strides multiply the growth |
| "image that maximises $\mathbf w^\top\mathbf x$ with $\lVert\mathbf x\rVert=1$" | $\mathbf x^*=\mathbf w/\lVert\mathbf w\rVert$, value $\lVert\mathbf w\rVert$ |
| "visualise filters of layer 3" | not meaningful; only layer-1 filters live in pixel space |
| grey square slid over the image, probability plotted | occlusion; low probability = important; one forward pass per position |
| $\partial S_c/\partial x_{ij}$ for all pixels | saliency map, one backward pass, show $\lvert\text{grad}\rvert$ |
| ReLU backward mask $(f>0)$ | standard backprop |
| ReLU backward mask $(R>0)$ | deconvnet |
| both masks | guided backprop (sharper maps) |
| "maximise class score over the image, weights fixed" | class-model visualisation; use $S_c$, not softmax, add L2 / blur |
| "find $\mathbf x$ with $\phi(\mathbf x)=\phi_0$" | feature inversion, $\min\lVert\phi(\mathbf x)-\phi_0\rVert^2+\lambda\mathcal R(\mathbf x)$, not unique |
| objective $\tfrac12\lVert\mathbf h\rVert^2$, ascent on pixels | Deep Dream; injected gradient $=\mathbf h$ |
| $G=V^\top V$ | Gram matrix: channel correlations, no spatial layout; style |
| tiny $\epsilon\,\mathrm{sign}(\nabla_{\mathbf x}\mathcal L)$ flips the class | FGSM; shift $\epsilon\lVert\mathbf w\rVert_1$ grows with $n$; defence: adversarial training |

### 8.17.2 Formula sheet

| Formula | Use |
|---|---|
| $W_2=\frac{W_1-F+2P}{S}+1$ | output size |
| $K(F^2D_1+1)$ | conv parameters |
| $\frac{\partial\mathcal L}{\partial w_{ab}}=\sum_{ij}\frac{\partial\mathcal L}{\partial o_{ij}}f'(z_{ij})I_{i+a,j+b}$ | conv backprop |
| $\mathbf y=F(\mathbf x)+\mathbf x$, $\frac{\partial\mathbf y}{\partial\mathbf x}=\frac{\partial F}{\partial\mathbf x}+I$ | residual block |
| $\frac{\partial\mathcal L}{\partial K_{ab}}=\sum_{ij}\frac{\partial\mathcal L}{\partial A_{ij}}X_{i+a,j+b}$ | conv kernel gradient |
| max pool: gradient → arg-max; avg pool: $1/k^2$ each | pooling backward |
| $r_\ell=r_{\ell-1}+(F_\ell-1)\prod_{i<\ell}S_i$ | receptive field growth |
| $r_l=r_{l-1}+(F_l-1)\,j_{l-1}$, $j_l=j_{l-1}S_l$ | receptive field |
| $\mathbf x^*=\mathbf w/\lVert\mathbf w\rVert$, $\mathbf w^\top\mathbf x^*=\lVert\mathbf w\rVert$ | best unit-norm input of a neuron |
| $\big(\tfrac{W-p}{s}+1\big)^2$ | occlusion forward passes |
| $\partial S/\partial x_{pq}=\sum_{(i,j)\ \text{active}}K_{p-i,q-j}$ | saliency through a ReLU conv |
| $R_l=(f>0)R_{l+1}$; $(R_{l+1}>0)R_{l+1}$; $(f>0)(R_{l+1}>0)R_{l+1}$ | backprop; deconvnet; guided |
| $\max_{\mathbf x}S_c(\mathbf x)-\lambda\lVert\mathbf x\rVert^2$, $\mathbf x\leftarrow\mathbf x+\eta(\nabla S_c-2\lambda\mathbf x)$ | class-model visualisation |
| $\min_{\mathbf x}\lVert\phi(\mathbf x)-\phi_0\rVert^2+\lambda\mathcal R(\mathbf x)$; $\mathbf x^+=A^\top(AA^\top)^{-1}\phi_0$ | inversion; min-norm for linear $\phi$ |
| $\mathcal L=\tfrac12\lVert\mathbf h\rVert^2$, $\partial\mathcal L/\partial\mathbf h=\mathbf h$ | Deep Dream |
| $G=V^\top V$, $G_{ij}=\sum_kV_{ki}V_{kj}$ | Gram matrix |
| $\mathcal L=\alpha\lVert\phi_l(x)-\phi_l(c)\rVert^2+\beta\sum_lw_l\lVert G_l(x)-G_l(s)\rVert^2$ | style transfer |
| $\mathbf x_{\text{adv}}=\mathbf x+\epsilon\,\mathrm{sign}(\nabla_{\mathbf x}\mathcal L)$; shift $=\epsilon\lVert\mathbf w\rVert_1\approx\epsilon n\overline{\lvert w\rvert}$ | FGSM and the linearity argument |

### 8.17.3 Practice set

1. Input $64\times64\times3$, 16 filters $5\times5$, $S=1$, $P=0$. Output shape and parameters?
2. "Same" padding for $F=3$ and $F=5$ (stride 1)?
3. $2\times2$ max pooling with stride 2 on a $15\times15\times32$ map. Output shape and parameters?
4. A $1\times1$ convolution maps $56\times56\times256$ to depth 64. Output shape and parameters?
5. Input width 128, $F=8$, $P=0$, output width 31. Stride?
6. Two stacked $3\times3$ conv layers vs one $5\times5$, 128 channels in and out, no biases. Parameters of each?
7. 1-D: input $(1,0,2,3)$, filter $(w_1,w_2)$, stride 1, no activation, all $\partial\mathcal L/\partial o=1$. Find $\partial\mathcal L/\partial w_1$ and $\partial\mathcal L/\partial w_2$.
8. True/False: (a) Pooling layers have learnable parameters. (b) The output depth of a conv layer equals the input depth. (c) In a residual block, the gradient through the block is at least the identity term.
9. Creative: you must design a layer that turns a $28\times28\times480$ map into $28\times28\times64$ features with $5\times5$ context while keeping multiplications under 50 million. Show the plan and its cost.
10. A 128 × 128 colour image, a FC layer with 512 units vs a conv layer of 512 filters of size 3 × 3 (no biases). Parameter counts?
11. $X=\begin{bmatrix}2&1&0\\0&1&3\\1&0&1\end{bmatrix}$, $K=\begin{bmatrix}1&-1\\0&1\end{bmatrix}$, stride 1, then max pool over the $2\times2$ output and $\hat y=\sigma(\cdot)$. Find $\hat y$ and $\partial\hat y/\partial K_{00}$.
12. Same as 11 with average pooling. $\partial\hat y/\partial K_{11}$?
13. Input $64\times64\times3$, 16 filters $5\times5$, output $30\times30\times16$, no padding. Stride? Parameters with biases?
14. Inception branch: input depth 256, $1\times1$ reduce to 64, then $5\times5$ with 96 filters (no biases). Parameters of the branch? Of a direct $5\times5$ with 96 filters?
15. True/False: (a) A ResNet skip connection concatenates input and output. (b) Concatenating 64- and 32-channel maps gives 96 channels. (c) Doubling the image size doubles the parameters of a conv layer.
16. Receptive field after: conv $5\times5$/1, pool $2\times2$/2, conv $3\times3$/1, conv $3\times3$/1?
17. $\mathbf w=(1,-2,2)$. Unit-norm $\mathbf x$ maximising $\mathbf w^\top\mathbf x$, the maximum, and the value for $\mathbf x=(1,0,0)$?
18. Occlusion on a $224\times224$ image, patch 64, stride 16 versus stride 8. Number of forward passes each?
19. $h=\mathrm{ReLU}(\mathbf w^\top\mathbf x)$, $\mathbf w=(2,-1,3)$. Gradient at $\mathbf x=(2,1,1)$ and at $(0,3,0)$. Which pixel is most salient in the first case?
20. $f=\begin{pmatrix}2&-1\\-3&4\end{pmatrix}$, $R=\begin{pmatrix}-1&2\\5&3\end{pmatrix}$. Compute backprop, deconvnet and guided backprop outputs.
21. Class visualisation: $S=\mathbf w^\top\mathbf x$, $\mathbf w=(4,-2)$, $\lambda=0.25$, $\eta=0.5$, start at 0. Optimum and first two steps?
22. $A=\begin{pmatrix}1&1&0\\0&1&1\end{pmatrix}$, $\phi_0=(2,4)$. Null-space dimension and minimum-norm $\mathbf x$?
23. $V=\begin{pmatrix}1&2\\3&0\\0&1\end{pmatrix}$ (3 positions, 2 channels). Gram matrix; does reordering the positions change it?
24. FGSM linearity: $n=1000$, $\overline{|w|}=0.02$, $\epsilon=0.01$. Score shift? Same for $n=100{,}000$? If the clean margin is $1.5$, in which case can the label flip?
25. Deep Dream with $W=\begin{pmatrix}1&-1\\2&1\\-1&-1\end{pmatrix}$, $\mathbf x=(1,2)$, $\mathcal L=\tfrac12\lVert\mathrm{ReLU}(W\mathbf x)\rVert^2$, $\eta=0.1$. Gradient and new $\mathbf x$?

### 8.17.4 Answers

1. $60\times60\times16$; $16(75+1)=1216$.
2. $P=1$ and $P=2$.
3. $\lfloor(15-2)/2\rfloor+1=7$: $7\times7\times32$; 0 parameters.
4. $56\times56\times64$; $64(256+1)=16{,}448$.
5. $(128-8)/S+1=31\Rightarrow S=4$.
6. $2\times9\times128^2=294{,}912$ vs $25\times128^2=409{,}600$.
7. $\partial\mathcal L/\partial w_1=1+0+2=3$; $\partial\mathcal L/\partial w_2=0+2+3=5$.
8. (a) False. (b) False (equals the number of filters). (c) True ($\partial F/\partial\mathbf x+I$).
9. $1\times1$ conv to 16 channels: $28\cdot28\cdot16\cdot480=6.0$ M; then $5\times5$ conv to 64 with same padding: $28\cdot28\cdot64\cdot(25\cdot16)=20.1$ M; total ≈ 26.1 M (direct would be $28\cdot28\cdot64\cdot25\cdot480=602$ M).
10. FC: $128\cdot128\cdot3\cdot512=25{,}165{,}824$. Conv: $512\cdot(3\cdot3\cdot3)=13{,}824$.
11. $A=\begin{bmatrix}2&4\\-1&-1\end{bmatrix}$, max 4 at $(0,1)$; $\hat y=\sigma(4)=0.982$; $\partial\hat y/\partial K_{00}=\sigma'(4)\,X_{01}=0.0177\times1=0.0177$.
12. $\bar A=1$, $\hat y=\sigma(1)=0.731$, $\sigma'(1)=0.1966$; $\partial\hat y/\partial K_{11}=0.1966\times\frac14(X_{11}+X_{12}+X_{21}+X_{22})=0.1966\times\frac14\times5=0.246$.
13. $\lfloor(64-5)/S\rfloor+1=30\Rightarrow\lfloor59/S\rfloor=29\Rightarrow S=2$ (59/2 = 29.5, floored). Parameters $16(5\cdot5\cdot3+1)=1216$.
14. $256\cdot64+25\cdot64\cdot96=16{,}384+153{,}600=169{,}984$. Direct: $25\cdot256\cdot96=614{,}400$.
15. (a) False (addition). (b) True. (c) False.
16. $r=5$; pool: $5+1\cdot1=6$ (jump 2); conv: $6+2\cdot2=10$; conv: $10+4=14$. So $14\times14$.
17. $\lVert\mathbf w\rVert=3$; $\mathbf x^*=(\tfrac13,-\tfrac23,\tfrac23)$, maximum 3; $\mathbf x=(1,0,0)$ gives 1.
18. Stride 16: $(224-64)/16+1=11\Rightarrow121$. Stride 8: $21\Rightarrow441$.
19. $\mathbf x=(2,1,1)$: $z=6>0$, gradient $=\mathbf w=(2,-1,3)$; third pixel most salient. $\mathbf x=(0,3,0)$: $z=-3$, ReLU off, gradient $(0,0,0)$.
20. Backprop $\begin{pmatrix}-1&0\\0&3\end{pmatrix}$; deconvnet $\begin{pmatrix}0&2\\5&3\end{pmatrix}$; guided $\begin{pmatrix}0&0\\0&3\end{pmatrix}$.
21. $\mathbf x^*=\mathbf w/(2\lambda)=(8,-4)$. Step 1: $(2,-1)$. Step 2: gradient $\mathbf w-0.5\mathbf x=(3,-1.5)$, $\mathbf x=(3.5,-1.75)$.
22. $3-2=1$ dimension. $\mathbf x^+=A^\top(AA^\top)^{-1}\phi_0=(0,2,2)$; $A\mathbf x^+=(2,4)$ ✓.
23. $G=\begin{pmatrix}10&2\\2&5\end{pmatrix}$. No: the sum over positions ignores their order.
24. $0.01\cdot1000\cdot0.02=0.2$; $n=100{,}000$: $20$. Margin $1.5$: only the large-$n$ case ($20>1.5$) can flip; $0.2<1.5$ cannot.
25. $\mathbf z=(-1,4,-3)$, $\mathbf h=(0,4,0)$, gradient $W^\top\mathbf h=(8,4)$, new $\mathbf x=(1.8,2.4)$ ($\mathcal L$: $8\to18$).

### 8.17.5 Worked solutions, line by line

**Q1.**

| Line | Calculation | Result |
|---|---|---|
| 1 | $W_2=\frac{64-5+0}{1}+1$ | 60 |
| 2 | depth $=K$ | 16 |
| 3 | weights per filter $5\cdot5\cdot3$ | 75 |
| 4 | parameters $16\times(75+1)$ | 1216 |

**Q7.**

| Output | uses | $w_1$ sits on | $w_2$ sits on |
|---|---|---|---|
| $o_1=w_1x_1+w_2x_2$ | $(1,0)$ | 1 | 0 |
| $o_2=w_1x_2+w_2x_3$ | $(0,2)$ | 0 | 2 |
| $o_3=w_1x_3+w_2x_4$ | $(2,3)$ | 2 | 3 |
| **sum** (all $\partial\mathcal L/\partial o=1$) | | **3** | **5** |

**Q9.**

| Line | Calculation | Result |
|---|---|---|
| 1 | direct: $28\cdot28\cdot64\cdot(5\cdot5\cdot480)$ | 602 M: too many |
| 2 | $1\times1$ reduce to 16: $28\cdot28\cdot16\cdot480$ | 6.0 M |
| 3 | $5\times5$ on 16 channels, 64 filters: $28\cdot28\cdot64\cdot400$ | 20.1 M |
| 4 | total | ≈ 26.1 M ✓ under 50 M |

---

**Q11.**

| Line | Calculation | Result |
|---|---|---|
| 1 | $A_{00}=2\cdot1+1\cdot(-1)+0\cdot0+1\cdot1$ | 2 |
| 2 | $A_{01}=1\cdot1+0\cdot(-1)+1\cdot0+3\cdot1$ | 4 |
| 3 | $A_{10}=0\cdot1+1\cdot(-1)+1\cdot0+0\cdot1$ | $-1$ |
| 4 | $A_{11}=1\cdot1+3\cdot(-1)+0\cdot0+1\cdot1$ | $-1$ |
| 5 | max pool | 4 at $(0,1)$ |
| 6 | $\hat y=\sigma(4)$, $\sigma'(4)=0.982\times0.018$ | 0.982, 0.0177 |
| 7 | $K_{00}$ sits on $X_{0,1}=1$ at the winning position | $\partial\hat y/\partial K_{00}=0.0177$ |

**Q14.**

| Line | Calculation | Result |
|---|---|---|
| 1 | reduce $1\times1$: $256\cdot64$ | 16,384 |
| 2 | $5\times5$ on the **reduced** depth: $25\cdot64\cdot96$ | 153,600 |
| 3 | branch total | 169,984 |
| 4 | direct $5\times5$: $25\cdot256\cdot96$ | 614,400 (3.6× more) |

**Q16.** Receptive field of conv 5/1, pool 2/2, conv 3/1, conv 3/1.

| Line | Layer | Calculation | $r$ | $j$ |
|---|---|---|---|---|
| 1 | conv 5, $S=1$ | $1+4\cdot1$ | 5 | 1 |
| 2 | pool 2, $S=2$ | $5+1\cdot1$ | 6 | 2 |
| 3 | conv 3, $S=1$ | $6+2\cdot2$ | 10 | 2 |
| 4 | conv 3, $S=1$ | $10+2\cdot2$ | 14 | 2 |

**Q20.** Three backward rules, $f=\begin{pmatrix}2&-1\\-3&4\end{pmatrix}$, $R=\begin{pmatrix}-1&2\\5&3\end{pmatrix}$.

| Cell | $f>0$? | $R>0$? | backprop | deconvnet | guided |
|---|---|---|---|---|---|
| (0,0) | ✓ | ✗ ($-1$) | $-1$ | 0 | 0 |
| (0,1) | ✗ | ✓ (2) | 0 | 2 | 0 |
| (1,0) | ✗ | ✓ (5) | 0 | 5 | 0 |
| (1,1) | ✓ | ✓ (3) | 3 | 3 | **3** |

**Q21.** Class-model ascent, $\mathbf w=(4,-2)$, $\lambda=0.25$, $\eta=0.5$.

| Line | Calculation | Result |
|---|---|---|
| 1 | optimum $\mathbf w/(2\lambda)=\mathbf w/0.5$ | $(8,-4)$ |
| 2 | gradient $\mathbf w-2\lambda\mathbf x=\mathbf w-0.5\mathbf x$; at $\mathbf x=0$ | $(4,-2)$ |
| 3 | $\mathbf x_1=0+0.5(4,-2)$ | $(2,-1)$ |
| 4 | gradient $(4,-2)-0.5(2,-1)$ | $(3,-1.5)$ |
| 5 | $\mathbf x_2=(2,-1)+0.5(3,-1.5)$ | $(3.5,-1.75)$ |
| 6 | next: $\mathbf x_3$ | $(4.625,-2.3125)$, moving towards $(8,-4)$ |

**Q23.** Gram matrix and its invariance.

| Line | Calculation | Result |
|---|---|---|
| 1 | $G_{11}=1^2+3^2+0^2$ | 10 |
| 2 | $G_{12}=1\cdot2+3\cdot0+0\cdot1$ | 2 |
| 3 | $G_{22}=2^2+0^2+1^2$ | 5 |
| 4 | swap rows 1 and 3 of $V$ and recompute: same sums in different order | $G$ unchanged |

**Q24.** Linearity of adversarial shift.

| Line | Calculation | Result |
|---|---|---|
| 1 | shift $=\epsilon\,n\,\overline{\vert w\vert }$ with $n=1000$ | $0.01\cdot1000\cdot0.02=0.2$ |
| 2 | with $n=100{,}000$ | $20$ |
| 3 | compare with margin $1.5$ | $0.2<1.5$: no flip; $20>1.5$: flips |

**Q25.** One Deep Dream step.

| Line | Calculation | Result |
|---|---|---|
| 1 | $\mathbf z=W(1,2)=(1-2,\ 2+2,\ -1-2)$ | $(-1,4,-3)$ |
| 2 | $\mathbf h=\mathrm{ReLU}(\mathbf z)$, $\mathcal L=\tfrac12\cdot16$ | $(0,4,0)$, 8 |
| 3 | $\partial\mathcal L/\partial\mathbf h=\mathbf h$ | $(0,4,0)$ |
| 4 | $W^\top\mathbf h=4\cdot(2,1)$ | $(8,4)$ |
| 5 | $\mathbf x\leftarrow(1,2)+0.1(8,4)$ | $(1.8,2.4)$ |
| 6 | new $\mathcal L$: $\mathbf z=(-0.6,6,-4.2)$, $\tfrac12\cdot36$ | 18 |

### 8.17.6 Reasoning drills (new variants the exam can throw)

7. **"Why not maximise the softmax probability in class visualisation? Give numbers."** Scores $(3,1)$ give $P_1=0.881$; leaving $S_1=3$ and sending the other score to $-1$ gives $0.982$. The probability rose without the image looking more like class 1. The unnormalised score has no such loophole.
8. **"In an occlusion map the probability of the true class goes *up* when a region is covered. What does that mean?"** That region was a distractor (for example a second object resembling another class). Low means important, high means the region was hurting.
9. **"When are deconvnet and guided backprop identical? When are guided and standard backprop identical?"** Identical to deconvnet if every forward ReLU input is positive ($f>0$ everywhere); identical to standard backprop if every incoming gradient is positive.
10. **"A pixel has zero saliency. Does it follow that occluding it changes nothing?"** No. The gradient is local and can be zero where a ReLU is off or saturated, while removing the pixel (a large change) still alters the output. Occlusion measures a finite change, the gradient an infinitesimal one.
11. **"Shuffle the positions of a feature map. What happens to the content loss and the style loss?"** The Gram matrix (style) is unchanged because the sum over positions ignores order; the content loss compares position by position and generally increases.
12. **"The image resolution doubles in each dimension; per-pixel weight sizes and $\epsilon$ stay the same. Effect on the FGSM score shift?"** $n$ grows by 4, so the shift $\epsilon\,n\,\overline{|w|}$ is 4 times larger. Random noise of the same $\epsilon$ grows only like $\sqrt n$ (twice larger) and from a far smaller base: $0.0039\cdot\sqrt{150{,}528}\cdot0.01\approx0.015$ against $5.9$ for the sign-aligned perturbation.
