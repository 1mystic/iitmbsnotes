---
title: "Supplementary: Word Representations (one-hot, PPMI, SVD, CBOW, Skip-gram, GloVe)"
summary: Supplementary sheet, kept between Week 8 and Week 9. Word vectors from first principles (co-occurrence, PMI and PPMI, SVD, CBOW, skip-gram, negative sampling, hierarchical softmax, GloVe) with worked examples. Not part of the Week 4–9 lesson plans; moved here unchanged from the old Week 8 notes.
tags: [deep-learning, supplementary, word-vectors]
color: yellow
order: 8.5
---

# Supplementary: Word Representations

> [!NOTE]
> **Why this is a separate sheet.** These sections used to be Part A of the Week 8 notes, but the Week 8 lesson plan is CNNs only. Nothing has been removed: the text, figures and practice questions are as they were, renumbered W.0–W.7 (old §8.0–§8.6 and the word questions of the old Week-8 toolkit).

## Contents

- W.0 Map (the original Week-8 map: words and images)
- W.1 One-hot representations and their problem
- W.2 Count-based: co-occurrence, PMI, PPMI
- W.3 SVD for word representations
- W.4 CBOW (predict the word from its context)
- W.5 Skip-gram, negative sampling, hierarchical softmax
- W.6 GloVe and evaluating word vectors
- W.7 Exam toolkit & practice set (word representations)

---

## W.0 Map (the original Week-8 map: words and images)

**[Intuition]** Week 8 has two halves joined by one idea: **the right representation makes learning easy.**
- **Words:** a network cannot use the string "cat". Turn every word into a vector whose geometry carries meaning (similar words, nearby vectors).
- **Images:** a fully connected layer on a $224\times224\times3$ image would need tens of millions of weights per neuron layer and ignores the fact that nearby pixels belong together. Convolutions reuse one small detector everywhere.

<div class="fig" role="img" aria-label="Week 8 map">
<svg viewBox="0 0 700 128" width="700" style="font-family:var(--font)" aria-hidden="true">
<rect x="0" y="6" width="150" height="48" rx="8" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.5"/>
<text x="75" y="26.8" text-anchor="middle" style="fill:var(--fg-2);font-size:11.5px;font-weight:700">Words</text>
<text x="75" y="41.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">strings, not numbers</text>
<rect x="183" y="6" width="150" height="48" rx="8" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.5"/>
<text x="258" y="26.8" text-anchor="middle" style="fill:var(--red-ink);font-size:11.5px;font-weight:700">One-hot</text>
<text x="258" y="41.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">no similarity</text>
<rect x="366" y="6" width="150" height="48" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="441" y="26.8" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">PPMI + SVD</text>
<text x="441" y="41.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">CBOW · skip-gram</text>
<rect x="549" y="6" width="150" height="48" rx="8" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="624" y="26.8" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">GloVe</text>
<text x="624" y="41.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">counts + prediction</text>
<rect x="0" y="74" width="150" height="48" rx="8" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.5"/>
<text x="75" y="94.8" text-anchor="middle" style="fill:var(--fg-2);font-size:11.5px;font-weight:700">Images</text>
<text x="75" y="109.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">224 × 224 × 3</text>
<rect x="183" y="74" width="150" height="48" rx="8" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.5"/>
<text x="258" y="94.8" text-anchor="middle" style="fill:var(--red-ink);font-size:11.5px;font-weight:700">Fully connected</text>
<text x="258" y="109.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">far too many weights</text>
<rect x="366" y="74" width="150" height="48" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="441" y="94.8" text-anchor="middle" style="fill:var(--blue-ink);font-size:11.5px;font-weight:700">Convolution</text>
<text x="441" y="109.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">local + shared filters</text>
<rect x="549" y="74" width="150" height="48" rx="8" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="624" y="94.8" text-anchor="middle" style="fill:var(--green-ink);font-size:11.5px;font-weight:700">Architectures</text>
<text x="624" y="109.3" text-anchor="middle" style="fill:var(--fg-2);font-size:10px;font-weight:500">LeNet … ResNet</text>
<line x1="150" y1="30" x2="178.8" y2="30" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="183,30 177,32.9 177,27.1" style="fill:var(--line-strong)"/>
<line x1="150" y1="98" x2="178.8" y2="98" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="183,98 177,100.9 177,95.1" style="fill:var(--line-strong)"/>
<line x1="333" y1="30" x2="361.8" y2="30" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="366,30 360,32.9 360,27.1" style="fill:var(--line-strong)"/>
<line x1="333" y1="98" x2="361.8" y2="98" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="366,98 360,100.9 360,95.1" style="fill:var(--line-strong)"/>
<line x1="516" y1="30" x2="544.8" y2="30" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="549,30 543,32.9 543,27.1" style="fill:var(--line-strong)"/>
<line x1="516" y1="98" x2="544.8" y2="98" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="549,98 543,100.9 543,95.1" style="fill:var(--line-strong)"/>
</svg>
<p class="fig-cap">Two halves, one idea: the right representation makes learning easy. Top: from one-hot words to dense vectors. Bottom: from fully connected layers to convolutions.</p>
</div>

> [!TIP]
> **Everyday pictures for the whole week.**
> - **A word is known by its neighbours:** if two words keep turning up beside the same words ("coffee" and "tea" both sit near "cup", "hot", "drink"), they probably mean similar things.
> - **A convolution filter is a stamp-sized magnifying glass** slid over the whole picture, asking the same question ("is there a vertical edge here?") at every spot.
> - **Pooling is squinting:** keep the strongest signal in each small window, forget exactly where it was.

---

---

## W.1 One-hot representations and their problem

Vocabulary $V$ of size $|V|$ (e.g. 50,000). Word $i$ is the vector with a 1 in position $i$ and 0 elsewhere.

| Property | Value | Consequence |
|---|---|---|
| dimension | $\lvert V\rvert$ | huge and sparse |
| Euclidean distance between any two different words | $\sqrt2$ | "cat–dog" as far apart as "cat–truck" |
| cosine similarity between any two different words | 0 | no notion of similarity at all |

We want **dense, low-dimensional** vectors where similar words are close.

---

## W.2 Count-based: co-occurrence, PMI, PPMI

### W.2.1 The co-occurrence matrix

Rows are words, columns are **context** words. Entry $X_{ij}$ = number of times context word $j$ appears within a window of $k$ words of word $i$ in the corpus. Each row is now a (long) vector describing the company the word keeps.

Problems and fixes:

| Problem | Fix |
|---|---|
| frequent words ("the", "a") dominate every row | drop stop words, or cap counts, $\min(\text{count},t)$ |
| raw counts reward frequency, not association | **PMI** |
| PMI of unseen pairs is $\log0=-\infty$; negative values are unreliable | **PPMI** = $\max(\mathrm{PMI},0)$ |
| rows are still $\lvert V\rvert$-dimensional and sparse | **SVD** (§W.3) |

### W.2.2 [Derivation] PMI

PMI compares how often $w$ and $c$ actually co-occur with how often they would if they were independent:
$$\mathrm{PMI}(w,c)=\log\frac{p(c\mid w)}{p(c)}=\log\frac{p(w,c)}{p(w)\,p(c)}=\log\frac{\mathrm{count}(w,c)\cdot N}{\mathrm{count}(w)\cdot\mathrm{count}(c)},$$
using $p(w,c)=\frac{\mathrm{count}(w,c)}N$, $p(w)=\frac{\mathrm{count}(w)}N$, $p(c)=\frac{\mathrm{count}(c)}N$ (the $N$'s leave one $N$ in the numerator).

| PMI | Meaning |
|---|---|
| > 0 | co-occur **more** than chance (associated) |
| = 0 | independent |
| < 0 | co-occur **less** than chance |

$$\mathrm{PPMI}(w,c)=\max\big(\mathrm{PMI}(w,c),\,0\big)$$

**[Exam] End-term.** $N=10{,}000$, $\mathrm{count}(w)=50$, $\mathrm{count}(c)=40$, $\mathrm{count}(w,c)=10$, natural log:

| Line | Calculation | Result |
|---|---|---|
| 1 | $\frac{\mathrm{count}(w,c)\,N}{\mathrm{count}(w)\,\mathrm{count}(c)}=\frac{10\times10000}{50\times40}$ | 50 |
| 2 | $\ln50$ | **3.91** |
| 3 | a second pair with PMI $=-1.0986$: PPMI | $\max(-1.0986,0)=$ **0** |

### W.2.3 [Ex] A small PPMI matrix

Counts (rows: words, columns: contexts):

| | learning | network | pizza | row sum |
|---|---|---|---|---|
| deep | 10 | 6 | 0 | 16 |
| neural | 6 | 10 | 1 | 17 |
| cheese | 0 | 1 | 8 | 9 |
| col sum | 16 | 17 | 9 | $N=42$ |

| Pair | Calculation | PMI | PPMI |
|---|---|---|---|
| (deep, learning) | $\ln\frac{10\cdot42}{16\cdot16}=\ln1.641$ | 0.495 | 0.495 |
| (deep, network) | $\ln\frac{6\cdot42}{16\cdot17}=\ln0.926$ | −0.076 | 0 |
| (neural, network) | $\ln\frac{10\cdot42}{17\cdot17}=\ln1.453$ | 0.374 | 0.374 |
| (cheese, network) | $\ln\frac{1\cdot42}{9\cdot17}=\ln0.275$ | −1.293 | 0 |
| (cheese, pizza) | $\ln\frac{8\cdot42}{9\cdot9}=\ln4.148$ | 1.423 | 1.423 |
| (deep, pizza) | $\ln0$ | $-\infty$ | 0 |

**[Intuition]** Rare pairs that co-occur a lot (cheese–pizza) get the highest PPMI; PMI corrects for "network" being common.

<div class="fig" role="img" aria-label="PMI to PPMI">
<svg viewBox="0 0 700 172" width="700" style="font-family:var(--font)" aria-hidden="true">
<text x="180" y="18" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">co-occurrence counts</text>
<text x="127" y="42" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">learning</text>
<text x="181" y="42" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">network</text>
<text x="235" y="42" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">pizza</text>
<text x="92" y="85" text-anchor="end" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">deep</text>
<text x="92" y="117" text-anchor="end" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">neural</text>
<text x="92" y="149" text-anchor="end" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">cheese</text>
<rect x="100" y="56" width="51" height="29" rx="4" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1;opacity:1"/>
<text x="125.5" y="75" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">10</text>
<rect x="154" y="56" width="51" height="29" rx="4" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1;opacity:0.74"/>
<text x="179.5" y="75" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">6</text>
<rect x="208" y="56" width="51" height="29" rx="4" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1;opacity:1"/>
<text x="233.5" y="75" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<rect x="100" y="88" width="51" height="29" rx="4" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1;opacity:0.74"/>
<text x="125.5" y="107" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">6</text>
<rect x="154" y="88" width="51" height="29" rx="4" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1;opacity:1"/>
<text x="179.5" y="107" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">10</text>
<rect x="208" y="88" width="51" height="29" rx="4" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1;opacity:0.415"/>
<text x="233.5" y="107" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">1</text>
<rect x="100" y="120" width="51" height="29" rx="4" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1;opacity:1"/>
<text x="125.5" y="139" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<rect x="154" y="120" width="51" height="29" rx="4" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1;opacity:0.415"/>
<text x="179.5" y="139" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">1</text>
<rect x="208" y="120" width="51" height="29" rx="4" style="fill:var(--blue);stroke:var(--line-strong);stroke-width:1;opacity:0.87"/>
<text x="233.5" y="139" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">8</text>
<line x1="272" y1="106" x2="337.8" y2="106" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="342,106 336,108.9 336,103.1" style="fill:var(--line-strong)"/>
<text x="307" y="98" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">PMI, then</text>
<text x="307" y="123" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">max(·, 0)</text>
<text x="460" y="18" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">PPMI</text>
<text x="407" y="42" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">learning</text>
<text x="461" y="42" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">network</text>
<text x="515" y="42" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">pizza</text>
<text x="372" y="85" text-anchor="end" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">deep</text>
<text x="372" y="117" text-anchor="end" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">neural</text>
<text x="372" y="149" text-anchor="end" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">cheese</text>
<rect x="380" y="56" width="51" height="29" rx="4" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1;opacity:0.564533482279069"/>
<text x="405.5" y="75" text-anchor="middle" style="fill:var(--green-ink);font-size:11px;font-weight:700">0.50</text>
<rect x="434" y="56" width="51" height="29" rx="4" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1;opacity:1"/>
<text x="459.5" y="75" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<rect x="488" y="56" width="51" height="29" rx="4" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1;opacity:1"/>
<text x="513.5" y="75" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<rect x="380" y="88" width="51" height="29" rx="4" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1;opacity:1"/>
<text x="405.5" y="107" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<rect x="434" y="88" width="51" height="29" rx="4" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1;opacity:0.5119921433714921"/>
<text x="459.5" y="107" text-anchor="middle" style="fill:var(--green-ink);font-size:11px;font-weight:700">0.37</text>
<rect x="488" y="88" width="51" height="29" rx="4" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1;opacity:1"/>
<text x="513.5" y="107" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<rect x="380" y="120" width="51" height="29" rx="4" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1;opacity:1"/>
<text x="405.5" y="139" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<rect x="434" y="120" width="51" height="29" rx="4" style="fill:var(--surface-2);stroke:var(--line-strong);stroke-width:1;opacity:1"/>
<text x="459.5" y="139" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:400">0</text>
<rect x="488" y="120" width="51" height="29" rx="4" style="fill:var(--green);stroke:var(--line-strong);stroke-width:1;opacity:0.9664868689593318"/>
<text x="513.5" y="139" text-anchor="middle" style="fill:var(--green-ink);font-size:11px;font-weight:700">1.42</text>
<text x="560" y="70" text-anchor="start" style="fill:var(--green-ink);font-size:10.5px;font-weight:400">cheese–pizza: rare but</text>
<text x="560" y="83" text-anchor="start" style="fill:var(--green-ink);font-size:10.5px;font-weight:400">tightly linked, so the</text>
<text x="560" y="96" text-anchor="start" style="fill:var(--green-ink);font-size:10.5px;font-weight:400">highest PPMI (1.42)</text>
<text x="560" y="118" text-anchor="start" style="fill:var(--muted);font-size:10.5px;font-weight:400">negative PMI and unseen</text>
<text x="560" y="131" text-anchor="start" style="fill:var(--muted);font-size:10.5px;font-weight:400">pairs (−∞) clip to 0</text>
</svg>
<p class="fig-cap">The worked example matrix, N = 42. Each cell is ln[count(w,c)·N / (count(w)·count(c))], kept only when positive.</p>
</div>

---

## W.3 SVD for word representations

### W.3.1 The recipe

Factorise the (PPMI) matrix $X\in\mathbb R^{m\times n}$ ($m$ words, $n$ contexts): $X=U\Sigma V^\top$. Keep the top $k$ singular values: $\hat X=U_k\Sigma_kV_k^\top$, the best rank-$k$ approximation (Eckart–Young, as in Week 9).
$$\boxed{W_{\text{word}}=U_k\Sigma_k\in\mathbb R^{m\times k},\qquad W_{\text{context}}=V_k\in\mathbb R^{n\times k}}$$
Row $i$ of $W_{\text{word}}$ is a $k$-dimensional, dense word vector.

### W.3.2 [Derivation] Why $U\Sigma$ and not just $U$

Word similarity in the approximated matrix is $\hat X\hat X^\top$ (dot products of rows). Since $V_k^\top V_k=I$:
$$\hat X\hat X^\top=U_k\Sigma_kV_k^\top V_k\Sigma_kU_k^\top=(U_k\Sigma_k)(U_k\Sigma_k)^\top=W_{\text{word}}W_{\text{word}}^\top.$$
So the short $k$-dimensional rows of $U_k\Sigma_k$ have **exactly the same dot products** as the long $n$-dimensional rows of $\hat X$: same similarities, far fewer numbers.

**[Exam] End-term.** $X_{\text{PPMI}}\in\mathbb R^{1000\times800}$, SVD truncated to $k=50$.

| Statement / question | Answer | Why |
|---|---|---|
| numbers stored for a rank-1 truncation $\sigma_1\mathbf u_1\mathbf v_1^\top$ | **1801** | $1000+800+1$ |
| $W_{\text{word}}=U\Sigma\in\mathbb R^{1000\times50}$ gives 50-d vectors for the 1000 words | ✓ | §W.3.1 |
| $W_{\text{context}}=V\in\mathbb R^{800\times50}$ represents the 800 contexts | ✓ | §W.3.1 |
| SVD needs an iterative gradient-based procedure like CBOW | ✗ | it is a closed-form matrix factorisation |
| since $V^\top V=I$, $\hat X\hat X^\top=W_{\text{context}}W_{\text{context}}^\top$ | ✗ | it equals $W_{\text{word}}W_{\text{word}}^\top$ |

In general a rank-$k$ truncation of an $m\times n$ matrix stores $k(m+n+1)$ numbers instead of $mn$.

---

## W.4 CBOW (predict the word from its context)

### W.4.1 The model

**Continuous bag of words:** given the context, predict the centre word. With one context word $c$ (one-hot $\mathbf x_c$):
$$\mathbf h=W_{\text{context}}\,\mathbf x_c=\mathbf v_c\ \ (\text{the column of }c),\qquad \hat y_w=\frac{\exp(\mathbf u_w^\top\mathbf v_c)}{\sum_{w'\in V}\exp(\mathbf u_{w'}^\top\mathbf v_c)},\qquad \mathcal L=-\log\hat y_w.$$
$\mathbf v$ = context vectors, $\mathbf u$ = word (output) vectors, both $k$-dimensional. Multiplying by a one-hot vector just **selects a column**: no real multiplication happens. With several context words, $\mathbf h$ is the sum (or average) of their columns.

### W.4.2 [Derivation] The updates pull the right pair together

$\mathcal L=-\mathbf u_w^\top\mathbf v_c+\log\sum_{w'}\exp(\mathbf u_{w'}^\top\mathbf v_c)$. Differentiate:
$$\frac{\partial\mathcal L}{\partial\mathbf u_{w'}}=(\hat y_{w'}-y_{w'})\,\mathbf v_c,\qquad \frac{\partial\mathcal L}{\partial\mathbf v_c}=\sum_{w'}(\hat y_{w'}-y_{w'})\,\mathbf u_{w'},$$
with $y_{w'}=1$ for the true word and 0 otherwise. So the GD step is
- true word: $\mathbf u_w\leftarrow\mathbf u_w+\eta(1-\hat y_w)\mathbf v_c$ (moves **toward** $\mathbf v_c$);
- every other word: $\mathbf u_{w'}\leftarrow\mathbf u_{w'}-\eta\hat y_{w'}\mathbf v_c$ (moves **away**).

Words that appear in the same contexts are all pulled toward the same $\mathbf v_c$'s, so they end up close to each other.

### W.4.3 [Ex] One CBOW step, line by line

$|V|=3$, $k=2$, context vector $\mathbf v_c=(1,0)$, word vectors $\mathbf u_1=(1,1)$, $\mathbf u_2=(0,1)$, $\mathbf u_3=(-1,0)$. True word: 1. $\eta=0.5$.

| Line | Calculation | Result |
|---|---|---|
| 1 | scores $\mathbf u_{w}^\top\mathbf v_c$ | $(1,\ 0,\ -1)$ |
| 2 | softmax $\frac{e^{1},e^{0},e^{-1}}{e+1+e^{-1}}$ | $(0.665,\ 0.245,\ 0.090)$ |
| 3 | $\mathcal L=-\ln0.665$ | 0.408 |
| 4 | $\mathbf u_1+0.5(1-0.665)\mathbf v_c$ | $(1.168,\ 1)$ |
| 5 | $\mathbf u_2-0.5(0.245)\mathbf v_c$ | $(-0.122,\ 1)$ |
| 6 | $\mathbf u_3-0.5(0.090)\mathbf v_c$ | $(-1.045,\ 0)$ |
| 7 | $\partial\mathcal L/\partial\mathbf v_c=(0.665-1)\mathbf u_1+0.245\mathbf u_2+0.090\mathbf u_3$ | $(-0.425,\ -0.090)$ |
| 8 | $\mathbf v_c-0.5\times$ line 7 | $(1.212,\ 0.045)$ |

**[!] The bottleneck.** Line 2 sums over the **whole vocabulary**. With $|V|=50{,}000$, every training pair needs 50,000 dot products. §W.5 fixes this.

<div class="fig" role="img" aria-label="One CBOW update">
<svg viewBox="0 0 700 208" width="700" style="font-family:var(--font)" aria-hidden="true">
<line x1="46" y1="141.1" x2="316" y2="141.1" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="50.3" x2="316" y2="50.3" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="88.2" y1="14" x2="88.2" y2="182" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="172.6" y1="14" x2="172.6" y2="182" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="256.9" y1="14" x2="256.9" y2="182" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="14" x2="46" y2="182" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="46" y1="182" x2="316" y2="182" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="88.2" y="195" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">-1</text>
<text x="172.6" y="195" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="256.9" y="195" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">1</text>
<text x="40" y="144.6" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="40" y="53.8" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">1</text>
<circle cx="256.9" cy="50.3" r="5" style="fill:var(--surface);stroke:var(--green-ink);stroke-width:1.6;opacity:0.8"/>
<line x1="256.9" y1="50.3" x2="267.6" y2="50.3" style="stroke:var(--green-ink);stroke-width:1.8;stroke-linecap:round"/>
<polygon points="271.1,50.3 266.1,52.7 266.1,47.9" style="fill:var(--green-ink)"/>
<circle cx="271.1" cy="50.3" r="4" style="fill:var(--green-ink);stroke:var(--green-ink);stroke-width:1"/>
<circle cx="172.6" cy="50.3" r="5" style="fill:var(--surface);stroke:var(--red-ink);stroke-width:1.6;opacity:0.8"/>
<line x1="172.6" y1="50.3" x2="165.8" y2="50.3" style="stroke:var(--red-ink);stroke-width:1.8;stroke-linecap:round"/>
<polygon points="162.3,50.3 167.3,47.9 167.3,52.7" style="fill:var(--red-ink)"/>
<circle cx="162.3" cy="50.3" r="4" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="88.2" cy="141.1" r="5" style="fill:var(--surface);stroke:var(--red-ink);stroke-width:1.6;opacity:0.8"/>
<line x1="88.2" y1="141.1" x2="87.9" y2="141.1" style="stroke:var(--red-ink);stroke-width:1.8;stroke-linecap:round"/>
<polygon points="84.4,141.1 89.4,138.7 89.4,143.5" style="fill:var(--red-ink)"/>
<circle cx="84.4" cy="141.1" r="4" style="fill:var(--red-ink);stroke:var(--red-ink);stroke-width:1"/>
<circle cx="256.9" cy="141.1" r="5" style="fill:var(--surface);stroke:var(--blue-ink);stroke-width:1.6;opacity:0.8"/>
<line x1="256.9" y1="141.1" x2="271.4" y2="137.8" style="stroke:var(--blue-ink);stroke-width:1.8;stroke-linecap:round"/>
<polygon points="274.8,137 270.5,140.5 269.4,135.8" style="fill:var(--blue-ink)"/>
<circle cx="274.8" cy="137" r="4" style="fill:var(--blue-ink);stroke:var(--blue-ink);stroke-width:1"/>
<text x="265.9" y="42.3" text-anchor="start" style="fill:var(--green-ink);font-size:10.5px;font-weight:700">u₁ (true word) → toward v_c</text>
<text x="165.6" y="41.3" text-anchor="end" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">u₂ ← away</text>
<text x="88.2" y="158.1" text-anchor="middle" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">u₃ ← away</text>
<text x="256.9" y="159.1" text-anchor="middle" style="fill:var(--blue-ink);font-size:10.5px;font-weight:700">v_c</text>
<text x="181" y="14" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700"></text>
<text x="550" y="20" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">softmax over the vocabulary</text>
<text x="452" y="61" text-anchor="end" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">word 1 (true)</text>
<rect x="460" y="40" width="139.7" height="16" rx="3" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.2"/>
<rect x="460" y="58" width="164.7" height="16" rx="3" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="604.7" y="52" text-anchor="start" style="fill:var(--muted);font-size:10px;font-weight:400">0.665</text>
<text x="629.7" y="70" text-anchor="start" style="fill:var(--green-ink);font-size:10px;font-weight:700">0.784</text>
<text x="452" y="105" text-anchor="end" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">word 2</text>
<rect x="460" y="84" width="51.4" height="16" rx="3" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.2"/>
<rect x="460" y="102" width="34.5" height="16" rx="3" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.5"/>
<text x="516.4" y="96" text-anchor="start" style="fill:var(--muted);font-size:10px;font-weight:400">0.245</text>
<text x="499.5" y="114" text-anchor="start" style="fill:var(--red-ink);font-size:10px;font-weight:700">0.164</text>
<text x="452" y="149" text-anchor="end" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">word 3</text>
<rect x="460" y="128" width="18.9" height="16" rx="3" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.2"/>
<rect x="460" y="146" width="10.8" height="16" rx="3" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.5"/>
<text x="483.9" y="140" text-anchor="start" style="fill:var(--muted);font-size:10px;font-weight:400">0.090</text>
<text x="475.8" y="158" text-anchor="start" style="fill:var(--red-ink);font-size:10px;font-weight:700">0.051</text>
<text x="550" y="178" text-anchor="middle" style="fill:var(--green-ink);font-size:11px;font-weight:700">loss  0.408  →  0.243  after one step</text>
<rect x="460" y="193" width="10" height="8" rx="0" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1"/>
<text x="474" y="201" text-anchor="start" style="fill:var(--muted);font-size:10px;font-weight:400">before</text>
<rect x="530" y="193" width="10" height="8" rx="0" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1"/>
<text x="544" y="201" text-anchor="start" style="fill:var(--muted);font-size:10px;font-weight:400">after the update</text>
</svg>
<p class="fig-cap">The worked CBOW step with η = 0.5. Hollow points are before the update, filled after: the true word vector moves toward the context vector and the others move away, so the true word's probability rises from 0.665 to 0.784.</p>
</div>

---

## W.5 Skip-gram, negative sampling, hierarchical softmax

### W.5.1 Skip-gram

The reverse of CBOW: given the word $w$, predict each context word $c$ in its window: $p(c\mid w)=\mathrm{softmax}(\mathbf u_c^\top\mathbf v_w)$. Same softmax cost over $|V|$, so it needs a cheaper objective.

<div class="fig" role="img" aria-label="CBOW and skip-gram">
<svg viewBox="0 0 700 174" width="700" style="font-family:var(--font)" aria-hidden="true">
<rect x="0" y="4" width="64" height="20" rx="5" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.5"/>
<text x="32" y="17.7" text-anchor="middle" style="fill:var(--fg-2);font-size:10.5px;font-weight:700">w(t−2)</text>
<line x1="64" y1="14" x2="146.8" y2="47.7" style="stroke:var(--line-strong);stroke-width:1.2;stroke-linecap:round"/>
<polygon points="150,49 144.5,49.3 146.3,44.9" style="fill:var(--line-strong)"/>
<rect x="0" y="30" width="64" height="20" rx="5" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.5"/>
<text x="32" y="43.7" text-anchor="middle" style="fill:var(--fg-2);font-size:10.5px;font-weight:700">w(t−1)</text>
<line x1="64" y1="40" x2="146.5" y2="48.6" style="stroke:var(--line-strong);stroke-width:1.2;stroke-linecap:round"/>
<polygon points="150,49 144.8,50.9 145.3,46.1" style="fill:var(--line-strong)"/>
<rect x="0" y="56" width="64" height="20" rx="5" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.5"/>
<text x="32" y="69.7" text-anchor="middle" style="fill:var(--fg-2);font-size:10.5px;font-weight:700">w(t+1)</text>
<line x1="64" y1="66" x2="146.6" y2="49.7" style="stroke:var(--line-strong);stroke-width:1.2;stroke-linecap:round"/>
<polygon points="150,49 145.6,52.3 144.6,47.6" style="fill:var(--line-strong)"/>
<rect x="0" y="82" width="64" height="20" rx="5" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.5"/>
<text x="32" y="95.7" text-anchor="middle" style="fill:var(--fg-2);font-size:10.5px;font-weight:700">w(t+2)</text>
<line x1="64" y1="92" x2="146.9" y2="50.6" style="stroke:var(--line-strong);stroke-width:1.2;stroke-linecap:round"/>
<polygon points="150,49 146.6,53.4 144.5,49.1" style="fill:var(--line-strong)"/>
<rect x="152" y="34" width="96" height="30" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="200" y="52.9" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">centre w(t)</text>
<rect x="380" y="34" width="96" height="30" rx="8" style="fill:var(--blue);stroke:var(--blue-ink);stroke-width:1.5"/>
<text x="428" y="52.9" text-anchor="middle" style="fill:var(--blue-ink);font-size:11px;font-weight:700">centre w(t)</text>
<line x1="476" y1="49" x2="556.8" y2="15.3" style="stroke:var(--line-strong);stroke-width:1.2;stroke-linecap:round"/>
<polygon points="560,14 556.3,18.1 554.5,13.7" style="fill:var(--line-strong)"/>
<rect x="562" y="4" width="64" height="20" rx="5" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.5"/>
<text x="594" y="17.7" text-anchor="middle" style="fill:var(--fg-2);font-size:10.5px;font-weight:700">w(t−2)</text>
<line x1="476" y1="49" x2="556.5" y2="40.4" style="stroke:var(--line-strong);stroke-width:1.2;stroke-linecap:round"/>
<polygon points="560,40 555.3,42.9 554.8,38.1" style="fill:var(--line-strong)"/>
<rect x="562" y="30" width="64" height="20" rx="5" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.5"/>
<text x="594" y="43.7" text-anchor="middle" style="fill:var(--fg-2);font-size:10.5px;font-weight:700">w(t−1)</text>
<line x1="476" y1="49" x2="556.6" y2="65.3" style="stroke:var(--line-strong);stroke-width:1.2;stroke-linecap:round"/>
<polygon points="560,66 554.6,67.4 555.6,62.7" style="fill:var(--line-strong)"/>
<rect x="562" y="56" width="64" height="20" rx="5" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.5"/>
<text x="594" y="69.7" text-anchor="middle" style="fill:var(--fg-2);font-size:10.5px;font-weight:700">w(t+1)</text>
<line x1="476" y1="49" x2="556.9" y2="90.4" style="stroke:var(--line-strong);stroke-width:1.2;stroke-linecap:round"/>
<polygon points="560,92 554.5,91.9 556.6,87.6" style="fill:var(--line-strong)"/>
<rect x="562" y="82" width="64" height="20" rx="5" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.5"/>
<text x="594" y="95.7" text-anchor="middle" style="fill:var(--fg-2);font-size:10.5px;font-weight:700">w(t+2)</text>
<text x="124" y="122" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">CBOW: context words predict the centre</text>
<text x="500" y="122" text-anchor="middle" style="fill:var(--fg);font-size:11px;font-weight:700">Skip-gram: centre predicts each context word</text>
<rect x="0" y="134" width="215" height="34" rx="8" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.5"/>
<text x="107.5" y="147.9" text-anchor="middle" style="fill:var(--red-ink);font-size:11px;font-weight:700">full softmax</text>
<text x="107.5" y="161.9" text-anchor="middle" style="fill:var(--fg-2);font-size:9.5px;font-weight:500">|V| exponentials per pair</text>
<line x1="215" y1="151" x2="257.8" y2="151" style="stroke:var(--line-strong);stroke-width:1.6;stroke-linecap:round"/>
<polygon points="262,151 256,153.9 256,148.1" style="fill:var(--line-strong)"/>
<rect x="262" y="134" width="215" height="34" rx="8" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="369.5" y="147.9" text-anchor="middle" style="fill:var(--green-ink);font-size:11px;font-weight:700">negative sampling</text>
<text x="369.5" y="161.9" text-anchor="middle" style="fill:var(--fg-2);font-size:9.5px;font-weight:500">k + 1 sigmoids per pair</text>
<text x="496" y="155" text-anchor="middle" style="fill:var(--muted);font-size:11px;font-weight:700">or</text>
<rect x="515" y="134" width="175" height="34" rx="8" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="602.5" y="147.9" text-anchor="middle" style="fill:var(--green-ink);font-size:11px;font-weight:700">hierarchical softmax</text>
<text x="602.5" y="161.9" text-anchor="middle" style="fill:var(--fg-2);font-size:9.5px;font-weight:500">log₂|V| sigmoids</text>
</svg>
<p class="fig-cap">Both models need a softmax over the whole vocabulary; negative sampling or a binary-tree softmax makes each training pair cheap.</p>
</div>

### W.5.2 Negative sampling

Turn "which of 50,000 words?" into many cheap **yes/no** questions. $D$ = observed (word, context) pairs, labelled 1; $D'$ = random (word, random word) pairs, labelled 0, about $k$ per positive pair. Model $P(\text{real}\mid w,c)=\sigma(\mathbf u_c^\top\mathbf v_w)$. Maximise
$$\sum_{(w,c)\in D}\log\sigma(\mathbf u_c^\top\mathbf v_w)+\sum_{(w,r)\in D'}\log\sigma(-\mathbf u_r^\top\mathbf v_w).$$
(Using $1-\sigma(z)=\sigma(-z)$ for the negatives.) Cost per pair: $k+1$ sigmoids instead of $|V|$ exponentials.

**Sampling negatives.** Draw $r$ with probability $\propto\mathrm{count}(r)^{3/4}$. The power $\frac34$ flattens the distribution so rare words are sampled more often than their raw frequency.

| count | raw share | share with $^{3/4}$ |
|---|---|---|
| 100 | 0.901 | 0.827 |
| 10 | 0.090 | 0.147 |
| 1 | 0.009 | 0.026 |

<div class="fig" role="img" aria-label="Negative sampling and hierarchical softmax">
<svg viewBox="0 0 700 188" width="700" style="font-family:var(--font)" aria-hidden="true">
<line x1="46" y1="142" x2="296" y2="142" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="86" x2="296" y2="86" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="30" x2="296" y2="30" style="stroke:var(--line);stroke-width:1;stroke-linecap:round"/>
<line x1="46" y1="30" x2="46" y2="142" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<line x1="46" y1="142" x2="296" y2="142" style="stroke:var(--line-strong);stroke-width:1.5;stroke-linecap:round"/>
<text x="40" y="145.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0</text>
<text x="40" y="89.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">0.5</text>
<text x="40" y="33.5" text-anchor="end" style="fill:var(--muted);font-size:10px;font-weight:400">1</text>
<text x="12" y="86" text-anchor="middle" transform="rotate(-90 12 86)" style="fill:var(--muted);font-size:10.5px;font-weight:400">sampling share</text>
<text x="171" y="16" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">negative sampling: counts vs counts^¾</text>
<rect x="54.3" y="41.1" width="31.7" height="100.9" rx="3" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.4"/>
<rect x="89" y="49.4" width="31.7" height="92.6" rx="3" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.4"/>
<text x="87.5" y="155" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">count 100</text>
<text x="70.2" y="37.1" text-anchor="middle" style="fill:var(--fg-2);font-size:9.5px;font-weight:700">0.901</text>
<text x="104.8" y="45.4" text-anchor="middle" style="fill:var(--green-ink);font-size:9.5px;font-weight:700">0.827</text>
<rect x="137.7" y="131.9" width="31.7" height="10.1" rx="3" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.4"/>
<rect x="172.3" y="125.5" width="31.7" height="16.5" rx="3" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.4"/>
<text x="170.8" y="155" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">count 10</text>
<text x="153.5" y="127.9" text-anchor="middle" style="fill:var(--fg-2);font-size:9.5px;font-weight:700">0.090</text>
<text x="188.2" y="121.5" text-anchor="middle" style="fill:var(--green-ink);font-size:9.5px;font-weight:700">0.147</text>
<rect x="221" y="141" width="31.7" height="1" rx="3" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.4"/>
<rect x="255.7" y="139.1" width="31.7" height="2.9" rx="3" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.4"/>
<text x="254.2" y="155" text-anchor="middle" style="fill:var(--muted);font-size:10px;font-weight:400">count 1</text>
<text x="236.8" y="137" text-anchor="middle" style="fill:var(--fg-2);font-size:9.5px;font-weight:700">0.009</text>
<text x="271.5" y="135.1" text-anchor="middle" style="fill:var(--green-ink);font-size:9.5px;font-weight:700">0.026</text>
<rect x="160" y="170" width="10" height="10" rx="0" style="fill:var(--surface-2);stroke:var(--fg-2);stroke-width:1.2"/>
<text x="174" y="179" text-anchor="start" style="fill:var(--muted);font-size:10.5px;font-weight:400">raw share</text>
<rect x="240" y="170" width="10" height="10" rx="0" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.2"/>
<text x="254" y="179" text-anchor="start" style="fill:var(--muted);font-size:10.5px;font-weight:400">share with ^¾</text>
<text x="560" y="16" text-anchor="middle" style="fill:var(--fg);font-size:12px;font-weight:700">evaluations per prediction, |V| = 65,536</text>
<text x="462" y="57" text-anchor="end" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">full softmax</text>
<rect x="470" y="40" width="149" height="24" rx="4" style="fill:var(--red);stroke:var(--red-ink);stroke-width:1.5"/>
<text x="625" y="57" text-anchor="start" style="fill:var(--red-ink);font-size:10.5px;font-weight:700">65,536</text>
<text x="462" y="95" text-anchor="end" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">neg. sampling, k = 5</text>
<rect x="470" y="78" width="27.8" height="24" rx="4" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="503.8" y="95" text-anchor="start" style="fill:var(--green-ink);font-size:10.5px;font-weight:700">6</text>
<text x="462" y="133" text-anchor="end" style="fill:var(--fg-2);font-size:10.5px;font-weight:400">hier. softmax</text>
<rect x="470" y="116" width="40.6" height="24" rx="4" style="fill:var(--green);stroke:var(--green-ink);stroke-width:1.5"/>
<text x="516.6" y="133" text-anchor="start" style="fill:var(--green-ink);font-size:10.5px;font-weight:700">16</text>
<text x="560" y="162" text-anchor="middle" style="fill:var(--muted);font-size:10.5px;font-weight:400">log scale: ≈ 4,000× fewer exponentials</text>
</svg>
<p class="fig-cap">Left: the ¾ power flattens the sampling distribution so rare words are drawn as negatives more often than their raw share. Right: cost of one prediction under each scheme.</p>
</div>

### W.5.3 [Exam] End-term: one negative-sampling step

Loss for one positive pair and one negative: $L=-\log\sigma(\mathbf w^\top\mathbf c)-\log\sigma(-\mathbf w_{\text{neg}}^\top\mathbf c)$, with $\mathbf w=(1,0)$, $\mathbf c=(1,1)$, $\mathbf w_{\text{neg}}=(0,1)$; update $\mathbf w$ with $\eta=0.5$.

| Line | Calculation | Result |
|---|---|---|
| 1 | $\mathbf w^\top\mathbf c=1$; $\mathbf w_{\text{neg}}^\top\mathbf c=1$ | |
| 2 | $-\ln\sigma(1)=-\ln0.7311$ | 0.3133 |
| 3 | $-\ln\sigma(-1)=-\ln0.2689$ | 1.3133 |
| 4 | $L$ | **1.627** |
| 5 | $\partial L/\partial\mathbf w=-(1-\sigma(\mathbf w^\top\mathbf c))\mathbf c=-\sigma(-1)\mathbf c$ (the negative term has no $\mathbf w$) | $-0.2689\,(1,1)$ |
| 6 | $\mathbf w_{\text{new}}=\mathbf w-0.5\times$ line 5 | $(1.1345,\ 0.1345)$ |
| 7 | $\cos(\mathbf w_{\text{new}},\mathbf c)=\frac{1.269}{1.1424\times1.4142}$ | **0.785** |

Before the step $\cos(\mathbf w,\mathbf c)=1/\sqrt2=0.707$: the update pulled the word toward its true context.

**Where the gradient comes from:** $\frac{d}{dz}[-\log\sigma(z)]=-(1-\sigma(z))$, and $z=\mathbf w^\top\mathbf c$ gives $\partial z/\partial\mathbf w=\mathbf c$.

### W.5.4 Hierarchical softmax

Put the vocabulary at the leaves of a binary tree. $p(w\mid\text{context})$ is the product of left/right sigmoid decisions $\sigma(\pm\mathbf u_{\text{node}}^\top\mathbf h)$ along the path from the root to $w$. Cost: path length $\approx\log_2|V|$. For $|V|=65{,}536$: 16 sigmoids instead of 65,536 exponentials. The probabilities over all leaves still sum to 1 automatically.

---

## W.6 GloVe and evaluating word vectors

### W.6.1 GloVe (global vectors)

Count methods use **global** statistics but train no predictor; prediction methods learn well but only see one window at a time. GloVe asks the vectors to explain the global counts directly:
$$\mathbf v_i^\top\tilde{\mathbf v}_j+b_i+\tilde b_j\approx\log X_{ij},\qquad J=\sum_{i,j}f(X_{ij})\big(\mathbf v_i^\top\tilde{\mathbf v}_j+b_i+\tilde b_j-\log X_{ij}\big)^2.$$
(Start from $\mathbf v_i^\top\tilde{\mathbf v}_j\approx\log P(j\mid i)=\log X_{ij}-\log X_i$; the $\log X_i$ term and symmetry are absorbed into biases.)
Weighting $f(x)=(x/x_{\max})^{\alpha}$ for $x<x_{\max}$, else 1 (typically $\alpha=0.75$, $x_{\max}=100$): rare pairs count less, very frequent pairs do not dominate, and $f(0)=0$ removes $\log0$.
**[Ex]** $f(25)=0.25^{0.75}=0.354$; $f(400)=1$.

### W.6.2 Evaluating word vectors

| Task | How |
|---|---|
| Semantic relatedness | correlate $\cos(\mathbf v_a,\mathbf v_b)$ with human similarity scores |
| Synonym detection | pick the candidate with the highest cosine |
| Analogy | $\mathbf v_{\text{king}}-\mathbf v_{\text{man}}+\mathbf v_{\text{woman}}\approx\mathbf v_{\text{queen}}$: answer = $\arg\max_w\cos(\mathbf v_w,\ \cdot)$ |

**Count vs predict.** Early comparisons favoured prediction (word2vec), but with tuned hyperparameters SVD on PPMI is competitive; in fact skip-gram with negative sampling has been shown to implicitly factorise a shifted PMI matrix ($\mathrm{PMI}-\log k$). The two families are closer than they look.

---

## W.7 Exam toolkit & practice set (word representations)

### W.7.1 Recognition rules

| See | Think |
|---|---|
| one-hot similarity | cosine 0, distance $\sqrt2$ for every pair |
| counts $\mathrm{count}(w,c)$, $\mathrm{count}(w)$, $\mathrm{count}(c)$, $N$ | PMI formula; negative ⇒ PPMI 0 |
| "numbers stored for rank-$k$ SVD" | $k(m+n+1)$ |
| "which matrix gives word vectors" | $W_{\text{word}}=U\Sigma$ (rows), $W_{\text{context}}=V$ |
| CBOW/skip-gram softmax step | scores → softmax → $(\hat y-y)$ times the other vector |
| negative sampling loss | $-\log\sigma(\text{pos})-\sum\log\sigma(-\text{neg})$; only the positive term involves $\mathbf w$ if negatives are other words' vectors |
| "why $^{3/4}$" | boosts rare words as negatives |

### W.7.2 Formula sheet

| Formula | Use |
|---|---|
| $\mathrm{PMI}=\log\frac{\mathrm{count}(w,c)N}{\mathrm{count}(w)\mathrm{count}(c)}$ | association |
| $\hat X=U_k\Sigma_kV_k^\top$, $W_{\text{word}}=U_k\Sigma_k$ | SVD word vectors |
| $\hat y_w=\mathrm{softmax}(\mathbf u_w^\top\mathbf v_c)$, $\partial\mathcal L/\partial\mathbf u_{w'}=(\hat y_{w'}-y_{w'})\mathbf v_c$ | CBOW |
| $\log\sigma(\mathbf u_c^\top\mathbf v_w)+\sum_r\log\sigma(-\mathbf u_r^\top\mathbf v_w)$ | negative sampling |
| $\mathbf v_i^\top\tilde{\mathbf v}_j+b_i+\tilde b_j\approx\log X_{ij}$ | GloVe |

### W.7.3 Practice set

1. $N=1000$, $\mathrm{count}(w)=20$, $\mathrm{count}(c)=50$, $\mathrm{count}(w,c)=5$. PMI (natural log) and PPMI?
2. A $5000\times4000$ PPMI matrix is truncated to rank 100. Numbers stored? Fraction of the original?
3. CBOW scores $(2,1,0)$ for three words; the true word is the first. Softmax and loss? Compare with §8.4.3.
4. Word counts $81,16,1$. Negative-sampling probabilities with the $\frac34$ power?
5. Hierarchical softmax with $|V|=10^6$: about how many sigmoid evaluations per prediction?

### W.7.4 Answers

1. $\ln\frac{5\times1000}{20\times50}=\ln5=1.609$; PPMI $1.609$.
2. $100(5000+4000+1)=900{,}100$, which is $4.5\%$ of $20{,}000{,}000$.
3. Same as §W.4.3: $(0.665,0.245,0.090)$, loss $0.408$. Softmax is unchanged when every score shifts by the same constant.
4. $81^{3/4}=27$, $16^{3/4}=8$, $1^{3/4}=1$; shares $27/36=0.75$, $8/36=0.222$, $1/36=0.028$ (raw: $0.827,0.163,0.010$).
5. $\log_2 10^6\approx20$.
