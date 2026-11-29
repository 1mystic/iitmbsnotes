/* Week 7 · Game playing */
(function () {
  const nm = p => p.length === 5 ? V.L16[parseInt(p.slice(1), 2)] : (p === "r" ? "root" : "n" + p.slice(1));
  const treeCtl = { key: "t", label: "Tree", value: "drill", options: [["drill", "Drill tree (notes)"], ["mock", "Mock-paper tree"]] };
  const leavesOf = p => LAB.games[p.t].leaves;
  const leafStrip = (p) => `<div class="lbl">Horizon values</div><div class="mono">${V.L16.split("").map((l, i) => l + "=" + leavesOf(p)[i]).join("  ")}</div>`;

  App.register({
    id: "w7-minimax", num: "7.1", category: "w7", order: 1, title: "Game trees, minimax and strategies",
    tagline: "MAX picks the largest child, MIN the smallest. A strategy fixes MAX's choices and keeps every MIN reply.",
    tags: ["minimax", "strategy", "count", "horizon effect"],
    intuition: `<p>A two-player, zero-sum, perfect-information game is a tree: MAX moves at square nodes, MIN at circles, and the horizon (leaf) values say how good the position is for MAX. If both play perfectly, MAX takes the child with the largest value and MIN the child with the smallest. Backing values up from the leaves to the root gives the <b>minimax value</b>.</p>
      <p>A <b>strategy for MAX</b> is a complete plan: one move at every MAX node it can reach, and an answer ready for <i>every</i> MIN reply. Its value is the worst leaf it can lead to. The <b>best strategy</b> is the one whose worst leaf is largest, and its value equals the minimax value.</p>`,
    lesson: [["Counting strategies (2025 T2, 2025 T3)", `<ol class="steps"><li>MAX's strategy picks <b>one</b> child at each MAX node it reaches, and keeps <b>all</b> children at MIN nodes.</li><li>Count recursively: at a MAX node, add the counts of its children (choose one); at a MIN node, multiply them (must handle all).</li><li>4-ply binary tree (MAX, MIN, MAX, MIN): leaves give 1; depth-3 MIN: 1 × 1 = 1; depth-2 MAX: 1 + 1 = 2; depth-1 MIN: 2 × 2 = 4; root MAX: 4 + 4 = <b>8</b>.</li><li>2-ply tree with branching 3 (MAX then MIN): 1 + 1 + 1 = <b>3</b> (2025 T2 answer B).</li><li>Deeper trees: keep applying the recursion. A 6-ply binary tree gives (bottom up) 1, 1, 2, 4, 8, 64, <b>128</b>. Do not guess a closed formula under time pressure.</li></ol>`],
      ["W/D/L trees and the one-leaf flip (2024 T1 – 2025 T1)", `<p>With outcomes instead of numbers, use W &gt; D &gt; L for MAX. Back them up exactly as minimax.</p><ol class="steps"><li>Find the root outcome.</li><li>To <b>change the outcome by changing one leaf</b>: only leaves whose change propagates to the root qualify. Walk down from the root along nodes whose value is "tight" (decided by one child), and test candidate leaves.</li><li>Raising a value at a MAX node, or lowering it at a MIN node, propagates only if it beats the current best there.</li><li>The papers accept every correct (leaf, new value) pair, so give one you have actually checked.</li></ol>`],
      ["The horizon effect (2026 T2 written question)", `<div class="exam"><b class="h">Model answer (under 100 words)</b>A game program searches to a fixed depth and evaluates the frontier statically. Anything that happens beyond that depth is invisible. So a program can walk into a disaster just past the horizon, or it can make pointless delaying moves (e.g. checks) that push an inevitable loss beyond the horizon and then believe the position is fine. Remedies: quiescence search (search on until the position is quiet) and singular extensions.</div>`]],
    playerTitle: "Backing up minimax values, then the best strategy",
    controls: [treeCtl],
    frames: p => LAB.games[p.t].minimax.frames,
    render: (stage, fr, i, all, p, side) => { V.game(stage, leavesOf(p), fr); side.innerHTML = leafStrip(p) + `<div class="lbl">Shapes</div><div class="small">square = MAX node · circle = MIN node · red edges = MAX's best strategy</div>`; },
    reference: {
      summary: "Drill tree: bottom MIN layer 7 3 6 4 2 10 5 1, MAX layer 7 6 10 5, MIN layer 6 5, root 6. Best strategy leaves A, B, E, F. Mock tree: root 10, best strategy I, J, M, N.",
      pitfalls: ["Choosing one child at MIN nodes when listing a strategy: a strategy must answer every MIN reply.", "Listing leaves of the principal variation only (2 leaves) when the strategy has 4.", "Counting MAX nodes the strategy never reaches."],
      variants: [["Leaves in the best strategy (every games paper)", "Back up values, choose the best child at each reached MAX node, keep all MIN children."], ["Number of strategies for MAX", "Recursion: add at MAX, multiply at MIN."],
        ["The MAX strategy most favourable to MIN (2025 T3)", "The strategy with the smallest value (its worst leaf is the smallest)."], ["What defines the best strategy? (2026 T1 MSQ)", "A strategy for MAX that yields the best guaranteed value assuming perfect play. It does <b>not</b> always win."],
        ["W/D/L outcome and the single-leaf flip", "See the lesson card."], ["Horizon effect (written)", "See the model answer."], ["New: number of strategies for MIN", "Same recursion with roles swapped: add at MIN nodes, multiply at MAX nodes."]],
      selftest: [["Root value 6. Can MAX's best strategy contain a leaf worth 3?", "No: its value is the minimum over its leaves, and that equals 6. (Other leaves can be larger.)"], ["How many strategies does MAX have in a 2-ply binary tree?", "2."]],
      related: ["w7-alphabeta", "w7-sss"]
    }
  });

  /* W/D/L tree computed in the page */
  const WDL = ["W", "L", "D", "W", "L", "L", "D", "W"]; // 3-ply binary: MAX, MIN, MAX? we use MAX root, MIN, MAX leaves-parents
  const RANK = { W: 2, D: 1, L: 0 }, UNR = ["L", "D", "W"];
  function wdlBack(leaves) { // depth 3: root MAX, MIN, MAX, leaves
    const v = {}; leaves.forEach((x, i) => v["r" + i.toString(2).padStart(3, "0")] = x);
    for (let d = 2; d >= 0; d--) for (let k = 0; k < 2 ** d; k++) {
      const p = "r" + (d ? k.toString(2).padStart(d, "0") : ""), a = RANK[v[p + "0"]], b = RANK[v[p + "1"]];
      v[p] = UNR[d % 2 === 0 ? Math.max(a, b) : Math.min(a, b)];
    }
    return v;
  }
  function wdlFrames() {
    const base = wdlBack(WDL), fr = [];
    fr.push({ v: Object.fromEntries(Object.entries(base).filter(([k]) => k.length === 4)), note: "A 3-ply W/D/L tree (MAX at the root, MIN, MAX, then outcomes for MAX). Order W &gt; D &gt; L." });
    const order = ["r00", "r01", "r10", "r11", "r0", "r1", "r"];
    const cur = Object.fromEntries(Object.entries(base).filter(([k]) => k.length === 4));
    order.forEach(p => { cur[p] = base[p]; const d = p.length - 1; fr.push({ v: { ...cur }, active: p, note: `${d % 2 === 0 ? "MAX" : "MIN"} node ${p === "r" ? "root" : p}: ${d % 2 === 0 ? "best" : "worst"} of (${base[p + "0"]}, ${base[p + "1"]}) for MAX = <b>${base[p]}</b>.` }); });
    const flips = [];
    WDL.forEach((x, i) => ["W", "D", "L"].forEach(y => { if (y === x) return; const t = WDL.slice(); t[i] = y; if (wdlBack(t).r !== base.r) flips.push("abcdefgh"[i] + "→" + y); }));
    fr.push({ v: { ...cur }, flips, note: `Root outcome <b>${base.r}</b>. Single-leaf changes that flip it (checked by brute force): ${flips.join(", ")}. Every other single change leaves the root at ${base.r}.` });
    return fr;
  }
  App.register({
    id: "w7-wdl", num: "7.2", category: "w7", order: 2, title: "W/D/L trees and flipping the outcome",
    tagline: "Back up outcomes with W > D > L, then find the one leaf whose change reaches the root.",
    tags: ["win draw loss", "flip", "outcome"],
    intuition: `<p>Many papers start the games passage with a tree whose leaves are W, D or L (for MAX). Treat them as 2, 1, 0 and do minimax. The second question asks which single leaf you could change to change the result. A change matters only if every node on the way up "passes it on": a MAX node passes on an improvement only if it beats its other children, and a MIN node passes on a worsening only if it is worse than its other children.</p>`,
    frames: wdlFrames,
    render(stage, fr, i, all, p, side) {
      const s = V.svg(640, 260), X = q => { const d = q.length - 1, idx = d ? parseInt(q.slice(1), 2) : 0; return 20 + (idx + .5) * 600 / 2 ** d; }, Y = q => 30 + (q.length - 1) * 66;
      const ids = []; (function r(q) { ids.push(q); if (q.length < 4) { r(q + "0"); r(q + "1"); } })("r");
      ids.forEach(q => { if (q !== "r") V.el(s, "line", { x1: X(q.slice(0, -1)), y1: Y(q.slice(0, -1)) + 15, x2: X(q), y2: Y(q) - 15, stroke: "var(--grey)", "stroke-width": 2 }); });
      ids.forEach(q => { const d = q.length - 1, v = fr.v[q]; V.node(s, X(q), Y(q), v || "", q === fr.active ? "active" : v ? (v === "W" ? "done" : v === "L" ? "bad" : "open") : "none", { shape: d === 1 ? "circle" : "square", r: 15 }); if (d === 3) V.text(s, X(q), Y(q) + 30, "abcdefgh"[parseInt(q.slice(1), 2)], { size: 12, fill: "var(--mut)" }); });
      V.mount(stage, s);
      side.innerHTML = `<div class="small">green = W · yellow = D · red = L · square = MAX · circle = MIN</div>` + (fr.flips ? `<div class="lbl">Flipping changes</div><div class="mono">${fr.flips.join("<br>")}</div>` : "");
    },
    reference: {
      summary: "Here the root is decided by the left MIN node. Only leaves feeding the decisive values can flip it. In the papers, check each candidate by recomputing just the path from that leaf to the root.",
      variants: [["Outcome when both play perfectly", "Back up W > D > L."], ["One leaf change that changes the outcome (label, new value)", "Test leaves on tight nodes; recompute the path to the root."], ["New: how many leaves can flip the outcome?", "Brute force, as in the last step above."]],
      related: ["w7-minimax"]
    }
  });

  App.register({
    id: "w7-alphabeta", num: "7.3", category: "w7", order: 3, title: "Alpha-beta pruning",
    tagline: "Carry a window (α, β). A MIN node stops when a child ≤ α (α-cut); a MAX node stops when a child ≥ β (β-cut).",
    tags: ["alpha beta", "cut", "pruned"],
    intuition: `<p>Alpha-beta computes the same root value as minimax while skipping subtrees that cannot matter. <b>α</b> is the value MAX is already sure of somewhere above; <b>β</b> is the value MIN is already sure of. If a MIN node finds a child worth ≤ α, MAX above will never let the game come here, so the MIN node's other children are skipped: an <b>α-cut</b>. Symmetrically, a MAX node that finds a child ≥ β causes a <b>β-cut</b>.</p>`,
    lesson: [["Names and conditions (2025 T2, 2026 T1 MCQs)", `<table class="t"><tr><th></th><th>made by</th><th>triggered when</th><th>prunes</th></tr><tr><td>α-cut</td><td>a MIN node</td><td>eval(child) ≤ α</td><td>the MIN node's remaining children (MAX nodes)</td></tr><tr><td>β-cut</td><td>a MAX node</td><td>eval(child) ≥ β</td><td>the MAX node's remaining children (MIN nodes)</td></tr></table>
      <p>α is <b>refined</b> (raised) only when a child's value lies strictly inside (α, β) at a MAX node. A value ≥ β is a cut instead; a value ≤ α changes nothing.</p>`],
      ["Hand procedure", `<ol class="steps"><li>Root: (α, β) = (−∞, +∞). Pass the window down to each child.</li><li>At a leaf, return its value.</li><li>At a MAX node: v = max(v, child); α = max(α, v). If α ≥ β, stop (β-cut).</li><li>At a MIN node: v = min(v, child); β = min(β, v). If α ≥ β, stop (α-cut).</li><li>List every leaf under the skipped children.</li></ol>`]],
    playerTitle: "Alpha-beta, left to right",
    controls: [treeCtl],
    frames: p => LAB.games[p.t].ab.frames,
    render: (stage, fr, i, all, p, side) => { V.game(stage, leavesOf(p), fr); side.innerHTML = leafStrip(p) + `<div class="lbl">Leaves inspected</div><div style="font:800 20px system-ui">${fr.visited} / 16</div><div class="lbl">Pruned so far</div><div class="mono">${[...new Set((fr.pruned || []).filter(x => x.length === 5).map(nm))].sort().join(", ") || "—"}</div><div class="small">α/β labels show each node's current window · ✕ marks a cut edge</div>`; },
    formulas: [{ tex: "MAX: α ← max(α, v), cut if α ≥ β &nbsp;&nbsp;&nbsp; MIN: β ← min(β, v), cut if α ≥ β" }],
    reference: {
      summary: "Drill tree: D, N and P are pruned, all by α-cuts; 13 leaves are inspected; value 6. Mock tree: G and H by a β-cut, L and P by α-cuts; 12 leaves inspected; value 10.",
      worked: [{ title: "mock tree, in words", body: `<p>Left: MIN(A, B) = 3; at the next MIN node C = 16 &gt; 3 but D = 1 gives 1; MAX = 3, so β = 3 for the left MIN node's next child. MIN(E, F) = 8 ≥ β = 3 at the MAX node: <b>β-cut</b>, prune G and H. The left MIN node is 3, so root α = 3. Right: MIN(I, J) = 25, so the MAX node has α = 25; K = 9 ≤ 25 is an <b>α-cut</b>, prune L. MIN(M, N) = 10, so the next MAX node has α = 10; O = 5 ≤ 10, another α-cut, prune P. Root = 10.</p>` }],
      pitfalls: ["Calling a cut by the node type it prunes instead of the node that makes it (the papers' MSQ is about exactly this).", "Forgetting to pass the updated window to the second child.", "Pruning a node whose value is exactly equal to α at a MIN node? Yes: ≤ α cuts, including equality."],
      variants: [["Horizon nodes pruned by alpha-beta (every games paper)", "Run the procedure, list leaves under cut subtrees."], ["Nodes pruned by β-cuts only / α-cuts only (2026 T2)", "Keep the two kinds separate while you trace."],
        ["Which statements about α-cut / β-cut are true? (2025 T2)", "Use the table."], ["Condition that triggers an α-cut / refines α", "eval(child) ≤ α / α &lt; eval(child) &lt; β."], ["New: value of a node whose subtree was cut", "Only a bound: ≤ v at MIN, ≥ v at MAX."]],
      related: ["w7-ordering", "w7-sss"]
    }
  });

  App.register({
    id: "w7-ordering", num: "7.4", category: "w7", order: 4, title: "Move ordering changes how much alpha-beta prunes",
    tagline: "Same leaves, different child order: best-first ordering inspects b^⌈d/2⌉ + b^⌊d/2⌋ − 1 leaves; worst ordering inspects all of them.",
    tags: ["ordering", "best case", "killer"],
    intuition: `<p>Alpha-beta prunes as soon as one child proves a node is hopeless. If the best move is tried first, the window tightens immediately and the rest is cut. If the best move is tried last, nothing is cut. Switch the ordering below and watch the leaf count.</p>`,
    controls: [treeCtl, { key: "o", label: "Child order", value: "ab_best", options: [["ab_best", "best first"], ["ab", "as drawn"], ["ab_worst", "worst first"]] }],
    frames: p => LAB.games[p.t][p.o].frames,
    render: (stage, fr, i, all, p, side) => { V.game(stage, leavesOf(p), fr); side.innerHTML = `<div class="lbl">Leaves inspected</div><div style="font:800 26px system-ui">${fr.visited} / 16</div><div class="small">best first: 2² + 2² − 1 = 7 · worst first: 16</div><div class="small">(the tree is drawn in its original layout; the ordering only changes which child is visited first)</div>`; },
    formulas: [{ tex: "best-case leaves = b<sup>⌈d/2⌉</sup> + b<sup>⌊d/2⌋</sup> − 1 ≈ b<sup>d/2</sup>", symbols: [["effect", "the same time searches about twice as deep"]] }],
    reference: {
      summary: "For b = 2, d = 4: best ordering 7 leaves, the drawn order of the drill tree 13, worst ordering 16. Real programs approximate good ordering with iterative deepening, killer moves and history heuristics.",
      variants: [["Best-case number of leaves for b, d", "b^⌈d/2⌉ + b^⌊d/2⌋ − 1."], ["Explain why reordering changes pruning (written)", "The first child sets the bound; a good first child makes the bound tight."], ["New: reorder children to maximise pruning", "Put the best child first at every node (largest at MAX, smallest at MIN)."]],
      related: ["w7-alphabeta"]
    }
  });

  App.register({
    id: "w7-sss", num: "7.5", category: "w7", order: 5, title: "SSS*: best-first search over strategies",
    tagline: "OPEN holds (node, LIVE/SOLVED, h) sorted by h. Refine the most promising MAX strategy; purge when a MAX node is solved.",
    tags: ["sss*", "initial cluster", "solved", "purged"],
    intuition: `<p>SSS* treats the game as a search over MAX strategies. It starts with the <b>initial cluster</b>: all children at MAX nodes and the first child at MIN nodes, i.e. one leaf for each combination of MAX choices. Every entry carries h, an upper bound on what its strategy can be worth. SSS* always works on the entry with the highest h, so it refines the most promising strategy first, and it never inspects more leaves than alpha-beta.</p>`,
    lesson: [["The six rules (memorise them as pairs)", `<table class="t"><tr><th>Popped entry</th><th>Node type</th><th>Action</th></tr>
      <tr><td>LIVE</td><td>leaf</td><td>insert (leaf, SOLVED, min(h, value))</td></tr>
      <tr><td>LIVE</td><td>MAX node</td><td>insert all children as LIVE with the same h</td></tr>
      <tr><td>LIVE</td><td>MIN node</td><td>insert the first child as LIVE with the same h</td></tr>
      <tr><td>SOLVED</td><td>child of a MIN node, not last</td><td>insert the next sibling as LIVE with the same h</td></tr>
      <tr><td>SOLVED</td><td>child of a MIN node, last</td><td>insert the parent as SOLVED with h</td></tr>
      <tr><td>SOLVED</td><td>child of a MAX node</td><td>insert the parent as SOLVED with h, and <b>purge</b> every other entry below that parent</td></tr></table>
      <p>Stop when (root, SOLVED, h) is popped: h is the minimax value. Ties in h: follow the course convention (the trace here keeps left-to-right order).</p>`]],
    playerTitle: "SSS* with its OPEN list",
    controls: [treeCtl],
    frames: p => LAB.games[p.t].sss.frames,
    render: (stage, fr, i, all, p, side) => {
      V.game(stage, leavesOf(p), fr);
      side.innerHTML = `<div class="lbl">OPEN (popped next = first row)</div>` + V.table(["node", "status", "h"], (fr.open || []).map(e => [nm(e[0]), e[1], e[2]]), 0) +
        `<div class="lbl">SOLVED leaves so far</div><div class="mono">${Object.keys(fr.solved || {}).filter(k => k.length === 5).map(nm).join(", ") || "—"}</div><div class="lbl">Purged</div><div class="mono">${(fr.purged || []).map(nm).join(", ") || "—"}</div><div class="small">internal nodes are named by path: n0 = root's left child, n01 = its right child …</div>`;
    },
    reference: {
      summary: "Drill tree: initial cluster A, C, I, K; leaves solved in order A, C, I, K, L, M, O, B, E, F, G, H; purged C, H, I, M, O; value 6. Mock tree: initial A, C, I, K; purged B, D, K, O; value 10.",
      steps: ["OPEN = [(root, LIVE, ∞)].", "Pop the entry with the highest h; apply the matching rule from the table.", "Record which leaves become SOLVED and which entries get purged.", "Stop when the root is SOLVED."],
      pitfalls: ["Initial cluster: first child at MIN nodes, but <b>all</b> children at MAX nodes. In a 4-ply binary tree that gives 4 leaves (A, C, I, K).", "Purging only leaves: the rule purges every entry below the MAX parent, LIVE or SOLVED.", "Counting purged entries as 'popped' (2026 T2 asked for removed-not-popped)."],
      variants: [["Leaves in the initial cluster (2024 T1 – 2025 T3)", "All at MAX, first at MIN. For a 3-ply tree with MAX at the root this can be 6 (2024 T1: A, B, E, F, I, J)."], ["Leaves that become SOLVED", "From the trace."], ["SOLVED leaves not in the initial cluster (2026 T1)", "Solved minus initial."],
        ["SOLVED leaves removed by the pruning step (2026 T2)", "Entries purged by rule 6."], ["Correct statements about SSS* (2025 T3 MSQ)", "Only a SOLVED node at the head of OPEN can solve its parent; a LIVE leaf at the head becomes SOLVED immediately."], ["New: does SSS* ever look at a leaf alpha-beta prunes?", "No: SSS* inspects a subset of alpha-beta's leaves."]],
      related: ["w7-alphabeta", "w7-minimax"]
    }
  });
})();
