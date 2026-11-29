/* Week 6 · Space-saving search */
(function () {
  App.register({
    id: "w6-monotone", num: "6.1", category: "w6", order: 1, title: "Monotone (consistent) heuristics",
    tagline: "A local, edge-by-edge condition that makes f never decrease, so A* never reopens CLOSED and CLOSED can be thrown away.",
    tags: ["monotone", "consistent", "triangle", "range of h"],
    intuition: `<p>Admissibility is a <i>global</i> promise: h never overestimates the whole remaining path. Monotonicity is a <i>local</i> promise about every single edge: moving from m to n can lower the estimate by at most what the move cost, h(m) − h(n) ≤ k(m,n). Think of the triangle inequality: the estimate from m cannot beat "go to n first, then use n's estimate".</p>
      <p>Why care? With a monotone h, f never decreases along a path, so the first time A* picks a node, its g is already optimal. Case 3 never happens. That makes it safe to delete CLOSED (frontier search) and is the foundation of the Week 6 memory savers.</p>`,
    lesson: [["Three results you may be asked to derive", `<ol class="steps"><li><b>f never decreases.</b> n is a successor of m: g(n) = g(m) + k(m,n). Monotone: h(m) ≤ k(m,n) + h(n). Add g(m) to both sides: f(m) ≤ f(n).</li>
      <li><b>Monotone ⇒ admissible.</b> Along an optimal path n₀ … n<sub>k</sub> = G, add h(nᵢ) − h(nᵢ₊₁) ≤ k(nᵢ, nᵢ₊₁). The left side telescopes to h(n₀) − h(G) = h(n₀). The right side is h*(n₀). ∎</li>
      <li><b>A node is picked with optimal g.</b> If n were picked with g(n) &gt; g*(n), the first OPEN node n′ on an optimal path to n has f(n′) ≤ g*(n) + h(n) &lt; f(n), so n′ would have been picked first. ∎</li></ol>`],
      ["Range-of-h questions (the common Week 6 numeric)", `<div class="exam"><b class="h">Recipe</b>Monotone range for h(x) = intersection, over every edge x–y, of [h(y) − k, h(y) + k]; also h(G) = 0 and h(x) ≤ k(x, G) if x is adjacent to G. Admissible range = [0, h*(x)].</div>
       <p><b>Example.</b> Undirected: S–A 1, A–B 2, B–G 3, S–B 5. h(S) = 4, h(B) = 3, h(G) = 0, h(A) = x. h*: G 0, B 3, A 5, S 6.<br>Admissible: 0 ≤ x ≤ 5. Monotone: S–A gives |4 − x| ≤ 1, so 3 ≤ x ≤ 5; A–B gives |x − 3| ≤ 2, so 1 ≤ x ≤ 5. Intersection: <b>3 ≤ x ≤ 5</b>.</p>`]],
    playerTitle: "Checking every edge",
    controls: [{ key: "g", label: "Graph", value: "M", options: [["M", "City map (monotone)"], ["G2", "G2 (admissible, not monotone)"], ["H", "Graph H"]] }],
    frames: p => LAB.mono[p.g].frames,
    render: (stage, fr, i, all, p, side) => { V.graph(stage, null, p.g, fr, { fade: false, parents: false }); side.innerHTML = `<div class="lbl">Edges passed</div><div class="mono">${(fr.ok || []).map(e => e.join("–")).join(", ") || "—"}</div><div class="lbl">Edges failed</div><div class="mono" style="color:var(--red)">${(fr.bad || []).map(e => e.join("–")).join(", ") || "—"}</div>`; },
    formulas: [{ tex: "h(m) − h(n) ≤ k(m,n) for every edge, &nbsp;&nbsp; h(G) = 0", symbols: [["undirected", "check both directions: |h(m) − h(n)| ≤ k"]] }],
    reference: {
      summary: "Monotone ⇒ admissible, not the other way round. G2 (h: S5 A6 B0 C1) is admissible but fails on edge A–B (|6 − 0| > 1), and that is exactly why A* needs case 3 on G2.",
      pitfalls: ["Checking only one direction on an undirected graph.", "Forgetting h(G) = 0.", "Mixing up the ranges: the monotone range is always inside the admissible range."],
      variants: [["Range of h(x) for which h is admissible / monotone", "Use the recipe above."], ["Is this h monotone?", "Check every edge, both directions."], ["Derive that f is non-decreasing along a path", "Result 1."],
        ["Why can frontier search delete CLOSED only for a monotone h?", "Because a closed node is never improved later (result 3)."], ["New: a monotone h that is not admissible?", "Impossible (result 2)."]],
      selftest: [["Is Manhattan distance on a 4-connected grid with unit costs monotone?", "Yes: one move changes it by at most 1."], ["Does monotone imply A* expands nodes in non-decreasing f?", "Yes."]],
      related: ["w5-admissible", "w6-ida", "w6-pruning"]
    }
  });

  App.register({
    id: "w6-ida", num: "6.2", category: "w6", order: 2, title: "IDA*: iterative deepening on f",
    tagline: "Depth-first search with an f-bound; raise the bound to the smallest f that was cut off; repeat. Linear memory, repeated work.",
    tags: ["ida*", "iterative deepening", "bound", "visits"],
    intuition: `<p>A* runs out of memory long before it runs out of time. IDA* stores only the current path. Each iteration is a plain DFS that refuses to go past nodes with f greater than a bound. If the goal is not found, the next bound is the <b>smallest f that was cut off</b>, so no node is skipped, and with an admissible h the first goal found is optimal.</p>
      <p>The price is repetition: every iteration starts again from S. The exam asks for the bounds, the number of iterations, and the total number of node visits.</p>`,
    lesson: [["How to count IDA* visits without mistakes", `<ol class="steps"><li>Bound₁ = h(S).</li><li>DFS from S, children in alphabetical order (unless told otherwise), never repeating a state already on the current path.</li><li>A node <b>is visited</b> if its f ≤ bound. A node with f &gt; bound is cut off and not counted (state your convention if the paper says otherwise); remember its f.</li><li>Next bound = smallest f that was cut off. Count S again in every iteration.</li><li>Total = sum of visits over all iterations, including the final one up to the moment G is visited.</li></ol>`]],
    playerTitle: "IDA* iteration by iteration",
    controls: [{ key: "g", label: "Graph", value: "H", options: [["H", "Graph H (C* = 12)"], ["M", "City map"]] }],
    frames: p => LAB.ida[p.g].frames,
    render: (stage, fr, i, all, p, side) => V.graph(stage, side, p.g, fr, { parents: false }),
    formulas: [{ tex: "bound<sub>t+1</sub> = min { f(n) : f(n) &gt; bound<sub>t</sub> in iteration t }" }],
    reference: {
      summary: "Graph H: bounds 9, 10, 11, 12 (4 iterations), 17 visits in total, path S-B-A-D-F-G, cost 12. The city map: bounds 80, 81, 82, 83, 12 visits, while A* picks only 6 nodes.",
      complexity: "<p>Memory O(b·d). Time: if every iteration adds only one new f value and there are N nodes below C*, IDA* does 1 + 2 + … + N = O(N²) visits, against N for A*. It is best when many nodes share the same f (unit costs).</p>",
      pitfalls: ["Starting the bound at 0 instead of h(S).", "Not counting S in each iteration.", "Using the largest cut-off f instead of the smallest.", "Visiting children in insertion order instead of the stated order."],
      variants: [["List the successive bounds", "h(S), then the smallest cut-off f each time."], ["Number of iterations", "Count the bounds used."], ["Total node visits", "Sum over iterations."], ["Memory used", "O(depth): the current path only."],
        ["New: when is IDA* much worse than A*?", "When f values are all distinct (each iteration adds one node)."], ["Full form", "Iterative Deepening A*."]],
      related: ["w6-rbfs", "w6-monotone"]
    }
  });

  const RB = [
    { cur: "S", stack: ["S"], note: "Call RBFS(S, F = 9, limit = ∞). Children: A f = 4 + 7 = 11, B f = 2 + 8 = 10, C f = 6 + 6 = 12. Best B, alternative 11." },
    { cur: "B", stack: ["S", "B"], note: "RBFS(B, 10, limit = min(∞, 11) = 11). Children: A f = 3 + 7 = 10, E f = 9 + 4 = 13. Best A; limit stays min(11, 13) = 11." },
    { cur: "A", stack: ["S", "B", "A"], note: "RBFS(A, 10, 11). Its only new child is D: f = 6 + 5 = 11 ≤ 11." },
    { cur: "D", stack: ["S", "B", "A", "D"], note: "RBFS(D, 11, 11). Children F f = 10 + 2 = 12 and G f = 15 + 0 = 15. Best is 12 > 11: fail, and back up <b>F(D) = 12</b>." },
    { cur: "B", stack: ["S", "B"], note: "A's best is now 12 > 11, so A backs up 12; B's best is 12 > 11, so B backs up <b>12</b> to S." },
    { cur: "S", stack: ["S"], note: "At S: A 11, B 12, C 12. Best A (11), alternative 12." },
    { cur: "A", stack: ["S", "A"], note: "RBFS(A, 11, 12). Children B f = 5 + 8 = 13, D f = 7 + 5 = 12. Best D." },
    { cur: "D", stack: ["S", "A", "D"], note: "RBFS(D, 12, 12). F f = 11 + 2 = 13, G f = 16. Best 13 > 12: D backs up 13, A backs up <b>13</b>." },
    { cur: "S", stack: ["S"], note: "At S: A 13, B 12, C 12. Best B (12, alphabetical before C), alternative 12." },
    { cur: "B", stack: ["S", "B"], note: "RBFS(B, 12, 12). f(B) = 10 &lt; F(B) = 12, so B was explored before: children <b>inherit</b> max(f, 12). A gets 12, E 13. Best A." },
    { cur: "G", stack: ["S", "B", "A", "D", "F", "G"], path: ["S", "B", "A", "D", "F", "G"], note: "A → D → F → G, each with F = 12 ≤ limit 12. Goal reached: S-B-A-D-F-G, cost <b>12</b>." }];
  App.register({
    id: "w6-rbfs", num: "6.3", category: "w6", order: 3, title: "RBFS: best-first in linear space",
    tagline: "Go down the best child, remember the best alternative above you, roll back when you exceed it, and back up the best f found below.",
    tags: ["rbfs", "recursive best first", "backed up"],
    intuition: `<p>RBFS behaves like hill climbing with a safety rope. It always follows the child with the lowest F. It also remembers the best alternative anywhere above it (the <b>limit</b>). As soon as everything below gets worse than that alternative, it climbs back up, and it writes the best f it saw below into the node it leaves (the <b>backed-up value</b>). When it later returns, that value tells it how promising the subtree is.</p>`,
    frames: () => RB,
    render: (stage, fr, i, all, p, side) => V.graph(stage, side, "H", { cur: fr.cur, stack: fr.stack, path: fr.path, visited: fr.stack }, { parents: false, fade: false }),
    reference: {
      summary: "On graph H, RBFS makes 11 calls and finds the optimal S-B-A-D-F-G (12). It typically expands fewer nodes than IDA* because it goes best-first inside each pass. Its weakness is <b>thrashing</b>: switching back and forth between two subtrees whose values are close.",
      steps: ["RBFS(N, F(N), limit): if N is the goal, succeed.", "Compute f for each child; if f(N) &lt; F(N) (N was visited before), a child inherits max(f(child), F(N)).", "Loop: best = child with the least F. If F(best) &gt; limit, return failure with F(best) as the backed-up value.", "alt = second-least F. Recurse into best with limit min(limit, alt); store the returned value as F(best)."],
      compare: `<table class="t"><tr><th></th><th>IDA*</th><th>RBFS</th></tr><tr><td>Order inside a pass</td><td>fixed (left to right)</td><td>best-first</td></tr><tr><td>Memory</td><td>O(b·d)</td><td>O(b·d)</td></tr><tr><td>Re-expansion</td><td>whole tree each iteration</td><td>only on roll-back</td></tr><tr><td>Weakness</td><td>many iterations with distinct f</td><td>thrashing</td></tr></table>`,
      variants: [["Backed-up value of a node after a roll-back", "The best F among its children when it fails."], ["Path / cost returned", "Optimal if h admissible."], ["Order of calls", "Follow the procedure; ties alphabetical."], ["Full form", "Recursive Best-First Search."]],
      related: ["w6-ida"]
    }
  });

  App.register({
    id: "w6-pruning", num: "6.4", category: "w6", order: 4, title: "Pruning OPEN and CLOSED: DFBnB, beam, frontier search",
    tagline: "Memory saved = information discarded = work regenerated. Know what each method throws away and what it costs.",
    tags: ["dfbnb", "beam", "frontier", "dcfs", "smgs", "bfhs", "beam stack"],
    intuition: `<p>A*'s memory is OPEN + CLOSED. Week 6 attacks both. <b>Prune OPEN</b>: once you hold any solution of cost U, a node with f &gt; U can never lead to anything cheaper (if h is admissible), so drop it. Beam search goes further and keeps only the best few per level, which loses optimality. <b>Prune CLOSED</b>: with a monotone h, closed nodes are never improved, so you can delete those whose neighbours are all closed (the kernel) and keep a thin boundary.</p>`,
    lesson: [["What each method keeps and gives up", `<table class="t"><tr><th>Method</th><th>Idea</th><th>Optimal?</th></tr>
      <tr><td>DFBnB</td><td>DFS (best child first) with an upper bound U; prune f ≥ U</td><td>yes (admissible h), linear memory</td></tr>
      <tr><td>Beam search</td><td>keep the best w nodes per level, forget the rest</td><td>no</td></tr>
      <tr><td>BFHS (Breadth-First Heuristic Search)</td><td>breadth-first, keep only f ≤ U, store a few layers</td><td>yes</td></tr>
      <tr><td>Beam stack search</td><td>beam + backtracking over ranges [f<sub>min</sub>, f<sub>max</sub>) per level</td><td>yes (complete)</td></tr>
      <tr><td>Frontier search</td><td>keep only OPEN; each node remembers which neighbours are barred</td><td>cost yes, path needs extra work</td></tr>
      <tr><td>DCFS (Divide &amp; Conquer Frontier Search)</td><td>keep a relay layer in the middle, recurse S→R and R→G to rebuild the path</td><td>yes</td></tr>
      <tr><td>SMGS (Smart Memory Graph Search)</td><td>plain A* until memory runs low, then turn the boundary into relays and delete the kernel</td><td>yes</td></tr></table>
      <div class="note"><b class="h">Vocabulary</b>Boundary node = closed node with a neighbour still on OPEN. Kernel node = closed node whose neighbours are all closed (safe to delete). Relay node = a stored middle node used to rebuild the path.</div>`]],
    playerTitle: "DFBnB and beam search on the city map",
    controls: [{ key: "m", label: "Method", value: "dfbnb", options: [["dfbnb", "DFBnB"], ["1", "Beam w = 1"], ["2", "Beam w = 2"], ["3", "Beam w = 3"]] }],
    frames: p => p.m === "dfbnb" ? LAB.dfbnb.M.frames : LAB.beam[p.m].frames,
    render: (stage, fr, i, all, p, side) => V.graph(stage, side, "M", fr, { parents: false }),
    reference: {
      summary: "DFBnB on the map finds a first solution, lowers U each time it finds a cheaper one, and ends with the optimal 83 using only the current path in memory. Beam search with a narrow beam commits early and can return a dearer path, or fail.",
      variants: [["Full forms (asked verbatim)", "DCFS, SMGS, BFHS, DCBSS (Divide and Conquer Beam Stack Search), DC-BFHS, RBFS, IDA*."], ["Which nodes can be pruned with upper bound U?", "Those with f &gt; U (keep f = U)."], ["Which closed nodes are kernel / boundary?", "Use the definitions above."], ["Is beam search complete / optimal?", "Neither."]],
      related: ["w6-monotone", "w6-align"]
    }
  });

  App.register({
    id: "w6-align", num: "6.5", category: "w6", order: 5, title: "Sequence alignment as graph search",
    tagline: "Aligning two strings is a shortest path on a grid: diagonal = align two letters, down/right = insert a gap.",
    tags: ["alignment", "grid", "dna", "dp"],
    intuition: `<p>State (i, j) means the first i letters of X and the first j letters of Y are aligned. From (i, j) you can move diagonally (align X[i] with Y[j], cost 0 if equal, else the mismatch cost), down (X[i] against a gap) or right (Y[j] against a gap). The goal is the bottom-right corner. It is a directed grid, so CLOSED grows like the area while OPEN stays like a line: this is the problem that motivated frontier search.</p>`,
    controls: [{ key: "a", label: "Strings", value: "a", options: [["a", "GCAT vs GAT"], ["b", "AC vs CA"]] }],
    frames: p => LAB.align[p.a].frames,
    side: false,
    render: (stage, fr, i, all, p) => V.grid(stage, LAB.align[p.a].X, LAB.align[p.a].Y, fr),
    formulas: [{ tex: "D(i,j) = min { D(i−1,j−1) + mis(x<sub>i</sub>,y<sub>j</sub>), &nbsp;D(i−1,j) + indel, &nbsp;D(i,j−1) + indel }", symbols: [["here", "match 0, mismatch 3, indel 2"]] }],
    reference: {
      summary: "GCAT vs GAT costs 2 (G−AT under GCAT: one gap). AC vs CA costs 4: two gaps (−AC / CA−) are cheaper than two mismatches (6). The penalties decide the alignment: with mismatch 7 and indel 3, gaps win; with mismatch 5, a mismatch wins.",
      why: `<p><b>Heuristic</b>: h(i, j) = indel × |(|X| − i) − (|Y| − j)|. The leftover lengths differ by that much, so at least that many gaps are needed. Each move changes the difference by at most 1 at a cost of at least that much, so h is monotone.</p>`,
      variants: [["Cost of the optimal alignment", "Fill the grid or reason about gaps vs mismatches."], ["Which grows faster here, OPEN or CLOSED?", "CLOSED (area) vs OPEN (a diagonal line)."], ["Is the gap heuristic admissible / monotone?", "Yes / yes."]],
      related: ["w6-pruning"]
    }
  });
})();
