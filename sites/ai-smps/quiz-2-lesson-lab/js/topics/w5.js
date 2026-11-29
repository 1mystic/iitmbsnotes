/* Week 5 · Finding optimal paths */
(function () {
  const G = (gid, opts = {}) => (stage, fr, i, all, p, side) => V.graph(stage, side, typeof gid === "function" ? gid(p) : gid, fr, opts);

  App.register({
    id: "w5-why", num: "5.1", category: "w5", order: 1, title: "Why Week 4 searches are not enough",
    tagline: "Fewest edges is not cheapest, and a good guess is not a guarantee. Week 5 wants both: the cheapest path and a proof.",
    tags: ["bfs", "best first", "optimal", "cost"],
    intuition: `<p>Up to Week 4 you met two families. <b>Blind search</b> (BFS, DFS) never looks at costs: BFS finds the path with the <i>fewest edges</i>. <b>Heuristic search</b> (Best-First, Hill Climbing) ranks nodes by <b>h</b>, a guess of how far the goal is. It is fast, but it trusts the guess completely and ignores the cost already paid.</p>
      <p>Week 5 adds edge costs and asks for the <b>cheapest</b> path, with a proof that nothing cheaper exists. The trick is to rank nodes by what a solution through them <i>must at least</i> cost. Think of planning a taxi ride: BFS minimises the number of turns, Best-First drives towards the tower it can see, and A* adds the meter reading so far to an honest estimate of what is left.</p>`,
    lesson: [["Vocabulary you will use in every lesson", `<table class="t"><tr><th>Symbol</th><th>Meaning</th><th>Remember</th></tr>
      <tr><td>k(m,n)</td><td>cost of the edge m→n</td><td>given on the figure</td></tr>
      <tr><td>g(n)</td><td>cost of the best path from S to n <i>found so far</i></td><td>can only go down as search continues</td></tr>
      <tr><td>g*(n)</td><td>true cheapest cost S→n</td><td>g(n) ≥ g*(n)</td></tr>
      <tr><td>h(n)</td><td>heuristic estimate of the cost n→G</td><td>given (often Manhattan distance)</td></tr>
      <tr><td>h*(n)</td><td>true cheapest cost n→G</td><td>unknown to the algorithm; you compute it to check admissibility</td></tr>
      <tr><td>f(n) = g(n) + h(n)</td><td>estimated cost of the cheapest solution through n</td><td>A* sorts OPEN on f</td></tr>
      <tr><td>C*</td><td>optimal solution cost = h*(S)</td><td>B&amp;B always returns it</td></tr></table>`]],
    playerTitle: "Same map, four algorithms: watch which path each returns",
    controls: [{ key: "alg", label: "Algorithm", value: "bfs", options: [["bfs", "BFS"], ["best", "Best-First (h)"], ["dijkstra", "Dijkstra / B&B (g)"], ["astar", "A* (g + h)"]] }],
    frames: p => LAB.why[p.alg].frames,
    render: (stage, fr, i, all, p, side) => V.graph(stage, side, "M", fr, { hzero: p.alg === "dijkstra", fname: p.alg === "best" ? "h" : p.alg === "dijkstra" ? "g" : "f" }),
    reference: {
      summary: "On the city map (h = 10 × Manhattan distance), BFS returns S-B-F-G (3 edges, cost 94), Best-First returns S-A-C-E-G (cost 91), and both Dijkstra and A* return S-A-D-E-G (cost 83). Dijkstra needs more picks than A*, because it has no sense of direction. A* gets the optimal answer while expanding the fewest nodes, and that is the whole point of Week 5.",
      compare: `<table class="t"><tr><th>Algorithm</th><th>OPEN ordered by</th><th>Optimal?</th><th>Here</th></tr>
        <tr><td>BFS</td><td>depth (FIFO)</td><td>only if all edges cost the same</td><td>S-B-F-G, 94</td></tr>
        <tr><td>Best-First</td><td>h</td><td>no</td><td>S-A-C-E-G, 91</td></tr>
        <tr><td>Hill Climbing</td><td>h, keep only the best child</td><td>no, can get stuck</td><td>S-A-C-E-G, 91</td></tr>
        <tr><td>B&amp;B / Dijkstra</td><td>g</td><td>yes</td><td>S-A-D-E-G, 83</td></tr>
        <tr><td>A*</td><td>g + h</td><td>yes if h admissible</td><td>S-A-D-E-G, 83 (fewer picks)</td></tr>
        <tr><td>WA* (w)</td><td>g + w·h</td><td>no, cost ≤ w·C*</td><td>S-B-F-G, 94 (w = 2)</td></tr></table>`,
      variants: [["Which algorithms return an optimal path on this map? (MSQ)", "Run each one and compare its cost with C* from B&amp;B. Beware: A* is optimal only when h is admissible. In 2026 T1 the answer was B&amp;B and BFS, <i>not</i> A*, because h overestimated."],
        ["Which algorithm finds the path with the fewest edges?", "BFS (goal test on generation)."],
        ["Order these by the number of nodes expanded", "Usually Best-First ≤ A* ≤ Dijkstra, but only A* and Dijkstra guarantee optimality."],
        ["New variant: give a graph where Best-First is optimal but BFS is not", "Make h perfect (h = h*): Best-First then walks the optimal path. Add a long cheap path with more edges to fool BFS."]],
      selftest: [["Why does BFS fail even though it is complete?", "It minimises the number of edges, not their total cost. A path with more but cheaper edges is invisible to it."],
        ["Why does Best-First fail?", "It ignores g, the cost already paid, so it happily takes an expensive edge that points towards G."],
        ["What two pieces of information does A* combine?", "g(n), the exact cost so far, and h(n), an estimate of the cost left: f = g + h."]],
      related: ["w5-bnb", "w5-astar", "w5-wastar"]
    }
  });

  App.register({
    id: "w5-bnb", num: "5.2", category: "w5", order: 2, title: "Branch & Bound: refine the cheapest partial path",
    tagline: "Keep a tree of partial paths, always extend the cheapest one, and stop when a complete path is the cheapest thing on the table.",
    tags: ["branch and bound", "tree", "counts", "uniform cost"],
    intuition: `<p>Imagine every path that leaves S as a <b>partial solution</b> with a price tag g. Branch &amp; Bound repeatedly takes the <b>cheapest</b> partial path and extends it by one edge in every possible way (that is <i>refining</i>, or <i>branching</i>).</p>
      <p>Why does this give the optimal answer? Costs are positive, so extending a path never makes it cheaper. When the cheapest partial path on the table already ends in G, every other partial path costs at least as much <i>before</i> it even reaches G. That comparison is the <b>bound</b>. This is the same reason Dijkstra works.</p>`,
    lesson: [["The two versions you must not mix up", `<div class="g2"><div class="note"><b class="h">Tree search (the exam's "B&amp;B tree")</b>No CLOSED list. A state can appear many times, once for each different loop-free path. A child is skipped only if its state is already <b>on its own path</b>. The papers ask: "how many times does each state occur in the final tree?"</div>
      <div class="tip"><b class="h">Graph search (= Dijkstra)</b>Keep CLOSED. Each state is expanded once, with its cheapest g. This is what you use for "the cost found by B&amp;B" questions; the cost is the same either way.</div></div>`],
      ["Counting rule (2026 T2 asked exactly this)", `<ol class="steps"><li>Refine nodes in order of g (ties: alphabetical by state).</li><li>Every refinement adds <b>all</b> its loop-free children to the tree, even ones that will never be refined.</li><li>Stop when the node you <b>pick</b> ends in G. Children of unrefined nodes are not created.</li><li>Count each state's occurrences among all nodes ever created, including goal leaves that were generated but never picked.</li></ol>`]],
    playerTitle: "B&B tree growing one refinement at a time",
    controls: [{ key: "g", label: "Graph", value: "T", options: [["T", "small graph T"], ["G1", "graph G1"]] }],
    frames: p => LAB.bnb[p.g].frames,
    side: true,
    render(stage, fr, i, all, p, side) {
      const box1 = document.createElement("div"); stage.appendChild(box1);
      const openS = new Set(fr.open), ref = new Set(fr.refined);
      const goalPath = new Set(); if (fr.goal !== undefined) { let k = fr.goal; const byId = {}; fr.nodes.forEach(n => byId[n.id] = n); while (k !== null && k !== undefined) { goalPath.add(k); k = byId[k].p; } }
      V.tree(box1, fr.nodes, { label: n => n.s + n.g, state: n => goalPath.has(n.id) ? "path" : n.id === fr.cur ? "cur" : ref.has(n.id) ? "closed" : openS.has(n.id) ? "open" : "none" });
      const counts = {}; fr.nodes.forEach(n => counts[n.s] = (counts[n.s] || 0) + 1);
      side.innerHTML = `<div class="lbl">The graph (edge costs)</div><div class="gbox"></div><div class="lbl">Occurrences so far</div>` + V.table(Object.keys(counts), [Object.values(counts)]) + `<div class="lbl">Legend</div><div class="small">pill label = state + g · yellow = on OPEN · green = refined · red = the returned path</div>`;
      V.graph(side.querySelector(".gbox"), null, p.g, { open: [], closed: [], par: {}, path: [] }, { h: false, fade: false, parents: false });
    },
    formulas: [{ tex: "refine the open path P with the smallest g(P); &nbsp; stop when that path ends in G", symbols: [["g(P)", "sum of edge costs along P"]] }],
    reference: {
      summary: "B&amp;B is uniform-cost search over partial paths. It is complete and optimal whenever every edge cost is at least some ε > 0 and the branching is finite. Its weakness is that it has no sense of direction: it expands everything cheaper than C*, in every direction.",
      steps: ["Put the path (S) with g = 0 on OPEN.", "Remove the cheapest path from OPEN (ties alphabetical). If it ends in G, return it.", "Otherwise create one child path for each neighbour not already on the path, with g + k(last, neighbour), and put them on OPEN.", "Repeat."],
      worked: [{ title: "graph T (the Week 5 notes example)", body: `<p>Edges: S–A 1, S–B 4, A–B 2, A–G 6, B–G 1. Refine S0 → children A1, B4. Refine A1 → B3 (via A), G7. Refine B3 → G4 (A is already on that path). Now OPEN holds B4, G4, G7. B4 and G4 tie at 4, and B comes first alphabetically: refine B4 → A6, G5. Pick G4: <b>stop, cost 4</b>, path S-A-B-G.</p><p>Final tree: S 1, A 2, B 2, G 3 (G4, G5 and G7 were all generated). Step through it above with "small graph T".</p>` },
        { title: "graph G1", body: `<p>Same procedure on the 6-node graph G1 gives the optimal cost <b>8</b> (S-B-D-G) and final counts S 1, A 3, B 3, C 4, D 4, G 7. Count G carefully: every generated goal leaf counts, picked or not.</p>` }],
      pitfalls: ["Stopping when G is <b>generated</b>. You stop only when a path ending in G is <b>picked</b>, because a cheaper path to G may still be on OPEN.",
        "Forgetting nodes that were generated but never refined when you count.", "Using a CLOSED list in a tree-count question: that changes the counts.", "Ignoring the tie-break rule: it changes which node is refined next, and sometimes the counts."],
      variants: [["Cost of the path found by B&amp;B", "= C*. Just run Dijkstra from S."], ["Counts of each state in the final B&amp;B tree (2026 T2)", "Run the tree version exactly, as above."],
        ["Mid-flight tree given: complete it", "Continue from the given OPEN. Do not restart. The g values in the figure tell you the edge costs."],
        ["New: how many nodes does B&amp;B refine before stopping?", "Count the picks, including the final goal pick if the question counts it."],
        ["New: does B&amp;B terminate on an infinite graph?", "Only if finitely many partial paths are cheaper than C*. See lesson 5.8."]],
      complexity: "<p>Time and space are exponential in the depth of the cheapest solution in the worst case: every path cheaper than C* is generated.</p>",
      selftest: [["Why can a state appear several times in the B&amp;B tree?", "Each node is a <i>path</i>. Different loop-free paths to the same state are different nodes."],
        ["Why is the first picked goal optimal?", "Every path still on OPEN costs at least as much as the picked one, and extending a path can only add cost."]],
      related: ["w5-dijkstra", "w5-astar", "bank-all"]
    }
  });

  App.register({
    id: "w5-dijkstra", num: "5.3", category: "w5", order: 3, title: "Dijkstra = B&B with a CLOSED list",
    tagline: "Expand each state once, at its cheapest g. Use it to get C* quickly and to compute h* backwards from G.",
    tags: ["dijkstra", "uniform cost", "h*"],
    intuition: `<p>The B&amp;B tree wastes work: once you have refined state B at its cheapest cost, any later path that reaches B again costs more, so expanding it again cannot help. Dijkstra keeps a <b>CLOSED</b> set and expands each state once, in order of g.</p>
      <p>Two exam uses: (1) "what is the cost found by B&amp;B?" is just Dijkstra's g(G); (2) to check admissibility you need h*(n) for every n, and that is Dijkstra run <b>backwards from G</b>.</p>`,
    controls: [{ key: "g", label: "Graph", value: "G1", options: [["G1", "G1"], ["M", "City map"]] }],
    frames: p => LAB.dijkstra[p.g].frames,
    render: (stage, fr, i, all, p, side) => V.graph(stage, side, p.g, fr, { hzero: true, fname: "g" }),
    formulas: [{ tex: "g(m) ← min( g(m), g(n) + k(n,m) )", symbols: [["n", "node just picked"], ["m", "its neighbour"]] }],
    reference: {
      summary: "Dijkstra is A* with h = 0. It is optimal, but it spreads out evenly in every direction like a ripple.",
      steps: ["g(S) = 0, OPEN = {S}.", "Pick the OPEN node with the smallest g, and move it to CLOSED.", "For each neighbour m not in CLOSED: if new, or if g(n) + k(n,m) is smaller than its g, set g and parent.", "Stop when G is picked (or, for h*, when everything has been picked)."],
      worked: [{ title: "h* by backward Dijkstra on the city map", body: `<p>Start at G with 0: E 20, F 28; then D 41 (via E), C 46 (via E), A 61 (via D), B 70 (via C: 24 + 46), S 83 (via A). So h* = S83 A61 B70 C46 D41 E20 F28 G0. Comparing with h = S80 A60 B60 C40 D40 E20 F20 G0, h ≤ h* everywhere, so h is admissible.</p>` }],
      pitfalls: ["Computing h* along one guessed path instead of running Dijkstra: B's best route is through C (70), not through F (73)."],
      variants: [["B&amp;B path cost", "Run Dijkstra from S."], ["Is h admissible?", "Run Dijkstra from G for h*, then compare node by node."]],
      related: ["w5-bnb", "w5-admissible"]
    }
  });

  App.register({
    id: "w5-astar", num: "5.4", category: "w5", order: 4, title: "A*: f = g + h and its three cases",
    tagline: "Pick the node with the smallest f. When a neighbour is seen again, keep the cheaper g and fix parents, even inside CLOSED.",
    tags: ["a*", "astar", "open closed", "propagate", "parent"],
    intuition: `<p>A* is Dijkstra with a compass. It ranks OPEN by f(n) = g(n) + h(n): the cost paid so far plus an estimate of what is left. Nodes that are cheap so far <i>and</i> point towards the goal come out first.</p>
      <p>The bookkeeping the exam tests is what happens when a neighbour has been seen before. A* does not ignore it. It compares the new g with the old one and keeps the smaller, so parents can change. That is how "parent assigned by A*" questions can surprise you.</p>`,
    lesson: [["The three cases when node n is picked and neighbour m is generated", `<table class="t"><tr><th>Case</th><th>Condition</th><th>Action</th></tr>
      <tr><td>1. new</td><td>m is in neither OPEN nor CLOSED</td><td>g(m) = g(n) + k(n,m); parent(m) = n; add to OPEN</td></tr>
      <tr><td>2. on OPEN</td><td>new g is smaller than g(m)</td><td>lower g(m), set parent(m) = n (f drops, so m may jump the queue)</td></tr>
      <tr><td>3. on CLOSED</td><td>new g is smaller than g(m)</td><td>lower g(m), set parent(m) = n, and <b>propagate</b> the improvement to m's descendants (or simply re-open m)</td></tr></table>
      <div class="warn"><b class="h">2026 T1 true/false</b>"A* drops neighbours already present in OPEN or CLOSED" is <b>False</b>: cases 2 and 3 exist precisely to catch cheaper paths.</div>`],
      ["Exam routine for a map question (3–4 minutes)", `<ol class="steps"><li>Write h next to every node (Manhattan = |Δx| + |Δy| tiles, unless h is given).</li><li>Keep a table: pick # · node · g · h · f · parent. Write OPEN after each pick, sorted by f, with ties alphabetical.</li><li>The "2nd to 4th refined" are picks 2, 3, 4 (S is pick 1). Copy their f and their parent <i>at the time they were picked</i>.</li><li>Stop when G is picked. Follow parents back for the path.</li><li>Cross-check the cost with B&amp;B/Dijkstra. If A* is more expensive, h was not admissible.</li></ol>`]],
    playerTitle: "A* trace with the OPEN list",
    controls: [{ key: "g", label: "Graph", value: "G1", options: [["G1", "G1 (basic)"], ["G2", "G2 (case 3: CLOSED node improved)"], ["M", "City map"]] }],
    frames: p => LAB.astar[p.g].frames,
    render: (stage, fr, i, all, p, side) => V.graph(stage, side, p.g, fr),
    formulas: [{ tex: "f(n) = g(n) + h(n)", symbols: [["g(n)", "best known cost S→n"], ["h(n)", "estimate n→G"]] }],
    reference: {
      summary: "A* is complete on finite graphs (and on infinite ones with edge costs ≥ ε > 0 and finite branching). It is optimal when h is admissible. With a monotone h it never needs case 3.",
      steps: ["OPEN = {S} with g = 0, f = h(S). CLOSED = {}.", "Pick n with the smallest f (ties alphabetical). If n = G, stop and return the path.", "Move n to CLOSED. For each neighbour m apply case 1, 2 or 3.", "Repeat."],
      worked: [{ title: "G1 (h: S7 A5 B5 C3 D3 G0)", body: `<table class="t"><tr><th>Pick</th><th>node (g, f)</th><th>new / updated</th><th>OPEN after</th></tr>
          <tr><td>1</td><td>S (0, 7)</td><td>A (2, 7), B (3, 8)</td><td>A7, B8</td></tr>
          <tr><td>2</td><td>A (2, 7)</td><td>C (5, 8); B via A costs 4 &gt; 3, no change</td><td>B8, C8</td></tr>
          <tr><td>3</td><td>B (3, 8)</td><td>D (5, 8)</td><td>C8, D8</td></tr>
          <tr><td>4</td><td>C (5, 8)</td><td>G (9, 9); D via C costs 7 &gt; 5</td><td>D8, G9</td></tr>
          <tr><td>5</td><td>D (5, 8)</td><td>G via D = 8 &lt; 9: <b>case 2</b>, G re-parented to D</td><td>G8</td></tr>
          <tr><td>6</td><td>G (8, 8)</td><td>goal picked</td><td>path S-B-D-G, cost 8</td></tr></table>
          <p>Note that G's parent changed from C to D: the "parent" questions test exactly this.</p>` },
        { title: "G2: why case 3 exists", body: `<p>G2: S–A 1, S–B 4, A–B 1, B–C 1, C–G 5; h S5 A6 B0 C1. This h is admissible but not monotone. B (f = 4 + 0) is picked before A (f = 1 + 6), so B is closed with g = 4. Later A is picked and finds B at g = 2: B is in CLOSED, so <b>case 3</b> fixes B and C beneath it. Final path S-A-B-C-G, cost 8. Step through "G2" above.</p>` }],
      pitfalls: ["Stopping when G is first generated.", "Writing the f a node had when it was first generated, after case 2 has lowered it.", "Breaking ties by insertion order instead of alphabetically (read the tie-breaker line).", "Forgetting that S is pick 1, so the 2nd–4th refined are picks 2–4."],
      variants: [["2nd–4th nodes refined, their f-values, their parents (asked in every paper 2024 T1 – 2026 T1)", "Run the table above. Parents are the ones current when the node is picked."],
        ["Final path found by A*", "Follow parent pointers from G at the moment G is picked."],
        ["True/False: A* drops neighbours already in OPEN or CLOSED", "False."],
        ["New: which node's parent changes during the run?", "Look for case 2 or case 3 events in your table."],
        ["New: how many nodes are in CLOSED when A* stops?", "The number of picks before the goal (some counts include G)."],
        ["New: give an h for which A* expands exactly the optimal path", "h = h* (perfect heuristic)."]],
      complexity: "<p>Worst case exponential. With a perfect heuristic A* expands only nodes on an optimal path; with h = 0 it is Dijkstra.</p>",
      selftest: [["A neighbour is on OPEN with g = 9 and you reach it with g = 7. What do you do?", "Case 2: set g = 7, change its parent to the current node, recompute f."],
        ["Can f of a node go down during the run?", "Yes: when case 2 or 3 lowers its g."],
        ["When does A* need case 3?", "Only when h is not monotone. With a monotone h, a node is always closed with its optimal g."]],
      related: ["w5-admissible", "w5-wastar", "w6-monotone"]
    }
  });

  App.register({
    id: "w5-admissible", num: "5.5", category: "w5", order: 5, title: "Admissibility: why A* is optimal, and when it is not",
    tagline: "If h never overestimates, A* cannot pick the goal through a bad path. One overestimate is enough to break that.",
    tags: ["admissible", "proof", "overestimate", "heuristic combinations"],
    intuition: `<p>An <b>admissible</b> heuristic is an optimist: it never says the goal is further than it really is, h(n) ≤ h*(n). Then f of any node on the optimal path is at most C*. So while the optimal path is still unfinished, some node on it sits in OPEN with f ≤ C*, and A* will pick that node before it ever picks the goal through a path costing more than C*.</p>
      <p>Break it with one overestimate: if h says a node on the optimal path is far away, that node waits in OPEN while the goal gets picked via a worse route. Switch the control below to "h(D) = 5".</p>`,
    lesson: [["The proof in five lines (you may be asked to write it)", `<ol class="steps"><li>Assume finite branching, every edge ≥ ε > 0, and h(n) ≤ h*(n) for all n.</li><li>Before termination, some node n′ on an optimal path is in OPEN with g(n′) = g*(n′) (S is, at the start; induction).</li><li>Then f(n′) = g*(n′) + h(n′) ≤ g*(n′) + h*(n′) = C*.</li><li>If A* picked G with g(G) &gt; C*, then f(G) = g(G) &gt; C* ≥ f(n′), so n′ would have been picked first. Contradiction.</li><li>Termination: only finitely many paths cost ≤ C* (because edges ≥ ε), so A* cannot run forever. Hence A* returns an optimal path.</li></ol>`],
      ["Checking admissibility fast", `<ol class="steps"><li>Compute h* for each node by backward Dijkstra from G.</li><li>Compare h(n) with h*(n) for every n. One h &gt; h* means "No".</li><li>Look at G's neighbours first: if h(n) &gt; k(n, G) on a direct edge and nothing is cheaper, you are done.</li><li>On grid maps with Manhattan h, an edge costing less than the number of tiles it crosses usually breaks admissibility.</li></ol>`],
      ["Combining heuristics (2025 T3)", `<table class="t"><tr><th>Combination of admissible h, k</th><th>Admissible?</th><th>Reason</th></tr><tr><td>max(h, k)</td><td>yes</td><td>both are ≤ h*</td></tr><tr><td>min(h, k)</td><td>yes</td><td>≤ either</td></tr><tr><td>(h + k)/2</td><td>yes</td><td>average of two lower bounds</td></tr><tr><td>h + k</td><td>no</td><td>can reach 2h*</td></tr><tr><td>w·h, w &gt; 1</td><td>no in general</td><td>this is what WA* does</td></tr></table>
       <div class="note"><b class="h">More informed</b>If h₂(n) ≥ h₁(n) for all n and both are admissible, A* with h₂ expands a subset of the nodes it expands with h₁ (8-puzzle: Manhattan dominates misplaced tiles).</div>`]],
    playerTitle: "Admissible h versus one overestimate on G1",
    controls: [{ key: "h", label: "Heuristic", value: "good", options: [["good", "admissible (h(D) = 3)"], ["bad", "h(D) = 5 > h*(D) = 3"]] }],
    frames: p => LAB.inadm[p.h].frames,
    render: (stage, fr, i, all, p, side) => V.graph(stage, side, p.h === "good" ? "G1" : "G1bad", fr),
    formulas: [{ tex: "h(n) ≤ h*(n) for all n &nbsp;⟹&nbsp; A* returns a path of cost C*" }],
    reference: {
      summary: "Admissibility is a global property (compare h with h* everywhere). It is sufficient but not necessary for A* to find the optimal path: in 2026 T2, h(D) = 5 > h*(D) = 3 and A* still returned the optimal path. An inadmissible h <i>may</i> fail; it does not have to.",
      worked: [{ title: "the failure on G1", body: `<p>With h(D) = 5, D's f becomes 3 + 2 + 5 = 10 instead of 8. A* picks S, A, B, C and finds G via C with g = 9, f = 9. D (f = 10) is still waiting, so G (9) is picked first: path S-A-C-G, cost <b>9</b> instead of 8.</p>` }],
      pitfalls: ["Concluding 'not admissible ⇒ A* must give a wrong path'. It might still be optimal.", "Checking h ≤ edge cost instead of h ≤ h* (the full remaining path)."],
      variants: [["Is the heuristic admissible in the given map? (every map paper)", "Backward Dijkstra for h*, compare all nodes."],
        ["Given an inadmissible h, is the A* path optimal?", "Run it and compare with C*."],
        ["Which combinations of admissible heuristics are admissible? (2025 T3)", "max, min, average: yes; sum: no."],
        ["Range of h(x) that keeps h admissible (Week 6 style)", "0 ≤ h(x) ≤ h*(x)."],
        ["Write the optimality proof / why is the ε condition needed", "See the five lines. Without ε, infinitely many paths can cost less than C* (lesson 5.8)."]],
      selftest: [["h = 0 everywhere: admissible? What does A* become?", "Yes; Dijkstra / B&amp;B."], ["h = h*: what happens?", "A* walks straight along an optimal path."],
        ["Is Euclidean distance admissible on a road map where roads are at least as long as the straight line?", "Yes."]],
      related: ["w5-astar", "w6-monotone", "w5-infinite"]
    }
  });

  App.register({
    id: "w5-wastar", num: "5.6", category: "w5", order: 6, title: "Weighted A*: trading optimality for speed",
    tagline: "f = g + w·h with w > 1 trusts the heuristic more. Fewer nodes, but the cost is only guaranteed to be within w × C*.",
    tags: ["weighted a*", "wa*", "bound"],
    intuition: `<p>w is a dial between Dijkstra (w = 0), A* (w = 1) and Best-First (w → ∞). Turning it up makes the search greedier: it rushes towards the goal and settles for a slightly dearer path. On the city map, w = 2 already switches from the optimal S-A-D-E-G (83) to S-B-F-G (94).</p>`,
    controls: [{ key: "w", label: "Weight w", value: "2", options: [["1", "w = 1 (A*)"], ["2", "w = 2"], ["3", "w = 3"], ["inf", "w → ∞ (Best-First)"]] }],
    frames: p => LAB.wastar[p.w].frames,
    render: (stage, fr, i, all, p, side) => V.graph(stage, side, "M", fr, { fname: p.w === "inf" ? "h" : "g+w·h" }),
    formulas: [{ tex: "f<sub>w</sub>(n) = g(n) + w·h(n), &nbsp;&nbsp; cost(WA*) ≤ w · C* if h is admissible" }],
    reference: {
      summary: "WA* with w = 2 on the map: S (160) → B (141) → F (106) → G (94). The path costs 94 ≤ 2 × 83, so the bound holds. It picks 4 nodes, against 6 for A*.",
      why: `<p><b>Why the bound holds.</b> w·h ≤ w·h*, so g + w·h ≤ w(g + h*) for w ≥ 1. Every node on the optimal path therefore has f<sub>w</sub> ≤ w·C*, and the goal cannot be picked at a cost above w·C*.</p>`,
      pitfalls: ["Forgetting to multiply h at <b>every</b> node, S included.", "Thinking WA* is never optimal: it can be (here w = 1 is A*).", "Thinking the bound is w + C*: it is multiplicative."],
      variants: [["For w = 2 (or 3), the path found by WA* (every map paper)", "Re-run A* with f = g + w·h."], ["Does WA* (w = 3) find the goal in this infinite space? (2025 T2)", "Compare f of the infinite chain with f(G); the weight can let G jump the queue."],
        ["Is the WA* path within the bound?", "Check cost ≤ w × C*."], ["New: smallest w for which the path changes", "Find where g + w·h of the competing first moves cross."]],
      related: ["w5-astar", "w5-infinite"]
    }
  });

  App.register({
    id: "w5-tsp", num: "5.7", category: "w5", order: 7, title: "TSP Branch & Bound: search in solution space",
    tagline: "A node is a set of tours. Branch on the cheapest undecided edge, include or exclude it, infer what is forced, and bound with ½ Σ two cheapest edges.",
    tags: ["tsp", "lower bound", "inference", "segments", "tours"],
    intuition: `<p>Here the search does not walk along roads. Each node of the tree stands for a <b>set of complete tours</b> described by constraints: S<sub>0</sub> = all tours, "AD" = tours using the edge A–D, "~AD" = tours avoiding it. Refining a node splits its set in two.</p>
      <p>The bound: every city has exactly two tour edges, so a tour's cost = ½ Σ over cities of (its two edges) ≥ ½ Σ (the two <b>cheapest allowed</b> edges at each city). That never overestimates, so the first node that is a single tour and is cheapest on OPEN is optimal.</p>`,
    lesson: [["Inference rules: apply them until nothing changes", `<table class="t"><tr><th>Rule</th><th>When</th><th>Then</th></tr><tr><td>R1 degree full</td><td>a city already has 2 included edges</td><td>exclude all its other edges</td></tr><tr><td>R2 forced</td><td>a city has only 2 edges that are not excluded</td><td>include both</td></tr><tr><td>R3 no early cycle</td><td>an undecided edge would close a cycle of fewer than N cities</td><td>exclude it</td></tr><tr><td>Dead node</td><td>a city with &gt; 2 included or &lt; 2 allowed, or a short cycle</td><td>0 tours</td></tr></table>
      <div class="note"><b class="h">2026 T2</b>Inference only makes the tree smaller. TSP B&amp;B returns the optimal tour <b>even if inference is disabled</b>.</div>`],
      ["Counting tours in a node", `<ol class="steps"><li>Infer everything first.</li><li>Draw the included segments as chains.</li><li>Count the ways to join the chain ends and the free cities into one cycle without using excluded edges. A Hamiltonian cycle on N cities has (N − 1)!/2 forms in total.</li><li>Check: if the inferred included edges already number N and form a single cycle, the answer is 1.</li></ol>`]],
    playerTitle: "5-city TSP Branch & Bound (the Week 5 notes example)",
    frames: () => LAB.tsp.frames,
    render(stage, fr, i, all, p, side) {
      const tour = new Set(); if (fr.final) { let k = fr.cur; const by = {}; fr.nodes.forEach(n => by[n.id] = n); while (k !== null && k !== undefined) { tour.add(k); k = by[k].p; } }
      V.tree(stage, fr.nodes, { label: n => (n.label === "S0" ? "S0" : n.label) + (n.lb !== null && n.lb !== undefined ? " " + n.lb : " ✗"), state: n => tour.has(n.id) ? "path" : n.id === fr.cur ? "cur" : "open", dx: 110 });
      const cur = fr.nodes.find(n => n.id === fr.cur), M = LAB.tsp.matrix, C = "ABCDE";
      let h = `<div class="lbl">Distance matrix</div>` + V.table([""].concat([...C]), M.map((r, i) => [C[i]].concat(r.map(x => x || "–"))));
      if (cur) h += `<div class="lbl">Node ${cur.label}: constraints</div><div class="mono">in: ${cur.inc.join(", ") || "—"}<br>out: ${cur.exc.join(", ") || "—"}</div>` + (cur.parts ? `<div class="lbl">Two cheapest allowed edges per city</div>` + V.table(["city", "edges", "sum"], cur.parts.map(([c, t]) => [c, t.join(" + "), t[0] + t[1]])) + `<div class="small">LB = ½ × ${cur.parts.reduce((s, [c, t]) => s + t[0] + t[1], 0)} = <b>${cur.lb}</b></div>` : "");
      side.innerHTML = h;
    },
    formulas: [{ tex: "LB(node) = ½ · Σ<sub>cities c</sub> ( two cheapest edges at c allowed by the node )", symbols: [["½", "each edge is counted at both of its ends"]] }],
    reference: {
      summary: "Root LB 17.5. The tree refines AD, AB, BE, BE, AC, BC and finds tour A-C-B-E-D-A = 19. The tour is optimal because every other open node has LB ≥ 19.",
      steps: ["Sort all edges by cost (ties alphabetical).", "Root S0: LB = ½ Σ two cheapest per city.", "Refine the open node with the smallest LB: take its cheapest undecided edge XY and create (…, XY) and (…, ~XY).", "In each child, infer (R1–R3), drop dead children, compute LB.", "Stop when the cheapest open node is a single complete tour."],
      worked: [{ title: "counting tours (2026 T2 style): node (S0, ~AB, ~AC, BE, ~DB, ~DA) on 6 cities", body: `<ol class="steps"><li>A: AB, AC, AD excluded (AD = DA). Only AE and AF remain → include both (R2).</li><li>E now has AE and BE → full → exclude CE, DE, EF (R1).</li><li>D: DA, DB, DE excluded → only DC and DF remain → include both (R2).</li><li>F now has AF and DF → full → exclude BF, CF (R1).</li><li>B has BE; its only remaining edge is BC → include it (R2). C now has BC and CD.</li><li>All 6 edges are fixed: A-E-B-C-D-F-A. <b>1 tour</b> (the official answer).</li></ol>` },
        { title: "relaxed tree size (2026 T2)", body: `<p>Branching on every edge without any pruning gives one level per edge: N(N − 1)/2 levels and 2<sup>N(N−1)/2</sup> leaves = O(2<sup>N²</sup>). Keeping only leaves that are valid tours leaves (N − 1)!/2 = O(N!).</p>` }],
      pitfalls: ["Forgetting the ½.", "Not using included edges first when they are not among the two cheapest.", "Counting tours before inferring.", "Picking the next segment from the full sorted list instead of the next <b>undecided</b> one."],
      variants: [["Lower bound of S0 (every TSP passage)", "½ Σ two cheapest per city."], ["First segment XY chosen to refine S0", "The cheapest edge overall."], ["LB of (S0, ~XY) (2026 T1)", "Recompute without XY at both of its cities."],
        ["Number of permanently included / excluded segments in a node", "Given + inferred, counted separately."], ["Number of tours in a node", "Infer, then count completions."], ["Cost of a node", "LB after inference (exact cost if a single tour)."],
        ["Is B&amp;B optimal without inference? (2026 T2)", "Yes."], ["Order of the relaxed tree / pruned leaves", "O(2^(N²)) and O(N!)."], ["New: can excluding an edge lower the LB?", "No: constraints only raise it."]],
      complexity: "<p>(N − 1)!/2 tours in total; B&amp;B is exponential in the worst case but prunes heavily in practice.</p>",
      selftest: [["Why ½?", "Each edge has two ends and is counted once at each."], ["A node includes AB, BC and CA on 5 cities. How many tours?", "0: a 3-cycle is a premature sub-tour."]],
      related: ["w5-bnb", "bank-all"]
    }
  });

  /* ---------- infinite spaces ---------- */
  const INF = [
    { a: "setup", note: "The 2025 T2 trap. From S, an infinite chain A1, A2, A3, … has edge costs 1/2, 1/4, 1/8, …, so g(Ak) = 1 − 2<sup>−k</sup> &lt; 1 for every k. The goal G is one edge of cost 3 away. h = 1 on the chain and h(G) = 0. Branching is finite, but the space is infinite." },
    { a: "bfs", note: "<b>BFS</b> expands S and generates G at depth 1 (goal test on generation). <b>Found.</b> Finite branching means every finite depth is reached." },
    { a: "best", note: "<b>Best-First</b> ranks by h: h(G) = 0 beats h(Ak) = 1. G is picked right after S. <b>Found.</b>" },
    { a: "bnb", note: "<b>B&amp;B</b> ranks by g: every Ak has g &lt; 1 &lt; 3 = g(G). There are infinitely many of them, so G is never picked. <b>Not found.</b> The ε &gt; 0 condition fails: costs shrink to 0." },
    { a: "astar", note: "<b>A*</b>: f(Ak) = g + 1 &lt; 2 &lt; 3 = f(G). Same trap. <b>Not found</b>, even though h is admissible: optimality guarantees mean nothing if the search never ends." },
    { a: "wa", note: "<b>WA* (w = 3)</b>: f(Ak) = g + 3 &gt; 3 = f(G), so G is picked after S. <b>Found.</b> The weight changed the order." },
    { a: "adm", note: "<b>Admissible?</b> h*(Ak) ≥ 3 (you must come back past S), h*(S) = 3, and h ≤ 1 on the chain: yes. In 2025 T3 the twist was the opposite: h(S) = 4 &gt; h*(S) = 1.75, so not admissible." }];
  App.register({
    id: "w5-infinite", num: "5.8", category: "w5", order: 8, title: "Infinite state spaces: who terminates?",
    tagline: "Completeness questions: does the algorithm ever pick the goal when an infinite chain of attractive nodes exists?",
    tags: ["infinite", "zeno", "completeness", "termination"],
    intuition: `<p>Each algorithm has its own priority (depth, h, g, g + h, g + w·h). An algorithm loses the goal if an <b>infinite</b> set of nodes always beats the goal in its own priority. So for each algorithm, compute the priority of the chain nodes and compare it with the priority of the goal path. Nothing else is needed.</p>`,
    frames: () => INF,
    render(stage, fr) {
      const n = { S: { x: 60, y: 120, label: "S", tone: "blue" }, A1: { x: 180, y: 50, label: "A1  g=.5", tone: "yellow" }, A2: { x: 320, y: 50, label: "A2  g=.75", tone: "yellow" }, A3: { x: 460, y: 50, label: "A3  g=.875", tone: "yellow" }, D: { x: 590, y: 50, label: "…  g→1", tone: "grey" }, G: { x: 320, y: 190, label: "G  g=3, h=0", tone: "green" } };
      const lose = ["bnb", "astar"].includes(fr.a), win = ["bfs", "best", "wa"].includes(fr.a);
      if (lose) { n.A1.active = n.A2.active = n.A3.active = true; n.A1.tone = n.A2.tone = n.A3.tone = "red"; }
      if (win) { n.G.active = true; }
      V.dag(stage, { w: 660, h: 230, nodes: n, edges: [{ from: "S", to: "A1", label: "1/2", tone: lose ? "red" : "grey", flow: lose }, { from: "A1", to: "A2", label: "1/4", tone: lose ? "red" : "grey", flow: lose }, { from: "A2", to: "A3", label: "1/8", tone: lose ? "red" : "grey", flow: lose }, { from: "A3", to: "D", label: "…" }, { from: "S", to: "G", label: "3", tone: win ? "green" : "grey", flow: win }] });
    },
    side: false,
    reference: {
      summary: "Priority comparison decides everything. B&amp;B and A* need every edge cost ≥ ε > 0 (or finitely many paths cheaper than C*); BFS needs the goal at finite depth with finite branching; DFS and Best-First can dive into the infinite chain if it looks better.",
      compare: `<table class="t"><tr><th>Algorithm</th><th>Priority of chain node Ak</th><th>Priority of G</th><th>2025 T2</th><th>2025 T3</th></tr>
        <tr><td>BFS</td><td>depth k</td><td>depth 1</td><td>Yes</td><td>–</td></tr><tr><td>DFS</td><td>dives first child first</td><td>–</td><td>–</td><td>No (A1 first, infinite chain)</td></tr>
        <tr><td>Best-First</td><td>h = 1</td><td>h(G) = 0 (T2); h(B) = 3 blocks G (T3)</td><td>Yes</td><td>No</td></tr>
        <tr><td>B&amp;B</td><td>g &lt; 1 (T2), g → 2 (T3)</td><td>3 (T2), 1.75 (T3)</td><td>No</td><td>Yes (only finitely many Ak with g ≤ 1.75)</td></tr>
        <tr><td>A*</td><td>g + h</td><td>f(G) or f(B)</td><td>No</td><td>No</td></tr><tr><td>WA*</td><td>g + w·h</td><td>…</td><td>Yes (w = 3)</td><td>No (w = 2)</td></tr></table>`,
      variants: [["Does BFS / DFS / Best-First / B&amp;B / A* / WA* find the goal? (2025 T2, T3)", "Compute each priority for the chain and for the goal path."], ["Is h admissible here?", "Compute h* including the infinite chain (it never reaches G more cheaply)."],
        ["New: change a cost so that B&amp;B succeeds", "Make g(G) smaller than the limit of the chain's g (here 1), e.g. an edge S–G of cost 0.9. Then only finitely many chain nodes are cheaper than G, so B&amp;B picks G after them (this is what happened in 2025 T3)."]],
      related: ["w5-admissible", "w5-wastar", "w5-bnb"]
    }
  });
})();
