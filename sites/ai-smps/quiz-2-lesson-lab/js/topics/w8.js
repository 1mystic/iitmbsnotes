/* Week 8 · Automated planning */
(function () {
  const world = (s, w, x, y, title) => V.blocks(s, w, x, y, { title });
  const SUS_GOAL = { towers: [["C", "B", "A"]], held: null };

  /* ---------------- STRIPS / FSSP / BSSP ---------------- */
  const S = () => LAB.strips;
  function stripsFrames() {
    const st = S();
    return [
      { k: "ops", note: "STRIPS describes an action by three lists: <b>preconditions</b> (must hold before), the <b>add</b> list and the <b>delete</b> list. A state is a set of true facts; everything not listed is false (closed world)." },
      { k: "start", note: "Sussman start state: C on A, A and B on the table, arm empty. Facts: on(C,A), onTable(A), onTable(B), clear(C), clear(B), AE. Goal: on(A,B) ∧ on(B,C)." },
      { k: "app", note: `<b>Forward State Space Planning (FSSP)</b> applies <b>applicable</b> actions: all preconditions true now. Here: ${st.applicable.join(", ")}.` },
      { k: "after", a: st.applicable[0], note: `Progress: apply ${st.applicable[0]}: remove its delete list, add its add list. The arm now holds a block.` },
      { k: "after", a: st.applicable[1], note: `The other branch: apply ${st.applicable[1]}. FSSP is a search over states like this; with BFS it is complete and finds an optimal plan.` },
      { k: "rel", note: `<b>Backward State Space Planning (BSSP)</b> starts from the goal and uses <b>relevant</b> actions: they add a goal fact and delete none. Here: ${st.relevant.join(", ")}.` },
      { k: "regress", note: "Regress the goal through Stack(A,B): G′ = (G − add) ∪ pre = {on(B,C), holding(A), clear(B)}. Regression can produce impossible sets (e.g. holding(A) ∧ AE), which must be pruned: this is BSSP's weak point." },
      { k: "opt", note: `Optimal plan (BFS over states): ${st.optimal.join(", ")}: <b>${st.optimal.length} actions</b>.` }];
  }
  App.register({
    id: "w8-strips", num: "8.1", category: "w8", order: 1, title: "STRIPS, applicable vs relevant, FSSP and BSSP",
    tagline: "States are sets of facts; actions have pre, add and delete lists. Forward search uses applicable actions, backward search uses relevant ones.",
    tags: ["strips", "pddl", "applicable", "relevant", "fssp", "bssp", "optimal plan"],
    intuition: `<p>Planning is state-space search where a state is a set of facts. Instead of hand-writing MoveGen, the domain is described by operators. In the one-arm blocks world there are four: <b>Pickup(x)</b>, <b>Putdown(x)</b>, <b>Unstack(x,y)</b>, <b>Stack(x,y)</b>. Every paper's planning passage starts with three warm-up questions: optimal plan length, applicable actions, relevant actions.</p>`,
    lesson: [["The four operators (learn this table cold)", `<table class="t"><tr><th>Action</th><th>Preconditions</th><th>Add</th><th>Delete</th></tr>
      <tr><td>Pickup(x)</td><td>AE, clear(x), onTable(x)</td><td>holding(x)</td><td>AE, onTable(x)</td></tr>
      <tr><td>Putdown(x)</td><td>holding(x)</td><td>AE, onTable(x)</td><td>holding(x)</td></tr>
      <tr><td>Unstack(x,y)</td><td>AE, clear(x), on(x,y)</td><td>holding(x), clear(y)</td><td>AE, on(x,y)</td></tr>
      <tr><td>Stack(x,y)</td><td>holding(x), clear(y)</td><td>AE, on(x,y)</td><td>holding(x), clear(y)</td></tr></table>
      <div class="note"><b class="h">Fast rules</b>Arm empty → applicable = Pickup of clear blocks on the table + Unstack of clear blocks sitting on something. Relevant to on(x,y) → Stack(x,y); to onTable(x) → Putdown(x); to clear(y) → Unstack(·,y); to holding(x) → Pickup(x) or Unstack(x,·).</div>`],
      ["Optimal plan length in 30 seconds", `<ol class="steps"><li>Mark each block as "in final place" or not (a block is in place only if everything under it is in place).</li><li>Every block not in place must be lifted and put down at least once: 2 actions per move.</li><li>Look for a block that must be moved to the table first because its destination is not ready (that costs an extra move).</li><li>Confirm with a short BFS in your head when the problem is small.</li></ol>`]],
    playerTitle: "Forward and backward on the Sussman anomaly",
    frames: stripsFrames,
    side: true,
    render(stage, fr, i, all, p, side) {
      const st = S(), s = V.svg(520, 220);
      if (fr.k === "ops") { V.text(s, 260, 100, "Pickup · Putdown · Unstack · Stack", { size: 18 }); V.text(s, 260, 130, "each = pre / add / delete lists", { size: 13, fill: "var(--mut)" }); }
      else if (fr.k === "after") { world(s, st.start, 30, 190, "before"); world(s, st.after[fr.a], 290, 190, "after " + fr.a); }
      else if (fr.k === "opt") { world(s, st.start, 30, 190, "start"); world(s, SUS_GOAL, 290, 190, "goal"); }
      else { world(s, st.start, 30, 190, "start"); world(s, SUS_GOAL, 290, 190, "goal"); }
      V.mount(stage, s);
      side.innerHTML = fr.k === "app" || fr.k === "after" ? `<div class="lbl">Applicable now</div><div class="mono">${st.applicable.join("<br>")}</div>` : fr.k === "rel" || fr.k === "regress" ? `<div class="lbl">Relevant to the goal</div><div class="mono">${st.relevant.join("<br>")}</div>` : fr.k === "opt" ? `<div class="lbl">Optimal plan</div><div class="mono">${st.optimal.map((a, i) => (i + 1) + ". " + a).join("<br>")}</div>` : "";
    },
    reference: {
      summary: "FSSP (progression) branches on applicable actions and is complete. BSSP (regression) branches on relevant actions, usually with a smaller branching factor, but it can create states that are impossible.",
      pitfalls: ["Calling Stack(x,y) applicable when the arm is empty (it needs holding(x)).", "Calling an action relevant when it adds one goal but deletes another.", "Forgetting Unstack when a block is on another block (Pickup needs onTable)."],
      variants: [["Length of the optimal plan (every planning paper)", "Count moves; 2 actions each."], ["Applicable actions in the start state (MSQ)", "Check every precondition."], ["Relevant actions for the goal (MSQ)", "Adds a goal, deletes none."],
        ["Can FSSP solve the Sussman anomaly? (2026 T2)", "Yes: it is a complete search over states, and BFS finds the optimal 6-action plan."], ["New: regress a goal set through an action", "(G − add) ∪ pre, provided the action deletes nothing in G."]],
      related: ["w8-gsp", "w8-sussman"]
    }
  });

  /* ---------------- GSP ---------------- */
  const gspCtl = { key: "pr", label: "Problem", value: "drill", options: [["drill", "4 blocks [on(A,D), on(C,B)]"], ["mockA", "tower A-B-C, [on(B,D), on(A,C)]"], ["mockB", "tower A-B-C, [on(A,C), on(B,D)]"]] };
  const goalWorld = { drill: { towers: [["D", "A"], ["B", "C"]] }, mockA: { towers: [["C", "A"], ["D", "B"]] }, mockB: { towers: [["C", "A"], ["D", "B"]] }, sus1: SUS_GOAL, sus2: SUS_GOAL };
  App.register({
    id: "w8-gsp", num: "8.2", category: "w8", order: 2, title: "Goal Stack Planning, step by step",
    tagline: "A stack of goals and actions. True goal on top: pop. False goal: replace it by an action and its preconditions. Action on top: execute.",
    tags: ["goal stack", "gsp", "compound", "first action", "first goal popped"],
    intuition: `<p>Goal Stack Planning (GSP) works the way you would by hand: take one goal, find an action that achieves it, then worry about that action's preconditions, then theirs, and so on. A <b>stack</b> keeps the pending work. The world is simulated as actions are executed, so "true" always means true in the <i>current</i> state.</p>`,
    lesson: [["The course conventions (they decide the MCQ answers)", `<ol class="steps"><li>Push the compound goal first, then its parts <b>left to right</b>, so the last goal in the list ends up on top and is worked first.</li><li>Top is a goal that is <b>true now</b> → pop it (that is "the first satisfied goal popped").</li><li>Top is a false goal → replace it by: the achieving action, then that action's preconditions as one compound goal, then each precondition. The preconditions are listed in the operator table's order (AE, clear, on/onTable/holding), pushed left to right, so the last one ends on top.</li><li>Top is an action → its preconditions now hold → <b>execute</b> it (update the world) and pop.</li><li>Top is a compound goal → if all parts hold, pop; otherwise push its parts again (this is how GSP repairs a goal it broke).</li></ol>
      <div class="warn"><b class="h">2026 T1 true/false</b>"If GSP breaks a previously completed subgoal it terminates with failure" is <b>False</b>. The compound re-check notices and re-achieves it.</div>`]],
    playerTitle: "GSP with the stack and the world side by side",
    controls: [gspCtl],
    frames: p => LAB.gsp[p.pr].frames,
    render: (stage, fr, i, all, p, side) => V.gsp(stage, side, fr, { goal: goalWorld[p.pr] }),
    reference: {
      summary: "4-block drill: GSP returns 12 actions (the optimal is 8). Tower problem: the goal list [on(B,D), on(A,C)] gives 8 actions, while [on(A,C), on(B,D)] gives the optimal 6. The order of the goals decides whether GSP clobbers its own work.",
      worked: [{ title: "reading the first moves (drill)", body: `<ol class="steps"><li>Stack (bottom → top): [∧ on(A,D) ∧ on(C,B)], on(A,D), on(C,B). Top on(C,B) is false.</li><li>Replace it: Stack(C,B), [∧ holding(C) ∧ clear(B)], holding(C), clear(B). clear(B) is true → popped: the <b>first satisfied goal popped</b> is clear(B).</li><li>holding(C) is false. C is on the table (under D), so the achiever is Pickup(C); push it with [∧ AE ∧ clear(C) ∧ onTable(C)], AE, clear(C), onTable(C).</li><li>onTable(C) true → pop. clear(C) false → Unstack(D,C) with its preconditions; on(D,C), clear(D), AE are all true → popped one by one.</li><li>The compound re-check passes, Unstack(D,C) is on top → <b>first action executed: Unstack(D,C)</b>. Now the arm holds D, so AE is false and GSP adds Putdown(D), and so on.</li><li>Later Stack(C,B) makes clear(B) false. Freeing A needs Unstack(B,A), which needs clear(B), so C comes off again. The compound goal is re-checked, found false, and pushed a <b>second</b> time. Total 12 actions against 8 optimal.</li></ol>` }],
      pitfalls: ["Pushing the goal list so that the first goal is on top (the course pushes left to right: the last goal is on top).", "Checking 'satisfied' against the start state instead of the current state.", "Forgetting that the compound goal is re-checked and can be pushed again."],
      variants: [["First three / four elements pushed onto the stack (MCQ)", "Compound goal, then the parts; the last part is on top. Then the first replacement: action, compound preconditions, preconditions."],
        ["First goal popped / first action popped", "Run the stack until the first pop of each kind."], ["Does GSP find an optimal plan? With the goals swapped?", "Run both orders and compare with the optimal length."],
        ["How many times is the compound goal pushed? (2026 T1)", "1 + the number of failed re-checks."], ["What is true about GSP? (2026 T2 MSQ)", "It can repeat actions and re-achieve broken goals; it is not guaranteed optimal; check each statement against a trace."], ["New: give a goal order for which GSP is optimal", "Order the goals so that no later goal undoes an earlier one (build towers bottom-up)."]],
      related: ["w8-sussman", "w8-strips"]
    }
  });

  App.register({
    id: "w8-sussman", num: "8.3", category: "w8", order: 3, title: "The Sussman anomaly: when goals interfere",
    tagline: "Neither goal order lets GSP solve the goals one at a time without undoing work. GSP still finds a plan, just not the optimal one.",
    tags: ["sussman", "non-serializable", "interleaving", "clobber"],
    intuition: `<p>Start: C on A; A and B on the table. Goal: A on B and B on C. If you first put A on B, you must then take A off again to put B on C. If you first put B on C, A is buried under C and B, so you must dismantle to reach it. The goals are <b>non-serializable</b>: an optimal plan must interleave work on both goals (Unstack(C,A), Putdown(C), Pickup(B), Stack(B,C), Pickup(A), Stack(A,B)).</p>`,
    controls: [{ key: "pr", label: "Goal list", value: "sus1", options: [["sus1", "[on(A,B), on(B,C)]"], ["sus2", "[on(B,C), on(A,B)]"]] }],
    frames: p => LAB.gsp[p.pr].frames,
    render: (stage, fr, i, all, p, side) => V.gsp(stage, side, fr, { goal: SUS_GOAL }),
    reference: {
      summary: "GSP with [on(A,B), on(B,C)] (so on(B,C) is worked first) returns 14 actions; with [on(B,C), on(A,B)] it returns 10. The optimal plan has 6. Both answers to 2026 T2 Q11 and Q12 are Yes: FSSP and GSP can both solve it; only an interleaving planner (FSSP with BFS, POP) is optimal.",
      variants: [["Can FSSP / GSP solve the Sussman anomaly?", "Both yes; GSP not optimally."], ["Why does linear (one-goal-at-a-time) planning fail to be optimal here?", "Achieving one goal undoes or blocks the other; the goals are non-serializable."], ["New: which planners give the optimal plan?", "FSSP with BFS, POP (plan-space), Graphplan."]],
      related: ["w8-gsp", "w8-pop"]
    }
  });

  /* ---------------- POP ---------------- */
  const P = (x, y, label, tone, sub) => ({ x, y, label, tone: tone || "blue", sub });
  const POPF = (() => {
    const base = { A0: P(380, 30, "A0 (start)", "teal"), Ainf: P(380, 330, "A∞ (goal)", "teal") };
    const f = [];
    const add = (nodes, edges, note) => f.push({ nodes, edges, note });
    add({ ...base }, [{ from: "A0", to: "Ainf", dash: true }], "Plan-space planning searches over <b>partial plans</b>, not states. The first plan has just two dummy steps: A0 (its effects = the start state) and A∞ (its preconditions = the goal), ordered A0 ≺ A∞. Open goals: on(A,B), on(B,C).");
    const n1 = { ...base, SAB: P(560, 260, "Stack(A,B)", "green") };
    add(n1, [{ from: "A0", to: "Ainf", dash: true }, { from: "SAB", to: "Ainf", tone: "green", label: "on(A,B)" }], "Add the step Stack(A,B) with a <b>causal link</b> Stack(A,B) —on(A,B)→ A∞. New open goals: its preconditions holding(A), clear(B).");
    const n2 = { ...n1, SBC: P(200, 260, "Stack(B,C)", "green") };
    const e2 = [{ from: "SAB", to: "Ainf", tone: "green", label: "on(A,B)" }, { from: "SBC", to: "Ainf", tone: "green", label: "on(B,C)" }];
    add(n2, e2, "Add Stack(B,C) for on(B,C) with a causal link to A∞. Open goals: holding(A), clear(B), holding(B), clear(C). Note that nothing orders the two Stack steps yet: least commitment.");
    const n3 = { ...n2, PA: P(560, 180, "Pickup(A)", "blue"), UCA: P(560, 100, "Unstack(C,A)", "blue"), PB: P(200, 180, "Pickup(B)", "blue") };
    const e3 = e2.concat([{ from: "PA", to: "SAB", label: "holding(A)", tone: "blue" }, { from: "UCA", to: "PA", label: "clear(A)", tone: "blue" }, { from: "PB", to: "SBC", label: "holding(B)", tone: "blue" }]);
    add(n3, e3, "Achieve holding(A) with Pickup(A), which needs clear(A): add Unstack(C,A). Achieve holding(B) with Pickup(B). clear(B), clear(C), on(C,A) and onTable facts come from A0 (links not drawn, to keep the picture readable).");
    const n4 = { ...n3, SBC: { ...n3.SBC, tone: "red", active: true } };
    add(n4, e3.concat([{ from: "SBC", to: "UCA", tone: "red", dash: true, label: "threat: deletes clear(C)", dx: 0, dy: -10 }]), "<b>Threat</b>: Stack(B,C) deletes clear(C), and clear(C) is needed by Unstack(C,A) (link A0 —clear(C)→ Unstack(C,A)). If Stack(B,C) happened in between, the link would break.");
    const e5 = e3.concat([{ from: "UCA", to: "SBC", tone: "violet", label: "order: before", dy: 14 }]);
    add(n3, e5, "Resolve it by ordering the threat outside the link: Unstack(C,A) ≺ Stack(B,C) (the threat goes after the consumer). The other option, before A0, is impossible.");
    const n6 = { ...n3, SAB: { ...n3.SAB, tone: "red", active: true } };
    add(n6, e5.concat([{ from: "SAB", to: "PB", tone: "red", dash: true, label: "threat: deletes clear(B)", dy: -8 }]), "Second threat: Stack(A,B) deletes clear(B), which Pickup(B) needs (link A0 —clear(B)→ Pickup(B)).");
    const e7 = e5.concat([{ from: "PB", to: "SAB", tone: "violet", label: "order: before", dy: 16 }]);
    const n7 = { ...n3, PC: P(380, 140, "Putdown(C)", "yellow") };
    add(n7, e7.concat([{ from: "UCA", to: "PC", tone: "yellow", label: "holding(C)" }, { from: "PC", to: "PB", tone: "yellow", label: "AE" }]), "Resolve with Pickup(B) ≺ Stack(A,B). The arm must also be empty for Pickup(B) after Unstack(C,A), so add Putdown(C) (it gives AE). Stack(B,C) gives AE to Pickup(A), so Stack(B,C) ≺ Pickup(A).");
    add(n7, e7, "No open goals and no unresolved threats: this partial plan is a <b>solution</b>. Any linear order consistent with ≺ works: Unstack(C,A), Putdown(C), Pickup(B), Stack(B,C), Pickup(A), Stack(A,B): 6 actions, optimal. Plan-space planning interleaved the two goals naturally.");
    return f;
  })();
  App.register({
    id: "w8-pop", num: "8.4", category: "w8", order: 4, title: "Plan-space planning (partial-order planning)",
    tagline: "Search over partial plans: add steps for open goals, protect causal links from threats by ordering, stop when nothing is open or threatened.",
    tags: ["pop", "partial order", "causal link", "threat", "least commitment"],
    intuition: `<p>State-space planners commit to an order immediately. A partial-order planner commits only when it must. A partial plan is a tuple ⟨steps, ordering constraints, causal links, open goals⟩. A <b>causal link</b> A —p→ B records that A produces p for B. A <b>threat</b> is a step that deletes p and could happen between A and B. The planner fixes flaws one at a time.</p>`,
    lesson: [["Flaws and how they are repaired", `<table class="t"><tr><th>Flaw</th><th>Repair</th></tr><tr><td>Open goal p of step B</td><td>link from an existing step that adds p, or add a new step that adds p (+ its preconditions become open goals)</td></tr><tr><td>Threat C to link A —p→ B</td><td>order C before A, or order C after B (or, with variables, separate bindings)</td></tr></table>
      <div class="note"><b class="h">Solution</b>A partial plan with no open goals and no unresolved threats is a solution; every linearisation of it works (2025/26 MSQ statements). The initial plan has only A0 and A∞ with A0 ≺ A∞.</div>`]],
    playerTitle: "Sussman anomaly in plan space (illustrative trace)",
    frames: () => POPF,
    side: false,
    render: (stage, fr) => V.dag(stage, { w: 760, h: 360, nodes: fr.nodes, edges: fr.edges }),
    reference: {
      summary: "POP is least-commitment and can interleave work on different goals, which is why it solves the Sussman anomaly optimally where GSP does not. This trace is a hand-built illustration of the reasoning, using the same operators as the rest of the course.",
      pitfalls: ["Thinking POP fixes a total order before checking threats (false).", "Mixing up the two ways to resolve a threat: before the producer or after the consumer."],
      variants: [["Which statements about plan-space planning are true?", "Use the flaw table and the definition of a solution."], ["Name the flaw and give the ordering constraints that resolve it", "Threat; C ≺ producer or consumer ≺ C."], ["New: list the open goals after adding a step", "The step's preconditions not yet supported by a causal link."]],
      related: ["w8-sussman", "w8-graphplan"]
    }
  });

  /* ---------------- Graphplan ---------------- */
  const GP = (() => {
    const L0 = { a: P(70, 40, "onTable(A)", "blue"), b: P(70, 90, "onTable(B)", "blue"), c: P(70, 140, "clear(A)", "blue"), d: P(70, 190, "clear(B)", "blue"), e: P(70, 240, "AE", "blue") };
    const A1 = { pa: P(300, 80, "Pickup(A)", "yellow"), pb: P(300, 180, "Pickup(B)", "yellow") };
    const L1 = { ha: P(530, 80, "holding(A)", "green"), hb: P(530, 180, "holding(B)", "green"), keep: P(530, 270, "+ all P0 facts (no-ops)", "grey") };
    const A2 = { sab: P(740, 120, "Stack(A,B)", "yellow") }, L2 = { ab: P(930, 120, "on(A,B)", "red") };
    const f = [];
    f.push({ nodes: { ...L0 }, edges: [], note: "Graphplan builds a <b>planning graph</b> in layers. Fact layer P0 = the start state: A and B on the table and clear, arm empty. Goal: on(A,B)." });
    f.push({ nodes: { ...L0, ...A1 }, edges: [{ from: "e", to: "pa" }, { from: "c", to: "pa" }, { from: "a", to: "pa" }, { from: "e", to: "pb" }, { from: "d", to: "pb" }, { from: "b", to: "pb" }], note: "Action layer A1: every action whose preconditions are all in P0 (plus a no-op for every fact, which simply carries it forward)." });
    f.push({ nodes: { ...L0, ...A1, ...L1 }, edges: [{ from: "pa", to: "ha", tone: "green" }, { from: "pb", to: "hb", tone: "green" }, { from: "pa", to: "pb", tone: "red", dash: true, label: "mutex" }], note: "Fact layer P1 = everything added by A1, plus P0 via no-ops. <b>Mutex</b> links mark pairs that cannot both happen: Pickup(A) and Pickup(B) both need and delete AE (interference / competing needs). So holding(A) and holding(B) are mutex too." });
    f.push({ nodes: { ...L0, ...A1, ...L1, ...A2, ...L2 }, edges: [{ from: "ha", to: "sab" }, { from: "keep", to: "sab", label: "clear(B)" }, { from: "sab", to: "ab", tone: "red" }], note: "A2 contains Stack(A,B) (holding(A) and clear(B) are in P1 and not mutex). P2 contains on(A,B): all goals present and pairwise non-mutex, so try to <b>extract</b> a plan backwards." });
    f.push({ nodes: { ...L0, pa: { ...A1.pa, active: true }, pb: { ...A1.pb, fade: true }, ha: { ...L1.ha, active: true }, hb: { ...L1.hb, fade: true }, keep: L1.keep, sab: { ...A2.sab, active: true }, ab: { ...L2.ab, active: true } }, edges: [{ from: "pa", to: "ha", tone: "green", flow: true }, { from: "ha", to: "sab", flow: true }, { from: "sab", to: "ab", tone: "red", flow: true }], note: "Backward extraction: on(A,B) ← Stack(A,B) ← holding(A) ← Pickup(A). Plan: Pickup(A), Stack(A,B). Graphplan finds the shortest plan in terms of layers, and independent actions in one layer can run in parallel." });
    return f;
  })();
  App.register({
    id: "w8-graphplan", num: "8.5", category: "w8", order: 5, title: "Graphplan, mutexes and means-ends analysis",
    tagline: "Grow fact and action layers until the goals appear without mutexes, then extract a plan backwards.",
    tags: ["graphplan", "mutex", "means ends", "multi arm"],
    intuition: `<p>Graphplan avoids searching blindly by first building a compact graph of what <i>might</i> be reachable after 1, 2, 3 … steps, with mutex links that say what cannot be true together. Only when all goal facts appear in one layer, pairwise non-mutex, does it search backwards for a real plan.</p>`,
    lesson: [["Mutex rules", `<table class="t"><tr><th>Between</th><th>Mutex when</th></tr><tr><td>two actions</td><td><b>inconsistent effects</b> (one deletes what the other adds), <b>interference</b> (one deletes a precondition of the other), or <b>competing needs</b> (their preconditions are mutex)</td></tr><tr><td>two facts</td><td>every pair of actions that could achieve them is mutex (<b>inconsistent support</b>), or one is the negation of the other</td></tr></table>`],
      ["Means-ends analysis and multi-arm worlds", `<p><b>Means-ends analysis</b> (GPS): find the most important difference between the current state and the goal, pick an operator that reduces it, and recursively solve its preconditions first. GSP is a stack-based form of this idea.</p><p><b>Multi-arm blocks world</b>: actions carry an arm argument (Pickup(arm, x)); two arms allow parallel actions, which a layered planner like Graphplan represents naturally.</p>`]],
    playerTitle: "A tiny planning graph",
    frames: () => GP,
    side: false,
    render: (stage, fr) => V.dag(stage, { w: 1000, h: 300, nodes: fr.nodes, edges: fr.edges }),
    reference: {
      summary: "Graphplan's graph has polynomial size; extraction is the expensive part. The planning graph also gives admissible heuristics (the first level at which a goal appears).",
      variants: [["Why are two actions mutex?", "Inconsistent effects, interference, competing needs."], ["When does Graphplan try to extract a plan?", "When all goals appear in a layer with no mutex between them."], ["New: are Pickup(A) and Pickup(B) mutex in a two-arm world?", "No: each arm has its own AE-like fact, so they do not interfere."]],
      related: ["w8-pop", "w8-strips"]
    }
  });
})();
