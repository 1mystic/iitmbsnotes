/* Paper question bank: every AI Quiz 2 question 2024 T1 – 2026 T2, grouped by type */
(function () {
  const GROUPS = [["Week 5 · Search on maps and infinite spaces", ["opt_algs", "inf", "a_refined", "a_path", "wa_path", "bnb_cost", "bnb_tree", "adm_map", "astar_drop", "concept5"]],
    ["Week 5 · TSP Branch & Bound", ["tsp_lb", "tsp_infer", "tsp_tours", "tsp_cost", "tsp_theory"]],
    ["Week 7 · Games", ["wdl", "strategy", "ab_pruned", "ab_theory", "sss", "horizon"]],
    ["Week 8 · Planning", ["plan_opt", "plan_app", "plan_rel", "gsp_push", "gsp_opt"]]];
  App.register({
    id: "bank-all", num: "", category: "bank", order: 1, title: "All 178 paper questions by type",
    tagline: "Every question from the eight AI Quiz 2 papers (2024 T1 – 2026 T2), grouped by question type, with the method to solve it and the official answer.",
    tags: ["papers", "pyq", "question bank", "answers"],
    intuition: `<p>Use this page in two passes. <b>Pass 1</b>: read each method and the lesson it links to. <b>Pass 2</b>: cover the answers (they are blurred until you click), open the worked guide for the figure, and solve. The worked guides are the archived study guides with the question figures and machine-checked traces.</p>
      <div class="tip"><b class="h">What the papers keep testing</b>A* picks 2–4 with f and parents, the A*/WA*/B&amp;B paths, admissibility; TSP bound, inference counts, tour counts; best strategy, alpha-beta pruned leaves, SSS* cluster/solved/purged; optimal plan length, applicable and relevant actions, the GSP stack. Newer papers (2025 T2 onwards) add infinite spaces, theory MCQs, complexity, and short written answers.</div>`,
    reference: {},
    lesson: GROUPS.map(([g, keys]) => [g, keys.map(k => (window.BANK || []).find(b => b.key === k)).filter(Boolean).map(b => {
      const links = (b.topics || []).filter(id => App.byId[id]).map(id => `<a href="#${id}">${App.byId[id].num} ${App.byId[id].title}</a>`).join(" · ");
      return `<div class="bank reveal"><div class="bh"><span>${b.type}</span><small>${b.inst.length} question${b.inst.length > 1 ? "s" : ""} · lesson: ${links}</small></div><div class="bb"><div class="lbl">Method</div><ol class="steps">${b.method.map(m => `<li>${m}</li>`).join("")}</ol>${b.inst.map(q => `<div class="inst"><span class="who">${q.term} Q${q.n}</span>${q.text || "<i>figure-only question</i>"} → <span class="ans" onclick="this.classList.toggle('shown')">${q.answer}</span> <a class="noprint" href="guides/cs3003_${q.term}.html">worked guide ↗</a></div>`).join("")}</div></div>`;
    }).join("")])
  });
})();
