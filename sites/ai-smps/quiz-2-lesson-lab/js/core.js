/* Core: registry, router, player, topic page, home, question bank, print */
(function () {
  const T = []; const byId = {};
  const App = window.App = {
    register(t) { T.push(t); byId[t.id] = t; },
    topics: T, byId,
  };
  const CATS = [
    ["w5", "Week 5 · Finding optimal paths", "k5"], ["w6", "Week 6 · Space-saving search", "k6"],
    ["w7", "Week 7 · Game playing", "k7"], ["w8", "Week 8 · Automated planning", "k8"], ["bank", "Paper question bank", "kb"]];
  const $ = (s, r = document) => r.querySelector(s);
  const main = () => $("main");
  function tex(s) { return `<div class="fx">${s}</div>`; }
  function inlineTex(html) { return html; }

  /* ---------- sidebar ---------- */
  function sidebar() {
    let h = "";
    CATS.forEach(([c, name]) => {
      const ts = T.filter(t => t.category === c).sort((a, b) => a.order - b.order);
      if (!ts.length) return;
      h += `<h4>${name}</h4>`;
      ts.forEach(t => h += `<a href="#${t.id}" data-id="${t.id}"><span class="num">${t.num || ""}</span>${t.title}</a>`);
    });
    $(".side").innerHTML = `<a href="#" data-id="home"><b>Start here</b><small>learning path and how to use</small></a>` + h +
      `<h4>Print</h4><a href="#print-all">All lessons (A4)</a>`;
  }
  function markSide(id) { document.querySelectorAll(".side a").forEach(a => a.classList.toggle("on", a.dataset.id === id)); }

  /* ---------- player ---------- */
  function makePlayer(host, t) {
    const params = {}; (t.controls || []).forEach(c => params[c.key] = c.value);
    let frames = [], i = 0, timer = null, speed = 1400;
    host.innerHTML = `
      <div class="stage"><div class="stagebox"><div class="viz"></div><div class="side2"></div></div>
      <div class="narr"></div>
      ${(t.controls || []).length ? `<div class="ctrls"></div>` : ""}
      <div class="player">
        <button data-a="first" title="First">|◀</button><button data-a="back" title="Back (←)">◀</button>
        <button data-a="play" class="play" title="Play (space)">Play</button>
        <button data-a="fwd" title="Forward (→)">▶</button><button data-a="last" title="Last">▶|</button>
        <input type="range" min="0" value="0">
        <select title="speed"><option value="2400">slow</option><option value="1400" selected>normal</option><option value="700">fast</option></select>
        <span class="ix"></span></div></div>`;
    const viz = $(".viz", host), side = $(".side2", host), narr = $(".narr", host), rng = $("input[type=range]", host), ix = $(".ix", host);
    function build() {
      frames = t.frames(params); i = Math.min(i, frames.length - 1); if (i < 0) i = 0;
      rng.max = frames.length - 1; draw();
      const w = $(".walk", host.parentNode); if (w) w.innerHTML = `<div class="lbl">Step-by-step walkthrough (all ${frames.length} steps)</div><ol>${frames.map(f => `<li>${f.note}</li>`).join("")}</ol>`;
    }
    function draw() {
      viz.innerHTML = ""; side.innerHTML = "";
      side.style.display = t.side === false ? "none" : "";
      try { t.render(viz, frames[i], i, frames, params, side); } catch (e) { viz.textContent = "render error: " + e.message; console.error(e); }
      narr.innerHTML = `<span class="pill">step ${i + 1}/${frames.length}</span> ` + inlineTex(frames[i].note || "");
      rng.value = i; ix.textContent = `${i + 1} / ${frames.length}`;
    }
    function go(k) { i = Math.max(0, Math.min(frames.length - 1, k)); draw(); }
    function stop() { clearInterval(timer); timer = null; $("[data-a=play]", host).textContent = "Play"; }
    host.addEventListener("click", e => {
      const a = e.target.dataset.a; if (!a) return;
      if (a === "first") go(0); if (a === "back") go(i - 1); if (a === "fwd") go(i + 1); if (a === "last") go(frames.length - 1);
      if (a === "play") {
        if (timer) stop(); else { if (i >= frames.length - 1) i = -1; $("[data-a=play]", host).textContent = "Pause"; timer = setInterval(() => { if (i >= frames.length - 1) stop(); else go(i + 1); }, speed); }
      }
    });
    rng.oninput = () => go(+rng.value);
    $("select", host).onchange = e => { speed = +e.target.value; if (timer) { stop(); } };
    const cw = $(".ctrls", host);
    if (cw) (t.controls || []).forEach(c => {
      const d = document.createElement("div"); d.className = "chip"; d.innerHTML = `<span>${c.label}</span>`;
      c.options.forEach(([v, lab]) => { const b = document.createElement("button"); b.textContent = lab; if (v === params[c.key]) b.className = "on"; b.onclick = () => { params[c.key] = v; d.querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b)); stop(); i = 0; build(); }; d.appendChild(b); });
      cw.appendChild(d);
    });
    App._player = { go: k => go(k), next: () => go(i + 1), prev: () => go(i - 1), toggle: () => $("[data-a=play]", host).click(), last: () => go(frames.length - 1), first: () => go(0), restore: () => draw() };
    build();
    return App._player;
  }

  /* ---------- topic page ---------- */
  function section(title, body, cls = "") { return body ? `<div class="card ${cls}"><h2>${title}</h2>${body}</div>` : ""; }
  function refHTML(t) {
    const r = t.reference || {}; let h = "";
    if (r.summary) h += section("In one paragraph", `<p>${r.summary}</p>`);
    if (r.steps) h += section("The procedure, step by step", `<ol class="steps">${r.steps.map(s => `<li>${s}</li>`).join("")}</ol>`);
    if (t.formulas && t.formulas.length) h += section("Formulas and definitions", t.formulas.map(f => `<div class="eq">${tex(f.tex)}${f.symbols ? `<div class="sym">${f.symbols.map(([a, b]) => `<b>${a}</b> ${b}`).join(" · ")}</div>` : ""}</div>`).join(""));
    if (r.why) h += section("Why it works (reasoning you may be asked to write)", r.why);
    if (r.worked) h += r.worked.map(w => section("Fully solved example · " + w.title, w.body)).join("");
    if (r.pitfalls) h += section("Traps the examiners use", `<ul>${r.pitfalls.map(p => `<li>${p}</li>`).join("")}</ul>`, "");
    if (r.variants) h += section("Every way this can be asked (including new variants)", `<table class="t"><tr><th style="width:38%">Question form</th><th>How to answer it</th></tr>${r.variants.map(([q, a]) => `<tr><td>${q}</td><td>${a}</td></tr>`).join("")}</table>`);
    if (r.compare) h += section("Compare", r.compare);
    if (r.complexity) h += section("Complexity and guarantees", r.complexity);
    const bank = (window.BANK || []).filter(b => (b.topics || []).includes(t.id));
    if (bank.length) h += section("From the real papers (2024 T1 – 2026 T2)", `<p class="small">Every paper question of this type, with the official answer. Click a blurred answer to reveal it. The figure and full trace for each question are in its <b>worked guide</b> (opens the archived guide page).</p>` + bank.map(bankHTML).join(""), "reveal");
    if (r.selftest) h += section("Check yourself", r.selftest.map(([q, a]) => `<details class="qa"><summary>${q}</summary><div>${a}</div></details>`).join(""));
    if (r.related) h += section("Related lessons", r.related.filter(id => byId[id]).map(id => `<a href="#${id}">${byId[id].title}</a>`).join(" · "));
    return h;
  }
  function bankHTML(b) {
    return `<div class="bank"><div class="bh"><span>${b.type}</span><small>${b.inst.length} paper question${b.inst.length > 1 ? "s" : ""}</small></div><div class="bb">
      <div class="lbl">Method</div><ol class="steps">${b.method.map(m => `<li>${m}</li>`).join("")}</ol>
      ${b.inst.map(q => `<div class="inst"><span class="who">${q.term} Q${q.n}</span>${q.text ? q.text : "<i>question shown as a figure in the paper</i>"} → <span class="ans" onclick="this.classList.toggle('shown')">${q.answer}</span> <a class="noprint" href="guides/cs3003_${q.term}.html">worked guide ↗</a></div>`).join("")}
    </div></div>`;
  }
  function topicHTML(t, forPrint) {
    const cat = CATS.find(c => c[0] === t.category);
    return `<section class="topic" id="t-${t.id}"><div class="wrap">
      <span class="kick ${cat[2]}">${cat[1]}</span>
      <h1 class="tt">${t.num ? t.num + " · " : ""}${t.title}</h1><p class="tag">${t.tagline || ""}</p>
      ${t.intuition ? section("Start here: the idea", t.intuition) : ""}
      ${t.lesson ? t.lesson.map(([h, b]) => section(h, b)).join("") : ""}
      ${t.frames ? `<div class="card"><h2>${t.playerTitle || "Step through it"}</h2><div class="phost"></div><div class="walk"></div></div>` : ""}
      ${refHTML(t)}
    </div></section>`;
  }
  function showTopic(id) {
    const t = byId[id]; if (!t) return home();
    main().innerHTML = topicHTML(t); main().scrollTop = 0;
    const host = $(".phost", main()); if (host) makePlayer(host, t);
    typeset(main()); markSide(id);
    const order = T.slice().sort(sortKey), k = order.indexOf(t);
    main().insertAdjacentHTML("beforeend", `<div class="wrap noprint" style="display:flex;justify-content:space-between;margin-top:14px">${k > 0 ? `<a class="btn" href="#${order[k - 1].id}">← ${order[k - 1].title}</a>` : "<span></span>"}${k < order.length - 1 ? `<a class="btn pri" href="#${order[k + 1].id}">Next: ${order[k + 1].title} →</a>` : ""}</div>`);
    $(".status .s1").textContent = t.title;
  }
  function sortKey(a, b) { const ci = c => CATS.findIndex(x => x[0] === c); return ci(a.category) - ci(b.category) || a.order - b.order; }
  function typeset(root) {
    root.querySelectorAll(".card p, .card li, .card td, .narr, details div, .tip, .note, .warn, .exam").forEach(e => { if (/\\\(/.test(e.innerHTML)) e.innerHTML = inlineTex(e.innerHTML); });
  }

  /* ---------- home ---------- */
  function home() {
    markSide("home");
    const card = (c, cls, title, items) => `<div class="pc ${cls}" onclick="location.hash='#${T.filter(t => t.category === c).sort(sortKey)[0].id}'"><span class="kick ${CATS.find(x => x[0] === c)[2]}">${CATS.find(x => x[0] === c)[1].split("·")[0]}</span><h3>${title}</h3><ol>${items.map(i => `<li>${i}</li>`).join("")}</ol></div>`;
    main().innerHTML = `<div class="wrap">
      <div class="hero"><h1>AI SMPS · Quiz 2 Lesson Lab</h1><p style="margin:0">Weeks 5–8, taught in order: the idea first, then an animated trace you step through, then the rules and proofs, then every way the exam can ask it. Every trace was generated by running the algorithm, so it matches the course conventions.</p></div>
      <div class="card"><h2>How to use this lab (about 6 sessions)</h2><ol class="steps">
        <li>Open a lesson and read <b>Start here</b> and the lesson cards. They introduce the concept from zero.</li>
        <li>Press <b>Play</b> (or use ← →) and say the next step out loud <i>before</i> the trace shows it. This is how the mechanism gets into your hands.</li>
        <li>Read <b>Fully solved example</b>, then cover it and redo it on paper.</li>
        <li>Go through <b>Every way this can be asked</b>: it lists question forms from the papers <i>and</i> new variants the examiners could use.</li>
        <li>Finish with <b>From the real papers</b>: every paper question of that type with its answer, plus a link to the full worked guide.</li>
        <li>Print any lesson (Print button) or all of them (Print all) on A4.</li></ol></div>
      <div class="path">
        ${card("w5", "w5", "Finding optimal paths", ["Why BFS and Best-First fail", "Branch & Bound tree", "Dijkstra", "A* and its 3 cases", "Admissibility and proof", "Weighted A*", "TSP Branch & Bound", "Infinite spaces and termination"])}
        ${card("w6", "w6", "Space-saving search", ["Monotone heuristics", "IDA*", "RBFS", "DFBnB, beam, frontier search", "Sequence alignment"])}
        ${card("w7", "w7", "Game playing", ["Game trees, minimax, strategies", "W/D/L trees and flipping a leaf", "Alpha-beta", "Move ordering", "SSS*", "Horizon effect"])}
        ${card("w8", "w8", "Automated planning", ["STRIPS, FSSP, BSSP", "Goal Stack Planning", "Sussman anomaly", "Plan-space planning (POP)", "Graphplan and means-ends"])}
        ${card("bank", "wb", "Paper question bank", ["All question types from 8 papers", "Method for each", "Every instance with its answer"])}
      </div>
      <div class="card"><h2>Colour code used in every diagram</h2>
        <p><span class="pill" style="background:var(--yellowF)">yellow = OPEN / frontier / live</span> <span class="pill" style="background:var(--greenF)">green = CLOSED / done / solved</span> <span class="pill" style="background:var(--blueF)">blue glow = the node being worked on now</span> <span class="pill" style="background:var(--redF)">red = final path, pruned or violated</span> <span class="pill">teal edge = current parent pointer</span> <span class="pill">faded = not reached yet</span></p></div>
    </div>`;
    $(".status .s1").textContent = "Home";
  }

  /* ---------- print all ---------- */
  function printAll() {
    markSide("");
    const order = T.slice().sort(sortKey);
    main().innerHTML = `<div class="cover"><h1 style="font-size:30px">AI SMPS · Quiz 2 Lesson Lab</h1><p>Weeks 5–8 · guided lessons, traces, solved examples, paper question bank</p>
      <div class="card" style="text-align:left;max-width:560px;margin:20px auto"><h2>Contents</h2><ol>${order.map(t => `<li>${t.title}</li>`).join("")}</ol></div></div>` +
      order.map(t => topicHTML(t, true)).join("");
    order.forEach(t => {
      const sec = $("#t-" + t.id), host = $(".phost", sec); if (!host) return;
      const p = makePlayer(host, t); p.last();
    });
    typeset(main());
    $(".status .s1").textContent = "Print all";
  }

  /* ---------- router ---------- */
  function route() {
    const h = location.hash.replace(/^#\/?/, ""); if (h === "home") return home();
    document.body.classList.remove("drawer");
    if (!h) return home();
    if (h === "print-all") return printAll();
    showTopic(h);
  }
  window.addEventListener("hashchange", route);
  window.addEventListener("beforeprint", () => { document.querySelectorAll("details").forEach(d => d.open = true); if (App._player && !location.hash.includes("print-all")) App._player.last(); });
  window.addEventListener("afterprint", () => { });
  document.addEventListener("keydown", e => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (e.key === "ArrowRight") App._player && App._player.next();
    if (e.key === "ArrowLeft") App._player && App._player.prev();
    if (e.key === " ") { e.preventDefault(); App._player && App._player.toggle(); }
    if (e.key === "b" || e.key === "B") document.body.classList.toggle(innerWidth < 900 ? "drawer" : "noside");
    if (e.key === "t" || e.key === "T") toggleTheme();
    if (e.key === "/") { e.preventDefault(); $(".top input").focus(); }
  });
  function toggleTheme() {
    const d = document.documentElement, n = d.dataset.theme === "dark" ? "light" : "dark"; d.dataset.theme = n;
    try { localStorage.setItem("lab-theme", n); } catch (e) { }
  }
  App.print = function () {
    try { window.print(); } catch (e) { }
    setTimeout(() => { if (window.self !== window.top) { const n = document.getElementById("pnote"); if (n) { n.style.display = "block"; setTimeout(() => n.style.display = "none", 7000); } } }, 400);
  };
  App.start = function () {
    try { const th = localStorage.getItem("lab-theme"); if (th) document.documentElement.dataset.theme = th; } catch (e) { }
    sidebar();
    $(".top input").addEventListener("input", e => {
      const q = e.target.value.toLowerCase();
      document.querySelectorAll(".side a[data-id]").forEach(a => { const t = byId[a.dataset.id]; a.style.display = !q || !t || (t.title + " " + (t.tags || []).join(" ") + " " + (t.tagline || "")).toLowerCase().includes(q) ? "" : "none"; });
    });
    $("#thm").onclick = toggleTheme;
    $("#menu").onclick = () => document.body.classList.toggle(innerWidth < 900 ? "drawer" : "noside");
    route();
  };
})();
