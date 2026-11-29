/* Renderers: graph search, search trees, game trees, goal stack, DP grid, generic DAG */
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const C = (n) => `var(--${n})`;
  function svg(w, h) {
    const s = document.createElementNS(NS, "svg");
    s.setAttribute("viewBox", `0 0 ${w} ${h}`);
    s.setAttribute("font-family", "Inter,system-ui,sans-serif");
    return s;
  }
  function el(p, tag, a, txt) {
    const e = document.createElementNS(NS, tag);
    for (const k in a) e.setAttribute(k, a[k]);
    if (txt !== undefined) e.textContent = txt;
    p.appendChild(e); return e;
  }
  function text(p, x, y, t, o = {}) {
    return el(p, "text", { x, y, "text-anchor": o.anchor || "middle", "font-size": o.size || 13, "font-weight": o.weight || 700, fill: o.fill || "var(--ink)", "font-style": o.italic ? "italic" : "normal" }, t);
  }
  const TONE = {
    open: ["yellow", "yellowF"], closed: ["green", "greenF"], cur: ["blue", "blueF"], none: ["grey", "greyF"], path: ["red", "redF"],
    bad: ["red", "redF"], pruned: ["grey", "greyF"], done: ["green", "greenF"], active: ["blue", "blueF"], solved: ["green", "greenF"], live: ["yellow", "yellowF"], purged: ["red", "redF"]
  };
  function node(p, x, y, label, state, o = {}) {
    const [s, f] = TONE[state] || TONE.none, r = o.r || 17;
    const g = el(p, "g", { opacity: o.fade ? 0.32 : 1 });
    const shape = o.shape || "circle";
    let e;
    if (shape === "circle") e = el(g, "circle", { cx: x, cy: y, r, fill: C(f), stroke: C(s), "stroke-width": state === "cur" || state === "active" ? 4.5 : 3 });
    else if (shape === "square") e = el(g, "rect", { x: x - r, y: y - r, width: 2 * r, height: 2 * r, rx: 3, fill: C(f), stroke: C(s), "stroke-width": state === "active" ? 4.5 : 3 });
    else if (shape === "pill") { const w = o.w || 46; e = el(g, "rect", { x: x - w / 2, y: y - 13, width: w, height: 26, rx: 13, fill: C(f), stroke: C(s), "stroke-width": state === "cur" ? 4.5 : 2.6 }); }
    if (state === "cur" || state === "active") { e.setAttribute("class", "glow"); }
    text(g, x, y + 5, label, { size: o.font || 14, weight: 800 });
    return g;
  }
  function fit(s, pad = 8) {
    try {
      const b = s.getBBox();
      s.setAttribute("viewBox", `${b.x - pad} ${b.y - pad} ${b.width + 2 * pad} ${b.height + 2 * pad}`);
    } catch (e) { }
  }
  function mount(stage, s) { stage.appendChild(s); requestAnimationFrame(() => fit(s)); fit(s); }
  function table(head, rows, hlRow) {
    let h = `<table class="t"><tr>${head.map(x => `<th>${x}</th>`).join("")}</tr>`;
    rows.forEach((r, i) => { h += `<tr>${r.map(x => `<td class="${i === hlRow ? "hl" : ""}">${x ?? ""}</td>`).join("")}</tr>`; });
    return h + "</table>";
  }

  /* ---------------- graph search ---------------- */
  function graph(stage, side, gid, fr, opt = {}) {
    const G = LAB.graphs[gid], P = G.pos;
    const xs = Object.values(P).map(p => p[0]), ys = Object.values(P).map(p => p[1]);
    const sc = opt.scale || Math.min(520 / (Math.max(...xs) - Math.min(...xs) || 1), 300 / (Math.max(...ys) - Math.min(...ys) || 1));
    const X = k => 30 + (P[k][0] - Math.min(...xs)) * sc, Y = k => 30 + (P[k][1] - Math.min(...ys)) * sc;
    const s = svg(600, 380);
    const path = fr.path || [], pset = new Set(), par = fr.par || {};
    for (let i = 0; i + 1 < path.length; i++) pset.add([path[i], path[i + 1]].sort().join());
    const okE = new Set((fr.ok || []).map(e => e.slice().sort().join())), badE = new Set((fr.bad || []).map(e => e.slice().sort().join()));
    const edgeNow = fr.edge ? fr.edge.slice().sort().join() : null;
    const stack = new Set(); (fr.stack || []).forEach((n, i, a) => { if (i) stack.add([a[i - 1], n].sort().join()); });
    G.edges.forEach(([a, b, c]) => {
      const k = [a, b].sort().join();
      const isPar = par[a] === b || par[b] === a;
      let stroke = "var(--grey)", w = 2, cls = "";
      if (badE.has(k)) { stroke = "var(--red)"; w = 4; }
      else if (okE.has(k)) { stroke = "var(--green)"; w = 3; }
      if (isPar && opt.parents !== false) { stroke = "var(--teal)"; w = 4; }
      if (stack.has(k)) { stroke = "var(--blue)"; w = 4.5; cls = "flow"; }
      if (pset.has(k)) { stroke = "var(--red)"; w = 6; cls = ""; }
      if (k === edgeNow) { w += 2; cls = "flow"; stroke = badE.has(k) ? "var(--red)" : "var(--blue)"; }
      el(s, "line", { x1: X(a), y1: Y(a), x2: X(b), y2: Y(b), stroke, "stroke-width": w, "stroke-linecap": "round", class: cls });
      const mx = (X(a) + X(b)) / 2, my = (Y(a) + Y(b)) / 2;
      el(s, "rect", { x: mx - 11, y: my - 9, width: 22, height: 16, rx: 4, fill: "var(--panel)" });
      text(s, mx, my + 4, c, { size: 11.5, fill: "var(--mut)" });
    });
    const open = new Set((fr.open || []).map(o => o[0])), closed = new Set(fr.closed || []), vis = new Set(fr.visited || []), layer = new Set(fr.layer || []), drop = new Set(fr.dropped || []);
    Object.keys(P).forEach(k => {
      let st = "none";
      if (closed.has(k) || vis.has(k)) st = "closed";
      if (open.has(k) || layer.has(k)) st = "open";
      if (drop.has(k)) st = "bad";
      if (path.includes(k)) st = "path";
      if (fr.cur === k) st = fr.cut || fr.prune ? "bad" : "cur";
      const touched = st !== "none" || opt.noFade || (fr.edge && fr.edge.includes(k));
      node(s, X(k), Y(k), k, st, { fade: !touched && opt.fade !== false && (fr.open || fr.visited || fr.layer) });
      if (opt.h !== false) {
        const hv = (opt.hzero ? 0 : G.h[k]);
        text(s, X(k), Y(k) - 23, "h=" + hv, { size: 11, fill: "var(--violet)", italic: true });
      }
    });
    mount(stage, s);
    if (side) {
      let h = "";
      if (fr.bound !== undefined) h += `<div class="lbl">IDA* bound / iteration</div><div style="font:800 22px system-ui">${fr.bound} <span class="pill">iteration ${fr.it}</span> <span class="pill">visits so far ${fr.total}</span></div>`;
      if (fr.U !== undefined) h += `<div class="lbl">Upper bound U</div><div style="font:800 22px system-ui">${fr.U === null ? "∞" : fr.U}</div>`;
      if (fr.stack) h += `<div class="lbl">Current path (DFS stack)</div><div class="mono">${fr.stack.join(" → ") || "—"}</div>`;
      if (fr.open && fr.open.length && fr.open[0].length > 2) {
        const rows = fr.open.map(o => o[2] === "" ? [o[0], o[4]] : [o[0], o[1], o[2], o[3], o[4]]);
        h += `<div class="lbl">OPEN (picked next = first row)</div>` + (fr.open[0][2] === "" ? table(["node", "parent"], rows, 0) : table(["node", "g", "h", opt.fname || "f", "parent"], rows, 0));
      }
      if (fr.closed) h += `<div class="lbl">CLOSED</div><div class="mono">${fr.closed.join(", ") || "—"}</div>`;
      if (fr.visited && fr.bound !== undefined) h += `<div class="lbl">Visited this iteration</div><div class="mono">${fr.visited.join(", ") || "—"}</div>`;
      side.innerHTML = h;
    }
  }

  /* ---------------- generic layered tree (BnB / TSP / RBFS) ---------------- */
  function layoutTree(nodes) {
    const kids = {}; nodes.forEach(n => { if (n.p !== null && n.p !== undefined) (kids[n.p] = kids[n.p] || []).push(n.id); });
    const pos = {}; let x = 0;
    function go(id, d) {
      const ch = kids[id] || [];
      if (!ch.length) { pos[id] = [x++, d]; return pos[id][0]; }
      const xs = ch.map(c => go(c, d + 1)); pos[id] = [(Math.min(...xs) + Math.max(...xs)) / 2, d]; return pos[id][0];
    }
    const root = nodes.find(n => n.p === null || n.p === undefined); go(root.id, 0);
    return { pos, kids, leaves: x };
  }
  function tree(stage, nodes, o = {}) {
    const { pos, leaves } = layoutTree(nodes);
    const dx = o.dx || Math.max(56, Math.min(90, 900 / Math.max(leaves, 1))), dy = o.dy || 70;
    const s = svg(900, 400), byId = {}; nodes.forEach(n => byId[n.id] = n);
    nodes.forEach(n => {
      if (n.p === null || n.p === undefined) return;
      const [x1, y1] = pos[n.p], [x2, y2] = pos[n.id];
      const st = o.state(n);
      el(s, "line", { x1: x1 * dx, y1: y1 * dy + 13, x2: x2 * dx, y2: y2 * dy - 13, stroke: st === "path" ? "var(--red)" : "var(--grey)", "stroke-width": st === "path" ? 5 : 2 });
    });
    nodes.forEach(n => {
      const [x, y] = pos[n.id], lab = o.label(n), st = o.state(n);
      node(s, x * dx, y * dy, lab, st, { shape: "pill", w: Math.max(40, lab.length * 8.4 + 14), font: 12.5 });
      if (o.sub) { const sb = o.sub(n); if (sb) text(s, x * dx, y * dy + 27, sb, { size: 10.5, fill: "var(--mut)", weight: 600 }); }
    });
    mount(stage, s);
  }

  /* ---------------- 4-ply binary game tree ---------------- */
  const L16 = "ABCDEFGHIJKLMNOP";
  function game(stage, leaves, fr, o = {}) {
    const s = svg(900, 330), W = 860, top = 30, dy = 66;
    const X = (p) => { const d = p.length - 1; const idx = d ? parseInt(p.slice(1), 2) : 0; const n = 2 ** d; return 20 + (idx + 0.5) * W / n; };
    const Y = (p) => top + (p.length - 1) * dy;
    const ids = []; (function rec(p) { ids.push(p); if (p.length < 5) { rec(p + "0"); rec(p + "1"); } })("r");
    const st = fr.status || {}, val = fr.val || {}, best = new Set(fr.best || []), cuts = new Set(fr.cuts || []), purged = new Set(fr.purged || []), solved = fr.solved || {};
    const openIds = new Set((fr.open || []).map(e => e[0]));
    ids.forEach(p => {
      if (p === "r") return;
      const q = p.slice(0, -1); const pruned = st[p] === "pruned";
      el(s, "line", { x1: X(q), y1: Y(q) + 15, x2: X(p), y2: Y(p) - 15, stroke: best.has(p) ? "var(--red)" : pruned ? "var(--grey)" : "var(--grey)", "stroke-width": best.has(p) ? 5 : 2, "stroke-dasharray": pruned ? "5 4" : "none", opacity: pruned ? .5 : 1 });
      if (cuts.has(p)) { const mx = X(q) + (X(p) - X(q)) * .55, my = Y(q) + (Y(p) - Y(q)) * .55; el(s, "path", { d: `M${mx - 7},${my - 7}L${mx + 7},${my + 7}M${mx + 7},${my - 7}L${mx - 7},${my + 7}`, stroke: "var(--red)", "stroke-width": 3.5 }); }
    });
    ids.forEach(p => {
      const d = p.length - 1, x = X(p), y = Y(p);
      let state = "none";
      if (st[p] === "done" || val[p] !== undefined) state = "done";
      if (st[p] === "pruned") state = "pruned";
      if (openIds.has(p)) state = "live";
      if (solved[p] !== undefined) state = "solved";
      if (purged.has(p)) state = "purged";
      if (best.has(p)) state = "path";
      if (fr.active === p) state = "active";
      const isLeaf = d === 4;
      const shape = isLeaf ? "square" : (d % 2 === 0 ? "square" : "circle");
      const lab = isLeaf ? String(leaves[parseInt(p.slice(1), 2)]) : (val[p] !== undefined ? String(val[p]) : "");
      const fade = o.fadeFuture && state === "none";
      node(s, x, y, lab, state, { shape, r: isLeaf ? 14 : 15, font: 12.5, fade });
      if (isLeaf) text(s, x, y + 30, L16[parseInt(p.slice(1), 2)], { size: 12, fill: "var(--mut)" });
      if (!isLeaf && fr.ab && fr.ab[p]) { const [a, b] = fr.ab[p]; text(s, x, y - 21, `α ${fmt(a)}  β ${fmt(b)}`, { size: 10.5, fill: "var(--violet)" }); }
      if (!isLeaf && solved[p] !== undefined && !fr.ab) text(s, x + 24, y + 4, "h=" + solved[p], { size: 10.5, fill: "var(--green)", anchor: "start" });
    });
    text(s, 4, top + 4, "MAX", { size: 10, anchor: "start", fill: "var(--mut)" }); text(s, 4, top + dy + 4, "MIN", { size: 10, anchor: "start", fill: "var(--mut)" });
    text(s, 4, top + 2 * dy + 4, "MAX", { size: 10, anchor: "start", fill: "var(--mut)" }); text(s, 4, top + 3 * dy + 4, "MIN", { size: 10, anchor: "start", fill: "var(--mut)" });
    mount(stage, s);
  }
  function fmt(v) { if (v === null || v === undefined) return "?"; if (v === Infinity || v === "Infinity") return "+∞"; if (v === -Infinity || v === "-Infinity") return "−∞"; return v; }
  function pidName(p) { if (p.length === 5) return L16[parseInt(p.slice(1), 2)]; return p === "r" ? "root" : p; }

  /* ---------------- blocks world ---------------- */
  function blocks(p, world, x0, y0, o = {}) {
    const bw = 34, bh = 28, gap = 14; let x = x0;
    const towers = world.towers;
    const totalW = towers.length * (bw + gap) - gap;
    el(p, "line", { x1: x0 - 10, y1: y0, x2: x0 + Math.max(totalW, 120) + 10, y2: y0, stroke: "var(--ink)", "stroke-width": 3 });
    towers.forEach(t => {
      t.forEach((b, i) => {
        el(p, "rect", { x, y: y0 - (i + 1) * bh, width: bw, height: bh - 2, rx: 4, fill: "var(--blueF)", stroke: "var(--blue)", "stroke-width": 3 });
        text(p, x + bw / 2, y0 - i * bh - bh / 2 + 4, b, { size: 15 });
      }); x += bw + gap;
    });
    if (world.held) {
      const hx = x0 + Math.max(totalW, 120) - 10;
      el(p, "path", { d: `M${hx + 17},${y0 - 150} v22 M${hx},${y0 - 128} h34`, stroke: "var(--grey)", "stroke-width": 3, fill: "none" });
      el(p, "rect", { x: hx, y: y0 - 126, width: bw, height: bh - 2, rx: 4, fill: "var(--yellowF)", stroke: "var(--yellow)", "stroke-width": 3 });
      text(p, hx + bw / 2, y0 - 108, world.held, { size: 15 });
    }
    if (o.title) text(p, x0 + Math.max(totalW, 120) / 2, y0 + 20, o.title, { size: 12, fill: "var(--mut)" });
  }
  function gsp(stage, side, fr, o = {}) {
    const s = svg(360, 210);
    blocks(s, fr.world, 30, 175, { title: "current world" + (fr.world.held ? " (arm holding " + fr.world.held + ")" : " (arm empty)") });
    if (o.goal) blocks(s, o.goal, 250, 175, { title: "goal" });
    mount(stage, s);
    const st = fr.stack.slice().reverse();
    side.innerHTML = `<div class="lbl">Goal stack (top first)</div><div class="stk">${st.map((x, i) => `<div class="${i === 0 ? "top1 " : ""}${x.startsWith("⟹") ? "act" : x.startsWith("∧") ? "cmp" : ""}">${x}</div>`).join("") || "<i>empty</i>"}</div>
      <div class="lbl">Plan so far (${fr.plan.length})</div><div class="mono">${fr.plan.map((a, i) => (i + 1) + ". " + a).join("<br>") || "—"}</div>`;
  }

  /* ---------------- DP grid ---------------- */
  function grid(stage, X, Y, fr) {
    const s = svg(60 + 52 * (Y.length + 1), 60 + 46 * (X.length + 1)), c = 52, r = 46;
    const ps = new Set((fr.path || []).map(p => p.join()));
    [...Y].forEach((ch, j) => text(s, 60 + (j + 1) * c + c / 2, 40, ch, { size: 16, fill: "var(--blue)" }));
    [...X].forEach((ch, i) => text(s, 36, 60 + (i + 1) * r + r / 2 + 5, ch, { size: 16, fill: "var(--blue)" }));
    for (let i = 0; i <= X.length; i++) for (let j = 0; j <= Y.length; j++) {
      const v = fr.D[i][j], filled = (i === 0 && j === 0) || (fr.cell ? (i < fr.cell[0] || (i === fr.cell[0] && j <= fr.cell[1])) : true);
      const now = fr.cell && fr.cell[0] === i && fr.cell[1] === j, onp = ps.has(i + "," + j);
      el(s, "rect", { x: 60 + j * c, y: 60 + i * r, width: c - 4, height: r - 4, rx: 6, fill: onp ? "var(--redF)" : now ? "var(--blueF)" : filled ? "var(--greenF)" : "var(--greyF)", stroke: onp ? "var(--red)" : now ? "var(--blue)" : filled ? "var(--green)" : "var(--grey)", "stroke-width": now || onp ? 4 : 2, class: now ? "glow" : "" });
      if (filled) text(s, 60 + j * c + c / 2 - 2, 60 + i * r + r / 2 + 3, v, { size: 15 });
    }
    mount(stage, s);
  }

  /* ---------------- generic DAG (POP / Graphplan / concept) ---------------- */
  function dag(stage, d) {
    const s = svg(d.w || 760, d.h || 360);
    (d.edges || []).forEach(e => {
      const a = d.nodes[e.from], b = d.nodes[e.to];
      const ln = el(s, "line", { x1: a.x, y1: a.y, x2: b.x, y2: b.y, stroke: `var(--${e.tone || "grey"})`, "stroke-width": e.w || 2.5, "stroke-dasharray": e.dash ? "6 4" : "none", class: e.flow ? "flow" : "", "marker-end": "url(#ar_" + (e.tone || "grey") + ")" });
      if (e.label) { const mx = (a.x + b.x) / 2 + (e.dx || 0), my = (a.y + b.y) / 2 + (e.dy || -6); text(s, mx, my, e.label, { size: 11, fill: `var(--${e.tone || "mut"})`, italic: true }); }
    });
    const defs = el(s, "defs", {});
    ["grey", "red", "green", "blue", "violet", "teal", "yellow"].forEach(t => {
      const m = el(defs, "marker", { id: "ar_" + t, viewBox: "0 0 10 10", refX: 10, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" });
      el(m, "path", { d: "M0,0L10,5L0,10z", fill: `var(--${t})` });
    });
    Object.entries(d.nodes).forEach(([k, n]) => {
      const w = n.w || Math.max(70, (n.label || k).length * 7.6 + 18), h = n.h || 30;
      const [st, fl] = TONE[n.tone] ? TONE[n.tone] : [n.tone || "blue", (n.tone || "blue") + "F"];
      const g = el(s, "g", { opacity: n.fade ? .3 : 1 });
      el(g, "rect", { x: n.x - w / 2, y: n.y - h / 2, width: w, height: h, rx: 7, fill: `var(--${fl})`, stroke: `var(--${st})`, "stroke-width": n.active ? 4.5 : 3, class: n.active ? "glow" : "" });
      el(g, "rect", { x: n.x - w / 2, y: n.y - h / 2, width: w, height: 5, rx: 2, fill: `var(--${st})` });
      text(g, n.x, n.y + 5, n.label || k, { size: n.size || 12.5 });
      if (n.sub) text(g, n.x, n.y + h / 2 + 13, n.sub, { size: 10.5, fill: "var(--mut)", weight: 600 });
    });
    // put edges under nodes but markers need edges' ends to stop at box border: shorten lines
    s.querySelectorAll("line").forEach(l => {
      const x1 = +l.getAttribute("x1"), y1 = +l.getAttribute("y1"), x2 = +l.getAttribute("x2"), y2 = +l.getAttribute("y2");
      const L = Math.hypot(x2 - x1, y2 - y1) || 1, cut = 20;
      if (l.getAttribute("marker-end")) { l.setAttribute("x2", x2 - (x2 - x1) / L * cut); l.setAttribute("y2", y2 - (y2 - y1) / L * cut); l.setAttribute("x1", x1 + (x2 - x1) / L * cut * .8); l.setAttribute("y1", y1 + (y2 - y1) / L * cut * .8); }
    });
    mount(stage, s);
  }

  window.V = { svg, el, text, node, fit, mount, table, graph, tree, game, gsp, grid, dag, blocks, fmt, pidName, L16 };
})();
