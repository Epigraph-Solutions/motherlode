// SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
// SPDX-License-Identifier: AGPL-3.0-only
"use strict";
// Solving, charts and the results drawer.

// The solve being followed. status: idle, running, stopping, done, failed, stopped.
let job = { status: "idle", run: null, stage: "", lines: [], iterations: [], started: 0, next: 0, source: null };
let tab = "summary", playing = null, runs = null;
const STAGE = { lp: "LP", builds: "LP, builds fixed", schedule: "Schedule" };

// ---------------------------------------------------------------- charts
const tip = $("#tip");
function showTip(e, title, rows) {
  tip.replaceChildren(h("b", {}, title), ...rows.map(([v, name, colour]) => h("div", {}, colour && h("i", { style: `background:var(${colour})` }), h("b", {}, v), name)));
  tip.style.display = "block";
  const b = tip.getBoundingClientRect();
  tip.style.left = Math.min(e.clientX + 14, innerWidth - b.width - 8) + "px";
  tip.style.top = Math.max(6, e.clientY - b.height - 12) + "px";
}
const hideTip = () => { tip.style.display = "none"; };
function ticks(lo, hi, n = 3) {
  const raw = (hi - lo) / n, p = 10 ** Math.floor(Math.log10(raw)), gap = [1, 2, 2.5, 5, 10].map((m) => m * p).find((x) => x >= raw * 0.999);
  const out = [];
  for (let v = Math.ceil(lo / gap - 1e-9) * gap; v <= hi + gap * 1e-6; v += gap) out.push(Math.abs(v) < gap * 1e-9 ? 0 : v);
  return out;
}
// Axis labels: in k, M or B, with enough digits to tell them apart.
function tickTexts(list) {
  const most = Math.max(...list.map(Math.abs)), [scale, unit] = most >= 1e9 ? [1e9, "B"] : most >= 1e6 ? [1e6, "M"] : most >= 1e4 ? [1e3, "k"] : [1, ""];
  const gap = list.length > 1 ? (list[1] - list[0]) / scale : 1;
  let digits = 0;
  while (digits < 8 && Math.abs(+gap.toFixed(digits) - gap) > gap * 0.01) digits++;
  return list.map((v) => (v ? minus((v / scale).toLocaleString("en-US", { minimumFractionDigits: 0, maximumFractionDigits: digits })) + unit : "0"));
}
function gridlines(g, list, y, x0, x1) {
  const texts = tickTexts(list);
  list.forEach((t, i) => g.append(s("line", { class: "gridline", x1: x0, x2: x1, y1: y(t), y2: y(t) }), label(x0 - 6, y(t) + 4, texts[i], "", "end")));
}
// One column per period. limits: {name: values} drawn as short lines. dots:
// for values where 0 means nothing (grades), drawn as points instead.
function barChart(title, values, { unit = "", limits = {}, name = "", width = 320, height = 110, dots = false } = {}) {
  const left = 46, foot = 18, lines = Object.entries(limits).filter(([, v]) => v.some((x) => x != null));
  const all = [...values, ...lines.flatMap(([, v]) => v)].filter((v) => v != null);
  let lo = Math.min(0, ...all), hi = Math.max(0, ...all);
  if (dots && all.length) {
    const a = Math.min(...all), b = Math.max(...all), pad = (b - a || Math.abs(b) || 1) * 0.2;
    lo = a >= 0 ? Math.max(0, a - pad) : a - pad;
    hi = b + pad;
  }
  if (hi - lo < 1e-12) hi = lo + 1;
  const y = (v) => 6 + (height - foot - 6) * (1 - (v - lo) / (hi - lo)), slot = (width - left) / values.length, bw = Math.min(24, Math.max(2, slot - 2));
  const base = y(Math.max(lo, Math.min(0, hi)));
  const g = s("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": `${title}. ` + values.map((v, t) => `Period ${t + 1}: ${fmt(v)}`).join(", ") });
  gridlines(g, ticks(lo, hi), y, left, width);
  g.append(s("line", { class: "base", x1: left, x2: width, y1: base, y2: base }));
  const every = Math.ceil(values.length / 10);
  values.forEach((v, t) => {
    const cx = left + slot * (t + 0.5), x = cx - bw / 2, off = result?.period && result.period !== t + 1 ? " off" : "";
    const rows = [[v == null ? "none" : amount(v, unit), name], ...lines.filter(([, l]) => l[t] != null).map(([n, l]) => [amount(l[t], unit), n])];
    const hit = s("g", { onpointermove: (e) => showTip(e, `Period ${t + 1}`, rows), onpointerleave: hideTip, onclick: () => { hideTip(); setPeriod(t + 1); }, style: "cursor:pointer" }, s("rect", { x: left + slot * t, y: 0, width: slot, height: height - foot, fill: "transparent" }));
    if (v != null && dots) hit.append(s("circle", { class: "bar" + off, cx, cy: y(v), r: 4.5 }));
    else if (v) {
      const up = v > 0, a = y(v), tall = Math.max(1, Math.abs(a - base)), r = Math.min(4, bw / 2, tall);
      hit.append(s("path", { class: "bar" + off, d: up ? `M${x} ${base}V${base - tall + r}q0 ${-r} ${r} ${-r}H${x + bw - r}q${r} 0 ${r} ${r}V${base}Z` : `M${x} ${base}V${base + tall - r}q0 ${r} ${r} ${r}H${x + bw - r}q${r} 0 ${r} ${-r}V${base}Z` }));
    }
    for (const [, l] of lines) if (l[t] != null) hit.append(s("line", { x1: cx - bw / 2 - 2, x2: cx + bw / 2 + 2, y1: y(l[t]), y2: y(l[t]), stroke: "var(--text)", "stroke-width": 1.6 }));
    g.append(hit);
    if (t % every === 0) g.append(label(cx, height - 4, t + 1, "", "middle"));
  });
  return h("div", { class: "chart" }, h("h3", {}, title), g);
}
// The best value and the bound after each round of the solver.
function boundsChart(rounds) {
  if (rounds.length < 2) return h("div", { class: "hint" }, "The chart appears after the second round.");
  const W = 560, H = 190, L = 66, R = 100, B = 22, last = rounds.length - 1;
  const values = rounds.flatMap((i) => [i.lower, i.upper]).filter((v) => v != null);
  let lo = Math.min(...values), hi = Math.max(...values);
  const pad = (hi - lo || Math.abs(hi) || 1) * 0.08;
  lo -= pad;
  hi += pad;
  const x = (k) => L + ((W - L - R) * k) / last, y = (v) => 8 + (H - B - 8) * (1 - (v - lo) / (hi - lo));
  const g = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Best value and bound after each round" });
  gridlines(g, ticks(lo, hi, 4), y, L, W - R);
  const line = (key, colour) => {
    const pts = rounds.map((i, k) => (i[key] == null ? null : [x(k), y(i[key])])).filter(Boolean);
    if (!pts.length) return null;
    g.append(s("path", { d: "M" + pts.join("L"), fill: "none", stroke: `var(${colour})`, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }),
      s("circle", { cx: pts.at(-1)[0], cy: pts.at(-1)[1], r: 4.5, fill: `var(${colour})`, stroke: "var(--panel)", "stroke-width": 2 }));
    return pts.at(-1);
  };
  const b = line("upper", "--s2"), a = line("lower", "--s1");
  if (a && b && Math.abs(a[1] - b[1]) > 15) g.append(label(a[0] + 10, a[1] + 4, "best value"), label(b[0] + 10, b[1] + 4, "bound"));
  rounds.forEach((_, k) => { if (k % Math.ceil(rounds.length / 12) === 0) g.append(label(x(k), H - 5, k, "", "middle")); });
  const cross = s("line", { y1: 8, y2: H - B, stroke: "var(--faint)", visibility: "hidden" });
  g.append(cross, s("rect", { x: L - 8, y: 0, width: W - L - R + 16, height: H - B, fill: "transparent",
    onpointermove: (e) => {
      const box = g.getBoundingClientRect(), k = Math.max(0, Math.min(last, Math.round((((e.clientX - box.left) / box.width) * W - L) / (W - L - R) * last))), i = rounds[k];
      cross.setAttribute("x1", x(k));
      cross.setAttribute("x2", x(k));
      cross.setAttribute("visibility", "visible");
      showTip(e, `Round ${k}`, [[fmt(i.lower), "best value", "--s1"], ...(i.upper == null ? [] : [[fmt(i.upper), "bound", "--s2"]])]);
    },
    onpointerleave: () => { hideTip(); cross.setAttribute("visibility", "hidden"); } }));
  return h("div", { class: "chart", style: "max-width:600px" }, h("div", { class: "legend" }, h("span", {}, h("i", { style: "background:var(--s1)" }), "Best value found"), h("span", {}, h("i", { style: "background:var(--s2)" }), "Bound: no plan can beat this")), g);
}
// A grade target's charts: one, or one per limit.
const gradeCharts = (r, i, title) => r.blends.filter((b) => b.name === i.name || b.name === i.name + " (min)" || b.name === i.name + " (max)")
  .map((b) => barChart(title + b.name.slice(i.name.length), b.grade, { dots: true, limits: { lowest: b.lower, highest: b.upper } }));
// Charts of the selected element, for the right panel.
function resultsFor(kind, i) {
  const r = shown();
  if (!r) return null;
  const unit = i.unit ?? "", of = (id) => find("materials", id)?.unit || "", out = [];
  if (kind === "destinations" && r.destinations[i.id]) out.push(barChart("Tonnes sent here", r.destinations[i.id], { unit: "t" }));
  if (kind === "outputs" && r.outputs[i.id]) out.push(barChart("Made", r.outputs[i.id], { unit: of(i.material) }));
  if (kind === "materials" && r.made[i.id]) {
    out.push(barChart("Made", r.made[i.id], { unit }), barChart("Used", r.used[i.id], { unit }));
    if (stored(i)) out.push(barChart("Held at the end of the period", r.held[i.id], { unit }));
  }
  if ((kind === "materials" || kind === "sinks") && r.contents?.[kind]?.[i.id]) {
    const tonnes = kind === "materials" ? r.made[i.id] : r.sinks[i.id];
    for (const [cid, v] of Object.entries(r.contents[kind][i.id])) {
      const c = find("contents", cid);
      if (c) out.push(barChart(`${c.name} ${kind === "sinks" ? "received" : "made"}`, v, { unit: c.unit || "" }), barChart(`${c.name} per ${kind === "sinks" ? "unit received" : `${unit || "unit"} made`}`, v.map((x, t) => (tonnes[t] > 1e-3 ? x / tonnes[t] : null)), { dots: true }));
    }
  }
  if (kind === "processes" && r.processes[i.id]) out.push(barChart("Taken in", r.processes[i.id], { unit: of(i.input) }));
  if (kind === "sinks" && r.sinks[i.id]) out.push(barChart("Received", r.sinks[i.id], { unit: of(spec.processes.find((p) => i.id in p.sinks)?.input) }));
  if (kind === "sinks") for (const b of spec.blends) if (b.sinks.includes(i.id)) out.push(...gradeCharts(r, b, b.name));
  if (kind === "resources" && r.resources[i.id]) out.push(barChart("Used, with its limit", r.resources[i.id], { unit, name: "used", limits: { limit: r.limits[i.id] } }));
  if (kind === "investments" && r.builds[i.id]) out.push(barChart("Share built", r.builds[i.id]));
  if (kind === "blends") out.push(...gradeCharts(r, i, "Average grade"));
  return out.length ? h("div", { class: "card results" }, out) : null;
}

// ---------------------------------------------------------------- the drawer
const currentStage = () => result?.data.result?.stages?.[result.stage];
const busy = () => job.status === "running" || job.status === "stopping";
const clock = () => (job.started ? `${Math.round((Date.now() - job.started) / 1000)} s` : "");
setInterval(() => {
  const c = $("#clock");
  if (c) c.textContent = clock();
  if (busy() && tab === "progress" && !job.iterations.length) renderDrawer();  // a hint may be due
}, 1000);

function setPeriod(t) {
  if (!result?.data.result) return;
  result.period = t;
  refreshResults();
}
function stopPlaying() { clearInterval(playing); playing = null; }
function play() {
  if (playing) { stopPlaying(); renderDrawer(); return; }
  const last = result.data.result.periods;
  playing = setInterval(() => {
    if (!result || result.period >= last) { stopPlaying(); renderDrawer(); } else setPeriod(result.period + 1);
  }, 1200);
  setPeriod(result.period >= last || !result.period ? 1 : result.period);
}
function openDrawer(open) {
  const d = $("#drawer"), was = !d.classList.contains("closed");
  d.classList.toggle("closed", !open);
  syncFocus();
  if (was !== open) requestAnimationFrame(() => spec && fit());
}
// The height of the open drawer's contents: what was asked for, as far as it
// leaves room for the drawing.
(() => {
  const USUAL = 272, LEAST = 90, DRAWING = 130, grip = $("#grip");
  const asked = Number(store.get("studio-pane"));
  let want = asked >= LEAST ? asked : USUAL, start = null;
  const most = () => Math.max(LEAST, $("#mid").offsetHeight + $("#body").offsetHeight - DRAWING);
  const height = () => Math.round(Math.max(LEAST, Math.min(most(), want)));
  function apply() {
    const now = height(), root = document.documentElement.style;
    grip.setAttribute("aria-valuemin", LEAST);
    grip.setAttribute("aria-valuemax", Math.round(most()));
    grip.setAttribute("aria-valuenow", now);
    if (root.getPropertyValue("--pane") === now + "px") return;
    root.setProperty("--pane", now + "px");
    if (spec && !$("#drawer").classList.contains("closed")) fit();
  }
  function ask(v, keep = true) {
    want = v;
    want = height();
    apply();
    if (keep) store.set("studio-pane", want);
  }
  grip.onpointerdown = (e) => {
    if (e.button) return;
    grip.setPointerCapture(e.pointerId);
    start = { y: e.clientY, height: height() };
    grip.classList.add("on");
  };
  grip.onpointermove = (e) => { if (start) ask(start.height + start.y - e.clientY, false); };
  grip.onlostpointercapture = () => {
    if (start && height() !== start.height) store.set("studio-pane", want);
    start = null;
    grip.classList.remove("on");
  };
  grip.ondblclick = () => ask(USUAL);
  grip.onkeydown = (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const v = { ArrowUp: height() + 20, ArrowDown: height() - 20, Home: LEAST, End: most() }[e.key];
    if (v !== undefined) { e.preventDefault(); ask(v); }
  };
  // The room changes with the window and with the rows above the contents.
  const watch = new ResizeObserver(apply);
  for (const id of ["#bar", "#timeline"]) watch.observe($(id));
  addEventListener("resize", apply);
  apply();
})();
function refreshResults() {
  draw();
  // Not while something is being typed on the right.
  if (!$("#right").contains(document.activeElement)) renderRight();
  renderDrawer();
}
// ---------------------------------------------------------------- the period shown
// What happens in period t (0: all of them), for the timeline and its tip.
function periodFacts(t) {
  const r = currentStage(), p = result.data.problem, of = (v) => (t ? v[t - 1] : sum(v));
  const builds = [];
  for (const [id, shares] of Object.entries(r.builds)) {
    const share = of(shares), name = p.investments.find((i) => i.id === id)?.name || id;
    if (share > 0.001) builds.push(share > 0.999 ? name : `${Math.round(share * 100)}% of ${name}`);
  }
  return { dug: amount(of(r.mined), "t"), value: short(of(r.discounted_value)), builds };
}
const periodName = (t) => (t ? `Period ${t}` : "All periods");
// Made once and then updated, so it can be dragged while the rest is redrawn.
const timeline = (() => {
  const last = () => result.data.result.periods;
  const pick = (t) => {
    t = Math.max(0, Math.min(last(), t));
    if (playing) { stopPlaying(); renderDrawer(); }
    if (t !== result.period) setPeriod(t);
  };
  const playButton = h("button", { class: "btn small play", onclick: () => play() });
  const menu = h("select", { "aria-label": "Period shown", onchange: () => pick(Number(menu.value)) });
  const readout = h("div", { class: "readout" });
  const under = (e) => {  // the period at the pointer
    const all = [...track.children];
    const k = all.findIndex((c) => e.clientX < c.getBoundingClientRect().right);
    return k < 0 ? all.length - 1 : k;
  };
  const tipAt = (e) => {
    const t = under(e), f = periodFacts(t);
    showTip(e, periodName(t), [[f.dug, "dug"], [f.value, "discounted value"], ...f.builds.map((b) => [b, "built"])]);
  };
  const track = h("div", {
    class: "track", role: "slider", tabindex: 0, "aria-label": "Period shown", "aria-valuemin": 0,
    onpointerdown: (e) => { if (e.button) return; track.setPointerCapture(e.pointerId); pick(under(e)); },
    onpointermove: (e) => { tipAt(e); if (track.hasPointerCapture(e.pointerId)) pick(under(e)); },
    onpointerleave: hideTip,
    onpointercancel: hideTip,
    onkeydown: (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const t = { ArrowRight: result.period + 1, ArrowUp: result.period + 1, ArrowLeft: result.period - 1, ArrowDown: result.period - 1, Home: 0, End: last() }[e.key];
      if (t !== undefined) { e.preventDefault(); pick(t); }
    },
  });
  let drawn = null;
  const thin = () => {  // number as many periods as there is room for
    const cells = [...track.children].slice(1), room = cells[0]?.getBoundingClientRect().width || 0;
    const every = [1, 2, 5, 10, 20, 50, 100].find((k) => k * room >= 22) || 100;
    cells.forEach((c, i) => {
      c.classList.toggle("quiet", every > 1 && (i + 1) % every !== 0 && i > 0);
      // The number shown covers those right beside it.
      c.classList.toggle("near", result.period > 0 && i + 1 !== result.period && Math.abs(i + 1 - result.period) * room < 24);
    });
  };
  new ResizeObserver(() => drawn && thin()).observe(track);
  function fill(r) {
    const most = Math.max(...r.mined, 1e-9);
    track.replaceChildren(h("div", { class: "cell all" }, h("div", { class: "col" }), h("i", { class: "dot" }), h("span", {}, "All")),
      ...r.mined.map((v, k) => h("div", { class: "cell" },
        h("div", { class: "col" }, periodFacts(k + 1).builds.length > 0 && h("b", { class: "build" }), h("div", { class: "fill", style: `height:${v > 0 ? Math.max(4, (v / most) * 100) : 0}%` })),
        h("i", { class: "dot" }), h("span", {}, k + 1))));
    menu.replaceChildren(...Array.from({ length: last() + 1 }, (_, t) => h("option", { value: t }, periodName(t))));
    track.setAttribute("aria-valuemax", last());
    drawn = r;
    thin();
  }
  return function () {
    const box = $("#timeline"), r = currentStage(), was = !box.hidden;
    box.hidden = !r;
    if (was !== !!r) requestAnimationFrame(() => spec && fit());
    if (!r) { drawn = null; return; }
    if (!box.firstChild) box.append(playButton, menu, track, readout);
    if (drawn !== r) fill(r);
    else thin();
    const t = result.period, f = periodFacts(t);
    playButton.textContent = playing ? "Pause" : "▶ Play";
    menu.value = t;
    [...track.children].forEach((c, k) => c.classList.toggle("now", k === t));
    track.classList.toggle("one", t > 0);
    const line = [`${f.dug} dug`, `discounted value ${f.value}`];
    track.setAttribute("aria-valuenow", t);
    track.setAttribute("aria-valuetext", [periodName(t), ...line, ...f.builds.map((b) => `builds ${b}`)].join(", "));
    readout.replaceChildren(h("div", {}, h("b", {}, f.dug), " dug"), h("div", {}, h("b", {}, f.value), " discounted value"),
      f.builds.length > 0 && h("div", { class: "builds", title: f.builds.join(", ") }, "Builds " + f.builds.join(", ")) || "");
  };
})();
function renderDrawer() {
  document.body.classList.toggle("results", !!shown());
  const bar = $("#bar"), body = $("#body"), closed = $("#drawer").classList.contains("closed");
  const stages = Object.keys(result?.data.result?.stages || {});
  const tabs = [["summary", "Results"], ["progress", "Progress"], ["table", "Table"], ["log", "Log"], ["runs", "Past runs"]];
  const pickTab = (k) => { tab = k; openDrawer(true); if (k === "runs") runs = null; renderDrawer(); };
  const page = stages.length && `/runs/${encodeURIComponent(result.run)}/${currentStage().page}`;
  bar.replaceChildren(...[
    h("button", { class: "btn quiet small", "aria-label": closed ? "Open the results" : "Close the results", onclick: () => { openDrawer(closed); renderDrawer(); } }, closed ? "▴" : "▾"),
    h("div", { class: "tabs" }, tabs.map(([k, t]) => h("button", { class: "btn small", "aria-pressed": String(!closed && tab === k), onclick: () => pickTab(k) }, t))),
    busy() && h("div", { class: "progress" }, h("span", { class: "spin" }), job.stage || "Working", h("span", { id: "clock", class: "hint flat" }, clock())),
    stages.length > 0 && h("div", { class: "seg" }, stages.map((k) => h("button", { "aria-pressed": String(result.stage === k), onclick: () => { result.stage = k; result.show = true; refreshResults(); } }, STAGE[k]))),
    result?.stale && result.show && h("span", { class: "stale" }, "The problem has changed since this run"),
    h("span", { class: "grow" }),
    page && h("a", { class: "btn small", href: page, target: "_blank", rel: "noopener", onclick: (e) => { if (appWindows) { e.preventDefault(); openWindow(page); } } }, "3D Plan"),
    stages.length > 0 && h("button", { class: "btn small", onclick: () => { result.show = !result.show; refreshResults(); } }, result.show ? "Hide flows" : "Show flows"),
  ].filter(Boolean));
  timeline();
  if (closed) return;
  const top = body.scrollTop, left = body.scrollLeft, atEnd = body.scrollHeight - top - body.clientHeight < 40;
  body.replaceChildren({ summary: summaryTab, progress: progressTab, table: tableTab, log: logTab, runs: runsTab }[tab]());
  body.scrollLeft = left;
  body.scrollTop = tab === "log" && atEnd ? body.scrollHeight : top;
}
const nothing = (t) => h("div", { class: "hint flat" }, t);
function emptyText() {
  if (busy()) return "Solving. The LP's results show up first, then the schedule's.";
  if (job.status === "failed") return "The solve failed. The Log tab says why.";
  return "Press Solve to see results here.";
}
function summaryTab() {
  const r = currentStage();
  if (!r) return nothing(emptyText());
  const d = result.data.result, gap = r.bound == null ? null : (r.bound - r.value) / Math.abs(r.bound || 1), fractions = result.stage === "lp" && d.problem.investments.length;
  const tile = (k, v, n) => h("div", { class: "tile" }, h("div", { class: "k" }, k), h("div", { class: "v" }, v), n && h("div", { class: "n" }, n));
  // A rough LP can break its limits a little, and so pass its own bound.
  const percent = (x) => (x < 5e-6 ? "0%" : `${(x * 100).toFixed(x < 0.001 ? 4 : 2)}%`);
  const gapTile = gap == null ? null : gap < -1e-5
    ? tile("Above the bound by", percent(-gap), `No plan can really beat ${short(r.bound)}. This run was rough and broke some limits a little${r.violation ? ` (by up to ${short(r.violation)})` : ""}. Use Accurate for exact numbers.`)
    : tile("Below the bound by", percent(Math.max(0, gap)), `No plan can beat ${short(r.bound)}`);
  const blocksTile = (p) => tile("Blocks planned with", `${short(p.kept)} of ${short(p.blocks)}`, p.why ? `None left out: ${p.why}` : p.needed ? `The rest can never pay. ${short(p.needed)} stay because they, or blocks below them, could help meet a minimum, a grade target or a ratio` : "The rest can never pay");
  const agrees = r.highs != null && Math.abs(r.highs - r.value) / Math.abs(r.highs || 1) < 1e-3;
  const limited = Object.entries(r.resources).filter(([id]) => find("resources", id) && r.limits[id].some((v) => v)).slice(0, 4);
  const plans = d.tries?.length > 0 && h("div", { style: "margin-top:14px" }, h("h3", {}, "Build plans"), h("table", { class: "data" },
    h("tr", {}, ["Plan", "Schedule", "LP", "Bound"].map((t) => h("th", {}, t))),
    d.tries.map((t) => h("tr", {}, h("td", {}, t.pattern), h("td", {}, t.value == null ? "–" : short(t.value)), h("td", {}, t.lp == null ? "not solved" : short(t.lp)), h("td", {}, short(t.bound))))));
  return h("div", { class: "sumgrid" },
    h("div", {}, tile("Discounted value", short(r.value), fractions ? "Plants can be part built here" : r.builds_text), gapTile, tile("Solve time", `${d.seconds} s`), d.pit && blocksTile(d.pit), r.highs != null && tile("HiGHS agrees", agrees ? "Yes" : "No", `It found ${short(r.highs)}`)),
    h("div", {}, barChart("Discounted value by period", r.discounted_value, { width: 420, height: 150 }), plans),
    h("div", {}, limited.length ? limited.map(([id, v]) => barChart(`${find("resources", id).name} used, with its limit`, v, { unit: find("resources", id).unit, limits: { limit: r.limits[id] }, height: 92, name: "used" })) : barChart("Tonnes dug", r.mined, { unit: "t" })));
}
function progressTab() {
  const live = job.iterations.length > 0, rounds = live ? job.iterations.filter((i) => i.solve === job.iterations.at(-1).solve) : result?.data.result?.history || [];
  if (!rounds.length && busy() && (Date.now() - job.started) / 1000 > 45) return nothing("The first round is taking long. That is normal for a big pit. If it never ends, check your minimums and grade targets: the solver keeps trying when no plan can meet them.");
  if (!rounds.length) return nothing(busy() ? "Getting ready…" : emptyText());
  return h("div", {}, h("h3", {}, live ? rounds[0].solve : "LP"), boundsChart(rounds));
}
// Rows for the table: [name, values], or [name] for a heading.
function tableRows() {
  const r = currentStage(), p = result.data.problem, rows = [];
  const item = (k, id) => p[k].find((i) => i.id === id), name = (k, id) => item(k, id)?.name || id, unit = (id) => item("materials", id)?.unit || "units";
  const add = (group, list) => { if (list.length) rows.push([group], ...list); };
  add("Pit", [["Dug, t", r.mined], ...Object.entries(r.destinations).map(([id, v]) => [`${name("destinations", id)}, t`, v])]);
  add("Materials", Object.keys(r.made).flatMap((id) => [[`${name("materials", id)} made, ${unit(id)}`, r.made[id]], [`${name("materials", id)} used, ${unit(id)}`, r.used[id]], ...(stored(item("materials", id)) ? [[`${name("materials", id)} held, ${unit(id)}`, r.held[id]]] : [])]));
  const held = (kind, id, word) => Object.entries(r.contents?.[kind]?.[id] || {}).map(([cid, v]) => [`${item("contents", cid)?.name || cid} in ${name(kind, id)}${word}, ${item("contents", cid)?.unit || "units"}`, v]);
  add("Contents", [...Object.keys(r.made).flatMap((id) => held("materials", id, " made")), ...Object.keys(r.sinks).flatMap((id) => held("sinks", id, ""))]);
  add("Processing and transportation", Object.entries(r.processes).map(([id, v]) => [`${name("processes", id)}, ${unit(item("processes", id)?.input)} in`, v]));
  add("Sinks", Object.entries(r.sinks).map(([id, v]) => [name("sinks", id), v]));
  add("Resources", Object.entries(r.resources).flatMap(([id, v]) => [[`${name("resources", id)} used, ${item("resources", id)?.unit || "units"}`, v], ...(r.limits[id].some((x) => x != null) ? [[`${name("resources", id)} limit`, r.limits[id]]] : [])]));
  add("Average grades", r.blends.map((b) => [b.name, b.grade]));
  add("Share built", Object.entries(r.builds).map(([id, v]) => [name("investments", id), v]));
  add("Money", [["Pit", r.pit_value], ["Network", r.network_value], ["Capital, discounted", r.capital], ["Total, discounted", r.discounted_value]]);
  return rows;
}
function tableTab() {
  if (!currentStage()) return nothing(emptyText());
  const n = result.data.result.periods, rows = tableRows(), mark = (t) => (result.period === t + 1 ? "now" : "");
  const csv = () => {
    const quote = (v) => (/[",\n]/.test(v) ? `"${String(v).replace(/"/g, '""')}"` : v);
    const lines = [["", ...Array.from({ length: n }, (_, t) => `period ${t + 1}`)], ...rows.map(([a, v]) => [a, ...(v || []).map((x) => x ?? "")])];
    download(`${result.run}_${result.stage}.csv`, lines.map((l) => l.map(quote).join(",")).join("\n"), "text/csv");
  };
  return h("div", {}, h("button", { class: "btn small", onclick: csv, style: "margin-bottom:8px" }, "Download as CSV"), h("table", { class: "data" },
    h("tr", {}, h("th", {}, "Period"), Array.from({ length: n }, (_, t) => h("th", { class: mark(t) }, String(t + 1)))),
    rows.map(([a, v]) => (v ? h("tr", {}, h("td", {}, a), v.map((x, t) => h("td", { class: mark(t) }, fmt(x)))) : h("tr", { class: "group" }, h("td", { colspan: n + 1 }, a))))));
}
function logTab() {
  const log = job.run && (!result || job.run === result.run || busy()) ? job.lines.join("\n") : result?.data.log || "";
  return log ? h("pre", { id: "log" }, log) : nothing("The solver's messages show up here.");
}
function runsTab() {
  if (!runs) {
    api("/api/runs").then((r) => { runs = r.runs; }, (e) => { runs = []; toast(e.message); }).then(() => { if (tab === "runs") renderDrawer(); });
    return nothing("Loading…");
  }
  if (!runs.length) return nothing("No runs yet.");
  return h("table", { class: "data" }, h("tr", {}, ["Problem", "When", "Result", "Value", "Below the bound", ""].map((t) => h("th", {}, t))),
    runs.map((r) => h("tr", {}, h("td", {}, r.name), h("td", {}, new Date(r.time * 1000).toLocaleString()), h("td", {}, (r.stage ? STAGE[r.stage] : "none") + (r.status === "done" ? "" : ` (${r.status})`)), h("td", {}, r.value == null ? "–" : fmt(r.value)), h("td", {}, r.value == null ? "–" : `${(((r.bound - r.value) / Math.abs(r.bound || 1)) * 100).toFixed(2)}%`), h("td", {}, h("button", { class: "btn small", onclick: () => openRun(r.run) }, "Open")))));
}
async function openRun(run) {
  try {
    const data = await api("/api/run" + query({ run }));
    if (bare(normalise(clone(data.problem))) !== bare(spec)) {
      remember(JSON.stringify(spec));
      spec = normalise(clone(data.problem));
      sel = null;
      await loadPit();
      changed(true);
      toast("Opened that run's problem. Undo brings yours back.");
    }
    showRun(data);
    if (!data.result) { tab = "log"; renderDrawer(); }
  } catch (e) { toast(e.message); }
}
function showRun(data) {
  stopPlaying();
  data.problem = normalise(data.problem);
  if (data.result) data.result.problem = normalise(data.result.problem);
  const stages = Object.keys(data.result?.stages || {}), again = result?.run === data.run;
  result = { run: data.run, data, stage: stages.at(-1), period: again ? result.period : 0, show: stages.length > 0, stale: bare(data.problem) !== bare(spec) };
  if (!again && stages.length) tab = "summary";
  openDrawer(true);
  refreshResults();
}

// ---------------------------------------------------------------- solving
async function solve() {
  if (job.status === "stopping") return;
  try {
    if (job.status === "running") { job.status = "stopping"; renderTop(); await api("/api/stop", {}); return; }
    const { run } = await api("/api/solve", spec);
    follow(run);
    tab = "progress";
    openDrawer(true);
    renderDrawer();
  } catch (e) { toast(e.message); }
}
// Listen to a run. again: pick up where a dropped connection left off.
function follow(run, again = false) {
  job.source?.close();
  if (!again) job = { status: "running", run, stage: "Starting", lines: [], iterations: [], started: Date.now(), next: 0, source: null };
  renderTop();
  const source = (job.source = new EventSource("/api/events" + query({ run, from: job.next })));
  source.onmessage = async (message) => {
    const d = JSON.parse(message.data);
    let news = false;
    job.next = d.next;
    for (const line of d.lines) {
      if (!line.startsWith("@@")) { job.lines.push(line); continue; }
      const e = JSON.parse(line.slice(2));
      if (e.event === "stage") job.stage = e.name;
      else if (e.event === "failed") toast(e.message);
      else if (e.event === "result") news = true;
      else if (e.event === "iteration") {
        if (e.iteration === 0) job.iterations = job.iterations.filter((i) => i.solve !== e.solve);
        job.iterations.push(e);
      }
    }
    const ended = d.status !== "running" && d.status !== "stopping";
    if (ended) { source.close(); job.status = d.status; job.stage = ""; runs = null; }
    renderTop();
    if (d.lines.length || ended) renderDrawer();
    if (news || ended) {
      try {
        const data = await api("/api/run" + query({ run }));
        if (data.result) showRun(data);
      } catch (e) { toast(e.message); }
    }
    if (ended && d.status === "stopped") toast("Stopped.");
    if (ended && d.status === "failed") { tab = "log"; openDrawer(true); renderDrawer(); toast("The solve failed. The log says why."); }
  };
  source.onerror = () => {
    source.close();
    if (job.source !== source || !busy()) return;
    setTimeout(async () => {
      try {
        if ((await api("/api/state")).run !== run) throw new Error();
        follow(run, true);
      } catch {
        job.status = "failed";
        job.stage = "";
        toast("Lost touch with Motherlode.");
        renderTop();
        renderDrawer();
      }
    }, 1500);
  };
}
