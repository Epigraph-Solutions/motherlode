// SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
// SPDX-License-Identifier: AGPL-3.0-only
"use strict";
// The drawing: where things are, how they look, and the mouse.

let view = { k: 0.8, x: 20, y: 20 };
const svg = $("#svg");
let world;

// ---------------------------------------------------------------- geometry
const SIZE = { pit: [204, 138], destinations: [250, 80], processes: [244, 78], sinks: [112, 84], pill: [128, 90], heap: [130, 98] };

function nodeOf(kind, id) {
  const item = kind === "pit" ? spec.pit : find(kind, id);
  if (!item) return null;
  const heap = kind === "materials" && stored(item);
  const [w, height] = kind === "materials" ? SIZE[heap ? "heap" : "pill"] : SIZE[kind];
  return { kind, id: kind === "pit" ? null : id, item, x: item.x ?? 0, y: item.y ?? 0, w, h: height, heap };
}
const allNodes = () => [nodeOf("pit"), ...NODES.flatMap((k) => spec[k].map((i) => nodeOf(k, i.id)))];
const midY = (n) => n.y + n.h / 2, midX = (n) => n.x + n.w / 2;

// Where a line meets a node's outline, `off` pixels from the side's middle.
function sidePoint(n, side, off) {
  if (side === "top") return n.heap ? [midX(n) + off * 0.15, n.y + Math.abs(off) * 0.2] : [midX(n) + off, n.y];
  if (side === "bottom") return [midX(n) + off, n.y + n.h];
  let y = midY(n) + off, inset = 0;
  if (n.heap) { y = n.y + n.h * 0.68 + off * 0.6; inset = (n.w / 2) * (1 - (y - n.y) / n.h); }
  else if (n.kind === "materials") { const r = n.h / 2; inset = r - Math.sqrt(Math.max(0, r * r - off * off)); }
  else if (n.kind === "pit") inset = ((y - n.y) / n.h) * n.w * 0.165;
  return side === "left" ? [n.x + inset, y] : [n.x + n.w - inset, y];
}

// Every line in the drawing.
function edges() {
  const out = [];
  const add = (type, from, to, item, pick, more) => {
    const a = nodeOf(...from), b = nodeOf(...to);
    if (more?.opt && !more.opt.length) more = { ...more, opt: null };
    if (a && b) out.push({ type, from: from.join("/"), to: to.join("/"), a, b, item, pick, ...more });
  };
  for (const d of spec.destinations) add("dig", ["pit"], ["destinations", d.id], d, { kind: "destinations", id: d.id });
  for (const o of spec.outputs) {
    const d = find("destinations", o.destination);
    add("yield", ["destinations", o.destination], ["materials", o.material], o, { kind: "outputs", id: o.id }, { opt: d && capitalOf("destinations", d) });
  }
  for (const p of spec.processes) {
    const link = (to, id) => ({ kind: "link", process: p.id, to, id });
    const opt = capitalOf("processes", p), me = ["processes", p.id];
    if (!blank(p.input)) add("feed", ["materials", p.input], me, p, link("input", p.input));
    for (const m of Object.keys(p.outputs)) add("make", me, ["materials", m], p, link("outputs", m), { opt });
    for (const k of Object.keys(p.sinks)) add("sell", me, ["sinks", k], p, link("sinks", k), { opt });
  }
  return out;
}
function bend([x0, y0], [x1, y1], flat) {
  if (flat) { const c = Math.max(30, (x1 - x0) / 2); return [[x0, y0], [x0 + c, y0], [x1 - c, y1], [x1, y1]]; }
  const c = Math.max(34, Math.abs(y1 - y0) * 0.45) * (y1 < y0 ? -1 : 1);
  return [[x0, y0], [x0, y0 + c], [x1, y1 - c], [x1, y1]];
}
const toPath = (c) => `M${c[0]}C${c[1]} ${c[2]} ${c[3]}`;
function along(c, t) {
  const u = 1 - t, f = (i) => u * u * u * c[0][i] + 3 * u * u * t * c[1][i] + 3 * u * t * t * c[2][i] + t * t * t * c[3][i];
  return [f(0), f(1)];
}
// Give each line its curve: left to right where there is room, else over the
// top or bottom. Several products to the right share a trunk and a dot.
function route(list) {
  for (const e of list) {
    e.flat = e.a.x + e.a.w + 24 < e.b.x;
    const up = midY(e.b) < midY(e.a);
    e.sides = e.flat ? ["right", "left"] : up ? ["top", "bottom"] : ["bottom", "top"];
  }
  const groups = {};
  for (const e of list) if ((e.type === "yield" || e.type === "make") && e.flat) (groups[e.from] ||= []).push(e);
  for (const g of Object.values(groups)) {
    if (g.length < 2) continue;
    const n = g[0].a, mean = sum(g.map((e) => midY(e.b))) / g.length;
    const gap = Math.min(...g.map((e) => e.b.x)) - n.x - n.w;
    const dot = { x: n.x + n.w + Math.min(74, gap * 0.45), y: midY(n) + Math.max(-60, Math.min(60, (mean - midY(n)) * 0.3)) };
    g.forEach((e, i) => { e.dot = dot; e.first = i === 0; });
  }
  const ends = {};
  const other = (e, n) => (e.dot ? [e.dot.x, e.dot.y] : [midX(n), midY(n)]);
  for (const e of list) {
    if (!e.dot || e.first) (ends[e.from + e.sides[0]] ||= []).push({ e, end: "p0", n: e.a, side: e.sides[0], far: other(e, e.b) });
    (ends[e.to + e.sides[1]] ||= []).push({ e, end: "p1", n: e.b, side: e.sides[1], far: other(e, e.a) });
  }
  for (const g of Object.values(ends)) {
    const flat = g[0].side === "left" || g[0].side === "right", n = g[0].n;
    g.sort((a, b) => a.far[flat ? 1 : 0] - b.far[flat ? 1 : 0]);
    const room = flat ? Math.min(n.h * 0.5, 24 * (g.length - 1)) : Math.min(n.w * 0.5, 46 * (g.length - 1));
    g.forEach((x, i) => { x.e[x.end] = sidePoint(n, x.side, g.length > 1 ? (room * i) / (g.length - 1) - room / 2 : 0); });
  }
  for (const e of list) {
    if (e.first) e.trunk = bend(e.p0, [e.dot.x, e.dot.y], true);
    e.curve = e.dot ? bend([e.dot.x, e.dot.y], e.p1, true) : bend(e.p0, e.p1, e.flat);
  }
  return list;
}
// A dashed box round what uses a resource. One that would swallow a node
// that isn't part of the plant ("stray") isn't drawn.
function boxes() {
  const out = [];
  for (const r of spec.resources) {
    if (!r.box) continue;
    const inside = ["destinations", "processes"].flatMap((k) => spec[k].filter((i) => r.id in i.use).map((i) => nodeOf(k, i.id)));
    if (!inside.length) continue;
    const mine = new Set(inside.map((n) => n.kind + n.id)), key = [...mine].sort().join();
    // Resources used by the same things share a box.
    const twin = out.find((b) => b.key === key);
    if (twin) { twin.more++; continue; }
    out.push({ r, inside, mine, key, more: 0 });
  }
  for (const b of out) {
    // Leave room round the boxes this one holds.
    const { inside, mine } = b, pad = 26 * out.filter((o) => o !== b && o.mine.size < mine.size && [...o.mine].every((k) => mine.has(k))).length;
    const x0 = Math.min(...inside.map((n) => n.x)) - 17 - pad / 2, x1 = Math.max(...inside.map((n) => n.x + n.w)) + 17 + pad / 2;
    const y0 = Math.min(...inside.map((n) => n.y)) - 40 - pad, y1 = Math.max(...inside.map((n) => n.y + n.h)) + 25 + pad / 2;
    const stray = allNodes().some((n) => !mine.has(n.kind + n.id) && midX(n) > x0 && midX(n) < x1 && midY(n) > y0 && midY(n) < y1);
    Object.assign(b, { x0, y0, x1, y1, stray });
  }
  return out;
}
// Put a new node where Tidy up would, or as near there as it fits, and leave
// every other node where it is.
function placeNew({ kind, id }) {
  const ideal = clone(spec);
  tidy(ideal);
  const { x, y } = ideal[kind].find((i) => i.id === id), me = nodeOf(kind, id);
  // A node and the captions under it.
  const room = (n) => ({ x0: n.x, y0: n.y - 40, x1: n.x + n.w, y1: n.y + n.h + (n.kind === "pit" ? 110 : n.heap ? 85 : 50) });
  const taken = [...allNodes().filter((n) => n.kind !== kind || n.id !== id).map(room), ...boxes().filter((b) => !b.mine.has(kind + id))];
  const free = ([nx, ny]) => {
    const a = room({ ...me, x: nx, y: ny });
    return !taken.some((b) => a.x0 < b.x1 + 20 && a.x1 > b.x0 - 20 && a.y0 < b.y1 && a.y1 > b.y0);
  };
  // Moving up or down is preferred to leaving the column.
  const spots = [];
  for (let i = -8; i <= 8; i++) for (let j = -100; j <= 100; j++) spots.push([x + i * 60, y + j * 20]);
  const far = ([nx, ny]) => Math.hypot((nx - x) * 3, ny - y);
  const [nx, ny] = spots.sort((a, b) => far(a) - far(b)).find(free) || [x, y];
  Object.assign(me.item, { x: Math.round(nx), y: Math.round(ny) });
}
// Arrange a problem in columns, plants together, each node near what feeds it.
function tidy(p) {
  const plant = (i) => p.resources.find((r) => r.box && r.id in i.use);
  // Processes sharing a plant with destinations (reclaims) sit with them.
  const beside = p.processes.filter((x) => { const r = plant(x); return r && p.destinations.some((d) => r.id in d.use); });
  const plain = p.destinations.filter((d) => !plant(d)), half = Math.ceil(plain.length / 2);
  const column = [
    ...plain.slice(0, half).map((i) => ({ i, box: null })),
    ...p.resources.filter((r) => r.box).flatMap((r) => [...p.destinations, ...beside].filter((i) => plant(i) === r).map((i) => ({ i, box: r }))),
    ...plain.slice(half).map((i) => ({ i, box: null })),
  ];
  let y = 60, last = null;
  column.forEach(({ i, box }, k) => {
    if (box !== last) y += k ? 46 : 36;
    i.x = 360;
    i.y = y;
    y += 138;
    last = box;
  });
  const height = Math.max(y - 60, 500), middle = (i) => (i ? (i.y ?? 0) + 40 : 60 + height / 2);
  const mean = (ys) => (ys.length ? sum(ys) / ys.length : 60 + height / 2);
  const stack = (items, want, gap, tall, x) => {
    const order = items.map((i) => ({ i, y: want(i) })).sort((a, b) => a.y - b.y);
    let low = 60;
    for (const o of order) { o.y = Math.max(low, o.y - tall / 2); low = o.y + gap; }
    const over = order.length ? Math.max(0, order.at(-1).y + tall - 60 - height) : 0;
    let floor = 60;
    for (const o of order) { o.i.x = x; o.i.y = Math.round(Math.max(floor, o.y - over / 2)); floor = o.i.y + gap; }
  };
  const at = (kind, id) => p[kind].find((i) => i.id === id);
  // What processing makes goes in a column further on.
  const level = {}, makers = (m) => p.processes.filter((x) => x.role === "processing" && m.id in x.outputs && !beside.includes(x));
  for (const m of p.materials) level[m.id] = 0;
  for (const _ of p.materials) for (const m of p.materials) {
    const from = p.outputs.some((o) => o.material === m.id) ? [] : makers(m).map((x) => level[x.input] ?? 0);
    level[m.id] = Math.min(p.materials.length, from.length ? 1 + Math.max(...from) : 0);
  }
  const deep = Math.max(0, ...Object.values(level));
  for (let n = 0; n <= deep; n++) {
    const here = p.processes.filter((x) => !beside.includes(x) && (level[x.input] ?? 0) === n);
    stack(p.materials.filter((m) => level[m.id] === n), (m) => mean([
      ...p.outputs.filter((o) => o.material === m.id).map((o) => middle(at("destinations", o.destination))),
      ...beside.filter((x) => m.id in x.outputs).map(middle), ...(n ? makers(m).map(middle) : [])]), 205, 100, 790 + 840 * n);
    stack(here, (x) => {
      // Near its input, leaning towards what it makes.
      const makes = Object.keys(x.outputs).filter((m) => level[m] <= n).map((m) => middle(at("materials", m))), from = middle(at("materials", x.input));
      return makes.length ? from * 0.7 + mean(makes) * 0.3 : from;
    }, 145, 78, 1060 + 840 * n);
  }
  stack(p.sinks, (k) => mean(p.processes.filter((x) => k.id in x.sinks).map(middle)), 130, 84, 1360 + 840 * deep);
  p.pit.x = 20;
  p.pit.y = Math.max(60, 60 + height / 2 - 110);
}

// ---------------------------------------------------------------- results on the drawing
const shown = () => (result && result.show ? result.data.result?.stages?.[result.stage] : null);
function now(series, last = false) {  // in the period shown, or over all of them
  if (!series) return null;
  if (result.period) return series[result.period - 1] ?? null;
  return last ? series.at(-1) : sum(series);
}
function rateOf(p, to, id) {
  const v = p[to][id], key = `processes/${p.id}/${to}:${id}`;
  return typeof v === "number" ? v : blank(v) ? 1 : result?.data.result?.numbers?.[key] ?? check.numbers[key] ?? 0;
}
// Grades of what is in a material or sink, e.g. "Fe 55%", in the period shown.
function gradesOf(kind, id, tonnes, unit) {
  const held = shown()?.contents?.[kind]?.[id] || {};
  return spec.contents.filter((c) => held[c.id] && now(tonnes) > 1e-3).map((c) => `${c.name} ${gradeText(now(held[c.id]) / now(tonnes), c, unit)}`).join(" · ");
}
const gradeText = (g, c, unit) => (c.unit && c.unit === unit ? `${fmt(g * 100, 3)}%` : `${fmt(g, 3)} ${c.unit || "units"}/${unit || "unit"}`);
// The share of each content a step keeps, as typed, e.g. " · 50% Fe".
function keptText(p, id) {
  return spec.contents.map((c) => [c, p.rates[id]?.[c.id]?.[c.id]]).filter(([c, v]) => typeof v === "number" && Object.keys(p.rates[id][c.id]).length === 1).map(([c, v]) => ` · ${fmt(v * 100, 3)}% ${c.name}`).join("");
}
function flowOf(e) {
  const r = shown();
  if (!r) return null;
  if (e.type === "dig") return r.destinations[e.item.id];
  if (e.type === "yield") return r.outputs[e.item.id];
  const x = r.processes[e.item.id];
  if (e.type === "feed" || !x) return x;
  if (e.type === "make" && Object.keys(e.item.rates[e.b.id]?.[""] || {}).length) return null;  // its tonnes depend on contents
  const rate = rateOf(e.item, e.type === "make" ? "outputs" : "sinks", e.b.id);
  return x.map((v) => v * rate);
}
function flowUnit(e) {
  if (e.type === "dig") return "t";
  return (e.b.kind === "materials" ? e.b.item.unit : find("materials", e.item.input)?.unit) || "";
}
function builtShare(capital) {  // of these investments, by the period shown
  const r = shown();
  if (!r) return 0;
  const shares = capital.filter((i) => r.builds[i.id])
    .map((i) => sum(result.period ? r.builds[i.id].slice(0, result.period) : r.builds[i.id]));
  const most = Math.max(0, ...shares);
  return most > 0.001 ? most : 0;
}

// ---------------------------------------------------------------- drawing
const COLOUR = { dig: "pit-line", yield: "dest-line", feed: "mat-line", make: "proc-line", sell: "proc-line" };
// Arrows out of processing are orange, like its blocks.
const colourOf = (e, part = "line") => (e.a.item.role === "processing" ? "work-" + part : e.opt ? "opt-" + part : COLOUR[e.type]);
// A formula, shortened: where(test, a, 0) shows as a.
const pretty = (f) => String(f ?? "").trim().replace(/^where\(.+?,\s*([^()]+),\s*0\)$/, "$1").replace(/\s*\*\s*/g, "·").replace(/-/g, "−");
const label = (x, y, str, cls, anchor) => s("text", { x, y, class: cls, "text-anchor": anchor }, String(str));
const same = (a, b) => !!a && !!b && JSON.stringify(a) === JSON.stringify(b);

function blendUsers(b) {
  return new Set([...b.destinations.map((d) => "destinations/" + d), ...Object.keys(b.processes).map((p) => "processes/" + p), ...b.sinks.map((k) => "sinks/" + k)]);
}
// Selecting a resource or a grade target fades everything it doesn't touch.
function spotlight() {
  if (sel?.kind === "blends") return blendUsers(find("blends", sel.id));
  if (sel?.kind === "resources") return new Set(["destinations", "processes"].flatMap((k) => spec[k].filter((i) => sel.id in i.use).map((i) => k + "/" + i.id)));
  return null;
}
function draw() {
  if (!spec) return;
  const focused = document.activeElement?.closest?.(".node")?.dataset;
  const lit = spotlight(), list = route(edges()), placed = [];
  const marker = (c) => s("marker", { id: "a-" + c, viewBox: "0 0 16 16", refX: 15, refY: 8, markerWidth: 16, markerHeight: 16, markerUnits: "userSpaceOnUse", orient: "auto" }, s("path", { d: "M0 1L16 8L0 15Z", fill: `var(--${c})` }));
  // Line widths compare flows in the same unit.
  const top = {};
  for (const e of list) {
    const f = flowOf(e);
    if (!f) continue;
    e.now = now(f);
    const u = flowUnit(e);
    top[u] = Math.max(top[u] || 0, result.period ? Math.max(...f) : e.now);
  }
  world = s("g", {},
    boxes().filter((b) => !b.stray).map(drawBox),
    list.map((e) => drawEdge(e, top[flowUnit(e)] || 1, lit)),
    list.filter((e) => e.first).map((e) => s("circle", { cx: e.dot.x, cy: e.dot.y, r: 6, fill: "var(--dest-line)", "pointer-events": "none", opacity: lit ? 0.28 : null })),
    allNodes().map((n) => drawNode(n, lit)),
    list.map((e) => edgeLabel(e, lit, placed)));
  svg.replaceChildren(s("defs", {}, ["pit-line", "dest-line", "mat-line", "proc-line", "work-line", "opt-line"].map(marker)), world);
  setView();
  if (focused) svg.querySelector(`.node[data-kind="${focused.kind}"][data-id="${CSS.escape(focused.id)}"]`)?.focus({ preventScroll: true });
}
function drawEdge(e, top, lit) {
  const colour = colourOf(e), flow = e.now != null, none = flow && Math.abs(e.now) < 1e-3;
  const w = !flow ? 2 : none ? 1.3 : 1.4 + 9 * Math.min(1, Math.max(0, e.now / top));
  const cls = ["edge", e.type !== "dig" && same(sel, e.pick) && "sel", e.opt && builtShare(e.opt) < 0.999 && "dash", none && "none", lit && "dim"].filter(Boolean).join(" ");
  const g = s("g", { class: cls, style: `--c:var(--${colour})`, onclick: (ev) => clicked(ev, e.pick) }, titled(`${e.a.item.name || "Pit"} → ${e.b.item.name}`));
  for (const c of [e.trunk, e.curve]) {
    if (!c) continue;
    g.append(s("path", { class: "hit", d: toPath(c) }), s("path", { class: "line", d: toPath(c), style: `stroke-width:${w}px`, "marker-end": c === e.curve ? `url(#a-${colour})` : null }));
    if (flow && !none && result.period) g.append(s("path", { class: "moving", d: toPath(c), "stroke-width": Math.max(1.6, w * 0.3) }));
  }
  return g;
}
function edgeLabel(e, lit, placed) {
  let str = "";
  const per = () => find("materials", e.item.input)?.unit || "t";
  if (e.now != null) str = Math.abs(e.now) < 1e-3 ? "" : amount(e.now, flowUnit(e));
  else if (e.type === "yield") str = `${e.b.item.name} = ${cut(pretty(e.item.yield), 16)}`;
  else if (e.type === "make") { const x = valueOf("processes", e.item.id, "outputs:" + e.b.id, e.item.outputs[e.b.id]); str = `${e.b.item.name} = ${Object.keys(e.item.rates[e.b.id]?.[""] || {}).length ? "by content" : `${x == null ? "?" : fmt(x, 2)} / ${per()}`}${keptText(e.item, e.b.id)}`; }
  else if (e.type === "sell") { const x = valueOf("processes", e.item.id, "sinks:" + e.b.id, e.item.sinks[e.b.id]); if (x != null && x !== 1) str = `${fmt(x, 3)} / ${per()}`; }
  // No room beside the sinks, which show their own amounts.
  if (!str || (e.type === "sell" && e.flat && e.b.x - e.a.x - e.a.w < 120)) return null;
  // On the line, where it doesn't cover another label.
  const w = str.length * 8.1 + 10, mid = e.flat ? 0.5 : 0.6;
  const clear = ([x, y]) => !placed.some((p) => Math.abs(p.x - x) < (p.w + w) / 2 && Math.abs(p.y - y) < 20);
  const spots = [0, -0.1, 0.1, -0.2, 0.2, -0.3, 0.3].map((d) => along(e.curve, mid + d));
  const [x, y] = spots.find(clear) || spots[0];
  placed.push({ x, y, w });
  return s("g", { class: "lab" + (e.now != null ? " num" : "") + (lit ? " dim" : ""), style: `--c:var(--${colourOf(e, "text")})` },
    s("rect", { x: x - w / 2, y: y - 10, width: w, height: 20, rx: 4 }), label(x, y + 4.5, str, "", "middle"));
}
function drawBox(b) {
  const { r, x0, y0, x1, y1 } = b, data = shown(), width = x1 - x0;
  const g = s("g", { class: "box" + (sel?.kind === "resources" && sel.id === r.id ? " sel" : "") }, s("rect", { x: x0, y: y0, width, height: y1 - y0, rx: 9 }));
  const tab = s("g", { class: "tab", onpointerdown: (e) => startDrag(e, b.inside, { kind: "resources", id: r.id }) }, s("rect", { class: "grab", x: x0, y: y0, width, height: 34 }));
  let str = r.name.toUpperCase() + (b.more ? ` +${b.more}` : "");
  if (data?.resources[r.id]) {
    const used = now(data.resources[r.id]), limits = data.limits[r.id], limit = limits.some((v) => v == null) ? null : now(limits);
    str += ` · ${amount(used, r.unit).toUpperCase()}`;
    if (limit > 0) {
      str += ` · ${Math.round((used / limit) * 100)}% FULL`;
      tab.append(s("rect", { class: "track", x: x0 + 17, y: y0 + 27, width: width - 34, height: 5, rx: 2.5 }), s("rect", { class: "fill", x: x0 + 17, y: y0 + 27, width: (width - 34) * Math.min(1, used / limit), height: 5, rx: 2.5 }));
    }
  } else if (limitText(r) !== "no limit") str += ` · ${limitText(r).toUpperCase()}`;
  tab.append(label(x0 + 17, y0 + 20, cut(str, 30), ""));
  g.append(tab);
  return g;
}
function captionOf(n) {  // the second line of a destination or process
  const { kind, id, item } = n, r = shown();
  if (kind === "destinations") {
    if (r) return `${amount(now(r.destinations[id]), "t")} sent`;
    return blank(item.note) ? (blank(item.profit) ? "no cost" : pretty(item.profit)) : item.note;
  }
  const unit = find("materials", item.input)?.unit || "t";
  if (r) return `${amount(now(r.processes[id]), unit)} in`;
  if (!blank(item.note)) return item.note;
  const v = valueOf("processes", id, "value", blank(item.value) ? 0 : item.value);
  const capped = !blank(item.limit) || Object.keys(item.use).some((k) => { const u = find("resources", k)?.upper; return !blank(u) && u !== "inf"; });
  return [v ? `${v > 0 ? "+" : ""}${fmt(v, 3)}/${unit}` : "", capitalOf(kind, item).length ? "0 until built" : capped ? "capped" : "uncapped"].filter(Boolean).join(" · ");
}
function buildText(capital) {
  const r = shown();
  if (!r) return "OPTIONAL CAPITAL";
  // With several, the one built first.
  const start = (i) => { const k = (r.builds[i.id] || []).findIndex((x) => x > 0.001); return k < 0 ? Infinity : k; };
  const inv = [...capital].sort((a, b) => (start(a) > start(b)) - (start(a) < start(b)))[0], shares = r.builds[inv.id] || [];
  const first = shares.findIndex((x) => x > 0.001), all = sum(shares);
  if (first < 0) return "NEVER BUILT";
  return shares[first] > 0.999 ? `BUILT IN PERIOD ${first + 1}` : `${Math.round(all * 100)}% BUILT, FROM PERIOD ${first + 1}`;
}
function drawNode(n, lit) {
  const { kind, id, item, x, y, w, h: tall } = n, r = shown(), cx = midX(n);
  const capital = capitalOf(kind, item || spec.pit), opt = capital.length > 0;
  const cls = ["node", kind, item?.role === "processing" && "processing", sel?.kind === kind && (kind === "pit" || sel.id === id) && "sel", opt && "opt", opt && builtShare(capital) > 0.999 && "built", lit && !lit.has(kind + "/" + id) && "dim"];
  const g = s("g", {
    class: cls.filter(Boolean).join(" "), tabindex: 0, role: "button", "aria-label": `${kindName(kind, item)} ${item.name || ""}`, "data-kind": kind, "data-id": id ?? "pit",
    onpointerdown: (e) => startDrag(e, [n], kind === "pit" ? { kind } : { kind, id }),
    onkeydown: (e) => {
      const d = { ArrowLeft: [-10, 0], ArrowRight: [10, 0], ArrowUp: [0, -10], ArrowDown: [0, 10] }[e.key];
      if (d) { e.preventDefault(); mutate(() => { item.x = x + d[0]; item.y = y + d[1]; }, { key: "nudge" + kind + id }); }
      else if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(kind === "pit" ? { kind } : { kind, id }); }
    },
  });
  const shape = (c) => kind === "pit" ? s("path", { class: c, d: `M${x} ${y}H${x + w}L${x + w * 0.835} ${y + tall}H${x + w * 0.165}Z` })
    : n.heap ? s("path", { class: c, d: `M${cx} ${y}L${x + w} ${y + tall}H${x}Z` })
    : s("rect", { class: c, x, y, width: w, height: tall, rx: kind === "materials" ? tall / 2 : 6 });
  g.append(shape("halo"), shape("shape"));
  const lines = (list, y0, gap, chars) => list.filter((t) => !blank(t)).forEach((t, i) => g.append(label(cx, y0 + i * gap, cut(t, chars), "m", "middle")));

  if (kind === "pit") {
    for (const f of [0.23, 0.47, 0.71]) g.append(s("line", { x1: x + 24 + f * 40, x2: x + w - 24 - f * 40, y1: y + tall * f, y2: y + tall * f, stroke: "var(--pit-line)", "stroke-opacity": 0.45, "stroke-width": 1.5 }));
    g.append(label(cx, y + tall + 30, cut(item.name || "Open pit", 24), "t", "middle"));
    const mining = miningResource((m) => !m.box);
    lines([pit ? `${commas(pit.blocks)} blocks` : "reading…", `${numPeriods()} periods`, r ? `${amount(now(r.mined), "t")} dug` : mining ? `${mining.name.toLowerCase()} ${limitText(mining)}` : ""], y + tall + 55, 22, 26);
  } else if (kind === "destinations" || kind === "processes") {
    g.append(label(x + 19, y + 33, cut(item.name, 24), "t"), label(x + 19, y + 59, cut(captionOf(n), 25), "m"));
    if (opt) g.append(label(x, y + tall + 21, buildText(capital), "m cap"));
    const tags = boxes().filter((b) => b.stray && b.r.id in item.use).map((b) => b.r.name);
    if (tags.length) g.append(label(x + w, y + tall + 19, cut(tags.join(" · ").toUpperCase(), 26), "m", "end"));
  } else if (kind === "materials") {
    const worth = r && r.prices[id] != null ? `worth ${fmt(r.prices[id], 3)}/${item.unit || "unit"}` : "";
    if (n.heap) {
      const capacity = valueOf("materials", id, "capacity", item.capacity);
      if (r?.held[id]) {  // filled to its share of the capacity, or of the most it ever held
        const most = isFinite(capacity) ? capacity : Math.max(...r.held[id], 1), full = Math.max(0, Math.min(1, now(r.held[id], true) / most));
        const clip = "clip-" + id.replace(/[^\w-]/g, "_");
        g.append(s("clipPath", { id: clip }, shape("")), s("rect", { class: "level", "clip-path": `url(#${clip})`, x, width: w, y: y + tall * (1 - full), height: tall * full }));
      }
      g.append(label(cx, y + tall * 0.8, cut(item.name, 9), "t", "middle"));
      const room = capacity === Infinity ? "stockpile, unlimited" : capacity == null ? "stockpile" : `stockpile ≤ ${amount(capacity, item.unit)}`;
      lines([item.note, r ? `${amount(now(r.held[id], true), item.unit)} held${result.period ? "" : " at the end"}` : room, worth, r && gradesOf("materials", id, r.made[id], item.unit)], y + tall + 25, 20, 30);
    } else {
      g.append(label(cx, y + (blank(item.note) ? 51 : 40), cut(item.name, 12), "t", "middle"));
      if (!blank(item.note)) g.append(label(cx, y + 65, cut(item.note, 13), "m", "middle"));
      lines(r ? [worth, `${amount(now(r.made[id]), item.unit)} made`] : ["not storable"], y - (worth ? 36 : 16), 20, 30);
      if (r) lines([gradesOf("materials", id, r.made[id], item.unit)], y + tall + 21, 20, 34);
    }
  } else {
    const feeder = spec.processes.find((p) => id in p.sinks), unit = (feeder && find("materials", feeder.input)?.unit) || "t";
    const price = valueOf("sinks", id, "price", blank(item.price) ? 0 : item.price);
    const sub = r ? amount(now(r.sinks[id]), unit) : price ? `${fmt(price)}/${unit}` : "";
    g.append(label(cx, y + (sub ? 37 : 48), cut(item.name, 11), "t", "middle"));
    if (sub) g.append(label(cx, y + 62, cut(sub, 12), "m", "middle"));
    const pays = r ? gradesOf("sinks", id, r.sinks[id], unit) : spec.contents.map((c) => [c, valueOf("sinks", id, "pays:" + c.id, item.pays[c.id])]).filter(([, v]) => v).map(([c, v]) => `${fmt(v)}/${c.unit || "unit"} ${c.name}`).join(" · ");
    if (pays) g.append(label(cx, y + tall + 21, cut(pays, 22), "m", "middle"));
  }
  let k = 0;
  for (const b of spec.blends) if (blendUsers(b).has(kind + "/" + id)) {
    const dx = x + w - 16 - 17 * k++;
    g.append(s("path", { class: "target", d: `M${dx} ${y - 8}l8 8l-8 8l-8 -8Z`, fill: "var(--warn-mark)", stroke: "var(--canvas)", "stroke-width": 1.5 }, titled("Grade target: " + b.name)));
  }
  const bad = issuesOf(kind, id);
  if (bad.length) {
    const colour = bad.some((i) => i.level === "error") ? "--bad" : "--warn-mark", bx = n.heap ? cx + 24 : x + 2, by = n.heap ? y + 8 : y + 2;
    g.append(s("g", {}, s("circle", { cx: bx, cy: by, r: 10, fill: `var(${colour})`, stroke: "var(--canvas)", "stroke-width": 2 }), label(bx, by + 4.2, "!", "badge"), titled(bad.map((i) => i.message).join("\n"))));
  }
  if (kind !== "sinks") {
    const [px, py] = sidePoint(n, "right", 0);
    g.append(s("circle", { class: "port", cx: px, cy: py, r: 8, onpointerdown: (e) => startLink(e, n) }, titled("Drag to connect")));
  }
  return g;
}

// ---------------------------------------------------------------- pan and zoom
function setView() { world?.setAttribute("transform", `translate(${view.x} ${view.y}) scale(${view.k})`); }
function toWorld(e) {
  const b = svg.getBoundingClientRect();
  return [(e.clientX - b.left - view.x) / view.k, (e.clientY - b.top - view.y) / view.k];
}
function zoom(f, cx, cy) {
  const k = Math.max(0.15, Math.min(3, view.k * f)), r = k / view.k;
  view = { k, x: cx - (cx - view.x) * r, y: cy - (cy - view.y) * r };
  setView();
}
function fit() {
  const box = svg.getBoundingClientRect(), ns = allNodes();
  const side = 24, b = { width: box.width - 2 * side, height: box.height - 30 };  // clear of the buttons
  if (b.width <= 0 || b.height <= 0) return;
  const x0 = Math.min(...ns.map((n) => n.x), 20) - 30, x1 = Math.max(...ns.map((n) => n.x + n.w), 1000) + 60;
  const y0 = Math.min(-30, ...ns.map((n) => n.y - 40)), y1 = Math.max(...ns.map((n) => n.y + n.h + (n.kind === "pit" ? 110 : n.heap ? 85 : 50)));
  view.k = Math.max(0.15, Math.min(1.25, b.width / (x1 - x0), b.height / (y1 - y0)));
  view.x = side + (b.width - (x1 - x0) * view.k) / 2 - x0 * view.k;
  view.y = Math.max(0, (b.height - (y1 - y0) * view.k) / 2) - y0 * view.k;
  setView();
}
function viewCenter() {
  const b = svg.getBoundingClientRect();
  return [(b.width / 2 - view.x) / view.k, (b.height / 2 - view.y) / view.k];
}
svg.addEventListener("wheel", (e) => {
  e.preventDefault();
  const b = svg.getBoundingClientRect();
  zoom(Math.exp(-Math.sign(e.deltaY) * Math.min(0.25, Math.abs(e.deltaY) / 400)), e.clientX - b.left, e.clientY - b.top);
}, { passive: false });

// ---------------------------------------------------------------- mouse
function track(e, move, up) {
  const id = e.pointerId;
  const onMove = (ev) => { if (ev.pointerId === id) move(ev); };
  const end = (ev) => {
    if (ev.pointerId !== id) return;
    removeEventListener("pointermove", onMove);
    removeEventListener("pointerup", end);
    removeEventListener("pointercancel", end);
    up(ev);
  };
  addEventListener("pointermove", onMove);
  addEventListener("pointerup", end);
  addEventListener("pointercancel", end);
}
const commitTyping = () => { if (document.activeElement !== document.body) document.activeElement?.blur?.(); };
svg.addEventListener("pointerdown", (e) => {
  if (e.button > 1 || e.target.closest(".node, .edge, .tab")) return;
  commitTyping();
  const x = e.clientX - view.x, y = e.clientY - view.y;
  let moved = false;
  svg.classList.add("panning");
  track(e, (ev) => {
    if (Math.hypot(ev.clientX - e.clientX, ev.clientY - e.clientY) > 3) moved = true;
    if (moved) { view.x = ev.clientX - x; view.y = ev.clientY - y; setView(); }
  }, () => { svg.classList.remove("panning"); if (!moved) select(null); });
});
// The last thing clicked, to tell a double click: the drawing is redrawn after
// the first click, so the browser's own dblclick can't be relied on.
let lastClick = null;
// A click on a node or line selects it, and a second one opens the right panel.
function clicked(e, target) {
  const key = JSON.stringify(target), twice = lastClick?.key === key && e.timeStamp - lastClick.time < 400;
  lastClick = twice ? null : { key, time: e.timeStamp };
  select(target);
  if (twice && hidden("right")) showPanels({ right: true });
}
function startDrag(e, nodes, target) {
  if (e.button) return;
  e.stopPropagation();
  e.preventDefault();
  commitTyping();
  const [x0, y0] = toWorld(e), start = nodes.map((n) => [n.item, n.x, n.y]), before = JSON.stringify(spec);
  let moved = false;
  track(e, (ev) => {
    const [x, y] = toWorld(ev);
    if (!moved && Math.hypot(x - x0, y - y0) * view.k < 4) return;
    moved = true;
    for (const [item, ix, iy] of start) { item.x = Math.round((ix + x - x0) / 5) * 5; item.y = Math.round((iy + y - y0) / 5) * 5; }
    draw();
  }, () => {
    if (!moved) {
      clicked(e, target);
    } else if (JSON.stringify(spec) !== before) { remember(before); changed(false); }
  });
}
function startLink(e, n) {
  if (e.button) return;
  e.stopPropagation();
  e.preventDefault();
  commitTyping();
  const [px, py] = sidePoint(n, "right", 0), ghost = s("path", { class: "ghost" });
  world.append(ghost);
  let over = null;
  const under = (ev) => document.elementFromPoint(ev.clientX, ev.clientY);
  const nodeAt = (ev) => { const el = under(ev)?.closest(".node"); return el && !(el.dataset.kind === n.kind && el.dataset.id === (n.id ?? "pit")) ? el : null; };
  track(e, (ev) => {
    const [x, y] = toWorld(ev), c = Math.max(30, Math.abs(x - px) / 2);
    ghost.setAttribute("d", `M${px} ${py}C${px + c} ${py} ${x - c} ${y} ${x} ${y}`);
    over?.classList.remove("drop");
    over = nodeAt(ev);
    if (over && !refuse(n.kind, over.dataset.kind)) over.classList.add("drop");
  }, (ev) => {
    ghost.remove();
    over?.classList.remove("drop");
    if (ev.type === "pointercancel") return;
    const el = nodeAt(ev), [x, y] = toWorld(ev);
    if (el) connect(n, el.dataset.kind, el.dataset.id);
    else if (under(ev)?.closest("#svg") && Math.hypot(x - px, y - py) > 30) offer(n, ev.clientX, ev.clientY, x, y);
  });
}

// ---------------------------------------------------------------- adding, joining, deleting
function refuse(a, b) {  // why two kinds of node can't be joined, or null
  const ok = { pit: ["destinations"], destinations: ["materials"], materials: ["processes", "sinks"], processes: ["materials", "sinks"] };
  if (ok[a]?.includes(b)) return null;
  if (a === "destinations") return "Blocks sent down a path make a material first. Connect it to a material.";
  if (a === "materials") return "A material goes into processing or transportation, or straight to a sink.";
  if (a === "processes") return "Processing and transportation make a material or send to a sink.";
  return "Those two can't be joined.";
}
function connect(n, kind, id) {
  const no = refuse(n.kind, kind);
  if (no) return toast(no);
  if (n.kind === "pit") return toast("The pit can already send blocks down every path.");
  if (n.kind === "materials" && kind === "processes" && n.id in find(kind, id).outputs) return toast("That step already makes this material.");
  if (n.kind === "processes" && n.item.input === id) return toast("That material is already this step's input.");
  let pick;
  mutate(() => {
    if (n.kind === "destinations") {
      let o = spec.outputs.find((x) => x.destination === n.id && x.material === id);
      if (!o) spec.outputs.push(o = { id: newId("y"), destination: n.id, material: id, yield: blockTonnes(), carries: {} });
      pick = { kind: "outputs", id: o.id };
    } else if (n.kind === "materials" && kind === "processes") {
      find(kind, id).input = n.id;
      pick = { kind, id };
    } else if (n.kind === "materials") {
      const sink = nodeOf(kind, id), p = addProcess((n.x + n.w + sink.x) / 2 - 122, (n.y + sink.y) / 2, `${n.item.name} to ${sink.item.name.toLowerCase()}`, n.id);
      p.sinks[id] = 1;
      pick = { kind: "processes", id: p.id };
    } else {
      const to = kind === "materials" ? "outputs" : "sinks";
      if (!(id in n.item[to])) n.item[to][id] = 1;
      pick = { kind: "link", process: n.id, to, id };
    }
  });
  select(pick);
}
function addDestination(x, y) {
  const d = { id: newId("d"), name: newName("destinations", "Path"), profit: "", use: {}, x: Math.round(x), y: Math.round(y) };
  // Digging costs what it does elsewhere.
  const mining = miningResource();
  if (mining) d.use[mining.id] = spec.destinations[0].use[mining.id];
  if (pit?.destinations) d.profit = spec.destinations[0]?.profit || "profit0";
  spec.destinations.push(d);
  return d;
}
function addMaterial(x, y, heap) {
  const m = { id: newId("m"), name: newName("materials", heap ? "Pile" : "M"), unit: "t", note: "", capacity: heap ? "inf" : 0, contents: {}, x: Math.round(x), y: Math.round(y) };
  spec.materials.push(m);
  return m;
}
function addContent(name) {
  const c = { id: newId("c"), name: newName("contents", name), unit: "t" };
  spec.contents.push(c);
  return c;
}
// Another way of treating what `p` takes.
function addOption(p) {
  let id;
  mutate(() => {
    const c = clone(p);
    id = c.id = newId("p");
    c.name = newName("processes", `${p.name} option`);
    c.y = Math.max(...spec.processes.filter((x) => x.input === p.input).map((x) => x.y)) + 130;
    spec.processes.push(c);
  });
  select({ kind: "processes", id });
}
function addProcess(x, y, name, input, role) {
  const p = { id: newId("p"), name: newName("processes", name || "Transportation"), ...(role && { role }), input: input ?? null, outputs: {}, sinks: {}, rates: {}, value: 0, value_per: {}, use: {}, use_per: {}, limit: null, x: Math.round(x), y: Math.round(y) };
  spec.processes.push(p);
  return p;
}
function addSink(x, y) {
  const k = { id: newId("s"), name: newName("sinks", "Sink"), price: 0, pays: {}, x: Math.round(x), y: Math.round(y) };
  spec.sinks.push(k);
  return k;
}
function addResource(name, upper) {
  const r = { id: newId("r"), name: newName("resources", name), unit: "t", lower: null, upper, box: false };
  spec.resources.push(r);
  return r;
}
function addBlend(name, more = {}) {
  const b = { id: newId("g"), name: newName("blends", name), lower: null, upper: null, grade: spec.pit.grade || "", tonnes: blockTonnes(), destinations: [], processes: {}, sinks: [], yields: {}, counts: {}, ...more };
  spec.blends.push(b);
  return b;
}
function addInvestment(r) {
  const i = { id: newId("i"), name: newName("investments", r.name), resource: r.id, added: 100000, capex: 1000000, first: 1, last: numPeriods() };
  if (blank(r.upper)) r.upper = 0;
  spec.investments.push(i);
  return i;
}
// What a connection dropped on empty space can become.
function offer(n, cx, cy, x, y) {
  const make = (f) => () => { let pick; mutate(() => { pick = f(); }); select(pick); };
  const into = (heap) => make(() => {
    const m = addMaterial(x, y - 45, heap);
    if (n.kind === "destinations") spec.outputs.push({ id: newId("y"), destination: n.id, material: m.id, yield: blockTonnes(), carries: {} });
    else n.item.outputs[m.id] = 1;
    return { kind: "materials", id: m.id };
  });
  const materials = [["Material", "used in the period it is made", into(false)], ["Stockpile", "a material that can be kept", into(true)]];
  menu(cx, cy, {
    pit: [["Path", "where blocks can be sent", make(() => ({ kind: "destinations", id: addDestination(x, y - 40).id }))]],
    destinations: materials,
    materials: [
      ["Processing", "turns it into something else", make(() => ({ kind: "processes", id: addProcess(x, y - 40, "Processing", n.id, "processing").id }))],
      ["Transportation", "moves it", make(() => ({ kind: "processes", id: addProcess(x, y - 40, null, n.id).id }))],
      ["Sale or dump", "transportation that ends in a sink", make(() => { const p = addProcess(x, y - 40, `Sell ${n.item.name}`, n.id), k = addSink(x + 300, y - 42); p.sinks[k.id] = 1; return { kind: "sinks", id: k.id }; })],
    ],
    processes: [...materials, ["Sink", "a customer, a port or a dump", make(() => { const k = addSink(x, y - 42); n.item.sinks[k.id] = 1; return { kind: "sinks", id: k.id }; })]],
  }[n.kind]);
}
function menu(x, y, choices) {
  document.querySelectorAll(".pop").forEach((p) => p.remove());
  const el = h("div", { class: "pop", role: "menu" }, choices.map(([t, sub, f]) => h("button", { role: "menuitem", onclick: () => { shut(); f(); } }, t, sub && h("small", {}, sub))));
  const away = (e) => { if (!el.contains(e.target)) shut(); };
  const keys = (e) => {
    if (e.key === "Escape") { e.stopPropagation(); shut(); }
    const step = { ArrowDown: 1, ArrowUp: -1 }[e.key], all = [...el.children];
    if (step) { e.preventDefault(); all[(all.indexOf(document.activeElement) + step + all.length) % all.length].focus(); }
  };
  const shut = () => { el.remove(); removeEventListener("pointerdown", away, true); removeEventListener("keydown", keys, true); };
  document.body.append(el);
  const b = el.getBoundingClientRect();
  el.style.left = Math.max(8, Math.min(x, innerWidth - b.width - 8)) + "px";
  el.style.top = Math.max(8, Math.min(y, innerHeight - b.height - 8)) + "px";
  el.firstChild?.focus();
  addEventListener("pointerdown", away, true);
  addEventListener("keydown", keys, true);
}
function removeItem(target) {
  if (!target || target.kind === "pit") return;
  const { kind, id } = target;
  mutate(() => {
    if (kind === "link") {
      const p = find("processes", target.process);
      if (target.to === "input") p.input = null;
      else { delete p[target.to][id]; if (target.to === "outputs") delete p.rates[id]; }
      return;
    }
    spec[kind] = spec[kind].filter((i) => i.id !== id);
    if (kind === "destinations") {
      spec.outputs = spec.outputs.filter((o) => o.destination !== id);
      for (const b of spec.blends) b.destinations = b.destinations.filter((d) => d !== id);
    } else if (kind === "materials") {
      spec.outputs = spec.outputs.filter((o) => o.material !== id);
      for (const p of spec.processes) { delete p.outputs[id]; delete p.rates[id]; if (p.input === id) p.input = null; }
    } else if (kind === "processes") for (const b of spec.blends) delete b.processes[id];
    else if (kind === "sinks") {
      for (const p of spec.processes) delete p.sinks[id];
      for (const b of spec.blends) b.sinks = b.sinks.filter((k) => k !== id);
    }
    else if (kind === "contents") {
      for (const o of spec.outputs) delete o.carries[id];
      for (const k of spec.sinks) delete k.pays[id];
      for (const m of spec.materials) delete m.contents[id];
      for (const p of spec.processes) {
        delete p.value_per[id];
        for (const row of Object.values(p.use_per)) delete row[id];
        for (const [m, rows] of Object.entries(p.rates)) {
          delete rows[id];
          for (const [k, row] of Object.entries(rows)) { delete row[id]; if (!Object.keys(row).length) delete rows[k]; }
          if (!Object.keys(rows).length) delete p.rates[m];
        }
      }
      for (const b of spec.blends) if (b.content === id) delete b.content;
    }
    else if (kind === "resources") {
      for (const i of [...spec.destinations, ...spec.processes]) delete i.use[id];
      for (const p of spec.processes) delete p.use_per[id];
      spec.investments = spec.investments.filter((i) => i.resource !== id);
    }
  });
  select(null);
}
function duplicate(target) {
  if (!target || ["pit", "link", "outputs"].includes(target.kind)) return;
  let id;
  mutate(() => {
    const c = clone(find(target.kind, target.id));
    id = c.id = newId(target.kind[0]);
    c.name = newName(target.kind, c.name + " copy");
    if ("x" in c) { c.x += 30; c.y += 30; }
    spec[target.kind].push(c);
    if (target.kind === "destinations") for (const o of spec.outputs.filter((o) => o.destination === target.id)) spec.outputs.push({ ...clone(o), id: newId("y"), destination: id });
  });
  select({ kind: target.kind, id });
}
