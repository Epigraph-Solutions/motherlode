// SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
// SPDX-License-Identifier: AGPL-3.0-only
"use strict";
// Helpers, the problem being edited, and undo. The scripts share one scope,
// loaded in order: core, draw, panels, results, main.

// ---------------------------------------------------------------- page helpers
const $ = (q, root = document) => root.querySelector(q);

// Elements are always built with text nodes, never from HTML strings, so
// names typed by the user can't become markup.
function build(e, attrs, kids) {
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "value" || k === "checked" || k === "disabled" || k === "open") e[k] = v;
    else e.setAttribute(k, v === true ? "" : v);
  }
  e.append(...kids.flat(9).filter((k) => k != null && k !== false));
  return e;
}
const h = (tag, attrs, ...kids) => build(document.createElement(tag), attrs, kids);
const s = (tag, attrs, ...kids) => build(document.createElementNS("http://www.w3.org/2000/svg", tag), attrs, kids);
const titled = (text) => s("title", {}, text);

async function api(path, body) {
  let r;
  const post = { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  try {
    r = await fetch(path, body === undefined ? {} : post);
  } catch {
    throw new Error("Motherlode isn't answering. Is it still running?");
  }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || r.statusText);
  return data;
}
const query = (o) => "?" + new URLSearchParams(o);
// Whether the server opens pages in windows without tabs or an address bar, as
// it did this one. A page can't ask the browser for such a window itself.
let appWindows = false;
const openWindow = (path) => api("/api/window", { path }).catch((e) => toast(e.message));
const store = {  // the browser's storage, which may be switched off
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* not kept */ } },
};
let toastTimer;
function toast(message) {
  const t = $("#toast");
  t.textContent = message;
  t.classList.add("on");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("on"), 4500);
}
const blank = (v) => v == null || (typeof v === "string" && !v.trim());
const clone = (o) => JSON.parse(JSON.stringify(o));
const cut = (t, n) => ((t = String(t ?? "")).length > n ? t.slice(0, n - 1) + "…" : t);
const sum = (a) => a.reduce((x, y) => x + (y || 0), 0);
function debounce(f, ms) {
  let timer;
  return (...a) => { clearTimeout(timer); timer = setTimeout(() => f(...a), ms); };
}

// ---------------------------------------------------------------- numbers
const minus = (t) => String(t).replace(/^-/, "−");
const commas = (v) => v.toLocaleString("en-US");
function fmt(v, digits = 4) {
  if (v == null) return "–";
  if (!isFinite(v)) return "∞";
  if (Math.abs(v) >= 1000) return minus(v.toLocaleString("en-US", { maximumFractionDigits: 0 }));
  return minus(+v.toPrecision(digits));
}
function short(v) {  // 2M, 660k
  if (v == null) return "–";
  if (!isFinite(v)) return "∞";
  const a = Math.abs(v);
  const f = (x, unit) => minus(+x.toFixed(Math.abs(x) >= 100 ? 0 : Math.abs(x) >= 10 ? 1 : 2)) + unit;
  if (a >= 999.5e6) return f(v / 1e9, "B");
  if (a >= 999.5e3) return f(v / 1e6, "M");
  if (a >= 9995) return f(v / 1e3, "k");
  return a >= 100 ? minus(commas(Math.round(v))) : minus(+v.toPrecision(3));
}
function amount(v, unit) {  // tonnes as kt or Mt
  if (v == null) return "–";
  if (unit !== "t") return short(v) + (unit === "unit" ? " units" : unit ? " " + unit : "");
  const a = Math.abs(v);
  if (!isFinite(v)) return "∞ t";
  if (a >= 99.5e3) return minus(+(v / 1e6).toFixed(2)) + " Mt";
  return a >= 995 ? minus(+(v / 1e3).toFixed(1)) + " kt" : minus(Math.round(v)) + " t";
}
// What a number box holds: a number, "inf", null (empty) or a formula.
function parseNumber(text) {
  const t = String(text ?? "").trim().replace(/−/g, "-");
  if (!t) return null;
  if (/^(inf|infinity|unlimited|∞)$/i.test(t)) return "inf";
  if (/^-?\d{1,3}(,\d{3})+(\.\d+)?$/.test(t)) return Number(t.replace(/,/g, ""));
  const m = /^(-?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)\s*([kMB])$/.exec(t);
  if (m) return Number((Number(m[1]) * { k: 1e3, M: 1e6, B: 1e9 }[m[2]]).toPrecision(12));
  return /^[-+.\d]/.test(t) && isFinite(t) ? Number(t) : t;
}
function showNumber(v) {
  if (blank(v)) return "";
  if (typeof v === "number") return Math.abs(v) >= 10000 && Number.isInteger(v) ? commas(v) : String(v);
  return v === "inf" ? "unlimited" : String(v);
}

// ---------------------------------------------------------------- the problem
const LISTS = ["resources", "destinations", "materials", "outputs", "processes", "sinks", "investments", "blends", "contents"];
const NODES = ["destinations", "materials", "processes", "sinks"];
const KIND = { pit: "Pit", resources: "Resource", destinations: "Path", materials: "Material", outputs: "Yield", processes: "Transportation", sinks: "Sink", investments: "Investment", blends: "Grade target", contents: "Content" };
const kindName = (kind, item) => (kind === "processes" && item.role === "processing" ? "Processing" : KIND[kind]);

let spec = null;         // the problem (see network_spec.py)
let pit = null;          // its block model: size and columns
let instances = [], functions = [], dataFolder = "";
let savedName = null, savedJson = "";
// What is selected: {kind, id}, a process' connection {kind: "link",
// process, to: "input" | "outputs" | "sinks", id}, or null.
let sel = null;
let check = { issues: [], numbers: {}, size: null, sources: {} };
let undoStack = [], redoStack = [], lastKey = null, lastTime = 0;
// The run shown: {run, data, stage, period (0: all), show, stale}.
let result = null;

const find = (kind, id) => (spec[kind] || []).find((i) => i.id === id);
const labelOf = (kind, id) => find(kind, id)?.name || id;
const unitOf = (id) => find("materials", id)?.unit || "unit";
const numPeriods = () => Math.max(1, Math.min(200, Math.floor(Number(spec.pit.periods) || 1)));
const stored = (m) => !(blank(m.capacity) || Number(m.capacity) === 0);
// The investments a process or destination waits for. A destination only
// waits for a resource with limit 0 to start with: adding to the mining fleet
// doesn't make every destination optional.
const startsAtZero = (r) => !!r && valueOf("resources", r.id, "upper", Array.isArray(r.upper) ? r.upper[0] : r.upper) === 0;
const capitalOf = (kind, item) => (kind === "destinations" || kind === "processes")
  ? spec.investments.filter((i) => i.resource in item.use && (kind === "processes" || startsAtZero(find("resources", i.resource)))) : [];
// A resource every destination uses, that isn't something still to be built.
const miningResource = (test = () => true) => spec.resources.find((r) => test(r) && !startsAtZero(r) && spec.destinations.length && spec.destinations.every((d) => r.id in d.use));
const blockTonnes = () => (blank(spec.pit.tonnes) ? "1" : spec.pit.tonnes);

function newId(prefix) {
  const used = new Set(LISTS.flatMap((k) => spec[k].map((i) => i.id)));
  for (let n = 1; ; n++) if (!used.has(prefix + n)) return prefix + n;
}
function newName(kind, base) {
  const used = new Set(spec[kind].map((i) => i.name));
  if (!used.has(base)) return base;
  for (let n = 2; ; n++) if (!used.has(`${base} ${n}`)) return `${base} ${n}`;
}
function normalise(p) {  // fill in what a file may leave out
  for (const k of LISTS) p[k] = p[k] || [];
  p.pit.fields = p.pit.fields || [];
  p.solve = { precision: "accurate", max_flow: "auto", master: "auto", schedule: true, restarts: 0, max_solves: 12, highs: "never", pit_limit: true, ...(p.solve || {}) };
  if (!["auto", "ortools", "gpu"].includes(p.solve.max_flow)) p.solve.max_flow = "auto";  // a solver since removed
  if (!["auto", "cpu", "gpu", "cupdlpx"].includes(p.solve.master)) p.solve.master = "auto";
  if (p.solve.highs !== "always") p.solve.highs = "never";
  for (const d of p.destinations) d.use = d.use || {};
  for (const x of p.processes) for (const k of ["use", "outputs", "sinks", "rates", "value_per", "use_per"]) x[k] = x[k] || {};
  for (const o of p.outputs) o.carries = o.carries || {};
  for (const k of p.sinks) k.pays = k.pays || {};
  for (const m of p.materials) m.contents = m.contents || {};
  for (const b of p.blends) { b.destinations = b.destinations || []; b.processes = b.processes || {}; b.sinks = b.sinks || []; b.yields = b.yields || {}; b.counts = b.counts || {}; }
  return p;
}
function linkExists(l) {
  const p = find("processes", l.process);
  return !!p && (l.to === "input" ? p.input === l.id : l.id in p[l.to]);
}

// Every edit goes through mutate, so it can be undone. Edits with the same
// key in quick succession (typing) are undone together.
function mutate(f, { key = null, panel = false } = {}) {
  const before = JSON.stringify(spec);
  f();
  if (JSON.stringify(spec) === before) return;
  remember(before, key);
  changed(panel);
}
function remember(before, key = null) {
  const now = Date.now();
  if (!(key && key === lastKey && now - lastTime < 1500)) {
    undoStack.push(before);
    if (undoStack.length > 200) undoStack.shift();
  }
  redoStack = [];
  lastKey = key;
  lastTime = now;
}
function step(from, to) {
  if (!from.length) return;
  to.push(JSON.stringify(spec));
  const was = spec.pit.instance;
  spec = JSON.parse(from.pop());
  lastKey = null;
  if (spec.pit.instance !== was) loadPit();
  changed(true);
}
function keepDraft() {
  store.set("studio-draft", JSON.stringify({ spec, savedName, savedJson }));
}
function changed(panel) {
  if (sel && sel.kind !== "pit" && (sel.kind === "link" ? !linkExists(sel) : !find(sel.kind, sel.id))) { sel = null; panel = true; }
  if (result) result.stale = bare(result.data.problem) !== bare(spec);
  draw();
  renderLeft();
  renderTop();
  if (panel) renderRight();
  keepDraft();
  checkSoon();
}
// The problem without its layout and settings: what decides whether a run's
// results still describe it.
function bare(p) {
  const c = clone(p);
  for (const k of ["name", "notes", "solve"]) delete c[k];
  for (const i of [c.pit, ...NODES.flatMap((k) => c[k] || [])]) for (const k of ["x", "y", "note"]) delete i[k];
  return JSON.stringify(c);
}
function select(next) {
  sel = next;
  draw();
  renderLeft();
  renderRight();
  $("#right").scrollTop = 0;
}

// ---------------------------------------------------------------- checks
let checkNumber = 0;
async function runCheck() {
  const n = ++checkNumber;
  let found;
  try { found = await api("/api/check", spec); }
  catch (e) { found = { ...check, issues: [{ level: "error", message: e.message }] }; }
  if (n !== checkNumber) return;  // a newer check is on its way
  const was = sel?.kind === "blends" && JSON.stringify(check.sources?.[sel.id]);
  check = found;
  // What feeds a grade target's sinks is shown in its panel (unless it is being typed in).
  const el = document.activeElement, typing = $("#right").contains(el) && (el.tagName === "TEXTAREA" || el.type === "text");
  if (sel?.kind === "blends" && !typing && was !== JSON.stringify(check.sources?.[sel.id])) renderRight();
  draw();
  renderLeft();
  renderTop();
  renderIssues();
}
const checkSoon = debounce(runCheck, 350);
const issuesOf = (kind, id) => check.issues.filter((i) => i.kind === kind && (kind === "pit" || i.id === id));
// The value of a number box, which may hold a formula the server worked out.
function valueOf(kind, id, key, v) {
  return typeof v === "number" ? v : v === "inf" ? Infinity : check.numbers[`${kind}/${id}/${key}`];
}
function limitText(r) {
  const v = r.upper;
  if (blank(v) || v === "inf") return "no limit";
  if (Array.isArray(v)) {
    const n = v.filter((x) => typeof x === "number");
    return n.length ? `≤ ${short(Math.min(...n))}–${short(Math.max(...n))}` : "varies";
  }
  const x = valueOf("resources", r.id, "upper", v);
  return x == null ? "≤ ?" : `≤ ${amount(x, r.unit)}`;
}
