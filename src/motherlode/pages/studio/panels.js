// SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
// SPDX-License-Identifier: AGPL-3.0-only
"use strict";
// The left list, the top bar, and the right panel that edits what is selected.

// ---------------------------------------------------------------- left panel and top bar
function icon(kind) {
  const style = (c, dash) => `fill:var(--${c}-fill);stroke:var(--${c}-line);stroke-width:1.6${dash ? ";stroke-dasharray:4 3" : ""}`;
  const rect = (c, dash, x = 4, w = 36, rx = 3) => s("rect", { x, y: 4, width: w, height: 18, rx, style: style(c, dash) });
  const shape = { d: () => rect("dest"), m: () => rect("mat", false, 8, 28, 9), h: () => s("path", { d: "M22 3L37 23H7Z", style: style("mat") }), p: () => rect("proc"), w: () => rect("work"), s: () => rect("sink", false, 10, 24), o: () => rect("opt", true) }[kind]();
  return s("svg", { viewBox: "0 0 44 26", "aria-hidden": "true" }, shape);
}
// Kept as one element, so the logos don't flicker when the panel is redrawn.
const credit = h("footer", { class: "credit" },
  h("a", { href: "https://github.com/BrendanVR/Jaddle", target: "_blank", rel: "noopener", title: "Powered by Jaddle" }, h("img", { src: "/studio/jaddle.png", alt: "" }), h("span", {}, h("small", {}, "Powered by"), "Jaddle")),
  h("a", { href: "https://www.epigraph-solutions.com", target: "_blank", rel: "noopener", title: "Epigraph Solutions" }, h("img", { src: "/studio/epigraph.png", alt: "" }), h("span", {}, "Epigraph", h("br"), "Solutions")));
function renderLeft() {
  const add = (name, ic, title, f) => h("button", { title, onclick: () => {
    const [x, y] = viewCenter();
    let pick;
    mutate(() => { pick = f(x - 60, y - 40); if (pick) placeNew(pick); });
    // Zoom out if it landed out of sight.
    const n = pick && nodeOf(pick.kind, pick.id), b = svg.getBoundingClientRect();
    if (n && (n.x * view.k + view.x < 0 || (n.x + n.w) * view.k + view.x > b.width || n.y * view.k + view.y < 0 || (n.y + n.h) * view.k + view.y > b.height)) fit();
    fit();
    select(pick);
  } }, icon(ic), name);
  const plus = (title, f) => h("button", { class: "btn small", title, "aria-label": title, onclick: () => { let pick; mutate(() => { pick = f(); }); if (pick) select(pick); } }, "+");
  const rows = (kind, sub) => (spec[kind].length ? h("div", { class: "list" }, spec[kind].map((i) => {
    const bad = issuesOf(kind, i.id), colour = bad.some((b) => b.level === "error") ? "--bad" : "--warn-mark";
    return h("button", { class: "row" + (sel?.kind === kind && sel.id === i.id ? " on" : ""), onclick: () => select({ kind, id: i.id }) },
      bad.length > 0 && h("i", { class: "dot", style: `background:var(${colour})` }), h("b", {}, i.name || i.id), h("span", {}, sub(i)));
  })) : h("div", { class: "empty" }, "None yet"));
  const newBlend = () => ({ kind: "blends", id: addBlend("Feed grade").id });
  const newInvestment = () => {
    const r = spec.resources.find((x) => x.upper === 0) || spec.resources[0];
    if (!r) { toast("Add a resource first. An investment adds to a resource's limit."); return null; }
    return { kind: "investments", id: addInvestment(r).id };
  };
  $("#left").replaceChildren(
    h("h2", {}, "Add"),
    h("div", { class: "add" },
      add("Path", "d", "Where blocks from the pit can be sent", (x, y) => ({ kind: "destinations", id: addDestination(x, y).id })),
      add("Material", "m", "Something made after the pit and used in the same period", (x, y) => ({ kind: "materials", id: addMaterial(x, y, false).id })),
      add("Stockpile", "h", "A material that can be kept from one period to the next", (x, y) => ({ kind: "materials", id: addMaterial(x, y, true).id })),
      add("Transportation", "p", "Moves a material, or sends it to a sink", (x, y) => ({ kind: "processes", id: addProcess(x, y).id })),
      add("Processing", "w", "One way of treating a material: it changes the tonnes and what they hold", (x, y) => ({ kind: "processes", id: addProcess(x, y, "Processing", null, "processing").id })),
      add("Sink", "s", "Where material leaves: a customer, a port or a dump", (x, y) => ({ kind: "sinks", id: addSink(x, y).id })),
      add("Optional plant", "o", "A transportation step that has to be paid for and built first", (x, y) => {
        const r = addResource("New plant", 0), p = addProcess(x, y, r.name);
        p.use[r.id] = 1;
        addInvestment(r);
        return { kind: "processes", id: p.id };
      }),
      add("Optional path", "o", "Somewhere to send blocks that has to be paid for and built first", (x, y) => {
        const d = addDestination(x, y), r = addResource("New path", 0);
        d.name = newName("destinations", r.name);
        d.use[r.id] = blockTonnes();
        addInvestment(r);
        return { kind: "destinations", id: d.id };
      })),
    h("h2", {}, "Pit"),
    h("button", { class: "row" + (sel?.kind === "pit" ? " on" : ""), onclick: () => select({ kind: "pit" }) }, h("b", {}, spec.pit.instance), h("span", {}, pit ? `${short(pit.blocks)} blocks` : "")),
    h("h2", {}, "Resources", plus("Add a resource: something with a limit each period", () => ({ kind: "resources", id: addResource("Resource", null).id }))),
    rows("resources", limitText),
    h("h2", {}, "Contents", plus("Add a content: something materials hold, such as Fe", () => ({ kind: "contents", id: addContent("Fe").id }))),
    rows("contents", (c) => c.unit || ""),
    h("h2", {}, "Investments", plus("Add an investment: capacity that can be bought", newInvestment)),
    rows("investments", (i) => short(valueOf("investments", i.id, "capex", i.capex))),
    h("h2", {}, "Grade targets", plus("Add a grade target: limits on the average grade of a feed", newBlend)),
    rows("blends", (b) => [typeof b.lower === "number" && `≥ ${b.lower}`, typeof b.upper === "number" && `≤ ${b.upper}`].filter(Boolean).join(", ")),
    credit);
}
function renderTop() {
  if (document.activeElement !== $("#name")) $("#name").value = spec.name || "";
  $("#dirty").textContent = JSON.stringify(spec) === savedJson ? "saved" : savedName ? "unsaved changes" : "not saved yet";
  $("#bUndo").disabled = !undoStack.length;
  $("#bRedo").disabled = !redoStack.length;
  const errors = check.issues.filter((i) => i.level === "error").length, warnings = check.issues.length - errors, st = $("#status");
  st.className = errors ? "bad" : warnings ? "warn" : check.size ? "ok" : "";
  st.textContent = errors ? `✕ ${errors} to fix` : warnings ? `! ${warnings} to look at` : check.size ? "✓ Ready to solve" : "Checking…";
  const busy = job.status === "running" || job.status === "stopping", b = $("#bSolve");
  b.textContent = job.status === "stopping" ? "Stopping…" : busy ? "Stop" : "Solve";
  b.className = "btn " + (busy ? "stop" : "primary");
  b.disabled = job.status === "stopping" || (!busy && errors > 0);
}

// ---------------------------------------------------------------- fields
let previews = [];  // previews in the panel, refreshed when a formula changes
const field = (name, ...kids) => h("div", { class: "fieldset" }, h("label", {}, name), ...kids);
const hint = (text) => text && h("div", { class: "hint" }, text);

function textField(name, get, set, key, note, area) {
  const i = h(area ? "textarea" : "input", { type: area ? null : "text", value: get() ?? "", "aria-label": name, oninput: () => mutate(() => set(i.value), { key }) });
  return field(name, i, hint(note));
}
function intField(name, get, set, key, min, max, note) {
  const i = h("input", { type: "number", min, max, step: 1, value: get() ?? "", "aria-label": name, oninput: () => {
    const v = Number(i.value), ok = i.value !== "" && Number.isInteger(v) && v >= min && v <= max;
    i.classList.toggle("bad", !ok);
    if (ok) mutate(() => set(v), { key });
  } });
  return field(name, i, hint(note));
}
function selectField(name, options, get, set, note, panel = true) {
  const i = h("select", { "aria-label": name, onchange: () => mutate(() => set(i.value), { panel }) }, options.map(([v, t]) => h("option", { value: v }, t)));
  i.value = get() ?? "";
  if (i.selectedIndex < 0) { i.prepend(h("option", { value: "", disabled: true }, "Choose…")); i.selectedIndex = 0; }
  return field(name, i, hint(note));
}
function checkField(name, get, set, note) {
  const i = h("input", { type: "checkbox", checked: !!get(), onchange: () => mutate(() => set(i.checked)) });
  return h("label", { class: "check" }, i, h("span", {}, name, note && h("div", { class: "hint flat" }, note)));
}
// A list to add from: picking an entry adds it.
function addSelect(text, options, add) {
  if (!options.length) return null;
  const i = h("select", { "aria-label": text, onchange: () => mutate(() => add(i.value), { panel: true }) }, h("option", { value: "" }, text), options.map(([v, t]) => h("option", { value: v }, t)));
  return i;
}
function nameList() {  // what a formula can mention
  const columns = (pit?.columns || []).map((c) => [c.name, c.label || (c.kind === "text" ? c.values.join(", ") : `${fmt(c.min, 3)} to ${fmt(c.max, 3)}`)]);
  const calls = functions.flatMap(([sig, doc]) => [...sig.matchAll(/([a-z]+)\(/g)].map((m) => [m[1] + "(", doc]));
  return [...spec.pit.fields.map((f) => [f.name, f.formula]), ...columns, ...calls];
}
// A formula box with name completion and a live preview.
// number: it must give one number. any: text is fine too. empty: what an
// empty box means.
function formulaBox(name, get, set, key, { number = false, any = false, empty = "", placeholder = "" } = {}) {
  const box = h("textarea", { class: "f", rows: 1, spellcheck: "false", autocomplete: "off", "aria-label": name, placeholder, value: number ? showNumber(get()) : get() ?? "" });
  const out = h("div", { class: "prev" }), wrap = h("div", { class: "rel" }, box);
  const grow = () => { box.style.height = "auto"; box.style.height = box.scrollHeight + 2 + "px"; };

  let listEl = null, hits = [], at = 0;
  const shut = () => { listEl?.remove(); listEl = null; };
  const word = () => /[A-Za-z_]\w*$/.exec(box.value.slice(0, box.selectionStart))?.[0] || "";
  const complete = (text) => {
    const end = box.selectionStart;
    box.setRangeText(text, end - word().length, end, "end");
    box.dispatchEvent(new Event("input"));
    shut();
    box.focus();
  };
  const suggest = () => {
    shut();
    const w = word().toLowerCase();
    hits = w ? nameList().filter(([n]) => n.toLowerCase().startsWith(w) && n.toLowerCase() !== w).slice(0, 9) : [];
    at = 0;
    if (!hits.length || document.activeElement !== box) return;
    listEl = h("div", { class: "ac" }, hits.map(([n, d], i) => h("button", { class: i ? "" : "on", tabindex: -1, onpointerdown: (e) => { e.preventDefault(); complete(n); } }, h("b", { class: "mono" }, n), h("span", {}, d))));
    wrap.append(listEl);
  };

  let turn = 0;
  const refresh = async () => {
    const n = ++turn, v = get();
    if (blank(v) || typeof v === "number" || v === "inf") { box.classList.remove("bad"); out.replaceChildren(blank(v) ? empty : ""); return; }
    let r;
    try { r = await api("/api/formula", { problem: spec, formula: v }); } catch (e) { r = { kind: "error", message: e.message }; }
    if (n !== turn) return;
    const wrong = r.kind === "error" ? r.message : r.kind === "text" && !any ? "This gives text, not numbers."
      : number && r.kind !== "number" ? "This gives one value per block, but one number is needed. Try total(), average(), lowest() or highest()." : null;
    box.classList.toggle("bad", !!wrong);
    if (wrong) out.replaceChildren(h("span", { class: "err" }, wrong));
    else if (r.kind === "number") out.replaceChildren(`= ${fmt(r.value, 5)}`);
    else if (r.kind === "text") out.replaceChildren(`text: ${r.values.join(", ")}`);
    else if (r.kind === "test") out.replaceChildren(`true for ${commas(r.nonzero)} of ${commas(r.blocks)} blocks`);
    else {
      const top = Math.max(...r.histogram), tall = (c) => Math.max(1, Math.sqrt(c / top) * 24);
      out.replaceChildren(s("svg", { class: "hist", viewBox: "0 0 92 24", role: "img", "aria-label": "How the blocks' values are spread" }, r.histogram.map((c, i) => c > 0 && s("rect", { x: i * 3.83, width: 3, y: 24 - tall(c), height: tall(c) }))),
        h("span", {}, `${fmt(r.min, 3)} to ${fmt(r.max, 3)}, total ${short(r.total)}`));
    }
  };
  const soon = debounce(refresh, 250);
  previews.push(soon);
  box.addEventListener("input", () => {
    mutate(() => set(number ? parseNumber(box.value) : box.value), { key });
    grow();
    suggest();
    previews.forEach((p) => p());
  });
  box.addEventListener("blur", () => { shut(); if (number) { box.value = showNumber(get()); grow(); } });
  box.addEventListener("keydown", (e) => {
    const move = { ArrowDown: 1, ArrowUp: -1 }[e.key];
    if (listEl && move) {
      e.preventDefault();
      at = (at + move + hits.length) % hits.length;
      [...listEl.children].forEach((b, i) => b.classList.toggle("on", i === at));
      listEl.children[at].scrollIntoView({ block: "nearest" });
    } else if (listEl && (e.key === "Tab" || e.key === "Enter")) { e.preventDefault(); complete(hits[at][0]); }
    else if (listEl && e.key === "Escape") { e.stopPropagation(); shut(); }
    else if (e.key === "Enter") e.preventDefault();
  });
  requestAnimationFrame(() => { grow(); refresh(); });
  return [wrap, out];
}
const formulaField = (name, get, set, key, opt = {}) => field(name, formulaBox(name, get, set, key, opt), hint(opt.hint));
const numberField = (name, get, set, key, opt = {}) => formulaField(name, get, set, key, { ...opt, number: true });
// One number for every period, or one for each.
function periodsField(name, get, set, key, opt = {}) {
  const wrap = h("div", { class: "fieldset" });
  const fill = () => {
    const v = get(), many = Array.isArray(v);
    const flip = h("button", { class: "btn small quiet", onclick: () => {
      mutate(() => set(many ? v.find((x) => !blank(x)) ?? null : Array(numPeriods()).fill(v ?? null)));
      fill();
    } }, many ? "Same every period" : "Vary by period");
    wrap.replaceChildren(h("div", { class: "labrow" }, name, flip));
    if (!many) wrap.append(...formulaBox(name, get, set, key, { ...opt, number: true }));
    else {
      const n = numPeriods();
      if (v.length !== n) mutate(() => set(Array.from({ length: n }, (_, t) => v[t] ?? v.at(-1) ?? null)));
      wrap.append(h("div", { class: "periods" }, get().map((x, t) => {
        const i = h("input", { class: "f", type: "text", value: showNumber(x), "aria-label": `${name}, period ${t + 1}`, placeholder: opt.placeholder || "", oninput: () => mutate(() => { const c = [...get()]; c[t] = parseNumber(i.value); set(c); }, { key: key + t }) });
        return h("label", {}, `Period ${t + 1}`, i);
      })));
    }
    if (opt.hint) wrap.append(hint(opt.hint));
  };
  fill();
  return wrap;
}

// ---------------------------------------------------------------- pieces of the right panel
const titlebar = (kind, name, canDelete = true) => h("div", { class: "titlebar" }, h("div", {}, h("div", { class: "kind" }, kind), h("h1", { title: name }, name)), canDelete && h("button", { class: "btn small", onclick: () => removeItem(sel) }, "Delete"));
const section = (name, ...kids) => [h("h2", {}, name), kids];
const goTo = (text, target) => h("button", { class: "row", onclick: () => select(target) }, h("b", {}, text));
const closeButton = (name, f) => h("button", { class: "x", "aria-label": name, title: name, onclick: () => mutate(f, { panel: true }) }, "×");
const copyButton = () => h("div", { style: "margin-top:18px" }, h("button", { class: "btn small", onclick: () => duplicate(sel), title: "Ctrl+D" }, "Duplicate"));
const nameField = (i) => textField("Name", () => i.name, (v) => { i.name = v; }, "name" + i.id);
const noteField = (i, note) => textField("Caption on the drawing", () => i.note, (v) => { i.note = v; }, "note" + i.id, note);

// What a destination (per block) or a process (per unit of input) uses.
function useTable(item, perBlock) {
  const per = perBlock ? "per block" : `per ${unitOf(item.input)} of input`;
  const cards = Object.keys(item.use).map((rid) => {
    const r = find("resources", rid), name = r?.name || rid;
    return h("div", { class: "card" },
      h("div", { class: "cardhead" }, h("b", {}, name), h("span", { class: "hint flat" }, r ? limitText(r) : ""), closeButton(`Stop using ${name}`, () => { delete item.use[rid]; if (!perBlock) delete item.use_per[rid]; })),
      formulaBox(`Use of ${name}, ${per}`, () => item.use[rid], (v) => { item.use[rid] = v ?? ""; }, `use${item.id}${rid}`, { number: !perBlock, placeholder: per }),
      !perBlock && perContent("Use of " + name, () => item.use_per[rid], (v) => { if (v) item.use_per[rid] = v; else delete item.use_per[rid]; }, `useper${item.id}${rid}`));
  });
  if (!spec.resources.length) return [h("div", { class: "empty" }, "No resources yet. Add one on the left.")];
  return [cards, addSelect("Use another resource…", spec.resources.filter((r) => !(r.id in item.use)).map((r) => [r.id, r.name]), (id) => { item.use[id] = perBlock ? blockTonnes() : 1; })];
}
// One number per unit of each content. `get` and `set` hold a table, or nothing.
function perContent(name, get, set, key) {
  return spec.contents.map((c) => numberField(`${name} per ${c.unit || "unit"} of ${c.name}`, () => get()?.[c.id], (v) => {
    const all = { ...get() };
    if (blank(v)) delete all[c.id]; else all[c.id] = v;
    set(Object.keys(all).length ? all : null);
  }, key + c.id, { placeholder: "0" }));
}
// The content formulas of a yield.
const carryFields = (o) => spec.contents.map((c) => formulaField(`${c.name} in it, ${c.unit || "units"}`, () => o.carries[c.id], (v) => { if (blank(v)) delete o.carries[c.id]; else o.carries[c.id] = v; }, "carry" + o.id + c.id, { empty: "None" }));
// How a step makes material `id`: tonnes and contents out, per unit of each in.
function ratesTable(p, id) {
  const unit = unitOf(p.input), name = labelOf("materials", id);
  const rows = [["", `${name}, ${unitOf(id)}`], ...spec.contents.map((c) => [c.id, `${c.name}, ${c.unit || "units"}`])];
  const cols = [["", `per ${unit} in`], ...spec.contents.map((c) => ["" + c.id, `per ${c.unit || "unit"} of ${c.name} in`])];
  const get = (made, per) => (made || per ? p.rates[id]?.[made]?.[per] : p.outputs[id]);
  const set = (made, per, v) => {
    if (!made && !per) { p.outputs[id] = v ?? 0; return; }
    const row = ((p.rates[id] ||= {})[made] ||= {});
    if (blank(v)) delete row[per]; else row[per] = v;
    if (!Object.keys(row).length) delete p.rates[id][made];
    if (!Object.keys(p.rates[id]).length) delete p.rates[id];
  };
  const inputs = [];
  const hints = () => inputs.forEach(({ i, made, per }) => {
    const kept = made && made === per && !p.rates[id]?.[made];  // an empty row keeps the grade
    i.placeholder = kept ? (Object.keys(p.rates[id]?.[""] || {}).length ? "?" : showNumber(p.outputs[id])) : "0";
  });
  const cell = (made, per, title) => {
    const i = h("input", { class: "f", type: "text", value: showNumber(get(made, per)), "aria-label": title, title, spellcheck: "false", oninput: () => { mutate(() => set(made, per, parseNumber(i.value)), { key: `rate${p.id}${id}${made}/${per}` }); hints(); } });
    inputs.push({ i, made, per });
    return h("td", {}, i);
  };
  const out = [h("table", { class: "rates" }, h("tr", {}, h("th", {}, "Made"), cols.map(([, t]) => h("th", {}, t))),
    rows.map(([made, t]) => h("tr", {}, h("td", {}, t), cols.map(([per, ct]) => cell(made, per, `${t} ${ct}`))))),
    hint("Leave a content's whole row empty to keep the grade of what goes in.")];
  hints();
  return out;
}
function yieldCard(o, name) {
  return h("div", { class: "card" }, h("div", { class: "cardhead" }, h("b", {}, name), closeButton(`Remove ${name}`, () => { spec.outputs = spec.outputs.filter((x) => x.id !== o.id); })),
    formulaBox(`Yield of ${name}`, () => o.yield, (v) => { o.yield = v; }, "yield" + o.id), carryFields(o));
}
const issueBox = (i, click) => h(click ? "button" : "div", { class: "issue " + i.level, onclick: click }, h("i", {}, i.level === "error" ? "✕" : "!"), h("span", {}, i.message));
const issuesFor = (kind, id) => h("div", { class: "issues" }, issuesOf(kind, id).map((i) => issueBox(i)));
function issueList() {
  if (!check.issues.length) return [h("div", { class: "hint flat" }, check.size ? "No problems found." : "Checking…")];
  return [...check.issues].sort((a, b) => a.level.localeCompare(b.level)).map((i) => issueBox(i, () => {
    if (i.kind === "pit") select({ kind: "pit" });
    else if (i.kind && find(i.kind, i.id)) select({ kind: i.kind, id: i.id });
  }));
}
function sizeText() {
  const z = check.size;
  if (!z) return "";
  const builds = z.build_variables ? ` There are ${commas(z.patterns)} build plans to choose from.` : "";
  return `${short(z.block_variables)} block choices (${short(z.blocks)} blocks × ${z.destinations} ${z.destinations > z.paths ? `routes, from ${z.paths} paths and their options,` : "paths"} × ${z.periods} periods) and ${commas(z.flow_variables)} flows.${builds}`;
}
function renderIssues() {  // new messages, without touching what is being typed
  if (!sel) { $("#issues")?.replaceChildren(...issueList()); $("#size")?.replaceChildren(sizeText()); }
  else if (sel.kind !== "link") $("#right .issues")?.replaceWith(issuesFor(sel.kind, sel.id));
}

// ---------------------------------------------------------------- the right panel
function renderRight() {
  previews = [];
  const panels = { destinations: destinationPanel, materials: materialPanel, processes: processPanel, sinks: sinkPanel, outputs: yieldPanel, resources: resourcePanel, investments: investmentPanel, blends: blendPanel, contents: contentPanel };
  const body = !sel ? problemPanel() : sel.kind === "pit" ? pitPanel() : sel.kind === "link" ? linkPanel() : panels[sel.kind](find(sel.kind, sel.id));
  $("#right").replaceChildren(...body.flat(9).filter((k) => k != null && k !== false));
}
function problemPanel() {
  const v = spec.solve;
  return [
    titlebar("Problem", spec.name || "Untitled", false),
    section("Checks", h("div", { id: "issues" }, issueList())),
    textField("Notes", () => spec.notes, (x) => { spec.notes = x; }, "notes", null, true),
    section("Size", h("div", { class: "hint flat", id: "size" }, sizeText())),
    section("How to solve it",
      selectField("Precision", [["accurate", "Accurate"], ["crude", "Quick"]], () => v.precision, (x) => { v.precision = x; }, "Quick suits big pits, but may break limits a little.", false),
      selectField("Pit solver", [["auto", "Automatic"], ["ortools", "Processor"], ["gpu", "Graphics card"]], () => v.max_flow, (x) => { v.max_flow = x; }, "Automatic uses the graphics card if it can, else the processor.", false),
      selectField("Master solver", [["auto", "Automatic"], ["cpu", "Processor"], ["gpu", "Graphics card"]], () => v.master, (x) => { v.master = x; }, "On the processor, HiGHS solves the master problem. On the graphics card, Jaddle races HiGHS and the first to finish is used. Automatic uses the graphics card if it can.", false),
      checkField("Leave out blocks that can never pay", () => v.pit_limit, (x) => { v.pit_limit = x; }, "Finds the ultimate pit first and plans only with its blocks. The best plan is worth the same, and the problem can be much smaller."),
      checkField("Make a block schedule", () => v.schedule, (x) => { v.schedule = x; }, "Gives each block one period. The LP alone may split blocks across periods."),
      h("div", { class: "two" }, intField("Extra random tries", () => v.restarts, (x) => { v.restarts = x; }, "restarts", 0, 10000), intField("Most build plans to solve", () => v.max_solves, (x) => { v.max_solves = x; }, "max_solves", 1, 10000)),
      selectField("Compare with HiGHS", [["always", "Yes"], ["never", "No"]], () => v.highs, (x) => { v.highs = x; }, "A second solver that checks the LP's value.", false))];
}
function pitPanel() {
  const p = spec.pit;
  const rate = h("input", { type: "text", value: typeof p.discount_rate === "number" ? String(+(p.discount_rate * 100).toPrecision(8)) : p.discount_rate ?? "", "aria-label": "Discount rate in percent", oninput: () => {
    const ok = rate.value.trim() !== "" && isFinite(rate.value);
    rate.classList.toggle("bad", !ok);
    if (ok) mutate(() => { p.discount_rate = +(Number(rate.value) / 100).toPrecision(10); }, { key: "rate" });
  } });
  const fields = p.fields.map((f) => {
    const name = h("input", { type: "text", class: "f", value: f.name, "aria-label": "Field name", spellcheck: "false", onchange: () => renameField(f, name) });
    return h("div", { class: "card" }, h("div", { class: "cardhead" }, name, closeButton(`Delete ${f.name}`, () => { p.fields = p.fields.filter((x) => x !== f); })), formulaBox("Formula of " + f.name, () => f.formula, (v) => { f.formula = v; }, "field" + f.name, { any: true }));
  });
  const newField = () => mutate(() => {
    const used = new Set(p.fields.map((f) => f.name));
    let n = 1;
    while (used.has("field" + n)) n++;
    p.fields.push({ name: "field" + n, formula: "" });
  }, { panel: true });
  return [
    titlebar("Pit", p.name || p.instance, false), issuesFor("pit"),
    textField("Name", () => p.name, (v) => { p.name = v; }, "pitname"),
    selectField("Block model", instances.map((i) => [i.name, i.name]), () => p.instance, (v) => { p.instance = v; loadPit(); }, "A folder in data/minelib."),
    h("button", { class: "btn small", style: "margin-bottom:10px", onclick: () => addPitDialog() }, "+ Add a pit"),
    h("div", { class: "two" }, intField("Periods", () => p.periods, (v) => { p.periods = v; }, "periods", 1, 200), field("Discount rate, %", rate)),
    formulaField("Tonnes of a block", () => p.tonnes, (v) => { p.tonnes = v; }, "tonnes"),
    formulaField("Grade of a block", () => p.grade, (v) => { p.grade = v; }, "grade", { empty: "Optional. Colours the 3D view." }),
    textField("Name of the grade", () => p.grade_label, (v) => { p.grade_label = v; }, "gradelabel"),
    section("Block fields", h("div", { class: "hint flat", style: "margin-bottom:8px" }, "Name anything you work out from the block model, then use the name in any formula."), fields, h("button", { class: "btn small", onclick: newField }, "+ Add a field")),
    section("What formulas can use",
      pit && h("details", { open: !p.fields.length }, h("summary", {}, "Columns of this block model"), h("table", { class: "cols" }, pit.columns.map((c) => h("tr", {}, h("td", {}, c.name), h("td", {}, [c.label, c.kind === "text" ? c.values.join(", ") : `${fmt(c.min, 3)} to ${fmt(c.max, 3)}`].filter(Boolean).join(": ")))))),
      h("details", {}, h("summary", {}, "Functions"), h("table", { class: "cols wrap" }, functions.map(([a, b]) => h("tr", {}, h("td", {}, a), h("td", {}, b))))),
      h("div", { class: "hint" }, "Also + − * / ^, comparisons (<, <=, >, >=, ==, !=), and, or, not. Put text in quotes: c0 == \"FROR\"."))];
}
// Renaming a field renames it in every formula.
function renameField(f, input) {
  const from = f.name, to = input.value.trim();
  if (to === from) return;
  const no = !/^[A-Za-z_]\w*$/.test(to) ? "Use only letters, digits and _, and don't start with a digit."
    : spec.pit.fields.some((g) => g.name === to) ? "Another field has that name."
    : pit?.columns.some((c) => c.name === to) ? "A column has that name."
    : nameList().some(([n]) => n === to + "(") ? "A function has that name." : null;
  if (no) { toast(no); input.value = from; return; }
  const word = new RegExp(`\\b${from}\\b`, "g");
  const sub = (v) => (typeof v === "string" ? v.replace(word, to) : Array.isArray(v) ? v.map(sub) : v);
  const each = (o, ...keys) => { for (const k of keys) if (o[k] !== "inf" && k in o) o[k] = sub(o[k]); };
  const all = (o) => { for (const k of Object.keys(o)) if (!["worst", "average"].includes(o[k])) o[k] = sub(o[k]); };
  mutate(() => {
    each(spec.pit, "tonnes", "grade");
    for (const g of spec.pit.fields) each(g, "formula");
    for (const r of spec.resources) each(r, "lower", "upper");
    for (const d of spec.destinations) { each(d, "profit"); all(d.use); }
    for (const o of spec.outputs) { each(o, "yield"); all(o.carries); }
    for (const m of spec.materials) { each(m, "capacity"); for (const k of Object.keys(m.contents)) if (!["lowest", "average", "highest"].includes(m.contents[k])) m.contents[k] = sub(m.contents[k]); }
    for (const p of spec.processes) { each(p, "value", "limit"); all(p.use); all(p.outputs); all(p.sinks); all(p.value_per); Object.values(p.use_per).forEach(all); for (const rows of Object.values(p.rates)) Object.values(rows).forEach(all); }
    for (const k of spec.sinks) { each(k, "price"); all(k.pays); }
    for (const i of spec.investments) each(i, "added", "capex");
    for (const b of spec.blends) { each(b, "grade", "tonnes", "lower", "upper"); for (const o of [b.processes, b.yields, b.counts]) all(o); }
    f.name = to;
  }, { panel: true });
}
function destinationPanel(d) {
  const made = spec.outputs.filter((o) => o.destination === d.id), free = spec.materials.filter((m) => !made.some((o) => o.material === m.id));
  return [
    titlebar("Path", d.name), issuesFor("destinations", d.id), resultsFor("destinations", d), nameField(d), noteField(d),
    formulaField("What a block earns here", () => d.profit, (v) => { d.profit = v; }, "profit" + d.id, { empty: "Nothing", hint: "Not counting what is made from it. Costs are negative." }),
    section("What a block makes here", made.map((o) => yieldCard(o, labelOf("materials", o.material))),
      addSelect("Add a material it makes…", free.map((m) => [m.id, m.name]), (id) => { spec.outputs.push({ id: newId("y"), destination: d.id, material: id, yield: blockTonnes() }); })),
    section("What a block uses here", useTable(d, true)), copyButton()];
}
function yieldPanel(o) {
  const m = labelOf("materials", o.material), d = labelOf("destinations", o.destination);
  return [
    titlebar("Yield", `${d} → ${m}`), issuesFor("outputs", o.id), resultsFor("outputs", o),
    formulaField(`${m} from each block`, () => o.yield, (v) => { o.yield = v; }, "yield" + o.id, { hint: `How much ${m} a whole block makes when it goes to ${d}. To let only some blocks count, use where(test, amount, 0).` }),
    carryFields(o), goTo(`Go to ${d}`, { kind: "destinations", id: o.destination }), goTo(`Go to ${m}`, { kind: "materials", id: o.material })];
}
function materialPanel(m) {
  const mode = !stored(m) ? "0" : m.capacity === "inf" ? "inf" : "n";
  return [
    titlebar(stored(m) ? "Stockpile" : "Material", m.name), issuesFor("materials", m.id), resultsFor("materials", m),
    h("div", { class: "two" }, nameField(m), textField("Unit", () => m.unit, (v) => { m.unit = v; }, "unit" + m.id)), noteField(m),
    selectField("Storage", [["0", "None: used in the period it is made"], ["inf", "Unlimited stockpile"], ["n", "Stockpile with a limit"]], () => mode, (v) => { m.capacity = v === "0" ? 0 : v === "inf" ? "inf" : 1000000; }),
    mode === "n" && numberField(`Most it can hold, ${m.unit || "units"}`, () => m.capacity, (v) => { m.capacity = v || 1; }, "cap" + m.id),
    mode !== "0" && spec.contents.length > 0 && section("What a tonne taken from it holds", h("div", { class: "hint flat", style: "margin-bottom:8px" }, "Material mixes in a stockpile, so every tonne out counts the same."), spec.contents.map((c) => pileField(m, c))),
    section("Made by", spec.outputs.filter((o) => o.material === m.id).map((o) => goTo(`Blocks sent to ${labelOf("destinations", o.destination)}`, { kind: "outputs", id: o.id })), spec.processes.filter((p) => m.id in p.outputs).map((p) => goTo(p.name, { kind: "processes", id: p.id }))),
    section("Used by", spec.processes.filter((p) => p.input === m.id).map((p) => goTo(p.name, { kind: "processes", id: p.id }))), copyButton()];
}
function pileField(m, c) {
  const v = m.contents[c.id], mode = blank(v) ? "lowest" : ["lowest", "average", "highest"].includes(v) ? v : "n";
  return [selectField(c.name, [["lowest", "The lowest grade that can go in"], ["average", "The average grade that can go in"], ["highest", "The highest grade that can go in"], ["n", "A grade I type"]], () => mode, (x) => { m.contents[c.id] = x === "n" ? 0 : x; }),
    mode === "n" && numberField(`${c.unit || "Units"} of ${c.name} per ${m.unit || "unit"}`, () => m.contents[c.id], (x) => { m.contents[c.id] = x ?? 0; }, "pile" + m.id + c.id)];
}
function contentPanel(c) {
  const carriers = spec.outputs.filter((o) => c.id in o.carries), payers = spec.sinks.filter((k) => c.id in k.pays);
  return [
    titlebar("Content", c.name), issuesFor("contents", c.id),
    h("div", { class: "hint flat", style: "margin-bottom:10px" }, "Something materials hold besides their tonnes. Yields say how much each block has, and processing can change it. Sinks can pay for it, and grade targets can limit it."),
    h("div", { class: "two" }, nameField(c), textField("Unit", () => c.unit, (v) => { c.unit = v; }, "unit" + c.id)),
    section("From blocks in", carriers.map((o) => goTo(`${labelOf("destinations", o.destination)} → ${labelOf("materials", o.material)}`, { kind: "outputs", id: o.id }))),
    section("Paid for by", payers.map((k) => goTo(k.name, { kind: "sinks", id: k.id }))),
    section("Grade targets", spec.blends.filter((b) => b.content === c.id).map((b) => goTo(b.name, { kind: "blends", id: b.id })))];
}
function processPanel(p) {
  const unit = unitOf(p.input), others = spec.processes.filter((x) => x !== p && x.input === p.input && !blank(p.input)), word = kindName("processes", p);
  const rates = (to, kind, text) => [
    Object.keys(p[to]).map((id) => h("div", { class: "card" }, h("div", { class: "cardhead" }, h("b", {}, labelOf(kind, id)), h("span", { class: "hint flat" }, `per ${unit} in`), closeButton(`Remove ${labelOf(kind, id)}`, () => { delete p[to][id]; if (to === "outputs") delete p.rates[id]; })), to === "outputs" && spec.contents.length ? ratesTable(p, id) : formulaBox(`${labelOf(kind, id)} per ${unit} in`, () => p[to][id], (v) => { p[to][id] = v ?? 0; }, to + p.id + id, { number: true }))),
    addSelect(text, spec[kind].filter((k) => !(k.id in p[to]) && k.id !== p.input).map((k) => [k.id, k.name]), (id) => { p[to][id] = 1; })];
  return [
    titlebar(word, p.name), issuesFor("processes", p.id), resultsFor("processes", p), nameField(p), noteField(p, "Leave empty to show its value and whether it is capped."),
    selectField("Takes", spec.materials.map((m) => [m.id, m.name]), () => p.input, (v) => { p.input = v; delete p.outputs[v]; delete p.rates[v]; }),
    p.role === "processing" && h("div", { class: "fieldset" }, others.length > 0 && h("div", { class: "hint flat" }, `Other ways to use ${labelOf("materials", p.input)}: ${others.map((x) => x.name).join(", ")}.`), h("button", { class: "btn small", disabled: blank(p.input), title: "Another way of treating the same material. The plan chooses between them.", onclick: () => addOption(p) }, "+ Add another option")),
    numberField(`Earns per ${unit} in`, () => p.value, (v) => { p.value = v ?? 0; }, "value" + p.id, { hint: "Costs are negative. What sinks pay is added to this." }),
    perContent("Earns", () => p.value_per, (v) => { p.value_per = v || {}; }, "valueper" + p.id),
    periodsField(`Most it can take per period, ${unit}`, () => p.limit, (v) => { p.limit = v; }, "limit" + p.id, { placeholder: "no limit of its own" }),
    section("Makes", rates("outputs", "materials", "Add a material it makes…")), section("Sends to", rates("sinks", "sinks", "Add a sink…")), section("Uses", useTable(p, false)), copyButton()];
}
function sinkPanel(k) {
  const feeders = spec.processes.filter((p) => k.id in p.sinks), unit = feeders.length ? unitOf(feeders[0].input) : "unit";
  return [
    titlebar("Sink", k.name), issuesFor("sinks", k.id), resultsFor("sinks", k), nameField(k),
    numberField(`Pays per ${unit}`, () => k.price, (v) => { k.price = v ?? 0; }, "price" + k.id, { hint: "0 for a dump." }),
    perContent("Pays", () => k.pays, (v) => { k.pays = v || {}; }, "pays" + k.id),
    section("Fed by", feeders.map((p) => goTo(p.name, { kind: "processes", id: p.id }))),
    section("Grade targets", spec.blends.filter((b) => b.sinks.includes(k.id)).map((b) => goTo(b.name, { kind: "blends", id: b.id })),
      h("button", { class: "btn small", onclick: () => { let b; mutate(() => { b = addBlend(`${k.name} grade`, { sinks: [k.id] }); }); select({ kind: "blends", id: b.id }); } }, "+ Add a grade target")), copyButton()];
}
function linkPanel() {
  const { to, id } = sel, p = find("processes", sel.process), kind = to === "sinks" ? "sinks" : "materials", name = labelOf(kind, id);
  const links = [goTo(`Go to ${p.name}`, { kind: "processes", id: p.id }), goTo(`Go to ${name}`, { kind, id })];
  if (to === "input") return [titlebar("Connection", `${name} → ${p.name}`), h("div", { class: "hint flat", style: "margin-bottom:10px" }, `${p.name} takes ${name}. If you delete this, the step has no input.`), links];
  if (to === "outputs" && spec.contents.length) return [titlebar("Connection", `${p.name} → ${name}`), ratesTable(p, id), links];
  return [titlebar("Connection", `${p.name} → ${name}`), numberField(`${name} per ${unitOf(p.input)} of ${labelOf("materials", p.input) || "input"}`, () => p[to][id], (v) => { p[to][id] = v ?? 0; }, to + p.id + id), links];
}
function resourcePanel(r) {
  const both = ["destinations", "processes"];
  const users = both.flatMap((k) => spec[k].filter((i) => r.id in i.use).map((i) => goTo(i.name, { kind: k, id: i.id })));
  const others = both.flatMap((k) => spec[k].filter((i) => !(r.id in i.use)).map((i) => [k + "/" + i.id, i.name]));
  const invest = () => { let i; mutate(() => { i = addInvestment(r); }); select({ kind: "investments", id: i.id }); };
  return [
    titlebar("Resource", r.name), issuesFor("resources", r.id), resultsFor("resources", r),
    h("div", { class: "two" }, nameField(r), textField("Unit", () => r.unit, (v) => { r.unit = v; }, "unit" + r.id)),
    periodsField("Most per period", () => r.upper, (v) => { r.upper = v; }, "upper" + r.id, { placeholder: "no limit", hint: "Use 0 for a plant that isn't built yet. You can type 1.2M or 650k." }),
    periodsField("Least per period", () => r.lower, (v) => { r.lower = v; }, "lower" + r.id, { placeholder: "none" }),
    checkField("Draw as a plant", () => r.box, (v) => { r.box = v; }, "A dashed box around everything that uses it."),
    section("Used by", users, addSelect("Add something that uses it…", others, (v) => { const [k, id] = v.split("/"); find(k, id).use[r.id] = k === "destinations" ? blockTonnes() : 1; })),
    section("Investments", spec.investments.filter((i) => i.resource === r.id).map((i) => goTo(i.name, { kind: "investments", id: i.id })), h("button", { class: "btn small", onclick: invest }, "+ Add an investment")), copyButton()];
}
function investmentPanel(i) {
  return [
    titlebar("Investment", i.name), issuesFor("investments", i.id), resultsFor("investments", i),
    h("div", { class: "hint flat", style: "margin-bottom:10px" }, "Can be built once. From then on, the resource's limit is higher."), nameField(i),
    selectField("Adds to", spec.resources.map((r) => [r.id, r.name]), () => i.resource, (v) => { i.resource = v; }),
    periodsField(`Capacity added per period, ${find("resources", i.resource)?.unit || "units"}`, () => i.added, (v) => { i.added = v; }, "added" + i.id),
    numberField("Cost", () => i.capex, (v) => { i.capex = v ?? 0; }, "capex" + i.id, { hint: "Paid once, in the period it is built. It is then discounted." }),
    h("div", { class: "two" }, intField("First period", () => i.first, (v) => { i.first = v; }, "first" + i.id, 1, 200), intField("Last period", () => i.last, (v) => { i.last = v; }, "last" + i.id, 1, 200)),
    goTo(`Go to ${labelOf("resources", i.resource)}`, { kind: "resources", id: i.resource }), copyButton()];
}
function blendPanel(b) {
  const tick = (kind, i) => {
    const on = kind === "processes" ? i.id in b.processes : b[kind].includes(i.id);
    const c = h("input", { type: "checkbox", checked: on, onchange: () => mutate(() => {
      if (kind !== "processes") b[kind] = c.checked ? [...b[kind], i.id] : b[kind].filter((d) => d !== i.id);
      else if (c.checked) b.processes[i.id] = "worst";
      else delete b.processes[i.id];
    }, { panel: true }) });
    return h("label", { class: "check", style: "margin-bottom:4px" }, c, h("span", {}, i.name));
  };
  const counted = (key) => (p) => {
    const v = b[key][p.id] ?? "worst", mode = v === "worst" || v === "average" ? v : "n";
    const pick = h("select", { "aria-label": "Grade of " + p.name, onchange: () => mutate(() => { b[key][p.id] = pick.value === "n" ? 0 : pick.value; }, { panel: true }) },
      [["worst", "Worst grade that can go in (safe)"], ["average", "Average grade that can go in"], ["n", "A grade I type"]].map(([x, t]) => h("option", { value: x }, t)));
    pick.value = mode;
    return h("div", { class: "card" }, h("div", { class: "cardhead" }, h("b", {}, p.name)), pick, mode === "n" && h("div", { style: "margin-top:6px" }, formulaBox("Grade of " + p.name, () => b[key][p.id], (x) => { b[key][p.id] = x ?? 0; }, "bgrade" + key + b.id + p.id, { number: true })));
  };
  const fed = spec.processes.filter((p) => p.id in b.processes);
  // What reaches the sinks, as the last check worked it out.
  const from = (b.sinks.length && check.sources?.[b.id]) || { outputs: [], processes: [] };
  const yields = from.outputs.map((id) => find("outputs", id)).filter(Boolean), flows = from.processes.map((id) => find("processes", id)).filter(Boolean);
  const oneYield = (o) => formulaField(`${labelOf("materials", o.material)} from ${labelOf("destinations", o.destination)}`, () => b.yields[o.id], (v) => { if (blank(v)) delete b.yields[o.id]; else b.yields[o.id] = v; }, "byield" + b.id + o.id, { empty: "The grade of a block, as above" });
  return [
    titlebar("Grade target", b.name), issuesFor("blends", b.id), resultsFor("blends", b),
    h("div", { class: "hint flat", style: "margin-bottom:10px" }, "Keeps the average grade of a feed, or of what reaches a sink, within limits in every period."), nameField(b),
    periodsField("Lowest average grade", () => b.lower, (v) => { b.lower = v; }, "lower" + b.id, { placeholder: "none" }),
    periodsField("Highest average grade", () => b.upper, (v) => { b.upper = v; }, "upper" + b.id, { placeholder: "none" }),
    spec.contents.length > 0 && selectField("Grade of", [["", "A block formula"], ...spec.contents.map((c) => [c.id, `${c.name} per tonne`])], () => b.content || "", (v) => { if (!v) { delete b.content; return; } b.content = v; b.destinations = []; for (const k of Object.keys(b.processes)) b.processes[k] = "worst"; }, b.content && "Followed through every step, so it works after processing too."),
    !b.content && formulaField("Grade of a block", () => b.grade, (v) => { b.grade = v; }, "grade" + b.id),
    !b.content && b.destinations.length > 0 && formulaField("Weight of a block", () => b.tonnes, (v) => { b.tonnes = v; }, "weight" + b.id, { hint: "Usually its tonnes." }),
    !b.content && section("The feed: blocks sent to", spec.destinations.map((d) => tick("destinations", d))), section("The feed: material taken by", spec.processes.map((p) => tick("processes", p))),
    !b.content && fed.length > 0 && section("What grade that material counts at", fed.map(counted("processes"))),
    section("What reaches", spec.sinks.map((k) => tick("sinks", k))),
    yields.length > 0 && section("Grade at the sink: followed from each block", yields.map(oneYield)),
    flows.length > 0 && section("Grade at the sink: counted at one grade", h("div", { class: "hint flat", style: "margin-bottom:8px" }, "Each block's grade can't be followed past a stockpile, a split with other sinks, or a step that changes the material."), flows.map(counted("counts"))), copyButton()];
}
