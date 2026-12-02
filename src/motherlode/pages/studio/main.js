"use strict";
// Files, dialogs, shortcuts, and starting up.

function download(name, text, type = "application/json") {
  const a = h("a", { href: URL.createObjectURL(new Blob([text], { type })), download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}
const dlg = $("#dlg");
function dialog(...kids) {
  dlg.replaceChildren(...kids.flat(9).filter(Boolean));
  if (!dlg.open) dlg.showModal();
}
const foot = (...buttons) => h("div", { class: "foot" }, buttons);
const cancel = () => h("button", { class: "btn", onclick: () => dlg.close() }, "Cancel");
const unsaved = () => !!spec && JSON.stringify(spec) !== savedJson;
const lossNote = () => unsaved() && h("div", { class: "hint" }, "Your current problem has changes that aren't saved. They will be lost.");

async function loadPit() {
  const name = spec.pit.instance;
  pit = null;
  draw();
  try {
    const p = await api("/api/instance" + query({ name }));
    if (spec.pit.instance !== name) return;
    pit = p;
    draw();
    renderLeft();
    if (sel?.kind === "pit") renderRight();
  } catch (e) { toast(e.message); }
}
function adopt(p, name) {  // start working on another problem
  stopPlaying();
  spec = normalise(p);
  if ([spec.pit, ...NODES.flatMap((k) => spec[k])].some((i) => i.x == null || i.y == null)) tidy(spec);
  undoStack = [];
  redoStack = [];
  sel = null;
  result = null;
  check = { issues: [], numbers: {}, size: null };
  savedName = name;
  savedJson = name ? JSON.stringify(spec) : "";
  openDrawer(busy());
  loadPit();
  changed(true);
  renderDrawer();
  requestAnimationFrame(fit);
}
function newDialog() {
  const kinds = [["demo", "Processing demo", "Two mill options, a concentrate, tailings, a stockpile and an optional plant"], ["plain", "The pit's own problem", "The destinations and limits in its model file"], ["blank", "Blank", "Only the pit"]];
  let name = instances.some((i) => i.name === spec?.pit.instance) ? spec.pit.instance : instances[0]?.name, kind = "demo";
  const err = h("div", { class: "err" });
  const create = async (e) => {
    e.target.disabled = true;
    e.target.textContent = "Reading the pit…";
    try {
      const p = await api("/api/template" + query({ instance: name, kind }));
      dlg.close();
      adopt(p, null);
    } catch (x) { err.textContent = x.message; e.target.disabled = false; e.target.textContent = "Create"; }
  };
  const show = () => {
    err.textContent = "";
    dialog(h("h1", {}, "New problem"), lossNote(),
      h("h2", {}, "Pit"), instances.length ? h("div", { class: "choice" }, instances.map((i) => h("button", { "aria-pressed": String(i.name === name), onclick: () => { name = i.name; show(); } }, h("b", {}, i.name), h("small", {}, `${short(i.bytes)}B block file`)))) : h("div", { class: "hint" }, `No mines found. Put each one in its own folder in ${dataFolder}, then reload this page.`),
      h("h2", {}, "Start from"), h("div", { class: "choice" }, kinds.map(([k, t, d]) => h("button", { "aria-pressed": String(k === kind), onclick: () => { kind = k; show(); } }, h("b", {}, t), h("small", {}, d)))),
      err, foot(spec && cancel(), h("button", { class: "btn primary", disabled: !name, onclick: create }, "Create")));
  };
  show();
}
async function openDialog() {
  const open = async (name) => {
    try {
      const p = await api("/api/problem" + query({ name }));
      dlg.close();
      adopt(p, name);
    } catch (e) { toast(e.message); }
  };
  try {
    const { problems } = await api("/api/problems");
    dialog(h("h1", {}, "Open a problem"), lossNote(), problems.length ? h("div", { class: "list" }, problems.map((p) => h("button", { class: "row", onclick: () => open(p.name) }, h("b", {}, p.name), h("span", {}, new Date(p.time * 1000).toLocaleString())))) : h("div", { class: "hint" }, "No saved problems yet."), foot(cancel()));
  } catch (e) { toast(e.message); }
}
async function save(name, overwrite) {
  const json = JSON.stringify(spec);
  try {
    const r = await api("/api/save", { name, problem: spec, overwrite });
    savedName = r.name;
    savedJson = json;
    keepDraft();
    renderTop();
    if (dlg.open) dlg.close();
    toast(`Saved as problems/${r.name}.json`);
  } catch (e) {
    if (e.message !== "exists") return toast(e.message);
    dialog(h("h1", {}, "Replace it?"), h("p", {}, `There is already a problem called “${name}”.`), foot(h("button", { class: "btn", onclick: () => saveDialog(name) }, "Choose another name"), h("button", { class: "btn primary", onclick: () => save(name, true) }, "Replace")));
  }
}
function saveDialog(name) {
  const i = h("input", { type: "text", value: name ?? savedName ?? spec.name ?? "", "aria-label": "File name", onkeydown: (e) => { if (e.key === "Enter") go(); } });
  const go = () => save(i.value.trim(), false);
  dialog(h("h1", {}, "Save as"), h("div", { class: "hint", style: "margin-bottom:8px" }, "It goes in the problems folder."), i, foot(cancel(), h("button", { class: "btn primary", onclick: go }, "Save")));
  i.select();
}
const quickSave = () => (savedName ? save(savedName, true) : saveDialog());
function importFile() {
  const i = h("input", { type: "file", accept: ".json,application/json", onchange: async () => {
    try {
      const p = JSON.parse(await i.files[0].text());
      await api("/api/check", p);  // refuses what isn't a problem file
      adopt(p, null);
    } catch (e) { toast("Can't open that file. " + e.message); }
  } });
  i.click();
}

// ---------------------------------------------------------------- buttons and shortcuts
$("#name").addEventListener("input", (e) => mutate(() => { spec.name = e.target.value; }, { key: "name", panel: !sel }));
$("#bNew").onclick = newDialog;
$("#bOpen").onclick = openDialog;
$("#bSave").onclick = quickSave;
$("#bSolve").onclick = solve;
$("#bMore").onclick = () => {
  const b = $("#bMore").getBoundingClientRect();
  menu(b.left, b.bottom + 4, [["Save as…", "", () => saveDialog()], ["Download", "as a JSON problem file", () => download(`${spec.name || "problem"}.json`, JSON.stringify(spec, null, 1))], ["Open from a file…", "a JSON problem file", importFile]]);
};
const undo = () => step(undoStack, redoStack), redo = () => step(redoStack, undoStack);
$("#bUndo").onclick = undo;
$("#bRedo").onclick = redo;
$("#bTheme").onclick = () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  store.set("studio-theme", next);
};
$("#status").onclick = () => select(null);
$("#bTidy").onclick = () => { mutate(() => tidy(spec)); fit(); };
$("#bFit").onclick = fit;
$("#bWide").onclick = () => {
  const on = document.body.classList.toggle("wide");
  $("#bWide").setAttribute("aria-pressed", String(on));
  fit();
};
const zoomMiddle = (f) => { const b = svg.getBoundingClientRect(); zoom(f, b.width / 2, b.height / 2); };
$("#bIn").onclick = () => zoomMiddle(1.2);
$("#bOut").onclick = () => zoomMiddle(1 / 1.2);
addEventListener("keydown", (e) => {
  if (!spec || dlg.open) return;
  const el = document.activeElement, typing = /^(INPUT|TEXTAREA|SELECT)$/.test(el?.tagName) && el.type !== "range";
  const mod = e.ctrlKey || e.metaKey, k = e.key.toLowerCase();
  const run = (f) => { e.preventDefault(); f(); };
  if (mod && k === "s") run(quickSave);
  else if (mod && k === "enter") run(() => { if (!busy() && !$("#bSolve").disabled) solve(); });
  else if (typing) return;
  else if (mod && k === "z") run(e.shiftKey ? redo : undo);
  else if (mod && k === "y") run(redo);
  else if (mod && k === "d") run(() => duplicate(sel));
  else if ((k === "delete" || k === "backspace") && sel) run(() => removeItem(sel));
  else if (k === "escape") select(null);
});
addEventListener("resize", debounce(() => spec && fit(), 150));

// ---------------------------------------------------------------- start
(async function start() {
  document.documentElement.dataset.theme = store.get("studio-theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  try { ({ instances, functions, data: dataFolder } = await api("/api/instances")); } catch (e) { toast(e.message); return; }
  // Carry on with what was being edited, else the last saved problem, else a demo.
  let draft = null;
  try { draft = JSON.parse(store.get("studio-draft")); } catch { /* none */ }
  try {
    if (draft?.spec?.pit) {
      adopt(draft.spec, null);
      savedName = draft.savedName;
      savedJson = draft.savedJson;
      keepDraft();
      renderTop();
    } else {
      const { problems } = await api("/api/problems");
      if (problems.length) adopt(await api("/api/problem" + query({ name: problems[0].name })), problems[0].name);
      else adopt(await api("/api/template" + query({ instance: instances[0].name, kind: "demo" })), null);
    }
  } catch (e) { toast(e.message); if (!spec) newDialog(); }
  try {
    const state = await api("/api/state");
    if (state.status === "running" || state.status === "stopping") { follow(state.run); tab = "progress"; openDrawer(true); renderDrawer(); }
  } catch { /* nothing running */ }
})();
