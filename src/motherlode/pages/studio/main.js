// SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
// SPDX-License-Identifier: AGPL-3.0-only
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
  check = { issues: [], numbers: {}, size: null, sources: {} };
  savedName = name;
  savedJson = name ? JSON.stringify(spec) : "";
  openDrawer(busy());
  loadPit();
  changed(true);
  renderDrawer();
  requestAnimationFrame(fit);
}
// Add a pit from MineLib files: choose them, send them one by one, and have
// them checked before the pit is added.
const PIT_FILES = [".blocks", ".prec", ".pcpsp", ".cpit", ".upit", ".zip"];
function addPitDialog() {
  let files = [], name = "", named = false, busyNow = false, checking = false, stopped = false, request = null;
  const upload = [...crypto.getRandomValues(new Uint8Array(16))].map((b) => b.toString(16).padStart(2, "0")).join("");
  const err = h("div", { class: "err", role: "alert" }), list = h("div", {}), bar = h("div", { class: "upload", hidden: true }, h("i")), says = h("div", { class: "hint" });
  const picker = h("input", { type: "file", multiple: true, accept: PIT_FILES.join(","), hidden: true, onchange: () => { take([...picker.files]); picker.value = ""; } });
  const nameBox = h("input", { type: "text", "aria-label": "Name of the pit", oninput: () => { named = true; name = nameBox.value.trim(); ready(); } });
  const ending = (f) => PIT_FILES.find((e) => f.name.toLowerCase().endsWith(e));
  const drop = h("button", { class: "drop", onclick: () => picker.click() }, h("b", {}, "Choose files, or drop them here"), h("small", {}, ".blocks and .prec are needed. .pcpsp is recommended. The .zip files from minelib.org work too."));
  const add = h("button", { class: "btn primary", disabled: true, onclick: () => send() }, "Add the pit");
  const ready = () => {
    const kinds = files.map(ending), zip = kinds.includes(".zip");
    const missing = [".blocks", ".prec"].filter((e) => !zip && !kinds.includes(e));
    says.textContent = files.length && missing.length ? `Still needed: ${missing.join(" and ")}` : "";
    add.disabled = busyNow || !files.length || missing.length > 0 || !name;
  };
  const take = (more) => {
    if (busyNow) return;
    err.textContent = "";
    const odd = more.filter((f) => !ending(f));
    if (odd.length) err.textContent = `Left out, as they aren't MineLib files: ${odd.map((f) => f.name).join(", ")}`;
    for (const f of more.filter(ending)) files = [...files.filter((g) => g.name !== f.name), f];
    if (!named && files.length) nameBox.value = name = (files.find((f) => ending(f) === ".blocks") || files[0]).name.replace(/(\.(blocks|prec|pcpsp|cpit|upit|files|zip))+$/i, "");
    show();
  };
  const show = () => {
    list.replaceChildren(...files.map((f) => h("div", { class: "fileline" }, h("span", {}, f.name), h("small", {}, `${short(f.size)}B`), !busyNow && h("button", { class: "btn quiet small", "aria-label": `Leave out ${f.name}`, onclick: () => { files = files.filter((g) => g !== f); show(); } }, "×"))));
    ready();
  };
  const sendOne = (f, done, total) => new Promise((resolve, reject) => {
    const x = request = new XMLHttpRequest();
    x.open("POST", "/api/pit/upload" + query({ upload, file: f.name }));
    x.setRequestHeader("Content-Type", "application/octet-stream");
    x.upload.onprogress = (e) => { bar.firstChild.style.width = `${Math.round(((done + e.loaded) / total) * 100)}%`; };
    x.onload = () => { if (x.status === 200) return resolve(); let m; try { m = JSON.parse(x.responseText).error; } catch { /* not ours */ } reject(new Error(m || "The file didn't arrive")); };
    x.onerror = () => reject(new Error(`${f.name} didn't arrive. Is Motherlode still running?`));
    x.onabort = () => reject(new Error("Stopped"));
    x.send(f);
  });
  const forget = () => api("/api/pit/cancel", { upload }).catch(() => { /* cleared up later */ });
  async function send() {
    busyNow = true;
    err.textContent = "";
    bar.hidden = false;
    nameBox.disabled = drop.disabled = true;
    show();
    try {
      const total = sum(files.map((f) => f.size)) || 1;
      let done = 0;
      for (const f of files) {
        says.textContent = `Sending ${f.name}…`;
        await sendOne(f, done, total);
        done += f.size;
      }
      if (stopped) return;
      checking = true;
      says.textContent = "Checking the files. A big pit can take a minute. You can close this window meanwhile…";
      const pitAdded = await api("/api/pit/add", { upload, name });
      ({ instances } = await api("/api/instances"));
      if (spec) renderRight();
      if (!stopped) { stopped = true; added(pitAdded); } else toast(`Added the pit ${pitAdded.name}. ${pitAdded.warnings.join(" ")}`);
    } catch (e) {
      if (stopped) { if (checking) toast(`The pit wasn't added. ${e.message}`); return; }
      forget();
      busyNow = checking = false;
      bar.hidden = true;
      bar.firstChild.style.width = "0";
      nameBox.disabled = drop.disabled = false;
      show();
      err.textContent = e.message;
    }
  }
  const added = (p) => dialog(h("h1", {}, `Added ${p.name}`),
    h("p", {}, `${commas(p.blocks)} blocks` + (p.model ? `, ${p.periods} period${p.periods === 1 ? "" : "s"}, ${p.destinations} path${p.destinations === 1 ? "" : "s"} and ${p.resources} resource${p.resources === 1 ? "" : "s"}.` : ".")),
    p.warnings.map((w) => h("div", { class: "issue warning" }, h("i", {}, "!"), h("span", {}, w))),
    foot(h("button", { class: "btn", onclick: () => dlg.close() }, "Close"), h("button", { class: "btn primary", onclick: () => newDialog(p.name) }, "Start a problem with it")));
  // Closing the dialog (or Escape) stops what is being sent. Once the files
  // are being checked it is too late: the pit is added, and a note says so.
  dlg.addEventListener("close", () => { if (stopped) return; stopped = true; request?.abort(); if (busyNow && !checking) forget(); }, { once: true });
  dialog(h("h1", {}, "Add a pit"), h("div", { class: "hint", style: "margin-bottom:8px" }, "From files in the MineLib format. They are copied to your data folder."),
    h("div", { ondragover: (e) => { e.preventDefault(); drop.classList.add("over"); }, ondragleave: () => drop.classList.remove("over"), ondrop: (e) => { e.preventDefault(); drop.classList.remove("over"); take([...e.dataTransfer.files]); } }, drop, picker, list),
    h("h2", {}, "Name"), nameBox, bar, says, err, foot(cancel(), add));
  ready();
}
function newDialog(start) {
  const kinds = [["demo", "Processing demo", "Two mill options, a concentrate, tailings, a stockpile and an optional plant"], ["options", "Processing options", "Ore with metal in it, treated one of two ways. Needs a pit with a grade"], ["plain", "The pit's own problem", "The paths and limits in its model file"], ["blank", "Blank", "Only the pit"]];
  let name = instances.some((i) => i.name === spec?.pit.instance) ? spec.pit.instance : instances[0]?.name, kind = "demo";
  if (typeof start === "string") { name = start; kind = instances.find((i) => i.name === start)?.model ? "plain" : "blank"; }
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
      h("h2", {}, "Pit"), instances.length ? h("div", { class: "choice" }, instances.map((i) => h("button", { "aria-pressed": String(i.name === name), onclick: () => { name = i.name; show(); } }, h("b", {}, i.name), h("small", {}, `${short(i.bytes)}B block file`)))) : h("div", { class: "hint" }, "There are no pits yet."),
      h("button", { class: "btn small", onclick: addPitDialog }, "+ Add a pit"),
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
$("#bNew").onclick = () => newDialog();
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
$("#status").onclick = () => { select(null); if (hidden("right")) showPanels({ right: true }); };
$("#bTidy").onclick = () => { mutate(() => tidy(spec)); fit(); };
$("#bFit").onclick = fit;
$("#bMine").onclick = () => {
  const p = spec.pit;
  const path = "/mine" + query({ instance: p.instance, fields: JSON.stringify(p.fields || []), grade: p.grade || "", label: p.grade_label || "" });
  if (appWindows) openWindow(path);
  else window.open(path, "_blank", "noopener");
};
// The side panels: each has a flap beside it.
const hidden = (side) => document.body.classList.contains("no" + side);
function showPanels(change) {
  for (const [side, show] of Object.entries(change)) {
    document.body.classList.toggle("no" + side, !show);
  }
  for (const [side, b, open, shut] of [["left", $("#bLeft"), "‹", "›"], ["right", $("#bRight"), "›", "‹"]]) {
    const text = `${hidden(side) ? "Show" : "Hide"} the ${side} panel`;
    b.textContent = hidden(side) ? shut : open;
    b.title = text;
    b.setAttribute("aria-label", text);
    b.setAttribute("aria-expanded", String(!hidden(side)));
  }
  syncFocus();
  if (spec) fit();
}
$("#bLeft").onclick = () => showPanels({ left: hidden("left") });
$("#bRight").onclick = () => showPanels({ right: hidden("right") });
// The page opens in focus: both start hidden, and the results closed.
showPanels({ left: false, right: false });
// Focus minimizes the side panels and the results, and pressing it again
// brings back what was there. Each can still be opened by itself meanwhile.
function drawerOpen() { return !$("#drawer").classList.contains("closed"); }
function isFocused() { return hidden("left") && hidden("right") && !drawerOpen(); }
let beforeFocus = { left: true, right: true, drawer: false };
function syncFocus() { $("#bFocus").setAttribute("aria-pressed", String(isFocused())); }
function setFocus(on) {
  if (on === isFocused()) return;
  if (on) beforeFocus = { left: !hidden("left"), right: !hidden("right"), drawer: drawerOpen() };
  const { left, right, drawer } = on ? { left: false, right: false, drawer: false } : beforeFocus;
  openDrawer(drawer);
  renderDrawer();
  showPanels({ left, right });
}
$("#bFocus").onclick = () => setFocus(!isFocused());
syncFocus();
const zoomMiddle = (f) => { const b = svg.getBoundingClientRect(); zoom(f, b.width / 2, b.height / 2); };
$("#bIn").onclick = () => zoomMiddle(1.2);
$("#bOut").onclick = () => zoomMiddle(1 / 1.2);
addEventListener("keydown", (e) => {
  if (!spec || dlg.open) return;
  const el = document.activeElement, typing = /^(INPUT|TEXTAREA|SELECT)$/.test(el?.tagName);
  const mod = e.ctrlKey || e.metaKey, k = e.key.toLowerCase();
  const run = (f) => { e.preventDefault(); f(); };
  if (mod && k === "s") run(quickSave);
  else if (mod && k === "enter") run(() => { if (!busy() && !$("#bSolve").disabled) solve(); });
  else if (typing) return;
  else if (mod && k === "z") run(e.shiftKey ? redo : undo);
  else if (mod && k === "y") run(redo);
  else if (mod && k === "d") run(() => duplicate(sel));
  else if ((k === "delete" || k === "backspace") && sel) run(() => removeItem(sel));
  else if (k === "escape") { if (isFocused()) setFocus(false); else select(null); }
});
addEventListener("resize", debounce(() => spec && fit(), 150));

// ---------------------------------------------------------------- start
(async function start() {
  document.documentElement.dataset.theme = store.get("studio-theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  try { ({ instances, functions, data: dataFolder, windows: appWindows } = await api("/api/instances")); } catch (e) { toast(e.message); return; }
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
      else if (!instances.length) newDialog();
      else adopt(await api("/api/template" + query({ instance: instances[0].name, kind: "demo" })), null);
    }
  } catch (e) { toast(e.message); if (!spec) newDialog(); }
  try {
    const state = await api("/api/state");
    if (state.status === "running" || state.status === "stopping") { follow(state.run); tab = "progress"; openDrawer(true); renderDrawer(); }
  } catch { /* nothing running */ }
})();
