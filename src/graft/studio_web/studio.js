/* G1 Cell Studio front end: Blockly editor built from the server's block catalog, live run view.
   Spec format and catalog: src/graft/bt_catalog.py. Server: src/graft/cell_studio.py. */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

const COL = {
  root: "#2a3140", sequence: "#56607a", fallback: "#7a5a3a", decorator: "#5f5a7a", custom: "#4f5b6e",
  navigation: "#2c7a7b", main: "#2b5fb4", recovery: "#6d4bb3", escalation: "#a8473a",
  action: "#4a6f8f", policy: "#1f78c8", condition: "#9a7b2f",
};
const STATUS_COL = { RUNNING: "#a16207", SUCCESS: "#15803d", FAILURE: "#b91c1c" };  // white text >= 4.5:1
const IMPL_LABEL = { code: "code program", smolvla: "SmolVLA", smolvla_recovery: "recovery SmolVLA" };
const LS_KEY = "g1studio.v1";

const S = {
  cat: null, TOOL: {}, SKILL: {}, ws: null,
  task: "bowl_to_plate", envId: "g1_cell",
  builder: { main: "code", recs: ["twin_code", "reset_code"], monitor: false, escalate: true },
  monitorSel: {}, running: false, dirty: false, loading: false,
  orig: new Map(), last: {}, segs: {}, rows: [], labels: {}, kinds: {}, depth: {}, marks: [], condNames: new Set(),
  t: 0, runStart: 0, layout: null, twin: null, runSpec: null, askTimer: null,
  sceneOn: false, scene: null, faults: [], liveObjs: null, drag: null, sceneTimer: null,
  cell: [{ id: "workstation", task: "bowl_to_plate" }],
};
const TASK_LABEL = { bowl_to_plate: "Bowl to plate", pack_order: "Pack an order", load_drawer: "Load a drawer" };
const TASK_DOC = {
  bowl_to_plate: "put the bowl on the plate (code program or SmolVLA, camera twin)",
  pack_order: "put the ordered boxes into the blue kitting tray; the other boxes stay",
  load_drawer: "open the cabinet drawer, put the cookies box in, close it",
};
const WS_LABEL = { workstation: "Workstation 1", workstation_2: "Workstation 2" };

// ---------------------------------------------------------------- persistence (per viewer only)
function saveLocal() {
  try {
    const ws = S.ws ? Blockly.serialization.workspaces.save(S.ws) : null;
    localStorage.setItem(LS_KEY, JSON.stringify({ ws, env: readEnv(), task: S.task, builder: S.builder, monitorSel: S.monitorSel, cell: S.cell }));
  } catch (e) { /* storage blocked: fine */ }
}
function loadLocal() {
  try { return JSON.parse(localStorage.getItem(LS_KEY) || "null"); } catch (e) { return null; }
}

// ---------------------------------------------------------------- blocks from the catalog
function paramArg(p) {
  const name = "P_" + p.name;
  if (p.type === "enum") {
    return { type: "field_dropdown", name, options: p.options.map((o) => [IMPL_LABEL[o] || o.replace(/_/g, " "), o]) };
  }
  if (p.type === "number") {
    const prec = p.step || (Number.isInteger(p.default) ? 1 : 0.001);
    return { type: "field_number", name, value: p.default, min: p.min, max: p.max, precision: prec };
  }
  if (p.type === "bool") return { type: "field_checkbox", name, checked: !!p.default };
  return { type: "field_input", name, text: p.default };
}

function toolColour(t) { return t.id === "policy" ? COL.policy : t.kind === "condition" ? COL.condition : COL.action; }

function defineBlocks() {
  const defs = [];
  const stmt = { previousStatement: null, nextStatement: null };
  defs.push({
    type: "bt_root", message0: "▶ behavior tree %1", args0: [{ type: "field_input", name: "NAME", text: "deliver" }],
    message1: "%1", args1: [{ type: "input_statement", name: "KIDS" }], colour: COL.root,
    tooltip: "Only blocks attached here run. Its children run as a sequence.",
  });
  const comp = [
    ["bt_sequence", "→ sequence %1", COL.sequence, "sequence"],
    ["bt_fallback", "? fallback %1", COL.fallback, "fallback"],
  ];
  for (const [type, msg, colour, key] of comp) {
    defs.push({
      type, message0: msg, args0: [{ type: "field_input", name: "NAME", text: "" }], message1: "%1",
      args1: [{ type: "input_statement", name: "KIDS" }], colour, tooltip: S.cat.composites[key], ...stmt,
    });
  }
  defs.push({
    type: "bt_retry", message0: "↻ retry up to %1 times", args0: [{ type: "field_number", name: "N", value: 3, min: 1, max: 10, precision: 1 }],
    message1: "%1", args1: [{ type: "input_statement", name: "KIDS" }], colour: COL.decorator, tooltip: S.cat.composites.retry, ...stmt,
  });
  defs.push({
    type: "bt_inverter", message0: "¬ invert", message1: "%1", args1: [{ type: "input_statement", name: "KIDS" }],
    colour: COL.decorator, tooltip: S.cat.composites.inverter, ...stmt,
  });
  defs.push({
    type: "bt_skill", message0: "◆ skill %1", args0: [{ type: "field_input", name: "NAME", text: "my skill" }],
    message1: "%1", args1: [{ type: "input_statement", name: "KIDS" }], colour: COL.custom,
    tooltip: "A custom skill: a named group of tools that runs in order.", ...stmt,
  });
  for (const s of S.cat.skills) {
    defs.push({
      type: "skill__" + s.id, message0: "◆ " + s.name.replace(/%/g, "%%"), message1: "%1",
      args1: [{ type: "input_statement", name: "KIDS" }], colour: COL[s.role] || COL.custom,
      tooltip: (s.enabled ? "" : "NOT BUILT. ") + s.doc + evidenceText(s), ...stmt,
    });
  }
  for (const t of S.cat.tools) {
    const prefix = t.id === "policy" ? "◉ " : t.kind === "condition" ? "◇ " : "▸ ";
    let msg = prefix + t.label.replace(/%/g, "%%");
    const args = [];
    t.params.forEach((p, i) => {
      msg += (p.label ? " " + p.label : "") + " %" + (i + 1);
      args.push(paramArg(p));
    });
    if (t.kind === "condition") msg += " ?";
    defs.push({
      type: "tool__" + t.id, message0: msg, args0: args, colour: toolColour(t), inputsInline: true,
      tooltip: (t.enabled ? "" : "NOT BUILT. ") + t.doc, ...stmt,
    });
  }
  Blockly.common.defineBlocksWithJsonArray(defs);
}

function evidenceText(s) {
  if (!s.recovery && s.role !== "main") return "";
  const main = s.id.endsWith("smolvla") && s.role === "main" ? "smolvla" : s.role === "main" ? "code" : null;
  const rows = S.cat.evidence.filter((c) => !c.monitored && (main ? c.main === main && c.disturb === "none" :
    c.recoveries.length === 1 && c.recoveries[0] === s.recovery));
  if (!rows.length) return "";
  return "\nLogged runs: " + rows.map((c) => `${c.main} + ${c.disturb}: ${c.success}/${c.runs}`).join(", ");
}

// spec node -> Blockly serialization state
function nodeToState(n, keepIds) {
  let st;
  if (n.type === "tool") {
    const t = S.TOOL[n.tool];
    st = { type: "tool__" + n.tool, fields: {} };
    for (const p of t.params) {
      const v = n.params && p.name in n.params ? n.params[p.name] : p.default;
      st.fields["P_" + p.name] = p.type === "bool" ? (v ? "TRUE" : "FALSE") : v;
    }
    if (!t.enabled) st.enabled = false;
  } else if (n.type === "skill") {
    if (n.skill && S.SKILL[n.skill]) {
      st = { type: "skill__" + n.skill };
      if (!S.SKILL[n.skill].enabled) st.enabled = false;
    } else st = { type: "bt_skill", fields: { NAME: n.name || "skill" } };
  } else if (n.type === "retry") st = { type: "bt_retry", fields: { N: n.n || 3 } };
  else if (n.type === "inverter") st = { type: "bt_inverter" };
  else st = { type: "bt_" + n.type, fields: { NAME: n.name || "" } };
  if (keepIds && n.id) st.id = n.id;
  if (n.children && n.children.length) st.inputs = { KIDS: { block: chain(n.children, keepIds) } };
  return st;
}
function chain(nodes, keepIds) {
  let head = null, cur = null;
  for (const n of nodes) {
    const s = nodeToState(n, keepIds);
    if (!head) head = s; else cur.next = { block: s };
    cur = s;
  }
  return head;
}

function specToWorkspace(spec, keepIds = false) {
  const kids = spec.type === "sequence" ? spec.children : [spec];
  const root = { type: "bt_root", x: 24, y: 20, deletable: false, fields: { NAME: spec.name || "tree" } };
  if (kids.length) root.inputs = { KIDS: { block: chain(kids, keepIds) } };
  S.loading = true;
  Blockly.serialization.workspaces.load({ blocks: { languageVersion: 0, blocks: [root] } }, S.ws);
  S.loading = false;
  S.dirty = false;
  resetLive(false);
  onTreeChanged();
}

// Blockly -> spec
function blockToNode(b) {
  const t = b.type;
  if (t.startsWith("tool__")) {
    const id = t.slice(6), tool = S.TOOL[id], params = {};
    for (const p of tool.params) {
      const v = b.getFieldValue("P_" + p.name);
      params[p.name] = p.type === "bool" ? v === "TRUE" : p.type === "number" ? Number(v) : v;
    }
    return { type: "tool", id: b.id, tool: id, params };
  }
  const kids = stack(b.getInputTargetBlock("KIDS"));
  if (t.startsWith("skill__")) {
    const sid = t.slice(7);
    return { type: "skill", id: b.id, skill: sid, name: S.SKILL[sid].name, children: kids };
  }
  if (t === "bt_skill") return { type: "skill", id: b.id, name: b.getFieldValue("NAME") || "skill", children: kids };
  if (t === "bt_retry") return { type: "retry", id: b.id, name: "retry", n: Number(b.getFieldValue("N")), children: kids };
  if (t === "bt_inverter") return { type: "inverter", id: b.id, name: "invert", children: kids };
  const type = t.slice(3);
  return { type, id: b.id, name: b.getFieldValue("NAME") || type, children: kids };
}
function stack(b) {
  const out = [];
  for (; b; b = b.getNextBlock()) if (b.isEnabled()) out.push(blockToNode(b));
  return out;
}
function workspaceSpec() {
  const root = S.ws.getBlocksByType("bt_root", false)[0];
  if (!root) return null;
  return { type: "sequence", id: root.id, name: root.getFieldValue("NAME") || "tree", children: stack(root.getInputTargetBlock("KIDS")) };
}

// ---------------------------------------------------------------- toolbox
function toolboxJson() {
  const blk = (node, disabled) => {
    const st = nodeToState(node, false);
    const o = { kind: "block", ...st };
    if (disabled) { o.disabled = true; o.enabled = false; }
    return o;
  };
  const skillNode = (s) => ({ type: "skill", skill: s.id, name: s.name, children: s.children });
  const roleLabel = { navigation: "Navigation", main: "Main skills", recovery: "Recovery", escalation: "Escalation" };
  const skills = [];
  for (const role of ["main", "recovery", "navigation", "escalation"]) {
    skills.push({ kind: "label", text: roleLabel[role] });
    for (const s of S.cat.skills.filter((x) => x.role === role)) skills.push(blk(skillNode(s), !s.enabled));
  }
  const toolBlk = (t, params) => blk({ type: "tool", tool: t.id, params: params || {} }, !t.enabled);
  const policies = [
    { kind: "label", text: "Manipulation policies (one block each)" },
    ...Object.keys(S.cat.policy_impls).map((impl) => toolBlk(S.TOOL.policy, { impl })),
    toolBlk(S.TOOL.policy, { impl: "code", objects_from: "twin" }),
    toolBlk(S.TOOL.rehearse_in_twin),
  ];
  const actions = [{ kind: "label", text: "Actions" }];
  const conds = [{ kind: "label", text: "Conditions (read the latest camera twin or robot state)" }];
  const planned = [];
  for (const t of S.cat.tools) {
    if (["policy", "rehearse_in_twin"].includes(t.id)) continue;
    if (!t.enabled) { planned.push(toolBlk(t)); continue; }
    (t.kind === "condition" ? conds : actions).push(toolBlk(t));
  }
  // a few ready-made parameter variants
  conds.push(toolBlk(S.TOOL.in_region, { object: "bowl", region: "vla_training_area" }));
  conds.push(toolBlk(S.TOOL.is_visible, { object: "plate" }));
  const control = [
    { kind: "label", text: "Composites" },
    { kind: "block", type: "bt_sequence" }, { kind: "block", type: "bt_fallback" },
    { kind: "block", type: "bt_retry" }, { kind: "block", type: "bt_inverter" },
    { kind: "label", text: "Group tools into your own skill" }, { kind: "block", type: "bt_skill" },
  ];
  return {
    kind: "categoryToolbox",
    contents: [
      { kind: "category", name: "Skills", colour: COL.main, contents: skills },
      { kind: "category", name: "Policies", colour: COL.policy, contents: policies },
      { kind: "category", name: "Actions", colour: COL.action, contents: actions },
      { kind: "category", name: "Conditions", colour: COL.condition, contents: conds },
      { kind: "category", name: "Control", colour: COL.sequence, contents: control },
      { kind: "sep" },
      { kind: "category", name: "Planned", colour: "#5b4636", contents: [{ kind: "label", text: "Not built yet (shown greyed out)" }, ...planned] },
    ],
  };
}

// ---------------------------------------------------------------- theme (presentation only)
function blocklyThemes() {
  if (S.bthemes) return S.bthemes;
  const font = { family: "Inter, system-ui, sans-serif", size: 11 };
  S.bthemes = {
    dark: Blockly.Theme.defineTheme("g1dark", {
      name: "g1dark", base: Blockly.Themes.Classic,
      componentStyles: {
        workspaceBackgroundColour: "#12151b", toolboxBackgroundColour: "#161a21", toolboxForegroundColour: "#dfe4ec",
        flyoutBackgroundColour: "#1c212a", flyoutForegroundColour: "#c9d1dc", flyoutOpacity: 0.97,
        scrollbarColour: "#3a4150", scrollbarOpacity: 0.6, insertionMarkerColour: "#ffffff", insertionMarkerOpacity: 0.3,
        cursorColour: "#d0d0d0",
      },
      fontStyle: font,
    }),
    light: Blockly.Theme.defineTheme("g1light", {
      name: "g1light", base: Blockly.Themes.Classic,
      componentStyles: {
        workspaceBackgroundColour: "#f7f9fc", toolboxBackgroundColour: "#ffffff", toolboxForegroundColour: "#1c2430",
        flyoutBackgroundColour: "#eef1f5", flyoutForegroundColour: "#1c2430", flyoutOpacity: 0.98,
        scrollbarColour: "#b8c0cc", scrollbarOpacity: 0.7, insertionMarkerColour: "#1c2430", insertionMarkerOpacity: 0.3,
        cursorColour: "#334155",
      },
      fontStyle: font,
    }),
  };
  return S.bthemes;
}
function currentTheme() { return document.documentElement.dataset.theme === "light" ? "light" : "dark"; }
function setTheme(t) {
  document.documentElement.dataset.theme = t;
  try { localStorage.setItem("g1studio.theme", t); } catch (e) {}
  if (S.ws) S.ws.setTheme(blocklyThemes()[t]);
  $("#btnTheme").textContent = t === "light" ? "☾" : "☀";
  $("#btnTheme").title = t === "light" ? "switch to the dark theme" : "switch to the light theme";
  drawTimeline();
}

function injectWorkspace() {
  const theme = blocklyThemes()[currentTheme()];
  S.ws = Blockly.inject("blockly", {
    toolbox: toolboxJson(), theme, renderer: "thrasos", media: "https://cdn.jsdelivr.net/npm/blockly@10.4.3/media/", trashcan: true, sounds: false,
    grid: { spacing: 24, length: 2, colour: "rgba(127, 138, 154, 0.28)", snap: true },
    zoom: { controls: true, wheel: true, startScale: 0.82, maxScale: 2, minScale: 0.35 },
    move: { scrollbars: true, drag: true, wheel: false },
  });
  S.ws.addChangeListener(Blockly.Events.disableOrphans);
  S.ws.addChangeListener((e) => {
    if (e.isUiEvent || S.loading) return;
    S.dirty = true;
    onTreeChanged();
  });
}

let validateTimer = null;
function onTreeChanged() {
  clearTimeout(validateTimer);
  validateTimer = setTimeout(validate, 250);
  saveLocal();
}
async function validate() {
  const spec = workspaceSpec();
  const v = $("#validity");
  if (!spec) { v.textContent = "no root block"; v.className = "validity bad"; return null; }
  const r = await post("/api/validate", { spec });
  const policies = [...walk(spec)].filter((n) => n.tool === "policy");
  const mon = policies.filter((n) => n.params.monitor).length;
  if (r.errors.length) {
    v.textContent = "✗ " + r.errors.join(" · ");
    v.className = "validity bad";
  } else {
    v.textContent = `✓ runnable · ${[...walk(spec)].filter((n) => n.type === "tool").length} tools · ${policies.length} policy blocks · ${mon} monitored`;
    v.className = "validity ok";
  }
  renderMonitors();
  return r;
}
function* walk(n) { yield n; for (const c of n.children || []) yield* walk(c); }

// ---------------------------------------------------------------- left panel
function renderTasks() {
  $("#tasks").innerHTML = S.cat.tasks.map((t) => `
    <button class="choice ${t.id === S.task ? "on" : ""}" data-task="${t.id}" ${t.enabled ? "" : "disabled"} title="${esc(t.doc || "")}">
      <span><span class="t">${esc(t.name)}</span><br><span class="d">${esc(t.instruction || t.doc || "")}</span></span>
      ${t.enabled ? "" : '<span class="tag off">not built</span>'}
    </button>`).join("");
  const t = S.cat.tasks.find((x) => x.id === S.task);
  $("#taskInfo").innerHTML = `<dt>Instruction</dt><dd>“${esc(t.instruction)}”</dd><dt>Success</dt><dd>${esc(t.success)}</dd>`;
  for (const b of document.querySelectorAll("[data-task]")) {
    b.onclick = () => {
      if (b.dataset.task === S.task) return;
      if (S.dirty && !confirm("Replace the current tree with this task's template?")) return;
      S.task = b.dataset.task;
      if (["bowl_to_plate", "pack_order", "load_drawer"].includes(S.task)) {
        S.cell = [{ id: "workstation", task: S.task, ...(S.task === "pack_order" ? { order: ["butter", "chocolate_pudding"] } : {}) }];
        renderCell();
      }
      renderTasks();
      renderBuilder();
      buildFromTask();
    };
  }
}

function renderEnvs() {
  $("#envs").innerHTML = S.cat.environments.map((e) => `
    <button class="choice ${e.id === S.envId ? "on" : ""}" ${e.enabled ? "" : "disabled"} title="${esc(e.doc)}">
      <span><span class="t">${esc(e.name)}</span><br><span class="d">${esc(e.doc)}</span></span>
      ${e.enabled ? "" : '<span class="tag off">not built</span>'}
    </button>`).join("");
  $("#faultAdd").innerHTML = `<option value="">+ add fault…</option>` + FAULT_PRESETS.map((f, i) => `<option value="${i}">${esc(f.label)}</option>`).join("");
  $("#simp").innerHTML = [
    ["Legs kinematic (footstep plan + whole-body IK)", true, "Balance walking (RL locomotion): not built"],
    ["Grasp held by a weld assist; slips are injected", true, "Contact-only grasping: not built"],
    ["Twin masks from the simulator (SAM 3 stand-in)", true, "SAM 3 masks: not built"],
  ].map(([on, _x, off]) => `<li><input type="checkbox" checked disabled><span>${esc(on)}</span></li><li><input type="checkbox" disabled><span>${esc(off)}</span></li>`).join("");
}

// ---------------------------------------------------------------- workstations (the cell)
function legacyCell() { return S.cell.length === 1 && S.cell[0].task === "bowl_to_plate"; }
function cellEnv() { return legacyCell() ? null : S.cell.map((w) => ({ ...w })); }
function hasBowl() { return S.cell.some((w) => w.task === "bowl_to_plate"); }
function renderCell() {
  const el = $("#cellPick");
  const items = S.cat.pack_items || [];
  const used = (task, i) => S.cell.some((w, j) => j !== i && w.task === task);
  el.innerHTML = `
    <div class="count">Number
      ${[1, 2].map((n) => `<button class="ghost small ${S.cell.length === n ? "on" : ""}" data-n="${n}">${n}</button>`).join("")}
      <span class="hint">each task once; picking the other station's task swaps them</span></div>
    ${S.cell.map((w, i) => `
      <div class="ws">
        <div class="h"><b>${WS_LABEL[w.id]}</b>
          <select data-ws="${i}" aria-label="task at ${WS_LABEL[w.id]}">
            ${Object.keys(TASK_LABEL).map((t) => `<option value="${t}" ${w.task === t ? "selected" : ""}>${TASK_LABEL[t]}${used(t, i) ? " (swap)" : ""}</option>`).join("")}
          </select></div>
        <div class="d">${esc(TASK_DOC[w.task])}</div>
        ${w.task === "pack_order" ? `<div class="order">order:
          ${items.map((it) => `<label class="check small"><input type="checkbox" data-order="${i}" value="${it}" ${(w.order || []).includes(it) ? "checked" : ""}> ${it.replace(/_/g, " ")}</label>`).join("")}</div>` : ""}
      </div>`).join("")}
    <div class="acts"><button id="btnJob" class="run small">Build job tree</button></div>`;
  const bowl = hasBowl();
  for (const sel of [".mapWrap", ".sceneBar"]) { const n = $(sel); if (n) n.hidden = !bowl; }
  $("#noBowl").hidden = bowl;
  for (const b of el.querySelectorAll("[data-n]")) b.onclick = () => {
    const n = Number(b.dataset.n);
    if (n === 2 && S.cell.length === 1) {
      const free = Object.keys(TASK_LABEL).find((t) => t !== S.cell[0].task);
      S.cell.push({ id: "workstation_2", task: free, ...(free === "pack_order" ? { order: ["butter", "chocolate_pudding"] } : {}) });
    } else if (n === 1) S.cell = S.cell.slice(0, 1);
    cellChanged();
  };
  for (const sel of el.querySelectorAll("[data-ws]")) sel.onchange = () => {
    const i = Number(sel.dataset.ws), w = S.cell[i], prev = { ...w };
    const other = S.cell.find((x, j) => j !== i && x.task === sel.value);
    w.task = sel.value;
    if (other) { other.task = prev.task; if (prev.order) other.order = prev.order; else delete other.order; }
    for (const x of S.cell) { if (x.task === "pack_order") x.order = x.order || ["butter", "chocolate_pudding"]; else delete x.order; }
    cellChanged();
  };
  for (const c of el.querySelectorAll("[data-order]")) c.onchange = () => {
    const w = S.cell[Number(c.dataset.order)];
    const picked = [...el.querySelectorAll(`[data-order="${c.dataset.order}"]:checked`)].map((x) => x.value);
    if (picked.length < 1 || picked.length > 2) { c.checked = !c.checked; return banner("An order has 1 or 2 items (two tray slots)."); }
    w.order = items.filter((it) => picked.includes(it));
    cellChanged(false);
  };
  $("#btnJob").onclick = () => buildJobTree();
}
function cellChanged(rerender = true) {
  if (rerender) renderCell();
  S.task = S.cell[S.cell.length - 1].task;
  renderTasks(); renderBuilder(); saveLocal();
  refreshLayout(true);
}
async function buildJobTree() {
  if (S.dirty && !confirm("Replace the current tree with the job tree for these workstations?")) return;
  const r = await post("/api/job_tree", { cell: S.cell });
  if (r.errors) return banner(r.errors.join("; "));
  specToWorkspace(r.spec);
  banner(`Job tree: ${S.cell.map((w) => `${WS_LABEL[w.id]} · ${TASK_LABEL[w.task]}`).join(" → ")} → dock.`);
}

function readEnv() {
  const monitors = {};
  for (const [impl, path] of Object.entries(S.monitorSel)) monitors[impl] = path || "";
  return {
    task: S.task, environment: S.envId, cell: cellEnv(),
    seed: Number($("#seed")?.value || 1000),
    start: $("#start")?.value || "dock",
    scene: S.sceneOn && S.scene ? S.scene : null,
    faults: S.faults.map((f) => ({ ...f })),
    pace: $("#pace")?.value || "realtime",
    hd: !!$("#hd")?.checked,
    grip: $("#grip")?.value || "production",
    escalation: $("#escalation")?.value || "ask",
    tree_name: ($("#treeName")?.value || "studio").trim() || "studio",
    monitors, render: true, record: true,
  };
}

// ---------------------------------------------------------------- scene building and faults
// Scene = initial placement (overrides the seed); faults = trigger (policy step) + action.
const FAULT_PRESETS = [
  { label: "slip — the hand loses the bowl (step 30)", f: { type: "slip", object: "bowl", at: 30 } },
  { label: "push bowl 4.5 cm (step 6)", f: { type: "push", object: "bowl", at: 6, dx: 0.045, dy: 0 } },
  { label: "push plate 6 cm forward (step 40)", f: { type: "push", object: "plate", at: 40, dx: 0.06, dy: 0 } },
  { label: "move bowl somewhere else (step 6)", f: { type: "move", object: "bowl", at: 6, x: 0.36, y: -0.1 } },
  { label: "move plate (mid-carry, step 45)", f: { type: "move", object: "plate", at: 45, x: 0.4, y: -0.12 } },
  { label: "pack: butter slips during its carry", f: { type: "slip", object: "butter", at: 28, during: "pick_place:butter" } },
  { label: "pack: tray pushed 5 cm during the carry", f: { type: "push", object: "tray", at: 28, dx: 0.05, dy: 0, during: "pick_place:butter" } },
  { label: "pack: cream cheese put into the tray", f: { type: "move", object: "cream_cheese", at: 0, x: 0.382, y: -0.07, during: "pick_place:butter" } },
  { label: "drawer: jams at 3 cm while opening", f: { type: "jam", object: "drawer", at: 0, max_open_m: 0.03, during: "drawer:open" } },
  { label: "drawer: pushed shut before the load", f: { type: "shut", object: "drawer", at: 0, during: "pick_place:cookies" } },
  { label: "drawer: part slips during the carry", f: { type: "slip", object: "cookies", at: 28, during: "pick_place:cookies" } },
];
const round3 = (v) => Math.round(v * 1000) / 1000;
function clampTable(xy) {
  const A = S.cat.table_area;
  return [round3(Math.min(A.x[1], Math.max(A.x[0], xy[0]))), round3(Math.min(A.y[1], Math.max(A.y[0], xy[1])))];
}
function sceneFromSeed() {
  return { bowl_xy: [...S.layout.bowl_xy], plate_xy: [...S.layout.plate_xy], bowl_yaw_deg: Number($("#bowlYaw").value || 0), obstacles: [] };
}
function currentObjs() {  // what the layout map shows
  if (S.running && S.liveObjs) return S.liveObjs;
  if (S.sceneOn && S.scene) return { bowl: S.scene.bowl_xy, plate: S.scene.plate_xy, obstacles: S.scene.obstacles };
  return S.layout ? { bowl: S.layout.bowl_xy, plate: S.layout.plate_xy, obstacles: [] } : {};
}
function drawLayout() {
  const o = currentObjs();
  drawMap($("#layoutMap"), { truth: { bowl: o.bowl, plate: o.plate }, obstacles: o.obstacles || [], faults: S.running ? [] : S.faults, editable: S.sceneOn || S.running, live: S.running && !!S.liveObjs }, !S.running);
  $("#mapBadge").textContent = S.running ? (S.liveObjs ? "live (truth) · drag to move" : "live") : S.sceneOn ? "edited scene" : "seed layout";
  $("#mapBadge").className = "mapBadge" + (S.running ? " live" : S.sceneOn ? " edited" : "");
  if (S.sceneOn && S.scene) {
    const c = (xy) => `${(100 * xy[0]).toFixed(1)}, ${(100 * xy[1]).toFixed(1)}`;
    $("#scenePos").textContent = `bowl (${c(S.scene.bowl_xy)}) · plate (${c(S.scene.plate_xy)}) cm, base frame`;
  }
}
function renderObstacles() {
  const obs = S.sceneOn && S.scene ? S.scene.obstacles : [];
  $("#obstacles").innerHTML = obs.map((ob, i) => `<li><span class="sw"></span>obstacle ${i + 1}
    <label class="narrow">size cm <input type="number" data-obs="${i}" value="${(100 * ob.size_m).toFixed(1)}" min="${100 * S.cat.obstacle_sizes_m[0]}" max="${100 * S.cat.obstacle_sizes_m[1]}" step="0.5"></label>
    <button class="ghost small" data-obsdel="${i}" title="remove">×</button></li>`).join("");
  $("#obstacles").querySelectorAll("input[data-obs]").forEach((el) => el.onchange = () => { S.scene.obstacles[+el.dataset.obs].size_m = Number(el.value) / 100; sceneChanged(); });
  $("#obstacles").querySelectorAll("button[data-obsdel]").forEach((el) => el.onclick = () => { S.scene.obstacles.splice(+el.dataset.obsdel, 1); renderObstacles(); sceneChanged(); });
}
function faultRow(f, i) {
  const spec = S.cat.faults[f.type];
  const objSel = spec.objects.length > 1
    ? `<select data-k="object">${spec.objects.map((o) => `<option ${o === f.object ? "selected" : ""}>${o}</option>`).join("")}</select>` : `<span class="obj">${f.object}</span>`;
  const num = (k, v, step, label) => `<label class="narrow">${label} <input type="number" data-k="${k}" value="${v}" step="${step}"></label>`;
  let extra = "";
  if (f.type === "push") extra = num("dx", (100 * f.dx).toFixed(1), 0.5, "dx cm") + num("dy", (100 * f.dy).toFixed(1), 0.5, "dy cm");
  if (f.type === "move") extra = num("x", (100 * f.x).toFixed(1), 0.5, "x cm") + num("y", (100 * f.y).toFixed(1), 0.5, "y cm") + `<span class="hint">or drag F${i + 1} on the map</span>`;
  if (f.type === "jam") extra = num("max_open_m", (100 * f.max_open_m).toFixed(1), 0.5, "max open cm");
  if (f.during) extra += `<span class="hint">during ${esc(f.during.replace("_", " "))}</span>`;
  return `<li data-i="${i}" title="${esc(spec.doc)}"><span class="fnum">F${i + 1}</span><b>${f.type}</b> ${objSel}
    ${num("at", f.at, 1, "at step")}${extra}<button class="ghost small" data-del="1" title="remove">×</button></li>`;
}
function renderFaults() {
  $("#faults").innerHTML = S.faults.map(faultRow).join("") || '<li class="hint">no faults: nominal run</li>';
  $("#faults").querySelectorAll("li[data-i]").forEach((li) => {
    const f = S.faults[+li.dataset.i];
    li.querySelectorAll("[data-k]").forEach((el) => el.onchange = () => {
      const k = el.dataset.k;
      if (k === "object") f.object = el.value;
      else if (k === "at") f.at = Math.max(0, Math.round(Number(el.value)));
      else f[k] = Number(el.value) / 100;
      sceneChanged(); drawLayout();
    });
    li.querySelector("[data-del]").onclick = () => { S.faults.splice(+li.dataset.i, 1); renderFaults(); sceneChanged(); };
  });
}
function sceneChanged(render = true) {
  saveLocal(); drawLayout();
  clearTimeout(S.sceneTimer);
  S.sceneTimer = setTimeout(async () => {
    const r = await post("/api/scene", { env: readEnv(), render: render && !S.running });
    const msgs = (r.errors || []).map((m) => `<li class="bad">✕ ${esc(m)}</li>`).concat((r.warnings || []).map((m) => `<li class="warn">! ${esc(m)}</li>`));
    $("#sceneMsgs").innerHTML = msgs.join("");
  }, 350);
}
function setSceneOn(on) {
  S.sceneOn = on;
  $("#sceneEdit").checked = on;
  if (on && !S.scene && S.layout) S.scene = sceneFromSeed();
  $("#sceneRow").hidden = !on;
  $("#btnObstacle").disabled = !on;
  renderObstacles();
  if (on && S.scene) $("#bowlYaw").value = S.scene.bowl_yaw_deg ?? 0;
}

// dragging on the layout map: scene objects and move-fault targets before a run, live moves during one
function svgToBase(svg, ev) {
  const pt = svg.createSVGPoint();
  pt.x = ev.clientX; pt.y = ev.clientY;
  const q = pt.matrixTransform(svg.getScreenCTM().inverse());
  const M = WIDE;
  return [M.x1 - q.y * (M.x1 - M.x0) / M.h, M.y1 - q.x * (M.y1 - M.y0) / M.w];
}
function bindMapDrag() {
  const svg = $("#layoutMap");
  svg.addEventListener("pointerdown", (ev) => {
    const el = ev.target.closest("[data-drag]");
    if (!el) return;
    const key = el.dataset.drag;
    if (S.running && !(key === "bowl" || key === "plate")) return;
    if (!S.running && !S.sceneOn && !key.startsWith("fault")) return;
    S.drag = { key, xy: null };
    svg.setPointerCapture(ev.pointerId);
    ev.preventDefault();
  });
  svg.addEventListener("pointermove", (ev) => {
    if (!S.drag) return;
    const xy = clampTable(svgToBase(svg, ev));
    S.drag.xy = xy;
    const k = S.drag.key;
    if (S.running) { if (S.liveObjs) S.liveObjs = { ...S.liveObjs, [k]: xy }; }
    else if (k === "bowl" || k === "plate") S.scene[k + "_xy"] = xy;
    else if (k.startsWith("obs")) S.scene.obstacles[+k.slice(3)].xy = xy;
    else if (k.startsWith("fault")) { const f = S.faults[+k.slice(5)]; f.x = xy[0]; f.y = xy[1]; }
    drawLayout();
  });
  const end = async () => {
    if (!S.drag) return;
    const { key, xy } = S.drag;
    S.drag = null;
    if (!xy) return;
    if (S.running) {
      const r = await post("/api/fault", { type: "move", object: key, x: xy[0], y: xy[1] });
      if (r.errors || r.error) banner("Live fault refused: " + (r.errors || [r.error]).join(" · "));
      return;
    }
    if (key.startsWith("fault")) renderFaults();
    sceneChanged();
  };
  svg.addEventListener("pointerup", end);
  svg.addEventListener("pointercancel", end);
}
async function liveFault(f) {
  const r = await post("/api/fault", f);
  if (r.errors || r.error) banner("Live fault refused: " + (r.errors || [r.error]).join(" · "));
}

function bindEnv() {
  for (const id of ["pace", "hd", "grip", "escalation", "treeName"]) $("#" + id).addEventListener("change", saveLocal);
  const reseed = () => {  // a new seed resets the edited positions; obstacles stay
    const obs = S.scene ? S.scene.obstacles : [];
    S.scene = null;
    refreshLayout(true).then(() => { if (S.scene) S.scene.obstacles = obs; renderObstacles(); drawLayout(); });
  };
  $("#seed").addEventListener("change", reseed);
  $("#start").addEventListener("change", () => { refreshLayout(true); saveLocal(); });
  $("#btnDice").onclick = () => { $("#seed").value = 1000 + Math.floor(Math.random() * 1000); reseed(); };
  $("#sceneEdit").addEventListener("change", () => { setSceneOn($("#sceneEdit").checked); sceneChanged(); });
  $("#oddState").addEventListener("change", () => {  // unexpected start states (scene keys)
    const v = $("#oddState").value;
    if (v && !S.sceneOn) setSceneOn(true);
    if (!S.scene) return;
    delete S.scene.bowl_pose; delete S.scene.plate_items; delete S.scene.stack;
    if (v === "upside_down") S.scene.bowl_pose = "upside_down";
    if (v === "box_on_plate") S.scene.plate_items = [{ size_m: [0.06, 0.045, 0.035] }];
    if (v === "plate_on_bowl") S.scene.stack = "plate_on_bowl";
    if (v === "bowl_on_plate_upside") { S.scene.stack = "bowl_on_plate"; S.scene.bowl_pose = "upside_down"; }
    sceneChanged();
  });
  $("#btnSceneReset").onclick = () => { S.scene = S.layout ? sceneFromSeed() : null; if (S.scene) S.scene.obstacles = []; setSceneOn(false); sceneChanged(); };
  $("#btnObstacle").onclick = () => {
    if (!S.scene) return;
    const spots = [[0.44, -0.14], [0.27, -0.12], [0.44, -0.3], [0.27, -0.32]];
    const free = spots.find((p) => [S.scene.bowl_xy, S.scene.plate_xy, ...S.scene.obstacles.map((o) => o.xy)].every((q) => Math.hypot(p[0] - q[0], p[1] - q[1]) > 0.07)) || spots[0];
    S.scene.obstacles.push({ xy: [...free], size_m: 0.05 });
    renderObstacles(); sceneChanged();
  };
  $("#bowlYaw").addEventListener("change", () => { if (S.scene) { S.scene.bowl_yaw_deg = Number($("#bowlYaw").value || 0); sceneChanged(); } });
  $("#faultAdd").addEventListener("change", () => {
    const i = $("#faultAdd").value;
    if (i === "") return;
    S.faults.push({ ...FAULT_PRESETS[+i].f });
    $("#faultAdd").value = "";
    renderFaults(); sceneChanged(false);
  });
  $("#liveSlip").onclick = () => liveFault({ type: "slip", object: "bowl" });
  $("#livePush").onclick = () => liveFault({ type: "push", object: "bowl", dx: 0, dy: 0.05 });
  $("#livePlate").onclick = () => liveFault({ type: "push", object: "plate", dx: 0.06, dy: 0 });
  bindMapDrag();
}

async function refreshLayout(render) {
  const seed = Number($("#seed").value || 1000);
  const cell = cellEnv() ? `&cell=${encodeURIComponent(JSON.stringify(cellEnv()))}` : "";
  S.layout = await (await fetch(`/api/layout?seed=${seed}&render=${render && !S.running && !S.sceneOn ? 1 : 0}&start=${$("#start").value}${cell}`)).json();
  if (!S.scene) { S.scene = sceneFromSeed(); if (S.sceneOn) $("#bowlYaw").value = S.scene.bowl_yaw_deg; }
  if (S.sceneOn && render) sceneChanged(true); else { saveLocal(); drawLayout(); }
  if (!S.running) { S.twin = null; drawTwin(); }
}

// builder: main policy x recoveries
function renderBuilder() {
  const el = $("#builder");
  if (!legacyCell()) {
    el.innerHTML = `<p class="hint">Several workstations or a pack / drawer task: use <b>Build job tree</b> under
      Workstations (card 2). Pack and drawer steps are code programs on the camera estimate, each retried once,
      then a person is asked. The builder below is for the single bowl-to-plate cell.</p>`;
    return;
  }
  if (S.task !== "bowl_to_plate") {
    el.innerHTML = `<p class="hint">This task has no manipulation policy. Use the palette to extend the tree.</p>`;
    return;
  }
  const ev = S.cat.evidence;
  const mainEv = (m) => {
    const c = ev.find((x) => x.main === m && x.disturb === "none" && !x.monitored);
    return c ? `with recoveries, no injected failure: ${c.success}/${c.runs}` : "";
  };
  const recEv = (r) => {
    const rows = ev.filter((c) => !c.monitored && c.main === S.builder.main && c.recoveries.length === 1 && c.recoveries[0] === r);
    return rows.length ? "logged: " + rows.map((c) => `${c.disturb} ${c.success}/${c.runs}${c.escalated ? ` (${c.escalated} asked)` : ""}`).join(" · ") : "no logged run with this main policy";
  };
  const recs = S.cat.skills.filter((s) => s.role === "recovery");
  const ordered = [...S.builder.recs.map((r) => recs.find((s) => s.recovery === r)).filter(Boolean),
    ...recs.filter((s) => !S.builder.recs.includes(s.recovery))];
  el.innerHTML = `
    <div class="subh">Main policy</div>
    <div class="seg">
      ${["code", "smolvla"].map((m) => `<button data-main="${m}" class="${S.builder.main === m ? "on" : ""}">
        <b>${m === "code" ? "Code program" : "SmolVLA"}</b><span class="d">${esc(mainEv(m))}</span></button>`).join("")}
    </div>
    <label class="check"><input type="checkbox" id="bMon" ${S.builder.monitor ? "checked" : ""}> monitor the main policy</label>
    <div class="subh">Recoveries, tried in order</div>
    <ol class="recList">
      ${ordered.map((s) => {
        const on = S.builder.recs.includes(s.recovery);
        return `<li class="${s.enabled ? "" : "off"}" title="${esc(s.doc)}">
          <input type="checkbox" data-rec="${s.recovery}" ${on ? "checked" : ""} ${s.enabled ? "" : "disabled"}>
          <span><span class="name">${esc(s.name.replace("recover · ", ""))}</span>${s.enabled ? "" : ' <span class="tag off">not built</span>'}<br>
          <span class="ev">${s.enabled ? esc(recEv(s.recovery)) : esc(s.doc)}</span></span>
          <span class="ord">${on ? `<button data-up="${s.recovery}" title="earlier">▲</button><button data-down="${s.recovery}" title="later">▼</button>` : ""}</span>
        </li>`;
      }).join("")}
    </ol>
    <label class="check"><input type="checkbox" id="bEsc" ${S.builder.escalate ? "checked" : ""}> ask a person when all recoveries fail</label>
    <div class="row"><button id="btnBuild" class="run" style="flex:1">Build tree from these choices</button></div>
    <p class="hint">Rebuilds the canvas. The default trees match the evaluated deployment trees; edit freely afterwards.</p>`;
  for (const b of el.querySelectorAll("[data-main]")) b.onclick = () => {
    S.builder.main = b.dataset.main;
    S.builder.recs = S.builder.main === "code" ? ["twin_code", "reset_code"] : ["twin_code"];
    renderBuilder(); saveLocal();
  };
  for (const c of el.querySelectorAll("[data-rec]")) c.onchange = () => {
    const r = c.dataset.rec;
    S.builder.recs = c.checked ? [...S.builder.recs, r] : S.builder.recs.filter((x) => x !== r);
    renderBuilder(); saveLocal();
  };
  const move = (r, d) => {
    const a = S.builder.recs, i = a.indexOf(r), j = i + d;
    if (j < 0 || j >= a.length) return;
    [a[i], a[j]] = [a[j], a[i]];
    renderBuilder(); saveLocal();
  };
  for (const b of el.querySelectorAll("[data-up]")) b.onclick = () => move(b.dataset.up, -1);
  for (const b of el.querySelectorAll("[data-down]")) b.onclick = () => move(b.dataset.down, 1);
  $("#bMon").onchange = (e) => { S.builder.monitor = e.target.checked; saveLocal(); };
  $("#bEsc").onchange = (e) => { S.builder.escalate = e.target.checked; saveLocal(); };
  $("#btnBuild").onclick = () => {
    if (S.dirty && !confirm("Replace the current tree?")) return;
    specToWorkspace(deliverTree());
  };
}

function skillNode(id) {
  const s = S.SKILL[id];
  return { type: "skill", skill: id, name: s.name, children: JSON.parse(JSON.stringify(s.children)) };
}
function deliverTree() {  // mirrors bt_catalog.deliver_tree
  const b = S.builder, recSkill = {};
  for (const s of S.cat.skills) if (s.recovery) recSkill[s.recovery] = s.id;
  const main = skillNode("bowl_to_plate_" + b.main);
  main.children[0].params.monitor = b.monitor;
  const kids = [main, ...b.recs.map((r) => skillNode(recSkill[r]))];
  if (b.escalate) kids.push(skillNode("escalate"));
  return { type: "sequence", name: "deliver", children: [skillNode("go_to_workstation"), { type: "fallback", name: "bowl on plate", children: kids }, skillNode("go_to_dock")] };
}
function buildFromTask() {
  if (!legacyCell()) return buildJobTree();
  if (S.task === "bowl_to_plate") specToWorkspace(deliverTree());
  else specToWorkspace(S.cat.templates.go_to_workstation.spec);
}

// monitor panel
function renderMonitors() {
  const spec = S.ws ? workspaceSpec() : null;
  const used = {};
  if (spec) for (const n of walk(spec)) if (n.tool === "policy" && n.params.monitor) used[n.params.impl] = (used[n.params.impl] || 0) + 1;
  const impls = Object.keys(S.cat.policy_impls);
  $("#monitors").innerHTML = impls.map((impl) => {
    const models = S.cat.monitors.filter((m) => m.impl === impl && m.exists);
    if (!(impl in S.monitorSel)) S.monitorSel[impl] = models[0]?.path || "";
    const sel = models.find((m) => m.path === S.monitorSel[impl]);
    const st = sel?.score;
    const stats = st ? `caught ${st.caught}/${st.failures} failures · false alarms ${st.false_alarms}/${st.successes}${sel.cal_runs ? ` · calibrated on ${sel.cal_runs} runs` : ""}` : "";
    return `<div class="mon ${models.length ? "" : "off"}">
      <div class="t"><span>Trajectory envelope · ${esc(IMPL_LABEL[impl])}</span><span class="tag">${used[impl] || 0} block${used[impl] === 1 ? "" : "s"}</span></div>
      ${models.length ? `<select data-mon="${impl}">${models.map((m) => `<option value="${esc(m.path)}" ${m.path === S.monitorSel[impl] ? "selected" : ""}>${esc(m.name)}</option>`).join("")}<option value="" ${S.monitorSel[impl] ? "" : "selected"}>off</option></select>
      <div class="stats">${esc(stats)}</div>` : '<div class="stats">no model fitted for this policy</div>'}
    </div>`;
  }).join("") + `
    <div class="mon off"><div class="t"><span>Object-state monitor</span><span class="tag off">not built</span></div>
    <div class="stats">${esc(S.TOOL.object_monitor.doc)}</div></div>
    <p class="hint">Tick “monitored” on a policy block to watch it. On an alarm the block fails, so the fallback moves on to the next recovery.</p>`;
  for (const s of document.querySelectorAll("[data-mon]")) s.onchange = () => { S.monitorSel[s.dataset.mon] = s.value; renderMonitors(); saveLocal(); };
}

// ---------------------------------------------------------------- maps (base frame, x forward, y left)
const WIDE = { x0: 0.22, x1: 0.5, y0: -0.37, y1: 0.05, w: 280, h: 210 };
const SQUARE = { x0: 0.13, x1: 0.55, y0: -0.37, y1: 0.05, w: 280, h: 280 };
let MAP = WIDE;
function mp(x, y) {  // forward = up, left = left
  const sx = MAP.w * (MAP.y1 - y) / (MAP.y1 - MAP.y0), sy = MAP.h * (MAP.x1 - x) / (MAP.x1 - MAP.x0);
  return [sx, sy];
}
const mr = (r) => r * MAP.w / (MAP.y1 - MAP.y0);
function rectFor(box) {
  const [ax, ay] = mp(box.x[1], box.y[1]), [bx, by] = mp(box.x[0], box.y[0]);
  return `x="${ax.toFixed(1)}" y="${ay.toFixed(1)}" width="${(bx - ax).toFixed(1)}" height="${(by - ay).toFixed(1)}"`;
}
function drawMap(svg, data, legend) {
  MAP = svg.id === "twinMap" ? SQUARE : WIDE;
  svg.setAttribute("viewBox", `0 0 ${MAP.w} ${MAP.h}`);
  const R = S.cat.regions;
  const ed = !!data.editable;
  let h = `<rect x="0" y="0" width="${MAP.w}" height="${MAP.h}" fill="#1a1e25"/>`;
  if (ed && S.cat.table_area) h += `<rect ${rectFor(S.cat.table_area)} fill="#232a35" stroke="#3a4352"/>`;
  h += `<rect ${rectFor(R.reach_map)} fill="none" stroke="#3b82f6" stroke-dasharray="4 3" opacity="0.7"/>`;
  h += `<rect ${rectFor(R.vla_training_area)} fill="#a855f7" fill-opacity="0.07" stroke="#a855f7" stroke-dasharray="2 3" opacity="0.8"/>`;
  const drag = (k) => (ed ? ` data-drag="${k}" class="draggable"` : "");
  const obj = (xy, kind, est) => {
    if (!xy || !isFinite(xy[0])) return "";
    const [cx, cy] = mp(xy[0], xy[1]);
    if (kind === "plate") {
      return `<g${drag("plate")}><circle cx="${cx}" cy="${cy}" r="${mr(0.045)}" fill="${est ? "#e5e7eb" : "none"}" fill-opacity="${est ? 0.12 : 0}" stroke="#e5e7eb" stroke-opacity="${est ? 0.9 : 0.35}" stroke-dasharray="${est ? "" : "3 3"}" pointer-events="all"/>
        <circle cx="${cx}" cy="${cy}" r="${mr(0.03)}" fill="none" stroke="#4ade80" stroke-opacity="${est ? 0.6 : 0.25}" stroke-dasharray="2 2"/>
        <circle cx="${cx}" cy="${cy}" r="2" fill="#e5e7eb" opacity="${est ? 1 : 0.4}"/></g>`;
    }
    return `<g${drag("bowl")}><circle cx="${cx}" cy="${cy}" r="${mr(0.047)}" fill="${est ? "#f59e0b" : "none"}" fill-opacity="${est ? 0.35 : 0}" stroke="#f59e0b" stroke-opacity="${est ? 1 : 0.45}" stroke-dasharray="${est ? "" : "3 3"}" pointer-events="all"/>
      <circle cx="${cx}" cy="${cy}" r="2" fill="#f59e0b" opacity="${est ? 1 : 0.5}"/></g>`;
  };
  const t = data.truth || {}, e = data.est || {};
  for (const [i, ob] of (data.obstacles || []).entries()) {
    const [cx, cy] = mp(ob.xy[0], ob.xy[1]), half = mr(ob.size_m / 2);
    h += `<g${S.running ? "" : drag("obs" + i)}><rect x="${cx - half}" y="${cy - half}" width="${2 * half}" height="${2 * half}" fill="#d98c26" fill-opacity="0.55" stroke="#f0a640"/>
      <text x="${cx}" y="${cy + 3}" text-anchor="middle" fill="#111">${i + 1}</text></g>`;
  }
  h += obj(t.plate, "plate", !data.est) + obj(t.bowl, "bowl", !data.est);
  if (data.est) h += obj(e.plate, "plate", true) + obj(e.bowl, "bowl", true);
  for (const [i, f] of (data.faults || []).entries()) {  // fault markers: push arrows, move targets
    const src = f.object === "plate" ? t.plate : t.bowl;
    if (!src) continue;
    const [sx, sy] = mp(src[0], src[1]);
    if (f.type === "push") {
      const [ex, ey] = mp(src[0] + f.dx, src[1] + f.dy);
      h += `<line x1="${sx}" y1="${sy}" x2="${ex}" y2="${ey}" stroke="#f87171" stroke-width="2" marker-end="url(#arr)"/><text x="${ex + 4}" y="${ey - 4}" fill="#f87171">F${i + 1}</text>`;
    } else if (f.type === "move") {
      const [ex, ey] = mp(f.x, f.y);
      h += `<line x1="${sx}" y1="${sy}" x2="${ex}" y2="${ey}" stroke="#f87171" stroke-dasharray="3 3"/>
        <g data-drag="fault${i}" class="draggable"><circle cx="${ex}" cy="${ey}" r="${mr(f.object === "plate" ? 0.045 : 0.047)}" fill="#f87171" fill-opacity="0.12" stroke="#f87171" stroke-dasharray="3 2" pointer-events="all"/>
        <text x="${ex}" y="${ey + 4}" text-anchor="middle" fill="#f87171">F${i + 1}</text></g>`;
    } else if (f.type === "slip") {
      h += `<text x="${sx + 10}" y="${sy - 10}" fill="#f87171">F${i + 1} slip</text>`;
    }
  }
  h = `<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#f87171"/></marker></defs>` + h;
  if (legend) {
    h += `<text x="6" y="12">↑ forward (robot)</text><text x="6" y="${MAP.h - 18}" fill="#3b82f6">▭ reach map</text>
      <text x="6" y="${MAP.h - 6}" fill="#a855f7">▭ SmolVLA training area</text>
      <text x="${MAP.w - 6}" y="${MAP.h - 30}" text-anchor="end">● bowl ◯ plate (4.5 cm success · 3 cm check)</text>`;
  } else if (data.est) {
    h += `<text x="6" y="12">solid = twin estimate · dashed = truth (eval only)</text>`;
  } else if (data.live) {
    h += `<text x="6" y="12">simulator truth (display only) · drag = live move</text>`;
  }
  svg.innerHTML = h;
}
function drawTwin() {
  const svg = $("#twinMap");
  if (!S.twin) {
    drawMap(svg, { truth: S.layout ? { bowl: S.layout.bowl_xy, plate: S.layout.plate_xy } : {} }, false);
    $("#twinCap").textContent = "camera twin · waiting for a look (dashed: layout)";
    return;
  }
  drawMap(svg, S.twin, false);
  const d = S.twin.dist;
  $("#twinCap").textContent = `twin @ ${S.twin.t.toFixed(1)} s (${S.twin.tag})` + (d != null ? ` · bowl↔plate ${(100 * d).toFixed(1)} cm` : "");
}

// ---------------------------------------------------------------- live run
function resetLive(keepLog) {
  for (const [id, c] of S.orig) { const b = S.ws.getBlockById(id); if (b) b.setColour(c); }
  S.orig.clear();
  if (S.ws) S.ws.highlightBlock(null);
  S.last = {}; S.segs = {}; S.rows = []; S.marks = []; S.t = 0; S.condNames = new Set();
  if (!keepLog) $("#log").innerHTML = "";
  drawTimeline();
}

function labelsFrom(spec) {
  S.labels = {}; S.kinds = {}; S.depth = {};
  const depth = (n, d) => { S.depth[n.id] = d; for (const c of n.children || []) depth(c, d + 1); };
  depth(spec, 0);
  for (const n of walk(spec)) {
    if (n.type === "tool") {
      const t = S.TOOL[n.tool];
      const vals = t.params.filter((p) => !["pick", "place_on", "question"].includes(p.name))
        .map((p) => p.type === "bool" ? (n.params[p.name] ? p.label : null) : (IMPL_LABEL[n.params[p.name]] || n.params[p.name]))
        .filter((v) => v !== null && v !== "");
      S.labels[n.id] = t.label + (vals.length ? " " + vals.join(", ") : "");
      S.kinds[n.id] = n.tool === "policy" ? "policy" : t.kind;
    } else {
      S.labels[n.id] = n.type === "skill" ? "◆ " + n.name : `${n.type} ${n.name || ""}`;
      S.kinds[n.id] = n.type === "skill" ? "skill:" + (S.SKILL[n.skill]?.role || "custom") : n.type;
    }
  }
}

function applyStatus(row) {
  S.t = Math.max(S.t, row.t);
  for (const [id, s] of Object.entries(row.changed)) {
    const prev = S.last[id];
    S.last[id] = s;
    if (!S.rows.includes(id) && s !== "INVALID") S.rows.push(id);
    const segs = (S.segs[id] = S.segs[id] || []);
    const open = segs.length && segs[segs.length - 1].b == null ? segs[segs.length - 1] : null;
    if (s === "RUNNING" && !open) segs.push({ a: row.t, b: null, s: "RUNNING" });
    else if (s === "SUCCESS" || s === "FAILURE") {
      if (open) { open.b = row.t; open.s = s; } else segs.push({ a: row.t, b: row.t, s });
    } else if (s === "INVALID" && open) { open.b = row.t; open.s = "INVALID"; }
    const b = S.ws.getBlockById(id);
    if (!b) continue;
    if (!S.orig.has(id)) S.orig.set(id, b.getColour());
    if (STATUS_COL[s]) b.setColour(STATUS_COL[s]);
    else if (s === "INVALID" && prev === "RUNNING") b.setColour(S.orig.get(id));
  }
  S.ws.highlightBlock(null);
  if (row.tip && S.ws.getBlockById(row.tip)) S.ws.highlightBlock(row.tip, true);
  $("#ovNode").textContent = row.tip_name ? "▶ " + row.tip_name : "";
  scheduleTimeline();
}

let tlPending = false;
function scheduleTimeline() {
  if (tlPending) return;
  tlPending = true;
  requestAnimationFrame(() => { tlPending = false; drawTimeline(); });
}
function drawTimeline() {
  const svg = $("#timeline");
  const W = svg.clientWidth || 600, L = 210, rowH = 15, top = 18;
  const rows = S.rows;
  const H = Math.max(120, top + rows.length * rowH + 8);
  svg.setAttribute("height", H);
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const T = Math.max(10, S.t * 1.05);
  const X = (t) => L + (W - L - 10) * (t / T);
  let h = "";
  const step = T > 120 ? 30 : T > 50 ? 10 : 5;
  for (let t = 0; t <= T; t += step) {
    h += `<line x1="${X(t)}" x2="${X(t)}" y1="${top - 4}" y2="${H}" style="stroke:var(--tl-grid)"/><text x="${X(t)}" y="11" style="fill:var(--faint)" font-size="9" text-anchor="middle">${t}s</text>`;
  }
  rows.forEach((id, i) => {
    const y = top + i * rowH, kind = S.kinds[id] || "";
    const isSkill = kind.startsWith("skill"), isComp = ["sequence", "fallback", "retry", "inverter"].includes(kind);
    const lab = (S.labels[id] || id).slice(0, 30 - Math.min(12, S.depth[id] || 0));
    const indent = 2 + 9 * Math.max(0, (S.depth[id] || 0) - 1);
    h += `<text x="${indent}" y="${y + 10}" style="fill:${isSkill ? "var(--text)" : isComp ? "var(--muted)" : "var(--text2)"}" font-size="10" font-weight="${isSkill ? 600 : 400}">${esc(lab)}</text>`;
    for (const sg of S.segs[id] || []) {
      const a = X(sg.a), b = X(sg.b == null ? S.t : sg.b);
      const col = sg.s === "SUCCESS" ? "#16a34a" : sg.s === "FAILURE" ? "#dc2626" : sg.s === "RUNNING" ? "#eab308" : "#475569";
      if (sg.b != null && sg.b === sg.a) {
        h += `<path d="M${a} ${y + 2} l4 5 l-4 5 l-4 -5z" fill="${col}"><title>${esc(S.labels[id])}: ${sg.s} @ ${sg.a}s</title></path>`;
      } else {
        h += `<rect x="${a}" y="${y + (isSkill || isComp ? 1 : 3)}" width="${Math.max(2, b - a)}" height="${isSkill || isComp ? 12 : 8}" rx="2" fill="${col}" fill-opacity="${isSkill || isComp ? 0.35 : 0.9}"><title>${esc(S.labels[id])}: ${sg.s} ${sg.a}–${sg.b ?? "…"} s</title></rect>`;
      }
    }
  });
  for (const m of S.marks) {
    h += `<line x1="${X(m.t)}" x2="${X(m.t)}" y1="${top - 4}" y2="${H}" stroke="${m.c}" stroke-dasharray="3 2" opacity="0.8"/><text x="${X(m.t) + 2}" y="${top - 6}" fill="${m.c}" font-size="9">${esc(m.label)}</text>`;
  }
  if (S.running) h += `<line x1="${X(S.t)}" x2="${X(S.t)}" y1="${top - 4}" y2="${H}" stroke="#eab308" opacity="0.6"/>`;
  svg.innerHTML = h;
}

function cm(m) { return m == null ? "–" : (100 * m).toFixed(1) + " cm"; }
function logLine(e) {
  const k = e.kind, node = e.node ? `<b>${esc(e.node)}</b>` : "";
  switch (k) {
    case "task_look": {
      const parts = Object.entries(e.objects).map(([n, o]) => n === "drawer" ? `drawer open ${cm(o.opening_m)}` : `${n.replace(/_/g, " ")} ${o.xy ? o.xy.map((v) => v.toFixed(3)).join(", ") : "not seen"}`);
      return ["info", `task look (${WS_LABEL[e.station] || e.station}): ${parts.join(" · ")}`];
    }
    case "plan": return ["dim", `${node} pick at (${e.pick.slice(0, 2).map((v) => v.toFixed(3)).join(", ")}) → place at (${e.place.slice(0, 2).map((v) => v.toFixed(3)).join(", ")})`];
    case "run_start": return ["info", (e.cell && e.cell.length ? "Cell: " + e.cell.map((w) => `${WS_LABEL[w.id] || w.id} ${TASK_LABEL[w.task] || w.task}${w.order ? " [" + w.order.join(", ") + "]" : ""}`).join(" → ") + " · " : "") + `Run started · layout ${e.seed}${e.scene === "edited" ? " (edited scene" + (e.obstacles ? `, ${e.obstacles} obstacle(s)` : "") + ")" : ""} · robot at ${e.start}` + ((e.faults || []).length ? " · faults: " + e.faults.map((f) => `${f.type} ${f.object || "bowl"} @${f.at}`).join(", ") : "") + ((e.warnings || []).length ? " · " + e.warnings.join("; ") : "")];
    case "start": return $("#verbose").checked ? ["dim", `start ${node}`] : null;
    case "end": return S.condNames.has(e.node) ? null : [e.ok ? "ok" : "fail", node];
    case "twin": {
      const o = e.objects;
      return ["info", `camera twin (${e.tag}): bowl ${o.bowl.xy.map((v) => v.toFixed(3)).join(", ")}${o.bowl.lifted ? " lifted" : ""}${o.bowl.tipped ? " tipped" : ""} · plate ${o.plate.xy.map((v) => v.toFixed(3)).join(", ")} · bowl error ${cm(o.bowl.err_m)} (eval)`];
    }
    case "check":
      if (e.perceived_opening_m != null) return ["", `${node} perceived opening ${cm(e.perceived_opening_m)} · truth: drawer ${cm(e.truth.drawer_opening_m)} open (eval)`];
      if (e.offset_m || e.xy || e.reason) return ["", `${node} ${e.offset_m ? "offset from tray centre " + e.offset_m.map(cm).join(", ") : e.xy ? "seen at " + e.xy.map((v) => v.toFixed(3)).join(", ") : esc(e.reason)} · truth: ${e.truth.success ? "task done" : "task not done yet"} (eval)`];
      return ["", `${node} perceived bowl↔plate ${e.perceived_dist_m != null && isFinite(e.perceived_dist_m) ? cm(e.perceived_dist_m) : "not visible"} · truth: ${e.truth.success ? "on plate" : "not on plate"} (eval)`];
    case "condition": return [e.ok ? "ok" : "fail", `${node}` + (e.reason ? ` — ${esc(e.reason)}` : "")];
    case "disturbance": return ["warn", `⚡ ${e.live ? "live" : "injected"} ${e.etype} ${e.object || "bowl"}` + (e.live ? "" : ` at policy step ${e.step}`) + (e.x != null ? ` → (${cm(e.x)}, ${cm(e.y)})` : e.dx != null ? ` by (${cm(e.dx)}, ${cm(e.dy)})` : "")];
    case "monitor_alarm": return ["warn", `monitor alarm in ${node}: ${esc(e.message)} (${e.check}, ${e.t_skill_s}s into the skill)`];
    case "monitor_missing": return ["warn", `${node}: monitored, but no model is selected for ${e.impl}`];
    case "recovery_writing": return ["info", `✎ ${node}: asking ${esc(e.model)} for a recovery program (attempt ${e.attempt}) …`];
    case "generated_code": return [e.error ? "fail" : "info", `✎ ${node}: program ${e.file ? esc(e.file) : "–"} from ${esc(e.model)}` + (e.cached ? " (cached, free)" : ` · ${e.tokens} tokens · $${(e.usd || 0).toFixed(3)}`) + (e.error ? " · " + esc(e.error) : "") + (e.plan ? " — " + esc(e.plan.replace(/\*\*/g, "").slice(0, 160)) : "")];
    case "program_rejected": return ["fail", `${node}: program rejected by the static check: ${esc(e.errors.join("; "))}`];
    case "recovery_declined": return ["warn", `${node}: the writer declined (no robot motion): ${esc((e.notes || []).join(" "))}`];
    case "recovery_skip": return ["warn", `${node}: skipped — ${esc(e.reason)}`];
    case "generated_run": case "saved_run": return [e.program_error ? "fail" : "ok", `${node}: program ran on the robot` + (e.program_error ? " with an error: " + esc(e.program_error) : "") + ((e.notes || []).length ? " · " + esc(e.notes.join(" ")) : "")];
    case "escalation_generate": return [e.ok ? "ok" : "fail", `${node}: escalation → written recovery ${e.ok ? "fixed it" + (e.recovery ? " (saved as '" + esc(e.recovery) + "')" : "") : "did not fix it"}`];
    case "tree_updated": return ["ok", `🌳 tree '${esc(e.tree)}' updated to v${e.version}: recovery '${esc(e.recovery)}' inserted before 'escalate' (see Tree library)`];
    case "recovery_saved": return ["ok", `💾 saved as recovery '${esc(e.recovery)}' (${e.status}): reuse it from the palette (recover · saved)`];
    case "twin_rehearsal_error": return ["fail", `${node}: twin could not be built or simulated: ${esc(e.error)}`];
    case "twin_rehearsal": return [e.success ? "ok" : "fail", `twin rehearsal${e.saved ? " of '" + esc(e.saved) + "'" : e.generated ? " of the written program" : ""}: bowl ${cm(e.bowl_to_plate_xy_m)} from the plate in the twin` + (e.plate_clear === false ? ", plate not clear" : "") + (e.upright === false ? ", bowl not upright" : "")];
    case "twin_memory": return ["dim", `plate partly hidden: using the survey's plate pose`];
    case "perception": return ["dim", `${node} reads object poses from the ${e.source}`];
    case "perception_failed": return ["warn", `${node}: ${esc(e.reason)}`];
    case "precondition_failed": return ["warn", `${node}: ${esc(e.reason)}`];
    case "policy_loading": return ["info", `loading SmolVLA for ${node} (first use, ~10-30 s)`];
    case "escalate": return ["human", `asking a person: “${esc(e.reason)}”`];
    case "human_answer": return ["human", `answer: ${esc(e.answer)}`];
    case "human_intervention": return ["human", `${esc(e.action)} (simulated)`];
    case "recovery_skip": return ["warn", `${node}: ${esc(e.reason)}`];
    case "run_end": return null;
    default:
      if (k.startsWith("grasp:")) return ["dim", `${node} grasped the ${esc(k.slice(6).replace(/_/g, " "))}`];
      if (k.startsWith("release:")) return ["dim", `${node} released the ${esc(k.slice(8).replace(/_/g, " "))}`];
      return ["dim", `${esc(k)} ${node}`];
  }
}
function addLog(e) {
  const r = logLine(e);
  if (!r) return;
  const li = document.createElement("li");
  li.className = r[0];
  li.innerHTML = `<span class="t">${(e.t ?? 0).toFixed(1)}</span><span class="m">${r[1]}</span>`;
  const ol = $("#log");
  const atEnd = ol.scrollHeight - ol.scrollTop - ol.clientHeight < 30;
  ol.appendChild(li);
  if (atEnd) ol.scrollTop = ol.scrollHeight;
}

function onEvent(e) {
  if (e.t != null) { S.t = Math.max(S.t, e.t); $("#ovTime").textContent = `t = ${S.t.toFixed(1)} s robot time`; }
  if (e.kind === "condition") S.condNames.add(e.node);
  addLog(e);
  if (e.kind === "twin") {
    const o = e.objects, tr = e.truth_eval_only || {};
    const b = o.bowl.xy, p = o.plate.xy;
    S.twin = { t: e.t, tag: e.tag, est: { bowl: b, plate: p }, truth: tr, dist: isFinite(b[0]) && isFinite(p[0]) ? Math.hypot(b[0] - p[0], b[1] - p[1]) : null };
    drawTwin();
    S.marks.push({ t: e.t, c: "#60a5fa", label: "twin" });
  }
  if (e.kind === "tree_updated" && !S.replay) { banner(`Tree '${e.tree}' is now v${e.version} with the new recovery '${e.recovery}' (Tree library, card 6).`); loadTreeLib(); }
  if (e.kind === "twin_rehearsal") {
    S.marks.push({ t: e.t, c: "#22d3ee", label: "rehearsal" });
    if (e.video && S.runName) {
      const v = $("#vidTwin");
      v.src = `/runs/${encodeURIComponent(S.runName)}/${e.video}?t=${Date.now()}`;
      v.play().catch(() => {});
      $("#twinView").hidden = false;
      const cap = $("#twinVidCap");
      cap.className = e.success ? "ok" : "fail";
      cap.textContent = `rehearsal @ ${e.t.toFixed(1)} s robot time (planned in the twin, the robot waits): ` +
        (e.success ? `bowl ${cm(e.bowl_to_plate_xy_m)} from the plate in the twin → run it on the robot` : `failed in the twin (${cm(e.bowl_to_plate_xy_m)}) → skip this recovery`);
    }
  }
  if (e.kind === "disturbance") S.marks.push({ t: e.t, c: "#f87171", label: e.etype });
  if (e.kind === "monitor_alarm") {
    S.marks.push({ t: e.t, c: "#fb923c", label: "alarm" });
    const m = $("#monitorLive");
    m.hidden = false; m.className = "card monitorLive alarm";
    m.innerHTML = `<h3>Monitor</h3><b>Alarm</b> in ${esc(e.node)} at ${e.t.toFixed(1)} s: ${esc(e.message)}`;
  }
  if (e.kind === "escalate") S.marks.push({ t: e.t, c: "#fcd34d", label: "ask" });
  if (e.kind === "start" && /policy/.test(e.node || "") && e.node) {
    const spec = S.runSpec;
    if (spec) {
      const mon = [...walk(spec)].some((n) => n.tool === "policy" && n.params.monitor);
      if (mon && $("#monitorLive").className.indexOf("alarm") < 0) {
        const m = $("#monitorLive");
        m.hidden = false; m.className = "card monitorLive";
        m.innerHTML = `<h3>Monitor</h3>watching monitored policy blocks · no alarm so far`;
      }
    }
  }
  scheduleTimeline();
}

function setRunning(on, label) {
  S.running = on;
  $("#liveCtl").hidden = !on;
  if (!on) S.liveObjs = null;
  if (S.cat) drawLayout();
  $("#btnRun").disabled = on;
  $("#btnStop").disabled = !on;
  const pill = $("#statusPill");
  pill.className = "pill " + (on ? "running" : label || "");
  pill.textContent = on ? "running" : label || "idle";
  const hint = $("#editHint");
  hint.className = "editHint" + (on ? " running" : "");
  hint.textContent = on ? "running live — edits apply to the next run" : "drag blocks from the left palette · right-click a block to collapse or disable it";
}

function showResult(r) {
  const tr = r.truth_final || {};
  const ok = r.status === "SUCCESS";
  const agree = ok === !!tr.success;
  const stations = tr.stations ? Object.entries(tr.stations).map(([sid, t]) => {
    const what = t.bowl_to_plate_xy_m != null ? `bowl ${cm(t.bowl_to_plate_xy_m)} from the plate`
      : t.in_tray ? "in tray: " + Object.entries(t.in_tray).filter(([, v]) => v).map(([n]) => n.replace(/_/g, " ")).join(", ") + ` (order: ${t.order.map((n) => n.replace(/_/g, " ")).join(", ")})`
      : `drawer ${cm(t.drawer_opening_m)} open · part ${t.part_in_drawer ? "inside" : "not inside"}`;
    return `<dt>${esc(WS_LABEL[sid] || sid)} (truth)</dt><dd class="${t.success ? "ok" : "bad"}">${t.success ? "done" : "not done"} · ${esc(what)}</dd>`;
  }).join("") : "";
  $("#result").innerHTML = `<h3>Result</h3><div class="hint">${esc(r.run)}</div>
    <div class="big ${ok ? "ok" : "bad"}">Tree ${esc(r.status)}</div>
    <dl class="kv">
      ${stations || `<dt>Bowl on plate (truth)</dt><dd class="${tr.success ? "ok" : "bad"}">${tr.success ? "yes" : "no"} · ${cm(tr.bowl_to_plate_xy_m)} from centre${tr.upright === false ? " · tipped" : ""}</dd>`}
      <dt>Camera check vs truth</dt><dd class="${agree ? "ok" : "bad"}">${agree ? "agree" : ok ? "false 'done' (check said yes)" : "cautious (truth yes, tree no)"}</dd>
      <dt>Robot time</dt><dd>${r.robot_seconds} s (wall ${r.wall_seconds} s)</dd>
      <dt>Escalated</dt><dd>${r.escalated ? "yes" : "no"}</dd>
      <dt>Monitor alarm</dt><dd>${r.monitor_alarm ? esc(r.monitor_alarm.node) + " at " + r.monitor_alarm.t + " s" : "none"}</dd>
      <dt>Robot ends at</dt><dd>${esc(r.location)}</dd>
      <dt>Logged</dt><dd><a href="/runs/${encodeURIComponent(r.run)}/run.mp4" target="_blank">video</a> · <a href="/runs/${encodeURIComponent(r.run)}/bt_log.json" target="_blank">log</a> · <a href="/runs/${encodeURIComponent(r.run)}/tree.xml" target="_blank">tree.xml</a></dd>
    </dl>`;
}

function connectSSE() {
  const es = new EventSource("/api/events");
  es.onmessage = (m) => {
    const msg = JSON.parse(m.data);
    if (msg.type === "run_start") {
      S.runSpec = msg.spec;
      S.runName = msg.run;
      labelsFrom(msg.spec);
      resetLive(false);
      S.twin = null; drawTwin();
      $("#twinView").hidden = true; $("#vidTwin").removeAttribute("src");
      $("#monitorLive").hidden = true; $("#monitorLive").className = "card monitorLive";
      $("#result").innerHTML = `<h3>Result</h3><p class="hint">Running ${esc(msg.run)} …</p>`;
      setRunning(true);
    } else if (msg.type === "objects") {
      if (S.running && !S.drag) { S.liveObjs = msg; drawLayout(); }
    } else if (msg.type === "status") applyStatus(msg);
    else if (msg.type === "event") onEvent(msg);
    else if (msg.type === "ask") showAsk(msg);
    else if (msg.type === "answered") hideAsk();
    else if (msg.type === "run_end") {
      setRunning(false, msg.status); hideAsk(); showResult(msg); S.ws.highlightBlock(null); drawTimeline(); refreshRuns(); loadTreeLib();
    } else if (msg.type === "run_error") {
      setRunning(false, "ERROR"); hideAsk();
      $("#result").innerHTML = `<h3>Result</h3><p class="bad">Run failed: ${esc(msg.error)}</p>`;
      refreshRuns();
    }
  };
  es.onerror = () => { $("#statusPill").textContent = S.running ? "reconnecting" : "offline?"; };
}

function showAsk(a) {
  $("#askQ").textContent = a.question;
  $("#askModal").hidden = false;
  const end = Date.now() + (a.timeout_s - (Date.now() / 1000 - a.since > 0 ? Math.max(0, Date.now() / 1000 - a.since) : 0)) * 1000;
  clearInterval(S.askTimer);
  const tick = () => { const left = Math.max(0, Math.round((end - Date.now()) / 1000)); $("#askLeft").textContent = left; if (!left) hideAsk(); };
  tick();
  S.askTimer = setInterval(tick, 500);
}
function hideAsk() { $("#askModal").hidden = true; clearInterval(S.askTimer); }

// ---------------------------------------------------------------- header actions
async function post(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  return r.json();
}
function banner(msg) {
  const b = $("#banner");
  b.hidden = !msg; b.textContent = msg || "";
  if (msg) setTimeout(() => { b.hidden = true; }, 8000);
}
async function run() {
  const spec = workspaceSpec();
  const r = await post("/api/run", { spec, env: readEnv() });
  if (r.errors) return banner("Cannot run: " + r.errors.join(" · "));
  if (r.error) return banner(r.error);
}
async function refreshRuns() {
  const st = await (await fetch("/api/state")).json();
  $("#runs").innerHTML = st.runs.map((r) => `<li><span class="${r.truth ? "ok" : r.truth === false ? "bad" : ""}">${r.truth ? "●" : r.truth === false ? "●" : "○"}</span>
    <span class="n" title="${esc(r.run)}">${esc(r.run)}</span><span>${r.status ?? ""}</span>
    ${r.video ? `<a href="#" data-replay="${esc(r.run)}" title="replay: tree, log, timeline and twin rehearsals in sync with the video">replay</a>` : ""}</li>`).join("") || '<li class="hint">no runs yet</li>';
  $("#runs").querySelectorAll("a[data-replay]").forEach((a) => a.onclick = (ev) => { ev.preventDefault(); replayRun(a.dataset.replay); });
  return st;
}

// ---------------------------------------------------------------- replay of a logged run
// run.mp4 holds one frame per 0.1 s robot step at 20 fps (2x speed): robot time = 2 x video time.
// Events and tree states are fed in robot-time order as the video plays; twin rehearsals and
// written programs happen at one instant of robot time (the robot waits while they run).
async function replayRun(name) {
  if (S.running) return banner("Stop the run before replaying.");
  stopReplay();
  const base = `/runs/${encodeURIComponent(name)}/`;
  let log, spec;
  try {
    log = await (await fetch(base + "bt_log.json")).json();
    spec = await (await fetch(base + "spec.json")).json();
  } catch (e) { return banner("Replay: run files missing (" + e + ")"); }
  S.runName = name; S.runSpec = spec;
  specToWorkspace(spec, true);
  labelsFrom(spec); resetLive(false);
  S.twin = null; drawTwin();
  $("#twinView").hidden = true; $("#vidTwin").removeAttribute("src");
  $("#result").innerHTML = `<h3>Result</h3><p class="hint">Replaying ${esc(name)} …</p>`;
  const items = [...(log.timeline || []).map((r) => ({ t: r.t, row: r })), ...(log.events || []).map((e) => ({ t: e.t, ev: e }))];
  items.sort((a, b) => a.t - b.t);
  const v = $("#vidReplay");
  v.src = base + "run.mp4"; v.hidden = false; $("#vidOverview").hidden = true;
  $("#replayBar").hidden = false; $("#replayName").textContent = "replay · " + name;
  let k = 0;
  S.replay = { items, log, timer: null };
  const feed = () => {
    const t = v.ended ? Infinity : v.currentTime * 2;
    while (k < items.length && items[k].t <= t + 1e-6) {
      const it = items[k++];
      if (it.row) applyStatus(it.row); else { const e = { ...it.ev }; if ("type" in e) { e.etype = e.type; delete e.type; } onEvent(e); }
    }
    if (k >= items.length) { showResult({ ...log, run: name }); drawTimeline(); clearInterval(S.replay.timer); }
  };
  S.replay.timer = setInterval(feed, 100);
  v.play().catch(() => {});
}
function stopReplay() {
  if (S.replay) clearInterval(S.replay.timer);
  S.replay = null;
  const v = $("#vidReplay"); v.pause(); v.removeAttribute("src"); v.hidden = true;
  $("#vidOverview").hidden = false; $("#replayBar").hidden = true;
}

// ---------------------------------------------------------------- tree library (versions)
async function loadTreeLib() {
  try { S.lib = await (await fetch("/api/tree_library")).json(); } catch (e) { S.lib = null; }
  renderTreeLib();
}
function renderTreeLib() {
  const el = $("#treeLib");
  if (!S.lib || !S.lib.trees.length) { el.innerHTML = '<p class="hint">no trees logged yet: every run adds its tree here</p>'; return; }
  el.className = "treeLib";
  el.innerHTML = S.lib.trees.map((t) => `<div class="tree"><b>${esc(t.name)}</b> <span class="hint">${t.versions.length} version(s)</span>
    <ol>${t.versions.slice().reverse().map((v) => `<li><button class="ghost small" data-tree="${esc(t.name)}" data-ver="${v.version}" title="load this version into the editor">v${v.version}</button>
      <span class="${v.author.startsWith("auto") ? "auto" : ""}">${esc(v.author)}</span> · ${esc(v.created.replace("T", " "))} · ${v.runs} run(s), ${v.done} done
      <div class="hint">${esc(v.reason)}</div>
      ${v.parent ? `<div class="diff">${v.diff.map((d) => `<span class="${d[0] === "+" ? "add" : "del"}">${esc(d)}</span>`).join("\n")}</div>` : ""}</li>`).join("")}</ol></div>`).join("");
  el.querySelectorAll("button[data-tree]").forEach((b) => b.onclick = () => loadLibTree(b.dataset.tree, +b.dataset.ver));
}
async function loadLibTree(name, ver) {
  if (S.running) return banner("Stop the run before loading a tree.");
  const r = await (await fetch(`/api/tree_library?name=${encodeURIComponent(name)}&version=${ver}`)).json();
  if (r.error) return banner(r.error);
  specToWorkspace(r.spec);
  $("#treeName").value = name;
  saveLocal();
  banner(`Loaded tree ${name} v${ver} (${r.author}: ${r.reason}). Set the scene and faults, then Run live; the run is logged against this tree.`);
}
function download(name, text, type) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
function bindHeader() {
  $("#btnRun").onclick = run;
  $("#btnStop").onclick = () => post("/api/stop", {});
  $("#btnXml").onclick = async () => {
    const r = await validate();
    if (!r || r.errors.length) return banner("Fix the tree first: " + (r ? r.errors.join(" · ") : "no root"));
    download("g1_tree.xml", r.xml, "application/xml");
  };
  $("#btnSave").onclick = async () => {
    const name = prompt("Save tree as (letters, digits, - and _):", "my_tree");
    if (!name) return;
    const r = await post("/api/trees", { name, workspace: Blockly.serialization.workspaces.save(S.ws), spec: workspaceSpec(), env: readEnv() });
    banner(r.ok ? `Saved data/g1_studio/trees/${r.name}.json` : r.error);
  };
  $("#btnOpen").onclick = async () => {
    const r = await (await fetch("/api/trees")).json();
    $("#treeList").innerHTML = r.trees.map((t) => `<li><button data-tree="${esc(t)}">${esc(t)}</button></li>`).join("") || '<li class="hint">no saved trees yet</li>';
    $("#openModal").hidden = false;
    for (const b of document.querySelectorAll("[data-tree]")) b.onclick = async () => {
      const t = await (await fetch("/api/trees/" + encodeURIComponent(b.dataset.tree))).json();
      S.loading = true;
      Blockly.serialization.workspaces.load(t.workspace, S.ws);
      S.loading = false;
      $("#openModal").hidden = true;
      onTreeChanged();
    };
  };
  $("#openClose").onclick = () => { $("#openModal").hidden = true; };
  $("#askPlaced").onclick = () => { post("/api/answer", { answer: "placed" }); hideAsk(); };
  $("#askNo").onclick = () => { post("/api/answer", { answer: "give_up" }); hideAsk(); };
  $("#btnTheme").onclick = () => setTheme(currentTheme() === "light" ? "dark" : "light");
  setTheme(currentTheme());
  $("#askGen").onclick = () => { post("/api/answer", { answer: "generate" }); hideAsk(); };
  $("#replayClose").onclick = stopReplay;
  window.addEventListener("resize", scheduleTimeline);
}

// ---------------------------------------------------------------- start
// ---------------------------------------------------------------- failure-case catalog (FMEA)
// Cases come from src/graft/failure_cases.py; cell values only from a logged catalog run.
const VERDICT_CLASS = { false_done: "bad", error: "err", escalated: "warn", false_reject: "warn", recovered: "ok", main: "ok" };
async function loadFailureCases() {
  try { S.fc = await (await fetch("/api/failure_cases")).json(); } catch (e) { S.fc = null; }
  renderFailureCases();
}
function renderFailureCases() {
  const fc = S.fc, el = $("#fcases");
  if (!fc) { el.innerHTML = '<p class="hint">catalog unavailable</p>'; return; }
  // columns are tree versions; each row uses its own task's tree (bowl: code / SmolVLA trees)
  const COLS = [["v1", (t) => t.endsWith("_v1") && !t.startsWith("smolvla")], ["v2", (t) => t.endsWith("_v2") && !t.startsWith("smolvla")], ["VLA v2", (t) => t.startsWith("smolvla")]];
  const treeFor = (c, test) => Object.keys(fc.trees).find((t) => test(t) && (fc.trees[t].task || "bowl_to_plate") === (c.task || "bowl_to_plate"));
  const head = `<tr><th>case · failure mode</th>${COLS.map(([lab]) => `<th>${esc(lab)}</th>`).join("")}</tr>`;
  const rows = fc.cases.map((c) => {
    const cells = COLS.map(([, test]) => {
      const t = treeFor(c, test);
      if (!t) return `<td class="na"></td>`;
      const x = fc.results?.cells[`${c.id}|${t}`];
      if (!x) return `<td><button class="fcell none" data-case="${c.id}" data-tree="${t}" title="${esc(fc.trees[t].label)}: not run (load case + tree)">–</button></td>`;
      const tip = fc.trees[t].label + "\n" + Object.entries(x.counts).map(([k, n]) => `${n} ${fc.verdicts[k]}`).join("\n");
      return `<td><button class="fcell ${VERDICT_CLASS[x.worst]}" data-case="${c.id}" data-tree="${t}" title="${esc(tip)}">${x.handled}/${x.runs}${x.counts.false_done ? " ✕" : ""}</button></td>`;
    }).join("");
    const tip = `cause: ${c.cause}\neffect: ${c.effect}\ndetect: ${c.detect}\nreact: ${c.react}\norigin: ${c.origin}`;
    const tag = c.task ? `<span class="tag">${esc(TASK_LABEL[c.task] || c.task)}</span> ` : "";
    return `<tr><td title="${esc(tip)}"><button class="ghost small fid" data-case="${c.id}" title="load this case (keep the current tree)">${c.id}</button> ${tag}${esc(c.mode)}</td>${cells}</tr>`;
  }).join("");
  const src = fc.results_dir ? `logged runs: <code>${esc(fc.results_dir)}</code>` : "no logged catalog run yet";
  el.innerHTML = `<table class="fcases">${head}${rows}</table>
    <p class="hint">${src}. ✕ = tree said done, simulator says not done. Green: handled; amber: a person was asked; red: undetected. Hover a cell for the tree.</p>`;
  el.querySelectorAll("button[data-case]").forEach((b) => b.onclick = () => loadCase(b.dataset.case, b.dataset.tree));
}
function loadCase(id, tree) {
  if (S.running) return banner("Stop the run before loading a case.");
  const c = S.fc.cases.find((x) => x.id === id);
  if (!tree && c.task) tree = Object.keys(S.fc.trees).find((t) => S.fc.trees[t].task === c.task && t.endsWith("_v2"));
  $("#seed").value = S.fc.seeds[0];
  $("#start").value = "workstation";
  S.cell = c.cell ? JSON.parse(JSON.stringify(c.cell)) : [{ id: "workstation", task: "bowl_to_plate" }];
  renderCell();
  S.faults = c.faults.map((f) => ({ ...f }));
  S.scene = c.scene ? JSON.parse(JSON.stringify(c.scene)) : null;
  if (S.scene) S.scene.obstacles = S.scene.obstacles || [];
  const sc = c.scene || {};
  $("#oddState").value = sc.stack === "bowl_on_plate" ? "bowl_on_plate_upside" : sc.stack === "plate_on_bowl" ? "plate_on_bowl"
    : sc.plate_items ? "box_on_plate" : sc.bowl_pose === "upside_down" ? "upside_down" : "";
  setSceneOn(!!c.scene);
  renderFaults();
  if (tree && S.fc.trees[tree]) specToWorkspace(S.fc.trees[tree].spec);
  refreshLayout(true).then(() => sceneChanged(!c.scene ? false : true));
  banner(`Loaded ${id} (${c.mode})${tree ? " with tree " + tree : ""}: seed ${S.fc.seeds[0]}, robot at the workstation.`);
}

async function init() {
  S.cat = await (await fetch("/api/catalog")).json();
  for (const t of S.cat.tools) S.TOOL[t.id] = t;
  for (const s of S.cat.skills) S.SKILL[s.id] = s;
  const saved = loadLocal();
  if (saved) {
    S.task = saved.task || S.task;
    if (saved.builder) S.builder = { ...S.builder, ...saved.builder };
    if (saved.monitorSel) S.monitorSel = saved.monitorSel;
    if (Array.isArray(saved.cell) && saved.cell.length) S.cell = saved.cell;
  }
  defineBlocks();
  injectWorkspace();
  renderTasks(); renderEnvs(); renderCell(); renderBuilder(); renderMonitors(); bindEnv(); bindHeader();
  if (saved && saved.env) {
    const e = saved.env;
    $("#seed").value = e.seed ?? 1000; $("#start").value = e.start || "dock";
    S.faults = Array.isArray(e.faults) ? e.faults : [];
    if (e.disturb?.type === "slip") S.faults.unshift({ type: "slip", object: "bowl", at: e.disturb.at ?? 30 });
    if (e.disturb?.type === "bump") S.faults.unshift({ type: "push", object: "bowl", at: e.disturb.at ?? 6, dx: e.disturb.dx ?? 0.045, dy: e.disturb.dy ?? 0 });
    if (e.scene) { S.scene = e.scene; S.scene.obstacles = S.scene.obstacles || []; }
    $("#pace").value = e.pace || "realtime"; $("#hd").checked = !!e.hd;
    if (e.grip) $("#grip").value = e.grip;
    if (e.escalation) $("#escalation").value = e.escalation;
    if (e.tree_name) $("#treeName").value = e.tree_name;
    S.sceneOn = !!e.scene;
  }
  setSceneOn(S.sceneOn);
  renderFaults();
  let restored = false;
  if (saved && saved.ws) {
    try { S.loading = true; Blockly.serialization.workspaces.load(saved.ws, S.ws); restored = S.ws.getBlocksByType("bt_root", false).length > 0; }
    catch (err) { restored = false; } finally { S.loading = false; }
  }
  if (!restored) buildFromTask(); else onTreeChanged();
  connectSSE();
  loadFailureCases();
  loadTreeLib();
  const st = await refreshRuns();
  await refreshLayout(!st.running);
  if (st.running) setRunning(true);
}
init().catch((e) => banner("Studio failed to start: " + e.message));
