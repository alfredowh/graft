/* GRAFT Studio. Deploy a main policy to a robot cell inside a behavior tree:
   prompt -> cell pop-up -> job tree -> run -> (failure) -> escalation -> autonomous recovery
   (look, synthesize, rehearse in the twin, run) -> stress test (planned) -> tree library.

   The Cell Studio (src/graft/cell_studio.py, full UI at /cell/) does the work; this page embeds it
   in one same-origin iframe, sets its controls and presses its buttons, so a run here is exactly a
   run there, and both UIs stay usable on their own. Flow blocks change state only from the cell's
   events (/api/events). */
(function () {
  const $ = (s, r) => (r || document).querySelector(s);
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const TASKS = { bowl_to_plate: "Bowl to plate", pack_order: "Pack an order", load_drawer: "Load a drawer" };
  const theme = document.documentElement.dataset.theme || "light";

  // ------------------------------------------------------------------ model usage (recovery writer ledger)
  async function usage() {
    try {
      const u = await (await fetch("/api/usage")).json();
      const el = $("#d-usage");
      if (el) el.textContent = `${Number(u.tokens || 0).toLocaleString()} tokens · $${Number(u.usd || 0).toFixed(2)}`;
    } catch (e) {}
  }

  // ------------------------------------------------------------------ process flow (design)
  const LANES = [
    { id: "run", name: "Plan and run" },
    { id: "esc", name: "Recover and escalate" },
    { id: "auto", name: "Autonomous recovery" },
  ];
  const B = {
    skill: { lane: "run", col: 1, n: "1", t: "Main policy", s: "a program or a VLA, from your development pipeline", who: "you" },
    cell: { lane: "run", col: 2, n: "2", t: "Cell and scene", s: "robot, workstations, tasks, start pose", who: "you" },
    tree: { lane: "run", col: 3, n: "3", t: "Job tree", s: "behavior tree from skills, one branch per station", who: "Studio" },
    exec: { lane: "run", col: 4, n: "4", t: "Run on the robot", s: "main policy per station: code or VLA", who: "robot" },
    check: { lane: "run", col: 5, n: "5", t: "Checks and monitor", s: "condition after every step, trajectory monitor", who: "tree" },
    done: { lane: "run", col: 6, n: "6", t: "Job done", s: "verified by the tree's own checks", who: "tree" },
    hand: { lane: "esc", col: 2, n: "8a", t: "Fixed by hand", s: "logged as a human intervention", who: "you" },
    ask: { lane: "esc", col: 3, n: "8", t: "Ask a person", s: "fix it by hand, or let GRAFT recover on its own", who: "you", choice: true },
    rec: { lane: "esc", col: 5, n: "7", t: "Recoveries in the tree", s: "re-look, twin program, saved recoveries", who: "tree" },
    look: { lane: "auto", col: 1, n: "9", t: "Look and build twin", s: "head camera → object estimate → twin scene", who: "twin" },
    synth: { lane: "auto", col: 2, n: "10", t: "Synthesize recovery", s: "code or VLA: repair the main policy or add a recovery", who: "generator" },
    rehearse: { lane: "auto", col: 3, n: "11", t: "Rehearse in the twin", s: "the robot waits; only a rehearsal that works runs", who: "twin" },
    real: { lane: "auto", col: 4, n: "12", t: "Run on the robot", s: "the rehearsed program, then the tree's check", who: "robot" },
    harden: { lane: "auto", col: 5, n: "13", t: "Stress test", s: "scene variants around the failure; a gate keeps the recovery", who: "suite" },
    lib: { lane: "auto", col: 6, n: "14", t: "Tree library", s: "new tree version with the recovery, who and why", who: "Studio" },
  };
  const EDGES = [
    ["skill", "cell"], ["cell", "tree"], ["tree", "exec"], ["exec", "check"], ["check", "done", "pass"],
    ["check", "rec", "fail"], ["rec", "exec", "recovered", "alt"], ["rec", "ask", "all failed"],
    ["ask", "hand", "", "alt"], ["ask", "look", "autonomous"], ["look", "synth"], ["synth", "rehearse"],
    ["rehearse", "synth", "failed: retry", "alt loop"], ["rehearse", "real", "works"], ["real", "harden", "optional", "alt"],
    ["harden", "lib"], ["lib", "done", "new version", "alt"],
  ];
  const DETAIL = {
    skill: "<p>The main policy comes from your development pipeline: a program written by hand or by a code model (for example from one human demonstration), or a learned VLA. GRAFT deploys it inside a behavior tree and never retrains it.</p>",
    cell: "<p>The pop-up after your prompt: which robot, which workstations and tasks, where the robot starts, which grip, and what to do on escalation. Failure injection stays folded away under Advanced.</p>",
    tree: "<p>The Studio composes one behavior tree from building blocks: walk to a station, run its main policy, check the result, recover, escalate. Open the <b>Behavior tree</b> tab to watch the nodes light up.</p>",
    exec: "<p>Each station runs its main policy. A policy can be a <b>program</b> (code over perception and motion primitives) or a <b>VLA</b> (a learned vision-language-action policy). Both sit behind the same node.</p>",
    check: "<p>After every step the tree checks the world through the head camera, not the simulator's truth. A trajectory monitor can raise an alarm while a policy runs.</p>",
    rec: "<p>Recoveries already in the tree: look again, plan a program in the digital twin, or a saved recovery written earlier. Only when all of them fail does the tree escalate.</p>",
    done: "<p>The job ends when the tree's own checks say every station is done.</p>",
    ask: "<p>The robot stops and asks. You can fix it by hand (logged as an intervention) or choose <b>autonomous recovery</b>: GRAFT writes a recovery, rehearses it in the twin, and only then lets the robot move.</p>",
    hand: "<p>A person fixes the scene. The run continues and the intervention is logged.</p>",
    look: "<p>The head camera measures the scene; a digital twin is built from that estimate alone (no simulator truth). This is the scene the recovery is planned in.</p>",
    synth: `<p>A frozen generator writes the recovery from the situation, the camera image and the robot API. Nothing is trained.</p>
      <div class="illus">
        <div class="card"><h4>Policy types</h4><p><b>Code</b>: a program over primitives, readable line by line.<br><b>VLA</b>: a learned policy, e.g. SmolVLA, for skills that are hard to write.</p></div>
        <div class="card"><h4>Repair methods</h4><p>Edit or retrain the <b>main policy</b>, or add a <b>recovery policy</b> to the tree. Data comes from the person (one demo) or from simulation.</p></div>
      </div><p class="hint">Today the autonomous path writes code recoveries; VLA recoveries and retraining from new data are the planned extensions.</p>`,
    rehearse: "<p>The recovery runs first in the twin while the robot waits. If the twin says it failed, the generator gets the result and tries once more; nothing failed moves the robot.</p>",
    real: "<p>The rehearsed program runs on the robot, followed by the tree's normal check.</p>",
    harden: "<p><b>Planned.</b> Before a recovery becomes permanent, a stress-test suite varies the scene around the failure (positions, physics, lighting, camera) and runs the tree on every variant; a gate keeps the recovery only if no case that passed before now fails. The same suite can stress-test any main policy before deployment.</p>",
    lib: "<p>The recovery is saved and inserted into the tree as a new version, with who wrote it, why, and the run that proved it.</p>",
  };
  const st = {};
  let sel = null;

  function renderFlow() {
    const root = $("#d-flow");
    root.innerHTML = LANES.map((l) => `<div class="lane" data-lane="${l.id}"><div class="lname">${esc(l.name)}</div>${
      Object.entries(B).filter(([, b]) => b.lane === l.id).map(([id, b]) =>
        `<div class="blk ${b.choice ? "choice" : ""}" data-b="${id}" style="grid-column:${b.col + 1}" tabindex="0" role="button" aria-label="${esc(b.t)}">
          <span class="who">${esc(b.who)}</span><div class="n">${esc(b.n)}</div><div class="t">${esc(b.t)}</div><div class="s">${esc(b.s)}</div></div>`).join("")
    }</div>`).join("") + '<svg class="edges" aria-hidden="true"></svg>';
    root.querySelectorAll(".blk").forEach((el) => {
      const pick = () => { sel = el.dataset.b; paint(); };
      el.addEventListener("click", pick);
      el.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
    });
    reset();
  }
  function edges() {
    const root = $("#d-flow"), svg = root.querySelector("svg.edges");
    if (!svg || !root.offsetWidth) return;
    const R = root.getBoundingClientRect();
    const box = (id) => { const r = root.querySelector(`[data-b="${id}"]`).getBoundingClientRect(); return { x: r.left - R.left, y: r.top - R.top, w: r.width, h: r.height }; };
    let out = '<defs><marker id="ar" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="currentColor"/></marker></defs>';
    for (const [a, b, label, kind] of EDGES) {
      const A = box(a), C = box(b);
      let d, lx, ly;
      if (Math.abs(A.y - C.y) < 5) { // same lane
        if (C.x > A.x) { d = `M${A.x + A.w},${A.y + A.h / 2} L${C.x - 2},${C.y + C.h / 2}`; lx = (A.x + A.w + C.x) / 2 - 12; ly = A.y + A.h / 2 - 6; }
        else if (!(kind || "").includes("loop")) { d = `M${A.x},${A.y + A.h / 2} L${C.x + C.w + 2},${C.y + C.h / 2}`; lx = (A.x + C.x + C.w) / 2 - 24; ly = A.y + A.h / 2 - 6; }
        else { const y = A.y + A.h + 10; d = `M${A.x + A.w / 2},${A.y + A.h} C${A.x + A.w / 2},${y + 14} ${C.x + C.w / 2},${y + 14} ${C.x + C.w / 2},${C.y + C.h + 2}`; lx = (A.x + C.x + C.w) / 2; ly = y + 22; }
      } else if (C.y > A.y) { // down
        const x1 = A.x + A.w / 2, x2 = C.x + C.w / 2, y1 = A.y + A.h, y2 = C.y - 2, m = (y1 + y2) / 2;
        d = `M${x1},${y1} C${x1},${m} ${x2},${m} ${x2},${y2}`; lx = (x1 + x2) / 2 + 6; ly = m - 3;
      } else { // up
        const x1 = A.x + A.w / 2 + 14, x2 = C.x + C.w / 2 + 14, y1 = A.y, y2 = C.y + C.h + 2, m = (y1 + y2) / 2;
        d = `M${x1},${y1} C${x1},${m} ${x2},${m} ${x2},${y2}`; lx = (x1 + x2) / 2 + 8; ly = m;
      }
      const on = ["done", "running"].includes(st[a]) && ["done", "running", "failed"].includes(st[b]);
      out += `<path d="${d}" class="${on ? "on" : ""} ${kind || ""}" style="color:var(${on ? "--accent" : "--line"})" marker-end="url(#ar)"/>`;
      if (label) out += `<text x="${lx}" y="${ly}">${esc(label)}</text>`;
    }
    svg.innerHTML = out;
  }
  function set(id, s) { st[id] = s; paint(); }
  function reset() {
    for (const id of Object.keys(B)) st[id] = "idle";
    st.skill = "done"; st.harden = "planned";
    paint();
  }
  function paint() {
    for (const el of document.querySelectorAll(".blk")) {
      const id = el.dataset.b;
      el.className = `blk ${B[id].choice ? "choice" : ""} ${st[id] || "idle"} ${sel === id ? "sel" : ""}`;
    }
    const id = sel || Object.keys(B).filter((k) => st[k] === "running").pop() || "skill";
    $("#d-detail").innerHTML = `<h3>${esc(B[id].n)} · ${esc(B[id].t)}</h3>${DETAIL[id] || ""}`;
    edges();
  }
  window.addEventListener("resize", edges);

  // ------------------------------------------------------------------ chat
  function say(html, cls, who) {
    const li = document.createElement("li");
    li.className = cls || "sys";
    li.innerHTML = (who ? `<span class="who">${esc(who)}</span>` : "") + html;
    $("#d-msgs").appendChild(li);
    li.scrollIntoView({ block: "end", behavior: "smooth" });
    return li;
  }
  function status(text, cls) { const p = $("#d-status"); p.textContent = text; p.className = "pill " + (cls || ""); }

  // ------------------------------------------------------------------ tabs and the embedded G1 studio
  const frame = $("#g1");
  let frameReady = null;
  function loadFrame() {
    if (frameReady) return frameReady;
    frameReady = new Promise((resolve) => {
      frame.addEventListener("load", async () => {
        for (let i = 0; i < 60; i++) { // wait for its first render (cell picker, job button)
          try { if (frame.contentDocument.querySelector("#btnJob") && frame.contentWindow.eval("S.ws")) break; } catch (e) {}
          await sleep(250);
        }
        let ok = false;
        try { ok = !!frame.contentDocument.querySelector("#btnRun"); } catch (e) {}
        $("#g1msg").hidden = ok;
        if (!ok) $("#g1msg").textContent = "The G1 Cell Studio is not reachable. Start it with: MUJOCO_GL=egl sims/.venv-lerobot/bin/python -m tools.g1.cell_studio --port 8800";
        resolve(ok);
      }, { once: true });
      frame.src = `/cell/?theme=${theme}&focus=${tab === "flow" ? "live" : tab}`;
    });
    return frameReady;
  }
  let tab = "flow";
  function showTab(name, auto) {
    if (auto && !follow) return;
    tab = name;
    document.querySelectorAll(".dtabs button").forEach((b) => {
      b.setAttribute("aria-selected", String(b.dataset.tab === name));
      if (b.dataset.tab === name) b.querySelector(".dot")?.remove();
    });
    $("#p-flow").hidden = name !== "flow";
    $("#p-g1").hidden = name === "flow";
    if (name === "flow") { requestAnimationFrame(edges); return; }
    loadFrame().then(() => {
      try {
        frame.contentDocument.documentElement.dataset.focus = name;
        const w = frame.contentWindow;
        setTimeout(() => { w.dispatchEvent(new Event("resize")); try { w.Blockly.svgResize(w.eval("S.ws")); } catch (e) {} }, 60);
      } catch (e) {}
    });
  }
  function ping(name) {
    if (tab === name) return;
    const b = document.querySelector(`.dtabs button[data-tab="${name}"]`);
    if (b && !b.querySelector(".dot")) b.insertAdjacentHTML("beforeend", '<span class="dot"></span>');
  }
  let follow = true;
  document.querySelectorAll(".dtabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));

  // ------------------------------------------------------------------ prompt -> cell pop-up
  function guess(text) {
    const t = text.toLowerCase();
    const found = [];
    const at = (re) => { const m = t.search(re); return m < 0 ? Infinity : m; };
    const pos = { bowl_to_plate: at(/bowl|plate/), pack_order: at(/pack|order|tray|butter|pudding/), load_drawer: at(/drawer|cookie/) };
    for (const [k, v] of Object.entries(pos).sort((a, b) => a[1] - b[1])) if (v !== Infinity) found.push(k);
    if (!found.length) found.push("bowl_to_plate");
    let odd = "";
    if (/box on (the )?plate|something on (the )?plate/.test(t)) odd = "box_on_plate";
    else if (/upside/.test(t)) odd = "upside_down";
    return { tasks: found.slice(0, 2), odd };
  }
  function fillTasks() {
    const opts = (none) => (none ? '<option value="">none</option>' : "") + Object.entries(TASKS).map(([k, v]) => `<option value="${k}">${v}</option>`).join("");
    $("#f-ws1").innerHTML = opts(false);
    $("#f-ws2").innerHTML = opts(true);
  }
  function syncOrder() {
    const pack = [$("#f-ws1").value, $("#f-ws2").value].includes("pack_order");
    const f = $("#f-order");
    f.hidden = !pack;
    f.innerHTML = '<legend>Order items</legend><span>butter</span><span>chocolate pudding</span><span class="hint">(two tray slots; change them in the G1 Cell Studio)</span>';
  }
  function openScene(text) {
    const g = guess(text);
    $("#f-ws1").value = g.tasks[0];
    $("#f-ws2").value = g.tasks[1] || "";
    $("#f-odd").value = g.odd;
    if (g.odd) $(".adv").open = true;
    syncOrder();
    $("#d-scene-why").textContent = `From your prompt: ${g.tasks.map((k) => TASKS[k]).join(" → ")}${g.odd ? `, unexpected state: ${$("#f-odd").selectedOptions[0].textContent}` : ""}. Change anything, then build the job tree.`;
    $("#d-scene").hidden = false;
    $("#f-ws1").focus();
  }
  $("#f-ws1").addEventListener("change", () => { if ($("#f-ws2").value === $("#f-ws1").value) $("#f-ws2").value = ""; syncOrder(); });
  $("#f-ws2").addEventListener("change", () => { if ($("#f-ws2").value === $("#f-ws1").value) $("#f-ws1").value = Object.keys(TASKS).find((k) => k !== $("#f-ws2").value); syncOrder(); });
  $("#f-cancel").addEventListener("click", () => { $("#d-scene").hidden = true; });
  $("#d-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const text = $("#d-prompt").value.trim();
    if (!text) return;
    say(esc(text), "user");
    $("#d-prompt").value = "";
    loadFrame();
    openScene(text);
  });
  $("#d-prompt").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#d-form").requestSubmit(); }
  });

  // ------------------------------------------------------------------ apply the settings to the G1 studio and run
  async function setCtl(D, sel, value) {
    const el = D.querySelector(sel);
    if (!el) return;
    if (el.type === "checkbox") el.checked = !!value; else el.value = value;
    el.dispatchEvent(new Event("input", { bubbles: true }));
    el.dispatchEvent(new Event("change", { bubbles: true }));
    await sleep(120);
  }
  async function applyAndRun(cfg) {
    const ok = await loadFrame();
    if (!ok) { say("The G1 Cell Studio is not running, so nothing was started.", "fail", "Studio"); return; }
    const D = frame.contentDocument, W = frame.contentWindow;
    W.confirm = () => true; // "replace the current tree?" -- the pop-up already asked
    const cell = [cfg.ws1, cfg.ws2].filter(Boolean);
    D.querySelector(`#cellPick [data-n="${cell.length}"]`)?.click();
    await sleep(250);
    for (let i = 0; i < cell.length; i++) await setCtl(D, `#cellPick [data-ws="${i}"]`, cell[i]);
    await setCtl(D, "#seed", cfg.seed);
    await setCtl(D, "#start", cfg.start);
    await setCtl(D, "#grip", cfg.grip);
    await setCtl(D, "#escalation", cfg.esc);
    await setCtl(D, "#pace", cfg.pace);
    await setCtl(D, "#hd", cfg.hd);
    await setCtl(D, "#treeName", cfg.tree);
    await setCtl(D, "#oddState", cfg.odd);
    // build the job tree with the page's own function and check that it is loaded before running
    let built = false;
    for (let k = 0; k < 3 && !built; k++) {
      try { await W.buildJobTree(); } catch (e) { /* retried below */ }
      await sleep(400);
      try { built = W.workspaceSpec().name === "job"; } catch (e) { built = false; }
    }
    if (!built) { say("The job tree could not be built in the G1 Cell Studio, so nothing was started.", "fail", "Studio"); return; }
    set("tree", "done");
    say(`Job tree: ${cell.map((k, i) => `workstation ${i + 1} · ${TASKS[k]}`).join(" → ")}, then back to the dock. Every node is a building block from the library.`, "sys", "Studio");
    ping("bt");
    D.querySelector("#btnRun")?.click();
    await sleep(1200);
    const ban = D.querySelector("#banner");
    if (ban && !ban.hidden && /cannot|error|progress/i.test(ban.textContent)) say(esc(ban.textContent), "fail", "G1 cell");
  }
  $("#d-scene-form").addEventListener("submit", (e) => {
    e.preventDefault();
    $("#d-scene").hidden = true;
    reset();
    set("cell", "done");
    const cfg = {
      ws1: $("#f-ws1").value, ws2: $("#f-ws2").value, seed: Number($("#f-seed").value || 1000), start: $("#f-start").value,
      grip: $("#f-grip").value, esc: $("#f-esc").value, odd: $("#f-odd").value, pace: $("#f-pace").value, tree: $("#f-tree").value || "deploy_cell", hd: $("#f-hd").checked,
    };
    say(`Cell: G1 with ${cfg.ws2 ? "two workstations" : "one workstation"}, seed ${cfg.seed}, starts at ${cfg.start === "dock" ? "the dock" : "workstation 1"}, grip ${cfg.grip === "wall_normal" ? "D" : "production"}${cfg.odd ? `, unexpected state: ${esc($("#f-odd").selectedOptions[0].textContent)}` : ""}.`, "sys", "Studio");
    applyAndRun(cfg);
  });

  // ------------------------------------------------------------------ events from the G1 studio -> flow, chat, tabs
  let run = null, escalated = false, generated = false, rehearsals = 0;
  function onEvent(e) {
    const k = e.kind;
    if (["check", "condition"].includes(k) && st.check !== "failed") set("check", "running");
    if (["precondition_failed", "monitor_alarm", "perception_failed"].includes(k) && !escalated) {
      set("check", "failed"); set("rec", "running");
      say(`${k === "monitor_alarm" ? "Monitor alarm" : "Check failed"}${e.node ? ` in <b>${esc(e.node)}</b>` : ""}${e.message || e.reason ? `: ${esc(e.message || e.reason)}` : ""}. Trying the recoveries in the tree.`, "warn", "Tree");
    }
    if (k === "disturbance") say(`Disturbance: ${esc(e.etype || "")}`, "warn", "Robot");
    if (k === "twin" && escalated) { set("ask", "done"); set("look", "running"); ping("rehearse"); }
    if (k === "escalate") {
      escalated = true;
      set("rec", "failed"); set("ask", "running");
      ping("live");
    }
    // autonomous recovery as attempts, like the repair loop of the development phase:
    // write -> rehearse in the twin -> (failed: the twin's result goes back to the writer) -> repair
    if (k === "recovery_writing") {
      set("look", "done"); set("synth", "running");
      const n = e.attempt || 1;
      if (n === 1) say(`<b>Attempt 1</b> · writing a recovery from the camera image, the twin's estimate and the robot API (${esc(e.model || "generator")})…`, "sys", "Generator");
      else say(`<b>Attempt ${n}</b> · <b>repair</b>: the generator gets its last program and the twin's result, and writes a new one…`, "warn", "Generator");
    }
    if (k === "generated_code") {
      const n = e.attempt || 1;
      const plan = (e.plan || "").split("\n").map((l) => l.replace(/\*\*/g, "").trim()).filter((l) => l && !/^plan:?$/i.test(l));
      const li = say(`<b>Attempt ${n}</b> · program written${e.cached ? " (cached reply)" : ""}${e.usd ? ` · $${Number(e.usd).toFixed(3)}` : ""}${e.tokens ? ` · ${Number(e.tokens).toLocaleString()} tokens` : ""}
        ${plan.length ? `<ol class="plan">${plan.map((l) => `<li>${esc(l.replace(/^\d+\.\s*/, ""))}</li>`).join("")}</ol>` : ""}
        ${e.file ? `<details class="code"><summary>${esc(e.file)}</summary><pre>loading…</pre></details>` : `<div class="hint">${esc(e.error || "no program")}</div>`}`, "sys", "Generator");
      if (e.file && run) fetch(`/runs/${encodeURIComponent(run)}/${e.file}`).then((r) => r.ok ? r.text() : "").then((t) => {
        const pre = li.querySelector("pre"); if (pre) pre.textContent = t || "(not available)";
        if (follow || n > 1) li.querySelector("details").open = true;
      });
      shownCode.add(e.file);
    }
    if (k === "program_rejected") say(`<b>Attempt ${esc(e.attempt || "")}</b> · rejected before it ran (static check): ${esc((e.errors || [e.reason || e.error]).join("; "))}. The errors go back to the generator.`, "fail", "Studio");
    if (k === "twin_rehearsal") {
      rehearsals += 1;
      if (escalated) {
        set("synth", "done");
        set("rehearse", e.success ? "done" : "failed");
        if (!e.success) set("synth", "running");
      } else set("rec", "running");
      showTab("rehearse", true); ping("rehearse");
      const d = e.bowl_to_plate_xy_m != null ? `bowl ${(e.bowl_to_plate_xy_m * 100).toFixed(1)} cm from the plate centre` : "";
      if (e.generated) {
        const facts = [d, e.plate_clear === false ? "plate not clear" : e.plate_clear ? "plate clear" : "", e.upright === false ? "bowl not upright" : "", e.program_error ? `program error: ${e.program_error}` : ""].filter(Boolean);
        const notes = (e.notes || []).slice(0, 3);
        say(`<b>Attempt ${esc(e.attempt || rehearsals)}</b> · rehearsal in the digital twin: <b>${e.success ? "works" : "failed"}</b>${facts.length ? ` (${esc(facts.join(", "))})` : ""}.
          ${notes.length ? `<ul class="notes">${notes.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}
          ${e.success ? "Running it on the robot." : (e.attempt || 1) < 2 ? "The robot did not move; the twin's result goes back to the generator." : "The robot did not move."}`, e.success ? "ok" : "fail", "Twin");
      } else {
        say(`Rehearsal in the digital twin (tree recovery): ${e.success ? "works" : "failed"}${d ? ` (${d})` : ""}. ${e.success ? "Running it on the robot." : "The robot did not move."}`, e.success ? "ok" : "fail", "Twin");
      }
    }
    if (k === "recovery_declined") say(`<b>Attempt ${esc(e.attempt || "")}</b> · the generator declined to move the robot: ${esc((e.notes || []).join("; "))}`, "warn", "Generator");
    if (k === "escalation_generate") {
      if (e.ok) { set("rehearse", "done"); set("real", "running"); showTab("live", true); }
      else { set("synth", "failed"); say("No recovery passed the twin rehearsal, so the robot stays put.", "fail", "Generator"); }
      if (e.recovery) fetchCode(null, e.recovery);
    }
    if (k === "generated_run") set("real", "running");
    if (k === "human_intervention") set("hand", "done");
    if (k === "recovery_saved" || k === "tree_updated") {
      set("lib", "done");
      if (k === "tree_updated") {
        update = { tree: e.tree, version: e.version, recovery: e.recovery };
        say(`Tree <b>${esc(e.tree)}</b> is now v${esc(e.version)} with the recovery <b>${esc(e.recovery)}</b>.`, "ok", "Tree library");
      }
    }
  }
  async function fetchCode(file, rid) {
    if (!run) return;
    for (const name of file ? [file] : ["recovery_01.py", "recovery_02.py"]) {
      try {
        const r = await fetch(`/runs/${encodeURIComponent(run)}/${name}`);
        if (!r.ok) continue;
        const code = await r.text();
        if (shownCode.has(name)) return;
        shownCode.add(name);
        say(`Recovery program${rid ? ` <b>${esc(rid)}</b>` : ""} (${esc(name)}):<pre>${esc(code)}</pre>`, "sys", "Generator");
        return;
      } catch (e) { /* not written yet */ }
    }
  }
  const shownCode = new Set();
  function onAsk(a) {
    const li = say(`<b>The robot needs help.</b> ${esc(a.question)}<div class="acts">
      <button class="primary" data-a="generate">Autonomous recovery</button>
      <button class="ghost" data-a="placed">I fixed it by hand</button>
      <button class="ghost" data-a="give_up">I can't help</button></div>`, "warn", "Robot");
    li.querySelectorAll("[data-a]").forEach((b) => b.addEventListener("click", async () => {
      li.querySelectorAll("button").forEach((x) => { x.disabled = true; });
      await fetch("/api/answer", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ answer: b.dataset.a }) });
      say(esc(b.textContent), "user");
      if (b.dataset.a === "generate") { generated = true; set("ask", "done"); set("look", "running"); }
      if (b.dataset.a === "placed") { set("ask", "done"); set("hand", "done"); }
    }));
  }
  function onEnd(m) {
    const ok = m.status === "SUCCESS";
    status(ok ? "done" : (m.status || "ended").toLowerCase(), ok ? "done" : "failed");
    if (ok) {
      set("done", "done");
      if (st.real === "running") set("real", "done");
      if (st.exec === "running") set("exec", "done");
      if (st.check === "running") set("check", "done");
      if (st.rec === "running") set("rec", "done");
    } else {
      for (const id of Object.keys(st)) if (st[id] === "running") set(id, "failed");
    }
    say(`Run ${esc(m.run || run || "")}: <b>${esc(m.status)}</b>${m.robot_seconds ? ` after ${esc(m.robot_seconds)} s robot time` : ""}.`, ok ? "ok" : "fail", "Robot");
    if (update) newTreeCard();
    if (ok && generated) {
      const li = say(`The new recovery worked on the robot. Stress-test it before it stays in the tree?<div class="acts">
        <button class="primary" data-h="yes">Stress test</button><button class="ghost" data-h="no">Skip for now</button></div>`, "sys", "Studio");
      li.querySelectorAll("[data-h]").forEach((b) => b.addEventListener("click", () => {
        li.querySelectorAll("button").forEach((x) => { x.disabled = true; });
        say(esc(b.textContent), "user");
        if (b.dataset.h === "yes") say("The stress-test suite (scene variants around this failure, a gate on every case so far) is planned and not built yet.", "warn", "Studio");
        else set("harden", "skipped");
      }));
    }
  }
  // ------------------------------------------------------------------ after an autonomous recovery: the new tree, or place it by hand
  let update = null; // {tree, version, recovery} from the tree_updated event
  function newTreeCard() {
    const u = update;
    const li = say(`Autonomous recovery wrote a new behavior tree: <b>${esc(u.tree)} v${esc(u.version)}</b>, with the recovery
      <b>${esc(u.recovery)}</b> before the escalation. You can also place a saved recovery yourself, by drag and drop.
      <div class="acts"><button class="primary" data-n="show">Show the new tree</button>
      <button class="ghost" data-n="drop">Place it by hand</button></div>`, "ok", "Tree library");
    li.querySelector('[data-n="show"]').addEventListener("click", () => showNewTree(u));
    li.querySelector('[data-n="drop"]').addEventListener("click", () => placeByHand(u));
    if (follow) setTimeout(() => showNewTree(u), 1500);
  }
  function g1() { const W = frame.contentWindow; return { W, S: W.eval("S"), B: W.Blockly }; }
  function savedBlock(S, rid) {
    return S.ws.getAllBlocks(false).filter((b) => b.toString().includes(rid))
      .sort((a, b) => a.getRelativeToSurfaceXY().y - b.getRelativeToSurfaceXY().y)[0];
  }
  async function showNewTree(u) {
    showTab("bt");
    await loadFrame();
    await sleep(300);
    const { W, S } = g1();
    await W.loadLibTree(u.tree, u.version);
    await sleep(500);
    const b = savedBlock(S, u.recovery);
    if (b) { S.ws.centerOnBlock(b.id); b.select(); }
    say(`Loaded <b>${esc(u.tree)} v${esc(u.version)}</b> in the Behavior tree tab. The selected block is the new recovery.`, "sys", "Studio");
  }
  function findSaved(n, rid) {
    if (!n) return null;
    if (n.type === "skill" && ((n.skill || "").includes(rid) || (n.name || "").includes(rid))) return n;
    for (const c of n.children || []) { const f = findSaved(c, rid); if (f) return f; }
    return null;
  }
  async function placeByHand(u) {
    showTab("bt");
    await loadFrame();
    const { W, S, B } = g1();
    const r = await (await fetch(`/api/tree_library?name=${encodeURIComponent(u.tree)}&version=${u.version}`)).json();
    const node = findSaved(r.spec, u.recovery);
    if (!node || u.version < 2) { say("The recovery block was not found in the new tree.", "warn", "Studio"); return; }
    await W.loadLibTree(u.tree, u.version - 1); // the tree before the recovery
    await sleep(600);
    // the palette gets a "Saved recoveries" category holding this recovery
    const tb = W.toolboxJson();
    tb.contents.splice(5, 0, { kind: "category", name: "Saved recoveries", colour: "#0e8fb3",
      contents: [{ kind: "label", text: "Written by autonomous recovery" }, { kind: "block", ...W.nodeToState(node, false) }] });
    S.ws.updateToolbox(tb);
    const box = S.ws.getToolbox();
    const item = box.getToolboxItems().find((i) => i.getName && i.getName() === "Saved recoveries");
    if (item) box.setSelectedItem(item);
    say(`Tree v${esc(u.version - 1)}, before the recovery. The palette now has <b>Saved recoveries</b>; drag <b>${esc(u.recovery)}</b> into the branch of the main policy.`, "sys", "Studio");
    await sleep(1800);
    const esc_ = S.ws.getAllBlocks(false).filter((b) => /escalat/i.test(b.toString()))
      .sort((a, b) => a.getRelativeToSurfaceXY().y - b.getRelativeToSurfaceXY().y)[0];
    if (!esc_ || !esc_.previousConnection || !esc_.previousConnection.targetConnection) return;
    S.ws.centerOnBlock(esc_.id);
    await sleep(500);
    box.clearSelection();
    const view = S.ws.getMetricsManager().getViewMetrics(true);
    const nb = B.serialization.blocks.append(W.nodeToState(node, false), S.ws);
    const from = { x: view.left + 30, y: view.top + view.height * 0.25 };
    const to = esc_.getRelativeToSurfaceXY();
    nb.moveTo(new B.utils.Coordinate(from.x, from.y));
    nb.select();
    nb.bringToFront && nb.bringToFront();
    const N = 40;
    for (let i = 1; i <= N; i++) { // a visible drag from the palette edge to the drop point
      const u2 = i / N, e2 = u2 < 0.5 ? 2 * u2 * u2 : 1 - Math.pow(-2 * u2 + 2, 2) / 2;
      nb.moveTo(new B.utils.Coordinate(from.x + (to.x - from.x) * e2, from.y + (to.y - 18 - from.y) * e2));
      await sleep(30);
    }
    esc_.previousConnection.targetConnection.connect(nb.previousConnection);
    nb.select();
    say(`Dropped <b>${esc(u.recovery)}</b> before the escalation of the main policy. Save or run this tree from the G1 Cell Studio; the gate decides whether it stays.`, "ok", "Studio");
  }

  function connect() {
    const es = new EventSource("/api/events");
    es.onmessage = (ev) => handle(JSON.parse(ev.data));
    es.onerror = () => { if (!run) status("G1 offline?"); };
  }
  function handle(m) {
      if (m.type === "run_start") {
        run = m.run; escalated = false; generated = false; rehearsals = 0; shownCode.clear();
        if (st.cell !== "done") { reset(); set("cell", "done"); set("tree", "done"); }
        set("exec", "running");
        status("running", "running");
        say(`Running on the robot: <span class="mono">${esc(m.run)}</span>`, "sys", "Robot");
        showTab("live", true); ping("live");
      } else if (m.type === "event") onEvent(m);
      else if (m.type === "ask") onAsk(m);
      else if (m.type === "run_end") onEnd(m);
      else if (m.type === "run_error") { status("error", "failed"); say(`Run failed: ${esc(m.error)}`, "fail", "Robot"); }
  }

  window.graftStudio = { showNewTree, placeByHand, handle };
  window.antsDeploy = window.graftStudio; // older film recorders use this name // handle: replay logged events (tests) // also used by the film recorder
  fillTasks();
  renderFlow();
  say("Deploy a main policy to a robot cell. Describe the job; I'll open the cell settings, build the behavior tree and run it. If something fails that the tree cannot fix, you decide: fix it by hand or let GRAFT write and test a recovery on its own.", "sys", "Studio");
  usage(); setInterval(usage, 15000);
  connect();
  const q = new URLSearchParams(location.search);
  if (q.get("tab")) showTab(q.get("tab"));
  if (q.get("follow") === "0") follow = false;
})();
