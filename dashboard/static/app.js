// Stage dashboard. Renders server snapshots; holds no inference logic.
// Token text comes from the model, so it is only ever set via textContent.
"use strict";

const SVG = "http://www.w3.org/2000/svg";
const SLOTS = 8;
const fmt = (x, digits = 1) =>
  x == null || !isFinite(x) ? "—" : x.toLocaleString("es-AR", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const pct = (x) => (x == null ? "—" : `${Math.round(x * 100)} %`);
const clock = (t) => new Date(t * 1000).toLocaleTimeString("es-AR", { hour12: false });
const $ = (id) => document.getElementById(id);
const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;
const layerText = ([a, b]) => (b - a === 1 ? `capa ${a}` : `capas ${a}–${b - 1}`);

// Color follows the Mac, never its rank: a node keeps its slot for the session.
const colorSlots = new Map([["coordinator", 1], ["stage1", 2], ["stage2", 3], ["drafter", 4]]);
function colorOf(id) {
  if (!colorSlots.has(id)) colorSlots.set(id, Math.min(colorSlots.size + 1, SLOTS));
  return `var(--series-${colorSlots.get(id)})`;
}

const ROLE = { coordinator: "coordina y verifica", target: "72B", drafter: "propone tokens", standby: "de reserva" };
const STATUS = { up: "En línea", joining: "Cargando", down: "Fuera", draining: "En pausa", suspect: "Sin señal" };
const SOURCE = { live: ["En vivo", "live"], replay: ["Repetición", "replay"], demo: ["Simulado", "demo"] };
const MODE = { serial: "en serie", one: "una rama", branches: "ramas", adaptive: "ramas adaptativas" };

function el(tag, attrs = {}, text) {
  const node = tag.startsWith("svg:") ? document.createElementNS(SVG, tag.slice(4)) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text != null) node.textContent = text;
  return node;
}

function size(container) {
  const r = container.getBoundingClientRect();
  return [Math.max(200, r.width), Math.max(88, r.height)];
}

// ---------- header and KPIs ----------

function renderHeader(s) {
  const [label, cls] = SOURCE[s.source] || [s.source, ""];
  // Silence is only alarming in the middle of an answer. Between prompts
  // the cluster is idle on purpose.
  const stale = s.source === "live" && requestStale(s);
  const blocked = s.source === "live" && (!s.coverage.total || s.coverage.holes.length || s.coverage.loading);
  const badge = $("source");
  badge.className = `badge ${cls}${stale || blocked ? " stale" : ""}`;
  badge.textContent = blocked ? (s.coverage.holes.length ? "Modelo no disponible" : "Esperando al modelo")
    : stale ? `Sin datos hace ${Math.round(s.now - s.last_event_t)} s`
    : s.ended && s.source !== "live" ? `${label} · terminó` : label;
  if (s.invalid) badge.title = `${s.invalid} líneas inválidas ignoradas`;
  if (blocked || stale || s.ended) return badge.textContent;
}

// ---------- tok/s over time ----------

function showReading(phase, label, value = "", unit = "") {
  $("reading").dataset.phase = phase;
  if ($("phase").textContent !== label) $("phase").textContent = label;
  $("measurement").hidden = !value;
  $("rate").textContent = value;
  $("unit").textContent = unit;
}

function renderReading(s, room, warning) {
  if (warning) return showReading("waiting", warning);
  const req = s.request;
  if (req && !req.done) {
    if (req.tokens === 0) {
      const label = req.mode === "batch" ? "Procesando preguntas" : "Procesando la pregunta";
      return showReading("preparing", label, fmt(Math.max(0, s.now - req.started), 1), "s");
    }
    return showReading("running", "Generando", s.rate > 0 ? fmt(s.rate, 2) : "", "tok/s");
  }
  // The room may announce a new turn before its first telemetry event.
  if (room?.running_count > 0) return showReading("preparing", "Consulta en curso");
  const receipt = req && s.receipts?.find(r => r.id === req.id);
  if (receipt && s.now - receipt.ended < 7) {
    if (!receipt.tokens) return showReading("waiting", "Sin respuesta");
    const label = req.mode === "batch" ? "Lote completado" : "Respuesta completada";
    return showReading("done", label, fmt(receipt.ended - receipt.started, 1), "s");
  }
  if (room?.waiting > 0) return showReading("waiting", "Consultas en cola");
  showReading("ready", "Listo para recibir consultas");
}

let chartHover = null;
function renderChart(s) {
  const box = $("chart");
  const [w, h] = size(box);
  const m = { l: 44, r: 16, t: 12, b: 26 };
  const pts = s.series;
  const t0 = pts[0][0], t1 = pts[pts.length - 1][0];
  const ymax = Math.max(1, ...pts.map((p) => p[1])) * 1.15;
  const x = (t) => m.l + ((t - t0) / (t1 - t0)) * (w - m.l - m.r);
  const y = (v) => h - m.b - (v / ymax) * (h - m.t - m.b);
  const svg = el("svg:svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Tokens por segundo en el tiempo" });

  // About four gridlines at a round step: 1, 2, 5, 10, 20, 50...
  const raw = ymax / 3, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((f) => f * mag).find((v) => v >= raw);
  for (let v = 0; v <= ymax; v += step) {
    svg.append(el("svg:line", { x1: m.l, x2: w - m.r, y1: y(v), y2: y(v), stroke: v ? "var(--grid)" : "var(--axis)", "stroke-width": 1 }));
    svg.append(el("svg:text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end", class: "axis-text" }, fmt(v, step<1 ? 1 : 0)));
  }
  for (let ago = 90; ago >= 0; ago -= 30) {
    svg.append(el("svg:text", { x: x(t1 - ago), y: h - 6, "text-anchor": ago ? "middle" : "end", class: "axis-text" }, ago ? `−${ago} s` : "ahora"));
  }
  const line = pts.map((p, i) => `${i ? "L" : "M"}${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join("");
  svg.append(el("svg:path", { d: `${line}L${x(t1)},${y(0)}L${x(t0)},${y(0)}Z`, fill: "var(--series-1)", opacity: 0.14 }));
  svg.append(el("svg:path", { d: line, fill: "none", stroke: "var(--series-1)", "stroke-width": 2, "stroke-linejoin": "round" }));
  const last = pts[pts.length - 1];
  svg.append(el("svg:circle", { cx: x(last[0]), cy: y(last[1]), r: 5, fill: "var(--series-1)", stroke: "var(--surface-1)", "stroke-width": 2 }));

  if (chartHover != null) {
    const i = Math.max(0, Math.min(pts.length - 1, Math.round(((chartHover - m.l) / (w - m.l - m.r)) * (pts.length - 1))));
    const p = pts[i];
    svg.append(el("svg:line", { x1: x(p[0]), x2: x(p[0]), y1: m.t, y2: h - m.b, stroke: "var(--axis)" }));
    svg.append(el("svg:circle", { cx: x(p[0]), cy: y(p[1]), r: 4, fill: "var(--series-1)", stroke: "var(--surface-1)", "stroke-width": 2 }));
    const tip = el("div", { class: "tooltip" }, `${fmt(p[1], 2)} tok/s · ${clock(p[0])}`);
    tip.style.left = `${Math.min(x(p[0]) + 10, w - 150)}px`;
    tip.style.top = `${m.t}px`;
    box.replaceChildren(svg, tip);
  } else {
    box.replaceChildren(svg);
  }
}
$("chart").addEventListener("mousemove", (e) => { chartHover = e.offsetX; if (latest) renderChart(latest); });
$("chart").addEventListener("mouseleave", () => { chartHover = null; if (latest) renderChart(latest); });

// Physical slots in .cluster/hosts. A replacement worker can change stages.
const people = [
  ["Polo", "Data Scientist", "M2 Pro"],
  ["Juli", "Business Analyst", "M5"],
  ["Chiara", "Sales", "M4 Pro"],
  ["Mastro", "HR", "M4 Pro"]
];
const slots = { coordinator: 0, drafter: 1, stage1: 2, stage2: 3 };
function profile(n) {
  if (clusterId) {
    if (latest?.source==="demo") return {slot:slots[n.id],name:"Mac "+(slots[n.id]+1), job:ROLE[n.role], chip:n.label.split(" · ")[0]};
    return {name:n.label, job:ROLE[n.role], chip:""};
  }
  const slot = n.label.startsWith("M5") ? 1 : n.label.startsWith("M4 Pro 1") ? 2
    : n.label.startsWith("M4 Pro 2") ? 3 : slots[n.id];
  const [name, job, chip] = people[slot] || [n.label, ROLE[n.role], ""];
  return { slot, name, job, chip };
}

// Each pane is one transformer layer. The small draft model is a separate
// source of candidate tokens, never part of the 72B pipeline.
function diagram(n, next) {
  const draft = n.role === "drafter";
  const count = draft ? 3 : n.layers ? n.layers[1] - n.layers[0] : 0;
  const group = el("span", { class: "diagram" });
  const svg = el("svg:svg", { viewBox: "0 0 320 114", role: "img",
    "aria-label": draft ? "Modelo auxiliar que propone tokens" : layerText(n.layers) });
  const span = draft ? 44 : Math.min(228, (count - 1) * 8.5);
  const start = 160 - span/2;
  const defs = el("svg:defs");
  const gradient = el("svg:linearGradient", {id: "glass-" + n.id, x1: 0, y1: 0, x2: 1, y2: 1});
  for (const [offset, opacity] of [[0, .66], [.46, .14], [1, .42]]) {
    gradient.append(el("svg:stop", {offset, "stop-color": "currentColor", "stop-opacity": opacity}));
  }
  defs.append(gradient);
  svg.append(defs);
  for (let i=0; i<count; i++) {
    const x = start + span*i/Math.max(1, count-1);
    const pane = el("svg:g", {transform: `translate(${x} 57) skewY(-27)`});
    const rect = {x:-25, y:-35, width:50, height:70, rx:5};
    pane.append(el("svg:rect", {...rect, fill:"#0c1422", opacity:.72}),
      el("svg:rect", {...rect, fill:`url(#glass-${n.id})`, stroke:"currentColor", "stroke-width":1.55}));
    if (draft || i === count-1) {
      for (let j=0; j<3; j++) for (let k=0; k<5; k++) {
        pane.append(el("svg:circle", {cx:12*(j-1), cy:12*(k-2), r:1.6, fill:"currentColor", opacity:.8}));
      }
    }
    svg.append(pane);
  }
  group.append(svg);
  if (next) {
    const wire = el("span", {class:"wire", title:"Estados ocultos entre etapas"});
    wire.append(el("i"));
    group.append(wire);
  }
  return group;
}

// In four-stage mode the gateway keeps role=target on the M5. Its label
// drops the suffix when the auxiliary process leaves but its layers stay up.
function sharedDraft(n) {
  return n.role === "target" && n.label.includes(" + drafter ");
}

// Tensor payloads from the pinned MLX Qwen2.5 4-bit safetensors headers.
// The first stage also holds embeddings, final norm and output projection.
// Recompute for each placement. These are weights, not process footprints.
const QWEN72 = { layers: 80, bytesPerLayer: 493735936, firstStageExtra: 1401438208 };
const DRAFT_15_BYTES = 868547584;
function shardBytes([start, end]) {
  return (end - start) * QWEN72.bytesPerLayer + (start === 0 ? QWEN72.firstStageExtra : 0);
}
const weightSize = bytes => fmt(bytes / 2**30, 2) + " GB";

const isQwen = (name, layers) => layers === 80 && (!name || /qwen(?:2[.]5)?[-_ ]?72/i.test(name));

// BEGIN ROOM RANKING
function rankingRows(data) {
  if (!Array.isArray(data?.ranking)) return [];
  const count = n => Number.isSafeInteger(n) && n >= 0 ? n : 0;
  return data.ranking.filter(row=>typeof row?.name==="string" && row.name.trim())
    .map(row=>({name:row.name,tokens:count(row.tokens),answers:count(row.answers),
      active:!!row.active,queued:!!row.queued}))
    .sort((a,b)=>b.tokens-a.tokens);
}
function layerCount(node) {
  if (!Array.isArray(node?.layers) || node.layers.length!==2) return null;
  const [a,b]=node.layers;
  return Number.isSafeInteger(a) && Number.isSafeInteger(b) && a>=0 && a<b ? b-a : null;
}
// END ROOM RANKING

const machineDialog=$("machine-dialog");
let machineState, selectedMachine=null;
function deviceName({name,slot}) {
  return !clusterId && slot!=null ? "Mac de "+name : name;
}

function machineHeading(person, node, capacity) {
  const heading=el("span",{class:"machine-heading"});
  const laptop=el("span",{class:"macbook","aria-hidden":"true"});
  const screen=el("span",{class:"macbook-screen"});
  if (/^M\d+(?: (?:Pro|Max|Ultra))?$/i.test(person.chip)) screen.append(el("span",{},person.chip));
  if (capacity) {
    laptop.title = capacity + " de RAM instalada";
    screen.append(el("span",{class:"macbook-ram"},capacity));
  }
  laptop.append(screen,el("i",{class:node.status==="up"?"on":"off"}));
  const owner=el("span",{class:"machine-person"});
  const label=el("span",{class:"machine-name"});
  label.append(el("span",{},deviceName(person)),el("span",{class:"open-indicator","aria-hidden":"true"},"›"));
  owner.append(label,el("span",{class:"machine-job"},person.job || ROLE[node.role]));
  heading.append(laptop,owner);
  return heading;
}

function machine(n, next, knownModel, capacity) {
  const draft=n.role==="drafter", person=profile(n);
  const count=layerCount(n);
  const caption=draft ? "Modelo auxiliar" : count ? plural(count,"capa","capas") : "Sin capas";
  const card=el("article",{class:"machine "+n.status+(draft?" draft":"")});
  card.style.setProperty("--accent", colorOf(n.id));
  const button=el("button",{type:"button",class:"machine-button","aria-haspopup":"dialog",
    "aria-controls":"machine-dialog"});
  const graphic=diagram(n,next);
  const bytes=draft ? (/1[.,]5B/i.test(n.label) ? DRAFT_15_BYTES : null) :
    knownModel && count ? shardBytes(n.layers) : null;
  const weight=bytes ? weightSize(bytes) : "—";
  graphic.setAttribute("aria-hidden","true");
  const status=el("span",{class:"layer-count"},caption);
  if (n.status!=="up") status.append(el("span",{class:"warning"}," · "+STATUS[n.status]));
  button.append(machineHeading(person,n,capacity),graphic,status);
  if (bytes) button.append(el("span",{class:"machine-weight",title:"Tamaño de los pesos asignados a este equipo"},weight));
  button.setAttribute("aria-label",[deviceName(person),person.chip,capacity && capacity+" de RAM",person.job,STATUS[n.status],caption,
    bytes?weight:"","Ver detalles"].filter(Boolean).join(" · "));
  button.onclick=()=>{
    selectedMachine=n.id;
    refreshMachineDialog();
    if (selectedMachine!==null) machineDialog.showModal();
  };
  card.append(button);
  return card;
}
function refreshMachineDialog() {
  if (selectedMachine===null || !machineState) return;
  const {nodes,cpu,ram,knownModel}=machineState;
  const index=nodes.findIndex(n=>n.id===selectedMachine);
  if (index===-1) {
    selectedMachine=null;
    if (machineDialog.open) machineDialog.close();
    return;
  }
  const n=nodes[index];
  const person=profile(n), {chip,slot}=person;
  const draft=n.role==="drafter", shared=sharedDraft(n);
  const live=online && n.status==="up";
  const allocation=layerCount(n);
  const accent=colorOf(n.id);
  const key=JSON.stringify([n,index,knownModel,live]);
  if (machineDialog.dataset.machine!==key) {
    machineDialog.dataset.machine=key;
    machineDialog.style.setProperty("--accent",accent);
    $("machine-title").textContent=deviceName(person);
    const state=el("span",{class:live?"online-label":"warning"},online?STATUS[n.status]:"Sin señal");
    const role=draft ? "Modelo auxiliar" : n.role==="coordinator" ? "Coordinadora" : "Etapa "+(index+1);
    $("machine-meta").replaceChildren(state,document.createTextNode(" · "+[chip,role].filter(Boolean).join(" · ")));
    const pieces=[];
    if (allocation) {
      pieces.push("Capas "+n.layers[0]+"–"+(n.layers[1]-1));
      if (knownModel) pieces.push(weightSize(shardBytes(n.layers))+" de pesos");
    }
    const assistant=/1[.,]5B/i.test(n.label) ? "Drafter 1.5B · "+weightSize(DRAFT_15_BYTES) : "Modelo auxiliar";
    if (draft) pieces.push(assistant);
    $("machine-part").textContent=pieces.join(" · ");
    if (shared) $("machine-part").append(el("span",{},assistant));
    const description=draft ? "Propone los próximos tokens para que el modelo principal los verifique." :
      (n.role==="coordinator" ? "Coordina el procesamiento y verifica los tokens." :
      "Procesa "+plural(allocation,"capa","capas")+" del modelo.");
    $("machine-role").textContent=description+(shared?" También propone los próximos tokens con el modelo auxiliar.":"");
  }
  usage($("machine-usage"),live?cpu?.[slot]:null,live?ram?.[slot]:null);
}
$("machine-close").onclick=()=>machineDialog.close();
machineDialog.addEventListener("close",()=>{ selectedMachine=null; });
machineDialog.addEventListener("click",event=>{
  if (event.target!==machineDialog) return;
  const box=machineDialog.getBoundingClientRect();
  if (event.clientX<box.left || event.clientX>box.right || event.clientY<box.top || event.clientY>box.bottom) machineDialog.close();
});

function cpuPercent(value) {
  if (value > 0 && value < .1) return "<0,1%";
  if (value > 99.9 && value < 100) return ">99,9%";
  return value.toLocaleString("es-AR", {maximumFractionDigits:1}) + "%";
}

function gb(value) {
  if (value == null) return "—";
  if (value > 0 && value < .1) return "<0,1 GB";
  return value.toLocaleString("es-AR", {maximumFractionDigits:1}) + " GB";
}

// RAM footprints may include compressed or swapped pages. Show each against
// installed memory independently, never stack or subtract them to infer free RAM.
function usage(box, cpu, ram) {
  const key = JSON.stringify([cpu, ram]);
  if (key === box.dataset.sample) return;
  box.dataset.sample = key;
  if (!cpu && !ram) {
    box.replaceChildren(el("span", {class:"unavailable"}, "Sin medición de RAM y CPU"));
    return;
  }
  if (!box.querySelector("table")) {
    const table = el("table", {"aria-label":"Recursos estimados"});
    const head = table.createTHead().insertRow();
    head.append(el("td"), el("th", {scope:"col", class:"capacity"}), el("th", {scope:"col"}, "CPU"));
    const body = table.createTBody();
    for (const [name, label] of [["apps","Usuario"], ["model","Inferencia"], ["available","Disponible"]]) {
      const row = body.insertRow();
      row.className = name;
      row.append(el("th", {scope:"row"}, label));
      for (const metric of ["ram","cpu"]) {
        const cell = row.insertCell();
        cell.className = metric;
        cell.append(el("span"));
        if (name !== "available") {
          const track = el("div",{class:"track", "aria-hidden":"true"});
          track.append(el("i"));
          cell.append(track);
        }
      }
    }
    box.replaceChildren(table);
  }
  const capacity = box.querySelector(".capacity");
  capacity.textContent = "RAM";
  if (ram) capacity.append(el("span",{class:"separator"}, " · "), el("span",{},gb(ram.total)));
  function paint(selector, value, total, text) {
    const cell = box.querySelector(selector);
    cell.firstChild.textContent = value == null ? "—" : text;
    const fill = cell.querySelector("i");
    if (fill) {
      fill.parentElement.hidden = value == null;
      fill.hidden = !value;
      fill.style.width = Math.min(100, 100*(value || 0)/total)+"%";
    }
  }
  for (const name of ["apps","model"]) {
    paint("."+name+" .ram",ram?.[name],ram?.total || 1,gb(ram?.[name]));
    paint("."+name+" .cpu",cpu?.[name],100,cpu ? cpuPercent(cpu[name]) : "");
  }
  const free = cpu ? Math.max(0,100-cpu.apps-cpu.model-cpu.system) : null;
  paint(".available .ram",ram?.available,1,gb(ram?.available));
  paint(".available .cpu",free,100,cpu ? cpuPercent(free) : "");
  box.querySelector(".available .cpu").title = cpu ? "Sistema · "+cpuPercent(cpu.system) : "";
}

// BEGIN TRANSFER STATE
function requestStale(s) {
  // Before the first token, a healthy batch can go over 18 s without a step.
  const limit = s.request?.tokens === 0 ? 30 : 10;
  return !!s.request && !s.request.done && s.last_event_t != null && s.now - s.last_event_t > limit;
}

function flowActive(s, connected, targets, room) {
  if (!connected || s.ended || !s.coverage?.total || s.coverage.loading || s.coverage.holes.length ||
      targets.length<2 || targets.some(n=>n.status!=="up")) return false;
  const working=!!s.request && !s.request.done;
  if (requestStale(s)) return false;
  const processing=room?.running_count>0 || room?.responses?.some(r=>r.status==="running");
  return !!((working && s.last_event_t!=null) || (s.source==="live" && processing && (working || !s.request)));
}
// END TRANSFER STATE
let topology, lastPlacement;
function renderMachines(s, cpu, ram) {
  // A gateway retry starts an empty session while the inventory is checked.
  // Keep the prior diagram visibly offline until the new placement arrives.
  if (s.nodes.length && s.source==="live") lastPlacement = s.nodes;
  const retrying = s.source==="live" && !s.nodes.length && lastPlacement;
  const placement = retrying ? lastPlacement.map(n=>({...n,status:"down"})) : s.nodes;
  const targets = placement.filter(n=>n.layers && ["target","coordinator"].includes(n.role)).sort((a,b)=>a.layers[0]-b.layers[0]);
  const drafts = placement.filter(n=>n.role==="drafter" && n.label!=="Draft desactivado");
  const onlineMacs = list=>list.filter(n=>n.status==="up").length;
  const nodes = targets.concat(drafts);
  const cov = s.coverage;
  const missing = cov.holes.reduce((sum,[a,b])=>sum+b-a,0);
  $("coverage").textContent = retrying ? "Último reparto · reconectando" : !cov.total ? "Esperando al clúster" : missing ? `${missing} capas sin cubrir`
    : cov.loading ? `Cargando ${cov.loading} de ${cov.total} capas` : `${cov.total} capas distribuidas`;
  const model = s.plan?.model || s.request?.model;
  const knownModel = isQwen(model,cov.total);
  const heading=$("model-name");
  const name=knownModel ? "Qwen2.5 72B" : model || "Modelo local";
  if (heading.textContent!==name) {
    if (knownModel) heading.replaceChildren("Qwen2.5 ",el("span",{},"72B"));
    else heading.textContent=name;
  }
  const size = $("model-size");
  size.hidden = !knownModel;
  const weight = knownModel ? weightSize(shardBytes([0, cov.total])) + " en total" : "";
  if (size.textContent !== weight) size.textContent = weight;
  if (knownModel && !missing && !cov.loading) {
    $("coverage").textContent = cov.total+" capas distribuidas";
  }
  $("coverage").classList.toggle("warning", !!missing);
  const working=onlineMacs(targets);
  const draftCount=onlineMacs(drafts)+onlineMacs(targets.filter(sharedDraft));
  if (!retrying && cov.total && !missing && !cov.loading && targets.length) {
    $("coverage").textContent=cov.total+" capas en "+plural(targets.length,"Mac","Macs");
  }
  $("coverage").dataset.tip=[
    "Un modelo repartido entre "+plural(targets.length,"Mac","Macs"),
    working+" de "+targets.length+" en línea"+(knownModel?" · "+weightSize(shardBytes([0,cov.total]))+" de pesos":""),
    draftCount ? plural(draftCount,"equipo propone","equipos proponen")+" tokens con un modelo auxiliar." : "",
    "Cada bloque representa una Mac. Tocá uno para ver sus capas y el uso de recursos."
  ].filter(Boolean).join("\n");
  const last = s.failovers?.at(-1);
  const fresh = last && s.now - last.t < 20;
  $("flow").textContent = fresh
    ? `Reparto actualizado en el token ${last.at_token} · Respuesta retomada en ${fmt(last.gap_s,1)} s`
    : "";
  $("flow").hidden=!fresh;
  const grid = $("machines");
  // Match the resource dialog by physical Mac, even when the layer order changes.
  const capacities = nodes.map(n => {
    const total = ram?.[profile(n).slot]?.total;
    return Number.isFinite(total) && total > 0 ? gb(total) : "";
  });
  const key = JSON.stringify([nodes,knownModel,capacities]);
  if (key!==topology) {
    topology=key;
    grid.style.setProperty("--cols",Math.max(1,nodes.length));
    grid.replaceChildren(...nodes.map((n,i)=>machine(n,i<targets.length-1,knownModel,capacities[i])));
    if (!nodes.length) grid.append(el("p",{class:"empty"},"Esperando la distribución de capas…"));
  }
  const active = flowActive(s,online,targets,roomAvailable()?board:null);
  grid.classList.toggle("running", !!active);
  grid.classList.toggle("drafting", !!(active && s.request?.k));
  machineState={nodes,cpu,ram,knownModel};
  refreshMachineDialog();
}

// Only the local Office presentation can read the shared room feed.
function roomAvailable() {
  return !clusterId && local && ["8766","8787","8792"].includes(location.port);
}
let board = null;
async function followRoom() {
  for (;;) {
    try {
      const response = await fetch("http://127.0.0.1:8790/results?v="+(board?.version ?? -1),
        {cache:"no-store", signal:AbortSignal.timeout(18000)});
      if (!response.ok) throw Error("Sala no disponible");
      const data = await response.json();
      const {cpu, ram, version, running_count, waiting} = data;
      board = {cpu, ram, version, running_count, waiting, ranking:rankingRows(data), responses:chatTurns(data)};
    } catch {
      board = null;
    }
    roomPending=false;
    drawRanking();
    showHistory.messages?.();
    if (latest && detailOpen()) {
      renderMachines(latest, board?.cpu, board?.ram);
      renderResponses(latest, board);
    }
    await new Promise(resolve=>setTimeout(resolve, board ? 300 : 5000));
  }
}

// Ranking and chat consume the same shared snapshot. Only completed tokens
// contribute to each position, independently of the session receipts.
const rankingButton=$("toggle-ranking"), rankingPanel=$("room-ranking");
let rankingOpen=false, rankingKey, pinDuringSlide=null;
function setRanking(open) {
  const pin=chatPinned && chatBox.clientHeight>0;
  rankingOpen=open;
  rankingButton.setAttribute("aria-expanded",String(open));
  $("ranking-toggle-label").textContent=open ? "Ocultar ranking" : "Ver ranking";
  rankingPanel.inert=!open;
  rankingPanel.setAttribute("aria-hidden",String(!open));
  rankingPanel.classList.toggle("is-open",open);
  if (open) drawRanking();
  // Expanding the list resizes the log over several frames. Keep the latest
  // line visible unless the reader was already looking at earlier messages.
  const token=pinDuringSlide=pin ? {} : null;
  if (pin) Promise.allSettled(rankingPanel.getAnimations().map(a=>a.finished)).then(()=>{
    if (token!==pinDuringSlide) return;
    pinDuringSlide=null;
    if (chatPinned && chatBox.clientHeight) followLatest();
  });
}
function drawRanking() {
  if (!rankingOpen) return;
  const rows=board?.ranking || [];
  const key=JSON.stringify([roomPending,!!board,rows]);
  if (key===rankingKey) return;
  rankingKey=key;
  const table=$("ranking-table"), empty=$("ranking-empty");
  table.hidden=rows.length===0;
  empty.hidden=!table.hidden;
  empty.textContent=roomPending?"Cargando ranking…":!board?"Reconectando a la sala…":"Todavía no hay participantes.";
  $("ranking-players").textContent=plural(rows.length,"participante","participantes");
  const fragment=document.createDocumentFragment();
  rows.forEach((person,index)=>{
    const row=el("tr");
    const name=el("th",{scope:"row"});
    name.append(el("bdi",{},person.name));
    if (person.active || person.queued) {
      name.append(el("span",{class:person.active?"ranking-running":"ranking-queued"},person.active?"Generando":"En cola"));
    }
    row.append(el("td",{},index+1),name,el("td",{},fmt(person.answers,0)),el("td",{},fmt(person.tokens,0)));
    fragment.append(row);
  });
  $("ranking-body").replaceChildren(fragment);
}
rankingButton.onclick=()=>setRanking(!rankingOpen);
$("ranking-from-share").onclick=()=>{
  $("invitation").hidePopover();
  setRanking(true);
  rankingButton.focus({preventScroll:true});
  rankingButton.closest(".feed").scrollIntoView({block:"nearest",behavior:"instant"});
};
document.addEventListener("keydown",event=>{
  if (event.key!=="Escape" || !rankingOpen || document.querySelector("dialog[open],:popover-open")) return;
  setRanking(false);
  rankingButton.focus({preventScroll:true});
});

function demoData(s) {
  const active = s.request && !s.request.done;
  const cpu = [24,17,35,27].map((apps,i)=>({
    apps:apps+3*Math.sin(s.now*.7+i), system:6+i,
    model:active && (i!==1 || (s.request.k && s.nodes.some(n=>n.role==="drafter" && n.status==="up"))) ? 27+4*i+5*Math.cos(s.now+i) : 0
  }));
  const ram = [16,16,24,24].map((total,i)=>{
    const loaded = s.nodes.some(n=>profile(n).slot===i && n.status==="up");
    const model = loaded ? [11.4,1.6,15.5,12.3][i] + (active ? .2 : 0) : 0;
    const apps = [2.3,6.2,4.7,6.8][i] + .2*Math.sin(s.now/6+i);
    return {total, apps, model, available:total-model-apps-1.4};
  });
  return {cpu,ram,responses:chatTurns(s)};
}

// Request numbers are internal IDs. Use timings from the same receipt as
// the output count. The guest ranking can cover other requests and sessions.
function recentActivity(s, room) {
  const req = s.request;
  const now = s.now;
  const entries = [];
  if (req && !req.done) {
    entries.push({status:req.tokens ? "running" : "preparing", started:req.started,
      elapsed:now-req.started, tokens:req.tokens});
  }
  for (const r of s.receipts || []) {
    if (entries.length >= 3) break;
    entries.push({status:r.tokens > 0 ? "done" : "empty", started:r.started,
      elapsed:r.ended-r.started, tokens:r.tokens});
  }
  // A room may be processing several guests concurrently. Counts are a
  // snapshot, never add them to the currently tracked request.
  const running = Math.max(req && !req.done ? 1 : 0, room?.running_count || 0);
  const waiting = room?.waiting || 0;
  const queue = [running && running+" en curso", waiting && waiting+" en cola"].filter(Boolean).join(" · ");
  return {entries, queue};
}

function elapsedLabel(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return "—";
  if (seconds > 0 && seconds < .1) return "<0,1 s";
  if (seconds < 60) return fmt(seconds, 1)+" s";
  const whole = Math.round(seconds);
  return Math.floor(whole/60)+" min "+whole%60+" s";
}

let feedKey;
function renderActivityRows(s, room) {
  const {entries, queue} = recentActivity(s, room);
  const rows = entries.map(r=>({
    status:r.status, start:Number.isFinite(r.started) ? clock(r.started) : "—",
    duration:elapsedLabel(r.elapsed), tokens:fmt(r.tokens,0)
  }));
  const key = JSON.stringify([queue,rows]);
  if (key === feedKey) return;
  feedKey = key;
  $("queue").textContent = queue;
  const box = $("responses");
  if (!rows.length) {
    box.replaceChildren(el("p",{class:"empty"}, queue ?
      "Esperando los primeros datos del modelo…" : "Todavía no hubo consultas en esta sesión."));
    return;
  }
  const labels = {preparing:"Procesando", running:"Generando", done:"Completada", empty:"Sin salida"};
  const table = el("table", {"aria-label":"Consultas más recientes"});
  const head = table.createTHead().insertRow();
  for (const title of ["Inicio","Estado","Duración","Tokens de salida"]) {
    head.append(el("th",{scope:"col"},title));
  }
  const body = table.createTBody();
  for (const r of rows) {
    const tr = body.insertRow();
    tr.insertCell().append(el("time",{},r.start));
    tr.insertCell().append(el("span",{class:"state "+r.status}, labels[r.status]));
    tr.insertCell().textContent = r.duration;
    tr.insertCell().textContent = r.tokens;
  }
  box.replaceChildren(table);
}

// BEGIN LIVE CHAT
// These are the messages already shared with the room's presentation screen.
// Do not try to infer an author or a prompt from an unrelated receipt.
function chatTurns(room) {
  if (!Array.isArray(room?.responses)) return [];
  const text = value => typeof value === "string" ? value : "";
  const count = value => Number.isFinite(value) && value >= 0 ? value : null;
  return room.responses.flatMap(row=>{
    const prompt=text(row?.prompt), reply=text(row?.reply);
    if (!prompt.trim() && !reply.trim()) return [];
    const status=["running","waiting","done","error"].includes(row.status) ? row.status : "done";
    return [{name:text(row.name),prompt,reply,status,tokens:count(row.tokens),estimated:count(row.estimated)}];
  });
}
// END LIVE CHAT

const chatBox=$("room-chat");
const chatModal=$("chat-dialog");
let roomPending=true;
let visibleTurns=new Map();
let lastRoom, lastPending;
let chatPinned=true;
function followLatest() {
  chatBox.scrollTop=chatBox.scrollHeight;
  chatPinned=true;
  $("jump-latest").hidden=true;
}
for (const event of ["wheel","touchstart","keydown"]) {
  chatBox.addEventListener(event,()=>{ pinDuringSlide=null; },{passive:true});
}
chatBox.addEventListener("scroll",()=>{
  if (!chatBox.clientHeight || pinDuringSlide) return;
  chatPinned=chatBox.scrollHeight-chatBox.clientHeight-chatBox.scrollTop<14;
  $("jump-latest").hidden=chatPinned || chatModal.open;
});
$("jump-latest").onclick=followLatest;
$("expand-chat").onclick=()=>{
  const offset=chatBox.scrollTop;
  chatModal.append(chatBox);
  chatModal.showModal();
  if (chatPinned) followLatest();
  else chatBox.scrollTop=offset;
};
$("close-chat").onclick=()=>chatModal.close();
chatModal.addEventListener("close",()=>{
  const offset=chatBox.scrollTop;
  $("feed-footer").before(chatBox);
  if (chatPinned) followLatest();
  else {
    chatBox.scrollTop=offset;
    $("jump-latest").hidden=false;
  }
});
new ResizeObserver(()=>{
  if (chatPinned && chatBox.clientHeight) followLatest();
}).observe(chatBox);

function makeTurn(turn) {
  const card=el("article",{class:"turn"});
  const name=turn.name.trim() || "Participante";
  const hue=Array.from(name).reduce((v,c)=>v*31+c.codePointAt(0)|0,0);
  card.style.setProperty("--person","var(--series-"+(1+Math.abs(hue)%6)+")");
  const icon=el("span",{class:"initial","aria-hidden":"true"},Array.from(name)[0].toLocaleUpperCase("es"));
  const question=el("div",{class:"chat-question"});
  question.append(el("bdi",{},name),el("span",{dir:"auto"},turn.prompt));
  const meta=el("small",{class:"chat-meta"});
  const answer=el("div",{class:"chat-answer"});
  const line=el("span",{dir:"auto"});
  const note=el("span",{class:"chat-note"});
  answer.append(el("b",{},"Qwen"),line,note);
  card.append(icon,question,meta,answer);
  return {card,meta,answer,line,note};
}

function updateTurn(view,turn) {
  const {card,meta,answer,line,note}=view;
  const live=turn.status==="running", waiting=turn.status==="waiting";
  card.className="turn "+turn.status;
  const amount=live ? turn.estimated || turn.tokens : turn.tokens;
  const suffix=amount ? (live && turn.estimated ? "≈ " : "")+plural(amount,"token","tokens") : "";
  meta.textContent=waiting ? "En cola" : live && turn.reply ? ["Generando",suffix].filter(Boolean).join(" · ") : suffix;
  answer.hidden=waiting && !turn.reply;
  if (line.textContent!==turn.reply) line.textContent=turn.reply;
  note.textContent=turn.status==="error" ? "Respuesta interrumpida" :
    live && !turn.reply ? "Procesando la pregunta…" : !turn.reply && !waiting ? "Sin respuesta" : "";
}

function showRoom(room) {
  if (lastRoom===room && lastPending===roomPending) return;
  lastPending=roomPending;
  lastRoom=room;
  const turns=(room?.responses || []).slice();
  const running=room?.running_count ?? turns.filter(turn=>turn.status==="running").length;
  const waiting=room?.waiting ?? turns.filter(turn=>turn.status==="waiting").length;
  const queue=[running && running+" en curso",waiting && waiting+" en cola"].filter(Boolean).join(" · ");
  if ($("queue").textContent!==queue) $("queue").textContent=queue;
  if (!turns.length) {
    const message=roomPending && !room ? "Conectando al chat…" : !room ? "Reconectando al chat…" :
      "Todavía no hay mensajes en la sala.";
    if (chatBox.textContent!==message) chatBox.replaceChildren(el("p",{class:"empty"},message));
    visibleTurns.clear();
    followLatest();
    return;
  }
  // The room sends newest first. Keep a stable element per exchange as
  // tokens arrive and let the reader scroll back without jumping to the end.
  const next=new Map(), seen=new Map();
  if (!visibleTurns.size) chatBox.replaceChildren();
  for (const turn of turns.reverse()) {
    const pair=JSON.stringify([turn.name,turn.prompt]);
    const ordinal=seen.get(pair) || 0;
    seen.set(pair,ordinal+1);
    const key=pair+"#"+ordinal;
    const view=visibleTurns.get(key) || makeTurn(turn);
    const before=chatBox.children[next.size];
    if (before!==view.card) chatBox.insertBefore(view.card,before || null);
    if (view.reply!==turn.reply || view.status!==turn.status || view.tokens!==turn.tokens || view.estimated!==turn.estimated) {
      updateTurn(view,turn);
      Object.assign(view,{reply:turn.reply,status:turn.status,tokens:turn.tokens,estimated:turn.estimated});
    }
    next.set(key,view);
  }
  for (const [key,view] of visibleTurns) if (!next.has(key)) view.card.remove();
  visibleTurns=next;
  if (chatPinned) followLatest();
}

function renderResponses(s,room) {
  rankingButton.hidden=onStage || !(s.source==="live" && roomAvailable());
  const showChat=(s.source==="live" && roomAvailable()) ||
    (s.source==="demo" && !!room?.responses?.length);
  if (!showChat) {
    $("responses").hidden=false;
    chatBox.hidden=true;
    $("expand-chat").hidden=true;
    $("jump-latest").hidden=true;
    $("feed-title").textContent="Consultas recientes";
    $("feed-title").dataset.tip="Cada fila indica el inicio, el estado, el tiempo total y los tokens de salida de una consulta.";
    renderActivityRows(s,room);
    return;
  }
  $("responses").hidden=true;
  chatBox.hidden=false;
  $("expand-chat").hidden=false;
  if ($("feed-title").textContent!=="Chat en vivo") {
    $("feed-title").textContent="Chat en vivo";
    $("feed-title").dataset.tip="Preguntas y respuestas compartidas en la sala de la demo.";
  }
  showRoom(room);
}

// ---------- token stream ----------

// Steps are identified by request and time. Old steps are pruned by the
// server, so counting them would not tell which ones are new.
let rendered = { request: null, lastT: -Infinity };
function renderTokens(s) {
  const r = s.request;
  $("prompt").textContent = r && r.prompt ? `“${r.prompt}”` : "";
  const steps = s.steps;
  const request = r ? r.id : null;
  const lastT = steps.length ? steps[steps.length - 1].t : -Infinity;
  if (request === rendered.request && lastT === rendered.lastT) return;
  const seenUntil = request === rendered.request ? rendered.lastT : -Infinity;
  rendered = { request, lastT };
  const box = $("tokens");
  const nodes = steps.map((step) => {
    const span = el("span", { class: `step${step.t > seenUntil ? " new" : ""}` });
    for (const tok of step.tokens) {
      span.append(el("span", { class: `tok ${tok.state}`, title: TITLES[tok.state] }, tok.text));
    }
    if (step.prefetched) span.append(el("span", { class: "bolt", title: "La rama ya estaba lista" }, "⚡"));
    return span;
  });
  box.replaceChildren(...nodes);
  box.scrollTop = box.scrollHeight;
}
const TITLES = {
  accepted: "Propuesto por el drafter y confirmado por el 72B",
  rejected: "Propuesto por el drafter y descartado por el 72B",
  correction: "Token que eligió el 72B en lugar del rechazado",
  bonus: "Token extra del 72B tras aceptar toda la tanda",
  target: "Generado por el 72B",
};

// ---------- receipt under a finished answer ----------

// Money per answer is tiny, so show two significant digits instead of cents.
const usd = (x) => x == null ? "—"
  : `US$ ${x.toLocaleString("es-AR", { maximumSignificantDigits: 2, maximumFractionDigits: 12 })}`;
const ENERGY_SOURCE = { macmon: "macmon", powermetrics: "powermetrics", simulado: "simulado" };

function receiptRow(label, ...value) {
  const row = el("div", { class: "row" });
  const dd = el("dd");
  dd.append(...value);
  row.append(el("dt", {}, label), dd);
  return row;
}

const tag = (text, cls = "", title = "") => el("span", { class: `tag ${cls}`, title }, text);

function energyTag(r) {
  const e = r.energy, total = r.macs.length;
  const sources = [...new Set(r.macs.filter((m) => m.energy === "measured").map((m) => ENERGY_SOURCE[m.power_source] || m.power_source))];
  const assumption = `Estimada con ${fmt(e.busy_w, 0)} W mientras calcula y ${fmt(e.idle_w, 0)} W mientras espera`;
  const chip = "Potencia del chip (CPU, GPU y ANE) promediada durante la respuesta";
  if (!e.estimated.length) return tag(`medida · ${sources.join(", ")} en ${total} Macs`, "ok", chip);
  if (!e.measured.length) return tag("estimada", "warn", assumption);
  return tag(`medida en ${e.measured.length} de ${total} Macs, el resto estimada`, "warn", assumption);
}

function egressValue(g) {
  const macs = (n) => plural(n, "Mac", "Macs");
  if (g.status === "external") {
    return [el("strong", { class: "bad" }, `⚠ ${plural(g.external.length, "conexión", "conexiones")} fuera de la LAN`),
      tag(g.external.slice(0, 3).join(", "), "bad")];
  }
  const what = el("strong", {}, "0 bytes");
  if (g.status === "verified") return [what, tag(`verificado · ${g.sources.join(", ")} en ${macs(g.checked.length)}, ${plural(g.connections, "conexión", "conexiones")} y todas en la LAN`, "ok")];
  if (g.status === "partial") return [what, tag(`verificado en ${g.checked.length} de ${macs(g.nodes.length)}`, "warn")];
  return [what, tag("supuesto · sin medidor de red", "warn", "Corré python -m elastic.meter para verificarlo")];
}

let shownReceipt = null;
function renderReceipt(s) {
  const box = $("receipt");
  const r = s.request && s.request.done ? s.receipts.find((x) => x.id === s.request.id) : null;
  const key = r ? r.fingerprint : null;
  if (key === shownReceipt) return;
  shownReceipt = key;
  box.hidden = !r;
  if (!r) { box.replaceChildren(); return; }

  const stats = [plural(r.tokens, "token", "tokens"), `${fmt(r.tps, 2)} tok/s`];
  if (r.drafted) stats.push(`drafter ${pct(r.acceptance)} aceptado`);
  const head = el("header");
  head.append(el("h3", {}, `Recibo · respuesta ${r.id}`), el("span", { class: "stats" }, stats.join(" · ")),
    el("span", { class: "fingerprint", title: "SHA-256 del contenido del recibo. Es una huella, no una firma" }, `huella ${r.fingerprint}`));

  const macs = el("span", { class: "macs" });
  for (const m of r.macs) {
    const chip = el("span", { class: "mac" });
    const sw = el("span", { class: "swatch" });
    sw.style.background = colorOf(m.node);
    chip.append(sw, `${profile({id:m.node,label:m.label}).name} · ${m.layers ? layerText(m.layers) : ROLE[m.role]} · `,
      el("strong", {}, usd(m.electricity_usd)));
    chip.title = `${fmt(m.busy_s, 1)} s calculando · ${fmt(m.energy_j, 0)} J`;
    macs.append(chip);
  }

  const e = r.energy;
  const energy = [el("strong", {}, `${fmt(e.joules, 0)} J`), ` · ${fmt(e.wh, 2)} Wh`];
  if (e.tokens_per_joule) energy.push(` · ${fmt(e.tokens_per_joule, 2)} tok/J`);
  energy.push(energyTag(r));

  const ledger = s.ledger.map((x) => `${x.team} ${x.credits.toLocaleString("es-AR")}`).join(" · ");
  const charged = [el("strong", {}, r.team), ` · ${plural(r.credits, "crédito", "créditos")}`];
  if (s.ledger.length > 1) charged.push(tag(`acumulado: ${ledger}`));

  // What the answer cost to compute here: electricity only.
  const same = r.compare.find((c) => c.same_model);
  // Per-Mac cost sits next to each Mac in "La sirvieron".
  const cost = [el("strong", {}, usd(r.electricity_usd))];
  if (same) cost.push(tag(`por API: ${usd(same.usd)}`, "", `${same.name}, el mismo modelo`));
  cost.push(tag(`solo luz a US$ ${fmt(r.usd_per_kwh, 2)}/kWh`, "", "Las Macs ya son de la empresa: no se suma su costo"));

  // The full API comparison stays small: the story is "no new spend".
  const money = el("p", { class: "money" });
  const parts = [];
  for (const c of r.compare) {
    parts.push(`${c.name}${c.same_model ? " (mismo modelo)" : ""} ${usd(c.usd)}${c.batch_usd != null ? `, batch ${usd(c.batch_usd)}` : ""}`);
  }
  money.textContent = `Por API: ${parts.join(" · ")}. Precios de lista al ${r.prices_as_of}.`;
  money.title = r.compare.map((c) => `${c.name}: ${c.source}`).join("\n");

  const rows = el("dl");
  rows.append(
    receiptRow("La sirvieron", macs),
    receiptRow("Costo de cómputo", ...cost),
    receiptRow("Energía", ...energy),
    receiptRow("Salió de la oficina", ...egressValue(r.egress)),
    receiptRow("Cargado a", ...charged),
  );
  box.replaceChildren(head, rows, money);
  box.classList.remove("new");
  void box.offsetWidth; // restart the entrance animation
  box.classList.add("new");
}

// ---------- per-Mac activity lanes ----------

function renderActivity(s) {
  const box = $("activity");
  $("activity-s").textContent = s.activity_s;
  const nodes = s.nodes;
  if (!nodes.length) { box.replaceChildren(); return; }
  const w = size(box)[0], lane = 30, gap = 8, left = 150, bottom = 22;
  const h = nodes.length * (lane + gap) + bottom;
  const t1 = s.now, t0 = t1 - s.activity_s;
  const x = (t) => left + Math.max(0, (t - t0) / (t1 - t0)) * (w - left - 4);
  const svg = el("svg:svg", { viewBox: `0 0 ${w} ${h}`, height: h, role: "img", "aria-label": "Actividad por Mac" });
  const defs = el("svg:defs");
  nodes.forEach((n) => {
    const p = el("svg:pattern", { id: `ahead-${n.id}`, width: 6, height: 6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" });
    p.append(el("svg:line", { x1: 0, y1: 0, x2: 0, y2: 6, stroke: colorOf(n.id), "stroke-width": 3 }));
    defs.append(p);
  });
  svg.append(defs);
  const row = new Map(nodes.map((n, i) => [n.id, i]));
  nodes.forEach((n, i) => {
    const yy = i * (lane + gap);
    svg.append(el("svg:rect", { x: left, y: yy, width: w - left - 4, height: lane, rx: 4, fill: "#202020" }));
    svg.append(el("svg:text", { x: 0, y: yy + lane / 2 + 5, class: "label-text", opacity: n.status === "down" ? 0.45 : 1 }, profile(n).name));
  });
  for (const a of s.activity) {
    if (!row.has(a.node) || a.end < t0) continue;
    const yy = row.get(a.node) * (lane + gap);
    const x0 = x(a.start), x1 = Math.max(x0 + 1.5, x(a.end));
    if (a.kind === "io") {
      svg.append(el("svg:line", { x1: x0, x2: x1, y1: yy + lane / 2, y2: yy + lane / 2, stroke: "var(--text-secondary)", "stroke-width": 2 }));
    } else {
      svg.append(el("svg:rect", { x: x0, y: yy + 3, width: x1 - x0, height: lane - 6, rx: 3,
        fill: a.kind === "ahead" ? `url(#ahead-${a.node})` : colorOf(a.node) }));
    }
  }
  for (let ago = s.activity_s; ago >= 0; ago -= Math.max(2, Math.round(s.activity_s / 4))) {
    svg.append(el("svg:text", { x: x(t1 - ago), y: h - 4, "text-anchor": ago ? "middle" : "end", class: "axis-text" }, ago ? `−${ago} s` : "ahora"));
  }
  box.replaceChildren(svg);
  const legend = "macizo: calcula · rayado: adelanta ramas · línea: red y espera";
  box.title = legend;
}

function renderLog(s) {
  const words = { draining:"en pausa", suspect:"sin señal", joining: "se está sumando", up: "en línea", down: "salió" };
  const items = [...s.log].reverse().slice(0, 6).map((e) => {
    const li = el("li");
    li.append(el("time", {}, clock(e.t)), e.kind === "failover" ?
      `${e.label} salió en el token ${e.at_token} · Respuesta retomada en ${fmt(e.gap_s,1)} s` : `${profile({id:e.node,label:e.label}).name} ${words[e.status]}`);
    return li;
  });
  $("log").replaceChildren(...items);
}

// ---------- wiring ----------

let latest = null;
function details(s) {
  const r=s.request;
  $("config").textContent = (r ? (r.k ? `K = ${r.k} · ${MODE[r.mode] || r.mode}` : "72B sin drafter") + " · " : "") +
    plural(s.stats.completed,"respuesta","respuestas") + " · Última a " + fmt(s.stats.last_tps,2) + " tok/s";
  $("trace").hidden = !s.steps.some(step=>step.tokens.some(token=>token.text));
  const offers = {full:"Aporte completo",light:"Aporte parcial",none:"Sin aporte"};
  $("fleet").replaceChildren(...s.nodes.filter(n=>s.fleet?.[n.id]).map(n=>{
    const f=s.fleet[n.id];
    return el("li",{},[profile(n).name,STATUS[n.status],ROLE[n.role],offers[f.offer],f.memory_gb && fmt(f.memory_gb,1)+" GB"].filter(Boolean).join(" · "));
  }));
  renderTokens(s);
  renderReceipt(s);
  renderActivity(s);
  renderLog(s);
}

function render(s) {
  latest = s;
  const room=s.source==="demo" ? demoData(s) : s.source==="live" ? board : null;
  const warning = renderHeader(s);
  if (!detailOpen()) {
    if (online) {
      const [label, cls] = SOURCE[s.source] || [s.source, ""];
      $("source").textContent=label;
      $("source").className="badge "+cls;
    }
    return;
  }
  renderReading(s, room, warning);
  $("acceptance").textContent=pct(s.stats.acceptance);
  $("acceptance").title=`${s.stats.accepted} de ${s.stats.drafted} propuestas`;
  $("per-verify").textContent=fmt(s.stats.tokens_per_verification,2);
  renderMachines(s,room?.cpu,room?.ram);
  renderResponses(s,room);
  renderChart(s);
  if ($("detail").open) details(s);
}

$("technical").onclick=()=>{
  $("detail").showModal();
  if (latest) details(latest);
};
$("close").onclick=()=>$("detail").close();
const onStage=window!==window.top && new URLSearchParams(location.search).has("stage");
$("full").hidden=onStage || !document.fullscreenEnabled;
$("full").onclick=()=>document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
document.addEventListener("fullscreenchange",()=>{
  $("full").title=document.fullscreenElement ? "Salir de pantalla completa" : "Pantalla completa";
  $("full").setAttribute("aria-label",$("full").title);
});

// Directory costs are session totals. Never sum the five most recent receipts
// as if they covered the entire run, or average the percentages of two sites.
const requestedCluster = new URLSearchParams(location.search).get("cluster");
const clusterId = /^\d{1,6}$/.test(requestedCluster) ? Number(requestedCluster) : 0;
const local = ["localhost","127.0.0.1"].includes(location.hostname);
const projector = local && location.port === "8787";
const directoryOrigin = projector ? "http://127.0.0.1:8791" : location.origin;
const historyOpen = () => /^#historial(?:\/\d+)?$/.test(location.hash);
const detailOpen = () => location.hash === "#capas" || location.hash.startsWith("#cluster/");
let directoryKey, online = false, clusters = [];

// BEGIN GLOBAL METRICS
// c.tokens is generated output. c.costs.tokens also includes the input.
function globalMetrics(data) {
  const total = {api:0, answers:0, excluded:0, partial:false, tokens:0, active:0, devices:0};
  for (const c of data) {
    total.active += c.active ? 1 : 0;
    total.devices += c.macs ?? 0;
    total.tokens += c.tokens ?? 0;
    const costs = c.costs;
    if (costs?.answers > 0 && Number.isFinite(costs.api)) {
      total.api += costs.api;
      total.answers += costs.answers;
    }
    total.excluded += costs?.excluded ?? 0;
    if (costs?.partial || (c.answers > 0 && !Number.isFinite(costs?.api))) total.partial = true;
  }
  return total;
}

// Keep the newest receipts from each cluster. Time and ID are not unique
// across clusters, so entries at the same time must both survive.
function mergeHistory(batches) {
  return batches.flatMap(({index, receipts}) => receipts.slice(-20)
    .map(({started, ended, tokens, tps}) => ({cluster:index, started, ended, tokens, tps})))
    .sort((a,b)=>a.started-b.started || a.cluster-b.cluster);
}
// END GLOBAL METRICS

// BEGIN API COMPARISON
// The reference and the local energy must correspond to the same requests.
// Add the dollar totals before dividing, so larger workloads have the right weight.
function apiComparison(groups) {
  const result = {api:0, local:0, delta:0, percent:null, answers:0, estimated:0, excluded:0, partial:false};
  for (const c of groups) {
    if (!c) continue;
    result.partial ||= !!c.partial || c.excluded > 0;
    result.excluded += c.excluded || 0;
    if (!(c.answers > 0)) continue;
    if (!Number.isFinite(c.api) || c.api <= 0 || !Number.isFinite(c.electricity) || c.electricity < 0) {
      result.partial = true;
      result.excluded += c.answers;
      continue;
    }
    result.api += c.api;
    result.local += c.electricity;
    result.answers += c.answers;
    result.estimated += c.estimated || 0;
  }
  result.delta = result.api - result.local;
  if (result.api > 0) result.percent = 100 * result.delta / result.api;
  return result;
}
// END API COMPARISON

let inDollars = false;
function amount(x) {
  const digits = x && x < 1 ? Math.min(10, 2 - Math.floor(Math.log10(x))) : 2;
  return "US$ " + fmt(x,digits);
}

function relativeLabel(comparison) {
  if (comparison.percent == null) return "—";
  const percent = Math.abs(comparison.percent);
  if (percent > 0 && percent < .05) return "<0,1 %";
  if (comparison.delta>0 && comparison.local>0 && percent>=99.95) return ">99,9 %";
  return fmt(percent,1)+" %";
}
function comparisonValue(comparison) {
  if (comparison.percent == null) return "—";
  return inDollars ? amount(Math.abs(comparison.delta)) : relativeLabel(comparison);
}
function comparisonLabel(comparison, full=false) {
  return (comparison.delta<0 ? "Sobrecosto" : "Ahorro")+(full ? " estimado" : "")+" vs. API";
}
function comparisonColor(node,comparison) {
  node.classList.toggle("over-budget",comparison.delta<0);
  node.classList.toggle("unpriced",comparison.percent==null);
}

function paintSummary(data) {
  const totals = globalMetrics(data);
  const result = apiComparison(data.map(c=>c.costs));
  const value = $("total-money");
  const display = comparisonValue(result);
  if (display.startsWith("US$ ")) value.replaceChildren(el("small",{},"US$ "),display.slice(4));
  else value.textContent=display;
  comparisonColor(value,result);
  $("total-info").textContent=comparisonLabel(result,true);
  $("total-note").hidden=!result.partial;
  $("total-tokens").textContent = fmt(totals.tokens,0);
  $("total-active").textContent = fmt(totals.active,0);
  $("total-devices").textContent = fmt(totals.devices,0);
  for (const stat of document.querySelectorAll(".summary strong")) {
    const length = stat.textContent.replace(/US\$ |\./g,"").length;
    stat.classList.toggle("long-number",length > 8);
  }
}

// BEGIN HISTORY SAVINGS
// Session costs come from /api/clusters. Receipts are a rolling sample and
// the public room can contain just a subset of the cluster's work.
function historySavings(data, selected) {
  const sites = selected == null ? data : data.slice(selected, selected + 1);
  const result = apiComparison(sites.map(site => site.costs));
  for (const site of sites) {
    const missing = (site.answers || 0) - (site.costs?.answers || 0) - (site.costs?.excluded || 0);
    if (missing > 0) {
      result.excluded += missing;
      result.partial = true;
    }
  }
  return result;
}
// END HISTORY SAVINGS

function historyCluster() {
  const match=location.hash.match(/^#historial\/(\d+)$/);
  return match ? Number(match[1]) : null;
}

function savingsCard() {
  const button=el("button",{class:"history-savings",type:"button",popovertarget:"comparison"});
  const label=el("span",{class:"history-cost-label"});
  const value=el("strong");
  const note=el("span",{class:"history-cost-note"});
  const hint=el("span",{class:"history-cost-info","aria-hidden":"true"},"i");
  button.append(label,value,note);
  return {button,paint(result) {
    const valid=result.percent!=null;
    const extra=result.delta<0;
    const total=extra ? "Sobrecosto total estimado" : "Ahorro total estimado";
    label.replaceChildren(total,hint);
    comparisonColor(button,result);
    if (!valid) {
      value.textContent="—";
      note.textContent="Sin datos comparables";
      return;
    }
    value.textContent=relativeLabel(result);
    const coverage=result.partial ? " · Parcial" : "";
    note.textContent=amount(Math.abs(result.delta))+" vs. API"+coverage;
  }};
}

function updateComparison() {
  const summary = !detailOpen();
  const history=historyOpen();
  const result = history ? historySavings(clusters,historyCluster()) :
    apiComparison(summary ? clusters.map(c=>c.costs) : [clusters[clusterId]?.costs]);
  $("compare-units").hidden=history;
  const valid=result.percent!=null;
  $("compare-title").textContent=valid ? comparisonLabel(result,true)+" · "+relativeLabel(result) : "Sin comparación disponible";
  $("compare-sample").textContent=valid ? plural(result.answers,"respuesta comparable","respuestas comparables")+
    (result.partial ? " · datos parciales" : "") : "Faltan respuestas con tarifa de API y consumo local.";
  if (history && valid) {
    const n=result.answers+result.excluded;
    const count=result.excluded ? result.answers+" de "+n+" consultas comparables" :
      plural(result.answers,"consulta comparable","consultas comparables");
    $("compare-sample").textContent="Sesión actual · "+count+(result.partial && !result.excluded ? " · datos parciales" : "");
  }
  $("compare-totals").hidden=!valid;
  if (valid) {
    $("compare-api").textContent=amount(result.api);
    $("compare-local").textContent=amount(result.local);
    $("compare-difference").textContent=result.delta<0 ? "Sobrecosto estimado" : "Ahorro estimado";
    $("compare-net").textContent=amount(Math.abs(result.delta));
    comparisonColor($("compare-net"),result);
  }
  $("compare-method").textContent="Comparamos la tarifa de entrada y salida del mismo modelo por API con la electricidad de las Macs durante esas respuestas."+
    (result.estimated ? " Consumo estimado en "+plural(result.estimated,"respuesta","respuestas")+"." : "")+
    " Excluye equipos y mantenimiento.";
  $("compare-pct").setAttribute("aria-pressed",String(!inDollars));
  $("compare-usd").setAttribute("aria-pressed",String(inDollars));
}
function positionComparison() {
  const panel=$("comparison");
  if (!panel.matches(":popover-open")) return;
  const trigger=historyOpen() ? $("history").querySelector(".history-savings") : $(detailOpen() ? "saving" : "total-info");
  if (!trigger) return;
  const rect=trigger.getBoundingClientRect();
  const x=detailOpen() ? rect.right-panel.offsetWidth : rect.left;
  panel.style.left=Math.max(10,Math.min(innerWidth-panel.offsetWidth-10,x))+"px";
  panel.style.top=Math.max(10,Math.min(innerHeight-panel.offsetHeight-10,rect.bottom+10))+"px";
}
$("comparison").addEventListener("beforetoggle",e=>{
  if (e.newState==="open") updateComparison();
});
$("comparison").addEventListener("toggle",positionComparison);
window.addEventListener("resize",positionComparison);
function changeUnits(dollars) {
  if (inDollars === dollars) return;
  inDollars = dollars;
  directoryKey=null;
  renderDirectory(clusters);
  positionComparison();
}
$("compare-pct").onclick=()=>changeUnits(false);
$("compare-usd").onclick=()=>changeUnits(true);

function clusterDetailHref(i) {
  let href = i===clusterId ? "#capas" : directoryOrigin+"/?cluster="+i;
  if (projector && i!==clusterId) href+="&projector";
  if (i===0 && local && location.port==="8791" && new URLSearchParams(location.search).has("projector")) {
    href="http://127.0.0.1:8787/";
  }
  if (!href.includes("#")) href+="#capas";
  return href;
}

function clusterRow(c, i) {
  const row = el("a", {class:"panel site", href:clusterDetailHref(i)});
  const identity = el("div",{class:"identity"});
  const name = el("h3",{},c.name);
  name.prepend(el("i",{class:c.active ? "on" : "off", "aria-label":c.active?"Activo":"Inactivo"}));
  identity.append(name,el("span",{},!c.active ? "No disponible" :
    isQwen(c.model,c.layers) ? "Qwen2.5 72B" : c.model || "Modelo local"));
  const mini = el("div",{class:"mini","aria-hidden":"true"});
  for (const stage of c.stages) {
    const group = diagram({...stage, id:"mini-"+i+"-"+stage.id},false);
    group.style.setProperty("--accent",colorOf(stage.id));
    mini.append(group);
  }
  function stat(label, value) {
    const group=el("div",{class:"stat"});
    group.append(el("span",{},label),el("b",{},value));
    return group;
  }
  const result=apiComparison([c.costs]);
  const saved=stat(comparisonLabel(result),comparisonValue(result));
  saved.classList.add("saved");
  saved.classList.toggle("currency",inDollars);
  comparisonColor(saved.querySelector("b"),result);
  if (result.percent != null) saved.title=comparisonLabel(result,true)+" · "+relativeLabel(result)+" · "+amount(Math.abs(result.delta));
  row.append(identity,mini,stat("Dispositivos",fmt(c.macs,0)),stat("Respuestas",fmt(c.answers,0)),
    stat("Tokens",fmt(c.tokens,0)),saved,el("span",{class:"go","aria-hidden":true},"›"));
  return row;
}

function renderDirectory(data) {
  const key=JSON.stringify(data);
  $("directory-status").textContent=data.length ? "" : "Todavía no hay clústeres";
  if (directoryKey===key) return;
  directoryKey=key;
  clusters=data;
  const current=data[clusterId];
  $("current").textContent=current?.name || "Clúster";
  const currentCost=apiComparison([current?.costs]);
  const saving=$("saving");
  saving.querySelector("span").textContent=comparisonLabel(currentCost);
  saving.querySelector("b").textContent=comparisonValue(currentCost);
  comparisonColor(saving.querySelector("b"),currentCost);
  saving.classList.toggle("currency",inDollars);
  paintSummary(data);
  if ($("comparison").matches(":popover-open")) updateComparison();
  $("more").href="#historial/"+clusterId;
  $("more").firstChild.textContent=current ? "Ver historial de "+current.name+" " : "Ver historial del clúster ";
  // The directory service has the receipts for all sites. The gateway
  // itself only has the current office and exposes no other sites via CORS.
  if (projector) $("past").href=data.length>1 ? directoryOrigin+"/?projector#historial" : "#historial";
  if (historyOpen()) showHistory.refresh?.();
  const focused=[...$("directory").children].indexOf(document.activeElement);
  $("directory").replaceChildren(...data.map(clusterRow));
  if (focused>=0) $("directory").children[focused]?.focus({preventScroll:true});
}

// Already-running gateways serve static assets without restarting inference.
// If the directory isn't running, label the window of the legacy API explicitly.
async function singleCluster(s) {
  let costs=s.costs;
  if (!costs) {
    const response=await fetch("/api/receipts",{cache:"no-store",signal:AbortSignal.timeout(2500)});
    const receipts=await response.json();
    costs={api:0,electricity:0,estimated:0,answers:0,excluded:0,partial:receipts.length<s.stats.completed};
    for (const r of receipts) {
      const api=r.compare?.find(item=>item.same_model);
      if (!Number.isFinite(api?.usd) || !Number.isFinite(r.electricity_usd) || r.electricity_usd<0 ||
          !r.tokens || r.prompt_tokens==null || !isQwen(r.model,s.coverage.total)) {
        costs.excluded++;
        continue;
      }
      costs.api+=api.usd;
      costs.electricity+=r.electricity_usd;
      costs.estimated+=r.energy?.estimated?.length ? 1 : 0;
      costs.answers++;
    }
  }
  return [{name:"Oficina",model:s.request?.model,active:online && !!s.coverage.total && !s.coverage.holes.length && !s.coverage.loading,
    layers:s.coverage.total, stages:s.nodes.filter(n=>n.layers).map(({id,layers})=>({id,layers})).sort((a,b)=>a.layers[0]-b.layers[0]),
    macs:s.nodes.filter(n=>n.status==="up" && n.role!=="standby").length, answers:s.stats.completed,
    tokens:s.ledger.reduce((a,b)=>a+b.tokens,0),costs}];
}
async function followDirectory() {
  for (;;) {
    try {
      const response=await fetch(directoryOrigin+"/api/clusters",{cache:"no-store",signal:AbortSignal.timeout(2500)});
      if (!response.ok) throw Error();
      const data=await response.json();
      if (!online && data[clusterId]) data[clusterId].active=false;
      renderDirectory(data);
    } catch {
      try {
        if (latest && !clusterId && clusters.length<2) renderDirectory(await singleCluster(latest));
        else $("directory-status").textContent="Sin conexión";
      } catch { $("directory-status").textContent="Sin conexión"; }
    }
    await new Promise(resolve=>setTimeout(resolve,1500));
  }
}

// There is no QR request until someone explicitly opens the share control.
$("invitation").addEventListener("toggle", event=>{
  const image = $("qr");
  if (event.newState !== "open") {
    image.removeAttribute("src");
    return;
  }
  $("qr-error").hidden = false;
  $("qr-error").textContent = "Cargando QR…";
  image.hidden = true;
  image.onload = () => {
    image.hidden = false;
    $("qr-error").hidden = true;
  };
  image.onerror = () => {
    $("qr-error").textContent = "El QR no está disponible en este momento.";
  };
  image.src = "http://127.0.0.1:8790/qr.png";
});

function route() {
  const detail = detailOpen(), history = historyOpen();
  $("more").href="#historial/"+clusterId;
  $("overview").hidden=detail || history;
  $("history").hidden=!history;
  document.querySelector("main").classList.toggle("overview",!detail);
  $("technical").hidden=!detail;
  $("share").hidden=onStage || !detail || !!clusterId || !local || (latest && latest.source!=="live") || !["8787","8792"].includes(location.port);
  $("all").setAttribute("aria-current",history?"false":"page");
  $("past").setAttribute("aria-current",history?"page":"false");
  $("tip").hidePopover?.();
  $("invitation").hidePopover?.();
  $("comparison").hidePopover?.();
  if ($("detail").open) $("detail").close();
  if (chatModal.open) chatModal.close();
  if (machineDialog.open) machineDialog.close();
  if (queryDialog.open) queryDialog.close();
  if (!detail && rankingOpen) setRanking(false);
  if (history) showHistory();
  else hideHistory();
  if (latest) render(latest);
  if (!online && latest) disconnected();
  window.scrollTo(0,0);
}
window.addEventListener("hashchange",route);
document.addEventListener("click",e=>{
  const button=e.target.closest("[data-tip]");
  if (!button) return;
  const tip=$("tip");
  tip.textContent=button.dataset.tip;
  requestAnimationFrame(()=>{
    const r=button.getBoundingClientRect();
    tip.style.left=Math.max(10,Math.min(innerWidth-tip.offsetWidth-10,r.left+(r.width-tip.offsetWidth)/2))+"px";
    tip.style.top=Math.max(10,r.bottom+tip.offsetHeight+16>innerHeight ? r.top-tip.offsetHeight-8 : r.bottom+8)+"px";
  });
});


// Shared room exchanges and technical receipts do not have a common ID.
// Keep their views independent, even when timestamps or token counts match.
const queryDialog=$("query-dialog");
function openQuery(title, subtitle, ...content) {
  $("query-heading").textContent=title;
  $("query-byline").textContent=subtitle;
  $("query-body").replaceChildren(...content);
  queryDialog.showModal();
  queryDialog.scrollTop=0;
}
$("query-close").onclick=()=>queryDialog.close();
queryDialog.addEventListener("close",()=>{
  $("query-body").replaceChildren();
  $("query-byline").textContent="";
});
queryDialog.addEventListener("click",e=>{
  if (e.target!==queryDialog) return;
  const r=queryDialog.getBoundingClientRect();
  if (e.clientX<r.left || e.clientX>r.right || e.clientY<r.top || e.clientY>r.bottom) queryDialog.close();
});

function queryMessage(label,text,fromModel=false) {
  const group=el("div",{class:fromModel?"query-model":"query-person"});
  group.append(el("h3",{},label),el("p",{dir:"auto"},text));
  return group;
}

function openConversation(turn,site) {
  const answer=turn.reply || (turn.status==="error" ? "Se interrumpió la respuesta." : "Sin texto disponible.");
  const subtitle=[site,turn.tokens!=null ? plural(turn.tokens,"token de salida","tokens de salida") : "",
    turn.status==="error" ? "Interrumpida" : ""].filter(Boolean).join(" · ");
  openQuery("Consulta de la sala",subtitle,
    queryMessage(turn.name || "Participante",turn.prompt || "Pregunta no disponible."),
    queryMessage("Qwen",answer,true));
}

function openMeasurement(row,site) {
  const metrics=el("dl",{class:"query-metrics"});
  const add=(name,value)=>metrics.append(el("dt",{},name),el("dd",{},value));
  add("Inicio",clock(row.started));
  add("Finalización",clock(row.ended));
  add("Duración",elapsedLabel(row.ended-row.started));
  if (row.input!=null) add("Tokens de entrada",fmt(row.input,0));
  add("Tokens emitidos",fmt(row.tokens,0));
  if (row.tps!=null) add("Generación",fmt(row.tps,2)+" tok/s");
  if (row.macs!=null) add("Equipos",fmt(row.macs,0));
  openQuery("Detalle de actividad",site+" · "+new Date(row.started*1000).toLocaleDateString("es-AR"),
    metrics,el("p",{class:"query-footnote"},"Este registro técnico no incluye el texto de la conversación."));
}

// Only room messages that the projector already receives. No local storage.
function historyConversations(selected,report,status) {
  const controls=el("div",{class:"history-switch",role:"group","aria-label":"Contenido del historial"});
  const questions=el("button",{},"Consultas de la sala");
  const activity=el("button",{},"Métricas");
  controls.append(questions,activity);
  const list=el("div",{class:"panel query-list",hidden:""});
  controls.hidden=true;
  let preferChat=true, lastKey;
  function display() {
    const chat=!controls.hidden && preferChat;
    list.hidden=!chat;
    report.hidden=chat;
    status.hidden=chat;
    questions.setAttribute("aria-pressed",String(chat));
    activity.setAttribute("aria-pressed",String(!chat));
  }
  questions.onclick=()=>{preferChat=true;display();};
  activity.onclick=()=>{preferChat=false;display();};
  function refresh() {
    const canShow=roomAvailable() && latest?.source==="live" && (selected===0 || selected===null);
    const turns=canShow ? (board?.responses||[]).filter(t=>t.status==="done" || t.status==="error") : [];
    const site=clusters[0]?.name;
    const multiple=selected===null && clusters.length>1;
    const key=JSON.stringify([site,multiple,turns]);
    if (key===lastKey) return;
    lastKey=key;
    controls.hidden=turns.length===0 || !site;
    const focus=[...list.children].indexOf(document.activeElement);
    list.replaceChildren();
    questions.textContent="Consultas de la sala · "+turns.length;
    for (const t of turns) {
      const button=el("button",{class:"query-row","aria-haspopup":"dialog"});
      const name=t.name.trim() || "Participante";
      const icon=el("span",{class:"query-icon","aria-hidden":"true"},Array.from(name)[0].toLocaleUpperCase("es"));
      const copy=el("span",{class:"query-copy"});
      copy.append(el("bdi",{},name),el("span",{dir:"auto"},t.prompt || "Pregunta no disponible"));
      const side=el("span",{class:"query-tokens"},t.status==="error" ? "Interrumpida" :
        t.tokens!=null ? plural(t.tokens,"token","tokens") : "");
      if (multiple) side.prepend(el("small",{},site));
      button.append(icon,copy,side,el("span",{class:"query-arrow","aria-hidden":"true"},"›"));
      button.onclick=()=>openConversation(t,site);
      list.append(button);
    }
    display();
    if (focus>=0) list.children[focus]?.focus({preventScroll:true});
  }
  showHistory.messages=refresh;
  return [controls,list];
}

// The gateway retains up to 20 receipts per cluster. Session totals may be larger.
function historyReport(receipts, names, showCluster) {
  const summary = el("div", {class:"panel history-summary"});
  const answered = receipts.filter(r => r.tokens > 0);
  const duration = r => r.ended - r.started;
  const totalSeconds = answered.reduce((n, r) => n + duration(r), 0);
  const tokens = answered.reduce((n, r) => n + r.tokens, 0);
  const metric = (name, value) => {
    const box = el("div");
    box.append(el("span", {}, name), el("b", {}, value));
    summary.append(box);
  };
  metric("Respuestas", fmt(answered.length, 0));
  metric("Tokens emitidos", fmt(tokens, 0));
  metric("Duración media", answered.length ? fmt(totalSeconds / answered.length, 1) + " s" : "—");

  const figure = el("figure");
  const bars = el("div", {class:"history-bars", "aria-hidden":"true"});
  const points = receipts.slice(-24);
  const peak = Math.max(1, ...points.map(r => r.tokens));
  for (const r of points) {
    const bar = el("i", {title:clock(r.started) + " · " + fmt(r.tokens, 0) + " tokens"});
    bar.style.height = (100 * r.tokens / peak) + "%";
    bars.append(bar);
  }
  const axis = el("div", {class:"history-axis"});
  if (points.length > 1) axis.append(el("span", {}, clock(points[0].started)));
  axis.append(el("span", {}, clock(receipts.at(-1).started)));
  figure.append(el("figcaption", {}, receipts.length>points.length ? "Tokens · últimas 24 consultas" : "Tokens por respuesta"), bars, axis);
  summary.append(figure);

  const tab = el("div", {class:"panel history-list"});
  const table = el("table", {"aria-label":"Consultas de la más reciente a la más antigua"});
  const header = table.createTHead().insertRow();
  const headers = ["Inicio", "Estado", "Duración", "Tokens emitidos", "Velocidad"];
  if (showCluster) headers.splice(1,0,"Clúster");
  for (const title of headers) {
    header.append(el("th", {scope:"col"}, title));
  }
  if (showCluster) table.classList.add("all-sites");
  const body = table.createTBody();
  const date = new Intl.DateTimeFormat("es-AR", {day:"numeric", month:"short"});
  for (const r of [...receipts].reverse()) {
    const tr = body.insertRow();
    const start = new Date(r.started * 1000);
    const when = el("time", {datetime:start.toISOString(),title:"Fin · "+clock(r.ended)}, clock(r.started));
    const state = el("span", {class:r.tokens ? "answered" : "silent"}, r.tokens ? "Completada" : "Sin salida");
    const rate = r.tokens && r.tps != null ? fmt(r.tps, 2) + " tok/s" : "—";
    const open=el("button",{class:"measurement-open","aria-label":"Ver detalle de las "+clock(r.started),"aria-haspopup":"dialog"});
    open.append(when,el("small",{},date.format(start)));
    tr.insertCell().append(open);
    tr.onclick=()=>openMeasurement(r,names[r.cluster]);
    if (showCluster) {
      const site=tr.insertCell();
      site.className="origin-site";
      site.textContent=names[r.cluster];
    }
    tr.insertCell().append(state);
    tr.insertCell().textContent = fmt(duration(r), 1) + " s";
    tr.insertCell().textContent = fmt(r.tokens, 0);
    const speed = tr.insertCell();
    speed.append(rate,el("span",{class:"query-arrow","aria-hidden":"true"},"›"));
    speed.title = "Velocidad al generar la respuesta. La duración total también incluye procesar la entrada.";
  }
  tab.append(table);
  return [summary, tab];
}

// In the global view fetch the same receipt window for each cluster, even
// if the user reached this page from a specific cluster or a filtered URL.
async function loadReceipts(indices, signal) {
  const batches = [];
  let next=0, failed=0;
  async function worker() {
    while (!signal.aborted && next < indices.length) {
      const index = indices[next++];
      const origin = projector && index !== clusterId ? directoryOrigin : "";
      const controller = new AbortController();
      const cancel = () => controller.abort();
      signal.addEventListener("abort",cancel,{once:true});
      const timeout = setTimeout(cancel,4000);
      try {
        const response = await fetch(origin+"/api/receipts?cluster="+index,
          {cache:"no-store",signal:controller.signal});
        if (!response.ok) throw Error();
        const receipts = await response.json();
        if (!Array.isArray(receipts)) throw Error();
        batches.push({index,receipts});
      } catch {
        failed++;
      } finally {
        clearTimeout(timeout);
        signal.removeEventListener("abort",cancel);
      }
    }
  }
  await Promise.all(Array.from({length:Math.min(4,indices.length)},worker));
  // Keep the record metadata with its original object. No text is inferred.
  const rows=batches.flatMap(({index,receipts})=>receipts.slice(-20).map(r=>({
    cluster:index, started:r.started, ended:r.ended, tokens:r.tokens, tps:r.tps,
    input:r.prompt_tokens,macs:Array.isArray(r.macs)?r.macs.length:null
  }))).sort((a,b)=>a.started-b.started || a.cluster-b.cluster);
  return {rows,failed};
}

function showHistory() {
  hideHistory();
  const title = el("div", {class:"flex history-title"});
  const picker = el("select", {"aria-label":"Filtrar historial por clúster",hidden:""});
  const scope = el("p", {}, "Sesión actual · actividad de las últimas 20 consultas por clúster");
  const label = el("div");
  const heading=el("div",{class:"history-heading"});
  const name=el("h2",{},"Historial");
  const allLink=el("a",{class:"global-link",href:"#historial",hidden:""},"Ver historial general →");
  heading.append(name);
  label.append(heading, scope);
  title.append(label,picker,allLink);
  const report = el("div");
  const status = el("p", {role:"status"});
  const highlights=el("div",{class:"panel history-highlights"});
  const saving=savingsCard();
  const summary=el("div",{class:"history-recent"});
  highlights.append(saving.button,summary);
  let timer, pending, last, directorySignature;
  const selected=historyCluster();
  const [switcher,conversations]=historyConversations(selected,report,status);
  $("history").replaceChildren(title,highlights,switcher,conversations,status,report);
  function stop() {
    clearTimeout(timer);
    pending?.abort();
    pending = null;
  }
  async function load() {
    stop();
    if (!clusters.length) {
      status.textContent=directoryKey ? "No hay clústeres disponibles." : "Esperando datos de los clústeres…";
      return;
    }
    const names = clusters.map(c=>c.name);
    if (selected != null && !names[selected]) {
      status.replaceChildren("Este clúster ya no está disponible. ",el("a",{href:"#historial"},"Ver historial general"));
      return;
    }
    const indices = selected == null ? names.map((name,i)=>i) : [selected];
    const task = pending = new AbortController();
    if (!last) status.textContent = "Cargando historial…";
    try {
      const {rows,failed} = await loadReceipts(indices, task.signal);
      if (pending !== task) return;
      if (failed === indices.length) throw Error();
      const key = JSON.stringify(rows);
      if (last !== key) {
        const [stats,table]=rows.length ? historyReport(rows,names,selected==null && names.length>1) : [];
        summary.replaceChildren(...(stats ? [stats] : []));
        report.replaceChildren(...(table ? [table] : []));
        last = key;
      }
      status.textContent = failed ? "Historial parcial · datos de "+(indices.length-failed)+" de "+indices.length+" clústeres." :
        rows.length ? "" : "Todavía no hay consultas finalizadas.";
    } catch {
      if (pending !== task) return;
      const retry = el("button", {}, "Reintentar");
      retry.onclick = load;
      status.replaceChildren("No se pudo actualizar el historial. ", retry);
    } finally {
      if (pending === task) timer = setTimeout(load,5000);
    }
  }
  function sync() {
    // The directory updates even if names and visible receipts stay unchanged.
    highlights.hidden=!clusters.length || (selected!=null && !clusters[selected]);
    saving.paint(historySavings(clusters,selected));
    const names=clusters.map(c=>c.name);
    const key=JSON.stringify(names);
    if (key===directorySignature) return;
    directorySignature=key;
    const scoped=selected!==null && !!names[selected];
    name.textContent=scoped ? "Historial de "+names[selected] : "Historial";
    heading.replaceChildren(name);
    if (scoped) {
      const back=$("cluster-back").cloneNode(true);
      back.removeAttribute("id");
      back.href=clusterDetailHref(selected);
      back.title="Volver a "+names[selected];
      back.setAttribute("aria-label",back.title);
      heading.prepend(back);
    }
    allLink.hidden=!scoped || names.length>1;
    picker.hidden=names.length<2;
    picker.replaceChildren();
    if (!picker.hidden) {
      picker.append(el("option",{value:""},"Todos los clústeres"),
        ...names.map((name,i)=>el("option",{value:i},name)));
      picker.value=selected==null ? "" : String(selected);
    }
    scope.textContent=scoped ? "Sesión actual · actividad de las últimas 20 consultas" : "Sesión actual · actividad de las últimas 20 consultas por clúster";
    summary.replaceChildren();
    report.replaceChildren();
    showHistory.messages();
    last=null;
    load();
  }
  picker.onchange=()=>location.hash=picker.value==="" ? "#historial" : "#historial/"+picker.value;
  showHistory.refresh=sync;
  showHistory.stop=stop;
  sync();
}

function hideHistory() {
  showHistory.stop?.();
  showHistory.stop = null;
  showHistory.refresh = null;
  showHistory.messages = null;
}

route();
const stream = new EventSource("/api/stream?cluster="+clusterId);
stream.onmessage = (e) => {
  const s=JSON.parse(e.data);
  online=true;
  if (!latest) {
    if (s.source==="live" && roomAvailable()) followRoom();
    if (s.source !== "live") $("share").hidden = true;
    followDirectory();
  }
  render(s);
};
function disconnected() {
  online=false;
  $("source").className = "badge stale";
  $("source").textContent = "Reconectando…";
  showReading("waiting", "Reconectando…");
  $("machines").classList.remove("running","drafting");
  refreshMachineDialog();
}
stream.onerror=disconnected;
window.addEventListener("resize", () => { $("tip").hidePopover?.(); if (online && latest) render(latest); });
