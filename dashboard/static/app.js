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
const STATUS = { up: "En línea", joining: "Cargando", down: "Fuera", suspect: "Sin señal", draining: "El dueño volvió" };
const OFFER = { full: "presta casi toda su memoria", light: "el dueño la está usando", none: "no presta" };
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
  return [Math.max(200, r.width), Math.max(120, r.height)];
}

// ---------- header and KPIs ----------

function renderHeader(s) {
  const [label, cls] = SOURCE[s.source] || [s.source, ""];
  // Silence is only alarming in the middle of an answer. Between prompts
  // the cluster is idle on purpose.
  const age = s.last_event_t == null ? null : s.now - s.last_event_t;
  const answering = s.request && !s.request.done;
  const stale = s.source === "live" && answering && age > 10;
  const badge = $("source");
  badge.className = `badge ${cls}${stale ? " stale" : ""}`;
  badge.textContent = stale ? `Sin datos hace ${Math.round(age)} s`
    : s.source === "live" && age == null ? "En vivo · esperando datos"
    : s.ended && s.source !== "live" ? `${label} · terminó` : label;
  if (s.invalid) badge.title = `${s.invalid} líneas inválidas ignoradas`;
  const r = s.request;
  $("config").textContent = r ? (r.k ? `K = ${r.k} · ${MODE[r.mode] || r.mode}` : "72B sin drafter") : "";
  if (r && r.model) $("model").textContent = `${r.model} · repartido entre Macs por Wi-Fi`;
}

function renderKpis(s) {
  $("rate").textContent = fmt(s.rate, 2);
  $("speedup").innerHTML = "";
  if (s.speedup) {
    const up = el("span", { class: s.speedup >= 1 ? "up" : "" }, `${fmt(s.speedup, 1)}×`);
    $("speedup").append(up, ` el 72B solo (${fmt(s.baseline_tps, 2)} tok/s)`);
  } else {
    $("speedup").textContent = s.baseline_tps ? `72B solo: ${fmt(s.baseline_tps, 2)} tok/s` : " ";
  }
  const st = s.stats;
  $("acceptance").textContent = pct(st.acceptance);
  $("acceptance-note").textContent = st.drafted ? `${st.accepted} de ${st.drafted} propuestos` : " ";
  $("per-verify").textContent = fmt(st.tokens_per_verification, 2);
  const up = s.nodes.filter((n) => n.status === "up").length;
  $("online").textContent = s.nodes.length ? `${up} / ${s.nodes.length}` : "—";
  const holes = s.coverage.holes.reduce((a, [x, y]) => a + y - x, 0);
  const cov = s.coverage;
  $("online-note").textContent = holes ? `faltan ${holes} capas del 72B`
    : cov.loading ? `cargando ${cov.loading} de ${cov.total} capas`
    : cov.total ? `las ${cov.total} capas cubiertas` : " ";
  $("last").textContent = fmt(st.last_tps, 2);
  $("last-note").textContent = st.completed
    ? `${plural(st.completed, "respuesta", "respuestas")} · ${plural(st.prefetched, "rama usada", "ramas usadas")}`
    : " ";
}

// ---------- tok/s over time ----------

let chartHover = null;
function renderChart(s) {
  const box = $("chart");
  const [w, h] = size(box);
  const m = { l: 44, r: 16, t: 12, b: 26 };
  const pts = s.series;
  const t0 = pts[0][0], t1 = pts[pts.length - 1][0];
  const ymax = Math.max(4, s.baseline_tps || 0, ...pts.map((p) => p[1])) * 1.15;
  const x = (t) => m.l + ((t - t0) / (t1 - t0)) * (w - m.l - m.r);
  const y = (v) => h - m.b - (v / ymax) * (h - m.t - m.b);
  const svg = el("svg:svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Tokens por segundo en el tiempo" });

  // About four gridlines at a round step: 1, 2, 5, 10, 20, 50...
  const raw = ymax / 4, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((f) => f * mag).find((v) => v >= raw);
  for (let v = 0; v <= ymax; v += step) {
    svg.append(el("svg:line", { x1: m.l, x2: w - m.r, y1: y(v), y2: y(v), stroke: v ? "var(--grid)" : "var(--axis)", "stroke-width": 1 }));
    svg.append(el("svg:text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end", class: "axis-text" }, fmt(v, 0)));
  }
  for (let ago = 90; ago >= 0; ago -= 30) {
    svg.append(el("svg:text", { x: x(t1 - ago), y: h - 6, "text-anchor": ago ? "middle" : "end", class: "axis-text" }, ago ? `−${ago} s` : "ahora"));
  }
  if (s.baseline_tps) {
    const yb = y(s.baseline_tps);
    svg.append(el("svg:line", { x1: m.l, x2: w - m.r, y1: yb, y2: yb, stroke: "var(--text-secondary)", "stroke-dasharray": "6 5", "stroke-width": 1.5 }));
    svg.append(el("svg:text", { x: m.l + 8, y: yb - 6, class: "axis-text" }, `72B solo · ${fmt(s.baseline_tps, 2)}`));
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

// ---------- cluster: layer map and node list ----------

function renderLayers(s) {
  const box = $("layers");
  const total = s.coverage.total;
  if (!total) { box.replaceChildren(); return; }
  const w = size(box)[0], h = 64, barY = 6, barH = 30;
  const x = (layer) => (layer / total) * w;
  const svg = el("svg:svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Capas del 72B por Mac" });
  const defs = el("svg:defs");
  const hatch = el("svg:pattern", { id: "hole", width: 8, height: 8, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" });
  hatch.append(el("svg:rect", { width: 8, height: 8, fill: "rgba(220,60,61,0.18)" }), el("svg:line", { x1: 0, y1: 0, x2: 0, y2: 8, stroke: "var(--critical)", "stroke-width": 3 }));
  const loading = el("svg:pattern", { id: "loading", width: 10, height: 10, patternUnits: "userSpaceOnUse", patternTransform: "rotate(135)" });
  loading.append(el("svg:line", { x1: 0, y1: 0, x2: 0, y2: 10, stroke: "rgba(255,255,255,0.35)", "stroke-width": 4 }));
  defs.append(hatch, loading);
  svg.append(defs);
  svg.append(el("svg:rect", { x: 0, y: barY, width: w, height: barH, rx: 4, fill: "#262626" }));
  for (const n of s.nodes.filter((n) => n.layers)) {
    const [a, b] = n.layers;
    const attrs = { x: x(a) + 1, y: barY, width: Math.max(2, x(b) - x(a) - 2), height: barH, rx: 4 };
    if (n.status === "down") continue;
    svg.append(el("svg:rect", { ...attrs, fill: colorOf(n.id), opacity: n.status === "up" ? 1 : 0.5 }));
    if (n.status === "joining") svg.append(el("svg:rect", { ...attrs, fill: "url(#loading)" }));
    if (x(b) - x(a) > 8 * n.label.length + 16) svg.append(el("svg:text", { x: x(a) + 8, y: barY + 20, class: "label-text", fill: "#fff" }, n.label));
  }
  for (const [a, b] of s.coverage.holes) {
    svg.append(el("svg:rect", { x: x(a) + 1, y: barY, width: Math.max(2, x(b) - x(a) - 2), height: barH, rx: 4, fill: "url(#hole)" }));
    const warn = `⚠ ${layerText([a, b])} sin Mac`;
    if (x(b) - x(a) > 8 * warn.length + 16) svg.append(el("svg:text", { x: x(a) + 8, y: barY + 20, class: "label-text" }, warn));
  }
  const ticks = [0, ...s.nodes.filter((n) => n.layers).map((n) => n.layers[1])];
  for (const t of [...new Set(ticks)]) {
    svg.append(el("svg:text", { x: Math.min(Math.max(x(t), 6), w - 6), y: h - 6, "text-anchor": t === 0 ? "start" : t === total ? "end" : "middle", class: "axis-text" }, t === total ? `${t} capas` : String(t)));
  }
  box.replaceChildren(svg);
}

// Rows are kept per Mac and updated in place, so a status change can play
// its highlight once instead of restarting on every snapshot.
const nodeRows = new Map();
function renderNodes(s) {
  const list = $("nodes");
  const items = s.nodes.map((n) => {
    let row = nodeRows.get(n.id);
    if (!row) {
      const li = el("li", { class: "node" });
      const sw = el("span", { class: "swatch" });
      sw.style.background = colorOf(n.id);
      const name = el("div", { class: "name" }), job = el("span", { class: "job" });
      const pill = el("span", { class: "pill" });
      const detail = el("div", { class: "detail" });
      detail.append(pill, job);
      const text = el("div");
      text.append(name, detail);
      li.append(sw, text);
      row = { li, name, job, pill, status: null };
      nodeRows.set(n.id, row);
    }
    const f = (s.fleet || {})[n.id];
    const offer = f && f.offer ? ` · ${OFFER[f.offer] || f.offer}${f.memory_gb ? ` (${fmt(f.memory_gb, 1)} GB)` : ""}` : "";
    const job = (n.layers ? `${ROLE[n.role]} · ${layerText(n.layers)}` : ROLE[n.role] || n.role) + offer;
    row.name.textContent = n.label;
    row.job.textContent = job;
    row.pill.className = `pill ${n.status}`;
    row.pill.textContent = STATUS[n.status];
    if (row.status !== n.status) {
      row.li.className = `node ${n.status}`;
      if (row.status !== null) {
        row.li.style.setProperty("--flash", n.status === "down" ? "var(--critical)" : n.status === "up" ? "var(--good)" : "var(--warning)");
        void row.li.offsetWidth; // restart the CSS animation
        row.li.classList.add("flash");
      }
      row.status = n.status;
    }
    return row.li;
  });
  // Re-inserting an element restarts its animation, so only reorder on change.
  const same = items.length === list.children.length && items.every((li, i) => list.children[i] === li);
  if (!same) list.replaceChildren(...items);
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
    chip.append(sw, `${m.label} · ${m.layers ? layerText(m.layers) : ROLE[m.role]} · `,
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
    svg.append(el("svg:text", { x: 0, y: yy + lane / 2 + 5, class: "label-text", opacity: n.status === "down" ? 0.45 : 1 }, n.label.length > 18 ? n.label.slice(0, 17) + "…" : n.label));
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
  const words = { joining: "se está sumando", up: "en línea", down: "salió",
                  suspect: "dejó de responder", draining: "volvió a ser de su dueño" };
  const items = [...s.log].reverse().slice(0, 6).map((e) => {
    const li = el("li", e.kind === "failover" ? { class: "failover" } : {});
    const text = e.kind === "failover"
      ? `${e.label} salió en el token ${e.at_token}: la respuesta siguió en ${fmt(e.gap_s, 1)} s`
      : `${e.label} ${words[e.status] || e.status}`;
    li.append(el("time", {}, clock(e.t)), text);
    return li;
  });
  $("log").replaceChildren(...items);
  renderFailover(s);
}

// The demo moment: a Mac left mid-answer and the answer kept going.
function renderFailover(s) {
  const box = $("failover");
  if (!box) return;
  const last = (s.failovers || []).at(-1);
  const fresh = last && s.now - last.t < 20;
  box.hidden = !fresh;
  if (fresh) {
    const who = last.lost.map((id) => (s.nodes.find((n) => n.id === id) || { label: id }).label).join(", ");
    const label = (id) => (s.nodes.find((n) => n.id === id) || { label: id }).label;
    const plan = (last.plan || "").split(" ").map((part) => {
      const [id, range] = part.split(":");
      return id === "drafter" ? `${label(range)} propone` : `${label(id)} ${range}`;
    }).join(" · ");
    box.textContent = `Se fue ${who} en el token ${last.at_token}. Nuevo reparto: ${plan}. ` +
      `La respuesta siguió en ${fmt(last.gap_s, 1)} s, sin errores para el usuario.`;
  }
}

// ---------- wiring ----------

let latest = null;
function render(s) {
  latest = s;
  renderHeader(s);
  renderKpis(s);
  renderChart(s);
  renderLayers(s);
  renderNodes(s);
  renderTokens(s);
  renderReceipt(s);
  renderActivity(s);
  renderLog(s);
}

function connect() {
  const stream = new EventSource("/api/stream");
  stream.onmessage = (e) => render(JSON.parse(e.data));
  stream.onerror = () => {
    const badge = $("source");
    badge.className = "badge stale";
    badge.textContent = "Reconectando…";
  };
}
window.addEventListener("resize", () => latest && render(latest));
connect();
