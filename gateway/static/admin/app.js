// Admin panel of the office gateway. Plain DOM, no framework, no build step.
// Every value from the server is written with textContent, never as HTML.
"use strict";

const KEY_STORAGE = "office-admin-key";
const REFRESH_MS = 5000;
const STATES = {
  lending: "Prestando",
  idle: "Libre, en espera",
  owner_working: "Dueño trabajando",
  suspect: "Sin señal",
  offline: "Desconectada",
};
const KEY_STATES = {
  active: "Activa", revoked: "Revocada", reissuing: "Clave en camino", pending: "Pendiente",
};
const ROLES = { stage: "Etapa", drafter: "Drafter", standby: "En espera" };
const STATUS = { done: "Lista", failed: "Falló", cancelled: "Cancelada" };

const $ = (id) => document.getElementById(id);
const fmt = new Intl.NumberFormat("es-AR");
let days = 1;
let usageSort = { key: "tokens", dir: -1 };
let lastUsage = null;
let timer = null;

// -- helpers ----------------------------------------------------------------

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const child of children) if (child != null) node.append(child);
  return node;
}

function cell(text, cls) {
  return el("td", { class: cls || "", text: text == null || text === "" ? "—" : String(text) });
}

function num(value) {
  return cell(fmt.format(value || 0), "num");
}

function pill(state, labels) {
  return el("span", { class: `pill ${state}`, text: labels[state] || state });
}

function ago(t) {
  if (!t) return "—";
  const s = Math.max(0, Date.now() / 1000 - t);
  if (s < 10) return "ahora";
  if (s < 60) return `hace ${Math.round(s)} s`;
  if (s < 3600) return `hace ${Math.round(s / 60)} min`;
  if (s < 86400) return `hace ${Math.round(s / 3600)} h`;
  return `hace ${Math.round(s / 86400)} d`;
}

function duration(seconds) {
  if (!seconds) return "—";
  if (seconds < 3600) return `${Math.max(1, Math.round(seconds / 60))} min`;
  return `${(seconds / 3600).toFixed(1)} h`;
}

function rate(value) {
  return cell(value == null ? "—" : value.toFixed(1), "num");
}

function seconds(value) {
  return cell(value == null ? "—" : `${value.toFixed(1)} s`, "num");
}

function clock(t) {
  return new Date(t * 1000).toLocaleTimeString("es-AR", { hour: "2-digit", minute: "2-digit" });
}

function fill(tbody, rows, columns) {
  tbody.replaceChildren(...(rows.length ? rows : [
    el("tr", {}, el("td", { class: "empty", colspan: String(columns), text: "Sin datos todavía" })),
  ]));
}

// -- API ------------------------------------------------------------------------

class Unauthorized extends Error {}

async function api(path, options = {}) {
  const key = sessionStorage.getItem(KEY_STORAGE);
  const response = await fetch(path, {
    ...options,
    headers: { Authorization: `Bearer ${key}`, ...(options.headers || {}) },
    cache: "no-store",
  });
  if (response.status === 401) throw new Unauthorized();
  const body = await response.json();
  if (!response.ok) throw new Error(body.error ? body.error.message : `HTTP ${response.status}`);
  return body;
}

// -- rendering --------------------------------------------------------------------

function renderLegend() {
  $("legend").replaceChildren(...Object.keys(STATES).map((s) => pill(s, STATES)));
}

function renderFleet(nodes, people) {
  const byNode = new Map();
  for (const p of people) if (p.node_id) byNode.set(p.node_id, p);
  const rows = [];
  for (const n of nodes) {
    const person = byNode.get(n.id);
    byNode.delete(n.id);
    rows.push(fleetRow(person, n));
  }
  // People without a Mac on the list: keys given by hand, or a Mac never seen.
  for (const p of people) if (!p.node_id || byNode.has(p.node_id)) rows.push(fleetRow(p, null));
  fill($("fleet").tBodies[0], rows, 11);
}

function fleetRow(person, node) {
  const role = node ? (ROLES[node.role] || node.role) +
    (node.layers ? ` ${node.layers[0]}–${node.layers[1] - 1}` : "") : "—";
  const actions = el("div", { class: "actions" });
  // A Mac whose stage failed waits out its quarantine; an admin may bring it back now.
  if (node && node.live && node.membership === "gone") {
    actions.append(el("button", { type: "button", text: "Reactivar",
      onclick: () => act(`/api/admin/nodes/${encodeURIComponent(node.id)}/revive`,
        `¿Reactivar ${node.label}?`) }));
  }
  if (person && person.status === "pending") {
    actions.append(el("button", { type: "button", class: "primary", text: "Aprobar",
      onclick: () => act(`/api/admin/people/${encodeURIComponent(person.id)}/approve`,
        `¿Aprobar a ${person.name} (${person.node_label || "su Mac"})? Su Mac recibe su clave.`) }));
  }
  if (person && person.status === "revoked" && person.node_id) {
    actions.append(el("button", { type: "button", text: "Reactivar clave",
      onclick: () => act(`/api/admin/people/${encodeURIComponent(person.id)}/approve`,
        `¿Reactivar a ${person.name}? Su Mac recibe una clave nueva.`) }));
  }
  if (person && person.status !== "revoked") {
    actions.append(el("button", { type: "button", class: "danger", text: "Revocar",
      onclick: () => act(`/api/admin/people/${encodeURIComponent(person.id)}/revoke`,
        `¿Revocar la clave de ${person.name}? Deja de funcionar al instante.`) }));
  }
  if (person && person.node_id && person.status === "active") {
    actions.append(el("button", { type: "button", text: "Reemitir",
      onclick: () => act(`/api/admin/people/${encodeURIComponent(person.id)}/reissue`,
        `¿Reemitir la clave de ${person.name}? La actual deja de funcionar y su Mac recibe una nueva.`) }));
  }
  return el("tr", {},
    cell(person ? person.name : (node && node.static ? "Mac de la oficina" : "Sin dueño"),
      person ? "" : "muted"),
    cell(person && person.team),
    cell(node ? node.label : person && person.node_label),
    el("td", {}, node ? pill(node.state, STATES)
      : el("span", { class: "muted", text: "Sin Mac con agente" })),
    cell(node ? ago(node.last_seen) : "—"),
    cell(node && node.memory_gb ? `${node.memory_gb} GB` : "—", "num"),
    cell(role),
    cell(node && node.reason, "muted reason"),
    num(person ? person.tokens_today : 0),
    el("td", {}, person ? pill(person.status, KEY_STATES) : document.createTextNode("—")),
    el("td", {}, actions));
}

function renderUsage(usage) {
  lastUsage = usage;
  const rows = [...usage.people].sort((a, b) => {
    const x = a[usageSort.key] ?? -1, y = b[usageSort.key] ?? -1;
    return (typeof x === "number" ? x - y : String(x || "").localeCompare(String(y || ""))) *
      usageSort.dir;
  });
  fill($("usage-people").tBodies[0], rows.map((r) => el("tr", {},
    cell(r.name), cell(r.team), num(r.tokens), num(r.requests), num(r.failures),
    num(r.failovers), rate(r.tok_s))), 7);
  for (const th of $("usage-people").tHead.rows[0].cells) {
    th.setAttribute("aria-sort", th.dataset.key === usageSort.key
      ? (usageSort.dir > 0 ? "ascending" : "descending") : "none");
  }
  const top = usage.people.slice(0, 10);
  const max = Math.max(1, ...top.map((r) => r.tokens));
  $("usage-bars").replaceChildren(...(top.length ? top.map((r) => {
    const fillBar = el("div", { class: "fill" });
    fillBar.style.width = `${(100 * r.tokens) / max}%`;
    return el("div", { class: "bar" }, el("span", { class: "label", text: r.name }),
      el("div", { class: "track" }, fillBar),
      el("span", { class: "amount", text: fmt.format(r.tokens) }));
  }) : [el("p", { class: "empty", text: "Sin consumo en el período" })]));
  fill($("usage-teams").tBodies[0], usage.teams.map((t) => el("tr", {},
    cell(t.name), num(t.tokens), num(t.requests), num(t.failures), rate(t.tok_s),
    seconds(t.wait_s), seconds(t.max_wait_s),
    cell(t.tokens_per_day ? fmt.format(t.tokens_per_day) : "—", "num"))), 8);
}

function renderContribution(nodes) {
  fill($("contrib").tBodies[0], nodes.map((n) => el("tr", {},
    cell(n.label), cell(n.owner ? n.owner.name : "—", n.owner ? "" : "muted"),
    num(n.today.tokens), num(n.week.tokens), cell(duration(n.week.online_s), "num"),
    cell(duration(n.week.lending_s), "num"))), 6);
}

function renderActivity(activity) {
  fill($("answers").tBodies[0], activity.answers.map((a) => el("tr", {},
    cell(clock(a.t)), cell(a.name || (a.person ? a.person : "Clave del equipo"),
      a.name ? "" : "muted"),
    cell(a.team), cell(a.model), num(a.prompt_tokens + a.completion_tokens), rate(a.tok_s),
    seconds(a.wait_s), cell(STATUS[a.status] || a.status), num(a.failovers),
    cell(a.served_by.join(", "), "muted"))), 10);
  $("failovers").replaceChildren(...(activity.failovers.length ? activity.failovers.slice().reverse()
    .map((f) => el("li", { text: `Se perdió ${f.lost.join(", ") || "una Mac"} en el token ` +
      `${f.at_token}; siguió en ${f.gap_s} s con ${f.plan}` })) :
    [el("li", { class: "empty", text: "Ninguno desde que arrancó el gateway" })]));
  const current = activity.current;
  $("current").textContent = current
    ? `Respondiendo ahora: ${current.team} (${current.tokens} tokens). En cola: ${activity.queue}.`
    : `Sin respuestas en curso. En cola: ${activity.queue}.`;
  const plan = activity.plan;
  $("k-model").textContent = plan ? plan.model : "Sin cargar";
  $("k-plan").textContent = plan
    ? plan.stages.map((s) => `${s.node} ${s.start}–${s.stop - 1}`).join(" · ") +
      (plan.drafter ? ` · drafter ${plan.drafter}` : "")
    : "ningún modelo entra en las Macs conectadas";
  const audit = activity.audit;
  $("k-audit").textContent = audit.intact ? "Íntegra" : "Alterada";
  $("k-audit").style.color = audit.intact ? "var(--good)" : "var(--critical)";
  $("k-audit-note").textContent = audit.intact
    ? `${fmt.format(audit.records)} registros encadenados` : audit.problem;
}

function renderPending(people) {
  const pending = people.filter((p) => p.status === "pending");
  $("pending").hidden = !pending.length;
  $("pending").textContent = pending.length === 1
    ? `${pending[0].name} espera tu aprobación para usar la IA.`
    : `${pending.length} personas esperan tu aprobación para usar la IA.`;
}

function renderKpis(nodes, usageToday) {
  const online = nodes.filter((n) => n.state !== "offline").length;
  const lending = nodes.filter((n) => n.state === "lending");
  $("k-online").textContent = `${online} / ${nodes.length}`;
  $("k-online-note").textContent = `${nodes.filter((n) => n.state === "owner_working").length} con su dueño trabajando`;
  $("k-lending").textContent = String(lending.length);
  $("k-lending-note").textContent =
    `${lending.reduce((sum, n) => sum + n.memory_gb, 0).toFixed(0)} GB de memoria en uso`;
  const total = usageToday.teams.reduce((sum, t) => sum + t.tokens, 0);
  $("k-tokens").textContent = fmt.format(total);
  $("k-tokens-note").textContent = `${usageToday.people.length} personas o servicios`;
}

// -- loop ------------------------------------------------------------------------

async function refresh() {
  try {
    const [people, nodes, usage, activity, today] = await Promise.all([
      api("/api/admin/people"), api("/api/admin/nodes"), api(`/api/admin/usage?days=${days}`),
      api("/api/admin/activity"),
      days === 1 ? null : api("/api/admin/usage?days=1"),
    ]);
    renderFleet(nodes.nodes, people.people);
    renderPending(people.people);
    renderUsage(usage);
    renderContribution(nodes.nodes);
    renderActivity(activity);
    renderKpis(nodes.nodes, today || usage);
    setStatus("live", `En vivo · ${clock(Date.now() / 1000)}`);
  } catch (err) {
    if (err instanceof Unauthorized) return logout("La clave no es válida");
    setStatus("stale", "Sin conexión con el gateway");
  }
}

function setStatus(kind, text) {
  $("status").className = `badge ${kind}`;
  $("status").textContent = text;
}

async function act(path, question) {
  if (!window.confirm(question)) return;
  try {
    await api(path, { method: "POST" });
  } catch (err) {
    if (err instanceof Unauthorized) return logout("La clave no es válida");
    window.alert(`No se pudo: ${err.message}`);
  }
  refresh();
}

function start() {
  $("login").hidden = true;
  $("app").hidden = false;
  $("logout").hidden = false;
  refresh();
  clearInterval(timer);
  timer = setInterval(refresh, REFRESH_MS);
}

function logout(message) {
  sessionStorage.removeItem(KEY_STORAGE);
  clearInterval(timer);
  $("app").hidden = true;
  $("logout").hidden = true;
  $("login").hidden = false;
  $("login-error").textContent = message || "";
  setStatus("", "Sin conectar");
}

$("login-form").addEventListener("submit", (event) => {
  event.preventDefault();
  sessionStorage.setItem(KEY_STORAGE, $("admin-key").value.trim());
  $("admin-key").value = "";
  start();
});
$("logout").addEventListener("click", () => logout());
for (const button of document.querySelectorAll(".segmented button")) {
  button.addEventListener("click", () => {
    days = Number(button.dataset.days);
    for (const b of document.querySelectorAll(".segmented button")) {
      b.setAttribute("aria-pressed", String(b === button));
    }
    refresh();
  });
}
for (const th of $("usage-people").tHead.rows[0].cells) {
  th.addEventListener("click", () => {
    usageSort = { key: th.dataset.key, dir: usageSort.key === th.dataset.key ? -usageSort.dir : -1 };
    if (lastUsage) renderUsage(lastUsage);
  });
}
renderLegend();
if (sessionStorage.getItem(KEY_STORAGE)) start();
