// Run from the repository root with node --test tests/dashboard.test.mjs.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { setImmediate } from "node:timers/promises";
import vm from "node:vm";

const read = path => readFileSync(new URL("../" + path, import.meta.url), "utf8");

// The browser bundle marks its pure reducers so they can run without a DOM.
const app = read("dashboard/static/app.js");
new vm.Script(app, { filename: "app.js" });
const reducers = Array.from(app.matchAll(/^\/\/ BEGIN (.+)\n([\s\S]*?)^\/\/ END \1$/gm), m => m[2]);
const { globalMetrics, historySavings, mergeHistory, rankingRows, chatTurns, flowActive } =
  vm.runInNewContext('"use strict";\n' + reducers.join("\n") +
    "\n({ globalMetrics, historySavings, mergeHistory, rankingRows, chatTurns, flowActive })");

test("session savings use total API cost and honor the first cluster filter", () => {
  const data = [
    { active: true, macs: 3, tokens: 40, answers: 25, costs: { answers: 25, api: 8, electricity: 2 } },
    { active: false, macs: 0, tokens: 20, answers: 2, costs: { answers: 2, api: 2, electricity: 3 } },
  ];
  const totals = globalMetrics(data);
  assert.deepEqual([totals.active, totals.devices, totals.tokens], [1, 3, 60]);
  const all = historySavings(data, null);
  assert.deepEqual([all.answers, all.delta, all.percent], [27, 5, 50]);
  assert.equal(historySavings(data, 0).percent, 75);
  assert.equal(historySavings(data, 1).percent, -50);
  data[0].costs.electricity = 4;
  assert.equal(historySavings(data, null).percent, 30);
});

test("missing costs never count as free inference", () => {
  const data = [
    { answers: 3, costs: { answers: 3, api: 4, electricity: 1 } },
    { answers: 2, costs: { answers: 2, api: 3, electricity: null } },
    { answers: 1 },
  ];
  const all = historySavings(data, null);
  assert.deepEqual([all.answers, all.excluded, all.partial, all.percent], [3, 3, true, 75]);
  assert.equal(historySavings(data, 0).partial, false);
  assert.equal(historySavings(data, 1).percent, null);
  assert.equal(historySavings([], null).percent, null);
});

test("history keeps 20 receipts per cluster, including simultaneous responses, without chat text", () => {
  const receipts = Array.from({ length: 24 }, (_, started) => ({
    started, ended: started + 1, tokens: 4, tps: 4, prompt: "private", reply: "private",
  }));
  const rows = structuredClone(mergeHistory([{ index: 1, receipts }, { index: 0, receipts: [receipts[4]] }]));
  assert.equal(rows.length, 21);
  assert.deepEqual(rows[0], { cluster: 0, started: 4, ended: 5, tokens: 4, tps: 4 });
  assert.deepEqual(rows[1], { ...rows[0], cluster: 1 });
  assert.equal(rows.at(-1).started, 23);
  assert.equal(chatTurns({ receipts }).length, 0);
});

test("the chat updates a streaming answer while the ranking only counts confirmed tokens", () => {
  const turn = { name: "A", prompt: "<example>", reply: "Par", status: "running", tokens: 0, estimated: 99 };
  const room = { responses: [turn], ranking: [{ ...turn, active: true }, { name: "B", tokens: 4 }] };
  assert.deepEqual(structuredClone(chatTurns(room)), [turn]);
  const scores = structuredClone(rankingRows(room));
  assert.equal(scores[0].name, "B");
  assert.deepEqual(scores[1], { name: "A", active: true, queued: false, tokens: 0, answers: 0 });
  Object.assign(turn, { status: "done", reply: "Paris", tokens: 2 });
  assert.deepEqual(structuredClone(chatTurns(room)), [turn]);
});

test("the transfer animation requires live work, coverage and reachable machines", () => {
  const nodes = [{ status: "up" }, { status: "up" }];
  const state = { source: "live", coverage: { total: 80, holes: [] }, now: 10, last_event_t: 9 };
  assert.equal(flowActive(state, true, nodes, { waiting: 2 }), false);
  assert.equal(flowActive(state, true, nodes, { running_count: 1 }), true);
  state.request = { done: false };
  assert.equal(flowActive(state, true, nodes), true);
  assert.equal(flowActive(state, false, nodes), false);
  assert.equal(flowActive({ ...state, now: 30 }, true, nodes), false);
  state.coverage.holes.push([10, 20]);
  assert.equal(flowActive(state, true, nodes), false);
});

test("the projection loads the room QR and shows the leaderboard without standalone board controls", async () => {
  const html = read("demo_lan/static/stage.html");
  function element() {
    return {
      children: [], classList: { toggle() {} },
      append(child) { this.children.push(child); },
      replaceChildren(...items) { this.children = items; },
    };
  }
  const ids = new Map(Array.from(html.matchAll(/\bid="([^"]+)"/g), ([, id]) => [id, element()]));
  const image = {};
  ids.get("join-link").querySelector = () => image;
  const snapshot = { players: 1, answers: 2, tokens: 12, waiting: 0, ranking: [{ name: "A", tokens: 12 }] };
  const invitation = { url: "https://example.invalid/" };
  const responses = new Map([["/invitation", invitation], ["/results?v=-1", snapshot]]);
  vm.runInNewContext(read("demo_lan/static/board.js"), {
    document: { getElementById: id => ids.get(id), createElement: element, querySelector: element },
    location: { pathname: "/oficina", search: "" }, URLSearchParams, AbortController,
    fetch: async path => ({ ok: responses.has(path), json: () => responses.get(path) }),
    setTimeout() {}, clearTimeout() {}, // Stop after the first update.
  });
  await setImmediate();
  assert.equal(ids.get("join-link").href, invitation.url);
  assert.match(image.src, /^\/qr\.png\?/);
  assert.equal(ids.get("total").textContent, "12");
  const [leader] = ids.get("ranking").children;
  assert.deepEqual(leader.children.map(cell => cell.textContent), ["01", "A", "12"]);
});
