"""The agents of the chat page (web/agents.js) and the compaction of long chats (web/compact.js) together with the page's own line of jobs and its loop of replies, taken out of app.js as they are. Only the model is a stand-in:
it follows a script. Needs node; without it nothing is tested."""
import os, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); NODE = shutil.which("node")
if not NODE: print("skipped: node is not installed"); sys.exit(0)
app = open(os.path.join(HERE, "web", "app.js"), encoding="utf8").read().replace("\r\n", "\n"); cut = lambda a, b: app[app.index(a):app.index(b, app.index(a))]
REAL = cut("const jobs = []; let working", "function jobsMoved()") + cut("const Waiting = (() => {", "function showWaiting()") + cut("function said(c, x, steer)", "function say(x)") + cut("async function reply(back", "// What the model is sent")
JS = r"""
const assert = require("assert"), none = () => {}, node = () => new Proxy(none, { get: (t, k) => k === "contains" ? () => false : k === "querySelector" ? () => null : k === Symbol.toPrimitive ? () => "" : node(), set: () => true, apply: () => node() });
const $ = node, el = node, kept = {}, store = { get: (k, d) => kept[k] ?? d, set: (k, v) => { kept[k] = v; } }, settings = { ws: true }, space = { folder: "x" }, mcpTools = () => [], talks = m => !m.paints, notice = t => { throw new Error(t); };
const state = { model: "big", models: [{ id: "big" }, { id: "fast" }, { id: "painter", paints: true }] }, wanted = () => store.get("model", "") || state.model, Keep = { save: none, whole: async () => {} }, Beside = { tell: () => 0 }, jobsMoved = none, showWaiting = none, list = none, save = none, fill = none, message = node, tools = none;
let chats = [], chat = null, script = {}, order = []; const open = c => { chat = c; };
const useTool = (c, m, k, stop) => Agents.use(c, m, k, stop);
// What a model "writes": script[name] is a list of steps; each is a text, [tool, args] or a function of the chat.
const num = String, markdown = node, toast = none; let sent = [];
async function turn(c, stop, back, other) {
  sent.push(Compact.view(other?.msgs || c.msgs));
  if (other) { const s = (script.handoff || ["DOC"]).shift(), m = { role: "assistant", content: s, handoff: other.handoff, ...(s === "" ? { error: "no room" } : {}) }; c.msgs.push(m); return m; }
  await new Promise(ok => setTimeout(ok, 2)); if (stop.signal.aborted) { const m = { role: "assistant", content: "half", stats: "Stopped" }; c.msgs.push(m); return m; }
  const name = c.agent ? c.agent.name : "lead"; state.model = stop.model; order.push(name); assert.equal(working, stop, "only one at a time"); let s = (script[name] || []).shift() ?? "ok"; if (typeof s === "function") s = s(c);
  const m = typeof s === "string" ? { role: "assistant", content: s, think: "thinking of " + s } : { role: "assistant", content: "", calls: [s].map(([name, args]) => ({ id: "c" + order.length, name, args })) }; if (script.used) m.used = script.used.shift(); c.msgs.push(m); return m;
}
"""
TEST = r"""
const calm = async () => { for (let quiet = 0, n = 0; quiet < 5; n++) { assert(n < 400, "it never ends"); await new Promise(ok => setTimeout(ok, 5)); quiet = jobs.length ? 0 : quiet + 1; } };
const begin = async (s, text = "go") => { script = s; order = []; chats = [chat = { id: "lead-1", title: "t", msgs: [] }]; said(chat, { content: text }); reply(); await calm(); return chat; };
const results = c => c.msgs.filter(m => m.role === "tool").map(m => m.content), users = c => c.msgs.filter(m => m.role === "user"), TASK = "Write the file a.py and test it well.", start = (name, more) => ["start_agent", { name, task: TASK, ...more }];
const agent = n => chats.find(c => c.agent?.name === n);
(async () => {
  let c = await begin({ lead: [start("One"), start("two", { model: "fast" }), "both started", "all done"], one: ["report one"], two: ["report two"] });
  assert.deepEqual(order, ["lead", "lead", "lead", "one", "two", "lead"]); const r = users(c).at(-1); assert(r.from === "agents" && r.content.includes("report one") && r.content.includes("report two")); assert.equal(c.msgs.at(-1).content, "all done");
  assert.equal(users(agent("one")).length, 1); assert(agent("one").msgs[0].content.includes(TASK)); assert(!JSON.stringify(agent("one").msgs).includes('"go"'), "an empty context"); assert.equal(agent("two").agent.model, "fast"); assert.equal(Agents.modelOf(c), "big", "the lead keeps its model");

  c = await begin({ lead: [start("a1"), start("a2"), start("a3"), start("a4"), start("a5"), start("a1"), start("lead"), start("x", { task: "short" }), start("y", { model: "painter" }), "end", "fin"] });
  const t = results(c); assert(/4 agents are at work/.test(t[4])); assert(/already an agent/.test(t[5])); assert(/needs a name/.test(t[6])); assert(/too short/.test(t[7])); assert.equal(chats.length, 5); assert(/4 agents/.test(t[8]) || /no model/.test(t[8]));

  // an agent cannot start agents; one asks the other, waits, and goes on with the answer; the lead hears once
  c = await begin({ lead: [start("one"), start("two"), "s", "fin"], one: [start("three"), ["message_agent", { to: "two", text: "Please add f() to b.py", wait: true }], x => { assert(/added f/.test(results(x).at(-1))); return "one done"; }], two: ["two done", ["message_agent", { to: "one", text: "added f to b.py" }], "two done again"] });
  assert(/Agents cannot start/.test(results(agent("one"))[0])); assert.equal(users(c).length, 2); assert(users(agent("two")).some(m => m.from === "one")); assert.equal(c.msgs.at(-1).content, "fin");

  // the lead waits for an agent: it gets its last words, and no second report
  c = await begin({ lead: [start("one"), ["message_agent", { to: "one", text: "how is it?", wait: true }], x => { assert(/fine/.test(results(x).at(-1)), results(x).at(-1)); return "fin"; }], one: ["it is fine", "it is fine"] }); assert.equal(users(c).length, 1); assert.equal(c.msgs.at(-1).content, "fin");

  // whoever is waited for goes first, then the one whose model is loaded
  c = await begin({ lead: [start("slow", { model: "fast" }), start("two"), start("three"), ["message_agent", { to: "three", text: "ready?", wait: true }], "s", "fin"] }); assert.deepEqual(order.slice(0, 10), ["lead", "lead", "lead", "lead", "three", "three", "lead", "two", "slow", "lead"], order.join());

  // another one's report does not end the wait
  c = await begin({ lead: [start("one"), start("two"), ["message_agent", { to: "one", text: "q", wait: true }], x => { assert(/the answer/.test(results(x).at(-1)), results(x).at(-1)); assert(users(x).at(-1).content.includes("two is done")); return "fin"; }], one: [["message_agent", { to: "two", text: "q2", wait: true }], "the answer"], two: ["two is done", "two is done"] }); assert.equal(c.msgs.at(-1).content, "fin");

  // both wait for each other, and it still comes to an end
  c = await begin({ lead: [start("one"), start("two"), "s", "fin"], one: [["message_agent", { to: "two", text: "1", wait: true }], "one done"], two: [["message_agent", { to: "lead", text: "2", wait: true }], "two done"] }); assert.equal(c.msgs.at(-1).content.length > 0, true); assert(!jobs.length && !working);
  c = await begin({ lead: [start("one"), ["message_agent", { to: "one", text: "q", wait: true }], "s", "fin"], one: [["message_agent", { to: "lead", text: "q back", wait: true }], "one done"] }); assert(!jobs.length);

  // the log: thoughts are in it, and it can be searched
  c = await begin({ lead: [start("one"), "s", ["agent_log", {}], ["agent_log", { agent: "one", find: "THINKING" }], ["agent_log", { agent: "one", from: -1 }], ["agent_log", { agent: "nobody" }], ["message_agent", { to: "one", text: "fix it" }], "wait", "fin"], one: ["r1", "r2"] });
  const l = results(c); assert(/one: done, model big/.test(l[1])); assert(/thought\] thinking of r1/.test(l[2]), l[2]); assert(/said\] r1/.test(l[3])); assert(/no agent/.test(l[4])); assert.equal(c.msgs.at(-1).content, "fin"); assert(users(c).at(-1).content.includes("r2"));

  // the user stops all agents: the lead is not woken by that. And the user writes to an agent that is finished
  script = { lead: [start("one"), "s"], one: [() => { jobs.find(j => j.chat.agent)?.abort(); return ["agent_log", {}]; }] }; order = []; chats = [chat = { id: "lead-2", title: "t", msgs: [] }]; said(chat, { content: "go" }); reply(); await calm(); c = chat; assert.equal(users(c).length, 1); assert.equal(Agents.hidden(agent("one")), true);
  script = { one: ["changed"], lead: ["noted"] }; said(agent("one"), { content: "use tabs" }); reply(undefined, agent("one")); await calm(); assert.equal(c.msgs.at(-1).content, "noted"); assert(users(c).at(-1).content.includes("changed"));
  // ---- long chats. A context of 1,000 tokens; a message of 320 letters is about 108
  state.context = 1000; const long = (n, x) => x + " " + "x".repeat(318), U = x => ({ role: "user", content: long(0, x) }), A = (x, used) => ({ role: "assistant", content: long(0, x), used }), heads = l => l.map(m => m.content.split(" ")[0].slice(0, 4));
  const talk = { id: "l1", msgs: [U("u1"), A("a1", 200), U("u2"), A("a2", 500), U("u3"), A("a3", 700)] }; assert(!Compact.due(talk, "big"), "700 of 1,000"); talk.msgs.push(U("u4")); assert(Compact.due(talk, "big"), "what came after the last count is added"); settings.compact = 0; assert(!Compact.due(talk, "big")); settings.compact = 90; assert(!Compact.due(talk, "big")); delete settings.compact;
  let p = Compact.plan(talk.msgs, 1000); assert.equal(p.keep, 1); assert.equal(Compact.plan(talk.msgs, 2000).keep, 3); assert.equal(Compact.plan([U("u1")], 1000), null, "nothing older");
  const calls = [U("u1"), A("a1", 300), { role: "assistant", content: "", calls: [{ id: "1", name: "run", args: {} }], used: 400 }, { role: "tool", id: "1", content: "y".repeat(2000) }]; p = Compact.plan(calls, 1000); assert.equal(p.keep, 2, "a call and its result stay together"); assert.equal(p.end, 2, "what would not fit is not sent along, but it stays");
  // in the real loop: the document takes the place of the old messages, the reply goes on, and it happens again when it is full again
  chats = [chat = { id: "l2", title: "t", msgs: [U("u1"), A("a1", 300), U("u2"), A("a2", 850), U("u3")] }]; sent = []; order = []; script = { lead: [["agent_log", { agent: "lead", find: "^.\\d+ message.*u1" }], "fin"], used: [300, 400], handoff: ["DOC1"] }; reply(); await calm(); c = chat;
  assert.equal(c.msgs.filter(m => m.handoff).length, 1); assert(sent[0].at(-1).content.includes("handoff document now") && heads(sent[0])[0] === "u1"); assert.deepEqual(heads(sent[1]).slice(0, 1), ["u3"]); assert.equal(sent[1].length, 2); assert(sent[1][1].content.endsWith("DOC1") && sent[1][1].steer); assert.equal(c.msgs.at(-1).content, "fin"); assert.equal(c.msgs[0].content.slice(0, 2), "u1", "the chat keeps everything");
  assert(/1 found/.test(results(c)[0]), results(c)[0]); c.msgs.at(-1).used = 900; c.msgs.push(U("u4")); sent = []; script = { lead: ["fin2"], used: [200], handoff: ["DOC2"] }; reply(); await calm(); assert(sent[0].some(m => m.content.endsWith("DOC1")), "the new document is written from the old one"); assert(!sent[1].some(m => m.content.includes("DOC1")) && sent[1].at(-1).content.endsWith("DOC2")); assert.equal(c.msgs.at(-1).content, "fin2");
  const task = { role: "user", from: "The lead", content: "TASK" }; assert.equal(Compact.view([task, U("u1"), A("a1", 1), { role: "user", steer: true, handoff: { keep: 1, done: true }, content: "D" }])[0], task, "an agent keeps its task");
  // it fails: the chat goes on as it was, and does not try again at once
  chats = [chat = { id: "l3", title: "t", msgs: [U("u1"), A("a1", 850), U("u2")] }]; script = { lead: ["fin"], handoff: [""] }; reply(); await calm(); assert(!chat.msgs.some(m => m.handoff)); assert.equal(chat.msgs.at(-1).content, "fin"); state.context = undefined;

  const names = Agents.tools().map(t => t.function.name); assert.deepEqual(names, Agents.NAMES); assert.deepEqual(Agents.tools()[0].function.parameters.properties.model.enum, ["big", "fast"]);
  console.log("all agent checks pass"); process.exit(0);
})().catch(e => { console.log(e.stack.slice(0, 1500)); console.log(JSON.stringify(chats.map(c => [c.agent?.name, c.msgs.map(m => m.role + ": " + (m.content || JSON.stringify(m.calls || "")).slice(0, 160))]), null, 1).slice(0, 5000)); process.exit(1); });
"""
code = JS + REAL + open(os.path.join(HERE, "web", "compact.js"), encoding="utf8").read().replace('"use strict";', "") + open(os.path.join(HERE, "web", "agents.js"), encoding="utf8").read().replace('"use strict";', "") + TEST
r = subprocess.run([NODE, "-"], input=code, capture_output=True, text=True, encoding="utf8", timeout=60); print(r.stdout + r.stderr, end=""); sys.exit(r.returncode)
