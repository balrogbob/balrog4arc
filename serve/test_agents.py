"""The agents of the chat page (web/agents.js) and the compaction of long chats (web/compact.js) together with the page's own line of jobs and its loop of replies, taken out of app.js as they are. Only the model is a stand-in:
it follows a script. Needs node; without it nothing is tested."""
import os, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); NODE = shutil.which("node")
if not NODE: print("skipped: node is not installed"); sys.exit(0)
app = open(os.path.join(HERE, "web", "app.js"), encoding="utf8").read().replace("\r\n", "\n"); cut = lambda a, b: app[app.index(a):app.index(b, app.index(a))]
REAL = cut("const jobs = [], atWork", "function jobsMoved()") + cut("const Waiting = (() => {", "function showWaiting()") + cut("function said(c, x, steer)", "function say(x)") + cut("async function reply(back", "// What the model is sent")
JS = r"""
const assert = require("assert"), none = () => {}, node = () => new Proxy(none, { get: (t, k) => k === "contains" ? () => false : k === "querySelector" ? () => null : k === Symbol.toPrimitive ? () => "" : node(), set: () => true, apply: () => node() });
const $ = node, el = node, kept = {}, store = { get: (k, d) => kept[k] ?? d, set: (k, v) => { kept[k] = v; return true; } }, settings = { ws: true }, space = { folder: "x" }, mcpTools = () => [], talks = m => !m.paints, notice = t => { throw new Error(t); };
const state = { model: "big", models: [{ id: "big" }, { id: "fast" }, { id: "painter", paints: true }] }, wanted = () => store.get("model", "") || state.model, Keep = { save: none, whole: async () => {} }, Beside = { tell: () => 0 }, jobsMoved = none, showWaiting = none, list = none, save = none, fill = none, message = node, tools = none;
let chats = [], chat = null, script = {}, order = []; const open = c => { chat = c; };
const useTool = (c, m, k, stop) => Agents.use(c, m, k, stop);
// What a model "writes": script[name] is a list of steps; each is a text, [tool, args] or a function of the chat.
const num = String, markdown = node, toast = none; let sent = [], writing = 0, together = 0;
async function turn(c, stop, back, other) {
  sent.push(Compact.view(other?.msgs || c.msgs));
  if (other) { const s = (script.handoff || ["DOC"]).shift(), m = { role: "assistant", content: s, handoff: other.handoff, ...(s === "" ? { error: "no room" } : {}) }; c.msgs.push(m); return m; }
  assert(atWork.has(stop)); together = Math.max(together, ++writing); assert(writing <= (state.models.find(m => m.id === stop.model).seats || 1), "too many at a time"); assert([...atWork].every(w => w.model === stop.model));
  await new Promise(ok => setTimeout(ok, 2)); writing--; if (stop.signal.aborted) { const m = { role: "assistant", content: "half", stats: "Stopped" }; c.msgs.push(m); return m; }
  const name = c.agent ? c.agent.name : "lead"; state.model = stop.model; order.push(name); let s = (script[name] || []).shift() ?? (c.agent?.swarm && c.msgs.findLast(m => m.role === "assistant" && m.content)?.content || "ok"); if (typeof s === "function") s = s(c);
  const m = s.cut ? { role: "assistant", content: s.cut, cut: true } : typeof s === "string" ? { role: "assistant", content: s, think: "thinking of " + s } : { role: "assistant", content: "", calls: [s].map(([name, args]) => ({ id: "c" + order.length, name, args })) }; if (script.used) m.used = script.used.shift(); c.msgs.push(m); return m;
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

  // a model with several places: the agents work side by side, no more than it has places, and a message reaches one in the middle of its work
  assert.equal(together, 1); state.models[1].seats = 3; const four = ["a", "b", "c", "d"], busy = n => [["agent_log", {}], ["agent_log", {}], ["agent_log", {}], n + " done"];
  c = await begin({ lead: [...four.map(n => start(n, { model: "fast" })), "s", "fin"], a: [["message_agent", { to: "b", text: "I need g()" }], "a done"], b: busy("b"), c: busy("c"), d: ["d done"] }); assert.equal(together, 3); assert.equal(c.msgs.at(-1).content, "fin"); assert.equal(users(c).length, 2);
  const seen = agent("b").msgs, got = seen.findIndex(m => m.from === "a"); assert(got > 0 && got < seen.length - 1 && seen.at(-1).content === "b done" && seen[got].content.includes("I need g()")); delete state.models[1].seats; assert.equal(atWork.size, 0);

  // swarms: four with the same task and a board; a post reaches the named one at once and the others when they look; two swarms do not see each other; the lead gets all answers in one message
  const sw = (name, more) => ["start_swarm", { name, task: TASK, ...more }], put = (post, more) => ["board", { post, ...more }], last = x => results(x).at(-1); state.models[1].seats = 8; together = 0;
  c = await begin({ lead: [sw("p", { model: "fast" }), sw("q", { model: "fast" }), sw("r"), "s", ["board", { swarm: "p" }], "fin"],
    "p-1": [put("I try algebra"), ["board", { wait: true }], x => { assert(/@p-[23]: /.test(last(x)), last(x)); return ["agent_log", {}]; }, "p1 says 7"], "p-2": [["agent_log", {}], ["agent_log", {}], put("@p-1 is 7 right?"), ["agent_log", { agent: "q-1" }], "p2 says 7"], "p-3": ["p3 says 8", put("8, by hand"), "p3 says 8"], "p-4": ["p4 says 7", "p4 says 7", "p4 says 7"],
    "q-1": [["board", { wait: true }], x => { assert(/others|@q-[234]: I am finished/.test(last(x)), last(x)); return "q1 done"; }] });
  assert(together > 4, "side by side: " + together); assert(/2 swarms are at work/.test(results(c)[2])); const all4 = users(c).at(-1).content; for (const t of ["p1 says 7", "p2 says 7", "p3 says 8", "p4 says 7", "q1 done"]) assert(all4.includes(t), t); assert.equal(users(c).length, 2); assert.equal(c.msgs.at(-1).content, "fin");
  assert(/no agent .q-1/.test(last(agent("p-2")))); assert(!/q-1/.test(results(agent("p-2"))[0]) && /p-4/.test(results(agent("p-2"))[0])); const said3 = agent("p-1").agent.posts; assert.equal(said3.filter(p => !p.end).length, 3); assert.deepEqual([1, 2, 3, 4].map(n => said3.filter(p => p.end && p.from === "p-" + n).length), [1, 1, 1, 1], "each result is on the board once"); const told = users(agent("p-4")).filter(m => m.from === "board"); assert.equal(told.length, 2, "reminded twice at most"); assert(/posted nothing yet/.test(told[0].content) && /@p-1: I try algebra/.test(told[0].content + told[1].content)); assert(users(agent("p-3")).some(m => m.from === "board")); assert(/Nothing new/.test(last(c)), "what is in the answers is not told twice: " + last(c)); assert(agent("q-1").agent.posts.every(p => p.end));
  assert(JSON.stringify(agent("p-1").msgs).includes("@p-1 is 7 right")); assert(agent("p-3").msgs[0].content.includes(TASK) && agent("p-3").msgs[0].content.includes("p-1, p-2, p-3, p-4"));
  // all of them wait at the board: it comes to an end. And the lead writes on it
  c = await begin({ lead: [sw("w"), put("use tabs", { swarm: "w" }), "s", "fin"], ...Object.fromEntries([1, 2, 3, 4].map(n => ["w-" + n, [["board", { wait: true }], "done " + n]])) }); assert.equal(c.msgs.at(-1).content, "fin"); for (const n of [1, 2, 3, 4]) assert(JSON.stringify(agent("w-" + n).msgs).includes("use tabs"), "w-" + n);
  settings.crew = "2"; c = await begin({ lead: [sw("w"), start("a"), start("b"), start("c"), "s", "fin"] }); assert(/single agents/.test(results(c)[0])); assert(/2 agents are at work/.test(results(c)[3])); assert(!Agents.tools().some(t => t.function.name === "start_swarm")); delete settings.crew; delete state.models[1].seats;

  // another one's report does not end the wait
  c = await begin({ lead: [start("one"), start("two"), ["message_agent", { to: "one", text: "q", wait: true }], x => { assert(/the answer/.test(results(x).at(-1)), results(x).at(-1)); assert(users(x).at(-1).content.includes("two is done")); return "fin"; }], one: [["message_agent", { to: "two", text: "q2", wait: true }], "the answer"], two: ["two is done", "two is done"] }); assert.equal(c.msgs.at(-1).content, "fin");

  // both wait for each other, and it still comes to an end
  c = await begin({ lead: [start("one"), start("two"), "s", "fin"], one: [["message_agent", { to: "two", text: "1", wait: true }], "one done"], two: [["message_agent", { to: "lead", text: "2", wait: true }], "two done"] }); assert.equal(c.msgs.at(-1).content.length > 0, true); assert(!jobs.length && !atWork.size);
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
  chats = [chat = { id: "l3", title: "t", msgs: [U("u1"), A("a1", 850), U("u2")] }]; script = { lead: ["fin"], handoff: [""] }; reply(); await calm(); assert(!chat.msgs.some(m => m.handoff)); assert.equal(chat.msgs.at(-1).content, "fin");
  // a reply that fills the context is cut in time; the chat is compacted and goes on by itself, but not for ever
  state.context = 60000; assert.equal(Compact.left([U("u1"), A("a1", 40000)], "big"), 15000); assert.equal(Compact.left([U("u1"), A("a1", 59000)], "big"), 1000); settings.compact = 0; assert.equal(Compact.left([U("u1"), A("a1", 40000)], "big"), 0); settings.compact = undefined;
  chats = [chat = { id: "l4", title: "t", msgs: [U("u1"), A("a1", 30000), U("u2")] }]; script = { lead: [{ cut: "half a file, " + "x".repeat(60000) }, "whole"], used: [56000, 20000], handoff: ["DOC4"] }; reply(); await calm(); assert.deepEqual(chat.msgs.slice(3).map(m => m.content.slice(0, 20)), ["half a file, xxxxxxx", Compact.CUT.slice(0, 20), "DOC4", "whole"]);
  chats = [chat = { id: "l5", title: "t", msgs: [U("u1")] }]; script = { lead: Array.from({ length: 9 }, () => ({ cut: "on and on" })) }; reply(); await calm(); assert.equal(chat.msgs.filter(m => m.cut).length, 4); state.context = undefined;

  const names = Agents.tools().map(t => t.function.name); assert.deepEqual(names, Agents.NAMES); assert.deepEqual(Agents.tools()[0].function.parameters.properties.model.enum, ["big", "fast"]);
  // while the agents work for long, the lead is called to look after them, before those in line; what it writes reaches them, and it is not called twice or without need
  const nap = () => new Promise(ok => setTimeout(ok, 1)), many = n => [...Array.from({ length: 60 }, (_, i) => ["agent_log", { from: i + 1 }]), n + " done"]; state.models[1].seats = 4; script = { lead: [sw("w", { model: "fast" }), "s", x => { assert(/A look at your agents/.test(users(x).at(-1).content) && /w-3: /.test(users(x).at(-1).content)); return put("the quote is the cause", { swarm: "w" }); }, "told them", "fin"], ...Object.fromEntries([1, 2, 3, 4].map(n => ["w-" + n, many("w" + n)])) }; store.set("model", "big");
  order = []; chats = [chat = c = { id: "lead-7", title: "t", msgs: [] }]; said(c, { content: "go" }); reply(); while (order.length < 30) await nap(); const late = Date.now() + 16 * 60000;
  assert.equal(await Agents.look(c), false, "too early"); settings.look = 0; assert.equal(await Agents.look(c, late), false, "switched off"); delete settings.look; const at7 = order.length; assert.equal(await Agents.look(c, late), true); assert.equal(await Agents.look(c, late + 1), false); await calm();
  const l7 = order.indexOf("lead", at7); assert(l7 > 0 && l7 - at7 < 9, "it goes first: " + (l7 - at7)); assert.equal(order[l7 + 1], "lead", "and keeps the card until it has looked"); assert(order.slice(l7 + 2).length > 50, "they go on"); assert(agent("w-2").msgs.some(m => JSON.stringify(m).includes("the quote is the cause"))); assert.equal(users(c).length, 3); assert.equal(c.msgs.at(-1).content, "fin"); assert.equal(await Agents.look(c, late * 2), false, "nobody at work"); delete state.models[1].seats; store.set("model", "");
  // agents with the same model, which answers one at a time, take turns: after six steps, or after writing to the others
  const log = n => Array.from({ length: n }, (_, i) => ["agent_log", { from: i + 1 }]); c = await begin({ lead: [start("one"), start("two"), "s", "fin"], one: [...log(8), ["message_agent", { to: "two", text: "I did the first half" }], ...log(2), "one done"], two: [...log(14), "two done"] });
  const who = order.filter(n => n !== "lead").join(" ").replace(/one/g, "1").replace(/two/g, "2").replace(/ /g, ""); assert(/^1{6,7}2{6,7}1{2,3}2/.test(who), "turns: " + who); assert.equal(c.msgs.at(-1).content, "fin");
  // nobody replaces a file without having seen what another agent last wrote into it
  const [fa, fb] = ["fa", "fb"].map(n => ({ id: n, agent: { of: "L9", name: n }, msgs: [] })), fk = (name, path) => ({ name, args: { path } }), did = (c, k) => { assert.equal(Agents.guard(c, k), ""); Agents.touched(c, k); };
  did(fa, fk("write_file", "x.py")); did(fa, fk("write_file", "x.py")); assert(/last time by fa/.test(Agents.guard(fb, fk("write_file", ".\\X.py")))); did(fb, fk("edit_file", "x.py")); assert(Agents.guard(fb, fk("write_file", "x.py")), "an edit is not a look at the rest"); did(fb, fk("read_file", "./x.py")); did(fb, fk("write_file", "x.py"));
  assert(/last time by fb/.test(Agents.guard(fa, fk("write_file", "x.py")))); space.folder = "F:\\Work"; assert(Agents.guard(fa, fk("write_file", "f:/work/x.py")), "the same file by its whole path"); space.folder = "x"; assert.equal(Agents.guard(fa, fk("write_file", "y.py")), ""); assert.equal(Agents.guard({ id: "other", msgs: [] }, fk("write_file", "x.py")), ""); assert.equal(Agents.guard(fa, fk("run", "x.py")), "");
  // the user's wish for help goes into the message, for the lead only
  const lead9 = { id: "h1", msgs: [] }, was = [settings.hint, settings.crew]; settings.hint = false; assert.equal(Agents.hint(lead9), ""); settings.hint = true; settings.crew = "swarms"; assert(/up to 2 swarms with start_swarm/.test(Agents.hint(lead9))); settings.crew = "3"; assert(/up to 3 agents with start_agent/.test(Agents.hint(lead9))); assert.equal(Agents.hint({ id: "h2", msgs: [], agent: { of: "h1" } }), ""); [settings.hint, settings.crew] = was;
  chats.push(lead9); said(lead9, { content: "Do it", hint: "(H)" }); assert.equal(lead9.msgs[0].hint, "(H)");

  // ---- a goal: the same model as reviewer, in a chat of its own; its findings go back until it finds the goal met
  const reach = async (s, x = {}) => { script = s; order = []; chats = []; chat = { id: "g-" + Math.random(), title: "t", msgs: [] }; Goal.start(chat, { goal: "All tests pass", check: "reviewer", most: 5, text: "", ...x }); for (let i = 0; i < 3; i++) { await calm(); await new Promise(ok => setTimeout(ok, 260)); } await calm(); return chat; };
  const goalOf = c => Goal.of(c); Keep.open = none;
  c = await reach({ lead: ["first try", "second try"], reviewer: [["agent_log", { agent: "lead" }], "Test 2 fails.\nNOT MET", "I ran them all.\n**GOAL MET**"] }); assert.deepEqual(order, ["lead", "reviewer", "reviewer", "lead", "reviewer"]); assert(/first try/.test(results(agent("reviewer"))[0]), "it reads the lead's log"); assert.equal(goalOf(c).state, "met"); assert.equal(goalOf(c).n, 1);
  assert(c.msgs[0].hint.includes("a reviewer checks")); assert(users(c)[1].from === "goal" && users(c)[1].content.includes("Test 2 fails") && users(c)[1].content.includes("All tests pass")); const rv = agent("reviewer"); assert(rv.msgs[0].content.includes("first try") && users(rv)[1].content.includes("second try")); assert.equal(chats.length, 2, "one reviewer for all rounds"); assert.equal(users(c).length, 2, "no second report");
  assert(/only check/.test(Agents.guard(rv, { name: "write_file", args: { path: "a" } }))); assert.equal(Agents.guard(rv, { name: "read_file", args: { path: "a" } }), "");
  // a reviewer that forgets its verdict is asked once; then it counts as not met
  c = await reach({ lead: ["a", "b"], reviewer: ["looks fine", "GOAL MET"] }); assert.deepEqual(order, ["lead", "reviewer", "reviewer"]); assert.equal(goalOf(c).state, "met");
  // the rounds end; "Go on" gives as many again
  c = await reach({ lead: ["a", "b", "c", "d"], reviewer: ["NOT MET 1", "NOT MET 2", "NOT MET 3", "NOT MET 4"] }, { most: 1 }); assert.equal(goalOf(c).state, "paused"); assert(/1 rounds are used up/.test(goalOf(c).why)); assert.equal(order.filter(n => n === "lead").length, 2);
  // the model itself decides; words about the goal in the middle of a sentence do not count; it can ask the user
  c = await reach({ lead: ["I will write GOAL MET when it is done", "done\nGOAL MET"] }, { check: "self", text: "Be quick" }); assert.deepEqual(order, ["lead", "lead"]); assert.equal(goalOf(c).state, "met"); assert(users(c)[1].content.includes("Be quick"));
  c = await reach({ lead: ["BLOCKED: which password?"] }, { check: "self" }); assert(/which password/.test(goalOf(c).why)); script = { lead: ["GOAL MET"] }; Goal.goOn(c); await calm(); assert.equal(goalOf(c).state, "paused", "the same question is still the last word");
  c = await reach({ lead: ["same", "same", "same", "same"] }, { check: "self" }); assert(/again and again/.test(goalOf(c).why)); assert.equal(order.length, 3);
  // nobody decides: it ends with the rounds
  c = await reach({ lead: ["a", "a", "a", "a", "a"] }, { check: "none", goal: "", text: "Write one more", most: 3 }); assert.equal(order.length, 4); assert(users(c).slice(1).every(m => m.content.includes("Write one more"))); assert.equal(goalOf(c).state, "paused");
  // agents of the lead finish first; the user's Stop holds the goal
  c = await reach({ lead: [start("one"), "started", "all in"], one: ["one done"], reviewer: ["GOAL MET"] }); assert.deepEqual(order, ["lead", "lead", "one", "lead", "reviewer"]); assert.equal(goalOf(c).state, "met");
  script = {}; chats = [chat = c = { id: "stop", title: "t", msgs: [] }]; Goal.start(c, { goal: "x", check: "self", most: 9, text: "" }); await new Promise(ok => setTimeout(ok, 0)); jobOf(c)?.abort(); await calm(); await new Promise(ok => setTimeout(ok, 250)); assert(/You stopped/.test(goalOf(c).why)); assert.equal(c.msgs.length, 2);
  // after minutes without a message, at most so often in a row
  order = []; script = {}; chats = [chat = c = { id: "idle", title: "t", at: 1, msgs: [{ role: "user", content: "hi" }, { role: "assistant", content: "yo" }] }]; const M = 60000; let t0 = Date.now(); kept.idles = { idle: { min: 5, most: 2, text: "Anything new?", at: t0 } };
  Goal.tick(t0 + 4 * M); await calm(); assert.equal(order.length, 0); Goal.tick(t0 + 6 * M); await calm(); assert.equal(order.length, 1); assert(users(c).at(-1).content.includes("Anything new?")); for (let i = 2; i < 6; i++) { Goal.tick(Date.now() + 6 * M); await calm(); } assert.equal(order.length, 2, "twice in a row"); said(c, { content: "me" }); reply(); await calm(); Goal.tick(Date.now() + 6 * M); await calm(); assert.equal(order.length, 4, "after the user's message it starts anew");
  Goal.forget(c); assert(!kept.idles.idle);
  // ---- messages by the clock
  const mon = new Date(2027, 0, 4, 9, 0).getTime(), D = 86400000, wk = { days: [0, 4], time: "09:00" }; assert.equal(Times.after(wk, mon - 1), mon); assert.equal(Times.after(wk, mon), mon + 4 * D); assert.equal(Times.after(wk, mon + 4 * D), mon + 7 * D); assert.equal(Times.after({ days: [0], time: "09:00" }, mon), mon + 7 * D);
  for (const day of [new Date(2027, 2, 13), new Date(2027, 9, 30), new Date(2027, 2, 27)]) assert.equal(new Date(Times.after({ days: [0, 1, 2, 3, 4, 5, 6], time: "09:30" }, new Date(day.getFullYear(), day.getMonth(), day.getDate(), 10).getTime())).getHours(), 9, "the hour stays when the clocks change");
  order = []; chats = [chat = c = { id: "clock", title: "t", msgs: [] }]; t0 = Date.now(); Times.add(c, { text: "Once only", once: "x", next: t0 + M }); Times.add(c, { ...wk, text: "Weekly look", next: t0 - 20 * D }); Times.tick(t0); Times.tick(t0); await calm(); assert.equal(users(c).length, 1, "missed thrice, sent once"); assert(/Weekly look/.test(c.msgs[0].content) && /comes late/.test(c.msgs[0].content)); assert.equal(c.msgs[0].from, "timer"); assert.equal(Times.of(c).length, 2); assert(Times.of(c).find(t => t.days).next > t0);
  Times.tick(t0 + M + 1); await calm(); assert.equal(users(c).length, 2); assert(!/comes late/.test(users(c)[1].content)); assert.equal(Times.of(c).length, 1, "a single one is gone after it");
  script = { lead: [["agent_log", {}], "busy done", "then this"] }; said(c, { content: "work" }); reply(); Times.add(c, { text: "While you work", once: "x", next: t0 }); Times.tick(t0 + 1); await calm(); assert.equal(c.msgs.at(-1).content, "then this"); assert.equal(c.msgs.findLast(m => m.role === "user").from, "timer", "it waits for the end of the reply"); Times.forget(c); assert.equal(Times.of(c).length, 0);
  // ---- system prompts: all differ, and the user's own text is not lost
  assert.equal(Prompts.READY.length, 10); assert.equal(new Set(Prompts.READY.map(p => p[1])).size, 10); settings.system = "mine"; Prompts.choose("Teacher"); assert(/patient teacher/.test(settings.system)); Prompts.choose("-"); assert.equal(settings.system, ""); Prompts.choose("*"); assert.equal(settings.system, "mine"); settings.system = "";
  console.log("all agent checks pass"); process.exit(0);
})().catch(e => { console.log(e.stack.slice(0, 1500)); console.log(JSON.stringify(chats.map(c => [c.agent?.name, c.msgs.map(m => m.role + ": " + (m.content || JSON.stringify(m.calls || "")).slice(0, 160))]), null, 1).slice(0, 5000)); process.exit(1); });
"""
code = JS + REAL + open(os.path.join(HERE, "web", "compact.js"), encoding="utf8").read().replace('"use strict";', "") + open(os.path.join(HERE, "web", "agents.js"), encoding="utf8").read().replace('"use strict";', "") + "".join(open(os.path.join(HERE, "web", n), encoding="utf8").read().replace('"use strict";', "") for n in ("goal.js", "times.js", "prompts.js")) + TEST
r = subprocess.run([NODE, "-"], input=code, capture_output=True, text=True, encoding="utf8", timeout=60); print(r.stdout + r.stderr, end=""); sys.exit(r.returncode)
