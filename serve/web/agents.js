// Agents: the model of a chat (the lead) can hand work to helpers. Each agent is a chat of its own with an empty context: the usual start and the lead's task. It uses the same
// tools in the same workspace, and its last message goes back to the lead as a report. Lead and agents write to each other, and the user can write to each of them.
// One reply is at work at a time (jobs in app.js), or several with a model that answers several at once: then the agents work side by side. An agent keeps the card until it is finished or waits for an answer, as every change of chat costs time.
"use strict";
const Agents = (() => {
  const SWARM = 4, LONG = 8000, NAMES = ["start_agent", "start_swarm", "message_agent", "board", "agent_log"];  // SmolSwarm was trained in teams of four
  const plan = () => settings.crew ?? "swarms", swarmsMost = () => ({ swarms: 2, swarm: 1 })[plan()] || 0, most = () => Number(plan()) || SWARM;  // what the user allows at once: 2 swarms, 1 swarm, or 1 to 8 single agents
  const back = new Set();  // those that just got their answer and are about to take their place in line again
  const waits = new Map();  // chat: {ok, on}. Chats whose tool call waits for the answer of another one
  const leadOf = c => c?.agent ? chats.find(x => x.id === c.agent.of) || null : c, team = lead => lead ? chats.filter(x => x.agent?.of === lead.id).sort((a, b) => a.agent.n - b.agent.n) : [];
  // Whom a chat knows: the lead all of them, a member of a swarm the others in it, and a single agent the other single ones.
  const peers = c => team(leadOf(c)).filter(a => !c.agent || a.agent.swarm === c.agent.swarm), swarm = (lead, name) => team(lead).filter(a => a.agent.swarm === name), swarms = lead => [...new Set(team(lead).map(a => a.agent.swarm).filter(Boolean))];
  // While an agent with another model is at work, the server's model is that one: a lead whose user chose none goes on with its own.
  const modelOf = c => c.agent ? c.agent.model : store.get("model", "") ? "" : team(c).at(-1)?.agent.by;
  const nameOf = c => c.agent ? c.agent.name : "lead", find = (c, name) => { const lead = leadOf(c), n = String(name || "").trim().toLowerCase(); return n === "lead" ? lead : peers(c).find(a => a.agent.name === n) || null; };
  const ended = c => { const m = c.msgs.at(-1); return m?.role === "assistant" && !m.calls && !m.rid; };
  function stateOf(a) {
    const j = jobOf(a), w = waits.get(a); if (w) return w.board ? "reads the board" : "waits for " + nameOf(w.on); if (j) return j.asks ? "asks you" : j.go ? "in line" : "working";
    return a.stub ? a.agent.state || "done" : !ended(a) ? "interrupted" : a.msgs.at(-1).error ? "failed" : /^Stopped/.test(a.msgs.at(-1).stats || "") ? "stopped" : "done";
  }
  const on = () => settings.agents !== false && !state?.relay && (settings.ws && !!space?.folder || mcpTools().length > 0);

  // The same list for the lead and its agents, in the same words: then they share the start of their contexts, which has to be read only once.
  function tools() {
    const models = (state?.models || []).filter(talks).map(m => m.id), s = (description, more = {}) => ({ type: "string", description, ...more }), f = (name, description, properties, required) => ({ type: "function", function: { name, description, parameters: { type: "object", properties, required } } });
    return [
      f("start_agent", `Starts a helper that works on one task of its own, in the same folder with the same tools, and reports back. Only the lead (the chat with the user) can do this; at most ${most()} work at once. The agent knows nothing of this chat, so the task must say everything: goal, files it may change, limits, how to test, what to report. You get its report as a message when the agents are finished; end your reply after starting them. Read the skill lead-agents first.`,
        { name: s("Short name, such as parser or tests: small letters, digits and dashes"), task: s("The whole task, as for a colleague who has seen nothing of it"), ...(models.length > 1 ? { model: s("Only if another model suits the task better: a fast one for simple, well described work. Changing models takes time. Without it, the agent uses your model.", { enum: models }) } : {}) }, ["name", "task"]),
      ...(swarmsMost() ? [f("start_swarm", `Starts a swarm: ${SWARM} equal agents that work on the same task together and talk on a message board of their own. They try different ways, check each other, and each gives its own final answer; you get all ${SWARM} at the end and judge them. For hard problems whose answer can be checked, or work that a small team can divide by itself. At most ${swarmsMost()} at once; swarms do not see each other. The same rules for the task as with start_agent.`,
        { name: s("Short name, such as maths: small letters, digits and dashes"), task: s("The whole task, as for colleagues who have seen nothing of it. The same text goes to all of them"), ...(models.length > 1 ? { model: s("Only if you want another than " + swarmModel(), { enum: models }) } : {}) }, ["name", "task"])] : []),
      f("message_agent", "Writes to another agent, or to the lead. It gets the message with its next step, or takes its work up again if it was finished. Use it for questions, answers, new details, and to ask the owner of a file for a change in it.",
        { to: s('Name of the agent, or "lead"'), text: s("The message, with all that is needed to act on it"), wait: { type: "boolean", description: "true: wait here until it answers, and get the answer as the result. Only if you cannot go on without it." } }, ["to", "text"]),
      f("board", "The message board that a swarm and the lead share. Posts your text if there is one, then shows what others have written since you last looked. Everyone on the board can read a post; with @name in it, that agent gets it at once with its next step.",
        { post: s("What to post: short and plain, at most 4000 characters"), wait: { type: "boolean", description: "true: if there is nothing new, wait until somebody posts" }, swarm: s("Only for the lead: which swarm's board") }, []),
      f("agent_log", "Without an agent: lists the agents and what they are doing. With one: reads its full log as numbered lines, with its thoughts, tool calls and their results. Use find to search, for example for the step at which a mistake was made. Your own log is there too, under your own name: what was taken out of your context can still be read in it.",
        { agent: s('Name of the agent, or "lead" for the lead itself'), find: s("Only lines with this text or regular expression"), from: { type: "integer", description: "First line to show. Negative: counted from the end. Without from and find you get the end of the log" }, lines: { type: "integer", description: "How many lines, at most 300 (default 100)" } }, []),
    ];
  }

  const brief = (c, name, task) => `You are the agent “${name}”. The lead, a model that works with the user, gives you the task below. You share its folder with its other agents; agent_log without a name lists them. Work on your task by yourself with the tools; nobody sees what you write in between.
- Change only files that belong to your task. If another agent owns a file, ask it for the change with message_agent.
- If another agent asks you for a change, make it if it conflicts with neither the code nor your task, and tell it what you did. Otherwise say why not.
- If something important is unclear, ask the lead with message_agent and wait.
- Your last message is your report, and the only thing the lead reads: what you did, which files changed, what you ran and how it went, what is open. Keep it short and exact. Say plainly what did not work.

The task:

${task}`;

  // The rules follow the ones SmolSwarm was trained with (huggingface/smol-swarm, team.md), in our own words and for our tools.
  const teamBrief = (name, me, all, task) => `You are “${me}”, one of ${all.length} equal members of the swarm “${name}”: ${all.join(", ")}. All of you have the same task, given below by the lead, and work on it now, in the same folder. Talk on the board like a study group; the tool is board.

Plan and share:
- Before you work, post your plan in one or two sentences. If a teammate has taken a way already, take another one, or another part of the work.
- After each main step read the board, and post what you found or where you are stuck.
- If the task can be read in several ways, say which you chose and why.
- Files are shared. Post which file you are going to write, and change one that a teammate took only after asking. Change a file that exists with edit_file, a part at a time; do not write it anew.

Check:
- Before you agree with a teammate, test the result in a different way: put it back in, try a small case, run code. Doing the same steps again is no check. Post what you ran, or say “not checked”.
- When results differ, look for a case that decides between them.
- Change your result only when someone names the wrong step. Not because another text is longer or sounds surer.

Write:
- Address teammates by name, for example @${all.find(n => n !== me)}. Answer questions and objections; thanks need no reply. Keep posts short and plain.
- Do not post that all agree. Post what was checked.

Your last message is your own final answer, and the lead reads those of all of you: the result first, then how you checked it, and which files you changed. End when you have it and the board brings nothing new.

The task:

${task}`;
  // Files are shared, so nobody may replace one without having seen what another agent last wrote into it.
  const files = new Map(), seenBy = new Map();  // lead and path: who changed it last, and the number of that change; chat, lead and path: the last change this chat knows of
  const slashes = p => String(p || "").replace(/\\/g, "/").toLowerCase();
  function fileOf(c, k) {
    if (!["write_file", "edit_file", "read_file"].includes(k.name) || !k.args?.path) return ""; let p = slashes(k.args.path); const top = slashes(space?.folder).replace(/\/*$/, "/");
    if (top !== "/" && p.startsWith(top)) p = p.slice(top.length); return (c.agent?.of || c.id) + " " + p.replace(/^(\.\/)+/, "");
  }
  function guard(c, k) {
    if (c.agent?.judge && ["write_file", "edit_file", "delete_file", "save_file"].includes(k.name)) return "You only check the work. Say in your last message what must be changed.";
    const f = fileOf(c, k), last = f && files.get(f); if (k.name !== "write_file" || !last || (seenBy.get(c.id + " " + f) || 0) >= last.n) return "";
    return `Not written: ${k.args.path} was changed after you last read it, the last time by ${last.name}, and this would undo that work. Read the file now, keep what is right in it, and change only what is wrong, with edit_file.`;
  }
  function touched(c, k) {
    const f = fileOf(c, k); if (!f) return; const last = files.get(f);
    if (k.name === "read_file") { if (last) seenBy.set(c.id + " " + f, last.n); return; }
    const n = (last?.n || 0) + 1; files.set(f, { name: nameOf(c), n }); if (k.name === "write_file" || !last || (seenBy.get(c.id + " " + f) || 0) >= last.n) seenBy.set(c.id + " " + f, n);
  }
  const swarmModel = () => state?.models.find(m => talks(m) && /swarm/i.test(m.id))?.id || wanted();
  const boardOf = (lead, name) => swarm(lead, name)[0], posts = h => h.agent.posts ||= [];  // kept with the swarm's first member

  // Posts for those who are named, or for all when the lead writes; the others see it when they look. Whoever waits at the board wakes up.
  function pin(lead, name, c, text) {
    const all = swarm(lead, name), h = boardOf(lead, name), me = nameOf(c); posts(h).push({ from: me, text, at: Date.now() }); const n = posts(h).length;
    for (const a of all) { if (a === c) continue; const w = waits.get(a); if (w?.board === name) { wake(a, news(a, h)); continue; } const named = new RegExp("@" + a.agent.name + "(?![a-z0-9-])", "i").test(text); if ((!c.agent || named) && (jobOf(a) || named || !c.agent)) post(a, `(On the board, from ${c.agent ? "@" + me : "the lead"}.)\n\n${text}`, me); }
    const w = waits.get(lead); if (w?.board === name && c !== lead) wake(lead, news(lead, h)); draw(); return n;
  }
  function news(c, h, which = () => true) {  // what this one has not seen yet
    const k = c.agent ? "seen" : "leadSeen", at = c.agent || h.agent, me = nameOf(c), fresh = posts(h).slice(at[k] || 0).filter(p => p.from !== me && which(p)); at[k] = posts(h).length;
    return fresh.length ? fresh.map(p => `@${p.from}: ${p.text}`).join("\n\n") : "";
  }
  async function board(c, a, stop) {
    const lead = leadOf(c), have = swarms(lead), name = c.agent ? c.agent.swarm : String(a.swarm || "").toLowerCase() || (have.length === 1 ? have[0] : ""); if (!name || !have.includes(name)) throw new Error(c.agent ? "You are not in a swarm, so there is no board. Use message_agent." : have.length ? "Which swarm? There is: " + have.join(", ") : "There is no swarm.");
    await Promise.all(swarm(lead, name).map(x => Keep.whole(x))); const text = String(a.post || "").trim(); if (text.length > 4000) throw new Error("The post is longer than 4000 characters. Shorten it, or write a file and name it.");
    const h = boardOf(lead, name), before = news(c, h); if (text) { pin(lead, name, c, text); const k = c.agent || h.agent; k[c.agent ? "seen" : "leadSeen"] = posts(h).length; save(); }
    if (before) return (text ? "Posted. New on the board:\n\n" : "") + before; if (!a.wait) return text ? "Posted. Nothing new from the others." : "Nothing new.";
    if (!company(c, name)) return (text ? "Posted. " : "") + "Nobody is left who could answer: the others have finished. Give your final answer.";
    return (text ? "Posted.\n\n" : "") + await wait(c, null, stop, name);
  }
  const company = (c, name) => swarm(leadOf(c), name).some(a => a !== c && jobOf(a) && waits.get(a)?.board !== name);  // is somebody still at work who may post?
  function lonely(lead) { for (const name of swarms(lead)) { const sit = [...waits].filter(([, w]) => w.board === name); for (const [c] of sit) if (leadOf(c) === lead && !company(c, name)) { wake(c, "Nothing new, and the others are finished or waiting, too. Give your final answer, or go on by yourself."); break; } } }
  function startSwarm(c, a) {
    if (c.agent) throw new Error("Only the lead can start a swarm."); const all = team(c), name = clean(a.name).slice(0, 20), task = String(a.task || "").trim(), busy = swarms(c).filter(n => swarm(c, n).some(x => jobOf(x)));
    if (!swarmsMost()) throw new Error("The user wants single agents. Use start_agent."); if (!name || name === "lead") throw new Error("The swarm needs a name, such as maths."); if (task.length < 20) throw new Error("The task is missing or too short. The swarm knows nothing of this chat.");
    if (swarms(c).includes(name) || all.some(x => x.agent.name.startsWith(name + "-"))) throw new Error(`There is already a swarm “${name}”. Write on its board, or choose another name.`);
    if (busy.length >= swarmsMost()) throw new Error(`${busy.length === 1 ? "A swarm is" : busy.length + " swarms are"} at work: ${busy.join(", ")}. End your reply; you get their answers, and can start another then.`);
    const model = pick(a.model) || swarmModel(), names = Array.from({ length: SWARM }, (_, i) => name + "-" + (i + 1)); for (const n of names) hire(c, n, teamBrief(name, n, names, task), model, { swarm: name, seen: 0 });
    return `The swarm “${name}” is started with ${model}: ${names.join(", ")}. Start another if there is more to do, then end your reply: they work after it, and their answers come to you as a message. With board you can write to them or look at what they discuss.`;
  }

  // Puts a message before a chat: with its next step if it works (one that waits for an answer goes on waiting, and reads this after it), otherwise as the start of a new reply.
  function post(c, content, from, hint) {
    const x = { content, from, hint }; if (jobOf(c)) { Waiting.add(c, { ...x, now: true }); return; }
    said(c, x); save(); list(); reply(undefined, c);
  }
  function wake(c, text) { const w = waits.get(c); if (!w) return false; waits.delete(c); back.add(c); w.ok(text); return true; }
  // A call that waits lets go of the graphics card, or the one that should answer could never work.
  async function wait(c, on, stop, board) {
    const text = await new Promise((ok, no) => { waits.set(c, { ok, on, board }); stop.signal.addEventListener("abort", () => { waits.delete(c); no(new DOMException("", "AbortError")); }, { once: true }); atWork.delete(stop); back.delete(c); moveUp(); setTimeout(unlock); });
    setTimeout(() => lonely(leadOf(c))); jobsMoved(); try { await myTurn(stop); } finally { back.delete(c); } return text;
  }
  function unlock() {  // everybody waits for somebody: the one who waits longest goes on without an answer
    if (atWork.size || !waits.size || jobs.some(j => j.go) || jobs.some(j => !waits.has(j.chat))) return;
    const told = [...waits.keys()].find(c => Waiting.of(c).some(x => x.now)); if (told) { wake(told, "No answer yet, but there is a message for you. See below."); return; }
    wake(waits.keys().next().value, "No answer came: all who could give one are waiting or finished. Decide by yourself, or end your reply and say what is open.");
  }

  async function use(c, m, k, stop) {
    let out = "", ok = true; const a = k.args || {};
    try { out = await ({ start_agent: start, start_swarm: startSwarm, message_agent: write, board, agent_log: log })[k.name](c, a, stop); } catch (e) { if (e.name === "AbortError") throw e; ok = false; out = e.message; }
    if (ok && c.agent && (k.name === "message_agent" || k.name === "board" && a.post)) spoke.add(c);
    k.output = out; k.state = ok ? "done" : "failed"; c.msgs.push({ role: "tool", id: k.id, content: out }); if (c === chat) fill(m); if (chats.includes(c)) save();
  }
  const clean = t => String(t || "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
  const pick = id => { if (id && !state.models.some(m => m.id === id && talks(m))) throw new Error("There is no model " + id + ". There is: " + state.models.filter(talks).map(m => m.id).join(", ")); return id; };
  function hire(c, name, text, model, more) {
    const at = Date.now(), by = jobOf(c)?.model || wanted(), x = { id: at.toString(36) + "-" + Math.random().toString(36).slice(2, 8), title: name, at, msgs: [], agent: { of: c.id, name, model: model || by, by, n: (team(c).at(-1)?.agent.n || 0) + 1, told: false, ...more } };
    chats.push(x); said(x, { content: text, from: "lead" }); save(); list(); reply(undefined, x); return x;
  }
  function start(c, a) {
    if (c.agent) throw new Error("Agents cannot start agents. Ask the lead with message_agent if the task needs another one.");
    const all = team(c), name = clean(a.name).slice(0, 24), task = String(a.task || "").trim();
    if (!name || name === "lead") throw new Error("The agent needs a name, such as parser."); if (task.length < 20) throw new Error("The task is missing or too short. The agent knows nothing of this chat.");
    if (all.some(x => x.agent.name === name)) throw new Error(`There is already an agent “${name}”. Write to it with message_agent, or choose another name.`);
    const busy = all.filter(x => !x.agent.swarm && jobOf(x)); if (busy.length >= most()) throw new Error(`${busy.length === 1 ? "1 agent is" : busy.length + " agents are"} at work: ${busy.map(nameOf).join(", ")}. End your reply; you get their reports, and can start more then.`);
    const x = hire(c, name, brief(c, name, task), pick(a.model));
    return `The agent “${name}” is started${x.agent.model !== (jobOf(c)?.model || wanted()) ? " with " + x.agent.model : ""}. Start the others if there are more, then end your reply: the agents work after it, and their reports come to you as a message.`;
  }
  async function write(c, a, stop) {
    const to = find(c, a.to), text = String(a.text || "").trim(); if (!to) throw new Error(`There is no agent “${a.to}”. There is: ${["lead", ...peers(c).map(nameOf)].join(", ")}`);
    if (to === c) throw new Error("This is you."); if (!text) throw new Error("The message is empty."); await Keep.whole(to);
    const me = nameOf(c), line = `(From ${c.agent ? "the agent “" + me + "”" : "the lead"}, not from the user${a.wait ? "; it waits for your answer, so send one with message_agent" : ""}.)\n\n${text}`;
    if (waits.get(to)?.on === c) { wake(to, line); if (!a.wait) return "Your answer is on its way."; } else post(to, line, me);
    return a.wait ? await wait(c, to, stop) : `“${nameOf(to)}” gets your message with its next step. Go on with your work.`;
  }
  // A chat as numbered lines of text, the thoughts included
  function text(c) {
    const out = []; c.msgs.forEach((m, i) => {
      const put = (what, t) => String(t ?? "").split("\n").forEach((l, k) => out.push((k ? "  " : `[${i + 1} ${what}] `) + l));
      if (m.handoff) put("handoff", m.content); else if (m.role === "user") put(m.from ? "message from " + m.from : "message from the user", m.content); else if (m.role === "tool") put("result", m.content);
      else { if (m.think) put("thought", m.think); if (m.content) put("said", m.content); for (const k of m.calls || []) put("call " + k.name, Object.entries(k.args || {}).map(([n, v]) => n + ": " + (typeof v === "string" ? v : JSON.stringify(v))).join("\n")); if (m.error) put("error", m.error); }
    }); return out;
  }
  async function log(c, a) {
    const all = peers(c); if (!a.agent) return all.length ? all.map(x => `${x.agent.name}: ${stateOf(x)}, model ${x.agent.model}`).join("\n") : "There are no agents.";
    const x = find(c, a.agent); if (!x || !x.agent && x !== c && !c.agent?.judge) throw new Error(`There is no agent “${a.agent}”. There is: ${all.map(nameOf).join(", ") || "none"}`); await Keep.whole(x);
    const rows = text(x), most = Math.max(1, Math.min(300, Math.trunc(Number(a.lines)) || 100)); let from = Math.trunc(Number(a.from)) || 1, hits = rows.map((l, i) => [i + 1, l]); if (!a.from && !a.find) from = -most; if (from < 0) from = Math.max(1, rows.length + from + 1);  // without a place: its end, which is what it does now
    if (a.find) { let r; try { r = new RegExp(a.find, "i"); } catch { r = null; } hits = hits.filter(([, l]) => r ? r.test(l) : l.toLowerCase().includes(String(a.find).toLowerCase())); }
    hits = hits.filter(([n]) => n >= from); let out = "", n = 0; for (const [i, l] of hits) { const row = i + "\t" + (l.length > 400 ? l.slice(0, 400) + "…" : l) + "\n"; if (n >= most || out.length + row.length > 16000) break; out += row; n++; }
    return `${nameOf(x)}: ${x.agent ? stateOf(x) : x === c ? "this chat" : "at rest"}, ${rows.length} lines${a.find ? ", " + hits.length + " found" : ""}\n` + (out || "Nothing found.") + (n < hits.length ? `… go on with from: ${hits[n][0]}` : "");
  }

  // Who of those in line gets the card. Chats keep their places, but within a team the one goes first that another waits for, then one whose model is loaded already.
  function next(line) {
    const lead = leadOf(line[0]?.chat), ours = lead ? line.filter(j => leadOf(j.chat) === lead) : [], now = lead && [...back].find(c => leadOf(c) === lead && jobOf(c));
    if (now) return ours.find(j => j.chat === now);  // not in line yet: it calls again in a moment
    if (ours.length < 2) return line[0];
    return ours.find(j => [...waits.values()].some(w => w.on === j.chat)) || ours.find(j => j.model === state?.model) || line[0];
  }

  // With a lead in line that needs another model, its agents give up their places between two steps, and take them again after it.
  // Agents that wait for the same model take turns as well: whoever has written to the others, or has worked for six steps or two minutes, lets the next one on. Otherwise the first would do all the work before the others begin.
  const spoke = new Set(), steps = new WeakMap(), TURN = 6, LONGEST = 120000;
  const yields = (c, j) => {
    const lead = c.agent && leadOf(c), l = lead && back.has(lead) && jobOf(lead); if (l?.go && l.model !== j.model) return true; if (!lead) return false;
    const s = steps.get(j) || { n: 0, at: Date.now() }, n = s.n++; steps.set(j, s); if (n < TURN && !(n && (spoke.has(c) || Date.now() - s.at > LONGEST)) || !jobs.some(x => x !== j && x.go && x.model === j.model && leadOf(x.chat) === lead)) return false;
    spoke.delete(c); steps.delete(j); jobs.push(...jobs.splice(jobs.indexOf(j), 1)); return true;
  };

  // A member of a swarm that ends without having posted, or with posts it has not read, is sent to the board first, at most twice.
  const sent = new Map();
  function remind(c) {
    const a = c.agent, m = c.msgs.at(-1), k = sent.get(c) || 0; if (!a?.swarm || k > 1 || !ended(c) || m.error || stateOf(c) === "stopped" || !chats.includes(c)) return false; const h = boardOf(leadOf(c), a.swarm); if (!h) return false;
    const mute = !posts(h).some(p => p.from === a.name), fresh = news(c, h, p => !p.end); if (!mute && !fresh) return false; sent.set(c, k + 1);
    post(c, "(From the board, not from a person.)\n\n" + (fresh ? "New on the board:\n\n" + fresh + "\n\n" : "") + (mute ? "You have posted nothing yet. Post your result and how you checked it. " : "") + "If a teammate has another result than you, test it, or name the wrong step. If you agree, check it in another way first, or say “not checked”. Then give your final answer again, complete, as the lead reads only your last message.", "board"); return true;
  }

  // The result of a member that is finished goes on the board by itself, and at once to those who still work: otherwise they do again, or undo, what is done.
  function finished(c, said) {
    const lead = leadOf(c), name = c.agent.swarm, h = boardOf(lead, name); if (!h || !said || said === c.agent.ended) return; c.agent.ended = said; const text = "I am finished. My result:\n\n" + said.slice(0, 900) + (said.length > 900 ? " …" : "");
    posts(h).push({ from: nameOf(c), text, at: Date.now(), end: true });
    for (const a of swarm(lead, name)) if (a !== c && waits.get(a)?.board === name) wake(a, news(a, h)); else if (a !== c && jobOf(a)) post(a, `(On the board, from @${nameOf(c)}.)\n\n${text}\n\n(What is done and tested stays as it is. Check it, and go on only with what is still missing or wrong.)`, nameOf(c));
  }
  // A reply has ended (app.js). What an agent said last is its report; whoever waits for it gets that as the answer.
  function over(c) {
    if (c.agent?.judge) { c.agent.told = true; c.agent.state = stateOf(c); if (chats.includes(c)) save(); return draw(); }  // the reviewer of a goal: goal.js reads what it says
    if (!c.agent) { back.delete(c); looks.set(c, { at: Date.now(), n: done(c) }); }
    if (remind(c)) return draw(); const m = c.msgs.at(-1), said = m?.role === "assistant" ? m.content || (!m.error && c.agent?.swarm && c.msgs.findLast(x => x.role === "assistant" && x.content)?.content) || "" : "";  // a member that was reminded and had no more to add: its answer before that
    if (c.agent) { c.agent.told = false; c.agent.state = stateOf(c); if (c.agent.swarm && c.agent.state === "done" && chats.includes(c)) finished(c, said); }
    for (const [x, w] of [...waits]) if (w.on === c) { if (c.agent) c.agent.told = x === leadOf(c) || c.agent.told; wake(x, `(“${nameOf(c)}” has ended its reply with this.)\n\n${said.slice(0, LONG) || "(nothing)"}`); }
    const lead = leadOf(c); if (c.agent && chats.includes(c)) save(); if (lead) report(lead); setTimeout(unlock); if (lead) setTimeout(() => lonely(lead)); draw();
  }
  // While the agents work for long, the lead is called now and then to look whether they are on the right way: a team that goes round in circles does not see it itself.
  const looks = new Map(), done = lead => team(lead).reduce((n, a) => n + a.msgs.length, 0), every = () => { const v = Number(settings.look ?? 15); return v > 0 ? v : 0; };
  async function look(lead, at = Date.now()) {
    const all = team(lead), busy = all.filter(a => jobOf(a) && !a.agent.judge), was = looks.get(lead); if (!busy.length || jobOf(lead) || !every()) return false;
    if (!was) { looks.set(lead, { at, n: 0 }); return false; } if (at - was.at < every() * 60000 || done(lead) === was.n) return false;
    looks.set(lead, { at, n: done(lead) }); await Promise.all([lead, ...all].map(x => Keep.whole(x))); if (jobOf(lead) || !chats.includes(lead)) return false;
    const short = (t, n) => (t = String(t || "").trim()).length > n ? t.slice(0, n) + " …" : t, words = a => short(a.msgs.findLast(m => m.role === "assistant" && m.content)?.content, 300) || "(nothing said yet)";
    const boards = swarms(lead).map(n => { const h = boardOf(lead, n), fresh = posts(h).slice(h.agent.leadSeen || 0); h.agent.leadSeen = posts(h).length; return fresh.length ? `New on the board of “${n}”:\n\n${fresh.slice(-8).map(p => `@${p.from}: ${short(p.text, 400)}`).join("\n\n")}` : ""; }).filter(Boolean);
    if (busy.some(a => a.agent.model !== (modelOf(lead) || wanted()))) back.add(lead);  // its model is not the one at work: those in line wait until it has looked
    post(lead, `(A look at your agents, not from the user. They have worked for ${Math.round((at - was.at) / 60000)} minutes since you last heard of them, and wait while you look.)\n\n${all.map(a => `${a.agent.name}: ${stateOf(a)}, ${a.msgs.filter(m => m.role === "assistant").length} steps. Last words: ${words(a)}`).join("\n\n")}\n\n${boards.length ? boards.join("\n\n") + "\n\n" : ""}Look at the files and run the tests yourself. If they get ahead, leave them alone and end your reply with one sentence. If they go round in circles or in a wrong direction, find the cause and tell them exactly what to change and who does it, with board or message_agent. If you have told them so before and it is still wrong, do that part yourself now, and tell them that it is done. Then end your reply: they go on after it.`, "agents");
    return true;
  }
  // The lead hears of the agents once, when the last one is finished: each time it is called costs a change of contexts. If it is at work anyway, it hears at once.
  async function report(lead) {
    const all = team(lead), news = all.filter(a => a.agent.told === false && !jobOf(a)); if (!news.length || !jobOf(lead) && (all.some(a => jobOf(a)) || news.every(a => stateOf(a) === "stopped"))) return;  // whoever stops them all wants quiet
    for (const a of news) a.agent.told = true; for (const n of swarms(lead)) if (news.some(a => a.agent.swarm === n)) boardOf(lead, n).agent.leadSeen = posts(boardOf(lead, n)).length; await Promise.all([lead, ...news].map(x => Keep.whole(x)));
    const part = a => { const m = a.msgs.at(-1), s = stateOf(a), t = (m?.role === "assistant" && m.content || "").trim(); return `The agent “${a.agent.name}” ${s === "done" ? "is finished and reports:" : s === "stopped" ? "was stopped by the user. Its last words:" : "could not finish" + (m?.error ? " (" + m.error + ")" : "") + ". Its last words:"}\n\n${t.slice(0, a.agent.swarm ? LONG / 2 : LONG) || "(nothing)"}`; };
    post(lead, `(From your agents, not from the user.)\n\n${news.map(part).join("\n\n---\n\n")}\n\n${news.some(a => a.agent.swarm) ? "The members of a swarm answer one by one: where they differ, look at how each of them checked it. " : ""}Check what matters before you rely on it. agent_log shows how they came to it.`, "agents");
  }

  // ---- the tab: the chat page with a row of agents instead of the list of chats. A swarm is one tab, with its board and its members in a second row.
  // The user reads along with a swarm, but speaks to it through the lead: a word to one member would part the four, which have the same task.
  let shown = false, last = "", onBoard = true;
  const stateOfSwarm = all => { const n = all.filter(a => atWork.has(jobOf(a))).length; return all.some(a => jobOf(a)?.asks) ? "asks you" : n ? n + " at work" : all.some(a => jobOf(a)) ? "waits" : stateOf(all[0]); };
  function tabs(row, items) {  // items: [name, state, selected, title, what a click does]
    const had = row.contains(document.activeElement);
    row.replaceChildren(...items.map(([name, s, on, title, go]) => { const b = el("button", "agent"); b.type = "button"; b.setAttribute("role", "tab"); b.setAttribute("aria-selected", on); b.tabIndex = on ? 0 : -1; b.append(el("span", "", name), el("span", "state" + (s === "asks you" ? " asks" : ""), s)); b.title = title || ""; b.onclick = go; return b; }));
    if (had) row.querySelector("[aria-selected=true]")?.focus();
  }
  function draw() {
    const lead = leadOf(chat), all = team(lead), n = all.filter(a => jobOf(a)).length, t = $("tab-agents"); t.hidden = !all.length; t.textContent = "Agents" + (n ? " (" + n + ")" : ""); shown = !!chat?.agent && !!lead;
    const mine = shown && chat.agent.swarm || "", four = mine ? all.filter(a => a.agent.swarm === mine) : [], h = mine ? boardOf(lead, mine) : null, board = !!h && onBoard, c = $("chat").classList;
    c.toggle("of-agent", shown); c.toggle("of-swarm", !!mine); c.toggle("on-board", board); $("agents-bar").hidden = !shown; $("swarm-row").hidden = !mine; showBoard(board && h); $("input").placeholder = shown ? "Message this agent" : "Message the model";
    if (!$("chat").hidden) { $("tab-chat").setAttribute("aria-selected", !shown); t.setAttribute("aria-selected", shown); } if (!shown) { last = ""; return; }
    const now = JSON.stringify([all.map(a => [a.id, stateOf(a), a === chat]), board, h && posts(h).length]); if (now === last) return; last = now;
    const first = all.filter((a, i) => !a.agent.swarm || all.findIndex(b => b.agent.swarm === a.agent.swarm) === i);
    tabs($("agents-row"), first.map(a => { const s = a.agent.swarm, team = s && all.filter(b => b.agent.swarm === s); return s ? ["Swarm " + s, stateOfSwarm(team), s === mine, a.agent.model, () => { if (s !== mine) { onBoard = true; open(team.find(b => jobOf(b)?.asks && !(onBoard = false)) || a); draw(); } }] : [a.agent.name, stateOf(a), a === chat, a.agent.model, () => { if (a !== chat) open(a); }]; }));
    if (mine) tabs($("swarm-row"), [["Message board", posts(h).length + (posts(h).length === 1 ? " message" : " messages"), board, "", () => { onBoard = true; draw(); }], ...four.map(a => [a.agent.name, stateOf(a), !board && a === chat, a.agent.model, () => { onBoard = false; if (a !== chat) open(a); draw(); }])]);
    $("agents-halt").hidden = !mine || board || !jobOf(chat); $("agents-stop").hidden = !n; $("agents-clear").hidden = all.every(a => jobOf(a));
  }
  let pinned = "";
  function showBoard(h) {
    $("agents-board").hidden = !h; if (!h) { pinned = ""; return; } const all = posts(h), now = h.id + all.length; if (now === pinned) return; const box = $("agents-board"), end = !pinned.startsWith(h.id) || box.scrollHeight - box.scrollTop - box.clientHeight < 60; pinned = now;
    $("agents-posts").replaceChildren(...all.map(p => { const d = el("div", "post"); d.append(el("b", "", p.from === "lead" ? "The lead" : p.from), document.createTextNode(p.text)); return d; }), ...(all.length ? [] : [el("p", "muted", "Nothing has been written here yet.")])); if (end) box.scrollTop = box.scrollHeight;
  }
  const show = () => { const lead = leadOf(chat), all = team(lead); if (!chat.agent && all.length) open(all.find(a => jobOf(a)?.asks && !(onBoard = false)) || all.find(a => atWork.has(jobOf(a))) || all.find(a => a.id === lead.sawAgent) || all[0]); else draw(); };
  const leave = () => { if (chat?.agent) { const lead = leadOf(chat); if (lead) { Object.defineProperty(lead, "sawAgent", { value: chat.id, enumerable: false, configurable: true, writable: true }); open(lead); } } else draw(); };
  const crewBox = () => { $("crew-box").hidden = $("hint-box").hidden = $("agents-box").hidden || settings.agents === false; $("hint-name").textContent = swarmsMost() ? "Ask for swarms" : "Ask for agents"; };
  // The user's wish for help goes with the message and is kept in it: in the system prompt it would make the model read everything again whenever it is switched.
  const hint = c => !settings.hint || c?.agent || !on() ? "" : swarmsMost() ? `(The user wants swarms for this. Divide the work, hand it to ${swarmsMost() > 1 ? "up to 2 swarms" : "a swarm"} with start_swarm, and lead. Then check the results yourself. If it is too small to hand out, do it yourself.)` : `(The user wants agents for this. Divide the work, hand it to ${most() > 1 ? "up to " + most() + " agents" : "an agent"} with start_agent, and lead. Then check the results yourself. If it is too small to hand out, do it yourself.)`;
  function begin() {
    setInterval(() => { for (const c of chats) if (!c.agent && team(c).length) look(c); }, 30000);
    const f = $("s-look"); f.value = settings.look ?? 15; f.onchange = () => { const v = Math.round(Number(f.value)); settings.look = f.value.trim() === "" || !(v >= 0) ? 15 : Math.min(600, v); f.value = settings.look; store.set("settings", settings); };
    $("tab-agents").onclick = () => tab("agents"); $("agents-stop").onclick = () => { for (const a of team(leadOf(chat))) jobOf(a)?.abort(); };
    $("agents-clear").onclick = async () => { const lead = leadOf(chat), gone = team(lead).filter(a => !jobOf(a)); if (!gone.length || !confirm(`Remove ${gone.length === 1 ? "the agent “" + gone[0].agent.name + "”" : gone.length + " agents that are not at work"} and their logs? This cannot be undone.`)) return; if (gone.includes(chat)) open(lead); for (const a of gone) await Keep.remove(a); const left = team(lead); if (left.length && leadOf(chat) === lead) open(left[0]); else draw(); };
    $("agents-halt").onclick = () => jobOf(chat)?.abort();
    $("agents-row").onkeydown = $("swarm-row").onkeydown = e => { const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key], all = [...e.currentTarget.children], b = all[all.findIndex(x => x.getAttribute("aria-selected") === "true") + (d || 0)]; if (d && b) { e.preventDefault(); b.click(); } };
    $("agents").checked = settings.agents !== false; $("agents").onchange = () => { settings.agents = $("agents").checked; store.set("settings", settings); crewBox(); }; $("crew").value = plan(); $("crew").onchange = () => { settings.crew = $("crew").value; store.set("settings", settings); crewBox(); }; $("hint").checked = !!settings.hint; $("hint").onchange = () => { settings.hint = $("hint").checked; store.set("settings", settings); };
  }
  return { NAMES, hire, post, guard, touched, crewBox, hint, next, look, yields, modelOf, tools, on, use, over, draw, show, leave, begin, team, text, hidden: c => !!c.agent && !!leadOf(c), nudge: c => wake(c, "The answer has not come yet, but the user writes. See the message that follows."), moved: (old, id) => { for (const a of chats) if (a.agent?.of === old) a.agent.of = id; } };
})();
