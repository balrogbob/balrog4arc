// Agents: the model of a chat (the lead) can hand work to helpers. Each agent is a chat of its own with an empty context: the usual start and the lead's task. It uses the same
// tools in the same workspace, and its last message goes back to the lead as a report. Lead and agents write to each other, and the user can write to each of them.
// One reply is at work at a time (jobs in app.js). An agent keeps the card until it is finished or waits for an answer, as every change of chat costs time.
"use strict";
const Agents = (() => {
  const MOST = 4, LONG = 8000, NAMES = ["start_agent", "message_agent", "agent_log"];
  const back = new Set();  // those that just got their answer and are about to take their place in line again
  const waits = new Map();  // chat: {ok, on}. Chats whose tool call waits for the answer of another one
  const leadOf = c => c?.agent ? chats.find(x => x.id === c.agent.of) || null : c, team = lead => lead ? chats.filter(x => x.agent?.of === lead.id).sort((a, b) => a.agent.n - b.agent.n) : [];
  // While an agent with another model is at work, the server's model is that one: a lead whose user chose none goes on with its own.
  const modelOf = c => c.agent ? c.agent.model : store.get("model", "") ? "" : team(c).at(-1)?.agent.by;
  const nameOf = c => c.agent ? c.agent.name : "lead", find = (c, name) => { const lead = leadOf(c), n = String(name || "").trim().toLowerCase(); return n === "lead" ? lead : team(lead).find(a => a.agent.name === n) || null; };
  const ended = c => { const m = c.msgs.at(-1); return m?.role === "assistant" && !m.calls && !m.rid; };
  function stateOf(a) {
    const j = jobOf(a), w = waits.get(a); if (w) return "waits for " + nameOf(w.on); if (j) return j.asks ? "asks you" : j.go ? "in line" : "working";
    return a.stub ? a.agent.state || "done" : !ended(a) ? "interrupted" : a.msgs.at(-1).error ? "failed" : /^Stopped/.test(a.msgs.at(-1).stats || "") ? "stopped" : "done";
  }
  const on = () => settings.agents !== false && !state?.relay && (settings.ws && !!space?.folder || mcpTools().length > 0);

  // The same list for the lead and its agents, in the same words: then they share the start of their contexts, which has to be read only once.
  function tools() {
    const models = (state?.models || []).filter(talks).map(m => m.id), s = (description, more = {}) => ({ type: "string", description, ...more }), f = (name, description, properties, required) => ({ type: "function", function: { name, description, parameters: { type: "object", properties, required } } });
    return [
      f("start_agent", `Starts a helper that works on one task of its own, in the same folder with the same tools, and reports back. Only the lead (the chat with the user) can do this; at most ${MOST} work at once. The agent knows nothing of this chat, so the task must say everything: goal, files it may change, limits, how to test, what to report. You get its report as a message when the agents are finished; end your reply after starting them. Read the skill lead-agents first.`,
        { name: s("Short name, such as parser or tests: small letters, digits and dashes"), task: s("The whole task, as for a colleague who has seen nothing of it"), ...(models.length > 1 ? { model: s("Only if another model suits the task better: a fast one for simple, well described work. Changing models takes time. Without it, the agent uses your model.", { enum: models }) } : {}) }, ["name", "task"]),
      f("message_agent", "Writes to another agent, or to the lead. It gets the message with its next step, or takes its work up again if it was finished. Use it for questions, answers, new details, and to ask the owner of a file for a change in it.",
        { to: s('Name of the agent, or "lead"'), text: s("The message, with all that is needed to act on it"), wait: { type: "boolean", description: "true: wait here until it answers, and get the answer as the result. Only if you cannot go on without it." } }, ["to", "text"]),
      f("agent_log", "Without an agent: lists the agents and what they are doing. With one: reads its full log as numbered lines, with its thoughts, tool calls and their results. Use find to search, for example for the step at which a mistake was made. Your own log is there too, under your own name: what was taken out of your context can still be read in it.",
        { agent: s('Name of the agent, or "lead" for the lead itself'), find: s("Only lines with this text or regular expression"), from: { type: "integer", description: "First line to show. Negative: counted from the end" }, lines: { type: "integer", description: "How many lines, at most 300 (default 100)" } }, []),
    ];
  }

  const brief = (c, name, task) => `You are the agent “${name}”. The lead, a model that works with the user, gives you the task below. You share its folder with its other agents; agent_log without a name lists them. Work on your task by yourself with the tools; nobody sees what you write in between.
- Change only files that belong to your task. If another agent owns a file, ask it for the change with message_agent.
- If another agent asks you for a change, make it if it conflicts with neither the code nor your task, and tell it what you did. Otherwise say why not.
- If something important is unclear, ask the lead with message_agent and wait.
- Your last message is your report, and the only thing the lead reads: what you did, which files changed, what you ran and how it went, what is open. Keep it short and exact. Say plainly what did not work.

The task:

${task}`;

  // Puts a message before a chat: with its next step if it works (one that waits for an answer goes on waiting, and reads this after it), otherwise as the start of a new reply.
  function post(c, content, from) {
    const x = { content, from }; if (jobOf(c)) { Waiting.add(c, { ...x, now: true }); return; }
    said(c, x); save(); list(); reply(undefined, c);
  }
  function wake(c, text) { const w = waits.get(c); if (!w) return false; waits.delete(c); back.add(c); w.ok(text); return true; }
  // A call that waits lets go of the graphics card, or the one that should answer could never work.
  async function wait(c, on, stop) {
    const text = await new Promise((ok, no) => { waits.set(c, { ok, on }); stop.signal.addEventListener("abort", () => { waits.delete(c); no(new DOMException("", "AbortError")); }, { once: true }); if (working === stop) working = null; moveUp(); setTimeout(unlock); });
    jobsMoved(); try { await myTurn(stop); } finally { back.delete(c); } return text;
  }
  function unlock() {  // everybody waits for somebody: the one who waits longest goes on without an answer
    if (working || !waits.size || jobs.some(j => j.go) || jobs.some(j => !waits.has(j.chat))) return;
    const told = [...waits.keys()].find(c => Waiting.of(c).some(x => x.now)); if (told) { wake(told, "No answer yet, but there is a message for you. See below."); return; }
    wake(waits.keys().next().value, "No answer came: all who could give one are waiting or finished. Decide by yourself, or end your reply and say what is open.");
  }

  async function use(c, m, k, stop) {
    let out = "", ok = true; const a = k.args || {};
    try { out = await ({ start_agent: start, message_agent: write, agent_log: log })[k.name](c, a, stop); } catch (e) { if (e.name === "AbortError") throw e; ok = false; out = e.message; }
    k.output = out; k.state = ok ? "done" : "failed"; c.msgs.push({ role: "tool", id: k.id, content: out }); if (c === chat) fill(m); if (chats.includes(c)) save();
  }
  function start(c, a) {
    if (c.agent) throw new Error("Agents cannot start agents. Ask the lead with message_agent if the task needs another one.");
    const all = team(c), name = String(a.name || "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 24), task = String(a.task || "").trim();
    if (!name || name === "lead") throw new Error("The agent needs a name, such as parser."); if (task.length < 20) throw new Error("The task is missing or too short. The agent knows nothing of this chat.");
    if (all.some(x => x.agent.name === name)) throw new Error(`There is already an agent “${name}”. Write to it with message_agent, or choose another name.`);
    const busy = all.filter(x => jobOf(x)); if (busy.length >= MOST) throw new Error(`${MOST} agents are at work: ${busy.map(nameOf).join(", ")}. End your reply; you get their reports, and can start more then.`);
    if (a.model && !state.models.some(m => m.id === a.model && talks(m))) throw new Error("There is no model " + a.model + ". There is: " + state.models.filter(talks).map(m => m.id).join(", "));
    const at = Date.now(), x = { id: at.toString(36) + "-" + Math.random().toString(36).slice(2, 8), title: name, at, msgs: [], agent: { of: c.id, name, model: a.model || jobOf(c)?.model || wanted(), by: jobOf(c)?.model || wanted(), n: (all.at(-1)?.agent.n || 0) + 1, told: false } };
    chats.push(x); said(x, { content: brief(c, name, task), from: "lead" }); save(); list(); reply(undefined, x);
    return `The agent “${name}” is started${x.agent.model !== (jobOf(c)?.model || wanted()) ? " with " + x.agent.model : ""}. Start the others if there are more, then end your reply: the agents work after it, and their reports come to you as a message.`;
  }
  async function write(c, a, stop) {
    const to = find(c, a.to), text = String(a.text || "").trim(); if (!to) throw new Error(`There is no agent “${a.to}”. There is: ${["lead", ...team(leadOf(c)).map(nameOf)].join(", ")}`);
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
    const lead = leadOf(c), all = team(lead); if (!a.agent) return all.length ? all.map(x => `${x.agent.name}: ${stateOf(x)}, model ${x.agent.model}`).join("\n") : "There are no agents.";
    const x = find(c, a.agent); if (!x || !x.agent && x !== c) throw new Error(`There is no agent “${a.agent}”. There is: ${all.map(nameOf).join(", ") || "none"}`); await Keep.whole(x);
    const rows = text(x), most = Math.max(1, Math.min(300, Math.trunc(Number(a.lines)) || 100)); let from = Math.trunc(Number(a.from)) || 1, hits = rows.map((l, i) => [i + 1, l]); if (from < 0) from = Math.max(1, rows.length + from + 1);
    if (a.find) { let r; try { r = new RegExp(a.find, "i"); } catch { r = null; } hits = hits.filter(([, l]) => r ? r.test(l) : l.toLowerCase().includes(String(a.find).toLowerCase())); }
    hits = hits.filter(([n]) => n >= from); let out = "", n = 0; for (const [i, l] of hits) { const row = i + "\t" + (l.length > 400 ? l.slice(0, 400) + "…" : l) + "\n"; if (n >= most || out.length + row.length > 16000) break; out += row; n++; }
    return `${nameOf(x)}: ${x.agent ? stateOf(x) : "this chat"}, ${rows.length} lines${a.find ? ", " + hits.length + " found" : ""}\n` + (out || "Nothing found.") + (n < hits.length ? `… go on with from: ${hits[n][0]}` : "");
  }

  // Who of those in line gets the card. Chats keep their places, but within a team the one goes first that another waits for, then one whose model is loaded already.
  function next(line) {
    const lead = leadOf(line[0]?.chat), ours = lead ? line.filter(j => leadOf(j.chat) === lead) : [], now = lead && [...back].find(c => leadOf(c) === lead && jobOf(c));
    if (now) return ours.find(j => j.chat === now);  // not in line yet: it calls again in a moment
    if (ours.length < 2) return line[0];
    return ours.find(j => [...waits.values()].some(w => w.on === j.chat)) || ours.find(j => j.model === state?.model) || line[0];
  }

  // A reply has ended (app.js). What an agent said last is its report; whoever waits for it gets that as the answer.
  function over(c) {
    const m = c.msgs.at(-1), said = m?.role === "assistant" ? m.content || "" : "";
    if (c.agent) { c.agent.told = false; c.agent.state = stateOf(c); }
    for (const [x, w] of [...waits]) if (w.on === c) { if (c.agent) c.agent.told = x === leadOf(c) || c.agent.told; wake(x, `(“${nameOf(c)}” has ended its reply with this.)\n\n${said.slice(0, LONG) || "(nothing)"}`); }
    const lead = leadOf(c); if (c.agent && chats.includes(c)) save(); if (lead) report(lead); setTimeout(unlock); draw();
  }
  // The lead hears of the agents once, when the last one is finished: each time it is called costs a change of contexts. If it is at work anyway, it hears at once.
  async function report(lead) {
    const all = team(lead), news = all.filter(a => a.agent.told === false && !jobOf(a)); if (!news.length || !jobOf(lead) && (all.some(a => jobOf(a)) || news.every(a => stateOf(a) === "stopped"))) return;  // whoever stops them all wants quiet
    for (const a of news) a.agent.told = true; await Promise.all([lead, ...news].map(x => Keep.whole(x)));
    const part = a => { const m = a.msgs.at(-1), s = stateOf(a), t = (m?.role === "assistant" && m.content || "").trim(); return `The agent “${a.agent.name}” ${s === "done" ? "is finished and reports:" : s === "stopped" ? "was stopped by the user. Its last words:" : "could not finish" + (m?.error ? " (" + m.error + ")" : "") + ". Its last words:"}\n\n${t.slice(0, LONG) || "(nothing)"}`; };
    post(lead, `(From your agents, not from the user.)\n\n${news.map(part).join("\n\n---\n\n")}\n\nCheck what matters before you rely on it. agent_log shows how they came to it.`, "agents");
  }

  // ---- the tab: the chat page with a row of agents instead of the list of chats
  let shown = false, last = "";
  function draw() {
    const lead = leadOf(chat), all = team(lead), n = all.filter(a => jobOf(a)).length, t = $("tab-agents"); t.hidden = !all.length; t.textContent = "Agents" + (n ? " (" + n + ")" : ""); shown = !!chat?.agent && !!lead;
    $("chat").classList.toggle("of-agent", shown); $("agents-bar").hidden = !shown; $("input").placeholder = shown ? "Message this agent" : "Message the model";
    if (!$("chat").hidden) { $("tab-chat").setAttribute("aria-selected", !shown); t.setAttribute("aria-selected", shown); } if (!shown) { last = ""; return; }
    const now = JSON.stringify(all.map(a => [a.id, stateOf(a), a === chat])); if (now === last) return; last = now; const had = $("agents-row").contains(document.activeElement);
    $("agents-row").replaceChildren(...all.map(a => { const b = el("button", "agent"); b.type = "button"; b.setAttribute("role", "tab"); b.setAttribute("aria-selected", a === chat); b.tabIndex = a === chat ? 0 : -1; const s = stateOf(a); b.append(el("span", "", a.agent.name), el("span", "state" + (s === "asks you" ? " asks" : ""), s)); b.title = a.agent.model; b.onclick = () => { if (a !== chat) open(a); }; return b; }));
    if (had) $("agents-row").querySelector("[aria-selected=true]")?.focus(); $("agents-stop").hidden = !n; $("agents-clear").hidden = all.every(a => jobOf(a));
  }
  const show = () => { const lead = leadOf(chat), all = team(lead); if (!chat.agent && all.length) open(all.find(a => jobOf(a)?.asks) || all.find(a => working?.chat === a) || all.find(a => a.id === lead.sawAgent) || all[0]); else draw(); };
  const leave = () => { if (chat?.agent) { const lead = leadOf(chat); if (lead) { Object.defineProperty(lead, "sawAgent", { value: chat.id, enumerable: false, configurable: true, writable: true }); open(lead); } } else draw(); };
  function begin() {
    $("tab-agents").onclick = () => tab("agents"); $("agents-stop").onclick = () => { for (const a of team(leadOf(chat))) jobOf(a)?.abort(); };
    $("agents-clear").onclick = async () => { const lead = leadOf(chat), gone = team(lead).filter(a => !jobOf(a)); if (!gone.length || !confirm(`Remove ${gone.length === 1 ? "the agent “" + gone[0].agent.name + "”" : gone.length + " agents that are not at work"} and their logs? This cannot be undone.`)) return; if (gone.includes(chat)) open(lead); for (const a of gone) await Keep.remove(a); const left = team(lead); if (left.length && leadOf(chat) === lead) open(left[0]); else draw(); };
    $("agents-row").onkeydown = e => { const all = team(leadOf(chat)), i = all.indexOf(chat) + ({ ArrowRight: 1, ArrowLeft: -1 }[e.key] || 0); if (i !== all.indexOf(chat) && all[i]) { e.preventDefault(); open(all[i]); } };
    $("agents").checked = settings.agents !== false; $("agents").onchange = () => { settings.agents = $("agents").checked; store.set("settings", settings); };
  }
  return { NAMES, next, modelOf, tools, on, use, over, draw, show, leave, begin, team, text, hidden: c => !!c.agent && !!leadOf(c), nudge: c => wake(c, "The answer has not come yet, but the user writes. See the message that follows."), moved: (old, id) => { for (const a of chats) if (a.agent?.of === old) a.agent.of = id; } };
})();
