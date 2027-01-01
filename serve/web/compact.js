// When a chat has nearly filled the model's context, the model writes a handoff document for itself. From then on it is sent the usual start (system prompt, tools, skills),
// the most recent messages and that document, in place of all that came before. Nothing is deleted: the chat keeps every message, and only what the model is sent gets shorter.
"use strict";
const Compact = (() => {
  const KEEP = .15, MOST = .2;  // the share of the context that the recent messages may take
  const at = () => { const v = Number(settings.compact ?? 80); return v > 0 ? Math.min(95, v) / 100 : 0; };
  const roomOf = id => state?.models?.find(m => m.id === id)?.context || state?.context || 0;
  const size = m => Math.ceil(((m.content || "").length + (m.calls ? (m.think || "").length + JSON.stringify(m.calls.map(k => k.args)).length : 0)) / 3.2) + (m.images?.length || 0) * 1000 + (m.picture ? 1000 : 0) + 8;
  const lastOf = msgs => msgs.findLastIndex(m => m.handoff?.done), sum = msgs => msgs.reduce((n, m) => n + size(m), 0);
  // Tokens in the context now: counted by the server up to the last reply, estimated for what came after it. 0: not known.
  function used(msgs) { const i = msgs.findLastIndex(m => m.used); return i < 0 || i <= lastOf(msgs) ? 0 : msgs[i].used + sum(msgs.slice(i + 1)); }

  const SPARE = 5000;  // what the handoff document may take, with the request for it
  // How long the next reply may become, so that there is room left for the document (an idea seen in Strata). 0: no limit
  function left(msgs, model) { const room = roomOf(model), now = used(msgs) || sum(view(msgs)) + 12000; return at() && room > 4 * SPARE ? Math.max(1000, room - now - SPARE) : 0; }
  const CUT = "(Automatic message, not from the user. Your last reply was cut off, because the context was full; whatever it was writing is not saved, and a tool call in it was not made. Go on from there. Write long files in several parts: the first with write_file, the others with edit_file.)";

  const ASK = `(Automatic message, not from the user. Your context is nearly full. Write a handoff document now: after it, you go on with only the most recent messages and this document. Everything else is gone for you, so what is missing in it is lost. Do not use tools and do not go on with the work; write only the document, at most about 2,000 words:

1. What the user wants: the task, in the user's own words where they matter, with all limits, preferences and decisions, also those from earlier.
2. What is done: results, files changed or made, with their paths, and how each was checked.
3. What was learned: causes found, things that did not work and why, names, numbers and commands that are still needed.
4. Where you are right now, and the next steps in order. Questions that are open. Agents at work, and what each of them does.
5. Skills worth reading again for the rest.

Point to files by path instead of copying what is in them. Leave out passwords and keys. Mark what you are not sure of.)`;
  const NOTE = "(The older part of this conversation was taken out, because the context was nearly full. Here are the most recent messages; a handoff document about everything before them follows.)";
  const lead = c => "(Automatic message, not from the user. This is the handoff document you wrote when the context was nearly full. It stands for everything that is no longer above. Go on where you were; if the user's last message has no answer yet, answer it.)\n\n" + c;

  // What the model is sent of these messages
  function view(msgs) {
    const all = msgs.filter(m => !m.handoff || m.handoff.done), h = lastOf(all); if (h < 0) return all.length === msgs.length ? msgs : all;
    const near = all.slice(Math.max(0, h - all[h].handoff.keep), h).filter(m => !m.handoff);
    const task = all[0]?.from && !near.includes(all[0]) ? [all[0]] : [];  // an agent keeps its task, word for word
    return [...task, ...(near[0]?.role === "user" && !near[0].steer ? [] : [{ role: "user", content: NOTE }]), ...near, { role: "user", steer: true, content: lead(all[h].content) }, ...all.slice(h + 1)];
  }
  // How many of the last messages stay, and how many of them are left out of what the document is written from, as it would not fit otherwise
  function plan(msgs, room) {
    const first = lastOf(msgs) + 1; let i = msgs.length, n = 0, from = msgs.length;  // a cut stands before a user's message or a reply, never between a call and its result
    while (i > first) { n += size(msgs[--i]); if (n > room * MOST && from < msgs.length) break; if (msgs[i].role !== "tool") from = i; if (n >= room * KEEP && from === i) break; }
    let end = msgs.length, over = used(msgs) + SPARE - room * .97; while (over > 0 && end > from) { over -= size(msgs[--end]); while (end > from && msgs[end].role === "tool") over -= size(msgs[--end]); }
    return from <= first ? null : { keep: msgs.length - from, end };  // nothing older to take out
  }
  function due(c, model) { const room = roomOf(model), p = at(); return !!p && room > 0 && !c.msgs.at(-1)?.handoff && c.noCompact !== c.msgs.length && used(c.msgs) >= room * p && !!plan(c.msgs, room); }
  async function write(c, stop) {
    const { keep, end } = plan(c.msgs, roomOf(stop.model)), m = await turn(c, stop, null, { handoff: { keep }, msgs: [...c.msgs.slice(0, end), { role: "user", steer: true, content: ASK }] });
    settle(c, m); if (stop.signal.aborted) throw new DOMException("", "AbortError");
  }
  // The document is written (or not): it takes its place among the messages.
  function settle(c, m) {
    const ok = !m.error && !m.calls && m.content?.trim() && !/^Stopped/.test(m.stats || ""), old = m.box;
    if (ok) { m.role = "user"; m.steer = true; m.handoff.done = true; delete m.think; delete m.used; if (c === chat && old?.isConnected) old.replaceWith(message(m)); }
    else { c.msgs.splice(c.msgs.indexOf(m), 1); old?.remove(); Object.defineProperty(c, "noCompact", { value: c.msgs.length, enumerable: false, configurable: true, writable: true }); if (m.error || m.calls) toast("The chat could not be compacted" + (m.error ? ": " + m.error : ", as the model used a tool instead.")); }
    if (chats.includes(c)) save(); return ok;
  }
  function box(m, b) {
    b.className = "msg handoff"; const d = el("details"); d.append(el("summary", "", "The context was nearly full. The model goes on from this handoff document and the last " + num(m.handoff.keep) + " messages."), markdown(m.content)); b.replaceChildren(d); return b;
  }
  function begin() { const f = $("s-compact"); f.value = settings.compact ?? 80; f.onchange = () => { const v = Math.round(Number(f.value)); settings.compact = f.value.trim() === "" || !(v >= 0) ? 80 : v === 0 ? 0 : Math.min(95, Math.max(20, v)); f.value = settings.compact; store.set("settings", settings); }; }
  return { view, plan, used, due, left, CUT, write, settle, box, begin };
})();
