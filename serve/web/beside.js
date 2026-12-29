// "Answer at once": while the model works, a copy of it with the same context answers the user. At the next step, such as a tool's result, the working model is told the
// question and the answer. If no copy can answer just now (another model has the graphics card, or there is too little RAM), the message steers instead.
"use strict";
const Beside = (() => {
  const live = [];  // {c, q, images, m: the message it becomes, stop, done}
  const of = c => live.filter(a => a.c === c);
  // What the working model gets to read. It must not forbid the subject: told not to repeat the answer, a model went in circles when the user came back to it.
  const words = (m, over) => `(For your information. While you were working, the user asked: “${m.content}” You have already answered this, in a reply beside your work, and the user has read it: “${m.beside.text.trim() || "(it was stopped before it said anything)"}” So nothing is open here. Should the user come back to it, talk about it as freely as about anything else you said.${over ? "" : " If it changes what the user wants, change your work accordingly. Now go on with your task where you were, and finish it as the user asked at first."})`;

  // Whether the work had ended already when this answer came: then there is no task to go on with.
  const over = (msgs, m) => { const x = msgs.slice(0, msgs.indexOf(m)).findLast(y => !y.beside); return x?.role === "assistant" && !x.calls; };

  function box(m, b) {
    const q = el("div", "msg user", m.content), r = el("div", "msg assistant beside"), a = of(chat).find(x => x.m === m); b.className = "aside";
    if (m.images) { const p = el("div", "pictures"); p.append(...m.images.map(u => { const i = el("img"); i.src = u; i.alt = "Attached image"; return i; })); q.prepend(p); }
    r.append(el("p", "muted small", "Answered while the work goes on")); if (m.beside.think) { const d = el("details", "thought"); d.open = !!a && !m.beside.text; d.append(el("summary", "", a && !m.beside.text ? "Thinking…" : "Thoughts"), el("div", "", m.beside.think)); r.append(d); if (d.open) queueMicrotask(() => { d.lastChild.scrollTop = d.lastChild.scrollHeight; }); }
    if (m.beside.text) r.append(markdown(m.beside.text)); const foot = el("div", "foot"); foot.append(el("span", "", a ? m.beside.note || "Waiting…" : m.beside.stats || ""));
    if (a) { const s = el("button", "", "Stop"); s.type = "button"; s.onclick = () => a.stop.abort(); foot.append(s); } else if (m.beside.text) { const k = el("button", "", "Copy"); k.type = "button"; k.onclick = () => copy(k, m.beside.text); foot.append(k); }
    r.append(foot); b.replaceChildren(q, r); return b;
  }
  const show = a => { if (a.c !== chat || !a.m.box?.isConnected) return; const s = $("scroll"), end = s.scrollHeight - s.scrollTop - s.clientHeight < 80; box(a.m, a.m.box); if (end) s.scrollTop = s.scrollHeight; };

  // The same messages and tools as the work has, so that the copy reads almost nothing anew. Calls that still run get a word instead of their result.
  async function context(a) {
    const j = jobOf(a.c), now = j?.m, msgs = []; let calls = [];
    for (const x of a.c.msgs) { if (x === now && !x.calls) continue; msgs.push(x); if (x.calls) calls = x.calls.map(k => k.id); if (x.role === "tool") calls = calls.filter(i => i !== x.id); }
    const last = msgs.findLastIndex(x => x.calls), open = calls.map(id => ({ role: "tool", id, content: "(This is still running.)" })); let at = last + 1; while (msgs[at]?.role === "tool") at++; msgs.splice(at, 0, ...open);
    const sofar = now && !now.calls ? (now.content || now.think || "").slice(-6000) : "";
    return { msgs, ask: "(You are at work on the task above, and it goes on. Meanwhile the user asks you something. Answer only this, directly and briefly, in plain text. Do not use tools and do not go on with the task here: the one of you at work does that, and will be told what was said."
      + (open.length ? " A tool of the task is running right now." : "") + (sofar ? " So far the work has come to this, unfinished:\n\n" + sofar + "\n\n" : " ") + "The user writes:)\n\n" + a.m.content };
  }

  async function ask(c, x) {
    const m = { role: "user", content: x.content, ...(x.images?.length ? { images: x.images } : {}), beside: { text: "", think: "" }, steer: true }, a = { c, m, stop: new AbortController(), done: false }; live.push(a); c.at = Date.now();
    if (c === chat) { $("log").append(message(m)); $("scroll").scrollTop = $("scroll").scrollHeight; } const s = m.beside; let dirty = true, why = ""; const timer = setInterval(() => { if (dirty) { dirty = false; show(a); } }, 100);
    try {
      const { msgs, ask } = await context(a), body = await request(c, jobOf(c)?.model, [...msgs, { role: "user", content: ask, images: m.images, steer: true }]); delete body.resumable;
      const r = await fetch("/api/beside", { method: "POST", headers: headers(), body: JSON.stringify(body), signal: a.stop.signal }); if (!r.ok) { const v = await r.json().catch(() => ({})); throw new Error(v.error?.message || "HTTP " + r.status); }
      const reader = r.body.pipeThrough(new TextDecoderStream()).getReader(); let buf = "", done = false, tool = false;
      while (!done) {
        const y = await reader.read(); if (y.done) break; buf += y.value;
        for (let k; (k = buf.indexOf("\n\n")) >= 0; buf = buf.slice(k + 2)) {
          const line = buf.slice(0, k); if (!line.startsWith("data: ")) continue; if (line === "data: [DONE]") { done = true; break; } const v = JSON.parse(line.slice(6)); if (v.error) throw new Error(v.error.message); dirty = true;
          if (v.prompt_progress) s.note = "Reading, " + num(v.prompt_progress.processed) + " of " + num(v.prompt_progress.total) + " tokens"; const d = v.choices?.[0]?.delta; if (!d) continue;
          if (d.tool_calls) tool = true; if (d.reasoning_content || d.content) { s.think += d.reasoning_content || ""; s.text += d.content || ""; s.note = "Writing…"; } if (v.timings) s.stats = num(v.timings.predicted_n) + " tokens, first token after " + secs(v.timings.first_token_ms / 1000);
        }
      }
      if (!done) throw new Error("the connection was lost"); if (!s.text.trim()) throw new Error(tool ? "it wanted to use a tool" : "it gave no answer");
    } catch (e) { if (a.stop.signal.aborted) s.stats = "Stopped"; else why = e instanceof TypeError ? "the server cannot be reached" : e.message; }
    clearInterval(timer); delete s.note; if (!s.think) delete s.think; live.splice(live.indexOf(a), 1);
    if (why || !s.text) {  // no answer: the message itself is not lost
      m.box?.remove(); if (why) { Waiting.add(c, { content: x.content, images: x.images, now: true }); if (c === chat) toast(`No copy could answer now (${why}). The message goes along with the next step.`); } return;
    }
    (ready()[c.id] ||= []).push(m); if (jobOf(c)) keep(); else { tell(c); if (chats.includes(c)) save(); } show(a); if (c === chat) inLine(); else toast(`Answered in “${c.title}”.`);
  }
  let kept = null; const ready = () => kept ||= store.get("beside", {}), keep = () => store.set("beside", ready());  // {chat: answers that the working model does not know of yet}. They outlive the page
  function tell(c) { const l = ready()[c.id] || []; if (l.length) { delete ready()[c.id]; c.msgs.push(...l); keep(); } return l.length; }
  const forget = c => { for (const a of of(c)) a.stop.abort(); if (ready()[c.id]) { delete ready()[c.id]; keep(); } };
  // Those that are not among the chat's messages yet stand at its end.
  function draw(c) { for (const m of [...(ready()[c.id] || []), ...of(c).map(a => a.m)]) $("log").append(message(m)); }
  return { ask, tell, forget, draw, box, words, over };
})();
