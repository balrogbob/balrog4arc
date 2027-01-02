// A goal for a chat: whenever the model ends its reply, it gets an automatic message and goes on, until the goal is met or the rounds are used up. A reviewer, an agent with the same model and a context
// of its own, can judge each round. A chat can also get a message after some minutes without one. Only the browser in which this was set does it, and its page has to stay open.
"use strict";
const Goal = (() => {
  const ROUNDS = 25, AGAIN = 60000, QUIET = 180000, IDLE = "Look at where the work stands. If something is left to do, go on with it. Otherwise say in one sentence that nothing is left.";
  const of = (c, kind = "goals") => store.get(kind, {})[c?.id], put = (c, v, kind = "goals") => { const all = store.get(kind, {}); if (v) all[c.id] = v; else delete all[c.id]; store.set(kind, all); };  // read anew each time: another tab of this browser may have changed it
  const change = (c, v) => { const g = of(c); if (g) put(c, { ...g, ...v, beat: Date.now() }); draw(); };
  const busy = c => !!jobOf(c) || Agents.team(c).some(a => jobOf(a)), moving = new Set(), judgeOf = c => Agents.team(c).find(a => a.agent.judge);
  const rules = g => g.check === "none" ? "" : `(This is a goal, and you work on it without the user. Each time you end your reply, ${g.check === "self" ? "you get an automatic message and go on, until you have reached it" : "a reviewer checks the work, and you get the findings and go on, until the reviewer finds the goal met"}. So go as far as you can in each reply, and check your results with the tools.${g.check === "self" ? " Write GOAL MET as the last line only when the whole goal is reached and you have checked every part of it." : ""} If you cannot go on without the user, write a last line that begins with BLOCKED: and says what you need.)`;
  const VERDICT = "End with one line of its own: GOAL MET if every part of the goal is reached and you have seen it for yourself, otherwise NOT MET.";
  const brief = (g, said) => `You are the reviewer. Another model, the lead, works towards a goal that the user has set. Judge whether it is reached. You see only what is in this message; find out the rest with the tools you have: look at the files, run the programs and tests${Agents.on() ? ", and read the lead's log with agent_log" : ""}.

- Only check. Do not change the lead's files, and do not write to the lead: it gets your last message.
- Do not believe what the lead says without looking. Take the goal part by part, and say for each part how you checked it. If you cannot check something, say so.
- Ask for nothing that the goal does not ask for.
- If something is missing, name it exactly, the most important first: what is wrong, how you saw it, and what must be true in the end.
- ${VERDICT}

The goal:

${g.goal}

What the lead said last:

${said}`;
  const last = c => { const t = (c.msgs.findLast(m => m.role === "assistant" && m.content)?.content || "(nothing)").trim(); return t.length > 8000 ? "… " + t.slice(-8000) : t; };
  const verdict = t => { const all = [...String(t || "").matchAll(/^[\s*#_>`-]*(GOAL MET|NOT MET)\b/gim)]; return all.length ? all.at(-1)[1].toUpperCase() : ""; };

  function pause(c, why) { change(c, { state: "paused", why, asked: false }); if (c !== chat) toast(`“${c.title}” has paused: ${why}`); }
  function met(c) { change(c, { state: "met", why: "", asked: false }); toast(`“${c.title}” has reached its goal.`); }
  function send(c, g, text) {
    if (g.n >= g.most) return pause(c, `The ${g.most} rounds are used up.`); change(c, { n: g.n + 1, asked: false, odd: false });
    Agents.post(c, `(Automatic message for the goal, not typed by the user. Round ${g.n + 1} of ${g.most}.)\n\n${text}${g.check === "none" ? "" : (g.text ? "\n\n" + g.text : "") + "\n\nThe goal:\n\n" + g.goal + "\n\n" + rules(g)}`, "goal");
  }
  async function review(c, g, text) {
    const r = judgeOf(c); change(c, { asked: true }); if (!r) { Agents.hire(c, "reviewer", brief(g, last(c)), "", { judge: true }); return; }
    await Keep.whole(r); Agents.post(r, text || `The lead has gone on and ended its reply again. Judge anew: look first at what you found missing, then at the rest of the goal. ${VERDICT}\n\nThe goal:\n\n${g.goal}\n\nWhat the lead said last:\n\n${last(c)}`, "goal");
  }
  // The chat is at rest: what comes next?
  async function next(c) {
    if (moving.has(c)) return; moving.add(c);
    try {
      await Keep.whole(c); let g = of(c), m = c.msgs.at(-1), r = judgeOf(c); if (c.stub || g?.state !== "on" || busy(c) || !chats.includes(c)) return;
      if (m?.rid) { change(c, {}); return Keep.open(c); }  // its reply goes on without this page
      if (g.asked && r) { await Keep.whole(r); const v = r.msgs.at(-1); if (v?.rid) { change(c, {}); return Keep.open(r); } if (v?.role === "assistant" && !v.calls && !v.error && !/^Stopped/.test(v.stats || "")) return await judged(r); return await review(c, g); }
      if (m?.role !== "assistant" || m.calls) return send(c, g, "You were interrupted in the middle of your work. Look at where you are, and go on.");
      if (/keeps making the same call/.test(m.error || "")) return send(c, g, "You were stopped, as you made the same call again and again. It will not give another result. Find out why, and try another way.");
      if (m.error) return send(c, g, "Your last reply ended with an error and may be incomplete. Look at where you are, and go on.");
      const blocked = /^[\s*#_>`-]*BLOCKED:\s*(.+)/m.exec(m.content || ""); if (blocked && g.check !== "none") return pause(c, "The model needs you: " + blocked[1].slice(0, 300));
      if (g.check === "none") return send(c, g, g.text || "Go on.");
      const start = c.msgs.findLastIndex(x => x.role === "user"), still = m.content === g.last && !c.msgs.slice(start).some(x => x.calls) ? (g.still || 0) + 1 : 0; change(c, { last: m.content, still }); g = of(c);
      if (g.check === "self" && verdict(m.content) === "GOAL MET") return met(c);
      if (still > 1) return pause(c, "The model says the same again and again, and does nothing.");
      if (g.check === "self") return send(c, g, "Check the goal part by part against what is really there. Go on with what is missing.");
      if (g.n >= g.most && g.seen === c.msgs.length) return pause(c, `The ${g.most} rounds are used up.`); change(c, { seen: c.msgs.length }); await review(c, g);
    } catch (e) { change(c, { again: Date.now() + AGAIN }); notice("The goal: " + e.message); } finally { moving.delete(c); }
  }
  async function judged(r, stopped) {
    const c = chats.find(x => x.id === r.agent.of), g = of(c), m = r.msgs.at(-1); if (!c || g?.state !== "on" || !g.asked || jobOf(r)) return; if (stopped) return pause(c, "You stopped the reviewer.");
    if (m?.error || m?.role !== "assistant") return failed(c, g, m?.error || "The reviewer was interrupted.");
    const v = verdict(m.content); if (v === "GOAL MET") return met(c); await Keep.whole(c); if (jobOf(c)) return;
    if (!v && !g.odd) { change(c, { odd: true }); return review(c, g, "Your verdict is missing. " + VERDICT); }
    change(c, { fails: 0 }); send(c, of(c), "The reviewer has checked the work:\n\n" + (m.content || "(nothing)").slice(0, 12000) + "\n\nPut right what is missing. If a finding is wrong, show why with a test.");
  }
  // The server may be away for a moment: it is tried again three times, a minute apart.
  function failed(c, g, why) { const fails = (g.fails || 0) + 1; if (fails > 3) return pause(c, why); change(c, { fails, again: Date.now() + AGAIN }); }
  // A reply has ended (app.js)
  function over(c, stopped) {
    if (c.agent) { if (c.agent.judge) setTimeout(() => judged(c, stopped)); return; } const i = of(c, "idles"), g = of(c), m = c.msgs.at(-1); if (i) put(c, { ...i, at: Date.now() }, "idles");
    if (g?.state !== "on") return; if (stopped) return pause(c, "You stopped the reply."); if (m?.error && !/keeps making the same call/.test(m.error)) return failed(c, g, m.error); change(c, { fails: 0, again: 0 }); setTimeout(() => next(c), 200);
  }
  async function wakeUp(c, i) {  // the chat had no message for long enough
    put(c, { ...i, at: Date.now() }, "idles"); await Keep.whole(c); if (c.stub || busy(c) || !chats.includes(c)) return; if (c.msgs.at(-1)?.rid) return Keep.open(c);
    const since = c.msgs.slice(c.msgs.findLastIndex(m => m.role === "user" && !m.from && !m.steer) + 1).filter(m => m.from === "idle").length; if (since >= i.most) return;
    Agents.post(c, `(Automatic message after ${i.min} ${i.min === 1 ? "minute" : "minutes"} without a message, not typed by the user.)\n\n${i.text || IDLE}`, "idle");
  }
  function tick(now = Date.now()) {
    if (!state) return;
    for (const c of [...chats]) {
      if (c.agent) continue; const g = of(c), i = of(c, "idles"), on = g?.state === "on"; if (!on && !i) continue;
      if (busy(c)) { if (on) put(c, { ...g, beat: now }); if (i) put(c, { ...i, at: now }, "idles"); continue; }
      if (on) { if (g.again ? now >= g.again : now - g.beat > QUIET) { if (g.again) change(c, { again: 0 }); next(c); } }  // a page that was closed or an agent that was stopped left it lying
      else if (now - Math.max(i.at, c.at || 0) >= i.min * 60000) wakeUp(c, i);
    }
  }

  const number = (id, least, most, other) => { const v = Math.round(Number($(id).value)); return $(id).value.trim() === "" || !(v >= least) ? other : Math.min(most, v); };
  const form = () => ({ goal: $("g-goal").value.trim(), check: $("g-check").value, most: number("g-most", 1, 1000, ROUNDS), text: $("g-text").value.trim() });
  function start(c, x) {
    if (x.check !== "none" && !x.goal) { $("g-note").textContent = "Write down the goal first."; $("g-goal").focus(); return; } if (c.stub || c.agent) return; $("g-note").textContent = "";
    const g = { ...x, n: 0, state: "on", beat: Date.now() }; put(c, g); const first = x.goal ? "Goal: " + x.goal : x.text || "Go on.", hint = [rules(g), Agents.hint(c)].filter(Boolean).join("\n\n");
    if (!chats.includes(c)) { c.title = (x.goal || first).slice(0, 60); chats.unshift(c); }
    Agents.post(c, first, "", hint); $("settings").hidden = true; $("settings-btn").setAttribute("aria-expanded", false); draw();
  }
  function goOn(c) { const g = of(c); if (!g || busy(c)) return; change(c, { state: "on", n: g.n >= g.most ? 0 : g.n, fails: 0, still: 0, again: 0, why: "", last: null, seen: 0 }); next(c); }
  function drop(c) { put(c); draw(); }
  function forget(c) { put(c); put(c, null, "idles"); }
  function moved(old, id) { for (const kind of ["goals", "idles"]) { const v = of({ id: old }, kind); if (v) { put({ id: old }, null, kind); put({ id }, v, kind); } } }

  let drawn = "";
  function draw() {
    const c = chat, g = of(c), i = of(c, "idles"), mine = !!c && !c.agent, bar = $("goal-bar"); bar.hidden = !mine || !g; $("goal-box").hidden = !mine; if (!mine) return;
    if (g) {
      const at = judgeOf(c), count = `${g.n} of ${g.most} rounds`; $("goal-name").textContent = (g.goal || g.text || "Go on.").replace(/\s+/g, " "); $("goal-name").title = g.goal || "";
      $("goal-state").textContent = g.state === "met" ? `Goal reached after ${g.n + 1} ${g.n ? "rounds" : "round"}` : g.state === "paused" ? "Paused. " + g.why : (at && jobOf(at) ? "The reviewer checks the work" : g.again ? "Tries again in a minute" : "Working towards the goal") + ", " + count;
      $("goal-go").hidden = g.state !== "paused"; $("goal-end").textContent = g.state === "met" ? "Close" : "End the goal";
    }
    const now = JSON.stringify([c.id, g?.state === "on"]); if (now === drawn) return; const moved1 = JSON.parse(drawn || "[]")[0] !== c.id; drawn = now; $("g-start").textContent = g?.state === "on" ? "Start anew" : "Start"; if (!moved1) return;
    $("g-goal").value = g?.goal || ""; $("g-check").value = g?.check || "reviewer"; $("g-most").value = g?.most || ROUNDS; $("g-text").value = g?.text || ""; $("g-idle").value = i?.min || ""; $("g-idle-most").value = i?.most || 10; $("g-idle-text").value = i?.text || ""; $("g-idle-text").placeholder = IDLE; $("g-note").textContent = "";
  }
  function begin() {
    for (const id of ["g-goal", "g-check", "g-most", "g-text"]) $(id).onchange = () => { const g = of(chat), x = form(); if (g && (x.goal || x.check === "none")) change(chat, x); };  // it counts from the next message on
    for (const id of ["g-idle", "g-idle-most", "g-idle-text"]) $(id).onchange = () => { const min = number("g-idle", 1, 1440, 0); put(chat, min ? { min, most: number("g-idle-most", 1, 1000, 10), text: $("g-idle-text").value.trim(), at: Date.now() } : null, "idles"); if (min) $("g-idle").value = min; };
    $("g-start").onclick = () => start(chat, form()); $("goal-go").onclick = () => goOn(chat); $("goal-end").onclick = () => drop(chat); setInterval(tick, 20000 + Math.random() * 3000);  // opening the first chat draws it
  }
  return { over, next, tick, start, goOn, drop, forget, moved, draw, begin, of, verdict, active: c => of(c)?.state === "on" };
})();
