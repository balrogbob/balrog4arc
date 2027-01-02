// Messages that go to a chat by themselves: once at a set date and time, or every week on chosen days at a set time. The page sends them. What came due while it was closed goes out once when it is open again.
"use strict";
const Times = (() => {
  const DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], LATE = 300000, all = () => store.get("times", {}), of = c => all()[c?.id] || [];
  const put = (id, list) => { const a = all(); if (list?.length) a[id] = list; else delete a[id]; return store.set("times", a); };
  // The first time after `now`, by the clock of this computer. Days are counted in the calendar, so that the hour stays right when the clocks change.
  function after(t, now = Date.now()) {
    if (t.once) return new Date(t.once).getTime(); const d = new Date(now), [h, m] = t.time.split(":").map(Number);
    for (let k = 0; k < 9; k++) { const x = new Date(d.getFullYear(), d.getMonth(), d.getDate() + k, h, m); if (t.days.includes((x.getDay() + 6) % 7) && x.getTime() > now) return x.getTime(); } return NaN;
  }
  const words = t => new Date(t).toLocaleString([], { weekday: "short", year: "numeric", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }), rule = t => t.once ? "Once" : (t.days.length === 7 ? "Every day" : "Every " + t.days.map(d => DAYS[d]).join(", ")) + " at " + t.time;
  const sending = new Set();
  async function send(c, now = Date.now()) {
    if (sending.has(c)) return; sending.add(c);
    try {
      await Keep.whole(c); if (c.stub || !chats.includes(c)) return; const m = c.msgs.at(-1); if (m?.rid && !jobOf(c)) return void Keep.open(c);  // a reply that goes on without this page comes first
      const list = of(c), due = list.filter(t => t.next <= now); if (!due.length) return;  // another tab was faster
      if (!put(c.id, list.filter(t => !(t.once && t.next <= now)).map(t => t.next <= now ? { ...t, next: after(t, now) } : t))) return notice("A scheduled message was not sent: this browser's storage is full.");
      for (const t of due.sort((a, b) => a.next - b.next)) {  // missed several times: once is enough
        const x = { content: `(Scheduled message, set up by the user${now - t.next > LATE ? ". It was due " + words(t.next) + " and comes late; now it is " + words(now) : ", " + words(now)}.)\n\n${t.text}`, from: "timer" };
        if (jobOf(c)) Waiting.add(c, x); else Agents.post(c, x.content, x.from);
      }
      if (c === chat) draw(); else toast(`A scheduled message went to “${c.title}”.`);
    } finally { sending.delete(c); }
  }
  function tick(now = Date.now()) { if (!state) return; const a = all(); for (const c of [...chats]) if (!c.agent && a[c.id]?.some(t => t.next <= now)) send(c, now); }

  function read() {
    const text = $("w-text").value.trim(), once = $("w-kind").value === "once"; if (!text) throw new Error("Write the message first.");
    if (once) { const at = $("w-at").value, n = new Date(at).getTime(); if (!at || !(n > Date.now())) throw new Error("Choose a date and time in the future."); return { text, once: at, next: n }; }
    const days = DAYS.map((_, i) => i).filter(i => $("w-days").children[i].firstChild.checked), time = $("w-time").value; if (!days.length || !/^\d\d:\d\d/.test(time)) throw new Error("Choose at least one day, and a time.");
    const t = { text, days, time: time.slice(0, 5) }; return { ...t, next: after(t) };
  }
  function add(c, t) { if (!chats.includes(c)) { c.title = t.text.slice(0, 60); chats.unshift(c); save(); list(); } const ok = put(c.id, [...of(c), { id: Math.random().toString(36).slice(2, 9), ...t }].sort((a, b) => a.next - b.next)); draw(); return ok; }
  const remove = (c, t) => { put(c.id, of(c).filter(x => x.id !== t.id)); draw(); };
  const kind = () => { const once = $("w-kind").value === "once"; $("w-once").hidden = !once; $("w-weekly").hidden = once; };
  function edit(c, t) { remove(c, t); $("w-text").value = t.text; $("w-kind").value = t.once ? "once" : "weekly"; kind(); if (t.once) $("w-at").value = t.once; else { $("w-time").value = t.time; DAYS.forEach((_, i) => { $("w-days").children[i].firstChild.checked = t.days.includes(i); }); } $("w-said").textContent = "Press Add to keep the changes."; $("w-text").focus(); }
  function draw() {
    const mine = !!chat && !chat.agent, rows = mine ? of(chat) : []; $("times-box").hidden = !mine; $("w-count").textContent = rows.length ? " (" + rows.length + ")" : "";
    $("w-list").replaceChildren(...rows.map(t => {
      const row = el("li"), what = el("span", "what"), b = (name, f) => { const k = el("button", "btn small", name); k.type = "button"; k.setAttribute("aria-label", name + ": " + t.text.slice(0, 60)); k.onclick = f; return k; }; what.append(el("span", "", t.text.replace(/\s+/g, " ").slice(0, 200)), el("span", "muted small", t.once ? "Once, " + words(t.next) : rule(t) + ". Next: " + words(t.next)));
      row.append(what, b("Edit", () => edit(chat, t)), b("Remove", () => remove(chat, t))); return row;
    }));
  }
  function begin() {
    $("w-days").append(...DAYS.map(d => { const l = el("label", "check"), i = el("input"); i.type = "checkbox"; l.append(i, document.createTextNode(d)); return l; })); $("w-kind").onchange = kind; kind();
    $("w-add").onclick = () => { if (chat.agent || chat.stub) return; try { const ok = add(chat, read()); $("w-said").textContent = ok ? "Added." : "This browser's storage is full, so it was not added."; if (ok) $("w-text").value = ""; } catch (e) { $("w-said").textContent = e.message; } };
    setInterval(tick, 10000 + Math.random() * 2000);  // opening the first chat draws it
  }
  return { after, tick, send, add, of, draw, begin, forget: c => put(c.id), moved: (old, id) => { const l = of({ id: old }); if (l.length) { put(old); put(id, l); } } };
})();
