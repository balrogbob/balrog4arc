"use strict";
// Keeps the chats as files on the server, where all of the user's browsers find them. This browser's own store holds only what the server does not have yet,
// or everything, if the server keeps no chats for this browser. A chat from the list has no messages (stub) until it is opened.
const Keep = (() => {
  const saved = new WeakMap(), refused = new WeakMap(), wanted = new Set(), pushing = new Set(), loading = new Set(), sent = new Set(), held = new Set();
  let on = null, token = "", rows = [], moves = 0, failed = 0, syncing = false, first = true, mine_ = "";
  const wait = ms => new Promise(ok => setTimeout(ok, ms));
  const me = () => { if (!(mine_ ||= store.get("me", ""))) store.set("me", mine_ = Math.random().toString(36).slice(2, 12)); return mine_; };
  const text = c => JSON.stringify([c.title, c.msgs, c.agent], (k, v) => k === "touched" || k === "open" ? undefined : v);  // what was only folded in or out is no change
  const dirty = c => !c.stub && text(c) !== saved.get(c), born = c => c.at || parseInt(c.id, 36) || 0;
  const sort = () => chats.sort((a, b) => born(b) - born(a));
  async function send(path, body) {
    const r = await fetch(path, { headers: headers(), cache: "no-store", ...(body ? { method: "POST", body: JSON.stringify(body) } : {}) }), v = await r.json().catch(() => ({}));
    if (!r.ok) throw Object.assign(new Error(v.error?.message || "HTTP " + r.status), { status: r.status, code: v.error?.code }); return v;
  }
  // What the server does not have yet stays in this browser. Chats that another tab put there stay too.
  function outbox(list, gone) {
    const known = new Set([...chats.map(c => c.id), gone]), others = store.get("chats", []).filter(c => !known.has(c.id));
    return store.set("chats", [...list.map(({ id, title, msgs, rev, at, agent }) => ({ id, title, msgs, rev, at, agent })), ...others]);
  }
  const FULL = "This browser's storage is full, so new messages are not being saved. Delete some chats to make room.";
  function save() {
    if (!on) { if (!outbox(chats.filter(c => !c.stub))) notice(FULL); return; }
    const need = chats.filter(dirty); outbox(need); for (const c of need) push(c);
  }
  async function push(c) {
    wanted.add(c); if (pushing.has(c)) return; pushing.add(c);
    while (wanted.delete(c) && chats.includes(c) && dirty(c)) {
      const t = text(c); if (refused.get(c) === t) break;
      try { const r = await send("/api/chats/" + c.id, { title: c.title, msgs: c.msgs, agent: c.agent, rev: c.rev ?? null, at: born(c) || undefined }); c.rev = r.rev; saved.set(c, t); moves++; give(r.missing); }
      catch (e) {
        if (e.code === "chat_gone") { c.rev = null; wanted.add(c); }
        else if (e.code === "chat_changed") {  // nothing is lost: both versions stay
          const old = c.id; c.id = Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 6); c.title = c.title.slice(0, 190) + " (copy)"; Agents.moved(old, c.id); Goal.moved(old, c.id); Times.moved(old, c.id); c.rev = null; wanted.add(c); token = ""; outbox(chats.filter(dirty), old); list();
          toast("This chat was also changed in another browser. Both versions are kept; yours is the copy.");
        } else { failed = Date.now(); if (e.status >= 400 && e.status !== 401) { if (e.status < 500) refused.set(c, t); notice("This chat could not be saved on the server: " + e.message); } }
      }
    }
    pushing.delete(c); const kept = outbox(chats.filter(dirty)); if (failed && !kept) notice(FULL);
  }
  async function give(ids) {  // pictures and songs that the server lacks and this browser has
    for (const id of ids || []) {
      if (sent.has(id)) continue; sent.add(id); const v = Art.known.get(id) || await Art.use("readonly", s => s.get(id)); if (!v?.png) continue;
      const put = async (name, blob) => { const r = await fetch("/api/chats/media/" + name, { method: "POST", headers: { ...headers(), "Content-Type": blob.type || "application/octet-stream" }, body: blob }); if (!r.ok) throw new Error("HTTP " + r.status); };
      try { if (v.seen) await put(id + ".seen", new Blob([Uint8Array.from(atob(v.seen.slice(v.seen.indexOf(",") + 1)), x => x.charCodeAt(0))], { type: "image/jpeg" })); await put(id, v.png); } catch { sent.delete(id); }
    }
  }
  async function media(id) {
    if (!on) return null; const get = async name => { try { const r = await fetch("/api/chats/media/" + name, { headers: headers() }); return r.ok ? await r.blob() : null; } catch { return null; } };
    const png = await get(id); if (!png) return null; const seen = png.type.startsWith("image/") && await get(id + ".seen"); return { png, ...(seen ? { seen: "data:image/jpeg;base64," + await base64(seen) } : {}) };
  }
  async function load(c) {
    if (loading.has(c)) return; loading.add(c);
    try {
      const v = await send("/api/chats/" + c.id); if (!c.stub) return;
      Object.assign(c, { title: v.title, msgs: v.msgs, rev: v.rev, at: v.at, ...(v.agent ? { agent: v.agent } : {}) }); delete c.stub; saved.set(c, text(c)); if (c === chat) { draw(); list(); Agents.draw(); } if (c === chat || c.agent) resume(c);
    } catch (e) { if (e.code === "chat_gone") { chats = chats.filter(x => x !== c); if (c === chat) fresh(); else list(); } else if (c === chat) notice(e instanceof TypeError ? "Cannot reach the server. Is it still running?" : e.message); }
    finally { loading.delete(c); }
  }
  async function sync() {
    if (syncing) return; syncing = true;
    try {
      const was = moves, v = await send("/api/chats"); if (moves !== was) return;  // saved something meanwhile: this list is old already
      rows = v.chats; token = v.token; const there = new Map(chats.map(c => [c.id, c])), ours = c => dirty(c) || pushing.has(c) || jobOf(c), now = [];
      for (const r of rows) {
        let c = there.get(r.id) || (chat?.id === r.id ? chat : null); there.delete(r.id);
        if (!c) c = { id: r.id, title: r.title, msgs: [], rev: r.rev, at: r.at, stub: true, ...(r.agent ? { agent: r.agent } : {}) };
        else if (!ours(c)) { if (c.rev !== r.rev) { c.stub = true; c.rev = r.rev; } c.title = r.title; c.at = r.at; if (r.agent) c.agent = r.agent; }
        now.push(c);
      }
      chats = [...now, ...[...there.values()].filter(c => ours(c) || !c.rev)]; sort(); list(); for (const r of rows) give(r.missing);
      if (v.damaged) notice(v.damaged + (v.damaged === 1 ? " chat file is" : " chat files are") + " damaged and not in the list.");
      if (first) { first = false; save(); const id = rows.find(r => r.open === me() && !r.agent)?.id; for (const r of rows) if (r.agent && r.open === me()) load(chats.find(c => c.id === r.id)); const c = id && chats.find(c => c.id === id); if (c && !jobs.length && !chat.msgs.length && !chats.includes(chat) && !$("input").value) open(c); }
      if (chat?.stub && chats.includes(chat)) load(chat);
    } catch { /* the next look at the server tries again */ } finally { syncing = false; }
  }
  function tick(s) {  // with every look at the server's state
    const can = !s.relay && !!s.chats; if (on !== can) { on = can; token = ""; $("chats-note").textContent = on ? "Chats are saved on the server's computer, for all your browsers." : "Chats stay in this browser."; }
    if (!on) return; if (s.chats !== token) sync(); else if (chat?.stub && chats.includes(chat)) load(chat);
    if (failed && Date.now() - failed > 5000) { failed = 0; save(); }
  }
  async function remove(c) {
    jobOf(c)?.abort(); while (jobOf(c)) await wait(20);  // what it saves at its end must not bring the chat back
    while (pushing.has(c)) await wait(50);
    if (on && c.rev) try { await send("/api/chats/" + c.id + "/delete", {}); moves++; } catch (e) { notice("The chat was not deleted: " + (e instanceof TypeError ? "the server cannot be reached." : e.message)); return; }
    if (space?.cage && !c.agent) api("/api/tools/drop", { chat: c.id }).catch(() => {});  // its folder on the server
    Waiting.clear(c); Beside.forget(c); Goal.forget(c); Times.forget(c); chats = chats.filter(x => x !== c); outbox(on ? chats.filter(dirty) : chats, c.id); if (c === chat) fresh(); else list();
  }
  // A reply that goes on without a page: only one page may take it up again, or its tools would run twice.
  const talk = typeof BroadcastChannel === "function" ? new BroadcastChannel("b4a") : null, answers = new Set();
  if (talk) talk.onmessage = e => { const { ask, have } = e.data || {}; if (have) answers.add(have); else if (ask && jobs.some(j => j.chat.msgs.at(-1)?.rid === ask)) talk.postMessage({ have: ask }); };
  const elsewhere = m => !!m?.rid && (!!m.by && m.by !== me() || held.has(m.rid));
  async function resume(c) {
    const m = c.msgs.at(-1); if (!m?.rid || jobOf(c) || elsewhere(m)) return;
    if (talk) { answers.delete(m.rid); talk.postMessage({ ask: m.rid }); await wait(300); if (answers.has(m.rid)) { held.add(m.rid); if (c === chat && m.box) fill(m); return; } }
    for (let i = 0; i < 200 && (!state || space === null); i++) await wait(50);  // the next step needs to know which model answers, how many at once, and the tools
    if ((chat === c || c.agent || Goal.active(c)) && !jobOf(c) && c.msgs.at(-1) === m) reply(m, c);
  }
  const take = m => { held.delete(m.rid); m.by = me(); notice(""); reply(m); };
  // The numbers of the pictures and songs in use, or null while that is not known
  const used = () => on === null || on && first ? null : new Set([...chats.flatMap(c => c.msgs.flatMap(m => [m.picture || m.song, ...(m.calls || []).flatMap(k => (k.takes || []).map(s => s.id))])), ...rows.flatMap(r => r.media)]);
  // For the archive: the whole chat, saved; and a chat that the server has taken out of the list
  async function whole(c) { if (c.stub) await load(c); save(); while (pushing.has(c)) await wait(50); }
  function gone(c) { moves++; Waiting.clear(c); Beside.forget(c); chats = chats.filter(x => x !== c); outbox(chats.filter(dirty), c.id); if (c === chat) fresh(); else list(); }
  return { whole, gone, save, open: c => c.stub ? load(c) : resume(c), tick, remove, media, used, sort, me, elsewhere, take, shared: () => !!on };
})();
