"use strict";
const $ = id => document.getElementById(id);
const store = { get(k, d) { try { const v = localStorage.getItem("b4a." + k); return v === null ? d : JSON.parse(v); } catch { return d; } }, set(k, v) { try { localStorage.setItem("b4a." + k, JSON.stringify(v)); return true; } catch { return false; } } };
const num = n => typeof n === "number" ? n.toLocaleString("en-US", { maximumFractionDigits: 0 }) : "–";
const one = n => typeof n === "number" ? n.toFixed(1) : "–";
const secs = s => typeof s !== "number" ? "–" : s < 10 ? s.toFixed(1) + " s" : s < 90 ? Math.round(s) + " s" : Math.floor(s / 60) + " min " + Math.round(s % 60) + " s";

// ---------------------------------------------------------------- theme, tabs, requests to the server
function theme(t) { document.documentElement.dataset.theme = t; $("theme").textContent = t === "dark" ? "Light" : "Dark"; $("theme").setAttribute("aria-label", "Switch to the " + (t === "dark" ? "light" : "dark") + " theme"); }
theme(store.get("theme", matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
$("theme").onclick = () => { const t = document.documentElement.dataset.theme === "dark" ? "light" : "dark"; theme(t); store.set("theme", t); };

function tab(name) {
  for (const t of ["chat", "images", "monitor", "options", "studio"]) { $(t).hidden = t !== name; $("tab-" + t).setAttribute("aria-selected", t === name); }
  $("machines").hidden = true;
  history.replaceState(null, "", { chat: "/", images: "/pictures", monitor: "/monitor", options: "/model", studio: "/image-model" }[name]);
  if (state?.relay && name !== "chat") return machines();
  if (name === "options") options(true);
  if (name === "images") painting();
  if (name === "studio") studio();
  if (name === "monitor" && state) monitor(); else if (name === "chat") $("input").focus();
}
$("tab-chat").onclick = () => tab("chat");
$("tab-images").onclick = () => tab("images");
$("tab-monitor").onclick = () => tab("monitor");
$("tab-options").onclick = () => tab("options");
$("tab-studio").onclick = () => tab("studio");

const headers = () => ({ "Content-Type": "application/json", ...(settings.key ? { Authorization: "Bearer " + settings.key } : {}) });
async function api(path, body, signal) {
  const r = await fetch(path, { headers: headers(), cache: "no-store", signal, ...(body ? { method: "POST", body: JSON.stringify(body) } : {}) }), v = await r.json();
  if (!r.ok) throw new Error(r.status === 401 ? "This server needs an API key. Enter it under Settings." : v.error?.message || "HTTP " + r.status);
  return v;
}
let pageError = "";
function notice(text) { pageError = text || ""; showNotice(); }
let toastTimer = 0;
function toast(text) { const t = $("toast"); t.textContent = text; t.hidden = false; clearTimeout(toastTimer); toastTimer = setTimeout(() => { t.hidden = true; }, 7000); }
function showNotice() { const t = pageError || (state?.state === "failed" ? "The engine stopped: " + state.error : ""); $("notice").hidden = !t; $("notice").textContent = t; }

// ---------------------------------------------------------------- settings
const settings = Object.assign({ system: "", temp: "", max: "", key: "", think: true }, store.get("settings", {}));
for (const [id, k] of [["s-system", "system"], ["s-temp", "temp"], ["s-max", "max"], ["s-key", "key"]]) { $(id).value = settings[k]; $(id).oninput = () => { settings[k] = $(id).value; store.set("settings", settings); }; }
$("think").checked = settings.think; $("think").onchange = () => { settings.think = $("think").checked; store.set("settings", settings); };
$("settings-btn").onclick = () => { const s = $("settings"); s.hidden = !s.hidden; $("settings-btn").setAttribute("aria-expanded", !s.hidden); };

// ---------------------------------------------------------------- chats
let chats = store.get("chats", []), chat = null, busy = null, files = [];
function save() { if (!store.set("chats", chats)) notice("This browser's storage is full, so new messages are not being saved. Delete some chats to make room."); }
function open(c) { if (busy) busy.abort(); chat = c; draw(); list(); if (c.msgs.at(-1)?.rid) setTimeout(() => { if (chat === c && !busy && c.msgs.at(-1)?.rid) reply(c.msgs.at(-1)); }); }  // a reply that this page lost sight of goes on
function fresh() { open({ id: Date.now().toString(36), title: "New chat", msgs: [] }); $("input").focus(); }
function list() {
  $("chats").replaceChildren(...chats.map(c => {
    const row = el("div", "chat-row"), name = el("button", "name", c.title), del = el("button", "del", "Delete");
    row.setAttribute("aria-current", c === chat); name.onclick = () => c !== chat && open(c); name.title = c.title; del.setAttribute("aria-label", "Delete " + c.title);
    del.onclick = () => { if (!confirm("Delete “" + c.title + "”? This cannot be undone.")) return; chats = chats.filter(x => x !== c); save(); if (c === chat) fresh(); else list(); };
    row.append(name, del); return row;
  }));
}
$("new").onclick = fresh;

function draw() {
  const log = $("log"); log.replaceChildren();
  if (!chat.msgs.length) { const e = el("div", "empty"); e.append(el("h1", "", "What can I help with?"), el("p", "muted", !state ? "" : state.relay ? "The model runs on one of the computers behind this address." : "The model runs on this computer. Nothing you type leaves it.")); log.append(e); }
  for (const m of chat.msgs) if (m.role !== "tool") log.append(message(m));
  $("scroll").scrollTop = $("scroll").scrollHeight; meter();
}
function message(m) {
  const box = el("div", "msg " + m.role); m.box = undefined; Object.defineProperty(m, "box", { value: box, enumerable: false, configurable: true, writable: true });
  if (m.role === "user") {
    box.textContent = m.content;
    if (m.images) { const p = el("div", "pictures"); p.append(...m.images.map(u => { const i = el("img"); i.src = u; i.alt = "Attached image"; return i; })); box.prepend(p); }
    return box;
  }
  fill(m); return box;
}
function fill(m, live) {  // (re)draws a reply; cheap enough to do a few times a second
  const box = m.box, old = box.querySelector("details"); box.replaceChildren();
  if (m.think) { const d = el("details", "thought"), t = el("div", "", m.think); d.open = live && !m.content ? (old ? old.open : true) : old && m.touched ? old.open : false; d.append(el("summary", "", live && !m.content ? "Thinking…" : "Thoughts"), t); d.querySelector("summary").onclick = () => { m.touched = true; }; box.append(d); if (live) t.scrollTop = t.scrollHeight; }
  if (m.content) box.append(markdown(m.content));
  for (const k of m.calls || []) box.append(callBox(k));
  if (m.error) box.append(el("p", "error", m.error));
  const foot = el("div", "foot");
  if (live) foot.append(el("span", "", m.note || ""));
  else {
    if (m.stats) foot.append(el("span", "", m.stats));
    if (m.content && state?.omni) { const s = el("button", "", "Read aloud"); s.type = "button"; s.onclick = () => aloud(s, m.content); foot.append(s); }
    if (m.content) { const c = el("button", "", "Copy"); c.type = "button"; c.onclick = () => copy(c, m.content); foot.append(c); }
    if (chat && m === chat.msgs[chat.msgs.length - 1]) { const r = el("button", "", "Try again"); r.type = "button"; r.onclick = () => { if (busy) return; while (chat.msgs.length && chat.msgs[chat.msgs.length - 1].role !== "user") chat.msgs.pop(); draw(); reply(); }; foot.append(r); }
  }
  box.append(foot);
}
// One use of a tool: what was asked for, what came back, and the question when it needs the user's consent.
const TELL = { list_files: "Listed", find_files: "Looked for", grep: "Searched for", read_file: "Read", write_file: "Wrote", edit_file: "Edited", delete_file: "Deleted", run: "Ran", git: "Ran git", skill: "Read the skill" };
function callBox(k) {
  const box = el("div", "tool"), d = el("details"), a = k.args || {}, what = a.command || a.arguments || a.path || a.pattern || a.name || "";
  d.append(el("summary", "", (k.state === "failed" ? "Failed: " : k.state === "refused" ? "Not allowed: " : k.output === undefined ? "Wants: " : "") + (TELL[k.name] || k.name) + " " + String(what).split("\n")[0].slice(0, 160)));
  const more = Object.entries(a).filter(([n, v]) => v !== what || String(v).includes("\n")).map(([n, v]) => n + ": " + (typeof v === "string" ? v : JSON.stringify(v))).join("\n\n"); if (more) d.append(el("pre", "", more)); if (k.output !== undefined) d.append(el("pre", "", k.output));
  box.append(d);
  if (k.decide) { const r = el("div", "ask"), yes = el("button", "btn primary small", "Allow"), no = el("button", "btn small", "Don't allow"); yes.type = no.type = "button"; yes.onclick = () => k.decide(true); no.onclick = () => k.decide(false); d.open = true; r.append(el("span", "", "Allow this?"), el("code", "", k.asks), yes, no); box.append(r); }
  return box;
}
let space = null;
async function tools() { try { space = await api("/api/tools"); } catch { space = null; } const on = !!space?.folder; $("ws-box").hidden = $("free-box").hidden = !on; if (on) { $("ws-name").textContent = "Work in " + space.folder.split(/[\\/]/).pop(); $("ws-box").title = space.folder; } }
$("ws").checked = !!settings.ws; $("ws").onchange = () => { settings.ws = $("ws").checked; store.set("settings", settings); };
// "Run without asking" is deliberately not remembered: it holds until the page is closed.
async function useTool(c, m, k, stop) {
  const call = approved => api("/api/tools/call", { name: k.name, arguments: k.args, approved }, stop.signal), redraw = () => { if (c === chat) fill(m); };
  let r = await call($("free").checked);
  if (r.ask) {
    const yes = await new Promise((ok, no) => { k.asks = r.ask; k.decide = ok; redraw(); $("scroll").scrollTop = $("scroll").scrollHeight; stop.signal.addEventListener("abort", () => no(new DOMException("", "AbortError")), { once: true }); }).finally(() => { delete k.decide; delete k.asks; });
    redraw(); r = yes ? await call(true) : { ok: false, refused: true, output: "The user did not allow this. Do not try it again in another way; ask them or go on without it." };
  }
  k.output = r.output; k.state = r.refused ? "refused" : r.ok ? "done" : "failed"; c.msgs.push({ role: "tool", id: k.id, content: r.output }); redraw(); if (chats.includes(c)) save();
}
async function copy(b, text) { try { await navigator.clipboard.writeText(text); b.textContent = "Copied"; } catch { b.textContent = "Could not copy"; } setTimeout(() => { b.textContent = "Copy"; }, 1500); }
$("log").onclick = e => { const b = e.target.closest("[data-copy]"); if (b) copy(b, b.closest(".code").querySelector("pre").textContent); };
function meter() { const u = [...chat.msgs].reverse().find(m => m.used); $("meter").textContent = u && state ? num(u.used) + " of " + num(state.context) + " tokens used" : ""; }

// ---------------------------------------------------------------- sending
function showFiles() {
  $("files").replaceChildren(...files.map(f => { const b = el("button", "btn small", f.name + "  ×"); if (f.image) { const i = el("img"); i.src = f.image; i.alt = ""; b.prepend(i); } b.type = "button"; b.setAttribute("aria-label", "Remove " + f.name); b.onclick = () => { files = files.filter(x => x !== f); showFiles(); }; return b; }));
}
// The server scales images down to about a megapixel anyway. Doing it here keeps the saved chats small.
async function picture(f) {
  const b = await createImageBitmap(f), k = Math.min(1, Math.sqrt(1.1e6 / (b.width * b.height))), c = el("canvas"); c.width = Math.max(1, Math.round(b.width * k)); c.height = Math.max(1, Math.round(b.height * k));
  const g = c.getContext("2d"); g.imageSmoothingQuality = "high"; g.fillStyle = "#fff"; g.fillRect(0, 0, c.width, c.height); g.drawImage(b, 0, 0, c.width, c.height); return c.toDataURL("image/jpeg", 0.92);
}
const fenceFor = t => "`".repeat(Math.max(3, ...[...t.matchAll(/`+/g)].map(m => m[0].length + 1)));
const base64 = f => new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(r.result.slice(r.result.indexOf(",") + 1)); r.onerror = no; r.readAsDataURL(f); });
async function heard(f, name) {
  const body = new FormData(); body.append("file", f, name); const h = headers(); delete h["Content-Type"];
  const r = await fetch("/v1/audio/transcriptions", { method: "POST", headers: h, body }), v = await r.json(); if (!r.ok) throw new Error(v.error?.message || "HTTP " + r.status); return v.text;
}
// Recordings and videos are turned into words and pictures when they are added, so a chat stores no sound or film.
async function addMedia(f) {
  const wait = { name: f.name + (f.type.startsWith("audio/") ? ": listening…" : ": watching…"), pending: true }; files.push(wait); showFiles();
  try {
    if (f.size > 45e6) throw new Error("it is larger than 45 MB");
    if (f.type.startsWith("audio/")) { const said = await heard(f, f.name); if (files.includes(wait)) files.push({ name: f.name, media: "Recording: " + f.name + "\nIt says: " + (said || "nothing that could be understood") }); }
    else { const v = await api("/api/watch", { data: await base64(f), model: wanted() }); if (files.includes(wait)) files.push({ name: f.name, media: "Video: " + f.name + "\n" + v.text, images: v.images }); }
  } catch (e) { notice(f.name + " could not be read: " + e.message); }
  files = files.filter(x => x !== wait); showFiles();
}
let voice = null;
async function aloud(b, text) {
  if (voice) { const old = voice; voice = null; old.stop(); if (old.b === b) return; }
  const me = voice = { b, stop() { this.gone = true; this.player?.pause(); if (this.url) URL.revokeObjectURL(this.url); b.textContent = "Read aloud"; } };
  b.textContent = "Getting ready…";
  try {
    const r = await fetch("/v1/audio/speech", { method: "POST", headers: headers(), body: JSON.stringify({ input: text.slice(0, 20000) }) }); if (!r.ok) throw new Error((await r.json()).error?.message || "HTTP " + r.status);
    const sound = await r.blob(); if (me.gone) return;
    me.player = new Audio(me.url = URL.createObjectURL(sound)); me.player.onended = () => { me.stop(); if (voice === me) voice = null; }; await me.player.play(); b.textContent = "Stop reading";
  } catch (e) { if (!me.gone) { me.stop(); voice = null; notice("This cannot be read aloud: " + e.message); } }
}
let mic = null;
$("mic").onclick = async () => {
  if (mic) { mic.stop(); return; }
  let s; try { s = await navigator.mediaDevices.getUserMedia({ audio: true }); } catch { notice("The browser gives no access to a microphone."); return; }
  const parts = [], m = mic = new MediaRecorder(s); m.ondataavailable = e => parts.push(e.data);
  m.onstop = async () => {
    mic = null; s.getTracks().forEach(t => t.stop()); $("mic").textContent = "Listening…"; $("mic").disabled = true;
    try { const said = await heard(new Blob(parts, { type: m.mimeType }), "speech"); if (said) { input.value = (input.value.trim() + " " + said).trim(); grow(); } else notice("Nothing could be understood."); } catch (e) { notice("The recording could not be read: " + e.message); }
    $("mic").textContent = "Speak"; $("mic").disabled = false; input.focus();
  };
  m.start(); $("mic").textContent = "Stop recording";
};
const sees = () => state?.models?.find(m => m.id === (wanted() || state.model))?.vision;
async function addFiles(all) {
  for (const f of all) {
    if (/^image\/(png|jpeg|webp|gif|bmp)$/.test(f.type)) {
      if (!sees()) { notice("This model has no vision encoder set up, so it cannot read " + f.name + "."); continue; }
      try { files.push({ name: f.name || "image", image: await picture(f) }); } catch { notice(f.name + " cannot be read as an image."); } continue;
    }
    if (/^(audio|video)\//.test(f.type)) { if (state?.omni) addMedia(f); else notice("No omni model is set up, so " + f.name + " cannot be read."); continue; }
    if (f.size > 4e6) { notice(f.name + " is larger than 4 MB."); continue; }
    const text = await f.text(); if (text.includes("\0")) { notice(f.name + " is not a text file."); continue; } files.push({ name: f.name, text });
  }
  showFiles();
}
$("attach").onclick = () => $("file").click();
$("file").onchange = () => { addFiles($("file").files); $("file").value = ""; };
addEventListener("dragover", e => { if (e.dataTransfer?.types.includes("Files")) e.preventDefault(); });
addEventListener("drop", e => { if (e.dataTransfer?.files.length) { e.preventDefault(); addFiles(e.dataTransfer.files); } });

const input = $("input");
input.onpaste = e => { const f = [...(e.clipboardData?.files || [])].filter(x => x.type.startsWith("image/")); if (f.length) { e.preventDefault(); addFiles(f); } };
function grow() { input.style.height = "auto"; input.style.height = input.scrollHeight + 2 + "px"; }
input.oninput = grow;
input.onkeydown = e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!busy) $("composer").requestSubmit(); } };
$("composer").onsubmit = e => {
  e.preventDefault(); if (busy) { busy.abort(); return; }
  if (files.some(f => f.pending)) { notice("Wait until the attached files are read."); return; }
  const text = input.value.trim(); if (!text && !files.length) return;
  const images = files.flatMap(f => f.image ? [f.image] : f.images || []), content = [...files.filter(f => !f.image).map(f => f.media || "File: " + f.name + "\n" + fenceFor(f.text) + "\n" + f.text + "\n" + fenceFor(f.text)), text].filter(Boolean).join("\n\n");
  if (!chats.includes(chat)) { chat.title = (text || files[0].name).slice(0, 60); chats.unshift(chat); }
  files = []; showFiles(); input.value = ""; grow(); notice(""); chat.msgs.push({ role: "user", content, ...(images.length ? { images } : {}) }); draw(); list(); reply();
};

async function reply(back) {
  const c = chat, stop = busy = new AbortController(); $("send").textContent = "Stop"; let last = "", same = 0;
  try {
    for (let i = 0; i < 100; i++) {
      const m = await turn(c, stop, i ? null : back); if (!m.calls) break;
      for (const k of m.calls) {
        const now = k.name + JSON.stringify(k.args); same = now === last ? same + 1 : 0; last = now;
        if (same >= 4) { m.error = "Stopped: the model keeps making the same call."; if (c === chat) fill(m); return; }
        await useTool(c, m, k, stop);
      }
    }
  } catch (e) { if (e.name !== "AbortError") notice(e.message); }
  finally {  // every call needs an answer, or the next message would not make sense to the model
    for (const m of c.msgs) for (const k of m.calls || []) if (k.output === undefined) { k.output = "Stopped by the user."; k.state = "failed"; c.msgs.splice(c.msgs.indexOf(m) + 1 + m.calls.indexOf(k), 0, { role: "tool", id: k.id, content: k.output }); if (c === chat && m.box) fill(m); }
    busy = null; $("send").textContent = "Send"; if (chats.includes(c)) save();
  }
}
// One reply of the model. It ends with text, or with calls of tools.
async function turn(c, stop, back) {  // back: a message whose reply went on without this page
  const m = back || { role: "assistant", content: "", think: "" }, began = performance.now(), work = settings.ws && space?.folder, system = [settings.system.trim(), work ? space.system : ""].filter(Boolean).join("\n\n"); let dirty = true, timer = 0;
  const messages = [...(system ? [{ role: "system", content: system }] : []), ...c.msgs.filter(x => !x.error || x.content || x.calls).map(x => x.role === "tool" ? { role: "tool", tool_call_id: x.id, content: x.content } : ({ role: x.role, ...(x.calls ? { reasoning_content: x.think || "", tool_calls: x.calls.map(k => ({ id: k.id, type: "function", function: { name: k.name, arguments: JSON.stringify(k.args) } })) } : {}), content: x.images ? [...x.images.map(url => ({ type: "image_url", image_url: { url } })), ...(x.content ? [{ type: "text", text: x.content }] : [])] : x.content }))];
  const body = { model: wanted(), messages, stream: true, resumable: true, stream_options: { include_usage: true }, return_progress: true, chat_template_kwargs: { enable_thinking: settings.think } };
  if (settings.temp !== "") body.temperature = Number(settings.temp); if (settings.max !== "") body.max_tokens = Number(settings.max);
  if (work) body.tools = space.tools;
  if (back) { m.content = m.think = ""; delete m.error; delete m.calls; } else { c.msgs.push(m); if (c === chat) $("log").append(message(m)); } m.note = "Waiting…";
  const scroll = $("scroll"), show = () => { if (!dirty) return; dirty = false; const end = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 80; fill(m, true); if (end) scroll.scrollTop = scroll.scrollHeight; };
  timer = setInterval(show, 100); show(); scroll.scrollTop = scroll.scrollHeight;
  try {
    let done = false, at = -1, lost = 0;
    while (!done) {
      // A phone that slept can hold a dead connection without an error: after a while without a byte, take a new one.
      const link = new AbortController(), end1 = () => link.abort(); let heard = Date.now(); stop.signal.addEventListener("abort", end1, { once: true }); if (stop.signal.aborted) end1();
      const quiet = most => { if (m.rid && Date.now() - heard > most) end1(); }, seen1 = () => { if (!document.hidden) quiet(8000); }, watch = setInterval(quiet, 2000, m.rid ? 12000 : 30000)  /* a reply taken up again gives a sign every 5 seconds */; document.addEventListener("visibilitychange", seen1);
      try {
        const r = await (m.rid ? fetch("/api/replies/" + m.rid + "?from=" + (at + 1), { headers: headers(), cache: "no-store", signal: link.signal }) : fetch("/v1/chat/completions", { method: "POST", headers: headers(), body: JSON.stringify(body), signal: link.signal }));
        if (!r.ok) { const v = await r.json().catch(() => ({})); throw new Error(r.status === 401 ? "This server needs an API key. Enter it under Settings." : r.status === 404 && m.rid ? "The connection was lost, and the server no longer has this reply." : v.error?.message || "HTTP " + r.status); }
        const reader = r.body.pipeThrough(new TextDecoderStream()).getReader(); let buf = "";
        while (!done) {
          const x = await reader.read(); if (x.done) break; buf += x.value; lost = 0; heard = Date.now();
          for (let k; (k = buf.indexOf("\n\n")) >= 0; buf = buf.slice(k + 2)) {
            let line = buf.slice(0, k); const id = /^id: (\d+)\n/.exec(line); if (id) { at = Number(id[1]); line = line.slice(id[0].length); }
            if (!line.startsWith("data: ")) continue; if (line === "data: [DONE]") { done = true; break; }
            const v = JSON.parse(line.slice(6)); if (v.resumable) { m.rid = v.id; if (chats.includes(c)) save(); }
            dirty = true; if (v.error) throw new Error(v.error.message);
            if (v.prompt_progress) { const p = v.prompt_progress; m.note = "Reading, " + num(p.processed) + " of " + num(p.total) + " tokens"; }
            if (v.usage) m.used = v.usage.total_tokens;
            if (v.relay_notice) { m.note = v.relay_notice; continue; } const ch = v.choices?.[0]; if (!ch) continue; const d = ch.delta;
            for (const t of d.tool_calls || []) { let args = {}; try { args = JSON.parse(t.function.arguments || "{}"); } catch { args = { arguments: t.function.arguments }; } (m.calls ||= []).push({ id: t.id, name: t.function.name, args }); m.note = "Using tools…"; }
            if (d.reasoning_content || d.content) { m.think += d.reasoning_content || ""; m.content += d.content || ""; m.note = "Writing…"; }
            if (v.timings) { const t = v.timings; m.stats = num(t.predicted_n) + " tokens" + (t.predicted_per_second ? " at " + one(t.predicted_per_second) + " tok/s" : "") + ", first token after " + secs(t.first_token_ms / 1000) + (t.memory ? ", " + t.memory.recalled + (t.memory.recalled === 1 ? " piece" : " pieces") + " from memory" : ""); if (ch.finish_reason === "length") m.stats += ", cut at the length limit"; }
          }
        }
        if (done || !m.rid) break;
      } catch (e) { if (!m.rid || stop.signal.aborted || !(e instanceof TypeError || e.name === "NetworkError" || e.name === "AbortError")) throw e; }
      finally { clearInterval(watch); document.removeEventListener("visibilitychange", seen1); stop.signal.removeEventListener("abort", end1); }
      if ((lost ||= Date.now()) < Date.now() - 900000) break;  // 15 minutes without the server
      m.note = "The connection was lost. The reply goes on; trying to get back to it…"; dirty = true;
      await new Promise((ok, no) => { const t = setTimeout(ok, 2000); stop.signal.addEventListener("abort", () => { clearTimeout(t); no(new DOMException("", "AbortError")); }, { once: true }); });
    }
    if (!done) throw new Error("The connection to the server was lost.");
  } catch (e) {
    delete m.calls;
    if (e.name === "AbortError" && m.rid) api("/api/replies/" + m.rid + "/stop", {}).catch(() => {});
    if (e.name === "AbortError") m.stats = "Stopped after " + secs((performance.now() - began) / 1000); else m.error = e instanceof TypeError ? "Cannot reach the server. Is it still running?" : e.message;
  }
  clearInterval(timer); delete m.note; delete m.rid; if (!m.think) delete m.think;
  if (chats.includes(c)) { save(); } if (c === chat) { const end = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 80; fill(m); if (end) scroll.scrollTop = scroll.scrollHeight; meter(); }
  return m;
}

// ---------------------------------------------------------------- monitor
let state = null, samples = [], last = 0, seen = null, pane = "output", detail = null; const SPAN = 300;
const CHARTS = [["read", "Reading speed", "tok/s", num, 100], ["write", "Writing speed", "tok/s", one, 10], ["temp_c", "GPU temperature", "°C", num, 100], ["power_w", "GPU power", "W", num, 50], ["cpu_pct", "CPU use", "%", num, 100]].map(([key, title, unit, f, low]) => {
  const box = el("div", "card chart"), row = el("div", "row"), now = el("b"), svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"); row.append(el("h2", "", title + ", last 5 minutes"), now); box.append(row, svg); $("charts").append(box);
  const c = { key, title, unit, f, low, now, svg, hover: null }; svg.onpointermove = e => { c.hover = e.clientX - svg.getBoundingClientRect().left; plot(c); }; svg.onpointerleave = () => { c.hover = null; plot(c); }; return c;
});
function plot(c) {
  const S = (n, a, t) => { const e = document.createElementNS("http://www.w3.org/2000/svg", n); for (const k in a) e.setAttribute(k, a[k]); if (t !== undefined) e.textContent = t; return e; };
  const W = c.svg.clientWidth || 500, H = 130, L = 44, B = 18, T = 6, end = last, pts = samples.filter(s => typeof s[c.key] === "number" && s.t > end - SPAN); c.svg.setAttribute("viewBox", `0 0 ${W} ${H}`); c.svg.setAttribute("role", "img");
  const cur = pts.length ? pts[pts.length - 1] : null; c.now.textContent = cur ? c.f(cur[c.key]) + " " + c.unit : "Not available"; c.svg.setAttribute("aria-label", c.title + ": " + c.now.textContent);
  let top = Math.max(c.low, ...pts.map(p => p[c.key])); const step = Math.pow(10, Math.floor(Math.log10(top))); top = [1, 2, 2.5, 5, 10].map(k => k * step).find(v => v >= top);
  const x = t => L + (t - end + SPAN) / SPAN * (W - L - 6), y = v => T + (1 - v / top) * (H - T - B), out = [];
  for (const v of [0, top / 2, top]) out.push(S("line", { class: "grid", x1: L, x2: W - 6, y1: y(v), y2: y(v) }), S("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, num(v)));
  out.push(S("text", { x: L, y: H - 2 }, "5 min ago"), S("text", { x: W - 6, y: H - 2, "text-anchor": "end" }, "now"));
  let d = "", prev = 0; for (const p of pts) { d += (prev && p.t - prev < 4 ? "L" : "M") + x(p.t).toFixed(1) + " " + y(p[c.key]).toFixed(1); prev = p.t; } if (d) out.push(S("path", { class: "path", d }));
  if (c.hover !== null && pts.length) {
    const p = pts.reduce((a, b) => Math.abs(x(b.t) - c.hover) < Math.abs(x(a.t) - c.hover) ? b : a), px = x(p.t);
    out.push(S("line", { class: "cross", x1: px, x2: px, y1: T, y2: H - B }), S("circle", { class: "dot", cx: px, cy: y(p[c.key]), r: 5 }));
    c.now.textContent = c.f(p[c.key]) + " " + c.unit + " at " + new Date(p.t * 1000).toLocaleTimeString();
  }
  c.svg.replaceChildren(...out);
}
const bar = (id, part) => { $(id).firstElementChild.style.width = Math.max(0, Math.min(1, part || 0)) * 100 + "%"; };
function showTunnel(t) {
  for (const id of ["c-out-t", "c-out-d"]) $(id).hidden = !t; if (!t) return;
  $("c-out").textContent = t.host ? "https://" + t.host + "/v1" : ""; $("c-out-note").textContent = t.state === "ready" ? (t.own ? "" : "New address at each start.") : t.state === "failed" ? "The tunnel did not start." : "Connecting…";
}

// Behind a relay (relay.py) there is no single engine to look at: the monitor becomes a list of computers, and there is no Model tab.
function machines() {
  $("tab-monitor").textContent = "Computers"; $("tab-options").hidden = true;
  if ($("tab-chat").getAttribute("aria-selected") === "true") return;
  $("monitor").hidden = $("options").hidden = true; $("machines").hidden = false; $("tab-monitor").setAttribute("aria-selected", true); $("tab-options").setAttribute("aria-selected", false);
  const all = state.machines, on = all.filter(m => m.online); $("k-sub").textContent = on.length + " of " + all.length + " connected";
  $("k-table").tBodies[0].replaceChildren(...all.map(m => { const tr = el("tr"), td = (v, c) => tr.append(el("td", c || "", v)); td(m.name); td(!m.online ? "Not connected" : m.active ? "Busy" : m.state === "ready" ? "Ready" : m.state === "loading" ? "Loading" : m.state === "failed" ? "Engine stopped" : "No model loaded"); td(m.online && m.model || "–"); td(m.online ? num(m.active) : "–", "n"); td(m.online ? num(m.done) : "–", "n"); td(m.models.join(", ") || "–"); return tr; }));
  $("k-url").textContent = location.origin + "/v1"; $("k-models").textContent = state.models.map(m => m.id).join(", ") || "–";
}

function monitor() {
  const s = state, st = s.status, r = s.requests.find(q => ["reading", "writing", "remembering"].includes(q.state)), cur = s.samples.length ? s.samples[s.samples.length - 1] : samples[samples.length - 1] || {};
  $("m-model").textContent = s.model; $("m-sub").textContent = [num(s.context) + " tokens of context", s.kv + " cache", s.draft ? "drafting " + s.draft + (s.draft > 1 ? " tokens" : " token") : "no drafting"].join(", ");
  const pick = s.models.find(m => m.id === wanted()) || s; $("load").hidden = ["ready", "loading", "unloading"].includes(pick.state); $("load").textContent = s.models.length > 1 ? "Load " + wanted() : "Load model"; $("unload").hidden = !$("load").hidden && s.state !== "ready"; $("unload").disabled = s.state !== "ready";
  $("t-now").textContent = s.state === "loading" ? "Loading" : s.state === "unloading" ? "Unloading" : s.state !== "ready" ? (s.state === "failed" ? "Stopped by an error" : "Not loaded") : r ? (r.state === "reading" ? "Reading" : r.state === "remembering" ? "Taking notes" : "Writing") : "Idle";
  $("t-now-bar").hidden = !(r && r.state === "reading"); if (r && r.state === "reading") bar("t-now-bar", r.at / r.prompt);
  $("t-now-note").textContent = s.state === "loading" ? secs(s.loading_s) + " so far" : r ? (r.state === "reading" ? num(r.at) + " of " + num(r.prompt) + " tokens" : r.state === "remembering" ? "the conversation has outgrown the context" : num(r.made) + " tokens written") + (s.queued ? ", " + s.queued + " waiting" : "") : "";
  const on = s.state === "ready", used = on ? (r ? (r.state === "reading" ? r.at : r.prompt + (r.made || 0)) : st.pos) || 0 : 0;
  $("t-ctx").textContent = on ? num(used) : "–"; bar("t-ctx-bar", used / s.context); $("t-ctx-note").textContent = on ? "of " + num(s.context) + (st.marks ? ", " + st.marks + (st.marks > 1 ? " checkpoints" : " checkpoint") + " to go back to" : "") + (st.parked ? ". " + st.parked + (st.parked > 1 ? " other chats" : " other chat") + " kept in RAM" : "") : "";
  $("t-mem").textContent = cur.vram_used_gib ? one(cur.vram_used_gib) + " GiB" : on ? one(st.vram_gib) + " GiB" : "–"; bar("t-mem-bar", cur.vram_gib ? cur.vram_used_gib / cur.vram_gib : 0);
  $("t-mem-note").textContent = on ? (st.experts ? "Experts " + one(st.experts_gib) + ", cache" : "Cache") + " and work space " + one(st.runtime_gib) + ", rest of the model " + one(st.dense_gib) : "";
  const inV = on ? st.experts - st.experts_in_ram : 0; $("t-exp").textContent = on && st.experts ? (100 * inV / st.experts).toFixed(1) + "%" : "–"; bar("t-exp-bar", on && st.experts ? inV / st.experts : 0); $("t-exp-note").textContent = on && !st.experts ? "This model has none" : on ? num(st.experts_in_ram) + " of " + num(st.experts) + " in system RAM" + (st.lodging ? ". " + num(st.lodging) + " more sit in cache space the context has not used yet; as it fills they move back to RAM, down to " + (100 * (inV - st.lodging) / st.experts).toFixed(1) + "% in VRAM" : "") : "";
  // Drafts and prompt cache: the last 20 finished requests to the loaded model
  const done = s.requests.filter(q => q.state === "completed" && q.model === s.model && q.timings).slice(0, 20), dr = done.filter(q => q.timings.draft_rounds > 0);
  const rounds = dr.reduce((a, q) => a + q.timings.draft_rounds, 0), right = dr.reduce((a, q) => a + q.timings.draft_n_accepted, 0), tried = dr.reduce((a, q) => a + q.timings.draft_rounds * (q.timings.draft_size || s.draft || 1), 0);
  $("t-draft").textContent = !on ? "–" : !s.draft ? "Off" : tried ? (100 * right / tried).toFixed(0) + "%" : "No requests yet"; bar("t-draft-bar", tried ? right / tried : 0);
  $("t-draft-note").textContent = on && s.draft && rounds ? one((rounds + right) / rounds) + " tokens per step, " + num(right) + " of " + num(tried) + " drafted tokens kept, last " + dr.length + (dr.length > 1 ? " requests" : " request") : on && !s.draft ? "This model is not drafting" : "";
  const asked = done.reduce((a, q) => a + q.prompt, 0), hit = done.reduce((a, q) => a + (q.cached || 0), 0), last_q = done[0];
  $("t-cache").textContent = on && asked ? (100 * hit / asked).toFixed(0) + "%" : on ? "No requests yet" : "–"; bar("t-cache-bar", asked ? hit / asked : 0);
  $("t-cache-note").textContent = on && asked ? "of prompt tokens already read, last " + done.length + (done.length > 1 ? " requests" : " request") + (last_q ? "; latest " + num(last_q.cached || 0) + " of " + num(last_q.prompt) : "") + (st.marks ? ". " + st.marks + (st.marks > 1 ? " checkpoints" : " checkpoint") : "") + (st.parked ? ", " + st.parked + (st.parked > 1 ? " chats" : " chat") + " kept in RAM" : "") : "";
  // Expert cache, since the model loaded: runs whose weights were in VRAM, experts copied in from RAM, runs on the CPU (none yet: the GPU reads RAM experts over PCIe)
  const xu = st.expert_uses; $("t-xc").textContent = !on ? "–" : !st.experts ? "No experts" : typeof xu !== "number" ? "–" : xu ? (100 * (1 - st.expert_uses_ram / xu)).toFixed(1) + "% in VRAM" : "No requests yet"; bar("t-xc-bar", xu ? 1 - st.expert_uses_ram / xu : 0);
  $("t-xc-note").textContent = on && st.experts && typeof xu === "number" ? num(xu) + " expert runs since loading: " + num(xu - st.expert_uses_ram) + " from VRAM, " + num(st.expert_uses_ram) + " from system RAM. " + num(st.experts_copied) + " experts copied in for prompts, " + num(st.experts_cpu || 0) + " run on the CPU" : on && st.experts ? "Restart the server to see it" : "";
  $("t-cpu").textContent = typeof cur.cpu_pct === "number" ? num(cur.cpu_pct) + "%" : "–"; bar("t-cpu-bar", (cur.cpu_pct || 0) / 100);
  $("t-cpu-note").textContent = typeof cur.engine_cpu_pct === "number" ? "Engine " + one(cur.engine_cpu_pct) + "% of all cores (" + one(cur.engine_cpu_pct * (navigator.hardwareConcurrency || 1) / 100) + " cores busy)" : typeof cur.cpu_pct === "number" ? "Whole system" : "Restart the server to see it";
  for (const c of CHARTS) if (c.hover === null) plot(c);
  $("r-none").hidden = s.requests.length > 0; $("r-table").hidden = !s.requests.length; const focus = document.activeElement?.dataset?.id;
  $("r-table").tBodies[0].replaceChildren(...s.requests.slice(0, 50).map(q => {
    const tr = el("tr"), t = q.timings || {}, live = !["completed", "error", "cancelled"].includes(q.state), td = (v, c) => tr.append(el("td", c, v)); td(new Date(q.t * 1000).toLocaleTimeString()); td(q.state[0].toUpperCase() + q.state.slice(1) + (q.finish === "tool_calls" ? ", tool call" : q.finish === "length" ? ", length limit" : ""));
    if (q.error) { const e = el("td", "error-text", q.error); e.colSpan = 7; tr.append(e); }
    else { td(num(q.prompt), "n"); td(num(q.cached), "n"); td(num(t.prompt_per_second), "n"); td(t.first_token_ms ? secs(t.first_token_ms / 1000) : "–", "n"); td(num(q.made), "n"); td(one(t.predicted_per_second), "n"); td(secs(live ? s.now - q.t : q.took), "n"); }
    const b = el("button", "btn small", "View"), last_ = el("td"); b.dataset.id = q.id; b.onclick = () => look(q.id); last_.append(b); tr.append(last_); return tr;
  })); if (focus) document.querySelector(`[data-id="${CSS.escape(focus)}"]`)?.focus({ preventScroll: true });
  $("m-omni").textContent = s.omni ? "Omni model: " + ({ idle: "not started, it starts when it is needed", cpu: "ready on the CPU", igpu: "ready on the graphics unit inside the processor", gpu: "ready on the GPU" })[s.omni] : ""; $("c-url").textContent = location.origin + "/v1"; showTunnel(s.tunnel); $("c-link-t").hidden = $("c-link").hidden = !s.link; if (s.link) $("c-link").textContent = s.link.state === "ready" ? "Connected to " + s.link.host : "Not connected to " + s.link.host + (s.link.error ? ": " + s.link.error : ""); $("c-model").textContent = s.models.map(m => m.id).join(", ");
}
async function look(id) { seen = id; try { detail = await api("/api/requests/" + encodeURIComponent(id)); } catch (e) { notice(e.message); return; } showDetail(); $("r-detail").scrollIntoView({ block: "nearest" }); }
function showDetail() { $("r-detail").hidden = !detail; if (!detail) return; $("d-title").textContent = new Date(detail.t * 1000).toLocaleTimeString() + "  " + detail.path + "  " + detail.model; $("d-in").setAttribute("aria-pressed", pane === "input"); $("d-out").setAttribute("aria-pressed", pane === "output"); $("d-text").textContent = detail[pane] || "Nothing yet"; }
$("d-in").onclick = () => { pane = "input"; showDetail(); }; $("d-out").onclick = () => { pane = "output"; look(seen); }; $("d-close").onclick = () => { detail = null; showDetail(); };
$("load").onclick = () => api("/api/engine/start", { model: wanted() }).then(poll, e => notice(e.message));
$("unload").onclick = () => { $("unload").disabled = true; api("/api/engine/stop", { model: state.model }).then(poll, e => notice(e.message)); };

const leave = (path, ask, b) => { if (!confirm(ask)) return; $("again").disabled = $("off").disabled = true; api(path, {}).then(() => notice(b), e => { notice(e.message); poll(); }); };
$("again").onclick = () => leave("/api/restart", "Restart the server? Conversations are saved and loaded again. Requests in line are turned away.", "Restarting. The page connects again by itself.");
$("off").onclick = () => leave("/api/shutdown", "Shut the server down? Conversations are saved. It has to be started again at the computer.", "The server is shutting down.");
const setCool = () => { const t = $("cool").checked ? Math.min(110, Math.max(50, Number($("coolat").value) || 80)) : 0; $("cool").disabled = $("coolat").disabled = true; api("/api/settings", { max_temp: t }).then(poll, e => { notice(e.message); poll(); }); };
$("cool").onchange = $("coolat").onchange = setCool;
$("spare").onchange = () => { const v = $("spare").value.trim(); $("spare").disabled = true; api("/api/settings", { reserve_ram: v === "" ? null : Math.min(1024, Math.max(2, Number(v) || 5)) }).then(poll, e => { notice(e.message); poll(); }); };
$("margin").onchange = () => { const v = $("margin").value.trim(); $("margin").disabled = true; api("/api/settings", { reserve_vram: v === "" ? null : Math.min(8192, Math.max(512, Number(v) || 1024)) }).then(poll, e => { notice(e.message); poll(); }); };
$("revive").onchange = () => { const on = $("revive").checked; $("revive").disabled = true; api("/api/settings", { auto_restart: on }).then(poll, e => { notice(e.message); poll(); }); };

// With several models, the chosen one answers. The server loads it when a message needs it.
const wanted = () => state?.models.some(m => m.id === store.get("model", "") && (!m.paints || state.models.every(o => o.paints))) ? store.get("model", "") : (state?.models.find(m => m.id === state.model && !m.paints) || state?.models.find(m => !m.paints))?.id || state?.model;
function models() {
  $("mic").hidden = !state.omni || !navigator.mediaDevices?.getUserMedia || !window.MediaRecorder;
  const box = $("model"), talk = state.models.filter(m => !m.paints), all = talk.length ? talk : state.models; box.hidden = all.length < 2; if (document.activeElement === box) return;
  box.replaceChildren(...all.map(m => { const o = el("option", "", m.id + (m.state === "ready" ? " (loaded)" : "")); o.value = m.id; o.selected = m.id === wanted(); return o; }));
}
$("model").onchange = () => { store.set("model", $("model").value); $("model").blur(); poll(); };

// Model tab: every setting of the chosen model. The server says which there are; this only draws them. What is typed stays until it is saved, or another model is chosen.
let opt = null, optKey = "", optAsk = 0;
const optValue = f => { const b = $("o-" + f.key); return f.kind === "switch" ? b.checked : f.kind === "choice" ? f.choices.find(c => String(c[0]) === b.value)?.[0] ?? null : b.value.trim() === "" ? null : b.valueAsNumber; };
const same = (f, a, b) => (a ?? null) === (b ?? null);
const optEdits = () => Object.fromEntries((opt?.fields || []).filter(f => !same(f, optValue(f), opt.values[f.key])).map(f => [f.key, optValue(f)]));
const optShow = f => f.suggested === null ? f.empty || "none" : f.kind === "switch" ? (f.suggested ? "on" : "off") : f.kind === "choice" ? f.choices.find(c => c[0] === f.suggested)?.[1] ?? f.suggested : num(f.suggested) === "–" ? f.suggested : f.suggested.toLocaleString("en-US");
async function options(fresh) {  // asks again when the tab opens, another model is chosen, or the model's state changes
  if (!state) return; const id = wanted(), key = id + " " + (state.models.find(m => m.id === id)?.state || ""); if (!fresh && key === optKey) return optNotes();
  const keep = opt?.model === id ? optEdits() : {}, ask = ++optAsk; optKey = key;
  try { const o = await api("/api/model?model=" + encodeURIComponent(id)); if (ask !== optAsk) return; optDraw(o, keep); } catch (e) { optKey = ""; notice(e.message); }
}
function optDraw(o, keep) {
  const focus = document.activeElement?.id; opt = o; $("o-model").textContent = o.model;
  $("o-groups").replaceChildren(...[...new Set(o.fields.map(f => f.group))].map(g => {
    const card = el("section", "card"); card.append(el("h2", "", g));
    for (const f of o.fields.filter(x => x.group === g)) {
      const row = el("div", "option"), label = el("label", "", f.label), v = f.key in keep ? keep[f.key] : o.values[f.key]; let b; label.htmlFor = "o-" + f.key;
      if (f.kind === "choice") { b = el("select", "btn"); for (const [k, t] of f.choices) { const c = el("option", "", t); c.value = k; b.append(c); } b.value = String(v); }
      else { b = el("input"); b.type = f.kind === "switch" ? "checkbox" : "number"; if (f.kind === "switch") b.checked = v; else { b.min = f.min; b.max = f.max; b.step = f.step; b.placeholder = f.empty || ""; b.value = v ?? ""; } }
      b.id = "o-" + f.key; b.setAttribute("aria-describedby", "n-" + f.key); b.oninput = optNotes; const n = el("p", "muted small"); n.id = "n-" + f.key; row.append(label, b, n); card.append(row);
    } return card;
  }));
  $("o-files").replaceChildren(...o.files.flatMap(([n, p]) => { const d = el("dd"); d.append(el("code", "", p)); return [el("dt", "", n), d]; }));
  if (focus?.startsWith("o-")) $(focus)?.focus({ preventScroll: true }); optNotes();
}
function optBad(f) { const b = $("o-" + f.key), v = optValue(f); if (f.kind !== "number") return ""; if (b.validity.badInput) return "This is not a number."; if (v === null) return ""; return v < f.min || v > f.max || (f.whole && v % 1) ? "Give a " + (f.whole ? "whole " : "") + "number from " + num(f.min) + " to " + num(f.max) + "." : ""; }
function optNotes() {
  if (!opt || !state) return; const s = state, live = s.model === opt.model && s.state === "ready", mine = s.models.find(m => m.id === opt.model)?.state; let bad = false, off = false;
  for (const f of opt.fields) {
    const n = $("n-" + f.key), v = optValue(f), wrong = optBad(f), other = !same(f, v ?? f.suggested, f.suggested); bad ||= !!wrong; off ||= other; const say = [];
    if (wrong) say.push(wrong); else {
      if (f.key === "context") {
        const c = v ?? f.suggested; if (opt.trained_context && c > opt.trained_context) say.push("The model was trained for " + num(opt.trained_context) + " tokens. Beyond that its positions are stretched, and it recalls the text less reliably.");
        if (c > f.suggested) say.push(opt.spills ? "Longer than suggested: more of the model or of the cache may go to system RAM, and it gets slower." : "This model keeps its whole cache in video memory. If the context does not fit there, the model does not load."); }
      if (f.help) say.push(f.help); if (other) say.push("Suggested: " + optShow(f) + "."); }
    n.textContent = say.join(" "); n.classList.toggle("error-text", !!wrong); $("o-" + f.key).setAttribute("aria-invalid", !!wrong); }
  const n = Object.keys(optEdits()).length, on = ["ready", "loading"].includes(mine), busy = mine === "unloading";
  const st = s.status, split = live && typeof st.resident === "number" && st.resident < st.context;
  $("o-sub").textContent = live ? "Loaded with " + num(s.context) + " tokens of context, " + (split ? num(st.resident) + " of them in video memory and " + num(st.context - st.resident) + " in system RAM, which is slower." : "all in video memory.") : { ready: "Loaded.", loading: "Loading…", unloading: "Unloading…", failed: "Stopped by an error.", stopped: "Not loaded." }[mine] || "";
  $("o-error").hidden = mine !== "failed" || !opt.error; $("o-error").textContent = opt.error;
  $("o-reload").textContent = on || busy ? "Reload with new configuration" : "Load with this configuration"; $("o-reload").disabled = bad || busy || (on && !n && !opt.pending); $("o-save").disabled = bad || !n; $("o-reset").disabled = !off;
  $("o-note").textContent = bad ? "Correct the marked setting first." : n ? n + (n > 1 ? " changes" : " change") + " not saved yet." + (on ? " Reloading waits for the reply at work." : "") : opt.pending ? "Saved, but the model still runs with the earlier settings. Reload it to use these." : opt.changed.length ? "These are your own settings. They are kept when the server restarts." : "These are the suggested settings.";
}
async function optSave(reload) {
  const edits = optEdits(); for (const id of ["o-reload", "o-save", "o-reset"]) $(id).disabled = true;
  try { const o = await api("/api/model", { model: opt.model, options: edits, reload }); optDraw(o, {}); poll(); } catch (e) { notice(e.message); optNotes(); }
}
$("o-form").onsubmit = e => { e.preventDefault(); if (!$("o-reload").disabled) optSave(true); };
$("o-save").onclick = () => optSave(false);
$("o-reset").onclick = () => { for (const f of opt.fields) { const b = $("o-" + f.key); if (f.kind === "switch") b.checked = f.suggested; else b.value = f.suggested ?? ""; } optNotes(); };

// ---------------------------------------------------------------- image model: where its files are. They can be changed at the computer itself only
const pick = (v, t) => { const o = el("option", "", t); o.value = v; return o; };
let stu = null, stuAsk = 0;
const stuEdits = () => { const o = {}; if (!stu) return o; for (const p of stu.parts) { const v = $("i-" + p.key).value.trim(); if (v !== p.value) o[p.key] = v || null; } if ($("i-device").value !== stu.device) o.image_device = $("i-device").value; return o; };
async function studio() { const ask = ++stuAsk; try { const v = await api("/api/image-model"); if (ask === stuAsk) stuDraw(v, stu ? stuEdits() : {}); } catch (e) { $("i-error").hidden = false; $("i-error").textContent = e.message; } }
function studioState() { const m = state.models.find(m => m.paints)?.state; if (stu && m && m !== stu.state) studio(); }
function stuDraw(v, keep) {
  const focus = document.activeElement?.id; stu = v; $("i-family").replaceChildren(...v.families.map(f => pick(f.id, f.name))); $("i-family").value = v.family; $("i-title").textContent = v.families.find(f => f.id === v.family).name + " files";
  $("i-device").replaceChildren(...v.devices.map(([k, t]) => pick(k, t))); $("i-device").value = keep.image_device ?? v.device; $("i-where").textContent = v.here ? "Model, VAE and LoRA are folders: you choose from their files for every picture. A single file works too." : "The files can only be changed in a browser on the computer itself.";
  $("i-parts").replaceChildren(...v.parts.map(p => {
    const row = el("div", "option place"), l = el("label", "", p.label + (p.needed ? "" : " (optional)")), b = el("input"), n = el("p", "small " + (p.wrong ? "error-text" : "muted")); l.htmlFor = b.id = "i-" + p.key; b.type = "text"; b.spellcheck = false; b.readOnly = !v.here; b.value = p.key in keep ? keep[p.key] ?? "" : p.value; b.oninput = () => { stuWrong(p.key, null); stuNotes(); };
    n.id = "in-" + p.key; b.setAttribute("aria-describedby", n.id); row.append(l, b);
    if (v.here) { const f = el("button", "btn browse", "Browse…"); f.type = "button"; f.setAttribute("aria-label", "Browse: " + p.label); f.onclick = () => stuBrowse(p.key); row.append(f); }
    row.append(n); setTimeout(() => stuWrong(p.key, p.wrong)); return row;
  }));
  if (focus?.startsWith("i-")) $(focus)?.focus({ preventScroll: true }); stuNotes();
}
function stuWrong(key, why) { const n = $("in-" + key); if (!n) return; n.className = "small " + (why ? "error-text" : "muted"); n.textContent = why ? why[0].toUpperCase() + why.slice(1) + "." : ""; }
async function stuBrowse(key) {  // the window opens on the computer, which is where this page is, too
  const all = on => document.querySelectorAll("#i-parts .browse").forEach(b => { b.disabled = !on; }), note = $("i-note"); all(false); note.textContent = "Choose in the window that has opened. It may be behind the browser."; $("i-error").hidden = true; let said = "";
  try { const r = await api("/api/image-model/browse", { key, value: $("i-" + key).value }); if (r.path) { $("i-" + key).value = r.path; stuWrong(key, r.wrong); } } catch (e) { said = e.message; }
  all(true); stuNotes(); if (said) { $("i-error").hidden = false; $("i-error").textContent = said; }
}
function stuNotes() {
  const v = stu, n = Object.keys(stuEdits()).length, on = v.state === "ready" || v.state === "loading", busy = v.state === "unloading";
  $("i-sub").textContent = !v.set_up ? "Not set up yet: name the files below, then the Pictures tab appears." : { ready: "Loaded.", loading: "Loading…", unloading: "Unloading…", failed: "Stopped by an error.", stopped: "Not loaded. It loads by itself when a picture is asked for." }[v.state];
  $("i-error").hidden = v.state !== "failed" || !v.error; $("i-error").textContent = v.error;
  $("i-device-note").textContent = { arc: "Fastest. The chat model leaves the card while pictures are made.", xe: "Much slower. The chat model can stay on the card; about 13 GB of system RAM are used.", cpu: "Slowest, up to 1024 × 1024. The chat model can stay on the card; about 13 GB of system RAM are used." }[$("i-device").value];
  $("i-save").disabled = !n; $("i-load").textContent = on ? "Reload" : "Load"; $("i-load").disabled = !v.set_up || busy || !!n || (on && !v.pending); $("i-unload").disabled = v.state !== "ready";
  $("i-note").textContent = n ? n + (n > 1 ? " changes" : " change") + " not saved yet." : v.pending ? "Saved, but the model still runs with the earlier settings. Reload it to use these." : "";
}
async function stuSend(body) { for (const id of ["i-save", "i-load", "i-unload"]) $(id).disabled = true; try { const v = await api("/api/image-model", body); stuAsk++; stuDraw(v, {}); $("i-note").textContent ||= body.options ? "Saved." : ""; poll(); } catch (e) { stuNotes(); $("i-error").hidden = false; $("i-error").textContent = e.message; } }
$("i-form").onsubmit = e => { e.preventDefault(); if (!$("i-save").disabled) stuSend({ options: stuEdits() }); };
$("i-load").onclick = () => stuSend({ do: "reload" }); $("i-unload").onclick = () => stuSend({ do: "unload" }); $("i-device").onchange = stuNotes;

// ---------------------------------------------------------------- pictures
let paint = null, drawing = null;
const plainName = n => n.replace(/\.safetensors$/i, "");
const fastNow = () => $("p-fast8").checked ? 8 : $("p-fast4").checked ? 4 : 0;
async function painting() {  // what the server offers, read when the tab is opened
  try { paint = await api("/api/images"); } catch (e) { $("p-error").hidden = false; $("p-error").textContent = e.message; return; }
  const kept = store.get("paint", {}), first = !$("p-size").options.length, fill = (id, names, want) => { $(id).replaceChildren(...names.map(n => pick(n, id === "p-size" ? n.replace("x", " × ") : plainName(n)))); if (names.includes(want)) $(id).value = want; };
  fill("p-model", paint.models, kept.model || paint.used.model); fill("p-vae", paint.vaes, kept.vae || paint.used.vae); fill("p-size", paint.sizes, kept.device === paint.device && kept.size || paint.size);
  const slots = first ? kept.loras || [] : lorasNow(true);
  $("p-lora-box").hidden = !paint.loras.length;
  $("p-loras").replaceChildren(...Array.from({ length: paint.slots }, (_, i) => {
    const row = el("div", "row"), s = el("select", "btn"), n = el("input"), old = slots[i]; s.setAttribute("aria-label", "LoRA " + (i + 1)); n.setAttribute("aria-label", "Strength of LoRA " + (i + 1));
    s.append(pick("", "None"), ...paint.loras.map(l => pick(l, plainName(l)))); n.type = "number"; n.min = -4; n.max = 4; n.step = 0.05; n.value = old?.strength ?? 1; if (old && paint.loras.includes(old.name)) s.value = old.name; n.disabled = !s.value;
    s.onchange = () => { const k = s.value && (s.value === paint.fast?.lora ? 8 : s.value === paint.fast4?.lora ? 4 : 0); if (k) { s.value = ""; toast(`That is the LoRA for ${k} steps. Tick “${k} steps” to use it.`); } n.disabled = !s.value; paintKeep(); }; n.onchange = paintKeep;
    row.append(s, n); return row;
  }));
  if (first) { const want = kept.fast ?? 8; $("p-fast8").checked = want === 8; $("p-fast4").checked = want === 4; }
  for (const [id, has] of [["p-fast8", paint.fast], ["p-fast4", paint.fast4]]) { $(id).disabled = !has; if (!has) $(id).checked = false; $(id).parentElement.title = has ? "" : "Set its LoRA under Image model"; }
  if (first) usual(); else wayNote();
}
const lorasNow = all => [...$("p-loras").children].map(r => ({ name: r.children[0].value, strength: Number(r.children[1].value) })).filter(l => all || l.name);
function paintKeep() { store.set("paint", { model: $("p-model").value, vae: $("p-vae").value, size: $("p-size").value, device: paint?.device, fast: fastNow(), loras: lorasNow(true) }); }
for (const id of ["p-model", "p-vae", "p-size"]) $(id).onchange = paintKeep;
function wayNote() { const f = fastNow(), off = [!paint.fast && "8", !paint.fast4 && "4"].filter(Boolean); $("p-way").textContent = (f === 4 ? "Quickest, and plainer." : f === 8 ? "" : `Full quality, ${paint.full.steps} steps.`) + (off.length ? ` ${off.join(" and ")} steps: set the LoRA under Image model first.` : ""); }
function usual() { const f = fastNow(), d = f === 8 ? paint.fast : f === 4 ? paint.fast4 : paint.full; $("p-steps").value = d.steps; $("p-cfg").value = d.cfg; $("p-sampler").value = d.sampler; wayNote(); }
for (const [id, other] of [["p-fast8", "p-fast4"], ["p-fast4", "p-fast8"]]) $(id).onchange = () => { if ($(id).checked) $(other).checked = false; usual(); paintKeep(); };
let shots = [];  // the newest first, like the cards
function shot(v, body) {  // a card: the picture, the prompt, and what made it
  const steps = body.steps + (body.steps === 1 ? " step" : " steps"), t = v.timings, src = "data:image/png;base64," + v.b64_json, [w, h] = v.size.split("x").map(Number), name = "picture-" + v.seed + ".png", loras = body.loras.map(l => `${plainName(l.name)} (${l.strength})`);
  const s = { src, w, h, name, prompt: body.prompt, about: [v.size.replace("x", " × "), steps, "seed " + v.seed, plainName(body.checkpoint || ""), plainName(body.vae || ""), ...loras].filter(Boolean).join(" · ") };
  const f = el("figure", "shot"), open = el("button", "shot-open"), i = el("img"), c = el("figcaption"), p = el("p", "shot-prompt", body.prompt), row = el("div", "row"), save = el("a", "btn small", "Download"), again = el("button", "btn small", "Use this seed");
  open.type = again.type = "button"; open.setAttribute("aria-label", "Enlarge: " + body.prompt); open.onclick = () => view(shots.indexOf(s)); i.src = src; i.alt = ""; i.width = w; i.height = h; p.title = body.prompt; save.href = src; save.download = name; again.onclick = () => { $("p-seed").value = v.seed; };
  row.append(save, again); c.append(p, el("p", "muted small", [v.size.replace("x", " × "), steps, "seed " + v.seed, secs(t.load_s + t.loras_s + t.prompt_s + t.steps_s + t.decode_s)].join(" · ")), row);
  open.append(i); f.append(open, c); shots.unshift(s); $("p-none").textContent = "Pictures are not stored anywhere: download the ones you want to keep before you close this page."; return f;
}

// One picture, large. scale 1 shows it whole; x and y move it from the middle of the stage, in pixels of the page.
const see = { at: 0, scale: 1, x: 0, y: 0, fit: 1, points: new Map(), moved: false };
const seeMost = () => Math.max(8 / see.fit, 4);  // up to 8 screen pixels for one of the picture
function seePlace() {
  const s = shots[see.at], b = $("v-stage"), i = $("v-img"); see.fit = Math.min(b.clientWidth / s.w, b.clientHeight / s.h, 1 / devicePixelRatio * 4); see.scale = Math.min(seeMost(), Math.max(1, see.scale));
  const w = s.w * see.fit * see.scale, h = s.h * see.fit * see.scale, mx = Math.max(0, (w - b.clientWidth) / 2), my = Math.max(0, (h - b.clientHeight) / 2); see.x = Math.min(mx, Math.max(-mx, see.x)); see.y = Math.min(my, Math.max(-my, see.y));
  i.style.width = w + "px"; i.style.height = h + "px"; i.style.transform = `translate(-50%, -50%) translate(${see.x}px, ${see.y}px)`; b.classList.toggle("zoomed", see.scale > 1);
  $("v-zoom").textContent = Math.round(see.fit * see.scale * devicePixelRatio * 100) + "%"; $("v-out").disabled = see.scale <= 1; $("v-in").disabled = see.scale >= seeMost();
}
function seeZoom(scale, px, py) {  // the point px, py of the window stays where it is
  const r = $("v-stage").getBoundingClientRect(), dx = px === undefined ? 0 : px - r.left - r.width / 2, dy = py === undefined ? 0 : py - r.top - r.height / 2, to = Math.min(seeMost(), Math.max(1, scale)), k = to / see.scale;
  see.x = dx - (dx - see.x) * k; see.y = dy - (dy - see.y) * k; see.scale = to; seePlace();
}
const seeFull = (px, py) => { const one = 1 / devicePixelRatio / see.fit; seeZoom(see.scale > 1 ? 1 : one > 1.05 ? one : 2, px, py); };
function view(k) {
  const s = shots[k]; if (!s) return; Object.assign(see, { at: k, scale: 1, x: 0, y: 0 }); see.points.clear(); $("v-img").src = s.src; $("v-img").alt = s.prompt; $("v-prompt").textContent = s.prompt; $("v-about").textContent = s.about; $("v-save").href = s.src; $("v-save").download = s.name;
  $("v-prev").hidden = k === 0; $("v-next").hidden = k === shots.length - 1; if (!$("viewer").open) $("viewer").showModal(); seePlace();
}
$("v-in").onclick = () => seeZoom(see.scale * 1.5); $("v-out").onclick = () => seeZoom(see.scale / 1.5); $("v-zoom").onclick = () => seeZoom(1); $("v-full").onclick = () => seeZoom(1 / devicePixelRatio / see.fit);
$("v-close").onclick = () => $("viewer").close(); $("v-prev").onclick = () => view(see.at - 1); $("v-next").onclick = () => view(see.at + 1);
$("viewer").onclose = () => { if ($("viewer").open) return; $("v-img").removeAttribute("src"); $("p-out").children[see.at]?.querySelector("button").focus({ preventScroll: true }); };
$("viewer").onkeydown = e => { if (e.ctrlKey || e.metaKey || e.altKey) return; const f = { "+": () => seeZoom(see.scale * 1.5), "=": () => seeZoom(see.scale * 1.5), "-": () => seeZoom(see.scale / 1.5), "0": () => seeZoom(1), ArrowLeft: () => view(see.at - 1), ArrowRight: () => view(see.at + 1) }[e.key]; if (f) { e.preventDefault(); f(); } };
{ const b = $("v-stage"), P = see.points, turn = e => e.target.closest("button");
  b.addEventListener("wheel", e => { e.preventDefault(); seeZoom(see.scale * Math.exp(-e.deltaY * (e.deltaMode ? 0.05 : 0.0015)), e.clientX, e.clientY); }, { passive: false });
  b.onpointerdown = e => { if (turn(e) || e.button) return; if (!P.size) see.moved = false; P.set(e.pointerId, [e.clientX, e.clientY]); b.setPointerCapture(e.pointerId); };
  b.onpointermove = e => {
    const was = P.get(e.pointerId); if (!was) return; const now = [e.clientX, e.clientY], other = [...P].find(([id]) => id !== e.pointerId)?.[1]; P.set(e.pointerId, now); if (Math.hypot(now[0] - was[0], now[1] - was[1]) > 2) see.moved = true;
    if (other) { const d = p => Math.hypot(p[0] - other[0], p[1] - other[1]); see.moved = true; see.x += (now[0] - was[0]) / 2; see.y += (now[1] - was[1]) / 2; if (d(was) > 0) seeZoom(see.scale * d(now) / d(was), (now[0] + other[0]) / 2, (now[1] + other[1]) / 2); }  // two fingers
    else { see.x += now[0] - was[0]; see.y += now[1] - was[1]; seePlace(); } };
  b.onpointerup = b.onpointercancel = e => P.delete(e.pointerId);
  b.ondblclick = e => { if (!turn(e)) seeFull(e.clientX, e.clientY); };
  b.onclick = e => { const r = $("v-img").getBoundingClientRect(); if (!turn(e) && !see.moved && see.scale === 1 && (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)) $("viewer").close(); };  // beside the picture
  addEventListener("resize", () => { if ($("viewer").open) seePlace(); }); }
$("p-form").onsubmit = async e => {
  e.preventDefault(); if (drawing) return drawing.abort(); if (!paint) return;
  const prompt = $("p-prompt").value.trim(), bar = $("p-bar"), note = $("p-note"), error = $("p-error"), n = Number($("p-n").value) || 1; error.hidden = true;
  if (!prompt) { error.textContent = "Describe the picture first."; error.hidden = false; $("p-prompt").focus(); return; }
  const body = { prompt, negative_prompt: $("p-no").value.trim(), size: $("p-size").value, n, fast: fastNow() || false, sampler: $("p-sampler").value, stream: true, checkpoint: $("p-model").value, vae: $("p-vae").value, loras: lorasNow() };
  for (const [id, k] of [["p-steps", "steps"], ["p-cfg", "cfg"], ["p-seed", "seed"]]) if ($(id).value !== "") body[k] = Number($(id).value);
  const stop = drawing = new AbortController(), begun = performance.now(); $("p-go").textContent = "Stop"; bar.hidden = false; bar.firstElementChild.style.width = "0%"; let made = 0, words = "Waiting for its turn";
  const tick = setInterval(() => { note.textContent = (state?.state === "loading" && !made ? "Loading the model" : words) + ", " + secs((performance.now() - begun) / 1000); }, 200);
  try {
    const r = await fetch("/v1/images/generations", { method: "POST", headers: headers(), body: JSON.stringify(body), signal: stop.signal });
    if (!r.ok) { const v = await r.json().catch(() => ({})); throw new Error(r.status === 401 ? "This server needs an API key. Enter it under Settings on the Chat tab." : v.error?.message || "HTTP " + r.status); }
    const reader = r.body.pipeThrough(new TextDecoderStream()).getReader(); let buf = "", done = false;
    while (!done) {
      const x = await reader.read(); if (x.done) break; buf += x.value;
      for (let k; (k = buf.indexOf("\n\n")) >= 0; buf = buf.slice(k + 2)) {
        const line = buf.slice(0, k); if (!line.startsWith("data: ")) continue; if (line === "data: [DONE]") { done = true; break; }
        const v = JSON.parse(line.slice(6)); if (v.error) throw new Error(v.error.message);
        if (v.type === "image_generation.progress") { words = (n > 1 ? `Picture ${v.index + 1} of ${n}, step ` : "Step ") + v.step + " of " + v.steps; bar.firstElementChild.style.width = (v.index + v.step / v.steps) / n * 100 + "%"; }
        if (v.type === "image_generation.completed") { made++; $("p-out").prepend(shot(v, body)); if ($("viewer").open) { see.at++; $("v-prev").hidden = false; } }
      }
    }
    if (!done) throw new Error("The connection to the server was lost.");
  } catch (e) { if (e.name !== "AbortError") { error.textContent = e instanceof TypeError ? "Cannot reach the server. Is it still running?" : e.message; error.hidden = false; } }
  clearInterval(tick); drawing = null; bar.hidden = true; $("p-go").textContent = "Make picture"; note.textContent = stop.signal.aborted ? "Stopped" : made ? "Done in " + secs((performance.now() - begun) / 1000) : "";
};

let pollTimer = 0, polling = false;
async function poll() {
  if (polling) return; polling = true; clearTimeout(pollTimer);
  try {
    const s = await api("/api/state?since=" + (last ? last.toFixed(2) : 0)); if (state && s.now < last) samples = []; const met = !state; state = s; if (met && chat && !chat.msgs.length) draw(); samples.push(...s.samples); if (samples.length > 900) samples = samples.slice(-900); if (samples.length) last = samples[samples.length - 1].t;
    if (pageError.startsWith("Cannot reach") || pageError.startsWith("This server needs")) pageError = "";
    const now = s.samples[s.samples.length - 1], r = s.requests.find(q => ["reading", "writing", "remembering"].includes(q.state)); $("pill").dataset.state = s.state === "loading" || s.state === "unloading" ? "wait" : s.state; models(); $("tab-images").hidden = s.relay || !s.models?.some(m => m.paints); $("tab-studio").hidden = !!s.relay;
    $("pill-text").textContent = s.state === "loading" ? "Loading the model, " + secs(s.loading_s) : s.state === "unloading" ? "Unloading the model" : s.state === "failed" ? "Engine stopped" : s.state === "stopped" ? "Not loaded" : r && r.path === "/v1/images/generations" ? "Making a picture" : r && now ? (r.state === "reading" ? "Reading, " + num(now.read) + " tok/s" : r.state === "remembering" ? "Taking notes" : "Writing, " + one(now.write) + " tok/s") : "Ready";
    $("revive").checked = s.auto_restart; $("revive").disabled = false; $("spare").disabled = false; if (document.activeElement !== $("spare")) $("spare").value = s.reserve_ram ?? ""; $("margin").disabled = false; if (document.activeElement !== $("margin")) $("margin").value = s.reserve_vram ?? ""; $("cool").checked = s.max_temp > 0; $("cool").disabled = $("coolat").disabled = false; if (s.max_temp > 0 && document.activeElement !== $("coolat")) $("coolat").value = s.max_temp; { const w = s.samples.at(-1)?.pause_ms; $("cooling").textContent = w ? ` It is cooling now: ${w} ms after every step.` : ""; } $("again").disabled = $("off").disabled = s.leaving || s.state === "loading" || s.state === "unloading";
    showNotice(); if (chat) meter(); if (s.relay) { machines(); $("pill-text").textContent = s.state === "ready" ? "Ready" : "No computer"; } else if (!$("monitor").hidden) monitor(); if (!s.relay && !$("options").hidden) options(); if (!s.relay && !$("studio").hidden) studioState();
  } catch (e) { $("pill").dataset.state = "failed"; $("pill-text").textContent = "No connection"; notice(e instanceof TypeError ? "Cannot reach the server. Is it still running?" : e.message); }
  polling = false; pollTimer = setTimeout(poll, document.hidden ? 5000 : 1000);
}
addEventListener("visibilitychange", () => { if (!document.hidden) poll(); });
addEventListener("resize", () => { if (state && !$("monitor").hidden) CHARTS.forEach(plot); });
{ const c = chats.find(c => c.msgs.at(-1)?.rid); if (c) open(c); else fresh(); } if (location.pathname === "/monitor") tab("monitor"); if (location.pathname === "/pictures") tab("images"); if (location.pathname === "/model") tab("options"); if (location.pathname === "/image-model") tab("studio"); poll(); tools(); $("s-key").addEventListener("change", tools);
