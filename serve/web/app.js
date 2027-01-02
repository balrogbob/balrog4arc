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

let lab = false;  // the Experimental tab is open, not the Model tab
let welcomed = false;  // without a model the page first shows the downloads
function tab(name) {
  const agents = name === "agents"; if (agents) name = "chat";  // the same page, for another chat
  for (const t of ["chat", "images", "audio", "solids", "films", "monitor", "lab", "options", "studio", "sound", "utter", "sculptor", "director", "mixer", "school", "shelf"]) { if (t !== "lab") $(t).hidden = t !== (name === "lab" ? "options" : name); $("tab-" + t).setAttribute("aria-selected", t === name); }
  $("tab-agents").setAttribute("aria-selected", false); if (agents) Agents.show(); else if (name === "chat") Agents.leave();
  $("machines").hidden = true;
  history.replaceState(null, "", { chat: "/", images: "/pictures", audio: "/audio", solids: "/3d", films: "/video", monitor: "/monitor", options: "/model", lab: "/experimental", studio: "/image-model", sound: "/audio-model", utter: "/speech-model", sculptor: "/3d-model", director: "/video-model", mixer: "/utilities", school: "/training", shelf: "/downloads" }[name]);
  if (state?.relay && name !== "chat") return machines();
  if (name === "options" || name === "lab") { lab = name === "lab"; optSide(); options(true); }
  if (name === "images") painting();
  if (name === "audio") Sounds.show();
  if (name === "solids") Solids.show();
  if (name === "sculptor") solidStudio.show();
  if (name === "films") Films.show();
  if (name === "director") videoStudio.show();
  if (name === "mixer") Mix.show(true);
  if (name === "school") School.show(true);
  if (name === "shelf") Shelf.show();
  if (name === "studio") imageStudio.show();
  if (name === "sound") audioStudio.show();
  if (name === "utter") speechStudio.show();
  if (name === "monitor" && state) monitor(); else if (name === "chat") $("input").focus();
}
$("tab-chat").onclick = () => tab("chat");
$("tab-images").onclick = () => tab("images");
$("tab-monitor").onclick = () => tab("monitor");
$("tab-options").onclick = () => tab("options"); $("tab-lab").onclick = () => tab("lab");
$("tab-studio").onclick = () => tab("studio");
$("tab-audio").onclick = () => tab("audio");
$("tab-utter").onclick = () => tab("utter");
$("tab-sound").onclick = () => tab("sound");
$("tab-solids").onclick = () => tab("solids"); $("tab-sculptor").onclick = () => tab("sculptor"); $("tab-films").onclick = () => tab("films"); $("tab-director").onclick = () => tab("director"); Shelf.begin();

const headers = () => ({ "Content-Type": "application/json", ...(apiKey ? { Authorization: "Bearer " + apiKey } : {}) });
const keyless = () => apiKey ? "The server does not accept the API key under Settings. Capital and small letters matter." : "This server needs an API key. Enter it under Settings.";
async function api(path, body, signal) {
  const r = await fetch(path, { headers: headers(), cache: "no-store", signal, ...(body ? { method: "POST", body: JSON.stringify(body) } : {}) }), v = await r.json();
  if (!r.ok) throw new Error(r.status === 401 ? keyless() : v.error?.message || "HTTP " + r.status);
  return v;
}
let pageError = "";
function notice(text) { pageError = text || ""; showNotice(); }
let toastTimer = 0;
function toast(text, red) { const t = $("toast"); t.textContent = text; t.classList.toggle("red", !!red); t.hidden = false; clearTimeout(toastTimer); toastTimer = setTimeout(() => { t.hidden = true; }, red ? 4000 : 7000); }
function showNotice() { const t = pageError || (state?.state === "failed" ? "The engine stopped: " + state.error : ""); $("notice").hidden = !t; $("notice").textContent = t; }

// ---------------------------------------------------------------- settings
const settings = Object.assign({ system: "", temp: "", max: "", key: "", think: true }, store.get("settings", {}));
for (const [id, k] of [["s-system", "system"], ["s-temp", "temp"], ["s-max", "max"]]) { $(id).value = settings[k]; $(id).oninput = () => { settings[k] = $(id).value; store.set("settings", settings); }; }
// The key is saved with every letter, but used only once it is finished: the page asks the server every second, and half a key would be a wrong one each time.
let apiKey = settings.key.trim();
{ // a link that ends in #key=.. brings the key along. Browsers keep that part to themselves, and it leaves the address bar at once
  const m = /^#key=(.+)$/.exec(location.hash); if (m) { try { apiKey = settings.key = decodeURIComponent(m[1]).trim(); store.set("settings", settings); } catch {} history.replaceState(null, "", location.pathname + location.search); }
  let wait = 0; const f = $("s-key"), say = t => { $("s-key-note").textContent = t; };
  const take = () => { clearTimeout(wait); if (f.value.trim() === apiKey) return; apiKey = f.value.trim(); say(apiKey ? "Checking…" : ""); if (apiKey) api("/api/state").then(() => { say("The server accepts this key."); poll(); }, e => say(e.message)); else poll(); };
  f.value = settings.key; f.onchange = take; f.onpaste = () => setTimeout(take); f.oninput = () => { settings.key = f.value.trim(); store.set("settings", settings); say(""); clearTimeout(wait); wait = setTimeout(take, 2500); };
  $("s-key-show").onchange = () => { f.type = $("s-key-show").checked ? "text" : "password"; };
}
$("think").checked = settings.think; $("think").onchange = () => { settings.think = $("think").checked; store.set("settings", settings); };
Agents.begin(); Compact.begin(); Prompts.begin(); Goal.begin(); Times.begin();
$("settings-btn").onclick = () => { const s = $("settings"); s.hidden = !s.hidden; $("settings-btn").setAttribute("aria-expanded", !s.hidden); };

// ---------------------------------------------------------------- chats
let chats = store.get("chats", []), chat = null, files = [];
const save = () => Keep.save();  // finds by itself what changed (chats.js)
function open(c) { chat = c; draw(); list(); Agents.draw(); Goal.draw(); Times.draw(); setTimeout(() => { if (chat === c) Keep.open(c); }); }  // fetches its messages if need be; a reply that this page lost sight of goes on
// Replies go on while another chat is open. One is at work at a time, with all its tools, as they share the workspace and the graphics card; the others wait in line.
// A job is the AbortController that stops the reply, with its chat, the model it was sent to, and m: the message being written.
const jobs = [], atWork = new Set();  // those whose turn it is: one, or several with a model that answers several at once
const joins = j => !atWork.size || [...atWork].every(w => w.model === j.model) && atWork.size < (state?.models.find(m => m.id === j.model)?.seats || 1);
const jobOf = c => jobs.find(j => j.chat === c);
function moveUp() { for (let j; (j = Agents.next(jobs.filter(j => j.go))) && joins(j);) { const go = j.go; delete j.go; atWork.add(j); go(); } jobsMoved(); }
async function myTurn(j) {  // waits until it is the job's turn
  if (atWork.has(j)) return;
  if (j.signal.aborted) throw new DOMException("", "AbortError");
  await new Promise((ok, no) => { j.go = ok; j.signal.addEventListener("abort", () => { delete j.go; no(new DOMException("", "AbortError")); }, { once: true }); moveUp(); });
}
function jobsMoved() { buttons(); list(); inLine(); Agents.draw(); Goal.draw(); }
function buttons() { const on = !!jobOf(chat); $("halt").hidden = !on; $("send").textContent = !on ? "Send" : ({ steer: "Steer", beside: "Ask now" })[settings.while] || (chat.agent ? "Steer" : "Queue"); showWaiting(); }

// Messages written while the model works. They wait here, by chat, until they are due: one that steers goes along with the next step, the others each get a reply of their own.
const Waiting = (() => {
  const all = store.get("waiting", {}), of = c => all[c.id] || [], keep = c => { if (all[c.id] && !all[c.id].length) delete all[c.id]; store.set("waiting", all); if (c === chat) showWaiting(); };
  return {
    of, add(c, x) { (all[c.id] ||= []).push(x); keep(c); }, drop(c, x) { const l = of(c), i = l.indexOf(x); if (i >= 0) l.splice(i, 1); keep(c); }, clear(c) { delete all[c.id]; store.set("waiting", all); }, changed: keep,
    take(c, end) {  // what is due now. end: the reply is finished, so the first one is due even if it does not steer
      const l = of(c), due = l.filter(x => x.now); if (!due.length && end && l.length) due.push(l[0]); if (due.length) { all[c.id] = l.filter(x => !due.includes(x)); keep(c); } return due; }
  };
})();
function showWaiting() {
  const l = Waiting.of(chat), on = !!jobOf(chat), box = $("waiting"); box.hidden = !l.length;
  box.replaceChildren(...l.map(x => {
    const row = el("li"), t = el("span", "text", x.content.replace(/\s+/g, " ").slice(0, 300) || "Picture"), b = (text, f, title) => { const k = el("button", "btn small", text); k.type = "button"; k.onclick = f; if (title) k.title = title; return k; };
    row.append(el("span", "muted small", !on ? "Not sent" : x.now ? "With the next step" : "Queued"), t);
    if (!on) row.append(b("Send", () => { if (jobOf(chat) || chat.stub) return; Waiting.drop(chat, x); say(x); })); else if (!x.now) row.append(b("Steer", () => { x.now = true; Waiting.changed(chat); }, "Send it with the next step instead of after the reply"));
    row.append(b("Edit", () => { if (!Waiting.of(chat).includes(x)) return; Waiting.drop(chat, x); input.value = [x.content, input.value].filter(Boolean).join("\n\n"); for (const i of x.images || []) files.push({ name: "picture", image: i }); showFiles(); grow(); input.focus(); }), b("Remove", () => Waiting.drop(chat, x))); return row;
  }));
}
function said(c, x, steer) { Beside.tell(c); c.at = Date.now(); const m = { role: "user", content: x.content, ...(x.from ? { from: x.from } : {}), ...(x.images?.length ? { images: x.images } : {}), ...(x.hint ? { hint: x.hint } : {}), ...(steer ? { steer: true } : {}) }; c.msgs.push(m); if (c === chat) { $("log").querySelector(".empty")?.remove(); $("log").append(message(m)); $("scroll").scrollTop = $("scroll").scrollHeight; } }
function say(x) { said(chat, x); list(); save(); reply(); }  // sends a message in the chat that is open
function inLine() {  // under the chat: what its last message waits for, or that nothing answers it
  $("log").querySelector(".in-line")?.remove(); const j = jobOf(chat), m = chat.msgs.at(-1), p = el("p", "in-line muted small");
  if (j?.go) p.textContent = atWork.size ? `In line: the reply in “${[...atWork][0].chat.title}” comes first.` : "In line…";
  else if (!j && !chat.stub && m && m.role !== "assistant" && !m.beside) { const b = el("button", "btn small", "Get a reply"); b.type = "button"; b.onclick = () => reply(); p.append("This message has no reply yet. ", b); } else return;
  $("log").append(p);
}
function fresh() { open({ id: Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 12), title: "New chat", msgs: [] }); $("input").focus(); }
function list() {
  Keep.sort();
  $("chats").replaceChildren(...chats.filter(c => !Agents.hidden(c)).map(c => {
    const row = el("div", "chat-row"), name = el("button", "name", c.title), del = el("button", "del", "Delete");
    row.setAttribute("aria-current", c === chat); name.onclick = () => c !== chat && open(c); name.title = c.title; del.setAttribute("aria-label", "Delete " + c.title);
    const pack = el("button", "del", "Archive"); pack.type = "button"; pack.hidden = !Keep.shared() || !c.rev; pack.setAttribute("aria-label", "Archive " + c.title); pack.onclick = () => Archive.add(c);
    del.onclick = () => { if (confirm("Delete “" + c.title + "”" + (Keep.shared() ? " in all your browsers" : "") + (Agents.team(c).length ? ", with its agents" : "") + "? This cannot be undone.")) { for (const a of Agents.team(c)) Keep.remove(a); Keep.remove(c); } };
    const j = jobOf(c); row.append(name, ...(j ? [el("span", "at-work" + (j.asks ? " asks" : ""), j.asks ? "asks you" : j.go ? "in line" : "writing")] : []), pack, del); return row;
  }));
}
function side(on) { $("side").classList.toggle("open", on); $("side-btn").setAttribute("aria-expanded", on); }  // on a phone the list lies over the chat
$("new").onclick = () => { side(false); fresh(); };
$("side-btn").onclick = () => side(true); $("side-close").onclick = () => side(false);
$("chats").addEventListener("click", e => { if (e.target.closest(".name")) side(false); });

function draw() {
  const log = $("log"); log.replaceChildren();
  if (chat.stub) log.append(el("p", "empty muted", "Opening the chat…"));
  else if (!chat.msgs.length) { const e = el("div", "empty"); e.append(el("h1", "", "What can I help with?"), el("p", "muted", !state ? "" : state.relay ? "The model runs on one of the computers behind this address." : "The model runs on this computer. Nothing you type leaves it.")); log.append(e); }
  for (const m of chat.msgs) if (m.role !== "tool") log.append(message(m));
  Beside.draw(chat); buttons(); inLine();
  $("scroll").scrollTop = $("scroll").scrollHeight; meter();
}
function message(m) {
  const box = el("div", "msg " + m.role); m.box = undefined; Object.defineProperty(m, "box", { value: box, enumerable: false, configurable: true, writable: true });
  if (m.beside) return Beside.box(m, box); if (m.handoff?.done) return Compact.box(m, box);
  if (m.role === "user") {
    box.textContent = m.content; if (m.from) { box.classList.add("from-agent"); box.prepend(el("span", "from", m.from === "lead" ? "The lead" : m.from === "agents" ? "The agents" : m.from === "timer" ? "Scheduled message" : m.from === "goal" || m.from === "idle" ? "Automatic message" : "Agent " + m.from)); }
    if (m.images) { const p = el("div", "pictures"); p.append(...m.images.map(u => { const i = el("img"); i.src = u; i.alt = "Attached image"; return i; })); box.prepend(p); }
    if (m.hint) { const h = el("span", "hinted", [/This is a goal/.test(m.hint) && "Works by itself until the goal is met", /start_swarm/.test(m.hint) ? "Asks for swarms" : /start_agent/.test(m.hint) && "Asks for agents"].filter(Boolean).join(". ")); h.title = m.hint; box.append(h); }
    return box;
  }
  fill(m, jobOf(chat)?.m === m); return box;
}
function fill(m, live) {  // (re)draws a reply; cheap enough to do a few times a second
  const box = m.box, old = box.querySelector("details"); box.replaceChildren(); if (m.handoff) box.append(el("p", "muted small", "The context is nearly full. The model is writing a handoff document, to go on from it…"));
  if (m.think) { const d = el("details", "thought"), t = el("div", "", m.think); d.open = live && !m.content ? (old ? old.open : true) : old && m.touched ? old.open : false; d.append(el("summary", "", live && !m.content ? "Thinking…" : "Thoughts"), t); d.querySelector("summary").onclick = () => { m.touched = true; }; box.append(d); if (live) t.scrollTop = t.scrollHeight; }
  if (m.content) { const text = markdown(m.content); for (const p of text.querySelectorAll(".drawn")) hang(m, p); for (const b of text.querySelectorAll("[data-file]")) b.onclick = () => fromSpace(b); box.append(text); }
  for (const k of m.calls || []) box.append(callBox(k, m));
  if (m.error) box.append(el("p", "error", m.error));
  const foot = el("div", "foot");
  if (live) foot.append(el("span", "", m.note || ""));
  else {
    if (m.stats) foot.append(el("span", "", m.stats));
    if (m.content && state?.omni) { const s = el("button", "", "Read aloud"); s.type = "button"; s.onclick = () => aloud(s, m.content); foot.append(s); }
    if (m.content) { const c = el("button", "", "Copy"); c.type = "button"; c.onclick = () => copy(c, m.content); foot.append(c); }
    if (Keep.elsewhere(m)) { const t = el("button", "", "Continue here"); t.type = "button"; t.onclick = () => { if (!jobOf(chat)) Keep.take(m); }; foot.append(el("span", "", "Another page is taking in this reply. It appears here when it is finished."), t); }
    else if (chat && m === chat.msgs[chat.msgs.length - 1] && !(chat.agent?.swarm && Agents.hidden(chat))) { const r = el("button", "", "Try again"); r.type = "button"; r.onclick = () => { if (jobOf(chat)) return; while (chat.msgs.length && chat.msgs[chat.msgs.length - 1].role !== "user") chat.msgs.pop(); draw(); reply(); }; foot.append(r); }
  }
  box.append(foot);
}
// One use of a tool: what was asked for, what came back, and the question when it needs the user's consent.
const TELL = { list_files: "Listed", find_files: "Looked for", grep: "Searched for", read_file: "Read", view_image: "Looked at", screenshot: "Took a picture of", list_windows: "Listed the open windows", write_file: "Wrote", edit_file: "Edited", delete_file: "Deleted", save_file: "Saved", cleanup_model: "Repaired", run: "Ran", git: "Ran git", skill: "Read the skill", start_agent: "Started the agent", message_agent: "Wrote to", agent_log: "Looked into the log of", web_search: "Searched the web for", web_fetch: "Read the page" };
function callBox(k, m) {
  if (PAINTS.includes(k.name)) return drawBox(k, m);
  if (["make_song", "speak", "edit_song", "rework_song"].includes(k.name)) return Sounds.songBox(k, m);
  if (k.name === "make_3d_model" || k.name === "cleanup_model" && (k.solid || !k.args?.file)) return Solids.box(k, m);
  if (k.name === "make_video") return Films.box(k);
  const box = el("div", "tool"), d = el("details"), a = k.args || {}, [program, tool] = k.name.includes("__") ? k.name.split(/__(.*)/s) : [], what = program ? tool : k.name === "message_agent" ? a.to : k.name === "agent_log" ? a.agent || "all agents" : k.name === "start_agent" ? a.name : a.command || a.arguments || a.path || a.file || a.pattern || a.query || a.url || a.name || a.what || a.window || (k.name === "screenshot" ? "the screen" : "");
  d.append(el("summary", "", (k.state === "failed" ? "Failed: " : k.state === "refused" ? "Not allowed: " : k.output === undefined ? "Wants: " : "") + (program ? program + ":" : TELL[k.name] || k.name) + " " + String(what).split("\n")[0].slice(0, 160)));
  const more = Object.entries(a).filter(([n, v]) => v !== what || String(v).includes("\n")).map(([n, v]) => n + ": " + (typeof v === "string" ? v : JSON.stringify(v))).join("\n\n"); if (more) d.append(el("pre", "", more)); if (k.output !== undefined) d.append(el("pre", "", k.output));
  if (k.picture) { const i = pictureNode(m, "seen", k.picture, () => [k.picture]); i.classList.add("draft"); d.append(i); }
  box.append(d);
  if (k.decide) { const r = el("div", "ask"), yes = el("button", "btn primary small", "Allow"), no = el("button", "btn small", "Don't allow"); yes.type = no.type = "button"; yes.onclick = () => k.decide(true); no.onclick = () => k.decide(false); d.open = true; r.append(el("span", "", "Allow this?"), el("code", "", k.asks), yes, no); if (k.mcp) { const all = el("button", "btn small", "Always allow this tool"); all.type = "button"; all.title = "Until this page is closed"; all.onclick = () => { trusted.add(k.name); k.decide(true); }; yes.after(all); } box.append(r); }
  return box;
}
let space = null; const trusted = new Set();  // trusted: tools of other programs that need no more questions until the page is closed
async function tools() { try { showSpace(await api("/api/tools")); } catch { showSpace(null); } }
const mcpTools = () => space?.mcp?.tools || [], webTools = () => settings.web && space?.web || [];  // the web: only if ticked, as words of the chat leave the computer then
const folderName = f => f.split(/[\\/]/).filter(Boolean).pop() || f;
function showSpace(v) {
  space = v; $("space-note").textContent = ""; $("web-box").hidden = !v?.web?.length; const on = !!v?.folder; $("ws-box").hidden = $("free-box").hidden = $("agents-box").hidden = !on; Agents.crewBox(); if (on) { $("ws-name").textContent = v.cage ? "Work with files" : "Work in " + folderName(v.folder); $("ws-box").title = v.cage ? "The model gets a folder on the server for this chat alone, and tools for documents, text and C programs. They reach nothing else there." : v.folder; }
  $("space-btn").hidden = !v || v.cage || !(v.may || on); if ($("space-btn").hidden) openSpace(false);
  $("space-about").textContent = !v ? "" : (on ? "The model can work in the marked folder while “Work in " + folderName(v.folder) + "” is ticked. " : "Choose a folder, and the model gets tools to read, change and search its files and to run commands there. ") + (v.here ? "" : v.may ? "New folders can only be chosen in a browser on the computer itself, at localhost. Here you can switch between those." : "The folder can only be changed in a browser on the computer itself, at localhost.");
  showPrograms(v); $("space-choose").hidden = !v?.here; $("space-close").hidden = !on || !v.may;
  $("space-list").replaceChildren(...(v?.may ? v.folders : on ? [v.folder] : []).map(f => {
    const row = el("div", "row"), b = el("button", "btn pick"); b.type = "button"; b.append(el("b", "", folderName(f)), el("span", "muted small", f)); b.setAttribute("aria-pressed", f === v.folder); b.disabled = !v.may; b.onclick = () => f === space.folder || changeSpace({ do: "open", folder: f }); row.append(b);
    if (v.here) { const x = el("button", "btn small", "Forget"); x.type = "button"; x.title = "Takes the folder off this list. The folder itself stays as it is."; x.setAttribute("aria-label", "Forget " + f); x.onclick = () => changeSpace({ do: "forget", folder: f }); row.append(x); } return row;
  }));
}
// The programs of mcp.json. While one is starting, the list is asked for again every second.
let mcpTimer = 0;
function showPrograms(v) {
  const m = v?.mcp; $("mcp").hidden = !m; clearTimeout(mcpTimer); if (!m) return;
  $("mcp-edit").hidden = !v.here; $("mcp-about").textContent = m.wrong ? m.wrong[0].toUpperCase() + m.wrong.slice(1) : m.servers.length ? "They run on the computer with all your rights, not in the workspace's sandbox. You are asked before each use, except for tools that " + m.file + " allows." : v.here ? "None are set up. “Edit the list” opens " + m.file + ", with Blender as an example. Save it, then open this panel again." : "None are set up. The list is the file " + m.file + " on the computer itself.";
  $("mcp-list").replaceChildren(...m.servers.map(s => {
    const row = el("label", "check"), c = el("input"); c.type = "checkbox"; c.checked = s.state === "ready" || s.state === "starting"; c.onchange = () => program({ do: c.checked ? "on" : "off", name: s.name });
    row.append(c, el("b", "", " " + s.name), el("span", "muted small", " " + (s.state === "starting" ? "starting; the first time it may have to download itself…" : s.state === "failed" ? "failed: " + s.error : s.state === "ready" ? (s.here ? s.tools.length + (s.tools.length === 1 ? " tool: " : " tools: ") + s.tools.slice(0, 6).join(", ") + (s.tools.length > 6 ? " and more" : "") : "on, but only for the computer itself") : "off"))); return row;
  }));
  if (m.servers.some(s => s.state === "starting")) mcpTimer = setTimeout(async () => { try { const n = await api("/api/tools"); if (space) { space.mcp = n.mcp; showPrograms(space); } } catch { } }, 1000);
}
async function program(what) { $("mcp-note").textContent = ""; try { const v = await api("/api/mcp", what); space.mcp = v.mcp; } catch (e) { $("mcp-note").textContent = e.message; } showPrograms(space); }
$("mcp-edit").onclick = () => program({ do: "edit" });
function openSpace(on) { $("space").hidden = !on; $("space-btn").setAttribute("aria-expanded", on); }
async function changeSpace(what) {
  const note = $("space-note"), all = on => document.querySelectorAll("#space button").forEach(b => { b.disabled = !on; }), was = space?.folder;
  if (jobs.length) { note.textContent = "Wait until the reply is finished, or stop it."; return; }
  all(false); note.textContent = what.do === "choose" ? "Choose in the window that has opened. It may be behind the browser." : ""; let said = "";
  try { const v = await api("/api/workspace", what); if (v.folder && v.folder !== was) { settings.ws = $("ws").checked = true; store.set("settings", settings); said = "The model can now work in " + folderName(v.folder) + "."; } space = v; } catch (e) { said = e.message[0].toUpperCase() + e.message.slice(1) + "."; }
  all(true); showSpace(space); note.textContent = said;
}
$("space-btn").onclick = () => { openSpace($("space").hidden); $("space-note").textContent = ""; if (!$("space").hidden && !jobs.length) tools(); };
$("space-choose").onclick = () => changeSpace({ do: "choose" }); $("space-close").onclick = () => changeSpace({ do: "close" });
$("web").checked = !!settings.web; $("web").onchange = () => { settings.web = $("web").checked; store.set("settings", settings); };
$("ws").checked = !!settings.ws; $("ws").onchange = () => { settings.ws = $("ws").checked; store.set("settings", settings); };
// "Run without asking" is deliberately not remembered: it holds until the page is closed.
async function useTool(c, m, k, stop) {
  if (Agents.NAMES.includes(k.name)) return Agents.use(c, m, k, stop);
  if (PAINTS.includes(k.name)) return draw1(c, m, k, stop);
  if (k.name === "make_song" || k.name === "speak") return Sounds.sing(c, m, k, stop);
  if (k.name === "edit_song") return Sounds.change(c, m, k);
  if (k.name === "rework_song") return Sounds.remake(c, m, k, stop);
  if (k.name === "make_3d_model") return Solids.sculpt(c, m, k, stop);
  if (k.name === "make_video") return Films.direct(c, m, k, stop);
  if (k.name === "cleanup_model") return Solids.tidy(c, m, k, stop);
  if (k.name === "save_file") return saveFile(c, m, k, stop);
  const folder = space?.folder, call = approved => api("/api/tools/call", { name: k.name, arguments: k.args, approved, folder, chat: home(c) }, stop.signal), redraw = () => { if (c === chat) fill(m); };
  // An agent never sees the user's own screen: nobody asked it to, and its question would hold up its whole team.
  let r = c.agent && (k.name === "list_windows" || k.name === "screenshot" && !k.args?.command) ? { ok: false, refused: true, output: "Agents cannot look at the user's screen or windows. To look at a program that you wrote, give command, which opens its window and takes the picture. Everything else you can do without a picture." } : Agents.guard(c, k) ? { ok: false, refused: true, output: Agents.guard(c, k) } : await call(k.name.includes("__") ? trusted.has(k.name) : $("free").checked && k.name !== "list_windows" && (k.name !== "screenshot" || !!k.args?.command));  // the user's own windows are never shown without asking
  if (r.ask) {
    const yes = await new Promise((ok, no) => { k.asks = r.ask; k.mcp = r.mcp; k.decide = ok; stop.asks = true; list(); redraw(); if (c === chat) $("scroll").scrollTop = $("scroll").scrollHeight; else toast(`“${c.title}” asks for your permission.`); stop.signal.addEventListener("abort", () => no(new DOMException("", "AbortError")), { once: true }); }).finally(() => { delete k.decide; delete k.asks; delete k.mcp; delete stop.asks; list(); });
    redraw(); r = yes ? await call(true) : { ok: false, refused: true, output: "The user did not allow this. Do not try it again in another way; ask them or go on without it." };
  }
  if (r.ok) Agents.touched(c, k);
  let seen = null; if (r.ok && r.image) { const v = await opened(c, r, stop.model); k.picture = v.picture; r.output = v.said; seen = v.picture.id; }
  k.output = r.output; k.state = r.refused ? "refused" : r.ok ? "done" : "failed"; c.msgs.push({ role: "tool", id: k.id, content: r.output, ...(seen ? { picture: seen } : {}) }); redraw(); if (chats.includes(c)) save();
}
// A picture file from the workspace becomes a picture of the chat, with a number: the model sees it, and the tools for pictures and 3D models can take it.
async function opened(c, r, model) {
  const png = unpacked(r.image), b = await createImageBitmap(png), { width: w, height: h } = b; b.close();
  const n = Math.max(0, ...inChat(c).map(p => p.n)) + 1, id = Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 8); await Art.put(id, { png, seen: await picture(png) });
  return { picture: { n, id, w, h, prompt: r.name, facts: w + " x " + h, name: r.name.split("/").pop().replace(/\.\w+$/, "") + ".png" }, said: r.output + (sees(model) ? " It is attached." : " This model cannot see pictures.") + ` It is picture ${n} of this chat` + (canDraw() || canSculpt() ? ", also for the tools that take a picture" : "") + `. To show it to the user, write ![short description](picture:${n}).` };
}
async function copy(b, text) { try { await navigator.clipboard.writeText(text); b.textContent = "Copied"; } catch { b.textContent = "Could not copy"; } setTimeout(() => { b.textContent = "Copy"; }, 1500); }
$("log").onclick = e => { const b = e.target.closest("[data-copy]"); if (b) copy(b, b.closest(".code").querySelector("pre").textContent); };
function meter() { const u = [...chat.msgs].reverse().find(m => m.used); $("meter").textContent = u && state ? num(u.used) + " of " + num(state.models?.find(m => m.id === wanted())?.context || state.context) + " tokens used" : ""; }

// ---------------------------------------------------------------- pictures in a chat
// The model asks for a picture, looks at it, and shows it by writing ![what it shows](picture:1) where it belongs. The pictures are kept in this browser's
// database, because the store for the chats is too small for them; a chat holds only their numbers. The server keeps them too, if it keeps the chats.
const Art = {
  known: new Map(), base: null,
  open() { return this.base ||= new Promise(ok => { try { const r = indexedDB.open("b4a", 1); r.onupgradeneeded = () => r.result.createObjectStore("pictures"); r.onsuccess = () => ok(r.result); r.onerror = r.onblocked = () => ok(null); } catch { ok(null); } }); },
  async use(way, f) { const d = await this.open(); if (!d) return; return new Promise(ok => { try { const t = d.transaction("pictures", way), r = f(t.objectStore("pictures")); t.oncomplete = () => ok(r.result); t.onerror = t.onabort = () => ok(); } catch { ok(); } }); },
  async put(id, v) { this.known.set(id, { ...v, src: URL.createObjectURL(v.png) }); await this.use("readwrite", s => s.put(v, id)); },  // png: the picture. seen: the smaller copy the model looks at, always the same bytes
  async get(id) { if (!this.known.has(id)) { const v = await this.use("readonly", s => s.get(id)) || await Keep.media(id); if (!v) return null; if (!this.known.has(id)) this.known.set(id, { ...v, src: URL.createObjectURL(v.png) }); } return this.known.get(id); },
  async views(c) { const out = new Map(); if (sees()) for (const x of c.msgs) if (x.picture) { const v = await this.get(x.picture); if (v?.seen) out.set(x.picture, v.seen); } return out; },
  async clean() {  // what no chat has any more. A day is left to other open pages, which may not have saved theirs yet
    const used = Keep.used(); if (!used) return; const all = await this.use("readonly", s => s.getAllKeys()) || [], old = all.filter(id => !used.has(id) && parseInt(id.split("-")[0], 36) < Date.now() - 864e5); if (old.length) await this.use("readwrite", s => { let r; for (const id of old) r = s.delete(id); return r; });
  },
};
const SHAPES = { square: 1, landscape: 4 / 3, portrait: 3 / 4, wide: 16 / 9, tall: 9 / 16, sheet: 2.8 };
// How MOSS-Image wants to be told what to paint. Polish uses it too.
const PAINTS_FROM = `one or two paragraphs of plain, concrete prose that keep everything the user named and add what is open. Say the medium first (photograph, watercolour, 3D render), then subject and action, setting, framing, light, materials, colours, mood. Put words that must be readable in the picture in "quotes", exactly. No lists of tags, no "masterpiece", nothing the picture should not contain.`;
// The same for Anima, which learned from tagged illustrations.
const ANIMA_FROM = `"masterpiece, best quality, score_7, safe, " first, then short lower-case tags divided by commas: who or what and how many (1girl, 2boys, no humans), looks, clothes, pose, expression, setting, light, framing. Then one to three plain sentences that say how it all belongs together. Keep everything the user named and add what is open. It paints illustrations, anime and art, not photographs, and can write only a word or two.`;
const paintsFrom = () => paint?.family === "anima" ? ANIMA_FROM : PAINTS_FROM;
const DRAW = { type: "function", function: { name: "make_picture", description: `Makes a picture with the image model on this computer. Use it when the user asks for a picture, or when showing something explains it better than words. Not for charts or exact diagrams.
Write the prompt yourself, in English, even if the user's wish is short ("make pretty beach"): ${PAINTS_FROM}
You get the picture back to look at, and the user does not see it yet. If it is right, show it: write ![short description](picture:NUMBER) on a line of its own in your reply. If something that matters is wrong, make a new one with a better prompt.`,
  parameters: { type: "object", properties: {
    prompt: { type: "string", description: "The complete description of the picture" },
    shape: { type: "string", enum: Object.keys(SHAPES), description: "Default: square. sheet: very wide, for four views of one thing in a row" },
    detail: { type: "string", enum: ["normal", "high"], description: "Default: normal, about one megapixel. high: two megapixels, about three times slower. Use high for sheets with people, or when the user wants a large or very detailed picture" },
    seed: { type: "integer", description: "A number. The same seed with a slightly changed prompt gives a similar picture. Default: random" },
    elements: { type: "array", description: "Only when places matter, as in posters or several texts: the parts of the picture and where they go. The prompt still describes the whole.", items: { type: "object", properties: {
      kind: { type: "string", enum: ["object", "character", "text"], description: "character: people, animals and figures. text: writing" }, caption: { type: "string", description: "What this part looks like" }, colors: { type: "array", items: { type: "string" }, description: "Only when colours matter: its main ones, such as #3a7d44" }, text: { type: "string", description: "The exact words, if this part is text" },
      box: { type: "array", items: { type: "number" }, description: "[left, top, right, bottom] from 0 to 1000" } }, required: ["caption", "box"] } } }, required: ["prompt"] } } };
const EDIT = { type: "function", function: { name: "edit_picture", description: `Changes a picture: one you made, or one the user attached. Use it to put a detail right, or when the user wants something different in a picture that is otherwise good. You can go on in steps: every result is a new picture with its own number.
To change a part, look where it is and give its place in areas. Only these boxes are painted anew; everything outside stays exactly as it is. Make them a little larger than the thing, with its shadow. Without areas the whole picture is painted anew over the old one, and amount says how far it may move away.
The prompt describes the whole picture as it should look afterwards, not the change, in the same way as for make_picture, and says most about what belongs in the areas. You get the result back to look at, and show it the same way.`,
  parameters: { type: "object", properties: {
    picture: { type: "string", description: 'The number of a picture made in this chat, such as "2", or "user 1" for the first picture the user attached, "user 2" for the second' },
    prompt: { type: "string", description: "The complete description of the picture after the change" },
    areas: { type: "array", items: { type: "array", items: { type: "number" } }, description: "What to paint anew: boxes [left, top, right, bottom] from 0 to 1000" },
    amount: { type: "number", description: "From 0.1 to 1. Without areas: 0.4 retouches, 0.7 (default) keeps the composition, 0.9 keeps little. With areas the default is 1: something new; lower keeps some of what was there" },
    seed: { type: "integer", description: "A number. Default: random" } }, required: ["picture", "prompt"] } } };
const ENHANCE = { type: "function", function: { name: "enhance_picture", description: `Makes a finished picture larger, with fine detail that belongs there: one you made, or one the user attached. 1024 x 1024 becomes 4096 x 4096. It changes nothing in the picture and takes half a minute or more, so use it only when the user asks for a large, sharp, detailed or high-resolution picture, or to clean up a poor one, and only on the final version. Best for realistic pictures. You show the result the same way as others.`,
  parameters: { type: "object", properties: {
    picture: { type: "string", description: 'The number of a picture made in this chat, such as "2", or "user 1" for the first picture the user attached' },
    scale: { type: "number", enum: [1, 2, 4], description: "How many times as large. 1 only cleans the picture. Default: 4" } }, required: ["picture"] } } };
// The tools for making and changing pictures, with the image models and LoRAs there are. Those chosen on the Pictures tab stay the usual ones.
const Choice = {
  loras: () => (paint?.loras || []).filter(n => ![paint.fast?.lora, paint.fast4?.lora, paint.mask?.lora].includes(n)),
  tool(t) {
    const models = (paint?.models || []).map(plainName), loras = this.loras().map(plainName), more = {}, edits = t === EDIT, again = edits ? " Or if the picture to change was made with it at the user's wish." : "", names = l => l.length <= 100 ? { enum: l } : {};
    if (models.length > 1) more.model = { type: "string", ...names(models), description: "The image model. Only if the user names one or asks for another one." + again + " Otherwise leave it out: then the one the user has set is used" };
    if (models.length > 1 && paint.blends) { more.model2 = { type: "string", ...names(models), description: "A second image model to blend into the first, which mixes their styles. Only if the user asks for a blend and names it." + again }; more.share = { type: "number", description: "With model2: how much of the blend is the second model, in percent. Default: 50" }; }
    if (loras.length) more.loras = { type: "array", description: "LoRAs, which add a style or a subject. Only if the user names one, asks for one, or wants none: then give an empty list, []." + again + " Otherwise leave this out: then those the user has set are used. What you give replaces them", items: { type: "object", properties: { name: { type: "string", ...names(loras) }, strength: { type: "number", description: "Default: 1. Weaker: 0.5" } }, required: ["name"] } };
    const { elements, ...plain } = t.function.parameters.properties, anima = paint?.family === "anima";  // places are MOSS-Image's own form
    return { ...t, function: { ...t.function, description: t.function.description.replace(PAINTS_FROM, paintsFrom()), parameters: { ...t.function.parameters, properties: { ...plain, ...(elements && !anima ? { elements } : {}), ...more } } } };
  },
  find(all, name, what) {  // the file a model means: its name, or the only one that contains what it wrote
    const plain = s => plainName(String(s ?? "")).toLowerCase().replace(/[\s_-]+/g, " ").trim(), want = plain(name), hit = all.filter(n => plain(n) === want), near = want ? all.filter(n => plain(n).includes(want)) : [];
    if (hit.length) return hit[0]; if (near.length === 1) return near[0];
    throw new Error(`there is ${near.length ? "more than one" : "no"} ${what} "${name}". There ${all.length === 1 ? "is" : "are"}: ${(near.length ? near : all).slice(0, 100).map(plainName).join(", ") || "none"}.`);
  },
  read(a) {  // what a call chooses, as a part of the request
    const out = {}; let l = a.loras; if (typeof l === "string") try { l = JSON.parse(l || "null"); } catch { l = l.split(","); }
    if (a.model != null && a.model !== "") out.checkpoint = this.find(paint.models, a.model, "image model"); if (out.checkpoint) out.checkpoint2 = out.checkpoint2_share = undefined;  // a model named alone comes without the blend set on the Pictures tab
    if (a.model2 != null && a.model2 !== "") { const n = Number(a.share ?? 50), s = n > 0 && n < 1 ? n : n / 100; out.checkpoint2 = this.find(paint.models, a.model2, "image model"); out.checkpoint2_share = Number.isFinite(s) ? Math.min(1, Math.max(0, s)) : 0.5; }
    if (l != null) out.loras = (Array.isArray(l) ? l : [l]).slice(0, 16).map(x => { const o = x && typeof x === "object" ? x : { name: x }, k = Number(o.strength ?? 1); return { name: this.find(this.loras(), o.name, "LoRA"), strength: Number.isFinite(k) ? Math.min(4, Math.max(-4, k)) : 1 }; });
    return out;
  } };
const VIEWS = { type: "function", function: { name: "make_view_sheet", description: `Paints the reference sheet for a 3D model: the same object from the front, from the side facing right, from behind and from the side facing left. The computer lays the sheet out, paints every side as a large picture of its own and puts them together in the right order, so describe only the object. Takes one to two minutes. Use it before make_3d_model, and whenever the user wants several matching views of one thing.
You get the sheet back to look at. Check that the four views match, are complete, and that the two side views face opposite ways. Then give its number to make_3d_model as picture. If something is wrong, call this again with another seed or a clearer description.`,
  parameters: { type: "object", properties: {
    object: { type: "string", description: "The object alone, in English and in full detail, since only what is visible becomes part of the model: form, parts, materials, colours, and what its sides and back look like. For people also age, build, face, hair and clothes. No words about views, layout, background or light. Call windows and other glass dark and opaque: clear glass becomes a hole. Avoid thin wires, loose hair and smoke" },
    width: { type: "number", description: "How wide the object is, seen from the front, with everything that sticks out. Any unit, the same for all three numbers. The views get exactly these proportions, so estimate well. A standing person with the arms down: width 60, depth 35, height 170; with a backpack, depth 50. A car: width 170, depth 400, height 145" },
    depth: { type: "number", description: "How deep it is, from its front to its back: how wide the side views are" },
    height: { type: "number", description: "How high it is" },
    style: { type: "string", description: 'Default: "clean studio 3D render". For example "studio photograph" for a real-looking person' },
    detail: { type: "string", enum: ["normal", "high"], description: "Default: normal, already as sharp as the 3D engine can see. high: larger still, two to three times slower, for a sheet the user wants to keep as a picture" },
    seed: { type: "integer", description: "A number. Default: random" } }, required: ["object", "width", "depth", "height"] } } };
const PAINTS = ["make_view_sheet", "make_picture", "edit_picture", "enhance_picture"], isBox = b => Array.isArray(b) && b.length === 4 && b.every(n => Number.isFinite(Number(n)));
async function original(c, which) {  // the picture an edit starts from, as a data URL
  const s = String(which ?? ""), n = Number(s.match(/\d+/)?.[0]); if (/user|attach/i.test(s)) return c.msgs.flatMap(m => m.role === "user" && m.images || [])[(n || 1) - 1];
  const p = inChat(c).find(x => x.n === n), v = p && await Art.get(p.id); return v && "data:image/png;base64," + await base64(v.png);
}
const canDraw = () => settings.draw !== false && !!state && !state.relay && !!state.models?.some(m => m.makes ?? m.paints), canEnlarge = () => canDraw() && !!state.models.some(m => m.enlarges);
$("draw").checked = settings.draw !== false; $("draw").onchange = () => { settings.draw = $("draw").checked; store.set("settings", settings); };
const canSing = () => settings.sing !== false && !!state && !state.relay && !!state.models?.some(m => m.composes);
const canSpeak = () => settings.speak !== false && !!state && !state.relay && !!state.models?.some(m => m.speaks?.length);
$("speak").checked = settings.speak !== false; $("speak").onchange = () => { settings.speak = $("speak").checked; store.set("settings", settings); };
const canSculpt = () => settings.sculpt !== false && !!state && !state.relay && !!state.models?.some(m => m.models3d);
const canFilm = () => settings.film !== false && !!state && !state.relay && !!state.models?.some(m => m.films);
$("shoot").checked = settings.film !== false; $("shoot").onchange = () => { settings.film = $("shoot").checked; store.set("settings", settings); };
$("sculpt").checked = settings.sculpt !== false; $("sculpt").onchange = () => { settings.sculpt = $("sculpt").checked; store.set("settings", settings); };
$("sing").checked = settings.sing !== false; $("sing").onchange = () => { settings.sing = $("sing").checked; store.set("settings", settings); };
const inChat = c => c.msgs.flatMap(m => m.calls || []).map(k => k.picture).filter(Boolean), REF = /!?\[[^\]]*\]\(<?picture[:/_ -]?(\d+)[^)]*\)/g;
const homeOf = m => chat?.msgs.includes(m) ? chat : chats.find(c => c.msgs.includes(m)) || chat;
const asShot = (p, src) => ({ ...p, src });
function sizeFor(shape, high) {  // as many pixels as the size chosen on the Pictures tab, or as many as the image model can make. A sheet of those is less wide: its views become higher
  const [a, b] = ($("p-size").value || paint.size).split("x").map(Number); if (high && paint.most > a * b) { const k = shape === "sheet" ? 1.94 : SHAPES[shape] || 1, s = v => Math.min(2048, Math.max(256, Math.round(v / 64) * 64)); let w = s(Math.sqrt(paint.most * k)), h = s(Math.sqrt(paint.most / k)); while (w * h > paint.most) { if (w >= h) w -= 64; else h -= 64; } return [w, h]; }
  const k = SHAPES[shape] || 1, round = x => Math.max(256, Math.round(x / 64) * 64); let w = round(Math.sqrt(a * b * k)), h = round(Math.sqrt(a * b / k)); while (w * h > a * b * 1.03) { if (w >= h) w -= 64; else h -= 64; } return [w, h];
}
function placed(elements) {  // a chat model's places as the server takes them: what is not quite right is left out, not refused
  return elements.map(x => ({ kind: x.text ? "text" : x.kind === "character" ? "character" : "object", caption: String(x.caption || x.text), ...(x.text ? { text: String(x.text) } : {}), ...(Array.isArray(x.colors) ? { colors: x.colors.filter(c => /^#[0-9a-f]{6}$/i.test(c)).slice(0, 8) } : {}), box: x.box.map(Number) }));
}
async function draw1(c, m, k, stop) {
  const a = k.args || {}, redraw = () => { if (c === chat) fill(m, true); }, end = (state, text, picture) => { delete k.note; k.state = state; k.output = text; c.msgs.push({ role: "tool", id: k.id, content: text, ...(picture ? { picture } : {}) }); if (c === chat) fill(m); if (chats.includes(c)) save(); };
  const now = c.msgs.findLastIndex(x => x.role === "user"), tries = c.msgs.slice(now + 1).filter(x => x.picture).length; let list = a.elements;
  try { if (typeof list === "string") list = JSON.parse(list || "[]"); } catch { list = null; }
  const sheet = k.name === "make_view_sheet"; if (sheet) { a.prompt = a.object ?? a.prompt; list = null; }
  const larger = k.name === "enhance_picture", source = larger && await original(c, a.picture), old = larger && !/user|attach/i.test(a.picture) && inChat(c).find(p => p.n === Number(String(a.picture).match(/\d+/)?.[0]));
  if (larger && !source) return end("failed", `Error: there is no picture "${a.picture}". Pictures made in this chat: ${inChat(c).map(p => p.n).join(", ") || "none"}.`);
  if (!larger && (typeof a.prompt !== "string" || !a.prompt.trim())) return end("failed", sheet ? "Error: object is missing. Describe the object." : "Error: the prompt is missing. Describe the picture.");
  const edits = k.name === "edit_picture"; let areas = a.areas, amount = Number(a.amount) || 0, base = null;
  if (edits) {
    try { if (typeof areas === "string") areas = JSON.parse(areas || "null"); } catch { areas = 0; } if (isBox(areas)) areas = [areas]; if (Array.isArray(areas) && !areas.length) areas = null;
    if (areas != null && !(Array.isArray(areas) && areas.length <= 40 && areas.every(isBox))) return end("failed", "Error: areas is a list of boxes, each [left, top, right, bottom] from 0 to 1000.");
    if (areas) { const unit = areas.every(b => b.every(n => Number(n) <= 1)) ? 1000 : 1; areas = areas.map(b => b.map(n => Math.min(1000, Math.max(0, Number(n) * unit)))); }
    if (amount > 1) amount /= 100; base = await original(c, a.picture); if (!base) return end("failed", `Error: there is no picture "${a.picture}". Pictures made in this chat: ${inChat(c).map(p => p.n).join(", ") || "none"}. Pictures from the user: ${c.msgs.flatMap(m => m.role === "user" && m.images || []).map((_, i) => "user " + (i + 1)).join(", ") || "none"}.`);
  }
  if (list && !(Array.isArray(list) && list.length <= 40 && list.every(x => x && (x.caption || x.text) && Array.isArray(x.box) && x.box.length === 4 && x.box.every(n => Number.isFinite(Number(n)))))) return end("failed", "Error: each element needs a caption and a box of four numbers, [left, top, right, bottom] from 0 to 1000.");
  if (tries >= 8) return end("failed", "Error: eight pictures were made for this message already. Show the best one, or ask the user how to go on.");
  const began = performance.now(); let words = "waiting for its turn", timer = 0;
  try {
    if (!paint) await painting(); if (!paint) throw new Error("The image model is not available.");
    const [w, h] = sizeFor(a.shape, a.detail === "high"), prompt = larger ? (old?.prompt || "An attached picture") : a.prompt.trim(), body = larger ? { image: source, scale: [1, 2, 4].includes(Number(a.scale)) ? Number(a.scale) : 4, stream: true } : edits ? { ...order(prompt), size: undefined, image: base, ...(areas ? { areas } : {}), strength: Math.min(1, Math.max(0.05, amount || (areas ? 1 : 0.7))) } : { ...order(prompt), ...(list?.length && paint.family !== "anima" ? { elements: placed(list) } : {}), size: w + "x" + h }; if (sheet) Object.assign(body, { object: prompt, ...(["width", "depth", "height"].every(x => Number(a[x]) > 0) ? { width: Number(a.width), depth: Number(a.depth), height: Number(a.height) } : {}), ...(typeof a.style === "string" && a.style.trim() ? { style: a.style.slice(0, 200) } : {}), detail: a.detail === "high" ? "high" : "normal" }); if (!larger) Object.assign(body, Choice.read(a)); if (Number.isInteger(a.seed) && a.seed >= 0) body.seed = a.seed % 4294967296;
    const tick = () => { k.note = (state?.state === "loading" ? "loading the model" : words) + ", " + secs((performance.now() - began) / 1000); redraw(); }; timer = setInterval(tick, 500); tick();
    let got = null; await paintNow(body, stop.signal, v => { words = sheet ? (v.stage === "draft" ? "laying out the sheet" : `painting the ${{ front: "front", right: "right side", back: "back", left: "left side" }[v.stage]}`) + `, ${Math.round(v.step / v.steps * 100)}%` : larger ? `${v.step}%` : `step ${v.step} of ${v.steps}`; }, v => { got = pictured(v, body, prompt); if (sheet) got.sides = v.sides, got.matched = v.matched; }, sheet ? "views" : larger ? "upscale" : "generations"); if (!got) throw new Error("No picture came back.");
    const n = Math.max(0, ...inChat(c).map(p => p.n)) + 1, id = Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 8), { blob, src, ...rest } = got; URL.revokeObjectURL(src); await Art.put(id, { png: blob, seen: await picture(blob) }); k.picture = { ...rest, n, id };
    end("done", `Picture ${n} is ready: ${got.w} x ${got.h}, seed ${got.seed}${edits || larger ? ", made from picture " + a.picture : ""}. The user has not seen it. ` + (sheet ? "Its views in order: front, side, back, other side. " + (got.matched ? "" : "The views were painted one by one, so clothes or pose may differ between them: check that. ") : "") + (sees(stop.model) ? "It is attached: compare it with what was asked for (subject, numbers of things, words, hands and faces). If it is right, " : "You cannot see pictures, so trust it, and ") + `show it by writing ![short description](picture:${n}) on a line of its own in your reply.` + (sees(stop.model) ? (sheet ? " If something that matters is wrong, make the sheet again with another seed or a clearer description. For a 3D model, go on with make_3d_model." : " If something that matters is wrong, put it right with edit_picture, or make a new one with a better prompt.") : ""), id);
  } catch (e) { if (e.name === "AbortError") throw e; end("failed", "Error: no picture was made. " + (e instanceof TypeError ? "The server cannot be reached." : e.message)); }
  finally { clearInterval(timer); delete k.note; }
}
// Pictures and songs live in this browser, so the page itself gives them out: into the workspace if the model works in one, otherwise as a download.
const SAVE = (work, draws, sings, solid, films) => ({ type: "function", function: { name: "save_file", description: `Saves ${[draws && "a picture", sings && "a song or speech", solid && "a 3D model", films && "a video"].filter(Boolean).join(" or ")} made in this chat as a file, ` + (work ? "in the workspace, where the other tools can then use it." : "as a download on the user's device.") + " Use it when the user wants the file" + (work ? ", or when the work needs it, such as a picture for a web page." : ", not for every result: they can also download it themselves.") + (solid ? Solids.saves : ""),
  parameters: { type: "object", properties: {
    what: { type: "string", description: "What to save, with its number: " + [draws && '"picture 2"', sings && '"song 1" or "speech 1"', solid && '"model 1"', films && '"video 1"'].filter(Boolean).join(" or ") + (draws ? '. "user 1" is the first picture the user attached' : "") },
    path: { type: "string", description: (work ? "Path inside the workspace, for example images/beach.png" : "File name, for example beach.png") + "." + (draws ? " Pictures: .png (exact), .jpg or .webp (smaller)." : "") + (sings ? " Songs and speech: leave the ending out, the right one is added." : "") + (solid ? " 3D models: .glb (whole, with all maps inside; best), .stl (only the shape, for printing) or .zip (OBJ with its maps); maps: .png." : "") + (films ? " Videos: .mp4." : "") }, ...(solid ? Solids.FIELDS : {}) }, required: ["what", "path"] } } });
const unpacked = url => new Blob([Uint8Array.from(atob(url.slice(url.indexOf(",") + 1)), x => x.charCodeAt(0))], { type: /^data:([^;,]+)/.exec(url)?.[1] });  // fetch() may not read data URLs here
function download(blob, path) { const name = path.split("/").pop().replace(/[<>:"|?*\x00-\x1f]/g, "_"), l = el("a"), url = URL.createObjectURL(blob); l.href = url; l.download = name; document.body.append(l); l.click(); l.remove(); setTimeout(() => URL.revokeObjectURL(url), 60000); return name; }
const home = c => c.agent?.of || c.id;  // through the tunnel each chat has a folder of its own on the server, which its agents share
async function fromSpace(b) {  // [..](file:src/game.html) in a reply downloads that file of the workspace
  let path = b.dataset.file; try { path = decodeURIComponent(path); } catch { /* a percent sign of its own */ } b.disabled = true;
  try { const r = await fetch("/api/tools/file", { method: "POST", headers: headers(), body: JSON.stringify({ path, chat: home(chat) }) }); if (!r.ok) throw new Error((await r.json()).error?.message || "HTTP " + r.status); download(await r.blob(), path); }
  catch (e) { notice(path + " could not be downloaded: " + e.message); } finally { b.disabled = false; }
}
async function saveFile(c, m, k, stop) {
  const a = k.args || {}, end = (state, text) => { k.state = state; k.output = text; c.msgs.push({ role: "tool", id: k.id, content: text }); if (c === chat) fill(m); if (chats.includes(c)) save(); };
  const calls = c.msgs.flatMap(x => x.calls || []), pictures = inChat(c), songs = calls.map(x => x.song).filter(Boolean), what = String(a.what ?? ""), n = Number(what.match(/\d+/)?.[0]), given = /user|attach/i.test(what), sung = !given && (/song|music|speech|voice/i.test(what) || !pictures.length), it = given ? await original(c, what) : (sung ? songs : pictures).find(x => x.n === n);
  const film = !given && (/video|film|clip/i.test(what) || !it && !pictures.length && !songs.length && !Solids.made(c).length && Films.made(c).length);
  if (film || /model|3d/i.test(what) || !it && !pictures.length && !songs.length && Solids.made(c).length) {
    try {
      k.note = "getting it ready"; const v = await (film ? Films : Solids).export(c, a, stop.signal); let said;
      if (settings.ws && space?.folder) { const r = await api("/api/tools/call", { name: "save_file", arguments: { path: v.path, data: await base64(v.blob) }, folder: space.folder, chat: home(c) }, stop.signal); if (!r.ok) return end("failed", r.output); said = r.output; }
      else said = "The user's browser was told to download it as " + download(v.blob, v.path) + ".";
      return end("done", said + " " + v.says);
    } catch (e) { if (e.name === "AbortError") throw e; return end("failed", "Error: it was not saved: " + (e instanceof TypeError ? "the server cannot be reached." : e.message)); } finally { delete k.note; }
  }
  if (!it) return end("failed", `Error: there is no "${what}". Made in this chat: ${[...pictures.map(p => "picture " + p.n), ...songs.map(s => "song " + s.n)].join(", ") || "nothing yet"}.`);
  try {
    const v = given ? { png: unpacked(it) } : await Art.get(it.id); if (!v) throw new Error("it is no longer in this browser.");
    const own = sung ? it.kind : given ? "jpg" : "png", kinds = sung ? { [own]: 0 } : { png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg", webp: "image/webp" }, asked = String(a.path || "").trim().replace(/\\/g, "/"); let path = asked && !asked.endsWith("/") ? asked : asked + (sung ? "song-" : given ? "attached-" : "picture-") + (n || 1), blob = v.png;
    let ending = /\.(png|jpe?g|webp|gif|bmp|tiff?|svg|avif|heic|pdf|mp3|wav|flac|ogg|m4a|aac|opus)$/i.exec(path)?.[1].toLowerCase(); if (!ending) path += "." + (ending = own); else if (!(ending in kinds)) throw new Error(`this can be saved as ${Object.keys(kinds).map(x => "." + x).join(", ")}, not as .${ending}.`);
    if (kinds[ending] && kinds[ending] !== blob.type) {
      const b = await createImageBitmap(blob), s = el("canvas"); s.width = b.width; s.height = b.height; s.getContext("2d").drawImage(b, 0, 0); b.close();
      blob = await new Promise(ok => s.toBlob(ok, kinds[ending], 0.95)); if (blob?.type !== kinds[ending]) throw new Error(`this browser cannot make .${ending} files. Use .png.`);
    }
    if (settings.ws && space?.folder) { const r = await api("/api/tools/call", { name: "save_file", arguments: { path, data: await base64(blob) }, folder: space.folder, chat: home(c) }, stop.signal); return end(r.ok ? "done" : "failed", r.output); }
    const name = download(blob, path);
    end("done", `The user's browser was told to download it as ${name}. It goes to their usual folder for downloads; the browser may ask them first.`);
  } catch (e) { if (e.name === "AbortError") throw e; end("failed", "Error: it was not saved: " + (e instanceof TypeError ? "the server cannot be reached." : e.message)); }
}
const hung = new WeakMap();  // the elements of the pictures in a message: made once, so that they do not flicker while the text grows
function pictureNode(m, key, p, list) {
  let all = hung.get(m); if (!all) hung.set(m, all = new Map()); if (all.has(key)) return all.get(key);
  const b = Gallery.thumb(asShot(p), async me => { const them = await Promise.all(list().map(async q => { const v = await Art.get(q.id); return v && asShot(q, v.src); })), there = them.filter(Boolean), at = there.findIndex(q => q.id === p.id); if (at >= 0) Gallery.view(there, at, me); });
  Art.get(p.id).then(v => { if (v) b.firstChild.src = v.src; else b.replaceWith(el("span", "muted small", "(This picture is no longer in this browser: " + p.prompt.slice(0, 120) + ")")); }); all.set(key, b); return b;
}
function posted(c) { const all = new Map(inChat(c).map(p => [p.n, p])), out = []; for (const m of c.msgs) if (m.role === "assistant") for (const r of (m.content || "").matchAll(REF)) { const p = all.get(Number(r[1])); if (p && !out.includes(p)) out.push(p); } return out; }
function hang(m, place) {  // ![..](picture:1) in a reply becomes the picture
  const c = homeOf(m), p = c && inChat(c).find(x => x.n === Number(place.dataset.picture)); if (!p) return; const says = place.textContent; place.replaceChildren(pictureNode(m, "text" + p.n, p, () => posted(c))); if (says) place.append(el("span", "muted small", says)); place.firstChild.style.maxWidth = `min(100%, ${Math.round(520 * Math.sqrt(p.w / p.h))}px)`;
}
function drawBox(k, m) {
  const box = el("div", "tool"), d = el("details"), a = k.args || {}, p = k.picture, c = homeOf(m), off = p && c && !jobOf(c) && !posted(c).includes(p); d.open = !!k.open; d.ontoggle = () => { if (d.isConnected) k.open = d.open; };
  d.append(el("summary", "", p ? (["edit_picture", "enhance_picture"].includes(k.name) ? `Made picture ${p.n} from picture ${a.picture}` : `Made picture ${p.n}`) + (off ? ", not shown in the reply" : "") : k.state === "failed" ? "No picture was made" : (k.name === "edit_picture" ? "Changing a picture" : k.name === "enhance_picture" ? "Enhancing a picture" : k.name === "make_view_sheet" ? "Making a view sheet" : "Making a picture") + (k.note ? ": " + k.note : "…")), el("pre", "", String(a.prompt || p?.prompt || ""))); if (p) { const i = pictureNode(m, "draft", p, () => [p]); i.classList.add("draft"); d.append(i, el("p", "muted small", [p.facts, p.made].filter(Boolean).join(" · "))); } else if (k.output !== undefined) d.append(el("pre", "", k.output)); box.append(d); return box;
}

// ---------------------------------------------------------------- sending
function showFiles() {
  $("files").replaceChildren(...files.map(f => { const b = el("button", "btn small", f.name + "  ×"); if (f.image) { const i = el("img"); i.src = f.image; i.alt = ""; b.prepend(i); } b.type = "button"; b.setAttribute("aria-label", "Remove " + f.name); b.onclick = () => { files = files.filter(x => x !== f); showFiles(); for (const path of f.kept || []) api("/api/tools/call", { name: "delete_file", arguments: { path }, folder: space?.folder, chat: f.home }).catch(() => {}); }; return b; }));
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
const sees = id => state?.models?.find(m => m.id === (id || wanted() || state.model))?.vision;
// With “Work with files” ticked, each file also goes into the chat's folder on the server, whatever its kind. Word and PowerPoint files are read there in any case.
const keeps = () => settings.ws && !!space?.cage, INLINE = 40000;
async function give(f, keep) {
  if (f.size > 45e6) throw new Error("it is larger than 45 MB"); const at = home(chat), wait = { name: f.name + " (being sent)", pending: true }; files.push(wait); showFiles();
  try { const r = await api("/api/tools/upload", { chat: at, name: f.name || "file", data: f.size ? await base64(f) : "", keep }), kept = [r.path, r.beside].filter(Boolean);
    if (keep && !files.includes(wait)) for (const path of kept) api("/api/tools/call", { name: "delete_file", arguments: { path }, folder: space?.folder, chat: at }).catch(() => {});  // taken back meanwhile
    return files.includes(wait) && { ...r, kept, home: at };
  } finally { files = files.filter(x => x !== wait); showFiles(); }
}
const lies = (f, r) => `File ${r.path} (${f.size.toLocaleString("en")} bytes) is in the folder.`;
async function addDocument(f, keep) {  // Word and PowerPoint
  const r = await give(f, keep); if (!r) return; if (r.wrong) { notice(f.name + " could not be read: " + r.wrong + "."); if (!keep) return; }
  const t = r.text || "", part = keep && t.length > INLINE ? t.slice(0, INLINE) : t, where = keep ? lies(f, r) + (r.beside ? ` Its text is in ${r.beside}` + (part !== t ? `; this is the first part (${INLINE.toLocaleString("en")} of ${t.length.toLocaleString("en")} characters):` : ":") : " Its text could not be read.") : "File: " + f.name;
  files.push({ name: f.name, media: where + (r.text === null ? "" : "\n" + fenceFor(part) + "\n" + part + "\n" + fenceFor(part)), kept: r.kept, home: keep && r.home });
}
async function addFiles(all) {
  for (const f of [...all]) {
    const keep = keeps();
    if (space?.apps && /\.(docx|pptx)$/i.test(f.name)) { try { await addDocument(f, keep); } catch (e) { notice(f.name + " could not be read: " + e.message); } continue; }
    if (keep) {
      const seen = /^image\/(png|jpeg|webp|gif|bmp)$/.test(f.type) && sees(); let image, text, r;
      try { if (seen) image = await picture(f); } catch { /* it still goes into the folder */ }
      if (!image && !/^(image|audio|video)\//.test(f.type) && f.size <= INLINE) { text = await f.text(); if (/[\0\uFFFD]/.test(text)) text = undefined; }
      try { r = await give(f, true); } catch (e) { notice(f.name + " was not added: " + e.message); continue; } if (!r) continue;
      const media = lies(f, r) + (text ? "\n" + fenceFor(text) + "\n" + text + "\n" + fenceFor(text) : ""); files.push({ name: f.name, media, ...(image ? { images: [image] } : {}), kept: r.kept, home: r.home }); if (/^(audio|video)\//.test(f.type) && state?.omni) addMedia(f); continue;
    }
    if (/^image\/(png|jpeg|webp|gif|bmp)$/.test(f.type)) {
      if (!sees()) { notice("This model has no vision encoder set up, so it cannot read " + f.name + "."); continue; }
      try { files.push({ name: f.name || "image", image: await picture(f) }); } catch { notice(f.name + " cannot be read as an image."); } continue;
    }
    if (/^(audio|video)\//.test(f.type)) { if (state?.omni) addMedia(f); else notice("No omni model is set up, so " + f.name + " cannot be read."); continue; }
    if (f.size > 4e6) { notice(f.name + " is larger than 4 MB."); continue; }
    const text = await f.text(); if (text.includes("\0")) { notice(f.name + " is not a text file." + (space?.cage ? " Tick “Work with files” to give it to the model anyway." : "")); continue; } files.push({ name: f.name, text });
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
input.onkeydown = e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("composer").requestSubmit(); } };
$("halt").onclick = () => jobOf(chat)?.abort();
$("s-while").value = ["steer", "beside"].includes(settings.while) ? settings.while : "queue"; $("s-while").onchange = () => { settings.while = $("s-while").value; store.set("settings", settings); buttons(); };
$("composer").onsubmit = e => {
  if (chat?.agent?.swarm && Agents.hidden(chat)) return e.preventDefault();  // a swarm hears from the user through its lead
  e.preventDefault(); const busy = !!jobOf(chat);
  if (files.some(f => f.pending)) { notice("Wait until the attached files are read."); return; }
  const text = input.value.trim(); if (!text && !files.length || chat.stub) return;
  if (files.some(f => f.home && f.home !== home(chat))) { notice("The attached files are in the folder of another chat. Remove them here and add them again."); return; }
  if (!busy && Keep.elsewhere(chat.msgs.at(-1))) { notice("Another page is still taking in the last reply. Wait until it is finished, or press Continue here."); return; }
  const images = files.flatMap(f => f.image ? [f.image] : f.images || []), content = [...files.filter(f => !f.image).map(f => f.media || "File: " + f.name + "\n" + fenceFor(f.text) + "\n" + f.text + "\n" + fenceFor(f.text)), text].filter(Boolean).join("\n\n");
  const hint = Agents.hint(chat), mine = { content, ...(images.length ? { images } : {}), ...(hint ? { hint } : {}) }; if (busy) { files = []; showFiles(); input.value = ""; grow(); notice(""); if (settings.while === "beside") Beside.ask(chat, mine); else { Waiting.add(chat, { ...mine, now: settings.while === "steer" || !!chat.agent }); Agents.nudge(chat); } return; }
  if (!chats.includes(chat)) { chat.title = (text || files[0].name).slice(0, 60); chats.unshift(chat); }
  chat.at = Date.now(); files = []; showFiles(); input.value = ""; grow(); notice(""); say(mine);
};

async function reply(back, c = chat) {
  if (jobOf(c)) return; const own = Agents.modelOf(c), stop = Object.assign(new AbortController(), { chat: c, model: own && state?.models.some(m => m.id === own) ? own : wanted() }); jobs.push(stop); jobsMoved(); let last = "", same = 0, cuts = 0;
  try {
    if (!back) await myTurn(stop);
    for (let i = 0, first = true; i < 100; i++, first = false) {
      if (!(first && back) && Agents.yields(c, stop)) { atWork.delete(stop); await myTurn(stop); }
      if (!(first && back) && Compact.due(c, stop.model)) await Compact.write(c, stop);
      const m = await turn(c, stop, first ? back : null);
      if (m.handoff) { Compact.settle(c, m); if (stop.signal.aborted) break; await myTurn(stop); continue; }  // the page was loaded again while it was written
      if (!m.calls) {  // finished: what was written meanwhile comes next, after the other chats that wait
        if (m.cut && !m.error && !stop.signal.aborted && cuts++ < 3) { said(c, { content: Compact.CUT }, true); if (chats.includes(c)) save(); continue; }  // the context is full: it is compacted now, and the work goes on
        Beside.tell(c); if (m.error || stop.signal.aborted) break; const due = Waiting.take(c, true); if (!due.length) break;
        for (const x of due) said(c, x); if (chats.includes(c)) save(); list(); i = -1; same = 0;
        if (jobs.some(j => j.go)) { jobs.push(...jobs.splice(jobs.indexOf(stop), 1)); atWork.delete(stop); await myTurn(stop); } continue;
      }
      cuts = 0; await myTurn(stop);  // a reply that is taken up again is being written already, so only its tools wait
      for (const k of m.calls) {
        const now = k.name + JSON.stringify(k.args); same = now === last ? same + 1 : 0; last = now;
        if (same >= 4) { m.error = "Stopped: the model keeps making the same call."; if (c === chat) fill(m); return; }
        await useTool(c, m, k, stop);
      }
      const due = Waiting.take(c); for (const x of due) said(c, x, true); if (Beside.tell(c) + due.length && chats.includes(c)) save();
    }
  } catch (e) { if (e.name !== "AbortError") { notice(e.message); if (settings.ws) tools(); } }
  finally {  // every call needs an answer, or the next message would not make sense to the model
    for (const m of c.msgs) for (const k of m.calls || []) if (k.output === undefined) { k.output = "Stopped by the user."; k.state = "failed"; c.msgs.splice(c.msgs.indexOf(m) + 1 + m.calls.indexOf(k), 0, { role: "tool", id: k.id, content: k.output }); if (c === chat && m.box) fill(m); }
    jobs.splice(jobs.indexOf(stop), 1); atWork.delete(stop); if (chats.includes(c)) save(); if (c === chat) for (const m of c.msgs) if (m.box && m.calls?.some(k => k.picture)) fill(m);
    Agents.over(c); Goal.over(c, stop.signal.aborted); moveUp();
  }
}
// What the model is sent: the chat so far and the tools it may use. msgs: other messages than the chat's own.
async function request(c, model, msgs = c.msgs) {
  // What lies in the folder goes into the chat's first message and stays there as it was: in the system prompt, every new file would make the model read all of it again.
  const start = c.msgs[0]; if (settings.ws && space?.folder && start?.role === "user" && start.around === undefined && !c.msgs.some(x => x.role === "assistant" && (x.content || x.calls))) try { const r = await api("/api/tools/call", { name: "list_files", arguments: { depth: 1 }, folder: space.folder, chat: home(c) }); if (r.ok) start.around = `(The top of the workspace when this was written:\n${r.output.slice(0, 3000)})`; } catch { }
  msgs = Compact.view(msgs);
  const views = await Art.views(c), draws = canDraw(), sings = canSing(), speaks = canSpeak() ? await Speech.tool() : null, solid = canSculpt(), films = canFilm(), task = msgs.findLastIndex(x => x.role === "user" && !x.steer), steered = msgs.slice(task + 1).some(x => x.steer), work = settings.ws && space?.folder, system = [settings.system.trim(), work ? space.system : "", mcpTools().length ? space.mcp.system : "", work && mcpTools().length ? space.mcp.place : ""].filter(Boolean).join("\n\n");
  const messages = [...(system ? [{ role: "system", content: system }] : []), ...msgs.filter(x => !x.error || x.content || x.calls).map(x => (x.around || x.hint) && !x.beside ? { ...x, content: [x.content, x.around, x.hint].filter(Boolean).join("\n\n") } : x).map(x => x.role === "tool" ? { role: "tool", tool_call_id: x.id, content: views.has(x.picture) ? [{ type: "text", text: x.content }, { type: "image_url", image_url: { url: views.get(x.picture) } }] : x.content } : ({ role: x.role, ...(x.calls ? { reasoning_content: steered && msgs.indexOf(x) < task ? "" : x.think || "", tool_calls: x.calls.map(k => ({ id: k.id, type: "function", function: { name: k.name, arguments: JSON.stringify(k.args) } })) } : {}), content: x.beside ? Beside.words(x, Beside.over(msgs, x)) : x.images ? [...x.images.map(url => ({ type: "image_url", image_url: { url } })), ...(x.content ? [{ type: "text", text: x.content }] : [])] : x.content }))];
  const body = { model: model || wanted(), messages, stream: true, resumable: true, stream_options: { include_usage: true }, return_progress: true, chat_template_kwargs: { enable_thinking: c.agent?.swarm ? false : settings.think, ...(steered ? { preserve_thinking: true } : {}) } };  // a steering message is no new task: the thoughts so far still count
  if (settings.temp !== "") body.temperature = Number(settings.temp); if (settings.max !== "") body.max_tokens = Number(settings.max);
  if (draws && !paint) await painting();
  const mend = !state?.relay && (work || solid || Solids.made(c).length > 0), heard = Sounds.editor(c, sings || speaks); const helped = Agents.on(); if (work || draws || sings || speaks || solid || films || mend || heard || mcpTools().length || webTools().length) body.tools = [...(work ? space.tools : []), ...mcpTools(), ...webTools(), ...(helped ? Agents.tools() : []), ...(draws ? [Choice.tool(DRAW), ...(paint?.edits === false ? [] : [...(solid && paint?.sheets !== false ? [Choice.tool(VIEWS)] : []), Choice.tool(EDIT)]), ...(canEnlarge() ? [ENHANCE] : [])] : []), ...(sings ? [Sounds.tool(state.models.find(m => m.composes)?.qualities)] : []), ...(speaks ? [speaks] : []), ...(heard ? [heard] : []), ...(Sounds.remaker(c, sings) ? [Sounds.remaker(c, sings)] : []), ...(solid ? [Solids.tool(draws && paint?.edits !== false)] : []), ...(films ? [Films.tool(draws)] : []), ...(mend ? [Solids.cleanup(work && !space.cage)] : []), ...(draws || sings || speaks || solid || films ? [SAVE(work, draws, sings || speaks, solid, films)] : [])];
  return body;
}
// One reply of the model. It ends with text, or with calls of tools.
async function turn(c, stop, back, other) {  // back: a message whose reply went on without this page. other: the model is asked something else than the chat (compact.js)
  const m = back || { role: "assistant", content: "", think: "", ...(other ? { handoff: other.handoff } : {}) }, began = performance.now(), body = await request(c, stop.model, other?.msgs), room = other ? 0 : Compact.left(c.msgs, stop.model), capped = room > 0 && !(body.max_tokens <= room); let dirty = true, timer = 0; if (capped) body.max_tokens = room;
  if (back) { m.content = m.think = ""; delete m.error; delete m.calls; } else { c.msgs.push(m); if (c === chat) $("log").append(message(m)); } stop.m = m; m.note = "Waiting…";
  const scroll = $("scroll"), show = () => { if (!dirty || c !== chat) return; dirty = false; const end = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 80; fill(m, true); if (end) scroll.scrollTop = scroll.scrollHeight; };
  timer = setInterval(show, 100); show(); if (c === chat) scroll.scrollTop = scroll.scrollHeight;
  try {
    let done = false, at = -1, lost = 0; const aside = () => m.rid && c !== chat && jobs.length > 3;  // a browser opens no more than six connections to a server: with many agents at work, only the reply on the screen keeps one, and the others are asked for now and then
    while (!done) {
      // A phone that slept can hold a dead connection without an error: after a while without a byte, take a new one.
      const brief = aside(), link = new AbortController(), end1 = () => link.abort(); let heard = Date.now(); stop.signal.addEventListener("abort", end1, { once: true }); if (stop.signal.aborted) end1();
      const quiet = most => { if (m.rid && Date.now() - heard > most) end1(); }, seen1 = () => { if (!document.hidden) quiet(8000); }, watch = setInterval(quiet, 2000, m.rid ? 12000 : 30000)  /* a reply taken up again gives a sign every 5 seconds */; document.addEventListener("visibilitychange", seen1);
      try {
        const r = await (m.rid ? fetch("/api/replies/" + m.rid + "?from=" + (at + 1) + (brief ? "&now=1" : ""), { headers: headers(), cache: "no-store", signal: link.signal }) : fetch("/v1/chat/completions", { method: "POST", headers: headers(), body: JSON.stringify(body), signal: link.signal }));
        if (!r.ok) { const v = await r.json().catch(() => ({})); throw new Error(r.status === 401 ? keyless() : r.status === 404 && m.rid ? "The connection was lost, and the server no longer has this reply." : v.error?.message || "HTTP " + r.status); }
        const reader = r.body.pipeThrough(new TextDecoderStream()).getReader(); let buf = "";
        while (!done) {
          if (!brief && aside()) { reader.cancel().catch(() => {}); break; }
          const x = await reader.read(); if (x.done) break; buf += x.value; lost = 0; heard = Date.now();
          for (let k; (k = buf.indexOf("\n\n")) >= 0; buf = buf.slice(k + 2)) {
            let line = buf.slice(0, k); const id = /^id: (\d+)\n/.exec(line); if (id) { at = Number(id[1]); line = line.slice(id[0].length); }
            if (!line.startsWith("data: ")) continue; if (line === "data: [DONE]") { done = true; break; }
            const v = JSON.parse(line.slice(6)); if (v.resumable) { m.rid = v.id; m.by = Keep.me(); if (chats.includes(c)) save(); }
            dirty = true; if (v.error) throw new Error(v.error.message);
            if (v.prompt_progress) { const p = v.prompt_progress; m.note = "Reading, " + num(p.processed) + " of " + num(p.total) + " tokens"; }
            if (v.loops) { m.note = "It repeated itself, so it goes on with " + v.loops + " loops…"; loopsOf = ""; }
            if (v.usage) m.used = v.usage.total_tokens;
            if (v.relay_notice) { m.note = v.relay_notice; continue; } const ch = v.choices?.[0]; if (!ch) continue; const d = ch.delta;
            for (const t of d.tool_calls || []) { let args = {}; try { args = JSON.parse(t.function.arguments || "{}"); } catch { args = { arguments: t.function.arguments }; } (m.calls ||= []).push({ id: t.id, name: t.function.name, args }); m.note = "Using tools…"; }
            if (d.reasoning_content || d.content) { m.think += d.reasoning_content || ""; m.content += d.content || ""; m.note = "Writing…"; }
            if (v.timings) { const t = v.timings; m.stats = num(t.predicted_n) + " tokens" + (t.predicted_per_second ? " at " + one(t.predicted_per_second) + " tok/s" : "") + ", first token after " + secs(t.first_token_ms / 1000) + (t.memory ? ", " + t.memory.recalled + (t.memory.recalled === 1 ? " piece" : " pieces") + " from memory" : ""); if (ch.finish_reason === "length") { m.stats += ", cut at the length limit"; if (capped) m.cut = true; } }
          }
        }
        if (done || !m.rid) break; if (brief || aside()) { lost = 0; await new Promise(ok => { const t = setTimeout(ok, 700); stop.signal.addEventListener("abort", () => { clearTimeout(t); ok(); }, { once: true }); }); continue; }
      } catch (e) { if (!m.rid || stop.signal.aborted || !(e instanceof TypeError || e.name === "NetworkError" || e.name === "AbortError")) throw e; }
      finally { clearInterval(watch); document.removeEventListener("visibilitychange", seen1); stop.signal.removeEventListener("abort", end1); }
      if ((lost ||= Date.now()) < Date.now() - 900000) break;  // 15 minutes without the server
      if (!aside() || lost < Date.now() - 10000) m.note = "The connection was lost. The reply goes on; trying to get back to it…"; dirty = true;
      await new Promise((ok, no) => { const t = setTimeout(ok, 2000); stop.signal.addEventListener("abort", () => { clearTimeout(t); no(new DOMException("", "AbortError")); }, { once: true }); });
    }
    if (!done) throw new Error("The connection to the server was lost.");
  } catch (e) {
    delete m.calls;
    if (e.name === "AbortError" && m.rid) api("/api/replies/" + m.rid + "/stop", {}).catch(() => {});
    if (e.name === "AbortError") m.stats = "Stopped after " + secs((performance.now() - began) / 1000); else m.error = e instanceof TypeError ? "Cannot reach the server. Is it still running?" : e.message;
  }
  clearInterval(timer); delete stop.m; delete m.note; delete m.rid; delete m.by; if (!m.think) delete m.think;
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
  $("tab-monitor").textContent = "Computers"; $("tab-options").hidden = $("tab-lab").hidden = true;
  if ($("tab-chat").getAttribute("aria-selected") === "true") return;
  $("monitor").hidden = $("options").hidden = true; $("machines").hidden = false; $("tab-monitor").setAttribute("aria-selected", true); $("tab-options").setAttribute("aria-selected", false); $("tab-lab").setAttribute("aria-selected", false);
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
  $("t-xc-note").textContent = on && st.experts && typeof xu === "number" ? num(xu) + " expert runs since loading: " + num(xu - st.expert_uses_ram) + " from VRAM, " + num(st.expert_uses_ram) + " from system RAM. " + num(st.experts_copied) + " experts copied in" + (st.experts_cpu >= 0 ? ", " + num(st.experts_cpu) + " run on the CPU" : "") : on && st.experts ? "Restart the server to see it" : "";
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

// With several models, the chosen one answers. The server loads it when a message needs it. With none chosen in this browser it is the loaded one, or while
// a model for pictures, songs or videos has the card, the one that talked last: a reply that had a picture made goes on with the same model.
const talks = m => !m.paints && !m.sings && !m.sculpts && !m.directs && !m.speech;
const wanted = () => state?.models.some(m => m.id === store.get("model", "") && (talks(m) || !state.models.some(talks))) ? store.get("model", "") : (state?.models.find(m => m.id === state.model && talks(m)) || state?.models.find(m => m.id === state.talk && talks(m)) || state?.models.find(talks))?.id || state?.model;
function models() {
  $("mic").hidden = !state.omni || !navigator.mediaDevices?.getUserMedia || !window.MediaRecorder;
  const box = $("model"), talk = state.models.filter(talks), all = talk.length ? talk : state.models; box.hidden = all.length < 2; if (document.activeElement === box) return;
  box.replaceChildren(...all.map(m => { const o = el("option", "", m.id + (m.state === "ready" ? " (loaded)" : "")); o.value = m.id; o.selected = m.id === wanted(); return o; }));
}
$("model").onchange = () => { store.set("model", $("model").value); $("model").blur(); poll(); };
// Models with looped layers: how often those run. Asked once for each model and again when it starts or stops, as another page can have changed it.
let loopsOf = "", loopsAsk = 0;
async function loops() {
  const id = wanted(), m = state.models?.find(x => x.id === id), key = state.relay || !m ? "" : id + "|" + m.state; if (key === loopsOf) return; loopsOf = key; const ask = ++loopsAsk; if (!key) { $("loops-box").hidden = true; return; }
  let o = null; try { o = await api("/api/model?model=" + encodeURIComponent(id)); } catch { if (ask === loopsAsk) loopsOf = ""; }
  if (ask !== loopsAsk) return; if (m.state === "ready" && /^Loading .* again with /.test(pageError)) notice(""); const l = o?.loops; $("loops-box").hidden = !l; if (l) { $("loops-box").title = "How often the model runs its middle layers for each token. More answers better and is slower. A change loads the model again, which takes some seconds. " + (l.keeps ? "It keeps what it has read of a long chat, though that was read with the old number." : "It then reads the chat again."); $("loops").replaceChildren(...l.choices.map(n => { const c = el("option", "", String(n)); c.value = n; return c; })); $("loops").value = l.now; $("loops").disabled = m.state === "loading" || m.state === "unloading"; }
}
$("loops").onchange = async () => {
  const id = wanted(), n = Number($("loops").value), on = state.models.find(x => x.id === id)?.state === "ready"; $("loops").disabled = true;
  try { await api("/api/model", { model: id, loops: n, reload: on }); if (on) notice(`Loading ${id} again with ${n} ${n === 1 ? "loop" : "loops"}` + (jobs.length ? ", after this reply." : ".")); } catch (e) { notice(e.message); }
  $("loops").disabled = false; loopsOf = ""; poll();
};

// Model tab: every setting of the chosen model. The server says which there are; this only draws them. What is typed stays until it is saved, or another model is chosen.
let opt = null, optKey = "", optAsk = 0;
// The Experimental tab is the same form with its own settings only. What was changed on one of the two tabs is still there on the other.
function optSide() {
  for (const c of $("o-groups").children) c.hidden = (c.dataset.group === "Experimental") !== lab;
  $("o-paths").hidden = lab; $("o-none").hidden = !lab || !opt || opt.fields.some(f => f.group === "Experimental"); $("options").setAttribute("aria-labelledby", lab ? "tab-lab" : "tab-options");
}
const optValue = f => { const b = $("o-" + f.key); return f.kind === "switch" ? b.checked : f.kind === "choice" ? f.choices.find(c => String(c[0]) === b.value)?.[0] ?? null : f.kind === "text" ? b.value.trim() : b.value.trim() === "" ? null : b.valueAsNumber; };
const same = (f, a, b) => (a ?? null) === (b ?? null);
const optEdits = () => Object.fromEntries((opt?.fields || []).filter(f => !same(f, optValue(f), opt.values[f.key])).map(f => [f.key, optValue(f)]));
const optShow = f => f.suggested === "" ? "none" : f.suggested === null ? f.empty || "none" : f.kind === "switch" ? (f.suggested ? "on" : "off") : f.kind === "choice" ? f.choices.find(c => c[0] === f.suggested)?.[1] ?? f.suggested : num(f.suggested) === "–" ? f.suggested : f.suggested.toLocaleString("en-US");
async function options(fresh) {  // asks again when the tab opens, another model is chosen, or the model's state changes
  if (!state) return; const id = wanted(), key = id + " " + (state.models.find(m => m.id === id)?.state || ""); if (!fresh && key === optKey) return optNotes();
  const keep = opt?.model === id ? optEdits() : {}, ask = ++optAsk; optKey = key;
  try { const o = await api("/api/model?model=" + encodeURIComponent(id)); if (ask !== optAsk) return; optDraw(o, keep); } catch (e) { optKey = ""; notice(e.message); }
}
function optDraw(o, keep) {
  const focus = document.activeElement?.id; opt = o; $("o-model").textContent = o.model;
  $("o-groups").replaceChildren(...[...new Set(o.fields.map(f => f.group))].map(g => {
    const card = el("section", "card"); card.dataset.group = g; card.append(el("h2", "", g));
    for (const f of o.fields.filter(x => x.group === g)) {
      const row = el("div", "option"), label = el("label", "", f.label), v = f.key in keep ? keep[f.key] : o.values[f.key]; let b; label.htmlFor = "o-" + f.key;
      if (f.kind === "choice") { b = el("select", "btn"); for (const [k, t] of f.choices) { const c = el("option", "", t); c.value = k; b.append(c); } b.value = String(v); }
      else { b = el("input"); b.type = { switch: "checkbox", text: "text", slider: "range" }[f.kind] || "number"; if (f.kind === "switch") b.checked = v; else if (f.kind === "text") { b.maxLength = 1000; b.placeholder = f.empty || ""; b.value = v ?? ""; } else { b.min = f.min; b.max = f.max; b.step = f.step; b.placeholder = f.empty || ""; b.value = v ?? ""; } }
      b.id = "o-" + f.key; b.setAttribute("aria-describedby", "n-" + f.key); b.oninput = optNotes; const n = el("p", "muted small"); n.id = "n-" + f.key;
      if (f.kind === "slider") { const now = el("output"), s = el("div", "slide"), show = () => { now.textContent = b.value + "%"; b.setAttribute("aria-valuetext", b.value + " percent"); }; b.oninput = () => { show(); optNotes(); if (f.key === "prune" || f.key === "merge") optEnough(); }; b.show = show; show(); s.append(b, now); row.append(label, s, n); } else row.append(label, b, n); card.append(row);
    } return card;
  }));
  optSide(); $("o-files").replaceChildren(...o.files.flatMap(([n, p]) => { const d = el("dd"); d.append(el("code", "", p)); return [el("dt", "", n), d]; }));
  if (focus?.startsWith("o-")) $(focus)?.focus({ preventScroll: true }); optNotes();
}
let enough = false;  // the two sliders together already take more than 75%
function optEnough() {
  const left = k => 1 - ($("o-" + k)?.valueAsNumber || 0) / 100, st = state?.model === opt.model && state.status?.experts ? state.status : null, ram = st ? st.experts_in_ram / st.experts : 1;  // not loaded: as if all were in system RAM
  const much = ram * (1 - left("prune") * left("merge")) > 0.75 + 1e-9;
  if (much && !enough) toast("Anything below 25% is a waste of compute and time, that's lobotomized enough", true); enough = much;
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
    if (f.key === "prune" && $("o-autoprune")) $("o-prune").disabled = $("o-autoprune").checked;
    n.textContent = say.join(" "); n.classList.toggle("error-text", !!wrong); $("o-" + f.key).setAttribute("aria-invalid", !!wrong); }
  const edits = Object.keys(optEdits()), n = edits.length, now = n && live && edits.every(k => opt.fields.find(f => f.key === k).live), on = ["ready", "loading"].includes(mine), busy = mine === "unloading";
  const st = s.status, split = live && typeof st.resident === "number" && st.resident < st.context;
  $("o-sub").textContent = live ? "Loaded with " + num(s.context) + " tokens of context, " + (split ? num(st.resident) + " of them in video memory and " + num(st.context - st.resident) + " in system RAM, which is slower." : opt.cpu ? "in system RAM, on the processor." : opt.igpu ? "in system RAM, on the processor's graphics unit." : "all in video memory.") : { ready: "Loaded.", loading: "Loading…", unloading: "Unloading…", failed: "Stopped by an error.", stopped: "Not loaded." }[mine] || "";
  $("o-error").hidden = mine !== "failed" || !opt.error; $("o-error").textContent = opt.error;
  $("o-reload").textContent = on || busy ? "Reload with new configuration" : "Load with this configuration"; $("o-reload").disabled = bad || busy || (on && (!n || now) && !opt.pending); $("o-save").textContent = now ? "Apply now" : "Save for the next load"; $("o-save").disabled = bad || !n; $("o-reset").disabled = !off;
  $("o-note").textContent = bad ? "Correct the marked setting first." : n ? n + (n > 1 ? " changes" : " change") + " not saved yet." + (now ? " No reload is needed." : on ? " Reloading waits for the reply at work." : "") : opt.pending ? "Saved, but the model still runs with the earlier settings. Reload it to use these." : opt.changed.length ? "These are your own settings. They are kept when the server restarts." : "These are the suggested settings.";
}
async function optSave(reload) {
  const edits = optEdits(); for (const id of ["o-reload", "o-save", "o-reset"]) $(id).disabled = true;
  try { const o = await api("/api/model", { model: opt.model, options: edits, reload }); optDraw(o, {}); poll(); } catch (e) { notice(e.message); optNotes(); }
}
$("o-form").onsubmit = e => { e.preventDefault(); if (!$("o-reload").disabled) optSave(true); };
$("o-save").onclick = () => optSave(false);
$("o-reset").onclick = () => { for (const f of opt.fields) { const b = $("o-" + f.key); if (f.kind === "switch") b.checked = f.suggested; else b.value = f.suggested ?? ""; b.show?.(); } optNotes(); };

// ---------------------------------------------------------------- image model: where its files are. They can be changed at the computer itself only
const pick = (v, t) => { const o = el("option", "", t); o.value = v; return o; };
// One settings tab. x: how the ids of its elements begin; flag: the model's mark in the server's state
function Studio(x, path, flag, words) {
  const at = n => $(x + "-" + n); let stu = null, stuAsk = 0, family = "";  // family: which of several families of models is shown
  const stuEdits = () => { const o = {}; if (!stu) return o; for (const p of stu.parts) { const v = $(x + "-" + p.key).value.trim(); if (v !== p.value) o[p.key] = v || null; } if (at("device").value !== stu.device) o[stu.device_key] = at("device").value; return o; };
  async function show() { const ask = ++stuAsk; try { const v = await api(path + (family && "?family=" + family)); if (ask === stuAsk) stuDraw(v, stu ? stuEdits() : {}); } catch (e) { at("error").hidden = false; at("error").textContent = e.message; } }
  function check() { const m = state.models.find(m => stu ? m.id === stu.engine : m[flag])?.state; if (stu && m && m !== stu.state) show(); }
  function stuDraw(v, keep) {
    const focus = document.activeElement?.id; stu = v; at("family").replaceChildren(...v.families.map(f => pick(f.id, f.name))); at("family").value = v.family; at("title").textContent = v.families.find(f => f.id === v.family).name + " files";
    at("device").replaceChildren(...v.devices.map(([k, t]) => pick(k, t))); at("device").value = keep[v.device_key] ?? v.device; at("where").textContent = v.here ? words.files : "The files can only be changed in a browser on the computer itself.";
    at("parts").replaceChildren(...v.parts.map(p => {
      const row = el("div", "option place"), l = el("label", "", p.label + (p.needed ? "" : " (optional)")), b = el("input"), n = el("p", "small " + (p.wrong ? "error-text" : "muted")); l.htmlFor = b.id = x + "-" + p.key; b.type = "text"; b.spellcheck = false; b.readOnly = !v.here; b.value = p.key in keep ? keep[p.key] ?? "" : p.value; b.oninput = () => { stuWrong(p.key, null); stuNotes(); };
      n.id = x + "n-" + p.key; b.setAttribute("aria-describedby", n.id); row.append(l, b);
      if (v.here) { const f = el("button", "btn browse", "Browse…"); f.type = "button"; f.setAttribute("aria-label", "Browse: " + p.label); f.onclick = () => stuBrowse(p.key); row.append(f); }
      row.append(n); setTimeout(() => stuWrong(p.key, p.wrong)); return row;
    }));
    if (focus?.startsWith(x + "-")) $(focus)?.focus({ preventScroll: true }); stuNotes();
  }
  function stuWrong(key, why) { const n = $(x + "n-" + key); if (!n) return; n.className = "small " + (why ? "error-text" : "muted"); n.textContent = why ? why[0].toUpperCase() + why.slice(1) + "." : ""; }
  async function stuBrowse(key) {  // the window opens on the computer, which is where this page is, too
    const all = on => document.querySelectorAll(`#${x}-parts .browse`).forEach(b => { b.disabled = !on; }), note = at("note"); all(false); note.textContent = "Choose in the window that has opened. It may be behind the browser."; at("error").hidden = true; let said = "";
    try { const r = await api(path + "/browse", { key, value: $(x + "-" + key).value, ...(family && { family }) }); if (r.path) { $(x + "-" + key).value = r.path; stuWrong(key, r.wrong); } } catch (e) { said = e.message; }
    all(true); stuNotes(); if (said) { at("error").hidden = false; at("error").textContent = said; }
  }
  function stuNotes() {
    const v = stu, n = Object.keys(stuEdits()).length, on = v.state === "ready" || v.state === "loading", busy = v.state === "unloading";
    at("sub").textContent = !v.set_up && !v.enlarges ? words.empty : { ready: "Loaded.", loading: "Loading…", unloading: "Unloading…", failed: "Stopped by an error.", stopped: words.asleep }[v.state];
    at("error").hidden = v.state !== "failed" || !v.error; at("error").textContent = v.error;
    at("device-note").textContent = words.devices[at("device").value];
    at("save").disabled = !n; at("load").textContent = on ? "Reload" : "Load"; at("load").disabled = !v.set_up && !v.enlarges || busy || !!n || (on && !v.pending); at("unload").disabled = v.state !== "ready";
    at("note").textContent = n ? n + (n > 1 ? " changes" : " change") + " not saved yet." : v.pending ? "Saved, but the model still runs with the earlier settings. Reload it to use these." : "";
  }
  async function stuSend(body) { for (const id of ["save", "load", "unload"].map(n => x + "-" + n)) $(id).disabled = true; try { const v = await api(path, family ? { ...body, family } : body); stuAsk++; stuDraw(v, {}); at("note").textContent ||= body.options ? "Saved." : ""; poll(); } catch (e) { stuNotes(); at("error").hidden = false; at("error").textContent = e.message; } }
  at("form").onsubmit = e => { e.preventDefault(); if (!at("save").disabled) stuSend({ options: stuEdits() }); };
  at("load").onclick = () => stuSend({ do: "reload" }); at("unload").onclick = () => stuSend({ do: "unload" }); at("device").onchange = stuNotes;
  at("family").onchange = () => { family = at("family").value; stu = null; show(); };
  return { show, check };
}
const imageStudio = Studio("i", "/api/image-model", "paints", {
  files: "Model, VAE and LoRA are folders: you choose from their files for every picture. A single file works too.", empty: "Not set up yet: name the files below, then the Pictures tab appears.", asleep: "Not loaded. It loads by itself when a picture is asked for.",
  devices: { arc: "Fastest. The chat model leaves the card while pictures are made.", xe: "Much slower. The chat model can stay on the card; about 13 GB of system RAM are used.", cpu: "Slowest, up to 1024 × 1024. The chat model can stay on the card; about 13 GB of system RAM are used." } });
const solidStudio = Studio("v", "/api/3d-model", "sculpts", {
  files: "The .safetensors files of Pixal3D multi-view (int8), DINOv3 ViT-L with NAF, and TRELLIS.2's shape and texture decoders.", empty: "Not set up yet: name the files below, then the 3D tab can make 3D models.", asleep: "Not loaded. It loads by itself when a 3D model is asked for.",
  devices: { arc: "The chat model leaves the card while a 3D model is made." } });
const videoStudio = Studio("y", "/api/video-model", "directs", {
  files: "The .safetensors files of LTX-2.5 (distilled, int8) made for ComfyUI: the model, Gemma 4 12B with its projection, the video and audio VAEs, and the latent upscaler.", empty: "Not set up yet: name the files below, then the Video tab can make videos.", asleep: "Not loaded. It loads by itself when a video is asked for.",
  devices: { arc: "The chat model leaves the card while a video is made. About 21 GB of system RAM are used, too." } });
const speechStudio = Studio("w", "/api/speech-model", "speech", {
  files: "Each is a folder of Qwen3-TTS, with 1.7B or 0.6B. One is enough; each adds a way to speak. The smaller ones are faster, the larger ones sound better and can be told how to speak.", empty: "Not set up yet: name one of the folders below, then the Audio tab can speak.", asleep: "Not loaded. It loads by itself when speech is asked for.",
  devices: { arc: "Fastest. The chat model leaves the card while speech is made.", xe: "Slower than it is spoken. The chat model can stay on the card." } });
const audioStudio = Studio("u", "/api/audio-model", "sings", {
  files: "Each is a folder of ACE-Step 1.5, or the .safetensors file in it. Without the planner, songs are made sooner, but you choose tempo and key. With the full music model beside the fast one, every song can be made either way.", empty: "Not set up yet: name the folders below, then the Audio tab can make songs.", asleep: "Not loaded. It loads by itself when a song is asked for.",
  devices: { arc: "Fastest. The chat model leaves the card while a song is made.", xe: "Much slower. The chat model can stay on the card; about 10 GB of system RAM are used.", cpu: "Slowest. The chat model can stay on the card; about 10 GB of system RAM are used." } });

// ---------------------------------------------------------------- pictures
let paint = null, drawing = null, painter = store.get("painter", "");  // painter: the chosen family's engine
const paintKey = () => paint.family === "moss-image" ? "paint" : "paint-" + paint.family;  // what was chosen is kept for each family
const plainName = n => n.replace(/\.safetensors$/i, "");
const fastNow = () => $("p-fast8").checked ? 8 : $("p-fast4").checked ? 4 : 0;
async function painting() {  // what the server offers, read when the tab is opened
  const before = paint?.family, ask = () => api("/api/images" + (painter && "?model=" + encodeURIComponent(painter)));
  try { paint = await ask().catch(e => { if (!painter) throw e; painter = ""; return ask(); }); if (painter && !paint.makes) { const v = await api("/api/images"); if (v.makes) { paint = v; painter = ""; } } } catch (e) { $("p-error").hidden = false; $("p-error").textContent = e.message; return; }
  const kept = store.get(paintKey(), {}), first = before !== paint.family, fill = (id, names, want) => { $(id).replaceChildren(...names.map(n => pick(n, id === "p-size" ? n.replace("x", " × ") : plainName(n)))); if (names.includes(want)) $(id).value = want; };
  fill("p-model", paint.models, kept.model || paint.used.model); fill("p-model2", ["", ...paint.models], kept.model2 || ""); $("p-model2").options[0].text = "None"; if (first) $("p-share").value = kept.share ?? 50; $("p-blend").hidden = paint.models.length < 2; shareNote(); fill("p-vae", paint.vaes, kept.vae || paint.used.vae); fill("p-size", paint.sizes, kept.device === paint.device && kept.size || paint.size);
  $("p-family").replaceChildren(...paint.families.map(f => pick(f.model, f.name))); $("p-family").value = paint.engine; $("p-family-box").hidden = paint.families.length < 2; $("p-family-note").hidden = paint.sheets; $("p-family-note").textContent = "Anima paints illustrations and anime. It cannot paint sheets for 3D models; chats paint with it, too, while it is chosen here.";
  $("p-start").hidden = !paint.edits && !paint.enlarges && !paint.depths; $("p-deep").hidden = !paint.depths; if (!paint.blends) $("p-blend").hidden = true; if (first && ["", ...AVOIDS].includes($("p-no").value.trim())) $("p-no").value = paint.avoid; if (paint.avoid) AVOIDS.add(paint.avoid);
  Boxes.offer(paint.family !== "anima" && !!paint.makes); Steer.offer(paint.controls, first ? kept.control : null, paint.depths);
  const slots = first ? kept.loras || [] : lorasNow(true);
  $("p-larger").hidden = $("p-enhance-box").hidden = !paint.enlarges; $("p-go").disabled = !paint.makes; $("p-go").title = paint.makes ? "" : "No image model is set up. Pictures can still be enlarged."; if (first) $("p-enhance").value = kept.enhance || "";
  $("p-lora-box").hidden = !paint.loras.length;
  $("p-loras").replaceChildren(...Array.from({ length: paint.slots }, (_, i) => {
    const row = el("div", "row"), s = el("select", "btn"), n = el("input"), old = slots[i]; s.setAttribute("aria-label", "LoRA " + (i + 1)); n.setAttribute("aria-label", "Strength of LoRA " + (i + 1));
    s.append(pick("", "None"), ...paint.loras.map(l => pick(l, plainName(l)))); n.type = "number"; n.min = -4; n.max = 4; n.step = 0.05; n.value = old?.strength ?? 1; if (old && paint.loras.includes(old.name)) s.value = old.name; n.disabled = !s.value;
    s.onchange = () => { const k = s.value && (s.value === paint.fast?.lora ? 8 : s.value === paint.fast4?.lora ? 4 : 0); if (s.value && s.value === paint.mask?.lora) { s.value = ""; toast("This LoRA works by itself whenever you mark a place in a picture."); } if (k) { s.value = ""; toast(`That is the LoRA for ${k} steps. Tick “${k} steps” to use it.`); } n.disabled = !s.value; paintKeep(); }; n.onchange = paintKeep;
    row.append(s, n); return row;
  }));
  if (first) { const want = kept.fast ?? 8; $("p-fast8").checked = want === 8; $("p-fast4").checked = want === 4; }
  for (const [id, has] of [["p-fast8", paint.fast], ["p-fast4", paint.fast4]]) { $(id).disabled = !has; if (!has) $(id).checked = false; $(id).parentElement.title = has ? "" : "Set its LoRA under Image model"; }
  $("p-fast4").parentElement.hidden = paint.family !== "moss-image";  // there is no such LoRA for Anima
  if (first) usual(); else wayNote();
}
const AVOIDS = new Set();  // what the families fill in by themselves
$("p-family").onchange = () => { painter = $("p-family").value; store.set("painter", painter); painting(); };
const lorasNow = all => [...$("p-loras").children].map(r => ({ name: r.children[0].value, strength: Number(r.children[1].value) })).filter(l => all || l.name);
const blendNow = () => paint.blends && $("p-model2").value && $("p-model2").value !== $("p-model").value && Number($("p-share").value) ? { checkpoint2: $("p-model2").value, checkpoint2_share: Number($("p-share").value) / 100 } : {};
function shareNote() { $("p-share-now").textContent = $("p-share").value + "%"; $("p-share-box").hidden = !$("p-model2").value; }
$("p-share").oninput = shareNote; $("p-share").onchange = () => paintKeep(); $("p-model2").onchange = () => { shareNote(); paintKeep(); };
function paintKeep() { store.set(paintKey(), { model: $("p-model").value, model2: $("p-model2").value, share: Number($("p-share").value), vae: $("p-vae").value, size: $("p-size").value, device: paint?.device, fast: fastNow(), enhance: $("p-enhance").value, loras: lorasNow(true), control: Steer.kept() }); }
for (const id of ["p-model", "p-vae", "p-size", "p-enhance"]) $(id).onchange = paintKeep;
function wayNote() { const f = fastNow(), off = [!paint.fast && "8", !paint.fast4 && paint.family === "moss-image" && "4"].filter(Boolean); $("p-way").textContent = (f === 4 ? "Quickest, and plainer." : f === 8 ? "" : `Full quality, ${paint.full.steps} steps.`) + (off.length ? ` ${off.join(" and ")} steps: set the LoRA under Image model first.` : ""); }
function usual() { const f = fastNow(), d = f === 8 ? paint.fast : f === 4 ? paint.fast4 : paint.full; $("p-steps").value = d.steps; $("p-cfg").value = d.cfg; $("p-sampler").value = d.sampler; wayNote(); }
for (const [id, other] of [["p-fast8", "p-fast4"], ["p-fast4", "p-fast8"]]) $(id).onchange = () => { if ($(id).checked) $(other).checked = false; usual(); paintKeep(); };
const shots = [];  // the newest first, like the cards
const bytesOf = b64 => Uint8Array.from(atob(b64), c => c.charCodeAt(0));
function pictured(v, body, prompt) {  // what the server sent, as gallery.js wants it
  const t = v.timings, [w, h] = v.size.split("x").map(Number), blob = new Blob([bytesOf(v.b64_json)], { type: "image/png" }), up = body.scale || body.enhance, loras = (body.loras || []).map(l => `${plainName(l.name)} (${l.strength})`);
  return { blob, src: URL.createObjectURL(blob), w, h, alone: !!(body.scale || body.detail), seed: v.seed, time: Date.now(), name: "picture-" + v.seed + ".png", prompt, made: [body.detail && "Depth Anything 3", up && "SeedVR2", plainName(body.checkpoint || "") + (body.checkpoint2 ? ` ${Math.round(100 - body.checkpoint2_share * 100)}% + ${plainName(body.checkpoint2)} ${Math.round(body.checkpoint2_share * 100)}%` : ""), plainName(body.vae || ""), ...loras].filter(Boolean).join(" · "),
    facts: [v.size.replace("x", " × "), v.sides && "4 views", body.steps && !v.sides && body.steps + (body.steps === 1 ? " step" : " steps"), up && (up === 1 ? "cleaned" : up + " × enlarged"), body.control && "steered by " + plainName(body.control.name), body.detail && "depth map", body.image && !body.scale && !body.detail && (body.mask || body.areas ? "a part changed" : Math.round(body.strength * 100) + "% changed"), !body.detail && "seed " + v.seed, secs(v.seconds ?? t.load_s + t.loras_s + t.prompt_s + (t.encode_s || 0) + t.steps_s + t.decode_s + (t.enhance_s || 0))].filter(Boolean).join(" · ") };
}
function addShot(s) {
  const again = el("button", "btn small", "Use this seed"); again.type = "button"; again.onclick = () => { $("p-seed").value = s.seed; };
  const more = [], edit = el("button", "btn small", "Edit"); edit.type = "button"; edit.title = "Start the next picture from this one"; edit.onclick = async () => { await Start.take(s.blob); $("p-prompt").value = s.prompt; $("p-start").scrollIntoView({ block: "center" }); $("p-prompt").focus({ preventScroll: true }); };
  if (paint?.makes) more.push(edit, ...(s.alone ? [] : [again]));
  const up = el("button", "btn small", "Enhance"); up.type = "button"; up.title = "Four times as large, with more detail"; up.onclick = () => enlarge(s.blob, 4, s.prompt); if (paint?.enlarges && s.w * s.h < 6e6) more.unshift(up);
  if (state?.models?.some(m => m.models3d)) { const b = el("button", "btn small", "Make 3D"); b.type = "button"; b.title = "Make a 3D model from this picture"; b.onclick = () => { tab("solids"); Solids.take(s.blob, s.prompt.slice(0, 40)); }; more.push(b); }
  if (state?.models?.some(m => m.films)) { const b = el("button", "btn small", "Make video"); b.type = "button"; b.title = "This picture becomes a frame of a video"; b.onclick = () => { tab("films"); Films.take(s.blob, s.prompt.slice(0, 40)); }; more.push(b); }
  shots.unshift(s); $("p-out").prepend(Gallery.card(s, shots, more)); Gallery.added(shots); $("p-tools").hidden = false; $("p-count").textContent = shots.length + (shots.length === 1 ? " picture" : " pictures");
  $("p-none").textContent = "Pictures are not stored anywhere: download the ones you want to keep before you close this page.";
}
$("p-catalog").onclick = async () => {
  const b = $("p-catalog"); b.disabled = true; b.textContent = "Putting it together…";
  try { const said = await Catalog.save(shots.slice()); if (said) toast(said); } catch (e) { toast("The catalog could not be saved: " + e.message); }
  b.disabled = false; b.textContent = "Download catalog";
};
function order(prompt) {  // a request with what is chosen on the page
  const body = { prompt, model: paint.engine, negative_prompt: $("p-no").value.trim(), size: $("p-size").value, n: 1, fast: fastNow() || false, sampler: $("p-sampler").value, stream: true, checkpoint: $("p-model").value, ...blendNow(), vae: $("p-vae").value, loras: lorasNow() };
  for (const [id, k] of [["p-steps", "steps"], ["p-cfg", "cfg"]]) if ($(id).value !== "") body[k] = Number($(id).value); return body;
}
async function paintNow(body, signal, step, got, what = "generations") {
  const r = await fetch("/v1/images/" + what, { method: "POST", headers: headers(), body: JSON.stringify(body), signal });
  if (!r.ok) { const v = await r.json().catch(() => ({})); throw new Error(r.status === 401 ? "This server needs an API key. Enter it under Settings on the Chat tab." : v.error?.message || "HTTP " + r.status); }
  const reader = r.body.pipeThrough(new TextDecoderStream()).getReader(); let buf = "";
  while (true) {
    const x = await reader.read(); if (x.done) throw new Error("The connection to the server was lost."); buf += x.value;
    for (let k; (k = buf.indexOf("\n\n")) >= 0; buf = buf.slice(k + 2)) {
      const line = buf.slice(0, k); if (!line.startsWith("data: ")) continue; if (line === "data: [DONE]") return;
      const v = JSON.parse(line.slice(6)); if (v.error) throw new Error(v.error.message); if (v.type === "image_generation.progress") step(v); if (v.type === "image_generation.completed") got(v);
    }
  }
}
async function work(body, prompt, n, what) {  // sends a request, shows how far it is, and puts what comes back on cards
  const bar = $("p-bar"), note = $("p-note"), error = $("p-error"), up = body.enhance ? 1 : 0, all = n * (1 + up); error.hidden = true;
  const stop = drawing = new AbortController(), begun = performance.now(), go = $("p-go"), was = go.disabled; go.textContent = "Stop"; go.disabled = false; bar.hidden = false; bar.firstElementChild.style.width = "0%"; let made = 0, started = false, words = "Waiting for its turn";
  const tick = setInterval(() => { note.textContent = (state?.state === "loading" && !started ? "Loading the model" : words) + ", " + secs((performance.now() - begun) / 1000); }, 200);
  try {
    await paintNow(body, stop.signal, v => { const late = v.stage === "enhance"; started = true; words = (late ? (n > 1 ? `Enhancing picture ${v.index + 1} of ${n}, ` : "Enhancing, ") + v.step + "%" : (n > 1 ? `Picture ${v.index + 1} of ${n}, step ` : "Step ") + v.step + " of " + v.steps); bar.firstElementChild.style.width = ((late && up ? n : 0) + v.index + v.step / v.steps) / all * 100 + "%"; }, v => { made++; addShot(pictured(v, body, prompt)); }, what);
  } catch (e) { if (e.name !== "AbortError") { error.textContent = e instanceof TypeError ? "Cannot reach the server. Is it still running?" : e.message; error.hidden = false; } }
  clearInterval(tick); drawing = null; bar.hidden = true; go.textContent = "Make picture"; go.disabled = was; note.textContent = stop.signal.aborted ? "Stopped" : made ? "Done in " + secs((performance.now() - begun) / 1000) : "";
}
async function enlarge(from, scale, prompt) {  // from: a blob or a data URL
  if (drawing) return toast("Another picture is being made. Try again when it is done.");
  $("p-go").scrollIntoView({ block: "nearest" }); await work({ image: typeof from === "string" ? from : "data:" + (from.type || "image/png") + ";base64," + await base64(from), scale, stream: true }, prompt, 1, "upscale");
}
$("p-deepen").onclick = async () => {
  const i = Start.image(); if (!i) return; if (drawing) return toast("Another picture is being made. Try again when it is done.");
  $("p-go").scrollIntoView({ block: "nearest" }); await work({ image: i, detail: "usual", stream: true }, $("p-prompt").value.trim() || "Depth map", 1, "depth");
};
$("p-up").onclick = () => { const i = Start.image(); if (i) enlarge(i, Number($("p-scale").value), $("p-prompt").value.trim() || "Enlarged picture"); };
$("p-form").onsubmit = e => {
  e.preventDefault(); if (drawing) return drawing.abort(); if (!paint?.makes) return;
  const prompt = $("p-prompt").value.trim(), error = $("p-error"), n = Number($("p-n").value) || 1;
  if (!prompt) { error.textContent = "Describe the picture first."; error.hidden = false; $("p-prompt").focus(); return; }
  const body = { ...order(prompt), ...Start.request(), ...Steer.request(), ...Boxes.request(), n }, empty = Boxes.wrong(); if (Boxes.busy() || empty) { error.textContent = empty || "The chat model is still placing the boxes. Wait for it, or press Stop."; error.hidden = false; return; } if (body.control && !body.control.image && !body.image) { error.textContent = "The control file needs a picture to go by. Choose one under Control picture."; error.hidden = false; return; } if ($("p-seed").value !== "") body.seed = Number($("p-seed").value); if (paint.enlarges && $("p-enhance").value) body.enhance = Number($("p-enhance").value);
  work(body, prompt, n);
};

let pollTimer = 0, polling = false;
async function poll() {
  if (polling) return; polling = true; clearTimeout(pollTimer);
  try {
    const s = await api("/api/state?since=" + (last ? last.toFixed(2) : 0)); if (state && s.now < last) samples = []; const met = !state; state = s; Keep.tick(s); Archive.tick(s); if (met && chat && !chat.msgs.length) draw(); samples.push(...s.samples); if (samples.length > 900) samples = samples.slice(-900); if (samples.length) last = samples[samples.length - 1].t;
    if (pageError.startsWith("Cannot reach") || pageError.startsWith("This server needs") || pageError.startsWith("The server does not accept")) pageError = "";
    const now = s.samples[s.samples.length - 1], r = s.requests.find(q => ["reading", "writing", "remembering"].includes(q.state)); $("pill").dataset.state = s.state === "loading" || s.state === "unloading" ? "wait" : s.state; models(); loops(); $("tab-mixer").hidden = $("tab-school").hidden = s.relay || !s.models?.some(m => m.paints); $("tab-images").hidden = s.relay || !s.models?.some(m => m.paints); $("draw-box").hidden = s.relay || !s.models?.some(m => m.makes ?? m.paints); $("sing-box").hidden = s.relay || !s.models?.some(m => m.composes); $("speak-box").hidden = s.relay || !s.models?.some(m => m.speaks?.length); $("sculpt-box").hidden = s.relay || !s.models?.some(m => m.models3d); $("tab-solids").hidden = s.relay || !s.models?.some(m => m.models3d); $("tab-studio").hidden = $("tab-sound").hidden = $("tab-utter").hidden = $("tab-sculptor").hidden = $("tab-director").hidden = !!s.relay; $("tab-films").hidden = $("shoot-box").hidden = s.relay || !s.models?.some(m => m.films); $("tab-shelf").hidden = s.relay || !s.downloads; if (s.empty && s.downloads && !welcomed && !$("chat").hidden) tab("shelf"); welcomed = true; $("tab-audio").hidden = s.relay || !(s.omni || s.models?.some(m => m.composes || m.speaks?.length));
    $("pill-text").textContent = s.state === "loading" ? "Loading the model, " + secs(s.loading_s) : s.state === "unloading" ? "Unloading the model" : s.state === "failed" ? "Engine stopped" : s.state === "stopped" ? "Not loaded" : r && r.path.startsWith("/v1/images/") ? (r.path.endsWith("upscale") ? "Enlarging a picture" : r.path.endsWith("depth") ? "Making a depth map" : "Making a picture") : r && r.path === "/v1/audio/speech" ? "Speaking" : r && r.path === "/v1/audio/music" ? "Making a song" : r && r.path === "/v1/3d/models" ? "Making a 3D model" : r && r.path === "/v1/videos" ? "Making a video" : r && now ? (r.state === "reading" ? "Reading, " + num(now.read) + " tok/s" : r.state === "remembering" ? "Taking notes" : "Writing, " + one(now.write) + " tok/s") : "Ready";
    $("revive").checked = s.auto_restart; $("revive").disabled = false; $("spare").disabled = false; if (document.activeElement !== $("spare")) $("spare").value = s.reserve_ram ?? ""; $("margin").disabled = false; if (document.activeElement !== $("margin")) $("margin").value = s.reserve_vram ?? ""; $("cool").checked = s.max_temp > 0; $("cool").disabled = $("coolat").disabled = false; if (s.max_temp > 0 && document.activeElement !== $("coolat")) $("coolat").value = s.max_temp; { const w = s.samples.at(-1)?.pause_ms; $("cooling").textContent = w ? ` It is cooling now: ${w} ms after every step.` : ""; } $("again").disabled = $("off").disabled = s.leaving || s.state === "loading" || s.state === "unloading";
    showNotice(); if (chat) meter(); if (s.relay) { machines(); $("pill-text").textContent = s.state === "ready" ? "Ready" : "No computer"; } else if (!$("monitor").hidden) monitor(); if (!s.relay && !$("options").hidden) options(); if (!s.relay && !$("studio").hidden) imageStudio.check(); if (!s.relay && !$("sound").hidden) audioStudio.check(); if (!s.relay && !$("utter").hidden) speechStudio.check(); if (!s.relay && !$("sculptor").hidden) solidStudio.check(); if (!s.relay && !$("director").hidden) videoStudio.check();
  } catch (e) { $("pill").dataset.state = "failed"; $("pill-text").textContent = "No connection"; notice(e instanceof TypeError ? "Cannot reach the server. Is it still running?" : e.message); }
  polling = false; pollTimer = setTimeout(poll, document.hidden ? 5000 : 1000);
}
addEventListener("visibilitychange", () => { if (!document.hidden) poll(); });
// Below: replies that go on are taken up again, also those of agents that were not saved on the server yet.
addEventListener("resize", () => { if (state && !$("monitor").hidden) CHARTS.forEach(plot); });
{ const c = chats.find(c => c.msgs.at(-1)?.rid); if (c) open(c); else fresh(); for (const a of chats) if (a.agent && a !== chat && a.msgs.at(-1)?.rid) Keep.open(a); } if (location.pathname === "/monitor") tab("monitor"); if (location.pathname === "/pictures") tab("images"); if (location.pathname === "/model") tab("options"); if (location.pathname === "/experimental") tab("lab"); if (location.pathname === "/image-model") tab("studio"); if (location.pathname === "/audio") tab("audio"); Solids.begin(); Films.begin(); Mix.begin(); School.begin(); if (location.pathname === "/utilities") tab("mixer"); if (location.pathname === "/training") tab("school"); if (location.pathname === "/video") tab("films"); if (location.pathname === "/video-model") tab("director"); if (location.pathname === "/3d") tab("solids"); if (location.pathname === "/3d-model") tab("sculptor"); if (location.pathname === "/audio-model") tab("sound"); if (location.pathname === "/speech-model") tab("utter"); if (location.pathname === "/downloads") tab("shelf"); poll(); tools(); setTimeout(() => Art.clean(), 5000); $("s-key").addEventListener("change", tools);
