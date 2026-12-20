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
  for (const t of ["chat", "monitor"]) { $(t).hidden = t !== name; $("tab-" + t).setAttribute("aria-selected", t === name); }
  history.replaceState(null, "", name === "monitor" ? "/monitor" : "/");
  if (name === "monitor" && state) monitor(); else if (name === "chat") $("input").focus();
}
$("tab-chat").onclick = () => tab("chat");
$("tab-monitor").onclick = () => tab("monitor");

const headers = () => ({ "Content-Type": "application/json", ...(settings.key ? { Authorization: "Bearer " + settings.key } : {}) });
async function api(path, body) {
  const r = await fetch(path, { headers: headers(), cache: "no-store", ...(body ? { method: "POST", body: JSON.stringify(body) } : {}) }), v = await r.json();
  if (!r.ok) throw new Error(r.status === 401 ? "This server needs an API key. Enter it under Settings." : v.error?.message || "HTTP " + r.status);
  return v;
}
let pageError = "";
function notice(text) { pageError = text || ""; showNotice(); }
function showNotice() { const t = pageError || (state?.state === "failed" ? "The engine stopped: " + state.error : ""); $("notice").hidden = !t; $("notice").textContent = t; }

// ---------------------------------------------------------------- settings
const settings = Object.assign({ system: "", temp: "", max: "", key: "", think: true }, store.get("settings", {}));
for (const [id, k] of [["s-system", "system"], ["s-temp", "temp"], ["s-max", "max"], ["s-key", "key"]]) { $(id).value = settings[k]; $(id).oninput = () => { settings[k] = $(id).value; store.set("settings", settings); }; }
$("think").checked = settings.think; $("think").onchange = () => { settings.think = $("think").checked; store.set("settings", settings); };
$("settings-btn").onclick = () => { const s = $("settings"); s.hidden = !s.hidden; $("settings-btn").setAttribute("aria-expanded", !s.hidden); };

// ---------------------------------------------------------------- chats
let chats = store.get("chats", []), chat = null, busy = null, files = [];
function save() { if (!store.set("chats", chats)) notice("This browser's storage is full, so new messages are not being saved. Delete some chats to make room."); }
function open(c) { if (busy) busy.abort(); chat = c; draw(); list(); }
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
  if (!chat.msgs.length) { const e = el("div", "empty"); e.append(el("h1", "", "What can I help with?"), el("p", "muted", "The model runs on this computer. Nothing you type leaves it.")); log.append(e); }
  for (const m of chat.msgs) log.append(message(m));
  $("scroll").scrollTop = $("scroll").scrollHeight; meter();
}
function message(m) {
  const box = el("div", "msg " + m.role); m.box = undefined; Object.defineProperty(m, "box", { value: box, enumerable: false, configurable: true, writable: true });
  if (m.role === "user") { box.textContent = m.content; return box; }
  fill(m); return box;
}
function fill(m, live) {  // (re)draws a reply; cheap enough to do a few times a second
  const box = m.box, old = box.querySelector("details"); box.replaceChildren();
  if (m.think) { const d = el("details", "thought"), t = el("div", "", m.think); d.open = live && !m.content ? (old ? old.open : true) : old && m.touched ? old.open : false; d.append(el("summary", "", live && !m.content ? "Thinking…" : "Thoughts"), t); d.querySelector("summary").onclick = () => { m.touched = true; }; box.append(d); if (live) t.scrollTop = t.scrollHeight; }
  if (m.content) box.append(markdown(m.content));
  if (m.error) box.append(el("p", "error", m.error));
  const foot = el("div", "foot");
  if (live) foot.append(el("span", "", m.note || ""));
  else {
    if (m.stats) foot.append(el("span", "", m.stats));
    if (m.content) { const c = el("button", "", "Copy"); c.type = "button"; c.onclick = () => copy(c, m.content); foot.append(c); }
    if (chat && m === chat.msgs[chat.msgs.length - 1]) { const r = el("button", "", "Try again"); r.type = "button"; r.onclick = () => { if (busy) return; chat.msgs.pop(); draw(); reply(); }; foot.append(r); }
  }
  box.append(foot);
}
async function copy(b, text) { try { await navigator.clipboard.writeText(text); b.textContent = "Copied"; } catch { b.textContent = "Could not copy"; } setTimeout(() => { b.textContent = "Copy"; }, 1500); }
$("log").onclick = e => { const b = e.target.closest("[data-copy]"); if (b) copy(b, b.closest(".code").querySelector("pre").textContent); };
function meter() { const u = [...chat.msgs].reverse().find(m => m.used); $("meter").textContent = u && state ? num(u.used) + " of " + num(state.context) + " tokens used" : ""; }

// ---------------------------------------------------------------- sending
function showFiles() {
  $("files").replaceChildren(...files.map(f => { const b = el("button", "btn small", f.name + "  ×"); b.type = "button"; b.setAttribute("aria-label", "Remove " + f.name); b.onclick = () => { files = files.filter(x => x !== f); showFiles(); }; return b; }));
}
async function addFiles(all) {
  for (const f of all) {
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
function grow() { input.style.height = "auto"; input.style.height = input.scrollHeight + 2 + "px"; }
input.oninput = grow;
input.onkeydown = e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!busy) $("composer").requestSubmit(); } };
$("composer").onsubmit = e => {
  e.preventDefault(); if (busy) { busy.abort(); return; }
  const text = input.value.trim(); if (!text && !files.length) return;
  const fenceFor = t => "`".repeat(Math.max(3, ...[...t.matchAll(/`+/g)].map(m => m[0].length + 1)));
  const content = [...files.map(f => "File: " + f.name + "\n" + fenceFor(f.text) + "\n" + f.text + "\n" + fenceFor(f.text)), text].filter(Boolean).join("\n\n");
  if (!chats.includes(chat)) { chat.title = (text || files[0].name).slice(0, 60); chats.unshift(chat); }
  files = []; showFiles(); input.value = ""; grow(); notice(""); chat.msgs.push({ role: "user", content }); draw(); list(); reply();
};

async function reply() {
  const c = chat, m = { role: "assistant", content: "", think: "" }, stop = new AbortController(), began = performance.now(); let dirty = true, timer = 0;
  const messages = [...(settings.system.trim() ? [{ role: "system", content: settings.system }] : []), ...c.msgs.filter(x => !x.error || x.content).map(x => ({ role: x.role, content: x.content }))];
  const body = { messages, stream: true, stream_options: { include_usage: true }, return_progress: true, chat_template_kwargs: { enable_thinking: settings.think } };
  if (settings.temp !== "") body.temperature = Number(settings.temp); if (settings.max !== "") body.max_tokens = Number(settings.max);
  c.msgs.push(m); busy = stop; $("send").textContent = "Stop"; $("log").append(message(m)); m.note = "Waiting…";
  const scroll = $("scroll"), show = () => { if (!dirty) return; dirty = false; const end = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 80; fill(m, true); if (end) scroll.scrollTop = scroll.scrollHeight; };
  timer = setInterval(show, 100); show(); scroll.scrollTop = scroll.scrollHeight;
  try {
    const r = await fetch("/v1/chat/completions", { method: "POST", headers: headers(), body: JSON.stringify(body), signal: stop.signal });
    if (!r.ok) { const v = await r.json().catch(() => ({})); throw new Error(r.status === 401 ? "This server needs an API key. Enter it under Settings." : v.error?.message || "HTTP " + r.status); }
    const reader = r.body.pipeThrough(new TextDecoderStream()).getReader(); let buf = "", done = false;
    while (!done) {
      const x = await reader.read(); if (x.done) break; buf += x.value;
      for (let k; (k = buf.indexOf("\n\n")) >= 0; buf = buf.slice(k + 2)) {
        const line = buf.slice(0, k); if (!line.startsWith("data: ")) continue; if (line === "data: [DONE]") { done = true; break; }
        const v = JSON.parse(line.slice(6)); dirty = true; if (v.error) throw new Error(v.error.message);
        if (v.prompt_progress) { const p = v.prompt_progress; m.note = "Reading, " + num(p.processed) + " of " + num(p.total) + " tokens"; }
        if (v.usage) m.used = v.usage.total_tokens;
        const ch = v.choices?.[0]; if (!ch) continue; const d = ch.delta;
        if (d.reasoning_content || d.content) { m.think += d.reasoning_content || ""; m.content += d.content || ""; m.note = "Writing…"; }
        if (v.timings) { const t = v.timings; m.stats = num(t.predicted_n) + " tokens" + (t.predicted_per_second ? " at " + one(t.predicted_per_second) + " tok/s" : "") + ", first token after " + secs(t.first_token_ms / 1000); if (ch.finish_reason === "length") m.stats += ", cut at the length limit"; }
      }
    }
    if (!done) throw new Error("The connection to the server was lost.");
  } catch (e) {
    if (e.name === "AbortError") m.stats = "Stopped after " + secs((performance.now() - began) / 1000); else m.error = e instanceof TypeError ? "Cannot reach the server. Is it still running?" : e.message;
  }
  clearInterval(timer); busy = null; $("send").textContent = "Send"; delete m.note; if (!m.think) delete m.think;
  if (chats.includes(c)) { save(); } if (c === chat) { const end = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 80; fill(m); if (end) scroll.scrollTop = scroll.scrollHeight; meter(); }
}

// ---------------------------------------------------------------- monitor
let state = null, samples = [], last = 0, seen = null, pane = "output", detail = null; const SPAN = 300;
const CHARTS = [["read", "Reading speed", "tok/s", num, 100], ["write", "Writing speed", "tok/s", one, 10], ["temp_c", "GPU temperature", "°C", num, 100], ["power_w", "GPU power", "W", num, 50]].map(([key, title, unit, f, low]) => {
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
function monitor() {
  const s = state, st = s.status, r = s.requests.find(q => q.state === "reading" || q.state === "writing"), cur = s.samples.length ? s.samples[s.samples.length - 1] : samples[samples.length - 1] || {};
  $("m-model").textContent = s.model; $("m-sub").textContent = [num(s.context) + " tokens of context", s.kv + " cache", s.draft ? "drafting " + s.draft + (s.draft > 1 ? " tokens" : " token") : "no drafting"].join(", ");
  $("load").hidden = s.state === "ready" || s.state === "loading"; $("unload").hidden = !$("load").hidden; $("unload").disabled = s.state !== "ready";
  $("t-now").textContent = s.state === "loading" ? "Loading" : s.state !== "ready" ? (s.state === "failed" ? "Stopped by an error" : "Not loaded") : r ? (r.state === "reading" ? "Reading" : "Writing") : "Idle";
  $("t-now-bar").hidden = !(r && r.state === "reading"); if (r && r.state === "reading") bar("t-now-bar", r.at / r.prompt);
  $("t-now-note").textContent = s.state === "loading" ? secs(s.loading_s) + " so far" : r ? (r.state === "reading" ? num(r.at) + " of " + num(r.prompt) + " tokens" : num(r.made) + " tokens written") + (s.queued ? ", " + s.queued + " waiting" : "") : "";
  const on = s.state === "ready", used = on ? (r ? (r.state === "reading" ? r.at : r.prompt + (r.made || 0)) : st.pos) || 0 : 0;
  $("t-ctx").textContent = on ? num(used) : "–"; bar("t-ctx-bar", used / s.context); $("t-ctx-note").textContent = on ? "of " + num(s.context) + (st.marks ? ", " + st.marks + (st.marks > 1 ? " checkpoints" : " checkpoint") + " to go back to" : "") + (st.parked ? ". " + st.parked + (st.parked > 1 ? " other chats" : " other chat") + " kept in RAM" : "") : "";
  $("t-mem").textContent = cur.vram_used_gib ? one(cur.vram_used_gib) + " GiB" : on ? one(st.vram_gib) + " GiB" : "–"; bar("t-mem-bar", cur.vram_gib ? cur.vram_used_gib / cur.vram_gib : 0);
  $("t-mem-note").textContent = on ? "Experts " + one(st.experts_gib) + ", cache and work space " + one(st.runtime_gib) + ", rest of the model " + one(st.dense_gib) : "";
  const inV = on ? st.experts - st.experts_in_ram : 0; $("t-exp").textContent = on && st.experts ? (100 * inV / st.experts).toFixed(1) + "%" : "–"; bar("t-exp-bar", on ? inV / st.experts : 0); $("t-exp-note").textContent = on ? num(st.experts_in_ram) + " of " + num(st.experts) + " in system RAM" : "";
  for (const c of CHARTS) if (c.hover === null) plot(c);
  $("r-none").hidden = s.requests.length > 0; $("r-table").hidden = !s.requests.length; const focus = document.activeElement?.dataset?.id;
  $("r-table").tBodies[0].replaceChildren(...s.requests.slice(0, 50).map(q => {
    const tr = el("tr"), t = q.timings || {}, live = !["completed", "error", "cancelled"].includes(q.state), td = (v, c) => tr.append(el("td", c, v)); td(new Date(q.t * 1000).toLocaleTimeString()); td(q.state[0].toUpperCase() + q.state.slice(1) + (q.finish === "tool_calls" ? ", tool call" : q.finish === "length" ? ", length limit" : ""));
    if (q.error) { const e = el("td", "error-text", q.error); e.colSpan = 7; tr.append(e); }
    else { td(num(q.prompt), "n"); td(num(q.cached), "n"); td(num(t.prompt_per_second), "n"); td(t.first_token_ms ? secs(t.first_token_ms / 1000) : "–", "n"); td(num(q.made), "n"); td(one(t.predicted_per_second), "n"); td(secs(live ? s.now - q.t : q.took), "n"); }
    const b = el("button", "btn small", "View"), last_ = el("td"); b.dataset.id = q.id; b.onclick = () => look(q.id); last_.append(b); tr.append(last_); return tr;
  })); if (focus) document.querySelector(`[data-id="${CSS.escape(focus)}"]`)?.focus({ preventScroll: true });
  $("c-url").textContent = location.origin + "/v1"; $("c-model").textContent = s.model;
}
async function look(id) { seen = id; try { detail = await api("/api/requests/" + encodeURIComponent(id)); } catch (e) { notice(e.message); return; } showDetail(); $("r-detail").scrollIntoView({ block: "nearest" }); }
function showDetail() { $("r-detail").hidden = !detail; if (!detail) return; $("d-title").textContent = new Date(detail.t * 1000).toLocaleTimeString() + "  " + detail.path; $("d-in").setAttribute("aria-pressed", pane === "input"); $("d-out").setAttribute("aria-pressed", pane === "output"); $("d-text").textContent = detail[pane] || "Nothing yet"; }
$("d-in").onclick = () => { pane = "input"; showDetail(); }; $("d-out").onclick = () => { pane = "output"; look(seen); }; $("d-close").onclick = () => { detail = null; showDetail(); };
$("load").onclick = () => api("/api/engine/start", {}).then(poll, e => notice(e.message));
$("unload").onclick = () => { $("unload").disabled = true; api("/api/engine/stop", {}).then(poll, e => notice(e.message)); };

let pollTimer = 0, polling = false;
async function poll() {
  if (polling) return; polling = true; clearTimeout(pollTimer);
  try {
    const s = await api("/api/state?since=" + (last ? last.toFixed(2) : 0)); if (state && s.now < last) samples = []; state = s; samples.push(...s.samples); if (samples.length > 900) samples = samples.slice(-900); if (samples.length) last = samples[samples.length - 1].t;
    if (pageError.startsWith("Cannot reach") || pageError.startsWith("This server needs")) pageError = "";
    const now = s.samples[s.samples.length - 1], r = s.requests.find(q => q.state === "writing" || q.state === "reading"); $("pill").dataset.state = s.state === "loading" ? "wait" : s.state;
    $("pill-text").textContent = s.state === "loading" ? "Loading the model, " + secs(s.loading_s) : s.state === "failed" ? "Engine stopped" : s.state === "stopped" ? "Not loaded" : r && now ? (r.state === "reading" ? "Reading, " + num(now.read) : "Writing, " + one(now.write)) + " tok/s" : "Ready";
    showNotice(); if (chat) meter(); if (!$("monitor").hidden) monitor();
  } catch (e) { $("pill").dataset.state = "failed"; $("pill-text").textContent = "No connection"; notice(e instanceof TypeError ? "Cannot reach the server. Is it still running?" : e.message); }
  polling = false; pollTimer = setTimeout(poll, document.hidden ? 5000 : 1000);
}
addEventListener("visibilitychange", () => { if (!document.hidden) poll(); });
addEventListener("resize", () => { if (state && !$("monitor").hidden) CHARTS.forEach(plot); });
fresh(); if (location.pathname === "/monitor") tab("monitor"); poll();
