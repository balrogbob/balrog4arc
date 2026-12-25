"use strict";
// The Audio tab: songs from the music model, and speech from the omni model. The settings of the music model are Studio() in app.js.
const Sounds = (() => {
  let can = null, work = null;
  const at = id => document.getElementById(id), fields = { "m-seconds": "duration", "m-bpm": "bpm", "m-beats": "time_signature", "m-seed": "seed" };
  const fill = (id, rows, none) => { const old = at(id).value; at(id).replaceChildren(...(none ? [pick("", none)] : []), ...rows.map(([v, t]) => pick(v, t))); at(id).value = old; if (at(id).selectedIndex < 0) at(id).selectedIndex = 0; };
  const say = (id, text) => { at(id).textContent = text; at(id).hidden = !text; };
  function kind() {
    const both = can.music && can.voice; at("a-kinds").hidden = !both; const voice = both ? at("a-voice").checked : !can.music;
    at("m-form").hidden = voice; at("t-form").hidden = !voice;
  }
  function notes() {
    const plan = at("m-plan").checked; at("m-lyrics-box").hidden = at("m-quiet").checked; at("m-enhance").disabled = !plan;
    at("m-plan-note").textContent = !can?.music ? "" : !can.music.planner ? "The song planner is not set up: see Audio model. Whatever you leave open stays open, and a song has 60 seconds unless you say otherwise."
      : plan ? "It chooses what you leave open and sketches the melody. Songs hold together better, but take longer to make." : "Quicker. Whatever you leave open stays open, and a song has 60 seconds unless you say otherwise.";
  }
  async function show() {
    try { can = await api("/api/audio"); } catch (e) { say("m-error", e.message); return; }
    if (can.music) {
      fill("m-key", can.music.keys.map(k => [k, k.replace("#", "♯").replace(/^([A-G])b/, "$1♭")]), "Automatic"); fill("m-beats", can.music.beats.map(b => [b, b]), "Automatic"); fill("m-language", Object.entries(can.music.languages), "Automatic");
      at("m-plan").disabled = !can.music.planner; at("m-plan").checked = can.music.planner && store.get("plan-songs", true);
    }
    if (can.voice) fill("t-voice", can.voice.voices.map(v => [v, v[0].toUpperCase() + v.slice(1)]));
    kind(); notes();
  }
  const time = s => Math.floor(s / 60) + ":" + String(Math.round(s % 60)).padStart(2, "0");
  // A card with a player. s: { blob, name, title, facts, text, more: [buttons], other(format): the same in another format }
  function card(s) {
    const box = el("article", "track"), play = el("audio"), row = el("div", "row"), src = URL.createObjectURL(s.blob), save = el("a", "btn small", "Download WAV"); play.controls = true; play.src = src; play.preload = "metadata"; play.setAttribute("aria-label", s.title);
    save.href = src; save.download = s.name + ".wav"; row.append(save);
    if (s.other && can.formats.includes("mp3")) {
      const b = el("button", "btn small", "Download MP3"); b.type = "button"; row.append(b);
      b.onclick = async () => { b.disabled = true; try { const a = el("a"), u = URL.createObjectURL(await s.other("mp3")); a.href = u; a.download = s.name + ".mp3"; a.click(); setTimeout(() => URL.revokeObjectURL(u), 60000); } catch (e) { toast(e.message); } b.disabled = false; };
    }
    row.append(...s.more); const drop = el("button", "btn small", "Remove"); drop.type = "button"; drop.onclick = () => { play.pause(); box.remove(); URL.revokeObjectURL(src); }; row.append(drop);
    box.append(el("p", "track-name", s.title), play, el("p", "muted small", s.facts), row);
    if (s.text) { const d = el("details"); d.append(el("summary", "small", "Description and lyrics"), el("pre", "", s.text)); box.append(d); }
    at("a-out").prepend(box);
  }
  async function file(url, options) {
    const r = await fetch(url, { headers: headers(), ...options });
    if (!r.ok) { const v = await r.json().catch(() => ({})); throw new Error(r.status === 401 ? "This server needs an API key. Enter it under Settings on the Chat tab." : v.error?.message || "HTTP " + r.status); }
    return r;
  }
  async function make(body, signal, step) {  // returns what the last event says about the song
    const r = await file("/v1/audio/music", { method: "POST", body: JSON.stringify(body), signal }), reader = r.body.pipeThrough(new TextDecoderStream()).getReader(); let buf = "", song = null;
    while (true) {
      const x = await reader.read(); if (x.done) throw new Error("The connection to the server was lost."); buf += x.value;
      for (let k; (k = buf.indexOf("\n\n")) >= 0; buf = buf.slice(k + 2)) {
        const line = buf.slice(0, k); if (!line.startsWith("data: ")) continue; if (line === "data: [DONE]") return song;
        const v = JSON.parse(line.slice(6)); if (v.error) throw new Error(v.error.message); if (v.type === "music.progress") step(v); if (v.type === "music.completed") song = v;
      }
    }
  }
  const PARTS = { plan: ["Planning", 0, .1], sketch: ["Sketching the melody", .1, .75], step: ["Making the music", .75, .9], decode: ["Turning it into sound", .9, 1] };
  const failed = e => e.name === "AbortError" ? "" : e instanceof TypeError ? "Cannot reach the server. Is it still running?" : e.message;
  at("m-form").onsubmit = async e => {
    e.preventDefault(); if (work) return work.abort(); if (!can?.music) return; say("m-error", "");
    const body = { prompt: at("m-prompt").value.trim(), lyrics: at("m-quiet").checked ? "" : at("m-lyrics").value.trim(), planner: at("m-plan").checked, enhance: at("m-enhance").checked, stream: true };
    if (!body.prompt) { say("m-error", "Describe the music first."); at("m-prompt").focus(); return; }
    if (!body.lyrics && !at("m-quiet").checked) { say("m-error", "Write some lyrics, or tick “Instrumental”."); at("m-lyrics").focus(); return; }
    for (const [id, k] of Object.entries(fields)) if (at(id).value !== "") body[k] = Number(at(id).value);
    for (const k of ["key", "language"]) if (at("m-" + k).value) body[k] = at("m-" + k).value;
    const stop = work = new AbortController(), begun = performance.now(), bar = at("m-bar"); let words = "Waiting for its turn", done = false, moving = false; at("m-go").textContent = "Stop"; bar.hidden = false; bar.firstElementChild.style.width = "0%";
    const tick = setInterval(() => { at("m-note").textContent = (state?.state === "loading" && !moving ? "Loading the model" : words) + ", " + secs((performance.now() - begun) / 1000); }, 200);
    try {
      const v = await make(body, stop.signal, p => { const [name, from, to] = PARTS[p.part] || PARTS.step; moving = true; words = name; bar.firstElementChild.style.width = (from + (p.of ? p.at / p.of : .5) * (to - from)) * 100 + "%"; });
      if (!v) throw new Error("The server sent no song."); words = "Fetching the song"; const blob = await (await file(v.url, { signal: stop.signal })).blob(), t = v.timings;
      const again = el("button", "btn small", "Use this seed"); again.type = "button"; again.onclick = () => { at("m-seed").value = v.seed; at("m-seed").closest("details").open = true; };
      card({ blob, name: "song-" + v.seed, title: body.prompt, more: [again], other: async f => (await file(v.url + "?format=" + f)).blob(), text: (v.caption !== body.prompt ? v.caption + "\n\n" : "") + (body.lyrics || "Instrumental"),
        facts: [time(v.duration), v.bpm && v.bpm + " bpm", v.key, v.time_signature && v.time_signature + " beats to the bar", body.lyrics && can.music.languages[v.language], "seed " + v.seed, "made in " + secs(t.plan_s + t.prompt_s + t.steps_s + t.decode_s)].filter(Boolean).join(" · ") });
      done = true; at("a-none").textContent = "Songs are not stored anywhere: download the ones you want to keep before you close this page.";
    } catch (x) { say("m-error", failed(x)); }
    clearInterval(tick); work = null; bar.hidden = true; at("m-go").textContent = "Make song"; at("m-note").textContent = stop.signal.aborted ? "Stopped" : done ? "Done in " + secs((performance.now() - begun) / 1000) : "";
  };
  at("t-form").onsubmit = async e => {
    e.preventDefault(); const text = at("t-text").value.trim(), voice = at("t-voice").value; say("t-error", ""); if (!text) { say("t-error", "Write what to say first."); at("t-text").focus(); return; }
    at("t-go").disabled = true; at("t-note").textContent = "Speaking…"; const ask = f => file("/v1/audio/speech", { method: "POST", body: JSON.stringify({ input: text, voice, response_format: f }) });
    try { card({ blob: await (await ask("wav")).blob(), name: "speech", title: text.length > 200 ? text.slice(0, 200) + "…" : text, facts: at("t-voice").selectedOptions[0].textContent + " voice", more: [], text: "" }); } catch (x) { say("t-error", failed(x)); }
    at("t-go").disabled = false; at("t-note").textContent = "";
  };
  for (const id of ["a-music", "a-voice"]) at(id).onchange = kind;
  at("m-quiet").onchange = notes; at("m-plan").onchange = () => { store.set("plan-songs", at("m-plan").checked); notes(); };
  return { show };
})();
