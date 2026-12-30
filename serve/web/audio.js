"use strict";
// The Audio tab: songs from the music model, and speech from the omni model. The settings of the music model are Studio() in app.js.
const Sounds = (() => {
  let can = null, work = null;
  const at = id => document.getElementById(id), fields = { "m-seconds": "duration", "m-bpm": "bpm", "m-beats": "time_signature", "m-seed": "seed" };
  const choices = (id, rows, none) => { const old = at(id).value; at(id).replaceChildren(...(none ? [pick("", none)] : []), ...rows.map(([v, t]) => pick(v, t))); at(id).value = old; if (at(id).selectedIndex < 0) at(id).selectedIndex = 0; };
  const say = (id, text) => { at(id).textContent = text; at(id).hidden = !text; };
  function kind() {
    const both = can.music && (can.voice || can.speech); at("a-kinds").hidden = !both; const voice = both ? at("a-voice").checked : !can.music, own = voice && !!can.speech;
    at("m-form").hidden = voice; at("t-form").hidden = !voice || own; at("s-form").hidden = at("s-made").hidden = !own; at("a-made").hidden = own;
  }
  // The finer settings, as the server lists them (SETTINGS in music.py). They are kept in this browser and count for songs in chats, too; those left at the usual value are not sent.
  // app.js, which has `store`, is loaded after this file: nothing here may use it before the page is up.
  function carried() { const old = { planner_guidance: store.get("song-follows", 2), planner_temperature: store.get("song-freedom", .85) }; if (old.planner_guidance === 2) delete old.planner_guidance; if (old.planner_temperature === .85) delete old.planner_temperature; store.set("song-settings", old); return old; }  // from the first two sliders
  const chosen = () => store.get("song-settings", null) ?? carried(), values = s => chosen()[s.name] ?? s.usual;
  const meant = (s, plan, quality, job = "write") => s.needs === "planner" ? (job === "write" ? plan : s.name === "sketch_strength" && job === "cover") : s.needs === "full" ? quality === "full" : true;
  function tune(plan, quality, job) {
    const out = {}; for (const s of can?.music?.settings || []) { const v = values(s); if (v !== s.usual && meant(s, plan, quality, job)) out[s.name] = s.name === "steps" && quality !== "full" ? Math.min(v, 20) : v; }
    if (!out.variation) delete out.variation_seed; return out;
  }
  const shown = s => { const v = values(s); return s.of ? s.of.find(o => o[0] === v)?.[1] : typeof v === "number" && s.step < 1 ? v.toFixed(s.step < .1 ? 2 : 1) : String(v); };
  function build() {
    for (const [group, id] of [["main", "m-tune"], ["more", "m-tune-more"], ["expert", "m-tune-expert"]]) at(id).replaceChildren(...(can.music.settings || []).filter(s => s.group === group).map(s => {
      const label = el("label"), name = el("span", "", s.label), slide = "step" in s && (s.hi - s.lo) / s.step <= 200, input = el(s.of ? "select" : "input"); label.title = s.help; label.dataset.setting = s.name; let read = () => input.value.trim() || s.usual;
      if (s.of) { input.className = "btn"; input.replaceChildren(...s.of.map(([v, t]) => pick(v, t))); input.value = values(s); }
      else if (s.usual === true || s.usual === false) { input.type = "checkbox"; input.checked = values(s); label.className = "check"; read = () => input.checked; }
      else if ("step" in s) { input.type = slide ? "range" : "number"; input.min = s.lo; input.max = s.hi; input.step = s.step; input.value = values(s); read = () => input.value === "" || !Number.isFinite(Number(input.value)) ? s.usual : Math.min(s.hi, Math.max(s.lo, Number(input.value))); }
      else { input.type = "text"; input.maxLength = 4000; input.value = values(s); }
      input[slide ? "oninput" : "onchange"] = () => { const all = { ...chosen() }, v = read(); if (v === s.usual) delete all[s.name]; else all[s.name] = v; store.set("song-settings", all); tuned(); };
      if (label.className) label.append(input, name); else label.append(name, input); if (slide) name.append(": ", el("b")); return label;
    }));
    tuned();
  }
  function tuned() {
    if (!can?.music) return; const plan = at("m-plan").checked, quality = quality_now();
    for (const s of can.music.settings || []) { const l = document.querySelector(`[data-setting="${s.name}"]`), b = l?.querySelector("b"); if (!l) continue; l.hidden = !meant(s, plan, quality, at("m-task").value || "write") || (s.name === "variation_seed" && !values(({ name: "variation", usual: 0 }))); if (b) b.textContent = shown(s) + (values(s) === s.usual ? " (usual)" : ""); }
    at("m-tune-usual").hidden = !Object.keys(chosen()).length; at("m-expert").hidden = !(can.music.settings || []).length;
  }
  const quality_now = () => can?.music ? both() ? at("m-quality").value : can.music.qualities[0] : "fast";
  // ---------------------------------------------------------------- from a recording
  let source = null;  // { blob, name, id: of a song that the server still has }
  const task = () => at("m-task").value || "write", needs = (...names) => names.includes(task());
  function tasks() {
    const all = can.music.tasks || [], full = can.music.qualities.includes("full"); choices("m-task", all.map(t => [t.name, t.label + (t.full && !full ? " (needs the full music model)" : "")]), "A new song"); at("m-task").options[0].value = "write"; if (at("m-task").selectedIndex < 1) at("m-task").value = "write";
    for (const o of at("m-task").options) o.disabled = !full && !!all.find(t => t.name === o.value)?.full; at("m-task").parentElement.hidden = !all.length;
    choices("m-track", Object.entries(can.music.tracks || {})); if (!at("m-band").children.length) at("m-band").append(...Object.entries(can.music.tracks || {}).map(([v, t]) => { const l = el("label", "check"), i = el("input"); i.type = "checkbox"; i.value = v; l.append(i, " " + t); return l; })); work_shown();
  }
  function work_shown() {
    const t = (can?.music?.tasks || []).find(t => t.name === task()); at("m-work").hidden = !t; at("m-work-note").textContent = t?.help || ""; const show = (id, ...names) => { at(id).hidden = !needs(...names); };
    show("m-track-box", "extract", "add"); show("m-band-box", "complete"); show("m-part-box", "repaint"); show("m-fresh-box", "repaint"); show("m-close-box", "cover"); show("m-raw-box", "cover"); show("m-mix-box", "add"); show("m-old-box", "reword");
    if (t?.full && both()) at("m-quality").value = "full"; at("m-quality").disabled = !!t?.full; at("m-plan-box").hidden = at("m-plan-note").hidden = !!t; at("m-seconds").disabled = !!t; at("m-hear").hidden = !can?.music?.planner; at("m-hear").disabled = !source;
    at("m-prompt-label").textContent = { cover: "The new style", repaint: "What the part sounds like (best: the whole song)", extract: "Description (optional)", add: "What it sounds like (optional)", complete: "What the band sounds like", reword: "What it shall become" }[task()] || "What the music sounds like"; for (const n of ["fresh", "close"]) at(`m-${n}-now`).textContent = Number(at("m-" + n).value).toFixed(2); tuned(); notes();
  }
  function choose(s) {
    source = s; const p = at("m-source-play"); if (p.src) URL.revokeObjectURL(p.src); p.removeAttribute("src"); p.hidden = !s; at("m-source-name").hidden = !s; if (s) { p.src = URL.createObjectURL(s.blob); at("m-source-name").textContent = s.name; } at("m-hear").disabled = !s; at("m-hear-note").textContent = "";
  }
  const base64 = blob => new Promise((yes, no) => { const r = new FileReader(); r.onload = () => yes(r.result.slice(r.result.indexOf(",") + 1)); r.onerror = () => no(new Error("The file could not be read.")); r.readAsDataURL(blob); });
  // A sound for a request: by its id if the server still has it, as the file if the server can read it, else as WAV made here.
  async function sent(s) {
    if (s.id && await api("/v1/audio/music/" + s.id + "/about").catch(() => null)) return s.id;
    let blob = s.blob; if (blob.type !== "audio/wav" && !(can.formats.includes("mp3") && blob.size < 40e6)) { if (typeof Wave === "undefined") throw new Error("This page cannot read the recording."); blob = Mend.wav(await Wave.decode(blob)); }
    if (blob.size > 46e6) throw new Error("This recording is too large to send: as WAV, up to about 4 minutes are possible. Send it as MP3 or FLAC, or cut it first."); return base64(blob);
  }
  // Opens the form with a song from a card or from the waveform editor. part: [from, to] in seconds
  function rework(s, what, part) {
    if (!can?.music) return toast("The music model is not available."); if (typeof tab === "function") tab("audio"); at("a-music").checked = true; kind(); if (at("m-task").querySelector(`option[value="${what}"]`)?.disabled) what = "cover"; at("m-task").value = what; choose(s); if (part) { at("m-from").value = part[0].toFixed(2); at("m-to").value = part[1].toFixed(2); }
    if (s.prompt) at("m-prompt").value = at("m-old").value = s.prompt; if (s.lyrics !== undefined) { at("m-lyrics").value = at("m-old-lyrics").value = s.lyrics; at("m-quiet").checked = !s.lyrics; } work_shown(); at("m-form").scrollIntoView({ block: "start" }); at("m-task").focus();
  }
  async function listen(s, signal) { return (await file("/v1/audio/music/describe", { method: "POST", body: JSON.stringify({ source: await sent(s) }), signal })).json(); }
  at("m-task").onchange = work_shown; at("m-fresh").oninput = at("m-close").oninput = () => { for (const n of ["fresh", "close"]) at(`m-${n}-now`).textContent = Number(at("m-" + n).value).toFixed(2); };
  at("m-source").onchange = () => { const f = at("m-source").files[0]; if (f) choose({ blob: f, name: f.name }); };
  at("m-hear").onclick = async () => {
    const b = at("m-hear"), note = at("m-hear-note"); if (!source) return; b.disabled = true; note.textContent = "Listening, this can take a minute…"; say("m-error", "");
    try { const v = await listen(source), old = task() === "reword"; at(old ? "m-old" : "m-prompt").value = v.caption || ""; const sung = v.lyrics && !/^\[instrumental\]$/i.test(v.lyrics.trim()); at(old ? "m-old-lyrics" : "m-lyrics").value = sung ? v.lyrics : ""; if (!old) at("m-quiet").checked = !sung; if (old && !at("m-lyrics").value) at("m-lyrics").value = sung ? v.lyrics : "";
      if (v.bpm) at("m-bpm").value = v.bpm; if (v.key) at("m-key").value = v.key; if (v.time_signature) at("m-beats").value = v.time_signature; if (v.language) at("m-language").value = v.language; note.textContent = "Done. Words it heard can be wrong: check the lyrics."; notes(); } catch (e) { note.textContent = ""; say("m-error", failed(e)); }
    b.disabled = !source;
  };
  async function work_of(body) {  // adds what the form says about recordings
    const like = at("m-like").files[0], t = task(); if (like) body.sound_like = await sent({ blob: like }); if (t === "write") return; if (!source) throw new Error("Choose a recording first."); body.task = t; body.source = await sent(source); const num = (id, k) => { if (at(id).value !== "") body[k] = Number(at(id).value); };
    if (needs("extract", "add")) body.tracks = [at("m-track").value]; if (t === "complete") body.tracks = [...at("m-band").querySelectorAll("input:checked")].map(i => i.value); if (t === "add") body.mix = at("m-mix").checked; if (t === "cover") { num("m-close", "closeness"); if (at("m-raw").checked) body.cover_from = "sound"; } if (t === "repaint") { num("m-from", "start"); num("m-to", "end"); num("m-fresh", "strength"); }
    if (t === "reword") { body.source_prompt = at("m-old").value.trim(); body.source_lyrics = at("m-old-lyrics").value.trim(); num("m-edit-from", "edit_start"); num("m-edit-to", "edit_end"); } for (const k of ["duration", "planner", "enhance"]) delete body[k];
  }
  function notes() {
    const plan = at("m-plan").checked; at("m-lyrics-box").hidden = at("m-quiet").checked; at("m-enhance").disabled = !plan; tuned();
    at("m-plan-note").textContent = !can?.music ? "" : !can.music.planner ? "The song planner is not set up: see Audio model. Whatever you leave open stays open, and a song has 60 seconds unless you say otherwise."
      : plan ? "It chooses what you leave open and sketches the melody. Songs hold together better, but take longer to make." : "Quicker. Whatever you leave open stays open, and a song has 60 seconds unless you say otherwise.";
  }
  const both = () => can?.music?.qualities.length > 1;
  async function show() {
    try { can = await api("/api/audio"); } catch (e) { say("m-error", e.message); return; }
    if (can.music) {
      choices("m-key", can.music.keys.map(k => [k, k.replace("#", "♯").replace(/^([A-G])b/, "$1♭")]), "Automatic"); choices("m-beats", can.music.beats.map(b => [b, b]), "Automatic"); choices("m-language", Object.entries(can.music.languages), "Automatic");
      at("m-plan").disabled = !can.music.planner; at("m-plan").checked = can.music.planner && store.get("plan-songs", true);
      at("m-quality-box").hidden = !both(); at("m-quality").value = store.get("song-quality", "fast"); at("m-clean").checked = store.get("clean-songs", true); build(); tasks();
    }
    if (can.voice) choices("t-voice", can.voice.voices.map(v => [v, v[0].toUpperCase() + v.slice(1)]));
    if (store.get("audio-kind", "music") === "voice") at("a-voice").checked = true; Speech.show(can.speech); kind(); notes();
  }
  const time = s => Math.floor(s / 60) + ":" + String(Math.round(s % 60)).padStart(2, "0");
  // A card with a player. s: { src, name, kind: "wav" or "mp3", title, facts, text }
  function player(s) {
    const box = el("article", "track"), play = el("audio"), row = el("div", "row"), save = el("a", "btn small", "Download " + s.kind.toUpperCase()); play.controls = true; play.src = s.src; play.preload = "metadata"; play.setAttribute("aria-label", s.title);
    save.href = s.src; save.download = s.name + "." + s.kind; row.append(save); box.append(el("p", "track-name", s.title), play, el("p", "muted small", s.facts), row);
    if (s.text) { const d = el("details"); d.append(el("summary", "small", s.what || "Description and lyrics"), el("pre", "", s.text)); box.append(d); }
    return { box, play, row };
  }
  // The same on the Audio tab. s: also { blob, more: [buttons], other(format): the same in another format }
  function card(s) {
    const src = URL.createObjectURL(s.blob), { box, play, row } = player({ ...s, src, kind: "wav" });
    if (s.other && can.formats.includes("mp3")) {
      const b = el("button", "btn small", "Download MP3"); b.type = "button"; row.append(b);
      b.onclick = async () => { b.disabled = true; try { const a = el("a"), u = URL.createObjectURL(await s.other("mp3")); a.href = u; a.download = s.name + ".mp3"; a.click(); setTimeout(() => URL.revokeObjectURL(u), 60000); } catch (e) { toast(e.message); } b.disabled = false; };
    }
    if (typeof Wave !== "undefined") row.append(Wave.opener(box, () => s.blob, { name: s.name, remake: can.music?.tasks && ((blob, part, changed) => rework({ ...s, blob, id: changed ? null : s.id, name: s.title }, "repaint", part)), keepText: "Keep as its own song", keep: (blob, notes) => { card({ blob, name: s.name + "-edited", title: s.title + " (edited)", more: [], text: s.text, facts: notes.join(" · ") }); toast("The edited song is at the top."); } }));
    if (can.music?.tasks) { const b = el("button", "btn small", "Use as recording"); b.type = "button"; b.title = "For a cover, a longer version, another instrument and more"; b.onclick = () => rework({ ...s, name: s.title }, task() === "write" ? "cover" : task()); row.append(b); }
    row.append(...s.more); const drop = el("button", "btn small", "Remove"); drop.type = "button"; drop.onclick = () => { play.pause(); box.remove(); URL.revokeObjectURL(src); }; row.append(drop); at("a-out").prepend(box);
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
  const PARTS = { listen: ["Listening to the recording", 0, .1], lyrics: ["Writing down the lyrics", .5, 1], load: ["Loading the other music model", 0, 0], plan: ["Planning", 0, .1], sketch: ["Sketching the melody", .1, .75], step: ["Making the music", .75, .9], decode: ["Turning it into sound", .9, 1] };
  const facts = (v, sung) => [v.task && (can.music.tasks || []).find(t => t.name === v.task)?.label.split(/[:,]/)[0], time(v.duration), v.tries > 1 && v.tries + " seeds tried", v.doubt && { copy: "seems to be only a copy of the recording: try another seed", made_up: "seems to be partly made up: try another seed" }[v.doubt], v.bpm && v.bpm + " bpm", v.key, v.time_signature && v.time_signature + " beats per bar", sung && can.music.languages[v.language], v.quality === "full" && "full quality", v.clicks_removed > 0 && v.clicks_removed + (v.clicks_removed === 1 ? " click" : " clicks") + " removed", ...Object.entries(v.settings || {}).map(([k, x]) => { const s = can.music.settings?.find(s => s.name === k); return s && s.label.toLowerCase() + " " + (x === true ? "on" : x === false ? "off" : x); }), v.description_cut > 0 && "the description was too long: its end was cut off, and tempo, key and length with it", "seed " + v.seed, "made in " + secs(v.timings.plan_s + v.timings.prompt_s + v.timings.steps_s + v.timings.decode_s)].filter(Boolean).join(" · ");
  const words = (v, prompt, lyrics) => (v.caption !== prompt ? v.caption + "\n\n" : "") + (lyrics || "Instrumental");
  const failed = e => e.name === "AbortError" ? "" : e instanceof TypeError ? "Cannot reach the server. Is it still running?" : e.message;
  at("m-form").onsubmit = async e => {
    e.preventDefault(); if (work) return work.abort(); if (!can?.music) return; say("m-error", "");
    const body = { prompt: at("m-prompt").value.trim(), lyrics: at("m-quiet").checked ? "" : at("m-lyrics").value.trim(), planner: at("m-plan").checked, enhance: at("m-enhance").checked, remove_clicks: at("m-clean").checked, stream: true, ...tune(at("m-plan").checked, quality_now(), task()) };
    const free = needs("repaint", "extract", "add", "complete"); if (!body.prompt && !free) { say("m-error", "Describe the music first."); at("m-prompt").focus(); return; }
    if (!body.lyrics && !at("m-quiet").checked && !needs("extract", "add", "complete")) { say("m-error", "Write some lyrics, or tick “Instrumental”."); at("m-lyrics").focus(); return; }
    if (both()) body.quality = at("m-quality").value;
    for (const [id, k] of Object.entries(fields)) if (at(id).value !== "") body[k] = Number(at(id).value);
    for (const k of ["key", "language"]) if (at("m-" + k).value) body[k] = at("m-" + k).value;
    const stop = work = new AbortController(), begun = performance.now(), bar = at("m-bar"); let doing = "Waiting for its turn", done = false, moving = false; at("m-go").textContent = "Stop"; bar.hidden = false; bar.firstElementChild.style.width = "0%";
    const takes = Math.min(10, Math.max(1, Math.round(Number(at("m-takes").value)) || 1)), first = body.seed; let take = 1;
    const tick = setInterval(() => { at("m-note").textContent = (takes > 1 ? `Take ${take} of ${takes}: ` : "") + (state?.state === "loading" && !moving ? "Loading the model" : doing) + ", " + secs((performance.now() - begun) / 1000); }, 200);
    try { await work_of(body); for (; take <= takes; take++) {
      doing = "Waiting for its turn"; moving = false; if (first !== undefined) body.seed = (first + take - 1) % 4294967296;
      const v = await make(body, stop.signal, p => { const [name, from, to] = PARTS[p.part] || PARTS.step; moving = true; doing = name; bar.firstElementChild.style.width = (from + (p.of ? p.at / p.of : .5) * (to - from)) * 100 + "%"; });
      if (!v) throw new Error("The server sent no song."); doing = "Fetching the song"; const blob = await (await file(v.url, { signal: stop.signal })).blob();
      const again = el("button", "btn small", "Use this seed"); again.type = "button"; again.onclick = () => { at("m-seed").value = v.seed; at("m-seed").closest("details").open = true; };
      card({ blob, name: "song-" + v.seed, title: body.prompt || at("m-task").selectedOptions[0].textContent, prompt: body.prompt, lyrics: body.lyrics, id: v.id, more: [again], other: async f => (await file(v.url + "?format=" + f)).blob(), text: words(v, body.prompt, body.lyrics), facts: facts(v, body.lyrics) });
      done = true; at("a-none").textContent = "Songs are not stored anywhere: download the ones you want to keep before you close this page.";
    } } catch (x) { say("m-error", failed(x)); }
    clearInterval(tick); work = null; bar.hidden = true; at("m-go").textContent = "Make song"; at("m-note").textContent = stop.signal.aborted ? "Stopped" : done ? "Done in " + secs((performance.now() - begun) / 1000) : "";
  };
  at("t-form").onsubmit = async e => {
    e.preventDefault(); const text = at("t-text").value.trim(), voice = at("t-voice").value; say("t-error", ""); if (!text) { say("t-error", "Write what to say first."); at("t-text").focus(); return; }
    at("t-go").disabled = true; at("t-note").textContent = "Speaking…"; const ask = f => file("/v1/audio/speech", { method: "POST", body: JSON.stringify({ input: text, voice, response_format: f }) });
    try { card({ blob: await (await ask("wav")).blob(), name: "speech", title: text.length > 200 ? text.slice(0, 200) + "…" : text, facts: at("t-voice").selectedOptions[0].textContent + " voice", more: [], text: "" }); } catch (x) { say("t-error", failed(x)); }
    at("t-go").disabled = false; at("t-note").textContent = "";
  };
  for (const id of ["a-music", "a-voice"]) at(id).onchange = () => { store.set("audio-kind", at("a-voice").checked ? "voice" : "music"); kind(); };
  at("m-raw").onchange = work_shown; at("m-quality").onchange = () => { store.set("song-quality", at("m-quality").value); tuned(); }; at("m-clean").onchange = () => store.set("clean-songs", at("m-clean").checked);
  at("m-tune-usual").onclick = () => { store.set("song-settings", {}); build(); };
  at("m-quiet").onchange = notes; at("m-plan").onchange = () => { store.set("plan-songs", at("m-plan").checked); notes(); };

  // ---------------------------------------------------------------- songs in a chat
  // The model writes the description and the lyrics; the song appears with its player where the model made it. It stays in this browser's database, beside the pictures (Art in app.js).
  // How to write for ACE-Step 1.5 follows its own guide for makers of songs.
  const TOOL = { type: "function", function: { name: "make_song", description: `Makes a song or a piece of music, with or without singing, using the music model on this computer. Use it when the user asks for a song, music, a jingle, a beat or a background track, not when they only want to read lyrics. Write everything yourself, even if the wish is short ("make a happy song"): keep what the user named and choose the rest.

description, the most important part: the sound as a whole, in English, one to three sentences or comma-separated terms. Combine style, mood, main instruments, texture (warm, crisp, airy, punchy, lush, raw), era or production (80s synth-pop, lo-fi bedroom recording, studio-polished) and the voice (female, breathy). "Melancholic piano ballad with soft strings, intimate, breathy female vocal, building to a powerful chorus" is good; "a sad song" is too vague. Never mix styles that fight each other; if two are wanted, let one turn into the other over time ("starts with soft strings, becomes heavy rock"). Begin with the exact genre and what makes it that genre, above all its drums and bass ("dubstep with half-time drums and growling wobble bass"): words that also fit other styles, like "bright arpeggios" or "energetic", pull it away from there. Then say how the piece moves, because without contrast it gets monotonous: what is quiet or bare, what comes in, where it peaks, what changes the second time. Put no tempo, key or time signature here: they have their own settings. Never mention how the song is made ("fast", "fast production", "full quality"): the music model takes every word as a wish for the sound.

lyrics, the script of the song in time: each section starts with a mark in square brackets on its own line and is followed by an empty line. Marks: [Intro], [Verse 1], [Pre-Chorus], [Chorus], [Bridge], [Outro], [Build], [Drop], [Breakdown], [Guitar Solo], [Piano Interlude], [Fade Out]. One short hint may be added, as in [Chorus - anthemic] or [Bridge - whispered], never several. The marks must agree with the description: no [Guitar Solo] in a song without a guitar. Lines of 6 to 10 syllables, about equally long in matching places, each singable in one breath. CAPITALS are sung with force, (round brackets) are backing vocals. Sing about concrete things, with one central image and clean rhymes, not piles of adjectives like "neon skies, electric hearts". Only words to be sung and marks belong here. Music without singing: leave lyrics out.

seconds must fit the lyrics: 3 to 5 for each sung line, 5 to 10 each for intro and outro, 5 to 15 for each solo. 10 lines need about 60, two verses and two choruses 120 to 150, a full song with a bridge 180 to 240. When in doubt, longer: too short sounds rushed.

You cannot hear the result. The user sees it with a player right away, with the lyrics, so do not repeat them or add a link: say in a sentence what you made. For another version, call it again with the changes; the same seed keeps more of the old song.`,
    parameters: { type: "object", properties: {
      title: { type: "string", description: "A short title" },
      description: { type: "string", description: "Style, mood, instruments, texture and voice" },
      lyrics: { type: "string", description: "The lyrics with their section marks. Leave out for music without singing" },
      seconds: { type: "integer", description: "The length, from 10 to 600" },
      bpm: { type: "integer", description: "The tempo, only if it matters: 60 to 80 slow, 90 to 120 medium, 130 to 180 fast. Must agree with the description" },
      key: { type: "string", description: 'Only if it matters, like "C major" or "F# minor"' },
      beats: { type: "integer", enum: [2, 3, 4, 6], description: "Beats per bar, only if it matters: 3 for a waltz, 6 for 6/8" },
      language: { type: "string", description: 'The language of the lyrics as a code: "en", "de", "es", "ja", "zh"' },
      seed: { type: "integer", description: "A number. Default: random" } }, required: ["title", "description", "seconds"] } } };
  // Where the full music model is set up beside the fast one, the user decides, and the model has to ask.
  const ASK = `ASK FIRST: this computer can make a song in two ways, and the user decides which. "fast" is ready soon; "full" sounds better, but making it takes several times as long. If the user has not said yet which they want, do not call this tool: ask in one short sentence, "Fast mode, or full quality, which sounds better but takes longer?", and wait for the answer. Their answer also holds for later songs in this chat until they say otherwise. Never choose for them.\n\n`;
  const tool = qualities => { if (!(qualities?.length > 1)) return TOOL; const f = TOOL.function, p = f.parameters; return { type: "function", function: { ...f, description: ASK + f.description, parameters: { ...p, properties: { ...p.properties, quality: { type: "string", enum: ["fast", "full"], description: "What the user answered when you asked: fast mode or full quality. Only what they said, never a guess" } }, required: [...p.required, "quality"] } } }; };
  const songs = c => c.msgs.flatMap(m => m.calls || []).map(k => k.song).filter(Boolean), players = new WeakMap();
  // What the model asked for, as a request to the server. Needs `can`. other: the same once more with another seed
  function wish(a, other) {
    let lyrics = String(a.lyrics || "").trim(); if (/^[[(]?(instrumental|none|no lyrics)[\])]?\.?$/i.test(lyrics)) lyrics = "";
    const quality = String(a.quality || "").trim().toLowerCase(), body = { prompt: String(a.description || "").replace(/\b(clean |polished )?(fast|full)[- ](production|quality|mode)( mix| production)?\b/gi, "$1mix").trim(), lyrics, planner: can.music.planner && store.get("plan-songs", true), remove_clicks: store.get("clean-songs", true), stream: true,  ...(both() && can.music.qualities.includes(quality) ? { quality } : {}) };
    const whole = v => Number.isFinite(Number(v)) && v !== null && v !== "" ? Math.round(Number(v)) : null, code = String(a.language || "").trim().toLowerCase(), [low, high] = can.music.seconds;
    for (const [from, to] of [["seconds", "duration"], ["bpm", "bpm"], ["beats", "time_signature"], ["seed", "seed"]]) if (whole(a[from]) !== null) body[to] = whole(a[from]);
    if (body.prompt.length >= 160) body.enhance = false;  // the planner's own text would take its place, and often the genre with it (dubstep became hardstyle)
    if (body.duration) body.duration = Math.min(high, Math.max(low, body.duration)); if (body.seed < 0 || other) delete body.seed; else if (body.seed) body.seed %= 4294967296; if (!body.bpm) delete body.bpm; if (!body.time_signature) delete body.time_signature;
    if (a.key) body.key = String(a.key).trim().replace(/^([A-Ga-g][#b♯♭]?)\s*(m|min)$/, "$1 minor").replace(/^([A-Ga-g][#b♯♭]?)\s*(maj)?$/i, "$1 major");
    const lang = Object.entries(can.music.languages).find(([v, name]) => v === code.split(/[-_]/)[0] || name.toLowerCase() === code); if (lang && lyrics) body.language = lang[0];
    return Object.assign(body, tune(body.planner, body.quality || can.music.qualities[0]));
  }
  // Makes it and keeps it in this browser. note(text): what is going on. Returns the song for the chat and what the server says about it
  async function produce(a, title, n, note, signal, other) {
    const begun = performance.now(), body = wish(a, other); let doing = "waiting for its turn", moving = false;
    const tick = () => note((state?.state === "loading" && !moving ? "loading the model" : doing) + ", " + secs((performance.now() - begun) / 1000)), timer = setInterval(tick, 500); tick();
    try {
      const v = await make(body, signal, p => { moving = true; doing = (PARTS[p.part] || PARTS.step)[0].toLowerCase() + (p.of > 1 ? ` ${Math.round(p.at / p.of * 100)}%` : ""); }); if (!v) throw new Error("The server sent no song.");
      const kind = can.formats.includes("mp3") ? "mp3" : "wav", blob = await (await file(v.url + "?format=" + kind, { signal })).blob(), id = Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 8);
      await Art.put(id, { png: blob }); return { v, song: { n, id, title, kind, facts: facts(v, body.lyrics), text: words(v, body.prompt, body.lyrics) } };
    } finally { clearInterval(timer); }
  }
  async function sing(c, m, k, stop) {
    const speech = k.name === "speak", a = k.args || {}, redraw = () => { if (c === chat) fill(m, true); }, end = (state, text, song) => { delete k.note; k.state = state; k.output = text; c.msgs.push({ role: "tool", id: k.id, content: text, ...(song ? { song } : {}) }); if (c === chat) fill(m); if (chats.includes(c)) save(); };
    const title = String(a.title || (speech ? "Speech" : "Song")).trim().slice(0, 120), prompt = String((speech ? a.text : a.description) || "").trim();
    if (!prompt) return end("failed", speech ? "Error: the text is missing." : "Error: the description is missing. Describe the music.");
    if (c.msgs.slice(c.msgs.findLastIndex(x => x.role === "user") + 1).filter(x => x.song).length >= 20) return end("failed", "Error: 20 songs or speeches were made for this message already, the most possible. Stop now and ask the user how to go on: with their next message you can make more.");
    try {
      can = await api("/api/audio"); if (speech) { const r = await Speech.produce(a, title, Math.max(0, ...songs(c).map(s => s.n)) + 1, text => { k.note = text; redraw(); }, stop.signal); k.song = r.song; return end("done", Speech.told(r), r.song.id); }
      if (!can.music) throw new Error("The music model is not available.");
      const quality = String(a.quality || "").trim().toLowerCase(); if (both() && !can.music.qualities.includes(quality)) return end("failed", "Error: no song was made yet. Ask the user first whether they want fast mode or full quality, which sounds better but takes longer. Then call this again with their answer as quality.");
      const { v, song } = await produce(a, title, Math.max(0, ...songs(c).map(s => s.n)) + 1, text => { k.note = text; redraw(); }, stop.signal); k.song = song;
      end("done", `Song ${song.n}, "${title}", is ready: ${[time(v.duration), v.bpm && v.bpm + " bpm", v.key, "seed " + v.seed].filter(Boolean).join(", ")}. The user sees it with a player.`, song.id);
    } catch (e) { if (e.name === "AbortError") throw e; end("failed", `Error: no ${speech ? "speech" : "song"} was made. ` + failed(e)); }
    finally { delete k.note; }
  }
  // The chat model changes a song with the tools of the waveform editor (mend.js). The result is a song of its own; the old one stays.
  const CHANGE = { type: "function", function: { name: "edit_song", description: `Changes a finished song or speech of this chat: removes clicks, changes volume, bass or treble in a part, cuts, fades. The old one stays, and the result is a new song with its own number, which the user sees with a player.

You cannot hear the song. Work from what the user describes and the times they name, and from measurements: call this without edits first to get them (length, loudness over time, very quiet places, where clicks are). If the user gives no time and the measurements do not show the place, ask for the time instead of guessing. The user can also press Edit under a song, choose the part on its waveform and read the times there.

Change as little as possible, and only the part that needs it. Edits run in the given order; after a cut, later times move. In drums and electronic music, measured clicks are often part of the rhythm: leave them unless the user complains. A wrong note, a wrong instrument or bad singing cannot be mended this way: say so, and offer to make the song again or to cut the part. Afterwards say what you changed and where, and ask the user to listen.`,
    parameters: { type: "object", properties: { song: { type: "integer", description: "The number of the song. Default: the newest" }, edits: { type: "array", description: "The changes. Leave out to measure only", items: { type: "object", properties: {
      edit: { type: "string", enum: typeof Mend === "undefined" ? [] : Object.keys(Mend.EDITS), description: "clicks: draws short spikes again. volume, bass, treble: louder or softer by dB. soften: takes away what is above so many Hz, against hiss and harshness. rumble: takes away what is below so many Hz. fade_in, fade_out, silence. cut: takes the part out. keep: keeps only the part" },
      from: { type: "number", description: "Start in seconds. Default: the start of the song" }, to: { type: "number", description: "End in seconds. Default: the end of the song" },
      amount: { type: "number", description: "clicks: how thorough, 1 to 5, usually 3. volume: dB, -30 to 12. bass, treble: dB, -18 to 12. soften: Hz, 2000 to 18000. rumble: Hz, 20 to 400" } }, required: ["edit"] } } } } } };
  // New music out of a song of this chat. What it is called here follows the server's tasks (TASKS in music.py).
  const REWORK = { type: "function", function: { name: "rework_song", description: `Makes new music out of a finished song of this chat with the music model, or listens to it. The old song stays; the result is a song with its own number, which the user sees with a player.

task:
"listen": a listening model describes the song: style, instruments, voice, tempo, key, and the lyrics as far as it understands them. Use it when you need to know what a song sounds like. Its words can be wrong, so treat the lyrics as a guess.
"cover": the same song in another style. description: the new style.
"repaint": makes only the seconds from start to end again and leaves the rest exactly as it is; for a wrong note, a bad line, a dull passage. An end behind the end of the song, or a start below 0, makes the song longer. description: the whole song's style; lyrics: the whole song's lyrics, with changes only where the part is.
"extract": only one instrument or the voice, named in tracks.
"add": plays one more instrument, named in tracks, to the song.
"complete": plays a band to a recording of one voice or instrument.
"reword": the same recording changed as far as the new description and lyrics differ from the old ones; send both, and the old ones as old_description and old_lyrics.

For cuts, volume, tone and clicks use edit_song instead. Take the times from the user or from measurements, never guess them. Apart from "listen" you cannot hear the result: say what was made and ask the user to listen.`,
    parameters: { type: "object", properties: { task: { type: "string", enum: ["listen", "cover", "repaint", "extract", "add", "complete", "reword"] }, song: { type: "integer", description: "The number of the song. Default: the newest" }, title: { type: "string", description: "A short title for the result" }, description: { type: "string" }, lyrics: { type: "string", description: "With section marks. Leave out for music without singing" },
      start: { type: "number", description: "repaint: seconds" }, end: { type: "number", description: "repaint: seconds" }, tracks: { type: "array", items: { type: "string", enum: ["vocals", "backing_vocals", "drums", "bass", "guitar", "keyboard", "strings", "synth", "percussion", "brass", "woodwinds", "fx"] } }, strength: { type: "number", description: "repaint: 0 keeps more of the old at the seams, 1 is free. Usually 0.5" }, closeness: { type: "number", description: "cover: 0 follows only melody and course, up to 1 stays close to the recording. Usually 0" }, old_description: { type: "string" }, old_lyrics: { type: "string" } }, required: ["task"] } } };
  async function remake(c, m, k, stop) {
    const redraw = () => { if (c === chat) fill(m, true); }, end = (state, text, song) => { delete k.note; k.state = state; k.output = text; c.msgs.push({ role: "tool", id: k.id, content: text, ...(song ? { song } : {}) }); if (c === chat) fill(m); if (chats.includes(c)) save(); };
    try {
      const a = k.args || {}, had = songs(c), old = a.song ? had.find(s => s.n === Number(a.song)) : had.reduce((x, s) => !x || s.n > x.n ? s : x, null); if (!old) throw new Error(had.length ? `There is no song ${a.song}. There are: ${had.map(s => s.n).join(", ")}.` : "There is no song in this chat yet.");
      can = await api("/api/audio"); if (!can.music) throw new Error("The music model is not available."); const v = await Art.get(old.id); if (!v) throw new Error("This song is no longer in the browser."); const t = String(a.task || ""), about = can.music.tasks.find(x => x.name === t);
      if (t !== "listen" && !about) throw new Error("task must be listen, " + can.music.tasks.map(x => x.name).join(", ") + "."); if (about?.full && !can.music.qualities.includes("full")) throw new Error("This needs the full music model, which is not set up on this computer. Only cover, repaint and listen are possible.");
      k.note = "listening to the song"; redraw(); if (t === "listen") { if (!can.music.planner) throw new Error("The song planner, which listens, is not set up."); const h = await listen({ blob: v.png }, stop.signal); return end("done", `Song ${old.n}, "${old.title}", as the listening model understands it: ` + JSON.stringify(h)); }
      const { duration, planner, enhance, ...body } = wish({ ...a, quality: about.full ? "full" : a.quality }); body.task = t; body.source = await sent({ blob: v.png }); if (!body.lyrics) delete body.lyrics; if (a.tracks) body.tracks = [a.tracks].flat(); for (const x of ["start", "end", "strength", "closeness"]) if (a[x] !== undefined && a[x] !== null) body[x] = Number(a[x]);
      if (t === "reword") { body.source_prompt = a.old_description || ""; body.source_lyrics = a.old_lyrics || ""; } if (t !== "cover") delete body.closeness; if (t !== "repaint") for (const x of ["start", "end", "strength"]) delete body[x];
      for (const s of can.music.settings) if (s.needs === "planner" && !(t === "cover" && s.name === "sketch_strength")) delete body[s.name];
      const got = await make(body, stop.signal, p => { k.note = (PARTS[p.part] || PARTS.step)[0].toLowerCase() + (p.of > 1 ? ` ${Math.round(p.at / p.of * 100)}%` : ""); redraw(); }); if (!got) throw new Error("The server sent no song.");
      const kind = can.formats.includes("mp3") ? "mp3" : "wav", id = Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 8), n = Math.max(...had.map(x => x.n)) + 1, title = String(a.title || `${old.title} (${about.label.split(/[:,]/)[0].toLowerCase()})`).trim().slice(0, 120); await Art.put(id, { png: await (await file(got.url + "?format=" + kind, { signal: stop.signal })).blob() });
      k.song = { n, id, title, kind, facts: facts(got, body.lyrics), text: words(got, body.prompt, body.lyrics) }; end("done", `Song ${n}, "${title}", is ready, made from song ${old.n}: ${time(got.duration)}, seed ${got.seed}. The user sees it with a player.`, id);
    } catch (e) { if (e.name === "AbortError") throw e; end("failed", "Error: no song was made. " + failed(e)); }
    finally { delete k.note; }
  }
  const remaker = (c, makes) => makes && songs(c).length ? REWORK : null;
  const editor = (c, makes) => typeof Wave !== "undefined" && (makes || songs(c).length) ? CHANGE : null;
  async function change(c, m, k) {
    const end = (state, text, song) => { k.state = state; k.output = text; c.msgs.push({ role: "tool", id: k.id, content: text, ...(song ? { song } : {}) }); if (c === chat) fill(m); if (chats.includes(c)) save(); };
    try {
      const a = k.args || {}, had = songs(c), old = a.song ? had.find(s => s.n === Number(a.song)) : had.reduce((x, s) => !x || s.n > x.n ? s : x, null); if (!old) throw new Error(had.length ? `There is no song ${a.song}. There are: ${had.map(s => s.n).join(", ")}.` : "There is no song in this chat yet.");
      const v = await Art.get(old.id); if (!v) throw new Error("This song is no longer in the browser."); let s = await Wave.decode(v.png); const list = Array.isArray(a.edits) ? a.edits : a.edits ? [a.edits] : [], notes = [];
      if (list.length > 40) throw new Error("At most 40 edits at once."); for (const [i, e] of list.entries()) { await new Promise(f => setTimeout(f, 0)); try { const r = Mend.edit(s, String(e?.edit), e.from ?? 0, e.to ?? Mend.length(s), e.amount); s = r.sound; notes.push(r.note); } catch (x) { throw new Error(`Edit ${i + 1}: ${x.message} Nothing was changed.`); } }
      const facts = JSON.stringify(Mend.report(s)); if (!list.length) return end("done", `Song ${old.n}, "${old.title}", measured: ${facts}`);
      const id = Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 8), n = Math.max(...had.map(x => x.n)) + 1, title = old.title.replace(/ \(edited\)$/, "") + " (edited)"; await Art.put(id, { png: Mend.wav(s) }); k.song = { n, id, title, kind: "wav", facts: [time(Mend.length(s)), ...notes].join(" · "), text: old.text };
      end("done", `Song ${n}, "${title}", is ready, made from song ${old.n}. ${notes.join(". ")}. The user sees it with a player. Measured now: ${facts}`, id);
    } catch (e) { end("failed", "Error: " + e.message); }
  }
  // "Regenerate" makes the song again from the model's own words with another seed. The new take stands first and is what "song 3" now means, for saving, too; earlier ones stay below until they are removed.
  const redo = new WeakMap();
  async function again(c, m, k, say) {
    if (redo.has(k)) return redo.get(k).abort(); const stop = new AbortController(); redo.set(k, stop); say("");
    try {
      can = await api("/api/audio"); const speech = k.name === "speak"; if (!speech && !can.music) throw new Error("The music model is not available.");
      const { song } = await (speech ? Speech.produce : produce)(k.args || {}, k.song.title, k.song.n, text => say(text), stop.signal, true); if (!chats.includes(c)) return;
      const t = m.calls.find(x => x.id === k.id), old = t.song; t.takes = [old, ...(t.takes || [])]; t.song = song; const r = c.msgs.find(x => x.role === "tool" && x.id === k.id); if (r) r.song = song.id; save(); redo.delete(k); if (c === chat) fill(m);
    } catch (e) { redo.delete(k); say(null, failed(e)); }
  }
  function songBox(k, m) {
    const s = k.song, a = k.args || {}; if (s) {
      const had = players.get(k); if (had?.id === s.id && had.takes === (k.takes || []).length) return had.box; const box = el("div", "sung"), c = chat; players.set(k, { box, id: s.id, takes: (k.takes || []).length });  // made once, so that redrawing the message does not start it over
      const all = [s, ...(k.takes || [])], put = (s, i) => Art.get(s.id).then(v => {
        const name = s.title.replace(/[^\p{L}\p{N} _-]+/gu, "").trim() || "song", title = all.length > 1 ? `${s.title} (take ${all.length - i})` : s.title;
        if (!v) return el("p", "muted small", `(The song “${title}” is no longer in this browser.)`); const p = player({ ...s, what: s.made ? "Text" : "", title, src: v.src, name: all.length > 1 ? `${name} take ${all.length - i}` : name });
        if (typeof Wave !== "undefined") p.row.append(Wave.opener(p.box, () => v.png, { name, keepText: "Keep in this chat", keep: async (blob, notes) => {
          const id = Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 8); await Art.put(id, { png: blob }); if (!chats.includes(c)) return; const now = { ...s, id, kind: "wav", facts: [s.facts, ...notes].join(" · ") }; delete now.made;
          k.takes = [k.song, ...(k.takes || [])]; k.song = now; const r = c.msgs.find(x => x.role === "tool" && x.id === k.id); if (r) r.song = id; save(); if (c === chat) fill(m); } }));
        if (!i && !["edit_song", "rework_song"].includes(k.name)) {
          const b = el("button", "btn small", "Regenerate"), n = el("span", "muted small"), bad = el("p", "error-text"); b.type = "button"; b.title = "Makes it again from the same words, with another seed"; n.setAttribute("role", "status"); bad.setAttribute("role", "alert"); bad.hidden = true;
          b.onclick = () => again(c, m, k, (text, error) => { b.textContent = text === null ? "Regenerate" : "Stop"; n.textContent = text ? text[0].toUpperCase() + text.slice(1) : ""; bad.hidden = !error; bad.textContent = error || ""; }); p.row.append(b, n); if (s.made && !["clone", "saved"].includes(s.voice) && Speech.mayKeep()) p.row.append(Speech.keeper(s.made)); p.box.append(bad);
        }
        if (all.length > 1) { const b = el("button", "btn small", "Remove"); b.type = "button"; b.setAttribute("aria-label", "Remove " + title); b.onclick = () => { if (redo.has(k)) return; p.play.pause(); const left = all.filter(x => x !== s); k.song = left[0]; if (left.length > 1) k.takes = left.slice(1); else delete k.takes; const r = c.msgs.find(x => x.role === "tool" && x.id === k.id); if (r) r.song = k.song.id; save(); if (c === chat) fill(m); }; p.row.append(b); }
        return p.box;
      });
      Promise.all(all.map(put)).then(v => box.replaceChildren(...v)); return box;
    }
    const box = el("div", "tool"), d = el("details"); d.open = !!k.open; d.ontoggle = () => { if (d.isConnected) k.open = d.open; };
    d.append(el("summary", "", k.name === "rework_song" && a.task === "listen" ? (k.state === "failed" ? "The song was not heard" : k.state === "done" ? "Listened to the song" : "Listening to the song…") : k.name === "edit_song" ? (k.state === "failed" ? "The song was not changed" : k.state === "done" ? "Measured the song" : "Editing the song…") : k.state === "failed" ? (k.name === "speak" ? "Nothing was spoken" : "No song was made") : (k.name === "speak" ? "Speaking" : "Making a song") + (k.note ? ": " + k.note : "…")), el("pre", "", k.name === "edit_song" ? JSON.stringify(a) : [a.title, a.task, a.voice_description || a.description, a.lyrics || a.text].filter(Boolean).join("\n\n"))); if (k.output !== undefined) d.append(el("pre", "", k.output)); box.append(d); return box;
  }
  return { show, tool, sing, change, editor, remaker, remake, songBox, player, file, formats: () => can?.formats || ["wav"] };
})();
