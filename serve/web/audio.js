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
  function notes() {
    const plan = at("m-plan").checked; at("m-lyrics-box").hidden = at("m-quiet").checked; at("m-enhance").disabled = !plan;
    at("m-plan-note").textContent = !can?.music ? "" : !can.music.planner ? "The song planner is not set up: see Audio model. Whatever you leave open stays open, and a song has 60 seconds unless you say otherwise."
      : plan ? "It chooses what you leave open and sketches the melody. Songs hold together better, but take longer to make." : "Quicker. Whatever you leave open stays open, and a song has 60 seconds unless you say otherwise.";
  }
  const both = () => can?.music?.qualities.length > 1;
  async function show() {
    try { can = await api("/api/audio"); } catch (e) { say("m-error", e.message); return; }
    if (can.music) {
      choices("m-key", can.music.keys.map(k => [k, k.replace("#", "♯").replace(/^([A-G])b/, "$1♭")]), "Automatic"); choices("m-beats", can.music.beats.map(b => [b, b]), "Automatic"); choices("m-language", Object.entries(can.music.languages), "Automatic");
      at("m-plan").disabled = !can.music.planner; at("m-plan").checked = can.music.planner && store.get("plan-songs", true);
      at("m-quality-box").hidden = !both(); at("m-quality").value = store.get("song-quality", "fast");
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
  const PARTS = { load: ["Loading the other music model", 0, 0], plan: ["Planning", 0, .1], sketch: ["Sketching the melody", .1, .75], step: ["Making the music", .75, .9], decode: ["Turning it into sound", .9, 1] };
  const facts = (v, sung) => [time(v.duration), v.bpm && v.bpm + " bpm", v.key, v.time_signature && v.time_signature + " beats per bar", sung && can.music.languages[v.language], v.quality === "full" && "full quality", "seed " + v.seed, "made in " + secs(v.timings.plan_s + v.timings.prompt_s + v.timings.steps_s + v.timings.decode_s)].filter(Boolean).join(" · ");
  const words = (v, prompt, lyrics) => (v.caption !== prompt ? v.caption + "\n\n" : "") + (lyrics || "Instrumental");
  const failed = e => e.name === "AbortError" ? "" : e instanceof TypeError ? "Cannot reach the server. Is it still running?" : e.message;
  at("m-form").onsubmit = async e => {
    e.preventDefault(); if (work) return work.abort(); if (!can?.music) return; say("m-error", "");
    const body = { prompt: at("m-prompt").value.trim(), lyrics: at("m-quiet").checked ? "" : at("m-lyrics").value.trim(), planner: at("m-plan").checked, enhance: at("m-enhance").checked, stream: true };
    if (!body.prompt) { say("m-error", "Describe the music first."); at("m-prompt").focus(); return; }
    if (!body.lyrics && !at("m-quiet").checked) { say("m-error", "Write some lyrics, or tick “Instrumental”."); at("m-lyrics").focus(); return; }
    if (both()) body.quality = at("m-quality").value;
    for (const [id, k] of Object.entries(fields)) if (at(id).value !== "") body[k] = Number(at(id).value);
    for (const k of ["key", "language"]) if (at("m-" + k).value) body[k] = at("m-" + k).value;
    const stop = work = new AbortController(), begun = performance.now(), bar = at("m-bar"); let doing = "Waiting for its turn", done = false, moving = false; at("m-go").textContent = "Stop"; bar.hidden = false; bar.firstElementChild.style.width = "0%";
    const tick = setInterval(() => { at("m-note").textContent = (state?.state === "loading" && !moving ? "Loading the model" : doing) + ", " + secs((performance.now() - begun) / 1000); }, 200);
    try {
      const v = await make(body, stop.signal, p => { const [name, from, to] = PARTS[p.part] || PARTS.step; moving = true; doing = name; bar.firstElementChild.style.width = (from + (p.of ? p.at / p.of : .5) * (to - from)) * 100 + "%"; });
      if (!v) throw new Error("The server sent no song."); doing = "Fetching the song"; const blob = await (await file(v.url, { signal: stop.signal })).blob();
      const again = el("button", "btn small", "Use this seed"); again.type = "button"; again.onclick = () => { at("m-seed").value = v.seed; at("m-seed").closest("details").open = true; };
      card({ blob, name: "song-" + v.seed, title: body.prompt, more: [again], other: async f => (await file(v.url + "?format=" + f)).blob(), text: words(v, body.prompt, body.lyrics), facts: facts(v, body.lyrics) });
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
  for (const id of ["a-music", "a-voice"]) at(id).onchange = () => { store.set("audio-kind", at("a-voice").checked ? "voice" : "music"); kind(); };
  at("m-quality").onchange = () => store.set("song-quality", at("m-quality").value);
  at("m-quiet").onchange = notes; at("m-plan").onchange = () => { store.set("plan-songs", at("m-plan").checked); notes(); };

  // ---------------------------------------------------------------- songs in a chat
  // The model writes the description and the lyrics; the song appears with its player where the model made it. It stays in this browser's database, beside the pictures (Art in app.js).
  // How to write for ACE-Step 1.5 follows its own guide for makers of songs.
  const TOOL = { type: "function", function: { name: "make_song", description: `Makes a song or a piece of music, with or without singing, using the music model on this computer. Use it when the user asks for a song, music, a jingle, a beat or a background track, not when they only want to read lyrics. Write everything yourself, even if the wish is short ("make a happy song"): keep what the user named and choose the rest.

description, the most important part: the sound as a whole, in English, one to three sentences or comma-separated terms. Combine style, mood, main instruments, texture (warm, crisp, airy, punchy, lush, raw), era or production (80s synth-pop, lo-fi bedroom recording, studio-polished) and the voice (female, breathy). "Melancholic piano ballad with soft strings, intimate, breathy female vocal, building to a powerful chorus" is good; "a sad song" is too vague. Never mix styles that fight each other; if two are wanted, let one turn into the other over time ("starts with soft strings, becomes heavy rock"). Put no tempo, key or time signature here: they have their own settings.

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
    const quality = String(a.quality || "").trim().toLowerCase(), body = { prompt: String(a.description || "").trim(), lyrics, planner: can.music.planner && store.get("plan-songs", true), stream: true, ...(both() && can.music.qualities.includes(quality) ? { quality } : {}) };
    const whole = v => Number.isFinite(Number(v)) && v !== null && v !== "" ? Math.round(Number(v)) : null, code = String(a.language || "").trim().toLowerCase(), [low, high] = can.music.seconds;
    for (const [from, to] of [["seconds", "duration"], ["bpm", "bpm"], ["beats", "time_signature"], ["seed", "seed"]]) if (whole(a[from]) !== null) body[to] = whole(a[from]);
    if (body.duration) body.duration = Math.min(high, Math.max(low, body.duration)); if (body.seed < 0 || other) delete body.seed; else if (body.seed) body.seed %= 4294967296; if (!body.bpm) delete body.bpm; if (!body.time_signature) delete body.time_signature;
    if (a.key) body.key = String(a.key).trim().replace(/^([A-Ga-g][#b♯♭]?)\s*(m|min)$/, "$1 minor").replace(/^([A-Ga-g][#b♯♭]?)\s*(maj)?$/i, "$1 major");
    const lang = Object.entries(can.music.languages).find(([v, name]) => v === code.split(/[-_]/)[0] || name.toLowerCase() === code); if (lang && lyrics) body.language = lang[0];
    return body;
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
        if (!i) {
          const b = el("button", "btn small", "Regenerate"), n = el("span", "muted small"), bad = el("p", "error-text"); b.type = "button"; b.title = "Makes it again from the same words, with another seed"; n.setAttribute("role", "status"); bad.setAttribute("role", "alert"); bad.hidden = true;
          b.onclick = () => again(c, m, k, (text, error) => { b.textContent = text === null ? "Regenerate" : "Stop"; n.textContent = text ? text[0].toUpperCase() + text.slice(1) : ""; bad.hidden = !error; bad.textContent = error || ""; }); p.row.append(b, n); if (s.made && !["clone", "saved"].includes(s.voice) && Speech.mayKeep()) p.row.append(Speech.keeper(s.made)); p.box.append(bad);
        }
        if (all.length > 1) { const b = el("button", "btn small", "Remove"); b.type = "button"; b.setAttribute("aria-label", "Remove " + title); b.onclick = () => { if (redo.has(k)) return; p.play.pause(); const left = all.filter(x => x !== s); k.song = left[0]; if (left.length > 1) k.takes = left.slice(1); else delete k.takes; const r = c.msgs.find(x => x.role === "tool" && x.id === k.id); if (r) r.song = k.song.id; save(); if (c === chat) fill(m); }; p.row.append(b); }
        return p.box;
      });
      Promise.all(all.map(put)).then(v => box.replaceChildren(...v)); return box;
    }
    const box = el("div", "tool"), d = el("details"); d.open = !!k.open; d.ontoggle = () => { if (d.isConnected) k.open = d.open; };
    d.append(el("summary", "", k.state === "failed" ? (k.name === "speak" ? "Nothing was spoken" : "No song was made") : (k.name === "speak" ? "Speaking" : "Making a song") + (k.note ? ": " + k.note : "…")), el("pre", "", [a.title, a.voice_description || a.description, a.lyrics || a.text].filter(Boolean).join("\n\n"))); if (k.output !== undefined) d.append(el("pre", "", k.output)); box.append(d); return box;
  }
  return { show, tool, sing, songBox, player, file, formats: () => can?.formats || ["wav"] };
})();
