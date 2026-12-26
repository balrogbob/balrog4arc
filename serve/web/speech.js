"use strict";
// Speech from Qwen3-TTS: the form on the Audio tab, the saved voices, and the chat model's tool. The settings are Studio() in app.js. Made speeches and voices are kept by the server.
const Speech = (() => {
  let can = null, work = null, live = null, clip = null;
  const at = id => document.getElementById(id), say = (id, text) => { at(id).textContent = text; at(id).hidden = !text; }, one = v => Number(v).toFixed(1).replace(/\.0$/, "");
  const failed = e => e.name === "AbortError" ? "" : e instanceof TypeError ? "Cannot reach the server. Is it still running?" : e.message;
  const button = (text, act, title) => { const b = el("button", "btn small", text); b.type = "button"; b.onclick = act; if (title) b.title = title; return b; };
  // Plays pieces of sound one after the other while more of them come.
  function Live() {
    const Context = window.AudioContext || window.webkitAudioContext; if (!Context) return null; const x = new Context({ sampleRate: 24000 }); let next = 0;
    return { add(bytes) { const n = bytes.length >> 1; if (!n) return; const b = x.createBuffer(1, n, 24000), to = b.getChannelData(0), v = new DataView(bytes.buffer, bytes.byteOffset, n * 2); for (let i = 0; i < n; i++) to[i] = v.getInt16(i * 2, true) / 32768; const s = x.createBufferSource(); s.buffer = b; s.connect(x.destination); next = Math.max(next, x.currentTime + .15); s.start(next); next += n / 24000; },
      left: () => Math.max(0, next - x.currentTime), stop() { x.close().catch(() => {}); } };
  }
  const quiet = () => { live?.stop(); live = null; };
  // Asks for speech; sound(bytes) gets each piece. Returns what the server says about it. The server keeps it.
  async function make(body, signal, sound) {
    const r = await Sounds.file("/v1/audio/speech", { method: "POST", body: JSON.stringify({ ...body, model: can.engine, stream_format: "sse", keep: true }), signal }), reader = r.body.pipeThrough(new TextDecoderStream()).getReader(); let buf = "", done = null;
    while (true) {
      const x = await reader.read(); if (x.done) throw new Error("The connection to the server was lost."); buf += x.value;
      for (let k; (k = buf.indexOf("\n\n")) >= 0; buf = buf.slice(k + 2)) {
        const line = buf.slice(0, k); if (!line.startsWith("data: ")) continue; if (line === "data: [DONE]") return done;
        const v = JSON.parse(line.slice(6)); if (v.error) throw new Error(v.error.message); if (v.type === "speech.audio.delta") sound(Uint8Array.from(atob(v.audio), c => c.charCodeAt(0))); if (v.type === "speech.audio.done") done = v;
      }
    }
  }
  const spoken = v => { const l = v.language && Object.entries(can?.languages || {}).find(([, n]) => n === v.language); return l ? l[1][0].toUpperCase() + l[1].slice(1) : ""; };
  const facts = v => [v.kind === "design" ? "described voice" : v.name, one(v.seconds) + " s", spoken(v), v.cut && "cut off at the longest possible length", "seed " + v.seed, v.timings && "made in " + secs(v.timings.write_s + v.timings.sound_s)].filter(Boolean).join(" · ");
  const kind = () => at("s-voice").value === "design" ? "design" : at("s-voice").value.startsWith("voice-") ? "saved" : "ready";
  function notes() {
    const k = kind(), v = can.voices.find(v => v.id === at("s-voice").value); at("s-about-box").hidden = k !== "design"; at("s-how-box").hidden = k !== "ready" || !can.feels; at("s-drop").hidden = at("s-sample").hidden = k !== "saved" || !v; at("s-drop").disabled = !can.may;
    at("s-voice-note").textContent = k === "design" ? "Every speech gets a new voice. Like one? Save it below the player, and it can speak again." : k === "saved" ? v?.description || (v?.text ? "" : "Saved without the words of its recording: with them it would sound closer.") : v?.description || "";
  }
  const name = v => v.name;
  function voices(want) {
    const s = at("s-voice"), old = want || s.value || store.get("voice", ""), group = (label, rows) => { const g = document.createElement("optgroup"); g.label = label; g.append(...rows.map(v => pick(v.id, name(v)))); return g; }, kept = can.voices.filter(v => v.kind === "saved"), ready = can.voices.filter(v => v.kind === "ready");
    s.replaceChildren(...(kept.length ? [group("Saved voices", kept)] : []), ...(ready.length ? [group("Ready-made voices", ready)] : []), ...(can.has.includes("design") ? [pick("design", "New voice from a description")] : [])); s.value = old; if (s.selectedIndex < 0) s.selectedIndex = 0; notes();
  }
  function show(offer) {
    can = offer; if (!can) return; const l = at("s-language"), old = l.value; l.replaceChildren(pick("", "Automatic"), ...Object.entries(can.languages).map(([k, n]) => pick(k, n[0].toUpperCase() + n.slice(1)))); l.value = old;
    at("s-new").hidden = !can.has.includes("clone"); at("s-add").disabled = !can.may; at("s-new-note").textContent = can.may ? "" : "Voices can only be saved at the computer itself, or with this server's API key."; at("s-hear").hidden = !can.hears; at("s-go").disabled = !at("s-voice") ; voices(); list();
  }
  const again = async want => { const a = await api("/api/audio"); can = a.speech; if (can) { voices(want); list(); } };
  const cards = new Map();  // made once, so that a player goes on while the list changes
  function list() {
    at("s-out").replaceChildren(...can.made.map(v => { if (!cards.has(v.id)) cards.set(v.id, card(v)); return cards.get(v.id); })); at("s-none").hidden = can.made.length > 0;
  }
  function card(v) {
    const { box, play, row } = Sounds.player({ src: "", kind: "wav", name: v.title || v.id, title: v.text.length > 200 ? v.text.slice(0, 200) + "…" : v.text, facts: facts(v), text: v.text.length > 200 || v.how ? [v.how && "How: " + v.how, v.text].filter(Boolean).join("\n\n") : "", what: "Text" }); row.replaceChildren(); play.preload = "none";
    // The page sends its key in a header, which a player cannot do: so the sound is fetched when it is wanted.
    const get = async f => (await Sounds.file("/v1/audio/speech/" + v.id + "?format=" + f)).blob(); let src = null; const load = async () => { if (!src) { src = URL.createObjectURL(await get("wav")); play.src = src; } };
    play.hidden = true; const start = button("Play", async () => { start.disabled = true; try { await load(); quiet(); play.hidden = false; start.remove(); await play.play(); } catch (e) { start.disabled = false; toast(failed(e) || "It cannot be played."); } }); row.append(start);
    for (const f of ["wav", "mp3"]) if (f === "wav" || Sounds.formats().includes(f)) { const b = button("Download " + f.toUpperCase(), async () => { b.disabled = true; try { download(await get(f), (v.title || v.name + " " + v.seed) + "." + f); } catch (e) { toast(failed(e)); } b.disabled = false; }); row.append(b); }
    row.append(button("Use again", () => { at("s-text").value = v.text; at("s-voice").value = v.kind === "design" ? "design" : v.voice; if (at("s-voice").selectedIndex < 0) at("s-voice").selectedIndex = 0; if (v.kind === "design") at("s-about").value = v.how; else at("s-how").value = v.how || ""; at("s-seed").value = v.seed; notes(); at("s-text").focus(); }, "Puts the text, voice and seed back into the form"));
    if (can.has.includes("clone") && can.may && v.kind !== "clone") row.append(keeper(v.id));
    if (can.may) row.append(button("Delete", async () => { if (!confirm("Delete this speech for good?")) return; try { await api("/api/speech/" + v.id + "/delete", {}); play.pause(); cards.delete(v.id); if (src) URL.revokeObjectURL(src); await again(); } catch (e) { toast(failed(e)); } }));
    return box;
  }
  // "Save voice" below a player: the voice can then speak other texts.
  function keeper(id) {
    const b = button("Save voice", async () => { const n = prompt("A name for this voice:"); if (!n?.trim()) return; b.disabled = true; try { const v = await api("/api/voices", { name: n, speech: id }); toast(`The voice “${v.name}” is saved.`); b.remove(); await again(v.id); } catch (e) { b.disabled = false; toast(failed(e)); } }, "Keeps this voice, so that it can speak other texts"); return b;
  }
  at("s-form").onsubmit = async e => {
    e.preventDefault(); if (work) return work.abort(); if (!can) return; say("s-error", ""); const body = { input: at("s-text").value.trim() }, k = kind();
    if (!body.input) { say("s-error", "Write what to say first."); at("s-text").focus(); return; } if (k === "design") { body.description = at("s-about").value.trim(); if (!body.description) { say("s-error", "Describe the voice first."); at("s-about").focus(); return; } } else body.voice = at("s-voice").value;
    if (k === "ready" && can.feels && at("s-how").value.trim()) body.instructions = at("s-how").value.trim(); if (at("s-language").value) body.language = at("s-language").value; if (at("s-seed").value !== "") body.seed = Number(at("s-seed").value);
    const stop = work = new AbortController(), begun = performance.now(); let made = 0, ok = false; quiet(); if (at("s-live").checked) live = Live(); const mine = live; at("s-go").textContent = "Stop";
    const tick = setInterval(() => { at("s-note").textContent = (made ? one(made) + " s of speech made" : state?.state === "loading" ? "Loading the model" : "Waiting for its turn") + ", " + secs((performance.now() - begun) / 1000); }, 200);
    try { const v = await make(body, stop.signal, b => { made += b.length / 48000; mine?.add(b); }); if (!v) throw new Error("The server sent no speech."); ok = true; if (v.unsaved) toast("It could not be saved: " + v.unsaved); await again(); } catch (x) { mine?.stop(); say("s-error", failed(x)); }
    clearInterval(tick); work = null; at("s-go").textContent = "Speak"; at("s-note").textContent = stop.signal.aborted ? "Stopped" : ok ? one(made) + " s of speech, done in " + secs((performance.now() - begun) / 1000) : "";
  };
  at("s-voice").onchange = () => { store.set("voice", at("s-voice").value); notes(); };
  at("s-sample").onclick = async () => { try { const a = new Audio(URL.createObjectURL(await (await Sounds.file("/v1/audio/voices/" + at("s-voice").value)).blob())); a.onended = () => URL.revokeObjectURL(a.src); await a.play(); } catch (e) { toast(failed(e)); } };
  at("s-drop").onclick = async () => { const v = can.voices.find(v => v.id === at("s-voice").value); if (!v || !confirm(`Delete the voice “${v.name}” for good?`)) return; try { await api("/api/voices/" + v.id + "/delete", {}); await again(); } catch (e) { toast(failed(e)); } };
  // A new voice from a recording.
  at("s-file").onchange = () => { clip = at("s-file").files[0] || null; if (clip && !at("s-name").value) at("s-name").value = clip.name.replace(/\.[^.]+$/, "").slice(0, 60); };
  at("s-hear").onclick = async () => { if (!clip) return say("s-new-error", "Choose a recording first."); say("s-new-error", ""); at("s-hear").disabled = true; at("s-hear").textContent = "Listening…"; try { const f = new FormData(); f.append("file", clip, clip.name); const h = headers(); delete h["Content-Type"]; const r = await fetch("/v1/audio/transcriptions", { method: "POST", headers: h, body: f }), v = await r.json(); if (!r.ok) throw new Error(v.error?.message || "HTTP " + r.status); at("s-words").value = v.text; } catch (e) { say("s-new-error", failed(e)); } at("s-hear").disabled = false; at("s-hear").textContent = "Write the words down for me"; };
  at("s-add").onclick = async () => {
    say("s-new-error", ""); if (!clip) return say("s-new-error", "Choose a recording first."); if (!at("s-name").value.trim()) return say("s-new-error", "Give the voice a name."); at("s-add").disabled = true;
    try { const v = await api("/api/voices", { name: at("s-name").value, text: at("s-words").value.trim(), audio: await base64(clip) }); clip = null; for (const id of ["s-file", "s-name", "s-words"]) at(id).value = ""; at("s-new").open = false; toast(`The voice “${v.name}” is saved.`); await again(v.id); } catch (e) { say("s-new-error", failed(e)); }
    at("s-add").disabled = !can.may;
  };

  // ---------------------------------------------------------------- speech in a chat: the box, the player and "Regenerate" are those of the songs (audio.js)
  async function tool() {
    try { can = (await api("/api/audio")).speech; } catch { return null; } if (!can) return null; const kept = can.voices.filter(v => v.kind === "saved"), ready = can.voices.filter(v => v.kind === "ready"), design = can.has.includes("design"), clones = can.has.includes("clone");
    return { type: "function", function: { name: "speak", description: `Speaks a text aloud with a voice made on this computer, and shows the user a player. Use it when the user asks to hear something, or for a voice-over, a greeting, a story read aloud or a character's line. Not for ordinary answers.

Write the text as it should be heard: whole sentences, numbers and abbreviations written out, no Markdown, no stage directions.${design ? `

Choose either voice or voice_description. A description is one to three sentences in English on age, gender, pitch, timbre, pace, accent and mood: "A man in his sixties with a deep, gravelly voice, slow and calm, like a storyteller by the fire". Each call with a description makes a new voice.${clones && can.may ? " If it is to speak more than once, give save_voice_as with the first call, and then use that name as voice." : ""}` : ""}

You cannot hear the result. The user sees the player right away: say in a sentence what you made, and do not repeat the text or add a link.`,
      parameters: { type: "object", properties: { text: { type: "string", description: "What is said" }, title: { type: "string", description: "A short title" },
        ...(kept.length || ready.length ? { voice: { type: "string", enum: [...kept, ...ready].map(v => v.name), description: "Whose voice. " + [...kept.map(v => `${v.name}: saved by the user${v.description ? ", " + v.description.slice(0, 150) : ""}`), ...ready.map(v => `${v.name}: ${v.description}`)].join(". ") } } : {}),
        ...(design ? { voice_description: { type: "string", description: "A new voice in words, instead of voice" }, ...(clones && can.may ? { save_voice_as: { type: "string", description: "A name under which the new voice is kept" } } : {}) } : {}),
        ...(can.feels ? { instructions: { type: "string", description: 'Only with the ready-made voices: how it is said, such as "whispering, a little afraid"' } } : {}), language: { type: "string", enum: Object.keys(can.languages), description: "The language of the text" } }, required: ["text", "title"] } } };
  }
  function wish(a) {
    const text = v => String(v || "").trim(), about = text(a.voice_description), lang = text(a.language).toLowerCase().split(/[-_]/)[0], body = { input: text(a.text), title: text(a.title).slice(0, 120) };
    if (about && can.has.includes("design")) body.description = about; else { const v = can.voices.find(v => [v.id, v.name.toLowerCase()].includes(text(a.voice).toLowerCase())) || can.voices[0]; if (text(a.voice) && v.name.toLowerCase() !== text(a.voice).toLowerCase() && v.id !== text(a.voice)) throw new Error(`there is no voice named ${text(a.voice)}. There is: ${can.voices.map(v => v.name).join(", ")}`); if (!v) throw new Error("describe the voice"); body.voice = v.id; if (v.kind === "ready" && can.feels && text(a.instructions)) body.instructions = text(a.instructions); }
    if (can.languages[lang]) body.language = lang; return body;
  }
  // Like produce() for songs. A designed voice that was saved speaks again as itself, so another take keeps the voice.
  async function produce(a, title, n, note, signal, other) {
    const begun = performance.now(); let made = 0; const tick = () => note((made ? one(made) + " s made" : state?.state === "loading" ? "loading the model" : "waiting for its turn") + ", " + secs((performance.now() - begun) / 1000)), timer = setInterval(tick, 500); tick();
    try {
      can = (await api("/api/audio")).speech; if (!can) throw new Error("The speech model is not available."); const body = wish(a), v = await make(body, signal, b => { made += b.length / 48000; }); if (!v) throw new Error("The server sent no speech."); if (v.unsaved) throw new Error("it could not be saved: " + v.unsaved);
      let saved = ""; if (!other && body.description && a.save_voice_as) { try { saved = (await api("/api/voices", { name: String(a.save_voice_as), speech: v.id })).name; } catch (e) { saved = null; v.why = e.message; } }
      const kind = Sounds.formats().includes("mp3") ? "mp3" : "wav", blob = await (await Sounds.file(v.url + "?format=" + kind, { signal })).blob(), id = Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 8); await Art.put(id, { png: blob });
      return { v, saved, song: { n, id, title, kind, facts: facts(v), text: [v.how && "How: " + v.how, body.input].filter(Boolean).join("\n\n"), made: v.id, voice: saved ? "saved" : v.kind } };
    } finally { clearInterval(timer); }
  }
  const told = ({ v, song, saved }) => `Speech ${song.n}, "${song.title}", is ready: ${one(v.seconds)} seconds, ${v.kind === "design" ? "with the voice you described" : "voice " + v.name}.${saved ? ` The voice is saved as "${saved}": give that name as voice to use it again.` : saved === null ? " The voice was not saved: " + v.why + "." : ""} The user sees it with a player.`;
  return { show, tool, produce, told, keeper, mayKeep: () => !!can?.may && can.has.includes("clone") };
})();
