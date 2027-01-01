"use strict";
// The Video tab, and the chat's tool for videos. A video is made on the server whether or not this page stays open (videos.py), and is kept there. The settings of the model are Studio() in app.js.
const Films = (() => {
  let can = null, now = null, timer = 0, shown = "", stills = [];
  const at = id => document.getElementById(id), say = (id, t) => { at(id).textContent = t; at(id).hidden = !t; }, failed = e => e.name === "AbortError" ? "" : e instanceof TypeError ? "Cannot reach the server. Is it still running?" : e.message;
  const PARTS = { prompt: "Reading the description", load: "Loading the model", move: "Loading the model", first: "Making a small version", larger: "Making it larger", second: "Working out the details", sound: "Making the sound", frames: "Drawing the frames", fill: "Filling in frames", depth: "Measuring the depth", smooth: "Filling in frames" };
  const working = v => v.status === "queued" || v.status === "in_progress", pause = (ms, signal) => new Promise((ok, no) => { const t = setTimeout(ok, ms); signal?.addEventListener("abort", () => { clearTimeout(t); no(new DOMException("", "AbortError")); }, { once: true }); });
  const doing = v => v.status === "queued" ? "Waiting for its turn" : (PARTS[v.part] || "Starting") + ", " + v.progress + "% of the whole", name = v => v.title || v.prompt.split(/[.\n]/)[0].slice(0, 80) || "Video";
  async function file(id, part = "video", signal) { const r = await fetch(`/v1/videos/${id}/content?part=${part}`, { headers: headers(), signal }); if (!r.ok) { const v = await r.json().catch(() => ({})); throw new Error(r.status === 401 ? "This server needs an API key. Enter it under Settings on the Chat tab." : v.error?.message || "HTTP " + r.status); } return r.blob(); }
  const facts = v => [v.size.replace("x", " × "), one(v.seconds) + " s", num(v.fps) + " frames per second", v.pictures?.length && (v.pictures.length === 1 ? "from a picture" : `from ${v.pictures.length} pictures`), v.kind === "depth" ? "depth map" : v.kind === "smooth" ? v.times + " times as many frames" : v.passes === 1 && "one pass", v.fill && `${v.fill - 1} of ${v.fill} frames filled in`, !v.kind && "seed " + v.seed, v.timings && "made in " + secs(v.timings.seconds)].filter(Boolean).join(" · ");
  const clean = t => String(t || "").replace(/[^\p{L}\p{N} _-]+/gu, "").trim().slice(0, 60) || "video";
  // A finished video with its player. The file is fetched once, with the key if the server wants one
  function player(id, title) {
    const v = el("video"); v.controls = true; v.loop = true; v.playsInline = true; v.preload = "metadata"; v.setAttribute("aria-label", title); let blob = null;
    file(id, "poster").then(b => { if (!v.src) v.poster = URL.createObjectURL(b); }).catch(() => {}); const got = file(id).then(b => { blob = b; v.src = URL.createObjectURL(b); return b; }); got.catch(e => { v.replaceWith(el("p", "muted small", "(This video cannot be shown: " + failed(e) + ")")); });
    return { v, blob: () => got, drop: () => { v.pause(); if (v.src) URL.revokeObjectURL(v.src); } };
  }
  const button = (text, on, kind = "btn small") => { const b = el("button", kind, text); b.type = "button"; b.onclick = on; return b; };

  // ---------------------------------------------------------------- the page
  async function show() {
    clearTimeout(timer); try { can = await api("/api/video"); } catch (e) { say("f-error", failed(e)); if (!at("films").hidden) timer = setTimeout(show, 5000); return; }
    if (!at("f-size").options.length) { const old = store.get("film", {}); at("f-size").append(pick("auto", "By the pictures, or landscape"), ...can.sizes.map(s => pick(s.size, s.size.replace("x", " × ") + ", up to " + Math.floor(s.seconds) + " s"))); if (old.size) at("f-size").value = old.size; if (old.seconds) at("f-seconds").value = old.seconds; if (at("f-size").selectedIndex < 0) at("f-size").selectedIndex = 0; }
    at("f-deep").hidden = !can.depths || !can.ffmpeg; at("f-more").hidden = !can.fills?.length || !can.ffmpeg; at("f-fill-box").hidden = !can.fills?.length; at("f-form").hidden = !can.maker || !can.ffmpeg; say("f-empty", !can.maker ? "LTX-2.5 is not set up yet, so no new videos can be made: name its files under Video model." : !can.ffmpeg ? "Making videos needs ffmpeg in the PATH of the server's computer." : ""); shelf();
    if (!at("films").hidden && can.made.some(working)) timer = setTimeout(show, 1500);
  }
  const faces = new Map();
  function shelf() {
    const all = can.made; at("f-none").hidden = !!all.length; if (!all.some(v => v.id === now)) now = all[0]?.id || null;
    at("f-made").replaceChildren(...all.map(v => {
      const b = el("button", "film-card"), f = el("span", "film-face"); b.type = "button"; b.setAttribute("aria-pressed", v.id === now); b.append(f, el("span", "", name(v)), el("span", "muted small", working(v) ? (v.status === "queued" ? "waiting" : v.progress + "%") : v.status === "completed" ? new Date(v.created_at * 1000).toLocaleDateString() : v.status === "failed" ? "not made" : "stopped")); b.onclick = () => { now = v.id; shelf(); };
      if (v.status === "completed") { let i = faces.get(v.id); if (!i) { i = el("img"); i.alt = ""; faces.set(v.id, i); file(v.id, "poster").then(x => { i.src = URL.createObjectURL(x); }).catch(() => faces.delete(v.id)); } f.append(i); } return b;
    })); look();
  }
  let playing = null;
  function look() {
    const v = can.made.find(v => v.id === now), key = v ? v.id + v.status : ""; if (key === shown) { if (v && working(v)) { at("f-doing").textContent = doing(v); at("f-far").style.width = v.progress + "%"; } return; } shown = key; playing?.drop(); playing = null; if (!v) return at("f-view").replaceChildren();
    const out = [el("h2", "", name(v))], row = el("div", "row"), go = async (what, ok) => { try { await api(`/v1/videos/${v.id}/${what}`, {}); if (ok) ok(); shown = ""; await show(); } catch (e) { toast(failed(e)); } };
    const gone = button("Delete", () => { if (gone.textContent === "Delete") { gone.textContent = "Delete for good?"; setTimeout(() => { gone.textContent = "Delete"; }, 4000); } else go("delete", () => { now = null; }); }), again = button("Use its settings", () => fillIn(v)); again.title = "Puts the description and the settings back into the form";
    if (working(v)) { const w = el("div", "film-wait"), t = el("span", "", doing(v)), bar = el("div", "bar"), i = el("i"); t.id = "f-doing"; i.id = "f-far"; i.style.width = v.progress + "%"; bar.append(i); w.append(t); out.push(w, bar); row.append(button("Stop", () => go("cancel")), el("span", "muted small", "You can close this page: the video is made all the same.")); }
    else if (v.status === "completed") {
      playing = player(v.id, name(v)); out.push(playing.v); const next = button("Go on from its end", async () => { try { await take(await file(v.id, "last"), "last frame"); at("f-prompt").focus(); toast("Its last frame is now the first picture of the next video. Describe how it goes on."); } catch (e) { toast(failed(e)); } }); next.title = "Its last frame becomes the first picture of the next video"; const more = button("Smoother", async () => { try { now = (await api("/v1/videos/smooth", { id: v.id, title: clean(name(v)) + ", smoother", seconds: 60 })).id; await show(); } catch (e) { toast(failed(e)); } }); more.title = "A second video with twice as many frames in the same time";
      row.append(button("Download", async () => { try { download(await playing.blob(), clean(name(v)).replace(/ /g, "-") + ".mp4"); } catch (e) { toast(failed(e)); } }, "btn small primary"), ...(v.kind ? [] : [next, again]), ...(can.fills?.length && v.kind !== "depth" && v.fps * 2 <= 120 ? [more] : []), gone);
    } else { const w = el("div", "film-wait"); w.append(el("span", "", (v.status === "failed" ? "This video was not made: " : "This video was stopped: ") + (v.error?.message || "") + ".")); out.push(w); const on = button("Go on", () => go("resume"), "btn small primary"); on.title = "Goes on from where it was"; on.disabled = !can.maker; row.append(...(v.kind ? [] : [on, again]), gone); }
    const d = el("details"); d.append(el("summary", "small", "Description"), el("pre", "", v.prompt)); d.hidden = !!v.kind; at("f-view").replaceChildren(...out, row, el("p", "muted small", facts(v)), d);
  }
  function fillIn(v) { at("f-prompt").value = v.prompt; at("f-name").value = v.title || ""; at("f-size").value = v.size; at("f-seconds").value = Math.round(v.seconds * 10) / 10; at("f-fps").value = v.fps; at("f-fill").value = v.fill || 1; at("f-seed").value = v.seed; at("f-passes").value = v.passes || 2; at("f-prompt").focus(); if (v.pictures?.length) toast("The pictures it was made from are not put back: add them again if you want them."); }
  const url = blob => new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = () => no(r.error); r.readAsDataURL(blob); });
  async function take(blob, title) {  // a picture for the next video: the first one begins it, the second ends it, others stand between
    if (stills.length >= (can?.pictures || 8)) return say("f-error", "A video can have up to " + (can?.pictures || 8) + " pictures."); let u; try { u = await url(blob); } catch { return say("f-error", "This file cannot be read."); }
    say("f-error", ""); const has = k => stills.some(s => s.at === k); stills.push({ u, title: title || "picture", at: !has("first") ? "first" : !has("last") ? "last" : "time", time: 1, strength: "" }); pictures();
  }
  function pictures() {
    at("f-pictures").replaceChildren(...stills.map((s, i) => {
      const row = el("div", "film-picture"), img = el("img"), box = el("div"), place = el("select", "btn small"), time = el("input"), firm = el("select", "btn small"), x = button("×", () => { stills.splice(i, 1); pictures(); }); x.setAttribute("aria-label", "Remove picture " + (i + 1)); img.src = s.u; img.alt = s.title;
      place.append(pick("first", "First frame"), pick("last", "Last frame"), pick("time", "At second…")); place.value = s.at; place.setAttribute("aria-label", "Where picture " + (i + 1) + " stands"); time.type = "number"; time.min = 0; time.max = 15; time.step = 0.1; time.value = s.time; time.hidden = s.at !== "time"; time.setAttribute("aria-label", "Second at which picture " + (i + 1) + " stands"); time.onchange = () => { s.time = Number(time.value); }; place.onchange = () => { s.at = place.value; time.hidden = s.at !== "time"; };
      firm.append(pick("", "Kept as usual"), pick("1", "Kept exactly"), pick("0.5", "Only a guide")); firm.value = s.strength; firm.setAttribute("aria-label", "How firmly picture " + (i + 1) + " is kept"); firm.onchange = () => { s.strength = firm.value; }; box.append(place, time, firm); row.append(img, box, x); return row;
    }));
  }
  function begin() {
    const drop = at("f-drop"), input = at("f-file"), all = async list => { for (const f of list) if (f.type.startsWith("image/")) await take(f, f.name); }; at("f-choose").onclick = () => input.click(); input.onchange = async () => { await all([...input.files]); input.value = ""; };
    drop.ondragover = e => { e.preventDefault(); drop.classList.add("over"); }; drop.ondragleave = () => drop.classList.remove("over"); drop.ondrop = e => { e.preventDefault(); drop.classList.remove("over"); all([...e.dataTransfer.files]); };
    at("f-deep-form").onsubmit = async e => {
      e.preventDefault(); say("f-error", ""); const f = at("f-deep-file").files[0]; if (!f) return say("f-error", "Choose a video first."); if (f.size > 45e6) return say("f-error", "This video has more than 45 MB. Cut out the part you need first.");
      at("f-deep-go").disabled = true; try { const v = await api("/v1/videos/depth", { video: await url(f), title: clean(f.name.replace(/\.\w+$/, "")) + ", depth", start: Number(at("f-deep-start").value) || 0, seconds: Number(at("f-deep-seconds").value) || 5 }); now = v.id; await show(); } catch (x) { say("f-error", failed(x)); } at("f-deep-go").disabled = false;
    };
    at("f-more-form").onsubmit = async e => {
      e.preventDefault(); say("f-error", ""); const f = at("f-more-file").files[0]; if (!f) return say("f-error", "Choose a video first."); if (f.size > 45e6) return say("f-error", "This video has more than 45 MB. Cut out the part you need first.");
      at("f-more-go").disabled = true; try { const v = await api("/v1/videos/smooth", { video: await url(f), title: clean(f.name.replace(/\.\w+$/, "")) + ", smoother", times: Number(at("f-more-times").value), start: Number(at("f-more-start").value) || 0, seconds: Number(at("f-more-seconds").value) || 5 }); now = v.id; await show(); } catch (x) { say("f-error", failed(x)); } at("f-more-go").disabled = false;
    };
    at("f-form").onsubmit = async e => {
      e.preventDefault(); say("f-error", ""); const prompt = at("f-prompt").value.trim(); if (!prompt) { say("f-error", "Describe the video first."); return at("f-prompt").focus(); }
      const body = { prompt, size: at("f-size").value, passes: Number(at("f-passes").value), title: at("f-name").value.trim(), pictures: stills.map(s => ({ image: s.u, at: s.at === "time" ? s.time : s.at, ...(s.strength ? { strength: Number(s.strength) } : {}) })) }; for (const [id, k] of [["f-seconds", "seconds"], ["f-fps", "fps"], ["f-seed", "seed"]]) if (at(id).value !== "") body[k] = Number(at(id).value);
      if (can.fills?.length && at("f-fill").value !== "1") body.fill = Number(at("f-fill").value); store.set("film", { size: body.size, seconds: body.seconds }); at("f-go").disabled = true; try { const v = await api("/v1/videos", body); now = v.id; await show(); } catch (x) { say("f-error", failed(x)); } at("f-go").disabled = false;
    };
  }

  // ---------------------------------------------------------------- the chat
  // How LTX-2.5 wants to be told what to show. Polish uses both too.
  const READS = `one flowing paragraph of four to eight sentences in the present tense, literal and precise, like a cinematographer's description of a single shot. Begin with the place, the time of day and the light, plainly ("Interior of a small bakery early in the morning, warm sunlight through a large window"): what is only hinted at, the video model makes up. Then the action, movements and gestures in the order in which they happen, what people and things look like, the camera (its angle, and how it moves), the style, and what is heard: sounds, music, voices. Put spoken words in "quotes" and say who speaks and how. Only as much as fits the length: about one or two actions in five seconds. One shot without cuts works best. No readable text, no lists.`, FROM = `do not describe again what it shows: describe what moves and changes, what the camera does and what is heard.`;
  const tool = draws => ({ type: "function", function: { name: "make_video", description: `Makes a short video with sound on this computer: from words, or from pictures that become frames of it. Use it when the user asks for a video, a clip or an animation, or to bring a picture to life. It takes several minutes, so make one, and another only if the user wants it. The user sees it in a player and can download it there.
Write the prompt yourself, in English, even if the user's wish is short: ${READS}
With a picture, ${FROM} ` + (draws ? `For full control over the look, make the first frame with make_picture (shape "wide"; "tall" for portrait), check it, and then use it here. ` : "") + `To go on with a video, give its number as continues: its last frame then begins the new one.`,
    parameters: { type: "object", properties: {
      prompt: { type: "string", description: "The complete description of the video" },
      picture: { type: "string", description: 'A picture that is the first frame: its number in this chat, such as "2", or "user 1" for the first picture the user attached' },
      last_picture: { type: "string", description: "A picture that is the last frame, named the same way. With picture, the video moves from one to the other" },
      continues: { type: "string", description: "The number of a video made in this chat, to go on from its last frame" },
      shape: { type: "string", enum: ["landscape", "portrait", "square"], description: "Default: the shape of the picture, or landscape" },
      seconds: { type: "number", description: "1 to 13. Default: 5. Up to 5 have the full size (1280 x 704), up to 7 are smaller (1024 x 576), longer ones smaller still (768 x 448)" },
      title: { type: "string", description: "A short name" },
      seed: { type: "integer", description: "A number. Another one gives another try. Default: random" } }, required: ["prompt"] } } });
  const mine = c => c.msgs.flatMap(m => m.calls || []).map(k => k.film).filter(Boolean), nth = (c, which) => mine(c).find(s => s.n === Number(String(which).match(/\d+/)?.[0]));
  // Waits for a video. If the page is closed meanwhile, the video is finished all the same and is then on the Video tab
  async function wait(id, signal, step) { for (let lost = 0; ;) { await pause(1500, signal); let v; try { v = await api("/v1/videos/" + id, null, signal); lost = 0; } catch (e) { if (e.name === "AbortError" || !(e instanceof TypeError) || ++lost > 20) throw e; continue; } if (!working(v)) return v; step(v); } }
  async function direct(c, m, k, stop) {
    const a = k.args || {}, redraw = () => { if (c === chat) fill(m, true); }, end = (state, text, picture) => { delete k.note; k.state = state; k.output = text; c.msgs.push({ role: "tool", id: k.id, content: text, ...(picture ? { picture } : {}) }); if (c === chat) fill(m); if (chats.includes(c)) save(); };
    if (typeof a.prompt !== "string" || !a.prompt.trim()) return end("failed", "Error: the prompt is missing. Describe the video.");
    if (c.msgs.slice(c.msgs.findLastIndex(x => x.role === "user") + 1).filter(x => x.role === "tool" && /^Video \d+ is ready/.test(x.content)).length >= 4) return end("failed", "Error: four videos were made for this message already. Ask the user how to go on.");
    const old = a.continues ? nth(c, a.continues) : null; if (a.continues && !old) return end("failed", `Error: there is no video "${a.continues}". Videos made in this chat: ${mine(c).map(s => s.n).join(", ") || "none"}.`);
    const begun = performance.now(); let words = "waiting for its turn", id = null; const tick = () => { k.note = (state?.state === "loading" ? "loading the model" : words) + ", " + secs((performance.now() - begun) / 1000); redraw(); }, clock = setInterval(tick, 1000); tick();
    try {
      const body = { prompt: a.prompt.trim(), title: String(a.title || "").trim().slice(0, 80) };
      if (old) body.image = await url(await file(old.id, "last", stop.signal)); for (const [from, to] of [["picture", "image"], ["last_picture", "last_image"]]) if (a[from] && !(old && to === "image")) { body[to] = await original(c, a[from]); if (!body[to]) return end("failed", `Error: there is no picture "${a[from]}". Pictures made in this chat: ${inChat(c).map(p => p.n).join(", ") || "none"}. Pictures from the user: ${c.msgs.flatMap(m => m.role === "user" && m.images || []).map((_, i) => "user " + (i + 1)).join(", ") || "none"}.`); }
      if (["landscape", "portrait", "square"].includes(a.shape)) body.size = a.shape; if (Number(a.seconds) > 0) body.seconds = Math.min(13, Math.max(1, Number(a.seconds))); if (Number.isInteger(a.seed) && a.seed >= 0) body.seed = a.seed % 4294967296;
      let v = await api("/v1/videos", body, stop.signal); id = v.id; v = await wait(id, stop.signal, v => { words = v.status === "queued" ? "waiting for its turn" : (PARTS[v.part] || "starting").toLowerCase() + `, ${v.progress}%`; }); if (v.status !== "completed") throw new Error((v.error?.message || "it was stopped") + ". What was done so far is kept: the user can let it go on, on the Video tab.");
      const n = Math.max(0, ...mine(c).map(s => s.n)) + 1; k.film = { n, id, title: name(v), facts: facts(v) }; let seen = null;
      if (sees(stop.model)) try { const b = await file(id, "sheet"); seen = Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 8); await Art.put(seen, { png: b, seen: await picture(b) }); } catch { seen = null; }
      end("done", `Video ${n} is ready: ${v.size.replace("x", " x ")}, ${one(v.seconds)} seconds, with sound, seed ${v.seed}. The user sees it in a player they can also download it from.` + (seen ? " Six of its frames are attached for you, in order, three in a row. If something important is wrong, say so, and offer another try with a better prompt; you cannot hear its sound." : " You cannot see it: ask the user how it is."), seen);
    } catch (e) { if (e.name === "AbortError") { if (id) api(`/v1/videos/${id}/cancel`, {}).catch(() => {}); throw e; } end("failed", "Error: no video was made. " + failed(e)); } finally { clearInterval(clock); delete k.note; }
  }
  const boxes = new WeakMap();
  function box(k) {
    const s = k.film; if (s) {
      if (boxes.has(k)) return boxes.get(k); const w = el("div", "tool film-chat"), f = el("div", "film"), p = player(s.id, s.title), d = el("details"), row = el("div", "row"); d.append(el("summary", "small", "Description"), el("pre", "", String(k.args?.prompt || "")));
      row.append(button("Download", async () => { try { download(await p.blob(), clean(s.title).replace(/ /g, "-") + ".mp4"); } catch (e) { toast(failed(e)); } }), el("span", "muted small", s.facts)); f.append(p.v, row, d); w.append(el("p", "", `${s.title} (video ${s.n})`), f); boxes.set(k, w); return w;
    }
    const b = el("div", "tool"), d = el("details"); d.open = !!k.open; d.ontoggle = () => { if (d.isConnected) k.open = d.open; }; d.append(el("summary", "", k.state === "failed" ? "No video was made" : "Making a video" + (k.note ? ": " + k.note : "…")), el("pre", "", String(k.args?.prompt || ""))); if (k.output !== undefined) d.append(el("pre", "", k.output)); b.append(d); return b;
  }
  // For save_file: the video, its name and what to tell the model about it
  async function export_(c, a, signal) {
    const s = nth(c, a.what); if (!s) throw new Error(`there is no "${a.what}". Videos made in this chat: ${mine(c).map(s => "video " + s.n).join(", ") || "none"}.`); const asked = String(a.path || "").trim().replace(/\\/g, "/"), ending = /\.(\w{2,5})$/.exec(asked)?.[1].toLowerCase(); if (ending && ending !== "mp4") throw new Error(`a video is saved as .mp4, not as .${ending}.`);
    return { blob: await file(s.id, "video", signal), path: ending ? asked : (asked && !asked.endsWith("/") ? asked : asked + clean(s.title).replace(/ /g, "-")) + ".mp4", says: "H.264 with AAC sound, which every browser plays." };
  }
  return { READS, FROM_PICTURE: FROM[0].toUpperCase() + FROM.slice(1), stills: () => stills, show, begin, take, tool, direct, box, export: export_, made: mine };
})();
