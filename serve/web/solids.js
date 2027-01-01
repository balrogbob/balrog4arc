"use strict";
// The 3D tab, and the chat's tool for 3D models. The models stay on the server (solids.py, Shelf); viewer.js shows them. The settings of the model that makes them are Studio() in app.js.
const Solids = (() => {
  let can = null, work = null, image = null, looked = 0, open_ = null, now = null;
  const at = id => document.getElementById(id), say = (id, t) => { at(id).textContent = t; at(id).hidden = !t; }, failed = e => e.name === "AbortError" ? "" : e instanceof TypeError ? "Cannot reach the server. Is it still running?" : e.message;
  const COUNTS = [1000, 3000, 5000, 10000, 30000, 100000, 300000, 1000000], SIDE = { front: "Front", back: "Back", side: "A side", left: "Side, facing left", right: "Side, facing right", "": "Leave out" };
  const KINDS = { glb: "Whole model (.glb), with all its maps", stl: "Shape for 3D printing (.stl)", obj: "OBJ with its maps (.zip)", color: "Colour map (.png)", normal: "Relief map, OpenGL (.png)", normal_dx: "Relief map, DirectX (.png)", roughness: "Roughness map (.png)", metallic: "Metal map (.png)", occlusion: "Occlusion map, dark in folds (.png)", height: "Height map, 16 bits, for displacement and parallax (.png)" };
  const STAGES = { pictures: "Looking at the picture", structure: "Finding the rough form", "rough shape": "Shaping", "fine shape": "Shaping the details", colours: "Colouring", surface: "Building the surface", "surface colours": "Painting the surface", model: "Making the triangles" };
  const where = (id, t, x, kind) => `/v1/3d/models/${id}?` + [t && "triangles=" + t, x && "texture=" + x, kind && "format=" + kind].filter(Boolean).join("&");
  async function file(url, options) { const r = await fetch(url, { headers: headers(), cache: "no-store", ...options }); if (!r.ok) { const v = await r.json().catch(() => ({})); throw Object.assign(new Error(r.status === 401 ? "This server needs an API key. Enter it under Settings on the Chat tab." : v.error?.message || "HTTP " + r.status), { code: v.error?.code }); } return r; }
  async function make(body, signal, step) {  // returns what the last event says about the model
    const r = await file("/v1/3d/models", { method: "POST", body: JSON.stringify({ ...body, stream: true }), signal }), reader = r.body.pipeThrough(new TextDecoderStream()).getReader(); let buf = "", made = null;
    while (true) {
      const x = await reader.read(); if (x.done) throw new Error("The connection to the server was lost."); buf += x.value;
      for (let k; (k = buf.indexOf("\n\n")) >= 0; buf = buf.slice(k + 2)) {
        const line = buf.slice(0, k); if (!line.startsWith("data: ")) continue; if (line === "data: [DONE]") return made;
        const v = JSON.parse(line.slice(6)); if (v.error) throw new Error(v.error.message); if (v.type === "3d.progress") step?.(v); if (v.type === "3d.completed") made = v;
      }
    }
  }
  // One file of a model. If it is not there with these numbers, it is made first
  async function get(id, triangles, texture, kind, signal, step) {
    try { return await (await file(where(id, triangles, texture, kind), { signal })).blob(); } catch (e) { if (e.code !== "make_again") throw e; }
    await make({ again: id, triangles, texture }, signal, step); return await (await file(where(id, triangles, texture, kind), { signal })).blob();
  }
  const clean = t => String(t || "").replace(/[^\p{L}\p{N} _-]+/gu, "").trim().slice(0, 60) || "model", named = (title, t, kind) => clean(title) + (t ? "-" + (t < 1000 ? t : t / 1000 + "k") : "") + ({ glb: ".glb", stl: ".stl", obj: ".zip" }[kind] || "-" + kind.replace("_dx", "-directx") + ".png");
  function give(blob, name) { const l = el("a"), url = URL.createObjectURL(blob); l.href = url; l.download = name; document.body.append(l); l.click(); l.remove(); setTimeout(() => URL.revokeObjectURL(url), 60000); }
  // A view with everything one can do with a model: turn it, try other numbers of triangles, download it. v: id, triangles, texture, title
  function panel(v, made) {
    const p = Viewer.show(where(v.id, v.triangles, v.texture), v.title), row = el("div", "row"), count = el("select", "btn"), size = el("select", "btn"), kind = el("select", "btn"), go = el("button", "btn primary", "Download"), note = el("span", "muted small"); let stop = null, gone = false;
    for (const [s, name, all, is] of [[count, "Triangles", [...new Set([...COUNTS, v.triangles])].sort((a, b) => a - b).map(n => [n, num(n) + " triangles"]), v.triangles], [size, "Size of the maps", [512, 1024, 2048, 4096].map(n => [n, n + " px maps"]), v.texture], [kind, "File", Object.entries(KINDS), "glb"]]) { s.append(...all.map(([a, b]) => pick(a, b))); s.value = is; s.setAttribute("aria-label", name); }
    go.type = "button"; note.setAttribute("role", "status"); row.append(count, size, kind, go, note); p.box.append(row);
    const busy_ = on => { count.disabled = size.disabled = kind.disabled = on; go.textContent = on ? "Stop" : "Download"; };
    async function run(save) {
      if (stop) return stop.abort(); const t = Number(count.value), x = Number(size.value), k = save ? kind.value : "glb", me = stop = new AbortController(), begun = performance.now(); let doing = "Getting it"; busy_(true); const tick = setInterval(() => { note.textContent = doing + ", " + secs((performance.now() - begun) / 1000); }, 300);
      try {
        const b = await get(v.id, t, x, k, me.signal, s => { doing = STAGES[s.stage] || doing; }); if (gone || t !== v.triangles || x !== v.texture) { gone = false; v = { ...v, triangles: t, texture: x }; p.turnTo(where(v.id, t, x)); made?.(v); } if (save) give(b, named(v.title, t, k)); note.textContent = "";
      } catch (e) { note.textContent = failed(e); if (!save || e.name === "AbortError") { count.value = v.triangles; size.value = v.texture; } } finally { clearInterval(tick); stop = null; busy_(false); }
    }
    count.onchange = size.onchange = () => run(false); go.onclick = () => run(true); p.failed = e => { gone = e.code === "make_again"; if (gone && !stop) run(false); }; p.is = () => [v.triangles, v.texture]; return p;
  }

  // ---------------------------------------------------------------- the page
  async function show() {
    try { can = await api("/api/3d"); } catch (e) { say("d-error", e.message); return; }
    at("d-form").hidden = !can.maker; say("d-empty", can.maker ? "" : "Pixal3D is not set up yet, so no new models can be made: name its files under 3D model."); shelf(); if (!now && can.made.length) look(can.made[0]);
  }
  function shelf() {
    at("d-made").replaceChildren(...can.made.map(m => {
      const b = el("button", "solid-card"), i = el("img"), name = m.title || "3D model"; b.type = "button"; i.alt = ""; b.append(i, el("span", "", name), el("span", "muted small", new Date(m.t * 1000).toLocaleDateString())); b.setAttribute("aria-pressed", m.id === now); b.onclick = () => look(m);
      file(where(m.id, 0, 0, "front")).then(r => r.blob()).then(x => { i.src = URL.createObjectURL(x); i.onload = () => URL.revokeObjectURL(i.src); }).catch(() => i.remove()); return b;
    })); at("d-none").hidden = !!can.made.length;
  }
  function look(m, t, x) {
    now = m.id; const last = m.models?.at(-1) || [100000, 2048]; open_?.stop(); open_ = panel({ id: m.id, title: m.title || "model", triangles: t || last[0], texture: x || last[1] }); const h = el("h2", "", m.title || "3D model"), fix = el("button", "btn small", "Repair"), note = el("p", "muted small"), gone = el("button", "btn small", "Delete"); gone.type = "button";
    gone.onclick = async () => { if (gone.textContent === "Delete") { gone.textContent = "Delete for good?"; setTimeout(() => { gone.textContent = "Delete"; }, 4000); return; } try { await api(`/v1/3d/models/${m.id}/delete`, {}); now = null; open_.stop(); at("d-view").replaceChildren(); show(); } catch (e) { toast(e.message); } };
    fix.type = "button"; fix.title = "Looks for holes and other errors in the mesh and repairs them, as a new model beside this one"; note.setAttribute("role", "status"); note.hidden = true; const seen = open_;
    fix.onclick = async () => { fix.disabled = true; note.hidden = false; note.textContent = "Checking…"; try { const [t, x] = seen.is(), v = await mend(m.id, t, x, {}); if (v.changed) { can = await api("/api/3d"); shelf(); const made = can.made.find(q => q.id === v.id); if (made && now === m.id) { look(made, t, x); at("d-view").querySelector("[role=status]").hidden = false; at("d-view").querySelector("[role=status]").textContent = plainly(v.says); } } else note.textContent = plainly(v.says); } catch (e) { note.textContent = failed(e); } fix.disabled = false; };
    const top = el("div", "row"); top.append(h, el("span", "grow"), fix, gone); at("d-view").replaceChildren(top, note, open_.box, el("p", "muted small", ["detail " + m.resolution, "seed " + m.seed, "made from " + (m.sides.length === 1 ? "one picture" : m.sides.length + " sides")].join(" · "))); for (const b of at("d-made").children) b.setAttribute("aria-pressed", can.made[[...at("d-made").children].indexOf(b)]?.id === now);
  }
  const url = blob => new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = () => no(r.error); r.readAsDataURL(blob); });
  async function take(blob, name) {  // a picture for the next model
    say("d-error", ""); const me = ++looked; try { image = await url(blob); } catch { return say("d-error", "This file cannot be read."); } at("d-name").value = clean((name || "").replace(/\.\w+$/, "")).replace(/^model$/, ""); cut(me);
  }
  async function several(list) {  // a picture for each side
    if (list.length > 4) return say("d-error", "Choose at most four pictures: one for each side."); say("d-error", ""); const me = ++looked; let all;
    try { all = await Promise.all(list.map(url)); } catch { return say("d-error", "One of these files cannot be read."); } if (me !== looked) return; image = all; at("d-name").value = ""; cut(me);
  }
  const given = files => { const f = [...files].sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true })); if (f.length > 1) several(f); else if (f[0]) take(f[0], f[0].name); };
  async function cut(me = ++looked) {
    const apart = Array.isArray(image); at("d-ways").disabled = apart;
    at("d-views").replaceChildren(el("p", "muted small", "Looking for the sides…")); at("d-go").disabled = true;
    try {
      const v = await api("/v1/3d/views", apart ? { images: image } : { image, views: at("d-ways").value }); if (me !== looked) return;
      at("d-views").replaceChildren(...v.pictures.map((p, i) => { const f = el("figure", "solid-side"), g = el("img"), s = el("select", "btn small"); g.src = p; g.alt = "Part " + (i + 1) + " of the picture"; s.setAttribute("aria-label", "What part " + (i + 1) + " shows"); s.append(...Object.entries(SIDE).map(([a, b]) => pick(a, b))); s.value = v.sides[i]; f.append(g, s); return f; })); at("d-go").disabled = false;
      say("d-hint", apart ? "One picture for each side. Check what each one shows: exactly one must be the front." : v.pictures.length === 4 ? "Which way each side faces is found out by itself." : "One picture of the front: the back and the sides are made up. A sheet with all four sides gives a truer model.");
    } catch (e) { if (me === looked) { at("d-views").replaceChildren(); say("d-error", failed(e)); } }
  }
  function begin() {
    const drop = at("d-drop"), pickFile = at("d-file"); at("d-choose").onclick = () => pickFile.click(); pickFile.onchange = () => { given(pickFile.files); pickFile.value = ""; }; at("d-ways").onchange = () => { if (image) cut(); };
    drop.ondragover = e => { e.preventDefault(); drop.classList.add("over"); }; drop.ondragleave = () => drop.classList.remove("over"); drop.ondrop = e => { e.preventDefault(); drop.classList.remove("over"); given(e.dataTransfer.files); };
    at("d-count").append(...COUNTS.map(n => pick(n, num(n) + ({ 5000: ", for games on phones", 10000: ", for games", 100000: ", fine", 1000000: ", for printing" }[n] || "")))); at("d-count").value = 100000;
    at("d-form").onsubmit = async e => {
      e.preventDefault(); if (work) return work.abort(); if (!image) return say("d-error", "Choose a picture first."); say("d-error", ""); const sides = [...at("d-views").querySelectorAll("select")].map(s => s.value || null), title = at("d-name").value.trim(), t = Number(at("d-count").value), x = Number(at("d-size").value);
      const body = { ...(Array.isArray(image) ? { images: image } : { image, views: sides.length === 4 ? 4 : 1 }), sides, resolution: Number(at("d-detail").value), triangles: t, texture: x, title, ...(at("d-seed").value !== "" ? { seed: Number(at("d-seed").value) } : {}) }, stop = work = new AbortController(), begun = performance.now(), bar = at("d-bar"); let doing = "Waiting for its turn", moving = false;
      at("d-go").textContent = "Stop"; bar.hidden = false; bar.firstElementChild.style.width = "0%"; const tick = setInterval(() => { at("d-note").textContent = (state?.state === "loading" && !moving ? "Loading the model" : doing) + ", " + secs((performance.now() - begun) / 1000); }, 200);
      try { const v = await make(body, stop.signal, s => { moving = true; doing = STAGES[s.stage] || "Working"; bar.firstElementChild.style.width = s.at + "%"; }); can = await api("/api/3d"); shelf(); const m = can.made.find(m => m.id === v.id); if (m) look(m, t, x); at("d-note").textContent = "Made in " + secs((performance.now() - begun) / 1000) + "."; }
      catch (x) { say("d-error", failed(x)); at("d-note").textContent = ""; } finally { clearInterval(tick); work = null; at("d-go").textContent = "Make 3D model"; bar.hidden = true; }
    };
  }

  // ---------------------------------------------------------------- the chat
  const RELIEF = "The relief map (tangent-space normal map, OpenGL style) carries the fine detail that a low triangle count lacks. In .glb it is already connected. As its own file: load it as non-colour (linear) data, never sRGB, into the material's normal map input at strength 1, on the mesh with the same triangle count and no other, because every count has its own UVs. Unity, Blender, Godot and three.js take it as it is; Unreal and other DirectX engines need the variant with green turned over.",
    MAPS = " The occlusion map (ambient occlusion: grey, linear, dark in folds and creases) dims only light from all around; it is in the .glb too, in the red channel beside roughness (green) and metal (blue), the usual ORM order. The height map (16-bit grey .png, linear) holds how far the fine surface lies above or below the triangles: height = (value - 0.5) x scale, in the units of the .glb, where the object is about 1 tall. save_file tells you the scale. It is a separate file, not in the .glb. Uses: displacement or tessellation (midlevel 0.5, strength = scale; the mesh must be subdivided in the engine first, since 5,000 corners cannot move finely), parallax occlusion (white is top; suits broad flat parts, edges of the UV patches can show), or as a bump map where no normal map is possible. Do not use it as bump together with the relief map, which already holds the same detail; with real displacement leave the relief map off or weak for the same reason. For real-time work the relief and occlusion maps usually suffice.";
  const tool = draws => ({ type: "function", function: { name: "make_3d_model", description: `Makes a textured 3D model from a picture, on this computer, in about two minutes. Use it when the user wants a 3D model, a game asset, a prototype or something to print in 3D. The user sees the result in a view they can turn, and can download it there.
It needs a picture of ONE object, best a sheet with four views: front, side, back, other side. ` + (draws ? `Make the sheet with make_view_sheet first: it paints the four matching views and puts them in order. Then give its number here as picture. Only if that fails, use make_picture with shape "sheet".
For people, characters and faces call this tool with detail "finest", triangles 300000 and texture 4096: without them the face has no proper eyes. If the user has attached a picture for each side, give them as front, back, facing_left and facing_right.
` : `The user has to attach the picture. Tell them what works: the views in one row or in two rows of two, the same object at the same size, complete, with gaps between them, on a plain background, evenly lit, without text. They can also attach a picture for each side: then give them as front, back, facing_left and facing_right. `) + `One picture of the front alone also works, but then back and sides are guesses.
Triangles: 1,000-3,000 for small or distant things in real time, 5,000-10,000 for game characters and props, 30,000 for main characters, 100,000 (default) to look at closely, 300,000 or more for film or printing. A model once made can be had with any other count in about 20 seconds: give model instead of picture. ${RELIEF} Occlusion and height maps (displacement, parallax, bump) can be saved too, with save_file.`,
    parameters: { type: "object", properties: {
      picture: { type: "string", description: 'The number of a picture made in this chat, such as "2", or "user 1" for the first picture the user attached' },
      front: { type: "string", description: "Instead of picture, when every side has a picture of its own: the one of the front, as a number like in picture. Give at least one of the next three with it" },
      back: { type: "string", description: "With front: the picture of the back" },
      facing_left: { type: "string", description: "With front: the side picture in which the object faces left" },
      facing_right: { type: "string", description: "With front: the side picture in which the object faces right" },
      model: { type: "string", description: "Instead of picture: the number of a 3D model made in this chat, to make it again with other triangles or texture" },
      title: { type: "string", description: "A short name for the object" },
      triangles: { type: "integer", description: "500 to 2,000,000. Default: 100000" },
      texture: { type: "integer", enum: [512, 1024, 2048, 4096], description: "Width of its maps in pixels. Default: 2048; 1024 is enough up to 10,000 triangles" },
      detail: { type: "string", enum: ["normal", "finest"], description: "Default: normal, about one minute. finest: about three minutes. Use finest for people, characters and faces" },
      views: { type: "string", enum: ["auto", "1", "4"], description: "How many views the picture has. Default: auto" },
      seed: { type: "integer", description: "A number. Another one gives another try from the same picture. Default: random" } }, required: [] } } });
  const mine = c => c.msgs.flatMap(m => m.calls || []).map(k => k.solid).filter(Boolean), whole = v => Number.isFinite(Number(v)) && v !== null && v !== "" && v !== undefined ? Math.round(Number(v)) : null, near = (v, d) => [512, 1024, 2048, 4096].reduce((a, b) => Math.abs(b - (whole(v) || d)) < Math.abs(a - (whole(v) || d)) ? b : a), few = v => Math.min(2e6, Math.max(500, v));
  async function sculpt(c, m, k, stop) {
    const a = k.args || {}, redraw = () => { if (c === chat) fill(m, true); }, end = (state, text, picture) => { delete k.note; k.state = state; k.output = text; c.msgs.push({ role: "tool", id: k.id, content: text, ...(picture ? { picture } : {}) }); if (c === chat) fill(m); if (chats.includes(c)) save(); };
    const own = [["front", a.front], ["left", a.facing_left], ["back", a.back], ["right", a.facing_right]].filter(x => x[1]), parts = own.length && !a.picture ? [] : null;
    if (parts) {
      if (!a.front) return end("failed", "Error: the picture of the front is missing. Give it as front, or a whole sheet as picture.");
      for (const [, n] of own) { const p = await original(c, n); if (!p) return end("failed", `Error: there is no picture "${n}". Pictures made in this chat: ${inChat(c).map(p => p.n).join(", ") || "none"}.`); parts.push(p); }
    }
    const old = a.model && !a.picture && !parts ? mine(c).find(s => s.n === Number(String(a.model).match(/\d+/)?.[0])) : null, source = old || !a.picture ? null : await original(c, a.picture);
    const drawn = source && !/user|attach/i.test(a.picture) ? inChat(c).find(p => p.n === Number(String(a.picture).match(/\d+/)?.[0])) : null;  // a view sheet says which side is where
    if (!old && !source && !parts) return end("failed", `Error: ${a.picture || a.model ? `there is no ${a.picture ? "picture" : "3D model"} "${a.picture || a.model}"` : "name the picture"}. Pictures made in this chat: ${inChat(c).map(p => p.n).join(", ") || "none"}. 3D models: ${mine(c).map(s => s.n).join(", ") || "none"}.`);
    if (c.msgs.slice(c.msgs.findLastIndex(x => x.role === "user") + 1).filter(x => x.role === "tool" && /^3D model \d+ is ready/.test(x.content)).length >= 8) return end("failed", "Error: eight 3D models were made for this message already. Ask the user how to go on.");
    const t = few(whole(a.triangles) || old?.triangles || 100000), x = near(a.texture, old?.texture || 2048), title = String(a.title || old?.title || "3D model").trim().slice(0, 80), begun = performance.now(); let doing = "waiting for its turn", moving = false;
    const tick = () => { k.note = (state?.state === "loading" && !moving ? "loading the model" : doing) + ", " + secs((performance.now() - begun) / 1000); redraw(); }, timer = setInterval(tick, 500); tick();
    try {
      const v = await make(old ? { again: old.id, triangles: t, texture: x } : { ...(parts ? { images: parts, sides: own.map(x => x[0]) } : { image: source, views: ["1", "4"].includes(String(a.views)) ? Number(a.views) : "auto" }), ...(drawn?.sides ? { sides: drawn.sides, views: 4 } : {}), ...(a.detail === "finest" ? { resolution: 1536 } : {}), title, triangles: t, texture: x, ...(whole(a.seed) >= 0 && a.seed != null ? { seed: whole(a.seed) % 4294967296 } : {}) }, stop.signal, s => { moving = true; doing = (STAGES[s.stage] || "working").toLowerCase() + ` ${s.at}%`; });
      if (!v) throw new Error("the server sent no model."); const n = Math.max(0, ...mine(c).map(s => s.n)) + 1; k.solid = { n, id: v.id, title, triangles: t, texture: x };
      let seen = null; if (sees(stop.model)) try { const b = await Viewer.sheet(where(v.id, t, x)); seen = Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 8); await Art.put(seen, { png: b, seen: await picture(b) }); } catch { seen = null; }
      end("done", `3D model ${n} is ready: "${title}", ${num(v.made ?? t)} triangles, maps of ${x} x ${x} pixels${v.sides ? ", made from " + (v.sides.length === 1 ? "one view" : v.sides.length + " views") : ""}. The user sees it in a view they can turn and download from.` + (seen ? " Four sides of it are attached for you: if something important is wrong, such as a missing part or a wrong back, say so or try again with a better sheet." : "") + ` Save it with save_file, what: "model ${n}", when the user or the work needs the file.`, seen);
    } catch (e) { if (e.name === "AbortError") throw e; end("failed", "Error: no 3D model was made. " + failed(e)); } finally { clearInterval(timer); delete k.note; }
  }
  // Repairs: a model of this chat becomes a new one beside it, a file of the workspace gets a repaired copy
  // Blender (MCP) is the next step when the repair does not do: the model is told so in the tool's description and in every result.
  const inBlender = () => {
    const t = mcpTools().map(t => t.function.name).find(n => n.endsWith("__execute_blender_code")); if (t) return { on: true, tool: t };
    const s = (space?.mcp?.servers || []).find(s => /blender/i.test(s.name) && s.here); return s ? { on: false, name: s.name } : null;
  };
  const beyond = () => { const b = inBlender(); return !b ? "" : b.on ? ` If this does not satisfy the user, do not give up and do not just repeat it: work on the mesh yourself in Blender, with ${b.tool}.` : ` If this does not satisfy the user, the mesh can be worked on in Blender: ask the user to open Blender and to tick "${b.name}" in the Workspace panel, then you get its tools.`; };
  const cleanup = work => ({ type: "function", function: { name: "cleanup_model", description: `Checks a 3D model and repairs its mesh, on this computer, within seconds: closes holes, separates edges and points where more than two faces meet ("non-manifold"), removes double and empty faces, turns faces the right way round. Textures, maps and everything that is not broken stay as they are, and the first model is kept. Use it only when the user asks for a repair or reports a problem with the mesh, such as holes, or errors in a slicer or a game engine. Do not run it on your own after making a model. It says what it found and did, also when nothing was wrong. It does not change the design: a missing leg or a wrong shape needs a new model, and parts that pass through each other stay that way.${beyond()}${inBlender()?.on ? ` Blender needs a file: ${work ? "save a model of this chat with save_file first and import it by its whole path" : "ask the user for the whole path of the downloaded model and import it"} with bpy.ops.import_scene.gltf(filepath=...) for a .glb or bpy.ops.wm.stl_import(filepath=...) for a .stl. In Blender Z points up, also after importing a .glb. Look at what is wrong and change it. Then select only what belongs to the model, not what was in the scene before, and export it under a new name with bpy.ops.export_scene.gltf(filepath=..., export_format='GLB', use_selection=True).` : ""}`,
    parameters: { type: "object", properties: {
      model: { type: "string", description: 'The number of a 3D model made in this chat, such as "model 1"' },
      ...(work ? { file: { type: "string", description: "Instead of model: a .glb or .stl file in the workspace, from any program" }, save_as: { type: "string", description: "With file: where the repaired copy goes. Default: beside it, with -repaired in its name" } } : {}),
      close: { type: "string", enum: ["holes", "all", "none"], description: "holes (default): closes holes, but leaves openings that look meant, such as the border of a flat sheet or of an open bowl. all: closes those, too, which printing needs. none: closes nothing" },
      specks: { type: "boolean", description: "Also remove loose parts smaller than 1% of the model. Default: false" } }, required: [] } } });
  const plainly = t => t.replace(/; "specks": true removes them/g, "").replace(/: "close": "all" closes everything/g, "");
  const mend = (id, t, x, how, signal) => api(`/v1/3d/models/${id}/clean`, { ...(t ? { triangles: t } : {}), ...(x ? { texture: x } : {}), ...how }, signal);
  async function tidy(c, m, k, stop) {
    const a = k.args || {}, end = (state, text) => { delete k.note; k.state = state; k.output = text; c.msgs.push({ role: "tool", id: k.id, content: text + (/[.!?:]\s*$/.test(text) || !beyond() ? "" : ".") + beyond() }); if (c === chat) fill(m); if (chats.includes(c)) save(); }, how = { close: ["all", "none"].includes(a.close) ? a.close : "holes", specks: a.specks === true || a.specks === "true" };
    k.note = "checking"; if (c === chat) fill(m, true);
    try {
      if (a.file) {
        if (!settings.ws || !space?.folder) throw new Error("no workspace is in use, so files cannot be reached. Name a model of this chat.");
        const r = await api("/api/tools/call", { name: "cleanup_model", arguments: { path: a.file, ...(a.save_as ? { save_as: a.save_as } : {}), ...how }, folder: space.folder, chat: home(c) }, stop.signal); return end(r.ok ? "done" : "failed", r.output);
      }
      const all = mine(c), n = Number(String(a.model ?? "").match(/\d+/)?.[0]), s = a.model == null && all.length === 1 ? all[0] : all.find(s => s.n === n); if (!s) throw new Error(`${a.model == null ? "name the model" : `there is no 3D model "${a.model}"`}. Made in this chat: ${all.map(s => "model " + s.n).join(", ") || "none"}.`);
      let v; try { v = await mend(s.id, s.triangles, s.texture, how, stop.signal); } catch (e) { if (e.name === "AbortError") throw e; await get(s.id, s.triangles, s.texture, "glb", stop.signal); v = await mend(s.id, s.triangles, s.texture, how, stop.signal); }  // it may have to be made again first
      if (!v.changed) return end("done", `Model ${s.n}: ${v.says} No new model was made.`);
      const next = Math.max(...all.map(s => s.n)) + 1; k.solid = { n: next, id: v.id, title: v.title, triangles: s.triangles, texture: s.texture };
      end("done", `${v.says} The result is 3D model ${next}, which the user sees in a view they can turn and download from. Model ${s.n} is still there. Save the new one with save_file, what: "model ${next}", when the user or the work needs the file.`);
    } catch (e) { if (e.name === "AbortError") throw e; end("failed", "Error: nothing was repaired: " + failed(e)); } finally { delete k.note; }
  }
  const boxes = new WeakMap();
  function box(k, m) {
    const s = k.solid; if (s) {
      if (boxes.has(k)) { const b = boxes.get(k); setTimeout(() => b.ask()); return b.wrap; } const p = panel(s), w = el("div", "tool solid-chat"); w.append(el("p", "", `${s.title} (model ${s.n})`), ...(k.name === "cleanup_model" ? [el("p", "muted small", plainly((k.output || "").split(" The result is ")[0]))] : []), p.box); p.wrap = w; boxes.set(k, p); return w;
    }
    const b = el("div", "tool"), d = el("details"); d.open = !!k.open; d.ontoggle = () => { if (d.isConnected) k.open = d.open; }; if (k.name === "cleanup_model") d.append(el("summary", "", k.state === "failed" ? "The 3D model was not repaired" : k.output !== undefined ? "Checked the 3D model" : "Checking the 3D model…")); else d.append(el("summary", "", k.state === "failed" ? "No 3D model was made" : "Making a 3D model" + (k.note ? ": " + k.note : "…"))); if (k.output !== undefined) d.append(el("pre", "", k.output)); b.append(d); return b;
  }
  // For save_file: a model or one of its maps. Returns the file, its name and what to tell the model about it
  const PARTS = { model: "", relief: "normal", normal: "normal", relief_directx: "normal_dx", color: "color", colour: "color", roughness: "roughness", metal: "metallic", metallic: "metallic", occlusion: "occlusion", ao: "occlusion", height: "height", displacement: "height", bump: "height", parallax: "height" };
  async function export_(c, a, signal) {
    const s = mine(c).find(s => s.n === Number(String(a.what).match(/\d+/)?.[0])); if (!s) throw new Error(`there is no "${a.what}". 3D models made in this chat: ${mine(c).map(s => "model " + s.n).join(", ") || "none"}.`);
    const part = String(a.part || "model").toLowerCase(), asked = String(a.path || "").trim().replace(/\\/g, "/"), ending = /\.(\w{2,5})$/.exec(asked)?.[1].toLowerCase(); let kind = PARTS[part]; if (kind === undefined) throw new Error("part can be model, relief, relief_directx, color, roughness, metal, occlusion or height.");
    if (kind && ending && ending !== "png") throw new Error("maps are saved as .png."); if (!kind) { kind = !ending ? "glb" : { glb: "glb", stl: "stl", obj: "obj", zip: "obj" }[ending]; if (!kind) throw new Error(`a 3D model can be saved as .glb, .stl or .zip (OBJ with its maps), not as .${ending}.`); }
    const t = a.triangles != null && whole(a.triangles) ? few(whole(a.triangles)) : s.triangles, x = a.texture != null ? near(a.texture, s.texture) : s.texture, blob = await get(s.id, t, x, kind, signal), base = (asked && !asked.endsWith("/") ? asked : asked + clean(s.title).replace(/ /g, "-")).replace(/\.\w{2,5}$/, "");
    const path = base + ({ glb: ".glb", stl: ".stl", obj: ".zip" }[kind] || (asked && !asked.endsWith("/") ? "" : "-" + kind.replace("_", "-")) + ".png"), scale = kind === "height" ? /scale=([\d.]+)/.exec(await blob.slice(0, 400).text())?.[1] : "", how = `It belongs to model ${s.n} with ${num(t)} triangles and ${x} px maps. `;
    return { blob, path, says: how + { glb: "Colour, roughness, metal, occlusion and the relief map are inside and connected: engines and viewers use them without further steps. The height map is not in it: save it with part \"height\" if it is needed. To use the relief map by itself, save it with part \"relief\" and the same triangles and texture.", stl: "It holds only the shape, 100 mm tall with z up, for printing.", obj: "The .zip holds model.obj, its .mtl and the maps as pictures. The .mtl names the relief map as norm; if a program ignores that, connect it by hand: normal map input, non-colour (linear) data, strength 1. The height map is in it as well, as disp.",
      normal: "Relief map, OpenGL style (green is up). Import it as a normal map or non-colour (linear) data, not sRGB; connect it to the normal input of the material at strength 1. It fits only the mesh with the same triangle count. The mesh needs its UVs and, best, its own tangents from the .glb. In Unreal use relief_directx, or turn over the green channel.", normal_dx: "Relief map, DirectX style (green is down), for Unreal and other DirectX engines. Import it as a normal map without sRGB. It fits only the mesh with the same triangle count.",
      color: "Colour map: import it as sRGB, into base colour.", roughness: "Roughness map: grey, linear data, white is rough.", metallic: "Metal map: grey, linear data, white is metal.", occlusion: "Ambient occlusion map: grey, linear data, white is open, dark lies in folds. Connect it to the material's ambient occlusion input; where there is none, multiply it lightly into the base colour. It fits only the mesh with the same triangle count.",
      height: `Height map: 16-bit grey, linear data, never sRGB. Its scale is ${scale}: height = (value - 0.5) x ${scale} in the units of the .glb, so times the size at which the object is placed. Blender: Displacement node, midlevel 0.5, scale ${scale}, after subdividing. Unity and Unreal: subtract 0.5, multiply by ${scale} x object scale, move along the normal of the tessellated mesh. Parallax: depth ${scale}, white is top. It fits only the mesh with the same triangle count.` }[kind] };
  }
  const saves = " A 3D model can be saved with any number of triangles, whole or as one of its maps.", FIELDS = {
    part: { type: "string", enum: ["model", "relief", "relief_directx", "color", "roughness", "metal", "occlusion", "height"], description: "3D models only. model (default): the whole model. relief: only the relief (normal) map, as .png, for OpenGL-style engines (Unity, Blender, Godot, three.js). relief_directx: the same for Unreal and DirectX. occlusion: ambient occlusion. height: for displacement, parallax or bump. " + RELIEF + MAPS },
    triangles: { type: "integer", description: "3D models only: how many triangles the saved model has, 500 to 2,000,000. Default: as made. For a map, the same number as its model" },
    texture: { type: "integer", enum: [512, 1024, 2048, 4096], description: "3D models only: width of the maps in pixels. Default: as made" } };
  return { show, take, begin, tool, cleanup, sculpt, tidy, box, export: export_, FIELDS, saves, made: mine };
})();
