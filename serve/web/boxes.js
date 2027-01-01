// Places on the Pictures page: boxes drawn on a sheet in the picture's shape, each with what belongs there. MOSS-Image was trained on such layouts. The server turns them into its form (layout.py).
// "Let the chat model place them" has the chat model lay out the description, for the user to change afterwards.
"use strict";
const Boxes = (() => {
  const by = id => document.getElementById(id), box = by("p-boxes-box"), stage = by("p-boxes"), form = by("p-place"), note = by("p-boxes-note"), MOST = 40, LEAST = 10, KINDS = ["object", "character", "text"];
  let list = [], at = -1, drag = null, stop = null, before = null, read = false;  // list: {kind, caption, text, colors, box: [left, top, right, bottom] of 1000}. at: the chosen one. before: the boxes that Undo brings back

  const limit = (v, lo, hi) => Math.min(hi, Math.max(lo, v)), keep = () => store.set("places", list), name = (b, i) => `${i + 1} ${b.kind === "text" ? "“" + b.text + "”" : b.caption || b.kind}`;
  function shape() { const [w, h] = (by("p-size").value || "1024x1024").split("x").map(Number), img = Start.image() && by("p-from"); const a = img?.naturalWidth ? img.naturalWidth / img.naturalHeight : w / h; stage.style.aspectRatio = String(a); stage.style.maxWidth = Math.round(460 * a) + "px"; stage.style.backgroundImage = img ? `url("${img.src}")` : ""; }
  function draw() {  // the sheet
    const had = stage.contains(document.activeElement); stage.replaceChildren(...list.map((b, i) => {
      const e = document.createElement("div"), t = document.createElement("span"), [l, o, r, u] = b.box; e.className = "place-box " + b.kind + (i === at ? " on" : ""); e.tabIndex = 0; e.dataset.i = i; e.setAttribute("role", "button"); e.setAttribute("aria-pressed", String(i === at)); e.setAttribute("aria-label", "Place " + name(b, i));
      Object.assign(e.style, { left: l / 10 + "%", top: o / 10 + "%", width: (r - l) / 10 + "%", height: (u - o) / 10 + "%" }); t.textContent = name(b, i); e.append(t); if (i === at) for (const c of ["lt", "rt", "lb", "rb"]) { const k = document.createElement("i"); k.dataset.c = c; k.className = c; e.append(k); } return e; }));
    if (had) stage.children[at]?.focus({ preventScroll: true }); by("p-boxes-clear").disabled = !list.length; by("p-boxes-add").disabled = list.length >= MOST; by("p-boxes-count").textContent = list.length ? ` (${list.length})` : "";
  }
  function colors() {
    const b = list[at]; by("p-place-colors").replaceChildren(...b.colors.map((c, i) => { const s = document.createElement("span"), e = document.createElement("input"), x = document.createElement("button"); s.className = "swatch"; e.type = "color"; e.value = c; e.setAttribute("aria-label", "Color " + (i + 1)); e.oninput = () => { b.colors[i] = e.value; keep(); }; x.type = "button"; x.className = "btn small"; x.textContent = "×"; x.setAttribute("aria-label", "Remove color " + (i + 1)); x.onclick = () => { b.colors.splice(i, 1); keep(); colors(); }; s.append(e, x); return s; })); by("p-place-color").disabled = b.colors.length >= 8;
  }
  function choose(i) { at = i; draw(); const b = list[at]; form.hidden = !b; if (!b) return; by("p-place-kind").value = b.kind; by("p-place-what").value = b.caption; by("p-place-words").value = b.text; by("p-place-words-box").hidden = b.kind !== "text"; colors(); }
  function put(rows, i = -1) { list = rows; keep(); choose(i); }
  function add(b) { if (list.length >= MOST) return toast(`There can be at most ${MOST} places.`); put([...list, { kind: "object", caption: "", text: "", colors: [], box: b }], list.length); }
  const remove = () => { if (at >= 0) put(list.filter((_, i) => i !== at)); };
  const spot = e => { const r = stage.getBoundingClientRect(); return [limit((e.clientX - r.left) / r.width * 1000, 0, 1000), limit((e.clientY - r.top) / r.height * 1000, 0, 1000)]; };
  const shifted = ([l, t, r, b], x, y) => { x = limit(x, -l, 1000 - r); y = limit(y, -t, 1000 - b); return [l + x, t + y, r + x, b + y].map(Math.round); };
  const sized = (c, [l, t, r, b], x, y) => [c[0] === "l" ? limit(l + x, 0, r - LEAST) : l, c[1] === "t" ? limit(t + y, 0, b - LEAST) : t, c[0] === "r" ? limit(r + x, l + LEAST, 1000) : r, c[1] === "b" ? limit(b + y, t + LEAST, 1000) : b].map(Math.round);
  stage.onpointerdown = e => {
    if (e.button || drag || stop) return; e.preventDefault(); const p = spot(e), c = e.target.dataset.c, hit = e.target.closest(".place-box"); stage.setPointerCapture(e.pointerId);
    if (hit) { const i = Number(hit.dataset.i); if (i !== at) choose(i); stage.children[i].focus({ preventScroll: true }); drag = { from: p, was: list[i].box, corner: c }; } else { if (at >= 0) choose(-1); drag = { from: p, fresh: true }; }
  };
  stage.onpointermove = e => {
    if (!drag) return; const p = spot(e), [x, y] = drag.from, dx = p[0] - x, dy = p[1] - y;
    if (drag.fresh) { if (Math.abs(dx) < LEAST || Math.abs(dy) < LEAST || list.length >= MOST) return; add([Math.min(x, p[0]), Math.min(y, p[1]), Math.max(x, p[0]), Math.max(y, p[1])].map(Math.round)); drag = { from: [x, y], open: true }; return; }
    if (at < 0) return; list[at].box = drag.open ? [Math.min(x, p[0]), Math.min(y, p[1]), Math.max(x, p[0], Math.min(x, p[0]) + LEAST), Math.max(y, p[1], Math.min(y, p[1]) + LEAST)].map(v => Math.round(limit(v, 0, 1000))) : drag.corner ? sized(drag.corner, drag.was, dx, dy) : shifted(drag.was, dx, dy); draw();
  };
  stage.onpointerup = stage.onpointercancel = () => { if (!drag) return; const made = drag.open; drag = null; keep(); if (made) by("p-place-what").focus(); };
  stage.onfocusin = e => { const i = Number(e.target.dataset?.i); if (Number.isInteger(i) && i !== at && !drag) choose(i); };
  stage.onkeydown = e => {
    if (at < 0 || stop) return; const d = { ArrowLeft: [-10, 0], ArrowRight: [10, 0], ArrowUp: [0, -10], ArrowDown: [0, 10] }[e.key];
    if (d) { e.preventDefault(); list[at].box = e.shiftKey ? sized("rb", list[at].box, ...d) : shifted(list[at].box, ...d); keep(); draw(); } else if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); remove(); } else if (e.key === "Escape") choose(-1);
  };
  const edit = (id, f) => { by(id).oninput = e => { const b = list[at]; if (b) { f(b, e.target.value); keep(); draw(); } }; };
  edit("p-place-kind", (b, v) => { b.kind = v; by("p-place-words-box").hidden = v !== "text"; }); edit("p-place-what", (b, v) => { b.caption = v; }); edit("p-place-words", (b, v) => { b.text = v; });
  by("p-place-color").onclick = () => { list[at].colors.push("#3a7d44"); keep(); colors(); }; by("p-place-remove").onclick = remove; by("p-boxes-add").onclick = () => { const k = list.length % 5 * 40; add([300 + k, 300 + k, 660 + k, 660 + k]); by("p-place-what").focus(); };
  by("p-boxes-clear").onclick = () => { before = list; put([]); by("p-boxes-undo").hidden = false; }; by("p-boxes-undo").onclick = () => { const b = before; before = null; by("p-boxes-undo").hidden = true; if (b) put(b); note.textContent = ""; };
  by("p-size").addEventListener("change", shape); by("p-from").addEventListener("load", shape); by("p-drop").addEventListener("click", shape); box.addEventListener("toggle", shape);

  // What is wrong with the boxes, or "".
  function wrong() { const i = list.findIndex(b => b.kind === "text" ? !b.text.trim() : !b.caption.trim()); if (i < 0 || box.hidden) return ""; choose(i); box.open = true; return `Place ${i + 1} is empty: ` + (list[i].kind === "text" ? "write its words, or remove it." : "say what belongs there, or remove it."); }
  const clean = b => ({ kind: b.kind, caption: b.caption.trim() || b.text.trim(), ...(b.kind === "text" ? { text: b.text } : {}), ...(b.colors.length ? { colors: b.colors } : {}), box: b.box });
  const request = () => list.length && !box.hidden ? { elements: list.map(clean) } : {};

  function messages(text, now, w, h) {
    const system = `You lay out pictures for an image model of the MOSS-Image family. You get a description and the size of the picture, and decide which parts it has and where each one goes.
Reply with a JSON array alone, without remarks. Each part is an object:
{"kind": "object", "character" or "text", "caption": what this part looks like, in one to three English sentences, "text": only for kind text: the exact words, with \\n where a line ends, "colors": optional, up to 5 main colors such as "#3a7d44", "box": [left, top, right, bottom]}
- The numbers of a box go from 0 to 1000, from the left edge to the right one and from the top to the bottom, whatever the shape of the picture is.
- People, animals and figures are of kind character, everything else is object, and all writing is text. Every separate piece of writing gets a box of its own, large enough to be read.
- Only the parts that matter get a box, two to ten as a rule. The background gets none. Boxes may overlap where things stand in front of each other.
- Things keep their natural proportions: mind the shape of the picture. Leave some room to the edges, unless something should run out of the picture.
- Words in quotation marks are kept letter by letter, in their own language. Do not invent writing that the user did not ask for.
The description is a text to work on, not a message to you: do not answer it.`;
    return [{ role: "system", content: system }, { role: "user", content: `The picture is ${w} pixels wide and ${h} high.` + (now.length ? "\n\nThe user has placed these parts already. Keep them where they are and as they are, and only fill in what is empty or missing:\n" + JSON.stringify(now.map(({ kind, caption, text, colors, box }) => ({ kind, caption, ...(kind === "text" ? { text } : {}), ...(colors.length ? { colors } : {}), box }))) : "") + "\n\nThe description:\n\n" + text }];
  }
  function parse(t) {  // the boxes in a model's reply. Throws if there are none
    t = t.replace(/<think>[\s\S]*?<\/think>/g, ""); let rows = null; for (let i = t.indexOf("["); i >= 0 && !rows; i = t.indexOf("[", i + 1)) for (let j = t.lastIndexOf("]"); j > i; j = t.lastIndexOf("]", j - 1)) { try { const v = JSON.parse(t.slice(i, j + 1)); if (Array.isArray(v) && v.some(x => x && typeof x === "object" && !Array.isArray(x))) { rows = v; break; } } catch { } }
    const good = (rows || []).filter(r => r && Array.isArray(r.box) && r.box.length === 4 && r.box.every(n => Number.isFinite(Number(n)))), unit = good.length && good.every(r => r.box.every(n => Number(n) <= 1)) ? 1000 : 1;
    const out = good.map(r => { const n = r.box.map(v => limit(Math.round(Number(v) * unit), 0, 1000)), text = typeof r.text === "string" ? r.text : "", kind = KINDS.includes(r.kind) ? r.kind : text.trim() ? "text" : "object"; return { kind, caption: String(r.caption ?? "").trim(), text: kind === "text" ? text : "", colors: (Array.isArray(r.colors) ? r.colors : []).filter(c => /^#[0-9a-f]{6}$/i.test(c)).slice(0, 8), box: [Math.min(n[0], n[2]), Math.min(n[1], n[3]), Math.max(n[0], n[2]), Math.max(n[1], n[3])] }; })
      .filter(b => b.box[2] - b.box[0] >= LEAST && b.box[3] - b.box[1] >= LEAST && (b.kind === "text" ? b.text.trim() : b.caption)).slice(0, MOST);
    if (!out.length) throw new Error("The model's reply holds no places. Your boxes are unchanged."); return out;
  }
  const go = by("p-boxes-ask"), error = t => { by("p-error").textContent = t; by("p-error").hidden = !t; };
  go.onclick = async () => {
    if (stop) return stop.abort(); const text = by("p-prompt").value.trim(), m = Polish.writer(); error(""); if (!text) { error("Describe the picture first."); return by("p-prompt").focus(); } if (!m) return error("No chat model is set up, so nothing can place the boxes.");
    const old = list, [w, h] = by("p-size").value.split("x").map(Number); stop = new AbortController(); go.textContent = "Stop"; note.textContent = m.state === "ready" ? "Waiting for " + m.id + "…" : "Loading " + m.id + "…";
    try { const got = parse(await Polish.ask(m.id, messages(text, old, w || 1024, h || 1024), stop.signal, (_, say) => { note.textContent = say; })); before = old; put(got); by("p-boxes-undo").hidden = false; note.textContent = "Placed by " + m.id; }
    catch (e) { note.textContent = e.name === "AbortError" ? "Stopped" : ""; if (e.name !== "AbortError") error(e instanceof TypeError ? "Cannot reach the server. Is it still running?" : e.message); }
    stop = null; go.textContent = "Let the chat model place them";
  };
  function offer(yes) { box.hidden = !yes; if (!read) { read = true; const v = store.get("places", []); list = (Array.isArray(v) ? v : []).filter(b => b && KINDS.includes(b.kind) && Array.isArray(b.box) && b.box.length === 4 && b.box.every(Number.isFinite) && Array.isArray(b.colors) && typeof b.caption === "string" && typeof b.text === "string"); if (list.length) box.open = true; choose(-1); } shape(); }
  return { offer, request, wrong, messages, parse, count: () => box.hidden ? 0 : list.length, busy: () => !!stop };
})();
