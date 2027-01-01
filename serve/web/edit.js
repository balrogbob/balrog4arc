"use strict";
// The picture that a new one starts from, on the Pictures page: chosen, dropped or taken from a card, with a brush to mark what may change.
const Start = (() => {
  const by = id => document.getElementById(id), box = by("p-start"), file = by("p-file"), stage = by("p-stage"), img = by("p-from"), marks = by("p-marks"), size = by("p-brush"), much = by("p-much"), pen = marks.getContext("2d");
  let image = null, marked = false, own = false, last = null, from = null;  // image: the data URL that is sent. own: the slider was moved by hand

  const say = () => { by("p-much-now").textContent = Math.round(much.value * 100) + "%"; by("p-hint").textContent = marked ? "Only the marked places change." : "Paint over what should change. Without marks, the whole picture is made anew over the old one."; by("p-unmark").disabled = !marked; };
  const usual = () => { if (!own) much.value = marked ? 1 : 0.7; say(); };
  function clear() { pen.clearRect(0, 0, marks.width, marks.height); marked = false; usual(); }
  function drop() { image = null; box.classList.remove("on"); by("p-edit").hidden = true; img.removeAttribute("src"); by("p-size").disabled = false; file.value = ""; }
  const data = blob => new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = () => no(r.error); r.readAsDataURL(blob); });
  async function load(blob, b) {  // a data URL of at most 2048 pixels a side
    b ||= await createImageBitmap(blob); const k = Math.min(1, 2048 / Math.max(b.width, b.height)); let url;
    if (k === 1 && /^image\/(png|jpeg|webp)$/.test(blob.type)) url = await data(blob);
    else { const c = document.createElement("canvas"); c.width = Math.max(1, Math.round(b.width * k)); c.height = Math.max(1, Math.round(b.height * k)); const g = c.getContext("2d"); g.imageSmoothingQuality = "high"; g.fillStyle = "#fff"; g.fillRect(0, 0, c.width, c.height); g.drawImage(b, 0, 0, c.width, c.height); url = c.toDataURL("image/jpeg", 0.95); }
    return url;
  }
  async function set(blob) {
    const me = from = {}, b = await createImageBitmap(blob), url = await load(blob, b);
    if (me !== from) return; const f = Math.min(1, 1024 / Math.max(b.width, b.height)); marks.width = Math.max(1, Math.round(b.width * f)); marks.height = Math.max(1, Math.round(b.height * f)); stage.style.aspectRatio = b.width + " / " + b.height; stage.style.maxWidth = Math.round(360 * b.width / b.height) + "px"; b.close();
    image = url; img.src = url; own = false; box.classList.add("on"); by("p-edit").hidden = false; by("p-size").disabled = true; clear();
  }
  async function take(f) { by("p-error").hidden = true; try { await set(f); } catch { by("p-error").textContent = (f.name || "This file") + " cannot be read as a picture."; by("p-error").hidden = false; } }
  function mask() {  // white where the brush was, black elsewhere
    const c = document.createElement("canvas"); c.width = marks.width; c.height = marks.height; const g = c.getContext("2d"); g.drawImage(marks, 0, 0); g.globalCompositeOperation = "source-in"; g.fillStyle = "#fff"; g.fillRect(0, 0, c.width, c.height); g.globalCompositeOperation = "destination-over"; g.fillStyle = "#000"; g.fillRect(0, 0, c.width, c.height); return c.toDataURL("image/png");
  }
  function paint(e) {
    const r = marks.getBoundingClientRect(), k = marks.width / r.width, at = [(e.clientX - r.left) * k, (e.clientY - r.top) * k]; pen.strokeStyle = "#ff2d7a"; pen.lineCap = pen.lineJoin = "round"; pen.lineWidth = size.value / 100 * Math.min(marks.width, marks.height); pen.beginPath(); pen.moveTo(...(last || at)); pen.lineTo(at[0] + 0.01, at[1]); pen.stroke(); last = at;
    if (!marked) { marked = true; usual(); }
  }
  marks.onpointerdown = e => { if (e.button || last) return; marks.setPointerCapture(e.pointerId); paint(e); };
  marks.onpointermove = e => { if (last) paint(e); };
  marks.onpointerup = marks.onpointercancel = () => { last = null; };
  by("p-choose").onclick = () => file.click(); file.onchange = () => { if (file.files[0]) take(file.files[0]); };
  by("p-unmark").onclick = clear; by("p-drop").onclick = () => { from = null; drop(); by("p-choose").focus(); }; much.oninput = () => { own = true; say(); };
  box.ondragover = e => { e.preventDefault(); box.classList.add("over"); }; box.ondragleave = () => box.classList.remove("over"); box.ondrop = e => { e.preventDefault(); box.classList.remove("over"); if (e.dataTransfer.files[0]) take(e.dataTransfer.files[0]); };
  return { take, load, image: () => image, request: () => image ? { size: undefined, image, strength: Number(much.value), ...(marked ? { mask: mask() } : {}) } : {} };
})();

// The control picture: which control file (Anima) or map (MOSS-Image), the picture it goes by, and how that is prepared. Without a picture of its own it goes by the one to start from.
const Steer = (() => {
  const by = id => document.getElementById(id), file = by("p-control-file"), img = by("p-control-img"), which = by("p-control"); let image = null, all = [], deeper = false;
  const PLAIN = { depth: "Depth", color: "Areas of color", "color and depth": "Areas of color and depth" };  // what MOSS-Image offers
  function ways() {  // only the ways that suit what is chosen
    const c = all.find(x => x.name === which.value), how = by("p-control-how");
    for (const o of how.options) o.hidden = o.disabled = c?.ways ? !c.ways.includes(o.value) : o.value === "areas" || o.value === "depth" && !deeper;
    if (how.selectedOptions[0]?.disabled) how.value = c?.prepare || "none";
  }
  const say = () => { const c = all.find(x => x.name === which.value); by("p-control-about").textContent = c ? c.about + (image ? "" : " Without a picture here, it goes by the one to start from.") : "A second picture can steer the pose, the lines or the layout."; for (const id of ["p-control-how", "p-control-k"]) by(id).disabled = !c; by("p-control-own").hidden = !c; };
  const put = url => { image = url; img.hidden = by("p-control-drop").hidden = !url; if (url) img.src = url; else { img.removeAttribute("src"); file.value = ""; } say(); };
  async function take(f) { by("p-error").hidden = true; try { put(await Start.load(f)); } catch { by("p-error").textContent = (f.name || "This file") + " cannot be read as a picture."; by("p-error").hidden = false; } }
  function offer(list, kept, deep) {  // kept: what was chosen last time, or null to leave the choice as it is. deep: depth maps can be made here
    deeper = deep;
    const now = kept || { name: which.value, prepare: by("p-control-how").value, strength: by("p-control-k").value }; all = list || []; by("p-control-box").hidden = !all.length; which.replaceChildren(new Option("None", ""), ...all.map(c => new Option(c.ways ? PLAIN[c.name] : c.name.replace(/\.safetensors$/i, ""), c.name)));
    if (all.some(c => c.name === now.name)) { which.value = now.name; by("p-control-how").value = now.prepare === "depth" && !deep ? "none" : now.prepare; by("p-control-k").value = now.strength; } ways(); say();
  }
  which.onchange = () => { const c = all.find(x => x.name === which.value); if (c) by("p-control-how").value = c.prepare; ways(); say(); paintKeep(); };
  for (const id of ["p-control-how", "p-control-k"]) by(id).onchange = () => paintKeep();
  by("p-control-choose").onclick = () => file.click(); file.onchange = () => { if (file.files[0]) take(file.files[0]); }; by("p-control-drop").onclick = () => { put(null); by("p-control-choose").focus(); };
  const box = by("p-control-box"); box.ondragover = e => { e.preventDefault(); }; box.ondrop = e => { e.preventDefault(); if (which.value && e.dataTransfer.files[0]) take(e.dataTransfer.files[0]); };
  const kept = () => ({ name: which.value, prepare: by("p-control-how").value, strength: Number(by("p-control-k").value) || 0 });
  return { offer, kept, take, request: () => which.value ? { control: { ...kept(), ...(image ? { image } : {}) } } : {} };
})();
