"use strict";
// Cards for pictures, and one picture large with zoom. The Pictures page, the chat and the downloaded catalog use it, so it needs nothing from the other files.
// A picture is { src, w, h, name, prompt, facts, made }: facts are its size, steps, seed and time, made is the model, the VAE and the LoRAs.
const Gallery = (() => {
  const node = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
  const button = (cls, text, label) => { const b = node("button", cls, text); b.type = "button"; if (label) b.setAttribute("aria-label", label); return b; };
  const see = { list: [], at: 0, scale: 1, x: 0, y: 0, fit: 1, points: new Map(), moved: false, from: null };
  let v = null;

  function thumb(s, open) {  // a picture that opens when it is clicked
    const b = button("shot-open", "", "Enlarge: " + s.prompt), i = node("img"); i.alt = ""; i.width = s.w; i.height = s.h; i.loading = "lazy"; if (s.src) i.src = s.src; b.append(i); b.onclick = () => open(b); return b;
  }
  function card(s, list, more = []) {
    const f = node("figure", "shot"), c = node("figcaption"), p = node("p", "shot-prompt", s.prompt), row = node("div", "row"), save = node("a", "btn small", "Download");
    p.title = s.prompt; save.href = s.src; save.download = s.name; row.append(save, ...more); c.append(p, node("p", "muted small", s.facts)); if (s.made) c.append(node("p", "muted small", s.made)); c.append(row);
    f.append(thumb(s, b => view(list, list.indexOf(s), b)), c); return f;
  }

  // scale 1 shows the picture whole; x and y move it from the middle of the stage, in pixels of the page.
  const most = () => Math.max(8 / see.fit, 4), one = () => 1 / devicePixelRatio / see.fit;  // up to 8 screen pixels for one of the picture
  function place() {
    const s = see.list[see.at], b = v.stage; see.fit = Math.min(b.clientWidth / s.w, b.clientHeight / s.h, 4 / devicePixelRatio); see.scale = Math.min(most(), Math.max(1, see.scale));
    const w = s.w * see.fit * see.scale, h = s.h * see.fit * see.scale, mx = Math.max(0, (w - b.clientWidth) / 2), my = Math.max(0, (h - b.clientHeight) / 2); see.x = Math.min(mx, Math.max(-mx, see.x)); see.y = Math.min(my, Math.max(-my, see.y));
    v.img.style.width = w + "px"; v.img.style.height = h + "px"; v.img.style.transform = `translate(-50%, -50%) translate(${see.x}px, ${see.y}px)`; b.classList.toggle("zoomed", see.scale > 1);
    v.whole.textContent = Math.round(see.fit * see.scale * devicePixelRatio * 100) + "%"; v.out.disabled = see.scale <= 1; v.in.disabled = see.scale >= most(); v.prev.hidden = see.at === 0; v.next.hidden = see.at === see.list.length - 1;
  }
  function zoom(scale, px, py) {  // the point px, py of the window stays where it is
    const r = v.stage.getBoundingClientRect(), dx = px === undefined ? 0 : px - r.left - r.width / 2, dy = py === undefined ? 0 : py - r.top - r.height / 2, to = Math.min(most(), Math.max(1, scale)), k = to / see.scale;
    see.x = dx - (dx - see.x) * k; see.y = dy - (dy - see.y) * k; see.scale = to; place();
  }
  function show(k) {
    const s = see.list[k]; if (!s) return; Object.assign(see, { at: k, scale: 1, x: 0, y: 0 }); see.points.clear();
    v.img.src = s.src; v.img.alt = s.prompt; v.prompt.textContent = s.prompt; v.about.textContent = [s.facts, s.made].filter(Boolean).join(" · "); v.save.href = s.src; v.save.download = s.name; if (!v.box.open) v.box.showModal(); place();
  }
  function build() {
    const box = node("dialog", "viewer"), bar = node("div", "viewer-bar"), stage = node("div", "viewer-stage"), text = node("div", "viewer-text"); box.setAttribute("aria-label", "Picture");
    v = { box, stage, out: button("btn", "−", "Zoom out"), whole: button("btn viewer-whole", "100%"), in: button("btn", "+", "Zoom in"), full: button("btn", "Actual size"), save: node("a", "btn primary", "Download"), close: button("btn", "Close"),
      img: node("img"), prev: button("btn viewer-turn viewer-prev", "‹", "Picture before"), next: button("btn viewer-turn viewer-next", "›", "Picture after"), prompt: node("p"), about: node("p", "small") };
    v.whole.title = "Back to the whole picture"; v.full.title = "One pixel of the picture on one of the screen"; v.img.draggable = false;
    bar.append(v.out, v.whole, v.in, v.full, node("span", "grow"), v.save, v.close); stage.append(v.img, v.prev, v.next); text.append(v.prompt, v.about); box.append(bar, stage, text); document.body.append(box);
    v.in.onclick = () => zoom(see.scale * 1.5); v.out.onclick = () => zoom(see.scale / 1.5); v.whole.onclick = () => zoom(1); v.full.onclick = () => zoom(one()); v.close.onclick = () => box.close(); v.prev.onclick = () => show(see.at - 1); v.next.onclick = () => show(see.at + 1);
    box.onclose = () => { if (box.open) return; v.img.removeAttribute("src"); if (see.from?.isConnected) see.from.focus({ preventScroll: true }); };
    box.onkeydown = e => { if (e.ctrlKey || e.metaKey || e.altKey) return; const f = { "+": () => zoom(see.scale * 1.5), "=": () => zoom(see.scale * 1.5), "-": () => zoom(see.scale / 1.5), "0": () => zoom(1), ArrowLeft: () => show(see.at - 1), ArrowRight: () => show(see.at + 1) }[e.key]; if (f) { e.preventDefault(); f(); } };
    const P = see.points, turn = e => e.target.closest("button");
    stage.addEventListener("wheel", e => { e.preventDefault(); zoom(see.scale * Math.exp(-e.deltaY * (e.deltaMode ? 0.05 : 0.0015)), e.clientX, e.clientY); }, { passive: false });
    stage.onpointerdown = e => { if (turn(e) || e.button) return; if (!P.size) see.moved = false; P.set(e.pointerId, [e.clientX, e.clientY]); stage.setPointerCapture(e.pointerId); };
    stage.onpointermove = e => {
      const was = P.get(e.pointerId); if (!was) return; const now = [e.clientX, e.clientY], other = [...P].find(([id]) => id !== e.pointerId)?.[1]; P.set(e.pointerId, now); if (Math.hypot(now[0] - was[0], now[1] - was[1]) > 2) see.moved = true;
      if (other) { const d = p => Math.hypot(p[0] - other[0], p[1] - other[1]); see.moved = true; see.x += (now[0] - was[0]) / 2; see.y += (now[1] - was[1]) / 2; if (d(was) > 0) zoom(see.scale * d(now) / d(was), (now[0] + other[0]) / 2, (now[1] + other[1]) / 2); }  // two fingers
      else { see.x += now[0] - was[0]; see.y += now[1] - was[1]; place(); } };
    stage.onpointerup = stage.onpointercancel = e => P.delete(e.pointerId);
    stage.ondblclick = e => { if (!turn(e)) zoom(see.scale > 1 ? 1 : one() > 1.05 ? one() : 2, e.clientX, e.clientY); };
    stage.onclick = e => { const r = v.img.getBoundingClientRect(); if (!turn(e) && !see.moved && see.scale === 1 && (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)) box.close(); };  // beside the picture
    addEventListener("resize", () => { if (box.open) place(); });
  }
  function view(list, k, from) { if (!v) build(); see.list = list; see.from = from || null; show(k); }
  function added(list) { if (v?.box.open && see.list === list) { see.at++; place(); } }  // a picture was put at the front of the list that is open
  return { thumb, card, view, added };
})();
