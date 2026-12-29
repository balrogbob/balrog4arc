"use strict";
// The editor under a song: its waveform, a part of it chosen by dragging, and the tools of mend.js for that part. Everything happens in this browser; the song it was opened with stays as it is.
const Wave = (() => {
  const ROOM = 4e8, stamp = t => Math.floor(t / 60) + ":" + (t % 60).toFixed(2).padStart(5, "0"), button = (text, title) => { const b = el("button", "btn small", text); b.type = "button"; if (title) b.title = title; return b; };
  async function decode(blob) { const c = new OfflineAudioContext(2, 1, 48000), a = await c.decodeAudioData(await blob.arrayBuffer()); return { rate: a.sampleRate, ch: Array.from({ length: a.numberOfChannels }, (_, i) => a.getChannelData(i).slice()) }; }

  // blob: the song. name: for the file. keep(blob, notes): what "Keep" does, or nothing if there is only the download. Returns the editor's element; its stop() ends the playing.
  async function open(blob, { name = "song", keep, keepText = "Keep this version", remake } = {}) {
    let s = await decode(blob), from = 0, to = 0, left = 0, right = Mend.length(s), marks = [], past = [], notes = [], url = "", frame = 0, end = 0, busy = false;
    const box = el("div", "wave"), canvas = el("canvas"), sound = el("audio"), status = el("p", "muted small"), view = el("div", "row"), part = el("div", "row"), tools = el("div", "row"), last = el("div", "row");
    canvas.tabIndex = 0; canvas.setAttribute("role", "img"); sound.preload = "auto"; status.setAttribute("role", "status");
    const field = text => { const l = el("label", "", text), i = el("input"); i.type = "number"; i.min = 0; i.step = 0.01; l.append(i); part.append(l); return i; }, a = field("From, seconds"), b = field("To"), all = button("Whole song"); part.append(all);
    const play = button("Play"), near = button("Zoom to part"), wide = button("Show all"), find = button("Find clicks", "Marks every spike that stands out"); near.disabled = true; view.append(play, near, wide, find);
    const what = el("select", "btn"), amount = el("input"), unit = el("label", "", ""), go = button("Apply"), undo = button("Undo"); go.classList.add("primary"); what.setAttribute("aria-label", "What to do"); what.append(...Object.entries(Mend.EDITS).map(([v, e]) => pick(v, e.name))); amount.type = "number"; tools.append(what, unit, go, undo);
    const save = button("Download WAV"), done = button(keepText); last.append(save); if (keep) last.prepend(done); const anew = button("Make this part anew", "The music model makes the chosen seconds again; the rest stays as it is"); if (remake) last.append(anew); box.append(canvas, sound, view, part, tools, status, last);

    const chosen = () => to > from ? [from, to] : [0, Mend.length(s)], say = (text, bad) => { status.textContent = text; status.classList.toggle("error-text", !!bad); };
    const style = v => getComputedStyle(box).getPropertyValue(v).trim();
    function draw() {
      const w = canvas.clientWidth, h = canvas.clientHeight, dpr = window.devicePixelRatio || 1; if (!w) return; if (canvas.width !== Math.round(w * dpr)) canvas.width = Math.round(w * dpr); if (canvas.height !== Math.round(h * dpr)) canvas.height = Math.round(h * dpr);
      const g = canvas.getContext("2d"), x = t => (t - left) / (right - left) * w, n = s.ch[0].length, span = (right - left) * s.rate / w, tall = h - 16; g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
      if (to > from) { g.fillStyle = style("--st-accent-tint"); g.fillRect(x(from), 0, Math.max(1, x(to) - x(from)), tall); }
      g.fillStyle = style("--st-accent"); for (let p = 0; p < w; p++) { const i = Math.floor(left * s.rate + p * span), j = Math.min(n, Math.max(i + 1, Math.ceil(i + span))), step = Math.max(1, Math.floor((j - i) / 400)); let lo = 0, hi = 0; for (const c of s.ch) for (let k = i; k < j; k += step) { if (c[k] < lo) lo = c[k]; if (c[k] > hi) hi = c[k]; } g.fillRect(p, tall / 2 * (1 - Math.min(1, hi)), 1, Math.max(1, (Math.min(1, hi) - Math.max(-1, lo)) * tall / 2)); }
      g.fillStyle = style("--st-danger"); for (const t of marks) if (t >= left && t <= right) { g.fillRect(x(t) - .5, 0, 1.5, tall); g.beginPath(); g.moveTo(x(t) - 5, 0); g.lineTo(x(t) + 5, 0); g.lineTo(x(t), 7); g.fill(); }
      g.fillStyle = style("--st-ink"); if (sound.currentTime >= left && sound.currentTime <= right) g.fillRect(x(sound.currentTime), 0, 2, tall);
      g.fillStyle = style("--st-ink-muted"); g.font = "11px " + style("--st-font"); const steps = [.01, .02, .05, .1, .2, .5, 1, 2, 5, 10, 15, 30, 60, 120], d = steps.find(v => v / (right - left) * w >= 64) || 300; for (let t = Math.ceil(left / d) * d; t <= right; t += d) { const p = x(t); g.fillRect(p, tall, 1, 3); if (p < w - 30) g.fillText(d < 1 ? t.toFixed(2) : Math.floor(t / 60) + ":" + String(Math.round(t % 60)).padStart(2, "0"), p + 3, h - 3); }
      canvas.setAttribute("aria-label", `Waveform, ${stamp(left)} to ${stamp(right)}. ` + (to > from ? `Chosen: ${stamp(from)} to ${stamp(to)}` : "Nothing chosen: edits change the whole song"));
    }
    function show() {  // after any change of what is chosen
      const L = Mend.length(s); a.max = b.max = L; if (document.activeElement !== a) a.value = to > from ? from.toFixed(2) : ""; if (document.activeElement !== b) b.value = to > from ? to.toFixed(2) : ""; all.disabled = near.disabled = to <= from; wide.disabled = left === 0 && right === L; undo.disabled = !past.length || busy; done.disabled = save.disabled = busy; anew.disabled = busy || to <= from; go.textContent = to > from ? "Apply to part" : "Apply to whole song"; play.textContent = !sound.paused ? "Pause" : to > from ? "Play part" : "Play"; draw();
    }
    function load() { const t = sound.currentTime; URL.revokeObjectURL(url); url = URL.createObjectURL(Mend.wav(s)); sound.src = url; sound.currentTime = Math.min(t, Mend.length(s)); }
    const follow = () => { cancelAnimationFrame(frame); if (sound.paused) return show(); if (!box.isConnected) return sound.pause(); if (end && sound.currentTime >= end) { sound.pause(); sound.currentTime = from; } draw(); frame = requestAnimationFrame(follow); };
    sound.onplay = () => { show(); follow(); }; sound.onpause = sound.onended = () => show();
    play.onclick = () => { if (!sound.paused) return sound.pause(); end = to > from ? to : 0; if (to > from && (sound.currentTime < from || sound.currentTime >= to - .01)) sound.currentTime = from; sound.play(); };

    // Dragging chooses a part, a tap sets where to play. Near an end of the part, that end moves.
    let drag = null; const where = e => { const r = canvas.getBoundingClientRect(); return Math.min(Mend.length(s), Math.max(0, left + (e.clientX - r.left) / r.width * (right - left))); };
    canvas.onpointerdown = e => { if (e.button) return; const t = where(e), reach = (right - left) * (e.pointerType === "touch" ? 16 : 6) / canvas.clientWidth; drag = { t, x: e.clientX, fixed: to > from && Math.abs(t - from) < reach ? to : to > from && Math.abs(t - to) < reach ? from : null, moved: false }; canvas.setPointerCapture(e.pointerId); };
    canvas.onpointermove = e => { if (!drag) return; if (!drag.moved && Math.abs(e.clientX - drag.x) < 4) return; drag.moved = true; const t = where(e), f = drag.fixed ?? drag.t; from = Math.min(f, t); to = Math.max(f, t); show(); };
    canvas.onpointerup = canvas.onpointercancel = () => { if (drag && !drag.moved) { sound.currentTime = drag.t; if (drag.fixed === null && (drag.t < from || drag.t > to)) from = to = 0; } drag = null; show(); };
    canvas.onkeydown = e => { const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (e.key === " ") { e.preventDefault(); play.onclick(); } if (d) { e.preventDefault(); sound.currentTime = Math.max(0, sound.currentTime + d * (right - left) / 50); show(); } };
    const typed = () => { const L = Mend.length(s), f = Math.max(0, Number(a.value) || 0), t = b.value === "" ? L : Math.min(L, Number(b.value) || 0); if (t > f) { from = f; to = t; say(""); } else say("The part must end after it starts.", true); show(); }; a.onchange = b.onchange = typed;
    all.onclick = () => { from = to = 0; a.value = b.value = ""; show(); }; near.onclick = () => { const pad = Math.max(.01, (to - from) * .1); left = Math.max(0, from - pad); right = Math.min(Mend.length(s), to + pad); show(); }; wide.onclick = () => { left = 0; right = Mend.length(s); show(); };

    const later = f => { busy = true; go.disabled = find.disabled = true; say("Working…"); show(); setTimeout(() => { try { f(); } catch (e) { say(e.message, true); } busy = false; go.disabled = find.disabled = false; show(); }, 30); };  // so that "Working" is seen first
    const put = (now, note) => { const L = Mend.length(now), other = Math.abs(L - Mend.length(s)) > 1e-6; s = now; marks = []; if (other) { from = to = 0; left = 0; right = L; } sound.pause(); load(); if (note) say(note + "."); };
    const setting = () => { const m = Mend.EDITS[what.value].amount; unit.replaceChildren(...(m ? [m[0], amount] : [])); if (m) { [, amount.min, amount.max, amount.value] = m; amount.step = m[2] > 1000 ? 100 : m[2] > 100 ? 5 : 1; } }; what.onchange = setting; setting();
    find.onclick = () => later(() => { const [f, t] = chosen(); marks = Mend.clicks(s).filter(v => v >= f && v <= t); say(marks.length ? `${marks.length} ${marks.length === 1 ? "spike" : "spikes"} found. Ticks of drums and cymbals can be among them: listen before you remove them.` : "No clicks found."); });
    go.onclick = () => later(() => { const [f, t] = chosen(), r = Mend.edit(s, what.value, f, t, Mend.EDITS[what.value].amount ? amount.value : undefined); if (r.at && !r.at.length) return say(r.note + ". A higher number finds more."); past.push([s, notes]); const size = s.ch.reduce((n, c) => n + c.byteLength, 0); while (past.length > 1 && past.length * size > ROOM) past.shift(); notes = [...notes, r.note]; put(r.sound, r.note); });
    undo.onclick = () => { const [old, list] = past.pop(); put(old, "Undone"); notes = list; show(); };
    save.onclick = () => { const l = el("a"), u = URL.createObjectURL(Mend.wav(s)); l.href = u; l.download = name + (notes.length ? " edited" : "") + ".wav"; l.click(); setTimeout(() => URL.revokeObjectURL(u), 60000); };
    anew.onclick = () => { sound.pause(); remake(Mend.wav(s), [from, to], notes.length > 0); };
    done.onclick = async () => { if (!notes.length) return say("Nothing has been changed yet."); done.disabled = true; try { await keep(Mend.wav(s), notes); } catch (e) { say(e.message, true); } done.disabled = false; };
    load(); const eye = new ResizeObserver(draw); eye.observe(canvas); show(); say("Drag over the waveform to choose a part. Without one, a change is for the whole song.");
    box.stop = () => { sound.pause(); eye.disconnect(); URL.revokeObjectURL(url); }; return box;
  }
  // A button that opens and closes the editor in a song's card. get(): the song's blob
  function opener(card, get, options) {
    const b = button("Edit", "Shows the waveform: choose a part, remove clicks, change volume and tone, cut"); let open = null; b.setAttribute("aria-expanded", "false");
    b.onclick = async () => { if (open) { open.stop(); open.remove(); open = null; b.textContent = "Edit"; b.setAttribute("aria-expanded", "false"); return; } b.disabled = true; try { card.querySelector("audio")?.pause(); open = await Wave.open(await get(), options); card.append(open); b.textContent = "Close editor"; b.setAttribute("aria-expanded", "true"); window.dispatchEvent(new Event("resize")); } catch (e) { toast("The song could not be opened: " + e.message); } b.disabled = false; };
    return b;
  }
  return { open, opener, decode };
})();
