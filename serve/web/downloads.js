// The Downloads tab: which models are here, and getting the others from Hugging Face. The server only fetches what is on its own list (downloads.json).
"use strict";
const Shelf = (() => {
  const gb = b => (b / 1e9).toFixed(b < 995e6 ? 2 : 1) + " GB", WORDS = { there: "Here", missing: "Not here", paused: "Paused", waiting: "Waits for its turn", failed: "Failed", cannot: "Has a file that is not on Hugging Face: see docs/FULL_README.md", gated: "To download in your browser" };
  let timer = null, rows = new Map(), last = null;
  const left = r => { if (!(r.rate > 1e4)) return ""; const m = (r.size - r.have) / r.rate / 60; return m < 1 ? ", less than a minute left" : m < 90 ? `, ${Math.round(m)} minutes left` : `, ${(m / 60).toFixed(1)} hours left`; };
  const send = body => api("/api/downloads", body).then(draw, e => { notice(e.message); show(); });

  function row(id) {
    const box = el("li", "dl"), head = el("div", "row"), name = el("b", "", id), grow = el("span", "grow"), go = el("button", "btn small"), said = el("p", "muted small"), bar = el("div", "bar"), fill = el("i"), from = el("p", "muted small");
    go.type = "button"; bar.append(fill); bar.setAttribute("role", "progressbar"); bar.setAttribute("aria-label", id); head.append(name, grow, go); box.append(head, bar, said, from);
    const steps = el("ol", "small"); steps.hidden = true; box.append(steps);
    go.onclick = () => { if (go.dataset.page) return void window.open(go.dataset.page, "_blank", "noopener,noreferrer"); go.disabled = true; send({ model: id, do: go.dataset.do }); };
    return { box, go, said, bar, fill, from, steps };
  }
  const link = (text, url) => { const a = el("a", "", text); a.href = url; a.target = "_blank"; a.rel = "noopener noreferrer"; return a; }, item = (...parts) => { const l = el("li"); l.append(...parts); return l; };
  function byHand(m) {  // the maker wants every user to accept the terms, so the files come through the person's own browser
    const files = el("ul"), there = el("button", "btn small", "Open Video model"); there.type = "button"; there.onclick = () => tab("director"); files.append(...m.links.map(f => item(link(f.name, f.url), " (" + gb(f.size) + ")")));
    return [item("Open ", link("its page on Hugging Face", "https://huggingface.co/" + m.sources[0]), ", sign in and accept the terms."), item("Then download these files here:", files), item("Put them in a folder that can stay, and name them under Video model. ", there)];
  }

  function draw(d) {
    last = d; $("dl-folder").textContent = d.folder; $("dl-free").textContent = gb(d.free) + " free"; $("dl-choose").hidden = !d.here; $("dl-choose").disabled = d.models.some(m => ["running", "waiting"].includes(m.state));
    $("dl-again").hidden = !d.restart; $("dl-may").hidden = d.may;
    const order = { running: 0, waiting: 1, failed: 2, paused: 3, missing: 4, gated: 5, there: 6, cannot: 7 }, list = [...d.models].sort((a, b) => order[a.state] - order[b.state]);
    for (const m of list) {
      if (!rows.has(m.id)) rows.set(m.id, row(m.id));
      const r = rows.get(m.id), some = m.size ? 100 * m.have / m.size : 0, busy = m.state === "running" || m.state === "waiting";
      r.box.dataset.state = m.state; r.go.dataset.do = busy ? "pause" : "start"; r.go.textContent = busy ? "Pause" : m.state === "paused" ? "Resume" : m.state === "failed" ? "Try again" : m.state === "gated" ? "Open its page" : "Download";
      const gated = m.state === "gated"; r.go.dataset.page = gated ? "https://huggingface.co/" + m.sources[0] : ""; if (gated === r.steps.hidden) { r.steps.hidden = !gated; r.steps.replaceChildren(...(gated ? byHand(m) : [])); }
      r.go.hidden = m.state === "there" || m.state === "cannot"; r.go.disabled = !d.may && !gated; r.go.setAttribute("aria-label", r.go.textContent + " " + m.id);
      r.bar.hidden = !["running", "waiting", "paused", "failed"].includes(m.state) || !m.have && m.state !== "running"; r.fill.style.width = some + "%"; r.bar.setAttribute("aria-valuenow", Math.round(some));
      r.said.textContent = m.state === "running" ? `${gb(m.have)} of ${gb(m.size)}` + (m.note ? ", " + m.note : m.rate ? `, ${(m.rate / 1e6).toFixed(1)} MB/s` + left(m) : "") : WORDS[m.state] + (m.state === "failed" ? ": " + m.error : m.state === "there" || m.state === "cannot" ? "" : m.have ? `, ${gb(m.have)} of ${gb(m.size)}` : `, ${gb(m.size)}`);
      r.from.replaceChildren(...(m.state === "there" ? [] : m.sources.flatMap((s, i) => { const a = el("a", "", s); a.href = "https://huggingface.co/" + s; a.target = "_blank"; a.rel = "noopener noreferrer"; return i ? [", ", a] : ["From ", a]; })));
    }
    const at = document.activeElement; $("dl-list").replaceChildren(...list.map(m => rows.get(m.id).box)); if (at && at !== document.activeElement && at.isConnected) at.focus({ preventScroll: true });
  }

  async function show() {
    clearTimeout(timer); if ($("shelf").hidden) return;
    try { draw(await api("/api/downloads")); $("dl-error").hidden = true; } catch (e) { $("dl-error").textContent = e.message; $("dl-error").hidden = false; }
    timer = setTimeout(show, document.hidden ? 5000 : last?.models.some(m => m.state === "running") ? 1000 : 4000);
  }
  function begin() {
    $("tab-shelf").onclick = () => tab("shelf");
    $("dl-choose").onclick = () => { $("dl-choose").disabled = true; api("/api/downloads", { do: "folder" }).then(draw, e => { notice(e.message); show(); }); };
    $("dl-again").onclick = () => $("again").onclick();
  }
  return { show, begin };
})();
