// The Utilities tab: several LoRAs or image models become one new file. The server knows the files by name only; nothing here names a folder.
"use strict";
const Mix = (() => {
  const gb = b => b < 995e6 ? Math.round(b / 1e6) + " MB" : (b / 1e9).toFixed(1) + " GB", KIND = { loras: ["loras", "Strength", 1, "LoRA"], models: ["models", "Part", 50, "Image model"], bake: ["loras", "Strength", 1, "LoRA"] };
  let last = null, timer = null, rows = {}, seen = 0;  // rows: {kind: [{name, much}]}
  const kind = () => $("x-kind").value, list = () => rows[kind()] ??= Array.from({ length: kind() === "bake" ? 1 : 2 }, () => ({ name: "", much: KIND[kind()][2] })), keep = () => store.set("mix", { kind: kind(), rows, model: $("x-model").value, rank: $("x-rank").value });
  const chosen = () => list().filter(r => r.name), short = n => plainName(n.split("/").pop());

  function draw() {
    if (!last) return;  // the lists are still on their way
    const k = kind(), [pool, word, usual, what] = KIND[k], names = last[pool].map(f => f.name), r = list(), sum = chosen().reduce((a, x) => a + x.much, 0);
    $("x-rows").replaceChildren(...r.map((x, i) => {
      const box = el("div", "mix-row"), s = el("select", "btn"), slide = el("input"), n = el("input"), off = el("button", "btn small", "Remove"); if (!names.includes(x.name)) x.name = "";
      s.append(pick("", "Choose a file"), ...names.map(f => pick(f, plainName(f)))); s.value = x.name; s.setAttribute("aria-label", `${what} ${i + 1}`); s.onchange = () => { x.name = s.value; named(); keep(); draw(); };
      slide.type = "range"; n.type = "number"; for (const y of [slide, n]) { [y.min, y.max, y.step] = k === "models" ? [0, 100, y === n ? 1 : 5] : y === n ? [-4, 4, 0.05] : [-1, 2, 0.05]; y.value = x.much; y.setAttribute("aria-label", `${word} of ${what} ${i + 1}`); }
      const set = (v, other) => { const f = Number(v); if (!Number.isFinite(f)) return; x.much = Math.min(Number(n.max), Math.max(Number(n.min), f)); other.value = x.much; keep(); shares(); };
      slide.oninput = () => set(slide.value, n); n.oninput = () => set(n.value, slide); off.type = "button"; off.disabled = r.length <= (k === "bake" ? 1 : 2); off.setAttribute("aria-label", `Remove ${what} ${i + 1}`); off.onclick = () => { r.splice(i, 1); keep(); draw(); };
      box.append(s, slide, n, el("span", "muted small part"), off); return box;
    }));
    $("x-files").textContent = k === "models" ? "Image models" : "LoRAs"; $("x-add").textContent = "Add " + (k === "models" ? "an image model" : "a LoRA"); $("x-add").disabled = r.length >= last.most[k]; $("x-model-box").hidden = k !== "bake"; $("x-rank-box").hidden = k !== "loras";
    $("x-take").hidden = k === "models"; $("x-help").textContent = { loras: "The new LoRA does what these do together, at the strengths set here. They must belong to the same kind of model.", models: "The parts are brought to 100 % in all: 50 and 50 gives the same as 1 and 1.", bake: "The new image model has the LoRAs built in and needs none of them any more. It stays int8." }[k];
    shares();
  }
  function shares() {
    if (!last) return;
    const k = kind(), all = chosen().reduce((a, x) => a + x.much, 0); [...$("x-rows").children].forEach((b, i) => { b.querySelector(".part").textContent = k !== "models" ? "" : list()[i].name && all > 0 ? Math.round(100 * list()[i].much / all) + " %" : "–"; });
    const files = last[KIND[k][0]], big = x => files.find(f => f.name === x.name)?.size || 0, sum = chosen().reduce((a, x) => a + big(x), 0), need = k === "loras" ? $("x-rank").value === "0" ? sum : 0 : k === "models" ? big(chosen()[0] || {}) : last.models.find(f => f.name === $("x-model").value)?.size || 0, free = last.free[k === "loras" ? "loras" : "models"];
    const short_ = need && free < need + last.spare, enough = chosen().length >= (k === "bake" ? 1 : 2) && (k !== "models" || all > 0); $("x-size").textContent = (need ? `About ${gb(need)}. ` : "") + `${gb(free)} free on the drive` + (short_ ? `: too little, as ${gb(last.spare)} always stay free.` : ".");
    $("x-go").disabled = !last.may || !enough || short_ || !$("x-name").value.trim() || last.job?.state === "running" || k === "bake" && !$("x-model").value;
  }
  let own = false;  // the person typed a name
  function named() { if (own) return; const c = chosen(); $("x-name").value = c.length ? ((kind() === "bake" ? short($("x-model").value) + " with " : "") + c.map(x => short(x.name)).join(" + ")).slice(0, 110) : ""; }

  function job(j) {
    const on = j?.state === "running"; $("x-bar").hidden = $("x-stop").hidden = !on; $("x-bar").firstElementChild.style.width = 100 * (j?.done || 0) + "%"; $("x-error").hidden = j?.state !== "failed"; $("x-error").textContent = j?.state === "failed" ? `${j.name} was not made: ${j.error}.` : "";
    $("x-said").textContent = !j ? "" : on ? `Making ${j.name}: ${Math.round(100 * j.done)} %` : j.state === "done" ? `${j.name} is ready: ${gb(j.size)}, made in ${secs(j.seconds)}.` + (j.kind === "loras" && j.kept < 0.9999 ? ` It keeps ${(100 * j.kept).toFixed(1)} % of the LoRAs' effect.` : "") + " You can choose it on the Pictures tab." : j.state === "stopped" ? "Stopped. Nothing was left on the drive." : "";
  }
  async function show(fresh) {
    clearTimeout(timer); if ($("mixer").hidden) return;
    try {
      const d = await api("/api/mixer"), again = !last || fresh === true || d.job?.state !== last.job?.state; last = d; $("x-may").hidden = d.may; $("x-none").hidden = d.loras.length + d.models.length > 0;
      if (again) { const old = $("x-model").value || store.get("mix", {}).model; $("x-model").replaceChildren(...d.models.map(f => pick(f.name, plainName(f.name)))); if (d.models.some(f => f.name === old)) $("x-model").value = old; draw(); }
      job(d.job); shares();
    } catch (e) { $("x-error").textContent = e.message; $("x-error").hidden = false; }
    timer = setTimeout(show, last?.job?.state === "running" ? 700 : 6000);
  }
  const send = body => api("/api/mixer", body).then(() => show(true), e => { $("x-error").textContent = e.message; $("x-error").hidden = false; });
  function begin() {
    const old = store.get("mix", {}); if (old.kind) $("x-kind").value = old.kind; if (old.rows && typeof old.rows === "object") rows = old.rows; if (old.rank) $("x-rank").value = old.rank;
    $("tab-mixer").onclick = () => tab("mixer"); $("x-kind").onchange = () => { own = false; $("x-error").hidden = true; $("x-said").textContent = ""; draw(); named(); keep(); shares(); }; $("x-model").onchange = () => { named(); keep(); shares(); }; $("x-rank").onchange = () => { keep(); shares(); }; $("x-name").oninput = () => { own = !!$("x-name").value; shares(); };
    $("x-add").onclick = () => { list().push({ name: "", much: KIND[kind()][2] }); keep(); draw(); };
    $("x-take").onclick = () => { const l = (store.get("paint", {}).loras || []).filter(x => x.name); if (!l.length) return toast("No LoRA is chosen on the Pictures tab."); rows[kind()] = l.map(x => ({ name: x.name, much: x.strength })); while (list().length < (kind() === "bake" ? 1 : 2)) list().push({ name: "", much: 1 }); named(); keep(); draw(); };
    $("x-stop").onclick = () => send({ do: "stop" });
    $("x-form").onsubmit = e => { e.preventDefault(); const k = kind(); $("x-go").disabled = true; send({ do: "start", kind: k, files: chosen().map(x => ({ name: x.name, amount: x.much })), name: $("x-name").value, ...(k === "bake" ? { model: $("x-model").value } : {}), ...(k === "loras" ? { rank: Number($("x-rank").value) } : {}) }); };
  }
  return { show, begin };
})();
