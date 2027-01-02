// The Training tab: a LoRA learns from a folder of pictures. The server does the work and keeps it; closing the page does not stop it.
"use strict";
const School = (() => {
  const LIVE = ["preparing", "waiting", "running"], SAID = { preparing: "Preparing", waiting: "Waiting", running: "Learning", done: "Done", stopped: "Stopped", failed: "Failed" }, KEYS = ["steps", "size", "rank", "rate", "every", "batch", "drop", "warmup", "noise", "format", "seed", "trigger", "samples", "model", "vae", "set", "family"];
  const shots = new Map();  // pictures fetched so far: address -> blob address
  let last = null, timer = null, chosen = null, hover = null, drawn = "", asked = 0;
  const fail = e => { $("learn-error").textContent = e?.message || ""; $("learn-error").hidden = !e; };
  const fill = (id, list, usual, want) => { const s = $(id), had = want ?? s.value; s.replaceChildren(...list.map(([v, t]) => pick(v, t))); s.value = list.some(([v]) => v === had) ? had : usual ?? list[0]?.[0] ?? ""; };
  const v = k => $("learn-" + k).value, word = k => $("learn-" + k).selectedOptions[0]?.textContent.split(":")[0] || "";
  // What a closed section holds, beside its title.
  function sums() {
    const n = v("samples").split("\n").filter(s => s.trim()).length, set = last?.sets.find(s => s.id === v("set"));
    const say = { pictures: [set ? set.name : "no folder chosen yet", word("size"), v("trigger").trim() && `trigger “${v("trigger").trim()}”`], model: [word("family"), word("model")], lora: [v("name").trim() || "no name yet", "rank " + v("rank"), v("format")], learning: [`${num(Number(v("steps")))} steps`, "learning rate " + v("rate")],
      samples: [n ? `${n} prompt${n > 1 ? "s" : ""}` : "none", Number(v("every")) ? `every ${num(Number(v("every")))} steps` : "only at the end"], more: [Number(v("batch")) > 1 && `gradients of ${v("batch")} pictures per step`, `${v("drop")} % without description`, "noise: " + word("noise").toLowerCase(), "seed " + v("seed")] };
    for (const k in say) $("learn-s-" + k).textContent = say[k].filter(Boolean).join(", ");
  }
  const keep = () => { sums(); if (v("family")) store.set("school", { ...Object.fromEntries(KEYS.map(k => [k, v(k)])), folds: [...$("learn-form").querySelectorAll(".fold")].filter(f => f.open).map(f => f.id) }); };

  function form(d, want = {}) {
    const f = d.families.find(x => x.id === ($("learn-family").value || want.family)) || d.families[0]; fill("learn-family", d.families.map(x => [x.id, x.label]), d.families[0]?.id, want.family); if (!f) return;
    fill("learn-model", f.models.map(n => [n, plainName(n)]), f.model, want.model); fill("learn-vae", f.vaes.map(n => [n, plainName(n)]), f.vae, want.vae); fill("learn-set", d.sets.length ? d.sets.map(s => [s.id, s.path || s.name]) : [["", "No folder chosen yet"]], d.sets[0]?.id, want.set);
    $("learn-choose").hidden = !d.here; $("learn-missing").hidden = !f.missing; $("learn-missing").textContent = f.missing ? `${f.label} cannot be trained yet: ${f.missing} is missing. Files are set under Image model.` : "";
    $("learn-go").disabled = d.busy || !!f.missing || !d.sets.length; $("learn-go").textContent = d.busy ? "Another training is at work" : "Start the training"; sums();
  }

  // The error of a single step says little, because each starts from another amount of noise. The line is the one that is measured on the same pictures with the same noise each time.
  function chart(a) {
    const svg = $("learn-chart"), S = (n, x, t) => { const e = document.createElementNS("http://www.w3.org/2000/svg", n); for (const k in x) e.setAttribute(k, x[k]); if (t !== undefined) e.textContent = t; return e; }, p = a.losses, W = svg.clientWidth || 500, H = 130, L = 44, B = 18, T = 6;
    svg.parentElement.hidden = p.length < 2; if (p.length < 2) return; svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const near = Math.max(2, Math.round(25 * p.length / p.at(-1)[0])), mean = a.checks.length > 1 ? a.checks : p.map((_, i) => { const c = p.slice(Math.max(0, i - near), i + near + 1); return [p[i][0], c.reduce((s, v) => s + v[1], 0) / c.length]; }), all = [...p, ...mean], low = Math.min(...all.map(v => v[0])), high = Math.max(...all.map(v => v[0])), top = Math.max(...all.map(v => v[1])) * 1.05, x = v => L + (v - low) / Math.max(1, high - low) * (W - L - 6), y = v => T + (1 - v / top) * (H - T - B), way = l => "M" + l.map(v => x(v[0]).toFixed(1) + " " + y(v[1]).toFixed(1)).join("L"), out = [];
    for (const v of [0, top / 2, top]) out.push(S("line", { class: "grid", x1: L, x2: W - 6, y1: y(v), y2: y(v) }), S("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, v.toFixed(2)));
    out.push(S("text", { x: L, y: H - 2 }, "step " + low), S("text", { x: W - 6, y: H - 2, "text-anchor": "end" }, "step " + high), S("path", { class: "raw", d: way(p) }), S("path", { class: "path", d: way(mean) })); let at = mean.at(-1);
    if (hover !== null) { at = mean.reduce((m, v) => Math.abs(x(v[0]) - hover) < Math.abs(x(m[0]) - hover) ? v : m); out.push(S("line", { class: "cross", x1: x(at[0]), x2: x(at[0]), y1: T, y2: H - B }), S("circle", { class: "dot", cx: x(at[0]), cy: y(at[1]), r: 5 })); }
    svg.replaceChildren(...out); $("learn-now").textContent = `${at[1].toFixed(3)} at step ${at[0]}`; svg.setAttribute("aria-label", "Error while learning: " + $("learn-now").textContent);
  }

  async function shot(img, name, file) {
    const at = `/api/training/picture?name=${encodeURIComponent(name)}&file=${encodeURIComponent(file)}`;
    if (!shots.has(at)) { shots.set(at, null); try { const r = await fetch(at, { headers: headers() }); if (!r.ok) throw 0; shots.set(at, URL.createObjectURL(await r.blob())); } catch { shots.delete(at); return; } }
    if (shots.get(at)) img.src = shots.get(at);
  }
  function job(a) {
    $("learn-job").hidden = !a; if (!a) return;
    const on = LIVE.includes(a.state), left = a.state === "running" && a.seconds ? (a.of - a.at) * a.seconds : 0; $("learn-state").textContent = `${SAID[a.state] || a.state}: step ${num(a.at)} of ${num(a.of)}`; $("learn-bar").firstElementChild.style.width = 100 * a.at / Math.max(1, a.of) + "%";
    $("learn-note").textContent = [a.note && a.note[0].toUpperCase() + a.note.slice(1) + ".", a.error && "It failed: " + a.error + ".", left && a.at ? `${one(a.seconds)} s per step, about ${secs(left)} left.` : "", on && a.vram_gib ? `${one(a.vram_gib)} GB of video memory.` : "", a.count ? `${a.count} pictures.` : "", a.taken && `The Pictures tab has it as ${plainName(a.taken)}.`, a.untaken && `It was not put into the folder of LoRAs: ${a.untaken}.`].filter(Boolean).join(" ");
    $("learn-stop").hidden = !on; $("learn-more").hidden = on || last.busy || a.state !== "done" && !a.resumes; $("learn-more-box").hidden = $("learn-more").hidden; if (document.activeElement !== $("learn-until") && (!$("learn-until").value || drawn.split("|")[0] !== a.name)) $("learn-until").value = a.state === "done" ? a.of + 500 : a.of;
    chart(a); const key = [a.name, a.state, a.pictures_made.length, a.files.length].join("|"); if (key === drawn) return; drawn = key;
    const rows = new Map(); for (const f of a.pictures_made) { const m = /^sample-(\d+)-(\d+)\.png$/.exec(f); if (m) { if (!rows.has(m[2])) rows.set(m[2], []); rows.get(m[2]).push([Number(m[1]), f]); } }
    $("learn-shots").replaceChildren(...[...rows].map(([k, l]) => { const box = el("div"); for (const [step, f] of l) { const fig = el("figure"), img = el("img"); img.alt = `${a.settings.samples[k] || "Sample"}, after ${step} steps`; shot(img, a.name, f); fig.append(img, el("figcaption", "muted small", step ? `Step ${num(step)}` : "Before")); box.append(fig); } const out = el("section"); out.append(el("p", "small", a.settings.samples[k] || ""), box); return out; }));
    $("learn-files").replaceChildren(...a.files.map(f => { const li = el("li", "row"), b = el("button", "btn small", "Put it with the LoRAs"); b.type = "button"; b.setAttribute("aria-label", `Put ${f.name} with the LoRAs`); b.onclick = () => api("/api/training", { do: "take", name: a.name, file: f.name }).then(r => toast(`The Pictures tab has it as ${plainName(r.file)}.`), fail); li.append(el("span", "grow", plainName(f.name)), el("span", "muted small", Math.round(f.size / 1e6) + " MB"), b); return li; }));
  }
  function take(d) { const first = !last; last = d; const live = d.trainings.find(t => LIVE.includes(t.state)); fill("learn-which", d.trainings.map(t => [t.name, `${t.name} (${(SAID[t.state] || t.state).toLowerCase()})`]), live?.name, d.one?.name); form(d, first ? store.get("school", {}) : {}); job(d.one); }
  async function show(fresh) {
    clearTimeout(timer); if ($("school").hidden) return; const mine = ++asked;
    try { const d = await api("/api/training" + (chosen ? "?name=" + encodeURIComponent(chosen) : "")); if (mine !== asked) return; if (fresh === true) fail(); take(d); } catch (e) { fail(e); }
    timer = setTimeout(show, last?.busy ? 2000 : 8000);
  }
  const send = b => { asked++; return api("/api/training", b).then(d => { fail(); take(d); show(); }, fail); };

  function begin() {
    const old = store.get("school", {}); for (const k of KEYS) if (typeof old[k] === "string" && !["model", "vae", "set", "family"].includes(k)) { const was = $("learn-" + k).value; $("learn-" + k).value = old[k]; if (!$("learn-" + k).value) $("learn-" + k).value = was; }
    $("tab-school").onclick = () => tab("school"); if (Array.isArray(old.folds)) for (const f of $("learn-form").querySelectorAll(".fold")) f.open = old.folds.includes(f.id); $("learn-form").onchange = $("learn-form").oninput = keep; $("learn-form").addEventListener("toggle", keep, true); $("learn-family").onchange = () => { form(last); $("learn-rank").value = last.families.find(f => f.id === $("learn-family").value).rank; keep(); }; $("learn-which").onchange = () => { chosen = $("learn-which").value; $("learn-until").value = ""; show(true); };
    $("learn-chart").onpointermove = e => { hover = e.clientX - $("learn-chart").getBoundingClientRect().left; if (last?.one) chart(last.one); }; $("learn-chart").onpointerleave = () => { hover = null; if (last?.one) chart(last.one); };
    $("learn-choose").onclick = async () => { const b = $("learn-choose"); b.disabled = true; try { const r = await api("/api/training", { do: "choose" }); if (r.set) { await show(true); $("learn-set").value = r.set; keep(); toast(`${r.pictures} pictures found.`); } } catch (e) { fail(e); } b.disabled = false; };
    $("learn-stop").onclick = () => send({ do: "stop" }); $("learn-more").onclick = () => send({ do: "continue", name: last.one.name, steps: Number($("learn-until").value) });
    $("learn-form").onsubmit = e => { e.preventDefault(); keep(); const n = k => Number($("learn-" + k).value), name = $("learn-name").value.trim(); chosen = null; $("learn-until").value = "";
      send({ do: "start", name, family: $("learn-family").value, model: $("learn-model").value, vae: $("learn-vae").value, set: $("learn-set").value, trigger: $("learn-trigger").value, steps: n("steps"), size: n("size"), rank: n("rank"), rate: n("rate"), save_every: n("every"), sample_every: n("every"), batch: n("batch"), drop: n("drop") / 100, warmup: n("warmup"), noise: $("learn-noise").value, format: $("learn-format").value, seed: n("seed"), samples: $("learn-samples").value.split("\n").map(s => s.trim()).filter(Boolean) }); };
  }
  return { show, begin };
})();
