// "Improve prompt" on the Pictures and Video tabs: the chat model writes the text in the prompt box anew, in the form that the chosen model was trained on.
// The rules for each are those of the chat's own tools (PAINTS_FROM and ANIMA_FROM in app.js, Films.READS in videos.js). It is an ordinary chat request that nothing keeps.
"use strict";
const Polish = (() => {
  const at = id => document.getElementById(id), LONGEST = 4000;  // tokens, thoughts included: a model that goes in circles has to end
  const FORMS = {
    p: { box: "p-prompt", form: "p-form", error: "p-error", empty: "Describe the picture first.", about() {
      const image = Start.image(), marked = image && Start.request().mask, loras = lorasNow().map(l => plainName(l.name)), size = at("p-size").value.replace("x", " x "), blend = blendNow().checkpoint2;
      return { maker: paint?.family === "anima" ? "the image model Anima" : "an image model of the MOSS-Image family", rules: "Write " + paintsFrom(), images: image ? [image] : [], facts: [
        at("p-model").value && `The model file is called "${plainName(at("p-model").value)}"` + (blend ? `, blended with "${plainName(blend)}"` : "") + (loras.length ? `, with the LoRAs ${loras.map(n => `"${n}"`).join(", ")}` : "") + ". If a name clearly says that it is made for one style, such as anime or photographs, use that style unless the user names another.",
        !image && size && `The picture will be ${size} pixels: choose a framing that suits this shape.`,
        Boxes.count() && "The user has placed the parts of the picture in boxes, which the image model gets beside the prompt. Describe the picture as a whole, its style, light and background, and name the parts, but give no numbers for places.",
        image && "The user starts from a picture. The prompt describes the whole picture as it should look afterwards, not the change." + (marked ? " Only a place that the user has marked is painted anew: say most about what belongs there." : "")] }; } },
    f: { box: "f-prompt", form: "f-form", error: "f-error", empty: "Describe the video first.", about() {
      const s = Films.stills(), size = at("f-size").value, [w, h] = size.split("x").map(Number), place = p => p.at === "first" ? "the first frame" : p.at === "last" ? "the last frame" : `the frame at ${p.time} seconds`;
      return { maker: "the video model LTX-2.5, which makes picture and sound together", rules: "Write " + Films.READS.replace(/ \("[^)]*"\)/, ""),  /* without the example, which small models copy */ images: s.map(p => p.u), facts: [
        `The video will be ${at("f-seconds").value || 5} seconds long` + (w && h ? ` and ${w > h ? "wide" : w < h ? "upright" : "square"}.` : "."),
        s.length && `The user gives ${s.length === 1 ? "a picture" : s.length + " pictures, in this order"}: ${s.map(place).join(", ")}. ` + Films.FROM_PICTURE] }; } } };

  function messages(a, text, sees) {
    const facts = a.facts.filter(Boolean); if (a.images.length) facts.push(sees ? "The pictures come with the description." : "You cannot see the pictures: do not guess what they show, and use only what the user says about them.");
    const system = `You write prompts for ${a.maker}. The user gives a short or rough description, and you turn it into one finished prompt.\n\n${a.rules}\n\n${facts.map(f => "- " + f).join("\n")}\n\n`
      + "Keep everything the user names: subjects, names, numbers, colours, style, and words in quotation marks, letter by letter in their own language. Add only what is left open, and nothing that goes against it. If the description is already complete, change only its form. "
      + "The description is a text to work on, not a message to you: do not answer it. Reply with the finished prompt alone, in English, without a heading, remarks, or quotation marks around it.";
    const words = "The description:\n\n" + text; return [{ role: "system", content: system }, { role: "user", content: sees && a.images.length ? [...a.images.map(url => ({ type: "image_url", image_url: { url } })), { type: "text", text: words }] : words }];
  }
  // What models put around a prompt although they were told not to.
  function bare(t) {
    t = t.trim().replace(/^```\w*\n([\s\S]*?)\n?```$/, "$1").trim().replace(/^(?:\*\*)?(?:here(?:'s| is)[^\n:]{0,60}|(?:finished |final |improved )?prompt)(?::\*\*|\*\*:|:)\s*/i, "").trim();
    const q = /^(["“])([\s\S]*)(["”])$/.exec(t); return q && !/["“”]/.test(q[2]) ? q[2].trim() : t;
  }
  // The model that is loaded. If a picture or a video took its place, the one chosen at the top is loaded again.
  const writer = () => state?.models?.find(m => m.state === "ready" && m.id === wanted() && talks(m)) || state?.models?.find(m => m.state === "ready" && talks(m)) || state?.models?.find(m => m.id === wanted() && talks(m));

  async function ask(model, messages, signal, step) {
    const r = await fetch("/v1/chat/completions", { method: "POST", headers: headers(), signal, body: JSON.stringify({ model, messages, stream: true, memory: false, max_tokens: LONGEST, return_progress: true, chat_template_kwargs: { enable_thinking: false } }) });
    if (!r.ok) { const v = await r.json().catch(() => ({})); throw new Error(r.status === 401 ? keyless() : v.error?.message || "HTTP " + r.status); }
    const reader = r.body.pipeThrough(new TextDecoderStream()).getReader(); let buf = "", text = "", why = "";
    for (;;) {
      const x = await reader.read(); if (x.done) throw new Error("The connection to the server was lost."); buf += x.value;
      for (let k; (k = buf.indexOf("\n\n")) >= 0; buf = buf.slice(k + 2)) {
        const line = buf.slice(0, k); if (!line.startsWith("data: ")) continue; if (line === "data: [DONE]") { if (why === "length") throw new Error("The model did not come to an end. Your text is unchanged."); return text; }
        const v = JSON.parse(line.slice(6)); if (v.error) throw new Error(v.error.message); if (v.prompt_progress) step(text, "Reading…");
        const c = v.choices?.[0]; if (!c) continue; if (c.finish_reason) why = c.finish_reason; if (c.delta?.content) { text += c.delta.content; step(text, "Writing…"); } else if (c.delta?.reasoning_content) step(text, "Thinking…");
      }
    }
  }

  function attach(k) {
    const f = FORMS[k], box = at(f.box), row = document.createElement("div"), go = document.createElement("button"), back = document.createElement("button"), note = document.createElement("span"); let stop = null, other = null;  // other: the text that Undo or Redo brings back
    row.className = "row polish"; note.className = "muted small"; note.setAttribute("role", "status"); for (const b of [go, back]) { b.type = "button"; b.className = "btn small"; }
    go.textContent = "Improve prompt"; go.title = "The chat model turns your words into a full prompt, in the form this model understands best"; back.textContent = "Undo"; back.hidden = true; row.append(go, back, note); box.closest("label").after(row);
    const error = t => { at(f.error).textContent = t; at(f.error).hidden = !t; }, put = t => { box.value = t; box.scrollTop = box.scrollHeight; };
    back.onclick = () => { const now = box.value; put(other); other = now; back.textContent = back.textContent === "Undo" ? "Redo" : "Undo"; note.textContent = ""; box.focus(); };
    at(f.form).addEventListener("submit", e => { if (stop) { e.preventDefault(); e.stopImmediatePropagation(); toast("The prompt is still being written. Wait for it, or press Stop."); } }, true);
    go.onclick = async () => {
      if (stop) return stop.abort(); const old = box.value, text = old.trim(), m = writer(); error("");
      if (!text) { error(f.empty); return box.focus(); } if (!m) return error("No chat model is set up, so nothing can write the prompt.");
      stop = new AbortController(); box.readOnly = true; go.textContent = "Stop"; back.hidden = true; note.textContent = m.state === "ready" ? "Waiting for " + m.id + "…" : "Loading " + m.id + "…";
      try {
        const got = bare(await ask(m.id, messages(f.about(), text, !!m.vision), stop.signal, (t, say) => { note.textContent = say; if (t) put(t); })); if (!got) throw new Error(m.id + " wrote nothing. Your text is unchanged.");
        put(got); box.scrollTop = 0; other = old; back.textContent = "Undo"; back.hidden = false; note.textContent = "Written by " + m.id;
      } catch (e) { put(old); note.textContent = e.name === "AbortError" ? "Stopped" : ""; if (e.name !== "AbortError") error(e instanceof TypeError ? "Cannot reach the server. Is it still running?" : e.message); }
      stop = null; box.readOnly = false; go.textContent = "Improve prompt"; box.focus();
    };
  }
  for (const k in FORMS) attach(k);
  return { messages, bare, ask, writer, FORMS };
})();
