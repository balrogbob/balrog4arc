"use strict";
// The archive of chats: whole conversations with their pictures and what the model had read, packed away on the server's computer.
// Archiving and bringing back run on the server beside everything else; this only starts them and shows how far they are.
const Archive = (() => {
  let busy = false, token = "";
  const size = n => n >= 1 << 30 ? (n / 2 ** 30).toFixed(1) + " GB" : Math.max(1, Math.round(n / 2 ** 20)) + " MB", wait = ms => new Promise(ok => setTimeout(ok, ms));
  function show(v) {
    const box = $("archived"), list = $("archived-list"); box.hidden = !Keep.shared() || !v.chats.length && !busy; $("archived-title").textContent = "Archive (" + v.chats.length + ")";
    $("archived-note").textContent = v.chats.length ? size(v.size) + " of chats in " + size(v.stored) + " on the disk. What chats share is stored once." : "";
    list.replaceChildren(...v.chats.map(c => {
      const row = el("div", "chat-row"), name = el("span", "name", c.title), back = el("button", "del", "Bring back"), del = el("button", "del", "Delete");
      name.title = c.title + "\n" + new Date(c.at * 1000).toLocaleString() + (c.kept ? "\n" + c.kept.toLocaleString() + " tokens of context for " + c.model : "\nWithout the model's context");
      for (const b of [back, del]) { b.type = "button"; b.disabled = busy; b.setAttribute("aria-label", b.textContent + " " + c.title); }
      back.onclick = () => run({ do: "restore", id: c.id }, "Bringing back “" + c.title + "”").then(r => r && toast("The chat is back in the list."));
      del.onclick = () => { if (confirm("Delete “" + c.title + "” from the archive? This cannot be undone.")) run({ do: "delete", id: c.id }, "Deleting “" + c.title + "”"); };
      row.append(name, back, del); return row;
    }));
  }
  async function look() { try { show(await api("/api/archive")); } catch { $("archived").hidden = true; } }
  // Starts one piece of work and waits for its end. Returns its result, or null.
  async function run(order, what) {
    if (busy) { notice("The archive is still busy with another chat."); return null; }
    busy = true; $("archived").hidden = false; $("archived-now").textContent = what + "…"; let missed = 0;
    try {
      await api("/api/archive", order);
      for (;;) {
        await wait(400); let v; try { v = await api("/api/archive"); missed = 0; } catch (e) { if (++missed > 20) throw e; continue; }
        const w = v.work; if (!w) throw new Error("the server was started again meanwhile"); if (w.over) { if (w.error) throw new Error(w.error); return w.result || {}; }
        $("archived-now").textContent = what + ": " + w.step + (w.size > 1 ? " " + Math.round(100 * w.done / w.size) + "%" : "") + "…";
      }
    } catch (e) { notice("The archive did not do this: " + (e instanceof TypeError ? "the server cannot be reached." : e.message)); return null; }
    finally { busy = false; $("archived-now").textContent = ""; look(); }
  }
  async function add(c) {
    if (busy) { notice("The archive is still busy with another chat."); return; } if (jobOf(c)) { notice("This chat is still being answered."); return; }
    await Keep.whole(c); if (c.stub || !c.rev) { notice("This chat is not saved on the server yet, so it cannot be archived."); return; }
    const ready = state?.state === "ready" && state.model === wanted();
    if (!confirm("Archive “" + c.title + "”? It leaves the list in all your browsers, and you can bring it back from the archive." + (ready ? "" : "\n\nIts model is not loaded, so only the messages and pictures are archived. To keep what the model has read too, load it first."))) return;
    const { model, messages, tools, chat_template_kwargs, reasoning_effort } = ready ? await request(c) : {}, rev = c.rev;
    const r = await run({ do: "add", id: c.id, rev, ...(ready ? { request: { model, messages, tools, chat_template_kwargs, reasoning_effort } } : {}) }, "Archiving “" + c.title + "”"); if (!r) return;
    Keep.gone(c); toast(r.kept ? "Archived with " + r.kept.toLocaleString() + " tokens of context. It took " + size(r.added) + " more." : "Archived without the model's context.");
  }
  function tick(s) { const t = Keep.shared() ? "on" + (s.chats || "") : ""; if (t !== token && !busy) { token = t; if (t) look(); else $("archived").hidden = true; } }
  return { add, tick };
})();
