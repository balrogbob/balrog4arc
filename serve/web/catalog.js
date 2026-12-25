"use strict";
// Saves pictures as a page that works without the server: DATE-TIME-balrog.html, and the pictures in the folder images beside it.
const Catalog = (() => {
  const two = n => String(n).padStart(2, "0"), stamp = t => { const d = new Date(t); return [d.getFullYear(), two(d.getMonth() + 1), two(d.getDate())].join("-") + "-" + two(d.getHours()) + two(d.getMinutes()) + two(d.getSeconds()); };
  const read = async f => { const r = await fetch("/web/" + f); if (!r.ok) throw new Error("the server did not send " + f); return r.text(); };

  // What the page needs of the server's own style, and nothing that would fetch a font.
  const STYLE = `* { box-sizing: border-box; } [hidden] { display: none !important; }
body { margin: 0; padding: 24px 20px 48px; background: var(--st-bg); color: var(--st-ink); font: 400 15px/1.55 var(--st-font); }
h1 { font-size: 20px; margin: 0 0 4px; } .lead { margin: 0 0 20px; } .muted { color: var(--st-ink-muted); } .small { font-size: 13px; } .grow { flex: 1; }
.row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
button { font: inherit; } .btn { background: var(--st-surface); border: 1px solid var(--st-line); border-radius: 8px; padding: 6px 12px; cursor: pointer; font-size: 14px; } .btn:hover { border-color: var(--st-accent); } .btn:disabled { opacity: .5; cursor: default; }
.btn.primary { background: #0c8a60; border-color: transparent; color: #fff; } :focus-visible { outline: 2px solid var(--st-focus); outline-offset: 2px; }`;
  async function page(rows, when) {
    const [tokens, look, code] = await Promise.all([read("tokens.css"), read("gallery.css"), read("gallery.js")]), title = "Pictures, " + new Date(when).toLocaleString();
    const data = JSON.stringify(rows).replace(/</g, "\\u003c").replace(/\u2028/g, "\\u2028").replace(/\u2029/g, "\\u2029");
    return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${title.replace(/[<&]/g, "")}</title>
<style>
${tokens.replace(/@font-face\s*\{[^}]*\}/g, "")}
${STYLE}
${look}
</style>
</head>
<body>
<h1>${title.replace(/[<&]/g, "")}</h1>
<p class="lead muted">${rows.length === 1 ? "1 picture" : rows.length + " pictures"}, made with balrog4arc</p>
<div class="shots" id="shots"></div>
<script>
if (matchMedia("(prefers-color-scheme: dark)").matches) document.documentElement.dataset.theme = "dark";
${code}
const pictures = ${data};
document.getElementById("shots").append(...pictures.map(s => Gallery.card(s, pictures)));
</script>
</body>
</html>
`;
  }

  // A zip file without compression: PNG files are compressed already.
  const TABLE = Uint32Array.from({ length: 256 }, (_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? n >>> 1 ^ 0xedb88320 : n >>> 1; return n; });
  const crc = b => { let c = -1; for (let i = 0; i < b.length; i++) c = TABLE[(c ^ b[i]) & 255] ^ c >>> 8; return ~c >>> 0; };
  async function zip(files, when) {
    const d = new Date(when), time = d.getHours() << 11 | d.getMinutes() << 5 | d.getSeconds() >> 1, day = d.getFullYear() - 1980 << 9 | d.getMonth() + 1 << 5 | d.getDate(), out = [], index = []; let at = 0;
    const head = (sign, a) => { const v = new DataView(new ArrayBuffer(sign === 0x04034b50 ? 30 : 46)); let p = 4; v.setUint32(0, sign, true); for (const [n, x] of a) { n === 2 ? v.setUint16(p, x, true) : v.setUint32(p, x, true); p += n; } return v.buffer; };
    for (const [name, blob] of files) {
      const bytes = new Uint8Array(await blob.arrayBuffer()), n = new TextEncoder().encode(name), c = crc(bytes), both = [[2, 20], [2, 0x800], [2, 0], [2, time], [2, day], [4, c], [4, bytes.length], [4, bytes.length], [2, n.length], [2, 0]];
      out.push(head(0x04034b50, both), n, bytes); index.push(head(0x02014b50, [[2, 20], ...both, [2, 0], [2, 0], [2, 0], [4, 0], [4, at]]), n); at += 30 + n.length + bytes.length;
      if (at > 0xf0000000) throw new Error("the pictures are too large for one zip file");
    }
    const size = index.reduce((s, x) => s + x.byteLength, 0), end = new DataView(new ArrayBuffer(22)); [[0, 0x06054b50], [12, size], [16, at]].forEach(([p, x]) => end.setUint32(p, x, true)); end.setUint16(8, files.length, true); end.setUint16(10, files.length, true);
    return new Blob([...out, ...index, end.buffer], { type: "application/zip" });
  }

  // Returns what to tell the user, or nothing when they changed their mind. list: pictures as gallery.js takes them, each with its file in blob and when it was made in time.
  async function save(list) {
    const when = Date.now(), name = stamp(when) + "-balrog"; let place = null;
    if (window.showDirectoryPicker) {  // Chrome and Edge, on the PC itself or over https. It has to come before anything slow, or the browser forgets the click
      try { place = await showDirectoryPicker({ id: "catalog", mode: "readwrite", startIn: "pictures" }); } catch (e) { if (e.name === "AbortError") return ""; if (e.name !== "SecurityError" && e.name !== "NotAllowedError") throw e; }
    }
    const rows = [], files = []; list.forEach((s, i) => { const file = `images/${stamp(s.time)}-${two(list.length - i)}-${s.seed}.png`; rows.push({ src: file, w: s.w, h: s.h, name: file.slice(7), prompt: s.prompt, facts: s.facts, made: s.made }); files.push([file, s.blob]); });
    files.push([name + ".html", new Blob([await page(rows, when)], { type: "text/html" })]);
    if (place) {
      const images = await place.getDirectoryHandle("images", { create: true });
      for (const [f, blob] of files) { const h = await (f.startsWith("images/") ? images : place).getFileHandle(f.replace("images/", ""), { create: true }), w = await h.createWritable(); await w.write(blob); await w.close(); }
      return `Saved in ${place.name}: ${name}.html and ${list.length === 1 ? "1 picture" : list.length + " pictures"} in the folder images.`;
    }
    const a = document.createElement("a"), url = URL.createObjectURL(await zip(files, when)); a.href = url; a.download = name + ".zip"; document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(url), 60000);
    return `Downloaded as ${name}.zip. Unpack it and open ${name}.html.`;
  }
  return { save, page, zip };
})();
