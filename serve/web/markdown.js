"use strict";
// Turns a reply's Markdown into page elements. It never builds HTML from text, so nothing the model writes can run.
function markdown(text) {
  const root = el("div", "md"), lines = text.replace(/\r\n?/g, "\n").split("\n");
  let i = 0;

  function inline(to, s) {
    const rule = /!?\[([^\]]*)\]\(<?picture[:/_ -]?(\d+)[^)]*\)|(`+)([^]*?[^`])\3(?!`)|\*\*([^]+?)\*\*|__([^]+?)__|\*([^\s*][^*]*?)\*|\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)|(https?:\/\/[^\s<>"')\]]+)|\[([^\]]+)\]\(<?file:([^)>]+)>?\)/;
    for (let m; (m = rule.exec(s)); s = s.slice(m.index + m[0].length)) {
      to.append(s.slice(0, m.index));
      if (m[2]) { const p = el("span", "drawn", m[1]); p.dataset.picture = m[2]; to.append(p); }  // a picture made in this chat: app.js puts it there
      else if (m[4] !== undefined) to.append(el("code", "", m[4].trim()));
      else if (m[8] || m[10]) { const a = el("a", "", m[8] || m[10]); a.href = m[9] || m[10]; a.target = "_blank"; a.rel = "noopener noreferrer"; to.append(a); }
      else if (m[12]) { const b = el("button", "link", m[11]); b.type = "button"; b.dataset.file = m[12].trim(); to.append(b); }  // a file in the workspace: app.js gives it out
      else { const b = el(m[7] ? "em" : "strong"); inline(b, m[5] || m[6] || m[7]); to.append(b); }
    }
    to.append(s);
    return to;
  }
  const item = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
  const cells = s => s.trim().replace(/^\||\|$/g, "").split(/(?<!\\)\|/).map(c => c.trim().replace(/\\\|/g, "|"));

  function fence(to) {
    const m = /^(\s*)(```+|~~~+)\s*([^`\s]*)/.exec(lines[i]), body = [];
    for (i++; i < lines.length && !(lines[i].trim().startsWith(m[2]) && !lines[i].trim().slice(m[2].length).trim()); i++) body.push(lines[i].startsWith(m[1]) ? lines[i].slice(m[1].length) : lines[i]);
    i++;
    const box = el("div", "code"), head = el("div"), pre = el("pre"), copy = el("button", "", "Copy");
    copy.type = "button"; copy.dataset.copy = "code"; head.append(el("span", "", m[3] || "text"), copy); pre.append(el("code", "", body.join("\n"))); box.append(head, pre); to.append(box);
  }
  function list(to, depth) {
    const first = item.exec(lines[i]), box = el(/\d/.test(first[2]) ? "ol" : "ul"), indent = first[1].length;
    if (box.tagName === "OL") box.start = parseInt(first[2], 10);
    to.append(box);
    for (let li = null; i < lines.length;) {
      const m = item.exec(lines[i]);
      if (m && m[1].length >= indent + 2 && li && depth < 8) { list(li, depth + 1); continue; }
      if (m && m[1].length >= indent) { if (/\d/.test(m[2]) !== (box.tagName === "OL")) break; li = el("li"); inline(li, m[3]); box.append(li); i++; continue; }
      if (li && /^\s*(```|~~~)/.test(lines[i]) && /^\s/.test(lines[i])) { fence(li); continue; }
      if (li && /^\s{2,}\S/.test(lines[i])) { li.append(el("br")); inline(li, lines[i++].trim()); continue; }
      if (li && !lines[i].trim() && i + 1 < lines.length && (/^\s{2,}\S/.test(lines[i + 1]) || (item.exec(lines[i + 1]) || [0, ""])[1].length >= indent && item.test(lines[i + 1]))) { i++; continue; }
      break;
    }
  }

  while (i < lines.length) {
    const s = lines[i]; let m;
    if (!s.trim()) i++;
    else if (/^\s*(```|~~~)/.test(s)) fence(root);
    else if ((m = /^(#{1,6})\s+(.*)$/.exec(s))) { root.append(inline(el("h" + Math.min(5, m[1].length + 2)), m[2].replace(/\s#+$/, ""))); i++; }
    else if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(s)) { root.append(el("hr")); i++; }
    else if (item.test(s)) list(root, 0);
    else if (/^\s*>/.test(s)) { const q = []; while (i < lines.length && /^\s*>/.test(lines[i])) q.push(lines[i++].replace(/^\s*>\s?/, "")); const b = markdown(q.join("\n")), box = el("blockquote"); box.append(...b.childNodes); root.append(box); }
    else if (s.includes("|") && i + 1 < lines.length && /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/.test(lines[i + 1]) && lines[i + 1].includes("-")) {
      const table = el("table"), head = el("tr"); for (const c of cells(s)) head.append(inline(el("th"), c)); table.append(head);
      for (i += 2; i < lines.length && lines[i].includes("|"); i++) { const tr = el("tr"); for (const c of cells(lines[i])) tr.append(inline(el("td"), c)); table.append(tr); }
      const wrap = el("div", "table"); wrap.append(table); root.append(wrap);
    } else {
      const p = el("p"); inline(p, s.trim()); i++;
      while (i < lines.length && lines[i].trim() && !/^\s*(```|~~~|>|#{1,6}\s)/.test(lines[i]) && !item.test(lines[i])) { p.append(/ {2}$/.test(lines[i - 1]) ? el("br") : " "); inline(p, lines[i++].trim()); }
      root.append(p);
    }
  }
  return root;
}
function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }
