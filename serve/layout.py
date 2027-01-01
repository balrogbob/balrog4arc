"""Places in a picture for MOSS-Image: boxes with what belongs in each, turned into the layout prompt the model was trained on (USERGUIDE.md and the prompt enhancer's layout.md of OpenMOSS/MOSS-Image)."""
import json, math, re

MOST, KINDS = 40, ("object", "character", "text")


def read(rows, bad):
    """Checks the "elements" of a request. Each: box: [left, top, right, bottom] from 0 to 1000; caption: what is there; text: the exact words, for writing; kind: "object", "character" or "text" (usual: text if there are words, else object); colors: up to 8 like "#3a7d44"."""
    if not isinstance(rows, list) or not 1 <= len(rows) <= MOST: raise bad(f"elements must be a list of 1 to {MOST}")
    out = []
    for i, r in enumerate(rows, 1):
        if not isinstance(r, dict): raise bad(f"element {i} must be an object with caption and box")
        box, caption, text, colors = r.get("box"), r.get("caption") or "", r.get("text") or "", r.get("colors") or []
        if not isinstance(box, list) or len(box) != 4 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in box): raise bad(f"the box of element {i} must be [left, top, right, bottom], from 0 to 1000")
        x, y = (sorted(min(1000, max(0, v)) for v in box[k::2]) for k in (0, 1))
        if x[1] - x[0] < 1 or y[1] - y[0] < 1: raise bad(f"the box of element {i} is empty")
        if not all(isinstance(s, str) and len(s) <= 8000 for s in (caption, text)): raise bad(f"caption and text of element {i} must be texts of up to 8,000 characters")
        kind = r.get("kind") or ("text" if text.strip() else "object")
        if kind not in KINDS: raise bad(f"the kind of element {i} can be object, character or text")
        if kind == "text" and not text.strip(): raise bad(f"element {i} is writing and needs its words in text")
        if not caption.strip() and kind != "text": raise bad(f"element {i} needs a caption: what is there")
        if not isinstance(colors, list) or len(colors) > 8 or not all(isinstance(c, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", c) for c in colors): raise bad(f"colors of element {i} must be up to 8 like #3a7d44")
        out.append({"kind": kind, "caption": caption.strip() or text.strip(), "text": text if kind == "text" else "", "colors": [c.lower() for c in colors], "box": [x[0], y[0], x[1], y[1]]})
    return out


def prompt(caption, rows, w, h):
    """The layout prompt: pixels from the middle of the picture, top and left first. Edges between two pixels go outwards."""
    low, high = (lambda v, n: math.floor(round(v * n / 1000, 9)) - n // 2), (lambda v, n: math.ceil(round(v * n / 1000, 9)) - n // 2)
    items = [{"label": r["kind"], "caption": r["caption"]} | ({"text": r["text"]} if r["text"] else {}) | ({"palette": r["colors"]} if r["colors"] else {}) | {"bbox": [low(r["box"][1], h), low(r["box"][0], w), high(r["box"][3], h), high(r["box"][2], w)]} for r in rows]
    return json.dumps({"summary": {"canvas": "single", "caption": caption.strip()}, "items": items, "bbox_coord_space": "abs_centralized", "bbox_format": "yxyx"}, ensure_ascii=False, separators=(",", ":"))
