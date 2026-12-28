"""Sheets with four sides of one object for the 3D engine, larger than the image model can paint at once.

First the model paints a small sheet, on which every side has its own region: sides painted together match. Then each side is cut out, set large in a picture of its own and
painted again at that size, from what is there, all with one seed. The finished pictures are put together here. If a draft has no four clear sides, each side is painted from
the words alone, with one seed and one region."""
import base64, io, json, random
import numpy as np
from PIL import Image, ImageFilter
import images, sheets

NAMES = ("front", "right", "back", "left")  # the order on the sheet; right and left: where the object faces
SIDES = ("front", "side", "back", "side")  # what the 3D engine is told: the image model at times swaps the side views, and the engine finds out by itself which way they face
SAYS = {"front": "the front view", "right": "the side view facing right", "back": "the back view, seen from behind", "left": "the side view facing left"}
SIZES = {"tall": ((768, 1536), (1024, 1984)), "wide": ((1536, 768), (1984, 1024)), "square": ((1024, 1024), (1408, 1408))}  # of one side: normal, high
DRAFT = {"tall": ((1984, 1024), (1728, 640), (1600, 640)), "wide": ((1408, 1408), (1024, 1024)), "square": ((1408, 1408), (1024, 1024))}  # where two megapixels work, and elsewhere
MIDDLE = "medium grey (50% grey)"  # behind pale objects. Not dark: they may have black parts, such as tyres
FILL, AGAIN = 0.94, 0.45  # how much of its picture a side fills; how much of it is made anew
GROUND = "Plain uniform flat {} background, even soft shadowless lighting, no floor, no shadows, no reflections, no text, no labels."


def plan(b, device="arc"):
    """Checks a request. object: what it is, in every detail; width, depth (front to back) and height: its proportions, in any unit; shape: tall, wide or square, if not from those; style; detail: normal or high; background: a colour (otherwise light grey, or medium grey for pale objects); seed; and whatever else a picture may have (loras, checkpoint, checkpoint2, checkpoint2_share, vae, fast)."""
    what = b.get("object") or b.get("prompt")
    if not isinstance(what, str) or not what.strip() or len(what) > 8000: raise images.BadRequest("object must be a text of up to 8,000 characters that describes the object")
    measures = [images.number(b, k, None, 1e-3, 1e6) for k in ("width", "depth", "height")]
    if any(measures) and not all(measures): raise images.BadRequest("give width, depth and height together, in any unit")
    if all(measures):
        w, d, h = measures; most = max(measures); measures = [max(v, most * 0.08) for v in measures]; k = max(w, d) / h; usual = "tall" if k < 0.64 else "wide" if k > 1.4 else "square"
    else: usual = "tall"
    shape, detail, ground = b.get("shape") or usual, b.get("detail") or "normal", b.get("background") or "light grey"
    if shape not in SIZES: raise images.BadRequest("shape can be tall, wide or square")
    if detail not in ("normal", "high"): raise images.BadRequest("detail can be normal or high")
    if not isinstance(ground, str) or len(ground) > 60: raise images.BadRequest("background must be a colour in a few words")
    style = b.get("style") or "clean studio 3D render"
    if not isinstance(style, str) or len(style) > 200: raise images.BadRequest("style must be a few words")
    if not all(measures): measures = {"tall": (0.4, 0.26, 1), "wide": (0.45, 1, 0.4), "square": (1, 1, 1)}[shape]
    most = images.MOST[device]; size = SIZES[shape][detail == "high"]
    if size[0] * size[1] > most: size = SIZES[shape][0]
    if size[0] * size[1] > most: size = {"tall": (704, 1408), "wide": (1408, 704), "square": (1024, 1024)}[shape]
    return {"what": " ".join(what.split()).rstrip("."), "shape": shape, "size": size, "draft": next(s for s in DRAFT[shape] if s[0] * s[1] <= most), "ground": ground, "measures": tuple(measures), "style": " ".join(style.split()).rstrip(".,"),
            "seed": images.number(b, "seed", random.randrange(1 << 32), 0, (1 << 32) - 1, True), "more": {k: b[k] for k in ("loras", "checkpoint", "checkpoint2", "checkpoint2_share", "vae", "fast", "negative_prompt") if b.get(k) is not None}}


def half(p, name, w, h):
    """Half the width and height of the region for a side in a space of w x h. The model fills a region exactly, so it must have the object's own proportions; all sides have one scale."""
    wide, deep, high = p["measures"]; k = min(h / high, w / max(wide, deep)); return (wide if name in ("front", "back") else deep) * k / 2, high * k / 2


def regions(caption, items):
    """MOSS-Image's own form for pictures with places. items: (caption, (left, top, right, bottom) in pixels from the middle)."""
    return json.dumps({"summary": {"canvas": "single", "caption": caption}, "items": [{"label": "object", "caption": c, "bbox": [y0, x0, y1, x1]} for c, (x0, y0, x1, y1) in items], "bbox_coord_space": "abs_centralized", "bbox_format": "yxyx"}, ensure_ascii=False)


STAND = {"tall": " Figures stand upright, arms hanging down a little away from the body, legs a little apart, in the same pose in every view.", "wide": "", "square": ""}


def drafted(p, turn=0):
    """The request for the sheet to start from. turn: which try."""
    (W, H), n = p["draft"], 4 if p["shape"] == "tall" else 2; w, h = W / n, H / (4 // n); items = []
    for i, name in enumerate(NAMES):
        x, y = (i % n + 0.5) * w - W / 2, (i // n + 0.5) * h - H / 2; a, c = half(p, name, w * 0.84, h * (0.92 if n == 4 else 0.86))
        items.append((f"{SAYS[name]} of the object", tuple(round(v) for v in (x - a, y - c, x + a, y + c))))
    where = "in one row from left to right: the front view, the side view facing right, the back view, the side view facing left" if n == 4 else "in two rows of two: above, the front view and beside it the side view facing right; below, the back view and beside it the side view facing left"
    text = f"A 3D turnaround reference sheet, {p['style']}, showing the same object four times, {where}. The object is {p['what']}. All four views show exactly the same object at the same scale, straight-on orthographic view at eye level with no perspective, complete, with wide empty gaps between them.{STAND[p['shape']]} " + GROUND.format(p["ground"])
    return p["more"] | {"prompt": regions(text, items), "size": f"{W}x{H}", "seed": (p["seed"] + turn) % (1 << 32)}


def side(p, name, start=None):
    """The request for one side: from its place on the draft, or from words alone."""
    W, H = p["size"]; view = SAYS[name] if start is None or name in ("front", "back") else "the exact side view"  # the draft shows which way it faces, perhaps not the one that was asked for
    text = f"A 3D turnaround reference picture, {p['style']}, {view} of one single object. The object is {p['what']}. Straight-on orthographic view at eye level with no perspective, complete.{STAND[p['shape']]} " + GROUND.format(p["ground"])
    if start is not None:
        f = io.BytesIO(); start.save(f, "PNG", compress_level=1); return p["more"] | {"prompt": text, "size": f"{W}x{H}", "seed": p["seed"], "image": "data:image/png;base64," + base64.b64encode(f.getvalue()).decode(), "strength": AGAIN}
    a, c = half(p, name, W * FILL, H * FILL)
    return p["more"] | {"prompt": regions(text, [(f"{SAYS[name]} of {p['what']}", tuple(round(v) for v in (-a, -c, a, c)))]), "size": f"{W}x{H}", "seed": p["seed"]}


def cut(im, p):
    """The four sides of a draft, each large on its own ground, at one scale; None if there are not four clear ones."""
    f = io.BytesIO(); im.save(f, "PNG", compress_level=1)
    try: small, mask = sheets.opened(f.getvalue())
    except sheets.BadSheet: return None
    on = mask > 0.8; H, W = on.shape
    if p["shape"] == "tall": g = sheets.groups(on.sum(0), 4, H * 0.004); boxes = g and [(a, 0, b, H) for a, b in g]
    else:
        r = sheets.groups(on.sum(1), 2, W * 0.004); c = r and [sheets.groups(on[a:b].sum(0), 2, (b - a) * 0.004) for a, b in r]; boxes = c and all(c) and [(x0, y0, x1, y1) for (y0, y1), v in zip(r, c) for x0, x1 in v]
    if not boxes: return None
    mask = mask.copy()
    for b in boxes: sheets.shadow(small, b, mask)
    on = mask > 0.8; found, looks = [], []
    for x0, y0, x1, y1 in boxes:
        m = on[y0:y1, x0:x1]; ys, xs = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
        if not len(ys): return None
        b = (x0 + int(xs[0]), y0 + int(ys[0]), x0 + int(xs[-1]) + 1, y0 + int(ys[-1]) + 1)
        if b[0] <= 1 or b[1] <= 1 or b[2] >= W - 1 or b[3] >= H - 1: return None  # cut off at the edge
        found.append(b); looks.append(on[b[1]:b[3], b[0]:b[2]])
    high = [b[3] - b[1] for b in found]
    if min(high) < 0.75 * max(high): return None
    a = np.asarray(small.convert("RGB")); ground = tuple(int(v) for v in np.median(a[mask < 0.2], 0))
    # Only the object and a soft rim around it go onto the new page, so that no edge of the old ground and nothing of a neighbour shows. The rim keeps light parts that look like the ground.
    w, h = p["size"]; tall = min(h * FILL, min(w * FILL * (b[3] - b[1]) / (b[2] - b[0]) for b in found)); out, soft = [], np.zeros(mask.shape, np.uint8)
    for x0, y0, x1, y1 in boxes: soft[y0:y1, x0:x1] = on[y0:y1, x0:x1] * 255
    rim = Image.fromarray(soft).filter(ImageFilter.MaxFilter(17)).filter(ImageFilter.GaussianBlur(4)); whole = Image.composite(small.convert("RGB"), Image.new("RGB", small.size, ground), rim)
    for i, b in enumerate(found):
        gap = 14; q, scale = whole.crop((max(boxes[i][0], b[0] - gap), max(boxes[i][1], b[1] - gap), min(boxes[i][2], b[2] + gap), min(boxes[i][3], b[3] + gap))), tall / (b[3] - b[1])
        if i == 3 and same_way(looks[1], looks[3]): q = q.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        q = q.resize((max(1, round(q.width * scale)), max(1, round(q.height * scale))), Image.LANCZOS); page = Image.new("RGB", (w, h), ground); page.paste(q, ((w - q.width) // 2, (h - q.height) // 2)); out.append(page)
    return out


def blends(im):
    """How much of the object, 0 to 1, is so close to the ground's colour that cutting it out would take pieces of it along."""
    f = io.BytesIO(); im.save(f, "PNG", compress_level=1)
    try: small, mask = sheets.opened(f.getvalue())
    except sheets.BadSheet: return 1.0
    a = np.asarray(small.convert("RGB")).astype(np.int16); ground = np.median(a[mask < 0.2], 0); on = mask > 0.8; return float((np.abs(a - ground).max(2)[on] < 48).mean())


def same_way(a, b):
    """Whether two side views face the same way, though they should face opposite ways: then one is turned over."""
    fit = lambda m: np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((96, 96), Image.BOX)) > 127
    a, b = fit(a), fit(b); like = lambda x, y: (x & y).sum() / max(1, (x | y).sum()); return like(a, b) > like(a, b[:, ::-1]) + 0.06


def together(pictures, p):
    """The finished sheet: tall sides in one row, others in two rows of two."""
    w, h = p["size"]; n = 4 if p["shape"] == "tall" else 2; out = Image.new("RGB", (w * n, h * (4 // n)))
    for i, q in enumerate(pictures): out.paste(q, (i % n * w, i // n * h))
    return out
