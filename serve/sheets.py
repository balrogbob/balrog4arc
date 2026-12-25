"""Pictures for the 3D engine: one sheet with an object's sides next to each other (front, side, back, other side), or a single picture, cut into views.

Each view is a square of 1024 x 1024 with the object in the middle on pure black, 1 / 1.1 of the square's size. That is how Pixal3D's model learned to see."""
import io
import numpy as np
from PIL import Image, ImageFilter

SIDE, PAD, WORK = 1024, 1.1, 1536


class BadSheet(Exception): pass


def outside(like):
    """Of the places in `like`, those that can be reached from the picture's edge."""
    out = np.zeros_like(like)
    if like.size > 200_000:  # first at half the size, where only squares that are open altogether count
        h, w = like.shape[0] // 2 * 2, like.shape[1] // 2 * 2; q = like[:h:2, :w:2] & like[1:h:2, :w:2] & like[:h:2, 1:w:2] & like[1:h:2, 1:w:2]; out[:h, :w] = outside(q).repeat(2, 0).repeat(2, 1)
    out[0], out[-1], out[:, 0], out[:, -1] = like[0], like[-1], like[:, 0], like[:, -1]
    def sweep(o, k):  # along the rows: a place joins if the last closed one lies before the last open one
        at = np.arange(o.shape[1], dtype=np.int32)[None]
        return k & (np.maximum.accumulate(np.where(o, at, -1), 1) > np.maximum.accumulate(np.where(k, -1, at), 1))
    while True:
        n = int(out.sum())
        for turn in (lambda a: a, lambda a: a[:, ::-1], lambda a: a.T, lambda a: a.T[:, ::-1]): t = turn(out); t |= sweep(t, turn(like))
        if int(out.sum()) == n: return out


def grow(m):
    o = m.copy(); o[1:] |= m[:-1]; o[:-1] |= m[1:]; o[:, 1:] |= m[:, :-1]; o[:, :-1] |= m[:, 1:]; return o


def figure(im):
    """Where the object is, 0 to 1, from the picture's own transparency or against its plain background. im: RGBA."""
    a = np.asarray(im)
    if (a[..., 3] < 128).mean() > 0.02: return a[..., 3].astype(np.float32) / 255
    rgb = a[..., :3].astype(np.int16); edge = np.concatenate([rgb[:3].reshape(-1, 3), rgb[-3:].reshape(-1, 3), rgb[:, :3].reshape(-1, 3), rgb[:, -3:].reshape(-1, 3)])
    ground = np.median(edge, 0); far = np.abs(rgb - ground).max(2); noise = np.quantile(np.abs(edge - ground).max(1), 0.9)
    if noise > 40: raise BadSheet("the background is not plain. The picture needs one flat colour behind the object, or transparency.")
    back = outside(far <= max(14, noise * 2 + 6))
    # Closed gaps, such as between an arm and the body: only where the colour is the background's almost exactly, and over more than a speck.
    hole = (far <= max(4, noise + 2)) & ~back
    if hole.any():
        core = hole.copy()
        for _ in range(6): core = ~grow(~core)
        for _ in range(9): core = grow(core) & hole
        back |= core
    return 1 - grow(back).astype(np.float32)  # one pixel less than found: the edge has some of the background's colour


def runs(line, least):
    """The filled stretches of a line of numbers, those that are more than specks."""
    on = np.concatenate([[False], line > least, [False]]); d = np.flatnonzero(on[1:] != on[:-1]); return [(int(a), int(b)) for a, b in zip(d[::2], d[1::2])]


def groups(line, n, least):
    """n stretches, parted at the widest gaps; None if there are not enough."""
    r = runs(line, least); big = max((b - a for a, b in r), default=0); r = [x for x in r if x[1] - x[0] > big * 0.02]
    if len(r) < n: return None
    gaps = sorted(range(1, len(r)), key=lambda i: r[i - 1][1] - r[i][0])[:n - 1]; cut = [0, *sorted(gaps), len(r)]
    return [(r[a][0], r[b - 1][1]) for a, b in zip(cut, cut[1:])]


def shadow(im, box, mask):
    """Takes what is left of a shadow or a reflection on the ground out of the mask: haze of the background's own hue around the lowest part of the object, without edges in it."""
    x0, y0, x1, y1 = box; ys = np.flatnonzero((mask[y0:y1, x0:x1] > 0.8).any(1))
    if not len(ys): return
    top, end = y0 + int(ys[0] + 0.86 * (ys[-1] - ys[0])), y1; rgb = np.asarray(im.crop((x0, top, x1, end)).convert("RGB").filter(ImageFilter.BoxBlur(1))).astype(np.float32); m = mask[top:end, x0:x1]; back = m < 0.5
    if back.sum() < 64: return
    ground = np.median(rgb[back], 0); bright = rgb.mean(2) / max(1, ground.mean()); hue = np.abs(rgb - ground * bright[..., None]).max(2); step = np.zeros(m.shape, np.float32); g = rgb.mean(2)
    step[1:] = np.abs(g[1:] - g[:-1]); step[:, 1:] = np.maximum(step[:, 1:], np.abs(g[:, 1:] - g[:, :-1])); top_light = 1.15 if ground.mean() > 110 else 1 + 70 / max(20, ground.mean()); haze = back | (hue < (9 if ground.mean() > 110 else 14)) & ((bright > 0.45) | (ground.mean() <= 110)) & (bright < top_light) & (step < 7)
    now = back.copy()
    for turn in range(2):
        for _ in range(4000):
            n = grow(now) & haze
            if (n == now).all(): break
            now = n
        if turn: break
        rest = ~now  # the thin rim that a shadow leaves behind may hide more of it
        for _ in range(2): rest = ~grow(~rest)
        for _ in range(3): rest = grow(rest)
        now |= ~rest & (hue < 14)
    m[grow(now & ~back) & (hue < 14)] = 0; m[now] = 0


def square(im, box, mask, high=0, size=0):
    """high, size: with several sides, all are drawn equally high, and the largest one fills the square."""
    x0, y0, x1, y1 = box; m = mask[y0:y1, x0:x1]; ys, xs = np.flatnonzero((m > 0.8).any(1)), np.flatnonzero((m > 0.8).any(0))
    if not len(ys) or not len(xs): raise BadSheet("no object was found in the picture")
    x1, y1, x0, y0 = x0 + int(xs[-1]) + 1, y0 + int(ys[-1]) + 1, x0 + int(xs[0]), y0 + int(ys[0]); s = (size * (y1 - y0) / high if size else max(x1 - x0, y1 - y0)) * PAD
    if s < 64: raise BadSheet("the object in the picture is too small")
    c = np.concatenate([np.asarray(im)[y0:y1, x0:x1, :3], (mask[y0:y1, x0:x1, None] * 255).astype(np.uint8)], 2).astype(np.uint16); c[..., :3] = c[..., :3] * c[..., 3:] // 255
    w, h = max(1, round((x1 - x0) / s * SIDE)), max(1, round((y1 - y0) / s * SIDE)); out = Image.new("RGB", (SIDE, SIDE)); out.paste(Image.fromarray(c[..., :3].astype(np.uint8)).resize((w, h), Image.LANCZOS if w < x1 - x0 else Image.BICUBIC), ((SIDE - w) // 2, (SIDE - h) // 2))
    return out


def views(data, count=0):
    """The sides on a sheet, in reading order, as pictures. data: a file's bytes. count: 4, 1 (one picture of the object), or 0 to find out."""
    try: im = Image.open(io.BytesIO(data)); im.load(); im = im.convert("RGBA")
    except Exception: raise BadSheet("this is not a picture that can be read")
    if im.width * im.height > 120_000_000: raise BadSheet("the picture is too large")
    k = min(1, WORK / im.height if im.width > 1.6 * im.height else 2 * WORK / max(im.size)); im = im.resize((round(im.width * k), round(im.height * k)), Image.BOX) if k < 1 else im
    mask = figure(im); on = mask > 0.8; H, W = on.shape
    if not on.any(): raise BadSheet("no object was found in the picture")
    boxes = None
    if count != 1:
        if W > 1.25 * H or count == 4:
            g = groups(on.sum(0), 4, H * 0.004)
            if g: boxes = [(a, 0, b, H) for a, b in g]
        if not boxes and W < 1.6 * H:  # two rows of two
            r = groups(on.sum(1), 2, W * 0.004)
            if r:
                c = [groups(on[a:b].sum(0), 2, (b - a) * 0.004) for a, b in r]
                if all(c) and min(b - a for a, b in r) > 0.5 * max(b - a for a, b in r): boxes = [(x0, y0, x1, y1) for (y0, y1), v in zip(r, c) for x0, x1 in v]
        if boxes:  # four sides of one thing are about equally high; otherwise these are parts of a single picture
            high = [int(np.ptp(np.flatnonzero(on[b[1]:b[3], b[0]:b[2]].any(1)))) for b in boxes]
            if count == 0 and min(high) < 0.6 * max(high): boxes = None
        if count == 4 and not boxes: raise BadSheet("four separate sides were not found in the picture: they need a plain background and a clear gap between them")
    boxes = boxes or [(0, 0, W, H)]; mask = mask.copy()
    for b in boxes: shadow(im, b, mask)
    if len(boxes) == 1: return [square(im, boxes[0], mask)]
    spans = []
    for x0, y0, x1, y1 in boxes: m = mask[y0:y1, x0:x1] > 0.8; spans.append((np.ptp(np.flatnonzero(m.any(1))) + 1, np.ptp(np.flatnonzero(m.any(0))) + 1) if m.any() else (1, 1))
    high = max(h for h, _ in spans); size = max(high, max(w * high / h for h, w in spans)); return [square(im, b, mask, high, size) for b in boxes]
