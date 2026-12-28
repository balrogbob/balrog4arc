"""Tests for view_sheets.py: regions, cutting a draft into sides, putting the sheet together. python serve/test_view_sheets.py. Needs no model."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image, ImageDraw
import images, sheets, view_sheets as v


def refused(b, device="arc"):
    try: v.plan(b, device); return False
    except images.BadRequest: return True


def draft(p, same=False, touching=False):
    """A sheet as the image model might paint it: a box with a nose, which shows where it faces, in the regions that were asked for."""
    q = v.drafted(p); w, h = (int(x) for x in q["size"].split("x")); im = Image.new("RGB", (w, h), (200, 205, 210)); d = ImageDraw.Draw(im)
    for i, x in enumerate(json.loads(q["prompt"])["items"]):
        y0, x0, y1, x1 = x["bbox"]; b = [x0 + w // 2, y0 + h // 2, x1 + w // 2, y1 + h // 2]; assert 0 <= b[0] < b[2] <= w and 0 <= b[1] < b[3] <= h; m = (b[2] - b[0]) // 3
        if touching: b[0], b[2] = b[0] - w // 6, b[2] + w // 6
        ahead = {1: 1, 3: 1 if same else -1}.get(i, 0); body = [b[0] + (m if ahead < 0 else 0), b[1], b[2] - (m if ahead > 0 else 0), b[3]]; d.rectangle(body, fill=(180, 60, 30))
        if ahead: d.rectangle([body[2], b[1] + 20, b[2], b[1] + 90] if ahead > 0 else [b[0], b[1] + 20, body[0], b[1] + 90], fill=(20, 60, 160))
    return im


if __name__ == "__main__":
    man, car, cube = ({"object": "a thing.", "width": a, "depth": b, "height": c} for a, b, c in ((62, 50, 170), (165, 380, 155), (10, 10, 10)))
    assert [v.plan(b)["shape"] for b in (man, car, cube)] == ["tall", "wide", "square"] and v.plan({"object": "x"})["shape"] == "tall"
    assert v.plan(man)["size"] == (768, 1536) and v.plan(man | {"detail": "high"})["size"] == (1024, 1984) and v.plan(car | {"detail": "high"})["size"] == (1984, 1024)
    for b in (man, car, cube):
        for device in images.MOST:
            for detail in ("normal", "high"):
                p = v.plan(b | {"detail": detail}, device)
                for w, h in (p["size"], p["draft"]): assert w * h <= images.MOST[device] and w % 64 == h % 64 == 0 and 256 <= min(w, h) and max(w, h) <= 2048, (device, w, h)
    assert refused({}) and refused({"object": " "}) and refused(man | {"shape": "round"}) and refused(man | {"height": None}) and refused(man | {"height": 0}) and refused(man | {"detail": "x"}) and refused(man | {"seed": -1}) and refused(man | {"style": 3})
    for b in (man, car, cube):
        p = v.plan(b | {"seed": 5}); it = json.loads(v.drafted(p)["prompt"])["items"]; size = [(x["bbox"][3] - x["bbox"][1], x["bbox"][2] - x["bbox"][0]) for x in it]
        assert abs(size[0][0] / size[0][1] - b["width"] / b["height"]) < 0.02 and abs(size[1][0] / size[1][1] - b["depth"] / b["height"]) < 0.03 and size[0] == size[2] and size[1] == size[3], size
        im = draft(p); sides = v.cut(im, p); assert sides and all(s.size == p["size"] for s in sides); high = []
        for s in sides:
            m = np.abs(np.asarray(s).astype(int) - np.asarray(s)[0, 0]).max(2) > 40; high.append(int(np.ptp(np.flatnonzero(m.any(1))))); assert not m[0].any() and not m[-1].any() and not m[:, 0].any() and not m[:, -1].any()
        assert max(high) - min(high) <= 12, high
        whole = v.together(sides, p); n = 4 if p["shape"] == "tall" else 2; assert whole.size == (p["size"][0] * n, p["size"][1] * 4 // n)
        import io; f = io.BytesIO(); whole.save(f, "PNG"); assert len(sheets.views(f.getvalue(), 4)) == 4  # and the 3D engine's cutter finds them again
        assert v.side(p, "back", sides[2])["strength"] == v.AGAIN and "image" not in v.side(p, "back") and v.side(p, "back")["seed"] == 5
        assert "facing" not in v.side(p, "right", sides[1])["prompt"] and "facing right" in v.side(p, "right")["prompt"]
        blue = lambda s: np.flatnonzero(((np.asarray(s)[..., 2] > 130) & (np.asarray(s)[..., 0] < 70)).any(0)).mean() > s.width / 2
        assert blue(sides[1]) and not blue(sides[3]); turned = v.cut(draft(p, same=True), p); assert blue(turned[1]) and not blue(turned[3])  # both faced one way: the second is turned over
    assert v.cut(draft(v.plan(man), touching=True), v.plan(man)) is None and v.cut(Image.new("RGB", (1984, 1024), "gray"), v.plan(man)) is None
    im = draft(v.plan(cube)); assert v.blends(im) < 0.2; white = np.asarray(im).copy(); white[(np.abs(white.astype(int) - (180, 60, 30)).max(2) < 5)] = (236, 238, 240); assert v.blends(Image.fromarray(white)) > 0.2
    # The shadow on the ground goes; light cuffs above dark boots, and black tyres on medium grey, stay.
    from PIL import ImageFilter
    def lit(ground, parts, shade):
        im = Image.new("RGB", (800, 800), ground); d = ImageDraw.Draw(im); d.rectangle((200, 690, 600, 712), fill=tuple(int(c * shade) for c in ground)); im = im.filter(ImageFilter.GaussianBlur(6)); d = ImageDraw.Draw(im)
        for box, colour in parts: d.rectangle(box, fill=colour)
        f = io.BytesIO(); im.save(f, "PNG"); im, m = sheets.opened(f.getvalue()); m = m.copy(); sheets.shadow(im, (0, 0, 800, 800), m); return m > 0.5
    m = lit((190, 200, 215), [((250, 100, 550, 600), (200, 80, 30)), ((250, 600, 300, 625), (150, 158, 170)), ((250, 625, 300, 700), (90, 50, 30)), ((500, 600, 550, 700), (90, 50, 30))], 0.5)
    assert m[612, 275] and m[660, 275] and m[300, 400] and not m[700, 400]
    m = lit((100, 111, 126), [((250, 100, 550, 620), (240, 240, 240)), ((250, 620, 320, 700), (45, 50, 57)), ((480, 620, 550, 700), (45, 50, 57))], 0.8); assert m[640:695, 260:310].all() and m[640:695, 490:540].all() and m[300, 400]
    print("all right")
