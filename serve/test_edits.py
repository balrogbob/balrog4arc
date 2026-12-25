"""Tests of edits.py: sizes, masks, and that what may not change comes back untouched. Run: python serve/test_edits.py"""
import base64, io
from PIL import Image, ImageChops
import edits, images, pictures


def url(im):
    f = io.BytesIO(); im.save(f, "PNG"); return "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()


def refused(f, *a):
    try: f(*a)
    except (pictures.BadImage, images.BadRequest): return True
    return False


M, U = 1088 * 1088, 1024 * 1024
assert edits.near(1024, 1024, M, U) == (1024, 1024) and edits.near(768, 1344, M, U) == (768, 1344)
for w, h in ((4000, 3000), (3024, 4032), (1920, 1080), (640, 480), (100, 100), (5000, 700), (33, 900)):
    a, b = edits.near(w, h, M, U)
    assert a % 64 == b % 64 == 0 and min(a, b) >= 256 and a * b <= M, (w, h, a, b)
    if max(w, h) < 3 * min(w, h): assert 0.9 < a * h / (b * w) < 1.1, (w, h, a, b)

photo = Image.effect_noise((900, 700), 90).convert("RGB")
e = edits.Edit(photo, None, [[100, 100, 300, 400]], 896, 704)
assert len(e.source) == 896 * 704 * 3 and len(e.mask) == 56 * 44 and 0 < sum(e.mask) < 56 * 44 / 8
made = Image.new("RGB", (896, 704), "red"); out = Image.frombytes("RGB", (896, 704), e.finish(made.tobytes()))
inside, far = (100, 80, 260, 270), (340, 0, 896, 704)
assert not ImageChops.difference(out.crop(inside), made.crop(inside)).getbbox() and not ImageChops.difference(out.crop(far), e.paper.crop(far)).getbbox()

mask = Image.new("L", (90, 70)); mask.putpixel((45, 35), 255)
assert 1 <= sum(edits.Edit(photo, url(mask), None, 896, 704).mask) <= 4
assert edits.Edit(photo, None, None, 896, 704).finish(b"x") == b"x"
assert sum(edits.Edit(photo, None, [[0, 0, 1000, 1000]], 896, 704).mask) == 56 * 44
for bad in ([], [[1, 2, 3]], [[0, 0, 2000, 5]], "x", [[0, 0, True, 5]]): assert refused(edits.Edit, photo, None, bad, 896, 704), bad
assert refused(edits.Edit, photo, url(Image.new("L", (90, 70))), None, 896, 704) and refused(edits.read, "https://example.com/x.png", "image") and refused(edits.read, "data:image/png;base64,AAAA", "image")
for w, h in ((1024, 1024), (1344, 768), (768, 1344), (1216, 832), (832, 1216), (640, 384), (2048, 512)):
    a, b = edits.small(w, h); assert a % 64 == b % 32 == 0 and a // 16 * (b // 16) % 16 == 0 and max(a, b) <= 384 and 0.88 < a * h / (b * w) < 1.13, (w, h, a, b)
two = Image.new("RGB", (512, 512), (10, 20, 30)); two.paste((200, 0, 0), (128, 128, 256, 256)); e = edits.Edit(two, None, [[250, 250, 500, 500]], 512, 512); e.look()
assert e.small_size == (384, 384) and set(Image.frombytes("RGB", e.small_size, e.small).getdata()) == {(10, 20, 30)}

# Making pictures larger: the size, what a request may say, and what the engine reads.
import images
assert images.larger(1024, 1024, 4) == (4096, 4096) and images.larger(1216, 832, 4) == (4864, 3328) and images.larger(640, 480, 1) == (640, 480)
w, h = images.larger(4000, 3000, 4); assert 20e6 < w * h <= images.LARGEST and abs(w / h - 4 / 3) < 0.01
u = lambda **k: images.upscale({"image": url(Image.new("RGB", (100, 60), "red")), **k})
assert (u()["width"], u()["height"]) == (400, 240) and (u(scale=1)["width"], u(scale=2.5)["height"]) == (100, 150)
r = u(seed=7); t = images.enlarge_line(3, r["picture"], (400, 240), 7, ("m.st", "v\u00e4.st")); assert t.startswith(b"enlarge 3 100 60 400 240 7 4 6\nm.stv\xc3\xa4.st") and t.endswith(b"\xff\0\0" * 6000) and len(t) == len(b"enlarge 3 100 60 400 240 7 4 6\n") + 10 + 18000
for bad in ({"scale": 9}, {"scale": "4"}, {"image": "x"}, {"image": None}, {"seed": -1}, {"image": url(Image.new("RGB", (10, 60)))}):
    try: u(**bad); raise SystemExit(f"WRONG: {list(bad)} was taken")
    except images.BadRequest: pass
print("all right")
