"""Checks serve/solids.py and sheets.py without an engine: python serve/test_solids.py. With --engine MODEL EYES SHAPE COLOUR PICTURE OUT it makes a 3D model with bin/pixal.exe, as the server would."""
import base64, io, json, pathlib, struct, subprocess, sys, tempfile, time
import numpy as np
from PIL import Image, ImageDraw
import cutouts, sheets, solids


def sheet(order, ground=(30, 30, 30), rows=1):
    """A made-up figure from four sides: `order` of front, back, left, right."""
    def side(k):
        im = Image.new("RGB", (300, 640), ground); d = ImageDraw.Draw(im)
        d.ellipse((110, 30, 190, 130), fill=(200, 150, 120))
        if k in ("front", "back"): d.rectangle((80, 130, 220, 420), fill=(180, 40, 40)); d.rectangle((90, 420, 140, 610), fill=(60, 60, 200)); d.rectangle((160, 420, 210, 610), fill=(60, 60, 200)); d.rectangle((220, 140, 260, 260), fill=(250, 240, 80))
        else: d.rectangle((115, 130, 185, 420), fill=(180, 40, 40)); d.rectangle((120, 420, 180, 610), fill=(60, 60, 200)); d.rectangle((60, 580, 180, 610), fill=(90, 60, 40)); d.polygon([(110, 70), (90, 85), (110, 95)], fill=(200, 150, 120))
        return im.transpose(Image.FLIP_LEFT_RIGHT) if k in ("back", "right") else im
    v = [side(k) for k in order]
    n = 4 // rows
    im = Image.new("RGB", (340 * n, 680 * rows), ground)
    for i, p in enumerate(v): im.paste(p, (20 + 340 * (i % n), 20 + 680 * (i // n)))
    f = io.BytesIO(); im.save(f, "PNG"); return f.getvalue()


def refused(b):
    try: solids.request(b)
    except solids.BadRequest: return True
    return False


def cube():
    at, tri = [], []
    for a in range(3):
        for s in (-.5, .5):
            n = len(at)
            for u, v in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5)): p = [0, 0, 0]; p[a], p[(a + 1) % 3], p[(a + 2) % 3] = s, u, v; at.append(p)
            tri += [[n, n + 1, n + 2], [n, n + 2, n + 3]] if s > 0 else [[n, n + 2, n + 1], [n, n + 3, n + 2]]
    n = len(at); c = np.zeros((n, 4), np.float32); c[:, 0] = c[:, 3] = 1
    b = b"".join(x.tobytes() for x in (np.float32(at), np.float32(at), c, np.zeros((n, 2), np.float32), np.uint32(tri), np.full((512, 512, 3), 100, np.uint8), np.full((512, 512, 2), 9, np.uint8), np.full((512, 512, 3), 128, np.uint8), np.full((512, 512), 77, np.uint8), np.full((512, 512), 40000, np.uint16)))
    m = {"corners": n, "triangles": len(tri), "size": 512, "deep": 0.02}
    assert solids.length(m) == len(b)
    return solids.read(m, b)


def check_glb(g):
    magic, version, size = struct.unpack_from("<4sII", g); assert magic == b"glTF" and version == 2 and size == len(g)
    n, kind = struct.unpack_from("<I4s", g, 12); d = json.loads(g[20:20 + n]); assert kind == b"JSON"
    body = g[28 + n:]; assert len(body) == d["buffers"][0]["byteLength"] and all(v["byteOffset"] % 4 == 0 and v["byteOffset"] + v["byteLength"] <= len(body) for v in d["bufferViews"])
    a = d["accessors"][4]; v = d["bufferViews"][a["bufferView"]]; i = np.frombuffer(body, "<u2" if a["componentType"] == 5123 else "<u4", a["count"], v["byteOffset"]); assert i.max() < d["accessors"][0]["count"]
    for p in d["images"]: v = d["bufferViews"][p["bufferView"]]; Image.open(io.BytesIO(body[v["byteOffset"]:v["byteOffset"] + v["byteLength"]])).load()
    return d


def main():
    for order in (("front", "right", "back", "left"), ("front", "right", "left", "back"), ("front", "back", "left", "right")):
        for rows in (1, 2):
            for ground in ((30, 30, 30), (255, 255, 255)):
                r = solids.request({"image": base64.b64encode(sheet(order, ground, rows)).decode(), "seed": 1})
                assert r["sides"] == [k if k in ("front", "back") else "side" for k in order], (order, rows, r["sides"])
                assert all(p.size == (1024, 1024) and p.getpixel((2, 2)) == (0, 0, 0) for p in r["pictures"])
    b = {"image": base64.b64encode(sheet(("front", "right", "back", "left"))).decode()}
    r = solids.request(b | {"sides": ["front", None, "back", "left"], "triangles": 5000}); assert r["sides"] == ["front", "back", "left"]
    head = solids.line(7, r | {"seed": 5}); assert head.startswith(b"make 7 021 1024 12 5 5000 2048\n") and len(head) == 31 + 3 * 1024 * 1024 * 3
    n = "3d-" + "0" * 24
    assert solids.line(8, solids.request({"again": n, "triangles": 3000, "texture": 1024}) | {"short": bytes(268), "resolution": 1024}) == b"again 8 1024 2 3000 1024\n" + bytes(268) and refused({"again": "../x"})
    for bad in ({}, {"image": "???"}, b | {"triangles": 3}, b | {"triangles": True}, b | {"texture": 1000}, b | {"resolution": 700}, b | {"sides": ["front"]}, b | {"sides": ["front", "front", None, None]}, b | {"sides": [None, "back", "left", "right"]}, b | {"views": 3}): assert refused(bad), bad
    # A picture for each side, each with its own size and distance: afterwards all are equally high.
    def alone(k, scale, ground=(30, 30, 30)):
        im = Image.open(io.BytesIO(sheet((k,) * 4, ground))).crop((0, 0, 340, 680)); wide = Image.new("RGB", (500, 760), ground); wide.paste(im, (80, 40)); f = io.BytesIO(); wide.resize((int(500 * scale), int(760 * scale))).save(f, "PNG"); return base64.b64encode(f.getvalue()).decode()
    four = [alone("front", 1), alone("right", 2, (240, 240, 240)), alone("back", 0.7), alone("left", 1.3)]
    r = solids.request({"images": four}); assert r["sides"] == ["front", "side", "back", "side"] and len(r["pictures"]) == 4
    high = [int(np.ptp(np.flatnonzero((np.asarray(p).max(2) > 12).any(1)))) for p in r["pictures"]]; assert max(high) - min(high) < 12 and abs(high[0] - 1024 / 1.1) < 12, high
    r = solids.request({"images": [four[0], four[2]], "sides": ["front", "back"]}); assert r["sides"] == ["front", "back"] and solids.line(1, r | {"seed": 5}).startswith(b"make 1 02 ")
    assert solids.request({"images": four[:3]})["sides"] == ["front", "side", "back"] and solids.request({"images": four[:1]})["sides"] == ["front"]
    assert refused({"images": []}) and refused({"images": four + four[:1]}) and refused({"images": four, "image": four[0]}) and refused({"images": four[:2], "sides": ["back", "left"]}) and refused({"images": "x"}) and refused({"images": [four[0], 3]})
    noise = io.BytesIO(); Image.fromarray(np.random.default_rng(1).integers(0, 255, (300, 300, 3), np.uint8)).save(noise, "PNG"); assert refused({"image": base64.b64encode(noise.getvalue()).decode()})
    # With a model that finds objects (here one that knows the figure's colours), any background will do.
    rng, calls = np.random.default_rng(2), []
    def find(pictures):
        calls.append([im.size for im in pictures]); return [cutouts.hard((np.abs(np.asarray(im.convert("RGB")).astype(int) - 90).max(2) > 45).astype(np.uint8) * 255, im.size) for im in pictures]
    def broken(pictures): raise sheets.Failed("out of memory")
    plain = Image.open(io.BytesIO(sheet(("front", "right", "back", "left"), (0, 0, 0)))).convert("RGB"); a = np.asarray(plain); wild = np.where((a.max(2) > 12)[..., None], np.where(np.abs(a.astype(int) - 90).max(2, keepdims=True) > 45, a, 200), rng.integers(46, 135, a.shape)).astype(np.uint8); f = io.BytesIO(); Image.fromarray(wild).save(f, "PNG"); w = {"image": base64.b64encode(f.getvalue()).decode(), "seed": 1}
    r = solids.seen(w, find); assert r["sides"] == ["front", "side", "back", "side"] and len(calls) == 2 and len(calls[1]) == 4, (r["sides"], calls)  # all together, then each from close up
    parts = [(p.getpixel((2, 2)), round(float((np.asarray(p).max(2) > 12).mean()), 3)) for p in r["pictures"]]; assert all(c == (0, 0, 0) and 0.05 < n < 0.4 for c, n in parts), parts
    assert refused(w) and solids.request(w, later=True).get("pictures") is None  # without it, this background is refused
    assert solids.seen(b, broken)["sides"] == ["front", "side", "back", "side"] and solids.seen(b | {"sides": ["front", None, "back", None]}, lambda v: [np.ones((im.height, im.width), np.float32) for im in v])["sides"] == ["front", "back"]  # it fails, or sees another number of sides: the plain background's rule
    try: solids.request({"image": base64.b64encode(b"no picture").decode()}, later=True); raise AssertionError("not a picture")
    except solids.BadRequest: pass
    m = np.zeros((1024, 1024), np.uint8); m[256:768, 256:768] = 255; h = cutouts.hard(m, (512, 512)); assert set(np.unique(h)) == {0, 1} and h.sum() == 254 ** 2 and cutouts.hard(m * 0 + 255, (64, 32)).all()  # hard, and one pixel less all around, but not at the picture's edge
    assert not cutouts.ready(None) and not cutouts.ready("C:/nowhere/x.safetensors")
    s = cube(); d = check_glb(solids.glb(s)); assert d["accessors"][0]["max"] == [.5, .5, .5]
    t = solids.stl(s, 50); assert len(t) == 84 + 12 * 50; v = np.frombuffer(t, np.dtype([("n", "<f4", 3), ("t", "<f4", (3, 3)), ("x", "<u2")]), 12, 84)["t"]
    assert v[..., 2].min() == 0 and abs(v[..., 2].max() - 50) < 1e-3 and abs(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6 - 125000) < 1
    import zipfile; z = zipfile.ZipFile(io.BytesIO(solids.obj(s))); assert len(z.namelist()) == 8 and z.read("model.obj").count(b"\nf ") == 12
    o = solids.open_glb(solids.glb(s)); assert (o["at"] == s["at"]).all() and (o["tri"] == s["tri"]).all() and abs(int(o["metal_rough"][9, 9, 0]) - 9) < 3
    a, b = (np.asarray(Image.open(io.BytesIO(solids.export(solids.glb(s), k)))) for k in ("normal", "normal_dx")); assert (a[..., 1] == 255 - b[..., 1]).all() and (a[..., 0] == b[..., 0]).all()
    g = solids.glb(s); h = Image.open(io.BytesIO(solids.export(g, "height"))); assert h.info["Comment"] == "scale=0.04000 midlevel=0.5" and (np.asarray(h) == 40000).all() and h.mode.startswith("I")
    w = solids.export(g, "glb"); d = check_glb(w); assert len(w) < len(g) and "extras" not in d["asset"] and d["materials"][0]["occlusionTexture"] == {"index": 1} and solids.plain(w) == w and solids.complete(g) and not solids.complete(w)
    assert abs(int(np.asarray(Image.open(io.BytesIO(solids.export(g, "occlusion"))))[5, 5]) - 77) < 3
    with tempfile.TemporaryDirectory() as d:
        h = solids.Shelf(d); h.put(n, {"id": n, "t": 1}, b"short", b"one", 1000, 512); h.put(n, None, None, b"three", 500, 512); h.ROOM = 6
        assert h.list()[0]["models"] == [(500, 512), (1000, 512)] and h.get(n, 1000) == (b"one", 1000, 512) and h.get(n, 7) is None and h.get("../" + n) is None
        h.put(n, None, None, b"four", 700, 512); assert h.models(n) == [(700, 512)] and h.short(n) == b"short"; h.delete(n); assert not h.list()
    print("all fine")


def engine(files, picture, out):
    p = subprocess.Popen([str(pathlib.Path(__file__).parents[1] / "bin/pixal.exe"), "--serve", *sum(([a, b] for a, b in zip(("--model", "--eyes", "--shape", "--colour"), files)), [])], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    def ask(b, i, stop_at=None):
        t, last = time.time(), None
        p.stdin.write(solids.line(i, b)); p.stdin.flush()
        while m := json.loads(p.stdout.readline() or b'{"ev":"gone"}'):
            if m["ev"] == "step":
                if m["stage"] != last: print(f"  {time.time() - t:6.1f} s  {m['at']:3d} %  {m['stage']}", flush=True); last = m["stage"]
                if stop_at == last: p.stdin.write(b"stop %d\n" % i); p.stdin.flush(); stop_at = None
            elif m["ev"] == "solid": print(f"  {time.time() - t:6.1f} s", m, flush=True); return solids.read(m, p.stdout.read(solids.length(m)))
            elif m["ev"] != "ready": print(f"  {time.time() - t:6.1f} s", m, flush=True); return None
    r = solids.request({"image": base64.b64encode(pathlib.Path(picture).read_bytes()).decode(), "seed": 1, "triangles": 100_000})
    print(r["sides"])
    assert ask(r, 1, "rough shape") is None
    for i, (k, b) in enumerate((("100k", r), ("5k", r | {"again": True, "triangles": 5000, "size": 1024}))):
        s = ask(b | ({"short": short} if i else {}), i + 2); short = s["short"] or short if i else s["short"]; t = time.time(); g = solids.glb(s); check_glb(g); pathlib.Path(f"{out}-{k}.glb").write_bytes(g); print(f"  {k}: {len(g) / 1e6:.1f} MB written in {time.time() - t:.1f} s")
    p.stdin.write(b"quit\n"); p.stdin.flush(); print("ended with", p.wait(20))


if __name__ == "__main__": engine(sys.argv[2:6], *sys.argv[6:8]) if sys.argv[1:2] == ["--engine"] else main()
