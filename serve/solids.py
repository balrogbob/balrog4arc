"""3D models made by Pixal3D from pictures: what a request may ask for, and the files that come out (.glb, .stl, .obj). The engine is bin/pixal.exe, run by server.py's Sculptor.
sheets.py cuts the pictures; mesh_pixal.hpp says what the engine's bytes mean."""
import base64, hashlib, io, json, os, pathlib, random, re, shutil, struct, threading, time, zipfile
import numpy as np
from PIL import Image, PngImagePlugin
import mesh_clean, sheets

RESOLUTIONS = (512, 1024, 1280, 1536)
TRIANGLES = (500, 2_000_000)
SIZES = (512, 1024, 2048, 4096)
# What a model can be had as. The first three are whole models, the others its pictures one by one.
FORMATS = {"glb": ("model/gltf-binary", "glb"), "stl": ("model/stl", "stl"), "obj": ("application/zip", "zip"), "color": ("image/png", "png"), "normal": ("image/png", "png"), "normal_dx": ("image/png", "png"), "roughness": ("image/png", "png"), "metallic": ("image/png", "png"), "occlusion": ("image/png", "png"), "height": ("image/png", "png")}
SIDES = {"front": "0", "left": "1", "back": "2", "right": "3", "side": "s"}  # left: the side picture in which the object faces left
VERTEX = (("at", "<f4", 3), ("normal", "<f4", 3), ("tangent", "<f4", 4), ("uv", "<f4", 2))


NUMBER = re.compile(r"3d-[0-9a-f]{24}")
PLACE = 134  # bytes for each place of an object in short


class BadRequest(Exception): pass


def number(b, key, lo, hi, default):
    v = b.get(key)
    if v is None: return default
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or not lo <= v <= hi or v != int(v): raise BadRequest(f"{key} must be a whole number from {lo:,} to {hi:,}")
    return int(v)


def picture(v):
    """The bytes of a picture given as a data URL or plain base64."""
    if not isinstance(v, str) or len(v) > 90_000_000: raise BadRequest("image must be a picture as a data URL or base64, up to 64 MB")
    try: return base64.b64decode(v.split(",", 1)[1] if v.startswith("data:") else v, validate=True)
    except (ValueError, IndexError): raise BadRequest("image is not valid base64")


def back(pictures):
    """Of four pictures with the front first, the one that shows the back: its outline is the front's, mirrored. The other two then are each other's."""
    m = [np.asarray(p.resize((128, 128), Image.BOX)).max(2) > 12 for p in pictures]
    like = lambda a, b: (m[a] & m[b][:, ::-1]).sum() / max(1, (m[a] | m[b][:, ::-1]).sum())
    return max((2, 1, 3), key=lambda k: like(0, k) + like(*[i for i in (1, 2, 3) if i != k]) + (0.02 if k == 2 else 0))  # in doubt the usual order: front, side, back, side


def separate(files, find=None):
    """(pictures, sides) of two to four files, one for each side, the front first. The sides are a guess that the request can correct."""
    try: v = sheets.apart(files, find)
    except sheets.BadSheet as x: raise BadRequest(str(x))
    k = back(v) if len(v) == 4 else len(v) - 1
    return v, ["front" if i == 0 else "back" if i == k else "side" for i in range(len(v))]


def pictured(b, find=None):
    """(pictures, sides) of a request: a sheet or a single picture in "image", or in "images" a picture for each side. find: what finds the object in them (cutouts.py), if it is there."""
    if b.get("images") is not None:
        if b.get("image") is not None: raise BadRequest("give image or images, not both")
        if not isinstance(b["images"], list) or not 1 <= len(b["images"]) <= 4: raise BadRequest("images must be a list of one to four pictures, one for each side")
        files = [picture(v) for v in b["images"]]
        return separate(files, find) if len(files) > 1 else cut(files[0], 1, find)
    views = b.get("views") or "auto"
    if views not in ("auto", 1, 4, "1", "4"): raise BadRequest("views can be auto, 1 or 4")
    return cut(picture(b.get("image")), 0 if views == "auto" else int(views), find)


def cut(data, count=0, find=None):
    """(pictures, sides) of a sheet or a single picture."""
    try: v = sheets.views(data, count, find)
    except sheets.BadSheet as x: raise BadRequest(str(x))
    if len(v) != 4: return v[:1], ["front"]
    k = back(v)
    return v, ["front" if i == 0 else "back" if i == k else "side" for i in range(4)]


def request(b, later=False):
    """Checks a request and cuts its picture. later: only looks whether there are pictures; seen() then cuts them."""
    out = {"triangles": number(b, "triangles", *TRIANGLES, 100_000), "size": number(b, "texture", SIZES[0], SIZES[-1], 2048)}
    if out["size"] not in SIZES: raise BadRequest("texture can be " + ", ".join(map(str, SIZES)))
    if b.get("again") is not None:
        if not isinstance(b["again"], str) or not NUMBER.fullmatch(b["again"]): raise BadRequest("again must be the id of a 3D model made before")
        return out | {"again": b["again"]}
    if (r := number(b, "resolution", RESOLUTIONS[0], RESOLUTIONS[-1], 1024)) not in RESOLUTIONS: raise BadRequest("resolution can be " + ", ".join(map(str, RESOLUTIONS)))
    out |= {"again": None, "resolution": r, "steps": number(b, "steps", 1, 50, 12), "seed": number(b, "seed", 0, (1 << 32) - 1, random.randrange(1 << 32))}
    if not later: return out | seen(b)
    for v in b["images"] if isinstance(b.get("images"), list) else [b.get("image")]:
        try: Image.open(io.BytesIO(picture(v))).verify()
        except BadRequest: raise
        except Exception: raise BadRequest("this is not a picture that can be read")
    return out


def seen(b, find=None):
    """The part of a request that needs its pictures cut."""
    given = b.get("sides")
    pictures, sides = pictured(b, find)
    if find and isinstance(given, list) and len(given) != len(pictures): pictures, sides = pictured(b)  # the sides were named for what the other way of cutting found
    if given is not None:
        if not isinstance(given, list) or len(given) != len(pictures) or any(s is not None and s not in SIDES for s in given): raise BadRequest(f"sides must name what each of the {len(pictures)} pictures shows: front, left, right, back, side or null to leave it out")
        sides = given
    use = [(p, s) for p, s in zip(pictures, sides) if s]
    names = [s for _, s in use]
    if names.count("front") != 1 or any(names.count(s) > 1 for s in ("left", "right", "back")) or names.count("side") > 2 or ("side" in names and {"left", "right"} & set(names)): raise BadRequest("exactly one picture must show the front, and no two the same side")
    return {"pictures": [p for p, _ in use], "sides": names}


def line(i, r):
    """The request as pixal.exe reads it."""
    if r["again"]: return b"again %d %d %d %d %d\n" % (i, r["resolution"], len(r["short"]) // PLACE, r["triangles"], r["size"]) + r["short"]
    return b"make %d %s %d %d %d %d %d\n" % (i, "".join(SIDES[s] for s in r["sides"]).encode(), r["resolution"], r["steps"], r["seed"], r["triangles"], r["size"]) + b"".join(p.tobytes() for p in r["pictures"])


def length(m):
    """How many bytes follow the engine's line."""
    return m["corners"] * 48 + m["triangles"] * 12 + m["size"] ** 2 * 11 + m.get("short", 0)


def read(m, data):
    """{name: array} of the engine's bytes."""
    out, at = {}, 0
    for k, kind, n in (*VERTEX, ("tri", "<u4", 3)):
        rows = m["triangles"] if k == "tri" else m["corners"]
        out[k] = np.frombuffer(data, kind, rows * n, at).reshape(rows, n)
        at += rows * n * 4
    for k, n in (("colour", 3), ("metal_rough", 2), ("relief", 3)):
        out[k] = np.frombuffer(data, np.uint8, m["size"] ** 2 * n, at).reshape(m["size"], m["size"], n)
        at += m["size"] ** 2 * n
    out["shade"] = np.frombuffer(data, np.uint8, m["size"] ** 2, at).reshape(m["size"], m["size"])
    at += m["size"] ** 2
    out["height"] = np.frombuffer(data, "<u2", m["size"] ** 2, at).reshape(m["size"], m["size"])
    at += m["size"] ** 2 * 2
    out["deep"] = float(m["deep"])
    out["short"] = data[at:at + m.get("short", 0)]
    return out


def jpeg(a, quality=93):
    f = io.BytesIO()
    Image.fromarray(a).save(f, "JPEG", quality=quality, subsampling=0)
    return f.getvalue()


def surface(s):
    """The pictures as glTF wants them: colour, then occlusion in red, roughness in green and metal in blue, then the relief."""
    mr = np.dstack([s["shade"], s["metal_rough"][..., 1], s["metal_rough"][..., 0]])
    return jpeg(s["colour"]), jpeg(mr, 90), jpeg(s["relief"], 95)


def pack(doc, body):
    j = json.dumps(doc, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    return struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(body)) + struct.pack("<I4s", len(j), b"JSON") + j + struct.pack("<I4s", len(body), b"BIN\0") + body


def unpack(b):
    n = struct.unpack_from("<I", b, 12)[0]
    return json.loads(bytes(b[20:20 + n])), memoryview(b)[28 + n:]


def glb(s, name="model"):
    """A glTF 2.0 file with everything in it. y is up, the front looks along +z. The height map, which glTF has no place for, comes last; plain() takes it out for those who only want the model."""
    chunks, views = [], []
    def add(b, target=None):
        views.append({"buffer": 0, "byteOffset": sum(map(len, chunks)), "byteLength": len(b)} | ({"target": target} if target else {}))
        chunks.append(b + b"\0" * (-len(b) % 4))
        return len(views) - 1
    n, names = len(s["at"]), ("POSITION", "NORMAL", "TANGENT", "TEXCOORD_0")
    parts = [{"bufferView": add(s[k].tobytes(), 34962), "componentType": 5126, "count": n, "type": f"VEC{w}"} for k, _, w in VERTEX]
    parts[0] |= {"min": s["at"].min(0).tolist(), "max": s["at"].max(0).tolist()}
    small = n < 65535
    parts.append({"bufferView": add(s["tri"].astype("<u2" if small else "<u4").tobytes(), 34963), "componentType": 5123 if small else 5125, "count": s["tri"].size, "type": "SCALAR"})
    pictures = [{"bufferView": add(p), "mimeType": "image/jpeg"} for p in surface(s)]
    doc = {"asset": {"version": "2.0", "generator": "balrog4arc"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": name}],
           "meshes": [{"name": name, "primitives": [{"attributes": {k: i for i, k in enumerate(names)}, "indices": 4, "material": 0}]}],
           "materials": [{"name": name, "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 1}}, "normalTexture": {"index": 2}, "occlusionTexture": {"index": 1}}],
           "textures": [{"source": i, "sampler": 0} for i in range(3)], "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}], "images": pictures,
           "accessors": parts, "bufferViews": views, "buffers": [{"byteLength": sum(map(len, chunks))}]}
    doc["asset"]["extras"] = {"height": add(heights(s["height"], s["deep"])), "deep": s["deep"]}
    body = b"".join(chunks)
    doc["buffers"] = [{"byteLength": len(body)}]
    return pack(doc, body)


def heights(a, deep):
    """The height map as a 16-bit picture that carries its own scale: height above the triangles = (value - 0.5) x scale, in the .glb's units."""
    f, note = io.BytesIO(), PngImagePlugin.PngInfo()
    note.add_text("Comment", f"scale={2 * deep:.5f} midlevel=0.5")
    Image.fromarray(a).save(f, "PNG", compress_level=3, pnginfo=note)
    return f.getvalue()


def plain(b):
    """What glb() wrote, without the height map."""
    doc, body = unpack(b)
    i = doc["asset"].pop("extras", {}).get("height")
    if i is None: return b
    v = doc["bufferViews"].pop(i)
    doc["buffers"][0]["byteLength"] = v["byteOffset"]
    return pack(doc, bytes(body[:v["byteOffset"]]))


def complete(b):
    """Whether it has the height and occlusion maps, which models from earlier versions lack."""
    return b[:4] != b"glTF" or "extras" in unpack(b)[0]["asset"]


def stl(s, height=100.0):
    """For 3D printing: only the shape, `height` millimetres high, standing on z = 0."""
    p = s["at"][:, [0, 2, 1]] * np.float32([1, -1, 1])
    p = (p - np.float32([0, 0, p[:, 2].min()])) * np.float32(height / max(1e-6, float(np.ptp(p[:, 2]))))
    t = p[s["tri"]]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    out = np.zeros(len(t), np.dtype([("n", "<f4", 3), ("t", "<f4", (3, 3)), ("x", "<u2")]))
    out["n"], out["t"] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20), t
    return b"balrog4arc".ljust(80, b"\0") + struct.pack("<I", len(t)) + out.tobytes()


def obj(s, name="model"):
    """A .zip with an .obj file, its material and its pictures, for programs without glTF."""
    rows = lambda k, a, f: "".join([k + f % tuple(r) for r in a.tolist()])
    t = s["tri"].astype(np.int64) + 1
    text = f"mtllib {name}.mtl\nusemtl {name}\n" + rows("v ", s["at"], "%.6f %.6f %.6f\n") + rows("vt ", s["uv"] * np.float32([1, -1]) + np.float32([0, 1]), "%.6f %.6f\n") + rows("vn ", s["normal"], "%.4f %.4f %.4f\n") + rows("f ", np.repeat(t, 3, 1), "%d/%d/%d %d/%d/%d %d/%d/%d\n")
    f = io.BytesIO()
    grey = lambda k: jpeg(s["metal_rough"][..., k], 90)
    with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.writestr(f"{name}.obj", text)
        z.writestr(f"{name}.mtl", f"newmtl {name}\nKd 1 1 1\nmap_Kd {name}_color.jpg\nmap_Pr {name}_roughness.jpg\nmap_Pm {name}_metallic.jpg\nnorm {name}_normal.jpg\nmap_Ka {name}_occlusion.jpg\ndisp -mm {-s['deep']:.5f} {2 * s['deep']:.5f} {name}_height.png\n")
        for k, v in (("color", jpeg(s["colour"])), ("roughness", grey(1)), ("metallic", grey(0)), ("normal", jpeg(s["relief"], 95)), ("occlusion", jpeg(s["shade"], 90))): z.writestr(f"{name}_{k}.jpg", v, zipfile.ZIP_STORED)
        z.writestr(f"{name}_height.png", s.get("height_png") or heights(s["height"], s["deep"]), zipfile.ZIP_STORED)
    return f.getvalue()


def open_glb(b):
    """The arrays and pictures of a file that glb() wrote."""
    d, body = unpack(b)
    raw = lambda i: body[(v := d["bufferViews"][i])["byteOffset"]:v["byteOffset"] + v["byteLength"]]
    out = {k: np.frombuffer(raw(i), kind).reshape(-1, w) for i, (k, kind, w) in enumerate(VERTEX)}
    out["tri"] = np.frombuffer(raw(4), "<u2" if d["accessors"][4]["componentType"] == 5123 else "<u4").reshape(-1, 3)
    load = lambda i: np.asarray(Image.open(io.BytesIO(raw(d["images"][i]["bufferView"]))).convert("RGB"))
    mr = load(1)
    return out | {"colour": load(0), "metal_rough": np.stack([mr[..., 2], mr[..., 1]], -1), "relief": load(2), "shade": mr[..., 0], "height_png": bytes(raw(d["asset"]["extras"]["height"])), "deep": d["asset"]["extras"]["deep"]}


def png(a):
    f = io.BytesIO()
    Image.fromarray(a).save(f, "PNG", compress_level=3)
    return f.getvalue()


def export(b, kind, height=100.0, name="model"):
    """A .glb file as something else. normal: the relief as OpenGL has it (green points up); normal_dx: as DirectX has it."""
    if kind == "glb": return plain(b)
    s = open_glb(b)
    if kind == "stl": return stl(s, height)
    if kind == "obj": return obj(s, name)
    if kind == "color": return png(s["colour"])
    if kind == "normal": return png(s["relief"])
    if kind == "normal_dx": return png(np.dstack([s["relief"][..., 0], 255 - s["relief"][..., 1], s["relief"][..., 2]]))
    if kind == "occlusion": return png(s["shade"])
    if kind == "height": return s["height_png"]
    return png(s["metal_rough"][..., 1 if kind == "roughness" else 0])


class Shelf:
    """The 3D models made so far, a folder for each: what it is (about.json), the object in short (short.bin, about 1 MB), from which models with any number of triangles can be made again,
    and the models themselves (100000-2048.glb). When they take more than ROOM, the oldest models go, but the short forms stay."""
    ROOM, SPARE = 3 << 30, 1 << 30

    def __init__(self, folder): self.folder, self.lock = pathlib.Path(folder), threading.RLock()

    def about(self, number):
        try: return json.loads((self.folder / number / "about.json").read_text("utf8")) if NUMBER.fullmatch(number) else None
        except (OSError, ValueError): return None

    def models(self, number):
        """[(triangles, size)] of the finished ones, as they were asked for."""
        return sorted((int(m[1]), int(m[2])) for p in (self.folder / number).glob("*.glb") if (m := re.fullmatch(r"(\d+)-(\d+)", p.stem)))

    def short(self, number):
        try: return (self.folder / number / "short.bin").read_bytes()
        except OSError: return None

    def front(self, number):
        """The picture that the front was made from, small."""
        try: return (self.folder / number / "front.jpg").read_bytes() if NUMBER.fullmatch(number) else None
        except OSError: return None

    def write(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(path.parent).free < len(data) + self.SPARE: raise OSError("the drive with the 3D models is nearly full")
        part = path.with_suffix(".part")
        part.write_bytes(data)
        os.replace(part, path)

    def put(self, number, about=None, short=None, model=None, triangles=0, size=0, front=None):
        with self.lock:
            here = self.folder / number
            if model is not None: self.write(here / f"{triangles}-{size}.glb", model)
            if short is not None: self.write(here / "short.bin", short)
            if front is not None: self.write(here / "front.jpg", front)
            if about is not None: self.write(here / "about.json", json.dumps(about, ensure_ascii=False, indent=1).encode())
            files = sorted(((p.stat().st_mtime, p.stat().st_size, p) for p in self.folder.glob("3d-*/*.glb")), key=lambda f: f[0])
            much = sum(f[1] for f in files)
            for _, n, p in files[:-1]:
                if much <= self.ROOM: break
                p.unlink(missing_ok=True)
                much -= n

    def get(self, number, triangles=0, size=0):
        """(bytes, triangles, size) of a finished model. Without numbers, the newest."""
        if not NUMBER.fullmatch(number): return None
        found = [p for p in (self.folder / number).glob("*.glb") if (not triangles or p.stem.split("-")[0] == str(triangles)) and (not size or p.stem.split("-")[1] == str(size))]
        try:
            p = max(found, key=lambda p: p.stat().st_mtime)
            b = p.read_bytes()
            return (b, *map(int, p.stem.split("-"))) if complete(b) else None  # an older one is made again
        except (ValueError, OSError): return None

    def list(self):
        """The newest first."""
        out = []
        for p in self.folder.glob("3d-*/about.json") if self.folder.is_dir() else ():
            if a := self.about(p.parent.name): out.append(a | {"models": self.models(p.parent.name)})
        return sorted(out, key=lambda a: -a.get("t", 0))

    def tidy(self, number, triangles, size, close, specks):
        """Repairs a finished model (mesh_clean.py). The result is a model of its own, so that the first one stays. Returns (its number, whether it differs, what was done), or None if the model is not there with these numbers."""
        got, about = self.get(number, triangles, size), self.about(number)
        if not got or not about: return None
        new, found = mesh_clean.repair(got[0], close, specks); said = mesh_clean.words(found, new)
        if new is None: return number, False, said, *got[1:]
        how = {"close": close, "specks": specks}; other = "3d-" + hashlib.sha256(json.dumps([number, how]).encode()).hexdigest()[:24]  # asked for again, it is the same one
        self.put(other, about | {"id": other, "t": time.time(), "title": re.sub(r" \(repaired\)$", "", about.get("title") or "3D model") + " (repaired)", "from": number, "clean": how}, self.short(number), new, *got[1:], self.front(number))
        return other, True, said, *got[1:]

    def delete(self, number):
        if NUMBER.fullmatch(number):
            with self.lock: shutil.rmtree(self.folder / number, ignore_errors=True)
