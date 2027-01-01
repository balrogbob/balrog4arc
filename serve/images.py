"""Pictures made by MOSS-Image or Anima: what a request may ask for, and PNG files. The engine is bin/moss.exe, run by server.py's Painter."""
import math, os, random, struct, zlib
import edits, pictures

SIZES = ((1024, 1024), (1152, 896), (896, 1152), (1216, 832), (832, 1216), (1344, 768), (768, 1344), (768, 768), (512, 512),
         (1984, 1024), (1024, 1984), (1408, 1408), (1664, 1216), (1216, 1664), (1856, 1088), (1088, 1856))  # two megapixels: only the graphics card, and about three times slower
MOST = {"arc": 1984 * 1024, "xe": 1088 * 1088, "cpu": 1024 * 1024}  # pixels
USUAL = {"arc": "1024x1024", "xe": "512x512", "cpu": "512x512"}  # what a request without a size gets: the slower ones still make a picture in a minute or two
FAST = {"steps": 8, "cfg": 1.0, "sampler": "euler"}  # with the 8-step LoRA
FAST4 = FAST | {"steps": 4}  # with the 4-step LoRA: coherent, but plainer
FULL = {"steps": 25, "cfg": 2.5, "sampler": "er_sde"}
AVOID = "worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts, sepia"  # what Anima is told to avoid if a request says nothing about it
# What each family of image models is used with. edits: whether it can start from a picture; blends: whether two of its models can be mixed
KINDS = {"moss-image": {"full": FULL, "fast": FAST, "fast4": FAST4, "sizes": SIZES, "most": MOST, "usual": USUAL, "avoid": "", "edits": True, "blends": True},
         "anima": {"full": {"steps": 30, "cfg": 4.0, "sampler": "euler"}, "fast": FAST, "fast4": FAST4, "sizes": (*SIZES, (1536, 1536)), "most": {"arc": 1536 * 1536}, "usual": {"arc": "1024x1024"}, "avoid": AVOID, "edits": False, "blends": False}}


class BadRequest(Exception): pass


LARGEST = 87040 * 256  # pixels the upscaler can make at once, counted in blocks of 64 x 64


def larger(w, h, scale):
    """The size of a picture of w x h made `scale` times as large, or as large as the upscaler can."""
    fits = lambda s: math.ceil(max(64, round(w * s)) / 64) * math.ceil(max(64, round(h * s)) / 64) * 4096 <= LARGEST
    if not fits(1): raise BadRequest(f"the picture is too large: the upscaler makes at most {LARGEST / 1e6:.0f} megapixels")
    while not fits(scale): scale = max(1, scale - 0.01)
    return max(64, round(w * scale)), max(64, round(h * scale))


def upscale(b):
    """Checks a request to make a picture larger: image, a data URL; scale, 1 to 8 (1: the same size, only cleaner); seed."""
    try: im = edits.read(b.get("image"), "image")
    except pictures.BadImage as x: raise BadRequest(str(x))
    if min(im.size) < 16 or max(im.size) > 16384: raise BadRequest("the picture's sides must be from 16 to 16384 pixels")
    w, h = larger(*im.size, number(b, "scale", 4.0, 1, 8))
    return {"picture": (im.tobytes(), *im.size), "width": w, "height": h, "steps": 1, "seed": number(b, "seed", 0, 0, (1 << 32) - 1, True), "ignored": [], "n": 1}


def enlarge_line(i, picture, size, seed, files):
    """The same as moss.exe reads it. picture: (bytes, width, height). files: SeedVR2 and its VAE."""
    rgb, w, h = picture
    m, v = (str(f).encode("utf8") for f in files)
    return b"enlarge %d %d %d %d %d %d %d %d\n" % (i, w, h, *size, seed, len(m), len(v)) + m + v + rgb


def png(rgb, w, h):
    """An RGB picture as a PNG file. Rows are stored as the difference from the row above, which suits photographs well enough."""
    row, out, last = w * 3, bytearray(), bytes(w * 3)
    try:
        import numpy as np
        a = np.frombuffer(rgb, np.uint8).reshape(h, row)
        d = np.empty((h, row + 1), np.uint8)
        d[:, 0], d[0, 1:], d[1:, 1:] = 2, a[0], a[1:] - a[:-1]
        out = d.tobytes()
    except ImportError:
        for y in range(h): out += b"\0" + rgb[y * row:(y + 1) * row]
    part = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + part(b"IDAT", zlib.compress(bytes(out), 4)) + part(b"IEND", b"")


def number(b, key, default, lo, hi, whole=False):
    v = b.get(key)
    if v is None: return default
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi or (whole and v != int(v)): raise BadRequest(f"{key} must be a {'whole ' if whole else ''}number from {lo} to {hi}")
    return int(v) if whole else float(v)


def request(b, shelves, fast, fast4=None, device="arc", masks=None, family="moss-image"):
    """Checks a request and fills in what it leaves out. shelves: the models, VAEs and LoRAs there are, by the names "model", "image_vae" and "loras" (image_files.Shelf).
    fast, fast4: the LoRA files for 8 and 4 steps, or None. "fast": true or 8, 4, or false. Without that, steps, cfg and sampler, a request gets 8 steps if it can.
    image: a data URL of a picture to start from; strength: how much of it is made anew, 0.05 to 1; mask (white: may change) or areas: only there. masks: AnyPaint's LoRA or None, used with every mask unless "anypaint" is false.
    enhance: a number from 1 to 8 (true: 4): SeedVR2 then makes the finished picture that many times as large.
    checkpoint2: the name of a second image model to blend into the first; checkpoint2_share: how much of the result it is, 0 to 1 (0.5 without it). ComfyUI's ModelMergeSimple counts the other way: its ratio is the share of the first.
    "ignored": the LoRAs that were left out because "fast" is the way to use them."""
    kind, text, no = KINDS[family], b.get("prompt"), b.get("negative_prompt")
    if no is None: no = kind["avoid"]
    most = kind["most"][device]
    if not isinstance(text, str) or not text.strip() or len(text) > 32000: raise BadRequest("prompt must be a text of up to 32,000 characters")
    if not isinstance(no, str) or len(no) > 32000: raise BadRequest("negative_prompt must be a text of up to 32,000 characters")
    image, size = b.get("image"), b.get("size") or "auto"
    if not kind["edits"] and any(b.get(k) is not None for k in ("image", "mask", "areas", "strength")): raise BadRequest("Anima cannot start from a picture yet: choose MOSS-Image for that")
    if not kind["blends"] and b.get("checkpoint2"): raise BadRequest("two Anima models cannot be blended yet")
    if image is None and any(b.get(k) is not None for k in ("mask", "areas", "strength")): raise BadRequest("mask, areas and strength need an image to start from")
    if b.get("mask") is not None and b.get("areas") is not None: raise BadRequest("give a mask or areas, not both")
    try: image = None if image is None else edits.read(image, "image")
    except pictures.BadImage as x: raise BadRequest(str(x))
    if size == "auto":
        size = kind["usual"][device]
        if image: size = "%dx%d" % edits.near(*image.size, most, math.prod(int(v) for v in size.split("x")))
    try: w, h = (int(x) for x in str(size).split("x"))
    except ValueError: raise BadRequest("size must be WIDTHxHEIGHT, such as 1024x1024")
    if not all(256 <= x <= 2048 and x % 64 == 0 for x in (w, h)) or w * h > most: raise BadRequest(f"both sides must be multiples of 64, at least 256, and together at most {most / 1e6:.2f} megapixels")
    mode = b.get("quality")
    quick = b.get("fast")
    if quick is None: quick = bool(fast) and mode not in ("high", "hd", "full")
    if quick not in (True, False, 4, 8): raise BadRequest("fast can be true, false, 8 or 4")
    quick = 0 if not quick else 4 if quick == 4 and quick is not True else 8
    if quick and not (fast if quick == 8 else fast4): raise BadRequest(f"the LoRA for {quick} steps is not set up on this server")
    enhance = b.get("enhance") or None
    if enhance: enhance = 4.0 if enhance is True else number(b, "enhance", None, 1, 8)
    base = kind[{0: "full", 4: "fast4", 8: "fast"}[quick]]
    sampler = b.get("sampler") or base["sampler"]
    if sampler not in ("euler", "er_sde"): raise BadRequest("sampler can be euler or er_sde")
    chosen, ignored, own = [], [], {os.path.normcase(os.path.abspath(p)) for p in (fast, fast4, masks) if p}
    there = {k: s.files() for k, s in shelves.items()}
    rows = b.get("loras") or []
    if not isinstance(rows, list) or len(rows) > 16: raise BadRequest("loras must be a list of up to 16")
    for r in rows:
        r = {"name": r} if isinstance(r, str) else r
        if not isinstance(r, dict): raise BadRequest("each LoRA needs a name")
        if not (p := there["loras"].get(str(r.get("name")))): raise BadRequest(f"there is no LoRA named {r.get('name')}")
        k = number(r, "strength", 1.0, -4, 4)
        if os.path.normcase(os.path.abspath(p)) in own: ignored.append(r["name"])
        else: chosen.append((str(p), k))
    if quick: chosen.insert(0, (str(fast if quick == 8 else fast4), 1.0))
    try: edit = image and edits.Edit(image, b.get("mask"), b.get("areas"), w, h)
    except pictures.BadImage as x: raise BadRequest(str(x))
    paint = bool(masks and edit and edit.mask and b.get("anypaint") is not False)
    if paint:
        chosen.append((str(masks), 1.0))
        edit.look()
    files = {}
    for key, part, what in (("checkpoint", "model", "image model"), ("vae", "image_vae", "VAE")):
        name = b.get(key)
        if not there[part]: raise BadRequest(f"there is no {what} in the folder that is set for them")
        if name and name not in there[part]: raise BadRequest(f"there is no {what} named {name}")
        files[part] = str(there[part][name or shelves[part].usual(there[part])])
    second, share = b.get("checkpoint2") or None, round(number(b, "checkpoint2_share", 0.5, 0, 1), 4)
    if second is not None and (not isinstance(second, str) or second not in there["model"]): raise BadRequest(f"there is no image model named {second}")
    if second is None and b.get("checkpoint2_share"): raise BadRequest("checkpoint2_share needs checkpoint2, the image model to blend in")
    second = str(there["model"][second]) if second and share else ""
    if second == files["model"]: second = ""  # a model blended with itself is that model
    return {"prompt": text, "negative": no, "width": w, "height": h, "steps": number(b, "steps", base["steps"], 1, 100, True), "cfg": number(b, "cfg", base["cfg"], 0, 30), "sampler": sampler,
            "seed": number(b, "seed", random.randrange(1 << 32), 0, (1 << 32) - 1, True), "edit": edit, "strength": number(b, "strength", 1.0 if edit and edit.mask else 0.7, 0.05, 1), "loras": chosen, "ignored": ignored, "enhance": enhance, **files, "second": second, "share": share if second else 0, "n": number(b, "n", 1, 1, 8, True)}


def line(i, r, seed):
    """The request as moss.exe reads it."""
    a, b, m, v, m2 = (r[k].encode("utf8", "replace") for k in ("prompt", "negative", "model", "image_vae", "second"))
    out = b"make %d %d %d %d %g %d %d %d %d %d %d %d %g %d %d %d %d%s\n" % (i, r["width"], r["height"], r["steps"], r["cfg"], r["sampler"] == "er_sde", seed, len(a), len(b), len(r["loras"]), len(m), len(v), r["strength"], bool(r["edit"]), bool(r["edit"] and r["edit"].mask), *(r["edit"].small_size if r["edit"] else (0, 0)), b" %d %g" % (len(m2), r["share"]) if m2 else b"") + a + b + m + v + m2
    for path, strength in r["loras"]: out += b"%g %d\n" % (strength, len(path.encode("utf8"))) + path.encode("utf8")
    return out + r["edit"].source + r["edit"].mask + r["edit"].small if r["edit"] else out
