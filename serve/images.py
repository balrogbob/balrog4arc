"""Pictures made by MOSS-Image: what a request may ask for, the list of LoRAs, and PNG files. The engine is bin/moss.exe, run by server.py's Painter."""
import json, os, pathlib, random, struct, threading, zlib

SIZES = ((1024, 1024), (1152, 896), (896, 1152), (1216, 832), (832, 1216), (1344, 768), (768, 1344), (512, 512))
FAST = {"steps": 8, "cfg": 1.0, "sampler": "euler"}  # with the 8-step LoRA
FULL = {"steps": 25, "cfg": 2.5, "sampler": "er_sde"}


class BadRequest(Exception): pass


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


class Loras:
    """The LoRA files of a folder that fit MOSS-Image. Requests name them by their path inside it; no other file can be asked for."""

    def __init__(self, folder): self.folder, self.known, self.lock = pathlib.Path(folder) if folder else None, {}, threading.Lock()

    @staticmethod
    def fits(path):
        try:
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                return n < 1 << 26 and any("ffn_up_gate" in k and "lora" in k for k in json.loads(f.read(n)))
        except (OSError, ValueError, struct.error): return False

    def names(self):
        if not self.folder: return []
        with self.lock:
            out = []
            for d, _, files in os.walk(self.folder):
                for n in files:
                    if not n.lower().endswith(".safetensors"): continue
                    p = pathlib.Path(d) / n
                    try: s = p.stat()
                    except OSError: continue
                    key = (str(p), s.st_size, s.st_mtime_ns)
                    if key not in self.known: self.known[key] = self.fits(p)
                    if self.known[key]: out.append(p.relative_to(self.folder).as_posix())
            return sorted(out, key=str.lower)


def number(b, key, default, lo, hi, whole=False):
    v = b.get(key)
    if v is None: return default
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi or (whole and v != int(v)): raise BadRequest(f"{key} must be a {'whole ' if whole else ''}number from {lo} to {hi}")
    return int(v) if whole else float(v)


def request(b, loras, fast):
    """Checks a request and fills in what it leaves out. fast: the LoRA file for 8 steps, or None. Without steps, cfg and sampler, a request gets the fast way if there is one."""
    text, no = b.get("prompt"), b.get("negative_prompt") or ""
    if not isinstance(text, str) or not text.strip() or len(text) > 32000: raise BadRequest("prompt must be a text of up to 32,000 characters")
    if not isinstance(no, str) or len(no) > 32000: raise BadRequest("negative_prompt must be a text of up to 32,000 characters")
    size = b.get("size") or "1024x1024"
    if size == "auto": size = "1024x1024"
    try: w, h = (int(x) for x in str(size).split("x"))
    except ValueError: raise BadRequest("size must be WIDTHxHEIGHT, such as 1024x1024")
    if not all(256 <= x <= 2048 and x % 64 == 0 for x in (w, h)) or w * h > 1088 * 1088: raise BadRequest("both sides must be multiples of 64, at least 256, and together at most about 1.18 megapixels")
    mode = b.get("quality")
    quick = bool(fast) and mode not in ("high", "hd", "full") and b.get("fast") is not False
    base = FAST if quick else FULL
    sampler = b.get("sampler") or base["sampler"]
    if sampler not in ("euler", "er_sde"): raise BadRequest("sampler can be euler or er_sde")
    chosen, there = [], None
    rows = b.get("loras") or []
    if not isinstance(rows, list) or len(rows) > 16: raise BadRequest("loras must be a list of up to 16")
    for r in rows:
        r = {"name": r} if isinstance(r, str) else r
        if not isinstance(r, dict): raise BadRequest("each LoRA needs a name")
        there = there if there is not None else set(loras.names())
        if r.get("name") not in there: raise BadRequest(f"there is no LoRA named {r.get('name')}")
        chosen.append((str(loras.folder / r["name"]), number(r, "strength", 1.0, -4, 4)))
    if quick: chosen.insert(0, (str(fast), 1.0))
    return {"prompt": text, "negative": no, "width": w, "height": h, "steps": number(b, "steps", base["steps"], 1, 100, True), "cfg": number(b, "cfg", base["cfg"], 0, 30), "sampler": sampler,
            "seed": number(b, "seed", random.randrange(1 << 32), 0, (1 << 32) - 1, True), "loras": chosen, "n": number(b, "n", 1, 1, 8, True)}


def line(i, r, seed):
    """The request as moss.exe reads it."""
    a, b = r["prompt"].encode("utf8", "replace"), r["negative"].encode("utf8", "replace")
    out = b"make %d %d %d %d %g %d %d %d %d %d\n" % (i, r["width"], r["height"], r["steps"], r["cfg"], r["sampler"] == "er_sde", seed, len(a), len(b), len(r["loras"])) + a + b
    for path, strength in r["loras"]: out += b"%g %d\n" % (strength, len(path.encode("utf8"))) + path.encode("utf8")
    return out
