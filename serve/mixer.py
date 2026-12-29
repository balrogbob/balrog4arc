"""The Utilities tab's work: several LoRAs as one, several image models as one, and LoRAs worked into an image model. The result is a new .safetensors file.

Written for balrog4arc after the usual definitions: a LoRA changes a matrix W to W + strength * alpha / rank * up * down. Matrices are read one at a time, so neither
the inputs nor the result are ever whole in memory. The int8 image models made for ComfyUI hold their rows rotated ("convrot"): rows of two such files can be added
as they are, a LoRA's change must be rotated first."""
import concurrent.futures, contextlib, ctypes, json, mmap, os, pathlib, re, struct, threading, time
import numpy as np

SPARE = 2 << 30  # bytes that stay free on the drive
PLACES = ("base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer.", "model.")
KINDS = {"loras": "LoRAs into one LoRA", "models": "Image models into one", "bake": "LoRAs into an image model"}
MOST = {"loras": 16, "models": 8, "bake": 16}  # files that go into one
REACH = 4.0  # the largest strength of a LoRA, either way


class MixError(Exception):
    """In words for the page."""


class Stopped(Exception): pass


class File:
    """A .safetensors file that is read piece by piece."""

    def __init__(self, path):
        self.path = pathlib.Path(path)
        try:
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                if not 2 <= n < 1 << 26: raise ValueError
                self.tensors = json.loads(f.read(n)); self.start = 8 + n
                self.map = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self.meta = self.tensors.pop("__metadata__", None) or {}
            for t in self.tensors.values():
                if self.start + t["data_offsets"][1] > len(self.map): raise MixError(f"{self.path.name} is cut off: it ends before its last weights")
        except OSError as x: raise MixError(f"{self.path.name} cannot be read: {x.strerror or x}")
        except (ValueError, KeyError, TypeError, AttributeError, struct.error): raise MixError(f"{self.path.name} is not a .safetensors file")

    def close(self): self.map.close()
    def shape(self, k): return tuple(self.tensors[k]["shape"])
    def type(self, k): return self.tensors[k]["dtype"]

    def raw(self, k):
        a, b = self.tensors[k]["data_offsets"]
        return self.map[self.start + a:self.start + b]

    def floats(self, k):
        t, b = self.type(k), self.raw(k)
        if t == "BF16": v = (np.frombuffer(b, np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif t in ("F16", "F32", "F64"): v = np.frombuffer(b, {"F16": np.float16, "F32": np.float32, "F64": np.float64}[t]).astype(np.float32)
        else: raise MixError(f"{k} in {self.path.name} has the type {t}, which cannot be mixed")
        return v.reshape(self.shape(k))


def packed(v, kind):
    """Floats as the bytes of this type."""
    v = np.ascontiguousarray(v, np.float32)
    if kind == "F32": return v.tobytes()
    if kind == "F64": return v.astype(np.float64).tobytes()
    if kind == "F16":
        if v.size and not np.abs(v).max() < 65504: raise MixError("a weight became too large for fp16")
        return v.astype(np.float16).tobytes()
    u = v.view(np.uint32)
    return (((u.astype(np.uint64) + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)).tobytes()  # bf16, rounded to the nearest, a tie to the even one


def turner(size=256):
    """The matrix H by which "convrot" files rotate every `size` columns. It undoes itself."""
    if size not in (4, 16, 64, 256, 1024): raise MixError(f"this file is rotated in groups of {size}, which is not known here")
    step = np.full((4, 4), 0.5, np.float32) - np.eye(4, dtype=np.float32)[::-1]
    h = step
    while len(h) < size: h = np.kron(h, step)
    return h


def write(path, plan, meta, gone, note):
    """plan: [(name, type, shape, function that gives its bytes)]. The file appears under its name only when it is whole."""
    sizes = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I8": 1, "U8": 1, "BOOL": 1, "I16": 2, "U16": 2, "I32": 4, "U32": 4, "I64": 8, "U64": 8, "F8_E4M3": 1, "F8_E5M2": 1}
    head, at = {"__metadata__": meta} if meta else {}, 0
    for name, kind, shape, _ in plan:
        if kind not in sizes: raise MixError(f"{name} has the type {kind}, which is not known here")
        n = int(np.prod(shape, dtype=np.int64)) * sizes[kind]
        head[name] = {"dtype": kind, "shape": list(shape), "data_offsets": [at, at + n]}; at += n
    text = json.dumps(head, ensure_ascii=False, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    part = path.with_name(path.name + ".part")
    part.unlink(missing_ok=True)  # of a run that was cut off: only one file is made at a time
    room(path.parent, at + len(text))
    try:
        with open(part, "xb") as f:
            f.write(struct.pack("<Q", len(text)) + text)
            done = flushed = 0
            for name, _, _, give in plan:
                if gone(): raise Stopped
                b = give(); a, e = head[name]["data_offsets"]
                if len(b) != e - a: raise MixError(f"{name} came out with the wrong size")
                f.write(b); done += len(b)
                if done - flushed > 1 << 28: f.flush(); os.fsync(f.fileno()); flushed = done  # as it goes, so that the progress shown is true on a slow drive too
                note(done / max(at, 1))
            f.flush(); os.fsync(f.fileno())
        if path.exists(): raise MixError(f"there is already a file named {path.name}")
        os.rename(part, path)
    except FileExistsError: raise MixError(f"there is already a file named {path.name}")
    except BaseException:
        try: part.unlink()
        except OSError: pass
        raise
    return at + 8 + len(text)


def room(folder, need):
    import shutil
    free = shutil.disk_usage(folder).free
    if free < need + SPARE: raise MixError(f"the drive has {free / 1e9:.1f} GB free, and this needs {need / 1e9:.1f} GB with {SPARE / 1e9:.0f} GB to spare")


# ---------------------------------------------------------------- LoRAs
def plain(name):
    for p in PLACES:
        if name.startswith(p): return plain(name[len(p):])
    return name


class Lora:
    """parts: {name with every dot an underscore: {"name": with dots if the file has it so, "down": key, "up": key, "scale": alpha / rank}}"""

    def __init__(self, path):
        self.file = f = File(path); self.parts, alpha = {}, {}
        for key in f.tensors:
            m = re.fullmatch(r"(.+?)\.(?:lora_(A|B|down|up)(?:\.default)?\.weight|(alpha)|(dora_scale))", key)
            if not m or m[4]: raise MixError(f"{f.path.name} is a {'DoRA' if m else 'kind of LoRA'} that cannot be mixed here ({key})")
            name = plain(m[1]); dotted = not name.startswith("lora_unet_"); name = name if dotted else name[10:]; k = name.replace(".", "_")
            if m[3]: alpha[k] = float(f.floats(key).reshape(-1)[0]); continue
            if len(f.shape(key)) != 2: raise MixError(f"{f.path.name} changes something other than plain matrices, which cannot be mixed here ({key})")
            p = self.parts.setdefault(k, {"name": None}); p["name"] = name if dotted else p["name"]
            p["down" if m[2] in ("A", "down") else "up"] = key
        for k, p in self.parts.items():
            if "down" not in p or "up" not in p or f.shape(p["up"])[1] != f.shape(p["down"])[0]: raise MixError(f"{f.path.name} is incomplete at {k}")
            r = f.shape(p["down"])[0]; p["scale"] = alpha[k] / r if k in alpha else 1.0
        if not self.parts: raise MixError(f"{f.path.name} is not a LoRA")

    def pair(self, k, strength):
        """(up, down) with the strength in up."""
        p = self.parts[k]
        return self.file.floats(p["up"]) * np.float32(strength * p["scale"]), self.file.floats(p["down"])


def smaller(up, down, rank):
    """The best pair of this rank for up * down, and how much of the change it keeps (of the sum of squares)."""
    qu, ru = np.linalg.qr(up.astype(np.float64)); qd, rd = np.linalg.qr(down.T.astype(np.float64))
    u, s, v = np.linalg.svd(ru @ rd.T); r = min(rank, len(s)); root = np.sqrt(s[:r]); all_ = float((s * s).sum())
    a, b = (qu @ (u[:, :r] * root)), (qd @ (v[:r].T * root)).T
    if r < rank: a, b = np.pad(a, ((0, 0), (0, rank - r))), np.pad(b, ((0, rank - r), (0, 0)))
    return a.astype(np.float32), b.astype(np.float32), float((s[:r] ** 2).sum()), all_


def recipe(kind, files, extra=None):
    """What went into a file, for its header: names and numbers only, no folders."""
    return {"format": "pt", "merge_tool": "balrog4arc", "merge_recipe": json.dumps({"kind": kind, "files": [[pathlib.Path(p).name, round(float(s), 4)] for p, s in files], **(extra or {})}, ensure_ascii=False)}


def loras(files, out, rank=0, gone=lambda: False, note=lambda x: None):
    """files: [(path, strength)]. rank 0: all of them side by side, which is exact but for rounding to bf16; else each matrix is brought down to this rank."""
    opened, ahead, line = [], {}, []
    try:
        for p, s in files: opened.append((Lora(p), s))
        names, kept, whole = {}, [0.0], [0.0]
        for l, _ in opened:
            for k, p in l.parts.items(): names[k] = names.get(k) or p["name"]
        plan = []
        for k, name in names.items():
            have = [(l, s) for l, s in opened if k in l.parts]; sizes = {(l.file.shape(l.parts[k]["up"])[0], l.file.shape(l.parts[k]["down"])[1]) for l, _ in have}
            if len(sizes) > 1: raise MixError(f"these LoRAs belong to different models: {name or k} has another size in one of them")
            n, m = next(iter(sizes)); full = sum(l.file.shape(l.parts[k]["down"])[0] for l, _ in have); r = min(rank, full) if rank else full; box = {}

            def work(k=k, have=have, r=r, full=full):
                both = [l.pair(k, s) for l, s in have]; up, down = np.concatenate([a for a, _ in both], 1), np.concatenate([b for _, b in both], 0)
                return smaller(up, down, r) if r < full else (up, down, 0.0, 0.0)

            def pair(at=len(line), box=box):
                if not box:
                    for i in range(at, min(at + AHEAD, len(line))):  # the next ones are worked on meanwhile
                        if i not in ahead: ahead[i] = POOL.submit(line[i])
                    box["up"], box["down"], got, of = ahead[at].result(); ahead[at] = None; kept[0] += got; whole[0] += of
                return box
            line.append(work)
            base = f"diffusion_model.{name}" if name else "lora_unet_" + k; a, b = ("lora_A", "lora_B") if name else ("lora_down", "lora_up")
            plan += [(f"{base}.{a}.weight", "BF16", (r, m), lambda pair=pair: packed(pair()["down"], "BF16")), (f"{base}.{b}.weight", "BF16", (n, r), lambda pair=pair, box=box: (packed(pair()["up"], "BF16"), box.clear())[0]),
                     (f"{base}.alpha", "F32", (), lambda r=r: packed(np.float32(r), "F32"))]
        with one_each(): size = write(out, plan, recipe("loras", files, {"rank": rank} if rank else None), gone, note)
        return {"size": size, "kept": kept[0] / whole[0] if whole[0] else 1.0, "matrices": len(names)}
    finally:
        left = [f for f in ahead.values() if f and not f.cancel()]; concurrent.futures.wait(left)  # they still read the files
        for l, _ in opened: l.file.close()


# ---------------------------------------------------------------- image models
def start_of(f):
    """What stands before the names of an image model's weights in this file."""
    return next((p for p in ("model.diffusion_model.", "diffusion_model.") if any(k.startswith(p) for k in f.tensors)), "")


BESIDE = ("vae.", "first_stage_model.", "text_encoders.", "cond_stage_model.", "conditioner.")  # other models that some files carry along: the first file's stay


def turned(f, stem):
    """0 for an int8 matrix whose rows stand as they are, or the size of the groups in which they are rotated."""
    if (k := stem + ".comfy_quant") in f.tensors:
        try: q = json.loads(f.raw(k)); return int(q.get("convrot_groupsize", 256)) if q.get("convrot") else 0
        except (ValueError, TypeError, AttributeError): raise MixError(f"{f.path.name} does not say clearly how {stem} was made int8")
    try: q = json.loads(f.meta.get("_quantization_metadata", "{}"))["layers"][stem.removeprefix(start_of(f))]; return int(q.get("convrot_groupsize", 256)) if q.get("convrot") else 0
    except (ValueError, KeyError, TypeError, AttributeError): raise MixError(f"{f.path.name} does not say how {stem} was made int8")


@contextlib.contextmanager
def one_each():
    """Numpy's own threads would get in the way of ours: they wait for each other by spinning, which takes many times longer on a busy computer."""
    try:
        lib = ctypes.CDLL(str(next(pathlib.Path(np.__file__).parent.parent.glob("numpy.libs/*openblas*")))); get, put = lib.scipy_openblas_get_num_threads64_, lib.scipy_openblas_set_num_threads64_
        n = get()
    except (StopIteration, OSError, AttributeError): n = 0  # another build of numpy: right as well, only slower
    if n: put(1)
    try: yield
    finally:
        if n: put(n)


POOL = concurrent.futures.ThreadPoolExecutor(min(8, os.cpu_count() or 1), "mixer")
AHEAD = 12  # matrices of LoRAs that are worked on or wait to be written: more would only take memory
BLOCK = 256  # rows that one thread works on: they fit into its cache


def bytes_of(rows, n, k):
    """n rows of k floats, which rows(a, b) gives in parts, as int8 with one scale per row."""
    out, scale = np.empty((n, k), np.int8), np.empty((n, 1), np.float32)

    def some(a):
        v = rows(a, min(a + BLOCK, n)); top = np.maximum(np.maximum(v.max(1, keepdims=True), -v.min(1, keepdims=True)), np.float32(1e-30))
        v *= np.float32(127) / top; out[a:a + BLOCK] = np.rint(v, out=v); scale[a:a + BLOCK] = top / np.float32(127)
    with one_each(): list(POOL.map(some, range(0, n, BLOCK)))
    return out, scale


def rows_of(f, stem, a=0, b=None):
    """Rows a to b of an int8 matrix, as floats."""
    n, k = f.shape(stem + ".weight"); b = n if b is None else b; s = f.floats(stem + ".weight_scale").reshape(-1, 1); at = f.start + f.tensors[stem + ".weight"]["data_offsets"][0]
    if len(s) not in (1, n): raise MixError(f"{f.path.name} has an unexpected number of scales at {stem}")
    w = np.frombuffer(f.map[at + a * k:at + b * k], np.int8).reshape(b - a, k).astype(np.float32); w *= s if len(s) == 1 else s[a:b]
    return w


def kept_meta(f):
    return {k: v for k, v in f.meta.items() if isinstance(v, str) and "quant" in k.lower()}


def rebuilt(f, change, floats):
    """The plan for a file like f. change: {stem of an int8 matrix: function that gives its rows a to b}; floats: {key: function that gives the floats}. All else is copied."""
    plan, boxes = [], {}
    for key, t in f.tensors.items():
        stem, _, last = key.rpartition("."); kind, shape = t["dtype"], tuple(t["shape"])
        if stem in change and last in ("weight", "weight_scale"):
            box = boxes.setdefault(stem, {})

            def give(stem=stem, last=last, box=box):
                if not box: box["weight"], box["weight_scale"] = (x.tobytes() for x in bytes_of(change.pop(stem), *f.shape(stem + ".weight")))
                return box.pop(last)  # the two stand side by side in the file or not: what was not asked for yet stays
            if last == "weight_scale": kind, shape = "F32", (f.shape(stem + ".weight")[0], 1)
            plan.append((key, kind, shape, give))
        elif key in floats: plan.append((key, kind, shape, lambda key=key, kind=kind: packed(floats[key](), kind)))
        else: plan.append((key, kind, shape, lambda key=key: f.raw(key)))
    order = {}  # a matrix and its scales one after the other, so that only one matrix waits in memory
    for i, p in enumerate(plan): order.setdefault(p[0].removesuffix(".weight_scale").removesuffix(".weight") if p[0].rpartition(".")[0] in change else p[0], len(order))
    return sorted(plan, key=lambda p: order[p[0].removesuffix(".weight_scale").removesuffix(".weight") if p[0].rpartition(".")[0] in change else p[0]])


def models(files, out, gone=lambda: False, note=lambda x: None):
    """files: [(path, share)]. The shares are brought to a sum of 1. The first file gives the names and everything that is not a weight."""
    total = sum(s for _, s in files)
    if not total > 0 or any(s < 0 for _, s in files): raise MixError("the shares must not be negative, and one must be above 0")
    files = [(p, s / total) for p, s in files if s > 0]; opened = []
    try:
        for p, _ in files: opened.append(File(p))
        first, at = opened[0], [start_of(f) for f in opened]; shares = [np.float32(s) for _, s in files]; change, floats = {}, {}
        weights = lambda f, p: {k[len(p):] for k in f.tensors if k.startswith(p) and k.endswith((".weight", ".bias")) and not k[len(p):].startswith(BESIDE)}
        for f, p in zip(opened[1:], at[1:]):
            if odd := weights(first, at[0]) ^ weights(f, p): raise MixError(f"these models cannot be mixed: {min(odd)} is only in one of {first.path.name} and {f.path.name}")
        for key in first.tensors:
            if not key.startswith(at[0]) or not key.endswith((".weight", ".bias")) or key[len(at[0]):].startswith(BESIDE): continue
            n = key[len(at[0]):]; keys = [p + n for p in at]
            if len({(f.shape(k), f.type(k) == "I8") for f, k in zip(opened, keys)}) > 1: raise MixError(f"these models cannot be mixed: {n} has another shape or type in one of them")
            if first.type(key) == "I8":
                stems = [k.removesuffix(".weight") for k in keys]
                if len({turned(f, s) for f, s in zip(opened, stems)}) > 1: raise MixError(f"these models cannot be mixed: {n} is rotated in only one of them")

                def rows(a, b, stems=stems):
                    v = None
                    for f, s, x in zip(opened, stems, shares): r = rows_of(f, s, a, b); r *= x; v = r if v is None else np.add(v, r, out=v)
                    return v
                change[stems[0]] = rows
            else: floats[key] = lambda keys=keys: sum(f.floats(k) * x for f, k, x in zip(opened, keys, shares))
        if len(opened) == 1: change, floats = {}, {}
        return {"size": write(out, rebuilt(first, change, floats), kept_meta(first) | recipe("models", files), gone, note), "matrices": len(change)}
    finally:
        for f in opened: f.close()


def bake(model, files, out, gone=lambda: False, note=lambda x: None):
    """Works LoRAs, [(path, strength)], into an image model."""
    opened, f = [], File(model)
    try:
        for p, s in files: opened.append((Lora(p), s))
        at = start_of(f); stems = {k[len(at):].removesuffix(".weight").replace(".", "_"): k.removesuffix(".weight") for k in f.tensors if k.startswith(at) and k.endswith(".weight") and len(f.shape(k)) == 2}
        todo = {}  # {stem: [(lora, name, strength, first row)]}
        for l, s in opened:
            for k, p in l.parts.items():
                n = l.file.shape(p["up"])[0]; cols = l.file.shape(p["down"])[1]; row = 0; stem = stems.get(k)
                if not stem and k[-2:] in ("_q", "_k", "_v") and (stem := stems.get(k[:-1] + "qkv")):  # q, k and v stand one below the other in one matrix
                    v = l.parts.get(k[:-1] + "v"); total = f.shape(stem + ".weight")[0]
                    if k[-1] == "k" and not v: raise MixError(f"{l.file.path.name} changes {k} without its v, so its place in the model is not certain")
                    row = 0 if k[-1] == "q" else total - n if k[-1] == "v" else total - n - l.file.shape(v["up"])[0]
                if not stem: raise MixError(f"{l.file.path.name} does not belong to this model: it changes {p['name'] or k}, which the model does not have")
                N, K = f.shape(stem + ".weight")
                if K != cols or row < 0 or row + n > N or (stem in stems.values() and k in stems and n != N): raise MixError(f"{l.file.path.name} does not belong to this model: {p['name'] or k} has another size")
                todo.setdefault(stem, []).append((l, k, s, row))
        change, floats, turns = {}, {}, {}

        def pairs(rows, h=None):
            for l, k, s, row in rows:
                up, down = l.pair(k, s)
                yield row, up, down if h is None else (down.reshape(-1, len(h)) @ h).reshape(down.shape)

        def changed(stem, rows, h):
            """Rows a to b of the matrix with the LoRAs in it."""
            ready, lock = [], threading.Lock()

            def give(a, b):
                with lock:
                    if not ready: ready.append(list(pairs(rows, h)))
                    mine = ready[0]
                v = rows_of(f, stem, a, b)
                for row, up, down in mine:
                    p, q = max(a, row), min(b, row + len(up))
                    if p < q: v[p - a:q - a] += up[p - row:q - row] @ down
                return v
            return give

        def whole(key, rows):
            v = f.floats(key)
            for row, up, down in pairs(rows): v[row:row + len(up)] += up @ down
            return v
        for stem, rows in todo.items():
            key = stem + ".weight"
            if f.type(key) == "I8":
                g = turned(f, stem); K = f.shape(key)[1]
                if g and K % g: raise MixError(f"{stem} is rotated in groups that do not fit its width")
                h = turns.setdefault(g, turner(g)) if g else None; change[stem] = changed(stem, rows, h)
            else: floats[key] = lambda key=key, rows=rows: whole(key, rows)
        return {"size": write(out, rebuilt(f, change, floats), kept_meta(f) | recipe("bake", [(model, 1.0), *files]), gone, note), "matrices": len(todo)}
    finally:
        f.close()
        for l, _ in opened: l.file.close()


# ---------------------------------------------------------------- one job at a time, for the server
def file_name(s):
    """A name for a new file: no folders, nothing that Windows refuses."""
    s = str(s or "").strip().removesuffix(".safetensors").strip()
    if not s or len(s) > 120 or s.startswith(".") or s.endswith((".", " ")) or re.search(r'[<>:"/\\|?*\x00-\x1f]', s) or re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\..*)?", s): raise MixError("give the new file a plain name, without \\ / : * ? \" < > |")
    return s + ".safetensors"


class Mixer:
    def __init__(self): self.lock, self.job, self.thread = threading.Lock(), None, None

    def about(self):
        with self.lock: return {k: v for k, v in self.job.items() if k != "gone"} if self.job else None

    def start(self, kind, files, folder, name, model=None, rank=0):
        """files: [(path, number)], already looked up by the server; folder: where the result goes."""
        if kind not in KINDS: raise MixError("kind must be loras, models or bake")
        if not (1 if kind == "bake" else 2) <= len(files) <= MOST[kind]: raise MixError(f"choose {'1' if kind == 'bake' else '2'} to {MOST[kind]} files")
        if len({os.path.normcase(str(p)) for p, _ in files}) < len(files): raise MixError("the same file is chosen twice")
        out = pathlib.Path(folder) / file_name(name)
        if out.exists(): raise MixError(f"there is already a file named {out.name}")
        with self.lock:
            if self.job and self.job["state"] == "running": raise MixError("another file is being made; wait for it or stop it")
            job = self.job = {"state": "running", "kind": kind, "name": out.name, "done": 0.0, "t": time.time(), "gone": threading.Event()}

        def run():
            def note(x): job["done"] = round(x, 4)
            try:
                gone = job["gone"].is_set
                got = loras(files, out, rank, gone, note) if kind == "loras" else models(files, out, gone, note) if kind == "models" else bake(model, files, out, gone, note)
                end = {"state": "done", "done": 1.0, **got}
            except Stopped: end = {"state": "stopped"}
            except MixError as x: end = {"state": "failed", "error": str(x)}
            except MemoryError: end = {"state": "failed", "error": "there is not enough free system RAM"}
            except OSError as x: end = {"state": "failed", "error": f"the file could not be written: {x.strerror or x}"}
            except Exception as x: end = {"state": "failed", "error": f"{type(x).__name__}: {x}"}
            with self.lock: job.update(end, seconds=round(time.time() - job["t"], 1))
        self.thread = threading.Thread(target=run, daemon=True, name="mixer"); self.thread.start()

    def stop(self):
        with self.lock:
            if self.job: self.job["gone"].set()
