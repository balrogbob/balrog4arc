"""Training a LoRA: takes a folder of pictures with their descriptions, brings them into shape, and runs bin/train.exe on them.

    python serve/train.py PICTURES --name NAME --model M --encoder E --vae V --tokenizer FOLDER [--out FOLDER] [--steps 2000] [--rank 32] [--size 1024] [--trigger WORD] [--sample "WORDS"] ...

Descriptions stand beside the pictures as picture.txt (or .caption), or in a metadata.jsonl with file_name and text or prompt. A training that was stopped goes on when the same command is given again.
"""
import argparse, hashlib, json, math, os, pathlib, re, shutil, subprocess, sys, threading, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
KINDS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
MOST_PIXELS = 400_000_000


class Unfit(ValueError): pass


def descriptions(folder):
    """{picture: words}. Pictures without words are learned with the trigger alone."""
    folder = pathlib.Path(folder)
    if not folder.is_dir(): raise Unfit("this folder is not there")
    listed = {}; table = folder / "metadata.jsonl"
    if table.is_file():
        for n, line in enumerate(table.read_text("utf-8-sig").splitlines(), 1):
            if not line.strip(): continue
            try: o = json.loads(line); listed[str(o["file_name"])] = next((str(o[k]) for k in ("text", "prompt", "caption") if o.get(k)), "")
            except (ValueError, KeyError, TypeError): raise Unfit(f"line {n} of metadata.jsonl cannot be read") from None
    found = {}
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() not in KINDS or not p.is_file(): continue
        words = listed.get(p.name, "")
        for end in (".txt", ".caption"):
            t = p.with_suffix(end)
            if t.is_file(): words = t.read_text("utf-8-sig", errors="replace"); break
        found[p] = " ".join(words.split("\r")).strip()
    if not found: raise Unfit("there are no pictures in this folder")
    return found


def shape(w, h, size):
    """The sides a picture is trained with: about size x size pixels, multiples of 64, as near to its own shape as that allows. Small pictures are not enlarged much."""
    area = min(size * size, max(w * h, 512 * 512)); best = None
    for a in range(256, 2049, 64):
        for b in range(256, 2049, 64):
            if a * b > area * 1.02 or a * b < area * 0.7: continue
            off = abs(math.log(a * h / (b * w))) + 0.35 * (1 - a * b / area)
            if best is None or off < best[0]: best = (off, a, b)
    return best[1:]


def prepare(folder, cache, size, trigger="", tell=lambda *_: None):
    from PIL import Image, ImageOps
    Image.MAX_IMAGE_PIXELS = MOST_PIXELS; cache = pathlib.Path(cache); cache.mkdir(parents=True, exist_ok=True); items = []; found = descriptions(folder)
    for n, (p, words) in enumerate(found.items(), 1):
        s = p.stat(); key = hashlib.sha256(f"{p.name}|{s.st_size}|{s.st_mtime_ns}|{size}".encode()).hexdigest()[:24]; known = list(cache.glob(key + "-*x*.rgb"))
        if known: to = known[0]; w, h = map(int, to.stem.split("-")[1].split("x"))
        else:
            try:
                with Image.open(p) as i:
                    i.draft("RGB", (size * 2, size * 2)); i = ImageOps.exif_transpose(i)
                    if i.mode in ("RGBA", "LA", "PA") or "transparency" in i.info: a = i.convert("RGBA"); i = Image.new("RGB", a.size, "white"); i.paste(a, mask=a.getchannel("A"))
                    w, h = shape(*i.size, size); i = ImageOps.fit(i.convert("RGB"), (w, h), Image.Resampling.LANCZOS)
            except (OSError, ValueError, Image.DecompressionBombError) as e: raise Unfit(f"{p.name} cannot be read: {e}") from None
            to = cache / f"{key}-{w}x{h}.rgb"; t = to.with_suffix(".new"); t.write_bytes(i.tobytes()); os.replace(t, to)
        if trigger and trigger.lower() not in words.lower(): words = f"{trigger}, {words}" if words else trigger
        items.append({"pixels": str(to), "width": w, "height": h, "words": words, "key": text_key(words), "name": p.name}); tell(n, len(found))
    return items


def text_key(words): return hashlib.sha256(words.encode()).hexdigest()[:24] if words.strip() else ""


def picture(path):
    """A sample as the engine writes it, made into a PNG."""
    from PIL import Image
    path = pathlib.Path(path); to = path.with_suffix(".png")
    with Image.open(path) as i: i.save(to)
    path.unlink(); return to


def run(job, heard, program=None, env=None):
    """Starts the training. heard(event) is called for each thing it says. Returns the process, whose stdin takes "stop", "stop keep" and "pace MS"."""
    folder = pathlib.Path(job["folder"]); folder.mkdir(parents=True, exist_ok=True); at = folder / "job.json"; at.write_text(json.dumps(job, ensure_ascii=False), "utf-8"); known = env; env = dict(env or os.environ); one = os.path.join(os.environ.get("ProgramFiles(x86)", ""), "Intel", "oneAPI", "compiler", "2025.3", "bin"); env["PATH"] = env["PATH"] if known else os.pathsep.join([str(ROOT / "bin" / "runtime"), one, env.get("PATH", "")])
    p = subprocess.Popen([str(program or ROOT / "bin" / "train.exe"), str(at)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    def listen():
        last = ""
        for line in p.stdout:
            line = line.decode("utf-8", "replace").strip()
            try: e = json.loads(line)
            except ValueError: last = line or last; continue
            if e.get("ev") == "sample":
                try: e["file"] = str(picture(e["file"]))
                except OSError as x: e = {"ev": "note", "text": f"a sample could not be saved: {x}"}
            heard(e)
        heard({"ev": "ended", "code": p.wait(), "text": last})
    p.listener = threading.Thread(target=listen, daemon=True); p.listener.start(); return p


def folder_name(s):
    """A training's name is a folder and a file: nothing that Windows refuses."""
    s = str(s or "").strip().removesuffix(".safetensors").strip()
    if not s or len(s) > 80 or s.startswith(".") or s.endswith(".") or re.search(r'[<>:"/\\|?*\x00-\x1f]', s) or re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\..*)?", s): raise Unfit("give the LoRA a name of 1 to 80 characters that can be a file's name")
    return s


SETTINGS = {  # name: (kind, usual, least, most)
    "steps": (int, 2000, 1, 100000), "rank": (int, 32, 1, 128), "rate": (float, 1e-4, 1e-7, 1e-1), "size": (int, 1024, 256, 1536), "batch": (int, 1, 1, 16), "warmup": (int, 0, 0, 10000), "drop": (float, 0.05, 0, 1), "decay": (float, 0.01, 0, 1), "seed": (int, 1, 0, (1 << 31) - 1),
    "save_every": (int, 250, 0, 100000), "sample_every": (int, 250, 0, 100000), "sample_size": (int, 512, 256, 1024)}
NOISE, FORMATS, SAMPLES, SPARE = ("usual", "even", "middle"), ("fp16", "bf16"), 4, 3 << 30


def settings(b):
    """The settings of a request, checked and filled in."""
    out = {}
    for k, (kind, usual, low, high) in SETTINGS.items():
        v = b.get(k, usual)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or kind is int and v != int(v) or not low <= v <= high: raise Unfit(f"{k} must be a{' whole' if kind is int else ''} number from {low:g} to {high:g}")
        out[k] = kind(v)
    v = b.get("alpha", out["rank"])
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.01 <= v <= 1024: raise Unfit("alpha must be a number from 0.01 to 1024")
    out["alpha"], out["sample_size"] = float(v), out["sample_size"] // 64 * 64
    for k, all_ in (("noise", NOISE), ("format", FORMATS)):
        out[k] = b.get(k, all_[0])
        if out[k] not in all_: raise Unfit(f"{k} can be " + ", ".join(all_))
    t = b.get("trigger", "")
    if not isinstance(t, str) or len(t) > 200: raise Unfit("the trigger must be a text of at most 200 characters")
    out["trigger"], s = " ".join(t.split()), b.get("samples", [])
    if not isinstance(s, list) or len(s) > SAMPLES or not all(isinstance(x, str) and len(x) <= 4000 for x in s): raise Unfit(f"samples must be a list of at most {SAMPLES} texts")
    out["samples"] = [x.strip() for x in s if x.strip()]
    return out


class School:
    """The trainings of this server: each has a folder with its settings, its state, its log and what it made. One runs at a time.
    It gives the card back when someone else is in the line, and goes on by itself once the line has been empty for a while."""
    QUIET, AGAIN, SETTLE = 180, 2, 15  # seconds without anyone else; how often in ten minutes a training starts again after a crash; seconds the driver gets to come back

    def __init__(self, folder): self.folder, self.lock, self.now, self.proc, self.pace, self.last = pathlib.Path(folder), threading.RLock(), None, None, 0, 0.0

    # ---- what is kept
    def at(self, name):
        p = self.folder / folder_name(name)
        if not (p / "about.json").is_file(): raise Unfit("there is no training with this name")
        return p

    def write(self, a):
        p = self.folder / a["name"]; p.mkdir(parents=True, exist_ok=True); t = p / "about.new"
        t.write_text(json.dumps(a, ensure_ascii=False, indent=1), "utf-8"); os.replace(t, p / "about.json")

    def read(self, name): return json.loads((self.at(name) / "about.json").read_text("utf-8"))

    def about(self, name):
        """One training with its losses, samples and files."""
        with self.lock:
            live = self.now and self.now["name"] == name; a = dict(self.now) if live else self.read(name)
            if not live and a["state"] in ("running", "waiting", "preparing"): a["state"] = "stopped"  # the server ended in the middle
        p = self.folder / name; a.pop("halt", None); steps, checks = {}, {}
        try:
            for l in (p / "log.jsonl").read_text("utf-8").splitlines():
                try: e = json.loads(l); (checks if "check" in e else steps)[e["at"]] = e["check"] if "check" in e else e["loss"]  # after a crash some steps are done again: the last time counts
                except (ValueError, KeyError): pass
        except OSError: pass
        all_ = sorted(steps.items()); n = max(1, -(-len(all_) // 300))
        a["losses"] = [[c[-1][0], round(sum(v for _, v in c) / len(c), 5)] for c in (all_[i:i + n] for i in range(0, len(all_), n))]
        a["checks"] = [list(x) for x in sorted(checks.items())]  # the error at always the same places
        a["pictures_made"] = sorted(f.name for f in p.glob("sample-*.png")); a["files"] = [{"name": f.name, "size": f.stat().st_size} for f in sorted(p.glob("*.safetensors"))]
        if a["state"] not in ("running", "waiting", "preparing"): a["resumes"] = (p / "state.bin").is_file()
        return {k: v for k, v in a.items() if k not in ("paths", "pictures")}

    def list(self):
        out = []
        for f in self.folder.glob("*/about.json"):
            try: a = json.loads(f.read_text("utf-8")); out.append({k: a.get(k) for k in ("name", "family", "state", "at", "of", "t")})
            except (OSError, ValueError): pass
        with self.lock:
            for a in out:
                if self.now and a["name"] == self.now["name"]: a.update(state=self.now["state"], at=self.now["at"])
                elif a["state"] in ("running", "waiting", "preparing"): a["state"] = "stopped"  # the server ended in the middle
        return sorted(out, key=lambda a: -(a["t"] or 0))

    def sets(self):
        """Folders of pictures that were chosen at the computer: {id: path}."""
        try: known = json.loads((self.folder / "pictures.json").read_text("utf-8"))
        except (OSError, ValueError): known = []
        return {hashlib.sha256(p.encode()).hexdigest()[:12]: p for p in known if isinstance(p, str)}

    def add_set(self, path):
        n = len(descriptions(path)); known = list(self.sets().values()); path = str(pathlib.Path(path))
        if path not in known: self.folder.mkdir(parents=True, exist_ok=True); (self.folder / "pictures.json").write_text(json.dumps([path, *known][:50], ensure_ascii=False), "utf-8")
        return hashlib.sha256(path.encode()).hexdigest()[:12], n

    def file(self, name, which, kinds=(".png",)):
        p = self.at(name) / str(which)
        if p.name != which or p.suffix not in kinds or not p.is_file(): raise Unfit("there is no such file")
        return p

    def take(self, name, which, shelf):
        """Copies a saved LoRA into the folder of LoRAs, where the Pictures tab finds it."""
        f = self.file(name, which, (".safetensors",)); return self.hang(f, shelf)

    @staticmethod
    def hang(f, shelf):
        shelf = pathlib.Path(shelf) if shelf else None
        if not shelf or not shelf.is_dir(): raise Unfit("set a folder for LoRAs first, under Image model")
        same = lambda p: p.is_file() and p.stat().st_size == f.stat().st_size and p.read_bytes() == f.read_bytes()
        to, n = shelf / f.name, 2
        while to.exists() and not same(to): to, n = shelf / f"{f.stem} ({n}).safetensors", n + 1
        if not to.exists(): t = to.with_suffix(".new"); shutil.copyfile(f, t); os.replace(t, to)
        return to.name

    # ---- the work
    def start(self, app, name, family, paths, pictures, s, shelf):
        name = folder_name(name)
        with self.lock:
            if self.now: raise Unfit("a training is at work already: stop it first, or wait for it")
            if (self.folder / name).exists(): raise Unfit("there is a training with this name already: choose another, or continue that one")
            self.folder.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(self.folder).free < SPARE: raise Unfit("the drive is nearly full: a training needs at least 3 GB")
            self.begin(app, {"name": name, "family": family, "paths": paths, "pictures": pictures, "settings": s, "of": s["steps"], "at": 0, "t": time.time(), "shelf": str(shelf or ""), "state": "preparing", "note": "", "error": ""})

    def go_on(self, app, name, steps=None):
        """Continues a training that was stopped, or one that is done with more steps."""
        with self.lock:
            if self.now: raise Unfit("a training is at work already: stop it first, or wait for it")
            a = self.read(name)
            if steps is not None: a["settings"] = settings(a["settings"] | {"steps": steps})
            a["of"] = a["settings"]["steps"]
            if a["state"] == "done" and a["at"] >= a["of"]: raise Unfit("this training is done: give it more steps to go on")
            self.begin(app, a | {"state": "preparing", "note": "", "error": "", "t": time.time()})

    def begin(self, app, a):
        a["halt"] = threading.Event(); self.now = a; self.keep(); threading.Thread(target=self.work, args=(app, a), daemon=True, name="training").start()

    def keep(self):
        with self.lock:
            if self.now: self.write({k: v for k, v in self.now.items() if k != "halt"})

    def note(self, **k):
        with self.lock: self.now.update(k)

    def stop(self, keep=True):
        """keep: writes the LoRA as it is now, too. Told before the flag is set, as whoever sees that flag says no more than stop."""
        with self.lock:
            self.tell("stop keep" if keep else "stop")
            if self.now: self.now["halt"].set(); self.now["note"] = "stopping"

    def tell(self, s):
        p = self.proc
        try:
            if p and p.poll() is None: p.stdin.write(s.encode() + b"\n"); p.stdin.flush()
        except OSError: pass

    def slow(self, ms):
        """Called every second with the pause that the card's temperature asks for."""
        if self.proc and ms != self.pace: self.pace = ms; self.tell(f"pace {ms}")

    def close(self, most=60):
        """The server ends: the state is saved first."""
        with self.lock: a, p = self.now, self.proc
        if not a: return
        self.stop(False)
        if p:
            try: p.wait(most)
            except subprocess.TimeoutExpired: p.kill()

    def hear(self, a, log, e):
        ev = e.get("ev")
        if ev == "step":
            log.write(json.dumps({k: e[k] for k in ("at", "loss", "noise", "gradient", "seconds")}) + "\n"); log.flush(); self.note(at=e["at"], seconds=e["seconds"], note="")
        elif ev == "check": log.write(json.dumps({"at": e["at"], "check": e["loss"]}) + "\n"); log.flush()
        elif ev == "ready": self.note(at=e["at"], vram_gib=e["vram_gib"], note="painting the samples" if not e["at"] and a["settings"]["samples"] else "")
        elif ev == "texts": self.note(note=f"reading the descriptions: {e['at']} of {e['of']}")
        elif ev == "pictures": self.note(note=f"looking at the pictures: {e['at']} of {e['of']}")
        elif ev == "note": self.note(note=e["text"])
        elif ev == "saved": self.note(saved=pathlib.Path(e["file"]).name); self.keep()
        elif ev in ("done", "stopped"): self.note(at=e["at"], ended=ev)
        elif ev == "failed": self.note(error=e["text"])
        elif ev == "ended" and e["code"] and not a["error"]: self.note(error="the training program stopped" + (": " + e["text"] if e["text"] else ""), crashed=True)

    def work(self, app, a):
        s, folder, halt, crashes = a["settings"], self.folder / a["name"], a["halt"], []
        try:
            items = prepare(a["pictures"], folder / "cache", s["size"], s["trigger"], lambda n, of: self.note(note=f"bringing the pictures into shape: {n} of {of}"))
            self.note(count=len(items))
            job = {k: s[k] for k in ("trigger", "steps", "rank", "alpha", "rate", "batch", "warmup", "drop", "decay", "seed", "save_every", "sample_every", "noise", "format")} | a["paths"] | {"family": a["family"], "name": a["name"], "folder": str(folder), "items": items, "bytes": True,
                   "samples": [{"words": w, "key": text_key(w), "width": s["sample_size"], "height": s["sample_size"], "seed": s["seed"] + n} for n, w in enumerate(s["samples"])]}
            while not halt.is_set():
                self.note(state="waiting", note="waiting for the card")
                with app.card(halt.is_set) as others:
                    if halt.is_set(): break
                    self.note(state="running", note="starting", error="", ended=None, crashed=False); self.keep(); self.pace = 0
                    with open(folder / "log.jsonl", "a", encoding="utf-8") as log:
                        p = self.proc = run(job, lambda e: self.hear(a, log, e), env=app.surroundings()); aside = False
                        while p.listener.is_alive():
                            p.listener.join(0.5)
                            if not aside and (halt.is_set() or others()): aside = True; self.tell("stop")
                        self.proc = None
                if a.get("ended") == "done": break
                if a["error"]:
                    now = time.time(); crashes = [t for t in crashes if now - t < 600]
                    if halt.is_set() or not a.get("crashed") or not app.auto_restart or len(crashes) >= self.AGAIN: break
                    crashes.append(now); self.note(note="starting again after a crash"); halt.wait(self.SETTLE); continue
                if halt.is_set(): break
                self.note(state="waiting", note="the card is in use: the training goes on by itself when it is free"); self.keep(); since = time.time()
                while not halt.is_set() and time.time() - since < self.QUIET:
                    if app.busy(): since = time.time()
                    halt.wait(1)
            if a.get("ended") == "done":
                try: self.note(taken=self.hang(folder / (a["name"] + ".safetensors"), a["shelf"]))
                except (Unfit, OSError) as x: self.note(untaken=str(x))
                self.note(state="done", note="")
            else: self.note(state="failed" if a["error"] else "stopped", note="")
        except (Unfit, OSError, RuntimeError) as x: self.note(state="failed", error=str(x), note="")
        except Exception as x: self.note(state="failed", error=f"{type(x).__name__}: {x}", note="")
        finally:
            with self.lock:
                try: self.keep()
                except OSError: pass
                self.now = None; self.proc = None


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("pictures"); a.add_argument("--name", required=True); a.add_argument("--out", default=str(ROOT / "cache" / "training")); a.add_argument("--family", choices=("moss-image", "anima"), default="moss-image"); a.add_argument("--tokenizer2", default="", help="Anima needs T5's as well")
    for n in ("model", "encoder", "vae", "tokenizer"): a.add_argument("--" + n, required=True)
    for n, k, d in (("steps", int, 2000), ("rank", int, 32), ("alpha", float, None), ("rate", float, 1e-4), ("size", int, 1024), ("batch", int, 1), ("warmup", int, 0), ("drop", float, 0.05), ("decay", float, 0.01), ("seed", int, 1), ("save-every", int, 250), ("sample-every", int, 250), ("sample-size", int, 512), ("sample-steps", int, 25), ("check-every", int, 50), ("sample-cfg", float, 3.0)): a.add_argument("--" + n, type=k, default=d)
    a.add_argument("--noise", choices=("usual", "even", "middle"), default="usual"); a.add_argument("--format", choices=("fp16", "bf16"), default="fp16", help="of the saved LoRA; fp16 is the one every program reads"); a.add_argument("--trigger", default=""); a.add_argument("--sample", action="append", default=[]); a.add_argument("--full-averages", action="store_true", help="the optimizer's averages in 32 bits, not 8"); a = a.parse_args(); folder = pathlib.Path(a.out) / a.name
    items = prepare(a.pictures, folder / "cache", a.size, a.trigger); print(f"{len(items)} pictures, sizes " + ", ".join(sorted({f'{i["width"]}x{i["height"]}' for i in items})), flush=True)
    job = {k: getattr(a, k) for k in ("family", "model", "encoder", "vae", "tokenizer", "tokenizer2", "name", "trigger", "steps", "rank", "rate", "batch", "warmup", "drop", "decay", "seed", "save_every", "sample_every", "sample_steps", "sample_cfg", "check_every", "noise", "format")}; job |= {"folder": str(folder), "alpha": a.alpha or a.rank, "bytes": not a.full_averages, "items": items, "samples": [{"words": s, "key": text_key(s), "width": a.sample_size, "height": a.sample_size, "seed": a.seed + n} for n, s in enumerate(a.sample)]}
    p = run(job, lambda e: print(json.dumps(e, ensure_ascii=False), flush=True))
    try:
        while p.listener.is_alive(): p.listener.join(0.5)
    except KeyboardInterrupt: p.stdin.write(b"stop keep\n"); p.stdin.flush(); print("stopping after this step; the same command goes on from here", flush=True); p.listener.join()
    return p.returncode


if __name__ == "__main__": sys.exit(main())
