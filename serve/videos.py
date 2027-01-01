"""Videos with sound made by LTX-2.5: what a request may ask for, the .mp4 files, and the folder that keeps them. The engine is bin/video.exe, run by server.py's Director; video.cpp says what its bytes mean.
A video takes minutes, so it is a piece of work of its own: it goes on when the page is closed, and a stopped one can go on from where it was."""
import hashlib, io, json, math, os, pathlib, random, re, shutil, struct, subprocess, threading, time, uuid
from PIL import Image
import cores, edits, pictures

SIZES = ((1280, 704), (704, 1280), (960, 960), (1024, 576), (576, 1024), (768, 768), (768, 448), (448, 768))
USUAL = "1280x704"
SHAPES = {"landscape": (1280, 704), "portrait": (704, 1280), "square": (1, 1)}  # a size can also be named so: the largest that the length allows
MOST = 960 * 960 * 121  # pixels in all frames together: what the decoder can do on a card with 16 GB
SECONDS, FPS, PICTURES = (1, 15), (12, 50), 8
NUMBER = re.compile(r"video-[0-9a-f]{24}")
MARK = "Made by a machine (LTX-2.5, balrog4arc)"  # the model's license wants its videos to say so
# How far a video is when each part of the work begins, in percent. Roughly, from the times on an Arc A770M.
PARTS = {"prompt": (0, 12), "load": (12, 28), "move": (28, 30), "first": (30, 42), "larger": (42, 48), "second": (48, 70), "sound": (70, 74), "frames": (74, 100), "fill": (74, 100), "depth": (0, 100), "smooth": (0, 100)}  # fill: after the frames, if there are to be more of them. depth, smooth: depths.py's and smooth.py's, which have no other parts
FILES = {"video": ("video.mp4", "video/mp4"), "poster": ("poster.jpg", "image/jpeg"), "last": ("last.png", "image/png"), "sheet": ("sheet.jpg", "image/jpeg")}
SOURCE = "source.bin"  # the video that a depth map is made of, only while that goes on
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class BadRequest(Exception): pass


def number(b, key, lo, hi, default, whole=False):
    v = b.get(key)
    if v is None: return default
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi or (whole and v != int(v)): raise BadRequest(f"{key} must be a {'whole ' if whole else ''}number from {lo} to {hi}")
    return int(v) if whole else float(v)


FILL = (2, 4, 8)  # FILM can make so many times as many frames out of those of the video model
LEAST = 6  # so many frames per second the video model makes at least


def frames(seconds, fps): return max(17, round((seconds * fps - 1) / 8) * 8 + 1)  # the model makes the first frame and then eight at a time


def longest(w, h, fps=24):
    """How many seconds a video of this size can have."""
    return min(SECONDS[1], ((MOST // (w * h) - 1) // 8 * 8 + 1) / fps)


def fit(im, w, h):
    """The picture filling w x h, what is too much cut off evenly at both sides."""
    k = max(w / im.width, h / im.height)
    a, b = max(w, round(im.width * k)), max(h, round(im.height * k))
    im = im if (a, b) == im.size else im.resize((a, b), Image.LANCZOS)
    x, y = (a - w) // 2, (b - h) // 2
    return im.crop((x, y, x + w, y + h))


def request(b):
    """Checks a request and fills in what it leaves out. The pictures come out in the video's size: [(PIL image, frame, strength or None)]."""
    text = b.get("prompt")
    if not isinstance(text, str) or not text.strip() or len(text) > 32000: raise BadRequest("prompt must be a text of up to 32,000 characters")
    fill = b.get("fill") or 1
    if isinstance(fill, bool) or fill not in (1, *FILL): raise BadRequest("fill can be 2, 4 or 8: the video model makes only every 2nd, 4th or 8th frame, and FILM the others; or 1")
    fps = number(b, "fps", FPS[0], min(120, FPS[1] * fill), 24.0) / fill  # from here on, what the video model makes
    if fps < LEAST: raise BadRequest(f"with {fps * fill:g} frames per second, fill can be up to {max(k for k in (1, *FILL) if fps * fill / k >= LEAST)}: the video model makes at least {LEAST} of them itself")
    passes = b.get("passes", 2)
    if passes not in (1, 2) or isinstance(passes, bool): raise BadRequest("passes can be 2 (half size first, the usual way) or 1")
    given, rows = [("image", "first"), ("last_image", "last")], b.get("pictures") or []
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows): raise BadRequest('pictures must be a list such as [{"image": "data:image/png;base64,...", "at": "first"}]')
    rows = [{"image": b[k], "at": at} for k, at in given if b.get(k) is not None] + rows
    if len(rows) > PICTURES: raise BadRequest(f"a video can have up to {PICTURES} pictures")
    try: shown = [edits.read(r.get("image"), "image") for r in rows]
    except pictures.BadImage as x: raise BadRequest(str(x))
    size = b.get("size") or "auto"
    seconds = number(b, "seconds", *SECONDS, None)
    if size in SHAPES or size == "auto": size = near(*(SHAPES.get(size) or (shown[0].size if shown else SHAPES["landscape"])), seconds or 0, fps)
    try: w, h = (int(x) for x in str(size).split("x"))
    except ValueError: raise BadRequest("size must be WIDTHxHEIGHT, such as " + USUAL + ", or landscape, portrait, square or auto")
    unit = 32 * passes
    if not all(256 <= x <= 1920 and x % unit == 0 for x in (w, h)): raise BadRequest(f"both sides must be multiples of {unit}, from 256 to 1920" + (". With \"passes\": 1 they can be multiples of 32" if passes == 2 else ""))
    n = frames(min(5.0, longest(w, h, fps)) if seconds is None else seconds, fps)
    if seconds is None:
        while n > 17 and w * h * n > MOST: n -= 8
    if w * h * n > MOST: raise BadRequest(f"at {w} x {h} and {fps * fill:g} frames per second a video can have up to {longest(w, h, fps):.1f} seconds")
    out = []
    for r, im in zip(rows, shown):
        at = r.get("at", "first")
        if at in ("first", "last"): f = 0 if at == "first" else n - 1
        elif isinstance(at, bool) or not isinstance(at, (int, float)) or not 0 <= at <= n / fps: raise BadRequest(f'at says where in the video a picture stands: "first", "last" or seconds from 0 to {n / fps:.1f}')
        else: f = min(n - 1, round(at * fps))
        if any(f == g for _, g, _ in out): raise BadRequest("two pictures cannot stand at the same moment")
        out.append((fit(im, w, h), f, number(r, "strength", 0.05, 1, None)))
    if len({s for _, _, s in out}) > 3: raise BadRequest("the pictures can have up to three different strengths")
    return {"prompt": text.strip(), "width": w, "height": h, "frames": n, "fps": fps, "fill": fill, "seed": number(b, "seed", 0, (1 << 32) - 1, random.randrange(1 << 32), True), "passes": passes, "calm": b.get("calm") is True, "title": str(b.get("title") or "")[:200], "pictures": out}


def shown(r):
    """The request with the frames that come out, where r has those that the video model makes."""
    k = r.get("fill", 1)
    return r | {"frames": (r["frames"] - 1) * k + 1, "fps": r["fps"] * k}


def near(w, h, seconds=0, fps=24):
    """The largest size of about this shape in which a video can be so long."""
    fits = [s for s in SIZES if longest(*s, fps) >= seconds] or [min(SIZES, key=lambda s: s[0] * s[1])]
    return "%dx%d" % min(fits, key=lambda s: (int(abs(math.log(s[0] * h / (s[1] * w))) / 0.08), -s[0] * s[1]))


def squeeze(rgb, w, h):
    """The picture as it would look as a frame of a video. The model has learned from videos: from a picture without these traces it often makes a still."""
    raw = ["-f", "rawvideo", "-pix_fmt", "rgb24"]
    run = lambda *a, data: subprocess.run(["ffmpeg", "-v", "error", *a], input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60, creationflags=HIDDEN).stdout
    try: out = run("-f", "h264", "-i", "-", "-frames:v", "1", *raw, "-", data=run(*raw, "-s", f"{w}x{h}", "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-f", "h264", "-", data=rgb))
    except (OSError, subprocess.SubprocessError): return rgb
    return out if len(out) == len(rgb) else rgb


def line(i, r, words, kept):
    """The request as video.exe reads it. words: the file for the prompt's rows; kept: the one for unfinished work."""
    p, a, k = r["prompt"].encode("utf8"), str(words).encode("utf8"), str(kept).encode("utf8")
    head = b"make %d %d %d %d %s %d %d %d %d %d %d %d %d\n" % (i, r["width"], r["height"], r["frames"], b"%g" % r["fps"], r["seed"], r["passes"] == 2, r["calm"], len(p), len(a), len(k), len(r["pictures"]), r.get("fill", 1))
    return head + p + a + k + b"".join(b"%d %g\n" % (f, -1 if s is None else s) + squeeze(im.tobytes(), *im.size) for im, f, s in r["pictures"])


def progress(m, fill=1):
    """How far the whole video is, in percent, from the engine's word about one part."""
    a, b = PARTS.get(m["part"], (0, 0))
    if m["part"] == "frames" and fill > 1: b = 88
    if m["part"] == "fill": a = 88
    return int(a + (b - a) * min(1, m["at"] / max(1, m["of"])))


def wave(pcm):
    """48 kHz, two channels, 16 bits."""
    return b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 2, 48000, 192000, 4, 16) + b"data" + struct.pack("<I", len(pcm)) + pcm


class Film:
    """Takes a video's sound and then its frames, and writes them as an .mp4 file, with a picture of the first and last frame and a sheet of six."""

    def __init__(self, folder, r):
        self.folder, self.r, self.p, self.sheet = pathlib.Path(folder), r, None, None
        n = r["frames"]
        self.six = {round(i * (n - 1) / 5): i for i in range(6)}
        self.sound = self.folder / "sound.wav"

    def hear(self, pcm): self.sound.write_bytes(wave(pcm))

    def add(self, i, rgb):
        w, h = self.r["width"], self.r["height"]
        if i == 0:  # also when the engine had to begin the frames again
            self.stop()
            k = 448 / max(w, h)
            self.cell = round(w * k), round(h * k)
            self.sheet = Image.new("RGB", (self.cell[0] * 3 + 16, self.cell[1] * 2 + 8))
            self.p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{self.r['fps']:g}", "-i", "-", *(["-i", str(self.sound)] if self.sound.exists() else []), "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-threads", "8", "-pix_fmt", "yuv420p",
                                       "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-metadata", "comment=" + self.r.get("mark", MARK), str(self.folder / "part.mp4")], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=HIDDEN); cores.full_speed(self.p)
        if i in self.six or i == self.r["frames"] - 1:
            im = Image.frombytes("RGB", (w, h), rgb)
            if i == 0: im.save(self.folder / "poster.jpg", quality=88)
            if i == self.r["frames"] - 1: im.save(self.folder / "last.png", compress_level=3)
            if (k := self.six.get(i)) is not None: self.sheet.paste(im.resize(self.cell, Image.LANCZOS), (k % 3 * (self.cell[0] + 8), k // 3 * (self.cell[1] + 8)))
        try: self.p.stdin.write(rgb)
        except OSError: raise OSError("ffmpeg stopped: " + self.p.stderr.read().decode("utf8", "replace").strip()[-300:])

    def finish(self):
        p, self.p = self.p, None
        p.stdin.close()
        said = p.stderr.read().decode("utf8", "replace").strip()
        if p.wait(300): raise OSError("ffmpeg could not write the video: " + said[-300:])
        self.sheet.save(self.folder / "sheet.jpg", quality=88)
        os.replace(self.folder / "part.mp4", self.folder / "video.mp4")
        self.sound.unlink(missing_ok=True)

    def stop(self):
        p, self.p = self.p, None
        if p:
            p.kill()
            p.wait()
            for f in (p.stdin, p.stderr):
                try: f.close()
                except OSError: pass


class Shelf:
    """A folder for each video: what it is and how far (about.json), the pictures it was made from, unfinished work (latents.bin), and what came out. Prompts that were read before are in the folder words, about 13 MB each;
    of those only the newest are kept. Videos stay until someone deletes them."""
    WORDS, SPARE = 32, 1 << 30

    def __init__(self, folder):
        self.folder, self.lock, self.live = pathlib.Path(folder), threading.RLock(), {}  # live: number -> the work going on
        for a in self.list():  # the server ended during these
            if a["status"] in ("queued", "in_progress"):
                self.note(a["id"], status="stopped", error="the server was closed")
                (self.folder / a["id"] / SOURCE).unlink(missing_ok=True)

    def about(self, number):
        if not NUMBER.fullmatch(number): return None
        with self.lock:
            if number in self.live: return dict(self.live[number])
            try: a = json.loads((self.folder / number / "about.json").read_text("utf8"))
            except (OSError, ValueError): return None
            return a if isinstance(a, dict) and a.get("id") == number else None

    def write(self, a):
        p = self.folder / a["id"] / "about.json"
        p.with_suffix(".part").write_text(json.dumps(a, ensure_ascii=False, indent=1), "utf8")
        os.replace(p.with_suffix(".part"), p)

    def note(self, number, **new):
        """Changes what is known about a video. Only what matters after a restart goes to the disk at once."""
        with self.lock:
            if not (a := self.about(number)): return None
            a.update(new)
            if number in self.live: self.live[number] = a
            if set(new) - {"progress", "part"}: self.write(a)
            return dict(a)

    def begin(self, r):
        """A place for a new video. Returns what is known about it."""
        self.folder.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(self.folder).free < self.SPARE: raise OSError("the drive with the videos is nearly full")
        number = "video-" + uuid.uuid4().hex[:24]
        here = self.folder / number
        here.mkdir()
        for i, (im, _, _) in enumerate(r["pictures"]): im.save(here / f"picture-{i}.png", compress_level=3)
        a = {"id": number, "t": time.time(), "status": "queued", "progress": 0} | {k: r[k] for k in ("title", "prompt", "width", "height", "frames", "fps", "seed", "passes", "calm")} | {k: r[k] for k in ("fill", "times") if r.get(k, 1) != 1} | {"pictures": [{"frame": f, "strength": s} for _, f, s in r["pictures"]]} | ({"kind": r["kind"]} if "kind" in r else {})
        with self.lock:
            self.write(a)
            self.live[number] = a
        return dict(a)

    def again(self, number):
        """The request of a video that was stopped or failed, to go on with it."""
        with self.lock:
            a = self.about(number)
            if not a or number in self.live or a["status"] == "completed" or a.get("kind"): return None
            r = {k: a[k] for k in ("title", "prompt", "width", "height", "frames", "fps", "seed", "passes", "calm")} | {"fill": a.get("fill", 1)}
            try: r["pictures"] = [(Image.open(self.folder / number / f"picture-{i}.png").convert("RGB"), p["frame"], p["strength"]) for i, p in enumerate(a["pictures"])]
            except OSError: return None
            a.pop("error", None)
            self.live[number] = a
            self.note(number, status="queued", progress=0)
            return r

    def end(self, number, **new):
        with self.lock:
            a = self.note(number, **new)
            self.live.pop(number, None)
            (self.folder / number / SOURCE).unlink(missing_ok=True)
            if a and a["status"] == "completed": (self.folder / number / "latents.bin").unlink(missing_ok=True)
            return a

    def kept(self, number): return (self.folder / number / "latents.bin").resolve()

    def words(self, prompt, encoder):
        """The file for a prompt's rows. They depend on the prompt and the two models that read it, not on the video."""
        d = self.folder / "words"
        d.mkdir(parents=True, exist_ok=True)
        p = d / (hashlib.sha256("\0".join([prompt, *encoder]).encode("utf8")).hexdigest()[:32] + ".bin")
        if p.exists(): os.utime(p)
        for old in sorted(d.glob("*.bin"), key=lambda f: -f.stat().st_mtime)[self.WORDS:]: old.unlink(missing_ok=True)
        return p.resolve()

    def file(self, number, part):
        """(path, type) of a finished video, or of one of its pictures."""
        name, kind = FILES[part]
        p = self.folder / number / name
        return (p, kind) if NUMBER.fullmatch(number) and p.is_file() else None

    def list(self):
        """The newest first."""
        found = [a for p in (self.folder.glob("video-*/about.json") if self.folder.is_dir() else ()) if (a := self.about(p.parent.name))]
        return sorted(found, key=lambda a: -a.get("t", 0))

    def delete(self, number):
        with self.lock:
            if NUMBER.fullmatch(number) and number not in self.live: shutil.rmtree(self.folder / number, ignore_errors=True)


def public(a):
    """What the API says about a video."""
    if (k := a.get("fill", 1)) > 1: a = shown(a) | {"pictures": [p | {"frame": p["frame"] * k} for p in a["pictures"]]}
    out = {"id": a["id"], "object": "video", "status": a["status"], "progress": a.get("progress", 0), "created_at": int(a["t"]), "size": f"{a['width']}x{a['height']}", "seconds": round(a["frames"] / a["fps"], 2)}
    out |= {k: a[k] for k in ("title", "prompt", "frames", "fps", "seed", "passes", "fill", "times", "pictures", "part", "kind", "timings", "vram_gib") if k in a and a[k] not in (None, "")}
    if a["status"] == "completed": out["url"] = f"/v1/videos/{a['id']}/content"
    if a.get("error"): out["error"] = {"message": a["error"]}
    return out
