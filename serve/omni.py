"""Eyes, ears and a voice for every model: a small omni model (LFM3-Omni-2B) beside the main one.

It runs in llama.cpp's server as a process of its own, started when it is first needed: on the graphics card if there is room, otherwise on the graphics unit
inside the processor ("igpu"), otherwise on the CPU.
What it sees and hears goes to the main model as text, in the place of the image, recording or video.
"""
import base64, collections, ctypes, hashlib, json, pathlib, re, shutil, socket, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request

import pictures

HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
LOOK = "Describe this picture in detail: what it shows, where things are, colours and counts. Copy all text in it exactly."
WATCH = "Describe what happens in this video, in order. Mention people, actions, objects, places and any text on screen."
HEAR = "Transcribe this recording. Write only the words that are said."
MAX_VIDEO_S = 600


class OmniError(Exception): pass


INSIDE = re.compile(r"\b(Iris|U?HD Graphics|Radeon(\(TM\))?( \d+M| Vega \d+)? Graphics|Arc(\(TM\))?( 1[34]0[VT])?( GPU| Graphics)$)", re.I)  # shares the system RAM
found = {}


def devices(server):
    """The names llama.cpp has for the graphics card and for the graphics unit inside the processor, "" for what is missing. None if it cannot tell."""
    if server not in found:
        try: r = subprocess.run([server, "--list-devices"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60, creationflags=HIDDEN)
        except (OSError, subprocess.TimeoutExpired): return None
        rows = re.findall(r"^\s+(\w+): (.+?) \(\d+ MiB", r.stdout.decode("utf8", "replace"), re.M)
        if r.returncode: return None
        found[server] = tuple(next((n for n, what in rows if bool(INSIDE.search(what)) == inside), "") for inside in (False, True))
    return found[server]


def on_card(server):
    """Options that keep a model on the graphics card. Without them llama.cpp spreads it over every graphics unit it finds."""
    d = devices(server)
    return ["-ngl", "99"] + (["--device", d[0]] if d and d[0] else [])


def tie(p):
    """Makes Windows end process p when this one ends, however it ends. Returns a handle that has to stay open."""
    if sys.platform != "win32": return None
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype, k.CreateJobObjectW.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_wchar_p]
    k.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    k.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    job, info = k.CreateJobObjectW(None, None), (ctypes.c_uint64 * 18)()  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION, 144 bytes
    ctypes.cast(info, ctypes.POINTER(ctypes.c_uint32))[4] = 0x2000  # LimitFlags = KILL_ON_JOB_CLOSE
    if job and k.SetInformationJobObject(job, 9, info, ctypes.sizeof(info)) and k.AssignProcessToJobObject(job, int(p._handle)): return job
    print("a helper program could not be tied to this server", file=sys.stderr, flush=True)
    if job: k.CloseHandle(job)
    return None


def media(v, kind):
    """The bytes of an input_audio or input_video part: base64, or a data URL."""
    s = v.get("data") or v.get("url") if isinstance(v, dict) else v
    if not isinstance(s, str) or not s: raise OmniError(f"{kind} needs data")
    if s.startswith("data:"):
        head, _, s = s.partition(",")
        if not head.endswith(";base64"): raise OmniError(f"the {kind}'s data URL must be base64")
    elif "://" in s[:12]: raise OmniError(f"send {kind} as base64 data: this server does not fetch addresses")
    try: return base64.b64decode(s, validate=True)
    except ValueError: raise OmniError(f"the {kind}'s base64 is damaged")


def ffmpeg(*a, timeout=120):
    exe = shutil.which("ffmpeg")
    if not exe: raise OmniError("this needs ffmpeg in the PATH")
    try: r = subprocess.run([exe, "-hide_banner", "-nostdin", "-loglevel", "error", "-threads", "4", *a], capture_output=True, timeout=timeout, creationflags=HIDDEN)
    except subprocess.TimeoutExpired: raise OmniError("converting the recording took too long")
    return r


class Omni:
    def __init__(self, server, model, mmproj, device="auto", vram_gib=3.0, threads=6, free=lambda: 0, load_minutes=10):
        self.load_s = load_minutes * 60 or float("inf")
        self.server, self.model, self.mmproj, self.device, self.vram_gib, self.threads, self.free = server, model, mmproj, device, vram_gib, threads, free
        self.proc, self.port, self.where, self.lock = None, 0, "", threading.RLock()
        self.no_inside = False  # the graphics unit inside the processor failed once: "auto" leaves it alone
        self.notes, self.tail = collections.OrderedDict(), collections.deque(maxlen=40)  # notes: what was seen and heard, so that a later turn gets the same words
        self.timings = collections.deque(maxlen=50)

    def running(self): return self.proc is not None and self.proc.poll() is None

    def start(self):
        with self.lock:
            if self.running(): return
            seen = devices(self.server)
            where = self.device if self.device != "auto" else "gpu" if self.free() >= self.vram_gib + 1 else "igpu" if seen and seen[1] and not self.no_inside else "cpu"
            if where == "igpu" and not (seen and seen[1]): raise OmniError("llama.cpp finds no graphics unit inside the processor: it may be switched off, or this llama.cpp cannot use it")
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                self.port = s.getsockname()[1]
            c = [self.server, "-m", self.model, "-mm", self.mmproj, "--host", "127.0.0.1", "--port", str(self.port), "-np", "1", "-c", "8192", "-t", str(self.threads), "--reasoning", "off", "--image-max-tokens", "512", "--no-webui"]
            c += on_card(self.server) if where == "gpu" else ["--device", seen[1], "-ngl", "99"] if where == "igpu" else ["--device", "none", "-ngl", "0", "--no-mmproj-offload"]
            self.tail.clear()
            self.where, t0 = where, time.time()
            try: self.proc = subprocess.Popen(c, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=HIDDEN | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
            except OSError as x: raise OmniError(f"the omni model's server does not start: {x}")
            self.job = tie(self.proc)  # an earlier job has no process left
            threading.Thread(target=self.listen, args=(self.proc,), daemon=True).start()
            while self.running() and time.time() - t0 < self.load_s:
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2).close()
                    print(f"omni model ready on the {self.where} in {time.time() - t0:.1f} s", file=sys.stderr, flush=True)
                    return
                except OSError: time.sleep(0.2)
            self.stop()
            if where == "igpu" and self.device == "auto":
                print("the omni model does not start on the graphics unit inside the processor; using the CPU", file=sys.stderr, flush=True)
                self.no_inside = True
                return self.start()
            raise OmniError("the omni model did not start: " + " / ".join([s for s in self.tail if "error" in s.lower()][-2:] or list(self.tail)[-2:]))

    def listen(self, p):
        for raw in p.stdout: self.tail.append(raw.decode("utf8", "replace").rstrip()[:300])

    def stop(self):
        with self.lock:
            if self.running():
                self.proc.kill()
                self.proc.wait(30)
            self.proc = None

    def post(self, path, body, kind):
        with self.lock:
            self.start()
            t0 = time.time()
            r = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(r, timeout=600) as x: out = x.read()
            except urllib.error.HTTPError as x:
                try: why = json.loads(x.read())["error"]["message"]
                except (ValueError, KeyError, TypeError): why = f"HTTP {x.code}"
                raise OmniError(f"the omni model could not do this: {why}")
            except OSError as x: raise OmniError(f"the omni model stopped: {x}")
            self.timings.append({"t": time.time(), "kind": kind, "on": self.where, "s": round(time.time() - t0, 2)})
            return out

    def ask(self, parts, most, kind):
        out = json.loads(self.post("/v1/chat/completions", {"messages": [{"role": "user", "content": parts}], "temperature": 0, "max_tokens": most}, kind))
        return (out["choices"][0]["message"].get("content") or "").strip()

    def note(self, kind, data, hint, make):
        key = (kind, hashlib.sha256(data).hexdigest(), hint)
        with self.lock:
            if key in self.notes: self.notes.move_to_end(key)
            else: self.notes[key] = make()
            while len(self.notes) > 500: self.notes.popitem(last=False)
            return self.notes[key]

    # ---- what the server asks of it
    def see(self, url, hint=""):
        """A picture in words. hint: what the person asked about it, so that the description covers that."""
        try: raw = pictures.decode(url)
        except pictures.BadImage as x: raise OmniError(str(x))
        hint = hint.strip()[:500]

        def make():
            try: png = pictures.png(url, 512)
            except pictures.BadImage as x: raise OmniError(str(x))
            ask = LOOK + (f"\nAlso answer this, as far as the picture shows it: {hint}" if hint else "")
            return self.ask([{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}, {"type": "text", "text": ask}], 500, "see")
        return self.note("see", raw, hint, make)

    def hear(self, raw):
        """The words in a recording, in pieces of 30 seconds."""
        def make():
            with tempfile.TemporaryDirectory(prefix="b4a-") as d:
                src = pathlib.Path(d) / "in"
                src.write_bytes(raw)
                r = ffmpeg("-protocol_whitelist", "file,pipe", "-t", "3600", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-f", "segment", "-segment_time", "30", "-c:a", "pcm_s16le", str(pathlib.Path(d) / "p%04d.wav"))
                parts = sorted(pathlib.Path(d).glob("p*.wav"))
                if r.returncode or not parts: raise OmniError("the recording cannot be read")
                out = [self.ask([{"type": "input_audio", "input_audio": {"data": base64.b64encode(p.read_bytes()).decode(), "format": "wav"}}, {"type": "text", "text": HEAR}], 400, "hear") for p in parts if p.stat().st_size > 8000]
                return " ".join(x for x in out if x)
        return self.note("hear", raw, "", make)

    def frames(self, raw, frames):
        """A video as (seconds, JPEG data URL) frames, the words said in it, and its length."""
        with tempfile.TemporaryDirectory(prefix="b4a-") as d:
            src = pathlib.Path(d) / "in"
            src.write_bytes(raw)
            probe = shutil.which("ffprobe")
            if not probe: raise OmniError("video needs ffmpeg and ffprobe in the PATH")
            r = subprocess.run([probe, "-v", "error", "-protocol_whitelist", "file,pipe", "-show_entries", "format=duration:stream=codec_type", "-of", "json", str(src)], capture_output=True, timeout=60, creationflags=HIDDEN)
            try:
                info = json.loads(r.stdout)
                length, kinds = min(MAX_VIDEO_S, float(info["format"]["duration"])), {s.get("codec_type") for s in info["streams"]}
            except (ValueError, KeyError, TypeError): raise OmniError("the video cannot be read")
            if "video" not in kinds: raise OmniError("the file has no pictures")
            n = max(1, min(frames, round(length)))
            shots = []
            for i in range(n):
                at = length * (i + 0.5) / n
                r = ffmpeg("-protocol_whitelist", "file,pipe", "-ss", f"{at:.2f}", "-i", str(src), "-frames:v", "1", "-vf", "scale='min(640,iw)':-2", "-f", "image2pipe", "-c:v", "mjpeg", "-q:v", "3", "-")
                if r.stdout: shots.append((at, "data:image/jpeg;base64," + base64.b64encode(r.stdout).decode()))
            if not shots: raise OmniError("the video cannot be read")
            return shots, self.hear(raw) if "audio" in kinds else "", length

    def watch(self, raw, hint="", frames=8):
        """A video in words, for a model that cannot see."""
        hint = hint.strip()[:500]

        def make():
            shots, said, length = self.frames(raw, frames)
            parts = [x for at, url in shots for x in ({"type": "text", "text": f"At {at:.0f} s:"}, {"type": "image_url", "image_url": {"url": url}})]
            told = self.ask([*parts, {"type": "text", "text": f"These are pictures from a video of {length:.0f} seconds. " + WATCH + (f" Also answer this, as far as they show it: {hint}" if hint else "")}], 600, "watch")
            return told + (f"\nWhat is said in the video: {said}" if said else "")
        return self.note("watch", raw, hint, make)

    def speak(self, text, voice="female"):
        """A WAV file of the text. Long text is said in pieces, because one utterance may not outgrow the context."""
        pieces, now = [], ""
        for s in re.split(r"(?<=[.!?:;])\s+|\n+", text):
            while len(s) > 400: pieces, s = pieces + ([now] if now else []) + [s[:400]], s[400:]; now = ""
            if len(now) + len(s) > 300 and now: pieces.append(now); now = ""
            now = (now + " " + s).strip()
        if now: pieces.append(now)
        if not pieces: raise OmniError("there is nothing to say")
        waves = [self.post("/tts", {"input": p, "voice": voice, "seed": 1}, "speak") for p in pieces]
        return join(waves)


def join(waves):
    """One WAV from several of the same format."""
    out, fmt = b"", None
    for w in waves:
        at = 12
        while at + 8 <= len(w):
            kind, size = w[at:at + 4], int.from_bytes(w[at + 4:at + 8], "little")
            if kind == b"fmt ": fmt = w[at:at + 8 + size]
            if kind == b"data": out += w[at + 8:at + 8 + min(size, len(w) - at - 8)]; break
            at += 8 + size + size % 2
    if fmt is None: raise OmniError("the omni model sent no sound")
    return b"RIFF" + (4 + len(fmt) + 8 + len(out)).to_bytes(4, "little") + b"WAVE" + fmt + b"data" + len(out).to_bytes(4, "little") + out


def convert(wav, to):
    with tempfile.TemporaryDirectory(prefix="b4a-") as d:
        src = pathlib.Path(d) / "in.wav"
        src.write_bytes(wav)
        r = ffmpeg("-i", str(src), *to, "-")
    if r.returncode or not r.stdout: raise OmniError("converting the sound failed")
    return r.stdout


def sayable(text):
    """A reply as it would be read aloud: without code blocks and markup."""
    text = re.sub(r"```.*?(```|$)", " (code) ", text, flags=re.S)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", "a link", text)
    text = re.sub(r"^\s*(#+|[-*+]|\d+[.)]|>)\s+", "", text, flags=re.M)
    return re.sub(r"[*_`|~]+", "", text).strip()
