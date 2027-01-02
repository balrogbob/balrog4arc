"""Local server for balrog4arc: a chat page with a monitor, and an OpenAI-compatible API that coding harnesses can use.

Each model runs as a separate process (balrog.exe --serve), so a GPU failure never takes the server down with it. With --models FILE the server
offers several. A request for one that is not loaded waits for the running reply, then the models swap. Conversations go to files meanwhile.
Needs Python 3.10+ and jinja2, and Pillow to read images. Nothing here talks to any other machine.
"""
import argparse, base64, codecs, collections, contextlib, ctypes, datetime, email.parser, email.policy, hashlib, hmac, html, http.client, itertools, json, os, pathlib, queue, random, re, select, shutil, signal, socket, subprocess, sys, threading, time, types, uuid, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import jinja2, jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment

import anima_files, archive, cage, chats, controls, cores, cutouts, depths, downloads, image_files, images, link, mcp_client, memory, mesh_clean, mixer, music, music_files, omni, options, pictures, relay, rotquant, smooth, solid_files, solids, speech, speech_files, train, tunnel, video_files, videos, web_reach, workspace

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
JS, CSS, FONT = "text/javascript; charset=utf-8", "text/css; charset=utf-8", "font/woff2"
WEB_REACH = web_reach.Web()
WEB = {"/": ("index.html", "text/html; charset=utf-8"), "/web/app.js": ("app.js", JS), "/web/downloads.js": ("downloads.js", JS), "/web/archive.js": ("archive.js", JS), "/web/mixer.js": ("mixer.js", JS), "/web/train.js": ("train.js", JS), "/web/beside.js": ("beside.js", JS), "/web/agents.js": ("agents.js", JS), "/web/compact.js": ("compact.js", JS), "/web/prompts.js": ("prompts.js", JS), "/web/goal.js": ("goal.js", JS), "/web/times.js": ("times.js", JS), "/web/polish.js": ("polish.js", JS), "/web/boxes.js": ("boxes.js", JS), "/web/downloads.css": ("downloads.css", CSS), "/web/audio.js": ("audio.js", JS), "/web/mend.js": ("mend.js", JS), "/web/wave.js": ("wave.js", JS), "/web/speech.js": ("speech.js", JS), "/web/chats.js": ("chats.js", JS), "/web/audio.css": ("audio.css", CSS), "/web/markdown.js": ("markdown.js", JS), "/web/app.css": ("app.css", CSS), "/web/tokens.css": ("tokens.css", CSS), "/web/gallery.css": ("gallery.css", CSS), "/web/gallery.js": ("gallery.js", JS), "/web/catalog.js": ("catalog.js", JS), "/web/edit.js": ("edit.js", JS), "/web/viewer.js": ("viewer.js", JS), "/web/solids.js": ("solids.js", JS), "/web/solids.css": ("solids.css", CSS), "/web/videos.js": ("videos.js", JS), "/web/videos.css": ("videos.css", CSS),
       "/web/favicon.svg": ("favicon.svg", "image/svg+xml"), "/web/fonts/outfit-latin-wght.woff2": ("fonts/outfit-latin-wght.woff2", FONT), "/web/fonts/outfit-latin-ext-wght.woff2": ("fonts/outfit-latin-ext-wght.woff2", FONT)}
BODY_LIMIT = 64 << 20
QUIET = ":no-think"  # added to the model name: answer without thinking. Harnesses can use it for titles and summaries
RESET = "Windows had to restart the graphics driver"
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
AGAIN = 75  # the exit code that asks for a restart


class ApiError(Exception):
    def __init__(self, status, message, code=None):
        super().__init__(message)
        self.status, self.message, self.code = status, message, code

    def body(self):
        return {"error": {"message": self.message, "type": "invalid_request_error" if self.status < 500 else "server_error", "param": None, "code": self.code}}


# ---------------------------------------------------------------- GPU sensors

class Cpu:
    """CPU use, whole system and the engines' processes, in percent of all cores. Windows only; otherwise empty."""

    def __init__(self):
        self.k, self.last, self.cores = None, {}, os.cpu_count() or 1
        try: self.k = ctypes.windll.kernel32; self.k.OpenProcess.restype = ctypes.c_void_p
        except (AttributeError, OSError): pass

    def read(self, pids):
        if not self.k: return {}
        f, out = (ctypes.c_uint64 * 4)(), {}
        if self.k.GetSystemTimes(ctypes.byref(f, 0), ctypes.byref(f, 8), ctypes.byref(f, 16)):  # idle, kernel (with idle), user
            now, old = (f[0], f[1] + f[2]), self.last.get("sys")
            if old and now[1] > old[1]: out["cpu_pct"] = round(100 * (1 - (now[0] - old[0]) / (now[1] - old[1])), 1)
            self.last["sys"] = now
        t, busy, seen = time.perf_counter(), 0, False
        for pid in pids:
            h = self.k.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not h: continue
            ok = self.k.GetProcessTimes(ctypes.c_void_p(h), ctypes.byref(f, 0), ctypes.byref(f, 8), ctypes.byref(f, 16), ctypes.byref(f, 24))
            self.k.CloseHandle(ctypes.c_void_p(h))
            if not ok: continue
            old = self.last.get(pid); self.last[pid] = (t, f[2] + f[3])
            if old and t > old[0]: busy += (f[2] + f[3] - old[1]) / 1e7 / (t - old[0]); seen = True
        if seen: out["engine_cpu_pct"] = round(100 * busy / self.cores, 1)
        return out


shared = {"reserve_ram": None, "reserve_vram": None, "store": None}  # set on the monitor page, read when an engine starts
VRAM_MARGIN = 512, 8192  # MiB of video memory to leave free: the least and the most


class Sensors:
    """Temperature, power, load and memory of the Arc, from Level Zero Sysman. Read-only; every value is optional."""

    def __init__(self):
        self.devices, self.last = [], {}
        kinds = (("temp", "zesDeviceEnumTemperatureSensors"), ("power", "zesDeviceEnumPowerDomains"), ("load", "zesDeviceEnumEngineGroups"), ("mem", "zesDeviceEnumMemoryModules"))
        try:
            self.z = ctypes.CDLL("ze_loader.dll")
            if self.z.zesInit(0): return
            for driver in self.handles("zesDriverGet"):
                for dev in self.handles("zesDeviceGet", driver): self.devices.append({k: self.handles(f, dev) for k, f in kinds})
            self.devices.sort(key=lambda d: not any(self.own_memory(m) for m in d["mem"]))  # the graphics unit inside the CPU can come first, and tells no temperature
        except (OSError, AttributeError): self.devices = []

    def handles(self, fn, *a):
        f, n = getattr(self.z, fn), ctypes.c_uint32(0)
        if f(*a, ctypes.byref(n), None) or not n.value: return []
        h = (ctypes.c_void_p * n.value)()
        return [] if f(*a, ctypes.byref(n), h) else [ctypes.c_void_p(x) for x in h]

    def own_memory(self, mem):  # zes_mem_properties_t: is this memory on a card, not system RAM?
        b = (ctypes.c_uint32 * 16)()
        b[0] = 0xB
        return not self.z.zesMemoryGetProperties(mem, ctypes.byref(b)) and b[7] == 1

    def free_gib(self):
        b = (ctypes.c_uint64 * 8)()
        if not self.devices or not self.devices[0]["mem"]: return 0
        ctypes.cast(b, ctypes.POINTER(ctypes.c_uint32))[0] = 0x1E
        return 0 if self.z.zesMemoryGetState(self.devices[0]["mem"][0], ctypes.byref(b)) else b[3] / 2**30

    def rate(self, key, fn, handle):  # both counters are {value, time in microseconds}
        b = (ctypes.c_uint64 * 2)()
        if getattr(self.z, fn)(handle, ctypes.byref(b)): return None
        old, self.last[key] = self.last.get(key), (b[0], b[1])
        return (b[0] - old[0]) / (b[1] - old[1]) if old and b[1] > old[1] and b[0] >= old[0] else None

    def read(self):
        if not self.devices: return {}
        d, out, temps = self.devices[0], {}, []
        for h in d["temp"]:
            v = ctypes.c_double()
            if not self.z.zesTemperatureGetState(h, ctypes.byref(v)) and 0 < v.value < 150: temps.append(v.value)
        if temps: out["temp_c"] = max(temps)
        if d["power"] and (w := self.rate("p", "zesPowerGetEnergyCounter", d["power"][0])) is not None: out["power_w"] = round(w, 1)
        loads = [x for i, h in enumerate(d["load"]) if (x := self.rate(i, "zesEngineGetActivity", h)) is not None]
        if loads: out["load_pct"] = round(100 * min(1, max(loads)))
        if d["mem"]:
            b = (ctypes.c_uint64 * 8)()
            ctypes.cast(b, ctypes.POINTER(ctypes.c_uint32))[0] = 0x1E  # ZES_STRUCTURE_TYPE_MEM_STATE
            if not self.z.zesMemoryGetState(d["mem"][0], ctypes.byref(b)) and b[4]:
                out["vram_used_gib"], out["vram_gib"] = round((b[4] - b[3]) / 2**30, 2), round(b[4] / 2**30, 2)
        return out


def free_ram_gib():
    m = (ctypes.c_uint64 * 8)()  # MEMORYSTATUSEX
    ctypes.cast(m, ctypes.POINTER(ctypes.c_uint32))[0] = 64
    return m[2] / 2**30 if os.name == "nt" and ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)) else 0.0


class Journal:
    """What the server did and when, in a file, so that a crash can be traced afterwards. Models, sizes and engine messages, never what was said."""
    LIMIT = 1 << 20

    def __init__(self): self.f, self.lock = None, threading.Lock()

    def open(self, path):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.is_file() and path.stat().st_size > self.LIMIT: path.replace(path.with_suffix(".old.log"))
            self.f = open(path, "a", encoding="utf8", errors="replace", buffering=1)
        except OSError as x: print(f"no server log: {x}", file=sys.stderr, flush=True)

    def __call__(self, *words):
        if not self.f: return
        with self.lock:
            try: self.f.write(datetime.datetime.now().isoformat(" ", "milliseconds") + " " + " ".join(str(w) for w in words) + "\n")
            except (OSError, ValueError): pass


journal = Journal()


# ---------------------------------------------------------------- the engine process

def aside(work):
    """Runs work() in a thread of its own and yields until it is done, so that the one who waits can be told that it goes on."""
    wrong = []
    def run():
        try: work()
        except Exception as x: wrong.append(x)
    t = threading.Thread(target=run, daemon=True); t.start()
    while t.is_alive(): t.join(0.2); yield
    if wrong: raise ApiError(400, str(wrong[0])) if isinstance(wrong[0], solids.BadRequest) else wrong[0]


def too_slow(args): return f"the model was still loading after {args.load_timeout:g} minutes, so it was stopped. A slow drive or a large model can need more: start the server with --load-timeout MINUTES, or set load_timeout for this model in models.json (0: no limit)"


class Engine:
    OPTIONS = options.Options

    def __init__(self, args):
        self.lock, self.name = threading.RLock(), args.name or pathlib.Path(args.model).stem
        self.options = self.OPTIONS(args, shared["store"], self.name)  # as set on the Model tab. args: what the engine was started with, or will be
        self.raised = None  # the number of loops while a reply that went in circles goes on with more than chosen
        self.args = self.options.args()
        self.proc, self.state, self.error = None, "stopped", ""  # stopped, loading, ready, unloading, failed
        self.broke = False  # it failed in the middle of its work or with a driver restart, not because it could not be loaded
        self.held, self.used = False, 0.0  # held: unloaded by hand, so requests do not bring it back
        self.info, self.status, self.live = {}, {}, {}
        self.ids, self.log = iter(range(1, 1 << 62)), collections.deque(maxlen=200)
        self.write_total, self.read_rate = 0, 0.0  # tokens written so far; speed of the latest batch read
        self.json_calls, self.started, self.template, self.ink, self.efforts, self.mistral, self.tags, self.dsml, self.muse, self.lfm, self.tts, self.bos, self.marked = False, 0.0, None, False, False, False, None, False, False, False, None, "", False
        self.thinks = True
        self.resume = 0.0  # load the conversations saved since this time when it starts next
        self.fits = None  # with these settings, so many conversations at once had room
        self.late = None  # a process that was stopped for loading too long
        self.over = 0.0  # when its last process ended
        self.paced = 0  # the pause it was told to make after every step, in ms
        self.takes = self.media()  # what it understands without the omni model's help
        self.prep = None  # what runs before the engine can start: RotQuant's table is learned at the first use
        self.on = None  # the graphics unit that omni.py chose for its helper: xe or arc. Other models: args.device

    def places(self):
        """How many requests it answers at once."""
        if self.args.seats < 2 or self.args.kv.startswith("rq"): return 1
        if self.fits and self.fits[0] == (self.args.seats, self.args.context, self.args.kv, self.margin()): return self.fits[1]
        return min(self.args.seats, max(self.options.facts().get("seats") or (1,)))  # --seats is for those models that can

    def seat(self): return "cpu" if self.args.image_device == "cpu" or self.args.device == "cpu" else "igpu" if self.args.igpu else "card"  # models on different ones do not get in each other's way

    def media(self): return set(self.args.takes) if self.args.takes else {"image"} if self.args.mmproj else set()

    def command(self):
        a = self.args
        c = [str(ROOT / "bin" / "balrog.exe"), a.model, "--serve", "-c", str(a.context), "--batch", str(a.batch), "--kv", a.kv, "--checkpoints", str(a.checkpoints), "--park-gib", str(a.park_gib)]
        if self.places() > 1: c += ["--seats", str(self.places())]
        if (r := a.reserve_system_ram if a.reserve_system_ram is not None else shared["reserve_ram"]) is not None: c += ["--reserve-system-ram", f"{r:g}"]
        if (r := self.margin()) is not None: c += ["--reserve-gib", f"{r / 1024:g}"]
        if a.mtp and self.places() < 2: c += ["--mtp", a.mtp, "--draft", str(a.draft)]
        if a.draft_model: c += ["--draft-model", a.draft_model, "--draft-most", str(a.draft_most), "--draft-sure", str(a.draft_sure), "--draft-device", a.draft_device]
        if a.prune or a.autoprune or a.merge or a.thin_layers:
            c += ["--prune", "-1" if a.autoprune else str(a.prune), "--merge", str(a.merge), "--thin-keep", str(a.thin_keep), *(["--merge-first"] if a.thin_order == "merge" else []), *(["--thin-recent"] if a.thin_by == "recent" else []), *(["--thin-even"] if a.thin_spread == "layer" else [])]
            if l := options.layers(a.thin_layers): c += ["--thin-layers", l]
        if a.loop: c += ["--loop", a.loop, "--loop-passes", str(a.loop_passes)]
        elif self.options.facts()["loops"]: c += ["--loop-passes", str(a.loop_passes)]
        if a.mmproj: c += ["--mmproj", a.mmproj, "--image-tokens", str(a.image_tokens)]
        if a.kv_in_vram and self.places() < 2: c += ["--kv-in-vram", str(a.kv_in_vram)]
        if a.allow_repeats: c += ["--allow-repeats"]
        if a.no_save_profile: c += ["--no-save-profile"]
        if a.vram_gib: c += ["--vram-gib", str(a.vram_gib)]
        if a.keep_gib: c += ["--keep-dir", str(a.keep_dir), "--keep-gib", str(a.keep_gib), "--keep-chats", str(a.keep_chats)]
        if a.keep_gib and self.resume: c += ["--resume", f"{self.resume:.3f}"]
        return c

    def margin(self):
        """MiB of video memory to leave free. None: the engine's own 1,024."""
        return self.args.reserve_vram if self.args.reserve_vram is not None else shared["reserve_vram"]

    def environment(self):
        env = dict({"SYCL_CACHE_PERSISTENT": "1", "SYCL_CACHE_DIR": str(ROOT / "cache" / "kernels")} | dict(os.environ), ZES_ENABLE_SYSMAN="1", UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS="1")  # the small models' kernels are compiled at the first start, and kept
        base = pathlib.Path(os.environ.get("ONEAPI_ROOT", r"C:\Program Files (x86)\Intel\oneAPI"))
        libs = [base / p for p in ("compiler/2025.3/bin", "2025.3/bin", "umf/latest/bin", "tcm/latest/bin", "tbb/latest/bin")]
        if (ROOT / "bin" / "runtime").is_dir(): libs = [ROOT / "bin" / "runtime"]  # the release brings the parts of oneAPI that it needs
        env["PATH"] = os.pathsep.join([str(p) for p in libs if p.is_dir()] + [env.get("PATH", "")])
        if self.args.tokenizer: env["B4A_TOKENIZER"] = self.args.tokenizer
        if on := self.on or self.args.device: env["B4A_DEVICE"] = on
        return env

    def wanted(self):
        """The settings for its next start: those of the Model tab, with more loops while a reply needs them."""
        a = self.options.args()
        return self.options.with_loops(a, self.raised) if self.raised else a

    def higher(self):
        """One loop more than it runs now, or None if that is not possible or not wanted."""
        l = self.options.loops()
        if not l or not self.args.raise_loops or self.args.allow_repeats: return None
        now = self.args.loop_passes if self.args.loop or not self.options.base.loop else 1
        return now + 1 if now < l["choices"][-1] else None

    def settle(self):
        """Takes over what was set on the Model tab, unless the engine is running: then it waits for the next start."""
        with self.lock:
            if self.state in ("loading", "ready", "unloading"): return
            new = self.wanted()
            if new == self.args: return
            self.args = new
            if not new.guest: self.takes = self.media()

    def tell(self):
        """Settings that a running engine takes at once, even in the middle of a reply."""
        if self.state != "ready" or isinstance(self, (Guest, Maker)): return
        new, said = self.wanted(), set()
        merged = options.merges(new) or options.merges(self.args)
        for k, word in options.LIVE.items():
            if getattr(new, k) == getattr(self.args, k): continue
            if k in options.THIN and merged: continue  # merging is done while loading, and pruning with it
            setattr(self.args, k, getattr(new, k))
            said.add(word)
        if "thin" in said: self.send(b"thin %s\n" % options.thin(new).encode())
        if "guide" in said: self.send(b"guide %d %d\n" % (new.draft_sure, new.draft_most))

    def start(self):
        with self.lock:
            if self.state in ("loading", "ready", "unloading"): return
            self.settle()
            env = self.environment()
            self.state, self.error, self.status, self.started, self.held, self.broke = "loading", "", {}, time.time(), False, False
            self.paced = 0
            self.log.clear()
            self.heard = threading.Event()
            if self.args.kv in rotquant.FORMATS and "B4A_ROT_TABLE" not in env:
                try: env["B4A_ROT_TABLE"] = str(rotquant.table(self.args.model)); known = os.path.exists(env["B4A_ROT_TABLE"])
                except OSError: known = True  # no such model file: the engine says so
                if not known:
                    self.prep = True
                    threading.Thread(target=self.learn_table, args=(env,), daemon=True).start()
                    return
            self.launch(env)

    def learn_table(self, env):
        def started(p):
            with self.lock:
                if self.state != "loading": p.kill()
                self.prep = p
        def say(s): self.log.append(s); journal(self.name, "|", s); print(s, file=sys.stderr, flush=True)
        why = ""
        try: rotquant.prepare(str(ROOT / "bin" / "balrog.exe"), self.args.model, env, say, started)
        except (OSError, RuntimeError) as x: why = str(x)
        with self.lock:
            self.prep = None
            if self.state != "loading": self.state = "stopped"  # unloaded meanwhile
            elif why: self.state, self.error = "failed", why
            else: self.started = time.time(); self.launch(env)

    def launch(self, env):
        with self.lock:
            try:
                self.proc = subprocess.Popen(self.command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, creationflags=HIDDEN); cores.full_speed(self.proc)
            except OSError as x:
                self.state, self.error = "failed", f"could not start balrog.exe: {x}"
                return
            self.resume = 0.0
            journal(self.name, "loading, process", self.proc.pid)
            threading.Thread(target=self.hear, args=(self.proc,), daemon=True).start()
            threading.Thread(target=self.errors, args=(self.proc,), daemon=True).start()
            if self.args.load_timeout > 0: threading.Thread(target=self.hurry, args=(self.proc,), daemon=True).start()

    def hurry(self, p):
        """Ends an engine that is still loading after --load-timeout minutes."""
        try: p.wait(self.args.load_timeout * 60)
        except subprocess.TimeoutExpired:
            with self.lock:
                if self.proc is not p or self.state != "loading": return
                self.late = p
            p.kill()

    def stop(self, hold=False):
        """Unloads the model. Returns when its memory is free; saving long conversations first can take a while."""
        with self.lock:
            p, early = self.proc, self.prep
            if hold: self.held = True
            if early:
                self.state = "unloading"
                if early is not True: early.kill()
        for _ in range(600 if early else 0):  # learn_table() sets the state when it has ended
            if not self.prep: return
            time.sleep(0.1)
        with self.lock:
            if not p or p.poll() is not None: return
            self.state = "unloading"
            journal(self.name, "unloading")
            try: self.send(b"quit\n")
            except OSError: pass
        try: p.wait(600)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(30)
        self.heard.wait(30)  # hear() decides whether it ended well
        with self.lock:
            if p is self.proc and self.state == "unloading": self.state = "stopped"

    def send(self, data):
        with self.lock:
            self.proc.stdin.write(data)
            self.proc.stdin.flush()

    def errors(self, p):
        for raw in p.stderr:
            s = raw.decode("utf8", "replace").rstrip()
            self.log.append(s)
            journal(self.name, "|", s)
            print(s, file=sys.stderr, flush=True)

    def hear(self, p):
        heard = self.heard
        try: self.listen(p)
        finally: heard.set()

    def listen(self, p):
        why = ""
        for raw in p.stdout:
            try: m = json.loads(raw)
            except ValueError: continue
            ev = m["ev"]
            if ev == "ready":
                m["name"], source = bytes.fromhex(m["name"]).decode("utf8", "replace"), bytes.fromhex(m.pop("template")).decode("utf8")
                self.bos, tts = (bytes.fromhex(m.pop(k, "")).decode("utf8", "replace").replace("\uf8ff", "") for k in ("bos", "tts"))
                try:
                    if self.args.template: source = pathlib.Path(self.args.template).read_text("utf8")
                    self.template, self.ink, self.info, self.efforts, self.mistral, self.tags = compile_template(source), INK in source, m, "('xhigh', 'high', 'low', 'off')" in source, "[MODEL_SETTINGS]" in source, ":opensource" if "':opensource'" in source else "" if "<arg_key>" in source and "<|role_end|>" in source else None  # Hy4, Ling
                    self.json_calls = "<tool_call>" in source and "<args-json-object>" in source  # Qwen3, Qwen2.5
                    self.dsml, self.muse = DsmlParser.D in source, MuseParser.CALLS in source  # DeepSeek V4, Muse-Glimmer
                    self.marked = "bos_token" in source  # its texts begin with a mark
                    self.thinks = self.muse or self.args.open_think or can_think(source)
                    self.lfm, self.tts = "<|audio_out|>" in source or '"<|audio|>"' in source, compile_template(tts) if tts and m.get("can", 0) & 4 else None  # LFM3
                    with self.lock:
                        if self.state == "loading": self.state = "ready"
                    self.tell()  # what was set while it loaded
                except jinja2.TemplateError as x:
                    why = f"the model's chat template does not compile: {x}"
                    self.send(b"quit\n")
            elif ev == "status": self.status = m
            elif ev == "fatal": why = bytes.fromhex(m["hex"]).decode("utf8", "replace"); continue  # the waiting request hears of it below
            if q := self.live.get(m.get("id")): q.put(m)
        self.ended(p, too_slow(self.args) if self.late is p else why)

    def ended(self, p, why):
        code = p.wait()
        self.over = time.time()
        journal(self.name, "process", p.pid, "ended, exit code", code, "while", self.state)
        if p is not self.proc: return
        if self.state == "unloading" and code: time.sleep(1)  # a driver restart may reach the event log a moment later
        if self.state == "loading" and (m := next((m for s in self.log if (m := re.search(r"^ERROR.* they do not fit together(?:, but (\d+) may)?", s))), None)) and (now := self.places()) > 1:
            n = max(c for c in (1, 2, 3, 4, 6) if c < now and c <= int(m[1] or now))  # room for fewer conversations
            journal(self.name, f"no room for {now} conversations at once, trying {n}")
            self.fits = (self.args.seats, self.args.context, self.args.kv, self.margin()), n
            self.log.clear()
            return self.launch(self.environment())
        # A restart during the unload counts as a failure, too: the next model must not load onto a driver that has just broken down.
        if self.state not in ("stopped", "unloading") or (code and driver_resets(self.started)):
            time.sleep(0.2)
            tail = [s for s in self.log if s.startswith(("ERROR", "REFUSED"))]
            self.error = (why or (tail[-1] if tail else f"the engine stopped without a message (exit code {code})")) + driver_resets(self.started)
            self.broke = self.state == "ready" or RESET in self.error
            self.state = "failed"
            journal(self.name, "failed:", self.error)
        self.status = {}
        for q in list(self.live.values()): q.put({"ev": "fatal"})

    def down(self):
        if self.state == "stopped" and self.held: return ApiError(503, f"{self.name} was unloaded by hand, so it stays out until it is loaded by hand: press Load on the page, or choose another model", "engine_stopped")
        return ApiError(503, "the engine is " + {"loading": "still loading", "failed": "down: " + self.error, "ready": "restarting"}.get(self.state, "not loaded"), "engine_" + self.state)

    def count(self, text):
        if self.state != "ready": raise self.down()
        i, q, b = next(self.ids), queue.Queue(), text.encode("utf8", "replace")
        self.live[i] = q
        try:
            self.send(b"tok %d %d\n" % (i, len(b)) + b)
            m = q.get(timeout=120)
        except (OSError, queue.Empty): raise ApiError(503, "the engine is busy")
        finally: self.live.pop(i, None)
        if m["ev"] != "count": raise self.down()
        return m["n"]

    def speak(self, text, voice="female", language="en", temperature=-1.0, seed=1, most=2000):
        """The text as sound: 16-bit samples, 24,000 a second. For models with a template for speech. most: steps of 80 ms."""
        if self.state != "ready": raise self.down()
        if not self.tts: raise ApiError(400, "this model does not speak")
        b = self.tts.render(messages=[{"role": "user", "content": plain(text)}], voice=voice, language=language, bos_token=self.bos).encode("utf8", "replace")
        i, q, out = next(self.ids), queue.Queue(), []
        self.live[i] = q
        try:
            self.send(b"speak %d %d %g %d %d\n" % (i, most, temperature, seed, len(b)) + b)
            while True:
                m = q.get(timeout=300)
                if m["ev"] == "sound": out.append(bytes.fromhex(m["hex"]))
                elif m["ev"] == "fatal": raise ApiError(500, "the engine failed while speaking", "engine_failed")
                elif m["ev"] == "end":
                    if m["reason"] in ("mute", "empty", "too_long"): raise ApiError(400, "this text cannot be said: " + m["reason"])
                    return b"".join(out)
        except (OSError, queue.Empty): raise ApiError(503, "the engine is busy")
        finally: self.live.pop(i, None)

    def generate(self, prompt, p, images, gone, rec):
        """Yields the engine's events for one reply. gone(): has the client left? App.generate makes requests take turns."""
        i, q = next(self.ids), queue.Queue()
        sent = done = False
        try:
            if self.state != "ready": raise self.down()
            rec["state"], rec["begun"], self.live[i] = "reading", time.time(), q
            b = prompt.encode("utf8", "replace")
            head = ("keep" if p.get("keep") else "aside" if p.get("aside") else "gen") + " %d %d %g %d %g %g %g %g %d %d %d %d %d\n" % (i, p["max"], p["temperature"], p["top_k"], p["top_p"], p["min_p"], p["presence"], p["frequency"], p["seed"], p["cold"], len(b), len(images), bool(p.get("raise")))
            try: self.send(b"".join([head.encode(), b, *(x for k, w, h, px in images for x in (b"%s %d %d\n" % (k.encode(), w, h), px))]))
            except OSError: raise ApiError(503, "the engine stopped")
            sent, beat, seen, step, utf = True, time.time(), 0, time.time(), codecs.getincrementaldecoder("utf8")("replace")
            while True:
                try: m = q.get(timeout=0.25)
                except queue.Empty: m = None
                if gone(): return
                if m is None:
                    if time.time() - beat > 8:
                        beat = time.time()
                        yield {"ev": "beat"}
                    continue
                beat, ev = time.time(), m["ev"]
                if ev == "fatal":
                    done = True
                    raise ApiError(500, "the engine failed: " + self.error if self.error else "the engine was unloaded", "engine_failed")
                if ev == "start":
                    seen, step = m["cached"], time.time()
                    rec.update(prompt=m["prompt"], cached=seen, at=seen)
                elif ev == "read":
                    self.read_rate = (m["pos"] - seen) / max(1e-3, time.time() - step)
                    seen, step = m["pos"], time.time()
                    rec["at"] = seen
                elif ev == "text":
                    m["text"] = utf.decode(bytes.fromhex(m["hex"]))
                    self.write_total += m["n"]
                    self.read_rate = 0.0
                    rec.update(state="writing", made=rec.get("made", 0) + m["n"])
                elif ev == "end":
                    done = True
                    if m["reason"] == "too_long": raise ApiError(400, f"this prompt is {m['prompt']:,} tokens, but the context is {m['context']:,}", "context_length_exceeded")
                    if m["reason"] == "busy": raise ApiError(409, "there is not enough free system RAM to answer beside the work", "not_beside")
                    if m["reason"] == "images": raise ApiError(400, "this model's chat template does not place images")
                    if m["reason"] == "empty": raise ApiError(400, "the prompt is empty")
                    m["text"] = utf.decode(b"", True)
                yield m
                if done: return
        finally:
            if sent and not done:  # make sure the engine is idle before the next request gets its turn
                try:
                    self.send(b"stop %d\n" % i)
                    while self.state == "ready":
                        try: m = q.get(timeout=1)
                        except queue.Empty: continue
                        if m["ev"] in ("end", "fatal"): break
                except OSError: pass
            self.live.pop(i, None)
            self.read_rate = 0.0


class Guest(Engine):
    """A model that runs in llama.cpp's llama-server instead of this engine: the small LFM3 models, which see, hear and speak. Same life as an
    Engine: it takes its turn, swaps with the others and shows up on the monitor. Its conversations are not saved: it reads them again quickly."""

    def __init__(self, args):
        super().__init__(args)
        self.takes, self.port, self.job = set(args.takes or ()), 0, None

    def command(self):
        a = self.args
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        c = [a.guest, "-m", a.model, "--host", "127.0.0.1", "--port", str(self.port), "-np", "1", "-c", str(a.context), "-t", "6", "--no-webui"] + omni.on_card(a.guest)
        return c + (["-mm", a.mmproj] if a.mmproj else [])

    def errors(self, p):  # its log goes to our memory only
        for raw in p.stderr: self.log.append(raw.decode("utf8", "replace").rstrip()[:300])

    def send(self, data):
        with self.lock: self.proc.kill()  # the only thing anyone sends it is "quit"

    def listen(self, p):
        self.job = omni.tie(p)  # it must not outlive this server
        threading.Thread(target=lambda: [None for _ in p.stdout], daemon=True).start()
        why = ""
        while p.poll() is None and self.state == "loading":
            if 0 < self.args.load_timeout * 60 < time.time() - self.started:
                why = too_slow(self.args)
                p.kill()
                break
            try:
                self.ask("GET", "/health", timeout=2)
                s = self.ask("GET", "/props").get("default_generation_settings", {}).get("params", {})
                mib = sum(pathlib.Path(f).stat().st_size for f in (self.args.model, self.args.mmproj) if f) / 2**30
                self.info = {"name": self.name, "module": "llama.cpp", "trained_context": None, "temperature": s.get("temperature", 1), "top_p": s.get("top_p", 0.95), "top_k": s.get("top_k", 20)}
                self.status = {"pos": 0, "context": self.args.context, "resident": self.args.context, "vram_gib": mib, "dense_gib": mib} | dict.fromkeys(("experts", "experts_in_ram", "lodging", "runtime_gib", "experts_gib", "free_gib", "marks", "marks_mib", "parked", "parked_gib", "expert_uses", "expert_uses_ram", "experts_copied", "experts_cpu"), 0)
                self.template = True
                with self.lock:
                    if self.state == "loading": self.state = "ready"
            except (OSError, ApiError, http.client.HTTPException): time.sleep(0.2)
        if self.state == "ready": print(f"[{self.name}] ready in {time.time() - self.started:.1f} s, in llama.cpp", file=sys.stderr, flush=True)
        p.wait()
        self.ended(p, why or next((s for s in reversed(self.log) if " E " in s or "error" in s.lower()), ""))
        self.broke = False  # a reply cannot go on from the middle here

    def ask(self, method, path, body=None, timeout=120):
        """One request, answered at once."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            c.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            if r.status != 200: raise self.refused(r)
            return json.loads(r.read())
        finally: c.close()

    @staticmethod
    def refused(r):
        try: x = json.loads(r.read())["error"]
        except (ValueError, KeyError, TypeError): x = {}
        x = x if isinstance(x, dict) else {}
        return ApiError(400 if x.get("type") in ("exceed_context_size_error", "invalid_request_error") or r.status < 500 else 500, str(x.get("message") or f"llama-server answered with HTTP {r.status}"), "context_length_exceeded" if x.get("type") == "exceed_context_size_error" else None)

    def count(self, text):
        if self.state != "ready": raise self.down()
        try:
            if isinstance(text, dict): text = self.ask("POST", "/apply-template", text)["prompt"]
            return len(self.ask("POST", "/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"])
        except (OSError, http.client.HTTPException): raise ApiError(503, "the engine is busy")

    def generate(self, job, p, images, gone, rec):
        """The same events as an Engine's, but the text arrives sorted into reasoning, content and tool calls already."""
        if self.state != "ready": raise self.down()
        rec["state"], rec["begun"], q, t0 = "reading", time.time(), queue.Queue(), time.time()
        body = job | {"stream": True, "stream_options": {"include_usage": True}, "return_progress": True, "max_tokens": p["max"], "temperature": p["temperature"], "top_k": p["top_k"], "top_p": p["top_p"], "min_p": p["min_p"],
                      "presence_penalty": p["presence"], "frequency_penalty": p["frequency"], "seed": p["seed"] & 0x7FFFFFFF, "cache_prompt": not p["cold"]}
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=600)

        def read():
            try:
                c.request("POST", "/v1/chat/completions" if "messages" in job else "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
                r = c.getresponse()
                if r.status != 200: return q.put(self.refused(r))
                for line in r:
                    if line.startswith(b"data: {"): q.put(json.loads(line[6:]))
                q.put(None)
            except Exception as x: q.put(ApiError(500, "the engine failed: " + (self.error or type(x).__name__), "engine_failed"))

        threading.Thread(target=read, daemon=True).start()
        calls, made, why, usage, times, first, beat, begun = {}, 0, "stop", {}, {}, None, time.time(), False
        try:
            while True:
                try: m = q.get(timeout=0.25)
                except queue.Empty:
                    if gone(): return
                    if time.time() - beat > 8:
                        beat = time.time()
                        yield {"ev": "beat"}
                    continue
                if gone(): return
                beat = time.time()
                if isinstance(m, ApiError): raise m
                if m is None: break
                if "error" in m: raise ApiError(500, str(m["error"].get("message") if isinstance(m["error"], dict) else m["error"]))
                usage, times = m.get("usage") or usage, m.get("timings") or times
                if g := m.get("prompt_progress"):
                    rec.update(prompt=g["total"], cached=g["cache"], at=g["processed"])
                    if not begun: yield {"ev": "start", "prompt": g["total"], "cached": g["cache"]}
                    begun = True
                    yield {"ev": "read", "pos": g["processed"]}
                for x in m.get("choices") or []:
                    d, parts = x.get("delta") or {"content": x.get("text")}, []
                    why = x.get("finish_reason") or why
                    if d.get("reasoning_content"): parts.append(("reasoning", d["reasoning_content"]))
                    if d.get("content"): parts.append(("content", d["content"]))
                    for t in d.get("tool_calls") or []:
                        k, f = calls.setdefault(t.get("index", 0), {"name": "", "arguments": ""}), t.get("function") or {}
                        for key in k: k[key] += f.get(key) or ""
                    if parts or d.get("tool_calls"):
                        first, made = first or time.time(), made + 1
                        self.write_total += 1
                        rec.update(state="writing", made=made)
                    if parts: yield {"ev": "text", "n": 1, "text": "", "parts": parts}
            if why != "length":
                for i, k in enumerate(calls.values()): yield {"ev": "text", "n": 0, "text": "", "parts": [("call", {"index": i, "id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": k})]}
            made = usage.get("completion_tokens", made)
            rec.update(prompt=usage.get("prompt_tokens", rec.get("prompt", 0)), cached=times.get("cache_n", rec.get("cached", 0)), made=made)
            self.status = self.status | {"pos": rec["prompt"] + made}
            yield {"ev": "end", "reason": "length" if why == "length" else "stop", "text": "", "made": made, "read_ms": times.get("prompt_ms"), "write_ms": times.get("predicted_ms"), "first_ms": round(1e3 * ((first or time.time()) - t0), 1)}
        finally:  # closing the connection makes llama-server stop
            try:
                if c.sock: c.sock.shutdown(socket.SHUT_RDWR)
            except OSError: pass
            c.close()


class Maker(Engine):
    """A model that makes something from words, in a program of its own. Same life as an Engine, but it does not chat."""
    MAKES, AT, enlarges, deepens, fills = "pictures", "/v1/images/generations", False, False, False  # deepens: it can make depth maps; fills: it can fill in a video's frames

    def seat(self): return {"cpu": "cpu", "xe": "igpu"}.get(getattr(self.args, self.OPTIONS.DEVICE), "card")

    def pending(self): return any(getattr(self.args, k) != getattr(self.options.args(), k) for k in self.KEYS)

    def count(self, text): raise ApiError(400, f"this model makes {self.MAKES} and has no use for tokens")

    def begun(self, module, vram):
        """The engine is ready."""
        self.info, self.template = {"name": self.name, "module": module, "trained_context": None}, True
        self.status = {"pos": 0, "context": 4096, "resident": 4096, "vram_gib": vram, "dense_gib": vram} | dict.fromkeys(("experts", "experts_in_ram", "lodging", "runtime_gib", "experts_gib", "free_gib", "marks", "marks_mib", "parked", "parked_gib", "expert_uses", "expert_uses_ram", "experts_copied", "experts_cpu"), 0)
        with self.lock:
            if self.state == "loading": self.state = "ready"

    def ask(self, words, end, gone, rec):
        """One piece of work. words(id): the line for the program. Yields its events up to `end`; ends early if nobody waits any more."""
        i, q, sent, done, beat = next(self.ids), queue.Queue(), False, False, time.time()
        try:
            if self.state != "ready": raise self.down()
            rec["state"], self.live[i] = "reading", q
            rec.setdefault("begun", time.time())
            try: self.send(words(i))
            except OSError: raise ApiError(503, "the engine stopped")
            sent = True
            while not done:
                try: m = q.get(timeout=0.25)
                except queue.Empty: m = None
                if gone(): return
                if m is None:
                    if time.time() - beat > 8:
                        beat = time.time()
                        yield {"ev": "beat"}
                    continue
                beat, ev = time.time(), m["ev"]
                if ev in ("step", "sound", "frame"): rec["state"] = "writing"
                else: done = True
                if ev == "fatal": raise ApiError(500, "the engine failed: " + self.error if self.error else "the engine was unloaded", "engine_failed")
                if ev == "failed": raise ApiError(400, bytes.fromhex(m["hex"]).decode("utf8", "replace"))
                if ev == "stopped": return
                yield m
        finally:
            if sent and not done:  # make sure the engine is idle before the next request gets its turn
                try:
                    self.send(b"stop %d\n" % i)
                    while self.state == "ready":
                        try: m = q.get(timeout=1)
                        except queue.Empty: continue
                        if m["ev"] in (end, "stopped", "failed", "fatal"): break
                except OSError: pass
            self.live.pop(i, None)


class Painter(Maker):
    """MOSS-Image, which makes pictures from words (bin/moss.exe)."""

    KEYS = ("image_encoder", "image_tokenizer", "image_device", "load_timeout")  # what a running engine cannot change. Model, VAE and LoRAs come with every request
    OPTIONS, TITLE = options.PictureOptions, "MOSS-Image"

    def __init__(self, args):
        super().__init__(args)
        self.later = False  # start without the image model: the first request does not need it
        self.mapped = {}  # the last depth maps made
        self.on = None  # its two programs know their device
        self.arrange()

    def arrange(self):
        """After its files were set: what there is to choose from, and whether pictures can be made at all."""
        a, kind = self.options.args(), self.OPTIONS.ARCH
        old = getattr(self, "shelves", {})
        self.shelves = {k: image_files.Shelf(getattr(a, k), part, kind) for k, part in self.OPTIONS.FILES.FOLDERS.items()}
        if "controls" in self.shelves: self.shelves["marks"] = image_files.Shelf(a.controls, "marks", kind)
        for k in old: self.shelves[k].last = old[k].last
        self.set_up, self.enlarges, self.deepens = self.options.complete(), self.options.enlarges(), self.options.deepens()

    def deeper(self, r):
        """Before a request for depth maps: they do not need the image model to be loaded."""
        if self.state in ("stopped", "failed"): self.later = True
        return r

    def map(self, r, gone, rec):
        """Depth maps: of a picture (from depths.request()) or of each frame of a video (from depths.film()), with the events of generate() or of a Director."""
        model, whole = self.options.args().depth_model, "film" not in r
        begun, load, steps = time.time(), 0.0, 0.0
        # The last few maps are kept: making one pushes the image model off the card, and several pictures after the same one are the rule.
        key = whole and (hashlib.sha256(r["depth"][0]).digest(), r["width"], r["height"], r["fine"], str(model))
        if key and (got := self.mapped.get(key)): yield got | {"load_s": 0.0, "steps_s": 0.0, "picture": 0, "seed": 0}; return
        if not whole and (pcm := depths.sound(r)): yield {"ev": "sound", "pcm": pcm}
        with contextlib.closing((x for x in [r["depth"][0]]) if whole else depths.frames(r)) as all:
            for k, rgb in enumerate(all):
                got = None
                with contextlib.closing(self.ask(lambda i: depths.line(i, (rgb, r["width"], r["height"]), r["fine"], model), "image", gone, rec)) as run:
                    for m in run:
                        if m["ev"] != "image": yield m | {"picture": 0}
                        else: got = m
                if not got: return
                if whole:
                    for old in list(self.mapped)[:-7]: self.mapped.pop(old, None)
                    self.mapped[key] = got; yield got | {"picture": 0, "seed": 0}; return
                load, steps = load + got["load_s"], steps + got["steps_s"]
                yield {"ev": "step", "part": "depth", "at": k + 1, "of": r["frames"]}
                yield {"ev": "frame", "at": k, "rgb": got["rgb"]}
        yield {"ev": "done", "vram_gib": got["vram_gib"], "load_s": round(load, 2), "steps_s": round(steps, 2), "seconds": round(time.time() - begun, 1)}

    def larger(self, b):
        """A request to make a picture larger, with everything filled in."""
        if not self.enlarges: raise images.BadRequest(self.NO_UPSCALER)
        r = images.upscale(b)
        if self.state in ("stopped", "failed"): self.later = True
        return r

    def upscaler(self):
        """SeedVR2's two files."""
        a = self.options.args()
        return [getattr(a, k) for k in image_files.LARGER]

    NO_UPSCALER = "pictures cannot be made larger here: that needs SeedVR2-7B and its VAE, set under Image model on the page, and the graphics card as the device"

    def guide(self):
        """MOSS-Image's control file for color and depth, if it is there."""
        f = self.options.args().control_lora
        return f if self.OPTIONS.ARCH == "moss-image" and f and pathlib.Path(f).is_file() else None

    def order(self, b):
        """A request with everything filled in. Names are looked up in the folders as they are now."""
        a = self.options.args()
        if not self.set_up: raise images.BadRequest("no image model is set up, so this server can only make pictures larger: name its files on the page, under Image model")
        if b.get("enhance") and not self.enlarges: raise images.BadRequest(self.NO_UPSCALER)
        self.later = False
        r = images.request(b, self.shelves, *(p if p and pathlib.Path(p).is_file() else None for p in (a.fast_lora, a.fast4_lora)), a.image_device, a.mask_lora if a.mask_lora and pathlib.Path(a.mask_lora).is_file() else None, self.OPTIONS.ARCH, self.deepens, self.guide())
        for k in ("model", "image_vae"): self.shelves[k].last = next((n for n, p in self.shelves[k].files().items() if str(p) == r[k]), None)
        return r

    def command(self):
        a = self.args
        model, vae = ((f := self.shelves[k].files()).get(self.shelves[k].usual(f), "") for k in ("model", "image_vae"))
        later, self.later = self.later or not self.set_up, False
        return [str(ROOT / "bin" / ("moss_xe.exe" if a.image_device == "xe" else "moss.exe")), "--serve", *(["--later"] if later else []), "--device", a.image_device, "--model", str(model), "--encoder", a.image_encoder or "", "--vae", str(vae), "--tokenizer", a.image_tokenizer or ""]

    def listen(self, p):
        why = ""
        for raw in p.stdout:
            try: m = json.loads(raw)
            except ValueError: continue
            ev = m["ev"]
            if ev == "image":
                m["rgb"] = p.stdout.read(m["width"] * m["height"] * 3)
                self.status = self.status | {"vram_gib": m["vram_gib"], "dense_gib": m["vram_gib"]}
            if ev == "ready":
                self.begun(self.TITLE, m["vram_gib"])
            elif ev == "fatal": why = bytes.fromhex(m["hex"]).decode("utf8", "replace"); continue
            if q := self.live.get(m.get("id")): q.put(m)
        self.ended(p, too_slow(self.args) if self.late is p else why)

    def generate(self, r, p, more, gone, rec):
        """Yields {"ev": "step"} for each step and {"ev": "image", "rgb"} for each picture. r: from images.request() or images.upscale(). All pictures are made before
        the first is made larger: the upscaler and the image model take turns in video memory."""
        if "depth" in r or "film" in r: yield from self.map(r, gone, rec); return
        while r.get("maps"):
            got = None
            with contextlib.closing(self.ask(lambda i: depths.line(i, (r["steers"][r["maps"][0]][2], r["width"], r["height"]), False, self.options.args().depth_model), "image", gone, rec)) as run:
                for m in run:
                    if m["ev"] != "image": yield m | {"picture": 0}
                    else: got = m
            if not got: return
            k = r["maps"].pop(0); r["steers"][k] = (*r["steers"][k][:2], got["rgb"], *r["steers"][k][3:])
        raw = [] if "picture" not in r else [({}, r["picture"])]
        files = self.upscaler()
        for k in range(r["n"]) if not raw else ():
            seed, got = (r["seed"] + k) % (1 << 32), None
            with contextlib.closing(self.ask(lambda i: images.line(i, r, seed), "image", gone, rec)) as run:
                for m in run:
                    if m["ev"] != "image": yield m | {"picture": k}
                    else: got = m
            if not got: return
            if r["edit"]: got["rgb"] = r["edit"].finish(got["rgb"])
            if r["enhance"]: raw.append((got, (got["rgb"], got["width"], got["height"])))
            else: yield got | {"picture": k, "seed": seed}
        for k, (first, picture) in enumerate(raw):
            seed, got = (r["seed"] + k) % (1 << 32), None
            size = (r["width"], r["height"]) if "picture" in r else images.larger(*picture[1:], r["enhance"])
            with contextlib.closing(self.ask(lambda i: images.enlarge_line(i, picture, size, seed, files), "image", gone, rec)) as run:
                for m in run:
                    if m["ev"] != "image": yield m | {"picture": k, "stage": "enhance"}
                    else: got = m
            if not got: return
            times = {t: got[t] for t in got if t.endswith("_s")}
            yield got | ({**{t: first[t] for t in times}, "enhance_s": sum(times.values())} if first else {}) | {"picture": k, "seed": seed}


class AnimaPainter(Painter):
    """Anima, the second family of image models, in the same program. Pictures are made larger with the files that are set for MOSS-Image."""

    KEYS = ("image_encoder", "image_tokenizer", "image_tokenizer2", "image_device", "load_timeout")
    OPTIONS, TITLE, other = options.AnimaOptions, "Anima", None  # other: MOSS-Image's engine
    enlarges = property(lambda self: bool(self.set_up and self.other and self.other.enlarges), lambda self, v: None)

    def upscaler(self): return self.other.upscaler()

    def command(self): return super().command() + ["--family", "anima-int8", "--tokenizer2", self.args.image_tokenizer2 or ""]


PAINTERS = {"moss-image": Painter, "anima": AnimaPainter}


class Musician(Maker):
    """ACE-Step 1.5, which makes songs from a description and lyrics (bin/music.exe)."""

    KEYS = ("model", "music_full", "music_encoder", "music_vae", "music_planner", "music_device", "load_timeout")
    OPTIONS, MAKES, AT = options.MusicOptions, "songs", "/v1/audio/music"

    def __init__(self, args):
        super().__init__(args)
        self.on = None
        self.arrange()

    def arrange(self):
        self.set_up = self.options.complete()
        self.quality = self.qualities() if self.set_up else ("fast",)

    def plans(self): return bool(self.options.args().music_planner)

    def qualities(self):
        """"fast": the turbo model; "full": the base model, slower and better. The first is used unless a request says otherwise."""
        a = self.options.args()
        first = "fast" if music_files.turbo(a.model) else "full"
        return (first, "full") if first == "fast" and a.music_full and not music_files.wrong("music_full", str(a.music_full)) else (first,)

    def order(self, b, songs=None): return music.request(b, self.plans(), self.quality, songs)

    def command(self):
        a = self.args
        c = [str(ROOT / "bin" / ("music_xe.exe" if a.music_device == "xe" else "music.exe")), "--serve", "--device", a.music_device]
        for name, key in (("--model", "model"), ("--full", "music_full"), ("--encoder", "music_encoder"), ("--vae", "music_vae"), ("--planner", "music_planner")):
            if v := getattr(a, key): c += [name, str(music_files.place(key, v))]
        return c

    def listen(self, p):
        why = ""
        for raw in p.stdout:
            try: m = json.loads(raw)
            except ValueError: continue
            ev = m["ev"]
            if ev == "song":
                m["pcm"] = p.stdout.read(m["bytes"])
                for k in ("key", "language", "caption"): m[k] = bytes.fromhex(m[k]).decode("utf8", "replace")
                self.status = self.status | {"vram_gib": m["vram_gib"], "dense_gib": m["vram_gib"]}
            if ev == "heard": m |= {k: bytes.fromhex(m[k]).decode("utf8", "replace") for k in ("key", "language", "caption", "lyrics")}
            if ev == "ready": self.begun("ACE-Step 1.5", m["vram_gib"])
            elif ev == "fatal": why = bytes.fromhex(m["hex"]).decode("utf8", "replace"); continue
            if q := self.live.get(m.get("id")): q.put(m)
        self.ended(p, too_slow(self.args) if self.late is p else why)

    def generate(self, r, p, more, gone, rec):
        """Yields {"ev": "step", "part", "at", "of"} and at last {"ev": "song", "pcm"}. r: from music.request()."""
        yield from self.ask(lambda i: music.line(i, r), "heard" if "hear" in r else "song", gone, rec)


class Speaker(Maker):
    """Qwen3-TTS, which speaks with ready-made voices, described ones and those in recordings (bin/speech.exe)."""

    KEYS = ("speech_ready", "speech_design", "speech_clone", "speech_device", "load_timeout")
    OPTIONS, MAKES, AT = options.SpeechOptions, "speech", "/v1/audio/speech"

    def __init__(self, args):
        super().__init__(args)
        self.on = None
        self.arrange()

    def arrange(self): self.set_up, self.has = self.options.complete(), tuple(k for k in speech.KINDS if getattr(self.options.args(), "speech_" + k))

    def feels(self): return "ready" in self.has and not speech_files.small(self.options.args().speech_ready)

    def command(self):
        c = [str(ROOT / "bin" / ("speech_xe.exe" if self.args.speech_device == "xe" else "speech.exe")), "--serve"]
        return c + sum((["--" + k, str(speech_files.place("", v))] for k in speech.KINDS if (v := getattr(self.args, "speech_" + k))), [])

    def listen(self, p):
        why = ""
        for raw in p.stdout:
            try: m = json.loads(raw)
            except ValueError: continue
            ev = m["ev"]
            if ev == "sound": m["pcm"] = p.stdout.read(m["bytes"])
            if ev == "ready": self.begun("Qwen3-TTS", m["vram_gib"])
            elif ev == "spoken": self.status = self.status | {"vram_gib": m["vram_gib"], "dense_gib": m["vram_gib"]}
            elif ev == "fatal": why = bytes.fromhex(m["hex"]).decode("utf8", "replace"); continue
            if q := self.live.get(m.get("id")): q.put(m)
        self.ended(p, too_slow(self.args) if self.late is p else why)

    def generate(self, r, p, more, gone, rec):
        """Yields {"ev": "sound", "pcm"} for every piece of sound as it is made, and at last {"ev": "spoken"}. r: from speech.request()."""
        end = None
        for k, text in enumerate(r["pieces"]):
            if k: yield {"ev": "sound", "pcm": bytes(speech.RATE // 2)}  # a quarter of a second between the parts of a long text
            last = None
            with contextlib.closing(self.ask(lambda i: speech.line(i, r, text), "spoken", gone, rec)) as run:
                for m in run:
                    if m["ev"] == "spoken": last = m
                    else: yield m
            if not last: return
            end = last if not end else end | {"cut": end["cut"] or last["cut"]} | {t: end[t] + last[t] for t in ("seconds", "load_s", "listen_s", "write_s", "sound_s")}
        yield end


class Sculptor(Maker):
    """Pixal3D, which makes 3D models from pictures (bin/pixal.exe)."""

    KEYS = ("solid_model", "solid_eyes", "solid_shape", "solid_colour", "load_timeout")
    OPTIONS, MAKES, AT = options.SolidOptions, "3D models", "/v1/3d/models"

    def __init__(self, args):
        super().__init__(args)
        self.on = None
        self.arrange()

    def arrange(self): self.set_up = self.options.complete()

    def command(self):
        return [str(ROOT / "bin" / "pixal.exe"), "--serve", *sum(([name, os.path.expandvars(str(getattr(self.args, key)))] for name, key in (("--model", "solid_model"), ("--eyes", "solid_eyes"), ("--shape", "solid_shape"), ("--colour", "solid_colour"))), [])]

    def listen(self, p):
        why = ""
        for raw in p.stdout:
            try: m = json.loads(raw)
            except ValueError: continue
            ev = m["ev"]
            if ev == "solid": m["data"] = p.stdout.read(solids.length(m))
            if ev == "ready": self.begun("Pixal3D", 0)
            elif ev == "fatal": why = bytes.fromhex(m["hex"]).decode("utf8", "replace"); continue
            if q := self.live.get(m.get("id")): q.put(m)
        self.ended(p, too_slow(self.args) if self.late is p else why)

    def generate(self, r, p, more, gone, rec):
        """Yields {"ev": "step", "stage", "at", "of"} and at last {"ev": "solid", "data"}. r: from solids.request()."""
        yield from self.ask(lambda i: solids.line(i, r), "solid", gone, rec)


class Director(Maker):
    """LTX-2.5, which makes videos with sound from words and pictures (bin/video.exe)."""

    KEYS = ("video_model", "video_encoder", "video_vae", "video_sound_vae", "video_upscaler", "video_filler", "load_timeout")
    OPTIONS, MAKES, AT = options.VideoOptions, "videos", "/v1/videos"

    def __init__(self, args):
        super().__init__(args)
        self.on = None
        self.arrange()

    def arrange(self): self.set_up, self.fills = self.options.complete(), self.options.fills()

    def command(self):
        return [str(ROOT / "bin" / "video.exe"), "--serve", *(["--filler", os.path.expandvars(str(self.args.video_filler))] if self.fills else []), *([] if not self.set_up else sum(([name, os.path.expandvars(str(getattr(self.args, key)))] for name, key in (("--model", "video_model"), ("--encoder", "video_encoder"), ("--vae", "video_vae"), ("--sound-vae", "video_sound_vae"), ("--upscaler", "video_upscaler"))), []))]

    def readers(self):
        """What a prompt's rows depend on: the two files that read it."""
        return [f"{pathlib.Path(p).name}:{pathlib.Path(p).stat().st_size}" for p in (os.path.expandvars(str(getattr(self.args, k))) for k in ("video_encoder", "video_model"))]

    def listen(self, p):
        why = ""
        for raw in p.stdout:
            try: m = json.loads(raw)
            except ValueError: continue
            ev = m["ev"]
            if ev == "sound": m["pcm"] = p.stdout.read(m["samples"] * 4)
            elif ev == "frame": m["rgb"] = p.stdout.read(m["width"] * m["height"] * 3)
            elif ev == "filled": m["rgb"] = p.stdout.read(m["bytes"])
            elif ev == "done": self.status = self.status | {"vram_gib": m["vram_gib"], "dense_gib": m["vram_gib"]}
            if ev == "ready": self.begun("LTX-2.5" if self.set_up else "FILM", 0)
            elif ev == "fatal": why = bytes.fromhex(m["hex"]).decode("utf8", "replace"); continue
            if q := self.live.get(m.get("id")): q.put(m)
        self.ended(p, too_slow(self.args) if self.late is p else why)

    def generate(self, r, p, more, gone, rec):
        """Yields {"ev": "step", "part", "at", "of"}, {"ev": "sound", "pcm"}, {"ev": "frame", "at", "rgb"} for each frame and at last {"ev": "done"}. r: (from videos.request(), file for the prompt's rows, file for unfinished work)."""
        if isinstance(r, dict): yield from self.smoother(r, gone, rec)
        else: yield from self.ask(lambda i: videos.line(i, *r), "done", gone, rec)

    def smoother(self, r, gone, rec):
        """The same events for a video from smooth.film(): its frames, and those that are filled in between."""
        begun, spent, size = time.time(), 0.0, r["width"] * r["height"] * 3
        had = r | r["had"]
        if pcm := depths.sound(had): yield {"ev": "sound", "pcm": pcm}
        with contextlib.closing(depths.frames(had)) as all:
            for k, rgb in enumerate(all):
                got = None
                with contextlib.closing(self.ask(lambda i: smooth.line(i, r, k, rgb), "filled", gone, rec)) as run:
                    for m in run:
                        if m["ev"] != "filled": yield m
                        else: got = m
                if not got: return
                spent += got["seconds"]
                yield {"ev": "step", "part": "smooth", "at": k + 1, "of": had["frames"]}
                new = [got["rgb"][i:i + size] for i in range(0, len(got["rgb"]), size)]
                first = (k - 1) * r["times"] + 1 if k else 0
                for i, x in enumerate((*new, rgb)): yield {"ev": "frame", "at": first + i, "rgb": x}
        yield {"ev": "done", "vram_gib": self.status["vram_gib"], "fill_s": round(spent, 2), "seconds": round(time.time() - begun, 1)}


class Sorted:
    """Stands in for a Parser where the text has been sorted already."""
    stopped = False

    def feed(self, text, last=False): return []


def driver_resets(since):
    """Windows logs event 4101 when it had to restart the graphics driver. Worth telling apart from an ordinary error."""
    t = datetime.datetime.fromtimestamp(since - 1, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    q = f"*[System[Provider[@Name='Display'] and EventID=4101 and TimeCreated[@SystemTime>='{t}']]]"
    try: out = subprocess.run(["wevtutil", "qe", "System", "/q:" + q, "/c:1", "/f:text"], capture_output=True, timeout=20, creationflags=HIDDEN).stdout
    except (OSError, subprocess.SubprocessError): return ""
    return ". " + RESET + ": check the machine before starting the engine again" if out.strip() else ""


# ---------------------------------------------------------------- from messages to a prompt, and back

class Generation(jinja2.ext.Extension):
    """{% generation %} marks the model's own words for training. Here it only passes them on."""
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(["name:endgeneration"], drop_needle=True)


INK = "<|content_invoke_tool_json|>"  # in the chat template of Inkling, which marks everything with control tokens


def start_mark(e):
    """What a text of its own has to begin with, for models whose chat template puts it there. Without it LFM3 only repeats its last words."""
    return "<|begin_of_text|>" if e.muse else "<s>" if e.mistral else "<\uff5cbegin\u2581of\u2581sentence\uff5c>" if e.dsml else e.bos if e.marked else ""


def can_think(source):
    """Whether a chat template knows of thinking at all. Qwen3-Coder-Next's does not: that model answers at once."""
    return "think" in source.lower()


def compile_template(source):
    def fail(m): raise ApiError(400, m)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols", Generation])
    env.filters["tojson"] = lambda v, indent=None, separators=None, sort_keys=False, **_: json.dumps(v, ensure_ascii=False, indent=indent, separators=separators, sort_keys=sort_keys)
    env.globals["raise_exception"] = fail
    env.globals["strftime_now"] = lambda f: datetime.datetime.now().strftime(f)
    return env.from_string(source)


def tools_show(render):
    """Does the template put a picture into a tool's result? Some write it out as text or refuse it. render: messages to the prompt."""
    use = [{"role": "user", "content": "Look."}, {"role": "assistant", "content": "", "tool_calls": [{"id": "call00001", "type": "function", "function": {"name": "look", "arguments": {}}}]}]
    see = [{"type": "image"}, {"type": "text", "text": "It is here."}]
    try:
        a, b = render([{"role": "user", "content": "It is here."}]), render([{"role": "user", "content": see}])
        start = len(os.path.commonprefix([a, b]))
        if (tag := b.rfind("<", 0, start)) >= 0 and ">" not in b[tag:start]: start = tag  # both go on with a tag, and these begin alike
        mark = b[start:start + len(b) - len(a)]  # what stands for the picture
        return bool(mark.strip()) and mark in render(use + [{"role": "tool", "tool_call_id": "call00001", "name": "look", "content": see}])
    except (jinja2.TemplateError, ApiError, TypeError): return False


def pictures_after(told):
    """The messages with the pictures of tool results moved to a user message right after them."""
    out, held = [], []
    for m in told + [None]:
        if held and (not m or m["role"] != "tool"):
            out.append({"role": "user", "content": [*held, {"type": "text", "text": "[The picture from the tool, in the order of its results.]"}]})
            held = []
        if m and m["role"] == "tool" and isinstance(m["content"], list):
            held += [x for x in m["content"] if x["type"] != "text"]
            m = m | {"content": "\n".join(x["text"] for x in m["content"] if x["type"] == "text") or "The picture follows."}
        if m: out.append(m)
    return out


def plain(v, mistral=False):
    """Control tokens inside a message must reach the model as ordinary text, or a file that mentions one would end the turn.
    U+F8FF marks them; the tokenizer removes it. Mistral's look like [INST], </s> or <SPECIAL_20>."""
    if isinstance(v, str): return re.sub(r"\[(?=/?[A-Z])|<(?=/?[A-Za-z])", lambda m: m[0] + "\uf8ff", v.replace("\uf8ff", "")) if mistral else re.sub(r"<(?=[|\uff5c]|/?role>)", "<\uf8ff", v.replace("\uf8ff", "")).replace("\uff5cDSML", "\uff5c\uf8ffDSML")
    if isinstance(v, list): return [plain(x, mistral) for x in v]
    if isinstance(v, dict): return {plain(k, mistral): plain(x, mistral) for k, x in v.items()}
    return v


class Media:
    """What becomes of the pictures, recordings and videos in a message. A model with its own vision encoder gets pictures as they are;
    everything else the omni model turns into words. With check=True nothing is converted, only obvious mistakes are found."""

    def __init__(self, e, helper, check=False):
        self.own, self.hears, self.most, self.helper, self.check, self.images = "image" in e.takes, "audio" in e.takes, e.args.image_tokens, helper, check, []
        self.guest, self.cell = isinstance(e, Guest), e.info.get("cell") or pictures.CELL

    def need(self, what):
        if not self.helper: raise ApiError(400, f"this model cannot take {what}: no vision encoder or omni model is set up for it", "no_" + what)

    def image(self, url, hint):
        if self.own:
            if self.check: pictures.decode(url)
            elif self.guest: return [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(pictures.png(url, self.most)).decode()}}]
            else: self.images.append(pictures.load(url, self.most, self.cell))
            return [{"type": "image"}]
        self.need("images")
        if self.check:
            pictures.decode(url)
            return []
        return [{"type": "text", "text": "[A picture is attached. A helper model describes it like this: " + self.helper.see(url, hint) + "]"}]

    def audio(self, v, alone):
        if not self.hears: self.need("audio")
        raw = omni.media(v, "input_audio")
        if self.check: return []
        if self.hears and not self.guest:
            pcm = omni.convert(raw, ["-ac", "1", "-ar", "16000", "-f", "f32le"])
            if len(pcm) > 4 * 16000 * 320: raise ApiError(400, "a recording can be up to 320 seconds long here: /v1/audio/transcriptions takes longer ones")
            self.images.append((hashlib.sha256(b"sound" + pcm).hexdigest()[:32], len(pcm) // 4, 0, pcm[:len(pcm) // 4 * 4]))
            return [{"type": "audio"}]
        if self.hears:
            wav = omni.join([omni.convert(raw, ["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-f", "wav"])])
            return [{"type": "input_audio", "input_audio": {"data": base64.b64encode(wav).decode(), "format": "wav"}}]
        said = self.helper.hear(raw)
        return [{"type": "text", "text": said if alone and said else f"[A recording is attached. It says: {said or 'nothing that could be understood'}]"}]

    def video(self, v, hint):
        self.need("video")
        raw = omni.media(v, "input_video")
        if self.check: return []
        if not self.own: return [{"type": "text", "text": "[A video is attached. A helper model describes it like this: " + self.helper.watch(raw, hint) + "]"}]
        shots, said, length = self.helper.frames(raw, 8)
        out = [{"type": "text", "text": f"[A video of {length:.0f} seconds is attached, as {len(shots)} pictures."}]
        for at, url in shots: out += [{"type": "text", "text": f"At {at:.0f} s:"}, *self.image(url, hint)]
        return out + [{"type": "text", "text": (f"What is said in it: {said}" if said else "Nothing is said in it.") + "]"}]


def needs_helper(messages, e):
    """Is there anything in the messages that the omni model has to turn into words first?"""
    kinds = {x.get("type") for m in messages or [] if isinstance(m, dict) and isinstance(m.get("content"), list) for x in m["content"] if isinstance(x, dict)}
    return bool(kinds & {"input_video", "video_url"} or ("audio" not in e.takes and "input_audio" in kinds) or ("image" not in e.takes and kinds & {"image_url", "input_image", "image"}))


def as_picture(x):
    """A picture in the form other programs use (Anthropic's source, MCP's data and mimeType), as a data URL."""
    s = x["source"] if isinstance(x.get("source"), dict) else x
    return f"data:{s.get('media_type') or s.get('mimeType') or 'image/png'};base64,{s['data']}" if isinstance(s.get("data"), str) else s.get("url")


def clean_messages(messages, see=None):
    """Messages as the template wants them. see: what to do with pictures, recordings and videos."""
    if not isinstance(messages, list) or not messages: raise ApiError(400, "messages must be a non-empty list")
    out, system = [], []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("system", "developer", "user", "assistant", "tool", "function"): raise ApiError(400, "each message needs a role: system, developer, user, assistant or tool")
        c = m.get("content")
        if isinstance(c, list):
            parts, mixed = [], []
            hint = "\n".join(x["text"] for x in c if isinstance(x, dict) and isinstance(x.get("text"), str))
            for x in c:
                kind = x.get("type") if isinstance(x, dict) else None
                if kind in ("image_url", "input_image", "input_audio", "input_video", "video_url") or (kind == "image" and x.keys() & {"image", "source", "data"}):
                    if m["role"] in ("system", "developer"): raise ApiError(400, "images, audio and video cannot be in a system message")
                    if not see: raise ApiError(400, "only text can be used here")
                    try:
                        if kind == "input_audio": new = see.audio(x["input_audio"] if "input_audio" in x else x, len(c) == 1)
                        elif kind in ("input_video", "video_url"): new = see.video(x.get(kind, x), hint)
                        else:
                            u = x.get("image_url", x.get("image")) or as_picture(x)
                            new = see.image(u.get("url") if isinstance(u, dict) else u, hint)
                    except (pictures.BadImage, omni.OmniError) as e: raise ApiError(400, str(e))
                    for n in new:
                        if n["type"] == "text":
                            parts.append(n["text"])
                            continue
                        if parts: mixed.append({"type": "text", "text": "\n".join(parts)})
                        mixed.append(n)
                        parts = []
                elif isinstance(x, str): parts.append(x)
                elif isinstance(x, dict) and isinstance(x.get("text"), str): parts.append(x["text"])
                elif isinstance(x, dict) and x.get("type") == "refusal": parts.append(str(x.get("refusal", "")))
                else: raise ApiError(400, "content parts can be text, images, input_audio and input_video; files are not supported")
            c = "\n".join(parts)
            if mixed: c = mixed + ([{"type": "text", "text": c}] if c else [])
        elif c is not None and not isinstance(c, str): raise ApiError(400, "content must be text or a list of text parts")
        if m["role"] in ("system", "developer"):  # the template takes them only at the start
            system.append(c or "")
            continue
        r = {"role": "tool" if m["role"] == "function" else m["role"], "content": c or ""}
        if r["role"] == "tool":
            for k in ("tool_call_id", "name"):
                if isinstance(m.get(k), str): r[k] = m[k]
        if m["role"] == "assistant":
            think = m.get("reasoning_content", m.get("reasoning"))
            if isinstance(think, str): r["reasoning_content"] = think
            calls = []
            for t in m.get("tool_calls") or []:
                f = t.get("function") if isinstance(t, dict) else None
                if not isinstance(f, dict) or not isinstance(f.get("name"), str): raise ApiError(400, "each tool call needs a function with a name")
                a = f.get("arguments") or {}
                if isinstance(a, str):
                    try: a = json.loads(a)
                    except ValueError: a = {"arguments": a}
                calls.append(({"id": t["id"]} if isinstance(t.get("id"), str) else {}) | {"function": {"name": f["name"], "arguments": a if isinstance(a, dict) else {"arguments": a}}})
            if calls: r["tool_calls"] = calls
        out.append(r)
    if not out: raise ApiError(400, "there is no user message")
    if system: out.insert(0, {"role": "system", "content": "\n\n".join(s for s in system if s)})
    return out


def typed(value, schema):
    """The model writes every argument as text. Give it the type the tool asked for."""
    s = schema if isinstance(schema, dict) else {}
    kinds = s.get("type")
    kinds = set(kinds) if isinstance(kinds, list) else {kinds} if kinds else {x.get("type") for k in ("anyOf", "oneOf") for x in s.get(k, []) if isinstance(x, dict)}
    if not kinds and "enum" in s: kinds = {"string"} if all(isinstance(x, str) for x in s["enum"]) else set()
    t = value.strip()
    if "string" in kinds and not (t == "null" and "null" in kinds): return value
    try: v = json.loads(t)
    except ValueError: v = {"True": True, "False": False, "None": None}.get(t, value)
    return int(v) if kinds == {"integer"} and isinstance(v, float) and v.is_integer() else v


class Parser:
    """Splits the model's text into thinking, content and tool calls as it arrives. feed() returns (kind, value) pairs."""
    CALL, THINK_CALL, END = "<tool_call>", "<tool_call>\n<function=", re.compile(r"</function>\s*</tool_call>")

    CLOSE, DROP = "</think>", ()  # DROP: tags that only wrap others

    def __init__(self, thinking, tools, stops):
        self.state, self.buf, self.stops, self.stopped, self.begun, self.calls = "think" if thinking else "text", "", [s for s in stops if s], False, False, 0
        self.schemas = {t["function"]["name"]: (t["function"].get("parameters") or {}).get("properties") or {} for t in tools}

    def emit(self, out, text):
        if not self.begun: text = text.lstrip("\r\n")
        if text:
            self.begun = True
            out.append(("reasoning" if self.state == "think" else "content", text))

    def leftover(self, raw): return raw  # what to show of a call that cannot be run

    def strays(self): return []  # more tags to look for, and what each leads to

    def turn(self, out, to): return to  # called where one part ends and the next, `to`, begins

    def feed(self, text, last=False):
        out = []
        self.buf += text
        while not self.stopped:
            if self.state == "call":
                m = self.END.search(self.buf)
                if not m and not last: break
                raw, self.buf = (self.buf[:m.end()], self.buf[m.end():]) if m else (self.buf, "")
                call = self.call(raw, bool(m))
                self.state, self.begun = "text", False
                if call:
                    self.calls += 1
                    out.append(("call", call))
                else: self.emit(out, self.leftover(raw))
                if not self.buf: break
                continue
            tags = [(self.CLOSE, "text")] if self.state == "think" else [(s, "stop") for s in self.stops]
            tags += self.strays()
            if self.schemas: tags.append((self.THINK_CALL if self.state == "think" else self.CALL, "call"))
            if self.schemas: tags += [(t, "drop") for t in self.DROP]
            hit = min(((i, -len(t), t, to) for t, to in tags if (i := self.buf.find(t)) >= 0), default=None)
            if hit:
                i, _, tag, to = hit
                self.emit(out, self.buf[:i] if to == "stop" else self.buf[:i].rstrip())
                self.buf = self.buf[i if to == "call" else i + len(tag):]
                if to == "stop": self.stopped = True
                elif to == "drop": continue
                else:
                    self.begun = False
                    self.state = self.turn(out, to)
                continue
            if last:
                self.emit(out, self.buf.rstrip() if self.state == "think" or self.schemas else self.buf)
                self.buf = ""
                break
            # hold back what may be the start of a tag, and white space that a tag may follow
            keep = max((k for t, _ in tags for k in range(1, min(len(t), len(self.buf) + 1)) if self.buf.endswith(t[:k])), default=0)
            body = self.buf[:len(self.buf) - keep]
            if tags: body = body.rstrip()
            self.emit(out, body)
            self.buf = self.buf[len(body):]
            break
        return out

    def call(self, raw, complete):
        m = re.search(r"<function=([^>\n]+)>(.*)", raw, re.S)
        if not m or "</function>" not in m[2]: return None  # cut off in the middle: never run half a command
        name, body = m[1].strip(), m[2][:m[2].rindex("</function>")]
        props = self.schemas.get(name, {})
        args = {k.strip(): typed(v, props.get(k.strip())) for k, v in re.findall(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>\s*(?=<parameter=|$)", body, re.S)}
        return {"index": self.calls, "id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


class JsonParser(Parser):
    """The same for Qwen3 and VibeThinker's kind: <tool_call>{"name": .., "arguments": {..}}</tool_call>."""
    THINK_CALL, END = '<tool_call>\n{"name"', re.compile(r"\}\s*</tool_call>")

    def call(self, raw, complete):
        if not complete: return None
        try: v = json.loads(raw[len(self.CALL):raw.rindex("</tool_call>")])
        except ValueError: return None
        if not isinstance(v, dict) or not isinstance(v.get("name"), str) or not isinstance(v.get("arguments", {}), dict): return None
        return {"index": self.calls, "id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": {"name": v["name"], "arguments": json.dumps(v.get("arguments", {}), ensure_ascii=False)}}


class ArgParser(Parser):
    """The same for Ling and Hy4: <tool_call>name, then <arg_key>..</arg_key><arg_value>..</arg_value> for each argument. Hy4 adds :opensource to every tag."""

    def __init__(self, thinking, tools, stops, tail=""):
        super().__init__(thinking, tools, stops)
        self.CALL = self.THINK_CALL = f"<tool_call{tail}>"
        self.CLOSE, self.END, self.DROP = f"</think{tail}>", re.compile(f"</tool_call{tail}>"), (f"<tool_calls{tail}>", f"</tool_calls{tail}>") if tail else ()
        self.ARG = re.compile(rf"<arg_key{tail}>(.*?)</arg_key{tail}>\s*<arg_value{tail}>(.*?)</arg_value{tail}>", re.S)

    def call(self, raw, complete):
        if not complete: return None
        body = raw[len(self.CALL):raw.rindex("</tool_call")]
        name = re.split(r"<arg_key", body, maxsplit=1)[0].strip()
        if not name or "<" in name: return None
        props = self.schemas.get(name, {})
        args = {k.strip(): typed(v, props.get(k.strip())) for k, v in self.ARG.findall(body)}
        return {"index": self.calls, "id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


class DsmlParser(Parser):
    """The same for DeepSeek V4: <|DSML|invoke name="..">, then <|DSML|parameter name=".." string="true|false">..</|DSML|parameter> for each argument (with wide bars)."""
    D = "\uff5cDSML\uff5c"
    CALL = THINK_CALL = f'<{D}invoke name="'
    END, DROP, BLOCK_END = re.compile(f"</{D}invoke>"), (f"<{D}tool_calls>",), f"</{D}tool_calls>"
    LOOSE = [(f"</{D}invoke>", "drop"), (f"</{D}parameter>", "drop")]  # ends without a beginning
    # It often closes its thinking twice: <think>..</think> a little more of it </think> and then the reply or a call. So the first HOLD characters after a
    # close are kept back until it is clear what they are. A close that comes later than that is only left out.
    HOLD = 400

    def __init__(self, thinking, tools, stops):
        super().__init__(thinking, tools, stops)
        self.held = None  # text after a close that may still be thinking
        self.over = False  # the block of calls is complete

    # All calls of a turn stand in one block, and its end is the end of the turn. The model does not always stop there: it may open the same block again and again.
    # So whatever follows a block, other than white space, ends the reply.
    def strays(self): return [(self.BLOCK_END, "over" if self.calls else "drop")] + ([(f"<{self.D}tool_calls>", "again")] if self.over else []) + self.LOOSE + ([("<think>", "drop")] if self.state == "think" else [(self.CLOSE, "drop" if self.held is None else "closed again"), ("<think>", "think")])

    def leftover(self, raw):
        name = re.match(r'([^"\n]+)"', raw[len(self.CALL):])
        return f"(The call of the tool{' ' + name[1] if name else ''} was not finished.)"

    def emit(self, out, text):
        if self.over:
            if text.strip(): self.stopped = True
            return
        if self.state != "text" or self.held is None: return super().emit(out, text)
        if not self.held: text = text.lstrip("\r\n")
        self.held += text
        if len(self.held) > self.HOLD: self.settle(out)

    def settle(self, out, kind="content"):
        if self.held:
            self.begun = True
            out.append((kind, self.held if kind == "content" else "\n\n" + self.held))
        self.held = None

    def turn(self, out, to):
        if self.over: self.stopped = True
        if self.over or to == "over":
            self.over = True
            return "text"
        if to == "closed again":
            if self.held is None:  # the text before it has just become too long to be thinking
                self.begun = True
                return "text"
            self.settle(out, "reasoning")
        else: self.settle(out)
        if to in ("text", "closed again"): self.held, to = "", "text"
        return to

    def feed(self, text, last=False):
        out = super().feed(text, last)
        if last or self.stopped: self.settle(out)
        return out

    ARG = re.compile(rf'<{D}parameter name="([^"\n]+)" string="(true|false)">(.*?)</{D}parameter>\s*(?=<{D}parameter |</{D}invoke>)', re.S)

    def call(self, raw, complete):
        name = re.match(r'([^"\n]+)">', raw[len(self.CALL):])
        if not complete or not name: return None  # cut off in the middle: never run half a command
        props = self.schemas.get(name[1], {})
        args = {k: v if text == "true" else typed(v, props.get(k)) for k, text, v in self.ARG.findall(raw)}
        return {"index": self.calls, "id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": {"name": name[1], "arguments": json.dumps(args, ensure_ascii=False)}}


class InkParser:
    """The same for Inkling. The engine passes its control tokens on as U+F8FF and their name."""
    MARK, KINDS = re.compile("\uf8ff<\\|([a-z0-9_]+)\\|>"), {"content_thinking": "reasoning", "content_text": "content", "content_invoke_tool_json": "call"}

    OPEN = "<|message_model|><|content_text|>"

    def __init__(self, tools, stops, raw=False, opened=False):
        self.kind, self.buf, self.stops, self.stopped, self.calls, self.tools, self.raw = "content" if raw or opened else None, "", [s for s in stops if s], False, 0, {t["function"]["name"] for t in tools}, raw

    def feed(self, text, last=False):
        out = []
        self.buf += text
        while not self.stopped:
            m = self.MARK.search(self.buf)
            body = self.buf[:m.start()] if m else self.buf
            if self.kind == "call":
                if not m and not last: break
                out.append(self.call(body))
            elif self.kind:
                stops = self.stops if self.kind == "content" else []
                if hit := min(((i, s) for s in stops if (i := body.find(s)) >= 0), default=None): body, self.stopped = body[:hit[0]], True
                elif not m and not last:  # hold back what may be the start of a mark or a stop text
                    cut = body.rfind("\uf8ff")
                    keep = max([len(body) - cut if cut >= 0 else 0] + [k for s in stops for k in range(1, min(len(s), len(body) + 1)) if body.endswith(s[:k])])
                    body = body[:len(body) - keep]
                    if body: out.append((self.kind, body))
                    self.buf = self.buf[len(body):]
                    break
                if body: out.append((self.kind, body))
            if not m:
                if last or self.stopped: self.buf = ""
                break
            self.buf = self.buf[m.end():]
            if not self.raw: self.kind = self.KINDS.get(m[1])  # between a message's start and its kind is only a name
        return out

    def call(self, raw):
        try:
            v = json.loads(raw)
            name, args = v["name"], v.get("args", {})
            if name not in self.tools or not isinstance(args, dict): raise ValueError
        except (ValueError, KeyError, TypeError, AttributeError): return "content", raw  # cut off, or no tool of ours: never run
        self.calls += 1
        return "call", {"index": self.calls - 1, "id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


class MistralParser:
    """The same for Mistral: [THINK]..[/THINK], and [TOOL_CALLS]name[ARGS]{json} for every call. The engine puts U+F8FF before its control tokens."""
    MARK = re.compile("\uf8ff(\\[/?[A-Z_]+\\]|<[^<>]*>)")

    def __init__(self, tools, stops):
        self.kind, self.buf, self.stops, self.stopped, self.calls, self.tools, self.name = "content", "", [s for s in stops if s], False, 0, {t["function"]["name"] for t in tools}, ""

    def feed(self, text, last=False):
        out = []
        self.buf += text
        while not self.stopped:
            m = self.MARK.search(self.buf)
            body = self.buf[:m.start()] if m else self.buf
            if self.kind in ("name", "args"):
                if not m and not last: break
                if self.kind == "args": out.append(self.call(body))
                elif m and m[1] == "[ARGS]": self.name = body.strip()
                elif body: out.append(("content", body))
            else:
                if self.kind == "content" and (hit := min(((i, s) for s in self.stops if (i := body.find(s)) >= 0), default=None)): body, self.stopped = body[:hit[0]], True
                elif not m and not last:  # hold back what may be the start of a mark or a stop text
                    cut = body.rfind("\uf8ff")
                    keep = max([len(body) - cut if cut >= 0 else 0] + [k for s in (self.stops if self.kind == "content" else []) for k in range(1, min(len(s), len(body) + 1)) if body.endswith(s[:k])])
                    body = body[:len(body) - keep]
                    if body: out.append((self.kind, body))
                    self.buf = self.buf[len(body):]
                    break
                if body: out.append((self.kind, body))
            if not m:
                if last or self.stopped: self.buf = ""
                break
            self.buf = self.buf[m.end():]
            self.kind = {"[THINK]": "reasoning", "[TOOL_CALLS]": "name", "[ARGS]": "args" if self.kind == "name" else "content"}.get(m[1], "content")
        return out

    def call(self, raw):
        try:
            args = json.loads(raw)
            if self.name not in self.tools or not isinstance(args, dict): raise ValueError
        except ValueError: return "content", self.name + raw  # cut off, or no tool of ours: never run
        self.calls += 1
        return "call", {"index": self.calls - 1, "id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": {"name": self.name, "arguments": json.dumps(args, ensure_ascii=False)}}


class MuseParser:
    """The same for Muse-Glimmer. Every message names who it is for: <|start|>assistant to=self<|message|>..<|eom|> is thinking, to=commentary and to=user are for
    the reader, and to=TOOL holds a call as <atem:invoke name="..">. The engine puts U+F8FF before its control tokens."""
    CALLS = "<atem:function_calls>"
    MARK, MARK_CALLS = re.compile("\uf8ff<\\|([a-z0-9_]+)\\|>"), re.compile("\uf8ff<\\|([a-z0-9_]+)\\|>|<atem:function_calls>")
    INVOKE = re.compile(r'<atem:invoke name="([^"\n]+)">(.*?)</atem:invoke>\s*(?=<atem:invoke |</atem:function_calls>|$)', re.S)
    ARG = re.compile(r'<atem:parameter name="([^"\n]+)">(.*?)</atem:parameter>\s*(?=<atem:parameter |$)', re.S)

    def __init__(self, tools, stops, raw=False, opened=False):
        self.kind, self.buf, self.stops, self.stopped, self.calls, self.raw = "content" if raw or opened else "to", "", [s for s in stops if s], False, 0, raw
        self.schemas, self.begun = {t["function"]["name"]: t["function"].get("parameters", {}).get("properties", {}) for t in tools}, set()  # begun: what has had text already

    def feed(self, text, last=False):
        out = []
        self.buf += text
        while not self.stopped:
            inline = self.kind == "content" and self.schemas and not self.raw  # it may also write a call into a message for the reader
            m = (self.MARK_CALLS if inline else self.MARK).search(self.buf)
            body = self.buf[:m.start()] if m else self.buf
            if self.kind in ("call", "to"):
                if not m and not last: break
                if self.kind == "call": self.call(out, body)
            elif self.kind:
                stops = self.stops if self.kind == "content" else []
                if hit := min(((i, s) for s in stops if (i := body.find(s)) >= 0), default=None): body, self.stopped = body[:hit[0]], True
                elif not m and not last:  # hold back what may be the start of a mark, a call or a stop text
                    cut = body.rfind("\uf8ff")
                    keep = max([len(body) - cut if cut >= 0 else 0] + [k for s in stops + ([self.CALLS] if inline else []) for k in range(1, min(len(s), len(body) + 1)) if body.endswith(s[:k])])
                    body = body[:len(body) - keep]
                    self.emit(out, body)
                    self.buf = self.buf[len(body):]
                    break
                self.emit(out, body)
            if not m:
                if last or self.stopped: self.buf = ""
                break
            self.buf = self.buf[m.end():]
            if self.raw: continue
            if not m[1]: self.kind = "call"
            elif m[1] == "start": self.kind = "to"
            elif m[1] == "message":
                to = re.search(r"to=(\S+)", body) if self.kind == "to" else None
                to = to[1] if to else "user"
                self.kind = {"self": "reasoning", "user": "content", "commentary": "content"}.get(to, "call")
                self.gap = self.kind in self.begun
            else: self.kind = None  # between two messages
        return out

    gap = False  # a second message of the same kind starts a new paragraph

    def emit(self, out, body):
        if not body: return
        if self.gap: body = "\n\n" + body
        self.gap = False
        self.begun.add(self.kind)
        out.append((self.kind, body))

    def call(self, out, raw):
        found = self.INVOKE.findall(raw)
        if not found or any(html.unescape(n) not in self.schemas for n, _ in found):  # cut off, or no tool of ours: never run
            if raw.strip(): out.append(("content", raw))
            return
        for name, body in found:
            name = html.unescape(name)
            args = {html.unescape(k): typed(v, self.schemas[name].get(html.unescape(k))) for k, v in self.ARG.findall(body)}
            out.append(("call", {"index": self.calls, "id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}))
            self.calls += 1


# ---------------------------------------------------------------- HTTP

class Tape:
    """A streamed reply that outlives its connection: what was sent, so that a page which lost the connection can hear the rest."""
    AWAY, KEPT, MOST = 3600, 3600, 40  # seconds: how long the model goes on with nobody listening, and how long a finished reply is kept; and how many finished ones

    def __init__(self): self.parts, self.turn, self.done, self.stopped, self.heard, self.left = [], threading.Condition(), False, False, 1, time.time()

    def add(self, s):
        with self.turn:
            self.parts.append(f"id: {len(self.parts)}\n{s}")
            self.turn.notify_all()
            return self.parts[-1]

    def listen(self, by):
        with self.turn: self.heard, self.left = self.heard + by, time.time()

    def close(self):
        with self.turn:
            self.done, self.left = True, time.time()
            self.turn.notify_all()

    @classmethod
    def old(cls, tapes):
        """The finished replies to let go. Those that ended or were heard last stay: a long one may have begun before all the others, and its page asks for the end of it only now."""
        done = sorted((t.left, k) for k, t in list(tapes.items()) if t.done)
        return [k for n, (left, k) in enumerate(done) if n < len(done) - cls.MOST or time.time() - left > cls.KEPT]

    def gone(self): return self.stopped or (self.heard < 1 and time.time() - self.left > self.AWAY)


def helper_args(a):
    """The omni model's options: a small context, and nothing kept, since every question to it stands alone."""
    m = argparse.Namespace(**vars(a))
    vars(m).update(name="omni-helper", model=a.omni, mmproj=a.omni_mmproj, takes=["image", "audio"], context=8192, kv="int8", batch=512, image_tokens=512, checkpoints=2, park_gib=0, keep_gib=0, mtp=None, draft_model=None, loop=None, template=None, tokenizer=None, guest=None, device=None, igpu=False, open_think=False, kv_in_vram=0, vram_gib=0, no_think=True)
    return m


class App:
    def __init__(self, args, models):
        self.tapes, self.days, self.songs = {}, {}, {}
        shared["store"] = options.Store(pathlib.Path(args.keep_dir) / "model-options.json")
        self.args, self.all, self.records, self.sensors = args, [PAINTERS[m.image_family or "moss-image"](m) if m.paints else Musician(m) if m.sings else Speaker(m) if m.speaks else Sculptor(m) if m.sculpts else Director(m) if m.films else Guest(m) if m.guest else Engine(m) for m in models], collections.deque(maxlen=100), Sensors()
        for e in self.all:
            if isinstance(e, AnimaPainter): e.other = next((o for o in self.all if type(o) is Painter), None)
        self.leaving = None  # "restart" or "shutdown", once asked for
        self.cpu = Cpu()
        self.tunnel, self.link, self.guard = None, None, tunnel.Guard()
        self.talked = None  # the model to talk to that was used last, while others make pictures or songs
        self.engine = (self.engines or self.all)[0]  # the one used last
        self.pause = 0.0
        self.samples, self.waiting, self.turn = collections.deque(maxlen=900), collections.deque(), threading.Condition()
        self.revived, self.saved = collections.deque(maxlen=self.REVIVALS), pathlib.Path(args.keep_dir) / "settings.json"
        self.auto_restart = args.auto_restart
        if self.auto_restart is None:
            try: self.auto_restart = json.loads(self.saved.read_text("utf8")).get("auto_restart") is True
            except (OSError, ValueError, AttributeError): self.auto_restart = False
        self.max_temp = args.max_temp
        if self.max_temp is None:
            try: self.max_temp = min(110.0, max(0.0, float(json.loads(self.saved.read_text("utf8")).get("max_temp", 80))))
            except (OSError, ValueError, AttributeError, TypeError): self.max_temp = 80.0
        try: kept = dict(json.loads(self.saved.read_text("utf8")))
        except (OSError, ValueError, TypeError): kept = {}
        for key, low, high in (("reserve_ram", 2, 1024), ("reserve_vram", *VRAM_MARGIN)):
            v = kept.get(key)
            shared[key] = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and low <= v <= high else None
        keep = pathlib.Path(args.keep_dir or HERE.parent / "cache")
        self.folders = workspace.Folders(keep / "workspaces.json", keep / "undo", args.skills, args.workspace)
        own = HERE.parent / "python"  # the Python of a release
        self.cages = cage.Cages(keep / "cages", str(own) if (own / "python.exe").is_file() else None) if cage and not args.no_internet_tools else None
        if self.cages and not self.cages.ready(): self.cages = None
        self.programs = mcp_client.Programs(args.mcp or HERE.parent / "mcp.json", keep / "mcp-on.json")
        self.chats = None if args.no_save_chats else chats.Chats(keep / "chats")
        self.archive = archive.ChatArchive(args.archive_dir or keep / "archive", self.chats, keep, args.archive_pack_mib) if self.chats else None
        self.solids, self.tidying = solids.Shelf(keep / "solids"), threading.Lock()  # one repair at a time
        self.videos = videos.Shelf(keep / "videos")
        self.films = {}  # number of a video -> the wish to stop it, while it is made
        self.voices, self.speeches = speech.Voices(keep / "voices"), speech.Shelf(keep / "speech")
        self.mixer = mixer.Mixer()
        self.school = train.School(keep / "training")
        self.downloads = downloads.Downloads(args.models) if args.models else None
        if self.downloads: self.downloads.elsewhere = self.set_on_page
        self.memory = memory.Memory(str(pathlib.Path(args.keep_dir) / "memory"), args.memory_kb) if args.memory else None
        self.omni = omni.Omni(Engine(helper_args(args)), args.omni_device, self.sensors.free_gib, plain) if args.omni else None
        threading.Thread(target=self.sample, daemon=True).start()

    def set_on_page(self, var):
        """The path of a variable's file as the page's settings for pictures, songs, speech, 3D or video have it, or ''."""
        for e in self.engines:
            if isinstance(e, Maker) and (key := self.downloads.keys.get(e.name, {}).get(var)): return os.path.expandvars(str(getattr(e.options.args(), "model" if key == "file" else key, None) or ""))
        return ""

    @property
    def engines(self):
        """The models that can be used. An image, music or 3D model whose files are not all there is left out, until they are set on the page."""
        return [e for e in self.all if not isinstance(e, Maker) or e.set_up or e.enlarges or e.deepens or e.fills or e.state in ("loading", "ready", "unloading")]

    @property
    def engine(self): return self._engine

    @engine.setter
    def engine(self, e):
        self._engine = e
        if not isinstance(e, Maker): self.talked = e

    def talker(self):
        """The model for whoever wants to talk and names none: the one used last, also after a picture was made. None if there is none."""
        talk = [e for e in self.engines if not isinstance(e, Maker)]
        return self.talked if self.talked in talk else next(iter(talk), None)

    def studio(self, kind=Painter): return next(e for e in self.all if type(e) is kind)

    def pick(self, name):
        """The engine for the model a request names. With one model to talk to, any name will do."""
        name = str(name or "").removesuffix(QUIET)
        if not self.engines: raise ApiError(503, "there is no model on this computer yet: download one on the page, tab Downloads", "no_model")
        for e in self.engines:
            if name == e.name: return e
        for e in self.engines:
            if name and name == getattr(getattr(e, "args", None), "was", None): return e  # a name it had before
        if not name and isinstance(self.engine, Maker): return self.talker() or self.engine  # whoever names no model wants to talk
        if not name or len(self.engines) == 1: return self.engine
        if len(talk := [e for e in self.engines if not isinstance(e, Maker)]) == 1: return talk[0]
        raise ApiError(404, f"there is no model named {name}. There is: " + ", ".join(e.name for e in self.engines), "model_not_found")

    def painter(self, name):
        """The engine for a request for pictures. Without a name, the first that makes them."""
        found = sorted((e for e in self.engines if isinstance(e, Painter)), key=lambda e: not e.set_up)
        if not found: raise ApiError(501, "no image model is set up, so this server cannot make pictures: name its files on the page, under Image model", "no_image_model")
        return next((e for e in found if e.name == name), None) or (self.pick(name) if name and any(e.name == name for e in self.engines) else found[0])

    def surveyor(self):
        """The engine that makes depth maps."""
        found = [e for e in self.engines if isinstance(e, Painter) and e.deepens]
        if found: return min(found, key=lambda e: (e.state != "ready", not isinstance(e, AnimaPainter)))  # the one that runs, else Anima's, which can keep both in video memory
        raise ApiError(501, "depth maps need Depth Anything 3: name its file on the page, under Image model", "no_depth_model")

    def musician(self, name):
        """The engine for a request for a song."""
        found = [e for e in self.engines if isinstance(e, Musician)]
        if not found: raise ApiError(501, "no music model is set up, so this server cannot make songs: name its files on the page, under Audio model", "no_music_model")
        if name and (e := next((e for e in self.engines if e.name == name), None)) and e not in found: raise ApiError(400, f"{name} does not make music")
        return next((e for e in found if e.name == name), found[0])

    def speaker(self): return next((e for e in self.engines if isinstance(e, Speaker) and e.set_up), None)

    def cutter(self, e):
        """BiRefNet, if it is set up: it finds the object in pictures for the 3D engine e. It starts when it is called."""
        model = e and e.options.args().solid_cutter
        return cutouts.Cutter(model, e.environment()) if cutouts.ready(model) else None

    def space(self, leave):
        """Whether the card has room for the cutter. leave: idle models may be unloaded for it. Only with a turn in the line."""
        if self.sensors.free_gib() >= cutouts.NEEDS: return True
        if not leave: return False
        for o in sorted((o for o in self.engines if o.seat() == "card" and o.state == "ready"), key=lambda o: o.used):
            o.stop()
            for _ in self.emptied(o.name, lambda: time.sleep(0.2)): pass
            if self.sensors.free_gib() >= cutouts.NEEDS: return True
        return False

    def sculptor(self, name):
        """The engine for a request for a 3D model."""
        found = [e for e in self.engines if isinstance(e, Sculptor)]
        if not found: raise ApiError(501, "Pixal3D is not set up, so this server cannot make 3D models: name its files on the page, under 3D model", "no_3d_model")
        if name and (e := next((e for e in self.engines if e.name == name), None)) and e not in found: raise ApiError(400, f"{name} does not make 3D models")
        return next((e for e in found if e.name == name), found[0])

    def director(self, name):
        """The engine for a request for a video."""
        found = [e for e in self.engines if isinstance(e, Director) and e.set_up]
        if not found: raise ApiError(501, "LTX-2.5 is not set up, so this server cannot make videos: name its files on the page, under Video model", "no_video_model")
        if not shutil.which("ffmpeg"): raise ApiError(501, "making videos needs ffmpeg in the PATH", "no_ffmpeg")
        if name and (e := next((e for e in self.engines if e.name == name), None)) and e not in found: raise ApiError(400, f"{name} does not make videos")
        return next((e for e in found if e.name == name), found[0])

    def filler(self):
        """The engine that fills in frames."""
        if e := next((e for e in self.engines if isinstance(e, Director) and e.fills), None): return e
        raise ApiError(501, "filling in frames needs FILM: name its file (film_net_fp16) on the page, under Video model", "no_filler")

    def film(self, e, number, r, order=None):
        """Makes a video in the background. Nobody has to wait for it: how far it is stands in self.videos."""
        halt = self.films[number] = threading.Event()
        gone, shelf = halt.is_set, self.videos
        rec = {"id": number + "-" + uuid.uuid4().hex[:6], "t": time.time(), "path": "/v1/videos", "state": "queued", "model": e.name, "stream": False, "tools": 0, "input": json.dumps(shelf.about(number), ensure_ascii=False, indent=1)[:400000], "output": ""}
        self.records.append(rec)

        def work():
            film, done = videos.Film(shelf.folder / number, videos.shown(r)), None
            run = self.generate(e, lambda: (order or (r, shelf.words(r["prompt"], e.readers()), shelf.kept(number)), {"max": 1}, None), gone, rec)
            try:
                for m in run:
                    if m["ev"] == "step": shelf.note(number, progress=videos.progress(m, r.get("fill", 1)), part=m["part"], **({} if shelf.about(number)["status"] == "in_progress" else {"status": "in_progress"}))
                    elif m["ev"] == "sound": film.hear(m["pcm"])
                    elif m["ev"] == "frame": film.add(m["at"], m["rgb"])
                    elif m["ev"] == "done": done = m
                if done:
                    film.finish()
                    a = shelf.end(number, status="completed", progress=100, part=None, vram_gib=done["vram_gib"], timings={k: v for k, v in done.items() if k.endswith("_s")} | {"seconds": done["seconds"]})
                    rec.update(state="completed", output=json.dumps(videos.public(a), ensure_ascii=False, indent=1))
                else:
                    rec["state"] = "cancelled"
                    shelf.end(number, status="stopped", error=getattr(halt, "why", "it was stopped"))
            except ApiError as x:
                off = hasattr(halt, "why") or bool(self.leaving)
                rec.update(state="cancelled" if off else "failed", error=x.message)
                shelf.end(number, status="stopped" if off else "failed", error="the server was closed" if off else x.message)
            except Exception as x:
                why = f"the video could not be written: {x}" if isinstance(x, OSError) else f"{type(x).__name__}: {x}"
                rec.update(state="failed", error=why)
                try: shelf.end(number, status="failed", error=why)
                except OSError: shelf.live.pop(number, None)
            finally:
                run.close()
                film.stop()
                self.films.pop(number, None)
                rec["ended"] = time.time()
        threading.Thread(target=work, daemon=True).start()

    SONGS = 6  # the newest songs stay in memory, for the page and for other formats

    def keep_song(self, song):
        self.songs[song["id"]] = song
        while len(self.songs) > self.SONGS: self.songs.pop(next(iter(self.songs)), None)

    def report(self):
        """What a relay is told about this computer."""
        reset = any(o.state == "failed" and RESET in o.error for o in self.engines)
        return {"model": self.engine.name, "state": self.engine.state, "waiting": len(self.waiting), "omni": bool(self.omni), "resumes": True,
                "models": [{"id": e.name, "state": e.state, "context": e.args.context, "vision": bool("image" in e.takes or self.omni), "usable": not self.leaving and (e.state == "ready" or not (reset or e.state == "failed" or (e.held and e.state == "stopped")))} for e in self.engines]}

    REVIVALS, SPAN = 3, 600  # with auto_restart: at most 3 restarts in 10 minutes. Many driver restarts in a row can freeze the machine
    SETTLE = 5  # seconds that the graphics driver gets to come back

    def set_auto_restart(self, on):
        self.auto_restart = on
        self.keep_settings()

    def set_max_temp(self, t):
        self.max_temp = t
        self.keep_settings()

    def set_reserve(self, key, v):
        """For the models that are loaded from now on. None: the usual 5 GB of system RAM, or 1,024 MiB of video memory."""
        shared[key] = v
        self.keep_settings()

    def keep_settings(self):
        journal("auto restart", "on" if self.auto_restart else "off", "| slow down at", f"{self.max_temp:g} C" if self.max_temp else "never")
        try:
            self.saved.parent.mkdir(parents=True, exist_ok=True)
            self.saved.write_text(json.dumps({"auto_restart": self.auto_restart, "max_temp": self.max_temp, "reserve_ram": shared["reserve_ram"], "reserve_vram": shared["reserve_vram"]}), "utf8")
        except OSError as x: raise ApiError(500, f"the setting holds until the server stops, but could not be saved: {x}")

    def revive(self):
        """After a crash, with auto_restart: may the engines start again? If so, forgets the failure. Only the request at work calls this."""
        bad = [e for e in self.engines if e.state == "failed" and e.broke]
        if not self.auto_restart or not bad: return False
        now = time.time()
        if len(self.revived) == self.REVIVALS and now - self.revived[0] < self.SPAN:
            journal("no auto restart:", self.REVIVALS, "in the last", self.SPAN // 60, "minutes already")
            return False
        self.revived.append(now)
        for e in bad:
            print(f"[{e.name}] crashed, starting it again", file=sys.stderr, flush=True)
            journal(e.name, "auto restart", len(self.revived))
            with e.lock: e.state, e.error, e.broke = "stopped", "", False
        return True

    PATIENCE = 60  # seconds that a request may be passed by others whose model is already loaded

    def may_start(self, me):
        """Is it this request's turn? The first in line, and with it those for the same model as long as that has places free. Those at work stand in
        front of the line. Call with self.turn held."""
        if self.waiting[0] is me:
            me.works = True
            return True
        busy = [w for w in self.waiting if w.works]
        if not me.e or not busy or me.e.state != "ready" or len(busy) >= me.e.places() or any(w.e is not me.e for w in busy): return False
        ahead = [w for w in itertools.takewhile(lambda w: w is not me, self.waiting) if not w.works]
        if any(not w.e or w.e.state == "ready" or time.time() - w.t > self.PATIENCE for w in ahead): return False  # they would go first
        self.waiting.remove(me)
        self.waiting.insert(len(busy), me)
        me.works = True
        return True

    def leave(self, me):
        """Takes a request out of the line. If it had its turn, the next one is chosen: requests for the loaded model go first, in the order they
        came, so that a swap happens once and not for every request. Then the model asked for first. waiting[0] is always the one at work."""
        with self.turn:
            had = self.waiting[0] is me
            self.waiting.remove(me)
            if had and self.waiting:
                old = self.waiting[0]
                if old.e and old.e.state != "ready" and time.time() - old.t < self.PATIENCE:
                    if near := next((w for w in self.waiting if w.e and w.e.state == "ready"), None):
                        self.waiting.remove(near)
                        self.waiting.appendleft(near)
            self.turn.notify_all()

    @contextlib.contextmanager
    def helper(self):
        """The omni model, to use at once when it runs on the CPU or the graphics unit inside it. On the card it takes turns with the replies."""
        if not self.omni: raise ApiError(501, "no omni model is set up, so this server cannot hear or speak", "no_omni")
        if self.omni.running() and self.omni.where != "gpu":
            yield self.omni
            return
        with self.line(): yield self.omni

    @contextlib.contextmanager
    def line(self):
        """Waits for a turn and keeps it: nothing else uses the engines meanwhile."""
        me = types.SimpleNamespace(e=None, t=time.time(), works=False)
        with self.turn: self.waiting.append(me)
        try:
            with self.turn:
                while self.waiting[0] is not me:
                    self.check_leaving()
                    self.turn.wait(0.5)
            yield
        finally: self.leave(me)

    @contextlib.contextmanager
    def card(self, gone):
        """The whole card for a training, after the work that is in the line. Yields a function that says whether someone else is waiting. The models on the card are unloaded."""
        me = types.SimpleNamespace(e=None, t=time.time(), works=False)
        with self.turn: self.waiting.append(me)
        try:
            while True:
                with self.turn:
                    first = self.may_start(me)
                    if not first and not gone() and not self.leaving: self.turn.wait(0.5)
                if first or gone() or self.leaving: break
            if first and not gone() and not self.leaving:
                for o in [o for o in self.engines if o.seat() == "card" and o.state == "ready"]:
                    o.stop()
                    for _ in self.emptied(o.name, lambda: time.sleep(0.2)): pass
                if self.omni and self.omni.running() and self.omni.where == "gpu": self.omni.stop()
            if self.leaving: raise RuntimeError("the server was closed")
            yield lambda: len(self.waiting) > 1 or bool(self.leaving)
        finally: self.leave(me)

    def busy(self):
        """Whether anyone uses the engines or waits for them."""
        return bool(self.waiting)

    def surroundings(self):
        """What a program for the card needs in its environment."""
        return self.studio().environment() | {"B4A_DEVICE": "arc"}

    def check_leaving(self):
        if self.leaving: raise ApiError(503, "the server is " + ("restarting: try again in a moment" if self.leaving == "restart" else "shutting down"), "server_" + self.leaving)

    def restart_engine(self, e):
        """Saves the conversations of a loaded model, starts its engine again and loads them again. The reply at work ends first; those in line wait."""
        def work():
            try:
                with self.line():
                    if e.state != "ready": return
                    journal(e.name, "restart asked for")
                    since = time.time()
                    e.stop()
                    if e.state == "failed": return
                    e.resume = since
                    e.start()
                    while e.state == "loading": time.sleep(0.2)
            except ApiError as x: print(x.message, file=sys.stderr, flush=True)
        if e.state != "ready": raise e.down()
        threading.Thread(target=work, daemon=True).start()

    def reload_engine(self, e):
        """Loads a model with the settings it has now: at once, or after the reply at work if it is loaded already."""
        def work():
            try:
                with self.line():
                    if e.state == "ready":
                        journal(e.name, "reload asked for")
                        since = time.time()
                        e.stop()
                        if e.state == "failed": return
                        e.resume = since
            except ApiError as x: return print(x.message, file=sys.stderr, flush=True)
            self.load(e)
        self.check_leaving()
        threading.Thread(target=work, daemon=True).start()

    def exit(self, how):
        """Ends the server in order, after the reply at work. how: restart or shutdown. close() then has every model save its conversations."""
        def work():
            try:
                with self.line():
                    self.leaving = how
                    with self.turn: self.turn.notify_all()
                    self.web.shutdown()
            except ApiError: pass  # someone else was first
        self.check_leaving()
        for halt in list(self.films.values()):  # a video takes minutes, and can go on from its latents later
            halt.why = "the server was closed"
            halt.set()
        threading.Thread(target=work, daemon=True).start()

    def generate(self, e, build, gone, rec, go_on=None, prepare=None):
        """Waits for its turn, loads the model if needed, and yields the events of one reply. The GPU does one reply at a time; leave()
        says in which order. build() makes the prompt, once the model is there. Without it the model is only loaded. go_on: the text and the
        number of tokens of a reply that another computer began. prepare(): a generator of work to do before the prompt is made, with the model there."""
        beat = time.time()
        me = types.SimpleNamespace(e=e, t=beat, works=False)
        with self.turn: self.waiting.append(me)
        try:
            while True:
                with self.turn:
                    if not self.may_start(me): self.turn.wait(0.5)
                    self.check_leaving()
                    first = me.works or self.may_start(me)
                if gone(): return
                if first: break
                if time.time() - beat > 8:
                    beat = time.time()
                    yield {"ev": "beat"}
            (said, made), job, again, more, before = go_on or ("", 0), None, False, False, None
            while True:
                try:
                    for _ in self.bring(e, rec, build is None):
                        if gone(): return
                        if time.time() - beat > 8:
                            beat = time.time()
                            yield {"ev": "beat"}
                    self.engine, e.used = e, time.time()
                    journal(e.name, "request goes on," if again or more else "request begins," if build else "loaded by hand,", len(self.waiting) - 1, "waiting")
                    if not build: return
                    if prepare and not job:
                        for _ in prepare():
                            if gone(): return
                            if time.time() - beat > 5:
                                beat = time.time()
                                yield {"ev": "beat"}
                        if gone(): return
                    job = job or build()
                    (text, p, seen), up = job, e.higher() if isinstance(e, Engine) else None
                    if "temperature" in p: p = p | {"raise": bool(up)}  # at the highest count the engine ends the circle itself
                    # After a crash the reply so far becomes part of the prompt, and the model goes on from there.
                    for m in e.generate(text + said if said else text, dict(p, max=max(1, p["max"] - made)) if made else p, seen, gone, rec):
                        if m["ev"] in ("text", "end"): said += m["text"]
                        if m["ev"] == "end" and m["reason"] == "loops":
                            if m["text"]: yield {"ev": "text", "n": 0, "text": m["text"]}
                            break
                        if m["ev"] == "text": made += m["n"]
                        elif m["ev"] == "start" and (again or more) and before: rec["prompt"], rec["cached"] = before, min(before, rec["cached"])
                        elif m["ev"] == "start" and go_on: rec["prompt"], rec["cached"] = max(1, rec["prompt"] - go_on[1]), min(rec["cached"], max(1, rec["prompt"] - go_on[1]))
                        elif m["ev"] == "end" and (again or more or go_on): m["made"] = made
                        yield m
                    else: return
                    # It went in circles. With one loop more it goes on from where the first copy of the passage ended: the other copies would only draw it back in.
                    more, before, said = True, before or rec.get("prompt"), self.unrepeat(said)
                    job = (text, dict(p, cold=False), seen)
                    rec["state"], rec["loops"], e.raised = "restarting", up, up
                    journal(e.name, "reply goes in circles after", made, "tokens, going on with", up, "loops")
                    yield {"ev": "loops", "n": up}
                    since, t = time.time(), threading.Thread(target=e.stop)
                    t.start()
                    while t.is_alive():
                        t.join(0.2)
                        if time.time() - beat > 8:
                            beat = time.time()
                            yield {"ev": "beat"}
                    if e.state == "failed": raise e.down()
                    e.resume = since
                except ApiError as x:
                    if again or gone() or (job and made >= job[1]["max"]): raise
                    with self.turn: beside = self.waiting[0] is not me
                    if beside and x.status >= 500:  # several were at work: the first in line starts the model again, and the others join it
                        me.works = False
                        while not me.works:
                            if gone(): return
                            with self.turn:
                                if not self.may_start(me): self.turn.wait(0.5)
                                self.check_leaving()
                            if time.time() - beat > 8:
                                beat = time.time()
                                yield {"ev": "beat"}
                        if e.state == "ready":
                            again, before = True, rec.get("prompt")
                            continue
                    if not self.revive(): raise
                    again, before = True, rec.get("prompt")
                    rec["state"], rec["restarted"] = "restarting", True
                    end = time.time() + self.SETTLE
                    while time.time() < end:
                        time.sleep(0.2)
                        if gone(): return
        finally:
            journal(e.name, "request ends:", " ".join(f"{k} {rec[k]}" for k in ("state", "prompt", "cached", "made") if k in rec))
            self.leave(me)

    def hand_over(self, b):
        """Has the model that knows a chat write its context to a file: (the file or None, is it only for the archive, the tokens it knows, the model's name)."""
        e, end, least = self.pick(b.get("model")), None, 0
        if type(e) is not Engine or not e.args.keep_gib: return None, False, 0, e.name
        def build():
            text, think, tools, images = self.prompt(b, e)
            told = [m for m in b["messages"] if isinstance(m, dict) and m.get("role") in ("system", "developer")]
            other = self.prompt(b | {"messages": told + [{"role": "user", "content": "\u00b7"}]}, e)[0]; same = len(os.path.commonprefix([text, other]))
            return text, self.sampling(b, e) | {"max": e.count(text[:same]) if same else 1, "keep": True, "cold": False}, images
        for m in self.generate(e, build, lambda: False, {"state": "archiving"}):
            if m["ev"] == "end": end = m
        if not end or end["reason"] != "kept": raise ApiError(500, "the engine did not hand over this chat's context")
        path = bytes.fromhex(end["file"]).decode("utf8")
        return path or None, bool(end["made"]), end["kept"], e.name

    def beside(self, e, build, gone, rec):
        """The events of a reply that does not wait for the one at work: a copy of the model answers from the same context, while the reply at work
        stands still. Only for the chat page, and only while the model is loaded and nobody else has the turn. Keeps the model from being unloaded."""
        me = types.SimpleNamespace(e=e, t=time.time(), works=True)
        with self.turn:
            self.check_leaving()
            if isinstance(e, (Guest, Maker)) or e.state != "ready" or self.waiting and self.waiting[0].e is not e: raise ApiError(409, "the model cannot answer beside its work just now", "not_beside")
            self.waiting.insert(1 if self.waiting else 0, me)
        try:
            text, p, seen = build()
            journal(e.name, "answers beside its work")
            yield from e.generate(text, p | {"aside": True}, seen, gone, rec)
        finally: self.leave(me)

    @staticmethod
    def unrepeat(said):
        """A reply that ended in a passage it had said before, cut back to the first time. Its last words stay the same, so what comes next still joins on."""
        start = max(said.rfind(x) + len(x) for x in ("think>", "think:opensource>", "THINK]") if x in said) if any(x in said for x in ("think>", "think:opensource>", "THINK]")) else 0
        for n in (80, 40, 24):
            tail = said[-n:]
            if len(said) - start > 2 * n and (at := said.find(tail, start)) >= 0 and at + n < len(said):
                return said if re.search(r"<\W?(tool_call|function|parameter)", said[at + n:]) else said[:at + n]
        return said

    def lower(self, e):
        """The model has finished its answer by itself: back to the number of loops that was chosen, before the next request."""
        def work():
            try:
                with self.line():
                    if e.raised or e.state != "ready" or e.args == e.wanted(): return
                    journal(e.name, "back to the chosen number of loops")
                    since = time.time()
                    e.stop()
                    if e.state == "failed": return
                    e.resume = since
                    e.start()
                    while e.state == "loading": time.sleep(0.2)
            except ApiError as x: print(x.message, file=sys.stderr, flush=True)
        if not e.raised: return
        e.raised = None
        threading.Thread(target=work, daemon=True).start()

    def room(self, b, e):
        """How many tokens a prompt may have, so that a reply still fits."""
        most = self.sampling(b, e)["max"]
        return e.args.context - (min(most, max(2048, e.args.context // 8)) if most < e.args.context else max(2048, e.args.context // 8)) - 1024

    AHEAD, CALM = 0.75, 3  # notes are written ahead from this share of the room on, when no request has come for so many seconds

    def think_ahead(self, b, e, rec):
        """After a reply: if the conversation will soon outgrow the context, the notes on its older half are written now, while nobody waits, and the
        new, shorter prompt is read. A request that arrives meanwhile goes first, and then finds things as they were."""
        if rec["prompt"] + rec.get("made", 0) < self.AHEAD * self.room(b, e): return

        def work():
            end = time.time() + self.CALM
            while time.time() < end:
                if self.waiting or self.leaving: return  # the next request sees to it
                time.sleep(0.1)
            try:
                with self.line():
                    gone, did, began = lambda: len(self.waiting) > 1 or bool(self.leaving), {}, time.time()
                    if e.state != "ready": return
                    for _ in self.remember(b, e, gone, did, self.AHEAD):
                        if gone(): return journal(e.name, "memory: notes put off, a request came")
                    if gone() or not did["memory"]["dropped"]: return
                    text, _, _, images = self.prompt(b, e)
                    for _ in e.generate(text, self.sampling(b, e) | {"max": 1, "cold": False}, images, gone, {}): pass
                    journal(e.name, "memory: ready ahead of the next request after", round(time.time() - began, 1), "s")
            except ApiError as x: journal(e.name, "memory: not ahead,", x.message)
        threading.Thread(target=work, daemon=True).start()

    def remember(self, b, e, gone, rec, ahead=None):
        """Lets a conversation that no longer fits go on: see memory.py. Changes b's messages; the requests of the client stay as they are.
        ahead: begin at this share of the room, not only when it is full."""
        p = self.sampling(b, e)
        room = self.room(b, e)
        goal = int(ahead * room) if ahead else room

        def size(messages):
            text, _, _, images = self.prompt(dict(b, messages=messages), e)
            most = len(text.encode("utf8", "replace")) + len(images) * e.args.image_tokens
            return most if most <= goal else len(images) * e.args.image_tokens + e.count(text)

        def write(messages, question):
            """The model's own notes. The prompt starts as the last one did, so most of it is still in the engine's cache."""
            messages = list(messages)
            if e.mistral and messages and messages[-1].get("role") == "user": messages[-1] = memory.add_text(messages[-1], "\n\n" + question)
            else: messages.append({"role": "user", "content": question})
            asked, was = dict(b, messages=messages), rec.get("state")
            loud, thinks, _, images = self.prompt(asked, e)
            quiet = self.prompt(asked | {"chat_template_kwargs": (b.get("chat_template_kwargs") or {}) | {"enable_thinking": False}}, e)[0] if thinks else loud
            same = len(os.path.commonprefix([loud, quiet]))
            text = quiet if same > 0.9 * min(len(loud), len(quiet)) else loud  # where the template says at the very start how much to think, a change would cost the cache
            if text is loud and e.muse: text += " to=user<|message|>"
            if text is loud and e.ink: text += InkParser.OPEN
            did, said, began = {}, "", time.time()
            try:
                for m in e.generate(text, p | {"max": min(2400, max(1000, room // 12)), "temperature": 0, "presence": 0, "frequency": 0, "cold": False}, images, gone, did):
                    if m["ev"] in ("text", "end"): said += m["text"]
                    rec["state"] = "remembering"
                    yield
            except ApiError as x:
                if e.state != "ready": raise
                journal(e.name, "memory: no notes,", x.message)
            rec["state"] = was
            if gone(): yield  # half a note is none: the caller ends this here
            journal(e.name, "memory: notes in", round(time.time() - began, 1), "s, prompt", did.get("prompt"), "cached", did.get("cached"), "written", did.get("made", 0))
            return said.rsplit("</think>", 1)[-1]

        b["messages"], rec["memory"] = yield from self.memory.prepare(b, size, write, room, goal)
        if rec["memory"]["dropped"]: journal(e.name, "memory:", json.dumps(rec["memory"]))

    def bring(self, e, rec, asked):
        """Loads e, and unloads others when they do not fit beside it, the one used longest ago first. Yields while it waits.
        A model on the graphics unit inside the processor (igpu) and one on the graphics card do not get in each other's way.
        asked: a person pressed Load, so a model that failed or was unloaded by hand may start again."""
        def pause():
            time.sleep(0.2)
            return None
        while e.state == "unloading": yield pause()
        if e.state == "ready": return
        e.settle()  # it may be meant for other hardware now, and so have others in its way
        if not asked:
            if e.state == "failed" or (e.held and e.state == "stopped"): raise e.down()
            if any(o.state == "failed" and RESET in o.error for o in self.engines): raise ApiError(503, "no model is loaded automatically after a graphics driver restart: check the machine, then load one by hand", "engine_failed")
        rec["state"], self.engine = "loading", e
        if self.omni and self.omni.device == "gpu":  # first, so that the model sizes itself around it
            try: self.omni.start()
            except omni.OmniError as x: print(x, file=sys.stderr, flush=True)
        elif self.omni and self.omni.where == "gpu": self.omni.stop()  # it comes back when needed, where there is room then
        freed = time.time() - max((o.over for o in self.all), default=0) < 10  # a model has just ended: Windows takes its memory back a moment after that
        while e.state != "loading":
            others = sorted((o for o in self.engines if o is not e and o.seat() == e.seat() and o.state in ("loading", "ready", "unloading")), key=lambda o: o.used)
            if any(o.state != "ready" for o in others): yield pause()
            elif not others or (e.args.vram_gib and self.sensors.free_gib() >= e.args.vram_gib + (e.margin() or 1024) / 1024):
                if freed: yield from self.emptied(e.name, pause)
                e.start()
                break
            else:
                freed = True
                t = threading.Thread(target=others[0].stop)
                t.start()
                while t.is_alive(): yield pause()
                if others[0].state == "failed" and RESET in others[0].error: raise others[0].down()
        while e.state == "loading": yield pause()
        beside = [o for o in self.engines if o is not e and o.seat() == e.seat() and o.state == "ready"]
        if e.state == "failed" and beside and RESET not in e.error:  # it did not fit beside the others after all
            for o in beside:
                t = threading.Thread(target=o.stop)
                t.start()
                while t.is_alive(): yield pause()
            yield from self.emptied(e.name, pause)
            e.start()
            while e.state == "loading": yield pause()
        if e.state != "ready": raise e.down()

    def emptied(self, name, pause, quiet=1.0, most=15.0):
        """Waits until the memory of a model that has just ended is free again: until neither video memory nor RAM has grown for a moment."""
        began = since = time.time()
        first = best = (self.sensors.free_gib(), free_ram_gib())
        while time.time() - since < quiet and time.time() - began < most:
            yield pause()
            now = self.sensors.free_gib(), free_ram_gib()
            if now[0] > best[0] + 0.05 or now[1] > best[1] + 0.25: since = time.time()
            best = tuple(map(max, best, now))
        journal(name, f"memory before loading: {best[0]:.2f} GiB of VRAM and {best[1]:.1f} GiB of RAM free, {best[0] - first[0]:.2f} and {best[1] - first[1]:.1f} of them came back while waiting {time.time() - began:.1f} s")

    def load(self, e):
        def work():
            try:
                for _ in self.generate(e, None, lambda: False, {}): pass
            except ApiError as x: print(x.message, file=sys.stderr, flush=True)
        threading.Thread(target=work, daemon=True).start()

    def close(self):
        self.was_ready = self.engine.state == "ready"
        for halt in list(self.films.values()):
            halt.why = "the server was closed"
            halt.set()
        self.school.close()
        if self.downloads: self.downloads.close()  # paused: they go on where they were
        ts = [threading.Thread(target=self.programs.close), *(threading.Thread(target=e.stop) for e in (*self.engines, *([self.omni] if self.omni else [])))]
        for t in ts: t.start()
        for t in ts: t.join()

    def sample(self):
        w0, t0 = 0, time.time()
        while True:
            time.sleep(1)
            t, w = time.time(), sum(e.write_total for e in self.engines)
            s = {"t": round(t, 2), "read": round(max((e.read_rate for e in self.engines), default=0), 1), "write": round((w - w0) / (t - t0), 1)}
            try: s.update(self.sensors.read())
            except OSError: pass
            try: s.update(self.cpu.read([e.proc.pid for e in self.engines if e.proc and e.proc.poll() is None]))
            except (OSError, AttributeError, ValueError): pass
            self.cool(s)
            self.samples.append(s)
            w0, t0 = w, t

    def cool(self, s):
        """Near --max-temp the engine pauses after every step, longer while the card stays hot, and not at all once it has cooled by 4 degrees."""
        t, limit = s.get("temp_c"), self.max_temp
        if t is None: return
        if not limit: self.pause = 0.0
        elif t >= limit - 1: self.pause = min(3000, self.pause * 1.4 + (20 if t < limit else 100))
        elif t < limit - 4: self.pause = self.pause * 0.6 if self.pause > 15 else 0
        if self.pause: s["pause_ms"] = round(self.pause)
        self.school.slow(round(self.pause))
        for e in self.engines:
            if isinstance(e, Guest) or e.state != "ready" or e.paced == round(self.pause): continue
            if not e.paced: print(f"the card is at {t:.0f} C: slowing down", file=sys.stderr, flush=True)
            e.paced = round(self.pause)
            try: e.send(b"pace %d\n" % e.paced)
            except (OSError, ValueError): pass

    def number(self, b, key, default, lo, hi):
        v = default if b.get(key) is None else b[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi: raise ApiError(400, f"{key} must be a number from {lo} to {hi}")
        return v

    def sampling(self, b, e):
        i, a, n = e.info, e.args, self.number
        most = b.get("max_completion_tokens") if b.get("max_completion_tokens") is not None else b.get("max_tokens")
        if most is not None and (isinstance(most, bool) or not isinstance(most, int)): raise ApiError(400, "max_tokens must be a whole number")
        if b.get("n") not in (None, 1): raise ApiError(400, "n must be 1")
        if b.get("logprobs") or b.get("logit_bias"): raise ApiError(400, "logprobs and logit_bias are not supported")
        if (b.get("response_format") or {}).get("type", "text") != "text": raise ApiError(400, "response_format is not supported: ask for JSON in the prompt, or use a tool")
        seed = b.get("seed")
        return {"cold": b.get("cache_prompt") is False, "max": a.context if most is None or most <= 0 else min(most, a.context), "seed": random.getrandbits(63) if not isinstance(seed, int) or seed < 0 else seed & (1 << 63) - 1,
                "temperature": n(b, "temperature", a.temp if a.temp is not None else i.get("temperature", 1), 0, 5), "top_p": n(b, "top_p", i.get("top_p", 0.95), 0, 1), "top_k": int(n(b, "top_k", i.get("top_k", 20), -1, 1 << 30)),
                "min_p": n(b, "min_p", i.get("min_p", 0), 0, 1), "presence": n(b, "presence_penalty", 0, -2, 2), "frequency": n(b, "frequency_penalty", 0, -2, 2)}

    def stops(self, b):
        s = b.get("stop")
        s = [s] if isinstance(s, str) else s or []
        if not isinstance(s, list) or not all(isinstance(x, str) for x in s) or len(s) > 16: raise ApiError(400, "stop must be text, or up to 16 texts")
        return s

    def began(self, told):
        """When a conversation began, for templates that name the date at the top of the prompt: a new day must not make the engine read all of it again."""
        first = next((i for i, m in enumerate(told) if m.get("role") == "user"), len(told) - 1)
        key, now = hashlib.sha256(json.dumps(told[:first + 1], sort_keys=True, default=str).encode("utf8", "replace")).digest(), time.time()
        for k in [k for k, (_, used) in list(self.days.items()) if now - used > 6 * 3600]: self.days.pop(k, None)
        t = self.days[key][0] if key in self.days and any(m.get("role") == "assistant" for m in told) else datetime.datetime.now()
        self.days[key] = t, now
        return t

    def prompt(self, b, e, check=False):
        if e.template is None: raise e.down()
        tools = b.get("tools") or []
        if not isinstance(tools, list) or not all(isinstance(t, dict) and isinstance(t.get("function"), dict) and isinstance(t["function"].get("name"), str) for t in tools): raise ApiError(400, "tools must be a list of functions with names")
        if b.get("tool_choice") == "none": tools = []
        kw = b.get("chat_template_kwargs")
        kw = kw if isinstance(kw, dict) else {}
        think = kw.get("enable_thinking")
        if think is None: think = not e.args.no_think and b.get("reasoning_effort") not in ("none", "minimal") and not str(b.get("model", "")).endswith(QUIET)
        if not e.thinks: think = False  # whatever was asked: its answer would be taken for thinking
        more = {"preserve_thinking": True} if kw.get("preserve_thinking") else {}
        if e.ink: more["reasoning_effort"] = b.get("reasoning_effort") if think and b.get("reasoning_effort") in ("minimal", "low", "medium", "high", "xhigh", "max") else 0.9 if think else "none"
        if e.efforts and think and (much := {"low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh"}.get(str(b.get("reasoning_effort")))): more["reasoning_effort"] = much  # Qwen4
        if e.tags: more["reasoning_effort"] = "no_think" if not think else "max" if b.get("reasoning_effort") in ("xhigh", "max") else "high"  # Hy4
        if e.muse: more["bos_token"], more["reasoning_effort"] = "<|begin_of_text|>", "low" if not think else {"minimal": "low", "low": "low", "medium": "medium", "high": "high"}.get(str(b.get("reasoning_effort")), "xhigh")
        if e.mistral: more |= {"bos_token": "<s>", "eos_token": "</s>", "reasoning_effort": {"minimal": "low", "low": "low", "xhigh": "max", "max": "max"}.get(str(b.get("reasoning_effort")), "high") if think else "low"}
        if e.dsml: more["bos_token"] = "<\uff5cbegin\u2581of\u2581sentence\uff5c>"
        if mark := start_mark(e): more["bos_token"] = mark
        see = Media(e, self.omni, check)
        if isinstance(e, Guest):  # llama-server has the template. It wants the arguments of tool calls as text
            told = clean_messages(b.get("messages"), see)
            for m in told:
                for c in m.get("tool_calls", ()): c["type"], c["function"]["arguments"] = "function", json.dumps(c["function"]["arguments"], ensure_ascii=False)
            if e.takes == {"audio"} and len(told) == 1 and isinstance(told[0]["content"], list) and [x["type"] for x in told[0]["content"]] == ["input_audio"]: told.insert(0, {"role": "system", "content": "Perform ASR."})  # LFM3-Audio: a recording and nothing else
            return {"messages": told, "stop": self.stops(b), "chat_template_kwargs": {"enable_thinking": bool(think)}} | ({"tools": tools} if tools else {}), bool(think), tools, []
        told = clean_messages(b.get("messages"), see)
        if e.takes == {"audio"} and len(told) == 1 and isinstance(told[0]["content"], list) and [x["type"] for x in told[0]["content"]] == ["audio"]: told.insert(0, {"role": "system", "content": "Perform ASR."})  # LFM3-Audio: a recording and nothing else
        day = self.began(told)
        render = lambda told: e.template.render(strftime_now=day.strftime, messages=plain(told, e.mistral), tools=plain(tools, e.mistral) or None, add_generation_prompt=True, enable_thinking=bool(think), **more)
        if any(m["role"] == "tool" and isinstance(m["content"], list) for m in told) and not tools_show(render): told = pictures_after(told)
        try: text = render(told)
        except jinja2.TemplateError as x: raise ApiError(400, f"the chat template rejected these messages: {x}")
        if e.tags == "": text = text.replace("<|image_pad|><|vision_end|>", "<|image_pad|><|vision_end|>\n")  # Ling's own processor does this
        if e.ink and not think and not tools: text += InkParser.OPEN  # it thinks even at effort 0, unless its text has already begun
        if e.muse: text = text.replace("<|patch|>", "<|image_start|><|patch|><|image_end|>")
        if e.muse and not think and not tools: text += " to=user<|message|>"  # with tools it has to choose whom it speaks to, and thinks briefly
        if e.mistral and not think: text += "[THINK][/THINK]"  # its lowest effort still thinks
        if e.args.open_think and not text.endswith("</think>\n\n"): text += "<think>" if think else "<think>\n\n</think>\n\n"  # its template leaves that to the model
        return text, bool(think), tools, see.images


class Handler(BaseHTTPRequestHandler):
    protocol_version, server_version, sys_version = "HTTP/1.1", "balrog4arc", ""
    app: App = None
    streaming = outside = relayed = False

    def log_message(self, *a): pass

    def reply(self, status, body, kind="application/json", extra=()):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf8", "replace")
        self.send_response(status)
        for k, v in (("Content-Type", kind), ("Content-Length", str(len(data))), ("X-Content-Type-Options", "nosniff"), ("Cache-Control", "no-store"), *extra): self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def allowed(self, path):
        """Keeps other web sites open in the same browser away from the server."""
        a, host = self.app.args, self.headers.get("Host", "")
        local = {"127.0.0.1", "localhost", "::1"}
        self.relayed = self.outside = False
        if mark := self.headers.get(link.MARK):  # from a relay: it has checked who is asking
            if not self.app.link or not hmac.compare_digest(mark.encode("utf8", "replace"), self.app.link.secret.encode()) or path not in relay.PASSED: raise ApiError(403, "not allowed through a relay")
            self.relayed = self.outside = True
            return
        out = self.app.tunnel.about() if self.app.tunnel else None
        self.outside = bool(out) and tunnel.through(self.headers, host, out)
        if self.outside:
            if host.lower() != out["host"]: raise ApiError(403, "unexpected Host header")
        elif a.host in local and urlsplit("//" + host).hostname not in local: raise ApiError(403, "unexpected Host header")
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != host: raise ApiError(403, "requests from other web sites are not allowed")
        if a.api_key and path.startswith(("/v1/", "/api/", "/chat/", "/completions", "/models")):
            given = self.headers.get("Authorization", "").strip().removeprefix("Bearer ").strip()
            who = self.headers.get("Cf-Connecting-Ip", "") if self.outside else None
            right = hmac.compare_digest(given.encode("utf8", "replace"), a.api_key.encode())
            if self.outside and self.app.guard.full(who): raise ApiError(429, "too many wrong API keys: wait a minute", "rate_limited")
            if not right:
                if self.outside and given: self.app.guard.miss(who, given)
                raise ApiError(401, "wrong or missing API key", "invalid_api_key")
        if self.outside and path.startswith("/api/tools/") and not self.app.cages: raise ApiError(403, "the workspace cannot be used through the tunnel")

    def gone(self):
        if self.tape:
            if self.here and self.hung_up(): self.leave_tape()
            return self.tape.gone()
        return self.hung_up()

    def leave_tape(self):
        """The connection is gone, the reply goes on."""
        if self.here: self.tape.listen(-1)
        self.here, self.close_connection = False, True

    def hung_up(self):
        try: return bool(select.select([self.connection], [], [], 0)[0]) and self.connection.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError): return True

    def handle_one(self, fn):
        self.streaming, self.tape, self.here = False, None, True
        try:
            path = urlsplit(self.path).path
            self.allowed(path)
            fn(path)
            return
        except ApiError as x: status, body = x.status, x.body()
        except (ConnectionError, TimeoutError):
            self.close_connection = True
            if self.tape: self.tape.close()
            return
        except Exception as x:
            print(f"server error: {type(x).__name__}: {x}", file=sys.stderr, flush=True)
            status, body = 500, ApiError(500, "internal server error").body()
        self.close_connection = True
        try:
            if self.streaming:
                self.event(body)
                self.finish_stream()
            else: self.reply(status, body, extra=(("Connection", "close"),))
        except OSError: pass

    def do_GET(self): self.handle_one(self.get)
    def do_POST(self): self.handle_one(self.post)

    def get(self, path):
        app, e = self.app, self.app.engine
        if path in ("/pictures", "/monitor", "/model", "/experimental", "/image-model", "/audio", "/audio-model", "/speech-model", "/3d", "/3d-model", "/video", "/video-model", "/utilities", "/training", "/downloads"): path = "/"
        if path in WEB:
            name, kind = WEB[path]
            policy = "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
            return self.reply(200, (HERE / "web" / name).read_bytes(), kind, (("Content-Security-Policy", policy),))
        if path in ("/health", "/v1/health"): return self.reply(200 if e.state == "ready" else 503, {"status": "ok" if e.state == "ready" else e.state})
        if path in ("/v1/models", "/models"):
            row = lambda o, name: {"id": name, "object": "model", "created": int(o.started), "owned_by": "balrog4arc", "state": "loaded" if o.state == "ready" else "not-loaded", "context_length": o.args.context, "max_model_len": o.args.context,
                                   **({} if isinstance(o, Maker) else {"architecture": {"input_modalities": ["text", *sorted({"image"} & set(o.takes) or ({"image"} if app.omni else set())), *(["audio"] if app.omni or "audio" in o.takes else [])], "output_modalities": ["text"]}}),
                                   "meta": {"n_ctx": o.args.context, "n_ctx_train": o.info.get("trained_context")}}
            return self.reply(200, {"object": "list", "data": [row(o, name) for o in app.engines for name in ((o.name,) if isinstance(o, Maker) else (o.name, o.name + QUIET))]})
        if path == "/api/images":
            p = app.painter((parse_qs(urlsplit(self.path).query).get("model") or [None])[0])
            if not isinstance(p, Painter): raise ApiError(400, f"{p.name} does not make pictures")
            kind, makers = images.KINDS[p.OPTIONS.ARCH], [e for e in app.engines if isinstance(e, Painter) and (e.set_up or e is p)]
            a, there = p.options.args(), {k: x.files() for k, x in p.shelves.items()}
            quick = lambda base, f: base | {"lora": next((n for n, q in there["loras"].items() if os.path.normcase(os.path.abspath(q)) == os.path.normcase(os.path.abspath(f))), None)} if f and pathlib.Path(f).is_file() else None
            return self.reply(200, {"engine": p.name, "family": p.OPTIONS.ARCH, "families": [{"model": e.name, "name": e.TITLE} for e in makers], "edits": kind["edits"], "sheets": kind["sheets"], "controls": [{"name": n, "prepare": controls.usual(n, p.deepens)[0], "about": controls.usual(n, p.deepens)[1]} for n in there.get("controls", ())] + (controls.offered(p.deepens) if p.guide() else []), "marks": bool(there.get("marks")), "blends": kind["blends"], "avoid": kind["avoid"], "state": p.state, "device": a.image_device, "models": list(there["model"]), "vaes": list(there["image_vae"]), "loras": list(there["loras"]), "slots": image_files.SLOTS,
                                    "used": {"model": p.shelves["model"].usual(there["model"]), "vae": p.shelves["image_vae"].usual(there["image_vae"])}, "fast": quick(kind["fast"], a.fast_lora), "fast4": quick(kind["fast4"], a.fast4_lora), "mask": quick({}, a.mask_lora), "full": kind["full"],
                                    "sizes": [f"{w}x{h}" for w, h in kind["sizes"] if w * h <= kind["most"][a.image_device]], "size": kind["usual"][a.image_device], "most": kind["most"][a.image_device], "makes": p.set_up, "enlarges": p.enlarges, "depths": any(isinstance(e, Painter) and e.deepens for e in app.engines)})
        if path == "/api/image-model": return self.reply(200, self.about_studio(self.painters((parse_qs(urlsplit(self.path).query).get("family") or [None])[0])))
        if path == "/api/audio-model": return self.reply(200, self.about_studio(Musician))
        if path == "/api/speech-model": return self.reply(200, self.about_studio(Speaker))
        if path == "/api/3d-model": return self.reply(200, self.about_studio(Sculptor))
        if path == "/api/video-model": return self.reply(200, self.about_studio(Director))
        if path == "/api/video":  # what the Video tab can offer, and what was made
            m = next((x for x in app.engines if isinstance(x, Director) and x.set_up), None)
            return self.reply(200, {"maker": {"engine": m.name, "state": m.state} if m else None, "depths": any(isinstance(e, Painter) and e.deepens for e in app.engines), "fills": list(smooth.TIMES) if any(isinstance(e, Director) and e.fills for e in app.engines) else [], "ffmpeg": bool(shutil.which("ffmpeg")), "sizes": [{"size": f"{w}x{h}", "seconds": round(videos.longest(w, h), 1)} for w, h in videos.SIZES], "size": videos.USUAL, "fps": videos.FPS, "pictures": videos.PICTURES, "made": [videos.public(a) for a in app.videos.list()[:200]]})
        if path == "/v1/videos": return self.reply(200, {"object": "list", "data": [videos.public(a) for a in app.videos.list()]})
        if m := re.fullmatch(r"/v1/videos/(video-[0-9a-f]{24})(/content)?", path): return self.video(m[1], bool(m[2]))
        if path == "/api/3d":  # what the 3D tab can offer, and what was made
            m = next((x for x in app.engines if isinstance(x, Sculptor) and x.set_up), None)
            return self.reply(200, {"maker": {"engine": m.name, "state": m.state} if m else None, "resolutions": solids.RESOLUTIONS, "triangles": solids.TRIANGLES, "textures": solids.SIZES, "formats": list(solids.FORMATS), "made": app.solids.list()[:200]})
        if path.startswith("/v1/3d/models/"): return self.solid(path.rsplit("/", 1)[1])
        if path == "/api/audio":  # what the Audio tab can offer
            m = next((x for x in app.engines if isinstance(x, Musician) and x.set_up), None)
            return self.reply(200, {"music": {"engine": m.name, "state": m.state, "planner": m.plans(), "qualities": m.quality, "seconds": music.SECONDS, "bpm": music.BPM, "beats": music.BEATS, "keys": music.KEYS, "languages": music.LANGUAGES, "settings": [{k: v for k, v in s.items() if k != "option"} for s in music.SETTINGS], "tasks": [{"name": k, "label": t["label"], "help": t["help"], "full": t["full"]} for k, t in music.TASKS.items()], "tracks": music.TRACKS} if m else None,
                                    "voice": {"voices": ["female", "male"]} if app.omni else None, "speech": self.about_speech(), "formats": list(music.FORMATS) if shutil.which("ffmpeg") else ["wav"]})
        if m := re.fullmatch(r"/v1/audio/music/(song-[0-9a-f]{24})/about", path):  # is it still here?
            if not (song := app.songs.get(m[1])): raise ApiError(404, "this song is no longer here")
            return self.reply(200, {"id": m[1]} | song["info"])
        if path.startswith("/v1/audio/music/"):
            if not (song := app.songs.get(path.rsplit("/", 1)[1])): raise ApiError(404, "this song is no longer here: only the newest ones are kept, until the server closes")
            return self.song(song, next(iter(parse_qs(urlsplit(self.path).query).get("format", [])), "wav"))
        if m := re.fullmatch(r"/v1/audio/speech/(speech-\w+)|/v1/audio/voices/(voice-\w+)", path): return self.kept_sound(m[1] or m[2])
        if path == "/v1/audio/voices": return self.reply(200, {"voices": self.voice_list()})
        if path == "/api/memory": return self.reply(200, app.memory.about() if app.memory else {"conversations": 0, "bytes": 0, "kb": 0})
        if path == "/api/tools": return self.reply(200, self.about_space())
        if path == "/api/downloads": return self.reply(200, self.about_shelf())
        if path == "/api/mixer": return self.reply(200, self.about_mixer())
        if path == "/api/training": return self.reply(200, self.about_training(next(iter(parse_qs(urlsplit(self.path).query).get("name", [])), None)))
        if path == "/api/training/picture":
            if not self.may_switch(): raise ApiError(403, "trainings can only be seen at the computer itself", "only_at_the_computer")
            q = parse_qs(urlsplit(self.path).query)
            try: return self.reply(200, self.app.school.file(*(next(iter(q.get(k, [])), "") for k in ("name", "file"))).read_bytes(), "image/png")
            except (train.Unfit, OSError): raise ApiError(404, "there is no such picture") from None
        if path.startswith("/api/chats"): return self.chat_files(path)
        if path == "/api/archive": return self.archived()
        if path == "/api/model": return self.reply(200, self.about(app.pick(next(iter(parse_qs(urlsplit(self.path).query).get("model", [])), ""))))
        if path == "/api/state":
            m = re.search(r"(?:^|&)since=([0-9.]{1,20})(?:&|$)", urlsplit(self.path).query)
            since = float(m[1]) if m and m[1].count(".") < 2 and m[1] != "." else 0
            rows = [{k: v for k, v in r.items() if k not in ("input", "output")} for r in reversed(list(app.records))]
            return self.reply(200, {"now": time.time(), "downloads": bool(app.downloads), "empty": not app.engines, "chats": app.chats.token if app.chats and self.may_switch() else None, "model": e.name, "talk": getattr(app.talker(), "name", None), "state": e.state, "error": e.error or next((o.error for o in app.engines if o.state == "failed"), ""), "loading_s": time.time() - e.started if e.state == "loading" else 0, "info": e.info, "status": e.status, "context": e.args.context,
                                    "kv": "–" if isinstance(e, Maker) else "16-bit" if isinstance(e, Guest) else e.args.kv, "draft": e.args.draft if e.args.mtp and e.places() < 2 else 0, "models": [{"id": o.name, "state": o.state, "seats": o.places(), "paints": isinstance(o, Painter), "makes": isinstance(o, Painter) and o.set_up, "enlarges": isinstance(o, Painter) and o.enlarges, "sings": isinstance(o, Musician), "composes": isinstance(o, Musician) and o.set_up, "speech": isinstance(o, Speaker), "speaks": list(o.has) if isinstance(o, Speaker) and o.set_up else [], "sculpts": isinstance(o, Sculptor), "models3d": isinstance(o, Sculptor) and o.set_up, "directs": isinstance(o, Director), "films": isinstance(o, Director) and o.set_up, "qualities": o.quality if isinstance(o, Musician) else (), "vision": bool("image" in o.takes or app.omni)} for o in app.engines], "omni": None if not app.omni else app.omni.where if app.omni.running() else "idle", "workspace": str(app.folders.space.root) if app.folders.space and not self.outside else None, "queued": max(0, len(app.waiting) - 1), "auto_restart": app.auto_restart, "max_temp": app.max_temp, "reserve_ram": shared["reserve_ram"], "reserve_vram": shared["reserve_vram"], "leaving": bool(app.leaving), "tunnel": app.tunnel.about() if app.tunnel else None, "link": app.link.about() if app.link else None, "samples": [s for s in list(app.samples) if s["t"] > since], "requests": rows})
        if path.startswith("/api/replies/"): return self.replay(path)
        if path.startswith("/api/requests/"):
            for r in list(app.records):
                if r["id"] == path.rsplit("/", 1)[1]: return self.reply(200, r)
        raise ApiError(404, "not found")

    @staticmethod
    def about(e):
        """A model's settings for the Model tab. pending: it runs, but with others than those."""
        o = e.options
        return {"model": e.name, "state": e.state, "error": e.error, "trained_context": o.facts()["trained"], "spills": o.facts()["spills"], "loops": (l := o.loops()) and l | {"chosen": l["now"], "now": e.raised or l["now"]}, "igpu": e.args.igpu, "cpu": e.args.device == "cpu", "files": o.files(), "fields": [f | {"live": False} if f["key"] in options.THIN and e.state in ("loading", "ready") and options.merges(e.args) else f for f in o.fields()], "values": o.values(), "changed": sorted(o.changes),
                "pending": e.state in ("loading", "ready") and (e.pending() if isinstance(e, Maker) else e.wanted() != e.args)}

    def at_home(self):
        """Whether the request comes from this computer's own browser: not from the network, a tunnel or a relay."""
        far = self.outside or self.relayed or any(k.lower().startswith(("cf-", "x-forwarded", "x-real-ip", "forwarded")) for k in self.headers)
        return not far and self.client_address[0] in ("127.0.0.1", "::1") and urlsplit("//" + self.headers.get("Host", "")).hostname in ("127.0.0.1", "localhost", "::1")

    def painters(self, family):
        """The kind of engine for a family of image models."""
        if family is None: return Painter
        if not isinstance(family, str) or family not in PAINTERS: raise ApiError(400, "family can be " + ", ".join(PAINTERS))
        return PAINTERS[family]

    def about_studio(self, kind=Painter):
        """The image or music model's settings, for the tab of that name."""
        e, o = self.app.studio(kind), kind.OPTIONS
        return {"families": [{"id": k, "name": v.TITLE} for k, v in PAINTERS.items()] if issubclass(kind, Painter) else [{"id": k, "name": v} for k, v in o.FILES.KINDS.items()], "family": o.ARCH, "engine": e.name, "state": e.state, "error": e.error, "set_up": e.set_up, "enlarges": e.enlarges or e.deepens, "here": self.at_home(), "parts": e.options.parts(),
                "device": getattr(e.options.args(), o.DEVICE), "device_key": o.DEVICE, "devices": [[k, v] for k, v in e.options.DEVICES.items() if k != "xe" or (ROOT / "bin" / ("moss_xe.exe" if kind is Painter else "speech_xe.exe" if kind is Speaker else "music_xe.exe")).is_file()], "load_timeout": e.options.values()["load_timeout"], "pending": e.state in ("loading", "ready") and e.pending()}

    def may_switch(self): return self.at_home() or bool(self.app.args.api_key) and not self.outside and not self.relayed

    def chat_files(self, path):
        """The page's saved chats: the list, one chat, or a picture or song in it. For the same browsers that may switch the workspace."""
        kept, post = self.app.chats, self.command == "POST"
        if not kept: raise ApiError(404, "this server keeps no chats (--no-save-chats)")
        if not self.may_switch(): raise ApiError(403, "saved chats can only be used at the computer itself" + ("" if self.app.args.api_key else ", as this server has no API key"), "only_at_the_computer")
        try:
            if path == "/api/chats" and not post: return self.reply(200, kept.list())
            if m := re.fullmatch(r"/api/chats/media/([\w.-]{1,60})", path):
                if not post: return self.reply(200, *kept.get_media(m[1]))
                kept.put_media(m[1], self.raw())
                return self.reply(200, {"saved": m[1]})
            if m := re.fullmatch(r"/api/chats/([\w-]{1,60})(/delete)?", path):
                if m[2] and post:
                    self.body()
                    kept.delete(m[1])
                    return self.reply(200, {"deleted": m[1]})
                if not m[2]: return self.reply(200, kept.put(m[1], self.body()) if post else kept.get(m[1]))
        except chats.ChatError as x: raise ApiError(x.status, str(x), x.code)
        except OSError as x: raise ApiError(500, f"the chat could not be saved or read: {x.strerror or x}")
        raise ApiError(404, "not found")

    def archived(self, b=None):
        """The archive of chats: its list, or an order from the page. For the same browsers as the saved chats."""
        a = self.app.archive
        if not a: raise ApiError(404, "this server keeps no chats (--no-save-chats)")
        if not self.may_switch(): raise ApiError(403, "the archive can only be used at the computer itself" + ("" if self.app.args.api_key else ", as this server has no API key"), "only_at_the_computer")
        try:
            if b is None: return self.reply(200, a.list())
            do, n = b.get("do"), b.get("id")
            if not isinstance(n, str) or not re.fullmatch(r"[\w-]{1,80}", n): raise ApiError(400, "id must name a chat")
            if do == "add":
                r = b.get("request")
                if r is not None and not (isinstance(r, dict) and isinstance(r.get("messages"), list) and r["messages"]): raise ApiError(400, "request must be the chat as it would be sent to the model")
                if not isinstance(b.get("rev"), str): raise ApiError(400, "rev must be the chat's version")
                self.app.chats.get(n); return self.reply(200, a.start("add", lambda step: a.add(n, b["rev"], (lambda: self.app.hand_over(r)) if r else lambda: (None, False, 0, None), step)))
            if do == "restore": a.group(n); return self.reply(200, a.start("restore", lambda step: a.restore(n, step)))
            if do == "delete": a.group(n); return self.reply(200, a.start("delete", lambda step: a.delete(n)))
            raise ApiError(400, "do can be add, restore or delete")
        except chats.ChatError as x: raise ApiError(x.status, str(x), x.code)
        except archive.ArchiveError as x: raise ApiError(409, str(x), "archive")

    def mix_shelves(self):
        """{"models" or "loras": (its folder or None, {name: path})} for the Utilities tab."""
        if self.relayed: raise ApiError(404, "this is only there on the computer that makes the pictures")
        self.app.painter(None)  # says so if there is none
        p = self.app.studio()  # only MOSS-Image's files can be blended
        return {k: (s.place if s.place and s.place.is_dir() else None, s.files()) for k, s in (("models", p.shelves["model"]), ("loras", p.shelves["loras"]))}

    def about_mixer(self):
        there = self.mix_shelves()
        return {k: [{"name": n, "size": f.stat().st_size} for n, f in files.items() if f.is_file()] for k, (_, files) in there.items()} | {
            "free": {k: shutil.disk_usage(d).free if d else 0 for k, (d, _) in there.items()}, "spare": mixer.SPARE, "most": mixer.MOST, "job": self.app.mixer.about(), "may": self.may_switch()}

    def mix(self, b):
        """Makes one file out of several, all chosen by their names in the folders that were set at the computer. The new one goes into the same folder."""
        if not self.may_switch(): raise ApiError(403, "files can only be made at the computer itself" + ("" if self.app.args.api_key else ", as this server has no API key"), "only_at_the_computer")
        if b.get("do") == "stop": self.app.mixer.stop(); return self.reply(200, self.about_mixer())
        if b.get("do") != "start": raise ApiError(400, "do must be start or stop")
        kind, there, chosen = b.get("kind"), self.mix_shelves(), b.get("files")
        if kind not in mixer.KINDS: raise ApiError(400, "kind must be loras, models or bake")
        if not isinstance(chosen, list) or not all(isinstance(r, dict) for r in chosen): raise ApiError(400, "files must be a list of {name, amount}")
        pool, low, high = ("models", 0, 1000) if kind == "models" else ("loras", -mixer.REACH, mixer.REACH)
        files = []
        for r in chosen:
            f, n = there[pool][1].get(r["name"]) if isinstance(r.get("name"), str) else None, r.get("amount", 1)
            if not f: raise ApiError(400, f"there is no {'image model' if pool == 'models' else 'LoRA'} named {str(r.get('name'))[:200]}")
            if isinstance(n, bool) or not isinstance(n, (int, float)) or not low <= n <= high: raise ApiError(400, f"amount must be a number from {low:g} to {high:g}")
            files.append((f, float(n)))
        model = there["models"][1].get(b["model"]) if isinstance(b.get("model"), str) else None
        if kind == "bake" and not model: raise ApiError(400, "choose the image model that the LoRAs go into")
        rank = b.get("rank", 0)
        if isinstance(rank, bool) or not isinstance(rank, int) or not 0 <= rank <= 1024: raise ApiError(400, "rank must be a whole number from 0 to 1024")
        folder = there["loras" if kind == "loras" else "models"][0]
        if not folder: raise ApiError(400, "set a folder for these files first, under Image model: a single file was chosen there")
        try: self.app.mixer.start(kind, files, folder, b.get("name"), model, rank)
        except mixer.MixError as x: raise ApiError(400, str(x))
        return self.reply(200, self.about_mixer())

    def lessons(self):
        """What can be trained: for each family its image models, its VAEs, and what is missing."""
        out, program = {}, (ROOT / "bin" / "train.exe").is_file()
        # base: the file to suggest, the model that others were made from. vae: the one that the model was made with. rank: what its trainers suggest
        for family, label, base, vae, rank in (("moss-image", "MOSS-Image", "moss_image_base", "flux2-vae", 32), ("anima", "Anima", "base", "qwen_image_vae", 8)):
            p = next((p for p in self.app.all if type(p) is PAINTERS[family]), None)
            if not p: continue
            a = p.options.args(); models, vaes = p.shelves["model"].files(), p.shelves["image_vae"].files(); known = lambda files, word, shelf: next((n for n in files if word in n.lower()), shelf.usual(files))
            e = {to: os.path.expandvars(str(getattr(a, k, None) or "")) for to, k in (("encoder", "image_encoder"), ("tokenizer", "image_tokenizer"), *([("tokenizer2", "image_tokenizer2")] if family == "anima" else []))}
            missing = "the program bin/train.exe" if not program else "an image model" if not models else "a VAE" if not vaes else "the text encoder" if not os.path.isfile(e["encoder"]) else "a tokenizer" if not all(os.path.exists(v) for k, v in e.items() if k != "encoder") else ""
            out[family] = {"label": label, "models": models, "vaes": vaes, "model": known(models, base, p.shelves["model"]), "vae": known(vaes, vae, p.shelves["image_vae"]), "rank": rank, "missing": missing, "files": e, "loras": p.shelves["loras"].place}
        return out

    def about_training(self, name=None):
        s = self.app.school; kept = s.list()
        if not self.may_switch(): raise ApiError(403, "trainings can only be seen at the computer itself" + ("" if self.app.args.api_key else ", as this server has no API key"), "only_at_the_computer")
        one = None
        if name or kept:
            try: one = s.about(name or kept[0]["name"])
            except (train.Unfit, OSError, ValueError): one = None
        return {"families": [{"id": k, **{x: v[x] for x in ("label", "model", "vae", "rank", "missing")}, "models": list(v["models"]), "vaes": list(v["vaes"])} for k, v in self.lessons().items()], "sets": [{"id": i, "name": pathlib.Path(p).name, "path": p if self.at_home() else None} for i, p in s.sets().items()],
                "trainings": kept, "one": one, "busy": bool(s.now), "here": self.at_home(), "noise": train.NOISE, "most_samples": train.SAMPLES}

    def set_training(self, b):
        """Starts, continues or stops a training. Folders of pictures are chosen at the computer only, and named by an id after that."""
        if not self.may_switch(): raise ApiError(403, "a training can only be started at the computer itself" + ("" if self.app.args.api_key else ", as this server has no API key"), "only_at_the_computer")
        s, do, name = self.app.school, b.get("do"), b.get("name")
        try:
            if do == "choose":
                if not self.at_home(): raise ApiError(403, "a folder of pictures can only be chosen at the computer itself", "only_at_the_computer")
                got = self.window("folder", "Pictures to learn from", next(iter(s.sets().values()), ""))
                if got is None: return
                if not got[0]: return self.reply(200, {"set": None})
                i, n = s.add_set(got[0]); return self.reply(200, {"set": i, "pictures": n})
            if do == "stop": s.stop()
            elif do == "continue": s.go_on(self.app, name, b.get("steps"))
            elif do == "take": return self.reply(200, {"file": s.take(name, str(b.get("file")), self.lessons()[s.read(name).get("family")]["loras"])})
            elif do == "start":
                f = self.lessons().get(b.get("family")) if isinstance(b.get("family"), str) else None
                if not f: raise ApiError(400, "family can be " + ", ".join(self.lessons()))
                if f["missing"]: raise ApiError(400, f"{f['label']} cannot be trained yet: {f['missing']} is missing. Files are set under Image model")
                m, v, p = (d.get(x) if isinstance(x, str) else None for d, x in ((f["models"], b.get("model", f["model"])), (f["vaes"], b.get("vae", f["vae"])), (s.sets(), b.get("set"))))
                if not m or not v: raise ApiError(400, "there is no such image model or VAE")
                if not p: raise ApiError(400, "choose a folder of pictures first")
                train.descriptions(p); s.start(self.app, name, b["family"], {"model": str(m), "vae": str(v)} | f["files"], p, train.settings(b), f["loras"])
            else: raise ApiError(400, "do must be choose, start, continue, stop or take")
        except (train.Unfit, KeyError, TypeError) as x: raise ApiError(400, str(x)) from None
        except OSError as x: raise ApiError(500, f"the files of this training could not be used: {x.strerror or x}") from None
        return self.reply(200, self.about_training(name if isinstance(name, str) else None))

    def about_shelf(self):
        """The models on the list of downloads, and how far each is."""
        if not self.app.downloads or self.relayed: raise ApiError(404, "this server was started with one model, so there is no list of downloads")
        d, ready = self.app.downloads.about(), {e.name for e in self.app.engines if isinstance(e, Maker) and e.set_up}
        for m in d["models"]:
            if m["state"] == "gated" and m["id"] in ready: m["state"] = "there"  # its files were named on the page
        return d | {"here": self.at_home(), "may": self.may_switch()}

    def set_shelf(self, b):
        """Starts or pauses a download of the fixed list. Where it goes can only be changed at this computer."""
        d, do = self.app.downloads, b.get("do")
        self.about_shelf()
        if not self.may_switch(): raise ApiError(403, "downloads can only be started at the computer itself" + ("" if self.app.args.api_key else ", as this server has no API key"), "only_at_the_computer")
        try:
            if do == "folder":
                if not self.at_home(): raise ApiError(403, "the models folder can only be chosen at the computer itself", "only_at_the_computer")
                if (got := self.window("folder", "Folder for downloaded models", str(d.folder))) is None: return  # the page is gone
                if got[0]: d.move(got[0])
            elif do == "have":
                if not self.at_home(): raise ApiError(403, "where the files are can only be chosen at the computer itself", "only_at_the_computer")
                model, var = b.get("model"), b.get("var")
                if not isinstance(model, str) or not isinstance(var, str) or var not in d.needs.get(model, []): raise ApiError(400, "model and var must name a file on the list")
                if (got := self.window("folder" if d.whole(var) else "file", f"{model}: choose {d.title(var)}", str(d.folder))) is None: return  # the page is gone
                if got[0]:
                    found = [d.title(v) for v in self.have_file(model, var, got[0])]
                    return self.reply(200, self.about_shelf() | {"found": found})
            elif do in ("start", "pause") and isinstance(b.get("model"), str): (d.start if do == "start" else d.pause)(b["model"])
            else: raise ApiError(400, "do must be start or pause, with a model, or folder")
        except downloads.DownloadError as x: raise ApiError(400, str(x))
        except OSError as x: raise ApiError(500, f"the download could not be started: {x.strerror or x}")
        return self.reply(200, self.about_shelf())

    def have_file(self, model, var, path):
        """Points a model of the list to a file that is on this computer."""
        d, e = self.app.downloads, next((e for e in self.app.engines if isinstance(e, Maker) and e.name == model), None)
        def place(key, p):
            with e.lock: e.options.place({"model" if key == "file" else key: p})
        done = d.use(model, var, path, place if e else None)
        journal(model, "files chosen on this computer:", ", ".join(done))
        if e:
            e.arrange()
            e.settle()
        return done

    def caged(self, what, b):
        """The tools for a client from the internet. At home only its reader of Word and PowerPoint files is used."""
        try:
            all_ = self.app.cages; chat = all_.name(b.get("chat"))
            if what == "drop": return self.reply(200, {"deleted": all_.drop(chat)})
            if what == "upload":
                try: data = base64.b64decode(b.get("data"), validate=True)
                except (TypeError, ValueError): raise ApiError(400, "the data is not base64")
                if not (b.get("keep") and self.outside): path = beside = None; text, wrong = all_.read(b.get("name"), data)
                else: path, beside, text, wrong = all_.of(chat).take(b.get("name"), data)
                return self.reply(200, {"path": path, "beside": beside, "text": text, "wrong": wrong})
            c = all_.of(chat)
            if what == "file":
                with c.lock: data = c.file(b.get("path")).read_bytes()  # while no program of the chat runs
                return self.reply(200, data, "application/octet-stream", (("Content-Disposition", "attachment"),))
            if what != "call": raise ApiError(404, "there is no such address")
            a = b.get("arguments"); a = json.loads(a or "{}") if isinstance(a, str) else a
            if not isinstance(a, dict): raise ValueError
            if b.get("name") == "view_image":
                said, url, name = c.look("view_image", a, self.gone)
                return self.reply(200, {"ok": True, "output": said, "image": url, "name": name})
            return self.reply(200, {"ok": True, "output": c.call(b.get("name"), a, self.gone)})
        except (workspace.ToolError, cage.SandboxError, OSError) as x:
            if what in ("file", "upload"): raise ApiError(404 if what == "file" else 400, str(x))
            return self.reply(200, {"ok": False, "output": f"Error: {x}"})
        except ValueError: return self.reply(200, {"ok": False, "output": "Error: the arguments are not right for this tool"})

    def about_space(self):
        """The workspace's tools, and which folders this browser may switch to."""
        if self.outside and not self.relayed and self.app.cages:  # from the internet: a folder of the chat's own, and programs that reach nothing else (cage.py)
            try: return self.app.cages.about() | {"apps": True, "here": False, "may": False, "folders": [], "mcp": None, "web": []}
            except (workspace.ToolError, cage.SandboxError, OSError) as x: journal("no folders for clients from the internet:", str(x))
        space, may = self.app.folders.space, self.may_switch()
        try: now = space.about() if space and not self.outside else None
        except OSError: now = None  # the folder is gone
        apps = bool(self.app.cages) and not self.outside  # Word and PowerPoint files that are attached can be read
        return (now or {"folder": None, "tools": [], "system": ""}) | {"apps": apps, "here": self.at_home(), "may": may, "folders": self.app.folders.known if may else [], "mcp": self.app.programs.about(self.at_home(), now and now["folder"]) if may else None, "web": [] if self.outside else web_reach.TOOLS}

    def set_program(self, b):
        """Switches a program of mcp.json on or off, or opens that file, which is only done at this computer: it says what is started."""
        do, name, p = b.get("do"), b.get("name"), self.app.programs
        if not self.may_switch(): raise ApiError(403, "MCP programs can only be switched at the computer itself" + ("" if self.app.args.api_key else ", as this server has no API key"), "only_at_the_computer")
        try:
            if do in ("on", "off") and isinstance(name, str): p.switch(name, do == "on")
            elif do == "edit":
                if not self.at_home() or os.name != "nt": raise ApiError(403, f"{p.file.name} can only be opened at the computer itself", "only_at_the_computer")
                if not p.file.exists(): p.file.write_bytes((HERE.parent / "mcp.example.json").read_bytes())
                subprocess.Popen(["notepad.exe", str(p.file)])
            else: raise ApiError(400, "do can be on, off or edit")
        except mcp_client.ToolError as x: raise ApiError(400, str(x))
        except OSError as x: raise ApiError(500, f"{p.file.name}: {x.strerror or x}")
        self.reply(200, self.about_space())

    def use_program(self, b, s, tool):
        if not self.may_switch(): raise ApiError(403, "MCP tools can only be used at the computer itself" + ("" if self.app.args.api_key else ", as this server has no API key"), "only_at_the_computer")
        try:
            a = b.get("arguments")
            if isinstance(a, str): a = json.loads(a or "{}")
            if not isinstance(a, dict): raise ValueError
            if b.get("approved") is not True and (what := self.app.programs.asks(s, tool, a)): return self.reply(200, {"ask": what, "mcp": True})
            ok, said, picture = s.call(tool, a, self.gone)
            return self.reply(200, {"ok": ok, "output": said} | ({"image": picture, "name": tool + ".png"} if picture else {}))
        except mcp_client.ToolError as x: return self.reply(200, {"ok": False, "output": f"Error: {x}"})
        except ValueError: return self.reply(200, {"ok": False, "output": "Error: the arguments are not right for this tool"})

    def set_space(self, b):
        """Opens or closes the workspace. A new folder can only be chosen at this computer; others may switch between those, if the server has a key."""
        do, folder, f = b.get("do"), b.get("folder"), self.app.folders
        if not self.may_switch(): raise ApiError(403, "the workspace can only be changed at the computer itself" + ("" if self.app.args.api_key else ", as this server has no API key"), "only_at_the_computer")
        try:
            if do == "choose":
                if not self.at_home(): raise ApiError(403, "a new folder can only be chosen at the computer itself", "only_at_the_computer")
                got = self.window("folder", "Folder for the model to work in", str(f.space.root) if f.space else f.known[0] if f.known else "")
                if got is None: return  # the page is gone
                if got[0]: f.open(got[0])
            elif do == "open":
                if not isinstance(folder, str): raise ApiError(400, "folder must be one of the list")
                f.reopen(folder)
            elif do == "close": f.close()
            elif do == "forget":
                if not self.at_home(): raise ApiError(403, "the list can only be changed at the computer itself", "only_at_the_computer")
                f.forget(folder)
            else: raise ApiError(400, "do can be choose, open, close or forget")
        except workspace.ToolError as x: raise ApiError(400, str(x))
        except OSError as x: raise ApiError(500, f"the folder could not be opened or remembered: {x.strerror or x}")
        self.reply(200, self.about_space())

    choosing = threading.Lock()  # one window at a time

    def window(self, kind, label, value):
        """The system's own window to choose a file or folder, for the person at this computer. (path or None,), or None if the page went away meanwhile."""
        if not Handler.choosing.acquire(blocking=False): raise ApiError(409, "a window to choose a file is open already: look behind the browser")
        p = None
        try:
            p = subprocess.Popen([sys.executable, str(HERE / "choose.py"), kind, label, value], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=HIDDEN)
            while p.poll() is None:
                if self.hung_up():  # the page was closed or loaded again
                    self.close_connection = True
                    return None
                time.sleep(0.1)
            try: return (json.loads(p.stdout.read()),)
            except ValueError: raise ApiError(500, "the window could not be opened: type the path instead")
        finally:
            if p and p.poll() is None: p.kill()
            Handler.choosing.release()

    def browse(self, b, kind=Painter):
        """Lets the person at this computer choose a file or folder in the system's own window. Nothing is saved yet."""
        if not self.at_home(): raise ApiError(403, "where the files are can only be changed at the computer itself", "only_at_the_computer")
        key, value = b.get("key"), b.get("value") or ""
        files = kind.OPTIONS.FILES
        label, folder = next((n for k, n, _ in files.PARTS if k == key), None), key in files.FOLDERS or key == "image_tokenizer" or files in (music_files, speech_files)
        if not label or not isinstance(value, str) or len(value) > 4096 or any(ord(c) < 32 for c in value): raise ApiError(400, "key must be one of the model's files, and value a path")
        got = self.window("folder" if folder else "file", label, value.strip().strip('"'))
        if got is None: return
        path = got[0]
        self.reply(200, {"path": path, "wrong": files.wrong(key, path) if path else None})

    def set_studio(self, b, kind=Painter):
        e, new = self.app.studio(kind), b.get("options", {})
        if not isinstance(new, dict): raise ApiError(400, "options must be an object")
        new = dict(new)
        rest = {k: new.pop(k) for k in ("load_timeout",) if k in new}
        if new.keys() - {kind.OPTIONS.DEVICE} and not self.at_home(): raise ApiError(403, "where the files are can only be changed at the computer itself", "only_at_the_computer")
        try:
            with e.lock:
                if new: e.options.place(new)
                if rest: e.options.set(rest)
        except ValueError as x: raise ApiError(400, str(x))
        except OSError as x: raise ApiError(500, f"the settings could not be saved: {x}")
        if new or rest:
            journal(e.name, "settings changed:", ", ".join(sorted([*new, *rest])))
            e.arrange()
            e.settle()
        do = b.get("do")
        if do in ("load", "reload"):
            if not e.set_up and not e.enlarges and not e.deepens and not e.fills: raise ApiError(400, "some of its files are still missing")
            self.app.reload_engine(e)
        elif do == "unload": e.stop(hold=True)
        elif do is not None: raise ApiError(400, "do can be load, reload or unload")
        return self.reply(200, self.about_studio(kind))

    def raw(self):
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            raw = b""
            while True:
                try: size = int(self.rfile.readline(64).split(b";")[0], 16)
                except ValueError: raise ApiError(400, "bad chunked request")
                if size < 0 or len(raw) + size > BODY_LIMIT: raise ApiError(413, "the request is too large")
                raw += self.rfile.read(size)
                self.rfile.readline(8)
                if not size: break
        else:
            n = self.headers.get("Content-Length", "")
            if not n.isdigit(): raise ApiError(411, "Content-Length is missing")
            if int(n) > BODY_LIMIT: raise ApiError(413, "the request is too large")
            raw = self.rfile.read(int(n))
        return raw

    def body(self):
        try: b = json.loads(self.raw() or b"{}")
        except ValueError: raise ApiError(400, "the request is not valid JSON")
        if not isinstance(b, dict): raise ApiError(400, "the request must be a JSON object")
        return b

    @staticmethod
    def voice(v):
        v = v.get("voice") if isinstance(v, dict) else v
        return "male" if v in ("male", "echo", "onyx", "fable", "ash", "ballad", "verse", "cedar") else "female"

    def form(self):
        """The fields of a multipart form."""
        n = self.headers.get("Content-Length", "")
        if not n.isdigit() or int(n) > BODY_LIMIT: raise ApiError(413, "the request is too large, or has no Content-Length")
        raw = b"Content-Type: " + self.headers.get("Content-Type", "").encode("latin1") + b"\r\n\r\n" + self.rfile.read(int(n))
        m = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(raw)
        if not m.is_multipart(): raise ApiError(400, "send the recording as multipart/form-data")
        return {p.get_param("name", header="content-disposition"): p.get_payload(decode=True) for p in m.iter_parts()}

    def sounds(self, path):
        """Speech to text, text to speech, and videos taken apart for the chat page."""
        app = self.app
        try:
            if path == "/v1/audio/transcriptions":
                f = self.form()
                if not f.get("file"): raise ApiError(400, "the form needs a file")
                with app.helper() as h: text = h.hear(f["file"])
                if (f.get("response_format") or b"").decode("utf8", "replace").strip() == "text": return self.reply(200, text.encode("utf8"), "text/plain; charset=utf-8")
                return self.reply(200, {"text": text})
            b = self.body()
            if path == "/v1/audio/speech" and self.for_speaker(b): return self.speak(path, b)
            if path == "/v1/audio/speech":
                text, kind = b.get("input"), b.get("response_format") or "wav"
                if not isinstance(text, str) or not text.strip() or len(text) > 20000: raise ApiError(400, "input must be a text of up to 20,000 characters")
                kinds = {"wav": ("audio/wav", []), "mp3": ("audio/mpeg", ["-f", "mp3"]), "flac": ("audio/flac", ["-f", "flac"]), "opus": ("audio/ogg", ["-c:a", "libopus", "-f", "ogg"])}
                if kind not in kinds: raise ApiError(400, "response_format can be wav, mp3, flac or opus")
                with app.helper() as h: wav = h.speak(omni.sayable(text) or text, self.voice(b))
                return self.reply(200, omni.convert(wav, kinds[kind][1]) if kinds[kind][1] else wav, kinds[kind][0])
            raw, e = omni.media(b, "video"), app.pick(b.get("model"))
            with app.helper() as h:
                if "image" not in e.takes: return self.reply(200, {"text": h.watch(raw), "images": []})
                shots, said, length = h.frames(raw, 8)
            self.reply(200, {"text": f"{length:.0f} seconds. The pictures are from " + ", ".join(f"{at:.0f} s" for at, _ in shots) + (f". What is said in it: {said}" if said else ". Nothing is said in it."), "images": [u for _, u in shots]})
        except omni.OmniError as x: raise ApiError(400, str(x))

    def post(self, path):
        if path in ("/v1/audio/transcriptions", "/v1/audio/speech", "/api/watch"): return self.sounds(path)
        if path.startswith("/api/chats/"): return self.chat_files(path)
        b = self.body()
        if path == "/api/settings":
            if not {"auto_restart", "max_temp", "reserve_ram", "reserve_vram"} & b.keys(): raise ApiError(400, "nothing to set: auto_restart, max_temp, reserve_ram or reserve_vram")
            if "auto_restart" in b:
                if not isinstance(b["auto_restart"], bool): raise ApiError(400, "auto_restart must be true or false")
                self.app.set_auto_restart(b["auto_restart"])
            if "max_temp" in b: self.app.set_max_temp(float(self.app.number(b, "max_temp", 80, 0, 110)))
            if "reserve_ram" in b: self.app.set_reserve("reserve_ram", None if b["reserve_ram"] is None else float(self.app.number(b, "reserve_ram", 5, 2, 1024)))
            if "reserve_vram" in b: self.app.set_reserve("reserve_vram", None if b["reserve_vram"] is None else float(self.app.number(b, "reserve_vram", 1024, *VRAM_MARGIN)))
            return self.reply(200, {"auto_restart": self.app.auto_restart, "max_temp": self.app.max_temp, "reserve_ram": shared["reserve_ram"], "reserve_vram": shared["reserve_vram"]})
        if m := re.fullmatch(r"/api/replies/([\w-]{1,64})/stop", path):
            if not (tape := self.app.tapes.get(m[1])): raise ApiError(404, "this reply is no longer here")
            tape.stopped = True
            return self.reply(200, {"stopped": True})
        if path == "/api/archive": return self.archived(b)
        if path == "/api/downloads": return self.set_shelf(b)
        if path == "/api/mixer": return self.mix(b)
        if path == "/api/training": return self.set_training(b)
        if path == "/api/beside": return self.complete(path, b, True, beside=True)  # the chat page only: not part of the API
        if path == "/api/memory/forget": return self.reply(200, {"forgotten": self.app.memory.forget() if self.app.memory else 0})
        if path == "/api/mcp": return self.set_program(b)
        if path.startswith("/api/tools/") and (self.outside or self.app.cages and path == "/api/tools/upload"): return self.caged(path[11:], b)
        if path == "/api/tools/file":
            if not (space := self.app.folders.space): raise ApiError(404, "no workspace folder is open")
            try: f = space.file(b.get("path"))
            except workspace.ToolError as x: raise ApiError(404, str(x))
            return self.reply(200, f.read_bytes(), "application/octet-stream", (("Content-Disposition", "attachment"),))
        if path == "/api/tools/call":
            if found := self.app.programs.find(b.get("name"), self.at_home()): return self.use_program(b, *found)
            if "__" in str(b.get("name")): return self.reply(200, {"ok": False, "output": "Error: there is no such tool now. The program it belongs to is off or has ended; the user can switch it on under Workspace"})
            if b.get("name") in web_reach.NAMES:  # works without a workspace
                if self.outside: raise ApiError(403, "the web tools cannot be used from here")
                try:
                    a = b.get("arguments"); a = json.loads(a or "{}") if isinstance(a, str) else a
                    if not isinstance(a, dict): raise ValueError
                    return self.reply(200, {"ok": True, "output": WEB_REACH.call(b["name"], a, self.gone)})
                except workspace.ToolError as x: return self.reply(200, {"ok": False, "output": f"Error: {x}"})
                except ValueError: return self.reply(200, {"ok": False, "output": "Error: the arguments are not right for this tool"})
            space = self.app.folders.space
            if not space: raise ApiError(404, "no workspace folder is open")
            if b.get("folder") not in (None, str(space.root)): raise ApiError(409, f"The workspace is now {space.root.name}, so nothing was done. Send a message to go on there.", "workspace_changed")
            try:
                a = b.get("arguments")
                if isinstance(a, str): a = json.loads(a or "{}")
                if not isinstance(a, dict): raise ValueError
                if b.get("approved") is not True and (what := space.asks(b.get("name"), a)): return self.reply(200, {"ask": what})
                if b.get("name") in ("view_image", "screenshot"):
                    said, url, name = space.look(b["name"], a, self.gone)
                    return self.reply(200, {"ok": True, "output": said, "image": url, "name": name})
                return self.reply(200, {"ok": True, "output": space.call(b.get("name"), a, self.gone)})
            except workspace.ToolError as x: return self.reply(200, {"ok": False, "output": f"Error: {x}"})
            except ValueError: return self.reply(200, {"ok": False, "output": "Error: the arguments are not right for this tool"})
        if path == "/api/workspace": return self.set_space(b)
        if path in ("/api/restart", "/api/shutdown"):
            self.app.exit(path[5:])
            return self.reply(200, {"state": path[5:]})
        if path == "/api/image-model": return self.set_studio(b, self.painters(b.get("family")))
        if path == "/api/image-model/browse": return self.browse(b, self.painters(b.get("family")))
        if path == "/api/audio-model": return self.set_studio(b, Musician)
        if path == "/api/speech-model": return self.set_studio(b, Speaker)
        if path == "/api/speech-model/browse": return self.browse(b, Speaker)
        if path == "/api/voices": return self.add_voice(b)
        if m := re.fullmatch(r"/api/(?:voices|speech)/([\w-]{1,60})/delete", path): return self.drop_sound(m[1])
        if path == "/api/audio-model/browse": return self.browse(b, Musician)
        if path in ("/v1/audio/music", "/v1/audio/music/describe"): return self.sing(path, b)
        if path == "/api/3d-model": return self.set_studio(b, Sculptor)
        if path == "/api/3d-model/browse": return self.browse(b, Sculptor)
        if path == "/v1/3d/models": return self.sculpt(path, b)
        if path == "/api/video-model": return self.set_studio(b, Director)
        if path == "/api/video-model/browse": return self.browse(b, Director)
        if path == "/v1/videos": return self.shoot(b)
        if path == "/v1/videos/depth": return self.fathom(b)
        if path == "/v1/videos/smooth": return self.fathom(b, True)
        if m := re.fullmatch(r"/v1/videos/(video-[0-9a-f]{24})/(cancel|resume|delete)", path): return self.direct(b, *m.groups())
        if path == "/v1/3d/views": return self.cut_views(b)
        if m := re.fullmatch(r"/v1/3d/models/(3d-[0-9a-f]{24})/clean", path): return self.tidy(m[1], b)
        if m := re.fullmatch(r"/v1/3d/models/(3d-[0-9a-f]{24})/delete", path):
            self.app.solids.delete(m[1])
            return self.reply(200, {"deleted": m[1]})
        e = self.app.surveyor() if path == "/v1/images/depth" else self.app.painter(b.get("model")) if path in ("/v1/images/generations", "/v1/images/upscale", "/v1/images/views") else self.app.pick(b.get("model"))
        if path in ("/v1/chat/completions", "/chat/completions"): return self.complete(path, b, True)
        if path in ("/v1/completions", "/completions"): return self.complete(path, b, False)
        if path in ("/v1/images/generations", "/v1/images/upscale", "/v1/images/depth"): return self.paint(path, b)
        if path == "/v1/images/views": return self.paint_views(path, b)
        if path == "/api/model":
            new = b.get("options", {})
            if not isinstance(new, dict): raise ApiError(400, "options must be an object")
            try:
                e.options.set(new)
                if "loops" in b: e.options.set_loops(b["loops"])
                if "loops" in b or {"loop_passes", "use_loop"} & new.keys(): e.raised = None
            except ValueError as x: raise ApiError(400, str(x))
            except OSError as x: raise ApiError(500, f"the settings could not be saved: {x}")
            if new or "loops" in b: journal(e.name, "settings:", json.dumps(e.options.changes))
            e.settle()
            try: e.tell()
            except (OSError, ValueError): pass  # it is just ending
            if b.get("reload") is True: self.app.reload_engine(e)
            return self.reply(200, self.about(e))
        if path == "/api/engine/start": self.app.load(e)
        elif path == "/api/engine/restart": self.app.restart_engine(e)
        elif path == "/api/engine/stop": e.stop(hold=True)
        elif path == "/api/tokenize":
            text, _, _, images = self.app.prompt(b, e, check=needs_helper(b["messages"], e)) if "messages" in b else (b.get("text", ""), 0, 0, [])
            if not isinstance(text, (str, dict)) or (isinstance(text, dict) and "messages" not in b): raise ApiError(400, "text must be text")
            return self.reply(200, {"tokens": e.count(text) if isinstance(text, dict) else e.count(text) + sum(w * h // (e.info.get("cell") or pictures.CELL) ** 2 - 1 for _, w, h, _ in images)})
        else: raise ApiError(404, "not found")
        self.reply(200, {"state": e.state})

    # streaming, as server-sent events
    def begin_stream(self):
        self.streaming = True
        try: self.stream_head()
        except OSError:
            if not self.tape: raise
            self.leave_tape()

    def stream_head(self):
        self.send_response(200)
        for k, v in (("Content-Type", "text/event-stream"), ("Cache-Control", "no-cache"), ("Transfer-Encoding", "chunked")): self.send_header(k, v)
        self.end_headers()

    def chunk(self, s):
        if self.tape:
            if not s.startswith(":"): s = self.tape.add(s)
            if not self.here: return
            try: return self.put(s)
            except OSError: return self.leave_tape()
        self.put(s)

    def put(self, s):
        d = s.encode("utf8", "replace")
        self.wfile.write(b"%x\r\n%s\r\n" % (len(d), d))
        self.wfile.flush()

    def event(self, obj): self.chunk("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n")

    def finish_stream(self):
        self.chunk("data: [DONE]\n\n")
        if self.tape: self.tape.close()
        if not self.here: return
        try:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except OSError:
            if not self.tape: raise

    def replay(self, path):
        """The rest of a reply whose connection was lost, from the part ?from= on. With now=1 only what is there already: a browser opens no more than six connections to a server, too few for eight agents."""
        tape = self.app.tapes.get(path.rsplit("/", 1)[1])
        if not tape: raise ApiError(404, "this reply is no longer here")
        m = re.search(r"(?:^|&)from=(\d{1,9})(?:&|$)", urlsplit(self.path).query)
        at, brief = int(m[1]) if m else 0, bool(re.search(r"(?:^|&)now=1(?:&|$)", urlsplit(self.path).query))
        tape.listen(1)
        try:
            self.begin_stream()
            while True:
                if brief:
                    with tape.turn: new = tape.parts[at:]
                    self.put("".join(new) or ": nothing new\n\n")
                    break
                with tape.turn:
                    if at >= len(tape.parts) and not tape.done: tape.turn.wait(5)
                    new, done = tape.parts[at:], tape.done
                at += len(new)
                if new: self.put("".join(new))
                elif done: break
                else: self.put(": working\n\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        finally: tape.listen(-1)

    def paint(self, path, b):
        """Pictures from words, or from a picture and words, as OpenAI's images API. With "stream": true each step is told as an event."""
        app, stream = self.app, bool(b.get("stream"))
        e = app.surveyor() if path == "/v1/images/depth" else app.painter(b.get("model"))
        if b.get("response_format") not in (None, "b64_json"): raise ApiError(400, "response_format can only be b64_json: this server keeps no pictures")
        try: r = e.larger(b) if path == "/v1/images/upscale" else e.deeper(depths.request(b)) if path == "/v1/images/depth" else e.order(b)
        except images.BadRequest as x: raise ApiError(400, str(x))
        rid, done, m = "img-" + uuid.uuid4().hex[:24], [], None
        rec = {"id": rid, "t": time.time(), "path": path, "state": "queued", "model": e.name, "stream": stream, "tools": 0, "input": json.dumps(pictures.shorten(b), ensure_ascii=False, indent=1)[:400000], "output": ""}
        app.records.append(rec)
        run = app.generate(e, lambda: (r, {"max": 1}, None), self.gone, rec)
        try:
            for m in run:
                if stream and not self.streaming: self.begin_stream()
                if m["ev"] == "beat" and stream: self.chunk(": working\n\n")
                elif m["ev"] == "step" and stream: self.event({"type": "image_generation.progress", "index": m["picture"], "step": m["at"], "steps": m["of"], "stage": m.get("stage", "make")})
                elif m["ev"] == "image" and m["picture"] == len(done):  # after a crash the first ones may come again
                    t = {k: m[k] for k in ("load_s", "loras_s", "prompt_s", "encode_s", "steps_s", "decode_s", "enhance_s") if k in m}
                    done.append({"b64_json": base64.b64encode(images.png(m["rgb"], m["width"], m["height"])).decode(), "seed": m["seed"], "timings": t})
                    rec["output"] += f"{m['width']} x {m['height']}, seed {m['seed']}, {r['steps']} steps: " + ", ".join(f"{k[:-2]} {v:.2f} s" for k, v in t.items()) + "\n"
                    if stream: self.event({"type": "image_generation.completed", "index": m["picture"], "size": f"{m['width']}x{m['height']}", "output_format": "png"} | done[-1])
            if len(done) < r["n"]:
                rec["state"], self.close_connection = "cancelled", True
                return
            rec["state"] = "completed"
            if stream: self.finish_stream()
            else: self.reply(200, {"created": int(time.time()), "data": done, "size": f"{m['width']}x{m['height']}", "output_format": "png"} | ({"ignored": r["ignored"]} if r["ignored"] else {}))
        except ApiError as x:
            rec.update(state="failed", error=x.message)
            raise
        finally:
            run.close()
            if rec["state"] not in ("completed", "failed"): rec["state"] = "cancelled"
            rec["ended"] = time.time()

    def paint_views(self, path, b):
        """A sheet with four sides of one object, larger than one picture can be (view_sheets.py). Five or more pictures, one after the other, as one request."""
        import view_sheets as v; from PIL import Image
        app, stream, begun = self.app, bool(b.get("stream")), time.time()
        e = app.painter(b.get("model")); device = e.options.args().image_device
        if not images.KINDS[e.OPTIONS.ARCH]["sheets"]: raise ApiError(400, f"{e.TITLE} cannot paint a sheet with four views: choose MOSS-Image for that")
        try: p = v.plan(b, device); e.order(v.drafted(p))
        except images.BadRequest as x: raise ApiError(400, str(x))
        rid, at = "img-" + uuid.uuid4().hex[:24], 0
        rec = {"id": rid, "t": time.time(), "path": path, "state": "queued", "model": e.name, "stream": stream, "tools": 0, "input": json.dumps(b, ensure_ascii=False, indent=1)[:400000], "output": ""}
        app.records.append(rec)
        def one(order, stage):
            """One picture, or None if nobody waits any more."""
            r, got = e.order(order), None; run = app.generate(e, lambda: (r, {"max": 1}, None), self.gone, rec)
            try:
                for m in run:
                    if stream and not self.streaming: self.begin_stream()
                    if m["ev"] == "beat" and stream: self.chunk(": working\n\n")
                    elif m["ev"] == "step" and stream: self.event({"type": "image_generation.progress", "index": 0, "step": at * 100 + round(100 * m["at"] / max(1, m["of"])), "steps": 500, "stage": stage})
                    elif m["ev"] == "image": got = Image.frombytes("RGB", (m["width"], m["height"]), m["rgb"])
            finally: run.close()
            if got: rec["output"] += f"{stage}: {got.width} x {got.height}, {time.time() - begun:.0f} s\n"
            return got
        try:
            sides = None
            for turn in range(3):  # again with another seed, if a draft has no four clear sides, and on darker ground, if the object is as pale as the light one
                draft = one(v.drafted(p, turn), "draft")
                if draft is None: rec["state"], self.close_connection = "cancelled", True; return
                if not b.get("background") and p["ground"] != v.MIDDLE and v.blends(draft) > 0.2: p["ground"] = v.MIDDLE; continue
                if sides := v.cut(draft, p): break
            done = []
            for i, name in enumerate(v.NAMES):
                at = i + 1; q = one(v.side(p, name, sides and sides[i]), name)
                if q is None: rec["state"], self.close_connection = "cancelled", True; return
                done.append(q)
            sheet = v.together(done, p); rec["state"] = "completed"
            how = {"seed": p["seed"], "sides": list(v.SIDES), "matched": bool(sides), "size": f"{sheet.width}x{sheet.height}", "output_format": "png", "seconds": round(time.time() - begun, 1)}
            item = {"b64_json": base64.b64encode(images.png(sheet.tobytes(), *sheet.size)).decode(), "seed": p["seed"]}
            if b.get("parts"): how["parts"] = [base64.b64encode(images.png(q.tobytes(), *q.size)).decode() for q in done]
            if stream: self.event({"type": "image_generation.completed", "index": 0} | item | how); self.finish_stream()
            else: self.reply(200, {"created": int(time.time()), "data": [item]} | how)
        except ApiError as x:
            rec.update(state="failed", error=x.message)
            raise
        finally:
            if rec["state"] not in ("completed", "failed"): rec["state"] = "cancelled"
            rec["ended"] = time.time()

    def song(self, s, kind, extra=()):
        """A song as a file."""
        if kind not in music.FORMATS: raise ApiError(400, "the format can be " + ", ".join(music.FORMATS))
        what, how = music.FORMATS[kind]
        try: data = omni.convert(s["wav"], how) if how else s["wav"]
        except omni.OmniError as x: raise ApiError(501, str(x))
        self.reply(200, data, what, (("Content-Disposition", f'inline; filename="song-{s["info"]["seed"]}.{kind}"'), *extra))

    def voice_list(self):
        """Every voice that speech can be asked for by name."""
        e = self.app.speaker()
        return ([{"id": k, "name": n, "description": d, "kind": "ready"} for k, (n, d) in speech.READY.items()] if e and "ready" in e.has else []) + ([v | {"kind": "saved"} for v in self.app.voices.list()] if e and "clone" in e.has else [])

    def about_speech(self):
        """What the Audio tab can offer of speech."""
        e = self.app.speaker()
        return {"engine": e.name, "state": e.state, "has": e.has, "feels": e.feels(), "voices": self.voice_list(), "languages": speech.LANGUAGES, "clip": speech.CLIP, "hears": bool(self.app.omni), "may": self.may_switch(), "made": self.app.speeches.list()[:200]} if e else None

    def for_speaker(self, b):
        """Whether the speech model is meant. Reading aloud without any wish stays with the omni model, where there is one: the chat model can stay on the card then."""
        app, v = self.app, b.get("voice")
        e = app.speaker()
        if not e: return False
        v = (v.get("id") or v.get("name")) if isinstance(v, dict) else v
        return not app.omni or b.get("model") == e.name or any(b.get(k) for k in ("description", "keep", "instructions", "language")) or isinstance(v, str) and (v.lower().replace(" ", "_") in speech.READY or bool(app.voices.find(v)))

    def speak(self, path, b):
        """Speech from a text, as a file or, for "stream_format": "sse", in pieces while it is being made, like OpenAI's. "keep": true saves it for the page."""
        app, stream, kind = self.app, b.get("stream_format") == "sse" or b.get("stream") is True, b.get("response_format") or "wav"
        e = app.speaker()
        if kind != "pcm" and kind not in music.FORMATS: raise ApiError(400, "response_format can be pcm, " + ", ".join(music.FORMATS))
        if isinstance(b.get("input"), str): b = b | {"input": omni.sayable(b["input"]) or b["input"]}
        try: r = speech.request(b, e.has, app.voices)
        except speech.BadRequest as x: raise ApiError(400, str(x))
        rid, pcm, last = "speech-" + uuid.uuid4().hex[:20], [], None
        rec = {"id": rid, "t": time.time(), "path": path, "state": "queued", "model": e.name, "stream": stream, "tools": 0, "input": json.dumps(b, ensure_ascii=False, indent=1)[:400000], "output": ""}
        app.records.append(rec)
        run = app.generate(e, lambda: (r, {"max": 1}, None), self.gone, rec)
        try:
            for m in run:
                if stream and not self.streaming: self.begin_stream()
                if m["ev"] == "beat" and stream: self.chunk(": working\n\n")
                elif m["ev"] == "sound":
                    pcm.append(m["pcm"])
                    if stream: self.event({"type": "speech.audio.delta", "audio": base64.b64encode(m["pcm"]).decode()})
                elif m["ev"] == "spoken": last = m
            if not last:
                rec["state"], self.close_connection = "cancelled", True
                return
            pcm = b"".join(pcm)
            info = {"id": rid, "seconds": round(len(pcm) / 2 / speech.RATE, 2), "voice": r["voice"], "name": r["name"], "kind": r["kind"], "language": r["language"], "how": r["how"], "seed": r["seed"], "cut": last["cut"], "timings": {k: round(last[k], 3) for k in ("load_s", "listen_s", "first_s", "write_s", "sound_s")}}
            if b.get("keep") is True:
                try: app.speeches.put(info | {"text": r["text"], "title": str(b.get("title") or "")[:200]}, pcm)
                except OSError as x: info["unsaved"] = str(x)
            rec["state"], rec["output"] = "completed", json.dumps(info, ensure_ascii=False, indent=1)
            if stream:
                self.event({"type": "speech.audio.done", "url": "/v1/audio/speech/" + rid} | info)
                self.finish_stream()
            else: self.send_sound(speech.wav(pcm), kind, rid)
        except ApiError as x:
            rec.update(state="failed", error=x.message)
            raise
        finally:
            run.close()
            if rec["state"] not in ("completed", "failed"): rec["state"] = "cancelled"
            rec["ended"] = time.time()

    def send_sound(self, wav, kind, name):
        if kind == "pcm": return self.reply(200, wav[44:], "audio/pcm")
        if kind not in music.FORMATS: raise ApiError(400, "the format can be pcm, " + ", ".join(music.FORMATS))
        what, how = music.FORMATS[kind]
        try: data = omni.convert(wav, ["-b:a", "128k", "-f", "mp3"] if kind == "mp3" else how) if how else wav
        except omni.OmniError as x: raise ApiError(501, str(x))
        self.reply(200, data, what, (("Content-Disposition", f'inline; filename="{name}.{kind}"'),))

    def kept_sound(self, number):
        wav = (self.app.voices if number.startswith("voice-") else self.app.speeches).sound(number)
        if not wav: raise ApiError(404, "this sound is no longer here")
        return self.send_sound(wav, next(iter(parse_qs(urlsplit(self.path).query).get("format", [])), "wav"), number)

    def add_voice(self, b):
        """Saves a voice: from a recording ("audio", base64 in any format that ffmpeg reads) with the words in it, or from a speech made before ("speech": its id)."""
        app = self.app
        if not self.may_switch(): raise ApiError(403, "voices can only be saved at the computer itself" + ("" if app.args.api_key else ", as this server has no API key"), "only_at_the_computer")
        try:
            if n := b.get("speech"):
                a = app.speeches.get(n) if isinstance(n, str) else None
                if not a: raise ApiError(404, "this speech is no longer here")
                v = app.voices.add(b.get("name"), app.speeches.clip(n), a["text"], a.get("language", ""), a.get("how", "") if a.get("kind") == "design" else "")
            else:
                pcm = omni.convert(omni.media(b.get("audio"), "audio"), ["-vn", "-t", str(speech.CLIP[1] + 30), "-ac", "1", "-ar", str(speech.RATE), "-f", "s16le"])
                v = app.voices.add(b.get("name"), pcm, b.get("text") or "", b.get("language") or "")
        except (speech.BadRequest, omni.OmniError) as x: raise ApiError(400, str(x))
        except OSError as x: raise ApiError(507, f"the voice could not be saved: {x}")
        self.reply(200, v)

    def drop_sound(self, number):
        if not self.may_switch(): raise ApiError(403, "this can only be deleted at the computer itself" + ("" if self.app.args.api_key else ", as this server has no API key"), "only_at_the_computer")
        if not (self.app.voices if number.startswith("voice-") else self.app.speeches).delete(number): raise ApiError(404, "this sound is no longer here")
        self.reply(200, {"deleted": number})

    def sing(self, path, b):
        """A song from a description and lyrics. Replies with the file, or with JSON for "response_format": "b64_json". With "stream": true each step is told as an event, and the last one says where the song is."""
        app, stream, kind = self.app, bool(b.get("stream")), b.get("response_format") or "wav"
        e = app.musician(b.get("model"))
        if kind != "b64_json" and kind not in music.FORMATS: raise ApiError(400, "response_format can be b64_json, " + ", ".join(music.FORMATS))
        hear = path.endswith("/describe")
        songs = lambda number: (app.songs.get(number) or {}).get("wav")
        def convert(data):
            """Any sound file as WAV, if ffmpeg can read it."""
            try: return omni.convert(data, ["-vn", "-t", "601", "-ac", "2", "-ar", str(music.RATE), "-c:a", "pcm_s16le", "-f", "wav"])
            except (omni.OmniError, subprocess.SubprocessError, OSError): return None
        songs.convert = convert
        try: r = music.describe(b, e.plans(), songs) if hear else e.order(b, songs)
        except music.BadRequest as x: raise ApiError(400, str(x))
        if hear: b = b | {"stream": False}; stream = False
        b = {k: f"({len(v):,} characters of sound)" if k in ("source", "sound_like") and isinstance(v, str) and len(v) > 100 else v for k, v in b.items()}
        rid, song = "song-" + uuid.uuid4().hex[:24], None
        rec = {"id": rid, "t": time.time(), "path": path, "state": "queued", "model": e.name, "stream": stream, "tools": 0, "input": json.dumps(b, ensure_ascii=False, indent=1)[:400000], "output": ""}
        app.records.append(rec)
        run = app.generate(e, lambda: (r, {"max": 1}, None), self.gone, rec)
        try:
            for m in run:
                if stream and not self.streaming: self.begin_stream()
                if m["ev"] == "beat" and stream: self.chunk(": working\n\n")
                elif m["ev"] == "step" and stream: self.event({"type": "music.progress", "part": m["part"], "at": m["at"], "of": m["of"]})
                elif m["ev"] == "heard":
                    song = {k: m[k] or None for k in ("caption", "lyrics", "bpm", "key")} | {"language": m["language"] if m["language"] not in ("", "unknown") else None, "time_signature": m["beats"] or None, "duration": m["seconds"], "seed": r["seed"]}
                    rec["output"] = json.dumps(song, ensure_ascii=False, indent=1)
                elif m["ev"] == "song":
                    t = {k: m[k] for k in ("load_s", "listen_s", "plan_s", "prompt_s", "steps_s", "decode_s")}
                    info = {"seed": m.get("seed", r["seed"]), "quality": "full" if m["full"] else "fast", "duration": m["seconds"], "bpm": m["bpm"] or None, "key": m["key"] or None, "time_signature": m["beats"] or None, "language": m["language"] if m["language"] not in ("", "unknown") else None, "caption": m["caption"], "clicks_removed": m.get("clicks", 0), "description_cut": m.get("cut", 0), "settings": r["tune"], "timings": t} | ({"task": b["task"]} if b.get("task") not in (None, "write") else {}) | ({"tries": m["tries"]} if m.get("tries", 1) > 1 else {}) | ({"doubt": m["doubt"].replace(" ", "_")} if m.get("doubt") else {})
                    song = {"id": rid, "info": info, "wav": music.wav(m["pcm"], m["rate"])}
                    app.keep_song(song)
                    rec["output"] = json.dumps(info, ensure_ascii=False, indent=1)
            if not song:
                rec["state"], self.close_connection = "cancelled", True
                return
            rec["state"] = "completed"
            if hear: self.reply(200, song)
            elif stream:
                self.event({"type": "music.completed", "id": rid, "url": "/v1/audio/music/" + rid} | info)
                self.finish_stream()
            elif kind == "b64_json": self.reply(200, {"created": int(time.time()), "data": [{"id": rid, "b64_json": base64.b64encode(song["wav"]).decode()} | info], "output_format": "wav"})
            else: self.song(song, kind, (("X-Song", json.dumps({"id": rid} | info)),))
        except ApiError as x:
            rec.update(state="failed", error=x.message)
            raise
        finally:
            run.close()
            if rec["state"] not in ("completed", "failed"): rec["state"] = "cancelled"
            rec["ended"] = time.time()

    def solid(self, number):
        """A 3D model as a file: ?format=glb, stl, obj (a .zip) or one of its pictures. triangles and texture choose between finished ones; others have to be made first, with "again"."""
        q = {k: v[0] for k, v in parse_qs(urlsplit(self.path).query).items()}
        kind = q.get("format", "glb")
        if kind == "front" and (front := self.app.solids.front(number)): return self.reply(200, front, "image/jpeg")
        if kind not in solids.FORMATS: raise ApiError(400, "format can be " + ", ".join(solids.FORMATS))
        try: triangles, size, height = int(q.get("triangles", 0)), int(q.get("texture", 0)), float(q.get("height", 100))
        except ValueError: raise ApiError(400, "triangles, texture and height must be numbers")
        if not 1 <= height <= 10000: raise ApiError(400, "height must be 1 to 10,000 mm")
        got = self.app.solids.get(number, triangles, size)
        if not got: raise ApiError(404, "this 3D model is not here with these numbers" + (f'. It can be made again: POST /v1/3d/models with "again": "{number}"' if self.app.solids.about(number) else ""), "make_again" if self.app.solids.about(number) else "gone")
        what, ending = solids.FORMATS[kind]
        self.reply(200, solids.export(got[0], kind, height), what, (("Content-Disposition", f'inline; filename="{number}-{got[1]}{"" if ending in ("glb", "stl", "zip") else "-" + kind}.{ending}"'),))

    def tidy(self, number, b):
        """Repairs a 3D model made here: holes, edges with more than two faces and the like."""
        try: triangles, size = solids.number(b, "triangles", *solids.TRIANGLES, 0), solids.number(b, "texture", solids.SIZES[0], solids.SIZES[-1], 0)
        except solids.BadRequest as x: raise ApiError(400, str(x))
        close, specks = b.get("close", "holes"), b.get("specks", False)
        if close not in ("holes", "all", "none") or not isinstance(specks, bool): raise ApiError(400, 'close can be "holes", "all" or "none", and specks true or false')
        try:
            with self.app.tidying: r = self.app.solids.tidy(number, triangles, size, close, specks)
        except mesh_clean.BadModel as x: raise ApiError(400, f"this 3D model cannot be repaired: {x}")
        except OSError as x: raise ApiError(507, f"the 3D model could not be saved: {x.strerror or x}")
        if not r: raise ApiError(404, "this 3D model is not here with these numbers", "make_again" if self.app.solids.about(number) else "gone")
        self.reply(200, {"id": r[0], "changed": r[1], "says": r[2], "triangles": r[3], "texture": r[4]} | {k: v for k, v in (self.app.solids.about(r[0]) or {}).items() if k in ("title", "resolution", "seed", "sides")})

    def cut_views(self, b):
        """What the engine would see of a picture: the sides, and what each seems to show."""
        app, plain = self.app, None
        cutter = app.cutter(next((e for e in app.engines if isinstance(e, Sculptor)), None))
        try: p, sides = solids.pictured(b)
        except solids.BadRequest as x:
            if not cutter: raise ApiError(400, str(x))
            p, plain = None, str(x)
        if cutter:
            with app.line(), cutter:
                if app.space(p is None):  # without need, no model has to leave for this
                    try: p, sides = solids.pictured(b, cutter)
                    except solids.BadRequest as x: raise ApiError(400, str(x))
            if p is None: raise ApiError(400, plain)
        self.reply(200, {"sides": sides, "pictures": ["data:image/jpeg;base64," + base64.b64encode(solids.jpeg(solids.np.asarray(x.resize((256, 256))), 85)).decode() for x in p]})

    def video(self, number, content):
        """What is known about a video, or its file. ?part= : video, poster (its first frame), last (its last one) or sheet (six of them)."""
        if not (a := self.app.videos.about(number)): raise ApiError(404, "there is no such video")
        if not content: return self.reply(200, videos.public(a))
        ask = parse_qs(urlsplit(self.path).query)
        part = next(iter(ask.get("part", ask.get("variant", []))), "video")
        part = {"thumbnail": "poster", "spritesheet": "sheet"}.get(part, part)
        if part not in videos.FILES: raise ApiError(400, "part can be " + ", ".join(videos.FILES))
        if not (f := self.app.videos.file(number, part)): raise ApiError(404, "this video is not finished" if a["status"] != "completed" else "this file is no longer here")
        self.reply(200, f[0].read_bytes(), f[1], (("Content-Disposition", f'inline; filename="{number}{"" if part == "video" else "-" + part}{f[0].suffix}"'),))

    def shoot(self, b):
        """Begins a video and replies at once. GET /v1/videos/ID says how far it is."""
        app = self.app
        e = app.director(b.get("model"))
        app.check_leaving()
        try: r = videos.request(b)
        except videos.BadRequest as x: raise ApiError(400, str(x))
        try: a = app.videos.begin(r)
        except OSError as x: raise ApiError(507, f"the video could not be saved: {x.strerror or x}")
        app.film(e, a["id"], r)
        self.reply(200, videos.public(a))

    def fathom(self, b, more=False):
        """Begins the depth map of a video, or one with more frames, which then is a video like the others, and replies at once. video: a data URL, or id: a video made here."""
        app = self.app
        e = app.filler() if more else app.surveyor()
        if not shutil.which("ffmpeg"): raise ApiError(501, "reading and writing videos needs ffmpeg in the PATH", "no_ffmpeg")
        app.check_leaving()
        shelf = app.videos
        if b.get("id") is not None:
            if not (f := shelf.file(str(b["id"]), "video")): raise ApiError(404, "there is no such video, or it is not finished")
            raw = f[0].read_bytes()
        else:
            try: raw = omni.media(b.get("video"), "video")
            except omni.OmniError as x: raise ApiError(400, str(x))
        part = (shelf.folder / f"new-{uuid.uuid4().hex}.part").resolve()
        try:
            shelf.folder.mkdir(parents=True, exist_ok=True)
            part.write_bytes(raw)
            r = (smooth if more else depths).film(b, part, images.number)
            a = shelf.begin(r)
            r["film"] = str(part.replace((shelf.folder / a["id"] / videos.SOURCE).resolve()))
        except images.BadRequest as x: raise ApiError(400, str(x))
        except OSError as x: raise ApiError(507, f"the video could not be saved: {x.strerror or x}")
        finally: part.unlink(missing_ok=True)
        app.film(e, a["id"], r, r if more else e.deeper(r))
        self.reply(200, videos.public(a))

    def direct(self, b, number, do):
        """Stops a video, goes on with a stopped or failed one, or deletes it."""
        app = self.app
        if not (a := app.videos.about(number)): raise ApiError(404, "there is no such video")
        if do == "cancel":
            if halt := app.films.get(number): halt.set()
        elif do == "resume":
            e = app.director(b.get("model"))
            app.check_leaving()
            if number in app.films: raise ApiError(409, "this video is being made already")
            if not (r := app.videos.again(number)): raise ApiError(409, "this video is finished" if a["status"] == "completed" else "this cannot go on: make it again" if a.get("kind") else "what this video was made from is no longer here")
            app.film(e, number, r)
        else:
            if number in app.films: raise ApiError(409, "this video is being made: stop it first")
            app.videos.delete(number)
            return self.reply(200, {"id": number, "object": "video.deleted", "deleted": True})
        self.reply(200, videos.public(app.videos.about(number)))

    def sculpt(self, path, b):
        """A 3D model from a picture, or one made before with other numbers of triangles ("again"). Replies with the .glb file, or for "response_format": "json" and with "stream": true says where it is."""
        app, stream, kind = self.app, bool(b.get("stream")), b.get("response_format") or "glb"
        e = app.sculptor(b.get("model"))
        if kind not in ("glb", "json"): raise ApiError(400, "response_format can be glb or json")
        cutter = app.cutter(e)
        try: r = solids.request(b, later=bool(cutter))
        except solids.BadRequest as x: raise ApiError(400, str(x))
        def look():
            """Cuts the pictures, when the 3D engine has its turn and before it begins."""
            with cutter: yield from aside(lambda: r.update(solids.seen(b, cutter)))
        about, done = None, None
        if r["again"]:
            about, r["short"] = app.solids.about(r["again"]), app.solids.short(r["again"])
            if not about or not r["short"]: raise ApiError(404, "this 3D model is no longer here", "gone")
            r["resolution"] = about["resolution"]
            if app.solids.get(r["again"], r["triangles"], r["size"]): done = {}
        rid = r["again"] or "3d-" + uuid.uuid4().hex[:24]
        where = lambda: {"id": rid, "url": f"/v1/3d/models/{rid}?triangles={r['triangles']}&texture={r['size']}", "triangles": r["triangles"], "texture": r["size"]} | {k: about[k] for k in ("resolution", "sides", "seed", "title") if k in about}
        if done is None:
            note = {k: v for k, v in b.items() if k != "image"}
            rec = {"id": rid + "-" + uuid.uuid4().hex[:6], "t": time.time(), "path": path, "state": "queued", "model": e.name, "stream": stream, "tools": 0, "input": json.dumps(note, ensure_ascii=False, indent=1)[:400000], "output": ""}
            app.records.append(rec)
            run = app.generate(e, lambda: (r, {"max": 1}, None), self.gone, rec, prepare=look if cutter and not r["again"] else None)
            try:
                for m in run:
                    if stream and not self.streaming: self.begin_stream()
                    if m["ev"] == "beat" and stream: self.chunk(": working\n\n")
                    elif m["ev"] == "step" and stream: self.event({"type": "3d.progress", "stage": m["stage"], "at": m["at"], "of": m["of"]})
                    elif m["ev"] == "solid":
                        s, t = solids.read(m, m.pop("data")), time.time()
                        done = {"made": m["triangles"], "corners": m["corners"], "timings": {"make_s": m["make_s"], "mesh_s": m["mesh_s"]}, "vram_gib": m["vram_gib"]}
                        if not about: about = {"id": rid, "t": t, "title": str(b.get("title") or "")[:200], "resolution": m["resolution"], "voxels": m["voxels"], "sides": [next(k for k, v in solids.SIDES.items() if v == c) for c in m["sides"]], "seed": r["seed"]}
                        made = solids.glb(s)
                        if how := about.get("clean"):  # it was made from a repaired one, so it is repaired, too
                            try: made = mesh_clean.repair(made, **how)[0] or made
                            except mesh_clean.BadModel: pass
                        try: app.solids.put(rid, None if r["again"] else about, s["short"] or None, made, r["triangles"], r["size"], None if r["again"] else solids.jpeg(solids.np.asarray(r["pictures"][r["sides"].index("front")].resize((256, 256))), 88))
                        except OSError as x: raise ApiError(507, f"the 3D model could not be saved: {x.strerror or x}")
                        rec["output"] = json.dumps(about | done, ensure_ascii=False, indent=1)
                if done is None:
                    rec["state"], self.close_connection = "cancelled", True
                    return
                rec["state"] = "completed"
            except ApiError as x:
                rec.update(state="failed", error=x.message)
                raise
            finally:
                run.close()
                if rec["state"] not in ("completed", "failed"): rec["state"] = "cancelled"
                rec["ended"] = time.time()
        if stream:
            if not self.streaming: self.begin_stream()
            self.event({"type": "3d.completed"} | where() | done)
            self.finish_stream()
        elif kind == "json": self.reply(200, {"created": int(time.time()), "data": [where() | done]})
        else: self.reply(200, solids.plain(app.solids.get(rid, r["triangles"], r["size"])[0]), "model/gltf-binary", (("X-3D-Model", json.dumps(where() | done)),))

    def complete(self, path, b, chat, beside=False):
        app, stream = self.app, bool(b.get("stream"))
        e, stops = app.pick(b.get("model")), app.stops(b)
        if isinstance(e, Maker): raise ApiError(400, f"{e.name} makes {e.MAKES} and does not chat: send it a prompt at {e.AT}")
        app.sampling(b, e)  # finds mistakes before the request has to wait
        go = b.pop("_go_on", None)
        go = (go["text"], go["made"]) if self.relayed and go else None
        text, think, tools, images = None, False, [], []
        aloud = chat and "audio" in (b.get("modalities") or [])
        if aloud and not app.omni: raise ApiError(400, "no omni model is set up, so there is no voice for audio replies", "no_omni")
        if chat and e.template and not needs_helper(b.get("messages"), e): text, think, tools, images = app.prompt(b, e)
        elif chat: clean_messages(b.get("messages"), Media(e, app.omni, check=True))
        else:
            text = b.get("prompt")
            if isinstance(text, list) and len(text) == 1: text = text[0]
            if not isinstance(text, str) or not text: raise ApiError(400, "prompt must be one non-empty text")
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
        shown = {k: v for k, v in b.items() if k != "tools"} | ({"tools": [t["function"]["name"] for t in tools]} if tools else {})
        shown = json.dumps(pictures.shorten(shown), ensure_ascii=False, indent=1)
        if len(shown) > 400000: shown = shown[:200000] + "\n[cut]\n" + shown[-200000:]
        rec = {"id": rid, "t": time.time(), "path": path, "state": "queued", "model": e.name, "stream": stream, "tools": len(tools), "input": shown, "output": ""}
        app.records.append(rec)
        base = {"id": rid, "object": "chat.completion.chunk" if chat and stream else "chat.completion" if chat else "text_completion", "created": int(time.time()), "model": e.name}
        guest = isinstance(e, Guest)
        parse = lambda: Sorted() if guest else InkParser(tools, stops, not chat, chat and not think and not tools) if e.ink else MuseParser(tools, stops, not chat, chat and not think and not tools) if e.muse else MistralParser(tools, stops) if e.mistral else ArgParser(think, tools, stops, e.tags) if e.tags is not None else DsmlParser(think, tools, stops) if e.dsml else JsonParser(think, tools, stops) if e.json_calls else Parser(think, tools, stops)
        parser, said = parse(), {"reasoning": [], "content": [], "call": []}
        opt, end, finish = b.get("stream_options") or {}, None, "stop"

        def delta(d, why=None, **more):
            c = {"index": 0, "delta": d} if chat else {"index": 0, "text": d.get("content", "")}
            self.event(base | {"choices": [c | {"finish_reason": why, "logprobs": None}]} | more)

        def out(parts):
            for k, v in parts:
                rec["output"] += "\n" + json.dumps(v["function"], ensure_ascii=False) + "\n" if k == "call" else v if said[k] or k != "content" or not said["reasoning"] else "\n\n--- reply ---\n" + v
                said[k].append(v)
                if stream: delta({"tool_calls": [v]} if k == "call" else {"reasoning_content": v} if k == "reasoning" else {"content": v})

        def build():  # the model's own template and defaults are known once it has been loaded
            nonlocal parser, text, think, tools, images
            if text is None:
                text, think, tools, images = app.prompt(b, e)
            parser = parse()
            for k, v in parser.feed(go[0]) if go else (): said[k].append(v)  # the client has this part
            if not chat and (mark := start_mark(e)) and not text.startswith(mark): text = mark + text
            return {"prompt": text, "stop": stops} if guest and not chat else text, app.sampling(b, e), images

        recall, whole = None, b.get("messages")
        if chat and not beside and app.memory and not guest and not go and not aloud and b.get("memory") is not False and not needs_helper(b.get("messages"), e): text, recall = None, lambda: app.remember(b, e, self.gone, rec)
        if stream and b.get("resumable") is True and not self.relayed:
            for k in Tape.old(app.tapes): app.tapes.pop(k, None)
            self.tape = app.tapes[rid] = Tape()
        run = app.beside(e, build, self.gone, rec) if beside else app.generate(e, build, self.gone, rec, go, recall)
        try:
            if self.tape:
                self.begin_stream()
                self.event(base | {"choices": [], "resumable": True})
                if chat: delta({"role": "assistant", "content": ""})
            for m in run:
                ev = m["ev"]
                if stream and not self.streaming:
                    self.begin_stream()
                    if chat and not go: delta({"role": "assistant", "content": ""})
                if ev == "beat" and stream: self.chunk(": working\n\n")
                elif ev == "loops" and stream: self.event(base | {"choices": [], "loops": m["n"]})
                elif ev in ("start", "read") and stream and b.get("return_progress"): self.event(base | {"choices": [], "prompt_progress": {"total": rec["prompt"], "cache": rec["cached"], "processed": rec["at"]}})
                elif ev == "text":
                    out(m["parts"] if "parts" in m else parser.feed(m["text"]))
                    if self.relayed and stream: self.chunk(": said " + json.dumps({"text": None if guest else m["text"], "made": m["n"]}) + "\n\n")
                elif ev == "end":
                    end = m
                    out(parser.feed(m["text"], last=True))
                if parser.stopped: break
            run.close()
            if not parser.stopped:
                if end is None or end["reason"] == "cancel":
                    rec["state"], self.close_connection = "cancelled", True
                    return
                if end["reason"] in ("length", "circles"): finish = "length"
            if said["call"] and finish != "length": finish = "tool_calls"
            if finish == "stop" and not parser.stopped and not beside: app.lower(e)  # not after a tool call: the turn goes on
            m, prompt, cached = end or {}, rec["prompt"], rec["cached"]
            made, read = m.get("made", rec.get("made", 0)), prompt - cached
            usage = {"prompt_tokens": prompt, "completion_tokens": made, "total_tokens": prompt + made, "prompt_tokens_details": {"cached_tokens": cached}}
            per = lambda n, ms: round(n * 1e3 / ms, 1) if ms and n > 0 else None
            timings = {"cache_n": cached, "prompt_n": read, "prompt_ms": m.get("read_ms"), "prompt_per_second": per(read, m.get("read_ms")), "predicted_n": made, "predicted_ms": m.get("write_ms"), "predicted_per_second": per(made - 1, m.get("write_ms")),
                       "first_token_ms": m.get("first_ms"), "draft_rounds": m.get("rounds", 0) if e.args.mtp or m.get("drafted") else 0, "draft_n_accepted": m.get("drafted", 0), "draft_size": e.args.draft if e.args.mtp else 0} | ({"image_n": len(images), "image_ms": m.get("see_ms")} if images else {}) | ({"memory": rec["memory"]} if rec.get("memory", {}).get("dropped") else {})
            rec.update(state="completed", finish=finish, timings=timings, made=made)
            if recall: app.think_ahead(dict(b, messages=whole + [{"role": "assistant", "content": "".join(said["content"])} | ({"tool_calls": [{k: v for k, v in c.items() if k != "index"} for c in said["call"]]} if said["call"] else {})]), e, rec)
            sound = None
            if aloud and (words := omni.sayable("".join(said["content"]))):
                try:
                    with app.helper() as h: sound = {"id": "audio-" + rid, "data": base64.b64encode(h.speak(words, self.voice(b.get("audio")))).decode(), "transcript": words, "format": "wav"}
                except omni.OmniError as x: raise ApiError(500, str(x))
                if stream: delta({"audio": sound})
            if stream:
                delta({}, finish, timings=timings)
                if opt.get("include_usage"): self.event(base | {"choices": [], "usage": usage})
                self.finish_stream()
                return
            body = "".join(said["content"])
            if chat:
                msg = {"role": "assistant", "content": body or (None if said["call"] else "")} | ({"audio": sound} if sound else {})
                if said["reasoning"]: msg["reasoning_content"] = "".join(said["reasoning"])
                if said["call"]: msg["tool_calls"] = [{k: v for k, v in c.items() if k != "index"} for c in said["call"]]
                choice = {"index": 0, "message": msg}
            else: choice = {"index": 0, "text": body}
            self.reply(200, base | {"choices": [choice | {"finish_reason": finish, "logprobs": None}], "usage": usage, "timings": timings})
        except ApiError as x:
            rec.update(state="error", error=x.message)
            raise
        except OSError:
            if rec["state"] != "completed": rec["state"] = "cancelled"
            raise
        finally:
            run.close()
            if self.tape and (not sys.exc_info()[0] or rec["state"] == "cancelled"): self.tape.close()  # after an error, its message still comes
            rec.update(took=time.time() - rec["t"], wait=rec.get("begun", time.time()) - rec["t"])


class Listener(ThreadingHTTPServer):
    daemon_threads, allow_reuse_address = True, False

    def __init__(self, *a):
        self.open = set()
        super().__init__(*a)

    def process_request(self, request, client_address):
        self.open.add(request)
        super().process_request(request, client_address)

    def shutdown_request(self, request):
        self.open.discard(request)
        super().shutdown_request(request)

    def drop(self):
        """Ends all connections, so that browsers and tools open new ones, to the server that comes next."""
        for s in list(self.open):
            try: s.shutdown(socket.SHUT_RDWR)
            except OSError: pass

    def handle_error(self, request, client_address): pass


def read_models(a):
    """The models of a --models file, as options like the command line's. %NAME% stands for an environment variable."""
    downloads.fill_in()
    try:
        listed = json.loads(pathlib.Path(a.models).read_text("utf8"))
        rows = listed["models"]
        if not a.omni and (h := listed.get("omni")): a.omni, a.omni_mmproj, a.omni_device = *(os.path.expandvars(h.get(k, "")) for k in ("file", "vision")), h.get("device", "auto")
    except (OSError, ValueError, KeyError, TypeError) as x: sys.exit(f"cannot read {a.models}: {x}")
    small = os.path.expandvars(listed.get("small_drafter", ""))
    known = {"id": "name", "was": "was", "prune": "prune", "autoprune": "autoprune", "merge": "merge", "thin_order": "thin_order", "thin_by": "thin_by", "thin_spread": "thin_spread", "thin_keep": "thin_keep", "thin_layers": "thin_layers", "draft_most": "draft_most", "draft_sure": "draft_sure", "draft_device": "draft_device", "file": "model", "drafter": "mtp", "draft": "draft", "draft_model": "draft_model", "vision": "mmproj", "template": "template", "tokenizer": "tokenizer", "image_tokens": "image_tokens", "open_think": "open_think", "igpu": "igpu", "device": "device", "context": "context", "seats": "seats", "kv": "kv", "batch": "batch", "park_gib": "park_gib", "load_timeout": "load_timeout", "reserve_system_ram": "reserve_system_ram", "reserve_vram": "reserve_vram", "vram_gib": "vram_gib", "kv_in_vram": "kv_in_vram", "temp": "temp", "no_think": "no_think", "allow_repeats": "allow_repeats", "raise_loops": "raise_loops", "no_save_profile": "no_save_profile", "loop": "loop", "loop_passes": "loop_passes", "llama_server": "guest", "takes": "takes", "image_encoder": "image_encoder", "image_vae": "image_vae", "image_tokenizer": "image_tokenizer", "image_tokenizer2": "image_tokenizer2", "image_family": "image_family", "loras": "loras", "controls": "controls", "depth_model": "depth_model", "fast_lora": "fast_lora", "fast4_lora": "fast4_lora", "mask_lora": "mask_lora", "control_lora": "control_lora", "upscaler": "upscaler", "upscaler_vae": "upscaler_vae", "image_device": "image_device", "music_full": "music_full", "music_encoder": "music_encoder", "music_vae": "music_vae", "music_planner": "music_planner", "music_device": "music_device", "speech_ready": "speech_ready", "speech_design": "speech_design", "speech_clone": "speech_clone", "speech_device": "speech_device", "solid_model": "solid_model", "solid_eyes": "solid_eyes", "video_model": "video_model", "video_encoder": "video_encoder", "video_vae": "video_vae", "video_sound_vae": "video_sound_vae", "video_upscaler": "video_upscaler", "video_filler": "video_filler", "solid_shape": "solid_shape", "solid_colour": "solid_colour", "solid_cutter": "solid_cutter"}
    out = []
    for r in rows:
        if wrong := set(r) - set(known): sys.exit(f"{a.models}: unknown setting {', '.join(sorted(wrong))}")
        m = argparse.Namespace(**vars(a))
        for k, v in r.items(): setattr(m, known[k], os.path.expandvars(v) if k in ("file", "drafter", "draft_model", "vision", "template", "tokenizer", "loop", "llama_server", "image_encoder", "image_vae", "image_tokenizer", "image_tokenizer2", "loras", "controls", "depth_model", "fast_lora", "fast4_lora", "mask_lora", "control_lora", "upscaler", "upscaler_vae", "music_full", "music_encoder", "music_vae", "music_planner", "speech_ready", "speech_design", "speech_clone", "solid_model", "solid_eyes", "solid_shape", "solid_colour", "solid_cutter", "video_model", "video_encoder", "video_vae", "video_sound_vae", "video_upscaler", "video_filler") else v)
        if "llama_server" in r:
            m.guest, m.vram_gib = m.guest or "llama-server.exe", m.vram_gib or 3  # beside another model only if there is room for it
            m.kv, m.mtp = "llama.cpp", None
        m.paints, m.sings, m.sculpts, m.films, m.speaks = "image_encoder" in r or "upscaler" in r, "music_encoder" in r, "solid_eyes" in r, "video_model" in r, any(k in r for k in speech_files.WHOLE)
        if (m.paints or m.sings or m.sculpts or m.films or m.speaks) and m.name:  # its files can also be set on the page, so it stays without them
            for k, _, _ in (anima_files if m.paints and m.image_family == "anima" else image_files if m.paints else music_files if m.sings else speech_files if m.speaks else solid_files if m.sculpts else video_files).PARTS:
                if (f := getattr(m, k)) and not pathlib.Path(f).exists():
                    if "%" not in f: print(f"{m.name}: cannot find {f}", file=sys.stderr, flush=True)  # else its line in local-paths.bat is not set
                    setattr(m, k, None)
            out.append(m)
            continue
        if not m.name or not m.model: sys.exit(f"{a.models}: each model needs an id and a file")
        if not m.draft_model and small and small != m.model: m.draft_model, m.small_on = small, False  # can be turned on, on the page
        if m.draft_model and not pathlib.Path(m.draft_model).is_file(): m.draft_model = None  # the model runs without it
        lost = [f for f in (m.model, m.mtp, m.mmproj, m.template, m.tokenizer, m.loop, m.guest) if f and not pathlib.Path(f).is_file()]
        if lost: print(f"left out {m.name}: cannot find {lost[0]}", file=sys.stderr, flush=True)
        elif any(m.name == o.name for o in out): sys.exit(f"{a.models}: two models are called {m.name}")
        else: out.append(m)
    if all(m.paints or m.sings or m.sculpts or m.films or m.speaks for m in out): print("No model is on this computer yet. The page can download them: tab Downloads.", file=sys.stderr, flush=True)
    return out


def main():
    cores.full_speed()
    a = argparse.ArgumentParser(description="Chat page, monitor and OpenAI-compatible API for balrog4arc.")
    o = a.add_argument
    o("model", nargs="?", help="the GGUF file")
    o("--tune", nargs="?", const="", metavar="MODEL", help="find the fastest settings for a model on this computer, keep them in the folder tuning, and end")
    o("--models", help="a JSON file with several models, swapped as requests ask for them (see models.json)")
    o("--port", type=int, default=8484)
    o("--host", default="127.0.0.1", help="another address opens the server to the network, and then needs --api-key")
    o("--api-key", default=os.environ.get("BALROG_API_KEY"), help="also read from BALROG_API_KEY")
    o("--tunnel", action="store_true", help="make the server reachable from the internet through a Cloudflare tunnel; needs --api-key and Cloudflare's program cloudflared. Without more, the address is a new random one at each start. With a tunnel's token in CLOUDFLARE_TUNNEL_TOKEN, and --tunnel-host, it is your own")
    o("--tunnel-host", metavar="NAME", help="the public name of your own tunnel, such as chat.example.com")
    o("--cloudflared", metavar="PROGRAM", default=os.environ.get("CLOUDFLARED") or None, help="where cloudflared is, if it is not on the PATH (also read from CLOUDFLARED)")
    o("--relay", metavar="URL", help="connect to a relay (serve/relay.py on another machine), so that this server can be used through its address without an open port here. Needs this computer's key in BALROG_RELAY_KEY")
    o("--relay-ca", metavar="FILE", help="the certificate to trust (PEM), if the relay has made its own")
    o("-c", "--context", type=int, default=131072, help="tokens of context (default 131072)")
    o("--mtp", help="GGUF with the MTP layer or a DFlash2 drafter")
    o("--draft-model", metavar="FILE", help="GGUF of an ordinary small model that writes ahead for a model without a drafter of its own, such as Qwen3-0.6B. It may have another vocabulary. It takes about 0.9 GiB of the memory the model runs in")
    a.set_defaults(small_on=True)
    o("--draft-most", type=int, default=3, choices=range(0, 8), metavar="N", help="most tokens that the model of --draft-model writes ahead (default 3; 0: it rests until the page turns it on)")
    o("--draft-device", choices=("auto", "cpu"), default="auto", help="where the universal drafter runs: auto, on the same as the model (default); cpu, on the processor, which leaves about 1 GiB more video memory")
    o("--draft-sure", type=int, default=60, choices=range(1, 100), metavar="P", help="it stops when the chance that all its guesses are right falls below this, in percent (default 60)")
    o("--prune", type=int, default=0, choices=range(0, 101), metavar="P", help="an experiment, for Qwen3.6, Qwen3-Coder-Next, Qwen4 and their kin, Mistral 5, Ling and Hy4 (Inkling: at most 25, of all its experts): leave out this many percent of the experts outside video memory, the least used first. Faster, and the answers get worse. The file is not changed")
    o("--autoprune", action="store_true", help="an experiment, for Mistral 5, Ling and Hy4, instead of --prune: leave out just enough experts that all others fit into video memory and system RAM, so that hardly any has to be read from the drive")
    o("--merge", type=int, default=0, choices=range(0, 101), metavar="P", help="an experiment for the same models: of the experts that pruning left outside video memory, this many percent hand their work to the most similar expert in it")
    o("--thin-order", default="prune", choices=("prune", "merge"), help="which of the two comes first; the second takes its share of what is left (default: prune)")
    o("--thin-by", default="all", choices=("all", "recent"), help="go by the use in all sessions, or since the model was loaded (default: all)")
    o("--thin-spread", default="model", choices=("model", "layer"), help="leave out experts wherever they are used least, or the same share of every layer (default: model)")
    o("--thin-keep", type=int, default=25, choices=range(25, 101), metavar="P", help="the most used experts, in percent of all, that are never left out (at least and by default 25)")
    o("--thin-layers", default="", metavar="L", help="own amounts for some layers, prune/merge: 0-9=0/0,12=50/25")
    o("--loop", help="Qwen4: its Loop adapter (Qwen4-35B-A3B-Loop.safetensors); the core layers run again on a second pass")
    o("--loop-passes", type=int, default=2, choices=(1, 2, 3, 4), help="how often the middle layers run: 2 or 3 with --loop, 1 to 4 for Dory2.0 (default 2)")
    o("--draft", type=int, default=1, choices=(1, 2, 3, 7, 15), help="tokens per draft (default 1: best at long context; 3 is best at short; 7 with a DFlash2 drafter, 15 if its blocks are of 16)")
    o("--mmproj", help="GGUF with the model's vision encoder, for images")
    o("--template", help="a chat template file (jinja), for models whose GGUF has none")
    o("--tokenizer", metavar="FILE", help="for a model file without a tokenizer (Qwen4 Compact): a GGUF of the same model, or its tokenizer.json")
    o("--image-tokens", type=int, default=1024, help="most tokens for one image, 16 to 4096; 1024 is about one megapixel (default 1024)")
    o("--workspace", help="open this project folder at the start: the model on the chat page gets tools to read, change and search files and to run commands there. The page's Workspace button does the same without a restart")
    o("--skills", help="a folder of skills (name/SKILL.md), besides the ones in skills/ and in the workspace's .balrog/skills")
    o("--mcp", metavar="FILE", help="the list of MCP programs whose tools the chat page may offer to the model (default: mcp.json next to the start files; mcp.example.json shows the form)")
    o("--image-encoder", metavar="FILE", help="the model is MOSS-Image, which makes pictures: its prompt reader, Qwen3.5-9B in int8 (.safetensors)")
    o("--image-vae", metavar="FILE", help="with --image-encoder: FLUX.2's image decoder (.safetensors)")
    o("--image-family", choices=("anima",), help="with --image-encoder: the model is Anima, not MOSS-Image. Its prompt reader is Qwen3-0.6B, its VAE Qwen-Image's")
    o("--image-tokenizer2", metavar="FILE", help="with --image-family anima: the tokenizer.json of T5")
    o("--image-tokenizer", metavar="FOLDER", help="with --image-encoder: the folder with vocab.json, merges.txt and tokenizer_config.json of Qwen3.5")
    o("--loras", metavar="FOLDER", help="with --image-encoder: LoRAs that requests may use")
    o("--controls", metavar="FOLDER", help="with --image-family anima: control files (ControlNet-LLLite), which let a second picture steer the one that is made")
    o("--depth-model", metavar="FILE", help="with --image-encoder: Depth Anything 3, mono large (.safetensors), which makes depth maps of pictures and videos, also for control files")
    o("--fast-lora", metavar="FILE", help="with --image-encoder: the LoRA for pictures in 8 steps")
    o("--fast4-lora", metavar="FILE", help="with --image-encoder: the LoRA for pictures in 4 steps")
    o("--mask-lora", metavar="FILE", help="with --image-encoder: AnyPaint's LoRA, used when only marked places of a picture change")
    o("--control-lora", metavar="FILE", help="with --image-encoder: MOSS-Image's control LoRA for color and depth, which lets a color map and a depth map steer the picture")
    o("--upscaler", metavar="FILE", help="SeedVR2-7B in int8 (.safetensors), which makes pictures larger and adds the detail. Alone, without a model, the server only does that")
    o("--upscaler-vae", metavar="FILE", help="with --upscaler: its VAE (.safetensors)")
    o("--image-device", choices=("arc", "xe", "cpu"), help="what makes the pictures: the graphics card (default), the Iris Xe in the processor, or the processor. On the last two a chat model can stay on the card")
    o("--music-encoder", metavar="PATH", help="the model is ACE-Step 1.5 (its folder), which makes songs: the folder of its text encoder, Qwen3-Embedding-0.6B")
    o("--music-full", metavar="PATH", help="with --music-encoder: the folder of the full music model, acestep-v15-base, beside the fast one (turbo). Each request can then choose; the full one is slower and better")
    o("--music-vae", metavar="PATH", help="with --music-encoder: the folder of its sound decoder")
    o("--music-planner", metavar="PATH", help="with --music-encoder: the folder of its song planner with 1.7B, which chooses tempo and key and sketches the song")
    o("--speech-ready", metavar="FOLDER", help="speech with ready-made voices: a folder of Qwen3-TTS CustomVoice")
    o("--speech-design", metavar="FOLDER", help="speech with voices from a description: a folder of Qwen3-TTS VoiceDesign")
    o("--speech-clone", metavar="FOLDER", help="speech with the voice in a recording: a folder of Qwen3-TTS Base")
    o("--speech-device", choices=("arc", "xe"), help="what speaks: the graphics card (default) or the Iris Xe graphics unit")
    o("--music-device", choices=("arc", "xe", "cpu"), help="what makes the songs: the graphics card (default), the Iris Xe graphics unit or the processor")
    o("--solid-model", metavar="FILE", help="Pixal3D multi-view in int8 (.safetensors), which makes 3D models from pictures. Alone, without a model, the server only does that")
    o("--solid-eyes", metavar="FILE", help="with --solid-model: DINOv3 ViT-L with NAF (.safetensors), which reads the pictures")
    o("--solid-shape", metavar="FILE", help="with --solid-model: TRELLIS.2's shape decoder (.safetensors)")
    o("--solid-colour", metavar="FILE", help="with --solid-model: TRELLIS.2's texture decoder (.safetensors)")
    o("--solid-cutter", metavar="FILE", default=os.environ.get("BIREFNET") or None, help="with --solid-model: BiRefNet (.safetensors), which finds the object on any background. Without it, pictures need a plain one")
    o("--video-model", metavar="FILE", help="LTX-2.5 distilled in int8 (.safetensors), which makes videos with sound from words and pictures. Alone, without a model, the server only does that")
    o("--video-encoder", metavar="FILE", help="with --video-model: Gemma 4 12B with LTX-2.5's projection, in int8 (.safetensors)")
    o("--video-vae", metavar="FILE", help="with --video-model: LTX-2.5's video VAE (.safetensors)")
    o("--video-sound-vae", metavar="FILE", help="with --video-model: its audio VAE (.safetensors)")
    o("--video-upscaler", metavar="FILE", help="with --video-model: its latent upscaler, x2 (.safetensors)")
    o("--video-filler", metavar="FILE", help="FILM (film_net_fp16.safetensors), which fills in frames: for --video-model, and for any other video")
    o("--omni", help="GGUF of LFM3-Omni: describes images for models without a vision encoder, hears, speaks and watches videos")
    o("--omni-mmproj", help="its mmproj file")
    o("--in-llama", dest="guest", metavar="LLAMA_SERVER", help="run the model in this llama-server program of llama.cpp instead of balrog4arc's engine, for a model that has no module here")
    o("--takes", type=lambda s: s.split(","), default=None, help="what the model understands besides text, if not what --mmproj suggests: image, audio or image,audio")
    o("--omni-device", choices=("auto", "gpu", "igpu"), default="auto", help="auto: on the graphics card if 5 GiB of VRAM are free when it is needed, otherwise on the graphics unit inside the processor (default). gpu: always the card, loaded before the main model, which gets 4 GiB less. igpu: always the unit inside the processor")
    o("--batch", type=int, default=1024, help="tokens per pass when reading (default 1024)")
    o("--kv", default="int8", help="cache format (default int8)")
    o("--allow-tq2-all", action="store_true", help="offer the tq2 cache format for every model that has it, also for those that forgot too much with it in our tests (they use the next larger one instead). The same for tq3")
    o("--kv-in-vram", type=int, default=0, help="tokens of cache to keep in VRAM (default: all)")
    o("--vram-gib", type=float, default=0, help="cap VRAM use")
    o("--max-temp", type=float, help="the graphics card's temperature in degrees C at which the engine starts to pause between steps, so that it cools. 0: never (default: as last set on the monitor page, at first 80)")
    o("--reserve-system-ram", type=float, metavar="GB", help="system RAM to keep free for other programs when a model is loaded, at least 2 (default: as last set on the monitor page, at first about 5). Large models get slower with more")
    o("--reserve-vram", type=float, metavar="MIB", help="video memory to leave free for the desktop and other programs when a model is loaded, 512 to 8192 MiB (default: as last set on the monitor page, at first 1024). Less can help a model that only just does not fit, on a computer whose screen is hardly used")
    o("--load-timeout", type=float, default=10, help="minutes a model may take to load before it is stopped (default 10, 0: no limit). A large model on a slow drive can need more")
    o("--checkpoints", type=int, default=16, help="points a conversation can go back to without reading it again, in system RAM (default 16)")
    o("--seats", type=int, default=1, choices=(1, 2, 3, 4, 6, 8), help="conversations answered at once, each with the whole context length in video memory (default 1). Only for SmolSwarm and the Qwen3.6 family, up to 4 there. Much faster for agents working side by side")
    o("--park-gib", type=float, default=8, help="system RAM for conversations put aside while another runs (default 8)")
    o("--keep-gib", type=float, help="disk space for conversations saved when a model is unloaded or the server closes (default 8, 0: none)")
    o("--keep-chats", type=int, help="but the newest conversations stay in any case, this many, as long as the drive has room: a chat that leads agents goes through several (default 7, or 0 with --keep-gib)")
    o("--keep-dir", default=str(ROOT / "cache"), help="where to save them (default: cache, beside the server). They hold what was said")
    o("--memory", action="store_true", help="let conversations outgrow the context: the model notes the facts of the older half before it leaves, and what fits a question is brought back. Kept in the folder memory inside --keep-dir. A request with \"memory\": false goes without")
    o("--memory-kb", type=int, default=128, help="room for the facts of one conversation, in KB (default 128; 16 to 4096)")
    o("--auto-restart", action=argparse.BooleanOptionalAction, help="after a crash of the engine or the graphics driver, load the model again and go on with the reply: once per request, at most 3 times in 10 minutes (default: as last set on the monitor page, at first off)")
    o("--temp", type=float, help="default temperature (default: the model's own)")
    o("--open-think", action="store_true", help="the model thinks, but its chat template does not begin the thinking (VibeThinker)")
    o("--device", choices=tuple(options.UNITS), help="what a model for either graphics unit runs on (Dory2.0, VibeThinker, LFM3): arc, the graphics card; xe, the graphics unit inside the processor, so that it may stay loaded beside a model on the card; cpu, the processor itself (VibeThinker and Qwen3 only); auto (default), the card if there is room. The Model tab can change it")
    o("--igpu", action="store_true", help="the same as --device xe")
    o("--archive-dir", default=None, help="where archived chats go, with the model's context, deduplicated and compressed (default: the folder archive inside --keep-dir)")
    o("--archive-pack-mib", type=int, default=512, help="the largest size of one file of the archive, in MiB")
    o("--no-internet-tools", action="store_true", help="no tools for the chat page when it is opened through the tunnel. Otherwise each chat there gets a folder of its own and programs that can reach nothing else")
    o("--no-save-chats", action="store_true", help="leave the chats of the chat page in each browser. Otherwise they are saved in the folder chats of --keep-dir, one JSON file each, for all your browsers")
    o("--no-save-profile", action="store_true", help="do not keep which experts are used. Otherwise that is counted, and the next load places the experts by it")
    o("--no-raise-loops", dest="raise_loops", action="store_false", help="do not go on with more loops when a reply repeats itself (models that can loop)")
    o("--allow-repeats", action="store_true", help="let a reply repeat itself without end. Otherwise thinking that goes in circles is closed, and an answer that does is ended")
    o("--no-think", action="store_true", help="do not think unless a request asks for it")
    o("--open", action=argparse.BooleanOptionalAction, default=False, help="open the chat page in the browser")
    o("--name", help="model name to report (default: the file name)")
    a = a.parse_args()
    for f in (sys.stdout, sys.stderr): f.reconfigure(encoding="utf8", errors="replace")
    options.TQ2_ALL = a.allow_tq2_all
    if a.host not in ("127.0.0.1", "localhost", "::1") and not a.api_key: sys.exit("--host opens the server to the network: set an --api-key too")
    if not 16 <= a.memory_kb <= 4096: sys.exit("--memory-kb must be from 16 to 4096")
    if a.tunnel_host and not a.tunnel: sys.exit("--tunnel-host needs --tunnel")
    token = os.environ.pop("CLOUDFLARE_TUNNEL_TOKEN", "").strip()  # not handed on to the engines
    if a.tunnel:
        try: tunnel.check(a.api_key, a.tunnel_host, token or ("kept" if os.environ.get("BALROG_CHILD") and a.tunnel_host else ""))
        except tunnel.TunnelError as x: sys.exit(str(x))
        if not (cloudflared := tunnel.program(a.cloudflared)): sys.exit(f"cannot find {a.cloudflared or 'cloudflared'}. --tunnel needs Cloudflare's program: https://github.com/cloudflare/cloudflared/releases")
    relay_key = os.environ.pop("BALROG_RELAY_KEY", "").strip()  # not handed on to the engines
    try: target = link.check(a.relay, relay_key, a.relay_ca) if a.relay else None
    except link.LinkError as x: sys.exit(str(x))
    if bool(a.model) == bool(a.models) and not ((a.upscaler or a.solid_model or a.video_model or a.video_filler or a.speech_ready or a.speech_design or a.speech_clone) and not a.model and not a.models): sys.exit("give one model file, or --models with a list")
    if a.keep_chats is None: a.keep_chats = 7 if a.keep_gib is None else 0  # a chat that leads four agents, and two more. Whoever sets a size means it
    if a.keep_gib is None: a.keep_gib = 8
    a.paints, a.sings, a.solid_device, a.video_device = bool(a.image_encoder or a.upscaler), bool(a.music_encoder), None, None
    a.sculpts = bool(a.solid_model and not a.model and not a.models and not a.paints)
    if a.sculpts: a.name = a.name or "pixal3d"
    a.films = bool((a.video_model or a.video_filler) and not a.model and not a.models and not a.paints and not a.sculpts)
    if a.films: a.name = a.name or "ltx-2.5"
    a.speaks = bool((a.speech_ready or a.speech_design or a.speech_clone) and not (a.model or a.models or a.paints or a.sculpts))
    if a.speaks: a.name = a.name or "qwen3-tts"
    if a.paints and a.sings: sys.exit("one model cannot make both pictures and songs: use --models")
    listed = read_models(a) if a.models else [a]
    for m in listed:
        if m.device not in (None, *options.UNITS): sys.exit(f"{m.name}: the device can be " + ", ".join(options.UNITS))
        m.device = m.device or ("xe" if m.igpu else None)
        m.igpu = m.device == "xe"
    for m in listed:
        if m.reserve_vram is not None and not (isinstance(m.reserve_vram, (int, float)) and VRAM_MARGIN[0] <= m.reserve_vram <= VRAM_MARGIN[1]): sys.exit("the video memory to leave free must be {} to {} MiB".format(*VRAM_MARGIN))
    for m in listed:
        if not m.paints: continue
        for k in ("fast_lora", "fast4_lora", "mask_lora", "control_lora", "depth_model", "upscaler", "upscaler_vae"):
            if (f := getattr(m, k)) and not pathlib.Path(f).is_file():
                print(f"{m.name}: cannot find {f}", file=sys.stderr, flush=True)
                setattr(m, k, None)
    for m in listed:
        if m.films and m.video_filler and not pathlib.Path(m.video_filler).is_file():
            print(f"{m.name}: cannot find {m.video_filler}", file=sys.stderr, flush=True)
            m.video_filler = None
    for kind, name in (("paints", "moss-image"), ("paints", "anima"), ("sings", "ace-step"), ("speaks", "qwen3-tts"), ("sculpts", "pixal3d"), ("films", "ltx-2.5")):  # an image, a music, a 3D, a speech and a video model without files, to be set up on the page
        family = "anima" if name == "anima" else None
        if any(getattr(m, kind) and (kind != "paints" or m.image_family == family) for m in listed): continue
        m = argparse.Namespace(**vars(a))
        vars(m).update({k: None for f in (image_files, anima_files, music_files, speech_files, solid_files, video_files) for k, _, _ in f.PARTS} | {k: getattr(a, k) for k in speech_files.WHOLE if kind == "speaks"} | {k: getattr(a, k) for k, _, _ in {"sculpts": solid_files.PARTS, "films": video_files.PARTS}.get(kind, ())} | {"image_device": None, "image_family": family, "music_device": None, "speech_device": a.speech_device if kind == "speaks" else None, "name": name, "speaks": kind == "speaks", "paints": kind == "paints", "sings": kind == "sings", "sculpts": kind == "sculpts", "films": kind == "films", "mtp": None, "mmproj": None, "guest": None, "loop": None, "tokenizer": None, "igpu": False, "takes": None})
        if not any(o.name == m.name for o in listed): listed.append(m)
    if a.tune is not None:  # not a server this time: one model finds its best settings and ends
        found = [m for m in listed if not (m.paints or m.sings or m.sculpts or m.films or m.speaks) and not a.tune or m.name == a.tune]
        if not found or found[0].guest or found[0].paints or found[0].sings or found[0].sculpts or found[0].films or found[0].speaks: sys.exit(f"--tune: no such model here: {a.tune}")
        shared["store"] = options.Store(pathlib.Path(a.keep_dir) / "model-options.json")
        e = Engine(found[0])
        c = e.command()
        c[c.index("--serve")] = "--tune"
        for k in ("--checkpoints", "--park-gib", "--keep-dir", "--keep-gib", "--keep-chats", "--mmproj", "--image-tokens"):
            if k in c: del c[c.index(k):c.index(k) + 2]
        print(f"tuning {e.name}: this takes some minutes, best with nothing else running", flush=True)
        sys.exit(subprocess.call(c, env=e.environment()))
    if a.omni and (lost := [f for f in (a.omni, a.omni_mmproj) if not f or not pathlib.Path(f).is_file()]):
        print(f"no omni model: cannot find {lost[0] or 'one of its two files'}", file=sys.stderr, flush=True)
        a.omni = None
    back = ROOT / "cache" / f"restart-{a.port}.json"  # left by a server that restarts: which model it ran last, and since when conversations were saved
    try: again = json.loads(back.read_text("utf8"))
    except (OSError, ValueError): again = {}
    back.unlink(missing_ok=True)
    try: Handler.app = app = App(a, listed)
    except workspace.ToolError as x: sys.exit(str(x))
    if not app.engines and not app.downloads: sys.exit(f"{app.all[0].name} cannot start: " + "; ".join(f"{p['label']}: {p['wrong']}" for p in app.all[0].options.parts() if p["wrong"]))
    for m in app.engines:
        if not isinstance(m, Maker) and not pathlib.Path(m.args.model).is_file(): sys.exit(f"cannot find {m.args.model}")
    try: web = Listener((a.host, a.port), Handler)
    except OSError as x: sys.exit(f"cannot use port {a.port}: {x}")
    journal.open(ROOT / "cache" / f"server-{a.port}.log")
    journal("server started,", len(app.engines), "models")
    app.web = web
    if a.tunnel:
        note = ROOT / "cache" / f"tunnel-{a.port}.json"  # over a restart the first server keeps the tunnel up, so that its address stays
        app.tunnel = tunnel.Kept(note) if os.environ.get("BALROG_CHILD") else tunnel.Tunnel(cloudflared, f"{'127.0.0.1' if a.host in ('0.0.0.0', 'localhost') else a.host}:{a.port}", note, a.tunnel_host, token or None)
    if target: app.link = link.Link(target, relay_key, ("127.0.0.1" if a.host in ("0.0.0.0", "localhost") else a.host, a.port), app.report)
    if last := next((e for e in app.engines if e.name == again.get("model") and time.time() - again.get("time", 0) < 900), None): app.engine, last.resume = last, again.get("since", 0)
    if last and (talk := next((e for e in app.engines if e.name == again.get("talk") and not isinstance(e, Maker)), None)): app.talked = talk
    if app.engines: app.load(app.engine)
    print(f"balrog4arc: http://{a.host}:{a.port}  (API: http://{a.host}:{a.port}/v1)", flush=True)
    if a.open: webbrowser.open(f"http://127.0.0.1:{a.port}/")
    if hasattr(signal, "SIGBREAK"): signal.signal(signal.SIGBREAK, signal.default_int_handler)  # Ctrl+Break and a closed window end it in order, too
    try: web.serve_forever()
    except KeyboardInterrupt: print("stopping", flush=True)
    finally:
        since = time.time()
        journal("server stopping" if app.leaving != "restart" else "server restarting")
        web.server_close()
        app.close()
        if app.link: app.link.close()
        if app.leaving == "restart":
            try: back.write_text(json.dumps({"model": app.engine.name, "talk": getattr(app.talker(), "name", None), "since": since if app.was_ready else 0, "time": time.time()}), "utf8")
            except OSError as x: print(f"the restart will not bring the conversations back: {x}", file=sys.stderr, flush=True)
        journal("server stopped")
        web.drop()
    if app.leaving == "restart":
        if os.environ.get("BALROG_CHILD"): sys.exit(AGAIN)
        watch(app.tunnel, {"BALROG_RELAY_KEY": relay_key} if a.relay else {})
    if app.tunnel: app.tunnel.close()


def watch(kept=None, env={}):
    """Runs the server again as a child, as often as it asks for that, so that the window and the start file it came from stay the same."""
    c, code = [sys.executable, *sys.orig_argv[1:], "--no-open"], AGAIN
    while code == AGAIN:
        p = subprocess.Popen(c, env=dict(os.environ, BALROG_CHILD="1", **env))
        while True:
            try: code = p.wait(); break
            except KeyboardInterrupt: pass  # the child got it, too, and is saving
    if kept: kept.close()
    sys.stdout.flush()
    os._exit(code)


if __name__ == "__main__": main()
