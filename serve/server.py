"""Local server for balrog4arc: a chat page with a monitor, and an OpenAI-compatible API that coding harnesses can use.

The engine runs as a separate process (balrog.exe --serve), so a GPU failure never takes the server down with it.
Needs Python 3.10+ and jinja2. Nothing here talks to any other machine.
"""
import argparse, codecs, collections, ctypes, datetime, hmac, json, os, pathlib, queue, random, re, select, socket, subprocess, sys, threading, time, uuid, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
JS, CSS, FONT = "text/javascript; charset=utf-8", "text/css; charset=utf-8", "font/woff2"
WEB = {"/": ("index.html", "text/html; charset=utf-8"), "/web/app.js": ("app.js", JS), "/web/markdown.js": ("markdown.js", JS), "/web/app.css": ("app.css", CSS), "/web/tokens.css": ("tokens.css", CSS),
       "/web/favicon.svg": ("favicon.svg", "image/svg+xml"), "/web/fonts/outfit-latin-wght.woff2": ("fonts/outfit-latin-wght.woff2", FONT), "/web/fonts/outfit-latin-ext-wght.woff2": ("fonts/outfit-latin-ext-wght.woff2", FONT)}
BODY_LIMIT = 64 << 20
QUIET = ":no-think"  # added to the model name: answer without thinking. Harnesses can use it for titles and summaries
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class ApiError(Exception):
    def __init__(self, status, message, code=None):
        super().__init__(message)
        self.status, self.message, self.code = status, message, code

    def body(self):
        return {"error": {"message": self.message, "type": "invalid_request_error" if self.status < 500 else "server_error", "param": None, "code": self.code}}


# ---------------------------------------------------------------- GPU sensors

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
        except (OSError, AttributeError): self.devices = []

    def handles(self, fn, *a):
        f, n = getattr(self.z, fn), ctypes.c_uint32(0)
        if f(*a, ctypes.byref(n), None) or not n.value: return []
        h = (ctypes.c_void_p * n.value)()
        return [] if f(*a, ctypes.byref(n), h) else [ctypes.c_void_p(x) for x in h]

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


# ---------------------------------------------------------------- the engine process

class Engine:
    def __init__(self, args):
        self.args, self.lock = args, threading.RLock()
        self.proc, self.state, self.error = None, "stopped", ""  # stopped, loading, ready, failed
        self.info, self.status, self.live = {}, {}, {}
        self.waiting, self.turn = collections.deque(), threading.Condition()
        self.ids, self.log = iter(range(1, 1 << 62)), collections.deque(maxlen=200)
        self.write_total, self.read_rate = 0, 0.0  # tokens written so far; speed of the latest batch read
        self.started, self.template = 0.0, None

    def command(self):
        a = self.args
        c = [str(ROOT / "bin" / "balrog.exe"), a.model, "--serve", "-c", str(a.context), "--batch", str(a.batch), "--kv", a.kv, "--checkpoints", str(a.checkpoints), "--park-gib", str(a.park_gib)]
        if a.mtp: c += ["--mtp", a.mtp, "--draft", str(a.draft)]
        if a.kv_in_vram: c += ["--kv-in-vram", str(a.kv_in_vram)]
        if a.vram_gib: c += ["--vram-gib", str(a.vram_gib)]
        return c

    def start(self):
        with self.lock:
            if self.state in ("loading", "ready"): return
            env = dict(os.environ, ZES_ENABLE_SYSMAN="1", UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS="1")
            base = pathlib.Path(os.environ.get("ONEAPI_ROOT", r"C:\Program Files (x86)\Intel\oneAPI"))
            libs = [base / p for p in ("compiler/2025.3/bin", "2025.3/bin", "umf/latest/bin", "tcm/latest/bin", "tbb/latest/bin")]
            env["PATH"] = os.pathsep.join([str(p) for p in libs if p.is_dir()] + [env.get("PATH", "")])
            self.state, self.error, self.info, self.status, self.started = "loading", "", {}, {}, time.time()
            self.log.clear()
            try:
                self.proc = subprocess.Popen(self.command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, creationflags=HIDDEN | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
            except OSError as x:
                self.state, self.error = "failed", f"could not start balrog.exe: {x}"
                return
            threading.Thread(target=self.hear, args=(self.proc,), daemon=True).start()
            threading.Thread(target=self.errors, args=(self.proc,), daemon=True).start()

    def stop(self):
        with self.lock:
            p = self.proc
            if not p or p.poll() is not None: return
            self.state = "stopped"
            try: self.send(b"quit\n")
            except OSError: pass
        try: p.wait(30)
        except subprocess.TimeoutExpired: p.kill()

    def send(self, data):
        with self.lock:
            self.proc.stdin.write(data)
            self.proc.stdin.flush()

    def errors(self, p):
        for raw in p.stderr:
            s = raw.decode("utf8", "replace").rstrip()
            self.log.append(s)
            print(s, file=sys.stderr, flush=True)

    def hear(self, p):
        why = ""
        for raw in p.stdout:
            try: m = json.loads(raw)
            except ValueError: continue
            ev = m["ev"]
            if ev == "ready":
                m["name"], source = bytes.fromhex(m["name"]).decode("utf8", "replace"), bytes.fromhex(m.pop("template")).decode("utf8")
                try: self.template, self.info, self.state = compile_template(source), m, "ready"
                except jinja2.TemplateError as x:
                    why = f"the model's chat template does not compile: {x}"
                    self.send(b"quit\n")
            elif ev == "status": self.status = m
            elif ev == "fatal": why = bytes.fromhex(m["hex"]).decode("utf8", "replace"); continue  # the waiting request hears of it below
            if q := self.live.get(m.get("id")): q.put(m)
        code = p.wait()
        if p is not self.proc: return
        if self.state != "stopped":
            time.sleep(0.2)
            tail = [s for s in self.log if s.startswith(("ERROR", "REFUSED"))]
            self.error = (why or (tail[-1] if tail else f"the engine stopped without a message (exit code {code})")) + driver_resets(self.started)
            self.state = "failed"
        self.status = {}
        for q in list(self.live.values()): q.put({"ev": "fatal"})

    def down(self):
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

    def generate(self, prompt, p, gone, rec):
        """Yields the engine's events for one reply. Requests take turns in the order they came. gone(): has the client left?"""
        me, i, q = object(), next(self.ids), queue.Queue()
        sent = done = False
        with self.turn: self.waiting.append(me)
        try:
            with self.turn:
                while self.waiting[0] is not me:
                    self.turn.wait(0.5)
                    if gone(): return
            if self.state != "ready": raise self.down()
            rec["state"], rec["begun"], self.live[i] = "reading", time.time(), q
            b = prompt.encode("utf8", "replace")
            head = "gen %d %d %g %d %g %g %g %g %d %d %d\n" % (i, p["max"], p["temperature"], p["top_k"], p["top_p"], p["min_p"], p["presence"], p["frequency"], p["seed"], p["cold"], len(b))
            try: self.send(head.encode() + b)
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
            with self.turn:
                self.waiting.remove(me)
                self.turn.notify_all()


def driver_resets(since):
    """Windows logs event 4101 when it had to restart the graphics driver. Worth telling apart from an ordinary error."""
    t = datetime.datetime.fromtimestamp(since - 1, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    q = f"*[System[Provider[@Name='Display'] and EventID=4101 and TimeCreated[@SystemTime>='{t}']]]"
    try: out = subprocess.run(["wevtutil", "qe", "System", "/q:" + q, "/c:1", "/f:text"], capture_output=True, timeout=20, creationflags=HIDDEN).stdout
    except (OSError, subprocess.SubprocessError): return ""
    return ". Windows had to restart the graphics driver: check the machine before starting the engine again" if out.strip() else ""


# ---------------------------------------------------------------- from messages to a prompt, and back

def compile_template(source):
    def fail(m): raise ApiError(400, m)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda v, indent=None, **_: json.dumps(v, ensure_ascii=False, indent=indent)
    env.globals["raise_exception"] = fail
    env.globals["strftime_now"] = lambda f: datetime.datetime.now().strftime(f)
    return env.from_string(source)


def plain(v):
    """Control tokens inside a message must reach the model as ordinary text, or a file that mentions one would end the turn.
    U+F8FF marks them; the tokenizer removes it."""
    if isinstance(v, str): return v.replace("\uf8ff", "").replace("<|", "<\uf8ff|")
    if isinstance(v, list): return [plain(x) for x in v]
    if isinstance(v, dict): return {plain(k): plain(x) for k, x in v.items()}
    return v


def clean_messages(messages):
    if not isinstance(messages, list) or not messages: raise ApiError(400, "messages must be a non-empty list")
    out, system = [], []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("system", "developer", "user", "assistant", "tool", "function"): raise ApiError(400, "each message needs a role: system, developer, user, assistant or tool")
        c = m.get("content")
        if isinstance(c, list):
            parts = []
            for x in c:
                if isinstance(x, str): parts.append(x)
                elif isinstance(x, dict) and isinstance(x.get("text"), str): parts.append(x["text"])
                elif isinstance(x, dict) and x.get("type") == "refusal": parts.append(str(x.get("refusal", "")))
                else: raise ApiError(400, "this model reads text only: images, audio and files are not supported")
            c = "\n".join(parts)
        elif c is not None and not isinstance(c, str): raise ApiError(400, "content must be text or a list of text parts")
        if m["role"] in ("system", "developer"):  # the template takes them only at the start
            system.append(c or "")
            continue
        r = {"role": "tool" if m["role"] == "function" else m["role"], "content": c or ""}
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
                calls.append({"function": {"name": f["name"], "arguments": a if isinstance(a, dict) else {"arguments": a}}})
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

    def __init__(self, thinking, tools, stops):
        self.state, self.buf, self.stops, self.stopped, self.begun, self.calls = "think" if thinking else "text", "", [s for s in stops if s], False, False, 0
        self.schemas = {t["function"]["name"]: (t["function"].get("parameters") or {}).get("properties") or {} for t in tools}

    def emit(self, out, text):
        if not self.begun: text = text.lstrip("\r\n")
        if text:
            self.begun = True
            out.append(("reasoning" if self.state == "think" else "content", text))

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
                else: self.emit(out, raw)
                if not self.buf: break
                continue
            tags = [("</think>", "text")] if self.state == "think" else [(s, "stop") for s in self.stops]
            if self.schemas: tags.append((self.THINK_CALL if self.state == "think" else self.CALL, "call"))
            hit = min(((i, -len(t), t, to) for t, to in tags if (i := self.buf.find(t)) >= 0), default=None)
            if hit:
                i, _, tag, to = hit
                self.emit(out, self.buf[:i] if to == "stop" else self.buf[:i].rstrip())
                self.buf = self.buf[i if to == "call" else i + len(tag):]
                if to == "stop": self.stopped = True
                else: self.state, self.begun = to, False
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


# ---------------------------------------------------------------- HTTP

class App:
    def __init__(self, args):
        self.args, self.engine, self.records, self.sensors = args, Engine(args), collections.deque(maxlen=100), Sensors()
        self.samples, self.name = collections.deque(maxlen=900), args.name or pathlib.Path(args.model).stem
        threading.Thread(target=self.sample, daemon=True).start()

    def sample(self):
        e, w0, t0 = self.engine, 0, time.time()
        while True:
            time.sleep(1)
            t, w = time.time(), e.write_total
            s = {"t": round(t, 2), "read": round(e.read_rate, 1), "write": round((w - w0) / (t - t0), 1)}
            try: s.update(self.sensors.read())
            except OSError: pass
            self.samples.append(s)
            w0, t0 = w, t

    def number(self, b, key, default, lo, hi):
        v = default if b.get(key) is None else b[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi: raise ApiError(400, f"{key} must be a number from {lo} to {hi}")
        return v

    def sampling(self, b):
        i, a, n = self.engine.info, self.args, self.number
        most = b.get("max_completion_tokens") if b.get("max_completion_tokens") is not None else b.get("max_tokens")
        if most is not None and (isinstance(most, bool) or not isinstance(most, int)): raise ApiError(400, "max_tokens must be a whole number")
        if b.get("n") not in (None, 1): raise ApiError(400, "n must be 1")
        if b.get("logprobs") or b.get("logit_bias"): raise ApiError(400, "logprobs and logit_bias are not supported")
        if (b.get("response_format") or {}).get("type", "text") != "text": raise ApiError(400, "response_format is not supported: ask for JSON in the prompt, or use a tool")
        seed = b.get("seed")
        return {"cold": b.get("cache_prompt") is False, "max": a.context if most is None or most <= 0 else min(most, a.context), "seed": random.getrandbits(63) if not isinstance(seed, int) or seed < 0 else seed & (1 << 63) - 1,
                "temperature": n(b, "temperature", a.temp if a.temp is not None else i.get("temperature", 1), 0, 5), "top_p": n(b, "top_p", i.get("top_p", 0.95), 0, 1), "top_k": int(n(b, "top_k", i.get("top_k", 20), -1, 1 << 30)),
                "min_p": n(b, "min_p", 0, 0, 1), "presence": n(b, "presence_penalty", 0, -2, 2), "frequency": n(b, "frequency_penalty", 0, -2, 2)}

    def stops(self, b):
        s = b.get("stop")
        s = [s] if isinstance(s, str) else s or []
        if not isinstance(s, list) or not all(isinstance(x, str) for x in s) or len(s) > 16: raise ApiError(400, "stop must be text, or up to 16 texts")
        return s

    def prompt(self, b):
        if self.engine.template is None or self.engine.state != "ready": raise self.engine.down()
        tools = b.get("tools") or []
        if not isinstance(tools, list) or not all(isinstance(t, dict) and isinstance(t.get("function"), dict) and isinstance(t["function"].get("name"), str) for t in tools): raise ApiError(400, "tools must be a list of functions with names")
        if b.get("tool_choice") == "none": tools = []
        kw = b.get("chat_template_kwargs")
        kw = kw if isinstance(kw, dict) else {}
        think = kw.get("enable_thinking")
        if think is None: think = not self.args.no_think and b.get("reasoning_effort") not in ("none", "minimal") and not str(b.get("model", "")).endswith(QUIET)
        more = {"preserve_thinking": True} if kw.get("preserve_thinking") else {}
        try: text = self.engine.template.render(messages=plain(clean_messages(b.get("messages"))), tools=plain(tools) or None, add_generation_prompt=True, enable_thinking=bool(think), **more)
        except jinja2.TemplateError as x: raise ApiError(400, f"the chat template rejected these messages: {x}")
        return text, bool(think), tools


class Handler(BaseHTTPRequestHandler):
    protocol_version, server_version, sys_version = "HTTP/1.1", "balrog4arc", ""
    app: App = None
    streaming = False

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
        if a.host in local and urlsplit("//" + host).hostname not in local: raise ApiError(403, "unexpected Host header")
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != host: raise ApiError(403, "requests from other web sites are not allowed")
        if a.api_key and path.startswith(("/v1/", "/api/", "/chat/", "/completions", "/models")):
            given = self.headers.get("Authorization", "").removeprefix("Bearer ")
            if not hmac.compare_digest(given.encode(), a.api_key.encode()): raise ApiError(401, "wrong or missing API key", "invalid_api_key")

    def gone(self):
        try: return bool(select.select([self.connection], [], [], 0)[0]) and self.connection.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError): return True

    def handle_one(self, fn):
        self.streaming = False
        try:
            path = urlsplit(self.path).path
            self.allowed(path)
            fn(path)
            return
        except ApiError as x: status, body = x.status, x.body()
        except (ConnectionError, TimeoutError):
            self.close_connection = True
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
        if path == "/monitor": path = "/"
        if path in WEB:
            name, kind = WEB[path]
            policy = "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
            return self.reply(200, (HERE / "web" / name).read_bytes(), kind, (("Content-Security-Policy", policy),))
        if path in ("/health", "/v1/health"): return self.reply(200 if e.state == "ready" else 503, {"status": "ok" if e.state == "ready" else e.state})
        if path in ("/v1/models", "/models"):
            ctx = app.args.context
            return self.reply(200, {"object": "list", "data": [{"id": name, "object": "model", "created": int(e.started), "owned_by": "balrog4arc", "context_length": ctx, "max_model_len": ctx, "meta": {"n_ctx": ctx, "n_ctx_train": e.info.get("trained_context")}} for name in (app.name, app.name + QUIET)]})
        if path == "/api/state":
            m = re.search(r"(?:^|&)since=([0-9.]{1,20})(?:&|$)", urlsplit(self.path).query)
            since = float(m[1]) if m and m[1].count(".") < 2 and m[1] != "." else 0
            rows = [{k: v for k, v in r.items() if k not in ("input", "output")} for r in reversed(list(app.records))]
            return self.reply(200, {"now": time.time(), "model": app.name, "state": e.state, "error": e.error, "loading_s": time.time() - e.started if e.state == "loading" else 0, "info": e.info, "status": e.status, "context": app.args.context,
                                    "kv": app.args.kv, "draft": app.args.draft if app.args.mtp else 0, "queued": max(0, len(e.waiting) - 1), "samples": [s for s in list(app.samples) if s["t"] > since], "requests": rows})
        if path.startswith("/api/requests/"):
            for r in list(app.records):
                if r["id"] == path.rsplit("/", 1)[1]: return self.reply(200, r)
        raise ApiError(404, "not found")

    def body(self):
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
        try: b = json.loads(raw or b"{}")
        except ValueError: raise ApiError(400, "the request is not valid JSON")
        if not isinstance(b, dict): raise ApiError(400, "the request must be a JSON object")
        return b

    def post(self, path):
        b, e = self.body(), self.app.engine
        if path in ("/v1/chat/completions", "/chat/completions"): return self.complete(path, b, True)
        if path in ("/v1/completions", "/completions"): return self.complete(path, b, False)
        if path == "/api/engine/start": e.start()
        elif path == "/api/engine/stop": e.stop()
        elif path == "/api/tokenize":
            text = self.app.prompt(b)[0] if "messages" in b else b.get("text", "")
            if not isinstance(text, str): raise ApiError(400, "text must be text")
            return self.reply(200, {"tokens": e.count(text)})
        else: raise ApiError(404, "not found")
        self.reply(200, {"state": e.state})

    # streaming, as server-sent events
    def begin_stream(self):
        self.streaming = True
        self.send_response(200)
        for k, v in (("Content-Type", "text/event-stream"), ("Cache-Control", "no-cache"), ("Transfer-Encoding", "chunked")): self.send_header(k, v)
        self.end_headers()

    def chunk(self, s):
        d = s.encode("utf8", "replace")
        self.wfile.write(b"%x\r\n%s\r\n" % (len(d), d))
        self.wfile.flush()

    def event(self, obj): self.chunk("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n")

    def finish_stream(self):
        self.chunk("data: [DONE]\n\n")
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def complete(self, path, b, chat):
        app, stream = self.app, bool(b.get("stream"))
        p, stops = app.sampling(b), app.stops(b)
        if chat: text, think, tools = app.prompt(b)
        else:
            text, think, tools = b.get("prompt"), False, []
            if isinstance(text, list) and len(text) == 1: text = text[0]
            if not isinstance(text, str) or not text: raise ApiError(400, "prompt must be one non-empty text")
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
        shown = {k: v for k, v in b.items() if k != "tools"} | ({"tools": [t["function"]["name"] for t in tools]} if tools else {})
        shown = json.dumps(shown, ensure_ascii=False, indent=1)
        if len(shown) > 400000: shown = shown[:200000] + "\n[cut]\n" + shown[-200000:]
        rec = {"id": rid, "t": time.time(), "path": path, "state": "queued", "stream": stream, "tools": len(tools), "input": shown, "output": ""}
        app.records.append(rec)
        base = {"id": rid, "object": "chat.completion.chunk" if chat and stream else "chat.completion" if chat else "text_completion", "created": int(time.time()), "model": app.name}
        parser, said = Parser(think, tools, stops), {"reasoning": [], "content": [], "call": []}
        opt, end, finish = b.get("stream_options") or {}, None, "stop"

        def delta(d, why=None, **more):
            c = {"index": 0, "delta": d} if chat else {"index": 0, "text": d.get("content", "")}
            self.event(base | {"choices": [c | {"finish_reason": why, "logprobs": None}]} | more)

        def out(parts):
            for k, v in parts:
                rec["output"] += "\n" + json.dumps(v["function"], ensure_ascii=False) + "\n" if k == "call" else v if said[k] or k != "content" or not said["reasoning"] else "\n\n--- reply ---\n" + v
                said[k].append(v)
                if stream: delta({"tool_calls": [v]} if k == "call" else {"reasoning_content": v} if k == "reasoning" else {"content": v})

        run = app.engine.generate(text, p, self.gone, rec)
        try:
            for m in run:
                ev = m["ev"]
                if stream and not self.streaming:
                    self.begin_stream()
                    if chat: delta({"role": "assistant", "content": ""})
                if ev == "beat" and stream: self.chunk(": working\n\n")
                elif ev in ("start", "read") and stream and b.get("return_progress"): self.event(base | {"choices": [], "prompt_progress": {"total": rec["prompt"], "cache": rec["cached"], "processed": rec["at"]}})
                elif ev == "text": out(parser.feed(m["text"]))
                elif ev == "end":
                    end = m
                    out(parser.feed(m["text"], last=True))
                if parser.stopped: break
            run.close()
            if not parser.stopped:
                if end is None or end["reason"] == "cancel":
                    rec["state"], self.close_connection = "cancelled", True
                    return
                if end["reason"] == "length": finish = "length"
            if said["call"] and finish != "length": finish = "tool_calls"
            m, prompt, cached = end or {}, rec["prompt"], rec["cached"]
            made, read = m.get("made", rec.get("made", 0)), prompt - cached
            usage = {"prompt_tokens": prompt, "completion_tokens": made, "total_tokens": prompt + made, "prompt_tokens_details": {"cached_tokens": cached}}
            per = lambda n, ms: round(n * 1e3 / ms, 1) if ms and n > 0 else None
            timings = {"cache_n": cached, "prompt_n": read, "prompt_ms": m.get("read_ms"), "prompt_per_second": per(read, m.get("read_ms")), "predicted_n": made, "predicted_ms": m.get("write_ms"), "predicted_per_second": per(made - 1, m.get("write_ms")),
                       "first_token_ms": m.get("first_ms"), "draft_rounds": m.get("rounds", 0) if app.args.mtp else 0, "draft_n_accepted": m.get("drafted", 0)}
            rec.update(state="completed", finish=finish, timings=timings, made=made)
            if stream:
                delta({}, finish, timings=timings)
                if opt.get("include_usage"): self.event(base | {"choices": [], "usage": usage})
                self.finish_stream()
                return
            body = "".join(said["content"])
            if chat:
                msg = {"role": "assistant", "content": body or (None if said["call"] else "")}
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
            rec.update(took=time.time() - rec["t"], wait=rec.get("begun", time.time()) - rec["t"])


class Listener(ThreadingHTTPServer):
    daemon_threads, allow_reuse_address = True, False

    def handle_error(self, request, client_address): pass


def main():
    a = argparse.ArgumentParser(description="Chat page, monitor and OpenAI-compatible API for balrog4arc.")
    o = a.add_argument
    o("model", help="the GGUF file")
    o("--port", type=int, default=8484)
    o("--host", default="127.0.0.1", help="another address opens the server to the network, and then needs --api-key")
    o("--api-key", default=os.environ.get("BALROG_API_KEY"), help="also read from BALROG_API_KEY")
    o("-c", "--context", type=int, default=131072, help="tokens of context (default 131072)")
    o("--mtp", help="GGUF with the MTP layer or a DFlash2 drafter")
    o("--draft", type=int, default=1, choices=(1, 2, 3, 7), help="tokens per draft (default 1: best at long context; 3 is best at short; 7 with a DFlash2 drafter)")
    o("--batch", type=int, default=1024, help="tokens per pass when reading (default 1024)")
    o("--kv", default="int8", help="cache format (default int8)")
    o("--kv-in-vram", type=int, default=0, help="tokens of cache to keep in VRAM (default: all)")
    o("--vram-gib", type=float, default=0, help="cap VRAM use")
    o("--checkpoints", type=int, default=16, help="points a conversation can go back to without reading it again, in system RAM (default 16)")
    o("--park-gib", type=float, default=8, help="system RAM for conversations put aside while another runs (default 8)")
    o("--temp", type=float, help="default temperature (default: the model's own)")
    o("--no-think", action="store_true", help="do not think unless a request asks for it")
    o("--open", action=argparse.BooleanOptionalAction, default=False, help="open the chat page in the browser")
    o("--name", help="model name to report (default: the file name)")
    a = a.parse_args()
    for f in (sys.stdout, sys.stderr): f.reconfigure(encoding="utf8", errors="replace")
    if a.host not in ("127.0.0.1", "localhost", "::1") and not a.api_key: sys.exit("--host opens the server to the network: set an --api-key too")
    if not pathlib.Path(a.model).is_file(): sys.exit(f"cannot find {a.model}")
    Handler.app = app = App(a)
    try: web = Listener((a.host, a.port), Handler)
    except OSError as x: sys.exit(f"cannot use port {a.port}: {x}")
    app.engine.start()
    print(f"balrog4arc: http://{a.host}:{a.port}  (API: http://{a.host}:{a.port}/v1)", flush=True)
    if a.open: webbrowser.open(f"http://127.0.0.1:{a.port}/")
    try: web.serve_forever()
    except KeyboardInterrupt: print("stopping", flush=True)
    finally: app.engine.stop()


if __name__ == "__main__": main()
