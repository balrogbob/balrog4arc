#!/usr/bin/env python3
"""One address for many computers that run balrog4arc.

This program runs on a server that everyone can reach. The computers with the graphics cards connect out to it, so they can sit behind a router or a
firewall without an open port. It passes each request to one of them: a conversation stays on the computer that has read it already, and when that
computer fails, another one goes on with the reply. It needs Python 3.9 or newer and nothing else, on Linux, Windows or macOS. No GPU.

    python3 relay.py --add-machine office-1     prints the key for that computer
    python3 relay.py --add-person anna          prints the key for that person
    python3 relay.py --host 0.0.0.0 --cert fullchain.pem --cert-key privkey.pem

How a computer is connected: it opens one connection that says how it is doing (models, how busy), and a few that wait for work. A request goes down
a waiting connection as one line of JSON and its body; the reply comes back in pieces with their length in front; then that connection is closed and
the computer opens a new one. So a connection that breaks always means one reply that has to go on elsewhere."""
import argparse, asyncio, collections, hashlib, hmac, ipaddress, json, os, pathlib, re, secrets, signal, ssl, sys, time

VERSION = "1"  # both ends have to speak the same
UPGRADE = "balrog-relay"
BODY_LIMIT, HEAD_LIMIT, LINE = 64 << 20, 64 << 10, 256 << 10
QUIET = ":no-think"
BEAT, SILENT = 5, 20    # a computer reports every 5 s, and counts as gone after 20 s without a word
PING, PONG = 25, 15     # waiting connections are tried out this often, which also keeps routers from forgetting them
GRACE = 20              # how long a request waits for a computer to come back when none is there
MOVES = 2               # how often one request may move on. More, and a request that crashes computers would go through all of them
CHAT = ("/v1/chat/completions", "/chat/completions")
TEXT = ("/v1/completions", "/completions")
MEDIA = ("/v1/audio/transcriptions", "/v1/audio/speech", "/api/watch")
PASSED = (*CHAT, *TEXT, *MEDIA, "/api/tokenize")  # nothing else of a computer can be reached from here
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,39}")
JS, CSS, FONT = "text/javascript; charset=utf-8", "text/css; charset=utf-8", "font/woff2"
WEB = {"/": ("index.html", "text/html; charset=utf-8"), "/web/app.js": ("app.js", JS), "/web/markdown.js": ("markdown.js", JS), "/web/app.css": ("app.css", CSS), "/web/tokens.css": ("tokens.css", CSS), "/web/gallery.css": ("gallery.css", CSS), "/web/gallery.js": ("gallery.js", JS), "/web/catalog.js": ("catalog.js", JS), "/web/edit.js": ("edit.js", JS), "/web/favicon.svg": ("favicon.svg", "image/svg+xml"),
       "/web/fonts/outfit-latin-wght.woff2": ("fonts/outfit-latin-wght.woff2", FONT), "/web/fonts/outfit-latin-ext-wght.woff2": ("fonts/outfit-latin-ext-wght.woff2", FONT)}
POLICY = "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
REASONS = {101: "Switching Protocols", 200: "OK", 400: "Bad Request", 401: "Unauthorized", 403: "Forbidden", 404: "Not Found", 409: "Conflict", 411: "Length Required", 413: "Content Too Large", 426: "Upgrade Required", 431: "Request Header Fields Too Large", 500: "Internal Server Error", 502: "Bad Gateway", 503: "Service Unavailable"}


class Refused(Exception):
    def __init__(self, status, message, code=None):
        super().__init__(message)
        self.status, self.message, self.code = status, message, code

    def body(self): return {"error": {"message": self.message, "type": "invalid_request_error" if self.status < 500 else "server_error", "param": None, "code": self.code}}


class Lost(Exception):
    """The computer at work on a request is gone, or its engine is."""


class Left(Exception):
    """The client is gone."""


def say(*a): print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- HTTP, as much of it as is needed here and in link.py

async def read_head(r):
    """The first line and the headers of a message, or None if the connection was closed before it."""
    try: raw = await r.readuntil(b"\r\n\r\n")
    except asyncio.IncompleteReadError as x:
        if x.partial.strip(): raise Refused(400, "the request was cut off")
        return None
    except asyncio.LimitOverrunError: raise Refused(431, "the headers are too long")
    if len(raw) > HEAD_LIMIT: raise Refused(431, "the headers are too long")
    first, *lines = raw.decode("latin1")[:-4].split("\r\n")
    h = {}
    for l in lines:
        k, colon, v = l.partition(":")
        if not colon or not re.fullmatch(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", k): raise Refused(400, "bad header")
        k = k.lower()
        if k in h and k in ("content-length", "transfer-encoding", "host", "authorization"): raise Refused(400, f"{k} is given twice")
        h[k] = v.strip()
    return first, h


async def pieces(r, h):
    """The body of a message, as it arrives."""
    if "transfer-encoding" in h:
        if h["transfer-encoding"].lower() != "chunked" or "content-length" in h: raise Refused(400, "bad Transfer-Encoding")
        while True:
            size = (await r.readline()).split(b";")[0].strip()
            if not re.fullmatch(rb"[0-9A-Fa-f]{1,8}", size): raise Refused(400, "bad chunked body")
            size = int(size, 16)
            if size > BODY_LIMIT: raise Refused(413, "the body is too large")
            if not size:
                while (await r.readline()).strip(): pass
                return
            yield await r.readexactly(size)
            await r.readexactly(2)
    elif h.get("content-length", "0") != "0":
        if not re.fullmatch(r"[0-9]{1,12}", h["content-length"]): raise Refused(400, "bad Content-Length")
        left = int(h["content-length"])
        if left > BODY_LIMIT: raise Refused(413, "the body is too large")
        while left:
            d = await r.read(min(left, 65536))
            if not d: raise asyncio.IncompleteReadError(b"", left)
            left -= len(d)
            yield d


async def whole(r, h):
    out, size = [], 0
    async for d in pieces(r, h):
        size += len(d)
        if size > BODY_LIMIT: raise Refused(413, "the body is too large")
        out.append(d)
    return b"".join(out)


def shut(w):
    try: w.transport.abort()
    except Exception: pass


# ---------------------------------------------------------------- keys

class Keys:
    """Who may use the relay. The file holds only fingerprints of the keys, and is read again when it changes."""
    def __init__(self, path):
        self.path, self.stamp, self.all = pathlib.Path(path), None, {"machines": {}, "people": {}}
        self.look()

    def look(self):
        try:
            stamp = self.path.stat().st_mtime_ns
            if stamp == self.stamp: return
            d = json.loads(self.path.read_text("utf8"))
            self.all = {k: {str(n): str(f) for n, f in d.get(k, {}).items()} for k in ("machines", "people")}
            self.stamp = stamp
        except FileNotFoundError: self.all, self.stamp = {"machines": {}, "people": {}}, None
        except (OSError, ValueError, AttributeError) as x: say("the key file cannot be read, so the last keys stay:", x)

    def save(self):
        new = self.path.with_suffix(".new")
        with os.fdopen(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf8") as f: json.dump(self.all, f, indent=1)
        os.replace(new, self.path)

    def add(self, kind, name):
        if not NAME.fullmatch(name): sys.exit("a name has up to 40 letters, digits, dots, dashes and underscores")
        key, old = ("bm-" if kind == "machines" else "bp-") + secrets.token_urlsafe(32), name in self.all[kind]
        self.all[kind][name] = hashlib.sha256(key.encode()).hexdigest()
        self.save()
        print(f"{'New key' if old else 'Key'} for {name}. It is shown only this once{', and the old one no longer works' if old else ''}:\n{key}")

    def remove(self, name):
        if not any(d.pop(name, None) for d in self.all.values()): sys.exit(f"there is no key for {name}")
        self.save()
        print(f"{name} can no longer connect.")

    def who(self, kind, given):
        f, found = hashlib.sha256(given.encode("utf8", "replace")).hexdigest(), None
        for name, want in self.all[kind].items():
            if hmac.compare_digest(f, want): found = name
        return found


# ---------------------------------------------------------------- the computers

class Machine:
    def __init__(self, name, ident, w):
        self.name, self.id, self.w = name, ident, w
        self.heard = self.since = time.time()
        self.told, self.models, self.active, self.done, self.used = {}, {}, 0, 0, 0.0
        self.idle, self.working, self.more = collections.deque(), set(), asyncio.Event()

    def tell(self, told):
        self.heard, self.told = time.time(), told
        self.models = {str(m["id"]): m for m in told.get("models", []) if isinstance(m, dict) and "id" in m}

    def load(self): return self.active + int(self.told.get("others") or 0)  # others: requests made at that computer itself
    def can(self, model): return model in self.models and bool(self.models[model].get("usable"))
    def resumes(self): return bool(self.told.get("resumes"))  # tells the model's own words along with a reply, and can go on from them
    def ready(self, model): return self.models.get(model, {}).get("state") == "ready"

    async def take(self):
        """A connection that waits for work."""
        end = time.time() + 10
        while True:
            while self.idle:
                s = self.idle.popleft()
                if not s.r.at_eof() and not s.w.is_closing(): return s
            self.more.clear()
            try: await asyncio.wait_for(self.more.wait(), max(0.01, end - time.time()))
            except asyncio.TimeoutError: raise Lost(f"{self.name} opened no connection")


class Slot:
    """A connection of a computer that waits for a request."""
    def __init__(self, r, w): self.r, self.w, self.taken, self.over = r, w, asyncio.Event(), asyncio.Event()


class Reply:
    """What the client has got so far. A reply that moves to another computer goes on from here."""
    def __init__(self, w, stream):
        self.w, self.stream, self.begun, self.id, self.created = w, stream, False, None, None
        self.held, self.text, self.made, self.whole, self.role = [], "", 0, True, False  # whole: the text says all there is, so another computer can go on
        self.moves = self.words = 0

    async def begin(self):
        if self.begun: return
        self.begun = True
        self.w.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nTransfer-Encoding: chunked\r\n\r\n")

    async def send(self, d):
        await self.begin()
        self.w.write(b"%x\r\n%s\r\n" % (len(d), d))
        await self.w.drain()

    async def event(self, o): await self.send(b"data: " + json.dumps(o, ensure_ascii=False).encode("utf8", "replace") + b"\n\n")

    async def end(self):
        self.w.write(b"0\r\n\r\n")
        await self.w.drain()

    async def flush(self):
        held, self.held = self.held, []
        for o in held:
            for c in o.get("choices") or []:
                d = c.get("delta") or {}
                if d.get("role") and self.moves and self.role: d.pop("role")
                self.role |= "role" in d
                self.words += bool(d.get("content") or c.get("text") or d.get("tool_calls"))
            if self.id: o["id"], o["created"] = self.id, self.created
            else: self.id, self.created = o.get("id"), o.get("created")
            await self.event(o)


class Relay:
    def __init__(self, a, keys):
        self.a, self.keys, self.machines, self.news = a, keys, {}, asyncio.Event()
        self.talks, self.last, self.known = collections.OrderedDict(), {}, set()  # conversations and people, and the computer each was with

    # ---- where a request goes

    def alive(self): return [m for m in self.machines.values() if time.time() - m.heard < SILENT]

    def names(self):
        out = {}
        for m in self.alive():
            for k, v in m.models.items():
                o = out.setdefault(k, dict(v, usable=False, state="stopped"))
                o["usable"] |= bool(v.get("usable"))
                o["vision"] = bool(o.get("vision") or v.get("vision"))
                o["context"] = min(o.get("context") or 0, v.get("context") or 0)
                if v.get("state") == "ready": o["state"] = "ready"
        self.known |= out.keys()
        return out

    def model(self, asked, who):
        """The model a request means. As on a single server, any name will do when there is only one."""
        name, all_ = str(asked or "").removesuffix(QUIET), self.names()
        if name in all_ or name in self.known: return name
        if not all_: return None
        if len(all_) == 1: return next(iter(all_))
        if name and name != "any": raise Refused(404, f"there is no model named {name}. There is: " + ", ".join(sorted(all_)), "model_not_found")
        old = self.last.get(who, (None, None))[1]
        if old in all_: return old
        free = sorted(self.alive(), key=lambda m: (m.load(), m.used))
        return next((m.told["model"] for m in free if m.told.get("model") in m.models), next(iter(all_)))

    @staticmethod
    def marks(who, model, b):
        """A fingerprint for every point of a conversation, the longest first. The next request of the same conversation starts with one of them."""
        h, out = hashlib.sha256(f"{who}\0{model}\0".encode()), []
        if isinstance(b.get("messages"), list):
            spoken = False
            for m in b["messages"]:
                h.update(json.dumps(m, sort_keys=True, ensure_ascii=False).encode("utf8", "replace") + b"\0")
                spoken |= isinstance(m, dict) and m.get("role") == "user"
                if spoken: out.append(h.copy().digest()[:16])
        elif isinstance(b.get("prompt"), str):
            h.update(b["prompt"][:4000].encode("utf8", "replace"))
            out.append(h.digest()[:16])
        return out[::-1]

    def choose(self, who, model, marks, path, sees, not_, resumes=False):
        fit = [m for m in self.alive() if m not in not_ and (m.told.get("omni") if path in MEDIA else model is None or m.can(model)) and (m.resumes() or not resumes)]
        if sees: fit = [m for m in fit if m.models.get(model, {}).get("vision")] or fit
        if not fit: return None
        for k in marks:  # the computer that has read this conversation, even if it is busy: waiting is quicker than reading again
            if (n := self.talks.get(k)) and (m := next((m for m in fit if m.name == n), None)): return m
        home = self.last.get(who, (None, None))[0]
        # a new conversation: where this person was last if it is free, else where the model is loaded and the line is shortest
        return min(fit, key=lambda m: (m.load() + (0 if model is None or m.ready(model) else 1), m.name != home, m.used))

    def remember(self, who, model, marks, m):
        m.used = time.time()
        self.last[who] = (m.name, model)
        if marks:
            self.talks[marks[0]] = m.name
            self.talks.move_to_end(marks[0])
            while len(self.talks) > 50000: self.talks.popitem(last=False)

    # ---- one request

    async def carry(self, m, path, kind, raw, reply, client):
        """Has computer m answer. Returns (status, type, body) of an answer that comes in one piece, or None when a stream has been passed on."""
        s = await m.take()
        m.active += 1
        m.working.add(s)

        async def work():
            s.w.write(json.dumps({"path": path, "type": kind, "length": len(raw)}).encode() + b"\n" + raw)
            await s.w.drain()
            head = b"\n"
            while head == b"\n": head = await s.r.readline()  # late answers to pings
            if not head: raise Lost("no answer")
            head = json.loads(head)
            streams = reply.stream and head["status"] == 200 and head["type"].startswith("text/event-stream")
            buf, all_ = b"", []
            while True:
                n = int.from_bytes(await s.r.readexactly(4), "big")
                if n > BODY_LIMIT: raise Lost("bad answer")
                if not n: break
                d = await s.r.readexactly(n)
                if not streams: all_.append(d); continue
                buf += d
                while (i := buf.find(b"\n\n")) >= 0:
                    e, buf = buf[:i], buf[i + 2:]
                    if await self.pass_on(e, reply): return None
            if streams: raise Lost("the reply broke off")
            out = b"".join(all_)
            if head["status"] >= 500 and self.engine_failed(out): raise Lost("its engine failed")
            return head["status"], head["type"], out

        job = asyncio.ensure_future(work())
        try:
            while True:
                await asyncio.wait({job}, timeout=0.5)
                if job.done(): return job.result()
                if client.at_eof(): raise Left()
                if self.machines.get(m.name) is not m and time.time() - m.heard > SILENT: raise Lost("silent")
        except (OSError, EOFError, ValueError, KeyError) as x:
            if client.at_eof() or reply.w.is_closing(): raise Left()
            raise Lost(type(x).__name__)
        finally:
            job.cancel()
            await asyncio.gather(job, return_exceptions=True)
            m.active -= 1
            m.working.discard(s)
            shut(s.w)  # makes that computer stop, if it is still at work
            s.over.set()

    @staticmethod
    def engine_failed(raw):
        try: return json.loads(raw)["error"].get("code") == "engine_failed"
        except (ValueError, KeyError, TypeError, AttributeError): return False

    async def pass_on(self, e, reply):
        """One event of a stream. Text is held back until the line after it tells the model's own words for it: only what is complete goes out,
        so that nothing is missing or said twice when another computer goes on. True: the reply is complete."""
        if e.startswith(b": said "):
            v = json.loads(e[7:])
            await reply.flush()
            if v["text"] is None: reply.whole = False
            else: reply.text += v["text"]
            reply.made += v["made"]
        elif e.startswith(b":"): await reply.send(e + b"\n\n")
        elif e == b"data: [DONE]":
            await reply.flush()
            await reply.send(e + b"\n\n")
            await reply.end()
            return True
        elif e.startswith(b"data: "):
            o = json.loads(e[6:])
            if "error" in o:
                if self.engine_failed(e[6:]): raise Lost("its engine failed")
                await reply.flush()
                await reply.event(o)
            elif o.get("choices"):
                reply.held.append(o)
                if not reply.whole: await reply.flush()
            else: await reply.flush(); await reply.event(o)
        return False

    async def answer(self, who, path, h, raw, r, w):
        b, model, marks, sees, kind = {}, None, [], False, h.get("content-type", "application/json")
        if path not in ("/v1/audio/transcriptions",):
            try: b = json.loads(raw or b"{}")
            except ValueError: raise Refused(400, "the request is not valid JSON")
            if not isinstance(b, dict): raise Refused(400, "the request must be a JSON object")
            b.pop("_go_on", None)
            kind = "application/json"
        source, asked = (who, h["_from"]), b.get("model")
        if path not in ("/v1/audio/transcriptions", "/v1/audio/speech"):
            model = self.model(asked, source)
            if model: b["model"] = model + (QUIET if str(asked or "").endswith(QUIET) else "")
        if path in CHAT + TEXT:
            marks = self.marks(source, model, b)
            sees = isinstance(b.get("messages"), list) and any(isinstance(p, dict) and p.get("type") == "image_url" for m in b["messages"] if isinstance(m, dict) and isinstance(m.get("content"), list) for p in m["content"])
        reply, not_, before, why = Reply(w, path in CHAT + TEXT and bool(b.get("stream"))), [], None, ""
        try:
            while True:
                m = await self.find(source, model, marks, path, sees, not_, reply, r, before)
                if before: await self.explain(path, reply, before, m, model)
                if not m.resumes(): reply.text, reply.made, reply.whole = "", 0, False
                b.pop("_go_on", None)
                if b:
                    if reply.text or reply.made: b["_go_on"] = {"text": reply.text, "made": reply.made}
                    raw = json.dumps(b, ensure_ascii=False).encode("utf8", "replace")
                self.remember(source, model, marks, m)
                t = time.time()
                try:
                    out = await self.carry(m, path, kind, raw, reply, r)
                    m.done += 1
                    say(f"{who}: {path} {model or ''} on {m.name}, {time.time() - t:.1f} s" + (f", status {out[0]}" if out and out[0] != 200 else ""))
                    return out
                except Lost as x:
                    why = str(x)
                    say(f"{who}: {m.name} was lost during a request ({why})")
                    reply.held, before = [], m.name
                    reply.moves += 1
                    not_.append(m)
                    if reply.moves > MOVES: raise Refused(502, f"{reply.moves} computers failed at this request, so it was given up", "machines_failed")
                    if not reply.whole and reply.words: raise Refused(502, f"{m.name} stopped answering in the middle of the reply. Please send the message again", "machine_lost")
        except Refused as x:
            if not reply.begun: raise
            await reply.event(x.body())
            await reply.send(b"data: [DONE]\n\n")
            await reply.end()
            return None

    async def find(self, source, model, marks, path, sees, not_, reply, client, before):
        """The computer for a request. Waits a little if there is none: one may be starting again."""
        end, beat = time.time() + GRACE, time.time()
        while True:
            if m := self.choose(source, model, marks, path, sees, not_, reply.words > 0): return m  # a reply that has begun needs one that can go on with it
            if client.at_eof(): raise Left()
            if time.time() > end: break
            if not_ and time.time() > end - GRACE / 2: not_ = [m for m in not_ if self.machines.get(m.name) is m and m.w.is_closing()]  # it is back, or was never away
            if reply.stream and time.time() - beat > 8:
                beat = time.time()
                await reply.send(b": waiting\n\n")
            await asyncio.sleep(0.25)
        if path in MEDIA: raise Refused(503, "no computer with an omni model is connected", "no_omni")
        if not self.alive(): raise Refused(503, "no computer is connected to the relay", "no_machine")
        raise Refused(503, (f"{before} stopped answering, and no other computer" if before else "no connected computer") + (f" can {'go on with this reply' if reply.words else 'run ' + model}" if model else " is there") + " right now", "no_machine")

    async def explain(self, path, reply, old, m, model):
        """Tells the person why it takes longer. Chat programs show it as part of the thinking; it does not become part of the conversation."""
        if not reply.stream: return
        text = f"{old} stopped answering. {m.name} goes on" + (" with the reply" if reply.words else "") + ". It has to read the conversation first, which can take a few minutes if it is long."
        if path in CHAT and not self.a.silent_moves:
            await reply.event({"id": reply.id or "chatcmpl-relay", "object": "chat.completion.chunk", "created": reply.created or int(time.time()), "model": model, "relay_notice": text, "choices": [{"index": 0, "delta": {"reasoning_content": f"\n[{text}]\n"}, "finish_reason": None, "logprobs": None}]})
        else: await reply.send(b": " + text.encode() + b"\n\n")

    # ---- connections of computers

    async def machine(self, h, r, w):
        name = self.keys.who("machines", h.get("authorization", "").removeprefix("Bearer "))
        if not name:
            await asyncio.sleep(1)
            raise Refused(401, "wrong or missing key for a computer", "invalid_api_key")
        if h.get("x-version") != VERSION: raise Refused(426, f"this relay speaks version {VERSION}: use the same version of balrog4arc on both ends", "wrong_version")
        ident, control = h.get("x-instance", "")[:64], h.get("x-kind") == "control"
        old = self.machines.get(name)
        if control and old and old.id != ident and time.time() - old.heard < SILENT and not old.w.is_closing(): raise Refused(409, f"another computer is connected as {name}: give each its own key", "name_taken")
        if not control and (not old or old.id != ident): raise Refused(409, "report first", "report_first")
        w.write(f"HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\nUpgrade: {UPGRADE}\r\n\r\n".encode())
        await w.drain()
        if control: return await self.reports(name, ident, r, w)
        s = Slot(r, w)
        while not w.is_closing():
            old.idle.append(s)
            old.more.set()
            s.taken.clear()
            await asyncio.wait({t := asyncio.ensure_future(s.over.wait())}, timeout=PING)
            t.cancel()
            if s.over.is_set(): return
            if s not in old.idle:  # at work
                await s.over.wait()
                return
            old.idle.remove(s)
            if self.machines.get(name) is not old: return
            w.write(b"\n")
            await w.drain()
            if await asyncio.wait_for(r.readline(), PONG) != b"\n": return

    async def reports(self, name, ident, r, w):
        m = Machine(name, ident, w)
        if old := self.machines.get(name):
            m.idle, m.working, m.active, m.done = (old.idle, old.working, old.active, old.done) if old.id == ident else (m.idle, m.working, 0, 0)
            if old.id != ident: self.drop(old)
            shut(old.w)
        first = True
        try:
            while True:
                line = await asyncio.wait_for(r.readline(), SILENT)
                if not line: break
                m.tell(json.loads(line))
                if first:
                    self.machines[name], first = m, False
                    say(f"{name} is connected:", ", ".join(m.models) or "no models")
                w.write(b"ok\n")
                await w.drain()
        finally:
            if self.machines.get(name) is m: say(f"{name} is gone")
            shut(w)
            # Its replies may go on for a moment on their own connections, if only this one broke. sweep() ends them if it does not come back.

    def drop(self, m):
        for s in (*m.idle, *m.working): shut(s.w); s.over.set()
        m.idle.clear()

    async def sweep(self, server_context):
        """Forgets computers that fell silent, and reads keys and certificate again when they change."""
        stamp = None
        while True:
            await asyncio.sleep(2)
            self.keys.look()
            for m in list(self.machines.values()):
                if time.time() - m.heard > SILENT or m.name not in self.keys.all["machines"]:
                    self.drop(m)
                    shut(m.w)
                    del self.machines[m.name]
            if server_context:
                try:
                    new = os.stat(self.a.cert).st_mtime_ns
                    if stamp and new != stamp:
                        server_context.load_cert_chain(self.a.cert, self.a.cert_key)
                        say("the new certificate is in use")
                    stamp = new
                except (OSError, ssl.SSLError) as x: say("the certificate cannot be read:", x)

    # ---- connections of people

    def state(self):
        all_, on = self.names(), self.alive()
        best = min(on, key=lambda m: m.load(), default=None)
        name = best.told.get("model") if best else next(iter(all_), None)
        return {"relay": True, "now": time.time(), "state": "ready" if any(m["usable"] for m in all_.values()) else "stopped", "error": "", "model": name or "", "context": all_.get(name, {}).get("context", 0), "models": [{"id": k, "state": v["state"], "vision": v["vision"]} for k, v in sorted(all_.items())],
                "omni": "idle" if any(m.told.get("omni") for m in on) else None, "status": {}, "samples": [], "requests": [], "queued": 0,
                "machines": [{"name": n, "online": (m := self.machines.get(n)) in on, "since": m.since if m else None, "active": m.load() if m else 0, "done": m.done if m else 0, "model": m.told.get("model") if m else None, "state": m.told.get("state") if m else None, "models": sorted(m.models) if m else []} for n in sorted(self.keys.all["machines"])]}

    async def one(self, first, h, r, w):
        """Answers one request. Returns whether the connection stays open."""
        parts = first.split(" ")
        if len(parts) != 3 or parts[2] not in ("HTTP/1.1", "HTTP/1.0") or not parts[1].startswith("/"): raise Refused(400, "bad request")
        method, path, keep = parts[0], parts[1].split("?")[0], parts[2] == "HTTP/1.1" and h.get("connection", "").lower() != "close"
        if path == "/relay/link" and h.get("upgrade") == UPGRADE:
            await self.machine(h, r, w)
            return False
        if method == "GET" and path in (*WEB, "/monitor", "/model"):
            name, kind = WEB.get(path, WEB["/"])
            f = pathlib.Path(__file__).resolve().parent / "web" / name
            if not f.is_file(): raise Refused(404, "the chat page is not installed here: copy the folder web beside relay.py")
            await self.reply(w, 200, kind, f.read_bytes(), keep, f"Content-Security-Policy: {POLICY}\r\n")
            return keep
        if method == "GET" and path in ("/health", "/v1/health"):
            ok = bool(self.alive())
            await self.reply(w, 200 if ok else 503, None, {"status": "ok" if ok else "no computer is connected"}, keep)
            return keep
        who = self.keys.who("people", h.get("authorization", "").removeprefix("Bearer "))
        if not who:
            await asyncio.sleep(1)
            raise Refused(401, "wrong or missing API key", "invalid_api_key")
        peer = (w.get_extra_info("peername") or ("",))[0]
        h["_from"] = h.get("x-forwarded-for", peer).split(",")[-1].strip() if peer in ("127.0.0.1", "::1") else peer  # a web server in front, on this machine, tells who is asking
        if method == "GET":
            if path in ("/v1/models", "/models"): out = {"object": "list", "data": [{"id": n, "object": "model", "created": 0, "owned_by": "balrog4arc", "state": "loaded" if v["state"] == "ready" else "not-loaded", "context_length": v["context"], "max_model_len": v["context"], "meta": {"n_ctx": v["context"]}} for k, v in sorted(self.names().items()) for n in (k, k + QUIET)]}
            elif path == "/api/state": out = self.state()
            elif path == "/api/tools": out = {"folder": None, "tools": [], "system": ""}
            else: raise Refused(404, "not found")
            await self.reply(w, 200, None, out, keep)
            return keep
        if method != "POST" or path not in PASSED: raise Refused(404, "not found")
        if "content-length" not in h and "transfer-encoding" not in h: raise Refused(411, "Content-Length is missing")
        if h.get("expect", "").lower() == "100-continue": w.write(b"HTTP/1.1 100 Continue\r\n\r\n")
        out = await self.answer(who, path, h, await whole(r, h), r, w)
        if out: await self.reply(w, out[0], out[1], out[2], keep)
        return keep

    async def reply(self, w, status, kind, body, keep, more=""):
        d = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf8", "replace")
        kind = re.sub(r"[\r\n]", "", kind or "application/json")
        w.write(f"HTTP/1.1 {status} {REASONS.get(status, 'Status')}\r\nContent-Type: {kind}\r\nContent-Length: {len(d)}\r\nX-Content-Type-Options: nosniff\r\nCache-Control: no-store\r\n{more}{'' if keep else 'Connection: close' + chr(13) + chr(10)}\r\n".encode() + d)
        await w.drain()

    async def meet(self, r, w):
        try:
            while True:
                try:
                    head = await asyncio.wait_for(read_head(r), 75)
                    if not head or not await self.one(*head, r, w): break
                except Refused as x:
                    await self.reply(w, x.status, None, x.body(), False)
                    break
            w.close()
            await asyncio.wait_for(w.wait_closed(), 10)
        except (OSError, EOFError, ValueError, asyncio.TimeoutError, Left): pass
        except asyncio.CancelledError: pass
        except Exception as x: say(f"error: {type(x).__name__}: {x}")
        finally: shut(w)


async def serve(a, keys):
    relay, context = Relay(a, keys), None
    if a.cert:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(a.cert, a.cert_key)
    server = await asyncio.start_server(relay.meet, a.host, a.port, limit=LINE, ssl=context, **({"ssl_handshake_timeout": 20} if context else {}))
    sweep, stop = asyncio.ensure_future(relay.sweep(context)), asyncio.Event()
    for s in (signal.SIGTERM, signal.SIGINT):
        try: asyncio.get_running_loop().add_signal_handler(s, stop.set)
        except NotImplementedError: pass  # Windows: Ctrl+C ends it below
    say(f"relay: http{'s' if context else ''}://{a.host}:{a.port}, {len(keys.all['machines'])} computers and {len(keys.all['people'])} people have keys")
    await stop.wait()
    sweep.cancel()
    server.close()
    for m in relay.machines.values(): relay.drop(m); shut(m.w)
    say("relay stopped")


def main():
    p = argparse.ArgumentParser(description="One address for many computers that run balrog4arc.")
    o = p.add_argument
    o("--host", default="127.0.0.1", help="the address to listen on (default 127.0.0.1, for a web server in front). 0.0.0.0: all, which needs --cert")
    o("--port", type=int, default=8490)
    o("--cert", help="the certificate (PEM, with its chain). It is read again when it changes")
    o("--cert-key", help="its private key")
    o("--plain", action="store_true", help="listen on the network without encryption. Only for a network you trust: keys and conversations can be read on the way")
    o("--keys", default="relay-keys.json", help="the file with the fingerprints of all keys (default relay-keys.json)")
    o("--add-machine", metavar="NAME", help="make a key for a computer that runs balrog4arc, print it, and end. The same name again replaces the key")
    o("--add-person", metavar="NAME", help="make a key for someone who uses the relay, print it, and end")
    o("--remove", metavar="NAME", help="make the keys of a computer or person useless, and end")
    o("--silent-moves", action="store_true", help="do not write into the reply's thinking when another computer goes on with it")
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf8", errors="replace")
    keys = Keys(a.keys)
    if a.add_machine: return keys.add("machines", a.add_machine)
    if a.add_person: return keys.add("people", a.add_person)
    if a.remove: return keys.remove(a.remove)
    if bool(a.cert) != bool(a.cert_key): sys.exit("--cert and --cert-key belong together")
    try: near = a.host == "localhost" or ipaddress.ip_address(a.host).is_loopback
    except ValueError: near = False
    if not near and not a.cert and not a.plain: sys.exit("--host opens the relay to the network: give it a certificate with --cert and --cert-key, put a web server with one in front, or say --plain in a network you trust")
    try: asyncio.run(serve(a, keys))
    except KeyboardInterrupt: pass
    except (OSError, ssl.SSLError) as x: sys.exit(f"the relay cannot start: {x}")


if __name__ == "__main__": main()
