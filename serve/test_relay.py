"""Checks the relay with stand-ins for the computers, each a process of its own that can be killed in the middle of a reply. No GPU needed."""
import concurrent.futures, http.client, json, os, pathlib, select, shutil, signal, socket, ssl, subprocess, sys, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = pathlib.Path(__file__).resolve().parent


# ---------------------------------------------------------------- a stand-in: "w0 w1 w2 ...", as many as max_tokens says

def stand_in(name, kind, url, port, ca):
    import link
    seen = {"busy": 0, "left": 0, "done": 0}

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a): pass
        def out(self, d): self.wfile.write(b"%x\r\n%s\r\n" % (len(d), d)); self.wfile.flush()
        def whole(self, status, v):
            d = json.dumps(v).encode(); self.send_response(status); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)
        def do_GET(self): self.whole(200, seen if self.path == "/seen" else {"data": [{"id": "small", "meta": {"n_ctx": 4096}}]} if self.path == "/v1/models" else {"status": "ok", "slots_processing": seen["busy"]})
        def do_POST(self):
            if kind == "arc" and self.headers.get(link.MARK) != l.secret: return self.whole(403, {"error": {"message": "no mark"}})
            if kind == "other" and self.headers.get("Authorization") != "Bearer own-key": return self.whole(401, {"error": {"message": "no key"}})
            b = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); go, n, ask = b.get("_go_on") or {"text": "", "made": 0}, b.get("max_tokens", 5), b["messages"][-1]["content"]
            seen["busy"] += 1
            try:
                if ask == "break " + name: return self.whole(500, {"error": {"message": "the engine failed", "code": "engine_failed"}})
                if ask == "die": os._exit(1)
                if ask == "bad": return self.whole(400, {"error": {"message": "no such thing", "code": "bad"}})
                assert go["text"] == "".join(f"w{i} " for i in range(go["made"]))
                chunk = lambda d, why=None: self.out(b"data: " + json.dumps({"id": "id-" + name, "created": 1, "model": b["model"], "choices": [{"index": 0, "delta": d, "finish_reason": why}]}).encode() + b"\n\n")
                if b.get("stream"):
                    self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
                    if not go["made"]: chunk({"role": "assistant", "content": ""})
                for i in range(go["made"], n):
                    time.sleep(b.get("pace", .01))
                    if not b.get("stream") and select.select([self.connection], [], [], 0)[0] and not self.connection.recv(1, socket.MSG_PEEK): raise ConnectionError
                    if b.get("stream"):
                        if ask == "stall": continue
                        chunk({"content": f"w{i} "})
                        if kind == "arc": self.out(b": said " + json.dumps({"text": f"w{i} ", "made": 1}).encode() + b"\n\n")
                        if ask == "break later on " + name and i == n // 2: self.out(b'data: {"error": {"message": "the engine failed", "code": "engine_failed"}}\n\n'); self.out(b"data: [DONE]\n\n"); self.wfile.write(b"0\r\n\r\n"); return
                seen["done"] += 1
                if b.get("stream"): chunk({}, "stop"); self.out(b"data: [DONE]\n\n"); self.wfile.write(b"0\r\n\r\n")
                else: self.whole(200, {"id": "id-" + name, "model": b["model"], "choices": [{"message": {"content": "".join(f"w{i} " for i in range(n))}}]})
            except OSError: seen["left"] += 1; self.close_connection = True
            finally: seen["busy"] -= 1

    s = ThreadingHTTPServer(("127.0.0.1", port), H); s.daemon_threads = True
    key = os.environ["BALROG_RELAY_KEY"]; target = link.check(url, key, ca or None)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    if kind == "other":
        o = link.Other(("127.0.0.1", port), "own-key"); l = o.link = link.Link(target, key, ("127.0.0.1", port), lambda: o.last, "Authorization: Bearer own-key\r\n")
    else:
        rows = [{"id": m, "state": "ready" if m == "big" else "stopped", "context": 8192, "vision": False, "usable": True} for m in ("big", "second")]
        l = link.Link(target, key, ("127.0.0.1", port), lambda: {"model": "big", "state": "ready", "waiting": seen["busy"], "omni": False, "resumes": True, "models": rows})
    while True: time.sleep(1)


if sys.argv[1:2] == ["stand-in"]: stand_in(*sys.argv[2:5], int(sys.argv[5]), sys.argv[6])

failed = 0
def check(name, ok, note=""):
    global failed
    failed += not ok
    print(("pass  " if ok else "FAIL  ") + name + (f"  ({note})" if note else ""), flush=True)

def free():
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); return s.getsockname()[1]

def until(f, s=30):
    t = time.time()
    while time.time() - t < s:
        try:
            if r := f(): return r
        except (OSError, http.client.HTTPException): pass
        time.sleep(.1)


class World:
    """A relay with its keys, and stand-ins as they are asked for."""
    def __init__(self, d, tls=None):
        self.d, self.port, self.tls, self.procs, self.ports, self.made = pathlib.Path(d), free(), tls, {}, {}, {}
        self.keys = {}
        for n in ("a", "b", "c", "o"): self.keys[n] = self.key("--add-machine", n)
        for n in ("anna", "ben"): self.keys[n] = self.key("--add-person", n)
        self.start()

    def key(self, *a): return subprocess.run([sys.executable, HERE / "relay.py", "--keys", self.d / "k.json", *a], capture_output=True, text=True, check=True).stdout.split()[-1]

    def start(self):
        self.log = open(self.d / "relay.log", "a")
        self.relay = subprocess.Popen([sys.executable, HERE / "relay.py", "--keys", self.d / "k.json", "--port", str(self.port), *(("--cert", self.tls[0], "--cert-key", self.tls[1]) if self.tls else ())], stdout=self.log, stderr=self.log)
        until(lambda: self.call("GET", "/health")[0] in (200, 503))

    def conn(self): return http.client.HTTPSConnection("localhost", self.port, timeout=60, context=ssl.create_default_context(cafile=self.tls[0])) if self.tls else http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)

    def call(self, method, path, body=None, who="anna", key=None):
        c = self.conn(); c.request(method, path, None if body is None else json.dumps(body), {"Authorization": "Bearer " + (key or self.keys[who])}); r = c.getresponse(); d = r.read(); c.close()
        try: return r.status, json.loads(d)
        except ValueError: return r.status, d

    def up(self, name, kind="arc", key=None, wait=True):
        self.ports[name] = free()
        self.procs[name] = subprocess.Popen([sys.executable, __file__, "stand-in", name, kind, f"https://localhost:{self.port}" if self.tls else f"http://127.0.0.1:{self.port}", str(self.ports[name]), str(self.tls[0]) if self.tls else ""], env=dict(os.environ, BALROG_RELAY_KEY=self.keys[key or name]), stderr=subprocess.PIPE)
        return not wait or bool(until(lambda: any(m["name"] == (key or name) and m["online"] and m["models"] for m in self.call("GET", "/api/state")[1]["machines"])))

    def seen(self, name):
        c = http.client.HTTPConnection("127.0.0.1", self.ports[name], timeout=5); c.request("GET", "/seen"); return json.loads(c.getresponse().read())

    def kill(self, name): self.procs[name].kill(); self.procs[name].wait()

    def ask(self, text, n=5, stream=False, who="anna", model="big", before=(), **more):
        return self.call("POST", "/v1/chat/completions", {"model": model, "messages": [*before, {"role": "user", "content": text}], "max_tokens": n, "stream": stream, **more}, who)

    def follow(self, text, n, at=None, do=None, who="anna", model="big", **more):
        """Reads a stream. do(name of the computer) is called after `at` words. Returns text, ids, notices, error, complete, longest wait."""
        c = self.conn(); c.request("POST", "/v1/chat/completions", json.dumps({"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": n, "stream": True, **more}), {"Authorization": "Bearer " + self.keys[who]}); r = c.getresponse()
        out, ids, notes, error, done, roles, last, slow = "", set(), [], None, False, 0, time.time(), 0
        for line in r:
            slow, last = max(slow, time.time() - last), time.time()
            if line == b"data: [DONE]\n": done = True
            elif line.startswith(b"data: "):
                v = json.loads(line[6:])
                if "error" in v: error = v["error"]; continue
                if "relay_notice" in v: notes.append(v["relay_notice"]); ids.add(v["id"]); continue
                d = v["choices"][0]["delta"]; out += d.get("content") or ""; ids.add(v["id"]); roles += "role" in d
                if do and out.count(" ") >= at: do(v["id"][3:]); do = None
            elif line.startswith(b": said"): notes.append("LEAK")
        c.close()
        return dict(out=out, ids=ids, notes=notes, error=error, done=done, roles=roles, slow=slow, status=r.status)

    def close(self):
        for p in (*self.procs.values(), self.relay): p.kill(); p.wait()
        self.log.close()


words = lambda n: "".join(f"w{i} " for i in range(n))
by = lambda r: r[1].get("id", "")[3:] if isinstance(r[1], dict) else ""


def keys_and_paths(d):
    w = World(d); out = []; t = lambda *a: out.append(a)
    try:
        text = (w.d / "k.json").read_text(); t("the key file holds no keys", not any(k in text for k in w.keys.values()))
        t("the page loads without a key", w.call("GET", "/", key="x")[0] == 200); t("wrong key", w.call("GET", "/v1/models", key="x" * 30)[0] == 401); t("a computer's key is no person's key", w.call("GET", "/v1/models", key=w.keys["a"])[0] == 401)
        p = subprocess.run([sys.executable, HERE / "relay.py", "--host", "0.0.0.0", "--keys", w.d / "k.json", "--port", str(free())], capture_output=True, timeout=20); t("no open port without encryption", p.returncode != 0 and b"--cert" in p.stderr)
        t0 = time.time(); r = w.ask("hi"); t("no computer: a clear error after a wait", r[0] == 503 and r[1]["error"]["code"] == "no_machine" and 15 < time.time() - t0 < 30, r[1]["error"]["message"])
        t("a computer connects", w.up("a")); t("and answers", w.ask("hi")[1]["choices"][0]["message"]["content"] == words(5))
        t("nothing else can be reached", [w.call("POST", p, {})[0] for p in ("/api/shutdown", "/api/restart", "/api/tools/call", "/api/model", "/api/settings")] == [404] * 5 and w.call("GET", "/api/requests/x")[0] == 404)
        t("a client cannot hand in a begun reply", w.ask("hi", _go_on={"text": "bad", "made": 3})[1]["choices"][0]["message"]["content"] == words(5))
        t("an unknown model is told", w.ask("hi", model="none")[0] == 404); t("a mistake is passed on", w.ask("bad")[0] == 400 and w.ask("bad", stream=True)[0] == 400)
        r = w.call("GET", "/v1/models")[1]["data"]; t("the models are listed", {m["id"] for m in r} == {"big", "big:no-think", "second", "second:no-think"})
        c = w.conn(); got = []
        for i in range(3): c.request("POST", "/v1/chat/completions", json.dumps({"model": "big", "messages": [{"role": "user", "content": f"k{i}"}], "stream": i == 1}), {"Authorization": "Bearer " + w.keys["anna"]}); r = c.getresponse(); r.read(); got.append(r.status)
        t("one connection serves several requests", got == [200] * 3)
        c = w.conn(); body = json.dumps({"model": "big", "messages": [{"role": "user", "content": "chunked"}]}).encode(); c.request("POST", "/v1/chat/completions", iter([body[:20], body[20:]]), {"Authorization": "Bearer " + w.keys["anna"], "Transfer-Encoding": "chunked"}, encode_chunked=True); t("a chunked request", c.getresponse().status == 200)
        s = socket.create_connection(("127.0.0.1", w.port)); s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer " + w.keys["anna"].encode() + b"\r\nContent-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"); t("two lengths at once are refused", b" 400 " in s.recv(100)); s.close()
        c = w.conn(); c.request("POST", "/v1/chat/completions", json.dumps({"model": "big", "messages": [{"role": "user", "content": "long"}], "max_tokens": 9000, "stream": True}), {"Authorization": "Bearer " + w.keys["anna"]}); r = c.getresponse(); r.read(300); r.close(); c.close()
        t("a client that leaves stops the computer", bool(until(lambda: w.seen("a")["left"] == 1 and not w.seen("a")["busy"], 10)))
        c = w.conn(); c.request("POST", "/v1/chat/completions", json.dumps({"model": "big", "messages": [{"role": "user", "content": "long too"}], "max_tokens": 500}), {"Authorization": "Bearer " + w.keys["anna"]}); time.sleep(1); c.sock.close(); c.close()
        t("also without streaming", bool(until(lambda: w.seen("a")["left"] == 2 and not w.seen("a")["busy"], 3)))
        w.up("a2", key="a", wait=False); time.sleep(4); ok = all(w.ask(f"hi {i}")[0] == 200 for i in range(4)) and w.seen("a2")["done"] == 0; w.kill("a2"); t("a second computer with the same key is refused", ok and b"HTTP 409" in w.procs["a2"].stderr.read())
        w.relay.kill(); w.relay.wait(); w.start(); t("after a restart of the relay the computer is back", bool(until(lambda: w.ask("again")[0] == 200, 20)))
        subprocess.run([sys.executable, HERE / "relay.py", "--keys", w.d / "k.json", "--remove", "ben"], capture_output=True); subprocess.run([sys.executable, HERE / "relay.py", "--keys", w.d / "k.json", "--remove", "a"], capture_output=True)
        t("removed keys stop working", bool(until(lambda: w.call("GET", "/v1/models", who="ben")[0] == 401 and not w.call("GET", "/api/state")[1]["models"], 10)))
    finally: w.close()
    return out


def routes(d):
    w = World(d); out = []; t = lambda *a: out.append(a)
    try:
        t("two computers", w.up("a") and w.up("b"))
        homes = {who: by(w.ask("hello " + who, who=who)) for who in ("anna", "ben")}; t("two people get a computer each", set(homes.values()) == {"a", "b"}, str(homes))
        t("and stay there", all(by(w.ask(f"new {i}", who=who)) == homes[who] for i in range(4) for who in homes))
        talk = [{"role": "user", "content": "long talk"}, {"role": "assistant", "content": "x"}]; first = by(w.ask("long talk")); other = "ab".replace(first, "")
        with concurrent.futures.ThreadPoolExecutor(8) as ex:
            slow = ex.submit(w.ask, "slow", 200); time.sleep(1.2)
            t("a new conversation goes to the free computer", by(w.ask("something new")) == other); t0 = time.time()
            t("a known one waits for its own", by(w.ask("go on", before=talk)) == first); slow.result()
            t0 = time.time(); r = [f.result() for f in [ex.submit(w.ask, f"many {i}", 20) for i in range(24)]]; n = [by(x) for x in r]; t("24 requests at once are shared out", all(x[0] == 200 for x in r) and 6 <= n.count("a") <= 18, f"a {n.count('a')}, b {n.count('b')}, {time.time() - t0:.1f} s")
        t("a third kind of server joins", w.up("o", "other")); r = w.ask("hi", model="small"); t("and answers for its model", r[0] == 200 and by(r) == "o", str(r[1])[:80]); t("the list has all models", {"big", "second", "small"} <= {m["id"] for m in w.call("GET", "/v1/models")[1]["data"]})
        f = w.follow("words", 30, model="small"); t("its stream comes whole", f["out"] == words(30) and f["done"])
        f = w.follow("words", 200, 20, w.kill, model="small"); t("if it dies in the middle, that is told", f["error"] is not None and f["done"] and f["out"] == words(f["out"].count(" ")), str(f["error"] and f["error"]["message"]))
    finally: w.close()
    return out


def moves(d):
    w = World(d); out = []; t = lambda *a: out.append(a)
    try:
        t("three computers", w.up("a") and w.up("b") and w.up("c"))
        f = w.follow("story", 300, 100, w.kill); t("killed in the middle: another goes on at the same word", f["out"] == words(300) and f["done"] and not f["error"], f"longest wait {f['slow']:.2f} s"); t("the person is told", len(f["notes"]) == 1 and "goes on with the reply" in f["notes"][0], f["notes"][0] if f["notes"] else ""); t("it looks like one reply", len(f["ids"]) == 1 and f["roles"] == 1)
        for n in "abc":
            if w.procs[n].poll() is not None: t("the killed one comes back", w.up(n))
        busy = None
        with concurrent.futures.ThreadPoolExecutor(2) as ex:
            r = ex.submit(w.ask, "whole", 300); busy = until(lambda: next((n for n in "abc" if w.seen(n)["busy"]), None)); w.kill(busy); r = r.result(); t("killed without streaming: asked again elsewhere", r[0] == 200 and r[1]["choices"][0]["message"]["content"] == words(300) and by(r) != busy)
        w.up(busy)
        home = by(w.ask("where")); f = w.follow("break later on " + home, 100); t("the engine fails in the middle of a stream", f["out"] == words(100) and f["done"] and len(f["notes"]) == 1)
        home = by(w.ask("where")); r = w.ask("break " + home); t("the engine fails before a reply", r[0] == 200 and by(r) != home)
        r = w.ask("die"); t("a request that kills computers is given up after three", r[0] == 502 and r[1]["error"]["code"] == "machines_failed", r[1]["error"]["message"])
        t("all are back", all(w.up(n) for n in "abc"))
        if hasattr(signal, "SIGSTOP"):  # as if the cable were pulled: nothing closes, nothing answers
            f = w.follow("quiet", 300, 100, lambda n: w.procs[n].send_signal(signal.SIGSTOP)); t("a computer that falls silent", f["out"] == words(300) and f["done"], f"longest wait {f['slow']:.1f} s")
    finally: w.close()
    return out


def sealed(d):
    if not (tool := shutil.which("openssl")): return [("encryption: not checked, there is no openssl here", True)]
    d = pathlib.Path(d); (d / "c.cnf").write_text("[req]\ndistinguished_name=n\nx509_extensions=v\nprompt=no\n[n]\nCN=localhost\n[v]\nsubjectAltName=DNS:localhost\nbasicConstraints=critical,CA:TRUE\n")
    p = subprocess.run([tool, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2", "-config", "c.cnf", "-keyout", "key.pem", "-out", "cert.pem"], cwd=d, capture_output=True)
    if p.returncode: return [("a certificate is made", False, p.stderr.decode()[-200:])]
    w = World(d, (d / "cert.pem", d / "key.pem")); out = []; t = lambda *a: out.append(a)
    try:
        t("encrypted: connects", w.up("a") and w.up("b")); f = w.follow("story", 200, 50, w.kill); t("encrypted: goes on after a failure", f["out"] == words(200) and f["done"], f"longest wait {f['slow']:.2f} s")
        import link
        def refused(*a):
            try: link.check(*a); return False
            except link.LinkError: return True
        t("a computer never sends its key in the open", refused("http://relay.example.com", "k", None) and refused("http://8.8.8.8:80", "k", None)); t("but may in a private network", not refused("http://10.1.2.3:8490", "k", None)); t("and it needs a key", refused("https://relay.example.com", "", None))
        no = subprocess.Popen([sys.executable, __file__, "stand-in", "c", "arc", f"https://localhost:{w.port}", str(free()), ""], env=dict(os.environ, BALROG_RELAY_KEY=w.keys["c"]), stderr=subprocess.PIPE); time.sleep(4); no.kill(); t("a certificate nobody vouches for is refused", b"certificate" in no.communicate()[1].lower() and not w.call("GET", "/api/state")[1]["machines"][2]["online"])
    finally: w.close()
    return out


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) if sys.version_info >= (3, 10) else tempfile.TemporaryDirectory() as top, concurrent.futures.ThreadPoolExecutor(4) as ex:
        jobs = []
        for f in (keys_and_paths, routes, moves, sealed):
            (d := pathlib.Path(top) / f.__name__).mkdir(); jobs.append((f.__name__, ex.submit(f, d)))
        for name, j in jobs:
            try: [check(*c) for c in j.result()]
            except Exception as x: import traceback; traceback.print_exc(); check(f"{name} ran to its end", False, repr(x)[:200])
    print("all checks pass" if not failed else f"{failed} checks FAILED", flush=True)
    sys.exit(bool(failed))
