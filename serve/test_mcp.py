"""Tests for the tools of other programs (mcp_client.py), with small programs made for it. No model needed. Usage: python serve/test_mcp.py"""
import json, os, pathlib, sys, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import mcp_client
from mcp_client import Programs, ToolError

PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
TOOLS = [{"name": n, "description": n, "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}} for n in ("echo", "look", "slow", "broken", "env", "quit", "my.tool")]
bad = 0


def answer(m):
    """What the test program says to a message, or None."""
    if "id" not in m or "method" not in m: return None
    p, r = m.get("params") or {}, None
    if m["method"] == "initialize": r = {"protocolVersion": p["protocolVersion"], "capabilities": {"tools": {}}, "serverInfo": {"name": "t", "version": "1"}, "instructions": "Say please."}
    elif m["method"] == "tools/list": r = {"tools": TOOLS[3:]} if p.get("cursor") == "two" else {"tools": TOOLS[:3], "nextCursor": "two"}
    elif m["method"] == "tools/call":
        n, text = p["name"], lambda t: {"content": [{"type": "text", "text": t}]}
        if n == "echo": r = text(p["arguments"].get("text", ""))
        elif n == "look": r = {"content": [{"type": "text", "text": "seen"}, {"type": "image", "data": PNG, "mimeType": "image/png"}]}
        elif n == "slow": time.sleep(5); r = text("late")
        elif n == "broken": r = text("no such thing") | {"isError": True}
        elif n == "env": r = text(json.dumps([os.environ.get("BALROG_API_KEY"), os.environ.get("MINE")]))
        elif n == "quit": print("oh no", file=sys.stderr, flush=True); os._exit(3)
        else: r = text("dotted")
    return {"jsonrpc": "2.0", "id": m["id"], "result": r} if r is not None else {"jsonrpc": "2.0", "id": m["id"], "error": {"code": -32601, "message": "unknown method"}}


def program():
    out = threading.Lock()
    def say(x):
        with out: sys.stdout.buffer.write(json.dumps(x, ensure_ascii=False).encode() + b"\n"); sys.stdout.buffer.flush()
    print("not JSON", flush=True); say({"jsonrpc": "2.0", "id": "p", "method": "ping"}); say({"jsonrpc": "2.0", "id": "r", "method": "roots/list"})
    for line in sys.stdin.buffer:
        m = json.loads(line)
        if m.get("id") in ("p", "r") or m.get("method") == "notifications/cancelled": print("heard", json.dumps(m), file=sys.stderr, flush=True)
        def work(m=m):
            if a := answer(m): say(a)
        threading.Thread(target=work, daemon=True).start()


class Web(BaseHTTPRequestHandler):
    seen = []
    def log_message(self, *a): pass
    def do_DELETE(self): Web.seen.append(("DELETE", self.headers.get("Mcp-Session-Id"))); self.send_response(200); self.send_header("Content-Length", "0"); self.end_headers()
    def do_POST(self):
        m = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); Web.seen.append((m.get("method"), self.headers.get("Mcp-Session-Id"), self.headers.get("MCP-Protocol-Version"), self.headers.get("Authorization")))
        if self.path == "/moved": self.send_response(307); self.send_header("Location", "/mcp"); self.send_header("Content-Length", "0"); self.end_headers(); return
        a = answer(m)
        if a is None: self.send_response(202); self.send_header("Content-Length", "0"); self.end_headers(); return
        stream = m["method"] == "tools/call"; b = json.dumps(a).encode(); b = b": hi\n\nevent: message\ndata: " + b + b"\n\n" if stream else b
        self.send_response(200); self.send_header("Content-Type", "text/event-stream" if stream else "application/json"); self.send_header("Content-Length", str(len(b)))
        if m["method"] == "initialize": self.send_header("Mcp-Session-Id", "s1")
        self.end_headers(); self.wfile.write(b)


def check(name, ok, info=""):
    global bad
    bad += not ok; print("PASS" if ok else "FAIL", name, "" if ok else f"| {info!r}"[:500], flush=True)


def until(f, seconds=20):
    end = time.time() + seconds
    while not f() and time.time() < end: time.sleep(0.05)
    return f()


def main():
    os.environ["BALROG_API_KEY"] = "secret"; web = ThreadingHTTPServer(("127.0.0.1", 0), Web); threading.Thread(target=web.serve_forever, daemon=True).start(); at = f"http://127.0.0.1:{web.server_port}"
    with tempfile.TemporaryDirectory(prefix="b4a-test-", ignore_cleanup_errors=True) as d:
        d = pathlib.Path(d); f = d / "mcp.json"; me = {"command": sys.executable, "args": [__file__, "--program"], "env": {"MINE": "yes"}}
        write = lambda x: (f.write_text(json.dumps({"mcpServers": x})), os.utime(f, ns=(time.time_ns(), time.time_ns())))
        check("no file, no programs", Programs(f, d / "on.json").about(True)["servers"] == [])
        write({"one": me | {"allow": ["look"], "tell": "Be gentle."}, "web": {"url": at + "/mcp", "headers": {"Authorization": "Bearer x"}, "network": True, "tools": ["echo"]}, "moved": {"url": at + "/moved"}, "gone": {"command": "no-such-program-b4a"}, "off": me | {"disabled": True}, "dies": {"command": sys.executable, "args": ["-c", "import sys; sys.exit('bad luck')"]}})
        p = Programs(f, d / "on.json"); state = lambda n: p.all[n].state
        check("listed, none started by itself", {n: state(n) for n in p.all} == dict.fromkeys(("one", "web", "moved", "gone", "dies"), "off"), p.all)
        for n in p.all: p.switch(n, True)
        until(lambda: not any(s.state == "starting" for s in p.all.values()))
        check("a program and an address are ready", state("one") == state("web") == "ready", [(s.name, s.state, s.error) for s in p.all.values()])
        check("both pages of tools", len(p.all["one"].tools) == 7); check("only the chosen tools", [t["name"] for t in p.all["web"].tools] == ["echo"])
        check("a missing program is named", "no-such-program-b4a" in p.all["gone"].error, p.all["gone"].error); check("a program that ends at once shows its last words", "bad luck" in p.all["dies"].error, p.all["dies"].error)
        check("a redirect is not followed, so that keys stay where they belong", state("moved") == "failed" and "307" in p.all["moved"].error, p.all["moved"].error)
        a = p.about(True, "X:\\work"); names = [t["function"]["name"] for t in a["tools"]]
        check("names the model can use", "one__my_tool" in names and "web__echo" in names, names); check("the model is told of the programs", "Say please." in a["system"] and "Be gentle." in a["system"] and "X:\\work" in a["place"] and not p.about(True)["place"], a)
        check("another device gets only what has network: true", [t["function"]["name"] for t in p.about(False)["tools"]] == ["web__echo"] and p.find("one__echo", False) is None and p.find("web__echo", False) is not None)
        check("unknown names", p.find("one__nothing", True) is None and p.find(None, True) is None)
        use = lambda name, a={}, gone=lambda: False: p.find(name, True)[0].call(p.find(name, True)[1], a, gone)
        check("text, with other alphabets and lines", use("one__echo", {"text": "Grüße\n世界"}) == (True, "Grüße\n世界", None)); check("over HTTP as a stream of events", use("web__echo", {"text": "hi"})[:2] == (True, "hi"))
        check("a dotted name reaches its tool", use("one__my_tool")[1] == "dotted"); r = use("one__look"); check("a picture", r[1] == "seen" and r[2] == "data:image/png;base64," + PNG, r); check("a tool's own error", use("one__broken")[:2] == (False, "no such thing"))
        check("the server's key is not passed on", json.loads(use("one__env")[1]) == [None, "yes"], use("one__env"))
        s = p.all["one"]; check("asked first, unless allowed in the file", p.asks(s, "echo", {"text": "a"}) == 'one: echo {"text": "a"}' and p.asks(s, "look", {}) is None); check("code is shown as it is", p.asks(s, "echo", {"text": "a\nb"}) == "one: echo\na\nb")
        t = time.time(); say = ""
        try: use("one__slow", gone=lambda: time.time() - t > 0.6)
        except ToolError as x: say = str(x)
        check("the user can stop a call", say == "stopped" and time.time() - t < 3, say); until(lambda: any("cancelled" in x for x in s.last)); check("the program hears of it", any("cancelled" in x for x in s.last), s.last)
        s.c["timeout"] = 0.5
        try: use("one__slow"); say = "no error"
        except ToolError as x: say = str(x)
        check("a call has a time limit", "within 0.5 s" in say, say); del s.c["timeout"]
        check("its questions are answered: ping yes, the rest no", any('"result": {}' in x for x in s.last) and any("-32601" in x for x in s.last), s.last)
        v = [x for x in Web.seen if x[0] == "tools/call"][-1]; check("session, version and key in the headers", v[1:] == ("s1", "2025-06-18", "Bearer x"), v)
        proc = s.proc; try_ = ""
        try: use("one__quit")
        except ToolError as x: try_ = str(x)
        check("a program that dies in a call", "ended" in try_ and until(lambda: s.state == "failed"), (try_, s.state, s.error)); check("and its last words are kept", "oh no" in s.error, s.error)
        p.switch("one", True); check("it can be started again", until(lambda: state("one") == "ready") and use("one__echo", {"text": "2"})[1] == "2", p.all["one"].error)
        kept = p.all["one"]; proc = kept.proc; f.write_text("{ not JSON"); os.utime(f, ns=(time.time_ns(), time.time_ns())); a = p.about(True); check("a broken file is reported and what runs goes on", "mcp.json" in a["wrong"] and state("one") == "ready", a["wrong"])
        write({"one": me | {"allow": ["look"], "tell": "Be gentle."}}); a = p.about(True); check("a program whose entry is the same keeps running", p.all["one"] is kept and kept.proc is proc and [x["name"] for x in a["servers"]] == ["one"])
        check("an address is told goodbye", until(lambda: ("DELETE", "s1") in Web.seen), Web.seen[-3:])
        q = Programs(f, d / "on.json"); check("what was on is started with the server", until(lambda: q.all["one"].state == "ready"), q.all["one"].error); q.close(); p.close(); check("all have ended", until(lambda: proc.poll() is not None, 5)); check("and are off", state("one") == "off")
    print("all passed" if not bad else f"{bad} failed"); return bool(bad)


if __name__ == "__main__": program() if "--program" in sys.argv else sys.exit(main())
