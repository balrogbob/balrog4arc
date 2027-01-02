"""Checks the tunnel option without Cloudflare: a small stand-in plays cloudflared, and requests carry the marks Cloudflare adds. No GPU needed."""
import http.client, json, os, pathlib, socket, subprocess, sys, tempfile, time

HERE = pathlib.Path(__file__).resolve().parent
STAND_IN = '''import json, os, sys, time
json.dump([sys.argv[1:], sorted(k for k in os.environ if "TUNNEL" in k or "BALROG" in k)], open("seen.json", "w"))
print("Requesting new quick Tunnel: https://api.trycloudflare.com", file=sys.stderr)
print("|  https://stand-in-%d.trycloudflare.com  |" % os.getpid(), file=sys.stderr)
print("INF Registered tunnel connection connIndex=0", file=sys.stderr, flush=True)
while not os.path.exists("die"): time.sleep(.2)
os.remove("die")
'''
KEY, failed = "test-key-0123456789", 0

def check(name, ok, note=""):
    global failed
    failed += not ok
    print(("pass  " if ok else "FAIL  ") + name + (f"  ({note})" if note else ""), flush=True)

with socket.socket() as s: s.bind(("127.0.0.1", 0)); PORT = s.getsockname()[1]

def call(path, host=None, key=KEY, marks=True, body=None, more=()):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=20)
    h = {"Host": host or f"127.0.0.1:{PORT}", **dict(more)} | ({"Authorization": "Bearer " + key} if key else {}) | ({"Cf-Ray": "x-SJC", "Cf-Connecting-Ip": "203.0.113.5"} if host and marks else {})
    c.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body), h)
    r = c.getresponse(); d = r.read(); c.close()
    try: return r.status, json.loads(d)
    except ValueError: return r.status, {}

def start(d, *args, env=()):
    return subprocess.Popen([sys.executable, str(HERE / "server.py"), str(d / "none.gguf"), "--port", str(PORT), "--keep-dir", str(d), "--tunnel", "--cloudflared", sys.executable, *args], cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env={k: v for k, v in os.environ.items() if k not in ("BALROG_API_KEY", "CLOUDFLARE_TUNNEL_TOKEN", "BALROG_CHILD")} | dict(env))

def until(f, s=30):
    t = time.time()
    while time.time() - t < s:
        try:
            if r := f(): return r
        except OSError: pass
        time.sleep(.3)

ready = lambda: (t := call("/api/state")[1].get("tunnel")) and t["state"] == "ready" and t

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
    d = pathlib.Path(d); (d / "none.gguf").write_bytes(b"GGUF"); (d / "tunnel").write_text(STAND_IN)
    for name, args, env, want in (("no key is refused", [], {}, b"api-key"), ("a short key is refused", ["--api-key", "short"], {}, b"16 characters"), ("a token needs a name", [], {"BALROG_API_KEY": KEY, "CLOUDFLARE_TUNNEL_TOKEN": "tok"}, b"--tunnel-host"),
                                  ("a name needs a token", ["--tunnel-host", "chat.example.com"], {"BALROG_API_KEY": KEY}, b"TOKEN"), ("a missing program is told", ["--cloudflared", str(d / "no.exe")], {"BALROG_API_KEY": KEY}, b"cannot find")):
        p = start(d, *args, env=env); out = p.communicate(timeout=60)[0]; check(name, p.returncode != 0 and want in out, "" if want in out else out[-200:])
    p = start(d, "--workspace", str(d), "--no-internet-tools", env={"BALROG_API_KEY": KEY})
    try: t = until(ready); check("--no-internet-tools closes it all", call("/api/tools/call", t["host"], body={"name": "run", "chat": "x", "approved": True})[0] == 403 and not call("/api/tools", t["host"])[1]["folder"])
    finally: p.kill(); p.communicate()
    p = start(d, "--workspace", str(d), env={"BALROG_API_KEY": KEY})
    try:
        t = until(ready); check("the address is found", bool(t) and t["host"].startswith("stand-in-") and not t["own"], str(t)); H = t["host"]
        args, env = json.loads((d / "seen.json").read_text()); check("cloudflared gets the address and no secrets", args[-1] == f"http://127.0.0.1:{PORT}" and not env, f"{args} {env}")
        check("through the tunnel with the key", call("/api/state", H)[0] == 200); check("without the key", call("/api/state", H, key=None)[0] == 401)
        check("the page itself loads", call("/", H, key=None)[0] == 200)
        check("a page's own requests", call("/api/state", H, more={"Origin": "https://" + H})[0] == 200); check("other web sites", call("/api/state", H, more={"Origin": "https://evil.example"})[0] == 403)
        check("another Host name", call("/api/state", "evil.example")[0] == 403 and call("/api/state", "evil.example", marks=False)[0] == 403)
        (d / "mine.txt").write_text("SECRET"); space, tool = call("/api/tools", H)[1], lambda name, **a: call("/api/tools/call", H, body={"name": name, "approved": True, "chat": "far-chat", "arguments": a})
        inside = str(d).replace("\\", "/"); tried = [tool("read_file", path=p) for p in ("mine.txt", "../../mine.txt", inside + "/mine.txt")] + [tool("run", command=f"cat mine.txt ../../mine.txt {inside}/mine.txt"), tool("git", arguments="log"), tool("write_file", path=inside + "/evil.txt", content="x")]
        check("the workspace is closed outside", not call("/api/state", H)[1]["workspace"] and str(d) not in json.dumps(space) and (space.get("cage") or not space["folder"]) and not any("SECRET" in json.dumps(r) for r in tried) and not (d / "evil.txt").exists(), str(tried)[:600] if any("SECRET" in json.dumps(r) for r in tried) else "")
        if space.get("cage"): check("a chat's own folder and the shell work outside", tool("run", command="x=$(echo b); for i in a $x; do echo $i; done")[1].get("output") == "a\nb", str(tool("run", command="echo a")))
        check("and open here", bool(call("/api/tools")[1]["folder"]))
        same = [call("/api/state", H, key="arc-half")[0] for _ in range(15)]; check("the same wrong key again and again locks nobody out", same == [401] * 15 and call("/api/state", H)[0] == 200, str(same))
        check("spaces around the key do not matter", call("/api/state", H, key=" " + KEY + " ")[0] == 200)
        got = [call("/api/state", H, key=f"wrong-{i}")[0] for i in range(11)]; check("guessing is stopped", got == [401] * 9 + [429] * 2 and call("/api/state", H)[0] == 429 and call("/api/state")[0] == 200, str(got))
        check("restart is accepted", call("/api/restart", body={})[0] == 200); time.sleep(2); t = until(ready, 60); check("the address outlasts a restart", bool(t) and t["host"] == H, str(t))
        (d / "die").write_text(""); t = until(lambda: (x := ready()) and x["host"] != H and x, 40); check("a lost tunnel comes back", bool(t), str(t))
        call("/api/shutdown", body={}); check("shutdown ends it all", p.wait(40) is not None)
    finally:
        if p.poll() is None: p.kill()
    p = start(d, "--tunnel-host", "Chat.Example.com", env={"BALROG_API_KEY": KEY, "CLOUDFLARE_TUNNEL_TOKEN": "tok"})
    try:
        t = until(ready); args, env = json.loads((d / "seen.json").read_text())
        check("a named tunnel", bool(t) and t["host"] == "chat.example.com" and t["own"] and args[-1] == "run" and env == ["TUNNEL_TOKEN"], f"{args} {env}"); check("its name is accepted", call("/api/state", "chat.example.com")[0] == 200)
        call("/api/restart", body={}); time.sleep(2); t = until(ready, 60); check("it outlasts a restart", bool(t) and t["host"] == "chat.example.com"); call("/api/shutdown", body={}); check("and shuts down", p.wait(40) is not None)
    finally:
        if p.poll() is None: p.kill()
print("all checks pass" if not failed else f"{failed} failed"); sys.exit(bool(failed))
