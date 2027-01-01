"""Checks the saved chats: files, versions, two browsers at once, pictures, and who may use them. Needs no model."""
import http.client, json, os, pathlib, socket, subprocess, sys, tempfile, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import chats

bad = 0
def check(name, ok, info=""):
    global bad
    bad += not ok
    if not ok: print("FAIL", name, str(info)[:300])

def fails(f, code=None, status=None):
    try: f()
    except chats.ChatError as x: return (code is None or x.code == code) and (status is None or x.status == status)
    return False

U, PNG = lambda t: {"role": "user", "content": t}, b"\x89PNG\r\n\x1a\n" + bytes(50)
drawn = lambda i: [U("draw"), {"role": "assistant", "content": "", "calls": [{"id": "c1", "name": "make_picture", "args": {}, "picture": {"n": 1, "id": i}}]}, {"role": "tool", "id": "c1", "content": "ok", "picture": i}]

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
    d = pathlib.Path(d)
    k = chats.Chats(d / "chats")
    check("empty at first", k.list()["chats"] == [] and not (d / "chats").exists())
    t0, a = k.token, k.put("mjabc123", {"title": "Größe 🙂", "msgs": [U("hello")], "rev": None, "at": 1000})
    check("a readable JSON file", json.loads((d / "chats/mjabc123.json").read_text("utf8")) == {"title": "Größe 🙂", "at": 1000, "msgs": [U("hello")]})
    check("pages can notice it", k.token != t0)
    check("read back", k.get("mjabc123")["msgs"] == [U("hello")] and k.get("mjabc123")["rev"] == a["rev"])
    b = k.put("mjabc123", {"title": "Größe 🙂", "msgs": [U("hello"), U("one")], "rev": a["rev"], "at": 2000})
    check("a change by an old version is refused", fails(lambda: k.put("mjabc123", {"title": "x", "msgs": [U("two")], "rev": a["rev"]}), "chat_changed", 409))
    check("a new chat never replaces one", fails(lambda: k.put("mjabc123", {"title": "x", "msgs": [], "rev": None}), "chat_changed"))
    check("the same again is fine", k.put("mjabc123", {"title": "Größe 🙂", "msgs": [U("hello"), U("one")], "rev": None})["rev"] == b["rev"])
    check("nothing was lost", len(k.get("mjabc123")["msgs"]) == 2)
    r = [k.put("mjfast01", {"title": "t", "msgs": [U("0")], "rev": None})["rev"]]
    for i in range(1, 60): r.append(k.put("mjfast01", {"title": "t", "msgs": [U(str(i))], "rev": r[-1]})["rev"])
    check("quick saves have versions of their own", len(set(r)) == 60 and r == sorted(r, key=int)); k.delete("mjfast01")
    for x in ("..", "con", "a/b", "../../server", "ABCDEFG", "a" * 60, "mjabc123.json", None): check(f"name {x!r}", fails(lambda: k.get(x), status=400))
    for x in ({}, {"title": 1, "msgs": []}, {"title": "a", "msgs": "b"}, {"title": "a", "msgs": [1]}, {"title": "a", "msgs": [], "rev": 5}): check(f"wrong chat {x}", fails(lambda: k.put("mjabc124", x), status=400))
    k.put("mjodd123", {"title": "half \ud83d", "msgs": [U("\ud83d")], "rev": None}); check("half a character", k.get("mjodd123")["msgs"] == [U("\ud83d")]); k.delete("mjodd123")
    p, q = "mjpict01-abc123", "mjpict02-abc123"
    check("a picture is asked for", k.put("mjpic001", {"title": "p", "msgs": drawn(p), "rev": None})["missing"] == [p])
    check("a picture of no chat is refused", fails(lambda: k.put_media(q, PNG), status=404))
    check("no other files", fails(lambda: k.put_media(p, b"<html>"), status=415) and fails(lambda: k.put_media("../x", PNG), status=400))
    k.put_media(p, PNG); k.put_media(p + ".seen", b"\xff\xd8\xff" + bytes(9))
    check("pictures come back", k.get_media(p) == (PNG, "image/png") and k.get_media(p + ".seen")[1] == "image/jpeg" and k.list()["chats"][0]["missing"] == [])
    k.put("mjpic002", {"title": "p2", "msgs": drawn(p), "rev": None}); k.delete("mjpic001")
    check("a picture that another chat shows stays", k.get_media(p)[0] == PNG)
    (d / "chats/mjbroken.json").write_text('{"title": ')
    check("a damaged file does not hide the others", k.list()["damaged"] == 1 and len(k.list()["chats"]) == 2)
    check("a damaged file is not written over", fails(lambda: k.put("mjbroken", {"title": "a", "msgs": [], "rev": None}), "chat_damaged"))
    k.delete("mjpic002"); check("with a damaged chat no picture is deleted", k.get_media(p)[0] == PNG)
    k.delete("mjbroken")
    r = k.put("mjpic003", {"title": "p3", "msgs": drawn(p), "rev": None}); k.put("mjpic003", {"title": "p3", "msgs": [U("again")], "rev": r["rev"]})
    check("a picture that no chat shows goes", fails(lambda: k.get_media(p), status=404) and not list((d / "chats/media").iterdir()))
    k.delete("mjpic003"); check("deleted", fails(lambda: k.get("mjpic003"), "chat_gone", 404) and fails(lambda: k.put("mjpic003", {"title": "a", "msgs": [], "rev": r["rev"]}), "chat_gone", 409))
    check("a restart keeps them", [c["title"] for c in chats.Chats(d / "chats").list()["chats"]] == ["Größe 🙂"])
    check("nothing half written", not list(d.rglob("*.new")))

    KEY = "test-only-key-1234567"
    (d / "none.gguf").write_bytes(b"GGUF")
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try: s.connect(("10.255.255.255", 1)); LAN = s.getsockname()[0]
    except OSError: LAN = None
    s.close()
    def serve(*args, key=KEY):
        with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
        env = {k: v for k, v in os.environ.items() if k not in ("BALROG_API_KEY", "BALROG_CHILD")} | ({"BALROG_API_KEY": key} if key else {})
        return port, subprocess.Popen([sys.executable, str(HERE / "server.py"), str(d / "none.gguf"), "--port", str(port), *(("--host", "0.0.0.0") if key else ()), "--no-open", "--keep-dir", str(d), *args], cwd=d, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, env=env)
    def call(port, path, body=None, host="127.0.0.1", key=KEY, more={}):
        t = time.time()
        while time.time() - t < 20:
            try:
                c = http.client.HTTPConnection(host, port, timeout=20)
                c.request("GET" if body is None else "POST", path, body if body is None or isinstance(body, bytes) else json.dumps(body), ({"Authorization": "Bearer " + key} if key else {}) | more)
                r = c.getresponse(); data = r.read(); c.close()
                return r.status, json.loads(data) if "json" in r.headers["Content-Type"] else data
            except ConnectionRefusedError: time.sleep(.1)
    runs = [serve(), serve(key=None), serve("--no-save-chats")]
    try:
        a, b, c = (r[0] for r in runs); new = {"title": "web", "msgs": drawn(p), "rev": None}
        check("the state tells it", call(a, "/api/state")[1]["chats"] and call(c, "/api/state")[1]["chats"] is None)
        check("save and list", call(a, "/api/chats/mjweb001", new)[1]["missing"] == [p] and len(call(a, "/api/chats")[1]["chats"]) == 2)
        who = {"of": "mjweb001", "name": "parser", "model": "m", "by": "m", "n": 1, "told": False}; r = call(a, "/api/chats/mjagent1", {"title": "parser", "msgs": [], "agent": who | {"junk": "x"}, "rev": None})[1]
        check("an agent's chat", call(a, "/api/chats/mjagent1")[1]["agent"] == who and next(c for c in call(a, "/api/chats")[1]["chats"] if c["id"] == "mjagent1")["agent"] == who)
        check("only its details change", call(a, "/api/chats/mjagent1", {"title": "parser", "msgs": [], "agent": who | {"told": True}, "rev": r["rev"]})[1]["rev"] != r["rev"] and call(a, "/api/chats/mjagent1")[1]["agent"]["told"])
        check("no agent of something else", "agent" not in (call(a, "/api/chats/mjagent2", {"title": "x", "msgs": [], "agent": who | {"of": "../x"}, "rev": None}) and call(a, "/api/chats/mjagent2")[1])); [call(a, f"/api/chats/mjagent{i}/delete", {}) for i in (1, 2)]
        check("a picture over the web", call(a, "/api/chats/media/" + p, PNG)[0] == 200 and call(a, "/api/chats/media/" + p) == (200, PNG))
        check("no key, no chats", call(a, "/api/chats", key="wrong")[0] == 401 and call(a, "/api/chats/mjweb001", key=None)[0] == 401)
        check("no other web site", call(a, "/api/chats/mjweb001/delete", {}, more={"Origin": "http://evil.example"})[0] == 403)
        check("no way out of the folder", all(call(a, "/api/chats/" + x)[0] in (400, 404) for x in ("..%2f..%2fserver", "../workspaces", "media/..%5c..%5cx", "media/../../x")))
        if LAN:
            check("the network needs the key", call(a, "/api/chats", host=LAN)[0] == 200 and call(a, "/api/chats", host=LAN, key=None)[0] == 401)
        check("at the computer no key is needed", call(b, "/api/chats", key=None)[0] == 200)
        check("a proxy is not this computer", call(b, "/api/chats", key=None, more={"X-Forwarded-For": "1.2.3.4"})[0] == 403)
        check("switched off", call(c, "/api/chats")[0] == 404)
        check("the archive needs the key", call(a, "/api/archive")[0] == 200 and call(a, "/api/archive", key="wrong")[0] == 401 and call(a, "/api/archive", {"do": "delete", "id": "x"}, key=None)[0] == 401)
        check("no archive for other web sites", call(a, "/api/archive", {"do": "delete", "id": "x"}, more={"Origin": "http://evil.example"})[0] == 403)
        check("only what is there", call(a, "/api/archive", {"do": "add", "id": "nochat01", "rev": "1"})[0] == 404 and call(a, "/api/archive", {"do": "restore", "id": "../x"})[0] == 400 and call(a, "/api/archive", {"do": "restore", "id": "x"})[0] == 409)
        check("no archive without chats", call(c, "/api/archive")[0] == 404)
        check("delete over the web", call(a, "/api/chats/mjweb001/delete", {})[0] == 200 and call(a, "/api/chats/mjweb001")[0] == 404 and call(a, "/api/chats/media/" + p)[0] == 404)
    finally:
        for r in runs: r[1].kill(); r[1].wait()
print("all checks pass" if not bad else f"{bad} failed"); sys.exit(bool(bad))
