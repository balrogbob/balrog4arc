"""Tests for downloads.py and fetch.py against a small stand-in for Hugging Face on this computer. Usage: python serve/test_downloads.py"""
import hashlib, http.server, json, os, pathlib, re, sys, tempfile, threading, time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
bad, asked, SLOW = 0, [], {"on": True}


def check(name, ok, info=""):
    global bad
    bad += not ok
    print("PASS" if ok else "FAIL", name, "" if ok else f"| {info!r}"[:400])


DATA = {"big.gguf": os.urandom(40 << 20), "small.json": b'{"a": 1}' * 50, "x.part-aa": os.urandom(18 << 20), "x.part-ab": os.urandom(5 << 20), "bad.gguf": os.urandom(17 << 20), "sub/dir.json": b"{}"}


class Hub(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        b = DATA[self.path.split("/resolve/v1/")[1]]
        r = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        asked.append((self.path, self.headers.get("Range"), self.headers.get("Authorization")))
        a, z = (int(r[1]), int(r[2] or len(b) - 1)) if r else (0, len(b) - 1)
        self.send_response(206 if r else 200)
        if r: self.send_header("Content-Range", f"bytes {a}-{z}/{len(b)}")
        self.send_header("Content-Length", str(z + 1 - a))
        self.end_headers()
        try:
            for i in range(a, z + 1, 1 << 20):
                self.wfile.write(b[i:min(z + 1, i + (1 << 20))])
                if SLOW["on"]: time.sleep(0.05)
        except OSError: pass

    def log_message(self, *a): pass


web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub)
web.handle_error = lambda *a: None  # a pause cuts the connection
threading.Thread(target=web.serve_forever, daemon=True).start()
os.environ["HF_ENDPOINT"] = f"http://127.0.0.1:{web.server_port}"
import downloads
from downloads import Downloads, DownloadError, read_paths, write_paths

downloads.SPARE = 0
with tempfile.TemporaryDirectory() as t:
    t = pathlib.Path(t)
    entry = lambda *names, **k: {"to": "repo", "files": [{"repo": "o/r", "version": "v1", "path": n, "size": len(DATA[n]), "sha256": hashlib.sha256(DATA[n]).hexdigest() if n != "bad.gguf" else "0" * 64} for n in names]} | k
    (t / "models.json").write_text(json.dumps({"models": [{"id": "one", "file": "%T_BIG%", "template": "%T_SMALL%"}, {"id": "joined", "file": "%T_X%"}, {"id": "broken", "file": "%T_BAD%"}, {"id": "own", "file": "%T_OWN%"}, {"id": "folder", "file": "%T_DIR%"}, {"id": "terms", "file": "%T_TERMS%"}]}))
    bat = t / "local-paths.bat"
    bat.write_bytes(b'rem mine\r\nset "OTHER=C:\\x y\\z.gguf"\r\nset "T_BIG=C:\\models\\none.gguf"\r\n')
    d = Downloads(t / "models.json", t / "models", bat)
    d.files = {"T_BIG": entry("big.gguf"), "T_SMALL": entry("small.json"), "T_X": entry("x.part-aa", "x.part-ab", join="x.strata"), "T_BAD": entry("bad.gguf"), "T_DIR": entry("sub/dir.json", folder="sub"), "T_TERMS": entry("small.json", gated=True)}
    row = lambda m: next(r for r in d.about()["models"] if r["id"] == m)

    def wait(f, most=60):
        end = time.time() + most
        while not f() and time.time() < end: time.sleep(0.05)
        return f()

    check("what is missing", row("one")["state"] == "missing" and row("one")["size"] == (40 << 20) + 400 and row("own")["state"] == "cannot", d.about())
    check("one with terms goes to the browser", row("terms")["state"] == "gated" and row("terms")["links"][0]["url"].endswith("/o/r/resolve/v1/small.json?download=true"), row("terms"))
    for m, name in (("terms", "a file that needs a login"), ("own", "a file that is not there to fetch"), ("nobody", "an unknown model")):
        try: d.start(m); check(name, False)
        except DownloadError: check(name, True)
    d.start("one")
    check("it begins", wait(lambda: row("one")["have"] > 5 << 20), row("one"))
    d.start("joined")
    check("the second one waits", row("joined")["state"] == "waiting")
    d.pause("joined")
    d.pause("one")
    check("a pause", wait(lambda: row("one")["state"] == "paused") and row("one")["have"] > 5 << 20, row("one"))
    kept = row("one")["have"]
    SLOW["on"] = False
    asked.clear()
    d.start("one")
    check("it ends", wait(lambda: d.now is None) and row("one")["state"] == "there", d.about())
    check("it went on where it was", asked and asked[0][1] == f"bytes={kept}-{(40 << 20) - 1}", (kept, asked))
    check("no account was sent", all(a[2] is None for a in asked))
    check("the files are right", (t / "models/repo/big.gguf").read_bytes() == DATA["big.gguf"] and (t / "models/repo/small.json").read_bytes() == DATA["small.json"])
    p = read_paths(bat)
    check("local-paths.bat", p["T_BIG"] == str(t / "models/repo/big.gguf") and p["OTHER"] == "C:\\x y\\z.gguf" and bat.read_bytes().startswith(b"rem mine\r\n") and bat.read_bytes().count(b"T_BIG=") == 1 and b'"T_BIG=%~dp0models' in bat.read_bytes(), bat.read_bytes())
    d.start("joined")
    check("parts are joined", wait(lambda: d.now is None) and (t / "models/repo/x.strata").read_bytes() == DATA["x.part-aa"] + DATA["x.part-ab"] and len(list((t / "models/repo").iterdir())) == 3, list((t / "models/repo").iterdir()))
    d.start("folder")
    check("a folder", wait(lambda: d.now is None) and read_paths(bat)["T_DIR"] == str(t / "models/repo/sub"), read_paths(bat))
    d.start("broken")
    check("a damaged file is not used", wait(lambda: d.now is None) and row("broken")["state"] == "failed" and "damaged" in row("broken")["error"] and row("broken")["have"] == 0 and "T_BAD" not in read_paths(bat), row("broken"))
    for f in ("models", 'C:\\a"b', "C:\\a%b", "C:\\a&b"):
        try: d.move(f); check(f"folder {f}", False)
        except DownloadError: check(f"folder {f} is refused", True)
    d.move(str(t / "other"))
    check("another folder is kept", Downloads(t / "models.json", None, bat).folder == t / "other")
    downloads.SPARE = 1 << 60
    os.environ.pop("T_SMALL"); (t / "models/repo/small.json").unlink()
    try: d.start("one"); check("a full drive", False)
    except DownloadError as x: check("a full drive is refused", "GB free" in str(x), str(x))
with tempfile.TemporaryDirectory() as t:  # files that are here already
    t = pathlib.Path(t)
    def put(name, size=None, data=None): p = t / name; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(data if data is not None else b"x" * size); return p
    F = lambda *files, **k: {"to": "Repo-GGUF", "files": [{"repo": "org/Repo-GGUF", "version": "v", "path": n, "size": z, "sha256": ""} for n, z in files]} | k
    downloads.SMALL = 100
    (t / "models.json").write_text(json.dumps({"models": [{"id": "llm", "file": "%H_M%", "drafter": "%H_D%", "vision": "%H_V%"}, {"id": "split", "file": "%H_S%"}, {"id": "joined", "file": "%H_J%"}, {"id": "songs", "file": "%H_A%", "music_encoder": "%H_E%"}, {"id": "own", "file": "%H_OWN%"}]}))
    bat = t / "local-paths.bat"
    d = Downloads(t / "models.json", t / "models", bat)
    d.names["H_OWN"] = "C:\\models\\own-file.strata"
    d.files = {"H_M": F(("m.gguf", 1000)), "H_D": F(("MTP/d.gguf", 500)), "H_V": F(("mmproj.gguf", 300)), "H_S": F(("Q/s-00001-of-00002.gguf", 700), ("Q/s-00002-of-00002.gguf", 400)), "H_J": F(("j.strata.part-aa", 600), ("j.strata.part-ab", 200), join="j.strata"),
               "H_A": F(("turbo/config.json", 20), ("turbo/model.safetensors", 900), folder="turbo"), "H_E": F(("enc/model.safetensors", 800), folder="enc")}
    row = lambda m: next(r for r in d.about()["models"] if r["id"] == m)
    def no(name, words, *a):
        try: d.use(*a); check(name, False, "taken")
        except DownloadError as x: check(name, words in str(x), str(x))
    check("the page gets names and sizes", [(f["name"], f["size"], f["folder"]) for f in row("llm")["files"]] == [("m.gguf", 1000, False), ("d.gguf", 500, False), ("mmproj.gguf", 300, False)] and row("songs")["files"][0]["folder"] and row("own")["files"][0]["name"] == "own-file.strata", row("own"))
    m = put("lm/org/Repo-GGUF/renamed.gguf", 1000); put("lm/org/Repo-GGUF/MTP/d.gguf", 500); put("lm/org/Repo-GGUF/mmproj.gguf", 299)
    no("a file of another size", "another file", "llm", "H_M", put("other.gguf", 999))
    no("a file that is not there", "exists", "llm", "H_M", t / "none.gguf")
    no("a folder in place of a file", "exists", "llm", "H_M", t)
    no("a file of another model", "no such file", "llm", "H_S", m)
    no("a path local-paths.bat cannot hold", "characters", "llm", "H_M", put("a%b/m.gguf", 1000))
    check("nothing was written", not bat.exists())
    check("a renamed file is taken, and its drafter beside it", d.use("llm", "H_M", str(m)) == ["H_M", "H_D"], read_paths(bat))
    check("only what fits is found", read_paths(bat)["H_D"] == str(t / "lm/org/Repo-GGUF/MTP/d.gguf") and "H_V" not in read_paths(bat) and [f["var"] for f in row("llm")["files"]] == ["H_V"] and d.fresh, read_paths(bat))
    d.use("llm", "H_V", str(put("pics/mmproj.gguf", 300)))
    check("then it is here", row("llm")["state"] == "there" and row("llm")["files"] == [], row("llm"))
    s = put("s/s-00001-of-00002.gguf", 700)
    no("the second half is missing", "s-00002-of-00002.gguf is missing", "split", "H_S", s)
    put("s/s-00002-of-00002.gguf", 400)
    no("halves keep their names", "called s-00001", "split", "H_S", put("s/first.gguf", 700))
    check("both halves", d.use("split", "H_S", str(s)) == ["H_S"])
    no("one part of a joined file", "another file", "joined", "H_J", put("j.strata.part-aa", 600))
    check("a joined file", d.use("joined", "H_J", str(put("j.strata", 800))) == ["H_J"])
    no("an empty folder", "missing", "songs", "H_A", (t / "s"))
    put("ace/turbo/config.json", 25); a = put("ace/turbo/model.safetensors", 900).parent; put("ace/enc/model.safetensors", 800)
    seen = []
    def place(key, p):
        if "other" in p: raise ValueError("this file is a text encoder")
        seen.append((key, p))
    no("the page's own check", "text encoder", "songs", "H_A", str(t / "other.gguf"), place)
    check("into the page's settings", d.use("songs", "H_A", str(a), place) == ["H_A", "H_E"] and seen == [("file", str(a)), ("music_encoder", str(t / "ace/enc"))] and "H_A" not in read_paths(bat), seen)
    d.elsewhere = lambda v: str(a) if v in ("H_A", "H_E") else ""
    check("files set on the page count", row("songs")["state"] == "there", row("songs"))
    no("another kind of file", "not a model file", "own", "H_OWN", put("notes.txt", 10))
    check("one that is not on the list", d.use("own", "H_OWN", str(put("mine.strata", 10))) == ["H_OWN"] and row("own")["state"] == "there")
print("all passed" if not bad else f"{bad} failed")
sys.exit(bool(bad))
