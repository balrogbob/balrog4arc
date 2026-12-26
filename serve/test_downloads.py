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
print("all passed" if not bad else f"{bad} failed")
sys.exit(bool(bad))
