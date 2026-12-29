"""python app/test_app.py [port]: tests bin/balrog4arc.exe: the single file, its set-up, and the window from start to quit, with a server that has no models.
Windows open meanwhile. Needs no graphics card. HKCU\\Software\\balrog4arc is set aside and put back."""
import ctypes, filecmp, http.server, pathlib, shutil, subprocess, sys, tempfile, threading, time, urllib.request, winreg
from ctypes import wintypes as w
ROOT, PORT = pathlib.Path(__file__).resolve().parents[1], int((sys.argv + ["8398"])[1])
APP, T, KEY = ROOT / "bin/balrog4arc.exe", pathlib.Path(tempfile.mkdtemp(prefix="app-")), r"Software\balrog4arc"
u = ctypes.windll.user32; u.FindWindowW.restype = ctypes.c_void_p; u.PostMessageW.argtypes = [ctypes.c_void_p, w.UINT, ctypes.c_size_t, ctypes.c_ssize_t]; u.IsWindowVisible.argtypes = [ctypes.c_void_p]; u.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
CLOSE, CLICK, STAY, QUIT = 0x10, 0x400 + 102, 3, 4


def win(): return u.FindWindowW(f"balrog4arc-app-{PORT}", None)
def up():
    try: return urllib.request.urlopen(f"http://127.0.0.1:{PORT}/", timeout=2).status == 200
    except OSError: return False
def wait(f, s=40):
    t = time.time()
    while time.time() - t < s:
        if x := f(): return round(time.time() - t, 1) or .1
        time.sleep(.2)
    return None
def dialog(pid):
    got = []
    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def each(h, _):
        p = w.DWORD(); u.GetWindowThreadProcessId(h, ctypes.byref(p)); c = ctypes.create_unicode_buffer(50); u.GetClassNameW(ctypes.c_void_p(h), c, 50)
        if p.value == pid and c.value == "#32770" and u.IsWindowVisible(h): got.append(h)
        return True
    u.EnumWindows(each, 0); return got and got[0]

def owner(): p = w.DWORD(); u.GetWindowThreadProcessId(win(), ctypes.byref(p)); return p.value
def answer(k): u.PostMessageW(win(), CLOSE, 0, 0); assert wait(lambda: dialog(owner()), 10); u.PostMessageW(dialog(owner()), CLICK, k, 0)
def post(path): urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", b"{}", {"Content-Type": "application/json"}), timeout=5).read()


assert not up() and not win(), f"port {PORT} is in use"
stage, one, to = T / "stage", T / "one.exe", T / "set up here" / "balrog4arc"
for f in subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "serve", "models.json", "tokenizers", "start-all-models.bat", "local-paths.example.bat", "mcp.example.json"], cwd=ROOT, capture_output=True, text=True).stdout.splitlines():
    (stage / f).parent.mkdir(parents=True, exist_ok=True); shutil.copy(ROOT / f, stage / f)
shutil.copy(APP, stage); (stage / "VERSION").write_text("1.2.3-test\n"); (stage / "ünï çode").mkdir(); (stage / "ünï çode/empty").write_bytes(b""); (stage / "large.bin").write_bytes(bytes(range(256)) * 280000)  # more than one block

# the single file: whole, damaged, and an ordinary program without files
assert subprocess.run([APP, "--pack", stage, one, "1.2.3-test"], timeout=100).returncode == 0
b = bytearray(one.read_bytes()); b[(APP.stat().st_size + len(b)) // 2] ^= 1; (T / "bad.exe").write_bytes(b)
assert subprocess.run([T / "bad.exe", "--unpack", T / "un"], timeout=60).returncode == 1 and subprocess.run([APP, "--unpack", T / "un"], timeout=60).returncode == 1

k = winreg.CreateKey(winreg.HKEY_CURRENT_USER, KEY)
try: old = winreg.QueryValueEx(k, "Folder")[0]
except OSError: old = None
try:
    winreg.SetValueEx(k, "Folder", 0, winreg.REG_SZ, str(to)); start = lambda *a: subprocess.Popen([one, "--port", str(PORT), *a])
    p = start("--api-key", "a key&1"); assert wait(lambda: dialog(p.pid), 10); u.PostMessageW(dialog(p.pid), CLICK, 1, 0); assert p.wait(60) == 0
    assert all((to / f.relative_to(stage)).is_file() and filecmp.cmp(f, to / f.relative_to(stage), False) for f in stage.rglob("*") if f.is_file()) and wait(win) and wait(up)
    assert start().wait(20) == 0; time.sleep(1); answer(QUIT); assert wait(lambda: not up() and not win(), 40); print("set up once, started, and quit without knowing the key")
    start().wait(20); assert wait(win) and wait(up); answer(STAY); time.sleep(1); assert not u.IsWindowVisible(win()) and up(); start().wait(20); time.sleep(1); assert u.IsWindowVisible(win()); print("stays in the background, and comes back")
    post("/api/restart"); assert wait(lambda: not up(), 20); assert wait(up) and win(); post("/api/shutdown"); assert wait(lambda: not up(), 20); time.sleep(1); assert win(); answer(QUIT); assert wait(lambda: not win(), 20); print("a restart and an end from the page")
    s = subprocess.Popen([sys.executable, "-X", "utf8", "serve/server.py", "--models", "models.json", "--no-open", "--port", str(PORT)], cwd=to, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); assert wait(up)
    start().wait(20); assert wait(win); time.sleep(2); answer(QUIT); assert wait(lambda: not win(), 20) and up(); post("/api/shutdown"); s.wait(20); print("joins a server that runs, and leaves it on")
    other = http.server.HTTPServer(("127.0.0.1", PORT), http.server.BaseHTTPRequestHandler); threading.Thread(target=other.serve_forever, daemon=True).start()
    start().wait(20); assert wait(win); time.sleep(3); answer(QUIT); assert wait(lambda: not win(), 20); other.shutdown(); other.server_close(); print("another program on the port")
finally:
    if old is None: k.Close(); winreg.DeleteKey(winreg.HKEY_CURRENT_USER, KEY)
    else: winreg.SetValueEx(k, "Folder", 0, winreg.REG_SZ, old)
time.sleep(1); shutil.rmtree(T, ignore_errors=True); print("all right")
