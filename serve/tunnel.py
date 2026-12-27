"""Makes the server reachable from the internet through a Cloudflare tunnel, by running Cloudflare's program cloudflared.

Two kinds: a quick tunnel needs no account and gets a new random address at each start; Cloudflare offers it for tests, without a promise that it stays up.
A named tunnel, made in Cloudflare's dashboard, keeps its address. Its token comes from the environment, never from the command line."""
import collections, hashlib, json, os, pathlib, re, shutil, subprocess, sys, threading, time
from omni import HIDDEN, tie

ADDRESS = re.compile(r"https://([a-z0-9-]+\.trycloudflare\.com)\b")
NAME = re.compile(r"(?=.{4,253}$)([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]*[a-z0-9]")
KEY_CHARS = 16  # the shortest API key that may guard a server on the internet
MARKS = ("Cf-Ray", "Cf-Connecting-Ip", "Cf-Visitor", "Cdn-Loop")


class TunnelError(Exception): pass


def program(given=None):
    """Where cloudflared is: as given, on the PATH, or where its installer puts it."""
    if given: return str(given) if pathlib.Path(given).is_file() else None
    usual = [pathlib.Path(os.environ[v]) / "cloudflared" / "cloudflared.exe" for v in ("ProgramFiles(x86)", "ProgramFiles") if v in os.environ]
    return shutil.which("cloudflared") or next((str(p) for p in usual if p.is_file()), None)


def check(key, host, token):
    """Refuses what would leave the server open, before anything starts."""
    if not key or len(key) < KEY_CHARS: raise TunnelError(f"--tunnel opens the server to the internet: set an --api-key of at least {KEY_CHARS} characters too")
    if token and not host: raise TunnelError("--tunnel with a token also needs --tunnel-host, the name you gave the tunnel at Cloudflare")
    if host and not token: raise TunnelError("--tunnel-host needs the tunnel's token in CLOUDFLARE_TUNNEL_TOKEN")
    if host and not NAME.fullmatch(host.lower()): raise TunnelError("--tunnel-host is a name such as chat.example.com, without https://")


class Tunnel:
    def __init__(self, prog, address, note, host=None, token=None):
        """note: a file that tells the address to a server started again after a restart, while this tunnel stays up."""
        self.prog, self.address, self.note, self.token = prog, address, pathlib.Path(note), token
        self.fixed = host.lower() if host else None
        self.host, self.state, self.proc, self.ended, self.tail = self.fixed, "connecting", None, threading.Event(), collections.deque(maxlen=5)
        self.write()
        threading.Thread(target=self.run, daemon=True).start()

    def command(self):
        c = [self.prog, "tunnel", "--no-autoupdate"]
        return [*c, "run"] if self.token else [*c, "--url", f"http://{self.address}"]

    def about(self): return {"host": self.host, "state": self.state, "own": bool(self.token)}

    def write(self):
        try: self.note.write_text(json.dumps(self.about()), "utf8")
        except OSError: pass

    def set(self, state, host=None):
        if (state, host or self.host) == (self.state, self.host): return
        self.state, self.host = state, host or self.host
        self.write()
        if state == "ready": print(f"reachable from the internet: https://{self.host}  (needs the API key)", flush=True)

    def run(self):
        env = {k: v for k, v in os.environ.items() if k not in ("BALROG_API_KEY", "CLOUDFLARE_TUNNEL_TOKEN") and not k.startswith("TUNNEL_")}
        if self.token: env["TUNNEL_TOKEN"] = self.token
        wait = 2
        while not self.ended.is_set():
            t = time.time()
            try: self.proc = subprocess.Popen(self.command(), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=env, creationflags=HIDDEN)
            except OSError as x: return self.fail(f"cloudflared does not start: {x}")
            job = tie(self.proc)
            if self.ended.is_set(): self.proc.kill()
            seen = self.fixed
            for line in self.proc.stderr:
                line = line.decode("utf8", "replace").strip()
                self.tail.append(line)
                if not self.token and (m := ADDRESS.search(line)) and m[1] != "api.trycloudflare.com": seen = m[1]
                if seen and "Registered tunnel connection" in line: self.set("ready", seen)
            self.proc.wait()
            del job
            if self.ended.is_set(): break
            self.set("connecting")
            wait = 2 if time.time() - t > 120 else min(wait * 2, 60)
            print(f"the tunnel ended, trying again in {wait} s: {self.tail[-1][:300] if self.tail else 'no message'}", file=sys.stderr, flush=True)
            self.ended.wait(wait)

    def fail(self, what):
        self.set("failed")
        print(what, file=sys.stderr, flush=True)

    def close(self):
        self.ended.set()
        if self.proc and self.proc.poll() is None: self.proc.kill()
        try: self.note.unlink(missing_ok=True)
        except OSError: pass


class Kept:
    """The tunnel of the server before a restart, seen from the one after it."""
    def __init__(self, note): self.note, self.read, self.last = pathlib.Path(note), 0, {"host": None, "state": "connecting", "own": False}

    def about(self):
        if time.time() - self.read > 1:
            self.read = time.time()
            try: self.last = json.loads(self.note.read_text("utf8"))
            except (OSError, ValueError): pass
        return self.last

    def close(self): pass


class Guard:
    """Stops an address from guessing keys: after ten different wrong ones it is turned away for a minute, even with the right one. The same wrong key again is no
    guess: the page asks every second with what stands in its field."""
    EACH, SPAN = 10, 60

    def __init__(self): self.wrong, self.lock = collections.deque(maxlen=10000), threading.Lock()

    def full(self, who):
        with self.lock:
            while self.wrong and time.time() - self.wrong[0][0] > self.SPAN: self.wrong.popleft()
            return len({k for _, w, k in self.wrong if w == who}) >= self.EACH

    def miss(self, who, given):
        k = hashlib.sha256(given.encode("utf8", "replace")).digest()  # not the key itself: it may be nearly right
        with self.lock:
            if not any(w == who and x == k for _, w, x in self.wrong): self.wrong.append((time.time(), who, k))


def through(headers, host, about):
    """Whether a request came in through the tunnel. Cloudflare marks each one; what a client adds itself can only make it count as one, which allows less."""
    return any(k in headers for k in MARKS) or bool(about["host"]) and host.lower() == about["host"]
