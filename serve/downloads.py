"""Model files from Hugging Face, for the chat page and the command line.

Only the files in downloads.json can be fetched, each in one exact version with its checksum, and only into the models folder. So whoever may use the page over the network
can start or pause a download, but cannot choose what is fetched or where it goes. When all files of a model are there, their paths go into local-paths.bat.

Usage: python serve/downloads.py                 lists the models, and what is missing
       python serve/downloads.py MODEL...        fetches their files (Ctrl+C pauses, the same command goes on)
       python serve/downloads.py --folder F      keeps models in this folder from now on"""
import json, os, pathlib, re, shutil, subprocess, sys, threading, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPARE = 5 << 30  # bytes to leave free on the drive


class DownloadError(Exception): pass


def read_paths(file=ROOT / "local-paths.bat"):
    """The variables that local-paths.bat sets."""
    try: text = file.read_bytes().decode("oem" if os.name == "nt" else "utf8", "replace")
    except OSError: return {}
    found = re.findall(r'^[ \t]*set[ \t]+"?([A-Za-z0-9_]+)=([^"\r\n]*)', text, re.M | re.I)
    return {k.upper(): v.strip().replace("%~dp0", str(file.parent) + os.sep) for k, v in found}


def write_paths(new, file=ROOT / "local-paths.bat"):
    """Sets variables in local-paths.bat: their lines change, and the rest of the file stays as it is."""
    code = "oem" if os.name == "nt" else "utf8"
    try: raw = file.read_bytes()
    except FileNotFoundError: raw = b"rem Where the models are on this computer. Written by the download of models; you can edit it.\r\n"
    lines = raw.decode(code, "surrogateescape" if code == "utf8" else "strict").splitlines()
    base = str(file.parent) + os.sep
    for k, v in new.items():
        shown = "%~dp0" + v[len(base):] if v.lower().startswith(base.lower()) else v
        line = f'set "{k}={shown}"'
        at = [i for i, l in enumerate(lines) if re.match(rf'[ \t]*set[ \t]+"?{k}=', l, re.I)]
        if at: lines[at[-1]] = line
        else: lines.append(line)
    try: data = ("\r\n".join(lines) + "\r\n").encode(code)
    except UnicodeEncodeError: raise DownloadError("local-paths.bat cannot hold this path: choose a models folder with plain letters")
    if data == raw: return
    part = file.with_suffix(".new")
    part.write_bytes(data)
    if file.exists(): shutil.copy2(file, file.with_name("local-paths.old.bat"))
    os.replace(part, file)


def fill_in(env=os.environ):
    """Takes the paths from local-paths.bat that the start script did not set, or that have changed since: after a restart from the page."""
    for k, v in read_paths().items():
        if v and os.path.exists(v) and not os.path.exists(env.get(k, "")): env[k] = v


class Downloads:
    def __init__(self, models=ROOT / "models.json", folder=None, paths=ROOT / "local-paths.bat"):
        self.files = json.loads((pathlib.Path(__file__).parent / "downloads.json").read_text("utf8"))
        self.paths, self.lock = paths, threading.RLock()
        self.folder = pathlib.Path(folder or read_paths(paths).get("B4A_MODELS") or ROOT / "models")
        try: listed = json.loads(pathlib.Path(models).read_text("utf8"))
        except (OSError, ValueError, TypeError): listed = {}
        self.needs = {r["id"]: re.findall(r"%(\w+)%", " ".join(str(v) for v in r.values())) for r in listed.get("models", []) if isinstance(r, dict) and "id" in r}
        self.optional = {r["id"] for r in listed.get("models", []) if isinstance(r, dict) and ("image_encoder" in r or "music_encoder" in r or "solid_eyes" in r or "speech_ready" in r)}  # these work without some of their files
        self.proc, self.now, self.queue, self.errors, self.note, self.fresh, self.rate, self.seen = None, None, [], {}, "", False, 0.0, None

    # Which files a model needs, and which are there.
    def spot(self, var):
        """Where the variable will point, and the files behind it."""
        e = self.files[var]
        base = self.folder / e["to"]
        files = [{**f, "to": str(base / f["path"])} for f in e["files"]]
        whole = e.get("join")
        return str(base / whole if whole else base / e["folder"] if "folder" in e else base / e["files"][0]["path"]), files, bool(whole)

    def has(self, var):
        """The variable is set, and to something that exists."""
        p = os.environ.get(var) or read_paths(self.paths).get(var, "")
        return bool(p) and os.path.exists(p)

    @staticmethod
    def size(path):
        try: return os.path.getsize(path)
        except OSError: return 0

    def look(self, model):
        files, wants = {}, list(dict.fromkeys(v for v in self.needs[model] if not self.has(v)))
        lost = [v for v in wants if v not in self.files]
        for v in wants:
            if v in self.files:
                to, parts, joined = self.spot(v)
                for f in parts: files[f["to"]] = f["size"], f["size"] if joined and os.path.isfile(to) else min(f["size"], max(self.size(f["to"]), self.size(f["to"] + ".part")))
        return wants, lost, sum(s for s, _ in files.values()), sum(h for _, h in files.values())

    def about(self):
        with self.lock:
            rows = []
            for m in self.needs:
                wants, lost, size, have = self.look(m)
                able = not lost or m in self.optional and any(v in self.files for v in wants)
                busy = m == self.now
                gated = [f for v in wants if self.files.get(v, {}).get("gated") for f in self.files[v]["files"]]  # only a browser that is signed in there gets these
                state = "gated" if gated else "running" if busy else "waiting" if m in self.queue else "failed" if m in self.errors else "there" if not wants or m in self.optional and not size else "cannot" if not able else "paused" if have else "missing"
                sources = sorted({f["repo"] for v in wants if v in self.files for f in self.files[v]["files"]})
                rows.append({"id": m, "state": state, "size": size, "have": have, "sources": sources, "error": self.errors.get(m), **({"links": [{"name": f["path"].rsplit("/", 1)[-1], "size": f["size"], "url": f"https://huggingface.co/{f['repo']}/resolve/{f['version']}/{f['path']}?download=true"} for f in gated]} if gated else {}), **({"rate": self.rate, "note": self.note} if busy else {})})
            return {"models": rows, "folder": str(self.folder), "free": self.free(), "restart": self.fresh}

    def free(self):
        p = self.folder
        while not p.exists() and p != p.parent: p = p.parent
        try: return shutil.disk_usage(p).free
        except OSError: return 0

    # Starting and pausing. One model at a time, the others wait.
    def start(self, model):
        with self.lock:
            if model not in self.needs: raise DownloadError(f"there is no model named {model}")
            if model == self.now or model in self.queue: return
            wants, lost, size, have = self.look(model)
            if lost and model not in self.optional: raise DownloadError(f"{model} needs a file that is not on Hugging Face ({', '.join(lost)}). docs/FULL_README.md says where it comes from, under Models.")
            if any(self.files[v].get("gated") for v in wants if v in self.files): raise DownloadError(f"{model} can only be downloaded in a browser: sign in at Hugging Face and accept its terms there first")
            if not size: raise DownloadError(f"all files of {model} are here already")
            if size - have > self.free() - SPARE: raise DownloadError(f"{model} needs {(size - have) / 1e9:.1f} GB more, and {self.folder} has {self.free() / 1e9:.1f} GB free, of which 5 stay free")
            self.errors.pop(model, None)
            self.queue.append(model)
            self.next()

    def pause(self, model):
        with self.lock:
            if model in self.queue: self.queue.remove(model)
            if model == self.now and self.proc: self.proc.terminate()

    def next(self):
        if self.now or not self.queue: return
        self.now, self.note, self.rate, self.seen = self.queue.pop(0), "", 0.0, None
        work, joins = {}, []
        for v in self.look(self.now)[0]:
            if v not in self.files: continue
            to, files, joined = self.spot(v)
            if joined and os.path.isfile(to): continue
            work |= {f["to"]: f for f in files}
            if joined: joins.append({"to": to, "parts": files})
        self.proc = subprocess.Popen([sys.executable, "-X", "utf8", str(pathlib.Path(__file__).with_name("fetch.py"))], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf8",
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        self.proc.stdin.write(json.dumps({"files": list(work.values()), "join": joins}) + "\n")
        self.proc.stdin.flush()
        threading.Thread(target=self.listen, args=(self.proc, self.now), daemon=True).start()
        threading.Thread(target=self.measure, args=(self.proc, self.now), daemon=True).start()

    def listen(self, p, model):
        done = False
        for line in p.stdout:
            try: m = json.loads(line)
            except ValueError: continue
            if m["event"] == "checking": self.note = "checking " + m["file"]
            elif m["event"] == "file": self.note = ""
            elif m["event"] == "error": self.errors[model] = m["text"]
            elif m["event"] == "done": done = True
        p.wait()
        with self.lock:
            if done:
                try: self.found(model)
                except (OSError, DownloadError) as x: self.errors[model] = f"the files are here, but local-paths.bat could not be changed: {x}"
            self.now = self.proc = None
            self.next()

    def found(self, model):
        new = {v: self.spot(v)[0] for v in dict.fromkeys(self.needs[model]) if v in self.files and not self.has(v) and os.path.exists(self.spot(v)[0])}
        write_paths(new, self.paths)
        os.environ.update(new)
        self.fresh = True

    def measure(self, p, model):
        """The speed, over the last 10 seconds."""
        seen = []
        while p.poll() is None:
            seen = seen[-10:] + [(time.time(), self.look(model)[3])]
            if len(seen) > 1: self.rate = max(0.0, (seen[-1][1] - seen[0][1]) / (seen[-1][0] - seen[0][0]))
            time.sleep(1)

    def move(self, folder):
        """Another models folder, for what is fetched from now on."""
        with self.lock:
            if self.now or self.queue: raise DownloadError("pause the downloads first")
            p = pathlib.Path(str(folder).strip().strip('"'))
            if not p.is_absolute() or re.search(r'[%"!^&|<>]', str(p)): raise DownloadError("give the whole path of a folder, without % \" ! ^ & | < >")
            try: p.mkdir(parents=True, exist_ok=True)
            except OSError as x: raise DownloadError(f"this folder cannot be used: {x.strerror}")
            write_paths({"B4A_MODELS": str(p)}, self.paths)
            self.folder = p

    def close(self):
        with self.lock:
            self.queue.clear()
            if self.proc: self.proc.terminate()


def main():
    d = Downloads()
    if len(sys.argv) < 2:
        a = d.about()
        print(f"models folder: {a['folder']} ({a['free'] / 1e9:.0f} GB free)")
        for r in a["models"]: print(f"  {r['id']:32}{'here' if r['state'] == 'there' else 'a file has to be made: see docs/FULL_README.md' if r['state'] == 'cannot' else 'to download in the browser, signed in: https://huggingface.co/' + r['sources'][0] if r['state'] == 'gated' else f'{(r["size"] - r["have"]) / 1e9:.1f} GB to fetch'}")
        return
    try:
        if sys.argv[1] == "--folder" and len(sys.argv) == 3:
            d.move(sys.argv[2])
            return print(f"models folder: {d.folder}")
        for m in sys.argv[1:]: d.start(m)
        while d.now or d.queue:
            r = next((r for r in d.about()["models"] if r["state"] == "running"), None)
            if r: print(f"\r{r['id']}: {r['have'] / 1e9:.2f} of {r['size'] / 1e9:.2f} GB, {r['rate'] / 1e6:.1f} MB/s {r['note']}".ljust(100), end="", flush=True)
            time.sleep(1)
    except DownloadError as x: sys.exit(str(x))
    except KeyboardInterrupt:
        d.close()
        sys.exit("\npaused: the same command goes on")
    print()
    if d.errors: sys.exit("\n".join(f"{m}: {e}" for m, e in d.errors.items()))
    print("done: the paths are in local-paths.bat")


if __name__ == "__main__": main()
