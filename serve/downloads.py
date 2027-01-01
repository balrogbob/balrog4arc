"""Model files from Hugging Face, for the chat page and the command line.

Only the files in downloads.json can be fetched, each in one exact version with its checksum, and only into the models folder. So whoever may use the page over the network
can start or pause a download, but cannot choose what is fetched or where it goes. When all files of a model are there, their paths go into local-paths.bat.
The person at the computer itself can also point to files they already have: use().

Usage: python serve/downloads.py                 lists the models, and what is missing
       python serve/downloads.py MODEL...        fetches their files (Ctrl+C pauses, the same command goes on)
       python serve/downloads.py --folder F      keeps models in this folder from now on"""
import json, os, pathlib, re, shutil, subprocess, sys, threading, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPARE = 5 << 30  # bytes to leave free on the drive
SMALL = 50_000_000  # files below this may differ a little from the list: settings and word lists
ENDINGS = (".gguf", ".safetensors", ".strata")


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
        self.keys = {r["id"]: {v[1:-1]: k for k, v in r.items() if isinstance(v, str) and re.fullmatch(r"%\w+%", v)} for r in listed.get("models", []) if isinstance(r, dict) and "id" in r}  # which setting of a model a variable fills
        self.elsewhere = lambda var: ""  # server.py: the path that the page's settings give for a variable
        self.names = read_paths(ROOT / "local-paths.example.bat")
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
        """The variable is set, here or on the page, and to something that exists."""
        if (p := self.elsewhere(var)) and os.path.exists(p): return True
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

    # Files that are on this computer already.
    def title(self, var):
        """What the file or folder is called, for the page and the window."""
        e = self.files.get(var)
        if e: return e.get("join") or (e["folder"] or e["to"] if "folder" in e else e["files"][0]["path"].rsplit("/", 1)[-1])
        return re.split(r"[\\/]", self.names.get(var, "").rstrip("\\/"))[-1] or var

    def whole(self, var):
        """Whether the variable names a folder."""
        return "folder" in self.files[var] if var in self.files else bool(self.names.get(var)) and not re.search(r"\.\w+$", self.names[var])

    def wrong(self, var, path):
        """Why this file or folder is not the one on the list, or None. By size: a checksum of 30 GB takes minutes."""
        p, e, name = pathlib.Path(path), self.files.get(var), self.title(var)
        if not p.is_absolute() or re.search(r'[%"!^&|<>]', str(p)): return "its path has one of the characters % \" ! ^ & | < >, which local-paths.bat cannot hold: move or rename it"
        if self.whole(var) != p.is_dir() or not p.exists(): return f"{p} is not a {'folder' if self.whole(var) else 'file'} that exists"
        if not e:
            if p.is_dir(): return None
            if p.suffix.lower() not in ENDINGS and p.suffix.lower() != pathlib.Path(self.names.get(var, "")).suffix.lower(): return f"{p.name} is not a model file ({', '.join(ENDINGS)})"
            return None if self.size(p) else f"{p.name} is empty"
        def differs(at, size, named):
            have = self.size(at)
            if have == size or size < SMALL and have: return None
            if not have: return f"{named} is missing in {at.parent}"
            a, b = (f"{have / 1e9:.2f} GB", f"{size / 1e9:.2f} GB")
            if a == b: a, b = f"{have:,} bytes", f"{size:,} bytes"
            return f"{at.name} has {a}, but {named} has {b}. It is another file, or its download is not finished"
        files = e["files"]
        if "join" in e: return differs(p, sum(f["size"] for f in files), name)
        if "folder" in e: beside, base = files, pathlib.PurePosixPath(e["folder"])
        else:
            if why := differs(p, files[0]["size"], name): return why
            beside, base = files[1:], pathlib.PurePosixPath(files[0]["path"]).parent
            if beside and p.name.lower() != name.lower(): return f"it comes in several files that find each other by name, so it has to be called {name}"
        for f in beside:
            rel = os.path.relpath(f["path"], str(base))
            if why := differs((p if p.is_dir() else p.parent) / rel, f["size"], pathlib.PurePosixPath(f["path"]).name): return why
        return None

    def near(self, var, path):
        """The same model's other file, if it lies near one that was chosen: in the same folder, or where LM Studio and our own downloads put it."""
        e = self.files.get(var)
        if not e: return None
        first, name, p = e["files"][0], self.title(var), pathlib.Path(path)
        ways = [name, e["to"], f"{e['to']}/{e.get('folder') or first['path']}", first["path"], first["repo"], f"{first['repo']}/{e.get('folder') or first['path']}"]
        for root in list(p.parents)[:3]:
            for w in ways:
                at = root / w
                if at.exists() and at != p and not self.wrong(var, at): return str(at)
        return None

    def use(self, model, var, path, place=None):
        """Takes a file or folder that is here already, and the model's other missing files if they lie near it. place(key, path) puts it into the page's settings, for models that have
        them there; it raises ValueError if the file is of another kind. Returns the variables that are set now."""
        with self.lock:
            if model not in self.needs or var not in self.needs[model]: raise DownloadError("this model has no such file")
            if model == self.now or model in self.queue: raise DownloadError("pause its download first")
            done = []
            def take(v, p):
                key = self.keys[model].get(v)
                if place and key: place(key, p)
                else:
                    write_paths({v: p}, self.paths)
                    os.environ[v] = p
                    self.fresh = True
                done.append(v)
            path = str(pathlib.Path(path))
            if not (place and self.keys[model].get(var)) and (why := self.wrong(var, path)): raise DownloadError(why)
            try: take(var, path)
            except ValueError as x: raise DownloadError(str(x))
            for v in dict.fromkeys(self.needs[model]):
                if v != var and not self.has(v) and (p := self.near(v, path)):
                    try: take(v, p)
                    except ValueError: pass  # not what it seemed
            self.errors.pop(model, None)
            return done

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
                rows.append({"id": m, "state": state, "size": size, "have": have, "sources": sources, "error": self.errors.get(m), "terms": next((self.files[v]["terms"] for v in wants if self.files.get(v, {}).get("terms")), None), "files": [] if state in ("there", "gated", "running", "waiting") else [{"var": v, "name": self.title(v), "size": sum(f["size"] for f in self.files[v]["files"]) if v in self.files else 0, "folder": self.whole(v)} for v in wants], **({"links": [{"name": f["path"].rsplit("/", 1)[-1], "size": f["size"], "url": f"https://huggingface.co/{f['repo']}/resolve/{f['version']}/{f['path']}?download=true"} for f in gated]} if gated else {}), **({"rate": self.rate, "note": self.note} if busy else {})})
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
