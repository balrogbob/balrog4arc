"""The chats of the chat page as files: one JSON file per chat, and the pictures and songs made in them beside it, in the folder media.

Several browsers can use the same chats. A browser says which version of a chat it changed (rev), so nobody writes over what another one added.
"""
import json, os, pathlib, re, shutil, threading, time

CHAT, MEDIA = re.compile(r"[a-z0-9][a-z0-9-]{5,39}"), re.compile(r"[a-z0-9]{6,12}-[a-z0-9]{4,12}(\.seen)?")  # too long for Windows' special names, such as con
KINDS = {"png": "image/png", "jpg": "image/jpeg", "mp3": "audio/mpeg", "wav": "audio/wav"}
SPARE = 1 << 30  # the drive keeps this much free


class ChatError(Exception):
    def __init__(self, status, message, code=None):
        super().__init__(message)
        self.status, self.code = status, code


def kind_of(data):
    """The file's ending by its first bytes: nothing but pictures and sound is taken."""
    if data[:8] == b"\x89PNG\r\n\x1a\n": return "png"
    if data[:3] == b"\xff\xd8\xff": return "jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE": return "wav"
    if data[:3] == b"ID3" or len(data) > 1 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0: return "mp3"


def media_of(msgs):
    """The pictures and songs that a chat shows or gave back to the model."""
    out = set()
    for m in msgs:
        got = [m.get("picture"), m.get("song")]
        for k in m.get("calls") or []:
            if isinstance(k, dict): got += [v.get("id") for v in (k.get("picture"), k.get("song"), *(k["takes"] if isinstance(k.get("takes"), list) else ())) if isinstance(v, dict)]
        out |= {x for x in got if isinstance(x, str) and MEDIA.fullmatch(x)}
    return out


def agent_of(a):
    """Of a chat that is an agent's: whose, its name and model. None if it is not, or not in order."""
    if not isinstance(a, dict) or not all(isinstance(a.get(k), str) and len(a[k]) <= 200 for k in ("of", "name", "model")) or not CHAT.fullmatch(a["of"]): return None
    return {k: a[k] for k in ("of", "name", "model")} | ({"by": a["by"][:200]} if isinstance(a.get("by"), str) else {}) | {"n": a["n"] if isinstance(a.get("n"), int) else 0, "told": a.get("told") is not False} | ({"swarm": a["swarm"][:30], "seen": a["seen"] if isinstance(a.get("seen"), int) else 0} if isinstance(a.get("swarm"), str) else {}) | ({"posts": [{k: p[k] for k in ("from", "text", "at") if k in p} for p in a["posts"][-400:] if isinstance(p, dict) and isinstance(p.get("text"), str) and len(p["text"]) <= 8000]} if isinstance(a.get("posts"), list) else {}) | ({"leadSeen": a["leadSeen"]} if isinstance(a.get("leadSeen"), int) else {}) | ({"state": a["state"][:60]} if isinstance(a.get("state"), str) else {})


class Chats:
    def __init__(self, folder):
        self.folder, self.media, self.lock, self.seen = pathlib.Path(folder), pathlib.Path(folder) / "media", threading.RLock(), {}
        self.token = self.next()

    def next(self): return format(time.time_ns(), "x")  # changes with every change, so that open pages notice it

    def path(self, name):
        if not isinstance(name, str) or not CHAT.fullmatch(name): raise ChatError(400, "this is not the number of a chat")
        return self.folder / (name + ".json")

    def write(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(path.parent).free < len(data) + SPARE: raise ChatError(507, "the drive with the chats is nearly full")
        new = path.with_name(path.name + ".new")
        with open(new, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try: old = path.stat().st_mtime_ns  # the version is the file's time, and Windows' clock may stand still for 16 ms: two saves must never look the same
        except FileNotFoundError: old = 0
        if (st := new.stat()).st_mtime_ns <= old: os.utime(new, ns=(st.st_atime_ns, old + 1_000_000))
        os.replace(new, path)

    def read(self, path):
        """A chat and its version, or None. The version is the file's time, so changes made by hand count too."""
        try:
            rev = str(path.stat().st_mtime_ns)
            c = json.loads(path.read_text("utf8"))
        except FileNotFoundError: return None
        except ValueError: raise ChatError(500, f"the file of this chat is damaged: {path.name}", "chat_damaged")
        if not isinstance(c, dict) or not isinstance(c.get("msgs"), list) or not all(isinstance(m, dict) for m in c["msgs"]): raise ChatError(500, f"the file of this chat is damaged: {path.name}", "chat_damaged")
        return {"id": path.stem, "title": str(c.get("title") or "Chat"), "at": c["at"] if isinstance(c.get("at"), (int, float)) else int(rev) // 1_000_000, "rev": rev, "msgs": c["msgs"]} | ({"agent": a} if (a := agent_of(c.get("agent"))) else {})

    def find(self, name):
        """The file of a picture or song, or None."""
        return next((p for k in KINDS if (p := self.media / f"{name}.{k}").is_file()), None)

    def list(self):
        """All chats without their messages, the newest first."""
        out, there = [], {}
        with self.lock:
            for p in self.folder.glob("*.json") if self.folder.is_dir() else ():
                if not CHAT.fullmatch(p.stem): continue
                try:
                    st = p.stat()
                    key = st.st_mtime_ns, st.st_size
                    row = self.seen.get(p.stem)
                    if not row or row[0] != key:
                        c = self.read(p)
                        if not c: continue
                        last = c["msgs"][-1] if c["msgs"] else {}
                        row = key, {k: c[k] for k in ("id", "title", "at", "rev", "agent") if k in c} | {"open": last.get("by") if last.get("rid") else None}, media_of(c["msgs"])
                except ChatError: row = key, None, set()  # it stays where it is, for its owner to look at
                except OSError: continue
                there[p.stem] = row
            self.seen = there
            names = {x.name.rsplit(".", 1)[0] for x in self.media.iterdir()} if self.media.is_dir() else set()
            for _, about, media in there.values():
                if about: out.append(about | {"media": sorted(media), "missing": sorted(media - names)})
        return {"token": self.token, "damaged": sum(not r[1] for r in there.values()), "chats": sorted(out, key=lambda c: -c["at"])}

    def get(self, name):
        with self.lock: c = self.read(self.path(name))
        if not c: raise ChatError(404, "this chat is no longer here", "chat_gone")
        return c

    def put(self, name, b):
        """Saves a chat. rev is the version that was changed, or null for a new chat."""
        path, title, msgs, rev, at = self.path(name), b.get("title"), b.get("msgs"), b.get("rev"), b.get("at")
        if not isinstance(title, str) or not isinstance(msgs, list) or not all(isinstance(m, dict) for m in msgs): raise ChatError(400, "a chat needs a title and its msgs")
        if rev is not None and not isinstance(rev, str): raise ChatError(400, "rev must be the version that was changed, or null")
        agent = agent_of(b.get("agent"))
        now = int(time.time() * 1000)
        at = int(at) if isinstance(at, (int, float)) and not isinstance(at, bool) and 0 < at < now + 60_000 else now
        with self.lock:
            old = self.read(path)
            if old and old["rev"] != rev and (old["title"], old["msgs"], old.get("agent")) != (title[:200], msgs, agent): raise ChatError(409, "this chat was changed in another browser", "chat_changed")
            if not old and rev is not None: raise ChatError(409, "this chat was deleted in another browser", "chat_gone")
            if not old or (old["title"], old["msgs"], old.get("agent")) != (title[:200], msgs, agent):
                try: data = json.dumps({"title": title[:200], "at": at, **({"agent": agent} if agent else {}), "msgs": msgs}, ensure_ascii=False, indent=1).encode("utf8")
                except UnicodeEncodeError: data = json.dumps({"title": title[:200], "at": at, **({"agent": agent} if agent else {}), "msgs": msgs}, indent=1).encode("ascii")  # half of a character pair
                self.write(path, data)
                self.token = self.next()
                if old: self.drop(media_of(old["msgs"]) - media_of(msgs))
            media = media_of(msgs)
            return {"id": name, "rev": str(path.stat().st_mtime_ns), "missing": sorted(x for x in media if not self.find(x))}

    def media_names(self, msgs):
        """The files that a chat shows, as far as they are there."""
        return sorted(n for x in media_of(msgs) for n in (x, x + ".seen") if self.find(n))

    def delete(self, name, rev=None):
        """rev: only if it is still this version."""
        path = self.path(name)
        with self.lock:
            try: old = self.read(path)
            except ChatError: old = {"msgs": []}
            if rev is not None and (not old or old.get("rev") != rev): raise ChatError(409, "this chat was changed meanwhile", "chat_changed")
            path.unlink(missing_ok=True)
            self.token = self.next()
            if old: self.drop(media_of(old["msgs"]))

    def drop(self, media):
        """Deletes the files that no chat shows any more. With a damaged chat nobody knows, so they stay."""
        if not media or self.list()["damaged"]: return
        for x in media - set().union(*(r[2] for r in self.seen.values())):
            for name in (x, x + ".seen"):
                if p := self.find(name): p.unlink(missing_ok=True)

    def put_media(self, name, data):
        if not MEDIA.fullmatch(name): raise ChatError(400, "this is not the number of a picture or song")
        kind = kind_of(data)
        if not kind: raise ChatError(415, "only PNG, JPEG, MP3 and WAV files are kept")
        with self.lock:
            self.list()
            if not any(name.removesuffix(".seen") in r[2] for r in self.seen.values()): raise ChatError(404, "no chat has this picture or song")
            if not self.find(name): self.write(self.media / f"{name}.{kind}", data)

    def get_media(self, name):
        p = self.find(name) if MEDIA.fullmatch(name) else None
        try: return p.read_bytes(), KINDS[p.suffix[1:]]
        except (AttributeError, OSError): raise ChatError(404, "this picture or song is not here")
