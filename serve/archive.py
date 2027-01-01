"""One store for archived conversations of every model. What several of them share is kept once.

A file is cut where its bytes say so (a rolling hash over the last 32 bytes), not at fixed places, so the same bytes are found again wherever they
stand in another file. Each piece, about 16 KB, is stored under its BLAKE2 hash, compressed with zstd if that makes it smaller. The idea of cutting
by content and storing each piece once is that of backup programs such as borg; no code of theirs is used.

In the folder: index.sqlite, and packs/N.pack, which hold the pieces back to back and grow up to a fixed size. Data goes to a pack first and into the
index after it is on the disk, so a crash in between leaves only bytes at a pack's end that nothing points to. The next save writes over them.
The packs hold what was said, as tokens and numbers: treat the folder as private."""
import array, contextlib, hashlib, json, os, pathlib, shutil, sqlite3, threading, time

import numpy as np
from compression import zstd

BITS, LEAST, MOST = 14, 4 << 10, 64 << 10  # a border every 16 KB on average, never under 4 or over 64
SPARE = 1 << 30                            # disk space that always stays free, as for saved conversations
PART = 64 << 20                            # a file is read in parts of this size
GEAR = np.random.Generator(np.random.PCG64(20261231)).integers(0, 1 << 32, 256, dtype=np.uint32)  # never change: old pieces would not be found again
GEAR_MARK = hashlib.blake2b(GEAR.tobytes(), digest_size=8).hexdigest()


class ArchiveError(Exception): pass


def borders(data, before=b""):
    """Where the bytes ask for a border: positions in data. before: the up to 31 bytes in front of it."""
    step, k = 1 << 15, len(before); b = np.frombuffer(before + bytes(data) if k else data, np.uint8); mask = np.uint32((1 << BITS) - 1 << 32 - BITS); out = []
    h, t = np.empty(step + 31, np.uint32), np.empty(step + 31, np.uint32)
    for a in range(k, len(b), step):
        s = max(0, a - 31); v = b[s:a + step]; n = len(v); x = h[:n]; np.take(GEAR, v, out=x)
        for w in (1, 2, 4, 8, 16):  # after these, x holds the hash of the last 32 bytes at every place
            if w < n: y = t[:n - w]; np.left_shift(x[:n - w], np.uint32(w), out=y); x[w:] += y
        np.bitwise_and(x, mask, out=x); out.append(np.flatnonzero(x[a - s:] == 0) + a + 1 - k)
    return np.concatenate(out) if out else np.empty(0, np.int64)


def pieces(f):
    """Cuts a file object into pieces, as bytes-like objects."""
    rest, last = b"", b""
    while True:
        new = f.read(PART); data = rest + new; base = len(rest); cut = (borders(new, last) + base).tolist() if new else []; view, at = memoryview(data), 0
        for c in cut:
            while c - at > MOST: yield view[at:at + MOST]; at += MOST
            if c - at >= LEAST: yield view[at:c]; at = c
        while len(data) - at > MOST: yield view[at:at + MOST]; at += MOST
        if not new:
            if at < len(data): yield view[at:]
            return
        rest, last = data[at:], (last + new)[-31:]


class Archive:
    def __init__(self, folder, pack_mib=512):
        self.dir, self.pack_size, self.lock = pathlib.Path(folder), max(1, int(pack_mib)) << 20, threading.RLock()
        (self.dir / "packs").mkdir(parents=True, exist_ok=True); self.db = d = sqlite3.connect(self.dir / "index.sqlite", check_same_thread=False, isolation_level=None)
        d.execute("PRAGMA journal_mode=WAL"); d.execute("PRAGMA synchronous=FULL")
        d.executescript("""CREATE TABLE IF NOT EXISTS about(name TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS packs(id INTEGER PRIMARY KEY, size INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS pieces(id INTEGER PRIMARY KEY, hash BLOB NOT NULL UNIQUE, pack INTEGER NOT NULL, at INTEGER NOT NULL, stored INTEGER NOT NULL, size INTEGER NOT NULL, uses INTEGER NOT NULL);
            CREATE INDEX IF NOT EXISTS by_pack ON pieces(pack, at);
            CREATE TABLE IF NOT EXISTS items(id INTEGER PRIMARY KEY, name TEXT NOT NULL, made REAL NOT NULL, size INTEGER NOT NULL, hash BLOB NOT NULL, list BLOB NOT NULL, about TEXT NOT NULL);""")
        d.execute("INSERT OR IGNORE INTO about VALUES('format', '1'), ('gear', ?)", (GEAR_MARK,))
        if dict(d.execute("SELECT name, value FROM about")).get("format") != "1": d.close(); raise ArchiveError("this archive was made by a newer version")
        self.look, self.looking = sqlite3.connect(self.dir / "index.sqlite", check_same_thread=False, isolation_level=None), threading.Lock()  # so that the list need not wait for a long save

    def close(self): self.look.close(); self.db.close()
    def _pack(self, n): return self.dir / "packs" / f"{n}.pack"

    @contextlib.contextmanager
    def _change(self):
        self.db.execute("BEGIN IMMEDIATE")
        try: yield
        except BaseException: self.db.execute("ROLLBACK"); raise
        self.db.execute("COMMIT")

    def _room(self, need):
        free = shutil.disk_usage(self.dir).free
        if free < need + SPARE: raise ArchiveError(f"not enough disk space for the archive: {need / 2**30:.1f} GiB may be needed and {free / 2**30:.1f} GiB is free, of which {SPARE >> 30} GiB stays free")

    class _Writer:
        """Appends pieces to the last pack, and to new ones when it is full."""
        def __init__(self, a, skip=()):
            self.a, self.f, self.touched = a, None, []; r = a.db.execute("SELECT id, size FROM packs ORDER BY id DESC LIMIT 1").fetchone()
            self.id, self.size = r if r and r[0] not in skip else ((r[0] if r else 0) + 1, 0)
        def put(self, data):
            if self.size and self.size + len(data) > self.a.pack_size: self.flush(); self.id, self.size = self.id + 1, 0
            if not self.f: p = self.a._pack(self.id); self.f = open(p, "r+b" if p.exists() and self.size else "wb"); self.f.seek(self.size); self.f.truncate()
            self.f.write(data); at = self.size; self.size += len(data); return self.id, at
        def flush(self):
            if self.f: self.f.flush(); os.fsync(self.f.fileno()); self.f.close(); self.f = None; self.a.db.execute("INSERT INTO packs VALUES(?, ?) ON CONFLICT(id) DO UPDATE SET size = excluded.size", (self.id, self.size))

    def add(self, path, name, about=None, progress=None):
        """Archives a file and returns its entry. The file itself stays."""
        with self.lock:
            size = os.path.getsize(path); self._room(size); ids, whole, done, added = array.array("Q"), hashlib.blake2b(digest_size=32), 0, 0; find = "SELECT id FROM pieces WHERE hash = ?"
            with open(path, "rb") as f, self._change():
                w = self._Writer(self)
                try:
                    for p in pieces(f):
                        whole.update(p); h = hashlib.blake2b(p, digest_size=20).digest(); r = self.db.execute(find, (h,)).fetchone()
                        if r: self.db.execute("UPDATE pieces SET uses = uses + 1 WHERE id = ?", r); ids.append(r[0])
                        else:
                            z = zstd.compress(p, 3); z = z if len(z) < len(p) else bytes(p); pack, at = w.put(z); added += len(z)
                            ids.append(self.db.execute("INSERT INTO pieces(hash, pack, at, stored, size, uses) VALUES(?, ?, ?, ?, ?, 1)", (h, pack, at, len(z), len(p))).lastrowid)
                        done += len(p)
                        if progress and len(ids) % 512 == 0: progress(done, size)
                    if done != size: raise ArchiveError("the file changed while it was read")
                    w.flush()
                finally:
                    if w.f: w.f.close()
                n = self.db.execute("INSERT INTO items(name, made, size, hash, list, about) VALUES(?, ?, ?, ?, ?, ?)", (name, time.time(), size, whole.digest(), ids.tobytes(), json.dumps(about or {}, ensure_ascii=False))).lastrowid
            return self.get(n) | {"added": added}

    def _entry(self, r): return {"id": r[0], "name": r[1], "made": r[2], "size": r[3], "about": json.loads(r[4])}
    def get(self, n):
        r = self.db.execute("SELECT id, name, made, size, about FROM items WHERE id = ?", (n,)).fetchone()
        if not r: raise ArchiveError("this is not in the archive")
        return self._entry(r)
    def items(self):
        with self.looking: return [self._entry(r) for r in self.look.execute("SELECT id, name, made, size, about FROM items ORDER BY made DESC")]
    def _list(self, n):
        r = self.db.execute("SELECT list, hash, size FROM items WHERE id = ?", (n,)).fetchone()
        if not r: raise ArchiveError("this is not in the archive")
        a = array.array("Q"); a.frombytes(r[0]); return a, r[1], r[2]

    def _read(self, n, write, progress=None):
        ids, want, size = self._list(n); whole, done, files = hashlib.blake2b(digest_size=32), 0, {}
        try:
            for i in ids:
                h, pack, at, stored, raw = self.db.execute("SELECT hash, pack, at, stored, size FROM pieces WHERE id = ?", (i,)).fetchone()
                if pack not in files: files[pack] = open(self._pack(pack), "rb")
                f = files[pack]; f.seek(at); b = f.read(stored)
                try: b = zstd.decompress(b) if stored < raw else b
                except zstd.ZstdError: b = b""
                if hashlib.blake2b(b, digest_size=20).digest() != h: raise ArchiveError(f"a piece in {pack}.pack is damaged")
                whole.update(b); write(b); done += len(b)
                if progress and (done >> 23) != (done - len(b) >> 23): progress(done, size)
        except FileNotFoundError as e: raise ArchiveError(f"{os.path.basename(e.filename)} is missing from the archive") from None
        finally:
            for f in files.values(): f.close()
        if done != size or whole.digest() != want: raise ArchiveError("the archived file does not match its checksum")

    def check(self, n, progress=None):
        """Reads an entry back and compares every piece, and the whole, with its hash."""
        with self.lock: self._read(n, lambda b: None, progress)

    def restore(self, n, path, progress=None):
        """Writes an entry to a new file, which has its name only once it is complete and right."""
        with self.lock:
            path = pathlib.Path(path); part = path.with_name(path.name + ".unarchived")
            if path.exists(): raise ArchiveError("a file with this name is already there")
            self._room(self.get(n)["size"])
            try:
                with open(part, "wb") as f: self._read(n, f.write, progress); f.flush(); os.fsync(f.fileno())
                os.rename(part, path)
            except BaseException: part.unlink(missing_ok=True); raise

    def remove(self, n):
        """Takes an entry out. Pieces that no other entry uses go too, and packs that are mostly unused are written again."""
        with self.lock:
            ids, *_ = self._list(n)
            with self._change():
                self.db.executemany("UPDATE pieces SET uses = uses - 1 WHERE id = ?", ((i,) for i in ids)); self.db.execute("DELETE FROM pieces WHERE uses <= 0"); self.db.execute("DELETE FROM items WHERE id = ?", (n,))
            self.tidy()

    def tidy(self, share=0.5):
        """Writes packs again of which more than this share is unused. A pack goes only after its pieces lie safely in another."""
        with self.lock:
            used = dict(self.db.execute("SELECT pack, SUM(stored) FROM pieces GROUP BY pack")); old = [(p, s) for p, s in self.db.execute("SELECT id, size FROM packs") if s - used.get(p, 0) > s * share]
            for p, _ in old:
                live = self.db.execute("SELECT id, at, stored FROM pieces WHERE pack = ? ORDER BY at", (p,)).fetchall()
                if live:
                    need = sum(x[2] for x in live)
                    if shutil.disk_usage(self.dir).free < need + SPARE: continue
                with self._change():
                    if live:
                        w = self._Writer(self, skip={q for q, _ in old})
                        try:
                            with open(self._pack(p), "rb") as f:
                                for i, at, n in live: f.seek(at); self.db.execute("UPDATE pieces SET pack = ?, at = ? WHERE id = ?", (*w.put(f.read(n)), i))
                            w.flush()
                        finally:
                            if w.f: w.f.close()
                    self.db.execute("DELETE FROM packs WHERE id = ?", (p,))
                self._pack(p).unlink(missing_ok=True)
            known = {f"{p}.pack" for p, in self.db.execute("SELECT id FROM packs")}
            for f in (self.dir / "packs").glob("*.pack"):
                if f.name not in known and f.stem.isdigit(): f.unlink(missing_ok=True)

    def totals(self):
        with self.looking:
            n, size = self.look.execute("SELECT COUNT(*), COALESCE(SUM(size), 0) FROM items").fetchone(); stored, = self.look.execute("SELECT COALESCE(SUM(size), 0) FROM packs").fetchone()
            return {"items": n, "size": size, "stored": stored + sum(f.stat().st_size for f in self.dir.glob("index.sqlite*"))}


class ChatArchive:
    """Archived chats: each is a group of entries, the chat itself and, if there are any, its pictures and songs and the model's saved context.
    The chat is entered last, so a group without one was never finished and is cleared away."""
    def __init__(self, folder, chats, keep_dir, pack_mib=512):
        self.folder, self.chats, self.keep, self.pack_mib = pathlib.Path(folder), chats, pathlib.Path(keep_dir), pack_mib
        self.store, self.lock, self.work = None, threading.Lock(), None

    def open(self):
        with self.lock:
            if not self.store:
                self.store = Archive(self.folder, self.pack_mib); items = self.store.items(); whole = {i["about"].get("group") for i in items if i["about"].get("part") == "chat"}
                for i in items:
                    if i["about"].get("group") not in whole: self.store.remove(i["id"])
            return self.store

    def group(self, g):
        found = [i for i in self.open().items() if i["about"].get("group") == g]
        if not found: raise ArchiveError("this chat is not in the archive")
        return found

    def list(self):
        if not self.store and not (self.folder / "index.sqlite").is_file(): return {"chats": [], "size": 0, "stored": 0, "work": self.work}
        groups = {}
        for i in self.open().items(): groups.setdefault(i["about"].get("group"), []).append(i)
        rows = []
        for g, parts in groups.items():
            head = next((p for p in parts if p["about"]["part"] == "chat"), None)
            if head: rows.append({"id": g, "title": head["name"], "at": head["made"], "size": sum(p["size"] for p in parts)} | {k: head["about"].get(k) for k in ("model", "kept", "messages")})
        t = self.store.totals(); return {"chats": sorted(rows, key=lambda r: -r["at"]), "size": t["size"], "stored": t["stored"], "work": self.work}

    def start(self, what, job):
        """Runs job(step) beside the requests, one at a time. step(text, done, size) says how far it is."""
        with self.lock:
            if self.work and not self.work["over"]: raise ArchiveError("the archive is still busy with another chat")
            self.work = w = {"what": what, "step": "starting", "done": 0, "size": 0, "over": False, "error": None, "result": None}
        def run():
            try: w["result"] = job(lambda text, done=0, size=0: w.update(step=text, done=done, size=size))
            except Exception as x: w["error"] = str(x) or type(x).__name__
            finally: w["over"] = True
        threading.Thread(target=run, daemon=True).start(); return w

    def add(self, name, rev, hand_over, step):
        """Archives a chat and takes it out of the list. hand_over(): (a file with the model's context or None, is it ours to delete, tokens, model)."""
        store, chat = self.open(), self.chats.get(name)
        if rev != chat["rev"]: raise ArchiveError("this chat was changed meanwhile")
        step("finding the context"); path, ours, kept, model = hand_over(); group, made, tmp = name + "-" + format(time.time_ns(), "x"), [], None
        try:
            def put(p, title, part, **more):
                step("storing " + part, 0, 1); i = store.add(p, title, {"group": group, "part": part} | more, lambda d, s: step("storing " + part, d, s)); made.append(i["id"]); store.check(i["id"], lambda d, s: step("checking " + part, d, s)); return i["added"]
            added = put(path, "context", "context") if path else 0
            for n in self.chats.media_names(chat["msgs"]): added += put(self.chats.find(n), n, "media", file=self.chats.find(n).name)
            tmp = self.folder / (group + ".tmp"); tmp.write_bytes(json.dumps({"title": chat["title"], "at": chat["at"], "msgs": chat["msgs"]}, ensure_ascii=True).encode())
            added += put(tmp, chat["title"], "chat", chat=name, model=model if path else None, kept=kept if path else 0, messages=len(chat["msgs"]))
            self.chats.delete(name, rev)
        except BaseException:
            for i in made: store.remove(i)
            raise
        finally:
            if tmp: tmp.unlink(missing_ok=True)
            if path and ours: pathlib.Path(path).unlink(missing_ok=True)
        return {"id": group, "added": added, "kept": kept if path else 0}

    def restore(self, g, step):
        """Brings a chat back into the list, and its context to the saved ones, where the model finds it. Then it leaves the archive."""
        store, parts = self.open(), self.group(g); head = next(p for p in parts if p["about"]["part"] == "chat"); name, back = head["about"]["chat"], []
        if self.chats.path(name).exists(): raise ArchiveError("a chat with this number is already in the list")
        try:
            for p in sorted(parts, key=lambda p: ("context", "media", "chat").index(p["about"]["part"])):
                part = p["about"]["part"]; tell = lambda d, s: step("bringing back " + part, d, s)
                if part == "context":
                    to = self.keep / f"{int(time.time() * 1000)}-9.b4ak"; store.restore(p["id"], to, tell); back.append(to)
                elif part == "media":
                    to = self.chats.media / pathlib.PurePath(p["about"]["file"]).name; to.parent.mkdir(parents=True, exist_ok=True)
                    if not to.exists(): store.restore(p["id"], to, tell); back.append(to)
                else:
                    to = self.folder / (g + ".tmp"); to.unlink(missing_ok=True); store.restore(p["id"], to, tell)
                    try: c = json.loads(to.read_bytes())
                    finally: to.unlink(missing_ok=True)
                    self.chats.put(name, {"title": c["title"], "msgs": c["msgs"], "rev": None, "at": c["at"]})
        except BaseException:
            for f in back: f.unlink(missing_ok=True)
            raise
        step("tidying up"); self.delete(g); return {"chat": name}

    def delete(self, g):
        parts = self.group(g)
        for p in sorted(parts, key=lambda p: p["about"]["part"] != "chat"): self.open().remove(p["id"])
