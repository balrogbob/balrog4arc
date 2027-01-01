"""Checks the archive of conversations: sharing, damage, crashes, deleting. No GPU and no server needed."""
import io, os, pathlib, shutil, sys, tempfile
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); import archive
from archive import Archive, ArchiveError

tmp = pathlib.Path(tempfile.mkdtemp(prefix="b4a-archive-")); rng = np.random.default_rng(5); n_ok = 0
def check(what, ok):
    global n_ok
    if not ok: print("WRONG:", what); sys.exit(1)
    n_ok += 1
def raises(f, *a):
    try: f(*a)
    except ArchiveError as e: return str(e)
def file(name, data): p = tmp / name; p.write_bytes(data); return p
def noise(n): return rng.integers(0, 256, n, dtype=np.uint8).tobytes()
def packs(a): return sorted(int(p.stem) for p in (a.dir / "packs").glob("*.pack"))
try:
    # cutting: nothing lost, sizes kept, the same borders whatever the size of the parts read
    d = noise(3 << 20) + bytes(300000) + noise(70000); whole = [bytes(p) for p in archive.pieces(io.BytesIO(d))]; check("pieces join to the file", b"".join(whole) == d)
    check("sizes", all(archive.LEAST <= len(p) <= archive.MOST for p in whole[:-1])); old = archive.PART
    for s in (1000, 65536, 100001): archive.PART = s; check(f"parts of {s}", [bytes(p) for p in archive.pieces(io.BytesIO(d))] == whole)
    archive.PART = old; check("empty and tiny", [bytes(p) for p in archive.pieces(io.BytesIO(b""))] == [] and [bytes(p) for p in archive.pieces(io.BytesIO(b"abc"))] == [b"abc"])

    a = Archive(tmp / "a", pack_mib=2); start = noise(4 << 20); one, two = start + noise(1 << 20), noise(12345) + start + noise(1 << 20)
    f1, f2 = file("one", one), file("two", two); x = a.add(f1, "one", {"model": "m"}); y = a.add(f2, "two")
    check("a shared start is stored once, also at another place", x["added"] == 5 << 20 and y["added"] < 1.2 * (1 << 20)); check("about", a.items()[1]["about"] == {"model": "m"} and a.items()[0]["name"] == "two")
    check("packs have a fixed size", len(packs(a)) >= 3 and all(p.stat().st_size <= 2 << 20 for p in (a.dir / "packs").iterdir()))
    a.check(x["id"]); a.restore(y["id"], tmp / "back"); check("comes back as it was", (tmp / "back").read_bytes() == two); check("never over a file", "already" in (raises(a.restore, y["id"], tmp / "back") or ""))
    e = a.add(file("empty", b""), "empty"); a.restore(e["id"], tmp / "e2"); check("empty file", (tmp / "e2").read_bytes() == b"")
    t = a.add(file("zeros", bytes(3 << 20)), "zeros"); check("zeros shrink", t["added"] < 20000); a.restore(t["id"], tmp / "z2"); check("zeros back", (tmp / "z2").read_bytes() == bytes(3 << 20))

    # a save that fails halfway leaves everything as it was, and the next one works
    before = a.totals(); real = archive.zstd.compress; count = [0]
    def breaks(*k):
        count[0] += 1
        if count[0] > 100: raise OSError("disk full")
        return real(*k)
    archive.zstd = type("Z", (), {"compress": staticmethod(breaks), "decompress": staticmethod(archive.zstd.decompress), "ZstdError": archive.zstd.ZstdError}); three = noise(5 << 20); f3 = file("three", three)
    try: a.add(f3, "three"); check("the failure shows", False)
    except OSError: pass
    archive.zstd.compress = staticmethod(real); check("nothing entered", a.totals()["items"] == before["items"]); a.check(x["id"]); a.check(y["id"])
    a.close(); a = Archive(tmp / "a", pack_mib=2); z = a.add(f3, "three"); [a.check(i["id"]) for i in a.items()]; check("five entries after a restart", len(a.items()) == 5)

    # deleting: shared pieces stay for the others, unused space comes back
    stored = a.totals()["stored"]; a.remove(x["id"]); a.check(y["id"]); a.check(z["id"]); a.remove(z["id"]); a.check(y["id"]); a.check(t["id"]); check("space comes back", a.totals()["stored"] < stored - (5 << 20))
    a.restore(y["id"], tmp / "back2"); check("still right", (tmp / "back2").read_bytes() == two); check("gone", raises(a.get, x["id"]))
    for i in a.items(): a.remove(i["id"])
    check("all gone", packs(a) == [] and a.db.execute("SELECT COUNT(*) FROM pieces").fetchone() == (0,)); x = a.add(f1, "one"); a.check(x["id"])

    # damage is noticed, and no half file is left
    p = a._pack(packs(a)[1]); b = bytearray(p.read_bytes()); b[len(b) // 2] ^= 1; p.write_bytes(b); check("a flipped bit", "damaged" in (raises(a.check, x["id"]) or "")); check("no file from damage", raises(a.restore, x["id"], tmp / "bad") and not (tmp / "bad").exists() and not list(tmp.glob("*.unarchived")))
    p.unlink(); check("a missing pack", "missing" in (raises(a.check, x["id"]) or ""))
    archive.SPARE = 1 << 60; check("keeps disk space free", "disk space" in (raises(a.add, f2, "two") or "")); a.close(); archive.SPARE = 1 << 30

    # whole chats: the chat, its picture and the context go in together, leave the list, and come back
    import chats, time
    c = chats.Chats(tmp / "chats"); keep = tmp / "keep"; keep.mkdir(); g = archive.ChatArchive(tmp / "b", c, keep); png = b"\x89PNG\r\n\x1a\n" + noise(5000); pic = "abcdef12-ab12"
    msgs = [{"role": "user", "content": "Gr\u00fc\u00dfe \U0001f98a"}, {"role": "assistant", "content": "x", "picture": pic}]; v = c.put("chat0001", {"title": "A fox", "msgs": msgs, "rev": None}); c.put_media(pic, png); ctx = file("ctx.toarchive", noise(3 << 20))
    def wait(w):
        end = time.time() + 30
        while not w["over"] and time.time() < end: time.sleep(0.01)
        return w
    add = lambda rev, hand: wait(g.start("add", lambda step: g.add("chat0001", rev, hand, step)))
    check("an old version is refused", "changed" in add("1", lambda: (None, False, 0, None))["error"]); check("nothing archived by it", g.list()["chats"] == [] and c.get("chat0001")["msgs"] == msgs)
    def no(): raise RuntimeError("no engine")
    check("a failure keeps the chat", add(v["rev"], no)["error"] == "no engine" and c.get("chat0001")["msgs"] == msgs)
    r = add(v["rev"], lambda: (str(ctx), True, 900, "m")); check("archived", r["error"] is None and not ctx.exists() and c.list()["chats"] == [] and not c.find(pic)); rows = g.list()["chats"]; check("in the archive", len(rows) == 1 and rows[0]["title"] == "A fox" and rows[0]["kept"] == 900 and rows[0]["messages"] == 2)
    w = wait(g.start("restore", lambda step: g.restore(rows[0]["id"], step))); check("back", w["error"] is None and c.get("chat0001")["msgs"] == msgs and c.get("chat0001")["title"] == "A fox" and c.find(pic).read_bytes() == png and len(list(keep.glob("*.b4ak"))) == 1); check("the archive is empty", g.list()["chats"] == [] and g.list()["stored"] < 1 << 20)
    v = c.get("chat0001"); r = add(v["rev"], lambda: (None, False, 0, None)); n = r["result"]["id"]; c.put("chat0001", {"title": "other", "msgs": [], "rev": None}); check("never over another chat", "already" in wait(g.start("restore", lambda step: g.restore(n, step)))["error"] and c.get("chat0001")["title"] == "other"); g.delete(n); check("deleted", g.list()["chats"] == [])
    g.store.add(f2, "left over", {"group": "x", "part": "context"}); g.store.close(); g.store = None; check("an unfinished group is cleared", g.list()["chats"] == [] and g.store.items() == [])
    g.store.close(); print(f"all {n_ok} checks pass")
finally: shutil.rmtree(tmp, ignore_errors=True)
