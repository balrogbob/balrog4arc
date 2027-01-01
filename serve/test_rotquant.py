"""Tests RotQuant's tables and settings without a model:  python -X utf8 serve/test_rotquant.py"""
import os, pathlib, subprocess, sys, tempfile, threading, time, types
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import options as O, rotquant as R
family, R.family = R.family, lambda h: ("qwen35moe", 40, 2)  # the engines of these tests are small scripts

bad = 0
def check(what, ok):
    global bad; bad += not ok; print("ok   " if ok else "WRONG", what, flush=True)

# A conversation in the engine's layout whose attending layers all hang on the same 24 numbers a token, and what is lost of it
FAKE = '''
import sys, time, numpy as np
a = sys.argv; out = a[a.index("--save-session") + 1]; assert a[a.index("--kv") + 1] == "int8" and len(open(a[a.index("--file") + 1], encoding="utf8").read()) > 50000
if "slow" in a[0]: time.sleep(60)
if "broken" in a[0]: print("ERROR: no card"); sys.exit(1)
N = 700; r = np.random.default_rng(5); base = r.normal(size=(N, 24)); head = np.zeros(112 + 4 * 2048 * 4, "u1"); head[48:52] = np.frombuffer(np.int32(N).tobytes(), "u1")
with open(out, "wb") as f:
    f.write(head.tobytes())
    for l in range(40):
        if (l + 1) % 4: f.write(bytes(4096)); continue
        for k in range(2):
            x = (base @ r.normal(size=(24, 512)) + .05 * r.normal(size=(N, 512))).reshape(N, 8, 64); m = (np.abs(x).max(-1) / 127).astype("<f2"); f.write(np.clip(np.rint(x / m[..., None].astype("f4")), -127, 127).astype("i1").tobytes()); f.write(m.tobytes())
'''
with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d); R.ROOT, root = d, R.ROOT; (d / "docs").mkdir(); (d / "serve").mkdir()
    for p in ("serve/rotquant_sample.txt", "docs/MODULE_GUIDE.md", "serve/web/app.js"): (d / p).parent.mkdir(parents=True, exist_ok=True); (d / p).write_bytes((root / p).read_bytes())
    said, seen = [], []; model = d / "fake.py"; model.write_text(FAKE, "utf8"); out = R.prepare(sys.executable, str(model), dict(os.environ), said.append, seen.append)
    check("the table is learned", out == R.table(str(model)) and out.exists() and len(said) == len(seen) == 2); check("nothing else is left", sorted(p.name for p in out.parent.iterdir()) == [out.name])
    f = open(out, "rb"); check("its head", f.read(4) == b"RQT1" and list(np.frombuffer(f.read(16), "<i4")) == [10, 2, 256, 64]); sizes = []
    for _ in range(2): n = int(np.frombuffer(f.read(4), "<i4")[0]); dev = np.frombuffer(f.read(4 * n), "<f4"); mean = np.frombuffer(f.read(4 * 5120), "<f4"); P = np.frombuffer(f.read(2 * 5120 * n), "<f2").reshape(5120, n).astype("f4"); sizes.append((n, dev, P))
    check("its length", not f.read(1)); f.close(); check("the rotations keep lengths", all(np.abs(P.T @ P - np.eye(n)).max() < 5e-3 for n, _, P in sizes)); v = np.sort(sizes[1][1])[::-1]; check("what the layers share is found", (v[:24] ** 2).sum() > .95 * (v ** 2).sum())
    w = R.widths(sizes[1][1] ** 2, 2560); check("bits go to the strong ones", w.max() <= 8 and abs(int(w.sum()) - 2560) < 300 and w[sizes[1][1].argmax()] == w.max())
    broken = d / "broken.py"; broken.write_text(FAKE, "utf8")
    try: R.prepare(sys.executable, str(broken), dict(os.environ), said.append, seen.append); check("an engine that fails is told", False)
    except RuntimeError as x: check("an engine that fails is told", "no card" in str(x) and not R.table(str(broken)).exists())

    # The server: learns before the first start, can be stopped meanwhile
    import server as S
    slow = d / "slow.py"; slow.write_text(FAKE, "utf8"); e = types.SimpleNamespace(lock=threading.RLock(), state="loading", error="", log=[], name="x", prep=True, proc=None, args=types.SimpleNamespace(model=str(slow)), held=False, launched=[]); e.launch = e.launched.append; real, S.rotquant.prepare = R.prepare, lambda engine, *a: real(sys.executable, *a)
    t = threading.Thread(target=S.Engine.learn_table, args=(e, dict(os.environ))); t.start()
    while e.prep is True: time.sleep(.02)
    a = time.time(); S.Engine.stop(e, True); t.join(10); check("unloading while it learns", time.time() - a < 8 and e.state == "stopped" and not e.launched and e.held)
    e.state, e.prep, e.args.model = "loading", True, str(broken); S.Engine.learn_table(e, dict(os.environ)); check("a failure is shown", e.state == "failed" and "no card" in e.error and not e.launched)
    S.rotquant.prepare = lambda *a: None; e.state, e.prep = "loading", True; S.Engine.learn_table(e, {}); check("then the model is loaded", e.state == "loading" and len(e.launched) == 1 and e.prep is None)
    R.ROOT, S.rotquant.prepare = root, real

R.family = family; about = lambda a, layers, heads, draft=0: {"general.architecture": a, a + ".block_count": layers, a + ".attention.head_count_kv": heads, a + ".nextn_predict_layers": draft}
check("a 35B and a 27B have it, with a drafting layer too", [R.family(about(*x)) for x in (("qwen35moe", 40, 2), ("qwen35moe", 41, 2, 1), ("qwen35", 64, 4), ("qwen35", 65, 4, 1))] == [("qwen35moe", 40, 2)] * 2 + [("qwen35", 64, 4)] * 2)
check("others do not", not any(R.family(h) for h in (about("qwen35", 68, 4), about("qwen35", 32, 4), about("lfm3", 24, 8), {})))
check("the Coders and Inkling have it", [R.family(about(*x)) for x in (("qwen3next", 48, 2), ("qwen4exp", 48, 2), ("inkling2_loop", 24, None))] == [("qwen3next", 48, 2), ("qwen4exp", 48, 2), ("inkling2_loop", 24, None)])
check("the settings know the formats", set(R.FORMATS) <= set(O.Options.LISTS["kv"]) and not set(R.FORMATS) & set(O.KV))
check("all three sizes are offered, where the engine has them", list(O.rot(about("qwen35", 64, 4))) == ["rq1", "rq05", "rq025"] and O.rot(about("lfm3", 24, 8)) == {})
check("Inkling's own list gets them too", list(O.formats("inkling2_loop", 1 << 20, "x")[0] | O.rot(about("inkling2_loop", 24, None))) == ["int8", "tq4", "tq3", "tq2", "rq1", "rq075", "rq05"])
O.TQ2_ALL = True; check("and --allow-tq2-all brings its quarter bit back", list(O.rot(about("inkling2_loop", 24, None))) == list(R.FORMATS)); O.TQ2_ALL = False
print("all right" if not bad else f"{bad} failed"); sys.exit(bool(bad))
