"""Checks which model answers when others make pictures in between. Needs no model and no graphics card; the page's part needs Node.js."""
import collections, json, pathlib, re, shutil, subprocess, sys, threading, time, types

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import server

bad = 0
def check(name, ok, info=""):
    global bad
    bad += not ok
    if not ok: print("FAIL", name, str(info)[:300])

def stand_in(kind, name):
    """A model of the given kind without a program behind it: it loads and unloads at once."""
    class Made(kind):
        def __init__(self): self.name, self.state, self.error, self.held, self.used, self.over, self.set_up, self.enlarges = name, "stopped", "", False, 0.0, 0.0, True, True
        def settle(self): pass
        def seat(self): return "card"
        def margin(self): return 0
        def start(self): self.state, self.held = "ready", False
        def stop(self, hold=False): self.state, self.held = "stopped", hold or self.held
        def higher(self): return None
        def generate(self, *a): yield {"ev": "end", "text": "", "reason": "stop"}
    e = Made()
    e.args = types.SimpleNamespace(vram_gib=0, context=1000)
    return e

def app(*models):
    a = object.__new__(server.App)
    a.all, a.omni, a.leaving, a.waiting, a.turn, a.pause, a.talked, a.auto_restart = list(models), None, None, collections.deque(), threading.Condition(), 0.0, None, False
    a.emptied = lambda name, pause: iter(())
    a.engine = models[0]
    return a

def ask(a, name, picture=False):
    """One request, as a program or the page sends it. Returns the model that answered."""
    e = a.painter(name) if picture else a.pick(name)
    list(a.generate(e, lambda: ("", {"max": 1}, None), lambda: False, {}))
    return e.name

def said(f):
    try: return f()
    except server.ApiError as x: return x

new = lambda: app(stand_in(server.Engine, "first"), stand_in(server.Engine, "second"), stand_in(server.Painter, "pictures"))

a = new()
check("no name before anything was loaded", a.talker().name == "first")
check("the named model answers", ask(a, "second") == "second")
check("a picture is made", ask(a, None, True) == "pictures" and a.engine.name == "pictures" and a.pick("second").state == "stopped")
check("the model that talked last stays known", a.talker().name == "second", a.talker().name)
check("a second picture does not change it", ask(a, None, True) == "pictures" and a.talker().name == "second")
check("no name after a picture: the one that talked last", ask(a, "") == "second", a.engine.name)
check("another one was chosen", ask(a, "first") == "first" and ask(a, None, True) == "pictures" and a.talker().name == "first")

a = new()
ask(a, "second"); a.pick("first").stop(hold=True)
ask(a, None, True)
check("one unloaded by hand is not in the way", said(lambda: ask(a, "")) == "second")
x = said(lambda: ask(a, "first"))
check("asked for by name, it says why it stays out", isinstance(x, server.ApiError) and "first was unloaded by hand" in x.message, x)

a = new()
ask(a, "second"); ask(a, None, True); a.all.pop(1)
check("the model that talked last is gone", a.talker().name == "first")
a = app(stand_in(server.Painter, "pictures"))
check("no model to talk to", a.talker() is None and a.pick("").name == "pictures")

if node := shutil.which("node"):
    page = (HERE / "web" / "app.js").read_text("utf8")
    rows = [re.search(rf"^const {n} = .*$", page, re.M)[0] for n in ("talks", "wanted")]
    models = [{"id": "first"}, {"id": "second"}, {"id": "pictures", "paints": True}]
    cases = [("the loaded one", "", {"model": "second", "talk": "second"}, "second"), ("while pictures are made", "", {"model": "pictures", "talk": "second"}, "second"),
             ("an older server", "", {"model": "pictures"}, "first"), ("a chosen one", "first", {"model": "pictures", "talk": "second"}, "first"),
             ("a chosen one that is gone", "old", {"model": "pictures", "talk": "second"}, "second"), ("talk is no model to talk to", "", {"model": "pictures", "talk": "pictures"}, "first")]
    code = "let state, kept; const store = { get: (k, d) => kept || d };\n" + "\n".join(rows) + f"\nconst out = []; for (const [, k, s] of {json.dumps(cases)}) {{ kept = k; state = {{ ...s, models: {json.dumps(models)} }}; out.push(wanted()); }} console.log(JSON.stringify(out));"
    r = subprocess.run([node, "-e", code], capture_output=True, text=True, timeout=30)
    got = json.loads(r.stdout or "[]")
    check("the page's part runs", len(got) == len(cases), r.stderr)
    for c, g in zip(cases, got): check("page: " + c[0], g == c[3], g)
else: print("no Node.js here: the page's part was not checked")

# No class has two functions with one name: the second would quietly take the first one's place.
import ast
for c in ast.parse((HERE / "server.py").read_text("utf8")).body:
    if isinstance(c, ast.ClassDef):
        twice = [n for n, k in collections.Counter(f.name for f in c.body if isinstance(f, ast.FunctionDef) and not f.decorator_list).items() if k > 1]
        check(f"names in {c.name}", not twice, twice)

# Every setting in the list of models that comes with the program is known: with an unknown one, the server would not start.
class Read(Exception): pass
def stop_there(a, read=server.read_models): raise Read([m.name for m in read(a)])
server.read_models, sys.argv = stop_there, ["server.py", "--models", str(HERE.parent / "models.json"), "--no-open"]
try: server.main()
except Read as x: check("models.json", {"pixal3d", "moss-image"} <= set(x.args[0]), x.args[0])
except SystemExit as x: check("models.json", False, x)

# A plain completion begins with the mark that the model's chat template would have set.
def mark(**more): return server.start_mark(types.SimpleNamespace(**dict(muse=False, mistral=False, dsml=False, marked=False, bos="<b>") | more))
check("start marks", [mark(), mark(marked=True), mark(mistral=True), mark(muse=True)[:3], mark(dsml=True)[-1]] == ["", "<b>", "<s>", "<|b", ">"], mark(dsml=True))

# Every model that can only prune shows the one slider, with its own limit.
def fields_of(arch):
    o = object.__new__(server.options.Options)
    class Base(types.SimpleNamespace):  # what the page does not need to know about a model
        def __getattr__(self, key): return None
    o.base = Base(guest=False, batch=1024, draft=1)
    o.about = {"arch": arch, "units": ["arc"], "trained": 1 << 20, "spills": False, "fixed": server.options.formats(arch, 1 << 20, "x"), "loops": 0, "steps": False}
    o.args = lambda: types.SimpleNamespace(merge=0, thin_layers="")
    o.suggested = lambda key: None
    return {f["key"]: f for f in o.fields()}
def sliders(arch): return {k: f["max"] for k, f in fields_of(arch).items() if k in server.options.THIN and "max" in f}
import pathlib, re
built = {m[1] for f in pathlib.Path(__file__).resolve().parent.parent.glob("modules/*/config.hpp") if (m := re.search(r'\*arch = "([^"]+)"', f.read_text("utf8")))}
check("names of models that can prune are those of their files", {*server.options.SOLO, *server.options.LIGHT, *server.options.PRUNES} <= built, sorted({*server.options.SOLO, *server.options.LIGHT, *server.options.PRUNES} - built))
check("prune only", all(sliders(a) == {"prune": m} for a, m in (("nemochonk", 100), ("bailing_hybrid", 100), ("hy_v4_flash", 100), ("inkling2_loop", 25))), [sliders(a) for a in ("bailing_hybrid", "inkling2_loop")])
check("autoprune where experts can stay on the drive", [a for a in ("nemochonk", "bailing_hybrid", "hy_v4_flash", "inkling2_loop", "qwen35moe") if "autoprune" in fields_of(a)] == ["nemochonk", "bailing_hybrid", "hy_v4_flash"])

# Leaving experts out: pruning reaches a running engine, unless anything is merged now or was when it loaded. Merging always waits for the next load.
def told(now, new):
    plain = dict(prune=0, autoprune=False, merge=0, thin_order="prune", thin_by="all", thin_spread="model", thin_keep=25, thin_layers="", draft_most=3, draft_sure=50)
    e, out = object.__new__(server.Engine), []
    e.state, e.args, e.send = "ready", types.SimpleNamespace(**plain | now), out.append
    e.wanted = lambda: types.SimpleNamespace(**plain | new)
    e.tell()
    return out, e.args == e.wanted()
O = server.options
check("prune alone is live", told({}, {"prune": 40}) == ([b"thin 40 0 0 0 0 25 -\n"], True), told({}, {"prune": 40}))
check("autoprune is live, and goes before the slider", told({"prune": 40}, {"prune": 40, "autoprune": True}) == ([b"thin -1 0 0 0 0 25 -\n"], True) and told({"autoprune": True}, {}) == ([b"thin 0 0 0 0 0 25 -\n"], True))
check("own amounts of layers are live", told({}, {"thin_layers": "0-9=0/0, 12-12=50/0", "thin_by": "recent"})[0] == [b"thin 0 0 0 1 0 25 0-9=0/0,12-12=50/0\n"])
check("merge waits for a load", told({}, {"merge": 10}) == ([], False))
check("prune waits while merging", told({"merge": 10}, {"merge": 10, "prune": 40}) == ([], False))
check("merge back to 0 waits, and prune with it", told({"merge": 10}, {"prune": 40}) == ([], False))
check("merging single layers counts as merging", told({"thin_layers": "3-3=0/20"}, {"thin_layers": "3-3=0/20", "prune": 5}) == ([], False))
check("other live settings still arrive", told({"merge": 10}, {"merge": 10, "prune": 40, "draft_most": 2}) == ([b"guide 50 2\n"], False))
def refused(k, v):
    try: O.Options.check(O.Options, k, v)
    except ValueError: return True
check("wrong amounts are refused", all(refused("thin_layers", x) for x in ("9-3=1/1", "1=101", "x", "1=2/3/4", "1=5; rm", 5)) and refused("thin_keep", 24) and refused("merge", 101) and refused("prune", 1.5) and refused("prune", -1) and refused("autoprune", 1))
check("layers are read", O.layers("0-9=0/0, 12=50/25,14=30") == "0-9=0/0,12-12=50/25,14-14=30/0" and O.layers("") == "")

# Cache formats: whoever can read more than 64K tokens has all of TurboQuant's, and engines that keep the whole cache in one place offer nothing else.
F = lambda arch, trained, name="": (v := O.formats(arch, trained, name)) and list(v[0])
ALL = ["int8", "tq4", "tq3", "tq2"]
check("cache formats", all(F(a, 1 << 20) == ALL for a in ("nemochonk", "inkling2_loop", "muse-glimmer", "deepseek4", "dory2", "bailing_hybrid", "hy_v4")) and F("lfm3", 128000, "LFM3-VL-2B") == ALL)
check("tq2 is left out where it forgets too much", F("qwen2", 131072, "VibeThinker 3B") == ALL[:2] and F("lfm3", 128000, "LFM3 Audio 2B") == ALL)
O.TQ2_ALL = True; check("--allow-tq2-all brings it back", F("qwen2", 131072, "VibeThinker 3B") == ALL); O.TQ2_ALL = False
check("small contexts keep int8", F("qwen3", 40960) == F("qwen2", 32768) == F("lfm3", 128000, "LFM3 Omni 2B") == ["int8"])
check("the Qwen engine has its own list", F("qwen35moe", 262144) is F("qwen3next", 262144) is F("qwen4exp", 1 << 20) is None)

# a long reply that began before many short ones and ends last must still be there for its page
tapes = {"long": server.Tape(), "open": server.Tape()}
for i in range(60): tapes[i] = server.Tape(); tapes[i].close(); tapes[i].left = time.time() - 100 + i
tapes["long"].close(); old = server.Tape.old(tapes)
check("the replies that ended last are kept", "long" not in old and "open" not in old and old == list(range(len(old))) and len(tapes) - 1 - len(old) == server.Tape.MOST, old)
tapes[59].left -= 9999; check("none is kept for ever", 59 in server.Tape.old(tapes))

print("all right" if not bad else f"{bad} failed")
sys.exit(bool(bad))
