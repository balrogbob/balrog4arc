"""Checks which model answers when others make pictures in between. Needs no model and no graphics card; the page's part needs Node.js."""
import collections, json, pathlib, re, shutil, subprocess, sys, threading, types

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

print("all right" if not bad else f"{bad} failed")
sys.exit(bool(bad))
