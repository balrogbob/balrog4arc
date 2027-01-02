"""Checks how pictures are made ready for a training, its settings, and how a training is run, steps aside, goes on and ends: python serve/test_train.py. Needs no engine: a small program stands in for bin/train.exe."""
import contextlib, json, pathlib, sys, tempfile, threading, time
from PIL import Image
import train

FAKE = '''
import json, pathlib, sys, threading, time
j = json.loads(pathlib.Path(sys.argv[1]).read_text("utf-8")); d = pathlib.Path(j["folder"]); halt = threading.Event(); keep = []
def say(**k): print(json.dumps(k), flush=True)
def hear():
    for l in sys.stdin:
        if l.startswith("stop"): keep.extend(["keep"] * ("keep" in l)); halt.set()
threading.Thread(target=hear, daemon=True).start()
at = int((d / "state.bin").read_text()) if (d / "state.bin").exists() else 0
say(ev="ready", at=at, of=j["steps"], vram_gib=1.0, numbers=1)
if j["trigger"] == "crash" and not (d / "once").exists(): (d / "once").write_text(""); (d / "state.bin").write_text("3"); print("boom", flush=True); sys.exit(3)
if j["trigger"] == "bad": say(ev="failed", text="it does not fit"); sys.exit(1)
if not at and j["samples"]: f = d / "sample-000000-0.ppm"; f.write_bytes(b"P6\\n2 2\\n255\\n" + bytes(12)); say(ev="sample", at=0, number=0, file=str(f))
while at < j["steps"] and not halt.is_set(): time.sleep(0.02); at += 1; say(ev="step", at=at, of=j["steps"], loss=1 / at, noise=.5, gradient=.1, seconds=.02); at % 2 or say(ev="check", at=at, loss=2 / at)
(d / "state.bin").write_text(str(at))
if at >= j["steps"]: f = d / (j["name"] + ".safetensors"); f.write_bytes(b"lora" + str(at).encode()); say(ev="saved", at=at, file=str(f)); say(ev="done", at=at)
else:
    if keep: f = d / (j["name"] + f"-{at:06d}.safetensors"); f.write_bytes(b"lora"); say(ev="saved", at=at, file=str(f))
    say(ev="stopped", at=at)
'''


def refused(want, f, *a, **k):
    try: f(*a, **k)
    except train.Unfit as x: assert want in str(x), x; return
    raise AssertionError((want, a))


class App:
    """Stands in for the server: who is in the line, and whether crashes are forgiven."""
    def __init__(self): self.others, self.auto_restart, self.cards = False, False, 0
    @contextlib.contextmanager
    def card(self, gone): self.cards += 1; yield lambda: self.others
    def busy(self): return self.others
    def surroundings(self): return None


def until(f, most=20):
    end = time.time() + most
    while not f():
        assert time.time() < end, "this took too long"
        time.sleep(0.02)


with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
    t = pathlib.Path(t); pics = t / "pictures"; pics.mkdir()
    refused("no pictures", train.descriptions, pics); refused("not there", train.descriptions, t / "nothing")
    Image.new("RGB", (1600, 900), "red").save(pics / "wide.png"); Image.new("RGBA", (900, 1600), (0, 0, 0, 0)).save(pics / "tall.png"); Image.new("L", (300, 300), 7).save(pics / "small.jpg")
    (pics / "wide.txt").write_text("\ufeffa red wall\n", "utf-8"); (pics / "metadata.jsonl").write_text('{"file_name": "wide.png", "text": "not this"}\n\n{"file_name": "tall.png", "prompt": "nothing at all"}\n', "utf-8")
    assert {p.name: w for p, w in train.descriptions(pics).items()} == {"small.jpg": "", "tall.png": "nothing at all", "wide.png": "a red wall"}
    for w, h, size in ((1600, 900, 1024), (900, 1600, 512), (1024, 1024, 1024), (5000, 400, 768), (40, 40, 512), (12800, 9600, 1536)):
        a, b = train.shape(w, h, size); assert a % 64 == b % 64 == 0 and 256 <= min(a, b) and max(a, b) <= 2048 and a * b <= size * size * 1.03, (w, h, a, b)
    assert train.shape(3000, 3000, 1024) == (1024, 1024) and train.shape(300, 300, 1024) == (512, 512)  # a small picture is not blown up to the full size
    items = {i["name"]: i for i in train.prepare(pics, t / "cache", 512, "zork")}
    assert items["wide.png"]["words"] == "zork, a red wall" and items["small.jpg"]["words"] == "zork" and train.text_key(" ") == ""
    for i in items.values(): assert pathlib.Path(i["pixels"]).stat().st_size == i["width"] * i["height"] * 3
    assert set(pathlib.Path(items["tall.png"]["pixels"]).read_bytes()) == {255}  # what is see-through is white
    old = {p: p.stat().st_mtime_ns for p in (t / "cache").iterdir()}; train.prepare(pics, t / "cache", 512, "Zork"); assert old == {p: p.stat().st_mtime_ns for p in (t / "cache").iterdir()}  # nothing is done twice
    (pics / "metadata.jsonl").write_text("{broken", "utf-8"); refused("line 1", train.descriptions, pics); (pics / "metadata.jsonl").unlink()
    (pics / "broken.png").write_bytes(b"no picture"); refused("broken.png cannot be read", train.prepare, pics, t / "cache", 512); (pics / "broken.png").unlink()

    s = train.settings({}); assert (s["rank"], s["alpha"], s["steps"], s["format"], s["size"]) == (32, 32.0, 2000, "fp16", 1024) and train.settings({"rank": 8})["alpha"] == 8 and train.settings({"sample_size": 700})["sample_size"] == 640
    for k, v in (("steps", 0), ("steps", 1.5), ("steps", True), ("steps", "9"), ("rank", 129), ("rate", float("nan")), ("drop", 2), ("noise", "loud"), ("format", "fp8"), ("samples", ["a"] * 5), ("samples", "a"), ("trigger", 5), ("alpha", 0)): refused(k if k not in ("trigger", "alpha") else k, train.settings, {k: v})
    for n in ("", "..", "a/b", "a\\b", "con", "x" * 81, "a:b", None): refused("name", train.folder_name, n)

    fake = t / "fake.py"; fake.write_text(FAKE, "utf-8"); real, popen = train.run, train.subprocess.Popen
    train.subprocess.Popen = lambda c, **k: popen([sys.executable, str(fake), *c[1:]], **k)
    app, loras = App(), t / "loras"; loras.mkdir(); school = train.School(t / "school"); school.QUIET = 0.5; ended = lambda: school.now is None
    begin = lambda name, **k: school.start(app, name, "moss-image", {"model": "m", "vae": "v", "encoder": "e", "tokenizer": "t"}, str(pics), train.settings({"size": 512} | k), loras)
    i, n = school.add_set(str(pics)); assert n == 3 and school.sets() == {i: str(pics)} and school.add_set(str(pics))[0] == i and len(school.sets()) == 1
    begin("one", steps=5, samples=["a cat"]); refused("at work already", begin, "two"); until(ended); a = school.about("one")
    assert (a["state"], a["at"], a["taken"]) == ("done", 5, "one.safetensors") and [x[0] for x in a["losses"]] == [1, 2, 3, 4, 5] and a["checks"] == [[2, 1.0], [4, 0.5]] and a["pictures_made"] == ["sample-000000-0.png"] and (loras / "one.safetensors").read_bytes() == b"lora5" and "paths" not in a and "pictures" not in a, a
    assert school.take("one", "one.safetensors", loras) == "one.safetensors"  # it is there already
    refused("already", begin, "one"); refused("more steps", school.go_on, app, "one"); school.go_on(app, "one", 8); until(ended); a = school.about("one"); assert a["at"] == 8 and a["taken"] == "one (2).safetensors" and [x[0] for x in a["losses"]] == list(range(1, 9))  # another file of that name stays
    for bad in ("../about.json", "about.json", "state.bin", "job.json"): refused("no such file", school.file, "one", bad)
    refused("no training", school.file, "three", "x.png"); refused("name", school.file, "../school", "x.png")
    # someone else wants the card: it saves, steps aside, and goes on by itself
    app.cards = 0; begin("aside", steps=150); until(lambda: school.now["at"] > 5); app.others = True; until(lambda: school.now["state"] == "waiting" and "goes on by itself" in school.now["note"]); at = school.now["at"]; time.sleep(0.8); assert school.now["at"] == at < 150 and app.cards == 1
    app.others = False; until(ended); a = school.about("aside"); assert a["state"] == "done" and a["at"] == 150 and app.cards == 2 and len(a["losses"]) == 150
    # stopped by hand, while it learns and while it waits
    begin("stop", steps=1000); until(lambda: school.now["at"] > 3); school.stop(); until(ended); a = school.about("stop"); assert a["state"] == "stopped" and 3 < a["at"] < 1000 and a["resumes"] and len(a["files"]) == 1, a  # and the LoRA as it was then
    school.go_on(app, "stop"); until(lambda: school.now["state"] == "running" and school.now["at"] > a["at"]); app.others = True; until(lambda: school.now["state"] == "waiting" and "by itself" in school.now["note"]); school.stop(); until(ended); app.others = False; assert school.about("stop")["state"] == "stopped"
    # crashes and failures
    begin("crash", steps=6, trigger="crash"); until(ended); a = school.about("crash"); assert a["state"] == "failed" and "boom" in a["error"] and a["resumes"], a
    begin("bad", steps=6, trigger="bad"); until(ended); assert school.about("bad")["error"] == "it does not fit"
    school.go_on(app, "crash"); until(ended); a = school.about("crash"); assert a["state"] == "done" and a["at"] == 6 and not a["error"], a
    app.auto_restart, school.SETTLE, app.cards = True, 0.1, 0; begin("again", steps=6, trigger="crash"); until(ended); a = school.about("again"); assert a["state"] == "done" and app.cards == 2 and not a["error"], a
    # the server ends while one is at work
    begin("close", steps=1000); until(lambda: school.now["at"] > 3); school.close(); until(ended); assert school.about("close")["state"] == "stopped" and {x["name"]: x["state"] for x in school.list()}["close"] == "stopped"
    f = school.folder / "close" / "about.json"; f.write_text(f.read_text("utf-8").replace('"state": "stopped"', '"state": "running"'), "utf-8"); assert {x["name"]: x["state"] for x in school.list()}["close"] == "stopped"  # as after a power cut
    assert school.about("close")["state"] == "stopped" and school.about("close")["resumes"]
print("all right")
