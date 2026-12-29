"""Tests for the workspace tools and the sandbox. Usage: python serve/test_workspace.py"""
import base64, io, os, pathlib, subprocess, sys, tempfile, time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from workspace import Folders, ToolError, Workspace, split

bad = 0


def check(name, ok, info=""):
    global bad
    bad += not ok
    print("PASS" if ok else "FAIL", name, "" if ok else f"| {info!r}"[:400])


def fails(f, *a):
    try: return f"no error: {f(*a)}"
    except ToolError as x: return None if str(x) else "no message"


with tempfile.TemporaryDirectory(prefix="b4a-test-", ignore_cleanup_errors=True) as d:
    d = pathlib.Path(d).resolve()
    root, out = d / "project", d / "secret.txt"
    (root / "src").mkdir(parents=True)
    out.write_text("secret")
    (root / "src" / "a.py").write_bytes(b"import os\r\n\r\ndef add(a, b):\r\n    return a - b\r\n")
    (root / "pic.bin").write_bytes(b"\0\1\2" * 100)
    subprocess.run(["cmd", "/c", "mklink", "/J", str(root / "hole"), str(d)], capture_output=True)
    w = Workspace(root, d / "undo")
    use = lambda n, **a: w.call(n, a)
    check("list", "src/" in use("list_files") and "a.py" in use("list_files") and "hole (link)" in use("list_files"), use("list_files"))
    check("read with numbers", "3\tdef add(a, b):" in use("read_file", path="src/a.py"))
    check("find", use("find_files", pattern="*.py") == "src/a.py" == use("find_files", pattern="**/*.py"), use("find_files", pattern="*.py"))
    check("grep", use("grep", pattern=r"def \w+") == "src/a.py:3: def add(a, b):", use("grep", pattern=r"def \w+"))
    t = time.time()
    (root / "slow.txt").write_text("a" * 60 + "!")
    check("a pattern that never ends is stopped", fails(lambda: use("grep", pattern="(a+)+$")) is None and time.time() - t < 40)
    use("edit_file", path="src/a.py", old="def add(a, b):\n    return a - b", new="def add(a, b):\n    return a + b")
    check("edit keeps the line ends", (root / "src/a.py").read_bytes() == b"import os\r\n\r\ndef add(a, b):\r\n    return a + b\r\n", (root / "src/a.py").read_bytes())
    check("old version kept", any(b"a - b" in f.read_bytes() for f in (d / "undo").rglob("a.py")))
    check("edit of missing text fails", fails(lambda: use("edit_file", path="src/a.py", old="nothing", new="x")) is None)
    check("edit of doubled text fails", fails(lambda: use("edit_file", path="src/a.py", old="a", new="x")) is None)
    use("write_file", path="new/deep/b.txt", content="hi\n")
    check("write makes folders", (root / "new/deep/b.txt").read_text() == "hi\n")
    for p in ("../secret.txt", "..\\secret.txt", str(out), "hole/secret.txt", "src/../../secret.txt", "//server/share/x", "src/a.py:stream", "C:secret", "\\\\?\\" + str(out)):
        check(f"cannot read {p[:24]}", fails(lambda: use("read_file", path=p)) is None)
        check(f"cannot write {p[:24]}", fails(lambda: use("write_file", path=p, content="x")) is None and out.read_text() == "secret")
    use("save_file", path="art/beach.png", data="iVBORwAB")
    check("save a picture", (root / "art/beach.png").read_bytes() == b"\x89PNG\0\1")
    use("save_file", path="art/beach.png", data="AAAA")
    check("the picture before it is kept", (root / "art/beach.png").read_bytes() == b"\0\0\0" and any(f.read_bytes() == b"\x89PNG\0\1" for f in (d / "undo").rglob("beach.png")))
    for p in ("../x.png", str(out), "hole/secret.txt", ".git/x.png", "art", ""): check(f"cannot save to {p[:24]!r}", fails(lambda: use("save_file", path=p, data="AAAA")) is None and out.read_text() == "secret")
    for x in ("", "no base64!", None): check(f"cannot save {x!r}", fails(lambda: use("save_file", path="bad.png", data=x)) is None and not (root / "bad.png").exists())
    check("save_file is the page's own tool", "save_file" not in str(w.about()["tools"]))
    for p in (".git/hooks/pre-commit", ".GIT/config", "GIT~1/config", ".git./config", "src/.git/config", ".balrog/skills/x/SKILL.md", ".", ""): check(f"cannot change {p!r}", fails(lambda: use("write_file", path=p, content="x")) is None)
    check("cannot delete through a link", fails(lambda: use("delete_file", path="hole")) is None and out.exists())
    check("cannot delete the workspace", fails(lambda: use("delete_file", path=".")) is None)
    use("delete_file", path="new")
    check("delete, with a copy", not (root / "new").exists() and any((d / "undo").rglob("b.txt")))
    from PIL import Image
    Image.new("RGB", (3000, 1000), "red").save(root / "photo.jpg"); Image.new("RGB", (20, 10), "blue").save(root / "shot.png"); (root / "fake.png").write_bytes(b"\x89PNG\r\n\x1a\nnothing"); (root / "cut.png").write_bytes((root / "shot.png").read_bytes()[:-30])
    said, url, name = w.view({"path": "photo.jpg"}); got = Image.open(io.BytesIO(base64.b64decode(url.split(",")[1])))
    check("a photo is shown, smaller", "3000 x 1000" in said and got.size == (2048, 683) and got.format == "PNG" and name == "photo.jpg")
    check("a png is shown as it is", base64.b64decode(w.view({"path": "shot.png"})[1].split(",")[1]) == (root / "shot.png").read_bytes() and w.asks("view_image", {"path": "shot.png"}) is None)
    for p in ("fake.png", "cut.png", "src/a.py", "none.png", "../x.png", "C:/Windows/Web/Screen/img100.jpg", "src"): check(f"not shown: {p}", fails(lambda: w.view({"path": p})) is None)
    check("no path", fails(lambda: w.view({})) is None)
    check("a file to download", w.file("src/a.py") == root / "src" / "a.py"); [check(f"not given out: {p}", fails(lambda: w.file(p)) is None) for p in ("../secret.txt", "hole/secret.txt", "src", "none.txt", None)]
    half = Image.open(io.BytesIO(base64.b64decode(w.view({"path": "photo.jpg", "area": [0, 0, 500, 1000]})[1].split(",")[1]))); check("a part", half.size == (1500, 1000), half.size)
    for area in ([1, 2, 3], [500, 0, 100, 1000], "x", [0, 0, 2000, 5]): check(f"wrong area {area}", fails(lambda: w.view({"path": "photo.jpg", "area": area})) is None)
    check("pictures of the user's windows ask", "whole screen" in w.asks("screenshot", {}) and "Mail" in w.asks("screenshot", {"window": "Mail"}) and w.asks("list_windows", {}) and w.asks("screenshot", {"command": "x y"}) == "x y")
    if w.sandbox:
        (root / "ü.txt").write_text("ünï ✓", "utf8"); check("python in a command reads UTF-8", "ünï ✓" in w.call("run", {"command": f"& '{sys.executable}' -c \"print(open('ü.txt').read())\""})); check("the folder is open to commands", w.sandbox.is_open(root) and w.sandbox.is_open(root / "src" / "a.py")); check("a link does not lead the sandbox out", (root / "hole").exists() and not w.sandbox.is_open(root.parent))
        was, w.sandbox.is_open, w.ready = w.sandbox.is_open, (lambda f: False), False
        try: check("a folder that cannot be opened is said to be so", "can read but not write" in w.call("run", {"command": "exit 3"}) and "can read" not in w.call("run", {"command": "echo hi"}))
        finally: w.sandbox.is_open = was
        during, ids = (lambda p: (ids.update(p), len(p) > 1)[1]), set()
        w.sandbox.run([*w.shell, f'& "{sys.executable}" -c "import time; time.sleep(30)"'], root, w.tmp(), 15, during=during); time.sleep(0.5)
        left = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout
        check("what a command starts is in the sandbox and ends with it", len(ids) > 1 and not any(f'"{i}"' in left for i in ids), ids)
        (root / "app.py").write_text("import tkinter as t\nr = t.Tk(); r.title('b4a test window'); r.geometry('400x300'); r.configure(bg='#00c000'); print('started', flush=True); r.mainloop()")
        said, url, _ = w.look("screenshot", {"command": f'& "{sys.executable}" app.py', "wait": 2}); im = Image.open(io.BytesIO(base64.b64decode(url.split(",")[1])))
        check("a program's own window", "b4a test window" in said and "started" in said and im.getpixel((im.width // 2, im.height // 2)) == (0, 192, 0), (said, im.size, im.getpixel((im.width // 2, im.height // 2))))
        time.sleep(1); check("the program was ended", "b4a test window" not in w.call("list_windows", {}))
        check("no window", fails(lambda: w.look("screenshot", {"window": "no such title 8361"})) is None)
        check("a command without a window", fails(lambda: w.look("screenshot", {"command": "echo hello", "wait": 1})) is None)
        (root / "app.py").unlink()
    for f in ("photo.jpg", "shot.png", "fake.png", "cut.png"): (root / f).unlink()
    check("binary is not shown", fails(lambda: use("read_file", path="pic.bin")) is None)
    r = use("run", command="echo made > made.txt; python -c \"print(6*7)\"; exit 4")
    check("run", "42" in r and "[exit code 4]" in r and (root / "made.txt").exists(), r)
    r = use("run", command=f"Set-Content '{out}' bad; Remove-Item '{out}'; 'x' > hole/leak.txt")
    check("run cannot write outside", out.exists() and out.read_text() == "secret" and not (d / "leak.txt").exists(), r)
    os.environ["SOME_API_KEY"] = "hidden-value"
    check("run does not see the environment's secrets", "hidden-value" not in use("run", command="Get-ChildItem env: | Out-String -Width 300"))
    t = time.time()
    check("time limit", "ended after 2 seconds" in use("run", command="Start-Sleep 30", seconds=2) and time.time() - t < 8)
    use("git", arguments="init -q")
    use("git", arguments="add src")
    r = use("git", arguments='-c user.name=T -c user.email=t@example.com commit -q -m "first one"')
    check("git", "first one" in use("git", arguments="log --oneline"), r)
    asks = {"status": 0, "diff --stat": 0, "log -3": 0, "": 1, "push": 1, "commit -m x": 1, "branch -D x": 1, "diff --output=x": 1, "diff --ext-diff": 1, "-c core.pager=x log": 1, "diff --no-index a b": 1}
    check("git asks before changes", all(bool(w.asks("git", {"arguments": a})) == bool(n) for a, n in asks.items()), {a: w.asks("git", {"arguments": a}) for a in asks})
    check("run and delete ask, reading does not", w.asks("run", {"command": "x"}) and w.asks("delete_file", {"path": "x"}) and not w.asks("read_file", {"path": "x"}))
    check("split", split('commit -m "two words" --author="A B"') == ["commit", "-m", "two words", "--author=A B"], split('commit -m "two words" --author="A B"'))
    check("skills", "fix-a-bug" in w.about()["system"] and "Reproduce" in use("skill", name="fix-a-bug") and fails(lambda: use("skill", name="fix-a-bug", file="../../README.md")) is None)
    for n, a in (("read_file", {}), ("nothing", {}), ("grep", {"pattern": "("})): check(f"wrong call: {n}", fails(lambda: w.call(n, a)) is None)
    for wide in (pathlib.Path.home(), pathlib.Path.home().parent, "C:/", "C:/Windows/System32"): check(f"too wide: {pathlib.Path(wide).name or wide}", fails(lambda: Workspace(wide, d)) is None)
    other, file = d / "other", d / "keep" / "workspaces.json"
    other.mkdir()
    f = Folders(file, d / "undo")
    check("no folder at first", f.space is None and f.known == [] and not file.exists())
    check("a folder never chosen here is refused", fails(lambda: f.reopen(str(root))) is None and f.space is None)
    f.open(str(root)); f.open(str(other))
    check("folders are listed, the newest first", f.known == [str(other), str(root)] and f.space.root == other, f.known)
    f.reopen(str(root))
    check("switching back", f.space.root == root and f.known == [str(root), str(other)], f.known)
    check("a wide folder changes nothing", fails(lambda: f.open("C:/")) is None and f.space.root == root and len(f.known) == 2)
    g = Folders(file, d / "undo")
    check("a restart keeps them", g.space.root == root and g.known == f.known)
    g.close()
    check("closed stays closed", Folders(file, d / "undo").space is None and len(Folders(file, d / "undo").known) == 2)
    g.open(str(other)); other.rmdir()
    check("a folder that is gone does not stop the start", Folders(file, d / "undo").space is None)
    g.forget(str(other))
    check("forgetting the open one closes it", g.space is None and g.known == [str(root)])
    file.write_text("[1, {")
    check("a damaged list does not stop the start", Folders(file, d / "undo").known == [])
    check("--workspace goes first", Folders(file, d / "undo", None, str(root)).space.root == root)
    os.rmdir(root / "hole")
print("all passed" if not bad else f"{bad} failed")
sys.exit(bad > 0)
