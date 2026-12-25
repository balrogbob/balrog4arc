"""Tests for the workspace tools and the sandbox. Usage: python serve/test_workspace.py"""
import base64, os, pathlib, subprocess, sys, tempfile, time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from workspace import ToolError, Workspace, split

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
    song = b"ID3\0\xff" * 50
    use("save_media", path="music/a.mp3", data=base64.b64encode(song).decode())
    check("a song is saved as it is", (root / "music/a.mp3").read_bytes() == song)
    use("save_media", path="music/a.mp3", data=base64.b64encode(b"new").decode())
    check("the old song is kept", any(f.read_bytes() == song for f in (d / "undo").rglob("a.mp3")) and (root / "music/a.mp3").read_bytes() == b"new")
    check("damaged data is refused", fails(lambda: use("save_media", path="music/a.mp3", data="%%%")) is None and (root / "music/a.mp3").read_bytes() == b"new")
    for p in ("../secret.txt", str(out), "hole/secret.txt", ".git/hooks/x", "music"): check(f"cannot save to {p[:24]}", fails(lambda: use("save_media", path=p, data="eA==")) is None and out.read_text() == "secret")
    for p in ("../secret.txt", "..\\secret.txt", str(out), "hole/secret.txt", "src/../../secret.txt", "//server/share/x", "src/a.py:stream", "C:secret", "\\\\?\\" + str(out)):
        check(f"cannot read {p[:24]}", fails(lambda: use("read_file", path=p)) is None)
        check(f"cannot write {p[:24]}", fails(lambda: use("write_file", path=p, content="x")) is None and out.read_text() == "secret")
    for p in (".git/hooks/pre-commit", ".GIT/config", "GIT~1/config", ".git./config", "src/.git/config", ".balrog/skills/x/SKILL.md", ".", ""): check(f"cannot change {p!r}", fails(lambda: use("write_file", path=p, content="x")) is None)
    check("cannot delete through a link", fails(lambda: use("delete_file", path="hole")) is None and out.exists())
    check("cannot delete the workspace", fails(lambda: use("delete_file", path=".")) is None)
    use("delete_file", path="new")
    check("delete, with a copy", not (root / "new").exists() and any((d / "undo").rglob("b.txt")))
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
    os.rmdir(root / "hole")
print("all passed" if not bad else f"{bad} failed")
sys.exit(bad > 0)
