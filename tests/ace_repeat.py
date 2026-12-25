"""Asks music.exe --serve for the same short song many times: every answer must hold the same samples. Wrong data in video memory shows up here first.
Usage: python tests/ace_repeat.py CHECKPOINTS [--times 15] [--seconds 10] [--program bin/music.exe]"""
import argparse, hashlib, json, pathlib, subprocess

p = argparse.ArgumentParser(); p.add_argument("checkpoints", type=pathlib.Path); p.add_argument("--times", type=int, default=15); p.add_argument("--seconds", type=int, default=10)
p.add_argument("--program", default=str(pathlib.Path(__file__).parent.parent / "bin" / "music.exe")); a = p.parse_args()
c = a.checkpoints
run = subprocess.Popen([a.program, "--serve", "--model", str(c / "acestep-v15-turbo"), "--encoder", str(c / "Qwen3-Embedding-0.6B"), "--vae", str(c / "vae"), "--planner", str(c / "acestep-5Hz-lm-1.7B")], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
def ask(i, seconds, seed, planner):
    texts = [t.encode() for t in ("A warm acoustic folk song with guitar and a female voice", "[Verse]\nMorning light on the window pane\nCoffee steam and a passing train", "", "en")]
    run.stdin.write(b"make %d %d 96 4 3 %d %d 1 %s\n" % (i, seconds, seed, planner, b" ".join(b"%d" % len(t) for t in texts)) + b"".join(texts)); run.stdin.flush()
    while True:
        m = json.loads(run.stdout.readline())
        if m["ev"] == "song": return hashlib.sha256(run.stdout.read(m["bytes"])).hexdigest()[:12], m
        if m["ev"] in ("failed", "fatal", "stopped"): raise SystemExit(bytes.fromhex(m.get("hex", "")).decode() or m["ev"])
seen, bad = {}, 0
for k in range(a.times):  # other songs in between, so that every address held something else before
    ask(1000 + k, a.seconds + k % 3 * 5, 100 + k, 0)
    for planner in (1, 0):
        h, m = ask(k, a.seconds, 7, planner); seen.setdefault(planner, h); bad += seen[planner] != h
        if k == 0: print("with" if planner else "without", "planner:", h, {n: v for n, v in m.items() if n.endswith("_s")}, flush=True)
run.stdin.write(b"quit\n"); run.stdin.flush(); run.wait(60)
print(f"{a.times} times each: {bad} answers differed", "WRONG" if bad else "ok"); raise SystemExit(bool(bad))
