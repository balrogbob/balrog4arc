"""Every engine that replays recordings (SYCL command graphs) must make them anew now and then: they start more slowly each time. See src/recordings.hpp.
Reads the sources only, so it needs neither a compiler nor a card: python serve/test_recordings.py"""
import re, sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
# engine.hpp replays in five places: whole passes, passes in pieces, layers in RAM (split), the far cache's pieces, and the cuts with B4A_EAGER=0. Each needs its own count.
PLACES = {"engine.hpp": 5}


def wrong(text):
    """Why this source breaks the rule, or None."""
    code = re.sub(r"//[^\n]*", "", text)
    if not re.search(r"\b(ext_oneapi_graph|execute_graph)\s*\(", code): return None
    made, over = len(re.findall(r"\bAge\s+\w+|\bage\[", code)), len(re.findall(r"\.over\(\)|>=? renew\(\)", code))
    if not made or not over: return "replays recordings and never makes them anew: use Age from recordings.hpp"


assert wrong("q.ext_oneapi_graph(*g);") and wrong("q.ext_oneapi_graph(*g); // age.over() Age a") and not wrong("Age a; if (a.over()) g.reset(); q.ext_oneapi_graph(*g);") and not wrong("q.submit(f);")
bad, seen = [], []
for f in sorted(SRC.glob("*.hpp")):  # the .cpp files with recordings are short benches
    t = f.read_text("utf8")
    if f.name == "recordings.hpp": continue
    if re.search(r"\b(ext_oneapi_graph|execute_graph)\s*\(", t): seen.append(f.name)
    if w := wrong(t): bad.append(f"{f.name}: {w}")
    if (n := len(re.findall(r"\.over\(\)|>=? renew\(\)", t))) < PLACES.get(f.name, 1) and f.name in seen: bad.append(f"{f.name}: only {n} of {PLACES.get(f.name, 1)} places renew their recordings")
if len(seen) < 5: bad.append("found only " + ", ".join(seen) + ": has the call changed its name? Then change this check")
if bad: sys.exit("\n".join(bad))
print("all right:", ", ".join(seen), "renew their recordings")
