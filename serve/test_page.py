"""Loads the page's scripts in the order of index.html, as a browser does, with a stand-in for the document. A script that uses something of app.js, the last one,
while it is loaded stops there, and all that needs it fails later (2026-12-29: no chat got an answer). Needs node; without it nothing is tested."""
import os, re, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); NODE = shutil.which("node")
if not NODE: print("skipped: node is not installed"); sys.exit(0)
names = re.findall(r'<script src="/web/([\w.-]+)" defer>', open(os.path.join(HERE, "web", "index.html"), encoding="utf8").read())
assert names and names[-1] == "app.js", names
JS = r"""
const vm = require("vm"), fs = require("fs"), path = require("path"), [dir, ...names] = process.argv.slice(1);
const any = () => new Proxy(function () {}, { get: (t, k) => k === Symbol.toPrimitive ? () => "" : k === Symbol.iterator ? function* () {} : k === "then" ? undefined : k in t && k !== "name" && k !== "length" ? t[k] : (t[k] = any()), set: (t, k, v) => { t[k] = v; return true; }, apply: any, construct: any });
const page = { console, setTimeout: () => 0, setInterval: () => 0, clearTimeout() {}, clearInterval() {}, queueMicrotask() {}, URL, URLSearchParams, TextDecoder, TextEncoder, AbortController, Blob };
for (const n of ["document", "localStorage", "location", "history", "navigator", "matchMedia", "fetch", "addEventListener", "indexedDB", "Audio", "Image", "Worker", "ResizeObserver", "IntersectionObserver", "MutationObserver", "requestAnimationFrame", "cancelAnimationFrame", "customElements", "HTMLElement", "FileReader", "getComputedStyle", "devicePixelRatio"]) page[n] = any();
page.window = page.self = page; vm.createContext(page); let bad = 0;
for (const n of names) try { vm.runInContext(fs.readFileSync(path.join(dir, n), "utf8"), page, { filename: n }); } catch (e) { bad++; console.log(n + ": " + String(e.stack).split("\n").slice(0, 6).join("\n")); }
process.exit(bad ? 1 : 0);
"""
r = subprocess.run([NODE, "-e", JS, os.path.join(HERE, "web"), *names[:-1]], capture_output=True, text=True, encoding="utf8", timeout=60)
print(r.stdout + r.stderr, end=""); assert r.returncode == 0, "a script of the page does not load"; print(f"all right: {len(names) - 1} scripts load without app.js")

# The page starts: its last script has to ask the server for its state (2027-01-01: a comment had swallowed the end of that line, and the page waited for ever).
last = [l for l in open(os.path.join(HERE, "web", "app.js"), encoding="utf8").read().splitlines() if l.strip()][-1]
assert "poll(); tools();" in re.sub(r"(?<![:\"'])//.*", "", last), "app.js does not start the page"; print("all right: the page starts")

# An id stands for one element: the second of two would never get its messages and clicks (2027-01-02: a new form took six ids of others).
ids = re.findall(r'\bid="([^"]+)"', open(os.path.join(HERE, "web", "index.html"), encoding="utf8").read()); double = sorted({i for i in ids if ids.count(i) > 1})
assert not double, f"ids that stand twice in the page: {double}"; print(f"all right: {len(ids)} ids, each once")
