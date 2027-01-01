"""The box editor of the Pictures page (web/boxes.js): what the chat model is asked, and how its reply becomes boxes that the server takes (layout.py). Needs node; without it nothing is tested."""
import json, os, shutil, subprocess, sys
import layout
HERE = os.path.dirname(os.path.abspath(__file__)); NODE = shutil.which("node")
if not NODE: print("skipped: node is not installed"); sys.exit(0)
JS = r"""
const vm = require("vm"), fs = require("fs"), any = () => new Proxy(function () {}, { get: (t, k) => k === Symbol.toPrimitive ? () => "" : k in t && k !== "name" && k !== "length" ? t[k] : (t[k] = any()), set: (t, k, v) => { t[k] = v; return true; }, apply: any });
const at = {}, page = { document: { getElementById: id => at[id] ||= any(), createElement: any }, Start: { image: () => null }, saved: null, toast() {} }; page.store = { get: (k, d) => page.saved || d, set() {} };
vm.createContext(page); vm.runInContext(fs.readFileSync(process.argv[1], "utf8") + ";globalThis.B = Boxes", page); const B = page.B; let bad = 0; const check = (n, ok, x) => { if (!ok) { bad++; console.error("wrong:", n, JSON.stringify(x)); } };
const two = [{ kind: "character", caption: "A knight [old]", colors: ["#3A7D44", "red"], box: [100, 900, 700, 200] }, { caption: "Title", text: "MOSS\nIMAGE", box: [0, 0, 1200, 100] }, { caption: "no box" }, { caption: "thin", box: [5, 5, 6, 900] }, { kind: "text", caption: "no words", box: [0, 0, 90, 90] }];
const t = JSON.stringify(two); for (const s of [t, "```json\n" + t + "\n```", "<think>[1, 2]</think>Here [as asked]:\n" + t + "\nDone [ok]."]) { const g = B.parse(s); check("reply", g.length === 2 && g[0].kind === "character" && g[0].box.join() === "100,200,700,900" && g[0].colors.join() === "#3A7D44" && g[1].kind === "text" && g[1].box[2] === 1000, g); }
check("fractions", B.parse('[{"caption":"a","box":[0,0.25,0.5,1]}]')[0].box.join() === "0,250,500,1000"); for (const s of ["", "I cannot do that.", "[]", "[[1,2,3,4]]", '[{"caption":"a"}]']) { let ok = false; try { B.parse(s); } catch { ok = true; } check("nothing in " + s, ok); }
const m = B.messages("a poster", B.parse(t), 1024, 1536); check("question", m[1].content.includes("1024 pixels wide and 1536 high") && m[1].content.includes("A knight") && m[1].content.endsWith("a poster") && !/undefined|NaN/.test(m[1].content) && !B.messages("a", [], 1, 1)[1].content.includes("already"), m);
page.saved = B.parse(t); B.offer(true); check("count", B.count() === 2); check("full", B.wrong() === ""); console.log(JSON.stringify(B.request().elements)); B.offer(false); check("hidden", !B.request().elements && B.count() === 0); process.exit(bad ? 1 : 0);
"""
r = subprocess.run([NODE, "-e", JS, os.path.join(HERE, "web", "boxes.js")], capture_output=True, text=True, encoding="utf8", timeout=60)
print(r.stderr, end=""); assert r.returncode == 0, "the box editor is wrong"
p = json.loads(layout.prompt("A poster", layout.read(json.loads(r.stdout), ValueError), 1024, 1536)); assert [i["label"] for i in p["items"]] == ["character", "text"] and p["items"][1]["text"] == "MOSS\nIMAGE", p
print("all right")
