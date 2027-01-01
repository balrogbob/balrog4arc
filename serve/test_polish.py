"""The Improve prompt button (web/polish.js): what the chat model is told, and what is taken off its reply. Needs node; without it nothing is tested."""
import os, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); NODE = shutil.which("node")
if not NODE: print("skipped: node is not installed"); sys.exit(0)
JS = r"""
const vm = require("vm"), fs = require("fs"), any = () => new Proxy(function () {}, { get: (t, k) => k in t && k !== "name" && k !== "length" ? t[k] : (t[k] = any()), set: (t, k, v) => { t[k] = v; return true; }, apply: any });
const v = { "p-model": "moss anime.safetensors", "p-size": "1024x1536", "f-size": "auto", "f-seconds": "7" }, page = { document: { getElementById: id => id in v ? { value: v[id] } : any(), createElement: any },
  PAINTS_FROM: "PICTURE RULES", paintsFrom: () => "PICTURE RULES", paint: null, Films: { READS: 'VIDEO RULES ("An example, here"): more', FROM_PICTURE: "Do not describe it.", stills: () => page.stills }, stills: [], Boxes: { count: () => 0 }, Start: { image: () => page.image, request: () => page.image ? { mask: page.mask } : {} }, plainName: n => n.replace(".safetensors", ""), lorasNow: () => [{ name: "ink.safetensors" }], blendNow: () => ({}) };
vm.createContext(page); vm.runInContext(fs.readFileSync(process.argv[1], "utf8") + ";globalThis.P = Polish", page); const P = page.P; let bad = 0;
const check = (n, ok, x) => { if (!ok) { bad++; console.log("wrong:", n, x === undefined ? "" : JSON.stringify(x)); } };
for (const [a, b] of [["  A fox. ", "A fox."], ['"A fox in snow."', "A fox in snow."], ["```\nA fox.\n```", "A fox."], ["```text\nA fox.\n```", "A fox."], ["Here is the prompt:\n\nA fox.", "A fox."], ["**Prompt:** A fox.", "A fox."], ["Prompt: A fox.", "A fox."],
  ['"Open" says the sign, and below it "24 hours"', '"Open" says the sign, and below it "24 hours"'], ["A photograph: a fox.", "A photograph: a fox."], ["", ""]]) check("bare " + a, P.bare(a) === b, P.bare(a));
const say = (k, text, sees) => P.messages(P.FORMS[k].about(), text, sees);
let m = say("p", "a fox", true); check("picture", m[0].content.includes("PICTURE RULES") && m[0].content.includes("moss anime") && m[0].content.includes('"ink"') && m[0].content.includes("1024 x 1536") && !/undefined|false|NaN/.test(m[0].content) && m[1].content.endsWith("a fox"), m);
v["p-model"] = v["p-size"] = ""; m = say("p", "a fox", true); check("before the lists are there", !m[0].content.includes('called ""') && !m[0].content.includes("pixels"), m); v["p-model"] = "moss.safetensors"; v["p-size"] = "1024x1024";
page.image = "data:x"; m = say("p", "a fox", true); check("start picture is shown", m[1].content[0].image_url.url === "data:x" && m[0].content.includes("not the change") && !m[0].content.includes("marked"), m);
page.mask = "data:m"; m = say("p", "a fox", false); check("a blind model is told so", typeof m[1].content === "string" && m[0].content.includes("cannot see") && m[0].content.includes("marked"), m);
m = say("f", "waves", true); check("video", m[0].content.includes("VIDEO RULES: more") && m[0].content.includes("7 seconds long.") && !/NaN|undefined|false/.test(m[0].content), m);
page.stills = [{ u: "data:1", at: "first" }, { u: "data:2", at: "time", time: 3 }]; v["f-size"] = "704x1280"; m = say("f", "waves", true); check("video from pictures", m[0].content.includes("upright") && m[0].content.includes("the first frame, the frame at 3 seconds") && m[1].content.length === 3, m);
process.exit(bad ? 1 : 0);
"""
r = subprocess.run([NODE, "-e", JS, os.path.join(HERE, "web", "polish.js")], capture_output=True, text=True, encoding="utf8", timeout=60)
print(r.stdout + r.stderr, end=""); assert r.returncode == 0, "the prompt helper is wrong"; print("all right")
