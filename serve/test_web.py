"""Checks the web tools without the internet: python serve/test_web.py"""
import gzip, http.server, pathlib, sys, threading
sys.path.insert(0, str(pathlib.Path(__file__).parent)); sys.stdout.reconfigure(encoding="utf8", errors="replace")
import web_reach as W
from workspace import ToolError
failed = 0


def check(what, ok, more=""):
    global failed; failed += not ok
    print("pass " if ok else "FAIL ", what, f" ({more})" if more or not ok else "")


def refused(f, *a):
    try: return f"no error: {f(*a)!r}"[:200]
    except ToolError as x: return x


# 1. Only the public internet
for host in ("127.0.0.1", "localhost", "10.0.0.5", "172.16.3.1", "169.254.169.254", "100.64.0.1", "0.0.0.0", "::1", "fe80::1", "fd00::1", "::ffff:127.0.0.1", "64:ff9b::7f00:1", "2002:7f00:1::", "224.0.0.1", "2130706433", "0x7f.1"):
    x = refused(W.public, host, 80); check(f"{host} is refused", isinstance(x, ToolError), "" if isinstance(x, ToolError) else x)
check("a public address is not", W.public("1.1.1.1", 443) == ["1.1.1.1"])
real = W.socket.getaddrinfo
W.socket.getaddrinfo = lambda *a, **k: [(2, 1, 6, "", ("1.1.1.1", 80)), (2, 1, 6, "", ("127.0.0.1", 80))]
check("a name with one inner address is refused", isinstance(refused(W.public, "two.example", 80), ToolError)); W.socket.getaddrinfo = real
for url in ("file:///C:/Windows/win.ini", "ftp://example.com/", "https://", "https://me:secret@example.com/", "http://[::1", "http://127.0.0.1:8484/api/state", "http://example.com:99999/"):
    check(f"{url} is refused", isinstance(refused(W.load, url), ToolError))

# 2. A real connection, with the check of the address switched off for a server of our own only
asked = []
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        asked.append(self.path); p = self.path
        if p == "/in": self.send_response(302); self.send_header("Location", "http://127.0.0.1:1/secret"); self.end_headers(); return
        if p == "/round": self.send_response(302); self.send_header("Location", "/round"); self.end_headers(); return
        b = {"/bomb": gzip.compress(bytes(50 << 20)), "/zip": gzip.compress("<title>Zip</title><p>grüße".encode())}.get(p, "<p>plain".encode())
        self.send_response(404 if p == "/none" else 200); self.send_header("Content-Type", "text/html; charset=utf-8")
        if p in ("/bomb", "/zip"): self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=s.serve_forever, daemon=True).start(); port = s.server_port
strict = W.public; W.public = lambda host, p: ["127.0.0.1"] if (host, p) == ("site.example", port) else strict(host, p); site = f"http://site.example:{port}"; w = W.Web()
check("a compressed page", "grüße" in w.fetch({"url": site + "/zip"}, lambda: False))
check("a compression bomb stays small", len(W.load(site + "/bomb")[3]) <= W.MOST)
check("a redirect into the network is refused", "not on the public" in str(refused(W.load, site + "/in")))
check("redirects in a circle end", "redirect" in str(refused(W.load, site + "/round")))
check("an error page is an error", "404" in str(refused(w.fetch, {"url": site + "/none"}, lambda: False)))
check("odd signs in the address", W.load(site + "/a b/ü?q=x y&z=ä")[1] == 200 and asked[-1] == "/a%20b/%C3%BC?q=x%20y&z=%C3%A4", asked[-1])
check("stop", "stopped" in str(refused(W.load, site + "/x", None, lambda: True))); s.shutdown()

# 3. HTML to Markdown
p = W.Page("https://a.example/docs/"); p.feed("""<html><head><title> My  page </title><style>x{}</style><script>var a="<p>no</p>"</script></head><body><nav><ul><li><a href=/>Home</a></ul></nav>
<main><h1>Big <em>news</em></h1><p>One <b>two</b> &amp; <a href="../x?a=1&amp;b=2">a link</a>, <a href="javascript:alert(1)">bad</a>.<br>Next</p><div hidden>HIDDEN</div>
<ul><li>a<ul><li>b</li></ul></li><li>c</li></ul><ol><li>x<li>y</ol><table><tr><th>N<th>V</tr><tr><td>1|2<td><p>q</p></tr></table><pre><code>if x:
    y  =  1

z</code></pre><img alt="A cat" src=c.png><p>""" + "long text " * 50 + """</main><footer>FOOT</footer></body></html>"""); t = p.text()
for what, ok in {"title": p.title.strip() == "My  page", "heading": "# Big news" in t, "bold and link": "One **two** & [a link](/x?a=1&b=2), bad." in t, "line break": "\nNext" in t, "nested list": "- a\n  - b\n- c" in t, "numbers": "1. x\n2. y" in t, "table": "| N | V |\n|---|---|\n| 1\\|2 | q |" in t, "code keeps its spaces": "```\nif x:\n    y  =  1\n\nz\n```" in t, "picture": "[picture: A cat]" in t, "nothing hidden": not any(x in t for x in ("HIDDEN", "FOOT", "Home", "var a", "javascript"))}.items(): check(what, ok, "" if ok else t[:700])
q = W.Page("https://a.example/"); q.feed("<div>" * 5000 + "deep</p></b></table><a href='http://[bad'>x</a><td>cell"); check("broken HTML", "deep" in q.text() and "cell" in "".join(q.out))

# 4. Parts, kinds of files and searching, with a loader of our own
loads = []
def fake(url, form=None, gone=None):
    loads.append((url, form))
    if "lite.duck" in url: return url, *answer
    return url, 200, *{"https://t/long": ("text/plain", b"x" * 30000), "https://t/pdf": ("application/pdf", b"%PDF"), "https://t/json": ("application/json", b'{"a": 1}'), "https://t/old": ("text/html; charset=iso-8859-1", b"<p>caf\xe9")}[url]
w = W.Web(fake); go = lambda **a: w.fetch(a, lambda: False)
a, b, c = go(url="t/long"), go(url="t/long", part=2), go(url="https://t/long", part=3)
check("parts", a.count("x") >= 12000 and "Part 1 of 3" in a and "part 2]" in a and "Go on" not in c and len(loads) == 1, f"{len(loads)} load"); check("no part 4", isinstance(refused(w.fetch, {"url": "t/long", "part": 4}, None), ToolError))
check("JSON", '{"a": 1}' in go(url="t/json")); check("a PDF is refused", "application/pdf" in str(refused(w.fetch, {"url": "t/pdf"}, None))); check("old letters", "café" in go(url="t/old"))
answer = (200, "text/html; charset=utf-8", b"""<table><tr><td>1.</td><td><a rel="nofollow" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.example%2Fa%3Fb%3D1&rut=x" class='result-link'>The <b>first</b></a></td></tr><tr><td class='result-snippet'>Some <b>words</b>
 here</td></tr><tr><td><a class="result-link" href="https://two.example/">Two</a></td></tr></table>""")
r = w.search({"query": "a b"}, lambda: False); check("search", "1. The first\n   https://docs.example/a?b=1\n   Some words here" in r and "2. Two\n   https://two.example/" in r and loads[-1][1] == b"q=a+b", r if "1. The first" not in r else "")
answer = (202, "text/html", b"<form id=anomaly-modal>"); w.last = 0; check("DuckDuckGo's check is an error, and not worked around", "person" in str(refused(w.search, {"query": "a"}, lambda: False)))
check("wrong arguments", all(isinstance(refused(w.call, n, x), ToolError) for n, x in (("web_search", {}), ("web_search", {"query": "a", "results": "b"}), ("web_fetch", {"url": 3}), ("web_fetch", {"url": "a", "part": 0}), ("other", {}))))
print(f"{failed} failed" if failed else "all right"); sys.exit(failed > 0)
