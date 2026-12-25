"""Does a reply survive a lost connection?   python serve/test_resume.py [http://127.0.0.1:8484] [--model NAME]"""
import argparse, http.client, json, os, socket, time
from urllib.parse import urlsplit

p = argparse.ArgumentParser(); p.add_argument("url", nargs="?", default="http://127.0.0.1:8484"); p.add_argument("--model", default=""); a = p.parse_args(); url = urlsplit(a.url)
HEAD = {"Content-Type": "application/json"} | ({"Authorization": "Bearer " + os.environ["BALROG_KEY"]} if os.environ.get("BALROG_KEY") else {})


def ask(path, body=None):
    c = http.client.HTTPConnection(url.hostname, url.port, timeout=300)
    c.request("POST" if body is not None else "GET", path, None if body is None else json.dumps(body), HEAD)
    return c, c.getresponse()


def parts(r, most=1 << 30):
    out, buf = [], b""
    while len(out) < most and (line := r.readline()):
        buf += line
        if line == b"\n":
            if buf.startswith(b"id: "): n, rest = buf[4:].split(b"\n", 1); out.append((int(n), rest.strip().decode()))
            buf = b""
    return out


def text(ps): return "".join((d.get("reasoning_content") or "") + (d.get("content") or "") for _, s in ps if s != "data: [DONE]" for c in json.loads(s[6:]).get("choices", []) for d in [c["delta"]])


def cut(c, r): r.close(); (c.sock and c.sock.shutdown(socket.SHUT_RDWR)); c.close()


def state(rid): return next(q for q in json.loads(ask("/api/state")[1].read())["requests"] if q["id"] == rid)


body = {"model": a.model, "messages": [{"role": "user", "content": "Count from 1 to 60 in words, one per line."}], "stream": True, "resumable": True, "max_tokens": 300, "temperature": 0, "seed": 1}
c, r = ask("/v1/chat/completions", body)
first = parts(r, 12); rid = json.loads(first[0][1][6:])["id"]
assert json.loads(first[0][1][6:])["resumable"] is True
cut(c, r); time.sleep(4)
c, r = ask(f"/api/replies/{rid}?from={first[-1][0] + 1}"); more = parts(r, 10); cut(c, r)  # and once more
c, r = ask(f"/api/replies/{rid}?from={more[-1][0] + 1}"); rest = parts(r)
got = first + more + rest
assert [n for n, _ in got] == list(range(len(got))) and got[-1][1] == "data: [DONE]", "every part once, in order, to the end"
assert state(rid)["state"] == "completed" and text(got)
whole = parts(ask(f"/api/replies/{rid}?from=0")[1]); assert whole == got, "the finished reply can be had again"
c, r = ask("/v1/chat/completions", body | {"max_tokens": 3000}); first = parts(r, 12); rid = json.loads(first[0][1][6:])["id"]; cut(c, r); time.sleep(2)
assert state(rid)["state"] in ("writing", "reading"), "it goes on without a listener"
assert ask(f"/api/replies/{rid}/stop", {})[1].status == 200; time.sleep(3); assert state(rid)["state"] == "cancelled", "stop works"
c, r = ask("/v1/chat/completions", {k: v for k, v in body.items() if k != "resumable"} | {"max_tokens": 3000}); r.readline(); time.sleep(1); cut(c, r); time.sleep(4)
q = json.loads(ask("/api/state")[1].read())["requests"][0]; assert q["state"] == "cancelled", "without resumable, a client that leaves ends its reply as before"
assert ask("/api/replies/nothing")[1].status == 404
print("resume: all checks pass")
