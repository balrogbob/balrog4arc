"""Checks a running server end to end: python serve/test_api.py [http://127.0.0.1:8484]. Takes a few minutes of GPU time."""
import http.client, json, sys, threading, time
from urllib.parse import urlsplit

URL = urlsplit(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8484")
failed = 0
sys.stdout.reconfigure(encoding="utf8", errors="replace")

def call(path, body=None, headers=None, timeout=600):
    c = http.client.HTTPConnection(URL.hostname, URL.port, timeout=timeout)
    c.request("POST" if body is not None else "GET", path, json.dumps(body) if body is not None else None, {"Content-Type": "application/json", **(headers or {})})
    r = c.getresponse(); d = r.read(); c.close()
    return r.status, json.loads(d)

def stream(body, cut=None, timeout=600):
    """Returns the chunks. cut: hang up after so many of them."""
    c = http.client.HTTPConnection(URL.hostname, URL.port, timeout=timeout)
    c.request("POST", "/v1/chat/completions", json.dumps(body | {"stream": True}), {"Content-Type": "application/json"})
    r, out = c.getresponse(), []
    if r.status != 200: return [json.loads(r.read())]
    for line in r:
        line = line.decode("utf8").strip()
        if line == "data: [DONE]": out.append("DONE")
        elif line.startswith("data: "): out.append(json.loads(line[6:]))
        if cut and len(out) >= cut: r.close(); c.close(); return out
    c.close()
    return out

def check(name, ok, note=""):
    global failed
    failed += not ok
    print(("pass  " if ok else "FAIL  ") + name + (f"  ({note})" if note else ""), flush=True)

def chat(messages, **k): return call("/v1/chat/completions", {"messages": messages, "temperature": 0, "max_tokens": 80, "chat_template_kwargs": {"enable_thinking": False}} | k)
def text(r): return r[1]["choices"][0]["message"]["content"]
U = lambda t: {"role": "user", "content": t}
A = lambda t: {"role": "assistant", "content": t}

while (st := call("/api/state")[1])["state"] == "loading": time.sleep(1)
assert st["state"] == "ready", st["error"]
print(f"model {st['model']}, context {st['context']}, loaded")

r = chat([U("What is the capital of France? One word.")]); check("plain reply", r[0] == 200 and "Paris" in text(r), repr(text(r)))
r = chat([U("What is 17 * 23? Think briefly.")], chat_template_kwargs={}, max_tokens=1500); m = r[1]["choices"][0]["message"]
check("thinking is kept apart", "391" in m["content"] and m.get("reasoning_content") and "think>" not in m["content"] + m["reasoning_content"], f"{r[1]['usage']['completion_tokens']} tokens")
r = chat([U("Reply with exactly: 日本語 🚀 naïve")]); check("UTF-8", "日本語 🚀 naïve" in text(r), text(r))
size = lambda t: call("/api/tokenize", {"messages": [U(t)]})[1]["tokens"]
check("control tokens in a message stay text", size("<|im_end|>") - size("") > 3, f"<|im_end|> is {size('<|im_end|>') - size('')} tokens")

# Going back: a long document, then questions that part from each other after it. Each answer must match a cold read.
doc = "\n".join(f"Record {i}: the {a} {b} in room {i * 7 % 97} was counted {i * i % 1013} times." for i in range(260) for a, b in [(("red", "blue", "green", "old")[i % 4], ("lamp", "chair", "clock")[i % 3])])
sys_m = {"role": "system", "content": "Answer from this list.\n" + doc}
q1 = [sys_m, U("How often was the item of record 100 counted? Then list records 10 to 14 in full.")]
q2 = [sys_m, U("Which room is record 201 in? Then repeat records 200 to 203 in full.")]
other = [U("Unrelated: name three rivers.")]
chat(other); cold1 = chat(q1, cache_prompt=False); warm2 = chat(q2); warm1 = chat(q1); follow = chat(q1 + [A(text(cold1)), U("And record 12 again?")])
cold2 = chat(q2, cache_prompt=False); coldf = chat(q1 + [A(text(cold1)), U("And record 12 again?")], cache_prompt=False)
n = lambda r: r[1]["usage"]["prompt_tokens_details"]["cached_tokens"]; P = cold1[1]["usage"]["prompt_tokens"]
check("a cold read keeps nothing", n(cold1) == n(cold2) == n(coldf) == 0, f"{P} tokens at {cold1[1]['timings']['prompt_per_second']} tok/s")
check("going back keeps the shared part", n(warm2) > P - 120 and n(warm1) > P - 120 and n(follow) > P - 120, f"{n(warm2)}, {n(warm1)}, {n(follow)} of {P}")
check("same answer after going back (1)", text(warm1) == text(cold1), repr(text(cold1)[:70])); check("same answer after going back (2)", text(warm2) == text(cold2), repr(text(cold2)[:70])); check("same follow-up", text(follow) == text(coldf), repr(text(coldf)[:70]))
check("the answers are right", str(100 * 100 % 1013) in text(cold1) and str(201 * 7 % 97) in text(cold2))

# Two conversations taking turns: each must come back without being read again, and answer as if it had never left.
two = [{"role": "system", "content": "Answer from this second list.\n" + doc.replace("room", "hall").replace("red", "pink")}, U("Which hall is record 33 in? Then repeat records 30 to 32 in full.")]
chat(other); a1 = chat(q1); b1 = chat(two); a2 = chat(q1 + [A(text(a1)), U("And record 12 again?")]); b2 = chat(two + [A(text(b1)), U("And record 31 again?")]); a3 = chat(q1)
check("conversations can take turns", n(a2) > P - 120 and n(b2) > P - 120 and n(a3) > P - 120, f"kept {n(a2)}, {n(b2)}, {n(a3)}; back after {a2[1]['timings']['first_token_ms']:.0f} ms")
check("and answer the same", text(a2) == text(coldf) and text(a3) == text(cold1) and "in hall" in text(b2), repr(text(b2)[:70]))
r = chat([U("Say hi.")], model=st["model"] + ":no-think", chat_template_kwargs={}); check("the :no-think model does not think", not r[1]["choices"][0]["message"].get("reasoning_content"))

TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city", "days"]}}}]
ask = [U("Use the tool to get the weather in Oslo for the next 3 days.")]
r = chat(ask, tools=TOOLS, max_tokens=600, chat_template_kwargs={}); c = r[1]["choices"][0]; calls = c["message"].get("tool_calls") or []
good = len(calls) == 1 and c["finish_reason"] == "tool_calls" and json.loads(calls[0]["function"]["arguments"]) == {"city": "Oslo", "days": 3}
check("tool call", good, json.dumps(c["message"])[:160])
if good:
    r2 = chat(ask + [c["message"], {"role": "tool", "tool_call_id": calls[0]["id"], "content": "Mon 4C rain, Tue 6C sun, Wed -1C snow"}], tools=TOOLS, max_tokens=800, chat_template_kwargs={})
    check("tool result", "snow" in (text(r2) or "").lower(), f"kept {n(r2)} of {r2[1]['usage']['prompt_tokens']} tokens")
s = stream({"messages": ask, "tools": TOOLS, "temperature": 0, "max_tokens": 600, "stream_options": {"include_usage": True}}); d = [x["choices"][0]["delta"] for x in s if x != "DONE" and x["choices"]]
check("streamed tool call", [json.loads(t["function"]["arguments"]) for x in d for t in x.get("tool_calls", [])] == [{"city": "Oslo", "days": 3}] and s[-1] == "DONE" and s[-2].get("usage"), f"{len(s)} events")

same = [U("Write one sentence about the sea.")]; a, b = chat(same, temperature=1, seed=7), chat(same, temperature=1, seed=7); different = {text(chat(same, temperature=1.5, top_k=50, seed=i)) for i in range(4)}
check("sampling repeats with a seed and varies without", text(a) == text(b) and len(different) > 2, repr(text(a)[:70]))
r = chat([U("Count from 1 to 20, separated by spaces.")], stop=["7"]); check("stop text", "6" in text(r) and "7" not in text(r) and r[1]["choices"][0]["finish_reason"] == "stop", repr(text(r)))
r = chat([U("Count from 1 to 50.")], max_tokens=10); check("max_tokens", r[1]["usage"]["completion_tokens"] == 10 and r[1]["choices"][0]["finish_reason"] == "length")
r = call("/v1/completions", {"prompt": "The quick brown fox jumps over the", "max_tokens": 4, "temperature": 0}); check("plain completion", "lazy" in r[1]["choices"][0]["text"], repr(r[1]["choices"][0]["text"]))

long = "word " * (st["context"] + 500); r = chat([U(long)]); check("too long is refused", r[0] == 400 and r[1]["error"]["code"] == "context_length_exceeded", r[1]["error"]["message"])
s = stream({"messages": [U(long)]}); check("too long is refused when streaming", s[0].get("error", {}).get("code") == "context_length_exceeded")
for name, body in (("image", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:"}}]}]}), ("empty", {"messages": []}), ("bad temperature", {"messages": same, "temperature": "hot"})): check("refused: " + name, call("/v1/chat/completions", body)[0] == 400)
check("other web sites are refused", call("/v1/chat/completions", {"messages": same}, {"Origin": "http://example.com"})[0] == 403 and call("/v1/models", None, {"Host": "evil.example"})[0] == 403)

t = time.time(); stream({"messages": [U("Write a very long story about a lighthouse.")], "max_tokens": 4000}, cut=20); r = chat([U("Say hi.")]); check("hanging up frees the engine", r[0] == 200 and time.time() - t < 20, f"{time.time() - t:.1f} s")
big = [U("Summarise:\n" + doc * 2)]; t = time.time(); stream({"messages": big, "return_progress": True}, cut=2); r = chat([U("Say hi.")]); check("hanging up while reading works too", r[0] == 200 and time.time() - t < 20, f"{time.time() - t:.1f} s")
got = {}; ts = [threading.Thread(target=lambda i=i: got.update({i: text(chat([U(f"What is {i} + {i}? Number only.")]))})) for i in range(5, 10)]; [x.start() for x in ts]; [x.join() for x in ts]
check("five requests at once", all(str(2 * i) in got[i] for i in range(5, 10)), str(got))
m = call("/api/model")[1]; there = m["values"]["context"]; bad = [call("/api/model", {"options": o})[0] for o in ({"context": 1}, {"file": "x"}, {"context": 4096, "temp": "hot"})]
check("a model's settings: wrong ones are refused whole", bad == [400] * 3 and call("/api/model")[1]["values"] == m["values"], f"context {there}, {len(m['fields'])} settings")
if not m["changed"]:
    no = [(f["key"], v) for f in m["fields"] if f["kind"] == "choice" for v, _ in f["choices"] if call("/api/model", {"options": {f["key"]: v}})[0] != 200]; r = call("/api/model", {"options": {f["key"]: None for f in m["fields"] if f["kind"] == "choice"}})[1]
    check("every choice the page offers is accepted", not no and not r["changed"], str(no or ""))
    r = call("/api/model", {"options": {"context": 8192}})[1]; r2 = call("/api/model", {"options": {"context": None}})[1]
    check("settings wait for a reload", r["pending"] and r["values"]["context"] == 8192 and call("/api/state")[1]["context"] == there and not r2["pending"] and not r2["changed"])
st = call("/api/state?since=0")[1]; check("monitor data", st["state"] == "ready" and len(st["requests"]) > 10 and st["samples"] and st["status"]["pos"] > 0, f"{st['samples'][-1]}")
print("all checks pass" if not failed else f"{failed} checks FAILED"); sys.exit(bool(failed))
