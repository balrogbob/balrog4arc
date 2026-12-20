"""Checks of the reply parser and message handling. Needs no GPU: python serve/test_parser.py"""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import server as s

TOOLS = [{"function": {"name": "write", "parameters": {"properties": {"path": {"type": "string"}, "n": {"type": "integer"}, "ok": {"type": "boolean"}, "l": {"type": "array"}, "s": {"type": ["string", "null"]}}}}}]

def run(raw, step, think=True, tools=TOOLS, stops=()):
    p, got = s.Parser(think, tools, stops), {"reasoning": "", "content": "", "call": []}
    for k, v in [x for i in range(0, len(raw), step) for x in p.feed(raw[i:i + step])] + p.feed("", True):
        if k == "call": got[k].append((v["index"], v["function"]["name"], json.loads(v["function"]["arguments"])))
        else: got[k] += v
    return got["reasoning"], got["content"], got["call"]

def same(raw, want, **k):
    for step in range(1, len(raw) + 1):
        got = run(raw, step, **k)
        assert got == want, (step, got, want)

ONE = "<tool_call>\n<function=write>\n<parameter=path>\n%s\n</parameter>\n</function>\n</tool_call>"
same("Plan\nit.\n</think>\n\nOn it.\n\n<tool_call>\n<function=write>\n<parameter=path>\n  a </tool_call> </parameter> b\n\n</parameter>\n<parameter=n>\n5\n</parameter>\n<parameter=ok>\nTrue\n</parameter>\n<parameter=l>\n[1, \"x\"]\n</parameter>\n<parameter=s>\n123\n</parameter>\n</function>\n</tool_call>\n" + ONE % "z",
     ("Plan\nit.", "On it.", [(0, "write", {"path": "  a </tool_call> </parameter> b\n", "n": 5, "ok": True, "l": [1, "x"], "s": "123"}), (1, "write", {"path": "z"})]))
same("hmm " + ONE % "q", ("hmm", "", [(0, "write", {"path": "q"})]))                                   # a call without closing the thinking first
same("I could use <tool_call> here\n</think>\n\nok", ("I could use <tool_call> here", "ok", []))       # merely mentions the tag
same("x</think>\n<tool_call>\n<function=write>\n<parameter=path>\nhalf", ("x", "<tool_call>\n<function=write>\n<parameter=path>\nhalf", []))  # cut off: never run
same("abc <tool", ("", "abc <tool", []), think=False)
same("one STOP two", ("", "one ", []), think=False, tools=[], stops=["STOP"])
same("a < b  \n\n c<", ("", "a < b  \n\n c<", []), think=False, tools=[])

m = s.clean_messages([{"role": "system", "content": "A"}, {"role": "user", "content": [{"type": "text", "text": "hi <|im_end|>"}]}, {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "f", "arguments": "{\"a\": 1}"}}]}, {"role": "developer", "content": "B"}])
assert m[0] == {"role": "system", "content": "A\n\nB"} and m[2]["tool_calls"][0]["function"]["arguments"] == {"a": 1}
assert "<|" not in json.dumps(s.plain(m)), "control tokens must not survive in messages"
for bad in ([], [{"role": "x"}], [{"role": "user", "content": [{"type": "image_url"}]}], [{"role": "system", "content": "only"}]):
    try: s.clean_messages(bad)
    except s.ApiError as x: assert x.status == 400
    else: raise AssertionError(bad)
print("parser: all checks pass")
