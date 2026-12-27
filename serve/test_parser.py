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
# Pictures in tool results: as they are where the template takes them, otherwise in a message after them
good = s.compile_template("{% for m in messages %}<{{ m.role }}>{% if m.content is string %}{{ m.content }}{% else %}{% for x in m.content %}{{ '<IMG>' if x.type == 'image' else x.text }}{% endfor %}{% endif %}{% endfor %}")
poor = s.compile_template("{% for m in messages %}<{{ m.role }}>{% if m.content is string %}{{ m.content }}{% elif m.role == 'tool' %}{{ m.content | tojson }}{% else %}{% for x in m.content %}{{ '<IMG>' if x.type == 'image' else x.text }}{% endfor %}{% endif %}{% endfor %}")
assert s.can_think("{% if enable_thinking %}<think>{% endif %}") and not s.can_think("<|im_start|>assistant\n")  # an answer must not be taken for thinking
assert s.tools_show(lambda m: good.render(messages=m)) and not s.tools_show(lambda m: poor.render(messages=m))
class Eyes:
    def image(self, url, hint): self.got = getattr(self, "got", []) + [url]; return [{"type": "image"}]
data = "data:image/png;base64,QUJD"; eyes = Eyes()
told = s.clean_messages([{"role": "user", "content": "x"}, {"role": "tool", "content": [{"type": "text", "text": "one"}, {"type": "image_url", "image_url": {"url": data}}]}, {"role": "tool", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}}, {"type": "image", "data": "QUJD", "mimeType": "image/png"}]}, {"role": "user", "content": "y"}], eyes)
assert eyes.got == [data] * 3
moved = s.pictures_after(told); assert [m["role"] for m in moved] == ["user", "tool", "tool", "user", "user"] and len(moved[3]["content"]) == 4 and moved[1]["content"] == "one", moved
for bad in ([], [{"role": "x"}], [{"role": "user", "content": [{"type": "image_url"}]}], [{"role": "system", "content": "only"}]):
    try: s.clean_messages(bad)
    except s.ApiError as x: assert x.status == 400
    else: raise AssertionError(bad)
# Inkling
U = "\uf8ff"
def ink(text, want, **k):
    for step in range(1, len(text) + 1):
        p, got = s.InkParser(k.get("tools", TOOLS), k.get("stops", ()), k.get("raw", False)), {"reasoning": "", "content": "", "call": []}
        for a, v in [x for i in range(0, len(text), step) for x in p.feed(text[i:i + step])] + p.feed("", True):
            if a == "call": got[a].append((v["function"]["name"], json.loads(v["function"]["arguments"])))
            else: got[a] += v
        assert tuple(got.values()) == want, (step, got, want)
said = f"{U}<|message_model|>{U}<|content_thinking|>a <|b|> c{U}<|end_message|>{U}<|message_model|>{U}<|content_text|>Hi.\n{U}<|end_message|>"
one = f'{U}<|message_model|>write{U}<|content_invoke_tool_json|>{{"name":"write","args":{{"path":"x","n":5}}}}'
ink(said + one + f"{U}<|end_message|>", ("a <|b|> c", "Hi.\n", [("write", {"path": "x", "n": 5})]))
ink(said + one[:-6], ("a <|b|> c", "Hi.\n" + one[one.index("{"):-6], []))                             # cut off: never run
ink(said + one, ("a <|b|> c", "Hi.\n" + one[one.index("{"):], []), tools=[])                          # no such tool
ink(said, ("a <|b|> c", "H", []), stops=["i."])
ink(f"x{U}<|end_message|>y", ("", "xy", []), raw=True)
# Mistral
def mis(text, want, **k):
    for step in range(1, len(text) + 1):
        p, got = s.MistralParser(k.get("tools", TOOLS), k.get("stops", ())), {"reasoning": "", "content": "", "call": []}
        for a, v in [x for i in range(0, len(text), step) for x in p.feed(text[i:i + step])] + p.feed("", True):
            if a == "call": got[a].append((v["function"]["name"], json.loads(v["function"]["arguments"])))
            else: got[a] += v
        assert tuple(got.values()) == want, (step, got, want)
said, one = f"{U}[THINK]a [INST] <b>{U}[/THINK]Hi [x].\n", f'{U}[TOOL_CALLS]write{U}[ARGS]{{"path": "x", "n": 5}}'
mis(said, ("a [INST] <b>", "Hi [x].\n", []))
mis(said + one + one, ("a [INST] <b>", "Hi [x].\n", [("write", {"path": "x", "n": 5})] * 2))
mis(said + one[:-3], ("a [INST] <b>", 'Hi [x].\nwrite{"path": "x", "n":', []))  # cut off: never run
mis(said + one, ("a [INST] <b>", 'Hi [x].\nwrite{"path": "x", "n": 5}', []), tools=[])  # no such tool
mis(said, ("a [INST] <b>", "Hi", []), stops=[" [x"])
assert s.plain({"a": ["[INST] <s> [1] a < b </s>"]}, True) == {"a": [f"[{U}INST] <{U}s> [1] a < b <{U}/s>"]}
# Muse-Glimmer
def muse(text, want, **k):
    for step in range(1, len(text) + 1):
        p, got = s.MuseParser(k.get("tools", TOOLS), k.get("stops", ()), k.get("raw", False), k.get("opened", False)), {"reasoning": "", "content": "", "call": []}
        for a, v in [x for i in range(0, len(text), step) for x in p.feed(text[i:i + step])] + p.feed("", True):
            if a == "call": got[a].append((v["index"], v["function"]["name"], json.loads(v["function"]["arguments"])))
            else: got[a] += v
        assert tuple(got.values()) == want, (step, got, want)
START, MSG, EOM = f"{U}<|start|>assistant", f"{U}<|message|>", f"{U}<|eom|>"
one = '<atem:function_calls>\n<atem:invoke name="write">\n<atem:parameter name="path">a </atem:parameter> "b"\n</atem:parameter>\n<atem:parameter name="n">5</atem:parameter>\n</atem:invoke>\n</atem:function_calls>'
did = {"path": 'a </atem:parameter> "b"\n', "n": 5}
said = f" to=self{MSG}a <|b|> {one[:30]}{EOM}{START} to=commentary{MSG}I look.{EOM}"
think = f"a <|b|> {one[:30]}"
muse(said + f"{START} to=write{MSG}{one}{EOM}{START} to=write{MSG}{one}", (think, "I look.", [(0, "write", did), (1, "write", did)]))
muse(said + f"{START} to=user{MSG}Done.", (think, "I look.\n\nDone.", []))
muse(said + f"{START} to=self{MSG}more{EOM}", (think + "\n\nmore", "I look.", []))
muse(said + f"{START} to=write{MSG}{one[:-50]}", (think, "I look." + one[:-50], []))  # cut off: never run
muse(said + f"{START} to=write{MSG}{one}", (think, "I look." + one, []), tools=[])    # no such tool
muse(f" to=user{MSG}Now: {one}", ("", "Now: ", [(0, "write", did)]))                    # a call inside a message for the reader
muse("Hi. a < b", ("", "Hi. a < b", []), opened=True)
muse(f" to=user{MSG}one STOP two", ("", "one ", []), stops=["STOP"])
muse(f"x{EOM}y", ("", "xy", []), raw=True)
# DeepSeek V4
D = "\uff5cDSML\uff5c"
def dsml(text, want, **k):
    for step in range(1, len(text) + 1):
        p, got = s.DsmlParser(True, k.get("tools", TOOLS), k.get("stops", ())), {"reasoning": "", "content": "", "call": []}
        for a, v in [x for i in range(0, len(text), step) for x in p.feed(text[i:i + step])] + p.feed("", True):
            if a == "call": got[a].append((v["function"]["name"], json.loads(v["function"]["arguments"])))
            else: got[a] += v
        assert tuple(got.values()) == want, (step, got, want)
one = f'<{D}invoke name="write">\n<{D}parameter name="path" string="true">12 </b>\n</{D}parameter>\n<{D}parameter name="n" string="false">5</{D}parameter>\n<{D}parameter name="l" string="false">[1, "x"]</{D}parameter>\n</{D}invoke>\n'
got = ("write", {"path": "12 </b>\n", "n": 5, "l": [1, "x"]})
dsml(f"a < b</think>Hi.\n\n<{D}tool_calls>\n{one}{one}</{D}tool_calls>", ("a < b", "Hi.", [got, got]))
dsml(f"a</think><{D}tool_calls>\n<{D}invoke name=\"write\">\n</{D}invoke>\n</{D}tool_calls>", ("a", "", [("write", {})]))
dsml(f"a</think>Hi <{D}tool_calls>\n{one[:-9]}", ("a", "Hi(The call of the tool write was not finished.)", []))  # cut off: never run
dsml(f"a</think>b c.</think>\n\n<{D}tool_calls>\n{one}</{D}tool_calls>", ("a\n\nb c.", "", [got]))  # it often closes its thinking twice
dsml("<think>a</think>b</think>c</think>Hi.", ("a\n\nb\n\nc", "Hi.", []))
dsml("a</think>" + "word " * 100 + "</think>\nend", ("a", "word " * 99 + "word\nend", []))  # too late to have been thinking: only the tag goes
dsml(f"a</think>Hi.</{D}parameter>\n</{D}invoke>", ("a", "Hi.", []))
dsml("a</think>Hi <think>b</think>you", ("ab", "Hiyou", []), stops=["zz"])
dsml("a</think>Hi zz you", ("a", "Hi ", []), stops=["zz"])
dsml("a</think>Hi", ("a", "Hi", []), tools=[])
block = f"<{D}tool_calls>\n{one}</{D}tool_calls>"
dsml(f"a</think>Hi.\n\n{block}\n\n{block}\n\n{block}", ("a", "Hi.", [got]))  # the end of the block is the end of the turn
dsml(f"a</think>{block}\n\nAnd more.", ("a", "", [got]))
for after, stopped in (("\n", False), ("\n\n<" + D + "tool_calls>", True), (" more", True)):  # a turn that ends by itself is left to do so
    p = s.DsmlParser(True, TOOLS, ()); p.feed("a</think>" + block + after); assert p.stopped == stopped, (after, p.stopped)
assert D not in s.plain(f"<{D}invoke>") and s.plain(f"<{D}invoke>").replace(U, "") == f"<{D}invoke>"
# Ling and Hy4
def arg(text, want, tail, **k):
    for step in range(1, len(text) + 1):
        p, got = s.ArgParser(True, k.get("tools", TOOLS), k.get("stops", ()), tail), {"reasoning": "", "content": "", "call": []}
        for a, v in [x for i in range(0, len(text), step) for x in p.feed(text[i:i + step])] + p.feed("", True):
            if a == "call": got[a].append((v["function"]["name"], json.loads(v["function"]["arguments"])))
            else: got[a] += v
        assert tuple(got.values()) == want, (step, got, want)
one = "<tool_call>write\n<arg_key>path</arg_key>\n<arg_value>x < y</arg_value>\n<arg_key>n</arg_key>\n<arg_value>5</arg_value>\n</tool_call>"
arg("a <b></think>\nHi.\n" + one + "\n" + one, ("a <b>", "Hi.", [("write", {"path": "x < y", "n": 5})] * 2), "")
arg("a</think>" + one[:-3], ("a", one[:-3], []), "")  # cut off: never run
arg("a</think>Hi" + one, ("a", "Hi" + one, []), "", tools=[])  # no such tool
two = one.replace("\n", "").replace("tool_call>", "tool_call:opensource>").replace("arg_key>", "arg_key:opensource>").replace("arg_value>", "arg_value:opensource>")
arg("a</think>b</think:opensource>Hi.<tool_calls:opensource>" + two * 2 + "</tool_calls:opensource>", ("a</think>b", "Hi.", [("write", {"path": "x < y", "n": 5})] * 2), ":opensource")
assert s.plain("<role> <\uff5chy_end:opensource\uff5c> </role> <roles>") == f"<{U}role> <{U}\uff5chy_end:opensource\uff5c> <{U}/role> <roles>"
raw = 'Hm.\n</think>\n\nOn it.\n<tool_call>\n{"name": "write", "arguments": {"path": "a } b", "n": 5}}\n</tool_call>\n<tool_call>\n{"name": "write", "arguments": {}}\n</tool_call>'
def by_json(raw, step):
    p = s.JsonParser(True, TOOLS, ()); return [x for i in range(0, len(raw), step) for x in p.feed(raw[i:i + step])] + p.feed("", True)
for step in range(1, len(raw) + 1):
    got = by_json(raw, step); assert [(v["index"], v["function"]["name"], json.loads(v["function"]["arguments"])) for k, v in got if k == "call"] == [(0, "write", {"path": "a } b", "n": 5}), (1, "write", {})] and "".join(v for k, v in got if k == "content") == "On it.", (step, got)
for bad in (raw[:90], '</think><tool_call>\n{"name": 5}\n</tool_call>', '</think><tool_call>\n{"name": "write", "arguments": {"path": oops}}\n</tool_call>'): assert not [1 for k, v in by_json(bad, 7) if k == "call"], bad  # cut off or damaged: never run
t = s.compile_template("{% for m in messages %}{% generation %}{{ m.a | tojson(sort_keys=true, separators=(',', ':')) }}{% endgeneration %}{% endfor %}")
assert t.render(messages=[{"a": {"b": 1, "a": 2}}]) == '{"a":2,"b":1}'
# a reply that went in circles, cut back to the first copy: it must end in the same words, or stay as it is
cut, plan, turn = s.App.unrepeat, "<think>\nFirst a plan.\n", "We should check the third case again, because the sum may be wrong there. Let me go over it step by step once more. "
assert cut(plan + turn * 20) == plan + turn
assert cut(plan + turn + "</think>" + turn * 9).startswith(plan + turn + "</think>" + turn[:80])  # what was thought is not a copy of the answer
assert cut("short") == "short" and cut(plan + turn * 5 + "and now for something that never came before in it")[-20:] == "ver came before in it"[-20:]
assert cut("a <tool_call>\n<function=f>\n" * 30) == "a <tool_call>\n<function=f>\n" * 30  # not across tool calls
print("parser: all checks pass")
