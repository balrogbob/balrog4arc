"""Checks of memory.py without a model: python serve/test_memory.py"""
import copy, os, pathlib, random, sys, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import memory

ROOM, asked = 6000, []


def size(messages): return sum(len(memory.canon(m)) for m in messages) // 4


def write(messages, question):
    """A model that notes every line with FACT in it."""
    assert size(messages) <= ROOM + 1100, "what is noted down must fit once more"
    asked.append(copy.deepcopy(messages))
    yield
    out = ["STATE: building the parser; the tests come next"]
    for m in messages:
        for line in memory.words_of(m).split("\n"):
            if line.startswith("FACT "): out.append(f"- {'U' if m['role'] == 'user' else 'T' if m['role'] == 'tool' else 'A'} | {line[5:]} | extra word")
    return "\n".join(out)


def run(mem, messages, room=ROOM, goal=None):
    g = mem.prepare({"messages": copy.deepcopy(messages)}, size, write, room, goal)
    while True:
        try: next(g)
        except StopIteration as x: return x.value


def common(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]: n += 1
    return n


def filler(rnd, n): return " ".join(rnd.choice("river stone lamp cloud paper garden window bridge silver engine forest signal harbor winter ladder copper".split()) for _ in range(n))


def main():
    rnd = random.Random(1)
    with tempfile.TemporaryDirectory() as d:
        mem = memory.Memory(d)
        talk = [{"role": "system", "content": "You help."}, {"role": "user", "content": "Hello.\nFACT The staging port of svc-auth is 7443"}]
        out, did = run(mem, talk)
        assert out == talk and not did["dropped"] and not os.listdir(d), "a short conversation stays as it is, and nothing is stored"
        before, views, steps = None, [], 0
        for i in range(60):
            talk += [{"role": "assistant", "content": f"Reply {i}. " + filler(rnd, 60)}, {"role": "user", "content": f"Step {i}: " + filler(rnd, 60) + (f"\nFACT The locker code of person{i} is {1000 + i}" if i % 5 == 0 else "")}]
            out, did = run(mem, talk)
            assert size(out) <= ROOM + memory.Memory.LETTERS // 4 + 60, size(out)
            again, _ = run(memory.Memory(d), talk)
            assert again == out, "the same request gives the same prompt, also after a restart"
            if before:
                steps += common(before, out) < len(before)  # a cut: the prompt starts anew
            assert out[-1]["content"].startswith(talk[-1]["content"][:20])
            before = out
        assert 2 <= steps <= 8, f"{steps} cuts"
        talk += [{"role": "assistant", "content": "Fine."}, {"role": "user", "content": "What was the staging port of svc-auth?"}]
        out, did = run(mem, talk)
        assert "7443" in out[-1]["content"] and did["recalled"], out[-1]
        talk += [{"role": "assistant", "content": "7443."}, {"role": "user", "content": "And the locker code of person10?"}]
        out2, _ = run(mem, talk)
        assert "1010" in out2[-1]["content"] and out2[:len(out)] == out, "what was brought back stays where it was"
        side = talk[:3] + [{"role": "user", "content": "Another way. " + filler(rnd, 50)}] + talk[4:]  # changed near the start: another conversation from there on
        out3, _ = run(mem, side)
        assert "Another way" in str(asked[-1]) or "Another way" in str(out3) or any("Another way" in str(a) for a in asked), "a branch gets notes of its own"
        other = [talk[0], {"role": "user", "content": "What is the staging port of svc-auth?"}]
        assert run(mem, other)[0] == other, "another conversation sees nothing"

        # Written ahead: at three quarters of the room, after a reply; the next request then finds its notes and asks for none
        early = [{"role": "user", "content": "Begin.\nFACT The kiln in hall 4 runs at 1180 degrees"}]
        while size(early) < 0.8 * ROOM: early += [{"role": "assistant", "content": filler(rnd, 60)}, {"role": "user", "content": filler(rnd, 60)}]
        early += [{"role": "assistant", "content": "Done."}]
        assert not run(mem, early[:-1])[1]["dropped"], "it still fits"
        ready, did = run(mem, early, goal=int(0.75 * ROOM))
        assert did["dropped"] and did["facts"] and size(ready) <= 0.75 * ROOM, did
        n = len(asked)
        out, did = run(mem, early + [{"role": "user", "content": "How hot is the kiln in hall 4?"}])
        assert len(asked) == n and out[:len(ready)] == ready and "1180" in str(out), "the next request goes on from what was made ready"

        # An agent: one request, then only tool work
        job = [{"role": "user", "content": "Move the parser to C++.\nFACT Never touch legacy.py"}]
        for i in range(40):
            job += [{"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "read_file", "arguments": f'{{"path": "src/part{i}.py"}}'}}]},
                    {"role": "tool", "tool_call_id": f"c{i}", "content": f"def handler_{i}(): return {i * 37}\n" + filler(rnd, 150)}]
            out, did = run(mem, job)
            for k, m in enumerate(out):
                if m["role"] == "tool": assert any(c["id"] == m["tool_call_id"] for p in out[:k] for c in p.get("tool_calls", [])), "a result without its call"
            assert out[0]["role"] == "user" and all(a["role"] != "user" or b["role"] != "user" for a, b in zip(out, out[1:]))
        assert did["dropped"] and "Never touch legacy.py" in out[0]["content"] and "Move the parser" in out[0]["content"], out[0]["content"][:600]
        job += [{"role": "assistant", "content": "Done."}, {"role": "user", "content": "What did handler_3 return?"}]
        assert "111" in run(mem, job)[0][-1]["content"]
        assert not any("handler_39(" in str(x["text"]) for x in mem.store(job).items(memory.chain(job))), "what is still in sight is not stored"

        # A conversation that is already far too long when it first comes
        long = [{"role": "user", "content": "Read this.\nFACT The code word is heliotrope"}]
        for i in range(80): long += [{"role": "assistant", "content": filler(rnd, 80)}, {"role": "user", "content": filler(rnd, 80)}]
        long += [{"role": "assistant", "content": "Yes?"}, {"role": "user", "content": "What is the code word?"}]
        out, did = run(mem, long)
        assert "heliotrope" in out[-1]["content"] and size(out) < ROOM + 1200

        # Room: facts of tools go before those of the user
        s = memory.Store(os.path.join(d, "x.json"), 1)
        items = [{"kind": "fact", "src": "T" if i % 2 else "U", "text": f"fact number {i} " + "x" * 80, "keys": "", "at": i} for i in range(20)]
        s.cuts["h"] = {"at": 0, "items": items, "note": ""}
        s.shrink(["h"])
        left = s.cuts["h"]["items"]
        assert 5 <= len(left) <= 10 and all(x["src"] == "U" for x in left), left
        state, facts = memory.read_notes("**STATE:** halfway\n- U | Port is 80, not 8080 | web server\nU | Port is 80, not 8080 | again\nsome talk\n[T] | build took 41 s | time\nX | what is this thing", 60)
        assert state == "halfway" and [f["src"] for f in facts] == ["U", "T"], (state, facts)
        heard = [{"role": "user", "content": "The port is 7443 and Ingrid signs the tariff."}, {"role": "tool", "content": "build 118 took 41 s on runner nine"}]
        F = lambda src, text: {"src": src, "text": text}
        got = memory.proven([F("U", "The port is 7443"), F("U", "The port is 7444"), F("U", "Build 118 took 41 s"), F("U", "The team should monitor performance and handle failures gracefully")], heard)
        assert [(f["src"], f["text"][:9]) for f in got] == [("U", "The port "), ("T", "Build 118")], got
        assert mem.forget() and mem.about()["conversations"] == 0
    print("memory: all checks pass")


if __name__ == "__main__": main()
