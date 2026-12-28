"""python src/test_aside.py ENGINE MODEL [more options of balrog.exe]: a reply that stands still for a question asked beside it must come out as if nothing had been.
Talks to balrog.exe --serve the way the server does. Greedy, so that every token can be compared."""
import json, os, queue, subprocess, sys, threading, time

p = subprocess.Popen([os.path.abspath(sys.argv[1]), sys.argv[2], "--serve", "-c", "8192", *sys.argv[3:]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open("cache/tmp/aside.err", "w"))
q, start = queue.Queue(), time.time()
threading.Thread(target=lambda: [q.put(json.loads(l)) for l in p.stdout if l.startswith(b"{")] and None or q.put(None), daemon=True).start()
texts, ends, order = {}, {}, []


def step(most=60):
    m = q.get(timeout=most)
    if m is None or m["ev"] == "fatal": sys.exit(f"the engine ended, code {p.wait(20) & 0xffffffff if m is None else 0:#x}, finished {list(ends)[-3:]}: " + (bytes.fromhex(m["hex"]).decode() if m else open("cache/tmp/aside.err").read()[-600:]))
    if m["ev"] == "text": texts[m["id"]] = texts.get(m["id"], b"") + bytes.fromhex(m["hex"]); order.append(m["id"])
    if m["ev"] == "end": ends[m["id"]] = m
    return m


def ask(i, text, most, kind="gen"): b = text.encode(); p.stdin.write(b"%s %d %d 0 0 1 0 0 0 1 0 %d 0 0\n" % (kind.encode(), i, most, len(b)) + b); p.stdin.flush()
def stop(i): p.stdin.write(b"stop %d\n" % i); p.stdin.flush()
def until(f):
    while not f(): step()


say = lambda s: "<|im_start|>user\n" + s + "<|im_end|>\n<|im_start|>assistant\n"
story = say("Write a long story about a lighthouse keeper who finds a map.")
aside = story + "Once" + "<|im_end|>\n" + say("What is 12 times 12? Answer with the number only.")
until(lambda: step(560)["ev"] == "ready"); print(f"ready after {time.time() - start:.0f} s")
ask(1, story, 160); until(lambda: 1 in ends); want = texts[1]
ask(90, say("Say hello."), 5); until(lambda: 90 in ends)
ask(91, aside, 30); until(lambda: 91 in ends); alone = texts[91]

# in the middle of a reply, twice in a row
ask(2, story, 160); until(lambda: len(texts.get(2, b"")) > 80); order.clear(); ask(3, aside, 30, "aside"); ask(4, aside, 30, "aside"); until(lambda: 2 in ends)
assert texts[2] == want, (texts[2], want); assert texts[3] == texts[4] == alone, (texts[3], alone); at = [order.index(3), len(order) - order[::-1].index(4)]; assert 2 in order[at[1]:] and 2 not in order[at[0]:at[1]]
print("a reply with two questions beside it: the same", len(want), "bytes; the answers are the same as alone:", ends[3]["cached"], "of", ends[3]["prompt"], "tokens were there already")

# the next message of the working conversation finds everything still in place
more = story + want.decode() + "<|im_end|>\n" + say("Go on."); ask(5, more, 5); until(lambda: 5 in ends); assert ends[5]["cached"] > 100, ends[5]

# while a long prompt is read
long = say("Count the words. " + "The sea was calm and the lamp burned on. " * 700); ask(6, long, 30); until(lambda: 6 in ends); ask(92, say("Hi."), 3); until(lambda: 92 in ends)
p.stdin.write(b""); q6 = len(order); ask(7, "<|im_start|>system\nx<|im_end|>\n" + long, 30); until(lambda: 7 in ends)
ask(93, say("Hello."), 3); until(lambda: 93 in ends); ask(8, "<|im_start|>system\ny<|im_end|>\n" + long, 30); until(lambda: step()["ev"] == "read"); ask(9, aside, 30, "aside"); until(lambda: 8 in ends or 9 in ends); first = 9 in ends and 8 not in ends; until(lambda: 8 in ends and 9 in ends)
assert texts[9] == alone; print("beside a prompt that is being read:", "answered first" if first else "answered later", "|", ends[8]["prompt"], "tokens read")
ask(94, say("Bye."), 3); until(lambda: 94 in ends); ask(10, "<|im_start|>system\ny<|im_end|>\n" + long, 30); until(lambda: 10 in ends); assert texts[8] == texts[10], (texts[8], texts[10])

# stopping either of them, or both, or one that has not begun
ask(11, story, 160); until(lambda: 11 in texts); ask(12, say("Write a long poem."), 400, "aside"); until(lambda: 12 in texts); stop(12); until(lambda: 11 in ends); assert ends[12]["reason"] == "cancel" and texts[11] == want
ask(13, story, 160); until(lambda: 13 in texts); ask(14, aside, 30, "aside"); stop(13); until(lambda: 13 in ends and 14 in ends); assert ends[13]["reason"] == "cancel" and texts[14] == alone, (ends[13], ends[14])
ask(15, story, 160); until(lambda: 15 in texts); ask(16, say("Write a long poem."), 400, "aside"); until(lambda: 16 in texts); stop(15); stop(16); until(lambda: 15 in ends and 16 in ends); assert ends[15]["reason"] == ends[16]["reason"] == "cancel"
ask(17, story, 160); until(lambda: 17 in texts); ask(18, say("Write a long poem."), 60, "aside"); ask(19, aside, 30, "aside"); stop(19); until(lambda: 17 in ends); assert ends[19]["reason"] == "cancel" and 19 not in texts and ends[18]["made"] == 60 and texts[17] == want
print("stopping: each stops only itself")

# with no reply at work, as while a tool runs
ask(20, story, 160); until(lambda: 20 in ends); ask(21, aside, 30, "aside"); until(lambda: 21 in ends); assert texts[21] == alone; ask(22, more, 5); until(lambda: 22 in ends); assert ends[22]["cached"] >= ends[5]["cached"] - 8, (ends[22], ends[5])
print("beside nothing: the conversation stays;", ends[22]["cached"], "of", ends[22]["prompt"], "tokens were still there")
p.stdin.write(b"quit\n"); p.stdin.flush(); assert p.wait(60) == 0; print("all right,", f"{time.time() - start:.0f} s")
