"""python serve/test_speech.py [MODELS]   Checks speech.py and speech_files.py with made-up requests and folders; with the folder that holds Qwen3-TTS's folders, those too."""
import io, json, pathlib, struct, sys, tempfile, wave
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import speech as s, speech_files as f

bad = 0
def same(what, got, want):
    global bad
    bad += got != want; print("ok   " if got == want else "WRONG", what, "->", got)
def refused(what, do, want):
    global bad
    try: got = do(); ok = False
    except s.BadRequest as x: got, ok = str(x), want in str(x)
    bad += not ok; print("ok   " if ok else "WRONG", what, "->", got)

with tempfile.TemporaryDirectory() as d:
    d, all_ = pathlib.Path(d), ("ready", "design", "clone")
    v = s.Voices(d / "voices"); second = b"\1\0" * s.RATE
    ask = lambda b, has=all_: s.request({"input": "Hello."} | b, has, v)
    r = ask({"voice": "Ryan", "seed": 5, "language": "en-US", "instructions": "happy"}); same("ready", [r[k] for k in ("kind", "speaker", "language", "how", "pieces")], ["ready", "ryan", "english", "happy", ["Hello."]])
    same("line", s.line(7, r, "Hé."), "say 7 0 5 0.9 50 0 4 5 4 7 0 0\nHé.happyryanenglish".encode())
    same("other names", [ask({"voice": n})["speaker"] for n in ("onyx", "Uncle Fu", None, {"id": "female"})], ["uncle_fu", "uncle_fu", "ryan", "serena"])
    r = ask({"description": "an old man"}); same("design", (r["kind"], r["how"], s.line(1, r, "x")[:8]), ("design", "an old man", b"say 1 1 "))
    a = v.add(" My  voice ", second * 5, "What I say", "german"); r = ask({"voice": "my voice"}); same("clone", (r["kind"], r["clip_text"], r["language"], len(r["clip"]), r["name"], ask({"voice": a["id"]})["voice"] == a["id"]), ("clone", "What I say", "german", 240000, "My voice", True))
    for what, do, want in (("no text", lambda: ask({"input": " "}), "input"), ("long", lambda: ask({"input": "x" * 20001}), "20,000"), ("voice", lambda: ask({"voice": "nobody"}), "My voice"), ("both", lambda: ask({"voice": "ryan", "description": "x"}), "either"), ("language", lambda: ask({"language": "xx"}), "language"), ("seed", lambda: ask({"seed": -1}), "seed"), ("seed", lambda: ask({"seed": True}), "seed"),
                           ("no design", lambda: ask({"description": "x"}, ("ready",)), "VoiceDesign"), ("no clone", lambda: ask({"voice": "my voice"}, ("ready",)), "Base"), ("no ready", lambda: ask({}, ("clone",)), "CustomVoice"), ("long design", lambda: ask({"description": "x", "input": "a " * 800}), "1,500"),
                           ("short clip", lambda: v.add("a", second[:100]), "seconds"), ("long clip", lambda: v.add("a", second * 61), "seconds"), ("taken", lambda: v.add("MY VOICE", second), "already"), ("ready-made", lambda: v.add("Uncle fu", second), "ready-made"), ("no name", lambda: v.add(" ", second), "name")): refused(what, do, want)
    same("list", [x["name"] for x in v.list()], ["My voice"]); same("outside the folder", (v.get("../x"), v.sound("voice-../../aaaaaaaaaaaa"), v.delete("..")), (None, None, False)); same("delete", (v.delete(a["id"]), v.delete(a["id"]), v.list()), (True, False, []))
    w = wave.open(io.BytesIO(s.wav(struct.pack("<3h", 1, 32767, -32768)))); same("wav", (w.getnchannels(), w.getframerate(), w.getsampwidth(), w.readframes(9)), (1, 24000, 2, struct.pack("<3h", 1, 32767, -32768)))
    long = " ".join(f"This is sentence number {i}, and it has a few more words." for i in range(60)); p = s.pieces(long); same("pieces", (max(map(len, p)) <= s.PIECE, " ".join(p) == long, all(x.endswith(".") for x in p)), (True, True, True))
    same("no sentences", (" ".join(s.pieces("word " * 400)) == ("word " * 400).strip(), max(map(len, s.pieces("x" * 1500)))), (True, 700)); same("Chinese", "".join(s.pieces("你好。" * 400)) == "你好。" * 400, True); same("points", s.pieces("It costs 3.50 dollars. Yes!"), ["It costs 3.50 dollars. Yes!"])

    def folder(n, kind, vocab=True, size=2048, tok=True):
        q = d / n; (q / "speech_tokenizer").mkdir(parents=True); (q / "config.json").write_text(json.dumps({"model_type": "qwen3_tts", "tts_model_type": kind, "tts_model_size": "1b7"})); h = json.dumps({"talker.codec_head.weight": {"dtype": "BF16", "shape": [3072, size], "data_offsets": [0, 0]}}).encode(); (q / "model.safetensors").write_bytes(struct.pack("<Q", len(h)) + h)
        if tok: (q / "speech_tokenizer/model.safetensors").write_bytes(b"")
        for x in f.WORDS[0 if vocab else 1:]: (q / x).write_text("{}")
        return q
    def check(key, path, want): global bad; got = f.wrong(key, path); ok = got is None if want is None else bool(got) and want in got; bad += not ok; print("ok   " if ok else "WRONG", key, "->", got)
    base = folder("a/Qwen3-TTS-Base", "base", vocab=False); check("speech_clone", base, "vocab.json is missing"); ready = folder("a/Qwen3-TTS-Custom", "custom_voice"); check("speech_clone", base, None); check("speech_ready", ready, None); check("speech_ready", ready / "model.safetensors", None); check("speech_design", ready, "CustomVoice"); check("speech_ready", d / "none", "no such"); check("speech_ready", "x", "whole path"); check("speech_ready", d, "not one of")
    check("speech_ready", folder("b/x", "custom_voice", tok=False), "speech_tokenizer"); check("speech_ready", folder("c/x", "custom_voice", size=512), "size")
    if len(sys.argv) > 1:
        for key, n in (("speech_ready", "0.6B-CustomVoice"), ("speech_ready", "1.7B-CustomVoice"), ("speech_design", "1.7B-VoiceDesign"), ("speech_clone", "1.7B-Base"), ("speech_clone", "0.6B-Base")): check(key, pathlib.Path(sys.argv[1]).resolve() / ("Qwen3-TTS-12Hz-" + n), None)
print("all right" if not bad else f"{bad} WRONG"); sys.exit(bool(bad))
