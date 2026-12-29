"""python serve/test_music.py [CHECKPOINTS]   Checks music.py and music_files.py with made-up requests and headers; with ACE-Step's folder of checkpoints, its files too."""
import io, json, pathlib, struct, sys, tempfile, wave
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import music as m, music_files as f

bad = 0
def same(what, got, want):
    global bad
    bad += got != want; print("ok   " if got == want else "WRONG", what, "->", got)
def refused(what, b, want, planner=True):
    global bad
    try: got = m.request({"prompt": "x"} | b, planner); ok = False
    except m.BadRequest as x: got, ok = str(x), want in str(x)
    bad += not ok; print("ok   " if ok else "WRONG", what, "->", got)

r = m.request({"prompt": " Folk ", "lyrics": "[Verse]\nHé", "duration": 40, "bpm": 95.6, "key": "f# Minor", "time_signature": "3/4", "language": "fr", "seed": 5}, True)
same("request", r, {"prompt": "Folk", "lyrics": "[Verse]\nHé", "seconds": 40, "bpm": 96, "beats": 3, "key": "F# minor", "language": "fr", "seed": 5, "planner": True, "enhance": True, "full": False, "clean": True, "tune": {}, "work": {}})
same("line", m.line(7, r), "make 7 40 96 3 3 5 1 1 0 4 11 8 2\nFolk[Verse]\nHéF# minorfr".encode())
same("planner settings", m.line(7, m.request({"prompt": "x", "planner_guidance": 1.4, "planner_temperature": 1.123}, True)).split(b"make")[0], b"set planner-follows 3\n1.4set planner-freedom 5\n1.123"); same("usual settings are not sent", m.request({"prompt": "x", **{s["name"]: s["usual"] for s in m.SETTINGS}}, True)["tune"], {}); same("other settings", m.line(7, m.request({"prompt": "x", "sampler": "heun", "correction": "off", "planner_details": False, "timesteps": [1, .5, 0], "planner_avoid": "Lärm", "variation_seed": 4000000000}, True)).split(b"make")[0], "set variation-seed 10\n4000000000set planner-details 1\n0set planner-avoid 5\nLärmset sampler 4\nheunset correction 1\n0set times 7\n1,0.5,0".encode())
refused("fast steps", {"steps": 21}, "up to 20"); refused("sampler", {"sampler": "x"}, "one of euler"); refused("times", {"timesteps": "0.5, 0.9"}, "each smaller"); refused("switch", {"planner_details": 1}, "true or false")
import base64; W = m.wav(b"\1\0\2\0" * 48000); w64 = base64.b64encode(W).decode(); FULL = ("fast", "full")
r = m.request({"task": "repaint", "source": w64, "start": 1, "end": 1.5}, True); same("a part anew", (r["work"], r["planner"], r["prompt"]), ({"task": "repaint", "source": W, "from": 1, "to": 1.5, "fresh": 0.5}, False, "")); same("the file goes first", m.line(3, r).split(b"RIFF")[0], b"set task 7\nrepaintset source %d\n" % len(W))
same("one instrument", m.request({"task": "add", "source": "data:audio/wav;base64," + w64, "tracks": "drums", "quality": "full"}, True, FULL)["work"], {"task": "lego", "source": W, "tracks": "drums", "tries": 4, "mix": 1}); same("a song made here", m.request({"task": "cover", "prompt": "x", "source": "song-" + "a" * 24, "closeness": .3}, True, FULL, lambda i: W)["work"], {"task": "cover", "source": W, "close": .3})
same("the full model by itself", m.request({"task": "extract", "source": w64, "tracks": ["bass"]}, True, FULL)["full"], True)
same("listening", m.line(4, m.describe({"source": w64, "seed": 9}, True)).split(b"set ")[-1], b"planner-freedom 3\n0.3hear 4 9\n")
for a, c, why in (({"task": "x"}, {}, "task must be"), ({"task": "extract", "source": w64, "tracks": ["bass"]}, {}, "needs the full"), ({"task": "cover"}, {}, "sound file in base64"), ({"task": "cover", "source": "C:/x.wav"}, {}, "not valid base64"), ({"task": "cover", "source": "QUJD"}, {}, "not a sound file"), ({"task": "cover", "source": "song-" + "b" * 24}, {}, "no longer on the server")): refused("recording " + why, a, why)
refused("guidance", {"planner_guidance": 9}, "1 to 5"); refused("temperature", {"planner_temperature": 0}, "0.1 to 2"); same("clicks stay", m.line(7, m.request({"prompt": "x", "remove_clicks": False, "seed": 5}, True)).split()[9], b"4"); refused("clicks", {"remove_clicks": 1.5}, "true or false"); same("B flat", m.request({"prompt": "x", "key": "Bb major"}, False)["key"], "Bb major"); same("B", m.request({"prompt": "x", "key": "b minor"}, False)["key"], "B minor"); same("no planner", m.request({"prompt": "x"}, False)["planner"], False)
same("keys", all(m.request({"prompt": "x", "key": k}, True)["key"] == k for k in m.KEYS), True)
for what, b, want in (("no prompt", {"prompt": " "}, "prompt"), ("long prompt", {"prompt": "x" * 4001}, "prompt"), ("lyrics", {"lyrics": 3}, "lyrics"), ("short", {"duration": 9}, "10 to 600"), ("text as a number", {"bpm": "90"}, "bpm"), ("true as a number", {"bpm": True}, "bpm"), ("not a number", {"duration": float("nan")}, "duration"),
                      ("key", {"key": "H major"}, "key"), ("key list", {"key": ["C"]}, "key"), ("language", {"language": "xx"}, "language"), ("beats", {"time_signature": 5}, "time_signature"), ("seed", {"seed": -1}, "seed"), ("planner", {"planner": "yes"}, "planner"), ("enhance", {"enhance": 2}, "enhance")): refused(what, b, want)
same("quality", [m.request({"prompt": "x"} | b, True, q)["full"] for b, q in (({}, ("fast", "full")), ({"quality": "full"}, ("fast", "full")), ({}, ("full",)), ({"quality": "fast"}, ("fast",)))], [False, True, True, False])
refused("quality", {"quality": "best"}, "fast or full"); refused("full model that is not there", {"quality": "full"}, "only quality fast")
refused("planner that is not there", {"planner": True}, "not set up", False)
w = wave.open(io.BytesIO(m.wav(struct.pack("<4h", 1, -1, 32767, -32768)))); same("wav", (w.getnchannels(), w.getframerate(), w.getsampwidth(), w.readframes(9)), (2, 48000, 2, struct.pack("<4h", 1, -1, 32767, -32768)))

B = "BF16"
DIT = {"decoder.condition_embedder.weight": (B, [2048, 2048]), "detokenizer.embed_tokens.weight": (B, [2048, 2048]), "encoder.lyric_encoder.embed_tokens.weight": (B, [2048, 1024])}
VAE = {"decoder.conv1.weight_g": (B, [2048, 1, 1]), "decoder.conv1.weight_v": (B, [2048, 64, 7]), "decoder.block.0.conv_t1.weight_g": (B, [2048, 1, 1])}
TEXT, PLAN, LARGE = ({"embed_tokens.weight": (B, s)} for s in ([151669, 1024], [217204, 2048], [217204, 2560]))
with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d)
    def write(q, h): t = json.dumps({k: {"dtype": a, "shape": s, "data_offsets": [0, 0]} for k, (a, s) in h.items()}).encode(); q.parent.mkdir(exist_ok=True); q.write_bytes(struct.pack("<Q", len(t)) + t)
    def check(key, path, want): global bad; got = f.wrong(key, path); ok = got is None if want is None else bool(got) and want in got; bad += not ok; print("ok   " if ok else "WRONG", key, "->", got)
    write(d / "a/model.safetensors", DIT); check("model", d / "a", "silence"); (d / "a/silence_latent.pt").write_bytes(b""); check("model", d / "a", None); check("model", d / "a/model.safetensors", None)
    (d / "a/config.json").write_text('{"is_turbo": false}'); check("model", d / "a", None); check("music_full", d / "a", None); same("which", (f.turbo(d / "a"), f.turbo(d / "none")), (False, True)); check("music_vae", d / "a/model.safetensors", "is a music model, not a sound decoder"); check("music_vae", d / "a", "has no diffusion"); (d / "a/config.json").write_text('{"is_turbo": true}'); check("music_full", d / "a", "fast turbo"); check("music_full", d / "v", "no such")
    write(d / "v/diffusion_pytorch_model.safetensors", VAE); check("music_vae", d / "v", None); check("model", "a/model.safetensors", "whole path"); check("model", d / "none", "no such")
    write(d / "t/model.safetensors", TEXT); check("music_encoder", d / "t", "missing beside"); [(d / "t" / n).write_text("") for n in f.WORDS]; check("music_encoder", d / "t", None); check("music_planner", d / "t", "is a text encoder")
    write(d / "t/model.safetensors", PLAN); check("music_planner", d / "t", None); write(d / "t/model.safetensors", LARGE); check("music_planner", d / "t", "1.7B"); (d / "t/model.safetensors").write_bytes(b"GGUF"); check("music_planner", d / "t", "not a .safetensors")
    if len(sys.argv) > 1:
        c = pathlib.Path(sys.argv[1]).resolve()
        for key, n, want in (("model", "acestep-v15-turbo", None), ("model", "acestep-v15-base", None), ("music_full", "acestep-v15-base", None), ("music_full", "acestep-v15-turbo", "fast turbo"), ("music_encoder", "Qwen3-Embedding-0.6B", None), ("music_vae", "vae", None), ("music_planner", "acestep-5Hz-lm-1.7B", None), ("music_planner", "acestep-5Hz-lm-4B", "1.7B")): check(key, c / n, want)
print("all right" if not bad else f"{bad} WRONG"); sys.exit(bool(bad))
