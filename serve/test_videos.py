"""Checks serve/videos.py, video_files.py and the server's /v1/videos without an engine: python serve/test_videos.py. A small stand-in plays bin/video.exe. Needs ffmpeg."""
import base64, io, json, pathlib, socket, struct, subprocess, sys, tempfile, textwrap, time, urllib.error, urllib.request
from PIL import Image
import video_files, videos

HERE = pathlib.Path(__file__).resolve().parent
FAKE = '''
import json, os, sys, time
i, o, slow = sys.stdin.buffer, sys.stdout.buffer, os.environ.get("FAKE_SLOW")
def say(d=b"", **m): o.write((json.dumps(m) + "\\n").encode() + d); o.flush()
say(ev="ready")
while line := i.readline():
    w = line.split()
    if w[0] == b"quit": break
    if w[0] == b"fill":
        n, W, H, k, first, last = (int(x) for x in w[1:]); rgb = i.read(W * H * 3); say(b"" if first else rgb * (k - 1), ev="filled", id=n, bytes=0 if first else len(rgb) * (k - 1), seconds=.5); continue
    if w[0] != b"make": continue
    K = int(w[13])
    n, W, H, F, a, b, k, p = (int(w[x]) for x in (1, 2, 3, 4, 9, 10, 11, 12)); fps = float(w[5]); prompt, words, kept = i.read(a).decode(), i.read(b).decode(), i.read(k).decode(); seen = []
    for _ in range(p): at, strong = i.readline().split(); seen.append([int(at), float(strong), i.read(W * H * 3)[:3].hex()])
    if prompt == "fail": say(ev="failed", id=n, hex="it went wrong".encode().hex()); continue
    if prompt == "wait" and not os.path.exists(kept):
        open(kept, "wb").write(b"half"); say(ev="step", id=n, part="first", at=1, of=2)
        while (line := i.readline()).split()[:1] != [b"stop"]: pass
        say(ev="stopped", id=n); continue
    open(words, "wb").write(b"rows")
    for part in ("prompt", "load", "first", "larger", "second"): say(ev="step", id=n, part=part, at=1, of=2)
    s = int(F / fps * 48000); say(b"\\0" * s * 4, ev="sound", id=n, samples=s)
    F = (F - 1) * K + 1
    for f in range(F): say(bytes([f * 255 // F, 0, 255 - f * 255 // F]) * (W * H), ev="frame", id=n, at=f, of=F, width=W, height=H)
    say(ev="done", id=n, seconds=1.0, prompt_s=.1, first_s=.2, blocks=20, vram_gib=9.5, seen=seen)
'''


def url(color, size=(400, 300)):
    f = io.BytesIO(); Image.new("RGB", size, color).save(f, "PNG"); return "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()


def refused(**b):
    try: videos.request({"prompt": "x"} | b)
    except videos.BadRequest: return True
    return False


def requests():
    r = videos.request({"prompt": " a cat "})
    assert (r["prompt"], r["width"], r["height"], r["frames"], r["passes"]) == ("a cat", 1280, 704, 121, 2)
    assert videos.request({"prompt": "x", "seconds": 1})["frames"] == 25 and videos.request({"prompt": "x", "size": "768x448", "seconds": 10})["frames"] == 241
    r = videos.request({"prompt": "x", "image": url("red", (300, 500)), "last_image": url("blue"), "pictures": [{"image": url("green"), "at": 2, "strength": 0.5}]})
    assert (r["width"], r["height"]) == (704, 1280) or r["height"] > r["width"]
    assert [(im.size, f, s) for im, f, s in r["pictures"]] == [((r["width"], r["height"]), 0, None), ((r["width"], r["height"]), r["frames"] - 1, None), ((r["width"], r["height"]), 48, 0.5)]
    for w, h in videos.SIZES: assert w % 64 == h % 64 == 0 and videos.request({"prompt": "x", "size": f"{w}x{h}", "seconds": int(videos.longest(w, h))})["frames"] * w * h <= videos.MOST
    got = lambda **b: "%(width)dx%(height)d" % videos.request({"prompt": "x"} | b)
    assert (got(seconds=5), got(seconds=7), got(seconds=12), got(size="portrait"), got(size="square", seconds=7), got(image=url("red", (1920, 1080)))) == ("1280x704", "1024x576", "768x448", "704x1280", "768x768", "1280x704")
    assert refused(prompt="") and refused(size="1280x736") and not refused(size="1280x736", passes=1, seconds=2) and refused(size="1280x704", seconds=9) and refused(seconds=0) and refused(fps=5) and refused(image="x") and refused(size="64x64") and refused(seed=-1) and refused(passes=True)
    assert refused(image=url("red"), pictures=[{"image": url("red"), "at": 0}]) and refused(pictures=[{"image": url("red"), "at": 99}]) and refused(pictures=[{"image": url("red"), "at": "middle"}]) and refused(pictures=[{"image": url("red")}] * 9)
    im = Image.linear_gradient("L").resize((1280, 704)).convert("RGB"); b = videos.squeeze(im.tobytes(), 1280, 704)
    assert len(b) == 1280 * 704 * 3 and b != im.tobytes() and max(abs(x - y) for x, y in zip(b[::997], im.tobytes()[::997])) < 24
    print("requests: right")


def files(d):
    def write(name, **t):
        h = json.dumps({k.replace("__", "."): {"dtype": v[0], "shape": list(v[1]), "data_offsets": [0, 0]} for k, v in t.items()}).encode(); p = d / name; p.write_bytes(struct.pack("<Q", len(h)) + h); return str(p)
    m = {"m.transformer_blocks.0.video_to_audio_attn.to_k.weight": ("I8", (1, 1)), "m.transformer_blocks.47.ff.net.2.weight": ("I8", (1, 1)), "m.transformer_blocks.47.ff.net.2.weight_scale": ("F32", (1, 1)), "m.video_embeddings_connector.transformer_1d_blocks.7.attn1.to_v.weight": ("I8", (1, 1))}
    g = {"model.embed_tokens.weight": ("BF16", (1, 1)), "text_embedding_projection.video_aggregate_embed.weight": ("BF16", (1, 1)), "model.layers.47.mlp.up_proj.weight": ("I8", (1, 1)), "model.layers.47.mlp.up_proj.weight_scale": ("F32", (1, 1)), "tokenizer_json": ("U8", (1,))}
    out = {"video_model": write("model.safetensors", **m), "video_encoder": write("gemma.safetensors", **g), "video_vae": write("vae.safetensors", **{"decoder.diff_blocks.0.attn.qkv.weight": ("BF16", (1, 1)), "encoder.conv_in.conv.weight": ("BF16", (1,)), "per_channel_statistics.mean-of-means": ("BF16", (128,))}),
           "video_sound_vae": write("sound.safetensors", **{"vocoder.vocoder.conv_post.weight": ("BF16", (1,))}), "video_filler": write("film.safetensors", **{"predict_flow._predictor._convs.0.conv.weight": ("F16", (256, 1920, 3, 3)), "extract.extract_sublevels.convs.3.1.conv.weight": ("F16", (1,)), "fuse.output_conv.weight": ("F16", (3, 64, 1, 1))}), "video_upscaler": write("up.safetensors", **{"initial_conv.weight": ("BF16", (1024, 128, 3, 3, 3)), "post_upsample_res_blocks.3.norm2.weight": ("BF16", (1,)), "upsampler.0.weight": ("BF16", (4096, 1024, 3, 3))})}
    for k, p in out.items():
        assert video_files.wrong(k, p) is None, (k, video_files.wrong(k, p))
        assert all(video_files.wrong(o, p) for o in out if o != k)
    assert "int8" in video_files.wrong("video_model", write("a.safetensors", **m | {"m.transformer_blocks.47.ff.net.2.weight": ("BF16", (1, 1))})) and "earlier" in video_files.wrong("video_vae", write("b.safetensors", **{"per_channel_statistics.mean-of-means": ("BF16", (128,))})) and "projection" in video_files.wrong("video_encoder", write("c.safetensors", **{"model.embed_tokens.weight": ("BF16", (1, 1))}))
    assert "size" in video_files.wrong("video_filler", write("d.safetensors", **{"predict_flow._predictor._convs.0.conv.weight": ("F16", (256, 99, 3, 3))}))
    print("files: right")
    return out


def server(d, parts):
    """The real server with the stand-in: a copy of nothing, only another command."""
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    (d / "fake.py").write_text(FAKE)
    (d / "run.py").write_text(textwrap.dedent(f"""
        import sys; sys.path.insert(0, {str(HERE)!r}); import pathlib, server
        server.ROOT = pathlib.Path({str(d)!r}); server.Director.command = lambda self: [sys.executable, {str(d / 'fake.py')!r}]
        sys.argv = ["server.py", "--port", "{port}", "--keep-dir", {str(d / 'keep')!r}, *{sum((['--' + k.replace('_', '-'), p] for k, p in parts.items()), [])!r}]; server.main()"""))
    (d / "cache").mkdir(exist_ok=True)
    p = subprocess.Popen([sys.executable, str(d / "run.py")], stdout=subprocess.DEVNULL, stderr=open(d / "errors.txt", "ab"))
    def ask(path, b=None, raw=False):
        with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{path}", None if b is None else json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=30) as r: v = r.read(); return v if raw else json.loads(v)
    for _ in range(100):
        try: ask("/api/video"); break
        except OSError: time.sleep(0.1)
    else: raise SystemExit("the server did not start: " + (d / "errors.txt").read_text())
    return p, ask


def until(ask, i, *ends):
    for _ in range(300):
        if (v := ask("/v1/videos/" + i))["status"] in ends: return v
        time.sleep(0.1)
    raise SystemExit(f"still {v}")


def whole(d, parts):
    p, ask = server(d, parts)
    try:
        a = ask("/api/video"); assert a["maker"]["engine"] == "ltx-2.5" and a["made"] == [] and len(a["sizes"]) == len(videos.SIZES)
        assert ask("/api/state")["models"][0]["films"] and not [x for x in ask("/api/video-model")["parts"] if x["wrong"]]
        v = ask("/v1/videos", {"prompt": "red to blue", "size": "768x448", "seconds": 1, "seed": 7, "image": url("red")}); assert v["status"] == "queued" and v["seed"] == 7
        v = until(ask, v["id"], "completed", "failed"); assert v["status"] == "completed" and v["progress"] == 100, v
        film = d / "a.mp4"; film.write_bytes(ask(v["url"], raw=True)); seen = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(film)], capture_output=True, check=True).stdout)
        s = {x["codec_type"]: x for x in seen["streams"]}; assert (s["video"]["width"], s["video"]["height"], s["video"]["nb_frames"], s["audio"]["sample_rate"]) == (768, 448, "25", "48000") and seen["format"]["tags"]["comment"] == videos.MARK, seen
        for part, size in (("poster", (768, 448)), ("last", (768, 448)), ("sheet", (448 * 3 + 16, 261 * 2 + 8))): assert Image.open(io.BytesIO(ask(v["url"] + "?part=" + part, raw=True))).size == size
        assert not (d / "keep/videos" / v["id"] / "latents.bin").exists() and len(list((d / "keep/videos/words").glob("*.bin"))) == 1
        assert a["fills"] == [2, 4, 8]; probe = lambda v: next(x for x in json.loads((film.write_bytes(ask(v["url"], raw=True)), subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(film)], capture_output=True, check=True).stdout)[1])["streams"] if x["codec_type"] == "video")
        f = ask("/v1/videos", {"prompt": "red to blue", "size": "768x448", "seconds": 2, "fill": 2, "image": url("red"), "last_image": url("blue")}); f = until(ask, f["id"], "completed", "failed"); assert (f["frames"], f["fps"], f["fill"], f["pictures"][1]["frame"]) == (49, 24, 2, 48), f
        s = probe(f); assert (s["nb_frames"], s["r_frame_rate"]) == ("49", "24/1"), s
        for b, n in (({"id": v["id"], "seconds": 60, "times": 4}, 97), ({"video": "data:video/mp4;base64," + base64.b64encode(ask(v["url"], raw=True)).decode(), "seconds": 0.5}, 23)):
            m = until(ask, ask("/v1/videos/smooth", b)["id"], "completed", "failed"); assert m["status"] == "completed" and m["kind"] == "smooth" and m["frames"] == n and m["times"] == b.get("times", 2), m
            s = probe(m); assert s["nb_frames"] == str(n) and s["r_frame_rate"] == f"{24 * m['times']}/1", s
            ask(f"/v1/videos/{m['id']}/delete", {})
        ask(f"/v1/videos/{f['id']}/delete", {})
        bad = ask("/v1/videos", {"prompt": "fail"}); bad = until(ask, bad["id"], "failed"); assert bad["error"]["message"] == "it went wrong"
        w = ask("/v1/videos", {"prompt": "wait", "size": "768x448", "seconds": 1}); until(ask, w["id"], "in_progress"); ask(f"/v1/videos/{w['id']}/cancel", {}); assert until(ask, w["id"], "stopped")["error"]
        ask(f"/v1/videos/{w['id']}/resume", {}); until(ask, w["id"], "completed")
        for path, b, code in (("/v1/videos", {"prompt": ""}, 400), ("/v1/videos", {"prompt": "x", "fill": 3}, 400), ("/v1/videos", {"prompt": "x", "fill": 8}, 400), ("/v1/videos/smooth", {"id": v["id"], "times": 8}, 400), ("/v1/videos/smooth", {"id": "x"}, 404), ("/v1/videos/smooth", {"id": v["id"], "times": 3}, 400), (f"/v1/videos/{v['id']}/resume", {}, 409), ("/v1/videos/video-" + "0" * 24, None, 404), (f"/v1/videos/{bad['id']}/content", None, 404), (v["url"] + "?part=x", None, 400)):
            try: ask(path, b); raise SystemExit(f"{path} should fail")
            except urllib.error.HTTPError as x: assert x.code == code, (path, x.code, x.read())
        assert len(ask("/v1/videos")["data"]) == 3; ask(f"/v1/videos/{bad['id']}/delete", {}); assert len(ask("/v1/videos")["data"]) == 2
        w = ask("/v1/videos", {"prompt": "wait", "size": "768x448", "seconds": 1}); until(ask, w["id"], "in_progress"); ask("/api/shutdown", {}); p.wait(30)
        p, ask = server(d, parts); a = ask("/v1/videos/" + w["id"]); assert a["status"] == "stopped" and "closed" in a["error"]["message"], a
        ask(f"/v1/videos/{w['id']}/resume", {}); until(ask, w["id"], "completed"); print("server: right")
    finally: p.kill(); p.wait()


if __name__ == "__main__":
    requests()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d: d = pathlib.Path(d); whole(d, files(d))
