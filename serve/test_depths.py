"""Checks serve/depths.py and how the server makes depth maps with it, without an engine: python serve/test_depths.py. Needs ffmpeg."""
import base64, io, json, pathlib, subprocess, sys, tempfile, types
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from PIL import Image
import controls, depths, images, server, videos

url = lambda im: "data:image/png;base64," + base64.b64encode((b := io.BytesIO(), im.save(b, "PNG"))[0].getvalue()).decode()


def refused(f, *words):
    try: f()
    except images.BadRequest as x: assert all(w in str(x) for w in words), x
    else: raise SystemExit(f"this was taken, though it should say {words}")


def pictures():
    red = Image.new("RGB", (100, 60), "red")
    r = depths.request({"image": url(red)}); assert (r["width"], r["height"], r["fine"], r["n"]) == (100, 60, False, 1) and depths.request({"image": url(red), "detail": "fine"})["fine"]
    t = depths.line(4, r["depth"], True, "d\u00e4.st"); assert t == b"depth 4 100 60 1 6\nd\xc3\xa4.st" + b"\xff\0\0" * 6000
    refused(lambda: depths.request({"image": "x"}), "data URL"); refused(lambda: depths.request({"image": url(red), "detail": 3}), "detail"); refused(lambda: depths.request({"image": url(Image.new("RGB", (9, 99)))}), "16")
    # for a control file: only where there is a depth model
    files = {"x-depth-1.st": pathlib.Path("a"), "c": pathlib.Path("c")}; read = lambda v, deep: controls.read(v, files, images.number, images.BadRequest, deep)
    assert controls.usual("x-depth-1.st")[0] == "none" and controls.usual("x-depth-1.st", True)[0] == "depth" and controls.usual("c", True)[0] == "none"
    assert [read({"name": "x-depth-1.st"}, k)[0][2] for k in (True, False)] == ["depth", "none"] and read({"name": "c", "prepare": "depth"}, True)[0][2] == "depth"
    refused(lambda: read({"name": "c", "prepare": "depth"}, False), "Depth Anything 3"); assert controls.prepare(red, 8, 8, "depth") == b"\xff\0\0" * 64
    print("pictures: right")


class Engine:
    mapped = {}
    """Stands in for the engine: a depth map is the picture's colours the other way round."""
    options = types.SimpleNamespace(args=lambda: types.SimpleNamespace(depth_model="m.st"))
    map, asked, broken = server.AnimaPainter.map, 0, 0

    def ask(self, words, end, gone, rec):
        self.asked += 1
        head, rest = words(7).split(b"\n", 1); what, i, w, h, fine, n = head.split(); w, h, n = int(w), int(h), int(n)
        assert (what, i, rest[:n], len(rest)) == (b"depth", b"7", b"m.st", n + w * h * 3) and end == "image"
        yield {"ev": "beat"}
        if gone(): return
        yield {"ev": "image", "width": w, "height": h, "rgb": bytes(255 - x for x in rest[n:]), "vram_gib": 1.0, "load_s": 0.5, "steps_s": 0.25}


def films(d):
    make = lambda name, *a: subprocess.run(["ffmpeg", "-v", "error", "-y", *a, str(d / name)], check=True) and d / name
    test = lambda s, r, t: ("-f", "lavfi", "-i", f"testsrc=s={s}:r={r}:d={t}"); ok = lambda b, p: depths.film(b, p, images.number)
    a = make("a.mp4", *test("64x48", "30000/1001", 2), "-f", "lavfi", "-i", "sine=d=2", "-c:v", "libx264", "-pix_fmt", "yuv420p")
    r = ok({}, a); assert (r["width"], r["height"], r["frames"], r["fps"], r["fine"], r["kind"]) == (64, 48, 60, 29.97, True, "depth"), r
    r = ok({"start": 0.5, "seconds": 1, "detail": "usual", "title": "t"}, a); assert (r["frames"], r["fine"], r["title"]) == (30, False, "t") and abs(len(depths.sound(r)) - 192000) < 4000
    got = list(depths.frames(r)); assert len(got) == 30 and {len(f) for f in got} == {64 * 48 * 3} and got[0] != got[-1]
    assert len(list(depths.frames(r | {"frames": 200}))) == 200  # more than there are: the last one stands still
    turned = make("t.mp4", "-display_rotation", "90", "-i", str(a), "-c", "copy"); r = ok({}, turned); assert (r["width"], r["height"]) == (48, 64) and len(next(depths.frames(r))) == 64 * 48 * 3
    wide = ok({}, make("w.mp4", *test("2560x642", 10, 0.3), "-c:v", "libx264", "-pix_fmt", "yuv420p")); assert (wide["width"], wide["height"], depths.sound(wide)) == (1920, 482, b"")
    live = subprocess.run(["ffmpeg", "-v", "error", *test("64x48", 10, 1), "-c:v", "libvpx", "-f", "webm", "-"], capture_output=True, check=True).stdout; (d / "l.webm").write_bytes(live); assert ok({}, d / "l.webm")["frames"] == 10  # it does not say how long it is
    (d / "list.mp4").write_text("#EXTM3U\n#EXTINF:1,\na.mp4\n#EXT-X-ENDLIST\n"); (d / "cat.mp4").write_text("ffconcat version 1.0\nfile a.mp4\n"); (d / "text.mp4").write_text("hello")
    for n in ("list.mp4", "cat.mp4", "text.mp4"): refused(lambda: ok({}, d / n), "not a video")
    refused(lambda: ok({"start": 5}, a), "ends after"); refused(lambda: ok({"seconds": 99}, a), "seconds"); refused(lambda: ok({"start": -1}, a), "start"); refused(lambda: ok({"detail": "x"}, a), "detail")
    # the whole way, as server.py's film() goes it
    e, shelf = Engine(), videos.Shelf(d / "videos"); r = ok({"seconds": 1, "title": "deep"}, a); about = shelf.begin(r); here = shelf.folder / about["id"]; (here / videos.SOURCE).write_bytes(b"x"); film, seen = videos.Film(here, r), []
    for m in e.map(r, lambda: False, {}):
        seen.append(m["ev"])
        if m["ev"] == "sound": film.hear(m["pcm"])
        elif m["ev"] == "frame": film.add(m["at"], m["rgb"])
        elif m["ev"] == "step": assert 0 <= videos.progress(m) <= 100
    film.finish(); assert e.asked == 30 and seen[0] == "sound" and seen[-1] == "done" and seen.count("frame") == 30 and m["load_s"] == 15
    shelf.end(about["id"], status="completed", progress=100); said = videos.public(shelf.about(about["id"])); assert said["kind"] == "depth" and not (here / videos.SOURCE).exists() and shelf.again(about["id"]) is None
    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(here / "video.mp4")], capture_output=True, check=True).stdout); s = {x["codec_type"]: x for x in probe["streams"]}
    assert (s["video"]["nb_frames"], s["video"]["width"]) == ("30", 64) and "audio" in s and probe["format"]["tags"]["comment"] == depths.MARK
    quiet = videos.Film(here, wide); [quiet.add(m["at"], m["rgb"]) for m in Engine().map(wide, lambda: False, {}) if m["ev"] == "frame"]; quiet.finish(); assert b"audio" not in subprocess.run(["ffprobe", "-v", "error", "-show_streams", str(here / "video.mp4")], capture_output=True).stdout
    assert [m["ev"] for m in Engine().map(r, lambda: True, {})] == ["sound", "beat"]  # nobody waits any more
    one = [m for m in Engine().map(depths.request({"image": url(Image.new("RGB", (20, 16), "red"))}), lambda: False, {})]; assert [m["ev"] for m in one] == ["beat", "image"] and one[1]["rgb"][:3] == b"\0\xff\xff" and one[1]["seed"] == 0
    again = [m for m in Engine().map(depths.request({"image": url(Image.new("RGB", (20, 16), "red"))}), lambda: False, {})]; assert [m["ev"] for m in again] == ["image"] and again[0]["rgb"] == one[1]["rgb"] and again[0]["load_s"] == 0  # the same picture once more: the map is still there
    print("videos: right")


if __name__ == "__main__":
    pictures()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d: films(pathlib.Path(d))
