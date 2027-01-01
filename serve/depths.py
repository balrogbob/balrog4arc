"""Depth maps with Depth Anything 3: how near or far everything in a picture is, white for near and black for far and for the sky. Pictures come back as pictures; a video is taken apart by ffmpeg, mapped frame by
frame, and put together again with its own sound (videos.Film). The engine is part of bin/moss.exe, beside Anima."""
import json, pathlib, subprocess
import edits, images, omni, pictures

HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
SECONDS, LONGEST, FPS = 60, 1920, 60  # the most of a video that is mapped at once, the longest side of its frames, and the most frames per second
MARK = "Depth map (Depth Anything 3, balrog4arc)"
# Only real video files are opened, no playlists: those could name other files of this computer
SAFE = ("-protocol_whitelist", "file,pipe", "-format_whitelist", "mov,matroska,avi,mpegts,mpeg,gif,flv,ogg,asf,m4v")


def fine(b, usual):
    v = b.get("detail", usual)
    if v not in ("usual", "fine"): raise images.BadRequest("detail can be usual (the longer side is looked at with 504 pixels) or fine (the shorter one)")
    return v == "fine"


def request(b):
    """Checks a request for a picture's depth map: image, a data URL; detail: usual or fine."""
    try: im = edits.read(b.get("image"), "image")
    except pictures.BadImage as x: raise images.BadRequest(str(x))
    if min(im.size) < 16 or max(im.size) > 16384: raise images.BadRequest("the picture's sides must be from 16 to 16384 pixels")
    return {"depth": (im.tobytes(), *im.size), "fine": fine(b, "usual"), "width": im.width, "height": im.height, "steps": 1, "seed": 0, "ignored": [], "n": 1}


def line(i, picture, fine, model):
    """The request as moss.exe reads it. picture: (bytes, width, height)."""
    rgb, w, h = picture
    m = str(model).encode("utf8")
    return b"depth %d %d %d %d %d\n" % (i, w, h, fine, len(m)) + m + rgb


def run(*a, timeout=120):
    try: return subprocess.run(a, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=timeout, creationflags=HIDDEN).stdout
    except (OSError, subprocess.SubprocessError): return b""


def film(b, path, number):
    """Checks a request for a video's depth map. path: where the video is now. start and seconds: the part of it; detail: fine is usual here. number: images.number.
    The result is what videos.Shelf and videos.Film need, and "film", which frames() and sound() read."""
    from PIL import Image
    import io
    start, most = number(b, "start", 0.0, 0, 86400), number(b, "seconds", 5.0, 0.1, SECONDS)
    look = lambda *a: run("ffprobe", "-v", "error", *SAFE, *a, str(path))
    try: said = json.loads(look("-show_entries", "format=duration:stream=codec_type,avg_frame_rate,r_frame_rate", "-of", "json"))
    except ValueError: said = {}
    shown = next((s for s in said.get("streams", []) if s.get("codec_type") == "video"), None)
    if not shown: raise images.BadRequest("this is not a video that ffmpeg can read here: MP4, MOV, MKV, WebM, AVI and GIF work")
    def rate(s):
        try: n, d = s.split("/"); return float(n) / float(d)
        except (AttributeError, ValueError, ZeroDivisionError): return 0.0
    fps = next((f for k in ("avg_frame_rate", "r_frame_rate") if 0.5 <= (f := rate(shown.get(k))) <= 1000), 24.0)
    fps = float(f"{min(fps, FPS):g}")
    try: length = float(said["format"]["duration"])
    except (KeyError, ValueError, TypeError): length = max((float(t) for t in look("-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0").decode("ascii", "replace").replace(",", "\n").split() if t.replace(".", "", 1).isdigit()), default=0) + 1 / fps  # recordings of a browser do not say it
    if start >= length: raise images.BadRequest(f"this video ends after {length:.1f} seconds")
    first = run("ffmpeg", "-v", "error", *SAFE, "-ss", f"{start:.3f}", "-i", str(path), "-map", "0:v:0", "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-")
    try: w, h = Image.open(io.BytesIO(first), formats=("PNG",)).size  # as it is shown: a telephone's videos are often stored on their side
    except Exception: raise images.BadRequest("this video has no picture there")
    k = min(1, LONGEST / max(w, h))
    w, h = (max(2, round(v * k / 2) * 2) for v in (w, h))
    if min(w, h) < 16: raise images.BadRequest("this video is too narrow")
    return {"kind": "depth", "title": str(b.get("title") or "")[:200], "prompt": "Depth map of a video", "width": w, "height": h, "frames": max(1, round(min(most, length - start) * fps)), "fps": fps, "seed": 0, "passes": 1, "calm": False, "pictures": [], "mark": MARK,
            "film": str(path), "start": start, "fine": fine(b, "fine")}


def sound(r):
    """That part of its sound as 48 kHz, two channels, 16 bits; nothing if it has none."""
    return run("ffmpeg", "-v", "error", *SAFE, "-ss", f"{r['start']:.3f}", "-i", r["film"], "-t", f"{r['frames'] / r['fps']:.3f}", "-map", "0:a:0", "-ac", "2", "-ar", "48000", "-f", "s16le", "-")


def frames(r):
    """Exactly r["frames"] frames as RGB. Where the video has one too few at its end, the last one stands still."""
    w, h, left = r["width"], r["height"], r["frames"]
    p = subprocess.Popen(["ffmpeg", "-v", "error", *SAFE, "-ss", f"{r['start']:.3f}", "-i", r["film"], "-map", "0:v:0", "-vf", f"fps={r['fps']:g},scale={w}:{h}:flags=lanczos,setsar=1,tpad=stop_mode=clone:stop=-1", "-frames:v", str(left), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=HIDDEN)
    try:
        while left:
            rgb = p.stdout.read(w * h * 3)
            if len(rgb) != w * h * 3: raise OSError("ffmpeg could not read the whole video")
            yield rgb
            left -= 1
    finally:
        p.kill(); p.wait(); p.stdout.close()
