"""More frames for a video with FILM: 2, 4 or 8 times as many, each painted from the two around it. The engine is part of bin/video.exe, beside LTX-2.5, whose own videos can be made with fewer frames and filled in the same way.
Taking a video apart is depths.py's work, putting it together videos.py's."""
import depths, images

TIMES, FASTEST = (2, 4, 8), 120  # how many times as many frames there can be, and the most that come out in a second
MARK = "Frames filled in by a machine (FILM, balrog4arc)"


def times(v, usual):
    if v is None: return usual
    if isinstance(v, bool) or v not in TIMES: raise images.BadRequest("times can be 2, 4 or 8: how many times as many frames the video gets")
    return int(v)


def film(b, path, number):
    """Checks a request for a smoother video: times, start and seconds. "had" in the result is the video as it was, for depths.frames() and depths.sound()."""
    k = times(b.get("times"), 2)
    r = depths.film({x: b.get(x) for x in ("start", "seconds", "title") if b.get(x) is not None}, path, number)
    if r["fps"] * k > FASTEST: raise images.BadRequest(f"this video has {r['fps']:g} frames per second: {k} times as many would be more than {FASTEST}")
    if r["frames"] < 2: raise images.BadRequest("this part of the video has only one frame")
    had = {"frames": r["frames"], "fps": r["fps"]}
    return r | {"kind": "smooth", "prompt": f"{k} times as many frames", "mark": MARK, "times": k, "had": had, "frames": (had["frames"] - 1) * k + 1, "fps": had["fps"] * k}


def line(i, r, k, rgb):
    """The next frame as video.exe reads it. k: which one it is."""
    return b"fill %d %d %d %d %d %d\n" % (i, r["width"], r["height"], r["times"], k == 0, k == r["had"]["frames"] - 1) + rgb
