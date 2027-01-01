"""Control pictures. MOSS-Image: one file follows a map of depths and a map of colored areas, see maps(). The rest is for Anima's control files (ControlNet-LLLite): a second picture, such as a line drawing, that steers the one that is made. Each file was trained on one kind of picture;
prepare() makes that kind from an ordinary one. Depth maps need Depth Anything 3 (depths.py): the engine makes them after this. Needs Pillow."""
import edits, pictures

HOWS = ("none", "gray", "lines", "strokes", "depth")  # as it is; without colour; black lines on white; white lines on black; a depth map. MOSS-Image's color map has "areas" instead
# What a file with this in its name was trained on, after its author's model card: (how to prepare an ordinary picture, what to say about it)
TRAINED = (("lineart", "lines", "Follows a line drawing, black on white."), ("scribble", "strokes", "Follows rough strokes, white on black."), ("depth", "none", "Needs a depth map: near is white, far is black."),
           ("pose", "none", "Needs a DWPose skeleton in its usual colours. Name the pose in the prompt, too."), ("any-test", "gray", "Follows lines, strokes or a gray picture."))
MOST = 3  # at once
# MOSS-Image: name: ([(number of the map for the engine, how an ordinary picture becomes one)], what to say about it)
MAPS = {"depth": ([(2, "depth")], "Follows how near or far everything is."),
        "color": ([(1, "areas")], "Follows where things are: each thing is one flat area. The colors only tell the areas apart, so name the real colors in the prompt."),
        "color and depth": ([(1, "areas"), (2, "depth")], "Follows both the areas and the depth of one picture.")}
UNTIL = 0.6  # the share of the way from noise that the maps guide. The file was made for this: the rest is free for detail


def offered(deep):
    """MOSS-Image's controls for the page. ways: how the picture can be prepared."""
    return [{"name": n, "prepare": parts[0][1] if deep or n == "color" else "none", "ways": ["none", "areas"] if n == "color" else ["none", "depth"] if n == "depth" else ["areas"], "about": about if deep or n == "color" else about + " Needs a depth map: near is white, far is black."} for n, (parts, about) in MAPS.items() if deep or len(parts) == 1]


def maps(rows, file, number, wrong, deep=False):
    """What a request to MOSS-Image says under "control": ([(path, strength, how, picture or None)], [what the engine gets to know about each: the map's number and until when it guides])."""
    rows = rows if isinstance(rows, list) else [rows]
    out, more, seen = [], [], set()
    for r in rows:
        if not isinstance(r, dict): raise wrong("control must be an object with name and image, or a list of them")
        name, how, until = r.get("name"), r.get("prepare"), number(r, "until", UNTIL, 0.05, 1)
        if not isinstance(name, str) or name not in MAPS: raise wrong("MOSS-Image's control can be " + ", ".join(MAPS))
        parts = MAPS[name][0]
        if len(parts) > 1 and how not in (None, "areas"): raise wrong(f"{name} makes both maps from one picture: leave prepare out")
        try: im = None if r.get("image") is None else edits.read(r["image"], "control picture")
        except pictures.BadImage as x: raise wrong(str(x))
        k = number(r, "strength", 1.0, 0, 2)
        for at, usual in parts:
            if at in seen: raise wrong("there can be one color map and one depth map")
            seen.add(at)
            way = usual if len(parts) > 1 else ("none" if usual == "depth" and not deep else usual) if how is None else how
            if way not in ("none", usual): raise wrong(f"prepare can be none or {usual} for {name}")
            if way == "depth" and not deep: raise wrong("this server cannot make depth maps: that needs Depth Anything 3, set under Image model on the page")
            if k: out.append((str(file), k, way, im)); more.append((at, until))
    if len({u for _, u in more}) > 1: raise wrong("until must be the same for both maps")
    return out, more


def areas(im):
    """Flat areas of color, as a map of where things are: small detail goes, then the colors are brought down to a few."""
    from PIL import Image, ImageFilter
    small = im.copy(); small.thumbnail((320, 320), Image.Resampling.LANCZOS)
    for _ in range(3): small = small.filter(ImageFilter.MedianFilter(7))
    flat = small.quantize(12, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).convert("RGB").filter(ImageFilter.ModeFilter(7))
    return flat.resize(im.size, Image.Resampling.NEAREST)


def usual(name, deep=False):
    """(how, words) for a control file by its name. deep: can this server make depth maps?"""
    if deep and "depth" in name.lower(): return "depth", "Follows how near or far everything is."
    return next(((how, words) for part, how, words in TRAINED if part in name.lower()), ("none", "Give it the kind of picture it was trained on."))


def lines(im, white_on_black=False):
    """A line drawing of a picture: what is darker than the brightest place around it, with the strongest lines brought to full black."""
    from PIL import ImageChops, ImageFilter
    g = im.convert("L").filter(ImageFilter.GaussianBlur(0.8))
    d = ImageChops.difference(g.filter(ImageFilter.MaxFilter(7)), g)
    count, left, top = d.histogram(), im.width * im.height * 0.04, 255
    while top and (left := left - count[top]) > 0: top -= 1
    low, high = max(6, top * 0.15), max(top, 40)
    return d.point(lambda v: int(min(255, max(0, (v - low) * 255 / (high - low)))) ^ (0 if white_on_black else 255))


def prepare(im, w, h, how):
    """The picture as the engine wants it: w x h x 3 bytes."""
    from PIL import Image, ImageOps
    im = ImageOps.fit(im, (w, h), Image.Resampling.LANCZOS)
    if how in ("lines", "strokes"): im = lines(im, how == "strokes")
    elif how == "gray": im = im.convert("L")
    elif how == "areas": im = areas(im.convert("RGB"))
    return im.convert("RGB").tobytes()


def read(rows, files, number, wrong, deep=False):
    """What a request says under "control", one object or a list: [(path, strength, how, picture or None)]. files: {name: path}. number: images.number; wrong: the error to raise. deep: as in usual()."""
    rows = rows if isinstance(rows, list) else [rows]
    if len(rows) > MOST: raise wrong(f"at most {MOST} control files can steer a picture")
    out = []
    for r in rows:
        if not isinstance(r, dict): raise wrong("control must be an object with name and image, or a list of them")
        name, how = r.get("name"), r.get("prepare")
        if not isinstance(name, str) or name not in files: raise wrong(f"there is no control file named {name}")
        if str(files[name]) in (o[0] for o in out): raise wrong(f"the control file {name} is named twice")
        if how is None: how = usual(name, deep)[0]
        if how not in HOWS: raise wrong("prepare can be " + ", ".join(HOWS))
        if how == "depth" and not deep: raise wrong("this server cannot make depth maps: that needs Depth Anything 3, set under Image model on the page")
        try: im = None if r.get("image") is None else edits.read(r["image"], "control picture")
        except pictures.BadImage as x: raise wrong(str(x))
        if k := number(r, "strength", 1.0, 0, 2): out.append((str(files[name]), k, how, im))
    return out
