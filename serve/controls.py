"""Control pictures for Anima's control files (ControlNet-LLLite): a second picture, such as a line drawing, that steers the one that is made. Each file was trained on one kind of picture;
prepare() makes that kind from an ordinary one. Depth maps need Depth Anything 3 (depths.py): the engine makes them after this. Needs Pillow."""
import edits, pictures

HOWS = ("none", "gray", "lines", "strokes", "depth")  # as it is; without colour; black lines on white; white lines on black; a depth map
# What a file with this in its name was trained on, after its author's model card: (how to prepare an ordinary picture, what to say about it)
TRAINED = (("lineart", "lines", "Follows a line drawing, black on white."), ("scribble", "strokes", "Follows rough strokes, white on black."), ("depth", "none", "Needs a depth map: near is white, far is black."),
           ("pose", "none", "Needs a DWPose skeleton in its usual colours. Name the pose in the prompt, too."), ("any-test", "gray", "Follows lines, strokes or a gray picture."))
MOST = 3  # at once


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
