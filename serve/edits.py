"""Pictures that start from a picture: what a request gives (image, mask or areas, strength), brought to the size and form the engine wants. Needs Pillow."""
import io, math
import pictures

STEP = 64  # both sides are multiples of this
CELL = 16  # the engine changes or keeps blocks of this many pixels


def near(w, h, most, usual):
    """The size for a picture made from one of w x h pixels: its own if the engine can make that, otherwise one of about its shape."""
    fits = lambda a, b: 256 <= a <= 2048 and 256 <= b <= 2048 and a * b <= most
    if w % STEP == h % STEP == 0 and fits(w, h): return w, h
    goal = max(256 * 256, min(w * h, usual))
    sides = range(256, 2049, STEP)
    return min(((a, b) for a in sides for b in sides if fits(a, b)), key=lambda s: 3 * abs(math.log(s[0] * h / (s[1] * w))) + abs(math.log(s[0] * s[1] / goal)))


def small(w, h, edge=384):
    """The size of AnyPaint's reference for a picture of w x h: its shape, the longer side about 384 pixels, in steps the engine has kernels for."""
    fits = ((a, b) for a in range(64, edge + 1, 64) for b in range(32, edge + 1, 32) if a * b % 4096 == 0 and max(a, b) >= edge - 64)
    return min(fits, key=lambda s: (3 * abs(math.log(s[0] * h / (s[1] * w))) - math.log(max(s)), s))


def read(url, what):
    """The picture of a data URL, upright and without transparency."""
    try: from PIL import Image, ImageOps
    except ImportError: raise pictures.BadImage("reading images needs Pillow: pip install pillow")
    raw = pictures.decode(url)
    try:
        with Image.open(io.BytesIO(raw), formats=pictures.KINDS) as im:
            if im.width * im.height > 100_000_000: raise pictures.BadImage(f"the {what} is larger than 100 megapixels")
            im = ImageOps.exif_transpose(im)
            if im.has_transparency_data: im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im.convert("RGBA"))
            return im.convert("RGB")
    except pictures.BadImage: raise
    except Exception as x: raise pictures.BadImage(f"the {what} cannot be read ({type(x).__name__}); PNG, JPEG, WebP, GIF and BMP work")


def marked(mask, areas, w, h):
    """A picture of w x h in black and white: white is what may change. areas: [left, top, right, bottom] from 0 to 1000."""
    from PIL import Image, ImageDraw, ImageOps
    if mask is not None: return ImageOps.fit(read(mask, "mask").convert("L"), (w, h), Image.Resampling.BILINEAR).point(lambda v: 255 if v > 127 else 0)
    if not isinstance(areas, list) or not 1 <= len(areas) <= 40: raise pictures.BadImage("areas must be a list of up to 40 boxes")
    out = Image.new("L", (w, h))
    for a in areas:
        if not isinstance(a, list) or len(a) != 4 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1000 for v in a): raise pictures.BadImage("each area is [left, top, right, bottom], numbers from 0 to 1000")
        x0, x1, y0, y1 = *sorted((a[0], a[2])), *sorted((a[1], a[3]))
        ImageDraw.Draw(out).rectangle((int(x0 * w / 1000), int(y0 * h / 1000), max(int(x0 * w / 1000), math.ceil(x1 * w / 1000) - 1), max(int(y0 * h / 1000), math.ceil(y1 * h / 1000) - 1)), fill=255)
    return out


class Edit:
    """What the engine gets: source (width x height x 3 bytes), small (what look() makes) and mask (a byte for each block, 1 where it may change, or empty)."""
    def __init__(self, image, mask, areas, w, h):
        from PIL import Image, ImageFilter, ImageOps
        self.size = (w, h)
        self.paper = ImageOps.fit(image, (w, h), Image.Resampling.LANCZOS)
        self.source, self.mask, self.soft, self.small, self.small_size = self.paper.tobytes(), b"", None, b"", (0, 0)
        if mask is None and areas is None: return
        cells = marked(mask, areas, w, h).resize((w // CELL, h // CELL), Image.Resampling.BOX).point(lambda v: 1 if v else 0)
        self.mask = cells.tobytes()
        if not any(self.mask): raise pictures.BadImage("the mask marks nothing: white is what may change")
        hard = cells.point(lambda v: 255 if v else 0).resize((w, h), Image.Resampling.NEAREST)
        self.hard = hard
        # Outside the marked blocks the old pixels come back, so that many edits in a row do not wear them down. The change from one to the other takes about 16 pixels.
        self.soft = Image.composite(hard, hard.filter(ImageFilter.MaxFilter(17)).filter(ImageFilter.GaussianBlur(5)), hard)

    def look(self):
        """AnyPaint's reference: the whole picture, small, with the marked places in the median colour of the rest."""
        from PIL import Image, ImageChops, ImageStat
        rest = ImageChops.invert(self.hard)
        fill = tuple(int(v) for v in ImageStat.Stat(self.paper, rest if rest.getbbox() else None).median)
        self.small_size = small(*self.size)
        im = Image.composite(Image.new("RGB", self.size, fill), self.paper, self.hard).resize(self.small_size, Image.Resampling.LANCZOS)
        self.small = im.tobytes()

    def finish(self, rgb):
        if not self.soft: return rgb
        from PIL import Image
        return Image.composite(Image.frombytes("RGB", self.size, rgb), self.paper, self.soft).tobytes()
