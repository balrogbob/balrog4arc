"""Images in requests: from a data URL to the pixels the vision encoder wants. Needs Pillow."""
import base64, binascii, hashlib, io, math

CELL = 32  # one token covers 32 x 32 pixels, for Inkling 40 x 40, for Muse-Glimmer 28 x 28
KINDS = ("PNG", "JPEG", "WEBP", "GIF", "BMP")


class BadImage(Exception): pass


def fit(w, h, most, least=8):
    """The size an image is resized to: multiples of 32, its shape kept, between `least` and `most` tokens. The rule of Qwen's own preprocessor."""
    a, b = round(h / CELL) * CELL, round(w / CELL) * CELL
    if a * b > most * CELL * CELL:
        k = math.sqrt(h * w / (most * CELL * CELL))
        a, b = math.floor(h / k / CELL) * CELL, math.floor(w / k / CELL) * CELL
    elif a * b < least * CELL * CELL:
        k = math.sqrt(least * CELL * CELL / (h * w))
        a, b = math.ceil(h * k / CELL) * CELL, math.ceil(w * k / CELL) * CELL
    a, b = max(CELL, a), max(CELL, b)
    if a * b > most * CELL * CELL:  # a very long strip
        if a > b: a = most * CELL * CELL // b // CELL * CELL
        else: b = most * CELL * CELL // a // CELL * CELL
    return b, a


def grid(w, h, most, cell):
    """The size an image is resized to for Muse-Glimmer: whole cells, at most `most`, as close to its shape as rounding up or down allows. The rule of its own preprocessor."""
    a, b = h / cell, w / cell
    if a * b > most: a, b = math.sqrt(most * h / w), math.sqrt(most * w / h)
    fits = [(abs(y / x - h / w), -y * x, x, y) for y in (math.floor(a), math.ceil(a)) for x in (math.floor(b), math.ceil(b)) if y and x and y * x <= most]
    x, y = min(fits)[2:] if fits else (min(most, max(1, round(b))), min(most, max(1, round(a))))
    return x * cell, y * cell


def shrink(w, h, most, cell):
    """The size an image is made smaller to, for a model that wants its pictures filled up instead of stretched (Inkling): at most `most` cells, and 4,096 pixels a side."""
    cells = lambda k: math.ceil(max(1, int(w * k)) / cell) * math.ceil(max(1, int(h * k)) / cell)
    k = min(1.0, 4096 / w, 4096 / h)
    if cells(k) > most:
        low = 0.0
        for _ in range(40):
            mid = (low + k) / 2
            if cells(mid) > most: k = mid
            else: low = mid
        k = low
    return max(1, int(w * k)), max(1, int(h * k))


def board(size):
    """A checkerboard of 8 x 8 pixels in two greys, which Inkling's own preprocessor puts behind transparent pictures."""
    from PIL import Image
    small = Image.new("L", (size[0] // 8 + 1, size[1] // 8 + 1))
    small.putdata([204 if (x + y) % 2 == 0 else 153 for y in range(small.height) for x in range(small.width)])
    return small.resize((small.width * 8, small.height * 8), Image.Resampling.NEAREST).crop((0, 0, *size)).convert("RGBA")


def decode(url):
    """The bytes of a data URL. Addresses on the web are refused: this server talks to no other machine."""
    if not isinstance(url, str): raise BadImage("an image needs a url")
    if not url.startswith("data:"): raise BadImage("send images as data URLs (data:image/png;base64,...): this server does not fetch addresses")
    head, _, body = url.partition(",")
    if not head.endswith(";base64"): raise BadImage("the image's data URL must be base64")
    try: return base64.b64decode(body, validate=True)
    except (binascii.Error, ValueError): raise BadImage("the image's base64 is damaged")


def scaled(url, most, cell=CELL):
    try: from PIL import Image, ImageOps
    except ImportError: raise BadImage("reading images needs Pillow: pip install pillow")
    raw = decode(url)
    try:
        with Image.open(io.BytesIO(raw), formats=KINDS) as im:
            if im.width * im.height > 100_000_000: raise BadImage("the image is larger than 100 megapixels")
            im = ImageOps.exif_transpose(im)
            if im.has_transparency_data: im = Image.alpha_composite(Image.new("RGBA", im.size, "white") if cell != 40 else board(im.size), im.convert("RGBA"))
            im = im.convert("RGB")
    except BadImage: raise
    except Exception as x: raise BadImage(f"the image cannot be read ({type(x).__name__}); PNG, JPEG, WebP, GIF and BMP work")
    if cell == 28: return im.resize(grid(*im.size, most, cell), Image.Resampling.LANCZOS)
    if cell != CELL:
        size = shrink(*im.size, most, cell)
        if size != im.size: im = im.resize(size, Image.Resampling.BICUBIC)
        full = Image.new("RGB", tuple(math.ceil(x / cell) * cell for x in size))  # black to the right and below
        full.paste(im)
        return full
    size = fit(*im.size, most)
    if size != im.size: im = im.resize(size, Image.Resampling.BICUBIC)
    return im


def load(url, most, cell=CELL):
    """(key, width, height, RGB bytes) for one image."""
    im = scaled(url, most, cell)
    px = im.tobytes()
    return hashlib.sha256(b"%d %d " % im.size + px).hexdigest()[:32], *im.size, px


def png(url, most):
    out = io.BytesIO()
    scaled(url, most).save(out, "PNG")
    return out.getvalue()


def shorten(v):
    """A copy of a request without the image data, for the monitor."""
    if isinstance(v, str): return f"[{v[5:v.find(';')]}, {len(v) * 3 // 4096:,} KB]" if v.startswith("data:") and len(v) > 200 else v
    if isinstance(v, list): return [shorten(x) for x in v]
    if isinstance(v, dict): return {k: shorten(x) for k, x in v.items()}
    return v
