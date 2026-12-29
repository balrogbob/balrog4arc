"""Cuts objects out of pictures with BiRefNet (bin/cutout.exe), for the 3D engine. It finds the object on any background, while the rule in sheets.py needs a plain one.

A soft edge is of no use there: its pixels hold some of the background's colour, which would end up on the 3D model. So the masks from here are hard, and a pixel smaller than the object."""
import collections, hashlib, pathlib, subprocess, sys, threading
import numpy as np
import cores
from PIL import Image
from sheets import Failed

SIDE, NEEDS = 1024, 1.9  # what the model looks at; GiB of video memory that must be free (it takes 1.2)
PROGRAM = pathlib.Path(__file__).resolve().parent.parent / "bin" / "cutout.exe"
kept, lock = collections.OrderedDict(), threading.Lock()  # the last masks: the page shows the views before it asks for the model


def ready(model): return bool(model) and pathlib.Path(model).is_file() and PROGRAM.is_file()


def hard(soft, size):
    """The mask at the picture's size: object or not, without the outermost pixel, whose colour is mixed with the background's."""
    m = np.asarray(Image.fromarray(soft).resize(size, Image.BICUBIC)) > 127; p = np.pad(m, 1, mode="edge")
    return (m & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]).astype(np.float32)


class Cutter:
    """Called with a list of pictures, it returns a mask for each. The program starts when it is first needed, and ends with close(), which frees the memory."""

    def __init__(self, model, env=None, limit=90): self.model, self.env, self.limit, self.p, self.used = str(model), env, limit, None, False

    def __enter__(self): return self

    def __exit__(self, *_): self.close()

    def close(self):
        p, self.p = self.p, None
        if not p: return
        for f in (p.stdin, p.stdout):
            try: f.close()
            except OSError: pass
        try: p.wait(10)
        except subprocess.TimeoutExpired: p.kill(); p.wait()

    def one(self, im):
        data = im.convert("RGB").resize((SIDE, SIDE), Image.BICUBIC).tobytes(); key = self.model, hashlib.sha256(data).digest()
        with lock:
            if key in kept: kept.move_to_end(key); return kept[key]
        try:
            if not self.p: self.p = subprocess.Popen([str(PROGRAM), "--model", self.model, "--limit", str(self.limit)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr, env=self.env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)); cores.full_speed(self.p)
            self.p.stdin.write(data); self.p.stdin.flush(); got = self.p.stdout.read(SIDE * SIDE)  # the program ends itself after its time limit
        except OSError as x: self.close(); raise Failed(str(x))
        if len(got) != SIDE * SIDE: self.close(); raise Failed("the program that cuts objects out ended early")
        m = np.frombuffer(got, np.uint8).reshape(SIDE, SIDE)
        with lock:
            kept[key] = m
            while len(kept) > 24: kept.popitem(False)
        return m

    def __call__(self, pictures): out = [hard(self.one(im), im.size) for im in pictures]; self.used = True; return out
