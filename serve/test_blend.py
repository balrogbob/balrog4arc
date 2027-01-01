"""Checks how a request names a second image model, and what moss.exe is told: python serve/test_blend.py. Needs no engine."""
import pathlib
import images

A, B, V = (pathlib.Path("C:/m") / n for n in ("a.safetensors", "sub/b.safetensors", "v.safetensors"))


class Shelf:
    def __init__(self, files): self.f = files
    def files(self): return self.f
    def usual(self, f): return next(iter(f), None)


shelves = {"model": Shelf({"a": A, "sub/b": B}), "image_vae": Shelf({"v": V}), "loras": Shelf({})}
ask = lambda **b: images.request({"prompt": "x", "seed": 1} | b, shelves, None)


def refused(want, **b):
    try: ask(**b)
    except images.BadRequest as x: assert want in str(x), x; return
    raise AssertionError(b)


plain = images.line(3, ask(), 1)
assert plain.split(b"\n")[0].endswith(b" 0 0 0 0") and plain.endswith(str(V).encode())  # word for word what it was before there were blends
for b in ({"checkpoint2": "a"}, {"checkpoint2": "sub/b", "checkpoint2_share": 0}, {"checkpoint2": "sub/b", "checkpoint2_share": 1e-300}, {"checkpoint2": ""}, {"checkpoint2": None}): assert images.line(3, ask(**b), 1) == plain, b
r = ask(checkpoint2="sub/b", checkpoint2_share=0.3)
assert (r["model"], r["second"], r["share"]) == (str(A), str(B), 0.3) and ask(checkpoint2="sub/b")["share"] == 0.5 and ask(checkpoint="sub/b", checkpoint2="a")["second"] == str(A)
got = images.line(3, r, 1); assert got.split(b"\n")[0].endswith(b" 0 0 0 0 %d 0.3 0" % len(str(B))) and got.endswith(str(V).encode() + str(B).encode())
for bad in (str(B), "../b", "c"): refused("no image model named", checkpoint2=bad)
refused("no image model named", checkpoint2=["a"]); refused("checkpoint2_share must", checkpoint2="sub/b", checkpoint2_share=1.2); refused("checkpoint2_share must", checkpoint2="sub/b", checkpoint2_share=-0.1); refused("checkpoint2_share must", checkpoint2="sub/b", checkpoint2_share="x"); refused("needs checkpoint2", checkpoint2_share=0.5)
import view_sheets
p = view_sheets.plan({"object": "a mug", "checkpoint2": "sub/b", "checkpoint2_share": 0.4}, "arc"); assert view_sheets.drafted(p)["checkpoint2_share"] == 0.4 and view_sheets.side(p, "front", None)["checkpoint2"] == "sub/b"
print("all right")
