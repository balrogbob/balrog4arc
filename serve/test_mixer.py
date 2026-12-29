"""python serve/test_mixer.py: mixes small made-up files and compares the results with sums done another way. Needs no model and no graphics card."""
import ctypes, json, os, pathlib, struct, tempfile, time
import numpy as np
import cores, mixer as m

R = np.random.default_rng(3)
DIR = pathlib.Path(tempfile.mkdtemp(prefix="mixer-"))
Q = json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}).encode()


def save(name, tensors, meta=None):
    head, body = {"__metadata__": meta} if meta else {}, b""
    for k, (kind, shape, b) in tensors.items(): head[k] = {"dtype": kind, "shape": list(shape), "data_offsets": [len(body), len(body) + len(b)]}; body += b
    t = json.dumps(head).encode(); p = DIR / name; p.write_bytes(struct.pack("<Q", len(t)) + t + body)
    return p


def turn(x):
    """The rotation as the engine does it (cpu_moss.hpp), step by step, not as a matrix."""
    x = x.copy()
    for s in (1, 4, 16, 64):
        y = x.reshape(len(x), -1, 4, s); h = y.sum(2, keepdims=True) / 2; x = (h - y[:, :, ::-1]).reshape(x.shape)
    return x


def lora(name, parts, alpha=None, style="dots", r=4):
    t, whole = {}, {}
    for n, N, K in parts:
        down, up = R.normal(size=(r, K)).astype(np.float32), R.normal(size=(N, r)).astype(np.float32) * 0.01; down, up = [((a.view(np.uint32) >> 16) << 16).view(np.float32) for a in (down, up)]
        base, a, b = ("diffusion_model." + n, "lora_A", "lora_B") if style == "dots" else ("lora_unet_" + n.replace(".", "_"), "lora_down", "lora_up")
        t[f"{base}.{a}.weight"] = ("BF16", down.shape, m.packed(down, "BF16")); t[f"{base}.{b}.weight"] = ("BF16", up.shape, m.packed(up, "BF16"))
        if alpha is not None: t[base + ".alpha"] = ("F32", (), np.float32(alpha).tobytes())
        whole[n] = up @ down * ((alpha if alpha is not None else r) / r)
    return save(name, t), whole


def model(name, seed, prefix="", per_row=True, turned=True, quant=True, wide=256):
    r, t, real = np.random.default_rng(seed), {}, {}
    for n, N in (("layers.0.proj.qkv", 96), ("layers.0.proj.o", 32)):
        w = r.normal(size=(N, wide)).astype(np.float32) * (0.01 + r.random((N, 1)).astype(np.float32) * 0.05); w = turn(w) if turned else w
        top = np.abs(w).max(1, keepdims=True) if per_row else np.full((N, 1), np.abs(w).max(), np.float32); s = (top / 127).astype(np.float32); i = np.rint(w / s).astype(np.int8)
        t[prefix + n + ".weight_scale"] = ("F32", s.shape, s.tobytes()); t[prefix + n + ".weight"] = ("I8", i.shape, i.tobytes()); real[n] = turn(i * s) if turned else i * s
        if quant: t[prefix + n + ".comfy_quant"] = ("U8", (len(Q if turned else b"{}"),), Q if turned else b"{}")
    d = r.normal(size=(32, 64)).astype(np.float32); t[prefix + "final.weight"] = ("F16", d.shape, d.astype(np.float16).tobytes()); real["final"] = d.astype(np.float16).astype(np.float32)
    b = r.normal(size=32).astype(np.float32); t[prefix + "final.bias"] = ("F32", b.shape, b.tobytes()); real["bias"] = b
    return save(name, t, {"workflow": "private", "quantized_layers": "2"}), real


def product(path):
    l = m.Lora(path); out = {}
    for k, p in l.parts.items(): u, d = l.pair(k, 1.0); out[k] = u @ d
    l.file.close(); return out


def matrix(path, n, prefix=""):
    f = m.File(path); v = m.rows_of(f, prefix + n); t = m.turned(f, prefix + n); f.close(); return turn(v) if t else v


def refuses(word, f, *a, **k):
    try: f(*a, **k)
    except m.MixError as x: assert word in str(x), x; assert not list(DIR.glob("*.part")); return
    raise AssertionError("this should have been refused: " + word)


near = lambda a, b, e: np.abs(a - b).max() <= e * max(np.abs(b).max(), 1e-9)

# the rotation: the matrix does what the engine does, and undoes itself
h, x = m.turner(256), R.normal(size=(5, 512)).astype(np.float32)
assert near((x.reshape(-1, 256) @ h).reshape(x.shape), turn(x), 1e-6) and near(h @ h, np.eye(256), 1e-6)

# bf16: rounded to the nearest, and what is bf16 already stays
v = R.normal(size=4000).astype(np.float32); back = (np.frombuffer(m.packed(v, "BF16"), np.uint16).astype(np.uint32) << 16).view(np.float32)
assert np.abs(back / v - 1).max() <= 2 ** -8 and m.packed(back, "BF16") == m.packed(v, "BF16")

# four LoRAs, named in two ways, with and without alpha, not all with the same matrices
Pq, Po = ("layers.0.proj.qkv", 96, 256), ("layers.0.proj.o", 32, 256)
four = [lora("a.safetensors", [Pq, Po]), lora("b.safetensors", [Pq], 2.0, "kohya"), lora("c.safetensors", [Pq, Po], 8.0), lora("d.safetensors", [Po], 1.0, "kohya", 8)]; force = [0.5, 0.8, -0.3, 1.0]
want = {n.replace(".", "_"): sum(s * w[n] for (_, w), s in zip(four, force) if n in w) for n, *_ in (Pq, Po)}
got = m.loras([(p, s) for (p, _), s in zip(four, force)], DIR / "four.safetensors"); have = product(DIR / "four.safetensors")
assert got["kept"] == 1 and have.keys() == want.keys() and all(near(have[k], want[k], 0.01) for k in want)
f = m.File(DIR / "four.safetensors"); assert f.shape("diffusion_model.layers.0.proj.o.lora_A.weight") == (16, 256) and "a.safetensors" in f.meta["merge_recipe"] and str(DIR) not in f.meta["merge_recipe"]; f.close()

# more matrices than are worked on ahead: each still gets its own numbers, and a stopped run ends cleanly
many = [(f"layers_{i}_x", 24 + 8 * (i % 3), 40 + 8 * (i % 5)) for i in range(3 * m.AHEAD + 1)]; (f1, w1), (f2, w2) = lora("m1.safetensors", many), lora("m2.safetensors", many)
m.loras([(f1, 0.5), (f2, -1.5)], DIR / "many.safetensors", 8); got = product(DIR / "many.safetensors")
assert all(np.abs(got[n] - (0.5 * w1[n] - 1.5 * w2[n])).max() < 2e-3 for n, *_ in many)
m.loras([(f1, 0.5), (f2, -1.5)], DIR / "few.safetensors", 5); got = product(DIR / "few.safetensors")
for n, *_ in many: u, s, v = np.linalg.svd(0.5 * w1[n] - 1.5 * w2[n]); assert np.abs(got[n] - (u[:, :5] * s[:5]) @ v[:5]).max() < 3e-3, n
calls = []
try: m.loras([(f1, 1), (f2, 1)], DIR / "cut.safetensors", 5, lambda: calls.append(1) or len(calls) > 9); assert False
except m.Stopped: assert not list(DIR.glob("cut*"))

# Windows may not put the server's work on the slow cores
if os.name == "nt":
    k = ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    held = cores.State(1, 1, 1)
    if k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(held), 12): assert cores.full_speed()

# brought down to rank 6: as good as the best there is
got = m.loras([(p, s) for (p, _), s in zip(four, force)], DIR / "six.safetensors", 6); have = product(DIR / "six.safetensors"); left = of = 0
for k, w in want.items():
    s = np.linalg.svd(w, compute_uv=False); left += (s[6:] ** 2).sum(); of += (s ** 2).sum(); assert np.linalg.norm(have[k] - w) <= np.sqrt((s[6:] ** 2).sum()) * 1.02 + 1e-3 * np.linalg.norm(w)
assert abs(got["kept"] - (1 - left / of)) < 0.01 and got["size"] < (DIR / "four.safetensors").stat().st_size
only = lora("kohya.safetensors", [Po], 1.0, "kohya")[0]; m.loras([(only, 1.0), (four[3][0], 1.0)], DIR / "k2.safetensors"); f = m.File(DIR / "k2.safetensors"); assert "lora_unet_layers_0_proj_o.lora_down.weight" in f.tensors; f.close()

# image models: named with and without a prefix, one scale for all rows or one each
A, B, C = model("one.safetensors", 1), model("two.safetensors", 2, "model.diffusion_model."), model("three.safetensors", 3, per_row=False)
m.models([(A[0], 1), (B[0], 2), (C[0], 1)], DIR / "mix.safetensors")
for n in ("layers.0.proj.qkv", "layers.0.proj.o"): assert near(matrix(DIR / "mix.safetensors", n), A[1][n] / 4 + B[1][n] / 2 + C[1][n] / 4, 0.02)
f = m.File(DIR / "mix.safetensors"); assert near(f.floats("final.weight"), A[1]["final"] / 4 + B[1]["final"] / 2 + C[1]["final"] / 4, 1e-3) and near(f.floats("final.bias"), A[1]["bias"] / 4 + B[1]["bias"] / 2 + C[1]["bias"] / 4, 1e-6)
extra = m.File(B[0]); more = {k: (extra.type(k), extra.shape(k), extra.raw(k)) for k in extra.tensors}; extra.close(); both = save("vae.safetensors", more | {f"vae.x{i}.weight": ("F32", (2,), b"\1" * 8) for i in range(40)}); m.models([(A[0], 1), (both, 1)], DIR / "v1.safetensors"); m.models([(both, 1), (A[0], 1)], DIR / "v2.safetensors")
g = m.File(DIR / "v2.safetensors"); assert g.raw("vae.x3.weight") == b"\1" * 8 and near(g.floats("model.diffusion_model.final.weight"), (A[1]["final"] + B[1]["final"]) / 2, 1e-3); g.close()
assert f.raw("layers.0.proj.o.comfy_quant") == Q and f.meta["quantized_layers"] == "2" and "workflow" not in f.meta; f.close()

# LoRAs into a model: joined q, k and v, and a matrix that is not int8
split, ws = lora("split.safetensors", [("layers.0.proj.q", 32, 256), ("layers.0.proj.k", 32, 256), ("layers.0.proj.v", 32, 256)]); fin, wf = lora("fin.safetensors", [("final", 32, 64)])
for base, prefix in ((A, ""), (B, "model.diffusion_model."), (model("flat.safetensors", 4, turned=False), "")):
    m.bake(base[0], [(four[0][0], 0.7), (four[1][0], 1.0), (split, 0.5), (fin, 2.0)], DIR / "baked.safetensors"); w = base[1]["layers.0.proj.qkv"] + 0.7 * four[0][1]["layers.0.proj.qkv"] + four[1][1]["layers.0.proj.qkv"] + 0.5 * np.concatenate([ws[f"layers.0.proj.{c}"] for c in "qkv"])
    assert near(matrix(DIR / "baked.safetensors", "layers.0.proj.qkv", prefix), w, 0.02) and near(matrix(DIR / "baked.safetensors", "layers.0.proj.o", prefix), base[1]["layers.0.proj.o"] + 0.7 * four[0][1]["layers.0.proj.o"], 0.02)
    f = m.File(DIR / "baked.safetensors"); assert near(f.floats(prefix + "final.weight"), base[1]["final"] + 2 * wf["final"], 2e-3); f.close(); (DIR / "baked.safetensors").unlink()

# refused in words, with nothing left behind
bad = DIR / "bad.safetensors"
refuses("another shape", m.models, [(A[0], 1), (model("wide.safetensors", 5, wide=512)[0], 1)], bad)
refuses("rotated in only one", m.models, [(A[0], 1), (DIR / "flat.safetensors", 1)], bad)
refuses("does not say how", m.bake, model("mute.safetensors", 6, quant=False)[0], [(four[0][0], 1)], bad)
refuses("does not belong", m.bake, A[0], [(lora("odd.safetensors", [("layers.7.proj.o", 32, 256)])[0], 1)], bad)
refuses("another size", m.loras, [(four[0][0], 1), (lora("big.safetensors", [("layers.0.proj.o", 64, 256)])[0], 1)], bad)
refuses("DoRA", m.loras, [(four[0][0], 1), (save("dora.safetensors", {"x.dora_scale": ("F32", (1,), b"\0" * 4)}), 1)], bad)
refuses("kind of LoRA", m.loras, [(A[0], 1), (four[0][0], 1)], bad)
(DIR / "junk.safetensors").write_bytes(b"no"); refuses("not a .safetensors", m.loras, [(DIR / "junk.safetensors", 1), (four[0][0], 1)], bad)
whole = A[0].read_bytes(); (DIR / "cut.safetensors").write_bytes(whole[:-50]); refuses("cut off", m.models, [(A[0], 1), (DIR / "cut.safetensors", 1)], bad)
spare, m.SPARE = m.SPARE, 1 << 60; refuses("GB free", m.models, [(A[0], 1), (B[0], 1)], bad); m.SPARE = spare
assert not bad.exists()
for n in ("", "..", "a/b", "a\\b", "C:x", "con", "nul.txt", "x" * 130, "a\nb", ".x", "x."): refuses("plain name", m.file_name, n)
assert m.file_name("My mix 0.5") == "My mix 0.5.safetensors" == m.file_name("My mix 0.5.safetensors")

# the job behind the page
j = m.Mixer(); assert j.about() is None
def ended():
    for _ in range(500):
        if j.about()["state"] != "running": return j.about()
        time.sleep(0.01)
j.start("loras", [(four[0][0], 1), (four[2][0], 1)], DIR, "job"); a = ended(); assert a["state"] == "done" and (DIR / "job.safetensors").stat().st_size == a["size"] and "gone" not in a
refuses("already a file", j.start, "loras", [(four[0][0], 1), (four[2][0], 1)], DIR, "job"); refuses("twice", j.start, "loras", [(four[0][0], 1), (four[0][0], 1)], DIR, "z"); refuses("2 to", j.start, "models", [(A[0], 1)], DIR, "z")
j.start("models", [(A[0], 1), (DIR / "wide.safetensors", 1)], DIR, "z"); assert "another shape" in ended()["error"]
slow, m.packed = m.packed, lambda *a: (time.sleep(0.05), slow(*a))[1]
j.start("loras", [(four[0][0], 1), (four[2][0], 1)], DIR, "z"); refuses("another file", j.start, "loras", [(four[0][0], 1), (four[2][0], 1)], DIR, "y"); j.stop(); assert ended()["state"] == "stopped"; m.packed = slow
assert not list(DIR.glob("*.part")) and not (DIR / "z.safetensors").exists()
import shutil; shutil.rmtree(DIR)
print("all right")
