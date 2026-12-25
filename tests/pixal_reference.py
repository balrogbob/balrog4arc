"""Reference values for the 3D engine (Pixal3D, several views): the network in plain PyTorch, 32-bit floats on the CPU.

    PYTHON tests/pixal_reference.py eyes   --eyes DINO_NAF.safetensors --sheet SHEET.png --out eyes.safetensors
    PYTHON tests/pixal_reference.py flow   --model PIXAL3D.safetensors --case eyes.safetensors --out flow.safetensors
    PYTHON tests/pixal_reference.py decode --shape SHAPE_VAE.safetensors --colour TEXTURE_VAE.safetensors --case latents.safetensors --out decode.safetensors

Follows TencentARC/Pixal3D and microsoft/TRELLIS.2 (MIT) and valeoai/NAF (Apache-2.0). test_pixal compares our engine with the files. latents.safetensors is what
"pixal --latents FILE" leaves behind: a random latent would lead the decoders to places they never see.
"""
import argparse, math, time
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

DIST, FOV = 3.1192049980163574, 0.3490658503988659
F0 = torch.tensor([[1, 0, 0, 0], [0, 0, -1, -DIST], [0, 1, 0, 0], [0, 0, 0, 1.0]])
CAMS = {0: F0, 90: torch.tensor([[0, 0, 1, DIST], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]]), 180: torch.tensor([[-1, 0, 0, 0], [0, 0, 1, DIST], [0, 1, 0, 0], [0, 0, 0, 1.0]]), 270: torch.tensor([[0, 0, -1, -DIST], [-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])}
AZIMUTH = [0, 270, 180, 90]  # front, the side whose picture faces right, back, the other side


def views(sheet):
    """Four figures side by side on black, each cut out and put into the middle of a square 1.1 times its longer side."""
    import numpy as np
    from PIL import Image
    im = Image.open(sheet).convert("RGB"); a = np.asarray(im).max(2) > 12; col = a.sum(0) > 2; runs = []; at = None
    for x in range(len(col) + 1):
        on = x < len(col) and col[x]
        if on and at is None: at = x
        if not on and at is not None: runs.append((at, x)); at = None
    runs = sorted(sorted(runs, key=lambda r: r[0] - r[1])[:4]); assert len(runs) == 4, runs; out = []
    for x0, x1 in runs:
        rows = np.nonzero(a[:, x0:x1].sum(1) > 2)[0]; y0, y1 = rows[0], rows[-1] + 1; s = int(max(x1 - x0, y1 - y0) * 1.1); c = Image.new("RGB", (s, s)); c.paste(im.crop((x0, y0, x1, y1)), ((s - (x1 - x0)) // 2, (s - (y1 - y0)) // 2)); out.append(np.asarray(c.resize((1024, 1024), Image.LANCZOS)))
    return torch.tensor(np.stack(out))


def rope2d(h, w, periods):
    y, x = torch.meshgrid((torch.arange(h) + .5) / h * 2 - 1, (torch.arange(w) + .5) / w * 2 - 1, indexing="ij"); a = 2 * math.pi * torch.stack([y, x], -1).reshape(-1, 2, 1) / periods; return a.flatten(1)


def turn(x, a):  # the first half of the channels pairs with the second
    d = x.shape[-1] // 2; p, q = x[..., :d], x[..., d:]; c, s = a.cos(), a.sin(); return torch.cat([p * c - q * s, q * c + p * s], -1)


def dino(f, img):
    """img: [V, 3, H, W], 0 .. 1. Returns [V, 5 + patches, 1024], normalized without the learned norm."""
    g = f.get_tensor; m, s = torch.tensor([.485, .456, .406])[:, None, None], torch.tensor([.229, .224, .225])[:, None, None]; V, h = len(img), img.shape[-1] // 16
    x = F.conv2d((img - m) / s, g("embeddings.patch_embeddings.weight"), g("embeddings.patch_embeddings.bias"), stride=16).flatten(2).transpose(1, 2); x = torch.cat([g("embeddings.cls_token").expand(V, -1, -1), g("embeddings.register_tokens").expand(V, -1, -1), x], 1); ang = rope2d(h, h, 100.0 ** (torch.arange(16) / 16))
    for i in range(24):
        p = f"layer.{i}."; lin = lambda n, y: F.linear(y, g(p + n + ".weight"), None if n.endswith("k_proj") else g(p + n + ".bias")); y = F.layer_norm(x, (1024,), g(p + "norm1.weight"), g(p + "norm1.bias"), 1e-5)
        q, k, v = (lin("attention." + n + "_proj", y).reshape(V, -1, 16, 64).transpose(1, 2) for n in "qkv"); q, k = (torch.cat([z[:, :, :5], turn(z[:, :, 5:], ang)], 2) for z in (q, k))
        x = x + lin("attention.o_proj", F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(V, -1, 1024)) * g(p + "layer_scale1.lambda1")
        y = F.layer_norm(x, (1024,), g(p + "norm2.weight"), g(p + "norm2.bias"), 1e-5); x = x + lin("mlp.down_proj", F.gelu(lin("mlp.up_proj", y))) * g(p + "layer_scale2.lambda1")
    return F.layer_norm(x, (1024,))


def guide(f, img):
    """The upsampler's picture encoder: [V, 256, H, W]."""
    g = f.get_tensor; out = []
    for n, k in (("encoder", 1), ("sem_encoder", 3)):
        conv = lambda name, y: F.conv2d(F.pad(y, (k // 2,) * 4, mode="reflect") if k > 1 else y, g(name + ".weight"), g(name + ".bias")); x = conv(f"naf.image_encoder.{n}.0", img)
        for b in (1, 2):
            for c in (1, 2): q = f"naf.image_encoder.{n}.{b}."; x = conv(q + f"conv{c}", F.silu(F.group_norm(x, 8, g(q + f"norm{c}.weight"), g(q + f"norm{c}.bias"))))
        out.append(x)
    return torch.cat(out, 1)


def project(coords, R, cam):
    """Where the grid points stand in a picture, 0 .. 1, x and y."""
    p = coords.float() / (R - 1) * 2 - 1; p = torch.stack([p[:, 0], -p[:, 2], p[:, 1]], -1) / 2; w2c = torch.linalg.inv(cam); c = p @ w2c[:3, :3].T + w2c[:3, 3]; f = .5 / math.tan(FOV / 2); return torch.stack([f * c[:, 0] / -c[:, 2] + .5, -f * c[:, 1] / -c[:, 2] + .5], -1)


def lifted(z, enc, coords, R, size, target, periods):
    """The pictures' rows at every 3D point, averaged over the views. z: [V, h h, 1024]; enc: guide() or None. size: the pictures'; target: that of the upsampled map."""
    total = 0; h = int(math.isqrt(z.shape[1]))
    for v in range(len(z)):
        at = (project(coords, R, CAMS[AZIMUTH[v]]) * size + .5) / size; m = z[v].T.reshape(1, 1024, h, h); lr = F.grid_sample(m, (at * 2 - 1)[None, :, None], mode="bilinear", align_corners=False, padding_mode="border")[0, :, :, 0].T
        if enc is None: total = total + lr; continue
        e = F.adaptive_avg_pool2d(enc[v:v + 1], target); e = turn(e.reshape(4, 64, -1).transpose(1, 2), rope2d(target, target, periods)); k = F.adaptive_avg_pool2d(e.transpose(1, 2).reshape(1, 256, target, target), h).reshape(4, 64, h, h); d = target // h; val = z[v].T.reshape(4, 256, h, h)
        u = at * target - .5; b = u.floor().long(); fr = u - b; hr = 0
        for dy in (0, 1):
            for dx in (0, 1):
                x, y = (b[:, 0] + dx).clamp(0, target - 1), (b[:, 1] + dy).clamp(0, target - 1); wt = (fr[:, 0] if dx else 1 - fr[:, 0]) * (fr[:, 1] if dy else 1 - fr[:, 1]); q = e[:, y * target + x]; o = torch.arange(9)
                ky = ((y // d - 4).clamp(0, h - 9)[:, None] + o)[:, :, None].expand(-1, 9, 9).reshape(-1, 81); kx = ((x // d - 4).clamp(0, h - 9)[:, None] + o)[:, None].expand(-1, 9, 9).reshape(-1, 81)
                s = torch.einsum("hnd,hdnk->hnk", q, k[:, :, ky, kx]) / 8; hr = hr + torch.einsum("hnk,hdnk->nhd", s.softmax(-1), val[:, :, ky, kx]).reshape(-1, 1024) * wt[:, None]
        total = total + torch.cat([lr, hr], 1)
    return total / len(z)


def matrix(f, name):
    """An int8 matrix back in floats, with the rotation of every 256 columns undone."""
    w = f.get_tensor(name + ".weight").float() * f.get_tensor(name + ".weight_scale"); N, K = w.shape; H = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]]).float() / 2; T = H
    for _ in range(3): T = torch.kron(T, H)
    return (w.reshape(N, K // 256, 256) @ T).reshape(N, K)


class Flow:
    def __init__(self, f, name):
        self.p = f"model.{name}."; self.f = f; g = self.get = lambda n: f.get_tensor(self.p + n).float(); self.blocks = [self.block(i) for i in range(30)]
    def block(self, i):
        q = f"blocks.{i}."; m = lambda n: (matrix(self.f, self.p + q + n), self.get(q + n + ".bias")); c = "cross_attn.cross_attn_block."
        return dict(qkv=m("self_attn.to_qkv"), o=m("self_attn.to_out"), q=m(c + "to_q"), kv=m(c + "to_kv"), co=m(c + "to_out"), proj=m("cross_attn.proj_linear"), up=m("mlp.mlp.0"), down=m("mlp.mlp.2"), mod=self.get(q + "modulation"), n2=(self.get(q + "norm2.weight"), self.get(q + "norm2.bias")),
                    qn=self.get(q + "self_attn.q_rms_norm.gamma"), kn=self.get(q + "self_attn.k_rms_norm.gamma"), cqn=self.get(q + c + "q_rms_norm.gamma"), ckn=self.get(q + c + "k_rms_norm.gamma"))
    def __call__(self, x, coords, t, glob, proj, layers=30):
        """x: [N, C]; coords: [N, 3]; t: 0 .. 1; glob: [5, 1024]; proj: [N, 1024 or 2048]."""
        g = self.get; a = 1000 * t * torch.exp(-math.log(10000) * torch.arange(128) / 128); e = torch.cat([a.cos(), a.sin()]); lin = lambda n, y: F.linear(y, g(n + ".weight"), g(n + ".bias")); ln = lambda y: F.layer_norm(y, (1536,), eps=1e-6); rms = lambda y, w: F.normalize(y, dim=-1) * w[:, None] * 128 ** .5
        mod = lin("adaLN_modulation.1", F.silu(lin("t_embedder.mlp.2", F.silu(lin("t_embedder.mlp.0", e))))); h = lin("input_layer", x); fr = 10000.0 ** (-torch.arange(21) / 21); ang = torch.cat([(coords.float()[:, :, None] * fr).flatten(1), torch.zeros(len(x), 1)], 1)
        def rot(y): c = torch.view_as_complex(y.reshape(*y.shape[:-1], 64, 2)); return torch.view_as_real(c * torch.polar(torch.ones_like(ang), ang)).flatten(-2)
        heads = lambda y: y.reshape(len(y), 12, 128).transpose(0, 1)
        for b in self.blocks[:layers]:
            sa, ca, ga, sm, cm, gm = (b["mod"] + mod).chunk(6); q, k, v = (heads(z) for z in F.linear(ln(h) * (1 + ca) + sa, *b["qkv"]).chunk(3, 1)); h = h + F.linear(F.scaled_dot_product_attention(rot(rms(q, b["qn"]))[None], rot(rms(k, b["kn"]))[None], v[None])[0].transpose(0, 1).reshape(-1, 1536), *b["o"]) * ga
            q = heads(F.linear(F.layer_norm(h, (1536,), *b["n2"], 1e-6), *b["q"])); k, v = (heads(z) for z in F.linear(glob, *b["kv"]).chunk(2, 1)); h = h + F.linear(F.scaled_dot_product_attention(rms(q, b["cqn"])[None], rms(k, b["ckn"])[None], v[None])[0].transpose(0, 1).reshape(-1, 1536), *b["co"]) + F.linear(proj, *b["proj"])
            h = h + F.linear(F.gelu(F.linear(ln(h) * (1 + cm) + sm, *b["up"]), approximate="tanh"), *b["down"]) * gm
        return lin("out_layer", F.layer_norm(h, (1536,)))


def places(c, more=()):  # rows of the 27 neighbours of each voxel, or -1
    s = int(c.max()) + 3; key = lambda p: ((p[..., 0] + 1) * s + p[..., 1] + 1) * s + p[..., 2] + 1; k, order = key(c).sort(); o = torch.stack(torch.meshgrid(*[torch.arange(-1, 2)] * 3, indexing="ij"), -1).reshape(-1, 3); n = c[:, None] + o; q = key(n); i = torch.searchsorted(k, q).clamp(max=len(k) - 1); return torch.where(k[i] == q, order[i], -1)


def sparse_conv(x, near, w, b):
    out = []
    for a in range(0, len(x), 4096): n = near[a:a + 4096]; y = x[n.clamp(min=0)] * (n >= 0)[..., None]; out.append(F.linear(y.flatten(1), w.reshape(len(w), -1), b))
    return torch.cat(out)


class Voxels:
    """The decoders on sparse voxels. The convolutions' weights are [out, x, y, z, in]."""
    def __init__(self, f, p): self.g = lambda n: f.get_tensor(p + n).float()
    def __call__(self, x, c, subs=None, stop=False):
        g = self.g; lin = lambda n, y: F.linear(y, g(n + ".weight"), g(n + ".bias")); h = lin("from_latent", x); made = []
        for i, (n, C) in enumerate(((4, 1024), (16, 512), (8, 256), (4, 128))):
            near = places(c)
            for j in range(n): q = f"blocks.{i}.{j}."; y = sparse_conv(h, near, g(q + "conv.weight"), g(q + "conv.bias")); h = h + lin(q + "mlp.2", F.silu(lin(q + "mlp.0", F.layer_norm(y, (C,), g(q + "norm.weight"), g(q + "norm.bias"), 1e-6))))
            q = f"blocks.{i}.{n}."; s = lin(q + "to_subdiv", h) > 0 if subs is None else subs[i]; made.append(s); own, sub = s.nonzero().unbind(1); c2 = c[own] * 2 + torch.stack([sub & 1, sub >> 1 & 1, sub >> 2], 1)
            if stop and i == 3: return c2, made
            y = sparse_conv(F.silu(F.layer_norm(h, (C,), g(q + "norm1.weight"), g(q + "norm1.bias"), 1e-6)), near, g(q + "conv1.weight"), g(q + "conv1.bias")).reshape(len(h), 8, C // 2)[own, sub]; skip = h.reshape(len(h), 8, C // 8)[own, sub].repeat_interleave(4, 1); c = c2; h = skip + sparse_conv(F.silu(F.layer_norm(y, (C // 2,), eps=1e-6)), places(c), g(q + "conv2.weight"), g(q + "conv2.bias"))
        return lin("output_layer", F.layer_norm(h, (64,))), c, made


def structure(f, z):
    """[8, 16, 16, 16] to the 64 x 64 x 64 numbers that say, above 0, where something is."""
    g = lambda n: f.get_tensor("struct_dec." + n).float(); conv = lambda n, y: F.conv3d(y, g(n + ".weight"), g(n + ".bias"), padding=1); norm = lambda n, y: F.silu(F.layer_norm(y.movedim(1, -1), (y.shape[1],), g(n + ".weight"), g(n + ".bias"), 1e-5).movedim(-1, 1)); res = lambda p, y: y + conv(p + "conv2", norm(p + "norm2", conv(p + "conv1", norm(p + "norm1", y))))
    h = conv("input_layer", z[None]); h = res("middle_block.1.", res("middle_block.0.", h))
    for i in range(8):
        if i in (2, 5): y = conv(f"blocks.{i}.conv", h); s = y.shape[-1]; h = y.reshape(1, -1, 2, 2, 2, s, s, s).permute(0, 1, 5, 2, 6, 3, 7, 4).reshape(1, -1, 2 * s, 2 * s, 2 * s)
        else: h = res(f"blocks.{i}.", h)
    return conv("out_layer.2", norm("out_layer.0", h))[0, 0]


def put(path, d): save_file({k: v.contiguous().clone() for k, v in d.items()}, path); print("wrote", path, {k: tuple(v.shape) for k, v in d.items()}, flush=True)
def some(n, R, seed): return torch.stack(torch.unravel_index(torch.randperm(R ** 3, generator=torch.Generator().manual_seed(seed))[:n].sort()[0], (R, R, R)), 1)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(); p.add_argument("what"); [p.add_argument("--" + n) for n in ("eyes", "sheet", "model", "shape", "colour", "case", "out")]; p.add_argument("--threads", type=int, default=12); p.add_argument("--only", default=""); a = p.parse_args(); torch.set_num_threads(a.threads); t0 = time.time(); op = lambda n: safe_open(n, "pt")
    if a.what == "eyes":
        f = op(a.eyes); v = views(a.sheet); big = v.permute(0, 3, 1, 2).float() / 255; small = F.avg_pool2d(big, 2); per = f.get_tensor("naf.image_encoder.rope.periods"); d = {"views": v}
        full = torch.stack(torch.meshgrid(*[torch.arange(16)] * 3, indexing="ij"), -1).reshape(-1, 3); z = dino(f, small); print("dino 512", time.time() - t0); d |= {"rows_512": z, "global_512": z[:, :5].mean(0), "ss": lifted(z[:, 5:], None, full, 16, 512, 0, per)}
        c = some(600, 32, 1); d |= {"coords_32": c, "shape_512": lifted(z[:, 5:], guide(f, small), c, 32, 512, 512, per)}; print("512 done", time.time() - t0); z = dino(f, big); e = torch.cat([guide(f, big[i:i + 1]) for i in range(4)]); c = some(600, 64, 2)
        d |= {"rows_1024": z, "global_1024": z[:, :5].mean(0), "coords_64": c, "shape_1024": lifted(z[:, 5:], e, c, 64, 1024, 512, per), "colour_1024": lifted(z[:, 5:], e, c, 64, 1024, 1024, per)}; put(a.out, d)
    elif a.what == "flow":
        f, c = op(a.model), op(a.case); d = {}; g = c.get_tensor; full = torch.stack(torch.meshgrid(*[torch.arange(16)] * 3, indexing="ij"), -1).reshape(-1, 3)
        for name, co, gl, pr, ch in (("structure_model", full, "global_512", "ss", 8), ("img2shape_512", g("coords_32"), "global_512", "shape_512", 32), ("img2shape", g("coords_64"), "global_1024", "shape_1024", 32), ("shape2txt", g("coords_64"), "global_1024", "colour_1024", 64)):
            m = Flow(f, name); x = torch.randn(len(co), ch, generator=torch.Generator().manual_seed(7)); d |= {name + ".in": x, name + ".out": m(x, co, .8, g(gl), g(pr)), name + ".one": m(x, co, .8, g(gl), g(pr), 1)}; print(name, time.time() - t0, flush=True)
            d[name + ".none"] = m(x, co, .8, torch.zeros_like(g(gl)), torch.zeros_like(g(pr)))
        put(a.out, d)
    else:
        s, t, c = op(a.shape), op(a.colour), op(a.case); d = {"structure": structure(s, c.get_tensor("structure"))}; co = c.get_tensor("coords").long(); m = Voxels(s, "shape_dec."); y, fine, subs = m(c.get_tensor("shape"), co); print("shape", time.time() - t0, len(fine), flush=True)
        d |= {"shape": y, "fine": fine.int(), "colour": Voxels(t, "txt_dec.")(c.get_tensor("colour"), co, subs)[0]} | {f"subs.{i}": v.byte() for i, v in enumerate(subs)}; put(a.out, d)
    print(f"{time.time() - t0:.0f} s")
main()
