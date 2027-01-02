"""Reference values for MOSS-Image's transformer: the forward pass in 32-bit floats on the CPU, one layer in memory at a time.

    python tests/moss_reference.py MODEL.safetensors CASE.safetensors [--size 16 16] [--tokens 40] [--context FILE] [--time 0.7] [--threads 8]

Follows OpenMOSS/MOSS-Image (Apache-2.0), comfyui/moss-image/model.py. The weights are the file's int8 values, turned back to floats; nothing else is rounded,
so test_moss's distance from this is what our int8 inputs and half-precision attention add. Needs PyTorch.
"""
import argparse, json, math, struct
import numpy as np, torch
import torch.nn.functional as F


class File:
    def __init__(self, path):
        self.f = open(path, "rb"); n = struct.unpack("<Q", self.f.read(8))[0]; self.h = json.loads(self.f.read(n)); self.base = 8 + n
        self.pre = next((p for p in ("model.diffusion_model.", "diffusion_model.") if p + "shared_block_modulation.weight" in self.h), "")

    def raw(self, name):
        t = self.h[self.pre + name]; self.f.seek(self.base + t["data_offsets"][0]); b = bytearray(self.f.read(t["data_offsets"][1] - t["data_offsets"][0]))
        return torch.frombuffer(b, dtype={"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16, "I8": torch.int8, "U8": torch.uint8}[t["dtype"]]).reshape(t["shape"])

    def __call__(self, name):
        w = self.raw(name)
        if w.dtype != torch.int8: return w.float()
        w = w.float() * self.raw(name + "_scale").float()
        conf = json.loads(bytes(self.raw(name[:-6] + "comfy_quant").tolist()))
        if not conf.get("convrot"): return w
        g = conf["convrot_groupsize"]; h4 = torch.tensor([[1., 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]]) / 2; h = h4
        while h.shape[0] < g: h = torch.kron(h, h4)
        return (w.reshape(w.shape[0], -1, g) @ h.T).reshape(w.shape)


def rms(x, w): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
def situ(h, g): return 4 * torch.tanh(g / 4) * torch.sigmoid(g) * 25 * torch.tanh(h / 25)


def rope(h, w, n):
    bands = 1 / 10000 ** (torch.arange(16, dtype=torch.float32) / 16); y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    pic = torch.stack((torch.zeros(h, w), torch.full((h, w), float(n)), y - (h - 1) / 2, x - (w - 1) / 2), -1).reshape(-1, 4); txt = torch.zeros(n, 4); txt[:, 1] = torch.arange(n)
    p = (torch.cat((pic, txt)).unsqueeze(-1) * bands).flatten(1); return p.sin(), p.cos()


def attention(q, k, v, pos):
    S = q.shape[0]; sin, cos = (torch.cat((a, a), -1).unsqueeze(0) for a in pos)
    def turn(x): a, b = x.chunk(2, -1); return x * cos + torch.cat((-b, a), -1) * sin
    q, k, v = (x.reshape(S, 24, 128).transpose(0, 1) for x in (q, k, v)); return F.scaled_dot_product_attention(turn(q), turn(k), v).transpose(0, 1).reshape(S, -1)


def heads_norm(x, w): return rms(x.reshape(-1, 24, 128), w).reshape(x.shape)


def eight_bits(x):
    """What the card gets of a matrix's input: turned like the weights, one scale per token, 8 bits; here turned back again."""
    h4 = torch.tensor([[1., 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]]) / 2; h = h4
    while h.shape[0] < 256: h = torch.kron(h, h4)
    y = x.reshape(x.shape[0], -1, 256) @ h; s = (y.abs().amax((1, 2), keepdim=True) / 127).clamp_min(1e-30)
    return (torch.round(y / s) * s @ h.T).reshape(x.shape)


@torch.inference_mode()
def run(f, latent, context, t, rounded=False):
    M = lambda x, w: F.linear(eight_bits(x) if rounded else x, w)
    C, H, W = latent.shape; n = context.shape[0]; P = H * W; pos = rope(H, W, n); L = lambda x, name: F.linear(x, f(name + ".weight"), f(name + ".bias"))
    txt = L(context, "text_embedder.proj")
    for i in range(2):
        p = f"text_embedder.blocks.{i}."; q, k, v = L(rms(txt, f(p + "norm1.weight")), p + "qkv").chunk(3, -1)
        txt = txt + L(attention(heads_norm(q, f(p + "q_norm.weight")), heads_norm(k, f(p + "k_norm.weight")), v, [a[P:] for a in pos]), p + "proj"); y = rms(txt, f(p + "norm2.weight"))
        txt = txt + L(situ(L(y, p + "ffn_up"), L(y, p + "ffn_gate")), p + "ffn_down")
    ph = t * 1000.0 * 10000 ** (-torch.arange(128, dtype=torch.float64) / 128); vec = L(F.silu(L(torch.cat((ph.cos(), ph.sin())).float()[None], "time_embedding.0")), "time_embedding.2")
    sa, ca, ga, sf, cf, gf = L(vec, "shared_block_modulation").reshape(6, -1); hs, hc = L(vec, "video_head_modulation").reshape(2, -1)
    x = torch.cat((L(latent.reshape(C, -1).T, "video_embedder"), txt))
    for i in range(42):
        p = f"layers.{i}."; q, k, v = M(rms(x, f(p + "norm1.weight")) * (1 + ca) + sa, f(p + "proj.qkv.weight")).chunk(3, -1)
        x = x + M(attention(heads_norm(q, f(p + "q_norm.weight")), heads_norm(k, f(p + "k_norm.weight")), v, pos), f(p + "proj.o.weight")) * ga
        a, b = M(rms(x, f(p + "norm2.weight")) * (1 + cf) + sf, f(p + "proj.ffn_up_gate.weight")).chunk(2, -1); x = x + M(situ(a, b), f(p + "proj.ffn_down.weight")) * gf
    return F.linear(rms(x[:P], f("final_norm_video.weight")) * (1 + hc) + hs, f("final_linear_video.weight")).T.reshape(C, H, W)


def save(path, tensors):
    head, at, body = {}, 0, []
    for k, v in tensors.items(): b = v.contiguous().numpy().astype("<f4").tobytes(); head[k] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [at, at + len(b)]}; at += len(b); body.append(b)
    j = json.dumps(head).encode(); j += b" " * (-len(j) % 8)
    with open(path, "wb") as o: o.write(struct.pack("<Q", len(j)) + j + b"".join(body))


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("model"); a.add_argument("case"); a.add_argument("--size", type=int, nargs=2, default=(16, 16)); a.add_argument("--tokens", type=int, default=40); a.add_argument("--context"); a.add_argument("--compare", action="store_true", help="only tell how far 8-bit inputs move the result of a case that exists"); a.add_argument("--time", type=float, default=0.7); a.add_argument("--threads", type=int, default=8)
    a = a.parse_args(); torch.set_num_threads(a.threads); g = torch.Generator().manual_seed(1)
    if a.compare:
        c = File(a.case); want = c("want"); got = run(File(a.model), c("latent"), c("context"), float(c("time")[0]), True)
        print(f"8-bit inputs alone: cosine {float(F.cosine_similarity(got.flatten(), want.flatten(), 0)):.6f}, rms error {float((got - want).pow(2).mean().sqrt() / want.pow(2).mean().sqrt()) * 100:.3f} %"); raise SystemExit
    context = File(a.context)("context") if a.context else torch.randn(a.tokens, 4096, generator=g); latent = torch.randn(128, *a.size, generator=g)
    save(a.case, {"latent": latent, "context": context, "time": torch.tensor([a.time]), "want": run(File(a.model), latent, context, a.time)}); print("wrote", a.case)
