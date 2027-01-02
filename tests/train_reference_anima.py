"""Reference gradients for training a LoRA on Anima: forward and back in 32-bit floats on the CPU, one block in memory at a time.

    python tests/train_reference_anima.py MODEL.safetensors CASE.safetensors [--size 16 16] [--rows 40] [--rank 4] [--time 0.6] [--rounded]

size: of the picture in tokens. Every block gets a random LoRA (a: [rank][in], b: [out][rank]); the loss is sum((answer - target)^2) / 2, the "loss" in the file its mean. The weights are
rounded to 8 bits as they are when the card loads them. --rounded: the matrices' inputs as well, and the gradients pass that rounding as if it were not there. Needs PyTorch.
"""
import argparse, math, torch
import torch.nn.functional as F
from moss_reference import File, eight_bits, save

D, H, BLOCKS = 2048, 16, 28
SHAPES = {"self_attn.q_proj": (D, D), "self_attn.k_proj": (D, D), "self_attn.v_proj": (D, D), "self_attn.output_proj": (D, D), "cross_attn.q_proj": (D, D), "cross_attn.k_proj": (1024, D), "cross_attn.v_proj": (1024, D), "cross_attn.output_proj": (D, D), "mlp.layer1": (D, 4 * D), "mlp.layer2": (4 * D, D)}


def rope(h, w):
    """22 channels for the time, which stands still, 21 for the row, 21 for the column."""
    theta = 10000.0 * 4.0 ** (42 / 40); t = torch.arange(h * w); f = theta ** (-2 * torch.arange(21, dtype=torch.float64) / 42); a = torch.cat((torch.zeros(h * w, 22, dtype=torch.float64), (t // w)[:, None] * f, (t % w)[:, None] * f), 1); return a.cos().float(), a.sin().float()


def heads(x, w, pos=None):
    x = x.reshape(x.shape[0], H, 128).transpose(0, 1); x = x * (x.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt() * w
    if pos is None: return x
    a, b = x.chunk(2, -1); c, s = pos; return torch.cat((a * c - b * s, b * c + a * s), -1)


def main():
    p = argparse.ArgumentParser(); p.add_argument("model"); p.add_argument("case"); p.add_argument("--size", type=int, nargs=2, default=(16, 16)); p.add_argument("--rows", type=int, default=40); p.add_argument("--rank", type=int, default=4); p.add_argument("--time", type=float, default=0.6); p.add_argument("--threads", type=int, default=8); p.add_argument("--rounded", action="store_true")
    a = p.parse_args(); torch.set_num_threads(a.threads); f = File(a.model); f.pre = next(x for x in ("net.", "model.diffusion_model.", "") if x + "x_embedder.proj.1.weight" in f.h); g = torch.Generator().manual_seed(2); h, w = a.size; P = h * w
    clean = F.interpolate(torch.randn(1, 16, 4, 4, generator=g), (2 * h, 2 * w), mode="bicubic")[0]; noise = torch.randn(16, 2 * h, 2 * w, generator=g); latent = a.time * noise + (1 - a.time) * clean; target = noise - clean; rows = torch.randn(a.rows, 1024, generator=g); text = F.pad(rows, (0, 0, 0, max(0, 512 - a.rows)))
    out = {"latent": latent, "rows": rows, "target": target, "time": torch.tensor([a.time])}; pos = rope(h, w); cells = lambda x: x.reshape(16, h, 2, w, 2).permute(1, 3, 0, 2, 4).reshape(P, 16, 4)
    e = a.time * 10000 ** (-torch.arange(D // 2, dtype=torch.float64) / (D // 2)); e = torch.cat((e.cos(), e.sin())).float(); every = F.linear(F.silu(F.linear(e, f("t_embedder.1.linear_1.weight"))), f("t_embedder.1.linear_2.weight")); e = F.silu(e * (e.pow(2).mean() + 1e-6).rsqrt() * f("t_embedding_norm.weight"))
    shifts = lambda name, n: (F.linear(F.linear(e, f(name + ".1.weight")), f(name + ".2.weight")) + every[:n * D]).chunk(n)
    norm = lambda x: (x - x.mean(-1, keepdim=True)) * (x.var(-1, unbiased=False, keepdim=True) + 1e-6).rsqrt()

    def block(i, x, lora):
        b = f"blocks.{i}."
        def M(x, name): y = x if not a.rounded else x + (eight_bits(x) - x).detach(); return F.linear(y, eight_bits(f(b + name + ".weight"))) + F.linear(F.linear(x, lora[name][0]), lora[name][1])
        def look(part, x, y, pos):
            q, k, v = (heads(M(x, part + ".q_proj"), f(b + part + ".q_norm.weight"), pos), heads(M(y, part + ".k_proj"), f(b + part + ".k_norm.weight"), pos), M(y, part + ".v_proj").reshape(-1, H, 128).transpose(0, 1)); return M((torch.softmax(q @ k.transpose(1, 2) / math.sqrt(128), -1) @ v).transpose(0, 1).reshape(-1, D), part + ".output_proj")
        s, c, t = shifts(b + "adaln_modulation_self_attn", 3); y = norm(x) * (1 + c) + s; x = x + look("self_attn", y, y, pos) * t; s, c, t = shifts(b + "adaln_modulation_cross_attn", 3); x = x + look("cross_attn", norm(x) * (1 + c) + s, text, None) * t
        s, c, t = shifts(b + "adaln_modulation_mlp", 3); return x + M(F.gelu(M(norm(x) * (1 + c) + s, "mlp.layer1")), "mlp.layer2") * t

    loras = [{k: (torch.randn(a.rank, n, generator=g) * 0.01, torch.randn(m, a.rank, generator=g) * 0.01) for k, (n, m) in SHAPES.items()} for _ in range(BLOCKS)]; kept = []
    with torch.no_grad():
        x = F.linear(cells(latent).reshape(P, 64), f("x_embedder.proj.1.weight")[:, :64])
        for i in range(BLOCKS): kept.append(x); x = block(i, x, loras[i])
    s, c = shifts("final_layer.adaln_modulation", 2); x.requires_grad_(True); d = F.linear(norm(x) * (1 + c) + s, f("final_layer.linear.weight")) - cells(target).transpose(1, 2).reshape(P, 64); (d.pow(2).sum() / 2).backward(); gx = x.grad; out["loss"] = d.detach().pow(2).mean().reshape(1)
    for i in reversed(range(BLOCKS)):
        x = kept[i].requires_grad_(True); lora = {k: tuple(m.clone().requires_grad_(True) for m in v) for k, v in loras[i].items()}; block(i, x, lora).backward(gx); gx = x.grad; kept[i] = None
        for k, (u, v) in lora.items(): n = f"blocks.{i}.{k}"; out[n + ".a"], out[n + ".b"], out[n + ".ga"], out[n + ".gb"] = u.detach(), v.detach(), u.grad, v.grad
        print("block", i, flush=True)
    out["gx"] = gx; save(a.case, out); print("wrote", a.case, "loss", float(out["loss"]))


if __name__ == "__main__": main()
