"""Reference gradients for training a LoRA on MOSS-Image: forward and back in 32-bit floats on the CPU, one layer in memory at a time.

    python tests/train_reference.py MODEL.safetensors CASE.safetensors [--size 16 16] [--tokens 40] [--rank 4] [--time 0.6] [--rounded]

The forward pass is that of moss_reference.py. Every layer gets a random LoRA (a: [rank][in], b: [out][rank]); the loss is sum((answer - target)^2) / 2, the "loss" in the file its mean.
--rounded: the matrices' inputs are rounded to 8 bits as on the card, and the gradients pass the rounding as if it were not there. Needs PyTorch.
"""
import argparse, torch
import torch.nn.functional as F
from moss_reference import File, attention, eight_bits, heads_norm, rms, rope, save, situ

NAMES = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")


def main():
    a = argparse.ArgumentParser(); a.add_argument("model"); a.add_argument("case"); a.add_argument("--size", type=int, nargs=2, default=(16, 16)); a.add_argument("--tokens", type=int, default=40); a.add_argument("--rank", type=int, default=4); a.add_argument("--time", type=float, default=0.6); a.add_argument("--threads", type=int, default=8); a.add_argument("--rounded", action="store_true")
    a = a.parse_args(); torch.set_num_threads(a.threads); f = File(a.model); g = torch.Generator().manual_seed(2); H, W = a.size; P = H * W; n = a.tokens
    # A smooth picture rather than pure noise, so that the answer and the loss are of ordinary size.
    clean = F.interpolate(torch.randn(1, 128, 4, 4, generator=g), (H, W), mode="bicubic")[0]; noise = torch.randn(128, H, W, generator=g); latent = a.time * noise + (1 - a.time) * clean; target = noise - clean; context = torch.randn(n, 4096, generator=g)
    L = lambda x, name: F.linear(x, f(name + ".weight"), f(name + ".bias")); out = {"latent": latent, "context": context, "target": target, "time": torch.tensor([a.time])}; pos = rope(H, W, n)
    with torch.no_grad():
        txt = L(context, "text_embedder.proj")
        for i in range(2):
            p = f"text_embedder.blocks.{i}."; q, k, v = L(rms(txt, f(p + "norm1.weight")), p + "qkv").chunk(3, -1); txt = txt + L(attention(heads_norm(q, f(p + "q_norm.weight")), heads_norm(k, f(p + "k_norm.weight")), v, [x[P:] for x in pos]), p + "proj"); y = rms(txt, f(p + "norm2.weight")); txt = txt + L(situ(L(y, p + "ffn_up"), L(y, p + "ffn_gate")), p + "ffn_down")
        ph = a.time * 1000.0 * 10000 ** (-torch.arange(128, dtype=torch.float64) / 128); vec = L(F.silu(L(torch.cat((ph.cos(), ph.sin())).float()[None], "time_embedding.0")), "time_embedding.2"); sa, ca, ga, sf, cf, gf = L(vec, "shared_block_modulation").reshape(6, -1); hs, hc = L(vec, "video_head_modulation").reshape(2, -1); x = torch.cat((L(latent.reshape(128, -1).T, "video_embedder"), txt))

    def layer(i, x, lora):
        p = f"layers.{i}."
        def M(x, name, *parts):
            h = x if not a.rounded else x + (eight_bits(x) - x).detach(); w = f(p + f"proj.{name}.weight"); y = F.linear(h, w); return y + torch.cat([F.linear(F.linear(x, lora[k][0]), lora[k][1]) for k in parts], -1)
        q, k, v = M(rms(x, f(p + "norm1.weight")) * (1 + ca) + sa, "qkv", "q", "k", "v").chunk(3, -1); x = x + M(attention(heads_norm(q, f(p + "q_norm.weight")), heads_norm(k, f(p + "k_norm.weight")), v, pos), "o", "o") * ga
        h, g = M(rms(x, f(p + "norm2.weight")) * (1 + cf) + sf, "ffn_up_gate", "ffn_up_gate").chunk(2, -1); return x + M(situ(h, g), "ffn_down", "ffn_down") * gf

    wide = {"ffn_up_gate": (3072, 16384), "ffn_down": (8192, 3072)}; loras = [{k: (torch.randn(a.rank, wide.get(k, (3072, 3072))[0], generator=g) * 0.01, torch.randn(wide.get(k, (3072, 3072))[1], a.rank, generator=g) * 0.01) for k in NAMES} for _ in range(42)]; kept = []
    with torch.no_grad():
        for i in range(42): kept.append(x); x = layer(i, x, loras[i])
    x.requires_grad_(True); v = F.linear(rms(x[:P], f("final_norm_video.weight")) * (1 + hc) + hs, f("final_linear_video.weight")); d = v - target.reshape(128, -1).T; (d.pow(2).sum() / 2).backward(); gx = x.grad; out["loss"] = d.detach().pow(2).mean().reshape(1)
    for i in reversed(range(42)):
        x = kept[i].requires_grad_(True); lora = {k: tuple(m.clone().requires_grad_(True) for m in v) for k, v in loras[i].items()}; layer(i, x, lora).backward(gx); gx = x.grad; kept[i] = None
        for k, (u, w) in lora.items(): name = f"layers.{i}.proj.{k}"; out[name + ".a"], out[name + ".b"], out[name + ".ga"], out[name + ".gb"] = u.detach(), w.detach(), u.grad, w.grad
        print("layer", i, flush=True)
    out["gx"] = gx; save(a.case, out); print("wrote", a.case, "loss", float(out["loss"]))


if __name__ == "__main__": main()
