"""Reference pixels for FLUX.2's image decoder, in 32-bit floats on the CPU, for test_vae.

    python tests/vae_reference.py flux2-vae.safetensors CASE.safetensors [--size 16 16] [--latent FILE] [--threads 8]
"""
import argparse, torch
import torch.nn.functional as F
from moss_reference import File, save


@torch.inference_mode()
def decode(f, z):
    C, H, W = z.shape; z = z * (f("bn.running_var") + 1e-4).sqrt()[:, None, None] + f("bn.running_mean")[:, None, None]
    x = z.reshape(32, 2, 2, H, W).permute(0, 3, 1, 4, 2).reshape(1, 32, 2 * H, 2 * W); conv = lambda x, n, p=1: F.conv2d(x, f(n + ".weight"), f(n + ".bias"), padding=p); norm = lambda x, n: F.group_norm(x, 32, f(n + ".weight"), f(n + ".bias"), 1e-6)
    def res(x, n):
        h = conv(F.silu(norm(x, n + ".norm1")), n + ".conv1"); h = conv(F.silu(norm(h, n + ".norm2")), n + ".conv2"); return h + (conv(x, n + ".nin_shortcut", 0) if n + ".nin_shortcut.weight" in f.h else x)
    x = res(conv(conv(x, "decoder.post_quant_conv", 0), "decoder.conv_in"), "decoder.mid.block_1"); a = "decoder.mid.attn_1."; y = norm(x, a + "norm")
    q, k, v = (conv(y, a + n, 0).flatten(2).transpose(1, 2) for n in "qkv"); y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(x.shape); x = res(x + conv(y, a + "proj_out", 0), "decoder.mid.block_2")
    for l in (3, 2, 1, 0):
        for i in range(3): x = res(x, f"decoder.up.{l}.block.{i}")
        if l: x = conv(F.interpolate(x, scale_factor=2, mode="nearest"), f"decoder.up.{l}.upsample.conv")
    return ((conv(F.silu(norm(x, "decoder.norm_out")), "decoder.conv_out")[0].permute(1, 2, 0) * 0.5 + 0.5) * 255).clamp(0, 255)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("vae"); a.add_argument("case"); a.add_argument("--size", type=int, nargs=2, default=(16, 16)); a.add_argument("--latent"); a.add_argument("--threads", type=int, default=8); a = a.parse_args(); torch.set_num_threads(a.threads)
    if a.latent: z = File(a.latent)("latent")
    else: z = F.interpolate(torch.randn(1, 128, 4, 4, generator=torch.Generator().manual_seed(2)), size=tuple(a.size), mode="bicubic")[0]
    save(a.case, {"latent": z, "want": decode(File(a.vae), z)}); print("wrote", a.case)
