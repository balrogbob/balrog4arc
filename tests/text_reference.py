"""Reference rows of MOSS-Image's prompt reader (Qwen3.5-9B), in 32-bit floats on the CPU, for test_text.

    python tests/text_reference.py qwen3.5_9b_int8_convrot.safetensors CASE.safetensors ID [ID ...] [--threads 8]

Follows Hugging Face transformers' modeling_qwen3_5.py (Apache-2.0).
"""
import argparse, torch
import torch.nn.functional as F
from moss_reference import File, save


def norm(x, w): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + w)


@torch.inference_mode()
def run(f, ids):
    T = len(ids); w = f.raw("embed_tokens.weight")[ids].float() * f.raw("embed_tokens.weight_scale")[ids]
    h4 = torch.tensor([[1., 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]]) / 2; h = h4
    for _ in range(3): h = torch.kron(h, h4)
    x = (w.reshape(T, -1, 256) @ h.T).reshape(T, -1); a = torch.arange(T)[:, None] * 1e7 ** (-torch.arange(32, dtype=torch.float64) / 32); cos, sin = (torch.cat((v, v), -1).float() for v in (a.cos(), a.sin()))
    def turn(q): r, p = q[..., :64], q[..., 64:]; u, v = r.chunk(2, -1); return torch.cat((r * cos + torch.cat((-v, u), -1) * sin, p), -1)
    for i in range(32):
        p = f"layers.{i}."; y = norm(x, f(p + "input_layernorm.weight"))
        if i % 4 == 3:
            s = p + "self_attn."; q, g = F.linear(y, f(s + "q_proj.weight")).reshape(T, 16, 512).chunk(2, -1); k, v = (F.linear(y, f(s + n + "_proj.weight")).reshape(T, 4, 256) for n in "kv")
            q = turn(norm(q, f(s + "q_norm.weight")).transpose(0, 1)); k = turn(norm(k, f(s + "k_norm.weight")).transpose(0, 1)).repeat_interleave(4, 0); v = v.transpose(0, 1).repeat_interleave(4, 0)
            x = x + F.linear((F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(0, 1) * g.sigmoid()).reshape(T, -1), f(s + "o_proj.weight"))
        else:
            s = p + "linear_attn."; m = F.linear(y, f(s + "in_proj_qkv.weight")); m = F.silu(F.conv1d(F.pad(m.T[None], (3, 0)), f(s + "conv1d.weight"), groups=8192))[0].T
            unit = lambda t: t * torch.rsqrt(t.pow(2).sum(-1, keepdim=True) + 1e-6); q, k = (unit(t.reshape(T, 16, 128)).repeat_interleave(2, 1) for t in m[:, :4096].chunk(2, -1)); v = m[:, 4096:].reshape(T, 32, 128)
            b = F.linear(y, f(s + "in_proj_b.weight")).sigmoid(); d = (-f(s + "A_log").exp() * F.softplus(F.linear(y, f(s + "in_proj_a.weight")) + f(s + "dt_bias"))).exp(); S = torch.zeros(32, 128, 128); o = torch.zeros(T, 32, 128)
            for t in range(T): S = S * d[t][:, None, None]; S = S + k[t][:, :, None] * ((v[t] - (S * k[t][:, :, None]).sum(1)) * b[t][:, None])[:, None]; o[t] = (S * q[t][:, :, None]).sum(1) / 128 ** 0.5
            o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6) * f(s + "norm.weight") * F.silu(F.linear(y, f(s + "in_proj_z.weight")).reshape(T, 32, 128)); x = x + F.linear(o.reshape(T, -1), f(s + "out_proj.weight"))
        y = norm(x, f(p + "post_attention_layernorm.weight")); m = p + "mlp."; x = x + F.linear(F.silu(F.linear(y, f(m + "gate_proj.weight"))) * F.linear(y, f(m + "up_proj.weight")), f(m + "down_proj.weight"))
    return norm(x, f("norm.weight"))


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("model"); a.add_argument("case"); a.add_argument("ids", type=int, nargs="+"); a.add_argument("--threads", type=int, default=8); a = a.parse_args(); torch.set_num_threads(a.threads)
    f = File(a.model); f.pre = "model.language_model."; save(a.case, {"ids": torch.tensor(a.ids).float(), "want": run(f, a.ids)}); print("wrote", a.case)
