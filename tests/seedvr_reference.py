"""Reference values for SeedVR2-7B on one picture: encoder, transformer and decoder in 32-bit floats on the CPU, one layer in memory at a time.

    python tests/seedvr_reference.py MODEL.safetensors VAE.safetensors PICTURE.png CASE.safetensors [--threads 8] [--check-time | --compare]

Follows ByteDance-Seed/SeedVR (Apache-2.0): models/dit, models/video_vae_v3, projects/video_diffusion_sr. PICTURE is the enlarged one, its sides multiples of 64.
A picture is a video of one frame, whose convolutions see that frame three times over: so their weights can be added up over time. --check-time compares that
with real three-dimensional convolutions. --compare tells how far 8-bit inputs alone move the transformer's result of a CASE that exists. The transformer's weights are the file's int8 values as floats. Needs PyTorch and Pillow.
"""
import argparse, math, os, sys
import numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from moss_reference import File as Moss, eight_bits, save


class File(Moss):
    def __init__(self, path): super().__init__(path); self.pre = ""


class Vae:
    def __init__(self, f, time=False): self.f, self.time = f, time

    def conv(self, x, n, stride=1, pad=1, keep=None):
        w, b = self.f(n + ".weight"), self.f(n + ".bias")
        if keep is not None: w, b = w[keep], b[keep]
        if w.shape[-1] == 1: pad = 0
        if self.time: return F.conv3d(x[:, :, None].repeat(1, 1, w.shape[2], 1, 1), w, b, (1, stride, stride), (0, pad, pad))[:, :, 0]
        return F.conv2d(x, w.sum(2), b, stride, pad)

    def norm(self, x, n): return F.group_norm(x, 32, self.f(n + ".weight"), self.f(n + ".bias"), 1e-6)

    def res(self, x, p):
        y = self.conv(F.silu(self.norm(x, p + "norm1")), p + "conv1"); y = self.conv(F.silu(self.norm(y, p + "norm2")), p + "conv2")
        return (self.conv(x, p + "conv_shortcut") if p + "conv_shortcut.weight" in self.f.h else x) + y

    def mid(self, x, p):
        x = self.res(x, p + "resnets.0."); a = p + "attentions.0."; B, C, H, W = x.shape; L = lambda y, n: F.linear(y, self.f(a + n + ".weight"), self.f(a + n + ".bias"))
        y = self.norm(x, a + "group_norm").reshape(C, -1).T; y = F.scaled_dot_product_attention(L(y, "to_q")[None], L(y, "to_k")[None], L(y, "to_v")[None])[0]
        return self.res(x + L(y, "to_out.0").T.reshape(B, C, H, W), p + "resnets.1.")

    def encode(self, x):
        x = self.conv(x, "encoder.conv_in")
        for l in range(4):
            p = f"encoder.down_blocks.{l}."
            for i in range(2): x = self.res(x, p + f"resnets.{i}.")
            if l < 3: x = self.conv(F.pad(x, (0, 1, 0, 1)), p + "downsamplers.0.conv", 2, 0)
        x = self.mid(x, "encoder.mid_block."); return self.conv(F.silu(self.norm(x, "encoder.conv_norm_out")), "encoder.conv_out")[:, :16] * 0.9152

    def decode(self, z):
        x = self.mid(self.conv(z / 0.9152, "decoder.conv_in"), "decoder.mid_block.")
        for l in range(4):
            p = f"decoder.up_blocks.{l}."
            for i in range(3): x = self.res(x, p + f"resnets.{i}.")
            if l == 3: break
            # Each pixel becomes 2 x 2 (and twice as many frames in the first two levels; of a single one, only the first counts).
            u = p + "upsamplers.0."; C = x.shape[1]; T = self.f.h[u + "upscale_conv.weight"]["shape"][0] // (4 * C)
            y = self.conv(x, u + "upscale_conv", keep=torch.cat([torch.arange(C) + k * T * C for k in range(4)])); B, _, H, W = y.shape
            x = self.conv(y.reshape(B, 2, 2, C, H, W).permute(0, 3, 4, 1, 5, 2).reshape(B, C, H * 2, W * 2), u + "conv")
        return self.conv(F.silu(self.norm(x, "decoder.conv_norm_out")), "decoder.conv_out")


def windows(h, w, shifted):
    s = math.sqrt(45 * 80 / (h * w)); wh, ww = math.ceil(round(h * s) / 3), math.ceil(round(w * s) / 3)
    def cuts(n, size):
        d = 0.5 if shifted and size < n else 0; k = math.ceil((n - d) / size) + (1 if d else 0)
        c = [(max(int((i - d) * size), 0), min(int((i - d + 1) * size), n)) for i in range(k)]; return [(a, b) for a, b in c if b > a]
    return [(y, x) for x in cuts(w, ww) for y in cuts(h, wh)]


def rms(x): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)


@torch.inference_mode()
def transformer(f, vid, h, w, rounded=False):
    """vid: [h w][132]. Returns [h w][64]. rounded: the matrices' inputs in 8 bits, as on the card."""
    B = eight_bits if rounded else (lambda x: x)
    L = lambda x, n: F.linear(x, f(n + ".weight"), f(n + ".bias")); P = h * w
    a = 1000.0 * torch.exp(-math.log(10000) * torch.arange(128, dtype=torch.float64) / 128); e = torch.cat((a.sin(), a.cos())).float()[None]
    e = L(F.silu(L(F.silu(L(e, "emb_in.proj_in")), "emb_in.proj_hid")), "emb_in.proj_out").reshape(3072, 2, 3)
    x = {"vid": L(vid, "vid_in.proj"), "txt": L(f("positive_conditioning"), "txt_in")}
    freq = f("blocks.0.attn.rope.rope.freqs")
    for i in range(36):
        b = f"blocks.{i}."; q, k, v = {}, {}, {}
        shift, scale, gate = ({s: [e[:, l, g] + f(f"{b}ada.{s}.{n}_{('shift', 'scale', 'gate')[g]}") for l, n in enumerate(("attn", "mlp"))] for s in x} for g in range(3))
        for s in x:
            y = F.linear(B(rms(x[s]) * scale[s][0] + shift[s][0]), f(f"{b}attn.proj_qkv.{s}.weight")).reshape(-1, 3, 24, 128); q[s] = rms(y[:, 0]) * f(f"{b}attn.norm_q.{s}.weight"); k[s] = rms(y[:, 1]) * f(f"{b}attn.norm_k.{s}.weight"); v[s] = y[:, 2]
        out = torch.zeros(P, 3072); txt = []; at = torch.arange(P).reshape(h, w)
        for (y0, y1), (x0, x1) in windows(h, w, i % 2 == 1):
            t = at[y0:y1, x0:x1]; hh, ww = t.shape; pos = torch.stack((torch.full((hh, ww), -1.0), torch.linspace(-1, 1, hh)[:, None].expand(hh, ww), torch.linspace(-1, 1, ww)[None].expand(hh, ww)), -1)
            ang = (pos[..., None] * freq).reshape(hh * ww, 1, 30); t = t.flatten()
            def turn(z): p, r = z[..., 0:60:2], z[..., 1:60:2]; return torch.cat((torch.stack((p * ang.cos() - r * ang.sin(), r * ang.cos() + p * ang.sin()), -1).flatten(-2), z[..., 60:]), -1)
            Q, K, V = (torch.cat(z).transpose(0, 1) for z in ((turn(q["vid"][t]), q["txt"]), (turn(k["vid"][t]), k["txt"]), (v["vid"][t], v["txt"])))
            o = F.scaled_dot_product_attention(Q, K, V).transpose(0, 1).flatten(1); out[t] = o[:len(t)]; txt.append(o[len(t):])
        out = {"vid": out, "txt": torch.stack(txt).mean(0)}
        for s in x:
            x[s] = x[s] + L(B(out[s]), f"{b}attn.proj_out.{s}") * gate[s][0]
            x[s] = x[s] + L(B(F.gelu(L(B(rms(x[s]) * scale[s][1] + shift[s][1]), f"{b}mlp.{s}.proj_in"), approximate="tanh")), f"{b}mlp.{s}.proj_out") * gate[s][1]
    return L(x["vid"], "vid_out.proj")


def patches(z): C, H, W = z.shape; return z.reshape(C, H // 2, 2, W // 2, 2).permute(1, 3, 2, 4, 0).reshape(H * W // 4, 4 * C)
def whole(p, h, w): return p.reshape(h, w, 2, 2, -1).permute(4, 0, 2, 1, 3).reshape(-1, h * 2, w * 2)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("model"); a.add_argument("vae"); a.add_argument("picture"); a.add_argument("case"); a.add_argument("--threads", type=int, default=8); a.add_argument("--check-time", action="store_true"); a.add_argument("--compare", action="store_true"); a = a.parse_args(); torch.set_num_threads(a.threads)
    if a.compare:
        c = File(a.case); noise, latent, end = c("noise"), c("latent"), c("end"); h, w = latent.shape[1] // 2, latent.shape[2] // 2; got = noise - whole(transformer(File(a.model), patches(torch.cat((noise, latent, torch.ones(1, *latent.shape[1:])))), h, w, True), h, w)
        print(f"8-bit inputs alone: cosine {float(F.cosine_similarity(got.flatten(), end.flatten(), 0)):.6f}, rms error {float((got - end).pow(2).mean().sqrt() / end.pow(2).mean().sqrt()) * 100:.3f} %"); raise SystemExit
    from PIL import Image
    rgb = np.asarray(Image.open(a.picture).convert("RGB")); H, W = rgb.shape[:2]; pic = torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].float() / 127.5 - 1
    with torch.inference_mode():
        v = Vae(File(a.vae))
        if a.check_time:
            t = Vae(v.f, True); s = pic[..., :128, :128]; e1, e2 = v.encode(s), t.encode(s); print("encoder, added up against real time: largest difference", float((e1 - e2).abs().max()), "of", float(e2.abs().max())); d1, d2 = v.decode(e1), t.decode(e1); print("decoder: largest difference", float((d1 - d2).abs().max()), "of", float(d2.abs().max())); raise SystemExit
        latent = v.encode(pic)[0]; print("encoded", tuple(latent.shape), flush=True); g = torch.Generator().manual_seed(1); noise = torch.randn(latent.shape, generator=g)
        h, w = H // 16, W // 16; vid = patches(torch.cat((noise, latent, torch.ones(1, *latent.shape[1:])))); out = whole(transformer(File(a.model), vid, h, w), h, w); end = noise - out; print("transformer done; the result differs from the input by rms", float((end - latent).pow(2).mean().sqrt()), flush=True)
        back = v.decode(end[None])[0]; plain = v.decode(latent[None])[0]
    save(a.case, {"picture": pic[0], "latent": latent, "noise": noise, "out": out, "end": end, "pixels": back, "plain": plain}); print("wrote", a.case)
    for n, p in (("", back), ("-plain", plain)): Image.fromarray(((p.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()).save(os.path.splitext(a.case)[0] + n + ".png")
