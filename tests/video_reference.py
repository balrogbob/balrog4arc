"""Reference values for the parts of LTX-2.5 in 32-bit floats on the CPU, made with Hugging Face diffusers (0.43 or newer).

    python tests/video_reference.py sound|picture|upscale|transformer|connector|gemma|frames WEIGHTS.safetensors CASE.safetensors

The cases are small and random; test_video_cpu and test_video compare our networks with them.
"""
import json, struct, sys
import numpy as np, torch
from safetensors.torch import save_file


class File:
    """One tensor at a time, by name; int8 matrices come back as the floats they stand for."""
    def __init__(self, path):
        self.f = open(path, "rb"); n = struct.unpack("<Q", self.f.read(8))[0]; self.h = json.loads(self.f.read(n)); self.meta = self.h.pop("__metadata__", {}); self.base = 8 + n

    def __contains__(self, name): return name in self.h

    def raw(self, name):
        t = self.h[name]; a, b = t["data_offsets"]; self.f.seek(self.base + a); d = bytearray(self.f.read(b - a))
        return torch.frombuffer(d, dtype={"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16, "I8": torch.int8, "U8": torch.uint8}[t["dtype"]]).reshape(t["shape"])

    def __call__(self, name): return self.raw(name).float()

    def part(self, prefix, rename=lambda n: n): return {rename(n[len(prefix):]): self(n) for n in self.h if n.startswith(prefix)}


def load(module, weights):
    missing, extra = module.load_state_dict(weights, strict=False); assert not extra, extra[:5]; assert not [m for m in missing if "resampler" not in m], missing[:5]; return module.eval()


def sound(f):
    from diffusers.models.autoencoders.autoencoder_kl_ltx2_audio import LTX2AudioDecoder
    from diffusers.pipelines.ltx2.vocoder import LTX2VocoderWithBWE
    d = load(LTX2AudioDecoder(output_channels=2, norm_type="pixel", causality_axis="height"), f.part("audio_vae.decoder."))
    pairs = [("conv_pre", "conv_in"), ("conv_post", "conv_out"), ("ups.", "upsamplers."), ("resblocks", "resnets"), ("act_post", "act_out"), ("downsample.lowpass.filter", "downsample.filter"), ("mel_stft.stft_fn", "mel_stft.stft_fn")]
    def rename(n):
        for a, b in pairs: n = n.replace(a, b)
        return n
    v = load(LTX2VocoderWithBWE(), f.part("vocoder.", rename)); x = torch.randn(12, 128)
    z = x * f("audio_vae.per_channel_statistics.std-of-means") + f("audio_vae.per_channel_statistics.mean-of-means"); z = z.reshape(1, 12, 8, 16).transpose(1, 2)
    return x, v(d(z))[0].T


def picture(f):
    from diffusers.models.autoencoders.autoencoder_kl_ltx2 import LTX2VideoCausalConv3d as Conv, LTX2VideoDownsampler3d as Down, LTX2VideoResnetBlock3d as Res, PerChannelRMSNorm
    x = torch.rand(64, 96, 3) * 2 - 1; y = x.permute(2, 0, 1).reshape(1, 3, 1, 1, 16, 4, 24, 4).permute(0, 1, 3, 7, 5, 2, 4, 6).flatten(1, 4)
    y = load(Conv(48, 128), f.part("encoder.conv_in."))(y); wide = 128
    for i, (o, s) in enumerate([(256, (1, 2, 2)), (512, (2, 1, 1)), (1024, (2, 2, 2)), (1024, (2, 2, 2)), (0, 0)]):
        k = 0
        while f"encoder.down_blocks.{2 * i}.res_blocks.{k}.conv1.conv.weight" in f: y = load(Res(wide), f.part(f"encoder.down_blocks.{2 * i}.res_blocks.{k}."))(y); k += 1
        if o: y = load(Down(wide, o, s), f.part(f"encoder.down_blocks.{2 * i + 1}."))(y); wide = o
    y = load(Conv(1024, 129), f.part("encoder.conv_out."))(torch.nn.functional.silu(PerChannelRMSNorm()(y)))[0, :128, 0].permute(1, 2, 0)
    return x, (y - f("per_channel_statistics.mean-of-means")) / f("per_channel_statistics.std-of-means")


def upscale(f):
    from diffusers.models.latent_upscaler.latent_upscaler_ltx2 import LTX2LatentUpsamplerModel
    m = load(LTX2LatentUpsamplerModel(in_channels=128, mid_channels=1024, num_blocks_per_stage=4, dims=3, spatial_upsample=True, temporal_upsample=False, rational_spatial_scale=None, use_rational_resampler=False), f.part("")); x = torch.randn(3, 4, 6, 128)
    return x, m(x.permute(3, 0, 1, 2)[None])[0].permute(1, 2, 3, 0)


def matrix(f, name):
    """An int8 matrix as floats, with the rotation of its rows (256 values at a time) taken back."""
    w = f.raw(name + ".weight").float() * f(name + ".weight_scale"); a = 0.5 - torch.eye(4).flip(0); h = torch.kron(torch.kron(a, a), torch.kron(a, a)); return (w.reshape(w.shape[0], -1, 256) @ h).reshape(w.shape)


def weights(f, prefix, rename, skip=()):
    """All of a part's weights by diffusers' names; int8 ones as floats."""
    o = {}
    for n in f.h:
        if not n.startswith(prefix) or n.endswith(("weight_scale", "comfy_quant")): continue
        s = n[len(prefix):]
        if any(s.startswith(k) for k in skip): continue
        o[rename(s)] = matrix(f, n[:-7]) if f.h[n]["dtype"] == "I8" else f(n)
    return o


def transformer(f, blocks=2):
    """The first blocks with the ways in and out. 60 rows of a video, 20 of a picture at a later time, 26 of sound; three different times among the video's rows."""
    from diffusers.models.transformers.transformer_ltx2 import LTX2VideoTransformer3DModel
    with torch.device("meta"): m = LTX2VideoTransformer3DModel(num_layers=blocks, gated_attn=True, cross_attn_mod=True, audio_gated_attn=True, audio_cross_attn_mod=True, use_prompt_embeddings=False, rope_type="split", ff_bias=False, use_keyframes_abs_pos_embedding=True)
    pairs = [("audio_patchify_proj", "audio_proj_in"), ("patchify_proj", "proj_in"), ("audio_prompt_adaln_single", "audio_prompt_adaln"), ("prompt_adaln_single", "prompt_adaln"), ("av_ca_video_scale_shift_adaln_single", "av_cross_attn_video_scale_shift"), ("av_ca_a2v_gate_adaln_single", "av_cross_attn_video_a2v_gate"), ("av_ca_audio_scale_shift_adaln_single", "av_cross_attn_audio_scale_shift"), ("av_ca_v2a_gate_adaln_single", "av_cross_attn_audio_v2a_gate"), ("audio_adaln_single", "audio_time_embed"), ("adaln_single", "time_embed"), ("scale_shift_table_a2v_ca_video", "video_a2v_cross_attn_scale_shift_table"), ("scale_shift_table_a2v_ca_audio", "audio_a2v_cross_attn_scale_shift_table"), ("q_norm", "norm_q"), ("k_norm", "norm_k")]
    def rename(n):
        for a, b in pairs:
            if a in n: n = n.replace(a, b); 
            if a in ("audio_patchify_proj", "audio_prompt_adaln_single", "audio_adaln_single") and b in n: break
        return n
    w = weights(f, "model.diffusion_model.", rename, ["video_embeddings_connector", "audio_embeddings_connector"] + [f"transformer_blocks.{i}." for i in range(blocks, 48)])
    missing, extra = m.load_state_dict(w, strict=False, assign=True); assert not extra, extra[:5]; assert not [k for k in missing if "norm" not in k], missing[:5]; del w; m.eval()
    x, a, v, s = torch.randn(80, 128), torch.randn(26, 128), torch.randn(1024, 4096), torch.randn(1024, 2048); fps, sigma, time = 24.0, 0.725, 0.65; coords = m.rope.prepare_video_coords(1, 3, 4, 5, "cpu", fps=fps); late = coords[:, :, :20].clone(); late[:, 0, :, 0], late[:, 0, :, 1] = 17 / fps, 18 / fps; coords = torch.cat([coords, late], 2); when = m.audio_rope.prepare_audio_coords(1, 26, "cpu")
    order = torch.tensor([1] * 20 + [0] * 40 + [2] * 20); times = torch.tensor([sigma, 0.0, sigma * 0.3]); marked = torch.tensor([1.0] * 20 + [0.0] * 60)
    out = m(x[None], a[None], v[None], s[None], timestep=times[order][None] * 1000, audio_timestep=torch.tensor([time * 1000]), sigma=torch.tensor([sigma * 1000]), audio_sigma=torch.tensor([time * 1000]), video_coords=coords, audio_coords=when, use_cross_timestep=True, video_keyframes_mask=marked[None, :, None], return_dict=False)
    return dict(video=x, sound=a, words=v, sound_words=s, place=coords[0].mean(-1).T, when=when[0, 0].mean(-1), set=order.float(), times=times, sigma=torch.tensor([sigma, time]), marked=marked, want=out[0][0], want_sound=out[1][0])


def connector(f, blocks=2):
    """40 rows of a prompt through the first blocks that prepare it for the video and for the sound."""
    from diffusers.models.condition_embedders.condition_embedder_ltx2 import LTX2ConnectorTransformer1d as Net
    o = {}
    for k, d in (("video", 128), ("audio", 64)):
        p = f"model.diffusion_model.{k}_embeddings_connector."; m = Net(num_attention_heads=32, attention_head_dim=d, num_layers=blocks, num_learnable_registers=128, rope_base_seq_len=4096, rope_type="split", gated_attention=True)
        load(m, weights(f, p, lambda n: n.replace("transformer_1d_blocks", "transformer_blocks").replace("q_norm", "norm_q").replace("k_norm", "norm_k"), [f"transformer_1d_blocks.{i}." for i in range(blocks, 8)]))
        x = torch.randn(40, 32 * d); full = torch.cat([torch.zeros(984, 32 * d), x]); mask = torch.cat([torch.full((984,), -1e30), torch.zeros(40)]); o[k] = x; o["want_" + k] = m(full[None], mask[None, None, None])[0][0]
    return o


def words(f, text):
    from tokenizers import Tokenizer
    a, b = f.h["tokenizer_json"]["data_offsets"]; f.f.seek(f.base + a); return Tokenizer.from_buffer(f.f.read(b - a)).encode(text).ids


def gemma(f, layers=6, text=None):
    """The first layers, of which the sixth is one of the wide ones, on a short text."""
    from transformers.models.gemma4_unified import modeling_gemma4_unified as g, configuration_gemma4_unified as gc
    c = json.loads(f.meta["gemma_config"])["text_config"]; c = gc.Gemma4UnifiedTextConfig(**c); c._attn_implementation = "eager"; ids = torch.tensor([236776, 5866, 2838, 236761, 9259, 236764, 515, 4010, 671, 2192] if text is None else words(f, text)); t = f.h["model.embed_tokens.weight"]["data_offsets"][0]; x = []
    for i in ids.tolist(): f.f.seek(f.base + t + i * 7680); x.append(torch.frombuffer(bytearray(f.f.read(7680)), dtype=torch.bfloat16).float())
    x = torch.stack(x)[None] * 3840 ** 0.5; o = [x[0].clone()]; rope = g.Gemma4UnifiedTextRotaryEmbedding(c); at = torch.arange(len(ids))[None]; mask = torch.triu(torch.full((len(ids), len(ids)), -1e30), 1)[None, None]
    for i in range(layers):
        with torch.device("meta"): m = g.Gemma4UnifiedTextDecoderLayer(c, i)
        w = weights(f, f"model.layers.{i}.", lambda n: n); missing, extra = m.load_state_dict(w, strict=False, assign=True); assert not missing and not extra, (missing, extra); x = m(x, position_embeddings=rope(x, at, c.layer_types[i]), attention_mask=mask, shared_kv_states={}, position_ids=at); x = x[0] if isinstance(x, tuple) else x; o.append(x[0].clone())
    if layers == c.num_hidden_layers: n = f("model.norm.weight"); o[-1] = o[-1] / (o[-1].pow(2).mean(-1, keepdim=True) + 1e-6).sqrt() * n
    return dict(ids=ids.float(), want=torch.stack(o))


def frames(f, t=3, h=7, w=8):
    """The smallest clip the decoder takes. diffusers' windowed attention needs a graphics card, so here is a plain one with the same windows."""
    from diffusers.models.autoencoders import ltx2_diffusion_decoder as d
    top = [0.0]
    class Plain:
        def __call__(self, attn, x, block_mask=None):
            _, T, H, W, C = x.shape; q, k, v = (y[0] for y in attn.project_qkv(x)); starts = [(torch.arange(n) - s // 2).clamp(0, n - s)[:, None] + torch.arange(s) for n, s in zip((T, H, W), attn.kernel_size)]; o = torch.empty(T, H, W, C)
            for a in range(T):
                for b in range(H):
                    K, V = (y[starts[0][a]][:, starts[1][b]][:, :, starts[2]].permute(4, 2, 0, 1, 3, 5).flatten(2, 4) for y in (k, v)); s = (K @ q[a, b].transpose(0, 1)[..., None])[..., 0]; top[0] = max(top[0], float(s.abs().max())); o[a, b] = (s.softmax(-1)[:, :, None] @ V)[:, :, 0].transpose(0, 1).flatten(1)
            return attn.to_out[0](o)[None]
    m = d.LTX2VideoDiffusionDecoder3d(); pairs = [("attn.proj.", "attn.to_out.0."), ("q_norm", "norm_q"), ("k_norm", "norm_k"), ("t_embedder.mlp.0", "t_embedder.timestep_embedder.linear_1"), ("t_embedder.mlp.2", "t_embedder.timestep_embedder.linear_2")]; o = {}
    for n, v in f.part("decoder.").items():
        if n == "type_emb": continue
        for a, b in pairs: n = n.replace(a, b)
        if ".qkv." in n:
            for part, y in zip("qkv", v.chunk(3)): o[n.replace("qkv", "to_" + part)] = y
        else: o[n] = v
    load(m, o); d.LTX2VideoVaeNeighborhoodAttention.build_block_mask = lambda self, x: None
    for x in m.modules():
        if isinstance(x, d.LTX2VideoVaeNeighborhoodAttention): x.processor = Plain()
    z = torch.randn(t, h, w, 128); F = (t - 1) * 8 + 1; noise = torch.randn(1, 3, F, h * 32, w * 32); y = z * f("per_channel_statistics.std-of-means") + f("per_channel_statistics.mean-of-means")
    c = m.forward_stage_4(m.forward_stages_1_to_3(y.permute(3, 0, 1, 2)[None])); out = m.denoise(c, noise, 1); print("largest score", top[0]); return dict(z=z, noise=d._patchify(noise, 4)[0].permute(1, 2, 3, 0), context=c[0], want=out[0].permute(1, 2, 3, 0))


if __name__ == "__main__":
    torch.manual_seed(7); torch.set_num_threads(8); f = File(sys.argv[2])
    with torch.no_grad(): r = globals()[sys.argv[1]](f, *([int(sys.argv[4]), *sys.argv[5:]] if len(sys.argv) > 4 else []))
    if not isinstance(r, dict): r = dict(x=r[0], want=r[1])
    save_file({k: v.contiguous().float() for k, v in r.items()}, sys.argv[3]); print({k: tuple(v.shape) for k, v in r.items()}, {k: round(float(v.std()), 4) for k, v in r.items()})
