"""Reference numbers for the speech engine (src/test_tts.cpp), in 32 bits on the processor.
Usage: python -I tests/tts_reference.py MODEL_FOLDER OUT.safetensors [--frames N] [--speaker NAME] [--clip OTHER.safetensors]
The talker and the detail model are transformers' own Qwen3 layers, the encoder of recordings is transformers' Mimi; the sound decoder, the voice encoder and the prompt are written here after
Qwen3-TTS's published code (Apache-2.0, github.com/QwenLM/Qwen3-TTS), which itself is not needed. With --clip, the sound in that file is the recording whose voice is cloned (Base models)."""
import argparse, json, math, pathlib, time
import torch, torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer, DynamicCache, MimiConfig, MimiModel, Qwen3Config, Qwen3Model

a = argparse.ArgumentParser(); a.add_argument("model"); a.add_argument("out"); a.add_argument("--frames", type=int, default=60); a.add_argument("--speaker", default="ryan"); a.add_argument("--clip"); a.add_argument("--clip-text", default=""); a.add_argument("--seed", type=int, default=7)
a.add_argument("--text", default="Good evening. The graphics card reads this sentence aloud, and every word should be easy to understand."); a = a.parse_args()
torch.set_grad_enabled(False); torch.manual_seed(a.seed); t0 = time.time(); D = pathlib.Path(a.model); conf = json.loads((D / "config.json").read_text("utf8")); tc = conf["talker_config"]; pc = tc["code_predictor_config"]; out = {}
W = safe_open(D / "model.safetensors", "pt"); S = safe_open(D / "speech_tokenizer/model.safetensors", "pt"); w = lambda n: W.get_tensor(n).float(); s = lambda n: S.get_tensor(n).float()
def say(*x): print(f"{time.time() - t0:6.1f} s ", *x, flush=True)

def qwen(c, prefix, names):
    q = Qwen3Config(vocab_size=8, hidden_size=c["hidden_size"], intermediate_size=c["intermediate_size"], num_hidden_layers=c["num_hidden_layers"], num_attention_heads=c["num_attention_heads"], num_key_value_heads=c["num_key_value_heads"], head_dim=c["head_dim"],
                    rms_norm_eps=c["rms_norm_eps"], rope_parameters={"rope_type": "default", "rope_theta": float(c["rope_theta"])}, max_position_embeddings=c["max_position_embeddings"], use_sliding_window=False)
    with torch.device("meta"): m = Qwen3Model(q)
    state = {k[len(prefix):]: w(k) for k in names if k.startswith(prefix) and "embedding" not in k}; state["embed_tokens.weight"] = torch.zeros(8, c["hidden_size"]); m.load_state_dict(state, assign=True, strict=True)
    m.rotary_emb = type(m.rotary_emb)(q); return m.eval()

def wave(codes):  # [T][16] to sound, in one piece
    conv = lambda x, n, d=1, st=1, g=1: F.conv1d(F.pad(x, ((s(n + ".conv.weight").shape[2] - 1) * d, 0)), s(n + ".conv.weight"), s(n + ".conv.bias"), dilation=d, groups=g)
    def up(x, n, r): y = F.conv_transpose1d(x, s(n + ".conv.weight"), s(n + ".conv.bias"), stride=r); return y[..., :x.shape[-1] * r]
    def snake(x, n): return x + torch.sin(x * s(n + ".alpha").exp()[None, :, None]) ** 2 / (s(n + ".beta").exp()[None, :, None] + 1e-9)
    book = lambda n: s(n + "._codebook.embedding_sum") / s(n + "._codebook.cluster_usage").clamp(min=1e-5)[:, None]
    q = "decoder.quantizer."; h = F.conv1d(book(q + "rvq_first.vq.layers.0")[codes[:, 0]].T[None], s(q + "rvq_first.output_proj.weight")) + F.conv1d(sum(book(q + f"rvq_rest.vq.layers.{i}")[codes[:, i + 1]] for i in range(15)).T[None], s(q + "rvq_rest.output_proj.weight"))
    out["rows"] = h[0].T.contiguous(); x = conv(h, "decoder.pre_conv")[0].T; p = "decoder.pre_transformer."; x = x @ s(p + "input_proj.weight").T + s(p + "input_proj.bias"); T = len(x)
    f = torch.arange(T)[:, None] * 10000.0 ** (-torch.arange(0, 64, 2) / 64.0); co, si = f.cos(), f.sin(); turn = lambda v: torch.cat((v[..., :32] * co - v[..., 32:] * si, v[..., 32:] * co + v[..., :32] * si), -1)
    i = torch.arange(T); see = (i[None] <= i[:, None]) & (i[:, None] - i[None] < 72); rms = lambda v, n: v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + 1e-5) * s(n + ".weight")
    for l in range(8):
        n = p + f"layers.{l}."; y = rms(x, n + "input_layernorm"); q_, k, v = ((y @ s(n + f"self_attn.{c}_proj.weight").T).view(T, 16, 64).transpose(0, 1) for c in "qkv"); y = F.scaled_dot_product_attention(turn(q_), turn(k), v, attn_mask=see).transpose(0, 1).reshape(T, 1024)
        x = x + y @ s(n + "self_attn.o_proj.weight").T * s(n + "self_attn_layer_scale.scale"); y = rms(x, n + "post_attention_layernorm"); x = x + (F.silu(y @ s(n + "mlp.gate_proj.weight").T) * (y @ s(n + "mlp.up_proj.weight").T)) @ s(n + "mlp.down_proj.weight").T * s(n + "mlp_layer_scale.scale")
    x = (rms(x, p + "norm") @ s(p + "output_proj.weight").T + s(p + "output_proj.bias")).T[None]
    for k in range(2):
        x = up(x, f"decoder.upsample.{k}.0", 2); n = f"decoder.upsample.{k}.1."; y = conv(x, n + "dwconv", g=1024)[0].T; y = F.layer_norm(y, (1024,), s(n + "norm.weight"), s(n + "norm.bias"), 1e-6); y = F.gelu(y @ s(n + "pwconv1.weight").T + s(n + "pwconv1.bias")) @ s(n + "pwconv2.weight").T + s(n + "pwconv2.bias"); x = x + (y * s(n + "gamma")).T[None]
    out["grown"] = x[0].T.contiguous(); x = conv(x, "decoder.decoder.0")
    for b, r in enumerate((8, 5, 4, 3)):
        n = f"decoder.decoder.{b + 1}.block."; x = up(snake(x, n + "0"), n + "1", r)
        for j, d in enumerate((1, 3, 9)): u = n + f"{j + 2}."; x = x + conv(snake(conv(snake(x, u + "act1"), u + "conv1", d), u + "act2"), u + "conv2")
    return conv(snake(x, "decoder.decoder.5"), "decoder.decoder.6")[0, 0].clamp(-1, 1)

def listen(sound):  # a recording's codes, [T][16]
    c = MimiConfig(**{k: v for k, v in json.loads((D / "speech_tokenizer/config.json").read_text("utf8"))["encoder_config"].items() if not k.startswith("_") and k not in ("dtype", "transformers_version", "rope_theta")}, rope_parameters={"rope_type": "default", "rope_theta": 10000.0})
    m = MimiModel(c); name = lambda k: "encoder.encoder_seanet." + k[8:] if k.startswith("encoder.") else k if k.startswith("quantizer.") else "encoder." + k  # as transformers 5 calls them
    lost, more = m.load_state_dict({name(k[8:]): s(k) for k in S.keys() if k.startswith("encoder.")}, strict=False); assert not more and all(k.startswith("decoder.") for k in lost), (lost[:5], more[:5]); m.eval(); e = m.encoder; assert e.config.sliding_window == 250 and e.encoder_transformer.config.sliding_window == 250
    x = e.encoder_seanet(sound[None, None]); out["ears"] = x[0].T.contiguous(); x = e.encoder_transformer(x.transpose(1, 2))[0].transpose(1, 2); x = e.downsample(x); out["heard"] = x[0].T.contiguous(); codes = m.quantizer.encode(x, 16)[:, 0].T; same = m.encode(sound[None, None]).audio_codes[0, :16].T; assert torch.equal(codes, same); return codes[:math.ceil(len(sound) / 1920)]

def voice(sound):  # who speaks: one row
    import librosa
    bank = torch.from_numpy(librosa.filters.mel(sr=24000, n_fft=1024, n_mels=128, fmin=0, fmax=12000)).float(); y = F.pad(sound[None, None], (384, 384), mode="reflect")[0]; x = torch.stft(y, 1024, 256, 1024, torch.hann_window(1024), center=False, return_complex=True); x = (bank @ torch.sqrt(x.real ** 2 + x.imag ** 2 + 1e-9)).clamp(min=1e-5).log(); out["mel"] = x[0].T.contiguous()
    def conv(x, n, d=1): k = w("speaker_encoder." + n + ".weight"); p = (k.shape[2] - 1) * d; return F.conv1d(F.pad(x, (p // 2, p - p // 2), mode="reflect") if p else x, k, w("speaker_encoder." + n + ".bias"), dilation=d)
    x = conv(x, "blocks.0.conv").relu(); kept = []
    for b in range(1, 4):
        n = f"blocks.{b}."; y = conv(x, n + "tdnn1.conv").relu(); parts = list(y.chunk(8, 1)); done = [parts[0]]
        for i in range(1, 8): done.append(conv(parts[i] + (done[-1] if i > 1 else 0), n + f"res2net_block.blocks.{i - 1}.conv", b + 1).relu())
        y = conv(torch.cat(done, 1), n + "tdnn2.conv").relu(); g = conv(conv(y.mean(2, keepdim=True), n + "se_block.conv1").relu(), n + "se_block.conv2").sigmoid(); x = x + y * g; kept.append(x)
    x = conv(torch.cat(kept, 1), "mfa.conv").relu(); m = x.mean(2, keepdim=True); d = ((x - m) ** 2).mean(2, keepdim=True).clamp(min=1e-12).sqrt(); h = conv(conv(torch.cat((x, m.expand_as(x), d.expand_as(x)), 1), "asp.tdnn.conv").relu().tanh(), "asp.conv").softmax(2)
    m = (h * x).sum(2, keepdim=True); d = (h * (x - m) ** 2).sum(2, keepdim=True).clamp(min=1e-12).sqrt(); return conv(torch.cat((m, d), 1), "fc")[0, :, 0]

T = AutoTokenizer.from_pretrained(D if (D / "vocab.json").exists() else next(p.parent for p in D.parent.glob("*/vocab.json"))); ids = lambda t: T(t, add_special_tokens=False)["input_ids"]
names = list(W.keys()); talker = qwen(tc, "talker.model.", names); fine = qwen(pc, "talker.code_predictor.model.", names); say("talker and detail model loaded")
words = lambda i: F.silu(W.get_slice("talker.model.text_embedding.weight")[min(i):max(i) + 1].float()[torch.tensor(i) - min(i)] @ w("talker.text_projection.linear_fc1.weight").T + w("talker.text_projection.linear_fc1.bias")) @ w("talker.text_projection.linear_fc2.weight").T + w("talker.text_projection.linear_fc2.bias")
code0 = w("talker.model.codec_embedding.weight"); more = [w(f"talker.code_predictor.model.codec_embedding.{i}.weight") for i in range(15)]; head = w("talker.codec_head.weight"); heads = [w(f"talker.code_predictor.lm_head.{i}.weight") for i in range(15)]
small = (lambda x: x @ w("talker.code_predictor.small_to_mtp_projection.weight").T + w("talker.code_predictor.small_to_mtp_projection.bias")) if "talker.code_predictor.small_to_mtp_projection.weight" in names else (lambda x: x)
bos, eos, pad = words([151672]), words([151673]), words([151671]); tag = [tc["codec_think_id"], tc["codec_think_bos_id"], tc["codec_language_id"]["english"], tc["codec_think_eos_id"]]; text = ids(a.text); out["text"] = torch.tensor(text); role = words([151644, 77091, 198])
def codes_as_rows(c): return code0[c[:, 0]] + sum(more[i][c[:, i + 1]] for i in range(15))
who = code0[[tc["spk_id"][a.speaker]]] if tc["spk_id"] else None; clip = None
if a.clip:
    sound = safe_open(a.clip, "pt").get_tensor("sound"); clip = listen(sound); who = voice(sound)[None]; out["clip"] = sound; out["clip_codes"] = clip.contiguous(); out["voice"] = who[0]; say("clip heard:", len(clip), "frames")
front = torch.cat([code0[tag]] + ([who] if who is not None else []) + [code0[[2148]]]); front = front + torch.cat([pad.expand(len(front) - 1, -1), bos]); rest = pad
if clip is not None and a.clip_text:  # the clip's words and codes stand before what is to be said; text and codes run side by side
    t = torch.cat([words(ids(a.clip_text) + text), eos]); c = torch.cat([code0[[2149]], codes_as_rows(clip)]); n = min(len(t), len(c)); body = c + torch.cat([t[:n], pad.expand(len(c) - n, -1)]); rest = t[n:] if len(t) > n else pad
else: body = torch.cat([torch.cat([words(text), eos]) + code0[[2148]], pad + code0[[2149]]])
x = torch.cat([role, front, body]); out["prompt"] = x.contiguous(); out["trail"] = rest.contiguous(); say("prompt", tuple(x.shape))
def draw(z): z = z / 0.9; z = z.masked_fill(z < z.topk(50).values[-1], -1e30); return int(torch.multinomial(z.softmax(-1), 1))
past = DynamicCache(); h = talker(inputs_embeds=x[None], past_key_values=past, use_cache=True).last_hidden_state[0, -1]; seen, coarse, detail, hidden = [], [], [], []
for f in range(a.frames):
    z = head @ h; coarse.append(z); hidden.append(h); y = z.clone(); used = sorted({c[0] for c in seen}); y[used] = torch.where(y[used] > 0, y[used] / 1.05, y[used] * 1.05); y[2048:2150] = -1e30; y[2151:] = -1e30
    if f < 2: y[2150] = -1e30
    c = draw(y)
    if c == 2150: say("ends after", f, "frames"); break
    frame = [c]; p2 = DynamicCache(); r = fine(inputs_embeds=small(torch.stack([h, code0[c]]))[None], past_key_values=p2, use_cache=True).last_hidden_state[0, -1]; d = []
    for i in range(15): z = heads[i] @ r; d.append(z); frame.append(draw(z)); r = fine(inputs_embeds=small(more[i][frame[-1]])[None, None], past_key_values=p2, use_cache=True).last_hidden_state[0, -1] if i < 14 else r
    seen.append(frame); detail.append(torch.stack(d)); h = talker(inputs_embeds=(codes_as_rows(torch.tensor([frame])) + (rest[f] if f < len(rest) else pad[0]))[None], past_key_values=past, use_cache=True).last_hidden_state[0, -1]
codes = torch.tensor(seen); say(len(codes), "frames"); out |= {"codes": codes, "scores": torch.stack(coarse), "detail": torch.stack(detail), "hidden": torch.stack(hidden)}; out["sound"] = wave(codes if clip is None or not a.clip_text else torch.cat([clip, codes])).contiguous(); out["sound_codes"] = (codes if clip is None or not a.clip_text else torch.cat([clip, codes])).contiguous(); say("sound", out["sound"].shape[0] / 24000, "s, loudest", float(out["sound"].abs().max()))
save_file({k: v.to(torch.int32).contiguous() if v.dtype == torch.int64 else v.contiguous() for k, v in out.items()}, a.out)
import wave as wv
with wv.open(str(a.out) + ".wav", "wb") as f: f.setnchannels(1); f.setsampwidth(2); f.setframerate(24000); f.writeframes((out["sound"] * 32767).round().to(torch.int16).numpy().tobytes())
