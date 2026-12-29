"""Reference values for the ACE-Step 1.5 music engine: the authors' own model code in 32-bit floats on the CPU.

    PYTHON tests/ace_reference.py CHECKPOINTS OUT_FOLDER text|model|full|vae|hear|planner [--seconds 40] [--threads 8]

CHECKPOINTS is the folder with acestep-v15-turbo, vae, Qwen3-Embedding-0.6B and acestep-5Hz-lm-1.7B. PYTHON needs torch, transformers, diffusers and
vector_quantize_pytorch, as in ACE-Step's own environment. Run "text" first: "model" and "full" read what it wrote. "full" is the base model with guidance, 50 steps; it needs acestep-v15-base, and --seconds 10 will do. test_ace compares our engine with the files.
"""
import argparse, pathlib, sys, time, types
import torch
from safetensors.torch import load_file, save_file

CAPTION = "An upbeat indie pop song with bright electric guitars, a driving bass line, handclaps and a warm female voice"
LYRICS = "[Verse]\nMorning light on the window pane\nCoffee steam and a passing train\n\n[Chorus]\nWe are running with the rising sun\nEvery road is a road begun\n"
METAS = "- bpm: 118\n- timesignature: 4\n- keyscale: G major\n- duration: {} seconds\n"
COT = "<think>\nbpm: 118\ncaption: An upbeat indie pop song\nduration: {}\nkeyscale: G major\nlanguage: en\ntimesignature: '4'\n</think>"


def keep(path, d): save_file({k: v.contiguous().clone() for k, v in d.items()}, str(path)); print("wrote", path.name, {k: tuple(v.shape) for k, v in d.items()})


@torch.inference_mode()
def text(a):
    from transformers import AutoModel, AutoTokenizer
    p = str(a.checkpoints / "Qwen3-Embedding-0.6B"); tok = AutoTokenizer.from_pretrained(p); m = AutoModel.from_pretrained(p, dtype=torch.float32).eval()
    one = f"# Instruction\nFill the audio semantic mask based on the given conditions:\n\n# Caption\n{CAPTION}\n\n# Metas\n{METAS.format(a.seconds)}<|endoftext|>\n"
    two = f"# Languages\nen\n\n# Lyric\n{LYRICS}<|endoftext|>"
    ids, lyr = (tok(s, return_tensors="pt", truncation=True, max_length=n).input_ids for s, n in ((one, 256), (two, 2048)))
    keep(a.out / "text.safetensors", {"ids": ids[0], "lyric_ids": lyr[0], "rows": m(ids).last_hidden_state[0], "lyric_rows": m.embed_tokens(lyr)[0]})
    (a.out / "text.txt").write_bytes(one.encode()); (a.out / "lyric.txt").write_bytes(two.encode())


def music(a, kind="turbo", parts=()):
    """The model class out of the checkpoint's own files, without Hugging Face's machinery for remote code. parts: only these, as (class, prefix), to save memory."""
    import importlib
    pack = types.ModuleType("acestep_model"); pack.__path__ = [str(a.checkpoints / f"acestep-v15-{kind}")]; sys.modules["acestep_model"] = pack
    conf = importlib.import_module("acestep_model.configuration_acestep_v15").AceStepConfig.from_pretrained(str(a.checkpoints / f"acestep-v15-{kind}")); conf._attn_implementation = "sdpa"
    lib = importlib.import_module(f"acestep_model.modeling_acestep_v15_{kind}"); out = []
    for name, prefix in parts:
        from safetensors import safe_open
        with safe_open(str(a.checkpoints / f"acestep-v15-{kind}" / "model.safetensors"), "pt") as f: w = {k[len(prefix):]: f.get_tensor(k).float() for k in f.keys() if k.startswith(prefix)}
        p = getattr(lib, name)(conf); print(name, "not matched:", p.load_state_dict(w, strict=False)); out.append(p.float().eval())
    if parts: return out
    m = lib.AceStepConditionGenerationModel(conf)
    w = load_file(str(a.checkpoints / f"acestep-v15-{kind}" / "model.safetensors")); lost = m.load_state_dict({k: v.float() for k, v in w.items()}, strict=False); print("not matched:", lost)
    return m.float().eval()


@torch.inference_mode()
def model(a):
    t = load_file(str(a.out / "text.safetensors")); m = music(a); T = a.seconds * 25; d = {}
    silence = torch.load(str(a.checkpoints / "acestep-v15-turbo" / "silence_latent.pt"), weights_only=True).float(); print("silence", tuple(silence.shape)); silence = silence if silence.shape[-1] == 64 else silence.transpose(1, 2)
    codes = torch.randint(0, 64000, (T // 5,), generator=torch.Generator().manual_seed(7)); fsq = m.tokenizer.quantizer.get_output_from_indices(codes[None, :, None]).float(); hints = m.detokenizer(fsq)
    ones = lambda n: torch.ones(1, n, dtype=torch.long); n, k = len(t["rows"]), len(t["lyric_rows"])
    enc, mask = m.encoder(text_hidden_states=t["rows"][None], text_attention_mask=ones(n), lyric_hidden_states=t["lyric_rows"][None], lyric_attention_mask=ones(k),
                          refer_audio_acoustic_hidden_states_packed=silence[:, :750], refer_audio_order_mask=torch.zeros(1, dtype=torch.long))
    ctx = torch.cat([hints[:, :T], torch.ones(1, T, 64)], -1); x = torch.randn(1, T, 64, generator=torch.Generator().manual_seed(3))
    d |= {"codes": codes, "fsq": fsq[0], "hints": hints[0], "silence": silence[0, :T], "condition": enc[0], "noise": x[0]}
    from transformers.cache_utils import DynamicCache, EncoderDecoderCache
    times = [1.0, 0.9545454545454546, 0.9, 0.8333333333333334, 0.75, 0.6428571428571429, 0.5, 0.3]; cache = EncoderDecoderCache(DynamicCache(), DynamicCache())
    for i, s in enumerate(times):
        at = time.time(); v, cache = m.decoder(hidden_states=x, timestep=torch.tensor([s]), timestep_r=torch.tensor([s]), attention_mask=None, encoder_hidden_states=enc, encoder_attention_mask=None, context_latents=ctx, use_cache=True, past_key_values=cache)[:2]
        if i in (0, 5): d |= {f"in{i}": x[0], f"out{i}": v[0]}
        x = x - v * (s - (times[i + 1] if i < 7 else 0.0)); print(f"step {i + 1}: {time.time() - at:.1f} s", flush=True)
    keep(a.out / "model.safetensors", d | {"latent": x[0]})


@torch.inference_mode()
def full(a):
    t = load_file(str(a.out / "text.safetensors")); m = music(a, "base"); T = a.seconds * 25; from acestep_model.apg_guidance import MomentumBuffer, apg_forward
    silence = torch.load(str(a.checkpoints / "acestep-v15-base" / "silence_latent.pt"), weights_only=True).float(); silence = silence if silence.shape[-1] == 64 else silence.transpose(1, 2)
    codes = torch.randint(0, 64000, (T // 5,), generator=torch.Generator().manual_seed(7)); hints = m.detokenizer(m.tokenizer.quantizer.get_output_from_indices(codes[None, :, None]).float())
    ones = lambda n: torch.ones(1, n, dtype=torch.long); n, k = len(t["rows"]), len(t["lyric_rows"])
    enc, mask = m.encoder(text_hidden_states=t["rows"][None], text_attention_mask=ones(n), lyric_hidden_states=t["lyric_rows"][None], lyric_attention_mask=ones(k),
                          refer_audio_acoustic_hidden_states_packed=silence[:, :750], refer_audio_order_mask=torch.zeros(1, dtype=torch.long))
    ctx = torch.cat([hints[:, :T], torch.ones(1, T, 64)], -1); x = torch.randn(1, T, 64, generator=torch.Generator().manual_seed(3))
    d = {"codes": codes, "hints": hints[0], "silence": silence[0, :750], "condition": enc[0], "noise": x[0]}
    from transformers.cache_utils import DynamicCache, EncoderDecoderCache
    s = torch.linspace(1.0, 0.0, 51); s = 3 * s / (1 + 2 * s); cache = EncoderDecoderCache(DynamicCache(), DynamicCache()); past = MomentumBuffer(); both = lambda v: torch.cat([v, v]); enc = torch.cat([enc, m.null_condition_emb.expand_as(enc)]); at = time.time()
    for i in range(50):  # as in generate_audio
        u = s[i] * torch.ones(2); v, cache = m.decoder(hidden_states=both(x), timestep=u, timestep_r=u, attention_mask=None, encoder_hidden_states=enc, encoder_attention_mask=None, context_latents=both(ctx), use_cache=True, past_key_values=cache)[:2]
        yes, no = v.chunk(2); g = apg_forward(pred_cond=yes, pred_uncond=no, guidance_scale=7.0, momentum_buffer=past, dims=[1])
        if i in (0, 30): d |= {f"in{i}": x[0], f"yes{i}": yes[0], f"no{i}": no[0]}
        if i == 1: d |= {"guided1": g[0], "yes1": yes[0], "no1": no[0]}
        x = x - g * (s[i] - s[i + 1])
        if i % 10 == 9: print(f"step {i + 1}: {time.time() - at:.1f} s", flush=True)
    keep(a.out / "full.safetensors", d | {"latent": x[0], "times": s[:50]})


@torch.inference_mode()
def vae(a):
    from diffusers import AutoencoderOobleck
    m = AutoencoderOobleck.from_pretrained(str(a.checkpoints / "vae"), torch_dtype=torch.float32).eval(); f = a.out / "model.safetensors"
    x = load_file(str(f))["latent"][:200] if f.exists() else torch.randn(200, 64, generator=torch.Generator().manual_seed(5))
    at = time.time(); y = m.decode(x.T[None]).sample[0]; print(f"{time.time() - at:.1f} s, largest value {y.abs().max():.3f}"); keep(a.out / "vae.safetensors", {"latent": x, "sound": y})


@torch.inference_mode()
def hear(a):
    """The way back: the sound that "vae" made, a little longer than whole rows, as rows of music and as the codes a cover starts from."""
    from diffusers import AutoencoderOobleck
    y = load_file(str(a.out / "vae.safetensors"))["sound"]; y = y[:, :184 * 1920 + 700]; full = torch.nn.functional.pad(y, (0, 1920 - 700))
    d = AutoencoderOobleck.from_pretrained(str(a.checkpoints / "vae"), torch_dtype=torch.float32).eval().encode(full[None]).latent_dist; rows = d.mean[0].T; print("spread around the mean:", float(d.std.mean()), "size of the rows:", float(rows.std()))
    (t, back) = music(a, parts=(("AceStepAudioTokenizer", "tokenizer."), ("AudioTokenDetokenizer", "detokenizer."))); q, codes = t.tokenize(rows[None]); keep(a.out / "hear.safetensors", {"sound": y.T, "rows": rows, "codes": codes.flatten().long(), "hints": back(q)[0]})


@torch.inference_mode()
def planner(a):
    from transformers import AutoModel, AutoTokenizer
    p = str(a.checkpoints / "acestep-5Hz-lm-1.7B"); tok = AutoTokenizer.from_pretrained(p); m = AutoModel.from_pretrained(p, dtype=torch.float32).eval()
    ask = lambda user: [{"role": "system", "content": "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n"}, {"role": "user", "content": user}]
    user = f"# Caption\n{CAPTION}\n\n# Lyric\n{LYRICS}\n"; say = lambda c, **k: tok.apply_chat_template(c, tokenize=False, **k)
    parts = {"plan": say(ask(user), add_generation_prompt=True), "plan_without": say(ask(f"# Lyric\n{LYRICS}\n"), add_generation_prompt=True),
             "codes": say(ask(user), add_generation_prompt=True) + COT.format(a.seconds) + "\n\n", "codes_without": say(ask("NO USER INPUT"), add_generation_prompt=True) + "<think>\n\n</think>\n\n"}  # the turn stays open: the codes follow in it
    d = {}
    for k, s in parts.items(): s = s if s.endswith("\n") else s + "\n"; (a.out / f"{k}.txt").write_bytes(s.encode()); d[k + "_ids"] = tok(s, return_tensors="pt").input_ids[0]
    ids = d["codes_ids"][None]; r = m(ids, use_cache=True); h, c = r.last_hidden_state, r.past_key_values; d["rows"] = h[0]; got, tops = [], []
    for i in range(12):  # greedy among the audio codes, without guidance
        z = m.embed_tokens.weight @ h[0, -1]; tops.append(z[151669:151669 + 64000]); n = int(tops[-1].argmax()) + 151669; got.append(n); r = m(torch.tensor([[n]]), past_key_values=c, use_cache=True); h, c = r.last_hidden_state, r.past_key_values
    keep(a.out / "planner.safetensors", d | {"next": torch.tensor(got), "scores": torch.stack(tops)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("checkpoints", type=pathlib.Path); p.add_argument("out", type=pathlib.Path); p.add_argument("part", choices=("text", "model", "full", "vae", "hear", "planner")); p.add_argument("--seconds", type=int, default=40); p.add_argument("--threads", type=int, default=8)
    a = p.parse_args(); torch.set_num_threads(a.threads); a.out.mkdir(parents=True, exist_ok=True); globals()[a.part](a)
