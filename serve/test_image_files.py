"""python serve/test_image_files.py [FOLDER ...]   Checks image_files.py with made-up headers; with folders, also tells what it takes the files there for."""
import json, pathlib, struct, sys, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import image_files as f

I, S, B = "I8", "F32", "BF16"
MOSS = {"shared_block_modulation.weight": (B, [18432, 3072]), "layers.41.proj.qkv.weight": (I, [9216, 3072]), "layers.41.proj.qkv.weight_scale": (S, [9216, 1])}
TEXT = {"model.language_model.embed_tokens.weight": (I, [248320, 4096]), "model.language_model.layers.31.mlp.up_proj.weight": (I, [12288, 4096]), "model.language_model.layers.31.mlp.up_proj.weight_scale": (S, [12288, 1])}
VAE = {"decoder.conv_in.weight": (S, [512, 32, 3, 3]), "bn.running_var": (S, [128])}
SEED = {"blocks.0.attn.proj_qkv.vid.weight": (I, [9216, 3072]), "blocks.35.mlp.txt.proj_out.weight": (I, [3072, 12288]), "blocks.35.mlp.txt.proj_out.weight_scale": (S, [3072, 1]), "positive_conditioning": (B, [58, 5120])}
SEED_VAE = {"decoder.conv_in.weight": (S, [512, 16, 3, 3, 3]), "decoder.up_blocks.0.upsamplers.0.upscale_conv.weight": (S, [4096, 512, 1, 1, 1])}
DEPTH = {"model.backbone.embeddings.patch_embeddings.projection.weight": ("F32", [1024, 3, 14, 14]), "model.backbone.encoder.layer.23.attention.attention.query.weight": ("F32", [1024, 1024]), "model.head.scratch.output_conv1.weight": ("F32", [128, 256, 3, 3]), "model.head.scratch.sky_output_conv2.2.weight": ("F32", [1, 32, 1, 1])}
SMALL = {**DEPTH, "model.backbone.embeddings.patch_embeddings.projection.weight": ("F32", [768, 3, 14, 14])}
GUIDE = {"layers.0.proj.ffn_up_gate.lora_A.weight": (B, [64, 3072]), "video_embedder.weight": (B, [3072, 384]), "video_embedder.bias": (B, [3072])}
CASES = [("upscaler", SEED, None), ("upscaler_vae", SEED_VAE, None), ("upscaler", {**SEED, "blocks.35.mlp.txt.proj_out.weight": (B, [3072, 12288])}, "not in int8"), ("upscaler", {k: v for k, v in SEED.items() if "35" not in k}, "another size"), ("upscaler", MOSS, "is an image model, not an upscaler"), ("image_vae", SEED_VAE, "not a VAE"),
         ("model", MOSS, None), ("image_encoder", TEXT, None), ("image_vae", VAE, None), ("fast_lora", {"layers.0.proj.ffn_up_gate.lora_A.weight": (B, [16, 3072])}, None),
         ("model", {**MOSS, "layers.41.proj.qkv.weight": (B, [9216, 3072])}, "not in int8"), ("model", {**MOSS, "layers.42.proj.qkv.weight": (I, [9216, 3072])}, "other layers"), ("model", VAE, "is a VAE, not an image model"),
         ("image_vae", {"decoder.conv_in.weight": (S, [512, 4, 3, 3])}, "another image model"), ("image_encoder", {"model.embed_tokens.weight": (B, [32000, 4096])}, "another language model"),
         ("fast_lora", {"unet.down.lora_down.weight": (B, [16, 320])}, "does not belong"), ("model", {"x": (B, [1])}, "not an image model that is known"),
         ("control_lora", GUIDE, None), ("control_lora", {"layers.0.proj.ffn_up_gate.lora_A.weight": (B, [16, 3072])}, "is a LoRA, not a control file"), ("mask_lora", GUIDE, "is a control file, not a LoRA"), ("depth_model", DEPTH, None)]
ANIMA = {"net.llm_adapter.embed.weight": (B, [32128, 1024]), "net.blocks.27.cross_attn.q_proj.weight": (B, [2048, 2048])}
QWEN = {"model.embed_tokens.weight": (B, [151936, 1024]), "model.layers.27.self_attn.q_norm.weight": (B, [128])}
QVAE = {"decoder.conv1.weight": (B, [384, 16, 3, 3, 3]), "decoder.middle.1.to_qkv.weight": (B, [1152, 384, 1, 1])}
TURBO = {"diffusion_model.blocks.0.mlp.layer1.lora_A.weight": (B, [32, 2048])}
STEER = {"lllite_conditioning1.conv1.weight": (S, [32, 3, 4, 4]), "lllite_dit_blocks_0_self_attn_q_proj.down.weight": (S, [64, 2048])}
MARKS = {**STEER, "lllite_conditioning1.conv1.weight": (S, [32, 4, 4, 4])}
ANIMAS = [("depth_model", DEPTH, None), ("depth_model", SMALL, "another version"), ("depth_model", SEED, "is an upscaler, not a depth model"), ("model", ANIMA, None), ("image_encoder", QWEN, None), ("image_vae", QVAE, None), ("fast_lora", TURBO, None), ("model", MOSS, "does not belong to Anima"), ("image_vae", VAE, "does not belong to Anima"), ("image_encoder", TEXT, "does not belong to Anima"),
          ("model", STEER, "is a control file, not"), ("fast_lora", {"layers.0.proj.ffn_up_gate.lora_A.weight": (B, [16, 3072])}, "does not belong"), ("model", {**ANIMA, "net.blocks.27.cross_attn.q_proj.weight": (I, [2048, 2048])}, "in bf16"), ("model", {**ANIMA, "net.blocks.28.cross_attn.q_proj.weight": (B, [2048, 2048])}, "another size"), ("image_tokenizer2", ANIMA, "not T5's")]
bad = 0
with tempfile.TemporaryDirectory() as d:
    p = pathlib.Path(d) / "a.safetensors"
    def check(key, path, want):
        global bad
        got = f.wrong(key, path); ok = got is None if want is None else bool(got) and want in got; bad += not ok
        print("ok   " if ok else "WRONG", key, "->", got)
    for key, h, want in CASES:
        t = json.dumps({"__metadata__": {"format": "pt"}, **{k: {"dtype": a, "shape": s, "data_offsets": [0, 0]} for k, (a, s) in h.items()}}).encode(); p.write_bytes(struct.pack("<Q", len(t)) + t); check(key, p, want)
    import anima_files
    for key, h, want in ANIMAS:
        t = json.dumps({k: {"dtype": a, "shape": s, "data_offsets": [0, 0]} for k, (a, s) in h.items()}).encode(); p.write_bytes(struct.pack("<Q", len(t)) + t); got = anima_files.wrong(key, p); ok = got is None if want is None else bool(got) and want in got; bad += not ok; print("ok   " if ok else "WRONG", "Anima's", key, "->", got)
    for h, key in ((ANIMA, "model"), (QVAE, "image_vae"), (TURBO, "fast_lora")):
        t = json.dumps({k: {"dtype": a, "shape": s, "data_offsets": [0, 0]} for k, (a, s) in h.items()}).encode(); p.write_bytes(struct.pack("<Q", len(t)) + t); check(key, p, "does not belong to MOSS-Image")
    for junk in (b"", b"GGUF", b"\xff" * 64, struct.pack("<Q", 4) + b"[1,2", struct.pack("<Q", 6) + b"[1, 2]", struct.pack("<Q", 7) + b'{"a":1}'): p.write_bytes(junk); check("model", p, "not a .safetensors file")
    check("model", "a.safetensors", "whole path"); check("model", pathlib.Path(d) / "none", "there is no such"); check("loras", d, None); check("loras", p, "no such folder"); check("image_tokenizer", d, "no vocab.json")
    def write(q, h): t = json.dumps({k: {"dtype": a, "shape": s, "data_offsets": [0, 0]} for k, (a, s) in h.items()}).encode(); q.parent.mkdir(exist_ok=True); q.write_bytes(struct.pack("<Q", len(t)) + t)
    def same(what, got, want):
        global bad
        bad += got != want; print("ok   " if got == want else "WRONG", what, "->", got)
    home = pathlib.Path(d) / "models"; write(home / "b.safetensors", MOSS); write(home / "A.safetensors", MOSS); write(home / "sub/c.safetensors", MOSS) if (home / "sub").mkdir() is None else 0; write(home / "v.safetensors", VAE); (home / "x.txt").write_text("x"); write(pathlib.Path(d) / "outside.safetensors", MOSS)
    shelf = f.Shelf(home, "model"); same("models", shelf.names(), ["A.safetensors", "b.safetensors", "sub/c.safetensors"]); same("VAEs", f.Shelf(home, "image_vae").names(), ["v.safetensors"]); same("no folder", f.Shelf(None, "lora").names(), [])
    same("in a folder below", shelf.find("sub/c.safetensors"), home / "sub" / "c.safetensors")
    for n in ("../outside.safetensors", str(pathlib.Path(d) / "outside.safetensors"), "v.safetensors", "none", "", None, 3, ["b.safetensors"]): same(f"find {n!r}"[:40], shelf.find(n), None)
    steers = pathlib.Path(d) / "steers"; steers.mkdir(); write(steers / "pose.safetensors", {"lllite_conditioning1.conv1.weight": (S, [32, 3, 4, 4]), "lllite_unet_x.down.weight": (S, [4, 4])}); same("another model's control file", bool(anima_files.wrong("controls", steers)), True)
    write(steers / "any.safetensors", STEER); write(steers / "paint.safetensors", MARKS); write(steers / "aspp.safetensors", {**STEER, "lllite_conditioning1.aspp.0.weight": (S, [1])}); same("control files", f.Shelf(steers, "control", "anima").names(), ["any.safetensors"]); same("for marks", f.Shelf(steers, "marks", "anima").names(), ["paint.safetensors"]); same("their folder", anima_files.wrong("controls", steers), None); same("a folder without", bool(anima_files.wrong("controls", home)), True)
    (home / "b.safetensors").unlink(); write(home / "A.safetensors", VAE); (home / "A.safetensors").open("ab").write(b"  "); same("after changes", shelf.names(), ["sub/c.safetensors"]); same("one file", f.Shelf(home / "v.safetensors", "image_vae").names(), ["v.safetensors"])
    check("model", home, None); check("loras", home, None); check("image_vae", home / "sub", "no file that is a VAE for MOSS-Image")
for folder in sys.argv[1:]:
    for p in sorted(pathlib.Path(folder).glob("*.safetensors")):
        try: print(p.name, "->", f.role(f.header(p)))
        except ValueError as x: print(p.name, "->", x)
print("all right" if not bad else f"{bad} WRONG"); sys.exit(bool(bad))
