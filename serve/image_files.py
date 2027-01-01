"""The files an image model consists of, for the settings page: which kinds of model there are, what each needs, and whether a chosen file is the right one.
Only the header of a .safetensors file is read, so this is quick even for files of many gigabytes."""
import json, os, pathlib, struct, threading

# (key, label, whether it is needed). The keys are the names of server.py's options. FOLDERS: the ones whose files are chosen anew for every picture.
PARTS = (("model", "Folder with image models (unet)", True), ("image_vae", "Folder with VAEs", True), ("loras", "Folder with LoRAs", False), ("image_encoder", "Text encoder", True),
         ("image_tokenizer", "Tokenizer folder of the text encoder", True), ("fast_lora", "LoRA for 8 steps", False), ("fast4_lora", "LoRA for 4 steps", False), ("mask_lora", "LoRA for marked places (AnyPaint)", False),
         ("control_lora", "Control LoRA for color and depth", False), ("depth_model", "Depth maps (Depth Anything 3, mono large)", False),
         ("upscaler", "Upscaler (SeedVR2-7B)", False), ("upscaler_vae", "VAE of the upscaler", False))
LARGER = ("upscaler", "upscaler_vae")  # SeedVR2 makes pictures larger. It works with or without an image model
FOLDERS = {"model": "model", "image_vae": "image_vae", "loras": "lora"}
SLOTS = 5  # LoRAs to choose on the page
KINDS = {"moss-image": "MOSS-Image", "anima": "Anima"}  # what the engine can run
TOKENIZER = ("vocab.json", "merges.txt", "tokenizer_config.json")


def header(path):
    """{name: (type, shape)}, or a ValueError that says what is wrong."""
    try:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            if not 2 <= n < 1 << 26: raise ValueError
            h = json.loads(f.read(n))
            return {k: (v["dtype"], tuple(v["shape"])) for k, v in h.items() if k != "__metadata__"}
    except OSError as x: raise ValueError(f"the file cannot be read: {x.strerror or x}")
    except (ValueError, KeyError, TypeError, AttributeError, struct.error, RecursionError): raise ValueError("this is not a .safetensors file")


def role(h):
    """(part, kind, what is wrong with it or None) of a header. part: model, image_encoder, image_vae or lora; None if it is none that is known."""
    ends = lambda s: next((h[k] for k in h if k.endswith(s)), None)
    if c := h.get("lllite_conditioning1.conv1.weight"):  # marks: it looks at the picture and at marked places in it
        if not any(k.startswith("lllite_dit_blocks_") for k in h): return "control", None, "this control file belongs to another image model"
        return "marks" if c[1][1:2] == (4,) else "control", "anima", "its layers (ASPP) are not supported" if any(".aspp." in k for k in h) else None
    if (w := ends("video_embedder.weight")) and w[1][1:] == (384,) and any("ffn_up_gate.lora_" in k for k in h): return "control", "moss-image", None  # a LoRA with a way in for two maps
    if any(".lora_" in k or ".lora_A." in k for k in h): return "lora", "moss-image" if any("ffn_up_gate" in k for k in h) else "anima" if any("blocks" in k and ("mlp.layer1" in k or "mlp_layer1" in k or "cross_attn.output_proj" in k or "cross_attn_output_proj" in k) for k in h) else None, None
    if ends("llm_adapter.embed.weight"):
        w = ends("blocks.27.cross_attn.q_proj.weight")
        if not w or w[1] != (2048, 2048) or ends("blocks.28.cross_attn.q_proj.weight"): return "model", "anima", "this version of Anima has another size than the one that is supported"
        return "model", "anima", None if w[0] in ("BF16", "F16", "F32") else "this Anima is already in int8 or another small format: the engine needs the file in bf16"
    if (c := h.get("decoder.conv1.weight")) and "decoder.middle.1.to_qkv.weight" in h: return "image_vae", "anima" if c[1] == (384, 16, 3, 3, 3) else None, None if c[1] == (384, 16, 3, 3, 3) else "this VAE belongs to another model: Anima needs Qwen-Image's"
    if ends("patch_embeddings.projection.weight") and ends("scratch.output_conv1.weight"):
        big = h.get("model.backbone.embeddings.patch_embeddings.projection.weight", (0, ()))[1] == (1024, 3, 14, 14) and "model.backbone.encoder.layer.23.attention.attention.query.weight" in h
        return "depth_model", "anima", None if big and "model.head.scratch.sky_output_conv2.2.weight" in h else "this Depth Anything is another version: the engine needs Depth Anything 3, mono large"
    if ends("blocks.0.attn.proj_qkv.vid.weight"):
        w = ends("blocks.35.mlp.txt.proj_out.weight")
        if not w or w[1] != (3072, 12288) or ends("blocks.36.ada.vid.attn_gate"): return "upscaler", "seedvr2", "this SeedVR2 has another size: the engine needs SeedVR2-7B"
        return "upscaler", "seedvr2", None if w[0] == "I8" and ends("blocks.35.mlp.txt.proj_out.weight_scale") and ends("positive_conditioning") else "this SeedVR2 is not in int8: the engine needs the int8 convrot file"
    if ends("shared_block_modulation.weight"):
        w, last = ends("layers.41.proj.qkv.weight"), ends("layers.42.proj.qkv.weight")
        if not w or last: return "model", "moss-image", "this version of MOSS-Image has other layers than the one that is supported"
        return "model", "moss-image", None if w[0] == "I8" and ends("layers.41.proj.qkv.weight_scale") else "this MOSS-Image is not in int8: the engine needs the int8 convrot file"
    if e := ends("embed_tokens.weight"):
        if e[1][1:] == (1024,) and ends("layers.27.self_attn.q_norm.weight") and not ends("layers.28.self_attn.q_norm.weight"): return "image_encoder", "anima", None if e[0] in ("BF16", "F16", "F32") else "this Qwen3-0.6B is not in bf16"
        if e[1] != (248320, 4096) or not ends("layers.31.mlp.up_proj.weight"): return "image_encoder", None, "MOSS-Image needs Qwen3.5-9B as its text encoder, Anima needs Qwen3-0.6B, and this is another language model"
        return "image_encoder", "moss-image", None if e[0] == "I8" and ends("layers.31.mlp.up_proj.weight_scale") else "this Qwen3.5-9B is not in int8: the engine needs the int8 convrot file"
    if c := ends("decoder.conv_in.weight"):
        if len(c[1]) == 5 and c[1][1] == 16 and ends("decoder.up_blocks.0.upsamplers.0.upscale_conv.weight"): return "upscaler_vae", "seedvr2", None
        ok = c[1][1:2] == (32,) and ends("bn.running_var")
        return "image_vae", "moss-image" if ok else None, None if ok else "this VAE belongs to another image model: MOSS-Image needs FLUX.2's, Anima needs Qwen-Image's"
    return None, None, None


NAMES = {"model": "an image model", "image_encoder": "a text encoder", "image_vae": "a VAE", "lora": "a LoRA", "upscaler": "an upscaler", "upscaler_vae": "an upscaler's VAE", "control": "a control file", "marks": "a control file", "depth_model": "a depth model"}


def wrong(key, path, kind="moss-image"):
    """What is wrong with `path` as this part of a model of this kind, in words for the page; None if it fits."""
    p = pathlib.Path(os.path.expandvars(str(path)))
    if not p.is_absolute(): return "give the whole path, starting with the drive"
    if key == "controls": return None if p.is_dir() and any(Shelf(p, k, kind).names() for k in ("control", "marks")) else f"there is no folder with control files for {KINDS[kind]} there"
    if key in FOLDERS and p.is_dir(): return None if key == "loras" or Shelf(p, FOLDERS[key], kind).names() else f"the folder has no file that is {NAMES[FOLDERS[key]]} for {KINDS[kind]}"
    if key == "loras": return "there is no such folder"
    if key == "image_tokenizer":
        if not p.is_dir(): return "there is no such folder"
        lost = [n for n in TOKENIZER if not (p / n).is_file()]
        return f"the folder has no {' and no '.join(lost)}" if lost else None
    if not p.is_file(): return "there is no such folder or file" if key in FOLDERS else "there is no such file"
    if key == "image_tokenizer2":
        try: t = json.loads(p.read_text("utf8")) if p.stat().st_size < 1 << 26 else None
        except (OSError, ValueError, RecursionError): t = None
        m = t.get("model") if isinstance(t, dict) else None
        return None if isinstance(m, dict) and m.get("type") == "Unigram" and isinstance(m.get("vocab"), list) and 32000 <= len(m["vocab"]) <= 32128 else "this is not T5's tokenizer.json"
    try: part, of, why = role(header(p))
    except ValueError as x: return str(x)
    want = "lora" if key in ("fast_lora", "fast4_lora", "mask_lora") else "control" if key == "control_lora" else key
    if part is None: return f"this file is not {NAMES[want]} that is known here"
    if part != want: return f"this file is {NAMES[part]}, not {NAMES[want]}"
    return why or (None if of == kind or key in LARGER or key == "depth_model" else f"this file does not belong to {KINDS[kind]}")


class Shelf:
    """The files of a folder, and of the folders in it, that are one part of an image model. Requests name them by their path inside it; no other file can be asked for.
    place may also be a single file: then there is nothing else to choose."""

    def __init__(self, place, part, kind="moss-image"): self.place, self.part, self.kind, self.known, self.lock, self.last = pathlib.Path(place) if place else None, part, kind, {}, threading.Lock(), None

    def fits(self, path):
        try: part, kind, why = role(header(path))
        except ValueError: return False
        return part == self.part and kind == self.kind and not why

    def files(self):
        """{name: path}. A file's header is read once, and again only when the file has changed."""
        if not self.place: return {}
        if self.place.is_file(): return {self.place.name: self.place}
        out, seen = {}, {}
        with self.lock:
            for d, _, names in os.walk(self.place):
                for n in names:
                    if not n.lower().endswith(".safetensors"): continue
                    p = pathlib.Path(d) / n
                    try: s = p.stat()
                    except OSError: continue
                    key = (str(p), s.st_size, s.st_mtime_ns)
                    seen[key] = self.known[key] if key in self.known else self.fits(p)
                    if seen[key]: out[p.relative_to(self.place).as_posix()] = p
            self.known = seen
        return dict(sorted(out.items(), key=lambda x: x[0].lower()))

    def names(self): return list(self.files())

    def usual(self, files):
        """The name to take when a request gives none: the one used last, or the first."""
        return self.last if self.last in files else next(iter(files), None)

    def find(self, name):
        """The path of a file by its name; None if there is none, or if it is not one of these."""
        return self.files().get(name) if isinstance(name, str) else None
