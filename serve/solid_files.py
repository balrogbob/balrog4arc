"""The files of the 3D model maker, for the settings page: what Pixal3D needs, and whether a chosen file is the right one. Like image_files.py for pictures."""
import os, pathlib
from image_files import header

# (key, label, whether it is needed). The keys are the names of server.py's options.
PARTS = (("solid_model", "3D model maker (Pixal3D multi-view)", True), ("solid_eyes", "Picture encoder (DINOv3 with NAF)", True), ("solid_shape", "Shape decoder (TRELLIS.2)", True), ("solid_colour", "Texture decoder (TRELLIS.2)", True), ("solid_cutter", "Background remover (BiRefNet)", False))
FOLDERS = {}
KINDS = {"pixal3d": "Pixal3D"}
NAMES = {"solid_model": "a 3D model maker", "solid_eyes": "a DINOv3 picture encoder", "solid_shape": "a TRELLIS.2 shape decoder", "solid_colour": "a TRELLIS.2 texture decoder", "solid_cutter": "a BiRefNet background remover"}


def role(h):
    """(part, what is wrong with it or None) of a header; None if it is none that is known."""
    starts = lambda s: any(k.startswith((s, "model." + s, "model.diffusion_model." + s)) for k in h)
    if starts("img2shape.") and starts("structure_model."): return "solid_model", None if all(starts(s) for s in ("img2shape_512.", "shape2txt.")) else "parts of the model are missing in this file"
    if starts("shape_dec.") and starts("struct_dec."): return "solid_shape", None
    if starts("txt_dec."): return "solid_colour", None
    if starts("bb.patch_embed.") and starts("decoder.decoder_block1."): return "solid_cutter", None if h.get("bb.patch_embed.proj.weight", (0, [0]))[1][0] == 192 else "only the large BiRefNet works here, not its small versions"
    if any("naf" in k.lower() for k in h) and any(v[1] and v[1][-1] == 1024 for v in h.values()): return "solid_eyes", None
    if any("layer_scale" in k or "register_tokens" in k for k in h): return "solid_eyes", "this DINOv3 lacks NAF, which sharpens what it sees: the file dino_v3_L_naf_fp32 has both"
    return None, None


def wrong(key, path, kind="pixal3d"):
    """What is wrong with `path` as this part of the model, in words for the page; None if it fits."""
    p = pathlib.Path(os.path.expandvars(str(path)))
    if not p.is_absolute(): return "give the whole path, starting with the drive"
    if not p.is_file(): return "this is a folder, not a file" if p.is_dir() else "there is no such file"
    try: part, why = role(header(p))
    except ValueError as x: return str(x)
    if part is None: return f"this file is not {NAMES[key]} that is known here"
    if part != key: return f"this file is {NAMES[part]}, not {NAMES[key]}"
    return why
