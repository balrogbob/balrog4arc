"""The files a music model consists of, for the settings page: what ACE-Step 1.5 needs, and whether a chosen file is the right one. Like image_files.py for pictures."""
import json, os, pathlib
from image_files import header

# (key, label, whether it is needed). The keys are the names of server.py's options. A folder will do where the file in it has its usual name.
PARTS = (("model", "Music model", True), ("music_full", "Full music model", False), ("music_encoder", "Text encoder", True), ("music_vae", "Sound decoder", True), ("music_planner", "Song planner", False))
FOLDERS = {}  # nothing to choose anew for every song
WHOLE = ("model", "music_full", "music_encoder", "music_vae", "music_planner")  # what stands in a folder of its own, so that a folder is chosen in the window
KINDS = {"ace-step": "ACE-Step 1.5"}
NAMES = {"model": "a music model", "music_full": "a music model", "music_encoder": "a text encoder", "music_vae": "a sound decoder", "music_planner": "a song planner"}
WORDS = ("vocab.json", "merges.txt", "added_tokens.json")
FILE = {"music_vae": "diffusion_pytorch_model.safetensors"}


def place(key, path):
    """The file meant by a path, which may be its folder."""
    p = pathlib.Path(os.path.expandvars(str(path)))
    return p / FILE.get(key, "model.safetensors") if p.is_dir() else p


def turbo(path):
    """Whether a music model is the fast one with 8 steps. The files themselves look alike."""
    try: return json.loads((place("model", path).parent / "config.json").read_text("utf8")).get("is_turbo", True) is not False
    except (OSError, ValueError, AttributeError): return True


def role(h):
    """(part, what is wrong with it or None) of a header; None if it is none that is known."""
    if "decoder.condition_embedder.weight" in h and "detokenizer.embed_tokens.weight" in h:
        return "model", None if h["decoder.condition_embedder.weight"][1] == (2048, 2048) and h.get("encoder.lyric_encoder.embed_tokens.weight", (0, 0))[1] == (2048, 1024) else "this size of ACE-Step is not supported"
    if "decoder.conv1.weight_g" in h and "decoder.block.0.conv_t1.weight_g" in h: return "music_vae", None if h.get("decoder.conv1.weight_v", (0, 0))[1] == (2048, 64, 7) else "this sound decoder belongs to another music model"
    if e := h.get("embed_tokens.weight"):
        if e[1] == (151669, 1024): return "music_encoder", None
        if e[1][0] == 217204: return "music_planner", None if e[1][1] == 2048 else "only the planner with 1.7B is supported so far"
    return None, None


def wrong(key, path, kind="ace-step"):
    """What is wrong with `path` as this part of the model, in words for the page; None if it fits."""
    p = pathlib.Path(os.path.expandvars(str(path)))
    if not p.is_absolute(): return "give the whole path, starting with the drive"
    f = place(key, p)
    if not f.is_file():
        if p.is_dir() and (p / "model.safetensors.index.json").is_file() and key == "music_planner": return "only the planner with 1.7B is supported so far"
        return f"the folder has no {f.name}" if p.is_dir() else "there is no such file or folder"
    try: part, why = role(header(f))
    except ValueError as x: return str(x)
    if part is None: return f"this file is not {NAMES[key]} that is known here"
    if part != ("model" if key == "music_full" else key): return f"this file is {NAMES[part]}, not {NAMES[key]}"
    if why: return why
    if part == "model":
        if not (f.parent / "silence_latent.pt").is_file(): return "silence_latent.pt is missing beside it"
        if key == "music_full" and turbo(f): return "this is the fast turbo model: it belongs under Music model. The full one is acestep-v15-base"
    if key in ("music_encoder", "music_planner") and (lost := [n for n in WORDS if not (f.parent / n).is_file()]): return f"{' and '.join(lost)} {'are' if len(lost) > 1 else 'is'} missing beside it"
    return None
