"""The files a speech model consists of, for the settings page: the folders of Qwen3-TTS, and whether a chosen one is the right one. Like music_files.py for songs."""
import json, os, pathlib
from image_files import header

# (key, label, whether it is needed). One of the three is enough, whichever.
PARTS = (("speech_ready", "Ready-made voices (CustomVoice)", False), ("speech_design", "Voices from a description (VoiceDesign)", False), ("speech_clone", "Voices from a recording (Base)", False))
FOLDERS = {}
WHOLE = tuple(k for k, _, _ in PARTS)
KINDS = {"qwen3-tts": "Qwen3-TTS"}
TYPES = {"custom_voice": ("speech_ready", "the model with ready-made voices (CustomVoice)"), "voice_design": ("speech_design", "the model for voices from a description (VoiceDesign)"), "base": ("speech_clone", "the model for voices from a recording (Base)")}
WORDS = ("vocab.json", "merges.txt", "tokenizer_config.json")


def place(key, path):
    """The folder meant by a path, which may be the file in it."""
    p = pathlib.Path(os.path.expandvars(str(path)))
    return p.parent if p.suffix == ".safetensors" else p


def about(folder):
    try: c = json.loads((folder / "config.json").read_text("utf8"))
    except (OSError, ValueError): return {}
    return c if isinstance(c, dict) and c.get("model_type") == "qwen3_tts" else {}


def small(path): return about(place("", path)).get("tts_model_size") == "0b6"


def wrong(key, path, kind="qwen3-tts"):
    """What is wrong with `path` as this part of the model, in words for the page; None if it fits."""
    p = pathlib.Path(os.path.expandvars(str(path)))
    if not p.is_absolute(): return "give the whole path, starting with the drive"
    d = place(key, p)
    if not d.is_dir(): return "there is no such file or folder"
    if not (c := about(d)): return "this folder is not one of Qwen3-TTS: its config.json is missing or another model's"
    part, name = TYPES.get(c.get("tts_model_type"), (None, "a kind of model that is not known here"))
    if part != key: return f"this is {name}, not {next(n for k, n in TYPES.values() if k == key)}"
    if not (d / "model.safetensors").is_file(): return "the folder has no model.safetensors"
    if not (d / "speech_tokenizer" / "model.safetensors").is_file(): return "speech_tokenizer/model.safetensors is missing in the folder"
    try: h = header(d / "model.safetensors")
    except ValueError as x: return str(x)
    if h.get("talker.codec_head.weight", (0, 0))[1] not in ((3072, 2048), (3072, 1024)): return "this size of Qwen3-TTS is not supported"
    whole = lambda f: all((f / n).is_file() for n in WORDS)  # one of the published folders came without vocab.json; another one's is the same
    if not whole(d) and not any(whole(f) for f in d.parent.glob("Qwen3-TTS*")): return " and ".join(n for n in WORDS if not (d / n).is_file()) + " is missing in the folder, and there is no other folder of Qwen3-TTS beside it that has it"
    return None
