"""Songs made by ACE-Step 1.5: what a request may ask for, and WAV files. The engine is bin/music.exe, run by server.py's Musician."""
import random, re, struct

RATE = 48000
SECONDS = (10, 600)
BPM = (30, 300)
BEATS = (2, 3, 4, 6)
KEYS = [n + a + m for n in "CDEFGAB" for a in ("", "#", "b") for m in (" major", " minor")]
LANGUAGES = {"en": "English", "ar": "Arabic", "az": "Azerbaijani", "bn": "Bengali", "bg": "Bulgarian", "yue": "Cantonese", "ca": "Catalan", "zh": "Chinese", "hr": "Croatian", "cs": "Czech", "da": "Danish", "nl": "Dutch", "fi": "Finnish", "fr": "French",
             "de": "German", "el": "Greek", "ht": "Haitian Creole", "he": "Hebrew", "hi": "Hindi", "hu": "Hungarian", "is": "Icelandic", "id": "Indonesian", "it": "Italian", "ja": "Japanese", "ko": "Korean", "la": "Latin", "lt": "Lithuanian", "ms": "Malay",
             "ne": "Nepali", "no": "Norwegian", "fa": "Persian", "pl": "Polish", "pt": "Portuguese", "pa": "Punjabi", "ro": "Romanian", "ru": "Russian", "sa": "Sanskrit", "sr": "Serbian", "sk": "Slovak", "es": "Spanish", "sw": "Swahili", "sv": "Swedish",
             "tl": "Tagalog", "ta": "Tamil", "te": "Telugu", "th": "Thai", "tr": "Turkish", "uk": "Ukrainian", "ur": "Urdu", "vi": "Vietnamese"}
FORMATS = {"wav": ("audio/wav", []), "mp3": ("audio/mpeg", ["-b:a", "256k", "-f", "mp3"]), "flac": ("audio/flac", ["-f", "flac"]), "opus": ("audio/ogg", ["-c:a", "libopus", "-b:a", "160k", "-f", "ogg"])}


class BadRequest(Exception): pass


def number(b, key, lo, hi, default=0):
    v = b.get(key)
    if v is None: return default
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or not lo <= v <= hi: raise BadRequest(f"{key} must be a number from {lo} to {hi}")
    return round(v)


def request(b, planner, qualities=("fast",)):
    """Checks a request. What it leaves out is chosen by the song planner, if there is one and it is wanted. planner: whether there is one. qualities: "fast" (the turbo model), "full" (the base model) or both; the first is meant if none is named."""
    text, lyrics, plan, more = b.get("prompt"), b.get("lyrics") or "", b.get("planner"), b.get("enhance")
    if not isinstance(text, str) or not text.strip() or len(text) > 4000: raise BadRequest("prompt must describe the music, in up to 4,000 characters")
    if not isinstance(lyrics, str) or len(lyrics) > 8000: raise BadRequest("lyrics must be a text of up to 8,000 characters")
    for k, v in (("planner", plan), ("enhance", more)):
        if v not in (None, True, False): raise BadRequest(f"{k} must be true or false")
    if (quality := b.get("quality") or qualities[0]) not in ("fast", "full"): raise BadRequest("quality must be fast or full")
    if quality not in qualities: raise BadRequest(f"only quality {qualities[0]} is set up on this server")
    if plan and not planner: raise BadRequest("the song planner is not set up on this server")
    key = b.get("key") or ""
    m = re.fullmatch(r"\s*([A-Ga-g])\s*([#b♯♭]?)\s*(major|minor)\s*", key, re.I) if isinstance(key, str) else None
    if key and not m: raise BadRequest("key must be like C major or F# minor")
    language = b.get("language") or ""
    if language and language not in LANGUAGES: raise BadRequest("language must be one of " + ", ".join(sorted(LANGUAGES)))
    beats = b.get("time_signature")
    if beats is not None and str(beats).split("/")[0] not in map(str, BEATS): raise BadRequest("time_signature can be 2, 3, 4 or 6 beats to the bar")
    return {"prompt": text.strip(), "lyrics": lyrics.strip(), "seconds": number(b, "duration", *SECONDS), "bpm": number(b, "bpm", *BPM), "beats": int(str(beats).split("/")[0]) if beats is not None else 0,
            "key": m[1].upper() + m[2].replace("♯", "#").replace("♭", "b").replace("B", "b") + " " + m[3].lower() if m else "", "language": language, "seed": number(b, "seed", 0, (1 << 32) - 1, random.randrange(1 << 32)),
            "planner": planner if plan is None else plan, "enhance": more is not False, "full": quality == "full"}


def line(i, r):
    """The request as music.exe reads it."""
    t = [r[k].encode("utf8", "replace") for k in ("prompt", "lyrics", "key", "language")]
    return b"make %d %d %d %d 3 %d %d %d %d %d %d %d %d\n" % (i, r["seconds"], r["bpm"], r["beats"], r["seed"], r["planner"], r["enhance"], r["full"], *map(len, t)) + b"".join(t)


def wav(pcm, rate=RATE):
    """16-bit samples, left and right in turn, as a WAV file."""
    return b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 2, rate, rate * 4, 4, 16) + b"data" + struct.pack("<I", len(pcm)) + pcm
