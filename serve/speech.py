"""Speech made by Qwen3-TTS: what a request may ask for, the voices that were saved, and the speeches made so far. The engine is bin/speech.exe, run by server.py's Speaker."""
import json, os, pathlib, random, re, shutil, struct, threading, time, uuid

RATE = 24000
LANGUAGES = {"zh": "chinese", "en": "english", "ja": "japanese", "ko": "korean", "de": "german", "fr": "french", "ru": "russian", "pt": "portuguese", "es": "spanish", "it": "italian"}
# The ready-made voices of the CustomVoice models and what their makers say about them.
READY = {"ryan": ("Ryan", "Lively male voice with a strong rhythm, native in English"), "aiden": ("Aiden", "Sunny American male voice, clear in the middle, native in English"), "vivian": ("Vivian", "Bright, slightly edgy young female voice, native in Chinese"), "serena": ("Serena", "Warm, gentle young female voice, native in Chinese"),
         "uncle_fu": ("Uncle Fu", "Seasoned male voice, low and mellow, native in Chinese"), "dylan": ("Dylan", "Youthful male voice, clear and natural, native in the Beijing dialect"), "eric": ("Eric", "Lively male voice, slightly husky, native in the Sichuan dialect"), "ono_anna": ("Ono Anna", "Playful female voice, light and nimble, native in Japanese"), "sohee": ("Sohee", "Warm female voice, full of feeling, native in Korean")}
# The names other programs know from OpenAI.
OTHERS = {"male": "ryan", "female": "serena", "alloy": "aiden", "echo": "ryan", "fable": "aiden", "onyx": "uncle_fu", "nova": "vivian", "shimmer": "serena", "coral": "serena", "sage": "serena", "ash": "ryan", "ballad": "aiden", "verse": "ryan", "cedar": "ryan", "marin": "vivian"}
KINDS = ("ready", "design", "clone")
PIECE, DESIGN, CLIP = 700, 1500, (1, 60)  # longer texts are spoken in pieces; a voice is only made up once, so a text for it has to be shorter; seconds of a recording
NUMBER = re.compile(r"(?:speech|voice)-[0-9a-f]{12,32}")


class BadRequest(Exception): pass


def text_of(b, key, most, needed=False):
    v = b.get(key)
    if v is None and not needed: return ""
    if not isinstance(v, str) or len(v) > most or needed and not v.strip(): raise BadRequest(f"{key} must be a text of up to {most:,} characters")
    return v.strip()


def pieces(text, most=PIECE):
    """A long text in parts that end where a sentence ends, or at least a word."""
    out, now = [], ""
    for s in re.findall(r".+?(?:[.!?…]+[\"'”’)]*(?=\s)|[。！？]+|\n+|$)\s*", text, re.S):
        while len(s) > most:
            cut = max(s.rfind(" ", 1, most), s.rfind("，", 1, most) + 1, s.rfind("、", 1, most) + 1)
            cut = cut if cut > 0 else most
            if now.strip(): out.append(now.strip())
            now, s = "", (out.append(s[:cut].strip()), s[cut:])[1]
        if len(now) + len(s) > most and now.strip(): out.append(now.strip()); now = ""
        now += s
    return out + ([now.strip()] if now.strip() else [])


def request(b, has, voices):
    """Checks a request. has: the kinds of voices that are set up. voices: the saved ones (Voices)."""
    text, how, about = text_of(b, "input", 20000, True), text_of(b, "instructions", 2000), text_of(b, "description", 2000)
    v = b.get("voice")
    v = (v.get("id") or v.get("name")) if isinstance(v, dict) else v
    if v is not None and not isinstance(v, str): raise BadRequest("voice must be the name of a voice")
    lang = str(b.get("language") or "").lower()
    lang = LANGUAGES.get(re.split("[-_]", lang)[0], lang)
    if lang in ("", "auto"): lang = ""
    elif lang not in LANGUAGES.values(): raise BadRequest("language must be one of " + ", ".join(LANGUAGES))
    seed = b.get("seed")
    if seed is None: seed = random.randrange(1 << 32)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 1 << 32: raise BadRequest("seed must be a whole number from 0 to 4294967295")
    r = {"text": text, "language": lang, "seed": seed, "how": how, "speaker": "", "clip": b"", "clip_text": ""}
    if about:
        if v: raise BadRequest("give either a voice or a description of one")
        if "design" not in has: raise BadRequest("voices cannot be made from a description here: that needs the VoiceDesign model, set under Speech model")
        if len(text) > DESIGN: raise BadRequest(f"with a description, input can have up to {DESIGN:,} characters. Save the voice first, then it can speak longer texts")
        return r | {"kind": "design", "how": about, "voice": "", "name": "New voice", "pieces": [text]}
    if saved := voices.find(v or ""):
        if "clone" not in has: raise BadRequest("saved voices need the Base model, set under Speech model")
        return r | {"kind": "clone", "how": "", "voice": saved["id"], "name": saved["name"], "clip": voices.clip(saved["id"]), "clip_text": saved["text"], "language": lang or saved.get("language", ""), "pieces": pieces(text)}
    name = (v or "").strip().lower().replace(" ", "_")
    name = OTHERS.get(name, name) or "ryan"
    if name not in READY: raise BadRequest(f"there is no voice named {v}. There is: " + ", ".join([*(READY if "ready" in has else ()), *(s["name"] for s in voices.list())]))
    if "ready" not in has: raise BadRequest("the ready-made voices need the CustomVoice model, set under Speech model" + (". Name a saved voice" if "clone" in has else ". Describe the voice instead"))
    return r | {"kind": "ready", "speaker": name, "voice": name, "name": READY[name][0], "pieces": pieces(text)}


def line(i, r, text):
    """One piece of a request as speech.exe reads it."""
    t = [r[k].encode("utf8", "replace") for k in ("how", "speaker", "language", "clip_text")]
    t = [text.encode("utf8", "replace"), *t, r["clip"]]
    return b"say %d %d %d 0.9 50 0 %d %d %d %d %d %d\n" % (i, KINDS.index(r["kind"]), r["seed"], *map(len, t)) + b"".join(t)


def wav(pcm, rate=RATE): return b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16) + b"data" + struct.pack("<I", len(pcm)) + pcm


class Shelf:
    """Sounds with what is known about them, two files for each: ID.json and ID.wav."""
    KIND, SPARE = "speech", 1 << 30

    def __init__(self, folder): self.folder, self.lock = pathlib.Path(folder), threading.RLock()

    def put(self, about, pcm):
        about = {"id": f"{self.KIND}-{uuid.uuid4().hex[:20]}", "t": time.time(), "seconds": round(len(pcm) / 2 / RATE, 2)} | about
        with self.lock:
            self.folder.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(self.folder).free < len(pcm) + self.SPARE: raise OSError(f"the drive with the {self.KIND} files is nearly full")
            for end, data in ((".wav", wav(pcm)), (".json", json.dumps(about, ensure_ascii=False, indent=1).encode())):
                part = self.folder / (about["id"] + ".part")
                part.write_bytes(data)
                os.replace(part, self.folder / (about["id"] + end))
        return about

    def get(self, number):
        try: return json.loads((self.folder / (number + ".json")).read_text("utf8")) if NUMBER.fullmatch(number) else None
        except (OSError, ValueError): return None

    def sound(self, number):
        """The WAV file."""
        try: return (self.folder / (number + ".wav")).read_bytes() if NUMBER.fullmatch(number) else None
        except OSError: return None

    def clip(self, number): return (self.sound(number) or b"")[44:]

    def delete(self, number):
        if not NUMBER.fullmatch(number): return False
        with self.lock:
            there = (self.folder / (number + ".json")).is_file()
            for end in (".json", ".wav"): (self.folder / (number + end)).unlink(missing_ok=True)
        return there

    def list(self):
        """The newest first."""
        found = [a for p in self.folder.glob(self.KIND + "-*.json") if isinstance(a := self.get(p.stem), dict)] if self.folder.is_dir() else []
        return sorted(found, key=lambda a: -a.get("t", 0))


class Voices(Shelf):
    """The voices to speak with again: a recording each, or a sample of a voice that was made from a description."""
    KIND = "voice"

    def find(self, name): return next((a for a in self.list() if name and (a["id"] == name or a["name"].lower() == name.strip().lower())), None)

    def add(self, name, pcm, text="", language="", description=""):
        if not isinstance(name, str) or not (name := " ".join(name.split())) or len(name) > 60: raise BadRequest("name must have 1 to 60 characters")
        if name.lower().replace(" ", "_") in {*READY, *OTHERS} or NUMBER.fullmatch(name): raise BadRequest(f"{name} is the name of a ready-made voice: choose another")
        if not isinstance(text, str) or len(text) > 2000: raise BadRequest("text must be what is said in the recording, in up to 2,000 characters")
        if language and language not in LANGUAGES.values(): raise BadRequest("language must be one of " + ", ".join(LANGUAGES.values()))
        s = len(pcm) / 2 / RATE
        if not CLIP[0] <= s <= CLIP[1] + 0.5: raise BadRequest(f"the recording has {s:.1f} seconds. It can have {CLIP[0]} to {CLIP[1]}; 5 to 20 are best")
        with self.lock:
            if self.find(name): raise BadRequest(f"there is a voice named {name} already")
            return self.put({"name": name, "text": text.strip(), "language": language, "description": description}, pcm)
