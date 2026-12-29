"""Songs made by ACE-Step 1.5: what a request may ask for, and WAV files. The engine is bin/music.exe, run by server.py's Musician."""
import base64, binascii, random, re, struct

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


def _s(name, option, usual, label, help, group="expert", lo=None, hi=None, step=None, of=None, needs=None):
    return {"name": name, "option": option, "usual": usual, "label": label, "help": help, "group": group, **({"lo": lo, "hi": hi, "step": step} if step else {}), **({"of": of} if of else {}), **({"needs": needs} if needs else {})}


# The finer settings, all optional: name in the API, option of bin/music.exe, usual value, and how the page shows them. Numbers have lo, hi and step, choices have `of`, the others are
# switches or texts. needs: what a setting is for, the song planner or the full music model. The page builds its controls from this list.
SETTINGS = [
    _s("planner_guidance", "planner-follows", 2.0, "Follows the prompt", "Higher keeps the sketch closer to your description and lyrics, lower leaves the planner more to itself.", "main", 1, 5, 0.1, needs="planner"),
    _s("planner_temperature", "planner-freedom", 0.85, "Creativity", "How freely the planner chooses. Higher is more varied and surprising, lower is safer.", "main", 0.1, 2, 0.05, needs="planner"),
    _s("sketch_strength", "sketch", 1.0, "Keeps to the sketch", "For this share of the steps the music follows the planner's sketch, after that it goes its own way. Lower is freer.", "main", 0, 1, 0.05, needs="planner"),
    _s("variation", "variation", 0.0, "Variation", "Mixes this much of another random start into the song: with the same seed, a little gives the same song slightly changed. Set a seed for this.", "more", 0, 1, 0.05),
    _s("variation_seed", "variation-seed", 0, "Seed of the variation", "Another number gives another variation.", "more", 0, 4294967295, 1),
    _s("fade_in", "fade-in", 0.0, "Fade in, seconds", "The song starts quietly and grows to full volume in this time.", "more", 0, 60, 0.5),
    _s("fade_out", "fade-out", 0.0, "Fade out, seconds", "The song dies away over its last seconds.", "more", 0, 60, 0.5),
    _s("planner_details", "planner-details", True, "The planner chooses what I leave open", "Off: it only sketches the melody. Your description, tempo and key stay as you wrote them.", needs="planner"),
    _s("planner_language", "planner-language", True, "The planner may choose the language", "Off: the language stays open unless you set one.", needs="planner"),
    _s("planner_avoid", "planner-avoid", "NO USER INPUT", "Planner: keep away from", "What the sketch is steered away from. The usual text means: from a song without any description.", needs="planner"),
    _s("planner_top_p", "planner-top-p", 0.9, "Planner: top-p", "It chooses only among the most likely notes that together make up this share.", "expert", 0.01, 1, 0.01, needs="planner"),
    _s("planner_top_k", "planner-top-k", 0, "Planner: top-k", "And among at most so many. 0: no limit.", "expert", 0, 64000, 1, needs="planner"),
    _s("steps", "steps", 0, "Steps", "How many steps make the music. 0: the usual number, 8 fast and 50 in full quality. The fast model takes up to 20, the full one up to 200.", "expert", 0, 200, 1),
    _s("shift", "shift", 3.0, "Shift", "Higher spends more of the steps on the song's structure, lower more on its details. The fast model is made for 1, 2 and 3.", "expert", 1, 5, 0.1),
    _s("sampler", "sampler", "euler", "Way of the steps", "Heun looks ahead at each step and takes nearly twice as long. SDE takes new noise at each step.", of=[["euler", "Euler (usual)"], ["heun", "Heun"], ["sde", "SDE"]]),
    _s("guidance_scale", "guidance", 7.0, "Guidance", "How strongly full quality is pushed towards the description.", "expert", 1, 15, 0.5, needs="full"),
    _s("guidance_mode", "guidance-kind", "apg", "Kind of guidance", "ADG turns by an angle instead of adding.", of=[["apg", "APG (usual)"], ["adg", "ADG"]], needs="full"),
    _s("guidance_start", "guidance-from", 0.0, "Guidance ends at noise", "The steps go from noise 1 down to 0. Below this amount there is no guidance.", "expert", 0, 1, 0.05, needs="full"),
    _s("guidance_end", "guidance-to", 1.0, "Guidance begins at noise", "Above this amount there is no guidance.", "expert", 0, 1, 0.05, needs="full"),
    _s("correction", "correction", "auto", "Fuller sound (DCW)", "A small correction after each step. Usual: on for fast songs, off in full quality.", of=[["auto", "Usual"], ["on", "On"], ["off", "Off"]]),
    _s("velocity_clamp", "clamp", 0.0, "Limit of a step", "No step may be longer than this share of what is there. 0: no limit; try 2.", "expert", 0, 10, 0.1),
    _s("velocity_smoothing", "smoothing", 0.0, "Smoothing of the steps", "This share of the last step goes into the next. 0: none; try 0.1.", "expert", 0, 0.9, 0.05),
    _s("latent_scale", "latent-scale", 1.0, "Scale before sound", "Every number of the finished music is multiplied by this before it becomes sound.", "expert", 0.1, 3, 0.01),
    _s("latent_shift", "latent-shift", 0.0, "Shift before sound", "And this is added.", "expert", -1, 1, 0.01),
    _s("timesteps", "times", "", "Own steps", "The noise left before each step, from 1 down, like 1, 0.9, 0.7, 0.4. Takes the place of steps and shift."),
]


def settings(b):
    """The finer settings of a request that are not the usual ones, by name."""
    out = {}
    for s in SETTINGS:
        k, v, usual = s["name"], b.get(s["name"]), s["usual"]
        if v is None: continue
        if "of" in s:
            if v not in (o := [x[0] for x in s["of"]]): raise BadRequest(f"{k} must be one of " + ", ".join(o))
        elif "step" in s: v = number(b, k, s["lo"], s["hi"], usual, 3); v = int(v) if isinstance(usual, int) else float(v)
        elif isinstance(usual, bool):
            if not isinstance(v, bool): raise BadRequest(f"{k} must be true or false")
        elif k == "timesteps":
            try: t = [float(x) for x in (v if isinstance(v, list) else str(v).split(",") if str(v).strip() else [])]
            except (TypeError, ValueError): raise BadRequest("timesteps must be numbers from 1 down to 0") from None
            if len(t) > 201 or any(not 0 <= x <= 1 for x in t) or any(a <= b for a, b in zip(t, t[1:])): raise BadRequest("timesteps must be numbers from 1 down to 0, each smaller than the last")
            v = ",".join(f"{x:.6g}" for x in t)
        elif not isinstance(v, str) or len(v) > 4000: raise BadRequest(f"{k} must be a text of up to 4,000 characters")
        if v != usual: out[k] = v
    return out


def number(b, key, lo, hi, default=0, digits=None):
    v = b.get(key)
    if v is None: return default
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or not lo <= v <= hi: raise BadRequest(f"{key} must be a number from {lo} to {hi}")
    return round(v, digits)


# What to make from a recording: name in the API -> name in the engine, whether it needs the full model, and how the page calls it.
TASKS = {
    "cover": {"engine": "cover", "full": False, "label": "Cover: the same song in another style", "help": "Keeps the melody and the course of the recording. Describe the new style."},
    "repaint": {"engine": "repaint", "full": False, "label": "Make a part anew, or the song longer", "help": "Only the seconds from start to end are made again, the rest stays exactly as it is. An end behind the recording's end, or a start below 0, makes the song longer."},
    "reword": {"engine": "reword", "full": True, "label": "Same recording, other words", "help": "Changes the recording as far as the new description and lyrics differ from the old ones."},
    "extract": {"engine": "extract", "full": True, "label": "Take one instrument out", "help": "Gives you only this instrument, or only the voice."},
    "add": {"engine": "lego", "full": True, "label": "Add an instrument", "help": "Plays a new instrument to the recording."},
    "complete": {"engine": "complete", "full": True, "label": "Add the band", "help": "For a recording of one voice or instrument: plays the rest to it."},
}
TRACKS = {"vocals": "Voice", "backing_vocals": "Backing voices", "drums": "Drums", "bass": "Bass", "guitar": "Guitar", "keyboard": "Keyboard", "strings": "Strings", "synth": "Synthesizer", "percussion": "Percussion", "brass": "Brass", "woodwinds": "Woodwinds", "fx": "Effects"}


def recording(v, key, songs=None):
    """A recording in a request, as a WAV file: the id of a song made here, or the file itself in base64, any format if songs.convert can read it. songs(id) gives a song made here or None."""
    if not isinstance(v, str) or not v: raise BadRequest(f"{key} must be a sound file in base64, or the id of a song made here")
    if re.fullmatch(r"song-[0-9a-f]{24}", v):
        if songs is None or not (s := songs(v)): raise BadRequest(f"the song in {key} is no longer on the server: send the file")
        return s
    try: data = base64.b64decode(re.sub(r"^data:[^,]*,", "", v[:200]) + v[200:], validate=True)
    except (binascii.Error, ValueError): raise BadRequest(f"{key} is not valid base64") from None
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE" and data[12:16] == b"fmt " and data[20:22] in (b"\1\0", b"\3\0", b"\xfe\xff"): return data
    if songs is None or not (w := songs.convert(data)): raise BadRequest(f"{key} is not a sound file that this server can read: send a WAV file")
    return w


def rework(b, quality, songs):
    """What a request says about a recording: {} for a song from words alone."""
    task, out = b.get("task") or "write", {}
    if task != "write" and task not in TASKS: raise BadRequest("task must be write, " + ", ".join(TASKS))
    if b.get("sound_like") is not None: out["voice"] = recording(b["sound_like"], "sound_like", songs)
    if task == "write": return out
    if TASKS[task]["full"] and quality != "full": raise BadRequest(f"task {task} needs the full music model" + ("" if b.get("quality") == "fast" else ": set it up, and send \"quality\": \"full\""))
    out |= {"task": TASKS[task]["engine"], "source": recording(b.get("source"), "source", songs)}
    if task in ("extract", "add", "complete"):
        t = b.get("tracks") or []; t = [t] if isinstance(t, str) else t
        if not isinstance(t, list) or any(x not in TRACKS for x in t): raise BadRequest("tracks must be some of " + ", ".join(TRACKS))
        if task != "complete" and len(t) != 1: raise BadRequest(f"task {task} needs one of these in tracks: " + ", ".join(TRACKS))
        if t: out["tracks"] = ",".join(t)
    if task == "add" and b.get("mix") is not False: out["mix"] = 1
    if task in ("extract", "add", "complete"): out["tries"] = number(b, "tries", 1, 10, 4)
    if task == "cover":
        if (n := number(b, "closeness", 0, 1, 0, 3)): out["close"] = n
        if b.get("cover_from", "sketch") not in ("sketch", "sound"): raise BadRequest("cover_from must be sketch or sound")
        if b.get("cover_from") == "sound": out["cover-codes"] = 0
    if task == "repaint":
        out["from"] = number(b, "start", -600, 600, 0, 3)
        if b.get("end") is not None: out["to"] = number(b, "end", 0, 1200, 0, 3)
        out["fresh"] = number(b, "strength", 0, 1, 0.5, 3)
    if task == "reword":
        for k, o in (("source_prompt", "old-caption"), ("source_lyrics", "old-lyrics")):
            if (v := b.get(k)):
                if not isinstance(v, str) or len(v) > 8000: raise BadRequest(f"{k} must be a text of up to 8,000 characters")
                out[o] = v
        if "old-caption" not in out and "old-lyrics" not in out: raise BadRequest("source_prompt or source_lyrics must say what the recording is now")
        out["edit-from"], out["edit-to"], out["edit-draws"] = number(b, "edit_start", 0, 1, 0, 3), number(b, "edit_end", 0, 1, 1, 3), number(b, "edit_draws", 1, 8, 1)
        if out["edit-from"] >= out["edit-to"]: raise BadRequest("edit_end must be larger than edit_start")
    return out


def describe(b, planner, songs=None):
    """A request to listen to a recording."""
    if not planner: raise BadRequest("the song planner is not set up on this server, and it is the part that listens")
    return {"hear": recording(b.get("source"), "source", songs), "heat": number(b, "temperature", 0.1, 2, 0.3, 2), "seed": number(b, "seed", 0, (1 << 32) - 1, random.randrange(1 << 32))}


def request(b, planner, qualities=("fast",), songs=None):
    """Checks a request. What it leaves out is chosen by the song planner, if there is one and it is wanted. planner: whether there is one. qualities: "fast" (the turbo model), "full" (the base model) or both; the first is meant if none is named."""
    text, lyrics, plan, more, clean = b.get("prompt"), b.get("lyrics") or "", b.get("planner"), b.get("enhance"), b.get("remove_clicks")
    if text is None and b.get("task") in ("repaint", "extract", "add", "complete"): text = ""
    if not isinstance(text, str) or (not text.strip() and b.get("task") not in ("repaint", "extract", "add", "complete")) or len(text) > 4000: raise BadRequest("prompt must describe the music, in up to 4,000 characters")
    if not isinstance(lyrics, str) or len(lyrics) > 8000: raise BadRequest("lyrics must be a text of up to 8,000 characters")
    for k, v in (("planner", plan), ("enhance", more), ("remove_clicks", clean)):
        if v not in (None, True, False): raise BadRequest(f"{k} must be true or false")
    if (quality := b.get("quality") or ("full" if "full" in qualities and TASKS.get(str(b.get("task")), {}).get("full") else qualities[0])) not in ("fast", "full"): raise BadRequest("quality must be fast or full")
    if quality not in qualities: raise BadRequest(f"only quality {qualities[0]} is set up on this server")
    if plan and not planner: raise BadRequest("the song planner is not set up on this server")
    key = b.get("key") or ""
    m = re.fullmatch(r"\s*([A-Ga-g])\s*([#b♯♭]?)\s*(major|minor)\s*", key, re.I) if isinstance(key, str) else None
    if key and not m: raise BadRequest("key must be like C major or F# minor")
    language = b.get("language") or ""
    if language and language not in LANGUAGES: raise BadRequest("language must be one of " + ", ".join(sorted(LANGUAGES)))
    beats, tune, work = b.get("time_signature"), settings(b), rework(b, quality, songs)
    if quality == "fast" and tune.get("steps", 0) > 20: raise BadRequest("the fast model takes up to 20 steps")
    if beats is not None and str(beats).split("/")[0] not in map(str, BEATS): raise BadRequest("time_signature can be 2, 3, 4 or 6 beats to the bar")
    return {"prompt": text.strip(), "lyrics": lyrics.strip(), "seconds": number(b, "duration", *SECONDS), "bpm": number(b, "bpm", *BPM), "beats": int(str(beats).split("/")[0]) if beats is not None else 0,
            "key": m[1].upper() + m[2].replace("♯", "#").replace("♭", "b").replace("B", "b") + " " + m[3].lower() if m else "", "language": language, "seed": number(b, "seed", 0, (1 << 32) - 1, random.randrange(1 << 32)),
            "planner": (planner if plan is None else plan) and "task" not in work, "enhance": more is not False, "full": quality == "full", "clean": clean is not False, "tune": tune, "work": work}


def line(i, r):
    """The request as music.exe reads it."""
    put = lambda k, v: b"set %s %d\n" % (k.encode(), len(v)) + v
    if "hear" in r: return put("source", r["hear"]) + put("planner-freedom", b"%g" % r["heat"]) + b"hear %d %d\n" % (i, r["seed"])
    t = [r[k].encode("utf8", "replace") for k in ("prompt", "lyrics", "key", "language")]
    sets = b""
    for s in SETTINGS:
        if s["name"] not in r["tune"] or (v := r["tune"][s["name"]]) in ("auto", ""): continue
        v = (str(int(v)) if isinstance(v, bool) else {"on": "1", "off": "0"}.get(v, v) if isinstance(v, str) else f"{v:.10g}").encode("utf8", "replace"); sets += put(s["option"], v)
    for k, v in r["work"].items(): sets += put(k, v if isinstance(v, bytes) else (v if isinstance(v, str) else f"{v:.10g}").encode("utf8", "replace"))
    return sets + b"make %d %d %d %d 3 %d %d %d %d %d %d %d %d\n" % (i, r["seconds"], r["bpm"], r["beats"], r["seed"], r["planner"], r["enhance"], r["full"] + 4 * (not r["clean"]), *map(len, t)) + b"".join(t)


def wav(pcm, rate=RATE):
    """16-bit samples, left and right in turn, as a WAV file."""
    return b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 2, rate, rate * 4, 4, 16) + b"data" + struct.pack("<I", len(pcm)) + pcm
