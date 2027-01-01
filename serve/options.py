"""The settings of a model that can be changed on the page's Model tab: what there is, which values are allowed, and the file that keeps the changes.
The model list (models.json) or the command line holds the suggested values and is never written. Paths can only be seen: whoever may use the page over
the network must not be able to choose which files are opened or which program is started."""
import argparse, json, os, pathlib, re, struct, threading
import anima_files, image_files, music_files, rotquant, solid_files, video_files, speech_files

LAB = "Experimental"
PRUNES = ("qwen35moe", "qwen3next", "qwen4exp")  # those whose engine can leave experts out
LIGHT = {"inkling2_loop": 25}  # those that can only prune, and at most this many percent
SOLO = ("nemochonk", "bailing_hybrid", "hy_v4_flash")  # those that can only leave out the least used of the whole model
THIN = ("prune", "autoprune", "thin_by", "thin_spread", "thin_keep", "thin_layers", "merge", "thin_order")  # which experts are left out
LIVE = {**{k: "thin" for k in THIN[:6]}, "draft_most": "guide", "draft_sure": "guide"}  # these reach a running engine at once; those of THIN only while nothing is merged


def layers(text):
    """Own amounts for some layers, such as "0-9=0/0, 12=50/25" (prune/merge), as the engine wants them. "" if there are none."""
    out = []
    for x in str(text or "").replace(" ", "").split(","):
        if not x: continue
        m = re.fullmatch(r"(\d{1,3})(?:-(\d{1,3}))?=(\d{1,3})(?:/(\d{1,3}))?", x)
        if not m: raise ValueError(f"cannot read {x[:40]}: write layers and percentages like 0-9=0/0, 12=50/25 (prune/merge)")
        a, b, p, q = int(m[1]), int(m[2] or m[1]), int(m[3]), int(m[4] or 0)
        if b < a or p > 100 or q > 100: raise ValueError(f"{x} is not a range of layers with percentages up to 100")
        out.append(f"{a}-{b}={p}/{q}")
    return ",".join(out)


def merges(a): return bool(a.merge) or any(not x.endswith("/0") for x in layers(a.thin_layers).split(",") if x)


def thin(a):
    """What the engine is told: see Thin in src/serve.hpp."""
    return f"{-1 if a.autoprune else a.prune} {a.merge} {int(a.thin_order == 'merge')} {int(a.thin_by == 'recent')} {int(a.thin_spread == 'layer')} {a.thin_keep} {layers(a.thin_layers) or '-'}"
KV = {"int8": "int8 (most exact)", "int8/int4": "int8/int4", "int4": "int4 (half the size)", "tq4": "tq4 (TurboQuant, half the size)", "tq4/tq3": "tq4/tq3", "tq3": "tq3", "tq4/tq2": "tq4/tq2", "tq3/tq2": "tq3/tq2", "tq2": "tq2 (smallest, least exact)"}
UNITS = {"arc": "Graphics card (Arc)", "xe": "Graphics unit in the processor (Iris Xe)", "auto": "Graphics card if there is room, otherwise the processor's graphics unit", "cpu": "Processor"}
BOTH = ("dory2", "qwen2", "qwen3", "lfm3")  # the kernels of these run on either. All others need the matrix units (XMX) of the card
CPU = ("qwen2", "qwen3")  # and these on the processor itself
ROWS16 = "16-bit floats (most exact)"
# These engines keep the whole cache in VRAM. For each: the formats it has, and what the page says about them. "int8" is their usual one, whatever it is.
FIXED = {
    "nemochonk": ({"int8": KV["int8"], "tq4": KV["tq4"], "tq3": KV["tq3"], "tq2": KV["tq2"]}, "Smaller formats fit more context into the same video memory (tq4 twice as much as int8, tq2 almost four times) and are less exact."),
    "inkling": ({"int8": KV["int8"], "tq4": KV["tq4"], "tq3": KV["tq3"], "tq2": KV["tq2"]}, "Smaller formats fit more context into the same video memory (tq4 almost twice as much as int8, tq2 more than three times) and are less exact. Layers that only see the last 1,024 tokens stay int8."),
    "muse-glimmer": ({"int8": KV["int8"], "tq4": KV["tq4"], "tq3": KV["tq3"], "tq2": KV["tq2"]}, "Smaller formats fit more context into the same video memory (tq4 almost twice as much as int8, tq2 almost four times) and are less exact. Layers that only see the last 2,048 tokens stay int8."),
    "hy_v4": ({"int8": ROWS16, "tq4": "tq4 (about a third of the size)", "tq3": "tq3", "tq2": "tq2 (smallest, least exact)"}, "Smaller formats fit more context into video memory and are less exact. Layers that only see the last 512 tokens stay as they are."),
    "bailing": ({"int8": ROWS16, "tq4": "tq4 (less than a third of the size)", "tq3": "tq3", "tq2": "tq2 (smallest, least exact)"}, "Smaller formats fit more context into the same video memory (tq4 about three times as much, tq2 more than five times) and are less exact."),
    "dory2": ({"int8": KV["int8"], "tq4": KV["tq4"], "tq3": KV["tq3"], "tq2": KV["tq2"]}, "Smaller formats take less memory (tq4 less than half of int8, tq2 a quarter) and are less exact. With more loops the model keeps more, so they save more there."),
    "deepseek4": ({"int8": KV["int8"], "tq4": KV["tq4"], "tq3": KV["tq3"], "tq2": KV["tq2"]}, "For the compressed rows of older text; the latest 2,048 tokens are always int8. Smaller formats leave more video memory to the experts, most of all with a long context. Below tq4 little more is gained."),
}
SMALL = ({"int8": KV["int8"], "tq4": KV["tq4"], "tq3": KV["tq3"], "tq2": KV["tq2"]}, "Smaller formats take less memory (tq4 less than half of int8, tq2 a quarter) and are less exact. On the processor itself the cache is always int8.")
ONE = ({"int8": KV["int8"]}, "")  # nothing to choose
ROT = "RotQuant is far smaller still (an eighth of int8 at 1 bit), so that very long contexts fit, but it reads and writes more slowly." + " Half a bit found as much as 1 bit in our tests, and is faster. A quarter bit is lossy: in our last tests it found every number in texts of 100,000 tokens, but an earlier version lost up to a fifth of them. The newest tokens always stay in int8. The first time, the server learns a table for this model, which takes one to four minutes."
ROT_INKLING = "RotQuant (rq1, rq075, rq05) is far smaller still, but it reads prompts more slowly. In our tests this model found everything at 1 bit and at three quarters of a bit, also in a text of 90,000 tokens. Half a bit is lossy here: a quarter of the numbers in that text got lost. A quarter bit is left out, because it forgot too much; the server's option --allow-tq2-all brings it back. The newest tokens always stay in int8. The first time, the server learns a table for this model, which takes some minutes."
TQ2_ALL = False  # --allow-tq2-all
WEAK = {("qwen2", "vibethinker"): ("tq3", "tq2")}  # architecture and part of the name: with these formats the model found less than 60% of the numbers hidden in a long text (results-tq-large-models-a770m.txt)


ROT_WEAK = {"inkling2_loop": ("rq025",)}  # found 5 of 20 numbers in a short text and none in a long one
ROT_ONLY = {"rq075": ("inkling2_loop",)}  # sizes that only these engines have
def rot(h): f = rotquant.family(h); return {k: v for k, v in rotquant.FORMATS.items() if f[0] in ROT_ONLY.get(k, (f[0],)) and (TQ2_ALL or k not in ROT_WEAK.get(f[0], ()))} if f else {}


def weak(arch, name): return () if TQ2_ALL else next((v for (a, n), v in WEAK.items() if arch == a and n in name.lower()), ())


def formats(arch, trained, name):
    """The cache formats of a model whose cache stays in one place, or None if the engine can also keep a part of it in system RAM. Small models get smaller ones if they can read more than 64K tokens."""
    if arch in ("qwen2", "qwen3", "lfm3"): f = SMALL if (trained or 0) > 65536 and "omni" not in name.lower() else ONE  # LFM3 Omni reads at most 32K, whatever its file says
    else: f = next((v for x, v in FIXED.items() if x in arch.lower()), None)
    if not f or not (out := [k for k in weak(arch, name) if k in f[0]]): return f
    return {k: v for k, v in f[0].items() if k not in out}, f[1].replace(", tq2 a quarter", "") + f" Left out: {' and '.join(out)}, because this model forgot too much with {'it' if len(out) == 1 else 'them'} in our tests. The server's option --allow-tq2-all brings {'it' if len(out) == 1 else 'them'} back."


def strata(f):
    """The same for a .strata file, whose header is JSON packed with Zstandard, which Python reads from version 3.14 on."""
    try: from compression import zstd
    except ImportError: return {}
    f.seek(0)
    b = f.read(4096)
    at = next((x for x in (16, 32) if [struct.unpack_from("<I", b, x + 64 * i + 48)[0] for i in range(5)] == [0, 1, 2, 3, 4]), None)  # the table of sections
    if at is None: return {}
    offset, size = struct.unpack_from("<QQ", b, at)
    if size > 1 << 28: return {}
    f.seek(offset)
    m = f.read(size)
    try: c = json.loads(zstd.decompress(m) if m[:4] == b"\x28\xb5\x2f\xfd" else m.rstrip(b"\0"))["config"]
    except (zstd.ZstdError, ValueError, TypeError): return {}
    c = c.get("text_config") or c
    arch = str(c.get("model_type", ""))
    return {"general.architecture": arch, arch + ".context_length": c.get("max_position_embeddings")}


def head(path):
    """What a GGUF file says about itself, without its long lists. {} if it cannot be read."""
    size = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    try:
        with open(path, "rb", buffering=1 << 20) as f:
            def get(c): return struct.unpack("<" + c, f.read(struct.calcsize("<" + c)))[0]
            def text(): return f.read(get("Q")).decode("utf8", "replace")
            def value(t):
                if t == 8: return text()
                if t != 9: return get(size[t])
                kind, n = get("I"), get("Q")
                if kind in (8, 9):
                    for _ in range(n): value(kind)
                else: f.seek(n * struct.calcsize(size[kind]), 1)
                return None
            magic = f.read(4)
            if magic == b"STRA": return strata(f)
            if magic != b"GGUF": return {}
            get("I"), get("Q")
            out = {}
            for _ in range(get("Q")):
                k = text()
                if (v := value(get("I"))) is not None: out[k] = v
            return out
    except (OSError, struct.error, KeyError, MemoryError, OverflowError): return {}


class Options:
    """One model's. base: the suggested settings, as main() read them. changes: what was set on the page, by the names below."""

    def __init__(self, base, store, name):
        self.base, self.store, self.name, self.about = base, store, name, None
        self.changes = {}
        for k, v in store.get(name).items():
            try: self.changes[k] = self.check(k, v)
            except ValueError: pass  # from another version, or edited by hand

    SEATS = {"qwen35moe": (1, 2, 3, 4), "qwen35": (1, 2, 3, 4, 6, 8)}  # how many conversations these engines can compute together. qwen35: only the 9B, whose kernels take eight rows

    def facts(self):
        """Read once, when someone looks: the files can be on a slow drive."""
        if self.about is None:
            h, d = head(self.base.model), head(self.base.mtp) if self.base.mtp else {}
            arch = str(h.get("general.architecture", ""))
            fixed = formats(arch, h.get(arch + ".context_length"), f"{h.get('general.name')} {self.name}"); packed = rot(h)
            if fixed and packed: fixed = (fixed[0] | packed, fixed[1] + " " + (ROT if "rq025" in packed else ROT_INKLING))
            self.about = {"arch": arch, "units": [k for k in UNITS if k != "cpu" or arch in CPU] if arch in BOTH else ["arc"], "trained": h.get(arch + ".context_length"), "seats": self.SEATS.get(arch, ()) if not self.base.guest and (arch != "qwen35" or h.get(arch + ".embedding_length") == 4096) else (), "spills": not self.base.guest and not fixed, "rot": packed, "fixed": fixed, "loops": int(h.get(arch + ".loop_conditioning.max_loops") or 0) if arch == "dory2" else 0, "steps": arch == "qwen4exp" or "dflash" in str(d.get("general.architecture", "")) or self.base.draft == 7}
        return self.about

    def fields(self):
        """In the order of the page. kind: number, choice or switch. empty: what no value means."""
        b, f, out = self.base, self.facts(), []
        def add(key, group, label, kind, help="", **more): out.append({"key": key, "live": key in LIVE and not (key in THIN and merged), "group": group, "label": label, "kind": kind, "help": help, "suggested": self.suggested(key), **more})
        own, merged = not b.guest, merges(self.args())
        if own: add("device", "Hardware", "Runs on", "choice", "On the card it is faster, and the other model there has to leave. On the processor's graphics unit it uses system RAM, and a large model can stay on the card." + (" The processor does so too, and leaves both graphics units free." if "cpu" in f["units"] else "") if len(f["units"]) > 1 else "This model needs the matrix units of the graphics card.", choices=[[k, UNITS[k]] for k in f["units"]])
        add("context", "Context", "Context length, in tokens", "number", min=256, max=1048576, step=1, whole=True)
        if f.get("seats"): add("seats", "Context", "Conversations answered at once", "choice", "For agents, or several people. Each gets the whole context length, all in video memory, so the contexts take that many times the room. All of them together write much faster, each one alone more slowly, and without drafting. With a RotQuant cache it stays at one.", choices=[[n, str(n)] for n in f["seats"]])
        if own and f["spills"]:
            add("kv", "Context", "Cache format", "choice", "Smaller formats fit more context into video memory and are less exact." + (" " + ROT if f.get("rot") else ""), choices=[[k, v] for k, v in (KV | f.get("rot", {})).items()])
            add("kv_in_vram", "Context", "Tokens of cache in video memory", "number", "The rest goes to system RAM, which is slower to read.", min=256, max=1048576, step=1, whole=True, empty="As many as fit")
        elif own and f["fixed"] and len(f["fixed"][0]) > 1: add("kv", "Context", "Cache format", "choice", f["fixed"][1], choices=[[k, v] for k, v in f["fixed"][0].items()])
        if own: add("batch", "Speed", "Tokens per step when reading", "choice", "2048 is best for most models. More only helps those with many experts in system RAM, and takes video memory from the rest.", choices=[[n, str(n)] for n in sorted({128, 256, 512, 1024, 2048, 3072, 4096, b.batch})])
        if b.mtp and own:
            add("use_drafter", "Speed", "Draft tokens ahead", "switch", "Guesses the next tokens and checks them together.")
            add("draft", "Speed", "Tokens per draft", "choice", choices=[[n, str(n)] for n in sorted({*((1, 3, 7, 15) if b.draft == 15 else (1, 3, 7) if f["steps"] else (1, 2, 3)), b.draft})])
        if b.loop: add("use_loop", "Abilities", "Loop adapter", "switch", "Runs the core layers again. Slower, and meant to answer better."); add("loop_passes", "Abilities", "Passes with the Loop adapter", "choice", choices=[[2, "2"], [3, "3"]])
        if f["loops"]: add("loop_passes", "Abilities", "Loops", "choice", "How often the model runs its middle layers for each token. More answers better and is slower; the maker advises 2, or 4 for hard work with tools.", choices=[[n, str(n)] for n in range(1, f["loops"] + 1)])
        if b.loop or f["loops"]: add("raise_loops", "Abilities", "More loops when a reply repeats itself", "switch", "The model is loaded again with one more loop in the middle of the reply, and goes on from where the repeats began. It goes back once the model has finished its answer.")
        if b.mmproj and own:
            add("use_vision", "Abilities", "See images", "switch", "Off: the encoder's video memory goes to the model.")
            add("image_tokens", "Abilities", "Most tokens for one image", "number", "1,024 is about one megapixel.", min=16, max=4096, step=1, whole=True)
        add("think", "Abilities", "Think, unless a request says otherwise", "switch", "The chat page has its own switch for this.")
        add("temp", "Abilities", "Temperature, unless a request sets it", "number", min=0, max=5, step="any", empty="The model's own")
        if own:
            add("vram_gib", "Memory", "Most video memory to use, in GiB", "number", min=1, max=1024, step="any", empty="All that is free")
            add("reserve_system_ram", "Memory", "System RAM to keep free, in GB", "number", "For this model only.", min=2, max=1024, step="any", empty="As on the monitor page")
            add("reserve_vram", "Memory", "Video memory to keep free, in MiB", "number", "For this model only. Less can help a model that only just does not fit. It made none of the tested ones faster, and other programs can then slow it down.", min=512, max=8192, step="any", empty="As on the monitor page")
            add("park_gib", "Memory", "System RAM for other conversations, in GiB", "number", "They wait there while another one runs.", min=0, max=1024, step="any")
            add("checkpoints", "Memory", "Points a conversation can go back to", "number", "Each takes some system RAM.", min=0, max=256, step=1, whole=True)
        if b.draft_model and own and not b.mtp and f["arch"] != "qwen3":
            add("use_small", LAB, "Universal drafter", "switch", f"{os.path.basename(str(b.draft_model))} writes a few tokens ahead and this model checks them together, so the text stays its own. It takes about 1 GiB of the same memory. Best for text that is easy to guess, such as code.")
            add("draft_most", LAB, "Most tokens it writes ahead", "number", "More pays only where nearly all guesses are right. 0 turns it off.", min=0, max=7, step=1, whole=True)
            add("draft_device", LAB, "The universal drafter runs on", "choice", "On the processor it leaves about 1 GiB more video memory to the model, and each guess takes twice as long.", choices=[["auto", "The same as the model"], ["cpu", "Processor"]])
            add("draft_sure", LAB, "How sure it must be, in percent", "number", "It stops guessing below this chance that all its guesses are right.", min=1, max=99, step=1, whole=True)
        if own and f["arch"] in SOLO:
            add("autoprune", LAB, "Autoprune", "switch", "Leaves out just enough experts, the least used first, that all the others fit into video memory and system RAM, so that hardly anything waits for the drive. The amount is worked out anew at every load, from the memory that is free then, and the log names it. With little free RAM that can be a lot, and the answers can suffer. While this is on, the slider below does nothing. Works at once.")
            add("prune", LAB, "Prune experts in system RAM", "slider", "Leaves out this share of the experts that did not fit into video memory, the least used first. With too little free RAM some experts stay on the drive: the log says how many percent leave those out, so that nothing waits for the drive. Works at once, and 0 brings all back.", min=0, max=100, step=1, whole=True)
        if own and f["arch"] in LIGHT:
            add("prune", LAB, "Prune experts", "slider", "Leaves out up to this share of all experts, the least used first, but never more than did not fit into video memory: with everything on the card it changes nothing. Meant for very long contexts, which push some experts into system RAM. This model uses its experts evenly, so more than 25% would harm it too much. Works at once, and 0 brings all back.", min=0, max=LIGHT[f["arch"]], step=1, whole=True)
        if own and f["arch"] in PRUNES:
            add("prune", LAB, "Prune experts in system RAM", "slider", "Leaves out this share of the experts that did not fit into video memory, the least used first. Faster, and the answers get worse: try how far your work allows it. The model file is not changed." + (" While experts are merged, a change needs a reload." if merged else " Works at once."), min=0, max=100, step=1, whole=True)
            add("merge", LAB, "Merge experts in system RAM", "slider", "Of the experts that pruning left there, this share hands its work to the most similar expert in video memory, as far as the two are alike. Their weights are not mixed. Needs a reload.", min=0, max=100, step=1, whole=True)
            add("thin_order", LAB, "Which comes first", "choice", "The second step takes its share of what the first one left.", choices=[["prune", "Prune, then merge"], ["merge", "Merge, then prune"]])
            add("thin_keep", LAB, "Most used experts that always stay", "slider", "Of all experts of the model. At least 25, so pruning and merging together never take more than 75% of them.", min=25, max=100, step=1, whole=True)
            add("thin_by", LAB, "Go by the use", "choice", "Use is counted only while nothing is left out. For one kind of work: load the model, work with all experts for a while, then choose \"Since the model was loaded\" and prune. Merging happens while the model loads, so it can only go by earlier sessions.", choices=[["all", "In all sessions so far"], ["recent", "Since the model was loaded"]])
            add("thin_spread", LAB, "Spread over the layers", "choice", choices=[["model", "The least used anywhere"], ["layer", "The same share of every layer"]])
            add("thin_layers", LAB, "Own amounts for some layers", "text", "Layers = prune/merge, in percent. The first layer is 0. The others follow the settings above.", empty="0-9=0/0, 12=50/25")
        add("load_timeout", "Memory", "Stop loading after, in minutes", "number", "0: no limit.", min=0, max=1440, step="any")
        return out

    SWITCH = {"use_drafter": "mtp", "use_loop": "loop", "use_vision": "mmproj"}  # turned off, the file is left out

    def suggested(self, key):
        if key in self.SWITCH: return bool(getattr(self.base, self.SWITCH[key]))
        if key == "think": return not self.base.no_think
        if key == "use_small": return bool(self.base.draft_model and self.base.small_on)
        if key == "device": return (self.base.device or "auto") if len(self.facts()["units"]) > 1 else "arc"
        v = getattr(self.base, key)
        return None if key in ("kv_in_vram", "vram_gib") and not v else v

    LIMITS = {"prune": (0, 100, True), "merge": (0, 100, True), "thin_keep": (25, 100, True), "draft_most": (0, 7, True), "draft_sure": (1, 99, True), "context": (256, 1 << 20, True), "kv_in_vram": (256, 1 << 20, True), "image_tokens": (16, 4096, True), "checkpoints": (0, 256, True), "temp": (0, 5, False), "vram_gib": (1, 1024, False), "reserve_system_ram": (2, 1024, False), "reserve_vram": (512, 8192, False), "park_gib": (0, 1024, False), "load_timeout": (0, 1440, False)}
    LISTS = {"thin_order": ("prune", "merge"), "thin_by": ("all", "recent"), "thin_spread": ("model", "layer"), "device": tuple(UNITS), "draft_device": ("auto", "cpu"), "kv": tuple(KV | rotquant.FORMATS), "batch": tuple(range(32, 8193, 32)), "draft": (1, 2, 3, 7, 15), "loop_passes": (1, 2, 3, 4), "seats": (1, 2, 3, 4, 6, 8)}

    def check(self, key, v):
        """The value to keep, or a ValueError that says what is wrong with it."""
        if key in self.SWITCH or key in ("think", "raise_loops", "use_small", "autoprune"):
            if not isinstance(v, bool): raise ValueError(f"{key} must be true or false")
        elif key == "thin_layers":
            if not isinstance(v, str) or len(v) > 1000: raise ValueError("thin_layers must be a text")
            v = layers(v).replace(",", ", ")
        elif key in self.LISTS:
            if isinstance(v, bool) or v not in self.LISTS[key]: raise ValueError(f"{key} cannot be {v}")
        elif key in self.LIMITS:
            lo, hi, whole = self.LIMITS[key]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi or (whole and v != int(v)): raise ValueError(f"{key} must be a {'whole ' if whole else ''}number from {lo} to {hi}")
            if whole: v = int(v)
        else: raise ValueError(f"there is no setting named {key}")
        return v

    def set(self, new):
        """new: settings to change; None goes back to the suggested value. All or none of them."""
        there, now = {f["key"]: f for f in self.fields()}, dict(self.changes)
        for k, v in new.items():
            if k not in there: raise ValueError(f"this model has no setting named {k}")
            now.pop(k, None)
            if v is not None and (v := self.check(k, v)) != self.suggested(k): now[k] = v
            if k == "prune" and v is not None and v > there[k]["max"]: raise ValueError(f"at most {there[k]['max']}% of this model's experts can be left out")
            if k == "kv" and v is not None and v not in [c[0] for c in there[k]["choices"]]: raise ValueError(f"this model's cache cannot be {v}")
            if k == "seats" and v is not None and v not in [c[0] for c in there[k]["choices"]]: raise ValueError(f"this model cannot answer {v} conversations at once")
            if k == "device" and v is not None and v not in [c[0] for c in there[k]["choices"]]: raise ValueError("this model does not run on the processor" if v == "cpu" else "this model only runs on the graphics card")
            if k == "loop_passes" and v is not None and v not in [c[0] for c in there[k]["choices"]]: raise ValueError(f"this model cannot run {v} loops")
        self.store.put(self.name, now)
        self.changes = now

    def loops(self):
        """For the choice on the chat page: how often the middle layers run now, and the counts this model can. None: it has no loop. A model with a Loop adapter runs them once without it. keeps: what was read stays in memory over a change, close to what reading it again would give."""
        if self.base.loop: v = self.values(); return {"now": v["loop_passes"] if v["use_loop"] else 1, "choices": [1, 2, 3], "keeps": False}
        most = 0 if self.base.guest else self.facts().get("loops", 0)
        return {"now": self.changes.get("loop_passes", self.base.loop_passes), "choices": list(range(1, most + 1)), "keeps": True} if most else None

    def with_loops(self, a, n):
        """The settings a, with n loops."""
        a = argparse.Namespace(**vars(a))
        a.loop, a.loop_passes = self.base.loop if n > 1 else None, n if n > 1 or not self.base.loop else a.loop_passes
        return a

    def set_loops(self, n):
        there = self.loops()
        if not there: raise ValueError("this model has no loop")
        if isinstance(n, bool) or n not in there["choices"]: raise ValueError(f"this model can run its loop {there['choices'][0]} to {there['choices'][-1]} times")
        self.set({"loop_passes": n} if not self.base.loop else {"use_loop": True, "loop_passes": n} if n > 1 else {"use_loop": False})

    def values(self): return {f["key"]: self.changes.get(f["key"], f["suggested"]) for f in self.fields()}

    def args(self):
        a = argparse.Namespace(**vars(self.base))
        for k, v in self.changes.items():
            if k in self.SWITCH: v or setattr(a, self.SWITCH[k], None)
            elif k == "think": a.no_think = not v
            elif k == "use_small": a.small_on = v
            else: setattr(a, k, v)
        a.igpu = a.device == "xe"
        if a.device == "cpu": a.kv = "int8"  # its engine has nothing else
        elif a.kv in rotquant.FORMATS and a.kv not in (r := self.facts().get("rot") or {}): a.kv = "rq1" if r else "int8"  # the next larger one
        elif (f := self.facts()["fixed"]) and a.kv in ("tq3", "tq2") and a.kv not in f[0]: a.kv = "tq3" if "tq3" in f[0] else "tq4" if "tq4" in f[0] else "int8"  # asked for in a start file, or chosen before it was left out
        if not a.small_on or a.mtp: a.draft_model = None
        return a

    def files(self):
        b = self.base
        return [[n, str(p)] for n, p in (("Model", b.model), ("Drafter", b.mtp), ("Universal drafter", None if b.mtp else b.draft_model), ("Loop adapter", b.loop), ("Vision encoder", b.mmproj), ("Chat template", b.template), ("Runs in", b.guest)) if p]


class PictureOptions(Options):
    """An image model's: where its files are, and what it runs on. Everything else comes with each request. Its files can be missing, until someone names them on the page."""
    DEVICES = {"arc": UNITS["arc"], "xe": UNITS["xe"], "cpu": "Processor"}
    FILES, DEVICE, ARCH, WORKS = image_files, "image_device", "moss-image", "pictures"

    def __init__(self, base, store, name):
        super().__init__(base, store, name)
        keys = {k for k, _, _ in self.FILES.PARTS}
        self.places = {k: v for k, v in store.get(name + " files").items() if k in keys and isinstance(v, str) or k == self.DEVICE and v in self.DEVICES}

    def facts(self): return {"arch": self.ARCH, "trained": None, "spills": False, "fixed": None, "steps": False}

    def fields(self): return [{"key": "load_timeout", "group": "Memory", "label": "Stop loading after, in minutes", "kind": "number", "help": "0: no limit.", "suggested": self.suggested("load_timeout"), "min": 0, "max": 1440, "step": "any"}]

    def args(self):
        a = super().args()
        for k, v in self.places.items(): setattr(a, k, v)
        setattr(a, self.DEVICE, getattr(a, self.DEVICE) or "arc")
        a.igpu = getattr(a, self.DEVICE) == "xe"
        return a

    def parts(self):
        """For the page: every file or folder, and what is wrong with it."""
        a = self.args()
        value = lambda k: str(getattr(a, k) or "")
        return [{"key": k, "label": label, "needed": needed, "value": value(k), "own": k in self.places,
                 "wrong": self.FILES.wrong(k, value(k)) if value(k) else f"this is needed before {self.WORKS} can be made" if needed else None} for k, label, needed in self.FILES.PARTS]

    def complete(self): return not any(p["needed"] and p["wrong"] for p in self.parts())

    def enlarges(self):
        """Whether pictures can be made larger: SeedVR2's two files are there, and it runs on the graphics card."""
        a = self.args()
        return a.image_device == "arc" and all(getattr(a, k) and not image_files.wrong(k, str(getattr(a, k))) for k in image_files.LARGER)

    def deepens(self):
        """Whether depth maps can be made: with Depth Anything 3, on the graphics card."""
        a = self.args()
        return a.image_device == "arc" and bool(a.depth_model) and self.complete() and not image_files.wrong("depth_model", str(a.depth_model))

    def place(self, new):
        """new: paths to change; None or an empty one goes back to what the start file says. All or none of them."""
        labels, now = {k: label for k, label, _ in self.FILES.PARTS}, dict(self.places)
        for k, v in new.items():
            if k == self.DEVICE:
                if v not in self.DEVICES: raise ValueError("the device can be " + ", ".join(self.DEVICES))
            elif k not in labels: raise ValueError(f"there is no setting named {k}")
            elif v is not None and (not isinstance(v, str) or len(v) > 4096 or any(ord(c) < 32 for c in v)): raise ValueError(f"{labels[k]}: this is not a path")
            now.pop(k, None)
            v = v and v.strip().strip('"').strip()  # Windows copies paths in quotes
            if not v: continue
            if k != self.DEVICE and (why := self.FILES.wrong(k, v)): raise ValueError(f"{labels[k]}: {why}")
            if v != getattr(self.base, k): now[k] = v
        self.store.put(self.name + " files", now)
        self.places = now

    def files(self): return [[p["label"], p["value"]] for p in self.parts() if p["value"]]


class AnimaOptions(PictureOptions):
    """The same for Anima. It only runs on the graphics card, and uses the upscaler that is set for MOSS-Image."""
    DEVICES = {"arc": UNITS["arc"]}
    FILES, ARCH = anima_files, "anima"

    def enlarges(self): return False

    def deepens(self):
        """Whether depth maps can be made. That works without the rest of Anima, too."""
        f = self.args().depth_model
        return bool(f) and not anima_files.wrong("depth_model", str(f))


class MusicOptions(PictureOptions):
    """The same for a music model."""
    FILES, DEVICE, ARCH, WORKS = music_files, "music_device", "ace-step", "songs"


class SpeechOptions(PictureOptions):
    """The same for a speech model. Any one of its three folders is enough."""
    DEVICES = {k: v for k, v in PictureOptions.DEVICES.items() if k != "cpu"}
    FILES, DEVICE, ARCH, WORKS = speech_files, "speech_device", "qwen3-tts", "speech"

    def complete(self): return any(p["value"] for p in self.parts()) and not any(p["value"] and p["wrong"] for p in self.parts())


class SolidOptions(PictureOptions):
    """The same for a model that makes 3D models. It only runs on the graphics card."""
    DEVICES = {"arc": "Graphics card (Arc)"}
    FILES, DEVICE, ARCH, WORKS = solid_files, "solid_device", "pixal3d", "3D models"


class VideoOptions(PictureOptions):
    """The same for a model that makes videos. It only runs on the graphics card."""
    DEVICES = {"arc": "Graphics card (Arc)"}
    FILES, DEVICE, ARCH, WORKS = video_files, "video_device", "ltx-2.5", "videos"

    def fills(self):
        """Whether frames can be filled in. That works without the rest of LTX-2.5, too."""
        f = self.args().video_filler
        return bool(f) and not video_files.wrong("video_filler", str(f))


class Store:
    """The changes of all models, in one small file beside the saved conversations."""

    def __init__(self, path):
        self.path, self.lock = pathlib.Path(path), threading.Lock()
        try: self.all = json.loads(self.path.read_text("utf8"))
        except (OSError, ValueError): self.all = {}
        if not isinstance(self.all, dict): self.all = {}

    def get(self, name): return v if isinstance(v := self.all.get(name), dict) else {}

    def put(self, name, changes):
        with self.lock:
            new = {k: v for k, v in self.all.items() if k != name} | ({name: changes} if changes else {})
            self.path.parent.mkdir(parents=True, exist_ok=True)
            part = self.path.with_suffix(".part")
            part.write_text(json.dumps(new, indent=1), "utf8")
            os.replace(part, self.path)
            self.all = new
