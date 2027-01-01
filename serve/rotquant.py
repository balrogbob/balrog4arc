"""Learns RotQuant's rotation for a model from a conversation saved with an int8 cache (about 20,000 tokens of mixed text), and writes the table that the engine loads.

    python serve/rotquant.py CONVERSATION.ses [MORE.ses ...] OUT.rot [--test OTHER.ses]      (for the Qwen3.6 35B models; --family for others)

The server does all this by itself, once per model file, when a cache format of RotQuant is chosen for the first time: see prepare().

One code holds a token's keys of all attending layers, a second one its values. The rows are brought to length 1 (as RMS), their mean is taken off, and one rotation turns them so that
few numbers carry nearly all of the energy; the engine gives those the bits. The rotary part of the keys is mixed only within a frequency, by complex rotations: these commute with the
turning by position, so the engine can encode and read keys as they stand in the cache. The idea of one code for all layers is from arXiv 2612.40502; ours needs no training. A similar, earlier project is NVIDIA's KVTC (arXiv 2511.01815), for stored caches.

File: "RQT1", int32 layers, kv heads, head size, rotary numbers, then for keys and values: int32 n; float32 deviation[n], mean[layers * heads * size]; float16 turn[layers * heads * size][n]."""
import argparse, hashlib, os, pathlib, subprocess, sys, numpy as np

STEP = np.array([0, 1.596, .9957, .586, .3352, .1881, .1041, .0569, .0308])  # the best step for a normal distribution at 0-8 bits, in deviations
KEEP = 3840  # numbers kept, of all layers together, before the layers are joined


def widths(lam, bits):
    """Whole bits for each component, bits in all: every bit goes where it lowers the error most."""
    lo, hi = -60.0, 20.0; f = lambda D: np.clip(np.rint(.5 * (np.log2(np.maximum(lam, 1e-30)) - D)), 0, 8).astype(int)
    for _ in range(60):
        D = (lo + hi) / 2
        if f(D).sum() > bits: lo = D
        else: hi = D
    return f(hi)


def rows(path, family):
    """The keys (turned by position) and values of a saved conversation's attending layers, as float32 [tokens, heads * dim]. Of Inkling: of the visits to the layers without a window."""
    return inkling(path) if family[0] == "inkling2_loop" else qwen(path, *family)


def wrong(): raise SystemExit("not a conversation of this model with an int8 cache")


def qwen(path, arch, layers, heads, dim=256, every=4):
    width, window = SHAPES[arch, layers, heads]["pass"]; size = os.path.getsize(path); row = heads * dim + heads * 8; at = 96 + 4 * window + window * width * 4; n = layers // every; K, V = [], []
    with open(path, "rb") as f:
        f.seek(48); pos = int(np.frombuffer(f.read(4), "<i4")[0]); tail = 8 + 32 * 4 * width * 4 + n * (16 * 192 * 4 + pos // 4 * 256) if arch == "qwen4exp" else 0  # sparse attention: the keys of its blocks, and the n-grams
        state, rest = divmod(size - at - n * pos * 2 * row - tail, layers - n)  # what a recurrent layer remembers
        if pos < 1 or state <= 0 or rest: wrong()
        f.seek(at)
        for l in range(layers):
            if (l + 1) % every: f.seek(state, 1); continue
            for B in (K, V):
                d = np.frombuffer(f.read(pos * heads * dim), "i1").reshape(pos, heads, 4, dim // 4); s = np.frombuffer(f.read(pos * heads * 8), "<f2").reshape(pos, heads, 4, 1).astype("f4"); B.append((d * s).reshape(pos, -1))
    return K, V


def inkling(path):
    """24 layers, of which 6 to 17 run three times: 48 visits, and every 6th sees all tokens. Keys lie as [8 tokens][head][32][token][4], values as [16 tokens][head][128][token]."""
    size = os.path.getsize(path); past = 3 * 6656 * 4; K, V = [], []
    with open(path, "rb") as f:
        if f.read(8) != b"B4AINK1 ": wrong()
        f.seek(32); pos = int(np.frombuffer(f.read(4), "<i4")[0]); n = (pos + 15) // 16 * 16; at = f.seek(32 + 12 + 8)
        if size != at + 48 * past + 40 * 1040 * 2080 + 8 * n * 2080: wrong()
        for v in range(48):
            f.seek(past, 1)
            if (v + 1) % 6: f.seek(1040 * 2080, 1); continue
            k = np.frombuffer(f.read(n * 1024), "i1").reshape(n // 8, 8, 32, 8, 4).transpose(0, 3, 1, 2, 4).reshape(n, 8, 128); x = np.frombuffer(f.read(n * 1024), "i1").reshape(n // 16, 8, 128, 16).transpose(0, 3, 1, 2).reshape(n, 8, 128)
            for B, d in ((K, k), (V, x)): B.append((d * np.frombuffer(f.read(n * 16), "<f2").reshape(n, 8, 1).astype("f4")).reshape(n, -1)[:pos])
    return K, V


def unit(x): return x / np.maximum(np.sqrt((x ** 2).mean(1, keepdims=True)), 1e-9)


def basis(a):
    w, U = np.linalg.eigh(a.conj().T @ a / len(a)); return U[:, ::-1], np.maximum(w[::-1], 0).astype("f8")


def free(Y, at, total):
    """One rotation per layer, then one over the strongest parts of all. at[l]: where layer l's numbers stand among all."""
    one = [basis(y)[0][:, :KEEP // len(Y)] for y in Y]; k = one[0].shape[1]; U, lam = basis(np.concatenate([y @ o for y, o in zip(Y, one)], 1)); P = np.zeros((total, len(lam)), "f4")
    for l, o in enumerate(one): P[at[l]] = o @ U[l * k:(l + 1) * k]
    return P, lam


def learn(X, heads, dim, rot):
    L, n = len(X), heads * dim; Y = [unit(x) for x in X]; mean = np.stack([y.mean(0) for y in Y]).reshape(L, heads, dim); mean[..., :rot] = 0; Y = [y - m.reshape(-1) for y, m in zip(Y, mean)]; R = rot // 2; parts, lam = [], []
    if R:
        Z = np.stack([y.reshape(-1, heads, dim) for y in Y], 1).reshape(-1, L * heads, dim)
        for i in range(R):  # c = re + i im; its code z = c U; and back with the same real matrix
            U, w = basis((Z[..., i] + 1j * Z[..., R + i]).astype("c8")); P = np.zeros((L * heads, dim, 2 * L * heads), "f4"); P[:, i] = np.concatenate([U.real, U.imag], 1); P[:, R + i] = np.concatenate([-U.imag, U.real], 1); parts.append(P.reshape(L * n, -1)); lam.append(np.concatenate([w, w]) / 2)
    mine = np.array([h * dim + d for h in range(heads) for d in range(rot, dim)]); P, w = free([y[:, mine] for y in Y], [l * n + mine for l in range(L)], L * n); parts.append(P); lam.append(w)
    P, lam = np.concatenate(parts, 1), np.concatenate(lam); on = widths(lam, L * n) > 0; return P[:, on], np.sqrt(lam[on]), mean.reshape(-1)  # what gets no bit even at 1 bit a number is of no use


def error(X, P, dev, mean, bits):
    """What is lost: the share of the energy, over all layers."""
    n = X[0].shape[1]; Y = np.concatenate([unit(x) for x in X], 1); w = widths(dev ** 2, bits * Y.shape[1]); on = w > 0; s = STEP[w[on]] * dev[on]; h = 2.0 ** (w[on] - 1); z = (Y - mean) @ P[:, on]
    e = ((np.clip(np.floor(z / s), -h, h - 1) + .5) * s).astype("f4") @ P[:, on].T + mean - Y; return float(np.mean([(e[:, l * n:(l + 1) * n] ** 2).sum() / (Y[:, l * n:(l + 1) * n] ** 2).sum() for l in range(len(X))]))


# What a model says of itself (architecture, layers, key heads): group: how many attending layers share a code. Shorter codes are faster, as each layer reads a whole one. pass: the model's width and tokens a pass, for reading its conversations
SHAPES = {("qwen35moe", 40, 2): {"group": 10, "pass": (2048, 4)}, ("qwen35", 64, 4): {"group": 4, "pass": (5120, 8)}, ("qwen3next", 48, 2): {"group": 6, "pass": (2048, 4)}, ("qwen4exp", 48, 2): {"group": 6, "pass": (2560, 8)},
          ("inkling2_loop", 24, None): {"group": 4, "order": [0, 1, 3, 5, 2, 4, 6, 7], "heads": 4, "rot": 0}}  # order: a layer's three passes share a code. Two of its key heads of 128 make one of 256


def joined(got):
    """Several conversations as one, each without its first tokens: those are unlike all others."""
    return got[0] if len(got) == 1 else [[np.concatenate([g[k][l][4 * (i > 0):] for i, g in enumerate(got)]) for l in range(len(got[0][k]))] for k in (0, 1)]


def write(conversations, out, test=None, family=("qwen35moe", 40, 2), dim=256):
    s = SHAPES[family]; heads, rot = s.get("heads", family[2]), s.get("rot", 64); get = lambda p: [[x[l] for l in s.get("order", range(len(x)))] for x in rows(p, family)]; K, V = joined([get(c) for c in conversations]); test = get(test) if test else None; print(f"{len(K[0])} tokens, {len(K)} attending layers", flush=True); part = pathlib.Path(str(out) + ".part")
    with open(part, "wb") as f:
      for a in range(0, len(K), s["group"]):
        some = slice(a, a + s["group"]); f.write(b"RQT1" + np.array([len(K[some]), heads, dim, rot], "<i4").tobytes())
        for name, X, r in (("keys", K[some], rot), ("values", V[some], 0)):
            P, dev, mean = learn([x[4:] for x in X], heads, dim, r); f.write(np.array([len(dev)], "<i4").tobytes() + dev.astype("<f4").tobytes() + mean.astype("<f4").tobytes() + P.astype("<f2").tobytes()); print(f"{name}: {len(dev)} components", flush=True)
            if test: print("  lost on another text: " + ", ".join(f"{b} bit {error([x[4:2052] for x in test[name == 'values'][some]], P, dev, mean, b):.4f}" for b in (1, .5, .25)), flush=True)
    os.replace(part, out); print(f"{os.path.getsize(out) / 1e6:.1f} MB", flush=True)


# ---- For the server
ROOT = pathlib.Path(__file__).resolve().parent.parent
FORMATS = {"rq1": "rq1 (RotQuant, 1 bit)", "rq075": "rq075 (RotQuant, three quarters of a bit)", "rq05": "rq05 (RotQuant, half a bit)", "rq025": "rq025 (RotQuant, a quarter bit)"}
FAMILIES = set(SHAPES)  # the models whose engine has it. Loop4 (68 layers) not yet


def family(h):
    """(architecture, layers without the drafting ones, key heads) of what a GGUF file says about itself, or None if its engine has no RotQuant."""
    a = str(h.get("general.architecture", "")); f = (a, int(h.get(a + ".block_count") or 0) - int(h.get(a + ".nextn_predict_layers") or 0), h.get(a + ".attention.head_count_kv")); return f if f in FAMILIES else None


def table(model):
    """Where the table of this model file is kept, whether it exists or not."""
    p = pathlib.Path(model); return ROOT / "learned" / f"{p.stem[:60]}-{hashlib.sha256(f'{p.name} {p.stat().st_size}'.encode()).hexdigest()[:10]}.rot"


def sample():
    """A text to learn from: news, stories, tables, letters and more in a dozen languages (written by Qwen3.6 for this purpose), then our own documentation and program code. Variety helps more than length. Every copy of the program has these files."""
    get = lambda p, a=0, b=None: (ROOT / p).read_text("utf8", "replace")[a:b]; return "\n\n".join((get("serve/rotquant_sample.txt"), get("docs/MODULE_GUIDE.md", 0, 30000), get("serve/web/app.js", 20000, 42000)))


def prepare(engine, model, env, say, started):
    """Learns the table of a model: the engine reads the sample with an int8 cache and saves its context, and a second program works out the rotation. started(process): so that it can be stopped."""
    import options; f = family(options.head(model))
    if not f: raise RuntimeError("this model cannot use RotQuant yet")
    out = table(model); out.parent.mkdir(exist_ok=True); text, ses = out.with_suffix(".txt"), out.with_suffix(".ses"); quiet = {"stdin": subprocess.DEVNULL, "stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "env": env, "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    def run(what, c, **more):
        say(what); p = subprocess.Popen(c, **quiet | {"env": {**env, **more}}); started(p); last = ""
        for raw in p.stdout: last = raw.decode("utf8", "replace").strip() or last
        if p.wait(): raise RuntimeError(f"{what} failed: {last[:300]}")
    try:
        text.write_text(sample(), "utf8"); run("RotQuant: learning this model's table, once (one to four minutes). Reading a sample", [engine, model, "--file", str(text), "-c", "49152", "--kv", "int8", "-n", "1", "--save-session", str(ses)])
        run("RotQuant: working out the rotation", [sys.executable, "-X", "utf8", str(pathlib.Path(__file__).resolve()), str(ses), str(out), "--family", "/".join(str(x or "") for x in f)], OPENBLAS_NUM_THREADS=str(min(8, max(1, (os.cpu_count() or 8) // 2))))  # with a thread for every core they mostly wait for each other: 20 took over three times as long as 8
    finally:
        for f in (text, ses): f.unlink(missing_ok=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("conversation", nargs="+"); p.add_argument("out"); p.add_argument("--test", help="another conversation, to see how much is lost there"); p.add_argument("--family", default="qwen35moe/40/2", help="architecture/layers/key heads, as the model file has them: " + ", ".join("/".join(str(x or "") for x in f) for f in SHAPES)); a = p.parse_args(); f = a.family.split("/"); write(a.conversation, a.out, a.test, (f[0], int(f[1]), int(f[2]) if f[2] else None))
