"""The steps from noise to music, checked against ACE-Step's formulas with a made-up model. Needs PyTorch, bin/test_walk.exe and the folder of ACE-Step's repository.
python tests/walk_reference.py PATH/TO/ACE-Step-1.5"""
import importlib.util, math, pathlib, subprocess, sys, tempfile, torch
root = pathlib.Path(sys.argv[1])
def module(p): s = importlib.util.spec_from_file_location(p.stem, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
apg = module(root / "acestep/models/common/apg_guidance.py"); inject = module(root / "acestep/core/generation/handler/repaint_step_injection.py")
ROWS, CH = 41, 64; k = torch.arange(ROWS * CH, dtype=torch.float64); made = lambda f: (1.4 * torch.sin(f * k + 0.3 * f)).float().view(1, ROWS, CH); col = (torch.arange(CH, dtype=torch.float64) * 0.05).view(1, 1, CH)
def model(x, t, sketch, plain): return ((0.6 if plain else 1.0) * torch.sin(2.0 * x.double() + t + col) + (0.2 if sketch else 0.5) * x.double()).float()
def dcw(xn, den, t):  # "double" with the haar wavelet: low 0.05 t, high 0.02 (1 - t)
    pad = lambda v: torch.cat([v, torch.zeros(1, v.shape[1] % 2, CH)], 1); a, b = pad(xn), pad(den); lo = lambda v: (v[:, ::2] + v[:, 1::2]) / math.sqrt(2); hi = lambda v: (v[:, ::2] - v[:, 1::2]) / math.sqrt(2)
    L = lo(a) + 0.05 * t * (lo(a) - lo(b)); H = hi(a) + 0.02 * (1 - t) * (hi(a) - hi(b)); return torch.stack([(L + H) / math.sqrt(2), (L - H) / math.sqrt(2)], 2).view(1, -1, CH)[:, :xn.shape[1]]
def walk(way, g, angle, lo, hi, correct, clamp, smooth, sketch, keep, n):
    ts = [1 - i / n for i in range(n)]; ts = [float(torch.tensor(3 * u / (1 + 2 * u))) for u in ts]; x = noise = made(12.9898); clean = made(7.77); mask = torch.zeros(1, ROWS, dtype=torch.bool); mask[0, 12:25] = True; buf = apg.MomentumBuffer(); prev = None; drawn = 0
    short = lambda v, x: v * torch.clamp(clamp * torch.norm(x, dim=(1, 2), keepdim=True) / (torch.norm(v, dim=(1, 2), keepdim=True) + 1e-10), max=1.0) if clamp > 0 else v
    for i, t in enumerate(ts):
        nxt = ts[i + 1] if i + 1 < n else 0.0; s = i < int(n * sketch); end = i + 1 == n; v = model(x, t, s, False)
        if g > 1 and lo <= t <= hi: p = model(x, t, s, True); v = apg.adg_forward(latents=x, noise_pred_cond=v, noise_pred_uncond=p, sigma=t, guidance_scale=g) if angle else apg.apg_forward(pred_cond=v, pred_uncond=p, guidance_scale=g, momentum_buffer=buf, dims=[1])
        v = short(v, x); v = (1 - smooth) * v + smooth * prev if smooth > 0 and prev is not None else v; raw = v
        if way == "sde" and not end: drawn += 1; xn = nxt * made(5.1 + drawn) + (1 - nxt) * (x - t * v)
        elif way == "heun" and not end:
            xp = x - v * (t - nxt); w = model(xp, nxt, s, False)
            if g > 1 and lo <= nxt <= hi: p = model(xp, nxt, s, True); w = apg.adg_forward(latents=xp, noise_pred_cond=w, noise_pred_uncond=p, sigma=nxt, guidance_scale=g) if angle else apg.cfg_forward(w, p, g)
            w = short(w, xp); w = (1 - smooth) * w + smooth * v if smooth > 0 else w; v = 0.5 * (v + w); xn = x - v * (t - nxt)
        else: xn = x - v * (t - nxt)
        if correct and not end: xn = dcw(xn, x - raw * t, t)
        prev, x = v, xn
        if keep and i < round(0.5 * n): x = inject.apply_repaint_step_injection(x, clean, mask, nxt, noise)
    return inject.apply_repaint_boundary_blend(x, clean, mask, 10) if keep else x
bad = 0
with tempfile.TemporaryDirectory() as d:
    for case in (("euler", 1, 0, 0, 1, 0, 0, 0, 1, 0, 8), ("euler", 1, 0, 0, 1, 1, 0, 0, 1, 0, 8), ("euler", 7, 0, 0, 1, 0, 0, 0, 1, 0, 20), ("euler", 7, 0, 0.3, 0.8, 0, 0, 0, 1, 0, 20), ("euler", 7, 1, 0, 1, 0, 0, 0, 1, 0, 20), ("heun", 1, 0, 0, 1, 1, 0, 0, 1, 0, 8), ("heun", 5, 0, 0, 1, 0, 0, 0.1, 1, 0, 20), ("heun", 5, 1, 0.1, 0.9, 0, 0, 0, 1, 0, 20), ("sde", 1, 0, 0, 1, 1, 0, 0, 1, 0, 8), ("sde", 7, 0, 0, 1, 0, 0, 0, 1, 0, 20), ("euler", 1, 0, 0, 1, 1, 0.5, 0.2, 1, 0, 8), ("euler", 1, 0, 0, 1, 1, 0, 0, 0.7, 0, 10), ("euler", 1, 0, 0, 1, 1, 0, 0, 1, 1, 8), ("heun", 7, 1, 0, 1, 1, 0.8, 0.1, 0.5, 1, 9)):
        out = pathlib.Path(d) / "x"; subprocess.run([str(pathlib.Path(__file__).resolve().parents[1] / "bin/test_walk.exe"), str(out), *map(str, case)], check=True, timeout=30); got = torch.frombuffer(bytearray(out.read_bytes()), dtype=torch.float32).view(1, ROWS, CH); want = walk(*case); far = float((got - want).norm() / want.norm()); ok = far < 1e-4; bad += not ok; print("ok   " if ok else "WRONG", *case, f"off by {far:.1e}")
print("all right" if not bad else f"{bad} wrong"); sys.exit(bool(bad))
