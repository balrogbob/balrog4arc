"""Tests for mesh_clean.py. Usage: python serve/test_mesh_clean.py [model.glb ...]: with files made by balrog4arc, holes are cut into them, too."""
import io, pathlib, struct, sys, time
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import mesh_clean as mc

bad = 0
QUADS = ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5))


def check(name, ok, info=""):
    global bad
    bad += not ok; print("PASS" if ok else "FAIL", name, "" if ok else f"| {info}"[:700], flush=True)


def cube(at=(0, 0, 0), side=1.0):
    p = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], np.float32) * side + np.float32(at)
    return p, np.array([t for a, b, c, d in QUADS for t in ((a, b, c), (a, c, d))])


def ball(n=24, m=12, seams=True):
    """A ball with a texture seam from pole to pole."""
    u, v = np.meshgrid(np.arange(n + 1) / n, np.arange(m + 1) / m); a, b = u * 2 * np.pi, v * np.pi
    p = np.stack([np.sin(b) * np.cos(a), np.sin(b) * np.sin(a), np.cos(b)], -1).reshape(-1, 3).astype(np.float32); i = lambda x, y: y * (n + 1) + x
    p[np.arange(m + 1) * (n + 1) + n] = p[np.arange(m + 1) * (n + 1)]; p[:n + 1], p[-n - 1:] = (0, 0, 1), (0, 0, -1)
    t = [f for y in range(m) for x in range(n) for f in ((i(x, y), i(x, y + 1), i(x + 1, y + 1)), (i(x, y), i(x + 1, y + 1), i(x + 1, y))) if len({tuple(p[k]) for k in f}) == 3]
    return p, np.array(t), {"NORMAL": p.copy(), "TEXCOORD_0": np.stack([u, v], -1).reshape(-1, 2).astype(np.float32), "TANGENT": np.tile(np.float32([1, 0, 0, 1]), (len(p), 1))}


def join(*ms):
    n, ps, ts = 0, [], []
    for p, t in ms: ps.append(p); ts.append(t + n); n += len(p)
    return np.concatenate(ps), np.concatenate(ts)


def run(p, t, more={}, **how):
    new, r = mc.clean([{"POSITION": p, **more}], t, np.zeros(len(p), np.int64), **how); r["new"] = new[0] if new else ({"POSITION": p, **more}, t); return r


def good(r, seen=True):
    """Judged from the result alone, with points joined again by their place, as other programs do."""
    s, t = r["new"]; w = np.unique(s["POSITION"], axis=0, return_inverse=True)[1].reshape(-1)[t]; e = np.sort(np.stack([w, np.roll(w, -1, 1)], -1).reshape(-1, 2), 1); n = np.unique(e, axis=0, return_counts=True)[1]
    d = np.stack([w, np.roll(w, -1, 1)], -1).reshape(-1, 2); once = len(np.unique(d, axis=0)) == len(d); return bool((n == 2).all() and once and all(len(v) == len(s["POSITION"]) and np.isfinite(v).all() for v in s.values()))


def strict(b):
    """Edges that are wrong for a program that joins all points nearer than 1/100,000 of the model, as Blender's "merge by distance" can."""
    s, tri = mc_rows(b); p = s.astype(np.float64); step = 1e-5 * np.linalg.norm(np.ptp(p, 0)); near = np.unique(p, axis=0, return_inverse=True); q, w = near[0], near[1].reshape(-1); a, c = [], []
    o = np.lexsort((q[:, 2], q[:, 1], q[:, 0])); x = q[o]
    for d in range(1, 40):
        k = np.flatnonzero(np.linalg.norm(x[d:] - x[:-d], axis=1) < step); a.append(o[k]); c.append(o[k + d])
    w = mc.groups(len(q), np.concatenate(a), np.concatenate(c))[w][tri]; w = w[(w[:, 0] != w[:, 1]) & (w[:, 1] != w[:, 2]) & (w[:, 2] != w[:, 0])]; e = np.sort(np.stack([w, np.roll(w, -1, 1)], -1).reshape(-1, 2), 1); return int((np.unique(e, axis=0, return_counts=True)[1] != 2).sum())


def mc_rows(b):
    import solids
    s = solids.open_glb(b); return s["at"], s["tri"]


def shapes():
    p, t = cube(); r = run(p, t); check("a sound cube stays as it is", good(r) and r["new"][1] is t and abs(r["volume"] - 1) < 1e-6, r)
    r = run(p, t[2:]); check("a missing side is closed", good(r) and r["holes_closed"] == 1 and abs(r["volume"] - 1) < 1e-6, r)
    r = run(p, t[1:]); check("a missing triangle", good(r) and abs(r["volume"] - 1) < 1e-6, r)
    r = run(p, np.delete(t, (0, 1, 4, 5), 0), close="all"); check("two sides that share an edge: one hole around the corner", good(r) and r["holes_closed"] == 1 and 0.4 < r["volume"] <= 1.0001, r)
    r = run(p, t[4:], close="none"); check("no closing if not wanted", r["after"]["open_edges"] == 8 and r["openings_left"] == 1, r)
    q, u = join(cube(), cube((1, 1, 0))); r = run(q, u); check("two cubes along one edge are separated", good(r) and r["crowded_edges"] == 1 and r["parts"] == 2 and abs(r["volume"] - 2) < 1e-3, r)
    q, u = join(cube(), cube((1, 1, 1))); r = run(q, u); check("two cubes at one corner", good(r) and r["touching_points"] == 1 and r["parts"] == 2, r)
    q, u = join(cube(), cube((1, 1, 0)), cube((0, 1, 1)), cube((1, 0, 1))); r = run(q, u); check("four cubes that touch at edges and corners", good(r) and r["parts"] == 4 and abs(r["volume"] - 4) < 5e-3, r)
    f = t.copy(); f[[1, 6, 7]] = f[[1, 6, 7]][:, ::-1]; r = run(p, f); check("faces the wrong way round", good(r) and r["turned_faces"] == 3 and abs(r["volume"] - 1) < 1e-6, r)
    r = run(p, t[:, ::-1]); check("inside out", good(r) and r["inside_out"] and abs(r["volume"] - 1) < 1e-6, r)
    q, u = join(cube(side=3.0), (cube((1, 1, 1))[0], cube()[1][:, ::-1])); r = run(q, u); check("a hollow inside stays hollow", abs(r["volume"] - 26) < 1e-4 and not r["turned_faces"] and not r["inside_out"], r)
    r = run(p, np.r_[t, t[:3], [[0, 0, 1]]]); check("double and empty faces", good(r) and r["double_faces"] == 3 and r["empty_faces"] == 1, r)
    g = np.float32([[x, y, 0] for y in range(5) for x in range(5)]); s = np.array([f for y in range(4) for x in range(4) for k in [y * 5 + x] for f in ((k, k + 1, k + 6), (k, k + 6, k + 5))])
    r = run(g, s); check("a flat sheet stays open", r["holes_closed"] == 0 and r["openings_left"] == 1 and r["after"]["open_edges"] == 16, r)
    r = run(g, np.r_[s, s[:, ::-1]]); check("a sheet with two sides hangs together", good(r) and r["parts"] == 1 and 0 <= r["volume"] < 0.1, r)
    r = run(g, np.delete(s, (10, 11, 12, 13), 0)); check("a hole in a sheet is closed, its border is not", r["holes_closed"] == 1 and r["openings_left"] == 1 and r["after"]["open_edges"] == 16, r)
    q, u = join(cube(), (np.float32([[0, 0, 0], [1, 0, 0], [0.5, -1, -1]]), np.array([[0, 1, 2]]))); r = run(q, u, close="none"); check("a loose flap on an edge is taken off the edge", r["after"]["crowded_edges"] == 0 and r["after"]["open_edges"] in (3, 5), r)
    q, u = join(cube(side=200), cube((300, 0, 0))); r = run(q, u); check("specks are reported", r["specks"] == 1 and not r["specks_removed"], r); r = run(q, u, specks=True); check("and removed on demand", r["specks_removed"] == 1 and len(r["new"][1]) == 12 and len(r["new"][0]["POSITION"]) == 8, r)
    grid = np.zeros((5, 5, 5), bool); rng = np.random.default_rng(3); ok = []
    for k in range(60):  # random blocks are full of edges and corners that touch
        grid = rng.random((4, 4, 4)) < 0.45; b = [cube(np.argwhere(grid)[i]) for i in range(int(grid.sum()))]; q, u = join(*b); w = np.unique(q, axis=0, return_inverse=True)[1].reshape(-1); far = {}
        w = w[u].reshape(-1, 2, 3)  # sides between two blocks are no surface
        for i, side in enumerate(w): far.setdefault(tuple(sorted(set(side.reshape(-1).tolist()))), []).append(i)
        keep = [v[0] for v in far.values() if len(v) == 1]; r = run(q, u.reshape(-1, 2, 3)[keep].reshape(-1, 3)); ok.append(good(r) and abs(r["volume"] - grid.sum()) < 0.02 * grid.sum())
    check("60 random heaps of blocks", all(ok), ok)


def looks():
    p, t, more = ball(); r = run(p, t, more); check("a texture seam is no hole", r["new"][1] is t and good(r) and not r["before"]["open_edges"], r)
    mid = p[t].mean(1); side = mid @ np.float32([-1, 0.1, 0.1]) > 0.93; r = run(p, t[~side], more); s, f = r["new"]; new = f[len(f) - int(r["after"]["triangles"] - (~side).sum()):]
    check("a hole away from the seam", side.any() and good(r) and r["holes_closed"] == 1, r); u = s["TEXCOORD_0"][new]; check("its texture goes on evenly", np.ptp(u, 1).max() < 0.35, u); check("its light too", (np.linalg.norm(s["NORMAL"][new], axis=2) > 0.99).all() and (s["NORMAL"][new] @ np.float32([-1, 0, 0]) > 0.6).all())
    side = mid @ np.float32([1, 0, 0]) > 0.93; r = run(p, t[~side], more); s, f = r["new"]; new = f[len(f) - int(r["after"]["triangles"] - (~side).sum()):]; check("a hole across the seam shows no streak", side.any() and good(r) and np.ptp(s["TEXCOORD_0"][new], 1).max() < 0.35, np.ptp(s["TEXCOORD_0"][new], 1))
    a, b, both = ball(), ball(), None; q = np.concatenate([a[0], b[0]]); tri = a[1]; half = p[tri].mean(1)[:, 2] > 0; part = np.r_[np.zeros(len(p), np.int64), np.ones(len(p), np.int64)]; cutout = mid @ np.float32([-1, 0, 0]) > 0.93
    new, r = mc.clean([{"POSITION": a[0], **a[2]}, {"POSITION": b[0], "NORMAL": b[2]["NORMAL"]}], np.where(half[:, None], tri, tri + len(p))[~cutout], part); check("a hole between two materials", r["after"]["open_edges"] == 0 and r["holes_closed"] == 1 and [sorted(x[0]) for x in new] == [["NORMAL", "POSITION", "TANGENT", "TEXCOORD_0"], ["NORMAL", "POSITION"]], r)


def files(paths):
    p, t, more = ball(); o = np.zeros(len(t) - 6, mc.STL); o["t"] = p[t[6:]]; b = b"x".ljust(80) + struct.pack("<I", len(o)) + o.tobytes(); new, r = mc.repair(b); check(".stl", new and len(new) == 84 + 50 * r[0]["after"]["triangles"] and mc.repair(new)[0] is None and r[0]["after"]["open_edges"] == 0, r)
    for name, b in (("no model", b"hello"), ("a cut .glb", b"glTF" + bytes(20)), ("an empty .stl", bytes(84)), ("a .glb without a mesh", mc.pack({"asset": {"version": "2.0"}}, b""))):
        try: mc.repair(b); said = None
        except mc.BadModel as x: said = str(x)
        check(f"refused: {name}", bool(said))
    import solids
    for path in paths:
        b = pathlib.Path(path).read_bytes(); s = solids.open_glb(b); began = time.time(); new, r = mc.repair(b); print(f"{path}: {time.time() - began:.2f} s\n{mc.words(r, new)}")
        a = r[0]["after"]; check("sound for programs that join near points", strict(b2 := new or b) == 0, (strict(b), strict(b2))); check("sound afterwards", not (a["open_edges"] or a["crowded_edges"] or a["wrong_way_edges"]) and (new is None or mc.repair(new)[0] is None), r); b2 = new or b; s2 = solids.open_glb(b2)
        check("the pictures and the height map are the same", all(np.array_equal(s[k], s2[k]) for k in ("colour", "metal_rough", "relief", "shade")) and s["height_png"] == s2["height_png"]); check("all formats can be made of it", all(solids.export(b2, k) for k in ("glb", "stl", "obj"))); check("and of the .stl the same", mc.repair(solids.export(b2, "stl"))[1][0]["after"]["open_edges"] == 0)
        rng, ok, info = np.random.default_rng(1), 0, []
        for k in range(12):
            mid = s["at"][s["tri"]].mean(1); hit = np.zeros(len(mid), bool)
            for _ in range(rng.integers(1, 6)): hit |= np.linalg.norm(mid - mid[rng.integers(len(mid))], axis=1) < rng.uniform(0.005, 0.06)
            _, q = mc.clean([{n: s[v] for n, v in (("POSITION", "at"), ("NORMAL", "normal"), ("TANGENT", "tangent"), ("TEXCOORD_0", "uv"))}], s["tri"][~hit], np.zeros(len(s["at"]), np.int64), close="all"); a = q["after"]; fine = not (a["open_edges"] or a["crowded_edges"] or a["wrong_way_edges"]) and q["holes_closed"] > 0; ok += fine; info.append((fine, q["holes_closed"], a, round(q["volume"] / r[0]["volume"], 4)))
        check("12 times holes cut at random places, all closed", ok == 12, info); print("   volume afterwards:", [x[3] for x in info])


if __name__ == "__main__":
    shapes(); looks(); files(sys.argv[1:]); print("all passed" if not bad else f"{bad} failed"); sys.exit(bool(bad))
