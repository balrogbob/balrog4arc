"""Repairs the mesh of a 3D model (.glb or binary .stl): holes, edges where more than two faces meet, points where parts only touch, faces that are double, empty or the wrong way round.
Only what is broken changes. Textures, seams, materials and balrog4arc's height map stay as they are.

A mesh is held as rows of what each corner has (place, normal, texture place ...), T: the three rows of each face, and W: the three points of each face. Rows are cut apart along the seams of a texture;
points are not, so a seam is no hole. An edge is right if exactly two faces use it, in opposite directions."""
import json, struct
import numpy as np

KIND = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
JOIN, APART, LEAST = 1e-6, 1e-4, 2.5e-5  # of the model's size: nearer points are one; how far each side of a split goes, and at least, since other programs join near points, too
MOST = 4_000_000  # triangles


class BadModel(Exception): pass


def groups(n, a, b):
    """The smallest number in the group of each of n things, where a[i] and b[i] belong together."""
    lab = np.arange(n)
    while True:
        x, y = lab[a], lab[b]
        k = x != y
        if not k.any(): return lab
        np.minimum.at(lab, np.maximum(x, y)[k], np.minimum(x, y)[k])
        while not np.array_equal(up := lab[lab], lab): lab = up


def unit(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30)


class Mesh:
    def __init__(self, rows, tri, part):
        """rows: a list of {name: array}, one for each material. tri: faces, numbered through all rows. part: which of the lists each row is from."""
        self.sets, self.T, self.part = rows, tri.astype(np.int64), part
        self.base = np.cumsum([0] + [len(r["POSITION"]) for r in rows])
        p = np.concatenate([r["POSITION"] for r in rows]).astype(np.float64)
        if not np.isfinite(p).all(): raise BadModel("some of its points have no valid place")
        self.size = float(np.linalg.norm(np.ptp(p[np.unique(self.T)], 0))) if len(self.T) else 0
        if not self.size: raise BadModel("it has no faces")
        _, first, w = np.unique(np.round((p - p.min(0)) / (self.size * JOIN)).astype(np.int64), axis=0, return_index=True, return_inverse=True)
        self.p, w = p[first], w.reshape(-1); self.was = self.p.copy()  # was: where the points were before any was moved
        self.W, self.more, self.moved = w[self.T], [], np.zeros(len(first), bool)  # more: (row it is like, second row or -1, {name: value}), numbered after the rows
        self.rows = len(p)

    # ---- what is there
    def edges(self):
        """(order, start, count) of the half edges, sorted so that those of one edge are together. Half edge 3f + i goes from corner i of face f to the next."""
        a, b = self.W.reshape(-1), np.roll(self.W, -1, 1).reshape(-1)
        key = np.minimum(a, b) * len(self.p) + np.maximum(a, b)
        o = np.argsort(key, kind="stable"); k = key[o]
        s = np.flatnonzero(np.r_[True, k[1:] != k[:-1]]) if len(k) else np.zeros(0, np.int64)
        return o, s, np.diff(np.r_[s, len(k)])

    def forward(self, h): return self.W[h // 3, h % 3] < self.W[h // 3, (h % 3 + 1) % 3]

    def mates(self):
        """(the half edge on the other side of each, or -1 if it is open; how many edges have more than two faces). Of several faces at an edge, those with solid between them belong together."""
        o, s, n = self.edges(); mate = np.full(self.W.size, -1)
        a, b = o[s[n == 2]], o[s[n == 2] + 1]
        ok = self.forward(a) != self.forward(b); a, b = a[ok], b[ok]; mate[a], mate[b] = b, a
        many = np.flatnonzero(n > 2)
        for i in many:
            h = o[s[i]:s[i] + n[i]]; f, c, way = h // 3, h % 3, self.forward(h)
            u, v = sorted((self.W[f[0], c[0]], self.W[f[0], (c[0] + 1) % 3])); axis = unit(self.was[v] - self.was[u])
            r = self.was[self.W[f, (c + 2) % 3]] - self.was[u]; r -= np.outer(r @ axis, axis)
            x = unit(r[np.argmax(np.linalg.norm(r, axis=1))]); y = np.cross(axis, x)
            at = np.round(np.arctan2(r @ y, r @ x) % (2 * np.pi), 6) % 6.283185
            left = [(h[k], way[k]) for k in sorted(range(len(h)), key=lambda k: (at[k], not way[k]))]  # around the edge. After a face that goes back comes solid, after one that goes forward comes air
            while len(left) > 1:
                k = next((k for k in range(len(left)) if not left[k][1] and left[(k + 1) % len(left)][1]), None)
                if k is None: break
                a, b = left[k][0], left[(k + 1) % len(left)][0]; mate[a], mate[b] = b, a
                left = [x for x in left if x[0] not in (a, b)]
        return mate, len(many)

    def normals(self): return np.cross(self.p[self.W[:, 1]] - self.p[self.W[:, 0]], self.p[self.W[:, 2]] - self.p[self.W[:, 0]])  # as long as twice the area

    def volume(self):
        q = self.p - self.p.mean(0); return float(np.einsum("ij,ij->", q[self.W[:, 0]], np.cross(q[self.W[:, 1]], q[self.W[:, 2]])) / 6)

    def parts(self, mate):
        h = np.flatnonzero(mate >= 0); return groups(len(self.W), h // 3, mate[h] // 3)

    def count(self):
        o, s, n = self.edges(); a, b = o[s[n == 2]], o[s[n == 2] + 1]
        return {"triangles": len(self.W), "open_edges": int((n == 1).sum()), "crowded_edges": int((n > 2).sum()), "wrong_way_edges": int((self.forward(a) == self.forward(b)).sum())}

    # ---- repairs
    def keep(self, k): self.T, self.W = self.T[k], self.W[k]

    def drop(self):
        """Faces without area (two of their points are one), and those that are there twice."""
        w = self.W; good = (w[:, 0] != w[:, 1]) & (w[:, 1] != w[:, 2]) & (w[:, 2] != w[:, 0]); empty = int((~good).sum()); self.keep(good)
        first = np.argmin(self.W, 1)[:, None]; turned = np.take_along_axis(self.W, (first + np.arange(3)) % 3, 1)  # the same face the other way round is another one
        i = np.unique(turned, axis=0, return_index=True)[1]; double = len(self.W) - len(i); self.keep(np.sort(i))
        self.thin = np.zeros(len(self.p), bool)  # points of sheets without thickness: both sides use the same ones
        s = np.sort(self.W, 1); _, inv, n = np.unique(s, axis=0, return_inverse=True, return_counts=True); self.thin[self.W[n[inv.reshape(-1)] > 1]] = True
        return empty, double

    def turn(self):
        """Turns faces round that look the other way than their neighbours."""
        o, s, n = self.edges(); a, b = o[s[n == 2]], o[s[n == 2] + 1]; same = self.forward(a) == self.forward(b); turned = 0; N = len(self.W)
        if same.any():
            f, g = a // 3, b // 3; lab = groups(2 * N, np.r_[f, f + N], np.r_[np.where(same, g + N, g), np.where(same, g, g + N)])  # face f as it is, and f + N turned round
            one, two = lab[:N], lab[N:]; area = np.linalg.norm(self.normals(), axis=1); part = np.minimum(one, two)
            flip = (one > two); much = np.bincount(part, area, N); some = np.bincount(part, area * flip, N); flip ^= (some > much / 2)[part]; flip &= one != two  # one == two: a surface with only one side
            self.reverse(flip); turned = int(flip.sum())
        return turned

    def reverse(self, k): self.T[k], self.W[k] = self.T[k][:, ::-1], self.W[k][:, ::-1]

    def split(self):
        """Gives every piece of surface at a point its own point, and cuts edges in the middle where that is not enough. Returns (edges, points) that were wrong."""
        crowded = points = 0
        for round_ in range(40):
            mate, many = self.mates()
            if round_ == 0: crowded = many
            h = np.flatnonzero(mate >= 0); g = mate[h]; nxt = lambda h: h - h % 3 + (h % 3 + 1) % 3
            lab = groups(self.W.size, np.r_[h, nxt(h)], np.r_[nxt(g), g])  # the corners around a point that hang together over edges
            w = self.W.reshape(-1); own, inv = np.unique(lab, return_inverse=True); at = w[own]; times = np.bincount(at, minlength=len(self.p)); new = times[at] > 1
            if round_ == 0: points = int((times > 1).sum())
            if new.any():
                thin, moved = self.thin[at], self.moved[at] | new; self.p, self.was, self.W = self.p[at], self.was[at], inv.reshape(-1, 3); self.thin, self.moved = thin, moved
                self.nudge(np.flatnonzero(new))
            o, s, n = self.edges(); bad = np.flatnonzero(n > 2)
            if not len(bad): return crowded, points
            mate, _ = self.mates(); used, T, W, gone, thin, was = set(), [], [], [], [], []
            for i in bad:
                hs = o[s[i]:s[i] + n[i]]
                if used & {int(x) // 3 for x in hs}: continue  # a face is cut once in each round
                used |= {int(x) // 3 for x in hs}; mid = {}
                for x in hs:
                    f, c = divmod(int(x), 3); a, b, z = c, (c + 1) % 3, (c + 2) % 3; k = min(int(x), int(mate[x])) if mate[x] >= 0 else int(x)
                    if k not in mid: mid[k] = len(self.p) + len(thin); thin.append((self.p[self.W[f, a]] + self.p[self.W[f, b]]) / 2); was.append((self.was[self.W[f, a]] + self.was[self.W[f, b]]) / 2)
                    r = self.rows + len(self.more); self.more.append((self.T[f, a], self.T[f, b], {}))
                    T += [(self.T[f, a], r, self.T[f, z]), (r, self.T[f, b], self.T[f, z])]; W += [(self.W[f, a], mid[k], self.W[f, z]), (mid[k], self.W[f, b], self.W[f, z])]; gone.append(f)
            first = len(self.p); self.p, self.was = np.r_[self.p, np.array(thin)], np.r_[self.was, np.array(was)]; self.thin, self.moved = (np.r_[x, np.zeros(len(thin), bool)] for x in (self.thin, self.moved)); k = np.ones(len(self.W), bool); k[gone] = False
            self.T, self.W = np.r_[self.T[k], np.array(T)], np.r_[self.W[k], np.array(W)]; self.moved[first:] = True; self.nudge(np.arange(first, len(self.p)))
        return crowded, points

    def nudge(self, k):
        """Moves points a hair into their own solid, so that no program that joins equal points makes them one again."""
        n, w = self.normals(), self.W; sums = np.zeros_like(self.p); mean = np.zeros_like(self.p); times = np.zeros(len(self.p)); near = np.full(len(self.p), np.inf); c = self.p[w].mean(1)
        for i in range(3):
            np.add.at(sums, w[:, i], n); np.add.at(mean, w[:, i], c); np.add.at(times, w[:, i], 1); e = np.linalg.norm(self.p[w[:, i]] - self.p[w[:, (i + 1) % 3]], axis=1)
            np.minimum.at(near, w[:, i], e); np.minimum.at(near, w[:, (i + 1) % 3], e)
        area = np.zeros(len(self.p)); [np.add.at(area, w[:, i], np.linalg.norm(n, axis=1)) for i in range(3)]
        way = -unit(sums[k]) * np.where(self.thin[k], -1, 1)[:, None]; flat = np.linalg.norm(sums[k], axis=1) < 0.05 * area[k]; way[flat] = unit(mean[k] / np.maximum(times[k], 1)[:, None] - self.p[k])[flat]
        far = np.clip(near[k] * 0.2, self.size * LEAST, self.size * APART); self.p[k] += way * far[:, None]
        # where a pointed part touches a wide one, both can have gone the same way: then only the most pointed one goes, the next stays, and a third goes back
        all_ = np.flatnonzero(self.moved); place = np.unique(self.was[all_], axis=0, return_inverse=True)[1].reshape(-1); o = np.argsort(place, kind="stable"); point = np.linalg.norm(sums, axis=1) / np.maximum(area, 1e-30)
        for g in np.split(all_[o], np.flatnonzero(np.diff(place[o])) + 1):
            d = self.p[g][:, None] - self.p[g][None]
            if len(g) < 2 or (np.linalg.norm(d, axis=2) + np.eye(len(g)) * self.size).min() >= self.size * LEAST: continue
            g = g[np.argsort(-point[g])]; lead = self.p[g[0]] - self.was[g[0]]; lead *= max(1, 2 * LEAST * self.size / max(np.linalg.norm(lead), 1e-30))
            for j, x in enumerate(g): self.p[x] = self.was[x] + lead * (1 - j)

    def holes(self, close):
        """Closes holes. close: "holes", or "all" to close also what looks meant: the border of a sheet, or an opening as big as the part itself. Returns (closed, left) as lists of (edges, width)."""
        mate, _ = self.mates(); h = np.flatnonzero(mate < 0); closed, left = [], []
        if not len(h) or close == "none": return closed, [(len(h), 0.0)] if len(h) else left
        lab = self.parts(mate); much = np.bincount(lab, np.linalg.norm(self.normals(), axis=1) / 2, len(self.W)); start = {int(self.W[x // 3, x % 3]): int(x) for x in h}; density = self.density(); T, W, todo = [], [], set(start)
        ends = np.zeros(len(self.p), bool); ends[list(start)] = True; a, b = self.W.reshape(-1), np.roll(self.W, -1, 1).reshape(-1); k = ends[a] & ends[b]; have = {(min(x, y), max(x, y)) for x, y in zip(a[k].tolist(), b[k].tolist())}
        while todo:
            v, loop = min(todo), []
            while v in todo:
                todo.discard(v); x = start[v]; loop.append(x); f, c = divmod(x, 3); v = int(self.W[f, (c + 1) % 3])
            if len(loop) < 3 or v != int(self.W[loop[0] // 3, loop[0] % 3]): left.append((len(loop), 0.0)); continue
            loop = loop[::-1]; pts = [int(self.W[x // 3, x % 3]) for x in loop]; q = self.p[pts]; wide = float(np.linalg.norm(np.ptp(q, 0))); faces, centre = fill(q, pts, have)
            if centre is not None: q = np.r_[q, centre[None]]
            f3 = np.array(faces); area = float(np.linalg.norm(np.cross(q[f3[:, 1]] - q[f3[:, 0]], q[f3[:, 2]] - q[f3[:, 0]]), axis=1).sum() / 2)
            if close != "all" and area > 0.4 * much[lab[loop[0] // 3]]: left.append((len(loop), wide)); continue
            if centre is not None: pts.append(len(self.p)); self.p, self.was = np.r_[self.p, centre[None]], np.r_[self.was, centre[None]]
            for t in faces:
                W.append([pts[i] for i in t]); T.append(self.dress([loop[min(i, len(loop) - 1)] for i in t], q[list(t)], [i == len(loop) for i in t], density))
                for i in range(3): e = W[-1][i], W[-1][(i + 1) % 3]; have.add((min(e), max(e)))
            closed.append((len(loop), wide))
        if T: self.T, self.W = np.r_[self.T, np.array(T)], np.r_[self.W, np.array(W)]
        return closed, left

    def density(self):
        """How much of the texture a length on the model usually takes, for each material."""
        out = {}
        for i, r in enumerate(self.sets):
            t = self.T[(self.T < self.rows).all(1)]; t = t[self.part[t[:, 0]] == i][:200_000] - self.base[i]
            if "TEXCOORD_0" in r and len(t):
                u, p = r["TEXCOORD_0"].astype(np.float64), r["POSITION"].astype(np.float64); out[i] = float(np.median(np.linalg.norm(u[t[:, 0]] - u[t[:, 1]], axis=1) / np.maximum(np.linalg.norm(p[t[:, 0]] - p[t[:, 1]], axis=1), 1e-30)))
        return out

    def like(self, row):
        """The row of the file that a row was made from."""
        while row >= self.rows: row = int(self.more[row - self.rows][0])
        return int(row)

    def dress(self, edge, q, new, density):
        """Three new rows for a face that closes a hole: the looks of the surface next to it. If the corners lie far apart in the texture, all three take the place of one, or a streak through the whole texture would show."""
        src = [self.like(self.T[x // 3, x % 3]) for x in edge]; kind = [int(self.part[r]) for r in src]; k = max(kind, key=kind.count); lead = src[kind.index(k)]; src = [r if p == k else lead for r, p in zip(src, kind)]; s, base = self.sets[k], self.base[k]; own = [{} for _ in src]
        if "NORMAL" in s:
            n = unit(np.cross(q[1] - q[0], q[2] - q[0]))
            for o, r, c in zip(own, src, new): v = s["NORMAL"][r - base]; o["NORMAL"] = v if v @ n > 0.5 and not c else n
        if "TEXCOORD_0" in s:
            u = np.array([s["TEXCOORD_0"][r - base] for r in src], np.float64); far = max(np.linalg.norm(u[i] - u[i - 1]) / max(np.linalg.norm(q[i] - q[i - 1]), 1e-30) for i in range(3)) > 3 * density.get(k, 0)
            if far or any(new):
                keep = src.index(lead); src = [src[keep]] * 3
        self.more += [(r, -1, o) for r, o in zip(src, own)]; return [self.rows + len(self.more) - 3 + i for i in range(3)]

    # ---- and out again
    def finish(self):
        """[(rows, faces)] for each material."""
        n, more = self.rows, len(self.more); like = np.array([self.like(r) for r in range(n, n + more)], np.int64); part = np.r_[self.part, self.part[like]] if more else self.part
        t, w = self.T.reshape(-1), self.W.reshape(-1); pair, inv = np.unique(np.stack([t, w], 1), axis=0, return_inverse=True); inv, out = inv.reshape(-1), []; fpart = part[self.T[:, 0]]
        for i, s in enumerate(self.sets):
            f = inv.reshape(-1, 3)[fpart == i]; use, faces = np.unique(f, return_inverse=True); row, point = pair[use].T; made = {}
            old = np.array([r if r < n else like[r - n] for r in row.tolist()], np.int64) - self.base[i] if more else row - self.base[i]
            for k, v in s.items():
                a = v[old].copy()
                if k == "POSITION": m = (row >= n) | self.moved[point]; a[m] = self.p[point[m]]
                else:
                    for j in np.flatnonzero(row >= n).tolist(): a[j] = self.value(int(row[j]), k, i)
                made[k] = a
            out.append((made, faces.reshape(-1, 3)))
        return out

    def value(self, r, k, i):
        s = self.sets[i][k]
        if r < self.rows: return s[r - self.base[i]]
        a, b, own = self.more[r - self.rows]
        if k in own: return own[k]
        x = self.value(int(a), k, i)
        if b < 0 or s.dtype.kind != "f": return x
        y = (np.asarray(x, np.float64) + self.value(int(b), k, i)) / 2
        if k in ("NORMAL", "TANGENT"): y[:3] = unit(y[:3])
        if k == "TANGENT": y[3] = x[3]
        return y


def fill(q, pts, have):
    """Faces for the hole with the corners q, as numbers of corners: always the shortest cut that lies inside. (faces, None), or (a fan, its middle)."""
    n = len(q); i = list(range(n)); out = []
    if n > 2000: c = q.mean(0); return [(k, (k + 1) % n, n) for k in range(n)], c
    c = q - q.mean(0); up = unit(np.cross(c, np.roll(c, -1, 0)).sum(0)); x = unit(np.cross(up, np.eye(3)[np.argmin(abs(up))])); flat = np.stack([c @ x, c @ np.cross(up, x)], 1); made = set()
    cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    def cost(k):
        a, b, d = i[k - 1], i[k], i[(k + 1) % len(i)]; A, B, D = flat[a], flat[b], flat[d]; e = (min(pts[a], pts[d]), max(pts[a], pts[d]))
        if len(i) > 3 and (e in have or e in made): return np.inf
        length = float(np.linalg.norm(q[a] - q[d]))
        if len(i) == 3: return 0.0
        o = flat[[j for j in i if j not in (a, b, d)]]
        bad = cross(B - A, D - B) <= 1e-12 * max(1e-30, float(abs(flat).max()) ** 2) or bool(((cross(B - A, o - A) >= 0) & (cross(D - B, o - B) >= 0) & (cross(A - D, o - D) >= 0)).any())
        return length + (1e9 if bad else 0)  # a poor cut is still better than none
    costs = [cost(k) for k in range(n)]
    while len(i) > 2:
        k = int(np.argmin(costs))
        if costs[k] == np.inf: return [(j, (j + 1) % n, n) for j in range(n)], q.mean(0)
        a, b, d = i[k - 1], i[k], i[(k + 1) % len(i)]; out.append((a, b, d)); made.add((min(pts[a], pts[d]), max(pts[a], pts[d]))); del i[k], costs[k]
        if len(i) > 2:
            for j in ((k - 1) % len(i), k % len(i)): costs[j] = cost(j)
    return out, None


def clean(rows, tri, part, close="holes", specks=False):
    """(new [(rows, faces)] or None if nothing had to change, what was found and done)."""
    if len(tri) > MOST: raise BadModel(f"it has more than {MOST:,} triangles")
    m = Mesh(rows, tri, part); before = m.count(); said = {}
    said["empty_faces"], said["double_faces"] = m.drop()
    if not len(m.W): raise BadModel("it has no faces")
    said["turned_faces"] = m.turn(); said["crowded_edges"], said["touching_points"] = m.split()
    closed, left = m.holes(close); said |= {"holes_closed": len(closed), "widest_hole": max((w for _, w in closed), default=0) / m.size, "openings_left": len(left)}
    mate, _ = m.mates(); lab = m.parts(mate); names, inv = np.unique(lab, return_inverse=True); lo, hi = np.full((len(names), 3), np.inf), np.full((len(names), 3), -np.inf)
    for i in range(3): np.minimum.at(lo, inv, m.p[m.W[:, i]]); np.maximum.at(hi, inv, m.p[m.W[:, i]])
    tiny = np.linalg.norm(hi - lo, axis=1) < 0.01 * m.size; said |= {"parts": len(names), "specks": int(tiny.sum()), "specks_removed": 0}
    if specks and tiny.any() and not tiny.all(): m.keep(~tiny[inv]); said["specks_removed"] = said["specks"]
    said["inside_out"] = bool(not (mate < 0).any() and m.volume() < 0)
    if said["inside_out"]: m.reverse(np.ones(len(m.W), bool))
    after = m.count(); said |= {"before": before, "after": after, "volume": m.volume()}
    changed = any(said[k] for k in ("empty_faces", "double_faces", "turned_faces", "crowded_edges", "touching_points", "holes_closed", "specks_removed", "inside_out"))
    return (m.finish() if changed else None), said


# ---- files
def unpack(b):
    if len(b) < 20 or bytes(b[:4]) != b"glTF": raise BadModel("this is not a .glb file")
    try:
        n = struct.unpack_from("<I", b, 12)[0]; doc = json.loads(bytes(b[20:20 + n])); size = struct.unpack_from("<I", b, 20 + n)[0]; return doc, bytes(b[28 + n:28 + n + size])
    except (ValueError, struct.error): raise BadModel("this .glb file is damaged")


def pack(doc, body):
    j = json.dumps(doc, separators=(",", ":")).encode(); j += b" " * (-len(j) % 4); body += b"\0" * (-len(body) % 4)
    return struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(body)) + struct.pack("<I4s", len(j), b"JSON") + j + struct.pack("<I4s", len(body), b"BIN\0") + body


def glb(b, **how):
    """(the repaired file, or None if nothing had to change; [what was found in each mesh])."""
    doc, body = unpack(b); views, accs, reports = doc.get("bufferViews", []), doc.get("accessors", []), []
    if {"KHR_draco_mesh_compression", "EXT_meshopt_compression", "KHR_mesh_quantization"} & set(doc.get("extensionsUsed", [])): raise BadModel("its mesh is compressed: export it without compression first")
    if any("uri" in x for x in doc.get("buffers", [])): raise BadModel("its data is in another file: export it as one .glb")
    def read(i):
        a = accs[i]
        if "sparse" in a or "bufferView" not in a: raise BadModel("its mesh is stored in a way that is not known here (sparse)")
        v, kind, w = views[a["bufferView"]], np.dtype(KIND[a["componentType"]]), WIDE[a["type"]]; at = v.get("byteOffset", 0) + a.get("byteOffset", 0); step = v.get("byteStride") or kind.itemsize * w
        raw = np.lib.stride_tricks.as_strided(np.frombuffer(body, np.uint8, (a["count"] - 1) * step + kind.itemsize * w, at), (a["count"], kind.itemsize * w), (step, 1)); return np.frombuffer(raw.tobytes(), kind).reshape(-1, w)
    uses, holders, data = {}, {}, {i: body[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]] for i, v in enumerate(views)}
    for me in doc.get("meshes", []):
        for p in me["primitives"]:
            for i in (*p["attributes"].values(), *([p["indices"]] if "indices" in p else [])): uses[i] = uses.get(i, 0) + 1
    for a in accs:
        if "bufferView" in a: holders[a["bufferView"]] = holders.get(a["bufferView"], 0) + 1
    def write(i, a, target):
        """Puts array a in the place of accessor i if nothing else uses that, or behind the rest."""
        old, kind = accs[i], a.dtype.str.lstrip("<|"); new = {k: v for k, v in old.items() if k in ("normalized", "type", "name")} | {"componentType": next(k for k, v in KIND.items() if v.lstrip("<") == kind), "count": len(a)}
        if target == 34962 and "min" in old: new |= {"min": a.min(0).tolist(), "max": a.max(0).tolist()}
        if holders.get(v := old.get("bufferView")) == 1 and uses.get(i) == 1 and "byteStride" not in views[v]: data[v] = a.tobytes(); accs[i] = new | {"bufferView": v}; return i
        views.append({"buffer": 0, "target": target}); data[len(views) - 1] = a.tobytes(); accs.append(new | {"bufferView": len(views) - 1}); return len(accs) - 1
    changed = False
    try:
        for me in doc.get("meshes", []):
            ps = [p for p in me["primitives"] if p.get("mode", 4) == 4]
            if not ps: continue
            if any(p.get("targets") for p in ps): raise BadModel("it has shapes to change into (morph targets), which a repair would break")
            rows, tri, part, n = [], [], [], 0
            for i, p in enumerate(ps):
                r = {k: read(a) for k, a in p["attributes"].items()}; rows.append(r); c = len(r["POSITION"]); t = read(p["indices"]).reshape(-1).astype(np.int64) if "indices" in p else np.arange(c)
                if r["POSITION"].dtype != np.float32 or any(len(x) != c for x in r.values()) or (len(t) and t.max() >= c): raise BadModel("this .glb file is damaged")
                tri.append(t[:len(t) // 3 * 3].reshape(-1, 3) + n); part.append(np.full(c, i)); n += c
            new, said = clean(rows, np.concatenate(tri), np.concatenate(part), **how); reports.append(said | {"name": str(me.get("name") or "")})
            if new is None: continue
            changed = True; gone = []
            for p, (r, t) in zip(ps, new):
                if not len(t): gone.append(p); continue
                p["attributes"] = {k: write(a, r[k].astype(rows[ps.index(p)][k].dtype), 34962) for k, a in p["attributes"].items()}; t = t.astype("<u2" if len(r["POSITION"]) < 65535 else "<u4").reshape(-1, 1)
                if "indices" in p: p["indices"] = write(p["indices"], t, 34963)
                else: views.append({"buffer": 0, "target": 34963}); data[len(views) - 1] = t.tobytes(); accs.append({"bufferView": len(views) - 1, "componentType": 5123 if t.dtype == np.uint16 else 5125, "count": len(t), "type": "SCALAR"}); p["indices"] = len(accs) - 1
            me["primitives"] = [p for p in me["primitives"] if not any(p is g for g in gone)]
    except (KeyError, IndexError, TypeError, ValueError) as x: raise BadModel(f"this .glb file is damaged ({type(x).__name__})")
    if not reports: raise BadModel("it has no faces")
    if not changed: return None, reports
    out = bytearray()
    for i, v in enumerate(views): out += b"\0" * (-len(out) % 4); v["byteOffset"], v["byteLength"] = len(out), len(data[i]); out += data[i]
    out += b"\0" * (-len(out) % 4); doc["buffers"] = [{"byteLength": len(out)}]; return pack(doc, bytes(out)), reports


STL = np.dtype([("n", "<f4", 3), ("t", "<f4", (3, 3)), ("x", "<u2")])


def stl(b, **how):
    n = struct.unpack_from("<I", b, 80)[0] if len(b) >= 84 else 0
    if not n or len(b) < 84 + 50 * n: raise BadModel("this is not a binary .stl file")
    if n > MOST: raise BadModel(f"it has more than {MOST:,} triangles")
    p = np.frombuffer(b, STL, n, 84)["t"].reshape(-1, 3); new, said = clean([{"POSITION": p}], np.arange(3 * n).reshape(-1, 3), np.zeros(3 * n, np.int64), **how)
    if new is None: return None, [said]
    r, t = new[0]; t = r["POSITION"][t]; o = np.zeros(len(t), STL); o["t"], o["n"] = t, unit(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])); return bytes(b[:80]) + struct.pack("<I", len(t)) + o.tobytes(), [said]


def repair(b, close="holes", specks=False): return (stl if bytes(b[:4]) != b"glTF" else glb)(b, close=close, specks=specks)


def words(reports, changed):
    """The report for the model and the user."""
    out = []; some = lambda n, one, many=None: f"{n:,} {one if n == 1 else many or one + 's'}"
    for r in reports:
        did = [t for n, t in ((r["holes_closed"], f"closed {some(r['holes_closed'], 'hole')} (the widest {100 * r['widest_hole']:.1f}% of the model's size)"), (r["crowded_edges"], f"separated {some(r['crowded_edges'], 'edge')} where more than two faces met"),
               (r["touching_points"] and not r["crowded_edges"], f"separated {some(r['touching_points'], 'point')} where parts only touched"), (r["turned_faces"], f"turned {some(r['turned_faces'], 'face')} round"), (r["double_faces"], f"removed {some(r['double_faces'], 'double face')}"),
               (r["empty_faces"], f"removed {some(r['empty_faces'], 'face')} without area"), (r["specks_removed"], f"removed {some(r['specks_removed'], 'loose speck')}"), (r["inside_out"], "turned the whole model, which was inside out")) if n]
        a = r["after"]; rest = [t for n, t in ((a["open_edges"], some(a["open_edges"], "open edge")), (a["crowded_edges"], some(a["crowded_edges"], "edge") + " with more than two faces"), (a["wrong_way_edges"], some(a["wrong_way_edges"], "edge") + " between faces that look opposite ways")) if n]
        line = (f"{r['name']}: " if r.get("name") and len(reports) > 1 else "") + ("; ".join(did).capitalize() if did else "Nothing had to be repaired") + ". " + ("Still there: " + ", ".join(rest) + "." if rest else "It is closed now, and every edge has exactly two faces." if did else "It is closed, and every edge has exactly two faces.")
        if r["openings_left"]: line += f" {some(r['openings_left'], 'opening')} left as " + ("it is" if r["openings_left"] == 1 else "they are") + ', because of the size or because closing was not wanted: "close": "all" closes everything.'
        if r["specks"] and not r["specks_removed"]: line += f" {some(r['specks'], 'loose part')} smaller than 1% of the model; \"specks\": true removes them."
        out.append(line + f" {r['before']['triangles']:,} triangles before, {a['triangles']:,} after.")
    return "\n".join(out)
