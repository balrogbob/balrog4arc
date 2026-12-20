"""Pull N real experts of one layer out of a GGUF as [gate | up | down] blobs for bench_moe.
usage: extract_experts.py model.gguf out.bin [layer=first all-IQ2_S] [n=16]"""
import struct, sys
f = open(sys.argv[1], 'rb'); SZ = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
BLK = {16:66, 17:74, 22:82, 18:98, 21:110}; NAME = {16:'IQ2_XXS', 17:'IQ2_XS', 22:'IQ2_S', 18:'IQ3_XXS', 21:'IQ3_S'}
def r(s): return struct.unpack('<' + s, f.read(struct.calcsize('<' + s)))
def st(): return f.read(r('Q')[0]).decode('utf8', 'replace')
def skip(t):
    if t == 8: f.seek(r('Q')[0], 1)
    elif t == 9:
        et, n = r('IQ')
        if et == 8:
            for _ in range(n): f.seek(r('Q')[0], 1)
        else: f.seek(n * SZ[et], 1)
    else: v = f.read(SZ[t]); return v
assert f.read(4) == b'GGUF'; _, nt, nk = r('IQQ'); align = 32
for _ in range(nk):
    k = st(); t, = r('I'); v = skip(t)
    if k == 'general.alignment': align = struct.unpack('<I', v)[0]
T = {}
for _ in range(nt): n = st(); nd, = r('I'); d = r(f'{nd}Q'); T[n] = (*r('IQ'), d)
base = (f.tell() + align - 1) // align * align
layers = [int(sys.argv[3])] if len(sys.argv) > 3 else range(200); N = int(sys.argv[4]) if len(sys.argv) > 4 else 16
for l in layers:
    g, u, d = (T.get(f'blk.{l}.ffn_{x}_exps.weight') for x in ('gate', 'up', 'down'))
    if g and (len(sys.argv) > 3 or g[0] == u[0] == d[0] == 22): break
else: sys.exit('no matching layer')
out = open(sys.argv[2], 'wb')
for e in range(N):
    for t, o, dim in (g, u, d):
        n = dim[0] * dim[1] // 256 * BLK[t]; f.seek(base + o + e * n); b = f.read(n); assert len(b) == n; out.write(b)
    out.write(b'\0' * (-out.tell() % 64))
print(f'layer {l}: gate/up {NAME[g[0]]}, down {NAME[d[0]]}, {N} experts -> {sys.argv[2]}')
