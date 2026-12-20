"""Adds up expert usage profiles written by balrog --save-profile. Usage: python merge_profiles.py out.bin in1 in2 ..."""
import struct, sys

total = None
for p in sys.argv[2:]:
    b = open(p, 'rb').read()
    if len(b) < 8 or len(b) % 4 or b[:4] != b'Q4EP': sys.exit(f'{p}: not a profile')
    c = struct.unpack(f'<{len(b) // 4 - 1}I', b[4:])
    if total and len(c) != len(total): sys.exit(f'{p}: a profile for another model')
    total = [x + y for x, y in zip(total, c)] if total else list(c)
if not total: sys.exit(__doc__)
open(sys.argv[1], 'wb').write(b'Q4EP' + struct.pack(f'<{len(total)}I', *total))
layers, n = len(total) // 256, sum(total)
cold = sum(sum(sorted(total[l * 256:l * 256 + 256])[:24]) for l in range(layers))
print(f'{sys.argv[1]}: {n} uses in {layers} layers; the 24 least-used experts of each layer get {100 * cold / max(n, 1):.2f}% of them')
