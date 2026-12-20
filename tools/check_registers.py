"""Fails if a built program holds a kernel compiled for anything but 128 registers per thread. Larger modes have crashed the A770M."""
import re, sys
found = set(re.findall(rb'grf_count:\s+(\d+)', open(sys.argv[1], 'rb').read()))
if found != {b'128'}: sys.exit(f'{sys.argv[1]}: kernels use {sorted(int(x) for x in found) or "unknown"} registers per thread, only 128 is allowed')
