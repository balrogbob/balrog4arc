"""For Python in the cage (serve/cage.py): printed lines end as the Unix tools beside it expect, not as Windows would have it."""
import sys

for s in (sys.stdout, sys.stderr):
    try: s.reconfigure(newline="\n")
    except (AttributeError, ValueError): pass
