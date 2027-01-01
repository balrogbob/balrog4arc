"""Checks the boxes of MOSS-Image's layout prompts. Needs nothing but Python. Run it in serve/."""
import json, layout


class Bad(Exception): pass


def no(rows):
    try: layout.read(rows, Bad)
    except Bad as x: return str(x)
    raise AssertionError(rows)


# the cup of the makers' own example: [176, 224, 800, 864] on 1536 x 1024 is [-288, -592, 352, 32]
cup = {"caption": " A cup ", "box": [176 / 1.536, 224 / 1.024, 800 / 1.536, 864 / 1.024]}
p = json.loads(layout.prompt(" A table ", layout.read([cup], Bad), 1536, 1024))
assert p == {"summary": {"canvas": "single", "caption": "A table"}, "items": [{"label": "object", "caption": "A cup", "bbox": [-288, -592, 352, 32]}], "bbox_coord_space": "abs_centralized", "bbox_format": "yxyx"}, p
r = layout.read([{"text": "一杯温暖\n一刻从容", "box": [900, 800, 100, -5]}, {"caption": "A knight", "kind": "character", "colors": ["#3A7D44"], "box": [0, 0, 1000, 1000]}], Bad)
t, k = json.loads(layout.prompt("x", r, 1024, 1024))["items"]
assert t["label"] == "text" and t["text"] == t["caption"] == "一杯温暖\n一刻从容" and t["bbox"] == [-512, -410, 308, 410], t
assert k == {"label": "character", "caption": "A knight", "palette": ["#3a7d44"], "bbox": [-512, -512, 512, 512]}, k
for rows in ([], {}, [1], [{"caption": "a"}], [{"caption": "a", "box": [0, 0, 1]}], [{"caption": "a", "box": [5, 5, 5, 9]}], [{"caption": "a", "box": [0, 0, True, 9]}], [{"caption": "a", "box": [0, 0, float("nan"), 9]}], [{"box": [0, 0, 9, 9]}],
             [{"caption": "a", "kind": "text", "box": [0, 0, 9, 9]}], [{"caption": "a", "kind": "cat", "box": [0, 0, 9, 9]}], [{"caption": "a", "colors": ["red"], "box": [0, 0, 9, 9]}], [cup] * 41): no(rows)
print("all right")
