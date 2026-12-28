"""Makes a case for `cutout --test`: what ComfyUI's BiRefNet says about a picture. Run it with ComfyUI's Python.

python tests/cutout_reference.py COMFYUI_FOLDER birefnet.safetensors picture.png case.safetensors
"""
import os, sys
comfy_at, model, picture, out = (os.path.abspath(a) for a in sys.argv[1:5]); sys.argv = sys.argv[:1]; sys.path.insert(0, comfy_at)
import numpy as np, torch
import comfy.bg_removal_model as removal
from PIL import Image
from safetensors.torch import save_file

rgb = torch.from_numpy(np.asarray(Image.open(picture).convert("RGB").resize((1024, 1024), Image.BICUBIC)).copy())
m = removal.load(model); import comfy.model_management as mm; mm.load_model_gpu(m.patcher)
x = (rgb.float() / 255 - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])  # the authors' normalization, which ComfyUI leaves out
with torch.inference_mode(): want = m.model(pixel_values=x.permute(2, 0, 1)[None].to(m.load_device))
print("in", m.dtype, "on", m.load_device); save_file({"rgb": rgb.float(), "want": want[0, 0].float().cpu().contiguous()}, out)
