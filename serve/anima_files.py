"""The files Anima consists of, for the settings page. The same as image_files.py, for the second family of image models."""
import image_files

FOLDERS = image_files.FOLDERS | {"controls": "control"}  # the parts are called the same, so that a request can name them the same way

PARTS = (("model", "Folder with image models (unet)", True), ("image_vae", "Folder with VAEs", True), ("loras", "Folder with LoRAs", False), ("image_encoder", "Text encoder (Qwen3-0.6B)", True),
         ("image_tokenizer", "Tokenizer folder of the text encoder", True), ("image_tokenizer2", "T5's tokenizer.json", True), ("fast_lora", "LoRA for 8 steps (turbo)", False),
         ("controls", "Folder with control files (LLLite)", False), ("depth_model", "Depth maps (Depth Anything 3, mono large)", False))
KINDS = {"anima": "Anima"}


def wrong(key, path): return image_files.wrong(key, path, "anima")
