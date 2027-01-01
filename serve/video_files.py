"""The files of the video maker, for the settings page: what LTX-2.5 needs, and whether a chosen file is the right one. Like image_files.py for pictures."""
import os, pathlib
from image_files import header

# (key, label, whether it is needed). The keys are the names of server.py's options.
PARTS = (("video_model", "Video model (LTX-2.5 distilled)", True), ("video_encoder", "Text encoder (Gemma 4 12B with LTX-2.5's projection)", True), ("video_vae", "Video VAE", True), ("video_sound_vae", "Audio VAE", True), ("video_upscaler", "Latent upscaler (x2)", True), ("video_filler", "FILM, which fills in frames (optional; works without the others, too)", False))
FOLDERS = {}
KINDS = {"ltx-2.5": "LTX-2.5"}
NAMES = {"video_model": "a video model", "video_encoder": "LTX-2.5's text encoder", "video_vae": "LTX-2.5's video VAE", "video_sound_vae": "LTX's audio VAE", "video_upscaler": "LTX's latent upscaler", "video_filler": "FILM"}


def role(h):
    """(part, what is wrong with it or None) of a header; None if it is none that is known."""
    ends = lambda s: next((h[k] for k in h if k.endswith(s)), None)
    if ends("transformer_blocks.0.video_to_audio_attn.to_k.weight"):
        w = ends("transformer_blocks.47.ff.net.2.weight")
        if not w or ends("transformer_blocks.48.ff.net.2.weight"): return "video_model", "this model has another size than LTX-2.5's 48 blocks"
        if not ends("video_embeddings_connector.transformer_1d_blocks.7.attn1.to_v.weight"): return "video_model", "the text connectors are missing in this file: it is not LTX-2.5, or only a part of it"
        return "video_model", None if w[0] == "I8" and ends("transformer_blocks.47.ff.net.2.weight_scale") else "this LTX-2.5 is not in int8: the engine needs the int8 convrot file"
    if ends("embed_tokens.weight"):
        if not ends("text_embedding_projection.video_aggregate_embed.weight"): return "video_encoder", "this language model has no projection for LTX-2.5: the file is called gemma4-12b-with-proj-ltx-2.5"
        w = ends("layers.47.mlp.up_proj.weight")
        if not w or not ends("tokenizer_json"): return "video_encoder", "parts of the text encoder are missing in this file"
        return "video_encoder", None if w[0] == "I8" and ends("layers.47.mlp.up_proj.weight_scale") else "this text encoder is not in int8: the engine needs the int8 convrot file"
    if c := h.get("predict_flow._predictor._convs.0.conv.weight"): return "video_filler", None if c[1] == (256, 1920, 3, 3) and "extract.extract_sublevels.convs.3.1.conv.weight" in h and h.get("fuse.output_conv.weight", (0, 0))[1] == (3, 64, 1, 1) else "this FILM has an unexpected size: the engine needs film_net_fp16"
    if ends("vocoder.conv_post.weight"): return "video_sound_vae", None
    if ends("decoder.diff_blocks.0.attn.qkv.weight"): return "video_vae", None if ends("encoder.conv_in.conv.weight") else "the encoder, which reads start pictures, is missing in this file"
    if ends("per_channel_statistics.mean-of-means"): return "video_vae", "this VAE belongs to an earlier LTX: the engine needs LTX-2.5's"
    if (c := ends("initial_conv.weight")) and ends("post_upsample_res_blocks.3.norm2.weight"): return "video_upscaler", None if c[1][:2] == (1024, 128) and ends("upsampler.0.weight") and ends("upsampler.0.weight")[1][0] == 4096 else "this is another upscaler: the engine needs the spatial one, x2"
    return None, None


def wrong(key, path, kind="ltx-2.5"):
    """What is wrong with `path` as this part of the model, in words for the page; None if it fits."""
    p = pathlib.Path(os.path.expandvars(str(path)))
    if not p.is_absolute(): return "give the whole path, starting with the drive"
    if not p.is_file(): return "this is a folder, not a file" if p.is_dir() else "there is no such file"
    try: part, why = role(header(p))
    except ValueError as x: return str(x)
    if part is None: return f"this file is not {NAMES[key]}"
    if part != key: return f"this file is {NAMES[part]}, not {NAMES[key]}"
    return why
