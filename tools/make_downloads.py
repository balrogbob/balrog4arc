"""Writes serve/downloads.json: the only files that the server may fetch, each with its repository on Hugging Face, the exact version, size and checksum.
Usage: python tools/make_downloads.py        It asks Hugging Face for the lists of files and downloads nothing else."""
import json, pathlib, urllib.request

# variable in local-paths.bat: repository, then the files it needs (the first is the one the variable names; "folder/": the variable names that folder), and what else belongs in there
SPEECH = ("config.json", "model.safetensors", "vocab.json", "merges.txt", "tokenizer_config.json", "speech_tokenizer/config.json", "speech_tokenizer/model.safetensors")
FILES = {
    "MUSE": ("Xylolabs/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF", "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"),
    "MUSE_DFLASH": ("Xylolabs/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF", "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"),
    "MUSE_VISION": ("Xylolabs/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF", "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"),
    "QWEN36_REAP50": ("anik-jha/Qwen3.6-35B-A3B-coding-reap50-GGUF", "qwen36-reap50-Q4_K_M-imat.gguf"),
    "QWEN3_CODER_NEXT": ("mradermacher/Qwen3-Coder-Next-REAM-GGUF", "Qwen3-Coder-Next-REAM.Q4_K_S.gguf"),
    "QWEN3_CODER_REAP192": ("ch2oma/qwen3-coder-next-reap192-uncensored", "gguf/qwen3-coder-next-reap192-uncensored-IQ4_XS.gguf"),
    "QWEN36": ("mudler/Qwen3.6-35B-A3B-APEX-GGUF", "Qwen3.6-35B-A3B-APEX-I-Mini.gguf"),
    "QWEN36_VISION": ("mudler/Qwen3.6-35B-A3B-APEX-GGUF", "mmproj.gguf"),
    "QWEN36_MTP": ("MrFuzzihead/Qwen3.8-35B-A3B-Distill-APEX-GGUF", "MTP/mtp-Qwen3.8-35B-A3B-Distill-Q4_K_M.gguf"),
    "DISTILL38": ("MrFuzzihead/Qwen3.8-35B-A3B-Distill-APEX-GGUF", "Qwen3.8-35B-A3B-Distill-APEX-Mini.gguf"),
    "DISTILL38_QUALITY": ("MrFuzzihead/Qwen3.8-35B-A3B-Distill-APEX-GGUF", "Qwen3.8-35B-A3B-Distill-APEX-I-Quality.gguf"),
    "DISTILL38_VISION": ("MrFuzzihead/Qwen3.8-35B-A3B-Distill-APEX-GGUF", "mmproj/mmproj-BF16.gguf"),
    "QWEN4": ("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", ("strata-engine/Qwen4-35B-A3B-Strata", "Qwen4-35B-A3B-PLE-Q8_0.gguf")),
    "QWEN4_VISION": ("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "mmproj-Qwen4-35B-A3B-BF16.gguf"),
    "QWEN4_LOOP": ("strata-engine/Qwen4-35B-A3B-Strata", "Qwen4-35B-A3B-Loop.safetensors"),
    "QWEN4_COMPACT": ("strata-engine/Qwen4-35B-A3B-Strata", "Qwen4-35B-A3B-Compact.strata", "Qwen4-35B-A3B-PLE-Q8_0.gguf"),
    "PUPS": ("DogukanUrker/Pack-of-Pups-PTQ1_S-GGUF", "pack-of-pups-PTQ1_S.gguf"),
    "LOOP4": ("AtomicChat/Ternary-Bonsai-2.5-27B-Loop4-GGUF", "Ternary-Bonsai-2.5-27B-Loop4-PTQ1_0.gguf"),
    "LOOP4_VISION": ("prism-ml/Ternary-Bonsai-2.5-27B-GGUF", "Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf"),
    "LOOP4_DFLASH": ("troed/Qwen3.8-27B-ASCII-Condensed", "Qwen3.8-27B-ASCII-Condensed-DFlash2-Q2_K_S-MIX.gguf"),
    "CONDENSED": ("troed/Qwen3.8-27B-ASCII-Condensed", "Qwen3.8-27B-ASCII-Condensed-IQ4_XS-3.84bpw.gguf"),
    "SWIFT_UNC": ("hotdogs/Ternary-Bonsai-2-27B-Uncensored-Heretic-swift_unc", "Ternary-Bonsai-2-27B-Uncensored-Heretic-swift_unc-PQ2_0.gguf"),
    "SWIFT_UNC_VISION": ("hotdogs/Ternary-Bonsai-2-27B-Uncensored-Heretic-swift_unc", "Ternary-Bonsai-2-27B-mmproj-BF16.gguf"),
    "SWIFT15": ("ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF", "Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"),
    "SMOLSWARM": ("mradermacher/SmolSwarm-9B-i1-GGUF", "SmolSwarm-9B.i1-Q4_K_M.gguf"),
    "SENSENOVA": ("satellitedown/SenseNova-Loop-9B-abliterated-GGUF", "SenseNova-Loop-9B-abliterated-Q4_K_M.gguf"),
    "SENSENOVA_DFLASH": ("satellitedown/SenseNova-Loop-9B-abliterated-GGUF", "SenseNova-Loop-9B-abliterated-drafter-2-Q4_K_M.gguf"),
    "MISTRAL5": ("detectivevoke/Mistral-5-Nano-Concise-GGUF", "Q4_K_M/Mistral-5-Nano-Concise-v2-Q4_K_M-00001-of-00002.gguf", "Q4_K_M/Mistral-5-Nano-Concise-v2-Q4_K_M-00002-of-00002.gguf"),
    "DEEPSEEK4": ("WaveCut/DeepSeek-V4-Flash-0731-REAM144-163B-DS4-GGUF", "ream144.gguf"),
    "HY4": ("strata-engine/Hy4-Flash-Strata", "Hy4-Flash-SQ-96.strata", "Hy4-Flash-Engram-Q8.strata"),
    "HY4_VISION": ("strata-engine/Hy4-Flash-Strata", "Hy4-Flash-Vision.strata"),
    "LING": ("strata-engine/Ling-3.2-Air-Strata", "Ling-3.2-Air-SQ-96.strata.part-aa", "Ling-3.2-Air-SQ-96.strata.part-ab"),
    "LING_VISION": ("strata-engine/Ling-3.2-Air-Strata", "Ling-3.2-Air-Vision.strata"),
    "INKLING": ("ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF", "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"),
    "INKLING_DSPARK": ("ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF", "dspark-Inkling-2-Mini-Q8_0.gguf"),
    "INKLING_VISION": ("ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF", "mmproj-Inkling-2-Mini-BF16.gguf"),
    "INKLING_TEMPLATE": ("strata-engine/Inkling-2-Mini-Strata", "chat_template.jinja"),
    "QWEN38_CODER": ("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF", "IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf", "IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00002-of-00002.gguf"),
    "QWEN38_FLASH": ("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF", "IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf", "IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf"),
    "DORY2": ("Xylolabs/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF", "NVIDIA-Nemotron-Labs-Dory2.0-4B-Q5_K_M.gguf"),
    "DORY2_ABLITERATED": ("javiermtinez/NVIDIA-Nemotron-Labs-Dory2.0-4B-abliterated-GGUF", "NVIDIA-Nemotron-Labs-Dory2.0-4B-abliterated-Q6_K.gguf"),
    "VIBETHINKER": ("mradermacher/VibeThinker-3B-i1-GGUF", "VibeThinker-3B.i1-Q5_K_M.gguf"),
    "QWEN3_SMALL": ("unsloth/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q5_K_M.gguf"),
    "QWEN3_17B": ("unsloth/Qwen3-1.7B-GGUF", "Qwen3-1.7B-Q5_K_M.gguf"),
    "QWEN25_CODER_15B": ("unsloth/Qwen2.5-Coder-1.5B-Instruct-GGUF", "Qwen2.5-Coder-1.5B-Instruct-Q5_K_M.gguf"),
    "OMNI": ("abliter8-ai/lfm3-2b-omni-abliter8-gguf", "LFM3-Omni-2B-Abliter8-Q6_K.gguf"),
    "OMNI_VISION": ("abliter8-ai/lfm3-2b-omni-abliter8-gguf", "mmproj-LFM3-Omni-2B-Abliter8-BF16.gguf"),
    "LFM_AUDIO": ("LiquidAI/LFM3-Audio-2B-GGUF", "LFM3-Audio-2B-Q4_K_M.gguf"),
    "LFM_AUDIO_ENCODER": ("LiquidAI/LFM3-Audio-2B-GGUF", "mmproj-LFM3-Audio-2B-F16.gguf"),
    "LFM_VL": ("lmstudio-community/LFM3-VL-2B-GGUF", "LFM3-VL-2B-Q6_K.gguf"),
    "LFM_VL_VISION": ("lmstudio-community/LFM3-VL-2B-GGUF", "mmproj-LFM3-VL-2B-BF16.gguf"),
    "MOSS": ("Comfy-Org/MOSS-Image", "diffusion_models/moss_image_sft_int8_convrot.safetensors"),
    "MOSS_ENCODER": ("Comfy-Org/MOSS-Image", "text_encoders/qwen3.5_9b_int8_convrot.safetensors"),
    "MOSS_VAE": ("Comfy-Org/MOSS-Image", "vae/flux2-vae.safetensors"),
    "MOSS_TOKENIZER": ("Qwen/Qwen3.5-9B", "/", "vocab.json", "merges.txt", "tokenizer_config.json"),
    "MOSS_MASK_LORA": ("yijunwang2/moss-anypaint", "moss_anypaint_rank32.safetensors"),
    "MOSS_CONTROL_LORA": ("Comfy-Org/MOSS-Image", "loras/moss_image_color_depth_control.safetensors"),
    "ANIMA": ("circlestone-labs/Anima", "split_files/diffusion_models/anima-base-v1.0.safetensors"),
    "ANIMA_ENCODER": ("circlestone-labs/Anima", "split_files/text_encoders/qwen_3_06b_base.safetensors"),
    "ANIMA_VAE": ("circlestone-labs/Anima", "split_files/vae/qwen_image_vae.safetensors"),
    "ANIMA_TOKENIZER": ("Qwen/Qwen3-0.6B-Base", "/", "vocab.json", "merges.txt", "tokenizer_config.json"),
    "ANIMA_T5_TOKENIZER": ("google-t5/t5-small", "tokenizer.json"),
    "ANIMA_CONTROLS": ("Comfy-Org/Anima-LLLite", "model_patches/", *("model_patches/anima-lllite-" + n + ".safetensors" for n in ("any-test-like-v2", "inpainting-v2", "lineart-1", "scribble-1", "depth-1", "pose-1"))),
    "ANIMA_DEPTH": ("Comfy-Org/Depth-Anything-3", "geometry_estimation/depth_anything_3_mono_large.safetensors"),
    "SEEDVR2": ("Comfy-Org/SeedVR2", "diffusion_models/seedvr2_7b_int8_convrot.safetensors"),
    "SEEDVR2_VAE": ("Comfy-Org/SeedVR2", "vae/seedvr2_ema_vae_fp16.safetensors"),
    "PIXAL3D": ("Comfy-Org/Pixal3D", "diffusion_models/pixal3d_multiview_int8_convrot.safetensors"),
    "PIXAL3D_EYES": ("Comfy-Org/Pixal3D", "clip_vision/dino_v3_L_naf_fp32.safetensors"),
    "PIXAL3D_SHAPE": ("Comfy-Org/Pixal3D", "vae/trellis_2_shape_vae_bf16.safetensors"),
    "PIXAL3D_COLOUR": ("Comfy-Org/Pixal3D", "vae/trellis_2_texture_vae_bf16.safetensors"),
    "BIREFNET": ("Comfy-Org/BiRefNet", "background_removal/birefnet.safetensors"),
    "LTX": ("Lightricks/LTX-2.5", "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"),
    "LTX_ENCODER": ("Lightricks/LTX-2.5", "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"),
    "LTX_VAE": ("Lightricks/LTX-2.5", "vae/ltx-2.5-video-vae-bf16.safetensors"),
    "LTX_SOUND_VAE": ("Lightricks/LTX-2.5", "vae/ltx-2.5-audio-vae-bf16.safetensors"),
    "LTX_UPSCALER": ("Lightricks/LTX-2.5", "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"),
    "FILM": ("Comfy-Org/frame_interpolation", "frame_interpolation/film_net_fp16.safetensors"),
    "ACE": ("ACE-Music/Ace-Step1.5", "acestep-v15-turbo/"),
    "ACE_ENCODER": ("ACE-Music/Ace-Step1.5", "Qwen3-Embedding-0.6B/"),
    "ACE_VAE": ("ACE-Music/Ace-Step1.5", "vae/"),
    "ACE_PLANNER": ("ACE-Music/Ace-Step1.5", "acestep-5Hz-lm-1.7B/"),
    "ACE_FULL": ("ACE-Music/acestep-v15-base", "/"),
    "QWEN_TTS": ("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "/", *SPEECH),
    "QWEN_TTS_DESIGN": ("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", "/", *SPEECH),
    "QWEN_TTS_CLONE": ("Qwen/Qwen3-TTS-12Hz-1.7B-Base", "/", *SPEECH),
}
# Two models that share their n-gram table lie in one folder. All others get a folder with the name of their repository.
TOGETHER = {"QWEN4": "Qwen4-35B-A3B", "QWEN4_COMPACT": "Qwen4-35B-A3B"}

# Hugging Face gives these only to people who are signed in and have accepted the terms there. The server uses no account, so the page sends them to the browser for these.
GATED = {"Lightricks/LTX-2.5"}

# What the page says beside the button for models whose license sets limits that people may not expect.
TERMS = {"circlestone-labs/Anima": {"text": "For non-commercial use of the model. Licensed by CircleStone Labs LLC under the CircleStone Labs Non-Commercial License. Built on NVIDIA Cosmos.", "link": "https://huggingface.co/circlestone-labs/Anima/blob/main/LICENSE.md"}}
TERMS["Comfy-Org/Anima-LLLite"] = TERMS["circlestone-labs/Anima"]  # the control files for it come under the same license


def ask(path): return json.load(urllib.request.urlopen(urllib.request.Request("https://huggingface.co/api/models/" + path, headers={"User-Agent": "balrog4arc"}), timeout=30))


repos, out = {}, {}


def look(repo):
    if repo not in repos:
        sha = ask(repo)["sha"]
        repos[repo] = sha, {f["path"]: f for f in ask(f"{repo}/tree/{sha}?recursive=true") if f["type"] == "file"}
    return repos[repo]


for var, (repo, *names) in FILES.items():
    there = look(repo)[1]
    folder = names[0] if names[0].endswith("/") else None
    if folder: names = names[1:] or [p for p in there if p.startswith(folder.lstrip("/")) and p.rsplit(".", 1)[-1] in ("json", "safetensors", "txt", "jinja", "pt") and not (folder == "/" and "/" in p)]
    files = []
    for r, n in (n if isinstance(n, tuple) else (repo, n) for n in names):
        sha, there = look(r)
        if n not in there: raise SystemExit(f"{var}: {r} has no {n}")
        files.append({"repo": r, "version": sha, "path": n, "size": there[n]["size"]} | ({"sha256": there[n]["lfs"]["oid"]} if "lfs" in there[n] else {}))
    out[var] = {"to": TOGETHER.get(var, repo.split("/")[1]), "files": files} | ({"folder": folder.strip("/")} if folder else {})
    if repo in GATED: out[var]["gated"] = True
    if repo in TERMS: out[var]["terms"] = TERMS[repo]
    if names[0].endswith(".part-aa"): out[var]["join"] = names[0][:-len(".part-aa")]
to = pathlib.Path(__file__).parent.parent / "serve" / "downloads.json"
to.write_text("{\n" + ",\n".join(f" {json.dumps(k)}: {json.dumps(v)}" for k, v in out.items()) + "\n}\n", "utf8")
print(len(out), "entries,", round(sum({(f["repo"], f["path"]): f["size"] for v in out.values() for f in v["files"]}.values()) / 1e9), "GB in all")
