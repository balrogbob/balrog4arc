rem Where the models are on this computer. Copy this file to local-paths.bat and edit the copy; git ignores it.
set "QWEN36=C:\models\Qwen3.6-35B-A3B-APEX-I-Mini.gguf"
set "QWEN36_MTP=C:\models\mtp-Qwen3.8-35B-A3B-Distill-Q4_K_M.gguf"
set "QWEN36_VISION=C:\models\mmproj-Qwen3.6-35B-A3B.gguf"
set "LOOP4=C:\models\Ternary-Bonsai-2.5-27B-Loop4-PTQ1_0.gguf"
set "LOOP4_DFLASH=C:\models\Qwen3.8-27B-ASCII-Condensed-DFlash2-Q2_K_S-MIX.gguf"
set "LOOP4_VISION=C:\models\mmproj-Ternary-Bonsai-2.5-27B-Loop4-BF16.gguf"
rem The omni model describes images for models without a vision encoder, hears, speaks and watches videos. Its two files:
set "OMNI=C:\models\LFM3-Omni-2B-Q6_K.gguf"
set "OMNI_VISION=C:\models\mmproj-LFM3-Omni-2B-BF16.gguf"
set "LFM_AUDIO=C:\models\LFM3-Audio-2B-Q4_K_M.gguf"
set "LFM_AUDIO_ENCODER=C:\models\mmproj-LFM3-Audio-2B-F16.gguf"
set "LFM_VL=C:\models\LFM3-VL-2B-Q6_K.gguf"
set "LFM_VL_VISION=C:\models\mmproj-LFM3-VL-2B-BF16.gguf"
set "QWEN36_REAP50=C:\models\qwen36-reap50-Q4_K_M-imat.gguf"
set "DISTILL38=C:\models\Qwen3.8-35B-A3B-Distill-APEX-Mini.gguf"
set "DISTILL38_QUALITY=C:\models\Qwen3.8-35B-A3B-Distill-APEX-I-Quality.gguf"
set "DISTILL38_VISION=C:\models\mmproj-BF16.gguf"
set "SMOLSWARM=C:\models\SmolSwarm-9B.i1-Q4_K_M.gguf"
set "SENSENOVA=C:\models\SenseNova-Loop-9B-abliterated-GGUF\SenseNova-Loop-9B-abliterated-Q4_K_M.gguf"
set "SENSENOVA_DFLASH=C:\models\SenseNova-Loop-9B-abliterated-GGUF\SenseNova-Loop-9B-abliterated-drafter-2-Q4_K_M.gguf"
set "MISTRAL5=C:\models\Mistral-5-Nano-Concise-GGUF\Mistral-5-Nano-Concise-v2-Q4_K_M-00001-of-00002.gguf"
set "DEEPSEEK4=C:\models\DeepSeek-V4-Flash-REAM144-GGUF\ream144.gguf"
set "CONDENSED=C:\models\Qwen3.8-27B-ASCII-Condensed-IQ4_XS-3.84bpw.gguf"
set "SWIFT15=C:\models\Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"
set "SWIFT_UNC=C:\models\Ternary-Bonsai-2-27B-Uncensored-Heretic-swift_unc-PQ2_0.gguf"
set "SWIFT_UNC_VISION=C:\models\Ternary-Bonsai-2-27B-mmproj-BF16.gguf"
set "INKLING=C:\models\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
set "INKLING_DSPARK=C:\models\dspark-Inkling-2-Mini-Q8_0.gguf"
set "INKLING_TEMPLATE=C:\models\chat_template.jinja"
set "INKLING_VISION=C:\models\mmproj-Inkling-2-Mini-BF16.gguf"
set "MUSE=C:\models\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
set "MUSE_DFLASH=C:\models\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
set "MUSE_VISION=C:\models\mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
rem Qwen4 needs its n-gram table (Qwen4-35B-A3B-PLE-Q8_0.gguf) in the same folder. The drafter is the pack of the Strata engine; its draft_vocab.bin goes beside it.
set "QWEN4=C:\models\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
set "QWEN4_DFLASH=C:\models\qwen4-35b-a3b-dflash2.q4_0-selq4.pack"
set "QWEN4_VISION=C:\models\mmproj-Qwen4-35B-A3B-BF16.gguf"
set "QWEN4_LOOP=C:\models\Qwen4-35B-A3B-Loop.safetensors"
set "PUPS=C:\models\pack-of-pups-PTQ1_S.gguf"
rem Qwen4 as made by Strata. It has no tokenizer: that comes from QWEN4, or from the original model's tokenizer.json (with its chat_template.jinja beside it).
set "QWEN4_COMPACT=C:\models\Qwen4-35B-A3B-Compact.strata"
rem Qwen3 Coder Next with a quarter of its experts merged away (REAM):
set "QWEN3_CODER_NEXT=C:\models\Qwen3-Coder-Next-REAM.Q4_K_S.gguf"
rem The same model with 192 of 512 experts a layer left (REAP), and without refusals:
set "QWEN3_CODER_REAP192=C:\models\qwen3-coder-next-reap192-uncensored-IQ4_XS.gguf"
set "QWEN38_CODER=C:\models\Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf"
set "SWIFT_FLASH=C:\models\Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
set "QWEN38_FLASH=C:\models\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
rem Their drafter: python tools\pack_flash_mtp.py <folder with the MTP tensors of the original checkpoint> <this file>
set "FLASH_MTP=C:\models\Qwen3.8-Flash-Next-MTP-IQ4.gguf"
rem Optional: a copy of the n-gram table (part 2 of Flash Next or the Coder, the same in all three) on a drive that is fast at small reads.
rem set "B4A_NGRAM=C:\models\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf"
set "HY4=C:\models\Hy4-Flash\Hy4-Flash-SQ-96.strata"
set "LING=C:\models\Ling-3.2-Air\Ling-3.2-Air-SQ-96.strata"
set "HY4_VISION=C:\models\Hy4-Flash\Hy4-Flash-Vision.strata"
set "LING_VISION=C:\models\Ling-3.2-Air\Ling-3.2-Air-Vision.strata"
rem MOSS-Image makes pictures from words. Both int8 files are the "int8_convrot" kind made for ComfyUI. MOSS_TOKENIZER is the folder with vocab.json, merges.txt and
rem tokenizer_config.json of Qwen3.5. MOSS_LORAS (a folder), MOSS_FAST_LORA and MOSS_FAST4_LORA (the LoRAs for 8 and
rem 4 steps) MOSS_MASK_LORA (AnyPaint's, for marked places) and MOSS_CONTROL_LORA (for color and depth maps; ANIMA_DEPTH below makes the depth maps) are optional. MOSS and MOSS_VAE can also be folders, to choose from their files for every picture. All of this can be set on the page, too: tab Image model.
set "MOSS=C:\models\moss_image_sft_int8_convrot.safetensors"
set "MOSS_ENCODER=C:\models\qwen3.5_9b_int8_convrot.safetensors"
set "MOSS_VAE=C:\models\flux2-vae.safetensors"
set "MOSS_TOKENIZER=C:\models\qwen35_tokenizer"
set "MOSS_LORAS=C:\models\loras"
set "MOSS_FAST_LORA=C:\models\loras\8-steps-dmd2-lora.safetensors"
set "MOSS_FAST4_LORA=C:\models\loras\moss_image_sft_4step_v2.0.safetensors"
set "MOSS_MASK_LORA=C:\models\loras\moss_anypaint_rank32.safetensors"
set "MOSS_CONTROL_LORA=C:\models\loras\moss_image_color_depth_control.safetensors"
rem Anima makes illustrations and anime from words. ANIMA_ENCODER is Qwen3-0.6B in bf16, ANIMA_VAE Qwen-Image's. ANIMA_TOKENIZER is the folder with vocab.json, merges.txt and
rem tokenizer_config.json of Qwen3, ANIMA_T5_TOKENIZER the tokenizer.json of T5. ANIMA_LORAS (a folder) and ANIMA_FAST_LORA (the turbo LoRA, for 8 steps) are optional,
rem and so are ANIMA_CONTROLS, a folder with control files (ControlNet-LLLite), and ANIMA_DEPTH, Depth Anything 3 (mono large), which makes depth maps of pictures and videos.
set "ANIMA=C:\models\anima-base-v1.0.safetensors"
set "ANIMA_ENCODER=C:\models\qwen_3_06b_base.safetensors"
set "ANIMA_VAE=C:\models\qwen_image_vae.safetensors"
set "ANIMA_TOKENIZER=C:\models\qwen3_tokenizer"
set "ANIMA_T5_TOKENIZER=C:\models\t5_tokenizer\tokenizer.json"
set "ANIMA_LORAS=C:\models\loras\anima"
set "ANIMA_FAST_LORA=C:\models\loras\anima\anima-turbo-lora-v0.2.safetensors"
set "ANIMA_CONTROLS=C:\models\anima-controls"
set "ANIMA_DEPTH=C:\models\depth_anything_3_mono_large.safetensors"
rem ACE-Step 1.5 makes songs. These are folders of its checkpoints; the full model (slower, better) and the planner are optional. All of this can be set on the page, too: tab Audio model.
set "ACE=C:\models\ACE-Step-1.5\acestep-v15-turbo"
set "ACE_FULL=C:\models\ACE-Step-1.5\acestep-v15-base"
set "ACE_ENCODER=C:\models\ACE-Step-1.5\Qwen3-Embedding-0.6B"
set "ACE_VAE=C:\models\ACE-Step-1.5\vae"
set "ACE_PLANNER=C:\models\ACE-Step-1.5\acestep-5Hz-lm-1.7B"
rem Qwen3-TTS speaks. These are its folders: ready-made voices, voices from a description, and voices from a recording. One is enough. The small ones (0.6B) work too. They can be set on the page, too: tab Speech model.
set "QWEN_TTS=C:\models\Qwen3-TTS-12Hz-1.7B-CustomVoice"
set "QWEN_TTS_DESIGN=C:\models\Qwen3-TTS-12Hz-1.7B-VoiceDesign"
set "QWEN_TTS_CLONE=C:\models\Qwen3-TTS-12Hz-1.7B-Base"
rem SeedVR2-7B makes pictures larger and adds the detail, up to about 4096 x 4096. The model is the "int8_convrot" file made for ComfyUI.
set "SEEDVR2=C:\models\seedvr2_7b_int8_convrot.safetensors"
set "SEEDVR2_VAE=C:\models\seedvr2_ema_vae_fp16.safetensors"
rem Pixal3D makes 3D models from pictures. The files are the ones made for ComfyUI: the multi-view model in int8, DINOv3 ViT-L with NAF, and TRELLIS.2's two decoders. They can be set on the page, too: tab 3D model.
set "PIXAL3D=C:\models\pixal3d_multiview_int8_convrot.safetensors"
set "PIXAL3D_EYES=C:\models\dino_v3_L_naf_fp32.safetensors"
set "PIXAL3D_SHAPE=C:\models\trellis_2_shape_vae_bf16.safetensors"
set "PIXAL3D_COLOUR=C:\models\trellis_2_texture_vae_bf16.safetensors"
rem Optional: BiRefNet finds the object in the pictures for Pixal3D on any background. Without it, they need a plain one.
set "BIREFNET=C:\models\birefnet.safetensors"
rem LTX-2.5 makes videos with sound. The files are the ones for ComfyUI from Lightricks/LTX-2.5: the distilled model and the text encoder in int8, the two VAEs and the spatial upscaler. They can be set on the page, too: tab Video model.
set "LTX=C:\models\ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"
set "LTX_ENCODER=C:\models\gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"
set "LTX_VAE=C:\models\ltx-2.5-video-vae-bf16.safetensors"
set "LTX_SOUND_VAE=C:\models\ltx-2.5-audio-vae-bf16.safetensors"
set "LTX_UPSCALER=C:\models\ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
rem Optional: FILM fills in frames, for LTX-2.5 and for any other video (film_net_fp16 from Comfy-Org/frame_interpolation).
set "FILM=C:\models\film_net_fp16.safetensors"
rem Runs on the graphics unit inside the processor (Iris Xe):
set "DORY2=C:\models\NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF\NVIDIA-Nemotron-Labs-Dory2.0-4B-Q5_K_M.gguf"
rem The same model without refusals:
set "DORY2_ABLITERATED=C:\models\NVIDIA-Nemotron-Labs-Dory2.0-4B-abliterated-Q6_K.gguf"
set "VIBETHINKER=C:\models\VibeThinker-3B\VibeThinker-3B.i1-Q5_K_M.gguf"
set "QWEN3_SMALL=C:\models\Qwen3-0.6B-GGUF\Qwen3-0.6B-Q5_K_M.gguf"
set "QWEN3_17B=C:\models\Qwen3-1.7B-GGUF\Qwen3-1.7B-Q5_K_M.gguf"
set "QWEN25_CODER_15B=C:\models\Qwen2.5-Coder-1.5B-GGUF\Qwen2.5-Coder-1.5B-Instruct-Q5_K_M.gguf"
rem Cloudflare's program, for --tunnel, if it is not on the PATH:
rem set "CLOUDFLARED=C:\tools\cloudflared.exe"
