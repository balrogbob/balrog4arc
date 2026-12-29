# balrog4arc design

An inference engine for Intel Arc A770M / A770 16 GB, built as one module per model quant.
Qwen3.6-35B-A3B and Qwen4-35B-A3B run today, with seven other models (docs/FULL_README.md, "Models"). Qwen4 was the main target.
Blueprint: [qwen4_fast](https://github.com/chenwainuo/qwen4_fast) (Apache-2.0, read at commit `d0e0fcf`).
Licensed under Apache-2.0. Everything we take or learn from other projects is listed in `third_party/NOTICE.txt`.

## Measured on this machine (i7-12700H, A770M, driver 32.0.101.8626, Windows 10)

From `probe/probe.cpp`; raw output in `probe/results-a770m.txt`.

| What | Result | Consequence |
|---|---|---|
| 4-bit matvec, random weights | 392 GB/s | Decode can run near memory speed, with 4-bit unpacking included |
| XMX int8 | 59-69 TMAC/s | About twice bf16, so prefill should use int8 |
| XMX bf16 / fp16 | 30-33 TMAC/s | For tensors that need the precision |
| Chained tiny kernel | 3.9 us each | 800 per token would cost about 3 ms |
| Submit and wait | 46-53 us | Wait once per step, never per layer |
| 72-byte rows from system RAM, 8 tokens | 65 us | The n-gram (PLE) table can stay in RAM |
| Host to VRAM | 11.5 GB/s | One 1.1 MiB expert costs about 0.15 ms |
| Free VRAM with the desktop running | 13.58 of 15.56 GiB | The tightest constraint |
| Single 5 GiB allocation | Works only with the relaxed-limit flag | Use 1 GiB arenas (see below) |

The matvec is a synthetic Q4_0-style layout. Real expert formats are measured below.

## Expert kernels (milestone 1)

The "IQ3_XXS" file is a mix. Of the 40 main layers, 18 use IQ3_S for gate/up, 9 IQ2_S, 5 IQ2_XXS, 4 IQ2_XS,
3 IQ3_XXS and 1 IQ1_M. `src/kernels_moe.hpp` covers all of these except IQ1_M, plus the extra MTP
layer's Q4_K, which the dense-format expert kernels below cover.

- **Correct:** random weights in five formats, and 16 real IQ2_S experts from Qwen3.6-35B-A3B, match a
  scalar CPU reference. No int8 value differs; output error is below 1e-7 of the summed magnitudes.
- **Memory:** 0 of 16 kernels use private or spill memory. Ask the driver for this, as `bench_moe`
  does: the compiler log does not mention arrays that fall back to private memory, which cost 3x here.
- **Speed:** IQ3_S takes 2.9-3.0 ms per token for 40 layers (145-152 GB/s). Smaller formats take 2.3-2.7 ms.
  Logs: `results-moe-a770m.txt`. Runs vary by several percent.
- **The 250 GB/s target was missed, and was set too high.** Merely reading one layer's gate/up weights
  takes 27 us (266 GB/s), because each kernel has 8-9 us of startup. The kernel takes about 43 us.
- **Tried and rejected** (`src/diag_ablate.cpp`, `src/diag_latency.cpp`): prefetching, loading rows first,
  a pre-signed codebook, a codebook in local memory, and splitting gate and up across threads.
  Lookups cost about 6 us of the 43, signs about 3.

## Loader and VRAM (milestone 2)

`src/gguf.hpp`, `src/arena.hpp`, `src/loader.hpp`; test tool `src/load_model.cpp`.

- **Windows spills silently.** With 12.4 GiB requested, it moved a whole 3.75 GiB arena to system RAM with no
  error, and experts ran 5x slower. In 1 GiB arenas the same total stayed in VRAM. The loader uses 1 GiB
  arenas and refuses to start if free VRAM does not fall by the amount allocated.
- **Tested:** Qwen3.6-35B-A3B loads at a 12.45 GiB budget with every byte verified, and kernels match the CPU
  with experts split across VRAM and RAM. Seven kinds of bad request are refused with the GPU still working.
- **Cost of an expert in system RAM:** about 90-150 us each time one is used. Qwen3.6 has no usage profile, so about 16%
  of its experts are placed in RAM blindly. With even use that is about 50 per token, or 7 ms: measure a profile for it.
- **Read files in large blocks.** 128 KiB reads were 5x slower than 8 MiB reads from a cold C: drive.
- **Not covered:** the n-gram table and Qwen4 itself.

## Dense kernels and the Qwen3.6 formats

`src/dense_formats.hpp` (layouts), `src/kernels_dense.hpp` (kernels), `src/bench_dense.cpp` (tests and timing).
Formats: Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, BF16, F32, in every matrix shape that Qwen4 and our Qwen3.6 test file use.
Experts in Q3_K, Q4_K and Q5_K are covered too, so all 40 Qwen3.6 layers now have kernels.

- **Correct:** 68 of 68 checks pass. The reference is the decoder in LM Studio's llama.cpp library, not our own code.
  Every packed format and shape was tested on real weights, including Qwen4's from the unfinished download.
  BF16 and F32 were tested on random weights only. No kernel uses private or spill memory.
- **On the loaded Qwen3.6:** all 311 packed tensors and all 40 expert layers match the CPU.
- **Speed, dense layers of one token:** Qwen4 7.2 ms for 1.79 GiB (266 GB/s); Qwen3.6 5.0 ms for 1.16 GiB.
  Qwen3.6's experts add 2.2 ms when all are in VRAM. Logs: `results-dense-a770m.txt`, `results-load-a770m.txt`.
- **Record once, replay every token.** A SYCL command graph cuts a launch from about 4 us to 2.7 us with almost no CPU
  work, and small kernels also run faster (Q8_0 2048 x 512: 7.5 to 3.9 us). Log: `results-launch-a770m.txt`.
  New expert ids go in through device memory, so the recording never changes. But the same recording takes longer to launch
  each time it runs, so each is made anew after 128 launches (`B4A_RENEW`; results-distill-a770m.txt).
- **Unexplained:** one run launched kernel by kernel took 12.0 ms for Qwen4; later ones took 8.0-8.5 ms. Recorded runs
  took 7.2-7.3 ms.
- **IQ4_XS is the slowest format** (185-199 GB/s) because of its table lookup. Fixing it would save about 0.3 ms per token.
- **Not covered:** convolutions, normalization, attention and recurrent-state maths. Those belong to milestone 3.

## Modules

A module is a DLL holding the kernels one model quant needs, and no others. IQ3_S and IQ3_XXS builds of a model are two modules.

```
build_module.bat qwen3.6-35b-a3b-apex-i-mini "path\to\model.gguf"
run.bat balrog "path\to\model.gguf" --chat -p "Hello"
```

- `tools/make_module.py` reads the GGUF header and writes `modules/<name>/config.hpp`: sizes, and the list of kernels.
  It stops if a tensor needs a kernel we do not have.
- `src/module.cpp` compiles that list with the shared engine (`src/engine.hpp`). Qwen3.6 needs 15 dense kernels and
  5 expert formats, in a 1.3 MB DLL.
- `balrog.exe` has no GPU code. It hashes the tensor names, types and shapes of a GGUF and loads the module with the same hash.
- The boundary is plain C (`src/module_api.h`), so a second module can run beside the first (planned for LFM3 omni).
- If Windows moves part of our VRAM to system RAM at startup, the module tries again with 256 MiB less (512 MiB after four tries), up to ten times.

## Qwen3.6 text generation (milestone 3, first half)

- **Tokenizer:** identical to llama.cpp on 12 difficult texts.
- **Layers:** all 40 track llama.cpp's trace on a 13-token prompt; the differences are the size of int8 rounding.
- **Text:** the first prompt gave the same 64 greedy tokens. Five other prompts, run for up to 200 tokens, each split from
  llama.cpp's CPU text at some point. So the original pass condition, matching greedy text, was met on one prompt of six.
- **Probabilities** are the better test, since one near-tie changes all later text (`balrog --kl`):

  | Compared over the same text | Mean KL | Same top token |
  |---|---|---|
  | Ours vs llama.cpp CPU, 1,023 positions | 0.0080 | 95.6% |
  | Ours vs llama.cpp CPU, 510 positions | 0.0095 | 92.5% |
  | Ours vs llama.cpp Vulkan, 510 positions | 0.0087 | 93.9% |
  | llama.cpp CPU vs llama.cpp Vulkan, 510 positions | 0.0134 | 91.6% |

  Ours is closer to Vulkan than llama.cpp's own CPU path is. Perplexity is within 0.4% of both.
  Vulkan ran with integer dot products off and six layers of experts on the CPU.
- **Speed** on four prompts that the usage profile has not seen (`results-generate-a770m.txt`): 72-81 tok/s with the
  profile, 64-67 without. Prompts were then read one token at a time, at 86-96 tok/s; see "Reading prompts".
- **The profile** comes from ten generated answers of 900 tokens. It cuts experts read from RAM from 23-30 per token to 3-16.
- **Not tested:** answers longer than 900 tokens, comparison with a reference engine beyond 3,200 tokens of context, and recovery from a lost device.

## Reading prompts (`kernels_batch.hpp`, `Engine::bulk`)

Batches of up to 8,192 tokens, though more than 2,048 only helps models with many experts in system RAM; speeds are in `results-prefill-a770m.txt` and docs/FULL_README.md. The last 1 to 32 tokens go through the 4-token
path, which also gives the prediction. Mean KL is 0.0090 over 510 positions and 0.0083 over 1,023, against 0.0088 and 0.0084 before.

What made it fast, in the order it was found:

| Step | Effect |
|---|---|
| First version: each thread unpacks its own weights and gathers activations | 500 tok/s on a short prompt, matrix work at 1.6 TMAC/s |
| Weights unpacked once per work-group into local memory | Alone, little or no gain |
| Activations stored in the XMX layout, 8 tokens together, so they load as whole blocks | 11.5 TMAC/s, 1,280 tok/s |
| Attention threads cut from 32 to 16 tokens, to fit 128 registers | 272 to 354 tok/s after 95K tokens |
| Cache rows copied to local memory once for all 64 tokens of a group | 354 to 424 tok/s there |

- **fp16 or bf16 for the attention values:** same speed. fp16 was closer to llama.cpp in both comparisons (KL 0.0090 against 0.0098, and
  0.0082 against 0.0085), so it is the default. `B4A_BF16=1` selects bf16.
- **All launches with local memory go through `launch_esimd`**, which checks group size and local memory when compiling.
  `tools/check_registers.py` fails the build if a kernel uses anything but 128 registers.
- `B4A_PROF=1` prints the time of each stage.

## Long context

Full attention layers are the only ones whose memory grows. Qwen3.6 has 10 of them and reads its whole history for every token.

### Cache formats (`--kv keys/values`)

KL is against llama.cpp's fp16 cache over 6,141 positions (three texts of 4,096 tokens). Sizes are for Qwen3.6. Speed is with blank rows and fixed experts, the slowest case. "Recall, spread" is an older test:
24 facts in 4.8K tokens, spread with gaps over 262K positions. "Recall, full" is 48 facts in 247,122 tokens that really fill the window.

| Format | GiB at 262K | Mean KL | Same top token | ms per token at 261K | Recall, spread | Recall, full |
|---|---|---|---|---|---|---|
| int8 (default) | 2.6 | 0.0092 | 95.8% | 31.2 | 24 of 24 | not run |
| int8/int4 | 2.0 | 0.0151 | 94.7% | not run | not run | not run |
| int4 | 1.3 | 0.0225 | 93.7% | 27.3 | not run | not run |
| tq4 | 1.3 | 0.0143 | 95.1% | 27.2 | 21 of 24 | not run |
| tq4/tq3 | 1.1 | 0.0222 | 93.5% | not run | not run | not run |
| tq3 | 1.0 | 0.0297 | 92.1% | 25.4 | not run | not run |
| tq4/tq2 | 1.0 | 0.0469 | 90.8% | 25.6 | not run | 48 of 48 |
| tq3/tq2 | 0.8 | 0.0537 | 90.1% | not run | 14 of 24 | not run |
| tq2 | 0.7 | 0.0765 | 88.4% | 23.0 | 6 of 24 | 48 of 48 |

- **tq4 costs the same memory as int4, is as fast, and is more exact.** tq3 and tq4/tq2 are the same size too, and tq3 is the better of those: coarse values
  hurt more than coarse keys.
- The llama-cpp-turboquant fork's turbo2 scored KL 0.070 on an earlier text of 1,023 positions, where our tq2 scored 0.091; it keeps the values of 4 layers in q8_0.
- **No loops:** int8, tq4, tq3/tq2 and tq2 each wrote four greedy answers of 3,000 tokens without one.
- **Really filled with 35,544 tokens,** int8 and tq2 both recalled 24 of 24. The spread test leaves gaps between positions, so it is
  not the same as a full window. See the last column for that.
- **One read for all heads (`kernels_team.hpp`).** 4 to 12 query heads share one key head. The first kernel gave each head its own thread, so every cached row was
  read and unpacked that often for each token, and tq4 took 47 ms per token at 261K. Now 8 queries (heads, times the tokens of a draft) go through the cache
  together: one XMX instruction multiplies 8 rows by 8 queries. A second step lists the rows that count, a third reads only their values. In attention alone that is 1.3 to 5
  times faster at 131K rows (`bench_kv`), most with drafts and rotated formats. In a short cache the older kernel wins, so it stays; `team_from` holds the measured limits. The scores live in
  the memory for reading prompts, which is idle while writing, so this costs no VRAM. `B4A_TEAM=0` turns it off.
- **Which rows count:** those with at least 1e-9 of the largest weight. 1e-7 was too coarse: 100,000 rows just under it are 1% of the sum.
- Classic block formats (q8_0, q6_K, q4_K, iq4_xs) are left out by judgement, not measurement: int8 covers q8_0, and
  the k- and i-quants need a costly search for each new row.

### Positions past 262K

YaRN, with llama.cpp's formula: KL 0.0090 against llama.cpp at 4x. Spread over 1M positions, int8 recalled 23 of 24 with
scaling and 1 of 24 without. Angles are computed in double precision. Qwen4 is trained for 1M and needs no scaling.

### Sharing VRAM between experts and cache

**Cache wins.** In every sweep, more cache in VRAM was faster, even when it pushed thousands of experts out: every cached row is read
for every token, while the coldest experts are rarely used. So the engine keeps the whole cache in VRAM, and only what cannot fit
goes to system RAM. `--kv-in-vram` overrides this.
Cache in system RAM is memory the GPU reads directly, and shares its limit with the experts there: 13/32 of the RAM (`most_shared` in
loader.hpp), because 32 GiB of 64 reset the driver. A longer context is refused before anything is allocated.

**Unused cache is lent to experts.** The cache keeps its final address from the start. The hottest experts that missed a permanent place
lodge in its empty rows and leave when the context reaches them, which takes one pointer write because each keeps a copy in RAM.
Scores are identical with and without. In a 262K window, ms per token (blank rows, all read):

| Tokens cached | Fixed placement | Lodging | Lodging, finer attention buckets |
|---|---|---|---|
| 0 | 15.7 | 12.7 | - |
| 32K | 19.4 | 16.6 | 16.0 |
| 131K | 33.2 | 31.0 | 24.3 |
| 197K | 35.4 | 33.9 | 30.1 |
| 262K | 35.9 | 36.3 | 35.8 |

With 1M cached, all in VRAM: int8 7.5 tok/s, int8/int4 9.0, tq2 9.9. With only 32K in VRAM, int8 gave 0.8.
Limit: experts move out as the context grows, but their ranking comes from the profile and does not adapt to the conversation.

## Qwen4 files (checked; running since 2026-12-20, see results-qwen4-a770m.txt)

| File | What is in it |
|---|---|
| IQ3_XXS main file, 14.5 GiB | Complete. 911 of 912 tensors; the missing one is the n-gram table. Layer 1 has IQ1_M experts, which need a new kernel |
| PLE-Q8_0, 20.3 GiB | Complete n-gram table, 160,003,086 rows of 128. Same hash constants as the main file |
| mmproj BF16 | Complete vision encoder, 27 layers |
| dflash2 pack | 5-layer DFlash2 drafter in q4_0, taps layers 19, 23, 27, 31 and 35. Text header, easy to load |
| MTP.strata | One MoE layer in Strata's container. Its experts use a 2-bit codebook; Strata's `sk_codecs.hpp` may decode it (not tried) |
| Loop.safetensors | Runs layers 12-27 in extra passes, with a LoRA for each of two passes and a mixer per layer, then LoRAs on layers 28-39. Optional mode, later |

Still to build: n-gram table, hyper-connections, sparse attention with its indexer, IQ1_M, the fused qkv/gate tensors.

**The Qwen3.8 Distill MTP is Qwen3.6's.** Its 9 unquantized tensors are bit-identical to Qwen's release, and two quantized ones differ
by about their rounding (2-8%). Of our qwen35moe files, only that sidecar has an MTP layer.

## Other models planned

| Model | What it needs beyond Qwen3.6 |
|---|---|
| Qwen3.8-35B-A3B-Distill-APEX | Same shape. Q3_K expert output in the Mini file, other formats in I-Quality; MTP drafter |
| Qwen3.8-27B-ASCII-Condensed, Swift-1.5-Qwen3.8-27B | Dense kernels for widths 5120, 6144 and 17408; low-bit dense formats; DFlash2 / MTP |
| Ternary-Bonsai-2.5-27B-Loop4 | **Runs**, with a DFlash2 drafter (results-loop4-a770m.txt) |
| Ternary-Bonsai-2-27B | Same code, its own module: it has 64 layers |
| LFM3-2B-Omni | A different architecture, loaded beside another model. Later |

**Ternary models.** Both Bonsai files use the Qwen3.6 layer plan with a plain feed-forward layer. Loop4 has 68 layers: 32-35 are a second pass of
28-31. Their norms and ffn_gate match in the first MiB compared, ffn_down differs. PTQ1_0 packs five weights in a byte; we store both formats with 2
bits, which the matrix units accept directly. One token's matrices take 26.4 ms (Loop4, 7.2 GB) and eight tokens together 28.4 ms, so drafting
and prompt reading can share one kernel. Measurements: results-ternary-a770m.txt.

**DFlash2 on Loop4** (draft_flash.hpp). The drafter reads the inputs of layers 6, 20, 34, 48 and 62 of a 64-layer model; from 32 on we add 4 for
the loop. Its 129,006 tokens are matched to Bonsai's 248,320 by text. Its weights are kept in int8, 1.9 GiB, in six blocks because one
allocation may not exceed 1 GiB here. A round costs about 10 ms to draft and 45 ms to check, against 33 ms for a plain token, so a round has to
get about 0.7 drafts right to pay. The engine keeps a running average and rests for 24 tokens when it falls below that.

**On the CPU:** src/cpu_kernels.hpp has matrix products for 11 formats, adapted in part from ik_llama.cpp and checked by src/bench_cpu.cpp
(AVX2, and VNNI where the CPU has it). Flash Next and Swift use them for the experts that are not in VRAM (src/cpu_experts.hpp), read straight from the card's layout or the file's. Running
whole models without a GPU is the next use.

**CPU experts, an option to test:** ik_llama.cpp has AVX2 kernels for our expert formats. An expert read from RAM costs the GPU
90-150 us, and a handoff to the CPU about 50 us. With the profile only 3-16 such reads remain per token, so the gain is
small for Qwen3.6 at short context. It matters more when a long context pushes thousands of experts out.

## Hy4 Flash and Ling 3.2 Air (`.strata` files)

Both are Strata's 96 GB packs: 512 experts in each of 40 or 41 layers, about 80 GB of them, in files of Strata's own format. `gguf.hpp` reads that format as if it were a GGUF: the header is JSON packed with Zstandard (`zstd.hpp`, `json.hpp`), and holds the tokenizer, the chat template and the configuration.

- **Number formats:** S3_K to S8_K. 256 weights share a 16-bit scale, every 64 of them have a second one of a byte. They are packed for the matrix units like the formats of GGUF files (`mixed_format.hpp`).
- **Shared base** (`engine_strata.hpp`): loading, working memory, running the experts, checkpoints, sessions. `engine_hy4.hpp` and `engine_ling.hpp` add what differs. Passes are not recorded, because every layer has to wait for its router's choice anyway.
- **Hy4 Flash:** attention over compressed rows of 512 values, in most layers over a window; an index over blocks of the past for the others; 16 experts per token; an n-gram memory (`engram.hpp`) in a second file.
- **Ling 3.2 Air:** 35 recurrent layers and every sixth one with attention over compressed rows. 8 experts per token, from the best 4 of 8 groups. Before and after the experts' narrow middle, values go through a Hadamard transform of 128.

**Where the experts are** (`expert_store.hpp`), from fast to slow:

1. The most used stay in VRAM. The file ranks them; a measured profile can replace the ranking.
2. Guests: places in VRAM where an expert that was needed stays until others push it out.
3. RAM that the card can read, up to what the driver bears (`most_shared()`).
4. Ordinary RAM, as much as is free beyond the reserve. With 128 GB, no expert is left for the next step.
5. The file. Windows keeps what was read lately.

**An expert in RAM** either goes to the card or is computed on the CPU where it lies (`cpu_strata.hpp`, AVX2 or VNNI). Each layer splits them so that both end at the same time: the bus carries 9 GB/s, the CPU's rate is measured as it runs. The card gets those that the most tokens want, and among equals those wanted last, because they stay there as guests.

**Attention over a long past** (Ling, `kernels_ling.hpp`): each stretch of the cache is read once for all 32 heads, scores and weights are laid out so that the next step loads a block at a time, and threads share the rows. A group that reserves shared local memory keeps others off its core, so groups of one thread reserve none: that alone made a step ten times faster.

**The CPU rounds differently from the card.** Without the CPU's share (`B4A_CPU_EXPERTS=0`) both models repeat exactly; with it, the same request can give another text, as with Flash Next. Against the reference, Ling's KL is 0.007 without and 0.017 with it.

**To measure without enough RAM:** `B4A_ROUTES_SAVE=file` records what the routers choose, `B4A_ROUTES=file` runs the same choices again, and `B4A_PRETEND_RAM=1` lets experts that are only in the file use the bytes of others that are in RAM. Work and memory traffic are then those of a PC with enough RAM; the text is nonsense.

## Decisions

1. **SYCL on Level Zero, not Vulkan.** llama.cpp disables Vulkan matrix units on Alchemist under
   Windows because Intel's driver fails its correctness tests. SYCL's int8, fp16 and bf16 paths
   returned correct results in the probe.
2. **int8 activations against quantized weights.** bf16 weights would need about 70 GB.
   XMX handles prefill and batched verify (fixed 8-row tiles); dot-product instructions handle
   single-token decode.
3. **Fuse until registers spill, then stop.** Alchemist has 128 registers per thread. qwen4_fast uses
   fused stages rather than one giant kernel. Target 5-8 kernels per layer, recorded once and replayed.
4. **No allocation after startup.** Reserve arenas once, keep at least 512 MiB of measured free VRAM,
   and reduce resident experts if that does not fit. No device was lost in testing, but only a long
   run with the full engine will prove it.
5. **Compile ahead of time** for `dg2-g10`, the chip in both the A770M and A770.

## Memory plan (IQ3_XXS)

| Item | Size | Location |
|---|---|---|
| Dense weights | 1.78 GiB | VRAM |
| 10,240 experts | 11.28 GiB | VRAM, hottest first |
| DFlash2 drafter | 0.39 GiB | VRAM |
| KV cache, recurrent state, scratch | 1 GiB reserved, to be measured | VRAM |
| Token embeddings | 0.95 GiB | System RAM |
| n-gram (PLE) table, Q8_0 | about 20 GiB | System RAM, or SSD with a RAM cache |

The VRAM items need about 14.5 GiB before the reserve.

The desktop runs on the Arc and stays there: this machine's HDMI and DisplayPort outputs are both wired to it,
and the Iris Xe is disabled. (USB-C/Thunderbolt display output is untested.) So about 2-2.5 GiB of VRAM is not
ours, and the least-used experts live in system RAM. Closing GPU-heavy apps before loading helps.
A headless A770 should hold every expert.

At the 12.45 GiB budget, about 17% of experts go to system RAM. By qwen4_fast's usage profile those are only 0.5%
of uses, or 1.5 per token: roughly 0.2 ms. That profile comes from their workload, so ours may differ.

## Expected speed

Each token reads about 2.2 GB of weights, so memory speed alone caps plain decode near 180 tok/s.
Real engines land well below that. qwen4_fast reports these on 16 GB NVIDIA cards:

| Card | Plain decode | With drafting |
|---|---|---|
| RTX 5060 Ti | 106 tok/s | 402 tok/s |
| RTX 3060 (12 GB, split) | 55 tok/s | 178 tok/s |

Goal: beat 60 tok/s plain and 150 tok/s with drafting. These are goals, not predictions.

## Server

`serve/server.py` is the web server. It starts `balrog.exe --serve` (src/serve.hpp) and talks to it over pipes: commands in, one JSON line per
event out. Two processes, so that a GPU failure leaves the page up to report it.

- **Going back.** KV rows are only ever added, so rewinding them is free. The recurrent layers' state is not: a checkpoint copies it to
  system RAM (about 80 MB). Checkpoints are made where later prompts tend to part from this one: at the first message after the system
  prompt, and at the reply to come, because the chat template rewrites a reply's thinking afterwards.
- **Putting aside.** When another conversation needs the context and more than 4,096 tokens would be lost, all of it goes to system RAM,
  cache rows included (about 1.2 GB at 100K tokens, int8), and comes back when a prompt continues it.
- **Drafting with sampling.** `propose` returns the scores after every drafted token. The host picks each token from its scores and keeps
  a draft only if it is the token picked. That is the same distribution as without drafting.
- **Control tokens in messages.** A file that contains `<|im_end|>` must not end the turn. The server marks such text, and the tokenizer
  then treats it as ordinary characters.
- **Swapping.** One queue for all models, because the GPU does one reply at a time. The model used longest ago goes first. A conversation is
  saved with its cache rows, its first checkpoint and its last three (src/keep.hpp). The tokens of all saved conversations are read when a
  model starts, so finding the best match needs no large reads. A file counts only for the same model, cache format and context size.
- **Tool calls** are parsed from the model's XML as it streams. A call that is cut off is never passed on as a call.

## Images

`bin/vision_qwen.dll` (src/vision_qwen.cpp) turns pixels into rows that take the place of token embeddings. The host loads it before the model,
so the model sizes itself around the 0.21 GiB it keeps.

- **Precision.** Matrices, queries and keys are fp16. With bf16 one token of a test photo had a cosine of 0.72 against the reference, because
  attention scores reach 70 and bf16 keeps 8 bits. The softmax weights are bf16: they span more than fp16 can hold.
- **Checked** against a numpy version of the same graph, which matches llama.cpp's CPU output. Seven images: mean cosine 0.9988 or better. The
  worst single token is 0.81 (Qwen3.6, photo). Noise of a tenth of a colour step moves that same token in the reference too.
- **Cache.** Each row gets an id made from the image's content, above all token ids. Matching, checkpoints and saved files then work unchanged.
- **Positions.** An image's rows share one time and differ in row and column; text after it goes on from the longer side (M-RoPE).
- **A trap.** Choosing registers at run time in a loop around `dpas` gave wrong results without any error. Those loops are now unrolled.

## Milestones

Each one has a pass condition. Speed is not claimed without a saved log.

1. **Expert kernels. Done except IQ1_M**, which one layer needs. Correctness and spill conditions passed;
   the 250 GB/s condition did not (see above). Accepted because experts now cost about 3 ms of the
   16.7 ms per token that 60 tok/s allows.
2. **Loader and arenas. Done on Qwen3.6 and Qwen4.** Qwen4 fits 128K of int8 cache and its drafter in 13.67 GiB, with 117 of 10,240 experts in RAM.
3. **Correct plain decode. Done on Qwen3.6**, judged by probabilities rather than exact text (see above). **Qwen4: done the same
   way**, against llama.cpp's CPU build: KL 0.025-0.056 up to 4,096 tokens, perplexity 3.39 against 3.37. The golden token IDs were
   not used; llama.cpp's probabilities are a stricter check.
4. **Fast plain decode.** Pass: over 60 tok/s. **Qwen3.6 passes at 72-81. Qwen4 fails at 44** (76-79 on code with its own MTP layer and 3 drafts). A pass of one
   token sums to about 19 ms in its parts and takes 22-23 ms whole: each of its ~1,000 small kernels costs at least 5 us on the GPU.
   Fusing the SiLU, up matrix and stream mix of the hyper-connections into one kernel gained 5%; splitting the graph, fusing matrices
   that share an input, and a wider norm did not help (results-qwen4-a770m.txt).
5. **XMX prefill. Built.** Accuracy matches the 4-token path, and it is 7x faster over 126K tokens. The llama.cpp speed on this
   machine is not logged yet, so the original pass condition is open.
6. **DFlash2 drafting. Built for Bonsai Loop4**, 48% faster over seven prompts. Pass: token-for-token identical to plain greedy decode.
   Five of seven are; the other two part at a near-tie that batch size alone also flips. **Qwen4 with its DFlash2 pack: identical
   text with and without drafts** on both test prompts; 150 tok/s with drafting was not reached.
7. **Server. Built** (serve/), with a chat page and a monitor. Pass condition set afterwards: a coding tool finishes a real task with it.
   opencode did, twice (results-server-a770m.txt).

## Open risks

- **Never force 256 registers per thread on the A770M.** On 2026-12-20 a test build of the prompt attention kernel, compiled with
  `-Xs "-device dg2-g10 -options -ze-opt-large-register-file"`, hung the GPU. Windows reset the driver twice (event 4101) and the
  computer locked up; running it again crashed it at once. The same kernels with the normal 128 registers ran without a crash. The
  exact cause is not known. `grf_size<256>` in the source asks for the same mode and was removed. Cut register use instead.
- A GPU program that dies without output may have reset the driver. Check the Windows System log before running it again.

- Weights cost about 10.5 ms per Qwen4 token (7.2 dense, 3 experts, 0.2 from RAM). 60 tok/s leaves about 6 ms for everything else.
- Qwen4 adds parts that Qwen3.6 lacks (n-gram table, hyper-connections, indexer), so a working Qwen3.6 proves only part of it.
- The A770M shares a laptop-class power budget; sustained speed may be lower than these short tests.
- Heavy CPU jobs starve this machine: a llama.cpp run on all cores crashed other programs. Run them at idle priority on 8 threads.
- Only the A770M has been tested. The desktop A770 should run the same binary.
