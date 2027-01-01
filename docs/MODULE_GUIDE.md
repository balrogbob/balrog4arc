# Writing a module for balrog4arc

This guide is for people who want to add a model to balrog4arc. It is written for a C++ developer who has not read the code before. It covers:

1. What a module is and how the server loads it.
2. The steps to build a module for a model that already has a code path.
3. What to do when a model needs new code.
4. Hard rules for this card.
5. How to check correctness.
6. Drafters and vision encoders.
7. The server side and the files you must touch.
8. A checklist.

Read the [full README](FULL_README.md) and [DESIGN.md](../DESIGN.md) first. They explain the goals and the measurements.

Paths are relative to the repository root.

---

## 1. What a module is

A module is one DLL that holds the kernels for one model quant, and no others. Two quants of the same model are two modules. For example, an IQ3_S build and an IQ3_XXS build of one model need two modules (DESIGN.md, "Modules").

The pieces:

- **`tools/make_module.py`** reads the GGUF header. It writes `modules/<name>/config.hpp` and `modules/<name>/signature.txt`. `config.hpp` lists the model sizes and the kernel formats the file needs. The file says "Do not edit", because the script regenerates it.
- **`src/module.cpp`** is compiled once per module. It includes `config.hpp` through the macro `B4A_CONFIG`. It exports one C function, `b4a_module()`, that returns a table of function pointers (`B4aModule`, in `src/module_api.h`). Two more exports are optional, and the host looks for them by name: `b4a_ahead` (the prompt that will be read next) and `b4a_tune` (how missing experts are shared between CPU and GPU, for `--tune`; 0 when the model has no such choice). The host finds them only if the engine's functions are public: otherwise the module builds without a warning and does nothing.
- **`src/engine.hpp`** is the shared engine. It is compiled into each module with the module's `Config`. A module can name a different engine header with `B4A_ENGINE`. Inkling (`src/engine_inkling.hpp`) and Mistral 5 Nano (`src/engine_nemo.hpp`) do this.
- **`bin/balrog.exe`** holds no GPU code. It reads the GGUF, computes a signature, and loads the matching module.

### The signature

The signature is an FNV-1a hash over every tensor's name, type and shape, sorted by name. `make_module.py` computes it in `signature()`. `Gguf::signature()` in `src/gguf.hpp` must compute the same value. Both hash `name|type|shape;` for each tensor in byte order of the names, so they give the same value.

Two consequences:

- The signature covers names, types and shapes. It does not cover the weight values. Two files with the same layout get the same signature.
- The engine checks the signature again when it opens a file. In `src/engine.hpp`, the constructor throws "this module was built for a different file" if the two differ.

### How the host picks a module

In `src/balrog.cpp` (around lines 96 to 100), the host:

1. Looks in `bin\modules\` next to the program.
2. Takes the first `.dll` whose file name ends in `.` followed by the signature. The name part is only a label.
3. Loads it with `LoadLibraryExA` and calls `b4a_module`.
4. Checks the API version in the module's info against `B4A_API_VERSION`. A module built against another API version is refused.

`build_module.bat` writes the DLL as `bin\modules\<name>.<signature>.dll`. It first deletes older DLLs of the same name that have a 16-character signature. So if you rebuild a name for a different file, the old DLL for that name is deleted. Give each quant its own name.

### The boundary

`src/module_api.h` is plain C. It has the options struct (`B4aOptions`), the engine calls (`eval`, `draft`, `read`, `propose`, `accept`, `mark`, `rewind`, `session`, and others), and the status struct. The host and the module do not share SYCL types. The header defines `B4A_API_VERSION` (currently 11). If you change this header, bump the version and update the host.

### Optional exports

- `b4a_cancel(asked)` hands the module a function that says whether the request at work was cancelled. Engines whose batches can take long (experts from a slow drive) call `may_stop()` (`src/cancel.hpp`) between layers and between lots of experts. `read` then fails with the message "cancelled", and the server goes back to its last checkpoint, because the batch has left the recurrent states half changed. A new engine should call it at the top of its layer loop, but only in batches, never while the GPU waits for the CPU.
- `b4a_hint(engine, guesses, n)` gives the engine guesses for its next `draft` or `propose`, instead of its drafter's. The server takes them from the conversation's text (`src/echo.hpp`). It returns how many will be checked. `guesses = NULL` asks for the most it can check, and with `n = -1` for how many hundredths of a single pass one with guesses costs (0: not known). An engine without `hint()` answers 0, and the server then leaves it alone.
- `b4a_back(engine, n)` goes back to the first n tokens of the conversation, cheaply. Only models that draft for others need it (`src/guide.hpp`). Such a module is compiled with a namespace name of its own (`#define b4a b4a_guide` in its config), because two DLLs with kernels of the same names cannot be loaded in one process.
- `b4a_thin(engine, wish)` leaves out experts outside VRAM and returns how many, or -1. `wish` holds PRUNE and MERGE in percent, MERGE-FIRST, RECENT and EVEN (0 or 1), KEEP in percent, the number of layers that follow, and for each layer its own PRUNE and MERGE (-1: as the others). All zeros brings them back. PRUNE = -1 is autoprune: just enough that no expert has to be read from the drive (`enough_for` in `src/prune.hpp`); an engine that keeps all of them in RAM takes it as 0. It may be called between any two passes. See `Thin` in `src/engine.hpp`.
- `b4a_prune(engine, percent)` is the older form with the first number only.
- `src/test_hint.cpp` checks an engine's side of this: right and wrong guesses must leave the same probabilities as one token at a time.

### Modules for the graphics unit inside the processor

A `jit.txt` in the module's folder (`make_module.py` writes it for the Qwen2, LFM3 and Dory2 architectures) makes `build_module.bat` leave the kernels to the graphics driver, which compiles them at the first start. Such a module uses `src/engine_xe.hpp`, or `src/engine_dory.hpp` for Dory2.0, and runs on the graphics card or on a GPU without XMX, as the server's `--device` or **Runs on** in the Model tab says (`B4A_DEVICE` for `balrog.exe` alone). A new architecture of this kind also goes into `BOTH` in `serve/options.py`, so that the page offers the choice. The register check is skipped, because there is no finished kernel to look at.

A `cpu.txt` in the module's folder (written for the Qwen2 and Qwen3 architectures) makes `build_module.bat` build a second DLL from the same `config.hpp`, for the processor: `bin/modules/cpu/<name>.<signature>.dll`. It is compiled with `-DB4A_CPU` and without SYCL, and uses `src/engine_cpu.hpp`. The host takes modules from that folder when `B4A_DEVICE` is `cpu`, which is what the server's `--device cpu` sets.

### Vision encoders

A vision encoder is a separate DLL, `bin\vision_qwen.dll`. It is built from `src/vision_qwen.cpp` by `build_vision.bat`. It exports `b4a_vision()`, which returns a `B4aVisionModule` (see `src/vision_api.h`). Section 6 covers it.

`bin\media_lfm.dll` (from `src/media_lfm.cpp`, the same batch file) does this for LFM3. It also exports `b4a_sound()`: recordings to rows, and rows from the model's hidden states to speech. The host picks it when the `mmproj` file's projector is `lfm3vl` or `lfm3a`. Its kernels use no XMX and are compiled by the graphics driver, so it runs on the card and on the Iris Xe.

---

## 2. Step by step: a model that fits an existing path

Use this path when the GGUF's architecture is one the code already handles.

### Step 1: dump the GGUF metadata

There is no separate dump tool. The easiest reader is `read_header()` in `tools/make_module.py`.

Do not `import` `make_module.py` from another script. The file calls `main()` at the bottom, so importing it runs the build. Copy `read_header()` into a script in your scratch folder and run that script with `python -I`.

Look at these keys first:

- `general.architecture`. This picks the path in `make_module.py`: `qwen35`, `qwen35moe`, `qwen3next`, `qwen4exp` or `inkling2_loop`.
- `<arch>.block_count` and `<arch>.nextn_predict_layers`. The second one counts MTP layers at the end of the model.
- `<arch>.expert_count`, `<arch>.expert_used_count`, `<arch>.expert_feed_forward_length`. These are present for MoE models.
- `<arch>.embedding_length`, `<arch>.feed_forward_length`, `<arch>.attention.head_count`, `<arch>.attention.head_count_kv`, `<arch>.attention.key_length`, `<arch>.rope.dimension_count`, `<arch>.rope.freq_base`, `<arch>.attention.layer_norm_rms_epsilon`.
- `<arch>.full_attention_interval` (default 4 in the script) and the `ssm.*` keys. Those describe the recurrent (linear attention) layers.
- `prism.hadamard.version`. If present with `qwen35`, the model is a ternary Bonsai file.

Then list the tensors and their type numbers. The type table is `FMT` in `make_module.py`. Type 12 is Q4_K, 23 is IQ4_XS, 21 is IQ3_S, 29 is IQ1_M, 30 is BF16, and so on.

### Step 2: decide whether an existing path fits

`main()` in `tools/make_module.py` picks the path:

| Architecture or marker | Path | Engine | Notes |
|---|---|---|---|
| `qwen35` with `prism.hadamard.version` = 1 | `ternary()` | `engine.hpp` (dense, ternary) | Bonsai ternary files. Width 5120, FF 17408. |
| `qwen35` | `mixed()` | `engine.hpp` (dense) | Dense models in any mix of formats. An MTP layer in the file is not used. |
| `qwen35moe` | the MoE branch in `main()` | `engine.hpp` (MoE) | Qwen3.6 and the Qwen3.8 MoE files. Experts are 2048 by 512. |
| `qwen3next` | the same | the same | Qwen3-Coder-Next. As `qwen35moe`, but the recurrent layers' beta and alpha are one matrix, `ssm_ba.weight` (for each key head two rows of beta, then two of alpha), which the loader splits, and their value heads are in the original order: `HEADS_BY_KEY` in the config says so. |
| `qwen4exp` | `qwen4()` | `engine.hpp` with `HYPER` on | Qwen4, and Pack-of-Pups. Adds the n-gram table fields. Give the ordinary Qwen4 file as a third argument when its MTP layer should draft for a file that has none. |
| `qwen4_moe_text` (a .strata file) | `compact()` | `engine.hpp` with `HYPER` and `COMPACT` on | Qwen4 as made by Strata. The third argument is required: a GGUF of the ordinary Qwen4, for the settings the pack does not name and for its MTP layer. |
| `inkling2_loop` | `inkling()` | `engine_inkling.hpp` | Inkling 2 only. The script checks exact sizes. |
| `muse-glimmer` | `muse()` | `engine_muse.hpp` | Muse-Glimmer 1.5 30B only, all in VRAM. |
| `sensenova_loop` | `sensenova()` | `engine.hpp` with `TWIN` on | SenseNova-Loop. Two streams, and middle layers that run twice. |
| `nemochonk` | `nemochonk()` | `engine_nemo.hpp` | Mistral 5 Nano only. The script checks exact sizes. Give it the first of the two files. |
| `deepseek4` | `deepseek4()` | `engine_ds4.hpp` | DeepSeek V4 Flash with 144 experts per layer (REAM144) only. The script checks exact sizes and formats. |
| anything else | exits | none | "no engine for this architecture yet". |

Then ask:

- **Same architecture, new quant, same layout.** Build the module. Expect new formats in the kernel lists (step 3).
- **Same architecture, a different size.** Check the `static_assert`s in `engine.hpp` (section 3.1). Width limits are built in.
- **A new architecture, or a new tensor kind.** Section 3.

Note that the third command-line argument (the MTP file) is used only by the `qwen35moe` path. For `qwen35`, `qwen4exp` and `inkling2_loop`, `make_module.py` ignores it.

### Step 3: run `make_module.py`

```
python -I tools\make_module.py "path\to\model.gguf" <name> ["path\to\mtp.gguf"]
```

Or, through the build script:

```
build_module.bat <name> "path\to\model.gguf" ["path\to\mtp.gguf"]
```

The name must match `[a-z0-9][a-z0-9.-]*`. The script stops with `No kernels for:` and a list if a tensor needs a format or shape that has no kernel. That list is your to-do list. Each line gives the tensor name, its type and its shape.

When it works, it prints the number of kernels and the signature. It writes:

- `modules\<name>\config.hpp`
- `modules\<name>\signature.txt`

Look at a generated file before you build. Good examples:

- `modules\qwen3.6-35b-a3b-apex-i-mini\config.hpp`: the MoE path. It lists `DenseK<...>` lines, plus `GateUpIQ`, `GateUpK`, `DownIQ`, `DownK`.
- `modules\bonsai-2.5-27b-loop4\config.hpp`: the ternary path. It lists `TernK<width, rows>`.
- `modules\qwen4-35b-a3b\config.hpp`: the Qwen4 path. It has the `GRAM_*` tables and a `Mixed` list, and its `Dense` list is empty.
- `modules\inkling-2-mini\config.hpp`: the Inkling path. It sets `B4A_ENGINE`.

### Step 4: build with `build_module.bat`

`build_module.bat` does this, in order:

1. If you gave a model path, runs `make_module.py`.
2. Sets up the Intel oneAPI 2025.3 environment and the VS2022 path. These paths are hard-coded in the script.
3. Compiles `src/module.cpp` with `icpx`. The flags are `-fsycl -fsycl-targets=spir64_gen -Xs "-device dg2-g10" -O3 -std=c++20 -shared -DB4A_CONFIG=...`. The target is `dg2-g10`, which is the chip in the A770M and A770.
4. Writes the compiler output to `bin\build-<name>.log`.
5. Runs `tools\check_registers.py` on the DLL. This step fails the build (section 4.1).
6. Moves the DLL to `bin\modules\<name>.<signature>.dll`.
7. Prints any lines in the log that contain "spill" or "error". This step only prints. It does not fail.
8. Builds `bin\balrog.exe`. So a module build always rebuilds the host too.

### Step 5: read the register check

`tools\check_registers.py` searches the DLL's bytes for `grf_count: N`. It requires every match to be 128. Any other value fails with `kernels use N registers per thread, only 128 is allowed`. If no match is found, it fails with `unknown`.

Two things to know:

- The check depends on the compiler printing `grf_count` in the binary. The current build flags produce it; keep them.
- A failure here is a hard stop. Do not work around it by changing the script. Cut register use in your kernel instead (section 4.1).

After the build, check the log for spills. `build_module.bat` prints matching lines. A clean build prints nothing.

---

## 3. When a new architecture or kernel is needed

### 3.1 Where the constants go

Model constants come from the GGUF. The script writes them into `Config`, in `config.hpp`. `write()` in `tools/make_module.py` writes this shape:

- `name`, `arch`, `signature` as strings.
- Integer dimensions in one `static constexpr int` line: `LAYERS`, `EMBD`, `VOCAB`, `HEADS`, `KV_HEADS`, `HEAD_DIM`, `ROPE_DIM`, `ATTN_EVERY`, `STATE`, `K_HEADS`, `V_HEADS`, `EXPERTS`, `EXPERTS_USED`, `FF`.
- `ROPE_BASE` and `EPS` as floats.
- `B4A_WINDOW` (8 tokens per pass) as a macro, before the include.
- Kernel lists as `using` lines: `Dense`, `Mixed`, `Ternary`, `GateUpIQ`, `GateUpK`, `DownIQ`, `DownK`, and for Inkling `GateUp`.

To add a new architecture:

1. Add a function like `qwen4()` in `tools/make_module.py`. Copy the pattern: read the keys with `g('...')`, check them, list the kernels, and call `write()`.
2. Add a dispatch line in `main()`. Without it, the script exits with "no engine for this architecture yet".
3. Add any new constants to `write()`'s caller. The `dims` dictionary feeds `Config`.

Constants that the engine needs but the script does not write are not in `Config`. For example, `SCRATCH` and the staging sizes are chosen in `engine.hpp`.

### 3.2 How `engine.hpp` picks code paths

The engine is one class template, `Engine<C>`, where `C` is the module's `Config`. It picks code paths at compile time from members of `C`.

Flags at the top of the class (around line 40 of `src/engine.hpp`):

```cpp
static constexpr bool MOE = C::EXPERTS > 0,
                      HYPER = requires { C::GRAM_HEADS; },
                      TERN = requires { typename C::Ternary; };
```

- `MOE` is true when the model has experts.
- `HYPER` is true when `Config` has `GRAM_HEADS`. Only the Qwen4 config has it. This is the requires-expression pattern: the flag is on when the member exists.
- `TERN` is true when `Config` has a `Ternary` list. Only the ternary Bonsai configs have it.

Then the code uses `if constexpr`:

- `kernels<T>()` (around line 290) has three branches: `HYPER`, dense (`!MOE`), and MoE. Each branch records a different set of layer calls.
- `Bulk::layout()` sizes the prompt buffers differently for each path.
- `parts_for()` and `with_parts()` size the runtime memory.
- `kernels()` for `STEPS` (around line 305): dense and Qwen4 record passes of 1, 2, 4 and 8 tokens. Other MoE models record 1 to 4.

Layer functions:

- `layer_t<T>()`: dense models (`!MOE`, not Qwen4).
- `layer<T>()`: MoE models with the Qwen3.6-style attention.
- `layer_h<T>()`: Qwen4 (hyper-connections, sparse attention, n-gram memory).
- `layer_tb()`, `layer_b()`, `layer_hb()`: the same, for reading prompts in batches.

Two details to know:

- The width checks are `static_assert`s near the top of `Engine`. For MoE the widths must be `VD == 4096`, `AD == 4096`, `E == 2048`, `FF == 512`. For ternary they must be `VD == AD == 6144`, `E == 5120`, `FF == 17408`. For other dense models `E % 1024 == 0`, `AD % 256 == 0`, `FF % 256 == 0`. A new width needs changes here, not only in the script.
- The DFlash2 drafter is chosen by width too. In `engine.hpp`, the drafter type is `flash::Sized<2048, 6144, ...>` when `E == 2048`, and `flash::Sized<5120, 17408, ...>` otherwise. The constructor throws "does not fit this model" for any other width.

### 3.3 How kernels are chosen at run time

`src/module_lists.hpp` has the list types: `List<...>`, `DenseK<format, K, N>`, `TernK<K, N>`, `FmtC<Fmt>`, `MFmtC<MFmt>`, `DFmtC<DFmt>`. It also has `pick()`, which calls the first item in a list that matches.

`Engine::dense<T>()`, `Engine::mat<T>()`, `Engine::experts<T>()` and `mixed_at()` use `pick()` on the lists in `Config`. They match on the file's type and the matrix shape. If nothing matches, they throw, for example:

> `blk.5.attn_qkv.weight: this module was not built with a kernel for it`

So a missing kernel is a clear error at load time or in the first pass. It is not silent.

The lists fix exactly which (format, width, rows) combinations are compiled. To add a combination to a module, the script must emit it. Check that `make_module.py` puts it in the right list.

### 3.4 Adding a new kernel

Kernels live in `src/kernels_*.hpp`. The main files are:

- `kernels_dense.hpp`: the dense K-quant and Q8_0 kernels. `dense_mv`, `dense_mv_n`, `dense_batch`.
- `kernels_mixed.hpp`: the mixed-format matrix kernels, used by most newer models. `mixed_mv`, `mixed_batch`, `mixed_input`.
- `kernels_moe.hpp`: the IQ expert kernels (described in DESIGN.md).
- `kernels_batch.hpp`: the prompt-reading kernels. These use XMX through `es::xmx::dpas` and `launch_esimd`.
- `kernels_hybrid.hpp`: attention, recurrent state, and other shared pieces for the Qwen3.5 family.
- `kernels_ternary.hpp`: ternary matrices.
- `kernels_qwen4.hpp`: Qwen4 only (hyper-connections, the indexer, the score and select steps).
- `kernels_fold.hpp`: the rotation of the experts' inputs, for PTQ1_S experts (Pack-of-Pups).
- `kernels_compact.hpp`: the experts of Strata's Qwen4 Compact. Every expert has one of four formats, which the lowest bits of its entry in the pointer table name.
- `kernels_inkling.hpp`: Inkling only.
- `kernels_muse.hpp`: Muse-Glimmer only.

Steps:

1. Write the kernel in the file that matches its family. If it is used by one model only, put it in a new `kernels_<model>.hpp`.
2. Add a `using` line to the model's `Config` (via `make_module.py`), so `pick()` can find it.
3. Add a call in the right layer function in `engine.hpp`. Keep the same shape as the others: take inputs and outputs as pointers, launch on `q`.
4. Make the launch graph-safe. Each pass is recorded once and replayed (`record()` and `launch()` in `engine.hpp`). A kernel must not depend on host values that change between replays. Token ids and expert ids go through device memory (DESIGN.md, "Record once"). An engine of its own that replays recordings must follow "Recordings grow old" below.
5. Do not allocate memory during a pass. DESIGN.md decision 4 says there is no allocation after startup. Put any buffer you need in the scratch layout (`Bulk::layout()` and `take<T>()`). `take()` throws "scratch is too small" if the scratch block is full. `SCRATCH` is 80, 64 or 192 MiB depending on the path.
6. Add a check in a bench (section 5).

#### Recordings grow old

**A recording (a SYCL command graph) starts more slowly each time it runs on the A770M.** Every engine that replays one must count its launches and make it anew after `renew_after()` of them (128, or `B4A_RENEW=N`; 0: never). Use `Age` from `src/recordings.hpp`: its header shows the four lines. Wait for the queue before you drop the old recording, because it may still be running.

- **How it looks:** the first answers are fast, then the speed falls with every answer, in new chats too, until the model is loaded again. The card is hardly busy (19% instead of 95%), nothing is read from the drive, and drafts are as good as before.
- **What it cost:** Mistral fell from 19 to 6.6 tok/s after 20 minutes of writing, a Qwen from 56 to 28. An engine that cuts its pass into many recordings, for experts in RAM, suffers most. Inkling lost 6% in 14 answers, Muse nothing that could be measured.
- **Short tests do not show it.** Ask a new model the same question at least 14 times in one session and compare the last speed with the first. Compare the card's clock and temperature, too: heat also slows long tests, but in one step (2050 to 1700 MHz at 76 to 78 C), not a little more with every answer.
- **Test with the settings that people use**, not only at temperature 0. A second slowdown of Mistral hid that way: its file sets no `top_k`, so the server sorted nearly all 262,144 tokens for every token it picked (68 ms per round at temperature 0, 256 ms at temperature 1). The picker is now `src/sampler.hpp`, and `src/test_sampler.cpp` compares it with a plain one.
- **How to be sure:** drop the recordings in the running engine. If the speed comes back at once, this was it.
- `serve/test_recordings.py` fails if an engine replays recordings without `Age`. It runs on GitHub, too.
- An engine with several ways to replay needs a count for each of them. `engine.hpp` has five.

### 3.5 Adding a quant format

A quant format has several parts. They all have to agree.

1. **The enum.** Pick the right one:
   - `DFmt` in `src/dense_formats.hpp` for dense K-quants and Q8_0. Its values start at 100.
   - `Fmt` in `src/iq_formats.hpp` for IQ expert formats.
   - `MFmt` in `src/mixed_format.hpp` for mixed matrices. Its values start at 200. Each format has an `MTr<>` entry (through the `B4A_MTR` macro) with its ggml type number, its layout and its scale bytes.
   - `TFmt` in `src/ternary_format.hpp` for ternary matrices (values 142 and 143).
2. **The lookup.** `with_mfmt()` in `mixed_format.hpp` loops over `MFmt(200 + I)` for `I` in `0..13`. That is 14 values, hard-coded. If you add a 15th `MFmt`, change that count.
3. **`ggml_type()`** in `src/module_lists.hpp`. It maps `DFmt` and `Fmt` to ggml type numbers. Its `default` branch returns 23 for `DFmt` and 22 for `Fmt`. A new value that you forget to add will silently map to that default. Add a case for every new value.
4. **`with_fmt()`** in `src/loader.hpp` for IQ formats (`Fmt`). It is a switch on the ggml type number.
5. **`block_info()`** in `src/gguf.hpp` gives the block size and byte count for each ggml type. Add the new type there, with its exact size.
6. **The script.** In `tools/make_module.py`, add the type number to `FMT`. Add it to `DENSE`, `IQ`, or `MIXED`, whichever matches. `AS_Q8` lists the types that are converted to Q8_0 on load (F16, IQ1_M and BF16). Note that the MoE path rejects BF16 matrices, but the mixed path converts them.
7. **The decoder.** The CPU decoder must match the format exactly. Check it against llama.cpp's decoder (section 5.2).
8. **The packing.** Each format has a host-side pack function and a device kernel that reads the packed layout. The packing functions are `m_pack<F>` (mixed) and `pack_matrix` / `pack_unit` (dense). Read the one for your format's family before you add a format.

**An example: a file that is laid out differently** (Qwen4 Compact). `strata_qwen4.hpp` shows the pack to the loader under the names and shapes of a GGUF (`Gguf::made`), `compact_format.hpp` makes those matrices when they are read, and the rest of the engine does not know the difference. Only the experts keep their own formats and kernels.

**An example: PTQ1_S** (Pack-of-Pups, type 146). Every 4 weights are one of 81 ternary patterns with one of 4 multiplier codes, so 324 combinations: a 9-bit index into a table of signed bytes. Packed that way it uses the kernels of IQ3_S, without signs and scales, at 2.38 bits per weight. Two things made it more than a table:

- The weights were rotated before they became ternary, so the inputs need the same rotation *before* they become bytes. `moe_gate_up` therefore leaves floats (`FLOATS`), and `fold()` rotates and quantizes them. `ExpertLayer::folded` says which layers want this; an MTP layer from another file does not.
- Nothing in the file says whether you have the order of signs and rotation right. Undo it on a few experts and correlate them with the same experts of an ordinary quant of the model it derives from: the right order gave 0.91, the wrong one 0.00. `src/bench_fold.cpp` then checks the kernels against the exact weights (`--cpu` checks only the packing).

### 3.6 Qwen4's own parts, as an example

Qwen4 is the largest step beyond the Qwen3.6 path. Its extra parts, and where they live:

- **Hyper-connections** (four streams instead of one, mixed at every layer): `q4::fold_norm`, `q4::mix_out`, `q4::low_in` in `kernels_qwen4.hpp`, and `mix<T>()` in `engine.hpp`.
- **Sparse attention** (the best 2048 blocks of four positions for each token past 4K): `q4::score`, `q4::select` and `q4::attn_listed`. The indexer checks are in `layer_h()`.
- **The n-gram table** (21 GB, on disk): `src/ngram.hpp`. The table is found by its file name. It must contain `ple` or `ngram` and end in `.gguf`. It reads 64 rows at a time.

The n-gram table is in a separate file. `make_module.py` checks its layout (`ple.*` keys), but the module does not contain it.

---

## 4. Hard rules for this card

These rules come from measured failures on the A770M. The rules are firm. If a change seems to need one of them broken, stop and ask first.

### 4.1 Never force 256 registers (large GRF)

Do not compile any kernel for 256 registers per thread. Do not use `grf_size<256>` and do not pass `-ze-opt-large-register-file`.

On 2026-12-20, a test build of the prompt attention kernel with that flag hung the GPU. Windows reset the driver twice (event 4101), and the computer locked up. Running it again crashed it at once. The same kernels at 128 registers ran without trouble. The exact cause is not known. The comment in `src/kernels_batch.hpp` (lines 10 and 11) records this, and `tools/check_registers.py` enforces 128.

Cut the register use instead. The repo's own fix was to reduce the number of threads per group: attention went from 32 to 16 tokens per thread to fit 128 registers (DESIGN.md, "Reading prompts").

### 4.2 Around `dpas`: unroll loops, and use the 8-token form

`es::xmx::dpas<8, 8, ...>` is the form used in `kernels_batch.hpp` (lines 128, 330 and 385) and `kernels_inkling.hpp`. Keep to it. Each `dpas` takes 8 weight rows and 8 tokens over 32 values.

Unroll every loop that wraps a `dpas`. `src/vision_qwen.cpp` (line 55) says the same. DESIGN.md records that a run-time choice of registers inside a loop around `dpas` gave wrong results with no error. Those loops were unrolled.

### 4.3 `launch_esimd`: group size and local memory

Every kernel that uses local memory must start through `launch_esimd<WG, SLM>` in `kernels_batch.hpp`. It checks the limits when compiling:

- `WG` must be a power of two, from 1 to 64.
- `SLM` must be from 1 to 65536 bytes (64 KB).

The check is `static_assert`. A bad value fails the build. The driver does not reject a bad launch. It hangs. The comment in `kernels_batch.hpp` says so.

`check_device()` compares these limits with the card at startup. `launch_esimd` also refuses more than `2^31 / WG` groups.

### 4.4 No `sycl::min` or `sycl::max` inside ESIMD kernels

Do not call `sycl::min` or `sycl::max` inside an ESIMD kernel. Use a plain comparison, such as `a < b ? a : b`.

`sycl::min` and `sycl::max` do not compile inside ESIMD kernels. Ordinary (non-ESIMD) SYCL kernels may use them, as `kernels_qwen4.hpp` and `kernels_hybrid.hpp` do. `std::min` on plain scalars works in ESIMD code, as in `kernels_batch.hpp`.

### 4.5 Use `sycl::group_barrier(it.get_group())`, not `it.barrier()`

Use `sycl::group_barrier(it.get_group())`. Do not use `it.barrier()`. The comment in `kernels_inkling.hpp` (line 233) says that with `it.barrier()`, entries went missing in its routing code. The same rule is used across the other kernels.

### 4.6 Never shift a 32-bit value by 32

Never write `x << 32` or `x >> 32` on a 32-bit value. This holds even behind a guard. Convert to 64 bits first. The pattern is in `load_job()` in `kernels_batch.hpp` (line 165), which casts each word to `uint64_t` before it shifts.

The Qwen4 work hit this bug. A 32-bit shift by 32 in the block choice was fixed (results-qwen4-a770m.txt).

### 4.7 `es::reduce` with `std::bit_or` on `uint32` gives wrong answers

Do not use `es::reduce` with `std::bit_or` on `uint32` values. In this code it gave wrong answers in the batched attention. The fix is in `kernels_batch.hpp` (line 314). It ORs the lanes by hand, using `|` on `es::simd` values. Do the same.

### 4.8 `OUT` is a Windows macro

`windows.h` defines `OUT` as a macro. `src/gguf.hpp` includes that header on Windows. Do not name a variable, parameter or field `OUT`. Use another name, such as `out`.

### 4.8a A flag in host memory can arrive before the data copied ahead of it

The card copies results to pinned RAM, then a flag, all in order. The CPU sees the flag and reads the results: in up to 290 of 1,600 cases they were still the old ones. The text then differed from run to run, and a model that finds 20 of 20 hidden codes found one.

Either wait for the submission's event (`run_far()` in `engine.hpp`), or fill the whole buffer with a value that the card never writes and wait until none is left (`Arrivals` in `cpu_experts.hpp`, for where launching with events is too slow). Do not add a flag.

### 4.8b Queries lie in another order for every cache format but int8

`store_query()` puts them in the order of the bit planes; `query_at(i)` says where value `i` is. Code that reads queries itself, as the CPU's attention does, has to undo that. A test that makes up its own queries does not notice.

### 4.8b2 What RotQuant needs from an engine

`src/rotquant.hpp` packs the keys and values of all attending layers of a token into one code. An engine that offers it (so far `src/engine.hpp`, for the shapes that `ROTS` lists, and `src/engine_inkling.hpp`) must do this:

- **Keep the newest tokens in another format.** A token can be packed only when every layer has written its row. `engine.hpp` keeps a window of 4,096 tokens in int8 and packs the older ones in units of 32.
- **Say which keys count.** The attention over the window tells its best score and its sum, and `Cache::ask` merges the answer from the packed part with it. This has a template flag of its own, so that the other formats do not pay for it.
- **Do not mix sizes without correcting the lengths.** Rounded keys are shorter than the true ones, the more the fewer bits they have. Beside keys in int8, or in a larger size, they lose the attention although they are the right ones. `Part::lot` stores the length at which each layer's keys give the right product with the true ones. This holds for any format that stands next to a finer one.

- **Count rows from the oldest token in the window, not from the start.** Every pass that writes or reads rows must use `pos - base`. The models without experts read prompts through a function of their own (`layer_tb`), which used `pos`. It wrote behind the end of the cache as soon as the first tokens were packed, and the driver reset three times. Both ways now go through `attend_b`, which refuses such a row.
- **Split the code when many layers attend.** Each layer reads its whole code, so the time for one layer grows with the number of layers that share it. For the 27B, one code for 4 layers instead of 16 loses 18% instead of 16% of the keys' energy at half a bit, and a layer has a quarter to read. How many share one stands in `SHAPES` in `serve/rotquant.py`; the kernels take at most 4,096 digits a code.

- **Unpack only what is still true.** When a conversation goes back to an earlier point, forget the packed tokens after that point first, and unpack only the ones before it that the window needs. `rebase` once unpacked everything up to the newest packed token. Going back more than about 3,000 packed tokens then failed in `engine.hpp`; in Inkling's ring of rows it could overwrite the right ones without a word. Test it with a question that takes back 8,000 tokens at once.
- **Count its memory.** RotQuant takes its tables and working memory by itself, outside the arena. `rot_bytes()` adds them to what the engine reports.
- **Layers that run more than once share a code.** Inkling's looped layers have three rows for each token, one for each pass, and these have much in common. `DEEP` in `src/engine_inkling.hpp` gives the order in which its 8 steps stand in the table. Its other steps see 1,024 tokens and stay in int8.
- **Offer only the sizes that hold.** A size with which the model found less than 60% belongs in `ROT_WEAK` in `serve/options.py`, and a size that only one engine has in `ROT_ONLY`.

The table belongs to one model file. `serve/rotquant.py` learns it from an int8 conversation, so the model also needs int8. Then add the model's shape to `SHAPES` and `FAMILIES` there, run `src/test_rotquant.cpp` on the card, and the recall test (5.5), also on a text of another kind than the sample and at full depth.

What we got wrong first: half a bit found 9 of 20 numbers, so a third of the tokens, those that lost most, got 1 bit. That gave 20 of 20 in one text and none of the 12 packed numbers in another, because the finer tokens took the attention from the rest. With the corrected lengths and one size for all, half a bit finds 20 of 20 in both texts, even at 74,000 and 103,000 tokens, and a quarter bit 16 to 20. What helped besides: more bits for keys than for values (62%), and a scale for every 128 digits of a question instead of one for each question.

### 4.8c Not every model uses 8 experts per token

Qwen3.6 uses 8, Qwen3-Coder-Next 10. The kernels for K-quant experts take the number as a template argument (`U`, from `EXPERTS_USED`); those for IQ experts are written for 8, and a module with another number does not compile. With the wrong number each token silently lost two of its experts, and the text still read well. So compare a new model with an exact reference on ordinary text, at least 192 tokens: the KL divergence was 0.28 with the fault and 0.012 without.

### 4.9 Windows moves big allocations to system RAM without an error

Windows silently moves large VRAM allocations to system RAM. In one test, a 3.75 GiB arena was moved with no error. Experts then ran five times slower (DESIGN.md, "Loader and VRAM").

- The loader allocates in arenas. `kArena` is 256 MiB and `kMaxArena` is 1 GiB (`src/arena.hpp`). Keep blocks in that range. A single allocation must not exceed 1 GiB. DFlash2's weights are split into six blocks for this reason (DESIGN.md).
- `VramArenas::commit()` (`src/arena.hpp`) looks after allocating at Windows' own count of what we have on the card (DXGI), and at whether more is free than there should be. Each misses something: Windows still counted an image encoder's 0.23 GiB that it had moved out, which made every pass 3 times slower, and free memory can also be what another program gave up for us. If either says that more than 96 MiB is out, it gives everything back and tries the same plan twice more, then throws `SpillError`. `src/module.cpp` then retries with a lower limit.

`module.cpp` retries up to ten times, lowering the limit by 256 MiB for the first four tries and by 512 MiB after that.

**Even 256 MiB can be too large.** After a day of use, what is free in VRAM lies in pieces. On 2026-12-25, of 12.86 GiB asked for with 13.86 GiB free, Windows moved 1.75 GiB to system RAM with blocks of 256 MiB, 0.69 GiB with 64 MiB and nothing with 32 MiB (`src/diag_frag.cpp`). `zeContextMakeMemoryResident` did not help. So `VramArenas` now reserves a range of addresses for each arena and fills it with blocks of 32 MiB (SYCL's virtual memory, `src/diag_vmem.cpp`): kernels still see one piece, at the same speed. `B4A_PIECE_MIB=N` sets the size, 0 goes back to one allocation per arena.

**A range of addresses needs a length that is a multiple of 2 MiB.** The driver gives other lengths a place in another part of the address space, and Windows then moves some of the memory out, although all of it would fit. On 2026-12-29, of 13.75 GiB in experts of 3.19 MiB 1.2 GiB were out, and reading all of it took 184 ms instead of 36, in six of six runs each way. `arena.hpp` now lays all blocks in one range and rounds its length. `src/diag_over.cpp` fills VRAM step by step and times reading it.

**Give such memory back block by block.** One `unmap` over the whole range returns no error, but the driver then keeps stale blocks and stops the process later, with a null pointer inside `ze_intel_gpu64.dll`. `src/diag_stress.cpp` shows it within seconds. It also belongs in the check of any change to `arena.hpp`.

### 4.9a Dense models with layers in system RAM

`src/spill.hpp` runs the feed-forward halves of some layers from RAM when a dense model does not fit. `Model::place` (or `plan` in `engine_muse.hpp`) raises the number of such layers until the plan fits, before any context leaves VRAM. A pass is then several recordings, with a copy or the CPU's work between them.

**On this card a copy does not run beside kernels that read VRAM.** Not on a second queue, not as a kernel in the same recording, not by some threads of the same kernel, and hardly while the reads are slowed to a tenth (`src/bench_overlap.cpp`). It does run beside pure arithmetic, but a layer has little of that. So the time to copy is while the CPU computes a layer.

The engine estimates how many layers the CPU should compute, then times that, half of it and none on the first passes of each size, and keeps the CPU only if it saves 5%. With fewer than 12 layers in RAM it never does.

**Do not judge by speed which block Windows moved.** It comes back as soon as it is touched alone. A pass touches everything, so it goes back and forth: 0.14 GiB too much made a 27B model 3.6 times slower.

- `B4A_SPILL=N`: at least N layers in RAM, for tests. `B4A_SPILL_CPU=N`: the CPU computes N of them (0: none). `B4A_SPILL_PLACES=N`: how many of them have a place in VRAM at once.
- `src/test_spill.cpp` compares all probabilities with a run that has everything in VRAM. Copied layers must give exactly the same; the CPU rounds a little differently.

### 4.10 Do not start huge numbers of tiny `dpas` threads

Give each thread a fair amount of work. Inkling's loop controllers used one thread per 8 rows of a 64-column matrix: 221,184 threads of four `dpas` steps each for a batch of 1024 tokens. The driver reset at random points, and a run with progress marks showed that step as the first one unfinished. `half_up` in `kernels_inkling.hpp` now does 16 row blocks per thread, about 14,000 threads. The same text then read 8 times without a reset, and the old kernel crashed on it right after. Why the card hangs is not known.

A driver reset can also be a plain mistake in a table of pointers: a kernel that writes to an address nobody allocated stops the card as well. Never change an index in the statement that uses it (`f[c] = g[c++]`): in C++17 the right side runs first.

To find a kernel that resets the driver in the Inkling engine:

- `B4A_TRACE=1` waits after every kernel of a batch and names the one that failed. The waits can hide the failure.
- `B4A_MARKS=1` lets the GPU write a mark to main memory after every kernel, without waiting. The error then names the last step done and the next one.

### 4.11 Pin less than half of the system RAM

Keep all pinned host memory (`malloc_host`) of a process at or below about 40% of the RAM: 25 GiB of 64 here.

When a kernel follows pointers, as the expert kernels do, the driver cannot know which memory it will touch. So it keeps every pinned block at hand for that job. `diag_host` measured this on the A770M: up to 30 GiB worked, and at 32 GiB Windows reset the driver. An engine with 35 GiB pinned failed at its first kernel with error 39 or 40 (out of device memory, out of resources). A kernel that gets one plain pointer worked beside 40 GiB, so a test with such a kernel proves nothing.

`engine_nemo.hpp` shows the way around it. All experts run from VRAM: the most used ones stay there, and the others are copied in when the router picks them. Copies from pinned RAM go by themselves. The less used experts wait in ordinary RAM.

**Copies from ordinary RAM do not count against the limit.** `q.memcpy` takes the address of any memory of the process, pinned or not. `diag_import` had 24 GiB pinned and copied from 20 GiB of ordinary RAM beside it: no reset, every checked piece right, and kernels that follow pointers still ran. A kernel cannot read such memory, so this only helps experts that are copied into VRAM before they run.

It is also faster than having threads carry the experts to a pinned area first (`bench_bring`, pieces of 1,900 KB, processor at 50 W):

| At a time | Driver copies directly | Through a pinned area |
|---|---|---|
| 1 | 3.2-3.8 GB/s | 2.6-2.7 |
| 4 | 5.8-6.0 | 3.7-3.9 |
| 16 | 7.3-7.7 | 4.5-4.8 |
| 96 | 8.9-9.3 | 4.9-5.1 |

Pinned memory is still a little faster (10 to 11 GB/s) and leaves the processor alone; a direct copy keeps one thread busy for half of its time or more. So the most used experts stay pinned. Use the queue that runs the kernels, not a second one: a kernel can still see the old data after a copy on another queue. `B4A_DIRECT=0` brings back the old way, to compare.

### 4.12 Watch committed memory, not only free RAM

Windows limits the memory that all programs together have asked for (RAM plus page file), and it counts VRAM in it. With Mistral 5 Nano fully loaded this ran out while 9 GB of RAM were still free, and other programs could no longer start (error 0xC000012D). Compare `ullAvailPageFile` of `GlobalMemoryStatusEx` with what you will ask for, VRAM included. The way out is not to own the memory: `engine_nemo.hpp` reads the rarest experts through the system's file cache, which does not count. Use `promised()` in `src/commit.hpp` for this: it says how much is left, how much of that would enlarge the page file, and how much to leave to other programs. Without it DeepSeek and Mistral each filled the page file's drive to its last 60 to 500 MB, and everything became slow.

---

## 5. How to check correctness

Correctness is judged by probabilities, not by matching greedy text. One near-tie changes all later text. DESIGN.md, "Qwen3.6 text generation", gives the reasoning.

### 5.1 A bench for each new kernel

Write a bench in `src/bench_<name>.cpp`. The existing benches are good models:

- `src/bench_qwen4.cpp`: random inputs, a seeded generator (`std::mt19937 rng(7)`), and a double-precision CPU reference. Each check calls `check(name, error, limit)`, which prints `ok` or `WRONG`. The program returns non-zero if any check fails. The limits are per check, for example 0.1 for attention scores and 1e-4 for the hyper-connection streams.
- `src/bench_inkling.cpp`: real matrices from a GGUF, random activations, and a relative error. The error is the largest difference divided by the RMS of the reference. The limits are 2e-3 for half-precision matrices and 1e-3 for expert kernels.
- `src/bench_mixed.cpp` and `src/bench_moe.cpp`: real matrices from a GGUF, or random bytes that are valid in every format.

Rules for the bench:

- Compare with plain CPU code written in double precision. Keep it simple. Do not copy the kernel's logic.
- Use real weights from a GGUF where you can. Random bytes do not test the decoder.
- Test every shape the module uses, and both the single-token and batched forms.
- Print the error and the limit. A pass with a large margin is still a pass, but record the number.
- Test every path that starts only at some length. Mistral 5 Nano's attention picks 2,048 positions, but only once there are more than that. A reference run of 51 tokens matched in all 40 layers, while past 2,048 tokens the choice was close to random and the text still read well. `src/test_choose.cpp` found and now guards it. A recall question over a few thousand tokens would have shown it too. (The cause: a search done by one sub-group of the work-group always returned bin 0. Why is not known. Searching with functions of the whole group works.)

Build a bench with `build.bat <name>`. It writes `bin\<name>.exe` and prints spill and error lines from the log. Run it with `run.bat <name> <arguments>`, which sets the Level Zero variables. Do not run any program in `bin\` on a machine you cannot watch (the register rule in 4.1 applies to every kernel you build).

### 5.2 Dense formats against llama.cpp's own decoder

`src/bench_dense.cpp` and `src/bench_ternary.cpp` take the path to a llama.cpp `ggml-base.dll` as their first argument. They look up each decoder by name with `GetProcAddress` (`dequantize_row_q4_K` and so on). Those decoders are the reference. Use this pattern for any new dense format. Do not write the reference yourself when a decoder exists.

### 5.3 The whole model against llama.cpp

Compare the model's probabilities with llama.cpp's. The steps:

1. Use a llama.cpp build that can run the same file. The repo's reference is the CPU build, b13368 or newer (FULL_README.md, "Hearing, speaking, video"), plus the Vulkan build for one test.
2. Save the logits for a text: `llama-perplexity --save-all-logits <file>`.
3. Run `balrog --kl <file>`. It is implemented in `src/balrog.cpp` (around lines 21 and 27 to 38). It prints the mean KL, the worst single position, the share of positions where the top token is the same, and both perplexities.

Figures in the repo, for reference:

| Model | Compared over | Mean KL | Same top token |
|---|---|---|---|
| Qwen3.6, ours vs llama.cpp CPU | 1,023 positions | 0.0080 | 95.6% |
| Qwen4, batches vs llama.cpp CPU | 1,024 tokens | 0.030 | n/a |
| Qwen4, short passes vs llama.cpp CPU | 1,024 tokens | 0.026 | n/a |
| Qwen4, batches vs llama.cpp CPU | 4,096 tokens | 0.052 | 93% (first choice) |
| Qwen4, short passes vs llama.cpp CPU | 4,096 tokens | 0.056 | 93% (first choice) |

The Qwen4 numbers come from `results-qwen4-a770m.txt`. Qwen4's perplexity over 4,096 tokens was 3.39 against llama.cpp's 3.37.

What KL is acceptable: there is no fixed threshold. DESIGN.md's Qwen4 pass condition, the one that was met, was "KL 0.025 to 0.056 up to 4,096 tokens, and perplexity close to llama.cpp's". Use that as the precedent: report the number, state the context length, and explain any number much above 0.05. For the KV-cache formats, the tq2 cache scored 0.09 (README, "TurboQuant and the other cache formats"), and the maintainers accepted it with a recall test.

### 5.4 Batched reading against short passes

Prompts are read in batches of up to 2048 tokens (`--batch N`). `--batch 0` reads four tokens per pass. Measure KL both ways on the same text. The two should be close. The Qwen4 numbers above are an example.

Batches are not bit-identical to short passes. A near-tie can pick another word in one of them (FULL_README.md, "Prompt reading"). Record both numbers. If the gap grows with context length, say so in the results file.

### 5.5 The long-context recall test

Recall means: hide facts (numbers, names) in a long text, ask for them after, and count the correct answers.

- `--probes F` asks each `question<TAB>answer` line of `F` and scores the answers.
- `--spread N` spreads the prompt over positions up to `N`, in eight pieces. This is not the same as a full window. The spread test leaves gaps. For example, tq2 recalled 6 of 24 with the spread test but 24 of 24 with the cache really filled (DESIGN.md, "Cache formats").
- `--fill N` starts with `N` blank tokens in the cache. It measures speed only. Blank rows carry no information.

For a claim about long context, run a filled test at the context length you want to claim. Report the number of tokens really read. The repo's figure for Qwen4 is 20 of 20 hidden numbers after 114,057 tokens.

### 5.6 Where results go

Write each test's output to a file, `results-<model>-a770m.txt`. Put in it: the file name, the context, the cache format, the batch size, the power setting, every speed, every KL, and every recall count. Include the failures. The repo's logs (for example `results-qwen4-a770m.txt`) are the model.

The test machine runs its CPU at a 25 W limit (4 GHz on one core, 2.7 GHz on all). Record that with any speed. DESIGN.md says a faster CPU setting was not tested.

Do not claim a speed without a saved log. DESIGN.md's milestones say this too.

---

## 6. Drafters and vision encoders

### 6.1 MTP drafter (a layer in the same model family)

For `qwen35moe` files, an MTP layer can come as a separate GGUF. Pass it as the third argument of `make_module.py`. The script reads its one layer (block number equal to `LAYERS`) and includes its kernels in the module.

In `engine.hpp`, the MTP layer is `blk.<LAYERS>.nextn.*`. It has three kinds of pass: `MtpMain` (reads the model's hidden states), `MtpChain` (its own), and `MtpHead` (its output head). `guess()` runs them. `draft()` and `propose()` give the host the guesses.

The MTP layer may have another number of experts than the model, such as a layer made for the unpruned model. Set `MTP_EXPERTS` in `config.hpp` then (Qwen3.8 Coder: `EXPERTS = 256, MTP_EXPERTS = 512`). An expert's number is `layer * EXPERTS + place`, and the MTP layer comes last, so only its own count differs (`ExpertLayer::count`).

The server and host options are `--mtp FILE` and `--draft N` (1 to 3 for MTP, up to 7 for DFlash2, up to 15 if the drafter works in blocks of 16). To compare draft counts without loading the model each time, name a file in `B4A_DRAFTS` and write the number into it: it is read before every step.

### 6.2 DFlash2 drafter

`src/draft_flash.hpp` holds the DFlash2 drafter. It is a five-layer transformer with a 2048-token window. It proposes a block of 8 tokens at once, or of 16 (Muse-Glimmer). It reads the inputs of five layers of the main model, and it keeps its own cache.

- The file is a GGUF or a "DF2P" pack (the Strata format). The pack shares the main model's vocabulary (`flash::`'s header reader).
- For models with a different vocabulary, the drafter's tokens are matched to the main model's tokens by text. Bonsai Loop4 does this (FULL_README.md, "Bonsai Loop4 and DFlash2").
- Layer offsets: `engine.hpp` (around line 449) maps the drafter's taps to the main model's layers. For Loop4, layers 32 and up are shifted by 4 because of the loop. The code says this directly: "Loop4 has 4 more layers than the model the drafter was made for".
- The engine keeps a running average of how many guesses were right (`learn()` in `engine.hpp`). If it falls below 0.7, drafting rests for 24 tokens.

Milestone condition for a drafter: the output must be token-for-token identical to plain greedy decoding, or the differences must be explained by a near-tie that batch size alone also flips (DESIGN.md, milestone 6).

### 6.3 DSpark (Inkling 2 only)

`src/draft_spark.hpp` holds the DSpark drafter for Inkling. It has three layers, a block of 8 places, and four taps into the main model's states. It is used only by `src/engine_inkling.hpp`. You do not need it for a new model unless the model ships a DSpark drafter.

### 6.4 Vision encoders

A vision encoder turns pixels into rows that replace token embeddings. Its file is the model's `mmproj` GGUF.

- The code is `src/vision_qwen.cpp`, built by `build_vision.bat` into `bin\vision_qwen.dll`. The host loads it before the model, so the model sizes itself around the VRAM it keeps (about 0.21 GiB).
- Matrices, queries and keys are fp16. bf16 gave a cosine of 0.72 against the reference on one token, because attention scores reach 70 (DESIGN.md, "Images").
- The check was against a numpy version of the same graph, which matches llama.cpp's CPU output. Seven images gave a mean cosine of 0.9988 or better.
- Positions use M-RoPE. An image's rows share one time and differ in row and column (`fill_step` with `axis[]` in `engine.hpp`).
- Each row gets an id from the image's content. That lets matching, checkpoints and saved files work unchanged.

For a model with no vision encoder, the omni helper (`serve/omni.py`, LFM3-Omni-2B in a second process of this engine) describes images for it. The main model sees only the omni model's words.

Muse-Glimmer's encoder (projector `muse-glimmer-1.5`) has heads of 96 numbers and looks at windows of 32 x 32 cells in most layers; its cells are put in window order at the start and back at the end.

Inkling's encoder is the odd one in `vision_qwen.cpp`:

- Patches of 20 x 20 pixels, so one row covers 40 x 40. The module reports that as `cell`; the host passes it to the server in the `ready` event, and `pictures.py` sizes the image for it.
- Images are not stretched to fit. They keep their size (or shrink to the token limit) and are filled up with black to the right and below. Inkling's own preprocessor fills with a value just below black (-1 of 255), which the 8-bit interface cannot carry.
- A summary token takes part in the layers and is dropped at the end. It sits after the patches, so that groups of 2 x 2 stay aligned.
- Its attention scores reach 125. The other encoders' fixed offset (`exp(score - 20)`) would overflow there, so `attention_wide` subtracts the best score so far and scales down what it has summed up when a better one turns up.
- Against PyTorch in double precision, the rows differ by 0.3 % on average and 2.2 % at worst.

---

## 7. The server side

The server has three parts:

- `serve/server.py` is the Python web server. It serves the chat page, the monitor and the API. It renders chat templates, parses tool calls, and manages which model is loaded.
- `src/serve.hpp` and `balrog.exe --serve` form the process that talks to the GPU. The two talk over pipes, with one JSON line per event. Beside `gen` there is `aside`: a request that does not wait. The process copies the context to RAM with `mark`, answers, and goes back with `rewind`, so a module needs nothing new for it. `python src/test_aside.py bin/balrog.exe MODEL.gguf` checks that the reply it interrupts comes out the same.
- The module DLL is loaded by that process.

If the GPU fails, only the second process dies. The page stays up.

### 7.1 The model entry in `models.json`

Add an object to the `models` list. The keys are checked by `read_models()` in `serve/server.py` (around line 974). An unknown key stops the server with an error. Known keys:

| Key | Meaning |
|---|---|
| `id` | The name clients use. Must be unique. |
| `file` | The main GGUF. `%NAME%` is replaced by an environment variable. |
| `drafter` | The MTP or DFlash2 file, if any. |
| `draft` | How many drafts to ask for. |
| `vision` | The `mmproj` file, if any. |
| `template` | A Jinja chat template file (for a GGUF without one). |
| `tokenizer` | For a model file without a tokenizer: a GGUF of the same model, or its `tokenizer.json`. |
| `image_tokens` | The most tokens one image may take. |
| `context` | The context size. |
| `kv` | The cache format, for example `int8`, `int8/int4`, `tq4`. Which ones a model has: `formats()` in `serve/options.py`, which must agree with `find_kv` of its engine. |
| `batch` | The prompt batch size. |
| `vram_gib`, `kv_in_vram` | Memory options (see the options table in FULL_README.md). |
| `temp`, `no_think` | Defaults for requests that do not set them. |

If a file is missing, the server prints `left out <name>` and carries on without that model. Two entries with the same `id` stop the server.

Use an existing entry as the template. `models.json` in the repo has nine.

To let the page download the model, add its files to `FILES` in `tools/make_downloads.py` and run it. It asks Hugging Face for the exact version, sizes and checksums, and writes `serve/downloads.json`. The server fetches nothing that is not in there.

### 7.2 Chat template

The chat template comes from the GGUF's `tokenizer.chat_template` key. `src/tokenizer.hpp` reads it (around line 61). Use `template` in `models.json`, or `--template` on the command line, for a GGUF that has none.

In `serve/server.py`:

- `compile_template()` (around line 279) compiles the template with Jinja. It accepts a `{% generation %} ... {% endgeneration %}` block (the `Generation` extension, around line 267).
- `App.prompt()` (around line 669) renders the messages. Images, recordings and videos are handled in `clean_messages()` and `Media`. A template that cannot place images gives the error "this model's chat template does not place images".
- If the template contains the effort list `('xhigh', 'high', 'low', 'off')`, the server accepts a reasoning effort setting (`self.efforts`).

### 7.3 Tool-call parser

Tool calls are parsed as the text streams in. Two parsers exist:

- `Parser` (around line 417). It reads the XML form `<tool_call>` ... `<function=...>` ... `</function></tool_call>`, which is the Qwen form.
- `InkParser` (around line 479). It reads Inkling's control tokens. The engine passes them through as U+F8FF followed by the token name.

The choice is in `complete()` (around line 889): `InkParser(...) if e.ink else Parser(...)`. `e.ink` is true when the template contains the Inkling marker `<|content_invoke_tool_json|>`.

For a new model:

- If its tool calls use the Qwen XML form, you need no code. The `Parser` handles it.
- If its messages start with a token that no model here uses yet, add that token to the list of message markers in `src/serve.hpp` ("Checkpoints belong where"). Without it the server takes no checkpoints, and a model with layers that see only a window rereads the whole conversation for every new question. `"marks"` in `/api/state` must be above 0 after a request, and the second question must come back with a large `cache_n`. If its thinking does not stand between `<think>` marks, teach the loop guard there, too (`thinking`).
- If it uses another form, write a class like `InkParser`: a `feed(text, last)` that returns (kind, value) pairs, and a `call(raw)`. Then add a rule to choose it. Add tests to `serve/test_parser.py`.
- A call that is cut off must never be passed on as a call. `Parser` does this (DESIGN.md, "Server").

Thinking: the template receives `enable_thinking`. A request can add `:no-think` to the model name. Inkling needs a special opening text when there is no thinking and no tools: `App.prompt()` appends `InkParser.OPEN` (line 684).

### 7.4 `start-<model>.bat`

The project rule (from the maintainers' notes) is that every model gets its own start file. It launches the server with the settings that were tested. Copy `start-qwen4.bat` or `start-swift-1.5.bat`. Keep the same shape:

```
@echo off
rem <Model name> (<quant>)
rem   <context>, <cache>, <drafter and draft count>. Settings from results-<model>-a770m.txt.
setlocal
if not exist "%~dp0local-paths.bat" ( ... )
call "%~dp0local-paths.bat"
python "%~dp0serve\server.py" "%MODEL%" --mtp "%DRAFTER%" --draft N -c CONTEXT --kv CACHE --batch BATCH --open %*
if errorlevel 1 pause
```

Use the exact settings from the results file. Do not guess. Note the power setting in the file's comments if it matters.

Before you recommend a model for agents, give it a long planning task with many moving parts, several times, at its own sampling settings. `python serve/test_planning.py http://127.0.0.1:8484 --seeds 4` does this against a running server. Count the replies that repeat themselves without end, and write the counts in the results file. Short questions do not show this: Qwen4 Compact got 69 of 72 of ours right and still got stuck in real agent work (results-compact-loops-a770m.txt).

### 7.5 `local-paths.example.bat` and `local-paths.bat`

Add one `set "NAME=C:\models\..."` line for each file your entry uses. Put the same names in `local-paths.example.bat`, which is committed. Do not commit your own `local-paths.bat`, which is git-ignored and holds your paths.

### 7.6 Results file

Write `results-<model>-a770m.txt` (section 5.6). Keep it in the repo root beside the others. The table in FULL_README.md links to it.

### 7.7 README

Add a short row to the model table in the main `README.md` (type, download size, speed, one remark). Add a full row to the "Models" tables in `docs/FULL_README.md`. Give the model, the drafter, the code and prose speeds, the long-context speed and the recall. Add a line to "Known limits" for anything that is not yet tested.

### 7.8 Credits and licences

Keep credit for every piece of code taken from another project. The project rule is to record it, and to keep balrog4arc's licence (Apache-2.0) compatible with all of it.

`third_party/NOTICE.txt` has three sections:

- **COPIED INTO THIS REPOSITORY.** Code or data copied in. Its licence must travel with the copy.
- **USED AS A REFERENCE.** Our own code, written from another project's design or behaviour. Name the project, its licence, and the files it influenced.
- **DATA.** Generated or measured data.

Update the file in the same change that brings something in. Licences that are MIT or Apache-2.0 are compatible. The file lists one project that needs a licence check before use (Oceanus). Models keep their own licences, and no weights are in the repo.

Do not link llama.cpp or any other engine into a module or the host. The repo uses llama.cpp's output as a test reference only (NOTICE.txt).

---

## 8. Contribution checklist

Before you open a pull request, check each item.

**Build**

- [ ] `build_module.bat <name> "<model>"` runs without error.
- [ ] `tools\check_registers.py` passes. The DLL has only 128-register kernels.
- [ ] The build log has no spill lines.
- [ ] `<name>` is a new name. Different quants have different names.
- [ ] You did not edit `modules\<name>\config.hpp` by hand. It is generated.

**Code**

- [ ] No 256-register flags, no `grf_size<256>`.
- [ ] `dpas` loops are unrolled. The 8-token form is used.
- [ ] Every local-memory launch goes through `launch_esimd`.
- [ ] No `sycl::min` or `sycl::max` in ESIMD kernels.
- [ ] `sycl::group_barrier(it.get_group())`, not `it.barrier()`.
- [ ] No 32-bit shift by 32. Convert to 64 bits first.
- [ ] No `es::reduce` with `std::bit_or` on `uint32`. OR by hand.
- [ ] No variable or parameter named `OUT`.
- [ ] Allocations are in blocks of 256 MiB to 1 GiB, and nothing is allocated during a pass.
- [ ] Recordings are made anew after `renew_after()` launches (`src/recordings.hpp`), `python serve/test_recordings.py` passes, and the same question asked 14 times stays as fast as at first.
- [ ] A new format has all its parts: the enum, `MTr<>`, `ggml_type()`, `with_fmt()` or `with_mfmt()`'s count, `block_info()`, and the script's tables.

**Correctness**

- [ ] A bench compares each new kernel with plain CPU code, on real weights where possible, and it passes.
- [ ] Dense formats are checked against llama.cpp's decoder.
- [ ] `balrog --kl` against llama.cpp's saved logits: the numbers are recorded, with the context length.
- [ ] Batched and short-pass KL are both recorded.
- [ ] A long-context recall test is run with a filled window, not only the spread test, before you claim a long context.

**Server**

- [ ] `models.json` entry added. Every key is a known one.
- [ ] Chat template compiles. Tool calls parse. A cut-off call is not passed on.
- [ ] `start-<model>.bat` added, with the tested settings.
- [ ] `local-paths.example.bat` lists the new names. `local-paths.bat` is not committed.
- [ ] `results-<model>-a770m.txt` added, with every number and every failure.
- [ ] Model row in `README.md`; model rows and known limits in `docs/FULL_README.md` updated.
- [ ] `third_party/NOTICE.txt` updated for everything copied or referenced. Licences are compatible.

**Process**

- [ ] No speed is claimed without a saved log.
- [ ] `module_api.h` is unchanged, or `B4A_API_VERSION` is bumped and the host is updated.

---

## Known gaps

- **Tokenizer.** A model with a new pre-tokenizer rule needs work in `src/tokenizer.hpp` (and possibly `src/unicode_ranges.hpp`). Read how the existing rules are chosen before you add one.
- **`ggml_type()` defaults.** A new type that is missing there maps silently to the default. Add a case for every new value.
- **Expert profiles.** A usage profile is saved by `--save-profile` and read by `--profile`. `tools/merge_profiles.py out.bin in1 in2 ...` adds several together.
- **Only the A770M has been tested.** The A770 should run the same binary, but there is no measurement of it yet.
