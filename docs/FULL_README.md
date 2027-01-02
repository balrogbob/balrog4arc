# balrog4arc: the full README

This is the long README: every feature in detail, how it works, every option, the exact model files and all measurements. For a short overview and the setup, see the [main README](../README.md). Commands and paths are meant from the main folder of the repository.

balrog4arc is an LLM inference engine written from scratch for the Intel Arc A770M and A770 (16 GB), using SYCL on Level Zero under Windows. It runs one purpose-built module per model quant, and it is experimental. Seventeen models run in it today, from 9 GB to 157 GB on disk, among them Qwen4-35B-A3B and Qwen3.8 Flash Next; they are listed in [Models](#models). Each has a start file that launches the server with its tested settings. The design and the open milestones are in [DESIGN.md](../DESIGN.md).

It comes with a chat page, a live monitor and an OpenAI-compatible API, so coding tools can use it.

## 🧩 New: more of the model on the card, and models that do not quite fit

**Windows was quietly taking video memory away.** After a day of use, the free memory on the card lies in pieces, and Windows moves large blocks to system RAM without telling anyone. The engine now asks for blocks of 32 MiB and joins them into one range. The same card, the same file and the same text:

| | On the card | Experts or layers in system RAM | Writing |
|---|---|---|---|
| Qwen4-35B-A3B, 128K context | 10.3 → **11.8-12.3 GiB** | 3,470 → 1,630-2,113 of 10,496 experts | 37-43 → **52-55 tok/s** |
| Qwen3.6-35B-A3B, 128K context | 10.3 → **11.8-12.3 GiB** | 3,383 → 1,734-2,180 of 10,496 experts | 55 → **56-59 tok/s** |
| Muse-Glimmer 1.5 30B, 32K context | 11.1 → **12.8 GiB** | 14 → 3 of 48 layers | 15 → **31 tok/s** |

How much fits depends on what other programs hold at the time. In the lower runs Windows Explorer alone had 2 GB of the card. Muse is compared with the same new engine using large blocks. The engine before it could not put layers in system RAM at all.

**A dense model that does not fit now runs a little slower instead of not at all.** Part of its layers wait in system RAM: they are copied to the card when it is their turn, or the processor computes them while the next one is copied. The engine finds the split by itself. This makes smaller cards possible:

| Muse-Glimmer 1.5 30B (12.4 GB file) and its drafter, 16K context | Layers in system RAM | Writing |
|---|---|---|
| 16 GB card, 32K context | 3 of 48 | 31 tok/s |
| 16 GB card, 128K context, with the image encoder | 12 | 10 tok/s |
| limited to what a 12 GB card has free | 16 | 12-14 tok/s |
| limited to what an 8 GB card has free | 40 | 5-6 tok/s |

The two smaller sizes were set with `--vram-gib` on the A770M. Expert models shrink further with less loss: Inkling-2-Mini writes [32 tok/s in 6.2 GiB](#models).

**Arc B580 (12 GB) and Pro B60 (24 GB):** the memory side is ready for these sizes, but the engines do not run on them yet. Their matrix units need kernels of their own, and nobody here has such a card to test with. The port is on the list. It will happen much sooner if someone donates a Battlemage card :)

Details and all runs: [results-spill](../results-spill-a770m.txt). What we learned about the card on the way is in the [module guide](MODULE_GUIDE.md).

## 🎬 New: videos with sound, five seconds at 1280 x 704 in three minutes

**Describe a scene, and get a video with voices and sounds.** [LTX-2.5](https://github.com/Lightricks/LTX-2), a model with 22 billion parameters, runs on a 16 GB Arc A770M.

![Four frames of a video: a brass robot in a sunlit bakery sets down a tray of croissants](images/ltx-video.jpg)

*Made from words alone. The description also gave the robot a line to say: "Good morning! The croissants are fresh from the oven."*

- **From words, or from pictures:** a picture can be the first frame, the last one, or any between, and the video moves from one to the next.
- **On its own tab, or in a chat:** the chat model writes the description, can draw the first frame itself, and goes on from the end of an earlier video.
- **Nothing is lost:** close the page, or restart the server, and a video goes on from its last finished pass.

| Size | Length | Time |
|---|---|---|
| 512 x 320 | 1.4 s | 44 s |
| 768 x 448 | 3 s | 69 s |
| 1280 x 704 | 5 s | 3 min 8 s |

Reading a new description takes up to 5 minutes more from a slow USB disk, and the first video after a start waits for the model. How to set it up: [Make videos](#make-videos). Measurements: [results-ltx25-a770m.txt](../results-ltx25-a770m.txt).

## 🧊 New: from words to a 3D model, ready for a game or a printer

**Ask for a thing, and get it as a textured 3D model.** The chat model has [MOSS-Image](https://github.com/OpenMOSS/MOSS-Image) paint the thing from its four sides, and [Pixal3D](https://github.com/TencentARC/Pixal3D) turns that sheet into a solid model on the same 16 GB card.

![Above: a sheet with four views of a fox with a green scarf. Below: the 3D model made from it with 100,000 triangles, and with 5,000 triangles without and with its relief map](images/pixal3d.jpg)

*The sheet that MOSS-Image painted, and the model made from it: 100,000 triangles, then 5,000 without and with the relief map.*

- **Any number of triangles**, from 500 to 2,000,000, chosen afterwards and as often as you like. One detailed model gives the version for a render and the light one for a game on a phone.
- **The relief map keeps the detail.** Folds, seams and fur that few triangles cannot hold are baked into a normal map that fits exactly that model.
- **Closed and clean:** one closed skin, with maps for color, roughness, metal and ambient occlusion, and a 16-bit height map for displacement and parallax. Download it as `.glb`, `.stl` for printing or `.obj`.
- **Your pictures, too:** drop a sheet with four views, or one picture of the front, on the **3D** tab.

About a minute and a half for a figure, three minutes for a thing that fills its box, like a chest. How to set it up: [Make 3D models](#make-3d-models). Measurements: [results-pixal3d-a770m.txt](../results-pixal3d-a770m.txt).

## 🎨 New: ask for "make pretty beach", and the chat model paints it, checks it and changes it

**The chat model can show instead of tell.** It turns a few words into a full prompt, has [MOSS-Image](https://github.com/OpenMOSS/MOSS-Image) paint the picture on the same card, looks at the result, and only then puts it into its reply. Ask for a change, and it marks the place itself and has only that part painted again.

![Left: a sunny beach with palm trees, made from the words "make pretty beach". Right: the same beach with a small wooden sailboat on the water, everything else unchanged](images/chat-pictures.jpg)

Both pictures are from one chat with Muse-Glimmer-1.5-30B on an A770M laptop chip with 16 GB. These were the user's only words:

| What was typed | Until the picture was in the reply |
|---|---|
| "make pretty beach" | 84 s |
| "add a small wooden sailboat on the water, keep everything else the same" | 92 s, and 93% of the pixels are exactly the same |

- **Both models on one 16 GB card:** they take turns, and the server swaps them by itself. The swaps take a little under half of the time above; painting took 14 and 18 s, and the chat model's thinking and writing the rest. The first picture after a start takes longer, while the files are read from the disk.
- **It checks its own work:** a chat model with vision gets the picture before you do and can try again. One without vision can make pictures, too, but not check them.
- **Your pictures, too:** attach one to the chat and say what to change, or paint over the place yourself on the **Pictures** tab.
- **Keep them all:** **Download catalog** saves every picture on that tab with its prompt and settings, as a page that works without the server.

It all runs on your own computer, without an online service. How to set it up: [Make pictures](#make-pictures). Measurements: [results-moss-a770m.txt](../results-moss-a770m.txt).

## 🔍 New: pictures at 4096 x 4096, with detail down to the fibers

**A 1024 x 1024 picture becomes 4096 x 4096 in about 26 seconds, on a laptop's 16 GB card.** [SeedVR2-7B](https://github.com/ByteDance-Seed/SeedVR) keeps the picture and adds the fine detail that a plain enlargement cannot have.

![Left: a wooden boat on a mountain lake. Middle: a part of it, enlarged the usual way, soft. Right: the same part from SeedVR2, with single fibers of the rope](images/seedvr2.jpg)

*The whole picture, a part of it enlarged the usual way, and the same part from SeedVR2, pixel for pixel.*

- **While making pictures:** set **Enhance** to 2 x or 4 x, or press **Enhance** on a finished card.
- **For your own pictures:** drop one on the **Pictures** tab and choose **Enlarge this picture**. "Same size, cleaner" sharpens it without enlarging it.
- **In a chat:** ask for the picture in high resolution, and the chat model can have it enlarged.

Best for realistic pictures. It invents plausible detail, so it cannot show what a blurred plate or face really looked like. How to set it up: [Make pictures larger](#make-pictures-larger). Measurements: [results-seedvr2-a770m.txt](../results-seedvr2-a770m.txt).

## 🛟 New: a computer dies in the middle of a reply, and another one finishes the sentence

**Put several computers behind one address, and a reply survives the one that was writing it.** The relay knows the exact text the model has written so far. When a computer fails, another one with the same model reads the conversation and goes on from that spot: no text lost, none repeated, and the person sees a short message about the delay. It works in the middle of thinking and before a tool call, too.

Measured with two servers behind an encrypted relay, one of them killed while it was writing (SmolSwarm-9B, both servers on one A770M; [details](../results-relay-a770m.txt)):

| Killed during | Pause | Text lost or repeated |
|---|---|---|
| A story | 2.1 s | none |
| Thinking | 2.1 s | none |
| Text before a tool call | 2.1 s | none, and the same tool call |
| A conversation of 15,800 tokens | 11.4 s | none |

- **No open ports:** the computers connect out to the relay, so they can sit behind any router or firewall.
- **Everyone stays with their context:** a conversation goes back to the computer that has read it already.
- **The relay is one Python file** plus the chat page. It runs on a small Linux server and needs no GPU.
- **Other OpenAI-compatible servers can join**, such as [Balrog4CPU](https://github.com/balrogbob/Balrog4CPU) or llama-server. They share the work, but cannot go on with a reply that another computer began.

Made for an office or a group with a few cards. Replies have to be streamed for this; without streaming, the request is asked again from the start. After the move the wording can differ slightly from what the first computer would have written. It has not been tested between computers in different places yet. How to set it up: [Many computers behind one address](#many-computers-behind-one-address).

## 🚀 Run a whole team of agents on one graphics card

**balrog4arc remembers every agent's context, so agents can take turns on one model without reading everything again.** Most agent requests repeat tens of thousands of tokens: the system prompt, the tool descriptions and the work so far. Without a cache for each agent, every switch between them can mean reading all of that from the start. Here an agent picks up where it left off.

Five agents from a coding tool, sharing one Inkling-2-Mini on an A770M laptop chip, in real use:

| 58 requests in a row | |
|---|---|
| Prompt tokens the agents sent | 2,082,081 |
| **Taken from saved context** | **1,849,319 (88.8%)** |
| Actually read | 232,762 |
| First request, nothing saved yet (34,656 tokens) | 58.8 s |
| **Median request with saved context (38,453 tokens)** | **9.5 s, reply included** |

**Those 58 requests took 13 minutes of work. Reading the reused tokens again would have added about 50 more**, at the speed of that first request. The agents still run one at a time, but each turn is short, because only the new part of its prompt has to be read. Every request is in [results-agents-a770m.txt](../results-agents-a770m.txt).

**It is backed by storage, and it is automatic:**

- **In VRAM:** the conversation that is running.
- **In system RAM:** the other agents' conversations, up to 8 GiB (`--park-gib`), along with points inside each one to go back to.
- **On disk:** when a model is swapped out or the server closes, its conversations are saved to files, up to 8 GiB (`--keep-gib`). One that system RAM has no more room for goes to a file as well. The seven newest stay even beyond the 8 GiB, as long as the drive keeps 1 GiB free (`--keep-chats`; if you set `--keep-gib` yourself, that is a fixed limit). When the model comes back, even after a restart, it finds the saved conversation that best matches the new prompt and carries on. With 14,000 tokens in context, loading that took 0.1 to 0.3 s.

So one agent can run on Inkling and the next on SmolSwarm: requests queue up, the server swaps the models, and each finds its context again. There is nothing to call and no slot to manage; any tool that uses the OpenAI-compatible API gets it. It is on by default; `--keep-gib 0` turns it off.

Other engines have pieces of this. llama.cpp can write a conversation to a file and load it again when a client asks for it, and server engines such as vLLM can keep context on SSDs with add-ons like LMCache. Here it is built in, on by default with several models, and made for one 16 GB card at home.

Limits: a crash loses what was only in RAM, and conversations that no longer fit the limits are dropped, oldest first. **The files hold what was said**, so treat `cache/` as private.

## 🔥 47 GiB of experts on a 16 GB card, at up to 27 tok/s

**Qwen3.8 Flash Next** and its fine-tune **Swift** have experts that take three times the memory of the card. They run because the card and the processor share the work:

- **The CPU computes the experts that are not on the card**, straight from where they lie in RAM. An expert is 2 MB, its result is 10 KB, so almost nothing crosses the bus. The card does everything else at the same time.
- **A small share still crosses the bus** (12% by default), so that experts in use move onto the card and stay for the next words.
- **An MTP layer drafts 3 words ahead**, and all four are checked in one pass.

What each step brought, Swift Flash Next, writing 300 tokens through the server at 65,536 tokens of context:

| | Code | Story |
|---|---|---|
| Missing experts fetched over the bus | 10.2 tok/s | 8.9 |
| The same, with drafting | 9.1-10.1 | 7.4 |
| Missing experts computed by the CPU, with drafting | 17.1-17.7 | 17.0 |
| And only 8-15% of them sent over the bus | **20-25** | **18-19** |

18,383 tokens into a conversation it writes code at 27 tok/s. The last two rows were measured at a CPU limit of 50 W, the first two at 25 W. Details: [results-flash-next](../results-flash-next-a770m.txt).

### Find the best split for your computer

12% is the best share here, with this processor and this bus. Another computer may want another one. `tune.bat swift-flash-next` finds it: the model writes four texts, then every setting is timed on the same tokens, in changing order. It takes about 6 minutes after loading. Stop the server first.

It tries 0 to 40% of the missing experts over the bus, then 0 to 32 experts moved onto the card after each token. The fastest goes to `tuning/<module>.txt`, and every later start uses it. A setting must be at least 4% faster than the usual one to be taken. `B4A_SPLIT` and `B4A_SWAPS` still win over the file, and deleting the file goes back to the usual settings. Tune again when you change the processor's power limit.

This works for Qwen3.8 Flash Next and Swift Flash Next. For all other models it says that there is nothing to tune.

### The processor matters: VNNI, even where it is said to be missing

The CPU kernels use AVX2, and VNNI where the processor has it, which is up to 30% faster on some formats. **Do not trust feature lists here.** Many say that Intel's 12th generation has no VNNI, probably because AVX-512 VNNI is switched off there. The i7-12700H in this machine runs the AVX-VNNI instructions, with exact results. Windows 10 under Hyper-V even reports them as missing, so the engine tries one instead of asking. `bench_cpu` shows what your processor can do. On processors with fast and slow cores, the work stays on the fast ones.

### Where to put the files

- **The n-gram table** (28.8 GB) is read in tiny pieces, 16 for every word. Put it on the drive that is best at small reads, an NVMe if there is one. The Coder, Flash Next and Swift share the same table: keep one copy and name it in `B4A_NGRAM`. Free RAM is used to hold as much of it as fits.
- **The experts** are read once, when the model loads. A slow drive only makes the start longer: 47 GiB took 3 minutes at 320 MB/s and 14.5 minutes at 66 MB/s.
- **Saved conversations** (`--keep-dir`) can be several GB each. A second drive is a good place.
- This machine holds many models for testing, on several USB drives. With one or two models on an NVMe you will not run into most of this.

## 🎉 A looped Bonsai with a drafter that speaks another vocabulary

**Ternary-Bonsai-2.5-27B-Loop4 now runs with DFlash2 drafting, and writes about 48% faster for it!** This is a dense 27B model with ternary weights that runs four of its layers twice. Its drafter was made for a *different* model, Qwen3.8-27B, and knows only 129,006 tokens where Bonsai knows 248,320. We match the two by the text of each token, shift the layers the drafter listens to past the loop, and it works!

| What it writes (400 tokens, greedy) | Alone | With DFlash2 | Gain |
|---|---|---|---|
| Refactor a function, add tests | 29.8 tok/s | **64.0 tok/s** | **+115%** |
| Python class | 30.2 tok/s | **55.4 tok/s** | **+83%** |
| Markdown table | 29.9 tok/s | 50.6 tok/s | +69% |
| C++ queue | 29.3 tok/s | 48.2 tok/s | +65% |
| HTML page | 29.7 tok/s | 44.0 tok/s | +48% |
| Technical explanation | 29.8 tok/s | 36.6 tok/s | +23% |
| Short story | 30.2 tok/s | 29.7 tok/s | none |
| **All seven, total time** | **29.9 tok/s** | **44.3 tok/s** | **+48%** |

The whole thing fits in 9.7 GiB of VRAM at an 8K context, and it found 20 of 20 hidden facts in 114,046 tokens of text. To run it: `start-bonsai-loop4.bat`. Details are in [Bonsai Loop4 and DFlash2](#bonsai-loop4-and-dflash2).

![The monitor during a 112,277-token read: reading starts at 1,567 tokens per second and falls to about 400 as the context fills](images/monitor-long-read.png)

*Qwen3.6: one request with 112,277 tokens of source code, read from scratch in 3 min 2 s on an A770M laptop chip: 1,567 tok/s in the first batch, 618 on average. The reply follows at 43 tok/s.*

## What it can do today

These figures are for Qwen3.6.

- **Read** a 126K-token text in 3.6 minutes. The engine's earlier path took 25.7.
- **Write** at 59 to 101 tok/s in a short chat through the server, and about 46 tok/s with 126K tokens in context.
- **Work in a coding tool.** In opencode it fixed three bugs and added two features to a small project in 6 min 53 s, and passed 7 of 7 tests it had not seen. It did not solve a harder task. Both are described in [A real coding session](#a-real-coding-session).
- **Remember.** Going back in a conversation, or switching between several agents, does not mean reading everything again: [88.8% of 2 million prompt tokens](#-run-a-whole-team-of-agents-on-one-graphics-card) came from saved context.

## Speedups at a glance

Each row shows a measured before and after. Numbers come from the logs linked in the sections below.

| Change | Before | After | What it does |
|---|---|---|---|
| Expert lodging | 63.8 tok/s (0 cached, fixed) | 78.5 tok/s | Hot experts use the empty rows of the KV cache. See [Expert lodging](#expert-lodging). |
| Usage profile for expert placement | 63.8-66.9 tok/s (no profile, 4 held-out prompts) | 72.1-81.0 tok/s | Places the experts that are used most often in VRAM. |
| Video memory in blocks of 32 MiB | 37.4-43.0 tok/s (Qwen4, 128K) | 51.9-55.2 tok/s | Windows leaves small blocks on the card, so 1.5 to 2 GiB more of the model stays there. See [results-spill](../results-spill-a770m.txt). |
| Whole KV cache in VRAM | 7.6 tok/s (131,072 cached, 32,768 in VRAM) | 40.2 tok/s (all in VRAM) | Keeps the KV cache in VRAM instead of system RAM. |
| Attention work in 4,096-token steps | 32.3 tok/s (131K, lodging) | 41.2 tok/s (131K, lodging, finer steps) | Sizes attention work in 4,096-token steps and splits cache blocks more finely. |
| Recorded SYCL command graphs | Launch: about 4 us | 2.7 us | Records each token's kernels once and replays them. Q8_0 2048 x 512 kernel: 7.5 us to 3.9 us. |
| Batched prompt reading | 81.8 tok/s (126K-token text, 4 tokens per pass) | 576 tok/s (batches of 2,048) | Reads up to 2,048 tokens per pass on the XMX units. 1,125 tok/s over the first 32K. See [Prompt reading](#prompt-reading). |
| DFlash2 drafting (Bonsai Loop4) | 29.9 tok/s (seven prompts) | 44.3 tok/s | Drafts up to 7 tokens with a small second model. See [Bonsai Loop4 and DFlash2](#bonsai-loop4-and-dflash2). |
| MTP drafting | 81.0 tok/s (coding), 81.4 (prose) | 104.7 (coding), 92.2 (prose) | Drafts tokens with the MTP layer and checks them in one pass. See [MTP drafting](#mtp-drafting). |
| Qwen4's own MTP layer | 43.5 tok/s (code), 45.5 (prose) | 76.3-78.6 (code), 70.6-71.4 (prose) | 3 drafts from blk.40 of the model file; DFlash2 gave 58.1 and 47.2. See [Models](#models). |
| One kernel for Qwen4's stream mix | 42.3 tok/s | 44.6 tok/s | SiLU, the up matrix and the mix of the four streams in one kernel instead of three. |

The machine and model are described in [Test setup](#test-setup).

## Against llama.cpp on this card

The same files and the same text, on the A770M. llama.cpp is the Vulkan build b13368, which runs on this card; its SYCL build crashes on this machine. SmolSwarm and Qwen3.6 were measured with `llama-bench` (pp512, pp8192, tg128, all layers on the GPU, which they fit). Qwen4 needs its n-gram table passed with `--ple`, which only `llama-server` takes, so it was measured there with llama.cpp's own fitting (prompts of 538 and 9,677 tokens). Ours: `balrog.exe` on the first 512 and 9,664 tokens of the same text, context 16,384, int8 cache. Writing speeds for ours are from the [Models](#models) table.

| Model | Reading ~512 tokens | Reading ~9.7K tokens | Writing | Writing, with our drafter |
|---|---|---|---|---|
| SmolSwarm-9B (Q4_K_M) | 681 → 1,597 tok/s (2.3x) | 383 → 1,531 (4.0x) | 39.1 → 48 (1.2x) | |
| Qwen3.6-35B-A3B (APEX-I-Mini) | 224 → 1,019 (4.5x) | 174 → 1,610 (9.3x) | 50.8 → 80.9 (1.6x) | 102.8 (2.0x) |
| Qwen4-35B-A3B (GSQ-RCO IQ3_XXS) | 133 → 850 (6.4x) | 152 → 1,041 (6.9x) | 33.6 → 43.5 (1.3x) | 76.3-78.6 (2.3x) |

**Reading prompts is where the difference is: 4 to 9 times faster at 9.7K tokens.** llama.cpp leaves Arc's matrix units unused under Windows (its Vulkan build turns them off on Alchemist, because Intel's driver fails its tests), while our prompt kernels run int8 on them. Writing is 1.2 to 1.6 times faster alone and up to 2.3 times with a drafter: there both engines mostly wait on memory. Raw numbers: [results-llamacpp-a770m.txt](../results-llamacpp-a770m.txt).

## What sets it apart

Each point links to where it was measured.

- **Replies that outlive the computer writing them**: behind the relay, another computer goes on from the same spot, 2.1 s later in a short chat ([Many computers behind one address](#many-computers-behind-one-address)).
- **Context that outlives the model, in RAM and on disk**: five agents sharing one model took 88.8% of their prompt tokens from saved context ([Run a whole team of agents](#-run-a-whole-team-of-agents-on-one-graphics-card)); going back, switching conversations, or swapping models keeps what was read; a swap with 14,000 tokens in context took 13 to 16 s and kept 13,984 of them ([Several models behind one address](#several-models-behind-one-address)).
- **Int8 prompt kernels on the XMX units**: 4 to 9 times llama.cpp's reading speed (above), and 576 tok/s over a 126K-token text where 4-token passes gave 81.8 ([Prompt reading](#prompt-reading)).
- **Experts that move while it runs**: experts that did not fit sit in the empty rows of the KV cache until the context needs them, 63.8 → 78.5 tok/s, with no restart ([Expert lodging](#expert-lodging)). Those still in system RAM trade places with the least used ones on the card: 81 → 96 tok/s ([Expert trading](#expert-trading)). A usage profile places the most-used experts in VRAM: 63.8-66.9 → 72.1-81.0.
- **Drafting that never changes the text**: MTP layers, DFlash2 and DSpark drafters, checked token for token against plain greedy output; up to 2.3 times faster writing, including drafters made for another model's vocabulary ([Bonsai Loop4 and DFlash2](#bonsai-loop4-and-dflash2)).
- **Long contexts in 16 GB**: 114K to 126K tokens with all of them found again (20 of 20 or 24 of 24 hidden numbers), and eight cache formats down to 2-bit TurboQuant ([TurboQuant and the other cache formats](#turboquant-and-the-other-cache-formats)).
- **One module per model quant**, built for that file's formats, so each model gets kernels for exactly what it holds ([Build and run](#build-and-run)).

## Chat page, monitor and API

```
serve.bat "path\to\model.gguf" --mtp "path\to\mtp.gguf"
```

Then open http://127.0.0.1:8484. `start-qwen3.6.bat` and `start-bonsai-loop4.bat` do all of this with the settings that tested best for each model: copy `local-paths.example.bat` to `local-paths.bat`, put your model paths in it, and double-click. The server needs Python 3.11 or newer with the packages in `requirements.txt`, and a module built as described in [Build and run](#build-and-run).

- **Chat:** thinking shown apart, code blocks, text files, Word and PowerPoint files and images as attachments. Chats are [saved as files](#saved-chats) and are there in all your browsers.
- **While it works:** you need not wait for the reply to end. See [Talk to the model while it works](#talk-to-the-model-while-it-works).
- **Monitor:** reading and writing speed, GPU temperature and power, CPU use (the whole system and the engine), video memory, experts in VRAM (and how many lodge in unused cache, so you can see how far it drops as the context fills), the expert cache since loading (runs from VRAM and from RAM, experts copied in), drafts accepted, prompt cache hits, and every request with its input and output.
- **Model:** every setting of the chosen model, such as context length, cache format, drafting and memory. **Reload with new configuration** loads it again with them, after the reply at work. See [Change a model's settings](#change-a-models-settings).
- **API:** `/v1/chat/completions` with streaming and tool calls, `/v1/completions` and `/v1/models`. Use `http://127.0.0.1:8484/v1` as the base URL. An example for opencode is in [tests/coding-task/opencode.example.json](../tests/coding-task/opencode.example.json).
- **Quick answers:** add `:no-think` to the model name to skip thinking. This suits a tool's small jobs, such as titles.

| Option | What it does |
|---|---|
| `-c N` | Context size (default 131,072). |
| `--mtp F`, `--draft N` | Drafting, with an MTP layer (up to 3 tokens) or a DFlash2 drafter (up to 7, or 15 if it was made for blocks of 16). Works with sampling too. |
| `--draft-model F` | An ordinary small model writes ahead, for models without a drafter: see [A drafter for any model](#a-drafter-for-any-model-experimental). |
| `--prune P`, `--autoprune`, `--merge P`, `--thin-order`, `--thin-by`, `--thin-spread`, `--thin-keep`, `--thin-layers` | Leave out experts in system RAM: see [Leaving experts out](#leaving-experts-out-experimental). Mistral 5, Ling and Hy4 know only `--prune`. So does Inkling, up to 25% of all its experts and never more than do not fit into VRAM. |
| `--batch N` | 2,048 reads 5 to 12% faster than the default 1,024, for about 0.1 GiB of VRAM. |
| `--checkpoints N` | Points a conversation can go back to, in system RAM (default 16). |
| `--seats N` | Conversations answered at once, each with the whole context length in VRAM: up to 8 with SmolSwarm, 4 with Qwen3.6 35B (default 1). See [Several conversations at once](#several-conversations-at-once). |
| `--park-gib X` | System RAM for conversations put aside while another runs (default 8). |
| `--mmproj F`, `--image-tokens N` | The model's vision encoder, and the most tokens one image may take (default 1,024, about a megapixel). |
| `--no-think`, `--temp T` | Defaults for requests that do not say. |
| `--port N`, `--host H`, `--api-key K` | Where to listen. Only this computer can connect, unless you set a host and a key. |
| `--tunnel` | Makes the server reachable from the internet. See [Reach it from anywhere](#reach-it-from-anywhere). |
| `--relay` | Connects this computer to a relay, which shares requests out between several computers. See [Many computers behind one address](#many-computers-behind-one-address). |

**Why going back needs care:** 30 of Qwen3.6's 40 layers keep a running state that cannot be rewound. The server saves that state at the start of messages, about 80 MB each time, and goes back to the nearest one. In the coding session below, 97% of all prompt tokens were already in place.

### Talk to the model while it works

What the page does with a message that you send while the model is still at work is your choice, under **Settings**:

| Choice | What happens |
|---|---|
| **Queue** (at first) | It is sent when the reply is finished. Several wait in line. |
| **Steer** | It goes along with the next thing the model gets, such as a tool's result, so you can turn it in another direction in the middle of a task. |
| **Answer at once** | A copy of the model with the same context answers right away. At the next step the model at work is told your question and the copy's answer. |

- **The line** stands above the message box. Each message there can be changed, taken out, or turned from queued into steering. It survives a reload of the page.
- **The copy** needs no second model in memory. While a tool runs, the model is free and the copy answers at once. While the model writes, its reply stands still, the copy answers, and the reply goes on exactly where it was: tests found the same text to the last byte, with and without questions in between. Putting a conversation aside takes as long as copying its context to system RAM and back.
- **What the copy cannot do:** use tools, or answer while another model has the graphics card, such as when a picture is made. It also needs free system RAM for the context. When it cannot answer, your message steers instead, and the page says so.
- Other programs get none of this: over the API, requests take turns as before.

### Let a chat work by itself

All of this is in the chat's **Settings**, for each chat on its own:

| What | How it works |
|---|---|
| **A goal** | Write down what must be true in the end and press Start. Each time the model ends its reply, it gets an automatic message and goes on, until the goal is met or the rounds are used up (25 at first). |
| **Who decides** | A reviewer: the same model with an empty context, which looks at the files, runs the tests and sends back what is missing. Or the model itself. Or nobody: the same message goes out each round. |
| **After a quiet time** | A message of yours goes to the chat after so many minutes without one, at most so often in a row. |
| **By the clock** | A message goes out once at a set date and time, or every week on the days you choose. What came due while the page was closed goes out once when it is open again. |

- **The page has to stay open**, as it runs the model's tools and sends the messages. They are kept in the browser in which you set them, so no other browser sends them a second time.
- **It pauses by itself** when you press Stop, when the model needs something from you, when it says the same again and again, or when the server cannot be reached after three more tries. "Go on" takes it up again.
- **Commands still ask you first**, unless you tick "Run commands and delete files without asking". Without it, a goal waits for your answer.
- **The reviewer** is one of the chat's agents, so you can read along in the Agents tab. It cannot use the tools that change files, but the commands it runs could.

**System prompt templates** are in the same place: pictures, music and voice, videos, omni expert, coding assistant, systems engineer, artist, chatbot, teacher, personal assistant, or none. Choosing one fills in the box, and you can change the text and save it as a template of your own. Your own last text stays in the list. A new system prompt makes the model read an open chat once more.

### Reach it from anywhere

`--tunnel` opens a Cloudflare tunnel to the server, so no port has to be opened in your router. It needs Cloudflare's program [cloudflared](https://github.com/cloudflare/cloudflared/releases) (on the PATH, or named by `CLOUDFLARED`) and an API key of at least 16 characters.

```
set BALROG_API_KEY=your-long-secret-key
start-all-models.bat --tunnel
```

| | Quick tunnel | Your own tunnel |
|---|---|---|
| Needs | Nothing more | A Cloudflare account and a domain there |
| Address | Random, new at each start | Always the same |
| Meant for | Trying it out: Cloudflare does not promise that it stays up | Lasting use |
| Start | `--tunnel` | `--tunnel --tunnel-host chat.example.com`, with the tunnel's token in `CLOUDFLARE_TUNNEL_TOKEN` |

- The address is printed in the server's window and shown on the monitor page, under "Connect a harness".
- For your own tunnel, set its service to `http://localhost:8484` in Cloudflare's dashboard.
- **Whoever has the address and the key can use the server**, read recent requests on the monitor page, and shut it down. Cloudflare can see what passes through.
- Nobody can reach your workspace or PowerShell through the tunnel. Chats there get [a closed-off folder of their own](#files-and-programs-through-the-tunnel) instead.
- **Let your program stream its replies.** Cloudflare gives up when nothing arrives for about two minutes (error 524). With streaming the server keeps the connection alive while it reads a long prompt or waits its turn: a reply of 143 s came through whole. Without streaming, one that took longer failed after 125 s. Tested with a quick tunnel.
- **No typing on a phone:** open the address with `#key=YOUR-KEY` at its end once. The browser keeps that part to itself, and the page saves the key and removes it from the address bar.
- After ten different wrong keys an address has to wait a minute.
- The address stays the same when you restart the server from the monitor page.

### Many computers behind one address

The relay ([serve/relay.py](../serve/relay.py)) is a small program for a server that everyone can reach, for example in an office. Computers with balrog4arc connect out to it, so none of them needs an open port. People and programs use the relay's address like a single server.

- **A conversation stays on the computer that has read it.** New ones go to a computer that is free, if possible the one that person used last.
- **If a computer fails in the middle of a reply, another one goes on from the same word.** It has to read the conversation first, and the person is told why it takes longer. This works between balrog4arc computers that have the same model. A reply without streaming is asked for again from the start.
- **Other servers can join**, such as [Balrog4CPU](https://github.com/balrogbob/Balrog4CPU) or llama.cpp's llama-server. If one of those fails in the middle of a reply, the person has to send the message again.

**On the relay's server** (Linux, Windows or macOS; Python 3.9 or newer, nothing else to install and no GPU), copy `serve/relay.py` and the folder `serve/web` there, then:

```
python3 relay.py --add-machine office-1
python3 relay.py --add-person anna
python3 relay.py --host 0.0.0.0 --port 8490 --cert fullchain.pem --cert-key privkey.pem
```

The first two lines each print a key, once. Give every computer and every person their own. `--remove NAME` takes one away, without a restart. [serve/balrog-relay.service](../serve/balrog-relay.service) runs the relay as a service under systemd.

**On each computer with balrog4arc:**

```
set BALROG_RELAY_KEY=the-key-of-this-computer
start-all-models.bat --relay https://relay.example.com:8490
```

**For another OpenAI-compatible server**, copy `serve/link.py` and `serve/relay.py` to its computer and run this beside it:

```
BALROG_RELAY_KEY=the-key-of-this-computer python3 link.py --relay https://relay.example.com:8490 --server http://127.0.0.1:8080
```

Models count as the same when their names are the same (`--alias` in llama-server).

Good to know:

- **Encryption:** the relay does not open to the network without a certificate, unless you say `--plain`. For a certificate you made yourself, give the computers `--relay-ca cert.pem`. The relay can also stay on 127.0.0.1 behind a web server that passes on `Upgrade` headers (not tested yet).
- **Who sees what:** the relay does not store conversations, but whoever runs it could read them. The owner of a computer sees the requests it answers on its monitor page.
- **What can be reached:** only chat, completions, audio, video and token counts. Settings, the request list, restart, shutdown and the workspace of a computer stay out of reach.
- A failed computer is noticed at once if its connection closes, and after about 20 seconds if it just falls silent. A request moves at most twice.
- What a computer has read is not copied to another one yet; the next one reads it again.

Tested with the relay on Linux (Ubuntu in WSL), and two servers with SmolSwarm-9B on one A770M, one of them killed in the middle of a reply. The reply went on after 2 seconds, or 11 seconds with 15,800 tokens to read again. Not tested yet between computers in different places. `python serve/test_relay.py` checks the relay without a GPU.

### Download models from the page

`start-all-models.bat` starts without any model, too. The tab **Downloads** lists the models of this README, with their size and where they come from on Hugging Face. **Download** fetches everything a model needs, the drafter and the vision encoder included. You see how far it is, how fast and how long it still takes. **Pause** stops it, and **Resume** goes on at the same byte, even after a restart of the server or the computer. Every large file is checked against its checksum before it is used.

**You have the files already?** Press **I already have these files** beside the model and choose one in the window that opens. It works only in a browser on the computer that runs the server, as the window opens there. The model's other files are found by themselves if they lie near the one you chose: in the same folder, or where LM Studio and our own downloads put them. The server compares sizes with its list, so another version of the model, or a download that is not finished, is refused with the reason. It does not compute checksums here, as that takes minutes for large files. Files keep their place, and only their paths are saved.

The paths are written into `local-paths.bat` for you. Then **Restart the server to use the new models**, and they are in the list. The files go into the folder `models`, or into another one that you choose on the tab or in the installer.

- One model is fetched at a time, and the others wait in line. 5 GB of the drive always stay free.
- Only the files in `serve/downloads.json` can be fetched, each in one exact version. Another computer in your network can start and pause downloads only with the server's API key, and can never choose a file or a folder.
- No Hugging Face account is needed, and none is used. Each model keeps the license on its page there: read it before you use the model.
- A few files are not on Hugging Face in the form the engine needs, such as the MTP layer that `tools/pack_flash_mtp.py` makes for Flash Next. The tab says so for these models.

Without the page: `python serve/downloads.py` lists the models, and `python serve/downloads.py muse-glimmer-1.5-30b` fetches one.

### Change a model's settings

The start files and [models.json](../models.json) hold the settings that tested best. The **Model** tab changes them for one model, without touching those files:

- **Longer context than suggested:** the cache takes video memory from the model's experts first, and what still does not fit goes to system RAM. The tab says afterwards how many tokens ended up where.
- **What it costs:** little while the text is short, more as it grows. Qwen3.6 with 1,048,576 tokens of context still wrote a short reply at 93 tok/s, against 101 with the suggested 131,072. Bonsai Loop4, held to 4,096 tokens of cache in video memory, wrote code at 28 tok/s and prose at 13 after 18,368 tokens, and still found 20 of 20 hidden numbers.
- **Limits:** Mistral and Inkling keep the whole cache in video memory (their experts give way to it), so a context that does not fit there is refused. So is one that would put more into system RAM than the graphics driver bears, about 26 GiB on a 64 GB computer. Beyond the length a model was trained for, positions are stretched and recall suffers.
- **Conversations:** those saved with another context length, cache format or drafter are read again.
- **Loops:** for models that run their middle layers more than once, the chat page has a **Loops** choice beside **Think first**, with the counts that model can do: 1 to 4 for Dory2.0, 1 to 3 for a model with a Loop adapter (1 leaves the adapter out). A change loads the model again, after the reply at work. Dory2.0 keeps long conversations (1,024 tokens and more) over a change, close to what reading them again would give; the models with a Loop adapter read them again. As an API call: `POST /api/model` with `{"model": NAME, "loops": 3, "reload": true}`.
- **What it runs on:** Dory2.0, VibeThinker, Qwen3-0.6B and the LFM3 models have a choice, **Runs on**: the graphics card, the graphics unit inside the processor, or the card if there is room. VibeThinker and Qwen3-0.6B can also run on [the processor itself](#small-models-on-the-processor). On the unit in the processor a model uses system RAM and is slower, but stays loaded while the card has a large model or makes pictures, videos, sound or 3D models. On the card it takes the place of the model there. All other text models need the matrix units of the card. As options: `--device arc`, `xe` or `auto`, and `"device"` in `models.json`.
- **Experimental:** a tab of its own holds what can make a model faster but is not proven for all: a drafter for any model, and leaving experts out.
- **Back to the start:** "Use suggested settings". Your own are kept in `cache/model-options.json`. File paths can be seen but not changed there, because the page can be open to a network.
- **As API calls:** `GET /api/model?model=NAME`, and `POST /api/model` with `{"model": NAME, "options": {"context": 262144}, "reload": true}`. A value of `null` goes back to the suggested one.

**Restart and Shut down** are on the monitor page. Both wait for the reply at work, then save the conversations:

- **Restart** starts the server again with the model that was loaded, and loads its conversations straight back. The page reconnects by itself. Requests waiting in line are turned away.
- **Shut down** ends it. The next start loads the first model of the list with nothing in its context; a saved conversation comes back when you go on with it.
- As API calls: `POST /api/restart`, `POST /api/shutdown`, and `POST /api/engine/restart`, which restarts only the engine and keeps the line.
- **What is not kept:** conversations under 1,024 tokens (they are read again in about a second), those beyond the `--keep-gib` limit, and chats with models that run in llama.cpp. With `--keep-gib 0` nothing is saved.

**If the GPU fails:** the engine is a separate process, so the page stays up and says what happened, including whether Windows restarted the graphics driver. It does not start the engine again until you ask.

With **Restart after a crash and resume** on the monitor page (or `--auto-restart`), it does: the model loads again and the reply goes on from where it stopped, while other requests stay in line. It is off at first. Each request gets one restart, and there are at most 3 in 10 minutes, because many driver restarts in a row can freeze a PC. A long chat that was not saved yet has to be read again.

`cache/server-<port>.log` lists loads, swaps, requests and errors with their times, but not what was said.

Not supported: `response_format`, `logprobs`, `logit_bias`, more than one reply per request, and forcing a tool with `tool_choice`. Requests take turns.

### Replies survive a lost connection

When a phone sleeps or the network drops, the chat page's reply goes on in the server. The page finds its way back by itself and shows what it missed, even after it was reloaded. **Stop** still stops the model. With nobody listening, the model goes on for up to an hour. Finished replies are kept for an hour, the last 20 of them, in the server's memory only, so a restart of the server ends them.

A reply also goes on while you open another chat. One reply is written at a time, with all its tools; a message sent from another chat meanwhile waits in line. The list of chats shows which one is being written, which wait, and which one asks for your permission. **Stop** acts on the chat that is open.

Your own tools can do the same: send `"resumable": true` with a streamed request. Every part then has an `id:` line, and the first one names the reply. `GET /api/replies/<name>?from=<number>` streams the rest, `POST /api/replies/<name>/stop` ends it. Without that field, a client that hangs up ends its reply, as before. It does not work through the relay yet. `python serve/test_resume.py` checks it.

### Compacting a long chat

When a chat on the page has filled 80 % of the model's context, the model first writes a handoff document: what you want, what is done and how it was checked, what was learned, and what comes next. After that it is sent only the usual start (system prompt, tools, skills), the most recent messages (15 to 20 % of the context) and that document.

- **Nothing is deleted.** The chat still shows every message, and the document stands where it was written; click it to read it. With agents on, the model can also search the older part with `agent_log`.
- **It goes on by itself**, in the middle of a long task too, and as often as needed. A new document is written from the one before.
- **Agents** do the same, each for its own context, and keep their task word for word.
- If the document cannot be written, the chat goes on as it was.
- The share is set in the chat's settings; 0 turns it off. This is done by the page; for other programs see `--memory` below.
- **A single reply cannot fill the context either.** It is cut in time to leave room for the document (an idea from Strata); then the chat or agent compacts itself and goes on.

### Conversations longer than the context

With `--memory`, a conversation may outgrow the context instead of ending in an error. When it no longer fits, its older half leaves the prompt. Before that, the model writes down the facts of that half, while it is still in the cache. After that, its facts stay in view while they fit a small budget, and every new message brings back what fits it: up to ten facts, and up to five passages word for word.

- **It keeps the cache useful.** The older half leaves in one step, what is brought back stands only at the end of the newest message, and later requests show it in the same place.
- **Usually nobody waits.** Once a conversation fills three quarters of the room, the notes are written after a reply, three seconds later if no request has come. A request that arrives meanwhile goes first; the notes then wait for the next pause.
- **What is stored:** up to 128 KB of facts for each conversation (`--memory-kb`), and its passages, up to 32 times that. The files lie in `memory` inside `--keep-dir`, hold what was said, and are deleted after 60 days without use. `POST /api/memory/forget` deletes all of them.
- **Who said it counts.** Facts are marked as the user's, a tool's or the model's own. A fact is kept only if its numbers and most of its words occur in the conversation, and one that the user did not say is not stored as the user's.
- **Nothing is shared.** A conversation is recognised by the exact messages it began with. Other conversations see nothing of it.
- A request with `"memory": false` goes without. A single message larger than the context is still refused.

`python serve/test_long.py` builds a long working session and asks 24 questions about it, with or without the memory. With Qwen3.6 on the A770M, one run each:

| Session | 128K context | 64K context with `--memory` |
|---|---|---|
| 107,000 tokens | 24 of 24 right | 23 of 24 |
| 209,000 tokens | refused, too long | 19 of 24 |

While the whole session fits, a long context still knows more. The memory is for what comes after that, and for models whose context has to be short. Writing the notes took 61 to 111 seconds each time, because the whole session arrived at once.

An agent's session grows step by step instead. The first one again, in 23 growing requests at 64K, with pauses between them in which the notes get written (one run each):

| Model | Right answers | Pause | Writing the notes | Growing requests |
|---|---|---|---|---|
| Muse-Glimmer 1.5 30B | 23 of 24 | 100 s | 22 to 28 s, three times | 8 to 30 s, most of them |
| Qwen3.6-35B-A3B | 21 of 24 | 45 s | 18 to 28 s, three times | 3 to 28 s |

Muse had two slower requests, 135 and 240 s; what caused them has been changed since: a conversation keeps its date past midnight, and a long read makes a checkpoint every 15 s (cut off after 26 s, a prompt of 40,751 tokens still had 32,768 of them in place). Details: [results-memory](../results-memory-a770m.txt).

### Several models behind one address

`start-all-models.bat` offers every model in [models.json](../models.json). `/v1/models` lists them, the chat page has a picker, and a request for a model that is not loaded brings it in. The first one in the file whose model is on your computer loads at the start: Muse-Glimmer 1.5 if you have it, otherwise Qwen3.6.

1. The reply that is running finishes.
2. If both models fit in VRAM, the new one loads beside the old one. That is only tried for models with a `vram_gib` limit in `models.json`.
3. Otherwise the old model saves its conversations to files, unloads, and the new one loads.
4. When a model comes back, it compares the prompt with the start of every saved conversation and loads the one that matches best.

Measured with prompts of 14,000 tokens, both models at a 131,072-token context: a swap took 13 to 16 s from the request to the answer, and 13,984 tokens were already in place afterwards. Reading the saved conversation took 0.1 to 0.3 s of that.

Saved conversations are in `cache/`, up to 8 GiB (`--keep-gib`, 0 turns it off). **They hold what was said**, so treat the folder as private.

**A model without a module of ours** can run in llama.cpp's server behind the same page and API: `--in-llama path\to\llama-server.exe --takes image,audio`, or `llama_server` in its entry in `models.json`. `takes` says what the model accepts. Swapping, tool calls, thinking and streaming work as with the others; saving conversations does not. None of the listed models needs this.

### Images

Build the encoders once with `build_vision.bat` and give the server the model's `mmproj` file. It needs Pillow (`pip install pillow`). Qwen3.6 and Bonsai use the same kind of encoder.

- **Speed:** 0.24 s for 640 x 448 pixels, 0.84 s for a megapixel.
- **Memory:** 0.21 GiB of VRAM. The weights wait in system RAM and are copied over layer by layer.
- **Once per image:** later questions about the same image find it in the context.
- **Data URLs only.** The server does not fetch images from the web.

### Make pictures

[MOSS-Image](https://github.com/OpenMOSS/MOSS-Image) makes pictures from words, with its weights in int8 through the card's XMX units. Build it once with `build.bat moss`, then name its files on the page, under **Image model**, or in `local-paths.bat` for `start-moss-image.bat`. The page then has a **Pictures** tab. In `start-all-models.bat` it takes turns with the chat models.

| 1024 x 1024 on the A770M | Time |
|---|---|
| 8 steps, with the 8-step LoRA | 11.8 s |
| 25 steps, er_sde, CFG 2.5 | 52 s |
| First use of a LoRA of 1.1 GB | about 3 s more |

- **Memory:** 11.9 GiB of VRAM for the image model, its text encoder (Qwen3.5-9B) and the image decoder together. Nothing is swapped between steps.
- **Files:** the tab **Image model** takes folders for the image models, VAEs and LoRAs, and the paths of the text encoder, its tokenizer, the LoRAs for 8 and 4 steps, AnyPaint's LoRA for marked places, the control LoRA for color and depth, and Depth Anything 3. **Browse** opens the Windows dialog to choose one. It checks that each file is the right kind. These paths can only be changed in a browser on the computer itself.
- **For every picture:** choose the model, the VAE and up to five LoRAs with their strengths. A new model or VAE is loaded with the first picture that uses it. The boxes **8 steps** and **4 steps** apply their LoRAs; with neither, a picture takes 25 steps.
- **Blend two image models:** choose a second one under **Blend with** and set its share, from 0 to 100%. Around 30 to 70% mixes the styles of both. Every matrix, norm and bias becomes the weighted sum of the two, and LoRAs go on top as usual. The blend is made with the next picture, without a restart, and stays until the model, the second one or the share changes; it takes about as long as loading a model. At 0% or 100% a picture is exactly that of the one model. Both must be MOSS-Image in int8; two that do not fit are refused, with the name of the matrix. ComfyUI's ModelMergeSimple counts the other way round: its `ratio` is the share of the first model.
- **Places in the picture:** MOSS-Image was trained on layouts. Open **Places in the picture**, draw a box for each thing, figure or piece of writing, and say what belongs there; writing also takes its exact words, and every box up to eight colors. Move a box by dragging it, resize it at its corners, or use the arrow keys (with Shift to resize) and Delete. **Let the chat model place them** lays out your description and keeps the boxes you have drawn; change its boxes as you like, or press **Undo**. The model's makers call layouts experimental: it follows boxes, but not to the pixel. In our test, a poster with six boxes, all writing was right; the Base model kept to the boxes more closely, the SFT model moved two small texts. Anima has no boxes.
- **Control pictures:** a second picture steers where things are, how near they are, or both. Choose **Depth**, **Areas of color** or **Areas of color and depth** under **Control picture**, and a picture; without one of its own it goes by the one to start from. Depth maps are made by [Depth Anything 3](#depth-maps). For a color map, the server brings the picture down to a few flat areas; you can also draw one yourself and choose **Use it as it is**. The colors only tell the areas apart, so say in the prompt what each thing looks like. The maps guide the first 60% of the way from noise, the rest is free for detail. This needs the [control LoRA](https://huggingface.co/Comfy-Org/MOSS-Image) (Apache-2.0), on the tab **Downloads** or under **Image model**.
- **Keep a mix as a file:** the tab [Utilities](#mix-loras-and-image-models-into-one-file) makes one file out of several LoRAs or models.
- **Looking at them:** every picture gets a card with its prompt, size, steps, seed, model, VAE and LoRAs. A click shows it large: zoom with the buttons, the mouse wheel or two fingers, drag to move, and download it there. The page keeps the pictures only until it is closed.
- **Download catalog** saves all of them in a folder you choose: a page named by date and time (`2026-12-25-041500-balrog.html`) with the same cards and large view, and an `images` folder beside it. It works without the server. Only Chrome and Edge can write into a folder, on the computer itself or over https; elsewhere the same files come as one zip.
- **Improve prompt:** type a few words and press it: the loaded chat model turns them into a full description in the form MOSS-Image understands best. It takes the size, the chosen model and LoRAs and a starting picture into account, and can look at that picture if it sees images. **Undo** brings your words back. If the chat model had to leave the card for a picture, it is loaded again first. The Video tab has the same button for LTX-2.5.
- **Start from a picture:** choose or drop one, or press **Edit** on a card. Paint over what should change and describe the whole picture as it should be; everything outside the marks keeps its pixels. Without marks, the whole picture is made anew over the old one, and the slider says how far it may move away. With the [AnyPaint LoRA](https://huggingface.co/yijunwang2/moss-anypaint) set under **Image model**, marked places look at a small copy of the rest of the picture while they are filled.
- **In a chat** ([example](#-new-ask-for-make-pretty-beach-and-the-chat-model-paints-it-checks-it-and-changes-it))**:** with **Make pictures** ticked under the message box, the chat model can make pictures and show them in its replies. It turns a short wish into a full prompt, gets the picture to check before you see it, and can change a part of one step by step, also of a picture you attached. It uses the model, speed and LoRAs chosen on the Pictures tab. Name another image model or a LoRA in your message, and it takes that one instead, also with a strength ("with the ink LoRA at half strength"); it is told not to choose by itself. On one card the two models take turns, so each picture also costs the time for swapping. A model without vision cannot check. These pictures stay in the browser with the chat. Ask for a file, and the model saves it: into the workspace if it works in one, for example into the web page it is building, otherwise as a download in your browser, as PNG, JPEG or WebP.
- **LoRAs:** applied beside the int8 weights, so these are not rounded again. Several can be combined, each with its strength. DoRA files are refused.
- **API:** `/v1/images/generations`, like OpenAI's, with `prompt`, `size` and `n`. It also takes `negative_prompt`, `steps`, `cfg`, `sampler` (`euler` or `er_sde`), `seed`, `loras` (`[{"name": ..., "strength": ...}]`), `checkpoint` and `vae` (names from `GET /api/images`), `checkpoint2` and `checkpoint2_share` (a second image model to blend in, and its part of the result from 0 to 1, 0.5 if left out), and `fast`: 8, 4, or false for the 25 steps. To start from a picture: `image` (a data URL), `strength` (0.05 to 1), and either `mask` (a data URL, white may change) or `areas` (boxes `[left, top, right, bottom]` from 0 to 1000). `elements` places up to 40 parts: each has a `box` like those, a `caption`, and if wanted `text` (the exact words), `kind` (`object`, `character` or `text`) and `colors` (such as `["#3a7d44"]`). `control` takes `{"name": "depth", "color" or "color and depth", "image": a data URL, "prepare": "none", "depth" or "areas", "strength": 0 to 2, "until": 0.05 to 1}`, or a list of a color map and a depth map from two pictures; `until` is the share of the way from noise that they guide (0.6). Pictures come back as PNG in base64; the server keeps none.
- **Sizes:** both sides in multiples of 64, from 256, up to 2.03 megapixels together (1984 x 1024 or 1408 x 1408). Above 1.18 megapixels a picture takes about three times as long, and the next one waits while the prompt reader loads again. The Iris Xe makes up to 1.18 megapixels.

Measurements: [results-moss-a770m.txt](../results-moss-a770m.txt).

#### Anima, for illustrations and anime

[Anima](https://huggingface.co/circlestone-labs/Anima) by CircleStone Labs is a second family of image models in the same program (`build.bat moss`). It is small and quick, and takes prompts of tags, sentences, or both. Choose it on the Pictures tab under **Model family**; its files have their own section under **Image model**. `start-anima.bat` runs it alone.

| A770M, model loaded | Time |
|---|---|
| 1024 x 1024, 8 steps with the turbo LoRA | 4.8 s |
| 832 x 1216, 8 steps with the turbo LoRA | 4.0 s |
| 1024 x 1024, 30 steps, CFG 4 | 32 s |
| Loading, also after a change of LoRAs | 9 to 14 s |

- **Memory:** 2.8 GiB of VRAM. The file in bf16 is rounded to int8 when it is loaded.
- **Files:** the model (`anima-base-v1.0.safetensors`), its text encoder (Qwen3-0.6B in bf16), Qwen-Image's VAE, the tokenizer folder of Qwen3 and the `tokenizer.json` of T5. The tab **Downloads** has all of them. The turbo LoRA for 8 steps, a folder with other LoRAs, a folder with control files and Depth Anything 3 are optional.
- **Prompts:** start with quality words such as "masterpiece, best quality, score_7, safe". What to avoid is filled in with a usual list, which works with a guidance above 1. **Improve prompt** and the chat models follow Anima's form while it is chosen.
- **Sizes:** up to 1536 x 1536. **Enhance** works with SeedVR2, as for MOSS-Image.
- **Start from a picture:** as with MOSS-Image, with a strength, and with marked places that alone are painted anew. If the inpainting control file is there, marked places use it by themselves.
- **Control pictures:** a second picture steers the lines, the pose or the layout, through a control file (ControlNet-LLLite). Choose the file and the picture under **Control picture**. Without a picture of its own, it goes by the one to start from.

| Control file | The picture it goes by | Prepared from any picture |
|---|---|---|
| any-test-like-v2 | lines, strokes or a gray picture | yes |
| lineart | a line drawing, black on white | yes |
| scribble | rough strokes, white on black | yes |
| depth | a depth map, near is white | yes, with Depth Anything 3 |
| pose | a DWPose skeleton in its usual colours; it is a weak one, so name the pose in the prompt, too | no, bring your own |
| inpainting-v2 | used for marked places by itself | |

  The files are in [Comfy-Org/Anima-LLLite](https://huggingface.co/Comfy-Org/Anima-LLLite), under Anima's license. A control file adds 0.01 to 0.2 GiB of VRAM and 5 to 15% to the time of a step. Lower the strength when the picture follows too closely.
- **Not yet:** blending two models, and the sheets for 3D models. MOSS-Image does these. Only the Arc card runs Anima.
- **API:** `/v1/images/generations` with `"model": "anima"`; `GET /api/images?model=anima` lists its files. Without a model, MOSS-Image is used if it is set up. `control` takes `{"name": ..., "image": a data URL, "prepare": "none", "gray", "lines", "strokes" or "depth", "strength": 0 to 2}`, or a list of up to 3. `"anypaint": false` leaves the inpainting file out.
- **License:** the model is for non-commercial use, under the [CircleStone Labs Non-Commercial License](https://huggingface.co/circlestone-labs/Anima/blob/main/LICENSE.md). Read it before you offer Anima to others.

Measurements: [results-anima-a770m.txt](../results-anima-a770m.txt).

#### Depth maps

A depth map shows how near or far everything in a picture is: white is near, black is far, and so is the sky. Depth Anything 3 (mono large, 1.3 GB, Apache-2.0) makes them on the Arc card. Get it on the tab **Downloads**, or name its file under **Image model**. It needs 0.8 GiB of VRAM and works without Anima's other files, too.

- **For control pictures:** with MOSS-Image, choose **Depth** and any picture. With Anima, choose the control file and any picture. **Make a depth map** is then chosen under **Prepare the picture**.
- **Of a picture:** on the Pictures tab, choose **Start from a picture**, then **Make its depth map**. A picture takes 0.2 to 0.3 s.
- **Of a video:** on the Video tab, open **Depth map of a video**. It takes up to 60 seconds of a video of up to 45 MB, keeps its sound, and needs ffmpeg, but not LTX-2.5. A frame of 768 x 448 takes 0.3 s. Each frame is brought to full black and white on its own, so the brightness can change a little from frame to frame.
- **API:** `POST /v1/images/depth` with `image` (a data URL) answers like `/v1/images/generations`. `POST /v1/videos/depth` with `video` (base64 or a data URL), `start`, `seconds` (5 if left out) and `title` begins a video like `/v1/videos` does. Both take `detail`: `usual` looks at a picture with 504 pixels on its longer side, `fine` on its shorter one. `usual` is the default for pictures, `fine` for videos.

#### Mix LoRAs and image models into one file

The tab **Utilities** makes one new file out of several. It runs on the processor, so no model needs to be loaded, and the files you choose stay as they are.

| What to make | From | Result |
|---|---|---|
| One LoRA | 2 to 16 LoRAs, each with its own strength | Exact, as large as all of them together, or squeezed to rank 16 to 128. The page then says how much of the effect is kept. |
| One image model | 2 to 8 image models with their shares | The weighted sum of all weights, in int8 like the originals |
| An image model with LoRAs built in | 1 model and 1 to 16 LoRAs | A model that needs no LoRAs for this look, so it loads faster |

- **From the Pictures tab:** one button takes over the LoRAs and strengths that you use there.
- **Where it goes:** into your LoRA or model folder, where the Pictures tab finds it. An existing file is never replaced, and 2 GB of the drive always stay free.
- **Time:** two LoRAs built into a 5.4 GB model took 53 s; four LoRAs joined exactly (541 MB) 11 s, and four squeezed to rank 32 (149 MB) 15 s, which kept 92% of their effect.
- **Processors with fast and slow cores:** Windows can put a program without a visible window on the efficiency cores only. The server tells it not to (`serve/cores.py`), for itself and for the engines it starts.
- **Exactness:** a new int8 file is rounded once more. In the model above that was an error of 0.7 to 0.9% per matrix. LoRAs on the Pictures tab are applied beside the weights and have no such rounding.
- **What does not work:** DoRA files, and files made for different kinds of models.

#### Train a LoRA from your own pictures

The tab **Training** teaches MOSS-Image or Anima a style, a thing or a character. The image model stays as it is, in int8 on the card. What learns is a LoRA beside it, in 32-bit floats.

1. **Pictures:** choose a folder on the server's computer. Each picture is described in a text file of the same name (`cat.png`, `cat.txt`), or all of them in a `metadata.jsonl`. Different shapes are fine.
2. **Model and LoRA:** choose the family, the model and a name. MOSS-Image starts at rank 32, Anima at rank 8. Train on the base model, with the VAE it was made with.
3. **Learning:** 2,000 steps are a start. A simple, clear style shows after a few hundred, a character takes more. Every 250 steps it saves the LoRA and paints your sample prompts, always from the same noise, so you can see what it learns.
4. **Use it:** press **Put it with the LoRAs** beside any of the saved files, and it is there on the Pictures tab.

| A770M, for each step | MOSS-Image, rank 32 | Anima, rank 8 |
|---|---|---|
| 512 x 512 | 2.3 s, 7.2 GiB | 1.5 s, 2.6 GiB |
| 1024 x 1024 | 7.6 s, 9.7 GiB | 4.6 s, 3.9 GiB |

- **The error curve:** the error of a single step says little, because each step starts from another amount of noise. The thick line is measured on the same pictures with the same noise every time, so it moves only when the LoRA does.
- **Others can use the card:** when someone chats or makes a picture, the training saves its state and steps aside. After three quiet minutes it goes on where it was.
- **Stop and go on:** when you stop it, you get the LoRA as it is then. It goes on exactly where it stopped, also after the end, when you want more steps. After a crash it goes on from the last save.
- **Gradient accumulation:** works through several pictures before the LoRA changes once. The learning is steadier, the video memory stays the same, and each step takes that many times as long.
- **File:** safetensors in fp16, or bf16, with the names that kohya's sd-scripts use.
- **Who may do what:** folders are chosen only on the server's computer. Through the tunnel nobody can train.
- **On the command line:** `python serve/train.py PICTURES --name mystyle --model ... --encoder ... --vae ... --tokenizer ...`, and `--help` for the rest. Build the program with `build.bat train`.
- **Not yet:** several pictures in one pass, DoRA, and training the text encoder.

**How it fits.** The int8 weights are only read, forwards and backwards, on the card's int8 units. Gradients go back through them in 16 bits, as two rounds of 8. Of the forward pass only the input of each layer is kept, and the rest is worked out again on the way back. The optimizer (Adam) keeps its two numbers per weight in 8 bits each. The gradients were checked against PyTorch in 32-bit floats: they differ by what rounding the inputs to 8 bits costs.

Measurements: [results-train-a770m.txt](../results-train-a770m.txt).

#### Make pictures larger

[SeedVR2-7B](https://github.com/ByteDance-Seed/SeedVR) is part of the same program (`build.bat moss`). It needs two files made for ComfyUI: the model in int8 (`seedvr2_7b_int8_convrot.safetensors`, 8.3 GB) and its VAE (`seedvr2_ema_vae_fp16.safetensors`, 0.5 GB). Name them on the page under **Image model**, or as `SEEDVR2` and `SEEDVR2_VAE` in `local-paths.bat`. `start-moss-image.bat` and `start-all-models.bat` then offer it beside MOSS-Image, and `start-seedvr2.bat` runs it alone.

| A770M, model loaded | Time |
|---|---|
| 1024 x 1024 to 4096 x 4096 | 26 s |
| 1024 x 1024 to 2048 x 2048 | 6.4 s |
| 1024 x 1024, same size, cleaner | 1.7 s |
| Loading it | 10 to 15 s |

- **Memory:** 8.25 GiB of VRAM for the model, and up to about 3 GB more while it works. It and MOSS-Image take turns on the card, so the first picture after a change also costs the loading. With several pictures at once, all are made first and then enlarged.
- **Sizes:** up to 22 megapixels. A larger wish is reduced to what fits.
- **Colors** stay those of the original.
- **Only on the Arc card**, not on the Iris Xe or the processor.
- **API:** `POST /v1/images/upscale` with `image` (a data URL), `scale` (1 to 8, default 4) and `seed`. `/v1/images/generations` takes `enhance` (1 to 8) to enlarge what it makes. Without the server: `build.bat upscale`, then `run.bat upscale --model FILE --vae FILE --in a.ppm --out b.ppm --scale 4`.

Measurements: [results-seedvr2-a770m.txt](../results-seedvr2-a770m.txt).

**Without the graphics card:** the same pictures can be made by the Iris Xe in the processor or by the processor alone, while a chat model stays on the card. Choose it under **Image model** as "Runs on", or with `--image-device xe` or `cpu`. The Xe has a program of its own, built with `build_xe.bat moss`. Both need about 12 GiB of system RAM, and their usual size is 512 x 512.

| i7-12700H, 512 x 512, 8 steps with the 8-step LoRA | Per step | Whole picture |
|---|---|---|
| Iris Xe (96 units) | 3.0 s | 42 s with the first use of the LoRA |
| Processor (AVX2, faster with VNNI) | 10.6 s | 98 s |

At 1024 x 1024 the Xe takes 17 s per step. The processor makes at most that size.

### Make 3D models

[Pixal3D](https://github.com/TencentARC/Pixal3D) makes textured 3D models from pictures. Build it once with `build.bat pixal`. It needs four files made for ComfyUI:

| File | Size | In `local-paths.bat` |
|---|---|---|
| `pixal3d_multiview_int8_convrot.safetensors` | 5.6 GB | `PIXAL3D` |
| `dino_v3_L_naf_fp32.safetensors` | 1.2 GB | `PIXAL3D_EYES` |
| `trellis_2_shape_vae_bf16.safetensors` | 1.1 GB | `PIXAL3D_SHAPE` |
| `trellis_2_texture_vae_bf16.safetensors` | 0.9 GB | `PIXAL3D_COLOUR` |
| `birefnet.safetensors` (optional) | 0.4 GB | `BIREFNET` |

Name them there, or on the page under **3D model**, on the computer itself. `start-pixal3d.bat` runs it alone. `start-all-models.bat` offers it beside the others; it takes turns with them on the card.

- **The picture:** four views of one thing, in a row or two by two, on a plain grey background: front, side, back, other side. The page finds the views, removes the background and works out which side is which; you can correct it. All views need the same size and the same pose. One picture of the front works, too, but the back and the sides are then made up.
- **Any background:** with [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) the object may stand anywhere, for example on a street. Build it once with `build.bat cutout` and name its file as **Background remover** (from [Comfy-Org/BiRefNet](https://huggingface.co/Comfy-Org/BiRefNet)). It looks at the whole picture first, then at each side from close up, which takes a few seconds. The edges are cut hard and one pixel inside the object, so that no background color gets onto the model. It needs 1.2 GiB of VRAM for that moment. Without it, or if it fails, the rule for plain backgrounds does the work.
- **How sharp:** for objects, a sheet of one megapixel is enough. For people, use one of two megapixels together with **Detail** 1536 under **More settings** (about three minutes instead of one): with less, eyes and mouth stay blurred. A picture of its own for each side works, too: choose two to four files together, and check what each one shows. All of them must show the same pose. The model sees every side at 1024 x 1024, so more than that brings nothing. Separate pictures are meant for photos or drawings you have: the image model does not paint the same clothes and pose twice, only on one sheet.
- **View sheets:** the image model often lets the views of a sheet touch, and paints them small. So the server lays the sheet out itself. A first sheet gets a region for every view, with the object's width, depth and height as proportions; painted together, the views match. Then each view is cut out, set large in a picture of its own and painted again from there, all with one seed, and the four are put together: 3072 x 1536 pixels, or 4096 x 1984 (3968 x 2048 for wide objects) with high detail. Standing figures get four tall views in a row, vehicles two rows of two wide ones. It takes about a minute and a half. Pale objects are painted on medium grey instead of light grey, which the server finds out from the first sheet. If the first sheet has no four clear views, even at another try, each view is painted from the words alone, and the answer says so.
- **From a picture made here:** on the **Pictures** tab, choose the shape **Sheet** and press **Make 3D** on the finished card.
- **In a chat:** tick **Make 3D models** and **Make pictures** under the message box. The chat model describes the object, has the sheet painted (`make_view_sheet`, see below), checks it, makes the model, and sees it from four sides if it has vision. Ask for a file, and it saves the model or one of its maps with the number of triangles you want.
- **Triangles:** 3,000 to 5,000 suit phones and crowds, 10,000 to 30,000 a main figure, 100,000 and more renders. A new number takes 10 to 40 s, without making the model again. The corners go where the shape needs them.
- **Kept models:** they stay in the server's `keep` folder until you press **Delete**. The finished files there are limited to 3 GB; older ones are made again when needed.
- **Memory:** at most 2.4 GiB of VRAM, because its parts take turns. The mesh is made by the processor.
- **Printing:** the `.stl` is 100 mm tall, with z up.

**Using the relief map.** In a `.glb` it is already connected, and engines use it without further steps. By itself:

1. Take the map made for the same number of triangles. It fits no other version, because it holds the difference between the light and the fine shape.
2. Import it as a normal map, as linear or non-color data, not sRGB.
3. Connect it to the normal input of the material, tangent space, strength 1. It uses the model's own UVs.
4. Unity, Blender, Godot and three.js take **Relief map, OpenGL**. Unreal and other DirectX engines take **Relief map, DirectX**, whose green channel is turned over.

It changes how light falls on the surface, not the outline. For a smoother outline take more triangles, or displacement with the height map.

**Using the occlusion and height maps.** Both are measured on the full surface of millions of triangles, and fit only the mesh with the same number of triangles.

- **Occlusion map:** grey, linear, dark in folds. In a `.glb` it is connected already, in the red channel beside roughness (green) and metal (blue). By itself it goes to the material's ambient occlusion input.
- **Height map:** a 16-bit grey `.png`, linear, and a file of its own, since `.glb` has no place for it. Mid grey is the surface of the triangles: height = (value - 0.5) x scale, in the units of the `.glb`, in which the object is about 1 tall. The scale stands in the picture's comment (`scale=0.0126 midlevel=0.5`), and the chat model names it when it saves the map.
- **Displacement:** subdivide the mesh first, then use midlevel 0.5 and the scale as strength. Even 1,000 triangles then take the shape of the full model, outline included. Leave the relief map off or weak, as it holds the same detail.
- **Parallax occlusion:** white is the top, and the scale is the depth. It suits broad, flat parts such as chests and walls. On figures the edges of the many UV patches can show, so the relief and occlusion maps are the better choice there.

**API**

| Address | What it does |
|---|---|
| `POST /v1/3d/models` | Makes a model from `image` (a data URL), or from `images`: two to four, one for each side, with `sides` naming them (`front`, `left`, `right`, `back`, `side`). Also takes `title`, `triangles`, `texture` (512 to 4096), `resolution` (512, 1024, 1280 or 1536) and `seed`. With `again` and a model's id, only new triangles. Answers with the `.glb`, or with its id for `response_format` `json` |
| `GET /v1/3d/models/ID` | The file, with `format` (`glb`, `stl`, `obj`, `color`, `normal`, `normal_dx`, `roughness`, `metallic`, `occlusion`, `height`), `triangles` and `texture` |
| `POST /v1/images/views` | Paints a view sheet of an `object` (a description) with its `width`, `depth` and `height` in any unit. Also takes `detail` (`normal` or `high`), `style`, `background`, `shape` (`tall`, `wide` or `square`, if not from the proportions), `seed`, `loras`, `checkpoint`, `checkpoint2`, `checkpoint2_share`, `vae`, `parts` (also gives each view alone) and `stream`. Answers with the picture, `sides` (their order) and `matched` (false if the views were painted one by one) |
| `POST /v1/3d/views` | Shows how a sheet would be cut |
| `POST /v1/3d/models/ID/clean` | Repairs the mesh, as a new model. Takes `triangles`, `texture`, `close` (`holes`, `all` or `none`) and `specks` (`true` removes loose parts under 1% of the size); says what was found and done |
| `POST /v1/3d/models/ID/delete` | Deletes a model |

**Licenses:** Pixal3D, TRELLIS.2 and BiRefNet are MIT. DINOv3's weights, in the second file, have [Meta's own license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md): read it before you pass the file on or use it commercially.

Measurements: [results-pixal3d-a770m.txt](../results-pixal3d-a770m.txt).

### Make videos

[LTX-2.5](https://github.com/Lightricks/LTX-2) by Lightricks makes videos with sound: from words, or from pictures that become frames of them. Build it once with `build.bat video`. It needs ffmpeg in the PATH and five files from [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5):

| File | Size | In `local-paths.bat` |
|---|---|---|
| `ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors` | 21.5 GB | `LTX` |
| `gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors` | 15.4 GB | `LTX_ENCODER` |
| `ltx-2.5-video-vae-bf16.safetensors` | 1.5 GB | `LTX_VAE` |
| `ltx-2.5-audio-vae-bf16.safetensors` | 0.4 GB | `LTX_SOUND_VAE` |
| `ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` | 1.0 GB | `LTX_UPSCALER` |

Hugging Face hands them out once you are signed in and have accepted the license there, so the **Downloads** tab opens its page in your browser and links the five files instead of fetching them itself. Name them there, or on the page under **Video model**, on the computer itself. `start-ltx-video.bat` runs it alone. `start-all-models.bat` offers it beside the others; it takes turns with them on the card.

- **The description:** one shot, as a camera would see it: first the place, the time of day and the light, then what happens, in order, how it looks, how the camera moves, and what is heard. Spoken words go in "quotes". Five to eight plain sentences work best. "Behind the counter of a cosy bakery in the morning light" gave a street café at dusk; "Interior of a small bakery early in the morning, golden sunlight through a large window" gave exactly that. The chat model writes such descriptions for you.
- **Pictures:** up to eight. Each can be the first frame, the last one, or stand at any second between. They are cut to the video's shape.
- **Size and length:** at 24 frames per second up to 5 s at 1280 x 704, 7 s at 1024 x 576 and 13 s at 768 x 448, also upright and square.
- **Memory:** up to 12.8 GiB of VRAM and about 20 GB of system RAM, besides Windows. The chat model leaves the card while a video is made.
- **It goes on without you:** close the page, and the video is made all the same. A stopped or failed one goes on from its last finished pass with **Go on**, also after a restart.
- **Longer stories:** **Go on from its end** makes the last frame the start of the next video.
- **In a chat:** tick **Make videos** under the message box. The chat model writes the description, can draw the first frame itself, and sees six frames of the result if it has vision.
- **Kept videos:** they stay in the folder `videos` of `--keep-dir` until you press **Delete**. Prompts that were read before are kept as well, so another try starts sooner.

**API**, in the form of OpenAI's:

| Address | What it does |
|---|---|
| `POST /v1/videos` | Begins a video and answers at once with its `id`. Takes `prompt`, `size` (`1280x704`, or `landscape`, `portrait`, `square`, `auto`), `seconds`, `fps`, `seed`, `passes` (2 or 1), `fill` (1, 2, 4 or 8: how many times as many frames come out as LTX-2.5 makes), `image` and `last_image` (data URLs), or `pictures`: a list of `image`, `at` (`first`, `last` or seconds) and `strength` |
| `GET /v1/videos/ID` | How far it is: `status` and `progress`. `GET /v1/videos` lists all |
| `GET /v1/videos/ID/content` | The `.mp4`. With `part`: `poster`, `last` (the last frame) or `sheet` (six frames) |
| `POST /v1/videos/ID/cancel`, `/resume`, `/delete` | Stops it, goes on with it, deletes it |
| `POST /v1/videos/depth` | Begins the [depth map](#depth-maps) of a video |
| `POST /v1/videos/smooth` | Begins a [smoother copy](#smoother-videos) of a video. Takes `video` (a data URL) or `id` (one made here), `times` (2, 4 or 8), `start`, `seconds` and `title` |

**License:** LTX-2.5's weights have the [LTX-2.x Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x): free of charge below 10 million dollars of yearly revenue. Videos must be marked as made by a machine, so every file says so in its comment. Leave that in.

Measurements: [results-ltx25-a770m.txt](../results-ltx25-a770m.txt).

#### Smoother videos

FILM paints the frames between two frames of a video: it finds out where everything moves, bends both frames towards the moment in between and makes one picture of the two. It is a small model (69 MB, Apache-2.0) and far quicker for a frame than LTX-2.5. Get `film_net_fp16.safetensors` on the tab **Downloads**, or name it as `FILM` in `local-paths.bat`.

- **Any video:** open **Smoother video** on the Video tab, choose a file and how many times as many frames it gets: 2, 4 or 8, up to 120 in a second. The sound stays.
- **A video made here:** press **Smoother** below it.
- **New videos:** with **Frames filled in**, LTX-2.5 makes only every second, fourth or eighth frame, and FILM the others. The video keeps its frames per second and its length.
- **Its limits:** it can only show what is in the two frames around a gap. The further things move from one to the next, the more they blur or double. In our two test clips, 2 times was hard to tell from real frames even with a spinning dancer. At 4 times her arms and legs smeared, while a sailing boat stayed clean at 8 times. Use 4 and 8 for slow scenes.
- **Cuts:** where a new scene begins, the nearer frame is shown again instead of a mix of both.

Measurements: [results-film-a770m.txt](../results-film-a770m.txt).

### Make songs

[ACE-Step 1.5](https://github.com/ace-step/ACE-Step-1.5) makes songs, with or without singing, from a description and lyrics. It runs in this engine, in 16 bits through the card's XMX units. Build it once with `build.bat music`, then name its folders on the page, under **Audio model**, or in `local-paths.bat` for `start-ace-step.bat`. The page then has an **Audio** tab. In `start-all-models.bat` it takes turns with the chat models.

| Song on the A770M | With the song planner | Without |
|---|---|---|
| 1 minute | 12 s | 1.9 s |
| 3 minutes | 26 s | 4.5 s |
| 10 minutes | 75 s | 15 s |

- **Describe it:** style, instruments, mood and voice in your own words, and the lyrics with marks such as `[Verse]` and `[Chorus]`. Without lyrics it is an instrumental.
- **If you like, set** the length (10 seconds to 10 minutes), tempo, key, beats per bar, the language of the lyrics and the seed. The same settings and seed give the same song again on the same device.
- **In a chat:** with **Make songs** ticked under the message box, the chat model can make songs itself. From a few words it writes the description and the lyrics the way ACE-Step's own guide asks for, sets a length that fits them, and the song appears in the reply with its player. The two models take turns on the card, so a song also costs the time for swapping: a song of 2:10 was in the chat 56 s after Qwen3.6-35B-A3B had asked for it, 22 s of them for making it. The chat model cannot hear the result. These songs stay in the browser with the chat, as MP3 if ffmpeg is installed. The model can save them as files, like pictures.
- **Fast or full quality:** with ACE-Step's base model (`acestep-v15-base`) named as **Full music model**, every song can be made either way. The fast model takes 8 steps, the full one 50 with guidance, two passes each. Choose under **Quality** on the Audio tab; in a chat, the model asks you which one you want before it makes a song. Only one of the two is loaded at a time, so changing between them costs 13 to 27 s. On the A770M a song of 1 minute takes 21 s in full quality with the planner and 11 s without, one of 3 minutes 51 s with it; on the Iris Xe 1 minute takes two and a half minutes without the planner. If you name the base model as the only music model, all songs are made with it.
- **Another take:** every song in a chat has a **Regenerate** button. It makes the song again from the same description, lyrics and settings with another seed. The new take stands first and is the one the model saves when you ask for a file; the earlier ones stay until you remove them.
- **The song planner** is a language model of its own (1.7 billion parameters). It chooses what you left open, may add to your description, and sketches the melody before the music model fills it in. Switch it off for speed. It writes its own description in place of yours, which can change the genre: dubstep often became hardstyle. So a song from a chat keeps the chat model's description when that has 160 characters or more. For a lively song, name the genre with its drums and bass, and say what is quiet, what comes in and where it peaks.
- **How strictly, how freely:** with the planner on, three sliders sit under its switch. **Follows the prompt** (1 to 3, usual 2) is how closely the sketch keeps to your description and lyrics, **Creativity** (0.1 to 2, usual 0.85) is how freely the planner chooses, and **Keeps to the sketch** (0 to 1, usual 1) is for how much of the way the music follows it. The usual values are ACE-Step's own. In listening tests 1.5 and 1.0 for the first two gave more varied songs, but in longer ones the harmony wandered a little in the second half. A detailed description helps more than either slider.
- **More settings:** variation of a song you like, fades, and several takes one after another, each with its own seed. **Expert settings** hold the rest of what ACE-Step's own program offers: number and spacing of the steps, Euler, Heun or SDE, guidance (APG or ADG, its strength and range) for full quality, the planner's sampling, and small corrections of the steps and of the finished music. **Usual settings again** puts everything back.
- **Work from a recording:** choose under **What to make** and give a sound file or one of your songs (**Use as recording**).
  - *Cover:* the same song in another style, close to the recording or far from it.
  - *Make a part anew, or the song longer:* only the chosen seconds change. An end behind the end of the recording, or a start below 0, makes it longer. In the waveform editor, **Make this part anew** does it for the part you have chosen.
  - *Same recording, other words:* changes it as far as the new description and lyrics differ from the old.
  - *Take one instrument out, add an instrument, add the band:* for twelve kinds of instruments and voices.
  - The model does not always manage the last three: with some seeds it only copies the recording, with others it makes things up. The engine compares each result with the recording and tries up to four seeds (`tries` in the API); if none was good, the song's card says so. What you get is played anew by the model, not cut out of the recording, so it differs a little from it.
  - The last four need the full model. The planner is not used for any of them.
- **Sound like this recording** (under **More settings**) takes up the sound, voice and mood of a recording, not its melody. Only use recordings and voices you may use.
- **Describe it for me** lets the song planner listen to a recording and fill in the description, lyrics, tempo and key. It can be wrong, above all about the words.
- **Fuller sound:** after each step of the fast model comes a small correction, DCW, as in ACE-Step's own program since 2026. For `music.exe`, `--correction 0` leaves it out.
- **Clicks:** the fast model sometimes leaves a spike of less than a millisecond in a quiet song, in its authors' code, too. The engine finds such spikes and draws only those samples again from the sound around them, usually under 0.03% of a song. Ticks in groups or in a rhythm stay. Switch: **More settings**, **Remove clicks**; in the API `remove_clicks`; for `music.exe` `--keep-clicks`.
- **Mend a song yourself:** **Edit** under a song, on the Audio tab and in chats, shows its waveform. Drag to choose a part, or type its times, then remove clicks, change volume, bass or treble, cut hiss or rumble, fade, silence it or cut it out. Outside the part no sample changes, unless the result would distort and the whole song has to be made quieter, which it then says. Every step can be undone, and the first version stays. All of it runs in the browser (`serve/web/mend.js`, `wave.js`; test: `node serve/test_mend.js`).
- **Or let the chat model do it:** say what is wrong and when. It has the same tools as `edit_song` and can measure loudness, quiet places and clicks, but it does not hear the song. It cannot mend wrong notes or bad singing that way; for those it has `rework_song`, which makes covers, new parts and longer versions with the music model, and can have the planner listen to a song and describe it.
- **Listen and keep:** every song gets a card with a player, its settings and a download. The server keeps the last six songs in memory until it stops, and no files.
- **Files:** four folders of ACE-Step 1.5: `acestep-v15-turbo`, `Qwen3-Embedding-0.6B`, `vae` and, for the planner, `acestep-5Hz-lm-1.7B`. A fifth, `acestep-v15-base`, is for full quality. These paths can only be changed in a browser on the computer itself.
- **Memory:** 9.6 GiB of VRAM at most, with the planner and 10 minutes of music. Loading takes about 30 s.
- **API:** `/v1/audio/music` with `prompt`, `lyrics`, `duration`, `bpm`, `key`, `time_signature` (2, 3, 4 or 6), `language`, `seed`, `quality` (`fast` or `full`), `planner`, `enhance` (whether the planner may add to the description), `remove_clicks` and `response_format`: `wav`, `b64_json`, or `mp3`, `flac` and `opus` with ffmpeg installed. With `stream` it reports its progress and ends with the song's address.
- **API, the settings:** `/api/audio` lists every setting under `settings`, with its usual value, limits and meaning. Send the ones you want to change by name, such as `"sketch_strength": 0.6` or `"steps": 12`.
- **API, recordings:** add `task` (`cover`, `repaint`, `reword`, `extract`, `add` or `complete`) and `source`: the file in base64, or the `id` of one of the last six songs. WAV always works, other formats with ffmpeg installed. A request can have up to 64 MB, a recording up to 10 minutes.
  - `cover`: `closeness` 0 to 1, `cover_from`: `sketch` or `sound`
  - `repaint`: `start` and `end` in seconds, `strength` 0 to 1
  - `extract`, `add`, `complete`: `tracks`; for `add` also `mix`
  - `reword`: `source_prompt`, `source_lyrics`, `edit_start`, `edit_end`, `edit_draws`
  - `sound_like` is a recording for the sound alone, with or without a task
  - `/v1/audio/music/describe` with `source` answers with `caption`, `lyrics`, `bpm`, `key`, `time_signature` and `language`.
- **Not yet:** the 4B planner and LoRAs.

Measurements: [results-ace-step-a770m.txt](../results-ace-step-a770m.txt).

**Without the graphics card:** the Iris Xe in the processor or the processor alone can make the same songs, while a chat model stays on the card. Choose it under **Audio model** as "Runs on", or with `--music-device xe` or `cpu`. The Xe has a program of its own, built with `build_xe.bat music`. Both need about 9 GiB of system RAM. The processor slows down to its power limit after a minute or two, hence the range.

| i7-12700H, song of 1 minute | With the song planner | Without |
|---|---|---|
| Iris Xe (96 units) | 64 s | 20 s |
| Processor (AVX2) | 100 s to 3 min | 1 to 2 min |

### Speak, with ready-made, described and cloned voices

[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) reads any text aloud in ten languages: Chinese, English, Japanese, Korean, German, French, Russian, Portuguese, Spanish and Italian. It runs in this engine, in 16 bits through the card's XMX units. Build it once with `build.bat speech`, then name its folders on the page, under **Speech model**, or in `local-paths.bat` for `start-qwen3-tts.bat`. The **Audio** tab then has **Speech**. In `start-all-models.bat` it takes turns with the chat models.

| Folder | What it adds |
|---|---|
| `Qwen3-TTS-12Hz-1.7B-CustomVoice` or `0.6B` | Nine ready-made voices. The 1.7B model can also be told how to speak: "whispering, a little afraid". |
| `Qwen3-TTS-12Hz-1.7B-VoiceDesign` | A new voice from a description in words. |
| `Qwen3-TTS-12Hz-1.7B-Base` or `0.6B` | The voice in a recording, and with it all saved voices. |

One folder is enough. Only one of the models is loaded at a time.

- **Hear it at once:** the page plays the speech while it is still being made.
- **Save a voice:** like a described voice? **Save voice** keeps it under a name, and from then on it speaks any text. A recording of 1 to 60 seconds can become a voice, too; 5 to 20 are best, and it sounds closer with the words that are said in it. With an omni model set up, the page can write these down for you. Only use voices of people who have given you permission.
- **In a chat:** with **Speak texts** ticked under the message box, the chat model can speak with your saved voices or make up new ones and save them. Each speech appears with its player and has a **Regenerate** button.
- **Everything is kept** on the computer, in `cache/speech` and `cache/voices`, until you delete it on the page.
- **Long texts** of up to 20,000 characters are spoken in parts of about 700 that end where a sentence ends. A text for a described voice can have 1,500, as every part would get a voice of its own: save the voice first.
- **Short scraps can go astray with the 0.6B model.** A few words without a full sentence, in a language that is not the voice's own, sometimes come out as babble: "One more, kept." in Sohee's voice did so in 7 of 37 tries, and in at least 2 of 36 when the model is computed in 32 bits with PyTorch. The 1.7B model kept to English in all 24. With 0.6B, write a full sentence, choose a voice native in the language, or try another seed.
- **API:** `/v1/audio/speech` as OpenAI has it, with `input`, `voice` (a ready-made or saved one, or OpenAI's names), `instructions`, `response_format` (`wav`, `pcm`, and with ffmpeg `mp3`, `flac` and `opus`) and `"stream_format": "sse"` for sound while it is being made. Also: `description` for a described voice, `language`, `seed`, and `"keep": true` to keep it for the page. `GET /v1/audio/voices` lists the voices. Where an omni model is set up, a request that names none of these voices still goes to it, so that a chat model can stay on the card.

| On the A770M | Compared with speaking | First sound after |
|---|---|---|
| 1.7B | 1.8 to 2 times as fast | 0.5 s; 1.4 s for a new recording |
| 0.6B | 2.3 times as fast | |

The 1.7B model takes 3.3 GiB of VRAM with its sound decoder. Measurements and checks: [results-qwen3-tts-a770m.txt](../results-qwen3-tts-a770m.txt).

**On the Iris Xe:** choose it under **Speech model** as "Runs on", or with `--speech-device xe`, and build it with `build_xe.bat speech`. A chat model can stay on the card then, but speech takes about 1.5 times as long to make as to say with the 0.6B models, and more than twice as long with 1.7B.

### Hearing, speaking, video, and images for models without vision

A small second model, LFM3-Omni-2B, gives these to every model. It runs in this engine, as a process of its own. Put its two paths (`OMNI`, `OMNI_VISION`) in `local-paths.bat`, build it once (`build_module.bat lfm3-2b` and `build_vision.bat`), and have `ffmpeg` in the PATH.

| Message part or endpoint | What happens |
| --- | --- |
| `input_audio` | The recording is written down and goes to the main model as text. |
| `input_video` | Eight pictures and the soundtrack in words. A model without vision gets a description instead. |
| `image_url`, model without vision | The omni model describes the image, with the question in mind. |
| `"modalities": ["text", "audio"]` | The reply comes with a WAV of it. |
| `/v1/audio/transcriptions`, `/v1/audio/speech` | Speech to text and text to speech. |

The chat page takes recordings and videos as files, has a Speak button, and can read replies aloud.

| Time for | Arc A770M | Iris Xe |
| --- | ---: | ---: |
| a picture of 1024 x 512, with a description | 4.6 s | 14.3 s |
| a recording of 16 s | 1.0 s | 2.9 s |
| a video of 10 s, with a description | 7.7 s | 23.6 s |
| saying a sentence of 2.9 s | 1.2 s | 2.2 s |

Measured on 2026-12-24, one run each, after a first request; starting it takes about 5 s. The very first start ever takes longer, because the graphics driver compiles the kernels then (they are kept in `cache/kernels`).

`--omni-device auto` (the default) uses the graphics card if 5 GiB of VRAM are free when the omni model is first needed, and otherwise the graphics unit inside the processor. `gpu` loads it before the main model and keeps it there: the main model gets 3 GiB less. `igpu` always uses the unit in the processor.

**The graphics unit inside the processor** (here the Iris Xe of an i7-12700H) needs no VRAM and leaves the CPU to the main model. That helps most where the CPU computes experts. If the unit does not show up, it may be switched off in the Device Manager or the BIOS.

The main model sees only the omni model's words. Details that a 2B model misses or gets wrong are lost, so use the model's own `mmproj` where there is one.

### Saved chats

The server keeps each chat of the chat page as a JSON file in `cache/chats` (the folder `chats` in `--keep-dir`). The pictures and songs made in it are beside it, in `media`. All your browsers show the same list; on a phone, press **Chats**.

- **Older chats** that a browser kept for itself move to the server when you open the page there. The browser lets go of its copy only after the server has saved it.
- **Without the server** a new message stays in the browser and is saved when the server is back.
- **Two browsers at once:** if both change the same chat, both versions are kept, one as a copy. While one page takes in a reply, the others wait for it, so that no tool runs twice. **Continue here** takes the reply over.
- **Who can read them:** a browser on the computer itself, and everyone on your network who has the API key. Through the tunnel or a relay, chats stay in the browser that made them.
- **Deleting** a chat deletes its file, and the pictures and songs that no other chat shows.
- `--no-save-chats` leaves all chats in the browsers.

### Archived chats

**Archive**, beside a chat in the list, packs the chat away: its messages, its pictures and songs, and what the model had read of it. It leaves the list, and **Archive** under the list shows it with **Bring back**. After that the model goes on without reading the chat again.

- **What is shared is stored once.** Most chats start with the same system prompt and tools, and that part of the context is the same, byte for byte. Files are cut into pieces of about 16 KB at places that their content decides, and every piece is stored once for all chats and models, compressed with zstd. Two conversations of 117,000 tokens with Muse-Glimmer that had 93,000 in common: the first took 959 MiB of its 1,016, the second only 401 of its 1,028.
- **How long it takes:** 13 to 16 seconds for each GB in, and about 8 back. In a test with 13,627 tokens the chat was back after 1.6 seconds and the next answer came 1.2 seconds later; reading it again took 41.
- **The model must be loaded** for its context to be archived too. Otherwise, or if the chat is shorter than 1,024 tokens, only the messages and pictures are, and the page says so. The context fits the same model file, cache format and settings.
- **Safety:** a chat leaves the list only after its archived copy has been read back and compared. Every piece has a checksum, which is checked again when the chat comes back.
- **Where:** in the folder `archive` of `--keep-dir`, or in `--archive-dir`. The files in it grow to 512 MiB each (`--archive-pack-mib`). They hold what was said, so treat the folder as private. It has no size limit: delete archived chats to get the room back. 1 GiB of the drive always stays free.

`python serve/test_chats.py` checks this.

### Work in a folder

Press **Workspace** under the message box and choose a folder. The model then has tools for it: list, find, search, read, look at images, write, edit, delete, run commands, git, and skills. The tick at **Work in ...** turns them on and off for the messages you send.

- **New folders are chosen at the computer itself,** in a browser there at `localhost`. From a phone or another computer you can switch between the folders chosen before, and close the workspace, if the server has an API key.
- **It is one folder for the whole server,** and it is remembered across restarts (`workspaces.json` in `--keep-dir`). If someone switches while a reply is running, its next tool call does nothing and the reply stops.
- `--workspace C:\path\to\project` opens a folder at the start instead. Through the tunnel or a relay there is no workspace; for the tunnel see [below](#files-and-programs-through-the-tunnel).

**The model can give you a file.** Ask for a download link, and it writes one into its reply; a click saves the file from the workspace on the device you are using. Through the tunnel it can give you files from the folder of the chat. Not through a relay.

**The model can look at images.** `view_image` opens a PNG, JPEG, WebP, GIF or BMP file of the workspace: a cover you ask about, or a screenshot or chart that the model has just made and wants to check. You see the picture in the chat, too. It gets a number there, so the tools that change pictures or make 3D models from them can take it.

**The model can take screenshots.** `screenshot` with a command starts a program in the sandbox, takes a picture of its window and ends it, so the model can check an app it has just written. Without a command it takes a picture of the whole screen or of one of your windows, also one that others cover. That and the list of open windows (`list_windows`) always ask you first, even if commands may run without asking. What it sees goes to your model only, and stays with the chat.

**Over the API** a tool result may hold pictures as well, next to its text. Three forms work, all with the picture itself as base64: OpenAI's `image_url`, Anthropic's `source`, and MCP's `data` with `mimeType`. If a model's chat template has no place for pictures in tool results, the server puts them into a message right after. `/v1/models` says what a model takes (`architecture.input_modalities`). Some programs have to be told: for opencode, set `attachment` and `modalities` as in [tests/coding-task/opencode.example.json](../tests/coding-task/opencode.example.json).

What the tools may do:

- **It asks first** before it runs a command, deletes something, or uses git to change something. Settings has a switch to stop asking; it is off again when the page is reloaded.
- **Commands run in a sandbox.** They run at Windows' low integrity level and can write only to the workspace. They get a time limit, 8 GiB of memory and none of your environment's other variables. They run in PowerShell 7 if it is installed, but not in the one from the Microsoft Store: programs started by that one leave the sandbox's limits, so the PowerShell of Windows is used instead.
- **The sandbox does not stop reading.** A command can still read your files and use the network. Look at what you allow.
- **The folder is marked** so that low-integrity programs can write to it. To undo that: `icacls C:\path\to\project /setintegritylevel (OI)(CI)M`. On a drive where you may change files but not their marks, the server first gives your own account that right (`WO`) on the folder. Where Windows refuses that, too, commands can only read there, and the model is told so.
- **Undo:** files that the file tools change or delete are copied to `cache/undo` first. Changes made by commands are not.
- **Skills** are folders with a `SKILL.md` (name and description at the top, instructions below). 25 come along: for finding bugs, reviewing changes, tests, documentation, plans, research, several programming languages and more. The model sees only their names and descriptions, about 600 tokens, and reads one when it needs it. They are read from `skills/`, from the workspace's `.balrog/skills`, and from `--skills`. An `AGENTS.md` in the workspace is read too.

`python serve/test_workspace.py` checks the limits, including attempts to leave the folder.

### Agents

With a workspace (or tools of other programs) in use, the model may hand parts of the work to agents. Untick **Use agents** under the message box if you do not want that.

- **An agent starts with an empty context:** the system prompt, the tools, the skills, and the task that the chat's model (the lead) wrote for it. Only its report goes back. So the lead's context stays small, and the team together can hold far more than one context.
- **Side by side or in turns.** With a model that [answers several conversations at once](#several-conversations-at-once), such as SmolSwarm, the agents work at the same time, and a message reaches another one in the middle of its work. With other models they take turns: each keeps the card until it is finished or waits for an answer. The lead gets their reports together, when the last one is done.
- **You choose how many,** beside **Use agents**: two swarms of four (the default), one swarm, or 1 to 8 single agents. The model decides when it needs them; tick **Ask for swarms** (or **agents**) to have each of your messages ask for them.
- **The lead looks after them.** When agents work for long, the lead is called every 15 minutes: it gets what each of them said last and what is new on the boards, looks at the files, runs the tests, and steps in if they go round in circles. With another model than theirs, they wait meanwhile, as the card has to change models twice. Settings has the minutes; 0 switches it off. In [our test](../results-parallel-a770m.txt), Muse led two swarms that wrote two small Python libraries: the easy one came right by itself, the harder one only after Muse had found a wrong test and given the swarm the whole procedure. 65 of 65 tests passed at the end.
- **They write to each other.** An agent can ask the lead, or ask the agent that owns a file for a change in it, and wait for the answer. A message arrives with the next step.
- **Another model for an agent:** the lead can choose a faster one for simple work. That costs a change of models.
- **A swarm is four equal agents with the same task.** They talk on a message board of their own, try different ways and check each other; each gives its own final answer, and the lead gets all four. Two swarms do not see each other. The lead reads both boards and can write on them. In the Agents tab each swarm has a tab of its own, and in it one for the board and one for each member. You read along there; what you want to tell a swarm, you tell the lead. SmolSwarm-9B was [trained in teams of four like this](https://huggingface.co/HuggingFaceSwarms/SmolSwarm-9B), so a swarm uses it if it is there, without thinking, as its makers advise.
- **Results show up on the board by themselves.** When a member is finished, the others read its result with their next step, so that they do not do it again.
- **Nobody undoes another's work.** An agent cannot replace a file that somebody else has changed since it last read it: it is told who did, and has to read it first and change only what is wrong.
- **The Agents tab** appears beside Chat when the first agent starts. It shows each agent's whole log, and you can write to each single agent there.
- **The logs can be searched.** With `agent_log` the lead, or an agent it asks to, reads what another one thought, did and got back, to find the step at which something went wrong.

Agents live in the page: it has to stay open while they work. They are saved with the chats, and deleted with the chat they belong to. An archived chat does not take its agents along; they then stand in the list as chats of their own.

### Several conversations at once

SmolSwarm-9B and the Qwen3.6 35B family (with its Qwen3.8 distills) can compute the next token of several conversations in one pass over the model. Each conversation alone is slower, all together are much faster.

| Writing, tokens a second of all together | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| **SmolSwarm-9B**, 57,344 tokens of context each | 46 | 84 | 138 | **229** |
| **Qwen3.6-35B-A3B**, 32,768 tokens each | 97 with drafting, 77 without | 113 | **150** | |

Measured through the server on an A770M laptop chip, with 400 tokens for each conversation ([details](../results-parallel-a770m.txt)). 

Agents do not only write. In a test that copies their work (a shared start of 11,000 tokens, then six steps, each with 200 tokens written and about 430 read):

| Written in the whole time, tokens a second | In turns | Side by side | |
|---|---|---|---|
| **SmolSwarm-9B**, 4 agents | 36 | 79 | **2.2x** |
| **SmolSwarm-9B**, 8 agents | 36 (measured with 4) | 100 | **2.8x** |
| **Qwen3.6-35B-A3B**, 4 agents | 59, with drafting | 75 | **1.3x** |

With four contexts of 131,072 tokens, more of Qwen's experts have to wait in system RAM, and four together reach 93: then one at a time with drafting is as good.

- **Set it on the Model tab:** "Conversations answered at once", or `--seats N`, or `"seats"` in `models.json`. Up to 8 with SmolSwarm, where it is on, and up to 4 with the Qwen models, where it is off.
- **The weights are loaded once.** Each conversation gets the whole context length, in video memory. If they do not fit together, the server loads the model for as many as do. A shorter context or a smaller cache format makes room for more: eight contexts of 131,072 tokens fit with tq3 or tq2, eight of 98,304 with tq4, all as fast as with int8.
- **Any program can use it:** requests to the API that arrive at the same time are answered together. While the prompt of a new one is read, the others go on writing, more slowly.
- **Nothing changes in the answers.** In our test, conversations computed together gave the same scores as each one alone.
- **Limits:** a drafter (MTP) is not used then, and RotQuant caches stay with one conversation at a time.

### Repair a 3D model

Many 3D models have errors that slicers, game engines and Blender trip over. The chat has a tool for them, `cleanup_model`: say "repair model 1", or name a `.glb` or `.stl` file of the workspace, from any program. The 3D tab has a **Repair** button. It takes about a second for 100,000 triangles, on the processor, and the first model is kept.

- **Holes** are closed, and the texture beside them goes on over the patch. Openings that look meant, like the border of a flat sheet, stay open unless you ask for all to be closed.
- **Edges and points where more than two faces meet** ("non-manifold") are separated, by about 0.01% of the model's size, so that programs which join near points do not bring them back.
- **Double faces, faces without area and faces the wrong way round** are removed or turned.
- **Everything else stays:** textures, seams, materials, and the height map of balrog4arc's own models. If nothing is wrong, it says so and changes nothing.

It only runs when you ask, never by itself after a model is made. **If you are not happy with the result, say so:** with [Blender switched on](#add-tools-of-other-programs-mcp), the model is told to go on there and work on the mesh itself. If Blender is in the list but switched off, it asks you to switch it on.

It does not repair parts that pass through each other, or change the design. Compressed `.glb` files (Draco, meshopt) and models with morph targets are refused. A generated car had 0 open edges but 21 crowded ones with 5,000 triangles and 59 with 100,000; afterwards Blender found none, also when joining points at 0.00001. `python serve/test_mesh_clean.py [model.glb]` checks it.

### Programs that come along

The releases include two of balrogbob's other projects, each built from its own source:

- **[prettysuite](https://github.com/balrogbob/prettysuite)** (Apache-2.0). In a workspace, the model can use its command line tools: `prettybox` with more than 60 small Unix tools (awk, sed, sort, tar and so on), `docpretty` to read and write Word files, `slidepretty` for PowerPoint files and pictures of slides, and others for JSON, tables, checksums and searching. They run in the same sandbox as all commands. The programs with windows are in `bin/pretty`.
- **[AndoC](https://github.com/balrogbob/andoc)**, a C and C++ compiler for native Windows programs and for POSIX programs on Windows. The skill `andoc` tells the model how to use it. If you publish a program compiled with it, its license asks for the words "Compiled with AndoC" in the documentation.

Working from the source instead: `bash setup/build_pretty.sh`, on Linux or in WSL, builds both into `bin`. `setup/pretty.pins` names the exact commits. prettysuite's programs are compiled with AndoC.

### Files and programs through the tunnel

When you open the chat page over the internet, tick **Work with files**, and the model gets an empty folder on the server for this chat, and programs to work in it: the tools above, Python with numpy and Pillow (in the releases) and the C compiler. Ask for a Word file, a table or a picture, and it gives you a link to download it. The agents of a chat share its folder. Deleting the chat deletes the folder.

**Add files** puts any file of up to 45 MB into the folder, where the model can work with it. It reads short text files and the text of Word and PowerPoint files right away; a picture it also sees, if the model can see. If you take a file off the message before sending, it is deleted from the folder, too.

Somebody far away must not get what you allow yourself at home, so these programs run in an AppContainer, the cage that Windows uses for store apps:

- **Files:** they see the folder of their chat, the tools and Windows' own files. Your files, the server's files and other chats are closed to them.
- **Network:** none, neither the internet nor your home network nor this computer.
- **Your session:** their windows open on a desktop that nobody sees, and the clipboard is closed.
- **Its own shell:** commands are scripts for [shellpretty](https://github.com/balrogbob/prettysuite), which understands most of bash: variables, `$(...)`, loops, `if`, `case`, functions, arrays, wildcards, pipes and here-documents. Associative arrays (`declare -A`) are missing. What a script starts with `&` ends with the script. The shell runs in the cage like any other program, so a script can do no more than the programs themselves. The server does not read the script.
- **Limits:** 2 GB of memory and 32 processes for each command, four commands at a time on the server, ten minutes for one command, 512 MB for each chat and 10 GB for all. The disk is looked at five times a second, so a program can write a few hundred MB more before it is stopped. Nothing new is written when the drive has less than 5 GB free.
- **Names:** instead of your name and your computer's, they get made-up ones, such as `balrog4821` on `balrogsys-1-1`. This keeps the real names out of ordinary answers, but it is no wall: the programs run as your Windows user, so one that is written for it can still find out both names.

The folders are in `cages` in `--keep-dir`. They are not deleted by themselves when a browser forgets its chats. Windows keeps a small entry named `balrog4arc.cage` for your user, and the tools' folders get a read permission for it. `--no-internet-tools` turns all of this off. `python serve/test_cage.py` tries to break out.

### Search and read the web

Tick **Use the web** under the message box, and the model gets two tools. They need no account, no key and no workspace, and agents have them too.

- **`web_search`** searches with DuckDuckGo and returns titles, addresses and short texts.
- **`web_fetch`** reads a page as Markdown: the main part without menus, with its links, tables and code. Long pages come in parts of 12,000 characters. It also reads text and JSON files, but no PDFs, and it runs no scripts, so pages that only a script fills stay empty.

Good to know:

- **It is off until you tick it.** What the model searches for and the pages it opens leave your computer, without a question each time. With a workspace open as well, a malicious page could try to talk the model into sending parts of your files. So tick both only if you need both.
- **Only the public internet.** Addresses of this computer and of your own network are refused, also when a public page redirects to them.
- **DuckDuckGo sometimes asks whether a person is searching.** The tool does not work around that. It tells the model, which then goes on without a search.
- The web tools work in the chat page, not through the API, a tunnel or a relay.

Two projects with the same aim for other programs: [duckduckgo-mcp-server](https://github.com/nickclyde/duckduckgo-mcp-server) and [webfetch-mcp](https://github.com/manooll/webfetch-mcp) (both MIT). The tools here are written anew.

### Add tools of other programs (MCP)

The model on the chat page can use the tools of any program that speaks the [Model Context Protocol](https://modelcontextprotocol.io), Blender for example. The programs are listed in `mcp.json`, in the same form as for Claude Desktop and other apps:

1. Press **Workspace**, then **Edit the list…** That opens `mcp.json` in Notepad; the first time it is a copy of [mcp.example.json](../mcp.example.json), which holds Blender.
2. Save it, open the panel again and tick the program. The first start can take a minute or two, if the program has to download itself.
3. Ask for something. Each use of a tool shows what it will do, and you allow it or not. **Always allow this tool** holds until the page is closed.

**These programs are not in the workspace's sandbox.** They run with all your rights, and Blender's tool runs any Python code the model writes. Only add programs you trust, and read what you allow. So:

- **Only the file says what is started.** The page can switch programs on and off, and nothing else.
- **Other devices do not get the tools,** with or without the API key, unless a program's entry has `"network": true`. Through the tunnel or a relay there are none.
- "Run commands and delete files without asking" does not count for them.

| In a program's entry | |
|---|---|
| `command`, `args`, `env`, `cwd` | what to start. `%NAME%` stands for an environment variable |
| `url`, `headers` | instead of a command: the address of a program that already runs (streamable HTTP) |
| `tools` | offer only these. Every tool's description costs context, and some programs have dozens |
| `allow` | these need no question |
| `tell` | advice of yours to the model about this program |
| `timeout` | seconds for one call, 600 if it is left out |
| `disabled` | `true` leaves the entry out |

**Blender** needs [Blender](https://www.blender.org/download/), [uv](https://docs.astral.sh/uv/) and the add-on of [MCP for Blender](https://github.com/ahujasid/mcp-for-blender) (a program of its own, GPL-3.0 or later, not part of balrog4arc): `uvx mcp-for-blender install-addon`, then switch the add-on on in Blender's preferences. Blender has to be open while the model uses it. If `uvx` fails, install `mcp-for-blender` with pip into a Python environment of its own, and give the path of its `mcp-for-blender.exe` as the `command`. For a portable Blender, set `BLENDERMCP_ADDONS_DIR` to its `portable\scripts\addons` before `install-addon`. On a computer with two graphics units, choose the smaller one under Preferences, System, so that Blender does not take video memory from the model.

It pairs with the [3D model maker](#make-3d-models), for changes to a shape. For holes and other errors in a mesh, [Repair](#repair-a-3d-model) comes first, and Blender is the next step when that is not enough. The example leaves out the add-on's online services and turns its usage reports off. Tested with Blender 5.3.1 and MCP for Blender 2.7.0: a generated car was imported, changed, looked at, exported and loaded again. Blender's export leaves out the height map that balrog4arc puts into its files, so keep the original.

Programs that only speak MCP's newest version, 2026-07-28, do not work yet. `python serve/test_mcp.py` checks all of this without a model.

## A real coding session

Tool: [opencode](https://opencode.ai) 1.19.0, 131,072 tokens of context, 1 draft, the model's default temperature of 1.0. The project, the task and the tests are in [tests/coding-task](../tests/coding-task), and all figures in [results-server-a770m.txt](../results-server-a770m.txt).

**Task 1: fix three bugs, add two features, write tests, update the README. Solved.**

| | |
|---|---|
| Tests the model never saw | 7 of 7 pass |
| Its own tests | 31, all pass |
| Time, start to finish | 6 min 53 s |
| Requests | 35 |
| Largest context | 70,355 tokens |
| Prompt tokens already in place | 96.8% |
| Wait for the first token, typical step | 0.8 s |
| Writing speed | 45 to 66 tok/s |

An earlier run also passed all 7, but a time limit of 9.5 minutes stopped it during its clean-up.

**Task 2: find a bug planted in this engine's own source, from a user's description. Not solved.** The model read about 190 KB of dense C++ and thought for 11,911 tokens. The session then outgrew the context and opencode summarised it. The final answer pointed at the right idea, but as a guess and without a fix.

## Expert lodging

The engine reserves VRAM for the KV cache, and that space is empty until the context fills. Experts are parts of the model. The ones that did not fit permanently in VRAM are placed in that empty space, and they leave when the context reaches their rows. Each leaving expert costs one pointer write, because each one keeps a copy in system RAM.

This makes the slowdown with context length look steeper. The engine starts faster, so it falls further as the context grows. It is still an overall gain: 23% faster with an empty cache, shrinking to nothing once the cache is full. The alternative is to leave the empty space idle and keep those experts in system RAM. Scores are identical with and without lodging.

int8 cache, 262,144-token window, tok/s (fixed placement vs lodging, from section A of [results-placement-a770m.txt](../results-placement-a770m.txt). The last column is section C of the same file: lodging plus finer attention steps. That column includes a change to attention sizing, so its gain is not from lodging alone.

| Tokens cached | Fixed placement | Lodging | Plus finer attention steps (section C) |
|---|---|---|---|
| 0 | 63.8 | 78.5 | not measured |
| 32K | 51.7 | 60.2 | 62.5 |
| 131K | 30.1 | 32.3 | 41.2 |
| 197K | 28.2 | 29.5 | 33.2 |
| 262K (full) | 27.9 | 27.5 | 27.9 |

At 262K, no lodgers remain, so the lodging run has no gain there. The file shows 27.5 tok/s against 27.9 tok/s.

### Expert trading

Which experts a model needs depends on what it is writing. So while Qwen3.6 or one of its relatives writes, experts in system RAM that are used often trade places with experts in video memory that are not, a few after every token. The text stays the same, byte for byte.

| Qwen3.6-35B-A3B, int8 cache, tok/s | No trading | Trading |
|---|---|---|
| Drafter, 131,072-token context, code | 80.7 | 96.3 |
| Drafter, 131,072-token context, prose | 77.2 | 94.7 |
| Held to 8 GiB of video memory, code | 28.2 | 52.3 |
| Held to 8 GiB of video memory, prose | 29.5 | 54.9 |

Averages of two runs, except the first 8 GiB number (one run). The 8 GiB runs were made on the A770M with a limit, not on an 8 GB card. It is on by default; `B4A_SWAPS=0` turns it off. Details: [results-trading-a770m.txt](../results-trading-a770m.txt).

### Steady speed over a long session

The engine replays recorded passes, and the driver takes a little longer to launch the same recording each time. In the Qwen engine this added up: Qwen3.8 Distill's larger file fell from 57 to 28 tokens a second after some 14,500 tokens, in new conversations too, until the model was loaded again. Since 2026-12-29 each recording is made anew after 128 launches, which takes about 1.2 ms, and the speed stays where it was. The engines for Mistral, DeepSeek, Muse and Inkling do the same. `B4A_RENEW=N` sets another number, 0 turns it off. Details: [results-distill-a770m.txt](../results-distill-a770m.txt).

Picking the next token from the scores takes about 0.2 ms, also for models without a `top_k`. Until 2026-12-29 the server sorted the whole vocabulary for those, which cost Mistral two thirds of its speed at temperature 1 (7 instead of 23 tokens a second).

### A smaller VRAM margin

A model leaves 1,024 MiB of video memory free for the desktop. If the computer is used from other devices, that can be less: `--reserve-vram 512` for the server, or the field on the monitor page. It takes effect when a model is loaded next. The least is 512 MiB.

No model we tried got faster from it. Qwen3.6 and Qwen4 Compact have all their experts on the card anyway. Qwen3.8 Coder, most of whose experts are in system RAM, got 0.5 GiB more room, but wrote 9.9 tok/s instead of 12.1 to 12.4 (one run against two; the cause is not known). It may help when a model or a context only just does not fit.

There is something to lose if another program needs the memory while the model runs. Qwen3.6, writing, beside a program that keeps using what it took:

| Taken by the other program | 1,024 MiB left free | 512 MiB left free |
|---|---|---|
| nothing | 76.9 tok/s | 77.0 tok/s |
| 256 MiB | 74.2 tok/s | 72.7 tok/s |
| 512 MiB | 73.8 tok/s | 64.3 tok/s |
| 768 MiB | 63.0 tok/s | 15.0 tok/s |

All runs are in [results-margin-a770m.txt](../results-margin-a770m.txt).

## TurboQuant and the other cache formats

The KV cache precision is set with `--kv keys/values`, or in the Model tab. These formats are available: `int8` (default), `int8/int4`, `int4`, `tq4`, `tq4/tq3`, `tq3`, `tq4/tq2`, `tq3/tq2` and `tq2`, and for some models [RotQuant](#rotquant-1-a-half-or-a-quarter-bit) (`rq1`, `rq05`, `rq025`, for Inkling also `rq075`).

The TurboQuant formats (tq4, tq3, tq2) use the design of the [llama-cpp-turboquant-SYCL](https://github.com/balrogbob/llama-cpp-turboquant-SYCL) fork by balrogbob, which follows [TurboQuant (arXiv 2504.19874)](https://arxiv.org/abs/2504.19874). See [third_party/NOTICE.txt](../third_party/NOTICE.txt).

KL is measured against llama.cpp's fp16 cache over 6,141 positions. Speed is with 261,000 cached tokens, all of them read, the slowest case. Recall is 48 facts asked for after a text of 247,122 tokens, which really fills the window. All with Qwen3.6, from [results-kv-a770m.txt](../results-kv-a770m.txt).

| Format | GiB at 262K | Mean KL | Same top token | Speed at 261K | Recall (of 48) |
|---|---|---|---|---|---|
| int8 (default) | 2.6 | 0.0092 | 95.8% | 32.1 tok/s | not run |
| int8/int4 | 2.0 | 0.0151 | 94.7% | not measured | not run |
| int4 | 1.3 | 0.0225 | 93.7% | 36.6 tok/s | not run |
| **tq4** | 1.3 | 0.0143 | 95.1% | 36.7 tok/s | not run |
| tq4/tq3 | 1.1 | 0.0222 | 93.5% | not measured | not run |
| tq3 | 1.0 | 0.0297 | 92.1% | 39.4 tok/s | not run |
| tq4/tq2 | 1.0 | 0.0469 | 90.8% | 39.0 tok/s | 48 |
| tq3/tq2 | 0.8 | 0.0537 | 90.1% | not measured | not run |
| tq2 | 0.7 | 0.0765 | 88.4% | 43.5 tok/s | 48 |

- **tq4 is the one to pick when memory is tight.** It is as small and as fast as int4, and more exact. It used to be the slowest format (21.1 tok/s in the same test), because each attention head unpacked the same rows again. Now all heads that share a row unpack it once, which made int8 (29.4 before) and int4 (31.5) faster too.

The weak side of the lower-bit formats:

- **tq2 is the least exact.** It recalled everything in a full window, but only 6 of 24 facts in an older test that spreads 4.8K tokens over 262K positions with gaps between them (int8: 24, tq4: 21, tq3/tq2: 14).
- **No loops in the tests.** int8, tq4, tq3/tq2 and tq2 each wrote four greedy answers of 3,000 tokens without a loop at the end ([results-loops-a770m.txt](../results-loops-a770m.txt)).
- **At 1M cached tokens the smaller formats win.** With the whole cache in VRAM, int8 gave 7.5 tok/s, int8/int4 9.0 and tq2 9.9 ([results-placement-a770m.txt](../results-placement-a770m.txt), section C). A smaller cache leaves more room for experts: int8 pushed 9,349 of 10,240 into system RAM, tq2 only 3,012.

int8 is the default. It has the lowest mean KL of the nine formats (0.0092) and recalled 24 of 24 in the spread test at native context. It is also the largest, at 2.6 GiB at 262K.

### RotQuant: 1, a half or a quarter bit

`--kv rq05` (**Cache format** on the Model page) stores the context at half a bit a number, `rq1` at 1 bit and `rq025` at a quarter. RotQuant stores the context far smaller than TurboQuant does. It exists for the four Qwen3.6 and Qwen3.8 35B models with experts and, since 2026-12-30, for three 27B models: Qwen3.8 ASCII-Condensed, Swift 1.5 and Bonsai Swift. Since 2026-12-31, Inkling-2-Mini, Qwen3-Coder-Next and the Qwen3.8 Coder have it too. Loop4 does not have it yet. The other formats stay the better choice while the context fits: RotQuant reads and writes more slowly. It is for very long contexts, or for giving the space to more experts.

Qwen3.6-35B on an A770M, 20 numbers hidden in a text and asked for one by one ([all results](../results-rotquant-a770m.txt)). The first text is this README and other files of the project, the second is made-up prose in German, French and English:

| Format | Cache at 262K | Found after 74,079 tokens | Reads / writes | Found after 103,067 tokens | Reads / writes |
|---|---|---|---|---|---|
| int8 | 2.6 GiB | 20 | 855 / 53 tok/s | 20 | 706 / 50 tok/s |
| rq1 | 0.33 GiB | 20 | 276 / 34 tok/s | 20 | 202 / 28 tok/s |
| rq05 | 0.17 GiB | 20 | 414 / 42 tok/s | 20 | 333 / 38 tok/s |
| rq025 | 0.09 GiB | 19 | 571 / 47 tok/s | 16 | 485 / 46 tok/s |

About 0.1 GiB comes on top for the newest tokens, which stay in int8, and for the table.

These results are from 2026-12-30, with a table learned from one text of documentation and code. Since 2026-12-31 the server learns from a more varied text, and that helps a quarter bit: with the same prompts of made-up prose, `rq025` found 20 of 20 numbers instead of 18 after 88,693 tokens, and 20 instead of 17 after 103,067, at the same speed.

The 27B models gain the most, as they have the largest caches here. Qwen3.8-27B ASCII-Condensed, second text, without a drafter:

| Format | Cache at 131K / 262K | Found after 9,768 tokens | Writes | Found after 103,485 tokens | Reads / writes |
|---|---|---|---|---|---|
| tq4 | 2.06 / 4.12 GiB | 20 | 15.7 / 14.4 tok/s | 20 | 202 / 9 tok/s |
| rq05 | 0.27 / 0.53 GiB | 20 | 14.5 / 13.5 tok/s | 20 | 102 / 9 tok/s |
| rq025 | 0.14 / 0.28 GiB | 20 | 15.4 / 13.9 tok/s | 20 | 137 / 9.7 tok/s (code) |

Writes: code / prose; in the long text both are about 9. So half a bit writes as fast as tq4 behind a long text, but takes twice as long to read it. With the DFlash2 drafter it wrote code at 33 tok/s in the short text and prose at 15. Swift 1.5 and Bonsai Swift found 20 of 20 at half a bit in the short text. `rq1` runs on the 27B models too, but is untested there. The table and the working memory of these models take some more room than on the 35B.

The Coder models and Inkling, second text again, with 131,072 tokens of context:

| Model | Format | Found after a short text (8,000 to 9,000 tokens) | Found after a long text (89,000 to 97,000) | Reads / writes behind the long text |
|---|---|---|---|---|
| Qwen3-Coder-Next REAM | int8 | 20 | 20 | 419 / 20 to 26 tok/s |
| | rq05 | 20 | 20 | 305 / 19 to 25 tok/s |
| Qwen3-Coder-Next REAP192 | int8 | 20 | 20 | 613 / 35 to 57 tok/s |
| | rq05 | 20 | 20 | 386 / 34 to 35 tok/s |
| Qwen3.8 Coder | int8 | 20 | 20 | 373 / 16 to 18 tok/s |
| | rq05 | 20 | 20 | 257 / 16 tok/s |
| Inkling-2-Mini | int8 | 20 | 20 | - / 17 to 19 tok/s |
| | rq075 | 20 | 20 | 158 / 22 to 23 tok/s |
| | rq05 | 20 | 15 | 218 / 24 to 26 tok/s |

With the Qwen3.8 Coder, `rq05` leaves 8.94 GiB of video memory for experts instead of 7.83. Inkling as a whole takes 10.5 GiB instead of 12.5.

**Which size?** For Inkling take `rq075` (three quarters of a bit, which only this model has), because `rq05` forgets facts of a long text there, and `rq025` nearly all of them; it is only offered with `--allow-tq2-all`. For all others, `rq05` is the one to take: half the size of `rq1`, faster, and it found all 20 facts in nearly every test. With one of the Qwen3.8 distills it missed 1 of 100. Inkling with `rq075` once gave a wrong number in a text full of figures, so use `int8` where every figure counts. `rq025` is lossy: some numbers and names of a long text come back wrong or not at all.

How it works:
- **One code for all layers.** The keys that all layers keep of one token have much in common, and so have the values. A rotation, found once for each model, gathers what matters in few numbers. Those get up to 8 bits each, the weak ones 1 or none. The 27B models have 16 such layers and one code for every four of them: each layer has to read its whole code, and a shorter one is faster.
- **Every token keeps its weight.** Rounding makes keys shorter, by about a tenth at 1 bit and a third at a quarter. A rounded token would then lose against the newest ones, which are not rounded. So each layer stores the length at which a token gets the score it should have. Without this, half a bit found none of the 12 packed numbers in a short text of the second kind.
- **The newest 1,024 to 4,096 tokens stay in int8.** A token can only be packed when all layers are done with it.
- **The first time, the server learns the rotation** for your model file. It lets the model read a sample text in a dozen languages with tables and code, and works for one to four minutes, longer if the model loads from a slow drive. The table (45 to 155 MB) is kept in the folder `learned`. A saved conversation remembers which table packed it. If the table has changed since, the conversation is read again instead of being unpacked wrongly.
- **The wording of replies differs** a little from int8, at 1 bit too.

The [paper on RotQuant](ROTQUANT.md) tells the whole story, with all results and limits.

That all layers can share one code, and that attention can read it without unpacking, is from The 2KB Token ([arXiv 2612.40502](https://arxiv.org/abs/2612.40502)). The corrected length is the idea of RaBitQ ([arXiv 2405.12497](https://arxiv.org/abs/2405.12497)). The rest is our own work. An earlier project is similar: NVIDIA's KVTC ([arXiv 2511.01815](https://arxiv.org/abs/2511.01815)) also has one rotation over all layers, found without training, and bits where they count. RotQuant was written without its paper or code, though the AI that wrote it with us may have known of it from its training. KVTC unpacks the cache before the model uses it. RotQuant's kernels let the model read the packed cache directly while it writes ([src/rotquant.hpp](../src/rotquant.hpp), [serve/rotquant.py](../serve/rotquant.py)).

### The large models have small formats too

Mistral 5, Inkling, Muse-Glimmer, Ling 3.2 Air, Hy4 Flash and DeepSeek V4 Flash each lay out their cache in their own way, so they have their own kernels for it ([src/kernels_tq.hpp](../src/kernels_tq.hpp)) and fewer choices. For them the point is a longer context in the same VRAM, not speed.

| Model | Formats | Cache in VRAM |
|---|---|---|
| Ling 3.2 Air | 16-bit, tq4, tq3, tq2 | 64K: 504 MiB in 16-bit. 128K: 294 MiB in tq4 |
| Hy4 Flash | 16-bit, tq4, tq3, tq2 | 32K: 456 MiB in 16-bit. 64K: 300 MiB in tq4. 128K: 600 in tq4, 504 in tq3. 120K: 382 in tq2 |
| Mistral 5 Nano | int8, tq4, tq3, tq2 | tq4 holds twice the context of int8 in the same space |
| Inkling 2 Mini | int8, tq4, tq3, tq2, rq1, rq075, rq05 (the layers without a window) | 88K: about 1.6 GiB in int8, 0.8 in tq4. 262K: the whole model takes 13.2 GiB with tq4 and 12.1 with tq2 |
| Muse-Glimmer 1.5 | int8, tq4, tq3, tq2 (the layers without a window) | 128K: 0.42 GiB in tq4. 256K: 0.84 in tq4, 0.63 in tq3, 0.43 in tq2. 1M: 3.35 in tq4, 1.73 in tq2. With the drafter, 128K in int8 does not fit |
| Dory2.0-4B (also on the Iris Xe) | int8, tq4, tq3, tq2 | 64K at 4 loops: 2.1 GiB in int8, 1.0 in tq4, 0.76 in tq3, 0.53 in tq2 |
| DeepSeek V4 Flash | int8, tq4, tq3, tq2 | its cache is already compressed 4 to 128 times, so tq3 and tq2 save little more. With tq2 a context of 1M fits into VRAM ([results](../results-tq-large-models-a770m.txt)) |
| VibeThinker-3B (also on the Iris Xe) | int8, tq4 | 128K: 2.53 GiB in int8, 1.20 in tq4. With tq3 (0.91) and tq2 (0.63) it forgot too much in our test, so they need `--allow-tq2-all` |
| LFM3-VL and LFM3-Audio (also on the Iris Xe) | int8, tq4, tq3, tq2 | 125K, the most they can read: 1.51 GiB in int8, 0.71 in tq4, 0.55 in tq3, 0.38 in tq2. With tq2, LFM3-Audio found 57 of 80 numbers in four texts (int8: 37 of 40 in two) |

Hy4's layers with a window and its search keys stay in 16-bit. Recall and speeds: [results-tq-large-models](../results-tq-large-models-a770m.txt). `src/test_tq.cpp` compares the kernels of each format with the usual ones on made-up numbers.

### How much memory a token takes

The size of the cache is what decides how long a context fits, and it differs a lot between models. In KB (1,000 bytes) per token of context:

| Model | Layers that keep every token | 16-bit | int8 | tq4 | 1 GiB holds |
|---|---|---:|---:|---:|---|
| Qwen3-0.6B, Qwen3-1.7B | all 28 layers | 114.7 | 64.5 | - | 17K tokens in int8 |
| Bonsai 2.5 Loop4 | 17 of 68 | 69.6 | 35.9 | 18.0 | 39K tokens in int8/int4 |
| Swift 1.5, Bonsai-2-27B-Swift, Qwen3.8-27B ASCII-Condensed | 16 of 64 layers | 65.5 | 33.8 | 16.9 | 42K tokens in int8/int4 |
| SenseNova Loop 9B | 14 of 56 | 57.3 | 29.6 | 14.8 | 36K tokens in int8 |
| Dory2.0-4B, 2 loops | 9 (3 more per loop) | 36.9 | 20.7 | 9.8 | 52K tokens in int8, 110K in tq4 |
| VibeThinker-3B | all 36 | 36.9 | 20.7 | 9.8 | 52K tokens in int8, 110K in tq4 |
| Inkling 2 Mini, 3 passes | 4 of 24, two of them three times | 32.8 | 16.6 | 8.4 | 127K tokens in tq4 |
| SmolSwarm 9B | 8 of 32 | 32.8 | 16.9 | 8.4 | 64K tokens in int8 |
| Qwen2.5-Coder-1.5B | all 28 | 28.7 | 16.1 | - | 67K tokens in int8 |
| Qwen3.8 Coder, Qwen3.8 Flash Next, Swift Flash Next | 12 of 48 | 25.3 | 13.4 | 7.1 | 80K tokens in int8 |
| Qwen3-Coder-Next | 12 of 48 | 24.6 | 12.7 | 6.3 | 85K tokens in int8 |
| LFM3 2B (Audio, VL; Omni in int8 only) | 11 of 24 | 22.5 | 12.7 | 6.0 | 85K tokens in int8, 179K in tq4 |
| Qwen4-35B-A3B, Qwen4-Compact, Pack-of-Pups | 10 of 40 | 21.1 | 11.2 | 5.9 | 96K tokens in int8 |
| Qwen3.6-35B-A3B, REAP50, Qwen3.8-35B Distill | 10 of 40 | 20.5 | 10.6 | 5.3 | 102K tokens in int8 |
| Hy4 Flash | 12 of 42, compressed by design | 14.6 | - | 4.8 | 224K tokens in tq4 |
| Muse-Glimmer 1.5 | 13 of 52 | 13.3 | 6.8 | 3.4 | 313K tokens in tq4 |
| Mistral 5 Nano | 8 of 40 | 10.2 | 5.2 | 2.7 | 404K tokens in tq4 |
| Ling 3.2 Air | 7 of 42, compressed by design | 8.1 | - | 2.4 | 457K tokens in tq4 |
| DeepSeek V4 Flash | 41 of 43, thinned out 4 or 128 times | 6.9 | 3.5 | 1.8 | 609K tokens in tq4 |

- **For comparison:** Qwen3-4B, a usual model of its size, takes 147.5 KB per token in 16-bit.
- **Why the large models take so little:** in most of them only every fourth or fifth layer remembers all tokens. The others keep a running summary or a short window, which does not grow with the context.
- **More parameters do not mean more cache.** Qwen3-0.6B takes more per token than DeepSeek V4 Flash, by a factor of 17 in 16-bit.
- **What is counted:** keys, values, their scales and, where a model has one, its search index. A `-` means that our engine has no such format for the model. Not counted is what stays the same at any length (windows, running states, working memory: mostly 0.2 to 0.8 GiB), and the cache of a drafter.
- **Checked:** the numbers follow from the shapes in the model files and the engine's own formats. For most models they were compared with the memory that the engine reported at two context lengths. The small models use 4 to 7 KB more per token there, for tables that grow with the context.

## MTP drafting

MTP drafting uses the multi-token prediction layer in a GGUF file to propose tokens, then checks them with the main model. A draft is kept up to the first wrong token. Partly right drafts still help: if 2 of 3 drafts are right, the round produces 3 tokens.

Measured with an 8,192-token window, 400 greedy tokens and 3 drafts:

| Prompt type | Without drafting | With drafting | Gain | Rounds: all 3 right / 2 right / 1 right / none |
|---|---|---|---|---|
| Coding | 81.0 tok/s | 104.7 tok/s | +29% | 68 / 21 / 23 / 20 of 132 |
| Prose | 81.4 tok/s | 92.2 tok/s | +13% | 50 / 28 / 42 / 33 of 153 |

The output was token-for-token the same as without drafting.

- On the command line, drafting works with `--temp 0` only. The server drafts with any sampling settings: it keeps a draft only when it is the token that sampling picked, which leaves the odds of every token unchanged.
- The module must be built with the MTP file as a third argument. See [Build and run](#build-and-run).
- Options: `--mtp FILE` (a GGUF with the MTP layer) and `--draft N` (1 to 3 tokens per draft, default 3).

After a 125,865-token text in a 131,072-token window, 400 greedy tokens ([results-mtp-a770m.txt](../results-mtp-a770m.txt)):

| Setup | Coding | Prose |
|---|---|---|
| No drafting (two runs) | 41.3 and 43.3 tok/s | 43.2 and 43.1 tok/s |
| 1 draft, all cache in VRAM | 46.2 tok/s | 45.7 tok/s |
| 2 drafts, all cache in VRAM | 45.9 tok/s | 44.7 tok/s |
| 3 drafts, all cache in VRAM | 43.3 tok/s | 39.8 tok/s |
| 3 drafts, 98K of cache in VRAM | 32.8 tok/s | 31.5 tok/s |
| 3 drafts, 67K of cache in VRAM | 23.6 tok/s | 22.7 tok/s |
| 1 draft, 67K of cache in VRAM | 18.0 tok/s | 17.0 tok/s |

One draft with the whole cache in VRAM is the fastest here. The gain is smaller than at short context, because each checked token has to read the whole history. Moving cache to system RAM to make room for the MTP layer is much slower than giving up experts. Every setup wrote the same tokens as plain generation.

### Drafting from the conversation's own text

Replies often repeat what is already in the conversation: a file with a small change, a name, a table as JSON. When the last three or more tokens have occurred before, the server takes the tokens that followed them as guesses, and the model checks them in one pass. This needs no drafter model and no memory. Guesses that are often wrong are left out for a while, separately for short and long matches.

It also works beside a drafter: when the text itself has the better guesses, they replace the drafter's. On the A770M, greedy, the first 200 to 300 tokens of each reply (one run each, 50 W CPU limit):

| Speed without → with, tok/s | Its own drafter | File with docstrings | Comments listed | List as JSON | New code | Story |
|---|---|---|---|---|---|---|
| SmolSwarm-9B | none | 47 → 257 | 45 → 95 | 47 → 77 | 45 → 48 | 43 → 42 |
| Qwen4 | DFlash, 3 | 47 → 132 | 44 → 72 | 65 → 69 | 61 → 62 | 40 → 40 |
| Qwen4 Compact | MTP, 3 | 84 → 125 | 71 → 81 | 82 → 85 | 63 → 65 | 36 → 37 |
| Qwen3.6 | MTP, 1 | 104 → 145 | 98 → 109 | 90 → 91 | 95 → 93 | 82 → 80 |
| Bonsai Loop4 | DFlash2, 7 | 106 → 139 | 75 → 76 | 134 → 134 | 48 → 51 | 30 → 30 |
| Swift 1.5 | DFlash2, 7 | 72 → 85 | | | 41 → 41 | |
| SenseNova Loop | DFlash2, 7 | 124 → 161 | | 145 → 144 | 92 → 92 | |
| Inkling 2 Mini | DSpark, 7 | 94 → 110 | 74 → 82 | 83 → 83 | 67 → 64 | 32 → 32 |
| Qwen3.8 Coder | none | 16 → 32 | | 17 → 20 | | |

Measured with VibeThinker-3B on the Iris Xe, greedy. The text was the same with and without:

| Task, first 300 tokens | Without | With | Tokens a pass |
|---|---|---|---|
| Return a file with docstrings added | 14.7 tok/s | 61.8 | 4.7 |
| List the comments and messages in a file | 14.5 | 27.1 | 2.0 |
| A list as JSON | 14.6 | 23.1 | 1.7 |
| Rename a variable in a file (the model discussed it instead) | 14.8 | 16.0 | 1.1 |
| New code | 14.6 | 14.8 | 1.0 |
| Explanation | 14.4 | 14.8 | 1.0 |
| Story | 14.2 | 14.6 | 1.0 |

- **What it cannot do:** new text has little to repeat, so stories, explanations and fresh code gain nothing.
- **Same text?** The model picks every token itself. The replies were word for word the same, except one each with Loop4, Inkling and Qwen3.8 Coder, where a near-tie went the other way. Inkling does that between two runs without this drafting, too.
- **Hy4 Flash and Ling 3.2 Air** have no drafter of their own, so this is their only one. Checking 8 tokens takes them 1.7 and 1.5 times as long as one, if all experts are in RAM. On a PC where most experts come from a drive, expect no gain. These times come from a run with other experts' bytes in place of the missing ones. The checking itself was also tested with Ling's real experts: the same likeliest token at all 16 places.
- **Qwen3.8 Coder's figures are rough:** experts were still being read from the drive during the first runs. Mistral 5 Nano gained nothing measurable, for the same reason and because its own drafter was already right most of the time.
- `B4A_ECHO=0` turns it off.

### A drafter for any model (experimental)

A small ordinary model can write a few tokens ahead for a large one that has no drafter of its own. The large one checks them in one pass and picks every token itself, so the text stays its own. We use Qwen3-0.6B (0.4 GB file, about 1 GiB of video memory).

- **To turn it on:** tab **Experimental**, **Universal drafter**. Or `--draft-model "Qwen3-0.6B-Q5_K_M.gguf"` for a start file.
- **Any vocabulary:** Qwen3-Coder-Next has the same tokens as the small model. For others, such as Dory2.0, the guesses go over as text and are cut into tokens again.
- **How far it guesses:** until the chance that all its guesses are right falls below 60%, and at most 3 tokens. Both can be changed while the model runs, and 0 tokens turns it off.

On the A770M, greedy, four questions (code, C++, a story, an explanation):

| Model | Without | Drafter on the card | Drafter on the processor |
|---|---|---|---|
| Dory2.0-4B, 3 loops | 46.9 tok/s | **54.2** | 33.6 |
| Qwen3-Coder-Next, 12,000 of its 18,432 experts in RAM | 25.9 to 26.9 tok/s | 25.5 | 16.0 |

- **It pays for models that are wholly on the card.** With experts in RAM each guessed token needs its own experts from there, and nothing is gained.
- **On the processor it was slower for both.** A guess takes about 14 ms there, against 6 on the card. The setting **The universal drafter runs on** is there for computers with faster RAM: it leaves about 1 GiB more video memory to the model.
- **Same text?** All replies in this test were character for character the same with and without it. In an earlier Dory2.0 run, two of four longer replies went another way at a near-tie.
- **A bigger drafter guesses a little better, but not fast enough.** Share of Coder-Next's own tokens guessed right, and the speed of Dory2.0 (3 loops, 90 tokens a reply, 45.9 tok/s without a drafter):

| Drafter | Code | C++ | Explanation | Story | Dory2.0 with it |
|---|---|---|---|---|---|
| **Qwen3-0.6B** | 81% | 72% | 52% | 43% | **52.3 tok/s** |
| Qwen3-1.7B | 85% | 80% | 56% | 47% | 48.3 |
| Qwen2.5-Coder-1.5B | 83% | 85% | 50% | 41% | 45.4 |
| VibeThinker-3B | 84% | 77% | 61% | 38% | not measured |

### Leaving experts out (experimental)

Mixture-of-experts models that do not fit on the card keep some experts in system RAM, and each one used has to come over the bus. This setting leaves out a share of them, the least used first: the router then takes its next best choice. The model file is not changed.

- **To set it:** tab **Experimental**, **Prune experts in system RAM**, 0 to 100 percent. It works at once, also in the middle of a reply. 0 brings all experts back.
- **Autoprune** (Mistral 5, Ling, Hy4): a checkbox above the slider, or `--autoprune`. It leaves out just enough of the least used experts that all others fit into video memory and system RAM, so that hardly anything waits for the drive. The amount follows the free memory at each load, and the log names it. All other models keep every expert in memory anyway. With little free RAM it can leave out a lot, and it does not know when the answers begin to suffer.
- **Merging:** **Merge experts in system RAM** also leaves a share of them out, but the most similar expert of the same layer in video memory answers for each. It gets the other's chances to be chosen too, less by how unlike the two are. The weights are not mixed, as REAM does. Merging needs a reload, and so does any change to pruning while something is merged.
- **Order:** prune first and then merge a share of what is left, or the other way round.
- **The most used always stay:** at least the 25% most used of all the model's experts, or more if you choose so. So both together never take more than 75%.
- **By which use:** all sessions so far, or since the model was loaded. Use is only counted while nothing is left out. To fit the choice to one kind of work, do that work with all experts for a while, then prune by the use since loading.
- **By layer:** wherever experts are used least, the same share of every layer, or own amounts for single layers, such as `0-9=0/0, 12=50/25` (layers = prune/merge).
- **For scripts:** `POST /api/model` with `{"model": NAME, "options": {"prune": 40}}`. A script can watch the text and turn the share up or down as it goes. `draft_most` and `draft_sure` work the same way. The other names are `merge`, `thin_order` (`prune`, `merge`), `thin_by` (`all`, `recent`), `thin_spread` (`model`, `layer`), `thin_keep` and `thin_layers`; `models.json` takes them too.
- **Which models:** Qwen3.6, Qwen3-Coder-Next, Qwen3.8 Coder, Flash Next, Swift Flash Next, Qwen4, Pack-of-Pups. Pruning only, no merging: Mistral 5 Nano, Ling 3.2 Air, Hy4 Flash and Inkling 2 Mini. For Ling and Hy4 the log says how many percent leave out the experts that fit in neither VRAM nor RAM, so that hardly anything waits for the drive. Do not go far beyond that: Ling found 18 of 20 numbers in a long text with 14,288 of its 20,480 experts left out, and only 5 with 15,360 (`--prune 85`). Inkling takes at most 25%, counted from all its experts, because it uses them evenly, and never leaves out more than do not fit into VRAM. It is meant for a context of 1M: there 25% brings all other experts onto the card, and a pass while writing took 79 ms instead of 92 ([results](../results-tq-large-models-a770m.txt)).

Qwen3-Coder-Next on the A770M, with 12,277 of 18,432 experts in RAM. The questions are 20 short ones on facts and arithmetic; the programs are three small Python functions, which were run. This is a small test: a question more or less means nothing.

| Pruned | Questions right | Programs that work | Writing code |
|---|---|---|---|
| 0% | 18 of 20 | 3 of 3 | 24.6 tok/s |
| 15% | 18 | 3 | 25.9 |
| 25% | 18 | 3 | 27.3 |
| 35% | 17 | 3 | 30.3 |
| 50% | 17 | 2 | 35.7 |
| 75% | 12 | 2 | 46.5 |
| 90% | 5 | 0 | 53.3 |
| 100% | 7 | 1 | about 49, and some replies end in blanks |

So up to about a third cost next to nothing here, and more than half is only for text where mistakes do not matter. Other models will differ: test your own work.

**Which experts go matters more than how many.** A larger test of the same model, with 30 questions on facts, 12 programs and 30 sums:

| Setting | Experts left out | Facts | Programs | Sums |
|---|---|---|---|---|
| Whole model | 0 | 26 of 30 | 12 of 12 | 30 of 30 |
| Prune 50% | 5,838 | 16 | 12 | 29 |
| Merge 50% | 5,838 | 13 | 10 | 27 |
| **Prune 97%, first and last six layers whole** | 5,864 | 19 | 12 | 30 |
| Prune 75%, by the use since loading | 7,891 | 13 | 11 | 30 |
| Prune 75%, by all use | 8,757 | 15 | 8 | 16 |
| The same, before the model had done such work | 8,757 | 13 | 0 | 23 |

- **Keep the first and last layers whole.** In this model that is **Own amounts for some layers** `0-5=0/0, 42-47=0/0`.
- **Practice first.** Two minutes of the kind of work you want, with all experts, then prune by the use since loading.
- **Facts go first**, at every setting. Code and sums hold out much longer.

All numbers: [results-pruning-a770m.txt](../results-pruning-a770m.txt).

### Replies that go in circles

A model can fall into repeating the same thoughts until its context is full. The server watches for that. When at least 95% of the last 1,500 tokens of thinking are passages that already came three times before, it closes the thinking with a short note, once, so that the model still gives its answer. If the answer itself repeats that way for 4,000 tokens, or the thinking does it again, the reply ends, with `length` as the reason.

We replayed two agent prompts on the ordinary Qwen4, two seeds each. In three of the four replies the guard stepped in, and all three then finished within 5,600 tokens. Without the guard the same three were still thinking at 16,000. The fourth finished by itself, and the guard left it alone ([results-compact-loops](../results-compact-loops-a770m.txt)). We have not judged whether an answer after a closed thinking is as good as any other.

**More loops instead, where the model can loop.** Dory2.0 and the models with a Loop adapter get another chance first. When 500 tokens of thinking (or 4,000 of an answer) are repeats, the server loads the model again with one loop more, in the middle of the reply, and it goes on from where the first copy of the passage ended. That can happen until the model's highest count is reached; only then does the guard above step in. Once the model has finished its answer by itself, the number goes back to the chosen one. It stays up through the tool calls of a turn, and if the reply was stopped or cut off. The stream says so with a chunk that has `"loops": 3`, and the chat page shows it. The Model tab has a switch for it, `--no-raise-loops` turns it off for all, and `"raise_loops": false` for one model in `models.json`.

`--allow-repeats` turns the guard off, as does `"allow_repeats": true` for one model in `models.json`.

## Bonsai Loop4 and DFlash2

[Ternary-Bonsai-2.5-27B-Loop4](https://huggingface.co/AtomicChat/Ternary-Bonsai-2.5-27B-Loop4-GGUF) stores each weight as -1, 0 or +1. We keep them in 2 bits, which the Arc's matrix units take directly. DFlash2 is a 5-layer drafter that proposes a block of tokens at once from what it hears inside the main model.

- **The loop:** layers 32 to 35 are a second pass of 28 to 31. The drafter expects a model without a loop, so it listens four layers further on from there. Without that shift, the Python prompt took 142 rounds; with it, 129.
- **The vocabulary:** each of the drafter's tokens is matched to the Bonsai token with the same text. Bonsai checks every draft, so a wrong guess costs time but never a wrong word.
- **Prose gains nothing.** Drafts in a story are too often wrong. The engine notices, and stops drafting for a while.
- **Same text?** In five of seven prompts, word for word. In the other two, one word was a near-tie, and reading in another batch size flips it without any drafting.

Full context, through the server, after reading 114,046 tokens of text in a 131,072-token window:

| Cache | Reading | Recall | Code | Story |
|---|---|---|---|---|
| `int8/int4` (used by the start file) | 224 tok/s | 20 of 20 | 15.6 tok/s | 11.2 tok/s |
| `int8` | 208 tok/s | 20 of 20 | 13.2 tok/s | 7.6 tok/s |

`int8` is closer to the reference, but more of it lands in system RAM at this length. All figures: [results-loop4-a770m.txt](../results-loop4-a770m.txt). To build the module:

```
build_module.bat bonsai-2.5-27b-loop4
```

## Models

Each model has its own module, built for that file's quant, and its own start file (`start-<model>.bat`). The paths go in `local-paths.bat`; `local-paths.example.bat` shows the names. All of them are listed in `models.json`, so the server can swap between them ([Several models behind one address](#several-models-behind-one-address)).

**The exact files.** Each module is built for one file's layout and quant, so the same file is the surest way to start; others of the same architecture and quant types may work. Author / repository is as on Hugging Face (`author/repository`).

| Model | Name in local-paths.bat | Author / repository | File |
|---|---|---|---|
| Qwen3.6-35B-A3B coding REAP50 (half of its experts pruned, for programming only) | `QWEN36_REAP50` | anik-jha / Qwen3.6-35B-A3B-coding-reap50-GGUF | `qwen36-reap50-Q4_K_M-imat.gguf` |
| Qwen3-Coder-Next REAM (a quarter of its experts merged away; 34.5 GB, about 27 GB of free RAM) | `QWEN3_CODER_NEXT` | mradermacher / Qwen3-Coder-Next-REAM-GGUF | `Qwen3-Coder-Next-REAM.Q4_K_S.gguf` |
| Qwen3-Coder-Next REAP192 uncensored (192 of 512 experts per layer left; 16.9 GB, about 4 GB of free RAM; for programming only) | `QWEN3_CODER_REAP192` | ch2oma / qwen3-coder-next-reap192-uncensored | `gguf/qwen3-coder-next-reap192-uncensored-IQ4_XS.gguf` |
| Qwen3.6-35B-A3B | `QWEN36` | mudler / Qwen3.6-35B-A3B-APEX-GGUF | `Qwen3.6-35B-A3B-APEX-I-Mini.gguf` |
|  | `QWEN36_VISION` | mudler / Qwen3.6-35B-A3B-APEX-GGUF | `mmproj.gguf` |
|  | `QWEN36_MTP` (MTP layer, also used by the Distill) | MrFuzzihead / Qwen3.8-35B-A3B-Distill-APEX-GGUF | `mtp-Qwen3.8-35B-A3B-Distill-Q4_K_M.gguf` |
| Qwen3.8-35B-A3B Distill | `DISTILL38` | MrFuzzihead / Qwen3.8-35B-A3B-Distill-APEX-GGUF | `Qwen3.8-35B-A3B-Distill-APEX-Mini.gguf` |
|  | `DISTILL38_QUALITY` (the larger file, a model of its own in the list) | MrFuzzihead / Qwen3.8-35B-A3B-Distill-APEX-GGUF | `Qwen3.8-35B-A3B-Distill-APEX-I-Quality.gguf` |
|  | `DISTILL38_VISION` | MrFuzzihead / Qwen3.8-35B-A3B-Distill-APEX-GGUF | `mmproj-BF16.gguf` |
| Qwen4-35B-A3B | `QWEN4` | ISTA-DASLab / Qwen4-35B-A3B-GSQ-RCO-GGUF | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (and -00002-of-00002 beside it) |
|  | `QWEN4_DFLASH` | Strata's version, downloaded by Strata | `qwen4-35b-a3b-dflash2.q4_0-selq4.pack` |
|  | `QWEN4_VISION` | ISTA-DASLab / Qwen4-35B-A3B-GSQ-RCO-GGUF | `mmproj-Qwen4-35B-A3B-BF16.gguf` |
|  | `QWEN4_LOOP` | Strata's version, downloaded by Strata | `Qwen4-35B-A3B-Loop.safetensors` |
| Pack-of-Pups (ternary, derived from Qwen4-35B-A3B) | `PUPS` | DogukanUrker / Pack-of-Pups-PTQ1_S-GGUF | `pack-of-pups-PTQ1_S.gguf`; its MTP layer, Loop adapter and vision encoder are Qwen4's, from the rows above |
| Qwen4-35B-A3B Compact | `QWEN4_COMPACT` | Strata's version, downloaded by Strata | `Qwen4-35B-A3B-Compact.strata`, and beside it `Qwen4-35B-A3B-PLE-Q8_0.gguf`: its n-gram table. Its tokenizer, MTP layer and vision encoder come from the Qwen4 rows above |
| Ternary-Bonsai-2.5-27B Loop4 | `LOOP4` | AtomicChat / Ternary-Bonsai-2.5-27B-Loop4-GGUF | `Ternary-Bonsai-2.5-27B-Loop4-PTQ1_0.gguf` |
|  | `LOOP4_DFLASH` | troed / Qwen3.8-27B-ASCII-Condensed | `Qwen3.8-27B-ASCII-Condensed-DFlash2-Q2_K_S-MIX.gguf` |
|  | `LOOP4_VISION` | prism-ml / Ternary-Bonsai-2.5-27B-GGUF | `Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf` |
| Ternary-Bonsai-2-27B swift_unc | `SWIFT_UNC` | hotdogs / Ternary-Bonsai-2-27B-Uncensored-Heretic-swift_unc | `Ternary-Bonsai-2-27B-Uncensored-Heretic-swift_unc-PQ2_0.gguf` |
|  | `SWIFT_UNC_VISION` | hotdogs / Ternary-Bonsai-2-27B-Uncensored-Heretic-swift_unc | `Ternary-Bonsai-2-27B-mmproj-BF16.gguf` |
| Qwen3.8-27B ASCII-Condensed | `CONDENSED` | troed / Qwen3.8-27B-ASCII-Condensed | `Qwen3.8-27B-ASCII-Condensed-IQ4_XS-3.84bpw.gguf` |
| Swift-1.5-27B | `SWIFT15` | ukisai / Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF | `Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf` |
| SmolSwarm-9B | `SMOLSWARM` | mradermacher / SmolSwarm-9B-i1-GGUF | `SmolSwarm-9B.i1-Q4_K_M.gguf` |
| SenseNova-Loop-9B | `SENSENOVA` | satellitedown / SenseNova-Loop-9B-abliterated-GGUF | `SenseNova-Loop-9B-abliterated-Q4_K_M.gguf` |
|  | `SENSENOVA_DFLASH` | satellitedown / SenseNova-Loop-9B-abliterated-GGUF | `SenseNova-Loop-9B-abliterated-drafter-2-Q4_K_M.gguf` |
| Qwen3.8 Coder (Flash Next, half of its experts pruned) | `QWEN38_CODER` | ISTA-DASLab / Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF | `Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf` (and -00002-of-00002 beside it: the n-gram table) |
| Qwen3.8 Flash Next | `QWEN38_FLASH` | ISTA-DASLab / Qwen3.8-Flash-Next-GSQ-RCO-GGUF | `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` (and -00002-of-00002 beside it: the n-gram table) |
| Swift Flash Next | `SWIFT_FLASH` | Strata's version, downloaded by Strata | `Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` (and -00002-of-00002 beside it) |
|  | `FLASH_MTP` (drafter for both) | made by `tools/pack_flash_mtp.py` | `Qwen3.8-Flash-Next-MTP-IQ4.gguf` |
| Mistral 5 Nano Concise | `MISTRAL5` | detectivevoke / Mistral-5-Nano-Concise-GGUF | `Mistral-5-Nano-Concise-v2-Q4_K_M-00001-of-00002.gguf` (and -00002-of-00002 beside it); its MTP layer is inside |
| DeepSeek V4 Flash (144 experts per layer) | `DEEPSEEK4` | WaveCut / DeepSeek-V4-Flash-0731-REAM144-163B-DS4-GGUF | `ream144.gguf` |
| Hy4 Flash (512 experts per layer) | `HY4` | Strata's version, downloaded by Strata | `Hy4-Flash-SQ-96.strata`, and beside it `Hy4-Flash-Engram-Q8.strata`: its n-gram memory |
|  | `HY4_VISION` | Strata's version, downloaded by Strata | `Hy4-Flash-Vision.strata` |
| Ling 3.2 Air (512 experts per layer) | `LING` | Strata's version, downloaded by Strata | `Ling-3.2-Air-SQ-96.strata` |
|  | `LING_VISION` | Strata's version, downloaded by Strata | `Ling-3.2-Air-Vision.strata` |
| Nemotron-Labs-Dory2.0-4B (runs on the Iris Xe) | `DORY2` | Xylolabs / NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF | `NVIDIA-Nemotron-Labs-Dory2.0-4B-Q5_K_M.gguf` |
| Nemotron-Labs-Dory2.0-4B abliterated (without refusals; runs on the Iris Xe) | `DORY2_ABLITERATED` | javiermtinez / NVIDIA-Nemotron-Labs-Dory2.0-4B-abliterated-GGUF | `NVIDIA-Nemotron-Labs-Dory2.0-4B-abliterated-Q6_K.gguf` |
| VibeThinker-3B (runs on the Iris Xe) | `VIBETHINKER` | mradermacher / VibeThinker-3B-i1-GGUF | `VibeThinker-3B.i1-Q5_K_M.gguf` |
| Qwen3-0.6B (runs on the Iris Xe; also drafts for others) | `QWEN3_SMALL` | unsloth / Qwen3-0.6B-GGUF | `Qwen3-0.6B-Q5_K_M.gguf` |
| Qwen3-1.7B (the same, larger) | `QWEN3_17B` | unsloth / Qwen3-1.7B-GGUF | `Qwen3-1.7B-Q5_K_M.gguf` |
| Qwen2.5-Coder-1.5B (the same, for code) | `QWEN25_CODER_15B` | unsloth / Qwen2.5-Coder-1.5B-Instruct-GGUF | `Qwen2.5-Coder-1.5B-Instruct-Q5_K_M.gguf` |
| Muse-Glimmer-1.5-30B | `MUSE` | Xylolabs / Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF | `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` |
|  | `MUSE_DFLASH` | Xylolabs / Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF | `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` |
|  | `MUSE_VISION` | Xylolabs / Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF | `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` |
| Inkling-2-Mini | `INKLING` | ISTA-DASLab / Inkling-2-Mini-GSQ-RCO-GGUF | `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` |
|  | `INKLING_DSPARK` | ISTA-DASLab / Inkling-2-Mini-GSQ-RCO-GGUF | `dspark-Inkling-2-Mini-Q8_0.gguf` |
|  | `INKLING_TEMPLATE` | strata-engine / Inkling-2-Mini-Strata | `chat_template.jinja` |
|  | `INKLING_VISION` | ISTA-DASLab / Inkling-2-Mini-GSQ-RCO-GGUF | `mmproj-Inkling-2-Mini-BF16.gguf` |
| LFM3-Omni-2B (hearing, speaking) | `OMNI` | abliter8-ai / lfm3-2b-omni-abliter8-gguf | `LFM3-Omni-2B-Abliter8-Q6_K.gguf` |
|  | `OMNI_VISION` | abliter8-ai / lfm3-2b-omni-abliter8-gguf | `mmproj-LFM3-Omni-2B-Abliter8-BF16.gguf` |
| LFM3-Audio-2B (answers recordings) | `LFM_AUDIO` | LiquidAI / LFM3-Audio-2B-GGUF | `LFM3-Audio-2B-Q4_K_M.gguf` |
|  | `LFM_AUDIO_ENCODER` | LiquidAI / LFM3-Audio-2B-GGUF | `mmproj-LFM3-Audio-2B-F16.gguf` |
| LFM3-VL-2B (answers pictures) | `LFM_VL` | lmstudio-community / LFM3-VL-2B-GGUF | `LFM3-VL-2B-Q6_K.gguf` |
|  | `LFM_VL_VISION` | lmstudio-community / LFM3-VL-2B-GGUF | `mmproj-LFM3-VL-2B-BF16.gguf` |

The LFM3 models run on the graphics card or on the graphics unit inside the processor, whichever has room. `--device arc` or `--device xe` decides it, and so does **Runs on** in the Model tab.

Writing speed after a short prompt, greedy, alone and with the drafter. Long context: the most text read through the server, the reading speed, and how many of 20 hidden numbers the model found afterwards.

| Model (quant) | Drafter | Code | Prose | Long context | Recall |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B coding REAP50 (Q4_K_M) | the MTP layer of Qwen3.6, 2 drafts | 87.3 → 121.0 tok/s | 87.1 → 111.6 | 125K at 609 tok/s | 20 of 20 ([results-reap50](../results-reap50-a770m.txt): as good as the whole model at code, but 7 of 30 facts) |
| Qwen3-Coder-Next REAM (Q4_K_S) | none | 25.3 tok/s (11.7 without expert trading) | 30.8 | 123K at 327 tok/s | 20 of 20 ([results-qwen3-coder-next](../results-qwen3-coder-next-a770m.txt)) |
| Qwen3-Coder-Next REAP192 (IQ4_XS) | none | 49.8 tok/s | 61.3 | 97K at 613 tok/s | 20 of 20 ([results-qwen3-coder-next](../results-qwen3-coder-next-a770m.txt)) |
| Qwen3.6-35B-A3B (APEX-I-Mini) | MTP layer, 1 draft | 80.9 → 102.8 tok/s | 79.5 → 97.6 | 126K at 576 tok/s | 24 of 24 (another test, [results-recall](../results-recall-a770m.txt)) |
| Qwen3.8-35B-A3B Distill (Mini) | the MTP layer of Qwen3.6, 2 drafts | 82.8 → 118.4 | 82.6 → 100.7 | 7.5K at 1,530 tok/s (longer not tested) | not tested |
| Qwen3.8-35B-A3B Distill (I-Quality, 22.8 GB) | the MTP layer of Qwen3.6, 2 drafts | 52.7 → 60.8 | 52.8 → 57.2 | 104K at 509 tok/s | 20 of 20 (writes 37 tok/s there; [results-distill](../results-distill-a770m.txt)) |
| Qwen4-35B-A3B (GSQ-RCO IQ3_XXS) | its own MTP layer, 3 drafts | 43.5 → 76.3-78.6 | 45.5 → 70.6-71.4 | 114K at 566 tok/s | 20 of 20 |
| Pack-of-Pups (PTQ1_S) | the MTP layer of Qwen4, 3 drafts | 39.2 → 75.8 | 39.9 → 61.1 (story) | 114K at 592 tok/s | 20 of 20 |
| Qwen4-35B-A3B Compact (Strata) | the MTP layer of Qwen4, 3 drafts | 40.5 → 63.7 | 41.8 → 35.9 (story) | 113K at 652 tok/s | 20 of 20 |
| Inkling-2-Mini (IQ3_S) | DSpark (Q8_0), 7 drafts | 32.0 → 70.6 | 32.1 → 41.0 | 88K at 495 tok/s | 20 of 20 |
| Ternary-Bonsai-2.5-27B-Loop4 (PTQ1_0) | DFlash2 of ASCII-Condensed | 29.9 → 44.3 | 29.9 → 29.7 (story) | 114K at 224 tok/s | 20 of 20 |
| Ternary-Bonsai-2-27B swift_unc | DFlash2 of ASCII-Condensed, 3 drafts | 31.1 → 41.3 | 31.1 → 35.1 | 114K at 239 tok/s | 20 of 20 |
| Qwen3.8-27B-ASCII-Condensed | its DFlash2 | 15.3 → 37.5 | 15.3 → 29.7 | 58K at 260 tok/s | 20 of 20 |
| Swift-1.5-27B | DFlash2 of ASCII-Condensed | 15.0 → 33.5 | 15.0 → 33.0 | 58K at 238 tok/s | 20 of 20 |
| SmolSwarm-9B | none | 48 | 48 | 114K at 732 tok/s | 20 of 20 |
| SenseNova-Loop-9B (Q4_K_M) | its DFlash drafter, 7 drafts | 28.8 → 65.6 | 28.8 → 59.8 (story) | 120K at 412 tok/s | 20 of 20 |
| Qwen3.8 Coder (GSQ-RCO IQ1_M) | none | 16-19 | 16-19 (story) | 35K at 192 tok/s | 20 of 20 ([results-coder](../results-coder-a770m.txt)) |
| Qwen3.8 Coder, experimental | the MTP layer of Flash Next, 3 drafts | 16.3 → 19.7 | 17 → 15 (story) | 18K at 426 tok/s | 20 of 20 |
| Qwen3.8 Flash Next (GSQ-RCO IQ3_S) | its MTP layer, 3 drafts | 5.3-8.6 → 21-23 | 6.2-6.8 → 19-20 (story) | 18K at 203 tok/s | 20 of 20 ([results-flash-next](../results-flash-next-a770m.txt)) |
| Swift Flash Next (GSQ-RCO IQ3_S) | the MTP layer of Flash Next, 3 drafts | 10.2 → 20-25 | 8.9 → 18-19 (story) | 18K at 199 tok/s | 20 of 20 |
| Muse-Glimmer-1.5-30B (GSQ-RCO IQ3_XXS) | its DFlash2, up to 15 drafts | 14.9 → 45.8 | 14.9 → 19.4 (story) | 111K at 182 tok/s in tq4 | 20 of 20 ([results-muse](../results-muse-a770m.txt)) |
| Mistral 5 Nano Concise (Q4_K_M) | its own MTP layer, 3 drafts | 7-8 → 30-35 | 7-8 → 18-24 | 46K at 397 tok/s | 18 of 20 |
| DeepSeek V4 Flash (REAM144) | none (drafts from the conversation's own text) | 7.8-7.9 | 10.9-14.0 (story) | 13K at 118 tok/s in tq4 | 20 of 20 ([results-deepseek](../results-deepseek-a770m.txt)) |
| Ling 3.2 Air (Strata, 96 GB pack) | none | 13 with all experts in RAM (estimated by a replay); 0.1 here, with 64 GB and a slow drive | not tested | not tested | not tested |
| Hy4 Flash (Strata, 96 GB pack) | none | 5.3 with all experts in RAM (estimated by a replay); below 0.1 here | not tested | not tested | not tested |

For each model, the start file sets the context so that the whole cache stays in VRAM.

**Mistral 5 Nano** (53 GB) needs about 48 GB of free system RAM to run well, so close other large programs first. With less it still runs: the experts used least then stay on the drive and are read each time they are needed. The console says how many, and what share to leave out with [pruning](#leaving-experts-out-experimental) to read nothing from the drive. Measured 4 GB short, with the model on a slow USB drive: code 10 to 13 tok/s with 1,342 experts on the drive, 13.3 with 11% left out. Leaving out 2% (about 0.8 GB) cost nothing in 72 questions, 11% cost two facts, and 25% nearly half of the facts. The most used experts stay in VRAM, about 1,800 places there take turns, and the rest waits in RAM: in memory the card can read, in ordinary memory, and as pages of the model file that Windows must keep. Nothing is read from the drive while it writes ([results-mistral](../results-mistral-a770m.txt)). The server is ready before all experts are loaded. On a slow drive that matters: at 66 MB/s it was ready after 2.3 minutes, but the rest took another 12.5, and a question asked in that time waits for the experts it needs. The experts that are not in video memory are computed by the processor, and the most used move to the card between passes; `B4A_CPU_EXPERTS=0` copies every one to the card instead, as before, at about a third to half of the speed. Part of the experts is held in pinned memory, up to 25 GB. That can enlarge Windows' page file, so have about 20 GB free on its drive: with less, fewer are pinned (the console says how much more space would do), and 6 GB of the drive are left alone.

**Qwen3.8 Coder** has 23 GiB of experts, of which about 9 fit on the card. They change places as the text goes: those used most of late move into VRAM after each token, which took a story from 7.8 to 19 tok/s ([results-coder](../results-coder-a770m.txt)). It needs about 30 GB of free system RAM. From a slow drive it loads for several minutes; the server gives a model 10 minutes, and `--load-timeout MINUTES` or `load_timeout` in `models.json` changes that.

**Coder with a drafter (experimental):** `start-qwen3.8-coder-mtp.bat`, or `qwen3.8-coder-mtp` in the list. Coder is Flash Next with half of its experts pruned, so Flash Next's MTP layer (`FLASH_MTP`, 512 experts beside Coder's 256) can draft for it, although it was not made for it. With 3 drafts, about 2.5 were right per round on code and 1.2 on a story. New code came 21% faster and a refactoring 12%, but prose 8 to 12% slower: the layer also takes VRAM from Coder's own experts. So use it for code. With `--draft 1` prose was faster than with 3 drafts, and code slower. Coder checks every draft, but it computes several tokens at once with slightly different rounding, so an answer can be worded differently than without drafts.

**Qwen3.8 Flash Next** and its fine-tune **Swift** have 47 GiB of experts, more than the card and the RAM it can read hold together. How that works: [47 GiB of experts on a 16 GB card](#-47-gib-of-experts-on-a-16-gb-card-at-up-to-27-toks). Have about 50 GB of RAM free: they use nearly all of it. The drafter is the MTP layer of the original checkpoint, which the GGUF files leave out; `tools/pack_flash_mtp.py` makes a 1.5 GB file of it (`FLASH_MTP`).

**DeepSeek V4 Flash** runs from a pruned version with 144 instead of 256 experts per layer, merged by their use (REAM). With a tq4 cache, 192 experts stay in VRAM and 768 places there take turns, the other 6,000 wait in RAM, so close other large programs first. The processor computes most of those that are not on the card. Its cache is compressed by the model itself, so 131,072 tokens fit in VRAM. A slow drive makes the start long: from USB at 60 MB/s it was ready after 2.5 minutes and had every expert in RAM after 11 ([results-deepseek](../results-deepseek-a770m.txt)). This strongly compressed file is an experiment more than a daily model: its perplexity on plain text is more than twice that of the Qwen 35B models here (11.2 against 4.7 and 5.0), and it easily repeats itself. In a long planning test it thought past 8,000 tokens in two of three replies and went in circles in the third, where the guard brought it back ([results-planning](../results-planning-a770m.txt)). The engine follows ds4, see [Credits](#credits).

**Hy4 Flash** (90 GB, plus 68 GB of n-gram memory that stays on the drive) and **Ling 3.2 Air** (87 GB) are Strata's packs for PCs with 128 GB of system RAM, and that is what they are meant for here, too: every expert then waits in RAM, and the card and the CPU share the work. They also run on 64 GB, but then more than half of the experts are only on the drive and nearly every token waits for it, so there they are for trying out, not for daily use. On this PC, with 64 GB and a USB drive that reads 66 MB/s, Ling wrote 0.1 tok/s. With all experts in RAM it would be about 13 tok/s, and Hy4 about 5: that is a replay of a recorded chat, not a run on such a PC ([results-hy4-ling](../results-hy4-ling-a770m.txt)). Both read images. Their files need Python 3.14 or newer for the server and the build.

**Qwen4** brings three things no other model here has: hyper-connections (four streams instead of one, mixed at every layer), sparse attention that picks the best 2,048 blocks of four positions for each token past 4K, and an n-gram memory: a 21 GB table that stays on disk and is read 64 rows at a time as tokens arrive (0.14 ms per token). Against llama.cpp's CPU build, KL is 0.025 to 0.056 and the perplexity matches (3.39 against 3.37 over 4,096 tokens). It falls short of the 60 tok/s DESIGN.md set as the goal: a pass of one token launches many small kernels. Details: [results-qwen4-a770m.txt](../results-qwen4-a770m.txt).

**Qwen4 has two drafters.** `start-qwen4-mtp.bat` drafts with the MTP layer inside the model file (`blk.40`: give `--mtp` the model file itself). `start-qwen4.bat` uses the DFlash2 pack. 400 tokens after a short prompt, greedy, same text in every row, all from one session; two numbers are two runs ([results-qwen4](../results-qwen4-a770m.txt)):

| Qwen4 | Code | Prose | Rounds with 0, 1, 2, 3 … guesses right (code) | Drafting + checking per round (code) |
|---|---|---|---|---|
| no drafter | 43.5 tok/s | 45.5 | | |
| MTP, 1 draft | 68.2 | 67.8 | 19/190 | 2.6 + 24.1 ms |
| MTP, 3 drafts | **76.3, 78.6** | **70.6, 71.4** | 12/13/17/78 | 7.9 + 32.5 ms |
| MTP, 7 drafts | 74.2, 77.7 | 61.8, 61.8 | 12/13/14/5/5/4/6/26 | 18.0 + 40.7 ms |
| DFlash2, 3 drafts | 58.1 | 47.2 | 32/27/25/36 | 4.7 + 32.5 ms |

An earlier session measured less on prose (58.1 tok/s with 3 drafts, with the same guesses right), while the machine was busier; the figures above were taken one at a time on an idle machine.

After a long prompt, through the server, 3 drafts:

| Qwen4 | Reading | Recall | Code at depth | Prose at depth |
|---|---|---|---|---|
| MTP, 8.6K tokens | 858 tok/s | 20 of 20 | 66.5 tok/s | 35.1 |
| MTP, 114K tokens | 566 tok/s | 20 of 20 | 55.6 | 30.5 |
| DFlash2, 7.9K tokens | 984 tok/s | 20 of 20 | 48.3 | 36.0 |
| DFlash2, 114K tokens | 634 tok/s | 20 of 20 | 42.9 | 31.2 |

The quirks:
- **1, 3 or 7 drafts only**, with either drafter. Qwen4's passes are built for 1, 2, 4 and 8 tokens, so a draft of 2 (a pass of 3) ran as a pass of 8: slower (58.1 tok/s on code, 43.4 on prose, in the earlier session) and, worse, different text. It is now refused with a message.
- **7 drafts are no faster than 3**, and slower on prose (61.8 against about 71). On code a round of 7 accepts more (4.7 tokens against 3.3), but it costs 58.7 ms against 40.4: each guess is a pass of the MTP layer and the 248K-token head (2.6 ms), and a check of 8 tokens reads more experts than one of 4. Per accepted token: 12.5 ms against 12.1.
- **A smaller head for the guesses does not help.** Strata drafts over a list of 106,299 tokens (`draft_vocab.bin`). With it (`B4A_DRAFT_VOCAB=<file>`, off by default) a guess takes 1.98 ms instead of 2.64, but guesses outside the list are lost: 78.0 tok/s on code and 70.9 on prose with 3 drafts, the same as without.
- **MTP reads prompts about 12% slower** than DFlash2 (566 against 634 tok/s at 114K): it needs the last layer's full output, and it fills its own layer's cache while reading.
- **On prose at depth the two are level**; MTP's lead is on code and short prompts.
- MTP adds 0.2 GiB of VRAM over DFlash2 at 131K (13.87 against 13.67 GiB).

**Qwen4's Loop adapter.** `start-qwen4-loop.bat` (or `--loop <Qwen4-35B-A3B-Loop.safetensors>`, models.json `"loop"`) runs layers 12-27 a second time on each token, from their input, with a small mixer between the passes and LoRAs on that second pass and on layers 28-39. The math follows Strata's dual-coda loop (`B4A_LOOP_PASSES=3` gives three passes, `B4A_LOOP_CODA=compact` the other coda). Each extra pass has its own caches for those layers, so drafts are checked and rolled back as usual: with either drafter the text is the same as without one. 400 tokens after a short prompt, greedy:

| Qwen4 with the Loop | Code | Prose | Rounds with 0, 1, 2, 3 … guesses right (code) |
|---|---|---|---|
| no drafter | 28.0 tok/s | 27.4 | |
| MTP, 1 draft | 41.3 | 40.0 | 24/188 |
| MTP, 3 drafts | **48.0** | **44.9** | 19/16/13/78 |
| MTP, 7 drafts | 41.8 | 36.5 | 18/17/12/7/9/6/7/20 |
| DFlash2, 3 drafts | 32.0 | 28.8 | 44/23/17/35 |

Through the server at 131K, MTP with 3 drafts: 10K tokens read at 508 tok/s, recall 20 of 20, code at depth 39.1 tok/s, prose 22.5; 125K tokens read at 340 tok/s, recall 20 of 20, code 31.6, prose 17.3. That is about 0.6 times the speed without the Loop, all the way. VRAM 13.41 GiB; the adapter (185 MiB) and the second pass's caches leave room for fewer experts (1,159 in RAM instead of 218). What it does for the quality of answers is not measured here.

**Pack-of-Pups** (`start-pack-of-pups.bat`) is a ternary model derived from Qwen4-35B-A3B: three-valued expert weights, with one of four multipliers for every group of 4. Its experts take 8.9 GiB, so all of them fit on the card beside 131K of context and a drafter, where Qwen4's IQ3_XXS keeps about 200 in system RAM. Its n-gram table is in the model file and is 4.5 GB instead of 21. The file has no MTP layer and no vision encoder, but Qwen4's work on it, and so do the DFlash2 pack and the Loop adapter:

| Pack-of-Pups | Code | Reading 8.6K tokens | Recall |
|---|---|---|---|
| alone | 39.2 tok/s | not run | not run |
| Qwen4's MTP layer, 3 drafts | **75.8** | 880 tok/s | 20 of 20 |
| Qwen4's DFlash2 pack, 3 drafts | 52.3 | not run | not run |
| MTP, 3 drafts, with the Loop (`pack-of-pups-loop` in models.json, or `--loop`) | 55.9 | 574 tok/s | 20 of 20 |

Use its recommended sampling (temperature 1, top_p 0.95, top_k 20), which the server does by default: always taking the likeliest token, it fell into a loop on one plain text. No reference engine was run for it; the kernels were checked against the exact weights instead ([results-pups](../results-pups-a770m.txt)).

**Qwen4 Compact** (`start-qwen4-compact.bat`) is Strata's smallest pack of the same Qwen4-35B-A3B: 11.5 GB, with experts in four formats from 1.8 to 4.2 bits a weight. Here too the experts fit on the card. The pack has no tokenizer, MTP layer or vision encoder in the file; all three come from the ordinary Qwen4 files. Side by side, both with Qwen4's MTP layer and 3 drafts, through the server at 131K:

| | Qwen4 Compact | Pack-of-Pups | Qwen4 (IQ3_XXS) |
|---|---|---|---|
| Perplexity on notes / code / documentation (lower is better) | **25.6 / 4.8 / 11.2** | 31.4 / 5.0 / 14.3 | 24.1 / 4.1 / 10.5 |
| 60 questions and 12 small programs | 69 of 72 | 69 of 72 | not run |
| Writing code / story / explanation | 63.7 / 35.9 / 49.0 tok/s | 62.2 / 34.8 / 42.3 | not run here |
| Reading 8.3K tokens | 1,246 tok/s | 992 tok/s | not run here |
| Recall | 20 of 20 | 20 of 20 | not run here |

**Compact can get stuck while it thinks.** In a day of agent work, 3 of its 63 replies were confirmed to repeat themselves without end, one of them for 80,000 tokens. The ordinary Qwen4 (IQ3_XXS) had no endless reply in 58, though on other tasks. Compact is also reported to loop in Strata on an RTX 3060, so the pack is suspected, but replays of two of the prompts did not settle it: the ordinary Qwen4 also went in circles on them. For agents and long thinking, the ordinary Qwen4 has worked better in practice ([results-compact-loops](../results-compact-loops-a770m.txt)). In a test of long planning with tools it did not go in circles in 14 replies, nor did Muse-Glimmer in 18 ([results-planning](../results-planning-a770m.txt)).

On the short tests above, Compact did better than Pack-of-Pups: it stays closer to the ordinary Qwen4 on every text tried and is a little faster. Pack-of-Pups keeps one advantage, its n-gram table of 4.5 GB instead of 21 ([results-compact](../results-compact-a770m.txt)).

**Muse-Glimmer-1.5-30B** (`start-muse-glimmer.bat`) is the default model. It wrote a [playable Doom-style game](../examples/doom/README.md) from a single one-line request, with every level, monster and sound made in code. It is a dense model with 131,072 tokens of context in a tq4 cache. The cache is always in VRAM; if the rest does not fit, some layers wait in system RAM (see [the top of this page](#-new-more-of-the-model-on-the-card-and-models-that-do-not-quite-fit)). Its drafter guesses up to 15 tokens at once. Always guessing 15 is no faster than 7 on code and slower on prose, so the engine picks 0, 3, 7 or 15 each time, from the drafter's own confidence and from how often it was right so far. It sees pictures with its own encoder (`MUSE_VISION`), about 0.9 s for one of 560 x 504 pixels; the encoder's weights take about 4 GB of system RAM. The server turns its chat format into OpenAI messages and tool calls. Details: [results-muse](../results-muse-a770m.txt).

**Inkling-2-Mini** writes in its own chat format, which the server turns into OpenAI messages and tool calls; its DSpark drafter guesses up to seven tokens. It sees pictures with its own encoder (`INKLING_VISION`), about 0.15 s for a small one and 0.4 s for one of 1,200 x 1,000 pixels. The encoder loads first and takes 0.12 GiB of video memory. The suggested context is 131,072 tokens with a tq4 cache. Details: [results-inkling-a770m.txt](../results-inkling-a770m.txt).

**Inkling with less video memory.** Its 3,072 experts take 8.9 GiB. Those that do not fit on the card wait in system RAM, and after every token the ones used most of late change places with the ones used least. The text stays exactly the same. This was measured on the 16 GB card with `--vram-gib`, not on a smaller card:

| Video memory used | Context | Experts in RAM | Code | Story | Reading 11,758 tokens |
|---|---|---|---|---|---|
| 11.5 GiB (all of it) | 32,768 | none | 62.1 tok/s | 34.5 tok/s | 760 tok/s |
| 10.2 GiB, as on a 12 GB card | 65,536 | 660 | 55.3 tok/s | 32.2 tok/s | 631 tok/s |
| 6.2 GiB, as on an 8 GB card | 32,768 | 1,890 | 32.0 tok/s | 24.3 tok/s | 463 tok/s |

At the 8 GB setting it found 20 of 20 hidden numbers in 26,181 tokens. Nothing has to be set for a smaller card except a shorter context: `start-inkling.bat -c 32768`. The computer needs about 14 GB of free RAM for this, or a little less if the experts stay in fixed places. The engine still runs only on Arc A-series cards with the large chip; Battlemage cards need kernels and tests of their own.

The drafters of other models work through the vocabulary matching described above. The Qwen3.8 Distill has no MTP layer of its own and uses Qwen3.6's.

### LFM3: seeing, hearing and speaking in 2 GB

LFM3 Omni, Audio and VL run in this engine on the card or on the Iris Xe, with their picture encoder, sound encoder and speech output. Their kernels need no XMX. Build them with `build_module.bat lfm3-2b`, `build_module.bat lfm3-audio-2b` and `build_vision.bat`; Omni and VL share a module.

- **Speed:** VL writes at 121-133 tok/s on the A770M. Omni wrote at 71 there and at 21.5 on the Xe, before the kernels were made faster. Five minutes of speech are written down in 28 s on the Xe.
- **Accuracy:** the language model picks the same top token as llama.cpp 97.5 to 97.75% of the time (mean KL 0.001). Pictures are within 0.4% and sound within 0.03% of llama.cpp with 32-bit weights.
- **Memory:** 2.8 GiB for Omni with 8,192 tokens of context.
- **What to expect of a 2B model:** it sometimes repeats a request instead of doing it, and it misses details.

Details: [results-lfm3](../results-lfm3.txt).

### VibeThinker-3B on the graphics unit inside the processor

The first model that needs no graphics card at all. It runs on the Iris Xe of the i7-12700H, with its own kernels ([kernels_xe.hpp](../src/kernels_xe.hpp)), because that unit has no XMX. It takes about 3 GB of system RAM and no video memory. So it can stay loaded beside a large model: in `models.json` it has `"igpu": true` (the same as `"device": "xe"`), and the server then never swaps one for the other. Requests still take turns. Tried with Qwen3.6 on the card: both stayed loaded, and wrote at 16 and 101 tok/s.

| On the Iris Xe, Q5_K_M | balrog4arc | llama.cpp (Vulkan, b13368) |
|---|---|---|
| Writing after a short prompt | 14-16 tok/s | 13.9 |
| Reading 1,300 tokens (llama.cpp: 512) | 364 tok/s | 216 |
| Reading 14,800 tokens | 203 tok/s | 109 |
| Writing after 14,800 tokens | 12.5 tok/s | 10.0 |
| Hidden numbers found in them, of 20 | 12 | 12 |

- **What it is good for:** maths and code. It thinks before it answers. Its tool calls are not usable (it does not follow the format of its own template, and an exact calculation gives the same), and it cannot continue plain text without a chat template; llama.cpp gives the same kind of nonsense there.
- **Accuracy:** the inputs of each matrix are rounded to 8 bits, with a scale for every 32 numbers. This model is sensitive to that. Against a calculation without 8-bit inputs, the mean KL divergence is 0.044 here, 0.022 in llama.cpp on the Xe and 0.176 in llama.cpp on the CPU, which has a scale for every 256.
- **The first start takes a few seconds longer.** Intel's offline compiler no longer builds for this chip, so the graphics driver compiles the kernels when they first run.
- **Other chips:** only this one was tested. Files of the same kind (Qwen2 architecture, Q5_K and Q6_K matrices, 128 numbers per attention head) can be tried with `build_module.bat <name> "model.gguf"`.

**On the Arc A770M** it writes at 69-70 tok/s (`--device arc`), and takes 3 GiB of video memory there.

`start-vibethinker-3b.bat` starts it on port 8485, so that it can run next to a server for a large model on 8484.

### Small models on the processor

VibeThinker-3B, Qwen3-0.6B, Qwen3-1.7B and Qwen2.5-Coder-1.5B also run on the processor alone, with no graphics unit at all: **Runs on**, **Processor**, or `--device cpu`. Both the card and the Iris Xe stay free. The processor needs AVX2, and is faster with AVX-VNNI (Intel from the 12th generation on).

| Model | i7-12700H, 10 threads | Iris Xe in it | KL divergence, processor / Xe |
|---|---|---|---|
| Qwen3-0.6B | 73 tok/s | 61 | 0.0017 / 0.0016 |
| Qwen3-1.7B | 26 tok/s | 23 | 0.0037 / 0.0039 |
| Qwen2.5-Coder-1.5B | 28 tok/s | 26 | 0.0013 / 0.0013 |
| VibeThinker-3B | 15.2 tok/s | 15.4-16.5 | 0.031 / 0.029 |

- **KL divergence** is measured against an exact 32-bit calculation with the same file. It was 0.011 and 0.072 until 2026-12-27: single huge numbers in the keys of these two models spoiled the 8-bit cache around them. VibeThinker lost a little accuracy, but Qwen3-0.6B wrote nonsense after `</think>` and `<tool_call>`. Now keys and queries are balanced against each other while loading ([key_balance.hpp](../src/key_balance.hpp)). The other models here do not have such keys.
- **Why so close:** both wait for the same system RAM most of the time.
- **Threads:** all but two of those on the fast cores, which was the quickest here. `B4A_CPU_THREADS` sets another number.
- **For other programs:** the engine ([engine_cpu.hpp](../src/engine_cpu.hpp), [cpu_attend.hpp](../src/cpu_attend.hpp)) contains no graphics code and needs no SYCL. A module of it is a DLL of 1 MB.
- **Limits:** text only, and the cache is always int8.

### Qwen3-0.6B: the smallest one

A file of 0.4 GB, for quick small jobs and as the drafter for larger models. `start-qwen3-0.6b.bat` runs it on the Iris Xe, on port 8487; `--device arc` runs it on the card, `--device cpu` on the processor.

- **Speed:** 183 tok/s on the Arc A770M, 73 on the processor, 61 on the Iris Xe.
- **Accuracy:** compared with an exact calculation from the same file, the mean KL divergence was 0.0016 to 0.0017 on the processor and the Iris Xe.
- **What it is good for:** short, simple questions. It knows little, and it thinks before it answers unless you turn that off.

### Qwen3-1.7B and Qwen2.5-Coder-1.5B: two larger small ones

Files of 1.3 and 1.1 GB, for the same jobs as Qwen3-0.6B: `start-qwen3-1.7b.bat` (port 8488) and `start-qwen2.5-coder-1.5b.bat` (port 8489) run them on the Iris Xe. Both can also [draft for larger models](#a-drafter-for-any-model-experimental), but Qwen3-0.6B does that faster. Qwen3-1.7B can use tools. Qwen2.5-Coder-1.5B writes its tool calls as plain text, so they are not carried out: use it for code and questions only.

| Q5_K_M | Arc A770M | Processor | Iris Xe | KL divergence from an exact calculation |
|---|---|---|---|---|
| Qwen3-1.7B | 122 tok/s | 26 | 23 | 0.004 to 0.005 |
| Qwen2.5-Coder-1.5B | 126 tok/s | 28 | 26 | 0.0013 |

### Dory2.0-4B: a looped model on either unit

NVIDIA's Nemotron-Labs-Dory2.0-4B runs its middle layers up to four times for each token, so a file of 3 GB does more work than its size suggests. It has its own kernels ([kernels_dory.hpp](../src/kernels_dory.hpp)). On the Iris Xe it runs beside a large model on the card; on the Arc it is about six times as fast. Unlike VibeThinker it can use tools.

| Q5_K_M | Arc A770M, 2 loops | Arc, 4 loops | Iris Xe, 2 loops | Xe, 4 loops |
|---|---|---|---|---|
| Writing after a short prompt | 53-56 tok/s | 33-36 tok/s | 8.2-9.0 tok/s | 5.1 tok/s * |
| Reading 17,900 tokens | 906 tok/s | 564 tok/s | 143 tok/s * | 90 tok/s * |
| Writing code after them | 47.7 tok/s | 30.1 tok/s | 7.4 tok/s * | 4.8 tok/s * |
| Hidden numbers found in them, of 20 | 20 | 20 | 20 * | 20 * |
| VRAM, or system RAM, with 65,536 tokens of context | 4.5 GiB | 5.4 GiB | 4.5 GiB | 5.4 GiB |

\* measured before the kernels were made faster on 2026-12-26.

- **How many loops:** NVIDIA advises 2, where most of the gain is, and 4 for hard work with tools. The **Loops** choice on the chat page changes it in about 7 seconds, or start with `--loop-passes 1` to `4`.
- **Accuracy:** against the same weights calculated in 32-bit floats, the same top token on 170 of 171 positions at 1 and 2 loops, and on all 171 at 4.
- **Cache formats:** `--kv tq4`, `tq3` or `tq2` (**Cache format** on the Model page) make the cache smaller, on both units. At 4 loops, all four formats gave back 20 of 20 numbers hidden in 18,800 tokens. A short text was written as fast in tq4 as in int8 (31 tok/s on the Arc). Saved conversations belong to their format.
- **Language:** English only. It thinks before it answers.
- **Without refusals:** there is also an abliterated version (Q6_K, 3.4 GB), which `start-dory2.0-4b-abliterated.bat` starts in the same way. At 2 loops it wrote at 45 to 50 tok/s on the Arc and about 6.4 on the Iris Xe, and found 20 of 20 numbers. It does not refuse requests; what you do with its answers is up to you.

`start-dory2.0-4b.bat` starts it on port 8486 on the Iris Xe, with `--device arc` on the card. Details: [results-dory2-xe.txt](../results-dory2-xe.txt).

## Prompt reading

These figures are for Qwen3.6. Bonsai Loop4 reads a 2,933-token prompt at 495 tok/s.

Prompt reading is separate from generation. The numbers below are prompt-reading speed only. They are not generation speed and not MTP speed.

Long prompts are read in large batches, with the matrix work on the XMX units in int8. Average speed over each stretch of a 125,865-token text, int8 cache, 131,072-token window, all cache in VRAM ([results-prefill-a770m.txt](../results-prefill-a770m.txt)):

| Stretch of prompt | 4 tokens per pass | Batches of 1,024 | Batches of 2,048 | Gain at 2,048 |
|---|---|---|---|---|
| Tokens 0-32K | 146 tok/s | 1,003 tok/s | 1,125 tok/s | 7.7x |
| Tokens 32K-64K | 101 tok/s | 622 tok/s | 674 tok/s | 6.7x |
| Tokens 64K-95K | 70.3 tok/s | 464 tok/s | 492 tok/s | 7.0x |
| Tokens 95K-126K | 55.2 tok/s | 368 tok/s | 388 tok/s | 7.0x |
| Whole text | 81.8 tok/s | 537 tok/s | 576 tok/s | 7.0x |
| Time for the whole text | 25.7 min | 3.9 min | 3.6 min | |

How the batch size matters, on a 3,407-token prompt:

| Batch | Empty context | After 95K tokens |
|---|---|---|
| 256 | 688 tok/s | 320 tok/s |
| 512 | 1,007 tok/s | 373 tok/s |
| 1024 | 1,315 tok/s | 414 tok/s |
| 2048 | 1,580 tok/s | 445 tok/s |

- Set the batch with `--batch N`, a multiple of 32 up to 8,192. The default is 1,024. `--batch 0` reads 4 tokens per pass.
- 2,048 is faster but takes about 0.1 GiB more VRAM than 1,024, which moves roughly 100 more experts to system RAM.
- **More than 2,048 helps only models with many experts in system RAM**, since each batch fetches an expert once. Qwen3.8 Coder went from 307-310 to 428-442 tok/s with 4,096 instead of 1,024, and Swift Flash Next from 186-208 to 209-226 with 3,072 instead of 2,048 (texts of about 11,000 tokens, after the n-gram table was loaded). Their start files use these sizes. On a 29,566-token prompt Qwen3.6 read 1,071 tok/s with batches of 1,024, 1,257 with 2,048, 1,192 with 4,096 and 1,147 with 8,192: each step takes VRAM from the experts. Bonsai Loop4 read 391 tok/s at every size. A size whose memory does not fit in one allocation is refused: 8,192 for Coder, 4,096 for Swift Flash Next. For Qwen3.6, Loop4 and Coder the top scores after the prompt were the same at every size tried.
- All cache formats work with batches. Their scores against llama.cpp are close to those of the 4-token path. Results are not bit-identical, so a near-tie can pick another word.
- At long context, attention takes most of the time.

## Build and run

**You do not have to build anything:** the [releases](https://github.com/balrogbob/balrog4arc/releases) have an installer and a zip with all engines, Python and the parts of Intel's runtime they need. Start balrog4arc, open the tab **Downloads** on its page, and [get a model](#download-models-from-the-page). Model files you have already go into `local-paths.bat`. GitHub builds every engine again on each push that changes code (`.github/workflows/windows.yml`), and a tag such as `v0.1.0` makes the release.

### The app: balrog4arc.exe

`balrog4arc.exe` shows the page in a window of its own and runs the server without a console. The window uses Microsoft Edge WebView2, which is part of Windows 11 and on nearly all computers with Windows 10. Where it is missing, the program offers Microsoft's download page, and the page opens in the browser meanwhile.

- **One file:** `balrog4arc-VERSION.exe` from the releases carries all engines, Python and Intel's runtime. At the first start it asks for a folder and writes them there once; later starts go straight to the program. A newer file offers to update that folder. Models, chats and settings stay.
- **Closing the window** asks what to do: quit, which saves the conversations and frees the video memory, or keep running beside the clock. "Always do this" remembers it, and the icon's menu changes it.
- **A server that runs already** on the port is shown as it is, and stays on when you quit.
- **Options** of `serve/server.py` can follow, for example `balrog4arc.exe --port 9000`.
- **Settings of the page** are kept apart from those in your browser, in `cache/webview`. What the server printed is in `cache/app.log`.
- **Windows may warn** at the first start, because the program is not signed.

`build_app.bat` builds it as `bin/balrog4arc.exe` (source: `app/`). It fetches Microsoft's WebView2 kit once, 10 MB, and checks it. `python app/test_app.py` tests it.

To build it yourself you need Intel oneAPI 2025.3 (in `C:\Program Files (x86)\Intel\oneAPI`), Visual Studio 2022 (any edition, or its build tools), `pip install -r requirements.txt` for the server, and Python (`build_module.bat` runs `tools\make_module.py`; 3.14 or newer for `.strata` files). The build targets `dg2-g10`.

Build a module from a model file, then run it. The commands come from the Modules section of [DESIGN.md](../DESIGN.md):

```
build_module.bat qwen3.6-35b-a3b-apex-i-mini "path\to\model.gguf"
run.bat balrog "path\to\model.gguf" --chat -p "Hello"
```

To chat in the browser instead, see [Chat page, monitor and API](#chat-page-monitor-and-api). After a change to the host program only, `build_host.bat` is enough.

For MTP drafting, give the file with the MTP layer to both:

```
build_module.bat qwen3.6-35b-a3b-apex-i-mini "path\to\model.gguf" "path\to\mtp.gguf"
run.bat balrog "path\to\model.gguf" --mtp "path\to\mtp.gguf" --chat -p "Hello"
```

`build_module.bat` writes `modules\<name>\config.hpp` from the model header, builds the module DLL and builds `bin\balrog.exe`. `run.bat` sets the Level Zero environment variables and starts the program named in its first argument.

The main options from the usage text in [src/balrog.cpp](../src/balrog.cpp):

| Option | What it does |
|---|---|
| `-p TEXT`, `--file F` | Prompt, from the command line or a file. |
| `--chat` | Wrap the prompt as a chat turn. |
| `-n N` | Tokens to generate (default 128). |
| `-c N` | Context size (default 4096). |
| `--temp T`, `--top-k K`, `--top-p P`, `--seed S` | Sampling. `--temp 0` is the default. |
| `--profile F` | Place experts by a usage profile (default: `profiles/<module>.bin` if it exists). |
| `--save-profile F` | Write which experts this run used. |
| `--no-save-chats` | For the server: leave the chats of the chat page in each browser, instead of in files. See [Saved chats](#saved-chats) |
| `--archive-dir DIR`, `--archive-pack-mib N` | For the server: where archived chats go (`archive` in `--keep-dir`), and the largest size of one file there (512). See [Archived chats](#archived-chats) |
| `--no-save-profile` | For the server: do not learn. Otherwise each model counts which experts your work uses and adds that to `learned/<module>.bin` (after requests, at most every two minutes, and when it closes), and its next load places the experts by it, before `profiles/<module>.bin`. The file holds counts only, no text, and stays on this computer. Delete it to start over. `"no_save_profile": true` does this for one model in `models.json`. |
| `--vram-gib X` | Cap VRAM use. |
| `--reserve-gib X` | VRAM to leave for the desktop (default 1). |
| `--allow-tq2-all` | Offer the tq2 cache format for every model that has it, and tq3 too. Without this, a model does not offer a format with which it found less than 60% of the numbers hidden in a long text, and takes the next larger one where a start file asks for it. |
| `--kv-in-vram N` | Keep the first N tokens of context in VRAM and the rest in system RAM (default: all in VRAM). |
| `--kv FORMAT` | KV cache format. See [TurboQuant and the other cache formats](#turboquant-and-the-other-cache-formats). |
| `--fixed-experts` | Leave unused cache empty instead of lodging experts in it. |
| `--rope-scale F` | YaRN factor (default: 1, or what a context beyond the trained one needs). |
| `--spread N` | Long-context test: spread the prompt over positions up to N. |
| `--probes F` | Recall test: ask each `question<TAB>answer` line of F and score the answers. |
| `--fill N` | Long-context speed test: start with N blank tokens in the cache. |
| `--score` | How well the model foresees the text given with `-p` or `--file`: its perplexity. |
| `--tune` | Find the fastest split between CPU and GPU, for models that compute experts on the CPU. See [Find the best split for your computer](#find-the-best-split-for-your-computer). |
| `--ids`, `--tokenize`, `--trace` | Print token ids, only tokenize, or print each layer's output. |
| `--batch N` | Tokens per pass when reading a prompt. See [Prompt reading](#prompt-reading). |
| `--max-temp C` (server) | The card's temperature at which the engine starts to pause between steps (80; 0: never). Also a switch on the monitor page. |
| `--reserve-system-ram GB` | System RAM to keep free for other programs when a model is loaded (about 5, at least 2). Also on the monitor page, for the next model that loads. Flash Next, Swift and Mistral fill the RAM with experts and get slower with less. |
| `--reserve-vram MIB` (server) | Video memory to leave free for the desktop (1024; 512 to 8192). Also on the monitor page, and per model in the Model tab and in `models.json` (`reserve_vram`). See [A smaller VRAM margin](#a-smaller-vram-margin). |
| `--load-timeout MIN` (server) | How long a model may take to load (10; 0: no limit). |
| `--mtp F`, `--draft N` | MTP drafting. See [MTP drafting](#mtp-drafting). |
| `--save-session F`, `--load-session F` | Save a conversation, or start from a saved one. |
| `--kl F` | Compare probabilities with a file saved by `llama-perplexity --save-all-logits`. |

## Test setup

- PC: an Intel NUC 12 with 64 GB of DDR4-3200. The card's bus carries 9 to 11 GB/s, the processor reads RAM at 42 GB/s (`diag_pcie`, `bench_ram`).
- CPU: Intel i7-12700H, limited to 25 W (4 GHz on one core, 2.7 GHz on all). This is how this machine is normally run. The figures for experts computed on the CPU were measured at 50 W and say so.
- GPU: Intel Arc A770M, 16 GB. The desktop runs on this card. Its HDMI and DisplayPort outputs are wired to it, and the integrated Iris Xe was disabled for all measurements up to 2026-12-22.
- GPU driver: 32.0.101.8626.
- OS: Windows 10.
- Model files: Qwen3.6-35B-A3B-APEX-I-Mini; Ternary-Bonsai-2.5-27B-Loop4-PTQ1_0 with the drafter Qwen3.8-27B-ASCII-Condensed-DFlash2-Q2_K_S-MIX; the files named in [Models](#models).

All measurements were made on this one machine with these model files. The lodging and long-context speed figures use blank cache rows, which the engine reads in full. This is the slowest case.

## Known limits

- Qwen4-35B-A3B writes at 43-44 tok/s alone (58-77 with its MTP layer), short of DESIGN.md's goal of 60 alone. Its n-gram table must sit on a fast SSD beside the model.
- Qwen4 differs more between reading in batches and in short passes (KL about 0.05) than the other models. In the API test, a follow-up on a live conversation gave the same answer as a cold read but in other formatting (bold or not). Its facts were the same.
- Qwen4 Compact can repeat itself endlessly while thinking: 3 of 63 replies in a day of agent work. The ordinary Qwen4 did not in 58.
- Long contexts were tested by recall, not against a reference engine. The longest context really filled with text for that test was 35,544 tokens. The full native window (262K) has only been tested with gaps.
- Bonsai Loop4 reads long texts more slowly than Qwen3.6: 114,046 tokens took 8.5 minutes. It has not been tried in a coding tool yet.
- Only the A770M has been tested. The desktop A770 should run the same binary, but this is not measured.
- Recovery from a lost GPU device has not been tested with a real failure.
- The comparison of prompt reading with llama.cpp on this machine is not logged yet.
- On the command line, MTP drafting is greedy only.
- With experts computed on the CPU (Flash Next, Swift, Hy4 Flash, Ling 3.2 Air), the same request with the same seed can give another text: which side computes an expert depends on what came before, and the two round differently. `B4A_SPLIT=0` and `B4A_SWAPS=0` together make it repeatable, and slower. Swift does not start its first reply with both set (error 39 or 40: too much system RAM reserved for the card). For Hy4 Flash and Ling, `B4A_CPU_EXPERTS=0` does. The other models repeat exactly.
- With layers of a dense model computed on the CPU, the same request with the same seed can give another text, for the same reason. `B4A_SPILL_CPU=0` copies them all instead, which is exact and a little slower.
- The sizes of 8 and 12 GB were only simulated on the 16 GB card.
- The server handles one request at a time.
- Hy4 Flash and Ling 3.2 Air keep the whole cache in VRAM and have no drafter model. They have only been run on a PC with 64 GB of RAM, not on the 128 GB they are meant for.
- Mistral 5 Nano leaves about 8 GB of memory for everything else on a PC with 64 GB. Its speed was measured without a separate run without drafts; the figure for that is the engine's own clock.
- Only one coding tool, opencode, has been tested with the server.
- The desktop takes about 2 to 2.5 GiB of VRAM on this machine, so some experts live in system RAM.

## Credits

- [qwen4_fast](https://github.com/chenwainuo/qwen4_fast) (Apache-2.0): the overall plan, one engine per model, and the expert profile format.
- [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) (MIT): the GGUF and quant layouts, the Qwen3.5/3.6 forward pass and the tokenizer rules. Its CPU and Vulkan builds produced the reference outputs.
- [llama-cpp-turboquant-SYCL](https://github.com/balrogbob/llama-cpp-turboquant-SYCL) by balrogbob (MIT): the design of the tq4, tq3 and tq2 cache formats. The method is TurboQuant, [arXiv 2504.19874](https://arxiv.org/abs/2504.19874).
- [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) by Iwan Kawrakow (MIT): how the CPU kernels lay out and multiply the IQ formats, adapted here to the card's own layout.
- [Strata](https://github.com/Niko1221/Strata) (MIT): the fp16 scale per 64 values in the int8 cache, the mixed int8/int4 format, keeping part of the cache in system RAM, and how the MTP layer is wired to the main model. Sharing the missing experts between the bus and the CPU follows it, too. The colours and type of the web page are Strata's, and so is the idea of a chat with a monitor beside it.
- Strata also made the .strata files of Hy4 Flash, Ling 3.2 Air and Qwen4 Compact. How the files are laid out, their number formats, the forward passes of the first two and the experts' arithmetic of the third follow its source.
- [DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) by z-lab and Inco AI (Apache-2.0): the drafter's design. The file tested is troed's quant for the ASCII-Condensed model.
- [Pack-of-Pups](https://huggingface.co/LoyalAI/Pack-of-Pups) by LoyalAI (Apache-2.0), and its [GGUF](https://huggingface.co/DogukanUrker/Pack-of-Pups-PTQ1_S-GGUF) by DogukanUrker: the PTQ1_S format and its multipliers.
- [SenseNova-Loop-9B](https://huggingface.co/sensenova/SenseNova-Loop-9B) by SenseTime (Apache-2.0): the modelling code the forward pass follows. [GuideboardLabs' llama.cpp fork](https://github.com/GuideboardLabs/llama.cpp-sensenova-loop) (MIT): the GGUF layout. The closed form of its 20 Sinkhorn steps follows an idea by blueswhen. The files tested, with the drafter, are satellitedown's.
- [Mistral5-NemoChonk-Preview](https://github.com/mistral/Mistral5-NemoChonk-Preview) by Mistral (Apache-2.0): a reference for Mistral 5 Nano's forward pass, beside llama.cpp's.
- [MemKernel](https://github.com/flufy3d/MemKernel) by the MemKernel Contributors (MIT): the idea of a small, fixed store of facts beside the context, the ranks for who said something, and some rules for noting facts. The code in `serve/memory.py` is our own.
- [ds4](https://github.com/antirez/ds4) by antirez, its [fork](https://github.com/iamwavecut/ds4) by iamwavecut (both MIT), and the model code of [DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) by deepseek-ai (MIT): references for DeepSeek V4 Flash.
- [MOSS-Image](https://github.com/OpenMOSS/MOSS-Image) by OpenMOSS (Apache-2.0): the model code the forward pass follows. Its text encoder follows Hugging Face transformers (Apache-2.0), its decoder is FLUX.2's by Black Forest Labs, and the er_sde sampler comes from [ER-SDE](https://arxiv.org/abs/2309.06169). The chat model's instructions for prompts follow its prompt guide.
- [Anima](https://huggingface.co/circlestone-labs/Anima) by CircleStone Labs, built on NVIDIA Cosmos: the model (its own non-commercial license; no weights are part of this repository). The control files are [Anima-LLLite](https://huggingface.co/kohya-ss/Anima-LLLite) by kohya-ss. The forward pass and the control layers follow [sd-scripts](https://github.com/kohya-ss/sd-scripts) by kohya-ss (Apache-2.0, after NVIDIA's Cosmos-Predict2 code, Apache-2.0) and Hugging Face [diffusers](https://github.com/huggingface/diffusers) (Apache-2.0), which also describes the decoder, Qwen-Image's by Alibaba's Qwen team after the one of Wan. The rules of the T5 tokenizer are those of Google's [SentencePiece](https://github.com/google/sentencepiece) (Apache-2.0).
- [sd-scripts](https://github.com/kohya-ss/sd-scripts) by kohya-ss and its [fork for Anima](https://github.com/Source2Spy/kohya_ss_anima) by Source2Spy (both Apache-2.0): their training guides, for the usual settings, which matrices to train, how the noise is spread and the names in the file. The training code is our own.
- [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) by ByteDance Seed (code and the mono large model Apache-2.0): the model code that the depth maps follow. Its picture encoder is DINOv2 by Meta (Apache-2.0).
- [FILM](https://github.com/google-research/frame-interpolation) by Google Research (code and model Apache-2.0): the model code that the frames in between follow. The reference for our checks is its [PyTorch version](https://github.com/dajes/frame-interpolation-pytorch) by dajes (Apache-2.0).
- [MOSS AnyPaint](https://huggingface.co/yijunwang2/moss-anypaint) by yijunwang2 and RealRebelAI, after [krea2-anypaint](https://github.com/alexw5702-afk/krea2-anypaint) by alexw5702-afk (code MIT, LoRA Apache-2.0): how marked places are filled so that they fit the rest.
- The [color and depth control LoRA](https://huggingface.co/Comfy-Org/MOSS-Image) for MOSS-Image by darask0 (Apache-2.0): how a color map and a depth map steer a picture.
- [smol-swarm](https://github.com/huggingface/smol-swarm) by Hugging Face (Apache-2.0): the rules by which a swarm of four works together, put in our own words, and how its message board is used.
- [ACE-Step 1.5](https://github.com/ace-step/ACE-Step-1.5) by the ACE-Step team (code and models MIT): the model code, prompts and planner rules the songs follow. Its sound decoder has the Oobleck design by Stability AI, as Hugging Face diffusers describes it (Apache-2.0). Its text reader is Qwen3-Embedding-0.6B by Alibaba's Qwen team.
- [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) by Alibaba's Qwen team (code and models Apache-2.0): the model code, prompts and rules the speech follows. Its encoder for recordings is [Mimi](https://huggingface.co/kyutai/mimi) by Kyutai, as Hugging Face transformers describes it (Apache-2.0).
- [SeedVR2](https://github.com/ByteDance-Seed/SeedVR) by ByteDance Seed (Apache-2.0): the model code the upscaler follows. The int8 files are Comfy-Org's.
- [Pixal3D](https://github.com/TencentARC/Pixal3D) by Tencent ARC Lab and Tsinghua University (MIT) and [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) by Microsoft (MIT): the model code the 3D models follow, with parts of [Direct3D-S2](https://github.com/DreamTechAI/Direct3D-S2) by DreamTech (MIT). The pictures are read by [DINOv3](https://github.com/facebookresearch/dinov3) by Meta, after Hugging Face transformers (Apache-2.0), and [NAF](https://github.com/valeoai/NAF) by valeo.ai (Apache-2.0). Fewer triangles are chosen by the method of Garland and Heckbert.
- [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) by Peng Zheng and others (MIT), with the [Swin Transformer](https://github.com/microsoft/Swin-Transformer) by Microsoft (MIT): the model code that the background remover follows.
- [LTX-2.5](https://github.com/Lightricks/LTX-2) by Lightricks (weights: LTX-2.x Community License): the video model. Our code follows the model code in Hugging Face [diffusers](https://github.com/huggingface/diffusers) (Apache-2.0), and that of its text encoder, Gemma 4 by Google, follows [transformers](https://github.com/huggingface/transformers) (Apache-2.0).
- [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) and [Qwen2.5-Coder-1.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) by Alibaba's Qwen team (Apache-2.0), in Unsloth's GGUF files: the small models that draft for others.
- PrismML: the ternary formats, and the build that produced Bonsai's reference outputs.
- [Outfit](https://github.com/Outfitio/Outfit-Fonts) (SIL Open Font License 1.1): the font of the web page.

The full list, with what was copied and what was only used as a reference, is in [third_party/NOTICE.txt](../third_party/NOTICE.txt). Models keep their own licenses. No model weights are part of this repository.

## License

Apache-2.0. See the LICENSE file in this repository.
