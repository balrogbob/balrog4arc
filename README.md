# balrog4arc

**Run large AI models on one 16 GB Intel Arc card, under Windows.** Chat, coding agents, pictures, 3D models, videos, songs and speech, all on your own computer, with a chat page and an OpenAI-compatible API.

balrog4arc is an inference engine written from scratch for the Arc A770M and A770, in SYCL on Level Zero. Each model gets an engine built for exactly its file. That makes it quick: reading a prompt of about 9,700 tokens is [4 to 9 times as fast as in llama.cpp](docs/FULL_README.md#against-llamacpp-on-this-card) on the same card, and writing up to 2.3 times.

**Agents that work side by side.** One 16 GB card answers several conversations in the same pass, and the more of them write at once, the faster it is:

| All writing at once, A770M | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| SmolSwarm-9B | 46 tok/s | 84 | 138 | **229 tok/s** (5.0x) |
| Qwen3.6-35B-A3B | 97 tok/s (with drafting) | 113 | **150 tok/s** (1.5x) | |

Agents also read what their tools return, and that is still done one at a time. With such steps in between, SmolSwarm did the same kind of work 2.2 times as fast with four agents side by side as in turns, and 2.8 times with eight; Qwen3.6 1.3 times with four.

The weights are loaded once, each agent has a context of its own in video memory, and the answers are the same as alone. A model can lead two swarms of four that talk on a message board while they work. [How it works](docs/FULL_README.md#several-conversations-at-once) · [Measurements](results-parallel-a770m.txt)

![Left: a sunny beach with palm trees. Right: the same beach with a small wooden sailboat on the water](docs/images/chat-pictures.jpg)

*"make pretty beach", then "add a small wooden sailboat on the water": the chat model writes the prompt, has the picture painted on the same card, and changes only that part.*

**[Quick start](#quick-start)** · **[Features](#features)** · **[Models](#models)** · **[Build it yourself](#build-it-yourself)** · **[Full README](docs/FULL_README.md)**: every feature, option and measurement

## What you need

| | |
|---|---|
| Graphics card | Intel Arc A770M or A770 with 16 GB. Only the A770M has been tested. Battlemage cards (B580, B60) do not work yet |
| System | 64-bit Windows. Tested on Windows 10 |
| Memory | Depends on the model. Those that fit on the card need little; the largest want 30 to 50 GB free, or more. The test PC has 64 GB |
| Disk | 0.4 to 158 GB for each model |

The small models also run on the processor's graphics unit (tested: Iris Xe), and some on the processor alone.

## Quick start

1. **Install.** Get it from [Releases](https://github.com/balrogbob/balrog4arc/releases): the installer, a zip, or one `balrog4arc-VERSION.exe` that you only start, which sets itself up and has a window of its own. Python and Intel's runtime are included. The installer is not signed, so Windows may ask before it starts.
2. **Start balrog4arc** from the start menu, or run `balrog4arc.exe` in the zip's folder. The page opens at http://127.0.0.1:8484.
3. **Get a model.** Open the tab **Downloads** and pick one. Muse-Glimmer 1.5 30B is the default; Qwen3.6-35B-A3B is a quick all-rounder. Then press **Restart the server to use the new models**.
4. **Chat.** Switch models at the top of the page. The server swaps them by itself.

**You have the files already?** Copy `local-paths.example.bat` to `local-paths.bat` and put your paths in. Each engine is made for one exact file: [the list of files](docs/FULL_README.md#models).

**Only one model:** every model has a start file with its tested settings, such as `start-qwen3.6.bat`. Options can follow, for example `start-qwen3.6.bat -c 65536 --port 9000`.

**In your coding tool:** use `http://127.0.0.1:8484/v1` as the base URL. An [example for opencode](tests/coding-task/opencode.example.json) is included.

## Features

| | What you get | More |
|---|---|---|
| **Chat page** | Thinking shown apart, files and pictures as attachments, chats saved on your computer, a phone view | [Chat](docs/FULL_README.md#chat-page-monitor-and-api) |
| **Agents** | The model hands parts of a task to up to eight agents with contexts of their own, or to swarms of four with a message board. They write to each other, and you to them | [How](docs/FULL_README.md#agents) |
| **Talk while it works** | Queue messages, steer a task halfway, or let a copy of the model answer at once | [How](docs/FULL_README.md#talk-to-the-model-while-it-works) |
| **API** | OpenAI-compatible: chat, completions, tool calls, streaming, pictures, sound | [API](docs/FULL_README.md#chat-page-monitor-and-api) |
| **Many models** | Swapped on request, each with its own settings; downloads with pause and checksum, or point to files you already have | [Swapping](docs/FULL_README.md#several-models-behind-one-address) · [Downloads](docs/FULL_README.md#download-models-from-the-page) |
| **Goals and schedules** | A chat works by itself until a reviewer finds its goal met, or gets messages at set times | [How](docs/FULL_README.md#let-a-chat-work-by-itself) |
| **Saved context** | Agents take turns without reading everything again: 89% of 2 million prompt tokens came from saved context, in RAM or on disk | [Agents](docs/FULL_README.md#-run-a-whole-team-of-agents-on-one-graphics-card) |
| **Models larger than the card** | Experts and layers that do not fit wait in system RAM and trade places while it writes | [How](docs/FULL_README.md#-47-gib-of-experts-on-a-16-gb-card-at-up-to-27-toks) |
| **Long context** | 131,072 tokens for most models, with cache formats down to 2 bits, and to half or a quarter bit on the Qwen 35B, 27B and Coder models and three quarters on Inkling | [Cache formats](docs/FULL_README.md#turboquant-and-the-other-cache-formats) · [RotQuant](docs/FULL_README.md#rotquant-1-a-half-or-a-quarter-bit) ([paper](docs/ROTQUANT.md)) · [Memory per token of each model](docs/FULL_README.md#how-much-memory-a-token-takes) |
| **Drafting** | MTP, DFlash2 and DSpark drafters guess ahead, up to 3 times as fast | [Drafting](docs/FULL_README.md#mtp-drafting) |
| **Workspace** | The model reads, edits and runs code in a folder you choose; commands run in a sandbox and ask first | [Workspace](docs/FULL_README.md#work-in-a-folder) |
| **The web** | Search with DuckDuckGo and read pages, without a key | [Web](docs/FULL_README.md#search-and-read-the-web) |
| **MCP tools** | Tools of other programs, such as Blender | [MCP](docs/FULL_README.md#add-tools-of-other-programs-mcp) |
| **Pictures** | Make, edit and enlarge to 4096 x 4096, on a tab or in a chat | [Pictures](docs/FULL_README.md#make-pictures) |
| **Mix LoRAs and models** | Several into one new file, or LoRAs built into a model | [Utilities](docs/FULL_README.md#mix-loras-and-image-models-into-one-file) |
| **Train a LoRA** | Teach MOSS-Image or Anima a style, a thing or a character from your own pictures, on the same card | [Training](docs/FULL_README.md#train-a-lora-from-your-own-pictures) |
| **3D models** | From words or pictures to a textured `.glb`, `.stl` or `.obj`, and mesh repair | [3D](docs/FULL_README.md#make-3d-models) |
| **Videos** | With sound, from words or pictures, up to 1280 x 704 | [Videos](docs/FULL_README.md#make-videos) |
| **Songs** | With or without singing, up to 10 minutes; covers, new parts, longer versions, single instruments | [Songs](docs/FULL_README.md#make-songs) |
| **Speech** | Ready-made, described and cloned voices in ten languages; recordings to text | [Speech](docs/FULL_README.md#speak-with-ready-made-described-and-cloned-voices) |
| **Seeing and hearing for all** | A small helper model describes pictures, recordings and videos to models that cannot take them | [Helper](docs/FULL_README.md#hearing-speaking-video-and-images-for-models-without-vision) |
| **Monitor** | Speed, temperature, memory and every request, live | [Monitor](docs/FULL_README.md#chat-page-monitor-and-api) |
| **From anywhere** | A Cloudflare tunnel, or a relay that joins several computers and finishes a reply when one of them fails | [Tunnel](docs/FULL_README.md#reach-it-from-anywhere) · [Relay](docs/FULL_README.md#many-computers-behind-one-address) |

![Left: a sheet with four views of a fox, and the 3D models made from it](docs/images/pixal3d.jpg)

## Models

Speeds are for writing code on [our test PC](docs/FULL_README.md#test-setup) with an A770M, with the drafter where there is one. Prose is usually slower. **Download** includes the drafter and the vision encoder. **V**: sees pictures itself. **Experts**: a mixture-of-experts model, of which only a part works on each word.

### Chat and code

| Model | Type | Download | Writes | Good to know |
|---|---|---|---|---|
| **Muse-Glimmer 1.5 30B** V | dense | 16 GB | 46 tok/s | The default. Wrote a [playable shooter](examples/doom/README.md) from one line |
| **Qwen3.6-35B-A3B** V | experts | 17 GB | 103 tok/s | Quick all-rounder |
| Qwen3.6 coding REAP50 V | experts | 14 GB | 121 tok/s | For programming only |
| Qwen3.8-35B-A3B Distill (Mini) V | experts | 16 GB | 118 tok/s | |
| Qwen3.8-35B-A3B Distill (I-Quality) V | experts | 25 GB | 47-61 tok/s | The larger file; 45% of its experts wait in system RAM |
| Qwen4-35B-A3B V | experts | 38 GB | 76-79 tok/s | Optional [Loop adapter](docs/FULL_README.md#models) |
| Qwen4 Compact V | experts | 72 GB with Qwen4 | 64 tok/s | Can repeat itself while thinking |
| Pack-of-Pups V | ternary experts | 55 GB with Qwen4 | 76 tok/s | |
| Inkling-2-Mini V | experts | 13 GB | 71 tok/s | Runs in 6.2 GiB of video memory at 32 tok/s. A [context of 262K](results-tq-large-models-a770m.txt) fits into 16 GB |
| Qwen3-Coder-Next REAM | experts | 35 GB | 25 tok/s | About 27 GB of free RAM |
| Qwen3-Coder-Next REAP192 | experts | 17 GB | 50 tok/s | Uncensored. For programming only: it knew 5 of 30 facts in our quiz |
| Qwen3.8 Coder | experts | 58 GB | 16-20 tok/s | About 30 GB of free RAM |
| Qwen3.8 Flash Next, Swift Flash Next | experts | 84 GB | 20-25 tok/s | About 50 GB of free RAM. Swift, and the drafter for both, [are not on the Downloads tab](docs/FULL_README.md#models) |
| Mistral 5 Nano Concise | experts | 53 GB | 18-24 tok/s, code 30-35 | About 48 GB of free RAM |
| DeepSeek V4 Flash REAM144 | experts | 52 GB | 8 tok/s | Close other large programs |
| Hy4 Flash V, Ling 3.2 Air V | experts | 158 and 88 GB | not usable with 64 GB | Meant for 128 GB of RAM, not tested there |
| Ternary-Bonsai 2.5 27B Loop4 V | ternary, looped | 8 GB | 44 tok/s | |
| Ternary-Bonsai 2 27B swift_unc V | ternary | 9 GB | 41 tok/s | Uncensored |
| Qwen3.8-27B ASCII-Condensed | dense | 13 GB | 38 tok/s | |
| Swift-1.5-27B | dense | 13 GB | 34 tok/s | |
| SenseNova-Loop-9B | dense, looped | 7 GB | 66 tok/s | |
| SmolSwarm-9B | dense | 6 GB | 48 tok/s | |

### Small models, also for the processor's graphics unit

| Model | Download | On the Arc | On the Iris Xe | Good to know |
|---|---|---|---|---|
| Dory2.0-4B (looped) | 3.0 GB | 33-56 tok/s | 5-9 | Uses tools. 1 to 4 loops: more are slower |
| Dory2.0-4B abliterated (looped) | 3.4 GB | 45-50 tok/s | 6 | Uncensored. Uses tools |
| VibeThinker-3B | 2.2 GB | 69-70 tok/s | 15-17 | Also on the processor |
| Qwen3-1.7B | 1.3 GB | 122 tok/s | 23 | Also on the processor |
| Qwen2.5-Coder-1.5B | 1.1 GB | 126 tok/s | 26 | Also on the processor. No tool use |
| Qwen3-0.6B | 0.4 GB | 183 tok/s | 61 | Also on the processor. Drafts for larger models |
| LFM3 Omni, Audio and VL 2B | 1.7-2.4 GB | 121-133 tok/s (VL) | 22 (Omni) | See, hear and speak, depending on the version |

### Pictures, 3D, video and sound

| Model | Makes | Download | Time on the A770M |
|---|---|---|---|
| MOSS-Image | Pictures | 25 GB with SeedVR2 | 12 s for 1024 x 1024 in 8 steps |
| Anima | Illustrations and anime, for non-commercial use of the model | 6 GB | 5 s for 1024 x 1024 in 8 steps with the turbo LoRA |
| Depth Anything 3 | Depth maps of pictures and videos | 1.3 GB | 0.3 s for a picture or a frame |
| SeedVR2-7B | Larger, sharper pictures | with MOSS-Image | 26 s to 4096 x 4096 |
| Pixal3D | Textured 3D models | 9 GB | 1.5 to 3 minutes |
| LTX-2.5 | Videos with sound | 40 GB, after accepting its license | 3 minutes for 5 s at 1280 x 704 |
| FILM | Smoother videos: frames in between | 69 MB | 0.3 s for a frame at 768 x 448 |
| ACE-Step 1.5 | Songs | 15 GB | 26 s for a 3-minute song |
| Qwen3-TTS | Speech | 14 GB for all voices | about twice as fast as speaking |

Exact files, sources, long-context tests and every measurement: [Models in the full README](docs/FULL_README.md#models). Models keep their own licenses, so read them before use. No weights are part of this repository.

## Build it yourself

You need Intel oneAPI 2025.3, Visual Studio 2022 (or its build tools) and Python 3.11 or newer (3.14 for `.strata` files).

```
pip install -r requirements.txt
copy local-paths.example.bat local-paths.bat
```

Put your model paths into `local-paths.bat`, then build what you want to use:

| For | Command |
|---|---|
| A language model | `build_module.bat <name> "path\to\model.gguf"`, with a name from [modules/](modules) |
| Vision, and the LFM3 helper's sight and hearing | `build_vision.bat` |
| Pictures and enlarging | `build.bat moss` |
| 3D models, videos, songs, speech | `build.bat pixal`, `video`, `music`, `speech` |
| Any background behind objects for 3D | `build.bat cutout` |

Then start `start-all-models.bat`, or the start file of one model. Models with an MTP drafter take its file as a third argument. Videos need ffmpeg in the PATH. Details: [Build and run](docs/FULL_README.md#build-and-run).

## Good to know

- **Experimental:** all of this was made and measured on one laptop-class PC with an A770M.
- **Private:** the models run on your computer. Your chats and saved conversations are in `cache/`, so treat that folder as private.
- **Local by default:** only your own computer can connect until you set a host and an API key.
- **One request at a time:** others wait in line.

All limits: [Known limits](docs/FULL_README.md#known-limits).

## More to read

- [Full README](docs/FULL_README.md): how everything works, all options and measurements
- [DESIGN.md](DESIGN.md): the design and open milestones
- [Module guide](docs/MODULE_GUIDE.md): how to add a model
- `results-*.txt`: the raw numbers

## Credits and license

balrog4arc builds on the work of many others, among them [llama.cpp](https://github.com/ggml-org/llama.cpp), [qwen4_fast](https://github.com/chenwainuo/qwen4_fast), [Strata](https://github.com/Niko1221/Strata) and [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp). Everyone is named under [Credits](docs/FULL_README.md#credits), and [third_party/NOTICE.txt](third_party/NOTICE.txt) says what was used and how.

License: [Apache-2.0](LICENSE).
