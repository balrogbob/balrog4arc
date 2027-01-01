// The host program: finds the module built for a GGUF, loads it, and generates text. Contains no GPU code itself.
#include "gguf.hpp"
#include "module_api.h"
#include "serve.hpp"
#include "tokenizer.hpp"
#include "tune.hpp"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <numeric>
#include <random>
namespace fs = std::filesystem;
using namespace b4a;
static double now() { using c = std::chrono::steady_clock; return std::chrono::duration<double>(c::now().time_since_epoch()).count(); }

static int sample(std::vector<float>& l, float temp, int top_k, float top_p, std::mt19937& rng) {
    std::vector<int> id(l.size()); std::iota(id.begin(), id.end(), 0); top_k = std::min<int>(top_k, int(id.size())); std::partial_sort(id.begin(), id.begin() + top_k, id.end(), [&](int a, int b) { return l[a] > l[b]; });
    std::vector<double> p(top_k); double s = 0; for (int i = 0; i < top_k; i++) s += p[i] = std::exp(double(l[id[i]] - l[id[0]]) / temp); double c = 0; int n = 0; while (n < top_k && c < top_p * s) c += p[n++];
    double r = std::uniform_real_distribution<double>(0, c)(rng); for (int i = 0; i < n; i++) if ((r -= p[i]) <= 0) return id[i]; return id[0];
}

// Compares our next-token probabilities with those llama.cpp saved (llama-perplexity --save-all-logits F), on the same tokens.
static void compare_logits(const B4aModule* M, B4aEngine* e, int vocab, const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb"); if (!f) throw std::runtime_error("cannot open " + path); std::unique_ptr<FILE, int (*)(FILE*)> hold(f, fclose);
    auto get = [&](void* p, size_t n) { if (fread(p, 1, n, f) != n) throw std::runtime_error(path + ": file is too short"); };
    char magic[8]; int h[3]; get(magic, 8); get(h, 12); const int ctx = h[0], nv = h[1], chunks = h[2]; if (std::memcmp(magic, "_logits_", 8) || nv != vocab || ctx < 4 || ctx > 262144 || chunks < 1 || chunks > 4096) throw std::runtime_error(path + ": not saved probabilities for this model");
    std::vector<int> t(size_t(ctx) * chunks); get(t.data(), t.size() * 4); std::vector<uint16_t> rec(2 * ((size_t(nv) + 1) / 2) + 4); std::vector<float> l(nv); char err[512] = ""; int next;
    auto must = [&](int r) { if (r) throw std::runtime_error(err); }; double kl = 0, worst = 0, nll_a = 0, nll_b = 0, gap_worst = 0; int n = 0, same = 0; const int first = ctx / 2;
    for (int c = 0; c < chunks; c++) {
        const int* k = t.data() + size_t(c) * ctx; M->reset(e); must(M->eval(e, k, first, &next, nullptr, err, sizeof err));
        for (int j = first; j < ctx - 1; j++, n++) {
            must(M->eval(e, k + j, 1, &next, l.data(), err, sizeof err)); get(rec.data(), rec.size() * 2); float q[2]; std::memcpy(q, rec.data(), 8); const uint16_t* u = rec.data() + 4;
            double mx = *std::max_element(l.begin(), l.end()), z = 0; for (float x : l) z += std::exp(double(x) - mx); z = mx + std::log(z); double d = 0; int top = 0;
            for (int i = 0; i < nv; i++) { if (u[i] > u[top]) top = i; if (!u[i]) continue; double a = double(q[0]) * u[i] + q[1]; d += std::exp(a) * (a - (l[i] - z)); }
            kl += d; worst = std::max(worst, d); nll_a -= double(q[0]) * u[k[j + 1]] + q[1]; nll_b -= l[k[j + 1]] - z;
            if (top == next) same++; else gap_worst = std::max(gap_worst, double(q[0]) * (u[top] - u[next]));  // how strongly llama.cpp preferred its own choice
        }
    }
    printf("%d positions in %d x %d tokens: mean KL %.6f, worst %.5f | same top token %.2f%%, largest log-prob gap where not %.4f | perplexity llama.cpp %.4f, ours %.4f\n", n, chunks, ctx, kl / n, worst, 100.0 * same / n, gap_worst, std::exp(nll_a / n), std::exp(nll_b / n));
}

// Recall test: each line of the file is "question<TAB>answer". Asks them one after another at the end of the prompt.
static void ask_probes(const B4aModule* M, B4aEngine* e, const Tokenizer& tok, const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb"); if (!f) throw std::runtime_error("cannot open " + path); std::string all; char b[4096]; size_t k; while ((k = fread(b, 1, sizeof b, f))) all.append(b, k); fclose(f);
    char err[512] = ""; int next = 0, asked = 0, right = 0; std::string marks;
    for (size_t at = 0; at < all.size();) { size_t end = std::min(all.find('\n', at), all.size()); std::string line = all.substr(at, end - at); at = end + 1; size_t tab = line.find('\t'); if (tab == std::string::npos) continue; while (!line.empty() && line.back() == '\r') line.pop_back();
        auto q = tok.encode("\n" + line.substr(0, tab)); if (M->eval(e, q.data(), int(q.size()), &next, nullptr, err, sizeof err)) throw std::runtime_error(err); std::string a;
        for (int i = 0; i < 16 && !tok.is_end(next); i++) { std::string s = tok.decode(next); if (s.find('\n') != std::string::npos) break; a += s; int x = next; if (M->eval(e, &x, 1, &next, nullptr, err, sizeof err)) throw std::runtime_error(err); }
        const bool ok = a.find(line.substr(tab + 1)) != std::string::npos; asked++; right += ok; marks += ok ? '+' : '-'; }
    printf("recall %d of %d (%.0f%%) %s\n", right, asked, 100.0 * right / std::max(1, asked), marks.c_str());
}

static const char* kUsage =
    "usage: balrog model.gguf [options]\n"
    "  -p TEXT            prompt            --file F          read the prompt from a file\n"
    "  --chat             wrap the prompt as a chat turn      -n N  tokens to generate (default 128)\n"
    "  -c N               context size (default 4096)\n"
    "  --loop F           Qwen4: its Loop adapter (.safetensors); --loop-passes N  2 (default) or 3\n"
    "  --temp T           0 = always the most likely token (default)   --top-k K  --top-p P  --seed S\n"
    "  --profile F        place experts by this usage profile (default: profiles/<module>.bin if it exists; with --serve, learned/<module>.bin first)\n"
    "  --save-profile F   write which experts this run used\n"
    "  --no-save-profile  with --serve: do not add this run's use of the experts to learned/<module>.bin, by which the next start places them\n"
    "  --reserve-system-ram GB  keep this much system RAM free for other programs (default: about 5, at least 2). Large models get slower with more\n"
    "  --vram-try X       VRAM use to try first, when it is known from an earlier start\n"
    "  --vram-gib X       cap VRAM use      --reserve-gib X   VRAM to leave for the desktop (default 1)\n"
    "  --kv-in-vram N     keep the first N tokens of context in VRAM and the rest in system RAM (default: all in VRAM)\n"
    "  --kv FORMAT        KV cache precision, keys/values: int8 (default), int8/int4, int4, tq4, tq4/tq3, tq3, tq4/tq2, tq3/tq2, tq2\n"
    "                     (models with kernels of their own: int8, tq4, tq3 or tq2)\n"
    "  --fixed-experts    leave unused cache empty, instead of keeping experts there until the context needs it\n"
    "  --rope-scale F     YaRN factor (default: 1, or what a context beyond the trained one needs)\n"
    "  --spread N         long-context test: spread the prompt, in 8 pieces, over positions up to N\n"
    "  --probes F         recall test: ask each \"question<TAB>answer\" line of F after the prompt and score the answers\n"
    "  --fill N           long-context test: start with N blank tokens in the cache, to measure speed\n"
    "  --ids              print token ids   --tokenize        only tokenize      --trace   print each layer's output\n"
    "  --score            how well the model foresees the prompt (perplexity)\n"
    "  --tune             find the fastest split between CPU and GPU on this computer and keep it, for models that compute experts on the CPU\n"
    "  --top              print the scores of the 5 likeliest tokens after the prompt\n"
    "  --batch N          tokens per pass when reading a prompt: a multiple of 32 up to 8192 (default 1024), 0 = 4 at a time\n"
    "  --mtp F            draft with the MTP layer in this GGUF (greedy only)      --draft N  tokens per draft, 1 to 3 (default 3)\n"
    "                     (Qwen4: give the model file itself; --draft 1, 3 or 7)\n"
    "                     or the DFlash2 drafter in it, for models it fits: --draft 1, 3, 7 or, with blocks of 16, 15\n"
    "  --save-session F   save the conversation after the prompt      --load-session F  start from one; the prompt is added to it\n"
    "  --serve            run as the engine behind serve/server.py    --checkpoints N  points to go back to, kept in system RAM (default 16)\n"
    "  --allow-repeats    with --serve: do not stop a reply that only repeats itself\n"
    "  --park-gib X       with --serve: system RAM for conversations put aside while another runs (default 8)\n"
    "  --resume T         with --serve: load the conversations saved since T (Unix time) again\n"
    "  --draft-model F    with --serve: an ordinary small model that writes ahead    --draft-most N  tokens at a time    --draft-sure P  only when it is this sure, in percent    --draft-device cpu  it runs on the processor\n"
    "  --prune P          with --serve or --score, an experiment: leave out P percent of the experts outside VRAM, the least used first. -1 (Mistral 5, Ling, Hy4): just enough that none has to be read from the drive\n"
    "  --merge P          of those that are left, let the most similar experts in VRAM answer for P percent\n"
    "  --merge-first      merge, then prune    --thin-recent  go by the use since loading only    --thin-even  the same share of every layer\n"
    "  --thin-keep P      the P percent most used of all experts always stay, at least and by default 25    --thin-layers 0-9=0/0,12=50/25  own amounts for some layers: prune/merge\n"
    "  --thin-list F      with --score: tries each line of F, the numbers PRUNE MERGE MERGE-FIRST RECENT EVEN KEEP and the layers or -, against the whole model\n"
    "  --keep-dir D       with --serve: save conversations to this folder when closing, and find them again    --keep-gib X  at most this much\n"
    "  --keep-chats N     but the N newest in any case, as long as the drive has room (default 0)\n"
    "  --mmproj F         with --serve: the model's vision encoder, for prompts with images    --image-tokens N  most tokens per image (default 1024). LFM3's also hears and speaks\n"
    "  --kl F             compare with probabilities saved by llama-perplexity --save-all-logits F\n";

int main(int argc, char** argv) {
    SetConsoleOutputCP(CP_UTF8); setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        std::string model, prompt, save, profile, kl, probes; std::string kv = "int8"; B4aOptions o{4096, 0, 1, nullptr, 0, 0, nullptr, 0, nullptr, 1024}; std::string thin_list, guide_path, mtp, save_s, load_s, mmproj, loop, loop_passes; int image_tokens = 1024; bool guide_cpu = false; int size = 0; int spread = 0, fill = 0; int n = 128, top_k = 20; float temp = 0, top_p = 0.95f; unsigned seed = 1; bool serve = false, learn = true; ServeOptions so; bool top = false, chat = false, ids = false, only = false, trace = false, score = false, tune = false;
        for (int i = 1; i < argc; i++) { std::string a = argv[i]; auto v = [&] { if (++i >= argc) throw std::runtime_error(a + " needs a value"); return std::string(argv[i]); };
            if (a == "-p") prompt = v(); else if (a == "--file") { std::string p = v(); FILE* f = fopen(p.c_str(), "rb"); if (!f) throw std::runtime_error("cannot open " + p); char b[65536]; size_t k; while ((k = fread(b, 1, sizeof b, f))) prompt.append(b, k); fclose(f); }
            else if (a == "-n") n = std::stoi(v()); else if (a == "-c") o.context = std::stoi(v()); else if (a == "--temp") temp = std::stof(v()); else if (a == "--top-k") top_k = std::stoi(v()); else if (a == "--top-p") top_p = std::stof(v()); else if (a == "--seed") seed = unsigned(std::stoul(v()));
            else if (a == "--profile") profile = v(); else if (a == "--reserve-system-ram") _putenv_s("B4A_RESERVE_RAM", v().c_str()); else if (a == "--save-profile") { save = v(); _putenv_s("B4A_COUNT", "1"); } else if (a == "--no-save-profile") learn = false; else if (a == "--kl") kl = v(); else if (a == "--kv-in-vram") o.kv_in_vram = std::stoi(v()); else if (a == "--batch") o.batch = std::stoi(v()); else if (a == "--mtp") mtp = v(); else if (a == "--loop") loop = v(); else if (a == "--loop-passes") loop_passes = v(); else if (a == "--mmproj") mmproj = v(); else if (a == "--image-tokens") image_tokens = std::stoi(v()); else if (a == "--draft") size = std::stoi(v()); else if (a == "--save-session") save_s = v(); else if (a == "--load-session") load_s = v(); else if (a == "--fixed-experts") o.fixed_experts = 1; else if (a == "--rope-scale") o.rope_scale = std::stod(v()); else if (a == "--kv") kv = v(); else if (a == "--spread") spread = std::stoi(v()); else if (a == "--probes") probes = v(); else if (a == "--fill") fill = std::stoi(v()); else if (a == "--vram-gib") o.vram_limit_gib = std::stod(v()); else if (a == "--reserve-gib") o.reserve_gib = std::stod(v());
            else if (a == "--chat") chat = true; else if (a == "--serve") serve = true; else if (a == "--allow-repeats") so.circles = true; else if (a == "--checkpoints") so.marks = std::stoi(v()); else if (a == "--park-gib") so.park_gib = std::stod(v()); else if (a == "--seats") so.seats = std::clamp(std::stoi(v()), 1, 8); else if (a == "--keep-dir") so.keep_dir = v(); else if (a == "--draft-model") guide_path = v(); else if (a == "--draft-device") { const std::string d = v(); if (d != "auto" && d != "cpu") throw std::runtime_error("--draft-device must be auto or cpu"); guide_cpu = d == "cpu"; } else if (a == "--draft-sure") so.guide_bar = std::clamp(std::stoi(v()), 1, 99); else if (a == "--draft-most") so.guide_most = std::clamp(std::stoi(v()), 0, 15); else if (a == "--prune") so.thin.w[0] = std::clamp(std::stoi(v()), -1, 100); else if (a == "--merge") so.thin.w[1] = std::clamp(std::stoi(v()), 0, 100); else if (a == "--thin-keep") so.thin.w[5] = std::clamp(std::stoi(v()), 0, 100);
            else if (a == "--merge-first") so.thin.w[2] = 1; else if (a == "--thin-recent") so.thin.w[3] = 1; else if (a == "--thin-even") so.thin.w[4] = 1; else if (a == "--thin-layers") so.thin.layers(v()); else if (a == "--thin-list") thin_list = v(); else if (a == "--vram-try") o.vram_try_gib = std::stod(v()); else if (a == "--keep-gib") so.keep_gib = std::stod(v()); else if (a == "--keep-chats") so.keep_chats = std::stoi(v()); else if (a == "--resume") so.resume = std::stod(v()); else if (a == "--ids") ids = true; else if (a == "--tokenize") only = true; else if (a == "--top") top = true; else if (a == "--trace") trace = true; else if (a == "--score") score = true; else if (a == "--tune") tune = true; else if (a[0] == '-') throw std::runtime_error("unknown option " + a); else if (model.empty()) model = a; else throw std::runtime_error("unexpected argument " + a); }
        if (!loop.empty()) _putenv_s("B4A_LOOP", loop.c_str()); if (!loop_passes.empty()) _putenv_s("B4A_LOOP_PASSES", loop_passes.c_str());  // the module reads these when it loads
        o.kv = kv.c_str(); if (!mtp.empty()) o.mtp = mtp.c_str(); if (o.batch < 0 || o.batch > 8192 || o.batch % 32) throw std::runtime_error("--batch must be a multiple of 32 up to 8192, or 0"); if (!size) size = !mtp.empty() && Gguf(mtp).strs["general.architecture"] == "dflash" ? (Gguf(mtp).arch_int("block_size", 8) > 8 ? 15 : 7) : 3; if (size < 1 || size > 15) throw std::runtime_error("--draft must be 1 to 15"); if (o.mtp && temp > 0) throw std::runtime_error("drafting works with --temp 0 only, so far"); if (model.empty()) { fputs(kUsage, stderr); return 1; }
        if (o.context < 256 || o.context > 1048576) throw std::runtime_error("context must be 256 to 1048576 tokens"); if (o.kv_in_vram && o.kv_in_vram < 256) throw std::runtime_error("--kv-in-vram must be at least 256"); if (o.rope_scale && (o.rope_scale < 1 || o.rope_scale > 8)) throw std::runtime_error("--rope-scale must be 1 to 8"); if (o.reserve_gib < 0.5) throw std::runtime_error("the reserve must be at least 0.5 GiB"); if (top_k < 1 || temp < 0) throw std::runtime_error("bad sampling settings");

        Gguf g(model, only); Tokenizer tok(g); if (tok.find("[MODEL_SETTINGS]") >= 0) prompt = "<s>" + (chat ? "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]" + prompt + "[/INST]" : prompt);  // Mistral
        else if (chat && tok.find("<\xEF\xBD\x9Chy_end:opensource\xEF\xBD\x9C>") >= 0) { auto mark = [](const char* n) { return std::string("<\xEF\xBD\x9C") + n + ":opensource\xEF\xBD\x9C>"; }; prompt = mark("hy_start") + "system" + mark("hy_middle") + mark("reasoning_mode") + "reasoning_effort:high" + mark("hy_end") + mark("hy_start") + "user" + mark("hy_middle") + prompt + mark("hy_end") + mark("hy_start") + "assistant" + mark("hy_middle") + "<think:opensource>"; }  // Hy4
        else if (chat && tok.find("<|role_end|>") >= 0) prompt = "<role>SYSTEM</role>detailed thinking on<|role_end|><role>HUMAN</role>" + prompt + "<|role_end|><role>ASSISTANT</role>\n<think>";  // Ling
        else if (chat) prompt = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n";
        std::vector<int> t = tok.encode(prompt); if (t.empty() && kl.empty() && !serve && !tune) throw std::runtime_error("the prompt is empty"); if (ids || only) { for (int x : t) fprintf(stderr, "%d ", x); fprintf(stderr, "\n"); } if (only) return 0;

        const char* unit = std::getenv("B4A_DEVICE"); const bool cpu_only = unit && std::string(unit) == "cpu"; char exe[4096]; GetModuleFileNameA(nullptr, exe, sizeof exe); const fs::path dir = fs::path(exe).parent_path(), mods = cpu_only ? dir / "modules" / "cpu" : dir / "modules"; const std::string sig = g.signature(); fs::path dll;
        if (fs::exists(mods)) for (auto& e : fs::directory_iterator(mods)) if (e.path().extension() == ".dll" && e.path().stem().string().size() > 17 && e.path().stem().string().substr(e.path().stem().string().size() - 17) == "." + sig) dll = e.path();
        if (dll.empty()) throw std::runtime_error(cpu_only ? "this model cannot run on the processor (no module for it in " + mods.string() + ")" : "no module for this model (signature " + sig + "). Make one with: build_module.bat <name> \"" + model + "\"");
        if (serve) _putenv_s("B4A_SEATS", std::to_string(so.seats).c_str());  // before the module is loaded, as it gets its own copy of these
        HMODULE h = LoadLibraryExA(dll.string().c_str(), nullptr, 0); if (!h) throw std::runtime_error("cannot load " + dll.string() + " (error " + std::to_string(GetLastError()) + ")");
        auto get = reinterpret_cast<const B4aModule* (*)()>(GetProcAddress(h, "b4a_module")); if (!get) throw std::runtime_error(dll.string() + " is not a module"); const B4aModule* M = get(); tell_ahead = reinterpret_cast<void (*)(B4aEngine*, const int*, int)>(reinterpret_cast<void*>(GetProcAddress(h, "b4a_ahead"))); cancel_module = reinterpret_cast<void (*)(bool (*)())>(reinterpret_cast<void*>(GetProcAddress(h, "b4a_cancel"))); thin_module = reinterpret_cast<int (*)(B4aEngine*, const int*)>(reinterpret_cast<void*>(GetProcAddress(h, "b4a_thin"))); hint_module = reinterpret_cast<int (*)(B4aEngine*, const int*, int)>(reinterpret_cast<void*>(GetProcAddress(h, "b4a_hint"))); state_module = reinterpret_cast<int (*)(B4aEngine*, int, const float*, float*, char*, int)>(reinterpret_cast<void*>(GetProcAddress(h, "b4a_state"))); B4aInfo info = M->info(); if (info.api != B4A_API_VERSION || info.signature != sig) throw std::runtime_error(dll.string() + " is out of date; rebuild it");
        if (profile.empty()) { auto p = dir / ".." / "profiles" / (std::string(info.name) + ".bin"); if (fs::exists(p)) profile = p.string(); if (serve) profile = so.learned.begin((dir / ".." / "learned" / (std::string(info.name) + ".bin")).lexically_normal(), profile, learn); if (serve && learn) _putenv_s("B4A_COUNT", "1"); /* also when all experts fit: with a longer context they may not */ } if (!profile.empty()) o.profile = profile.c_str();

        const fs::path tuned = dir / ".." / "tuning" / (std::string(info.name) + ".txt"); if (!tune) b4a::tuning::apply(tuned, info.name);
        char err[1024] = ""; int refused = 0, next = 0;
        if (serve && !mmproj.empty()) {  // before the model, which then takes the VRAM that is left
            if (image_tokens < 16 || image_tokens > 4096) throw std::runtime_error("--image-tokens must be 16 to 4096"); Gguf eyes(mmproj); const bool lfm = eyes.strs["clip.projector_type"] == "lfm3vl" || eyes.strs["clip.vision.projector_type"] == "lfm3vl" || eyes.strs["clip.projector_type"] == "lfm3a" || eyes.strs["clip.audio.projector_type"] == "lfm3a"; const char* name = lfm ? "media_lfm.dll" : "vision_qwen.dll"; HMODULE v = LoadLibraryExA((dir / name).string().c_str(), nullptr, 0); auto f = v ? reinterpret_cast<const B4aVisionModule* (*)()>(GetProcAddress(v, "b4a_vision")) : nullptr; if (!f || f()->api != B4A_VISION_VERSION) throw std::runtime_error(std::string("cannot load bin\\") + name + ": run build_vision.bat"); if (auto s = reinterpret_cast<const B4aSoundModule* (*)()>(reinterpret_cast<void*>(GetProcAddress(v, "b4a_sound"))); s && s()->api == B4A_SOUND_VERSION) so.sounds = s();
            const double a = now(); so.eyes = f(); so.vision = so.eyes->open(mmproj.c_str(), image_tokens, err, sizeof err); if (!so.vision) throw std::runtime_error(std::string("vision encoder: ") + err); int row, cell, extra; uint64_t vram; so.eyes->about(so.vision, &row, &cell, &extra, &vram); if (row != g.arch_int("embedding_length", 0)) throw std::runtime_error("this vision encoder was made for another model: " + mmproj);
            so.image_tokens = image_tokens; fprintf(stderr, "image encoder ready in %.1f s, %.2f GiB\n", now() - a, vram / 1073741824.0);
        }
        std::unique_ptr<Guide> guide; if (serve && !guide_path.empty()) try {  // also before the model
            const double a = now(); Gguf small(guide_path); const std::string mark = "." + small.signature(); fs::path lib; const fs::path at = guide_cpu ? dir / "modules" / "cpu" : mods; if (fs::exists(at)) for (auto& f : fs::directory_iterator(at)) if (f.path().extension() == ".dll" && f.path().stem().string().size() > 17 && f.path().stem().string().substr(f.path().stem().string().size() - 17) == mark) lib = f.path();
            if (lib.empty()) throw std::runtime_error("no module for " + guide_path); if (!hint_module) throw std::runtime_error("this model takes no guesses");
            const char* on = std::getenv("B4A_DEVICE"); const std::string was = on ? on : ""; _putenv_s("B4A_DEVICE", was == "xe" ? "xe" : "arc"); HMODULE s = LoadLibraryExA(lib.string().c_str(), nullptr, 0); if (!s) throw std::runtime_error("cannot load " + lib.string());
            auto module = reinterpret_cast<const B4aModule* (*)()>(reinterpret_cast<void*>(GetProcAddress(s, "b4a_module"))); auto back = reinterpret_cast<int (*)(B4aEngine*, int)>(reinterpret_cast<void*>(GetProcAddress(s, "b4a_back"))); if (!module || !back) throw std::runtime_error(lib.string() + " is out of date; rebuild it");
            guide = std::make_unique<Guide>(module(), small, guide_path, back, tok); _putenv_s("B4A_DEVICE", was.c_str()); so.guide = guide.get();
            fprintf(stderr, "small drafter ready in %.1f s: %s\n", now() - a, guide->about().c_str());
        } catch (std::exception& x) { guide.reset(); so.guide = nullptr; fprintf(stderr, "no small drafter: %s\n", x.what()); }
        sit_module = reinterpret_cast<int (*)(B4aEngine*, int, char*, int)>(reinterpret_cast<void*>(GetProcAddress(h, "b4a_sit"))); crew_module = reinterpret_cast<int (*)(B4aEngine*, const int*, const int*, int, int*, const float**, char*, int)>(reinterpret_cast<void*>(GetProcAddress(h, "b4a_crew"))); auto seats_module = reinterpret_cast<int (*)(B4aEngine*)>(reinterpret_cast<void*>(GetProcAddress(h, "b4a_seats")));
        if (so.seats > 1 && (!serve || !sit_module || !crew_module || !seats_module || crew_module(nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0) < 2)) { fprintf(stderr, "ERROR: this model has one conversation at a time; leave out --seats\n"); return 1; } if (so.seats > 1) o.mtp = nullptr;
        double t0 = now(); B4aEngine* e = M->open(model.c_str(), &o, err, sizeof err, &refused); if (!e) { fprintf(stderr, "%s: %s\n", refused ? "REFUSED" : "ERROR", err); return refused ? 3 : 1; }
        if (so.seats > 1 && seats_module(e) != so.seats) { fprintf(stderr, "ERROR: the module did not make room for %d conversations\n", so.seats); return 1; }
        auto must = [&](int r) { if (r) throw std::runtime_error(err); }; fprintf(stderr, "[%s] ready in %.1f s%s\n[%s] %s\n", info.name, now() - t0, o.profile ? ", experts placed by profile" : "", info.name, M->stats(e));
        if (serve) { so.draft = o.mtp ? size : 0; so.batch = o.batch; so.key = std::string(info.signature) + (std::string(info.arch) == "qwen2" || std::string(info.arch) == "qwen3" ? "k2" /* key_balance.hpp */ : "") + "|" + file_mark(model) + "|" + file_mark(mtp) + "|" + (loop.empty() ? "" : file_mark(loop) + "x" + (loop_passes.empty() ? "2" : loop_passes)) + "|" + kv + (kv.rfind("rq", 0) == 0 && std::getenv("B4A_ROT_TABLE") ? ":" + content_mark(std::getenv("B4A_ROT_TABLE")) : "") + "|" + std::to_string(o.context) + "|" + std::to_string(o.rope_scale); int r = 0; { Server sv(M, e, tok, info.vocab, so); r = sv.run(g, info.name); } guide.reset(); if (so.vision) so.eyes->close(so.vision); M->close(e); return r; }
        if (!kl.empty()) { compare_logits(M, e, info.vocab, kl); if (!save.empty() && M->save_profile(e, save.c_str())) throw std::runtime_error("could not write " + save); M->close(e); return 0; }
        if (tune) { const int r = b4a::tuning::run(M, e, tok, reinterpret_cast<b4a::tuning::Set>(reinterpret_cast<void*>(GetProcAddress(h, "b4a_tune"))), tuned.lexically_normal(), info.name, o.mtp ? size : 0, now); M->close(e); return r; }
        if (const char* ways = std::getenv("B4A_SCORE_WAYS"); score && ways) {  // for checking an engine against itself or a reference: the same text read in several ways, each token's score to the file B4A_SCORE_OUT.
            // 1: one at a time, 4: four at a time, as guesses that are right, b: all but the last 40 in batches first, w: wait until the experts are loaded, A to E: 0, 12, 25, 40 or 60 % of the missing experts to the GPU, p to u: 0, 10, 20, 30, 40, 50 % of the experts are left out (prune.hpp), S: experts stay where they are, F and N: with and without merged launches
            FILE* f = fopen(std::getenv("B4A_SCORE_OUT") ? std::getenv("B4A_SCORE_OUT") : "score.txt", "w"); if (!f) throw std::runtime_error("cannot write the scores"); std::vector<float> l(info.vocab); const int N = int(t.size());
            for (const char* w = ways; *w; w++) { if (*w == 'w') { while (std::string(M->stats(e)).find("still to be read") != std::string::npos) Sleep(1000); continue; } if (*w == 'F' || *w == 'N') { _putenv_s("B4A_FUSE", *w == 'F' ? "1" : "0"); auto set = reinterpret_cast<b4a::tuning::Set>(reinterpret_cast<void*>(GetProcAddress(h, "b4a_tune"))); if (set && set(e, 12, 8)) printf("merged launches %s\n", *w == 'F' ? "on" : "off"); continue; } if (*w == 'S') { auto set = reinterpret_cast<b4a::tuning::Set>(reinterpret_cast<void*>(GetProcAddress(h, "b4a_tune"))); if (set && set(e, 0, 0)) printf("no expert moves any more\n"); continue; } if (*w >= 'p' && *w <= 'u') { const int drop[] = {0, 10, 20, 30, 40, 50}; auto set = reinterpret_cast<b4a::tuning::Set>(reinterpret_cast<void*>(GetProcAddress(h, "b4a_tune"))); if (set && set(e, -100 - drop[*w - 'p'], 0)) printf("%d%% of the experts are left out\n", drop[*w - 'p']); continue; } if (*w >= 'A' && *w <= 'E') { const int split[] = {0, 12, 25, 40, 60}; auto set = reinterpret_cast<b4a::tuning::Set>(reinterpret_cast<void*>(GetProcAddress(h, "b4a_tune"))); if (set && set(e, split[*w - 'A'], 8)) printf("split %d%%\n", split[*w - 'A']); continue; }
                M->reset(e); double sum = 0; int n = 0; const double a = now(); auto one = [&](int i, const float* v) { if (i + 1 >= N) return; const float mx = *std::max_element(v, v + info.vocab); double z = 0; for (int k = 0; k < info.vocab; k++) z += std::exp(double(v[k]) - mx); const double p = v[t[i + 1]] - mx - std::log(z); sum += p; n++; fprintf(f, "%c %d %.4f %d\n", *w, i, p, int(std::max_element(v, v + info.vocab) - v)); };
                int i = 0; if (*w == 'b') for (const int all = (N - 40) / 32 * 32; i < all;) { const int k = std::min(o.batch, all - i); must(M->read(e, &t[i], k, err, sizeof err)); i += k; }
                while (i < N) { const int k = *w == '4' && hint_module ? std::max(0, hint_module(e, &t[i + 1], std::min(3, N - 1 - i))) : 0; if (!k) { must(M->eval(e, &t[i], 1, &next, l.data(), err, sizeof err)); one(i++, l.data()); continue; }
                    int g[16], m = 0; const float* v = nullptr; must(M->propose(e, t[i], k, g, &m, &v, err, sizeof err)); for (int j = 0; j <= m; j++) one(i + j, v + size_t(j) * info.vocab); must(M->accept(e, m + 1, err, sizeof err)); i += m + 1; }
                printf("way %c: %d tokens, mean score %.4f, %.1f s\n", *w, n, sum / n, now() - a); fflush(f); }
            fclose(f); fprintf(stderr, "%s\n", M->stats(e)); M->close(e); return 0; }
        if (score) {  // how well the model foresees this text, a token at a time
            if (so.thin.any()) if (!thin_module || thin_module(e, so.thin.w.data()) < 0) throw std::runtime_error("this model cannot leave out experts");
            if (!thin_list.empty()) {  // KL: how far the probabilities of the next token are from the whole model's
                if (!thin_module) throw std::runtime_error("this model cannot leave out experts"); const size_t V = size_t(info.vocab), N = t.size() - 1; std::vector<float> all(N * V), l(V); FILE* f = fopen(thin_list.c_str(), "r"); if (!f) throw std::runtime_error("cannot open " + thin_list); char line[4096]; bool first = true;
                auto run = [&](const std::string& name) { M->reset(e); double kl = 0, nll = 0; size_t same = 0; const double a = now(); for (size_t i = 0; i < N; i++) { must(M->eval(e, &t[i], 1, &next, l.data(), err, sizeof err)); const float mx = *std::max_element(l.begin(), l.end()); double z = 0; for (float x : l) z += std::exp(double(x) - mx); const float lz = float(mx + std::log(z)); float* w = &all[i * V]; if (first) for (size_t k = 0; k < V; k++) w[k] = l[k] - lz; nll -= l[size_t(t[i + 1])] - lz; double d = 0; size_t top = 0; for (size_t k = 0; k < V; k++) { d += std::exp(double(w[k])) * (w[k] - (l[k] - lz)); if (w[k] > w[top]) top = k; } kl += d; same += int(top) == next; }
                    printf("KL %.4f  same choice %5.1f%%  perplexity %.3f  %4.1f tok/s  | %s\n", kl / N, 100.0 * same / N, std::exp(nll / N), N / (now() - a), name.c_str()); fflush(stdout); first = false; };
                run("the whole model"); while (fgets(line, sizeof line, f)) { std::string s = line; while (!s.empty() && s.back() <= ' ') s.pop_back(); if (s.empty()) continue; if (thin_module(e, Thin::of(s).w.data()) < 0) throw std::runtime_error("cannot leave out experts"); run(s); } fclose(f); M->close(e); return 0; }
            std::vector<float> l(info.vocab); double sum = 0; size_t n = 0, right = 0; const size_t from = std::min<size_t>(32, t.size() / 2); for (size_t i = 0; i + 1 < t.size(); i++) { must(M->eval(e, &t[i], 1, &next, l.data(), err, sizeof err)); if (i < from) continue;
                const double mx = *std::max_element(l.begin(), l.end()); double z = 0; for (float x : l) z += std::exp(double(x) - mx); sum += mx + std::log(z) - l[t[i + 1]]; n++; right += next == t[i + 1]; }
            if (!n) throw std::runtime_error("--score needs a longer text"); printf("%zu tokens scored: perplexity %.3f, the likeliest token was right %.1f%% of the time\n", n, std::exp(sum / n), 100.0 * right / n); M->close(e); return 0; }
        if (trace) { for (size_t i = 0; i < t.size(); i++) { printf("token %zu %d\n", i, t[i]); must(M->trace(e, t[i], err, sizeof err)); } M->close(e); return 0; }

        std::vector<float> logits(temp > 0 || top ? info.vocab : 0); float* L = logits.empty() ? nullptr : logits.data(); std::mt19937 rng(seed); std::vector<int> made; double a = now(); if (fill) must(M->seek(e, fill, fill, err, sizeof err)); if (!load_s.empty()) must(M->session(e, load_s.c_str(), 0, &next, err, sizeof err)); a = now();
        if (spread) { const int P = 8, n_ = int(t.size()); if (n_ < P * 2 || spread <= n_) throw std::runtime_error("--spread needs a longer prompt or a larger distance"); for (int k = 0, at = 0; k < P; k++) { int end = int(int64_t(n_) * (k + 1) / P), where = at + int(int64_t(spread - n_) * k / (P - 1)); if (k) must(M->seek(e, at, where, err, sizeof err)); must(M->eval(e, t.data() + at, end - at, &next, k == P - 1 ? L : nullptr, err, sizeof err)); at = end; } }
        else { if (tell_ahead) tell_ahead(e, t.data(), int(t.size())); must(M->eval(e, t.data(), int(t.size()), &next, L, err, sizeof err)); } double b = now(); int steps = 0; if (top) { std::vector<int> id(logits.size()); std::iota(id.begin(), id.end(), 0); std::partial_sort(id.begin(), id.begin() + 5, id.end(), [&](int x, int y) { return logits[x] > logits[y]; }); for (int i = 0; i < 5; i++) fprintf(stderr, "top %d: %.3f %s\n", i + 1, logits[id[i]], tok.decode(id[i]).c_str()); } if (!save_s.empty()) { must(M->session(e, save_s.c_str(), 1, nullptr, err, sizeof err)); fprintf(stderr, "wrote %s\n", save_s.c_str()); b = now(); } if (!probes.empty()) { fprintf(stderr, "[%s] prompt %zu tokens, %.1f tok/s\n", info.name, t.size(), t.size() / (b - a)); ask_probes(M, e, tok, probes); M->close(e); return 0; }
        if (o.mtp) { for (bool go = !tok.is_end(next) && n > 0; go;) { if (made.empty()) { made.push_back(next); std::string s = tok.decode(next); fwrite(s.data(), 1, s.size(), stdout); } if (int(made.size()) >= n) break;
            int out[16], k = 0; must(M->draft(e, made.back(), size, out, &k, err, sizeof err)); for (int i = 0; i < k && go; i++) { if (tok.is_end(out[i])) go = false; else { made.push_back(out[i]); steps++; std::string s = tok.decode(out[i]); fwrite(s.data(), 1, s.size(), stdout); if (int(made.size()) == n) go = false; } } } }
        else for (; int(made.size()) < n;) { int x = temp > 0 ? sample(logits, temp, top_k, top_p, rng) : next; if (tok.is_end(x) && !std::getenv("B4A_ROUTES")) break; made.push_back(x); std::string s = tok.decode(x); fwrite(s.data(), 1, s.size(), stdout); if (int(made.size()) == n) break; must(M->eval(e, &x, 1, &next, L, err, sizeof err)); steps++; }
        double c = now(); printf("\n"); if (ids) { fprintf(stderr, "generated:"); for (int x : made) fprintf(stderr, " %d", x); fprintf(stderr, "\n"); }
        fprintf(stderr, "[%s] prompt %zu tokens, %.1f tok/s | generated %zu, %.1f tok/s (%.2f ms each)\n[%s] %s\n", info.name, t.size(), t.size() / (b - a), made.size(), steps / std::max(1e-9, c - b), (c - b) * 1e3 / std::max(1, steps), info.name, M->stats(e));
        if (!save.empty()) { if (M->save_profile(e, save.c_str())) throw std::runtime_error("could not write " + save); fprintf(stderr, "wrote %s\n", save.c_str()); } M->close(e); return 0;
    } catch (std::exception& e) { fprintf(stderr, "ERROR: %s\n", e.what()); return 1; }
}
