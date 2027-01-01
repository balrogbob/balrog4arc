// Compares every stage of Anima with the reference on the processor (fp32). Usage: test_anima FOLDER_OF_NUMBERS MODEL ENCODER VAE QWEN_TOKENIZER T5_TOKENIZER.json [int8|fp16] [speed]
#include <cstdio>
#include "engine_anima.hpp"
#include "tokens_t5.hpp"
#include "token_files.hpp"
#include "vae_qwen_image.hpp"
#include "sample_moss.hpp"
using namespace b4a;
template <class T> static std::vector<T> load(const std::string& p) { std::ifstream f(p, std::ios::binary); if (!f) throw std::runtime_error("cannot read " + p); std::string s((std::istreambuf_iterator<char>(f)), {}); std::vector<T> v(s.size() / sizeof(T)); std::memcpy(v.data(), s.data(), v.size() * sizeof(T)); return v; }
static double off(const char* what, const std::vector<float>& a, const std::vector<float>& b) { if (a.size() != b.size()) { printf("%-28s %zu values, not %zu\n", what, a.size(), b.size()); return 9; } double d = 0, s = 0, m = 0; for (size_t i = 0; i < a.size(); i++) { const double e = double(a[i]) - b[i]; d += e * e; s += double(b[i]) * b[i]; m = std::max(m, std::fabs(e)); } printf("%-28s off by %.4f %% (largest single difference %.4f)\n", what, 100 * std::sqrt(d / s), m); fflush(stdout); return std::sqrt(d / s); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int c, char** v) try {
    if (c < 8) return 2; const std::string d = std::string(v[1]) + "/"; const bool wide = std::string(v[7]) == "fp16"; std::thread([] { std::this_thread::sleep_for(std::chrono::seconds(100)); fputs("stopped: over the time limit\n", stderr); std::_Exit(3); }).detach();
    std::ifstream pf(d + "prompt.txt", std::ios::binary); std::string prompt((std::istreambuf_iterator<char>(pf)), {}); double t0 = now(); anima::T5Tokens t5(v[6]); moss::TokenFiles tf(v[5]); Tokenizer words(tf); const auto ids = words.encode(prompt), ids5 = t5.encode(prompt);
    printf("tokens: Qwen %s, T5 %s, %.2f s\n", ids == load<int>(d + "r_qwen.bin") ? "the same" : "DIFFERENT", ids5 == load<int>(d + "r_t5.bin") ? "the same" : "DIFFERENT", now() - t0); fflush(stdout);
    auto q = moss::open_unit(); { t0 = now(); moss::Memory none(q); ace::Room room(q, 512); ace::Reader reader(q, v[3]); off("Qwen3's rows", reader.run(room, ids), load<float>(d + "r_h.bin")); printf("  %.2f s with loading\n", now() - t0); }
    { t0 = now(); anima::Decoder dec(q, v[4]); auto o = load<float>(d + "vae_out.bin"), x = load<float>(d + "vae_in.bin"); const size_t P = o.size() / 3; std::vector<float> want(o.size()); for (size_t i = 0; i < P; i++) for (int k = 0; k < 3; k++) want[i * 3 + k] = o[k * P + i] * 0.5f + 0.5f; printf("decoder loaded, %.2f s\n", now() - t0); auto got = dec.values(x.data(), 32, 48); for (auto& g : got) g = std::clamp(g, 0.0f, 1.0f); off("decoder", got, want); }
    t0 = now(); anima::Engine e(q, v[2], 4096, wide); printf("model loaded in %.1f s, %.2f GiB\n", now() - t0, double(e.vram()) / (1 << 30)); fflush(stdout); t0 = now(); anima::Adapter ad(e.file()); printf("adapter loaded in %.2f s\n", now() - t0); t0 = now(); off("text adapter", ad.run(load<float>(d + "r_h.bin"), ids5), load<float>(d + "r_text.bin")); printf("  %.2f s\n", now() - t0);
    t0 = now(); auto p = e.prompt(load<float>(d + "r_text.bin")); e.size(32, 32); e.times({0.7f}); printf("prompt and times %.3f s\n", now() - t0); const auto x = load<float>(d + "r_x.bin"); std::vector<float> o(x.size());
    for (int i : {0, 1, 13, 27}) { e.watch = i; e.step(x.data(), p, 0, o.data()); off(("behind block " + std::to_string(i)).c_str(), e.seen, load<float>(d + "r_b" + std::to_string(i) + ".bin")); } off("the step", o, load<float>(d + "r_v.bin")); e.watch = -1;
    if (c > 8) { e.size(64, 64); std::vector<float> big(16 * 128 * 128), b2(big.size()); moss::Noise(1).fill(big); e.step(big.data(), p, 0, b2.data()); t0 = now(); for (int i = 0; i < 4; i++) e.step(big.data(), p, 0, b2.data()); printf("1024 x 1024: %.3f s per pass\n", (now() - t0) / 4); } return 0;
} catch (const std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
