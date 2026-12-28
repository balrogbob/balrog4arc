// Checks blend_moss.hpp on the processor, without a graphics card.
// Usage: test_blend FOLDER                    With small files that it writes there itself
//        test_blend FOLDER FILE1 FILE2        Then also with two image models: blends all their matrices as loading does, and says how long that takes
#include <chrono>
#include <cstdio>
#include <random>
#include "blend_moss.hpp"
using namespace b4a; using namespace b4a::moss;
static int bad = 0;
static void check(const char* what, bool ok) { printf("%s: %s\n", ok ? "ok" : "WRONG", what); bad += !ok; }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
constexpr size_t N = 64, K = 256;
struct Made { std::vector<int8_t> w; std::vector<float> scale, norm; };
// One int8 matrix with its scales and one norm, in fp32 or bf16.
static Made write(const std::string& path, unsigned seed, const std::string& prefix, bool half, size_t rows = N, const char* norm = "norm1") {
    std::mt19937 r(seed); Made m; m.w.resize(rows * K); for (auto& v : m.w) v = int8_t(int(r() % 255) - 127); for (size_t i = 0; i < rows; i++) { m.scale.push_back(0.0001f * float(1 + r() % 100)); m.w[i * K + r() % K] = 127; }
    for (size_t i = 0; i < K; i++) { float v = float(int(r() % 2000) - 1000) / 512; if (half) { uint32_t u; std::memcpy(&u, &v, 4); u &= 0xffff0000u; std::memcpy(&v, &u, 4); } m.norm.push_back(v); }
    std::vector<uint16_t> h; if (half) for (float v : m.norm) { uint32_t u; std::memcpy(&u, &v, 4); h.push_back(uint16_t(u >> 16)); } const size_t a = m.w.size(), b = a + rows * 4, c = b + K * (half ? 2 : 4); char s[900];
    const int n = snprintf(s, sizeof s, "{\"%slayers.0.proj.o.weight\":{\"dtype\":\"I8\",\"shape\":[%zu,%zu],\"data_offsets\":[0,%zu]},\"%slayers.0.proj.o.weight_scale\":{\"dtype\":\"F32\",\"shape\":[%zu,1],\"data_offsets\":[%zu,%zu]},\"%slayers.0.%s.weight\":{\"dtype\":\"%s\",\"shape\":[%zu],\"data_offsets\":[%zu,%zu]},\"%sshared_block_modulation.weight\":{\"dtype\":\"F32\",\"shape\":[0,1],\"data_offsets\":[0,0]}}",
        prefix.c_str(), rows, K, a, prefix.c_str(), rows, a, b, prefix.c_str(), norm, half ? "BF16" : "F32", K, b, c, prefix.c_str());
    std::ofstream o(path, std::ios::binary); const uint64_t size = uint64_t(n); o.write(reinterpret_cast<const char*>(&size), 8); o.write(s, n); o.write(reinterpret_cast<const char*>(m.w.data()), std::streamsize(a)); o.write(reinterpret_cast<const char*>(m.scale.data()), std::streamsize(rows * 4));
    if (half) o.write(reinterpret_cast<const char*>(h.data()), std::streamsize(K * 2)); else o.write(reinterpret_cast<const char*>(m.norm.data()), std::streamsize(K * 4)); return m;
}
// Row by row of the file, whatever the order in Packed.
static float value(const Packed& p, size_t n, size_t k, size_t rows, size_t cols, bool pairs) { size_t at = 0; while (source_row(at, rows, pairs) != n) at++; return float(p.w[at / 8 * 8 * cols + k / 32 * 256 + k % 32 / 4 * 32 + at % 8 * 4 + k % 4]) * p.scale[at]; }
template <class F> static std::string refused(F&& f) { try { f(); } catch (const std::exception& e) { return e.what(); } return ""; }
int main(int argc, char** argv) try {
    if (argc < 2) { puts("test_blend FOLDER [FILE1 FILE2]"); return 2; } const std::string d = std::string(argv[1]) + "/", name = "layers.0.proj.o";
    const auto a = write(d + "a.safetensors", 1, "", false), b = write(d + "b.safetensors", 2, "model.diffusion_model.", true); write(d + "wide.safetensors", 3, "", false, 2 * N); write(d + "other.safetensors", 4, "", false, N, "norm2");
    for (float share : {0.3f, 0.5f, 0.7f}) for (bool pairs : {false, true}) { const Weights w(d + "a.safetensors", d + "b.safetensors", share); const auto p = load_matrix(w, name, N, K, pairs); bool ok = true, full = true;
        for (size_t n = 0; n < N; n++) { float top = 0, scale = 0; for (size_t at = 0; at < N; at++) if (source_row(at, N, pairs) == n) scale = p.scale[at];
            for (size_t k = 0; k < K; k++) { const float want = float(a.w[n * K + k]) * a.scale[n] * (1 - share) + float(b.w[n * K + k]) * b.scale[n] * share; ok &= std::fabs(value(p, n, k, N, K, pairs) - want) <= scale * 0.5001f; top = std::max(top, std::fabs(want)); } full &= std::fabs(top / 127 - scale) < 1e-6f * top; }
        const auto v = w.floats("layers.0.norm1.weight"); for (size_t i = 0; i < K; i++) ok &= std::fabs(v[i] - (a.norm[i] * (1 - share) + b.norm[i] * share)) < 1e-6f;
        char s[90]; snprintf(s, sizeof s, "share %.1f%s is the weighted sum, within half a step of int8", share, pairs ? ", gated rows" : ""); check(s, ok && full); }
    { const Weights w(d + "a.safetensors", d + "a.safetensors", 0.5f), one(d + "a.safetensors"); const auto p = load_matrix(w, name, N, K), q = load_matrix(one, name, N, K), raw = pack(a.w.data(), a.scale.data(), N, K, false); bool same = p.w == q.w && w.floats("layers.0.norm1.weight") == a.norm; for (size_t i = 0; i < N; i++) same &= std::fabs(p.scale[i] / q.scale[i] - 1) < 1e-6f;
        check("half of a file and half of itself change nothing", same); check("one file alone is read bit for bit as before", q.w == raw.w && q.scale == raw.scale && one.floats("layers.0.norm1.weight") == a.norm); }
    { std::string s = refused([&] { Weights(d + "a.safetensors", d + "wide.safetensors", 0.5f); }); printf("   %s\n", s.c_str()); check("other shapes are refused by name", s.find(name + ".weight is 64 x 256 I8 in one and 128 x 256 I8") != std::string::npos);
        s = refused([&] { Weights(d + "a.safetensors", d + "other.safetensors", 0.5f); }); printf("   %s\n", s.c_str()); check("a missing matrix is refused by name", s.find("the second one has no layers.0.norm1.weight") != std::string::npos); check("a share of 1 needs no blend", !refused([&] { Weights(d + "a.safetensors", d + "b.safetensors", 1.0f); }).empty()); }
    if (argc > 3) { double t = now(); const Weights w(argv[2], argv[3], 0.5f); size_t bytes = 0, big = 0; double off = 0, all = 0; for (auto& [key, x] : w.tensors) { if (key.compare(0, w.prefix.size(), w.prefix)) continue; const std::string n = key.substr(w.prefix.size()); if (n.rfind("layers.", 0) || n.size() < 7 || n.compare(n.size() - 7, 7, ".weight")) continue; if (x.type != "I8") { w.floats(n); continue; }
            const std::string m = n.substr(0, n.size() - 7); const auto p = load_matrix(w, m, x.dims[0], x.dims[1]); bytes += x.bytes; if (big++ % 40) continue; const double t0 = now(); const auto u = read_matrix(w, m, x.dims[0], x.dims[1]), v = read_matrix(*w.second(), m, x.dims[0], x.dims[1]);
            for (size_t r = 0; r < x.dims[0]; r += 97) for (size_t k = 0; k < x.dims[1]; k++) { const double want = 0.5 * u.w[r * x.dims[1] + k] * u.scale[r] + 0.5 * v.w[r * x.dims[1] + k] * v.scale[r], e = value(p, r, k, x.dims[0], x.dims[1], false) - want; off += e * e; all += want * want; } t += now() - t0; }
        printf("blended %zu matrices, %.2f GiB, in %.1f s; rounding error %.3f %%\n", big, double(bytes) / (1 << 30), now() - t, 100 * std::sqrt(off / all)); check("the two image models blend", big == 168 && off / all < 4e-4);  // about 1 % is what int8 rows of rotated weights always have
        t = now(); for (auto& [key, x] : w.tensors) if (x.type == "I8" && !key.compare(0, w.prefix.size(), w.prefix)) read_matrix(w, key.substr(w.prefix.size(), key.size() - w.prefix.size() - 7), x.dims[0], x.dims[1]); printf("of that, only reading one file: %.1f s\n", now() - t);
        const SafeTensors& one = w; t = now(); for (auto& [key, x] : w.tensors) if (x.type == "I8" && !key.compare(0, w.prefix.size(), w.prefix)) load_matrix(one, key.substr(w.prefix.size(), key.size() - w.prefix.size() - 7), x.dims[0], x.dims[1]); printf("one file alone, without a blend: %.1f s\n", now() - t); }
    puts(bad ? "FAILED" : "all right"); return bad ? 1 : 0;
} catch (const std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
