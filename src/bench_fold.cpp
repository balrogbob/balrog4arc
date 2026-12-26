// Test of the Pack-of-Pups kernels (PTQ1_S experts with transformed inputs) on real experts of a model file.
// Usage: bench_fold model.gguf [--cpu]     --cpu: only what the loader does, without touching the GPU
#include "kernels_fold.hpp"
#include "loader.hpp"
#include <random>
using namespace b4a; constexpr Fmt F = Fmt::PTQ1_S; constexpr int E = 2048, FF = 512;

// The table bytes of a packed row, in natural order, and its 128-weight scales.
static void unpacked(const uint8_t* row, int K, const std::vector<uint32_t>& t, std::vector<float>& w) {
    const int I = K / 512; const auto* pl = reinterpret_cast<const uint32_t*>(row); const uint8_t* hi = row + off_hi<F>(K); w.resize(K);
    for (int i = 0; i < K; i++) { const int sb = i / 32, k = i % 32 / 4, l = sb / I; const uint32_t ix = (pl[(sb % I * 2 + k / 4) * 16 + l] >> (8 * (k & 3)) & 255) | (hi[sb] >> k & 1) << 8; w[i] = float(int8_t(t[ix] >> (8 * (i & 3)))) / kPtqUnit * half_to_float(rd16(row + off_d<F>(K) + i / 128 * 2)); }
}
static std::vector<double> folded(const float* x, int K, const std::vector<float>& s) {
    std::vector<double> v(x, x + K); for (int p = 0; p < K; p += 512) for (int h = 1; h < 512; h *= 2) for (int i = 0; i < 512; i += 2 * h) for (int j = p + i; j < p + i + h; j++) { const double a = v[j], b = v[j + h]; v[j] = a + b; v[j + h] = a - b; }
    for (int i = 0; i < K; i++) v[i] *= s[i] / std::sqrt(512.0); return v;
}
static double far_off(const std::vector<double>& want, const float* got) { double e = 0, n = 0; for (size_t i = 0; i < want.size(); i++) { const double d = got[i] - want[i]; e += d * d; n += want[i] * want[i]; } return std::sqrt(e / (n + 1e-300)); }

int main(int argc, char** argv) try {
    if (argc < 2) { printf("usage: bench_fold model.gguf [--cpu]\n"); return 2; } const bool cpu = argc > 2 && !strcmp(argv[2], "--cpu"); Gguf f(argv[1]); int bad = 0; const auto table = grid_table<F>();
    auto report = [&](const char* what, double err, double most) { const bool ok = err <= most; bad += !ok; printf("%-58s error %.5f  %s\n", what, err, ok ? "PASS" : "FAIL"); };
    constexpr int L = 20, X = 8; const char* names[3] = {"gate", "up", "down"}; const int ids[X] = {0, 7, 31, 100, 128, 200, 254, 255}; const size_t gu = 512 * row_bytes<F>(E), blob = (2 * gu + 2048 * row_bytes<F>(FF) + 63) & ~size_t(63);
    std::vector<std::vector<float>> W[3]; std::vector<uint8_t> packed(blob * X); double worst = 0;
    for (int m = 0; m < 3; m++) { const Tensor& t = f.at("blk." + std::to_string(L) + ".ffn_" + names[m] + "_exps.weight"); if (t.type != 146) throw std::runtime_error("this file's experts are not PTQ1_S"); const int K = m < 2 ? E : FF, N = m < 2 ? FF : E; const size_t rb = file_bytes<F>(K);
        for (int e = 0; e < X; e++) { std::vector<uint8_t> raw(rb * N); f.read(t.offset + ids[e] * raw.size(), raw.data(), raw.size()); W[m].emplace_back(size_t(K) * N); std::vector<float> w; double err = 0, n = 0;
            for (int r = 0; r < N; r++) { float* o = W[m][e].data() + size_t(r) * K; ptq_row(raw.data() + r * rb, K, o); uint8_t* p = packed.data() + e * blob + m * gu + size_t(r) * row_bytes<F>(K); repack_row<F>(raw.data() + r * rb, p, K); unpacked(p, K, table, w); for (int i = 0; i < K; i++) { err += double(w[i] - o[i]) * (w[i] - o[i]); n += double(o[i]) * o[i]; } }
            worst = std::max(worst, std::sqrt(err / n)); } }
    report("packing and the byte table against the exact weights", worst, 0.01); if (cpu) return bad;

    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}}; check_device(q.get_device()); printf("%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    std::vector<void*> own; auto dev = [&]<class T>(T*, size_t n) { T* p = sycl::malloc_device<T>(n, q); if (!p) throw std::runtime_error("no VRAM"); q.memset(p, 0, n * sizeof(T)); own.push_back(p); return p; }; auto up = [&]<class T>(const std::vector<T>& v) { T* p = dev((T*)nullptr, v.size()); q.memcpy(p, v.data(), v.size() * sizeof(T)).wait(); return p; };
    std::map<int, std::vector<float>> signs; { auto &sw = f.int_arrays.at("prism.hadamard.sign_widths"), &sv = f.int_arrays.at("prism.hadamard.sign_values"); size_t at = 0; for (int64_t w : sw) for (int64_t i = 0; i < w; i++) signs[int(w)].push_back(float(sv.at(at++))); }
    constexpr int N = 32, S = N * 8; std::mt19937 rng(1); std::normal_distribution<float> g; std::vector<float> x(size_t(N) * E); for (auto& v : x) v = g(rng) * 0.5f; float *GX = up(x), *S0 = up(signs.at(E)), *S1 = up(signs.at(FF)); uint32_t* tab = up(table);

    // The transform alone, in both layouts.
    ActK A{dev((uint32_t*)nullptr, N * E / 4), dev((float*)nullptr, N * E / 32), nullptr}; ActB B{dev((uint8_t*)nullptr, N * E), dev((float*)nullptr, N * E / 16)}; fold<E>(q, GX, 0, N, S0, A); fold<E>(q, GX, 0, N, S0, B); q.wait_and_throw();
    std::vector<uint32_t> aq(N * E / 4); std::vector<float> ad(N * E / 32), bs(N * E / 16); std::vector<int8_t> bq(N * E); q.memcpy(aq.data(), A.q, N * E); q.memcpy(ad.data(), A.d, ad.size() * 4); q.memcpy(bq.data(), B.q, bq.size()); q.memcpy(bs.data(), B.s, bs.size() * 4).wait_and_throw();
    std::vector<std::vector<double>> want; double ek = 0, eb = 0, es_ = 0; for (int t = 0; t < N; t++) { want.push_back(folded(&x[size_t(t) * E], E, signs.at(E))); std::vector<float> k(E), b(E);
        for (int i = 0; i < E; i++) { const int sb = i / 32, l = sb / 4, j = sb % 4, w = i % 32 / 4, p = j * 16 + l; k[i] = float(int8_t(aq[t * 512 + (j * 8 + w) * 16 + l] >> (8 * (i & 3)))) * ad[t * 64 + p]; b[i] = float(bq[size_t(t / 8) * E * 8 + t % 8 * 4 + p * 256 + w * 32 + (i & 3)]) * bs[t / 8 * (E / 2) + t % 8 + p * 16]; }
        for (int p = 0; p < 64; p++) { double sum = 0; for (int i = 0; i < 32; i++) sum += b[(p % 16 * 4 + p / 16) * 32 + i]; es_ = std::max(es_, std::fabs(sum - bs[t / 8 * (E / 2) + t % 8 + p * 16 + 8])); } ek = std::max(ek, far_off(want[t], k.data())); eb = std::max(eb, far_off(want[t], b.data())); }
    report("transformed input, layout of short passes", ek, 0.01); report("transformed input, layout of batches", eb, 0.01); report("sums of its bytes", es_, 0.01);

    // All of it on N tokens that each use the same 8 experts: exact weights in double precision against both paths.
    std::vector<std::vector<double>> y(N, std::vector<double>(E)); std::vector<float> wt(S); for (auto& v : wt) v = 0.05f + 0.1f * std::fabs(g(rng));
    parallel_for(N, [&](int t) { for (int e = 0; e < X; e++) { std::vector<float> h(FF); for (int r = 0; r < FF; r++) { double a = 0, u = 0; for (int i = 0; i < E; i++) { a += W[0][e][size_t(r) * E + i] * want[t][i]; u += W[1][e][size_t(r) * E + i] * want[t][i]; } h[r] = float(a / (1 + std::exp(-a)) * u); }
        const auto v = folded(h.data(), FF, signs.at(FF)); for (int r = 0; r < E; r++) { double a = 0; for (int i = 0; i < FF; i++) a += W[2][e][size_t(r) * FF + i] * v[i]; y[t][r] += wt[t * 8 + e] * a; } } }, 8);
    uint8_t* PK = up(packed); std::vector<uint8_t*> ptr; for (int e = 0; e < X; e++) ptr.push_back(PK + e * blob); auto** P = up(ptr); std::vector<int> id(S); std::vector<uint32_t> ent; std::vector<Job> job; for (int i = 0; i < S; i++) id[i] = i % 8; for (int e = 0; e < X; e++) { job.push_back({PK + e * blob, e * N, N}); for (int t = 0; t < N; t++) ent.push_back(uint32_t(t * 8 + e)); }
    int* ID = up(id); float *WT = up(wt), *Y = dev((float*)nullptr, N * E); half *HR = dev((half*)nullptr, S * FF), *YE = dev((half*)nullptr, size_t(S) * E); ActK H{dev((uint32_t*)nullptr, S * FF / 4), dev((float*)nullptr, S * FF / 32), nullptr}; ActB AE{dev((uint8_t*)nullptr, S * E), dev((float*)nullptr, S * E / 16)}, HB{dev((uint8_t*)nullptr, S * FF), dev((float*)nullptr, S * FF / 16)}; auto* EN = up(ent); auto* J = up(job); std::vector<float> out(N * E);
    auto check = [&](const char* what) { q.memcpy(out.data(), Y, out.size() * 4).wait_and_throw(); double e = 0; for (int t = 0; t < N; t++) e = std::max(e, far_off(y[t], &out[size_t(t) * E])); report(what, e, 0.025); q.fill(Y, 0.0f, N * E).wait(); };
    auto small = [&]<int T> { for (int t = 0; t < N; t += T) { const ActK a = A.at(t, E); moe_gate_up<F, false, T, true>(q, P, ID + t * 8, {a.q, a.d}, {H.q, H.d}, tab, HR); fold<FF>(q, HR, 0, T * 8, S1, H); moe_down<F, false, 2, T>(q, P, ID + t * 8, WT + t * 8, 2 * gu, {H.q, H.d}, Y + size_t(t) * E, tab); } };
    small.operator()<1>(); check("experts, one token at a time"); small.operator()<8>(); check("experts, eight tokens at a time");
    auto batch = [&] { collect<8>(q, EN, S, B, AE); gate_up_batch<F>(q, J, X, AE, HR, tab); fold<FF>(q, HR, 0, S, S1, HB); down_batch<F>(q, J, X, EN, WT, 2 * gu, HB, YE, tab); sum_batch<8>(q, YE, N, Y); }; batch(); check("experts, a batch of 32 tokens");
    auto time = [&](const char* what, int n, auto&& fn) { q.wait(); const double t = Model::secs(); for (int i = 0; i < n; i++) fn(); q.wait_and_throw(); printf("%-58s %.1f us\n", what, (Model::secs() - t) / n * 1e6); };
    time("one token: both transforms", 500, [&] { fold<E>(q, GX, 0, 1, S0, A); fold<FF>(q, HR, 0, 8, S1, H); }); time("one token: gate and up", 500, [&] { moe_gate_up<F, false, 1, true>(q, P, ID, {A.q, A.d}, {H.q, H.d}, tab, HR); }); time("one token: down", 500, [&] { moe_down<F, false, 2, 1>(q, P, ID, WT, 2 * gu, {H.q, H.d}, Y, tab); });
    for (auto* p : own) sycl::free(p, q); printf(bad ? "%d checks FAILED\n" : "all checks passed\n", bad); return bad;
} catch (const std::exception& e) { printf("error: %s\n", e.what()); return 1; }
