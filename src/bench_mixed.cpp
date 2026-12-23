// Mixed-format kernels: correctness against the CPU decoders on real matrices from a GGUF, then speed on matrices of a 27B model's shapes.
// Usage: bench_mixed model.gguf [more.gguf] [--speed | --quick | --head]
#include "kernels_mixed.hpp"
#include "loader.hpp"
#include <random>
using namespace b4a;
static double now() { using c = std::chrono::steady_clock; return std::chrono::duration<double>(c::now().time_since_epoch()).count(); }
static int fails = 0;

template <class T> T* dev(sycl::queue& q, size_t n) { T* p = sycl::malloc_device<T>(n, q); if (!p) throw std::runtime_error("allocation failed"); return p; }
static ActM act(sycl::queue& q, int n, int K) { n = (n + 7) / 8 * 8; return {dev<int8_t>(q, size_t(n) * K), dev<float>(q, size_t(n) * K / 128), dev<float>(q, size_t(n) * K / 16)}; }
template <int K> void quant(sycl::queue& q, int n, const float* x, ActM o) { mixed_input<K>(q, n, o, [=](const sycl::sub_group& sg, size_t i) { return blk1(sg, x + i); }); }
static void quant(sycl::queue& q, int K, int n, const float* x, ActM o) { if (K == 4096) quant<4096>(q, n, x, o); else if (K == 5120) quant<5120>(q, n, x, o); else if (K == 6144) quant<6144>(q, n, x, o); else if (K == 12288) quant<12288>(q, n, x, o); else if (K == 17408) quant<17408>(q, n, x, o); else if (K == 768) quant<768>(q, n, x, o); else if (K == 1536) quant<1536>(q, n, x, o); else if (K == 2560) quant<2560>(q, n, x, o); else if (K == 3072) quant<3072>(q, n, x, o); else throw std::runtime_error("width"); }

static const void* table(sycl::queue& q, uint32_t type) {
    static std::map<uint32_t, const void*> t; if (t.count(type)) return t[type]; const void* r = nullptr;
    if (auto v = m_table_data(type); !v.empty()) { auto* p = dev<uint8_t>(q, v.size()); q.memcpy(p, v.data(), v.size()).wait(); r = p; } return t[type] = r;
}
template <MFmt F> void run(sycl::queue& q, int T, const uint8_t* w, int N, int K, int S, ActM a, float* y) {
    const void* tab = table(q, MTr<F>::type); if (T == 1) mixed_mv<F, 1>(q, w, N, K, S, a, y, tab); else if (T == 2) mixed_mv<F, 2>(q, w, N, K, S, a, y, tab); else if (T == 4) mixed_mv<F, 4>(q, w, N, K, S, a, y, tab); else if (T == 8) mixed_mv<F, 8>(q, w, N, K, S, a, y, tab); else mixed_batch<F>(q, w, N, K, a, T, y, tab);
}

static void check(sycl::queue& q, Gguf& f, const std::string& name, const Tensor& t) {
    const int K = int(t.dims[0]), N = int(std::min<uint64_t>(t.dims[1], 1030)), TN = 32; const size_t rb = t.bytes / t.dims[1]; std::vector<uint8_t> src(N * rb); f.read(t.offset + (t.dims[1] - N) * rb, src.data(), src.size());
    std::mt19937 r(K); std::normal_distribution<float> g(0, 1); std::vector<float> x(size_t(K) * TN); for (size_t i = 0; i < x.size(); i++) x[i] = g(r) * float(1 + i / 32 % 5); float* dx = dev<float>(q, x.size()); q.memcpy(dx, x.data(), x.size() * 4).wait(); ActM a = act(q, TN, K); quant(q, K, TN, dx, a); q.wait_and_throw();
    std::vector<double> xq(x.size()); int bad = 0; for (int tk = 0; tk < TN; tk++) for (int b = 0; b < K / 128; b++) { float m = 0; for (int i = 0; i < 128; i++) m = std::max(m, std::fabs(x[size_t(tk) * K + b * 128 + i])); const float d = m / 127; for (int i = 0; i < 128; i++) xq[size_t(tk) * K + b * 128 + i] = double(d) * std::rint(x[size_t(tk) * K + b * 128 + i] * (127.0f / m)); }
    std::vector<float> W(size_t(N) * K); for (int n = 0; n < N; n++) any_row(t.type, src.data() + n * rb, K, &W[size_t(n) * K]); std::vector<double> want(size_t(TN) * N); double rms = 0;
    parallel_for(N, [&](int n) { for (int tk = 0; tk < TN; tk++) { double s = 0; for (int i = 0; i < K; i++) s += double(W[size_t(n) * K + i]) * xq[size_t(tk) * K + i]; want[size_t(tk) * N + n] = s; } }); for (double v : want) rms += v * v; rms = std::sqrt(rms / double(want.size()));
    const bool ok = with_mfmt(t.type, [&]<MFmt F> { std::vector<uint8_t> p(m_bytes<F>(N, K)); for (int n = 0; n < N; n++) for (int u = 0; u < K / 256; u++) m_pack<F>(src.data() + n * rb + u * (rb / (K / 256)), p.data() + (size_t(n / 16) * (K / 256) + u) * m_unit<F>(), n % 16); uint8_t* w = dev<uint8_t>(q, p.size()); q.memcpy(w, p.data(), p.size()).wait(); float* y = dev<float>(q, size_t(TN) * N + 64); std::vector<float> got(size_t(TN) * N); double worst = 0;
        for (int T : {1, 2, 4, 8, 32}) for (int S : {1, K / 256 % 4 ? 0 : 4, K / 256 % 3 ? 0 : 3}) { if (S == 0 || (T == 32 && S > 1)) continue; q.fill(y, -99.0f, size_t(TN) * N + 64).wait(); run<F>(q, T, w, N, K, S, a, y); q.wait_and_throw(); q.memcpy(got.data(), y, size_t(T) * N * 4).wait(); double e = 0; for (size_t i = 0; i < size_t(T) * N; i++) e = std::max(e, std::fabs(got[i] - want[i]) / rms); float past; q.memcpy(&past, y + size_t(T) * N, 4).wait(); if (!(e < 2e-3) || past != -99.0f) { printf("   T %d S %d: off by %.4f of the rms%s\n", T, S, e, past != -99.0f ? ", wrote past the end" : ""); bad++; } worst = std::max(worst, e); }
        printf("%-9s %-30s %d x %d: worst %.6f %s\n", MTr<F>::name, name.c_str(), K, N, worst, bad ? "WRONG" : "ok"); sycl::free(w, q); sycl::free(y, q); });
    if (!ok) { std::vector<uint8_t> q8(size_t(K) / 32 * 34); std::vector<float> back(K); double e = 0, p = 0; for (int n = 0; n < N; n++) { to_q8(&W[size_t(n) * K], K, q8.data()); any_row(8, q8.data(), K, back.data()); for (int i = 0; i < K; i++) { const double d = back[i] - W[size_t(n) * K + i]; e += d * d; p += double(W[size_t(n) * K + i]) * W[size_t(n) * K + i]; } } printf("type %-4u %-30s as Q8_0: relative error %.5f\n", t.type, name.c_str(), std::sqrt(e / p)); bad += std::sqrt(e / p) > 0.01; }
    fails += bad; sycl::free(dx, q); sycl::free(a.q, q); sycl::free(a.d, q); sycl::free(a.s, q); fflush(stdout);
}
static void quick(sycl::queue& q) {  // the cases that make up most of a 27B model, twice, so that a change of clock shows
    const size_t room = 1 * GiB; uint8_t* pool = dev<uint8_t>(q, room); q.fill(reinterpret_cast<uint32_t*>(pool), 0x11213141u, room / 4).wait(); float *y = dev<float>(q, size_t(512) * 17408), *x = dev<float>(q, size_t(512) * 17408); q.fill(x, 1.0f, size_t(512) * 17408).wait();
    for (int pass = 0; pass < 2; pass++) for (uint32_t type : {21u, 18u, 23u, 12u}) with_mfmt(type, [&]<MFmt F> { printf("%-8s", MTr<F>::name); for (auto [K, N] : {std::pair{5120, 17408}, {17408, 5120}}) { ActM a = act(q, 512, K); quant(q, K, 512, x, a); q.wait(); const size_t b = m_bytes<F>(N, K); const int copies = int(std::min<size_t>(room / b, 12)); printf(" | %dx%d", K, N);
        for (int T : {1, 8, 512}) { double t = 0; for (int i = 0; i < 2; i++) { t = now(); for (int c = 0; c < copies; c++) run<F>(q, T, pool + c * b, N, K, mixed_split(K, N), a, y); q.wait_and_throw(); t = (now() - t) / copies; } if (T == 512) printf(" T512 %.1f Tmac/s", 512.0 * K * N / t / 1e12); else printf(" T%d %.0f GB/s", T, double(b) / t / 1e9); } sycl::free(a.q, q); sycl::free(a.d, q); sycl::free(a.s, q); } printf("\n"); fflush(stdout); });
}
static void head(sycl::queue& q) {  // the output matrix, by how many threads share 16 rows
    const size_t room = 1 * GiB; uint8_t* pool = dev<uint8_t>(q, room); q.fill(reinterpret_cast<uint32_t*>(pool), 0x11213141u, room / 4).wait(); float *y = dev<float>(q, size_t(8) * 248320), *x = dev<float>(q, size_t(8) * 5120); q.fill(x, 1.0f, size_t(8) * 5120).wait();
    ActM a = act(q, 8, 5120); quant(q, 5120, 8, x, a); q.wait();
    for (auto [type, N] : {std::pair{14u, 129006}, {12u, 248320}, {12u, 129024}, {12u, 65536}}) with_mfmt(type, [&]<MFmt F> { const size_t b = m_bytes<F>(N, 5120); if (b > room) return; printf("%-5s 5120x%d (%.2f GB)", MTr<F>::name, N, b / 1e9);
        for (int T : {1, 8}) for (int s : {1, 2, 4, 5, 10}) { double t = 1e9; for (int i = 0; i < 5; i++) { const double t0 = now(); run<F>(q, T, pool, N, 5120, s, a, y); q.wait_and_throw(); t = std::min(t, now() - t0); } printf(" | T%d split %d: %.2f ms", T, s, t * 1e3); } printf("\n"); });
}
static void speed(sycl::queue& q) {
    const size_t room = 2 * GiB; uint8_t* pool = dev<uint8_t>(q, room); q.fill(reinterpret_cast<uint32_t*>(pool), 0x11213141u, room / 4).wait(); float* y = dev<float>(q, size_t(512) * 17408); struct Shape { int K, N; }; float* x = dev<float>(q, size_t(512) * 17408); q.fill(x, 1.0f, size_t(512) * 17408).wait();
    for (uint32_t type : {21u, 18u, 23u, 12u, 16u, 17u, 22u, 10u, 11u, 13u, 14u, 8u}) with_mfmt(type, [&]<MFmt F> { printf("%-8s", MTr<F>::name);
        for (Shape s : {Shape{5120, 17408}, {17408, 5120}, {5120, 10240}, {6144, 5120}, {5120, 1024}}) { ActM a = act(q, 512, s.K); quant(q, s.K, 512, x, a); q.wait(); const size_t b = m_bytes<F>(s.N, s.K); const int copies = int(std::min<size_t>(room / b, 12)); printf(" | %dx%d", s.K, s.N);
            auto time = [&](int T, int S) { auto go = [&] { for (int i = 0; i < copies; i++) run<F>(q, T, pool + i * b, s.N, s.K, S, a, y); q.wait_and_throw(); }; go(); const double t = now(); go(); return (now() - t) / copies; };
            for (int T : {1, 8}) { double best = 1e9; int bs = 0; for (int S = 1; S <= 32; S++) if (s.K / 256 % S == 0 && size_t(s.N / 16) * S <= 9000) { const double t = time(T, S); if (t < best) best = t, bs = S; } printf(" T%d %.0f GB/s S%d (auto %d: %.0f)", T, double(b) / best / 1e9, bs, mixed_split(s.K, s.N), double(b) / time(T, mixed_split(s.K, s.N)) / 1e9); }
            const double tb = time(512, 1); printf(" T512 %.1f Tmac/s", 512.0 * s.K * s.N / tb / 1e12); sycl::free(a.q, q); sycl::free(a.d, q); sycl::free(a.s, q); } printf("\n"); fflush(stdout); });
}
int main(int argc, char** argv) try {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{}); printf("%s\n", q.get_device().get_info<sycl::info::device::name>().c_str()); check_device(q.get_device()); bool fast = false, brief = false, heads = false;
    for (int i = 1; i < argc; i++) { if (std::string(argv[i]) == "--speed") { fast = true; continue; } if (std::string(argv[i]) == "--quick") { brief = true; continue; } if (std::string(argv[i]) == "--head") { heads = true; continue; } Gguf f(argv[i]); std::set<std::pair<uint32_t, uint64_t>> seen;
        for (auto& [n, t] : f.tensors) if (t.dims.size() == 2 && t.type != 0 && (t.dims[0] == 768 || t.dims[0] == 1536 || t.dims[0] == 2560 || t.dims[0] == 3072 || t.dims[0] == 4096 || t.dims[0] == 5120 || t.dims[0] == 6144 || t.dims[0] == 12288 || t.dims[0] == 17408) && seen.insert({t.type, t.dims[0]}).second) check(q, f, n, t);
        // The experts of a .strata file: a vector of scales, gate and up together, then down.
        if (!f.strata_experts.empty()) { const bool hy4 = f.strs.at("general.architecture") == "hy_v4_flash"; const uint64_t K = hy4 ? 1536 : 2560, N = hy4 ? 3072 : 1536, D = hy4 ? 1536 : 768, scales = D * 2; std::set<std::pair<int, int>> pairs;
            for (auto& e : f.strata_experts) { if (!pairs.insert({e.gu, e.dn}).second) continue; const uint64_t at = f.strata_bodies + e.offset, down = K == D ? N / 2 : K; if (e.down < scales + N * K / 256 * (e.gu == 8 ? 262 : e.gu * 32 + 6)) { printf("expert %d: gate and up do not fit before down\n", e.id); fails++; continue; }
                Tensor a, b; a.type = 1000u + e.gu; a.dims = {K, N}; a.offset = at + scales; a.bytes = N * K / 256 * (e.gu == 8 ? 262 : e.gu * 32 + 6); b.type = 1000u + e.dn; b.dims = {D, down}; b.offset = at + e.down; b.bytes = down * D / 256 * (e.dn == 8 ? 262 : e.dn * 32 + 6); check(q, f, "expert " + std::to_string(e.id) + " gate, up", a); check(q, f, "expert " + std::to_string(e.id) + " down", b); } } }
    if (fast) speed(q); if (brief) quick(q); if (heads) head(q); printf("%d failures\n", fails); return fails != 0;
} catch (std::exception& e) { printf("ERROR: %s\n", e.what()); return 2; }
