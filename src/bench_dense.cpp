// Dense and K-quant expert kernels: correctness against llama.cpp's own decoder, then speed per token.
// Usage: bench_dense ggml-base.dll [--speed-only] model.gguf [unfinished-model.gguf ...]
#include "kernels_dense.hpp"
#include "loader.hpp"
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <functional>
#include <random>
using namespace b4a;
static double now() { using c = std::chrono::steady_clock; return std::chrono::duration<double>(c::now().time_since_epoch()).count(); }
using Dec = void (*)(const void*, float*, int64_t);
static HMODULE dll; static int fails = 0, checks = 0;
static Dec decoder(const char* n) { auto f = reinterpret_cast<Dec>(GetProcAddress(dll, (std::string("dequantize_row_") + n).c_str())); if (!f) throw std::runtime_error(std::string("decoder missing: ") + n); return f; }
template <DFmt F> struct Id;
template <> struct Id<DFmt::Q8_0> { static constexpr uint32_t t = 8; static constexpr const char* fn = "q8_0"; };
template <> struct Id<DFmt::Q3_K> { static constexpr uint32_t t = 11; static constexpr const char* fn = "q3_K"; };
template <> struct Id<DFmt::Q4_K> { static constexpr uint32_t t = 12; static constexpr const char* fn = "q4_K"; };
template <> struct Id<DFmt::Q5_K> { static constexpr uint32_t t = 13; static constexpr const char* fn = "q5_K"; };
template <> struct Id<DFmt::Q6_K> { static constexpr uint32_t t = 14; static constexpr const char* fn = "q6_K"; };
template <> struct Id<DFmt::IQ4_XS> { static constexpr uint32_t t = 23; static constexpr const char* fn = "iq4_xs"; };

struct Act { std::vector<float> f; std::vector<int> q; std::vector<float> d; };  // natural order, read back from the GPU
struct Rig {
    sycl::queue q; std::vector<std::unique_ptr<Gguf>> files; std::vector<void*> own; uint16_t* tab = nullptr; float* y = nullptr;
    std::map<int, ActK> act; std::map<int, float*> xf; std::map<int, Act> ref;
    explicit Rig(sycl::queue qq) : q(qq) {}
    ~Rig() { q.wait(); for (auto* p : own) sycl::free(p, q); }
    template <class T> T* dev(size_t n) { T* p = sycl::malloc_device<T>(n, q); if (!p) throw std::runtime_error("allocation failed"); own.push_back(p); return p; }

    // Makes the test input for width K, and checks the GPU's quantization of it.
    template <int K> void make() {
        std::mt19937 r(K); std::normal_distribution<float> n(0, 1); std::vector<float> x(K);
        for (int i = 0; i < K; i++) x[i] = i / 32 == 1 ? 0.0f : n(r) * (1 + i / 32 % 5);  // sub-block 1 is all zeros
        constexpr int I = sub_per_lane(K), M = I * 16; auto* d = dev<float>(K); q.memcpy(d, x.data(), K * 4).wait();
        ActK a{dev<uint32_t>(M * 8), dev<float>(M), dev<uint32_t>(M)}; quantize_act<K>(q, d, a).wait_and_throw();
        std::vector<uint32_t> qq(M * 8), ss(M); std::vector<float> dd(M); q.memcpy(qq.data(), a.q, M * 32); q.memcpy(ss.data(), a.s, M * 4); q.memcpy(dd.data(), a.d, M * 4).wait_and_throw();
        Act o{x, std::vector<int>(K), std::vector<float>(K / 32)}; int bad = 0;
        for (int rep = 0; rep < (K == 256 ? 2 : 1); rep++) for (int sb = 0; sb < K / 32; sb++) {
            int l = sb / I + 8 * rep, i = sb % I, s[2] = {}; float mx = 0; for (int k = 0; k < 32; k++) mx = std::max(mx, std::fabs(x[sb * 32 + k]));
            o.d[sb] = dd[i * 16 + l]; bad += std::fabs(o.d[sb] - mx / 127) > 1e-6f * mx;
            for (int k = 0; k < 32; k++) { int v = int8_t(qq[(i * 8 + k / 4) * 16 + l] >> (8 * (k & 3))); o.q[sb * 32 + k] = v; s[k / 16] += v; double w = mx > 0 ? double(x[sb * 32 + k]) * 127 / mx : 0; bad += std::fabs(v - w) > 0.5001; }
            bad += int16_t(ss[i * 16 + l]) != s[0] || int16_t(ss[i * 16 + l] >> 16) != s[1];
        }
        checks++; fails += bad != 0; printf("[check] quantize activations, %4d wide: %s\n", K, bad ? "FAIL" : "PASS"); act[K] = a; xf[K] = d; ref[K] = std::move(o);
    }
    // A real tensor of this format and shape. Skips the end of an unfinished file, which may still be changing.
    const Gguf* find(uint32_t type, int K, size_t N, std::string& name) {
        for (auto& g : files) for (auto& [n, t] : g->tensors) if (t.type == type && t.dims.size() == 2 && t.dims[0] == uint64_t(K) && t.dims[1] == N && n != "token_embd.weight" && t.offset + t.bytes < g->file_size - 64 * MiB) { name = n; return g.get(); }
        return nullptr;
    }
};

template <DFmt F> static std::vector<uint8_t> random_rows(int K, size_t N) {  // every bit pattern, but with sane scales
    std::vector<uint8_t> b(src_row_bytes<F>(K) * N); std::mt19937_64 r(99); for (size_t i = 0; i + 8 <= b.size(); i += 8) { uint64_t v = r(); std::memcpy(&b[i], &v, 8); }
    for (size_t p = 0; p < b.size(); p += DTr<F>::src) for (int o : {F == DFmt::Q6_K ? 208 : F == DFmt::Q3_K ? 108 : 0, DTr<F>::mn ? 2 : -1}) if (o >= 0) { uint16_t h = uint16_t(0x1000 + (r() & 0x0FFF) + (r() & 1 ? 0x8000 : 0)); std::memcpy(&b[p + o], &h, 2); }
    return b;
}

template <DFmt F, int K, int S> static void check(Rig& R, size_t N) {
    Dec dec = decoder(Id<F>::fn); std::string name; const Gguf* g = R.find(Id<F>::t, K, N, name);
    for (int real = 0; real < 2; real++) {
        if (real && !g) { printf("[check] %-6s %4d x %-6zu split %-2d no real tensor of this shape on disk yet\n", DTr<F>::name, K, N, S); continue; }
        std::vector<uint8_t> src; if (real) { const auto& t = g->at(name); src.resize(t.bytes); g->read(t.offset, src.data(), t.bytes); } else src = random_rows<F>(K, N);
        const size_t pb = packed_bytes<F>(N, K), units = N / rows_per_unit<F>(K); std::vector<uint8_t> pk(pb);
        parallel_for(64, [&](int i) { pack_matrix<F>(src.data(), pk.data(), units * i / 64, units * (i + 1) / 64, K); });
        auto* w = sycl::malloc_device<uint8_t>(pb, R.q); if (!w) throw std::runtime_error("allocation failed"); R.q.memcpy(w, pk.data(), pb); R.q.fill(R.y, 777.0f, N + 16);
        dense_mv<F, K, S>(R.q, w, N, R.act[K], R.y, R.tab); std::vector<float> y(N + 16); R.q.memcpy(y.data(), R.y, y.size() * 4).wait_and_throw(); sycl::free(w, R.q);
        const Act& a = R.ref[K]; std::vector<double> err(64, 0); std::atomic<int> dbad{0};
        parallel_for(64, [&](int c) {
            std::vector<float> f(K); std::vector<int> qi(K); std::vector<double> s(K / 16), m(K / 16);
            for (size_t r = N * c / 64; r < N * (c + 1) / 64; r++) {
                const uint8_t* p = src.data() + r * src_row_bytes<F>(K); dec(p, f.data(), K); decode_row<F>(p, K, qi.data(), s.data(), m.data()); double e = 0, mag = 1e-30;
                for (int k = 0; k < K; k++) { double z = s[k / 16] * qi[k], mn = m[k / 16], size = std::fabs(z) + std::fabs(mn), xv = double(a.q[k]) * a.d[k / 32]; if (std::fabs(z - mn - f[k]) > 1e-6 * size + 1e-12) dbad++; e += f[k] * xv; mag += size * std::fabs(xv); }
                double q = std::fabs(y[r] - e) / mag; err[c] = std::max(err[c], std::isfinite(q) ? q : 1e9);
            } });
        double worst = *std::max_element(err.begin(), err.end()); bool over = false; for (int i = 0; i < 16; i++) over |= y[N + i] != 777.0f;
        bool ok = worst < 2e-6 && !dbad && !over; checks++; fails += !ok;
        printf("[check] %-6s %4d x %-6zu split %-2d %-34s %s (error %.1e%s%s)\n", DTr<F>::name, K, N, S, real ? name.c_str() : "random weights", ok ? "PASS" : "FAIL", worst, dbad ? ", CPU decode differs" : "", over ? ", WROTE PAST END" : "");
    }
}

template <class T, int K, int S> static void check_float(Rig& R, size_t N) {
    std::mt19937 r(5); std::normal_distribution<float> n(0, 1); std::vector<T> w(N * K); std::vector<float> f(N * K);
    for (size_t i = 0; i < f.size(); i++) { float v = n(r); if constexpr (sizeof(T) == 2) { w[i] = uint16_t(sycl::bit_cast<uint32_t>(v) >> 16); f[i] = sycl::bit_cast<float>(uint32_t(w[i]) << 16); } else f[i] = w[i] = v; }
    auto* d = sycl::malloc_device<T>(w.size(), R.q); if (!d) throw std::runtime_error("allocation failed"); R.q.memcpy(d, w.data(), w.size() * sizeof(T)); R.q.fill(R.y, 777.0f, N + 16);
    float_mv<T, K, S>(R.q, d, N, R.xf[K], R.y); std::vector<float> y(N + 16); R.q.memcpy(y.data(), R.y, y.size() * 4).wait_and_throw(); sycl::free(d, R.q);
    double e = 0; for (size_t i = 0; i < N; i++) { double s = 0, m = 1e-30; for (int k = 0; k < K; k++) { double t = double(f[i * K + k]) * R.ref[K].f[k]; s += t; m += std::fabs(t); } double q = std::fabs(s - y[i]) / m; e = std::max(e, std::isfinite(q) ? q : 1e9); }
    bool ok = e < 2e-6 && y[N] == 777.0f; checks++; fails += !ok; printf("[check] %-6s %4d x %-6zu split %-2d %-34s %s (error %.1e)\n", sizeof(T) == 2 ? "BF16" : "F32", K, N, S, "random weights", ok ? "PASS" : "FAIL", e);
}

// Eight real experts if a file has this pair of formats, random ones if not.
template <DFmt G, DFmt D> static void check_experts(Rig& R) {
    constexpr auto B = moe_blob_k<G, D>(); const Gguf* g = nullptr; std::string base; const char* nm[3] = {"gate", "up", "down"};
    for (auto& f : R.files) for (int l = 0; l < 41 && !g; l++) { std::string b = "blk." + std::to_string(l) + ".ffn_"; bool ok = true; for (int i = 0; i < 3; i++) { std::string n = b + nm[i] + "_exps.weight"; ok = ok && f->has(n) && f->complete(f->at(n)) && f->at(n).type == (i < 2 ? Id<G>::t : Id<D>::t); } if (ok) { g = f.get(); base = b; } }
    const size_t gr = src_row_bytes<G>(2048), dr = src_row_bytes<D>(512), gs = gr * 512, ds = dr * 2048; std::vector<uint8_t> src[3]; const std::vector<int> ids = {3, 250, 17, 99, 128, 0, 255, 64};
    for (int i = 0; i < 3; i++) { size_t n = i < 2 ? gs : ds; if (!g) { src[i] = i < 2 ? random_rows<G>(2048, 4096) : random_rows<D>(512, 16384); continue; } src[i].resize(8 * n); auto& t = g->at(base + nm[i] + "_exps.weight"); for (int e = 0; e < 8; e++) g->read(t.offset + ids[e] * n, &src[i][e * n], n); }
    std::vector<uint8_t> pk(8 * B.bytes); for (int e = 0; e < 8; e++) { uint8_t* p = &pk[e * B.bytes]; pack_matrix<G>(&src[0][e * gs], p, 0, 512, 2048); pack_matrix<G>(&src[1][e * gs], p + B.up_off, 0, 512, 2048); pack_matrix<D>(&src[2][e * ds], p + B.dn_off, 0, 2048, 512); }
    auto& q = R.q; auto* w = R.dev<uint8_t>(pk.size()); auto** P = R.dev<uint8_t*>(256); int* I = R.dev<int>(8); float* W = R.dev<float>(8); ActK H{R.dev<uint32_t>(1024), R.dev<float>(128), R.dev<uint32_t>(128)};
    std::vector<uint8_t*> hp(256, nullptr); std::vector<float> wt(8); for (int e = 0; e < 8; e++) { hp[ids[e]] = w + e * B.bytes; wt[e] = 0.05f + 0.02f * e; }
    q.memcpy(w, pk.data(), pk.size()); q.memcpy(P, hp.data(), 2048); q.memcpy(I, ids.data(), 32); q.memcpy(W, wt.data(), 32).wait();
    moe_gate_up_k<G>(q, P, I, R.act[2048], H, R.tab); moe_down_k<D, 2>(q, P, I, W, B.dn_off, H, R.y, R.tab);
    std::vector<uint32_t> hq(1024), hs(128); std::vector<float> hd(128), y(2048), f(2048); q.memcpy(hq.data(), H.q, 4096); q.memcpy(hd.data(), H.d, 512); q.memcpy(hs.data(), H.s, 512); q.memcpy(y.data(), R.y, 8192).wait_and_throw();
    Dec dg = decoder(Id<G>::fn), dd = decoder(Id<D>::fn); const Act& a = R.ref[2048]; std::vector<double> sum(2048, 0), mag(2048, 1e-30); int off = 0, bad = 0;
    for (int e = 0; e < 8; e++) {
        double v[512]; int h[512]; auto dot = [&](const uint8_t* p) { dg(p, f.data(), 2048); double s = 0; for (int k = 0; k < 2048; k++) s += double(f[k]) * a.q[k] * a.d[k / 32]; return s; };
        for (int r = 0; r < 512; r++) { double gv = dot(&src[0][e * gs + r * gr]), uv = dot(&src[1][e * gs + r * gr]); v[r] = gv / (1 + std::exp(-gv)) * uv; }
        for (int b = 0; b < 16; b++) {
            double mx = 0; int s[2] = {}; for (int r = 0; r < 32; r++) mx = std::max(mx, std::fabs(v[b * 32 + r])); bad += !(std::fabs(hd[e * 16 + b] - mx / 127) <= 1e-4 * mx);
            for (int r = 0; r < 32; r++) { int z = int8_t(hq[e * 128 + (r / 4) * 16 + b] >> (8 * (r & 3))); h[b * 32 + r] = z; s[r / 16] += z; double want = mx > 0 ? v[b * 32 + r] * 127 / mx : 0; bad += std::fabs(z - want) > 0.52; off += z != int(std::rint(want)); }
            bad += int16_t(hs[e * 16 + b]) != s[0] || int16_t(hs[e * 16 + b] >> 16) != s[1];
        }
        for (int r = 0; r < 2048; r++) { dd(&src[2][e * ds + r * dr], f.data(), 512); for (int k = 0; k < 512; k++) { double t = double(wt[e]) * f[k] * h[k] * hd[e * 16 + k / 32]; sum[r] += t; mag[r] += std::fabs(t); } }
    }
    double er = 0; for (int r = 0; r < 2048; r++) { double z = std::fabs(y[r] - sum[r]) / mag[r]; er = std::max(er, std::isfinite(z) ? z : 1e9); } bool ok = !bad && er < 1e-5; checks++; fails += !ok;
    printf("[check] experts %s + %s, %s: %s (error %.1e, %d bad, %d of 4096 int8 values rounded the other way)\n", DTr<G>::name, DTr<D>::name, g ? (base + "* real weights").c_str() : "random weights", ok ? "PASS" : "FAIL", er, bad, off);
}

// ---- speed
struct Trial { std::string name; size_t bytes; std::function<void(const uint8_t*)> run; };
static std::string label(const char* f, int K, size_t N, int S) { char s[64]; snprintf(s, 64, "%-6s %4d x %-6zu split %-2d", f, K, N, S); return s; }
template <DFmt F, int K, int S> static Trial job(Rig& R, size_t N) { ActK a = R.act[K]; return {label(DTr<F>::name, K, N, S), packed_bytes<F>(N, K), [&R, a, N](const uint8_t* w) { dense_mv<F, K, S>(R.q, w, N, a, R.y, R.tab); }}; }
template <class T, int K, int S> static Trial jobf(Rig& R, size_t N) { float* x = R.xf[K]; return {label(sizeof(T) == 2 ? "BF16" : "F32", K, N, S), N * K * sizeof(T), [&R, x, N](const uint8_t* w) { float_mv<T, K, S>(R.q, reinterpret_cast<const T*>(w), N, x, R.y); }}; }
struct Pool { uint8_t* p; size_t n, at = 0; const uint8_t* next(size_t b) { b = (b + 4095) & ~size_t(4095); if (at + b > n) at = 0; auto* r = p + at; at += b; return r; } };
// The engine runs the same kernels for every token, so they are recorded once and replayed.
namespace ex = sycl::ext::oneapi::experimental;
static auto record(sycl::queue& q, const std::function<void()>& f) { ex::command_graph g{q.get_context(), q.get_device()}; g.begin_recording(q); f(); g.end_recording(q); return g.finalize(); }
static double time_us(Rig& R, Pool& P, const Trial& j) {  // per call, on weights that are not in the cache
    int reps = int(std::min<size_t>(400, std::max<size_t>(8, (size_t(256) << 20) / j.bytes))); std::vector<double> t;
    auto g = record(R.q, [&] { for (int i = 0; i < reps; i++) j.run(P.next(j.bytes)); });
    for (int r = 0; r < 7; r++) { double a = now(); R.q.ext_oneapi_graph(g); R.q.wait_and_throw(); t.push_back((now() - a) / reps * 1e6); } std::sort(t.begin(), t.end()); return t[3];
}
struct Mix { int count; std::vector<Trial> options; };
static void token(Rig& R, Pool& P, const char* name, const std::vector<Mix>& mix) {
    printf("\n[speed] %s, dense layers of one token\n", name); std::vector<std::pair<const Trial*, int>> best; double sum = 0, g = 0;
    for (auto& m : mix) { std::vector<double> t; for (auto& o : m.options) t.push_back(time_us(R, P, o)); size_t b = std::min_element(t.begin(), t.end()) - t.begin();
        for (size_t i = 0; i < t.size(); i++) printf("  %s %3d of %s %7.1f us  %4.0f GB/s\n", i == b ? "*" : " ", m.count, m.options[i].name.c_str(), t[i], m.options[i].bytes / t[i] / 1e3);
        best.push_back({&m.options[b], m.count}); sum += t[b] * m.count; g += double(m.options[b].bytes) * m.count / 1073741824.0; }
    auto all = [&] { for (int l = 0; l < 40; l++) for (auto& [j, c] : best) for (int k = c * l / 40; k < c * (l + 1) / 40; k++) j->run(P.next(j->bytes)); };
    auto median = [&](auto f) { std::vector<double> v; for (int r = 0; r < 9; r++) { double a = now(); f(); R.q.wait_and_throw(); v.push_back((now() - a) * 1e3); } std::sort(v.begin(), v.end()); return v[4]; };
    const double live = median(all); auto rec = record(R.q, all); const double t = median([&] { R.q.ext_oneapi_graph(rec); });
    printf("  whole token: %.2f ms for %.2f GiB (%.0f GB/s), sum of parts %.2f ms | launched one by one instead: %.2f ms\n", t, g, g * 1073.741824 / t, sum / 1e3, live);
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        if (argc < 2) { printf("usage: bench_dense ggml-base.dll [--speed-only] model.gguf ...\n"); return 1; }
        dll = LoadLibraryExA(argv[1], nullptr, LOAD_WITH_ALTERED_SEARCH_PATH); if (!dll) throw std::runtime_error("cannot load the reference decoder");
        sycl::device dev; bool found = false; for (auto& p : sycl::platform::get_platforms()) if (p.get_backend() == sycl::backend::ext_oneapi_level_zero) for (auto& d : p.get_devices()) if (d.has(sycl::aspect::ext_intel_matrix)) { dev = d; found = true; }
        if (!found) throw std::runtime_error("no Arc GPU found");
        Rig R(sycl::queue(dev, [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); }, sycl::property::queue::in_order{})); bool speed_only = false;
        for (int i = 2; i < argc; i++) if (std::string(argv[i]) == "--speed-only") speed_only = true; else R.files.push_back(std::make_unique<Gguf>(argv[i], true));
        R.tab = R.dev<uint16_t>(256); { auto t = iq4_pair_table(); R.q.memcpy(R.tab, t.data(), 512).wait(); } R.y = R.dev<float>(248320 + 16);
        R.make<256>(); R.make<512>(); R.make<2048>(); R.make<4096>(); R.make<8192>(); using enum DFmt; using BF = uint16_t;
        if (!speed_only) {
            check<Q6_K, 2048, 1>(R, 248320); check<Q5_K, 2048, 1>(R, 12288); check<IQ4_XS, 2048, 1>(R, 12288); check<Q4_K, 2048, 1>(R, 12288);
            check<IQ4_XS, 2048, 1>(R, 8192); check<Q5_K, 2048, 1>(R, 8192); check<Q4_K, 2048, 1>(R, 8192); check<Q3_K, 2048, 1>(R, 8192); check<Q3_K, 2048, 2>(R, 4096); check<Q4_K, 2048, 2>(R, 4096);
            check<Q5_K, 4096, 2>(R, 2048); check<Q6_K, 4096, 4>(R, 2048); check<IQ4_XS, 4096, 2>(R, 2048); check<Q4_K, 4096, 4>(R, 2048); check<Q3_K, 4096, 2>(R, 2048);
            check<Q8_0, 8192, 16>(R, 260); check<Q8_0, 256, 1>(R, 8192); check<Q8_0, 512, 1>(R, 2048); check<Q8_0, 2048, 4>(R, 512); check<Q4_K, 512, 1>(R, 2048); check<Q5_K, 512, 1>(R, 2048);
            check<Q4_K, 2048, 4>(R, 512); check<Q5_K, 2048, 4>(R, 512); check<Q3_K, 2048, 4>(R, 512); check<Q3_K, 2048, 4>(R, 32); check<Q4_K, 2048, 4>(R, 32);
            check_float<BF, 2048, 8>(R, 512); check_float<BF, 2048, 1>(R, 8192); check_float<BF, 2048, 2>(R, 2048); check_float<BF, 2048, 16>(R, 64); check_float<BF, 2048, 16>(R, 128);
            check_float<BF, 8192, 16>(R, 256); check_float<BF, 256, 1>(R, 8192); check_float<float, 2048, 16>(R, 256);
            check_experts<Q3_K, Q4_K>(R); check_experts<Q3_K, Q5_K>(R); check_experts<Q4_K, Q4_K>(R);
            printf("%d of %d checks passed\n", checks - fails, checks);
        }
        {   int n = 0, bad = 0; auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(R.q.get_context(), {dev});
            for (auto id : kb.get_kernel_ids()) { std::string nm = id.get_name(); if (nm.find("b4a") == std::string::npos) continue; n++; auto k = kb.get_kernel(id); size_t pm = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(dev), sp = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(dev); if (pm || sp) { bad++; printf("[memory] %zu B private, %zu B spill: %.140s\n", pm, sp, nm.c_str()); } }
            printf("[memory] %d of %d kernels use private or spill memory\n", bad, n); }
        if (fails) { printf("CHECKS FAILED, skipping speed\n"); return 1; }
        Pool P{R.dev<uint8_t>(size_t(2) << 30), size_t(2) << 30}; { auto* w = reinterpret_cast<uint64_t*>(P.p); R.q.parallel_for(sycl::range<1>(P.n / 8), [=](sycl::id<1> i) { uint64_t v = (i[0] + 1) * 0x9E3779B97F4A7C15ull; v ^= v >> 31; v *= 0xBF58476D1CE4E5B9ull; w[i] = (v ^ (v >> 29)) & 0xBFFFBFFFBFFFBFFFull; }).wait(); }
        token(R, P, "Qwen4", {{1, {job<Q6_K, 2048, 1>(R, 248320)}}, {14, {job<Q5_K, 2048, 1>(R, 12288)}}, {10, {job<IQ4_XS, 2048, 1>(R, 12288)}}, {6, {job<Q4_K, 2048, 1>(R, 12288)}},
            {6, {job<IQ4_XS, 2048, 1>(R, 8192)}}, {3, {job<Q5_K, 2048, 1>(R, 8192)}}, {1, {job<Q4_K, 2048, 1>(R, 8192)}}, {20, {job<Q5_K, 4096, 1>(R, 2048), job<Q5_K, 4096, 2>(R, 2048), job<Q5_K, 4096, 4>(R, 2048)}},
            {9, {job<Q6_K, 4096, 2>(R, 2048), job<Q6_K, 4096, 4>(R, 2048)}}, {4, {job<IQ4_XS, 4096, 2>(R, 2048), job<IQ4_XS, 4096, 4>(R, 2048)}}, {7, {job<Q4_K, 4096, 2>(R, 2048), job<Q4_K, 4096, 4>(R, 2048)}},
            {80, {job<Q8_0, 8192, 8>(R, 260), job<Q8_0, 8192, 16>(R, 260)}}, {80, {job<Q8_0, 256, 1>(R, 8192)}}, {40, {job<Q8_0, 512, 1>(R, 2048)}}, {80, {job<Q8_0, 2048, 2>(R, 512), job<Q8_0, 2048, 4>(R, 512)}},
            {40, {jobf<float, 2048, 8>(R, 256), jobf<float, 2048, 16>(R, 256)}}, {30, {jobf<BF, 2048, 4>(R, 512), jobf<BF, 2048, 8>(R, 512)}}, {1, {jobf<BF, 2048, 1>(R, 8192)}}, {1, {jobf<BF, 2048, 2>(R, 2048)}},
            {30, {jobf<BF, 2048, 16>(R, 64)}}, {10, {jobf<BF, 2048, 16>(R, 128)}}, {1, {jobf<BF, 8192, 16>(R, 256)}}, {1, {jobf<BF, 256, 1>(R, 8192)}}});
        token(R, P, "Qwen3.6", {{1, {job<Q6_K, 2048, 1>(R, 248320)}}, {30, {job<Q4_K, 2048, 1>(R, 8192)}}, {1, {job<Q5_K, 2048, 1>(R, 8192)}}, {9, {job<Q3_K, 2048, 1>(R, 8192)}},
            {25, {job<Q3_K, 2048, 1>(R, 4096), job<Q3_K, 2048, 2>(R, 4096)}}, {5, {job<Q4_K, 2048, 1>(R, 4096), job<Q4_K, 2048, 2>(R, 4096)}}, {25, {job<Q3_K, 4096, 2>(R, 2048), job<Q3_K, 4096, 4>(R, 2048)}}, {15, {job<Q4_K, 4096, 2>(R, 2048)}},
            {40, {jobf<float, 2048, 16>(R, 256)}}, {30, {job<Q4_K, 512, 1>(R, 2048)}}, {10, {job<Q5_K, 512, 1>(R, 2048)}}, {70, {job<Q4_K, 2048, 2>(R, 512), job<Q4_K, 2048, 4>(R, 512)}}, {21, {job<Q5_K, 2048, 4>(R, 512)}},
            {9, {job<Q3_K, 2048, 4>(R, 512)}}, {50, {job<Q3_K, 2048, 4>(R, 32)}}, {10, {job<Q4_K, 2048, 4>(R, 32)}}});
        double a = now(); for (int i = 0; i < 1000; i++) quantize_act<2048>(R.q, R.xf[2048], R.act[2048]); R.q.wait(); printf("\n[speed] quantize 2048 activations: %.1f us\n", (now() - a) * 1e3);
        return 0;
    } catch (std::exception& e) { printf("ERROR: %s\n", e.what()); return 1; }
}
