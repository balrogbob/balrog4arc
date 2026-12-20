// Ternary kernels: correctness on real weights against PrismML's decoder, then the speed of one token's matrix work.
// Usage: bench_ternary ggml-base.dll ternary.gguf [more.gguf]
#include "kernels_ternary.hpp"
#include "loader.hpp"
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <functional>
#include <random>
using namespace b4a;
namespace ex = sycl::ext::oneapi::experimental;
static double now() { using c = std::chrono::steady_clock; return std::chrono::duration<double>(c::now().time_since_epoch()).count(); }
using Dec = void (*)(const void*, float*, int64_t);
static int fails = 0;

struct In { ActT a; float *x, *sign; std::vector<double> want; };  // 8 tokens. want: the quantized activations in their natural order
struct Rig {
    sycl::queue q; std::map<int, In> in; float* y; uint8_t* pool; size_t pool_n, at = 0;
    template <class T> T* dev(size_t n) { T* p = sycl::malloc_device<T>(n, q); if (!p) throw std::runtime_error("allocation failed"); return p; }
    const uint8_t* next(size_t b) { b = (b + 4095) & ~size_t(4095); if (at + b > pool_n) at = 0; auto* r = pool + at; at += b; return r; }
    template <int K> void make() {
        constexpr int T = 8; std::mt19937 r(K); std::normal_distribution<float> n(0, 1); std::vector<float> x(K * T), s(K); for (int i = 0; i < K * T; i++) x[i] = n(r) * (1 + i / 32 % 5); for (auto& v : s) v = r() & 1 ? 1.0f : -1.0f;
        In I{{dev<int8_t>(K * T), dev<float>(K / 128 * T), dev<int>(K / 128 * T)}, dev<float>(K * T), dev<float>(K), std::vector<double>(K * T)}; q.memcpy(I.x, x.data(), K * T * 4); q.memcpy(I.sign, s.data(), K * 4).wait();
        tern_quantize<K, T>(q, I.x, I.sign, I.a); q.wait_and_throw(); std::vector<int8_t> qq(K * T); std::vector<int> ss(K / 128 * T); std::vector<float> dd(K / 128 * T); q.memcpy(qq.data(), I.a.q, K * T); q.memcpy(ss.data(), I.a.s, K / 32 * T); q.memcpy(dd.data(), I.a.d, K / 32 * T).wait();
        int bad = 0;
        for (int b = 0; b < K * T / 1024; b++) {
            std::vector<double> v(1024); for (int i = 0; i < 1024; i++) v[i] = double(x[b * 1024 + i]) * s[(b * 1024 + i) % K];
            for (int st = 1; st < 1024; st *= 2) for (int i = 0; i < 1024; i++) if (!(i & st)) { double a = v[i], c = v[i + st]; v[i] = a + c; v[i + st] = a - c; }
            for (int h = 0; h < 8; h++) { const int bl = b * 8 + h; const double d = dd[bl]; double mx = 0; int sum = 0;
                for (int k = 0; k < 128; k++) { const double t = v[h * 128 + k] / 32; mx = std::max(mx, std::fabs(t)); const int z = qq[bl * 128 + k]; sum += z; I.want[bl * 128 + k] = z * d; bad += std::fabs(z * d - t) > 0.501 * d + 1e-5; }
                bad += std::fabs(mx / 127 - d) > 1e-5 * mx || ss[bl] != sum; }
        }
        printf("[check] transform and quantize, %5d wide, 8 tokens: %s\n", K, bad ? "FAIL" : "PASS"); fails += bad != 0; in[K] = I;
    }
};
static auto record(sycl::queue& q, const std::function<void()>& f) { ex::command_graph g{q.get_context(), q.get_device()}; g.begin_recording(q); f(); g.end_recording(q); return g.finalize(); }

template <TFmt F, int K> static void check(Rig& R, Dec dec, const uint8_t* src, size_t N, const std::string& name) {
    const size_t rb = tern_group(K), sb = size_t(K) / 128 * tern_src_block(F), G = N / 16; std::vector<uint8_t> pk(tern_bytes(N, K)); parallel_for(64, [&](int c) { for (size_t r = G * c / 64; r < G * (c + 1) / 64; r++) tern_pack<F>(src + r * 16 * sb, &pk[r * rb], K); });
    auto* w = R.dev<uint8_t>(pk.size()); R.q.memcpy(w, pk.data(), pk.size()).wait(); const auto& x = R.in[K].want; std::vector<double> ref(8 * N), mag(8 * N);
    parallel_for(64, [&](int c) { std::vector<float> f(K); for (size_t r = N * c / 64; r < N * (c + 1) / 64; r++) { dec(src + r * sb, f.data(), K); for (int t = 0; t < 8; t++) { double e = 0, m = 1e-30; for (int k = 0; k < K; k++) { const double z = f[k] * x[t * K + k]; e += z; m += std::fabs(z); } ref[t * N + r] = e; mag[t * N + r] = m; } } });
    std::string ok, bad; double worst = 0;
    auto one = [&]<int Q, int T> { R.q.fill(R.y, 777.0f, N * T + 16); tern_mv<K, Q, T>(R.q, w, N, R.in[K].a, R.y); std::vector<float> y(N * T + 16); R.q.memcpy(y.data(), R.y, y.size() * 4).wait_and_throw(); double e = 0;
        for (size_t r = 0; r < N * T; r++) { const double z = std::fabs(y[r] - ref[r]) / mag[r]; e = std::max(e, std::isfinite(z) ? z : 1e9); } const bool good = e < 2e-6 && y[N * T] == 777.0f; fails += !good; worst = std::max(worst, e); (good ? ok : bad) += " " + std::to_string(Q) + "x" + std::to_string(T); };
    one.template operator()<1, 1>(); one.template operator()<2, 1>(); one.template operator()<4, 1>(); one.template operator()<8, 1>(); one.template operator()<4, 2>(); one.template operator()<4, 4>(); one.template operator()<4, 8>(); one.template operator()<8, 8>();
    printf("[check] %-28s %5d x %-6zu threads x tokens:%s %s%s (error %.1e)\n", name.c_str(), K, N, ok.c_str(), bad.empty() ? "PASS" : "FAIL", bad.c_str(), worst); sycl::free(w, R.q);
}

struct Job { int count, K; size_t N; };
using Run = std::function<void(const uint8_t*)>;
template <int T> static Run job(Rig& R, int K, size_t N, int Q) {
    Run r; auto k = [&]<int KK> { const ActT a = R.in[KK].a; auto f = [&]<int QQ> { if (Q == QQ) r = [&R, a, N](const uint8_t* w) { tern_mv<KK, QQ, T>(R.q, w, N, a, R.y); }; }; f.template operator()<4>(); f.template operator()<8>(); if constexpr (T == 1) { f.template operator()<1>(); f.template operator()<2>(); } };
    if (K == 5120) k.template operator()<5120>(); else if (K == 6144) k.template operator()<6144>(); else k.template operator()<17408>(); return r;
}
template <int T> static void transform(Rig& R, int K) { auto& i = R.in[K]; if (K == 5120) tern_quantize<5120, T>(R.q, i.x, i.sign, i.a); else if (K == 6144) tern_quantize<6144, T>(R.q, i.x, i.sign, i.a); else tern_quantize<17408, T>(R.q, i.x, i.sign, i.a); }
static double median(const std::function<void()>& f, int n = 9) { std::vector<double> t; for (int i = 0; i < n; i++) { double a = now(); f(); t.push_back(now() - a); } std::sort(t.begin(), t.end()); return t[n / 2]; }

using Best = std::map<std::pair<int, size_t>, int>;
// One pass of T tokens, in the order the engine would run it.
template <int T> static void pass(Rig& R, int L, Best best) {
    std::map<std::pair<int, size_t>, Run> run; for (auto& [k, Q] : best) run[k] = job<T>(R, k.first, k.second, T == 1 ? Q : std::max(Q, 4));
    auto all = record(R.q, [&] { auto m = [&](int K, size_t N) { run[{K, N}](R.next(tern_bytes(N, K))); };
        for (int l = 0; l < L; l++) { transform<T>(R, 5120); if (l % 4 == 3) { m(5120, 12288); m(5120, 1024); m(5120, 1024); } else { m(5120, 10240); m(5120, 6144); } transform<T>(R, 6144); m(6144, 5120); transform<T>(R, 5120); m(5120, 17408); m(5120, 17408); transform<T>(R, 17408); m(17408, 5120); }
        transform<T>(R, 5120); m(5120, 248320); });
    const double t = median([&] { R.q.ext_oneapi_graph(all); R.q.wait_and_throw(); }); printf("  %d token%s per pass, matrices and transforms: %6.2f ms, %.2f ms per token (%.1f tokens/s if nothing else ran)\n", T, T > 1 ? "s" : " ", t * 1e3, t * 1e3 / T, T / t);
}
static void speed(Rig& R, const char* name, int recurrent, int attention) {
    printf("\n[speed] %s: %d recurrent and %d attention layers, stored with 2 bits\n", name, recurrent, attention); const int L = recurrent + attention; double gb = 0, parts = 0; Best best;
    const std::vector<Job> jobs = {{1, 5120, 248320}, {2 * L, 5120, 17408}, {L, 17408, 5120}, {recurrent, 5120, 10240}, {recurrent, 5120, 6144}, {L, 6144, 5120}, {attention, 5120, 12288}, {2 * attention, 5120, 1024}};
    for (auto& j : jobs) { const size_t b = tern_bytes(j.N, j.K); const int reps = int(std::clamp<size_t>((size_t(512) << 20) / b, 4, 200)); double least = 1e9; printf("  %4d of %5d x %-6zu", j.count, j.K, j.N);
        for (int Q : {1, 2, 4, 8}) { auto run = job<1>(R, j.K, j.N, Q); auto g = record(R.q, [&] { for (int i = 0; i < reps; i++) run(R.next(b)); }); const double t = median([&] { R.q.ext_oneapi_graph(g); R.q.wait_and_throw(); }) / reps;
            printf(" | %d threads %6.1f us %3.0f GB/s", Q, t * 1e6, b / t / 1e9); if (t < least) { least = t; best[{j.K, j.N}] = Q; } }
        printf("\n"); gb += double(b) * j.count / 1e9; parts += least * j.count; }
    for (int K : {5120, 6144, 17408}) { auto g = record(R.q, [&] { for (int i = 0; i < 200; i++) transform<1>(R, K); }); printf("  transform and quantize %5d: %.1f us\n", K, median([&] { R.q.ext_oneapi_graph(g); R.q.wait_and_throw(); }) / 200 * 1e6); }
    printf("  matrices %.2f GB, sum of parts %.2f ms\n", gb, parts * 1e3); pass<1>(R, L, best); pass<2>(R, L, best); pass<4>(R, L, best); pass<8>(R, L, best);
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        if (argc < 3) { printf("usage: bench_ternary ggml-base.dll ternary.gguf ...\n"); return 1; }
        HMODULE dll = LoadLibraryExA(argv[1], nullptr, LOAD_WITH_ALTERED_SEARCH_PATH); if (!dll) throw std::runtime_error("cannot load the reference decoder");
        sycl::device dev; bool found = false; for (auto& p : sycl::platform::get_platforms()) if (p.get_backend() == sycl::backend::ext_oneapi_level_zero) for (auto& d : p.get_devices()) if (d.has(sycl::aspect::ext_intel_matrix)) { dev = d; found = true; }
        if (!found) throw std::runtime_error("no Arc GPU found");
        Rig R{sycl::queue(dev, [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); }, sycl::property::queue::in_order{})}; R.y = R.dev<float>(8 * 248320 + 16); R.make<5120>(); R.make<6144>(); R.make<17408>();
        for (int f = 2; f < argc; f++) { Gguf g(argv[f], true);
            for (const char* n : {"blk.5.attn_qkv.weight", "blk.5.ssm_out.weight", "blk.5.ffn_down.weight", "blk.5.ffn_up.weight", "blk.33.ffn_down.weight", "blk.7.attn_q.weight", "blk.7.attn_k.weight"}) {
                const auto& t = g.at(n); std::vector<uint8_t> b(t.bytes); g.read(t.offset, b.data(), b.size()); const size_t N = t.dims[1]; const int K = int(t.dims[0]);
                auto go = [&]<TFmt F>(const char* fn) { auto d = reinterpret_cast<Dec>(GetProcAddress(dll, fn)); if (!d) throw std::runtime_error("decoder missing"); const std::string s = std::string(F == TFmt::PTQ1_0 ? "PTQ1_0 " : "PQ2_0 ") + n; if (K == 5120) check<F, 5120>(R, d, b.data(), N, s); else if (K == 6144) check<F, 6144>(R, d, b.data(), N, s); else check<F, 17408>(R, d, b.data(), N, s); };
                if (t.type == 143) go.template operator()<TFmt::PTQ1_0>("dequantize_row_ptq1_0"); else if (t.type == 142) go.template operator()<TFmt::PQ2_0>("dequantize_row_pq2_0"); else throw std::runtime_error("not a ternary tensor"); } }
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(R.q.get_context(), {dev}); int n = 0, spills = 0;
        for (auto id : kb.get_kernel_ids()) { if (std::string(id.get_name()).find("b4a") == std::string::npos) continue; n++; auto k = kb.get_kernel(id); if (k.get_info<sycl::info::kernel_device_specific::private_mem_size>(dev) || k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(dev)) { spills++; printf("[memory] spills: %.120s\n", id.get_name()); } }
        printf("[memory] %d of %d kernels use private or spill memory\n", spills, n); if (fails) { printf("CHECKS FAILED, skipping speed\n"); return 1; }
        R.pool_n = size_t(4) << 30; std::vector<uint8_t*> tmp; R.pool = R.dev<uint8_t>(R.pool_n);
        { auto* w = reinterpret_cast<uint64_t*>(R.pool); R.q.parallel_for(sycl::range<1>(R.pool_n / 8), [=](sycl::id<1> i) { uint64_t v = (i[0] + 1) * 0x9E3779B97F4A7C15ull; v ^= v >> 31; v *= 0xBF58476D1CE4E5B9ull; w[i] = (v ^ (v >> 29)) & 0xBFFFBFFFBFFFBFFFull; }).wait(); }
        speed(R, "Ternary-Bonsai-2.5-27B-Loop4", 51, 17); speed(R, "Ternary-Bonsai-2-27B", 48, 16); return 0;
    } catch (std::exception& e) { printf("ERROR: %s\n", e.what()); return 1; }
}
