// How long does the draft layer (MTP) of Qwen3.6 take on the processor or on a graphics unit without XMX, while experts change places on the card?
// Real weights, random activations; times only. The layer alone, and with its head over the whole vocabulary in the file's format (Q6_K) and in Q4_K.
// bench_mtp <draft file.gguf> cpu|xe [swap]     (or in place of cpu: swap <seconds>, only the copies, to run beside the xe test: two graphics units in one process disturb each other)     swap: a thread moves blocks of an expert's size between system RAM and the card, as Model::trade_places does.
#include "xe_parts.hpp"
#include "cpu_attend.hpp"
#include "cpu_experts.hpp"
#include <random>
using namespace b4a;
static constexpr int E = 2048, HD = 256, H = 16, KH = 2, FF = 512, V = 248320, EX = 64, USED = 8, REPS = 40;
static double secs() { return XeParts::secs(); }
static sycl::device gpu(bool xmx) { for (auto& p : sycl::platform::get_platforms()) if (p.get_backend() == sycl::backend::ext_oneapi_level_zero) for (auto& d : p.get_devices()) if (d.is_gpu() && d.has(sycl::aspect::ext_intel_matrix) == xmx) return d; throw std::runtime_error("no such graphics unit"); }
template <class T> static T* room(size_t n) { T* p = static_cast<T*>(_mm_malloc(n * sizeof(T) + 64, 64)); std::memset(static_cast<void*>(p), 1, n * sizeof(T)); return p; }
static double middle(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2] * 1e3; }
static std::vector<uint8_t> bytes(const Gguf& f, const std::string& n, uint64_t a = 0, uint64_t size = 0) { const Tensor& t = f.at(n); std::vector<uint8_t> r(size ? size : t.bytes); f.read(t.offset + a, r.data(), r.size()); return r; }

struct Swapper {  // the copies, and how fast they go
    std::atomic<bool> stop{false}, on{false}; std::atomic<uint64_t> moved{0}; std::thread t;
    explicit Swapper(bool wanted) { if (!wanted) return; t = std::thread([this] { sycl::queue q(gpu(true), sycl::property::queue::in_order()); const size_t B = 2040000, N = 100; std::vector<uint8_t*> home, at; auto* spare = sycl::malloc_device<uint8_t>(B, q);
        for (size_t i = 0; i < N; i++) { home.push_back(sycl::malloc_host<uint8_t>(B, q)); at.push_back(sycl::malloc_device<uint8_t>(B, q)); std::memset(home[i], int(i), B); } size_t i = 0; on = true;
        while (!stop) { for (int k = 0; k < 8; k++, i = (i + 37) % N) { const size_t o = (i * 7 + 3) % N; q.memcpy(spare, at[o], B); q.memcpy(at[o], home[i], B); q.memcpy(home[i], spare, B); } q.wait(); moved += 8 * 2 * B; }
        for (auto* p : home) sycl::free(p, q); for (auto* p : at) sycl::free(p, q); sycl::free(spare, q); }); while (!on) std::this_thread::sleep_for(std::chrono::milliseconds(10)); }
    ~Swapper() { stop = true; if (t.joinable()) t.join(); }
};
template <class F> static void measure(Swapper& s, const char* what, int gap_ms, F&& run) { std::vector<double> v; const double t0 = secs(); const uint64_t m = s.moved; for (int i = 0; i < REPS + 3; i++) { if (gap_ms) std::this_thread::sleep_for(std::chrono::milliseconds(gap_ms)); const double t = secs(); run(i); if (i > 2) v.push_back(secs() - t); }
    const double all = secs() - t0; std::sort(v.begin(), v.end()); printf("  %-44s %6.2f ms (fastest %.2f, slowest tenth %.2f)", what, middle(v), v[0] * 1e3, v[v.size() * 9 / 10] * 1e3); if (s.t.joinable()) printf(" | swapping meanwhile %.1f GB/s", double(s.moved - m) / all / 1e9); printf("\n"); }

static void on_cpu(const Gguf& f, Swapper& sw, int threads) {
    cpu::use_fast_cores(); cpu::Pool pool(threads, 60); const std::string b = "blk.40.";
    struct Mat { uint8_t* w; uint32_t type; int R, K; }; auto matrix = [&](const std::string& n, int R, int K, int e = 0) { const Tensor& t = f.at(n); const size_t rb = cpu::row_size(t.type, K), mine = cpu::packed_row(t.type, K); Mat m{room<uint8_t>(mine * R), t.type, R, K}; auto r = bytes(f, n, size_t(e) * rb * R, rb * R); if (!cpu::pack(t.type, r.data(), m.w, R, K)) throw std::runtime_error(n + ": cannot pack"); return m; };
    const Mat eh = matrix(b + "nextn.eh_proj.weight", E, 2 * E), mq = matrix(b + "attn_q.weight", 2 * H * HD, E), mk = matrix(b + "attn_k.weight", KH * HD, E), mv = matrix(b + "attn_v.weight", KH * HD, E), mo = matrix(b + "attn_output.weight", E, H * HD), sg = matrix(b + "ffn_gate_shexp.weight", FF, E), su = matrix(b + "ffn_up_shexp.weight", FF, E), sd = matrix(b + "ffn_down_shexp.weight", E, FF);
    std::vector<std::array<Mat, 3>> ex; for (int e = 0; e < EX; e++) ex.push_back({matrix(b + "ffn_gate_exps.weight", FF, E, e), matrix(b + "ffn_up_exps.weight", FF, E, e), matrix(b + "ffn_down_exps.weight", E, FF, e)});
    const Mat h6 = matrix("output.weight", V, E), h4 = matrix("token_embd.weight", V, E); float* router = room<float>(size_t(256) * E); { auto r = bytes(f, b + "ffn_gate_inp.weight"); std::memcpy(router, r.data(), r.size()); }
    const int MOST = 16384; auto *ck = room<int8_t>(size_t(KH) * MOST * HD), *cv = room<int8_t>(size_t(KH) * MOST * HD); auto *ks = room<float>(size_t(KH) * MOST * 8), *vs = room<float>(size_t(KH) * MOST * 8); std::mt19937 rng(3); for (size_t i = 0; i < size_t(KH) * MOST * HD; i++) ck[i] = int8_t(rng() % 101 - 50), cv[i] = int8_t(rng() % 101 - 50); for (size_t i = 0; i < size_t(KH) * MOST * 8; i++) ks[i] = vs[i] = 0.002f;
    std::normal_distribution<float> nd; auto *x0 = room<float>(2 * E), *x = room<float>(2 * E), *q = room<float>(2 * H * HD), *k = room<float>(KH * HD), *v = room<float>(KH * HD), *ao = room<float>(H * HD), *y = room<float>(E), *g = room<float>(9 * FF), *u = room<float>(9 * FF), *out = room<float>(9 * E), *logits = room<float>(V); for (int i = 0; i < 2 * E; i++) x0[i] = nd(rng);
    auto *xi = room<int8_t>(2 * H * HD), *ui = room<int8_t>(9 * FF); auto *xd = room<float>(512), *xs = room<float>(512), *ud = room<float>(9 * 16), *us = room<float>(9 * 16), *turned = room<float>(HD); for (int i = 0; i < HD; i++) turned[i] = 0.7071f;
    struct Job { const Mat* m; const int8_t* q; const float *d, *s; float* y; }; auto times = [&](const std::vector<Job>& j) { std::vector<std::pair<int, int>> p; for (int i = 0; i < int(j.size()); i++) for (int r = 0; r < j[i].m->R; r += 256) p.push_back({i, r}); pool.run(int(p.size()), [&](int n) { const Job& a = j[p[n].first]; cpu::Act in{a.q, a.d, a.s}; float* to = a.y; cpu::mul(a.m->type, a.m->w, a.m->K, p[n].second, std::min(a.m->R, p[n].second + 256), &in, 1, &to); }); };
    auto whole = [&](const Mat& m, float* to) { cpu::to_int8(x, m.K, 32, xi, xd, xs); times({{&m, xi, xd, xs, to}}); };
    std::vector<std::vector<float>> scores(H, std::vector<float>(MOST + 8)); double sink = 0;
    auto layer = [&](int i, int len) { pool.awake(true); cpu::rms_norm(x0, nullptr, 1e-6f, E, x); cpu::rms_norm(x0 + E, nullptr, 1e-6f, E, x + E); whole(eh, y); cpu::rms_norm(y, nullptr, 1e-6f, E, x); cpu::to_int8(x, E, 32, xi, xd, xs); times({{&mq, xi, xd, xs, q}, {&mk, xi, xd, xs, k}, {&mv, xi, xd, xs, v}});
        pool.run(H, [&](int h) { alignas(32) int8_t qi[HD]; float qd[8], qs[8]; float* a = q + h * HD; cpu::rms_norm(a, nullptr, 1e-6f, HD, a); cpu::turn(a, turned, HD); cpu::to_int8(a, HD, 32, qi, qd, qs); const size_t at = size_t(h / (H / KH)) * MOST; cpu::attend<HD>(qi, qd, ck + at * HD, ks + at * 8, cv + at * HD, vs + at * 8, len, 1.0f / 16, scores[h].data(), ao + h * HD); });
        cpu::to_int8(ao, H * HD, 32, xi, xd, xs); times({{&mo, xi, xd, xs, out}}); cpu::add_scaled(out, 1, y, E); cpu::rms_norm(y, nullptr, 1e-6f, E, x); cpu::to_int8(x, E, 32, xi, xd, xs);
        float r[256]; pool.run(16, [&](int n) { for (int e = n * 16; e < n * 16 + 16; e++) { __m256 s = _mm256_setzero_ps(); for (int c = 0; c < E; c += 8) s = _mm256_add_ps(s, _mm256_mul_ps(_mm256_loadu_ps(x + c), _mm256_loadu_ps(router + size_t(e) * E + c))); float z[8]; _mm256_storeu_ps(z, s); r[e] = z[0] + z[1] + z[2] + z[3] + z[4] + z[5] + z[6] + z[7]; } }); sink += r[i % 256];
        std::vector<const std::array<Mat, 3>*> mine; for (int e = 0; e < USED; e++) mine.push_back(&ex[(i * USED + e * 5) % EX]); const std::array<Mat, 3> shared{sg, su, sd}; mine.push_back(&shared);
        std::vector<Job> a; for (int e = 0; e <= USED; e++) { a.push_back({&(*mine[e])[0], xi, xd, xs, g + e * FF}); a.push_back({&(*mine[e])[1], xi, xd, xs, u + e * FF}); } times(a); a.clear();
        for (int e = 0; e <= USED; e++) { cpu::silu_mul(g + e * FF, u + e * FF, u + e * FF, FF); cpu::to_int8(u + e * FF, FF, 32, ui + e * FF, ud + e * 16, us + e * 16); a.push_back({&(*mine[e])[2], ui + e * FF, ud + e * 16, us + e * 16, out + e * E}); } times(a); for (int e = 0; e <= USED; e++) cpu::add_scaled(out + e * E, 0.1f, y, E); cpu::rms_norm(y, nullptr, 1e-6f, E, x); };
    auto head = [&](const Mat& m) { whole(m, logits); sink += cpu::largest(logits, m.R); };
    printf("processor, %d threads%s\n", pool.size(), sw.t.joinable() ? ", experts are being swapped" : "");
    for (int gap : {0, 20}) { printf(gap ? "  after a pause of 20 ms, as between two passes of the large model:\n" : "  one after another:\n"); measure(sw, "layer, 2,000 tokens of context", gap, [&](int i) { layer(i, 2000); pool.awake(false); }); measure(sw, "layer, 16,000 tokens of context", gap, [&](int i) { layer(i, 16000); pool.awake(false); });
        measure(sw, "layer (2,000) and head in Q6_K", gap, [&](int i) { layer(i, 2000); head(h6); pool.awake(false); }); measure(sw, "layer (2,000) and head in Q4_K", gap, [&](int i) { layer(i, 2000); head(h4); pool.awake(false); });
            for (int n : {32768, 65536}) { Mat part = h6; part.R = n; measure(sw, n == 32768 ? "layer and Q6_K head of 32,768 words" : "layer and Q6_K head of 65,536 words", gap, [&](int i) { layer(i, 2000); head(part); pool.awake(false); }); } }
    if (sink == 0.5) printf("\n");
}

struct Xe : XeParts { using XeParts::XeParts;
    Mat slice(const std::string& n, int R, int K, int e) { const Tensor& t = file.at(n); const size_t rb = cpu::row_size(t.type, K); Mat m; m.R = R; m.K = K; m.f = t.type == 12 ? xe::Fmt::Q4 : xe::Fmt::Q6; const size_t a = xe::weight_bytes(m.f, R, K), b = xe::scale_bytes(R, K); m.w = take<uint8_t>(a, dense_bytes); m.sup = take<sycl::half>(b / 2, dense_bytes); auto r = bytes(file, n, size_t(e) * rb * R, rb * R); std::vector<uint8_t> w(a); std::vector<sycl::half> s(b / 2);
        with(m.f, [&]<xe::Fmt F> { for (int i = 0; i < R; i++) xe::pack_row<F>(r.data() + size_t(i) * rb, i, K, w.data(), s.data()); }); q.memcpy(m.w, w.data(), a); q.memcpy(m.sup, s.data(), b).wait(); return m; }
    void run() {  // 16 heads of 256 numbers are taken as 32 of 128: the kernels know no others, and the work is the same
        const std::string b = "blk.40."; const Mat eh = matrix(b + "nextn.eh_proj.weight", E, 2 * E), mq = matrix(b + "attn_q.weight", 2 * H * HD, E), mk = matrix(b + "attn_k.weight", KH * HD, E), mv = matrix(b + "attn_v.weight", KH * HD, E), mo = matrix(b + "attn_output.weight", E, H * HD), sg = matrix(b + "ffn_gate_shexp.weight", FF, E), su = matrix(b + "ffn_up_shexp.weight", FF, E), sd = slice(b + "ffn_down_shexp.weight", E, FF, 0);
        std::vector<std::array<Mat, 3>> ex; for (int e = 0; e < EX; e++) ex.push_back({slice(b + "ffn_gate_exps.weight", FF, E, e), slice(b + "ffn_up_exps.weight", FF, E, e), slice(b + "ffn_down_exps.weight", E, FF, e)}); const Mat h6 = matrix("output.weight", V, E), h4 = matrix("token_embd.weight", V, E);
        const int MOST = 16384 + 32, H2 = 32, KH2 = 4; uint64_t z = 0; xe::Cache<128> c{take<int8_t>(size_t(KH2) * MOST * 128, z), take<int8_t>(size_t(KH2) * MOST * 128, z), take<float>(size_t(KH2) * MOST * xe::PARTS, z), take<float>(size_t(KH2) * MOST * xe::PARTS, z), MOST}; q.memset(c.k, 3, size_t(KH2) * MOST * 128); q.memset(c.v, 5, size_t(KH2) * MOST * 128); q.fill(c.ks, 0.002f, size_t(KH2) * MOST * xe::PARTS); q.fill(c.vs, 0.002f, size_t(KH2) * MOST * xe::PARTS).wait();
        std::vector<float> one(2 * E, 1.0f), rnd(2 * E); std::mt19937 rng(3); std::normal_distribution<float> nd; for (auto& v : rnd) v = nd(rng); float *n1 = place(one), *x0 = take<float>(2 * E, z, true), *x = take<float>(2 * E, z), *qf = take<float>(2 * H * HD, z), *k = take<float>(KH * HD, z), *v = take<float>(KH * HD, z), *g = take<float>(9 * FF, z), *u = take<float>(9 * FF, z), *logits = take<float>(V, z, true), *qs = take<float>(H2 * xe::PARTS, z), *part_ = take<float>(size_t(H2) * 140 * 192, z), *dev = take<float>(2 * E, z); std::memcpy(x0, rnd.data(), rnd.size() * 4);
        auto *xi = take<int8_t>(16 * E, z), *qi = take<int8_t>(H2 * 128, z); REC_ = take<float>(16 * E, z); double sink = 0;
        auto layer = [&](int i, int len) { q.memcpy(dev, x0, 2 * E * 4); xe::quant(q, dev, n1, 1e-6f, nullptr, 2 * E, 1, xi, REC_); times(eh, xi, x, 1); xe::quant(q, x, n1, 1e-6f, nullptr, E, 1, xi, REC_); xe::mul_all<3>(q, {part(mq, qf), part(mk, k), part(mv, v)}, E, xi, REC_, 1);
            xe::prepare<128>(q, qf, k, v, nullptr, len, 1, H2, KH2, qi, qs, c, n1, n1, 1e-6f); const int chunks = xe::attend<128>(q, qi, qs, c, len, 1, H2, KH2, len > 4000 ? 1024 : 128, part_, nullptr); xe::join_quant<128>(q, part_, chunks, H2, 1, xi, REC_); times(mo, xi, x, 1, nullptr, true); xe::quant(q, x, n1, 1e-6f, nullptr, E, 1, xi, REC_);
            std::array<xe::Part, 18> p; const std::array<Mat, 3>* mine[9]; const std::array<Mat, 3> shared{sg, su, sd}; for (int e = 0; e < 9; e++) { mine[e] = e == 8 ? &shared : &ex[(i * USED + e * 5) % EX]; p[2 * e] = part((*mine[e])[0], g + e * FF); p[2 * e + 1] = part((*mine[e])[1], u + e * FF); } xe::mul_all<18>(q, p, E, xi, REC_, 1);
            for (int e = 0; e < 9; e++) { xe::quant(q, u + e * FF, nullptr, 0, g + e * FF, FF, 1, xi, REC_); times((*mine[e])[2], xi, x, 1, nullptr, true); } xe::quant(q, x, n1, 1e-6f, nullptr, E, 1, xi, REC_); };
        auto head = [&](const Mat& m) { times(m, xi, logits, 1); q.wait_and_throw(); sink += cpu::largest(logits, m.R); };
        Swapper sw(false);
        printf("%s%s\n", q.get_device().get_info<sycl::info::device::name>().c_str(), sw.t.joinable() ? ", experts are being swapped" : "");
        for (int gap : {0, 20}) { printf(gap ? "  after a pause of 20 ms:\n" : "  one after another:\n"); measure(sw, "layer, 2,000 tokens of context", gap, [&](int i) { layer(i, 2000); q.wait_and_throw(); }); measure(sw, "layer, 16,000 tokens of context", gap, [&](int i) { layer(i, 16000); q.wait_and_throw(); });
            measure(sw, "layer (2,000) and head in Q6_K", gap, [&](int i) { layer(i, 2000); head(h6); }); measure(sw, "layer (2,000) and head in Q4_K", gap, [&](int i) { layer(i, 2000); head(h4); });
                for (int n : {32768, 65536}) { Mat part = h6; part.R = n; measure(sw, n == 32768 ? "layer and Q6_K head of 32,768 words" : "layer and Q6_K head of 65,536 words", gap, [&](int i) { layer(i, 2000); head(part); }); } } if (sink == 0.5) printf("\n"); release(); }
};
int main(int argc, char** argv) { setvbuf(stdout, nullptr, _IONBF, 0); try {
    if (argc < 3) { printf("bench_mtp <draft file.gguf> cpu|xe [swap]\n"); return 2; } const std::string dev = argv[2]; const Gguf f(argv[1]);
    if (dev == "swap") { Swapper s(true); const int n = argc > 3 ? std::atoi(argv[3]) : 20; for (int i = 0; i < n; i++) { const uint64_t m = s.moved; std::this_thread::sleep_for(std::chrono::seconds(1)); printf("%.1f ", double(s.moved - m) / 1e9); } printf("GB/s, second by second\n"); return 0; }
    if (dev == "xe") { Xe x(sycl::queue(gpu(false), sycl::property::queue::in_order()), argv[1]); x.run(); } else for (int t : {10}) { Swapper sw(argc > 3); on_cpu(f, sw, t); }
    return 0; } catch (const std::exception& e) { printf("ERROR: %s\n", e.what()); return 1; } }
