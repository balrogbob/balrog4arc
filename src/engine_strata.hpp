// What the engines for .strata models (engine_hy4.hpp, engine_ling.hpp) share. The experts take 80 GB, so few are in VRAM and many not even in RAM; expert_store.hpp
// moves them. That takes most of the time, so passes are not recorded: each layer waits for its router's choice, then runs the experts that are there while the others
// are fetched. A pass is one token, or up to `cap` of them; the matrix kernels then work on multiples of 16, and the rows filled up are ignored.
#pragma once
#include "expert_store.hpp"
#include "prune.hpp"
#include "cpu_strata.hpp"  // after loader.hpp: it brings in windows.h
#include "kernels_hy4.hpp"
#include "kernels_inkling.hpp"
#include "module_lists.hpp"
#include <functional>
#include <map>
#include <sstream>

namespace b4a {
struct KvPair { const char* name; int bits; };  // of the 512 compressed values of a row, in the layers that see everything
inline const KvPair& find_kv(const std::string& n) { static const KvPair k[] = {{"fp16", 16}, {"tq4", 4}, {"tq3", 3}, {"tq2", 2}}; if (n == "int8") return k[0]; for (auto& x : k) if (n == x.name) return x; throw std::runtime_error("this model's cache is fp16 (the same as int8 here), tq4, tq3 or tq2, not " + n); }

template <class C> class StrataEngine {
public:
    struct MarkTop { int pos, last, past[2], shift, tail[12]; bool whole; };  // shift: what a position is ahead of its place in the cache, after images. tail: the last 4 tokens' positions
    struct Mark : MarkTop { std::unique_ptr<uint8_t[]> data; size_t size = 0; };
    struct Status { int pos, ctx, resident, experts, experts_ram, lodging; double planned, runtime, dense, hot, free, uses = 0, uses_ram = 0, copied = 0; };
protected:
    static constexpr int MOST = 4096, JOBS = 256;
    struct Mat { const uint8_t* w = nullptr; uint32_t type = 0; int N = 0, K = 0; };
    struct Shape { int width, used, experts, in, lat, out; } S;  // width: the model's. An expert goes from `in` values over 2 * lat and lat to `out`
    sycl::queue q; Gguf file; VramArenas vram; int ctx, cap; const Json* conf; ExpertStore store; std::vector<uint8_t> emb_store; uint32_t emb_type = 0; size_t emb_row = 0; uint64_t dense_bytes = 0, runtime_bytes = 0; std::vector<void*> pinned;

    // ---- Loading: everything is planned first, then the blocks are allocated and filled.
    struct Want { Slot slot; std::function<void(uint8_t*)> set; std::function<void()> load; }; std::vector<Want> wants; std::vector<uint8_t> raw; uint8_t* stage = nullptr; size_t stage_size = 64 * MiB;
    template <class T> T* pin(size_t n) { auto* p = sycl::aligned_alloc_host<T>(4096, n, q); if (!p) throw BudgetError("could not pin " + fmt_gib(n * sizeof(T)) + " of system RAM"); pinned.push_back(p); return p; }
    void want(uint64_t bytes, const std::string& what, uint64_t& sum, std::function<void(uint8_t*)> set, std::function<void()> load = nullptr) { wants.push_back({vram.plan(bytes, what), std::move(set), std::move(load)}); sum += bytes; }
    template <class T> void runtime(T*& p, size_t n) { want(n * sizeof(T), "working memory", runtime_bytes, [&p](uint8_t* a) { p = reinterpret_cast<T*>(a); }); }
    void read_file(uint64_t at, uint64_t n) { if (raw.size() < n) raw.resize(n); constexpr uint64_t P = 8 * MiB; parallel_for(int((n + P - 1) / P), [&](int i) { file.read(at + i * P, raw.data() + i * P, std::min(P, n - i * P)); }, 4); }
    void ask(const char* k, double v) const { if (conf->at(k).num() != v) throw std::runtime_error(file.path + ": " + k + " is not " + std::to_string(v)); }
    std::vector<float> floats(const std::string& n) {
        const Tensor& t = file.at(n); const size_t K = t.dims[0]; size_t N = 1; for (size_t i = 1; i < t.dims.size(); i++) N *= t.dims[i]; const size_t rb = t.bytes / N; read_file(t.offset, t.bytes); std::vector<float> v(K * N);
        if (t.type == 1009) { for (size_t r = 0; r < N; r++) { float d; std::memcpy(&d, &raw[r * 4], 4); for (size_t i = 0; i < K; i++) v[r * K + i] = d * float(int8_t(raw[N * 4 + r * K + i])); } return v; }  // rows of int8, all their scales first
        parallel_for(int(N), [&](int r) { any_row(t.type, raw.data() + r * rb, int(K), &v[r * K]); }, 8); return v; }
    void send(void* to, const void* from, size_t n) { q.memcpy(to, from, n).wait(); }
    void floats(const float*& p, const std::string& n, size_t count, std::function<std::vector<float>(std::vector<float>)> change = nullptr) { want(count * 4, n, dense_bytes, [&p](uint8_t* a) { p = reinterpret_cast<float*>(a); }, [this, &p, n, count, change] { auto v = floats(n); if (v.size() != count) throw std::runtime_error(n + ": unexpected shape"); if (change) v = change(std::move(v)); send(const_cast<float*>(p), v.data(), count * 4); }); }
    void halves(const half*& p, const std::string& s, int N, int K) {
        const size_t n = ink::half_size(N, K); want(n * 2, s, dense_bytes, [&p](uint8_t* a) { p = reinterpret_cast<half*>(a); }, [this, &p, s, N, K, n] { std::vector<half> o(n); auto v = floats(s); if (v.size() != size_t(N) * K) throw std::runtime_error(s + ": unexpected shape"); for (int r = 0; r < N; r++) ink::half_pack(&v[size_t(r) * K], r, K, o.data()); send(const_cast<half*>(p), o.data(), n * 2); }); }
    // What makes keys and values from a compressed row, [heads * (NP + V)][512], as 16-bit floats: the part for the keys turned around, for the questions, and the one for the values.
    // mixed: for a cache of 4 bits or less, whose rows are mixed (kernels_tq.hpp).
    void unfold(const half*& kq, const half*& kv, const std::string& s, int heads, int NP, int V, bool mixed) {
        using hy4::LATENT; const size_t a = size_t(heads) * LATENT * NP, b = size_t(heads) * V * LATENT; want(a * 2, s, dense_bytes, [&kq](uint8_t* p) { kq = reinterpret_cast<half*>(p); });
        want(b * 2, s, dense_bytes, [&kv](uint8_t* p) { kv = reinterpret_cast<half*>(p); }, [=, this, &kq, &kv] { auto v = floats(s); const int R = NP + V; if (v.size() != size_t(heads) * R * LATENT) throw std::runtime_error(s + ": unexpected shape"); if (mixed) parallel_for(heads, [&](int h) { tq_mix_host(&v[size_t(h) * R * LATENT], size_t(R) * LATENT); }, 8); std::vector<half> x(a), y(b);
            parallel_for(heads, [&](int h) { const float* m = &v[size_t(h) * R * LATENT]; std::vector<float> row(NP); for (int r = 0; r < LATENT; r++) { for (int i = 0; i < NP; i++) row[i] = m[size_t(i) * LATENT + r]; ink::half_pack(row.data(), r, NP, &x[size_t(h) * LATENT * NP]); } for (int r = 0; r < V; r++) ink::half_pack(m + size_t(NP + r) * LATENT, r, LATENT, &y[size_t(h) * V * LATENT]); }, 8);
            send(const_cast<half*>(kq), x.data(), a * 2); send(const_cast<half*>(kv), y.data(), b * 2); }); }
    void matrix(Mat& m, const std::string& n, int N, int K) {
        const Tensor& t = file.at(n); if (t.dims.size() != 2 || int(t.dims[0]) != K || int(t.dims[1]) != N) throw std::runtime_error(n + ": unexpected shape"); m.type = t.type; m.N = N; m.K = K; size_t bytes = 0;
        if (!pick(typename C::Mixed{}, [&](auto f) { return uint32_t(MTr<decltype(f)::F>::type) == t.type; }, [&](auto f) { bytes = m_bytes<decltype(f)::F>(N, K); })) throw std::runtime_error(n + ": no kernel for its format"); stage_size = std::max(stage_size, bytes);
        want(bytes, n, dense_bytes, [&m](uint8_t* a) { m.w = a; }, [this, &m, n, bytes] { const Tensor& t = file.at(n); const size_t rb = t.bytes / t.dims[1]; read_file(t.offset, t.bytes); std::memset(stage, 0, bytes); const int U = m.K / 256;
            with_mfmt(m.type, [&]<MFmt F> { parallel_for((m.N + 63) / 64, [&](int k) { for (int r = k * 64; r < std::min(m.N, k * 64 + 64); r++) for (int u = 0; u < U; u++) m_pack<F>(raw.data() + r * rb + u * (rb / U), stage + (size_t(r / 16) * U + u) * m_unit<F>(), r % 16); }, 12); }); send(const_cast<uint8_t*>(m.w), stage, bytes); }); }
    void embeddings(const std::string& n) { const Tensor& t = file.at(n); emb_type = t.type; emb_row = t.bytes / t.dims[1]; read_file(t.offset, t.bytes); emb_store.assign(raw.begin(), raw.begin() + t.bytes); }
    void fill() { vram.commit(); for (auto& w : wants) w.set(vram.ptr(w.slot)); stage = sycl::malloc_host<uint8_t>(stage_size, q); if (!stage) throw BudgetError("could not pin staging memory"); struct Free { sycl::queue& q; uint8_t*& p; ~Free() { sycl::free(p, q); p = nullptr; } } done{q, stage}; for (auto& w : wants) if (w.load) w.load(); wants.clear(); }

    // ---- Working memory. Steps that follow each other use the same block: each begins at shared_at = 0.
    struct Shared { std::function<void(uint8_t*)> set; size_t at; }; std::vector<Shared> shared; size_t shared_at = 0, shared_size = 0;
    template <class T> void share(T*& p, size_t n) { shared.push_back({[&p](uint8_t* a) { p = reinterpret_cast<T*>(a); }, shared_at}); shared_at += (n * sizeof(T) + 63) & ~size_t(63); shared_size = std::max(shared_size, shared_at); }
    void input(ActM& a, size_t n, int K, bool sharing) { auto get = [&]<class T>(T*& p, size_t c) { if (sharing) share(p, c); else runtime(p, c); }; get(a.q, n * K); get(a.d, n * K / 128); a.s = nullptr; }
    void share_all() { want(shared_size, "working memory", runtime_bytes, [this](uint8_t* a) { for (auto& s : shared) s.set(a + s.at); }); }
    size_t max_jobs(size_t n) const { return n * S.used / 8 + S.experts + n * S.used / 1024 + 16; }

    static ActM part(const ActM& a, int t, int K) { return {a.q + size_t(t) * K, a.d + size_t(t) * K / 128, nullptr}; }
    void mat(const Mat& m, const ActM& x, int n, float* y) {
        const int Q = mixed_split(m.K, m.N); if (!pick(typename C::Mixed{}, [&](auto f) { return uint32_t(MTr<decltype(f)::F>::type) == m.type; }, [&](auto f) { constexpr MFmt F = decltype(f)::F; if (n == 1) mixed_mv<F, 1>(q, m.w, m.N, m.K, Q, x, y, nullptr); else mixed_batch<F>(q, m.w, m.N, m.K, x, n, y, nullptr); })) throw std::logic_error("no kernel for a matrix"); }
    void half_mat(const half* w, const half* x, float* y, int N, int K, int n) { ink::HJobs h{}; h.j[0] = {w, x, y}; if (K / 16 % 16 == 0) ink::half_mm<16>(q, 1, h, N, K, n); else ink::half_mm<4>(q, 1, h, N, K, n); }
    template <int K, class Fn> void quant(int n, ActM o, Fn f) { q.parallel_for(sycl::nd_range<1>(size_t(n) * K / 8, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t g = it.get_group_linear_id(); float v[8]; _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] = f(sg, g * 128 + r * 16); m_quant<K, false>(sg, int(sg.get_local_linear_id()), v, g / (K / 128), int(g % (K / 128)), o); }); }

    // ---- Experts.
    float *Y1, *Y2; int *TOK, *WHERE, *IDS; uint8_t** EXP; ActM XJ, SA; int *host_ids = nullptr, *host_tok = nullptr, *host_where = nullptr; uint8_t** host_exp = nullptr;
    void share_experts(size_t n) { const size_t j = max_jobs(n), J = size_t(JOBS) * 8; share(EXP, j); share(TOK, j * 8); share(WHERE, n * S.used); input(XJ, J, S.in, true); input(SA, J, S.lat, true); share(Y1, J * 2 * S.lat); share(Y2, j * 8 * S.out); }
    void pin_experts(size_t n) { host_ids = pin<int>(n * S.used); host_where = pin<int>(n * S.used); host_exp = pin<uint8_t*>(max_jobs(n)); host_tok = pin<int>(max_jobs(n) * 8); hire(n); }
    // The CPU's share: experts that wait in RAM, for up to CHUNK uses at a time.
    static constexpr int CHUNK = 1024; std::unique_ptr<cpu::Pool> pool; cpu::SExperts cpu_run; std::vector<cpu::SExpert> cpu_ex; std::vector<cpu::SUse> cpu_uses; std::vector<cpu::SAct> cpu_act; std::vector<int8_t> cpu_q; std::vector<float> cpu_d; std::vector<int> cpu_s; int8_t* host_q = nullptr; float *host_d = nullptr, *host_y[2] = {}; sycl::event y_sent[2]; int y_turn = 0;
    void hire(size_t n) {
        const char *on = std::getenv("B4A_CPU_EXPERTS"), *c = std::getenv("B4A_CPU_THREADS"); if ((on && *on == '0') || cpu::isa() == cpu::Isa::None) return; const int K = S.in; host_q = pin<int8_t>(n * K); host_d = pin<float>(n * K / 128); for (auto& y : host_y) y = pin<float>(size_t(CHUNK) * S.out); cpu_q.resize(n * K); cpu_d.resize(n * K / 64); cpu_s.resize(cpu_d.size()); cpu_act.resize(n);
        pool = std::make_unique<cpu::Pool>(std::clamp(c ? std::atoi(c) : cpu::fast_cores().empty() ? std::min(12, int(std::thread::hardware_concurrency())) : int(cpu::fast_cores().size()), 1, 64)); cpu::use_fast_cores(); store.waiting_for_drive = [this](bool on) { pool->awake(!on); }; }
    // The inputs of n tokens as the card packs them (m_quant), row by row.
    void cpu_inputs(int n) {
        const int K = S.in; pool->run(n, [&](int t) { const size_t g = size_t(t / 8), e = size_t(t % 8); int8_t* o = &cpu_q[size_t(t) * K]; float* d = &cpu_d[size_t(t) * K / 64]; int* z = &cpu_s[size_t(t) * K / 64]; for (int b = 0; b < K / 128; b++) { const int8_t* f = host_q + g * K * 8 + size_t(b) * 1024 + e * 32; for (int r = 0; r < 8; r++) std::memcpy(o + b * 128 + r * 16, f + r / 2 * 256 + (r & 1) * 16, 16); d[b * 2] = d[b * 2 + 1] = host_d[g * (K / 16) + size_t(b) * 8 + e];
                for (int h = 0; h < 2; h++) { int a = 0; for (int i = 0; i < 64; i++) a += o[b * 128 + h * 64 + i]; z[b * 2 + h] = a; } } cpu_act[t] = {o, d, z}; }); }
    // Runs what the router chose for n of N tokens, IDS: [t][used]. x: their input. between(J, T, experts, tokens): from Y1 to SA. Y2 gets the results, WHERE their rows.
    // chosen: the copy of IDS to host_ids. limit, fold: what `between` does, for the CPU (s_between).
    // B4A_ROUTES_SAVE, B4A_ROUTES: a file for the routers' choices, to write, or to use instead of theirs: the same work again for a speed test.
    std::unique_ptr<FILE, int (*)(FILE*)> routes_in{std::getenv("B4A_ROUTES") ? fopen(std::getenv("B4A_ROUTES"), "rb") : nullptr, [](FILE* f) { return f ? fclose(f) : 0; }}, routes_out{std::getenv("B4A_ROUTES_SAVE") ? fopen(std::getenv("B4A_ROUTES_SAVE"), "wb") : nullptr, [](FILE* f) { return f ? fclose(f) : 0; }};
    void routes(int k) { if (routes_out) fwrite(host_ids, 4, size_t(k), routes_out.get()); if (routes_in && fread(host_ids, 4, size_t(k), routes_in.get()) != size_t(k)) throw std::runtime_error("the file of choices is over"); }
    template <class Fn> void run_experts(int layer, int N, int n, const ActM& x, sycl::event chosen, float limit, bool fold, Fn&& between) {
        const int used = S.used, LAT = S.lat, TO = S.out, FROM = S.in; sycl::event in[2]; if (pool) { const size_t rows = N == 1 ? 8 : size_t(N); in[0] = q.memcpy(host_q, x.q, rows * FROM); in[1] = q.memcpy(host_d, x.d, rows * FROM / 32); } chosen.wait_and_throw(); std::vector<std::vector<int>> of(S.experts); routes(n * used);
        for (int i = 0; i < n * used; i++) { const int e = host_ids[i]; if (e < 0 || e >= S.experts) throw std::runtime_error("the router chose no valid expert (layer " + std::to_string(layer) + "). The values before it are not finite"); of[e].push_back(i); }
        std::vector<int> list, counts; for (int e = 0; e < S.experts; e++) if (!of[e].empty()) { list.push_back(e); counts.push_back(int(of[e].size())); } const int T = N == 1 ? 1 : 8; int at = 0; std::fill(host_where, host_where + size_t(N) * used, -1); lap("wait");
        store.visit(layer, list, counts, [&](const std::vector<ExpertStore::Come>& lot) { lap("experts brought");
            for (auto& d : store.kinds) { int from = at; auto launch = [&] { const int J = at - from; if (!J) return; q.memcpy(EXP + from, host_exp + from, size_t(J) * 8); q.memcpy(TOK + size_t(from) * 8, host_tok + size_t(from) * 8, size_t(J) * 32); uint8_t** e = EXP + from; const int* t = TOK + size_t(from) * 8; float* y = Y2 + size_t(from) * T * TO; if (T == 8) expert_gather(q, J, FROM, t, x, XJ);
                    if (!pick(typename C::Experts{}, [&](auto f) { return decltype(f)::GU == d.gu && decltype(f)::DN == d.dn; }, [&](auto f) { constexpr MFmt A = strata_fmt(decltype(f)::GU), B = strata_fmt(decltype(f)::DN); if (T == 1) expert_mat<A, 1, 1>(q, J, e, LAT * 2, 2 * LAT, FROM, x, true, Y1); else expert_mat<A, 8, 4>(q, J, e, LAT * 2, 2 * LAT, FROM, XJ, false, Y1);
                        between(J, T, e, t); if (T == 1) expert_mat<B, 1, 1>(q, J, e, d.down, TO, LAT, SA, false, y); else expert_mat<B, 8, 4>(q, J, e, d.down, TO, LAT, SA, false, y); })) throw std::logic_error("no kernel for an expert"); from = at; };
                for (auto& c : lot) { if (&store.kind_of(layer, c.e) != &d) continue; const auto& u = of[c.e]; for (size_t i = 0; i < u.size(); i += T) { host_exp[at] = c.at; for (int t = 0; t < 8; t++) { const bool real = t < T && i + t < u.size(); host_tok[at * 8 + t] = real ? u[i + t] / used : -1; if (real) host_where[u[i + t]] = at * T + t; } if (++at - from == JOBS) launch(); } } launch(); } lap("experts"); }, !pool ? std::function<void(const std::vector<ExpertStore::Come>&)>() : [&](const std::vector<ExpertStore::Come>& stay) {
            for (auto& e : in) e.wait_and_throw(); cpu_inputs(n); cpu_ex.clear(); cpu_uses.clear(); std::vector<int> whose; auto send_off = [&] { if (cpu_uses.empty()) return; const int b = y_turn++ % 2, J = int(cpu_uses.size()); y_sent[b].wait(); cpu_run.run(*pool, cpu_ex, cpu_uses, cpu_act.data(), FROM, LAT, TO, limit, fold, host_y[b]); y_sent[b] = q.memcpy(Y2 + size_t(at) * T * TO, host_y[b], size_t(J) * TO * 4); for (int i = 0; i < J; i++) host_where[whose[i]] = at * T + i; at += (J + T - 1) / T; cpu_ex.clear(); cpu_uses.clear(); whose.clear(); };
            for (auto& c : stay) { const auto& d = store.kind_of(layer, c.e); int own = -1; for (int u : of[c.e]) { if (int(cpu_uses.size()) == CHUNK) { send_off(); own = -1; } if (own < 0) { own = int(cpu_ex.size()); cpu_ex.push_back({c.at, d.gu, d.dn, d.down}); } cpu_uses.push_back({own, u / used}); whose.push_back(u); } } send_off(); lap("experts on the CPU"); });
        q.memcpy(WHERE, host_where, size_t(N) * used * 4);
    }
    static constexpr MFmt strata_fmt(int b) { return b == 3 ? MFmt::S3_K : b == 4 ? MFmt::S4_K : b == 5 ? MFmt::S5_K : b == 6 ? MFmt::S6_K : MFmt::S8_K; }

    // ---- Passes. body: from U, [t][width] embeddings, to LOGIT and NEXT when `out`. after(what, layer) is for traces.
    using After = std::function<void(char, int)>; float *U, *LOGIT, *TMP; int* NEXT; float *host_x = nullptr, *host_logits = nullptr; int* host_next = nullptr; int pos = 0, last_next = 0, past[2] = {-1, -1}; const float* given = nullptr; const int* given_at = nullptr; int *AT, *pin_at = nullptr, shift = 0; std::vector<int> own_at;
    virtual void body(const int* t, int N, int n, bool out, const After& after) = 0; virtual void begin(const int*, int) {} virtual void copy_state(uint8_t* at, bool out, int p, bool whole) = 0; virtual size_t state_bytes(bool whole, int p) const = 0; virtual void clear() {} virtual void blank() = 0; virtual void hold() {} virtual void unhold() {} virtual std::pair<const float*, int> watch() const = 0; virtual std::string more() const { return ""; }
    uint64_t bulk_n = 0, single_n = 0; double bulk_s = 0, single_s = 0, lap_t = 0; bool prof = std::getenv("B4A_PROF") != nullptr, timing = false; std::map<std::string, double> laps[2]; int which = 0;
    static double secs() { return Model::secs(); }
    void lap(const char* name) { if (!timing) return; q.wait_and_throw(); const double t = secs(); laps[which][name] += t - lap_t; lap_t = t; }
    void embed(int id, float* o) const { if (id < 0) { std::memcpy(o, given + size_t(-1 - id) * S.width, size_t(S.width) * 4); return; } if (id >= C::VOCAB) throw std::runtime_error("token " + std::to_string(id) + " is outside the vocabulary"); any_row(emb_type, emb_store.data() + size_t(id) * emb_row, S.width, o); }
    void pass(const int* t, int n, bool out, const After& after = nullptr) {
        drop(); if (pos + n > ctx) throw std::runtime_error("the context is full"); const double a = secs(); const int N = n == 1 ? 1 : (n + 15) / 16 * 16, E = S.width; struct Rest { cpu::Pool* p; ~Rest() { if (p) p->awake(false); } } rest{pool.get()}; if (pool) pool->awake(true); q.wait_and_throw(); timing = prof; which = n == 1; lap_t = secs(); begin(t, n);
        parallel_for(N, [&](int i) { float* x = host_x + size_t(i) * E; if (i < n) embed(t[i], x); else std::memset(x, 0, size_t(E) * 4); }, n > 32 ? 8 : 1); for (int i = 0; i < N * 3; i++) pin_at[i] = given_at && i < n * 3 ? given_at[i] : pos + i / 3 + shift; std::copy(pin_at, pin_at + N * 3, &own_at[size_t(pos) * 3]); q.memcpy(AT + size_t(pos) * 3, pin_at, size_t(N) * 12); q.memcpy(U, host_x, size_t(N) * E * 4); lap("tokens in"); body(t, N, n, out, after); q.wait_and_throw(); timing = false; pos += n; auto kept = [](int x) { return x < 0 ? -2 : x; }; past[0] = n > 1 ? kept(t[n - 2]) : past[1]; past[1] = kept(t[n - 1]);  // -2: a piece of an image, -1: nothing
        (n == 1 ? single_s : bulk_s) += secs() - a; (n == 1 ? single_n : bulk_n) += uint64_t(n);
    }
    void runtime_common() { runtime(U, size_t(std::max(cap, 16)) * S.width); runtime(LOGIT, size_t(16) * C::VOCAB + 16); runtime(TMP, 2 * (C::VOCAB / 1024 + 2)); runtime(NEXT, W); runtime(AT, size_t(ctx + 32) * 3); own_at.assign(size_t(ctx + 32) * 3, 0); }
    void pin_common() { host_x = pin<float>(size_t(cap) * S.width); host_logits = pin<float>(size_t(W) * C::VOCAB); host_next = pin<int>(W); pin_at = pin<int>(size_t(cap) * 3); pin_experts(cap); }
    // Checking guesses: `asked` tokens of `said` are in the pass that is not settled yet, which began at `from`. tops: for how many of a pass's last tokens the head runs.
    static constexpr int W = 8; int asked = 0, said[W] = {}, from = 0, before[2] = {}, tops = 1, hints[W] = {}, hint_n = 0;
    // The state after the first k tokens of the last pass, when it has moved on after more. hold() was called before that pass.
    virtual void redo(int) {}
    void drop() { if (asked) { asked = 0; unhold(); } }
    void ask(const int* t, int m) { drop(); from = pos; before[0] = past[0]; before[1] = past[1]; hold(); struct Rest { int& r; ~Rest() { r = 1; } } rest{tops}; tops = m; pass(t, m, true); std::copy(t, t + m, said); asked = m; pos = from; past[0] = before[0]; past[1] = before[1]; }
    void settle(int k) { if (k < asked) redo(k); asked = 0; pos = from + k; past[0] = k > 1 ? said[k - 2] : before[1]; past[1] = said[k - 1]; }

    int bits;
    StrataEngine(sycl::queue qq, const std::string& path, const LoadOptions& o, int context, int batch, Shape s, int bits_) : S(s), q(qq), file(path), vram(qq, o.reserve, o.limit), ctx((context + 15) / 16 * 16), cap(std::clamp(batch / 32 * 32, 32, MOST)),
        conf(file.strata.at("config").get("text_config") ? &file.strata.at("config").at("text_config") : &file.strata.at("config")), store(q, file, vram, {2 * s.lat, s.in, s.out, s.lat, s.lat * 2}), bits(bits_) {
        if (file.signature() != C::signature) throw std::runtime_error(path + ": this module was built for a different file"); check_device(q.get_device()); if (store.per != s.experts) throw std::runtime_error(path + ": an unexpected number of experts"); }
    virtual ~StrataEngine() { if (const char* f = std::getenv("B4A_SAVE_PROFILE")) try { store.save_profile(f); fprintf(stderr, "%s\n", stats().c_str()); } catch (...) {} try { q.wait(); } catch (...) {} for (void* p : pinned) sycl::free(p, q); }

    // biases: of the layers with experts, in order.
    void leave_out(const std::string& profile, const std::vector<const float*>& biases, int group) {
        bias_of = biases; group_of = group; for (auto* b : biases) { true_bias.emplace_back(store.per); q.memcpy(true_bias.back().data(), b, size_t(store.per) * 4).wait_and_throw(); }
        const char* w = drop_wish(); if (!w) return; const int per = store.per; const size_t all = size_t(store.layers) * per; std::vector<uint8_t> out; if (biases.size() != size_t(store.layers)) throw std::logic_error("leave_out: layers");
        if (std::string(w) == "file") { const auto away = store.only_in_file(); out = drop_in_order(away, away.size(), all, group, group / 4); fprintf(stderr, "[experiment] %zu of %zu experts are left out; %zu were only in the file\n", size_t(std::count(out.begin(), out.end(), 1)), all, away.size()); } else out = drop_least_used(profile, all, 0, group, group / 4);
        shut(out);
    }
    std::vector<const float*> bias_of; std::vector<std::vector<float>> true_bias; int group_of = 0; bool lacking = false;
    void shut(const std::vector<uint8_t>& out) { for (int l = 0; l < store.layers; l++) { auto b = true_bias[l]; for (int e = 0; e < store.per; e++) if (out[size_t(l) * store.per + e]) b[e] = -1e9f; q.memcpy(const_cast<float*>(bias_of[l]), b.data(), b.size() * 4).wait_and_throw(); } }

public:
    // Leaves out this many percent of the experts that are not in VRAM, the least used first by the profile; 0 brings all back, -1 leaves out just enough that nothing has to be read from the drive. Of every group of experts a quarter stays. w: the numbers of Thin in serve.hpp, of which only the first means something here.
    int leave_out(const int* w) { return leave_out(w[0]); }
    int leave_out(int percent) {
        const bool automatic = percent < 0; percent = std::clamp(percent, 0, 100); if (true_bias.empty() || (!percent && !automatic && !lacking)) return 0; q.wait_and_throw(); const auto away = store.not_in_vram(), file = store.only_in_file(); const size_t all = size_t(store.layers) * store.per, file_n = file.size(); std::vector<uint8_t> slow(all); for (int id : file) slow[size_t(id)] = 1;
        const auto out = drop_in_order(away, automatic ? enough_for(away, slow, group_of, group_of / 4) : away.size() * size_t(percent) / 100, all, group_of, group_of / 4); shut(out); lacking = percent > 0 || automatic;
        size_t n = 0, waits = 0; for (int id : away) { n += out[size_t(id)]; } for (int id : file) waits += !out[size_t(id)]; if (automatic) fprintf(stderr, "[experiment] %s\n", auto_told(n, away.size(), all, waits).c_str()); else if (!percent) fprintf(stderr, "[experiment] all experts are back\n"); else fprintf(stderr, "[experiment] %zu of %zu experts are left out; %zu that are only in the file can still be asked for%s\n", n, all, waits, waits ? (". " + std::to_string((file_n * 100 + away.size() - 1) / away.size()) + "% or a little more leaves most of those out").c_str() : ""); return int(n);
    }
    void reset() { q.wait_and_throw(); asked = 0; pos = last_next = shift = 0; past[0] = past[1] = -1; clear(); q.wait_and_throw(); }
    int eval(const int* t, int n, float* logits) { for (int i = 0; i < n;) { int k = std::min(cap, n - i); pass(t + i, k, i + k == n); i += k; } if (logits) q.memcpy(host_logits, LOGIT, size_t(C::VOCAB) * 4); q.memcpy(host_next, NEXT, 4).wait_and_throw(); if (logits) std::memcpy(logits, host_logits, size_t(C::VOCAB) * 4); return last_next = *host_next; }
    void read(const int* t, int n) { if (n < 1) throw std::logic_error("read: bad batch"); for (int i = 0; i < n;) { const int k = std::min(cap, n - i); pass(t + i, k, false); i += k; } }
    void feed(const int* t, int n, const float* r, const int* at, int then) {
        if (n < 1 || !r || !at) throw std::logic_error("feed: bad batch"); given = r; struct Rest { StrataEngine& e; ~Rest() { e.given = nullptr; e.given_at = nullptr; } } rest{*this}; for (int i = 0; i < n;) { const int k = std::min(cap, n - i); given_at = at + size_t(i) * 3; pass(t + i, k, false); i += k; } shift = then - pos; }
    int hint(const int* g, int n) { hint_n = 0; if (!g) return W - 1; hint_n = std::max(0, std::min({n, W - 1, ctx - pos - W - 1})); std::copy(g, g + hint_n, hints); return hint_n; }
    int draft(int token, int, int* out) {
        const int size = std::exchange(hint_n, 0); if (!size) { out[0] = eval(&token, 1, nullptr); return 1; }
        int t[W] = {token}; std::copy(hints, hints + size, t + 1); ask(t, size + 1); q.memcpy(host_next, NEXT, size_t(size + 1) * 4).wait_and_throw(); int k = 0; for (;; k++) { out[k] = host_next[k]; if (k == size || out[k] != t[k + 1]) break; } settle(k + 1); last_next = out[k]; return k + 1; }
    int propose(int token, int, int* t, const float** logits) { const int size = std::exchange(hint_n, 0); t[0] = token; std::copy(hints, hints + size, t + 1); ask(t, size + 1); q.memcpy(host_logits, LOGIT, size_t(size + 1) * C::VOCAB * 4).wait_and_throw(); *logits = host_logits; return size; }
    void accept(int n) { if (n < 1 || n > asked) throw std::logic_error("nothing to accept"); settle(n); }

    // ---- Checkpoints. Rows of the attention are never overwritten before the conversation goes back, so only a whole checkpoint has them, except those of a window.
    size_t mark_bytes(bool whole) const { return state_bytes(whole, pos); }
    Mark* mark(bool whole) { drop(); q.wait_and_throw(); const size_t n = state_bytes(whole, pos); auto k = std::make_unique<Mark>(Mark{{pos, last_next, {past[0], past[1]}, shift, {}, whole}, std::make_unique_for_overwrite<uint8_t[]>(n), n}); for (int i = 0; i < 12; i++) if (const int j = pos * 3 - 12 + i; j >= 0) k->tail[i] = own_at[j]; copy_state(k->data.get(), true, pos, whole); q.wait_and_throw(); return k.release(); }
    Mark* unpack(const void* h, size_t hn, size_t size) { auto k = std::make_unique<Mark>(); if (hn != sizeof(MarkTop)) throw std::runtime_error("a checkpoint of another version"); std::memcpy(static_cast<MarkTop*>(k.get()), h, hn); if (k->pos < 0 || k->pos >= ctx || k->last < 0 || k->last >= C::VOCAB || size != state_bytes(k->whole, k->pos)) throw std::runtime_error("a damaged checkpoint"); k->data = std::make_unique_for_overwrite<uint8_t[]>(size); k->size = size; return k.release(); }
    void rewind(Mark& k) { if (!k.whole && k.pos > pos) throw std::logic_error("cannot go forward to a checkpoint"); q.wait_and_throw(); asked = 0; copy_state(k.data.get(), false, k.pos, k.whole); q.wait_and_throw(); pos = k.pos; shift = k.shift; for (int i = 0; i < 12; i++) if (const int j = pos * 3 - 12 + i; j >= 0) own_at[j] = k.tail[i]; const int first = std::max(0, pos - 4); if (pos) q.memcpy(AT + size_t(first) * 3, &own_at[size_t(first) * 3], size_t(pos - first) * 12).wait_and_throw(); last_next = k.last; past[0] = k.past[0]; past[1] = k.past[1]; }
    int session(const std::string& path, bool save) {
        std::unique_ptr<FILE, int (*)(FILE*)> f(fopen(path.c_str(), save ? "wb" : "rb"), [](FILE* p) { return p ? fclose(p) : 0; }); if (!f) throw std::runtime_error("cannot open " + path); char magic[32] = {}; snprintf(magic, sizeof magic, "B4AST%s %s", bits == 16 ? "R2" : bits == 4 ? "Q4" : bits == 3 ? "Q3" : "Q2", C::signature); uint64_t size = 0; auto need = [&](bool ok) { if (!ok) throw std::runtime_error(path + (save ? ": could not write" : ": not a session of this model, or damaged")); };
        if (save) { std::unique_ptr<Mark> k(mark(true)); size = k->size; need(fwrite(magic, 32, 1, f.get()) == 1 && fwrite(static_cast<MarkTop*>(k.get()), sizeof(MarkTop), 1, f.get()) == 1 && fwrite(&size, 8, 1, f.get()) == 1 && fwrite(k->data.get(), 1, size, f.get()) == size); }
        else { char m[32]; MarkTop h{}; need(fread(m, 32, 1, f.get()) == 1 && !std::memcmp(m, magic, 32) && fread(&h, sizeof h, 1, f.get()) == 1 && fread(&size, 8, 1, f.get()) == 1 && h.whole); std::unique_ptr<Mark> k(unpack(&h, sizeof h, size)); need(fread(k->data.get(), 1, size, f.get()) == size); rewind(*k); } return last_next;
    }
    void seek(int cached, int position) { if (cached < pos || cached >= ctx || position != cached) throw std::runtime_error("cannot move there"); q.wait_and_throw(); blank(); q.wait_and_throw(); pos = cached; shift = 0; past[0] = past[1] = -1; }  // for speed tests: the skipped positions are empty
    // B4A_DUMP: a file for the values of the last token after every step of every layer, to compare with another program. B4A_DUMP_IDS: tokens to use instead.
    void trace(int token) { const char* name = std::getenv("B4A_DUMP"); std::unique_ptr<FILE, int (*)(FILE*)> f(name ? fopen(name, "ab") : nullptr, [](FILE* p) { return p ? fclose(p) : 0; }); std::vector<int> own{token}; const char* more = std::getenv("B4A_DUMP_IDS"); if (more) { own.clear(); std::istringstream s(more); for (int x; s >> x;) own.push_back(x); }
        if (std::getenv("B4A_DUMP_STEPS")) while (own.size() > 1) { pass(own.data(), 1, false); own.erase(own.begin()); }  // one token at a time
        const int n = int(own.size()); pass(own.data(), n, true, [&](char what, int il) { const auto [x, w] = watch(); std::vector<float> v(w); q.memcpy(v.data(), x + size_t(n - 1) * w, v.size() * 4).wait_and_throw(); double z = 0; for (float y : v) z += double(y) * y; printf("%c%d: %.5f %.5f %.5f, rms %.6f\n", what, il, v[0], v[1], v[2], std::sqrt(z / double(v.size()))); fflush(stdout); if (f) fwrite(v.data(), 4, v.size(), f.get()); });
        std::vector<float> lo(C::VOCAB); q.memcpy(lo.data(), LOGIT, lo.size() * 4).wait_and_throw(); if (f) fwrite(lo.data(), 4, lo.size(), f.get()); q.memcpy(host_next, NEXT, 4).wait_and_throw(); last_next = *host_next; printf("next %d\n", last_next); fflush(stdout); }
    void save_profile(const std::string& path) { store.save_profile(path); }
    Status status() { const int all = store.layers * store.per; return {pos, ctx, ctx, all, all - store.hot, 0, gib(vram.planned()), gib(runtime_bytes), gib(dense_bytes), gib(store.in_vram()), gib(free_vram(q)), double(store.asked), double(store.asked - store.found), double(store.from_ram + store.from_file)}; }
    std::string stats() {
        std::ostringstream s; s.precision(2); const int all = store.layers * store.per; s << std::fixed << "context " << ctx << " (all in VRAM, compressed rows in " << (bits == 16 ? "fp16" : bits == 4 ? "tq4" : bits == 3 ? "tq3" : "tq2") << ") | VRAM " << gib(vram.planned()) << " GiB (runtime " << gib(runtime_bytes) << ", dense " << gib(dense_bytes) << ", experts " << gib(store.in_vram()) << "), free " << gib(free_vram(q)) << " GiB" << vram.moved() << " | experts: " << store.hot << " stay in VRAM, " << store.places() << " places for guests, " << store.pinned_n << " in RAM (" << gib(store.in_ram()) << " GiB, " << gib(store.in_shared()) << " of it for the card to read), " << all - store.hot - store.pinned_n << " only in the file"; if (store.waiting() > 0) s << ", " << store.waiting() << " still to be read from the disk";
        if (store.asked) s << ", " << 100.0 * double(store.found) / double(store.asked) << "% of choices found in VRAM, " << store.from_ram << " brought from RAM, " << store.from_file << " from the file, " << store.on_cpu << " computed on the CPU at " << store.cpu_rate * 1e-9 << " GB/s, " << store.file_s << " s waiting for the drive" << more(); if (bulk_n) s << " | " << bulk_n << " tokens in batches of up to " << cap << " at " << double(bulk_n) / bulk_s << " tok/s"; if (single_n) s << " | " << single_n << " single tokens at " << double(single_n) / single_s << " tok/s";
        for (int k = 0; k < 2; k++) for (auto& [name, t] : laps[k]) s << "\n    " << (k ? "single, " : "batch, ") << name << ": " << t * 1e3 / double(std::max<uint64_t>(1, k ? single_n : bulk_n)) << " ms per token"; return s.str();
    }
};
} // namespace b4a
