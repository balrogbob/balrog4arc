// Runs an Inkling 2 model with its loop: 24 layers, of which 6 to 17 run three times, so 48 visits, each with its own cache. The cache is always in VRAM.
// Experts that do not fit there wait in system RAM: the kernels read those from where they are, prompts bring them to the card in groups, and after every
// token the ones used most of late change places with the ones used least. The layers that run three times get their places first.
// Passes of 1, 4 or 8 tokens are recorded once and replayed; prompts go through the same kernels in batches.
// With a DSpark drafter (draft_spark.hpp), every pass also shows the drafter its inner states, for all its tokens: wrong guesses are overwritten later.
#pragma once
#include "draft_spark.hpp"
#include "far_inkling.hpp"
#include "loader.hpp"
#include "kernels_expert.hpp"
#include "module_lists.hpp"
#include <functional>
#include <sstream>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include "recordings.hpp"

namespace b4a {
namespace ex = sycl::ext::oneapi::experimental;
struct KvPair { const char* name; double rot = 0; };  // rot: RotQuant's bits a number for all but the newest tokens (rotquant.hpp)
inline const KvPair& find_kv(const std::string& n) { static const KvPair k[] = {{"int8"}, {"tq4"}, {"tq3"}, {"tq2"}, {"rq1", 1}, {"rq075", .75}, {"rq05", .5}, {"rq025", .25}}; for (auto& x : k) if (n == x.name) return x; throw std::runtime_error("this model's cache is int8, tq4, tq3, tq2, rq1, rq075, rq05 or rq025, not " + n); }  // smaller than int8: not the layers with a window of 1024

template <class C> class Engine {
    static constexpr int E = ink::E, LAYERS = 24, START = 6, END = 18, PASSES = 3, VISITS = LAYERS + (PASSES - 1) * (END - START), RING = 2048, KEPT = 1040, RELS = ink::H * (ink::REL + 1), W = 8, MOST = 1024;
    struct Mat { const uint8_t* w = nullptr; uint32_t type = 0; int N = 0, K = 0; };
    struct Layer { bool window = true; Mat q, k, v, gate, out; const half *rel = nullptr, *kd = nullptr, *vd = nullptr, *router = nullptr, *curves = nullptr, *down[4] = {}, *gf[4] = {};
        const float *norm[3] = {}, *ffn_norm = nullptr, *q_clip = nullptr, *rel_clip = nullptr, *kw = nullptr, *vw = nullptr, *pw = nullptr, *fw = nullptr, *query = nullptr, *ffn_query = nullptr, *bias = nullptr, *msg = nullptr;
        uint8_t** table = nullptr; uint32_t gu = 0, dn = 0; size_t dn_off = 0, blob = 0; int at = 0, cold = 0; std::vector<uint8_t*> ptr, home; std::vector<uint8_t> hot; };  // ptr: where the kernels find an expert. home: its copy in RAM, if it has one
    struct Visit { int layer, pass; ink::Cache c; float* past; };
    struct Spark { std::unique_ptr<Gguf> file; struct Layer { Mat q, k, v, out, gate, up, down, kc, vc; const float *norm = nullptr, *ffn_norm = nullptr, *cn = nullptr, *qn = nullptr, *kn = nullptr, *kcn = nullptr; std::array<float, ink::TAPS> mix{}; ink::Cache c; bool window; } l[3]; Mat joint, w2; uint8_t* w1 = nullptr; const float *joint_b = nullptr, *w2_b = nullptr, *fin = nullptr, *head_n = nullptr; std::array<float, ink::TAPS> head_mix{};
        float *tap[ink::TAPS], *context, *block, *x, *y, *gate, *up, *hidden, *base, *state, *jo, *bias, *turns, *sink; half* see[2]; ActM ja, ma, a, af; int* guess; ink::Win *win, *host_win; std::vector<float> tok_norm; float* host_x; int* host_guess; int row = 0; }; std::unique_ptr<Spark> sp;  // row: which row of `context` belongs to the last token kept
    int bits = 8; template <class Fn> auto with_bits(Fn&& f) const { if (bits == 8) return f(std::integral_constant<int, 8>{}); if (bits == 4) return f(std::integral_constant<int, 4>{}); if (bits == 3) return f(std::integral_constant<int, 3>{}); return f(std::integral_constant<int, 2>{}); }
    sycl::queue q; std::unique_ptr<ink::Far> rq; const char* kv_name; Gguf file; const Gguf* from = &file; VramArenas vram; int ctx, rows, cap; bool batched; std::vector<Layer> L; std::vector<Visit> V; Mat head; const float *out_norm = nullptr, *out_query = nullptr;
    std::vector<float> tok_norm; std::vector<uint8_t> emb_store; uint32_t emb_type = 0; size_t emb_row = 0; uint64_t dense_bytes = 0, hot_bytes = 0, runtime_bytes = 0; std::vector<void*> pinned; std::map<uint32_t, const void*> tabs; const void* pairs = nullptr;

    // ---- Loading. Everything is planned first; then the blocks are allocated and filled one after the other.
    struct Want { Slot slot; std::function<void(uint8_t*)> set; std::function<void()> load; };
    std::vector<Want> wants; std::vector<uint8_t> raw; uint8_t* stage = nullptr; size_t stage_size = 0;
    template <class T> T* pin(size_t n) { auto* p = sycl::aligned_alloc_host<T>(4096, n, q); if (!p) throw BudgetError("could not pin " + fmt_gib(n * sizeof(T)) + " of system RAM"); pinned.push_back(p); return p; }
    void want(uint64_t bytes, const std::string& what, uint64_t& sum, std::function<void(uint8_t*)> set, std::function<void()> load = nullptr) { if (load) load = [this, f = from, go = std::move(load)] { from = f; go(); }; wants.push_back({vram.plan(bytes, what), std::move(set), std::move(load)}); sum += bytes; }
    template <class T> void runtime(T*& p, size_t n) { want(n * sizeof(T), "working memory", runtime_bytes, [&p](uint8_t* a) { p = reinterpret_cast<T*>(a); }); }
    void read(const Tensor& t, uint64_t off, uint64_t n) { if (raw.size() < n) raw.resize(n); constexpr uint64_t S = 8 * MiB; parallel_for(int((n + S - 1) / S), [&](int i) { from->read(t.offset + off + i * S, raw.data() + i * S, std::min(S, n - i * S)); }, 8); }
    std::vector<float> floats(const std::string& n) {
        const Tensor& t = from->at(n); const size_t K = t.dims[0], N = t.dims.size() > 1 ? t.dims[1] : 1, rb = t.bytes / N; read(t, 0, t.bytes); std::vector<float> v(K * N); parallel_for(int(N), [&](int r) { any_row(t.type, raw.data() + r * rb, int(K), &v[r * K]); }); return v; }
    void send(void* to, const void* from, size_t n) { q.memcpy(to, from, n).wait(); }
    void floats(const float*& p, const std::string& n, size_t count, bool turn = false) {  // turn: [channel][tap] becomes [tap][channel]
        want(count * 4, n, dense_bytes, [&p](uint8_t* a) { p = reinterpret_cast<float*>(a); }, [this, &p, n, count, turn] { auto v = floats(n); if (v.size() != count) throw std::runtime_error(n + ": unexpected shape");
            if (turn) { std::vector<float> o(count); const size_t ch = count / 4; for (size_t c = 0; c < ch; c++) for (int i = 0; i < 4; i++) o[i * ch + c] = v[c * 4 + i]; v.swap(o); } send(const_cast<float*>(p), v.data(), count * 4); }); }
    void halves(const half*& p, std::vector<std::string> names, int N, int K, bool reversed = false) {  // the rows of several matrices one after the other
        const size_t n = ink::half_size(N, K); want(n * 2, names[0], dense_bytes, [&p](uint8_t* a) { p = reinterpret_cast<half*>(a); }, [this, &p, names, N, K, n, reversed] { std::vector<half> o(n); int at = 0;
            for (auto& s : names) { auto v = floats(s); const int R = int(v.size() / K); if (at + R > N) throw std::runtime_error(s + ": unexpected shape"); for (int r = 0; r < R; r++) ink::half_pack(&v[size_t(reversed ? R - 1 - r : r) * K], at++, K, o.data()); }
            if (at != N) throw std::runtime_error(names[0] + ": unexpected shape"); send(const_cast<half*>(p), o.data(), n * 2); }); }
    void matrix(Mat& m, const std::string& n, int N, int K) {
        const Tensor& t = from->at(n); if (t.dims.size() != 2 || int(t.dims[0]) != K || int(t.dims[1]) < N) throw std::runtime_error(n + ": unexpected shape"); m.type = t.type; m.N = N; m.K = K; size_t bytes = 0;
        if (!with_mfmt(t.type, [&]<MFmt F> { bytes = m_bytes<F>(N, K); })) throw std::runtime_error(n + ": no kernel for its format"); stage_size = std::max(stage_size, bytes);
        want(bytes, n, dense_bytes, [&m](uint8_t* a) { m.w = a; }, [this, &m, n, bytes] { const Tensor& t = from->at(n); const size_t rb = t.bytes / t.dims[1]; read(t, 0, rb * m.N); std::memset(stage, 0, bytes); const int U = m.K / 256;
            with_mfmt(m.type, [&]<MFmt F> { parallel_for((m.N + 63) / 64, [&](int g) { for (int r = g * 64; r < std::min(m.N, g * 64 + 64); r++) for (int u = 0; u < U; u++) m_pack<F>(raw.data() + r * rb + u * (rb / U), stage + (size_t(r / 16) * U + u) * m_unit<F>(), r % 16); }); }); send(const_cast<uint8_t*>(m.w), stage, bytes); }); }
    template <class Fn> static bool with_down(uint32_t t, Fn&& f) { if (t == 20) f.template operator()<ink::Down::NL4>(); else if (t == 42) f.template operator()<ink::Down::TWO>(); else return false; return true; }
    void experts(Layer& l, int i) {
        const std::string b = "blk." + std::to_string(i) + ".ffn_"; const Tensor &g = file.at(b + "gate_up_exps.weight"), &d = file.at(b + "down_exps.weight"); l.gu = g.type; l.dn = d.type; size_t gb = 0, db = 0;
        if (!with_mfmt(g.type, [&]<MFmt F> { gb = m_bytes<F>(E, E); }) || !with_down(d.type, [&]<ink::Down F> { db = ink::down_bytes<F>(); })) throw std::runtime_error(b + "*: no kernel for its format");
        l.dn_off = (gb + 63) & ~size_t(63); l.blob = l.dn_off + db; l.ptr.resize(ink::EXPERTS); stage_size = std::max(stage_size, l.blob * ink::EXPERTS);
        l.at = i; l.home.resize(ink::EXPERTS); l.hot.resize(ink::EXPERTS); want(ink::EXPERTS * 8, "the expert table", dense_bytes, [&l](uint8_t* a) { l.table = reinterpret_cast<uint8_t**>(a); });
    }
    void load_experts(Layer& l) {
        const std::string b = "blk." + std::to_string(l.at) + ".ffn_"; { const Tensor &g = file.at(b + "gate_up_exps.weight"), &d = file.at(b + "down_exps.weight"); const size_t ge = g.bytes / ink::EXPERTS, de = d.bytes / ink::EXPERTS, rb = ge / E;
            read(g, 0, g.bytes); parallel_for(ink::EXPERTS, [&](int e) { std::memset(stage + e * l.blob, 0, l.blob); with_mfmt(l.gu, [&]<MFmt F> { for (int r = 0; r < E; r++) for (int u = 0; u < E / 256; u++) m_pack<F>(raw.data() + e * ge + r * rb + u * (rb / 9), stage + e * l.blob + (size_t(r / 16) * 9 + u) * m_unit<F>(), r % 16); }); });
            read(d, 0, d.bytes); parallel_for(ink::EXPERTS, [&](int e) { with_down(l.dn, [&]<ink::Down F> { ink::down_pack<F>(raw.data() + e * de, stage + e * l.blob + l.dn_off); }); });
            for (int e = 0; e < ink::EXPERTS; e++) if (l.hot[e]) q.memcpy(l.ptr[e], stage + e * l.blob, l.blob); parallel_for(ink::EXPERTS, [&](int e) { if (l.home[e]) std::memcpy(l.home[e], stage + e * l.blob, l.blob); }, 8); q.wait_and_throw(); send(l.table, l.ptr.data(), ink::EXPERTS * 8); }
    }
    // Where the experts live. Planned last, in the VRAM that is left: by the uses a profile counted, or, without one, those of the layers that run three times first.
    static constexpr int LOT = 32, N_EX = LAYERS * ink::EXPERTS; std::vector<std::pair<int, Slot>> hot_slots; int cold_n = 0; uint64_t cold_bytes = 0; bool homes = false, counting = false; std::vector<uint32_t> rank; size_t biggest = 0;
    uint32_t *USES = nullptr, *host_uses = nullptr; uint8_t *LOTS = nullptr, **LOT_TABLE = nullptr, **LOT_FROM = nullptr, **host_table = nullptr, **host_from = nullptr; int* host_jobs = nullptr;
    void place(const LoadOptions& o) {
        rank.assign(N_EX, 0); if (!o.profile.empty()) { std::unique_ptr<FILE, int (*)(FILE*)> f(fopen(o.profile.c_str(), "rb"), [](FILE* p) { return p ? fclose(p) : 0; }); uint32_t magic = 0; if (!f || fread(&magic, 4, 1, f.get()) != 1 || magic != 0x50453451u || fread(rank.data(), 4, rank.size(), f.get()) != rank.size()) throw std::runtime_error(o.profile + ": not an expert profile for this model"); }
        else for (int i = 0; i < N_EX; i++) { const int l = i / ink::EXPERTS; rank[i] = l >= START && l < END ? PASSES : 1; }
        std::vector<int> order(N_EX); std::iota(order.begin(), order.end(), 0); auto worth = [&](int i) { return double(rank[i]) / double(L[i / ink::EXPERTS].blob); }; std::stable_sort(order.begin(), order.end(), [&](int a, int b) { const double x = worth(a), y = worth(b); return x != y ? x > y : a % ink::EXPERTS < b % ink::EXPERTS; });
        uint64_t all = 0; for (auto& l : L) { all += l.blob * ink::EXPERTS; biggest = std::max(biggest, l.blob); } auto fit = [&] { hot_slots.clear(); for (int id : order) if (auto s = vram.try_plan(L[id / ink::EXPERTS].blob)) hot_slots.push_back({id, *s}); return hot_slots.size() == size_t(N_EX); };
        counting = std::getenv("B4A_COUNT") != nullptr; if (counting) runtime(USES, N_EX); const auto before = vram.snapshot(); if (!fit()) { vram.restore(before); if (!counting) runtime(USES, N_EX); counting = true; if (batched) { runtime(LOTS, size_t(LOT) * biggest); runtime(LOT_TABLE, ink::EXPERTS); runtime(LOT_FROM, 2 * LOT); } fit(); }
        for (auto& [id, s] : hot_slots) { L[id / ink::EXPERTS].hot[id % ink::EXPERTS] = 1; hot_bytes += L[id / ink::EXPERTS].blob; } for (auto& l : L) for (auto h : l.hot) if (!h) l.cold++, cold_n++, cold_bytes += l.blob; if (!cold_n) return;
        const uint64_t fr = free_ram(), taken = o.ram_reserve + stage_size + 512 * MiB; if (cold_bytes + taken > fr) throw BudgetError("needs " + fmt_gib(cold_bytes + taken - o.ram_reserve) + " of system RAM for experts that do not fit in VRAM, but only " + fmt_gib(fr) + " is free and " + fmt_gib(o.ram_reserve) + " is reserved");
        if (cold_bytes > most_shared()) throw BudgetError(fmt_gib(cold_bytes) + " of experts do not fit in VRAM, and the graphics card can safely read only " + fmt_gib(most_shared()) + " of this computer's RAM: use a shorter context");
        homes = swaps_most() > 0 && all + taken <= fr && all <= most_shared();  // with a copy of all of them in RAM, experts can change places
    }
    void settle_in() {  // after vram.commit()
        for (auto& [id, s] : hot_slots) L[id / ink::EXPERTS].ptr[id % ink::EXPERTS] = vram.ptr(s); hot_slots.clear(); if (cold_n) for (auto& l : L) if (const int n = homes ? ink::EXPERTS : l.cold) { uint8_t* p = pin<uint8_t>(n * l.blob); for (int e = 0; e < ink::EXPERTS; e++) if (homes || !l.hot[e]) { l.home[e] = p; p += l.blob; if (!l.hot[e]) l.ptr[e] = l.home[e]; } }
        if (counting) host_uses = pin<uint32_t>(N_EX); if (!cold_n) return; host_table = pin<uint8_t*>(size_t(ink::EXPERTS) * (ink::EXPERTS / LOT + 2) + N_EX); host_from = pin<uint8_t*>(std::max(2 * LOT * (ink::EXPERTS / LOT + 2), 2 * MOVES)); host_jobs = pin<int>(ink::max_jobs(cap));
        double sum = 0; for (auto x : rank) sum += x; heat.resize(N_EX); was.assign(N_EX, 0); for (int i = 0; i < N_EX; i++) heat[i] = rank[i] / sum * VISITS * ink::USED * 20;  // as if the profile had been the last few dozen tokens
    }
    // After a pass, when nothing runs: n tokens were fed. Every expert has a score that halves in 64 tokens. As in engine.hpp (move_experts). B4A_SWAPS: the most moves after a token, 0 for none. A long prompt may change more places.
    static constexpr int MOVES = 1024; static int swaps_most() { static const int n = [] { const char* s = std::getenv("B4A_SWAPS"); return s ? std::clamp(std::atoi(s), 0, MOVES) : 32; }(); return n; }
    std::vector<double> heat; std::vector<uint32_t> was; uint64_t uses_all = 0, uses_ram = 0, moved = 0; double move_s = 0; int unsettled = 0;
    void count_uses() { q.memcpy(host_uses, USES, size_t(N_EX) * 4).wait_and_throw(); for (int i = 0; i < N_EX; i++) { const uint32_t d = host_uses[i] - was[i]; uses_all += d; if (!L[i / ink::EXPERTS].hot[i % ink::EXPERTS]) uses_ram += d; } }
    void rearrange(int n) {
        if (!cold_n || (unsettled += n) < 1) return; const double a = secs(); n = unsettled; unsettled = 0; count_uses(); const double keep = std::pow(0.5, n / 64.0), gain = n == 1 ? 1.0 : (1 - keep) / (n * (1 - std::pow(0.5, 1 / 64.0))); for (int i = 0; i < N_EX; i++) { heat[i] = heat[i] * keep + (host_uses[i] - was[i]) * gain; was[i] = host_uses[i]; } if (!homes) return;
        struct Pair { double win; int in, out; }; std::vector<Pair> pairs; std::map<size_t, std::pair<std::vector<int>, std::vector<int>>> sizes; for (int i = 0; i < N_EX; i++) { auto& l = L[i / ink::EXPERTS]; auto& s = sizes[l.blob]; if (l.hot[i % ink::EXPERTS]) s.second.push_back(i); else if (heat[i] > 0.25) s.first.push_back(i); }
        const int most = std::min(swaps_most() * n, std::clamp(n, 256, MOVES)); for (auto& [bytes, s] : sizes) { auto& [in, out] = s; const size_t k = std::min({in.size(), out.size(), size_t(most)}); std::partial_sort(in.begin(), in.begin() + k, in.end(), [&](int x, int y) { return heat[x] > heat[y]; }); std::partial_sort(out.begin(), out.begin() + k, out.end(), [&](int x, int y) { return heat[x] < heat[y]; });
            for (size_t i = 0; i < k && heat[in[i]] > heat[out[i]] * 1.1 + 0.2; i++) pairs.push_back({(heat[in[i]] - heat[out[i]]) * double(bytes), in[i], out[i]}); }
        if (!pairs.empty()) { std::sort(pairs.begin(), pairs.end(), [](auto& x, auto& y) { return x.win > y.win; }); if (int(pairs.size()) > most) pairs.resize(most); std::sort(pairs.begin(), pairs.end(), [&](auto& x, auto& y) { return L[x.in / ink::EXPERTS].blob < L[y.in / ink::EXPERTS].blob; }); std::vector<uint8_t> touched(LAYERS); const int P = int(pairs.size());
            for (int i = 0; i < P; i++) { Layer &I = L[pairs[i].in / ink::EXPERTS], &O = L[pairs[i].out / ink::EXPERTS]; const int x = pairs[i].in % ink::EXPERTS, y = pairs[i].out % ink::EXPERTS; host_from[i] = I.home[x]; host_from[MOVES + i] = I.ptr[x] = O.ptr[y]; I.hot[x] = 1; I.cold--; O.ptr[y] = O.home[y]; O.hot[y] = 0; O.cold++; touched[I.at] = touched[O.at] = 1; }
            for (int i = 0; i < P;) { const size_t b = L[pairs[i].in / ink::EXPERTS].blob; int k = i + 1; while (k < P && k - i < LOT && L[pairs[k].in / ink::EXPERTS].blob == b) k++; experts_in(q, k - i, host_from + i, host_from + MOVES + i, b); i = k; }
            for (auto& l : L) if (touched[l.at]) { uint8_t** t = host_table + l.at * ink::EXPERTS; std::copy(l.ptr.begin(), l.ptr.end(), t); q.memcpy(l.table, t, ink::EXPERTS * 8); } moved += P; q.wait_and_throw(); }
        move_s += secs() - a;
    }
    // Leaves out up to `percent` of all experts, the least used first, but never more than have to wait in system RAM: while all are in VRAM nothing is won. At most 25, since this model uses its experts evenly. A bias far below the others
    // keeps them from being chosen; those among them that are in VRAM change places with ones in use (rearrange). 0 brings all back. Uses are counted while none is missing.
    std::vector<std::vector<float>> true_bias; std::vector<uint32_t> whole, counted; bool lacking = false;
public:  // module.cpp looks for it
    int leave_out(const int* w) { return leave_out(w[0]); }  // w: the numbers of Thin in serve.hpp, of which only the first means something here
    int leave_out(int percent) {
        using namespace ink; percent = std::clamp(percent, 0, 25); if (!percent && !lacking) return 0; q.wait_and_throw();
        if (true_bias.empty()) for (auto& l : L) { true_bias.emplace_back(EXPERTS); q.memcpy(true_bias.back().data(), l.bias, EXPERTS * 4).wait_and_throw(); }
        whole.resize(N_EX, 0); counted.resize(N_EX, 0); if (counting) { std::vector<uint32_t> c(N_EX); q.memcpy(c.data(), USES, size_t(N_EX) * 4).wait_and_throw(); if (!lacking) for (int i = 0; i < N_EX; i++) whole[i] += c[i] - counted[i]; counted = std::move(c); }
        std::vector<int> order(N_EX); std::iota(order.begin(), order.end(), 0); auto uses = [&](int i) { return double(rank[i]) + whole[i]; }; std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return uses(a) < uses(b); });
        const int most = std::min(N_EX * percent / 100, cold_n); std::vector<uint8_t> gone(N_EX, 0); std::vector<int> per(LAYERS, 0); double lost = 0, all = 0; int n = 0; for (int i = 0; i < N_EX; i++) all += uses(i);
        for (int id : order) { if (n == most) break; if (per[id / EXPERTS] == EXPERTS / 2) continue; per[id / EXPERTS]++; gone[id] = 1; lost += uses(id); n++; }
        for (int l = 0; l < LAYERS; l++) { auto b = true_bias[l]; for (int e = 0; e < EXPERTS; e++) if (gone[l * EXPERTS + e]) { b[e] = -1e9f; if (!heat.empty()) heat[l * EXPERTS + e] = 0; } q.memcpy(const_cast<float*>(L[l].bias), b.data(), EXPERTS * 4).wait_and_throw(); }
        lacking = n > 0; if (n) std::fprintf(stderr, "[experiment] %d of %d experts are left out, which had %.1f%% of the uses; %d wait in RAM\n", n, N_EX, all > 0 ? 100 * lost / all : 0.0, cold_n - n); else std::fprintf(stderr, cold_n ? "[experiment] all experts are back\n" : "[experiment] every expert is in VRAM, so none is left out\n"); return n;
    }
private:
    void table(uint32_t type) {
        if (tabs.count(type)) return; auto v = std::make_shared<std::vector<uint8_t>>(m_table_data(type)); const void*& p = tabs[type]; p = nullptr; if (v->empty()) return; want(v->size(), "a codebook", dense_bytes, [&p](uint8_t* a) { p = a; }, [this, &p, v] { send(const_cast<void*>(p), v->data(), v->size()); }); }
    void plan() {
        using namespace ink; L.resize(LAYERS);
        for (int i = 0; i < LAYERS; i++) { Layer& l = L[i]; const std::string b = "blk." + std::to_string(i) + "."; l.window = file.has(b + "attn_norm.weight");
            matrix(l.q, b + "attn_q.weight", QD, E); matrix(l.k, b + "attn_k.weight", KV, E); matrix(l.v, b + "attn_v.weight", KV, E); matrix(l.gate, b + "attn_gate.weight", QD, E); matrix(l.out, b + "attn_output.weight", E, QD);
            halves(l.rel, {b + "attn_rel.weight", b + "attn_sink_proj.weight"}, RELS, E); halves(l.router, {b + "ffn_gate_inp.weight"}, EXPERTS, E); halves(l.curves, {b + "attn_rel_bias.weight"}, EXTENT, REL, true);
            if (l.window) floats(l.norm[0], b + "attn_norm.weight", E);
            else { const char* n[3] = {"attn_q_inp_norm.weight", "attn_k_inp_norm.weight", "attn_v_inp_norm.weight"}; for (int j = 0; j < 3; j++) floats(l.norm[j], b + n[j], E); halves(l.kd, {b + "attn_k_conv_proj.weight"}, CONV * KVH, E); halves(l.vd, {b + "attn_v_conv_proj.weight"}, CONV * KVH, E); }
            floats(l.ffn_norm, b + "ffn_norm.weight", E); floats(l.q_clip, b + "attn_q_clip.weight", QD); floats(l.rel_clip, b + "attn_rel_clip.weight", REL * H); floats(l.kw, b + "attn_k_conv.weight", 4 * KV, true); floats(l.vw, b + "attn_v_conv.weight", 4 * KV, true); floats(l.pw, b + "attn_post_conv.weight", 4 * E, true); floats(l.fw, b + "ffn_post_conv.weight", 4 * E, true);
            if (i) floats(l.query, b + "attn_res_query.weight", size_t(l.window ? 1 : 3) * E); floats(l.ffn_query, b + "ffn_res_query.weight", E); floats(l.bias, b + "exp_probs_b.bias", EXPERTS);
            if (i >= START && i < END) { floats(l.msg, b + "loop_msg_query.weight", 4 * E); const char* n[4] = {"q", "k", "v", "ffn"}; for (int c = 0; c < 4; c++) { const std::string s = b + "loop_" + n[c] + "_ctrl_"; halves(l.down[c], {s + "down.weight"}, RANK, 2 * E); halves(l.gf[c], {s + "gain.weight", s + "forget.weight"}, 2 * E, RANK); } }
            experts(l, i); for (uint32_t t : {l.q.type, l.k.type, l.v.type, l.gate.type, l.out.type, l.gu}) table(t); }
        matrix(head, "output.weight", C::VOCAB, E); table(head.type); table(23); floats(out_norm, "output_norm.weight", E); floats(out_query, "output_res_query.weight", E);
        V.resize(VISITS); constexpr int SPAN = END - START, LOOPED = START + PASSES * SPAN;
        for (int v = 0; v < VISITS; v++) { Visit& s = V[v]; s.pass = v < START ? 0 : v < LOOPED ? (v - START) / SPAN : PASSES - 1; s.layer = v < START ? v : v < LOOPED ? START + (v - START) % SPAN : v - (PASSES - 1) * SPAN; const bool w = L[s.layer].window; const size_t n = w ? RING : rows; s.c.mask = w ? RING - 1 : rq ? rows - 1 : 0x7FFFFFFF;
            const int b = w ? 8 : bits; runtime(s.c.k, n * KV * b / 8); runtime(s.c.v, n * KV * b / 8); runtime(s.c.ks, n * KVH); runtime(s.c.vs, n * KVH); runtime(s.past, size_t(PAST) * CHANNELS); }
        if (rq) { rq_k.resize(8); rq_v.resize(8); for (auto* s : {&rq_k, &rq_v}) for (KvHalf& h : *s) { h.split = 0x7FFFFFFF; h.fmt = KvQ::Int8; runtime(h.d[0], size_t(PLAIN) * KV); runtime(h.s[0], size_t(PLAIN) * KVH * 2); } }
    }
    template <class T> void constant(T*& p, std::vector<T> v) { auto s = std::make_shared<std::vector<T>>(std::move(v)); want(s->size() * sizeof(T), "a table", dense_bytes, [&p](uint8_t* a) { p = reinterpret_cast<T*>(a); }, [this, &p, s] { send(p, s->data(), s->size() * sizeof(T)); }); }
    void plan_spark(const std::string& path) {
        using namespace ink; sp = std::make_unique<Spark>(); Spark& s = *sp; s.file = std::make_unique<Gguf>(path); auto ask = [&](const char* k, int64_t v) { if (s.file->arch_int(k, -1) != v) throw std::runtime_error(path + ": " + k + " is not " + std::to_string(v) + ", this drafter does not fit the model"); };
        ask("block_count", 3); ask("embedding_length", E); ask("feed_forward_length", SFF); ask("attention.head_count", H); ask("attention.head_count_kv", KVH); ask("block_size", BLOCK); ask("attention.sliding_window", 1025); if (s.file->int_arrays.at("dflash.target_layers") != std::vector<int64_t>{5, 23, 41, 48}) throw std::runtime_error(path + ": made for another model");
        from = s.file.get(); auto four = [&](const std::string& n) { auto v = floats(n); if (v.size() != TAPS) throw std::runtime_error(n + ": unexpected shape"); return std::array<float, TAPS>{v[0], v[1], v[2], v[3]}; };
        for (int i = 0; i < 3; i++) { auto& l = s.l[i]; const std::string b = "blk." + std::to_string(i) + "."; l.window = i != 1; matrix(l.q, b + "attn_q.weight", QD, E); matrix(l.k, b + "attn_k.weight", KV, E); matrix(l.v, b + "attn_v.weight", KV, E); matrix(l.out, b + "attn_output.weight", E, QD); matrix(l.gate, b + "ffn_gate.weight", SFF, E); matrix(l.up, b + "ffn_up.weight", SFF, E); matrix(l.down, b + "ffn_down.weight", E, SFF); matrix(l.kc, b + "attn_k_ctx.weight", KV, E); matrix(l.vc, b + "attn_v_ctx.weight", KV, E);
            floats(l.norm, b + "attn_norm.weight", E); floats(l.ffn_norm, b + "ffn_norm.weight", E); floats(l.cn, b + "ctx_norm.weight", E); floats(l.qn, b + "attn_q_norm.weight", D); floats(l.kn, b + "attn_k_norm.weight", D); floats(l.kcn, b + "attn_k_ctx_norm.weight", D); l.mix = four(b + "ctx_mix.weight"); const size_t n = l.window ? RING : rows; l.c.mask = l.window ? RING - 1 : rq ? rows - 1 : 0x7FFFFFFF; const int wide = l.window ? 8 : bits; runtime(l.c.k, n * KV * wide / 8); runtime(l.c.v, n * KV * wide / 8); runtime(l.c.ks, n * KVH); runtime(l.c.vs, n * KVH); for (uint32_t t : {l.q.type, l.k.type, l.v.type, l.out.type, l.gate.type, l.up.type, l.down.type, l.kc.type, l.vc.type}) table(t); }
        matrix(s.joint, "joint_proj.weight", 3 * MR, JOINT); matrix(s.w2, "markov_w2.weight", C::VOCAB, MR); table(s.joint.type); table(s.w2.type); floats(s.joint_b, "joint_proj.bias", 3 * MR); floats(s.w2_b, "markov_w2.bias", C::VOCAB); floats(s.fin, "output_norm.weight", E); floats(s.head_n, "markov_ctx_norm.weight", E); s.head_mix = four("markov_ctx_mix.weight"); s.tok_norm = floats("token_embd_norm.weight");
        const Tensor& w1 = from->at("markov_w1.weight"); if (w1.type != 8 || w1.bytes != W1_ROW * C::VOCAB) throw std::runtime_error(path + ": markov_w1 should be Q8_0"); want(w1.bytes, "markov_w1", dense_bytes, [&s](uint8_t* a) { s.w1 = a; }, [this, &s] { const Tensor& t = from->at("markov_w1.weight"); read(t, 0, t.bytes); send(s.w1, raw.data(), t.bytes); });
        auto masks = floats("mask_embd.weight"); masks.insert(masks.begin(), E, 0.0f); constant(s.block, std::move(masks)); constant(s.turns, turn_table(double(s.file->floats.at("dflash.rope.freq_base")))); constant(s.see[0], block_bias(false)); constant(s.see[1], block_bias(true)); constant(s.sink, std::vector<float>(BLOCK * H, -1e6f)); from = &file;
        const size_t n = size_t(cap); for (auto& t : s.tap) runtime(t, n * E); runtime(s.context, n * E); for (float** p : {&s.x, &s.y, &s.hidden}) runtime(*p, BLOCK * E); runtime(s.gate, BLOCK * SFF); runtime(s.up, BLOCK * SFF); runtime(s.base, size_t(BLOCK) * C::VOCAB); runtime(s.state, MR); runtime(s.jo, 3 * MR); runtime(s.bias, C::VOCAB + 16); act(s.ja, 8, JOINT, false); act(s.ma, 8, MR, false); act(s.a, 8, E, true); act(s.af, 8, SFF, true); runtime(s.guess, BLOCK); runtime(s.win, 1);
    }
    // Shows the drafter n tokens of the pass that has just run.
    void show(int n) { using namespace ink; Spark& s = *sp; const std::array<const float*, TAPS> x = {s.tap[0], s.tap[1], s.tap[2], s.tap[3]}; mix_taps(q, n, x, s.head_mix, s.head_n, ActM{nullptr, nullptr, nullptr}, s.context); for (auto& l : s.l) { mix_taps(q, n, x, l.mix, l.cn, AI[0], nullptr); mat(l.kc, AI[0], n, KI); mat(l.vc, AI[0], n, VI); if (bits < 8 && !l.window) with_bits([&](auto b) { keep_turned<b()>(q, n, KI, VI, l.kcn, s.turns, l.c, WIN); }); else keep_turned(q, n, KI, VI, l.kcn, s.turns, l.c, WIN); } lap("drafter"); }
    void guess(int size) {  // the block, then `size` guesses into s.guess[1 ..]
        using namespace ink; Spark& s = *sp; const int B = BLOCK; q.memcpy(s.x, s.block, size_t(B) * E * 4);
        for (int i = 0; i < 3; i++) { auto& l = s.l[i]; mixed_norm<E>(q, B, s.x, i ? s.y : nullptr, l.norm, EPS, s.a, nullptr); mat(l.q, s.a, B, QF); mat(l.k, s.a, B, KI); mat(l.v, s.a, B, VI); if (bits < 8 && !l.window) { with_bits([&](auto b) { keep_turned<b()>(q, B, KI, VI, l.kn, s.turns, l.c, s.win); ask_turned<4>(q, QF, l.qn, s.turns, QI, QS, s.win); attend<8, b()>(q, B, false, QI, QS, s.see[0], s.sink, H, l.c, AO, s.win); }); tq_unmix<8>(q, size_t(B) * H, AO); } else { keep_turned(q, B, KI, VI, l.kn, s.turns, l.c, s.win); ask_turned(q, QF, l.qn, s.turns, QI, QS, s.win); attend<8>(q, B, l.window, QI, QS, s.see[l.window], s.sink, H, l.c, AO, s.win); }
            { const float* a = AO; mixed_input<QD>(q, B, TO, [=](const sycl::sub_group& sg, size_t j) { return blk1(sg, a + j); }); } mat(l.out, TO, B, s.y); mixed_norm<E>(q, B, s.x, s.y, l.ffn_norm, EPS, s.a, nullptr); mat(l.gate, s.a, B, s.gate); mat(l.up, s.a, B, s.up); { const float *g = s.gate, *u = s.up; mixed_input<SFF>(q, B, s.af, [=](const sycl::sub_group& sg, size_t j) { return silu(blk1(sg, g + j)) * blk1(sg, u + j); }); } mat(l.down, s.af, B, s.y); }
        mixed_norm<E>(q, B, s.x, s.y, s.fin, EPS, s.a, s.hidden); mat(head, s.a, B, s.base); q.fill(s.state, 0.0f, MR);
        for (int i = 1; i <= size; i++) { step_in(q, i, s.state, s.w1, s.guess, s.hidden, s.context, s.win, s.ja); mat(s.joint, s.ja, 1, s.jo); step_out(q, s.jo, s.joint_b, s.state, s.ma); mat(s.w2, s.ma, 1, s.bias); { float* b = s.bias; const float *c = s.w2_b, *l = s.base + size_t(i) * C::VOCAB; q.parallel_for(sycl::range<1>(C::VOCAB), [=](sycl::id<1> j) { b[j] += c[j] + l[j]; }); } argmax(q, s.bias, C::VOCAB, TMP, s.guess + i); }
    }
    void fill() {
        vram.commit(); for (auto& w : wants) w.set(vram.ptr(w.slot)); settle_in(); pairs = tabs.at(23); stage = sycl::malloc_host<uint8_t>(stage_size, q); if (!stage) throw BudgetError("could not pin staging memory");
        try { for (auto& w : wants) if (w.load) w.load(); from = &file; for (auto& l : L) load_experts(l); } catch (...) { sycl::free(stage, q); stage = nullptr; throw; } sycl::free(stage, q); stage = nullptr;
        tok_norm = floats("token_embd_norm.weight"); const Tensor& t = file.at("token_embd.weight"); emb_type = t.type; emb_row = t.bytes / t.dims[1]; emb_store.resize(emb_row * C::VOCAB); constexpr uint64_t S = 8 * MiB;
        parallel_for(int((emb_store.size() + S - 1) / S), [&](int i) { file.read(t.offset + i * S, emb_store.data() + i * S, std::min<uint64_t>(S, emb_store.size() - i * S)); }, 8); wants.clear(); raw.clear(); raw.shrink_to_fit();
    }

    // ---- Working memory, for up to `cap` tokens at a time.
    float *X, *F, *PX, *NB[5], *ENDS[2], *PL, *MSG, *LOWF, *GF, *QF, *GT, *KI, *VI, *RL, *DK, *DV, *QS, *AO, *YO, *TD, *LG, *SH, *XD, *Y1, *Y2, *FO, *LOGIT, *TMP, *TAU;
    half *HX[3], *Z, *LOW, *RO, *PB, *RH; int8_t *QI, *TQ, *XJ; ActM AI[3], TO, SA; ink::Jobs J; int *IDS, *NEXT; ink::Win* WIN;
    void act(ActM& a, size_t n, int K, bool sums) { runtime(a.q, n * K); runtime(a.d, n * K / 128); if (sums) runtime(a.s, n * K / 16); else a.s = nullptr; }
    void scratch() {
        using namespace ink; const size_t n = size_t(cap), x = n * E, j = size_t(max_jobs(cap)) * 8; for (float** p : {&X, &F, &PX, &NB[0], &NB[1], &NB[2], &NB[3], &NB[4], &ENDS[0], &ENDS[1], &YO, &FO}) runtime(*p, x);
        runtime(PL, 3 * x); runtime(MSG, 3 * x); runtime(Z, 6 * x); runtime(LOWF, 3 * n * RANK); runtime(LOW, 3 * n * RANK); runtime(GF, 6 * x); for (int i = 0; i < 3; i++) { act(AI[i], n, E, true); runtime(HX[i], x); } act(TO, n, QD, true); act(SA, j, FF, false);
        runtime(QF, n * QD); runtime(GT, n * QD); runtime(KI, n * KV); runtime(VI, n * KV); runtime(RL, n * RELS); runtime(DK, n * 32); runtime(DV, n * 32); runtime(QI, n * QD); runtime(QS, n * H); runtime(RO, n * H * REL); runtime(PB, n * H * BIAS_ROW); runtime(AO, n * QD);
        runtime(RH, x); runtime(TQ, x); runtime(TD, n * GROUPS); runtime(LG, n * EXPERTS); runtime(SH, n * USED); runtime(IDS, n * USED); runtime(J.expert, j / 8); runtime(J.token, j); runtime(J.where, n * USED); runtime(J.rank, n * USED); runtime(XJ, j * E); runtime(XD, j * E / 128); runtime(Y1, j * E); runtime(Y2, j * E);
        runtime(LOGIT, size_t(W) * C::VOCAB + 16); runtime(TMP, 2 * (C::VOCAB / 1024 + 2)); runtime(NEXT, W); runtime(WIN, 1); runtime(TAU, n);
    }

    // ---- One visit of one layer, for n tokens. The formats and the token count pick the kernels.
    void mat(const Mat& m, const ActM& x, int n, float* y) {
        const void* tab = tabs.at(m.type); const int Q = mixed_split(m.K, m.N);
        if (!pick(typename C::Mixed{}, [&](auto f) { return uint32_t(MTr<decltype(f)::F>::type) == m.type; }, [&](auto f) { constexpr MFmt F = decltype(f)::F; if (n == 1) mixed_mv<F, 1>(q, m.w, m.N, m.K, Q, x, y, tab); else if (n == 4) mixed_mv<F, 4>(q, m.w, m.N, m.K, Q, x, y, tab); else if (n == 8) mixed_mv<F, 8>(q, m.w, m.N, m.K, Q, x, y, tab); else mixed_batch<F>(q, m.w, m.N, m.K, x, n, y, tab); })) throw std::logic_error("no kernel for a matrix"); }
    void small(int count, ink::HJobs j, int N, int K, int n) { if (n > 8 || K < 1024) ink::half_mm<1>(q, count, j, N, K, n); else ink::half_mm<16>(q, count, j, N, K, n); }
    // A prompt batch with experts that are in RAM. Its jobs are in the order of the experts, so they are cut where LOT experts from RAM are together: those are copied to the card, and that part runs.
    void in_lots(const Layer& l, int JN) {
        using namespace ink; q.memcpy(host_jobs, J.expert, size_t(JN) * 4).wait_and_throw(); int lot = 0;
        for (int a = 0; a < JN && host_jobs[a] >= 0; lot++) {
            uint8_t **t = host_table + lot * EXPERTS, **f = host_from + lot * 2 * LOT; std::copy(l.ptr.begin(), l.ptr.end(), t); int b = a, c = 0, last = -1; for (; b < JN && host_jobs[b] >= 0; b++) if (const int e = host_jobs[b]; e != last) { if (!l.hot[e]) { if (c == LOT) break; f[c] = l.ptr[e]; t[e] = LOTS + size_t(c) * biggest; f[LOT + c] = t[e]; c++; } last = e; }
            if (c) { q.memcpy(LOT_FROM, f, 2 * LOT * 8); experts_in(q, c, LOT_FROM, LOT_FROM + LOT, l.blob); } q.memcpy(LOT_TABLE, t, EXPERTS * 8); lap("experts brought"); const int n = b - a; const size_t r = size_t(a) * 8; const ActM s{SA.q + r * FF, SA.d + r * FF / 128, nullptr};
            if (!pick(typename C::GateUp{}, [&](auto g) { return uint32_t(MTr<decltype(g)::F>::type) == l.gu; }, [&](auto g) { gate_up<decltype(g)::F, 8, 1>(q, n, J.expert + a, LOT_TABLE, XJ + r * E, XD + r * E / 128, Y1, tabs.at(l.gu)); })) throw std::logic_error("no kernel for the experts"); lap("experts up");
            situ(q, n, 8, J.expert + a, J.token + r, Y1, s); lap("situ"); with_down(l.dn, [&]<Down G> { ink::down<G, 8, 1>(q, n, J.expert + a, LOT_TABLE, l.dn_off, s, Y2 + r * E, pairs); }); lap("experts down"); a = b; }
    }
    void experts_run(const Layer& l, int n) {
        using namespace ink; if (counting) { const int* id = IDS; uint32_t* u = USES + l.at * EXPERTS; q.parallel_for(sycl::range<1>(size_t(n) * USED), [=](sycl::id<1> i) { sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>(u[id[i]]).fetch_add(1); }); }
        const int JN = max_jobs(n), T = n == 1 ? 1 : 8; const int* ex = n == 1 ? IDS : J.expert; const int8_t* x = AI[0].q; const float* d = AI[0].d; if (n > 1) { make_jobs(q, n, IDS, J); lap("jobs"); gather(q, n, J, TQ, TD, XJ, XD); x = XJ; d = XD; lap("gather"); }
        if (n > 8 && l.cold) { in_lots(l, JN); collect(q, n, Y2, J.where, SH, FO); lap("collect"); return; }
        if (!pick(typename C::GateUp{}, [&](auto f) { return uint32_t(MTr<decltype(f)::F>::type) == l.gu; }, [&](auto f) { constexpr MFmt F = decltype(f)::F; const void* tab = tabs.at(l.gu); if (n == 1) gate_up<F, 1, 3>(q, JN, ex, l.table, x, d, Y1, tab); else if (n <= 8) gate_up<F, 8, 3>(q, JN, ex, l.table, x, d, Y1, tab); else gate_up<F, 8, 1>(q, JN, ex, l.table, x, d, Y1, tab); })) throw std::logic_error("no kernel for the experts"); lap("experts up");
        situ(q, JN, T, ex, J.token, Y1, SA); lap("situ"); with_down(l.dn, [&]<Down G> { if (n == 1) ink::down<G, 1, 3>(q, JN, ex, l.table, l.dn_off, SA, Y2, pairs); else if (n <= 8) ink::down<G, 8, 3>(q, JN, ex, l.table, l.dn_off, SA, Y2, pairs); else ink::down<G, 8, 1>(q, JN, ex, l.table, l.dn_off, SA, Y2, pairs); }); lap("experts down");
        collect(q, n, Y2, n == 1 ? nullptr : J.where, SH, FO); lap("collect");
    }
    // The loop's controllers c0 .. c0 + k - 1 change the input(s) in PL by messages from the pass before.
    void steer(const Layer& l, int n, int c0, int k, int inputs, const float* s0, const float* s1, std::array<const float*, 3> norms, ink::Inputs out) {
        using namespace ink; const size_t N8 = size_t((n + 7) / 8 * 8); messages(q, n, k, s0, s1, l.msg + size_t(c0) * E, PL, inputs, MSG, Z); lap("messages"); HJobs a{}, b{};
        for (int c = 0; c < k; c++) { a.j[c] = {l.down[c0 + c], Z + c * N8 * 2 * E, LOWF + c * size_t(n) * RANK}; b.j[c] = {l.gf[c0 + c], LOW + c * N8 * RANK, GF + c * size_t(n) * 2 * E}; }
        small(k, a, RANK, 2 * E, n); lap("controllers, down"); for (int c = 0; c < k; c++) to_half(q, LOWF + c * size_t(n) * RANK, LOW + c * N8 * RANK, size_t(n) * RANK); lap("controllers, to half"); small(k, b, 2 * E, RANK, n); lap("controllers, up"); control(q, n, k, PL, inputs, MSG, GF, norms, out); lap("control");
    }
    static ink::Mix blend(const std::vector<const float*>& blocks, const float* query, int queries) { ink::Mix m{}; m.states = int(blocks.size()); for (size_t i = 0; i < blocks.size(); i++) m.state[i] = blocks[i]; m.query = query; m.queries = queries; return m; }
    void visit(int vi, int n, std::vector<const float*>& blocks, const float* s0, const float* s1, float* keep) {
        using namespace ink; const Visit& v = V[vi]; const Layer& l = L[v.layer]; const bool w = l.window, loop = v.pass > 0 && v.layer >= START && v.layer < END, first = v.layer % 6 == 0; const int kinds = w && !loop ? 1 : 3; float* past = v.past;
        const std::array<const float*, 3> norms = {l.norm[0], w ? l.norm[0] : l.norm[1], w ? l.norm[0] : l.norm[2]}; Inputs in{}; for (int i = 0; i < kinds; i++) { in.i[i].a = AI[i]; if (!w || i == 0) in.i[i].h = HX[i]; }
        mix_in(q, n, blend(blocks, l.query, w ? 1 : 3), X, norms, loop ? Inputs{} : in, loop ? PL : nullptr); lap("mix"); if (loop) steer(l, n, 0, 3, w ? 1 : 3, s0, s1, norms, in);
        mat(l.q, AI[0], n, QF); mat(l.k, AI[kinds == 1 ? 0 : 1], n, KI); mat(l.v, AI[kinds == 1 ? 0 : 2], n, VI); mat(l.gate, AI[0], n, GT); lap("matrices");
        HJobs r{}; r.j[0] = {l.rel, HX[0], RL}; small(1, r, RELS, E, n); if (!w) { HJobs d{}; d.j[0] = {l.kd, HX[1], DK}; d.j[1] = {l.vd, HX[2], DV}; small(2, d, 32, E, n); } lap("position matrices");
        const bool few = bits < 8 && !w; if (few) with_bits([&](auto b) { keep_kv<b()>(q, n, KI, VI, l.kw, l.vw, DK, DV, past, v.c, WIN); }); else keep_kv(q, n, KI, VI, l.kw, l.vw, w ? nullptr : DK, w ? nullptr : DV, past, v.c, WIN); if (n > 8) { keep_past(q, n, KV, KI, past, 0, WIN); keep_past(q, n, KV, VI, past, KV, WIN); } lap("keep");
        if (few) ask<4>(q, n, QF, RL, RELS, l.q_clip, l.rel_clip, true, QI, QS, RO, TAU); else ask(q, n, QF, RL, RELS, l.q_clip, l.rel_clip, !w, QI, QS, RO, TAU); position_bias(q, n, RO, l.curves, w, PB); lap("positions");
        if (few) { with_bits([&](auto b) { if (n <= 8) attend<8, b()>(q, n, false, QI, QS, PB, RL + H * REL, RELS, v.c, AO, WIN); else attend<1, b()>(q, n, false, QI, QS, PB, RL + H * REL, RELS, v.c, AO, WIN); }); tq_unmix<8>(q, size_t(n) * H, AO); }
        else { const bool packed = rq && base && !w; float *tops = packed ? rq->near_top : nullptr, *sums = packed ? rq->near_sum : nullptr; if (n <= 8) attend<8>(q, n, w, QI, QS, PB, RL + H * REL, RELS, v.c, AO, WIN, tops, sums); else attend<1>(q, n, w, QI, QS, PB, RL + H * REL, RELS, v.c, AO, WIN, tops, sums);
            if (packed) { lap("attention, near"); join(q, *rq, int(std::find(DEEP, DEEP + 8, vi) - DEEP), n, QI, QS, AO); } } lap(w ? "attention, window" : "attention, full");
        { const float *a = AO, *g = GT; mixed_input<QD>(q, n, TO, [=](const sycl::sub_group& sg, size_t i) { return blk1(sg, a + i) * sigmoid(blk1(sg, g + i)); }); } lap("gate"); mat(l.out, TO, n, YO); lap("matrices");
        conv_add(q, n, YO, l.pw, past, 2 * KV, first ? nullptr : X, F, WIN); if (n > 8) keep_past(q, n, E, YO, past, 2 * KV, WIN); if (first) { keep_norm(q, n, X, keep); blocks.push_back(keep); } lap("add");
        Inputs fi{}; fi.i[0].h = RH; if (n == 1) fi.i[0].a = AI[0]; else { fi.i[0].tq = TQ; fi.i[0].td = TD; } const std::array<const float*, 3> fnorm = {l.ffn_norm, nullptr, nullptr};
        mix_in(q, n, blend(blocks, l.ffn_query, 1), F, fnorm, loop ? Inputs{} : fi, loop ? PL : nullptr); lap("mix"); if (loop) steer(l, n, 3, 1, 1, s0, s1, fnorm, fi);
        HJobs t{}; t.j[0] = {l.router, RH, LG}; small(1, t, EXPERTS, E, n); route(q, n, LG, l.bias, IDS, SH); lap("route"); experts_run(l, n);
        conv_add(q, n, FO, l.fw, past, 2 * KV + E, F, X, WIN); if (n > 8) keep_past(q, n, E, FO, past, 2 * KV + E, WIN); lap("add");
    }
    // All visits for the n tokens in X. With `final`, leaves the normalized output of every token in AI[0] and HX[0].
    void body(int n, bool final, const std::function<void(int)>& after = nullptr) {
        std::vector<const float*> blocks; int v = 0; auto go = [&](const float* s0, const float* s1, float* keep) { if (sp) for (int k = 0; k < 3; k++) if (v == 5 + 18 * k) q.memcpy(sp->tap[k], X, size_t(n) * E * 4); visit(v, n, blocks, s0, s1, keep); if (after) after(v); v++; };
        while (v < START) go(nullptr, nullptr, NB[0]); const auto before = blocks; q.memcpy(PX, X, size_t(n) * E * 4);
        for (int p = 0; p < PASSES; p++) { if (p) { q.memcpy(X, PX, size_t(n) * E * 4); blocks = before; } const float *s0 = NB[2 + (p + 1) % 2], *s1 = ENDS[(p + 1) % 2];  // what the pass before left: its last block and its output
            for (int l = START; l < END; l++) go(s0, s1, l == START ? NB[1] : NB[2 + p % 2]); if (p + 1 < PASSES) ink::keep_norm(q, n, X, ENDS[p % 2]); }
        while (v < VISITS) go(nullptr, nullptr, NB[4]); if (!final && !sp) return; ink::Inputs o{}; if (final) { o.i[0].a = AI[0]; o.i[0].h = HX[0]; } if (sp) o.i[0].f = sp->tap[3]; ink::mix_in(q, n, blend(blocks, out_query, 1), X, {out_norm, nullptr, nullptr}, o, nullptr); lap("mix");
    }
    void finish(int n) {  // scores of every token, softly limited to 30, and the best next one
        mat(head, AI[0], n, LOGIT); float* l = LOGIT; q.parallel_for(sycl::range<1>(size_t(n) * C::VOCAB), [=](sycl::id<1> i) { l[i] = ink::SOFTCAP * sycl::tanh(l[i] * (1 / ink::SOFTCAP)); }); for (int t = 0; t < n; t++) argmax(q, LOGIT + size_t(t) * C::VOCAB, C::VOCAB, TMP, NEXT + t);
    }

    // ---- RotQuant (rotquant.hpp): the visits without a window keep only the newest tokens as rows, from position `base` on, in a ring of `rows`; all before it are packed. How many are packed
    // when a conversation is put aside or saved depends on its length alone (packed_at), so that such a copy has a known size.
    static constexpr int NEWEST = 1024, DEEP[8] = {5, 11, 23, 35, 17, 29, 41, 47}; int base = 0; std::vector<KvHalf> rq_k, rq_v;  // DEEP: those visits, in the table's order: a layer's three passes share a code (serve/rotquant.py)
    static std::unique_ptr<ink::Far> make_rot(sycl::queue& q, const KvPair& kv, int ctx) {
        if (!kv.rot) return nullptr; const char* p = std::getenv("B4A_ROT_TABLE"); if (!p || !*p) throw std::runtime_error("RotQuant needs a table of this model (B4A_ROT_TABLE)"); auto t = rot::Table::open(p); int n = 8; for (auto& x : t) { n -= x.layers; if (x.rot || x.heads != ink::KVH / 2) n = -1000; } if (n) throw std::runtime_error("this RotQuant table is for another model"); return std::make_unique<ink::Far>(q, t, kv.rot, ctx, W); }
    static int rows_for(const KvPair& kv, int ctx, int batch) { if (!kv.rot) return (ctx + 64 + 63) / 64 * 64; static const int asked = [] { const char* p = std::getenv("B4A_ROT_WINDOW"); return p ? std::atoi(p) : 4096; }(); return int(std::bit_ceil(unsigned(std::max(asked, batch + 2 * NEWEST)))); }
    int packed_at(int p) const { return rq ? std::max(0, (p - NEWEST) / 64 * 64) : 0; }
    void rebase(int to) {  // packs the tokens before `to`, or unpacks those from `to` on
        if (!rq || to == base) return; q.wait_and_throw(); const bool pack = to > base;
        if (!pack && pos < base) base = std::max(to, (pos + 63) / 64 * 64);  // packed tokens after `pos` were taken back: unpacked too, they would write over the ring's rows of those before it
        for (int a = std::min(to, base), end = std::max(to, base), k; a < end; a += k) { k = std::min(ink::PLAIN, end - a); if (!pack) rq->decode(rq_k, rq_v, a, k, 0); for (int i = 0; i < 8; i++) (pack ? ink::to_plain : ink::from_plain)(q, V[DEEP[i]].c, a, k, rq_k[i], rq_v[i]); if (pack) rq->encode(rq_k, rq_v, 0, k); q.wait_and_throw(); }
        if (!pack) { if (sp) for (auto& l : sp->l) if (!l.window) for (int a = to; a < base; a++) { const size_t r = size_t(a & l.c.mask) * ink::KVH; q.memset(l.c.ks + r, 0, ink::KVH * 2); q.memset(l.c.vs + r, 0, ink::KVH * 2); } rq->use(to); }  // the drafter's rows are not in the code: they stay blank
        q.wait_and_throw(); set_base(to);
    }
    void set_base(int to) { if (!base != !to) for (auto& g : graphs) g.reset(); base = to; }  // the recorded passes are others with packed tokens and without
    void ready(int end) { if (rq && end - base > rows - 64) rebase(packed_at(pos)); }

    // ---- Passes.
    using Graph = ex::command_graph<ex::graph_state::executable>; std::unique_ptr<Graph> graphs[W + 1]; double record_s = 0; int passes[W + 1] = {}; static constexpr int SLOTS = 8; Age age[W + 1], guess_age[W]; int renewed = 0;  // see recordings.hpp
    float *host_x = nullptr, *host_logits = nullptr, *host_tau = nullptr, *bulk_x = nullptr, *bulk_tau = nullptr; ink::Win* host_win = nullptr; int* host_next = nullptr; int turn = 0, pos = 0, last_next = 0, proposed = 0, by_hint = 0; const float* given = nullptr;
    uint64_t bulk_n = 0; double bulk_s = 0, lap_t = 0; bool prof = std::getenv("B4A_PROF") != nullptr, timing = false; std::map<std::string, double> laps;
    static double secs() { return Model::secs(); }
    // With B4A_TRACE set, prompt batches wait after every kernel, so that a GPU error names the one that failed. Without it, the visit.
    bool tracing = std::getenv("B4A_TRACE") != nullptr, traced = false; int at_visit = -1;
    // With B4A_MARKS set, the GPU itself writes to main memory after every kernel of a batch. That names the kernel that failed without the waits
    // of B4A_TRACE, which can hide a failure. seen: how many marks were read before the visit ended, to show that they arrive in time.
    bool marking = std::getenv("B4A_MARKS") != nullptr, marked = false; volatile uint32_t* crumb = nullptr; std::vector<const char*> steps;
    std::string marks() {
        if (!marked || !crumb) return ""; q.ext_oneapi_prod(); uint32_t last = *crumb, seen = 0; const double a = secs(); while (last < steps.size() && secs() - a < 8) { const uint32_t now = *crumb; if (now != last) seen++, last = now; }
        std::string s = ", " + std::to_string(last) + " of " + std::to_string(steps.size()) + " steps done (" + std::to_string(seen) + " seen live), last done: " + (last ? steps[last - 1] : "none") + ", then: " + (last < steps.size() ? steps[last] : "none"); return s;
    }
    void put_mark(const char* name) {
        if (!crumb) crumb = sycl::malloc_host<uint32_t>(16, q); if (steps.empty()) *crumb = 0; steps.push_back(name); uint32_t* p = const_cast<uint32_t*>(crumb); const uint32_t v = uint32_t(steps.size());
        q.parallel_for(sycl::nd_range<1>(1, 1), [=](sycl::nd_item<1>) SYCL_ESIMD_KERNEL { es::block_store<uint32_t, 1>(p, es::simd<uint32_t, 1>(v), es::properties{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::uncached>, es::alignment<4>}); });
    }
    void check(const char* name, int n) { const std::string m = marks(); try { q.wait_and_throw(); } catch (std::exception& x) { throw std::runtime_error(std::string(x.what()) + " (batch of " + std::to_string(n) + " at position " + std::to_string(pos) + ", visit " + std::to_string(at_visit) + ", " + name + m + ")"); } if (marked && at_visit == 20 && !pos) fprintf(stderr, "marks work: %s\n", m.c_str()); steps.clear(); }
    void lap(const char* name) { if (marked) put_mark(name); if (traced) check(name, 0); if (!timing) return; q.wait_and_throw(); const double t = secs(); laps[name] += t - lap_t; lap_t = t; }
    void embed(int id, float* o) const {
        if (id < 0) { std::memcpy(o, given + size_t(-1 - id) * E, size_t(E) * 4); return; } if (id >= C::VOCAB) throw std::runtime_error("token " + std::to_string(id) + " is outside the vocabulary"); any_row(emb_type, emb_store.data() + size_t(id) * emb_row, E, o);
        double s = 0; for (int i = 0; i < E; i++) s += double(o[i]) * o[i]; const float f = float(1 / std::sqrt(s / E + ink::EPS)); for (int i = 0; i < E; i++) o[i] *= f * tok_norm[i]; }
    static float tau(int p) { return 1.0f + 0.1f * std::log(std::max(1.0f, float(p + 1) / 8192.0f)); }  // the layers without a window sharpen their scores with the position
    void upload(const int* t, int n, int T, float* hx, float* ht, ink::Win* hw) { for (int i = 0; i < T; i++) { embed(t[std::min(i, n - 1)], hx + size_t(i) * E); ht[i] = tau(pos + i); } hw->pos = pos; hw->base = base; q.memcpy(X, hx, size_t(T) * E * 4); q.memcpy(TAU, ht, size_t(T) * 4); q.memcpy(WIN, hw, sizeof(ink::Win)); }
    // n tokens, filled up to a size we have a recording for. The extra rows are overwritten by the next pass.
    void pass(const int* t, int n) {
        if (pos + n > ctx) throw std::runtime_error("the context is full"); ready(pos + W); const int T = n == 1 ? 1 : n <= 4 ? 4 : 8, s = ++turn % SLOTS; if (!s) q.wait_and_throw(); if (age[T].over()) { q.wait_and_throw(); graphs[T].reset(); renewed++; } if (!graphs[T]) { age[T].fresh(); const double a = secs(); q.wait_and_throw(); graphs[T] = record([&] { body(T, true); finish(T); if (sp) show(T); }); record_s += secs() - a; }
        upload(t, n, T, host_x + size_t(s) * W * E, host_tau + s * W, host_win + s); q.ext_oneapi_graph(*graphs[T]); passes[T]++; age[T].ran(); if (sp) sp->row = n - 1;
    }
    template <class Fn> std::unique_ptr<Graph> record(Fn&& f) { ex::command_graph g{q.get_context(), q.get_device()}; g.begin_recording(q); try { f(); } catch (...) { g.end_recording(q); throw; } g.end_recording(q); return std::make_unique<Graph>(g.finalize()); }
    // It waits after every visit: all 48 in one go are 1.3 to 2.1 s of queued work per batch.
    void bulk(const int* t, int n) {
        if (pos + n > ctx) throw std::runtime_error("the context is full"); const double a = secs();
        for (int i = 0; i < n;) { const int k = std::min(cap, n - i); q.wait_and_throw(); ready(pos + k); parallel_for(k, [&](int j) { embed(t[i + j], bulk_x + size_t(j) * E); }, 8); for (int j = 0; j < k; j++) bulk_tau[j] = tau(pos + j); host_win[0].pos = pos; host_win[0].base = base;
            q.memcpy(X, bulk_x, size_t(k) * E * 4); q.memcpy(TAU, bulk_tau, size_t(k) * 4); q.memcpy(WIN, host_win, sizeof(ink::Win)); at_visit = -1; check("upload", k); lap_t = secs(); timing = prof; traced = tracing; marked = marking; at_visit = 0; body(k, false, [&](int v) { check("whole visit", k); at_visit = v + 1; }); if (sp) { show(k); sp->row = k - 1; } check("drafter", k); traced = marked = timing = false; pos += k; i += k; } bulk_n += n; bulk_s += secs() - a;
    }

public:
    Engine(sycl::queue qq, const std::string& path, const LoadOptions& o, int context, int, double, const KvPair& kv, bool, int batch) : bits(kv.name[0] != 't' ? 8 : kv.name[2] - '0'), q(qq), rq(make_rot(q, kv, (context + 15) / 16 * 16)), kv_name(kv.name), file(path), vram(qq, o.reserve, o.limit), ctx((context + 15) / 16 * 16), rows(rows_for(kv, ctx, std::clamp(batch / 32 * 32, W, MOST))), cap(std::clamp(batch / 32 * 32, W, MOST)), batched(batch >= 32) {
        if (file.signature() != C::signature) throw std::runtime_error(path + ": this module was built for a different file"); check_device(q.get_device()); if (const char* s = std::getenv("B4A_SLICE")) cap = std::clamp(std::atoi(s) / 32 * 32, 32, MOST);
        try { plan(); scratch(); if (!o.mtp.empty()) plan_spark(o.mtp); place(o); } catch (FitError& x) { throw BudgetError(std::string(x.what()) + ". This model keeps its whole cache in VRAM: use a smaller context"); }
        try { fill(); host_x = pin<float>(size_t(SLOTS) * W * E); host_win = pin<ink::Win>(SLOTS); host_tau = pin<float>(SLOTS * W); host_logits = pin<float>(size_t(W) * C::VOCAB); host_next = pin<int>(W); bulk_x = pin<float>(size_t(cap) * E); bulk_tau = pin<float>(cap); if (sp) { sp->host_win = pin<ink::Win>(SLOTS); sp->host_x = pin<float>(size_t(SLOTS) * E); sp->host_guess = pin<int>(ink::BLOCK); } reset(); } catch (...) { release(); throw; }
    }
    ~Engine() { try { q.wait(); } catch (...) {} release(); }
    void release() { for (void* p : pinned) sycl::free(p, q); pinned.clear(); }
    void reset() { q.wait_and_throw(); if (rq) rq->use(0); set_base(0); pos = last_next = proposed = resting = 0; earning = 2; wide = false; for (auto& v : V) q.memset(v.past, 0, size_t(ink::PAST) * ink::CHANNELS * 4); q.wait_and_throw(); }
    int eval(const int* t, int n, float* logits) {
        int i = 0, k = 0; while (batched && n - i > 32) { k = std::min(cap, (n - i - 1) / 32 * 32); bulk(t + i, k); i += k; } for (; i < n; i += k) { k = std::min<int>(W, n - i); pass(t + i, k); pos += k; }
        if (logits) q.memcpy(host_logits, LOGIT + size_t(k - 1) * C::VOCAB, size_t(C::VOCAB) * 4); q.memcpy(host_next, NEXT + k - 1, 4).wait_and_throw(); if (logits) std::memcpy(logits, host_logits, size_t(C::VOCAB) * 4); rearrange(n); return last_next = *host_next;
    }
    void read(const int* t, int n) { if (n < 32 || n % 32) throw std::logic_error("read: bad batch"); bulk(t, n); }
    void feed(const int* t, int n, const float* r, const int*, int) { if (n < 1 || !r) throw std::logic_error("feed: bad batch"); given = r; try { if (n >= 32 && n % 32 == 0) bulk(t, n); else for (int i = 0; i < n; i += W) { const int k = std::min<int>(W, n - i); pass(t + i, k); pos += k; } } catch (...) { given = nullptr; throw; } given = nullptr; }
    // Drafting, as in engine.hpp: guess up to 3 or 7 tokens, check them in one pass, keep those before the first wrong one. It rests when few are right.
    double earning = 2, guess_s = 0; int resting = 0, rounds[W] = {}; bool wide = false; std::unique_ptr<Graph> guessing[W];
    void learn(int right) { rounds[right]++; earning += (right - earning) * 0.2; if (earning < 0.7) { resting = 24; earning = 1.1; } wide = earning > (wide ? 1.7 : 2.2); }  // 7 guesses cost a quarter more than 3
    int guesses(int size) { if (!sp || resting > 0 || pos < 1) return 0; size = std::min({size, W - 1, ctx - pos - 1}); return size >= 7 && wide ? 7 : size >= 3 ? 3 : 0; }
    void think(int token, int size, int* t) {
        const double a = secs(); Spark& s = *sp; if (guess_age[size].over()) { q.wait_and_throw(); guessing[size].reset(); renewed++; } if (!guessing[size]) { guess_age[size].fresh(); q.wait_and_throw(); guessing[size] = record([&] { guess(size); }); record_s += secs() - a; } const int k = ++turn % SLOTS; if (!k) q.wait_and_throw(); float* x = s.host_x + size_t(k) * E; any_row(emb_type, emb_store.data() + size_t(token) * emb_row, E, x); double z = 0; for (int i = 0; i < E; i++) z += double(x[i]) * x[i]; const float f = float(1 / std::sqrt(z / E + ink::EPS)); for (int i = 0; i < E; i++) x[i] *= f * s.tok_norm[i];
        s.host_win[k].pos = pos; s.host_win[k].base = base; s.host_win[k].pad[0] = s.row; s.host_win[k].pad[1] = token; q.memcpy(s.win, s.host_win + k, sizeof(ink::Win)); q.memcpy(s.block, x, size_t(E) * 4); q.ext_oneapi_graph(*guessing[size]); guess_age[size].ran(); q.memcpy(s.host_guess, s.guess, size_t(size + 1) * 4).wait_and_throw(); t[0] = token; std::copy(s.host_guess + 1, s.host_guess + size + 1, t + 1); guess_s += secs() - a;
    }
    // Guesses that come from outside, for the next draft() or propose(): see echo.hpp. Returns how many of them that will check.
    int hints[W], hint_n = 0;
    int hint(const int* g, int n) { hint_n = 0; if (!g) return W - 1; hint_n = std::max(0, std::min({n, W - 1, ctx - pos - 1})); std::copy(g, g + hint_n, hints); return hint_n; }
    int draft(int token, int size, int* out) {
        const int given_n = std::exchange(hint_n, 0); size = given_n ? given_n : guesses(size); if (!size) { if (resting) resting--; out[0] = eval(&token, 1, nullptr); return 1; } int t[W]; if (given_n) { t[0] = token; std::copy(hints, hints + size, t + 1); } else think(token, size, t); pass(t, size + 1); q.memcpy(host_next, NEXT, size_t(size + 1) * 4).wait_and_throw();
        int n = 0; while (n < size && host_next[n] == t[n + 1]) n++; pos += n + 1; if (sp) sp->row = n; if (!given_n) learn(n); std::copy(host_next, host_next + n + 1, out); last_next = out[n]; rearrange(n + 1); return n + 1;
    }
    int propose(int token, int size, int* t, const float** logits) { by_hint = std::exchange(hint_n, 0); size = by_hint ? by_hint : guesses(size); if (by_hint) { t[0] = token; std::copy(hints, hints + size, t + 1); } else if (size) think(token, size, t); else { if (resting) resting--; t[0] = token; } pass(t, size + 1); q.memcpy(host_logits, LOGIT, size_t(size + 1) * C::VOCAB * 4).wait_and_throw(); proposed = size + 1; *logits = host_logits; return size; }
    void accept(int n) { if (n < 1 || n > proposed) throw std::logic_error("nothing to accept"); if (proposed > 1 && !by_hint) learn(n - 1); pos += n; if (sp) sp->row = n - 1; proposed = 0; rearrange(n); }

    // ---- Checkpoints. They hold what is overwritten as the conversation goes on: the convolutions' last inputs and the rows of the layers with a window.
    struct MarkTop { int pos, last; bool whole; }; struct Mark : MarkTop { std::unique_ptr<uint8_t[]> data; size_t size = 0; };
    size_t mark_bytes(bool whole) const { return mark_bytes(whole, pos); }
    size_t mark_bytes(bool whole, int p) const { size_t n = 0; for (auto& v : V) { n += size_t(3) * ink::CHANNELS * 4; if (L[v.layer].window) n += size_t(KEPT) * ink::row_bytes(8); else if (whole) n += near_rows(p) * ink::row_bytes(bits); } if (whole && rq) n += rq->raw_bytes(packed_at(p)); if (sp) { n += size_t(E) * 4 + size_t(2 * KEPT) * ink::row_bytes(8); if (whole) n += near_rows(p) * ink::row_bytes(bits); } return n; }
    size_t near_rows(int p) const { return size_t((p - packed_at(p) + 15) / 16 * 16); }
    void move(uint8_t* at, bool out, int p, bool whole) {
        auto copy = [&](void* g, size_t n) { if (out) q.memcpy(at, g, n); else q.memcpy(g, at, n); at += n; };
        auto span = [&](const ink::Cache& c, int a, int n) { const size_t row = c.mask == 0x7FFFFFFF ? ink::KV * bits / 8 : ink::KV; copy(c.k + size_t(a) * row, size_t(n) * row); copy(c.v + size_t(a) * row, size_t(n) * row); copy(c.ks + size_t(a) * ink::KVH, size_t(n) * ink::KVH * 2); copy(c.vs + size_t(a) * ink::KVH, size_t(n) * ink::KVH * 2); };
        auto rows_of = [&](const ink::Cache& c, bool window) { if (window) { const int a = (std::max(0, p - 1024) / 16 * 16) & (RING - 1), n = std::min<int>(KEPT, RING - a); span(c, a, n); if (n < KEPT) span(c, 0, KEPT - n); } else if (whole && p) { const int a = base & c.mask, n = int(near_rows(p)), k = rq ? std::min(n, rows - a) : n; span(c, a, k); if (k < n) span(c, 0, n - k); } };
        if (whole && rq) { if (!out) { rq->use(packed_at(p)); set_base(packed_at(p)); } rq->raw(base, copy); }
        for (auto& v : V) { for (int i = 3; i >= 1; i--) copy(v.past + size_t((p - i) & (ink::PAST - 1)) * ink::CHANNELS, size_t(ink::CHANNELS) * 4); rows_of(v.c, L[v.layer].window); }
        if (sp) { for (auto& l : sp->l) rows_of(l.c, l.window); copy(sp->context + size_t(out ? sp->row : 0) * E, size_t(E) * 4); if (!out) sp->row = 0; } q.wait_and_throw();
    }
    Mark* mark(bool whole) { q.wait_and_throw(); if (whole) rebase(packed_at(pos)); auto k = std::make_unique<Mark>(Mark{{pos, last_next, whole}, std::make_unique_for_overwrite<uint8_t[]>(mark_bytes(whole)), mark_bytes(whole)}); move(k->data.get(), true, pos, whole); return k.release(); }
    Mark* unpack(const void* h, size_t hn, size_t size) {
        auto k = std::make_unique<Mark>(); if (hn != sizeof(MarkTop)) throw std::runtime_error("a checkpoint of another version"); std::memcpy(static_cast<MarkTop*>(k.get()), h, hn); if (k->pos < 0 || k->pos >= ctx || k->last < 0 || k->last >= C::VOCAB || size != mark_bytes(k->whole, k->pos)) throw std::runtime_error("a damaged checkpoint"); k->data = std::make_unique_for_overwrite<uint8_t[]>(size); k->size = size; return k.release(); }
    void rewind(Mark& k) { if (!k.whole && k.pos > pos) throw std::logic_error("cannot go forward to a checkpoint"); q.wait_and_throw(); move(k.data.get(), false, k.pos, k.whole); pos = k.pos; last_next = k.last; proposed = 0; if (base > packed_at(pos)) rebase(packed_at(pos)); }
    int session(const std::string& path, bool save) {
        std::unique_ptr<FILE, int (*)(FILE*)> f(fopen(path.c_str(), save ? "wb" : "rb"), fclose); if (!f) throw std::runtime_error("cannot open " + path); char magic[32] = {}; snprintf(magic, sizeof magic, "%s %s", rq ? kv_name[2] == '1' ? "B4AINKR1" : kv_name[3] == '7' ? "B4AINKR7" : kv_name[3] == '5' ? "B4AINKR5" : "B4AINKR2" : bits == 8 ? "B4AINK1" : bits == 4 ? "B4AINKT" : bits == 3 ? "B4AINKT3" : "B4AINKT2", C::signature); uint64_t size = 0; auto need = [&](bool ok) { if (!ok) throw std::runtime_error(path + (save ? ": could not write" : ": not a session of this model, or damaged")); };
        if (save) { std::unique_ptr<Mark> k(mark(true)); size = k->size; need(fwrite(magic, 32, 1, f.get()) == 1 && fwrite(static_cast<MarkTop*>(k.get()), sizeof(MarkTop), 1, f.get()) == 1 && fwrite(&size, 8, 1, f.get()) == 1 && fwrite(k->data.get(), 1, size, f.get()) == size); }
        else { char m[32]; MarkTop h{}; need(fread(m, 32, 1, f.get()) == 1 && !std::memcmp(m, magic, 32) && fread(&h, sizeof h, 1, f.get()) == 1 && fread(&size, 8, 1, f.get()) == 1 && h.whole); std::unique_ptr<Mark> k(unpack(&h, sizeof h, size)); need(fread(k->data.get(), 1, size, f.get()) == size); rewind(*k); } return last_next;
    }
    void seek(int cached, int position) { if (cached < pos || cached >= ctx || position != cached || (rq && cached != pos)) throw std::runtime_error("cannot move there"); q.wait_and_throw(); for (auto& v : V) { const size_t n = size_t(L[v.layer].window ? RING : rows) * ink::KVH * 2; q.memset(v.c.ks, 0, n); q.memset(v.c.vs, 0, n); q.memset(v.past, 0, size_t(ink::PAST) * ink::CHANNELS * 4); } q.wait_and_throw(); pos = cached; }
    // With REF_DUMP set to a file: the pieces of visit REF_VISIT, for every token, as ref_inkling writes them.
    void dump(int v) {
        const char *f = std::getenv("REF_DUMP"), *w = std::getenv("REF_VISIT"); if (!f || v != (w ? std::atoi(w) : 0)) return; std::unique_ptr<FILE, int (*)(FILE*)> o(fopen(f, "ab"), fclose); if (!o) return; auto put = [&](const char* n, const float* p, int k) { std::vector<float> a(k); q.memcpy(a.data(), p, size_t(k) * 4).wait_and_throw(); fwrite(n, 1, std::strlen(n) + 1, o.get()); fwrite(&k, 4, 1, o.get()); fwrite(a.data(), 4, k, o.get()); };
        put("q", QF, ink::QD); put("k", KI, ink::KV); put("v", VI, ink::KV); put("gate", GT, ink::QD); put("heads", AO, ink::QD); put("sink", RL + ink::H * ink::REL, ink::H); put("out", YO, E); put("ffn_inp", F, E); put("router", LG, ink::EXPERTS); put("experts", FO, E); put("l_out", X, E);
    }
    void trace(int token) {
        upload(&token, 1, 1, host_x, host_tau, host_win); std::vector<float> a(E); body(1, true, [&](int v) { dump(v); q.memcpy(a.data(), X, E * 4).wait_and_throw(); double s = 0; for (float x : a) s += x; printf("l_out-%d %.4f %.4f %.4f %.4f sum %.6f\n", v, a[0], a[1], a[2], a[E - 1], s); }); finish(1); int nx; q.memcpy(&nx, NEXT, 4).wait_and_throw(); printf("next %d\n", nx); fflush(stdout); pos++;
    }
    void save_profile(const std::string& path) {
        if (!counting) throw std::runtime_error("nothing was counted: set B4A_COUNT=1 before starting"); std::vector<uint32_t> c(N_EX); q.memcpy(c.data(), USES, c.size() * 4).wait_and_throw(); FILE* f = fopen(path.c_str(), "wb"); const uint32_t magic = 0x50453451u; bool ok = f && fwrite(&magic, 4, 1, f) == 1 && fwrite(c.data(), 4, c.size(), f) == c.size(); if (f) ok = fclose(f) == 0 && ok; if (!ok) throw std::runtime_error("could not write " + path); }
    struct Status { int pos, ctx, resident, experts, experts_ram, lodging; double planned, runtime, dense, hot, free, uses = 0, uses_ram = 0, copied = 0; };
    uint64_t rot_bytes() const { return rq ? rq->bytes() : 0; }  // RotQuant takes its memory by itself
    Status status() { return {pos, ctx, ctx, N_EX - cold_n, cold_n, 0, gib(vram.planned() + rot_bytes()), gib(runtime_bytes + rot_bytes()), gib(dense_bytes), gib(hot_bytes), gib(free_vram(q)), double(uses_all), double(uses_ram), double(moved)}; }
    std::string stats() {
        std::ostringstream s; s.precision(2); s << std::fixed << "context " << ctx << " (" << ctx << " in VRAM, KV " << kv_name << ") | VRAM " << gib(vram.planned() + rot_bytes()) << " GiB (runtime " << gib(runtime_bytes + rot_bytes()) << ", dense " << gib(dense_bytes) << ", experts " << gib(hot_bytes) << "), free " << gib(free_vram(q)) << " GiB" << vram.moved() << " | recording " << record_s << " s, " << renewed << " made anew"; if (cold_n) s << " | experts: " << N_EX - cold_n << " in VRAM, " << cold_n << " (" << gib(cold_bytes) << " GiB) in RAM" << (homes ? "" : ", in fixed places") << "; " << (uses_all ? 100.0 * double(uses_ram) / double(uses_all) : 0) << "% of the uses came from RAM, " << moved << " moved in " << move_s << " s";
        if (bulk_n) { s << " | " << bulk_n << " prompt tokens in batches of " << cap << " at " << double(bulk_n) / bulk_s << " tok/s"; for (auto& [k, t] : laps) s << "\n    " << k << ": " << t * 1e6 / double(bulk_n) << " us per token"; }
        int all = 0, right = 0; for (int i = 0; i < W; i++) all += rounds[i], right += i * rounds[i]; if (all) { s << " | " << all << " drafts, " << double(right) / all << " right on average (by number right:"; for (int i = 0; i < W; i++) s << " " << rounds[i]; s << "), guessing " << guess_s * 1000 / all << " ms each"; }
        if (prof) for (int T : {1, 4, 8}) if (passes[T]) s << parts(T); return s.str();
    }
    // With B4A_PROF set: a pass of T tokens, kernel by kernel, with a wait after each. Spoils the conversation.
    std::string parts(int T) {
        std::ostringstream s; s.precision(2); s << std::fixed << "\n  pass of " << T << ":"; auto old = laps; q.wait_and_throw(); for (int i = 0; i < 3; i++) { if (i < 2) laps.clear(); lap_t = secs(); timing = true; body(T, true); finish(T); lap("head"); timing = false; }
        double all = 0; for (auto& [k, t] : laps) { s << " " << k << " " << t * 500 << ","; all += t * 500; } const double a = secs(); for (int i = 0; i < 5; i++) q.ext_oneapi_graph(*graphs[T]); q.wait_and_throw(); s << " together " << all << " ms, recorded " << (secs() - a) * 200 << " ms"; laps = old; return s.str(); }
};
} // namespace b4a
