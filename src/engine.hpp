// Runs a Qwen3.5-style hybrid model: with experts, or dense, with ternary or ordinary weights. Also Qwen4 (HYPER), whose own parts are in kernels_qwen4.hpp. 1 to WINDOW tokens per pass, optionally drafting with its MTP layer. Long prompts go through bulk(). C is the module's generated Config.
#pragma once
#include "kernels_team.hpp"
#include "cpu_attn.hpp"
#include "rotquant.hpp"
#include "kernels_ternary.hpp"
#include "kernels_mixed.hpp"
#include "kernels_qwen4.hpp"
#include "kernels_fold.hpp"
#include "kernels_compact.hpp"
#include "kernels_streams.hpp"
#include "ngram.hpp"
#include "draft_flash.hpp"
#include "loop_q4.hpp"
#include "loader.hpp"
#include "module_lists.hpp"
#include "spill.hpp"
#include "recordings.hpp"
#include <immintrin.h>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <sstream>

namespace b4a {
namespace ex = sycl::ext::oneapi::experimental;

// Sub-groups per row: the fastest measured split for each shape (results-dense-a770m.txt).
template <DFmt F, int K, int N> constexpr int best_split() { return K == 2048 ? (N <= 1024 ? 4 : 1) : K == 4096 ? (F == DFmt::IQ4_XS ? 2 : 4) : K == 8192 ? 16 : 1; }

// The same for ternary matrices: threads that share 16 rows (results-ternary-a770m.txt).
// The wide, short one needs few threads for 1 token, where memory is the limit, but many for 8, where the arithmetic is.
template <int K, int N, int T> constexpr int tern_split() { return K == 17408 ? (T == 1 ? 1 : 8) : K == 6144 ? 4 : N == 6144 ? 4 : N == 10240 || N == 12288 ? 2 : 8; }

// One row of the embedding table, decoded on the CPU.
inline void embed_row(const DenseTensor& t, int id, float* out) {
    const int K = int(t.dims[0]); const size_t rb = t.bytes / t.dims[1]; const uint8_t* p = t.ptr + size_t(id) * rb;
    if (with_tfmt(t.type, [&]<TFmt F> { tern_row<F>(p, K, out); })) return;
    any_row(t.type, p, K, out);
}

// The cache formats we build kernels for, largest first.
struct KvPair { const char* name; KvQ k, v; double rot = 0; };  // rot: RotQuant's bits a number for all but the newest tokens (rotquant.hpp)
inline constexpr KvPair kKvPairs[] = {{"int8", KvQ::Int8, KvQ::Int8}, {"int8/int4", KvQ::Int8, KvQ::Int4}, {"int4", KvQ::Int4, KvQ::Int4}, {"tq4", KvQ::TQ4, KvQ::TQ4},
                                      {"tq4/tq3", KvQ::TQ4, KvQ::TQ3}, {"tq3", KvQ::TQ3, KvQ::TQ3}, {"tq4/tq2", KvQ::TQ4, KvQ::TQ2}, {"tq3/tq2", KvQ::TQ3, KvQ::TQ2}, {"tq2", KvQ::TQ2, KvQ::TQ2},
                                      {"rq1", KvQ::Int8, KvQ::Int8, 1}, {"rq05", KvQ::Int8, KvQ::Int8, 0.5}, {"rq025", KvQ::Int8, KvQ::Int8, 0.25}};
inline const KvPair& find_kv(const std::string& n) { for (auto& p : kKvPairs) if (n == p.name) return p; std::string all; for (auto& p : kKvPairs) all += std::string(all.empty() ? "" : ", ") + p.name; throw std::runtime_error("unknown KV cache format " + n + "; choose from " + all); }

template <class C> class Engine {
    static constexpr int E = C::EMBD, QKV = (2 * C::K_HEADS + C::V_HEADS) * C::STATE, VD = C::V_HEADS * C::STATE, AD = C::HEADS * C::HEAD_DIM, KV = C::KV_HEADS * C::HEAD_DIM, RING = 64, W = WINDOW, STATE_F = C::V_HEADS * C::STATE * C::STATE, AB = 2 * W * 2 * C::V_HEADS;
    using Flash = typename std::conditional_t<E == 2048, flash::Sized<2048, 6144, 16, 2>, std::conditional_t<E == 4096, flash::Sized<4096, 12288, 32, 8, 6, 8, 4096, true>, flash::Sized<5120, 17408, 32, 8>>>::Flash;  // a DFlash2 drafter of this model's width
    static constexpr bool TWIN = requires { C::TWICE; };  // SenseNova-Loop: two streams, and layers that run twice
    static constexpr bool MOE = C::EXPERTS > 0, HYPER = requires { C::GRAM_HEADS; }, TERN = requires { typename C::Ternary; }, FOLDS = [] { if constexpr (requires { typename C::GateUpIQ; }) return []<class... F>(List<F...>) { return ((F::F == Fmt::PTQ1_S) || ...); }(typename C::GateUpIQ{}); else return false; }(); using ActD = std::conditional_t<TERN, ActT, ActM>;  // ActD: inputs of a dense model's matrices
    static constexpr int MTPX = [] { if constexpr (requires { C::MTP_EXPERTS; }) return C::MTP_EXPERTS; else return C::EXPERTS; }(), MOSTX = MTPX > C::EXPERTS ? MTPX : C::EXPERTS;  // experts of the MTP layer, and of the largest layer
    template <class F> static void with_count(int l, F&& f) { if constexpr (MTPX != C::EXPERTS) if (l >= C::LAYERS) { f.template operator()<MTPX>(); return; } f.template operator()<C::EXPERTS>(); }
    // Pruning and merging while the model runs, an experiment. The router never takes the experts that are left out, by a score that nothing can make up for. A merged one is left out too,
    // but the most similar expert in VRAM (by what the router looks for) answers for it: it gets the other's chances too, less by how unlike the two are. The file stays as it is. At 0 percent the recorded passes hold no trace of it.
    static constexpr int KIN = 4;  // the most experts that one can answer for
    float *unwanted = nullptr, *alike = nullptr; int* kin = nullptr; std::vector<uint8_t> left_out; std::string counts; std::vector<uint32_t> whole_uses, seen_uses;  // uses by the whole model since loading: what a thinned one chooses says nothing about those it lacks
    template <int X_> void unwant(int l, float* score, int n) {
        if (!thinned.any() || l >= C::LAYERS) return; const float* b = unwanted + size_t(l) * C::EXPERTS;
        if (thinned.merges()) { const int* k = kin + size_t(l) * C::EXPERTS * KIN; const float* a = alike + size_t(l) * C::EXPERTS * KIN; q.parallel_for(sycl::range<1>(size_t(n) * X_), [=](sycl::id<1> i) { const size_t x = i % X_, row = i - x; float s = score[i]; const int* mine = k + x * KIN; if (mine[0] < 0) return; for (int j = 0; j < KIN && mine[j] >= 0; j++) { const float o = score[row + mine[j]] + a[x * KIN + j]; s = sycl::fmax(s, o) + sycl::log1p(sycl::exp(-sycl::fabs(s - o))); } score[i] = s; }); }
        q.parallel_for(sycl::range<1>(size_t(n) * X_), [=](sycl::id<1> i) { score[i] += b[i % X_]; }); }
    // For each expert of a layer the rows of the router, without what they have in common and of length 1: their products say how alike two experts are.
    std::vector<float> tastes(int l) requires (C::EXPERTS > 0) {
        constexpr int X = C::EXPERTS; std::vector<float> r(size_t(X) * E), mean(E, 0.0f); q.memcpy(r.data(), f32(blk_(l, "ffn_gate_inp.weight")), r.size() * 4).wait_and_throw(); for (int x = 0; x < X; x++) for (int i = 0; i < E; i++) mean[i] += r[size_t(x) * E + i] / X;
        for (int x = 0; x < X; x++) { float* p = &r[size_t(x) * E]; float z = 0; for (int i = 0; i < E; i++) p[i] -= mean[i], z += p[i] * p[i]; z = z > 0 ? 1 / std::sqrt(z) : 0; for (int i = 0; i < E; i++) p[i] *= z; } return r;
    }
    // Two steps over the experts that are not in VRAM, each a percentage of those that the step before left: pruning, the least used first, then merging, where those go first whose use times their
    // distance from the expert that will answer for them is smallest (or merging first). A layer keeps at least twice as many experts as a token takes. Returns how many are left out.
    struct Thin { int prune = 0, merge = 0; bool merge_first = false, recent = false, even = false; int keep = 25; std::vector<std::array<int, 2>> layer; /* layer: prune and merge for single layers, -1: as the others; recent: go by what was used since loading, not by the profile too; even: the same share of every layer; keep: percent of all experts, the most used, that stay, at least 25, so that no more than 75 can go */
        bool any() const { return prune || merges() || std::any_of(layer.begin(), layer.end(), [](auto& x) { return x[0] > 0; }); } bool merges() const { return merge || std::any_of(layer.begin(), layer.end(), [](auto& x) { return x[1] > 0; }); } bool operator==(const Thin&) const = default; } thinned;
    int thin(Thin t) requires (C::EXPERTS > 0) {
        t.prune = std::clamp(t.prune, 0, 100); t.merge = std::clamp(t.merge, 0, 100); t.keep = std::clamp(t.keep, 25, 100); constexpr int X = C::EXPERTS, LS = C::LAYERS; t.layer.resize(LS, {-1, -1}); if (t == thinned || (!t.any() && !thinned.any())) { thinned = t; return int(std::count(left_out.begin(), left_out.end(), 1)); }
        q.wait_and_throw(); const size_t N = size_t(LS) * X; { std::vector<uint32_t> c(N); q.memcpy(c.data(), USES, N * 4).wait_and_throw(); whole_uses.resize(N, 0); seen_uses.resize(N, 0); if (!thinned.any()) for (size_t i = 0; i < N; i++) whole_uses[i] += c[i] - seen_uses[i]; seen_uses = std::move(c); }
        std::vector<uint8_t> gone(N, 0); size_t out = 0, into = 0, ram = 0; std::vector<int> k(t.merges() ? N * KIN : 0, -1); std::vector<float> near_(k.size(), 0.0f); double like = 0;
        if (t.any()) {
            std::vector<uint32_t> was(N); const std::vector<uint32_t>& now = whole_uses; if (std::unique_ptr<FILE, int (*)(FILE*)> f(counts.empty() ? nullptr : fopen(counts.c_str(), "rb"), [](FILE* x) { return x ? fclose(x) : 0; }); !f || fseek(f.get(), 4, SEEK_SET) || fread(was.data(), 4, N, f.get()) != N) was.assign(N, 0);
            auto uses = [&](int i) { return t.recent ? std::pair<uint64_t, uint64_t>(now[i], was[i]) : std::pair<uint64_t, uint64_t>(uint64_t(was[i]) + now[i], 0); }; auto away = [&](int i) { return !m.moe[i / X].vram[i % X]; };
            std::vector<int> order(N), kept(LS, X), rank(N); std::iota(order.begin(), order.end(), 0); std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return uses(a) < uses(b); }); for (size_t i = 0; i < N; i++) rank[order[i]] = int(N - 1 - i), ram += away(int(i));  // rank 0: the most used
            auto top = [&](int i, int percent) { return rank[i] < int(N * size_t(percent) / 100); };
            // How many may go in this step: of each layer that has its own amount (or of every layer, if even), and of the others together.
            struct Room { std::vector<size_t> n; std::vector<int> at; bool take(int l) { size_t& x = n[size_t(at[size_t(l)])]; if (!x) return false; x--; return true; } };
            auto room = [&](int which, int percent) { Room r{std::vector<size_t>(LS + 1, 0), std::vector<int>(LS)}; std::vector<int> p(LS + 1, percent); for (int l = 0; l < LS; l++) { const int own = t.layer[l][which]; if (own >= 0) p[l] = std::min(own, 100); r.at[l] = own >= 0 || t.even ? l : LS; }
                for (size_t i = 0; i < N; i++) if (away(int(i)) && !gone[i]) r.n[r.at[i / X]]++; for (int i = 0; i <= LS; i++) r.n[i] = (r.n[i] * size_t(p[i]) + 99) / 100; return r; };
            auto prunes = [&] { Room r = room(0, t.prune); for (int i : order) if (away(i) && !gone[i] && !top(i, t.keep) && kept[i / X] > 2 * C::EXPERTS_USED && r.take(i / X)) { kept[i / X]--; gone[i] = 1; out++; } };
            auto merges = [&] {
                struct Pair { double cost; int from, to; float like; }; std::vector<std::vector<Pair>> found(LS); std::vector<std::vector<float>> rows(LS); std::atomic<int> next{0}; std::vector<std::thread> crew; for (int l = 0; l < LS; l++) rows[l] = tastes(l); const int safe = t.keep;
                auto work = [&] { for (int l; (l = next++) < LS;) { const auto& r = rows[l]; for (int a = 0; a < X; a++) { const int i = l * X + a; if (!away(i) || gone[i] || top(i, safe)) continue; for (int b = 0; b < X; b++) if (!away(l * X + b)) { float s = 0; for (int e = 0; e < E; e++) s += r[size_t(a) * E + e] * r[size_t(b) * E + e]; if (s > 0.01f) found[l].push_back({(double(uses(i).first) + 1) * (1 - s), i, b, s}); } } } };
                for (int i = 0; i < 8; i++) crew.emplace_back(work); for (auto& c : crew) c.join(); std::vector<Pair> all; for (auto& f : found) all.insert(all.end(), f.begin(), f.end()); std::sort(all.begin(), all.end(), [](const Pair& a, const Pair& b) { return a.cost < b.cost; }); Room r = room(1, t.merge);
                for (auto& p : all) { const int l = p.from / X; if (gone[p.from] || kept[l] <= 2 * C::EXPERTS_USED) continue; int* mine = &k[(size_t(l) * X + p.to) * KIN]; int j = 0; while (j < KIN && mine[j] >= 0) j++; if (j == KIN || !r.take(l)) continue; mine[j] = p.from % X; near_[size_t(mine + j - k.data())] = std::log(std::min(p.like, 1.0f)); like += p.like; gone[p.from] = 1; kept[l]--; into++; } };
            if (t.merges() && t.merge_first) merges(); prunes(); if (t.merges() && !t.merge_first) merges();
            if (t.merges()) { if (!kin) { kin = sycl::malloc_device<int>(N * KIN, q); alike = sycl::malloc_device<float>(N * KIN, q); if (!kin || !alike) throw std::runtime_error("no memory to merge with"); } q.memcpy(kin, k.data(), k.size() * 4).wait_and_throw(); q.memcpy(alike, near_.data(), k.size() * 4).wait_and_throw(); }
            std::vector<float> b(N); for (size_t i = 0; i < N; i++) b[i] = gone[i] ? -1e30f : 0.0f; if (!unwanted) { unwanted = sycl::malloc_device<float>(N, q); if (!unwanted) throw std::runtime_error("no memory to prune with"); } q.memcpy(unwanted, b.data(), N * 4).wait_and_throw();
        }
        left_out = std::move(gone); const bool other = t.any() != thinned.any() || t.merges() != thinned.merges(); thinned = t; if (other) { const int rows = bucket; bucket = 0; prepare(rows); }
        if (!thinned.any()) std::fprintf(stderr, "[experiment] all experts are back\n"); else std::fprintf(stderr, "[experiment] of the %zu experts outside VRAM %zu are left out, and similar ones on the card answer for %zu more (%.2f alike)\n", ram, out, into, into ? like / into : 0.0); return int(out + into);
    }
    static constexpr bool BY_KEY = requires { C::HEADS_BY_KEY; };  // Qwen3-Next: the order of the value heads (key_head)
    static constexpr bool WIDE = requires { typename C::WideDown; };  // experts of 2560 x 640 (kernels_wide.hpp)
    static constexpr bool COMPACT = requires { C::STRATA_EXPERTS; }; static constexpr int JOB_N = WIDE || COMPACT ? 16 : 32;  // Strata's Qwen4 (kernels_compact.hpp); entries that share a job
    static constexpr int FFP = HYPER ? (C::FF + 255) / 256 * 256 : C::FF;  // the shared expert's width with its padding
    static constexpr uint64_t SCRATCH = (WIDE ? 112 : HYPER ? 80 : MOE ? 64 : 192) * MiB, REC = (uint64_t(STATE_F) + uint64_t(3 + W) * QKV + uint64_t(2 * W) * QKV + AB) * 4;  // recurrent layer: state, convolution inputs, projections, alpha and beta
    static_assert(WIDE ? VD == 6144 && AD == 6144 && E == 2560 && C::FF == 640 : MOE ? VD == 4096 && AD == 4096 && E == 2048 && C::FF == 512 : TERN ? VD == 6144 && AD == 6144 && E == 5120 && C::FF == 17408 : VD == AD && E % 1024 == 0 && AD % 256 == 0 && C::FF % 256 == 0, "no kernels for these widths");
    // Memory for reading prompts. Most of it holds one value set per token of the batch; the first part of each layer runs in slices of SLICE tokens.
    static constexpr int SLICE = 512, PAD = (WIDE || COMPACT ? 15 : 7) * MOSTX; static constexpr size_t STAGE = (WIDE && C::EXPERTS > 256 ? 80 : 32) * MiB;
    struct Bulk {
        float *GO; ActD TA, TO, TD;  // dense models, and Qwen4
        float* PS = nullptr; streams::Mix* CF = nullptr;  // TWIN: both streams, and how the last half's output joins them
        float *GR, *LO, *XN, *GT, *RB, *KQ; ActD HX, HL, HE;  // Qwen4 only
        float *PX, *Y1, *Y2, *NF, *LG, *WT, *G5, *U5, *QK, *PJ, *Z, *O, *AL, *BE, *QS; ActB A, AS, H, AO, AE; int* IDS; half *HF, *YE; uint32_t *ENT, *QI; Job* JOB; ActM WA, WE, WH; Step<C::ROPE_DIM>* ST; uint8_t* STG;
        size_t layout(uint8_t* base, int B) {
            size_t used = 0; auto take = [&]<class T>(T*& p, size_t n) { p = reinterpret_cast<T*>(base + used); used = (used + n * sizeof(T) + 63) & ~size_t(63); }; auto act = [&](ActB& a, size_t n, int K) { take(a.q, n * K); take(a.s, n * (K / 16)); };
            if constexpr (!MOE) { auto tern = [&](ActD& a, size_t n, int K) { take(a.q, n * K); take(a.d, n * (K / 128)); take(a.s, n * (K / (TERN ? 128 : 16))); };
                const size_t n = size_t(B), s = std::min(B, SLICE); take(PX, (n + 1) * E); PX += base ? E : 0; take(Y1, n * E); take(ST, n); take(NF, s * E); take(QK, s * std::max(QKV, 2 * AD)); take(PJ, s * QKV); take(Z, s * VD); take(O, s * VD); take(GO, s * VD); take(AL, s * C::V_HEADS); take(BE, s * C::V_HEADS);
                take(QI, s * AD / 4); take(QS, s * C::HEADS * 4); take(G5, s * C::FF); take(U5, s * C::FF); if (TWIN) { take(PS, n * 2 * E); take(CF, n); } tern(TA, s, E); tern(TO, s, AD); tern(TD, s, C::FF); return used; }
            if constexpr (HYPER) { auto wide = [&](ActD& a, size_t n, int K) { take(a.q, n * K); take(a.d, n * (K / 128)); take(a.s, n * (K / 16)); }; constexpr int R = q4::R;
                const size_t n = size_t(B), s = std::min(B, SLICE), U = C::EXPERTS_USED; take(PX, n * R); take(Y1, n * E); take(Y2, n * E); take(NF, n * E); take(GR, n * E); take(LO, n * q4::LO); take(LG, n * MOSTX); take(WT, n * U); if constexpr (WIDE) { wide(WA, n, E); wide(WE, n * U + PAD, E); wide(WH, n * U + PAD, C::FF); } else if constexpr (COMPACT) { for (auto [a, m, K] : {std::tuple{&WA, n, E}, {&WE, n * U + PAD, E}, {&WH, n * U + PAD, C::FF}}) { take(a->q, m * K); take(a->d, m * (K / 128)); } } else { act(A, n, E); act(H, n * U + PAD, C::FF); act(AE, n * U + PAD, E); } take(IDS, n * U); take(HF, (n * U + PAD) * C::FF); take(YE, n * U * E); take(ENT, n * U + PAD); take(JOB, n * U / JOB_N + MOSTX + 1); take(ST, n);
                take(XN, (s + q4::GRAM_PAST) * R); take(GT, s * R); wide(HX, s, R); wide(HL, s, q4::LOWP); wide(HE, s * q4::S, 2 * E); wide(TA, s, E); wide(TO, s, AD); wide(TD, s, FFP); take(G5, s * C::FF); take(U5, s * C::FF); take(RB, (s + 3) * q4::RAW); take(KQ, s * q4::IH * q4::ID * 2);
                take(QK, s * std::max(QKV, 2 * AD)); take(PJ, s * QKV); take(Z, s * VD); take(O, s * VD); take(GO, s * VD); take(AL, s * C::V_HEADS); take(BE, s * C::V_HEADS); take(QI, s * AD / 4); take(QS, s * C::HEADS * 4); take(STG, STAGE); return used; }
            const size_t n = size_t(B), s = std::min(B, SLICE), U = C::EXPERTS_USED; take(PX, (n + 1) * E); PX += base ? E : 0; take(Y1, n * E); take(Y2, n * E); take(NF, n * E); take(LG, n * MOSTX); take(WT, n * U); take(G5, n * C::FF); take(U5, n * C::FF); act(A, n, E); act(AS, n, C::FF); act(H, n * U + PAD, C::FF); act(AE, n * U + PAD, E); take(IDS, n * U); take(HF, (n * U + PAD) * C::FF); take(YE, n * U * E); take(ENT, n * U + PAD); take(JOB, n * U / JOB_N + MOSTX + 1); take(ST, n);
            take(QK, s * QKV); take(PJ, s * QKV); take(Z, s * VD); take(O, s * VD); take(AL, s * C::V_HEADS); take(BE, s * C::V_HEADS); act(AO, s, 4096); take(QI, s * AD / 4); take(QS, s * C::HEADS * 4); take(STG, STAGE); return used; }
    };
    static bool recurrent(int l) { return l < C::LAYERS && (l + 1) % C::ATTN_EVERY != 0; }
    static uint64_t row_bytes(KvQ f) { return uint64_t(C::KV_HEADS) * (kv_bytes(f) + 2 * kv_scales(f)); }  // per token, for K or V
    // Qwen4: each attention layer's block keys and its ring of raw ones; then the n-gram ring and the scores and choices of SUB tokens at a time.
    static int sub(int ctx) { return ctx > 262144 ? 16 : 64; }
    static uint64_t keys_bytes(int ctx) { return uint64_t(ctx / 4 + 1) * q4::ID * 2; }
    static std::vector<uint64_t> hyper_parts(int ctx, int blocks) { std::vector<uint64_t> v(attn_layers(blocks), keys_bytes(ctx) + uint64_t(q4::RAW_RING) * q4::RAW * 4); v.push_back(uint64_t(q4::GRAM_RING) * q4::R * 4 + uint64_t(sub(ctx)) * (ctx / 4 + 16) * 4 + (uint64_t(ctx / 128 + 1) * SLICE + 64) * 4); return v; }
    static std::vector<uint64_t> parts_for(int ctx, int resident, const KvPair& f, int blocks, int batch) {  // per layer: recurrent state, or K, V and their scales; scratch last
        std::vector<uint64_t> v; for (int l = 0; l < blocks; l++) if (recurrent(l)) v.push_back(REC); else { for (KvQ h : {f.k, f.v}) v.push_back(uint64_t(resident) * C::KV_HEADS * kv_bytes(h)); v.push_back(uint64_t(resident) * C::KV_HEADS * 2 * (kv_scales(f.k) + kv_scales(f.v))); } if constexpr (HYPER) for (uint64_t n : hyper_parts(ctx, blocks)) v.push_back(n); v.push_back(SCRATCH); if (batch) v.push_back(Bulk().layout(nullptr, batch)); return v; }
    static int attn_layers(int blocks) { int n = 0; for (int l = 0; l < blocks; l++) n += !recurrent(l); return n; }
    // Qwen4's Loop adapter (B4A_LOOP=<file>, B4A_LOOP_PASSES=2 or 3, B4A_LOOP_CODA=universal or compact): layers LC0 .. LC1 - 1 run
    // again on each extra pass, with caches of their own, which are the last runtime parts before the DFlash2 drafter's.
    static constexpr int LC0 = 12, LC1 = 28;
    static std::string loop_file() { const char* s = std::getenv("B4A_LOOP"); return HYPER && s && *s && std::string(s) != "0" && std::string(s) != "none" ? std::string(s) : std::string(); }
    static int loop_passes() { if (loop_file().empty()) return 1; const char* s = std::getenv("B4A_LOOP_PASSES"); return s && *s ? std::atoi(s) : 2; }
    static std::vector<uint64_t> loop_parts(int ctx, int resident, const KvPair& f) { std::vector<uint64_t> v; for (int p = 1; p < loop_passes(); p++) for (int l = LC0; l < LC1; l++) if (recurrent(l)) v.push_back(REC); else {
        for (KvQ h : {f.k, f.v}) v.push_back(uint64_t(resident) * C::KV_HEADS * kv_bytes(h)); v.push_back(uint64_t(resident) * C::KV_HEADS * 2 * (kv_scales(f.k) + kv_scales(f.v))); v.push_back(keys_bytes(ctx) + uint64_t(q4::RAW_RING) * q4::RAW * 4); } return v; }
    static bool is_gguf(const std::string& p) { FILE* f = std::fopen(p.c_str(), "rb"); char m[4] = {}; const bool ok = f && std::fread(m, 1, 4, f) == 4 && !std::memcmp(m, "GGUF", 4); if (f) std::fclose(f); return ok; }  // Qwen4: its MTP layer, not a DFlash2 pack
    // Several conversations at once (B4A_SEATS=2 to 8): each has a seat, which is a cache and recurrent state of its own. One seat is taken at a time (sit), and reading, checkpoints and
    // plain passes work on that one. crew() computes one token for several seats in one pass: the matrices, which are most of the work, take all rows together.
    static constexpr bool CREWS = !HYPER && !WIDE && !COMPACT && !TERN && !TWIN; static constexpr int MOST_SEATS = 8;
    static int seats_asked() { const char* s = std::getenv("B4A_SEATS"); const int n = s ? std::atoi(s) : 1; if constexpr (!CREWS) return 1; return std::clamp(n, 1, MOST_SEATS); }
    static std::vector<uint64_t> seat_parts(int ctx, int resident, const KvPair& f, int blocks) { auto v = parts_for(ctx, resident, f, blocks, 0); v.pop_back(); return v; }  // without the scratch
    static LoadOptions with_parts(LoadOptions o, int ctx, int resident, const KvPair& f, bool share, int batch, Flash* fl) { const int seats = seats_asked(); if (seats > 1) { if (f.rot) throw std::runtime_error("several conversations at once do not work with RotQuant yet"); if (resident < ctx) throw std::runtime_error("no room in VRAM for " + std::to_string(seats) + " conversations of " + std::to_string(ctx) + " tokens: they do not fit together"); o.mtp.clear(); share = false; } if (WIDE && swaps_most() > 0) o.homes = 25 * GiB; if (TRADES && swaps_most() > 0) o.trade = true; if (!o.mtp.empty()) o.mtp_experts = MTPX; if (fl) { o.draft = o.mtp; o.mtp.clear(); } const int blocks = C::LAYERS + !o.mtp.empty(); o.runtime_parts = parts_for(ctx, resident, f, blocks, batch); if constexpr (HYPER) if (!loop_file().empty()) { const char* cs = std::getenv("B4A_LOOP_CODA"); const uint64_t nb = uint64_t(std::max(batch, W)); o.reserve += q4loop::Adapter::vram(loop_file(), cs && *cs ? cs : "universal", loop_passes(), E, q4::S, std::max(SLICE, W)) + nb * (2 * q4::R + 1) * 4 + 16 * MiB; } for (uint64_t n : loop_parts(ctx, resident, f)) o.runtime_parts.push_back(n); if (fl) for (uint64_t n : fl->parts(batch)) o.runtime_parts.push_back(n);
        if (seats > 1) { const auto one = seat_parts(ctx, resident, f, blocks); for (int s = 1; s < seats; s++) o.runtime_parts.insert(o.runtime_parts.begin(), one.begin(), one.end()); }  // the other seats come first
        for (int l = 0, part = 0; l < blocks; l++) if (recurrent(l)) part++; else { for (KvQ h : {f.k, f.v}) { const uint64_t w = uint64_t(C::KV_HEADS) * kv_bytes(h); if (share) o.rooms.push_back({part, resident * w, w}); part++; } part++; }
        o.extra_ram = uint64_t(ctx - resident) * (row_bytes(f.k) + row_bytes(f.v)) * (attn_layers(blocks) + (loop_passes() - 1) * (attn_layers(LC1) - attn_layers(LC0))); return o; }
    using Graph = ex::command_graph<ex::graph_state::executable>; using Win = Window<C::ROPE_DIM>;
    enum Kind { Body, Head, MtpMain, MtpChain, MtpHead, KINDS };  // MtpMain reads the model's hidden states, MtpChain the layer's own

    sycl::queue q; std::unique_ptr<Flash> fl; std::vector<int> taps;  // a DFlash2 drafter, and the layers whose input it reads
    float* ROOM = nullptr; size_t ROOM_N = 0;  // for attention over a long cache while writing: the memory of `b`, which is only in use while a prompt is read. B4A_TEAM=0: do without
    // RotQuant (rotquant.hpp): the cache holds only the newest tokens, `cells` rows of which row 0 is token `base`; all before it are packed. How many are packed when a conversation is
    // put aside or saved depends on its length alone (packed_at), so that such a copy has a known size.
    static constexpr bool ROTS = !TWIN && C::LAYERS <= 64 && C::HEAD_DIM == rot::D && ((C::EXPERTS > 0 && C::KV_HEADS == 2 && (C::HEADS == 16 || (HYPER && C::HEADS == 24))) || (C::EXPERTS == 0 && C::KV_HEADS == 4 && C::HEADS == 24)); static constexpr int NEWEST = 1024, PACK = HYPER ? 128 : rot::BLOCK;  // PACK: tokens are packed in multiples of this. Sparse attention has 128 to a word of its choices
     // not yet: Loop4 (68 layers), whose loops keep caches of their own
    using Rot = rot::Cache<ROTS ? C::KV_HEADS : 2, ROTS ? C::HEADS : 16>;
    std::unique_ptr<Rot> rq; int base = 0; bool far_on = false; std::vector<int> rq_of; std::vector<KvHalf> rq_k, rq_v;
    static std::unique_ptr<Rot> make_rot(sycl::queue& q, const KvPair& kv, int ctx) {
        if (!kv.rot) return nullptr; if constexpr (ROTS) { if (!loop_file().empty()) throw std::runtime_error("RotQuant does not work together with a loop adapter"); const char* p = std::getenv("B4A_ROT_TABLE"); if (!p || !*p) throw std::runtime_error("RotQuant needs a table of this model (B4A_ROT_TABLE)"); auto t = rot::Table::open(p); int n = 0; for (int l = 0; l < C::LAYERS; l++) n += !recurrent(l); for (auto& x : t) { n -= x.layers; if (x.rot != C::ROPE_DIM || x.heads != C::KV_HEADS) n = -1; } if (n) throw std::runtime_error("this RotQuant table is for another model"); return std::make_unique<Rot>(q, t, kv.rot, ctx, W); }
        else throw std::runtime_error("this model cannot use RotQuant yet"); }
    static int cells_for(const KvPair& kv, int ctx, int batch) { static const int asked = [] { const char* p = std::getenv("B4A_ROT_WINDOW"); return p ? std::atoi(p) : 4096; }(); return kv.rot ? std::min(ctx, (std::max(asked, batch + 2 * NEWEST) + 15) / 16 * 16) : ctx; }  // B4A_ROT_WINDOW: tokens in int8 before the oldest are packed
    int packed_at(int p) const { return rq ? std::max(0, (p - NEWEST) / PACK * PACK) : 0; }
    void rooms(int end) { m.make_room(rq ? cells : end); }
    void set_far(bool on) { if (on == far_on) return; far_on = on; again(); }  // the recorded passes are others with packed tokens and without
    template <class Fn> void rq_rows(Fn&& f) { for (int l = 0; l < m.blocks; l++) if (!recurrent(l)) for (KvHalf* h : {&kcs[l], &vcs[l]}) { f(reinterpret_cast<uint8_t*>(h->d[0]), size_t(C::KV_HEADS) * kv_bytes(h->fmt)); f(reinterpret_cast<uint8_t*>(h->s[0]), size_t(C::KV_HEADS) * kv_scales(h->fmt) * 2); } }
    void rebase(int to) {  // packs the tokens before `to`, or unpacks those from `to` on
        if (!rq || to == base) return; q.wait_and_throw();
        if (to < base && pos < base) { base = std::max(to, (pos + PACK - 1) / PACK * PACK); if (to == base) { rq->use(to); set_far(base > 0); return; } }  // packed tokens after `pos` were taken back: unpacking them too could need more rows than there are
        const int by = std::abs(to - base), have = std::max(0, pos - base);
        if (to > base) { rq->encode(rq_k, rq_v, 0, by); rq_rows([&](uint8_t* p, size_t w) { for (int r = by; r < have; r += by) q.memcpy(p + (r - by) * w, p + r * w, std::min(by, have - r) * w); }); }  // by steps, so that no copy overlaps itself
        else { if (have + by > cells) throw std::logic_error("RotQuant: no room to unpack"); rq_rows([&](uint8_t* p, size_t w) { for (int r = have; r > 0; r -= by) { const int k = std::min(by, r); q.memcpy(p + (r - k + by) * w, p + (r - k) * w, k * w); } q.memset(p, 0, by * w); }); rq->decode(rq_k, rq_v, to, by, 0); rq->use(to); }  // a drafting layer's rows are not in the code: they stay blank
        q.wait_and_throw(); base = to; set_far(base > 0); if constexpr (HYPER) if (base + cells > span) { span = std::min((base + cells + 16383) / 16384 * 16384, (ctx + cells + 3) / 4 * 4); again(); }
    }
    int span = 0;  // Qwen4: how many tokens the recorded passes score the blocks of, where older ones are packed
    void again() { const int r = bucket; bucket = 0; if (r) prepare(r); }
    void ready(int end) { if (rq && end - base > cells) rebase(packed_at(pos)); prepare(end - base); }
    int ctx, cells, resident; Model m; int pos = 0, rope_pos = 0, bucket = 0; double rope_scale = 1, rope_mix[C::ROPE_DIM / 2], rope_gain = 1; std::vector<int> part_of; std::string kv_text; std::vector<KvHalf> kcs, vcs; int8_t* QI; b4a::wide::Mid MID{}; b4a::wide::Few FEW{}; ActM CX{}, CH{};  /* Compact: the experts' input, and what is between their matrices */ std::unique_ptr<Graph> graphs[KINDS][W + 1]; double record_s = 0;
    int accepted = 0, flip = 0, slot = 0, last_next = 0;                  // what the next pass must know about the last one
    struct { int n = 0, pos = 0, rope = 0, t[W] = {}; } prev;            // the last pass's real tokens: the MTP layer has not seen them yet
    Win *WIN, *MWIN, *host_win, *host_mwin; float *host_x, *host_mx, *host_logits; int* host_next; uint64_t rounds[W] = {}; double draft_s = 0, check_s = 0;
    Bulk b{}; int batch = 0; float* host_px = nullptr; Step<C::ROPE_DIM>* host_st = nullptr; int* host_ids = nullptr; uint32_t* host_ent = nullptr; Job* host_job = nullptr; uint64_t bulk_n = 0; double bulk_s = 0;
    const bool prof = std::getenv("B4A_PROF") != nullptr, bf16 = std::getenv("B4A_BF16") != nullptr; std::map<std::string, double> laps; double lap_at = 0;
    uint8_t* scratch; uint64_t used = 0;
    float *X, *MX, *EMB, *Y1, *Y2, *NF, *QK, *Z, *AL, *BE, *O, *QS, *QG, *KI, *VI, *PM, *PS, *PV, *LG, *WT, *G5, *U5, *LOGIT, *TMP; int *IDS, *NEXT; uint32_t* USES; ActK A, AO, H, AS; ActD TA{}, TO{}, TD{}; float *GO = nullptr, *SG[3] = {}, *FS[2] = {}; half* HR = nullptr; float* S2 = nullptr; streams::Mix* CF = nullptr; uint16_t* pairs; std::map<uint32_t, uint32_t*> grids;

    std::unique_ptr<std::conditional_t<HYPER, Ngram<C>, int>> grams; int past[2] = {-1, -1}; double gram_s = 0; uint64_t gram_n = 0; void look_up(const int* t, int n, float* out) { const double s = Model::secs(); grams->look_up(t, n, past, out); gram_s += Model::secs() - s; gram_n += n; }  // Qwen4: the n-gram table, and the last two tokens of the context
    std::vector<half*> keys; std::vector<q4::RawRows> raws; q4::GramRows gram_ring{}; float *SC = nullptr, *XN, *GT, *LO, *GR, *RK, *KQ, *host_gram = nullptr, *host_pg = nullptr; uint32_t* BITS = nullptr; int *PICK, *PICKS; ActD HX{}, HL{}, HE{}; float* MH = nullptr;
    template <class T> T* take(size_t n) { uint64_t at = used; used = (used + n * sizeof(T) + 63) & ~uint64_t(63); if (used > SCRATCH) throw std::logic_error("scratch is too small"); return reinterpret_cast<T*>(scratch + at); }
    ActK act(int K) { K *= W; return {take<uint32_t>(K / 4), take<float>(K / 32), take<uint32_t>(K / 32)}; }
    ActD act_t(int K) { K *= W; return {take<int8_t>(K), take<float>(K / 128), take<std::remove_pointer_t<decltype(ActD::s)>>(K / (TERN ? 128 : 16))}; }
    template <int K> const float* sign() const { return SG[K == E ? 0 : K == AD ? 1 : 2]; }
    // A token's input vector. Ternary models store their table transformed.
    const float* given = nullptr; const int* where = nullptr; int then = 0; uint8_t axis[C::ROPE_DIM / 2] = {};  // set while feed() runs: image rows and their positions
    void embed(int id, float* out) const { if (id < 0) { std::memcpy(out, given + size_t(-1 - id) * E, size_t(E) * 4); return; } embed_row(m.dense.at("token_embd.weight"), id, out); if constexpr (TERN) { hadamard1024(out, E); const float* s = m.signs.at(E).data(); for (int i = 0; i < E; i++) out[i] *= s[i]; } }
    static int in_file(int l) { if constexpr (TWIN) if (l >= C::TWICE && l < C::TWICE + C::TWICE_N) l -= C::TWICE_N; return l; }
    std::string blk_(int l, const char* n) const { return "blk." + std::to_string(in_file(l)) + "." + n; }
    const float* f32(const std::string& n) const { auto& d = m.dense.at(n); if (d.type != 0) throw std::runtime_error(n + ": expected F32"); return reinterpret_cast<const float*>(d.ptr); }
    float* state(int l) const { return reinterpret_cast<float*>(m.runtime_ptrs[part_of[l]]); }
    float* hist(int l) const { return state(l) + STATE_F; }
    float* proj(int l) const { return hist(l) + (3 + W) * QKV; }
    float* alpha_beta(int l) const { return proj(l) + 2 * W * QKV; }

    // The rotation for one position, in double precision: float angles near position 1,000,000 are off by up to 0.03 radians.
    // Beyond the trained context, YaRN slows the low frequencies and leaves the high ones alone (as llama.cpp does).
    void set_rope(double scale) {
        auto sec = m.file.int_arrays.find(m.file.strs.at("general.architecture") + ".rope.dimension_sections"); if (sec != m.file.int_arrays.end()) { int sum = 0; for (auto x : sec->second) sum += int(x); for (int i = 0; i < C::ROPE_DIM / 2; i++) { const int k = i % sum; axis[i] = uint8_t(k < 3 * sec->second.at(k % 3) ? k % 3 : 0); } }
        const std::string arch = m.file.strs.at("general.architecture"); int64_t trained = m.file.arch_int("context_length", 262144); rope_scale = scale;
        if (auto y = m.file.strs.find(arch + ".rope.scaling.type"); y != m.file.strs.end() && y->second == "yarn") if (auto f = m.file.floats.find(arch + ".rope.scaling.factor"); f != m.file.floats.end()) { scale *= f->second; trained = m.file.arch_int("rope.scaling.original_context_length", trained); }  // a model that was trained with YaRN
        const int n = C::ROPE_DIM; const double orig = double(trained), lb = std::log(double(C::ROPE_BASE)), pi = 3.14159265358979323846;
        auto dim = [&](double turns) { return n * std::log(orig / (turns * 2 * pi)) / (2 * lb); }; const double lo = std::max(0.0, std::floor(dim(32))), hi = std::min(n - 1.0, std::ceil(dim(1)));
        for (int i = 0; i < n / 2; i++) { const double f = std::exp(-2.0 * i / n * lb), mix = 1 - std::clamp((i - lo) / std::max(0.001, hi - lo), 0.0, 1.0); rope_mix[i] = scale > 1 ? f / scale * (1 - mix) + f * mix : f; }
        rope_gain = scale > 1 ? 1 + 0.1 * std::log(scale) : 1;
    }
    // Text counts up the same on all three axes. An image's rows share one time, and differ in row and column; each frequency follows one axis.
    void fill_step(Step<C::ROPE_DIM>& s, int pos, const int* at) const { for (int i = 0; i < C::ROPE_DIM / 2; i++) { const double a = double(at[axis[i]]) * rope_mix[i]; s.c[i] = float(std::cos(a) * rope_gain); s.s[i] = float(std::sin(a) * rope_gain); } s.pos = pos; s.first = base; }
    void fill_step(Step<C::ROPE_DIM>& s, int pos, int rope_pos) const { for (int i = 0; i < C::ROPE_DIM / 2; i++) { const double a = double(rope_pos) * rope_mix[i]; s.c[i] = float(std::cos(a) * rope_gain); s.s[i] = float(std::sin(a) * rope_gain); } s.pos = pos; s.first = base; }

    template <int T> void dense(const std::string& n, ActK x, float* y) {
        auto& d = m.dense.at(n); const bool ok = pick(typename C::Dense{}, [&](auto k) { using D = decltype(k); return ggml_type(D::F) == d.type && uint64_t(D::K) == d.dims[0] && uint64_t(D::N) == d.dims[1]; },
            [&](auto k) { using D = decltype(k); constexpr int S = best_split<D::F, D::K, D::N>(); if constexpr (T == 1) dense_mv<D::F, D::K, S>(q, d.ptr, D::N, x, y, pairs); else dense_mv_n<D::F, D::K, S, T>(q, d.ptr, D::N, x, y, pairs); });
        if (!ok) throw std::runtime_error(n + ": this module was not built with a kernel for it");
    }
    template <int T> void experts(int l) {
        auto& L = m.moe[l]; auto* P = (gaps ? GAPS : m.expert_table) + size_t(l) * C::EXPERTS; auto is = [](uint32_t t) { return [t](auto f) { return ggml_type(decltype(f)::F) == t; }; };
        if constexpr (WIDE && T > 1) { constexpr int U = C::EXPERTS_USED; b4a::wide::plan<U>(q, T, IDS, FEW.who, FEW.slot);
            const bool a = pick(typename C::WideGateUp{}, [&](auto f) { return uint32_t(MTr<decltype(f)::F>::type) == L.gu_type; }, [&](auto f) { b4a::wide::gate_up_few<decltype(f)::F, E, C::FF, U>(q, T, P, FEW.who, L.up_off, TA, FEW.hf, grids.at(L.gu_type)); });
            b4a::wide::quant_batch<C::FF>(q, FEW.hf, 0, T * U * 8, FEW.hq);
            const bool b = pick(typename C::WideDown{}, [&](auto f) { return uint32_t(decltype(f)::D) == L.dn_type; }, [&](auto f) { b4a::wide::down_few<decltype(f)::D, E, C::FF, U>(q, T, P, FEW.who, FEW.slot, WT, L.dn_off, FEW.hq, FEW.ye, pairs); });
            if (!a || !b) throw std::runtime_error("layer " + std::to_string(l) + ": this module was not built with its expert kernels"); b4a::wide::sum_batch<E, U>(q, FEW.ye, T, Y1); return; }
        else if constexpr (WIDE) { const bool a = pick(typename C::WideGateUp{}, [&](auto f) { return uint32_t(MTr<decltype(f)::F>::type) == L.gu_type; }, [&](auto f) { b4a::wide::gate_up<decltype(f)::F, E, C::FF, C::EXPERTS_USED>(q, P, IDS, L.up_off, TA, MID, grids.at(L.gu_type)); });
            const bool b = pick(typename C::WideDown{}, [&](auto f) { return uint32_t(decltype(f)::D) == L.dn_type; }, [&](auto f) { b4a::wide::down<decltype(f)::D, E, C::FF, C::EXPERTS_USED>(q, P, IDS, WT, L.dn_off, MID, Y1, pairs); });
            if (!a || !b) throw std::runtime_error("layer " + std::to_string(l) + ": this module was not built with its expert kernels"); return; } else {
        if constexpr (COMPACT) if (l < C::LAYERS) { compact::input(q, T, NF, CX); compact::gate_up<T>(q, P, IDS, CX, CH, grids.at(1007)); compact::down<T>(q, P, IDS, WT, CH, Y1, grids.at(1007)); return; }
        const bool iq = L.kind == ExpertLayer::IQ; bool a, b; if constexpr (FOLDS) if (L.folded) fold<E>(q, NF, 0, T, FS[0], A);
        if (iq) { a = pick(typename C::GateUpIQ{}, is(L.gu_type), [&](auto f) { constexpr Fmt F = decltype(f)::F; static_assert(C::EXPERTS_USED == 8, "these expert kernels are written for 8 experts per token"); moe_gate_up<F, false, T, F == Fmt::PTQ1_S>(q, P, IDS, {A.q, A.d}, {H.q, H.d}, grids.at(L.gu_type), HR); if constexpr (F == Fmt::PTQ1_S) fold<C::FF>(q, HR, 0, T * C::EXPERTS_USED, FS[1], H); });
                  b = pick(typename C::DownIQ{}, is(L.dn_type), [&](auto f) { moe_down<decltype(f)::F, false, 2, T>(q, P, IDS, WT, L.dn_off, {H.q, H.d}, Y1, grids.at(L.dn_type)); }); }
        else { a = pick(typename C::GateUpK{}, is(L.gu_type), [&](auto f) { moe_gate_up_k<decltype(f)::F, T, C::EXPERTS_USED>(q, P, IDS, A, H, pairs); });
               b = pick(typename C::DownK{}, is(L.dn_type), [&](auto f) { moe_down_k<decltype(f)::F, 2, T, C::EXPERTS_USED>(q, P, IDS, WT, L.dn_off, H, Y1, pairs); }); }
        if (!a || !b) throw std::runtime_error("layer " + std::to_string(l) + ": this module was not built with its expert kernels"); }
    }

    // ---- The same for a dense model. A ternary matrix wants its input sign-flipped and Hadamard-transformed, which happens where that input is made.
    template <class Fn> void tern_at(const std::string& n, Fn&& f) {
        auto& d = m.dense.at(n); if (!d.ternary || !pick(typename C::Ternary{}, [&](auto k) { return uint64_t(decltype(k)::K) == d.dims[0] && uint64_t(decltype(k)::N) == d.dims[1]; }, [&](auto k) { f(k, d.ptr); })) throw std::runtime_error(n + ": this module was not built with a kernel for it");
    }
    template <class Fn> void mixed_at(const std::string& n, Fn&& f) {
        auto& d = m.dense.at(n); const void* tab = grids.count(d.type) ? static_cast<const void*>(grids.at(d.type)) : nullptr;
        if (!d.mixed || !pick(typename C::Mixed{}, [&](auto k) { return uint32_t(MTr<decltype(k)::F>::type) == d.type; }, [&](auto k) { f(k, d.ptr, int(d.dims[0]), int(d.dims[1]), tab); })) throw std::runtime_error(n + ": this module was not built with a kernel for it");
    }
    template <int T> void mat(const std::string& n, ActD x, float* y) { if constexpr (!TERN) mixed_at(n, [&](auto k, const uint8_t* w, int K, int N, const void* tab) { mixed_mv<decltype(k)::F, T>(q, w, N, K, mixed_split(K, N), x, y, tab); }); else tern_at(n, [&](auto k, const uint8_t* w) { using D = decltype(k); tern_mv<D::K, tern_split<D::K, D::N, T>(), T>(q, w, D::N, x, y); }); }
    // Several matrices that read the same input: one launch when they share a format and a width (B4A_FUSE=0 turns this off), otherwise one each.
    template <int T, size_t NP> void mats(const std::array<std::string, NP>& names, ActD x, const std::array<float*, NP>& ys) {
        static const bool fuse = [] { const char* s = std::getenv("B4A_FUSE"); return !s || std::atoi(s) != 0; }();
        if constexpr (!TERN) if (fuse) { const auto& d0 = m.dense.at(names[0]); bool same = d0.mixed; for (auto& n : names) { const auto& d = m.dense.at(n); same = same && d.mixed && d.type == d0.type && d.dims[0] == d0.dims[0]; }
            if (same) { std::array<MvPart, NP> parts; int N = 0; for (size_t i = 0; i < NP; i++) { const auto& d = m.dense.at(names[i]); parts[i] = {d.ptr, int(d.dims[1]), ys[i]}; N += int(d.dims[1]); }
                mixed_at(names[0], [&](auto k, const uint8_t*, int K, int, const void* tab) { mixed_mvs<decltype(k)::F, T, int(NP)>(q, parts, K, mixed_split(K, N), x, tab); }); return; } }
        for (size_t i = 0; i < NP; i++) mat<T>(names[i], x, ys[i]);
    }
    void mat_b(const std::string& n, ActD x, int T, float* y) { if constexpr (!TERN) mixed_at(n, [&](auto k, const uint8_t* w, int K, int N, const void* tab) { mixed_batch<decltype(k)::F>(q, w, N, K, x, T, y, tab); }); else tern_at(n, [&](auto k, const uint8_t* w) { using D = decltype(k); if constexpr (D::N < C::VOCAB) tern_batch<D::K>(q, w, D::N, x, T, y); else throw std::logic_error("no prompt kernel for the output matrix"); }); }
    template <int K, class Load> static void input(sycl::queue& q, int n, const float* sign, ActD o, Load load) { if constexpr (TERN) tern_input<K>(q, n, sign, o, load); else mixed_input<K>(q, n, o, load); }
    static void norm(sycl::queue& q, int n, float* x, const float* y, const float* w, const float* sign, float eps, ActD o, float* nf) { if constexpr (TERN) tern_norm<E>(q, n, x, y, w, sign, eps, o, nf); else mixed_norm<E>(q, n, x, y, w, eps, o, nf); }
    static void swiglu(sycl::queue& q, int n, const float* g, const float* u, const float* sign, ActD o) { input<C::FF>(q, n, sign, o, [=](const sycl::sub_group& sg, size_t i) { return silu(blk1(sg, g + i)) * blk1(sg, u + i); }); }
    static void plain(sycl::queue& q, int n, const float* x, const float* sign, ActD o) { input<AD>(q, n, sign, o, [=](const sycl::sub_group& sg, size_t i) { return blk1(sg, x + i); }); }
    template <class Fn> void with_kv(int l, Fn&& run) { [&]<size_t... I>(std::index_sequence<I...>) { (void)((kKvPairs[I].k == kcs[l].fmt && kKvPairs[I].v == vcs[l].fmt && (run.template operator()<kKvPairs[I].k, kKvPairs[I].v>(), true)) || ...); }(std::make_index_sequence<std::size(kKvPairs)>{}); }
    void tap(int l, const float* x, int n, int t0) { if (fl) for (size_t k = 0; k < taps.size(); k++) if (taps[k] == l) fl->tap(int(k), x, n, t0); }
    // Layers that work on two streams. They start as copies of the one stream and end as their mean; so does each round of the repeated layers.
    static bool twin(int l) { if constexpr (TWIN) return l >= C::TWICE - C::TWICE_N && l < C::TWICE + C::TWICE_N; else return false; }
    static bool twin_start(int l) { if constexpr (TWIN) return l == C::TWICE - C::TWICE_N || l == C::TWICE; else return false; }
    // The input of half a layer: adds what the last half made (y, if not null), normalizes, and shows the drafter the layer's input.
    void enter(int l, bool ffn, int n, int t0, float* x, const float* y, float* s, streams::Mix* c, ActD o, float* nf, float* tmp) {
        const float* w = f32(blk_(l, ffn ? "post_attention_norm.weight" : "attn_norm.weight"));
        if constexpr (TWIN) {
            const bool start = !ffn && twin_start(l); if (!ffn && twin(l - 1) && (start || !twin(l))) { streams::mean<E>(q, n, s, y, c, x); y = nullptr; }
            if (twin(l)) { const char *rw = ffn ? "mhc_ffn.weight" : "mhc_attn.weight", *rb = ffn ? "mhc_ffn.bias" : "mhc_attn.bias"; streams::route<E>(q, n, start ? x : nullptr, y, s, c, f32(blk_(l, rw)), f32(blk_(l, rb)), w, C::EPS, o, nf);
                if (!ffn && tapped(l)) { streams::mean<E>(q, n, s, nullptr, c, tmp); tap(l, tmp, n, t0); } return; } }
        norm(q, n, x, y, w, sign<E>(), C::EPS, o, nf); if (!ffn) tap(l, x, n, t0);
    }
    void flush() { if (fl && prev.n) { fl->inject(prev.n, prev.pos, prev.rope); prev.n = 0; } }  // shows the DFlash2 drafter the last pass's real tokens
    // Dense models only: layers whose feed-forward half comes from RAM (spill.hpp).
    static constexpr bool SPILLS = !MOE && !HYPER; Spill<E, C::FF> spill; std::vector<std::unique_ptr<Graph>> split[W + 1]; Age split_age[W + 1], far_age[W + 1], cut_age[W + 1];  // see recordings.hpp
    void start_spill() { if constexpr (SPILLS) { spill.v.clear(); for (int l = 0; l < C::LAYERS; l++) for (auto& a : m.away) if (a.layer == in_file(l)) { spill.v.push_back(a); spill.v.back().layer = l; }  /* a layer that runs twice is copied twice */ spill.slot = m.away_slot; spill.places = m.away_places; spill.aim = [this](int j, uint8_t* at) { m.aim_away(in_file(spill.v[j].layer), at); }; spill.begin(q); } }
    void run_split(int T) {
        if constexpr (SPILLS) { auto& g = split[T]; if (split_age[T].over() && !g.empty()) { q.wait_and_throw(); g.clear(); renewed++; } if (g.empty()) split_age[T].fresh(); split_age[T].ran(); if (g.empty()) { const double t = Model::secs(); q.wait_and_throw(); int parts, runs; shape(bucket, parts, runs); std::vector<std::unique_ptr<Graph>> made; int from = 0;
                auto part = [&]<int N> { auto whole = [&](int to) { for (; from < to; from++) { front_t<N>(from, X, from == 0, WIN, parts, runs); half_t<N>(from); } };
                    for (auto& a : spill.v) { made.push_back(record([&] { whole(a.layer); front_t<N>(a.layer, X, a.layer == 0, WIN, parts, runs); })); spill.aim_for(N, int(&a - &spill.v[0])); made.push_back(record([&] { half_t<N>(a.layer); })); from = a.layer + 1; }
                    made.push_back(record([&] { whole(C::LAYERS); norm(q, N, X, Y1, f32("output_norm.weight"), sign<E>(), C::EPS, TA, nullptr); })); };
                T == 1 ? part.template operator()<1>() : T == 2 ? part.template operator()<2>() : T == 4 ? part.template operator()<4>() : part.template operator()<8>(); g = std::move(made); record_s += Model::secs() - t; }
            spill.pass(T, TA, Y1, [&](int j) { ex::execute_graph(q, *g[2 * j]); }, [&](int j, const sycl::event& e) { return q.ext_oneapi_graph(*g[2 * j + 1], e); }); }
    }
    // Cached rows in system RAM are attended to by the CPU, where they lie, while the card attends to its own (cpu_attn.hpp). A prototype: B4A_CPU_ATTENTION=1 turns it on.
    // B4A_CPU_REUSE=N: the rows that count are picked at every Nth pass and used again in between, with all newer ones (1, the default: at every pass, which is exact).
    // For passes that write, once the rows in VRAM are full; prompts are read as before. The recording of a pass is cut twice in each such layer: when the queries are there, and before the sum.
    template <KvQ K, KvQ V> static constexpr bool AWAY = !HYPER && K == V && (K == KvQ::Int8 || K == KvQ::TQ4);
    struct Far { std::function<void(int, int)> cut; Step<C::ROPE_DIM>* near_ = nullptr; float scale = 1; int8_t* q = nullptr; float *s = nullptr, *top = nullptr, *sum = nullptr, *val = nullptr; volatile int* here = nullptr; int* there = nullptr; int at = 0, real = 0; struct Piece { std::unique_ptr<Graph> graph; int layer, what; }; std::vector<Piece> pieces[W + 1]; std::unique_ptr<cpu::Pool> pool; double waited = 0, worked = 0; int passes = 0; std::vector<cpu::Picks> picks; int last = 0, wrote = 0, age = 0, used = 0; } away;  // age: passes since the rows were picked, 0: pick now
    bool on_far() { static const bool on = [] { const char* s = std::getenv("B4A_CPU_ATTENTION"); return s && *s == '1' && cpu::isa() == cpu::Isa::Vnni; }(); if (HYPER || !on || resident >= cells || resident % 16 || away.at < resident || loop) return false; for (size_t l = 0; l < kcs.size(); l++) if (!recurrent(int(l)) && !(kcs[l].fmt == vcs[l].fmt && (kcs[l].fmt == KvQ::Int8 || kcs[l].fmt == KvQ::TQ4))) return false; return true; }
    void run_far(int T) {
        if constexpr (!HYPER) { constexpr int H = C::HEADS, D = C::HEAD_DIM, R = H / C::KV_HEADS; if (!away.pool) { const char* n = std::getenv("B4A_CPU_THREADS"); away.pool = std::make_unique<cpu::Pool>(n ? std::clamp(std::atoi(n), 1, 32) : 6); away.q = m.template pin<int8_t>(size_t(W) * AD); away.s = m.template pin<float>(size_t(W) * H * 4); away.top = m.template pin<float>(size_t(W) * H); away.sum = m.template pin<float>(size_t(W) * H); away.val = m.template pin<float>(size_t(W) * AD); away.here = m.template pin<int>(16);
                away.near_ = sycl::malloc_device<Step<C::ROPE_DIM>>(W, q); away.there = sycl::malloc_device<int>(16, q); std::vector<Step<C::ROPE_DIM>> s(W); for (auto& x : s) x.pos = resident - 1; q.memcpy(away.near_, s.data(), W * sizeof(s[0])); q.fill(away.there, 1, 16).wait_and_throw(); }
            auto& P = away.pieces[T]; if (far_age[T].over() && !P.empty()) { q.wait_and_throw(); P.clear(); renewed++; } if (P.empty()) far_age[T].fresh(); far_age[T].ran(); if (P.empty()) { const double t = Model::secs(); q.wait_and_throw(); int parts, runs; shape(bucket, parts, runs); std::unique_ptr<ex::command_graph<ex::graph_state::modifiable>> g; auto begin = [&] { g = std::make_unique<ex::command_graph<ex::graph_state::modifiable>>(q.get_context(), q.get_device()); g->begin_recording(q); }; auto end = [&](int l, int what) { g->end_recording(q); P.push_back({std::make_unique<Graph>(g->finalize()), l, what}); g.reset(); };
                away.cut = [&](int l, int what) { if (what == 0) { q.memcpy(away.q, QI, size_t(T) * AD); q.memcpy(away.s, QS, size_t(T) * H * 16); q.memcpy(const_cast<int*>(away.here), away.there, 4); } end(l, what); begin(); }; begin();
                try { kernels(Body, T, parts, runs); } catch (...) { if (g) g->end_recording(q); away.cut = nullptr; P.clear(); throw; } end(-1, 2); away.cut = nullptr; record_s += Model::secs() - t; if (P.size() < 2) { P.clear(); throw std::runtime_error("B4A_CPU_ATTENTION: this model's layers do not hand their attention to the CPU"); } }
            away.pool->awake(true); struct Rest { cpu::Pool& p; ~Rest() { p.awake(false); } } rest{*away.pool}; const int C_ = (R * T + 7) / 8 * 8, KV_ = C::KV_HEADS; std::vector<int8_t> qv(size_t(KV_) * C_ * D); std::vector<float> qs(size_t(KV_) * C_ * 4), top(size_t(KV_) * C_), sum(top.size()), val(size_t(KV_) * C_ * D); std::vector<int> until(C_, -1); for (int c = 0; c < R * T; c++) until[c] = away.at + std::min(c / R, away.real - 1) - resident; away.passes++;
            static const int every = [] { const char* s = std::getenv("B4A_CPU_REUSE"); return s ? std::clamp(std::atoi(s), 1, 64) : 1; }(); away.picks.resize(C::LAYERS); const bool again = every > 1 && away.age > 0 && away.at > away.last && away.at <= away.last + away.wrote; const int age = again ? away.age : 0; away.age = 0; away.used += again;  // only if this pass goes on where the last one ended
            sycl::event ready; static const bool check = std::getenv("B4A_FAR_CHECK") != nullptr;
            for (auto& p : P) { if (p.what == 0) { *away.here = 0; ready = q.ext_oneapi_graph(*p.graph); q.ext_oneapi_prod(); continue; } ex::execute_graph(q, *p.graph); q.ext_oneapi_prod(); if (p.what != 1) continue;
                // Only the event says that the queries and this pass's own rows have arrived. A flag written after them (away.here) can be seen before them: B4A_FAR_CHECK counts how often.
                const double a = Model::secs(); if (check) { while (!*away.here && Model::secs() < a + 0.5) _mm_pause(); std::vector<int8_t> early(away.q, away.q + size_t(T) * AD); ready.wait(); looked++; stale += std::memcmp(early.data(), away.q, early.size()) != 0; }
                while (ready.get_info<sycl::info::event::command_execution_status>() != sycl::info::event_command_status::complete) { _mm_pause(); if (Model::secs() > a + 0.5) { q.wait_and_throw(); break; } } std::atomic_thread_fence(std::memory_order_acquire); const double b = Model::secs(); away.waited += b - a;
                const auto &k = kcs[p.layer], &v = vcs[p.layer]; const int G = kv_scales(k.fmt); for (int h = 0; h < KV_; h++) for (int c = 0; c < R * T; c++) { const size_t from = size_t(c / R) * H + h * R + c % R; if (kv_rotated(k.fmt)) for (int i = 0; i < D; i++) qv[size_t(h * C_ + c) * D + i] = away.q[from * D + query_at(i)]; else std::memcpy(&qv[size_t(h * C_ + c) * D], away.q + from * D, D); for (int i = 0; i < G; i++) qs[size_t(h * C_ + c) * G + i] = away.s[from * 4 + i] * (1.0f / 16.0f); }
                const cpu::Rows rows{reinterpret_cast<const uint8_t*>(k.d[1]), reinterpret_cast<const uint8_t*>(v.d[1]), reinterpret_cast<const uint16_t*>(k.s[1]), reinterpret_cast<const uint16_t*>(v.s[1]), until[R * T - 1] + 1};
                auto go = [&](auto tq) { static thread_local std::unique_ptr<cpu::Attention<C::KV_HEADS, decltype(tq)::value>> made[W + 1]; auto& x = made[T]; if (!x) x = std::make_unique<cpu::Attention<C::KV_HEADS, decltype(tq)::value>>(C_); x->counted = 0; x->run(*away.pool, rows, qv.data(), qs.data(), until.data(), top.data(), sum.data(), val.data(), every > 1 ? &away.picks[p.layer] : nullptr, again, away.at - resident); if (!again) { far_counted += double(x->counted); far_rows += double(rows.n) * KV_; } }; if (k.fmt == KvQ::TQ4) go(std::true_type{}); else go(std::false_type{});
                for (int h = 0; h < KV_; h++) for (int c = 0; c < R * T; c++) { const size_t to = size_t(c / R) * H + h * R + c % R, from = size_t(h) * C_ + c; away.top[to] = top[from]; away.sum[to] = sum[from]; std::memcpy(away.val + to * D, &val[from * D], size_t(D) * 4); } std::atomic_thread_fence(std::memory_order_release); away.worked += Model::secs() - b; }
            away.age = (age + 1) % every; away.last = away.at; away.wrote = away.real;
            if (std::getenv("B4A_STATS") && away.passes % 32 == 0) { std::fprintf(stderr, "[CPU attention] %d passes: %.1f ms waiting for queries, %.1f ms computing; %.1f %% of the rows in RAM count; %d passes used rows picked before\n", away.passes, away.waited * 1e3 / away.passes, away.worked * 1e3 / away.passes, 100 * far_counted / far_rows, away.used); if (check && away.passes % 32 == 0) std::fprintf(stderr, "[CPU attention] the flag came before the queries %llu of %llu times\n", (unsigned long long)stale, (unsigned long long)looked); }
        }
    }
    double far_counted = 0, far_rows = 0; uint64_t looked = 0, stale = 0;
    // Attention of layer l, for every kind of layer. While run_far records, it is cut in two around what the CPU does.
    template <KvQ K, KvQ V, int T, class S, class Out> void answer(int l, const S* st, int parts, int runs, Out out) {
        if constexpr (AWAY<K, V>) if (away.cut) { away.cut(l, 0); int p, r; shape(resident, p, r); away.scale = attend_near<C::HEAD_DIM, C::HEADS, C::KV_HEADS, K, V, T>(q, QI, QS, kcs[l], vcs[l], away.near_, resident, p, r, PM, PS, PV, ROOM, ROOM_N) ? 32768.0f : 1.0f; away.cut(l, 1);
            attn_out<C::HEAD_DIM, C::HEADS, V, T>(q, QG, away.near_, p, r, PM, PS, PV, out, nullptr, FarPart{away.top, away.sum, away.val, away.scale}); return; }
        if constexpr (ROTS && K == KvQ::Int8 && V == KvQ::Int8) if (rq && far_on && rq_of[l] >= 0) { rq->ask(rq_of[l], QI, QS, T); const bool team = attend_near<C::HEAD_DIM, C::HEADS, C::KV_HEADS, K, V, T>(q, QI, QS, kcs[l], vcs[l], st, bucket, parts, runs, PM, PS, PV, ROOM, ROOM_N);
            attn_out<C::HEAD_DIM, C::HEADS, V, T>(q, QG, st, parts, runs, PM, PS, PV, out, nullptr, FarPart{rq->top, rq->sum, rq->val, team ? 32768.0f : 1.0f}); return; }
        attend<C::HEAD_DIM, C::HEADS, C::KV_HEADS, K, V, T>(q, QG, QI, QS, kcs[l], vcs[l], st, bucket, parts, runs, PM, PS, PV, out, ROOM, ROOM_N);
    }
    template <int T> void layer_t(int l, float* x, bool first, const Win* win, int parts, int runs) { front_t<T>(l, x, first, win, parts, runs); if (const int j = spill.find(l); j >= 0) spill.bring_now(q, j); half_t<T>(l); }
    template <int T> void front_t(int l, float* x, bool first, const Win* win, int parts, int runs) {  // up to the feed-forward half, whose input is then in TA
        const auto* st = win->s; auto w = [&](const char* s) { return f32(blk_(l, s)); }; const bool rec = recurrent(l); enter(l, false, T, 0, x, first ? nullptr : Y1, S2, CF, TA, rec ? NF : nullptr, O);
        if (rec) {
            mat<T>(blk_(l, "attn_qkv.weight"), TA, QK); mat<T>(blk_(l, "attn_gate.weight"), TA, Z); tern_rates<E, T>(q, w("ssm_alpha.weight"), w("ssm_beta.weight"), C::V_HEADS, NF, AL, BE);
            if (crew_n) recurrent_rows<T>(l, w("ssm_conv1d.weight"), w("ssm_dt.bias"), w("ssm_a")); else {
            gdn_conv<C::STATE, C::K_HEADS, C::V_HEADS, T>(q, QK, hist(l), w("ssm_conv1d.weight"), proj(l), C::EPS, win); gdn_state<C::STATE, C::K_HEADS, C::V_HEADS, T, BY_KEY>(q, proj(l), AL, w("ssm_dt.bias"), w("ssm_a"), BE, alpha_beta(l), state(l), O, win); }
            tern_gdn_out<C::STATE, C::K_HEADS, C::V_HEADS, TERN>(q, O, Z, w("ssm_norm.weight"), C::EPS, GO, T);
        } else {
            mat<T>(blk_(l, "attn_q.weight"), TA, QG); mat<T>(blk_(l, "attn_k.weight"), TA, KI); mat<T>(blk_(l, "attn_v.weight"), TA, VI);
            if (crew_n) attention_rows(l, w("attn_q_norm.weight"), w("attn_k_norm.weight"), GO); else with_kv(l, [&]<KvQ K, KvQ V> { attn_prepare<C::HEAD_DIM, C::HEADS, C::KV_HEADS, C::ROPE_DIM, K, V, T>(q, QG, KI, VI, w("attn_q_norm.weight"), w("attn_k_norm.weight"), C::EPS, st, QI, QS, kcs[l], vcs[l]);
                answer<K, V, T>(l, st, parts, runs, GO); });
        }
        plain(q, T, GO, sign<AD>(), TO); mat<T>(blk_(l, rec ? "ssm_out.weight" : "attn_output.weight"), TO, Y1);
        enter(l, true, T, 0, x, Y1, S2, CF, TA, nullptr, nullptr);
    }
    template <int T> void half_t(int l) {
        mat<T>(blk_(l, "ffn_gate.weight"), TA, G5); mat<T>(blk_(l, "ffn_up.weight"), TA, U5); swiglu(q, T, G5, U5, sign<C::FF>(), TD); mat<T>(blk_(l, "ffn_down.weight"), TD, Y1);
    }
    // With B4A_PROF set: each kind of kernel on its own, for all layers, recorded and launched the way a real pass is. Spoils the conversation.
    template <int T> std::string time_parts() {
        int parts, runs; shape(bucket, parts, runs); std::ostringstream o; o.precision(2); o << std::fixed << "\n    pass of " << T << ":"; double all = 0; const Win* win = WIN; const auto* st = win->s;
        auto part = [&](const char* name, int kind, auto f) { auto g = record([&] { for (int l = 0; l < C::LAYERS; l++) if (kind == 2 || recurrent(l) == (kind == 0)) f(l); }); auto run = [&](int n) { const double t = Model::secs(); for (int i = 0; i < n; i++) ex::execute_graph(q, *g); q.wait_and_throw(); return (Model::secs() - t) * 1e3 / n; }; run(2); const double ms = run(10); all += ms; o << " " << name << " " << ms << ","; };
        auto w = [&](int l, const char* n) { return f32(blk_(l, n)); }; auto matrix = [&](const char* n, ActD x, float* y) { return [=, this](int l) { mat<T>(blk_(l, n), x, y); }; };
        part("norm", 2, [&](int l) { norm(q, T, X, Y2, w(l, "attn_norm.weight"), sign<E>(), C::EPS, TA, NF); }); part("norm 2", 2, [&](int l) { norm(q, T, X, Y2, w(l, "post_attention_norm.weight"), sign<E>(), C::EPS, TA, nullptr); });
        part("silu", 2, [&](int) { swiglu(q, T, G5, U5, sign<C::FF>(), TD); }); part("out transform", 2, [&](int) { plain(q, T, GO, sign<AD>(), TO); });
        part("gate", 2, matrix("ffn_gate.weight", TA, G5)); part("up", 2, matrix("ffn_up.weight", TA, U5)); part("down", 2, matrix("ffn_down.weight", TD, Y2)); part("qkv", 0, matrix("attn_qkv.weight", TA, QK)); part("z", 0, matrix("attn_gate.weight", TA, Z)); part("out", 0, matrix("ssm_out.weight", TO, Y2));
        part("rates", 0, [&](int l) { tern_rates<E, T>(q, w(l, "ssm_alpha.weight"), w(l, "ssm_beta.weight"), C::V_HEADS, NF, AL, BE); }); part("conv", 0, [&](int l) { gdn_conv<C::STATE, C::K_HEADS, C::V_HEADS, T>(q, QK, hist(l), w(l, "ssm_conv1d.weight"), proj(l), C::EPS, win); });
        part("state", 0, [&](int l) { gdn_state<C::STATE, C::K_HEADS, C::V_HEADS, T, BY_KEY>(q, proj(l), AL, w(l, "ssm_dt.bias"), w(l, "ssm_a"), BE, alpha_beta(l), state(l), O, win); }); part("recurrent out", 0, [&](int l) { tern_gdn_out<C::STATE, C::K_HEADS, C::V_HEADS, TERN>(q, O, Z, w(l, "ssm_norm.weight"), C::EPS, GO, T); });
        part("q", 1, matrix("attn_q.weight", TA, QG)); part("k, v", 1, [&](int l) { mat<T>(blk_(l, "attn_k.weight"), TA, KI); mat<T>(blk_(l, "attn_v.weight"), TA, VI); }); part("attention out", 1, matrix("attn_output.weight", TO, Y2));
        part("attention", 1, [&](int l) { with_kv(l, [&]<KvQ K, KvQ V> { attn_prepare<C::HEAD_DIM, C::HEADS, C::KV_HEADS, C::ROPE_DIM, K, V, T>(q, QG, KI, VI, w(l, "attn_q_norm.weight"), w(l, "attn_k_norm.weight"), C::EPS, st, QI, QS, kcs[l], vcs[l]); attend<C::HEAD_DIM, C::HEADS, C::KV_HEADS, K, V, T>(q, QG, QI, QS, kcs[l], vcs[l], st, bucket, parts, runs, PM, PS, PV, GO, ROOM, ROOM_N); }); });
        o << " together " << all << " ms"; return o.str();
    }
    // Attention for tokens s to s + k of a prompt's pass, whose keys and values attn_prepare_batch has just written: over the cached rows and, with RotQuant, the packed tokens before them. Leaves b.O.
    template <KvQ K, KvQ V> void attend_b(int l, int s, int k) {
        const int p0 = pos - base + s; if (rq && p0 + k > cells) throw std::logic_error("RotQuant: a prompt runs past the rows of the newest tokens");
        auto rows = [&]<bool TELL>(float* nt, float* ns) { auto go = [&]<class R> { attn_batch<R, C::HEAD_DIM, C::HEADS, C::KV_HEADS, K, V, TELL>(q, b.QI, b.QS, kcs[l], vcs[l], p0, k, b.O, nullptr, nt, ns); }; if (bf16) go.template operator()<sycl::ext::oneapi::bfloat16>(); else go.template operator()<half>(); };
        if constexpr (ROTS && K == KvQ::Int8 && V == KvQ::Int8) if (const int fi = rq && base ? rq_of[l] : -1; fi >= 0) { rows.template operator()<true>(rq->near_top, rq->near_sum); rq->join_batch(fi, b.QI, b.QS, k, b.O); return; }
        rows.template operator()<false>(nullptr, nullptr);
    }
    // For prompts: n tokens, in slices that go through the whole layer one after the other.
    void layer_tb(int l, float* x, bool first, int n, bool keys_only) {
        auto w = [&](const char* s) { return f32(blk_(l, s)); }; const bool rec = recurrent(l); if (const int j = keys_only ? -1 : spill.find(l); j >= 0) { spill.bring_now(q, j); lap("6 copies from RAM"); }
        for (int s = 0; s < n; s += SLICE) { const int k = std::min(SLICE, n - s); float *px = x + size_t(s) * E, *y = b.Y1 + size_t(s) * E; const auto* st = b.ST + s;
            float* s2 = TWIN ? b.PS + size_t(s) * 2 * E : nullptr; auto* cf = TWIN ? b.CF + s : nullptr; enter(l, false, k, s, px, first ? nullptr : y, s2, cf, b.TA, rec ? b.NF : nullptr, b.O); lap("2 transforms");
            if (rec) {
                mat_b(blk_(l, "attn_qkv.weight"), b.TA, k, b.QK); mat_b(blk_(l, "attn_gate.weight"), b.TA, k, b.Z); lap("1 matrices"); float_batch<E>(q, w("ssm_alpha.weight"), C::V_HEADS, b.NF, k, b.AL); float_batch<E>(q, w("ssm_beta.weight"), C::V_HEADS, b.NF, k, b.BE);
                gdn_conv_batch<C::STATE, C::K_HEADS, C::V_HEADS>(q, b.QK, hist(l), w("ssm_conv1d.weight"), b.PJ, k, C::EPS); gdn_rates(q, b.AL, b.BE, w("ssm_dt.bias"), w("ssm_a"), C::V_HEADS, k); gdn_state_batch<C::STATE, C::K_HEADS, C::V_HEADS, BY_KEY>(q, b.PJ, b.AL, b.BE, state(l), b.O, k);
                q.memcpy(hist(l), b.QK + size_t(k - 3) * QKV, size_t(3) * QKV * 4); tern_gdn_out<C::STATE, C::K_HEADS, C::V_HEADS, TERN>(q, b.O, b.Z, w("ssm_norm.weight"), C::EPS, b.GO, k); lap("3 recurrent");
            } else {
                float *ki = b.Z, *vi = b.Z + size_t(k) * KV; if (!keys_only) mat_b(blk_(l, "attn_q.weight"), b.TA, k, b.QK); mat_b(blk_(l, "attn_k.weight"), b.TA, k, ki); mat_b(blk_(l, "attn_v.weight"), b.TA, k, vi); lap("1 matrices");
                with_kv(l, [&]<KvQ K, KvQ V> { attn_prepare_batch<C::HEAD_DIM, C::HEADS, C::KV_HEADS, C::ROPE_DIM, K, V>(q, b.QK, ki, vi, w("attn_q_norm.weight"), w("attn_k_norm.weight"), C::EPS, st, b.QI, b.QS, kcs[l], vcs[l], k, keys_only); if (keys_only) return;
                    attend_b<K, V>(l, s, k); attn_out_batch<C::HEAD_DIM, C::HEADS, V, float*>(q, b.QK, b.O, k, b.GO); }); lap("4 attention"); if (keys_only) continue;
            }
            plain(q, k, b.GO, sign<AD>(), b.TO); lap("2 transforms"); mat_b(blk_(l, rec ? "ssm_out.weight" : "attn_output.weight"), b.TO, k, y); lap("1 matrices");
            enter(l, true, k, s, px, y, s2, cf, b.TA, nullptr, nullptr); lap("2 transforms"); mat_b(blk_(l, "ffn_gate.weight"), b.TA, k, b.G5); mat_b(blk_(l, "ffn_up.weight"), b.TA, k, b.U5); lap("1 matrices");
            swiglu(q, k, b.G5, b.U5, sign<C::FF>(), b.TD); lap("2 transforms"); mat_b(blk_(l, "ffn_down.weight"), b.TD, k, y); lap("1 matrices"); }
    }

    // ---- Qwen4. T: tokens of a short pass, or 0 for a slice of a prompt (n is then a multiple of 32).
    template <int T> void mul(const std::string& name, ActD x, int n, float* y) { if constexpr (T) mat<T>(name, x, y); else mat_b(name, x, n, y); }
    // Adds what the last block left to the streams, and mixes them into the next one's input.
    template <int T, class V> void mix(const std::string& name, const V& v, int n, float* x, const float* y1, const float* y2, float* lo, q4::To to) {
        const bool last = name == "output_hc" || name.ends_with("hc_head"); q4::fold_norm(q, n, x, y1, y2, lo, f32(name + "_norm.weight"), C::EPS, v.HX, v.XN); mul<T>(name + (last ? "_down.weight" : "_down_inject.weight"), v.HX, n, lo);
        if constexpr (T > 0 && !TERN) { static const bool fused = [] { const char* s = std::getenv("B4A_MIXUP"); return !s || std::atoi(s) != 0; }(); const auto& u = m.dense.at(name + "_up.weight");
            if (fused && u.mixed && u.type == uint32_t(MTr<MFmt::Q8_0>::type) && u.dims[0] == q4::LOWP && u.dims[1] == q4::R) { q4::mix_up(q, n, lo, last ? q4::LOW : q4::LO, u.ptr, v.XN, to); return; } }  // B4A_MIXUP=0: three kernels
        q4::low_in(q, n, lo, last ? q4::LOW : q4::LO, v.HL); mul<T>(name + "_up.weight", v.HL, n, v.GT); q4::mix_out(q, n, v.XN, v.GT, to);
    }
    ActK plain_k(int l) const { return WIDE || ((FOLDS || COMPACT) && m.moe[l].folded) ? ActK{} : A; }  // a folded layer makes its experts' input itself; wide ones read TA
    bool tapped(int l) const { return fl && std::find(taps.begin(), taps.end(), l) != taps.end(); }
    // Before layer l: shows the drafter the state, and adds the n-gram memory. Returns whether the last block's output is now in the streams.
    template <int T, class V> bool before(int l, const V& v, int n, int t0, float* x, const float* y1, const float* y2, const float* lo, const float* gram, const Step<C::ROPE_DIM>* st, int p0, bool pre = false) {
        if (!tapped(l) && l != C::GRAM_LAYER) return false; if (l && !pre) q4::fold_norm(q, n, x, y1, y2, lo, nullptr, C::EPS, {}, nullptr);
        if (tapped(l)) { q4::mean(q, n, x, v.O); tap(l, v.O, n, t0); } if (l != C::GRAM_LAYER) return true;
        auto w = [&](const char* s) { return f32(blk_(l, s)); }; input<E>(q, n, nullptr, v.TA, [=](const sycl::sub_group& sg, size_t i) { return blk1(sg, gram + i); }); mul<T>(blk_(l, "ple_key.weight"), v.TA, n, v.GT); mul<T>(blk_(l, "ple_value.weight"), v.TA, n, v.O);
        q4::GramRows rows = gram_ring; if (!T) { rows = {v.XN, p0 - q4::GRAM_PAST, -1}; q4::copy_rows(q, gram_ring, rows, p0 - q4::GRAM_PAST, q4::GRAM_PAST); }
        q4::gram_gate(q, n, st, x, v.GT, v.O, w("ple_norm_key.weight"), w("ple_norm_query.weight"), w("ple_norm_conv.weight"), C::EPS, rows); q4::gram_conv(q, n, st, x, w("ple_conv1d.weight"), rows);
        if (!T) q4::copy_rows(q, rows, gram_ring, p0 + n - q4::GRAM_PAST, q4::GRAM_PAST); return true;
    }
    static constexpr int DENSE_CTX = (q4::TOP + 1) * 4;  // in fewer tokens than this every block is kept
    template <int T> void layer_h(int l, const Win* win, int parts, int runs) {
        const auto* st = win->s; auto w = [&](const char* s) { return f32(blk_(l, s)); }; const bool pre = std::exchange(pre_folded, false), lora = loop && loop->has(loop_pass, l);
        const bool rec = recurrent(l), folded = before<T>(l, *this, T, 0, X, Y1, Y2, LO, GR, st, 0, pre) || pre || l == 0 || l == C::LAYERS;
        mix<T>(blk_(l, "hc_attn"), *this, T, X, folded ? nullptr : Y1, Y2, LO, {TA, {}, {}, rec || lora ? NF : nullptr});
        if (rec) {
            mats<T, 2>({blk_(l, "attn_qkv.weight"), blk_(l, "attn_gate.weight")}, TA, {QK, Z}); tern_rates<E, T>(q, w("ssm_alpha.weight"), w("ssm_beta.weight"), C::V_HEADS, NF, AL, BE);
            gdn_conv<C::STATE, C::K_HEADS, C::V_HEADS, T>(q, QK, hist(l), w("ssm_conv1d.weight"), proj(l), C::EPS, win); gdn_state<C::STATE, C::K_HEADS, C::V_HEADS, T, BY_KEY>(q, proj(l), AL, w("ssm_dt.bias"), w("ssm_a"), BE, alpha_beta(l), state(l), O, win);
            tern_gdn_out<C::STATE, C::K_HEADS, C::V_HEADS, false, true>(q, O, Z, w("ssm_norm.weight"), C::EPS, GO, T);
        } else {
            mats<T, 4>({blk_(l, "attn_q.weight"), blk_(l, "attn_k.weight"), blk_(l, "attn_v.weight"), blk_(l, "indexer.k_proj.weight")}, TA, {QG, KI, VI, RK}); q4::raw_store(q, T, RK, st, raws[l]); q4::pool(q, T, st, raws[l], w("indexer.k_norm.weight"), C::EPS, keys[l]);
            const bool packed = rq && far_on, far_too = packed && rq_of[l] >= 0, some = packed ? far_too : bucket > DENSE_CTX;  // the drafting layer looks at all rows, as its older tokens are not packed
            if (some) { float* qs = KQ + size_t(T) * q4::IH * q4::ID; const int blocks = ((packed ? span : bucket) + 3) / 4; mat<T>(blk_(l, "indexer.q_proj.weight"), TA, KQ); q4::queries(q, T, st, KQ, w("indexer.q_norm.weight"), C::EPS, qs); q4::score(q, T, st, qs, keys[l], blocks, SC); q4::select(q, T, st, SC, blocks, PICK, PICKS, far_too ? BITS : nullptr, T); parts = (q4::LIST + 3) / 4; }
            with_kv(l, [&]<KvQ K, KvQ V> { attn_prepare<C::HEAD_DIM, C::HEADS, C::KV_HEADS, C::ROPE_DIM, K, V, T>(q, QG, KI, VI, w("attn_q_norm.weight"), w("attn_k_norm.weight"), C::EPS, st, QI, QS, kcs[l], vcs[l]);
                FarPart older{}; if constexpr (ROTS && K == KvQ::Int8 && V == KvQ::Int8) if (far_too) { rq->ask(rq_of[l], QI, QS, T, BITS, T); older = {rq->top, rq->sum, rq->val, 1.0f}; }
                if (some) q4::attn_listed<C::HEAD_DIM, C::HEADS, C::KV_HEADS, K, V, T>(q, QI, QS, kcs[l], vcs[l], st, PICK, PICKS, parts, PM, PS, PV); else attn_score<C::HEAD_DIM, C::HEADS, C::KV_HEADS, K, V, T>(q, QI, QS, kcs[l], vcs[l], st, parts, runs, PM, PS, PV);
                attn_out<C::HEAD_DIM, C::HEADS, V, T, float*>(q, QG, st, parts, runs, PM, PS, PV, GO, some ? PICKS : nullptr, older); });
        }
        plain(q, T, GO, nullptr, TO); mat<T>(blk_(l, rec ? "ssm_out.weight" : "attn_output.weight"), TO, Y1); if (lora) loop->lora(0, loop_pass, l, NF, Y1, T, FLAG); mix<T>(blk_(l, "hc_ffn"), *this, T, X, Y1, nullptr, LO, {TA, plain_k(l), {}, NF});
        const float* router = w("ffn_gate_inp.weight"); with_count(l, [&]<int X_> { if constexpr (WIDE) b4a::wide::route_mv<E, T>(q, router, X_, NF, LG); else if constexpr (T == 1) float_mv<float, E, 16>(q, router, X_, NF, LG); else float_mv_n<E, 16, T>(q, router, X_, NF, LG); unwant<X_>(l, LG, T); route<X_, C::EXPERTS_USED, T>(q, LG, IDS, WT, USES + l * C::EXPERTS); }); if (cut) { cut(l, T, false); if (experts_now == l) experts<T>(l); } else experts<T>(l);
        mats<T, 2>({blk_(l, "ffn_gate_shexp.weight"), blk_(l, "ffn_up_shexp.weight")}, TA, {G5, U5}); q4::shared_act(q, T, G5, U5, w("ffn_gate_inp_shexp.weight"), NF, TD); mat<T>(blk_(l, "ffn_down_shexp.weight"), TD, Y2); if (lora) loop->lora(1, loop_pass, l, NF, Y2, T, FLAG); if (cut) { cut(l, T, true); if (experts_now != l) experts<T>(l); if (after) after(l, T); }
    }
    // cut(layer, tokens, whether its experts run next): when experts are fetched, a recording is cut after the router's choice and again before the experts.
    // What lies between, the shared expert, keeps the GPU busy while the CPU brings in what is missing.
    std::function<void(int, int)> after;  // with the CPU at work: its share of the layer, once the GPU has its own
    std::function<void(int, int, bool)> cut; struct Cut { std::unique_ptr<Graph> graph; int layer = -1; bool gate = false; }; std::vector<Cut> cuts[W + 1]; int* host_chosen = nullptr; int experts_now = -1;  // the layer whose experts were recorded right after the only cut (B4A_CUTS=1)
    void record_cuts(int T) {
        const double a = Model::secs(); q.wait_and_throw(); int parts, runs; shape(bucket, parts, runs); std::unique_ptr<ex::command_graph<ex::graph_state::modifiable>> g; auto begin = [&] { g = std::make_unique<ex::command_graph<ex::graph_state::modifiable>>(q.get_context(), q.get_device()); g->begin_recording(q); }; auto end = [&](int layer, bool gate) { g->end_recording(q); cuts[T].push_back({std::make_unique<Graph>(g->finalize()), layer, gate}); g.reset(); };
        static const bool once = [] { const char* s = std::getenv("B4A_CUTS"); return s && *s == '1'; }();
        cut = [&](int l, int n, bool gate) { if (once) { if (gate) return; q.memcpy(host_chosen, IDS, size_t(n) * C::EXPERTS_USED * 4); end(l, true); begin(); experts_now = l; return; } if (!gate) q.memcpy(host_chosen, IDS, size_t(n) * C::EXPERTS_USED * 4); end(gate ? -1 : l, gate); begin(); }; begin(); try { kernels(Body, T, parts, runs); } catch (...) { if (g) g->end_recording(q); cut = nullptr; cuts[T].clear(); throw; } end(-1, false); cut = nullptr; experts_now = -1; record_s += Model::secs() - a;
    }
    static bool eager() { static const bool e = [] { const char* s = std::getenv("B4A_EAGER"); return !s || *s != '0'; }(); return e; }
    void play_cuts(int T) { if (!eager()) { if (cut_age[T].over() && !cuts[T].empty()) { q.wait_and_throw(); cuts[T].clear(); renewed++; } if (cuts[T].empty()) { record_cuts(T); cut_age[T].fresh(); } cut_age[T].ran(); } int l = -1; double t = Model::secs(); static const int every = [] { const char* s = std::getenv("B4A_STATS"); return s ? std::atoi(s) : 0; }();
        if (every && cut_n % every == 0) { static double w = 0, la = 0, br = 0, at = 0, rd = 0, pk = 0; static uint64_t f = 0, p = 0, fi = 0, cp = 0, mv = 0; static int n = 0; const double now = Model::secs(), d = 1e3 / every; if (cut_n) std::fprintf(stderr, "[passes %d] %.1f ms each: launch %.1f, wait %.1f, bring %.1f | on the CPU %.1f, moved in %.1f | fetched %.1f, from ordinary RAM %.1f, from the file %.1f (read %.1f ms, pack %.1f) | free VRAM %.2f GiB, RAM %.1f, commit %.1f\n", int(cut_n), (now - at) * d, (cut_launch - la) * d, (cut_wait - w) * d, (cut_bring - br) * d, double(m.computed - cp) / every, double(m.moved_in - mv) / every, double(m.fetched - f) / every, double(m.from_plain - p) / every, double(m.from_file - fi) / every, (m.lift_read - rd) * 1e3 / std::max(1, m.lift_n - n), (m.lift_pack - pk) * 1e3 / std::max(1, m.lift_n - n), gib(free_vram(q)), gib(free_ram()), gib(Model::free_commit()));
            if constexpr (WIDE) if (on_cpu() && cut_n) { static double o[6] = {}; const double c[6] = {split_s, cpu_run.spent[0], cpu_run.spent[1], cpu_run.spent[2], cpu_run.busy * 1e-9, m.move_s}; std::fprintf(stderr, "[   of which] sorting and sending %.1f, gate and up %.1f (threads' own time %.1f), activation %.1f, down %.1f; between passes, moving %.1f\n", (c[0] - o[0]) * d, (c[1] - o[1]) * d, (c[4] - o[4]) * d, (c[2] - o[2]) * d, (c[3] - o[3]) * d, (c[5] - o[5]) * d); std::copy(c, c + 6, o); }
            w = cut_wait; la = cut_launch; br = cut_bring; at = now; cp = m.computed; mv = m.moved_in; f = m.fetched; p = m.from_plain; fi = m.from_file; rd = m.lift_read; pk = m.lift_pack; n = m.lift_n; }
        auto part = [&](double& to) { const double n = Model::secs(); to += n - t; t = n; }; cut_n++;
        // The choice is watched for in memory: launching without events matters, because with them a recording takes longer to launch every time (7 ms a pass at first, 17 after 300). B4A_POLL=0: waits for the queue.
        static const bool poll = [] { const char* s = std::getenv("B4A_POLL"); return !s || *s != '0'; }(); const int ids = T * C::EXPERTS_USED; volatile int* seen = host_chosen; std::fill(host_chosen, host_chosen + ids, -7);
        auto arrive = [&] { if (poll) { const double end = Model::secs() + 0.5; int i = 0; while (i < ids) { if (seen[i] != -7) { i++; continue; } _mm_pause(); if (Model::secs() > end) break; } if (i == ids) return; } q.wait_and_throw(); };
        // Without recordings, by default: a recording takes longer to launch each time (0.08 ms at first, 0.2 after 300), and here a pass would have 97. B4A_EAGER=0: recordings.
        if constexpr (WIDE) if (on_cpu()) { int parts, runs; shape(bucket, parts, runs); constexpr int U = C::EXPERTS_USED; m.move_in(T); cpu_pool->awake(true); struct Rest { cpu::Pool& p; ~Rest() { p.awake(false); } } rest{*cpu_pool};
            cut = [&](int l, int, bool gate) { if (!gate) { cpu::Arrivals::mark(cpu_x, cpu_d, cpu_w, E, T, U); q.memcpy(cpu_x, TA.q, size_t(E) * 8); q.memcpy(cpu_d, TA.d, size_t(E / 16) * 4); q.memcpy(cpu_w, WT, size_t(ids) * 4); q.memcpy(host_chosen, IDS, size_t(ids) * 4); q.ext_oneapi_prod(); part(cut_launch); return; }
                q.ext_oneapi_prod(); part(cut_launch); arrive(); if (!arrivals.wait(cpu_x, cpu_d, cpu_w, E, T, U)) q.wait_and_throw(); part(cut_wait); { const double a = Model::secs(); m.split(l, host_chosen, cpu_w, T, U, cpu_ex, cpu_uses); split_s += Model::secs() - a; } std::fill(host_chosen, host_chosen + ids, -7); part(cut_bring); };
            after = [&](int l, int) { q.ext_oneapi_prod(); part(cut_launch); if (cpu_ex.empty()) return;
                for (int t = 0; t < T; t++) { for (int c = 0; c < E / 32; c++) std::memcpy(&cpu_q[size_t(t) * E + c * 32], cpu_x + size_t(c) * 256 + t * 32, 32); for (int c = 0; c < E / 32; c++) cpu_s[size_t(t) * (E / 32) + c] = cpu_d[c / 4 * 8 + t]; cpu_act[t] = {&cpu_q[size_t(t) * E], &cpu_s[size_t(t) * (E / 32)], nullptr}; }
                std::memset(cpu_y, 0, size_t(T) * E * 4); if (!cpu_run.run(*cpu_pool, cpu_ex, cpu_uses, cpu_act, T, cpu_y)) throw std::runtime_error("no CPU kernel for the experts of layer " + std::to_string(l)); cpu_n += cpu_uses.size(); part(cut_bring);
                q.memcpy(CPU_Y, cpu_y, size_t(T) * E * 4); const float* a = CPU_Y; float* y = Y1; q.parallel_for(sycl::range<1>(size_t(T) * E / 16), [=](sycl::id<1> i) SYCL_ESIMD_KERNEL { namespace es = sycl::ext::intel::esimd; const es::properties p{es::alignment<4>}; const size_t o = i[0] * 16; es::block_store<float, 16>(y + o, es::simd<float, 16>(es::block_load<float, 16>(y + o, p) + es::block_load<float, 16>(a + o, p)), p); }); };
            try { kernels(Body, T, parts, runs); } catch (...) { cut = nullptr; after = nullptr; throw; } cut = nullptr; after = nullptr; q.ext_oneapi_prod(); part(cut_launch); return; }
        if (eager()) { int parts, runs; shape(bucket, parts, runs); int now[W * C::EXPERTS_USED];
            cut = [&](int l, int, bool gate) { if (!gate) { q.memcpy(host_chosen, IDS, size_t(ids) * 4); q.ext_oneapi_prod(); part(cut_launch); return; } q.ext_oneapi_prod(); part(cut_launch); arrive(); part(cut_wait); std::copy(host_chosen, host_chosen + ids, now); std::fill(host_chosen, host_chosen + ids, -7); m.invite(l, now, ids); part(cut_bring); };
            try { kernels(Body, T, parts, runs); } catch (...) { cut = nullptr; throw; } cut = nullptr; q.ext_oneapi_prod(); part(cut_launch); return; }
        for (auto& x : cuts[T]) { ex::execute_graph(q, *x.graph); part(cut_launch); if (x.layer >= 0) l = x.layer; if (x.gate) { arrive(); part(cut_wait); int now[W * C::EXPERTS_USED]; std::copy(host_chosen, host_chosen + ids, now); std::fill(host_chosen, host_chosen + ids, -7); m.invite(l, now, ids); part(cut_bring); } } }
    // The CPU's share of the experts. B4A_CPU_EXPERTS=0: bring them to the GPU instead. B4A_CPU_THREADS: default one for each thread of the fast cores.
    uint64_t cpu_n = 0; cpu::Arrivals arrivals; std::unique_ptr<cpu::Pool> cpu_pool; cpu::Experts<WIDE ? E : 2560, WIDE ? C::FF : 640> cpu_run; std::vector<cpu::Expert> cpu_ex; std::vector<cpu::Use> cpu_uses; std::vector<int8_t> cpu_q; std::vector<float> cpu_s; cpu::Act cpu_act[W]; int8_t* cpu_x = nullptr; float *cpu_d = nullptr, *cpu_w = nullptr, *cpu_y = nullptr, *CPU_Y = nullptr;
    bool on_cpu() const { return cpu_pool != nullptr; }
    void hire() { const char *s = std::getenv("B4A_CPU_EXPERTS"), *n = std::getenv("B4A_CPU_THREADS"); if ((s && *s == '0') || cpu::isa() == cpu::Isa::None) return; cpu_x = m.template pin<int8_t>(size_t(E) * 8); cpu_d = m.template pin<float>(E / 16); cpu_w = m.template pin<float>(W * C::EXPERTS_USED); cpu_y = m.template pin<float>(size_t(W) * E); CPU_Y = take<float>(size_t(W) * E); cpu_q.resize(size_t(W) * E); cpu_s.resize(size_t(W) * E / 32); cpu_pool = std::make_unique<cpu::Pool>(std::clamp(n ? std::atoi(n) : cpu::fast_cores().empty() ? std::min(12, int(std::thread::hardware_concurrency())) : int(cpu::fast_cores().size()), 1, 64)); cpu::use_fast_cores(); std::fprintf(stderr, "[experts] the CPU computes those not in VRAM with %d threads%s\n", cpu_pool->size(), cpu::fast_cores().empty() ? "" : " on its fast cores"); }
    // ---- The same for experts of 2048 x 512 in K-quants, which trade places between VRAM and RAM. A pass is launched kernel by kernel. In each layer the card copies the router's choice and
    // the experts' input to RAM and goes on with the experts it has: in GAPS, its table for such a pass, the others all point to one expert of zeros, which adds nothing. Meanwhile the
    // CPU computes those, and the card adds the result before the next layer. B4A_CPU_EXPERTS=1 turns it on.
    static constexpr bool LANES = MOE && !HYPER && !WIDE && E == 2048 && C::FF == 512;
    bool gaps = false; uint8_t **GAPS = nullptr, **gap_host = nullptr, *ZERO = nullptr; std::vector<uint8_t> gap_at; std::vector<int> gap_n; uint8_t* sh_q = nullptr; float *sh_d = nullptr, *sh_w = nullptr; uint32_t* sh_s = nullptr; int* sh_id = nullptr; cpu::LaneExperts lane_run;
    double sh_t = 0, sh_launch = 0, sh_wait = 0, sh_cpu = 0; uint64_t sh_passes = 0, sh_n = 0, sh_layers = 0, sh_late = 0;
    bool laned(int l) const { const auto& L = m.moe[l]; return L.kind == ExpertLayer::KQuant && cpu::lane_type(L.gu_type) && cpu::lane_type(L.dn_type); }
    void hire_lanes() {
        const char *s = std::getenv("B4A_CPU_EXPERTS"), *n = std::getenv("B4A_CPU_THREADS"); if (!s || *s != '1' || cpu::isa() == cpu::Isa::None || !m.trade) return; const size_t N = size_t(C::LAYERS) * C::EXPERTS; uint64_t blob = 0; int can = 0; for (int l = 0; l < C::LAYERS; l++) if (laned(l)) { blob = std::max(blob, m.moe[l].blob); can++; } if (!can) return;
        ZERO = take<uint8_t>(blob); GAPS = take<uint8_t*>(N); q.memset(ZERO, 0, blob).wait_and_throw(); gap_host = m.template pin<uint8_t*>(N); std::fill(gap_host, gap_host + N, nullptr); gap_at.assign(N, 0); gap_n.assign(C::LAYERS, 0);
        sh_q = m.template pin<uint8_t>(size_t(W) * E); sh_d = m.template pin<float>(size_t(W) * E / 32); sh_s = m.template pin<uint32_t>(size_t(W) * E / 32); sh_w = m.template pin<float>(W * C::EXPERTS_USED); sh_id = m.template pin<int>(W * C::EXPERTS_USED); cpu_y = m.template pin<float>(size_t(W) * E); CPU_Y = take<float>(size_t(W) * E);
        cpu_pool = std::make_unique<cpu::Pool>(std::clamp(n ? std::atoi(n) : cpu::fast_cores().empty() ? std::min(12, int(std::thread::hardware_concurrency())) : int(cpu::fast_cores().size()), 1, 64)); cpu::use_fast_cores(); std::fprintf(stderr, "[experts] the CPU computes those not in VRAM in %d of %d layers, with %d threads\n", can, C::LAYERS, cpu_pool->size());
    }
    bool find_gaps() {  // the queue has nothing left that reads GAPS. False: every expert is in VRAM
        const int N = C::LAYERS * C::EXPERTS; bool any = false, changed = false; std::vector<uint8_t*> at(N); for (int l = 0; l < C::LAYERS; l++) { gap_n[l] = 0; for (int e = 0; e < C::EXPERTS; e++) { const int id = l * C::EXPERTS + e; at[id] = m.moe[l].ptr[e]; gap_at[id] = laned(l) && !m.moe[l].vram[e]; } }
        for (size_t i = 0; i < m.lodging; i++) { const auto& g = m.lodgers[i]; if (g.id < N) { at[g.id] = g.at; gap_at[g.id] = 0; } }
        for (int id = 0; id < N; id++) { if (gap_at[id]) { at[id] = ZERO; gap_n[id / C::EXPERTS]++; any = true; } if (gap_host[id] != at[id]) changed = true; }
        if (changed) { q.wait_and_throw(); std::copy(at.begin(), at.end(), gap_host); q.memcpy(GAPS, gap_host, size_t(N) * sizeof(uint8_t*)); } return any;
    }
    void sh_lap(double& to) { const double t = Model::secs(); to += t - sh_t; sh_t = t; }
    void share_out(int l, int T) {
        if (!gap_n[l]) return; const size_t n = size_t(T) * E; const int ids = T * C::EXPERTS_USED; std::memset(sh_q, 0x80, n); std::memset(sh_d, 0xFF, n / 8); std::memset(sh_s, 0x80, n / 8); std::memset(sh_w, 0xFF, size_t(ids) * 4); std::fill(sh_id, sh_id + ids, -7); std::atomic_thread_fence(std::memory_order_seq_cst);
        q.memcpy(sh_q, A.q, n); q.memcpy(sh_d, A.d, n / 8); q.memcpy(sh_s, A.s, n / 8); q.memcpy(sh_w, WT, size_t(ids) * 4); q.memcpy(sh_id, IDS, size_t(ids) * 4); q.ext_oneapi_prod();
    }
    // None of the marks above is a value that the card writes: inputs are -127 .. 127, scales and shares are numbers, a sum of 16 inputs is above -2048.
    bool arrived(int T) const {
        std::atomic_thread_fence(std::memory_order_seq_cst); auto word = [](const void* p) { return *static_cast<const volatile uint32_t*>(p); }; const int n = T * E, ids = T * C::EXPERTS_USED; for (int i = 0; i < ids; i++) if (word(sh_id + i) == uint32_t(-7) || word(sh_w + i) == 0xFFFFFFFFu) return false;
        for (int i = 0; i < n / 32; i++) if (word(sh_d + i) == 0xFFFFFFFFu || word(sh_s + i) == 0x80808080u) return false; const auto* p = reinterpret_cast<const volatile uint64_t*>(sh_q); uint64_t bad = 0; for (int i = 0; i < n / 8; i++) { const uint64_t v = p[i] ^ 0x8080808080808080ull; bad |= (v - 0x0101010101010101ull) & ~v & 0x8080808080808080ull; } return !bad;
    }
    void share_in(int l, int T) {
        if (!gap_n[l]) return; constexpr int U = C::EXPERTS_USED; q.ext_oneapi_prod(); sh_lap(sh_launch); { const double end = sh_t + 0.5; int k = 0; while (!arrived(T)) { _mm_pause(); if (!(++k & 63) && Model::secs() > end) { q.wait_and_throw(); sh_late++; break; } } } sh_lap(sh_wait); sh_layers++;
        cpu_ex.clear(); cpu_uses.clear(); auto& L = m.moe[l]; int list[W * U], k = 0; for (int i = 0; i < T * U; i++) { const int e = sh_id[i]; if (e < 0 || e >= L.count) throw std::runtime_error("the router chose expert " + std::to_string(e)); if (gap_at[size_t(l) * C::EXPERTS + e] && std::find(list, list + k, e) == list + k) list[k++] = e; } if (!k) return;
        for (int j = 0; j < k; j++) { const uint8_t* p = L.ptr[list[j]]; cpu_ex.push_back({p, p + L.up_off, p + L.dn_off, 0, 0, L.gu_type, L.dn_type}); for (int i = 0; i < T * U; i++) if (sh_id[i] == list[j]) cpu_uses.push_back({j, i / U, sh_w[i]}); }
        cpu::Lanes x[W]; for (int t = 0; t < T; t++) x[t] = {sh_q + size_t(t) * E, sh_d + size_t(t) * (E / 32), sh_s + size_t(t) * (E / 32)}; std::memset(cpu_y, 0, size_t(T) * E * 4); if (!lane_run.run(*cpu_pool, cpu_ex, cpu_uses, x, T, cpu_y)) throw std::runtime_error("no CPU kernel for the experts of layer " + std::to_string(l)); sh_n += k; sh_lap(sh_cpu);
        q.memcpy(CPU_Y, cpu_y, size_t(T) * E * 4); const float* a = CPU_Y; float* y = Y1; q.parallel_for(sycl::range<1>(size_t(T) * E / 16), [=](sycl::id<1> i) SYCL_ESIMD_KERNEL { namespace es = sycl::ext::intel::esimd; const es::properties p{es::alignment<4>}; const size_t o = i[0] * 16; es::block_store<float, 16>(y + o, es::simd<float, 16>(es::block_load<float, 16>(y + o, p) + es::block_load<float, 16>(a + o, p)), p); });
    }
    bool play_share(int T) {
        if (!find_gaps()) return false; static const int every = [] { const char* s = std::getenv("B4A_STATS"); return s ? std::atoi(s) : 0; }(); int parts, runs; shape(bucket, parts, runs); struct Rest { Engine& e; ~Rest() { e.gaps = false; e.cpu_pool->awake(false); } } rest{*this}; cpu_pool->awake(true); gaps = true; sh_t = Model::secs();
        kernels(Body, T, parts, runs); q.ext_oneapi_prod(); sh_lap(sh_launch); sh_passes++;
        if (every && sh_passes % every == 0) { const double d = 1e3 / every; std::fprintf(stderr, "[shared passes] launching %.1f ms, waiting for the card %.1f, CPU's experts %.1f | %.1f experts a pass, in %.1f layers | %d waits too long\n", sh_launch * d, sh_wait * d, sh_cpu * d, double(sh_n) / every, double(sh_layers) / every, int(sh_late)); sh_launch = sh_wait = sh_cpu = 0; sh_n = sh_layers = 0; } return true;
    }
    double split_s = 0, cut_launch = 0, cut_wait = 0, cut_bring = 0; uint64_t cut_n = 0;
    void layer_hb(int l, int n, bool keys_only) {
        auto w = [&](const char* s) { return f32(blk_(l, s)); }; const bool rec = recurrent(l), pre = std::exchange(pre_folded, false), lora = loop && loop->has(loop_pass, l);
        for (int s = 0; s < n; s += SLICE) { const int k = std::min(SLICE, n - s), p0 = pos - base + s; float *px = b.PX + size_t(s) * q4::R, *y = b.Y1 + size_t(s) * E, *y2 = b.Y2 + size_t(s) * E, *lo = b.LO + size_t(s) * q4::LO; const auto* st = b.ST + s;
            const bool folded = before<0>(l, b, k, s, px, y, y2, lo, b.GR + size_t(s) * E, st, p0, pre) || pre || l == 0 || l == C::LAYERS; float* nf = b.NF + size_t(s) * E; lap("2 streams"); mix<0>(blk_(l, "hc_attn"), b, k, px, folded ? nullptr : y, y2, lo, {b.TA, {}, {}, rec || lora ? nf : nullptr}); lap("2 streams");
            if (rec) {
                mat_b(blk_(l, "attn_qkv.weight"), b.TA, k, b.QK); mat_b(blk_(l, "attn_gate.weight"), b.TA, k, b.Z); lap("1 dense"); float_batch<E>(q, w("ssm_alpha.weight"), C::V_HEADS, nf, k, b.AL); float_batch<E>(q, w("ssm_beta.weight"), C::V_HEADS, nf, k, b.BE);
                gdn_conv_batch<C::STATE, C::K_HEADS, C::V_HEADS>(q, b.QK, hist(l), w("ssm_conv1d.weight"), b.PJ, k, C::EPS); gdn_rates(q, b.AL, b.BE, w("ssm_dt.bias"), w("ssm_a"), C::V_HEADS, k); gdn_state_batch<C::STATE, C::K_HEADS, C::V_HEADS, BY_KEY>(q, b.PJ, b.AL, b.BE, state(l), b.O, k);
                q.memcpy(hist(l), b.QK + size_t(k - 3) * QKV, size_t(3) * QKV * 4); tern_gdn_out<C::STATE, C::K_HEADS, C::V_HEADS, false, true>(q, b.O, b.Z, w("ssm_norm.weight"), C::EPS, b.GO, k); lap("3 recurrent");
            } else {
                float *ki = b.Z, *vi = b.Z + size_t(k) * KV; if (!keys_only) mat_b(blk_(l, "attn_q.weight"), b.TA, k, b.QK); mat_b(blk_(l, "attn_k.weight"), b.TA, k, ki); mat_b(blk_(l, "attn_v.weight"), b.TA, k, vi); mat_b(blk_(l, "indexer.k_proj.weight"), b.TA, k, b.KQ); lap("1 dense");
                const q4::RawRows rows{b.RB, p0 - 3, -1}; q4::copy_rows(q, raws[l], rows, p0 - 3, 3); q4::raw_store(q, k, b.KQ, st, rows); q4::pool(q, k, st, rows, w("indexer.k_norm.weight"), C::EPS, keys[l]); q4::copy_rows(q, rows, raws[l], p0 + k - 3, 3);
                const bool some = base + p0 + k >= DENSE_CTX && !keys_only; if (some) { float* qs = b.KQ + size_t(k) * q4::IH * q4::ID; mat_b(blk_(l, "indexer.q_proj.weight"), b.TA, k, b.KQ); lap("1 dense"); q4::queries(q, k, st, b.KQ, w("indexer.q_norm.weight"), C::EPS, qs); const int B = (base + p0 + k + 3) / 4, U = sub(ctx);
                    for (int i = 0; i < k; i += U) { const int c = std::min(U, k - i); q4::score(q, c, st + i, qs + size_t(i) * q4::IH * q4::ID, keys[l], B, SC); lap("4 score"); q4::select(q, c, st + i, SC, B, nullptr, nullptr, BITS + i, k); lap("4 select"); } }
                with_kv(l, [&]<KvQ K, KvQ V> { attn_prepare_batch<C::HEAD_DIM, C::HEADS, C::KV_HEADS, C::ROPE_DIM, K, V>(q, b.QK, ki, vi, w("attn_q_norm.weight"), w("attn_k_norm.weight"), C::EPS, st, b.QI, b.QS, kcs[l], vcs[l], k, keys_only); if (keys_only) return;
                    const int fi = ROTS && rq && base ? rq_of[l] : -1; if (rq && p0 + k > cells) throw std::logic_error("RotQuant: a prompt runs past the rows of the newest tokens"); const uint32_t* see = some ? BITS + size_t(base / 128) * k : nullptr;
                    if constexpr (ROTS && K == KvQ::Int8 && V == KvQ::Int8) if (fi >= 0) { attn_batch<half, C::HEAD_DIM, C::HEADS, C::KV_HEADS, K, V, true>(q, b.QI, b.QS, kcs[l], vcs[l], p0, k, b.O, see, rq->near_top, rq->near_sum); rq->join_batch(fi, b.QI, b.QS, k, b.O, some ? BITS : nullptr); }
                    if (fi < 0) attn_batch<half, C::HEAD_DIM, C::HEADS, C::KV_HEADS, K, V>(q, b.QI, b.QS, kcs[l], vcs[l], p0, k, b.O, see); attn_out_batch<C::HEAD_DIM, C::HEADS, V, float*>(q, b.QK, b.O, k, b.GO); }); lap("4 attention"); if (keys_only) continue;
            }
            plain(q, k, b.GO, nullptr, b.TO); mat_b(blk_(l, rec ? "ssm_out.weight" : "attn_output.weight"), b.TO, k, y); if (lora) loop->lora(0, loop_pass, l, nf, y, k, FLAG + s); lap("1 dense"); const ActD in = [&]() -> ActD { if constexpr (WIDE) return {b.WA.q + size_t(s) * E, b.WA.d + size_t(s) * (E / 128), b.WA.s + size_t(s) * (E / 16)}; else return b.TA; }(); ActB plain_b{}; if (!WIDE && !COMPACT && !(FOLDS && m.moe[l].folded)) plain_b = b.A.at(s, E); mix<0>(blk_(l, "hc_ffn"), b, k, px, y, nullptr, lo, {in, {}, plain_b, nf}); lap("2 streams");
            mat_b(blk_(l, "ffn_gate_shexp.weight"), in, k, b.G5); mat_b(blk_(l, "ffn_up_shexp.weight"), in, k, b.U5); q4::shared_act(q, k, b.G5, b.U5, w("ffn_gate_inp_shexp.weight"), nf, b.TD); mat_b(blk_(l, "ffn_down_shexp.weight"), b.TD, k, y2); if (lora) loop->lora(1, loop_pass, l, nf, y2, k, FLAG + s); lap("1 dense"); }
        if (keys_only) return; with_count(l, [&]<int X_> { float_batch<E>(q, w("ffn_gate_inp.weight"), X_, b.NF, n, b.LG); unwant<X_>(l, b.LG, n); route<X_, C::EXPERTS_USED, 1>(q, b.LG, b.IDS, b.WT, USES + l * C::EXPERTS, n); }); if constexpr (WIDE) experts_w(l, n); else if constexpr (COMPACT) experts_c(l, n); else experts_b(l, n);
    }
    // The layers with the Loop adapter on: pass 0 over layers 0 .. LC1 - 1, the extra passes over the core from its input streams, then the coda.
    template <int T> void looped(const Win* win, int parts, int runs) {
        const size_t bytes = size_t(T) * q4::R * 4; auto fold = [&] { q4::fold_norm(q, T, X, Y1, Y2, LO, nullptr, C::EPS, {}, nullptr); };
        for (int l = 0; l < LC1; l++) { if (l == LC0) { fold(); q.memcpy(ANC, X, bytes); pre_folded = true; } layer_h<T>(l, win, parts, runs); }
        fold(); q.memcpy(MPV, X, bytes);
        for (int p = 1; p < loop_T; p++) { use_pass(p); loop_pass = p; q.memcpy(X, ANC, bytes);
            for (int l = LC0; l < LC1; l++) { if (l > LC0) fold(); loop->mixer(l, X, MPV, T); pre_folded = true; layer_h<T>(l, win, parts, runs); }
            fold(); if (p + 1 < loop_T) q.memcpy(MPV, X, bytes); loop_pass = 0; use_pass(p); }
        for (int l = LC1; l < C::LAYERS; l++) { if (l == LC1) pre_folded = true; layer_h<T>(l, win, parts, runs); }
    }
    void looped_b(int n) {
        const size_t bytes = size_t(n) * q4::R * 4; auto fold = [&] { for (int s = 0; s < n; s += SLICE) { const int k = std::min(SLICE, n - s); q4::fold_norm(q, k, b.PX + size_t(s) * q4::R, b.Y1 + size_t(s) * E, b.Y2 + size_t(s) * E, b.LO + size_t(s) * q4::LO, nullptr, C::EPS, {}, nullptr); } };
        for (int l = 0; l < LC1; l++) { if (l == LC0) { fold(); q.memcpy(ANC, b.PX, bytes); pre_folded = true; } layer_hb(l, n, false); }
        fold(); q.memcpy(MPV, b.PX, bytes);
        for (int p = 1; p < loop_T; p++) { use_pass(p); loop_pass = p; q.memcpy(b.PX, ANC, bytes);
            for (int l = LC0; l < LC1; l++) { if (l > LC0) fold(); loop->mixer(l, b.PX, MPV, n); pre_folded = true; layer_hb(l, n, false); }
            fold(); if (p + 1 < loop_T) q.memcpy(MPV, b.PX, bytes); loop_pass = 0; use_pass(p); }
        for (int l = LC1; l < C::LAYERS; l++) { if (l == LC1) pre_folded = true; layer_hb(l, n, l == C::LAYERS - 1 && !recurrent(l) && !m.side); }
    }
    template <int T> std::string time_hyper() {
        if constexpr (WIDE) if (m.fetching) {  // the same pass again and again: nothing to fetch. (In one piece it took 35 ms instead of 59; never run it so, a missing expert resets the driver)
            for (int i = 0; i < 3; i++) launch(Body, T); q.wait_and_throw(); const double w0 = cut_wait, l0 = cut_launch, b0 = cut_bring, a = Model::secs(); for (int i = 0; i < 10; i++) launch(Body, T); q.wait_and_throw(); const double whole = Model::secs() - a; std::ostringstream o; o.precision(2); o << std::fixed << "\n    pass of " << T << ", all in VRAM: " << whole * 100 << " ms: launching " << (cut_launch - l0) * 100 << ", waiting " << (cut_wait - w0) * 100 << ", looking up " << (cut_bring - b0) * 100;
            return o.str(); }
        int parts, runs; shape(bucket, parts, runs); std::ostringstream o; o.precision(2); o << std::fixed << "\n    pass of " << T << ":"; double all = 0; const Win* win = WIN; const auto* st = win->s; const bool some = bucket > DENSE_CTX; const int blocks = (bucket + 3) / 4;
        auto part = [&](const char* name, int kind, auto f) { auto g = record([&] { for (int l = 0; l < C::LAYERS; l++) if (kind == 2 || recurrent(l) == (kind == 0)) f(l); }); auto run = [&](int n) { const double t = Model::secs(); for (int i = 0; i < n; i++) ex::execute_graph(q, *g); q.wait_and_throw(); return (Model::secs() - t) * 1e3 / n; }; run(2); const double ms = run(10); all += ms; o << " " << name << " " << ms << ","; };
        auto w = [&](int l, const char* n) { return f32(blk_(l, n)); }; auto matrix = [&](const char* n, ActD x, float* y) { return [=, this](int l) { mat<T>(blk_(l, n), x, y); }; };
        part("2x fold", 2, [&](int l) { for (const char* n : {"hc_attn_norm.weight", "hc_ffn_norm.weight"}) q4::fold_norm(q, T, X, Y1, Y2, LO, w(l, n), C::EPS, HX, XN); }); part("2x down", 2, [&](int l) { for (const char* n : {"hc_attn_down_inject.weight", "hc_ffn_down_inject.weight"}) mat<T>(blk_(l, n), HX, LO); });
        part("2x silu", 2, [&](int) { for (int i = 0; i < 2; i++) q4::low_in(q, T, LO, q4::LO, HL); }); part("2x up", 2, [&](int l) { for (const char* n : {"hc_attn_up.weight", "hc_ffn_up.weight"}) mat<T>(blk_(l, n), HL, GT); }); part("2x mix", 2, [&](int) { for (int i = 0; i < 2; i++) q4::mix_out(q, T, XN, GT, {TA, WIDE ? ActK{} : A, {}, NF}); });
        part("qkv", 0, matrix("attn_qkv.weight", TA, QK)); part("z", 0, matrix("attn_gate.weight", TA, Z)); part("rates", 0, [&](int l) { tern_rates<E, T>(q, w(l, "ssm_alpha.weight"), w(l, "ssm_beta.weight"), C::V_HEADS, NF, AL, BE); });
        part("recurrent", 0, [&](int l) { gdn_conv<C::STATE, C::K_HEADS, C::V_HEADS, T>(q, QK, hist(l), w(l, "ssm_conv1d.weight"), proj(l), C::EPS, win); gdn_state<C::STATE, C::K_HEADS, C::V_HEADS, T, BY_KEY>(q, proj(l), AL, w(l, "ssm_dt.bias"), w(l, "ssm_a"), BE, alpha_beta(l), state(l), O, win); tern_gdn_out<C::STATE, C::K_HEADS, C::V_HEADS, false, true>(q, O, Z, w(l, "ssm_norm.weight"), C::EPS, GO, T); });
        part("out", 2, [&](int l) { plain(q, T, GO, nullptr, TO); mat<T>(blk_(l, recurrent(l) ? "ssm_out.weight" : "attn_output.weight"), TO, Y1); }); part("q, k, v", 1, [&](int l) { mat<T>(blk_(l, "attn_q.weight"), TA, QG); mat<T>(blk_(l, "attn_k.weight"), TA, KI); mat<T>(blk_(l, "attn_v.weight"), TA, VI); });
        part("block keys", 1, [&](int l) { mat<T>(blk_(l, "indexer.k_proj.weight"), TA, RK); q4::raw_store(q, T, RK, st, raws[l]); q4::pool(q, T, st, raws[l], w(l, "indexer.k_norm.weight"), C::EPS, keys[l]); });
        if (some) { float* qs = KQ + size_t(T) * q4::IH * q4::ID; part("score", 1, [&](int l) { mat<T>(blk_(l, "indexer.q_proj.weight"), TA, KQ); q4::queries(q, T, st, KQ, w(l, "indexer.q_norm.weight"), C::EPS, qs); q4::score(q, T, st, qs, keys[l], blocks, SC); }); part("select", 1, [&](int) { q4::select(q, T, st, SC, blocks, PICK, PICKS, nullptr, 0); }); parts = (q4::LIST + 3) / 4; }
        part("attention", 1, [&](int l) { with_kv(l, [&]<KvQ K, KvQ V> { attn_prepare<C::HEAD_DIM, C::HEADS, C::KV_HEADS, C::ROPE_DIM, K, V, T>(q, QG, KI, VI, w(l, "attn_q_norm.weight"), w(l, "attn_k_norm.weight"), C::EPS, st, QI, QS, kcs[l], vcs[l]); if (some) q4::attn_listed<C::HEAD_DIM, C::HEADS, C::KV_HEADS, K, V, T>(q, QI, QS, kcs[l], vcs[l], st, PICK, PICKS, parts, PM, PS, PV); else attn_score<C::HEAD_DIM, C::HEADS, C::KV_HEADS, K, V, T>(q, QI, QS, kcs[l], vcs[l], st, parts, runs, PM, PS, PV); attn_out<C::HEAD_DIM, C::HEADS, V, T, float*>(q, QG, st, parts, runs, PM, PS, PV, GO, some ? PICKS : nullptr); }); });
        part("route", 2, [&](int l) { const float* r = w(l, "ffn_gate_inp.weight"); if constexpr (WIDE) b4a::wide::route_mv<E, T>(q, r, C::EXPERTS, NF, LG); else if constexpr (T == 1) float_mv<float, E, 16>(q, r, C::EXPERTS, NF, LG); else float_mv_n<E, 16, T>(q, r, C::EXPERTS, NF, LG); route<C::EXPERTS, C::EXPERTS_USED, T>(q, LG, IDS, WT, USES + l * C::EXPERTS); }); part("experts", 2, [&](int l) { experts<T>(l); }); part("head", 2, [&](int l) { if (!l) kernels<T>(Head, 0, 0); });
        part("shared expert", 2, [&](int l) { mat<T>(blk_(l, "ffn_gate_shexp.weight"), TA, G5); mat<T>(blk_(l, "ffn_up_shexp.weight"), TA, U5); q4::shared_act(q, T, G5, U5, w(l, "ffn_gate_inp_shexp.weight"), NF, TD); mat<T>(blk_(l, "ffn_down_shexp.weight"), TD, Y2); });
        o << " together " << all << " ms"; { const double s = Model::secs(); for (int i = 0; i < 10; i++) launch(Body, T); q.wait_and_throw(); o << "; whole passes in a row " << (Model::secs() - s) * 100 << " ms"; double alone = 0; for (int i = 0; i < 10; i++) { const double a = Model::secs(); launch(Body, T); q.wait_and_throw(); alone += Model::secs() - a; } o << ", one by one " << alone * 100 << " ms"; } return o.str();
    }
    void remember(const int* t, int n) { for (int i = std::max(0, n - 2); i < n; i++) { past[0] = past[1]; past[1] = std::max(t[i], -1) < 0 ? C::VOCAB : t[i]; } }  // VOCAB stands for an image row

    // x holds the residual stream; what a layer adds to it waits in Y1 and Y2 until the next norm folds it in.
    template <int T> void layer(int l, float* x, bool first, const Win* win, int parts, int runs) {
        const auto* st = win->s; add_norm_quant<E, T>(q, x, first ? nullptr : Y1, first ? nullptr : Y2, f32(blk_(l, "attn_norm.weight")), C::EPS, A, nullptr);
        if (recurrent(l)) {
            dense<T>(blk_(l, "attn_qkv.weight"), A, QK); dense<T>(blk_(l, "attn_gate.weight"), A, Z); dense<T>(blk_(l, "ssm_alpha.weight"), A, AL); dense<T>(blk_(l, "ssm_beta.weight"), A, BE);
            if (crew_n) recurrent_rows<T>(l, f32(blk_(l, "ssm_conv1d.weight")), f32(blk_(l, "ssm_dt.bias")), f32(blk_(l, "ssm_a"))); else {
            gdn_conv<C::STATE, C::K_HEADS, C::V_HEADS, T>(q, QK, hist(l), f32(blk_(l, "ssm_conv1d.weight")), proj(l), C::EPS, win);
            gdn_state<C::STATE, C::K_HEADS, C::V_HEADS, T, BY_KEY>(q, proj(l), AL, f32(blk_(l, "ssm_dt.bias")), f32(blk_(l, "ssm_a")), BE, alpha_beta(l), state(l), O, win); }
            gdn_out<C::STATE, C::V_HEADS, T>(q, O, Z, f32(blk_(l, "ssm_norm.weight")), C::EPS, AO); dense<T>(blk_(l, "ssm_out.weight"), AO, Y1);
        } else {
            dense<T>(blk_(l, "attn_q.weight"), A, QG); dense<T>(blk_(l, "attn_k.weight"), A, KI); dense<T>(blk_(l, "attn_v.weight"), A, VI);
            auto run = [&]<KvQ K, KvQ V> {
                attn_prepare<C::HEAD_DIM, C::HEADS, C::KV_HEADS, C::ROPE_DIM, K, V, T>(q, QG, KI, VI, f32(blk_(l, "attn_q_norm.weight")), f32(blk_(l, "attn_k_norm.weight")), C::EPS, st, QI, QS, kcs[l], vcs[l]);
                answer<K, V, T>(l, st, parts, runs, AO); };
            if (crew_n) attention_rows(l, f32(blk_(l, "attn_q_norm.weight")), f32(blk_(l, "attn_k_norm.weight")), AO); else [&]<size_t... I>(std::index_sequence<I...>) { (void)((kKvPairs[I].k == kcs[l].fmt && kKvPairs[I].v == vcs[l].fmt && (run.template operator()<kKvPairs[I].k, kKvPairs[I].v>(), true)) || ...); }(std::make_index_sequence<std::size(kKvPairs)>{});
            dense<T>(blk_(l, "attn_output.weight"), AO, Y1);
        }
        add_norm_quant<E, T>(q, x, Y1, nullptr, f32(blk_(l, "post_attention_norm.weight")), C::EPS, A, NF); const float* router = f32(blk_(l, "ffn_gate_inp.weight"));
        with_count(l, [&]<int X_> { if constexpr (T == 1) float_mv<float, E, 16>(q, router, X_, NF, LG); else float_mv_n<E, 16, T>(q, router, X_, NF, LG); unwant<X_>(l, LG, T); route<X_, C::EXPERTS_USED, T>(q, LG, IDS, WT, USES + l * C::EXPERTS); }); if (gaps) share_out(l, T); experts<T>(l);
        dense<T>(blk_(l, "ffn_gate_shexp.weight"), A, G5); dense<T>(blk_(l, "ffn_up_shexp.weight"), A, U5); gated_act<C::FF, E, T>(q, G5, U5, f32(blk_(l, "ffn_gate_inp_shexp.weight")), NF, AS); dense<T>(blk_(l, "ffn_down_shexp.weight"), AS, Y2); if (gaps) share_in(l, T);
    }
    std::string mtp(const char* n) const { return blk_(C::LAYERS, n); }
    // Qwen4's MTP layer for T tokens: each token's embedding (EMB) with the streams h of the token before it, through blk.<LAYERS> and
    // its own stream mixer to the main head. Leaves its streams in MX and its guesses in NEXT.
    static bool hnorm_each() { static const bool v = [] { const char* s = std::getenv("B4A_MTP_HNORM"); return !s || std::string(s) != "all"; }(); return v; }
    template <int T> void mtp_hyper(const float* h, int parts, int runs) {
        if constexpr (TERN) throw std::logic_error("no draft layer"); else {
            constexpr int K = 2 * E; auto row = [&](int i) { return ActD{HE.q + size_t(i) * K, HE.d + size_t(i) * (K / 128), HE.s + size_t(i) * (K / 16)}; }; const std::string eh = mtp("nextn.eh_proj.weight");
            q4::mtp_in(q, T, EMB, h, f32(mtp("nextn.enorm.weight")), f32(mtp("nextn.hnorm.weight")), hnorm_each(), C::EPS, HE);
            if constexpr (T == 1) mat<4>(eh, HE, MX); else for (int i = 0; i < T * q4::S; i += 8) mat<8>(eh, row(i), MX + size_t(i) * E);
            std::swap(X, MX); try { layer_h<T>(C::LAYERS, MWIN, parts, runs); mix<T>(mtp("nextn.hc_head"), *this, T, X, Y1, Y2, LO, {TA, {}, {}, nullptr}); } catch (...) { std::swap(X, MX); throw; } std::swap(X, MX);
            if (sub_head) {  // only the tokens of draft_vocab.bin: a smaller read, mapped back to token ids
                const int n = sub_n; mixed_at("output.weight", [&](auto k, const uint8_t*, int K, int, const void* tab) { mixed_mv<decltype(k)::F, T>(q, sub_head, n, K, mixed_split(K, n), TA, LOGIT, tab); });
                for (int t = 0; t < T; t++) argmax(q, LOGIT + size_t(t) * n, n, TMP, NEXT + t); const int* mp = sub_map; int* nx = NEXT; q.parallel_for(sycl::range<1>(T), [=](sycl::id<1> i) { nx[i] = mp[nx[i]]; }); }
            else { mat<T>("output.weight", TA, LOGIT); for (int t = 0; t < T; t++) argmax(q, LOGIT + size_t(t) * C::VOCAB, C::VOCAB, TMP, NEXT + t); } }
    }
    // The MTP head over the tokens of a list such as Strata's draft_vocab.bin, named by B4A_DRAFT_VOCAB. Off by default: with its
    // 106,299 tokens a guess took 1.98 ms instead of 2.64, but fewer guesses were right and the speed did not change (results-qwen4).
    uint8_t* sub_head = nullptr; int* sub_map = nullptr; int sub_n = 0;
    void make_sub_head(const std::string& model) {
        if constexpr (HYPER && !TERN) {
            if (!m.side) return; std::string path; const char* e = std::getenv("B4A_DRAFT_VOCAB"); namespace fs = std::filesystem;
            if (!e || !*e || std::string(e) == "none" || std::string(e) == "0") return; path = e; (void)model; (void)sizeof(fs::path);
            if (path.empty()) return; std::vector<int> ids; { std::ifstream v(path, std::ios::binary); if (!v) throw std::runtime_error(path + ": cannot be read"); for (int32_t id; v.read(reinterpret_cast<char*>(&id), 4);) if (id >= 0 && id < C::VOCAB) ids.push_back(id); }
            std::sort(ids.begin(), ids.end()); ids.erase(std::unique(ids.begin(), ids.end()), ids.end()); if (ids.empty() || int(ids.size()) >= C::VOCAB) return;
            const auto& d = m.dense.at("output.weight"); if (!d.mixed || d.as_q8 || d.row0 || d.dims[1] != uint64_t(C::VOCAB)) { std::fprintf(stderr, "[%s] MTP head: %s not used, the head is not a whole packed matrix\n", C::name, path.c_str()); return; } const Tensor& tt = d.from->at("output.weight"); const size_t rb = tt.bytes / C::VOCAB; constexpr int K = E;
            bool done = false; pick(typename C::Mixed{}, [&](auto k) { return uint32_t(MTr<decltype(k)::F>::type) == d.type; }, [&](auto k) { constexpr MFmt F = decltype(k)::F;
                const int n = int(ids.size()); std::vector<uint8_t> packed(m_bytes<F>(n, K), 0), raw; constexpr int CH = 8192; size_t at = 0;
                for (int r0 = 0; r0 < C::VOCAB && at < ids.size(); r0 += CH) { const int rows = std::min(CH, C::VOCAB - r0); if (ids[at] >= r0 + rows) continue; raw.resize(rows * rb); d.from->read(tt.offset + size_t(r0) * rb, raw.data(), raw.size());
                    for (; at < ids.size() && ids[at] < r0 + rows; at++) for (int u = 0; u < K / 256; u++) m_pack<F>(raw.data() + size_t(ids[at] - r0) * rb + size_t(u) * MTr<F>::src, packed.data() + (size_t(at / 16) * (K / 256) + u) * m_unit<F>(), int(at % 16)); }
                sub_head = sycl::malloc_device<uint8_t>(packed.size(), q); sub_map = sycl::malloc_device<int>(n, q); if (!sub_head || !sub_map) { if (sub_head) sycl::free(sub_head, q); if (sub_map) sycl::free(sub_map, q); sub_head = nullptr; sub_map = nullptr; return; }
                q.memcpy(sub_head, packed.data(), packed.size()); q.memcpy(sub_map, ids.data(), size_t(n) * 4).wait_and_throw(); sub_n = n; done = true; });
            if (!done) std::fprintf(stderr, "[%s] MTP head: %s not used (no kernel for the head's format, or no VRAM)\n", C::name, path.c_str());
            if (done) std::fprintf(stderr, "[%s] MTP head: %d of %d tokens (%s)\n", C::name, sub_n, C::VOCAB, path.c_str());
        }
    }
    // Fills the MTP layer's cache for a slice of a prompt: row i pairs token i's final streams with token i + 1's embedding, rotated for
    // i + 1. The last row waits for the next token, which catch_up() brings.
    void mtp_fill(const int* t, int n) {
        constexpr int R = q4::R; for (int s = 0; s < n; s += SLICE) { const int k = std::min(SLICE, n - s); q4::fold_norm(q, k, b.PX + size_t(s) * R, b.Y1 + size_t(s) * E, b.Y2 + size_t(s) * E, b.LO + size_t(s) * q4::LO, nullptr, C::EPS, {}, nullptr); }
        q.memcpy(X, b.PX + size_t(n - 1) * R, R * 4); if (n > 1) q.memcpy(b.Y1, host_px + E, size_t(n - 1) * E * 4); q.wait_and_throw();
        for (int i = 0; i < n; i++) if (where) fill_step(host_st[i], pos - base + i, where + std::min(i + 1, n - 1) * 3); else fill_step(host_st[i], pos - base + i, rope_pos + i + 1);
        q.memcpy(b.ST, host_st, size_t(n) * sizeof(*host_st)); const std::string eh = mtp("nextn.eh_proj.weight");
        for (int s = 0; s < n; s += SLICE) { const int k = std::min(SLICE, n - s); q4::mtp_in(q, k, b.Y1 + size_t(s) * E, b.PX + size_t(s) * R, f32(mtp("nextn.enorm.weight")), f32(mtp("nextn.hnorm.weight")), hnorm_each(), C::EPS, b.HE); mat_b(eh, b.HE, k * q4::S, b.PX + size_t(s) * R); }
        layer_hb(C::LAYERS, n, true); prev.n = 1; prev.pos = pos + n - 1; prev.rope = rope_pos + n - 1; prev.t[0] = t[n - 1];
    }
    template <int T> void kernels(Kind k, int parts, int runs) {
        if constexpr (HYPER) {
            if (k == Body) { if (piece_lo == 0) q4::spread(q, T, EMB, X); if (loop) looped<T>(WIN, parts, runs); else for (int l = piece_lo; l < piece_hi; l++) layer_h<T>(l, WIN, parts, runs); if (piece_hi == C::LAYERS) mix<T>("output_hc", *this, T, X, Y1, Y2, LO, {TA, {}, {}, nullptr}); }
            else if (k == Head) { mat<T>("output.weight", TA, LOGIT); for (int t = 0; t < T; t++) argmax(q, LOGIT + size_t(t) * C::VOCAB, C::VOCAB, TMP, NEXT + t); } else mtp_hyper<T>(k == MtpMain ? X : MH, parts, runs); return; } else {
        if constexpr (!MOE) {
            if (k == Body) { for (int l = 0; l < C::LAYERS; l++) layer_t<T>(l, X, l == 0, WIN, parts, runs); norm(q, T, X, Y1, f32("output_norm.weight"), sign<E>(), C::EPS, TA, nullptr); }
            else if (k == Head) { mat<T>("output.weight", TA, LOGIT); for (int t = 0; t < T; t++) argmax(q, LOGIT + size_t(t) * C::VOCAB, C::VOCAB, TMP, NEXT + t); } else throw std::logic_error("no draft layer"); }
        else if (k == Body) { for (int l = 0; l < C::LAYERS; l++) layer<T>(l, X, l == 0, WIN, parts, runs); add_norm_quant<E, T>(q, X, Y1, Y2, f32("output_norm.weight"), C::EPS, A, nullptr); }
        else if (k == Head) { dense<T>("output.weight", A, LOGIT); for (int t = 0; t < T; t++) argmax(q, LOGIT + size_t(t) * C::VOCAB, C::VOCAB, TMP, NEXT + t); }
        else if (k == MtpHead) { add_norm_quant<E, 1>(q, X, nullptr, nullptr, f32(mtp("nextn.shared_head_norm.weight")), C::EPS, A, nullptr); kernels<1>(Head, parts, runs); }
        else {  // X: hidden states of the tokens before. EMB: embeddings. Leaves its own hidden states in MX.
            mtp_input<E, T>(q, EMB, X, f32(mtp("nextn.enorm.weight")), f32(mtp("nextn.hnorm.weight")), f32(k == MtpMain ? std::string("output_norm.weight") : mtp("nextn.shared_head_norm.weight")), C::EPS, AO);
            dense<T>(mtp("nextn.eh_proj.weight"), AO, MX); layer<T>(C::LAYERS, MX, true, MWIN, parts, runs); add_norm_quant<E, T>(q, MX, Y1, Y2, f32(mtp("nextn.shared_head_norm.weight")), C::EPS, A, nullptr); } }
    }
    // A dense pass costs almost the same for 8 tokens as for 1, so there only 1, 2, 4 and 8 are built. The same for Qwen4.
    static constexpr bool STEPS = !MOE || HYPER; static int pass_size(int n) { return !STEPS || n < 3 ? n : n <= 4 ? 4 : 8; }
    void kernels(Kind k, int T, int parts, int runs) { if constexpr (STEPS) { T == 1 ? kernels<1>(k, parts, runs) : T == 2 ? kernels<2>(k, parts, runs) : T == 4 ? kernels<4>(k, parts, runs) : kernels<8>(k, parts, runs); } else T == 1 ? kernels<1>(k, parts, runs) : T == 2 ? kernels<2>(k, parts, runs) : T == 3 ? kernels<3>(k, parts, runs) : kernels<4>(k, parts, runs); }

    // ---- Reading a prompt: hundreds of tokens per pass, always a multiple of 32, all of them real.
    void lap(const char* name) { if (!prof) return; q.wait_and_throw(); const double t = Model::secs(); if (name) laps[name] += t - lap_at; lap_at = t; }
    void dense_b(const std::string& n, ActB x, int T, float* y) {
        auto& d = m.dense.at(n); const bool ok = pick(typename C::Dense{}, [&](auto k) { using D = decltype(k); return D::N < C::VOCAB && (D::K == 512 || D::K == 2048 || D::K == 4096) && ggml_type(D::F) == d.type && uint64_t(D::K) == d.dims[0] && uint64_t(D::N) == d.dims[1]; },
            [&](auto k) { using D = decltype(k); if constexpr (D::N < C::VOCAB && (D::K == 512 || D::K == 2048 || D::K == 4096)) dense_batch<D::F, D::K>(q, d.ptr, D::N, x, T, y, pairs); });
        if (!ok) throw std::runtime_error(n + ": no prompt kernel for it");
    }
    uint8_t* bulk_port = nullptr;
    // The same for wide experts. Entries come in jobs of 16.
    void experts_w(int l, int n) { if constexpr (WIDE) {
        constexpr int U = C::EXPERTS_USED; auto& L = m.moe[l]; q.memcpy(host_ids, b.IDS, size_t(n) * U * 4).wait_and_throw(); lap("5 route"); auto* jobs = reinterpret_cast<b4a::wide::Job*>(host_job); static_assert(sizeof(b4a::wide::Job) == sizeof(Job));
        std::vector<int> count(L.count), start(L.count), order; for (int i = 0; i < n * U; i++) count[host_ids[i]]++;
        std::vector<const uint8_t*> at(L.ptr.begin(), L.ptr.end()); std::vector<uint8_t> local(L.vram); for (size_t i = 0; i < m.lodging; i++) if (m.layer_of(m.lodgers[i].id) == l) { at[m.in_layer(m.lodgers[i].id)] = m.lodgers[i].at; local[m.in_layer(m.lodgers[i].id)] = 1; }
        if (m.fetching) for (int e = 0; e < L.count; e++) { at[e] = m.where(l * C::EXPERTS + e); local[e] = at[e] != nullptr; }
        for (int remote = 0; remote < 2; remote++) for (int e = 0; e < L.count; e++) if (count[e] && local[e] != remote) order.push_back(e);
        int total = 0; for (int e : order) { start[e] = total; total += (count[e] + 15) & ~15; } { auto next = start; for (int i = 0; i < n * U; i++) host_ent[next[host_ids[i]]++] = uint32_t(i); for (int e : order) for (; next[e] & 15; next[e]++) { host_ent[next[e]] = host_ent[next[e] - 1]; count[e]++; } }
        q.memcpy(b.ENT, host_ent, size_t(total) * 4); b4a::wide::collect<E, U>(q, b.ENT, total, b.WA, b.WE); const int cap = int(STAGE / L.blob / (m.fetching ? 2 : 1)); int nj = 0, half_n = 0; sycl::event used[2];
        // Fetched experts come in two halves of the staging area: one is filled, by threads and the copy engine, while the GPU works on the other.
        for (size_t i = 0; i < order.size();) { const int j0 = nj, e0 = start[order[i]]; int staged = 0, e1 = e0; const int side = half_n % 2; std::vector<std::pair<int, uint8_t*>> bring;
            for (; i < order.size(); i++) { const int e = order[i]; const uint8_t* p = at[e]; if (!local[e]) { if (staged == cap) break; uint8_t* s = b.STG + size_t(m.fetching ? side * cap + staged : staged) * L.blob; staged++; if (m.fetching) bring.push_back({e, s}); else q.memcpy(s, p, L.blob); p = s; copied_n++; } for (int k = 0; k < count[e]; k += 16) jobs[nj++] = {p, start[e] + k, 0}; e1 = start[e] + count[e]; }
            if (!bring.empty()) { used[side].wait_and_throw(); std::vector<int> slow; std::vector<sycl::event> come; const int P = int(bring.size()); for (int x = 0; x < P; x++) if (L.tier[bring[x].first] == ExpertLayer::Pinned) come.push_back(m.bring_in(bring[x].second, L.home[bring[x].first], L.blob)); else if (m.straight(l * C::EXPERTS + bring[x].first)) come.push_back(q.memcpy(bring[x].second, L.home[bring[x].first], L.blob)); else slow.push_back(x);
                if (!slow.empty() && !bulk_port) bulk_port = m.template pin<uint8_t>(STAGE); auto from = [&](int x) { return bulk_port + size_t(side * cap + x) * L.blob; }; parallel_for(int(slow.size()), [&](int x) { m.lift(l * C::EXPERTS + bring[slow[x]].first, from(slow[x])); }, 8); for (int x : slow) come.push_back(m.bring_in(bring[x].second, from(x), L.blob)); q.ext_oneapi_submit_barrier(come); half_n++; }
            auto* J = reinterpret_cast<b4a::wide::Job*>(b.JOB) + j0; const int k = nj - j0; q.memcpy(J, jobs + j0, size_t(k) * sizeof(Job)); lap("6 copy experts");
            const bool x = pick(typename C::WideGateUp{}, [&](auto f) { return uint32_t(MTr<decltype(f)::F>::type) == L.gu_type; }, [&](auto f) { b4a::wide::gate_up_batch<decltype(f)::F, E, C::FF>(q, J, k, L.up_off, b.WE, b.HF, grids.at(L.gu_type)); }); lap("7 gate/up"); b4a::wide::quant_batch<C::FF>(q, b.HF, e0, e1, b.WH);
            const bool y = pick(typename C::WideDown{}, [&](auto f) { return uint32_t(decltype(f)::D) == L.dn_type; }, [&](auto f) { b4a::wide::down_batch<decltype(f)::D, E, C::FF>(q, J, k, b.ENT, b.WT, L.dn_off, b.WH, b.YE, pairs); });
            if (!x || !y) throw std::runtime_error("layer " + std::to_string(l) + ": no prompt kernel for its experts"); if (!bring.empty()) used[side] = q.ext_oneapi_submit_barrier(); lap("8 down"); }
        b4a::wide::sum_batch<E, U>(q, b.YE, n, b.Y1); lap("9 the rest"); } }
    // The same for Strata's Qwen4: its experts have four formats, each with kernels of its own, so those of a format come together.
    void experts_c(int l, int n) { if constexpr (COMPACT) {
        constexpr int U = C::EXPERTS_USED; if (l >= C::LAYERS) throw std::logic_error("the MTP layer's experts have no prompt kernels here"); auto& L = m.moe[l]; compact::input(q, n, b.NF, b.WA); q.memcpy(host_ids, b.IDS, size_t(n) * U * 4).wait_and_throw(); lap("5 route"); auto* jobs = reinterpret_cast<b4a::wide::Job*>(host_job); const void* tab = grids.at(1007);
        std::vector<int> count(L.count), start(L.count), order; for (int i = 0; i < n * U; i++) count[host_ids[i]]++;
        std::vector<const uint8_t*> at(L.ptr.begin(), L.ptr.end()); std::vector<uint8_t> local(L.vram); for (size_t i = 0; i < m.lodging; i++) if (m.layer_of(m.lodgers[i].id) == l) { at[m.in_layer(m.lodgers[i].id)] = m.lodgers[i].at; local[m.in_layer(m.lodgers[i].id)] = 1; }
        for (int k = 0; k < 4; k++) for (int remote = 0; remote < 2; remote++) for (int e = 0; e < L.count; e++) if (count[e] && L.mix[e] == k && local[e] != remote) order.push_back(e);
        int total = 0; for (int e : order) { start[e] = total; total += (count[e] + 15) & ~15; } { auto next = start; for (int i = 0; i < n * U; i++) host_ent[next[host_ids[i]]++] = uint32_t(i); for (int e : order) for (; next[e] & 15; next[e]++) { host_ent[next[e]] = host_ent[next[e] - 1]; count[e]++; } }
        q.memcpy(b.ENT, host_ent, size_t(total) * 4); b4a::wide::collect<E, U>(q, b.ENT, total, b.WA, b.WE); const int cap = int(STAGE / L.blob); int nj = 0;
        for (size_t i = 0; i < order.size();) { const int j0 = nj, kind = L.mix[order[i]]; int staged = 0;
            for (; i < order.size() && L.mix[order[i]] == kind; i++) { const int e = order[i]; const uint8_t* p = at[e]; if (!local[e]) { if (staged == cap) break; uint8_t* s = b.STG + size_t(staged++) * L.blob; q.memcpy(s, p, m.size_of(l * C::EXPERTS + e)); p = s; copied_n++; } for (int k = 0; k < count[e]; k += 16) jobs[nj++] = {p + compact::SCALES, start[e] + k, 0}; }
            auto* J = reinterpret_cast<b4a::wide::Job*>(b.JOB) + j0; const int k = nj - j0; q.memcpy(J, jobs + j0, size_t(k) * sizeof(Job)); lap("6 copy experts");
            compact::with_kind(kind, [&]<MFmt A, MFmt B> { b4a::wide::gate_up_batch<A, E, C::FF>(q, J, k, 32 * 8 * size_t(m_unit<A>()), b.WE, b.HF, tab); lap("7 gate/up"); compact::between(q, J, k, b.HF, b.WH); compact::down_batch<B>(q, J, k, b.ENT, b.WT, compact::down_at<A>() - compact::SCALES, b.WH, b.YE, tab); lap("8 down"); }); }
        sum_batch<C::EXPERTS_USED>(q, b.YE, n, b.Y1); lap("9 the rest"); } }
    // Groups the batch's choices by expert, so each expert's weights are read once. Those in system RAM are first copied to a staging area, some at a time.
    void experts_b(int l, int n) {
        constexpr int U = C::EXPERTS_USED; auto& L = m.moe[l]; if constexpr (FOLDS) if (L.folded) fold<E>(q, b.NF, 0, n, FS[0], b.A); q.memcpy(host_ids, b.IDS, size_t(n) * U * 4).wait_and_throw(); lap("5 route");
        std::vector<int> count(L.count), start(L.count), order; for (int i = 0; i < n * U; i++) count[host_ids[i]]++;
        std::vector<const uint8_t*> at(L.ptr.begin(), L.ptr.end()); std::vector<uint8_t> local(L.vram); for (size_t i = 0; i < m.lodging; i++) if (m.layer_of(m.lodgers[i].id) == l) { at[m.in_layer(m.lodgers[i].id)] = m.lodgers[i].at; local[m.in_layer(m.lodgers[i].id)] = 1; }
        for (int remote = 0; remote < 2; remote++) for (int e = 0; e < L.count; e++) if (count[e] && local[e] != remote) order.push_back(e);
        int total = 0; for (int e : order) { start[e] = total; total += (count[e] + 7) & ~7; } { auto next = start; for (int i = 0; i < n * U; i++) host_ent[next[host_ids[i]]++] = uint32_t(i); for (int e : order) for (; next[e] & 7; next[e]++) { host_ent[next[e]] = host_ent[next[e] - 1]; count[e]++; } }
        q.memcpy(b.ENT, host_ent, size_t(total) * 4); collect<C::EXPERTS_USED>(q, b.ENT, total, b.A, b.AE); const int cap = int(STAGE / L.blob); auto is = [](uint32_t t) { return [t](auto f) { return ggml_type(decltype(f)::F) == t; }; }; int nj = 0;
        for (size_t i = 0; i < order.size();) { const int j0 = nj, e0 = start[order[i]]; int staged = 0, e1 = e0;
            for (; i < order.size(); i++) { const int e = order[i]; const uint8_t* p = at[e]; if (!local[e]) { if (staged == cap) break; uint8_t* s = b.STG + size_t(staged++) * L.blob; q.memcpy(s, p, L.blob); p = s; copied_n++; } for (int k = 0; k < count[e]; k += kJob) host_job[nj++] = {p, start[e] + k, std::min(kJob, count[e] - k)}; e1 = start[e] + count[e]; }
            Job* J = b.JOB + j0; const int k = nj - j0; q.memcpy(J, host_job + j0, size_t(k) * sizeof(Job)); lap("6 copy experts"); bool x, y;
            if (L.kind == ExpertLayer::IQ) { x = pick(typename C::GateUpIQ{}, is(L.gu_type), [&](auto f) { gate_up_batch<decltype(f)::F>(q, J, k, b.AE, b.HF, grids.at(L.gu_type)); }); lap("7 gate/up"); if (FOLDS && L.folded) { if constexpr (FOLDS) fold<C::FF>(q, b.HF, e0, e1, FS[1], b.H); } else quant_batch(q, b.HF, e0, e1, b.H);
                y = pick(typename C::DownIQ{}, is(L.dn_type), [&](auto f) { down_batch<decltype(f)::F>(q, J, k, b.ENT, b.WT, L.dn_off, b.H, b.YE, grids.at(L.dn_type)); }); }
            else { x = pick(typename C::GateUpK{}, is(L.gu_type), [&](auto f) { gate_up_batch<decltype(f)::F>(q, J, k, b.AE, b.HF, pairs); }); lap("7 gate/up"); quant_batch(q, b.HF, e0, e1, b.H);
                y = pick(typename C::DownK{}, is(L.dn_type), [&](auto f) { down_batch<decltype(f)::F>(q, J, k, b.ENT, b.WT, L.dn_off, b.H, b.YE, pairs); }); }
            if (!x || !y) throw std::runtime_error("layer " + std::to_string(l) + ": no prompt kernel for its experts"); lap("8 down"); }
        sum_batch<C::EXPERTS_USED>(q, b.YE, n, b.Y1); lap("9 the rest");
    }
    void layer_b(int l, float* x, bool first, int n, bool keys_only) {
        auto w = [&](const char* s) { return f32(blk_(l, s)); }; add_norm_quant<E, 1>(q, x, first ? nullptr : b.Y1, first ? nullptr : b.Y2, w("attn_norm.weight"), C::EPS, b.A, nullptr, n); lap("9 the rest");
        for (int s = 0; s < n; s += SLICE) { const int k = std::min(SLICE, n - s); const ActB A = b.A.at(s, E); float* y = b.Y1 + size_t(s) * E; const auto* st = b.ST + s;
            if (recurrent(l)) {
                dense_b(blk_(l, "attn_qkv.weight"), A, k, b.QK); dense_b(blk_(l, "attn_gate.weight"), A, k, b.Z); dense_b(blk_(l, "ssm_alpha.weight"), A, k, b.AL); dense_b(blk_(l, "ssm_beta.weight"), A, k, b.BE); lap("1 dense");
                gdn_conv_batch<C::STATE, C::K_HEADS, C::V_HEADS>(q, b.QK, hist(l), w("ssm_conv1d.weight"), b.PJ, k, C::EPS); gdn_rates(q, b.AL, b.BE, w("ssm_dt.bias"), w("ssm_a"), C::V_HEADS, k); gdn_state_batch<C::STATE, C::K_HEADS, C::V_HEADS, BY_KEY>(q, b.PJ, b.AL, b.BE, state(l), b.O, k);
                q.memcpy(hist(l), b.QK + size_t(k - 3) * QKV, size_t(3) * QKV * 4); gdn_out<C::STATE, C::V_HEADS, 1>(q, b.O, b.Z, w("ssm_norm.weight"), C::EPS, b.AO, k); lap("2 recurrent"); dense_b(blk_(l, "ssm_out.weight"), b.AO, k, y); lap("1 dense");
            } else {
                float *ki = b.Z, *vi = b.Z + size_t(k) * KV; if (!keys_only) dense_b(blk_(l, "attn_q.weight"), A, k, b.QK); dense_b(blk_(l, "attn_k.weight"), A, k, ki); dense_b(blk_(l, "attn_v.weight"), A, k, vi); lap("1 dense");
                auto run = [&]<KvQ K, KvQ V> {
                    attn_prepare_batch<C::HEAD_DIM, C::HEADS, C::KV_HEADS, C::ROPE_DIM, K, V>(q, b.QK, ki, vi, w("attn_q_norm.weight"), w("attn_k_norm.weight"), C::EPS, st, b.QI, b.QS, kcs[l], vcs[l], k, keys_only); if (keys_only) return; attend_b<K, V>(l, s, k);
                    attn_out_batch<C::HEAD_DIM, C::HEADS, V>(q, b.QK, b.O, k, b.AO); };
                [&]<size_t... I>(std::index_sequence<I...>) { (void)((kKvPairs[I].k == kcs[l].fmt && kKvPairs[I].v == vcs[l].fmt && (run.template operator()<kKvPairs[I].k, kKvPairs[I].v>(), true)) || ...); }(std::make_index_sequence<std::size(kKvPairs)>{}); lap("3 attention");
                if (!keys_only) { dense_b(blk_(l, "attn_output.weight"), b.AO, k, y); lap("1 dense"); }
            } }
        if (keys_only) return;
        add_norm_quant<E, 1>(q, x, b.Y1, nullptr, w("post_attention_norm.weight"), C::EPS, b.A, b.NF, n); lap("9 the rest"); float_batch<E>(q, w("ffn_gate_inp.weight"), C::EXPERTS, b.NF, n, b.LG); unwant<C::EXPERTS>(l, b.LG, n); route<C::EXPERTS, C::EXPERTS_USED, 1>(q, b.LG, b.IDS, b.WT, USES + l * C::EXPERTS, n);
        experts_b(l, n); dense_b(blk_(l, "ffn_gate_shexp.weight"), b.A, n, b.G5); dense_b(blk_(l, "ffn_up_shexp.weight"), b.A, n, b.U5); gated_act<C::FF, E, 1>(q, b.G5, b.U5, w("ffn_gate_inp_shexp.weight"), b.NF, b.AS, n); dense_b(blk_(l, "ffn_down_shexp.weight"), b.AS, n, b.Y2); lap("1 dense");
    }
    void bulk(const int* t, int n) {
        if (pos + n > ctx) throw std::runtime_error("the context is full (" + std::to_string(ctx) + " tokens)"); q.wait_and_throw(); const double t0 = Model::secs(); lap(nullptr); rooms(pos + n); flush();
        const bool joined = prev.n == 1; if (m.side && prev.n > (HYPER ? 0 : 1)) { prepare(prev.pos + prev.n - base); catch_up(t[0]); } if (rq && pos + n - base > cells) rebase(packed_at(pos));
        if (accepted) {  // apply what the last pass left pending, so that the recurrent state is up to date
            upload(t, 1, pos, rope_pos, host_x, host_win, MX, WIN); auto replay = [&](int l) { if (recurrent(l)) { gdn_conv<C::STATE, C::K_HEADS, C::V_HEADS, 0>(q, QK, hist(l), f32(blk_(l, "ssm_conv1d.weight")), proj(l), C::EPS, WIN); gdn_state<C::STATE, C::K_HEADS, C::V_HEADS, 0, BY_KEY>(q, proj(l), AL, f32(blk_(l, "ssm_dt.bias")), f32(blk_(l, "ssm_a")), BE, alpha_beta(l), state(l), O, WIN); } }; for (int l = 0; l < C::LAYERS; l++) replay(l); loop_layers(replay); accepted = 0; }
        for (int i = 0; i < n; i++) if ((t[i] < 0 && !given) || t[i] >= C::VOCAB) throw std::runtime_error("token id out of range");
        parallel_for(n / 32, [&](int g) { for (int i = g * 32; i < g * 32 + 32; i++) { embed(t[i], host_px + size_t(i) * E); if (where) fill_step(host_st[i], pos - base + i, where + i * 3); else fill_step(host_st[i], pos - base + i, rope_pos + i); } }, 4);
        if constexpr (HYPER) { look_up(t, n, host_pg); q.memcpy(b.Y1, host_px, size_t(n) * E * 4); q4::spread(q, n, b.Y1, b.PX); q.memcpy(b.GR, host_pg, size_t(n) * E * 4); remember(t, n); } else
        q.memcpy(b.PX, host_px, size_t(n) * E * 4); q.memcpy(b.ST, host_st, size_t(n) * sizeof(*host_st)); lap("0 embed");
        if constexpr (STEPS) { bool done = false; if constexpr (HYPER) if (loop) { set_flags(t, n, pos, host_flag + size_t(RING) * std::max(batch, W)); looped_b(n); done = true; }
            if (!done) for (int l = 0; l < C::LAYERS; l++) { const bool ends = l == C::LAYERS - 1 && !recurrent(l) && !(HYPER && m.side); if constexpr (HYPER) layer_hb(l, n, ends); else layer_tb(l, b.PX, l == 0, n, ends); } prev.n = 0; if constexpr (HYPER) if (m.side) mtp_fill(t, n); if (fl) { fl->inject(n, pos, where ? then - n : rope_pos); lap("5 drafter"); } } else {
        for (int l = 0; l < C::LAYERS; l++) layer_b(l, b.PX, l == 0, n, !m.side && l == C::LAYERS - 1 && !recurrent(l));  // without MTP nothing reads the last layer's output
        if (m.side) {  // the MTP layer only needs its cache filled. Row i pairs token i's embedding with the hidden state before it, when there is one.
            add_norm_quant<E, 1>(q, b.PX, b.Y1, b.Y2, f32("output_norm.weight"), C::EPS, b.A, nullptr, n); const int s = joined ? 0 : 1; if (joined) q.memcpy(b.PX - E, X, E * 4); q.memcpy(X, b.PX + size_t(n - 1) * E, E * 4); float* hid = b.PX - (joined ? E : 0);
            q.wait_and_throw(); for (int i = 0; i < n; i++) if (where && i + s < n) fill_step(host_st[i], pos - base + i - 1 + s, where + (i + s) * 3); else fill_step(host_st[i], pos - base + i - 1 + s, where ? then : rope_pos + i + s); if (s) std::memset(host_px + size_t(n) * E, 0, E * 4); q.memcpy(b.ST, host_st, size_t(n) * sizeof(*host_st)); q.memcpy(b.Y1, host_px + size_t(s) * E, size_t(n) * E * 4);
            for (int i = 0; i < n; i += SLICE) { const int k = std::min(SLICE, n - i); const size_t o = size_t(i) * E; mtp_input<E, 1>(q, b.Y1 + o, hid + o, f32(mtp("nextn.enorm.weight")), f32(mtp("nextn.hnorm.weight")), f32("output_norm.weight"), C::EPS, b.AO, k); dense_b(mtp("nextn.eh_proj.weight"), b.AO, k, hid + o); }
            layer_b(C::LAYERS, hid, true, n, true); prev.n = 1; prev.pos = pos + n - 1; prev.rope = rope_pos + n - 1; prev.t[0] = t[n - 1]; } else prev.n = 0; }
        q.wait_and_throw(); away.age = 0; fed += n; pos += n; rope_pos += n; bulk_n += n; bulk_s += Model::secs() - t0;
    }

    template <class Fn> std::unique_ptr<Graph> record(Fn&& f) { ex::command_graph g{q.get_context(), q.get_device()}; g.begin_recording(q); try { f(); } catch (...) { g.end_recording(q); throw; } g.end_recording(q); return std::make_unique<Graph>(g.finalize()); }
    // Attention work is sized for the context used so in_ram. Crossing into the next bucket records a new graph (0.03 s).
    // Past 4,096 tokens the buckets are small steps: in a half-empty bucket half of the work-groups would have nothing to do.
    static void shape(int cap, int& parts, int& runs) { parts = std::min(256, cap / 16); runs = (cap + 16 * parts - 1) / (16 * parts); }
    void prepare(int rows) {  // rows: how many cache rows the coming pass may touch
        if (rows <= bucket) return; int b = 256; while (b < rows && b < 4096) b *= 4; if (b < rows) b = (rows + 4095) / 4096 * 4096; bucket = std::min(b, cells);
        q.wait_and_throw(); for (auto& k : graphs) for (auto& g : k) g.reset(); for (auto& s : split) s.clear(); for (auto& k : pieces) for (auto& g : k) g.reset(); for (auto& c : cuts) c.clear();
    }
    // Qwen4's body is ~1,000 kernels: submitting one graph of them costs the CPU ~2 ms, and the GPU waits for it. In pieces, the GPU
    // starts on the first while the CPU submits the rest. B4A_PIECES sets how many (default 1: 2 to 8 pieces measured slower; 4 with wide
    // experts, whose passes read gigabytes from RAM, so that no single submission runs long).
    int piece_lo = 0, piece_hi = C::LAYERS; static constexpr int MAX_PIECES = 8; std::unique_ptr<Graph> pieces[W + 1][MAX_PIECES];
    static int piece_count() { static const int n = [] { const char* s = std::getenv("B4A_PIECES"); const int v = s ? std::atoi(s) : WIDE ? 4 : 1; return v < 1 ? 1 : v > MAX_PIECES ? MAX_PIECES : v; }(); return n; }
    // A recording takes longer to launch each time it runs, and nothing but a new one cures it: after 2,500 passes Qwen3.8 Distill wrote 28 tokens a second instead of 57, in a new
    // conversation too. So each is made anew after some launches. B4A_RENEW=N: after how many (0: never).
    static int renew() { return renew_after(); }
    int age[KINDS][W + 1] = {}, piece_age[W + 1] = {}; uint64_t renewed = 0;
    void launch(Kind k, int T) {
        if constexpr (WIDE) if (k == Body && m.fetching) { play_cuts(T); return; }
        if constexpr (HYPER) if (k == Body && piece_count() > 1 && !loop) {
            const int n = piece_count(); if (renew() && ++piece_age[T] > renew()) { q.wait_and_throw(); for (auto& g : pieces[T]) g.reset(); piece_age[T] = 1; renewed++; } const double s = Model::secs();
            for (int i = 0; i < n; i++) { auto& g = pieces[T][i]; if (!g) { const double t0 = Model::secs(); q.wait_and_throw(); int parts, runs; shape(bucket, parts, runs); piece_lo = C::LAYERS * i / n; piece_hi = C::LAYERS * (i + 1) / n;
                    try { g = record([&] { kernels(k, T, parts, runs); }); } catch (...) { piece_lo = 0; piece_hi = C::LAYERS; throw; } piece_lo = 0; piece_hi = C::LAYERS; record_s += Model::secs() - t0; }
                ex::execute_graph(q, *g); }
            if (prof) { launch_s[k] += Model::secs() - s; launches[k]++; } return; }
        if constexpr (SPILLS) if (k == Body && !spill.v.empty()) { run_split(T); return; }
        if constexpr (!HYPER && C::HEAD_DIM == 256) if (k == Body && on_far()) { run_far(T); return; }
        if constexpr (LANES) if (k == Body && on_cpu() && play_share(T)) return;
        auto& g = graphs[k][T]; if (g && renew() && age[k][T] >= renew()) { q.wait_and_throw(); g.reset(); renewed++; } if (!g) age[k][T] = 0; age[k][T]++; if (!g) { const double t = Model::secs(); q.wait_and_throw(); int parts, runs; shape(bucket, parts, runs); g = record([&] { kernels(k, T, parts, runs); }); record_s += Model::secs() - t; }
        if (!prof) { ex::execute_graph(q, *g); return; } const double s = Model::secs(); ex::execute_graph(q, *g); launch_s[k] += Model::secs() - s; launches[k]++;
    }
    double launch_s[KINDS] = {}; int launches[KINDS] = {};
public:  // ---- Several conversations (see CREWS)
    struct Seat { std::vector<int> part_of; std::vector<KvHalf> kcs, vcs; int pos = 0, rope_pos = 0, accepted = 0, flip = 0, last_next = 0, bucket = 0; decltype(Engine::prev) prev; std::unique_ptr<Graph> graphs[KINDS][W + 1]; int age[KINDS][W + 1] = {}; };
    static constexpr int MOST_CREW = CREWS ? W : 1; std::vector<Seat> seats; int seated = 0; Win *CWIN = nullptr, *host_cwin = nullptr; const int* crew_of = nullptr; int crew_n = 0;  // crew_of: while a joint pass is recorded, the seats of its rows
    struct Joint { std::unique_ptr<Graph> g; int buckets[W] = {}, age = 0; }; std::map<uint64_t, Joint> joints; uint64_t joint_n = 0;
    void swap_seat(Seat& s) { std::swap(s.part_of, part_of); std::swap(s.kcs, kcs); std::swap(s.vcs, vcs); std::swap(s.pos, pos); std::swap(s.rope_pos, rope_pos); std::swap(s.accepted, accepted); std::swap(s.flip, flip); std::swap(s.last_next, last_next); std::swap(s.bucket, bucket); std::swap(s.prev, prev);
        for (int k = 0; k < KINDS; k++) for (int t = 0; t <= W; t++) { std::swap(s.graphs[k][t], graphs[k][t]); std::swap(s.age[k][t], age[k][t]); } }
    void sit(int s) { if (s < 0 || s >= int(seats.size())) throw std::logic_error("no such seat"); if (s == seated) return; swap_seat(seats[size_t(seated)]); swap_seat(seats[size_t(s)]); seated = s; proposed = 0; hint_n = 0; }
    // Runs fn for each row of a joint pass, with that row's seat taken. For the kernels that read a conversation's own memory.
    template <class Fn> void each_row(Fn&& fn) { const int back = seated; for (int i = 0; i < crew_n; i++) { sit(crew_of[i]); fn(i, CWIN + i); } sit(back); }
    template <class Out> static Out out_at(Out o, int row) { if constexpr (requires { o.at(row, AD); }) return o.at(row, AD); else return o + size_t(row) * AD; }
    template <int T> void recurrent_rows(int l, const float* conv, const float* dt, const float* a) {
        each_row([&](int i, const Win* w) { gdn_conv<C::STATE, C::K_HEADS, C::V_HEADS, 1>(q, QK + size_t(i) * QKV, hist(l), conv, proj(l), C::EPS, w); });
        each_row([&](int i, const Win* w) { gdn_state<C::STATE, C::K_HEADS, C::V_HEADS, 1, BY_KEY>(q, proj(l), AL + i * C::V_HEADS, dt, a, BE + i * C::V_HEADS, alpha_beta(l), state(l), O + size_t(i) * VD, w); });
    }
    template <class Out> void attention_rows(int l, const float* qn, const float* kn, Out out) {
        float* const qg = QG; each_row([&](int i, const Win* w) { int parts, runs; shape(bucket, parts, runs); QG = qg + size_t(i) * 2 * AD; with_kv(l, [&]<KvQ K, KvQ V> {
            attn_prepare<C::HEAD_DIM, C::HEADS, C::KV_HEADS, C::ROPE_DIM, K, V, 1>(q, QG, KI + size_t(i) * KV, VI + size_t(i) * KV, qn, kn, C::EPS, w->s, QI, QS, kcs[l], vcs[l]); answer<K, V, 1>(l, w->s, parts, runs, out_at(out, i)); }); }); QG = qg;
    }
    // One token each for n seats, which are given in rising order. Leaves each row's scores in logits (VOCAB apart) and its likeliest token in next.
    void crew(const int* who, const int* tokens, int n, int* next, const float** logits) {
        if constexpr (!CREWS) throw std::logic_error("no seats"); else {
            if (n < 1 || n > W) throw std::logic_error("crew: 1 to " + std::to_string(W) + " seats"); const int T = pass_size(n), slot_ = next_slot(); uint64_t key = 0; int buckets[W] = {}; float* hx = host_x + size_t(slot_) * W * E; Win* hw = host_cwin + size_t(slot_) * W;
            for (int i = 0; i < n; i++) { if (i && who[i] <= who[i - 1]) throw std::logic_error("crew: seats out of order"); if (tokens[i] < 0 || tokens[i] >= C::VOCAB) throw std::runtime_error("token id out of range"); sit(who[i]); if (pos + 1 > ctx) throw std::runtime_error("the context is full (" + std::to_string(ctx) + " tokens)");
                ready(pos + 1); buckets[i] = bucket; key = key * 16 + uint64_t(who[i] + 1); embed(tokens[i], hx + size_t(i) * E); hw[i].accepted = accepted; hw[i].flip = flip; fill_step(hw[i].s[0], pos, rope_pos); }
            for (int i = n; i < T; i++) std::memcpy(hx + size_t(i) * E, hx, size_t(E) * 4);  // rows that only fill up the pass
            if (m.trade) { q.wait_and_throw(); move_experts(); } auto& J = joints[key]; if (J.g && (std::memcmp(J.buckets, buckets, sizeof buckets) || (renew() && J.age >= renew()))) { q.wait_and_throw(); J.g.reset(); renewed++; }
            q.memcpy(X, hx, size_t(T) * E * 4); q.memcpy(CWIN, hw, sizeof(Win) * size_t(n));
            if (!J.g) { const double t = Model::secs(); q.wait_and_throw(); crew_of = who; crew_n = n; try { J.g = record([&] { kernels(Body, T, 0, 0); }); } catch (...) { crew_n = 0; throw; } crew_n = 0; std::memcpy(J.buckets, buckets, sizeof buckets); J.age = 0; record_s += Model::secs() - t; }
            J.age++; ex::execute_graph(q, *J.g); launch(Head, T); if (logits) q.memcpy(host_logits, LOGIT, size_t(n) * C::VOCAB * 4); q.memcpy(host_next, NEXT, size_t(n) * 4).wait_and_throw(); joint_n++; fed += n;
            for (int i = 0; i < n; i++) { sit(who[i]); prev.n = 0; accepted = 1; flip ^= 1; pos++; rope_pos++; last_next = next[i] = host_next[i]; } if (logits) *logits = host_logits; }
    }
private:
    int next_slot() { if (++slot == RING) { q.wait_and_throw(); slot = 0; } return slot; }  // host buffers are reused only when the GPU is done with them
    // Uploads tokens for cache rows p, p + 1, ... with rotations for positions r, r + 1, ...
    void upload(const int* t, int n, int p, int r, float* hx, Win* hw, float* x, Win* w, const int* at = nullptr, int real = 0) {  // rows from `real` on repeat the last real one
        const int s = next_slot(); hx += size_t(s) * W * E; hw += s; hw->accepted = accepted; hw->flip = flip; away.at = p; away.real = real ? real : n;
        for (int i = 0; i < n; i++) { if ((t[i] < 0 && !given) || t[i] >= C::VOCAB) throw std::runtime_error("token id out of range"); embed(t[i], hx + size_t(i) * E); const int j = real ? std::min(i, real - 1) : i; if (at) fill_step(hw->s[i], p - base + j, at + j * 3); else fill_step(hw->s[i], p - base + j, r + j); }
        q.memcpy(x, hx, size_t(n) * E * 4); q.memcpy(w, hw, sizeof(Win));
    }
    // Shows the MTP layer the tokens it has not seen: token i + 1 together with the hidden state of token i. `next` follows the last one.
    void catch_up(int next) {
        if (!m.side || !prev.n) return; int t[W]; for (int i = 0; i < prev.n; i++) t[i] = i + 1 < prev.n ? prev.t[i + 1] : next;
        const int n = pass_size(prev.n); for (int i = prev.n; i < n; i++) { t[i] = t[prev.n - 1]; q.memcpy(X + size_t(i) * (HYPER ? q4::R : E), X + size_t(prev.n - 1) * (HYPER ? q4::R : E), (HYPER ? q4::R : E) * 4); }  // Qwen4 runs 1, 2, 4 or 8: copies of the last row fill the rest
        upload(t, n, prev.pos, prev.rope + 1, host_mx, host_mwin, EMB, MWIN, nullptr, prev.n); launch(MtpMain, n); prev.n = 0;
    }
    // Starts a pass over n tokens at the end of the context. settle() then says how many of them were real.
    void pass(const int* t, int n) {
        if (pos + n > ctx) throw std::runtime_error("the context is full (" + std::to_string(ctx) + " tokens)"); ready(pos + n); rooms(pos + n); flush(); if constexpr (WIDE) { q.wait_and_throw(); if (m.fetching) m.cq->wait_and_throw(); move_experts(); } else if (m.trade) { q.wait_and_throw(); move_experts(); } catch_up(t[0]);  // wide experts: a pass of 8 can take 0.8 s, and a long queue of them ended in a driver reset (2026-12-21)
       
        upload(t, n, pos, rope_pos, host_x, host_win, HYPER ? EMB : X, WIN, where); if constexpr (HYPER) { float* h = host_gram + size_t(slot) * W * E; look_up(t, n, h); q.memcpy(GR, h, size_t(n) * E * 4); if (loop) set_flags(t, n, pos, host_flag + size_t(slot) * std::max(batch, W)); } launch(Body, n); prev.pos = pos; prev.rope = rope_pos; std::copy(t, t + n, prev.t);
    }
    // B4A_USES_TRACE=file: after every pass, how often each expert of each layer was used in it (one byte each), for studying caches.
    FILE* uses_trace = [] { const char* p = std::getenv("B4A_USES_TRACE"); return p ? std::fopen(p, "wb") : nullptr; }(); std::vector<uint32_t> uses_was;
    void trace_uses() { if constexpr (MOE) { if (!uses_trace) return; std::vector<uint32_t> c(size_t(C::LAYERS) * C::EXPERTS); q.memcpy(c.data(), USES, c.size() * 4).wait_and_throw(); if (uses_was.empty()) uses_was.assign(c.size(), 0);
        std::vector<uint8_t> d(c.size()); for (size_t i = 0; i < c.size(); i++) d[i] = uint8_t(std::min<uint32_t>(255, c[i] - uses_was[i])); uses_was = c; std::fwrite(d.data(), 1, d.size(), uses_trace); std::fflush(uses_trace); } }
    // Experts change places as the text goes. A few dozen tokens keep to a few thousand experts, and those in RAM have to cross the bus every time
    // they are used (about 8 GB/s here). So after each pass, the most used of late move into VRAM, over those of the same size used least. Each expert
    // has a score that fades: it halves in 64 tokens, and starts from the usage profile. Needs a copy of every expert in RAM (Model: homes).
    // On recorded answers of the Coder this left 35 reads from RAM a token instead of 159 (code) and 37 instead of 378 (a story), for 17 moves a token.
    // B4A_SWAPS sets the most moves after a token (default 32, 0: experts stay where the profile put them).
    static int swaps_most() { static const int n = [] { const char* s = std::getenv("B4A_SWAPS"); return s ? std::clamp(std::atoi(s), 0, 512) : 32; }(); return n; }
    std::vector<double> heat; std::vector<uint32_t> heat_was; uint32_t* host_uses = nullptr; uint8_t** host_table = nullptr; int fed = 0; uint64_t moved = 0, missed = 0, moves_n = 0, moved_n = 0; double move_s = 0; std::string heat_file;
    static constexpr bool TRADES = MOE && !HYPER && !WIDE;  // experts of 2048 x 512 have no second copy in RAM: a pair trades places
    bool swapping() const { return (m.trade || WIDE && !m.fetching && swaps_most() > 0 && m.hot && m.cold && !m.moe[0].home.empty()); }
    void warm_start() {  // scores from the profile, as if it had been the last few dozen tokens
        const size_t N = size_t(C::LAYERS) * C::EXPERTS; heat.assign(N, 0.0); heat_was.assign(N, 0); host_uses = m.pin<uint32_t>(N); host_table = m.pin<uint8_t*>(N); std::vector<uint32_t> c(N); double sum = 0;
        if (std::unique_ptr<FILE, int (*)(FILE*)> f(heat_file.empty() ? nullptr : fopen(heat_file.c_str(), "rb"), [](FILE* x) { return x ? fclose(x) : 0; }); f && !fseek(f.get(), 4, SEEK_SET) && fread(c.data(), 4, N, f.get()) == N) for (auto x : c) sum += x;
        for (size_t i = 0; i < N; i++) heat[i] = sum > 0 ? c[i] / sum * C::LAYERS * C::EXPERTS_USED * 20 : m.moe[i / C::EXPERTS].vram[i % C::EXPERTS] * 1e-3;
    }
    void move_experts() {  // the queue is idle here
        if (!swapping() || !fed) return; const double t0 = Model::secs(); const int N = C::LAYERS * C::EXPERTS, n = fed; fed = 0; moved_n += n; q.memcpy(host_uses, USES, size_t(N) * 4).wait_and_throw();
        const double keep = std::pow(0.5, n / 64.0), gain = n == 1 ? 1.0 : (1 - keep) / (n * (1 - std::pow(0.5, 1 / 64.0))); std::vector<uint8_t> delta(N); for (int i = 0; i < N; i++) { delta[i] = host_uses[i] != heat_was[i]; heat[i] = heat[i] * keep + (host_uses[i] - heat_was[i]) * gain; heat_was[i] = host_uses[i]; }
        std::vector<uint8_t> lodged(N); std::vector<uint8_t*> lodge(N); for (size_t i = 0; i < m.lodging; i++) { const auto& g = m.lodgers[i]; if (g.id < N) { lodged[g.id] = 1; lodge[g.id] = g.at; } }
        if (n == 1) { moves_n++; for (int i = 0; i < N; i++) if (delta[i] && !lodged[i] && !m.moe[i / C::EXPERTS].vram[i % C::EXPERTS]) missed++; }
        static const double least = [] { const char* s = std::getenv("B4A_TRADE_WORTH"); return s ? std::clamp(std::atof(s), 0.0, 100.0) : 1.0; }(); const double worth = m.trade ? least : 0.2;  /* a trade sends two experts over the bus: it has to save more uses than that */ struct Pair { double win; int in, out; }; std::vector<Pair> pairs_; const int most = std::min(swaps_most() * n, 768); std::map<uint64_t, std::pair<std::vector<int>, std::vector<int>>> sizes;  // by size: wanted, and those with a place
        for (int i = 0; i < N; i++) { auto& L = m.moe[i / C::EXPERTS]; auto& s = sizes[L.blob]; if (L.vram[i % C::EXPERTS]) s.second.push_back(i); else if (!lodged[i] && heat[i] > 0.25 && !(thinned.any() && left_out[i])) s.first.push_back(i); }
        for (auto& [bytes, s] : sizes) { auto& [in, out] = s; const size_t k = std::min({in.size(), out.size(), size_t(most)}); std::partial_sort(in.begin(), in.begin() + k, in.end(), [&](int a, int b) { return heat[a] > heat[b]; }); std::partial_sort(out.begin(), out.begin() + k, out.end(), [&](int a, int b) { return heat[a] < heat[b]; });
            for (size_t i = 0; i < k && heat[in[i]] > heat[out[i]] * 1.1 + worth; i++) pairs_.push_back({(heat[in[i]] - heat[out[i]]) * double(bytes), in[i], out[i]}); }
        if (pairs_.empty()) { move_s += Model::secs() - t0; return; } std::sort(pairs_.begin(), pairs_.end(), [](auto& a, auto& b) { return a.win > b.win; }); if (int(pairs_.size()) > most) pairs_.resize(most);
        for (auto& p : pairs_) { auto &I = m.moe[p.in / C::EXPERTS], &O = m.moe[p.out / C::EXPERTS]; const int i = p.in % C::EXPERTS, o = p.out % C::EXPERTS; if (m.trade) { m.trade_places(p.in, p.out); continue; } uint8_t* at = O.ptr[o]; q.memcpy(at, I.home[i], I.blob); I.ptr[i] = at; I.vram[i] = 1; O.ptr[o] = O.home[o]; O.vram[o] = 0; }
        for (int i = 0; i < N; i++) host_table[i] = lodged[i] ? lodge[i] : m.moe[i / C::EXPERTS].ptr[i % C::EXPERTS];
        q.memcpy(m.expert_table, host_table, size_t(N) * sizeof(uint8_t*)); moved += pairs_.size(); move_s += Model::secs() - t0;
    }
    // Tokens per pass with wide experts: 1, 2, 4 or 8.
    static int wide_pass() { static const int n = [] { const char* s = std::getenv("B4A_WIDE_PASS"); const int v = s ? std::atoi(s) : 8; return v >= 8 ? 8 : v >= 4 ? 4 : v >= 2 ? 2 : 1; }(); return n; }
    void settle(int n) { trace_uses(); fed += n; if constexpr (HYPER) remember(prev.t, n); prev.n = accepted = n; flip ^= 1; pos += n; rope_pos += n; }
    // What Qwen4 keeps besides: the rings, and with `all` the block keys.
    static constexpr size_t RAW_BYTES = size_t(q4::RAW_RING) * q4::RAW * 4, GRAM_BYTES = size_t(q4::GRAM_RING) * q4::R * 4;
    template <class Fn> void hyper_state(int pos, bool all, Fn&& move) { move(gram_ring.p, GRAM_BYTES); auto one = [&](int l) { if (!recurrent(l)) { move(raws[l].p, RAW_BYTES); if (all && pos >= 4) move(keys[l], size_t(pos / 4) * q4::ID * 2); } }; for (int l = 0; l < C::LAYERS; l++) one(l); loop_layers(one); }
    size_t hyper_bytes(int pos, bool all) const { const size_t n = attn_layers(C::LAYERS) + size_t(loop_T - 1) * (attn_layers(LC1) - attn_layers(LC0)); return sizeof past + GRAM_BYTES + n * (RAW_BYTES + (all ? size_t(pos / 4) * q4::ID * 2 : 0)); }
    int proposed = 0, by_hint = 0; uint8_t* mark_buf = nullptr; static constexpr size_t MARK_STEP = 16 * MiB;
    void marked(auto& k, bool save) {
        if (!mark_buf) mark_buf = m.pin<uint8_t>(MARK_STEP); uint8_t* at = k.data.get();
        auto move = [&](void* p, size_t n) { auto* d = static_cast<uint8_t*>(p); for (size_t o = 0; o < n; o += MARK_STEP) { const size_t c = std::min(MARK_STEP, n - o); if (save) { q.memcpy(mark_buf, d + o, c).wait_and_throw(); std::memcpy(at, mark_buf, c); } else { std::memcpy(mark_buf, at, c); q.memcpy(d + o, mark_buf, c).wait_and_throw(); } at += c; } };
        move(X, size_t(W) * E * 4); auto one = [&](int l) { if (recurrent(l)) move(state(l), REC); }; for (int l = 0; l < C::LAYERS; l++) one(l); loop_layers(one);
        if constexpr (HYPER) { save ? std::memcpy(at, past, sizeof past) : std::memcpy(past, at, sizeof past); at += sizeof past; hyper_state(k.pos, k.whole, move); }
        auto cache = [&](int l) { if (!recurrent(l)) for (KvHalf* h : {&kcs[l], &vcs[l]}) { const size_t w = size_t(C::KV_HEADS) * kv_bytes(h->fmt), c = size_t(C::KV_HEADS) * kv_scales(h->fmt) * 2; const int r = k.pos - packed_at(k.pos), a = std::min(r, resident), b = r - a;
            move(h->d[0], a * w); if (b) move(h->d[1], b * w); move(h->s[0], a * c); if (b) move(h->s[1], b * c); } }; if (k.whole) { if (rq) { if (!save) { base = packed_at(k.pos); rq->use(base); set_far(base > 0); } rq->raw(base, move); } for (int l = 0; l < m.blocks; l++) cache(l); loop_layers(cache); }
    }
    // Feeds `token` and `size` tokens guessed by the MTP layer in one pass. t receives them all.
    void guess(int token, int size, int* t) {
        const double t0 = Model::secs(); t[0] = token;
        if constexpr (STEPS) if (size != 1 && size != 3 && size != 7) throw std::runtime_error("this model drafts 1, 3 or 7 tokens at a time: its passes take 2, 4 or 8");
        if constexpr (STEPS) if (fl) { flush(); int g[flash::BLOCK]; fl->guess(token, pos, rope_pos, C::VOCAB, [&](int id, float* o) { embed(id, o); }, [&](const float* x) -> const float* { const float* s = sign<E>(); input<E>(q, flash::BLOCK, s, TA, [=](const sycl::sub_group& sg, size_t i) { return blk1(sg, x + i); }); mat<flash::BLOCK>("output.weight", TA, LOGIT); return LOGIT; }, g);
            std::copy(g, g + size, t + 1); draft_s += Model::secs() - t0; pass(t, size + 1); launch(Head, size + 1); return; }
        if constexpr (HYPER) {  // Qwen4's own MTP layer: the first guess from the main model's streams, the rest from the layer's own
            ready(pos + size + 1); rooms(pos + size + 1); const int last = std::max(prev.n, 1) - 1; catch_up(token); t[1] = picked(last);
            for (int i = 1; i < size; i++) { q.memcpy(MH, MX + size_t(i == 1 ? last : 0) * q4::R, q4::R * 4); upload(t + i, 1, pos - 1 + i, rope_pos + i, host_mx, host_mwin, EMB, MWIN); launch(MtpChain, 1); t[i + 1] = picked(); }
            draft_s += Model::secs() - t0; pass(t, size + 1); launch(Head, size + 1); return; }
        const int last = prev.n - 1; ready(pos + size + 1); rooms(pos + size + 1); catch_up(token); q.memcpy(X, MX + size_t(last) * E, E * 4); launch(MtpHead, 1); t[1] = picked();
        for (int i = 1; i < size; i++) { upload(t + i, 1, pos - 1 + i, rope_pos + i, host_mx, host_mwin, EMB, MWIN); launch(MtpChain, 1); q.memcpy(X, MX, E * 4); launch(MtpHead, 1); t[i + 1] = picked(); }
        draft_s += Model::secs() - t0; pass(t, size + 1); launch(Head, size + 1);
    }
    std::unique_ptr<q4loop::Adapter> loop; int loop_T = 1, loop_pass = 0; bool pre_folded = false; int64_t think_end = INT64_MAX; float *ANC = nullptr, *MPV = nullptr, *FLAG = nullptr, *host_flag = nullptr;
    struct LoopSet { int part = 0; KvHalf k{}, v{}; q4::RawRows raw{}; half* keys = nullptr; }; std::vector<std::vector<LoopSet>> loop_sets;  // [pass - 1][layer - LC0]
    // Puts pass p's caches of the core layers in place of pass 0's, or back: a swap.
    void use_pass(int p) { auto& s = loop_sets[p - 1]; for (int l = LC0; l < LC1; l++) { auto& e = s[l - LC0]; std::swap(part_of[l], e.part); if (!recurrent(l)) { std::swap(kcs[l], e.k); std::swap(vcs[l], e.v); std::swap(raws[l], e.raw); std::swap(keys[l], e.keys); } } }
    // f(l) for each core layer with each extra pass's caches in place: for what saves, clears or advances every cache.
    template <class F> void loop_layers(F&& f) { for (int p = 1; p < loop_T; p++) { use_pass(p); for (int l = LC0; l < LC1; l++) f(l); use_pass(p); } }
    // Which of n tokens from position p0 come after the first </think>: the coda's LoRAs are scaled there.
    void set_flags(const int* t, int n, int p0, float* h) { if (p0 == 0 || p0 <= think_end) think_end = INT64_MAX; for (int i = 0; i < n; i++) { if (think_end == INT64_MAX && t[i] == q4loop::THINK_END) think_end = p0 + i; h[i] = p0 + i >= think_end ? 1.0f : 0.0f; } q.memcpy(FLAG, h, size_t(n) * 4); }
    void start_loop(const KvPair& kv) {
        if constexpr (HYPER) {
            const std::string file = loop_file(); if (file.empty()) return; loop_T = loop_passes(); const char* cs = std::getenv("B4A_LOOP_CODA");
            std::fprintf(stderr, "[%s] loop adapter: loading\n", C::name); try { loop = std::make_unique<q4loop::Adapter>(q, file, cs && *cs ? cs : "universal", loop_T, E, q4::S, C::LAYERS, std::max(SLICE, W)); } catch (const std::exception& x) { throw std::runtime_error(std::string("loop adapter: ") + x.what()); } if (loop->c0 != LC0 || loop->c1 != LC1) throw std::runtime_error(file + ": its core is not layers 12-27");
            const int nb = std::max(batch, W); ANC = loop->buffer(size_t(nb) * q4::R); MPV = loop->buffer(size_t(nb) * q4::R); FLAG = loop->buffer(nb); host_flag = m.pin<float>(size_t(RING + 1) * nb);
            size_t i = m.runtime_ptrs.size() - (fl ? Flash::PARTS : 0) - loop_parts(ctx, resident, kv).size(); const size_t in_ram = size_t(ctx - resident); loop_sets.assign(loop_T - 1, std::vector<LoopSet>(LC1 - LC0));
            for (auto& set : loop_sets) for (int l = LC0; l < LC1; l++) { LoopSet& e = set[l - LC0]; e.part = int(i); if (recurrent(l)) { i++; continue; }
                for (int h = 0; h < 2; h++) { KvHalf& k = h ? e.v : e.k; k.fmt = h ? kv.v : kv.k; k.split = resident; const size_t w = size_t(C::KV_HEADS) * kv_bytes(k.fmt); k.d[0] = reinterpret_cast<int8_t*>(m.runtime_ptrs[i + h]);
                    k.s[0] = reinterpret_cast<half*>(m.runtime_ptrs[i + 2]) + (h ? size_t(resident) * C::KV_HEADS * kv_scales(kv.k) : 0); k.d[1] = in_ram ? m.pin<int8_t>(in_ram * row_bytes(k.fmt)) : nullptr; k.s[1] = in_ram ? reinterpret_cast<half*>(k.d[1] + in_ram * w) : nullptr; }
                uint8_t* hp = m.runtime_ptrs[i + 3]; e.raw = {reinterpret_cast<float*>(hp), 0, q4::RAW_RING - 1}; e.keys = reinterpret_cast<half*>(hp + RAW_BYTES); i += 4; }
            std::fprintf(stderr, "[%s] loop adapter: %s\n", C::name, loop->summary.c_str());
        }
    }
    int picked(int row = 0) { q.memcpy(host_next, NEXT + row, 4).wait_and_throw(); return *host_next; }

public:
    bool tune(int split, int moves) { if (!m.fetching || !on_cpu()) return false; m.send = std::clamp(split, 0, 100); m.moves_most = std::clamp(moves, 0, 80); return true; }  // see tune.hpp
    Engine(sycl::queue qq, const std::string& path, const LoadOptions& o, int context, int keep, double scale, const KvPair& kv, bool share, int batch_) : q(qq), fl(STEPS && seats_asked() == 1 && !o.mtp.empty() && !(HYPER && is_gguf(o.mtp)) ? new Flash(qq, o.mtp) : nullptr), rq(make_rot(q, kv, (context + 15) / 16 * 16)), ctx((context + 15) / 16 * 16), cells(cells_for(kv, ctx, batch_)), resident(kv.rot ? cells : std::min(ctx, (keep + 15) / 16 * 16)), m(qq, path, with_parts(o, HYPER ? ctx : cells, resident, kv, share, batch_, fl.get())), batch(batch_) {
        if (m.file.signature() != C::signature) throw std::runtime_error(path + ": this module was built for a different file"); make_sub_head(path);
        set_rope(scale); kcs.resize(m.blocks); vcs.resize(m.blocks); part_of.resize(m.blocks); int part = 0; const size_t in_ram = size_t(cells - resident);
        seats.resize(size_t(seats_asked())); for (size_t s = 1; s <= seats.size(); s++) { if (s < seats.size()) { seats[s].part_of.resize(m.blocks); seats[s].kcs.resize(m.blocks); seats[s].vcs.resize(m.blocks); swap_seat(seats[s]); }
        for (int l = 0; l < m.blocks; l++) { part_of[l] = part; if (recurrent(l)) { part++; continue; } for (int i = 0; i < 2; i++) { KvHalf& k = i ? vcs[l] : kcs[l]; k.fmt = i ? kv.v : kv.k; k.split = resident; const size_t w = size_t(C::KV_HEADS) * kv_bytes(k.fmt);
            k.d[0] = reinterpret_cast<int8_t*>(m.runtime_ptrs[part++]); k.s[0] = reinterpret_cast<half*>(m.runtime_ptrs[part_of[l] + 2]) + (i ? size_t(resident) * C::KV_HEADS * kv_scales(kv.k) : 0); k.d[1] = in_ram ? m.pin<int8_t>(in_ram * row_bytes(k.fmt)) : nullptr; k.s[1] = in_ram ? reinterpret_cast<half*>(k.d[1] + in_ram * w) : nullptr; } part++; }
        if (s < seats.size()) swap_seat(seats[s]); }
        const size_t parts_n = m.runtime_ptrs.size() - (fl ? Flash::PARTS : 0) - loop_parts(ctx, resident, kv).size(); scratch = m.runtime_ptrs[parts_n - (batch ? 2 : 1)]; if (batch) { check_device(q.get_device()); const size_t n = size_t(batch), U = C::EXPERTS_USED; ROOM_N = b.layout(m.runtime_ptrs[parts_n - 1], batch) / 4; ROOM = reinterpret_cast<float*>(m.runtime_ptrs[parts_n - 1]); if (const char* s = std::getenv("B4A_TEAM"); s && *s == '0') ROOM_N = 0; host_px = m.pin<float>((n + 1) * E); host_st = m.pin<Step<C::ROPE_DIM>>(n); if constexpr (MOE) host_ids = m.pin<int>(n * U); if constexpr (MOE) host_ent = m.pin<uint32_t>(n * U + PAD); if constexpr (MOE) host_job = m.pin<Job>(n * U / JOB_N + MOSTX + 1); }
        if constexpr (HYPER) { grams = std::make_unique<Ngram<C>>(path); const int first = int(parts_n) - (batch ? 2 : 1) - attn_layers(m.blocks) - 1; keys.resize(m.blocks); raws.resize(m.blocks); int i = first; for (int l = 0; l < m.blocks; l++) if (!recurrent(l)) { uint8_t* p = m.runtime_ptrs[i++]; raws[l] = {reinterpret_cast<float*>(p), 0, q4::RAW_RING - 1}; keys[l] = reinterpret_cast<half*>(p + RAW_BYTES); }
            gram_ring = {reinterpret_cast<float*>(m.runtime_ptrs[i]), 0, q4::GRAM_RING - 1}; SC = gram_ring.p + GRAM_BYTES / 4; BITS = reinterpret_cast<uint32_t*>(SC + size_t(sub(ctx)) * (ctx / 4 + 16)); host_gram = m.pin<float>(size_t(RING) * W * E); if (batch) host_pg = m.pin<float>(size_t(batch) * E);
            XN = take<float>(W * q4::R); GT = take<float>(W * q4::R); LO = take<float>(W * q4::LO); GR = take<float>(W * E); RK = take<float>(W * q4::ID); KQ = take<float>(W * q4::IH * q4::ID * 2); PICK = take<int>(W * q4::LIST); PICKS = take<int>(W); HX = act_t(q4::R); HL = act_t(q4::LOWP); if (m.side) { HE = act_t(q4::S * 2 * E); MH = take<float>(q4::R); } TA = act_t(E); TO = act_t(AD); TD = act_t(FFP); GO = take<float>(W * AD); if constexpr (WIDE) MID = {take<int8_t>(size_t(W) * C::EXPERTS_USED * C::FF), take<float>(size_t(W) * C::EXPERTS_USED * C::FF / 32)}; if constexpr (WIDE) { const size_t n = size_t(W) * C::EXPERTS_USED; FEW = {take<int>(n), take<int>(n * 8), take<half>(n * 8 * C::FF), {}, take<half>(n * E)}; FEW.hq = {take<int8_t>(n * 8 * C::FF), take<float>(n * 8 * C::FF / 128), take<float>(n * 8 * C::FF / 16)}; } }
        X = take<float>(W * (HYPER ? q4::R : E)); MX = take<float>(W * (HYPER ? q4::R : E)); EMB = take<float>(W * E); Y1 = take<float>(W * E); Y2 = take<float>(W * E); NF = take<float>(W * E); QK = take<float>(W * QKV); Z = take<float>(W * VD); AL = take<float>(W * C::V_HEADS); BE = take<float>(W * C::V_HEADS); O = take<float>(W * VD);
        const size_t parts = size_t(W) * C::HEADS * 256; QG = take<float>(W * 2 * AD); KI = take<float>(W * KV); VI = take<float>(W * KV); QI = take<int8_t>(W * AD); QS = take<float>(W * C::HEADS * 4); kv_text = kv.name; PM = take<float>(parts); PS = take<float>(parts); PV = take<float>(parts * C::HEAD_DIM); LG = take<float>(W * MOSTX); WT = take<float>(W * C::EXPERTS_USED);
        G5 = take<float>(W * C::FF); U5 = take<float>(W * C::FF); LOGIT = take<float>(size_t(W) * C::VOCAB + 16); TMP = take<float>(2 * (C::VOCAB / 1024 + 2)); IDS = take<int>(W * C::EXPERTS_USED); WIN = take<Win>(1); MWIN = take<Win>(1); if (seats.size() > 1) CWIN = take<Win>(W); NEXT = take<int>(W); USES = take<uint32_t>(size_t(C::LAYERS) * C::EXPERTS + MOSTX);
        if constexpr (MOE && !WIDE) { A = act(E); AO = act(4096); H = act(C::FF * C::EXPERTS_USED); AS = act(C::FF);
            if constexpr (FOLDS) { HR = take<half>(size_t(W) * C::EXPERTS_USED * C::FF); int i = 0; for (int K : {E, C::FF}) { FS[i] = take<float>(K); q.memcpy(FS[i++], m.signs.at(K).data(), size_t(K) * 4).wait(); } } }
        else { TA = act_t(E); TO = act_t(AD); TD = act_t(C::FF); GO = take<float>(W * AD); int i = 0; if (TERN) for (int K : {E, AD, C::FF}) { SG[i] = take<float>(K); auto it = m.signs.find(K); if (it == m.signs.end()) throw std::runtime_error("no signs for width " + std::to_string(K)); q.memcpy(SG[i++], it->second.data(), size_t(K) * 4).wait(); } }
        if (TWIN) { S2 = take<float>(size_t(W) * 2 * E); CF = take<streams::Mix>(W); }
        pairs = take<uint16_t>(256);
        host_x = m.pin<float>(size_t(RING) * W * E); host_mx = m.pin<float>(size_t(RING) * W * E); host_win = m.pin<Win>(RING); host_mwin = m.pin<Win>(RING); if (seats.size() > 1) host_cwin = m.pin<Win>(size_t(RING) * W); host_next = m.pin<int>(W); host_logits = m.pin<float>(size_t(W) * C::VOCAB);
        auto pt = iq4_pair_table(); q.memcpy(pairs, pt.data(), 512).wait(); q.memset(USES, 0, (size_t(C::LAYERS) * C::EXPERTS + MOSTX) * 4);
        if constexpr (WIDE) [&]<class... F>(List<F...>) { ([&] { const auto v = m_table_data(MTr<F::F>::type); if (grids.count(uint32_t(MTr<F::F>::type))) return; auto* p = take<uint32_t>(v.size() / 4 + 1); if (!v.empty()) q.memcpy(p, v.data(), v.size()).wait(); grids[uint32_t(MTr<F::F>::type)] = p; }(), ...); }(typename C::WideGateUp{});
        if constexpr (COMPACT) { CX = act_t(E); CH = act_t(C::FF * C::EXPERTS_USED); if (!m.file.e8p_at) throw std::runtime_error("the model file lacks its table of weights"); m.file.read(m.file.e8p_at, e8p_table().data(), 2048); auto* p = take<uint32_t>(512); q.memcpy(p, e8p_table().data(), 2048).wait(); grids[1007] = p; }
        if (!WIDE) for (auto& L : m.moe) for (uint32_t t : {L.gu_type, L.dn_type}) if (!grids.count(t)) with_fmt(t, [&]<Fmt F> { auto g = grid_table<F>(); auto* p = take<uint32_t>(g.size()); q.memcpy(p, g.data(), g.size() * 4).wait(); grids[t] = p; });
        if constexpr (STEPS && !TERN) [&]<class... M>(List<M...>) { ([&] { const auto v = m_table_data(MTr<M::F>::type); if (v.empty() || ((MOE || WIDE) && grids.count(uint32_t(MTr<M::F>::type)))) return; auto* p = take<uint32_t>(v.size() / 4); q.memcpy(p, v.data(), v.size()).wait(); grids[uint32_t(MTr<M::F>::type)] = p; }(), ...); }(typename C::Mixed{});
        if (fl && E != 2048 && E != 5120 && !TWIN) throw std::runtime_error("the DFlash2 drafter does not fit this model");
        if (fl) { fl->load(&m.runtime_ptrs[m.runtime_ptrs.size() - Flash::PARTS], batch, m.file.str_arrays.at("tokenizer.ggml.tokens"), [&](int id, float* o) { embed(id, o); });
            for (int l : fl->layers()) taps.push_back(std::getenv("B4A_TAPS_PLAIN") ? l : l < 32 || C::LAYERS < 64 ? l : l + C::LAYERS - 64); }  // Loop4 has 4 more layers than the model the drafter was made for, between its layers 20 and 34
        if (rq) { rq_of.assign(m.blocks, -1); for (int l = 0; l < C::LAYERS; l++) if (!recurrent(l)) { rq_of[l] = int(rq_k.size()); rq_k.push_back(kcs[l]); rq_v.push_back(vcs[l]); } } counts = o.profile; if (seats.size() > 1 && !m.away.empty()) { uint64_t over = 0, one = 0; for (auto& a : m.away) over += a.size; for (uint64_t x : seat_parts(ctx, resident, kv, m.blocks)) one += x; const int fit = std::max<int>(1, int(seats.size()) - int((over + one - 1) / one));  /* a joint pass cannot wait for layers from system RAM */
            throw std::runtime_error(std::to_string(seats.size()) + " conversations of " + std::to_string(ctx) + " tokens: they do not fit together, but " + std::to_string(fit) + " may"); } start_spill(); start_loop(kv); for (int s = int(seats.size()) - 1; s >= 0; s--) { sit(s); reset(); } prepare(1); if constexpr (HYPER) grams->warm(); if constexpr (WIDE) if (m.fetching) { host_chosen = m.template pin<int>(W * C::EXPERTS_USED); hire(); } if constexpr (WIDE || TRADES) { heat_file = o.profile; if (swapping()) warm_start(); } if constexpr (LANES) if (seats.size() == 1) hire_lanes();
    }
    ~Engine() { try { q.wait(); } catch (...) {} spill.end(); if (sub_head) sycl::free(sub_head, q); if (sub_map) sycl::free(sub_map, q); }
    void reset() { q.wait_and_throw(); if (rq) { rq->use(0); base = 0; set_far(false); } away.age = 0; pos = rope_pos = accepted = flip = prev.n = 0; earning = 2; resting = 0; if (fl) fl->clear(); auto clear = [&](int l) { if (recurrent(l)) q.memset(state(l), 0, REC); }; for (int l = 0; l < C::LAYERS; l++) clear(l); loop_layers(clear); think_end = INT64_MAX; if constexpr (HYPER) { past[0] = past[1] = -1; hyper_state(0, false, [&](void* p, size_t n) { q.memset(p, 0, n); }); } m.settle(); q.wait_and_throw(); }

    // Tokens mixed with image rows, see module_api.h. The drafters see such a stretch at plain positions, which can only cost them a few guesses.
    void feed(const int* t, int n, const float* rows, const int* at, int next) {
        if (n < 1 || (n > 4 && (!batch || n > batch || n % 32)) || !rows || !at) throw std::logic_error("feed: bad batch");
        given = rows; where = at; then = next; if (n > 4) bulk(t, n); else for (int i = 0, T; i < n; i += T) { T = std::min<int>(WIDE ? wide_pass() : W, n - i); if (pass_size(T) != T) T = pass_size(T) / 2; where = at + i * 3; pass(t + i, T); settle(T); } given = nullptr; where = nullptr; for (int& x : prev.t) x = std::max(x, 0); rope_pos = next; prev.rope = next - prev.n;
    }
    int eval(const int* tokens, int n, float* logits) {
        // Wide experts run passes of one token only: the first kernels for 2 to 8 reset the driver (2026-12-21), see
        // kernels_wide.hpp. Batches take all but the last 32 tokens or fewer, so that few go one at a time.
        int T = 0, i = 0; while (batch && n - i > (WIDE ? 32 : 64)) { const int k = std::min(batch, (n - i - 1) / 32 * 32); bulk(tokens + i, k); i += k; }  // at least one token goes the usual way, and leaves the prediction
        for (; i < n; i += T) { T = std::min<int>(WIDE ? wide_pass() : W, n - i); if (pass_size(T) != T) T = pass_size(T) / 2; pass(tokens + i, T); settle(T); }
        launch(Head, T); if (logits) q.memcpy(host_logits, LOGIT + size_t(T - 1) * C::VOCAB, size_t(C::VOCAB) * 4); q.memcpy(host_next, NEXT + T - 1, 4).wait_and_throw();
        if (logits) std::memcpy(logits, host_logits, size_t(C::VOCAB) * 4); return last_next = *host_next;
    }
    // Feeds `token`, guesses up to `size` more with the MTP layer, and checks them all in one pass. out receives the tokens that really
    // follow, 1 to size + 1 of them: every guess up to the first wrong one is kept, and the check itself supplies one more.
    // All but the last of them are then already in the context.
    // Drafting with DFlash2 costs about 0.6 of a plain pass per round, so it has to earn that. When too few of the latest guesses were right,
    // which is common in prose, it rests for some tokens and then tries again.
    double earning = 2; int resting = 0;
    void learn(int right) { earning += (right - earning) * 0.2; if (earning < 0.7) { resting = 24; earning = 1.1; } }
    int guesses(int size) const {  // how many of `size` guesses the next pass can check
        size = std::min<int>({size, W - 1, ctx - pos - 1}); if (fl) { if (resting > 0) return 0; while (size > 0 && pass_size(size + 1) != size + 1) size--; return std::max(size, 0); } return m.side && prev.n ? std::max(size, 0) : 0;
    }
    // Guesses that come from outside, for the next draft() or propose(): see echo.hpp. Returns how many of them that will check.
    int hints[W], hint_n = 0;
    int leave_out(const int* w) requires (C::EXPERTS > 0) { Thin t{std::max(w[0], 0) /* autoprune: here no expert waits on the drive */, w[1], w[2] != 0, w[3] != 0, w[4] != 0, w[5], {}}; t.layer.assign(C::LAYERS, {-1, -1}); for (int l = 0; l < std::min(w[6], C::LAYERS); l++) t.layer[l] = {w[7 + 2 * l], w[8 + 2 * l]}; return thin(t); }  // w: the numbers of Thin in serve.hpp
    int leave_out(int percent) requires (C::EXPERTS > 0) { Thin t = thinned; t.prune = percent; return thin(t); }
    int hint(const int* g, int n) { hint_n = 0; if (!g) return W - 1; n = std::min({n, W - 1, ctx - pos - 1, WIDE ? wide_pass() - 1 : W - 1}); while (n > 0 && pass_size(n + 1) != n + 1) n--; hint_n = std::max(n, 0); std::copy(g, g + hint_n, hints); return hint_n; }
    int hinted(int token, int* t) { const int n = std::exchange(hint_n, 0); if (n) { t[0] = token; std::copy(hints, hints + n, t + 1); pass(t, n + 1); launch(Head, n + 1); } return n; }
    int draft(int token, int size, int* out) {
        int t[W]; const int given_n = hinted(token, t); size = given_n ? given_n : guesses(size); if (size < 1) { if (resting) resting--; out[0] = eval(&token, 1, nullptr); return 1; }
        if (!given_n) guess(token, size, t); const double t1 = Model::secs(); q.memcpy(host_next, NEXT, (size + 1) * 4).wait_and_throw(); check_s += Model::secs() - t1;
        int n = 0; while (n < size && host_next[n] == t[n + 1]) n++; settle(n + 1); if (!given_n) { rounds[n]++; learn(n); } std::copy(host_next, host_next + n + 1, out); last_next = out[n]; return n + 1;
    }
    // The same in two steps, for a caller that picks tokens itself (sampling). propose() leaves the guesses in t[1..n] and returns n, with
    // the model's scores after each of t[0..n]. accept(k) then keeps t[0..k-1]. Picking each token from its scores and keeping a guess
    // only when it is the token picked gives exactly the distribution that plain sampling gives.
    int propose(int token, int size, int* t, const float** logits) {
        if (pos + 1 > ctx) throw std::runtime_error("the context is full"); by_hint = hinted(token, t); size = by_hint ? by_hint : guesses(size);
        if (by_hint) {} else if (size) guess(token, size, t); else { if (resting) resting--; t[0] = token; pass(t, 1); launch(Head, 1); } q.memcpy(host_logits, LOGIT, size_t(size + 1) * C::VOCAB * 4).wait_and_throw(); proposed = size + 1; *logits = host_logits; return size;
    }
    void accept(int n) { if (n < 1 || n > proposed) throw std::logic_error("nothing to accept"); if (proposed > 1 && !by_hint) { rounds[n - 1]++; learn(n - 1); } proposed = 0; settle(n); }
    void ahead(const int* t, int n) { if constexpr (HYPER) if (grams) grams->ahead(t, n, past); }  // the prompt that is about to be read
    // Reads n prompt tokens (a multiple of 32, up to `batch`) and leaves no prediction. For a caller that wants to watch or stop a long read.
    void read(const int* t, int n) { if (!batch || n < 32 || n > batch || n % 32) throw std::logic_error("read: bad batch"); bulk(t, n); }
    // Checkpoints: going back to an earlier point of the conversation. The KV cache needs no copy, since rows are only added; what has to be
    // kept is the recurrent layers' state. Valid until a row before it is overwritten, or reset(). A whole checkpoint has the rows too, so it is
    // always valid: for putting one conversation aside while another uses the context.
    struct MarkTop { int pos, rope, accepted, flip, last, pn, pp, pr, pt[W]; bool whole; }; struct Mark : MarkTop { std::unique_ptr<uint8_t[]> data; size_t size = 0; };
    size_t mark_bytes(bool whole) const { return mark_bytes(whole, pos); }
    size_t mark_bytes(bool whole, int pos) const { size_t n = size_t(W) * E * 4; if (whole && rq) n += rq->raw_bytes(packed_at(pos)); if (whole) for (int l = 0; l < m.blocks; l++) if (!recurrent(l)) n += size_t(pos - packed_at(pos)) * (row_bytes(kcs[l].fmt) + row_bytes(vcs[l].fmt)); for (int l = 0; l < C::LAYERS; l++) if (recurrent(l)) n += REC; for (int p = 1; p < loop_T; p++) for (int l = LC0; l < LC1; l++) n += recurrent(l) ? REC : whole ? size_t(pos) * (row_bytes(kcs[l].fmt) + row_bytes(vcs[l].fmt)) : 0;
        if constexpr (HYPER) n += hyper_bytes(pos, whole); return n; }
    Mark* mark(bool whole) {
        flush(); q.wait_and_throw(); if (whole) rebase(packed_at(pos)); auto k = std::make_unique<Mark>(Mark{{pos, rope_pos, accepted, flip, last_next, prev.n, prev.pos, prev.rope, {}, whole}, std::make_unique_for_overwrite<uint8_t[]>(mark_bytes(whole)), mark_bytes(whole)}); std::copy(prev.t, prev.t + W, k->pt);
        marked(*k, true); return k.release();
    }
    Mark* unpack(const void* head, size_t head_size, size_t size) {  // a checkpoint that was kept in a file; the caller fills in its data
        auto k = std::make_unique<Mark>(); if (head_size != sizeof(MarkTop)) throw std::runtime_error("a checkpoint of another version"); std::memcpy(static_cast<MarkTop*>(k.get()), head, sizeof(MarkTop)); if (!k->pn) k->pp = k->pr = 0;  // nothing to draft from: the position is that of an earlier conversation
        if (k->pos < 0 || k->pos >= ctx || k->rope < 0 || k->accepted < 0 || k->accepted > W || (k->flip & ~1) || k->last < 0 || k->last >= C::VOCAB || k->pn < 0 || k->pn > W || k->pp < 0 || k->pp > k->pos || size != mark_bytes(k->whole, k->pos)) throw std::runtime_error("a damaged checkpoint");
        k->data = std::make_unique_for_overwrite<uint8_t[]>(size); k->size = size; return k.release();
    }
    void rewind(Mark& k) {
        if (!k.whole && k.pos > pos) throw std::logic_error("cannot go forward to a checkpoint"); q.wait_and_throw(); if (k.whole) rooms(k.pos); marked(k, false); if (!k.whole && k.pos < base) { pos = k.pos; rebase(packed_at(k.pos)); }
        away.age = 0; pos = k.pos; rope_pos = k.rope; accepted = k.accepted; flip = k.flip; last_next = k.last; prev.n = k.pn; prev.pos = k.pp; prev.rope = k.pr; std::copy(k.pt, k.pt + W, prev.t); proposed = 0; if (fl) fl->back(pos);
    }
    uint64_t cpu_done() const { return cpu_n; }  // expert runs that the CPU computed
    struct Status { int pos, ctx, resident, experts, experts_ram, lodging; double planned, runtime, dense, hot, free, uses = 0, uses_ram = 0, copied = 0; };
    uint64_t copied_n = 0;  // experts copied from system RAM to the staging area, reading prompts
    // Expert runs since loading: all of them, and those whose weights were in system RAM (not in VRAM, not lodged in unused cache).
    void expert_use(double& all, double& cold) {
        all = cold = 0; if constexpr (MOE) { std::vector<uint32_t> c(size_t(C::LAYERS) * C::EXPERTS); q.memcpy(c.data(), USES, c.size() * 4).wait_and_throw(); std::vector<uint8_t> in(c.size()); for (size_t i = 0; i < m.lodging; i++) if (m.lodgers[i].id < int(in.size())) in[m.lodgers[i].id] = 1; for (int l = 0; l < C::LAYERS; l++) for (int e = 0; e < C::EXPERTS; e++) { double n = c[size_t(l) * C::EXPERTS + e]; all += n; if (!m.moe[l].vram[e] && !in[size_t(l) * C::EXPERTS + e]) cold += n; } }
    }
    uint64_t told[4] = {}; double told_heat() const { double s = 0; for (double h : heat) s += h; return s; }
    void tell_moves() {  // B4A_STATS: how the trading of experts went since the last time
        static const bool on = std::getenv("B4A_STATS") != nullptr; if (!on || moved_n == told[0]) return; const uint64_t n = moved_n - told[0], one = moves_n - told[1]; int out = 0, twice = 0; for (size_t i = 0; i < m.lodging; i++) { const int id = m.lodgers[i].id; if (m.moe[m.layer_of(id)].vram[m.in_layer(id)]) twice++; } for (auto& L : m.moe) out += int(std::count(L.vram.begin(), L.vram.end(), 0));
        std::fprintf(stderr, "[experts] %d tokens: %.1f from RAM in a pass of one, %.2f moved in per token; %d outside VRAM, %d lodge, %d of them twice; heat %.1f; recordings: %d renewed, %.0f ms making them\n", int(n), one ? double(missed - told[2]) / one : 0.0, double(moved - told[3]) / n, out, int(m.lodging), twice, told_heat(), int(renewed), record_s * 1e3); told[0] = moved_n; told[1] = moves_n; told[2] = missed; told[3] = moved;
    }
    Status status() { tell_moves(); Status s = status0(); expert_use(s.uses, s.uses_ram); s.copied = double(copied_n); return s; }
    uint64_t rot_bytes() const { return rq ? rq->bytes() : 0; }  // RotQuant takes its memory by itself
    Status status0() { return {pos, ctx, rq ? ctx : resident, int(m.hot + m.cold), int(m.cold) - int(m.lodging), int(m.lodging), gib(m.vram.planned() + rot_bytes()), gib(m.runtime_bytes + rot_bytes()), gib(m.dense_bytes), gib(m.hot_bytes), gib(free_vram(q))}; }
    // Saves or restores the whole conversation. The file does not depend on how the cache is split between VRAM and RAM.
    int session(const std::string& path, bool save) {
        flush(); q.wait_and_throw(); std::unique_ptr<FILE, int (*)(FILE*)> f(fopen(path.c_str(), save ? "wb" : "rb"), fclose); if (!f) throw std::runtime_error("cannot open " + path);
        auto io = [&](void* p, size_t n) { if ((save ? fwrite(p, 1, n, f.get()) : fread(p, 1, n, f.get())) != n) throw std::runtime_error(path + (save ? ": could not write" : ": file is too short")); };
        struct Top { char magic[8], sig[24], kv[16]; int pos, rope, accepted, flip, next, mtp, pn, pp, pr, pt[W]; double scale; } h{}, want{}; std::memcpy(want.magic, "B4ASESS1", 8); snprintf(want.sig, 24, "%s", C::signature); snprintf(want.kv, 16, "%s", kv_text.c_str());
        if (save) { h = want; h.pos = pos; h.rope = rope_pos; h.accepted = accepted; h.flip = flip; h.next = last_next; h.mtp = bool(m.side); h.pn = prev.n; h.pp = prev.pos; h.pr = prev.rope; std::copy(prev.t, prev.t + W, h.pt); h.scale = rope_scale; } io(&h, sizeof h);
        if (!save) { if (std::memcmp(h.magic, want.magic, 8) || std::memcmp(h.sig, want.sig, 24)) throw std::runtime_error(path + ": not a session of this model"); if (std::memcmp(h.kv, want.kv, 16) || h.scale != rope_scale) throw std::runtime_error(path + ": saved with another cache format or position scale"); if (m.side && !h.mtp) throw std::runtime_error(path + ": saved without the MTP layer");
            if (h.pos < 0 || h.pos >= ctx || h.accepted < 0 || h.accepted > W || h.pn < 0 || h.pn > W || (h.flip & ~1) || h.pp < 0 || h.pp > h.pos) throw std::runtime_error(path + ": does not fit this context, or is damaged"); reset(); rooms(h.pos); if (rq) { base = packed_at(h.pos); rq->use(base); set_far(base > 0); } } else rebase(packed_at(pos));
        struct Staging { sycl::queue& q; uint8_t* p; ~Staging() { sycl::free(p, q); } } s{q, sycl::malloc_host<uint8_t>(64 * MiB, q)}; if (!s.p) throw std::runtime_error("no memory to copy the session");
        auto move = [&](void* p, size_t n) { auto* d = static_cast<uint8_t*>(p); for (size_t o = 0; o < n; o += 64 * MiB) { const size_t k = std::min<size_t>(64 * MiB, n - o); if (save) q.memcpy(s.p, d + o, k).wait_and_throw(); io(s.p, k); if (!save) q.memcpy(d + o, s.p, k).wait_and_throw(); } };
        move(X, size_t(W) * E * 4); if (rq) rq->raw(base, move);
        auto one = [&](int l) { if (recurrent(l)) move(state(l), REC); else for (KvHalf* k : {&kcs[l], &vcs[l]}) { const size_t w = size_t(C::KV_HEADS) * kv_bytes(k->fmt), c = size_t(C::KV_HEADS) * kv_scales(k->fmt) * 2; const int r = h.pos - base, a = std::min(r, resident), b = r - a;
            move(k->d[0], a * w); if (b) move(k->d[1], b * w); move(k->s[0], a * c); if (b) move(k->s[1], b * c); } }; for (int l = 0; l < m.blocks; l++) one(l); loop_layers(one);
        if constexpr (HYPER) { io(past, sizeof past); hyper_state(h.pos, true, move); }
        if (!save) { away.age = 0; pos = h.pos; rope_pos = h.rope; accepted = h.accepted; flip = h.flip; last_next = h.next; prev.n = h.pn; prev.pos = h.pp; prev.rope = h.pr; std::copy(h.pt, h.pt + W, prev.t); if (fl) fl->clear(pos); }  // the DFlash2 drafter starts over, and has its window back after 2048 tokens
        return last_next;
    }
    // Continues at another position, with `cached` tokens in the cache. New rows are blank: they cost time but carry nothing.
    void seek(int cached, int position) {
        if (cached < pos || cached >= ctx || position < 0 || (rq && cached != pos)) throw std::runtime_error("cannot move there"); q.wait_and_throw(); rooms(cached); prev.n = 0;
        auto blank = [&](int l) { if (cached > pos && !recurrent(l)) for (KvHalf* k : {&kcs[l], &vcs[l]}) for (int f = 0; f < 2; f++) { const int a = std::max(pos, f ? resident : 0) - (f ? resident : 0), b = std::min(cached, f ? ctx : resident) - (f ? resident : 0); const size_t w = size_t(C::KV_HEADS) * kv_bytes(k->fmt), c = size_t(C::KV_HEADS) * kv_scales(k->fmt); if (b > a) { q.memset(k->d[f] + a * w, 0, (b - a) * w); q.memset(k->s[f] + a * c, 0, (b - a) * c * 2); } }
            if (HYPER && l < C::LAYERS && !recurrent(l) && cached > pos) q.memset(keys[l] + size_t(pos / 4) * q4::ID, 0, size_t(cached / 4 - pos / 4) * q4::ID * 2); }; for (int l = 0; l < m.blocks; l++) blank(l); loop_layers(blank);
        q.wait_and_throw(); away.age = 0; pos = cached; rope_pos = position; if (fl) fl->clear(pos);
    }
    void trace(int token) {
        if constexpr (HYPER) { ready(pos + 1); rooms(pos + 1); upload(&token, 1, pos, rope_pos, host_x, host_win, EMB, WIN); grams->look_up(&token, 1, past, host_gram); q.memcpy(GR, host_gram, E * 4); int parts, runs; shape(bucket, parts, runs); q4::spread(q, 1, EMB, X); std::vector<float> a(q4::R);
            for (int l = 0; l < C::LAYERS; l++) { layer_h<1>(l, WIN, parts, runs); q.wait_and_throw(); std::vector<float> keep(E); q.memcpy(NF, Y1, E * 4); q4::mean(q, 1, X, NF); q.memcpy(a.data(), NF, E * 4); q.memcpy(keep.data(), Y1, E * 4).wait_and_throw(); double s = 0, u = 0; for (int i = 0; i < E; i++) { s += a[i]; u += keep[i]; } printf("layer-%d streams %.4f %.4f %.4f sum %.6f, experts %.4f %.4f %.4f sum %.6f\n", l, a[0], a[1], a[2], s, keep[0], keep[1], keep[2], u); }
            mix<1>("output_hc", *this, 1, X, Y1, Y2, LO, {TA, {}, {}, nullptr}); kernels<1>(Head, parts, runs); int nx; q.memcpy(&nx, NEXT, 4).wait_and_throw(); printf("next %d\n", nx); fflush(stdout); prev.t[0] = token; settle(1); return; } else {
        ready(pos + 1); rooms(pos + 1); upload(&token, 1, pos, rope_pos, host_x, host_win, X, WIN); int parts, runs; shape(bucket, parts, runs); std::vector<float> a(E), b(E), c(E);
        auto show = [&](const char* name, int l) { q.memcpy(a.data(), X, E * 4); q.memcpy(b.data(), Y1, E * 4); q.memcpy(c.data(), Y2, E * 4).wait_and_throw(); if (!MOE) std::fill(c.begin(), c.end(), 0.0f); double s = 0; for (int i = 0; i < E; i++) { a[i] += b[i] + c[i]; s += a[i]; } printf("%s-%d %.4f %.4f %.4f %.4f %.4f %.4f sum %.6f\n", name, l, a[0], a[1], a[2], a[E - 3], a[E - 2], a[E - 1], s); };
        for (int l = 0; l < C::LAYERS; l++) { if constexpr (MOE) layer<1>(l, X, l == 0, WIN, parts, runs); else layer_t<1>(l, X, l == 0, WIN, parts, runs); show("l_out", l); }
        if constexpr (MOE) add_norm_quant<E, 1>(q, X, Y1, Y2, f32("output_norm.weight"), C::EPS, A, nullptr); else norm(q, 1, X, Y1, f32("output_norm.weight"), sign<E>(), C::EPS, TA, nullptr); kernels<1>(Head, parts, runs); int nx; q.memcpy(&nx, NEXT, 4).wait_and_throw(); printf("next %d\n", nx); fflush(stdout); settle(1); }
    }
    void save_profile(const std::string& path) {
        if (!MOE) throw std::runtime_error("this model has no experts"); if (!left_out.empty()) return;  // pruning changed what was used
        std::vector<uint32_t> c(size_t(C::LAYERS) * C::EXPERTS); q.memcpy(c.data(), USES, c.size() * 4).wait_and_throw(); FILE* f = fopen(path.c_str(), "wb"); uint32_t magic = 0x50453451u; bool ok = f && fwrite(&magic, 4, 1, f) == 1 && fwrite(c.data(), 4, c.size(), f) == c.size(); if (f) ok = fclose(f) == 0 && ok; if (!ok) throw std::runtime_error("could not write " + path);
    }
    std::string stats() {
        double all, cold; expert_use(all, cold);
        std::ostringstream s; s.precision(2); s << std::fixed << "context " << ctx << " (" << (rq ? ctx : resident) << " in VRAM, KV " << kv_text << (rope_scale > 1 ? ", positions scaled " + std::to_string(rope_scale).substr(0, 4) + "x" : "") << ") | VRAM " << gib(m.vram.planned() + rot_bytes()) << " GiB (runtime " << gib(m.runtime_bytes + rot_bytes()) << ", dense " << gib(m.dense_bytes); if constexpr (MOE) s << ", experts " << gib(m.hot_bytes); s << "), free " << gib(free_vram(q)) << " GiB" << m.vram.moved() << spill.about() << " | "; if constexpr (MOE) s << m.cold - int(m.lodging) << " of " << m.hot + m.cold << " experts in RAM (" << m.lodging << " more lodge in unused cache), used " << (moves_n ? double(missed) / moves_n : all ? cold / all * C::LAYERS * C::EXPERTS_USED : 0) << " times per token"; if (m.asked) s << ", " << 100 - 100.0 * m.fetched / m.asked << "% of choices found in VRAM, " << m.fetch_s * 1e3 / std::max<uint64_t>(m.fetched, 1) << " ms for each other (" << m.from_plain << " from ordinary RAM, " << m.from_file << " from the file, of " << m.fetched << "; from the file: reading " << m.lift_read * 1e3 / std::max(1, int(m.lift_n)) << " ms, packing " << m.lift_pack * 1e3 / std::max(1, int(m.lift_n)) << " ms)"; if (cut_n) s << "; a pass: launching " << cut_launch * 1e3 / cut_n << " ms, waiting for the routers " << cut_wait * 1e3 / cut_n << ", fetching " << cut_bring * 1e3 / cut_n; if (moves_n) s << " when writing, " << double(moved) / moved_n << " moved in per token, " << move_s * 1e3 / moved_n << " ms choosing"; if constexpr (MOE) s << " | "; s << "recording " << record_s << " s"; if (arrivals.looks && std::getenv("B4A_STATS")) s << " | activations came after the choice " << arrivals.late << " of " << arrivals.looks << " times";
        if (bulk_n) { s << " | " << bulk_n << " prompt tokens in batches of " << batch << " at " << double(bulk_n) / bulk_s << " tok/s"; for (auto& [k, t] : laps) s << "\n    " << k << ": " << t * 1e6 / double(bulk_n) << " us per token"; }
        if constexpr (HYPER) if (prof) { q.wait_and_throw(); for (int k = 0; k < 2; k++) if (launches[k]) s << "\n    launching a " << (k ? "head" : "body") << " takes the CPU " << launch_s[k] * 1e3 / launches[k] << " ms"; s << time_hyper<1>(); if constexpr (!WIDE) s << time_hyper<4>() << time_hyper<8>(); }  // wide: passes of 4 and 8 reset the driver
        if constexpr (!MOE) if (prof) { q.wait_and_throw(); s << time_parts<1>() << time_parts<2>() << time_parts<4>() << time_parts<8>(); }
        if constexpr (HYPER) if (gram_n) s << " | n-gram table: " << gram_s * 1e3 / double(gram_n) << " ms per token";
        uint64_t n = 0; for (uint64_t r : rounds) n += r; if (n) { s << " | drafts: " << n << " rounds, right"; for (int i = 0; i < W; i++) s << (i ? "/" : " ") << rounds[i]; s << " times for 0 to " << W - 1 << " tokens, " << draft_s * 1e3 / double(n) << " ms drafting + " << check_s * 1e3 / double(n) << " ms checking each"; }
        return s.str();
    }
};
} // namespace b4a
