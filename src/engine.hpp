// Runs a Qwen3.5-style hybrid model: with experts, or dense with ternary weights. 1 to WINDOW tokens per pass, optionally drafting with its MTP layer. Long prompts go through bulk(). C is the module's generated Config.
#pragma once
#include "kernels_batch.hpp"
#include "kernels_ternary.hpp"
#include "draft_flash.hpp"
#include "loader.hpp"
#include "module_lists.hpp"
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
    if (t.type == 30) { for (int i = 0; i < K; i++) out[i] = sycl::bit_cast<float>(uint32_t(rd16(p + 2 * i)) << 16); return; }
    if (t.type == 0) { std::memcpy(out, p, size_t(K) * 4); return; }
    if (with_tfmt(t.type, [&]<TFmt F> { tern_row<F>(p, K, out); })) return;
    if (t.type == 2) { for (int b = 0; b < K / 32; b++, p += 18) { const float s = float(half_to_float(rd16(p))); for (int i = 0; i < 16; i++) { out[b * 32 + i] = s * float((p[2 + i] & 15) - 8); out[b * 32 + 16 + i] = s * float((p[2 + i] >> 4) - 8); } } return; }
    thread_local std::vector<int> w; thread_local std::vector<double> s, m; w.resize(K); s.resize(K / 16); m.resize(K / 16);
    if (!with_dfmt(t.type, [&]<DFmt F> { decode_row<F>(p, K, w.data(), s.data(), m.data()); })) throw std::runtime_error("no decoder for the token embedding format");
    for (int i = 0; i < K; i++) out[i] = float(s[i / 16] * w[i] - m[i / 16]);
}

// The cache formats we build kernels for, largest first.
struct KvPair { const char* name; KvQ k, v; };
inline constexpr KvPair kKvPairs[] = {{"int8", KvQ::Int8, KvQ::Int8}, {"int8/int4", KvQ::Int8, KvQ::Int4}, {"int4", KvQ::Int4, KvQ::Int4}, {"tq4", KvQ::TQ4, KvQ::TQ4},
                                      {"tq4/tq3", KvQ::TQ4, KvQ::TQ3}, {"tq3", KvQ::TQ3, KvQ::TQ3}, {"tq3/tq2", KvQ::TQ3, KvQ::TQ2}, {"tq2", KvQ::TQ2, KvQ::TQ2}};
inline const KvPair& find_kv(const std::string& n) { for (auto& p : kKvPairs) if (n == p.name) return p; std::string all; for (auto& p : kKvPairs) all += std::string(all.empty() ? "" : ", ") + p.name; throw std::runtime_error("unknown KV cache format " + n + "; choose from " + all); }

template <class C> class Engine {
    static constexpr int E = C::EMBD, QKV = (2 * C::K_HEADS + C::V_HEADS) * C::STATE, VD = C::V_HEADS * C::STATE, AD = C::HEADS * C::HEAD_DIM, KV = C::KV_HEADS * C::HEAD_DIM, RING = 64, W = WINDOW, STATE_F = C::V_HEADS * C::STATE * C::STATE, AB = 2 * W * 2 * C::V_HEADS;
    static constexpr bool MOE = C::EXPERTS > 0;
    static constexpr uint64_t SCRATCH = (MOE ? 64 : 192) * MiB, REC = (uint64_t(STATE_F) + uint64_t(3 + W) * QKV + uint64_t(2 * W) * QKV + AB) * 4;  // recurrent layer: state, convolution inputs, projections, alpha and beta
    static_assert(MOE ? VD == 4096 && AD == 4096 && E == 2048 && C::FF == 512 : VD == 6144 && AD == 6144 && E == 5120 && C::FF == 17408, "the kernels are only tuned for these widths so in_ram");
    // Memory for reading prompts. Most of it holds one value set per token of the batch; the first part of each layer runs in slices of SLICE tokens.
    static constexpr int SLICE = 512, PAD = 7 * C::EXPERTS; static constexpr size_t STAGE = 32 * MiB;
    struct Bulk {
        float *GO; ActT TA, TO, TD;  // ternary models only
        float *PX, *Y1, *Y2, *NF, *LG, *WT, *G5, *U5, *QK, *PJ, *Z, *O, *AL, *BE, *QS; ActB A, AS, H, AO, AE; int* IDS; half *HF, *YE; uint32_t *ENT, *QI; Job* JOB; Step<C::ROPE_DIM>* ST; uint8_t* STG;
        size_t layout(uint8_t* base, int B) {
            size_t used = 0; auto take = [&]<class T>(T*& p, size_t n) { p = reinterpret_cast<T*>(base + used); used = (used + n * sizeof(T) + 63) & ~size_t(63); }; auto act = [&](ActB& a, size_t n, int K) { take(a.q, n * K); take(a.s, n * (K / 16)); };
            if constexpr (!MOE) { auto tern = [&](ActT& a, size_t n, int K) { take(a.q, n * K); take(a.d, n * (K / 128)); take(a.s, n * (K / 128)); };
                const size_t n = size_t(B), s = std::min(B, SLICE); take(PX, (n + 1) * E); PX += base ? E : 0; take(Y1, n * E); take(ST, n); take(NF, s * E); take(QK, s * std::max(QKV, 2 * AD)); take(PJ, s * QKV); take(Z, s * VD); take(O, s * VD); take(GO, s * VD); take(AL, s * C::V_HEADS); take(BE, s * C::V_HEADS);
                take(QI, s * AD / 4); take(QS, s * C::HEADS * 4); take(G5, s * C::FF); take(U5, s * C::FF); tern(TA, s, E); tern(TO, s, AD); tern(TD, s, C::FF); return used; }
            const size_t n = size_t(B), s = std::min(B, SLICE), U = C::EXPERTS_USED; take(PX, (n + 1) * E); PX += base ? E : 0; take(Y1, n * E); take(Y2, n * E); take(NF, n * E); take(LG, n * C::EXPERTS); take(WT, n * U); take(G5, n * C::FF); take(U5, n * C::FF); act(A, n, E); act(AS, n, C::FF); act(H, n * U + PAD, C::FF); act(AE, n * U + PAD, E); take(IDS, n * U); take(HF, (n * U + PAD) * C::FF); take(YE, n * U * E); take(ENT, n * U + PAD); take(JOB, n * U / 32 + C::EXPERTS + 1); take(ST, n);
            take(QK, s * QKV); take(PJ, s * QKV); take(Z, s * VD); take(O, s * VD); take(AL, s * C::V_HEADS); take(BE, s * C::V_HEADS); act(AO, s, 4096); take(QI, s * AD / 4); take(QS, s * C::HEADS * 4); take(STG, STAGE); return used; }
    };
    static bool recurrent(int l) { return l < C::LAYERS && (l + 1) % C::ATTN_EVERY != 0; }
    static uint64_t row_bytes(KvQ f) { return uint64_t(C::KV_HEADS) * (kv_bytes(f) + 2 * kv_scales(f)); }  // per token, for K or V
    static std::vector<uint64_t> parts_for(int resident, const KvPair& f, int blocks, int batch) {  // per layer: recurrent state, or K, V and their scales; scratch last
        std::vector<uint64_t> v; for (int l = 0; l < blocks; l++) if (recurrent(l)) v.push_back(REC); else { for (KvQ h : {f.k, f.v}) v.push_back(uint64_t(resident) * C::KV_HEADS * kv_bytes(h)); v.push_back(uint64_t(resident) * C::KV_HEADS * 2 * (kv_scales(f.k) + kv_scales(f.v))); } v.push_back(SCRATCH); if (batch) v.push_back(Bulk().layout(nullptr, batch)); return v; }
    static int attn_layers(int blocks) { int n = 0; for (int l = 0; l < blocks; l++) n += !recurrent(l); return n; }
    static LoadOptions with_parts(LoadOptions o, int ctx, int resident, const KvPair& f, bool share, int batch, flash::Flash* fl) { if (fl) { o.draft = o.mtp; o.mtp.clear(); } const int blocks = C::LAYERS + !o.mtp.empty(); o.runtime_parts = parts_for(resident, f, blocks, batch); if (fl) for (uint64_t n : fl->parts(batch)) o.runtime_parts.push_back(n);
        for (int l = 0, part = 0; l < blocks; l++) if (recurrent(l)) part++; else { for (KvQ h : {f.k, f.v}) { const uint64_t w = uint64_t(C::KV_HEADS) * kv_bytes(h); if (share) o.rooms.push_back({part, resident * w, w}); part++; } part++; }
        o.extra_ram = uint64_t(ctx - resident) * (row_bytes(f.k) + row_bytes(f.v)) * attn_layers(blocks); return o; }
    using Graph = ex::command_graph<ex::graph_state::executable>; using Win = Window<C::ROPE_DIM>;
    enum Kind { Body, Head, MtpMain, MtpChain, MtpHead, KINDS };  // MtpMain reads the model's hidden states, MtpChain the layer's own

    sycl::queue q; std::unique_ptr<flash::Flash> fl; std::vector<int> taps;  // a DFlash2 drafter, and the layers whose input it reads
    int ctx, resident; Model m; int pos = 0, rope_pos = 0, bucket = 0; double rope_scale = 1, rope_mix[C::ROPE_DIM / 2], rope_gain = 1; std::vector<int> part_of; std::string kv_text; std::vector<KvHalf> kcs, vcs; int8_t* QI; std::unique_ptr<Graph> graphs[KINDS][W + 1]; double record_s = 0;
    int accepted = 0, flip = 0, slot = 0, last_next = 0;                  // what the next pass must know about the last one
    struct { int n = 0, pos = 0, rope = 0, t[W] = {}; } prev;            // the last pass's real tokens: the MTP layer has not seen them yet
    Win *WIN, *MWIN, *host_win, *host_mwin; float *host_x, *host_mx, *host_logits; int* host_next; uint64_t rounds[W] = {}; double draft_s = 0, check_s = 0;
    Bulk b{}; int batch = 0; float* host_px = nullptr; Step<C::ROPE_DIM>* host_st = nullptr; int* host_ids = nullptr; uint32_t* host_ent = nullptr; Job* host_job = nullptr; uint64_t bulk_n = 0; double bulk_s = 0;
    const bool prof = std::getenv("B4A_PROF") != nullptr, bf16 = std::getenv("B4A_BF16") != nullptr; std::map<std::string, double> laps; double lap_at = 0;
    uint8_t* scratch; uint64_t used = 0;
    float *X, *MX, *EMB, *Y1, *Y2, *NF, *QK, *Z, *AL, *BE, *O, *QS, *QG, *KI, *VI, *PM, *PS, *PV, *LG, *WT, *G5, *U5, *LOGIT, *TMP; int *IDS, *NEXT; uint32_t* USES; ActK A, AO, H, AS; ActT TA{}, TO{}, TD{}; float *GO = nullptr, *SG[3] = {}; uint16_t* pairs; std::map<uint32_t, uint32_t*> grids;

    template <class T> T* take(size_t n) { uint64_t at = used; used = (used + n * sizeof(T) + 63) & ~uint64_t(63); if (used > SCRATCH) throw std::logic_error("scratch is too small"); return reinterpret_cast<T*>(scratch + at); }
    ActK act(int K) { K *= W; return {take<uint32_t>(K / 4), take<float>(K / 32), take<uint32_t>(K / 32)}; }
    ActT act_t(int K) { K *= W; return {take<int8_t>(K), take<float>(K / 128), take<int>(K / 128)}; }
    template <int K> const float* sign() const { return SG[K == E ? 0 : K == AD ? 1 : 2]; }
    // A token's input vector. Ternary models store their table transformed.
    void embed(int id, float* out) const { embed_row(m.dense.at("token_embd.weight"), id, out); if constexpr (!MOE) { hadamard1024(out, E); const float* s = m.signs.at(E).data(); for (int i = 0; i < E; i++) out[i] *= s[i]; } }
    std::string blk_(int l, const char* n) const { return "blk." + std::to_string(l) + "." + n; }
    const float* f32(const std::string& n) const { auto& d = m.dense.at(n); if (d.type != 0) throw std::runtime_error(n + ": expected F32"); return reinterpret_cast<const float*>(d.ptr); }
    float* state(int l) const { return reinterpret_cast<float*>(m.runtime_ptrs[part_of[l]]); }
    float* hist(int l) const { return state(l) + STATE_F; }
    float* proj(int l) const { return hist(l) + (3 + W) * QKV; }
    float* alpha_beta(int l) const { return proj(l) + 2 * W * QKV; }

    // The rotation for one position, in double precision: float angles near position 1,000,000 are off by up to 0.03 radians.
    // Beyond the trained context, YaRN slows the low frequencies and leaves the high ones alone (as llama.cpp does).
    void set_rope(double scale) {
        rope_scale = scale; const int n = C::ROPE_DIM; const double orig = double(m.file.arch_int("context_length", 262144)), lb = std::log(double(C::ROPE_BASE)), pi = 3.14159265358979323846;
        auto dim = [&](double turns) { return n * std::log(orig / (turns * 2 * pi)) / (2 * lb); }; const double lo = std::max(0.0, std::floor(dim(32))), hi = std::min(n - 1.0, std::ceil(dim(1)));
        for (int i = 0; i < n / 2; i++) { const double f = std::exp(-2.0 * i / n * lb), mix = 1 - std::clamp((i - lo) / std::max(0.001, hi - lo), 0.0, 1.0); rope_mix[i] = scale > 1 ? f / scale * (1 - mix) + f * mix : f; }
        rope_gain = scale > 1 ? 1 + 0.1 * std::log(scale) : 1;
    }
    void fill_step(Step<C::ROPE_DIM>& s, int pos, int rope_pos) const { for (int i = 0; i < C::ROPE_DIM / 2; i++) { const double a = double(rope_pos) * rope_mix[i]; s.c[i] = float(std::cos(a) * rope_gain); s.s[i] = float(std::sin(a) * rope_gain); } s.pos = pos; }

    template <int T> void dense(const std::string& n, ActK x, float* y) {
        auto& d = m.dense.at(n); const bool ok = pick(typename C::Dense{}, [&](auto k) { using D = decltype(k); return ggml_type(D::F) == d.type && uint64_t(D::K) == d.dims[0] && uint64_t(D::N) == d.dims[1]; },
            [&](auto k) { using D = decltype(k); constexpr int S = best_split<D::F, D::K, D::N>(); if constexpr (T == 1) dense_mv<D::F, D::K, S>(q, d.ptr, D::N, x, y, pairs); else dense_mv_n<D::F, D::K, S, T>(q, d.ptr, D::N, x, y, pairs); });
        if (!ok) throw std::runtime_error(n + ": this module was not built with a kernel for it");
    }
    template <int T> void experts(int l) {
        auto& L = m.moe[l]; auto* P = m.expert_table + size_t(l) * C::EXPERTS; auto is = [](uint32_t t) { return [t](auto f) { return ggml_type(decltype(f)::F) == t; }; };
        const bool iq = L.kind == ExpertLayer::IQ; bool a, b;
        if (iq) { a = pick(typename C::GateUpIQ{}, is(L.gu_type), [&](auto f) { moe_gate_up<decltype(f)::F, false, T>(q, P, IDS, {A.q, A.d}, {H.q, H.d}, grids.at(L.gu_type)); });
                  b = pick(typename C::DownIQ{}, is(L.dn_type), [&](auto f) { moe_down<decltype(f)::F, false, 2, T>(q, P, IDS, WT, L.dn_off, {H.q, H.d}, Y1, grids.at(L.dn_type)); }); }
        else { a = pick(typename C::GateUpK{}, is(L.gu_type), [&](auto f) { moe_gate_up_k<decltype(f)::F, T>(q, P, IDS, A, H, pairs); });
               b = pick(typename C::DownK{}, is(L.dn_type), [&](auto f) { moe_down_k<decltype(f)::F, 2, T>(q, P, IDS, WT, L.dn_off, H, Y1, pairs); }); }
        if (!a || !b) throw std::runtime_error("layer " + std::to_string(l) + ": this module was not built with its expert kernels");
    }

    // ---- The same for a dense ternary model. Each matrix wants its input sign-flipped and Hadamard-transformed, which happens where that input is made.
    template <class Fn> void tern_at(const std::string& n, Fn&& f) {
        auto& d = m.dense.at(n); if (!d.ternary || !pick(typename C::Ternary{}, [&](auto k) { return uint64_t(decltype(k)::K) == d.dims[0] && uint64_t(decltype(k)::N) == d.dims[1]; }, [&](auto k) { f(k, d.ptr); })) throw std::runtime_error(n + ": this module was not built with a kernel for it");
    }
    template <int T> void tern(const std::string& n, ActT x, float* y) { tern_at(n, [&](auto k, const uint8_t* w) { using D = decltype(k); tern_mv<D::K, tern_split<D::K, D::N, T>(), T>(q, w, D::N, x, y); }); }
    void tern_b(const std::string& n, ActT x, int T, float* y) { tern_at(n, [&](auto k, const uint8_t* w) { using D = decltype(k); if constexpr (D::N < C::VOCAB) tern_batch<D::K>(q, w, D::N, x, T, y); else throw std::logic_error("no prompt kernel for the output matrix"); }); }
    static void swiglu(sycl::queue& q, int n, const float* g, const float* u, const float* sign, ActT o) { tern_input<C::FF>(q, n, sign, o, [=](const sycl::sub_group& sg, size_t i) { return silu(blk1(sg, g + i)) * blk1(sg, u + i); }); }
    static void plain(sycl::queue& q, int n, const float* x, const float* sign, ActT o) { tern_input<AD>(q, n, sign, o, [=](const sycl::sub_group& sg, size_t i) { return blk1(sg, x + i); }); }
    template <class Fn> void with_kv(int l, Fn&& run) { [&]<size_t... I>(std::index_sequence<I...>) { (void)((kKvPairs[I].k == kcs[l].fmt && kKvPairs[I].v == vcs[l].fmt && (run.template operator()<kKvPairs[I].k, kKvPairs[I].v>(), true)) || ...); }(std::make_index_sequence<std::size(kKvPairs)>{}); }
    void tap(int l, const float* x, int n, int t0) { if (fl) for (size_t k = 0; k < taps.size(); k++) if (taps[k] == l) fl->tap(int(k), x, n, t0); }
    void flush() { if (fl && prev.n) { fl->inject(prev.n, prev.pos, prev.rope); prev.n = 0; } }  // shows the DFlash2 drafter the last pass's real tokens
    template <int T> void layer_t(int l, float* x, bool first, const Win* win, int parts, int runs) {
        const auto* st = win->s; auto w = [&](const char* s) { return f32(blk_(l, s)); }; const bool rec = recurrent(l); tern_norm<E>(q, T, x, first ? nullptr : Y1, w("attn_norm.weight"), sign<E>(), C::EPS, TA, rec ? NF : nullptr); tap(l, x, T, 0);
        if (rec) {
            tern<T>(blk_(l, "attn_qkv.weight"), TA, QK); tern<T>(blk_(l, "attn_gate.weight"), TA, Z); tern_rates<E, T>(q, w("ssm_alpha.weight"), w("ssm_beta.weight"), C::V_HEADS, NF, AL, BE);
            gdn_conv<C::STATE, C::K_HEADS, C::V_HEADS, T>(q, QK, hist(l), w("ssm_conv1d.weight"), proj(l), C::EPS, win); gdn_state<C::STATE, C::K_HEADS, C::V_HEADS, T>(q, proj(l), AL, w("ssm_dt.bias"), w("ssm_a"), BE, alpha_beta(l), state(l), O, win);
            tern_gdn_out<C::STATE, C::K_HEADS, C::V_HEADS>(q, O, Z, w("ssm_norm.weight"), C::EPS, GO, T);
        } else {
            tern<T>(blk_(l, "attn_q.weight"), TA, QG); tern<T>(blk_(l, "attn_k.weight"), TA, KI); tern<T>(blk_(l, "attn_v.weight"), TA, VI);
            with_kv(l, [&]<KvQ K, KvQ V> { attn_prepare<C::HEAD_DIM, C::HEADS, C::KV_HEADS, C::ROPE_DIM, K, V, T>(q, QG, KI, VI, w("attn_q_norm.weight"), w("attn_k_norm.weight"), C::EPS, st, QI, QS, kcs[l], vcs[l]);
                attn_score<C::HEAD_DIM, C::HEADS, C::KV_HEADS, K, V, T>(q, QI, QS, kcs[l], vcs[l], st, parts, runs, PM, PS, PV); attn_out<C::HEAD_DIM, C::HEADS, V, T, float*>(q, QG, st, parts, runs, PM, PS, PV, GO); });
        }
        plain(q, T, GO, sign<AD>(), TO); tern<T>(blk_(l, rec ? "ssm_out.weight" : "attn_output.weight"), TO, Y1);
        tern_norm<E>(q, T, x, Y1, w("post_attention_norm.weight"), sign<E>(), C::EPS, TA, nullptr); tern<T>(blk_(l, "ffn_gate.weight"), TA, G5); tern<T>(blk_(l, "ffn_up.weight"), TA, U5); swiglu(q, T, G5, U5, sign<C::FF>(), TD); tern<T>(blk_(l, "ffn_down.weight"), TD, Y1);
    }
    // With B4A_PROF set: each kind of kernel on its own, for all layers, recorded and launched the way a real pass is. Spoils the conversation.
    template <int T> std::string time_parts() {
        int parts, runs; shape(bucket, parts, runs); std::ostringstream o; o.precision(2); o << std::fixed << "\n    pass of " << T << ":"; double all = 0; const Win* win = WIN; const auto* st = win->s;
        auto part = [&](const char* name, int kind, auto f) { auto g = record([&] { for (int l = 0; l < C::LAYERS; l++) if (kind == 2 || recurrent(l) == (kind == 0)) f(l); }); auto run = [&](int n) { const double t = Model::secs(); for (int i = 0; i < n; i++) q.ext_oneapi_graph(*g); q.wait_and_throw(); return (Model::secs() - t) * 1e3 / n; }; run(2); const double ms = run(10); all += ms; o << " " << name << " " << ms << ","; };
        auto w = [&](int l, const char* n) { return f32(blk_(l, n)); }; auto mat = [&](const char* n, ActT x, float* y) { return [=, this](int l) { tern<T>(blk_(l, n), x, y); }; };
        part("norm", 2, [&](int l) { tern_norm<E>(q, T, X, Y2, w(l, "attn_norm.weight"), sign<E>(), C::EPS, TA, NF); }); part("norm 2", 2, [&](int l) { tern_norm<E>(q, T, X, Y2, w(l, "post_attention_norm.weight"), sign<E>(), C::EPS, TA, nullptr); });
        part("silu", 2, [&](int) { swiglu(q, T, G5, U5, sign<C::FF>(), TD); }); part("out transform", 2, [&](int) { plain(q, T, GO, sign<AD>(), TO); });
        part("gate", 2, mat("ffn_gate.weight", TA, G5)); part("up", 2, mat("ffn_up.weight", TA, U5)); part("down", 2, mat("ffn_down.weight", TD, Y2)); part("qkv", 0, mat("attn_qkv.weight", TA, QK)); part("z", 0, mat("attn_gate.weight", TA, Z)); part("out", 0, mat("ssm_out.weight", TO, Y2));
        part("rates", 0, [&](int l) { tern_rates<E, T>(q, w(l, "ssm_alpha.weight"), w(l, "ssm_beta.weight"), C::V_HEADS, NF, AL, BE); }); part("conv", 0, [&](int l) { gdn_conv<C::STATE, C::K_HEADS, C::V_HEADS, T>(q, QK, hist(l), w(l, "ssm_conv1d.weight"), proj(l), C::EPS, win); });
        part("state", 0, [&](int l) { gdn_state<C::STATE, C::K_HEADS, C::V_HEADS, T>(q, proj(l), AL, w(l, "ssm_dt.bias"), w(l, "ssm_a"), BE, alpha_beta(l), state(l), O, win); }); part("recurrent out", 0, [&](int l) { tern_gdn_out<C::STATE, C::K_HEADS, C::V_HEADS>(q, O, Z, w(l, "ssm_norm.weight"), C::EPS, GO, T); });
        part("q", 1, mat("attn_q.weight", TA, QG)); part("k, v", 1, [&](int l) { tern<T>(blk_(l, "attn_k.weight"), TA, KI); tern<T>(blk_(l, "attn_v.weight"), TA, VI); }); part("attention out", 1, mat("attn_output.weight", TO, Y2));
        part("attention", 1, [&](int l) { with_kv(l, [&]<KvQ K, KvQ V> { attn_prepare<C::HEAD_DIM, C::HEADS, C::KV_HEADS, C::ROPE_DIM, K, V, T>(q, QG, KI, VI, w(l, "attn_q_norm.weight"), w(l, "attn_k_norm.weight"), C::EPS, st, QI, QS, kcs[l], vcs[l]); attn_score<C::HEAD_DIM, C::HEADS, C::KV_HEADS, K, V, T>(q, QI, QS, kcs[l], vcs[l], st, parts, runs, PM, PS, PV); attn_out<C::HEAD_DIM, C::HEADS, V, T, float*>(q, QG, st, parts, runs, PM, PS, PV, GO); }); });
        o << " together " << all << " ms"; return o.str();
    }
    // For prompts: n tokens, in slices that go through the whole layer one after the other.
    void layer_tb(int l, float* x, bool first, int n, bool keys_only) {
        auto w = [&](const char* s) { return f32(blk_(l, s)); }; const bool rec = recurrent(l);
        for (int s = 0; s < n; s += SLICE) { const int k = std::min(SLICE, n - s); float *px = x + size_t(s) * E, *y = b.Y1 + size_t(s) * E; const auto* st = b.ST + s;
            tern_norm<E>(q, k, px, first ? nullptr : y, w("attn_norm.weight"), sign<E>(), C::EPS, b.TA, rec ? b.NF : nullptr); tap(l, px, k, s); lap("2 transforms");
            if (rec) {
                tern_b(blk_(l, "attn_qkv.weight"), b.TA, k, b.QK); tern_b(blk_(l, "attn_gate.weight"), b.TA, k, b.Z); lap("1 matrices"); float_batch<E>(q, w("ssm_alpha.weight"), C::V_HEADS, b.NF, k, b.AL); float_batch<E>(q, w("ssm_beta.weight"), C::V_HEADS, b.NF, k, b.BE);
                gdn_conv_batch<C::STATE, C::K_HEADS, C::V_HEADS>(q, b.QK, hist(l), w("ssm_conv1d.weight"), b.PJ, k, C::EPS); gdn_rates(q, b.AL, b.BE, w("ssm_dt.bias"), w("ssm_a"), C::V_HEADS, k); gdn_state_batch<C::STATE, C::K_HEADS, C::V_HEADS>(q, b.PJ, b.AL, b.BE, state(l), b.O, k);
                q.memcpy(hist(l), b.QK + size_t(k - 3) * QKV, size_t(3) * QKV * 4); tern_gdn_out<C::STATE, C::K_HEADS, C::V_HEADS>(q, b.O, b.Z, w("ssm_norm.weight"), C::EPS, b.GO, k); lap("3 recurrent");
            } else {
                float *ki = b.Z, *vi = b.Z + size_t(k) * KV; if (!keys_only) tern_b(blk_(l, "attn_q.weight"), b.TA, k, b.QK); tern_b(blk_(l, "attn_k.weight"), b.TA, k, ki); tern_b(blk_(l, "attn_v.weight"), b.TA, k, vi); lap("1 matrices");
                with_kv(l, [&]<KvQ K, KvQ V> { attn_prepare_batch<C::HEAD_DIM, C::HEADS, C::KV_HEADS, C::ROPE_DIM, K, V>(q, b.QK, ki, vi, w("attn_q_norm.weight"), w("attn_k_norm.weight"), C::EPS, st, b.QI, b.QS, kcs[l], vcs[l], k, keys_only); if (keys_only) return;
                    attn_batch<half, C::HEAD_DIM, C::HEADS, C::KV_HEADS, K, V>(q, b.QI, b.QS, kcs[l], vcs[l], pos + s, k, b.O); attn_out_batch<C::HEAD_DIM, C::HEADS, V, float*>(q, b.QK, b.O, k, b.GO); }); lap("4 attention"); if (keys_only) continue;
            }
            plain(q, k, b.GO, sign<AD>(), b.TO); lap("2 transforms"); tern_b(blk_(l, rec ? "ssm_out.weight" : "attn_output.weight"), b.TO, k, y); lap("1 matrices");
            tern_norm<E>(q, k, px, y, w("post_attention_norm.weight"), sign<E>(), C::EPS, b.TA, nullptr); lap("2 transforms"); tern_b(blk_(l, "ffn_gate.weight"), b.TA, k, b.G5); tern_b(blk_(l, "ffn_up.weight"), b.TA, k, b.U5); lap("1 matrices");
            swiglu(q, k, b.G5, b.U5, sign<C::FF>(), b.TD); lap("2 transforms"); tern_b(blk_(l, "ffn_down.weight"), b.TD, k, y); lap("1 matrices"); }
    }

    // x holds the residual stream; what a layer adds to it waits in Y1 and Y2 until the next norm folds it in.
    template <int T> void layer(int l, float* x, bool first, const Win* win, int parts, int runs) {
        const auto* st = win->s; add_norm_quant<E, T>(q, x, first ? nullptr : Y1, first ? nullptr : Y2, f32(blk_(l, "attn_norm.weight")), C::EPS, A, nullptr);
        if (recurrent(l)) {
            dense<T>(blk_(l, "attn_qkv.weight"), A, QK); dense<T>(blk_(l, "attn_gate.weight"), A, Z); dense<T>(blk_(l, "ssm_alpha.weight"), A, AL); dense<T>(blk_(l, "ssm_beta.weight"), A, BE);
            gdn_conv<C::STATE, C::K_HEADS, C::V_HEADS, T>(q, QK, hist(l), f32(blk_(l, "ssm_conv1d.weight")), proj(l), C::EPS, win);
            gdn_state<C::STATE, C::K_HEADS, C::V_HEADS, T>(q, proj(l), AL, f32(blk_(l, "ssm_dt.bias")), f32(blk_(l, "ssm_a")), BE, alpha_beta(l), state(l), O, win);
            gdn_out<C::STATE, C::V_HEADS, T>(q, O, Z, f32(blk_(l, "ssm_norm.weight")), C::EPS, AO); dense<T>(blk_(l, "ssm_out.weight"), AO, Y1);
        } else {
            dense<T>(blk_(l, "attn_q.weight"), A, QG); dense<T>(blk_(l, "attn_k.weight"), A, KI); dense<T>(blk_(l, "attn_v.weight"), A, VI);
            auto run = [&]<KvQ K, KvQ V> {
                attn_prepare<C::HEAD_DIM, C::HEADS, C::KV_HEADS, C::ROPE_DIM, K, V, T>(q, QG, KI, VI, f32(blk_(l, "attn_q_norm.weight")), f32(blk_(l, "attn_k_norm.weight")), C::EPS, st, QI, QS, kcs[l], vcs[l]);
                attn_score<C::HEAD_DIM, C::HEADS, C::KV_HEADS, K, V, T>(q, QI, QS, kcs[l], vcs[l], st, parts, runs, PM, PS, PV); attn_out<C::HEAD_DIM, C::HEADS, V, T>(q, QG, st, parts, runs, PM, PS, PV, AO); };
            [&]<size_t... I>(std::index_sequence<I...>) { (void)((kKvPairs[I].k == kcs[l].fmt && kKvPairs[I].v == vcs[l].fmt && (run.template operator()<kKvPairs[I].k, kKvPairs[I].v>(), true)) || ...); }(std::make_index_sequence<std::size(kKvPairs)>{});
            dense<T>(blk_(l, "attn_output.weight"), AO, Y1);
        }
        add_norm_quant<E, T>(q, x, Y1, nullptr, f32(blk_(l, "post_attention_norm.weight")), C::EPS, A, NF); const float* router = f32(blk_(l, "ffn_gate_inp.weight"));
        if constexpr (T == 1) float_mv<float, E, 16>(q, router, C::EXPERTS, NF, LG); else float_mv_n<E, 16, T>(q, router, C::EXPERTS, NF, LG);
        route<C::EXPERTS, C::EXPERTS_USED, T>(q, LG, IDS, WT, USES + l * C::EXPERTS); experts<T>(l);
        dense<T>(blk_(l, "ffn_gate_shexp.weight"), A, G5); dense<T>(blk_(l, "ffn_up_shexp.weight"), A, U5); gated_act<C::FF, E, T>(q, G5, U5, f32(blk_(l, "ffn_gate_inp_shexp.weight")), NF, AS); dense<T>(blk_(l, "ffn_down_shexp.weight"), AS, Y2);
    }
    std::string mtp(const char* n) const { return blk_(C::LAYERS, n); }
    template <int T> void kernels(Kind k, int parts, int runs) {
        if constexpr (!MOE) {
            if (k == Body) { for (int l = 0; l < C::LAYERS; l++) layer_t<T>(l, X, l == 0, WIN, parts, runs); tern_norm<E>(q, T, X, Y1, f32("output_norm.weight"), sign<E>(), C::EPS, TA, nullptr); }
            else if (k == Head) { tern<T>("output.weight", TA, LOGIT); for (int t = 0; t < T; t++) argmax(q, LOGIT + size_t(t) * C::VOCAB, C::VOCAB, TMP, NEXT + t); } else throw std::logic_error("no draft layer"); }
        else if (k == Body) { for (int l = 0; l < C::LAYERS; l++) layer<T>(l, X, l == 0, WIN, parts, runs); add_norm_quant<E, T>(q, X, Y1, Y2, f32("output_norm.weight"), C::EPS, A, nullptr); }
        else if (k == Head) { dense<T>("output.weight", A, LOGIT); for (int t = 0; t < T; t++) argmax(q, LOGIT + size_t(t) * C::VOCAB, C::VOCAB, TMP, NEXT + t); }
        else if (k == MtpHead) { add_norm_quant<E, 1>(q, X, nullptr, nullptr, f32(mtp("nextn.shared_head_norm.weight")), C::EPS, A, nullptr); kernels<1>(Head, parts, runs); }
        else {  // X: hidden states of the tokens before. EMB: embeddings. Leaves its own hidden states in MX.
            mtp_input<E, T>(q, EMB, X, f32(mtp("nextn.enorm.weight")), f32(mtp("nextn.hnorm.weight")), f32(k == MtpMain ? std::string("output_norm.weight") : mtp("nextn.shared_head_norm.weight")), C::EPS, AO);
            dense<T>(mtp("nextn.eh_proj.weight"), AO, MX); layer<T>(C::LAYERS, MX, true, MWIN, parts, runs); add_norm_quant<E, T>(q, MX, Y1, Y2, f32(mtp("nextn.shared_head_norm.weight")), C::EPS, A, nullptr); }
    }
    // A dense pass costs almost the same for 8 tokens as for 1, so there only 1, 2, 4 and 8 are built.
    static int pass_size(int n) { return MOE || n < 3 ? n : n <= 4 ? 4 : 8; }
    void kernels(Kind k, int T, int parts, int runs) { if constexpr (!MOE) { T == 1 ? kernels<1>(k, parts, runs) : T == 2 ? kernels<2>(k, parts, runs) : T == 4 ? kernels<4>(k, parts, runs) : kernels<8>(k, parts, runs); } else T == 1 ? kernels<1>(k, parts, runs) : T == 2 ? kernels<2>(k, parts, runs) : T == 3 ? kernels<3>(k, parts, runs) : kernels<4>(k, parts, runs); }

    // ---- Reading a prompt: hundreds of tokens per pass, always a multiple of 32, all of them real.
    void lap(const char* name) { if (!prof) return; q.wait_and_throw(); const double t = Model::secs(); if (name) laps[name] += t - lap_at; lap_at = t; }
    void dense_b(const std::string& n, ActB x, int T, float* y) {
        auto& d = m.dense.at(n); const bool ok = pick(typename C::Dense{}, [&](auto k) { using D = decltype(k); return D::N < C::VOCAB && (D::K == 512 || D::K == 2048 || D::K == 4096) && ggml_type(D::F) == d.type && uint64_t(D::K) == d.dims[0] && uint64_t(D::N) == d.dims[1]; },
            [&](auto k) { using D = decltype(k); if constexpr (D::N < C::VOCAB && (D::K == 512 || D::K == 2048 || D::K == 4096)) dense_batch<D::F, D::K>(q, d.ptr, D::N, x, T, y, pairs); });
        if (!ok) throw std::runtime_error(n + ": no prompt kernel for it");
    }
    // Groups the batch's choices by expert, so each expert's weights are read once. Those in system RAM are first copied to a staging area, some at a time.
    void experts_b(int l, int n) {
        constexpr int U = C::EXPERTS_USED; auto& L = m.moe[l]; q.memcpy(host_ids, b.IDS, size_t(n) * U * 4).wait_and_throw(); lap("5 route");
        std::vector<int> count(C::EXPERTS), start(C::EXPERTS), order; for (int i = 0; i < n * U; i++) count[host_ids[i]]++;
        std::vector<const uint8_t*> at(L.ptr.begin(), L.ptr.end()); std::vector<uint8_t> local(L.vram); for (size_t i = 0; i < m.lodging; i++) if (m.lodgers[i].id / C::EXPERTS == l) { at[m.lodgers[i].id % C::EXPERTS] = m.lodgers[i].at; local[m.lodgers[i].id % C::EXPERTS] = 1; }
        for (int remote = 0; remote < 2; remote++) for (int e = 0; e < C::EXPERTS; e++) if (count[e] && local[e] != remote) order.push_back(e);
        int total = 0; for (int e : order) { start[e] = total; total += (count[e] + 7) & ~7; } { auto next = start; for (int i = 0; i < n * U; i++) host_ent[next[host_ids[i]]++] = uint32_t(i); for (int e : order) for (; next[e] & 7; next[e]++) { host_ent[next[e]] = host_ent[next[e] - 1]; count[e]++; } }
        q.memcpy(b.ENT, host_ent, size_t(total) * 4); collect(q, b.ENT, total, b.A, b.AE); const int cap = int(STAGE / L.blob); auto is = [](uint32_t t) { return [t](auto f) { return ggml_type(decltype(f)::F) == t; }; }; int nj = 0;
        for (size_t i = 0; i < order.size();) { const int j0 = nj, e0 = start[order[i]]; int staged = 0, e1 = e0;
            for (; i < order.size(); i++) { const int e = order[i]; const uint8_t* p = at[e]; if (!local[e]) { if (staged == cap) break; uint8_t* s = b.STG + size_t(staged++) * L.blob; q.memcpy(s, p, L.blob); p = s; } for (int k = 0; k < count[e]; k += kJob) host_job[nj++] = {p, start[e] + k, std::min(kJob, count[e] - k)}; e1 = start[e] + count[e]; }
            Job* J = b.JOB + j0; const int k = nj - j0; q.memcpy(J, host_job + j0, size_t(k) * sizeof(Job)); lap("6 copy experts"); bool x, y;
            if (L.kind == ExpertLayer::IQ) { x = pick(typename C::GateUpIQ{}, is(L.gu_type), [&](auto f) { gate_up_batch<decltype(f)::F>(q, J, k, b.AE, b.HF, grids.at(L.gu_type)); }); lap("7 gate/up"); quant_batch(q, b.HF, e0, e1, b.H);
                y = pick(typename C::DownIQ{}, is(L.dn_type), [&](auto f) { down_batch<decltype(f)::F>(q, J, k, b.ENT, b.WT, L.dn_off, b.H, b.YE, grids.at(L.dn_type)); }); }
            else { x = pick(typename C::GateUpK{}, is(L.gu_type), [&](auto f) { gate_up_batch<decltype(f)::F>(q, J, k, b.AE, b.HF, pairs); }); lap("7 gate/up"); quant_batch(q, b.HF, e0, e1, b.H);
                y = pick(typename C::DownK{}, is(L.dn_type), [&](auto f) { down_batch<decltype(f)::F>(q, J, k, b.ENT, b.WT, L.dn_off, b.H, b.YE, pairs); }); }
            if (!x || !y) throw std::runtime_error("layer " + std::to_string(l) + ": no prompt kernel for its experts"); lap("8 down"); }
        sum_batch(q, b.YE, n, b.Y1); lap("9 the rest");
    }
    void layer_b(int l, float* x, bool first, int n, bool keys_only) {
        auto w = [&](const char* s) { return f32(blk_(l, s)); }; add_norm_quant<E, 1>(q, x, first ? nullptr : b.Y1, first ? nullptr : b.Y2, w("attn_norm.weight"), C::EPS, b.A, nullptr, n); lap("9 the rest");
        for (int s = 0; s < n; s += SLICE) { const int k = std::min(SLICE, n - s); const ActB A = b.A.at(s, E); float* y = b.Y1 + size_t(s) * E; const auto* st = b.ST + s;
            if (recurrent(l)) {
                dense_b(blk_(l, "attn_qkv.weight"), A, k, b.QK); dense_b(blk_(l, "attn_gate.weight"), A, k, b.Z); dense_b(blk_(l, "ssm_alpha.weight"), A, k, b.AL); dense_b(blk_(l, "ssm_beta.weight"), A, k, b.BE); lap("1 dense");
                gdn_conv_batch<C::STATE, C::K_HEADS, C::V_HEADS>(q, b.QK, hist(l), w("ssm_conv1d.weight"), b.PJ, k, C::EPS); gdn_rates(q, b.AL, b.BE, w("ssm_dt.bias"), w("ssm_a"), C::V_HEADS, k); gdn_state_batch<C::STATE, C::K_HEADS, C::V_HEADS>(q, b.PJ, b.AL, b.BE, state(l), b.O, k);
                q.memcpy(hist(l), b.QK + size_t(k - 3) * QKV, size_t(3) * QKV * 4); gdn_out<C::STATE, C::V_HEADS, 1>(q, b.O, b.Z, w("ssm_norm.weight"), C::EPS, b.AO, k); lap("2 recurrent"); dense_b(blk_(l, "ssm_out.weight"), b.AO, k, y); lap("1 dense");
            } else {
                float *ki = b.Z, *vi = b.Z + size_t(k) * KV; if (!keys_only) dense_b(blk_(l, "attn_q.weight"), A, k, b.QK); dense_b(blk_(l, "attn_k.weight"), A, k, ki); dense_b(blk_(l, "attn_v.weight"), A, k, vi); lap("1 dense");
                auto run = [&]<KvQ K, KvQ V> {
                    attn_prepare_batch<C::HEAD_DIM, C::HEADS, C::KV_HEADS, C::ROPE_DIM, K, V>(q, b.QK, ki, vi, w("attn_q_norm.weight"), w("attn_k_norm.weight"), C::EPS, st, b.QI, b.QS, kcs[l], vcs[l], k, keys_only); if (keys_only) return; const int p0 = pos + s;
                    if (bf16) attn_batch<sycl::ext::oneapi::bfloat16, C::HEAD_DIM, C::HEADS, C::KV_HEADS, K, V>(q, b.QI, b.QS, kcs[l], vcs[l], p0, k, b.O); else attn_batch<half, C::HEAD_DIM, C::HEADS, C::KV_HEADS, K, V>(q, b.QI, b.QS, kcs[l], vcs[l], p0, k, b.O);
                    attn_out_batch<C::HEAD_DIM, C::HEADS, V>(q, b.QK, b.O, k, b.AO); };
                [&]<size_t... I>(std::index_sequence<I...>) { (void)((kKvPairs[I].k == kcs[l].fmt && kKvPairs[I].v == vcs[l].fmt && (run.template operator()<kKvPairs[I].k, kKvPairs[I].v>(), true)) || ...); }(std::make_index_sequence<std::size(kKvPairs)>{}); lap("3 attention");
                if (!keys_only) { dense_b(blk_(l, "attn_output.weight"), b.AO, k, y); lap("1 dense"); }
            } }
        if (keys_only) return;
        add_norm_quant<E, 1>(q, x, b.Y1, nullptr, w("post_attention_norm.weight"), C::EPS, b.A, b.NF, n); lap("9 the rest"); float_batch<E>(q, w("ffn_gate_inp.weight"), C::EXPERTS, b.NF, n, b.LG); route<C::EXPERTS, C::EXPERTS_USED, 1>(q, b.LG, b.IDS, b.WT, USES + l * C::EXPERTS, n);
        experts_b(l, n); dense_b(blk_(l, "ffn_gate_shexp.weight"), b.A, n, b.G5); dense_b(blk_(l, "ffn_up_shexp.weight"), b.A, n, b.U5); gated_act<C::FF, E, 1>(q, b.G5, b.U5, w("ffn_gate_inp_shexp.weight"), b.NF, b.AS, n); dense_b(blk_(l, "ffn_down_shexp.weight"), b.AS, n, b.Y2); lap("1 dense");
    }
    void bulk(const int* t, int n) {
        if (pos + n > ctx) throw std::runtime_error("the context is full (" + std::to_string(ctx) + " tokens)"); q.wait_and_throw(); const double t0 = Model::secs(); lap(nullptr); m.make_room(pos + n); flush();
        const bool joined = prev.n == 1; if (m.side && prev.n > 1) { prepare(prev.pos + prev.n); catch_up(t[0]); }
        if (accepted) {  // apply what the last pass left pending, so that the recurrent state is up to date
            upload(t, 1, pos, rope_pos, host_x, host_win, MX, WIN); for (int l = 0; l < C::LAYERS; l++) if (recurrent(l)) { gdn_conv<C::STATE, C::K_HEADS, C::V_HEADS, 0>(q, QK, hist(l), f32(blk_(l, "ssm_conv1d.weight")), proj(l), C::EPS, WIN); gdn_state<C::STATE, C::K_HEADS, C::V_HEADS, 0>(q, proj(l), AL, f32(blk_(l, "ssm_dt.bias")), f32(blk_(l, "ssm_a")), BE, alpha_beta(l), state(l), O, WIN); } accepted = 0; }
        for (int i = 0; i < n; i++) if (t[i] < 0 || t[i] >= C::VOCAB) throw std::runtime_error("token id out of range");
        parallel_for(n / 32, [&](int g) { for (int i = g * 32; i < g * 32 + 32; i++) { embed(t[i], host_px + size_t(i) * E); fill_step(host_st[i], pos + i, rope_pos + i); } }, 4);
        q.memcpy(b.PX, host_px, size_t(n) * E * 4); q.memcpy(b.ST, host_st, size_t(n) * sizeof(*host_st)); lap("0 embed");
        if constexpr (!MOE) { for (int l = 0; l < C::LAYERS; l++) layer_tb(l, b.PX, l == 0, n, l == C::LAYERS - 1 && !recurrent(l)); prev.n = 0; if (fl) { fl->inject(n, pos, rope_pos); lap("5 drafter"); } } else {
        for (int l = 0; l < C::LAYERS; l++) layer_b(l, b.PX, l == 0, n, !m.side && l == C::LAYERS - 1 && !recurrent(l));  // without MTP nothing reads the last layer's output
        if (m.side) {  // the MTP layer only needs its cache filled. Row i pairs token i's embedding with the hidden state before it, when there is one.
            add_norm_quant<E, 1>(q, b.PX, b.Y1, b.Y2, f32("output_norm.weight"), C::EPS, b.A, nullptr, n); const int s = joined ? 0 : 1; if (joined) q.memcpy(b.PX - E, X, E * 4); q.memcpy(X, b.PX + size_t(n - 1) * E, E * 4); float* hid = b.PX - (joined ? E : 0);
            q.wait_and_throw(); for (int i = 0; i < n; i++) fill_step(host_st[i], pos + i - 1 + s, rope_pos + i + s); if (s) std::memset(host_px + size_t(n) * E, 0, E * 4); q.memcpy(b.ST, host_st, size_t(n) * sizeof(*host_st)); q.memcpy(b.Y1, host_px + size_t(s) * E, size_t(n) * E * 4);
            for (int i = 0; i < n; i += SLICE) { const int k = std::min(SLICE, n - i); const size_t o = size_t(i) * E; mtp_input<E, 1>(q, b.Y1 + o, hid + o, f32(mtp("nextn.enorm.weight")), f32(mtp("nextn.hnorm.weight")), f32("output_norm.weight"), C::EPS, b.AO, k); dense_b(mtp("nextn.eh_proj.weight"), b.AO, k, hid + o); }
            layer_b(C::LAYERS, hid, true, n, true); prev.n = 1; prev.pos = pos + n - 1; prev.rope = rope_pos + n - 1; prev.t[0] = t[n - 1]; } else prev.n = 0; }
        q.wait_and_throw(); pos += n; rope_pos += n; bulk_n += n; bulk_s += Model::secs() - t0;
    }

    template <class Fn> std::unique_ptr<Graph> record(Fn&& f) { ex::command_graph g{q.get_context(), q.get_device()}; g.begin_recording(q); try { f(); } catch (...) { g.end_recording(q); throw; } g.end_recording(q); return std::make_unique<Graph>(g.finalize()); }
    // Attention work is sized for the context used so in_ram. Crossing into the next bucket records a new graph (0.03 s).
    // Past 4,096 tokens the buckets are small steps: in a half-empty bucket half of the work-groups would have nothing to do.
    static void shape(int cap, int& parts, int& runs) { parts = std::min(256, cap / 16); runs = (cap + 16 * parts - 1) / (16 * parts); }
    void prepare(int rows) {  // rows: how many cache rows the coming pass may touch
        if (rows <= bucket) return; int b = 256; while (b < rows && b < 4096) b *= 4; if (b < rows) b = (rows + 4095) / 4096 * 4096; bucket = std::min(b, ctx);
        q.wait_and_throw(); for (auto& k : graphs) for (auto& g : k) g.reset();
    }
    void launch(Kind k, int T) {
        auto& g = graphs[k][T]; if (!g) { const double t = Model::secs(); q.wait_and_throw(); int parts, runs; shape(bucket, parts, runs); g = record([&] { kernels(k, T, parts, runs); }); record_s += Model::secs() - t; }
        q.ext_oneapi_graph(*g);
    }
    int next_slot() { if (++slot == RING) { q.wait_and_throw(); slot = 0; } return slot; }  // host buffers are reused only when the GPU is done with them
    // Uploads tokens for cache rows p, p + 1, ... with rotations for positions r, r + 1, ...
    void upload(const int* t, int n, int p, int r, float* hx, Win* hw, float* x, Win* w) {
        const int s = next_slot(); hx += size_t(s) * W * E; hw += s; hw->accepted = accepted; hw->flip = flip;
        for (int i = 0; i < n; i++) { if (t[i] < 0 || t[i] >= C::VOCAB) throw std::runtime_error("token id out of range"); embed(t[i], hx + size_t(i) * E); fill_step(hw->s[i], p + i, r + i); }
        q.memcpy(x, hx, size_t(n) * E * 4); q.memcpy(w, hw, sizeof(Win));
    }
    // Shows the MTP layer the tokens it has not seen: token i + 1 together with the hidden state of token i. `next` follows the last one.
    void catch_up(int next) {
        if (!m.side || !prev.n) return; int t[W]; for (int i = 0; i < prev.n; i++) t[i] = i + 1 < prev.n ? prev.t[i + 1] : next;
        upload(t, prev.n, prev.pos, prev.rope + 1, host_mx, host_mwin, EMB, MWIN); launch(MtpMain, prev.n); prev.n = 0;
    }
    // Starts a pass over n tokens at the end of the context. settle() then says how many of them were real.
    void pass(const int* t, int n) {
        if (pos + n > ctx) throw std::runtime_error("the context is full (" + std::to_string(ctx) + " tokens)"); prepare(pos + n); m.make_room(pos + n); flush(); catch_up(t[0]);
        upload(t, n, pos, rope_pos, host_x, host_win, X, WIN); launch(Body, n); prev.pos = pos; prev.rope = rope_pos; std::copy(t, t + n, prev.t);
    }
    void settle(int n) { prev.n = accepted = n; flip ^= 1; pos += n; rope_pos += n; }
    int proposed = 0; uint8_t* mark_buf = nullptr; static constexpr size_t MARK_STEP = 16 * MiB;
    void marked(auto& k, bool save) {
        if (!mark_buf) mark_buf = m.pin<uint8_t>(MARK_STEP); uint8_t* at = k.data.get();
        auto move = [&](void* p, size_t n) { auto* d = static_cast<uint8_t*>(p); for (size_t o = 0; o < n; o += MARK_STEP) { const size_t c = std::min(MARK_STEP, n - o); if (save) { q.memcpy(mark_buf, d + o, c).wait_and_throw(); std::memcpy(at, mark_buf, c); } else { std::memcpy(mark_buf, at, c); q.memcpy(d + o, mark_buf, c).wait_and_throw(); } at += c; } };
        move(X, size_t(W) * E * 4); for (int l = 0; l < C::LAYERS; l++) if (recurrent(l)) move(state(l), REC);
        if (k.whole) for (int l = 0; l < m.blocks; l++) if (!recurrent(l)) for (KvHalf* h : {&kcs[l], &vcs[l]}) { const size_t w = size_t(C::KV_HEADS) * kv_bytes(h->fmt), c = size_t(C::KV_HEADS) * kv_scales(h->fmt) * 2; const int a = std::min(k.pos, resident), b = k.pos - a;
            move(h->d[0], a * w); if (b) move(h->d[1], b * w); move(h->s[0], a * c); if (b) move(h->s[1], b * c); }
    }
    // Feeds `token` and `size` tokens guessed by the MTP layer in one pass. t receives them all.
    void guess(int token, int size, int* t) {
        const double t0 = Model::secs(); t[0] = token;
        if constexpr (!MOE) { flush(); int g[flash::BLOCK]; fl->guess(token, pos, rope_pos, C::VOCAB, [&](int id, float* o) { embed(id, o); }, [&](const float* x) -> const float* { const float* s = sign<E>(); tern_input<E>(q, flash::BLOCK, s, TA, [=](const sycl::sub_group& sg, size_t i) { return blk1(sg, x + i); }); tern<flash::BLOCK>("output.weight", TA, LOGIT); return LOGIT; }, g);
            std::copy(g, g + size, t + 1); draft_s += Model::secs() - t0; pass(t, size + 1); launch(Head, size + 1); return; }
        const int last = prev.n - 1; prepare(pos + size + 1); m.make_room(pos + size + 1); catch_up(token); q.memcpy(X, MX + size_t(last) * E, E * 4); launch(MtpHead, 1); t[1] = picked();
        for (int i = 1; i < size; i++) { upload(t + i, 1, pos - 1 + i, rope_pos + i, host_mx, host_mwin, EMB, MWIN); launch(MtpChain, 1); q.memcpy(X, MX, E * 4); launch(MtpHead, 1); t[i + 1] = picked(); }
        draft_s += Model::secs() - t0; pass(t, size + 1); launch(Head, size + 1);
    }
    int picked() { q.memcpy(host_next, NEXT, 4).wait_and_throw(); return *host_next; }

public:
    Engine(sycl::queue qq, const std::string& path, const LoadOptions& o, int context, int keep, double scale, const KvPair& kv, bool share, int batch_) : q(qq), fl(!MOE && !o.mtp.empty() ? new flash::Flash(qq, o.mtp) : nullptr), ctx((context + 15) / 16 * 16), resident(std::min(ctx, (keep + 15) / 16 * 16)), m(qq, path, with_parts(o, ctx, resident, kv, share, batch_, fl.get())), batch(batch_) {
        if (m.file.signature() != C::signature) throw std::runtime_error(path + ": this module was built for a different file");
        set_rope(scale); kcs.resize(m.blocks); vcs.resize(m.blocks); part_of.resize(m.blocks); int part = 0; const size_t in_ram = size_t(ctx - resident);
        for (int l = 0; l < m.blocks; l++) { part_of[l] = part; if (recurrent(l)) { part++; continue; } for (int i = 0; i < 2; i++) { KvHalf& k = i ? vcs[l] : kcs[l]; k.fmt = i ? kv.v : kv.k; k.split = resident; const size_t w = size_t(C::KV_HEADS) * kv_bytes(k.fmt);
            k.d[0] = reinterpret_cast<int8_t*>(m.runtime_ptrs[part++]); k.s[0] = reinterpret_cast<half*>(m.runtime_ptrs[part_of[l] + 2]) + (i ? size_t(resident) * C::KV_HEADS * kv_scales(kv.k) : 0); k.d[1] = in_ram ? m.pin<int8_t>(in_ram * row_bytes(k.fmt)) : nullptr; k.s[1] = in_ram ? reinterpret_cast<half*>(k.d[1] + in_ram * w) : nullptr; } part++; }
        const size_t parts_n = m.runtime_ptrs.size() - (fl ? flash::Flash::PARTS : 0); scratch = m.runtime_ptrs[parts_n - (batch ? 2 : 1)]; if (batch) { check_device(q.get_device()); const size_t n = size_t(batch), U = C::EXPERTS_USED; b.layout(m.runtime_ptrs[parts_n - 1], batch); host_px = m.pin<float>((n + 1) * E); host_st = m.pin<Step<C::ROPE_DIM>>(n); if constexpr (MOE) host_ids = m.pin<int>(n * U); if constexpr (MOE) host_ent = m.pin<uint32_t>(n * U + PAD); if constexpr (MOE) host_job = m.pin<Job>(n * U / 32 + C::EXPERTS + 1); }
        X = take<float>(W * E); MX = take<float>(W * E); EMB = take<float>(W * E); Y1 = take<float>(W * E); Y2 = take<float>(W * E); NF = take<float>(W * E); QK = take<float>(W * QKV); Z = take<float>(W * VD); AL = take<float>(W * C::V_HEADS); BE = take<float>(W * C::V_HEADS); O = take<float>(W * VD);
        const size_t parts = size_t(W) * C::HEADS * 256; QG = take<float>(W * 2 * AD); KI = take<float>(W * KV); VI = take<float>(W * KV); QI = take<int8_t>(W * AD); QS = take<float>(W * C::HEADS * 4); kv_text = kv.name; PM = take<float>(parts); PS = take<float>(parts); PV = take<float>(parts * C::HEAD_DIM); LG = take<float>(W * C::EXPERTS); WT = take<float>(W * C::EXPERTS_USED);
        G5 = take<float>(W * C::FF); U5 = take<float>(W * C::FF); LOGIT = take<float>(size_t(W) * C::VOCAB + 16); TMP = take<float>(2 * (C::VOCAB / 1024 + 2)); IDS = take<int>(W * C::EXPERTS_USED); WIN = take<Win>(1); MWIN = take<Win>(1); NEXT = take<int>(W); USES = take<uint32_t>(size_t(C::LAYERS + 1) * C::EXPERTS);
        if constexpr (MOE) { A = act(E); AO = act(4096); H = act(C::FF * C::EXPERTS_USED); AS = act(C::FF); }
        else { TA = act_t(E); TO = act_t(AD); TD = act_t(C::FF); GO = take<float>(W * AD); int i = 0; for (int K : {E, AD, C::FF}) { SG[i] = take<float>(K); auto it = m.signs.find(K); if (it == m.signs.end()) throw std::runtime_error("no signs for width " + std::to_string(K)); q.memcpy(SG[i++], it->second.data(), size_t(K) * 4).wait(); } }
        pairs = take<uint16_t>(256);
        host_x = m.pin<float>(size_t(RING) * W * E); host_mx = m.pin<float>(size_t(RING) * W * E); host_win = m.pin<Win>(RING); host_mwin = m.pin<Win>(RING); host_next = m.pin<int>(W); host_logits = m.pin<float>(size_t(W) * C::VOCAB);
        auto pt = iq4_pair_table(); q.memcpy(pairs, pt.data(), 512).wait(); q.memset(USES, 0, size_t(C::LAYERS + 1) * C::EXPERTS * 4);
        for (auto& L : m.moe) for (uint32_t t : {L.gu_type, L.dn_type}) if (!grids.count(t)) with_fmt(t, [&]<Fmt F> { auto g = grid_table<F>(); auto* p = take<uint32_t>(g.size()); q.memcpy(p, g.data(), g.size() * 4).wait(); grids[t] = p; });
        if (fl) { fl->load(&m.runtime_ptrs[parts_n], batch, m.file.str_arrays.at("tokenizer.ggml.tokens"), [&](int id, float* o) { embed(id, o); });
            for (int l : fl->layers()) taps.push_back(std::getenv("B4A_TAPS_PLAIN") ? l : l < 32 ? l : l + C::LAYERS - 64); }  // Loop4 has 4 more layers than the model the drafter was made for, between its layers 20 and 34
        reset(); prepare(1);
    }
    ~Engine() { try { q.wait(); } catch (...) {} }
    void reset() { q.wait_and_throw(); pos = rope_pos = accepted = flip = prev.n = 0; earning = 2; resting = 0; if (fl) fl->clear(); for (int l = 0; l < C::LAYERS; l++) if (recurrent(l)) q.memset(state(l), 0, REC); m.settle(); q.wait_and_throw(); }

    int eval(const int* tokens, int n, float* logits) {
        int T = 0, i = 0; while (batch && n - i > 64) { const int k = std::min(batch, (n - i - 1) / 32 * 32); bulk(tokens + i, k); i += k; }  // at least one token goes the usual way, and leaves the prediction
        for (; i < n; i += T) { T = std::min<int>(W, n - i); if (pass_size(T) != T) T = pass_size(T) / 2; pass(tokens + i, T); settle(T); }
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
    int draft(int token, int size, int* out) {
        size = guesses(size); if (size < 1) { if (resting) resting--; out[0] = eval(&token, 1, nullptr); return 1; }
        int t[W]; guess(token, size, t); const double t1 = Model::secs(); q.memcpy(host_next, NEXT, (size + 1) * 4).wait_and_throw(); check_s += Model::secs() - t1;
        int n = 0; while (n < size && host_next[n] == t[n + 1]) n++; settle(n + 1); rounds[n]++; learn(n); std::copy(host_next, host_next + n + 1, out); last_next = out[n]; return n + 1;
    }
    // The same in two steps, for a caller that picks tokens itself (sampling). propose() leaves the guesses in t[1..n] and returns n, with
    // the model's scores after each of t[0..n]. accept(k) then keeps t[0..k-1]. Picking each token from its scores and keeping a guess
    // only when it is the token picked gives exactly the distribution that plain sampling gives.
    int propose(int token, int size, int* t, const float** logits) {
        if (pos + 1 > ctx) throw std::runtime_error("the context is full"); size = guesses(size);
        if (size) guess(token, size, t); else { if (resting) resting--; t[0] = token; pass(t, 1); launch(Head, 1); } q.memcpy(host_logits, LOGIT, size_t(size + 1) * C::VOCAB * 4).wait_and_throw(); proposed = size + 1; *logits = host_logits; return size;
    }
    void accept(int n) { if (n < 1 || n > proposed) throw std::logic_error("nothing to accept"); if (proposed > 1) { rounds[n - 1]++; learn(n - 1); } proposed = 0; settle(n); }
    // Reads n prompt tokens (a multiple of 32, up to `batch`) and leaves no prediction. For a caller that wants to watch or stop a long read.
    void read(const int* t, int n) { if (!batch || n < 32 || n > batch || n % 32) throw std::logic_error("read: bad batch"); bulk(t, n); }
    // Checkpoints: going back to an earlier point of the conversation. The KV cache needs no copy, since rows are only added; what has to be
    // kept is the recurrent layers' state. Valid until a row before it is overwritten, or reset(). A whole checkpoint has the rows too, so it is
    // always valid: for putting one conversation aside while another uses the context.
    struct Mark { int pos, rope, accepted, flip, last, pn, pp, pr, pt[W]; bool whole; std::unique_ptr<uint8_t[]> data; };
    size_t mark_bytes(bool whole) const { size_t n = size_t(W) * E * 4; if (whole) for (int l = 0; l < m.blocks; l++) if (!recurrent(l)) n += size_t(pos) * (row_bytes(kcs[l].fmt) + row_bytes(vcs[l].fmt)); for (int l = 0; l < C::LAYERS; l++) if (recurrent(l)) n += REC; return n; }
    Mark* mark(bool whole) {
        flush(); q.wait_and_throw(); auto k = std::make_unique<Mark>(Mark{pos, rope_pos, accepted, flip, last_next, prev.n, prev.pos, prev.rope, {}, whole, std::make_unique_for_overwrite<uint8_t[]>(mark_bytes(whole))}); std::copy(prev.t, prev.t + W, k->pt);
        marked(*k, true); return k.release();
    }
    void rewind(Mark& k) {
        if (!k.whole && k.pos > pos) throw std::logic_error("cannot go forward to a checkpoint"); q.wait_and_throw(); if (k.whole) m.make_room(k.pos); marked(k, false);
        pos = k.pos; rope_pos = k.rope; accepted = k.accepted; flip = k.flip; last_next = k.last; prev.n = k.pn; prev.pos = k.pp; prev.rope = k.pr; std::copy(k.pt, k.pt + W, prev.t); proposed = 0; if (fl) fl->back(pos);
    }
    struct Status { int pos, ctx, resident, experts, experts_ram, lodging; double planned, runtime, dense, hot, free; };
    Status status() { return {pos, ctx, resident, int(m.hot + m.cold), int(m.cold) - int(m.lodging), int(m.lodging), gib(m.vram.planned()), gib(m.runtime_bytes), gib(m.dense_bytes), gib(m.hot_bytes), gib(free_vram(q))}; }
    // Saves or restores the whole conversation. The file does not depend on how the cache is split between VRAM and RAM.
    int session(const std::string& path, bool save) {
        flush(); q.wait_and_throw(); std::unique_ptr<FILE, int (*)(FILE*)> f(fopen(path.c_str(), save ? "wb" : "rb"), fclose); if (!f) throw std::runtime_error("cannot open " + path);
        auto io = [&](void* p, size_t n) { if ((save ? fwrite(p, 1, n, f.get()) : fread(p, 1, n, f.get())) != n) throw std::runtime_error(path + (save ? ": could not write" : ": file is too short")); };
        struct Top { char magic[8], sig[24], kv[16]; int pos, rope, accepted, flip, next, mtp, pn, pp, pr, pt[W]; double scale; } h{}, want{}; std::memcpy(want.magic, "B4ASESS1", 8); snprintf(want.sig, 24, "%s", C::signature); snprintf(want.kv, 16, "%s", kv_text.c_str());
        if (save) { h = want; h.pos = pos; h.rope = rope_pos; h.accepted = accepted; h.flip = flip; h.next = last_next; h.mtp = bool(m.side); h.pn = prev.n; h.pp = prev.pos; h.pr = prev.rope; std::copy(prev.t, prev.t + W, h.pt); h.scale = rope_scale; } io(&h, sizeof h);
        if (!save) { if (std::memcmp(h.magic, want.magic, 8) || std::memcmp(h.sig, want.sig, 24)) throw std::runtime_error(path + ": not a session of this model"); if (std::memcmp(h.kv, want.kv, 16) || h.scale != rope_scale) throw std::runtime_error(path + ": saved with another cache format or position scale"); if (m.side && !h.mtp) throw std::runtime_error(path + ": saved without the MTP layer");
            if (h.pos < 0 || h.pos >= ctx || h.accepted < 0 || h.accepted > W || h.pn < 0 || h.pn > W || (h.flip & ~1) || h.pp < 0 || h.pp > h.pos) throw std::runtime_error(path + ": does not fit this context, or is damaged"); reset(); m.make_room(h.pos); }
        struct Staging { sycl::queue& q; uint8_t* p; ~Staging() { sycl::free(p, q); } } s{q, sycl::malloc_host<uint8_t>(64 * MiB, q)}; if (!s.p) throw std::runtime_error("no memory to copy the session");
        auto move = [&](void* p, size_t n) { auto* d = static_cast<uint8_t*>(p); for (size_t o = 0; o < n; o += 64 * MiB) { const size_t k = std::min<size_t>(64 * MiB, n - o); if (save) q.memcpy(s.p, d + o, k).wait_and_throw(); io(s.p, k); if (!save) q.memcpy(d + o, s.p, k).wait_and_throw(); } };
        move(X, size_t(W) * E * 4);
        for (int l = 0; l < m.blocks; l++) if (recurrent(l)) move(state(l), REC); else for (KvHalf* k : {&kcs[l], &vcs[l]}) { const size_t w = size_t(C::KV_HEADS) * kv_bytes(k->fmt), c = size_t(C::KV_HEADS) * kv_scales(k->fmt) * 2; const int a = std::min(h.pos, resident), b = h.pos - a;
            move(k->d[0], a * w); if (b) move(k->d[1], b * w); move(k->s[0], a * c); if (b) move(k->s[1], b * c); }
        if (!save) { pos = h.pos; rope_pos = h.rope; accepted = h.accepted; flip = h.flip; last_next = h.next; prev.n = h.pn; prev.pos = h.pp; prev.rope = h.pr; std::copy(h.pt, h.pt + W, prev.t); if (fl) fl->clear(pos); }  // the DFlash2 drafter starts over, and has its window back after 2048 tokens
        return last_next;
    }
    // Continues at another position, with `cached` tokens in the cache. New rows are blank: they cost time but carry nothing.
    void seek(int cached, int position) {
        if (cached < pos || cached >= ctx || position < 0) throw std::runtime_error("cannot move there"); q.wait_and_throw(); m.make_room(cached); prev.n = 0;
        for (int l = 0; l < m.blocks && cached > pos; l++) if (!recurrent(l)) for (KvHalf* k : {&kcs[l], &vcs[l]}) for (int f = 0; f < 2; f++) { const int a = std::max(pos, f ? resident : 0) - (f ? resident : 0), b = std::min(cached, f ? ctx : resident) - (f ? resident : 0); const size_t w = size_t(C::KV_HEADS) * kv_bytes(k->fmt), c = size_t(C::KV_HEADS) * kv_scales(k->fmt); if (b > a) { q.memset(k->d[f] + a * w, 0, (b - a) * w); q.memset(k->s[f] + a * c, 0, (b - a) * c * 2); } }
        q.wait_and_throw(); pos = cached; rope_pos = position; if (fl) fl->clear(pos);
    }
    void trace(int token) {
        prepare(pos + 1); m.make_room(pos + 1); upload(&token, 1, pos, rope_pos, host_x, host_win, X, WIN); int parts, runs; shape(bucket, parts, runs); std::vector<float> a(E), b(E), c(E);
        auto show = [&](const char* name, int l) { q.memcpy(a.data(), X, E * 4); q.memcpy(b.data(), Y1, E * 4); q.memcpy(c.data(), Y2, E * 4).wait_and_throw(); if (!MOE) std::fill(c.begin(), c.end(), 0.0f); double s = 0; for (int i = 0; i < E; i++) { a[i] += b[i] + c[i]; s += a[i]; } printf("%s-%d %.4f %.4f %.4f %.4f %.4f %.4f sum %.6f\n", name, l, a[0], a[1], a[2], a[E - 3], a[E - 2], a[E - 1], s); };
        for (int l = 0; l < C::LAYERS; l++) { if constexpr (MOE) layer<1>(l, X, l == 0, WIN, parts, runs); else layer_t<1>(l, X, l == 0, WIN, parts, runs); show("l_out", l); }
        if constexpr (MOE) add_norm_quant<E, 1>(q, X, Y1, Y2, f32("output_norm.weight"), C::EPS, A, nullptr); else tern_norm<E>(q, 1, X, Y1, f32("output_norm.weight"), sign<E>(), C::EPS, TA, nullptr); kernels<1>(Head, parts, runs); int nx; q.memcpy(&nx, NEXT, 4).wait_and_throw(); printf("next %d\n", nx); fflush(stdout); settle(1);
    }
    void save_profile(const std::string& path) {
        if (!MOE) throw std::runtime_error("this model has no experts");
        std::vector<uint32_t> c(size_t(C::LAYERS) * C::EXPERTS); q.memcpy(c.data(), USES, c.size() * 4).wait_and_throw(); FILE* f = fopen(path.c_str(), "wb"); uint32_t magic = 0x50453451u; bool ok = f && fwrite(&magic, 4, 1, f) == 1 && fwrite(c.data(), 4, c.size(), f) == c.size(); if (f) ok = fclose(f) == 0 && ok; if (!ok) throw std::runtime_error("could not write " + path);
    }
    std::string stats() {
        std::vector<uint32_t> c(size_t(C::LAYERS) * C::EXPERTS); q.memcpy(c.data(), USES, c.size() * 4).wait_and_throw(); double all = 0, cold = 0; std::vector<uint8_t> in(c.size()); for (size_t i = 0; i < m.lodging; i++) if (m.lodgers[i].id < int(in.size())) in[m.lodgers[i].id] = 1; for (int l = 0; l < C::LAYERS; l++) for (int e = 0; e < C::EXPERTS; e++) { double n = c[size_t(l) * C::EXPERTS + e]; all += n; if (!m.moe[l].vram[e] && !in[size_t(l) * C::EXPERTS + e]) cold += n; }
        std::ostringstream s; s.precision(2); s << std::fixed << "context " << ctx << " (" << resident << " in VRAM, KV " << kv_text << (rope_scale > 1 ? ", positions scaled " + std::to_string(rope_scale).substr(0, 4) + "x" : "") << ") | VRAM " << gib(m.vram.planned()) << " GiB (runtime " << gib(m.runtime_bytes) << ", dense " << gib(m.dense_bytes); if constexpr (MOE) s << ", experts " << gib(m.hot_bytes); s << "), free " << gib(free_vram(q)) << " GiB | "; if constexpr (MOE) s << m.cold - int(m.lodging) << " of " << m.hot + m.cold << " experts in RAM (" << m.lodging << " more lodge in unused cache), used " << (all ? cold / all * C::LAYERS * C::EXPERTS_USED : 0) << " times per token | "; s << "recording " << record_s << " s";
        if (bulk_n) { s << " | " << bulk_n << " prompt tokens in batches of " << batch << " at " << double(bulk_n) / bulk_s << " tok/s"; for (auto& [k, t] : laps) s << "\n    " << k << ": " << t * 1e6 / double(bulk_n) << " us per token"; }
        if constexpr (!MOE) if (prof) { q.wait_and_throw(); s << time_parts<1>() << time_parts<2>() << time_parts<4>() << time_parts<8>(); }
        uint64_t n = 0; for (uint64_t r : rounds) n += r; if (n) { s << " | drafts: " << n << " rounds, right"; for (int i = 0; i < W; i++) s << (i ? "/" : " ") << rounds[i]; s << " times for 0 to " << W - 1 << " tokens, " << draft_s * 1e3 / double(n) << " ms drafting + " << check_s * 1e3 / double(n) << " ms checking each"; }
        return s.str();
    }
};
} // namespace b4a
