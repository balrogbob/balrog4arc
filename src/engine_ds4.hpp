// Runs DeepSeek V4 Flash with 144 experts a layer (the REAM pruning): 43 layers on four residual streams. Attention sees the last 128 tokens, and beyond them
// rows that stand for 4 tokens each (the 512 best) or 128 (all of them), in turn from layer to layer. The first two layers see only the last 128.
// The experts take 41 GiB, so most of them stay in system RAM. Those that the router picks there are computed by the CPU, and the most used move to VRAM.
// Passes of 1 or 4 tokens are recorded once and replayed. Prompts go in batches: there every expert that is needed is copied to VRAM once per layer.
#pragma once
#include "kernels_ds4.hpp"
#include <sycl/ext/oneapi/experimental/profiling_tag.hpp>
#include "cancel.hpp"
#include "prune.hpp"
#include "kernels_inkling.hpp"
#include "loader.hpp"
#include "module_lists.hpp"
#include <functional>
#include <sstream>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include "recordings.hpp"
#include "commit.hpp"
#include "cpu_experts.hpp"  // last: it brings in the Windows headers

namespace b4a {
namespace ex = sycl::ext::oneapi::experimental;
struct KvPair { const char* name; };
inline const KvPair& find_kv(const std::string& n) { static const KvPair k[] = {{"int8"}, {"tq4"}, {"tq3"}, {"tq2"}}; for (auto& x : k) if (n == x.name) return x; throw std::runtime_error("this model's cache is int8, tq4, tq3 or tq2, not " + n); }  // smaller than int8: only the compressed rows, the latest ones stay int8

template <class C> class Engine {
    static constexpr int E = ds4::E, LAYERS = ds4::LAYERS, BLOCKS = LAYERS, W = 4, MOST = 2048 - ds4::LATEST, SLICE = 64, LOT = 256, HALF = 12;  // LOT: jobs at a time. HALF: experts in each half of the staging area
    struct Mat { const uint8_t* w = nullptr; uint32_t type = 0; int N = 0, K = 0; };
    struct Layer { int ratio = 0, rows = 0; Mat qa, qb, kv, oa, ob, ckv, cga, xkv, xga, iq, proj, sg, su, sd; ds4::Hub hub, fhub; const half* router = nullptr; const int* fixed = nullptr;  // rows: how many a token looks at
        const float *norm = nullptr, *ffn_norm = nullptr, *qa_norm = nullptr, *kv_norm = nullptr, *sinks = nullptr, *ape = nullptr, *cnorm = nullptr, *xape = nullptr, *xnorm = nullptr, *bias = nullptr, *turn = nullptr;
        ds4::Cache c{}; float *past = nullptr, *xpast = nullptr; std::vector<uint8_t*> ptr, home; std::vector<uint8_t> hot; };  // ptr: where the GPU reads an expert. home: where one waits that the GPU cannot reach
    int bits = 8; template <class Fn> auto with_bits(Fn&& f) const { if (bits == 8) return f(std::integral_constant<int, 8>{}); if (bits == 4) return f(std::integral_constant<int, 4>{}); if (bits == 3) return f(std::integral_constant<int, 3>{}); return f(std::integral_constant<int, 2>{}); } size_t far_row(int values) const { return with_bits([&](auto b) { return ds4::far_bytes<b()>(values); }); }  // bytes of a compressed row
    sycl::queue q, cq; Gguf file; VramArenas vram; int ctx, rows4, rows128, cap; bool batched; std::vector<Layer> L; Mat head; const float* out_norm = nullptr; ds4::Hub last_hub; float *turns[2] = {}; uint8_t* grid = nullptr;
    std::vector<uint8_t> emb_store; uint32_t emb_type = 0; size_t emb_row = 0; uint64_t dense_bytes = 0, runtime_bytes = 0; int hot = 0, cold = 0, away = 0; std::vector<void*> pinned; std::vector<std::unique_ptr<uint8_t[]>> plain;
    // ---- Loading. Everything is planned first; then the blocks are allocated and filled one after the other.
    struct Want { Slot slot; std::function<void(uint8_t*)> set; std::function<void()> load; };
    std::vector<Want> wants; std::vector<uint8_t> raw; uint8_t *stage = nullptr, *port = nullptr; size_t stage_size = size_t(16) * ds4::BLOB;
    template <class T> T* pin(size_t n) { auto* p = sycl::aligned_alloc_host<T>(4096, n, q); if (!p) throw BudgetError("could not pin " + fmt_gib(n * sizeof(T)) + " of system RAM"); pinned.push_back(p); return p; }
    const Gguf& of(const std::string&) const { return file; }
    void want(uint64_t bytes, const std::string& what, uint64_t& sum, std::function<void(uint8_t*)> set, std::function<void()> load = nullptr) { wants.push_back({vram.plan(bytes, what), std::move(set), std::move(load)}); sum += bytes; }
    template <class T> void runtime(T*& p, size_t n) { want(n * sizeof(T), "working memory", runtime_bytes, [&p](uint8_t* a) { p = reinterpret_cast<T*>(a); }); }
    void read_file(const Gguf& g, uint64_t at, uint64_t n) { if (raw.size() < n) raw.resize(n); constexpr uint64_t S = 8 * MiB; parallel_for(int((n + S - 1) / S), [&](int i) { g.read(at + i * S, raw.data() + i * S, std::min(S, n - i * S)); }, 8); }
    std::vector<float> floats(const std::string& n) {
        const Gguf& g = of(n); const Tensor& t = g.at(n); const size_t K = t.dims[0], N = t.dims.size() > 1 ? t.dims[1] : 1, rb = t.bytes / N; read_file(g, t.offset, t.bytes); std::vector<float> v(K * N); parallel_for(int(N), [&](int r) { any_row(t.type, raw.data() + r * rb, int(K), &v[r * K]); }, 8); return v; }
    void send(void* to, const void* from, size_t n) { q.memcpy(to, from, n).wait(); }
    void floats(const float*& p, const std::string& n, size_t count) { want(count * 4, n, dense_bytes, [&p](uint8_t* a) { p = reinterpret_cast<float*>(a); }, [this, &p, n, count] { auto v = floats(n); if (v.size() != count) throw std::runtime_error(n + ": unexpected shape"); send(const_cast<float*>(p), v.data(), count * 4); }); }
    void halves(const half*& p, const std::string& s, int N, int K, bool packed) {
        const size_t n = packed ? ink::half_size(N, K) : size_t(N) * K; want(n * 2, s, dense_bytes, [&p](uint8_t* a) { p = reinterpret_cast<half*>(a); }, [this, &p, s, N, K, n, packed] { std::vector<half> o(n); auto v = floats(s); if (v.size() != size_t(N) * K) throw std::runtime_error(s + ": unexpected shape"); if (packed) for (int r = 0; r < N; r++) ink::half_pack(&v[size_t(r) * K], r, K, o.data()); else for (size_t i = 0; i < n; i++) o[i] = half(v[i]); send(const_cast<half*>(p), o.data(), n * 2); }); }
    void hub(ds4::Hub& h, const std::string& b, int M) { halves(h.fn, b + "_fn.weight", M, ds4::FLAT, false); auto v = floats(b + "_base.weight"), s = floats(b + "_scale.weight"); if (int(v.size()) != M || s.size() != (M == 24 ? 3u : 1u)) throw std::runtime_error(b + ": unexpected shape"); std::copy(v.begin(), v.end(), h.base.begin()); std::copy(s.begin(), s.end(), h.scale.begin()); }
    void matrix(Mat& m, const std::string& n, int N, int K) {  // all are Q8_0; the few in 16-bit floats become that
        const Tensor& t = file.at(n); if (t.dims.size() < 2 || int(t.dims[0]) != K || int(t.dims[1]) != N) throw std::runtime_error(n + ": unexpected shape"); if (t.type != 8 && t.type != 1) throw std::runtime_error(n + ": no kernel for its format"); m.type = 8; m.N = N; m.K = K; const size_t bytes = m_bytes<MFmt::Q8_0>(N, K); stage_size = std::max(stage_size, bytes);
        want(bytes, n, dense_bytes, [&m](uint8_t* a) { m.w = a; }, [this, &m, n, bytes] { const Tensor& t = file.at(n); const size_t rb = t.bytes / t.dims[1]; read_file(file, t.offset, t.bytes); std::memset(stage, 0, bytes); const int U = m.K / 256, B = MTr<MFmt::Q8_0>::src;
            parallel_for((m.N + 63) / 64, [&](int k) { std::vector<float> x(m.K); std::vector<uint8_t> y(size_t(U) * B); for (int r = k * 64; r < std::min(m.N, k * 64 + 64); r++) { const uint8_t* p = raw.data() + r * rb; if (t.type == 1) { any_row(1, p, m.K, x.data()); to_q8(x.data(), m.K, y.data()); p = y.data(); } for (int u = 0; u < U; u++) m_pack<MFmt::Q8_0>(p + u * B, stage + (size_t(r / 16) * U + u) * m_unit<MFmt::Q8_0>(), r % 16); } }, 8); send(const_cast<uint8_t*>(m.w), stage, bytes); }); }
    void plan() {
        using namespace ds4; L.resize(BLOCKS); auto ask = [&](const char* k, int64_t v) { if (file.arch_int(k, -1) != v) throw std::runtime_error(file.path + ": " + k + " is not " + std::to_string(v)); };
        ask("block_count", BLOCKS); ask("embedding_length", E); ask("expert_count", EXPERTS); ask("expert_used_count", USED); ask("attention.sliding_window", LATEST); ask("attention.indexer.top_k", TOP); ask("hyper_connection.count", STREAMS); ask("hash_layer_count", 3);
        for (int k = 0; k < 2; k++) want(TURNS * 4, "position tables", dense_bytes, [this, k](uint8_t* a) { turns[k] = reinterpret_cast<float*>(a); }, [this, k] { std::vector<float> v(TURNS); turn_table(k == 1, v.data()); send(turns[k], v.data(), TURNS * 4); });
        want(2048, "codebook", dense_bytes, [this](uint8_t* a) { grid = a; }, [this] { auto v = m_table_data(16); if (v.size() != 2048) throw std::logic_error("codebook size"); send(grid, v.data(), v.size()); });
        for (int i = 0; i < BLOCKS; i++) { Layer& l = L[i]; const std::string b = "blk." + std::to_string(i) + "."; l.ratio = i < 2 ? 0 : i % 2 ? 128 : 4; if (file.has(b + "attn_compressor_kv.weight") != (l.ratio > 0) || file.has(b + "indexer.attn_q_b.weight") != (l.ratio == 4)) throw std::runtime_error(b + ": unexpected kind of attention"); l.rows = LATEST + (l.ratio == 4 ? TOP : l.ratio ? rows128 : 0);
            floats(l.norm, b + "attn_norm.weight", E); floats(l.ffn_norm, b + "ffn_norm.weight", E); floats(l.qa_norm, b + "attn_q_a_norm.weight", QL); floats(l.kv_norm, b + "attn_kv_a_norm.weight", HD); floats(l.sinks, b + "attn_sinks.weight", QH); hub(l.hub, b + "hc_attn", 24); hub(l.fhub, b + "hc_ffn", 24);
            matrix(l.qa, b + "attn_q_a.weight", QL, E); matrix(l.qb, b + "attn_q_b.weight", QH * HD, QL); matrix(l.kv, b + "attn_kv.weight", HD, E); matrix(l.oa, b + "attn_output_a.weight", OUTG * GOUT, E); matrix(l.ob, b + "attn_output_b.weight", E, OUTG * GOUT);
            const int far_ = l.ratio == 4 ? rows4 : l.ratio ? rows128 : 0; const size_t all = size_t(RING) + far_; runtime(l.c.k, size_t(RING) * HD + size_t(far_) * far_row(HD)); runtime(l.c.s, all * 4);
            if (l.ratio) { const int w = l.ratio == 4 ? 2 * HD : HD; matrix(l.ckv, b + "attn_compressor_kv.weight", w, E); matrix(l.cga, b + "attn_compressor_gate.weight", w, E); floats(l.ape, b + "attn_compressor_ape.weight", size_t(l.ratio) * w); floats(l.cnorm, b + "attn_compressor_norm.weight", HD); runtime(l.past, size_t(l.ratio == 4 ? past_rows<4>() : past_rows<128>()) * 2 * w); }
            if (l.ratio == 4) { matrix(l.xkv, b + "indexer_compressor_kv.weight", 2 * ID, E); matrix(l.xga, b + "indexer_compressor_gate.weight", 2 * ID, E); floats(l.xape, b + "indexer_compressor_ape.weight", size_t(4) * 2 * ID); floats(l.xnorm, b + "indexer_compressor_norm.weight", ID); matrix(l.iq, b + "indexer.attn_q_b.weight", IH * ID, QL); matrix(l.proj, b + "indexer.proj.weight", IH, E); runtime(l.xpast, size_t(past_rows<4>()) * 4 * ID); runtime(l.c.i, size_t(rows4) * far_row(ID)); runtime(l.c.is, rows4); }
            matrix(l.sg, b + "ffn_gate_shexp.weight", FF, E); matrix(l.su, b + "ffn_up_shexp.weight", FF, E); matrix(l.sd, b + "ffn_down_shexp.weight", E, FF); halves(l.router, b + "ffn_gate_inp.weight", EXPERTS, E, true);
            if (i < 3) { const std::string s = b + "ffn_gate_tid2eid.weight"; const Tensor& t = file.at(s); const size_t n = size_t(C::VOCAB) * USED * 4; if (t.type != 26 || t.bytes != n) throw std::runtime_error(s + ": unexpected shape"); want(n, s, dense_bytes, [&l](uint8_t* a) { l.fixed = reinterpret_cast<int*>(a); }, [this, &l, s, n] { read_file(file, file.at(s).offset, n); for (size_t k = 0; k < n / 4; k++) if (reinterpret_cast<const uint32_t*>(raw.data())[k] >= uint32_t(EXPERTS)) throw std::runtime_error(s + ": names an expert that is not there"); send(const_cast<int*>(l.fixed), raw.data(), n); }); } else floats(l.bias, b + "exp_probs_b.bias", EXPERTS);
            for (int side = 0; side < 3; side++) { const std::string s = b + side_name(side); const Tensor& t = file.at(s); if (int(t.type) != (side < 2 ? MTr<GU>::type : MTr<DN>::type) || t.bytes != EXPERTS * file_mat(side)) throw std::runtime_error(s + ": unexpected format"); }
            l.ptr.assign(EXPERTS, nullptr); l.home.assign(EXPERTS, nullptr); l.hot.assign(EXPERTS, 0); }
        matrix(head, "output.weight", C::VOCAB, E); floats(out_norm, "output_norm.weight", E); hub(last_hub, "output_hc", 4); want(size_t(BLOCKS) * EXPERTS * 8, "the expert table", dense_bytes, [this](uint8_t* a) { table = reinterpret_cast<uint8_t**>(a); }); runtime(USES, size_t(BLOCKS) * EXPERTS);
    }

    // ---- Working memory, for up to `cap` tokens at a time. Attention and experts use the same block in turn. Attention goes in slices of 64 tokens.
    uint8_t **table = nullptr, **NOW = nullptr, *STG = nullptr; uint32_t* USES = nullptr; half* PH = nullptr; int8_t *QI = nullptr, *XI = nullptr, *XJ = nullptr; ActM AX, LA, TA, OB, FA, SA; ds4::Jobs J{}; ds4::Win* WIN = nullptr;
    float *S = nullptr, *CF = nullptr, *U_ = nullptr, *LQ = nullptr, *KF = nullptr, *CK = nullptr, *CG = nullptr, *XK = nullptr, *XG = nullptr, *PW = nullptr, *QF = nullptr, *QS = nullptr, *IQ = nullptr, *XS = nullptr, *SC = nullptr, *WE = nullptr, *AO = nullptr, *GO = nullptr, *LG = nullptr, *SH = nullptr, *FG = nullptr, *FU = nullptr, *XD = nullptr, *Y1 = nullptr, *Y3 = nullptr, *Y2 = nullptr, *RT = nullptr, *SX = nullptr, *LOGIT = nullptr, *TMP = nullptr, *CPU_Y = nullptr; int *IDS = nullptr, *CH_ = nullptr, *NEXT = nullptr, *LIST = nullptr, *TOK = nullptr;
    struct Shared { std::function<void(uint8_t*)> set; size_t at; }; std::vector<Shared> shared; size_t shared_at = 0, shared_size = 0;
    template <class T> void share(T*& p, size_t n) { shared.push_back({[&p](uint8_t* a) { p = reinterpret_cast<T*>(a); }, shared_at}); shared_at += (n * sizeof(T) + 63) & ~size_t(63); shared_size = std::max(shared_size, shared_at); }
    void act(ActM& a, size_t n, int K, bool sums, bool sharing) { auto get = [&]<class T>(T*& p, size_t c) { if (sharing) share(p, c); else runtime(p, c); }; get(a.q, n * K); get(a.d, n * K / 16 / 8); if (sums) get(a.s, n * K / 16); else a.s = nullptr; }
    void scratch() {
        using namespace ds4; const size_t n = size_t(std::max(cap, 8)), x = n * E, j = size_t(max_jobs(int(n))), m = std::min<size_t>(n, SLICE), most = size_t(LATEST) + std::max(TOP, rows128); runtime(S, x * STREAMS); runtime(CF, n * CO); act(AX, n, E, true, false); runtime(PH, x);
        runtime(LOGIT, size_t(W) * C::VOCAB + 16); runtime(TMP, 2 * (C::VOCAB / 1024 + 2)); runtime(NEXT, W); runtime(CPU_Y, size_t(W) * E); runtime(WIN, 1); runtime(NOW, EXPERTS); runtime(LIST, j); runtime(TOK, n);
        shared_at = 0; share(U_, x); share(LQ, n * QL); act(LA, n, QL, true, true); share(KF, n * HD); share(CK, n * 2 * HD); share(CG, n * 2 * HD); share(XK, n * 2 * ID); share(XG, n * 2 * ID); share(PW, n * IH); share(QF, m * QH * HD); share(QI, m * QH * HD); share(QS, m * QH); share(IQ, m * IH * ID); share(XI, m * IH * ID); share(XS, m * IH); share(SC, m * rows4); share(CH_, m * most); share(WE, m * QH * most); share(AO, m * QH * HD); act(TA, m * OUTG, E, true, true); share(GO, m * OUTG * GOUT); act(OB, m, OUTG * GOUT, true, true);
        shared_at = 0; share(LG, n * EXPERTS); share(SH, n * USED); share(IDS, n * USED); share(J.expert, j); share(J.token, j * 8); share(J.where, n * USED); share(J.rank, n * USED); share(XJ, j * 8 * E); share(XD, j * E / 16); share(Y1, size_t(LOT) * 8 * FF); share(Y3, size_t(LOT) * 8 * FF); act(SA, size_t(LOT) * 8, FF, true, true); share(Y2, j * 8 * E); share(FG, n * FF); share(FU, n * FF); act(FA, n, FF, true, true); share(RT, x); share(SX, x); if (batched) share(STG, size_t(2 * HALF) * BLOB);
        want(shared_size, "working memory", runtime_bytes, [this](uint8_t* a) { for (auto& s : shared) s.set(a + s.at); });
    }
    // ---- Where experts live. All that run are in VRAM. The most used ones by the profile stay there for good; the other places are for guests: when the router
    // picks an expert that is not there, it is copied in, and the guest that was used longest ago gives way. The rest waits in RAM, the more used part pinned,
    // so that a copy needs no help from the CPU. Not all of it: a job that follows pointers makes the driver keep ALL pinned memory at hand, and with 32 GiB
    // of it this card's driver was reset (30 worked; see diag_host). Windows also limits the memory that all programs together have asked for ("commit"), and
    // counts VRAM in it. When that would get short, the least used experts have no copy of ours: they are read through the system's file cache, and packed each time.
    static uint64_t most_pinned() {
#ifdef _WIN32
        MEMORYSTATUSEX m{}; m.dwLength = sizeof m; GlobalMemoryStatusEx(&m); return m.ullTotalPhys / 5 * 2;
#else
        return uint64_t(sysconf(_SC_PHYS_PAGES)) * sysconf(_SC_PAGESIZE) / 5 * 2;
#endif
    }
    struct Guest { int id = -1; uint64_t used = 0; uint8_t* at = nullptr; }; std::vector<Guest> guests; std::vector<int> guest_of; uint64_t clock_ = 0, fetched = 0, asked = 0; double fetch_s = 0; uint8_t** host_ptr = nullptr;
    // Loading goes on in the background. An expert that is chosen before its turn is read at once.
    enum : uint8_t { AWAY, COMING, HERE }; std::vector<std::atomic<uint8_t>> state; std::mutex gate; std::condition_variable news; std::thread loader; std::atomic<bool> stop{false}; std::atomic<int> loaded{0}; int to_load = 0, early = 0; std::string trouble; double load_s = 0;
    static constexpr size_t file_mat(int side) { return size_t(ds4::E) * ds4::FF / 256 * (side < 2 ? MTr<ds4::GU>::src : MTr<ds4::DN>::src); }  // gate, up, down
    static const char* side_name(int side) { return side == 0 ? "ffn_gate_exps.weight" : side == 1 ? "ffn_up_exps.weight" : "ffn_down_exps.weight"; }
    static void read_mats(const Gguf& g, uint64_t base, int e, int n, uint8_t* to, int side) { g.read(base + e * file_mat(side), to, n * file_mat(side)); }
    struct Source { const Gguf* g[3]; uint64_t at[3]; }; Source source(int il) const { Source s; for (int k = 0; k < 3; k++) { s.g[k] = &file; s.at[k] = file.at("blk." + std::to_string(il) + "." + side_name(k)).offset; } return s; }
    static void pack(const uint8_t* in, int side, uint8_t* blob) { using namespace ds4; if (side < 2) pack_mat<GU>(in, FF, E, blob + side * GMAT); else pack_mat<DN>(in, E, FF, blob + 2 * GMAT); }
    // Reads the experts e .. e + n - 1 of a layer, those that nobody has claimed yet.
    void load_some(int il, int e, int n) {
        std::vector<uint8_t> mine(n); int first = n, last = -1; { std::lock_guard g(gate); for (int k = 0; k < n; k++) if (uint8_t want = AWAY; L[il].home[e + k] && state[size_t(il) * ds4::EXPERTS + e + k].compare_exchange_strong(want, COMING)) { mine[k] = 1; first = std::min(first, k); last = k; } } if (last < 0) return;
        try { const Source f = source(il); const int m = last - first + 1; std::vector<uint8_t> in(m * file_mat(2)); for (int side = 0; side < 3; side++) { read_mats(*f.g[side], f.at[side], e + first, m, in.data(), side); parallel_for(m, [&](int k) { if (mine[first + k]) pack(in.data() + k * file_mat(side), side, L[il].home[e + first + k]); }, m > 1 ? 4 : 1); } }
        catch (std::exception& x) { std::lock_guard g(gate); trouble = x.what(); news.notify_all(); throw; }
        { std::lock_guard g(gate); for (int k = 0; k < n; k++) if (mine[k]) { state[size_t(il) * ds4::EXPERTS + e + k] = HERE; loaded++; } } news.notify_all();
    }
    std::atomic<double> needed{0};
    // The least used experts, for which there is no committed memory left, are held as pages of the file that Windows must keep and packed from there each time.
    std::map<const Gguf*, const uint8_t*> maps; std::vector<std::atomic<uint8_t>> held; std::atomic<int> held_n{0}, unlocked{0};
    void hold(int il, int e) { if (free_ram() < 4 * GiB) return; const Source f = source(il); for (int side = 0; side < 3; side++) if (!maps.at(f.g[side])) return; for (int side = 0; side < 3; side++) if (!f.g[side]->hold(maps.at(f.g[side]), f.at[side] + e * file_mat(side), file_mat(side))) unlocked++; held[size_t(il) * ds4::EXPERTS + e] = 1; held_n++; }
    // Waits until these experts of a layer (in rising order) are in RAM. Neighbours in the file, and what lies in small gaps between them, are read in one go.
    void lift(int il, int e, uint8_t* to) {  // an expert that is not in pinned RAM, into it
        using namespace ds4; if (const uint8_t* h = L[il].home[e]) { std::memcpy(to, h, BLOB); return; }
        const Source f = source(il); if (held[size_t(il) * EXPERTS + e]) { for (int side = 0; side < 3; side++) pack(maps.at(f.g[side]) + f.at[side] + e * file_mat(side), side, to); return; }
        thread_local std::vector<uint8_t> in; in.resize(file_mat(2)); needed = secs(); for (int side = 0; side < 3; side++) { read_mats(*f.g[side], f.at[side], e, 1, in.data(), side); pack(in.data(), side, to); } needed = secs();
    }
    bool batching = false;  // a batch of the prompt is at work: nothing of it waits on the GPU for the CPU, so it may be cut short
    void settle_in(int il, const std::vector<int>& all) {
        auto at = [&](int e) -> auto& { return state[size_t(il) * ds4::EXPERTS + e]; }; std::vector<int> miss; for (int e : all) if (at(e) != HERE) miss.push_back(e); if (miss.empty()) return; early += int(miss.size()); needed = secs();
        for (size_t a = 0; a < miss.size();) { if (batching) may_stop(); size_t b = a + 1; while (b < miss.size() && miss[b] - miss[b - 1] <= 4 && miss[b] - miss[a] < 64) b++; load_some(il, miss[a], miss[b - 1] - miss[a] + 1); needed = secs(); a = b; }
        std::unique_lock l(gate); for (int e : miss) { news.wait(l, [&] { return at(e) == HERE || !trouble.empty(); }); if (at(e) != HERE) throw std::runtime_error(trouble); }
    }
    void start_loading() {  // in the order of the file, in pieces: such a file is often on a slow disk, where many small reads at once would take several times as long
        loader = std::thread([this] { const double a = secs(); try { for (int il = 0; il < BLOCKS; il++) for (int e = 0; e < ds4::EXPERTS && !stop; e += 16) { while (!stop && secs() - needed < 0.3) std::this_thread::sleep_for(std::chrono::milliseconds(30)); load_some(il, e, 16); for (int k = e; k < std::min(e + 16, int(ds4::EXPERTS)) && !stop; k++) if (L[il].hot[k] == 3) hold(il, k); }
            } catch (...) {} load_s = secs() - a; if (!stop) fprintf(stderr, "%s\n", trouble.empty() ? ("[loading] all experts are in RAM, after " + std::to_string(int(load_s)) + " s; " + std::to_string(held_n) + " of them as pages of the file" + (unlocked ? ", which Windows may take back" : "")).c_str() : ("[loading] stopped: " + trouble).c_str()); });
    }
    // The experts in ids are about to run: brings those that are not in VRAM. No kernel that uses experts may still be running.
    bool direct = [] { const char* s = std::getenv("B4A_DIRECT"); return !s || *s != '0'; }(); bool staged_in(const Layer& l, int e) const { return l.hot[e] == 3 || (l.hot[e] == 2 && !direct); }  // see loader.hpp: ordinary RAM needs no pinned copy
    sycl::event to_vram(const Layer& l, int e, uint8_t* to, const uint8_t* from, size_t n) { return l.hot[e] == 2 && !staged_in(l, e) ? q.memcpy(to, from, n) : copy_in(q, to, from, n); }
    void invite(int il, const int* ids, int n) {
        if (static FILE* log = std::getenv("B4A_IDS") ? fopen(std::getenv("B4A_IDS"), "w") : nullptr; log) { fprintf(log, "%d", il); for (int i = 0; i < n; i++) fprintf(log, " %d", ids[i]); fputc('\n', log); fflush(log); }
        using namespace ds4; Layer& l = L[il]; int bring[USED * W], to[USED * W], k = 0; clock_++; asked += n; const double a = secs();
        for (int i = 0; i < n; i++) { const int e = ids[i], id = il * EXPERTS + e; if (e < 0 || e >= EXPERTS || l.ptr[e]) continue; if (guest_of[id] >= 0) { guests[guest_of[id]].used = clock_; continue; }
            int g = 0; for (int j = 1; j < int(guests.size()); j++) if (guests[j].used < guests[g].used) g = j; Guest& v = guests[g]; if (v.used == clock_) throw std::logic_error("too few places for guests"); if (v.id >= 0) guest_of[v.id] = -1; v.id = id; v.used = clock_; guest_of[id] = g; bring[k] = e; to[k++] = g; }
        if (!k) return; std::vector<sycl::event> come; std::vector<int> plain_, wanted(bring, bring + k); std::sort(wanted.begin(), wanted.end()); settle_in(il, wanted); for (int i = 0; i < k; i++) { if (staged_in(l, bring[i])) plain_.push_back(i); else come.push_back(cq.memcpy(guests[to[i]].at, l.home[bring[i]], BLOB)); }
        auto up = [&](int x) { const int i = plain_[x]; lift(il, bring[i], port + size_t(i) * BLOB); }; if (plain_.size() < 3) for (int x = 0; x < int(plain_.size()); x++) up(x); else parallel_for(int(plain_.size()), up, 4); for (int i : plain_) come.push_back(cq.memcpy(guests[to[i]].at, port + size_t(i) * BLOB, BLOB));
        q.ext_oneapi_submit_barrier({come.back()}); for (int i = 0; i < k; i++) { host_ptr[i] = guests[to[i]].at; q.memcpy(table + size_t(il) * EXPERTS + bring[i], host_ptr + i, 8); } fetched += k; fetch_s += secs() - a;
    }
    uint8_t* in_vram(int il, int e) const { const int g = guest_of[size_t(il) * ds4::EXPERTS + e]; return L[il].ptr[e] ? L[il].ptr[e] : g >= 0 ? guests[g].at : nullptr; }
    std::vector<std::pair<int, Slot>> hot_slots; std::vector<Slot> guest_slots;
    int in_file = 0;
    // The experiment of prune.hpp. The biases as they were are kept, so that experts can come back while the model runs. percent < 0: as B4A_DROP says.
    std::vector<std::vector<float>> true_bias; std::string counts;
    void leave_out(double percent = -1) {
        using namespace ds4; if (percent < 0 && !drop_wish()) return; const auto out = drop_least_used(counts, size_t(BLOCKS) * EXPERTS, 3 * EXPERTS, EXPERTS, EXPERTS / 4, percent); q.wait_and_throw();
        if (true_bias.empty()) for (int il = 0; il < BLOCKS; il++) { true_bias.emplace_back(EXPERTS); if (il >= 3) q.memcpy(true_bias[il].data(), L[il].bias, EXPERTS * 4).wait_and_throw(); }
        for (int il = 3; il < BLOCKS; il++) { auto b = true_bias[il]; for (int e = 0; e < EXPERTS; e++) if (out[size_t(il) * EXPERTS + e]) b[e] = -1e9f; q.memcpy(const_cast<float*>(L[il].bias), b.data(), EXPERTS * 4).wait_and_throw(); }
    }
    void place(const LoadOptions& o) {  // hot: 1 in VRAM for good, 0 in pinned RAM, 2 in ordinary RAM, 3 only in the file
        using namespace ds4; heat.assign(size_t(BLOCKS) * EXPERTS, 0.0f); seen.assign(heat.size(), 0); std::vector<int> order; for (int e = 0; e < EXPERTS; e++) for (int l = 0; l < BLOCKS; l++) order.push_back(l * EXPERTS + e);
        if (!o.profile.empty()) { std::unique_ptr<FILE, int (*)(FILE*)> f(fopen(o.profile.c_str(), "rb"), [](FILE* p) { return p ? fclose(p) : 0; }); uint32_t magic = 0; std::vector<uint32_t> c(size_t(BLOCKS) * EXPERTS); if (!f || fread(&magic, 4, 1, f.get()) != 1 || magic != 0x50453451u || fread(c.data(), 4, c.size(), f.get()) != c.size()) throw std::runtime_error(o.profile + ": not an expert profile for this model"); double sum = 0; for (uint32_t x : c) sum += x; if (sum > 0) for (size_t i = 0; i < c.size(); i++) heat[i] = float(c[i] / sum * BLOCKS * USED); std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return c[a] > c[b]; }); }
        std::vector<Slot> slots; while (slots.size() < order.size()) { auto s = vram.try_plan(BLOB); if (!s) break; slots.push_back(*s); } const size_t all = order.size(), extra = stage_size + 2 * HALF * BLOB + 1 * GiB, fr = free_ram(); if (slots.size() < 128) throw BudgetError("too little VRAM is free for the experts");
        size_t places = slots.size() == all ? 0 : slots.size() * 4 / 5; auto need = [&] { return (all - slots.size() + places) * BLOB + extra + o.ram_reserve; }; while (places > 64 && need() > fr) places--; if (need() > fr) throw BudgetError("needs " + fmt_gib(need() - o.ram_reserve) + " of system RAM, but only " + fmt_gib(fr) + " is free and " + fmt_gib(o.ram_reserve) + " is reserved");
        const auto [ask, grow, spare] = promised(); const uint64_t others = vram.planned() + extra + spare; const size_t most = std::min<size_t>(most_pinned() / BLOB, std::max<size_t>(256, ask > others ? size_t((ask - others) / BLOB) : 0));  // see commit.hpp
        const uint64_t taken = vram.planned() + most * BLOB + extra + o.ram_reserve + 4 * GiB; const size_t own = ask - grow > taken ? size_t((ask - grow - taken) / BLOB) : 0; fprintf(stderr, "[loading] %s of the experts may be pinned; Windows can still promise %s, %s of it by enlarging its page file\n", fmt_gib(uint64_t(most) * BLOB).c_str(), fmt_gib(ask).c_str(), fmt_gib(grow).c_str()); hot = int(slots.size() - places); cold = int(all) - hot; for (size_t i = 0; i < all; i++) { const int id = order[i]; if (i < size_t(hot)) { hot_slots.push_back({id, slots[i]}); L[id / EXPERTS].hot[id % EXPERTS] = 1; } else if (i >= hot + most) { { L[id / EXPERTS].hot[id % EXPERTS] = i < hot + most + own ? 2 : 3; away++; if (i >= hot + most + own) in_file++; } } } guest_slots.assign(slots.begin() + hot, slots.end());
    }
    void fill() {
        using namespace ds4; vram.commit(); for (auto& w : wants) w.set(vram.ptr(w.slot)); for (auto& [id, s] : hot_slots) L[id / EXPERTS].ptr[id % EXPERTS] = vram.ptr(s); for (auto& s : guest_slots) guests.push_back({-1, 0, vram.ptr(s)}); guest_of.assign(size_t(BLOCKS) * EXPERTS, -1);
        stage = sycl::malloc_host<uint8_t>(stage_size, q); if (!stage) throw BudgetError("could not pin staging memory"); struct Free { sycl::queue& q; uint8_t*& p; ~Free() { sycl::free(p, q); p = nullptr; } } done{q, stage}; if (cold) port = pin<uint8_t>(size_t(2 * HALF) * BLOB); host_ptr = pin<uint8_t*>(USED * W);
        for (auto& w : wants) if (w.load) w.load(); wants.clear();
        { const Gguf& g = of("token_embd.weight"); const Tensor& t = g.at("token_embd.weight"); emb_type = t.type; emb_row = t.bytes / t.dims[1]; read_file(g, t.offset, t.bytes); emb_store.assign(raw.begin(), raw.begin() + t.bytes); raw.clear(); raw.shrink_to_fit(); }
        std::vector<uint8_t*> all(size_t(BLOCKS) * EXPERTS); state = std::vector<std::atomic<uint8_t>>(size_t(BLOCKS) * EXPERTS); held = std::vector<std::atomic<uint8_t>>(state.size()); for (int i = 0; i < BLOCKS; i++) { const Source f = source(i); for (auto* g : f.g) if (!maps.count(g)) maps[g] = g->map(); } to_load = cold - in_file;
        for (int i = 0; i < BLOCKS; i++) { Layer& l = L[i]; const Source f = source(i); size_t n = 0, m = 0; for (int e = 0; e < EXPERTS; e++) { n += l.hot[e] == 0; m += l.hot[e] == 2; } uint8_t *p = n ? pin<uint8_t>(n * BLOB) : nullptr, *o = nullptr; if (m) { plain.push_back(std::make_unique_for_overwrite<uint8_t[]>(m * BLOB + 64)); o = reinterpret_cast<uint8_t*>((uintptr_t(plain.back().get()) + 63) & ~uintptr_t(63)); }
            std::vector<int> stay; for (int e = 0; e < EXPERTS; e++) if (l.hot[e] == 0) { l.home[e] = p; p += BLOB; } else if (l.hot[e] == 2) { l.home[e] = o; o += BLOB; } else if (l.hot[e] == 3) state[size_t(i) * EXPERTS + e] = HERE; else stay.push_back(e);
            // Those that stay in VRAM are read now. Neighbours in the file, and those with small gaps between them, in one go.
            for (size_t a = 0; a < stay.size();) { size_t b = a + 1; while (b < stay.size() && stay[b] - stay[b - 1] <= 3 && stay[b] - stay[a] < 16) b++; const int first = stay[a], c = stay[b - 1] - first + 1; std::vector<uint8_t> in(c * file_mat(2));
                for (int side = 0; side < 3; side++) { read_mats(*f.g[side], f.at[side], first, c, in.data(), side); parallel_for(int(b - a), [&](int k) { pack(in.data() + (stay[a + k] - first) * file_mat(side), side, stage + k * BLOB); }, 8); } for (size_t k = a; k < b; k++) q.memcpy(l.ptr[stay[k]], stage + (k - a) * BLOB, BLOB); q.wait_and_throw(); a = b; }
            std::copy(l.ptr.begin(), l.ptr.end(), all.begin() + size_t(i) * EXPERTS); }
        send(table, all.data(), all.size() * 8);
    }
    // ---- One pass or batch of n tokens.
    void mat(const Mat& m, const ActM& x, int n, float* y) { const int Q = mixed_split(m.K, m.N); if (n == 1) mixed_mv<MFmt::Q8_0, 1>(q, m.w, m.N, m.K, Q, x, y, nullptr); else if (n == W) mixed_mv<MFmt::Q8_0, W>(q, m.w, m.N, m.K, Q, x, y, nullptr); else mixed_batch<MFmt::Q8_0>(q, m.w, m.N, m.K, x, n, y, nullptr); }
    void attend(const Layer& l, int n) { with_bits([&](auto b) { attend_as<b()>(l, n); }); }
    template <int BITS> void attend_as(const Layer& l, int n) {  // AX -> U_
        constexpr int MIX = BITS < 8 ? 4 : 8;  // what is only mixed is the same for all smaller formats
        using namespace ds4; const float* tab = turns[l.ratio > 0]; mat(l.qa, AX, n, LQ); mixed_norm<QL>(q, n, LQ, nullptr, l.qa_norm, EPS, LA, nullptr); mat(l.kv, AX, n, KF); keep_near<MIX>(q, n, KF, l.kv_norm, tab, l.c, WIN); lap("keys");
        if (l.ratio) { mat(l.ckv, AX, n, CK); mat(l.cga, AX, n, CG); int8_t* k = l.c.k + size_t(RING) * HD; float* s = l.c.s + RING * 4;
            if (l.ratio == 4) { compress<4, HD, BITS>(q, n, CK, CG, l.ape, l.cnorm, tab, l.past, k, s, WIN); ds4::keep_past<4>(q, n, 2 * HD, CK, CG, l.past, WIN); mat(l.xkv, AX, n, XK); mat(l.xga, AX, n, XG); compress<4, ID, BITS>(q, n, XK, XG, l.xape, l.xnorm, tab, l.xpast, l.c.i, l.c.is, WIN); ds4::keep_past<4>(q, n, 2 * ID, XK, XG, l.xpast, WIN); mat(l.proj, AX, n, PW); }
            else { compress<128, HD, BITS>(q, n, CK, CG, l.ape, l.cnorm, tab, l.past, k, s, WIN); ds4::keep_past<128>(q, n, HD, CK, CG, l.past, WIN); } lap("compressed rows"); }
        const int N = l.rows; for (int t = 0; t < n; t += SLICE) { const int m = std::min(SLICE, n - t); const ActM la = shift(LA, t, QL); latest(q, m, N, CH_, WIN, t);
            if (l.ratio == 4) { mat(l.iq, la, m, IQ); ask<ID, IH, false, MIX>(q, m, IQ, PW + size_t(t) * IH, 0.011048543456039806f, tab, XI, XS, WIN, t); score<BITS>(q, m, rows4, XI, XS, l.c, SC, WIN, t); choose(q, m, rows4, N, SC, CH_, WIN, t); lap("index"); }  // 1 / sqrt(128) / sqrt(64)
            mat(l.qb, la, m, QF); lap("questions"); ask<HD, QH, true, MIX>(q, m, QF, nullptr, 0.044194173824159216f, tab, QI, QS, WIN, t); if (m <= 8) weigh<16, BITS>(q, m, N, QI, QS, CH_, l.c, WE); else weigh<128, BITS>(q, m, N, QI, QS, CH_, l.c, WE); lap("scores");  // 1 / sqrt(512)
            if (m <= 8) blend<8, BITS>(q, m, N, WE, CH_, l.c, l.sinks, AO); else blend<4, BITS>(q, m, N, WE, CH_, l.c, l.sinks, AO); lap("values"); const int P = m <= 8 ? 8 : m; ds4::close<MIX>(q, m, P, AO, tab, TA, WIN, t); float* go = GO;
            if (m == 1) grouped_mv<MFmt::Q8_0, 1>(q, l.oa.w, TA, GO); else if (m == W) grouped_mv<MFmt::Q8_0, W>(q, l.oa.w, TA, GO); else for (int g = 0; g < OUTG; g++) mixed_batch<MFmt::Q8_0>(q, l.oa.w + g * m_bytes<MFmt::Q8_0>(GOUT, E), GOUT, E, shift(TA, size_t(g) * P, E), m, GO + size_t(g) * m * GOUT, nullptr);
            if (m <= 8) mixed_input<OUTG * GOUT>(q, m, OB, [=](const sycl::sub_group& sg, size_t i) { return blk1(sg, go + i); }); else mixed_input<OUTG * GOUT>(q, m, OB, [=](const sycl::sub_group& sg, size_t i) { const size_t a = i / (OUTG * GOUT), c = i % (OUTG * GOUT); return blk1(sg, go + (c / GOUT * m + a) * GOUT + c % GOUT); }); mat(l.ob, OB, m, U_ + size_t(t) * E); lap("output"); }
    }
    template <int T, int G> void jobs(ds4::Run r, ActM x, bool single) {
        using namespace ds4; constexpr int QU = T == 8 ? 1 : T == 1 ? 2 : 1, QN = T == 8 ? 1 : 2; expert_mat<GU, FF, E, T, QU, G>(q, r, 0, x, single, false, Y1, true, grid); expert_mat<GU, FF, E, T, QU, G>(q, r, GMAT, x, single, false, Y3, true, grid); lap("experts up"); expert_act(q, r, T, J.token, Y1, Y3, SA); lap("experts act"); expert_mat<DN, E, FF, T, QN, 1>(q, r, 2 * GMAT, SA, false, true, Y2, false, nullptr); lap("experts down");
    }
    // cut(layer, tokens, whether its experts run next): with experts in ordinary RAM, a recording is cut in pieces, so that the CPU can bring them in between.
    // The first cut is after the router's choice, the second before the experts. What lies between keeps the GPU busy meanwhile.
    // When the CPU computes the experts that are not in VRAM, the second cut comes after the GPU's experts, before all results are added up.
    std::function<void(int, int, bool)> cut; std::function<void(int, int)> ahead;  // ahead: before the GPU's experts are launched, without recordings
    // The experts and the shared expert, for AX and PH. -> RT, SX
    void experts(int il, int n) {
        using namespace ds4; const Layer& l = L[il]; uint32_t* uses = USES + size_t(il) * EXPERTS; ink::HJobs h{}; h.j[0] = {l.router, PH, LG}; ink::half_mm<16>(q, 1, h, EXPERTS, E, n); route(q, n, LG, l.bias, l.fixed, TOK, IDS, SH); if (cut) cut(il, n, false); lap("route");
        mat(l.sg, AX, n, FG); mat(l.su, AX, n, FU); { const float *g = FG, *u = FU; mixed_input<FF>(q, n, FA, [=](const sycl::sub_group& sg, size_t i) { return ds4::act(blk1(sg, g + i), blk1(sg, u + i)); }); } mat(l.sd, FA, n, SX); lap("shared expert"); if (cut && !pool) cut(il, n, true); if (ahead) ahead(il, n);
        if (n == 1) { count_uses(q, IDS, uses); jobs<1, 1>({nullptr, IDS, table + size_t(il) * EXPERTS, USED}, AX, true); if (cut && pool) cut(il, n, true); collect(q, 1, 1, Y2, nullptr, SH, RT); }
        else { make_jobs(q, n, IDS, J, uses); gather(q, n, J, AX, XJ, XD); lap("jobs"); if (n == W) jobs<W, 1>({nullptr, J.expert, table + size_t(il) * EXPERTS, max_jobs(W)}, {XJ, XD, nullptr}, false); else staged(l, n); if (cut && pool) cut(il, n, true); collect(q, n, n == W ? W : 8, Y2, J.where, SH, RT); } if (cut && pool) { q.memcpy(CPU_Y, cpu_y, size_t(n) * E * 4); const float* a = CPU_Y; float* y = RT; q.parallel_for(sycl::range<1>(size_t(n) * E), [=](sycl::id<1> i) { y[i] += a[i]; }); } lap("collect");
    }
    // A batch: the experts that are in VRAM run while the first of the others arrive. The staging area has two halves: one is filled while the other is in use.
    int *host_jobs = nullptr, *host_list = nullptr; uint8_t** host_now = nullptr; uint64_t copied_n = 0;
    void staged(const Layer& l, int n) {
        using namespace ds4; const int N = max_jobs(n); q.memcpy(host_jobs, J.expert, size_t(N) * 4).wait_and_throw(); std::vector<std::vector<int>> of_expert(EXPERTS); for (int j = 0; j < N; j++) if (host_jobs[j] >= 0) of_expert[host_jobs[j]].push_back(j);
        struct Lot { int first, jobs; std::vector<int> bring; }; std::vector<Lot> lots; int at = 0; bool fresh = true; auto add = [&](int e, bool bring, int room) { if (fresh || lots.back().jobs + int(of_expert[e].size()) > LOT || (bring && int(lots.back().bring.size()) == room)) { lots.push_back({at, 0, {}}); fresh = false; } Lot& t = lots.back(); if (bring) t.bring.push_back(e); for (int j : of_expert[e]) host_list[at++] = j; t.jobs += int(of_expert[e].size()); };
        const int il = int(&l - L.data()); for (int e = 0; e < EXPERTS; e++) { host_now[e] = in_vram(il, e); if (of_expert[e].size() > size_t(LOT)) throw std::logic_error("too many tokens for one expert"); if (host_now[e] && !of_expert[e].empty()) add(e, false, 0); } const size_t local = lots.size(); fresh = true; for (int e = 0; e < EXPERTS; e++) if (!host_now[e] && !of_expert[e].empty()) add(e, true, HALF);
        { std::vector<int> wanted; for (size_t i = local; i < lots.size(); i++) wanted.insert(wanted.end(), lots[i].bring.begin(), lots[i].bring.end()); settle_in(il, wanted); }
        for (size_t i = local; i < lots.size(); i++) for (size_t k = 0; k < lots[i].bring.size(); k++) host_now[lots[i].bring[k]] = STG + ((i - local) % 2 * HALF + k) * BLOB;
        q.memcpy(NOW, host_now, size_t(EXPERTS) * 8); q.memcpy(LIST, host_list, size_t(at) * 4); std::vector<sycl::event> here(lots.size());  // The copies are kernels on the same queue: a copy engine writes past the cache, and eager kernels may then read what was there before.
        auto bring = [&](size_t i) { if (i >= lots.size()) return; auto& b = lots[i].bring; std::vector<const uint8_t*> src(b.size()); std::vector<int> away_; uint8_t* half_ = port + (i - local) % 2 * HALF * BLOB; for (size_t k = 0; k < b.size(); k++) { if (staged_in(l, b[k])) { away_.push_back(int(k)); src[k] = half_ + k * BLOB; } else src[k] = l.home[b[k]]; }
            if (!away_.empty()) { if (i >= local + 2) here[i - 2].wait(); parallel_for(int(away_.size()), [&](int x) { lift(il, b[away_[x]], half_ + away_[x] * BLOB); }, 6); }
            for (size_t k = 0; k < b.size(); k++) { size_t m = 1; while (k + m < b.size() && src[k + m] == src[k] + m * BLOB && l.hot[b[k + m]] == l.hot[b[k]]) m++; here[i] = to_vram(l, b[k], host_now[b[k]], src[k], m * BLOB); k += m - 1; } copied_n += b.size(); };
        bring(local); if (!timing) bring(local + 1); lap("experts copied");
        for (size_t i = 0; i < lots.size(); i++) { if (i >= local) { if (timing) { if (i > local) bring(i); here[i].wait(); lap("experts copied"); } } jobs<8, 2>({LIST + lots[i].first, J.expert, NOW, lots[i].jobs}, {XJ, XD, nullptr}, false); if (i >= local && !timing) bring(i + 2); }
        q.wait_and_throw();
    }
    void layer(int il, int n) {
        using namespace ds4; const Layer& l = L[il]; Out a; a.a = AX; hub_read<24>(q, n, S, l.hub, l.norm, a, CF); lap("streams"); attend(l, n); hub_write(q, n, S, CF, U_, nullptr); Out f; f.a = AX; f.h = PH; hub_read<24>(q, n, S, l.fhub, l.ffn_norm, f, CF); lap("streams"); experts(il, n); hub_write(q, n, S, CF, RT, SX); lap("streams");
    }
    // ---- A pass of 1 or W tokens with fewer, larger launches: 22 in a layer instead of 44, and the same math. Only without recordings, since what it launches depends on the
    // position. A layer's results go into the streams in the kernel that reads them for the next block. B4A_FUSE=0: one launch for each step.
    static bool fused_wanted() { const char* s = std::getenv("B4A_FUSE"); return !s || *s != '0'; } bool fuse = fused_wanted();
    void many(const ds4::Mvs& m, const ActM& x, int n) { if (n == 1) ds4::many_mv<1>(q, m, x); else ds4::many_mv<W>(q, m, x); }
    void attend_fused(const Layer& l, int n) { with_bits([&](auto b) { fused_as<b()>(l, n); }); }
    template <int BITS> void fused_as(const Layer& l, int n) {
        constexpr int MIX = BITS < 8 ? 4 : 8;  // what is only mixed is the same for all smaller formats
        using namespace ds4; const float* tab = turns[l.ratio > 0]; const bool idx = l.ratio == 4 && (host_at + n) / 4 > TOP; auto add = [](Mvs& v, const Mat& m, float* y) { v.add(m.w, m.N, m.K, y); };
        { Mvs v; add(v, l.qa, LQ); add(v, l.kv, KF); if (l.ratio) { add(v, l.ckv, CK); add(v, l.cga, CG); } if (l.ratio == 4) { add(v, l.xkv, XK); add(v, l.xga, XG); if (idx) add(v, l.proj, PW); } many(v, AX, n); lap("keys"); }
        { Settle s; s.ratio = l.ratio; s.lq = LQ; s.qa_norm = l.qa_norm; s.kf = KF; s.kv_norm = l.kv_norm; s.tab = tab; s.la = LA; s.c = l.c; s.past = l.past; s.xpast = l.xpast; if (l.ratio) s.a = {CK, CG, l.ape, l.cnorm, l.past, l.c.k + size_t(RING) * HD, l.c.s + RING * 4}; if (l.ratio == 4) s.x = {XK, XG, l.xape, l.xnorm, l.xpast, l.c.i, l.c.is}; settle<BITS>(q, n, s, WIN); lap("compressed rows"); }
        const int N = l.rows; { Mvs v; add(v, l.qb, QF); if (idx) add(v, l.iq, IQ); many(v, LA, n); } { Asked a; a.qf = QF; a.iq = IQ; a.pw = PW; a.tab = tab; a.qi = QI; a.xi = XI; a.qs = QS; a.xs = XS; a.ids = CH_; a.N = N; a.ratio = l.ratio; a.idx = idx; ask_all<MIX>(q, n, a, WIN); } lap("questions");
        if (idx) { score<BITS>(q, n, rows4, XI, XS, l.c, SC, WIN, 0); choose(q, n, rows4, N, SC, CH_, WIN, 0); lap("index"); } weigh<16, BITS>(q, n, N, QI, QS, CH_, l.c, WE); lap("scores"); blend<8, BITS>(q, n, N, WE, CH_, l.c, l.sinks, AO); lap("values"); ds4::close<MIX>(q, n, 8, AO, tab, TA, WIN, 0); float* go = GO;
        if (n == 1) grouped_mv<MFmt::Q8_0, 1>(q, l.oa.w, TA, GO); else grouped_mv<MFmt::Q8_0, W>(q, l.oa.w, TA, GO); mixed_input<OUTG * GOUT>(q, n, OB, [=](const sycl::sub_group& sg, size_t i) { return blk1(sg, go + i); }); mat(l.ob, OB, n, U_); lap("output");
    }
    template <int T> void jobs_fused(ds4::Run r, ActM x, bool single) { using namespace ds4; constexpr int QU = T == 1 ? 2 : 1, QN = 2; expert_pair<GU, FF, E, T, QU, 1>(q, r, GMAT, x, single, Y1, Y3, grid); lap("experts up"); expert_act(q, r, T, J.token, Y1, Y3, SA); lap("experts act"); expert_mat<DN, E, FF, T, QN, 1>(q, r, 2 * GMAT, SA, false, true, Y2, false, nullptr); lap("experts down"); }
    ds4::Result experts_fused(int il, int n) {  // what the layer's second half made
        using namespace ds4; const Layer& l = L[il]; uint32_t* uses = USES + size_t(il) * EXPERTS; ink::HJobs h{}; h.j[0] = {l.router, PH, LG}; ink::half_mm<16>(q, 1, h, EXPERTS, E, n); route(q, n, LG, l.bias, l.fixed, TOK, IDS, SH, n == 1 ? uses : nullptr); if (cut) cut(il, n, false); lap("route");
        { Mvs v; v.add(l.sg.w, l.sg.N, l.sg.K, FG); v.add(l.su.w, l.su.N, l.su.K, FU); many(v, AX, n); } { const float *g = FG, *u = FU; mixed_input<FF>(q, n, FA, [=](const sycl::sub_group& sg, size_t i) { return ds4::act(blk1(sg, g + i), blk1(sg, u + i)); }); } mat(l.sd, FA, n, SX); lap("shared expert"); if (ahead) ahead(il, n);
        if (n == 1) jobs_fused<1>({nullptr, IDS, table + size_t(il) * EXPERTS, USED}, AX, true); else { make_jobs(q, n, IDS, J, uses); gather(q, n, J, AX, XJ, XD); lap("jobs"); jobs_fused<W>({nullptr, J.expert, table + size_t(il) * EXPERTS, max_jobs(W)}, {XJ, XD, nullptr}, false); }
        if (cut) cut(il, n, true); Result m; m.y = Y2; m.share = SH; m.where = n == 1 ? nullptr : J.where; m.T = n; m.u2 = SX; m.cpu = cpu_dirty ? cpu_y : nullptr; return m;
    }
    int host_at = 0;  // tokens before this pass
    void whole(int n) {  // body and finish
        if (!(fuse && pool && eager && (n == 1 || n == W))) { body(n); finish(n); return; } using namespace ds4; host_at = pos; float* s = S; q.parallel_for(sycl::range<1>(size_t(n) * E), [=](sycl::id<1> i) { float* x = s + i / E * FLAT + i % E; x[E] = x[2 * E] = x[3 * E] = x[0]; });
        Out a, f; a.a = f.a = AX; f.h = PH; hub_read<24>(q, n, S, L[0].hub, L[0].norm, a, CF); lap("streams");
        for (int il = 0; il < LAYERS; il++) { const Layer& l = L[il]; attend_fused(l, n); Result u; u.u = U_; hub_read<24, true>(q, n, S, l.fhub, l.ffn_norm, f, CF, u); lap("streams"); const Result m = experts_fused(il, n);
            if (il + 1 < LAYERS) hub_read<24, true>(q, n, S, L[il + 1].hub, L[il + 1].norm, a, CF, m); else hub_read<4, true>(q, n, S, last_hub, out_norm, a, CF, m); lap("streams"); }
        logits(n);
    }
    // The token's vector is already in the first stream of S.
    void body(int n, const std::function<void(int)>& after = nullptr) {
        using namespace ds4; float* s = S; q.parallel_for(sycl::range<1>(size_t(n) * E), [=](sycl::id<1> i) { float* x = s + i / E * FLAT + i % E; x[E] = x[2 * E] = x[3 * E] = x[0]; }); for (int il = 0; il < LAYERS; il++) { if (batching) may_stop(); layer(il, n); if (after) after(il); }
    }
    void finish(int n) { using namespace ds4; Out o; o.a = AX; hub_read<4>(q, n, S, last_hub, out_norm, o, nullptr); logits(n); }
    void logits(int n) { mat(head, AX, n, LOGIT); for (int t = 0; t < n; t++) argmax(q, LOGIT + size_t(t) * C::VOCAB, C::VOCAB, TMP, NEXT + t); lap("head"); }

    // ---- Passes.
    using Graph = ex::command_graph<ex::graph_state::executable>; struct Piece { std::unique_ptr<Graph> graph; int layer = -1, ids = 0; bool gate = false; }; using Pieces = std::vector<Piece>;  // layer: whose choice this piece ends with. gate: the next piece needs those experts
    Pieces graphs[W + 1]; int* host_ids = nullptr; double record_s = 0; int passes[W + 1] = {}; static constexpr int SLOTS = 8;
    float *host_x = nullptr, *host_logits = nullptr, *bulk_x = nullptr; ds4::Win* host_win = nullptr; int *host_next = nullptr, *host_tok = nullptr, *bulk_tok = nullptr; int turn = 0, pos = 0, last_next = 0, proposed = 0;
    uint64_t bulk_n = 0; double bulk_s = 0, lap_t = 0; bool prof = std::getenv("B4A_PROF") != nullptr, timing = false, loud = false; std::map<std::string, double> laps;
    static double secs() { return Model::secs(); }
    // B4A_GPU_TIMES=1: marks in the GPU's own timeline, without waiting, in 40 passes of one token. What lies between two marks counts for the later one, idle time included.
    struct Tag { const char* name; sycl::event e; }; std::vector<Tag> marks; bool marking = false; int mark_passes = std::getenv("B4A_GPU_TIMES") ? 40 : 0, marked = 0; std::map<std::string, double> gpu_ms; double gpu_all = 0;
    void mark(const char* name) { marks.push_back({name, sycl::ext::oneapi::experimental::submit_profiling_tag(q)}); }
    void read_marks() { q.wait_and_throw(); auto at = [&](size_t i) { return double(marks[i].e.template get_profiling_info<sycl::info::event_profiling::command_end>()) * 1e-6; }; for (size_t i = 1; i < marks.size(); i++) gpu_ms[marks[i].name] += at(i) - at(i - 1); if (!marks.empty()) gpu_all += at(marks.size() - 1) - at(0); marks.clear(); marking = false; marked++; }
    void lap(const char* name) { if (marking) mark(name); if (!timing) return; q.wait_and_throw(); const double t = secs(); laps[name] += t - lap_t; lap_t = t; if (loud) { printf("  %s ok\n", name); fflush(stdout); } }
    void embed(int id, float* o) const { if (id < 0 || id >= C::VOCAB) throw std::runtime_error("token " + std::to_string(id) + " is outside the vocabulary"); any_row(emb_type, emb_store.data() + size_t(id) * emb_row, E, o); }
    // The vectors of n tokens, one after the other, to the first stream of each.
    void place_x(const float* hx, int n) { q.ext_oneapi_memcpy2d(S, size_t(ds4::FLAT) * 4, hx, size_t(E) * 4, size_t(E) * 4, size_t(n)); }
    void upload(const int* t, int n, int T, float* hx, int* ht, ds4::Win* hw) { for (int i = 0; i < T; i++) { ht[i] = t[std::min(i, n - 1)]; embed(ht[i], hx + size_t(i) * E); } hw->pos = pos; place_x(hx, T); q.memcpy(TOK, ht, size_t(T) * 4); q.memcpy(WIN, hw, sizeof(ds4::Win)); }
    // ---- The CPU's share: the experts of a pass that are not in VRAM, computed where they lie. Moving one takes 7 MB over the bus, its input and result 20 KB.
    // B4A_CPU_EXPERTS=0: bring them to the GPU instead. B4A_CPU_THREADS: default one for each thread of the fast cores.
    cpu::Arrivals arrivals; std::unique_ptr<cpu::Pool> pool; cpu::Experts<ds4::E, ds4::FF, true> cpu_run; std::vector<cpu::Expert> cpu_ex; std::vector<cpu::Use> cpu_uses; std::vector<int8_t> cpu_q; std::vector<float> cpu_s; cpu::Act cpu_act[W]; int8_t* cpu_x = nullptr; float *cpu_d = nullptr, *cpu_w = nullptr, *cpu_y = nullptr; bool cpu_dirty = true; int real = W; double cpu_time = 0; uint64_t cpu_n = 0;
    struct Awake { cpu::Pool* p; explicit Awake(cpu::Pool* x) : p(x) { if (p) p->awake(true); } ~Awake() { if (p) p->awake(false); } };
    void hire() {
        const char *s = std::getenv("B4A_CPU_EXPERTS"), *n = std::getenv("B4A_CPU_THREADS"), *m = std::getenv("B4A_SWAPS"), *r = std::getenv("B4A_SPLIT"), *g = std::getenv("B4A_EAGER"); if (!cold || (s && *s == '0') || cpu::isa() == cpu::Isa::None) return; if (m) moves = std::clamp(std::atoi(m), 0, MOVES); if (r) share_sent = std::clamp(std::atoi(r), 0, 100); eager = !g || *g != '0'; cpu_x = pin<int8_t>(size_t(E) * 8); cpu_d = pin<float>(E / 16); cpu_w = pin<float>(W * ds4::USED); cpu_y = pin<float>(size_t(W) * E); move_port = pin<uint8_t>(size_t(MOVES) * ds4::BLOB); move_ptr = pin<uint8_t*>(size_t(2) * FILL); send_ptr = pin<uint8_t*>(size_t(LAYERS) * 2 * ds4::USED * W); std::fill(host_ids, host_ids + W * ds4::USED, -7); cpu_q.resize(size_t(W) * E); cpu_s.resize(size_t(W) * E / 32);
        pool = std::make_unique<cpu::Pool>(std::clamp(n ? std::atoi(n) : cpu::fast_cores().empty() ? std::min(12, int(std::thread::hardware_concurrency())) : int(cpu::fast_cores().size()), 1, 64)); cpu::use_fast_cores(); fprintf(stderr, "[experts] the CPU computes those not in VRAM with %d threads%s\n", pool->size(), cpu::fast_cores().empty() ? "" : " on its fast cores"); }
    sycl::event choice(int n) { if (pool) { cpu::Arrivals::mark(cpu_x, cpu_d, cpu_w, ds4::E, n, ds4::USED); q.memcpy(cpu_x, AX.q, size_t(E) * 8); q.memcpy(cpu_d, AX.d, size_t(E / 16) * 4); q.memcpy(cpu_w, SH, size_t(n) * ds4::USED * 4); } return q.memcpy(host_ids, IDS, size_t(n) * ds4::USED * 4); }  // what the CPU needs to know
    // Without recordings, by default: a recording takes longer to launch each time it runs, and a pass here has 87 of them. B4A_EAGER=0: recordings.
    bool eager = true; int share_sent = 12; uint8_t** send_ptr = nullptr; double t_launch = 0, t_wait = 0, t_at = 0; int timed = 0;
    void tick(double& to) { const double t = secs(); to += t - t_at; t_at = t; }
    void arrive(int ids, sycl::event& chosen) { const volatile int* v = host_ids; const double end = secs() + 0.5; int i = 0; while (i < ids) { if (v[i] != -7) { i++; continue; } _mm_pause(); if (secs() > end) { chosen.wait(); return; } } if (pool && !arrivals.wait(cpu_x, cpu_d, cpu_w, ds4::E, ids / ds4::USED, ds4::USED)) chosen.wait(); }
    void launch(int T) {
        Awake up(pool.get()); sycl::event chosen; bool here = false; t_at = secs(); auto wait = [&](int n) { q.ext_oneapi_prod(); tick(t_launch); if (!here) arrive(n * ds4::USED, chosen); here = true; tick(t_wait); };
        cut = [&](int il, int n, bool gate) { if (!gate) { chosen = choice(n); here = false; q.ext_oneapi_prod(); tick(t_launch); return; } wait(n); if (marking) mark("experts down"); compute(il, std::min(n, real) * ds4::USED); if (marking) mark("idle, the CPU's experts"); std::fill(host_ids, host_ids + n * ds4::USED, -7); t_at = secs(); };
        if (share_sent) ahead = [&](int il, int n) { wait(n); send_some(il, std::min(n, real) * ds4::USED); t_at = secs(); };
        marking = T == 1 && marked < mark_passes && timed > 100; if (marking) mark("start"); try { whole(T); } catch (...) { cut = nullptr; ahead = nullptr; throw; } if (marking) read_marks(); cut = nullptr; ahead = nullptr; q.ext_oneapi_prod(); tick(t_launch); timed++;
    }
    // share_sent percent of the missing experts of a layer, those used most of late, cross the bus and run on the GPU while the CPU computes the others.
    void send_some(int il, int n) {
        using namespace ds4; Layer& l = L[il]; if (places_used < int(guests.size())) return; std::vector<int> miss; for (int i = 0; i < n; i++) { const int e = host_ids[i]; if (e < 0 || e >= EXPERTS) throw std::runtime_error("the router chose an expert that is not there"); if (!in_vram(il, e)) miss.push_back(e); } std::sort(miss.begin(), miss.end()); miss.erase(std::unique(miss.begin(), miss.end()), miss.end()); const int most = (int(miss.size()) * share_sent + 50) / 100; if (!most) return;
        std::erase_if(miss, [&](int e) { return l.hot[e] != 0 || state[size_t(il) * EXPERTS + e] != HERE; }); const float* w = &heat[size_t(il) * EXPERTS]; std::sort(miss.begin(), miss.end(), [&](int a, int b) { return w[a] > w[b]; }); uint8_t** p = send_ptr + size_t(il) * 2 * USED * W;
        for (int i = 0; i < std::min(most, int(miss.size())); i++) { int g = -1; for (int j = 0; j < int(guests.size()); j++) { const int id = guests[j].id; if (seen[id] != clock_ && id / EXPERTS != il && (g < 0 || heat[id] < heat[guests[g].id])) g = j; } if (g < 0) return; Guest& v = guests[g]; const int id = il * EXPERTS + miss[i]; guest_of[v.id] = -1; *p = nullptr; q.memcpy(table + v.id, p++, 8); copy_in(q, v.at, l.home[miss[i]], BLOB); *p = v.at; q.memcpy(table + id, p++, 8); v.id = id; guest_of[id] = g; seen[id] = clock_; heat[id] += 1 - FADE; sent_n++; }
    }
    uint64_t sent_n = 0;
    void serve(int il, int n) { if (pool) compute(il, std::min(n, real * ds4::USED)); else invite(il, host_ids, n); }
    // The results of layer il's experts that are not in VRAM, times their shares, to cpu_y.
    void compute(int il, int n) {
        using namespace ds4; Layer& l = L[il]; const double t0 = secs(); std::vector<std::pair<int, int>> miss; asked += n; for (int i = 0; i < n; i++) { const int e = host_ids[i], id = il * EXPERTS + e; if (e < 0 || e >= EXPERTS) throw std::runtime_error("the router chose an expert that is not there"); if (seen[id] != clock_) { seen[id] = clock_; heat[id] += 1 - FADE; if (!in_vram(il, e)) missed.push_back(id); } if (!in_vram(il, e)) miss.push_back({e, i}); }
        if (miss.empty()) { if (cpu_dirty) std::memset(cpu_y, 0, size_t(W) * E * 4); cpu_dirty = false; return; } std::sort(miss.begin(), miss.end()); std::vector<int> all; for (auto& [e, i] : miss) if (all.empty() || all.back() != e) all.push_back(e); settle_in(il, all); cpu_ex.clear(); cpu_uses.clear(); constexpr size_t CG = size_t(E / 256) * m_unit<GU>(), CD = size_t(FF / 256) * m_unit<DN>(); std::vector<int> up;
        for (int e : all) { const uint8_t* h = l.home[e]; if (!h && held[size_t(il) * EXPERTS + e]) { const Source f = source(il); auto at = [&](int side) { return maps.at(f.g[side]) + f.at[side] + e * file_mat(side); }; cpu_ex.push_back({at(0), at(1), at(2), 0, 0, uint32_t(MTr<GU>::type), uint32_t(MTr<DN>::type)}); continue; } if (!h) { up.push_back(e); h = port + (up.size() - 1) * BLOB; } cpu_ex.push_back({h, h + GMAT, h + 2 * GMAT, CG, CD, uint32_t(MTr<GU>::type), uint32_t(MTr<DN>::type)}); }
        static_assert(USED * W <= 2 * HALF); if (!up.empty()) parallel_for(int(up.size()), [&](int k) { lift(il, up[k], port + size_t(k) * BLOB); }, 4); { int at = 0; for (auto& [e, i] : miss) { while (all[at] != e) at++; cpu_uses.push_back({at, i / USED, cpu_w[i]}); } }
        for (int t = 0; t < (n + USED - 1) / USED; t++) { for (int c = 0; c < E / 32; c++) { std::memcpy(&cpu_q[size_t(t) * E + c * 32], cpu_x + size_t(c) * 256 + t * 32, 32); cpu_s[size_t(t) * (E / 32) + c] = cpu_d[c / 4 * 8 + t]; } cpu_act[t] = {&cpu_q[size_t(t) * E], &cpu_s[size_t(t) * (E / 32)], nullptr}; }
        std::memset(cpu_y, 0, size_t(W) * E * 4); cpu_dirty = true; if (!cpu_run.run(*pool, cpu_ex, cpu_uses, cpu_act, W, cpu_y)) throw std::runtime_error("no CPU kernel for the experts"); cpu_n += miss.size(); cpu_time += secs() - t0;
    }
    // Between passes, up to `moves` of the experts that the CPU had to compute take the places of the least used guests. Use counts half as much every 16
    // passes. In a replay of recorded choices, 8 moves a pass found 55% in VRAM; moving every one found 62%, for 13 times the copies. Empty places fill faster.
    static constexpr int MOVES = 16, FILL = 48; static constexpr float FADE = 0.9576f; int moves = 8, places_used = 0; std::vector<float> heat; std::vector<uint64_t> seen; std::vector<int> missed; uint8_t *move_port = nullptr, **move_ptr = nullptr; sycl::event moved;
    void move_in() {
        using namespace ds4; moved.wait(); const uint64_t last = clock_++; int k = 0; auto put_in = [&](int g, int id, const uint8_t* from) { Guest& v = guests[g]; if (v.id >= 0) { guest_of[v.id] = -1; move_ptr[2 * k] = nullptr; q.memcpy(table + v.id, move_ptr + 2 * k, 8); } to_vram(L[id / EXPERTS], id % EXPERTS, v.at, from, BLOB); move_ptr[2 * k + 1] = v.at; moved = q.memcpy(table + id, move_ptr + 2 * k + 1, 8); v.id = id; guest_of[id] = g; k++; fetched++; };
        if (places_used < int(guests.size())) {  // the most used that are ready in pinned RAM
            std::vector<int> want_; for (int id = 0; id < int(heat.size()); id++) if (L[id / EXPERTS].hot[id % EXPERTS] == 0 && guest_of[id] < 0 && state[id] == HERE) want_.push_back(id); const int m = std::min({FILL, int(want_.size()), int(guests.size()) - places_used}); std::partial_sort(want_.begin(), want_.begin() + m, want_.end(), [&](int a, int b) { return heat[a] > heat[b]; }); for (int i = 0; i < m; i++) put_in(places_used++, want_[i], L[want_[i] / EXPERTS].home[want_[i] % EXPERTS]);
        } else if (moves && !missed.empty()) {
            std::vector<int> old; for (int g = 0; g < int(guests.size()); g++) if (seen[guests[g].id] != last) old.push_back(g); std::sort(missed.begin(), missed.end(), [&](int a, int b) { return heat[a] > heat[b]; }); const int m = std::min({moves, int(missed.size()), int(old.size())}); std::partial_sort(old.begin(), old.begin() + m, old.end(), [&](int a, int b) { return heat[guests[a].id] < heat[guests[b].id]; }); std::vector<int> take; while (int(take.size()) < m && heat[missed[take.size()]] > 1.1f * heat[guests[old[take.size()]].id]) take.push_back(missed[take.size()]);
            std::vector<const uint8_t*> from(take.size()); parallel_for(int(take.size()), [&](int i) { const int il = take[i] / EXPERTS, e = take[i] % EXPERTS; if (!staged_in(L[il], e)) from[i] = L[il].home[e]; else { lift(il, e, move_port + size_t(i) * BLOB); from[i] = move_port + size_t(i) * BLOB; } }, 4); for (int i = 0; i < int(take.size()); i++) put_in(old[i], take[i], from[i]); }
        missed.clear(); for (float& h : heat) h *= FADE;
    }
    template <class Fn> Pieces record(Fn&& f) {
        const double a = secs(); q.wait_and_throw(); Pieces out; std::unique_ptr<ex::command_graph<ex::graph_state::modifiable>> g; auto begin = [&] { g = std::make_unique<ex::command_graph<ex::graph_state::modifiable>>(q.get_context(), q.get_device()); g->begin_recording(q); }; auto end = [&](int layer, int ids, bool gate) { g->end_recording(q); out.push_back({std::make_unique<Graph>(g->finalize()), layer, ids, gate}); g.reset(); };
        if (cold) cut = [&](int il, int n, bool gate) { if (!gate) choice(n); end(gate ? -1 : il, n * ds4::USED, gate); begin(); }; begin(); try { f(); } catch (...) { if (g) g->end_recording(q); cut = nullptr; throw; } end(-1, 0, false); cut = nullptr; record_s += secs() - a; return out;
    }
    Age age[W + 1]; int renewed = 0;  // see recordings.hpp. The usual way, with the CPU's share, makes no recordings
    template <class Fn> void attended(Fn&& f) { if (cold) cut = [&](int il, int n, bool gate) { if (!gate) choice(n); else { q.wait_and_throw(); serve(il, n * ds4::USED); if (pool) lap("experts on the CPU"); } }; Awake up(pool.get()); f(); cut = nullptr; }  // the same without a recording
    void play(const Pieces& p) {  // the CPU waits only for the router's choice; the piece after it runs meanwhile
        Awake up(pool.get()); sycl::event chosen; int il = -1, n = 0; for (auto& x : p) { auto e = q.ext_oneapi_graph(*x.graph); if (x.layer >= 0) { chosen = e; il = x.layer; n = x.ids; } if (x.gate) { chosen.wait(); serve(il, n); } }
    }
    // n tokens, filled up to a size we have a recording for. The extra rows are overwritten by the next pass.
    void pass(const int* t, int n) {
        if (pos + n > ctx) throw std::runtime_error("the context is full"); const int T = n == 1 ? 1 : W, s = ++turn % SLOTS; if (!s) q.wait_and_throw(); if (pool && eager) { moved.wait(); } else { if (age[T].over()) { q.wait_and_throw(); graphs[T].clear(); renewed++; } if (graphs[T].empty()) { graphs[T] = record([&] { body(T); finish(T); }); age[T].fresh(); } age[T].ran(); }
        if (pool) move_in(); real = n; upload(t, n, T, host_x + size_t(s) * W * E, host_tok + s * W, host_win + s); if (pool && eager) launch(T); else play(graphs[T]); real = W; passes[T]++;
    }
    void bulk(const int* t, int n) {
        if (pos + n > ctx) throw std::runtime_error("the context is full"); const double a = secs();
        for (int i = 0; i < n;) { const int k = std::min(cap, n - i); q.wait_and_throw(); parallel_for(k, [&](int j) { embed(t[i + j], bulk_x + size_t(j) * E); }, 8); std::copy(t + i, t + i + k, bulk_tok); host_win->pos = pos; place_x(bulk_x, k); q.memcpy(TOK, bulk_tok, size_t(k) * 4); q.memcpy(WIN, host_win, sizeof(ds4::Win)); if (prof) { q.wait_and_throw(); lap_t = secs(); timing = true; }
            { struct Batch { bool& b; ~Batch() { b = false; } } batch{batching = true}; body(k); } q.wait_and_throw(); timing = false; pos += k; i += k; } bulk_n += n; bulk_s += secs() - a;
    }

public:
    Engine(sycl::queue qq, const std::string& path, const LoadOptions& o, int context, int, double, const KvPair& kv, bool, int batch) : bits(std::string(kv.name) == "int8" ? 8 : kv.name[2] - '0'), q(qq), cq(qq.get_context(), qq.get_device(), sycl::property::queue::in_order{}), file(path), vram(qq, o.reserve, o.limit), ctx((context + 127) / 128 * 128), rows4((ctx / 4 + 1023) / 1024 * 1024), rows128((ctx / 128 + 127) / 128 * 128), cap(std::clamp(batch / 32 * 32, W, MOST)), batched(batch >= 32) {
        if (file.signature() != C::signature) throw std::runtime_error(path + ": this module was built for a different file"); if (ctx > (1 << 20)) throw std::runtime_error("this model reads at most 1,048,576 tokens"); check_device(q.get_device());
        try { plan(); scratch(); } catch (FitError& x) { throw BudgetError(std::string(x.what()) + ". Use a smaller context or batch"); } place(o);
        try { fill(); counts = o.profile; leave_out(); using namespace ds4; host_x = pin<float>(size_t(SLOTS) * W * E); host_tok = pin<int>(SLOTS * W); host_win = pin<Win>(SLOTS); host_logits = pin<float>(size_t(W) * C::VOCAB); host_next = pin<int>(W); host_ids = pin<int>(W * USED); bulk_x = pin<float>(size_t(cap) * E); bulk_tok = pin<int>(cap); host_jobs = pin<int>(max_jobs(std::max(cap, 8))); host_list = pin<int>(max_jobs(std::max(cap, 8))); host_now = pin<uint8_t*>(EXPERTS); hire(); reset(); start_loading(); } catch (...) { release(); throw; }
    }
    ~Engine() { stop = true; if (loader.joinable()) loader.join(); if (const char* f = std::getenv("B4A_SAVE_PROFILE")) try { save_profile(f); fprintf(stderr, "%s\n", stats().c_str()); } catch (...) {} try { cq.wait(); q.wait(); } catch (...) {} release(); }
    void release() { for (void* p : pinned) sycl::free(p, q); pinned.clear(); }
    void reset() { q.wait_and_throw(); pos = last_next = proposed = 0; }  // rows are only read after they were written for this conversation
    int eval(const int* t, int n, float* logits) {
        int i = 0, k = 0; while (batched && n - i > 32) { k = std::min(cap, (n - i - 1) / 32 * 32); bulk(t + i, k); i += k; } for (; i < n; i += k) { k = std::min<int>(W, n - i); pass(t + i, k); pos += k; }
        if (logits) q.memcpy(host_logits, LOGIT + size_t(k - 1) * C::VOCAB, size_t(C::VOCAB) * 4); q.memcpy(host_next, NEXT + k - 1, 4).wait_and_throw(); if (logits) std::memcpy(logits, host_logits, size_t(C::VOCAB) * 4); return last_next = *host_next;
    }
    void read(const int* t, int n) { if (n < 32 || n % 32) throw std::logic_error("read: bad batch"); bulk(t, n); }
    void feed(const int*, int, const float*, const int*, int) { throw std::runtime_error("this model takes text only"); }
    // It has no drafter here. Guesses come from outside: see echo.hpp. hint() returns how many of them the next draft() or propose() will check.
    int hints[W], hint_n = 0;
    int hint(const int* g, int n) { hint_n = 0; if (!g) return W - 1; hint_n = std::max(0, std::min({n, W - 1, ctx - pos - W - 1})); std::copy(g, g + hint_n, hints); return hint_n; }
    int draft(int token, int, int* out) {
        const int size = std::exchange(hint_n, 0); if (!size) { out[0] = eval(&token, 1, nullptr); return 1; } int t[W]; t[0] = token; std::copy(hints, hints + size, t + 1); pass(t, size + 1); q.memcpy(host_next, NEXT, size_t(size + 1) * 4).wait_and_throw(); int n = 0; while (n < size && host_next[n] == t[n + 1]) n++; pos += n + 1; std::copy(host_next, host_next + n + 1, out); last_next = out[n]; return n + 1;
    }
    int propose(int token, int, int* t, const float** logits) { const int size = std::exchange(hint_n, 0); t[0] = token; std::copy(hints, hints + size, t + 1); pass(t, size + 1); q.memcpy(host_logits, LOGIT, size_t(size + 1) * C::VOCAB * 4).wait_and_throw(); proposed = size + 1; *logits = host_logits; return size; }
    void accept(int n) { if (n < 1 || n > proposed) throw std::logic_error("nothing to accept"); pos += n; proposed = 0; }

    // ---- Checkpoints: the rows of the last 127 tokens and what the next compressed rows need of earlier tokens. Compressed rows are never overwritten before
    // the conversation goes back, so only a whole checkpoint has them.
    struct MarkTop { int pos, last; bool whole; uint8_t four; };  // four: 0 with int8, 1 with tq4, else the bits
    struct Mark : MarkTop { std::unique_ptr<uint8_t[]> data; size_t size = 0; };
    template <class Fn> void rows(const Layer& l, int p, bool whole, Fn&& f) const {  // f(address, bytes) for all that a checkpoint at p holds
        using namespace ds4; auto ring = [&](auto* a, int size, int width, int keep) { for (int i = std::max(0, p - keep); i < p;) { const int r = i & (size - 1), k = std::min(p - i, size - r); f(a + size_t(r) * width, size_t(k) * width * sizeof(*a)); i += k; } };
        ring(l.c.k, RING, HD, LATEST - 1); ring(l.c.s, RING, 4, LATEST - 1); if (l.ratio == 4) { ring(l.past, past_rows<4>(), 4 * HD, 8); ring(l.xpast, past_rows<4>(), 4 * ID, 8); } else if (l.ratio) ring(l.past, past_rows<128>(), 2 * HD, 128);
        if (whole && l.ratio) { const size_t n = size_t(p / l.ratio); if (n) { f(l.c.k + size_t(RING) * HD, n * far_row(HD)); f(l.c.s + RING * 4, n * 16); if (l.ratio == 4) { f(l.c.i, n * far_row(ID)); f(l.c.is, n * 4); } } }
    }
    size_t mark_bytes(bool whole) const { return mark_bytes(whole, pos); }
    size_t mark_bytes(bool whole, int p) const { size_t n = 0; for (auto& l : L) rows(l, p, whole, [&](const void*, size_t b) { n += b; }); return n; }
    void move(uint8_t* at, bool out, int p, bool whole) { for (auto& l : L) rows(l, p, whole, [&](void* g, size_t n) { if (out) q.memcpy(at, g, n); else q.memcpy(g, at, n); at += n; }); q.wait_and_throw(); }
    Mark* mark(bool whole) { q.wait_and_throw(); auto k = std::make_unique<Mark>(Mark{{pos, last_next, whole, uint8_t(bits == 8 ? 0 : bits == 4 ? 1 : bits)}, std::make_unique_for_overwrite<uint8_t[]>(mark_bytes(whole)), mark_bytes(whole)}); move(k->data.get(), true, pos, whole); return k.release(); }
    Mark* unpack(const void* h, size_t hn, size_t size) {
        auto k = std::make_unique<Mark>(); if (hn != sizeof(MarkTop)) throw std::runtime_error("a checkpoint of another version"); std::memcpy(static_cast<MarkTop*>(k.get()), h, hn); if (k->pos < 0 || k->pos >= ctx || k->last < 0 || k->last >= C::VOCAB || k->four != uint8_t(bits == 8 ? 0 : bits == 4 ? 1 : bits) || size != mark_bytes(k->whole, k->pos)) throw std::runtime_error("a damaged checkpoint"); k->data = std::make_unique_for_overwrite<uint8_t[]>(size); k->size = size; return k.release(); }
    void rewind(Mark& k) { if (!k.whole && k.pos > pos) throw std::logic_error("cannot go forward to a checkpoint"); q.wait_and_throw(); move(k.data.get(), false, k.pos, k.whole); pos = k.pos; last_next = k.last; proposed = 0; }
    int session(const std::string& path, bool save) {
        std::unique_ptr<FILE, int (*)(FILE*)> f(fopen(path.c_str(), save ? "wb" : "rb"), [](FILE* p) { return p ? fclose(p) : 0; }); if (!f) throw std::runtime_error("cannot open " + path); char magic[32] = {}; snprintf(magic, sizeof magic, "%s %s", bits == 8 ? "B4ADS41" : bits == 4 ? "B4ADS4T" : bits == 3 ? "B4ADS4T3" : "B4ADS4T2", C::signature); uint64_t size = 0; auto need = [&](bool ok) { if (!ok) throw std::runtime_error(path + (save ? ": could not write" : ": not a session of this model, or damaged")); };
        if (save) { std::unique_ptr<Mark> k(mark(true)); size = k->size; need(fwrite(magic, 32, 1, f.get()) == 1 && fwrite(static_cast<MarkTop*>(k.get()), sizeof(MarkTop), 1, f.get()) == 1 && fwrite(&size, 8, 1, f.get()) == 1 && fwrite(k->data.get(), 1, size, f.get()) == size); }
        else { char m[32]; MarkTop h{}; need(fread(m, 32, 1, f.get()) == 1 && !std::memcmp(m, magic, 32) && fread(&h, sizeof h, 1, f.get()) == 1 && fread(&size, 8, 1, f.get()) == 1 && h.whole); std::unique_ptr<Mark> k(unpack(&h, sizeof h, size)); need(fread(k->data.get(), 1, size, f.get()) == size); rewind(*k); } return last_next;
    }

    void seek(int cached, int position) { if (cached < pos || cached >= ctx || position != cached) throw std::runtime_error("cannot move there"); q.wait_and_throw(); for (auto& l : L) { q.memset(l.c.s, 0, size_t(ds4::RING) * 16); if (l.ratio) q.memset(l.c.s + ds4::RING * 4, 0, size_t(l.ratio == 4 ? rows4 : rows128) * 16); if (l.ratio == 4) { q.memset(l.c.is, 0, size_t(rows4) * 4); q.memset(l.past, 0, size_t(ds4::past_rows<4>()) * 16 * ds4::HD); q.memset(l.xpast, 0, size_t(ds4::past_rows<4>()) * 16 * ds4::ID); } else if (l.ratio) q.memset(l.past, 0, size_t(ds4::past_rows<128>()) * 8 * ds4::HD); } q.wait_and_throw(); pos = cached; }  // for speed tests: the skipped positions are empty
    // B4A_TRACE names a file: gets the four streams after every layer.
    void trace(int token) {
        static FILE* f = std::getenv("B4A_TRACE") ? fopen(std::getenv("B4A_TRACE"), "wb") : nullptr; upload(&token, 1, 1, host_x, host_tok, host_win); std::vector<float> a(ds4::FLAT); timing = loud = prof;
        attended([&] { body(1, [&](int v) { q.memcpy(a.data(), S, a.size() * 4).wait_and_throw(); if (f) fwrite(a.data(), 4, a.size(), f); else for (int k = 0; k < 4; k++) { double s = 0; for (int i = 0; i < E; i++) s += a[size_t(k) * E + i]; const float* x = &a[size_t(k) * E]; printf("stream %d of layer %d: %.4f %.4f %.4f %.4f sum %.5f\n", k, v, x[0], x[1], x[2], x[E - 1], s); } }); finish(1); }); if (f) fflush(f); timing = loud = false; int nx; q.memcpy(&nx, NEXT, 4).wait_and_throw(); printf("next %d\n", nx); fflush(stdout); pos++;
    }
    void save_profile(const std::string& path) { std::vector<uint32_t> c(size_t(BLOCKS) * ds4::EXPERTS); q.memcpy(c.data(), USES, c.size() * 4).wait_and_throw(); FILE* f = fopen(path.c_str(), "wb"); const uint32_t magic = 0x50453451u; bool ok = f && fwrite(&magic, 4, 1, f) == 1 && fwrite(c.data(), 4, c.size(), f) == c.size(); if (f) ok = fclose(f) == 0 && ok; if (!ok) throw std::runtime_error("could not write " + path); }
    uint64_t cpu_done() const { return cpu_n; }  // expert runs that the CPU computed
    struct Status { int pos, ctx, resident, experts, experts_ram, lodging; double planned, runtime, dense, hot, free, uses = 0, uses_ram = 0, copied = 0; };
    std::pair<double, double> use() { std::vector<uint32_t> c(size_t(BLOCKS) * ds4::EXPERTS); q.memcpy(c.data(), USES, c.size() * 4).wait_and_throw(); double all = 0, ram = 0; for (int l = 0; l < BLOCKS; l++) for (int e = 0; e < ds4::EXPERTS; e++) { const double u = c[size_t(l) * ds4::EXPERTS + e]; all += u; if (!L[l].ptr[e]) ram += u; } return {all, ram}; }
    Status status() { auto [a, r] = use(); return {pos, ctx, ctx, hot + cold, cold, 0, gib(vram.planned()), gib(runtime_bytes), gib(dense_bytes), gib((hot + guests.size()) * ds4::BLOB), gib(free_vram(q)), a, r, double(copied_n)}; }
    bool tune(int split, int m) { if (split <= -100) { leave_out(-100 - split); return true; } if (!pool) return false; share_sent = std::clamp(split, 0, 100); moves = std::clamp(m, 0, MOVES); fuse = fused_wanted(); return true; }  // see tune.hpp
    std::string stats() {
        std::ostringstream s; s.precision(2); s << std::fixed << "context " << ctx << " (all in VRAM, KV " << (bits < 8 ? "tq" : "int") << bits << ") | VRAM " << gib(vram.planned()) << " GiB (runtime " << gib(runtime_bytes) << ", dense " << gib(dense_bytes) << ", experts " << gib((hot + guests.size()) * ds4::BLOB) << "), free " << gib(free_vram(q)) << " GiB" << vram.moved() << " | experts: " << hot << " stay in VRAM, " << guests.size() << " places for guests, " << cold << " in RAM (" << gib(uint64_t(cold) * ds4::BLOB) << " GiB, " << gib(uint64_t(cold - away) * ds4::BLOB) << " pinned, " << gib(uint64_t(in_file) * ds4::BLOB) << " as pages of the file)"; if (loaded < to_load) s << ", " << to_load - loaded << " still to be read from the disk"; if (early) s << ", " << early << " chosen before they were loaded"; if (asked && pool) { s << ", " << 100 - 100.0 * double(cpu_n) / double(asked) << "% of choices found in VRAM, " << (cpu_n ? cpu_time * 1000 / double(cpu_n) : 0) << " ms on the CPU for each other, " << fetched << " moved, " << sent_n << " sent for the GPU to compute"; if (timed) s << " | a pass: launching " << t_launch * 1000 / timed << " ms, waiting for the GPU " << t_wait * 1000 / timed << " ms, the CPU's experts " << cpu_time * 1000 / timed << " ms (gate and up " << cpu_run.spent[0] * 1000 / timed << ", down " << cpu_run.spent[2] * 1000 / timed << ")"; if (arrivals.looks && std::getenv("B4A_STATS")) s << " (activations came after the choice " << arrivals.late << " of " << arrivals.looks << " times)"; } else if (asked) s << ", " << 100 - 100.0 * double(fetched) / double(asked) << "% of choices found in VRAM, " << (fetched ? fetch_s * 1000 / double(fetched) : 0) << " ms for each other"; s << " | recording " << record_s << " s, " << renewed << " made anew";
        if (bulk_n) { s << " | " << bulk_n << " prompt tokens in batches of " << cap << " at " << double(bulk_n) / bulk_s << " tok/s"; for (auto& [k, t] : laps) s << "\n    " << k << ": " << t * 1e6 / double(bulk_n) << " us per token"; }
        if (marked) { s << "\n  on the GPU's clock, ms a pass: all " << gpu_all / marked; for (auto& [k, t] : gpu_ms) s << ", " << k << " " << t / marked; }
        if (prof) for (int T : {1, W}) if (passes[T]) s << parts(T); return s.str();
    }
    // With B4A_PROF set: a pass of T tokens, kernel by kernel, with a wait after each. Spoils the conversation.
    std::string parts(int T) {
        std::ostringstream s; s.precision(2); s << std::fixed << "\n  pass of " << T << ":"; auto old = laps; q.wait_and_throw(); for (int i = 0; i < 3; i++) { if (i < 2) laps.clear(); lap_t = secs(); timing = true; attended([&] { whole(T); }); timing = false; }
        double all = 0; for (auto& [k, t] : laps) { s << " " << k << " " << t * 500 << ","; all += t * 500; } const double a = secs(); for (int i = 0; i < 5; i++) if (pool && eager) launch(T); else play(graphs[T]); q.wait_and_throw(); s << " together " << all << (pool && eager ? " ms, without waiting " : " ms, recorded ") << (secs() - a) * 200 << " ms"; laps = old; return s.str(); }
};
} // namespace b4a
