// Runs Mistral 5 Nano ("NemoChonk"): 40 layers on three residual streams, 32 of them recurrent, 8 with sparse attention, 28 with 512 experts each.
// The experts take 48 GiB, so most of them stay in system RAM. Passes of 1 or 4 tokens are recorded once and replayed; the CPU then computes the chosen
// experts that are not in VRAM, where they lie, and the most used of them move to VRAM between passes. Prompts go in batches: there every expert that is needed is copied to VRAM once per layer.
// The model's own MTP layer (blk.40) guesses up to 3 tokens. It works on pairs: a token, and the model's output for the one before it.
#pragma once
#include "cancel.hpp"
#include "kernels_inkling.hpp"
#include "kernels_nemo.hpp"
#include "loader.hpp"
#include "module_lists.hpp"
#include "prune.hpp"
#include <functional>
#include <sstream>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include "cpu_experts.hpp"  // last: it brings in the Windows headers

namespace b4a {
namespace ex = sycl::ext::oneapi::experimental;
struct KvPair { const char* name; };
inline const KvPair& find_kv(const std::string& n) { static const KvPair k[] = {{"int8"}, {"tq4"}}; for (auto& x : k) if (n == x.name) return x; throw std::runtime_error("this model's cache is int8 or tq4, not " + n); }

template <class C> class Engine {
    static constexpr int E = nemo::E, LAYERS = 40, BLOCKS = LAYERS + 1, W = 4, MOST = 4096, SLICE = 64, LOT = 256, HALF = 32;  // LOT: jobs at a time. HALF: experts in each half of the staging area
    struct Mat { const uint8_t* w = nullptr; uint32_t type = 0; int N = 0, K = 0; };
    struct Layer { bool gdp = false, moe = false, ffn = false; Mat q, k, v, gate, out, alpha, beta, iq, ik, proj, up, down, lat_down, lat_up; const half* router = nullptr;
        const float *norm = nullptr, *ffn_norm = nullptr, *pre_norm = nullptr, *routed_norm = nullptr, *conv = nullptr, *dt = nullptr, *a = nullptr, *close = nullptr, *iq_w = nullptr, *iq_b = nullptr, *ik_w = nullptr, *ik_b = nullptr, *bias = nullptr;
        std::array<float, 3> read{}, ffn_read{}, moe_read{}; nemo::Blend write{}, ffn_write{}; nemo::Cache c{}; float *past = nullptr, *states = nullptr; std::vector<uint8_t*> ptr, home; std::vector<uint8_t> hot; };  // ptr: where the GPU reads an expert. home: where one waits that the GPU cannot reach
    bool tq = false; sycl::queue q, cq; Gguf file; std::unique_ptr<Gguf> rest; VramArenas vram; int ctx, rows, cap; bool batched, mtp; std::vector<Layer> L; Mat head, joint; const float *out_norm = nullptr, *enorm = nullptr, *hnorm = nullptr, *mtp_norm = nullptr; std::array<float, 3> head_read{};
    std::vector<uint8_t> emb_store; uint32_t emb_type = 0; size_t emb_row = 0; uint64_t dense_bytes = 0, runtime_bytes = 0; int hot = 0, cold = 0, away = 0; std::vector<void*> pinned; std::vector<std::unique_ptr<uint8_t[]>> plain; std::map<uint32_t, const void*> tabs; uint8_t** table = nullptr; uint32_t* USES = nullptr;

    // ---- Loading. Everything is planned first; then the blocks are allocated and filled one after the other.
    struct Want { Slot slot; std::function<void(uint8_t*)> set; std::function<void()> load; };
    std::vector<Want> wants; std::vector<uint8_t> raw; uint8_t *stage = nullptr, *port = nullptr; size_t stage_size = size_t(64) * nemo::BLOB;
    template <class T> T* pin(size_t n) { auto* p = sycl::aligned_alloc_host<T>(4096, n, q); if (!p) throw BudgetError("could not pin " + fmt_gib(n * sizeof(T)) + " of system RAM"); pinned.push_back(p); return p; }
    const Gguf& of(const std::string& n) const { return rest && rest->has(n) ? *rest : file; }  // the model comes in two files
    void want(uint64_t bytes, const std::string& what, uint64_t& sum, std::function<void(uint8_t*)> set, std::function<void()> load = nullptr) { wants.push_back({vram.plan(bytes, what), std::move(set), std::move(load)}); sum += bytes; }
    template <class T> void runtime(T*& p, size_t n) { want(n * sizeof(T), "working memory", runtime_bytes, [&p](uint8_t* a) { p = reinterpret_cast<T*>(a); }); }
    void read_file(const Gguf& g, uint64_t at, uint64_t n) { if (raw.size() < n) raw.resize(n); constexpr uint64_t S = 8 * MiB; parallel_for(int((n + S - 1) / S), [&](int i) { g.read(at + i * S, raw.data() + i * S, std::min(S, n - i * S)); }, 8); }
    std::vector<float> floats(const std::string& n) {
        const Gguf& g = of(n); const Tensor& t = g.at(n); const size_t K = t.dims[0], N = t.dims.size() > 1 ? t.dims[1] : 1, rb = t.bytes / N; read_file(g, t.offset, t.bytes); std::vector<float> v(K * N); parallel_for(int(N), [&](int r) { any_row(t.type, raw.data() + r * rb, int(K), &v[r * K]); }, 8); return v; }
    std::array<float, 3> three(const std::string& n) { auto v = floats(n); if (v.size() != 3) throw std::runtime_error(n + ": unexpected shape"); return {v[0], v[1], v[2]}; }
    nemo::Blend blend(const std::string& b) { nemo::Blend o{}; auto m = floats(b + "_mix.weight"); auto w = three(b + "_write.weight"); if (m.size() != 9) throw std::runtime_error(b + ": unexpected shape"); for (int i = 0; i < 3; i++) { o.write[i] = w[i]; for (int j = 0; j < 3; j++) o.mix[i][j] = m[i * 3 + j]; } return o; }
    void send(void* to, const void* from, size_t n) { q.memcpy(to, from, n).wait(); }
    void floats(const float*& p, const std::string& n, size_t count, bool turn = false) {  // turn: [channel][tap] becomes [tap][channel]
        want(count * 4, n, dense_bytes, [&p](uint8_t* a) { p = reinterpret_cast<float*>(a); }, [this, &p, n, count, turn] { auto v = floats(n); if (v.size() != count) throw std::runtime_error(n + ": unexpected shape");
            if (turn) { std::vector<float> o(count); const size_t ch = count / 4; for (size_t c = 0; c < ch; c++) for (int i = 0; i < 4; i++) o[i * ch + c] = v[c * 4 + i]; v.swap(o); } send(const_cast<float*>(p), v.data(), count * 4); }); }
    void halves(const half*& p, const std::string& s, int N, int K) {
        const size_t n = ink::half_size(N, K); want(n * 2, s, dense_bytes, [&p](uint8_t* a) { p = reinterpret_cast<half*>(a); }, [this, &p, s, N, K, n] { std::vector<half> o(n); auto v = floats(s); if (v.size() != size_t(N) * K) throw std::runtime_error(s + ": unexpected shape"); for (int r = 0; r < N; r++) ink::half_pack(&v[size_t(r) * K], r, K, o.data()); send(const_cast<half*>(p), o.data(), n * 2); }); }
    void matrix(Mat& m, const std::string& n, int N, int K) {
        const Tensor& t = of(n).at(n); if (t.dims.size() < 2 || int(t.dims[0]) != K || int(t.dims[1]) != N) throw std::runtime_error(n + ": unexpected shape"); m.type = t.type; m.N = N; m.K = K; size_t bytes = 0;
        if (!pick(typename C::Mixed{}, [&](auto f) { return uint32_t(MTr<decltype(f)::F>::type) == t.type; }, [&](auto f) { bytes = m_bytes<decltype(f)::F>(N, K); })) throw std::runtime_error(n + ": no kernel for its format"); stage_size = std::max(stage_size, bytes);
        want(bytes, n, dense_bytes, [&m](uint8_t* a) { m.w = a; }, [this, &m, n, bytes] { const Gguf& g = of(n); const Tensor& t = g.at(n); const size_t rb = t.bytes / t.dims[1]; read_file(g, t.offset, t.bytes); std::memset(stage, 0, bytes); const int U = m.K / 256;
            with_mfmt(m.type, [&]<MFmt F> { parallel_for((m.N + 63) / 64, [&](int k) { for (int r = k * 64; r < std::min(m.N, k * 64 + 64); r++) for (int u = 0; u < U; u++) m_pack<F>(raw.data() + r * rb + u * (rb / U), stage + (size_t(r / 16) * U + u) * m_unit<F>(), r % 16); }, 8); }); send(const_cast<uint8_t*>(m.w), stage, bytes); }); }
    void plan() {
        using namespace nemo; L.resize(BLOCKS); auto ask = [&](const char* k, int64_t v) { if (file.arch_int(k, -1) != v) throw std::runtime_error(file.path + ": " + k + " is not " + std::to_string(v)); };
        ask("block_count", BLOCKS); ask("embedding_length", E); ask("expert_count", EXPERTS); ask("expert_used_count", USED); ask("moe_latent_size", LAT); ask("ssm.group_count", H); ask("ssm.state_size", D); ask("ssm.inner_size", INNER); ask("attention.indexer.top_k", TOP); ask("hyper_connection.count", STREAMS);
        for (int i = 0; i < BLOCKS; i++) { Layer& l = L[i]; const std::string b = "blk." + std::to_string(i) + "."; auto has = [&](const char* n) { return of(b + n).has(b + n); }; l.gdp = has("ssm_a.weight"); l.moe = has("ffn_up_exps.weight"); l.ffn = has("ffn_norm.weight"); const bool trunk = i < LAYERS;
            floats(l.norm, b + "attn_norm.weight", E); if (trunk) { l.read = three(b + "hc_attn_read.weight"); l.write = blend(b + "hc_attn"); }
            if (l.gdp) { matrix(l.q, b + "attn_q.weight", QD, E); matrix(l.k, b + "attn_k.weight", KD, E); matrix(l.v, b + "attn_v.weight", VD, E); matrix(l.gate, b + "attn_gate.weight", INNER, E); matrix(l.out, b + "attn_output.weight", E, INNER); matrix(l.alpha, b + "ssm_alpha.weight", H, E); matrix(l.beta, b + "ssm_beta.weight", H * UPDATES, E);
                floats(l.conv, b + "ssm_conv1d.weight", size_t(4) * CH, true); floats(l.dt, b + "ssm_dt.bias", H); floats(l.a, b + "ssm_a.weight", H); floats(l.close, b + "ssm_norm.weight", INNER); runtime(l.past, size_t(PAST) * CH); runtime(l.states, size_t(W) * STATE); }
            else { matrix(l.q, b + "attn_q.weight", QH * HD, E); matrix(l.k, b + "attn_k.weight", HD, E); matrix(l.v, b + "attn_v.weight", HD, E); matrix(l.out, b + "attn_output.weight", E, QH * HD); matrix(l.iq, b + "indexer.attn_q_b.weight", IH * ID, E); matrix(l.ik, b + "indexer.attn_k.weight", ID, E); matrix(l.proj, b + "indexer.proj.weight", IH, E);
                floats(l.iq_w, b + "indexer.q_norm.weight", E); floats(l.iq_b, b + "indexer.q_norm.bias", E); floats(l.ik_w, b + "indexer.k_norm.weight", ID); floats(l.ik_b, b + "indexer.k_norm.bias", ID);
                const size_t n = rows, part = tq ? 2 : 1; runtime(l.c.k, n * HD / part); runtime(l.c.v, n * HD / part); runtime(l.c.i, n * ID / part); runtime(l.c.ks, n); runtime(l.c.vs, n); runtime(l.c.is, n); }
            if (!l.ffn) continue; floats(l.ffn_norm, b + "ffn_norm.weight", E); if (trunk) { l.ffn_read = three(b + "hc_ffn_read.weight"); l.ffn_write = blend(b + "hc_ffn"); }
            if (!l.moe) { matrix(l.up, b + "ffn_up.weight", WIDE, E); matrix(l.down, b + "ffn_down.weight", E, WIDE); continue; }
            if (trunk) l.moe_read = three(b + "hc_moe_read.weight"); floats(l.pre_norm, b + "ffn_pre_exp_norm.weight", E); floats(l.routed_norm, b + "ffn_routed_norm.weight", LAT); floats(l.bias, b + "exp_probs_b.bias", EXPERTS); halves(l.router, b + "ffn_gate_inp.weight", EXPERTS, E);
            matrix(l.lat_down, b + "ffn_latent_down.weight", LAT, E); matrix(l.lat_up, b + "ffn_latent_up.weight", E, LAT); matrix(l.up, b + "ffn_up_shexp.weight", FF, E); matrix(l.down, b + "ffn_down_shexp.weight", E, FF);
            for (const char* n : {"ffn_up_exps.weight", "ffn_down_exps.weight"}) { const Tensor& t = of(b + n).at(b + n); if (t.type != 39 || t.bytes != size_t(EXPERTS) * FF * LAT / 32 * 17) throw std::runtime_error(b + n + ": should be MXFP4"); } l.ptr.resize(EXPERTS); l.home.assign(EXPERTS, nullptr); l.hot.assign(EXPERTS, 0); }
        matrix(head, "output.weight", C::VOCAB, E); floats(out_norm, "output_norm.weight", E); head_read = three("hc_head_read.weight"); const std::string b = "blk.40.nextn."; matrix(joint, b + "eh_proj.weight", E, 2 * E); floats(enorm, b + "enorm.weight", E); floats(hnorm, b + "hnorm.weight", E); floats(mtp_norm, b + "shared_head_norm.weight", E);
        want(size_t(BLOCKS) * EXPERTS * 8, "the expert table", dense_bytes, [this](uint8_t* a) { table = reinterpret_cast<uint8_t**>(a); }); runtime(USES, size_t(BLOCKS) * EXPERTS);
    }
    static constexpr int WIDE = 12288;

    // ---- Working memory, for up to `cap` tokens at a time. A layer's first half (recurrence or attention) and its second (experts) use the same block in turn.
    float *S[3], *HB, *XF, *U, *XM, *QF, *KF, *VF, *GT, *AL, *BE, *KP, *MX, *OS, *IK, *IQ, *PW, *QS, *XS, *SC, *WE, *AO, *LG, *SH, *LZ, *Y1, *Y2, *XD, *FU, *RT, *SX, *XE, *HN, *LOGIT, *TMP; int *IDS, *CH_, *NEXT, *GUESS, *LIST; uint8_t *BLOCK, *STG; uint8_t** NOW;
    half* PH; int8_t *QI, *XI, *XJ; ActM AX, PA, JA, CA, TA, NA, ZA, ZB, SA, FA, DA; nemo::Jobs J; nemo::Win *WIN, *MWIN;
    struct Shared { std::function<void(uint8_t*)> set; size_t at; }; std::vector<Shared> shared; size_t shared_at = 0, shared_size = 0;
    template <class T> void share(T*& p, size_t n) { shared.push_back({[&p](uint8_t* a) { p = reinterpret_cast<T*>(a); }, shared_at}); shared_at += (n * sizeof(T) + 63) & ~size_t(63); shared_size = std::max(shared_size, shared_at); }
    void act(ActM& a, size_t n, int K, bool sums, bool sharing) { auto get = [&]<class T>(T*& p, size_t c) { if (sharing) share(p, c); else runtime(p, c); }; get(a.q, n * K); get(a.d, n * K / 16 / 8); if (sums) get(a.s, n * K / 16); else a.s = nullptr; }
    void scratch() {
        using namespace nemo; const size_t n = size_t(std::max(cap, 8)), x = n * E, j = size_t(max_jobs(int(n))), slice = std::min<size_t>(n, SLICE); for (auto& s : S) runtime(s, x); runtime(HB, x + E); runtime(XF, x); runtime(U, x); act(AX, n, E, true, false); act(PA, n, E, true, false); runtime(PH, x); act(JA, n, 2 * E, true, false);
        runtime(XE, E); runtime(HN, E); runtime(LOGIT, size_t(W) * C::VOCAB + 16); runtime(TMP, 2 * (C::VOCAB / 1024 + 2)); runtime(NEXT, W); runtime(GUESS, 1); runtime(WIN, 1); runtime(MWIN, 1); runtime(NOW, EXPERTS); runtime(LIST, j);
        shared_at = 0; share(QF, n * QD); share(KF, n * KD); share(VF, n * VD); share(GT, n * INNER); share(AL, n * H); share(BE, n * H * UPDATES); share(KP, n * H); share(MX, n * CH); share(OS, n * INNER); act(CA, n, INNER, true, true);
        shared_at = 0; { float *&qf = QH_, *&kf = KH_, *&vf = VH_; share(qf, n * QH * HD); share(kf, n * HD); share(vf, n * HD); } share(IK, n * ID); share(IQ, n * IH * ID); share(PW, n * IH); act(NA, n, E, true, true); share(QI, slice * QH * HD); share(QS, slice * QH); share(XI, (slice + 1) / 2 * 2 * IH * ID); share(XS, (slice + 1) * IH); share(SC, slice * rows); share(CH_, slice * TOP); share(WE, slice * QH * TOP); share(AO, n * QH * HD); act(TA, n, QH * HD, true, true);
        shared_at = 0; share(LG, n * EXPERTS); share(SH, n * USED); share(IDS, n * USED); share(LZ, n * LAT); act(ZA, n, LAT, true, true); act(ZB, n, LAT, true, true); share(J.expert, j); share(J.token, j * 8); share(J.where, n * USED); share(J.rank, n * USED); share(XJ, j * 8 * LAT); share(XD, j * LAT / 16); share(Y1, size_t(LOT) * 8 * FF); act(SA, size_t(LOT) * 8, FF, false, true); share(Y2, j * 8 * LAT); share(FU, n * FF); act(FA, n, FF, true, true); share(RT, x); share(SX, x); share(XM, x); if (batched) share(STG, size_t(2 * HALF) * BLOB);
        shared_at = 0; { float*& w = WF; share(w, n * WIDE); } act(DA, n, WIDE, true, true);
        want(shared_size, "working memory", runtime_bytes, [this](uint8_t* a) { for (auto& s : shared) s.set(a + s.at); });
    }
    float *QH_, *KH_, *VH_, *WF;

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
    static constexpr size_t FILE_MAT = size_t(nemo::FF) * nemo::LAT / 32 * 17;
    static void read_mats(const Gguf& g, uint64_t base, int e, int n, uint8_t* to) { g.read(base + e * FILE_MAT, to, n * FILE_MAT); }
    // How much more Windows may promise by enlarging a page file it manages itself: at most to an eighth of the drive or three times the RAM, and 6 GiB of the drive stay free (other programs ask for memory, too).
    static uint64_t page_file_room() {
#ifdef _WIN32
#pragma comment(lib, "advapi32")
        const char* const where = "SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Memory Management"; char set[512] = {}, now[512] = {}; DWORD n = sizeof set - 2, k = sizeof now - 2;
        if (RegGetValueA(HKEY_LOCAL_MACHINE, where, "PagingFiles", RRF_RT_REG_MULTI_SZ, nullptr, set, &n) || RegGetValueA(HKEY_LOCAL_MACHINE, where, "ExistingPageFiles", RRF_RT_REG_MULTI_SZ, nullptr, now, &k) || set[0] != '?') return 0;
        const char* colon = strchr(now, ':'); if (!colon || colon == now) return 0; const std::string drive = std::string(1, colon[-1]) + ":\\"; ULARGE_INTEGER mine{}, all{}, left{}; if (!GetDiskFreeSpaceExA(drive.c_str(), &mine, &all, &left)) return 0;
        WIN32_FILE_ATTRIBUTE_DATA f{}; const uint64_t size = GetFileAttributesExA((drive + "pagefile.sys").c_str(), GetFileExInfoStandard, &f) ? (uint64_t(f.nFileSizeHigh) << 32 | f.nFileSizeLow) : 0;
        MEMORYSTATUSEX m{}; m.dwLength = sizeof m; GlobalMemoryStatusEx(&m); const uint64_t top = std::min<uint64_t>(all.QuadPart / 8, m.ullTotalPhys * 3), keep = 6 * GiB; return std::min(left.QuadPart > keep ? left.QuadPart - keep : 0, top > size ? top - size : 0);
#else
        return 0;
#endif
    }
    static uint64_t free_commit() {
#ifdef _WIN32
        MEMORYSTATUSEX m{}; m.dwLength = sizeof m; GlobalMemoryStatusEx(&m); return m.ullAvailPageFile;
#else
        return ~uint64_t(0) / 2;
#endif
    }
    struct Source { const Gguf* g[2]; uint64_t at[2]; }; Source source(int il) const { const std::string b = "blk." + std::to_string(il) + ".ffn_"; const std::string u = b + "up_exps.weight", d = b + "down_exps.weight"; return {{&of(u), &of(d)}, {of(u).at(u).offset, of(d).at(d).offset}}; }
    static void pack(const uint8_t* in, int side, uint8_t* blob) { using namespace nemo; fp4_pack(in, side ? LAT : FF, side ? FF : LAT, blob + side * MAT); }
    // Reads the experts e .. e + n - 1 of a layer, those that nobody has claimed yet.
    void load_some(int il, int e, int n) {
        std::vector<uint8_t> mine(n); int first = n, last = -1; { std::lock_guard g(gate); for (int k = 0; k < n; k++) if (uint8_t want = AWAY; L[il].home[e + k] && state[size_t(il) * nemo::EXPERTS + e + k].compare_exchange_strong(want, COMING)) { mine[k] = 1; first = std::min(first, k); last = k; } } if (last < 0) return;
        try { const Source f = source(il); const int m = last - first + 1; std::vector<uint8_t> in(m * FILE_MAT); for (int side = 0; side < 2; side++) { read_mats(*f.g[side], f.at[side], e + first, m, in.data()); parallel_for(m, [&](int k) { if (mine[first + k]) pack(in.data() + k * FILE_MAT, side, L[il].home[e + first + k]); }, m > 1 ? 4 : 1); } }
        catch (std::exception& x) { std::lock_guard g(gate); trouble = x.what(); news.notify_all(); throw; }
        { std::lock_guard g(gate); for (int k = 0; k < n; k++) if (mine[k]) { state[size_t(il) * nemo::EXPERTS + e + k] = HERE; loaded++; } } news.notify_all();
    }
    std::atomic<double> needed{0};
    // The least used experts, for which there is no committed memory left, are held as pages of the file that Windows must keep and packed from there each time.
    std::map<const Gguf*, const uint8_t*> maps; std::vector<std::atomic<uint8_t>> held; std::atomic<int> held_n{0}, unlocked{0};
    void hold(int il, int e) { if (free_ram() < 4 * GiB) return; const Source f = source(il); for (int side = 0; side < 2; side++) if (!maps.at(f.g[side])) return; for (int side = 0; side < 2; side++) if (!f.g[side]->hold(maps.at(f.g[side]), f.at[side] + e * FILE_MAT, FILE_MAT)) unlocked++; held[size_t(il) * nemo::EXPERTS + e] = 1; held_n++; }
    // Waits until these experts of a layer (in rising order) are in RAM. Neighbours in the file, and what lies in small gaps between them, are read in one go.
    void lift(int il, int e, uint8_t* to) {  // an expert that is not in pinned RAM, into it
        using namespace nemo; if (const uint8_t* h = L[il].home[e]) { std::memcpy(to, h, BLOB); return; }
        const Source f = source(il); if (held[size_t(il) * EXPERTS + e]) { for (int side = 0; side < 2; side++) pack(maps.at(f.g[side]) + f.at[side] + e * FILE_MAT, side, to); return; }
        thread_local std::vector<uint8_t> in; in.resize(FILE_MAT); needed = secs(); for (int side = 0; side < 2; side++) { read_mats(*f.g[side], f.at[side], e, 1, in.data()); pack(in.data(), side, to); } needed = secs();
    }
    bool batching = false;  // a batch of the prompt is at work: nothing of it waits on the GPU for the CPU, so it may be cut short
    void settle_in(int il, const std::vector<int>& all) {
        auto at = [&](int e) -> auto& { return state[size_t(il) * nemo::EXPERTS + e]; }; std::vector<int> miss; for (int e : all) if (at(e) != HERE) miss.push_back(e); if (miss.empty()) return; early += int(miss.size()); needed = secs();
        for (size_t a = 0; a < miss.size();) { if (batching) may_stop(); size_t b = a + 1; while (b < miss.size() && miss[b] - miss[b - 1] <= 4 && miss[b] - miss[a] < 64) b++; load_some(il, miss[a], miss[b - 1] - miss[a] + 1); needed = secs(); a = b; }
        std::unique_lock l(gate); for (int e : miss) { news.wait(l, [&] { return at(e) == HERE || !trouble.empty(); }); if (at(e) != HERE) throw std::runtime_error(trouble); }
    }
    void start_loading() {  // in the order of the file, in pieces: such a file is often on a slow disk, where many small reads at once would take several times as long
        loader = std::thread([this] { const double a = secs(); try { for (int il = 0; il < BLOCKS; il++) if (L[il].moe) for (int e = 0; e < nemo::EXPERTS && !stop; e += 16) { while (!stop && secs() - needed < 0.3) std::this_thread::sleep_for(std::chrono::milliseconds(30)); load_some(il, e, 16); for (int k = e; k < std::min(e + 16, int(nemo::EXPERTS)) && !stop; k++) if (L[il].hot[k] == 3 && !on_drive[size_t(il) * nemo::EXPERTS + k]) hold(il, k); }
            } catch (...) {} load_s = secs() - a; if (!stop) fprintf(stderr, "%s\n", trouble.empty() ? ("[loading] " + (drive_n ? "all but " + std::to_string(drive_n) + " of the" : std::string("all")) + " experts are in RAM, after " + std::to_string(int(load_s)) + " s; " + std::to_string(held_n) + " of them as pages of the file" + (unlocked ? ", which Windows may take back" : "")).c_str() : ("[loading] stopped: " + trouble).c_str()); });
    }
    // The experts in ids are about to run: brings those that are not in VRAM. No kernel that uses experts may still be running.
    bool direct = [] { const char* s = std::getenv("B4A_DIRECT"); return !s || *s != '0'; }(); bool staged_in(const Layer& l, int e) const { return l.hot[e] == 3 || (l.hot[e] == 2 && !direct); }  // see loader.hpp: ordinary RAM needs no pinned copy
    void invite(int il, const int* ids, int n) {
        if (static FILE* log = std::getenv("B4A_IDS") ? fopen(std::getenv("B4A_IDS"), "w") : nullptr; log) { fprintf(log, "%d", il); for (int i = 0; i < n; i++) fprintf(log, " %d", ids[i]); fputc('\n', log); fflush(log); }
        using namespace nemo; Layer& l = L[il]; int bring[USED * W], to[USED * W], k = 0; clock_++; asked += n; const double a = secs();
        for (int i = 0; i < n; i++) { const int e = ids[i], id = il * EXPERTS + e; if (e < 0 || e >= EXPERTS || l.ptr[e]) continue; if (guest_of[id] >= 0) { guests[guest_of[id]].used = clock_; continue; }
            int g = 0; for (int j = 1; j < int(guests.size()); j++) if (guests[j].used < guests[g].used) g = j; Guest& v = guests[g]; if (v.used == clock_) throw std::logic_error("too few places for guests"); if (v.id >= 0) guest_of[v.id] = -1; v.id = id; v.used = clock_; guest_of[id] = g; bring[k] = e; to[k++] = g; }
        if (!k) return; std::vector<sycl::event> come; std::vector<int> plain_, wanted(bring, bring + k); std::sort(wanted.begin(), wanted.end()); settle_in(il, wanted); for (int i = 0; i < k; i++) { if (staged_in(l, bring[i])) plain_.push_back(i); else come.push_back(cq.memcpy(guests[to[i]].at, l.home[bring[i]], BLOB)); }
        auto up = [&](int x) { const int i = plain_[x]; lift(il, bring[i], port + size_t(i) * BLOB); }; if (plain_.size() < 3) for (int x = 0; x < int(plain_.size()); x++) up(x); else parallel_for(int(plain_.size()), up, 4); for (int i : plain_) come.push_back(cq.memcpy(guests[to[i]].at, port + size_t(i) * BLOB, BLOB));
        q.ext_oneapi_submit_barrier({come.back()}); for (int i = 0; i < k; i++) { host_ptr[i] = guests[to[i]].at; q.memcpy(table + size_t(il) * EXPERTS + bring[i], host_ptr + i, 8); } fetched += k; fetch_s += secs() - a;
    }
    // ---- The CPU's share: the experts of a pass that are not in VRAM, computed where they lie. Copying one takes 3.3 MB over the bus and, from a page of the
    // file, 0.6 ms of packing first; its input and result are 6 KB. B4A_CPU_EXPERTS=0: bring them to the GPU instead. B4A_CPU_THREADS: default one for each thread of the fast cores.
    cpu::Arrivals arrivals; std::unique_ptr<cpu::Pool> pool; cpu::PlainExperts<nemo::LAT, nemo::FF> cpu_run; std::vector<cpu::Expert> cpu_ex; std::vector<cpu::Use> cpu_uses; std::vector<int8_t> cpu_q; std::vector<float> cpu_s; int8_t* cpu_x = nullptr; float *cpu_d = nullptr, *cpu_w = nullptr, *cpu_y = nullptr; bool cpu_dirty = true; int real = W; double cpu_time = 0, wait_time = 0; uint64_t cpu_n = 0;
    struct Awake { cpu::Pool* p; explicit Awake(cpu::Pool* x) : p(x) { if (p) p->awake(true); } ~Awake() { if (p) p->awake(false); } };
    void hire() {
        using namespace nemo; const char *s = std::getenv("B4A_CPU_EXPERTS"), *n = std::getenv("B4A_CPU_THREADS"), *m = std::getenv("B4A_SWAPS"); if (!cold || (s && *s == '0') || cpu::isa() == cpu::Isa::None) return; if (m) moves = std::clamp(std::atoi(m), 0, MOVES);
        cpu_x = pin<int8_t>(size_t(LAT) * 8); cpu_d = pin<float>(LAT / 16); cpu_w = pin<float>(W * USED); cpu_y = pin<float>(size_t(W) * LAT); move_port = pin<uint8_t>(size_t(MOVES) * BLOB); move_ptr = pin<uint8_t*>(size_t(2) * FILL); cpu_q.resize(size_t(W) * LAT); cpu_s.resize(size_t(W) * LAT / 32); seen.assign(size_t(BLOCKS) * EXPERTS, 0);
        pool = std::make_unique<cpu::Pool>(std::clamp(n ? std::atoi(n) : cpu::fast_cores().empty() ? std::min(12, int(std::thread::hardware_concurrency())) : int(cpu::fast_cores().size()), 1, 64)); cpu::use_fast_cores(); fprintf(stderr, "[experts] the CPU computes those not in VRAM with %d threads%s\n", pool->size(), cpu::fast_cores().empty() ? "" : " on its fast cores"); }
    void expect(int n) { cpu::Arrivals::mark(cpu_x, cpu_d, cpu_w, nemo::LAT, n, nemo::USED); std::fill(host_ids, host_ids + n * nemo::USED, -7); std::atomic_thread_fence(std::memory_order_seq_cst); }  // before the piece that writes them starts
    void choice(int n) { if (pool) { q.memcpy(cpu_x, ZA.q, size_t(nemo::LAT) * 8); q.memcpy(cpu_d, ZA.d, size_t(nemo::LAT / 16) * 4); q.memcpy(cpu_w, SH, size_t(n) * nemo::USED * 4); } q.memcpy(host_ids, IDS, size_t(n) * nemo::USED * 4); }
    void arrive(int ids, sycl::event& chosen) { const double a = secs(), end = a + 0.5; const volatile int* v = host_ids; for (int i = 0; i < ids;) { if (v[i] != -7) { i++; continue; } _mm_pause(); if (secs() > end) { chosen.wait(); break; } } if (!arrivals.wait(cpu_x, cpu_d, cpu_w, nemo::LAT, ids / nemo::USED, nemo::USED)) chosen.wait(); wait_time += secs() - a; }
    // The results of layer il's experts that are not in VRAM, times their shares, to cpu_y.
    void compute(int il, int n) {
        using namespace nemo; Layer& l = L[il]; const double t0 = secs(); std::vector<std::pair<int, int>> miss; asked += n; for (int i = 0; i < n; i++) { const int e = host_ids[i], id = il * EXPERTS + e; if (e < 0 || e >= EXPERTS) throw std::runtime_error("the router chose an expert that is not there"); const bool here = in_vram(il, e); if (seen[id] != clock_) { seen[id] = clock_; heat[id] += 1 - FADE; if (!here) missed.push_back(id); } if (!here) miss.push_back({e, i}); }
        if (miss.empty()) { if (cpu_dirty) std::memset(cpu_y, 0, size_t(W) * LAT * 4); cpu_dirty = false; return; } std::sort(miss.begin(), miss.end()); std::vector<int> all, up; for (auto& [e, i] : miss) if (all.empty() || all.back() != e) all.push_back(e); settle_in(il, all); cpu_ex.clear(); cpu_uses.clear(); constexpr size_t CU = size_t(LAT / 128) * FP4_UNIT, CD = size_t(FF / 128) * FP4_UNIT; const Source f = source(il);
        for (int e : all) { const uint8_t* h = l.home[e]; if (!h && held[size_t(il) * EXPERTS + e]) { auto at = [&](int side) { return maps.at(f.g[side]) + f.at[side] + e * FILE_MAT; }; cpu_ex.push_back({nullptr, at(0), at(1), 0, 0, 39, 39}); continue; } if (!h) { up.push_back(e); h = port + (up.size() - 1) * BLOB; } cpu_ex.push_back({nullptr, h, h + MAT, CU, CD, 39, 39}); }
        static_assert(USED * W <= 2 * HALF); if (!up.empty()) parallel_for(int(up.size()), [&](int k) { lift(il, up[k], port + size_t(k) * BLOB); }, 4); { int at = 0; for (auto& [e, i] : miss) { while (all[at] != e) at++; cpu_uses.push_back({at, i / USED, cpu_w[i]}); } }
        cpu::Act x[W]; for (int t = 0; t < (n + USED - 1) / USED; t++) { for (int c = 0; c < LAT / 32; c++) { std::memcpy(&cpu_q[size_t(t) * LAT + c * 32], cpu_x + size_t(c) * 256 + t * 32, 32); cpu_s[size_t(t) * (LAT / 32) + c] = cpu_d[c / 4 * 8 + t]; } x[t] = {&cpu_q[size_t(t) * LAT], &cpu_s[size_t(t) * (LAT / 32)], nullptr}; }
        std::memset(cpu_y, 0, size_t(W) * LAT * 4); cpu_dirty = true; if (!cpu_run.run(*pool, cpu_ex, cpu_uses, x, W, cpu_y)) throw std::runtime_error("no CPU kernel for the experts"); cpu_n += miss.size(); cpu_time += secs() - t0;
    }
    // Between passes, up to `moves` of the experts that the CPU had to compute take the places of the least used guests. Use counts half as much every 16 passes. Empty places fill faster.
    static constexpr int MOVES = 16, FILL = 48; static constexpr float FADE = 0.9576f; int moves = 8, places_used = 0; std::vector<float> heat; std::vector<uint64_t> seen; std::vector<int> missed; uint8_t *move_port = nullptr, **move_ptr = nullptr; sycl::event moved;
    void move_in() {
        using namespace nemo; moved.wait(); const uint64_t last = clock_++; int k = 0; auto put_in = [&](int g, int id, const uint8_t* from) { Guest& v = guests[g]; if (v.id >= 0) { guest_of[v.id] = -1; move_ptr[2 * k] = nullptr; q.memcpy(table + v.id, move_ptr + 2 * k, 8); } copy_in(q, v.at, from, BLOB); move_ptr[2 * k + 1] = v.at; moved = q.memcpy(table + id, move_ptr + 2 * k + 1, 8); v.id = id; guest_of[id] = g; k++; fetched++; };
        if (places_used < int(guests.size())) {  // the most used that are ready in pinned RAM
            std::vector<int> want_; for (int id = 0; id < int(heat.size()); id++) if (L[id / EXPERTS].moe && L[id / EXPERTS].hot[id % EXPERTS] == 0 && guest_of[id] < 0 && state[id] == HERE) want_.push_back(id); const int m = std::min({FILL, int(want_.size()), int(guests.size()) - places_used}); std::partial_sort(want_.begin(), want_.begin() + m, want_.end(), [&](int a, int b) { return heat[a] > heat[b]; }); for (int i = 0; i < m; i++) put_in(places_used++, want_[i], L[want_[i] / EXPERTS].home[want_[i] % EXPERTS]);
        } else if (moves && !missed.empty()) {
            std::vector<int> old; for (int g = 0; g < int(guests.size()); g++) if (seen[guests[g].id] != last) old.push_back(g); std::sort(missed.begin(), missed.end(), [&](int a, int b) { return heat[a] > heat[b]; }); const int m = std::min({moves, int(missed.size()), int(old.size())}); std::partial_sort(old.begin(), old.begin() + m, old.end(), [&](int a, int b) { return heat[guests[a].id] < heat[guests[b].id]; }); std::vector<int> take; while (int(take.size()) < m && heat[missed[take.size()]] > 1.1f * heat[guests[old[take.size()]].id]) take.push_back(missed[take.size()]);
            std::vector<const uint8_t*> from(take.size()); parallel_for(int(take.size()), [&](int i) { const int il = take[i] / EXPERTS, e = take[i] % EXPERTS; if (L[il].hot[e] == 0) from[i] = L[il].home[e]; else { lift(il, e, move_port + size_t(i) * BLOB); from[i] = move_port + size_t(i) * BLOB; } }, 4); for (int i = 0; i < int(take.size()); i++) put_in(old[i], take[i], from[i]); }
        missed.clear(); for (float& h : heat) h *= FADE;
    }
    uint8_t* in_vram(int il, int e) const { const int g = guest_of[size_t(il) * nemo::EXPERTS + e]; return L[il].ptr[e] ? L[il].ptr[e] : g >= 0 ? guests[g].at : nullptr; }
    std::vector<std::pair<int, Slot>> hot_slots; std::vector<Slot> guest_slots;
    int in_file = 0, drive_n = 0; std::vector<uint8_t> on_drive = std::vector<uint8_t>(size_t(BLOCKS) * nemo::EXPERTS); std::vector<int> seldom;  // seldom: those outside VRAM, the least used first
    // Leaves out this many percent of the experts outside VRAM, the least used first, by a bias that no score makes up for: the router takes the next best. 0 brings them back.
    std::vector<std::vector<float>> true_bias;
public:  // the module looks for it
    int leave_out(const int* w) { return leave_out(w[0]); }
    int leave_out(int percent) {
        using namespace nemo; q.wait_and_throw(); if (true_bias.empty()) { true_bias.resize(BLOCKS); for (int il = 0; il < BLOCKS; il++) if (L[il].moe) { true_bias[il].resize(EXPERTS); q.memcpy(true_bias[il].data(), L[il].bias, EXPERTS * 4).wait_and_throw(); } }
        const size_t most = seldom.size() * size_t(std::clamp(percent, 0, 100)) / 100; const auto out = drop_in_order(seldom, most, size_t(BLOCKS) * EXPERTS, EXPERTS, EXPERTS / 4); int n = 0, still = 0;
        for (int il = 0; il < BLOCKS; il++) if (L[il].moe) { auto b = true_bias[il]; for (int e = 0; e < EXPERTS; e++) { const size_t id = size_t(il) * EXPERTS + e; if (out[id]) b[e] = -1e9f, n++; else still += on_drive[id]; } q.memcpy(const_cast<float*>(L[il].bias), b.data(), EXPERTS * 4).wait_and_throw(); }
        fprintf(stderr, "[experiment] %d of the %d experts outside VRAM are left out; %d are still read from the drive\n", n, cold, still); return n;
    }
private:
    void place(const LoadOptions& o) {  // hot: 1 in VRAM for good, 0 in pinned RAM, 2 in ordinary RAM, 3 only in the file
        using namespace nemo; std::vector<int> order; for (int e = 0; e < EXPERTS; e++) for (int l = 0; l < BLOCKS; l++) if (L[l].moe) order.push_back(l * EXPERTS + e);
        if (!o.profile.empty()) { std::unique_ptr<FILE, int (*)(FILE*)> f(fopen(o.profile.c_str(), "rb"), [](FILE* p) { return p ? fclose(p) : 0; }); uint32_t magic = 0; std::vector<uint32_t> c(size_t(BLOCKS) * EXPERTS); if (!f || fread(&magic, 4, 1, f.get()) != 1 || magic != 0x50453451u || fread(c.data(), 4, c.size(), f.get()) != c.size()) throw std::runtime_error(o.profile + ": not an expert profile for this model"); std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return c[a] > c[b]; }); }
        heat.assign(size_t(BLOCKS) * EXPERTS, 0.0f); for (size_t i = 0; i < order.size(); i++) heat[order[i]] = 0.001f * float(order.size() - i) / float(order.size());  // the first guests: those used most by the profile
        std::vector<Slot> slots; while (slots.size() < order.size()) { auto s = vram.try_plan(BLOB); if (!s) break; slots.push_back(*s); } const size_t all = order.size(), most_ = most_pinned() / BLOB, extra = stage_size + 2 * HALF * BLOB + 1 * GiB, fr = free_ram(); if (slots.size() < 128) throw BudgetError("too little VRAM is free for the experts");
        // With too little RAM for all, guests give up half of their places. What then does not fit, the least used, stays on the drive and is read each time.
        size_t places = slots.size() == all ? 0 : slots.size() * 11 / 20; const size_t room = fr > extra + o.ram_reserve ? (fr - extra - o.ram_reserve) / BLOB : 0, least = std::max<size_t>(64, places / 2); while (places > least && all - slots.size() + places > room) places--; if (room < 1024) throw BudgetError("needs at least " + fmt_gib(1024 * BLOB + extra) + " of system RAM, but only " + fmt_gib(fr) + " is free and " + fmt_gib(o.ram_reserve) + " is reserved");
        // Video memory and pinned RAM both count against what Windows can promise. Beyond that it enlarges the page file, which filled a drive (2026-12-29). Pages of the file do not count, so they hold the rest.
        const uint64_t grow = page_file_room(), ask = free_commit() + grow, others = vram.planned() + extra + 9 * GiB;  /* it enlarges it when less than a tenth is left */ const size_t most = std::min({most_, room, std::max<size_t>(256, ask > others ? size_t((ask - others) / BLOB) : 0)});
        const uint64_t taken = vram.planned() + most * BLOB + extra + o.ram_reserve + 4 * GiB; const size_t own = std::min(ask > taken ? size_t((ask - taken) / BLOB) : 0, room - most); hot = int(slots.size() - places); cold = int(all) - hot; for (size_t i = 0; i < all; i++) { const int id = order[i]; if (i < size_t(hot)) { hot_slots.push_back({id, slots[i]}); L[id / EXPERTS].hot[id % EXPERTS] = 1; } else if (i >= hot + most) { { L[id / EXPERTS].hot[id % EXPERTS] = i < hot + most + own ? 2 : 3; away++; if (i >= hot + most + own) in_file++; if (i >= hot + room) { on_drive[id] = 1; drive_n++; } } } }
        for (size_t i = all; i-- > size_t(hot);) seldom.push_back(order[i]); if (drive_n) fprintf(stderr, "[loading] %d of the %d experts outside video memory stay on the drive, the least used: %s of system RAM is free for all of them, %s would be needed. Leaving out %d percent would make up for it\n", drive_n, cold, fmt_gib(fr - extra - o.ram_reserve).c_str(), fmt_gib(uint64_t(cold) * BLOB).c_str(), (drive_n * 100 + cold - 1) / cold); fprintf(stderr, "[loading] %s of the experts go into pinned RAM, %s into ordinary RAM, the rest are pages of the file; Windows can still promise %s, %s of it by enlarging its page file%s\n", fmt_gib(uint64_t(most) * BLOB).c_str(), fmt_gib(uint64_t(own) * BLOB).c_str(), fmt_gib(ask).c_str(), fmt_gib(grow).c_str(), most < std::min(most_, room) ? (". With " + fmt_gib((std::min(most_, room) - most) * BLOB) + " more free on that drive all that may be pinned would be").c_str() : ""); guest_slots.assign(slots.begin() + hot, slots.end());
    }
    void fill() {
        using namespace nemo; vram.commit(); for (auto& w : wants) w.set(vram.ptr(w.slot)); for (auto& [id, s] : hot_slots) L[id / EXPERTS].ptr[id % EXPERTS] = vram.ptr(s); for (auto& s : guest_slots) guests.push_back({-1, 0, vram.ptr(s)}); guest_of.assign(size_t(BLOCKS) * EXPERTS, -1);
        stage = sycl::malloc_host<uint8_t>(stage_size, q); if (!stage) throw BudgetError("could not pin staging memory"); struct Free { sycl::queue& q; uint8_t*& p; ~Free() { sycl::free(p, q); p = nullptr; } } done{q, stage}; if (cold) port = pin<uint8_t>(size_t(2 * HALF) * BLOB); host_ptr = pin<uint8_t*>(USED * W);
        for (auto& w : wants) if (w.load) w.load(); wants.clear();
        { const Gguf& g = of("token_embd.weight"); const Tensor& t = g.at("token_embd.weight"); emb_type = t.type; emb_row = t.bytes / t.dims[1]; read_file(g, t.offset, t.bytes); emb_store.assign(raw.begin(), raw.begin() + t.bytes); raw.clear(); raw.shrink_to_fit(); }
        std::vector<uint8_t*> all(size_t(BLOCKS) * EXPERTS); state = std::vector<std::atomic<uint8_t>>(size_t(BLOCKS) * EXPERTS); held = std::vector<std::atomic<uint8_t>>(state.size()); for (int i = 0; i < BLOCKS; i++) if (L[i].moe) { const Source f = source(i); for (auto* g : f.g) if (!maps.count(g)) maps[g] = g->map(); } to_load = cold - in_file;
        for (int i = 0; i < BLOCKS; i++) { Layer& l = L[i]; if (!l.moe) continue; const Source f = source(i); size_t n = 0, m = 0; for (int e = 0; e < EXPERTS; e++) { n += l.hot[e] == 0; m += l.hot[e] == 2; } uint8_t *p = n ? pin<uint8_t>(n * BLOB) : nullptr, *o = nullptr; if (m) { plain.push_back(std::make_unique_for_overwrite<uint8_t[]>(m * BLOB + 64)); o = reinterpret_cast<uint8_t*>((uintptr_t(plain.back().get()) + 63) & ~uintptr_t(63)); }
            std::vector<int> stay; for (int e = 0; e < EXPERTS; e++) if (l.hot[e] == 0) { l.home[e] = p; p += BLOB; } else if (l.hot[e] == 2) { l.home[e] = o; o += BLOB; } else if (l.hot[e] == 3) state[size_t(i) * EXPERTS + e] = HERE; else stay.push_back(e);
            // Those that stay in VRAM are read now. Neighbours in the file, and those with small gaps between them, in one go.
            for (size_t a = 0; a < stay.size();) { size_t b = a + 1; while (b < stay.size() && stay[b] - stay[b - 1] <= 3 && stay[b] - stay[a] < 64) b++; const int first = stay[a], c = stay[b - 1] - first + 1; std::vector<uint8_t> in(c * FILE_MAT);
                for (int side = 0; side < 2; side++) { read_mats(*f.g[side], f.at[side], first, c, in.data()); parallel_for(int(b - a), [&](int k) { pack(in.data() + (stay[a + k] - first) * FILE_MAT, side, stage + k * BLOB); }, 8); } for (size_t k = a; k < b; k++) q.memcpy(l.ptr[stay[k]], stage + (k - a) * BLOB, BLOB); q.wait_and_throw(); a = b; }
            std::copy(l.ptr.begin(), l.ptr.end(), all.begin() + size_t(i) * EXPERTS); }
        send(table, all.data(), all.size() * 8);
    }

    // ---- One pass or batch of n tokens.
    void mat(const Mat& m, const ActM& x, int n, float* y) {
        const int Q = mixed_split(m.K, m.N);
        if (!pick(typename C::Mixed{}, [&](auto f) { return uint32_t(MTr<decltype(f)::F>::type) == m.type; }, [&](auto f) { constexpr MFmt F = decltype(f)::F; if (n == 1) mixed_mv<F, 1>(q, m.w, m.N, m.K, Q, x, y, nullptr); else if (n == W) mixed_mv<F, W>(q, m.w, m.N, m.K, Q, x, y, nullptr); else mixed_batch<F>(q, m.w, m.N, m.K, x, n, y, nullptr); })) throw std::logic_error("no kernel for a matrix");
    }
    template <int K, class Fn> void quant(int n, ActM o, const float* x, Fn f) { mixed_input<K>(q, n, o, [=](const sycl::sub_group& sg, size_t i) { return f(blk1(sg, x + i)); }); }
    nemo::Mixed streams(const std::array<float, 3>& w) const { return {{S[0], S[1], S[2]}, {w[0], w[1], w[2]}}; }
    static nemo::Mixed one(const float* x) { return {{x, nullptr, nullptr}, {1, 0, 0}}; }
    void recur(const Layer& l, int n) {  // AX -> U
        using namespace nemo; mat(l.q, AX, n, QF); mat(l.k, AX, n, KF); mat(l.v, AX, n, VF); mat(l.gate, AX, n, GT); mat(l.alpha, AX, n, AL); mat(l.beta, AX, n, BE); lap("GDP matrices");
        conv(q, n, QF, KF, VF, l.conv, l.past, MX, WIN); if (n > 8) nemo::keep_past(q, n, QF, KF, VF, l.past, WIN); rates(q, n, AL, l.dt, l.a, KP, BE); lap("GDP convolution"); scan(q, n, MX, KP, BE, l.states, OS, WIN); lap("GDP state"); nemo::close(q, n, OS, GT, l.close, CA); mat(l.out, CA, n, U); lap("GDP output");
    }
    void keys(const Layer& l, int n, const nemo::Win* w, bool side) { mat(l.k, AX, n, KH_); mat(l.v, AX, n, VH_); mat(l.ik, AX, n, IK); if (tq) nemo::keep_kv<true>(q, n, KH_, VH_, IK, l.ik_w, l.ik_b, l.c, w, side); else nemo::keep_kv(q, n, KH_, VH_, IK, l.ik_w, l.ik_b, l.c, w, side); lap("MQA keys"); }
    void attend(const Layer& l, int n, const nemo::Win* w, bool side) { if (tq) attend_as<true>(l, n, w, side); else attend_as<false>(l, n, w, side); }
    template <bool TQ> void attend_as(const Layer& l, int n, const nemo::Win* w, bool side) {  // AX, XF -> U
        using namespace nemo; keys(l, n, w, side); mat(l.q, AX, n, QH_); mat(l.proj, AX, n, PW); layer_norm(q, n, XF, l.iq_w, l.iq_b, NA); mat(l.iq, NA, n, IQ); lap("MQA questions");
        for (int t = 0; t < n; t += SLICE) { const int m = std::min(SLICE, n - t); ask<ID, IH, TQ>(q, m, IQ + size_t(t) * IH * ID, PW + size_t(t) * IH, 0.044194173824159216f, XI, XS); score<TQ>(q, m, rows, XI, XS, l.c, SC, w, t, side); lap("MQA index"); choose(q, m, rows, SC, CH_, w, t, side); lap("MQA choice");
            ask<HD, QH, TQ>(q, m, QH_ + size_t(t) * QH * HD, nullptr, 1.0f / 16, QI, QS); weigh<TQ>(q, m, QI, QS, CH_, l.c, WE); lap("MQA scores"); if (n <= 8) nemo::blend<16, TQ>(q, m, WE, CH_, l.c, AO + size_t(t) * QH * HD); else nemo::blend<4, TQ>(q, m, WE, CH_, l.c, AO + size_t(t) * QH * HD); if constexpr (TQ) tq_unmix<HD / 16>(q, size_t(m) * QH, AO + size_t(t) * QH * HD); lap("MQA values"); }
        quant<QH * HD>(n, TA, AO, [](float v) { return v; }); mat(l.out, TA, n, U); lap("MQA output");
    }
    template <int T, int QU, int G, int QN> void jobs(nemo::Run r, const int8_t* x, const float* d, const float*, bool single) {
        using namespace nemo; expert_mat<FF, LAT, T, QU, G>(q, r, 0, x, d, single, false, Y1, true); lap("experts up"); expert_act(q, r, T, J.token, Y1, SA); lap("experts act"); expert_mat<LAT, FF, T, QN, 1>(q, r, MAT, SA.q, SA.d, false, true, Y2, false); lap("experts down");
    }
    // cut(layer, tokens, whether its experts run next): with experts in ordinary RAM, a recording is cut in pieces, so that the CPU can bring them in between.
    // The first cut is after the router's choice, the second before the experts, or, when the CPU computes some, before all results are added up. What lies between keeps the GPU busy meanwhile.
    std::function<void(int, int, bool)> cut;
    // The experts for PA and PH, the shared expert for AX. -> RT, SX
    void experts(int il, int n) {
        using namespace nemo; const Layer& l = L[il]; uint32_t* uses = USES + size_t(il) * EXPERTS; ink::HJobs h{}; h.j[0] = {l.router, PH, LG}; const bool cpu = pool && cut; auto latent = [&] { mat(l.lat_down, PA, n, LZ); quant<LAT>(n, ZA, LZ, [](float v) { return v; }); lap("latent"); }; if (cpu) latent();  // the CPU needs it with the choice
        ink::half_mm<16>(q, 1, h, EXPERTS, E, n); route(q, n, LG, l.bias, IDS, SH); if (cut) cut(il, n, false); lap("route"); if (!cpu) latent();
        mat(l.up, AX, n, FU); quant<FF>(n, FA, FU, [](float v) { return nemo::act(v); }); mat(l.down, FA, n, SX); lap("shared expert"); uint8_t** const places = table + size_t(il) * EXPERTS; if (cut && !cpu) cut(il, n, true);
        if (n == 1) { count_uses(q, IDS, uses); jobs<1, 1, 1, 4>({nullptr, IDS, places, USED}, ZA.q, ZA.d, nullptr, true); if (cpu) cut(il, n, true); collect(q, 1, 1, Y2, nullptr, SH, l.routed_norm, ZB, cpu ? places : nullptr, IDS, cpu ? cpu_y : nullptr); }
        else { make_jobs(q, n, IDS, J, uses); gather(q, n, J, ZA, XJ, XD); lap("jobs"); if (n == W) jobs<W, 1, 1, 4>({nullptr, J.expert, places, max_jobs(W)}, XJ, XD, nullptr, false); else staged(l, n); if (cpu) cut(il, n, true); collect(q, n, n == W ? W : 8, Y2, J.where, SH, l.routed_norm, ZB, cpu ? places : nullptr, IDS, cpu ? cpu_y : nullptr); } lap("collect");
        mat(l.lat_up, ZB, n, RT); lap("latent up");
    }
    // A batch: the experts that are in VRAM run while the first of the others arrive. The staging area has two halves: one is filled while the other is in use.
    int *host_jobs = nullptr, *host_list = nullptr; uint8_t** host_now = nullptr; uint64_t copied_n = 0;
    void staged(const Layer& l, int n) {
        using namespace nemo; const int N = max_jobs(n); q.memcpy(host_jobs, J.expert, size_t(N) * 4).wait_and_throw(); std::vector<std::vector<int>> of_expert(EXPERTS); for (int j = 0; j < N; j++) if (host_jobs[j] >= 0) of_expert[host_jobs[j]].push_back(j);
        struct Lot { int first, jobs; std::vector<int> bring; }; std::vector<Lot> lots; int at = 0; bool fresh = true; auto add = [&](int e, bool bring, int room) { if (fresh || lots.back().jobs + int(of_expert[e].size()) > LOT || (bring && int(lots.back().bring.size()) == room)) { lots.push_back({at, 0, {}}); fresh = false; } Lot& t = lots.back(); if (bring) t.bring.push_back(e); for (int j : of_expert[e]) host_list[at++] = j; t.jobs += int(of_expert[e].size()); };
        const int il = int(&l - L.data()); for (int e = 0; e < EXPERTS; e++) { host_now[e] = in_vram(il, e); if (of_expert[e].size() > size_t(LOT)) throw std::logic_error("too many tokens for one expert"); if (host_now[e] && !of_expert[e].empty()) add(e, false, 0); } const size_t local = lots.size(); fresh = true; for (int e = 0; e < EXPERTS; e++) if (!host_now[e] && !of_expert[e].empty()) add(e, true, HALF);
        { std::vector<int> wanted; for (size_t i = local; i < lots.size(); i++) wanted.insert(wanted.end(), lots[i].bring.begin(), lots[i].bring.end()); settle_in(il, wanted); }
        for (size_t i = local; i < lots.size(); i++) for (size_t k = 0; k < lots[i].bring.size(); k++) host_now[lots[i].bring[k]] = STG + ((i - local) % 2 * HALF + k) * BLOB;
        q.memcpy(NOW, host_now, size_t(EXPERTS) * 8); q.memcpy(LIST, host_list, size_t(at) * 4); std::vector<sycl::event> here(lots.size()), used(lots.size());
        auto bring = [&](size_t i) { if (i >= lots.size()) return; std::vector<sycl::event> after; if (i >= local + 2) after.push_back(used[i - 2]); auto& b = lots[i].bring; std::vector<const uint8_t*> src(b.size()); std::vector<int> away_; uint8_t* half_ = port + (i - local) % 2 * HALF * BLOB; for (size_t k = 0; k < b.size(); k++) { if (staged_in(l, b[k])) { away_.push_back(int(k)); src[k] = half_ + k * BLOB; } else src[k] = l.home[b[k]]; }
            if (!away_.empty()) { if (i >= local + 2) here[i - 2].wait(); parallel_for(int(away_.size()), [&](int x) { lift(il, b[away_[x]], half_ + away_[x] * BLOB); }, 6); }
            for (size_t k = 0; k < b.size(); k++) { size_t m = 1; while (k + m < b.size() && src[k + m] == src[k] + m * BLOB) m++; here[i] = cq.memcpy(host_now[b[k]], src[k], m * BLOB, after); after.clear(); k += m - 1; } copied_n += b.size(); };
        bring(local); if (!timing) bring(local + 1); lap("experts copied");
        for (size_t i = 0; i < lots.size(); i++) { if (i >= local) { if (timing) { if (i > local) bring(i); here[i].wait(); lap("experts copied"); } else q.ext_oneapi_submit_barrier({here[i]}); } jobs<8, 1, 2, 1>({LIST + lots[i].first, J.expert, NOW, lots[i].jobs}, XJ, XD, nullptr, false); if (i >= local) { used[i] = q.ext_oneapi_submit_barrier(); if (!timing) bring(i + 2); } }
        cq.wait_and_throw(); q.wait_and_throw();
    }
    void layer(int il, int n) {
        using namespace nemo; const Layer& l = L[il]; const std::array<float*, 3> s = {S[0], S[1], S[2]}; Out a; a.a = AX; if (!l.gdp) a.f = XF; nemo::read(q, n, streams(l.read), l.norm, a); if (l.moe) { Out p; p.a = PA; p.h = PH; nemo::read(q, n, streams(l.moe_read), l.pre_norm, p); } lap("streams");
        if (l.gdp) recur(l, n); else attend(l, n, WIN, false); nemo::write(q, n, s, l.write, U, nullptr); if (!l.ffn) { lap("streams"); return; } Out f; f.a = AX; nemo::read(q, n, streams(l.ffn_read), l.ffn_norm, f); lap("streams");
        if (l.moe) { experts(il, n); nemo::write(q, n, s, l.ffn_write, RT, SX); } else { mat(l.up, AX, n, WF); quant<WIDE>(n, DA, WF, [](float v) { return nemo::act(v); }); mat(l.down, DA, n, U); lap("dense"); nemo::write(q, n, s, l.ffn_write, U, nullptr); } lap("streams");
    }
    // HB: [the output for the token before this pass][this pass's outputs]. X is already in S[0].
    void body(int n, const std::function<void(int)>& after = nullptr) {
        using namespace nemo; float* hb = HB; const Win* w = WIN; q.parallel_for(sycl::range<1>(E), [=](sycl::id<1> i) { hb[i] = hb[size_t(1 + w->from) * E + i]; }); if (mtp) { Out e; e.a = JA; nemo::read<2 * E, 0>(q, n, one(S[0]), enorm, e); } q.memcpy(S[1], S[0], size_t(n) * E * 4); q.memcpy(S[2], S[0], size_t(n) * E * 4);
        for (int il = 0; il < LAYERS; il++) { if (batching) may_stop(); layer(il, n); if (after) after(il); } Out o; o.a = AX; o.f = HB + E; nemo::read(q, n, streams(head_read), out_norm, o); lap("streams");
    }
    void finish(int n) { mat(head, AX, n, LOGIT); for (int t = 0; t < n; t++) argmax(q, LOGIT + size_t(t) * C::VOCAB, C::VOCAB, TMP, NEXT + t); lap("head"); }
    // Gives the MTP layer the true pairs of this pass, so that its cache never rests on its own guesses. Runs after finish(): it reuses AX.
    void show(int n) {
        using namespace nemo; const Layer& l = L[LAYERS]; Out h; h.a = JA; nemo::read<2 * E, E>(q, n, one(HB), hnorm, h); mat(joint, JA, n, XM); Out a; a.a = AX; nemo::read(q, n, one(XM), l.norm, a); keys(l, n, WIN, true); lap("MTP cache");
    }
    // One guess, from the token in XE and the output in HN, which it replaces with its own.
    void guess() {
        using namespace nemo; const Layer& l = L[LAYERS]; Out e, h, a, p, f, o; e.a = h.a = JA; a.a = f.a = o.a = AX; a.f = XF; p.a = PA; p.h = PH; o.f = HN; nemo::read<2 * E, 0>(q, 1, one(XE), enorm, e); nemo::read<2 * E, E>(q, 1, one(HN), hnorm, h); mat(joint, JA, 1, S[0]);
        nemo::read(q, 1, one(S[0]), l.norm, a); nemo::read(q, 1, one(S[0]), l.pre_norm, p); attend(l, 1, MWIN, true); nemo::add(q, 1, S[0], U, nullptr, S[0]); nemo::read(q, 1, one(S[0]), l.ffn_norm, f); experts(LAYERS, 1); nemo::add(q, 1, S[0], RT, SX, S[0]); nemo::read(q, 1, one(S[0]), mtp_norm, o); mat(head, AX, 1, LOGIT); argmax(q, LOGIT, C::VOCAB, TMP, GUESS);
    }

    // ---- Passes.
    using Graph = ex::command_graph<ex::graph_state::executable>; struct Piece { std::unique_ptr<Graph> graph; int layer = -1, ids = 0; bool gate = false; }; using Pieces = std::vector<Piece>;  // layer: whose choice this piece ends with. gate: the next piece needs those experts
    Pieces graphs[W + 1], guessing; int* host_ids = nullptr; double record_s = 0; int passes[W + 1] = {}; static constexpr int SLOTS = 8;
    float *host_x = nullptr, *host_logits = nullptr, *bulk_x = nullptr; nemo::Win* host_win = nullptr; int *host_next = nullptr, *host_guess = nullptr; int turn = 0, pos = 0, from = 0, last_next = 0, proposed = 0, by_hint = 0; const float* given = nullptr;
    uint64_t bulk_n = 0; double bulk_s = 0, lap_t = 0; bool prof = std::getenv("B4A_PROF") != nullptr, timing = false, loud = false; std::map<std::string, double> laps;
    static double secs() { return Model::secs(); }
    void lap(const char* name) { if (!timing) return; q.wait_and_throw(); const double t = secs(); laps[name] += t - lap_t; lap_t = t; if (loud) { printf("  %s ok\n", name); fflush(stdout); } }
    void embed(int id, float* o) const { if (id < 0) { std::memcpy(o, given + size_t(-1 - id) * E, size_t(E) * 4); return; } if (id >= C::VOCAB) throw std::runtime_error("token " + std::to_string(id) + " is outside the vocabulary"); any_row(emb_type, emb_store.data() + size_t(id) * emb_row, E, o); }
    void upload(const int* t, int n, int T, float* hx, nemo::Win* hw) { for (int i = 0; i < T; i++) embed(t[std::min(i, n - 1)], hx + size_t(i) * E); hw->pos = pos; hw->from = from; hw->cell = pos - 1; q.memcpy(S[0], hx, size_t(T) * E * 4); q.memcpy(WIN, hw, sizeof(nemo::Win)); }
    template <class Fn> Pieces record(Fn&& f) {
        const double a = secs(); q.wait_and_throw(); Pieces out; std::unique_ptr<ex::command_graph<ex::graph_state::modifiable>> g; auto begin = [&] { g = std::make_unique<ex::command_graph<ex::graph_state::modifiable>>(q.get_context(), q.get_device()); g->begin_recording(q); }; auto end = [&](int layer, int ids, bool gate) { g->end_recording(q); out.push_back({std::make_unique<Graph>(g->finalize()), layer, ids, gate}); g.reset(); };
        if (cold) cut = [&](int il, int n, bool gate) { if (!gate) choice(n); end(gate ? -1 : il, n * nemo::USED, gate); begin(); }; begin(); try { f(); } catch (...) { if (g) g->end_recording(q); cut = nullptr; throw; } end(-1, 0, false); cut = nullptr; record_s += secs() - a; return out;
    }
    template <class Fn> void attended(Fn&& f) { if (cold && pool) cut = [&](int il, int n, bool gate) { if (!gate) choice(n); else { q.wait_and_throw(); compute(il, n * nemo::USED); lap("experts on the CPU"); } }; else if (cold) cut = [&](int il, int n, bool gate) { if (gate) { q.memcpy(host_ids, IDS, size_t(n) * nemo::USED * 4).wait_and_throw(); invite(il, host_ids, n * nemo::USED); } }; Awake up(pool.get()); f(); cut = nullptr; }  // the same without a recording
    void play(const Pieces& p) {  // the CPU waits only for the router's choice; the piece after it runs meanwhile
        Awake up(pool.get()); sycl::event chosen; int il = -1, n = 0;
        if (pool) { for (auto& x : p) { if (x.layer >= 0) expect(x.ids / nemo::USED); auto e = q.ext_oneapi_graph(*x.graph); q.ext_oneapi_prod(); if (x.layer >= 0) { chosen = e; il = x.layer; n = x.ids; } if (x.gate) { arrive(n, chosen); compute(il, std::min(n, real * nemo::USED)); } } return; }
        for (auto& x : p) { auto e = q.ext_oneapi_graph(*x.graph); if (x.layer >= 0) { chosen = e; il = x.layer; n = x.ids; } if (x.gate) { chosen.wait(); invite(il, host_ids, n); } }
    }
    // n tokens, filled up to a size we have a recording for. The extra rows are overwritten by the next pass.
    void pass(const int* t, int n) {
        if (pos + n > ctx) throw std::runtime_error("the context is full"); const int T = n == 1 ? 1 : W, s = ++turn % SLOTS; if (!s) q.wait_and_throw(); if (graphs[T].empty()) graphs[T] = record([&] { body(T); finish(T); if (mtp) show(T); });
        if (pool) move_in(); real = n; upload(t, n, T, host_x + size_t(s) * W * E, host_win + s); play(graphs[T]); real = W; passes[T]++; from = n - 1;
    }
    void bulk(const int* t, int n) {
        if (pos + n > ctx) throw std::runtime_error("the context is full"); const double a = secs();
        for (int i = 0; i < n;) { const int k = std::min(cap, n - i); q.wait_and_throw(); parallel_for(k, [&](int j) { embed(t[i + j], bulk_x + size_t(j) * E); }, 8); *host_win = {pos, from, pos - 1, {}}; q.memcpy(S[0], bulk_x, size_t(k) * E * 4); q.memcpy(WIN, host_win, sizeof(nemo::Win)); if (prof) { q.wait_and_throw(); lap_t = secs(); timing = true; }
            { struct Batch { bool& b; ~Batch() { b = false; } } batch{batching = true}; body(k); } if (mtp) show(k); q.memcpy(HB + E, HB + size_t(k) * E, size_t(E) * 4); q.wait_and_throw(); timing = false; from = 0; pos += k; i += k; } bulk_n += n; bulk_s += secs() - a;
    }

public:
    Engine(sycl::queue qq, const std::string& path, const LoadOptions& o, int context, int, double, const KvPair& kv, bool, int batch) : tq(std::string(kv.name) == "tq4"), q(qq), cq(qq.get_context(), qq.get_device(), sycl::property::queue::in_order{}), file(path), vram(qq, o.reserve, o.limit), ctx((context + 15) / 16 * 16), rows((ctx + W + 1023) / 1024 * 1024), cap(std::clamp(batch / 32 * 32, W, MOST)), batched(batch >= 32), mtp(!o.mtp.empty()) {
        if (file.signature() != C::signature) throw std::runtime_error(path + ": this module was built for a different file"); check_device(q.get_device());
        if (const size_t i = path.rfind("-00001-of-00002"); i != std::string::npos) rest = std::make_unique<Gguf>(path.substr(0, i) + "-00002-of-00002" + path.substr(i + 15));
        try { plan(); scratch(); } catch (FitError& x) { throw BudgetError(std::string(x.what()) + ". Use a smaller context or batch"); } place(o);
        try { fill(); using namespace nemo; host_x = pin<float>(size_t(SLOTS) * W * E); host_win = pin<Win>(SLOTS); host_logits = pin<float>(size_t(W) * C::VOCAB); host_next = pin<int>(W); host_guess = pin<int>(1); host_ids = pin<int>(W * USED); bulk_x = pin<float>(size_t(cap) * E); host_jobs = pin<int>(max_jobs(std::max(cap, 8))); host_list = pin<int>(max_jobs(std::max(cap, 8))); host_now = pin<uint8_t*>(EXPERTS); hire(); reset(); start_loading(); } catch (...) { release(); throw; }
    }
    ~Engine() { stop = true; if (loader.joinable()) loader.join(); if (const char* f = std::getenv("B4A_SAVE_PROFILE")) try { save_profile(f); fprintf(stderr, "%s\n", stats().c_str()); } catch (...) {} try { cq.wait(); q.wait(); } catch (...) {} release(); }
    void release() { for (void* p : pinned) sycl::free(p, q); pinned.clear(); }
    void reset() { q.wait_and_throw(); pos = from = last_next = proposed = resting = 0; earning = 2; for (auto& l : L) if (l.gdp) { q.memset(l.past, 0, size_t(nemo::PAST) * nemo::CH * 4); q.memset(l.states, 0, size_t(W) * nemo::STATE * 4); } q.memset(HB, 0, size_t(W + 1) * E * 4); q.wait_and_throw(); }
    int eval(const int* t, int n, float* logits) {
        int i = 0, k = 0; while (batched && n - i > 32) { k = std::min(cap, (n - i - 1) / 32 * 32); bulk(t + i, k); i += k; } for (; i < n; i += k) { k = std::min<int>(W, n - i); pass(t + i, k); pos += k; }
        if (logits) q.memcpy(host_logits, LOGIT + size_t(k - 1) * C::VOCAB, size_t(C::VOCAB) * 4); q.memcpy(host_next, NEXT + k - 1, 4).wait_and_throw(); if (logits) std::memcpy(logits, host_logits, size_t(C::VOCAB) * 4); return last_next = *host_next;
    }
    void read(const int* t, int n) { if (n < 32 || n % 32) throw std::logic_error("read: bad batch"); bulk(t, n); }
    void feed(const int* t, int n, const float* r, const int*, int) { if (n < 1 || !r) throw std::logic_error("feed: bad batch"); given = r; try { if (batched && n >= 32 && n % 32 == 0) bulk(t, n); else for (int i = 0; i < n; i += W) { const int k = std::min<int>(W, n - i); pass(t + i, k); pos += k; } } catch (...) { given = nullptr; throw; } given = nullptr; }
    // Drafting: guess 3 tokens, check them in one pass, keep those before the first wrong one. More tokens in a pass also need more
    // experts that are not in VRAM, so whether that pays depends on the text. It rests when single tokens have been faster, by the measured times.
    double earning = 2, guess_s = 0, check_s = 0, round_s = 0, single_s = 0; int resting = 0, rounds[W] = {};
    static void average(double& a, double x) { if (x < 0.4) a = a ? a + (x - a) * 0.1 : x; }  // longer ones waited for the disk or for a recording
    void learn(int right) { rounds[right]++; earning += (right - earning) * 0.15; if (single_s ? (1 + earning) * single_s < round_s : earning < 0.7) { resting = 24; earning = std::max(earning, 1.2 * round_s / (single_s ? single_s : round_s) - 1); } }
    int guesses(int size) { return !mtp || resting > 0 || pos < 1 || size < 1 || ctx - pos < W + 1 ? 0 : std::min(size, W - 1); }
    void think(int token, int size, int* t) {
        const double a = secs(); if (guessing.empty()) guessing = record([&] { guess(); }); q.memcpy(HN, HB + size_t(1 + from) * E, size_t(E) * 4); t[0] = token;
        for (int i = 0; i < size; i++) { const int k = ++turn % SLOTS; if (!k) q.wait_and_throw(); float* x = host_x + size_t(k) * W * E; embed(t[i], x); host_win[k] = {pos, 0, pos - 1 + i, {}}; q.memcpy(MWIN, host_win + k, sizeof(nemo::Win)); q.memcpy(XE, x, size_t(E) * 4); play(guessing); q.memcpy(host_guess, GUESS, 4).wait_and_throw(); t[i + 1] = *host_guess; } guess_s += secs() - a;
    }
    // Guesses that come from outside, for the next draft() or propose(): see echo.hpp. Returns how many of them that will check.
    int hints[W], hint_n = 0;
    int hint(const int* g, int n) { hint_n = 0; if (!g) return W - 1; hint_n = std::max(0, std::min({n, W - 1, ctx - pos - W - 1})); std::copy(g, g + hint_n, hints); return hint_n; }
    int draft(int token, int size, int* out) {
        const double start = secs(); const int given_n = std::exchange(hint_n, 0); size = given_n ? given_n : guesses(size); if (!size) { if (resting) resting--; out[0] = eval(&token, 1, nullptr); average(single_s, secs() - start); return 1; } int t[W]; if (given_n) { t[0] = token; std::copy(hints, hints + size, t + 1); } else think(token, size, t); const double a = secs(); pass(t, size + 1); q.memcpy(host_next, NEXT, size_t(size + 1) * 4).wait_and_throw(); check_s += secs() - a; if (!given_n) average(round_s, secs() - start);
        int n = 0; while (n < size && host_next[n] == t[n + 1]) n++; pos += n + 1; from = n; if (!given_n) learn(n); std::copy(host_next, host_next + n + 1, out); last_next = out[n]; return n + 1;
    }
    int propose(int token, int size, int* t, const float** logits) { const double start = secs(); by_hint = std::exchange(hint_n, 0); size = by_hint ? by_hint : guesses(size); if (by_hint) { t[0] = token; std::copy(hints, hints + size, t + 1); } else if (size) think(token, size, t); else { if (resting) resting--; t[0] = token; } pass(t, size + 1); q.memcpy(host_logits, LOGIT, size_t(size + 1) * C::VOCAB * 4).wait_and_throw(); if (!by_hint) average(size ? round_s : single_s, secs() - start); proposed = size + 1; *logits = host_logits; return size; }
    void accept(int n) { if (n < 1 || n > proposed) throw std::logic_error("nothing to accept"); if (proposed > 1 && !by_hint) learn(n - 1); pos += n; from = n - 1; proposed = 0; }

    // ---- Checkpoints: the recurrent states, the convolutions' last inputs and the last output. The rows of the attention layers are never overwritten
    // before the conversation goes back, so only a whole one has them.
    struct MarkTop { int pos, last; bool whole; }; struct Mark : MarkTop { std::unique_ptr<uint8_t[]> data; size_t size = 0; };
    size_t mark_bytes(bool whole) const { return mark_bytes(whole, pos); }
    size_t mark_bytes(bool whole, int p) const { size_t n = size_t(E) * 4; for (auto& l : L) if (l.gdp) n += size_t(nemo::STATE) * 4 + size_t(3) * nemo::CH * 4; else if (whole) n += size_t(p) * nemo::row_bytes(tq); return n; }
    void move(uint8_t* at, bool out, int p, bool whole) {
        auto copy = [&](void* g, size_t n) { if (n) { if (out) q.memcpy(at, g, n); else q.memcpy(g, at, n); } at += n; }; const size_t n = size_t(p), row = out ? from : 0; copy(HB + (1 + row) * E, size_t(E) * 4);
        for (auto& l : L) if (l.gdp) { copy(l.states + row * nemo::STATE, size_t(nemo::STATE) * 4); for (int i = 3; i >= 1; i--) copy(l.past + size_t((p - i) & (nemo::PAST - 1)) * nemo::CH, size_t(nemo::CH) * 4); }
            else if (whole) { const size_t part = tq ? 2 : 1; copy(l.c.k, n * nemo::HD / part); copy(l.c.v, n * nemo::HD / part); copy(l.c.i, n * nemo::ID / part); copy(l.c.ks, n * 4); copy(l.c.vs, n * 4); copy(l.c.is, n * 4); } if (!out) from = 0; q.wait_and_throw();
    }
    Mark* mark(bool whole) { q.wait_and_throw(); auto k = std::make_unique<Mark>(Mark{{pos, last_next, whole}, std::make_unique_for_overwrite<uint8_t[]>(mark_bytes(whole)), mark_bytes(whole)}); move(k->data.get(), true, pos, whole); return k.release(); }
    Mark* unpack(const void* h, size_t hn, size_t size) {
        auto k = std::make_unique<Mark>(); if (hn != sizeof(MarkTop)) throw std::runtime_error("a checkpoint of another version"); std::memcpy(static_cast<MarkTop*>(k.get()), h, hn); if (k->pos < 0 || k->pos >= ctx || k->last < 0 || k->last >= C::VOCAB || size != mark_bytes(k->whole, k->pos)) throw std::runtime_error("a damaged checkpoint"); k->data = std::make_unique_for_overwrite<uint8_t[]>(size); k->size = size; return k.release(); }
    void rewind(Mark& k) { if (!k.whole && k.pos > pos) throw std::logic_error("cannot go forward to a checkpoint"); q.wait_and_throw(); move(k.data.get(), false, k.pos, k.whole); pos = k.pos; last_next = k.last; proposed = 0; }
    int session(const std::string& path, bool save) {
        std::unique_ptr<FILE, int (*)(FILE*)> f(fopen(path.c_str(), save ? "wb" : "rb"), [](FILE* p) { return p ? fclose(p) : 0; }); if (!f) throw std::runtime_error("cannot open " + path); char magic[32] = {}; snprintf(magic, sizeof magic, "%s %s", tq ? "B4ANEMT" : "B4ANEM1", C::signature); uint64_t size = 0; auto need = [&](bool ok) { if (!ok) throw std::runtime_error(path + (save ? ": could not write" : ": not a session of this model, or damaged")); };
        if (save) { std::unique_ptr<Mark> k(mark(true)); size = k->size; need(fwrite(magic, 32, 1, f.get()) == 1 && fwrite(static_cast<MarkTop*>(k.get()), sizeof(MarkTop), 1, f.get()) == 1 && fwrite(&size, 8, 1, f.get()) == 1 && fwrite(k->data.get(), 1, size, f.get()) == size); }
        else { char m[32]; MarkTop h{}; need(fread(m, 32, 1, f.get()) == 1 && !std::memcmp(m, magic, 32) && fread(&h, sizeof h, 1, f.get()) == 1 && fread(&size, 8, 1, f.get()) == 1 && h.whole); std::unique_ptr<Mark> k(unpack(&h, sizeof h, size)); need(fread(k->data.get(), 1, size, f.get()) == size); rewind(*k); } return last_next;
    }
    void seek(int cached, int position) { if (cached < pos || cached >= ctx || position != cached) throw std::runtime_error("cannot move there"); q.wait_and_throw(); for (auto& l : L) if (!l.gdp) { q.memset(l.c.ks, 0, size_t(rows) * 4); q.memset(l.c.vs, 0, size_t(rows) * 4); q.memset(l.c.is, 0, size_t(rows) * 4); } q.wait_and_throw(); pos = cached; }  // for speed tests: the skipped positions are empty
    void trace(int token) {
        upload(&token, 1, 1, host_x, host_win); std::vector<float> a(E), b(E); timing = loud = prof; attended([&] { body(1, [&](int v) { std::fill(b.begin(), b.end(), 0.0f); for (int k = 0; k < 3; k++) { q.memcpy(a.data(), S[k], size_t(E) * 4).wait_and_throw(); double s = 0; for (float x : a) s += x; printf("stream %d of layer %d: %.4f %.4f %.4f %.4f sum %.5f\n", k, v, a[0], a[1], a[2], a[E - 1], s); } }); finish(1); if (mtp) show(1); }); timing = loud = false; int nx; q.memcpy(&nx, NEXT, 4).wait_and_throw(); printf("next %d\n", nx); fflush(stdout); pos++; from = 0;
    }
    void save_profile(const std::string& path) { std::vector<uint32_t> c(size_t(BLOCKS) * nemo::EXPERTS); q.memcpy(c.data(), USES, c.size() * 4).wait_and_throw(); FILE* f = fopen(path.c_str(), "wb"); const uint32_t magic = 0x50453451u; bool ok = f && fwrite(&magic, 4, 1, f) == 1 && fwrite(c.data(), 4, c.size(), f) == c.size(); if (f) ok = fclose(f) == 0 && ok; if (!ok) throw std::runtime_error("could not write " + path); }
    uint64_t cpu_done() const { return cpu_n; }  // expert runs that the CPU computed
    struct Status { int pos, ctx, resident, experts, experts_ram, lodging; double planned, runtime, dense, hot, free, uses = 0, uses_ram = 0, copied = 0; };
    std::pair<double, double> use() { std::vector<uint32_t> c(size_t(BLOCKS) * nemo::EXPERTS); q.memcpy(c.data(), USES, c.size() * 4).wait_and_throw(); double all = 0, ram = 0; for (int l = 0; l < BLOCKS; l++) if (L[l].moe) for (int e = 0; e < nemo::EXPERTS; e++) { const double u = c[size_t(l) * nemo::EXPERTS + e]; all += u; if (!L[l].ptr[e]) ram += u; } return {all, ram}; }
    Status status() { auto [a, r] = use(); return {pos, ctx, ctx, hot + cold, cold, 0, gib(vram.planned()), gib(runtime_bytes), gib(dense_bytes), gib((hot + guests.size()) * nemo::BLOB), gib(free_vram(q)), a, r, double(copied_n)}; }
    std::string stats() {
        std::ostringstream s; s.precision(2); s << std::fixed << "context " << ctx << " (all in VRAM, KV " << (tq ? "tq4" : "int8") << ") | VRAM " << gib(vram.planned()) << " GiB (runtime " << gib(runtime_bytes) << ", dense " << gib(dense_bytes) << ", experts " << gib((hot + guests.size()) * nemo::BLOB) << "), free " << gib(free_vram(q)) << " GiB" << vram.moved() << " | experts: " << hot << " stay in VRAM, " << guests.size() << " places for guests, " << cold << " in RAM (" << gib(uint64_t(cold) * nemo::BLOB) << " GiB, " << gib(uint64_t(cold - away) * nemo::BLOB) << " pinned, " << gib(uint64_t(in_file) * nemo::BLOB) << " as pages of the file)"; if (loaded < to_load) s << ", " << to_load - loaded << " still to be read from the disk"; if (early) s << ", " << early << " chosen before they were loaded"; if (pool && asked) s << ", the CPU computed " << cpu_n << " of " << asked << " choices (" << 100.0 * double(cpu_n) / double(asked) << "%) in " << cpu_time << " s, waited " << wait_time << " s for the card, " << fetched << " moved in"; else if (asked) s << ", " << 100 - 100.0 * double(fetched) / double(asked) << "% of choices found in VRAM, " << (fetched ? fetch_s * 1000 / double(fetched) : 0) << " ms for each other"; s << " | recording " << record_s << " s";
        if (bulk_n) { s << " | " << bulk_n << " prompt tokens in batches of " << cap << " at " << double(bulk_n) / bulk_s << " tok/s"; for (auto& [k, t] : laps) s << "\n    " << k << ": " << t * 1e6 / double(bulk_n) << " us per token"; }
        int all = 0; for (int x : rounds) all += x; if (all) { s << " | drafts: " << all << " rounds, right"; for (int i = 0; i < W; i++) s << (i ? "/" : " ") << rounds[i]; s << " times for 0 to 3 tokens, " << guess_s * 1000 / all << " ms guessing + " << check_s * 1000 / all << " ms checking each, lately " << round_s * 1000 << " ms against " << single_s * 1000 << " ms for a single token"; }
        if (prof) for (int T : {1, W}) if (passes[T]) s << parts(T); return s.str();
    }
    // With B4A_PROF set: a pass of T tokens, kernel by kernel, with a wait after each. Spoils the conversation.
    std::string parts(int T) {
        std::ostringstream s; s.precision(2); s << std::fixed << "\n  pass of " << T << ":"; auto old = laps; q.wait_and_throw(); for (int i = 0; i < 3; i++) { if (i < 2) laps.clear(); lap_t = secs(); timing = true; attended([&] { body(T); finish(T); if (mtp) show(T); }); timing = false; }
        double all = 0; for (auto& [k, t] : laps) { s << " " << k << " " << t * 500 << ","; all += t * 500; } const double a = secs(); for (int i = 0; i < 5; i++) play(graphs[T]); q.wait_and_throw(); s << " together " << all << " ms, recorded " << (secs() - a) * 200 << " ms"; laps = old; return s.str(); }
};
} // namespace b4a
