// Loads a Qwen MoE GGUF: dense tensors and the hottest experts into VRAM arenas, the rest into pinned RAM.
#pragma once
#include <climits>
#include <cmath>
#include <filesystem>
#include "arena.hpp"
#include "away.hpp"
#include "gguf.hpp"
#include "dense_formats.hpp"
#include "ternary_format.hpp"
#include "mixed_format.hpp"
#include "compact_format.hpp"
#include "kernels_wide.hpp"
#include "cpu_experts.hpp"
#include <atomic>
#include <chrono>
#include <exception>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <thread>

namespace b4a {

// Calls f.template operator()<Fmt>() for table-based formats. Returns false for anything else.
template <class Fn> bool with_fmt(uint32_t t, Fn&& f) {
    switch (t) {
        case 16: f.template operator()<Fmt::IQ2_XXS>(); return true; case 17: f.template operator()<Fmt::IQ2_XS>(); return true;
        case 22: f.template operator()<Fmt::IQ2_S>(); return true;   case 18: f.template operator()<Fmt::IQ3_XXS>(); return true;
        case 21: f.template operator()<Fmt::IQ3_S>(); return true;   case 29: f.template operator()<Fmt::IQ1_M>(); return true;
        case 146: f.template operator()<Fmt::PTQ1_S>(); return true;   default: return false;
    }
}

inline uint64_t hash64(const void* p, uint64_t n) {
    uint64_t h[4] = {1, 2, 3, 4}; auto* b = static_cast<const uint8_t*>(p); constexpr uint64_t M = 0x9E3779B97F4A7C15ull;
    auto mix = [](uint64_t h, uint64_t v) { h = (h ^ v) * M; return h ^ (h >> 32); };
    for (; n >= 32; n -= 32, b += 32) { uint64_t v[4]; std::memcpy(v, b, 32); for (int i = 0; i < 4; i++) h[i] = mix(h[i], v[i]); }
    for (; n; n--, b++) h[0] = mix(h[0], *b);
    return mix(mix(mix(h[0], h[1]), h[2]), h[3]);
}

template <class Fn> void parallel_for(int n, Fn&& f, int max_threads = 64) {
    int nt = std::max(1, std::min({n, max_threads, int(std::thread::hardware_concurrency()) - 4})); std::atomic<int> next{0}; std::exception_ptr err; std::mutex m;
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; t++) ts.emplace_back([&] { try { for (int i; (i = next++) < n;) f(i); } catch (...) { std::lock_guard g(m); if (!err) err = std::current_exception(); next = n; } });
    for (auto& t : ts) t.join(); if (err) std::rethrow_exception(err);
}

inline uint64_t ram_now() {
#ifdef _WIN32
    MEMORYSTATUSEX s{}; s.dwLength = sizeof s; GlobalMemoryStatusEx(&s); return s.ullAvailPhys;
#else
    return uint64_t(sysconf(_SC_AVPHYS_PAGES)) * uint64_t(sysconf(_SC_PAGESIZE));
#endif
}
// How much RAM the GPU may be given to read directly, all together: 26 GiB of 64. Once a kernel follows pointers, the driver keeps all of it at hand; with 30 GiB that
// worked, with 32 the driver was reset (diag_host).
inline uint64_t most_shared() {
#ifdef _WIN32
    MEMORYSTATUSEX m{}; m.dwLength = sizeof m; GlobalMemoryStatusEx(&m); return m.ullTotalPhys / 32 * 13;
#else
    return uint64_t(sysconf(_SC_PHYS_PAGES)) * uint64_t(sysconf(_SC_PAGESIZE)) / 32 * 13;
#endif
}
inline void check_shared(uint64_t experts, uint64_t cache) {  // cache: the part of the KV cache that is in RAM
    if (cache && experts + cache > most_shared()) throw BudgetError("a context this long puts " + fmt_gib(cache) + " of cache into system RAM, and the graphics card can safely use only " + fmt_gib(most_shared() - std::min(most_shared(), experts)) + " of it for that. Use a shorter context or a smaller cache format");
}
// --reserve-system-ram: GB that stay free for other programs when a model is loaded. The plans below leave about 5; what is asked for beyond that is taken off
// here, so that every one of them sees less.
inline int64_t ram_reserve_shift() { static const int64_t v = [] { const char* s = std::getenv("B4A_RESERVE_RAM"); if (!s || !*s) return int64_t(0); return int64_t((std::clamp(std::atof(s), 2.0, 1024.0) - 5) * double(GiB)); }(); return v; }
inline uint64_t free_ram() { const int64_t v = int64_t(ram_now()) - ram_reserve_shift(); return v > 0 ? uint64_t(v) : 0; }

// Part of a runtime block that fills up row by row, such as a KV cache. Until then experts can lodge in it.
struct Room { int part; uint64_t bytes, row; };
struct Lodger { int id; uint8_t* at; int until; };  // must leave before row `until` is written

// Copies n bytes, a multiple of 64, from RAM the GPU can read into VRAM, with a kernel on the engine's own queue. For memory that is used again for other data,
// such as places for experts, by kernels that are submitted without a recording: a copy queue (the copy engine) writes past the cache of the compute units,
// and then a kernel now and then still read some of the old data. Identical requests with a seed gave 4 different answers in 14; with this copy none in 15.
inline sycl::event copy_in(sycl::queue& q, uint8_t* to, const uint8_t* from, uint64_t n) {
    return q.parallel_for(sycl::nd_range<1>(((n + 1023) / 1024 + 15) / 16 * 16, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { namespace es = sycl::ext::intel::esimd; const size_t at = it.get_global_linear_id() * 1024; if (at >= n) return; const es::properties a{es::alignment<16>};
        if (at + 1024 <= n) { es::simd<uint32_t, 256> v;
#pragma unroll
            for (int i = 0; i < 4; i++) v.template select<64, 1>(i * 64) = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(from + at + i * 256), a);
#pragma unroll
            for (int i = 0; i < 4; i++) es::block_store<uint32_t, 64>(reinterpret_cast<uint32_t*>(to + at + i * 256), es::simd<uint32_t, 64>(v.template select<64, 1>(i * 64)), a); }
        else for (size_t i = at; i < n; i += 64) es::block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(to + i), es::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(from + i), a), a); });
}

struct LoadOptions {
    uint64_t reserve = 1 * GiB;       // VRAM left for the desktop and driver
    uint64_t limit = 0;               // cap on our VRAM use, 0 = all that is safe
    uint64_t runtime = 1 * GiB;       // KV cache, recurrent state and scratch
    std::vector<uint64_t> runtime_parts;  // if given, replaces runtime: separate blocks, each within one arena
    std::vector<Room> rooms;              // where in runtime_parts experts may lodge
    uint64_t extra_ram = 0;           // system RAM the engine will pin later (KV cache), counted before loading
    uint64_t ram_reserve = 4 * GiB;   // system RAM left for everything else
    std::string mtp;                  // a file with one extra draft layer (MTP), or empty
    int mtp_experts = 0;              // how many experts that layer has; 0: as many as the others
    std::string draft;                // a separate DFlash2 drafter, or empty; the engine loads it into the last of runtime_parts
    std::string profile;              // Q4EP expert usage counts; empty = no ranking
    uint64_t homes = 0;               // keep every expert in RAM too, if all together take no more than this: then experts can change places. 0 = only those not in VRAM.
                                      // Experts larger than this together are fetched before they run (Model::fetching), and at most this much of them is pinned
    bool trade = false;               // without such copies: let an expert in VRAM and one in RAM trade places, through a small place in VRAM (Model::trade)
};

struct DenseTensor { const Gguf* from = nullptr; const uint8_t* ptr = nullptr; uint32_t type = 0; std::vector<uint64_t> dims; uint64_t bytes = 0, hash = 0; uint8_t* home = nullptr; bool vram = true, packed = false, ternary = false, unpack = false, mixed = false, as_q8 = false; int half = 0; std::string src; uint64_t row0 = 0; };  // half: Qwen3-Next's ssm_ba holds two rows of beta, then two of alpha, for each key head; 1 takes beta, 2 alpha. unpack: stored as floats. src, row0: rows of a larger matrix in the file
struct ExpertLayer {
    int count = 0;  // experts in this layer
    uint32_t gu_type = 0, dn_type = 0; uint64_t gu_bytes = 0, dn_bytes = 0;  // one expert in the file
    uint64_t up_off = 0, dn_off = 0, end = 0, blob = 0;                      // one expert in memory
    bool folded = false;  // PTQ1_S: wants its inputs transformed (kernels_fold.hpp)
    std::vector<uint8_t> mix; std::vector<uint64_t> at; std::vector<uint32_t> down;  // Strata: every expert has a format of its own (compact::KINDS), and where it is in the file
    enum Kind { Raw, IQ, KQuant, Wide, Strata } kind = Raw;  // which kernels read it; Raw means none do yet
    const Gguf* from[3] = {}; uint64_t src[3] = {};  // file, and offsets in it of gate, up, down
    enum Tier : uint8_t { Pinned, Plain, File, Fixed }; std::vector<uint8_t> tier;  // when fetching: where each expert is kept. Fixed: only in VRAM, for good
    std::vector<uint8_t*> ptr; std::vector<uint8_t> vram; std::vector<uint64_t> hash;
    std::vector<uint8_t*> home;  // each expert's copy in RAM, if all have one (LoadOptions::homes)
};

class Model {
public:
    sycl::queue q; Gguf file; std::unique_ptr<Gguf> side; std::vector<std::unique_ptr<Gguf>> rest; VramArenas vram; int layers = 0, blocks = 0, experts = 0;  // blocks: layers, plus one for MTP
    // An expert's number is layer * experts + its place in the layer. The MTP layer comes last and may have more or fewer than the others (ExpertLayer::count).
    int layer_of(int id) const { return std::min(id / experts, layers); }
    int in_layer(int id) const { return id - layer_of(id) * experts; }
    size_t total() const { return blocks > layers ? size_t(layers) * experts + moe[layers].count : size_t(layers) * experts; }
    struct Named : std::map<std::string, DenseTensor> {  // says which one is missing
        DenseTensor& at(const std::string& n) { auto i = find(n); if (i == end()) throw std::runtime_error("the model has no tensor " + n); return i->second; } const DenseTensor& at(const std::string& n) const { return const_cast<Named*>(this)->at(n); } } dense; std::vector<ExpertLayer> moe;
    uint64_t size_of(int id) const { const auto& L = moe[layer_of(id)]; return L.mix.empty() ? L.blob : compact::expert_size(L.mix[in_layer(id)]); }  // in VRAM
    // What the pointer table holds for an expert at p: its format is in the lowest bits.
    uint8_t* tagged(int id, uint8_t* p) const { const auto& L = moe[layer_of(id)]; return L.mix.empty() || !p ? p : p + L.mix[in_layer(id)]; }
    std::vector<uint8_t*> runtime_ptrs; uint64_t runtime_bytes = 0;
    uint8_t** expert_table = nullptr; // device copy of every expert pointer, [layer * experts + expert]
    uint64_t dense_bytes = 0, hot_bytes = 0, cold_bytes = 0; int hot = 0, cold = 0;

    // The hottest experts that missed a permanent place, the ones that can stay longest first. Each keeps its copy in RAM,
    // so moving out is one pointer write. The queue is in order, so tokens already queued still see the old pointer.
    std::vector<Lodger> lodgers; size_t lodging = 0;
    void settle() {
        rows_now = 0; if (!experts || fetching) return;
        std::vector<uint8_t*> t; for (auto& L : moe) t.insert(t.end(), L.ptr.begin(), L.ptr.end()); for (size_t i = 0; i < t.size(); i++) t[i] = tagged(int(i), t[i]);
        for (; lodging < lodgers.size(); lodging++) { auto& g = lodgers[lodging]; q.memcpy(g.at, moe[layer_of(g.id)].ptr[in_layer(g.id)], moe[layer_of(g.id)].blob); }
        for (auto& g : lodgers) t[g.id] = tagged(g.id, g.at); q.memcpy(expert_table, t.data(), t.size() * sizeof(uint8_t*)).wait_and_throw();
    }
    // ---- Experts that are too large together for RAM the GPU can read. Every expert that runs is in VRAM: a few stay there for good, the other places are
    // for guests. The router's choice is read back in every layer, what is missing is copied in, and the guest used longest ago gives way. Behind that are pinned
    // RAM, ordinary RAM, and the file through the system's cache, for the experts used least by the profile.
    struct Guest { int id = -1; uint64_t used = 0; uint8_t* at = nullptr; uint64_t size = 0; int until = INT_MAX; };  // until: as for lodgers
    bool fetching = false; std::vector<Guest> guests; std::vector<int> guest_of; uint64_t clock_ = 0, asked = 0, fetched = 0, from_plain = 0, from_file = 0; double fetch_s = 0; int rows_now = 0; uint8_t* port = nullptr; uint8_t** port_ptr = nullptr; static constexpr int PORT = 80; uint64_t biggest = 0;
    std::unique_ptr<sycl::queue> cq; std::vector<std::unique_ptr<uint8_t[]>> plain_ram; 
    uint8_t* where(int id) const { if (!fetching) return moe[layer_of(id)].vram[in_layer(id)] ? moe[layer_of(id)].ptr[in_layer(id)] : nullptr; const auto& L = moe[layer_of(id)]; const int g = guest_of[id]; return L.tier[in_layer(id)] == ExpertLayer::Fixed ? L.ptr[in_layer(id)] : g >= 0 ? guests[g].at : nullptr; }
    // The experts that are only in the file are held in memory all the same, as pages of the file: those do not count against the limit on committed memory.
    // Windows' file cache alone let go of them. warm: its pages have been touched, so it can be packed from there.
    std::atomic<int> unlocked{0}; std::string rank_file; std::map<const Gguf*, const uint8_t*> maps; std::vector<std::atomic<uint8_t>> warm; void touch(const uint8_t* p, uint64_t n) { static std::atomic<uint32_t> sink{0}; uint32_t s = 0; for (uint64_t i = 0; i < n; i += 4096) s += p[i]; s += p[n - 1]; sink += s; }
    void hold_pages() {  // chooses which: the most used by the profile, as many as fit into the RAM that will be left
        warm = std::vector<std::atomic<uint8_t>>(total()); for (auto& L : moe) for (auto* f : L.from) if (!maps.count(f)) maps[f] = f->map(); for (auto& [f, p] : maps) if (!p) return; uint64_t plain = 0; for (auto& L : moe) for (auto x : L.tier) if (x == ExpertLayer::Plain) plain += L.blob;
        const uint64_t fr = free_ram(), later = plain + 2 * GiB; uint64_t room = fr > later ? fr - later : 0; int n = 0, only = 0; for (auto& L : moe) for (auto x : L.tier) only += x == ExpertLayer::File; for (int id : hot_order(rank_file)) if (const int l = layer_of(id); moe[l].tier[in_layer(id)] == ExpertLayer::File && room >= raw_expert_bytes(l)) { room -= raw_expert_bytes(l); warm[id] = 1; n++; }
        std::fprintf(stderr, "[experts] %d of those only in the file are held as its pages, %d have no place in RAM\n", n, std::max(0, only - n));
    }
    std::atomic<double> lift_read{0}, lift_pack{0}; std::atomic<int> lift_n{0};
    void lift(int id, uint8_t* to) {  // an expert that is not in pinned RAM, into it
        const int l = layer_of(id), e = in_layer(id); const auto& L = moe[l]; if (L.tier[e] == ExpertLayer::Plain) { std::memcpy(to, L.home[e], L.blob); return; }
        const double t0 = secs(); if (warm[id]) { const uint8_t* m[3]; for (int i = 0; i < 3; i++) m[i] = maps.at(L.from[i]) + L.src[i] + uint64_t(e) * (i < 2 ? L.gu_bytes : L.dn_bytes); build_one(l, m[0], m[1], m[2], to); lift_pack = lift_pack + (secs() - t0); lift_n++; return; }
        thread_local std::vector<uint8_t> raw; raw.resize(raw_expert_bytes(l)); for (int i = 0; i < 3; i++) { const uint64_t n = i < 2 ? L.gu_bytes : L.dn_bytes; L.from[i]->read(L.src[i] + uint64_t(e) * n, raw.data() + i * L.gu_bytes, n); } const double t1 = secs(); build_one(l, raw.data(), raw.data() + L.gu_bytes, raw.data() + 2 * L.gu_bytes, to); lift_read = lift_read + (t1 - t0); lift_pack = lift_pack + (secs() - t1); lift_n++;
    }
    sycl::event bring_in(uint8_t* to, const uint8_t* from, uint64_t n) { static const bool engine = [] { const char* s = std::getenv("B4A_COPY"); return s && *s == '0'; }(); return engine ? cq->memcpy(to, from, n) : copy_in(q, to, from, n); }  // B4A_COPY=0: the copy engine, to show the fault
    // From ordinary RAM the driver copies by itself. Threads that carry an expert to pinned RAM first, for a kernel to fetch, took 1.6 times as long (bench_bring), and what is copied this way
    // does not count against the RAM the GPU can reach (diag_import). B4A_DIRECT=0: the old way.
    bool direct = [] { const char* s = std::getenv("B4A_DIRECT"); return !s || *s != '0'; }(); bool straight(int id) const { return direct && moe[layer_of(id)].tier[in_layer(id)] == ExpertLayer::Plain; }
    // Pinned RAM changes hands, too: an expert read from the file takes the place of the pinned one used longest ago, and is copied to the GPU from there.
    std::vector<uint64_t> seen; std::vector<int> pinned_ids; uint64_t kept_n = 0;  // when each expert was last chosen; which ones are pinned
    int give_way(uint64_t size) {  // an entry of pinned_ids whose expert was not chosen in this call
        int best = -1; for (int i = 0; i < int(pinned_ids.size()); i++) { const int id = pinned_ids[i]; if (moe[layer_of(id)].blob == size && seen[id] != clock_ && (best < 0 || seen[id] < seen[pinned_ids[best]])) best = i; } return best;
    }
    // Brings the experts a pass is about to use in layer l. No kernel that uses experts may still be running.
    void invite(int l, const int* ids, int n) {
        const double t0 = secs(); auto& L = moe[l]; int in[PORT], to[PORT], k = 0; clock_++; asked += n; for (int i = 0; i < n; i++) if (ids[i] >= 0 && ids[i] < L.count) seen[l * experts + ids[i]] = clock_;
        for (int i = 0; i < n; i++) { const int e = ids[i], id = l * experts + e; if (e < 0 || e >= L.count) throw std::runtime_error("the router chose expert " + std::to_string(e)); if (L.tier[e] == ExpertLayer::Fixed) continue; if (const int g = guest_of[id]; g >= 0) { guests[g].used = clock_; continue; }
            int best = -1; for (int j = 0; j < int(guests.size()); j++) { auto& v = guests[j]; if (v.size >= L.blob && v.until >= rows_now && v.used != clock_ && (best < 0 || v.used < guests[best].used)) best = j; } if (best < 0) throw std::runtime_error("too few places in VRAM for the experts of one pass");
            Guest& v = guests[best]; if (v.id >= 0) guest_of[v.id] = -1; v.id = id; v.used = clock_; guest_of[id] = best; in[k] = e; to[k++] = best; }
        if (!k) return; std::vector<sycl::event> come; std::vector<int> slow; for (int i = 0; i < k; i++) if (L.tier[in[i]] == ExpertLayer::Pinned) come.push_back(bring_in(guests[to[i]].at, L.home[in[i]], L.blob)); else if (straight(l * experts + in[i])) { come.push_back(q.memcpy(guests[to[i]].at, L.home[in[i]], L.blob)); from_plain++; } else slow.push_back(i);
        std::vector<int> away; for (size_t x = 0; x < slow.size();) if (const int e = in[slow[x]]; L.tier[e] == ExpertLayer::File) { away.push_back(slow[x]); slow.erase(slow.begin() + x); } else x++;
        if (!away.empty()) { from_file += away.size(); std::vector<uint8_t*> at(away.size()); std::vector<int> stay(away.size());
            for (size_t x = 0; x < away.size(); x++) { const int g = stay[x] = give_way(L.blob); if (g < 0) { at[x] = port + size_t(away[x]) * biggest; continue; } const int was = pinned_ids[g]; auto& O = moe[layer_of(was)]; at[x] = O.home[in_layer(was)]; O.home[in_layer(was)] = nullptr; O.tier[in_layer(was)] = ExpertLayer::File; pinned_ids[g] = l * experts + in[away[x]]; }
            auto up = [&](int x) { lift(l * experts + in[away[x]], at[x]); }; if (away.size() == 1) up(0); else parallel_for(int(away.size()), up, 8);
            for (size_t x = 0; x < away.size(); x++) { const int e = in[away[x]]; if (stay[x] >= 0) { L.home[e] = at[x]; L.tier[e] = ExpertLayer::Pinned; kept_n++; } come.push_back(bring_in(guests[to[away[x]]].at, at[x], L.blob)); } }
        if (!slow.empty()) { auto up = [&](int x) { lift(l * experts + in[slow[x]], port + size_t(slow[x]) * biggest); }; if (slow.size() < 3) for (int x = 0; x < int(slow.size()); x++) up(x); else parallel_for(int(slow.size()), up, 6); for (int i : slow) { come.push_back(bring_in(guests[to[i]].at, port + size_t(i) * biggest, L.blob)); from_plain++; } }
        for (int i = 0; i < k; i++) { port_ptr[i] = guests[to[i]].at; q.memcpy(expert_table + size_t(l) * experts + in[i], port_ptr + i, 8); } q.ext_oneapi_submit_barrier(come); fetched += k; fetch_s += secs() - t0;
    }
    // ---- The same with the CPU computing what is not in VRAM, instead of bringing it in for one use. After a pass, the experts used most of late move into VRAM.
    std::vector<float> heat; std::vector<uint32_t> heat_at; uint32_t tokens = 0; std::vector<int> missed; uint64_t computed = 0, moved_in = 0; double cpu_s = 0, move_s = 0;
    float warmth(int id) const { return heat[id] * std::exp2(-float(tokens - heat_at[id]) / 64); }
    // Splits a layer's choices: what is in VRAM the kernels find in the table; the rest comes back as work for the CPU, in the order of the experts.
    // send: percent of the missing experts that cross the bus meanwhile and run on the GPU, those used most of late. They keep their place, so that the next
    // tokens find them there. The caller submits the layer's kernels right after this.
    int send = [] { const char* s = std::getenv("B4A_SPLIT"); return s ? std::clamp(std::atoi(s), 0, 100) : 12; }();
    void split(int l, const int* ids, const float* share, int T, int U, std::vector<cpu::Expert>& ex, std::vector<cpu::Use>& uses) {
        auto& L = moe[l]; clock_++; asked += T * U; ex.clear(); uses.clear(); int list[PORT], k = 0; for (int i = 0; i < T * U; i++) { const int e = ids[i], id = l * experts + e; if (e < 0 || e >= L.count) throw std::runtime_error("the router chose expert " + std::to_string(e)); seen[id] = clock_; heat[id] = warmth(id) + 1; heat_at[id] = tokens;
            if (L.tier[e] == ExpertLayer::Fixed) continue; if (const int g = guest_of[id]; g >= 0) { guests[g].used = clock_; continue; } int j = 0; while (j < k && list[j] != e) j++; if (j == k) list[k++] = e; }
        if (const int most = (k * send + 50) / 100; most > 0) { int order[PORT], n = 0; for (int j = 0; j < k; j++) if (L.tier[list[j]] == ExpertLayer::Pinned) order[n++] = list[j]; std::sort(order, order + n, [&](int a, int b) { return heat[l * experts + a] > heat[l * experts + b]; }); int p = 0;
            for (int i = 0; i < std::min(n, most); i++) { const int e = order[i], id = l * experts + e; int best = -1; for (int j = 0; j < int(guests.size()); j++) { auto& v = guests[j]; if (v.size >= L.blob && v.until >= rows_now && v.used != clock_ && (best < 0 || v.used < guests[best].used)) best = j; } if (best < 0) break;
                Guest& v = guests[best]; if (v.id >= 0) { guest_of[v.id] = -1; port_ptr[p] = nullptr; q.memcpy(expert_table + v.id, port_ptr + p++, 8); } v.id = id; v.used = clock_; guest_of[id] = best; bring_in(v.at, L.home[e], L.blob); port_ptr[p] = v.at; q.memcpy(expert_table + id, port_ptr + p++, 8); moved_in++; list[std::find(list, list + k, e) - list] = list[k - 1]; k--; } std::sort(list, list + k); }
        for (int j = 0; j < k; j++) missed.push_back(l * experts + list[j]);
        const size_t gu16 = L.up_off / (ff / 16), dn16 = (L.end - L.dn_off) / (embd / 16); std::vector<int> cold; for (int j = 0; j < k; j++) { const int e = list[j], id = l * experts + e; if (L.tier[e] == ExpertLayer::File && !(!warm.empty() && warm[id])) cold.push_back(e); }
        if (!cold.empty()) { std::vector<uint8_t*> at; std::vector<int> stay; for (size_t x = 0; x < cold.size(); x++) { const int g = give_way(L.blob); stay.push_back(g); if (g < 0) { at.push_back(port + x * biggest); continue; } const int was = pinned_ids[g]; auto& O = moe[layer_of(was)]; at.push_back(O.home[in_layer(was)]); O.home[in_layer(was)] = nullptr; O.tier[in_layer(was)] = ExpertLayer::File; pinned_ids[g] = l * experts + cold[x]; }
            parallel_for(int(cold.size()), [&](int x) { lift(l * experts + cold[x], at[x]); }, 8); from_file += cold.size(); for (size_t x = 0; x < cold.size(); x++) { L.home[cold[x]] = at[x]; if (stay[x] >= 0) L.tier[cold[x]] = ExpertLayer::Pinned; } }
        for (int j = 0; j < k; j++) { const int e = list[j]; cpu::Expert x; x.gu = L.gu_type; x.dn = L.dn_type; if (const uint8_t* h = L.home[e]) x = {h, h + L.up_off, h + L.dn_off, gu16, dn16, L.gu_type, L.dn_type}; else { const uint8_t* m[3]; for (int i = 0; i < 3; i++) m[i] = maps.at(L.from[i]) + L.src[i] + uint64_t(e) * (i < 2 ? L.gu_bytes : L.dn_bytes); x = {m[0], m[1], m[2], 0, 0, L.gu_type, L.dn_type}; }
            ex.push_back(x); for (int i = 0; i < T * U; i++) if (ids[i] == e) { uses.push_back({j, i / U, share[i]}); computed++; } }
        for (int e : cold) if (L.tier[e] == ExpertLayer::File) L.home[e] = nullptr;  // was only in the port
    }
    int moves_most = [] { const char* s = std::getenv("B4A_SWAPS"); return s ? std::clamp(std::atoi(s), 0, 80) : 8; }();
    void move_in(int n) {  // between passes, the queue is idle. n: tokens of the last pass
        if (missed.empty()) { tokens += n; return; } const double t0 = secs(); std::sort(missed.begin(), missed.end()); missed.erase(std::unique(missed.begin(), missed.end()), missed.end()); std::sort(missed.begin(), missed.end(), [&](int a, int b) { return warmth(a) > warmth(b); }); const int most = std::min({moves_most * std::max(1, (n + 1) / 2), PORT, int(missed.size())});
        std::vector<std::pair<float, int>> weak; for (int j = 0; j < int(guests.size()); j++) if (guests[j].until >= rows_now) weak.push_back({guests[j].id < 0 ? -1.0f : warmth(guests[j].id), j}); const size_t w = std::min<size_t>(weak.size(), size_t(most) * 4); std::partial_sort(weak.begin(), weak.begin() + w, weak.end());
        std::vector<std::pair<int, int>> go; size_t v = 0; for (int i = 0; i < most && v < w; i++) { const int id = missed[i]; const auto& L = moe[layer_of(id)]; if (guest_of[id] >= 0) continue; size_t x = v; while (x < w && guests[weak[x].second].size < L.blob) x++; if (x == w) continue; if (warmth(id) <= weak[x].first * 1.1f + 0.2f) break; std::swap(weak[x], weak[v]); go.push_back({id, weak[v++].second}); }
        std::vector<const uint8_t*> from(go.size()); std::vector<int> slow; for (int i = 0; i < int(go.size()); i++) { const int id = go[i].first; auto& L = moe[layer_of(id)]; if (L.tier[in_layer(id)] == ExpertLayer::Pinned || straight(id)) from[i] = L.home[in_layer(id)]; else { from[i] = port + size_t(i) * biggest; slow.push_back(i); } }
        parallel_for(int(slow.size()), [&](int x) { lift(go[slow[x]].first, port + size_t(slow[x]) * biggest); }, 10); size_t p = 0;
        for (size_t i = 0; i < go.size(); i++) { auto [id, g] = go[i]; Guest& G = guests[g]; if (G.id >= 0) { guest_of[G.id] = -1; port_ptr[p] = nullptr; q.memcpy(expert_table + G.id, port_ptr + p++, 8); } G.id = id; G.used = ++clock_; guest_of[id] = g; if (straight(id)) q.memcpy(G.at, from[i], moe[layer_of(id)].blob); else bring_in(G.at, from[i], moe[layer_of(id)].blob); port_ptr[p] = G.at; q.memcpy(expert_table + id, port_ptr + p++, 8); }
        moved_in += go.size(); missed.clear(); tokens += n; move_s += secs() - t0;
    }
    void make_room(int rows) { if (fetching) { if (rows > rows_now) { rows_now = rows; for (auto& g : guests) if (g.until < rows && g.id >= 0) { guest_of[g.id] = -1; q.fill(expert_table + g.id, static_cast<uint8_t*>(nullptr), 1); g.id = -1; } } return; } while (lodging && lodgers[lodging - 1].until < rows) { const int id = lodgers[--lodging].id; q.fill(expert_table + id, tagged(id, moe[layer_of(id)].ptr[in_layer(id)]), 1); } }

    Model(sycl::queue queue, const std::string& path, const LoadOptions& o) : q(queue), file(path), side(o.mtp.empty() ? nullptr : new Gguf(o.mtp)), vram(queue, o.reserve, o.limit) {
        if (const int64_t n = file.ints.count("split.count") ? file.ints.at("split.count") : 1; n > 1) if (const size_t p = path.rfind("-00001-of-"); p != std::string::npos) for (int i = 2; i <= n; i++) { char s[16]; std::snprintf(s, sizeof s, "-%05d-of-", i); const std::string other = path.substr(0, p) + s + path.substr(p + 10); if (std::filesystem::exists(other)) rest.push_back(std::make_unique<Gguf>(other)); }
        try { o_mtp_experts = o.mtp_experts; describe(); place(o); fill(); if (trade) for (auto& L : moe) { L.home.assign(L.count, nullptr); for (int e = 0; e < L.count; e++) if (!L.vram[e]) L.home[e] = L.ptr[e]; } } catch (...) { release_host(); throw; }
    }
    ~Model() { try { if (cq) cq->wait(); q.wait(); } catch (...) {} release_host(); }
    Model(const Model&) = delete; Model& operator=(const Model&) = delete;

    std::map<int, std::vector<float>> signs; std::set<std::string> folded;  // ternary models: sign flips by width, and the matrices that want transformed inputs
    // The expert `in` takes the place of `out` in VRAM, and `out` its place in RAM. Both have the same size. The queue is in order.
    uint8_t* trade = nullptr; void trade_places(int in, int out) { auto &I = moe[layer_of(in)], &O = moe[layer_of(out)]; const int i = in_layer(in), o = in_layer(out); uint8_t *at = O.ptr[o], *home = I.home[i];
        q.memcpy(trade, at, O.blob); q.memcpy(at, home, I.blob); q.memcpy(home, trade, O.blob); I.ptr[i] = at; I.vram[i] = 1; I.home[i] = nullptr; O.ptr[o] = O.home[o] = home; O.vram[o] = 0; }
    double read_s = 0, pack_s = 0;
    static double secs() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

    uint64_t raw_expert_bytes(int l) const { return 2 * moe[l].gu_bytes + moe[l].dn_bytes; }
    template <class T> T* pin(size_t n) { return reinterpret_cast<T*>(host(n * sizeof(T))); }  // system RAM the GPU can read, freed with the model

    // One expert exactly as the file stores it: [gate | up | down].
    void read_expert(int l, int e, uint8_t* dst) const { const auto& L = moe[l]; for (int i = 0; i < 3; i++) { uint64_t n = i < 2 ? L.gu_bytes : L.dn_bytes; L.from[i]->read(L.src[i] + e * n, dst + i * L.gu_bytes, n); } }

    // One expert in the layout the kernels read. layer: that layer's whole gate, up and down tensors, back to back.
    void build_expert(int l, int e, uint8_t* dst, const uint8_t* layer) const { const auto& L = moe[l]; const uint64_t g = L.gu_bytes * L.count; const uint8_t* gate = layer + e * L.gu_bytes; build_one(l, gate, gate + g, layer + 2 * g + e * L.dn_bytes, dst); }
    void build_one(int l, const uint8_t* gate, const uint8_t* up, const uint8_t* down, uint8_t* dst) const {
        const auto& L = moe[l];
        if (L.kind == ExpertLayer::Wide) { const int U = embd / 256;
            with_mfmt(L.gu_type, [&]<MFmt F> { const size_t rb = size_t(U) * MTr<F>::src; std::memset(dst, 0, 2 * L.up_off); for (int r = 0; r < ff; r++) for (int u = 0; u < U; u++) { const size_t to = (size_t(r / 16) * U + u) * m_unit<F>(), at = r * rb + size_t(u) * MTr<F>::src; m_pack<F>(gate + at, dst + to, r % 16); m_pack<F>(up + at, dst + L.up_off + to, r % 16); } });
            wide::with_down(L.dn_type, [&]<wide::Down D> { wide::pack_down<D>(down, dst + L.dn_off, embd, ff); });
        } else if (L.kind == ExpertLayer::IQ) {
            with_fmt(L.gu_type, [&]<Fmt F> { const size_t rb = row_bytes<F>(2048), fb = file_bytes<F>(2048); for (int r = 0; r < 512; r++) { repack_row<F>(gate + r * fb, dst + r * rb, 2048); repack_row<F>(up + r * fb, dst + L.up_off + r * rb, 2048); } });
            with_fmt(L.dn_type, [&]<Fmt F> { const size_t rb = row_bytes<F>(512), fb = file_bytes<F>(512); for (int r = 0; r < 2048; r++) repack_row<F>(down + r * fb, dst + L.dn_off + r * rb, 512); });
        } else if (L.kind == ExpertLayer::KQuant) {
            with_dfmt(L.gu_type, [&]<DFmt F> { pack_matrix<F>(gate, dst, 0, 512, 2048); pack_matrix<F>(up, dst + L.up_off, 0, 512, 2048); });
            with_dfmt(L.dn_type, [&]<DFmt F> { pack_matrix<F>(down, dst + L.dn_off, 0, 2048, 512); });
        } else { std::memcpy(dst, gate, L.gu_bytes); std::memcpy(dst + L.up_off, up, L.gu_bytes); std::memcpy(dst + L.dn_off, down, L.dn_bytes); }
        std::memset(dst + L.end, 0, L.blob - L.end);
    }

    // Reads everything back from where it lives now and compares it with what was loaded. Returns mismatches.
    int verify() {
        int bad = 0; uint64_t big = 0; for (auto& [n, t] : dense) big = std::max(big, t.bytes);
        for (auto& L : moe) big = std::max(big, L.blob * L.count);
        std::vector<uint8_t> b(big);
        for (auto& [n, t] : dense) { q.memcpy(b.data(), t.home ? t.home : t.ptr, t.bytes).wait_and_throw(); if (hash64(b.data(), t.bytes) != t.hash) { printf("[verify] MISMATCH %s\n", n.c_str()); bad++; } }
        for (int l = 0; l < blocks; l++) { auto& L = moe[l];
            for (int e = 0; e < L.count; e++) if (L.vram[e]) q.memcpy(b.data() + e * L.blob, L.ptr[e], size_of(l * experts + e));
            q.wait_and_throw(); std::atomic<int> m{0};
            parallel_for(L.count, [&](int e) { if (hash64(L.vram[e] ? b.data() + e * L.blob : L.ptr[e], size_of(l * experts + e)) != L.hash[e]) m++; });
            if (m) { printf("[verify] MISMATCH in %d experts of layer %d\n", int(m), l); bad += m; } }
        return bad;
    }

private:
    int o_mtp_experts = 0, embd = 2048, ff = 512; bool wide_ = false; std::map<std::string, std::string> tails;  // of the experts; and matrices that get another one's rows after their own
    bool plain = false, hyper = false;  // a dense model with ordinary weights, or a Qwen4 one: their matrices go to kernels_mixed.hpp
    std::vector<uint8_t*> host_; std::map<std::string, Slot> dense_slot_;
    void release_host() { for (auto* p : host_) sycl::free(p, q); host_.clear(); if (expert_table) sycl::free(expert_table, q); expert_table = nullptr; }
    uint8_t* host(uint64_t n) { auto* p = sycl::aligned_alloc_host<uint8_t>(4096, n, q); if (!p) throw BudgetError("could not pin " + fmt_gib(n) + " of system RAM"); host_.push_back(p); return p; }

    void describe() {
        layers = int(file.arch_int("block_count", 0) - file.arch_int("nextn_predict_layers", 0));  // the MTP layer is unused: we draft with DFlash2
        experts = int(file.arch_int("expert_count", 0));
        if (!experts) { if (file.ints.count("prism.hadamard.version")) describe_ternary(); else { if (layers <= 0 || side) throw std::runtime_error(file.path + ": not a model this engine supports"); plain = true; blocks = layers; moe.resize(blocks); } return; }
        hyper = file.strs.at("general.architecture") == "qwen4exp"; embd = int(file.arch_int("embedding_length", 0)); ff = int(file.arch_int("expert_feed_forward_length", 0)); wide_ = hyper && embd == 2560 && ff == 640;
        if (layers <= 0 || (!wide_ && (embd != 2048 || ff != 512))) throw std::runtime_error(file.path + ": not a model this engine supports (needs experts of 2048 x 512, or of 2560 x 640 for Qwen4)");
        blocks = layers + (side ? 1 : 0); moe.resize(blocks);
        if (side) { const std::string b = "blk." + std::to_string(layers) + ".nextn.eh_proj.weight"; if (side->arch_int("block_count", 0) != layers + 1 || side->arch_int("expert_count", 0) != (o_mtp_experts ? o_mtp_experts : experts) || !side->has(b)) throw std::runtime_error(side->path + ": not an MTP layer for this model"); }
        for (int l = 0; l < blocks; l++) {
            if (l < layers && !file.strata_experts.empty()) { auto& L = moe[l]; L.count = experts; L.kind = ExpertLayer::Strata; L.folded = true; L.mix.resize(experts); L.at.resize(experts); L.down.resize(experts); L.from[0] = &file; L.ptr.assign(experts, nullptr); L.vram.assign(experts, 0); L.hash.assign(experts, 0);
                for (int i = 0; i < experts; i++) { const StrataExpert& x = file.strata_experts[size_t(l) * experts + i]; if (x.id >= experts || L.at[x.id]) throw std::runtime_error(file.path + ": a damaged list of experts"); const int k = compact::kind_of(x); size_t dn = 0, all = 0; compact::with_kind(k, [&]<MFmt A, MFmt B> { dn = compact::down_at<A>(); all = 2048 * 2 * MTr<B>::src; }); if (x.down < dn || x.bytes < x.down + all) throw std::runtime_error(file.path + ": an expert of an unexpected size");
                    L.mix[x.id] = uint8_t(k); L.at[x.id] = file.strata_bodies + x.offset; L.down[x.id] = x.down; L.blob = std::max<uint64_t>(L.blob, compact::expert_size(k)); } continue; }
            auto& L = moe[l]; L.count = l < layers || !o_mtp_experts ? experts : o_mtp_experts; const Gguf& file = l < layers ? this->file : *side; std::string b = "blk." + std::to_string(l) + ".ffn_"; const Tensor* t[3]; for (int i = 0; i < 3; i++) { const std::string n = b + (i == 0 ? "gate" : i == 1 ? "up" : "down") + "_exps.weight"; L.from[i] = &file; if (l < layers && !file.has(n)) for (auto& r : rest) if (r->has(n)) L.from[i] = r.get(); t[i] = &L.from[i]->at(n); }
            for (int i = 0; i < 3; i++) { const std::vector<uint64_t> want = {uint64_t(i < 2 ? embd : ff), uint64_t(i < 2 ? ff : embd), uint64_t(L.count)}; if (t[i]->dims != want) throw std::runtime_error(file.path + ": unexpected expert shape in layer " + std::to_string(l)); L.src[i] = t[i]->offset; }
            if (t[0]->type != t[1]->type) throw std::runtime_error(file.path + ": gate and up formats differ in layer " + std::to_string(l));
            if ((t[0]->type == 146) != (t[2]->type == 146)) throw std::runtime_error(file.path + ": only some experts of layer " + std::to_string(l) + " are ternary");
            if (t[0]->type == 146) { L.folded = true; if (signs.empty()) describe_folds(); for (const char* n : {"gate_exps.weight", "up_exps.weight", "down_exps.weight"}) if (&file != &this->file || !folded.count(b + n)) throw std::runtime_error(file.path + ": " + b + n + " has no transform"); }
            L.gu_type = t[0]->type; L.dn_type = t[2]->type; L.gu_bytes = t[0]->bytes / L.count; L.dn_bytes = t[2]->bytes / L.count;
            uint64_t gu = L.gu_bytes, dn = L.dn_bytes; auto iq = []<Fmt F> {};
            if (wide_) { if (!with_mfmt(L.gu_type, [&]<MFmt F> { gu = m_bytes<F>(ff, embd); }) || !wide::with_down(L.dn_type, [&]<wide::Down D> { dn = wide::down_bytes<D>(embd, ff); })) throw std::runtime_error(file.path + ": no kernels for the expert formats of layer " + std::to_string(l)); L.kind = ExpertLayer::Wide; }
            else if (with_fmt(L.gu_type, iq) && with_fmt(L.dn_type, iq)) { L.kind = ExpertLayer::IQ; with_fmt(L.gu_type, [&]<Fmt F> { gu = 512 * row_bytes<F>(2048); }); with_fmt(L.dn_type, [&]<Fmt F> { dn = 2048 * row_bytes<F>(512); }); }
            else if (dense_supported(L.gu_type, 2048, 512) && dense_supported(L.dn_type, 512, 2048)) { L.kind = ExpertLayer::KQuant;
                with_dfmt(L.gu_type, [&]<DFmt F> { gu = 512 * unit_bytes<F>(2048); }); with_dfmt(L.dn_type, [&]<DFmt F> { dn = 2048 * unit_bytes<F>(512); }); }
            L.up_off = gu; L.dn_off = 2 * gu; L.end = L.dn_off + dn; L.blob = (L.end + 63) & ~uint64_t(63);
            L.ptr.assign(L.count, nullptr); L.vram.assign(L.count, 0); L.hash.assign(L.count, 0);
        }
    }

    void read_signs() {
        auto &sw = file.int_arrays["prism.hadamard.sign_widths"], &sv = file.int_arrays["prism.hadamard.sign_values"]; size_t at = 0; for (int64_t w : sw) { if (w <= 0 || at + size_t(w) > sv.size()) throw std::runtime_error(file.path + ": bad sign table"); auto& s = signs[int(w)]; for (int64_t i = 0; i < w; i++) s.push_back(float(sv[at++])); }
        for (auto& n : file.str_arrays["prism.hadamard.weight_names"]) folded.insert(n);
    }
    // Pack-of-Pups: only the experts are ternary, with a transform of 512 values and the signs after it.
    void describe_folds() {
        auto str = [&](const char* k) { auto i = file.strs.find(std::string("prism.hadamard.") + k); return i == file.strs.end() ? std::string() : i->second; }; auto num = [&](const char* k) { auto i = file.ints.find(std::string("prism.hadamard.") + k); return i == file.ints.end() ? int64_t(0) : i->second; };
        if (num("version") != 1 || num("block_size") != 512 || str("transform") != "normalized-sylvester-walsh-hadamard" || str("axis") != "input-last-dimension" || str("sign_mode") != "explicit-post") throw std::runtime_error(file.path + ": an unknown kind of Hadamard transform");
        read_signs(); if (signs[2048].size() != 2048 || signs[512].size() != 512) throw std::runtime_error(file.path + ": no signs for its experts"); for (auto& n : folded) if (n.find("_exps.") == std::string::npos) throw std::runtime_error(n + ": transformed, but not an expert");
    }

    // A dense model with ternary weights: no experts at all.
    void describe_ternary() {
        if (layers <= 0 || side || file.arch_int("embedding_length", 0) != 5120 || file.arch_int("feed_forward_length", 0) != 17408 || !file.int_arrays.count("prism.hadamard.sign_values")) throw std::runtime_error(file.path + ": not a model this engine supports");
        auto str = [&](const char* k) { auto i = file.strs.find(std::string("prism.hadamard.") + k); return i == file.strs.end() ? std::string() : i->second; }; auto num = [&](const char* k) { auto i = file.ints.find(std::string("prism.hadamard.") + k); return i == file.ints.end() ? int64_t(0) : i->second; };
        if (num("version") != 1 || num("block_size") != 1024 || str("transform") != "normalized-sylvester-walsh-hadamard" || str("axis") != "input-last-dimension" || str("sign_mode") != "explicit" || !num("gdn_v_grouped")) throw std::runtime_error(file.path + ": an unknown kind of Hadamard transform");
        if (file.str_arrays["prism.hadamard.inverse_weight_names"] != std::vector<std::string>{"token_embd.weight"}) throw std::runtime_error(file.path + ": unexpected transformed tables");
        read_signs(); blocks = layers; moe.resize(blocks);
    }

public:
    static uint64_t free_commit() {
#ifdef _WIN32
        MEMORYSTATUSEX m{}; m.dwLength = sizeof m; GlobalMemoryStatusEx(&m); const uint64_t shift = uint64_t(std::max<int64_t>(0, ram_reserve_shift())); return m.ullAvailPageFile > shift ? m.ullAvailPageFile - shift : 0;
#else
        return ~uint64_t(0) / 2;
#endif
    }
private:
    std::vector<int> hot_order(const std::string& profile) const {
        std::vector<int> ord(total()); std::iota(ord.begin(), ord.end(), 0);
        if (profile.empty() && !file.strata_experts.empty()) { auto key = [&](int a) { return layer_of(a) < layers ? moe[layer_of(a)].at[in_layer(a)] : 0; }; std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return key(a) < key(b); }); return ord; }  // the file has the most used ones first
        if (profile.empty()) { std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return (layer_of(a) < layers) * (1 + in_layer(a)) < (layer_of(b) < layers) * (1 + in_layer(b)); }); return ord; }  // same share of every layer
        FILE* f = fopen(profile.c_str(), "rb"); uint32_t magic = 0; std::vector<uint32_t> c(size_t(layers) * experts);
        bool ok = f && fread(&magic, 4, 1, f) == 1 && magic == 0x50453451u && fread(c.data(), 4, c.size(), f) == c.size() && fgetc(f) == EOF; if (f) fclose(f);
        if (!ok) throw std::runtime_error(profile + ": not an expert profile for this model's shape");
        c.resize(ord.size(), ~0u);  // the MTP layer runs several times per pass: its experts come first
        // Value per byte: a smaller expert with the same usage saves more transfers per GiB of VRAM.
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return double(c[a]) / double(moe[layer_of(a)].blob) > double(c[b]) / double(moe[layer_of(b)].blob); });
        return ord;
    }

public:
    // A dense model that does not fit: the feed-forward matrices of these layers stay in RAM, and take turns in one place in VRAM. See spill.hpp.
    std::vector<Away> away; uint8_t* away_slot = nullptr; int away_places = 1;
    void aim_away(int layer, uint8_t* at) { for (auto& a : away) if (a.layer == layer) for (int i = 0; i < 3; i++) dense.at(away_name(layer, i)).ptr = at + a.at[i]; }
private:
    static std::string away_name(int l, int part) { return "blk." + std::to_string(l) + (part == 0 ? ".ffn_gate.weight" : part == 1 ? ".ffn_up.weight" : ".ffn_down.weight"); }
    void put(const std::string& n, const DenseTensor& d) {
        for (auto& a : away) for (int i = 0; i < 3; i++) if (n == away_name(a.layer, i)) { a.at[i] = a.size; a.type[i] = d.as_q8 ? 8 : d.type; a.size += (d.bytes + 4095) / 4096 * 4096; return; }
        dense_slot_[n] = vram.plan(d.bytes, "dense tensor " + n); dense_bytes += d.bytes;
    }
    void place(const LoadOptions& o) {
        if (experts) { place_with(o, 0); return; }
        const auto empty = vram.snapshot(); const char* s = std::getenv("B4A_SPILL"); const int most = blocks, least = s && *s ? std::clamp(std::atoi(s), 0, most) : 0;  // B4A_SPILL=N: at least N layers, for tests
        for (int k = least;; k = std::max(k + 1, 2)) try { place_with(o, k); return; } catch (FitError&) { if (k >= most) throw; vram.restore(empty); dense.clear(); dense_slot_.clear(); tails.clear(); dense_bytes = runtime_bytes = 0; }  // 1 would gain nothing: the shared place is as large
    }
    void place_with(const LoadOptions& o, int k) {
        away.clear(); for (int l : spread_out(k, blocks, [&](int l) { return file.has(away_name(l, 0)); })) away.push_back({l});
        std::vector<Slot> rt; for (uint64_t b : o.runtime_parts.empty() ? std::vector<uint64_t>{o.runtime} : o.runtime_parts) { rt.push_back(vram.plan(b, "runtime memory")); runtime_bytes += b; } uint64_t ram = 0;
        std::vector<const Gguf*> all{&file, side.get()}; for (auto& r : rest) all.push_back(r.get());
        for (const Gguf* f : all) if (f) for (auto& [n, t] : f->tensors) {
            if (n.find("_exps.") != std::string::npos || n == "per_layer_token_embd.weight") continue;  // the n-gram table stays on disk (ngram.hpp)
            const bool block = n.rfind("blk.", 0) == 0; if (f != side.get() ? block && std::stoi(n.substr(4)) >= layers : !block || std::stoi(n.substr(4)) != layers) continue;  // the side file may be the model itself
            DenseTensor d; d.from = f; d.type = t.type; d.dims = t.dims; d.bytes = t.bytes; d.vram = n != "token_embd.weight";  // one row per token: read it from RAM
            if (wide_ && n.ends_with("_inject.weight") && !n.ends_with("_down_inject.weight")) continue;  // joins the matrix before it, below
            if (experts && !plain && !hyper && n.ends_with("ssm_ba.weight")) { for (int h : {1, 2}) { DenseTensor p = d; p.src = n; p.half = h; p.dims[1] /= 2; const std::string name = n.substr(0, n.size() - 13) + (h == 1 ? "ssm_beta.weight" : "ssm_alpha.weight"); if (!dense_supported(p.type, p.dims[0], p.dims[1])) throw std::runtime_error(n + ": no kernel for this format"); p.packed = true; with_dfmt(p.type, [&]<DFmt F> { p.bytes = packed_bytes<F>(p.dims[1], int(p.dims[0])); }); put(name, p); dense[name] = std::move(p); } continue; }
            if (d.vram && (wide_ ? d.type != 0 && (d.dims.size() == 1 || n.ends_with("ffn_gate_inp.weight")) : experts && !plain && !hyper && d.type == 30 && d.dims.size() == 1)) { DenseTensor p = d; p.src = n; p.unpack = true; if (p.dims.size() == 1) p.dims.push_back(1); p.bytes = p.dims[0] * p.dims[1] * 4; dense_slot_[n] = vram.plan(p.bytes, "dense tensor " + n); dense_bytes += p.bytes; dense[n] = std::move(p); continue; }
            const bool small = hyper && n.find("ple_conv1d") != std::string::npos; if ((plain || hyper) && d.vram && (d.type != 0 || (hyper && (n.ends_with("_down_inject.weight") || n.ends_with("ssm_beta_alpha.weight")))) && d.dims.size() == 2 && (d.dims[0] % 256 == 0 || small || wide_)) {  // floats among the matrices become Q8_0; some files keep two matrices as one
                auto add = [&](const std::string& name, uint64_t row0, uint64_t rows) { DenseTensor p = d; p.src = n; p.row0 = row0; p.dims[1] = rows;
                    if (small || name.find("ssm_alpha") != std::string::npos || name.find("ssm_beta") != std::string::npos) { p.unpack = true; p.bytes = p.dims[0] * rows * 4; }
                    else { p.mixed = true; const uint64_t K = p.dims[0] = (p.dims[0] + 255) / 256 * 256; if (K != d.dims[0] || !with_mfmt(p.type, [&]<MFmt F> { p.bytes = m_bytes<F>(rows, int(K)); })) { p.as_q8 = true; p.bytes = m_bytes<MFmt::Q8_0>(rows, int(K)); } }
                    put(name, p); dense[name] = std::move(p); };
                const size_t dot = n.rfind('.', n.size() - 8) + 1; const std::string at = n.substr(0, dot), what = n.substr(dot); const uint64_t qkv = uint64_t(2 * file.arch_int("ssm.group_count", 0) + file.arch_int("ssm.time_step_rank", 0)) * uint64_t(file.arch_int("ssm.state_size", 0)), half = d.dims[1] / 2;
                if (what == "attn_qkv_gate.weight") { if (!qkv || qkv >= d.dims[1]) throw std::runtime_error(n + ": unexpected shape"); add(at + "attn_qkv.weight", 0, qkv); add(at + "attn_gate.weight", qkv, d.dims[1] - qkv); }
                else if (const std::string gates = n.size() > 12 && n.ends_with("_down.weight") ? n.substr(0, n.size() - 12) + "_inject.weight" : ""; wide_ && f->has(gates)) { const Tensor& g = f->at(gates); if (g.type != t.type || g.dims.size() != 2 || g.dims[0] != t.dims[0]) throw std::runtime_error(gates + ": unexpected shape"); const std::string joined = n.substr(0, n.size() - 7) + "_inject.weight"; tails[joined] = gates; add(joined, 0, d.dims[1] + g.dims[1]); }
                else if (what == "ssm_beta_alpha.weight") { add(at + "ssm_beta.weight", 0, half); add(at + "ssm_alpha.weight", half, half); } else add(n, 0, d.dims[1]); continue; }
            if (tern_type(d.type) && d.vram) {  // matrices that want transformed inputs stay ternary; the two small ones that do not become floats
                if (folded.count(n)) { if (d.dims.size() != 2 || !tern_width(d.dims[0]) || d.dims[1] % 16) throw std::runtime_error(n + ": no ternary kernel for this shape"); d.ternary = true; d.bytes = tern_bytes(d.dims[1], int(d.dims[0])); }
                else { if (d.bytes > 4 * MiB) throw std::runtime_error(n + ": a ternary matrix without its transform"); d.unpack = true; d.bytes = d.dims[0] * d.dims[1] * 4; } }
            else if (folded.count(n) && d.vram) throw std::runtime_error(n + ": transformed, but not ternary");
            if (d.vram && d.dims.size() == 2 && !experts) ; else if (d.vram && d.dims.size() == 2 && dense_supported(d.type, d.dims[0], d.dims[1])) { d.packed = true; with_dfmt(d.type, [&]<DFmt F> { d.bytes = packed_bytes<F>(d.dims[1], int(d.dims[0])); }); }
            if (d.vram) put(n, d); else ram += d.bytes;
            dense[n] = std::move(d);
        }
        std::vector<std::pair<int, Slot>> hot_slots; std::vector<uint64_t> cold_count(blocks, 0); uint64_t all_bytes = 0; for (size_t i = 0; i < total(); i++) all_bytes += size_of(int(i)); for (auto& L : moe) biggest = std::max(biggest, L.blob); const uint64_t side_bytes = blocks > layers ? moe[layers].blob * moe[layers].count : 0;  /* the MTP layer stays in VRAM */ fetching = o.homes && all_bytes - side_bytes > o.homes; /* a smaller model (the Coder) is no faster with the CPU: its experts move after each token instead */ Slot between{}; if (o.trade && !fetching) between = vram.plan(biggest, "the place where experts trade"); int spare = 0; std::vector<Slot> spares; if (fetching) for (; spare < 96; spare++) if (auto s = vram.try_plan(biggest)) spares.push_back(*s); else break;  // places any expert fits in
        const uint64_t room = o.extra_ram ? most_shared() - std::min(most_shared(), o.extra_ram + ram) : o.homes, homes_max = std::min(o.homes, room); if (fetching && o.extra_ram) check_shared(8 * GiB, o.extra_ram);  // cache in RAM takes the place of experts the GPU can read there
        const auto order = hot_order(rank_file = o.profile); std::vector<uint64_t> top; for (auto& r : o.rooms) top.push_back(r.bytes);
        struct Plan { int id, room; uint64_t at; int until; }; std::vector<Plan> plans;
        for (int id : order) { auto& L = moe[layer_of(id)]; const uint64_t size = size_of(id); auto s = vram.try_plan(size);
            if (s) { L.vram[in_layer(id)] = 1; hot_slots.push_back({id, *s}); hot++; hot_bytes += size; } else { cold_count[layer_of(id)]++; cold++; cold_bytes += L.blob;
                int best = -1; uint64_t row = 0; for (int i = 0; i < int(o.rooms.size()); i++) if (top[i] >= L.blob) { const uint64_t r = (top[i] - L.blob) / o.rooms[i].row; if (r > row) { row = r; best = i; } }  // the room it can keep longest
                if (best >= 0) { top[best] = (top[best] - L.blob) & ~uint64_t(63); plans.push_back({id, best, top[best], int(top[best] / o.rooms[best].row)}); } } }
        std::stable_sort(plans.begin(), plans.end(), [](auto& a, auto& b) { return a.until > b.until; });
        if (fetching) {
            for (auto& L : moe) L.tier.assign(L.count, ExpertLayer::File), L.home.assign(L.count, nullptr);
            uint64_t kept = 0, own = 0; const uint64_t extra = PORT * biggest + 1 * GiB, taken = vram.planned() + homes_max + extra + o.extra_ram + ram + 4 * GiB, commit = free_commit(), fr = free_ram(), most = std::min(commit > taken ? commit - taken : 0, fr > homes_max + extra + o.extra_ram + ram + o.ram_reserve ? fr - (homes_max + extra + o.extra_ram + ram + o.ram_reserve) : 0);
            if (fr < extra + o.extra_ram + ram + o.ram_reserve + 8 * GiB || commit < taken - homes_max) throw BudgetError("too little system RAM is free: " + fmt_gib(fr));
            // Those that stay in VRAM for good need no copy in RAM: as many as it takes for all others to have one, so that nothing is read from the drive again
            // and again. Fewer leaves more places to guests, and fetches less from RAM. B4A_FIXED: percent of the places.
            const char* fs = std::getenv("B4A_FIXED"); const uint64_t used_ram = std::min<uint64_t>(homes_max, fr) + most + extra + o.extra_ram + ram + 5 * GiB + 768 * MiB, pages = fr > used_ram ? fr - used_ram : 0, covered = std::min<uint64_t>(homes_max, fr) + most + pages; size_t fixed = 0; uint64_t fixed_bytes = 0;
            if (fs) fixed = hot_slots.size() * size_t(std::clamp(std::atoi(fs), 0, 90)) / 100; else while (fixed < hot_slots.size() * 7 / 10 && all_bytes > covered + fixed_bytes) fixed_bytes += moe[layer_of(hot_slots[fixed++].first)].blob;
            size_t mtp = 0; while (mtp < hot_slots.size() && hot_slots[mtp].first >= layers * experts) mtp++; if (mtp < total() - size_t(layers) * experts) throw BudgetError("too little VRAM for the experts of the MTP layer"); fixed = std::max(fixed, mtp);  // they come first, and run without a look at what is there
            std::vector<uint8_t> is_fixed(total()); for (size_t i = 0; i < fixed; i++) is_fixed[hot_slots[i].first] = 1; const uint64_t pinned = std::min(homes_max, fr - (extra + o.extra_ram + ram + o.ram_reserve));
            for (int id : order) { auto& L = moe[layer_of(id)]; auto& t = L.tier[in_layer(id)]; if (is_fixed[id]) t = ExpertLayer::Fixed; else if (kept + L.blob <= pinned) { t = ExpertLayer::Pinned; kept += L.blob; } else if (own + L.blob <= most) { t = ExpertLayer::Plain; own += L.blob; } }
            ram += kept + own; std::stable_sort(plans.begin(), plans.end(), [](auto& a, auto& b) { return a.until > b.until; }); vram.commit(); for (auto& s : rt) runtime_ptrs.push_back(vram.ptr(s)); for (auto& [n, s] : dense_slot_) dense[n].ptr = vram.ptr(s); for (auto& [n, d] : dense) if (!d.vram) d.ptr = host(d.bytes);
            guest_of.assign(total(), -1); auto guest = [&](int id, uint8_t* at, uint64_t size, int until) { if (id >= 0) guest_of[id] = int(guests.size()); guests.push_back({id, 0, at, size, until}); };
            for (size_t i = 0; i < hot_slots.size(); i++) { auto& [id, s] = hot_slots[i]; auto& L = moe[layer_of(id)]; if (i < fixed) { L.ptr[in_layer(id)] = vram.ptr(s); L.vram[in_layer(id)] = 1; } else { L.vram[in_layer(id)] = 0; guest(id, vram.ptr(s), L.blob, INT_MAX); } } for (auto& s : spares) guest(-1, vram.ptr(s), biggest, INT_MAX);
            for (auto& g : plans) if (guest_of[g.id] < 0 && !is_fixed[g.id]) guest(g.id, runtime_ptrs[o.rooms[g.room].part] + g.at, moe[layer_of(g.id)].blob, g.until);
            for (int l = 0; l < blocks; l++) { auto& L = moe[l]; size_t a = 0, b = 0; for (auto t : L.tier) a += t == ExpertLayer::Pinned, b += t == ExpertLayer::Plain; uint8_t *p = a ? host(a * L.blob) : nullptr, *o2 = nullptr; if (b) { plain_ram.push_back(std::make_unique_for_overwrite<uint8_t[]>(b * L.blob + 64)); o2 = reinterpret_cast<uint8_t*>((uintptr_t(plain_ram.back().get()) + 63) & ~uintptr_t(63)); }
                for (int e = 0; e < L.count; e++) if (L.tier[e] == ExpertLayer::Pinned) { L.home[e] = p; p += L.blob; } else if (L.tier[e] == ExpertLayer::Plain) { L.home[e] = o2; o2 += L.blob; } }
            clock_ = guests.size(); for (size_t i = 0; i < guests.size(); i++) guests[i].used = guests[i].id >= 0 ? clock_ - i : 0;  // the most used by the profile leave last
            seen.assign(total(), 0); for (size_t i = 0; i < order.size(); i++) { seen[order[i]] = order.size() - i; if (moe[layer_of(order[i])].tier[in_layer(order[i])] == ExpertLayer::Pinned) pinned_ids.push_back(order[i]); } clock_ = std::max<uint64_t>(clock_, order.size());
            port = host(PORT * biggest); port_ptr = reinterpret_cast<uint8_t**>(host(2 * PORT * 8)); heat.assign(total(), 0); heat_at.assign(heat.size(), 0); for (size_t i = 0; i < order.size(); i++) heat[order[i]] = 4.0f * float(order.size() - i) / float(order.size()); cq = std::make_unique<sycl::queue>(q.get_context(), q.get_device(), sycl::property::queue::in_order{}); int n[4] = {}; for (auto& L : moe) for (auto t : L.tier) n[t]++;
            std::fprintf(stderr, "[experts] %.1f GiB in all: %d stay in VRAM, %d places there for guests, %d in pinned RAM, %d in ordinary RAM, %d only in the file\n", all_bytes / double(GiB), n[3], int(guests.size()), n[0], n[1], n[2]); return;
        }
        const bool homes = o.homes && hot && cold && (blocks == layers || std::count(moe[layers].vram.begin(), moe[layers].vram.end(), 1) == moe[layers].count) && hot_bytes - side_bytes + cold_bytes <= homes_max && ram + cold_bytes + hot_bytes - side_bytes + o.extra_ram + o.ram_reserve <= free_ram(); if (homes) ram += hot_bytes - side_bytes;
        Slot slot{}; if (!away.empty()) { uint64_t most = 0; for (auto& a : away) { most = std::max<uint64_t>(most, a.size); ram += a.size; } away_places = places_for(int(away.size())); slot = vram.plan(most * away_places, "the place for layers from RAM"); dense_bytes += most * away_places; }
        check_shared(ram + cold_bytes, o.extra_ram); ram += cold_bytes + o.extra_ram; if (uint64_t fr = free_ram(); ram + o.ram_reserve > fr) throw BudgetError("needs " + fmt_gib(ram) + " of system RAM, but only " + fmt_gib(fr) + " is free and " + fmt_gib(o.ram_reserve) + " is reserved");

        vram.commit();  // from here on nothing else is allocated in VRAM except the small pointer table
        for (auto& s : rt) runtime_ptrs.push_back(vram.ptr(s));
        for (auto& g : plans) lodgers.push_back({g.id, runtime_ptrs[o.rooms[g.room].part] + g.at, g.until});
        for (auto& [n, s] : dense_slot_) dense[n].ptr = vram.ptr(s);
        if (!away.empty()) { away_slot = vram.ptr(slot); for (auto& a : away) { a.home = host(a.size); for (int i = 0; i < 3; i++) { auto& d = dense.at(away_name(a.layer, i)); d.home = a.home + a.at[i]; d.ptr = away_slot + a.at[i]; } } }
        for (auto& [n, d] : dense) if (!d.vram) d.ptr = host(d.bytes);
        for (auto& [id, s] : hot_slots) moe[layer_of(id)].ptr[in_layer(id)] = vram.ptr(s);
        if (o.trade && hot && cold && !homes) trade = vram.ptr(between);
        if (homes) for (int l = 0; l < layers; l++) { auto& L = moe[l]; uint8_t* p = host(L.count * L.blob); L.home.resize(L.count); for (int e = 0; e < L.count; e++, p += L.blob) { L.home[e] = p; if (!L.vram[e]) L.ptr[e] = p; } }
        else for (int l = 0; l < blocks; l++) if (cold_count[l]) { uint8_t* p = host(cold_count[l] * moe[l].blob); for (int e = 0; e < moe[l].count; e++) if (!moe[l].vram[e]) { moe[l].ptr[e] = p; p += moe[l].blob; } }
    }

    // Large reads from a few threads. Many small reads were 5x slower from a cold disk.
    void read_bulk(const Gguf& f, uint64_t off, uint8_t* dst, uint64_t bytes) {
        constexpr uint64_t C = 8 * MiB; double t = secs();
        parallel_for(int((bytes + C - 1) / C), [&](int i) { uint64_t o = uint64_t(i) * C; f.read(off + o, dst + o, std::min(C, bytes - o)); }, 8); read_s += secs() - t;
    }

    void fill() {
        auto in_vram = [&](int l, int e) { return fetching ? where(l * experts + e) != nullptr : moe[l].vram[e] != 0; };
        uint64_t stage = 64 * MiB; for (auto& [n, d] : dense) stage = std::max(stage, d.bytes); for (int l = 0; l < blocks && experts; l++) { size_t n = 0; for (int e = 0; e < moe[l].count; e++) n += in_vram(l, e); stage = std::max(stage, moe[l].blob * (fetching ? n : size_t(moe[l].count))); }
        // Two pinned staging buffers: one uploads while the CPU fills the other. Freed when loading ends.
        struct Stage { sycl::queue q; uint8_t* p[2] = {}; ~Stage() { try { q.wait(); } catch (...) {} for (auto* x : p) if (x) sycl::free(x, q); } } st{q};
        for (auto& p : st.p) if (!(p = sycl::malloc_host<uint8_t>(stage, q))) throw BudgetError("could not pin staging memory");
        sycl::event busy[2]; int k = 0; std::vector<uint8_t> raw;
        for (auto& [n, d] : dense) {
            const Gguf& f = *d.from; const Tensor& t = f.at(d.src.empty() ? n : d.src); busy[k].wait(); uint8_t* b = d.home ? d.home : d.vram ? st.p[k] : const_cast<uint8_t*>(d.ptr);
            if (d.half) { raw.resize(t.bytes); read_bulk(f, t.offset, raw.data(), t.bytes); const double s = secs(); const size_t N = d.dims[1], rb = t.bytes / t.dims[1], per = N / size_t(file.arch_int("ssm.group_count", 16)); std::vector<uint8_t> own(N * rb); for (size_t r = 0; r < N; r++) std::memcpy(own.data() + r * rb, raw.data() + (r / per * 2 * per + (d.half - 1) * per + r % per) * rb, rb); std::memset(b, 0, d.bytes);
                with_dfmt(d.type, [&]<DFmt F> { const int K = int(d.dims[0]); pack_matrix<F>(own.data(), b, 0, N / rows_per_unit<F>(K), K); }); pack_s += secs() - s; }
            else if (!d.src.empty()) { const int K = int(d.dims[0]), N = int(d.dims[1]), U = K / 256; const size_t rb = t.bytes / (t.dims.size() > 1 ? t.dims[1] : 1); raw.resize(rb * N); const std::string& whole = d.src; const int real = int(t.dims[0]); auto tail = tails.find(n); const size_t own = tail == tails.end() ? raw.size() : rb * t.dims[1]; if (f.made.count(whole)) compact::make_rows(f, whole, d.row0, uint64_t(N), raw.data(), [](int k, auto&& g, int most) { parallel_for(k, g, most); }); else read_bulk(f, t.offset + d.row0 * rb, raw.data(), own); if (own < raw.size()) read_bulk(f, f.at(tail->second).offset, raw.data() + own, raw.size() - own); const double s = secs();
                if (d.unpack) { parallel_for(N, [&](int r) { any_row(d.type, raw.data() + r * rb, K, reinterpret_cast<float*>(b) + size_t(r) * K); }); d.type = 0; }
                else { if (d.as_q8) { std::vector<uint8_t> q8(size_t(N) * K / 32 * 34); parallel_for(N, [&](int r) { std::vector<float> x(K); any_row(d.type, raw.data() + r * rb, real, x.data()); to_q8(x.data(), K, q8.data() + size_t(r) * K / 32 * 34); }); raw.swap(q8); d.type = 8; }
                    std::memset(b, 0, d.bytes); const size_t row = raw.size() / N; with_mfmt(d.type, [&]<MFmt F> { parallel_for((N + 63) / 64, [&](int g) { for (int r = g * 64; r < std::min(N, g * 64 + 64); r++) for (int u = 0; u < U; u++) m_pack<F>(raw.data() + r * row + u * (row / U), b + (size_t(r / 16) * U + u) * m_unit<F>(), r % 16); }); }); } pack_s += secs() - s; }
            else if (d.ternary || d.unpack) { raw.resize(t.bytes); read_bulk(f, t.offset, raw.data(), t.bytes); const double s = secs(); const int K = int(d.dims[0]), N = int(d.dims[1]); const size_t rb = t.bytes / N;
                with_tfmt(d.type, [&]<TFmt F> { if (d.ternary) parallel_for(64, [&](int i) { for (int g = int(int64_t(N / 16) * i / 64); g < int(int64_t(N / 16) * (i + 1) / 64); g++) tern_pack<F>(raw.data() + size_t(g) * 16 * rb, b + size_t(g) * tern_group(K), K); });
                    else for (int r = 0; r < N; r++) tern_row<F>(raw.data() + r * rb, K, reinterpret_cast<float*>(b) + size_t(r) * K); }); if (d.unpack) d.type = 0; pack_s += secs() - s; }
            else if (f.made.count(n)) { const double s = secs(); compact::make_rows(f, n, 0, t.dims.size() > 1 ? t.dims[1] : f.made.at(n).width == t.dims[0] ? 1 : t.dims[0], b, [](int k, auto&& g, int most) { parallel_for(k, g, most); }); pack_s += secs() - s; }
            else if (!d.packed) read_bulk(f, t.offset, b, t.bytes);
            else { raw.resize(t.bytes); read_bulk(f, t.offset, raw.data(), t.bytes); double s = secs(); std::memset(b, 0, d.bytes);
                with_dfmt(d.type, [&]<DFmt F> { const int K = int(d.dims[0]); const size_t u = d.dims[1] / rows_per_unit<F>(K); parallel_for(64, [&](int i) { pack_matrix<F>(raw.data(), b, u * i / 64, u * (i + 1) / 64, K); }); }); pack_s += secs() - s; }
            d.hash = hash64(b, d.bytes); if (d.vram && !d.home) { busy[k] = q.memcpy(const_cast<uint8_t*>(d.ptr), b, d.bytes); k ^= 1; }
        }
        if (!file.strata_experts.empty()) {  // in the order of the file, a buffer full at a time
            std::vector<int> ids(size_t(layers) * experts); std::iota(ids.begin(), ids.end(), 0); auto from = [&](int id) { return moe[id / experts].at[id % experts]; }; std::sort(ids.begin(), ids.end(), [&](int a, int b) { return from(a) < from(b); }); auto ends = [&](int id) { auto& L = moe[id / experts]; const int e = id % experts; uint64_t n = 0; compact::with_kind(L.mix[e], [&]<MFmt A, MFmt B> { n = L.down[e] + 2048 * 2 * MTr<B>::src; }); return from(id) + n; };
            for (size_t i = 0; i < ids.size();) { size_t j = i, used = 0; std::vector<size_t> to; while (j < ids.size() && used + size_of(ids[j]) <= stage && ends(ids[j]) - from(ids[i]) <= 256 * MiB) { to.push_back(used); used += size_of(ids[j++]); } if (j == i) throw std::runtime_error("the staging memory is too small for an expert"); raw.resize(ends(ids[j - 1]) - from(ids[i])); read_bulk(file, from(ids[i]), raw.data(), raw.size());
                busy[k].wait(); const double t = secs(); parallel_for(int(j - i), [&](int x) { const int id = ids[i + x], e = id % experts; auto& L = moe[id / experts]; uint8_t* b = L.vram[e] ? st.p[k] + to[x] : L.ptr[e]; compact::pack_expert(L.mix[e], raw.data() + (from(id) - from(ids[i])), L.down[e], b); L.hash[e] = hash64(b, size_of(id)); }); pack_s += secs() - t;
                for (size_t x = i; x < j; x++) { auto& L = moe[ids[x] / experts]; if (const int e = ids[x] % experts; L.vram[e]) busy[k] = q.memcpy(L.ptr[e], st.p[k] + to[x - i], size_of(ids[x])); } k ^= 1; i = j; } }
        for (int l = 0; l < blocks; l++) { auto& L = moe[l]; if (L.kind == ExpertLayer::Strata) continue; const uint64_t g = L.gu_bytes * L.count; raw.resize(2 * g + L.dn_bytes * L.count);
            read_bulk(*L.from[0], L.src[0], raw.data(), g); read_bulk(*L.from[1], L.src[1], raw.data() + g, g); read_bulk(*L.from[2], L.src[2], raw.data() + 2 * g, L.dn_bytes * L.count);
            if (fetching) { if (warm.empty()) hold_pages(); std::vector<int> mine; for (int e = 0; e < L.count; e++) if (warm[size_t(l) * experts + e]) mine.push_back(e);  // just read, so that these pages are still in the file cache
                parallel_for(int(mine.size()), [&](int x) { for (int i = 0; i < 3; i++) { const uint64_t n = i < 2 ? L.gu_bytes : L.dn_bytes; if (!L.from[i]->hold(maps.at(L.from[i]), L.src[i] + uint64_t(mine[x]) * n, n)) unlocked++; } }, 4);
                std::vector<int> up(L.count, -1); int n = 0; for (int e = 0; e < L.count; e++) if (in_vram(l, e)) up[e] = n++; busy[k].wait(); double t = secs();
                parallel_for(L.count, [&](int e) { uint8_t *h = L.home[e], *s = up[e] >= 0 ? st.p[k] + size_t(up[e]) * L.blob : nullptr; if (!h && !s) return; build_expert(l, e, h ? h : s, raw.data()); if (h && s) std::memcpy(s, h, L.blob); }); pack_s += secs() - t;
                for (int e = 0; e < L.count; e++) if (up[e] >= 0) busy[k] = q.memcpy(where(l * experts + e), st.p[k] + size_t(up[e]) * L.blob, L.blob); k ^= 1; continue; }
            busy[k].wait(); double t = secs();
            parallel_for(L.count, [&](int e) { uint8_t* b = !L.home.empty() ? L.home[e] : L.vram[e] ? st.p[k] + e * L.blob : L.ptr[e]; build_expert(l, e, b, raw.data()); L.hash[e] = hash64(b, L.blob); }); pack_s += secs() - t;
            for (int e = 0; e < L.count; e++) if (L.vram[e]) busy[k] = q.memcpy(L.ptr[e], L.home.empty() ? st.p[k] + e * L.blob : L.home[e], L.blob);
            k ^= 1;
        }
        if (!experts) { q.wait_and_throw(); return; }
        expert_table = sycl::malloc_device<uint8_t*>(total(), q); if (!expert_table) throw BudgetError("could not allocate the expert pointer table");
        if (fetching) { std::vector<uint8_t*> t(total()); for (size_t i = 0; i < t.size(); i++) t[i] = where(int(i)); q.memcpy(expert_table, t.data(), t.size() * 8).wait_and_throw();
            return; }
        std::vector<uint8_t*> table(total()); for (size_t i = 0; i < table.size(); i++) table[i] = tagged(int(i), moe[layer_of(int(i))].ptr[in_layer(int(i))]); q.memcpy(expert_table, table.data(), table.size() * sizeof(uint8_t*));
        q.wait_and_throw();
    }
};
} // namespace b4a
