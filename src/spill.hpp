// Dense models that do not quite fit in VRAM. The feed-forward matrices of some layers (gate, up and down: most of a layer) stay in pinned RAM. The layers are spread
// evenly over the model, and take turns in one shared place in VRAM. The CPU computes some of them itself (cpu_ffn.hpp), from the same copy in RAM, and while it does
// the card receives the matrices of the next one. The context always stays in VRAM.
#pragma once
#include "arena.hpp"
#include "away.hpp"
#include "kernels_mixed.hpp"
#include "cpu_ffn.hpp"  // last: it brings in the Windows headers
#include <algorithm>
#include <cstdlib>
#include <functional>
#include <memory>
#include <vector>

namespace b4a {
template <int E, int FF> class Spill {
public:
    static bool computable(const Away& a) { return cpu::ffn_type(a.type[0]) && cpu::ffn_type(a.type[1]) && cpu::ffn_type(a.type[2]); }
    std::vector<Away> v; uint8_t* slot = nullptr; int places = 1;  // the place in VRAM, and for how many layers at once
    std::function<void(int, uint8_t*)> aim;  // set by the engine: the matrices of v[j] are now at this address
    size_t slot_size() const { size_t n = 0; for (auto& a : v) n = std::max(n, a.size); return n; }
    uint64_t bytes() const { uint64_t n = 0; for (auto& a : v) n += a.size; return n; }
    int find(int layer) const { for (int j = 0; j < int(v.size()); j++) if (v[j].layer == layer) return j; return -1; }

    // After loading: measures a copy and the CPU, and chooses how many layers the CPU computes in passes of 1, 4, 8 and 16 tokens.
    void begin(sycl::queue& q_) {
        if (v.empty()) return; if (!aim) throw std::logic_error("spill: no aim"); q = q_; cq.emplace(q->get_context(), q->get_device(), sycl::property::queue::in_order{}); x = sycl::malloc_host<int8_t>(size_t(16) * E, *q); d = sycl::malloc_host<float>(size_t(16) * E / 128, *q); y = sycl::malloc_host<float>(size_t(16) * E, *q); if (!x || !d || !y) throw BudgetError("could not pin memory for the layers in RAM");
        cq->memcpy(slot, v[0].home, v[0].size).wait(); double t = now(); for (int i = 0; i < 2; i++) for (auto& a : v) if (&a - &v[0] < 4) cq->memcpy(slot, a.home, a.size).wait(); copy_s = (now() - t) / (2 * std::min<size_t>(4, v.size())); step = slot_size(); in.assign(places, -1); used.assign(places, {}); came.assign(places, {}); for (auto& w : spot) w.assign(v.size(), 0); for (auto& m : mine) m.assign(v.size(), 0); settle();
        const char *s = std::getenv("B4A_SPILL_CPU"), *th = std::getenv("B4A_CPU_THREADS"); const int forced = s && *s ? std::atoi(s) : -1; int able = 0, first = -1; for (int j = 0; j < int(v.size()); j++) if (computable(v[j])) { able++; if (first < 0) first = j; }
        if (forced == 0 || !able || cpu::isa() == cpu::Isa::None || (forced < 0 && v.size() < 12)) return;
        pool = std::make_unique<cpu::Pool>(std::clamp(th ? std::atoi(th) : cpu::fast_cores().empty() ? std::min(12, int(std::thread::hardware_concurrency())) : int(cpu::fast_cores().size()), 1, 64)); cpu::use_fast_cores(); std::memset(x, 1, size_t(16) * E); std::fill(d, d + size_t(16) * E / 128, 0.01f);
        pool->awake(true); for (int i = 0; i < 4; i++) { compute(first, SIZES[i]); double best = 1e9; for (int r = 0; r < 3; r++) { t = now(); compute(first, SIZES[i]); best = std::min(best, now() - t); } cpu_s[i] = best + 0.0003; } pool->awake(false);
        // The card never copies while it computes: src/bench_overlap.cpp. But it can copy while the CPU computes: as many layers each time as there are places. Layers that all have a place just stay.
        for (int i = 0; i < 4; i++) { double least = 1e9; for (int c = 0; c <= able; c++) { const int n = int(v.size()) - c, copies = n > places ? n : 0, by = std::min(copies, c * places); const double z = std::max(c * cpu_s[i], by * copy_s) + (copies - by) * copy_s;
                if (z < least - 1e-4) least = z, on_cpu[i] = c; } if (forced > 0) on_cpu[i] = std::min(forced, able); }
        for (int i = 0; i < 4; i++) choose(i, on_cpu[i]);
        // The estimate leaves out that copies and the CPU share the RAM's speed and the chip its power. So the first passes of each size try it, half of it and no help, and the fastest stays: the CPU only if it saves 5%, since it rounds a little differently. With a few layers it never did. Not with several places: the recordings fit one plan only.
        if (forced < 0 && places == 1) for (int i = 0; i < 4; i++) if (on_cpu[i]) { plans[i] = {0, on_cpu[i]}; if (on_cpu[i] > 1) plans[i].push_back(on_cpu[i] / 2); took[i].assign(plans[i].size(), 1e9); }
    }
    void end() { if (cq) try { cq->wait(); } catch (...) {} for (void* p : {static_cast<void*>(x), static_cast<void*>(d), static_cast<void*>(y)}) if (p) sycl::free(p, *q); x = nullptr; d = y = nullptr; pool.reset(); cq.reset(); }

    // A pass of T tokens (1, 4, 8 or 16) made of recordings: before(j) submits what comes before layer j's feed-forward half, with j = v.size() for the rest;
    // half(j, e) submits that half, to start after e, and returns its event. in: its rounded input, out: its result.
    template <class In, class Before, class Half> void pass(int T, const In& in_, float* out, Before&& before, Half&& half) {
        const int k = int(v.size()), s = kind(T); const bool trying = !plans[s].empty(); const size_t turn = trying ? tries[s] % plans[s].size() : 0; if (trying) { choose(s, plans[s][turn]); q->wait(); } const double t0 = now(); struct Up { cpu::Pool* p; ~Up() { if (p) p->awake(false); } } up{on_cpu[s] ? pool.get() : nullptr};
        // Brings the next layers that are to be copied, each to its place, as long as that has none that comes before them.
        auto ahead = [&](int j, int most) { std::vector<char> taken(places, 0); for (int i = 1; i <= k && most > 0; i++) { const int n = (j + i) % k; if (by_cpu(s, n)) continue; const int at = spot[s][n]; if (taken[at]) break; taken[at] = 1; most--; if (in[at] != n) bring(n, at); } };
        for (int j = 0; j < k; j++) { before(j);
            bool here = false; if constexpr (std::is_same_v<In, ActM>) if (by_cpu(s, j)) { here = true; const size_t g = size_t(T + 7) / 8; q->memcpy(x, in_.q, g * 8 * E); sycl::event e = q->memcpy(d, in_.d, g * (E / 16) * 4); q->ext_oneapi_prod(); if (up.p) up.p->awake(true); e.wait(); ahead(j, places); compute(j, T); q->memcpy(out, y, size_t(T) * E * 4); }
            if (!here) { const int at = spot[s][j]; if (in[at] != j) bring(j, at); used[at] = half(j, came[at]); } }
        before(k);
        if (trying) { q->wait(); if (tries[s] >= int(plans[s].size())) took[s][turn] = std::min(took[s][turn], now() - t0);  // the first round only warms up
            if (++tries[s] == 4 * int(plans[s].size())) { const size_t best = std::min_element(took[s].begin(), took[s].end()) - took[s].begin(); choose(s, took[s][best] < 0.95 * took[s][0] ? plans[s][best] : 0); plans[s].clear(); } }
    }
    // For batches, whose kernels are submitted one by one: copied on their own queue, or they might read what the card still had cached of the last matrices.
    void bring_now(sycl::queue& q_, int j) { aim(j, slot); if (in[0] == j) return; came[0].wait(); used[0] = q_.memcpy(slot, v[j].home, v[j].size); came[0] = used[0]; in[0] = j; }
    // Where the matrices of v[j] will be in passes of T tokens: tells the engine, before it records its half.
    void aim_for(int T, int j) { aim(j, slot + size_t(spot[kind(T)][j]) * step); }
    std::string about() const { if (v.empty()) return ""; char s[340]; snprintf(s, sizeof s, " | %zu layers' feed-forward parts (%.2f GiB) in RAM, %d places for them in VRAM, %.1f ms to copy one, computed by the CPU in passes of 1, 4, 8, 16: %d %d %d %d (%.1f, %.1f, %.1f, %.1f ms each)", v.size(), gib(bytes()), places, copy_s * 1e3, on_cpu[0], on_cpu[1], on_cpu[2], on_cpu[3], cpu_s[0] * 1e3, cpu_s[1] * 1e3, cpu_s[2] * 1e3, cpu_s[3] * 1e3); return s; }

private:
    static constexpr int SIZES[4] = {1, 4, 8, 16}; std::optional<sycl::queue> q, cq; std::vector<int> in, spot[4]; std::vector<sycl::event> came, used; size_t step = 0; double copy_s = 0, cpu_s[4] = {}; int on_cpu[4] = {}; std::vector<char> mine[4]; std::vector<int> plans[4]; std::vector<double> took[4]; int tries[4] = {}; std::unique_ptr<cpu::Pool> pool; cpu::Ffn<E, FF> ffn; int8_t* x = nullptr; float *d = nullptr, *y = nullptr;
    static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    static int kind(int T) { return T == 1 ? 0 : T <= 4 ? 1 : T <= 8 ? 2 : 3; }
    bool by_cpu(int s, int j) const { return on_cpu[s] && mine[s][j]; }
    void bring(int j, int at) { const Away& a = v[j]; cq->submit([&](sycl::handler& h) { h.depends_on({used[at], came[at]}); h.memcpy(slot + size_t(at) * step, a.home, a.size); }); came[at] = cq->ext_oneapi_submit_barrier(); in[at] = j; }  // the kernels that read the last matrices must be done
    void choose(int i, int n) { on_cpu[i] = n; int able = 0, seen = 0; for (auto& a : v) able += computable(a); mine[i].assign(v.size(), 0); for (size_t j = 0; j < v.size(); j++) if (computable(v[j])) { mine[i][j] = (seen + 1) * n / able > seen * n / able; seen++; } settle(); }  // the CPU computes n layers in passes of size i, spread evenly
    void settle() { for (int i = 0; i < 4; i++) { int n = 0; for (int j = 0; j < int(v.size()); j++) if (!by_cpu(i, j)) spot[i][j] = n++ % places; } }  // the copied layers take the places in turn
    void compute(int j, int T) { const Away& a = v[j]; if (!ffn.run(*pool, {a.home + a.at[0], a.home + a.at[1], a.home + a.at[2], a.type[0], a.type[1], a.type[2]}, x, d, T, y)) throw std::runtime_error("no CPU kernel for a layer"); }
};
} // namespace b4a
