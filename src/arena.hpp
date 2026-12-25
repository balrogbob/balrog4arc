// All VRAM the engine will ever use, planned on paper first and allocated once.
// The Windows driver accepts allocations beyond VRAM and fails later (paging, or a lost device), so the
// budget is enforced here, before the driver is asked for anything.
#pragma once
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace b4a {
inline constexpr uint64_t MiB = 1ull << 20, GiB = 1ull << 30;
inline double gib(uint64_t b) { return double(b) / double(GiB); }
struct BudgetError : std::runtime_error { using std::runtime_error::runtime_error; };
struct FitError : BudgetError { using BudgetError::BudgetError; };  // the plan itself is too big
struct SpillError : BudgetError { uint64_t budget; SpillError(const std::string& s, uint64_t b) : BudgetError(s), budget(b) {} };  // Windows moved some of it to system RAM
inline std::string fmt_gib(uint64_t b) { char s[32]; snprintf(s, sizeof s, "%.2f GiB", gib(b)); return s; }

inline uint64_t free_vram(const sycl::queue& q) {
    auto d = q.get_device();
    if (!d.has(sycl::aspect::ext_intel_free_memory)) throw BudgetError("the driver does not report free VRAM (set ZES_ENABLE_SYSMAN=1)");
    return d.get_info<sycl::ext::intel::info::device::free_memory>();
}

struct Slot { int arena; uint64_t offset; };

class VramArenas {
    struct Arena { uint64_t cap, used; uint8_t* base; };
public:
    // Windows moves whole allocations to system RAM without an error, and the larger they are, the earlier it does. Of 14.6 GiB free it kept
    // 13.6 GiB resident in blocks of 256 MiB, but moved 1.0 GiB of it in blocks of 512 MiB and 1.6 GiB in blocks of 1 GiB (src/diag_vram.cpp).
    // Anything larger than a block gets its own.
    static constexpr uint64_t kArena = 256 * MiB, kMaxArena = 1024 * MiB;

    // limit = 0 means "everything that is free, minus the reserve".
    VramArenas(sycl::queue q, uint64_t reserve, uint64_t limit = 0, uint64_t max_arena = kMaxArena) : q_(std::move(q)), reserve_(reserve), max_(max_arena) {
        free_at_start_ = free_vram(q_);
        if (free_at_start_ <= reserve) throw BudgetError("only " + fmt_gib(free_at_start_) + " of VRAM is free, not more than the " + fmt_gib(reserve) + " reserve");
        uint64_t most = free_at_start_ - reserve;
        if (limit > most) throw BudgetError("asked for " + fmt_gib(limit) + " of VRAM, but only " + fmt_gib(most) + " is safe (" + fmt_gib(free_at_start_) + " free, " + fmt_gib(reserve) + " reserve)");
        budget_ = limit ? limit : most;
    }
    ~VramArenas() { release(); }
    VramArenas(const VramArenas&) = delete; VramArenas& operator=(const VramArenas&) = delete;

    std::optional<Slot> try_plan(uint64_t bytes) {
        if (committed_) throw std::logic_error("VRAM is already committed; nothing may be added");
        bytes = (bytes + 63) & ~uint64_t(63);
        for (int i = 0; i < int(arenas_.size()); i++) if (arenas_[i].cap - arenas_[i].used >= bytes) { Slot s{i, arenas_[i].used}; arenas_[i].used += bytes; return s; }
        if (bytes > max_ || planned() + bytes > budget_) return std::nullopt;
        uint64_t caps = 0; for (auto& a : arenas_) caps += a.cap; const uint64_t left = budget_ > caps ? budget_ - caps : 0; if (left < bytes) return std::nullopt;
        arenas_.push_back({std::max(bytes, std::min(kArena, left)), bytes, nullptr}); return Slot{int(arenas_.size()) - 1, 0};
    }
    Slot plan(uint64_t bytes, const std::string& what) {
        auto s = try_plan(bytes);
        // Nothing is allocated yet, so the unused ends of the blocks can still be given to what has to fit.
        if (!s && planned() + bytes <= budget_) { for (auto& a : arenas_) a.cap = a.used; s = try_plan(bytes); }
        if (!s) throw FitError(what + " (" + fmt_gib(bytes) + ") does not fit in the " + fmt_gib(budget_) + " VRAM budget, in pieces of at most " + fmt_gib(max_) + "; " + fmt_gib(planned()) + " is already planned");
        return *s;
    }
    // To try a plan and take it back.
    auto snapshot() const { return arenas_; }
    template <class S> void restore(S s) { if (committed_) throw std::logic_error("VRAM is already committed"); arenas_ = std::move(s); }
    void commit() {
        std::vector<Arena*> order; for (auto& a : arenas_) if (a.used) order.push_back(&a); std::stable_sort(order.begin(), order.end(), [](const Arena* a, const Arena* b) { return a->used > b->used; });  // the large ones while there is the most room
        for (Arena* p : order) {
            Arena& a = *p;
            a.base = static_cast<uint8_t*>(sycl::aligned_alloc_device(4096, a.used, q_));
            if (!a.base) { release(); throw BudgetError("the driver refused a " + fmt_gib(a.used) + " allocation"); }
        }
        committed_ = true;
        // Another program may have taken VRAM since we asked. Touch every page, then look again.
        for (auto& a : arenas_) if (a.base) q_.memset(a.base, 0, a.used);
        q_.wait_and_throw();
        uint64_t f = free_vram(q_), expect = free_at_start_ - planned();
        if (f > expect + 256 * MiB) { release(); throw SpillError("about " + fmt_gib(f - expect) + " of the VRAM we allocated is really in system RAM; released everything", budget_); }
        if (f < reserve_ / 2) { release(); throw BudgetError("free VRAM fell to " + fmt_gib(f) + " after allocating; released everything"); }
    }
    uint8_t* ptr(Slot s) const { return arenas_[s.arena].base + s.offset; }
    uint64_t planned() const { uint64_t n = 0; for (auto& a : arenas_) n += a.used; return n; }
    uint64_t budget() const { return budget_; }
    uint64_t free_at_start() const { return free_at_start_; }
    void release() { if (committed_) { try { q_.wait(); } catch (...) {} } for (auto& a : arenas_) { if (a.base) sycl::free(a.base, q_); a.base = nullptr; } committed_ = false; }

private:
    sycl::queue q_; uint64_t reserve_, max_, budget_ = 0, free_at_start_ = 0; std::vector<Arena> arenas_; bool committed_ = false;
};
} // namespace b4a
