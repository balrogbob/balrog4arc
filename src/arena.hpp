// All VRAM the engine will ever use, planned on paper first and allocated once.
// The Windows driver accepts allocations beyond VRAM and fails later (paging, or a lost device), so the
// budget is enforced here, before the driver is asked for anything.
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/virtual_mem/physical_mem.hpp>
#include <sycl/ext/oneapi/virtual_mem/virtual_mem.hpp>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#undef small
#undef hyper

namespace b4a {
namespace vm = sycl::ext::oneapi::experimental;
inline constexpr uint64_t KiB = 1ull << 10, MiB = 1ull << 20, GiB = 1ull << 30;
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

// What Windows says about this program and the card with the most memory: how much of it we may use before it moves something out, and how much we have in it. Zeros if it does not tell.
struct WindowsView { uint64_t budget = 0, used = 0; };
inline WindowsView windows_view() {
    WindowsView v; static IDXGIAdapter3* const card = []() -> IDXGIAdapter3* {
        HMODULE m = LoadLibraryA("dxgi.dll"); auto make = m ? reinterpret_cast<HRESULT(WINAPI*)(REFIID, void**)>(GetProcAddress(m, "CreateDXGIFactory1")) : nullptr; IDXGIFactory1* f = nullptr; if (!make || FAILED(make(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&f)))) return nullptr;
        IDXGIAdapter1 *a = nullptr, *best = nullptr; SIZE_T most = 0; for (UINT i = 0; f->EnumAdapters1(i, &a) == S_OK; i++) { DXGI_ADAPTER_DESC1 d; if (SUCCEEDED(a->GetDesc1(&d)) && d.VendorId == 0x8086 && d.DedicatedVideoMemory > most) { most = d.DedicatedVideoMemory; if (best) best->Release(); best = a; } else a->Release(); }
        IDXGIAdapter3* a3 = nullptr; if (best) { best->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&a3)); best->Release(); } f->Release(); return a3; }();
    DXGI_QUERY_VIDEO_MEMORY_INFO i{}; if (card && SUCCEEDED(card->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &i))) v = {i.Budget, i.CurrentUsage}; return v;
}

struct Slot { int arena; uint64_t offset; };

class VramArenas {
    struct Arena { uint64_t cap, used; uint8_t* base; uint64_t mapped = 0; size_t first = 0; };  // mapped: bytes, if it is made of small blocks, from pieces_[first] on
public:
    // Windows moves whole allocations to system RAM without an error, and the larger they are, the earlier it does. Of 14.6 GiB free it kept
    // 13.6 GiB resident in blocks of 256 MiB, but moved 1.0 GiB of it in blocks of 512 MiB and 1.6 GiB in blocks of 1 GiB (src/diag_vram.cpp).
    // Anything larger than a block gets its own.
    static constexpr uint64_t kArena = 256 * MiB, kMaxArena = 1024 * MiB;
    // What is free can be in pieces, after other programs have used it for a while. Then even blocks of 256 MiB were moved out: 1.75 of 12.86 GiB, but nothing in blocks
    // of 32 MiB (src/diag_frag.cpp). So each block here is a range of addresses made of small pieces (src/diag_vmem.cpp). B4A_PIECE_MIB=N: their size, 0: one allocation each.
    static uint64_t piece() { static const uint64_t n = [] { const char* s = std::getenv("B4A_PIECE_MIB"); return uint64_t(s && *s ? std::clamp(std::atoi(s), 0, 1024) : 32) * MiB; }(); return n; }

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
        for (int tries = 0;; tries++) {
            before_ = windows_view().used; const uint64_t free_before = free_vram(q_);
            for (Arena* p : order) {
                Arena& a = *p;
                if (!map(a)) a.base = static_cast<uint8_t*>(sycl::aligned_alloc_device(4096, a.used, q_));
                if (!a.base) { release(); throw BudgetError("the driver refused a " + fmt_gib(a.used) + " allocation"); }
            }
            committed_ = true;
            // Another program may have taken VRAM since we asked. Touch every page, then look again.
            for (auto& a : arenas_) if (a.base) q_.memset(a.base, 0, a.used);
            q_.wait_and_throw();
            // What is out comes back when it is touched alone, so it cannot be found by its speed. But kernels use everything at once, and then it goes back and forth: 0.14 GiB too much made a dense model 3.6 times slower.
            // Two signs, since each misses something: Windows' own count, and more free than there should be. The second can also be another program's memory that made room for ours, which costs us
            // a little. But when it was ours (the image encoder's 0.23 GiB, which Windows still counted as being there), Muse-Glimmer became 3 times slower.
            const uint64_t f = free_vram(q_), expect = free_before > planned() ? free_before - planned() : 0, out = std::max(missing(), f > expect ? f - expect : 0);
            if (f < reserve_ / 2) { release(); throw BudgetError("free VRAM fell to " + fmt_gib(f) + " after allocating; released everything"); }
            if (out <= 96 * MiB) return;
            release(); if (tries == 2) throw SpillError("about " + fmt_gib(out) + " of the VRAM we allocated is really in system RAM; released everything", budget_);  // the same plan often fits the second time
        }
    }
    // How much of it Windows has moved to system RAM, as far as it tells.
    uint64_t missing() const { const uint64_t now = windows_view().used, all = before_ + planned(); return before_ && now && all > now ? all - now : 0; }
    std::string moved() const { const uint64_t n = missing(); return n > 48 * MiB ? " (Windows has moved " + fmt_gib(n) + " of ours to system RAM)" : ""; }  // for the status line
    uint8_t* ptr(Slot s) const { return arenas_[s.arena].base + s.offset; }
    uint64_t planned() const { uint64_t n = 0; for (auto& a : arenas_) n += a.used; return n; }
    uint64_t budget() const { return budget_; }
    uint64_t free_at_start() const { return free_at_start_; }
    void release() { if (committed_) { try { q_.wait(); } catch (...) {} } for (auto& a : arenas_) { if (a.mapped) unmap(a); else if (a.base) sycl::free(a.base, q_); a.base = nullptr; } pieces_.clear(); committed_ = false; }

private:
    std::vector<vm::physical_mem> pieces_;
    void unmap(Arena& a) { const auto c = q_.get_context(); try { for (uint64_t o = 0; o < a.mapped; o += piece()) vm::unmap(a.base + o, std::min(piece(), a.mapped - o), c); vm::free_virtual_mem(reinterpret_cast<uintptr_t>(a.base), a.mapped, c); } catch (...) {} a.base = nullptr; a.mapped = 0; }
    // False: not possible here, nothing is left behind.
    bool map(Arena& a) {
        const auto d = q_.get_device(); const auto c = q_.get_context(); if (!piece() || !d.has(sycl::aspect::ext_oneapi_virtual_mem)) return false; const size_t had = pieces_.size(); uintptr_t at = 0; uint64_t all = 0, done = 0;
        a.first = had; try { const uint64_t grain = std::max<uint64_t>(vm::get_mem_granularity(d, c), 64 * KiB); all = (a.used + grain - 1) / grain * grain; at = vm::reserve_virtual_mem(all, c);
            while (done < all) { const uint64_t n = std::min(piece(), all - done); pieces_.emplace_back(d, c, n); pieces_.back().map(at + done, n, vm::address_access_mode::read_write); done += n; }
            a.base = reinterpret_cast<uint8_t*>(at); a.mapped = all; return true;
        } catch (...) { try { for (uint64_t o = 0; o < done; o += piece()) vm::unmap(reinterpret_cast<void*>(at + o), std::min(piece(), done - o), c); if (at) vm::free_virtual_mem(at, all, c); } catch (...) {} while (pieces_.size() > had) pieces_.pop_back(); return false; }
    }
    sycl::queue q_; uint64_t reserve_, max_, budget_ = 0, free_at_start_ = 0, before_ = 0; std::vector<Arena> arenas_; bool committed_ = false;
};
} // namespace b4a
