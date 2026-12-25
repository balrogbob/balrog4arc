// Moves data between system RAM and video memory with a kernel on the engine's own queue. memcpy may use the card's copy engine, which writes past the kernels' cache:
// a kernel can then still see what stood at that address before. So everything that replaces something in video memory goes this way.
#pragma once
#include <cstring>
#include <vector>
#include "engine_moss.hpp"

namespace b4a::ace {
using namespace moss;
inline sycl::event carry(sycl::queue& q, const void* from, void* to, size_t bytes) {  // a multiple of 4
    if (bytes % 4 || !bytes) throw std::runtime_error("these bytes cannot be carried"); const size_t n = bytes / 4, step = std::max<size_t>(2048, (n / 8192 + 63) / 64 * 64), groups = (n + step - 1) / step; const uint32_t* a = static_cast<const uint32_t*>(from); uint32_t* b = static_cast<uint32_t*>(to);
    return launch<1, 0>(q, groups, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { size_t i = it.get_global_linear_id() * step; const size_t end = i + step < n ? i + step : n;
        for (; i + 64 <= end; i += 64) { es::simd<uint32_t, 64> v = es::block_load<uint32_t, 64>(a + i, es::properties{es::alignment<4>}); es::block_store<uint32_t, 64>(b + i, v, es::properties{es::alignment<4>}); }
        for (; i < end; i++) { es::simd<uint32_t, 1> v = es::block_load<uint32_t, 1>(a + i, es::properties{es::alignment<4>}); es::block_store<uint32_t, 1>(b + i, v, es::properties{es::alignment<4>}); } });
}
class Carrier {
public:
    explicit Carrier(sycl::queue& q) : q_(q) {}
    ~Carrier() { if (p_) sycl::free(p_, q_); }
    Carrier(const Carrier&) = delete; Carrier& operator=(const Carrier&) = delete;
    void up(const void* from, void* to, size_t bytes) { room(bytes); for (size_t i = 0; i < bytes; i += size_) { const size_t n = std::min(size_, bytes - i); std::memcpy(p_, static_cast<const char*>(from) + i, n); carry(q_, p_, static_cast<char*>(to) + i, n).wait_and_throw(); } }
    void down(const void* from, void* to, size_t bytes) { room(bytes); for (size_t i = 0; i < bytes; i += size_) { const size_t n = std::min(size_, bytes - i); carry(q_, static_cast<const char*>(from) + i, p_, n).wait_and_throw(); q_.throw_asynchronous(); std::memcpy(static_cast<char*>(to) + i, p_, n); } }
    template <class T> T* put(Memory& m, const std::vector<T>& v) { T* p = m.dev<T>(v.size()); up(v.data(), p, v.size() * sizeof(T)); return p; }
private:
    void room(size_t bytes) { bytes = std::min<size_t>((bytes + 4095) / 4096 * 4096, 32 << 20); if (bytes <= size_) return; if (p_) sycl::free(p_, q_); size_ = 0; p_ = static_cast<char*>(sycl::aligned_alloc_host(4096, bytes, q_)); if (!p_) throw std::runtime_error("no pinned system RAM"); size_ = bytes; }
    sycl::queue& q_; char* p_ = nullptr; size_t size_ = 0;
};
} // namespace b4a::ace
