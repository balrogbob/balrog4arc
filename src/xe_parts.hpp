// What the engines built on kernels_xe.hpp share (engine_xe.hpp, engine_dory.hpp): memory, and matrices from the model file into the layout of the kernels.
#pragma once
#include "kernels_xe.hpp"
#include "arena.hpp"
#include "key_balance.hpp"
#include "loader.hpp"
#include <sstream>

namespace b4a {
struct KvPair { const char* name; };
inline const KvPair& find_kv(const std::string& n) { static const KvPair k[] = {{"int8"}, {"tq4"}, {"tq3"}, {"tq2"}}; for (auto& x : k) if (n == x.name) return x; throw std::runtime_error("this model's cache is int8, tq4, tq3 or tq2, not " + n); }  // the smaller ones only in engine_dory.hpp

struct XeParts {
    struct Mat { uint8_t* w = nullptr; sycl::half* sup = nullptr; xe::Fmt f{}; int R = 0, K = 0; };
    sycl::queue q; Gguf file; std::vector<void*> owned; uint64_t dense_bytes = 0, runtime_bytes = 0; bool card = false; float* REC_ = nullptr;
    XeParts(sycl::queue qq, const std::string& path) : q(qq), file(path), card(qq.get_device().has(sycl::aspect::ext_intel_matrix)) { xe::threads = 8 * int(qq.get_device().get_info<sycl::info::device::max_compute_units>()); }
    template <class T> T* take(size_t n, uint64_t& sum, bool host = false) { T* p = host ? sycl::aligned_alloc_host<T>(4096, n, q) : sycl::aligned_alloc_device<T>(4096, n, q); if (!p) throw BudgetError("the driver refused " + fmt_gib(n * sizeof(T)) + " of " + (card ? "VRAM" : "system RAM")); owned.push_back(p); sum += n * sizeof(T); return p; }
    void release() { for (void* p : owned) sycl::free(p, q); owned.clear(); }
    std::vector<uint8_t> raw(const std::string& n) const { const Tensor& t = file.at(n); std::vector<uint8_t> r(t.bytes); constexpr uint64_t S = 8 * MiB; parallel_for(int((t.bytes + S - 1) / S), [&](int i) { file.read(t.offset + i * S, r.data() + i * S, std::min(S, t.bytes - i * S)); }, 4); return r; }
    std::vector<float> numbers(const std::string& n, size_t count) const { const Tensor& t = file.at(n); if (t.type != 0 || t.bytes != count * 4) throw std::runtime_error(n + ": unexpected shape"); auto r = raw(n); std::vector<float> f(count); std::memcpy(f.data(), r.data(), r.size()); return f; }
    float* place(const std::vector<float>& f) { float* p = take<float>(f.size(), dense_bytes); q.memcpy(p, f.data(), f.size() * 4).wait(); return p; }
    float* floats(const std::string& n, int count) { return place(numbers(n, count)); }
    // A block of 256 weights as Q6_K, for formats without a kernel. Q3_K fits in exactly. Others get the best of a few scales for every 16 weights.
    static void put_q6(const int* v, const int* c, uint16_t d, uint8_t* p) {
        std::memset(p, 0, 210); std::memcpy(p + 208, &d, 2); for (int i = 0; i < 256; i++) { const int l = i % 128, b = i / 128, x = v[i] + 32; p[b * 64 + l % 64] |= uint8_t((x & 15) << (l / 64 * 4)); p[128 + b * 32 + l % 32] |= uint8_t((x >> 4) << (l / 32 * 2)); } for (int g = 0; g < 16; g++) p[192 + g] = uint8_t(int8_t(c[g])); }
    static void q3_as_q6(const uint8_t* x, uint8_t* p) { int v[256], c[16]; double s[16], m[16]; decode_row<DFmt::Q3_K>(x, 256, v, s, m); const uint16_t h = rd16(x + 108); const double d = half_to_float(h); for (int g = 0; g < 16; g++) c[g] = d == 0 ? 0 : int(std::lround(s[g] / d)); put_q6(v, c, h, p); }
    static void as_q6(const float* x, uint8_t* p) {
        float s[16], top = 0; for (int g = 0; g < 16; g++) { const float* v = x + g * 16; float big = 0; for (int i = 0; i < 16; i++) if (std::fabs(v[i]) > std::fabs(big)) big = v[i]; s[g] = 0; if (big != 0) { double least = 1e300;
                for (int c = 0; c < 16; c++) { const float d = big / -(17.f + c); double e = 0; for (int i = 0; i < 16; i++) { const float k = std::clamp(std::round(v[i] / d), -32.f, 31.f), z = v[i] - k * d; e += double(z) * z; } if (e < least) { least = e; s[g] = d; } } }
            top = std::max(top, std::fabs(s[g])); }
        const uint16_t h = sycl::bit_cast<uint16_t>(sycl::half(top / 127)); const float d = half_to_float(h); int v[256] = {}, c[16] = {}; if (d == 0) return put_q6(v, c, 0, p);
        for (int g = 0; g < 16; g++) { c[g] = std::clamp(int(std::lround(s[g] / d)), -127, 127); if (c[g]) for (int i = g * 16; i < g * 16 + 16; i++) v[i] = int(std::clamp(std::round(x[i] / (d * c[g])), -32.f, 31.f)); } put_q6(v, c, h, p);
    }
    Mat matrix(const std::string& n, int R, int K) {
        const Tensor& t = file.at(n); const bool other = t.type == 10 || t.type == 11; if (t.dims.size() != 2 || int(t.dims[0]) != K || int(t.dims[1]) != R || (!other && t.type != 8 && (t.type < 12 || t.type > 14)) || R % 16 || K % 256) throw std::runtime_error(n + ": no kernel for its format or shape");
        Mat m; m.R = R; m.K = K; m.f = t.type == 12 ? xe::Fmt::Q4 : t.type == 13 ? xe::Fmt::Q5 : t.type == 8 ? xe::Fmt::Q8 : xe::Fmt::Q6;
        const size_t a = xe::weight_bytes(m.f, R, K), b = xe::scale_bytes(R, K); size_t rb = t.bytes / R; m.w = take<uint8_t>(a, dense_bytes); m.sup = take<sycl::half>(b / 2, dense_bytes); auto r = raw(n); std::vector<uint8_t> w(a); std::vector<sycl::half> s(b / 2);
        if (other) { const size_t qb = size_t(K / 256) * 210; std::vector<uint8_t> z(qb * R); parallel_for((R + 63) / 64, [&](int g) { std::vector<float> x(K); for (int i = g * 64; i < std::min(R, g * 64 + 64); i++) { if (t.type == 11) { for (int u = 0; u < K / 256; u++) q3_as_q6(r.data() + i * rb + u * 110, z.data() + i * qb + u * 210); continue; } any_row(t.type, r.data() + i * rb, K, x.data()); for (int u = 0; u < K / 256; u++) as_q6(x.data() + u * 256, z.data() + i * qb + u * 210); } }, 8); r = std::move(z); rb = qb; }
        parallel_for((R + 63) / 64, [&](int g) { for (int i = g * 64; i < std::min(R, g * 64 + 64); i++) with(m.f, [&]<xe::Fmt F> { xe::pack_row<F>(r.data() + i * rb, i, K, w.data(), s.data()); }); }, 8);
        q.memcpy(m.w, w.data(), a); q.memcpy(m.sup, s.data(), b).wait(); return m; }
    template <class Fn> static void with(xe::Fmt f, Fn&& go) { f == xe::Fmt::Q4 ? go.template operator()<xe::Fmt::Q4>() : f == xe::Fmt::Q5 ? go.template operator()<xe::Fmt::Q5>() : f == xe::Fmt::Q6 ? go.template operator()<xe::Fmt::Q6>() : go.template operator()<xe::Fmt::Q8>(); }
    void times(const Mat& m, const int8_t* x, float* y, int n, const float* bias = nullptr, bool add = false, int apart = 0) { with(m.f, [&]<xe::Fmt F> { xe::mul<F>(q, m.w, m.sup, m.R, m.K, x, REC_, y, n, bias, add, apart); }); }
    xe::Part part(const Mat& m, float* y, int apart = 0) const { return {m.w, m.sup, y, m.R, apart ? apart : m.R, m.f}; }
    // For measuring: waits, and counts the time since the last call for `n`.
    std::map<std::string, double> laps; double lap_t = 0; bool timing = false;
    static double secs() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    void lap(const char* n) { if (!timing) return; q.wait_and_throw(); const double t = secs(); laps[n] += t - lap_t; lap_t = t; }
};
} // namespace b4a
