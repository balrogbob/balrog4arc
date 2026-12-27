// Attention, norms and rotation on the CPU, for whole models that run there (engine_cpu.hpp). AVX2, and VNNI where the CPU has it. The code is our own.
#pragma once
#include "cpu_kernels.hpp"
#include <algorithm>
#include <cmath>

namespace b4a::cpu {
#define B4A_CPU_FN static inline
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c,avxvnni"))), apply_to = function)
namespace vnni {
#include "cpu_attend.inl"
}
#pragma clang attribute pop
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c"))), apply_to = function)
namespace avx2 {
#include "cpu_attend.inl"
}
#pragma clang attribute pop
#undef B4A_CPU_FN
template <int D> inline void attend(const int8_t* q, const float* qs, const int8_t* k, const float* ks, const int8_t* v, const float* vs, int n, float scale, float* score, float* o, Isa on = isa()) { on == Isa::Vnni ? vnni::attend<D>(q, qs, k, ks, v, vs, n, scale, score, o) : avx2::attend<D>(q, qs, k, ks, v, vs, n, scale, score, o); }
inline void rms_norm(const float* x, const float* w, float eps, int n, float* y) { avx2::rms_norm(x, w, eps, n, y); }
inline void turn(float* x, const float* t, int n) { avx2::turn(x, t, n); }
inline int largest(const float* x, int n) { return avx2::largest(x, n); }
} // namespace b4a::cpu
