// Compile-time kernel lists. A module instantiates only what its config.hpp names.
#pragma once
#ifndef B4A_CPU  // the engine for the processor needs none of them
#include "kernels_wide.hpp"

namespace b4a {
template <class... T> struct List {};
template <DFmt F_, int K_, int N_> struct DenseK { static constexpr DFmt F = F_; static constexpr int K = K_, N = N_; };
template <int K_, int N_> struct TernK { static constexpr int K = K_, N = N_; };  // 2-bit ternary matrix
template <Fmt F_> struct FmtC { static constexpr Fmt F = F_; };
template <MFmt F_> struct MFmtC { static constexpr MFmt F = F_; };
template <wide::Down D_> struct DownC { static constexpr wide::Down D = D_; };
template <int GU_, int DN_> struct PairC { static constexpr int GU = GU_, DN = DN_; };  // bits of an expert's two matrices, as in S4_K
template <DFmt F_> struct DFmtC { static constexpr DFmt F = F_; };

constexpr uint32_t ggml_type(DFmt f) { switch (f) { case DFmt::Q8_0: return 8; case DFmt::Q3_K: return 11; case DFmt::Q4_K: return 12; case DFmt::Q5_K: return 13; case DFmt::Q6_K: return 14; default: return 23; } }
constexpr uint32_t ggml_type(Fmt f) { switch (f) { case Fmt::IQ2_XXS: return 16; case Fmt::IQ2_XS: return 17; case Fmt::IQ3_XXS: return 18; case Fmt::IQ3_S: return 21; case Fmt::IQ1_M: return 29; case Fmt::PTQ1_S: return 146; default: return 22; } }

// Calls f(item) for the first item that matches. Returns false if none does.
template <class... T, class Match, class Fn> bool pick(List<T...>, Match&& match, Fn&& f) { return ((match(T{}) && (f(T{}), true)) || ...); }
} // namespace b4a
#endif
