// Attention while writing: the query heads that share a key head (8 or 12, times the tokens of a draft) go through the cache together, 8 to a thread. Every
// cached row is read and unpacked once for all 8, and one XMX instruction multiplies 8 rows by 8 queries. Two kernels: the scores of all positions, then,
// with the largest score known, the values of those positions that count. attn_out (kernels_hybrid.hpp) adds up the parts.
#pragma once
#include "kernels_batch.hpp"

namespace b4a {
// The queries of attn_prepare in the order XMX reads them: [key head][group of 8 queries][word][query], and their scales [..][scale][query]. A key head's queries
// are ordered by token, then head; a last group that is not full gets zeros.
template <int H, int KVH, int T> constexpr int team_groups = (H / KVH * T + 7) / 8;
// How the cache is cut up: pieces of `span` positions, each scored by one thread per group, and `sub` of them in each part that attn_out adds up. The card runs 4,096
// threads at once. No kernel here gets more than about 8,192, however long the draft: very many short XMX threads have reset this card.
struct TeamShape { int rows, span, pieces, sub, parts; size_t stride;
    TeamShape(int rows_, int groups) : rows(rows_) { const int most = std::clamp(8192 / groups, 64, 1024), few = std::clamp(1024 / groups, 16, 256); span = std::max(32, (rows + most * 16 - 1) / (most * 16) * 16); pieces = (rows + span - 1) / span; sub = (pieces + few - 1) / few; parts = (pieces + sub - 1) / sub; stride = size_t(rows + 15) / 8 * 8; } };
template <int D, int H, int KVH, KvQ KF, int T> void team_queries(sycl::queue& q, const int8_t* qv, const float* qs, uint32_t* qi, float* qf, float* top) {  // top is reset for team_score
    constexpr int R = H / KVH, CG = team_groups<H, KVH, T>, G = kv_scales(KF); q.parallel_for(sycl::range<1>(size_t(KVH) * CG * 8 * 64), [=](sycl::id<1> id) {
        const int all = int(id[0]), to = all & 63, c = all / 64 % (8 * CG), k = all / 64 / (8 * CG), tok = c / R; const size_t block = size_t(k) * CG + c / 8; const bool there = c < R * T; const int row = there ? tok * H + k * R + c % R : 0;
        // word `to` in XMX order comes from word w * 4 + i of the row, for plain keys, or from i * 16 + w
        int from = to; if constexpr (KF == KvQ::Int4) from = (to >> 2 & 3) * 16 + (to >> 4) * 4 + (to & 3); else if constexpr (KF != KvQ::Int8) from = (to >> 3 & 3) * 16 + (to >> 5) * 8 + (to & 7);
        qi[block * 512 + to * 8 + (c & 7)] = there ? reinterpret_cast<const uint32_t*>(qv + size_t(row) * D)[from] : 0; if (to < G) qf[block * 32 + to * 8 + (c & 7)] = there ? qs[row * 4 + to] * (1.0f / 16.0f) : 0; if (to == 0) top[block * 8 + (c & 7)] = -std::numeric_limits<float>::max(); });
}

// score: [key head][group][position][query]. top: the largest of each query.
template <int D, int H, int KVH, KvQ KF, int T, int ROT> void team_score(sycl::queue& q, const uint32_t* qi, const float* qf, KvHalf kc, const Step<ROT>* st, const TeamShape& s_, float* score, float* top) {
    const int parts = s_.pieces, span = s_.span, rows_n = s_.rows; const size_t stride = s_.stride;
    static_assert(D == 256); constexpr int R = H / KVH, CG = team_groups<H, KVH, T>, G = kv_scales(KF), ST = 8 / G, KW = kv_bytes(KF);
    launch_esimd<1, 64>(q, size_t(KVH) * CG * parts, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_linear_id()), part = id / (KVH * CG), k = id % (KVH * CG) / CG, cg = id % CG; const size_t block = size_t(k) * CG + cg; constexpr float none = -std::numeric_limits<float>::max();
        const int first = part * span; int end = std::min(rows_n, first + span); F8 best = none; const uint32_t* Q = qi + block * 512; es::simd<float, 8 * G> qsc = es::block_load<float, 8 * G>(qf + block * 32); es::simd<int, 8> until;
#pragma unroll
        for (int c = 0; c < 8; c++) until[c] = cg * 8 + c < R * T ? st[(cg * 8 + c) / R].pos : -1;
        end = std::min(end, st[T - 1].pos + 1);  // the graph is made for more rows than are in use
        for (int p = first; p < end; p += 8) { es::simd<float, 64> s = 0.0f; const uint8_t* rows = reinterpret_cast<const uint8_t*>(kc.template row<KF, KVH>(p, k));
            es::simd<uint32_t, 4 * KVH * G> kw = ld<4 * KVH * G>(kc.template scale<KF, KVH>(p, 0)); es::simd<half, 8 * KVH * G> kh = kw.template bit_cast_view<half>();
            es::simd<uint32_t, KF == KvQ::Int8 ? 128 : 256> raw;  // [row][16 low words, 16 high words]
            if constexpr (KF != KvQ::Int8) { raw = 0;
#pragma unroll
                for (int r = 0; r < 8; r++) { raw.template select<16, 1>(r * 32) = ld<16>(rows + size_t(r) * KVH * KW);
                    if constexpr (KF == KvQ::TQ3) { es::simd<uint32_t, 8> x = ld<8>(rows + size_t(r) * KVH * KW + 64); es::simd<uint16_t, 16> y = x.template bit_cast_view<uint16_t>(); raw.template select<16, 1>(r * 32 + 16) = es::convert<uint32_t>(y); }
                    else if constexpr (KF != KvQ::TQ2) raw.template select<16, 1>(r * 32 + 16) = ld<16>(rows + size_t(r) * KVH * KW + 64); } }
#pragma unroll
            for (int a = 0; a < G; a++) { es::simd<int32_t, 64> o = 0; es::simd<half, 8> sh = kh.template select<8, KVH * G>(k * G + a); F8 sc = es::convert<float>(sh), qa = qsc.template select<8, 1>(a * 8);
                if constexpr (KF == KvQ::Int8) {
#pragma unroll
                    for (int r = 0; r < 8; r++) raw.template select<16, 1>(r * 16) = ld<16>(rows + size_t(r) * KVH * KW + a * 64); }
#pragma unroll
                for (int d = 0; d < ST; d++) { es::simd<uint32_t, 64> A;
                    if constexpr (KF == KvQ::Int8) {
#pragma unroll
                        for (int r = 0; r < 8; r++) A.template select<8, 1>(r * 8) = raw.template select<8, 1>(r * 16 + d * 8); }
                    else if constexpr (KF == KvQ::Int4) {
#pragma unroll
                        for (int i = 0; i < 2; i++) { es::simd<uint32_t, 32> lo, hi;
#pragma unroll
                            for (int r = 0; r < 8; r++) { lo.template select<4, 1>(r * 4) = raw.template select<4, 1>(r * 32 + a * 4); hi.template select<4, 1>(r * 4) = raw.template select<4, 1>(r * 32 + 16 + a * 4); }
                            es::simd<uint32_t, 32> u = values4v<KF, 32>(lo, hi, d * 2 + i);
#pragma unroll
                            for (int r = 0; r < 8; r++) A.template select<4, 1>(r * 8 + i * 4) = u.template select<4, 1>(r * 4); } }
                    else {
#pragma unroll
                        for (int half_ = 0; half_ < 2; half_++) { es::simd<uint32_t, 32> lo, hi;
#pragma unroll
                            for (int r = 0; r < 4; r++) { lo.template select<8, 1>(r * 8) = raw.template select<8, 1>((half_ * 4 + r) * 32 + a * 8); hi.template select<8, 1>(r * 8) = raw.template select<8, 1>((half_ * 4 + r) * 32 + 16 + a * 8); }
                            A.template select<32, 1>(half_ * 32) = values4v<KF, 32>(lo, hi, d); } }
                    es::simd<uint32_t, 64> b = es::block_load<uint32_t, 64>(Q + (a * ST + d) * 64); o = es::xmx::dpas<8, 8, int32_t>(o, es::simd<int8_t, 256>(b.template bit_cast_view<int8_t>()), es::simd<int8_t, 256>(A.template bit_cast_view<int8_t>())); }
                es::simd<float, 64> f = es::convert<float>(o);
#pragma unroll
                for (int r = 0; r < 8; r++) s.template select<8, 1>(r * 8) += f.template select<8, 1>(r * 8) * (qa * float(sc[r])); }
#pragma unroll
            for (int r = 0; r < 8; r++) { s.template select<8, 1>(r * 8).merge(F8(none), until < p + r); best = es::max(best, F8(s.template select<8, 1>(r * 8))); }
            es::block_store<float, 64>(score + (block * stride + p) * 8, s, es::properties{es::alignment<4>}); }
        es::atomic_update<es::atomic_op::fmax, float, 8>(top + block * 8, es::simd<uint32_t, 8>(0, 4), best);
    });
}

// Which positions count: weights below 1e-9 of the largest are zero (1e-7 is too coarse: 100,000 rows just under it are 1% of the sum), and a position with only such weights is left out. The list replaces the scores, 16 entries in
// 128 floats: their weights as [pair of entries][query][2], then their positions. found: [key head][group][part]: 8 sums of weights, then the number of entries.
template <int H, int KVH, int T, int ROT> void team_pick(sycl::queue& q, float* score, const float* top, const Step<ROT>* st, const TeamShape& s_, float* found) {
    const int parts = s_.pieces, span = s_.span, rows_n = s_.rows; const size_t stride = s_.stride;
    constexpr int CG = team_groups<H, KVH, T>; launch_esimd<1, 64>(q, size_t(KVH) * CG * parts, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_linear_id()), part = id / (KVH * CG); const size_t block = id % (KVH * CG); const auto any = es::properties{es::alignment<4>}; F8 M = es::block_load<float, 8>(top + block * 8, any); M.merge(0.0f, M < -1e38f);  // no query there: all its weights are zero
        const int first = part * span, end = std::min(std::min(rows_n, first + span), st[T - 1].pos + 1); float* to = score + (block * stride + first) * 8; F8 S = 0.0f; es::simd<half, 128> w = half(0); es::simd<int, 16> at = 0; int have = 0, all = 0;
        auto put = [&]() SYCL_ESIMD_KERNEL { es::block_store<half, 128>(reinterpret_cast<half*>(to), w, any); es::block_store<int, 16>(reinterpret_cast<int*>(to + 64), at, any); to += 128; all += have; have = 0; w = half(0); };
        for (int p = first; p < end; p += 8) { es::simd<float, 64> x = es::block_load<float, 64>(score + (block * stride + p) * 8, any);
#pragma unroll
            for (int r = 0; r < 8; r++) x.template select<8, 1>(r * 8) -= M;
            es::simd_mask<64> on = x >= -20.7f; if (!on.any()) continue; x = es::exp(es::max(x, -24.0f)) * 32768.0f;  /* fp16 has few digits below 6e-5. The sums are as much larger, so it cancels out */ x.merge(0.0f, !on); if (p + 8 > end) for (int r = end - p; r < 8; r++) x.template select<8, 1>(r * 8) = 0.0f;
            for (int r = 0; r < 8; r++) { F8 y = x.template select<8, 1>(r * 8); es::simd_mask<8> live = y > 0.0f; if (!live.any()) continue; S += y; at[have] = p + r; es::simd<half, 8> yh = es::convert<half>(y); w.template select<8, 2>(have / 2 * 16 + have % 2) = yh; if (++have == 16) put(); } }
        if (have) put(); es::simd<float, 16> o = 0.0f; o.template select<8, 1>(0) = S; o[8] = float(all); es::block_store<float, 16>(found + (block * parts + part) * 16, o, any);
    });
}

// pmax, psum, pval: as attn_score leaves them, for attn_out. Each thread sums 32 of the 256 channels over one part's list.
template <int D, int H, int KVH, KvQ VF, int T> void team_values(sycl::queue& q, const float* score, const float* found, KvHalf vc, const TeamShape& s_, float* pmax, float* psum, float* pval) {
    static_assert(D == 256); constexpr int R = H / KVH, CG = team_groups<H, KVH, T>, VG = kv_scales(VF), VW = kv_bytes(VF); const int64_t apart = vc.d[1] - vc.d[0], sapart = reinterpret_cast<const int8_t*>(vc.s[1]) - reinterpret_cast<const int8_t*>(vc.s[0]); const int sub = s_.sub, span = s_.span, parts = s_.parts, pieces = s_.pieces; const size_t stride = s_.stride;
    launch_esimd<1, 64>(q, size_t(KVH) * CG * parts * 8, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_linear_id()), z = id & 7, part = id / 8 / (KVH * CG), k = id / 8 % (KVH * CG) / CG, cg = id / 8 % CG; const size_t block = size_t(k) * CG + cg; const auto any = es::properties{es::alignment<4>};
        F8 S = 0.0f; es::simd<float, 256> acc = 0.0f;  // [bit pair][word][byte][query]
        const uint32_t* base = reinterpret_cast<const uint32_t*>(vc.d[0]); const uint32_t* sbase = reinterpret_cast<const uint32_t*>(vc.s[0]);
        for (int e = part * sub; e < std::min(pieces, part * sub + sub); e++) { es::simd<float, 16> f = es::block_load<float, 16>(found + (block * pieces + e) * 16, any); const int all = int(float(f[8])); const float* from = score + (block * stride + e * span) * 8; S += F8(f.template select<8, 1>(0));
        for (int j = 0; j < all; j += 16, from += 128) { es::simd<half, 128> w = es::block_load<half, 128>(reinterpret_cast<const half*>(from), any); es::simd<int, 16> at = es::block_load<int, 16>(reinterpret_cast<const int*>(from + 64), any);
            if (all - j < 16) { es::simd<int, 16> i(0, 1); at.merge(es::simd<int, 16>(int(at[0])), i >= all - j); }  // their weights are zero
            es::simd<int, 16> rel = at; es::simd_mask<16> far = at >= vc.split; rel.merge(at - vc.split, far); es::simd<int64_t, 16> row = es::convert<int64_t>(rel) * KVH + k, a = row * VW, b = row * (VG * 2) + z / (8 / VG) / 2 * 4;
            es::simd<int64_t, 16> da = a + apart, db = b + sapart; a.merge(da, far); b.merge(db, far);
            es::simd<uint32_t, 16> sw = es::gather<uint32_t, 16>(sbase, b); es::simd<half, 32> sh = sw.template bit_cast_view<half>(); es::simd<half, 16> s16 = sh.template select<16, 2>(z / (8 / VG) & 1); es::simd<float, 16> vs = es::convert<float>(s16);
            es::simd<uint32_t, 32> lo, hi = 0; es::simd<uint32_t, VF == KvQ::Int8 ? 128 : 1> plain;  // [word][position]
            if constexpr (VF == KvQ::Int8) plain = es::gather<uint32_t, 128, 8>(base, es::simd<int64_t, 16>(a + z * 32));
            else { lo = es::gather<uint32_t, 32, 2>(base, es::simd<int64_t, 16>(a + z * 8));
                if constexpr (VF == KvQ::TQ3) { es::simd<uint32_t, 16> h = es::gather<uint32_t, 16>(base, es::simd<int64_t, 16>(a + 64 + z * 4)); hi.template select<16, 1>(0) = h & 0xFFFF; hi.template select<16, 1>(16) = h >> 16; }
                else if constexpr (VF != KvQ::TQ2) hi = es::gather<uint32_t, 32, 2>(base, es::simd<int64_t, 16>(a + 64 + z * 8)); }
#pragma unroll
            for (int i = 0; i < 4; i++) { es::simd<uint32_t, 32> u;
                if constexpr (VF == KvQ::Int8) { u.template select<16, 1>(0) = plain.template select<16, 1>(i * 16); u.template select<16, 1>(16) = plain.template select<16, 1>((4 + i) * 16); } else u = values4v<VF, 32>(lo, hi, i);
                es::simd<int8_t, 128> ub = u.template bit_cast_view<int8_t>(); es::simd<half, 128> A;  // [channel][position]
#pragma unroll
                for (int c = 0; c < 8; c++) { es::simd<int8_t, 16> x = ub.template select<16, 4>(c / 4 * 64 + c % 4); A.template select<16, 1>(c * 16) = es::convert<half>(es::simd<float, 16>(es::convert<float>(x) * vs)); }
                es::simd<float, 64> old = acc.template select<64, 1>(i * 64); acc.template select<64, 1>(i * 64) = es::xmx::dpas<8, 8, float>(old, w, A); } } }
        for (int c = 0; c < 8; c++) { const int x = cg * 8 + c; if (x >= R * T) break; const int h = x / R * H + k * R + x % R; const size_t t = size_t(h) * parts + part; if (z == 0) { pmax[t] = 0.0f; psum[t] = S[c]; } es::simd<float, 32> o;
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 2; j++) { es::simd<float, 4> y = acc.template select<4, 8>((i * 8 + j * 4) * 8 + c); o.template select<4, 1>(j * 16 + i * 4) = y; }
            es::block_store<float, 32>(pval + t * D + z * 32, o, any); }
    });
}
// From how many rows sharing wins, as measured by bench_kv. The rotated formats take more unpacking, so there it wins sooner.
template <int H, int KVH, KvQ KF, int T> constexpr int team_from = T >= 4 ? 8192 : T >= 2 || kv_rotated(KF) ? 16384 : H / KVH > 4 ? 32768 : 131072;
// Scratch memory of the three steps, in floats, and the whole of attention: this way in a long cache, one head a thread in a short one, where starting two more
// kernels costs more than sharing saves. rows: how many rows the graph is made for.
template <int H, int KVH, int T> size_t team_floats(int rows) { constexpr size_t B = size_t(KVH) * team_groups<H, KVH, T>; const TeamShape s(rows, int(B)); return B * (512 + 32 + 8 + size_t(s.pieces) * 16 + s.stride * 8); }
template <int D, int H, int KVH, KvQ KF, KvQ VF, int T, int ROT> TeamShape attn_team(sycl::queue& q, const int8_t* qv, const float* qs, KvHalf kc, KvHalf vc, const Step<ROT>* st, int rows, float* pmax, float* psum, float* pval, float* room) {
    constexpr size_t B = size_t(KVH) * team_groups<H, KVH, T>; const TeamShape s(rows, int(B)); uint32_t* qi = reinterpret_cast<uint32_t*>(room); float *qf = room + B * 512, *top = qf + B * 32, *found = top + B * 8, *score = found + B * s.pieces * 16;
    team_queries<D, H, KVH, KF, T>(q, qv, qs, qi, qf, top); team_score<D, H, KVH, KF, T>(q, qi, qf, kc, st, s, score, top); team_pick<H, KVH, T>(q, score, top, st, s, found); team_values<D, H, KVH, VF, T>(q, score, found, vc, s, pmax, psum, pval); return s; }
template <int D, int H, int KVH, KvQ KF, KvQ VF, int T, class Out, int ROT> void attend(sycl::queue& q, const float* qg, const int8_t* qv, const float* qs, KvHalf kc, KvHalf vc, const Step<ROT>* st, int rows, int parts, int runs, float* pmax, float* psum, float* pval, Out out, float* room, size_t room_floats) {
    if (rows >= team_from<H, KVH, KF, T> && rows % 8 == 0 && kc.split % 8 == 0 && team_floats<H, KVH, T>(rows) <= room_floats) { const TeamShape s = attn_team<D, H, KVH, KF, VF, T>(q, qv, qs, kc, vc, st, rows, pmax, psum, pval, room); parts = s.parts; runs = s.sub * s.span / 16; }
    else attn_score<D, H, KVH, KF, VF, T>(q, qv, qs, kc, vc, st, parts, runs, pmax, psum, pval);
    attn_out<D, H, VF, T, Out>(q, qg, st, parts, runs, pmax, psum, pval, out);
}
// The same in two steps, for when the CPU attends to the rows in system RAM meanwhile: the card's own rows (st: their last), and the sum of both.
template <int D, int H, int KVH, KvQ KF, KvQ VF, int T, int ROT> bool attend_near(sycl::queue& q, const int8_t* qv, const float* qs, KvHalf kc, KvHalf vc, const Step<ROT>* st, int rows, int& parts, int& runs, float* pmax, float* psum, float* pval, float* room, size_t room_floats) {
    if (!(rows >= team_from<H, KVH, KF, T> && rows % 8 == 0 && team_floats<H, KVH, T>(rows) <= room_floats)) { attn_score<D, H, KVH, KF, VF, T>(q, qv, qs, kc, vc, st, parts, runs, pmax, psum, pval); return false; }
    const TeamShape s = attn_team<D, H, KVH, KF, VF, T>(q, qv, qs, kc, vc, st, rows, pmax, psum, pval, room); parts = s.parts; runs = s.sub * s.span / 16;
    constexpr int R = H / KVH, CG = team_groups<H, KVH, T>; const float* top = room + size_t(KVH) * CG * 544; const int P = parts;  // attn_team leaves its weights relative to this, and 0 in pmax
    q.parallel_for(sycl::range<1>(size_t(T) * H * P), [=](sycl::id<1> i) { const int t = int(i[0]) / P, h = t % H, c = t / H * R + h % R; pmax[i[0]] = top[(size_t(h / R) * CG + c / 8) * 8 + c % 8]; }); return true;
}
} // namespace b4a
