// Unpacks Zstandard data (RFC 8878): whole frames in memory, without dictionaries and without checking the checksum. Written for
// headers of a few megabytes, so it is simple rather than fast. src/test_strata.cpp compares it with what the original wrote.
#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace b4a::zstd {
[[noreturn]] inline void bad() { throw std::runtime_error("damaged Zstandard data"); }
inline int high_bit(uint32_t v) { int n = -1; while (v) { v >>= 1; n++; } return n; }
struct Forward {  // bits from the front, lowest first
    const uint8_t* p; size_t n, at = 0;
    uint32_t peek(int c) const { uint32_t v = 0; for (int i = 0; i < c; i++) { const size_t b = at + i; if (b / 8 < n) v |= uint32_t(p[b / 8] >> (b % 8) & 1) << i; } return v; }
    uint32_t get(int c) { const uint32_t v = peek(c); at += c; return v; }
};
struct Backward {  // bits from the end, where a 1 marks the start. Past the front there are only zeros
    const uint8_t* p; int64_t at;
    Backward(const uint8_t* d, size_t n) : p(d) { if (!n || !d[n - 1]) bad(); at = int64_t(n - 1) * 8 + high_bit(d[n - 1]); }
    uint32_t peek(int c) const { uint64_t v = 0; const int64_t a = at - c; if (a < 0) { for (int i = 0; i < c; i++) if (a + i >= 0) v |= uint64_t(p[(a + i) / 8] >> ((a + i) % 8) & 1) << i; return uint32_t(v); } for (int64_t b = a / 8; b <= (at - 1) / 8 && c; b++) v |= uint64_t(p[b]) << (8 * (b - a / 8)); return uint32_t(v >> (a % 8) & ((uint64_t(1) << c) - 1)); }
    uint32_t get(int c) { const uint32_t v = peek(c); at -= c; return v; }
};
struct Fse {
    int log = 0; std::vector<uint8_t> sym, bits; std::vector<uint16_t> base;
    void build(const int* prob, int count, int l) {
        log = l; const int size = 1 << l; sym.assign(size, 0); bits.assign(size, 0); base.assign(size, 0); std::vector<int> next(count); int high = size;
        for (int s = 0; s < count; s++) if (prob[s] == -1) { sym[--high] = uint8_t(s); next[s] = 1; } else next[s] = prob[s];
        const int step = (size >> 1) + (size >> 3) + 3; int at = 0; for (int s = 0; s < count; s++) for (int i = 0; i < prob[s]; i++) { sym[at] = uint8_t(s); do at = (at + step) & (size - 1); while (at >= high); } if (at) bad();
        for (int i = 0; i < size; i++) { const int n = next[sym[i]]++; bits[i] = uint8_t(l - high_bit(n)); base[i] = uint16_t((n << bits[i]) - size); }
    }
    void single(uint8_t s) { log = 0; sym = {s}; bits = {0}; base = {0}; }
    size_t read(const uint8_t* p, size_t n, int most, int symbols) {  // returns the bytes used
        Forward f{p, n}; const int l = int(f.get(4)) + 5; if (l > most) bad(); int left = 1 << l, s = 0; std::vector<int> prob(symbols);
        while (left > 0 && s < symbols) { const int b = high_bit(uint32_t(left + 1)) + 1; const uint32_t v = f.peek(b), mask = (1u << (b - 1)) - 1, limit = (1u << b) - 1 - uint32_t(left + 1); uint32_t x; if ((v & mask) < limit) { x = v & mask; f.at += b - 1; } else { x = v > mask ? v - limit : v; f.at += b; }
            const int k = int(x) - 1; prob[s++] = k; left -= k < 0 ? 1 : k; if (!k) for (uint32_t r = 3; r == 3;) { r = f.get(2); s += int(r); } }
        if (left || s > symbols || f.at > n * 8) bad(); build(prob.data(), symbols, l); return (f.at + 7) / 8;
    }
};
struct Huffman {
    int log = 0; std::vector<uint8_t> sym, bits;
    size_t read(const uint8_t* p, size_t n) {
        if (!n) bad(); std::vector<uint8_t> w; size_t used; const int h = p[0];
        if (h >= 128) { const int c = h - 127; used = 1 + size_t(c + 1) / 2; if (used > n) bad(); for (int i = 0; i < c; i++) w.push_back(i & 1 ? p[1 + i / 2] & 15 : p[1 + i / 2] >> 4); }
        else { used = 1 + size_t(h); if (used > n) bad(); Fse f; const size_t t = f.read(p + 1, h, 6, 256); if (t >= size_t(h)) bad(); Backward b(p + 1 + t, h - t); uint32_t s[2] = {b.get(f.log), 0}; s[1] = b.get(f.log); for (int k = 0;; k ^= 1) { if (w.size() > 254) bad(); w.push_back(f.sym[s[k]]); s[k] = f.base[s[k]] + b.get(f.bits[s[k]]); if (b.at < 0) { w.push_back(f.sym[s[k ^ 1]]); break; } } }
        uint32_t sum = 0; for (auto x : w) if (x) sum += 1u << (x - 1); if (!sum) bad(); log = high_bit(sum) + 1; const uint32_t left = (1u << log) - sum; if (log > 11 || (left & (left - 1))) bad(); w.push_back(uint8_t(high_bit(left) + 1));
        sym.assign(size_t(1) << log, 0); bits.assign(sym.size(), 0); size_t at = 0; for (int r = 1; r <= log; r++) for (size_t s = 0; s < w.size(); s++) if (w[s] == r) for (int i = 0; i < 1 << (r - 1); i++, at++) { sym[at] = uint8_t(s); bits[at] = uint8_t(log + 1 - r); }
        if (at != sym.size()) bad(); return used;
    }
    void decode(const uint8_t* p, size_t n, uint8_t* out, size_t count) const { if (!log) bad(); Backward b(p, n); for (size_t i = 0; i < count; i++) { const uint32_t v = b.peek(log); out[i] = sym[v]; b.at -= bits[v]; } if (b.at) bad(); }
};
inline std::vector<uint8_t> unpack(const uint8_t* p, size_t n) {
    static constexpr int LL_P[36] = {4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1, -1, -1, -1, -1}, OF_P[29] = {1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1},
        ML_P[53] = {1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1};
    static constexpr int LL_B[20] = {1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, LL_V[20] = {16, 18, 20, 22, 24, 28, 32, 40, 48, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536};
    static constexpr int ML_B[21] = {1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, ML_V[21] = {35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027, 2051, 4099, 8195, 16387, 32771, 65539};
    std::vector<uint8_t> out; size_t at = 0; auto need = [&](size_t c) { if (c > n - at) bad(); }; auto le = [&](int c) { need(c); uint64_t v = 0; for (int i = 0; i < c; i++) v |= uint64_t(p[at + i]) << (8 * i); at += c; return v; };
    while (n - at >= 4) {
        const uint32_t magic = uint32_t(le(4)); if (magic >> 4 == 0x184D2A5) { const uint64_t c = le(4); need(c); at += c; continue; } if (magic != 0xFD2FB528u) { if (out.empty()) bad(); break; }  // what follows the frames is padding
        const int d = int(le(1)); const bool one = d & 32; if (!one) at++; if (d & 3) bad(); const int size = d >> 6 ? 1 << (d >> 6) : one; if (size) { const uint64_t v = le(size) + (size == 2 ? 256 : 0); if (v < uint64_t(1) << 31) out.reserve(out.size() + v); }
        const size_t start = out.size(); Huffman huf; Fse ll, of, ml; uint64_t rep[3] = {1, 4, 8};
        for (bool last = false; !last;) {
            const uint32_t h = uint32_t(le(3)); last = h & 1; const int type = h >> 1 & 3; const size_t len = h >> 3; if (type == 0) { need(len); out.insert(out.end(), p + at, p + at + len); at += len; continue; } if (type == 1) { const uint8_t v = uint8_t(le(1)); out.insert(out.end(), len, v); continue; } if (type == 3) bad();
            need(len); const uint8_t *b = p + at, *end = b + len; at += len; auto have = [&](size_t c) { if (c > size_t(end - b)) bad(); }; have(1); const int lt = b[0] & 3, sf = b[0] >> 2 & 3; std::vector<uint8_t> lit; size_t bytes;
            if (lt < 2) { const int hs = sf == 1 ? 2 : sf == 3 ? 3 : 1; have(hs); const uint32_t v = b[0] | (hs > 1 ? b[1] << 8 : 0) | (hs > 2 ? b[2] << 16 : 0); bytes = v >> (hs == 1 ? 3 : 4); b += hs; have(lt ? 1 : bytes); if (lt) { lit.assign(bytes, *b++); } else { lit.assign(b, b + bytes); b += bytes; } }
            else { const int hs = sf < 2 ? 3 : sf + 2, w = sf < 2 ? 10 : sf == 2 ? 14 : 18; have(hs); uint64_t v = 0; for (int i = 0; i < hs; i++) v |= uint64_t(b[i]) << (8 * i); bytes = size_t(v >> 4 & ((1u << w) - 1)); size_t packed = size_t(v >> (4 + w) & ((1u << w) - 1)); b += hs; have(packed); const uint8_t* e = b + packed; if (lt == 2) b += huf.read(b, packed); lit.resize(bytes);
                if (!sf) huf.decode(b, size_t(e - b), lit.data(), bytes); else { if (e - b < 6) bad(); const size_t each = (bytes + 3) / 4; const uint8_t* s = b + 6; for (int i = 0; i < 4; i++) { const size_t c = i < 3 ? size_t(b[2 * i] | b[2 * i + 1] << 8) : size_t(e - s); if (c > size_t(e - s) || each * i > bytes) bad(); huf.decode(s, c, lit.data() + each * i, i < 3 ? std::min(each, bytes - each * i) : bytes - each * 3); s += c; } } b = e; }
            have(1); uint32_t seqs = *b++; if (seqs >= 128) { have(2); if (seqs < 255) seqs = (seqs - 128) << 8 | *b++; else { seqs = (b[0] | b[1] << 8) + 0x7F00; b += 2; } } size_t from = 0;
            if (seqs) { have(1); const int modes = *b++; auto table = [&](Fse& f, int mode, const int* prob, int count, int log, int most, int symbols) { if (mode == 0) f.build(prob, count, log); else if (mode == 1) { have(1); f.single(*b++); } else if (mode == 2) b += f.read(b, size_t(end - b), most, symbols); else if (f.sym.empty()) bad(); };
                table(ll, modes >> 6, LL_P, 36, 6, 9, 36); table(of, modes >> 4 & 3, OF_P, 29, 5, 8, 32); table(ml, modes >> 2 & 3, ML_P, 53, 6, 9, 53); if (b >= end) bad(); Backward r(b, size_t(end - b)); uint32_t sl = r.get(ll.log), so = r.get(of.log), sm = r.get(ml.log);
                for (uint32_t i = 0; i < seqs; i++) { const int oc = of.sym[so], mc = ml.sym[sm], lc = ll.sym[sl]; if (oc > 31 || mc > 52 || lc > 35) bad(); const uint64_t ov = (uint64_t(1) << oc) + r.get(oc); const size_t m = mc < 32 ? size_t(mc + 3) : size_t(ML_V[mc - 32]) + r.get(ML_B[mc - 32]), l = lc < 16 ? size_t(lc) : size_t(LL_V[lc - 16]) + r.get(LL_B[lc - 16]);
                    uint64_t off; if (ov > 3) { off = ov - 3; rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = off; } else { const int k = int(ov) - 1 + (l == 0); off = k == 3 ? rep[0] - 1 : rep[k]; if (k) { if (k > 1) rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = off; } }
                    if (l > lit.size() - from) bad(); out.insert(out.end(), lit.begin() + from, lit.begin() + from + l); from += l; if (!off || off > out.size() - start) bad(); for (size_t j = 0; j < m; j++) out.push_back(out[out.size() - off]);
                    if (i + 1 < seqs) { sl = ll.base[sl] + r.get(ll.bits[sl]); sm = ml.base[sm] + r.get(ml.bits[sm]); so = of.base[so] + r.get(of.bits[so]); } if (r.at < 0) bad(); } if (r.at) bad(); }
            out.insert(out.end(), lit.begin() + from, lit.end());
        }
        if (d & 4) at += 4;
    }
    return out;
}
} // namespace b4a::zstd
