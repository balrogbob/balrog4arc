// The second part of Qwen3-TTS's sound decoder on the card: 50 rows of 1024 a second become 24,000 values, 8, 5, 4 and 3 times as long in turn, with the kernels of ACE-Step's
// decoder (vae_oobleck.hpp). It looks back only, and at most 32 rows. After Qwen3TTSTokenizerV2Decoder (Apache-2.0); the code is our own.
#pragma once
#include "host_tts.hpp"
#include "vae_oobleck.hpp"

namespace b4a::tts {
using ace::Memory; using ace::Carrier; using ace::Sound; using ace::half;
class VoiceDecoder {
    struct Conv { half* w = nullptr; float* b = nullptr; }; struct Curve { float *turns = nullptr, *share = nullptr; }; struct Unit { Curve s1, s2; Conv c1, c2; }; struct Stage { Curve s; Conv up; Unit u[3]; };
    static constexpr int GROWS[4] = {8, 5, 4, 3}, WIDTH[5] = {1536, 768, 384, 192, 96}, PIECE = 256, EACH = 480;  // EACH: values for a row
public:
    static constexpr int OVER = 32;  // so many rows before a piece are needed for it to fit exactly
    VoiceDecoder(sycl::queue& q, const SafeTensors& f) : q_(q), mem_(q), way_(q), f_(f) {
        const std::string d = "decoder.decoder."; in_ = conv(d + "0.conv", FRONT, 1536, 7);
        for (int i = 0; i < 4; i++) { const std::string p = d + std::to_string(i + 1) + ".block."; const int C = WIDTH[i + 1]; stage_[i].s = curve(p + "0", WIDTH[i]); stage_[i].up = longer(p + "1.conv", WIDTH[i], C, GROWS[i]); for (int k = 0; k < 3; k++) { const std::string u = p + std::to_string(k + 2) + "."; auto& r = stage_[i].u[k]; r.s1 = curve(u + "act1", C); r.c1 = conv(u + "conv1.conv", C, C, 7); r.s2 = curve(u + "act2", C); r.c2 = conv(u + "conv2.conv", C, C, 1); } }
        end_ = curve(d + "5", 96); out_ = conv(d + "6.conv", 96, 1, 7); const int n = PIECE + OVER; const size_t size = std::max({Sound{nullptr, 96, n * EACH}.size(), Sound{nullptr, 1536, n}.size(), Sound{nullptr, 768, n * 8}.size(), Sound{nullptr, 384, n * 40}.size(), Sound{nullptr, 192, n * 160}.size()}); for (auto& r : room_) r = mem_.dev<half>(size); ears_ = mem_.dev<float>(size_t(n) * EACH * 2);
    }
    size_t vram() const { return mem_.used; }
    // rows: [n][1024], of which the first `before` were decoded already and only are what the others look back at.
    Rows decode(const Rows& rows, size_t before = 0) const {
        const size_t n = rows.size() / FRONT; if (n <= before) return {}; Rows all((n - before) * EACH);
        for (size_t at = before; at < n; at += PIECE) { const size_t from = at > OVER ? at - OVER : 0, last = std::min(n, at + PIECE); run(&rows[from * FRONT], int(last - from)); Rows two((last - at) * EACH * 2); way_.down(ears_ + (at - from) * EACH * 2, two.data(), two.size() * 4); for (size_t i = 0; i < two.size() / 2; i++) { const float v = two[i * 2]; if (!std::isfinite(v)) throw std::runtime_error("the sound decoder met a value beyond fp16's range"); all[(at - before) * EACH + i] = std::clamp(v, -1.0f, 1.0f); } }
        return all;
    }
private:
    void run(const float* rows, int n) const { using namespace ace;
        Sound a{room_[0], FRONT, n}; std::vector<sycl::half> h(a.size(), sycl::half(0.0f)); for (int t = 0; t < n; t++) for (int c = 0; c < FRONT; c++) h[size_t(c / 16) * a.plane() + size_t(t + EDGE) * 16 + c % 16] = rows[size_t(t) * FRONT + c]; way_.up(h.data(), a.p, h.size() * 2);
        half *x = room_[1], *y = room_[0], *z = room_[2]; Sound s{x, 1536, n}; clear_ends(q_, s); convolve<7, To::Store>(q_, in_.w, in_.b, a, s, 1, nullptr, 6);
        for (int i = 0; i < 4; i++) { auto& g = stage_[i]; Sound t{y, s.c, s.n}; clear_ends(q_, t); snake(q_, s, g.s.turns, g.s.share, t); Sound b{x, WIDTH[i + 1], s.n * GROWS[i]}; clear_ends(q_, b); lengthen(q_, g.up.w, g.up.b, t, b, GROWS[i], 0);
            Sound u{y, b.c, b.n}, v{z, b.c, b.n}; clear_ends(q_, u); clear_ends(q_, v); int apart = 1; for (auto& r : g.u) { snake(q_, b, r.s1.turns, r.s1.share, u); convolve<7, To::Store>(q_, r.c1.w, r.c1.b, u, v, apart, nullptr, 6); snake(q_, v, r.s2.turns, r.s2.share, u); convolve<1, To::Add>(q_, r.c2.w, r.c2.b, u, b); apart *= 3; } s = b; }
        Sound t{y, 96, s.n}; clear_ends(q_, t); snake(q_, s, end_.turns, end_.share, t); Sound o{z, 16, s.n}; convolve<7, To::Ears>(q_, out_.w, out_.b, t, o, 1, ears_, 6);
    }
    Conv conv(const std::string& n, int in, int out, int places) { const auto w = checked(f_, n + ".weight", size_t(out) * in * places); const int O = (out + 15) / 16 * 16; Rows m(size_t(O) * places * in, 0.0f); for (int o = 0; o < out; o++) for (int s = 0; s < places; s++) for (int k = 0; k < in; k++) m[(size_t(o) * places + s) * in + k] = w[(size_t(o) * in + k) * places + s]; auto b = checked(f_, n + ".bias", size_t(out)); b.resize(size_t(O), 0.0f); return {mem_.put<half>(moss::pack_half(m.data(), size_t(O), size_t(places) * in, false)), mem_.put<float>(b)}; }
    Conv longer(const std::string& n, int in, int out, int S) { const auto w = checked(f_, n + ".weight", size_t(in) * out * 2 * S); Rows m(size_t(out) * 2 * S * in); for (int k = 0; k < in; k++) for (int o = 0; o < out; o++) for (int r = 0; r < S; r++) for (int j = 0; j < 2; j++) m[((size_t(o) * S + r) * 2 + j) * in + k] = w[(size_t(k) * out + o) * 2 * S + r + j * S]; return {mem_.put<half>(moss::pack_half(m.data(), size_t(out), size_t(2 * S) * in, false)), mem_.put<float>(checked(f_, n + ".bias", size_t(out)))}; }
    Curve curve(const std::string& n, int c) { auto a = checked(f_, n + ".alpha", size_t(c)), b = checked(f_, n + ".beta", size_t(c)); for (auto& v : a) v = float(std::exp(double(v)) / 3.14159265358979323846); for (auto& v : b) v = float(1 / (std::exp(double(v)) + 1e-9)); return {mem_.put<float>(a), mem_.put<float>(b)}; }
    sycl::queue& q_; Memory mem_; mutable Carrier way_; const SafeTensors& f_; Conv in_, out_; Curve end_; Stage stage_[4]; half* room_[3]; float* ears_;
};
} // namespace b4a::tts
