// LTX-2.5's transformer from its int8 .safetensors file: 48 blocks through which a video's rows and its sound's rows pass side by side. In each block both look at themselves,
// at the prompt and at each other. All blocks take 18.5 GB, more than the card has: as many as fit stay there, the rest lie packed in system RAM and come over one
// by one in every step. The forward pass follows Hugging Face diffusers' transformer_ltx2.py (Apache-2.0); the code is our own.
#pragma once
#include <immintrin.h>
#include <map>
#include "arena.hpp"
#include "carry_ace.hpp"
#include "kernels_video.hpp"
#include "moss_weights.hpp"

namespace b4a::video {
using ace::Carrier; using ace::carry;
constexpr int BLOCKS = 48, VD = 4096, AD = 2048, VF = 16384, AF = 8192, LAT = 128, WORDS = 1024, CHUNK = 4096;  // CHUNK: tokens at a time in the wide layers, which bounds the memory they need
inline int pad(int n) { return (n + PAD - 1) / PAD * PAD; }

// Everything a block needs in one piece of memory, each part at a multiple of 256 bytes. The same walk through the parts either only measures them or also fills them from the file.
struct M8 { size_t w = 0, s = 0, b = 0; };  // weights, scales, bias
struct Look { M8 q, k, v, o; size_t qn = 0, kn = 0, gw = 0, gb = 0; }; struct Wide { M8 up, down; };
class Packer {
public:
    Packer(const SafeTensors* f, uint8_t* to) : f_(f), to_(to) {}
    size_t size = 0;
    Look look(const std::string& n, int DQ, int DK, int H, int DO) {  // DQ, DK: width of what asks and of what is looked at; H: channels per head; DO: width of the result
        Look l; const int D = VH * H; l.q = m8(n + "to_q", D, DQ, true); l.k = m8(n + "to_k", D, DK, true); l.v = m8(n + "to_v", D, DK, true); l.o = m8(n + "to_out.0", DO, D, true);
        l.qn = floats(n + "q_norm.weight", D, float(1 / std::sqrt(double(H)))); l.kn = floats(n + "k_norm.weight", D); l.gb = floats(n + "to_gate_logits.bias", VH); l.gw = place(size_t(VH) * DQ * 2); if (to_) { const auto w = f_->floats(n + "to_gate_logits.weight"); if (w.size() != size_t(VH) * DQ) throw std::runtime_error(n + "to_gate_logits has an unexpected size"); const auto h = pack_half(w.data(), VH, size_t(DQ), false); std::memcpy(to_ + l.gw, h.data(), h.size() * 2); }
        return l; }
    Wide wide(const std::string& n, int D, int F, bool bias) { return {m8(n + "net.0.proj", F, D, bias), m8(n + "net.2", D, F, bias)}; }
    size_t place(size_t bytes) { const size_t at = size; size += (bytes + 255) & ~size_t(255); return at; }
    size_t floats(const std::string& n, int count, float times = 1.0f, bool there = true) { const size_t at = place(size_t(count) * 4); if (to_) { std::vector<float> v(size_t(count), 0.0f); if (there) v = f_->floats(n); if (v.size() != size_t(count)) throw std::runtime_error(n + " has an unexpected size"); for (auto& x : v) x *= times; std::memcpy(to_ + at, v.data(), v.size() * 4); } return at; }
    M8 m8(const std::string& n, int N, int K, bool bias) { M8 m; m.w = place(size_t(N) * K); m.s = place(size_t(N) * 4); if (to_) { const auto p = load_matrix(*f_, n, size_t(N), size_t(K)); std::memcpy(to_ + m.w, p.w.data(), p.w.size()); std::memcpy(to_ + m.s, p.scale.data(), p.scale.size() * 4); } m.b = floats(n + ".bias", N, 1.0f, bias); return m; }
private:
    const SafeTensors* f_; uint8_t* to_;
};
struct Parts { Look self, text, sound_self, sound_text, from_sound, from_video; Wide ff, sound_ff; };
inline Parts walk(Packer& p, const std::string& n) { Parts b; b.self = p.look(n + "attn1.", VD, VD, 128, VD); b.text = p.look(n + "attn2.", VD, VD, 128, VD); b.ff = p.wide(n + "ff.", VD, VF, false); b.sound_self = p.look(n + "audio_attn1.", AD, AD, 64, AD); b.sound_text = p.look(n + "audio_attn2.", AD, AD, 64, AD); b.sound_ff = p.wide(n + "audio_ff.", AD, AF, true); b.from_sound = p.look(n + "audio_to_video_attn.", VD, AD, 64, VD); b.from_video = p.look(n + "video_to_audio_attn.", AD, VD, 64, AD); return b; }

// The kernels of a block over buffers for S rows. Everything that is only needed for a moment shares its memory.
struct Room { int S = 0; half *y, *a, *q, *k, *k2; bf16 *v, *v2; int8_t* bytes; float *scale, *gate, *gate2; int* none; half* q2; };
class Runner {
public:
    Runner(sycl::queue& q, Room r) : q_(q), r_(r) {}
    // What asks: x normalized, times mul plus add (set number by[token] of them). Leaves the queries in q and each head's gate in g.
    template <int DQ, int H> void ask(const uint8_t* w, const Look& l, const float* x, const float* mul, const float* add, const int* by, const half* rope, int S, half* qs, float* g, bool ready = false) {
        if (!ready) quantize<DQ, 1, float, false, true>(q_, x, mul, add, S, r_.bytes, r_.scale, by); mat<DQ>(w, l.q, VH * H, S); turn<H, false>(q_, r_.y, f(w, l.q.b), f(w, l.qn), rope, S, qs);
        to_half<1>(q_, x, mul, add, DQ, S, r_.a, by); dense<Out::Float>(q_, reinterpret_cast<const half*>(w + l.gw), f(w, l.gb), r_.a, DQ, VH, S, g); }
    template <int DK, int H, int NORM> void show(const uint8_t* w, const Look& l, const float* x, const float* mul, const float* add, const int* by, const half* rope, int S, half* ks, bf16* vs) {
        quantize<DK, NORM, float, false, true>(q_, x, mul, add, S, r_.bytes, r_.scale, by); mat<DK>(w, l.k, VH * H, S); turn<H, true>(q_, r_.y, f(w, l.k.b), f(w, l.kn), rope, S, ks); mat<DK>(w, l.v, VH * H, S); values<H>(q_, r_.y, f(w, l.v.b), S, vs); }
    template <int H, int DO> void answer(const uint8_t* w, const Look& l, const half* qs, const half* ks, const bf16* vs, const float* g, int S, int K, int n, float* x, const float* gate, const int* by) {
        attend<H>(q_, qs, ks, vs, g, S, K, n, r_.a); quantize<VH * H, 0, half>(q_, r_.a, nullptr, nullptr, S, r_.bytes, r_.scale); matrix<VH * H, Tail::By>(q_, i8(w, l.o.w), f(w, l.o.s), DO, r_.bytes, r_.scale, S, x, gate, nullptr, nullptr, 0, by); }
    template <int D, int H> void self(const uint8_t* w, const Look& l, float* x, const float* mul, const float* add, const float* gate, const int* by, const half* rope, int S, int n) {
        show<D, H, 1>(w, l, x, mul, add, by, rope, S, r_.k, r_.v); ask<D, H>(w, l, x, mul, add, by, rope, S, r_.q, r_.gate, true); answer<H, D>(w, l, r_.q, r_.k, r_.v, r_.gate, S, S, n, x, gate, by); }
    template <int D, int F> void wide(const uint8_t* w, const Wide& l, float* x, const float* mul, const float* add, const float* gate, const int* by, int S) {
        for (int t = 0; t < S; t += CHUNK) { const int n = std::min(CHUNK, S - t); float* X = x + size_t(t) * D; quantize<D, 1, float, false, true>(q_, X, mul, add, n, r_.bytes, r_.scale, by + t); matrix<D, Tail::Gelu>(q_, i8(w, l.up.w), f(w, l.up.s), F, r_.bytes, r_.scale, n, r_.y, f(w, l.up.b));
            quantize<F, 0, half>(q_, r_.y, nullptr, nullptr, n, r_.bytes, r_.scale); matrix<F, Tail::By>(q_, i8(w, l.down.w), f(w, l.down.s), D, r_.bytes, r_.scale, n, X, gate, nullptr, nullptr, 0, by + t); } }
    static const float* f(const uint8_t* w, size_t at) { return reinterpret_cast<const float*>(w + at); }
    static const int8_t* i8(const uint8_t* w, size_t at) { return reinterpret_cast<const int8_t*>(w + at); }
    Room& room() { return r_; }
private:
    template <int K> void mat(const uint8_t* w, const M8& m, int N, int S) { matrix<K, Tail::Store>(q_, i8(w, m.w), f(w, m.s), N, r_.bytes, r_.scale, S, r_.y); }
    sycl::queue& q_; Room r_;
};

// The turns of rows by their place, [token][cos of D / 2 | sin of D / 2] in fp16. at: [token][axes], each a fraction of what the model knows. The slowest frequencies come first.
inline std::vector<uint16_t> turns(const std::vector<double>& at, int axes, int S, int D) {
    const int half_ = D / 2, F = D / (2 * axes), skip = half_ - F * axes; std::vector<double> fr(size_t(F), 0.0); for (int i = 0; i < F; i++) fr[size_t(i)] = double(float(std::pow(10000.0, double(i) / (F - 1)) * 3.14159265358979323846 / 2)); std::vector<uint16_t> o(size_t(S) * D); const int n = int(at.size()) / axes;
    spread(size_t(S), [&](size_t t) { auto put = [&](size_t i, double v) { const sycl::half h = float(v); std::memcpy(&o[t * D + i], &h, 2); }; for (int i = 0; i < half_; i++) { put(size_t(i), 1); put(size_t(half_ + i), 0); } if (int(t) < n) for (int i = 0; i < F; i++) for (int a = 0; a < axes; a++) { const double g = double(float(at[t * axes + a]) * 2 - 1) * fr[size_t(i)]; put(size_t(skip + i * axes + a), std::cos(g)); put(size_t(half_ + skip + i * axes + a), std::sin(g)); } });
    return o;
}

// The small networks that turn a time into shifts and scales. Their matrices stay in RAM as bf16; results are kept, since the same times come again with every video.
class Clock {
public:
    Clock(const SafeTensors& f, const std::string& n, int D, int out) { const std::string e = n + ".emb.timestep_embedder."; w1_ = raw(f, e + "linear_1.weight", size_t(D) * 256); w2_ = raw(f, e + "linear_2.weight", size_t(D) * D); w3_ = raw(f, n + ".linear.weight", size_t(out) * D); b1_ = f.floats(e + "linear_1.bias"); b2_ = f.floats(e + "linear_2.bias"); b3_ = f.floats(n + ".linear.bias"); }
    struct Time { std::vector<float> own, all; };  // own: [D], for the way out; all: [out]
    const Time& at(float t) { auto i = known_.find(t); if (i != known_.end()) return i->second; std::vector<float> x(256); for (int j = 0; j < 128; j++) { const double a = double(t) * 1000 * std::pow(10000.0, -j / 128.0); x[size_t(j)] = float(std::cos(a)); x[size_t(128 + j)] = float(std::sin(a)); }
        Time o; auto y = times(w1_, b1_, x); curve(y); o.own = times(w2_, b2_, y); y = o.own; curve(y); o.all = times(w3_, b3_, y); if (known_.size() > 64) known_.clear(); return known_[t] = std::move(o); }
private:
    static std::vector<uint16_t> raw(const SafeTensors& f, const std::string& n, size_t count) { auto& t = f.at(n); if (t.type != "BF16" || t.count() != count) throw std::runtime_error(n + " is not bf16 of the expected size"); std::vector<uint16_t> v(count); f.read(t, v.data(), 0, t.bytes); return v; }
    static void curve(std::vector<float>& x) { for (auto& v : x) v = v / (1.0f + std::exp(-v)); }
    friend class Reader;
    __attribute__((target("avx2,fma"))) static float row(const uint16_t* w, const float* x, size_t n) { __m256 s = _mm256_setzero_ps(); for (size_t i = 0; i < n; i += 8) s = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i))), 16)), _mm256_loadu_ps(x + i), s); alignas(32) float v[8]; _mm256_store_ps(v, s); return v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6] + v[7]; }
    static std::vector<float> times(const std::vector<uint16_t>& w, const std::vector<float>& b, const std::vector<float>& x) { const size_t K = x.size(); std::vector<float> y(b.size()); spread((y.size() + 255) / 256, [&](size_t j) { for (size_t r = j * 256; r < std::min(y.size(), (j + 1) * 256); r++) y[r] = row(&w[r * K], x.data(), K) + b[r]; }); return y; }
    std::vector<uint16_t> w1_, w2_, w3_; std::vector<float> b1_, b2_, b3_; std::map<float, Time> known_;
};

// What a prompt has become: 1,024 rows for the video and as many for the sound.
struct Words { std::vector<float> video, sound; };  // [1024][4096], [1024][2048]
// The rows that pass through the transformer together. place: where each video row is, [token][seconds, row in pixels, column in pixels] from the middle of what it covers.
struct Scene { int video = 0, sound = 0; std::vector<double> place, when; std::vector<int> set; std::vector<float> marked; };  // when: the seconds of the sound's rows. set: which of a step's times a video row has. marked: 1 for rows that stand for a single frame

class Engine;
// What Windows can still hand out, RAM and page file together. It counts the card's memory, too, so a block is never held in both places for longer than its way over.
inline uint64_t spare_commit() { MEMORYSTATUSEX m{}; m.dwLength = sizeof m; GlobalMemoryStatusEx(&m); return m.ullAvailPageFile; }

// The packed blocks and the small parts, in system RAM. They stay when the card's memory is needed for something else. The last blocks lie in pinned memory, from where the card
// can fetch them in every step.
class Model {
    friend class b4a::video::Engine;
public:
    // count: how many of the blocks, for tests.
    Model(sycl::queue q, const std::string& path, const std::function<bool(int, int)>& step = {}, int count = BLOCKS) : count_(count), q_(std::move(q)), f_(path) {
        for (const char* p : {"model.diffusion_model.", "diffusion_model.", ""}) { f_.prefix = p; if (f_.find("patchify_proj.weight")) break; }
        if (!f_.find("transformer_blocks.47.audio_to_video_attn.to_q.weight_scale") || !f_.find("av_ca_a2v_gate_adaln_single.linear.weight") || !f_.find("transformer_blocks.0.prompt_scale_shift_table")) throw std::runtime_error(path + " is not an int8 LTX-2.5 transformer with rotated rows");
        { Packer p(nullptr, nullptr); parts_ = walk(p, ""); size_ = p.size; } if (const uint64_t need = uint64_t(size_) * count_ + 4096 * MiB, have = spare_commit(); have < need) throw std::runtime_error("the video model needs " + fmt_gib(need) + " of free memory (RAM and page file), but Windows has only " + fmt_gib(have) + " left: close some programs");
        blocks_.resize(BLOCKS); tables_.resize(BLOCKS);
        for (int i = 0; i < count_; i++) { if (step && !step(i, BLOCKS)) throw std::runtime_error("stopped"); const std::string n = "transformer_blocks." + std::to_string(i) + "."; blocks_[size_t(i)] = i < count_ - PINNED ? std::shared_ptr<uint8_t>(new uint8_t[size_], std::default_delete<uint8_t[]>()) : pinned(); Packer p(&f_, blocks_[size_t(i)].get()); walk(p, n); Tables& t = tables_[size_t(i)];
            t.v = vec(n + "scale_shift_table", 9 * VD); t.a = vec(n + "audio_scale_shift_table", 9 * AD); t.vp = vec(n + "prompt_scale_shift_table", 2 * VD); t.ap = vec(n + "audio_prompt_scale_shift_table", 2 * AD); t.vc = vec(n + "scale_shift_table_a2v_ca_video", 5 * VD); t.ac = vec(n + "scale_shift_table_a2v_ca_audio", 5 * AD);
            const char* outs[] = {"attn1.to_out.0", "attn2.to_out.0", "audio_to_video_attn.to_out.0", "audio_attn1.to_out.0", "audio_attn2.to_out.0", "video_to_audio_attn.to_out.0", "audio_ff.net.2"}; for (int k = 0; k < 7; k++) t.b[k] = vec(n + outs[k] + ".bias", k < 3 ? VD : AD); }
        const char* names[] = {"adaln_single", "audio_adaln_single", "prompt_adaln_single", "audio_prompt_adaln_single", "av_ca_video_scale_shift_adaln_single", "av_ca_a2v_gate_adaln_single", "av_ca_audio_scale_shift_adaln_single", "av_ca_v2a_gate_adaln_single"}; const int wide[] = {VD, AD, VD, AD, VD, VD, AD, AD}, many[] = {9, 9, 2, 2, 4, 1, 4, 1};
        for (int i = 0; i < 8; i++) clocks_.emplace_back(f_, names[i], wide[i], wide[i] * many[i]);
        in_ = small("patchify_proj", VD, LAT); auto mark = vec("keyframes_abs_pos_embedding", VD); { std::vector<float> w(size_t(VD) * (LAT + 16), 0.0f); for (size_t r = 0; r < VD; r++) { std::copy_n(&in_.w[r * LAT], LAT, &w[r * (LAT + 16)]); w[r * (LAT + 16) + LAT] = mark[r]; } in_.w = std::move(w); }  // one column more adds the mark of single frames
        sound_in_ = small("audio_patchify_proj", AD, LAT); out_ = small("proj_out", LAT, VD); sound_out_ = small("audio_proj_out", LAT, AD); last_ = vec("scale_shift_table", 2 * VD); sound_last_ = vec("audio_scale_shift_table", 2 * AD);
        if (step) step(BLOCKS, BLOCKS);
    }
    size_t ram() const { return size_ * size_t(count_); }
    bool whole() const { for (int i = 0; i < count_; i++) if (!blocks_[size_t(i)]) return false; return true; }  // false: a block could not be brought back from the card
private:
    static constexpr int PINNED = 20;  // 7.7 GB
    std::shared_ptr<uint8_t> pinned() { uint8_t* p = static_cast<uint8_t*>(sycl::aligned_alloc_host(4096, size_, q_)); if (!p) throw std::runtime_error("no pinned system RAM for the video model's blocks"); sycl::queue q = q_; return {p, [q](uint8_t* x) { sycl::free(x, q); }}; }
    int count_;
    struct Tables { std::vector<float> v, a, vp, ap, vc, ac, b[7]; }; struct Small { std::vector<float> w, b; };
    std::vector<float> vec(const std::string& n, size_t size) const { auto v = f_.floats(n); if (v.size() != size) throw std::runtime_error(n + " has an unexpected size"); return v; }
    Small small(const std::string& n, size_t N, size_t K) const { return {vec(n + ".weight", N * K), vec(n + ".bias", N)}; }
    sycl::queue q_; SafeTensors f_; Parts parts_; size_t size_ = 0; std::vector<std::shared_ptr<uint8_t>> blocks_; std::vector<Tables> tables_; std::vector<Clock> clocks_; Small in_, sound_in_, out_, sound_out_; std::vector<float> last_, sound_last_;
};

class Engine {
public:
    // most_video, most_sound: rows there is to be room for. reserve: video memory to leave free. at_most: how many blocks may stay on the card, for tests.
    Engine(Model& m, int most_video, int most_sound, uint64_t reserve = 768 * MiB, int at_most = 0) : m_(m), q_(m.q_), vram_(m.q_, reserve), way_(q_), V_(pad(most_video)), A_(pad(most_sound)) {
        const size_t V = size_t(V_), A = size_t(A_), M = std::max<size_t>({V, A, WORDS}), C = std::min<size_t>(M, CHUNK); std::vector<std::pair<void**, Slot>> all; auto want = [&](auto*& p, size_t n, const char* what) { all.push_back({reinterpret_cast<void**>(&p), vram_.plan(n * sizeof(*p), what)}); }; Room r; r.S = int(M);
        want(x_, V * VD, "the video's rows"); want(s_, A * AD, "the sound's rows"); want(words_, size_t(WORDS) * VD, "the prompt"); want(sound_words_, size_t(WORDS) * AD, "the prompt"); want(r.y, std::max(M * VD, C * VF), "working memory"); want(r.bytes, std::max(M * VD, C * VF), "working memory"); want(r.a, M * VD, "working memory"); want(r.q, M * VD, "working memory"); want(r.k, M * VD, "working memory"); want(r.v, M * VD, "working memory");
        want(r.q2, std::max(V, A) * AD, "working memory"); want(r.k2, V * AD, "working memory"); want(r.v2, V * AD, "working memory"); want(r.scale, M, "working memory"); want(r.gate, M * VH, "working memory"); want(r.gate2, M * VH, "working memory"); want(r.none, M, "working memory"); want(set_, V, "working memory");
        want(rope_, V * VD, "the rows' places"); want(rope_a_, A * AD, "the rows' places"); want(rope_vc_, V * AD, "the rows' places"); want(turn_, TURN * BLOCKS + LAST, "shifts and scales"); want(latent_, std::max(V, A) * LAT, "the latents");
        want(in_.w, size_t(VD) * (LAT + 16), "the way in"); want(in_.b, VD, "the way in"); want(sin_.w, size_t(AD) * LAT, "the way in"); want(sin_.b, AD, "the way in"); want(out_.w, size_t(VD) * LAT, "the way out"); want(out_.b, LAT, "the way out"); want(sout_.w, size_t(AD) * LAT, "the way out"); want(sout_.b, LAT, "the way out");
        const int all_ = m.count_; const int want_here = at_most > 0 ? std::min(at_most, all_) : all_; const Slot place = vram_.plan(m.size_, "the place for blocks that come and go");
        vram_.commit(); for (auto& [p, s] : all) *p = vram_.ptr(s); travel_ = vram_.ptr(place); run_ = std::make_unique<Runner>(q_, r);
        // One block after the other moves to the card, and its RAM is given back, until the card is full or Windows begins to move something out. 6 GiB of commit stay free: the part that makes the latents larger needs about 3.
        try {
            for (int i = 0; i < want_here && spare_commit() > m.size_ + 6144 * MiB; i++) {
                std::unique_ptr<VramArenas> v; uint8_t* to; try { v = std::make_unique<VramArenas>(q_, reserve, (m.size_ + 63) / 64 * 64); const Slot s = v->plan(m.size_, "a block"); v->commit(); to = v->ptr(s); } catch (const BudgetError&) { break; }
                way_.up(m.blocks_[size_t(i)].get(), to, m.size_); here_blocks_.push_back(std::move(v)); at_.push_back(to); m.blocks_[size_t(i)].reset(); stay_ = i + 1;
            }
            for (int i = stay_; i < all_ - Model::PINNED; i++) { auto p = m.pinned(); std::memcpy(p.get(), m.blocks_[size_t(i)].get(), m.size_); m.blocks_[size_t(i)] = std::move(p); }
        } catch (...) { home(); throw; }
        put(in_, m.in_, VD, LAT + 16); put(sin_, m.sound_in_, AD, LAT); put(out_, m.out_, LAT, VD); put(sout_, m.sound_out_, LAT, AD); std::vector<int> z(M, 0); way_.up(z.data(), r.none, z.size() * 4);
    }
    ~Engine() { try { q_.wait(); } catch (...) {} home(); }
    Engine(const Engine&) = delete; Engine& operator=(const Engine&) = delete;
    int stay() const { return stay_; }
    uint64_t vram() const { return vram_.planned() + uint64_t(stay_) * m_.size_; }
    std::string moved() const { return vram_.moved(); }
    bool fits(int video, int sound) const { return pad(video) <= V_ && pad(sound) <= A_; }

    void words(const Words& w) { if (w.video.size() != size_t(WORDS) * VD || w.sound.size() != size_t(WORDS) * AD) throw std::runtime_error("the prompt has an unexpected size"); q_.wait(); way_.up(w.video.data(), words_, w.video.size() * 4); way_.up(w.sound.data(), sound_words_, w.sound.size() * 4); }
    void scene(Scene s) {
        if (!fits(s.video, s.sound) || s.video < 1 || s.sound < 1) throw std::runtime_error("this video takes " + std::to_string(s.video) + " rows, more than there is room for"); q_.wait(); here_ = std::move(s); const Scene& c = here_; const int V = pad(c.video), A = pad(c.sound);
        std::vector<double> p(size_t(c.video) * 3), t(size_t(c.video)), a(size_t(c.sound)); for (size_t i = 0; i < size_t(c.video); i++) { t[i] = p[i * 3] = c.place[i * 3] / 20; p[i * 3 + 1] = c.place[i * 3 + 1] / 2048; p[i * 3 + 2] = c.place[i * 3 + 2] / 2048; } for (size_t i = 0; i < a.size(); i++) a[i] = c.when[i] / 20;
        auto up = [&](const std::vector<uint16_t>& h, half* to) { way_.up(h.data(), to, h.size() * 2); }; up(turns(p, 3, V, VD), rope_); up(turns(t, 1, V, AD), rope_vc_); up(turns(a, 1, A, AD), rope_a_); auto set = c.set; set.resize(size_t(V), 0); way_.up(set.data(), set_, set.size() * 4);
    }
    // One look at the noisy rows, [video][128] and [sound][128]: where to move them. times: of the video's sets, time: of the sound; 0 .. 1. sigma: the video's own time, which the prompt and the sound go by.
    // on(block) may stop the work by returning false; then the result is empty.
    bool step(const std::vector<float>& video, const std::vector<float>& sound, const std::vector<float>& times, float sigma, float time, std::vector<float>& to_video, std::vector<float>& to_sound, const std::function<bool(int)>& on = {}) {
        const int V = pad(here_.video), A = pad(here_.sound), n = here_.video, na = here_.sound; if (video.size() != size_t(n) * LAT || sound.size() != size_t(na) * LAT || times.empty() || times.size() > SETS) throw std::runtime_error("the rows of this step have an unexpected size"); shifts(times, sigma, time);
        { const size_t K = LAT + 16; std::vector<sycl::half> h(size_t(V) * K, sycl::half(0.0f)); for (size_t t = 0; t < size_t(n); t++) { for (size_t k = 0; k < LAT; k++) h[t * K + k] = video[t * LAT + k]; h[t * K + LAT] = here_.marked[t]; } Room& r = run_->room(); way_.up(h.data(), r.y, h.size() * 2); dense<Out::Float>(q_, in_.w, in_.b, r.y, int(K), VD, V, x_).wait();
            h.assign(size_t(A) * LAT, sycl::half(0.0f)); for (size_t i = 0; i < sound.size(); i++) h[i] = sound[i]; way_.up(h.data(), r.y, h.size() * 2); dense<Out::Float>(q_, sin_.w, sin_.b, r.y, LAT, AD, A, s_); }
        const int sets = int(times.size());
        for (int i = 0; i < m_.count_; i++) { const uint8_t* w = i < stay_ ? at_[size_t(i)] : travel_; if (i >= stay_) carry(q_, m_.blocks_[size_t(i)].get(), travel_, m_.size_); block(w, turn_ + TURN * size_t(i), sets, V, n, A, na); q_.wait_and_throw(); if (on && !on(i)) return false; }
        const float* t = turn_ + TURN * BLOCKS; Room& r = run_->room(); to_half<2>(q_, x_, t, t + size_t(SETS) * VD, VD, V, r.a, set_); dense<Out::Float>(q_, out_.w, out_.b, r.a, VD, LAT, V, latent_); to_video.resize(video.size()); way_.down(latent_, to_video.data(), to_video.size() * 4);
        t += size_t(SETS) * 2 * VD; to_half<2>(q_, s_, t, t + AD, AD, A, r.a); dense<Out::Float>(q_, sout_.w, sout_.b, r.a, AD, LAT, A, latent_); to_sound.resize(sound.size()); way_.down(latent_, to_sound.data(), to_sound.size() * 4);
        for (float v : to_video) if (!std::isfinite(v)) throw std::runtime_error("the video model gave a value that is not a number"); return true;
    }
private:
    // The blocks go back to system RAM, one after the other. What fails here is read from the disk again.
    void home() noexcept {
        for (size_t i = 0; i < here_blocks_.size(); i++) { try { auto p = int(i) >= m_.count_ - Model::PINNED ? m_.pinned() : std::shared_ptr<uint8_t>(new uint8_t[m_.size_], std::default_delete<uint8_t[]>()); way_.down(at_[i], p.get(), m_.size_); m_.blocks_[i] = std::move(p); } catch (...) {} here_blocks_[i].reset(); }
        here_blocks_.clear(); at_.clear(); stay_ = 0;
    }
    static constexpr size_t SETS = 4;  // times that rows of one step can have
    // Of each block, for the video: factors, shifts, and gates with their shifts, for each set of [self, prompt, wide]; then, once each, the prompt's factors and shifts, the same to look at the sound and its gate, and to be looked at by it. Then all of it for the sound.
    static constexpr size_t TURN = (12 * SETS + 8) * VD + 20 * size_t(AD), LAST = 2 * SETS * VD + 2 * size_t(AD);
    struct Fp16 { half* w; float* b; };
    void put(Fp16& to, const Model::Small& s, size_t N, size_t K) { const auto h = pack_half(s.w.data(), N, K, false); way_.up(h.data(), to.w, h.size() * 2); way_.up(s.b.data(), to.b, s.b.size() * 4); }
    // Order of the model's nine: shift, scale, gate to look at itself, the same for the wide layer, then for the prompt.
    static void three(const float* table, const float* time, size_t D, size_t sets, size_t s, const float* const (&bias)[3], float* o) {
        static const size_t from[3] = {0, 6, 3}; for (size_t k = 0; k < 3; k++) { const float *t = table + from[k] * D, *u = time + from[k] * D; float *mul = o + k * 4 * sets * D + s * D, *add = mul + sets * D, *g = o + k * 4 * sets * D + 2 * sets * D + s * 2 * D; for (size_t i = 0; i < D; i++) { add[i] = t[i] + u[i]; mul[i] = 1 + t[D + i] + u[D + i]; g[i] = t[2 * D + i] + u[2 * D + i]; g[D + i] = bias[k] ? g[i] * bias[k][i] : 0.0f; } } }
    void shifts(const std::vector<float>& times, float sigma, float time) {
        auto& c = m_.clocks_; std::vector<const Clock::Time*> v; for (float t : times) { c[0].at(t); } for (float t : times) v.push_back(&c[0].at(t)); const auto &a = c[1].at(time), &vp = c[2].at(sigma), &ap = c[3].at(time), &vc = c[4].at(time), &vg = c[5].at(time), &ac = c[6].at(sigma), &ag = c[7].at(sigma); std::vector<float> o(TURN * BLOCKS + LAST, 0.0f); const size_t D = VD, E = AD, N = SETS;
        spread(size_t(m_.count_), [&](size_t i) { const auto& t = m_.tables_[i]; float* p = &o[TURN * i]; for (size_t s = 0; s < v.size(); s++) three(t.v.data(), v[s]->all.data(), D, N, s, {t.b[0].data(), t.b[1].data(), nullptr}, p); float* q = p + 12 * N * D;
            for (size_t k = 0; k < D; k++) { q[k] = 1 + t.vp[D + k] + vp.all[D + k]; q[D + k] = t.vp[k] + vp.all[k]; q[2 * D + k] = 1 + t.vc[k] + vc.all[k]; q[3 * D + k] = t.vc[D + k] + vc.all[D + k]; q[4 * D + k] = t.vc[4 * D + k] + vg.all[k]; q[5 * D + k] = q[4 * D + k] * t.b[2][k]; q[6 * D + k] = 1 + t.vc[2 * D + k] + vc.all[2 * D + k]; q[7 * D + k] = t.vc[3 * D + k] + vc.all[3 * D + k]; }
            p = q + 8 * D; three(t.a.data(), a.all.data(), E, 1, 0, {t.b[3].data(), t.b[4].data(), t.b[6].data()}, p); q = p + 12 * E;
            for (size_t k = 0; k < E; k++) { q[k] = 1 + t.ap[E + k] + ap.all[E + k]; q[E + k] = t.ap[k] + ap.all[k]; q[2 * E + k] = 1 + t.ac[2 * E + k] + ac.all[2 * E + k]; q[3 * E + k] = t.ac[3 * E + k] + ac.all[3 * E + k]; q[4 * E + k] = t.ac[4 * E + k] + ag.all[k]; q[5 * E + k] = q[4 * E + k] * t.b[5][k]; q[6 * E + k] = 1 + t.ac[k] + ac.all[k]; q[7 * E + k] = t.ac[E + k] + ac.all[E + k]; } });
        float* l = &o[TURN * BLOCKS]; for (size_t s = 0; s < v.size(); s++) for (size_t k = 0; k < D; k++) { l[s * D + k] = 1 + m_.last_[D + k] + v[s]->own[k]; l[(N + s) * D + k] = m_.last_[k] + v[s]->own[k]; } l += 2 * N * D; for (size_t k = 0; k < E; k++) { l[k] = 1 + m_.sound_last_[E + k] + a.own[k]; l[E + k] = m_.sound_last_[k] + a.own[k]; }
        way_.up(o.data(), turn_, o.size() * 4);
    }
    void block(const uint8_t* w, const float* t, int, int V, int n, int A, int na) {
        Runner& r = *run_; Room& m = r.room(); const Parts& b = m_.parts_; const size_t D = VD, E = AD, N = SETS; const float *v2 = t + 4 * N * D, *v3 = v2 + 4 * N * D, *vq = v3 + 4 * N * D, *a1 = vq + 8 * D, *a2 = a1 + 4 * E, *a3 = a2 + 4 * E, *aq = a3 + 4 * E; const int* z = m.none;
        r.self<VD, 128>(w, b.self, x_, t, t + N * D, t + 2 * N * D, set_, rope_, V, n); r.self<AD, 64>(w, b.sound_self, s_, a1, a1 + E, a1 + 2 * E, z, rope_a_, A, na);
        r.show<VD, 128, 3>(w, b.text, words_, vq, vq + D, z, nullptr, WORDS, m.k, m.v); r.ask<VD, 128>(w, b.text, x_, v2, v2 + N * D, set_, nullptr, V, m.q, m.gate); r.answer<128, VD>(w, b.text, m.q, m.k, m.v, m.gate, V, WORDS, WORDS, x_, v2 + 2 * N * D, set_);
        r.show<AD, 64, 3>(w, b.sound_text, sound_words_, aq, aq + E, z, nullptr, WORDS, m.k, m.v); r.ask<AD, 64>(w, b.sound_text, s_, a2, a2 + E, z, nullptr, A, m.q, m.gate); r.answer<64, AD>(w, b.sound_text, m.q, m.k, m.v, m.gate, A, WORDS, WORDS, s_, a2 + 2 * E, z);
        // Both look at each other as they were before either has changed.
        r.show<AD, 64, 1>(w, b.from_sound, s_, aq + 6 * E, aq + 7 * E, z, rope_a_, A, m.k, m.v); r.ask<VD, 64>(w, b.from_sound, x_, vq + 2 * D, vq + 3 * D, z, rope_vc_, V, m.q, m.gate); r.show<VD, 64, 1>(w, b.from_video, x_, vq + 6 * D, vq + 7 * D, z, rope_vc_, V, m.k2, m.v2); r.ask<AD, 64>(w, b.from_video, s_, aq + 2 * E, aq + 3 * E, z, rope_a_, A, m.q2, m.gate2);
        r.answer<64, VD>(w, b.from_sound, m.q, m.k, m.v, m.gate, V, A, na, x_, vq + 4 * D, z); r.answer<64, AD>(w, b.from_video, m.q2, m.k2, m.v2, m.gate2, A, V, n, s_, aq + 4 * E, z);
        r.wide<VD, VF>(w, b.ff, x_, v3, v3 + N * D, v3 + 2 * N * D, set_, V); r.wide<AD, AF>(w, b.sound_ff, s_, a3, a3 + E, a3 + 2 * E, z, A);
    }
    Model& m_; sycl::queue& q_; VramArenas vram_; Carrier way_; int V_, A_, stay_ = 0; std::vector<uint8_t*> at_; uint8_t* travel_ = nullptr; std::vector<std::unique_ptr<VramArenas>> here_blocks_; std::unique_ptr<Runner> run_; Scene here_;
    float *x_, *s_, *words_, *sound_words_, *turn_, *latent_; half *rope_, *rope_a_, *rope_vc_; int* set_; Fp16 in_, sin_, out_, sout_;
};
} // namespace b4a::video
