// Loads a Qwen MoE GGUF: dense tensors and the hottest experts into VRAM arenas, the rest into pinned RAM.
#pragma once
#include <cmath>
#include "arena.hpp"
#include "gguf.hpp"
#include "dense_formats.hpp"
#include "ternary_format.hpp"
#include "mixed_format.hpp"
#include "kernels_wide.hpp"
#include <atomic>
#include <chrono>
#include <exception>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <thread>

namespace b4a {

// Calls f.template operator()<Fmt>() for table-based formats. Returns false for anything else.
template <class Fn> bool with_fmt(uint32_t t, Fn&& f) {
    switch (t) {
        case 16: f.template operator()<Fmt::IQ2_XXS>(); return true; case 17: f.template operator()<Fmt::IQ2_XS>(); return true;
        case 22: f.template operator()<Fmt::IQ2_S>(); return true;   case 18: f.template operator()<Fmt::IQ3_XXS>(); return true;
        case 21: f.template operator()<Fmt::IQ3_S>(); return true;   case 29: f.template operator()<Fmt::IQ1_M>(); return true;
        case 146: f.template operator()<Fmt::PTQ1_S>(); return true;   default: return false;
    }
}

inline uint64_t hash64(const void* p, uint64_t n) {
    uint64_t h[4] = {1, 2, 3, 4}; auto* b = static_cast<const uint8_t*>(p); constexpr uint64_t M = 0x9E3779B97F4A7C15ull;
    auto mix = [](uint64_t h, uint64_t v) { h = (h ^ v) * M; return h ^ (h >> 32); };
    for (; n >= 32; n -= 32, b += 32) { uint64_t v[4]; std::memcpy(v, b, 32); for (int i = 0; i < 4; i++) h[i] = mix(h[i], v[i]); }
    for (; n; n--, b++) h[0] = mix(h[0], *b);
    return mix(mix(mix(h[0], h[1]), h[2]), h[3]);
}

template <class Fn> void parallel_for(int n, Fn&& f, int max_threads = 64) {
    int nt = std::max(1, std::min({n, max_threads, int(std::thread::hardware_concurrency()) - 4})); std::atomic<int> next{0}; std::exception_ptr err; std::mutex m;
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; t++) ts.emplace_back([&] { try { for (int i; (i = next++) < n;) f(i); } catch (...) { std::lock_guard g(m); if (!err) err = std::current_exception(); next = n; } });
    for (auto& t : ts) t.join(); if (err) std::rethrow_exception(err);
}

inline uint64_t free_ram() {
#ifdef _WIN32
    MEMORYSTATUSEX s{}; s.dwLength = sizeof s; GlobalMemoryStatusEx(&s); return s.ullAvailPhys;
#else
    return uint64_t(sysconf(_SC_AVPHYS_PAGES)) * uint64_t(sysconf(_SC_PAGESIZE));
#endif
}

// Part of a runtime block that fills up row by row, such as a KV cache. Until then experts can lodge in it.
struct Room { int part; uint64_t bytes, row; };
struct Lodger { int id; uint8_t* at; int until; };  // must leave before row `until` is written

struct LoadOptions {
    uint64_t reserve = 1 * GiB;       // VRAM left for the desktop and driver
    uint64_t limit = 0;               // cap on our VRAM use, 0 = all that is safe
    uint64_t runtime = 1 * GiB;       // KV cache, recurrent state and scratch
    std::vector<uint64_t> runtime_parts;  // if given, replaces runtime: separate blocks, each within one arena
    std::vector<Room> rooms;              // where in runtime_parts experts may lodge
    uint64_t extra_ram = 0;           // system RAM the engine will pin later (KV cache), counted before loading
    uint64_t ram_reserve = 4 * GiB;   // system RAM left for everything else
    std::string mtp;                  // a file with one extra draft layer (MTP), or empty
    std::string draft;                // a separate DFlash2 drafter, or empty; the engine loads it into the last of runtime_parts
    std::string profile;              // Q4EP expert usage counts; empty = no ranking
    uint64_t homes = 0;               // keep every expert in RAM too, if all together take no more than this: then experts can change places. 0 = only those not in VRAM
};

struct DenseTensor { const Gguf* from = nullptr; const uint8_t* ptr = nullptr; uint32_t type = 0; std::vector<uint64_t> dims; uint64_t bytes = 0, hash = 0; bool vram = true, packed = false, ternary = false, unpack = false, mixed = false, as_q8 = false; std::string src; uint64_t row0 = 0; };  // unpack: stored as floats. src, row0: rows of a larger matrix in the file
struct ExpertLayer {
    uint32_t gu_type = 0, dn_type = 0; uint64_t gu_bytes = 0, dn_bytes = 0;  // one expert in the file
    uint64_t up_off = 0, dn_off = 0, end = 0, blob = 0;                      // one expert in memory
    bool folded = false;  // PTQ1_S: wants its inputs transformed (kernels_fold.hpp)
    enum Kind { Raw, IQ, KQuant, Wide } kind = Raw;  // which kernels read it; Raw means none do yet
    const Gguf* from = nullptr; uint64_t src[3] = {};  // file, and offsets in it of gate, up, down
    std::vector<uint8_t*> ptr; std::vector<uint8_t> vram; std::vector<uint64_t> hash;
    std::vector<uint8_t*> home;  // each expert's copy in RAM, if all have one (LoadOptions::homes)
};

class Model {
public:
    sycl::queue q; Gguf file; std::unique_ptr<Gguf> side; VramArenas vram; int layers = 0, blocks = 0, experts = 0;  // blocks: layers, plus one for MTP
    std::map<std::string, DenseTensor> dense; std::vector<ExpertLayer> moe;
    std::vector<uint8_t*> runtime_ptrs; uint64_t runtime_bytes = 0;
    uint8_t** expert_table = nullptr; // device copy of every expert pointer, [layer * experts + expert]
    uint64_t dense_bytes = 0, hot_bytes = 0, cold_bytes = 0; int hot = 0, cold = 0;

    // The hottest experts that missed a permanent place, the ones that can stay longest first. Each keeps its copy in RAM,
    // so moving out is one pointer write. The queue is in order, so tokens already queued still see the old pointer.
    std::vector<Lodger> lodgers; size_t lodging = 0;
    void settle() {
        if (!experts) return;
        std::vector<uint8_t*> t; for (auto& L : moe) t.insert(t.end(), L.ptr.begin(), L.ptr.end());
        for (; lodging < lodgers.size(); lodging++) { auto& g = lodgers[lodging]; q.memcpy(g.at, moe[g.id / experts].ptr[g.id % experts], moe[g.id / experts].blob); }
        for (auto& g : lodgers) t[g.id] = g.at; q.memcpy(expert_table, t.data(), t.size() * sizeof(uint8_t*)).wait_and_throw();
    }
    void make_room(int rows) { while (lodging && lodgers[lodging - 1].until < rows) { const int id = lodgers[--lodging].id; q.fill(expert_table + id, moe[id / experts].ptr[id % experts], 1); } }

    Model(sycl::queue queue, const std::string& path, const LoadOptions& o) : q(queue), file(path), side(o.mtp.empty() ? nullptr : new Gguf(o.mtp)), vram(queue, o.reserve, o.limit) {
        try { describe(); place(o); fill(); } catch (...) { release_host(); throw; }
    }
    ~Model() { try { q.wait(); } catch (...) {} release_host(); }
    Model(const Model&) = delete; Model& operator=(const Model&) = delete;

    std::map<int, std::vector<float>> signs; std::set<std::string> folded;  // ternary models: sign flips by width, and the matrices that want transformed inputs
    double read_s = 0, pack_s = 0;
    static double secs() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

    uint64_t raw_expert_bytes(int l) const { return 2 * moe[l].gu_bytes + moe[l].dn_bytes; }
    template <class T> T* pin(size_t n) { return reinterpret_cast<T*>(host(n * sizeof(T))); }  // system RAM the GPU can read, freed with the model

    // One expert exactly as the file stores it: [gate | up | down].
    void read_expert(int l, int e, uint8_t* dst) const { const auto& L = moe[l]; for (int i = 0; i < 3; i++) { uint64_t n = i < 2 ? L.gu_bytes : L.dn_bytes; L.from->read(L.src[i] + e * n, dst + i * L.gu_bytes, n); } }

    // One expert in the layout the kernels read. layer: that layer's whole gate, up and down tensors, back to back.
    void build_expert(int l, int e, uint8_t* dst, const uint8_t* layer) const {
        const auto& L = moe[l]; const uint64_t g = L.gu_bytes * experts; const uint8_t *gate = layer + e * L.gu_bytes, *up = gate + g, *down = layer + 2 * g + e * L.dn_bytes;
        if (L.kind == ExpertLayer::Wide) { const int U = embd / 256;
            with_mfmt(L.gu_type, [&]<MFmt F> { const size_t rb = size_t(U) * MTr<F>::src; std::memset(dst, 0, 2 * L.up_off); for (int r = 0; r < ff; r++) for (int u = 0; u < U; u++) { const size_t to = (size_t(r / 16) * U + u) * m_unit<F>(), at = r * rb + size_t(u) * MTr<F>::src; m_pack<F>(gate + at, dst + to, r % 16); m_pack<F>(up + at, dst + L.up_off + to, r % 16); } });
            wide::with_down(L.dn_type, [&]<wide::Down D> { wide::pack_down<D>(down, dst + L.dn_off, embd, ff); });
        } else if (L.kind == ExpertLayer::IQ) {
            with_fmt(L.gu_type, [&]<Fmt F> { const size_t rb = row_bytes<F>(2048), fb = file_bytes<F>(2048); for (int r = 0; r < 512; r++) { repack_row<F>(gate + r * fb, dst + r * rb, 2048); repack_row<F>(up + r * fb, dst + L.up_off + r * rb, 2048); } });
            with_fmt(L.dn_type, [&]<Fmt F> { const size_t rb = row_bytes<F>(512), fb = file_bytes<F>(512); for (int r = 0; r < 2048; r++) repack_row<F>(down + r * fb, dst + L.dn_off + r * rb, 512); });
        } else if (L.kind == ExpertLayer::KQuant) {
            with_dfmt(L.gu_type, [&]<DFmt F> { pack_matrix<F>(gate, dst, 0, 512, 2048); pack_matrix<F>(up, dst + L.up_off, 0, 512, 2048); });
            with_dfmt(L.dn_type, [&]<DFmt F> { pack_matrix<F>(down, dst + L.dn_off, 0, 2048, 512); });
        } else { std::memcpy(dst, gate, L.gu_bytes); std::memcpy(dst + L.up_off, up, L.gu_bytes); std::memcpy(dst + L.dn_off, down, L.dn_bytes); }
        std::memset(dst + L.end, 0, L.blob - L.end);
    }

    // Reads everything back from where it lives now and compares it with what was loaded. Returns mismatches.
    int verify() {
        int bad = 0; uint64_t big = 0; for (auto& [n, t] : dense) big = std::max(big, t.bytes);
        for (auto& L : moe) big = std::max(big, L.blob * experts);
        std::vector<uint8_t> b(big);
        for (auto& [n, t] : dense) { q.memcpy(b.data(), t.ptr, t.bytes).wait_and_throw(); if (hash64(b.data(), t.bytes) != t.hash) { printf("[verify] MISMATCH %s\n", n.c_str()); bad++; } }
        for (int l = 0; l < blocks; l++) { auto& L = moe[l];
            for (int e = 0; e < experts; e++) if (L.vram[e]) q.memcpy(b.data() + e * L.blob, L.ptr[e], L.blob);
            q.wait_and_throw(); std::atomic<int> m{0};
            parallel_for(experts, [&](int e) { if (hash64(L.vram[e] ? b.data() + e * L.blob : L.ptr[e], L.blob) != L.hash[e]) m++; });
            if (m) { printf("[verify] MISMATCH in %d experts of layer %d\n", int(m), l); bad += m; } }
        return bad;
    }

private:
    int embd = 2048, ff = 512; bool wide_ = false; std::map<std::string, std::string> tails;  // of the experts; and matrices that get another one's rows after their own
    bool plain = false, hyper = false;  // a dense model with ordinary weights, or a Qwen4 one: their matrices go to kernels_mixed.hpp
    std::vector<uint8_t*> host_; std::map<std::string, Slot> dense_slot_;
    void release_host() { for (auto* p : host_) sycl::free(p, q); host_.clear(); if (expert_table) sycl::free(expert_table, q); expert_table = nullptr; }
    uint8_t* host(uint64_t n) { auto* p = sycl::aligned_alloc_host<uint8_t>(4096, n, q); if (!p) throw BudgetError("could not pin " + fmt_gib(n) + " of system RAM"); host_.push_back(p); return p; }

    void describe() {
        layers = int(file.arch_int("block_count", 0) - file.arch_int("nextn_predict_layers", 0));  // the MTP layer is unused: we draft with DFlash2
        experts = int(file.arch_int("expert_count", 0));
        if (!experts) { if (file.ints.count("prism.hadamard.version")) describe_ternary(); else { if (layers <= 0 || side) throw std::runtime_error(file.path + ": not a model this engine supports"); plain = true; blocks = layers; moe.resize(blocks); } return; }
        hyper = file.strs.at("general.architecture") == "qwen4exp"; embd = int(file.arch_int("embedding_length", 0)); ff = int(file.arch_int("expert_feed_forward_length", 0)); wide_ = hyper && embd == 2560 && ff == 640;
        if (layers <= 0 || (!wide_ && (embd != 2048 || ff != 512))) throw std::runtime_error(file.path + ": not a model this engine supports (needs experts of 2048 x 512, or of 2560 x 640 for Qwen4)");
        if (wide_ && side) throw std::runtime_error(side->path + ": no MTP kernels for a model this wide"); blocks = layers + (side ? 1 : 0); moe.resize(blocks);
        if (side) { const std::string b = "blk." + std::to_string(layers) + ".nextn.eh_proj.weight"; if (side->arch_int("block_count", 0) != layers + 1 || side->arch_int("expert_count", 0) != experts || !side->has(b)) throw std::runtime_error(side->path + ": not an MTP layer for this model"); }
        for (int l = 0; l < blocks; l++) {
            auto& L = moe[l]; const Gguf& file = l < layers ? this->file : *side; L.from = &file; std::string b = "blk." + std::to_string(l) + ".ffn_"; const Tensor *t[3] = {&file.at(b + "gate_exps.weight"), &file.at(b + "up_exps.weight"), &file.at(b + "down_exps.weight")};
            for (int i = 0; i < 3; i++) { const std::vector<uint64_t> want = {uint64_t(i < 2 ? embd : ff), uint64_t(i < 2 ? ff : embd), uint64_t(experts)}; if (t[i]->dims != want) throw std::runtime_error(file.path + ": unexpected expert shape in layer " + std::to_string(l)); L.src[i] = t[i]->offset; }
            if (t[0]->type != t[1]->type) throw std::runtime_error(file.path + ": gate and up formats differ in layer " + std::to_string(l));
            if ((t[0]->type == 146) != (t[2]->type == 146)) throw std::runtime_error(file.path + ": only some experts of layer " + std::to_string(l) + " are ternary");
            if (t[0]->type == 146) { L.folded = true; if (signs.empty()) describe_folds(); for (const char* n : {"gate_exps.weight", "up_exps.weight", "down_exps.weight"}) if (&file != &this->file || !folded.count(b + n)) throw std::runtime_error(file.path + ": " + b + n + " has no transform"); }
            L.gu_type = t[0]->type; L.dn_type = t[2]->type; L.gu_bytes = t[0]->bytes / experts; L.dn_bytes = t[2]->bytes / experts;
            uint64_t gu = L.gu_bytes, dn = L.dn_bytes; auto iq = []<Fmt F> {};
            if (wide_) { if (!with_mfmt(L.gu_type, [&]<MFmt F> { gu = m_bytes<F>(ff, embd); }) || !wide::with_down(L.dn_type, [&]<wide::Down D> { dn = wide::down_bytes<D>(embd, ff); })) throw std::runtime_error(file.path + ": no kernels for the expert formats of layer " + std::to_string(l)); L.kind = ExpertLayer::Wide; }
            else if (with_fmt(L.gu_type, iq) && with_fmt(L.dn_type, iq)) { L.kind = ExpertLayer::IQ; with_fmt(L.gu_type, [&]<Fmt F> { gu = 512 * row_bytes<F>(2048); }); with_fmt(L.dn_type, [&]<Fmt F> { dn = 2048 * row_bytes<F>(512); }); }
            else if (dense_supported(L.gu_type, 2048, 512) && dense_supported(L.dn_type, 512, 2048)) { L.kind = ExpertLayer::KQuant;
                with_dfmt(L.gu_type, [&]<DFmt F> { gu = 512 * unit_bytes<F>(2048); }); with_dfmt(L.dn_type, [&]<DFmt F> { dn = 2048 * unit_bytes<F>(512); }); }
            L.up_off = gu; L.dn_off = 2 * gu; L.end = L.dn_off + dn; L.blob = (L.end + 63) & ~uint64_t(63);
            L.ptr.assign(experts, nullptr); L.vram.assign(experts, 0); L.hash.assign(experts, 0);
        }
    }

    void read_signs() {
        auto &sw = file.int_arrays["prism.hadamard.sign_widths"], &sv = file.int_arrays["prism.hadamard.sign_values"]; size_t at = 0; for (int64_t w : sw) { if (w <= 0 || at + size_t(w) > sv.size()) throw std::runtime_error(file.path + ": bad sign table"); auto& s = signs[int(w)]; for (int64_t i = 0; i < w; i++) s.push_back(float(sv[at++])); }
        for (auto& n : file.str_arrays["prism.hadamard.weight_names"]) folded.insert(n);
    }
    // Pack-of-Pups: only the experts are ternary, with a transform of 512 values and the signs after it.
    void describe_folds() {
        auto str = [&](const char* k) { auto i = file.strs.find(std::string("prism.hadamard.") + k); return i == file.strs.end() ? std::string() : i->second; }; auto num = [&](const char* k) { auto i = file.ints.find(std::string("prism.hadamard.") + k); return i == file.ints.end() ? int64_t(0) : i->second; };
        if (num("version") != 1 || num("block_size") != 512 || str("transform") != "normalized-sylvester-walsh-hadamard" || str("axis") != "input-last-dimension" || str("sign_mode") != "explicit-post") throw std::runtime_error(file.path + ": an unknown kind of Hadamard transform");
        read_signs(); if (signs[2048].size() != 2048 || signs[512].size() != 512) throw std::runtime_error(file.path + ": no signs for its experts"); for (auto& n : folded) if (n.find("_exps.") == std::string::npos) throw std::runtime_error(n + ": transformed, but not an expert");
    }

    // A dense model with ternary weights: no experts at all.
    void describe_ternary() {
        if (layers <= 0 || side || file.arch_int("embedding_length", 0) != 5120 || file.arch_int("feed_forward_length", 0) != 17408 || !file.int_arrays.count("prism.hadamard.sign_values")) throw std::runtime_error(file.path + ": not a model this engine supports");
        auto str = [&](const char* k) { auto i = file.strs.find(std::string("prism.hadamard.") + k); return i == file.strs.end() ? std::string() : i->second; }; auto num = [&](const char* k) { auto i = file.ints.find(std::string("prism.hadamard.") + k); return i == file.ints.end() ? int64_t(0) : i->second; };
        if (num("version") != 1 || num("block_size") != 1024 || str("transform") != "normalized-sylvester-walsh-hadamard" || str("axis") != "input-last-dimension" || str("sign_mode") != "explicit" || !num("gdn_v_grouped")) throw std::runtime_error(file.path + ": an unknown kind of Hadamard transform");
        if (file.str_arrays["prism.hadamard.inverse_weight_names"] != std::vector<std::string>{"token_embd.weight"}) throw std::runtime_error(file.path + ": unexpected transformed tables");
        read_signs(); blocks = layers; moe.resize(blocks);
    }

    std::vector<int> hot_order(const std::string& profile) const {
        std::vector<int> ord(size_t(blocks) * experts); std::iota(ord.begin(), ord.end(), 0);
        if (profile.empty()) { std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return (a / experts < layers) * (1 + a % experts) < (b / experts < layers) * (1 + b % experts); }); return ord; }  // same share of every layer
        FILE* f = fopen(profile.c_str(), "rb"); uint32_t magic = 0; std::vector<uint32_t> c(size_t(layers) * experts);
        bool ok = f && fread(&magic, 4, 1, f) == 1 && magic == 0x50453451u && fread(c.data(), 4, c.size(), f) == c.size() && fgetc(f) == EOF; if (f) fclose(f);
        if (!ok) throw std::runtime_error(profile + ": not an expert profile for this model's shape");
        c.resize(ord.size(), ~0u);  // the MTP layer runs several times per pass: its experts come first
        // Value per byte: a smaller expert with the same usage saves more transfers per GiB of VRAM.
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return double(c[a]) / double(moe[a / experts].blob) > double(c[b]) / double(moe[b / experts].blob); });
        return ord;
    }

    void place(const LoadOptions& o) {
        std::vector<Slot> rt; for (uint64_t b : o.runtime_parts.empty() ? std::vector<uint64_t>{o.runtime} : o.runtime_parts) { rt.push_back(vram.plan(b, "runtime memory")); runtime_bytes += b; } uint64_t ram = 0;
        for (const Gguf* f : {const_cast<const Gguf*>(&file), const_cast<const Gguf*>(side.get())}) if (f) for (auto& [n, t] : f->tensors) {
            if (n.find("_exps.") != std::string::npos || n == "per_layer_token_embd.weight") continue;  // the n-gram table stays on disk (ngram.hpp)
            const bool block = n.rfind("blk.", 0) == 0; if (f == &file ? block && std::stoi(n.substr(4)) >= layers : !block || std::stoi(n.substr(4)) != layers) continue;  // the side file may be the model itself
            DenseTensor d; d.from = f; d.type = t.type; d.dims = t.dims; d.bytes = t.bytes; d.vram = n != "token_embd.weight";  // one row per token: read it from RAM
            if (wide_ && n.ends_with("_inject.weight") && !n.ends_with("_down_inject.weight")) continue;  // joins the matrix before it, below
            if (wide_ && d.vram && d.type != 0 && (d.dims.size() == 1 || n.ends_with("ffn_gate_inp.weight"))) { DenseTensor p = d; p.src = n; p.unpack = true; if (p.dims.size() == 1) p.dims.push_back(1); p.bytes = p.dims[0] * p.dims[1] * 4; dense_slot_[n] = vram.plan(p.bytes, "dense tensor " + n); dense_bytes += p.bytes; dense[n] = std::move(p); continue; }
            const bool small = hyper && n.find("ple_conv1d") != std::string::npos; if ((plain || hyper) && d.vram && (d.type != 0 || (hyper && (n.ends_with("_down_inject.weight") || n.ends_with("ssm_beta_alpha.weight")))) && d.dims.size() == 2 && (d.dims[0] % 256 == 0 || small || wide_)) {  // floats among the matrices become Q8_0; some files keep two matrices as one
                auto add = [&](const std::string& name, uint64_t row0, uint64_t rows) { DenseTensor p = d; p.src = n; p.row0 = row0; p.dims[1] = rows;
                    if (small || name.find("ssm_alpha") != std::string::npos || name.find("ssm_beta") != std::string::npos) { p.unpack = true; p.bytes = p.dims[0] * rows * 4; }
                    else { p.mixed = true; const uint64_t K = p.dims[0] = (p.dims[0] + 255) / 256 * 256; if (K != d.dims[0] || !with_mfmt(p.type, [&]<MFmt F> { p.bytes = m_bytes<F>(rows, int(K)); })) { p.as_q8 = true; p.bytes = m_bytes<MFmt::Q8_0>(rows, int(K)); } }
                    dense_slot_[name] = vram.plan(p.bytes, "dense tensor " + name); dense_bytes += p.bytes; dense[name] = std::move(p); };
                const size_t dot = n.rfind('.', n.size() - 8) + 1; const std::string at = n.substr(0, dot), what = n.substr(dot); const uint64_t qkv = uint64_t(2 * file.arch_int("ssm.group_count", 0) + file.arch_int("ssm.time_step_rank", 0)) * uint64_t(file.arch_int("ssm.state_size", 0)), half = d.dims[1] / 2;
                if (what == "attn_qkv_gate.weight") { if (!qkv || qkv >= d.dims[1]) throw std::runtime_error(n + ": unexpected shape"); add(at + "attn_qkv.weight", 0, qkv); add(at + "attn_gate.weight", qkv, d.dims[1] - qkv); }
                else if (const std::string gates = n.size() > 12 && n.ends_with("_down.weight") ? n.substr(0, n.size() - 12) + "_inject.weight" : ""; wide_ && f->has(gates)) { const Tensor& g = f->at(gates); if (g.type != t.type || g.dims.size() != 2 || g.dims[0] != t.dims[0]) throw std::runtime_error(gates + ": unexpected shape"); const std::string joined = n.substr(0, n.size() - 7) + "_inject.weight"; tails[joined] = gates; add(joined, 0, d.dims[1] + g.dims[1]); }
                else if (what == "ssm_beta_alpha.weight") { add(at + "ssm_beta.weight", 0, half); add(at + "ssm_alpha.weight", half, half); } else add(n, 0, d.dims[1]); continue; }
            if (tern_type(d.type) && d.vram) {  // matrices that want transformed inputs stay ternary; the two small ones that do not become floats
                if (folded.count(n)) { if (d.dims.size() != 2 || !tern_width(d.dims[0]) || d.dims[1] % 16) throw std::runtime_error(n + ": no ternary kernel for this shape"); d.ternary = true; d.bytes = tern_bytes(d.dims[1], int(d.dims[0])); }
                else { if (d.bytes > 4 * MiB) throw std::runtime_error(n + ": a ternary matrix without its transform"); d.unpack = true; d.bytes = d.dims[0] * d.dims[1] * 4; } }
            else if (folded.count(n) && d.vram) throw std::runtime_error(n + ": transformed, but not ternary");
            if (d.vram && d.dims.size() == 2 && !experts) ; else if (d.vram && d.dims.size() == 2 && dense_supported(d.type, d.dims[0], d.dims[1])) { d.packed = true; with_dfmt(d.type, [&]<DFmt F> { d.bytes = packed_bytes<F>(d.dims[1], int(d.dims[0])); }); }
            if (d.vram) { dense_slot_[n] = vram.plan(d.bytes, "dense tensor " + n); dense_bytes += d.bytes; } else ram += d.bytes;
            dense[n] = std::move(d);
        }
        std::vector<std::pair<int, Slot>> hot_slots; std::vector<uint64_t> cold_count(blocks, 0);
        const auto order = hot_order(o.profile); std::vector<uint64_t> top; for (auto& r : o.rooms) top.push_back(r.bytes);
        struct Plan { int id, room; uint64_t at; int until; }; std::vector<Plan> plans;
        for (int id : order) { auto& L = moe[id / experts]; auto s = vram.try_plan(L.blob);
            if (s) { L.vram[id % experts] = 1; hot_slots.push_back({id, *s}); hot++; hot_bytes += L.blob; } else { cold_count[id / experts]++; cold++; cold_bytes += L.blob;
                int best = -1; uint64_t row = 0; for (int i = 0; i < int(o.rooms.size()); i++) if (top[i] >= L.blob) { const uint64_t r = (top[i] - L.blob) / o.rooms[i].row; if (r > row) { row = r; best = i; } }  // the room it can keep longest
                if (best >= 0) { top[best] = (top[best] - L.blob) & ~uint64_t(63); plans.push_back({id, best, top[best], int(top[best] / o.rooms[best].row)}); } } }
        std::stable_sort(plans.begin(), plans.end(), [](auto& a, auto& b) { return a.until > b.until; });
        const bool homes = o.homes && hot && cold && hot_bytes + cold_bytes <= o.homes && ram + cold_bytes + hot_bytes + o.extra_ram + o.ram_reserve <= free_ram(); if (homes) ram += hot_bytes;
        ram += cold_bytes + o.extra_ram; if (uint64_t fr = free_ram(); ram + o.ram_reserve > fr) throw BudgetError("needs " + fmt_gib(ram) + " of system RAM, but only " + fmt_gib(fr) + " is free and " + fmt_gib(o.ram_reserve) + " is reserved");

        vram.commit();  // from here on nothing else is allocated in VRAM except the small pointer table
        for (auto& s : rt) runtime_ptrs.push_back(vram.ptr(s));
        for (auto& g : plans) lodgers.push_back({g.id, runtime_ptrs[o.rooms[g.room].part] + g.at, g.until});
        for (auto& [n, s] : dense_slot_) dense[n].ptr = vram.ptr(s);
        for (auto& [n, d] : dense) if (!d.vram) d.ptr = host(d.bytes);
        for (auto& [id, s] : hot_slots) moe[id / experts].ptr[id % experts] = vram.ptr(s);
        if (homes) for (auto& L : moe) { uint8_t* p = host(experts * L.blob); L.home.resize(experts); for (int e = 0; e < experts; e++, p += L.blob) { L.home[e] = p; if (!L.vram[e]) L.ptr[e] = p; } }
        else for (int l = 0; l < blocks; l++) if (cold_count[l]) { uint8_t* p = host(cold_count[l] * moe[l].blob); for (int e = 0; e < experts; e++) if (!moe[l].vram[e]) { moe[l].ptr[e] = p; p += moe[l].blob; } }
    }

    // Large reads from a few threads. Many small reads were 5x slower from a cold disk.
    void read_bulk(const Gguf& f, uint64_t off, uint8_t* dst, uint64_t bytes) {
        constexpr uint64_t C = 8 * MiB; double t = secs();
        parallel_for(int((bytes + C - 1) / C), [&](int i) { uint64_t o = uint64_t(i) * C; f.read(off + o, dst + o, std::min(C, bytes - o)); }, 8); read_s += secs() - t;
    }

    void fill() {
        uint64_t stage = 64 * MiB; for (auto& [n, d] : dense) stage = std::max(stage, d.bytes); for (auto& L : moe) stage = std::max(stage, L.blob * experts);
        // Two pinned staging buffers: one uploads while the CPU fills the other. Freed when loading ends.
        struct Stage { sycl::queue q; uint8_t* p[2] = {}; ~Stage() { try { q.wait(); } catch (...) {} for (auto* x : p) if (x) sycl::free(x, q); } } st{q};
        for (auto& p : st.p) if (!(p = sycl::malloc_host<uint8_t>(stage, q))) throw BudgetError("could not pin staging memory");
        sycl::event busy[2]; int k = 0; std::vector<uint8_t> raw;
        for (auto& [n, d] : dense) {
            const Gguf& f = *d.from; const Tensor& t = f.at(d.src.empty() ? n : d.src); busy[k].wait(); uint8_t* b = d.vram ? st.p[k] : const_cast<uint8_t*>(d.ptr);
            if (!d.src.empty()) { const int K = int(d.dims[0]), N = int(d.dims[1]), U = K / 256; const size_t rb = t.bytes / (t.dims.size() > 1 ? t.dims[1] : 1); raw.resize(rb * N); const int real = int(t.dims[0]); auto tail = tails.find(n); const size_t own = tail == tails.end() ? raw.size() : rb * t.dims[1]; read_bulk(f, t.offset + d.row0 * rb, raw.data(), own); if (own < raw.size()) read_bulk(f, f.at(tail->second).offset, raw.data() + own, raw.size() - own); const double s = secs();
                if (d.unpack) { parallel_for(N, [&](int r) { any_row(d.type, raw.data() + r * rb, K, reinterpret_cast<float*>(b) + size_t(r) * K); }); d.type = 0; }
                else { if (d.as_q8) { std::vector<uint8_t> q8(size_t(N) * K / 32 * 34); parallel_for(N, [&](int r) { std::vector<float> x(K); any_row(d.type, raw.data() + r * rb, real, x.data()); to_q8(x.data(), K, q8.data() + size_t(r) * K / 32 * 34); }); raw.swap(q8); d.type = 8; }
                    std::memset(b, 0, d.bytes); const size_t row = raw.size() / N; with_mfmt(d.type, [&]<MFmt F> { parallel_for((N + 63) / 64, [&](int g) { for (int r = g * 64; r < std::min(N, g * 64 + 64); r++) for (int u = 0; u < U; u++) m_pack<F>(raw.data() + r * row + u * (row / U), b + (size_t(r / 16) * U + u) * m_unit<F>(), r % 16); }); }); } pack_s += secs() - s; }
            else if (d.ternary || d.unpack) { raw.resize(t.bytes); read_bulk(f, t.offset, raw.data(), t.bytes); const double s = secs(); const int K = int(d.dims[0]), N = int(d.dims[1]); const size_t rb = t.bytes / N;
                with_tfmt(d.type, [&]<TFmt F> { if (d.ternary) parallel_for(64, [&](int i) { for (int g = int(int64_t(N / 16) * i / 64); g < int(int64_t(N / 16) * (i + 1) / 64); g++) tern_pack<F>(raw.data() + size_t(g) * 16 * rb, b + size_t(g) * tern_group(K), K); });
                    else for (int r = 0; r < N; r++) tern_row<F>(raw.data() + r * rb, K, reinterpret_cast<float*>(b) + size_t(r) * K); }); if (d.unpack) d.type = 0; pack_s += secs() - s; }
            else if (!d.packed) read_bulk(f, t.offset, b, t.bytes);
            else { raw.resize(t.bytes); read_bulk(f, t.offset, raw.data(), t.bytes); double s = secs(); std::memset(b, 0, d.bytes);
                with_dfmt(d.type, [&]<DFmt F> { const int K = int(d.dims[0]); const size_t u = d.dims[1] / rows_per_unit<F>(K); parallel_for(64, [&](int i) { pack_matrix<F>(raw.data(), b, u * i / 64, u * (i + 1) / 64, K); }); }); pack_s += secs() - s; }
            d.hash = hash64(b, d.bytes); if (d.vram) { busy[k] = q.memcpy(const_cast<uint8_t*>(d.ptr), b, d.bytes); k ^= 1; }
        }
        for (int l = 0; l < blocks; l++) { auto& L = moe[l]; const uint64_t g = L.gu_bytes * experts; raw.resize(2 * g + L.dn_bytes * experts);
            read_bulk(*L.from, L.src[0], raw.data(), g); read_bulk(*L.from, L.src[1], raw.data() + g, g); read_bulk(*L.from, L.src[2], raw.data() + 2 * g, L.dn_bytes * experts);
            busy[k].wait(); double t = secs();
            parallel_for(experts, [&](int e) { uint8_t* b = !L.home.empty() ? L.home[e] : L.vram[e] ? st.p[k] + e * L.blob : L.ptr[e]; build_expert(l, e, b, raw.data()); L.hash[e] = hash64(b, L.blob); }); pack_s += secs() - t;
            for (int e = 0; e < experts; e++) if (L.vram[e]) busy[k] = q.memcpy(L.ptr[e], L.home.empty() ? st.p[k] + e * L.blob : L.home[e], L.blob);
            k ^= 1;
        }
        if (!experts) { q.wait_and_throw(); return; }
        expert_table = sycl::malloc_device<uint8_t*>(size_t(blocks) * experts, q); if (!expert_table) throw BudgetError("could not allocate the expert pointer table");
        for (int l = 0; l < blocks; l++) q.memcpy(expert_table + size_t(l) * experts, moe[l].ptr.data(), experts * sizeof(uint8_t*));
        q.wait_and_throw();
    }
};
} // namespace b4a
