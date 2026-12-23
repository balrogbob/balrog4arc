// The n-gram memory of Hy4 Flash: 660 million rows of 96 values, 67 GB in a file of its own (Hy4-Flash-Engram-Q8.strata), read as needed. For each of 4 layers a token takes
// 16 rows: 8 chosen by it and the token before, 8 by it and the two before. Reference: Strata's engine/src/hy4flash/run/hy4_engram.cpp and cpu/hy4_cpu.cpp (MIT).
#pragma once
#include "gguf.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <memory>
namespace b4a {
class Engram {
    std::unique_ptr<Gguf> f; HANDLE file = INVALID_HANDLE_VALUE; std::vector<int64_t> map; std::vector<uint64_t> mul, size, offset; int64_t pad = 0; static constexpr int DEPTH = 64, ROW = 100;
public:
    static constexpr int HEADS = 16, DIM = 96, TOTAL = HEADS * DIM; std::vector<int> layers; std::vector<std::vector<float>> norms;  // norms: per layer, the weights of the heads' RMS norms, set by the engine
    explicit Engram(const Gguf& model) {
        const Json& m = model.strata.at("engram_meta"); auto list = [&](const char* k) { std::vector<uint64_t> v; for (auto& x : m.at(k).a) v.push_back(uint64_t(x.i)); return v; }; for (auto& x : m.at("engram_token_map").a) map.push_back(x.i); mul = list("ple_layer_multipliers"); size = list("ple_head_vocab_sizes"); offset = list("ple_head_offsets"); for (uint64_t l : list("ple_layers")) layers.push_back(int(l)); const int64_t id = m.at("engram_pad_id").i;
        if (m.at("row_bytes").i != ROW || m.at("row_dim").i != DIM || m.at("rows_per_4k_page").i != 40 || mul.size() != layers.size() * 3 || size.size() != layers.size() * HEADS || offset.size() != size.size() || id < 0 || id >= int64_t(map.size())) throw std::runtime_error(model.path + ": an n-gram memory of an unexpected shape"); pad = map[size_t(id)];
        const char* own = std::getenv("B4A_NGRAM"); const std::string name = model.strata.get("default_engram_shard") ? model.strata.at("default_engram_shard").s : "Hy4-Flash-Engram-Q8.strata", path = own && std::string_view(own).ends_with(".strata") ? own :  /* a name without .strata is meant for the Qwen models */ (std::filesystem::path(model.path).parent_path() / std::filesystem::path(name).filename()).string();
        if (!std::filesystem::exists(path)) throw std::runtime_error("this model needs its n-gram memory, " + name + ", in the same folder, or named by B4A_NGRAM"); f = std::make_unique<Gguf>(path); const uint64_t room = std::filesystem::file_size(path) - std::min<uint64_t>(std::filesystem::file_size(path), f->strata_bodies);  // the section table's size is not the real one for (size_t i = 0; i < size.size(); i++) if (!size[i] || (offset[i] + size[i] + 39) / 40 * 4096 > room) throw std::runtime_error(path + ": too small for this model");
        file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED, nullptr); if (file == INVALID_HANDLE_VALUE) throw std::runtime_error(path + ": cannot open the file");
    }
    ~Engram() { CloseHandle(file); }
    Engram(const Engram&) = delete; Engram& operator=(const Engram&) = delete;
    // For n tokens t after past[0], past[1] (the later one last; negative: none): the normalized rows, [layer][token][TOTAL], and which tokens have any, [token].
    void look_up(const int* t, int n, const int* past, std::vector<float>& out, std::vector<float>& ok) const {
        const int L = int(layers.size()); out.assign(size_t(L) * n * TOTAL, 0.0f); ok.assign(n, 0.0f); struct Need { uint64_t at; float* to; const float* w; }; std::vector<Need> need; auto plain = [&](int id) { return id < 0 || id >= int(map.size()) ? int64_t(-1) : map[size_t(id)]; };
        for (int i = 0; i < n; i++) { auto before = [&](int k) { return plain(i >= k ? t[i - k] : past[2 + i - k]); }; int64_t a = plain(t[i]), b = before(1), c = before(2); if (a < 0) continue; ok[i] = 1; if (b < 0) b = pad; if (c < 0) c = pad;
            for (int l = 0; l < L; l++) { const uint64_t two = uint64_t(a) * mul[l * 3] ^ uint64_t(b) * mul[l * 3 + 1], three = two ^ uint64_t(c) * mul[l * 3 + 2]; for (int h = 0; h < HEADS; h++) { const uint64_t r = (h < HEADS / 2 ? two : three) % size[l * HEADS + h] + offset[l * HEADS + h]; need.push_back({f->strata_bodies + r / 40 * 4096 + r % 40 * ROW, &out[(size_t(l) * n + i) * TOTAL + h * DIM], norms[l].data() + h * DIM}); } } }
        std::sort(need.begin(), need.end(), [](auto& a, auto& b) { return a.at < b.at; });
        struct Reads { HANDLE ev[DEPTH]; OVERLAPPED o[DEPTH] = {}; uint8_t row[DEPTH][ROW]; Reads() { for (auto& e : ev) e = CreateEventA(nullptr, TRUE, FALSE, nullptr); } ~Reads() { for (auto e : ev) CloseHandle(e); } }; thread_local Reads r; bool good = true;
        auto finish = [&](size_t i) { DWORD got = 0; const size_t k = i % DEPTH; if (!GetOverlappedResult(file, &r.o[k], &got, TRUE) || got != ROW) { good = false; return; } float d, s = 0, v[DIM]; std::memcpy(&d, r.row[k], 4); for (int j = 0; j < DIM; j++) { v[j] = d * float(int8_t(r.row[k][4 + j])); s += v[j] * v[j]; } const float g = 1.0f / std::sqrt(s / DIM + 1.1920929e-7f); for (int j = 0; j < DIM; j++) need[i].to[j] = v[j] * g * need[i].w[j]; };
        size_t done = 0; for (size_t i = 0; i < need.size(); i++) { if (i - done == DEPTH) finish(done++); const size_t k = i % DEPTH; r.o[k] = {}; r.o[k].Offset = DWORD(need[i].at); r.o[k].OffsetHigh = DWORD(need[i].at >> 32); r.o[k].hEvent = r.ev[k]; if (!ReadFile(file, r.row[k], ROW, nullptr, &r.o[k]) && GetLastError() != ERROR_IO_PENDING) { while (done < i) finish(done++); throw std::runtime_error(f->path + ": read error"); } }
        while (done < need.size()) finish(done++); if (!good) throw std::runtime_error(f->path + ": read error");
    }
};
} // namespace b4a
