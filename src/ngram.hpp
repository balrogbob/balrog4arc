// The n-gram table of a Qwen4 model: 160 million rows of 128 values, 21 GB as Q8_0 or 4.5 GB as PTQ1_0. It stays on disk, and the system keeps the parts used lately
// in whatever RAM is free. Many reads are under way at once, since an SSD answers 64 nearly as fast as one. A token needs 16 rows: 8 chosen by it and the token before, 8 by it and the two before.
// Reference: llama.cpp src/models/qwen4exp.cpp (MIT).
#pragma once
#include "gguf.hpp"
#include "mixed_format.hpp"
#include "ternary_format.hpp"
#include <atomic>
#include <filesystem>
#include <memory>

namespace b4a {
template <class C> class Ngram {
    static constexpr int HEADS = C::GRAM_HEADS, DIM = C::GRAM_DIM; std::unique_ptr<Gguf> f; uint64_t rows = 0; HANDLE file = INVALID_HANDLE_VALUE; static constexpr int DEPTH = 64; static constexpr size_t ROW = DIM / 32 * 34; bool ternary = false; size_t row_size = ROW;
    static constexpr const char* NAME = "per_layer_token_embd.weight";
    static bool named(std::string n) { for (char& c : n) c = char(std::tolower((unsigned char)c)); return n.ends_with(".gguf") && (n.find("ple") != std::string::npos || n.find("ngram") != std::string::npos || n.find("-00002-of-") != std::string::npos); }
public:
    static constexpr int OUT_DIM = HEADS * DIM;
    // The table may be in the model itself; if not, looks beside it for a file with the table.
    explicit Ngram(const std::string& model) {
        { auto g = std::make_unique<Gguf>(model); if (g->has(NAME)) f = std::move(g); }
        const auto dir = std::filesystem::path(model).parent_path(); if (!f) for (auto& e : std::filesystem::directory_iterator(dir.empty() ? "." : dir)) { const std::string p = e.path().string(); if (!e.is_regular_file() || !named(e.path().filename().string())) continue; try { auto g = std::make_unique<Gguf>(p); if (g->has(NAME)) { f = std::move(g); break; } } catch (std::exception&) {} }
        if (!f) throw std::runtime_error("this model needs its n-gram table (a GGUF with " + std::string(NAME) + ") in the same folder as " + model);
        const Tensor& t = f->at(NAME); uint64_t last = 0; for (int h = 0; h < HEADS; h++) last = std::max<uint64_t>(last, C::GRAM_OFFSET[h] + C::GRAM_SIZE[h]); ternary = t.type == 143; if (ternary) row_size = DIM / 128 * 28; if ((t.type != 8 && !ternary) || t.dims.size() != 2 || t.dims[0] != uint64_t(DIM) || t.dims[1] < last) throw std::runtime_error(f->path + ": the n-gram table should be Q8_0 or PTQ1_0, " + std::to_string(DIM) + " x " + std::to_string(last));
        file = CreateFileA(f->path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED, nullptr); if (file == INVALID_HANDLE_VALUE) throw std::runtime_error(f->path + ": cannot open the file"); rows = t.offset;
    }
    ~Ngram() { CloseHandle(file); }
    Ngram(const Ngram&) = delete; Ngram& operator=(const Ngram&) = delete;
    struct Reads {  // up to DEPTH reads under way
        HANDLE ev[DEPTH]; OVERLAPPED o[DEPTH] = {}; uint8_t row[DEPTH][ROW]; Reads() { for (auto& e : ev) e = CreateEventA(nullptr, TRUE, FALSE, nullptr); } ~Reads() { for (auto e : ev) CloseHandle(e); }
    };
    void fetch(const uint64_t* id, size_t n, float* out) const {
        thread_local Reads r; bool ok = true; auto finish = [&](size_t i) { DWORD got = 0; const size_t k = i % DEPTH; if (!GetOverlappedResult(file, &r.o[k], &got, TRUE) || got != row_size) ok = false; else if (ok) { if (ternary) tern_row<TFmt::PTQ1_0>(r.row[k], DIM, out + i * DIM); else any_row(8, r.row[k], DIM, out + i * DIM); } };
        size_t done = 0; for (size_t i = 0; i < n; i++) { if (i - done == DEPTH) finish(done++); const size_t k = i % DEPTH; const uint64_t at = rows + id[i] * row_size; r.o[k] = {}; r.o[k].Offset = DWORD(at); r.o[k].OffsetHigh = DWORD(at >> 32); r.o[k].hEvent = r.ev[k];
            if (!ReadFile(file, r.row[k], DWORD(row_size), nullptr, &r.o[k]) && GetLastError() != ERROR_IO_PENDING) { while (done < i) finish(done++); throw std::runtime_error(f->path + ": read error"); } }
        while (done < n) finish(done++); if (!ok) throw std::runtime_error(f->path + ": read error");
    }
    static int plain(int t) { return t < 0 || t == C::VOCAB ? C::GRAM_IMAGE : t; }  // image rows have ids below 0, or VOCAB when they come from the past
    // The vectors of n tokens, OUT_DIM values each. past: the two tokens before them, the later one last, -1 for none.
    void look_up(const int* t, int n, const int* past, float* out) const {
        std::vector<uint64_t> id(size_t(n) * HEADS); constexpr uint64_t eos = C::GRAM_EOS;
        for (int i = 0; i < n; i++) { auto before = [&](int k) { return i >= k ? plain(t[i - k]) : past[2 + i - k]; }; const int b1 = before(1); const bool c1 = b1 < 0 || uint64_t(b1) == eos; const int b2 = before(2); const bool c2 = c1 || b2 < 0 || uint64_t(b2) == eos;  // a text's end cuts off what came before it
            const uint64_t two = uint64_t(plain(t[i])) * C::GRAM_MUL[0] ^ (c1 ? eos : uint64_t(b1)) * C::GRAM_MUL[1], three = two ^ (c2 ? eos : uint64_t(b2)) * C::GRAM_MUL[2]; for (int h = 0; h < HEADS; h++) id[size_t(i) * HEADS + h] = (h < HEADS / 2 ? two : three) % C::GRAM_SIZE[h] + C::GRAM_OFFSET[h]; }
        if (n <= 32) fetch(id.data(), id.size(), out); else { std::atomic<bool> ok{true}; parallel_for((n + 31) / 32, [&](int k) { const size_t a = size_t(k) * 32 * HEADS; try { fetch(&id[a], std::min(id.size() - a, size_t(32) * HEADS), out + a * DIM); } catch (...) { ok = false; } }, 8); if (!ok) throw std::runtime_error(f->path + ": read error"); }
    }
};
} // namespace b4a
