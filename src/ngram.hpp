// The n-gram table of a Qwen4 model: 160 million rows of 128 values, 21 GB as Q8_0 or 4.5 GB as PTQ1_0; the bigger models have 320 million of 160, 29 GB as IQ4_NL. It stays on disk, and the system keeps the parts used lately
// in whatever RAM is free. Many reads are under way at once, since an SSD answers 64 nearly as fast as one. A token needs 16 rows: 8 chosen by it and the token before, 8 by it and the two before.
// Reference: llama.cpp src/models/qwen4exp.cpp (MIT).
#pragma once
#include "gguf.hpp"
#include "mixed_format.hpp"
#include "ternary_format.hpp"
#include <atomic>
#include <filesystem>
#include <chrono>
#include <memory>
#include <thread>

namespace b4a {
template <class C> class Ngram {
    static constexpr int HEADS = C::GRAM_HEADS, DIM = C::GRAM_DIM; std::unique_ptr<Gguf> f; uint64_t rows = 0; HANDLE file = INVALID_HANDLE_VALUE; static constexpr int DEPTH = 64; static constexpr size_t ROW = DIM / 32 * 34; bool ternary = false; uint32_t type = 8; size_t row_size = ROW;
    static constexpr const char* NAME = "per_layer_token_embd.weight";
    static bool named(std::string n) { for (char& c : n) c = char(std::tolower((unsigned char)c)); return n.ends_with(".gguf") && (n.find("ple") != std::string::npos || n.find("ngram") != std::string::npos || n.find("-00002-of-") != std::string::npos); }
    std::thread reader; std::atomic<bool> stop{false}; mutable std::atomic<int> busy{0}; mutable std::atomic<int64_t> used{0}; static int64_t now_ms() { return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
public:
    static constexpr int OUT_DIM = HEADS * DIM;
    // The table may be in the model itself; if not, looks beside it for a file with the table.
    explicit Ngram(const std::string& model) {
        { auto g = std::make_unique<Gguf>(model); if (g->has(NAME)) f = std::move(g); }
        const auto dir = std::filesystem::path(model).parent_path(); if (!f) for (auto& e : std::filesystem::directory_iterator(dir.empty() ? "." : dir)) { const std::string p = e.path().string(); if (!e.is_regular_file() || !named(e.path().filename().string())) continue; try { auto g = std::make_unique<Gguf>(p); if (g->has(NAME)) { f = std::move(g); break; } } catch (std::exception&) {} }
        const char* other = std::getenv("B4A_NGRAM"); if (!f && other && *other) { auto g = std::make_unique<Gguf>(other); if (g->has(NAME) && g->at(NAME).dims == std::vector<uint64_t>{uint64_t(DIM), g->at(NAME).dims.at(1)}) { f = std::move(g); std::fprintf(stderr, "[n-gram table] read from %s: this model has none of its own to compare it with\n", other); } }
        if (!f) throw std::runtime_error("this model needs its n-gram table (a GGUF with " + std::string(NAME) + ") in the same folder as " + model + ", or named by B4A_NGRAM");
        // B4A_NGRAM: another file with the same table, on a drive that is faster at small reads. Models that do not share it ignore it.
        if (const char* s = std::getenv("B4A_NGRAM"); s && *s) try { auto g = std::make_unique<Gguf>(s); if (g->has(NAME)) { const Tensor &a = f->at(NAME), &c = g->at(NAME); bool same = a.type == c.type && a.dims == c.dims; const uint64_t row = a.bytes / a.dims.at(1); std::vector<uint8_t> x(row), y(row);
            for (int i = 0; i < 24 && same; i++) { const uint64_t r = (uint64_t(i) * 0x9E3779B97F4A7C15ull) % a.dims[1]; f->read(a.offset + r * row, x.data(), row); g->read(c.offset + r * row, y.data(), row); same = x == y; } if (same) { f = std::move(g); std::fprintf(stderr, "[n-gram table] read from %s\n", s); } } } catch (std::exception& e) { std::fprintf(stderr, "[n-gram table] B4A_NGRAM: %s\n", e.what()); }
        const Tensor& t = f->at(NAME); uint64_t last = 0; for (int h = 0; h < HEADS; h++) last = std::max<uint64_t>(last, C::GRAM_OFFSET[h] + C::GRAM_SIZE[h]); ternary = t.type == 143; type = t.type; if (ternary) row_size = DIM / 128 * 28; if (type == 20) row_size = DIM / 32 * 18; if ((type != 8 && type != 20 && !ternary) || t.dims.size() != 2 || t.dims[0] != uint64_t(DIM) || t.dims[1] < last) throw std::runtime_error(f->path + ": the n-gram table should be Q8_0, IQ4_NL or PTQ1_0, " + std::to_string(DIM) + " x " + std::to_string(last));
        file = CreateFileA(f->path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED, nullptr); if (file == INVALID_HANDLE_VALUE) throw std::runtime_error(f->path + ": cannot open the file"); rows = t.offset;
    }
    ~Ngram() { ahead_.reset(); stop = true; if (reader.joinable()) reader.join(); CloseHandle(file); }
    // On a slow drive a prompt waits for the table: 16 reads per token, and a USB drive answers some 3000 a second. So if the drive is slow, as much of the
    // table as the free RAM allows is held there, as pages of the file that Windows must keep, a piece at a time in the background between the lookups.
    // B4A_GRAM_WARM=0 turns this off, 1 forces it. B4A_GRAM_SPARE: GiB of RAM to leave free (default: --reserve-system-ram, or 5).
    static constexpr uint64_t PIECE = 16 << 20; const uint8_t* mapped = nullptr; std::vector<std::atomic<uint8_t>> held;
    const uint8_t* in_ram(uint64_t at) const { if (!mapped) return nullptr; const uint64_t a = (at - rows) / PIECE, b = (at - rows + row_size - 1) / PIECE; return held[a] && held[b] ? mapped + at : nullptr; }
    static uint64_t spare_ram() { MEMORYSTATUSEX m{}; m.dwLength = sizeof m; GlobalMemoryStatusEx(&m); return m.ullAvailPhys; }
    void warm() {
        const char *s = std::getenv("B4A_GRAM_WARM"), *k = std::getenv("B4A_GRAM_SPARE"); if (!k) k = std::getenv("B4A_RESERVE_RAM"); if (s && *s == '0') return; const Tensor& t = f->at(NAME); const uint64_t bytes = t.bytes, keep = uint64_t(k ? std::max(1, std::atoi(k)) : 5) << 30; const bool force = s && *s == '1';
        if (!force) { const uint64_t start = uint64_t(std::chrono::system_clock::now().time_since_epoch().count());  /* other rows each time: the system still holds those of the last start */ std::vector<uint64_t> id(DEPTH); std::vector<float> out(size_t(DEPTH) * DIM); for (int i = 0; i < DEPTH; i++) id[i] = ((uint64_t(i) + start) * 0x9E3779B97F4A7C15ull) % t.dims[1]; const auto t0 = std::chrono::steady_clock::now(); fetch(id.data(), id.size(), out.data()); if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 0.012) return; }
        const uint64_t fr = spare_ram(), room = fr > keep ? std::min(bytes, fr - keep) : 0; if (room < 4 * PIECE || !(mapped = f->map())) { std::fprintf(stderr, "[n-gram table] %.1f GB on a slow drive, and no RAM free for it: long new prompts will wait for it\n", bytes / 1e9); return; }
        held = std::vector<std::atomic<uint8_t>>((bytes + PIECE - 1) / PIECE); std::fprintf(stderr, "[n-gram table] on a slow drive: %.1f of its %.1f GB go into RAM in the background\n", room / 1e9, bytes / 1e9);
        reader = std::thread([this, bytes, room, keep] { const auto t0 = std::chrono::steady_clock::now(); uint64_t done = 0; bool locked = true; try { for (uint64_t i = 0; i < held.size() && done + PIECE <= room + PIECE - 1 && !stop && spare_ram() > keep; i++) { while (!stop && (busy || now_ms() - used < 20)) std::this_thread::sleep_for(std::chrono::milliseconds(3)); const uint64_t n = std::min(PIECE, bytes - i * PIECE); locked &= f->hold(mapped, rows + i * PIECE, n); held[i] = 1; done += n; } } catch (...) {}
            if (!stop) std::fprintf(stderr, "[n-gram table] %.1f GB in RAM after %.0f s%s\n", done / 1e9, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), locked ? "" : ", which Windows may take back"); });
    }
    Ngram(const Ngram&) = delete; Ngram& operator=(const Ngram&) = delete;
    struct Reads {  // up to DEPTH reads under way
        HANDLE ev[DEPTH]; OVERLAPPED o[DEPTH] = {}; uint8_t row[DEPTH][ROW]; Reads() { for (auto& e : ev) e = CreateEventA(nullptr, TRUE, FALSE, nullptr); } ~Reads() { for (auto e : ev) CloseHandle(e); }
    };
    void fetch(const uint64_t* id, size_t n, float* out) const {
        thread_local Reads r; bool ok = true; auto finish = [&](size_t i) { DWORD got = 0; const size_t k = i % DEPTH; if (!GetOverlappedResult(file, &r.o[k], &got, TRUE) || got != row_size) ok = false; else if (ok) { if (ternary) { if constexpr (DIM % 128 == 0) tern_row<TFmt::PTQ1_0>(r.row[k], DIM, out + i * DIM); } else any_row(type, r.row[k], DIM, out + i * DIM); } };
        if (mapped) {  // what is held needs no read; the rest, in their places, as usual
            thread_local std::vector<uint64_t> far_id; thread_local std::vector<size_t> far_at; thread_local std::vector<float> far_out; far_id.clear(); far_at.clear();
            for (size_t i = 0; i < n; i++) if (const uint8_t* p = in_ram(rows + id[i] * row_size)) { if (ternary) { if constexpr (DIM % 128 == 0) tern_row<TFmt::PTQ1_0>(p, DIM, out + i * DIM); } else any_row(type, p, DIM, out + i * DIM); } else { far_id.push_back(id[i]); far_at.push_back(i); }
            if (far_id.size() < n) { if (far_id.empty()) return; const std::vector<uint64_t> ids = far_id; const std::vector<size_t> at = far_at; std::vector<float> o(ids.size() * DIM); fetch(ids.data(), ids.size(), o.data()); for (size_t i = 0; i < at.size(); i++) std::memcpy(out + at[i] * DIM, &o[i * DIM], size_t(DIM) * 4); return; }
        }
        size_t done = 0; for (size_t i = 0; i < n; i++) { if (i - done == DEPTH) finish(done++); const size_t k = i % DEPTH; const uint64_t at = rows + id[i] * row_size; r.o[k] = {}; r.o[k].Offset = DWORD(at); r.o[k].OffsetHigh = DWORD(at >> 32); r.o[k].hEvent = r.ev[k];
            if (!ReadFile(file, r.row[k], DWORD(row_size), nullptr, &r.o[k]) && GetLastError() != ERROR_IO_PENDING) { while (done < i) finish(done++); throw std::runtime_error(f->path + ": read error"); } }
        while (done < n) finish(done++); if (!ok) throw std::runtime_error(f->path + ": read error");
    }
    static int plain(int t) { return t < 0 || t == C::VOCAB ? C::GRAM_IMAGE : t; }  // image rows have ids below 0, or VOCAB when they come from the past
    // The vectors of n tokens, OUT_DIM values each. past: the two tokens before them, the later one last, -1 for none.
    // Which rows n tokens need, HEADS each.
    static void rows_of(const int* t, int n, const int* past, uint64_t* id) { constexpr uint64_t eos = C::GRAM_EOS;
        for (int i = 0; i < n; i++) { auto before = [&](int k) { return i >= k ? plain(t[i - k]) : past[2 + i - k]; }; const int b1 = before(1); const bool c1 = b1 < 0 || uint64_t(b1) == eos; const int b2 = before(2); const bool c2 = c1 || b2 < 0 || uint64_t(b2) == eos;  // a text's end cuts off what came before it
            const uint64_t two = uint64_t(plain(t[i])) * C::GRAM_MUL[0] ^ (c1 ? eos : uint64_t(b1)) * C::GRAM_MUL[1], three = two ^ (c2 ? eos : uint64_t(b2)) * C::GRAM_MUL[2]; for (int h = 0; h < HEADS; h++) id[size_t(i) * HEADS + h] = (h < HEADS / 2 ? two : three) % C::GRAM_SIZE[h] + C::GRAM_OFFSET[h]; }
    }
    // A prompt is known in advance: its rows are read in the background, while the GPU works on the tokens before them. look_up() then only waits for what is
    // not there yet. If other tokens come than were announced, it reads as usual.
    struct Ahead { std::vector<int> t; int past[2]; std::vector<float> v; std::atomic<int> done{0}, wanted{0}; std::atomic<bool> stop{false}; int at = 0; bool bad = false; std::thread th; ~Ahead() { stop = true; if (th.joinable()) th.join(); } };
    std::unique_ptr<Ahead> ahead_; static constexpr int STEP = 64, SPAN = 8192;  // tokens per read, and how far it runs in front
    void ahead(const int* t, int n, const int* past) {
        ahead_.reset(); if (n < 256) return; auto a = std::make_unique<Ahead>(); a->t.assign(t, t + n); a->past[0] = past[0]; a->past[1] = past[1]; a->v.resize(size_t(std::min(n, SPAN)) * OUT_DIM); Ahead* p = a.get();
        p->th = std::thread([this, p, n] { try { std::vector<uint64_t> id(size_t(STEP) * HEADS); std::vector<float> o(size_t(STEP) * OUT_DIM); for (int i = 0; i < n && !p->stop;) { const int k = std::min(STEP, n - i); if (i + k > p->wanted + SPAN) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); continue; }
                int b[2] = {i > 1 ? p->t[i - 2] : i ? p->past[1] : p->past[0], i ? p->t[i - 1] : p->past[1]}; for (int& x : b) if (x >= 0) x = plain(x); rows_of(&p->t[i], k, b, id.data()); fetch(id.data(), size_t(k) * HEADS, o.data()); const int ring = int(p->v.size() / OUT_DIM); for (int j = 0; j < k; j++) std::memcpy(&p->v[size_t((i + j) % ring) * OUT_DIM], &o[size_t(j) * OUT_DIM], size_t(OUT_DIM) * 4); i += k; p->done = i; } } catch (...) { p->bad = true; p->done = n; } });
        ahead_ = std::move(a);
    }
    void look_up(const int* t, int n, const int* past, float* out) {
        if (auto* a = ahead_.get()) { const int at = a->at, N = int(a->t.size()); const int p1 = at ? a->t[at - 1] : a->past[1], ring = int(a->v.size() / OUT_DIM);
            if (at + n <= N && n <= ring && std::equal(t, t + n, a->t.begin() + at) && (past[1] == p1 || (past[1] >= 0 && p1 >= 0 && plain(past[1]) == plain(p1)))) { a->wanted = at; while (a->done < at + n) std::this_thread::sleep_for(std::chrono::microseconds(200)); if (!a->bad) { for (int i = 0; i < n; i++) std::memcpy(out + size_t(i) * OUT_DIM, &a->v[size_t((at + i) % ring) * OUT_DIM], size_t(OUT_DIM) * 4); a->at = at + n; a->wanted = at + n; if (a->at == N) ahead_.reset(); return; } }
            ahead_.reset(); }
        struct Using { const Ngram& g; Using(const Ngram& x) : g(x) { g.busy++; } ~Using() { g.used = now_ms(); g.busy--; } } mark(*this);  // the background reader waits
        std::vector<uint64_t> id(size_t(n) * HEADS); rows_of(t, n, past, id.data());
        if (n <= 32) fetch(id.data(), id.size(), out); else { std::atomic<bool> ok{true}; parallel_for((n + 31) / 32, [&](int k) { const size_t a = size_t(k) * 32 * HEADS; try { fetch(&id[a], std::min(id.size() - a, size_t(32) * HEADS), out + a * DIM); } catch (...) { ok = false; } }, 8); if (!ok) throw std::runtime_error(f->path + ": read error"); }
    }
};
} // namespace b4a
