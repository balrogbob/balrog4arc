// Minimal GGUF v2/v3 reader. Positional reads are thread-safe. Every tensor is bounds-checked against
// the file size up front, so a partial download is rejected before anything reaches the GPU.
#pragma once
#include <algorithm>
#include <cstdint>
#include <mutex>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace b4a {

struct BlockInfo { int weights; int bytes; const char* name; };
inline BlockInfo block_info(uint32_t t) {
    switch (t) {
        case 0: return {1, 4, "F32"};      case 1: return {1, 2, "F16"};      case 2: return {32, 18, "Q4_0"};
        case 8: return {32, 34, "Q8_0"};   case 10: return {256, 84, "Q2_K"}; case 11: return {256, 110, "Q3_K"};
        case 12: return {256, 144, "Q4_K"}; case 13: return {256, 176, "Q5_K"}; case 14: return {256, 210, "Q6_K"};
        case 16: return {256, 66, "IQ2_XXS"}; case 17: return {256, 74, "IQ2_XS"}; case 18: return {256, 98, "IQ3_XXS"};
        case 19: return {256, 50, "IQ1_S"}; case 20: return {32, 18, "IQ4_NL"}; case 42: return {64, 18, "Q2_0"}; case 21: return {256, 110, "IQ3_S"};
        case 22: return {256, 82, "IQ2_S"}; case 23: return {256, 136, "IQ4_XS"}; case 29: return {256, 56, "IQ1_M"};
        case 30: return {1, 2, "BF16"};       case 39: return {32, 17, "MXFP4"};
        case 142: return {128, 34, "PQ2_0"}; case 143: return {128, 28, "PTQ1_0"}; case 146: return {128, 36, "PTQ1_S"};  // PrismML ternary
        default: return {0, 0, "unsupported"};
    }
}

struct Tensor { uint32_t type = 0; std::vector<uint64_t> dims; uint64_t offset = 0, bytes = 0; };

class Gguf {
public:
    std::string path; uint64_t file_size = 0;
    std::unordered_map<std::string, int64_t> ints; std::unordered_map<std::string, std::string> strs; std::unordered_map<std::string, float> floats;
    std::unordered_map<std::string, std::vector<std::string>> str_arrays; std::unordered_map<std::string, std::vector<int64_t>> int_arrays;  // tokenizer and Hadamard data only
    std::map<std::string, Tensor> tensors;

    // partial: accept an unfinished download (tests only); check complete() before reading a tensor.
    // other: the first 4 bytes of another format to accept; such a file is only opened, and `foreign` is set.
    bool foreign = false;
    explicit Gguf(const std::string& p, bool partial = false, const char* other = nullptr) : path(p), partial_(partial) {
        open_file();
        try { char m[4] = {}; if (other && file_size >= 4) read(0, m, 4); if (other && !std::memcmp(m, other, 4)) foreign = true; else parse(); } catch (...) { close_file(); throw; }
    }
    ~Gguf() { close_file(); }
    Gguf(const Gguf&) = delete; Gguf& operator=(const Gguf&) = delete;

    const Tensor& at(const std::string& n) const { auto it = tensors.find(n); if (it == tensors.end()) fail("missing tensor " + n); return it->second; }
    bool complete(const Tensor& t) const { return t.offset <= file_size && t.bytes <= file_size - t.offset; }
    // Identifies a quant by its tensors' names, types and shapes. tools/make_module.py computes the same value.
    std::string signature() const {
        uint64_t h = 0xcbf29ce484222325ull; auto add = [&](const std::string& s) { for (unsigned char c : s) h = (h ^ c) * 0x100000001b3ull; };
        for (auto& [n, t] : tensors) { std::string d; for (auto x : t.dims) d += (d.empty() ? "" : "x") + std::to_string(x); add(n + "|" + std::to_string(t.type) + "|" + d + ";"); }
        char s[17]; snprintf(s, sizeof s, "%016llx", (unsigned long long)h); return s;
    }
    bool has(const std::string& n) const { return tensors.count(n) != 0; }
    int64_t arch_int(const std::string& key, int64_t dflt) const { auto it = ints.find(strs.at("general.architecture") + "." + key); return it == ints.end() ? dflt : it->second; }

    // The whole file as memory, or null. Pages are read when touched, a few at a time: on a slow drive, touch them in order beforehand.
    const uint8_t* map() const {
#ifdef _WIN32
        HANDLE m = CreateFileMappingA(h_, nullptr, PAGE_READONLY, 0, 0, nullptr); if (!m) return nullptr; auto* p = static_cast<const uint8_t*>(MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0)); CloseHandle(m); return p;  // unmapped when the program ends
#else
        return nullptr;
#endif
    }
    // Reads a stretch of the mapped file in one go and keeps its pages in RAM, to the effect of llama.cpp's --mmap with --mlock. Such pages are ordinary RAM: they count neither
    // against what the GPU can reach nor against Windows' limit on committed memory. False if Windows would not promise to keep them; then they are only in memory for now.
    bool hold(const uint8_t* mapped, uint64_t off, uint64_t n) const {
        thread_local std::vector<uint8_t> b; b.resize(1 << 20); for (uint64_t i = 0; i < n; i += b.size()) read(off + i, b.data(), std::min<uint64_t>(b.size(), n - i));  // mapped pages alone would be read a few at a time
        const uint8_t* p = mapped + off; volatile uint8_t s = 0; for (uint64_t i = 0; i < n; i += 4096) s = s + p[i]; s = s + p[n - 1];
#ifdef _WIN32
        // Not VirtualLock: on Windows 10 that counts against committed memory in full. A hard minimum for the working set does not, and Windows then takes no page
        // from a program that is below it.
        static std::mutex one; std::lock_guard g(one); static uint64_t held = 0, sure = 0; held += n; if (held <= sure) return true; struct Counters { DWORD cb, faults; SIZE_T peak, now, a, b, c, d, e, f; } c{}; c.cb = sizeof c;
        using Info = BOOL(WINAPI*)(HANDLE, Counters*, DWORD); static const auto info = reinterpret_cast<Info>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleA("kernel32.dll"), "K32GetProcessMemoryInfo"))); if (!info || !info(GetCurrentProcess(), &c, sizeof c)) return false;
        const SIZE_T want = c.now + (SIZE_T(1) << 30); if (!SetProcessWorkingSetSizeEx(GetCurrentProcess(), want, want + (SIZE_T(16) << 30), QUOTA_LIMITS_HARDWS_MIN_ENABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE)) return false; sure = held + (uint64_t(1) << 29); return true;
#else
        return false;
#endif
    }
    void read(uint64_t off, void* dst, uint64_t n) const {
        auto* p = static_cast<char*>(dst);
        if (off > file_size || n > file_size - off) fail("read past end of file");
        while (n) {
#ifdef _WIN32
            OVERLAPPED o{}; o.Offset = DWORD(off); o.OffsetHigh = DWORD(off >> 32); DWORD got = 0;
            if (!ReadFile(h_, p, DWORD(n < (1u << 30) ? n : (1u << 30)), &got, &o) || !got) fail("read error");
#else
            ssize_t got = pread(h_, p, n, off_t(off)); if (got <= 0) fail("read error");
#endif
            p += got; off += uint64_t(got); n -= uint64_t(got);
        }
    }

private:
    bool partial_ = false;
#ifdef _WIN32
    HANDLE h_ = INVALID_HANDLE_VALUE;
    void open_file() {
        h_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        LARGE_INTEGER s{}; if (h_ == INVALID_HANDLE_VALUE || !GetFileSizeEx(h_, &s)) fail("cannot open"); file_size = uint64_t(s.QuadPart);
    }
    void close_file() { if (h_ != INVALID_HANDLE_VALUE) CloseHandle(h_); h_ = INVALID_HANDLE_VALUE; }
#else
    int h_ = -1;
    void open_file() { h_ = ::open(path.c_str(), O_RDONLY); struct stat s{}; if (h_ < 0 || fstat(h_, &s)) fail("cannot open"); file_size = uint64_t(s.st_size); }
    void close_file() { if (h_ >= 0) ::close(h_); h_ = -1; }
#endif
    std::vector<char> buf_; uint64_t buf_off_ = 0, pos_ = 0;  // buffered cursor for header parsing
    [[noreturn]] void fail(const std::string& m) const { throw std::runtime_error(path + ": " + m); }

    void take(void* dst, uint64_t n) {
        auto* d = static_cast<char*>(dst);
        while (n) {
            if (pos_ < buf_off_ || pos_ >= buf_off_ + buf_.size()) {
                if (pos_ >= file_size) fail("header is truncated");
                buf_off_ = pos_; buf_.resize(size_t(std::min<uint64_t>(4u << 20, file_size - pos_))); read(buf_off_, buf_.data(), buf_.size());
            }
            uint64_t k = std::min<uint64_t>(n, buf_off_ + buf_.size() - pos_); std::memcpy(d, buf_.data() + (pos_ - buf_off_), k); d += k; pos_ += k; n -= k;
        }
    }
    template <class T> T get() { T v; take(&v, sizeof v); return v; }
    std::string str() { auto n = get<uint64_t>(); if (n > file_size - pos_) fail("bad string length"); std::string s(n, 0); take(s.data(), n); return s; }
    static int scalar_size(uint32_t t) { static const int z[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8}; return t < 13 ? z[t] : 0; }
    void value(const std::string& key, uint32_t t) {
        if (t == 8) { strs[key] = str(); return; }
        if (t == 9) {
            auto et = get<uint32_t>(); auto n = get<uint64_t>();
            if (et == 8) { const bool keep = key.rfind("tokenizer.ggml.", 0) == 0 || key.rfind("prism.hadamard.", 0) == 0; auto* v = keep ? &str_arrays[key] : nullptr; for (uint64_t i = 0; i < n; i++) { auto s = str(); if (v) v->push_back(std::move(s)); } return; }
            if ((et == 4 || et == 5) && (key == "tokenizer.ggml.token_type" || key == "dflash.target_layers" || key.ends_with(".rope.dimension_sections") || key.rfind("prism.hadamard.", 0) == 0)) { auto& v = int_arrays[key]; if (n > (file_size - pos_) / 4) fail("bad array in " + key); for (uint64_t i = 0; i < n; i++) v.push_back(get<int32_t>()); return; }
            int z = scalar_size(et); if (!z || n > (file_size - pos_) / z) fail("bad array in " + key); pos_ += n * z; return;
        }
        switch (t) {
            case 0: ints[key] = get<uint8_t>(); break;  case 1: ints[key] = get<int8_t>(); break;  case 2: ints[key] = get<uint16_t>(); break;
            case 3: ints[key] = get<int16_t>(); break;  case 4: ints[key] = get<uint32_t>(); break; case 5: ints[key] = get<int32_t>(); break;
            case 7: ints[key] = get<uint8_t>(); break;  case 10: case 11: ints[key] = get<int64_t>(); break;
            case 6: floats[key] = get<float>(); break;                case 12: get<double>(); break;
            default: fail("unknown value type in " + key);
        }
    }
    void parse() {
        if (get<uint32_t>() != 0x46554747u) fail("not a GGUF file");
        auto ver = get<uint32_t>(); if (ver < 2 || ver > 3) fail("unsupported GGUF version");
        auto nt = get<uint64_t>(), nk = get<uint64_t>(); if (nt > 1000000 || nk > 1000000) fail("implausible header");
        for (uint64_t i = 0; i < nk; i++) { auto k = str(); value(k, get<uint32_t>()); }
        for (uint64_t i = 0; i < nt; i++) {
            auto n = str(); Tensor t; auto nd = get<uint32_t>(); if (nd > 8) fail("bad tensor " + n); uint64_t ne = 1;
            for (uint32_t d = 0; d < nd; d++) { t.dims.push_back(get<uint64_t>()); ne *= t.dims.back(); }
            t.type = get<uint32_t>(); t.offset = get<uint64_t>(); auto b = block_info(t.type);
            if (!b.weights) { if (t.type != 24 && t.type != 25 && t.type != 26 && t.type != 27 && t.type != 28) fail("tensor " + n + " has unsupported type " + std::to_string(t.type)); static const int z[] = {1, 2, 4, 8, 8}; t.bytes = ne * z[t.type - 24]; }
            else { if (nd && t.dims[0] % b.weights) fail("tensor " + n + " row is not a whole number of blocks"); t.bytes = ne / b.weights * b.bytes; }
            tensors[n] = std::move(t);
        }
        uint64_t al = ints.count("general.alignment") ? uint64_t(ints["general.alignment"]) : 32; if (!al) fail("bad alignment"); uint64_t base = (pos_ + al - 1) / al * al;
        for (auto& [n, t] : tensors) { t.offset += base; if (!partial_ && !complete(t)) fail("incomplete file: tensor " + n + " ends past the end (is the download finished?)"); }
        if (!strs.count("general.architecture")) strs["general.architecture"] = "";
        buf_.clear(); buf_.shrink_to_fit();
    }
};
} // namespace b4a
