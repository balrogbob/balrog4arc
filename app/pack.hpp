// The files of balrog4arc inside one .exe: behind the program stand blocks made with Windows' own LZMS compression, then a foot that says where they begin.
//   A stream of files: [u32 length of the path][path, UTF-8, with /][u64 size][bytes]..., cut into blocks of BLOCK bytes: [u32 packed][u32 whole][u64 check][bytes]
#pragma once
#include <windows.h>
#include <compressapi.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <stdexcept>
#include <string>
#include <vector>

namespace pack {
namespace fs = std::filesystem;
constexpr size_t BLOCK = 64u << 20;
constexpr char MAGIC[17] = "balrog4arc-pack1";
struct Foot { char magic[16]; uint64_t begin, whole; char version[32]; };  // whole: bytes of the stream before packing

inline uint64_t check(const uint8_t* p, size_t n) {  // FNV-1a over words: finds a damaged download, and is no protection against a wilful change
    uint64_t h = 1469598103934665603ull, v = 0;
    for (; n >= 8; p += 8, n -= 8) { memcpy(&v, p, 8); h = (h ^ v) * 1099511628211ull; }
    for (; n; p++, n--) h = (h ^ *p) * 1099511628211ull;
    return h;
}
inline std::string utf8(const std::wstring& s) { std::string o(size_t(WideCharToMultiByte(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0, nullptr, nullptr)), 0); WideCharToMultiByte(CP_UTF8, 0, s.data(), int(s.size()), o.data(), int(o.size()), nullptr, nullptr); return o; }
inline std::wstring wide(const std::string& s) { std::wstring o(size_t(MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0)), 0); MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), o.data(), int(o.size())); return o; }
inline std::runtime_error wrong(const char* what) { return std::runtime_error(std::string(what) + " (Windows error " + std::to_string(GetLastError()) + ")"); }

inline bool foot(const fs::path& exe, Foot& f) {
    std::ifstream in(exe, std::ios::binary | std::ios::ate); const auto size = uint64_t(in.tellg());
    if (!in || size < sizeof f) return false;
    in.seekg(std::streamoff(size - sizeof f)); in.read(reinterpret_cast<char*>(&f), sizeof f);
    return in && !memcmp(f.magic, MAGIC, 16) && f.begin < size && !f.version[31];
}

// exe: the program without files; the result is a copy of it with all files of the folder behind it.
inline void make(const fs::path& exe, const fs::path& folder, const fs::path& out, const std::string& version) {
    if (version.empty() || version.size() > 31) throw std::runtime_error("the version must have 1 to 31 letters");
    fs::copy_file(exe, out, fs::copy_options::overwrite_existing); Foot f{}; memcpy(f.magic, MAGIC, 16); memcpy(f.version, version.data(), version.size()); f.begin = fs::file_size(out);
    std::ofstream to(out, std::ios::binary | std::ios::app); std::vector<uint8_t> raw; raw.reserve(BLOCK);
    using Bytes = std::vector<uint8_t>; std::deque<std::future<std::pair<Bytes, Bytes>>> line;  // blocks at work, in their order: {head, packed}
    const auto store = [&] { const auto [head, body] = line.front().get(); line.pop_front(); to.write(reinterpret_cast<const char*>(head.data()), std::streamsize(head.size())); to.write(reinterpret_cast<const char*>(body.data()), std::streamsize(body.size())); };
    const auto flush = [&] { if (raw.empty()) return; if (line.size() >= 5) store();
        line.push_back(std::async(std::launch::async, [in = std::move(raw)] { COMPRESSOR_HANDLE c = nullptr; if (!CreateCompressor(COMPRESS_ALGORITHM_LZMS, nullptr, &c)) throw wrong("no compressor"); struct Close { COMPRESSOR_HANDLE h; ~Close() { CloseCompressor(h); } } close{c};
            DWORD block = DWORD(BLOCK); SetCompressorInformation(c, COMPRESS_INFORMATION_CLASS_BLOCK_SIZE, &block, sizeof block); SIZE_T n = 0; Compress(c, in.data(), in.size(), nullptr, 0, &n); Bytes o(n), h(16); if (!Compress(c, in.data(), in.size(), o.data(), o.size(), &n)) throw wrong("packing failed"); o.resize(n);
            const uint32_t sizes[2] = {uint32_t(n), uint32_t(in.size())}; const uint64_t sum = check(in.data(), in.size()); memcpy(h.data(), sizes, 8); memcpy(h.data() + 8, &sum, 8); return std::pair(std::move(h), std::move(o)); }));
        raw = Bytes(); raw.reserve(BLOCK); };
    const auto put = [&](const void* p, size_t n) { auto* b = static_cast<const uint8_t*>(p); f.whole += n; while (n) { const size_t k = (std::min)(n, BLOCK - raw.size()); raw.insert(raw.end(), b, b + k); b += k; n -= k; if (raw.size() == BLOCK) flush(); } };
    std::vector<fs::path> all; for (auto& e : fs::recursive_directory_iterator(folder)) if (e.is_regular_file()) all.push_back(e.path());
    // Files of one kind beside each other pack better: the engines share much of their code.
    std::sort(all.begin(), all.end(), [](auto& a, auto& b) { return std::pair(a.extension(), a) < std::pair(b.extension(), b); });
    std::vector<char> piece(1 << 20);
    for (auto& p : all) { std::string name = utf8(fs::relative(p, folder).generic_wstring()); if (name == "VERSION") name += ".new";  // gets its name when all is there: a set-up that was cut off begins again
        const uint32_t n = uint32_t(name.size()); const uint64_t size = fs::file_size(p); put(&n, 4); put(name.data(), n); put(&size, 8);
        std::ifstream in(p, std::ios::binary); uint64_t left = size; while (left) { in.read(piece.data(), std::streamsize((std::min)(left, uint64_t(piece.size())))); const auto got = in.gcount(); if (got <= 0) throw std::runtime_error("cannot read " + name); put(piece.data(), size_t(got)); left -= uint64_t(got); } }
    flush(); while (!line.empty()) store(); to.write(reinterpret_cast<const char*>(&f), sizeof f); to.flush(); if (!to) throw std::runtime_error("the file could not be written: is the drive full?");
}

// A path from the stream may only name something below the folder.
inline fs::path below(const std::string& name) {
    const fs::path p = wide(name); if (name.empty() || name.size() > 1000 || p.is_absolute() || p.has_root_path() || name.find(':') != std::string::npos) throw std::runtime_error("the file is damaged: a wrong path");
    for (auto& part : p) if (part == L"..") throw std::runtime_error("the file is damaged: a wrong path");
    return p;
}

// Writes all files into the folder, over older ones. tell(0..1) may return false to stop.
inline void open(const fs::path& exe, const fs::path& folder, const std::function<bool(double)>& tell) {
    Foot f; if (!foot(exe, f)) throw std::runtime_error("this program carries no files");
    std::ifstream in(exe, std::ios::binary); in.seekg(std::streamoff(f.begin)); std::vector<uint8_t> raw, tight; size_t at = 0; uint64_t had = 0;
    DECOMPRESSOR_HANDLE d = nullptr; if (!CreateDecompressor(COMPRESS_ALGORITHM_LZMS, nullptr, &d)) throw wrong("no decompressor"); struct Close { DECOMPRESSOR_HANDLE h; ~Close() { CloseDecompressor(h); } } close{d};
    const auto more = [&] { uint32_t head[2]; uint64_t sum; in.read(reinterpret_cast<char*>(head), 8); in.read(reinterpret_cast<char*>(&sum), 8); if (!in || !head[1] || head[1] > BLOCK || head[0] > 2 * BLOCK) throw std::runtime_error("the file is damaged: download it again");
        tight.resize(head[0]); raw.resize(head[1]); in.read(reinterpret_cast<char*>(tight.data()), head[0]); SIZE_T n = 0; if (!in || !Decompress(d, tight.data(), tight.size(), raw.data(), raw.size(), &n) || n != raw.size() || check(raw.data(), n) != sum) throw std::runtime_error("the file is damaged: download it again");
        at = 0; had += n; if (!tell(double(had) / double(f.whole))) throw std::runtime_error("stopped"); };
    uint64_t taken = 0; const auto take = [&](uint64_t n, const std::function<void(const uint8_t*, size_t)>& to) { taken += n; if (taken > f.whole) throw std::runtime_error("the file is damaged: download it again"); while (n) { if (at == raw.size()) more(); const size_t k = size_t((std::min)(n, uint64_t(raw.size() - at))); to(raw.data() + at, k); at += k; n -= k; } };
    while (taken < f.whole) { uint32_t n = 0; uint64_t size = 0; std::string name; std::vector<uint8_t> v; const auto keep = [&](const uint8_t* p, size_t k) { v.insert(v.end(), p, p + k); };
        take(4, keep); memcpy(&n, v.data(), 4); v.clear(); if (!n || n > 1000) throw std::runtime_error("the file is damaged: a wrong path"); take(n, keep); name.assign(v.begin(), v.end()); v.clear(); take(8, keep); memcpy(&size, v.data(), 8);
        const fs::path p = folder / below(name); fs::create_directories(p.parent_path()); std::ofstream out(p, std::ios::binary | std::ios::trunc); if (!out) throw std::runtime_error("cannot write " + utf8(p.wstring()) + ": is it in use?");
        take(size, [&](const uint8_t* b, size_t k) { out.write(reinterpret_cast<const char*>(b), std::streamsize(k)); }); out.close(); if (!out) throw std::runtime_error("cannot write " + utf8(p.wstring()) + ": is the drive full?"); }
}
} // namespace pack
