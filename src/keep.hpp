// Conversations kept in files, so that a model can be unloaded and find its context again when it comes back.
// A file starts with the conversation's tokens and checkpoint positions. Those are read for every file when the model loads, so the best match
// for a new prompt is found without touching the caches, which can be gigabytes. Files hold the text of conversations as tokens: treat them as private.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace b4a {
// What tells one version of a model file from another, without reading all of it.
inline std::string file_mark(const std::string& path) {
    if (path.empty()) return "-"; std::error_code e; const auto p = std::filesystem::u8path(path); const auto n = std::filesystem::file_size(p, e); const auto t = std::filesystem::last_write_time(p, e);
    return std::to_string(n) + "@" + std::to_string(t.time_since_epoch().count());
}

// The same from all that a file holds, so that a copy of it counts as the same. For RotQuant's table: what was packed with one table is noise with another.
inline std::string content_mark(const std::string& path) {
    std::unique_ptr<FILE, int (*)(FILE*)> f(fopen(path.c_str(), "rb"), fclose); if (!f) return "-"; std::vector<uint64_t> b(1 << 17); uint64_t h = 14695981039346656037ull, n = 0;
    for (size_t k; (k = fread(b.data(), 1, b.size() * 8, f.get()));) { n += k; if (k % 8) std::memset(reinterpret_cast<char*>(b.data()) + k, 0, 8 - k % 8); for (size_t i = 0; i < (k + 7) / 8; i++) { h = (h ^ b[i]) * 1099511628211ull; h ^= h >> 32; } }
    char s[40]; snprintf(s, sizeof s, "%llu#%016llx", static_cast<unsigned long long>(n), static_cast<unsigned long long>(h)); return s;
}

class Keeper {
    static constexpr char MAGIC[9] = "B4AKEEP1";
    static constexpr uint64_t SPARE = 1ull << 30;  // disk space that is always left free
    using File = std::unique_ptr<FILE, int (*)(FILE*)>;
    std::filesystem::path dir; std::string key; uint64_t most = 0; size_t few = 0;  // the `few` newest files stay even if they take more than `most`

    static std::string text(const std::filesystem::path& p) { const auto u = p.u8string(); return std::string(u.begin(), u.end()); }
    static bool get(FILE* f, void* p, size_t n) { return fread(p, 1, n, f) == n; }
    static bool put(FILE* f, const void* p, size_t n) { for (size_t o = 0; o < n;) { const size_t k = std::min<size_t>(n - o, 64u << 20); if (fwrite(static_cast<const char*>(p) + o, 1, k, f) != k) return false; o += k; } return true; }
    template <class T> static bool get(FILE* f, std::vector<T>& v, uint64_t limit) { uint64_t n; if (!get(f, &n, 8) || n > limit) return false; v.resize(n); return get(f, v.data(), n * sizeof(T)); }
    template <class T> static bool put(FILE* f, const std::vector<T>& v) { const uint64_t n = v.size(); return put(f, &n, 8) && put(f, v.data(), n * sizeof(T)); }

public:
    static constexpr int LEAST = 1024;  // shorter conversations are read again faster than they are worth keeping
    struct Entry { std::string path; std::vector<int> have, marks; uint64_t bytes = 0, start = 0; std::filesystem::file_time_type used; };
    struct Blob { const void *head = nullptr, *data = nullptr; uint64_t head_size = 0, size = 0; };
    std::vector<Entry> list;

    bool on() const { return most > 0; }
    std::filesystem::path aside(long long id) const { return dir / ("chat-" + std::to_string(id) + ".toarchive"); }  // not among the saved ones, and not counted with them
    bool fits(uint64_t sum, size_t count) const { return sum <= most || count <= few; }  // this many conversations of this size together
    void open(const std::string& folder, const std::string& k, double gib, int least = 0) {
        if (folder.empty() || gib <= 0) return; std::error_code e; dir = std::filesystem::u8path(folder); std::filesystem::create_directories(dir, e); if (!std::filesystem::is_directory(dir, e)) { fprintf(stderr, "cannot use the folder for saved conversations\n"); return; }
        key = k; most = uint64_t(gib * 1073741824.0); few = size_t(std::max(least, 0));
        for (auto& f : std::filesystem::directory_iterator(dir, e)) { if (f.path().extension() == ".part") { std::error_code x; std::filesystem::remove(f.path(), x); } else if (Entry n; f.path().extension() == ".b4ak" && head(f.path(), n)) list.push_back(std::move(n)); }
        if (!list.empty()) fprintf(stderr, "%zu saved conversation%s for this model\n", list.size(), list.size() == 1 ? "" : "s");
    }
    bool head(const std::filesystem::path& p, Entry& n) {
        File f(_wfopen(p.c_str(), L"rb"), fclose); char m[8]; std::vector<char> k; uint64_t total; if (!f || !get(f.get(), m, 8) || std::memcmp(m, MAGIC, 8) || !get(f.get(), k, 4096) || std::string(k.begin(), k.end()) != key) return false;
        std::error_code e; if (!get(f.get(), &total, 8) || total != std::filesystem::file_size(p, e) || e || !get(f.get(), n.have, 1u << 24) || !get(f.get(), n.marks, 4096)) return false;
        int last = 0; for (int x : n.marks) { if (x <= last || x > int(n.have.size())) return false; last = x; }
        n.path = text(p); n.bytes = total; n.start = uint64_t(_ftelli64(f.get())); n.used = std::filesystem::last_write_time(p, e); return true;
    }
    // room(i, head, head size, data size): memory for the whole cache (i = -1) or for checkpoint i, or NULL to give up.
    bool read(const Entry& n, const std::function<void*(int, const void*, uint64_t, uint64_t)>& room) {
        File f(_wfopen(std::filesystem::u8path(n.path).c_str(), L"rb"), fclose); if (!f || _fseeki64(f.get(), int64_t(n.start), SEEK_SET)) return false; uint64_t left = n.bytes - n.start;
        for (int i = -1; i < int(n.marks.size()); i++) { uint64_t h[2]; if (left < 16 || !get(f.get(), h, 16) || h[0] > 4096 || h[0] > left - 16 || h[1] > left - 16 - h[0]) return false; left -= 16 + h[0] + h[1]; std::vector<char> top(h[0]); if (!get(f.get(), top.data(), h[0])) return false; void* d = room(i, top.data(), h[0], h[1]); if (!d || !get(f.get(), d, h[1])) return false; }
        return true;
    }
    void touch(Entry& n) { std::error_code e; n.used = std::filesystem::file_time_type::clock::now(); std::filesystem::last_write_time(std::filesystem::u8path(n.path), n.used, e); }

    uint64_t size(const std::vector<int>& have, const std::vector<int>& marks, const std::vector<Blob>& blobs) const { uint64_t n = 8 + 8 + key.size() + 8 + 8 + have.size() * 4 + 8 + marks.size() * 4; for (auto& b : blobs) n += 16 + b.head_size + b.size; return n; }
    // One file, which has its name only when it is complete.
    bool store(const std::filesystem::path& p, uint64_t total, const std::vector<int>& have, const std::vector<int>& marks, const std::vector<Blob>& blobs) const {
        std::error_code e; auto part = p; part.replace_extension(".part");
        bool ok = false; { File f(_wfopen(part.c_str(), L"wb"), fclose); const std::vector<char> kv(key.begin(), key.end()); if (f) { ok = put(f.get(), MAGIC, 8) && put(f.get(), kv) && put(f.get(), &total, 8) && put(f.get(), have) && put(f.get(), marks); for (auto& b : blobs) { const uint64_t h[2] = {b.head_size, b.size}; ok = ok && put(f.get(), h, 16) && put(f.get(), b.head, b.head_size) && put(f.get(), b.data, b.size); } ok = fflush(f.get()) == 0 && ok; } }
        if (ok) { std::filesystem::rename(part, p, e); ok = !e; } if (!ok) { std::filesystem::remove(part, e); fprintf(stderr, "could not write a saved conversation\n"); return false; } return true;
    }
    // Takes in files that came into the folder after the start, such as conversations back from the archive. Returns how many.
    int look() {
        int n = 0; std::error_code e; if (!on()) return 0; std::erase_if(list, [&](const Entry& x) { return !std::filesystem::exists(std::filesystem::u8path(x.path), e); });
        for (auto& f : std::filesystem::directory_iterator(dir, e)) if (f.path().extension() == ".b4ak" && std::none_of(list.begin(), list.end(), [&](const Entry& x) { return x.path == text(f.path()); })) if (Entry x; head(f.path(), x)) { list.push_back(std::move(x)); n++; } return n;
    }

    bool write(const std::vector<int>& have, const std::vector<int>& marks, const std::vector<Blob>& blobs) {
        auto within = [](const std::vector<int>& a, const std::vector<int>& b) { return a.size() <= b.size() && std::equal(a.begin(), a.end(), b.begin()); };
        for (auto& n : list) if (within(have, n.have)) { touch(n); return false; }  // already there
        uint64_t total = 8 + 8 + key.size() + 8 + 8 + have.size() * 4 + 8 + marks.size() * 4; for (auto& b : blobs) total += 16 + b.head_size + b.size; if (!fits(total, 1)) return false;
        auto drop = [&](size_t i) { std::error_code e; std::filesystem::remove(std::filesystem::u8path(list[i].path), e); list.erase(list.begin() + i); };
        // Make room: the files of every model in the folder count, and the one used longest ago goes first.
        std::error_code e; struct Old { std::filesystem::path p; uint64_t n; std::filesystem::file_time_type t; }; std::vector<Old> old; uint64_t used = 0; for (auto& f : std::filesystem::directory_iterator(dir, e)) if (f.path().extension() == ".b4ak") { old.push_back({f.path(), f.file_size(e), f.last_write_time(e)}); used += old.back().n; }
        std::sort(old.begin(), old.end(), [](auto& a, auto& b) { return a.t < b.t; }); size_t k = 0;
        std::stable_partition(old.begin(), old.end(), [&](const Old& o) { const auto p = text(o.p); return std::any_of(list.begin(), list.end(), [&](const Entry& n) { return n.path == p && within(n.have, have); }); });  // but first of all those that the new one continues
        auto space = [&] { const auto s = std::filesystem::space(dir, e); return e ? uint64_t(0) : uint64_t(s.available); };
        // Check first that it can fit at all, so that nothing is deleted for a save that then fails.
        auto full = [&] { fprintf(stderr, "not enough disk space to save a conversation: it needs %.1f GiB and %.1f GiB is free, of which %.0f GiB stays free\n", total / 1073741824.0, space() / 1073741824.0, SPARE / 1073741824.0); return false; };
        if (space() + used < total + SPARE) return full();
        while (k < old.size() && (!fits(used + total, old.size() - k + 1) || space() < total + SPARE)) { std::filesystem::remove(old[k].p, e); used -= old[k].n; const auto gone = text(old[k].p); std::erase_if(list, [&](const Entry& n) { return n.path == gone; }); k++; }
        if (space() < total + SPARE) return full();
        std::filesystem::path p; const auto stamp = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count(); for (int i = 0;; i++) { p = dir / (std::to_string(stamp) + "-" + std::to_string(i) + ".b4ak"); if (!std::filesystem::exists(p, e)) break; }
        if (!store(p, total, have, marks, blobs)) return false;
        for (size_t i = list.size(); i--;) if (within(list[i].have, have)) drop(i);  // the new one continues it
        if (Entry n; head(p, n)) list.push_back(std::move(n)); return true;
    }
};
} // namespace b4a
