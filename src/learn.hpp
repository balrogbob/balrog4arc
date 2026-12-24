// The expert profile that a model learns while it is used: which experts this user's work needs, counted by the engine, added to what was known before, and
// kept in learned/<module>.bin on this computer. The next load places the experts by it. It holds counts only, no text.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>
namespace b4a {
class Learned {
    std::filesystem::path file_; std::vector<double> before_; std::vector<uint32_t> last_; double saved_ = 0; bool on_ = false;
public:
    static constexpr uint32_t MAGIC = 0x50453451u;
    // What was learned earlier counts as this many uses for each expert at most, about half a million tokens. So newer work slowly outweighs older work.
    static constexpr double MOST = 20000, SHIPPED = 4000, EVERY = 120;  // SHIPPED: what the profile that comes with balrog4arc counts as, so that a first short talk does not outweigh it. EVERY: seconds between two saves
    static std::vector<uint32_t> read(const std::filesystem::path& p) {  // empty: no usable profile
        std::error_code ec; const auto size = std::filesystem::file_size(p, ec); if (ec || size < 8 || size % 4 || size > (64u << 20)) return {}; std::unique_ptr<FILE, int (*)(FILE*)> f(fopen(p.string().c_str(), "rb"), [](FILE* q) { return q ? fclose(q) : 0; }); uint32_t magic = 0; std::vector<uint32_t> c(size_t(size / 4 - 1));
        if (!f || fread(&magic, 4, 1, f.get()) != 1 || magic != MAGIC || fread(c.data(), 4, c.size(), f.get()) != c.size()) return {}; return c;
    }
    static std::vector<double> weighed(const std::vector<uint32_t>& c, double least, double most) { double sum = 0; for (auto x : c) sum += x; std::vector<double> o(c.begin(), c.end()); if (sum <= 0) return o; const double n = double(c.size()), want = std::clamp(sum, least * n, most * n) / sum; for (auto& x : o) x *= want; return o; }
    // file: where it is kept. shipped: the profile to begin with, or empty. Returns the profile to load with, or empty. One of another size (a changed model) is ignored.
    std::string begin(const std::filesystem::path& file, const std::string& shipped, bool save) {
        file_ = file; on_ = save; auto mine = read(file); const auto theirs = shipped.empty() ? std::vector<uint32_t>{} : read(shipped); if (!mine.empty() && !theirs.empty() && mine.size() != theirs.size()) mine.clear();
        if (!mine.empty()) { before_ = weighed(mine, 0, MOST); return file.string(); } before_ = weighed(theirs, SHIPPED, SHIPPED); return shipped;
    }
    void off() { on_ = false; } bool on() const { return on_; }
    // counts: the uses since this model was loaded. Returns whether something was written.
    bool add(const std::vector<uint32_t>& counts) {
        if (counts.empty() || counts == last_) return false; if (before_.size() != counts.size()) before_.assign(counts.size(), 0.0); std::vector<double> all(counts.size()); double top = 0; for (size_t i = 0; i < all.size(); i++) top = std::max(top, all[i] = before_[i] + counts[i]);
        const double f = top > 4e9 ? 4e9 / top : 1; std::vector<uint32_t> o(all.size()); for (size_t i = 0; i < o.size(); i++) o[i] = uint32_t(all[i] * f + 0.5);
        std::error_code ec; std::filesystem::create_directories(file_.parent_path(), ec); auto tmp = file_; tmp += ".new"; FILE* h = fopen(tmp.string().c_str(), "wb"); bool ok = h && fwrite(&MAGIC, 4, 1, h) == 1 && fwrite(o.data(), 4, o.size(), h) == o.size(); if (h) ok = fclose(h) == 0 && ok;
        if (ok) { std::filesystem::rename(tmp, file_, ec); ok = !ec; } if (!ok) throw std::runtime_error("could not write " + file_.string()); last_ = counts; return true;
    }
    // After a request, or at the end (last). save(path) makes the engine write its counts; it says no when the model has no experts or all of them fit in VRAM.
    template <class Save> void step(double now, bool last, Save&& save) {
        if (!on_ || (!last && now - saved_ < EVERY)) return; saved_ = now; std::error_code ec; std::filesystem::create_directories(file_.parent_path(), ec); auto tmp = file_; tmp += ".now"; if (!save(tmp.string())) { on_ = false; std::filesystem::remove(tmp, ec); return; }
        const auto c = read(tmp); std::filesystem::remove(tmp, ec); add(c);
    }
};
} // namespace b4a
