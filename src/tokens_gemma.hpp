// Gemma 4's tokenizer from the copy inside LTX-2.5's text encoder file.
#pragma once
#include <climits>
#include <unordered_map>
#include "json.hpp"
#include "safetensors.hpp"

namespace b4a::video {
// Pieces of words from the rules inside the weights' file: single characters are joined in the order in which the rules stand. A character without a piece becomes its bytes.
class GemmaTokens {
public:
    explicit GemmaTokens(const SafeTensors& f) {
        const auto raw = f.bytes("tokenizer_json"); const char* p = reinterpret_cast<const char*>(raw.data()); const Json j = Json::parse(p, p + raw.size()); const Json& m = j.at("model"); if (m.at("type").s != "BPE") throw std::runtime_error("Gemma's tokenizer is of an unknown kind");
        for (auto& [s, id] : m.at("vocab").o) id_.emplace(s, int(id.i)); const auto& rules = m.at("merges").a; join_.reserve(rules.size()); int rank = 0;
        for (auto& r : rules) { std::string a, b; if (!r.a.empty()) { a = r.a.at(0).s; b = r.a.at(1).s; } else { const size_t c = r.s.find(' '); a = r.s.substr(0, c); b = r.s.substr(c + 1); } auto x = id_.find(a), y = id_.find(b), z = id_.find(a + b); if (x == id_.end() || y == id_.end() || z == id_.end()) throw std::runtime_error("Gemma's tokenizer joins unknown pieces"); join_.emplace(key(x->second, y->second), std::pair{rank++, z->second}); }
        for (int i = 0; i < 256; i++) { char n[8]; std::snprintf(n, sizeof n, "<0x%02X>", i); auto x = id_.find(n); byte_[i] = x == id_.end() ? 3 : x->second; }
    }
    std::vector<int> split(const std::string& text) const {
        std::vector<int> t; for (size_t i = 0; i < text.size();) { const uint8_t c = uint8_t(text[i]); size_t n = c < 0x80 ? 1 : c >> 5 == 6 ? 2 : c >> 4 == 14 ? 3 : c >> 3 == 30 ? 4 : 1; n = std::min(n, text.size() - i); const std::string s = c == ' ' ? "\xE2\x96\x81" : text.substr(i, n); auto x = id_.find(s); if (x != id_.end()) t.push_back(x->second); else for (size_t k = 0; k < n; k++) t.push_back(byte_[uint8_t(text[i + k])]); i += n; }
        constexpr std::pair<int, int> none{INT32_MAX, 0}; auto at = [&](size_t i) { if (i + 1 >= t.size()) return none; auto x = join_.find(key(t[i], t[i + 1])); return x == join_.end() ? none : x->second; }; std::vector<std::pair<int, int>> next(t.size()); for (size_t i = 0; i < t.size(); i++) next[i] = at(i);
        while (t.size() > 1) { size_t b = 0; for (size_t i = 1; i < t.size(); i++) if (next[i].first < next[b].first) b = i; if (next[b].first == INT32_MAX) break; t[b] = next[b].second; t.erase(t.begin() + ptrdiff_t(b) + 1); next.erase(next.begin() + ptrdiff_t(b) + 1); next[b] = at(b); if (b) next[b - 1] = at(b - 1); }
        return t;
    }
private:
    static uint64_t key(int a, int b) { return uint64_t(uint32_t(a)) << 32 | uint32_t(b); }
    std::unordered_map<std::string, int> id_; std::unordered_map<uint64_t, std::pair<int, int>> join_; int byte_[256];
};
} // namespace b4a::video
