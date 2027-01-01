// T5's tokens, as Anima's text adapter asks for them: of all ways to cut a word into pieces of the vocabulary, the one with the best sum of scores (a unigram model).
// It reads Hugging Face's tokenizer.json. The rules are SentencePiece's (Apache-2.0), with its table of characters that are written in another way first; the code is our own.
#pragma once
#include <filesystem>
#include <fstream>
#include <unordered_map>
#include "json.hpp"

namespace b4a::anima {
class T5Tokens {
public:
    explicit T5Tokens(const std::string& path) {
        std::ifstream f(std::filesystem::path(reinterpret_cast<const char8_t*>(path.c_str())), std::ios::binary); if (!f) throw std::runtime_error("cannot read " + path); const std::string s((std::istreambuf_iterator<char>(f)), {}); const Json j = Json::parse(s.data(), s.data() + s.size());
        const Json& m = j.at("model"); if (m.at("type").s != "Unigram") throw std::runtime_error(path + " is not T5's tokenizer"); double least = 0; int id = 0;
        for (auto& v : m.at("vocab").a) { const auto& w = v.a.at(0).s; const double p = v.a.at(1).num(); words_.emplace(w, std::pair<int, float>{id++, float(p)}); least = std::min(least, p); longest_ = std::max(longest_, w.size()); } unknown_ = float(least - 10);
        const Json& n = j.at("normalizer"); const Json* table = n.get("precompiled_charsmap"); if (auto* all = n.get("normalizers")) for (auto& x : all->a) if (auto* t = x.get("precompiled_charsmap")) table = t;
        if (table) { const std::string b = plain(table->s); uint32_t size = 0; if (b.size() >= 4) std::memcpy(&size, b.data(), 4); if (!size || size % 4 || size > b.size() - 4) throw std::runtime_error(path + " has a damaged table of characters"); tree_.resize(size / 4); std::memcpy(tree_.data(), b.data() + 4, size); other_ = b.substr(4 + size); }
    }
    // The text's tokens with </s> behind them.
    std::vector<int> encode(const std::string& text) const {
        std::string t; for (size_t i = 0; i < text.size();) { std::string to; const size_t n = look(text, i, to); if (n) { t += to; i += n; } else { const size_t c = length(text, i); t.append(text, i, c); i += c; } }
        std::vector<int> out; std::string word; const auto flush = [&] { if (!word.empty()) cut("\xE2\x96\x81" + word, out); word.clear(); };
        for (char c : t) if (c == ' ' || c == '\t' || c == '\n' || c == '\r') flush(); else word += c; flush(); out.push_back(1); return out;
    }
private:
    static size_t length(const std::string& s, size_t i) { const unsigned char c = s[i]; return std::min<size_t>(c < 0xC0 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4, s.size() - i); }
    static std::string plain(const std::string& s) { std::string o; uint32_t v = 0; int n = 0; for (char c : s) { const int d = c >= 'A' && c <= 'Z' ? c - 'A' : c >= 'a' && c <= 'z' ? c - 'a' + 26 : c >= '0' && c <= '9' ? c - '0' + 52 : c == '+' ? 62 : c == '/' ? 63 : -1; if (d < 0) continue; v = v << 6 | uint32_t(d); if (++n == 4) { o += char(v >> 16); o += char(v >> 8); o += char(v); v = 0; n = 0; } }
        if (n == 3) { o += char(v >> 10); o += char(v >> 2); } else if (n == 2) o += char(v >> 4); return o; }
    // The longest entry of the table (a double-array tree) that the text goes on with: how many bytes it replaces, and with what.
    size_t look(const std::string& s, size_t i, std::string& to) const {
        if (tree_.empty()) return 0; const auto jump = [](uint32_t u) { return u >> 10 << ((u & 512) >> 6); }; size_t best = 0, at = jump(tree_[0]);
        for (size_t k = i; k < s.size(); k++) { const unsigned char c = s[k]; at ^= c; if (at >= tree_.size()) break; const uint32_t u = tree_[at]; if ((u & 0x800000FFu) != c) break; at ^= jump(u); if (at >= tree_.size()) break; if (u >> 8 & 1) { const size_t v = tree_[at] & 0x7FFFFFFFu; if (v < other_.size()) { best = k + 1 - i; to = other_.c_str() + v; } } }
        return best; }
    void cut(const std::string& w, std::vector<int>& out) const {
        struct Way { float score = -1e30f; size_t from = 0; int id = -1; }; std::vector<Way> best(w.size() + 1); best[0].score = 0;
        for (size_t i = 0; i < w.size(); i += length(w, i)) { if (best[i].score <= -1e30f) continue; bool one = false; const size_t c = length(w, i);
            for (size_t n = c; n <= longest_ && i + n <= w.size(); n += i + n < w.size() ? length(w, i + n) : 1) { const auto it = words_.find(w.substr(i, n)); if (it == words_.end()) continue; one |= n == c; const float s = best[i].score + it->second.second; if (s > best[i + n].score) best[i + n] = {s, i, it->second.first}; }
            if (!one && best[i].score + unknown_ > best[i + c].score) best[i + c] = {best[i].score + unknown_, i, 2}; }
        std::vector<int> back; for (size_t i = w.size(); i; i = best[i].from) if (!(best[i].id == 2 && !back.empty() && back.back() == 2)) back.push_back(best[i].id); out.insert(out.end(), back.rbegin(), back.rend());
    }
    std::unordered_map<std::string, std::pair<int, float>> words_; std::vector<uint32_t> tree_; std::string other_; size_t longest_ = 0; float unknown_ = 0;
};
} // namespace b4a::anima
