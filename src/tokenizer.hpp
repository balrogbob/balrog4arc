// Byte-level BPE with the splitting rules of "qwen35" ("qwen4" is the same), GPT-4o ("inkling2", "llama4"), Mistral ("tekken-num3", "pixtral"), Hy4 or Ling, from the vocabulary inside the GGUF.
#pragma once
#include "gguf.hpp"
#include "unicode_ranges.hpp"
#include <algorithm>

namespace b4a {
class Tokenizer {
    std::vector<std::string> text_; std::vector<int64_t> type_; std::unordered_map<std::string, int> id_; std::unordered_map<std::string, int> rank_; std::vector<std::pair<std::string, int>> special_;
    std::string byte_[256]; std::unordered_map<uint32_t, uint8_t> unbyte_;

    template <size_t N> static bool in(const uint32_t (&r)[N][2], uint32_t c) { size_t a = 0, b = N; while (a < b) { size_t m = (a + b) / 2; if (c > r[m][1]) a = m + 1; else if (c < r[m][0]) b = m; else return true; } return false; }
    static bool L(uint32_t c) { return in(kLetter, c); } static bool M(uint32_t c) { return in(kMark, c); } static bool N(uint32_t c) { return in(kNumber, c); }
    static bool S(uint32_t c) { return (c >= 9 && c <= 13) || c == 32 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000; }
    static std::string utf8(uint32_t c) { std::string s; if (c < 0x80) s += char(c); else if (c < 0x800) { s += char(0xC0 | c >> 6); s += char(0x80 | (c & 63)); } else if (c < 0x10000) { s += char(0xE0 | c >> 12); s += char(0x80 | (c >> 6 & 63)); s += char(0x80 | (c & 63)); } else { s += char(0xF0 | c >> 18); s += char(0x80 | (c >> 12 & 63)); s += char(0x80 | (c >> 6 & 63)); s += char(0x80 | (c & 63)); } return s; }
    // Codepoints with their byte offsets. A stray byte becomes U+FFFD but keeps its own offset, so no input is lost.
    static void decode(const std::string& s, std::vector<uint32_t>& c, std::vector<size_t>& at) {
        for (size_t i = 0; i < s.size();) { uint8_t b = uint8_t(s[i]); int n = b < 0x80 ? 1 : b >> 5 == 6 ? 2 : b >> 4 == 14 ? 3 : b >> 3 == 30 ? 4 : 0; uint32_t v = n == 1 ? b : n ? b & (0xFF >> (n + 1)) : 0; bool ok = n && i + n <= s.size(); for (int k = 1; ok && k < n; k++) { ok = (uint8_t(s[i + k]) & 0xC0) == 0x80; v = v << 6 | (uint8_t(s[i + k]) & 63); } at.push_back(i); c.push_back(ok ? v : 0xFFFD); i += ok ? n : 1; }
        at.push_back(s.size()); }
    // GPT-4o: a word also ends where a capital follows a small letter, and takes its 's or 'll with it. Digits come in threes.
    static std::vector<std::string> split4o(const std::string& s) {
        std::vector<uint32_t> c; std::vector<size_t> at; decode(s, c, at); const size_t n = c.size(); std::vector<std::string> out; auto word = [&](size_t i) { return i < n && (L(c[i]) || M(c[i])); }; auto up = [&](size_t i) { return c[i] >= 'A' && c[i] <= 'Z'; }; auto small = [&](size_t i) { return c[i] >= 'a' && c[i] <= 'z'; };
        auto sym = [&](size_t k) { return k < n && !S(c[k]) && !L(c[k]) && !N(c[k]); }; auto low = [&](size_t i) { return i < n && c[i] < 128 ? c[i] | 32 : 0u; };
        for (size_t i = 0; i < n;) { size_t e = i; const bool nl = c[i] == 13 || c[i] == 10; const size_t a = !nl && !L(c[i]) && !N(c[i]) && word(i + 1) ? i + 1 : i;
            if (word(a)) { size_t k = a; while (word(k) && !small(k)) k++; if (!word(k)) { size_t p = k; while (p > a && up(p - 1)) p--; if (p > a) k = p - 1; } while (word(k) && !up(k)) k++; e = k;
                if (e + 1 < n && c[e] == '\'') { const uint32_t x = low(e + 1), y = low(e + 2); if (x == 's' || x == 't' || x == 'm' || x == 'd') e += 2; else if ((x == 'r' && y == 'e') || (x == 'v' && y == 'e') || (x == 'l' && y == 'l')) e += 3; } }
            else if (N(c[i])) { while (e < n && e < i + 3 && N(c[e])) e++; }
            else if (sym(i) || (c[i] == ' ' && sym(i + 1))) { e = i + 1; while (sym(e)) e++; while (e < n && (c[e] == 13 || c[e] == 10 || c[e] == '/')) e++; }
            else { size_t k = i, last = 0; while (k < n && S(c[k])) { if (c[k] == 13 || c[k] == 10) last = k + 1; k++; } e = last ? last : k == n || k - i == 1 ? k : k - 1; }
            if (e == i) e = i + 1; out.push_back(s.substr(at[i], at[e] - at[i])); i = e; }
        return out; }
    template <size_t N> static bool in3(const uint32_t (&r)[N][3], uint32_t c) { size_t a = 0, b = N; while (a < b) { size_t m = (a + b) / 2; if (c > r[m][1]) a = m + 1; else if (c < r[m][0]) b = m; else return (c - r[m][0]) % r[m][2] == 0; } return false; }
    // Tekken: words end where a capital follows a small letter, in every alphabet. Digits come in threes, counted from the right: 1|234|567. In the older rules ("pixtral") each stands alone.
    static std::vector<std::string> split_tekken(const std::string& s, bool threes = true) {
        std::vector<uint32_t> c; std::vector<size_t> at; decode(s, c, at); const size_t n = c.size(); std::vector<std::string> out; std::vector<uint8_t> big(n), small(n);  // letters without case and marks are both
        for (size_t i = 0; i < n; i++) { const bool letter = L(c[i]), mark = M(c[i]), u = letter && in3(kUpper, c[i]), l = letter && in3(kLower, c[i]); big[i] = (letter || mark) && !l; small[i] = (letter || mark) && !u; }
        auto one = [&](size_t a) { size_t k = a; while (k < n && big[k]) k++; if (k >= n || !small[k]) { while (k > a && !small[k - 1]) k--; if (k == a) return a; k--; } while (k < n && small[k]) k++; return k; };
        auto two = [&](size_t a) { size_t k = a; while (k < n && big[k]) k++; if (k == a) return a; while (k < n && small[k]) k++; return k; }; auto sym = [&](size_t k) { return k < n && !S(c[k]) && !L(c[k]) && !N(c[k]); };
        for (size_t i = 0; i < n;) { size_t e = i; const bool lead = c[i] != 13 && c[i] != 10 && !L(c[i]) && !N(c[i]);  // one sign or space may go with the word after it
            if (lead && (e = one(i + 1)) == i + 1) e = i; if (e == i) e = one(i); if (e == i && lead && (e = two(i + 1)) == i + 1) e = i; if (e == i) e = two(i);
            if (e == i && N(c[i])) { size_t k = i; while (k < n && N(c[k])) k++; e = !threes ? i + 1 : i + ((k - i) % 3 ? (k - i) % 3 : 3); }
            if (e == i && (sym(i) || (c[i] == ' ' && sym(i + 1)))) { e = i + 1; while (sym(e)) e++; while (e < n && (c[e] == 13 || c[e] == 10 || c[e] == '/')) e++; }
            if (e == i) { size_t k = i, last = 0; while (k < n && S(c[k])) { if (c[k] == 13 || c[k] == 10) last = k + 1; k++; } e = last ? last : k == n || k - i == 1 ? k : k - 1; }
            if (e == i) e = i + 1; out.push_back(s.substr(at[i], at[e] - at[i])); i = e; }
        return out; }
    // Hy4: digits in threes, runs of Chinese and Japanese, and in what lies between them words, signs with the Latin word after them, and white space.
    static bool sign(uint32_t c) { return in(kSign, c); }
    static std::vector<std::string> split_hy4(const std::string& s) {
        std::vector<uint32_t> c; std::vector<size_t> at; decode(s, c, at); const size_t n = c.size(); std::vector<std::string> out; auto put = [&](size_t a, size_t b) { if (b > a) out.push_back(s.substr(at[a], at[b] - at[a])); }; auto az = [&](size_t i, size_t e) { return i < e && (c[i] | 32) >= 'a' && (c[i] | 32) <= 'z'; }; auto nl = [&](size_t i) { return c[i] == 13 || c[i] == 10; };
        auto part = [&](size_t i, size_t e) { size_t gap = i; while (i < e) { size_t k = i;
                if (c[i] < 128 && sign(c[i]) && az(i + 1, e)) { k = i + 1; while (az(k, e)) k++; }
                if (k == i) { size_t a = !nl(i) && !L(c[i]) && !sign(c[i]) && i + 1 < e && (L(c[i + 1]) || M(c[i + 1])) ? i + 1 : i; while (a < e && (L(c[a]) || M(c[a]))) a++; k = a; }
                if (k == i) { size_t a = c[i] == ' ' && i + 1 < e && sign(c[i + 1]) ? i + 1 : i; if (sign(c[a])) { while (a < e && sign(c[a])) a++; while (a < e && nl(a)) a++; k = a; } }
                if (k == i && S(c[i])) { size_t a = i, last = 0; while (a < e && S(c[a])) { if (nl(a)) last = a + 1; a++; } k = last ? last : a == e || a - i == 1 ? a : a - 1; }
                if (k == i) { i++; continue; } put(gap, i); put(i, k); gap = i = k; } put(gap, e); };  // what no rule takes stays together
        auto cjk = [&](uint32_t x) { return (x >= 0x4E00 && x <= 0x9FA5) || (x >= 0x3040 && x <= 0x30FF); };
        for (size_t i = 0; i < n;) { size_t k = i; if (N(c[i])) { while (k < n && k < i + 3 && N(c[k])) k++; put(i, k); } else { const bool j = cjk(c[i]); while (k < n && !N(c[k]) && cjk(c[k]) == j) k++; part(i, k); } i = k; }
        return out; }
    // Ling: as Qwen, but marks count as signs, and digits stand alone. LFM3: digits in threes.
    static std::vector<std::string> split_ling(const std::string& s, size_t digits = 1) {
        std::vector<uint32_t> c; std::vector<size_t> at; decode(s, c, at); const size_t n = c.size(); std::vector<std::string> out; auto low = [&](size_t i) { return i < n && c[i] < 128 ? c[i] | 32 : 0u; }; auto sym = [&](size_t k) { return k < n && !S(c[k]) && !L(c[k]) && !N(c[k]); };
        for (size_t i = 0; i < n;) { size_t e = i;
            if (c[i] == '\'') { const uint32_t a = low(i + 1), b = low(i + 2); if (a == 's' || a == 'd' || a == 'm' || a == 't') e = i + 2; else if ((a == 'l' && b == 'l') || (a == 'v' && b == 'e') || (a == 'r' && b == 'e')) e = i + 3; }
            if (e == i) { size_t k = c[i] != 13 && c[i] != 10 && !L(c[i]) && !N(c[i]) ? i + 1 : i; if (k < n && L(c[k])) { while (k < n && L(c[k])) k++; e = k; } }
            if (e == i && N(c[i])) { e = i + 1; while (e < n && e < i + digits && N(c[e])) e++; }
            if (e == i) { size_t k = c[i] == ' ' && sym(i + 1) ? i + 1 : i; if (sym(k)) { while (sym(k)) k++; while (k < n && (c[k] == 13 || c[k] == 10)) k++; e = k; } }
            if (e == i) { size_t k = i, last = 0; while (k < n && S(c[k])) { if (c[k] == 13 || c[k] == 10) last = k + 1; k++; } e = last ? last : k == n || k - i == 1 ? k : k - 1; }
            if (e == i) e = i + 1; out.push_back(s.substr(at[i], at[e] - at[i])); i = e; }
        return out; }
    // Letters with marks as single characters where Unicode has them (NFC). Windows does it; bytes that are not valid text stay as they are.
    static std::string composed(const std::string& s) {
#ifdef _WIN32
        bool plain = true; for (unsigned char b : s) plain &= b < 0xCC; if (plain) return s;
        using Fn = int(WINAPI*)(int, const wchar_t*, int, wchar_t*, int); static const auto fn = [] { HMODULE m = GetModuleHandleA("kernel32.dll"); auto* f = m ? GetProcAddress(m, "NormalizeString") : nullptr; if (!f) { m = LoadLibraryExA("normaliz.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32); f = m ? GetProcAddress(m, "NormalizeString") : nullptr; } return reinterpret_cast<Fn>(reinterpret_cast<void*>(f)); }(); if (!fn || s.size() > 1u << 28) return s;
        const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), int(s.size()), nullptr, 0); if (n <= 0) return s; std::wstring w(size_t(n), 0); MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), w.data(), n); std::wstring o(size_t(n) * 3 + 16, 0); const int m = fn(1, w.data(), n, o.data(), int(o.size())); if (m <= 0) return s;
        const int b = WideCharToMultiByte(CP_UTF8, 0, o.data(), m, nullptr, 0, nullptr, nullptr); std::string r(size_t(b), 0); WideCharToMultiByte(CP_UTF8, 0, o.data(), m, r.data(), b, nullptr, nullptr); return r;
#else
        return s;
#endif
    }
    bool hy4_ = false, ling_ = false, qwen2_ = false, lfm_ = false;  // Qwen2 splits text as Ling does
    bool gpt4o_ = false, tekken_ = false, pixtral_ = false, whole_ = false;  // also: a piece that is a token as a whole is never taken apart
    static std::vector<std::string> split(const std::string& s) {
        std::vector<uint32_t> c; std::vector<size_t> at; decode(s, c, at); const size_t n = c.size(); std::vector<std::string> out; auto low = [&](size_t i) { return i < n ? (c[i] | 32) : 0u; };
        for (size_t i = 0; i < n;) { size_t e = i; const bool nl = c[i] == 13 || c[i] == 10;
            if (c[i] == '\'' && i + 1 < n && c[i + 1] < 128) { uint32_t a = low(i + 1), b = i + 2 < n && c[i + 2] < 128 ? low(i + 2) : 0; if (a == 's' || a == 't' || a == 'm' || a == 'd') e = i + 2; else if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) e = i + 3; }
            if (e == i) { size_t k = !nl && !L(c[i]) && !N(c[i]) && i + 1 < n && (L(c[i + 1]) || M(c[i + 1])) ? i + 1 : i; if (L(c[k]) || M(c[k])) { while (k < n && (L(c[k]) || M(c[k]))) k++; e = k; } }
            if (e == i && N(c[i])) e = i + 1;
            auto sym = [&](size_t k) { return k < n && !S(c[k]) && !L(c[k]) && !M(c[k]) && !N(c[k]); };
            if (e == i) { size_t k = c[i] == ' ' && sym(i + 1) ? i + 1 : i; if (sym(k)) { while (sym(k)) k++; while (k < n && (c[k] == 13 || c[k] == 10)) k++; e = k; } }
            if (e == i) { size_t k = i, last = 0; while (k < n && S(c[k])) { if (c[k] == 13 || c[k] == 10) last = k + 1; k++; } e = last ? last : k == n || k - i == 1 ? k : k - 1; }
            if (e == i) e = i + 1;
            out.push_back(s.substr(at[i], at[e] - at[i])); i = e; }
        return out; }
    mutable std::unordered_map<std::string, std::vector<int>> seen_;  // pieces already split: most text repeats the same words
    void bpe(const std::string& piece, std::vector<int>& out) const {
        if (auto it = seen_.find(piece); it != seen_.end()) { out.insert(out.end(), it->second.begin(), it->second.end()); return; }
        const size_t from = out.size(); bpe_(piece, out); if (piece.size() <= 64) { if (seen_.size() > 200000) seen_.clear(); seen_.emplace(piece, std::vector<int>(out.begin() + from, out.end())); } }
    void bpe_(const std::string& piece, std::vector<int>& out) const {
        std::vector<std::string> w; for (unsigned char b : piece) w.push_back(byte_[b]); if (whole_) { std::string whole; for (auto& x : w) whole += x; if (auto it = id_.find(whole); it != id_.end()) { out.push_back(it->second); return; } }
        while (w.size() > 1) { int best = INT32_MAX; size_t bi = 0; for (size_t i = 0; i + 1 < w.size(); i++) { auto it = rank_.find(w[i] + " " + w[i + 1]); if (it != rank_.end() && it->second < best) { best = it->second; bi = i; } } if (best == INT32_MAX) break; w[bi] += w[bi + 1]; w.erase(w.begin() + bi + 1); }
        for (auto& x : w) { auto it = id_.find(x); if (it == id_.end()) throw std::runtime_error("text has a byte sequence the vocabulary lacks"); out.push_back(it->second); } }

public:
    int eos = -1; std::string chat_template;
    template <class Source> explicit Tokenizer(const Source& g) {
        if (!g.str_arrays.count("tokenizer.ggml.tokens") && !g.made.empty()) throw std::runtime_error("this model file has no tokenizer: set B4A_TOKENIZER to a GGUF of the same model, or to its tokenizer.json"); auto it = g.strs.find("tokenizer.ggml.pre"); if (it == g.strs.end() || (it->second != "qwen2" && it->second != "qwen35" && it->second != "qwen4" && it->second != "inkling2" && it->second != "llama4" && it->second != "tekken-num3" && it->second != "hy_v4_flash" && it->second != "joyai-llm" && it->second != "pixtral" && it->second != "lfm2" && it->second.rfind("bailing", 0) != 0)) throw std::runtime_error("unsupported tokenizer"); hy4_ = it->second == "hy_v4_flash" || it->second == "joyai-llm" /* DeepSeek: the same rules */; qwen2_ = it->second == "qwen2"; ling_ = it->second.rfind("bailing", 0) == 0; lfm_ = it->second == "lfm2"; gpt4o_ = it->second == "inkling2" || it->second == "llama4"; tekken_ = it->second == "tekken-num3"; pixtral_ = it->second == "pixtral"; whole_ = it->second != "qwen35" && !qwen2_ && !hy4_ && !ling_;
        text_ = g.str_arrays.at("tokenizer.ggml.tokens"); type_ = g.int_arrays.at("tokenizer.ggml.token_type"); auto& mr = g.str_arrays.at("tokenizer.ggml.merges"); for (size_t i = 0; i < mr.size(); i++) rank_.emplace(mr[i], int(i));
        for (size_t i = 0; i < text_.size(); i++) { id_.emplace(text_[i], int(i)); if (type_[i] == 3 || type_[i] == 4) special_.push_back({text_[i], int(i)}); } std::sort(special_.begin(), special_.end(), [](auto& a, auto& b) { return a.first.size() > b.first.size(); });
        int extra = 0; for (int b = 0; b < 256; b++) { uint32_t c = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174 ? uint32_t(b) : 256u + extra++; byte_[b] = utf8(c); unbyte_[c] = uint8_t(b); }
        if (auto e = g.ints.find("tokenizer.ggml.eos_token_id"); e != g.ints.end()) eos = int(e->second); if (auto t = g.strs.find("tokenizer.chat_template"); t != g.strs.end()) chat_template = t->second;
    }
    // Special tokens written in the text are recognised, unless kPlain stands after their first character: then they are ordinary text.
    static constexpr const char* kPlain = "\xEF\xA3\xBF";  // U+F8FF, which is removed
    std::vector<int> encode(const std::string& s) const {
        std::vector<int> out; size_t from = 0; bool first[256] = {}; for (auto& sp : special_) if (!sp.first.empty()) first[uint8_t(sp.first[0])] = true;
        auto text = [&](size_t a, size_t b) { std::string p = s.substr(a, b - a); for (size_t i; (i = p.find(kPlain)) != std::string::npos;) p.erase(i, 3); if (ling_ || qwen2_) p = composed(p); for (auto& x : hy4_ ? split_hy4(p) : ling_ || qwen2_ ? split_ling(p) : lfm_ ? split_ling(p, 3) : tekken_ || pixtral_ ? split_tekken(p, tekken_) : gpt4o_ ? split4o(p) : split(p)) bpe(x, out); };
        for (size_t i = 0; i < s.size();) { const std::pair<std::string, int>* hit = nullptr; if (first[uint8_t(s[i])]) for (auto& sp : special_) if (!sp.first.empty() && s.compare(i, sp.first.size(), sp.first) == 0) { hit = &sp; break; }  // longest first
            if (!hit) { i++; continue; } if (i > from) text(from, i); out.push_back(hit->second); from = i += hit->first.size(); }
        if (from < s.size()) text(from, s.size()); return out; }
    int find(const std::string& name) const { auto it = id_.find(name); return it == id_.end() ? -1 : it->second; }
    std::string decode(int id) const {
        if (id < 0 || id >= int(text_.size())) return ""; if (type_[id] == 3 && (text_[id].rfind("<|", 0) == 0 || text_[id].rfind("<\xEF\xBD\x9C", 0) == 0)) return ""; if (type_[id] == 3 || type_[id] == 4) return text_[id];  /* Qwen4 counts <think> and <tool_call> as control tokens */ std::vector<uint32_t> c; std::vector<size_t> at; decode(text_[id], c, at); std::string s; for (uint32_t x : c) { auto it = unbyte_.find(x); if (it != unbyte_.end()) s += char(it->second); } return s; }
    // For the server: with Inkling, Mistral and Muse-Glimmer, control tokens tell thinking, text and tool calls apart. They come out as their names after a U+F8FF, which plain text never has.
    std::string decode_marked(int id) const { return id >= 0 && id < int(text_.size()) && type_[id] == 3 && (tekken_ || find("<|content_invoke_tool_json|>") >= 0 || find("<|eom|>") >= 0) ? "\xEF\xA3\xBF" + text_[id] : decode(id); }
    std::string written(int id) const { return id >= 0 && id < int(text_.size()) && type_[id] == 3 ? text_[id] : decode(id); }  // control tokens by name
    bool same_as(const Tokenizer& o) const { return text_ == o.text_ && type_ == o.type_ && rank_ == o.rank_; }
    bool is_end(int id) const { if (id == eos) return true; if (id < 0 || id >= int(text_.size())) return false; auto& t = text_[id]; return t == "<|im_end|>" || t == "<|EOT|>" || t == "<\xEF\xBD\x9CUser\xEF\xBD\x9C>" || t == "<\xEF\xBD\x9C""Assistant\xEF\xBD\x9C>" || t == "<\xEF\xBD\x9C""begin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>" /* DeepSeek, when it runs on into the next turn */ || t == "<|endoftext|>" || t == "<|eot|>" || t == "<|end_of_text|>" || (hy4_ && t == "<\xEF\xBD\x9Chy_end:opensource\xEF\xBD\x9C>") || (ling_ && t == "<|role_end|>"); }
};
} // namespace b4a
