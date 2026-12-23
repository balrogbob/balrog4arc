// A small JSON reader, for the headers of model files.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace b4a {
struct Json {
    enum Kind : uint8_t { Null, Bool, Int, Real, Text, List, Object } kind = Null; int64_t i = 0; double f = 0; std::string s; std::vector<Json> a; std::vector<std::pair<std::string, Json>> o;
    const Json* get(const std::string& k) const { for (auto& [n, v] : o) if (n == k) return &v; return nullptr; }
    const Json& at(const std::string& k) const { auto* v = get(k); if (!v) throw std::runtime_error("the header lacks " + k); return *v; }
    double num() const { return kind == Int ? double(i) : f; }
    static Json parse(const char* p, const char* e) { Reader r{p, e}; Json v; r.value(v, 0); return v; }
private:
    struct Reader {
        const char *p, *e; [[noreturn]] void bad() const { throw std::runtime_error("damaged JSON header"); }
        void skip() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++; } char next() { skip(); if (p >= e) bad(); return *p; }
        void word(const char* w) { for (; *w; w++) if (p >= e || *p++ != *w) bad(); }
        uint32_t hex() { if (e - p < 4) bad(); uint32_t v = 0; for (int i = 0; i < 4; i++) { const char c = *p++; v = v << 4 | uint32_t(c >= '0' && c <= '9' ? c - '0' : (c | 32) >= 'a' && (c | 32) <= 'f' ? (c | 32) - 'a' + 10 : (bad(), 0)); } return v; }
        void text(std::string& s) { p++; for (;;) { if (p >= e) bad(); const char c = *p++; if (c == '"') return; if (c != '\\') { s += c; continue; } if (p >= e) bad(); switch (const char x = *p++) { case 'n': s += '\n'; break; case 't': s += '\t'; break; case 'r': s += '\r'; break; case 'b': s += '\b'; break; case 'f': s += '\f'; break;
            case 'u': { uint32_t v = hex(); if (v >> 10 == 0x36 && e - p >= 6 && p[0] == '\\' && p[1] == 'u') { p += 2; v = 0x10000 + ((v & 1023) << 10) + (hex() & 1023); } if (v < 0x80) s += char(v); else if (v < 0x800) { s += char(0xC0 | v >> 6); s += char(0x80 | (v & 63)); } else if (v < 0x10000) { s += char(0xE0 | v >> 12); s += char(0x80 | (v >> 6 & 63)); s += char(0x80 | (v & 63)); } else { s += char(0xF0 | v >> 18); s += char(0x80 | (v >> 12 & 63)); s += char(0x80 | (v >> 6 & 63)); s += char(0x80 | (v & 63)); } break; }
            default: s += x; } } }
        void value(Json& v, int deep) {
            if (deep > 100) bad(); const char c = next();
            if (c == '"') { v.kind = Text; text(v.s); } else if (c == 't') { word("true"); v.kind = Bool; v.i = 1; } else if (c == 'f') { word("false"); v.kind = Bool; } else if (c == 'n') word("null");
            else if (c == '[') { v.kind = List; p++; if (next() == ']') { p++; return; } for (;;) { value(v.a.emplace_back(), deep + 1); const char d = next(); p++; if (d == ']') return; if (d != ',') bad(); } }
            else if (c == '{') { v.kind = Object; p++; if (next() == '}') { p++; return; } for (;;) { if (next() != '"') bad(); auto& [k, x] = v.o.emplace_back(); text(k); if (next() != ':') bad(); p++; value(x, deep + 1); const char d = next(); p++; if (d == '}') return; if (d != ',') bad(); } }
            else { const char* q = p; bool real = false; while (p < e && ((*p >= '0' && *p <= '9') || *p == '-' || *p == '+' || *p == '.' || *p == 'e' || *p == 'E')) { real |= *p == '.' || *p == 'e' || *p == 'E'; p++; } if (p == q) bad(); const std::string t(q, p); if (real) { v.kind = Real; v.f = std::strtod(t.c_str(), nullptr); } else { v.kind = Int; v.i = t[0] == '-' ? std::strtoll(t.c_str(), nullptr, 10) : int64_t(std::strtoull(t.c_str(), nullptr, 10)); v.f = std::strtod(t.c_str(), nullptr); } }
        }
    };
};
} // namespace b4a
