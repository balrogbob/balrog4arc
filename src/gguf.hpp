// Minimal GGUF v2/v3 reader. It also opens Strata's .strata files (parse_strata). Positional reads are thread-safe. Every tensor is bounds-checked against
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
#include "json.hpp"
#include "zstd.hpp"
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
        // Strata's S_K formats: 256 weights with an fp16 scale, 4 finer ones of 8 bits, and weights that are odd halves (S8_K: whole numbers). The numbers are ours.
        case 1003: return {256, 102, "S3_K"}; case 1004: return {256, 134, "S4_K"}; case 1005: return {256, 166, "S5_K"}; case 1006: return {256, 198, "S6_K"}; case 1008: return {256, 262, "S8_K"};
        default: return {0, 0, "unsupported"};
    }
}

struct Tensor { uint32_t type = 0; std::vector<uint64_t> dims; uint64_t offset = 0, bytes = 0; };
// An expert in a .strata file: its vector of scales, then gate and up in one matrix of format 1000 + gu, and from `down` on the last matrix, 1000 + dn.
struct StrataExpert { uint16_t id = 0, flags = 0; uint8_t gu = 0, dn = 0; uint64_t offset = 0; uint32_t bytes = 0, down = 0; };

// A tensor that is put together from others of the file (strata_qwen4.hpp). order: which of their rows come first. op: what happens to the values.
class Gguf; void present_qwen4(Gguf& f, const Json& conf);
struct Made { struct Piece { std::string from; uint64_t first = 0, rows = 0; int order = 0; }; std::vector<Piece> parts; int op = 0; uint64_t width = 0; };

class Gguf {
public:
    std::string path; uint64_t file_size = 0;
    std::unordered_map<std::string, int64_t> ints; std::unordered_map<std::string, std::string> strs; std::unordered_map<std::string, float> floats;
    std::unordered_map<std::string, std::vector<std::string>> str_arrays; std::unordered_map<std::string, std::vector<int64_t>> int_arrays;  // tokenizer and Hadamard data only
    std::map<std::string, Tensor> tensors;
    // Only .strata files: [layer of experts * 512 + rank], the most used first, and what else their header says.
    std::vector<StrataExpert> strata_experts; uint64_t strata_bodies = 0; Json strata; std::map<std::string, Tensor> own; std::map<std::string, Made> made; uint64_t e8p_at = 0;  // where the table of S2_E is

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
    std::string sign_; void sign() { sign_ = signature(); }  // the names it was made from may be replaced later
    std::string signature() const {
        if (!sign_.empty()) return sign_;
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
    // Strata's container (its docs and strata_reader.hpp, MIT): magic, six sections, and a header in JSON packed with Zstandard. What the tokenizer and the engines
    // ask for goes where a GGUF would have it; tensors keep their names, with the shape turned around as in a GGUF.
    // A tokenizer for a file that has none: from a GGUF of the same model, or a tokenizer.json with the chat_template.jinja beside it. B4A_TOKENIZER names it;
    // otherwise a tokenizer.json in the model's folder will do.
    void borrow_tokenizer() {
        const char* e = std::getenv("B4A_TOKENIZER"); std::string from = e ? e : ""; const size_t cut = path.find_last_of("/\\"); if (from.empty()) { from = (cut == std::string::npos ? "" : path.substr(0, cut + 1)) + "tokenizer.json"; if (FILE* f = fopen(from.c_str(), "rb")) fclose(f); else return; }
        auto text = [](const std::string& p, std::string& out) { FILE* f = fopen(p.c_str(), "rb"); if (!f) return false; char b[65536]; for (size_t n; (n = fread(b, 1, sizeof b, f)) > 0;) out.append(b, n); fclose(f); return true; };
        if (from.ends_with(".json")) { Json j, c; j.kind = c.kind = Json::Text; if (!text(from, j.s)) fail("cannot read the tokenizer " + from); const size_t d = from.find_last_of("/\\"); strata.o.emplace_back("tokenizer_json", std::move(j)); if (text((d == std::string::npos ? "" : from.substr(0, d + 1)) + "chat_template.jinja", c.s)) strata.o.emplace_back("chat_template", std::move(c)); return; }
        const Gguf g(from); auto take = [](auto& to, auto& have) { for (auto& [k, v] : have) if (k.rfind("tokenizer.", 0) == 0 || k.rfind("general.sampling", 0) == 0) to[k] = v; }; take(strs, g.strs); take(ints, g.ints); take(floats, g.floats); take(str_arrays, g.str_arrays); take(int_arrays, g.int_arrays); }
    void parse_strata() {
        std::vector<uint8_t> h(4096); if (file_size < h.size()) fail("header is truncated"); read(0, h.data(), h.size()); struct Section { uint64_t offset, bytes; uint8_t sha[32]; uint32_t id, flags; uint64_t rest; } s[6]; static_assert(sizeof(Section) == 64);
        bool found = false; for (int at : {0x10, 0x20}) { std::memcpy(s, h.data() + at, sizeof s); bool ok = true; for (int i = 0; i < 6; i++) ok &= s[i].id == uint32_t(i) && s[i].offset <= file_size && s[i].bytes <= file_size - s[i].offset; if (ok) { found = true; break; } } if (!found || std::memcmp(h.data(), "STRATA\0\1", 8)) fail("not a .strata file this program can read, or an unfinished download");
        strata_bodies = s[4].offset; if (s[0].bytes > 1u << 28) fail("implausible header"); std::vector<uint8_t> z(s[0].bytes); read(s[0].offset, z.data(), z.size()); if (z.size() > 4 && z[0] == 0x28 && z[1] == 0xB5) z = zstd::unpack(z.data(), z.size()); strata = Json::parse(reinterpret_cast<char*>(z.data()), reinterpret_cast<char*>(z.data() + z.size())); z.clear();
        const Json* conf = strata.get("config"); if (conf && conf->get("text_config")) conf = conf->get("text_config"); const std::string arch = conf && conf->get("model_type") ? conf->at("model_type").s : ""; strs["general.architecture"] = arch; auto num = [&](const char* to, const char* k) { if (const Json* v = conf ? conf->get(k) : nullptr; v && v->kind == Json::Int) ints[arch + "." + to] = v->i; };
        num("context_length", "max_position_embeddings"); num("block_count", "num_hidden_layers"); num("embedding_length", "hidden_size"); num("vocab_size", "vocab_size"); num("expert_used_count", "num_experts_per_tok"); num("expert_count", conf && conf->get("n_routed_experts") ? "n_routed_experts" : "num_experts");
        auto type_of = [&](const std::string& f) -> uint32_t { static const std::pair<const char*, uint32_t> k[] = {{"F32", 0}, {"F16", 1}, {"BF16", 30}, {"I8", 24}, {"U16", 25}, {"S3_K", 1003}, {"S4_K", 1004}, {"S5_K", 1005}, {"S6_K", 1006}, {"S8_K", 1008}, {"Q8_ROW", 1009}}; for (auto& [n, t] : k) if (f == n) return t; return 9999; };
        const Json* list = strata.get("trunk_tensors"); if (!list) list = strata.get("tensors"); if (list) for (auto& x : list->a) { Tensor t; const std::string n = x.at("name").s; if (n == "sq.e8p_tables") { e8p_at = s[1].offset + uint64_t(x.at("offset").i); if (x.at("bytes").i != 2048 || e8p_at + 2048 > file_size) fail("damaged table"); } t.type = type_of(x.get("format") ? x.at("format").s : x.at("dtype").s); if (t.type == 9999) continue; const auto& d = x.at("shape").a; uint64_t ne = 1; for (size_t i = d.size(); i--;) { t.dims.push_back(uint64_t(d[i].i)); ne *= t.dims.back(); } t.offset = s[1].offset + uint64_t(x.at("offset").i); t.bytes = uint64_t(x.at("bytes").i);
            const auto b = block_info(t.type); const uint64_t want = t.type == 1009 ? t.dims.at(1) * (t.dims[0] + 4) : t.type == 24 ? ne : t.type == 25 ? ne * 2 : t.dims[0] % b.weights ? 0 : ne / b.weights * b.bytes; if (t.bytes != want || !complete(t)) fail("tensor " + n + " has an unexpected size"); tensors[n] = std::move(t); }
        const Json *nl = strata.get("n_moe_layers"), *ne = strata.get("n_experts_per_layer"); if (arch == "qwen4_moe_text" && !nl && !ne && strata.get("trunk_tensors")) { nl = conf->get("num_hidden_layers"); ne = conf->get("num_experts"); } if (nl && ne && nl->i > 0 && ne->i > 0) {
            const uint64_t n = uint64_t(nl->i) * uint64_t(ne->i); if (n > 1 << 20 || n * 32 > s[3].bytes) fail("implausible list of experts"); std::vector<uint8_t> d(n * 32); read(s[3].offset, d.data(), d.size());
            for (uint64_t i = 0; i < n; i++) { const uint8_t* p = &d[i * 32]; StrataExpert e; std::memcpy(&e.id, p, 2); e.gu = p[2]; e.dn = p[3]; std::memcpy(&e.flags, p + 6, 2); std::memcpy(&e.offset, p + 8, 8); std::memcpy(&e.bytes, p + 16, 4); std::memcpy(&e.down, p + 20, 4); if (e.id >= ne->i || e.down >= e.bytes || e.offset > s[4].bytes || e.bytes > s[4].bytes - e.offset) fail("damaged list of experts"); strata_experts.push_back(e); } }
        if (arch == "qwen4_moe_text") { const Json c = *conf; present_qwen4(*this, c); borrow_tokenizer(); }
        if (const Json* t = strata.get("chat_template"); t && t->kind == Json::Text) strs["tokenizer.chat_template"] = t->s;
        if (const Json* t = strata.get("tokenizer_json")) { Json own; if (t->kind == Json::Text) { own = Json::parse(t->s.data(), t->s.data() + t->s.size()); t = &own; } const Json& m = t->at("model"); auto &text = str_arrays["tokenizer.ggml.tokens"], &merges = str_arrays["tokenizer.ggml.merges"]; auto& kind = int_arrays["tokenizer.ggml.token_type"]; text.reserve(m.at("vocab").o.size() + 1024);
            auto put = [&](size_t id, const std::string& x, int k) { if (id > 1 << 22) fail("implausible vocabulary"); if (text.size() <= id) { text.resize(id + 1); kind.resize(id + 1, 5); } text[id] = x; kind[id] = k; }; for (auto& [x, id] : m.at("vocab").o) put(size_t(id.i), x, 1); for (auto& x : m.at("merges").a) merges.push_back(x.kind == Json::Text ? x.s : x.a.at(0).s + " " + x.a.at(1).s);
            if (const Json* a = t->get("added_tokens")) for (auto& x : a->a) put(size_t(x.at("id").i), x.at("content").s, x.at("special").i ? 3 : 4); strs["tokenizer.ggml.pre"] = arch == "qwen4_moe_text" ? "qwen4" : arch; }
        for (auto& [k, v] : strata.o) if (k == "tokenizer_json" || k == "trunk_tensors" || k == "tensors" || k == "chat_template") v = Json{};
    }
    void parse() {
        if (file_size > 8) { char m[8]; read(0, m, 8); if (!std::memcmp(m, "STRATA", 6)) return parse_strata(); }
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
#include "strata_qwen4.hpp"
