// Reader for .safetensors files: a JSON header with names, types, shapes and places, then the plain values. Every tensor is checked against the
// file size first, so a partial download is refused before anything reaches the GPU. Reads may come from several threads.
#pragma once
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include "json.hpp"

namespace b4a {
struct SafeTensor { std::string type; std::vector<uint64_t> dims; uint64_t offset = 0, bytes = 0; uint64_t count() const { uint64_t n = 1; for (auto d : dims) n *= d; return n; } };
inline uint32_t safe_size(const std::string& t) { return t == "F64" || t == "I64" ? 8 : t == "F32" || t == "I32" || t == "U32" ? 4 : t == "F16" || t == "BF16" || t == "I16" ? 2 : t == "I8" || t == "U8" || t == "BOOL" ? 1 : 0; }
inline float half_value(uint16_t h) {
    const uint32_t s = uint32_t(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023; float f;
    if (e == 0) { f = float(m) * 5.9604644775390625e-8f; return s ? -f : f; }
    const uint32_t u = s | (e == 31 ? 0x7f800000u : (e + 112) << 23) | (m << 13); std::memcpy(&f, &u, 4); return f;
}

class SafeTensors {
public:
    std::string path; std::map<std::string, SafeTensor> tensors; std::string prefix;  // prefix: what stands before every name in this file
    std::function<void(const std::string& name, const SafeTensor& t, std::vector<float>& v)> change;  // what floats() still does to the values, such as adding a LoRA
    explicit SafeTensors(const std::string& p) : path(p), f_(std::filesystem::path(reinterpret_cast<const char8_t*>(p.c_str())), std::ios::binary) {
        if (!f_) throw std::runtime_error("cannot open " + p);
        f_.seekg(0, std::ios::end); const uint64_t size = uint64_t(f_.tellg()); uint64_t n = 0; f_.seekg(0); f_.read(reinterpret_cast<char*>(&n), 8);
        if (!f_ || size < 8 || n > size - 8 || n > (uint64_t(1) << 28)) throw std::runtime_error(p + " is not a safetensors file");
        std::string head(n, 0); f_.read(head.data(), std::streamsize(n)); if (!f_) throw std::runtime_error("cannot read the header of " + p);
        const Json j = Json::parse(head.data(), head.data() + n);
        for (auto& [name, v] : j.o) { if (name == "__metadata__") continue;
            SafeTensor t; t.type = v.at("dtype").s; for (auto& d : v.at("shape").a) t.dims.push_back(uint64_t(d.i)); auto& at = v.at("data_offsets").a; if (at.size() != 2) throw std::runtime_error("damaged header in " + p);
            const uint64_t a = uint64_t(at[0].i), b = uint64_t(at[1].i); if (a > b || b > size - 8 - n) throw std::runtime_error(p + " is cut off: " + name + " lies beyond its end");
            t.offset = 8 + n + a; t.bytes = b - a; const uint32_t one = safe_size(t.type); if (one && t.count() * one != t.bytes) throw std::runtime_error("the size of " + name + " does not match its shape");
            tensors.emplace(name, std::move(t)); }
    }
    const SafeTensor* find(const std::string& name) const { auto it = tensors.find(prefix + name); return it == tensors.end() ? nullptr : &it->second; }
    const SafeTensor& at(const std::string& name) const { auto* t = find(name); if (!t) throw std::runtime_error(path + " lacks " + prefix + name); return *t; }
    void read(const SafeTensor& t, void* to, uint64_t first, uint64_t n) const { if (first > t.bytes || n > t.bytes - first) throw std::runtime_error("read beyond a tensor"); std::lock_guard<std::mutex> l(m_); f_.clear(); f_.seekg(std::streamoff(t.offset + first)); f_.read(static_cast<char*>(to), std::streamsize(n)); if (!f_) throw std::runtime_error("cannot read " + path); }
    std::vector<int8_t> bytes(const std::string& name) const { auto& t = at(name); if (t.type != "I8" && t.type != "U8") throw std::runtime_error(name + " is " + t.type + ", not int8"); std::vector<int8_t> v(t.bytes); read(t, v.data(), 0, t.bytes); return v; }
    std::vector<float> floats(const std::string& name) const {  // F32, F16 or BF16
        auto& t = at(name); std::vector<float> v(t.count());
        if (t.type == "F32") { read(t, v.data(), 0, t.bytes); if (change) change(name, t, v); return v; }
        if (t.type != "F16" && t.type != "BF16") throw std::runtime_error(name + " is " + t.type + ", not a float format");
        std::vector<uint16_t> h(v.size()); read(t, h.data(), 0, t.bytes);
        if (t.type == "F16") for (size_t i = 0; i < v.size(); i++) v[i] = half_value(h[i]);
        else for (size_t i = 0; i < v.size(); i++) { const uint32_t u = uint32_t(h[i]) << 16; std::memcpy(&v[i], &u, 4); }
        if (change) change(name, t, v);
        return v;
    }
private:
    mutable std::ifstream f_; mutable std::mutex m_;
};
} // namespace b4a
