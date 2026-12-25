// The tokenizer's files as Hugging Face stores them.
#pragma once
#include <filesystem>
#include <fstream>
#include <sstream>
#include "tokenizer.hpp"
#include "json.hpp"

namespace b4a::moss {
// What Tokenizer asks for, from a folder with vocab.json, merges.txt and tokenizer_config.json, as Hugging Face stores it.
struct TokenFiles {
    std::map<std::string, std::string> strs{{"tokenizer.ggml.pre", "qwen35"}}, made; std::map<std::string, std::vector<std::string>> str_arrays; std::map<std::string, std::vector<int64_t>> int_arrays; std::map<std::string, int64_t> ints;
    explicit TokenFiles(const std::string& dir) {
        auto text = [&](const char* n) { std::ifstream f(std::filesystem::path(reinterpret_cast<const char8_t*>((dir + "/" + n).c_str())), std::ios::binary); if (!f) throw std::runtime_error("cannot read " + dir + "/" + n); return std::string(std::istreambuf_iterator<char>(f), {}); }; auto json = [&](const char* n) { const auto s = text(n); return Json::parse(s.data(), s.data() + s.size()); };
        auto& t = str_arrays["tokenizer.ggml.tokens"]; auto& k = int_arrays["tokenizer.ggml.token_type"]; auto put = [&](size_t id, const std::string& s, int kind) { if (id > 1 << 22) throw std::runtime_error("implausible vocabulary"); if (t.size() <= id) { t.resize(id + 1); k.resize(id + 1, 5); } t[id] = s; k[id] = kind; };
        for (auto& [s, id] : json("vocab.json").o) put(size_t(id.i), s, 1);
        const Json conf = json("tokenizer_config.json"); for (auto& [id, v] : conf.at("added_tokens_decoder").o) put(size_t(std::stoul(id)), v.at("content").s, v.at("special").i ? 3 : 4);
        auto& m = str_arrays["tokenizer.ggml.merges"]; std::istringstream in(text("merges.txt")); for (std::string l; std::getline(in, l);) { if (!l.empty() && l.back() == '\r') l.pop_back(); if (!l.empty() && l.rfind("#version", 0) != 0) m.push_back(l); }
    }
};
} // namespace b4a::moss
