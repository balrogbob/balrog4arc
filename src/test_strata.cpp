// Checks of what reads .strata files. Usage: test_strata file.strata | test_strata file.strata --encode text.txt
#include <cstdio>
#include <fstream>
#include <iterator>
#include "tokenizer.hpp"
using namespace b4a;
static std::string load(const char* p) { std::ifstream f(p, std::ios::binary); return {std::istreambuf_iterator<char>(f), {}}; }
int main(int argc, char** argv) {
    try {
        if (argc < 2) { puts("usage: test_strata file.strata [--encode text.txt]"); return 2; } Gguf g(argv[1]);
        if (argc > 3) { Tokenizer t(g); for (int i : t.encode(load(argv[3]))) printf("%d ", i); puts(""); return 0; }
        printf("%s: %zu tensors, %zu experts, architecture %s, context %lld, signature %s, %zu tokens\n", argv[1], g.tensors.size(), g.strata_experts.size(), g.strs.at("general.architecture").c_str(), (long long)g.arch_int("context_length", 0), g.signature().c_str(), g.str_arrays["tokenizer.ggml.tokens"].size());
        return 0;
    } catch (std::exception& e) { printf("error: %s\n", e.what()); return 1; }
}
