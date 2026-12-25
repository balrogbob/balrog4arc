// An image encoder and decoder can be saved with the names of the original FLUX code or with those of Diffusers. The network is the same; this gives every file the
// original names, without a prefix.
#pragma once
#include "safetensors.hpp"

namespace b4a::moss {
inline std::string flux_name(std::string n) {
    auto swap = [&](const std::string& a, const std::string& b) { const size_t i = n.find(a); if (i == std::string::npos) return false; n.replace(i, a.size(), b); return true; };
    if (n.rfind("post_quant_conv.", 0) == 0) return "decoder." + n;
    if (n.rfind("quant_conv.", 0) == 0) return "encoder." + n;
    if (n.rfind("decoder.", 0) != 0 && n.rfind("encoder.", 0) != 0) return n;
    swap(".conv_norm_out.", ".norm_out."); swap(".conv_shortcut.", ".nin_shortcut.");
    if (swap(".mid_block.resnets.0.", ".mid.block_1.") || swap(".mid_block.resnets.1.", ".mid.block_2.")) return n;
    if (swap(".mid_block.attentions.0.", ".mid.attn_1.")) { swap(".group_norm.", ".norm."); swap(".to_out.0.", ".proj_out."); swap(".to_q.", ".q."); swap(".to_k.", ".k."); swap(".to_v.", ".v."); return n; }
    for (int i = 0; i < 4; i++) if (swap(".up_blocks." + std::to_string(i) + ".", ".up." + std::to_string(3 - i) + ".")) { swap(".resnets.", ".block."); swap(".upsamplers.0.conv.", ".upsample.conv."); break; }  // counted from the other end
    for (int i = 0; i < 4; i++) if (swap(".down_blocks." + std::to_string(i) + ".", ".down." + std::to_string(i) + ".")) { swap(".resnets.", ".block."); swap(".downsamplers.0.conv.", ".downsample.conv."); break; }
    return n;
}
inline void flux_names(SafeTensors& f) {
    std::string prefix; for (const char* p : {"vae.", "first_stage_model."}) if (f.tensors.count(std::string(p) + "decoder.conv_in.weight")) prefix = p;
    std::map<std::string, SafeTensor> all; for (auto& [name, t] : f.tensors) { if (name.rfind(prefix, 0) != 0) continue; const std::string n = flux_name(name.substr(prefix.size())); if (n.find("coder.mid.attn_1.") != std::string::npos && t.dims.size() == 2) t.dims.insert(t.dims.end(), {1, 1}); all.emplace(n, std::move(t)); }
    f.tensors = std::move(all);
}
} // namespace b4a::moss
