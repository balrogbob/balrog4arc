"""Makes a GGUF of the MTP layer of Qwen3.8 Flash Next, for --mtp, from its tensors in the original checkpoint (BF16).

Usage: python pack_flash_mtp.py <folder with mtp-manifest.json and tensors/> <out.gguf>
The checkpoint's names and conventions follow Strata's converter for this architecture: norms are stored minus one, the indexer's queries come before its
keys, and gate before up. Experts become IQ4_XS and IQ4_NL (nearest codebook entry, no importance matrix), the other matrices Q8_0. Needs numpy.
"""
import json, os, struct, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

E, FF, EXPERTS, LAYER, RANK, STREAMS = 2560, 640, 512, 48, 320, 4
F32, Q8_0, IQ4_NL, IQ4_XS = 0, 8, 20, 23
TABLE = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)
NEAREST = np.abs(np.arange(-128, 129)[:, None] - TABLE[None]).argmin(1).astype(np.uint8)  # for the rounded value + 128
SIZE = {F32: 4, Q8_0: 34 / 32, IQ4_NL: 18 / 32, IQ4_XS: 136 / 256}


def floats(path, first, count):
    a = np.fromfile(path, np.uint16, count, offset=first * 2).astype(np.uint32) << 16
    return a.view(np.float32)


def codes(x, s):  # x: [..., 32], s: a scale for each 32
    with np.errstate(divide='ignore', invalid='ignore'): v = np.where(s[..., None] != 0, x / s[..., None], 0)
    return NEAREST[(np.clip(np.rint(v), -128, 128) + 128).astype(np.int32)]


def best_scales(x):  # the largest value of each 32 goes onto one of the table's ends or its neighbours; the best of these after a least-squares fit
    i = np.abs(x).argmax(-1)[..., None]; top = np.take_along_axis(x, i, -1)[..., 0]; best = np.zeros_like(top); err = np.full_like(top, np.inf)
    for end in (-127, 113, -104, 89):
        v = TABLE[codes(x, top / end)]; s = (x * v).sum(-1) / np.maximum((v * v).sum(-1), 1e-9); e = ((x - s[..., None] * TABLE[codes(x, s)]) ** 2).sum(-1); better = e < err; best = np.where(better, s, best); err = np.where(better, e, err)
    return best


def iq4_nl(x):
    x = x.reshape(-1, 32); s = best_scales(x).astype(np.float16); c = codes(x, s.astype(np.float32)); out = np.zeros((len(x), 18), np.uint8)
    out[:, :2] = s.view(np.uint8).reshape(-1, 2); out[:, 2:] = c[:, :16] | c[:, 16:] << 4
    return out.tobytes(), float(((x - s.astype(np.float32)[:, None] * TABLE[c]) ** 2).sum()), float((x * x).sum())


def iq4_xs(x):
    x = x.reshape(-1, 8, 32); s = best_scales(x); d = (np.abs(s).max(1) / 31).astype(np.float16); f = d.astype(np.float32)[:, None]
    l = np.clip(np.rint(np.divide(s, f, out=np.zeros_like(s), where=f != 0)), -32, 31); used = l * f; c = codes(x, used); u = (l + 32).astype(np.uint16); out = np.zeros((len(x), 136), np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2); high = np.zeros(len(x), np.uint16)
    for g in range(8): high |= (u[:, g] >> 4) << (2 * g); out[:, 4 + g // 2] |= ((u[:, g] & 15) << (4 * (g % 2))).astype(np.uint8)
    out[:, 2:4] = high.view(np.uint8).reshape(-1, 2); out[:, 8:] = (c[:, :, :16] | c[:, :, 16:] << 4).reshape(len(x), 128)
    return out.tobytes(), float(((x - used[..., None] * TABLE[c]) ** 2).sum()), float((x * x).sum())


def q8_0(x):
    x = x.reshape(-1, 32); s = (np.abs(x).max(1) / 127).astype(np.float16); f = s.astype(np.float32)[:, None]; q = np.clip(np.rint(np.divide(x, f, out=np.zeros_like(x), where=f != 0)), -127, 127).astype(np.int8)
    out = np.zeros((len(x), 34), np.uint8); out[:, :2] = s.view(np.uint8).reshape(-1, 2); out[:, 2:] = q.view(np.uint8); return out.tobytes()


def expert(a):  # one expert's gate, up and down
    folder, e = a; gu = floats(f'{folder}/mtp.layers.0.mlp.experts.gate_up_proj.bin', e * 2 * FF * E, 2 * FF * E); dn = floats(f'{folder}/mtp.layers.0.mlp.experts.down_proj.bin', e * E * FF, E * FF)
    return iq4_xs(gu[:FF * E]), iq4_xs(gu[FF * E:]), iq4_nl(dn)


def main():
    src, dst = sys.argv[1:3]; folder = os.path.join(src, 'tensors'); L = 'mtp.layers.0.'; names = {t['name'] for t in json.load(open(os.path.join(src, 'mtp-manifest.json')))}
    def get(n, *shape):
        assert n in names, n; x = floats(os.path.join(folder, n + '.bin'), 0, -1); return x.reshape(shape)
    T = []  # name, type, dims (fastest first), bytes
    def norm(to, n): x = get(n, -1) + 1; T.append((f'blk.{LAYER}.{to}.weight', F32, (x.size,), x.astype(np.float32).tobytes()))
    def mat(to, x): T.append((f'blk.{LAYER}.{to}.weight', Q8_0, (x.shape[1], x.shape[0]), q8_0(x)))
    def plain(to, x): T.append((f'blk.{LAYER}.{to}.weight', F32, tuple(reversed(x.shape)), np.ascontiguousarray(x, np.float32).tobytes()))
    norm('nextn.enorm', 'mtp.pre_fc_norm_embedding.weight'); norm('nextn.hnorm', 'mtp.pre_fc_norm_hidden.weight')
    mat('nextn.eh_proj', np.concatenate([get('mtp.fc_embedding.weight', E, E), get('mtp.fc_hidden.weight', E, E)], 1))
    H = 'mtp.hyper_connection_mixer.'; norm('nextn.hc_head_norm', H + 'hc_norm.weight'); mat('nextn.hc_head_down', get(H + 'input_mix_weight_down.weight', RANK, STREAMS * E)); mat('nextn.hc_head_up', get(H + 'input_mix_weight_up.weight', STREAMS * E, RANK))
    for to, s in (('hc_attn', 'attn_hyper_connection.'), ('hc_ffn', 'mlp_hyper_connection.')):
        norm(to + '_norm', L + s + 'hc_norm.weight'); mat(to + '_down_inject', np.concatenate([get(L + s + 'input_mix_weight_down.weight', RANK, STREAMS * E), get(L + s + 'block_inject_weight.weight', STREAMS, STREAMS * E)])); mat(to + '_up', get(L + s + 'input_mix_weight_up.weight', STREAMS * E, RANK))
    A = L + 'self_attn.'; mat('attn_q', get(A + 'q_proj.weight', -1, E)); mat('attn_k', get(A + 'k_proj.weight', -1, E)); mat('attn_v', get(A + 'v_proj.weight', -1, E)); mat('attn_output', get(A + 'o_proj.weight', E, -1)); norm('attn_q_norm', A + 'q_norm.weight'); norm('attn_k_norm', A + 'k_norm.weight')
    qk = get(A + 'indexer.index_qk_proj.weight', -1, E); mat('indexer.q_proj', qk[:512]); mat('indexer.k_proj', qk[512:]); norm('indexer.q_norm', A + 'indexer.q_layernorm.weight'); norm('indexer.k_norm', A + 'indexer.k_layernorm.weight')
    S = L + 'mlp.shared_expert.'; mat('ffn_gate_shexp', get(S + 'gate_proj.weight', FF, E)); mat('ffn_up_shexp', get(S + 'up_proj.weight', FF, E)); mat('ffn_down_shexp', get(S + 'down_proj.weight', E, FF)); plain('ffn_gate_inp_shexp', get(L + 'mlp.shared_expert_gate.weight', E)); plain('ffn_gate_inp', get(L + 'mlp.gate.weight', EXPERTS, E))
    n_exp = [int(E * FF * SIZE[t]) for t in (IQ4_XS, IQ4_XS, IQ4_NL)]
    for to, t, d in (('ffn_gate_exps', IQ4_XS, (E, FF, EXPERTS)), ('ffn_up_exps', IQ4_XS, (E, FF, EXPERTS)), ('ffn_down_exps', IQ4_NL, (FF, E, EXPERTS))): T.append((f'blk.{LAYER}.{to}.weight', t, d, None))
    s = lambda b: struct.pack('<Q', len(b)) + b; text = lambda k, v: s(k.encode()) + struct.pack('<I', 8) + s(v.encode()); num = lambda k, v: s(k.encode()) + struct.pack('<II', 4, v)
    kv = [text('general.architecture', 'qwen4exp'), text('general.name', 'Qwen3.8-Flash-Next MTP layer'), num('qwen4exp.block_count', LAYER + 1), num('qwen4exp.nextn_predict_layers', 1), num('qwen4exp.expert_count', EXPERTS), num('qwen4exp.embedding_length', E)]
    head = struct.pack('<4sIQQ', b'GGUF', 3, len(T), len(kv)) + b''.join(kv); at, where = 0, []
    for n, t, d, b in T: size = int(np.prod(d) * SIZE[t]); where.append(at); head += s(n.encode()) + struct.pack('<I', len(d)) + struct.pack(f'<{len(d)}Q', *d) + struct.pack('<IQ', t, at); assert b is None or len(b) == size, n; at = (at + size + 31) // 32 * 32
    base = (len(head) + 31) // 32 * 32
    with open(dst + '.part', 'wb') as f:
        f.write(head)
        for (n, t, d, b), o in zip(T, where):
            if b is not None: f.seek(base + o); f.write(b)
        err, all_ = np.zeros(3), np.zeros(3)
        with ProcessPoolExecutor(6) as pool:
            for e, parts in enumerate(pool.map(expert, [(folder, e) for e in range(EXPERTS)], chunksize=4)):
                for k, (b, x, y) in enumerate(parts): f.seek(base + where[-3 + k] + e * n_exp[k]); f.write(b); err[k] += x; all_[k] += y
                if e % 64 == 63: print(f'{e + 1} of {EXPERTS} experts', flush=True)
        f.truncate(base + at) if f.seek(0, 2) < base + at else None
    os.replace(dst + '.part', dst); print('relative error of the experts, gate / up / down:', ' / '.join(f'{v:.3f}' for v in np.sqrt(err / all_)), f'; {os.path.getsize(dst) / 1e9:.2f} GB')


if __name__ == '__main__': main()
