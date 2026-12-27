"""Turns a GGUF header into a module: the list of kernels that one model quant needs, and nothing more.

Usage: python make_module.py model.gguf|model.strata module-name [mtp.gguf]
Writes modules/<name>/config.hpp and prints the model's signature. Build it with build_module.bat <name>.
"""
import os, re, struct, sys

FMT = {0: 'F32', 1: 'F16', 8: 'Q8_0', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 16: 'IQ2_XXS', 17: 'IQ2_XS', 18: 'IQ3_XXS', 21: 'IQ3_S', 22: 'IQ2_S', 23: 'IQ4_XS', 29: 'IQ1_M', 30: 'BF16', 146: 'PTQ1_S'}
DENSE = {8, 11, 12, 13, 14, 23}   # formats with dense kernels (dense_formats.hpp)
IQ = {16, 17, 18, 21, 22, 29, 146}     # formats with codebook expert kernels (iq_formats.hpp)
MIXED = {8: 'Q8_0', 10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 16: 'IQ2_XXS', 17: 'IQ2_XS', 18: 'IQ3_XXS', 21: 'IQ3_S', 22: 'IQ2_S', 23: 'IQ4_XS'}   # formats of dense models (mixed_format.hpp)
AS_Q8 = {1, 29, 30}               # converted to Q8_0 when loading: F16, IQ1_M, BF16
SIZES = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}


def read_header(path):
    f = open(path, 'rb')
    def r(s): return struct.unpack('<' + s, f.read(struct.calcsize('<' + s)))
    def st(): return f.read(r('Q')[0]).decode('utf8', 'replace')
    def val(t):
        if t == 8: return st()
        if t == 9:
            et, n = r('IQ')
            if et == 8:
                for _ in range(n): st()
                return None
            return r(f'{n}{SIZES[et]}')
        return r(SIZES[t])[0]
    if f.read(4) != b'GGUF': sys.exit('not a GGUF file')
    _, nt, nk = r('IQQ'); kv = {}; tensors = {}
    for _ in range(nk): k = st(); kv[k] = val(r('I')[0])
    for _ in range(nt):
        n = st(); nd, = r('I'); d = r(f'{nd}Q'); t, _ = r('IQ'); tensors[n] = (t, d)
    return kv, tensors


def lfm3(path, name, kv, T, g):
    """LFM3 (Omni, VL, Audio): attention and short convolutions, on the card or on the graphics unit inside the processor (engine_xe.hpp)."""
    e, heads, layers, kvh, window = g('embedding_length'), g('attention.head_count'), g('block_count'), g('attention.head_count_kv'), g('attention.sliding_window_pattern')
    problems = [] if g('attention.key_length') == 128 else ['not 128 values per head']; ones = {k for k in kvh if k}
    if len(ones) != 1: problems.append('layers with different numbers of key heads')
    if 'output.weight' in T: problems.append('an output matrix of its own')
    for n, (t, d) in T.items():
        if t != 0 and (len(d) != 2 or d[0] % 256 or d[1] % 16 or t not in (12, 13, 14)): problems.append(f'{n}: {FMT.get(t, t)} {d}')
    if problems: sys.exit('No kernels for:\n  ' + '\n  '.join(problems[:20]))
    kinds = [0 if not kvh[i] else 2 if window[i] else 1 for i in range(layers)]
    lists = ['    static constexpr int KIND[LAYERS] = {' + ', '.join(map(str, kinds)) + '};  // 0: short convolution, 1: attention, 2: attention to the last WINDOW positions', f'    static constexpr float ROPE_WINDOW = {float(g("rope.freq_base_swa"))}f;']
    write(path, name, 'lfm3', signature(T), dict(VOCAB=T['token_embd.weight'][1][1], EMBD=e, LAYERS=layers, FF=g('feed_forward_length'), HEADS=heads, KV_HEADS=ones.pop(), HEAD_DIM=128, TAPS=g('shortconv.l_cache'), WINDOW=g('attention.sliding_window')), g, lists, engine='engine_xe.hpp', jit='any')
    print(f'{name}: {layers} layers ({kinds.count(0)} convolutions), signature {signature(T)}')


def dory2(path, name, kv, T, g):
    """Dory2.0: gated delta nets, attention and feed-forward parts, the middle layers run several times (engine_dory.hpp)."""
    e, heads, kinds = g('embedding_length'), g('attention.head_count'), g('layer_pattern'); parts = [g(f'{k}_layer_count') for k in ('input', 'recurrent', 'output')]; problems = []
    for k, v in {'attention.key_length': 128, 'attention.value_length': 128, 'ssm.conv_kernel': 4, 'ssm.inner_size': e, 'ssm.state_size': 64, 'ssm.time_step_rank': 96, 'ssm.group_count': 8, 'ssm.householder_count': 3, 'loop_input_mixing': True, 'embedding_length': 3072}.items():
        if g(k, v) != v: problems.append(f'{k} is {g(k)}, not {v}')
    if sum(parts) != len(kinds) or heads != 3 * g('attention.head_count_kv'): problems.append('another number of layers or heads')
    for n, (t, d) in T.items():
        if t != 0 and (len(d) != 2 or d[0] % 256 or d[1] % 16 or t not in (8, 10, 11, 12, 13, 14)): problems.append(f'{n}: {FMT.get(t, t)} {d}')
    if problems: sys.exit('No kernels for:\n  ' + '\n  '.join(problems[:20]))
    lists = [f'    static constexpr const char* PATTERN = "{kinds}";  // M: gated delta net, *: attention, -: feed-forward']
    write(path, name, 'dory2', signature(T), dict(VOCAB=T['token_embd.weight'][1][1], EMBD=e, FIRST=parts[0], MIDDLE=parts[1], LAST=parts[2], FF=g('feed_forward_length'), HEADS=heads, KV_HEADS=g('attention.head_count_kv'), HEAD_DIM=128, COND=g('loop_conditioning.hidden_size'), MAX_LOOPS=g('loop_conditioning.max_loops'), RANK=g('loop_adapter_rank')), g, lists, engine='engine_dory.hpp', jit='any')
    print(f'{name}: {parts[0]} + {parts[1]} looped + {parts[2]} layers, signature {signature(T)}')


def signature(tensors):
    """FNV-1a over every tensor's name, type and shape. Gguf::signature() in gguf.hpp must match."""
    h = 0xcbf29ce484222325
    for n in sorted(tensors, key=lambda s: s.encode()):
        t, d = tensors[n]
        for b in f'{n}|{t}|{"x".join(map(str, d))};'.encode(): h = (h ^ b) * 0x100000001b3 & 0xffffffffffffffff
    return f'{h:016x}'


def read_strata(path):
    """The header of a .strata file, as read_header gives it. Gguf::parse_strata() in gguf.hpp must match."""
    try: from compression import zstd   # Python 3.14
    except ImportError: sys.exit('.strata files need Python 3.14 or newer here')
    import json
    f = open(path, 'rb'); head = f.read(4096); s = None
    for at in (0x10, 0x20):
        t = [struct.unpack_from('<QQ32sIIQ', head, at + 64 * i) for i in range(6)]
        if all(x[3] == i for i, x in enumerate(t)): s = t; break
    if head[:8] != b'STRATA\0\1' or not s: sys.exit('not a .strata file')
    f.seek(s[0][0]); m = f.read(s[0][1]); m = json.loads(zstd.decompress(m) if m[:4] == b'\x28\xb5\x2f\xfd' else m.rstrip(b'\0'))
    code = {'F32': 0, 'F16': 1, 'BF16': 30, 'I8': 24, 'U16': 25, 'S3_K': 1003, 'S4_K': 1004, 'S5_K': 1005, 'S6_K': 1006, 'S8_K': 1008, 'Q8_ROW': 1009}
    T = {t['name']: (code[t['format']], tuple(reversed(t['shape']))) for t in m['trunk_tensors'] if t['format'] in code}
    c = m['config'].get('text_config', m['config']); n = m.get('n_moe_layers', c['num_hidden_layers']) * m.get('n_experts_per_layer', c.get('num_experts')); f.seek(s[3][0]); d = f.read(n * 32)
    return m, T, sorted({(d[i * 32 + 2], d[i * 32 + 3]) for i in range(n)})


def compact(path, name, other):
    """Strata's Qwen4 35B. Its trunk becomes Q8_0 when it is loaded. other: a GGUF of the same model, for the settings this file does not name, and for its MTP layer."""
    m, T, pairs = read_strata(path); c = m['config']['text_config']; kv, O = read_header(other); g = lambda k, d=None: kv.get(f'qwen4exp.{k}', d); layers = c['num_hidden_layers']
    if kv['general.architecture'] != 'qwen4exp' or g('embedding_length') != c['hidden_size'] or g('block_count') - g('nextn_predict_layers', 0) != layers: sys.exit(f'{other}: not the same model')
    if not set(pairs) <= {(1, 1), (7, 7), (3, 4), (4, 4)}: sys.exit(f'experts in {pairs}: no kernels for all of these')
    mtp = {n: t for n, (t, d) in O.items() if n.startswith(f'blk.{layers}.') and len(d) > 1}; kinds = {8} | {t for n, t in mtp.items() if '_exps.' not in n and t in MIXED}; gu, dn = ({t for n, t in mtp.items() if k in n} for k in ('gate_exps', 'down_exps')); gram = g('ple.layers')
    dims = dict(LAYERS=layers, EMBD=c['hidden_size'], VOCAB=c['vocab_size'], HEADS=c['num_attention_heads'], KV_HEADS=c['num_key_value_heads'], HEAD_DIM=c['head_dim'], ROPE_DIM=g('rope.dimension_count'), ATTN_EVERY=c['full_attention_interval'], STATE=c['linear_key_head_dim'], K_HEADS=c['linear_num_key_heads'], V_HEADS=c['linear_num_value_heads'], EXPERTS=c['num_experts'], EXPERTS_USED=c['num_experts_per_tok'], FF=c['moe_intermediate_size'],
                GRAM_HEADS=2 * c['heads_per_ngram'], GRAM_DIM=g('embedding_length_per_layer_input'), GRAM_LAYER=gram[0], GRAM_EOS=g('ple.eos_token_id'), GRAM_IMAGE=g('ple.image_token_id'))
    row = lambda k: '{' + ', '.join(f'{v}ull' for v in g(k)) + '}'; lst = lambda c, e, s, names: 'List<' + ', '.join(f'{c}<{e}::{names[t]}>' for t in sorted(s)) + '>;'
    lists = ['    // The n-gram table: how a token and those before it choose its rows.', f'    static constexpr unsigned long long GRAM_MUL[3] = {row("ple.layer_multipliers")},', f'        GRAM_SIZE[{dims["GRAM_HEADS"]}] = {row("ple.head_vocab_sizes")},', f'        GRAM_OFFSET[{dims["GRAM_HEADS"]}] = {row("ple.head_offsets")};',
             '    static constexpr bool STRATA_EXPERTS = true;  // kernels_compact.hpp', '    // Matrix formats, then those of the MTP layer\'s experts.', '    using Mixed = ' + lst('MFmtC', 'MFmt', kinds, MIXED), '    using Dense = List<>;']
    for nm, s in (('GateUp', gu), ('Down', dn)): lists += [f'    using {nm}IQ = ' + lst('FmtC', 'Fmt', s & IQ, FMT), f'    using {nm}K = ' + lst('DFmtC', 'DFmt', s & DENSE, FMT)]
    write(path, name, 'qwen4exp', signature(T), dims, g, lists, window=8); print(f'{name}: {layers} layers, {len(pairs)} kinds of experts, signature {signature(T)}')
def strata(path, name):
    """Hy4 Flash and Ling 3.2 Air as made by Strata. Their engines are written for one size of model and check the shape themselves."""
    m, T, pairs = read_strata(path); c = m['config'].get('text_config', m['config']); arch = c['model_type']
    engine, skip = {'hy_v4_flash': ('engine_hy4.hpp', '.dfly'), 'bailing_hybrid': ('engine_ling.hpp', '.dfly')}.get(arch) or sys.exit(f'no engine for {arch}')
    kinds = sorted({t for n, (t, d) in T.items() if 1003 <= t <= 1008 and skip not in n and 'embed' not in n and 'word_' not in n})
    write(path, name, arch, signature(T), dict(VOCAB=c['vocab_size']), lambda k, d=0: c.get('rms_norm_eps', d) if 'epsilon' in k else d, ['    // Matrix formats, then the pairs the experts come in: gate and up, down.', '    using Mixed = List<' + ', '.join(f'MFmtC<MFmt::S{t - 1000}_K>' for t in kinds) + '>;', '    using Experts = List<' + ', '.join(f'PairC<{a}, {b}>' for a, b in pairs) + '>;'], window=1, engine=engine)
    print(f'{name}: {len(kinds)} matrix formats, {len(pairs)} kinds of experts, signature {signature(T)}')


def ternary(path, name, kv, T, g):
    """A dense model with PrismML's ternary weights. Loop and plain versions differ only in their layer count."""
    layers, shapes, problems = g('block_count'), set(), []
    for n, (t, d) in T.items():
        if n == 'token_embd.weight' or len(d) < 2 or n.endswith(('ssm_alpha.weight', 'ssm_beta.weight')): continue   # read from RAM, or kept as floats
        if t in (142, 143) and d[0] in (5120, 6144, 17408) and d[1] % 16 == 0: shapes.add(d)
        elif t != 0: problems.append(f'{n}: {FMT.get(t, t)} {d}')
    if problems: sys.exit('No kernels for:\n  ' + '\n  '.join(problems[:20]))
    dims = dict(LAYERS=layers, EMBD=g('embedding_length'), VOCAB=T['token_embd.weight'][1][1], HEADS=g('attention.head_count'), KV_HEADS=g('attention.head_count_kv'), HEAD_DIM=g('attention.key_length'), ROPE_DIM=g('rope.dimension_count'),
                ATTN_EVERY=g('full_attention_interval', 4), STATE=g('ssm.state_size'), K_HEADS=g('ssm.group_count'), V_HEADS=g('ssm.time_step_rank'), EXPERTS=0, EXPERTS_USED=0, FF=g('feed_forward_length'))
    write(path, name, 'qwen35', signature(T), dims, g, ['    // Every ternary matrix this model uses: width, rows.', '    using Ternary = List<' + ',\n                         '.join(f'TernK<{k}, {n}>' for k, n in sorted(shapes)) + '>;'], window=8)
    print(f'{name}: {layers} layers, {len(shapes)} ternary shapes, signature {signature(T)}')


def mixed(path, name, kv, T, g, arch='qwen35', sig=None, more={}):
    """A dense model with ordinary weights, in any mix of formats. An MTP layer in the file is not used."""
    layers, kinds, problems = g('block_count') - g('nextn_predict_layers', 0), set(), []
    for n, (t, d) in T.items():
        if n == 'token_embd.weight' or n.startswith('blk.') and int(n.split('.')[1]) >= layers or n.endswith(('ssm_alpha.weight', 'ssm_beta.weight', 'ssm_beta_alpha.weight')): continue
        if len(d) == 2 and d[0] % 256 == 0 and (t in MIXED or t in AS_Q8): kinds.add(t if t in MIXED else 8)
        elif t != 0: problems.append(f'{n}: {FMT.get(t, t)} {d}')
    if 'output.weight' not in T: problems.append('no output matrix')
    if problems: sys.exit('No kernels for:\n  ' + '\n  '.join(problems[:20]))
    dims = dict(LAYERS=layers, EMBD=g('embedding_length'), VOCAB=T['token_embd.weight'][1][1], HEADS=g('attention.head_count'), KV_HEADS=g('attention.head_count_kv'), HEAD_DIM=g('attention.key_length'), ROPE_DIM=g('rope.dimension_count'),
                ATTN_EVERY=g('full_attention_interval', 4), STATE=g('ssm.state_size'), K_HEADS=g('ssm.group_count'), V_HEADS=g('ssm.time_step_rank'), EXPERTS=0, EXPERTS_USED=0, FF=g('feed_forward_length'))
    write(path, name, arch, sig or signature(T), dims | more, g, ['    // Every matrix format this model uses.', '    using Mixed = List<' + ', '.join(f'MFmtC<MFmt::{MIXED[t]}>' for t in sorted(kinds)) + '>;'], window=8)
    print(f'{name}: {layers} layers, {len(kinds)} matrix formats, signature {sig or signature(T)}')


def sensenova(path, name, kv, T, g):
    """SenseNova-Loop: SmolSwarm's kind of dense model, whose middle layers run twice (with a state of their own each time) on two streams."""
    n, kinds, own = g('block_count'), list(g('mhc.layer_kinds')), sorted({int(k.split('.')[1]) for k in T if k.startswith('blk.')})
    twice = next(i for i in range(n) if i not in own); count = next(i for i in range(twice, n) if i in own) - twice; first = twice - count
    want = [0] * first + ([1] + [4] * (count - 2) + [2]) * 2 + [0] * (n - twice - count)
    if first < 1 or count % g('full_attention_interval', 4) or kinds != want or g('mhc.streams') != 2 or g('embedding_length') != 4096: sys.exit('its layers repeat in a way this engine does not know')
    for k, (t, d) in T.items():
        if '.mhc_' in k and (t != 0 or d not in ((8192, 8), (8,))): sys.exit(f'{k}: unexpected router')
    mixed(path, name, kv, {k: v for k, v in T.items() if '.mhc_' not in k}, g, arch='sensenova_loop', sig=signature(T), more=dict(TWICE=twice, TWICE_N=count))


def inkling(path, name, kv, T, g):
    """Inkling 2 with its loop. Its engine is written for one size of model, so this only checks the shape and lists the formats."""
    want = dict(block_count=24, embedding_length=2304, expert_count=128, expert_used_count=8, expert_feed_forward_length=1152, vocab_size=201024, vocab_size_unpadded=200058)
    want.update({'loop.start': 6, 'loop.end': 18, 'loop.count': 3, 'loop.gate_rank': 64, 'attention.sliding_window': 1024, 'attention.relative_extent': 1024, 'shortconv.l_cache': 4, 'attn_res.block_size': 6})
    problems, dense, gu = [f'{k} is {g(k)}, not {v}' for k, v in want.items() if g(k) != v], set(), set()
    for n, (t, d) in T.items():
        if n.endswith('ffn_gate_up_exps.weight'): (gu.add(t) if t in MIXED or t == 19 else problems.append(f'{n}: {FMT.get(t, t)}'))
        elif n.endswith('ffn_down_exps.weight'): t in (20, 42) or problems.append(f'{n}: {FMT.get(t, t)}')
        elif n == 'output.weight' or re.search(r'attn_(q|k|v|gate|output)\.weight$', n): (dense.add(t) if t in MIXED else problems.append(f'{n}: {FMT.get(t, t)}'))
    if problems: sys.exit('No kernels for:\n  ' + '\n  '.join(problems[:20]))
    names = MIXED | {19: 'IQ1_S'}; lst = lambda s: 'List<' + ', '.join(f'MFmtC<MFmt::{names[t]}>' for t in sorted(s)) + '>;'
    write(path, name, 'inkling2_loop', signature(T), dict(VOCAB=200058), g, ['    // Matrix formats, then those of the experts.', '    using Mixed = ' + lst(dense), '    using GateUp = ' + lst(gu)], window=8, engine='engine_inkling.hpp')
    print(f'{name}: {len(dense)} matrix formats, {len(gu)} expert formats, signature {signature(T)}')


def nemochonk(path, name, kv, T, g):
    """Mistral 5 Nano. Its engine is written for one size of model, so this only checks the shape and lists the formats. path: the first of its two files."""
    want = dict(block_count=41, nextn_predict_layers=1, embedding_length=3072, expert_count=512, expert_used_count=10, moe_latent_size=768, vocab_size=262144, router_bias_space='score')
    want.update({'attention.head_count': 16, 'attention.key_length': 256, 'attention.indexer.head_count': 4, 'attention.indexer.key_length': 128, 'attention.indexer.top_k': 2048, 'hyper_connection.count': 3, 'ssm.conv_kernel': 4, 'ssm.group_count': 24, 'ssm.state_size': 128, 'ssm.inner_size': 1536})
    problems, kinds = [f'{k} is {g(k)}, not {v}' for k, v in want.items() if g(k) != v], set()
    for n, (t, d) in T.items():
        while len(d) > 1 and d[-1] == 1: d = d[:-1]  # this file always writes four dimensions
        if '_exps.' in n: t == 39 or problems.append(f'{n}: {FMT.get(t, t)}, not MXFP4')
        elif n == 'token_embd.weight' or t in (0, 1): continue
        elif len(d) == 2 and d[0] % 256 == 0 and t in MIXED: kinds.add(t)
        else: problems.append(f'{n}: {FMT.get(t, t)} {d}')
    if problems: sys.exit('No kernels for:\n  ' + '\n  '.join(problems[:20]))
    write(path, name, 'nemochonk', signature(T), dict(VOCAB=262144), g, ['    // Matrix formats. The experts are always MXFP4.', '    using Mixed = List<' + ', '.join(f'MFmtC<MFmt::{MIXED[t]}>' for t in sorted(kinds)) + '>;'], window=4, engine='engine_nemo.hpp')
    print(f'{name}: {len(kinds)} matrix formats, signature {signature(T)}')


def muse(path, name, kv, T, g):
    """Muse-Glimmer 1.5. Its engine is written for one size of model, so this only checks the shape and lists the formats."""
    want = dict(block_count=52, embedding_length=6656, feed_forward_length=19968, vocab_size=202048)
    want.update({'attention.head_count': 32, 'attention.head_count_kv': 2, 'attention.key_length': 128, 'attention.sliding_window': 2048})
    problems, kinds = [f'{k} is {g(k)}, not {v}' for k, v in want.items() if g(k, v if k == 'vocab_size' else None) != v], set()
    if [bool(x) for x in g('attention.sliding_window_pattern')] != [i % 4 != 3 for i in range(52)]: problems.append('its windows repeat in a way this engine does not know')
    for n, (t, d) in T.items():
        while len(d) > 1 and d[-1] == 1: d = d[:-1]  # this file always writes four dimensions
        if n == 'token_embd.weight' or len(d) == 1 and t == 0: continue
        if len(d) == 2 and d[0] % 256 == 0 and t in MIXED: kinds.add(t)
        else: problems.append(f'{n}: {FMT.get(t, t)} {d}')
    if problems: sys.exit('No kernels for:\n  ' + '\n  '.join(problems[:20]))
    write(path, name, 'muse-glimmer', signature(T), dict(VOCAB=202048), g, ['    // Matrix formats.', '    using Mixed = List<' + ', '.join(f'MFmtC<MFmt::{MIXED[t]}>' for t in sorted(kinds)) + '>;'], window=16, engine='engine_muse.hpp')
    print(f'{name}: {len(kinds)} matrix formats, signature {signature(T)}')


def deepseek4(path, name, kv, T, g):
    """DeepSeek V4 Flash with 144 experts. Its engine is written for this one size and these formats, so this only checks them."""
    want = dict(block_count=43, embedding_length=4096, expert_count=144, expert_used_count=6, expert_feed_forward_length=2048, vocab_size=129280, hash_layer_count=3)
    want.update({'attention.head_count': 64, 'attention.key_length': 512, 'attention.q_lora_rank': 1024, 'attention.output_lora_rank': 1024, 'attention.output_group_count': 8, 'attention.sliding_window': 128, 'attention.indexer.head_count': 64, 'attention.indexer.key_length': 128, 'attention.indexer.top_k': 512, 'hyper_connection.count': 4, 'hyper_connection.sinkhorn_iterations': 20})
    problems = [f'{k} is {g(k)}, not {v}' for k, v in want.items() if g(k) != v]
    for n, (t, d) in T.items():
        if n.endswith('_exps.weight') and t != (10 if 'down' in n else 16): problems.append(f'{n}: {FMT.get(t, t)}, not {"Q2_K" if "down" in n else "IQ2_XXS"}')
    if problems: sys.exit('No kernels for:\n  ' + '\n  '.join(problems[:20]))
    write(path, name, 'deepseek4', signature(T), dict(VOCAB=129280), g, [], window=4, engine='engine_ds4.hpp')
    print(f'{name}: signature {signature(T)}')


def qwen4(path, name, kv, T, g, mtp):
    first = T  # the signature is that of the first part
    if '-00001-of-' in path:
        for i in range(2, kv.get('split.count', 1) + 1):
            other = path.replace('-00001-of-', f'-{i:05d}-of-')
            if os.path.exists(other): T = {**T, **read_header(other)[1]}
    """Qwen4: experts as in Qwen3.5, everything else in any mix of formats. The n-gram table is in the file, or in one of its own.
    mtp: a file whose MTP layer should work with this model too."""
    layers, kinds, gu, dn, problems = g('block_count') - g('nextn_predict_layers', 0), set(), set(), set(), []
    big = g('embedding_length') == 2560  # Qwen3.8 Flash Next and its Coder: experts of 2560 x 640 (kernels_wide.hpp)
    want = {'hyper_connection.count': 4, 'hyper_connection.low_rank': 320 if big else 256, 'expert_feed_forward_length': 640 if big else 512, 'expert_shared_feed_forward_length': 640 if big else 512, 'attention.indexer.head_count': 4, 'attention.indexer.key_length': 128, 'attention.indexer.top_k': 2048, 'ple.ngram_size': 3, 'ple.conv_kernel': 4, 'embedding_length': 2560 if big else 2048}
    problems += [f'{k} is {g(k)}, not {v}' for k, v in want.items() if g(k) != v]; gram = g('ple.layers')
    if big and mtp: problems.append('an MTP layer: no kernels for it at this width')
    if len(gram) != 1: problems.append('more than one layer with n-gram memory')
    extra = {n: v for n, v in read_header(mtp)[1].items() if n.startswith(f'blk.{layers}.')} if mtp else {}
    if mtp and not extra: sys.exit(f'{mtp}: no MTP layer {layers}')
    for n, (t, d) in list(T.items()) + list(extra.items()):
        if n in ('token_embd.weight', 'per_layer_token_embd.weight') or n.startswith('blk.') and int(n.split('.')[1]) >= layers + 1 or n.endswith(('ssm_beta_alpha.weight', 'ple_conv1d.weight')): continue  # the MTP layer blk.<layers> counts: --mtp can draft with it
        if big and ('_exps.' in n or n.endswith(('_inject.weight', 'ffn_gate_inp.weight', 'ffn_down_shexp.weight')) or len(d) == 1 or 'ssm_alpha' in n or 'ssm_beta' in n or 'ssm_conv1d' in n):  # packed or unpacked when loading
            if '_exps.' in n: (dn if 'down' in n else gu).add(t) if t in ((20, 42) if 'down' in n else (18, 21, 22, 23)) else problems.append(f'{n}: {FMT.get(t, t)}')
            if 'down_shexp' in n: kinds.add(8)
            continue
        if '_exps.' in n: (dn if 'down' in n else gu).add(t) if t in DENSE | IQ else problems.append(f'{n}: {FMT.get(t, t)}')
        elif len(d) == 2 and (d[0] % 256 == 0 or big) and (t in MIXED or t in AS_Q8 or n.endswith('_down_inject.weight')): kinds.add(t if t in MIXED and d[0] % 256 == 0 else 8)  # big: narrower ones are padded with zeros, as Q8_0
        elif t != 0: problems.append(f'{n}: {FMT.get(t, t)} {d}')
    if problems: sys.exit('No kernels for:\n  ' + '\n  '.join(problems[:20]))
    dims = dict(LAYERS=layers, EMBD=g('embedding_length'), VOCAB=T['token_embd.weight'][1][1], HEADS=g('attention.head_count'), KV_HEADS=g('attention.head_count_kv'), HEAD_DIM=g('attention.key_length'), ROPE_DIM=g('rope.dimension_count'),
                ATTN_EVERY=g('full_attention_interval', 4), STATE=g('ssm.state_size'), K_HEADS=g('ssm.group_count'), V_HEADS=g('ssm.time_step_rank'), EXPERTS=g('expert_count'), EXPERTS_USED=g('expert_used_count'), FF=g('expert_feed_forward_length'),
                GRAM_HEADS=2 * g('ple.heads_per_ngram'), GRAM_DIM=g('embedding_length_per_layer_input'), GRAM_LAYER=gram[0], GRAM_EOS=g('ple.eos_token_id'), GRAM_IMAGE=g('ple.image_token_id'))
    row = lambda k: '{' + ', '.join(f'{v}ull' for v in g(k)) + '}'; lst = lambda c, e, s, names: f'List<' + ', '.join(f'{c}<{e}::{names[t]}>' for t in sorted(s)) + '>;'
    lists = ['    // The n-gram table: how a token and those before it choose its rows.', f'    static constexpr unsigned long long GRAM_MUL[3] = {row("ple.layer_multipliers")},', f'        GRAM_SIZE[{dims["GRAM_HEADS"]}] = {row("ple.head_vocab_sizes")},', f'        GRAM_OFFSET[{dims["GRAM_HEADS"]}] = {row("ple.head_offsets")};',
             '    // Matrix formats, then those of the experts.', '    using Mixed = ' + lst('MFmtC', 'MFmt', kinds, MIXED), '    using Dense = List<>;']
    if big: lists += ['    using WideGateUp = ' + lst('MFmtC', 'MFmt', gu, MIXED), '    using WideDown = ' + lst('DownC', 'wide::Down', dn, {20: 'IQ4_NL', 42: 'Q2_0'})]
    else:
      for nm, s in (('GateUp', gu), ('Down', dn)): lists += [f'    using {nm}IQ = ' + lst('FmtC', 'Fmt', s & IQ, FMT), f'    using {nm}K = ' + lst('DFmtC', 'DFmt', s & DENSE, FMT)]
    write(path, name, 'qwen4exp', signature(first), dims, g, lists, window=8, widths=f"{dims['EMBD']}, {g('hyper_connection.low_rank')}, {dims['FF']}" if big else None)
    print(f'{name}: {layers} layers, {len(kinds)} matrix formats, {len(gu)} gate/up and {len(dn)} down expert formats, signature {signature(first)}')


def small(path, name, kv, T, g):
    """A small dense model of the Qwen2 or Qwen3 kind, for the graphics unit inside a processor (engine_xe.hpp)."""
    e, heads = g('embedding_length'), g('attention.head_count'); hd = g('attention.key_length', e // heads); problems = [] if hd == 128 else [f'{hd} values per head, not 128']
    for n, (t, d) in T.items():
        if len(d) == 1 and t == 0 or n == 'token_embd.weight' and 'output.weight' in T: continue
        if len(d) != 2 or d[0] % 256 or d[1] % 16 or t not in (13, 14): problems.append(f'{n}: {FMT.get(t, t)} {d}')
    if g('rope.scaling.type', 'none') != 'none': problems.append('scaled positions')
    if problems: sys.exit('No kernels for:\n  ' + '\n  '.join(problems[:20]))
    write(path, name, kv['general.architecture'], signature(T), dict(VOCAB=T['token_embd.weight'][1][1], EMBD=e, LAYERS=g('block_count'), FF=g('feed_forward_length'), HEADS=heads, KV_HEADS=g('attention.head_count_kv'), HEAD_DIM=hd), g, [], engine='engine_xe.hpp', jit=True, drafts=os.path.getsize(path) < 2e9)
    print(f'{name}: {g("block_count")} layers, signature {signature(T)}')


def write(path, name, arch, sig, dims, g, lists, window=None, engine=None, widths=None, jit=False, drafts=False):
    out = [f'// Generated by tools/make_module.py from {os.path.basename(path)}. Do not edit.', '#pragma once'] + (['#define b4a b4a_guide  // names of its own: as a drafter it is loaded beside another module with the same kernels'] if drafts else []) + ([f'#define B4A_WINDOW {window}  // most tokens per pass'] if window else []) + ([f'#define B4A_Q4_WIDTHS {widths}'] if widths else []) + ([f'#define B4A_ENGINE "{engine}"'] if engine else []) + (['#define B4A_ANY  // runs on the card or on the graphics unit inside the processor'] if jit else []) + ['#include "../../src/module_lists.hpp"', '', 'namespace b4a {', 'struct Config {',
           f'    static constexpr const char *name = "{name}", *arch = "{arch}", *signature = "{sig}";',
           '    static constexpr int ' + ', '.join(f'{k} = {v}' for k, v in dims.items()) + ';',
           f'    static constexpr float ROPE_BASE = {float(g("rope.freq_base", 0))}f, EPS = {g("attention.layer_norm_rms_epsilon"):.9g}f;'] + lists + ['};', '} // namespace b4a', '']
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'modules', name); os.makedirs(root, exist_ok=True)
    open(os.path.join(root, 'config.hpp'), 'w', newline='\n').write('\n'.join(out)); open(os.path.join(root, 'signature.txt'), 'w').write(sig)
    if jit: open(os.path.join(root, 'jit.txt'), 'w').write('The graphics driver compiles these kernels: see build_module.bat.\n')
    if jit and arch in ('qwen2', 'qwen3'): open(os.path.join(root, 'cpu.txt'), 'w').write('build_module.bat makes a second module of this model, for the processor (src/engine_cpu.hpp).\n')


def main():
    path, name = sys.argv[1:3]; mtp = sys.argv[3] if len(sys.argv) > 3 else None
    if not re.fullmatch(r'[a-z0-9][a-z0-9.-]*', name): sys.exit('module names use a-z, 0-9, dot and dash')
    if path.endswith('.strata'): return compact(path, name, mtp) if mtp else strata(path, name)
    kv, T = read_header(path); arch = kv['general.architecture']; g = lambda k, d=None: kv.get(f'{arch}.{k}', d)
    if arch == 'qwen35' and kv.get('prism.hadamard.version') == 1: return ternary(path, name, kv, T, g)
    if arch == 'qwen35': return mixed(path, name, kv, T, g)
    if arch == 'sensenova_loop': return sensenova(path, name, kv, T, g)
    if arch == 'inkling2_loop': return inkling(path, name, kv, T, g)
    if arch == 'nemochonk': return nemochonk(path, name, kv, T, g)
    if arch == 'muse-glimmer': return muse(path, name, kv, T, g)
    if arch == 'deepseek4': return deepseek4(path, name, kv, T, g)
    if arch == 'qwen4exp': return qwen4(path, name, kv, T, g, mtp)
    if arch in ('qwen2', 'qwen3'): return small(path, name, kv, T, g)
    if arch == 'lfm3': return lfm3(path, name, kv, T, g)
    if arch == 'dory2': return dory2(path, name, kv, T, g)
    if arch not in ('qwen35moe', 'qwen3next'): sys.exit(f'{arch}: no engine for this architecture yet (only qwen2, qwen3, lfm3, dory2, qwen35, qwen35moe, qwen3next, qwen4exp, sensenova_loop, inkling2_loop, nemochonk, muse-glimmer and deepseek4)')
    layers = g('block_count') - g('nextn_predict_layers', 0)
    dense, gu, dn, problems = set(), set(), set(), []
    block = lambda n: int(n.split('.')[1]) if n.startswith('blk.') else -1
    extra = {n: v for n, v in read_header(mtp)[1].items() if block(n) == layers} if mtp else {}
    if mtp and not extra: sys.exit(f'{mtp}: no MTP layer {layers}')
    others = extra.get(f'blk.{layers}.ffn_gate_exps.weight', (0, (0, 0, g('expert_count'))))[1][2]  # a pruned model can have a drafter with all experts
    for n, (t, d) in [(n, v) for n, v in T.items() if block(n) < layers] + list(extra.items()):
        if n == 'token_embd.weight': continue
        if '_exps.' in n: (dn if 'down' in n else gu).add(t)
        elif n.endswith('ssm_ba.weight') and t in DENSE: dense.add((t, d[0], d[1] // 2))  # beta and alpha in one: split when loading
        elif len(d) == 2 and t in DENSE: dense.add((t, *d))
        elif t != 0 and not (t == 30 and len(d) == 1): problems.append(f'{n}: {FMT.get(t, t)} {d}')
    problems += [f'experts in {FMT.get(t, t)}' for t in gu | dn if t not in DENSE | IQ]
    if problems: sys.exit('No kernels for:\n  ' + '\n  '.join(problems[:20]))
    sig = signature(T)
    dims = dict(LAYERS=layers, EMBD=g('embedding_length'), VOCAB=T['token_embd.weight'][1][1], HEADS=g('attention.head_count'), KV_HEADS=g('attention.head_count_kv'), HEAD_DIM=g('attention.key_length'),
                ROPE_DIM=g('rope.dimension_count'), ATTN_EVERY=g('full_attention_interval', 4), STATE=g('ssm.state_size'), K_HEADS=g('ssm.group_count'), V_HEADS=g('ssm.time_step_rank'),
                EXPERTS=g('expert_count'), EXPERTS_USED=g('expert_used_count'), FF=g('expert_feed_forward_length'), **({'MTP_EXPERTS': others} if others != g('expert_count') else {}), **({'HEADS_BY_KEY': 1} if arch == 'qwen3next' else {}))
    fmt = lambda t: f'DFmt::{FMT[t]}' if t in DENSE else f'Fmt::{FMT[t]}'
    out = ['    // Every dense matrix kernel this quant uses: format, width, rows.', '    using Dense = List<' + ',\n                       '.join(f'DenseK<DFmt::{FMT[t]}, {k}, {n}>' for t, k, n in sorted(dense)) + '>;',
           '    // Expert kernels: gate and up, then down.']
    for nm, s in (('GateUp', gu), ('Down', dn)):
        out.append(f'    using {nm}IQ = List<' + ', '.join(f'FmtC<{fmt(t)}>' for t in sorted(s & IQ)) + '>;'); out.append(f'    using {nm}K = List<' + ', '.join(f'DFmtC<{fmt(t)}>' for t in sorted(s & DENSE)) + '>;')
    write(path, name, arch, sig, dims, g, out)
    print(f'{name}: {len(dense)} dense kernels, {len(gu)} gate/up and {len(dn)} down expert formats, signature {sig}')


main()
