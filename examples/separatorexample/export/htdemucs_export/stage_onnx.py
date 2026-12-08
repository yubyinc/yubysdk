"""ONNX stage: checkpoint -> htdemucs.onnx (opset 17, fp16 weights and activations, fp32 inputs, fp16 outputs), the model the apps'
demucsonnx.cpp runs with ONNX Runtime + DirectML (graph fusion on) on Windows and ONNX Runtime + CUDA on Linux.
Usage: python stage_onnx.py <checkpoint.th> <out.onnx> <verify audio> <seconds>
1. fastdemucs.FastCore exported with torch.onnx (attention with only K transposed, plain norms), folded by ONNX Runtime
   (basic level), converted to fp16 with norms, softmax and small elementwise ops kept in fp32.
2. Every ConvTranspose (kernel 8, stride 4) -> Conv (2 taps, 4x channels) + Reshape / Transpose / Reshape (DirectML: -16%).
3. Every GLU's Split -> two Slices: with graph fusion DirectML computed a GLU as b * sigmoid(b) instead of a * sigmoid(b).
4. Every explicit norm keeps x - mean, the square and the division in fp32: (x - mean)^2 overflowed fp16 on DirectML.
5. Checks the model against the original model's fp32 output: ONNX Runtime CPU, and a CPU emulation of fp16 hardware
   (every op rounded to fp16, as DirectML computes; the CPU itself runs these fp16 ops in fp32 and would hide fp16 problems)."""
import sys, os, collections, tempfile, shutil, numpy as np, torch, onnx, onnxruntime as ort
from onnx import helper, numpy_helper, shape_inference, TensorProto as TP
from onnxconverter_common import float16
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import fastdemucs as fd
torch.set_grad_enabled(False)
ckpt, dst, song, seconds = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])

m = C.load_checkpoint(ckpt)
mag0, mix0 = C.model_inputs(m, C.example_wave())
vmag, vmix = C.model_inputs(m, C.read_song(song, [seconds])[0])
ref = C.reference(m, vmag, vmix)
work = tempfile.mkdtemp(prefix='htdemucs_onnx_')


# 1. export, fold, fp16
def plain_axisnorm(x, axes, eps):
    mean = x.mean(dim=axes, keepdim=True); d = x - mean
    return d * torch.rsqrt((d * d).mean(dim=axes, keepdim=True) + eps)


def attn_forward(self, x, kv=None):  # ONNX MatMul has no transpose flags: only K (small) is transposed, softmax over keys on axis 2
    B, E, N = x.shape
    if self.self_attention: q, k, v = self.qkv(fd.norm_channels(x, self.eps_q)).split(E, dim=1)
    else:
        q = self.q(fd.norm_channels(x, self.eps_q)); k, v = self.kv(fd.norm_channels(kv, self.eps_kv)).split(E, dim=1)
    M = k.shape[-1]
    q, k, v = q.view(B, self.H, self.D, N), k.view(B, self.H, self.D, M), v.view(B, self.H, self.D, M)
    a = torch.matmul(k.transpose(2, 3), q).softmax(dim=2)   # [B, H, M, N]
    return self.out(torch.matmul(v, a).reshape(B, E, N))     # [B, H, D, N]


fd.axisnorm = plain_axisnorm
fd.CFAttention.forward = attn_forward
core = fd.FastCore(C.three_stems(m)).eval()
fd.denormalize_outputs = lambda m_, x, xt, st: (x * st[1] + st[0], xt * st[3] + st[2])
out = core(vmag, vmix)
print(f'onnx: torch fp32 graph vs original model: freq {C.snr(ref[0], out[0]):.1f} dB, time {C.snr(ref[1], out[1]):.1f} dB', flush=True)
torch.onnx.export(core, (mag0, mix0), f'{work}/fp32.onnx', input_names=['spectral_magnitude', 'audio_waveform'], output_names=['freq_output', 'time_output'],
                  opset_version=17, dynamo=False, do_constant_folding=True)
so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
so.optimized_model_filepath = f'{work}/fp32_folded.onnx'
ort.InferenceSession(f'{work}/fp32.onnx', so, providers=['CPUExecutionProvider'])

model = onnx.load(f'{work}/fp32_folded.onnx')
used = {n.domain for n in model.graph.node}
keep = [o for o in model.opset_import if o.domain in used or o.domain == '']
del model.opset_import[:]; model.opset_import.extend(keep)
# every node gets its own copy of shared initializers (a constant shared by an fp16 node and an fp32 node breaks the converter)
inits = {i.name: i for i in model.graph.initializer}
uses = collections.Counter(x for n in model.graph.node for x in n.input if x in inits)
for n in model.graph.node:
    for j, x in enumerate(n.input):
        if x in inits and uses[x] > 1:
            c = onnx.TensorProto(); c.CopyFrom(inits[x]); c.name = f'{x}__{n.name}_{j}'
            model.graph.initializer.append(c); n.input[j] = c.name
used_inits = {x for n in model.graph.node for x in n.input}
for i in [i for i in model.graph.initializer if i.name not in used_inits]: model.graph.initializer.remove(i)
inf = shape_inference.infer_shapes(model)
numel = {}
for v in list(inf.graph.value_info) + list(inf.graph.output) + list(inf.graph.input):
    dims = [d.dim_value for d in v.type.tensor_type.shape.dim]
    if dims and all(d > 0 for d in dims): numel[v.name] = int(np.prod(dims))
ALWAYS = {'ReduceMean', 'ReduceSum', 'Sqrt', 'Reciprocal', 'Softmax', 'InstanceNormalization', 'LayerNormalization', 'Pow'}
SMALL = {'Add', 'Sub', 'Mul', 'Div', 'Neg'}
block = [n.name for n in model.graph.node if n.op_type in ALWAYS or (n.op_type in SMALL and n.output[0] in numel and numel[n.output[0]] <= 65536)]
m16 = float16.convert_float_to_float16(model, keep_io_types=True, node_block_list=block)
g = m16.graph
for o in g.output:   # fp16 outputs: drop the final Cast-to-fp32 nodes
    cast = next(n for n in g.node if n.output[0] == o.name and n.op_type == 'Cast')
    src = cast.input[0]
    for n in g.node: n.output[:] = [o.name if x == src else x for x in n.output]
    g.node.remove(cast)
    o.type.tensor_type.elem_type = TP.FLOAT16
onnx.save(m16, f'{work}/fp16.onnx')

# 2. ConvTranspose -> Conv (2 taps, 4x channels, input padded by 1) + Reshape / Transpose / Reshape
m = onnx.load(f'{work}/fp16.onnx'); g = m.graph
init = {i.name: i for i in g.initializer}
nodes = []
def const(name, arr): g.initializer.append(numpy_helper.from_array(np.asarray(arr), name)); return name
for n in g.node:
    if n.op_type != 'ConvTranspose': nodes.append(n); continue
    a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
    W = numpy_helper.to_array(init[n.input[1]]); b = numpy_helper.to_array(init[n.input[2]])
    Cin, Cout, K = W.shape[:3]; two_d = W.ndim == 4
    assert K == 8 and a['strides'][0] == 4 and not any(a.get('pads', [])) and a.get('group', 1) == 1 and all(d == 1 for d in a.get('dilations', [1]))
    assert 'output_padding' not in a and 'output_shape' not in a and (not two_d or (W.shape[3] == 1 and a['strides'][1] == 1))
    w = np.zeros((Cout * 4, Cin, 2) + ((1,) if two_d else ()), W.dtype)
    for j in range(4):
        w[j::4, :, 0] = np.swapaxes(W[:, :, j + 4], 0, 1)    # tap 0 reads x[m - 1]
        w[j::4, :, 1] = np.swapaxes(W[:, :, j], 0, 1)        # tap 1 reads x[m]
    p = n.name.replace('/ConvTranspose', '/d2s')
    wn, bn = const(p + '/w', w), const(p + '/b', np.repeat(b, 4))
    if two_d:
        nodes += [helper.make_node('Conv', [n.input[0], wn, bn], [p + '/conv'], name=p + '/Conv', kernel_shape=[2, 1], pads=[1, 0, 1, 0], strides=[1, 1]),
                  helper.make_node('Reshape', [p + '/conv', const(p + '/s1', np.array([Cout, 4, 0, 0], np.int64))], [p + '/r1'], name=p + '/Reshape1'),
                  helper.make_node('Transpose', [p + '/r1'], [p + '/t'], name=p + '/Transpose', perm=[0, 2, 1, 3]),
                  helper.make_node('Reshape', [p + '/t', const(p + '/s2', np.array([1, Cout, -1, 0], np.int64))], [n.output[0]], name=p + '/Reshape2')]
    else:
        nodes += [helper.make_node('Conv', [n.input[0], wn, bn], [p + '/conv'], name=p + '/Conv', kernel_shape=[2], pads=[1, 1], strides=[1]),
                  helper.make_node('Reshape', [p + '/conv', const(p + '/s1', np.array([Cout, 4, 0], np.int64))], [p + '/r1'], name=p + '/Reshape1'),
                  helper.make_node('Transpose', [p + '/r1'], [p + '/t'], name=p + '/Transpose', perm=[0, 2, 1]),
                  helper.make_node('Reshape', [p + '/t', const(p + '/s2', np.array([1, Cout, -1], np.int64))], [n.output[0]], name=p + '/Reshape2')]
used = set(i for nd in nodes for i in nd.input)
for name in [i.name for i in g.initializer if i.name not in used]:   # the old ConvTranspose weights
    g.initializer.remove(next(i for i in g.initializer if i.name == name))
del g.node[:]; g.node.extend(nodes)
onnx.checker.check_model(m); m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
onnx.save(m, f'{work}/noconvtr.onnx')


# 3. GLU: Split(axis 1) -> a, b; Mul(a, Sigmoid(b))  ->  a = Slice(x, 0:C), b = Slice(x, C:2C)
def rewrite_glu(m):
    m = onnx.ModelProto.FromString(m.SerializeToString())
    g = m.graph; nodes = list(g.node)
    shape = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(g.value_info) + list(g.input)}
    users = {}
    for n in nodes:
        for t in n.input: users.setdefault(t, []).append(n)
    const = {}
    def c(vals):
        k = tuple(vals)
        if k not in const:
            name = f'glufix_{"_".join(map(str, vals))}'; const[k] = name
            g.initializer.append(numpy_helper.from_array(np.array(vals, np.int64), name))
        return const[k]
    drop, out, count = set(), [], 0
    for n in nodes:
        if id(n) in drop: continue
        u0, u1 = users.get(n.output[0], []) if n.output else [], users.get(n.output[1], []) if len(n.output) > 1 else []
        axis = next((helper.get_attribute_value(a) for a in n.attribute if a.name == 'axis'), 0)
        glu = (n.op_type == 'Split' and len(n.output) == 2 and len(n.input) == 1 and axis == 1 and len(u0) == 1 and len(u1) == 1
               and u1[0].op_type == 'Sigmoid' and u0[0].op_type == 'Mul' and users.get(u1[0].output[0], [None])[0] is u0[0])
        if not glu: out.append(n); continue
        sig, mul = u1[0], u0[0]; x, a, b, s, y = n.input[0], n.output[0], n.output[1], sig.output[0], mul.output[0]
        C_ = shape[x][1] // 2; p = n.name; count += 1
        sl = lambda name, src, dst, lo, hi: helper.make_node('Slice', [src, c([lo]), c([hi]), c([1])], [dst], name=name)
        out += [sl(p + '_a', x, a, 0, C_), sl(p + '_b', x, b, C_, 2 * C_), sig, helper.make_node('Mul', [a, s], [y], name=mul.name)]
        drop.update((id(sig), id(mul)))
    del g.node[:]; g.node.extend(out)
    return m, count


m, nglu = rewrite_glu(onnx.shape_inference.infer_shapes(onnx.load(f'{work}/noconvtr.onnx')))
onnx.save(m, f'{work}/glu.onnx')


# 4. norms: xf = Cast(x, f32); mean = ReduceMean(xf); d = Sub(x, Cast(mean, f16)); Mul(d, d) ... Div(d, Cast(std, f16))
#    -> d32 = Sub(xf, mean); Mul(d32, d32) ... std (f32); y = Cast(Div(d32, std), f16)
def rewrite_norms(m):
    m = onnx.ModelProto.FromString(m.SerializeToString()); g = m.graph; nodes = list(g.node)
    prod = {o: n for n in nodes for o in n.output}; users = {}
    for n in nodes:
        for t in dict.fromkeys(n.input): users.setdefault(t, []).append(n)
    outs = {o.name for o in g.output}
    only = lambda t, n: len(users.get(t, [])) == 1 and users[t][0] is n and t not in outs
    to = lambda n: next((helper.get_attribute_value(a) for a in n.attribute if a.name == 'to'), None)
    repl, drop, count = {}, set(), 0
    for s in nodes:
        if s.op_type != 'Sub': continue
        m16 = prod.get(s.input[1]); r1 = prod.get(m16.input[0]) if m16 is not None and m16.op_type == 'Cast' and to(m16) == TP.FLOAT16 else None
        c0 = prod.get(r1.input[0]) if r1 is not None and r1.op_type == 'ReduceMean' else None
        if c0 is None or c0.op_type != 'Cast' or to(c0) != TP.FLOAT or c0.input[0] != s.input[0]: continue
        us = users.get(s.output[0], [])
        mul = next((u for u in us if u.op_type == 'Mul' and u.input[0] == u.input[1] == s.output[0]), None)
        div = next((u for u in us if u.op_type == 'Div' and u.input[0] == s.output[0]), None)
        if mul is None or div is None or len(us) != 2: continue
        c1 = users[mul.output[0]][0] if only(mul.output[0], users[mul.output[0]][0]) else None
        if c1 is None or c1.op_type != 'Cast' or to(c1) != TP.FLOAT: continue
        c2 = prod.get(div.input[1])
        if c2 is None or c2.op_type != 'Cast' or to(c2) != TP.FLOAT16 or not only(c2.output[0], div) or not only(m16.output[0], s): continue
        d32 = s.output[0] + '_f32'; y32 = div.output[0] + '_f32'; count += 1
        repl[id(s)] = [helper.make_node('Sub', [c0.output[0], r1.output[0]], [d32], name=s.name)]
        repl[id(mul)] = [helper.make_node('Mul', [d32, d32], [c1.output[0]], name=mul.name)]
        repl[id(div)] = [helper.make_node('Div', [d32, c2.input[0]], [y32], name=div.name),
                         helper.make_node('Cast', [y32], [div.output[0]], name=div.name + '_cast16', to=TP.FLOAT16)]
        drop.update((id(m16), id(c1), id(c2)))
    new = []
    for n in nodes:
        if id(n) in drop: continue
        new.extend(repl.get(id(n), [n]))
    del g.node[:]; g.node.extend(new)
    return m, count


m, nnorm = rewrite_norms(onnx.load(f'{work}/glu.onnx'))
onnx.save(m, dst)
shutil.rmtree(work, ignore_errors=True)
print(f'onnx: saved {dst} ({nglu} GLUs, {nnorm} norms rewritten)', flush=True)


# 5. checks
feeds = {'spectral_magnitude': vmag.numpy(), 'audio_waveform': vmix.numpy()}
o = ort.InferenceSession(dst, providers=['CPUExecutionProvider']).run(['freq_output', 'time_output'], feeds)
print(f'onnx: ONNX Runtime CPU vs original model: freq {C.snr(ref[0], o[0]):.1f} dB, time {C.snr(ref[1], o[1]):.1f} dB', flush=True)
em = onnx.shape_inference.infer_shapes(onnx.load(dst)); g = em.graph
info = {v.name: v for v in list(g.value_info) + list(g.input) + list(g.output)}
et = {k: v.type.tensor_type.elem_type for k, v in info.items()}; et.update({i.name: i.data_type for i in g.initializer})
new, made = [], set()
for n in g.node:
    if n.op_type in ('Reshape', 'Transpose', 'Slice', 'Split', 'Pad', 'Cast'): new.append(n); continue
    post = []
    for j, t in enumerate(n.input):
        if t and et.get(t) == TP.FLOAT16:
            if t + '__f32' not in made: new.append(helper.make_node('Cast', [t], [t + '__f32'], to=TP.FLOAT)); made.add(t + '__f32')
            n.input[j] = t + '__f32'
    for j, y in enumerate(n.output):
        if et.get(y) == TP.FLOAT16: n.output[j] = y + '__f32o'; post.append(helper.make_node('Cast', [y + '__f32o'], [y], to=TP.FLOAT16))
    new.append(n); new.extend(post)
del g.node[:]; g.node.extend(new)
o = ort.InferenceSession(em.SerializeToString(), providers=['CPUExecutionProvider']).run(['freq_output', 'time_output'], feeds)
print(f'onnx: fp16 emulation (like DirectML) vs original model: freq {C.snr(ref[0], o[0]):.1f} dB, time {C.snr(ref[1], o[1]):.1f} dB', flush=True)
