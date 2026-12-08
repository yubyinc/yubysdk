"""Core ML stage: checkpoint -> htdemucs.mlpackage (ML program, fp16, macOS 13 / iOS 16), the model the apps' demucscoreml.mm runs.
Usage: python stage_coreml.py <checkpoint.th> <out.mlpackage> <date YYYY-MM-DD> <verify audio> <seconds>
1. fastdemucs.FastCore (transpose-free layout, second DConv norm from the hidden tensor, 3 output stems), traced and converted
   with coremltools (GroupNorm / axisnorm as MIL layer_norm, mlnorms.py).
2. Every conv_transpose (kernel 8, stride 4) -> 2-tap convolution to 4x channels + depth-to-space (GPU: 86.5 -> 71 ms per segment).
3. Deterministic files: conversion date from the command line, protobuf written with sorted map keys.
4. Checks the model against the original model's fp32 output (Core ML GPU, macOS only)."""
import sys, os, shutil, tempfile, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import fastdemucs as fd
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.frontend.milproto.load import load as mil_load
from coremltools.converters.mil.mil.passes.pass_registry import PASS_REGISTRY
from coremltools.proto import Model_pb2
import mlnorms  # noqa: F401  (registers the layer_norm lowerings)
import coremltools.converters.mil.frontend.torch.ops as torch_ops
torch.set_grad_enabled(False)


def _cast(context, node, dtype, dtype_name):
    """coremltools 9.0's int() / bool() conversion with one fix: NumPy 2.5 refuses int() of a 1-element 1-D array (.item() instead)."""
    x = torch_ops._get_inputs(context, node, expected=1)[0]
    if not (len(x.shape) == 0 or np.all([d == 1 for d in x.shape])):
        raise ValueError("input to cast must be either a scalar or a length 1 tensor")
    if x.can_be_folded_to_const():
        res = x if isinstance(x.val, dtype) else mb.const(val=dtype(np.asarray(x.val).item()), name=node.name)
    elif len(x.shape) > 0:
        res = mb.cast(x=mb.squeeze(x=x, name=node.name + "_item"), dtype=dtype_name, name=node.name)
    else:
        res = mb.cast(x=x, dtype=dtype_name, name=node.name)
    context.add(res, node.name)


torch_ops._cast = _cast
ckpt, dst, date, song, seconds = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5])

m = C.load_checkpoint(ckpt)
mag0, mix0 = C.model_inputs(m, C.example_wave())
vmag, vmix = C.model_inputs(m, C.read_song(song, [seconds])[0])
ref = C.reference(m, vmag, vmix)

# 1. conversion (the frequency branch keeps 16 output channels and slices the 12 kept ones after denormalization)
m3 = C.three_stems(m, freq=False)
core = fd.use_fast_norm2_time(fd.use_fast_norm2(fd.FastCore(m3).eval()))
fd.denormalize_outputs = lambda m_, x, xt, st: ((x * st[1] + st[0])[:, C.FI], xt * st[3] + st[2])
out = core(vmag, vmix)
print(f'coreml: torch fp32 graph vs original model: freq {C.snr(ref[0], out[0]):.1f} dB, time {C.snr(ref[1], out[1]):.1f} dB', flush=True)
traced = torch.jit.trace(core, (mag0, mix0), check_trace=False)
work = tempfile.mkdtemp(prefix='htdemucs_coreml_')
ml = ct.convert(traced, inputs=[ct.TensorType(name='spectral_magnitude', shape=mag0.shape), ct.TensorType(name='audio_waveform', shape=mix0.shape)],
                outputs=[ct.TensorType(name='freq_output'), ct.TensorType(name='time_output')], convert_to='mlprogram',
                compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.macOS13, skip_model_load=True)
ml.short_description = 'HTDemucs (drums, bass, vocals; other = residual), optimized layout'
ml.save(f'{work}/converted.mlpackage')

# 2. conv_transpose -> convolution + depth-to-space. Full transposed output, t = 4m + j (j < 4, m <= L):
# out[4m + j] = W[..., j] x[m] + W[..., j + 4] x[m - 1] + b = a 2-tap convolution over x padded by one zero on both sides with
# 4 * Cout output channels (channel o * 4 + j), then (Cout, 4, L + 1) -> (Cout, L + 1, 4) -> 4 (L + 1).
orig = ct.models.MLModel(f'{work}/converted.mlpackage', skip_model_load=True); spec = orig.get_spec()
prog = mil_load(spec, spec.specificationVersion, orig.weights_dir); f = prog.functions['main']
for op in [o for o in f.operations if o.op_type == 'conv_transpose']:
    W = op.weight.val; b = op.bias.val if op.bias is not None else np.zeros(W.shape[1], W.dtype)
    x = op.x; Cin, Cout, K = W.shape[0], W.shape[1], W.shape[2]; two_d = W.ndim == 4
    assert K == 8 and tuple(op.strides.val) == ((4, 1) if two_d else (4,)) and not np.any(op.pad.val) and op.groups.val == 1
    assert (not two_d or W.shape[3] == 1) and np.all(op.dilations.val == 1)
    L = x.shape[2]; out_shape = tuple(op.outputs[0].shape); assert out_shape[2] == 4 * L + 4, out_shape
    w = np.zeros((Cout * 4, Cin, 2) + ((1,) if two_d else ()), W.dtype)
    for j in range(4):
        w[j::4, :, 0] = W[:, :, j + 4].transpose(1, 0, *range(2, W.ndim - 1))    # tap 0 reads x[m - 1]
        w[j::4, :, 1] = W[:, :, j].transpose(1, 0, *range(2, W.ndim - 1))        # tap 1 reads x[m]
    n = op.outputs[0].name
    with f:
        if two_d:
            T = x.shape[3]
            y = mb.conv(x=x, weight=w, bias=np.repeat(b, 4), pad_type='custom', pad=[1, 1, 0, 0], strides=[1, 1], before_op=op, name=n + '_c')
            y = mb.reshape(x=y, shape=[Cout, 4, L + 1, T], before_op=op, name=n + '_r1')
            y = mb.transpose(x=y, perm=[0, 2, 1, 3], before_op=op, name=n + '_t')
            y = mb.reshape(x=y, shape=[1, Cout, 4 * (L + 1), T], before_op=op, name=n + '_d2s')
        else:
            y = mb.conv(x=x, weight=w, bias=np.repeat(b, 4), pad_type='custom', pad=[1, 1], strides=[1], before_op=op, name=n + '_c')
            y = mb.reshape(x=y, shape=[Cout, 4, L + 1], before_op=op, name=n + '_r1')
            y = mb.transpose(x=y, perm=[0, 2, 1], before_op=op, name=n + '_t')
            y = mb.reshape(x=y, shape=[1, Cout, 4 * (L + 1)], before_op=op, name=n + '_d2s')
    assert tuple(y.shape) == out_shape
    f.replace_uses_of_var_after_op(anchor_op=op, old_var=op.outputs[0], new_var=y)
    f.remove_ops([op])
PASS_REGISTRY['common::dead_code_elimination'](prog)
ml = ct.convert(prog, convert_to='mlprogram', minimum_deployment_target=ct.target.iOS16, pass_pipeline=ct.PassPipeline.EMPTY)
s = ml.get_spec(); s.description.metadata.CopyFrom(spec.description.metadata)
for a, b_ in ((s.description.input, spec.description.input), (s.description.output, spec.description.output)):
    for d, o in zip(a, b_): assert d.name == o.name; d.shortDescription = o.shortDescription
ml = ct.models.MLModel(s, weights_dir=ml.weights_dir, skip_model_load=True)
if os.path.exists(dst): shutil.rmtree(dst)
ml.save(dst)

# 3. deterministic model.mlmodel: fixed conversion date, map keys sorted (Manifest.json is rewritten by the packer)
p = os.path.join(dst, 'Data', 'com.apple.CoreML', 'model.mlmodel')
spec = Model_pb2.Model(); spec.ParseFromString(open(p, 'rb').read())
spec.description.metadata.userDefined['com.github.apple.coremltools.conversion_date'] = date
open(p, 'wb').write(spec.SerializeToString(deterministic=True))
shutil.rmtree(work, ignore_errors=True)
print('coreml: saved', dst, flush=True)

# 4. check on the GPU (Core ML runs on macOS only)
if sys.platform == 'darwin':
    model = ct.models.MLModel(dst, compute_units=ct.ComputeUnit.CPU_AND_GPU)
    o = model.predict({'spectral_magnitude': vmag.numpy(), 'audio_waveform': vmix.numpy()})
    print(f'coreml: Core ML GPU (fp16) vs original model: freq {C.snr(ref[0], o["freq_output"]):.1f} dB, time {C.snr(ref[1], o["time_output"]):.1f} dB', flush=True)
else:
    print('coreml: not checked (Core ML runs on macOS only)')
