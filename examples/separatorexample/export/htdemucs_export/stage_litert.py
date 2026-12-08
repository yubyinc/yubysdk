"""LiteRT stage: checkpoint -> htdemucs.tflite (fp16 weights, fp32 I/O), the model the web example runs with LiteRT.js on WebGPU
(gpuOptions.precision 'fp16').
Usage: python stage_litert.py <checkpoint.th> <out.tflite> <calibration song> <verify audio> <seconds>
1. demucs_nhwc.NHWCCore (channels-last layout, 3 output stems, transposed convolutions as 2-tap convolutions + interleave) converted with
   litert_torch, fp16 weights.
2. fp16-safe norms. Some LayerNorm / GroupNorm inputs have |x - mean| in the thousands, so the variance's (x - mean)^2 overflows fp16
   (max 65504) on the GPU. Those norms are rewritten with a power-of-2 scale s (exact in fp16):
       y = d * rsqrt(mean(d*d) + eps)   ->   y = (d*s) * rsqrt(mean((d*s)*(d*s)) + eps*s*s)
   s comes from the largest d*d of each norm on a fixed calibration set that ships with the exporter (never the user's music):
   segments of the calibration song, the song clipped at +24 dB, full-scale noise, a 55 Hz square wave, a sine sweep and DC.
   Norms below 512 are left alone; the scaled ones peak at 16-64 on the calibration set, 1000x below the fp16 limit.
3. Checks the model on the CPU interpreter against the original model's fp32 output (the CPU computes fp16 models in fp32: this
   checks the conversion, not fp16 precision; test fp16 in the browser)."""
import sys, os, math, tempfile, shutil, warnings, numpy as np, torch, flatbuffers
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
C.use_shims()
import demucs_nhwc as nhwc
warnings.filterwarnings('ignore')
torch.set_grad_enabled(False)
ckpt, dst, calib_song, song, seconds = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5])
THRESHOLD, TARGET = 512.0, 64.0

m = C.load_checkpoint(ckpt)
mag0, mix0 = C.model_inputs(m, C.example_wave())
vmag, vmix = C.model_inputs(m, C.read_song(song, [seconds])[0])
ref = C.reference(m, vmag, vmix)
work = tempfile.mkdtemp(prefix='htdemucs_litert_')

# 1. conversion
core = nhwc.NHWCCore(C.three_stems(m), convtr='conv').eval()
out = core(vmag, vmix)
print(f'litert: torch fp32 graph vs original model: freq {C.snr(ref[0], out[0]):.1f} dB, time {C.snr(ref[1], out[1]):.1f} dB', flush=True)
import litert_torch
from litert_torch.generative.quantize import quant_recipes
litert_torch.convert(core, (mag0, mix0), quant_config=quant_recipes.full_fp16_recipe()).export(f'{work}/raw.tflite')
from ai_edge_litert import schema_py_generated as sch
from ai_edge_litert.interpreter import Interpreter


# 2a. calibration set and profile: operator index of every norm square (MUL x, x) -> largest value
def calibration_waves(path):
    L, sr = C.SEGMENT, 44100; t = np.arange(L) / sr; rng = np.random.default_rng(1)
    x, file_sr = __import__('soundfile').read(path, dtype='float32', always_2d=True)
    if file_sr != sr or x.shape[1] != 2: sys.exit(f'{path}: needs 44.1 kHz stereo')
    starts = range(0, len(x) - L + 1, 15 * sr)
    music = [np.ascontiguousarray(x[s:s + L].T) for s in starts]
    if len(music) < 4: sys.exit(f'{path}: needs at least 60 s of audio')
    sq = np.sign(np.sin(2 * np.pi * 55 * t))
    sweep = np.sin(2 * np.pi * 20 * (L / sr) / np.log(1000) * (np.exp(np.log(1000) * t / (L / sr)) - 1))   # 20 Hz - 20 kHz
    synthetic = [np.clip(music[len(music) // 2] * 16, -1, 1), rng.uniform(-1, 1, (2, L)), np.stack([sq, sq]), np.stack([sweep, sweep]),
                 np.stack([0.5 + 0.01 * np.sin(2 * np.pi * 1000 * t)] * 2)]
    return music + synthetic


buf = open(f'{work}/raw.tflite', 'rb').read()
model = sch.ModelT.InitFromObj(sch.Model.GetRootAs(buf, 0)); g = model.subgraphs[0]
code = lambda op: max(model.operatorCodes[op.opcodeIndex].builtinCode, model.operatorCodes[op.opcodeIndex].deprecatedBuiltinCode)
B = sch.BuiltinOperator
squares = [(i, op.outputs[0]) for i, op in enumerate(g.operators) if code(op) == B.MUL and len(op.inputs) == 2 and op.inputs[0] == op.inputs[1]]
it = Interpreter(model_path=f'{work}/raw.tflite', experimental_preserve_all_tensors=True, num_threads=8); it.allocate_tensors()
ins = {len(d['shape']): d['index'] for d in it.get_input_details()}
profile = {i: 0.0 for i, _ in squares}
waves = calibration_waves(calib_song)
for k, w in enumerate(waves):
    mag, mix = C.model_inputs(m, w)
    it.set_tensor(ins[4], mag.numpy()); it.set_tensor(ins[3], mix.numpy()); it.invoke()
    for i, t in squares: profile[i] = max(profile[i], float(it.get_tensor(t).max()))
    print(f'\rlitert: fp16 norm scales {k + 1}/{len(waves)}', end='', flush=True)
del it
print(f'\nlitert: {len(squares)} norm squares, {sum(v > THRESHOLD for v in profile.values())} over {THRESHOLD:g}, largest {max(profile.values()):.0f}', flush=True)


# 2b. rewrite the norms (operator indices refer to the unpatched model: the profile is looked up before any insertion moves them)
def const(value, rank):
    b = sch.BufferT(); b.data = np.frombuffer(np.array([value], np.float32).tobytes(), np.uint8); model.buffers.append(b)
    t = sch.TensorT(); t.shape = [1] * rank; t.type = sch.TensorType.FLOAT32; t.buffer = len(model.buffers) - 1; t.name = f'fp16fix_const_{len(g.tensors)}'.encode()
    g.tensors.append(t); return len(g.tensors) - 1


patched = []
for idx, op in enumerate(list(g.operators)):
    if code(op) != B.MUL or len(op.inputs) != 2 or op.inputs[0] != op.inputs[1]: continue
    mx = profile[idx]
    if mx <= THRESHOLD: continue
    d, sq = op.inputs[0], op.outputs[0]
    users = lambda t: [o for o in g.operators if t in o.inputs]
    mean = users(sq); assert len(mean) == 1 and code(mean[0]) == B.MEAN, idx
    add = users(mean[0].outputs[0]); assert len(add) == 1 and code(add[0]) == B.ADD, idx
    rsq = users(add[0].outputs[0])
    if len(rsq) == 1 and code(rsq[0]) == B.RESHAPE: rsq = users(rsq[0].outputs[0])   # some norms reshape before the rsqrt
    assert len(rsq) == 1 and code(rsq[0]) == B.RSQRT, idx
    final = [o for o in users(d) if o is not op]; assert len(final) == 1 and code(final[0]) == B.MUL and rsq[0].outputs[0] in final[0].inputs, idx
    eps_idx = [t for t in add[0].inputs if t != mean[0].outputs[0]][0]
    eps = float(np.frombuffer(bytes(model.buffers[g.tensors[eps_idx].buffer].data), np.float32)[0])
    s = 2.0 ** -math.ceil(math.log2(math.sqrt(mx / TARGET)))
    rank = len(g.tensors[d].shape)
    ds = sch.TensorT(); ds.shape = list(g.tensors[d].shape); ds.type = sch.TensorType.FLOAT32; ds.buffer = 0; ds.name = f'fp16fix_scaled_{idx}'.encode()
    g.tensors.append(ds); ds_idx = len(g.tensors) - 1
    scale = sch.OperatorT(); scale.opcodeIndex = op.opcodeIndex; scale.inputs = [d, const(s, rank)]; scale.outputs = [ds_idx]
    scale.builtinOptionsType = op.builtinOptionsType; scale.builtinOptions = op.builtinOptions
    g.operators.insert(g.operators.index(op), scale)
    op.inputs = [ds_idx, ds_idx]
    add[0].inputs = [const(eps * s * s, len(g.tensors[eps_idx].shape)) if t == eps_idx else t for t in add[0].inputs]
    final[0].inputs = [ds_idx if t == d else t for t in final[0].inputs]
    patched.append((idx, mx, s))
print(f'litert: {len(patched)} norms scaled by 2^{min(int(math.log2(p[2])) for p in patched)} .. 2^{max(int(math.log2(p[2])) for p in patched)}', flush=True)

# The weights live after the flatbuffer (buffers hold absolute offsets): move that region right after the new flatbuffer, 16-byte aligned.
external = [bb for bb in model.buffers if bb.offset > 1]
first, end = min(bb.offset for bb in external), max(bb.offset + bb.size for bb in external)


def pack():
    b = flatbuffers.Builder(1 << 20); b.Finish(model.Pack(b), file_identifier=b'TFL3'); return bytes(b.Output())


size = len(pack()); start = (size + 15) // 16 * 16
for bb in external: bb.offset = bb.offset - first + start
fb = pack(); assert len(fb) == size, 'flatbuffer size changed between passes'
open(dst, 'wb').write(fb + bytes(start - size) + buf[first:end])
shutil.rmtree(work, ignore_errors=True)
print('litert: saved', dst, flush=True)

# 3. check on the CPU interpreter
it = Interpreter(model_path=dst, num_threads=8); it.allocate_tensors()
ins = {len(d['shape']): d['index'] for d in it.get_input_details()}
it.set_tensor(ins[4], vmag.numpy()); it.set_tensor(ins[3], vmix.numpy()); it.invoke()
o = {len(d['shape']): it.get_tensor(d['index']) for d in it.get_output_details()}
print(f'litert: CPU interpreter vs original model: freq {C.snr(ref[0], o[4]):.1f} dB, time {C.snr(ref[1], o[3]):.1f} dB', flush=True)
