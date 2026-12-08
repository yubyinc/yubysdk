"""Shared by the export stages: checkpoint loading and validation, the 3-stem slicing, example and verification inputs."""
import copy, fractions, inspect, os, sys
import numpy as np, torch, torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
SEGMENT, BINS, FRAMES = 343980, 2048, 336          # 7.8 s at 44.1 kHz; the apps' STFT: 4096-point FFT, hop 1024
SOURCES = ['drums', 'bass', 'other', 'vocals']
KEEP = [0, 1, 3]                                    # the models output drums, bass, vocals; 'other' is the residual on the host
FI = [4 * s + c for s in KEEP for c in range(4)]
TI = [2 * s + c for s in KEEP for c in range(2)]

# Architecture settings the apps and the exporters depend on: those of the public htdemucs (955717e8-8726e21a.th).
# Settings that only matter for training (dropout, learning rate, initialization, augmentation) are not checked.
REQUIRED = {'audio_channels': 2, 'samplerate': 44100, 'channels': 48, 'channels_time': None, 'growth': 2, 'nfft': 4096,
            'wiener_iters': 0, 'end_iters': 0, 'wiener_residual': False, 'cac': True, 'depth': 4, 'rewrite': True,
            'multi_freqs_depth': 3, 'freq_emb': 0.2, 'emb_scale': 10, 'emb_smooth': True, 'kernel_size': 8, 'stride': 4,
            'time_stride': 2, 'context': 1, 'context_enc': 0, 'norm_starts': 4, 'norm_groups': 4, 'dconv_mode': 3,
            'dconv_depth': 2, 'dconv_comp': 8, 'bottom_channels': 512, 't_layers': 5, 't_emb': 'sin', 't_hidden_scale': 4.0,
            't_heads': 8, 't_max_positions': 10000, 't_norm_in': True, 't_norm_in_group': False, 't_group_norm': False,
            't_norm_first': True, 't_norm_out': True, 't_max_period': 10000.0, 't_layer_scale': True, 't_gelu': True,
            't_weight_pos_embed': 1.0, 't_sparse_self_attn': False, 't_sparse_cross_attn': False, 't_cross_first': False}


def use_shims():
    """demucs imports dora and openunmix at module level; the LiteRT environment has small stand-ins instead (unused at inference)."""
    sys.path.insert(0, os.path.join(HERE, 'shims'))


def load_checkpoint(path):
    """Loads a Demucs v4 model package (as written by Demucs' tools/export.py: klass, args, kwargs, state) and checks that it is
    a single HTDemucs with the architecture the apps expect. Returns the model (fp32, eval mode)."""
    from demucs.htdemucs import HTDemucs
    safe = [HTDemucs, fractions.Fraction, np._core.multiarray.scalar, (np._core.multiarray.scalar, 'numpy.core.multiarray.scalar'), np.dtype] + \
           [type(np.dtype(t)) for t in ('float64', 'float32', 'float16', 'int64', 'int32', 'bool')]
    try:
        with torch.serialization.safe_globals(safe):
            pkg = torch.load(path, map_location='cpu', weights_only=True)
    except Exception as e:
        sys.exit(f'{path}: not a Demucs model package that can be loaded safely ({str(e)[:300]})')
    if not isinstance(pkg, dict) or not {'klass', 'args', 'kwargs', 'state'} <= set(pkg):
        sys.exit(f'{path}: not a Demucs model package (export the trained model with Demucs\' tools/export.py)')
    if pkg['klass'] is not HTDemucs:
        sys.exit(f'{path}: the model is {getattr(pkg["klass"], "__name__", pkg["klass"])}, only HTDemucs (Demucs v4) is supported')
    kw = dict(pkg['kwargs'])
    if pkg['args']: sys.exit(f'{path}: positional constructor arguments are not supported')
    defaults = {k: p.default for k, p in inspect.signature(HTDemucs).parameters.items()}
    value = lambda k: kw[k] if k in kw else defaults.get(k)
    problems = [f'{k} = {value(k)!r}, needs {v!r}' for k, v in REQUIRED.items() if value(k) != v]
    if list(kw.get('sources', [])) != SOURCES: problems.append(f'sources = {kw.get("sources")}, needs {SOURCES}')
    if value('multi_freqs') not in (None, []): problems.append(f'multi_freqs = {value("multi_freqs")!r}, needs none')
    model = HTDemucs(**kw)
    segment = int(fractions.Fraction(model.segment) * model.samplerate) if model.use_train_segment else None
    if segment != SEGMENT: problems.append(f'segment = {model.segment} s ({segment} samples), needs 39/5 s ({SEGMENT} samples)')
    if problems:
        sys.exit(f'{path}: this model does not fit the apps:\n  ' + '\n  '.join(problems))
    try:
        model.load_state_dict(pkg['state'])
    except Exception as e:
        sys.exit(f'{path}: the weights do not fit the model ({str(e)[:300]})')
    return model.float().eval()


def slice_out(conv, idx):
    conv.weight = nn.Parameter(conv.weight.data[:, idx].clone()); conv.bias = nn.Parameter(conv.bias.data[idx].clone()); conv.out_channels = len(idx)


def three_stems(model, freq=True, time=True):
    """Copy of the model whose final layers only produce drums, bass and vocals."""
    m3 = copy.deepcopy(model)
    if time: slice_out(m3.tdecoder[-1].conv_tr, TI)
    if freq: slice_out(m3.decoder[-1].conv_tr, FI)
    return m3


def model_inputs(model, wave):
    """[2, SEGMENT] float waveform -> the models' inputs (spectral_magnitude [1, 4, 2048, 336], audio_waveform [1, 2, SEGMENT]),
    computed with HTDemucs' own STFT."""
    mix = torch.from_numpy(np.ascontiguousarray(wave, dtype=np.float32))[None]
    with torch.no_grad(): mag = model._magnitude(model._spec(mix))
    return mag.contiguous(), mix


def example_wave():
    """Deterministic stand-in audio for tracing (the exported graphs do not depend on the input values)."""
    rng = np.random.default_rng(20261204); t = np.arange(SEGMENT) / 44100
    tones = sum(np.sin(2 * np.pi * f * t + p) / (k + 1) for k, (f, p) in enumerate(zip((55, 110, 220, 440, 880, 1760), rng.uniform(0, 6.28, 6))))
    return (0.15 * tones + 0.05 * rng.standard_normal((2, SEGMENT))).astype(np.float32)


def read_song(path, seconds):
    """Stereo 44.1 kHz segments starting at the given times, from an audio file (decoded with soundfile)."""
    import soundfile as sf
    x, sr = sf.read(path, dtype='float32', always_2d=True)
    if sr != 44100 or x.shape[1] != 2: sys.exit(f'{path}: needs 44.1 kHz stereo')
    return [np.ascontiguousarray(x[int(s * sr):int(s * sr) + SEGMENT].T) for s in seconds if int(s * sr) + SEGMENT <= len(x)]


def reference(model, mag, mix):
    """Exact fp32 output of the original model's modules (fastdemucs.Core), 3 stems: (freq [1, 12, 2048, 336], time [1, 6, SEGMENT])."""
    import fastdemucs as fd
    with torch.no_grad(): f, t = fd.Core(model).eval()(mag, mix)
    return f[:, FI].numpy(), t[:, TI].numpy()


def snr(ref, x):
    ref, x = np.asarray(ref, np.float64), np.asarray(x, np.float64)
    if not np.all(np.isfinite(x)): return float('-inf')
    e = np.sum((ref - x) ** 2)
    return 200.0 if e == 0 else 10 * np.log10(np.sum(ref ** 2) / e)
