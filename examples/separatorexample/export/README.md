# Use your own Demucs model with the separator examples

If you trained a source separation model with the public [Demucs](https://github.com/facebookresearch/demucs) v4 code, this
exporter turns it into the three model files the Yuby separator examples load. It applies the same optimizations as the models
that ship with Yuby:

| File | Runs on | Used by |
| --- | --- | --- |
| `htdemucs.mlpackage.zip` | macOS and iOS, Core ML on the GPU | `examples/separatorexample/demucscoreml.mm` |
| `htdemucs.onnx.zip` | Windows, ONNX Runtime with DirectML; Linux, ONNX Runtime with CUDA | `examples/separatorexample/demucsonnx.cpp` |
| `htdemucs.tflite.zip` | Web browsers, LiteRT.js on WebGPU | `examples/webdemucs` |

## What the model must be

The examples have a fixed STFT, segment length and stem layout, so the exporter accepts one kind of model:

- a single HTDemucs (Demucs v4), not a bag of models;
- 44.1 kHz stereo, 4096-point FFT;
- 7.8 s segments (39/5 s, the Demucs default for HTDemucs);
- four sources in this order: `drums`, `bass`, `other`, `vocals`;
- every other architecture setting at the value of the public `htdemucs` model (`955717e8`). The training-only settings
  (dropout, learning rate, augmentation, initialization) can be anything.

The exporter checks all of this and names any setting that does not fit.

## Setup

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) on macOS (Apple silicon) or Linux (x86-64). Then run this once:

```sh
./setup.sh
```

This creates two Python 3.12 environments next to the script, `.venv-convert` and `.venv-litert`, about 2 GB together. The Core ML
and ONNX converters need a different PyTorch version from the LiteRT converter, and every package is pinned to the version the
shipped models were made with.

## Export your model

First, turn your training run into a model package with Demucs' own tool. Run this in your Demucs checkout, where `SIG` is the
signature of your experiment:

```sh
python3 -m tools.export SIG        # writes release_models/SIG.th
```

Then convert the package:

```sh
python3 export_htdemucs.py path/to/release_models/SIG.th --out ../
```

This writes the three zips into `examples/separatorexample`, the folder the examples load them from. It replaces the shipped models,
and git can restore them.

| Option | Meaning |
| --- | --- |
| `--out DIR` | Folder for the zips. The default is the current folder. |
| `--formats coreml,onnx,litert` | Makes only some of the files. |
| `--date YYYY-MM-DD` | The date stored in the Core ML model and in the zip timestamps. The default is today. |
| `--verify AUDIO`, `--verify-at SECONDS` | The 44.1 kHz stereo audio and segment used for the accuracy check. The default is `examples/tropical-breeze.mp3` at 60 s. |

A run of all three formats takes about 75 seconds on an Apple silicon Mac.

## What the exporter does

All three models take the same inputs and give the same outputs as the shipped ones. The inputs are the spectrogram
`[1, 4, 2048, 336]` and the waveform `[1, 2, 343980]`. The outputs are the drums, bass and vocals stems, in the frequency domain
`[1, 12, 2048, 336]` and the time domain `[1, 6, 343980]`. The host computes `other` as the residual.

**Common to all formats.** The model is rebuilt without the transposes between its frequency and time branches. Its final layers
produce only the three stems the app uses. Every transposed convolution becomes a 2-tap convolution followed by an interleave,
which gives the same result faster.

**Core ML** (`htdemucs_export/stage_coreml.py`). The model is converted with coremltools to an fp16 ML program for macOS 13 and
iOS 16. Norms are lowered to Core ML's `layer_norm`, and the second norm of each residual branch is computed from its hidden
tensor. The output files are deterministic.

**ONNX** (`htdemucs_export/stage_onnx.py`). The model is exported at opset 17 and converted to fp16. Norms, softmax and small
elementwise ops stay in fp32. Two rewrites are specific to DirectML:

- Each GLU's `Split` becomes two `Slice`s. With graph fusion on, DirectML computed a GLU as `b·σ(b)` instead of `a·σ(b)`.
- Each norm computes `x − mean`, its square and the division in fp32. In fp16 the square overflows on loud passages.

**LiteRT** (`htdemucs_export/stage_litert.py`). The model is converted with litert-torch to a channels-last layout with fp16
weights. WebGPU computes in fp16, and in some norms `(x − mean)²` would exceed the fp16 maximum of 65504. Those norms are rewritten
with a power-of-2 scale, which is exact in fp16:

`y = (d·s) · rsqrt(mean((d·s)²) + eps·s²)`

The exporter sets each scale itself. Your music and the `--verify` audio play no part in it. The scaled norms stay about 1000
times below the fp16 limit, which leaves room for any music.

## The accuracy check

Each stage prints its accuracy on the verification segment as signal-to-noise ratios in dB against the original model computed in
fp32. Higher is better. Typical values for the public model:

| Stage | Frequency / time branch |
| --- | --- |
| Rebuilt model, fp32 (every stage) | 108 / 108 dB or more |
| Core ML on the GPU (macOS only) | 48 / 60 dB |
| ONNX Runtime on the CPU | 67 / 63 dB |
| ONNX with fp16 emulation, as DirectML computes | 48 / 57 dB |
| LiteRT on the CPU interpreter | 87 / 75 dB |

Values far below these, or `-inf`, mean something went wrong. The fp16 accuracy of the LiteRT model can only be measured in a
browser with WebGPU. Use `examples/webdemucs` for that.

## Reproducibility

The same checkpoint and `--date` give the same files. From the public `htdemucs` checkpoint, `955717e8-8726e21a.th`, with
`--date 2026-12-04`, the exporter reproduces the models that ship with Yuby. On macOS (Apple silicon), the files inside the zips
have these MD5 checksums:

| File | MD5 |
| --- | --- |
| `htdemucs.onnx` | `273b9ee7e9649c14fc794deb997b5079` |
| `htdemucs.mlpackage/Data/com.apple.CoreML/weights/weight.bin` | `4765bd2f772384390ccd27b418f8a5cc` |
| `htdemucs.mlpackage/Data/com.apple.CoreML/model.mlmodel` | `128047b6309c8caaaabd3794c8e5235b` |
| `htdemucs.tflite` | `34164008492f457bd9a5cd2fce822e99` |

The exporter prints the MD5 of every file it writes. The zip files themselves can differ between Python builds, because zlib
versions may compress differently. Compare the files inside the zips.

On Linux, setup installs PyTorch's CPU build, whose version string is `2.7.0+cpu`. Core ML records that string in
`model.mlmodel`, so that one file differs from the macOS build. The weights and the program are the same.
