//@ts-check
// HTDemucs stem separation for the Yuby Player, running the LiteRT model on WebGPU.
// This is a JavaScript port of ../separatorexample/demucs.cpp: the same STFT/iSTFT framing, windows, overlap and output layout.
// The FFTs use Yuby's fftReal (WebAssembly), the neural network runs in LiteRT.js with the WebGPU accelerator.
import { loadLiteRt, loadAndCompile, getWebGpuDevice, Tensor } from './litert/core/index.js';
import { Yuby } from '../../wasm/yuby.js';

export const fftSize = 4096, fftSizeLog = 12, hopSize = 1024, numBins = 2048, numFrames = 336, segmentLength = 343980, sampleRate = 44100, overlap = 0.0625;
const specPadLeft = hopSize / 2 * 3, specPadRight = specPadLeft + numFrames * hopSize - segmentLength;
const channelSize = numBins * numFrames, stftSignalCount = segmentLength + specPadLeft + specPadRight, stftTotalFrames = (stftSignalCount - fftSize) / hopSize + 1, totalFrames = numFrames + 4;
export const processStride = Math.trunc(segmentLength * (1.0 - overlap)), processOverlap = segmentLength - processStride;
export const chunkDurationMs = 1000.0 * segmentLength / sampleRate;
// The model outputs drums, bass and vocals ("other" is the residual). Yuby's stem channel order is: 0 vocals, 1 drums, 2 bass, 3 other.
const stemToYubyChannel = [ 1, 2, 0, 3 ];

// Counts the WebGPU work LiteRT records, to prove that the whole graph runs on the GPU (no CPU fallback).
const gpuCounters = { dispatches: 0, submits: 0, lastSubmit: 0 };
function installWebGPUCounters() {
    const hook = (/**@type {any}*/cls, /**@type {string}*/name, /**@type {function}*/fn) => {
        const old = cls.prototype[name];
        cls.prototype[name] = function(/**@type {any[]}*/...args) { fn(); return old.apply(this, args); };
    };
    hook(GPUComputePassEncoder, 'dispatchWorkgroups', () => gpuCounters.dispatches++);
    hook(GPUComputePassEncoder, 'dispatchWorkgroupsIndirect', () => gpuCounters.dispatches++);
    hook(GPUQueue, 'submit', () => { gpuCounters.submits++; gpuCounters.lastSubmit = performance.now(); });
}

// LiteRT.js loads its Emscripten glue with importScripts() in workers, which module workers don't have. Load it synchronously instead.
function allowClassicScriptsInModuleWorker(/**@type {string}*/wasmDirectory) {
    if (typeof document !== 'undefined') return;
    /**@type {any}*/(self).importScripts = (/**@type {string[]}*/...urls) => {
        for (const url of urls) {
            const xhr = new XMLHttpRequest();
            xhr.open('GET', url, false);
            xhr.send();
            if (xhr.status !== 200) throw new Error(`Can't load ${url}: HTTP ${xhr.status}`);
            (0, eval)(xhr.responseText + '\n//# sourceURL=' + url);
        }
    };
    /**@type {any}*/(self).Module = { locateFile: (/**@type {string}*/path) => new URL(path, wasmDirectory).href }; // the .wasm is next to the .js, not next to this worker
}

// Gets one file out of a zip archive (stored or deflated).
export async function unzip(/**@type {ArrayBuffer}*/zip, /**@type {string}*/name) {
    const v = new DataView(zip);
    let eocd = -1;
    for (let i = zip.byteLength - 22; i >= Math.max(0, zip.byteLength - 65557); i--) if (v.getUint32(i, true) === 0x06054b50) { eocd = i; break; }
    if (eocd < 0) throw new Error('Not a zip file.');
    for (let n = 0, count = v.getUint16(eocd + 10, true), p = v.getUint32(eocd + 16, true); n < count; n++) {
        const method = v.getUint16(p + 10, true), compressedSize = v.getUint32(p + 20, true), nameLength = v.getUint16(p + 28, true), local = v.getUint32(p + 42, true);
        if (new TextDecoder().decode(new Uint8Array(zip, p + 46, nameLength)) === name) {
            const data = new Uint8Array(zip, local + 30 + v.getUint16(local + 26, true) + v.getUint16(local + 28, true), compressedSize);
            if (method === 0) return data;
            if (method !== 8) throw new Error('Unsupported zip compression method ' + method);
            return new Uint8Array(await new Response(new Blob([ data ]).stream().pipeThrough(new DecompressionStream('deflate-raw'))).arrayBuffer());
        }
        p += 46 + nameLength + v.getUint16(p + 30, true) + v.getUint16(p + 32, true);
    }
    throw new Error(name + ' not found in the zip file.');
}

/**
 * @typedef {{ stftMs: number, modelMs: number, runCallMs: number, encodeMs: number, istftMs: number, totalMs: number, speed: number, dispatches: number, submits: number }} SegmentTiming
 */

// The shared part: the model, the FFT workspace and the result buffer. Processes one segment at a time.
export class DemucsModel {
    /**@type {any} */#model;
    /**@type {Yuby} */yuby;
    /**@type {number} */#spectralIndex = 0;
    /**@type {number} */#freqIndex = 0;
    /**@type {number} */#timeIndex = 1;
    /**@type {number} */#rpPtr = 0;
    /**@type {number} */#ipPtr = 0;
    #fwdWindow = new Float32Array(fftSize);
    #rewWindow = new Float32Array(fftSize);
    #padded = new Float32Array(stftSignalCount);
    #spectral = new Float32Array(4 * channelSize);
    #waveform = new Float32Array(2 * segmentLength);
    result = new Float32Array(8 * segmentLength); // 4 stems * stereo, planar: stem0 left, stem0 right, stem1 left...
    prevOverlapGain = new Float32Array(processOverlap);
    curOverlapGain = new Float32Array(processOverlap);
    gpuInfo = {};

    static async create(/**@type {Uint8Array} */tflite, /**@type {'fp16'|'fp32'} */precision, /**@type {(text: string) => void} */status) {
        const m = new DemucsModel();
        await m.#init(tflite, precision, status);
        return m;
    }

    async #init(/**@type {Uint8Array} */tflite, /**@type {'fp16'|'fp32'} */precision, /**@type {(text: string) => void} */status) {
        if (!navigator.gpu) throw new Error('WebGPU is not available in this browser.');
        installWebGPUCounters();
        const wasmDirectory = new URL('./litert/core/wasm/', import.meta.url).href;
        allowClassicScriptsInModuleWorker(wasmDirectory);
        status('Loading LiteRT.js...');
        await loadLiteRt(wasmDirectory);
        const device = /**@type {GPUDevice|null} */(getWebGpuDevice());
        if (!device) throw new Error('LiteRT could not create a WebGPU device.');
        const info = /**@type {any}*/(device).adapterInfo ?? {};
        this.gpuInfo = { vendor: info.vendor ?? '', architecture: info.architecture ?? '', description: info.description ?? '', isFallbackAdapter: !!info.isFallbackAdapter, features: [ ...device.features ] };

        status(`Compiling the model for WebGPU (${precision})...`);
        this.#model = await loadAndCompile(tflite, { accelerator: 'webgpu', gpuOptions: { precision } });
        const inputs = this.#model.getInputDetails(), outputs = this.#model.getOutputDetails();
        this.#spectralIndex = inputs.findIndex((/**@type {any}*/d) => d.shape.length === 4);
        this.#freqIndex = outputs.findIndex((/**@type {any}*/d) => d.shape.length === 4);
        this.#timeIndex = outputs.findIndex((/**@type {any}*/d) => d.shape.length === 3);
        if ((inputs.length !== 2) || (this.#spectralIndex < 0) || (this.#freqIndex < 0) || (this.#timeIndex < 0)) throw new Error('Unexpected model inputs/outputs.');

        // Yuby (non-shared memory instance) provides the FFT and the resampler.
        this.yuby = await Yuby.load(new URL('../../wasm/', import.meta.url).href);
        this.yuby.call.YubyInit(0, 0, 0); // three zeros allow for time-limited internal development use only --- visit yuby.com to get a license
        this.#rpPtr = this.yuby.call.malloc32(fftSize / 2 * 4);
        this.#ipPtr = this.yuby.call.malloc32(fftSize / 2 * 4);

        for (let n = 0; n < fftSize; n++) this.#rewWindow[n] = 0.5 * (1.0 - Math.cos(2.0 * Math.PI * n / fftSize));
        const fwdScale = 0.5 / Math.sqrt(fftSize), rewScale = 2.0 * Math.sqrt(fftSize) / (3.0 * fftSize); // torch.stft(normalized=True) and the inverse spectrum scaling
        for (let n = 0; n < fftSize; n++) {
            const v = this.#rewWindow[n];
            this.#fwdWindow[n] = v * fwdScale;
            this.#rewWindow[n] = v * rewScale;
        }
        const half = segmentLength / 2, segmentWeight = new Float32Array(segmentLength);
        for (let n = 0; n < half; n++) segmentWeight[n] = (n + 1) / half;
        for (let n = half; n < segmentLength; n++) segmentWeight[n] = (segmentLength - n) / half;
        for (let n = 0; n < processOverlap; n++) {
            const prev = segmentWeight[processStride + n], cur = segmentWeight[n], sum = prev + cur;
            this.prevOverlapGain[n] = sum > 1e-8 ? (prev / sum) * 32767.0 : 0;
            this.curOverlapGain[n] = sum > 1e-8 ? (cur / sum) * 32767.0 : 0;
        }
    }

    // Reflect-padded, windowed STFT into the model's spectral input: [real, imag] per channel, each numBins x numFrames.
    #forwardSTFT(/**@type {Float32Array} */signal, /**@type {number} */ch) {
        const padded = this.#padded, w = this.#fwdWindow;
        for (let i = 0; i < specPadLeft; i++) padded[i] = signal[specPadLeft - i];
        padded.set(signal, specPadLeft);
        for (let i = specPadLeft + segmentLength; i < stftSignalCount; i++) padded[i] = signal[segmentLength - 2 - (i - specPadLeft - segmentLength)];
        const real = this.#spectral.subarray(ch * 2 * channelSize, ch * 2 * channelSize + channelSize), imag = this.#spectral.subarray((ch * 2 + 1) * channelSize, (ch * 2 + 2) * channelSize);
        // Fresh views on the FFT workspace for each pass: fftReal doesn't allocate, but other allocations in this Yuby instance can grow the memory between passes.
        const rpPtr = this.#rpPtr, ipPtr = this.#ipPtr, call = this.yuby.call, rp = new Float32Array(this.yuby.memory.buffer, rpPtr, fftSize / 2), ip = new Float32Array(this.yuby.memory.buffer, ipPtr, fftSize / 2);

        for (let f = 0; f < stftTotalFrames; f++) {
            for (let j = 0, s = f * hopSize; j < fftSize / 2; j++, s += 2) { // Yuby's real FFT takes even samples in rp, odd samples in ip
                rp[j] = padded[s] * w[j * 2];
                ip[j] = padded[s + 1] * w[j * 2 + 1];
            }
            call.fftReal(rpPtr, ipPtr, fftSizeLog, 1);
            real[f] = rp[0];
            imag[f] = 0;
            for (let k = 1, idx = stftTotalFrames + f; k < numBins; k++, idx += stftTotalFrames) {
                real[idx] = rp[k];
                imag[idx] = ip[k];
            }
        }
    }

    // iSTFT with 2 empty frames padded on both sides, overlap-added into output (which already holds the time-branch output).
    #inverseSpec(/**@type {Float32Array} */real, /**@type {Float32Array} */imag, /**@type {Float32Array} */output) {
        const cropStart = fftSize / 2 + specPadLeft, cropEnd = cropStart + segmentLength, w = this.#rewWindow;
        // Fresh views on the FFT workspace, as in #forwardSTFT.
        const rpPtr = this.#rpPtr, ipPtr = this.#ipPtr, call = this.yuby.call, rp = new Float32Array(this.yuby.memory.buffer, rpPtr, fftSize / 2), ip = new Float32Array(this.yuby.memory.buffer, ipPtr, fftSize / 2);
        for (let f = 0; f < totalFrames; f++) {
            const srcFrame = f - 2;
            if ((srcFrame < 0) || (srcFrame >= numFrames)) continue;
            rp[0] = real[srcFrame];
            ip[0] = 0;
            for (let k = 1, idx = numFrames + srcFrame; k < numBins; k++, idx += numFrames) {
                rp[k] = real[idx];
                ip[k] = imag[idx];
            }
            call.fftReal(rpPtr, ipPtr, fftSizeLog, 0);
            const start = f * hopSize, begin = Math.max(start, cropStart), end = Math.min(start + fftSize, cropEnd);
            for (let n = begin; n < end; n++) {
                const local = n - start;
                output[n - cropStart] += ((local & 1) ? ip[local >> 1] : rp[local >> 1]) * w[local];
            }
        }
    }

    /**@returns {Promise<SegmentTiming>} */
    async processSegment(/**@type {Float32Array} */left, /**@type {Float32Array} */right) {
        const t0 = performance.now();
        this.#forwardSTFT(left, 0);
        this.#forwardSTFT(right, 1);
        this.#waveform.set(left, 0);
        this.#waveform.set(right, segmentLength);
        const t1 = performance.now();

        const inputs = new Array(2);
        inputs[this.#spectralIndex] = new Tensor(this.#spectral, [ 1, 4, numBins, numFrames ]);
        inputs[1 - this.#spectralIndex] = new Tensor(this.#waveform, [ 1, 2, segmentLength ]);
        const dispatches = gpuCounters.dispatches, submits = gpuCounters.submits, runStart = performance.now();
        let outputs;
        try {
            outputs = await this.#model.run(inputs);
        } finally {
            for (const t of inputs) t.delete();
        }
        const runCallMs = performance.now() - runStart, encodeMs = gpuCounters.lastSubmit - runStart;
        try {
            const freq = /**@type {Float32Array} */(await outputs[this.#freqIndex].data()), time = /**@type {Float32Array} */(await outputs[this.#timeIndex].data());
            const t2 = performance.now();

            const r = this.result;
            for (let stem = 0; stem < 3; stem++) for (let ch = 0; ch < 2; ch++) {
                const out = r.subarray((stem * 2 + ch) * segmentLength, (stem * 2 + ch + 1) * segmentLength), spectralChannel = 4 * stem + 2 * ch;
                out.set(time.subarray((2 * stem + ch) * segmentLength, (2 * stem + ch + 1) * segmentLength));
                this.#inverseSpec(freq.subarray(spectralChannel * channelSize, (spectralChannel + 1) * channelSize), freq.subarray((spectralChannel + 1) * channelSize, (spectralChannel + 2) * channelSize), out);
            }
            // "other" is the residual
            for (let ch = 0; ch < 2; ch++) {
                const input = ch ? right : left, o = 6 * segmentLength + ch * segmentLength, s0 = ch * segmentLength, s1 = 2 * segmentLength + s0, s2 = 4 * segmentLength + s0;
                for (let n = 0; n < segmentLength; n++) r[o + n] = input[n] - (r[s0 + n] + r[s1 + n] + r[s2 + n]);
            }
            const t3 = performance.now();
            return { stftMs: t1 - t0, modelMs: t2 - t1, runCallMs, encodeMs, istftMs: t3 - t2, totalMs: t3 - t0, speed: chunkDurationMs / (t3 - t0), dispatches: gpuCounters.dispatches - dispatches, submits: gpuCounters.submits - submits };
        } finally {
            for (const t of outputs) t.delete();
        }
    }
}

// One yuby::StemSeparator: its own input buffer, resampler and overlap tail. Mirrors Instance + DemucsSingleton::process() in demucs.cpp.
export class DemucsSeparator {
    /**@type {DemucsModel} */#m;
    #left = new Float32Array(segmentLength * 2);
    #right = new Float32Array(segmentLength * 2);
    #buffered = 0;
    #tail = new Float32Array(4 * 2 * processOverlap);
    #hasTail = false;
    #noResample = true;
    /**@type {number} */#resampler = 0;
    /**@type {number} */#resampleIn = 0;
    /**@type {number} */#resampleOut = 0;
    #out = new Int16Array(processStride * 2);
    /**@type {SegmentTiming[]} */timings = [];

    constructor(/**@type {DemucsModel} */model) { this.#m = model; }

    reset(/**@type {number} */inputSamplerate) {
        this.#buffered = 0;
        this.#hasTail = false;
        this.#noResample = inputSamplerate == sampleRate;
        if (this.#noResample) return;
        const call = this.#m.yuby.call;
        if (!this.#resampler) {
            this.#resampler = call.Create(Yuby.ObjectType.Resampler);
            this.#resampleIn = call.malloc32(1024 * 4);
            this.#resampleOut = call.malloc32(16384 * 8); // room for 1024 input frames down to 2756 Hz
        }
        call.Set(this.#resampler, Yuby.Parameter.Reset, 1, 0, 0, 0, 0);
        call.Set(this.#resampler, Yuby.Parameter.PlaybackRate, inputSamplerate / sampleRate, 0, 0, 0, 0);
    }

    #ensureCapacity(/**@type {number} */frames) {
        if (this.#buffered + frames <= this.#left.length) return;
        const size = Math.max(this.#left.length * 2, this.#buffered + frames), l = new Float32Array(size), r = new Float32Array(size);
        l.set(this.#left.subarray(0, this.#buffered));
        r.set(this.#right.subarray(0, this.#buffered));
        this.#left = l;
        this.#right = r;
    }

    #append(/**@type {Int16Array} */input) {
        const frames = input.length >> 1, mul = 1.0 / 32767.0;
        if (this.#noResample) {
            this.#ensureCapacity(frames);
            for (let n = 0, i = 0, b = this.#buffered; n < frames; n++, b++) {
                this.#left[b] = input[i++] * mul;
                this.#right[b] = input[i++] * mul;
            }
            this.#buffered += frames;
            return;
        }
        const yuby = this.#m.yuby;
        for (let offset = 0; offset < frames; offset += 1024) {
            const count = Math.min(1024, frames - offset); // the Resampler takes 16-bit input as sidechain and outputs float
            new Int16Array(yuby.memory.buffer, this.#resampleIn, count * 2).set(input.subarray(offset * 2, (offset + count) * 2));
            yuby.call.Process(this.#resampler, 0, this.#resampleIn, this.#resampleOut, 0, count, 1);
            const created = yuby.call.Get(this.#resampler, Yuby.Parameter.FramesCreated, 0, 0), dst = new Float32Array(yuby.memory.buffer, this.#resampleOut, created * 2);
            this.#ensureCapacity(created);
            for (let n = 0, b = this.#buffered; n < created; n++, b++) {
                this.#left[b] = dst[n * 2];
                this.#right[b] = dst[n * 2 + 1];
            }
            this.#buffered += created;
        }
    }

    /**
     * Separates as many full segments as the input allows. Output is 16-bit interleaved stereo, written by write(yubyStemChannel, frameOffset, samples).
     * @returns {Promise<number>} The number of frames produced per stem.
     */
    async process(/**@type {number} */resetWithInputSamplerate, /**@type {Int16Array} */input, /**@type {number} */maxOutputFrames, /**@type {(channel: number, frameOffset: number, samples: Int16Array) => void} */write) {
        if (resetWithInputSamplerate > 0) this.reset(resetWithInputSamplerate);
        this.#append(input);
        let produced = 0;
        const m = this.#m, prevGain = m.prevOverlapGain, curGain = m.curOverlapGain, out = this.#out;

        while ((this.#buffered >= segmentLength) && (produced + processStride <= maxOutputFrames)) {
            this.timings.push(await m.processSegment(this.#left.subarray(0, segmentLength), this.#right.subarray(0, segmentLength)));
            const result = m.result;
            for (let stem = 0; stem < 4; stem++) {
                const srcLeft = result.subarray(stem * 2 * segmentLength, stem * 2 * segmentLength + segmentLength), srcRight = result.subarray(stem * 2 * segmentLength + segmentLength, (stem + 1) * 2 * segmentLength);
                const tailLeft = this.#tail.subarray(stem * 2 * processOverlap, stem * 2 * processOverlap + processOverlap), tailRight = this.#tail.subarray(stem * 2 * processOverlap + processOverlap, (stem + 1) * 2 * processOverlap);
                if (this.#hasTail) for (let n = 0; n < processOverlap; n++) {
                    const L = tailLeft[n] * prevGain[n] + srcLeft[n] * curGain[n], R = tailRight[n] * prevGain[n] + srcRight[n] * curGain[n];
                    out[n * 2] = L < -32767 ? -32767 : L > 32767 ? 32767 : L;
                    out[n * 2 + 1] = R < -32767 ? -32767 : R > 32767 ? 32767 : R;
                }
                for (let n = this.#hasTail ? processOverlap : 0; n < processStride; n++) {
                    const L = srcLeft[n] * 32767, R = srcRight[n] * 32767;
                    out[n * 2] = L < -32767 ? -32767 : L > 32767 ? 32767 : L;
                    out[n * 2 + 1] = R < -32767 ? -32767 : R > 32767 ? 32767 : R;
                }
                tailLeft.set(srcLeft.subarray(processStride, segmentLength));
                tailRight.set(srcRight.subarray(processStride, segmentLength));
                write(stemToYubyChannel[stem], produced, out);
            }
            this.#hasTail = true;
            produced += processStride;
            this.#buffered -= processStride;
            this.#left.copyWithin(0, processStride, processStride + this.#buffered);
            this.#right.copyWithin(0, processStride, processStride + this.#buffered);
        }
        return produced;
    }
}
