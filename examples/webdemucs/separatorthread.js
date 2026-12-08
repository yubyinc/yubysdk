//@ts-check
// The stem separator thread. The Yuby Player's worker threads post separation jobs into a 4-byte job slot in Yuby's shared memory.
// This worker waits on that slot, runs Demucs (LiteRT on WebGPU) and writes the stems back into the Player's output buffer.
import { DemucsModel, DemucsSeparator, unzip, chunkDurationMs, segmentLength } from './demucs.js';

const post = (/**@type {any}*/m) => postMessage(m);
const status = (/**@type {string}*/text) => post({ status: text });
/**@type {DemucsModel|undefined} */let model;
/**@type {Map<number, DemucsSeparator>} */const separators = new Map();

// The same model the native separator example uses.
const modelZip = '../separatorexample/htdemucs.tflite.zip';
async function loadModelFile() {
    status(`Downloading ${modelZip}...`);
    const zip = await fetch(modelZip);
    if (!zip.ok) throw new Error(`Can't download ${modelZip}: HTTP ${zip.status}`);
    const ab = await zip.arrayBuffer();
    status('Unzipping the model...');
    return { tflite: await unzip(ab, 'htdemucs.tflite'), name: 'htdemucs.tflite' };
}

// Synthetic stereo test audio: a few tones and noise bursts, so the benchmark runs on non-trivial data.
function testAudio() {
    const left = new Float32Array(segmentLength), right = new Float32Array(segmentLength);
    let seed = 1;
    for (let n = 0; n < segmentLength; n++) {
        seed = (seed * 1664525 + 1013904223) >>> 0;
        const t = n / 44100, noise = (seed / 4294967296 - 0.5) * (((n >> 13) & 3) == 0 ? 0.3 : 0.02);
        left[n] = 0.2 * Math.sin(2 * Math.PI * 110 * t) + 0.1 * Math.sin(2 * Math.PI * 440 * t * (1 + 0.01 * Math.sin(t))) + noise;
        right[n] = 0.2 * Math.sin(2 * Math.PI * 110 * t + 0.3) + 0.1 * Math.sin(2 * Math.PI * 660 * t) + noise;
    }
    return { left, right };
}

// Same rules as DemucsSingleton::measureThread() in demucs.cpp: up to 4 runs, the first may be slower (WebGPU pipeline creation) but must reach 1x.
async function benchmark(/**@type {DemucsModel}*/m, /**@type {number}*/minimumSpeed) {
    const { left, right } = testAudio(), runs = [];
    for (let n = 0; n < 4; n++) {
        status(`Benchmark run ${n + 1}...`);
        const t = await m.processSegment(left, right);
        runs.push(t);
        post({ benchmarkRun: { index: n, ...t } });
        if (t.speed < (n == 0 ? 1.0 : minimumSpeed)) break;
        if ((n != 0) && (t.speed > minimumSpeed * 2)) break;
    }
    const measured = runs.length > 1 ? runs.slice(1) : runs, best = measured.reduce((a, b) => b.speed > a.speed ? b : a);
    return { speed: Math.floor(best.speed), best, first: runs[0], runs: runs.length };
}

function waitForJob(/**@type {Int32Array} */job) {
    let value = Atomics.load(job, 0);
    while (value === 0) {
        Atomics.wait(job, 0, 0);
        value = Atomics.load(job, 0);
    }
    return value;
}

// The job loop. The 40-byte separator struct (see demo.js): outputSamplerate, chunkSize, separatorID, job address, reset, inputFrames, channelOffset, inputAddress, outputAddress, return value.
async function run(/**@type {number} */jobAddress, /**@type {WebAssembly.Memory} */memory) {
    const job = new Int32Array(memory.buffer, jobAddress, 1);
    while (true) {
        const separatorAddress = waitForJob(job), v = new DataView(memory.buffer, separatorAddress, 40);
        const id = v.getUint32(8, true), reset = v.getUint32(16, true), inputFrames = v.getUint32(20, true), channelOffset = v.getUint32(24, true), inputAddress = v.getUint32(28, true), outputAddress = v.getUint32(32, true);
        const input = new Int16Array(memory.buffer, inputAddress, inputFrames * 2).slice(); // copy: the shared memory may grow while awaiting the GPU
        let separator = separators.get(id), r = -1;
        if (!separator && model) separators.set(id, separator = new DemucsSeparator(model));
        if (separator) try {
            const before = separator.timings.length;
            r = await separator.process(reset, input, channelOffset, (channel, frameOffset, samples) => {
                new Int16Array(memory.buffer, outputAddress + (channelOffset * channel + frameOffset * 2) * 2, samples.length).set(samples);
            });
            for (const t of separator.timings.slice(before)) post({ segment: { separator: id, ...t } });
            separator.timings.length = 0;
        } catch (e) {
            console.error(e);
            r = -1;
        }
        post({ job: { separator: id, reset, inputFrames, channelOffset, produced: r } });
        const returnValue = new Int32Array(memory.buffer, separatorAddress + 36, 1);
        Atomics.store(returnValue, 0, r);
        Atomics.notify(returnValue, 0);
        Atomics.store(job, 0, 0);
        Atomics.notify(job, 0);
    }
}

addEventListener('message', async (/**@type {MessageEvent}*/e) => {
    if (e.data.init) try {
        const precision = e.data.init.precision, t0 = performance.now(), file = await loadModelFile(), t1 = performance.now();
        model = await DemucsModel.create(file.tflite, precision, status);
        const t2 = performance.now();
        post({ gpu: model.gpuInfo, modelName: file.name, precision, modelMB: file.tflite.byteLength / 1048576, downloadMs: t1 - t0, compileMs: t2 - t1 });
        const result = await benchmark(model, e.data.init.minimumSpeed);
        post({ ready: { ...result, chunkDurationMs } });
    } catch (err) {
        console.error(err);
        post({ error: err instanceof Error ? err.message : String(err) });
    } else if (e.data.run) run(e.data.run.job, e.data.run.memory);
});
