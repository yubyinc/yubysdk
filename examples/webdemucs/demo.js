//@ts-check
import { Yuby, YubyObject } from "../../wasm/yuby.js";

const MinimumAcceptableSpeed = 20; 
const StemNames = [ 'Vocals', 'Drums', 'Bass', 'Other' ];
const $ = (/**@type {string}*/s) => /**@type {HTMLElement}*/(document.querySelector(s));
const startButton = /**@type {HTMLButtonElement}*/($('#start'))
const playButton = /**@type {HTMLButtonElement}*/($('#play'));
const demoButton = /**@type {HTMLButtonElement}*/($('#demotrack'));
const fileInput = /**@type {HTMLInputElement}*/($('#file'));
const position = /**@type {HTMLInputElement}*/($('#position'));

/**@type {Yuby} */let yuby;
/**@type {YubyObject} */let player;
/**@type {AudioWorkletNode} */let node;
let canSeparate = false, meters = 0, trackCounter = 0, seeking = false;
const gains = [ 1, 1, 1, 1 ], live = { segments: 0, totalMs: 0, last: /**@type {any}*/(null), jobs: /**@type {any[]}*/([]) };

function setStatus(/**@type {string}*/text, /**@type {string}*/kind = '') {
    const s = $('#status');
    s.textContent = text;
    s.className = kind;
}

const ms = (/**@type {number}*/v) => v < 10 ? v.toFixed(1) + ' ms' : Math.round(v) + ' ms';
const clock = (/**@type {number}*/v) => { const s = Math.max(0, Math.floor(v / 1000)); return Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0'); };

// Save a file in the webpage's private file system (OPFS), where the Yuby Player opens it from.
async function saveFileInOPFS(/**@type {string}*/path, /**@type {ArrayBuffer}*/data) {
    const fileHandle = await (await navigator.storage.getDirectory()).getFileHandle(path, { create: true });
    const writable = await fileHandle.createWritable();
    await writable.write(data);
    await writable.close();
}

async function clearOPFS() {
    let root;
    try { root = await navigator.storage.getDirectory(); } catch { return; }
    for await (const name of /**@type {any}*/(root).keys()) try { await root.removeEntry(name); } catch {}
}

// The yuby::StemSeparator for the WebAssembly Player: 40 bytes in shared memory. Yuby fills the job fields, separatorthread.js does the work.
function createSeparator(/**@type {number}*/separatorID, /**@type {number}*/jobAddress) {
    const address = yuby.call.malloc(40), v = new DataView(yuby.memory.buffer, address, 40);
    v.setUint32(0, 44100, true);  // outputSamplerate
    v.setUint32(4, 343980, true); // chunkSize
    v.setUint32(8, separatorID, true);
    v.setInt32(12, jobAddress, true);
    for (let offset = 16; offset < 40; offset += 4) v.setUint32(offset, 0, true); // reset, inputFrames, channelOffset, inputAddress, outputAddress, return value
    return address;
}

function showBenchmarkRun(/**@type {any}*/t) {
    const row = document.createElement('tr');
    row.innerHTML = `<td>${t.index == 0 ? 'Warm-up' : 'Run ' + t.index}</td><td>${ms(t.stftMs)}</td><td>${ms(t.modelMs)}</td><td>${ms(t.istftMs)}</td><td>${ms(t.totalMs)}</td><td><b>${t.speed.toFixed(1)}x</b></td>`;
    $('#runs').appendChild(row);
}

function showBenchmarkResult(/**@type {any}*/r) {
    const b = r.best, ok = r.speed >= MinimumAcceptableSpeed;
    $('#speed').textContent = r.speed + 'x';
    $('#speed').className = 'speed ' + (ok ? 'good' : 'bad');
    $('#speedtext').textContent = `A ${(r.chunkDurationMs / 1000).toFixed(2)} s segment is separated in ${ms(b.totalMs)}. ${ok ? 'Fast enough' : 'Too slow'} for real time (minimum ${MinimumAcceptableSpeed}x).`;
    const bar = $('#bar');
    bar.innerHTML = '';
    for (const [name, value] of [ [ 'stft', b.stftMs ], [ 'model', b.modelMs ], [ 'istft', b.istftMs ] ]) {
        const d = document.createElement('div');
        d.className = name;
        d.style.width = (100 * value / b.totalMs) + '%';
        bar.appendChild(d);
    }
    // The whole graph runs on WebGPU if run() returns almost immediately (it only encodes GPU work) and the time is spent waiting for the GPU.
    const allGPU = (b.dispatches > 0) && (b.runCallMs < b.modelMs * 0.1);
    $('#gpucheck').innerHTML = `${b.dispatches} WebGPU compute dispatches in ${b.submits} submits per run. Encoding took ${ms(b.encodeMs)}, run() returned after ${ms(b.runCallMs)}, the rest of the ${ms(b.modelMs)} is GPU execution and readback. ` +
        (allGPU ? '<b class="good">All model ops run on WebGPU.</b>' : '<b class="bad">Part of the model seems to run on the CPU.</b>');
}

function onSeparatorMessage(/**@type {MessageEvent}*/e, /**@type {(v: any) => void}*/resolve) {
    const d = e.data;
    if (d.status) setStatus(d.status);
    else if (d.gpu) {
        const g = d.gpu, name = [ g.vendor, g.architecture, g.description ].filter(s => s).join(' · ') || 'unknown adapter';
        $('#adapter').innerHTML = `${name}${g.isFallbackAdapter ? ' <b class="bad">(software fallback adapter: will be slow)</b>' : ''}`;
        $('#loadinfo').textContent = `${d.modelName} (${d.modelMB.toFixed(1)} MB) loaded in ${ms(d.downloadMs)}, compiled for WebGPU ${d.precision} in ${ms(d.compileMs)}.`;
    } else if (d.benchmarkRun) showBenchmarkRun(d.benchmarkRun);
    else if (d.ready) { showBenchmarkResult(d.ready); resolve(d.ready); }
    else if (d.error) { setStatus('Separator error: ' + d.error, 'bad'); resolve({ speed: 0, error: d.error }); }
    else if (d.segment) {
        live.segments++;
        live.totalMs += d.segment.totalMs;
        live.last = d.segment;
        const SegmentMs = 1000.0 * 343980.0 / 44100.0;
        $('#livesegments').textContent = String(live.segments);
        $('#livelast').textContent = `${ms(d.segment.totalMs)} (${d.segment.speed.toFixed(1)}x): STFT ${ms(d.segment.stftMs)}, model ${ms(d.segment.modelMs)}, iSTFT ${ms(d.segment.istftMs)}`;
        $('#liveavg').textContent = (SegmentMs / (live.totalMs / live.segments)).toFixed(1) + 'x';
    } else if (d.job) {
        live.jobs.push(d.job);
        if (d.job.produced < 0) setStatus('Separation failed for a chunk, see the console.', 'bad');
    }
}

async function openTrack(/**@type {string}*/name, /**@type {ArrayBuffer}*/data) {
    playButton.disabled = true;
    playButton.textContent = 'Play';
    const path = `track${++trackCounter}-${name.replace(/[^\w.-]+/g, '_')}`;
    await saveFileInOPFS(path, data);
    $('#track').textContent = name;
    setStatus('Opening ' + name + '...');
    await player.Open(path, Yuby.OpenFlag.SkipThumbnailImage | (canSeparate ? Yuby.OpenFlag.Separate : 0));
}

function updateUI() {
    if (!player) return;
    switch (player.Get(Yuby.Parameter.OpenState)) {
        case Yuby.OpenState.Opened:
            playButton.disabled = false;
            setStatus(canSeparate ? 'Opened. Stems are separated while it plays.' : 'Opened (without stem separation).', 'good');
            break;
        case Yuby.OpenState.OpenFailed: setStatus(player.GetString(Yuby.StringParameter.ErrorMessage) ?? 'Open error.', 'bad'); break;
    }
    const duration = player.Get(Yuby.Parameter.DurationMs), pos = player.Get(Yuby.Parameter.PositionMs);
    position.max = String(Math.max(1, duration));
    if (!seeking) position.value = String(pos);
    $('#time').textContent = `${clock(pos)} / ${clock(duration)}`;
    playButton.textContent = player.Get(Yuby.Parameter.Play) ? 'Pause' : 'Play';
    const stems = player.Get(Yuby.Parameter.IsStems) != 0;
    $('#stemsstate').textContent = stems ? 'stems active' : (canSeparate ? 'waiting for stems' : 'no separation');
    $('#stemsstate').className = 'badge ' + (stems ? 'good' : '');
    const m = new Float32Array(yuby.memory.buffer, meters, 4);
    for (let n = 0; n < 4; n++) /**@type {HTMLElement}*/(document.querySelector(`#meter${n} > div`)).style.height = Math.min(100, 100 * (stems ? m[n] : 0)) + '%';
}

function buildStrips() {
    const strips = $('#strips');
    StemNames.forEach((name, n) => {
        const strip = document.createElement('div');
        strip.className = 'strip';
        strip.innerHTML = `<div class="meter" id="meter${n}"><div></div></div><input type="range" min="0" max="100" value="100" aria-label="${name} volume"><div class="value">100%</div><label>${name}</label>`;
        const slider = /**@type {HTMLInputElement}*/(strip.querySelector('input')), value = /**@type {HTMLElement}*/(strip.querySelector('.value'));
        slider.addEventListener('input', () => {
            gains[n] = Number(slider.value) / 100;
            value.textContent = slider.value + '%';
            node?.port.postMessage({ gains });
        });
        strips.appendChild(strip);
    });
}

async function start() {
    startButton.disabled = true;
    try {
        if (!crossOriginIsolated) throw new Error('This demo requires cross-origin isolation (COOP and COEP headers) to enable SharedArrayBuffer. Run: node examples/webdemucs/serve.js');
        if (!navigator.gpu) throw new Error('WebGPU is not available in this browser.');
        // The Web Audio context first, because it must happen on user interaction.
        const audioContext = new AudioContext({ latencyHint: 'interactive' });
        await audioContext.resume();
        await clearOPFS();

        // Load the model and benchmark it in the separator thread, while Yuby starts here.
        const separator = new Worker('separatorthread.js', { type: 'module' });
        separator.onerror = (e) => setStatus('Separator worker error: ' + e.message, 'bad');
        const benchmark = new Promise(resolve => { separator.onmessage = (e) => onSeparatorMessage(e, resolve); });
        separator.postMessage({ init: { minimumSpeed: MinimumAcceptableSpeed, precision: new URLSearchParams(location.search).has('fp32') ? 'fp32' : 'fp16' } }); // ?fp32 to compare

        yuby = await Yuby.load('../../wasm/', { shared: true });
        yuby.call.YubyInit(0, 0, 0); // three zeros allow for time-limited internal development use only --- visit yuby.com to get a license
        const job = yuby.call.malloc(4);
        yuby.MemoryZero(job, 4);
        // Two separators per Player: Yuby uses the second one to separate ahead after a jump.
        player = new YubyObject(yuby, yuby.call.CreatePlayerWithStemSeparator(createSeparator(1, job), createSeparator(2, job)), false);
        meters = yuby.call.malloc(16);
        yuby.MemoryZero(meters, 16);

        await audioContext.audioWorklet.addModule('audiothread.js');
        node = new AudioWorkletNode(audioContext, 'stemsprocessor', { 
            numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [ 2 ],
            processorOptions: { wasm: yuby.module, memory: yuby.memory, player: player.pointer, meters, samplerate: audioContext.sampleRate }
        });
        node.connect(audioContext.destination);
        node.onprocessorerror = () => setStatus('The audio thread stopped with an error, see the console.', 'bad');
        node.port.onmessage = (e) => { if (e.data.error) setStatus('Audio thread: ' + e.data.error, 'bad'); };
        const yubyChannel = new MessageChannel();
        yubyChannel.port1.onmessage = (e) => Yuby.HandleMessagesOnMainThread(e, undefined);
        node.port.postMessage({ portToMainThread: true }, [ yubyChannel.port2 ]);

        const result = await benchmark;
        canSeparate = (result.speed >= MinimumAcceptableSpeed) && !new URLSearchParams(location.search).has('nostems'); // ?nostems plays the original for comparison
        if (canSeparate) separator.postMessage({ run: { job, memory: yuby.memory } });
        else if (!result.error && (result.speed < MinimumAcceptableSpeed)) setStatus(`This machine/browser is too slow for real-time separation: ${result.speed}x, ${MinimumAcceptableSpeed}x is required. Playing without stems.`, 'bad');

        demoButton.disabled = fileInput.disabled = position.disabled = false;
        const tick = () => { updateUI(); requestAnimationFrame(tick); };
        tick();
        await loadDemoTrack();
    } catch (e) {
        console.error(e);
        setStatus(e instanceof Error ? e.message : String(e), 'bad');
    }
}

async function loadDemoTrack() {
    const response = await fetch('../tropical-breeze.mp3');
    if (!response.ok) throw new Error(`Failed to download tropical-breeze.mp3: HTTP ${response.status}`);
    await openTrack('tropical-breeze.mp3', await response.arrayBuffer());
}

buildStrips();
startButton.addEventListener('click', start);
playButton.addEventListener('click', () => player.Set(Yuby.Parameter.TogglePlayPause, 0));
demoButton.addEventListener('click', () => loadDemoTrack().catch(e => setStatus(String(e), 'bad')));
fileInput.addEventListener('change', async () => {
    const file = fileInput.files?.[0];
    if (file) openTrack(file.name, await file.arrayBuffer()).catch(e => setStatus(String(e), 'bad'));
});
position.addEventListener('pointerdown', () => seeking = true);
position.addEventListener('change', () => { player.Set(Yuby.Parameter.PositionMs, Number(position.value)); seeking = false; });

// For automated testing from the console.
Object.assign(globalThis, { demo: { get yuby() { return yuby; }, get player() { return player; }, get canSeparate() { return canSeparate; }, live, gains } });
