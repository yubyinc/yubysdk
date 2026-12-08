//@ts-check
import { Yuby } from "../../wasm/yuby.js";

const FRAMES = 128, BUFFERBYTES = FRAMES * 8; // one stereo interleaved float buffer

class StemsProcessor extends AudioWorkletProcessor {
    /**@type {Yuby|undefined} */yuby = undefined;
    player = 0;
    buffers = 0; // 4 stem buffers followed by the mix buffer
    meters = 0;  // 4 floats in shared memory: stem peak levels, read by the main thread
    samplerate = 44100;
    gains = [ 1, 1, 1, 1 ];

    constructor(/**@type {any}*/options) {
        super();
        const o = options.processorOptions; // the WebAssembly module and memory must come here: posting a Module to the port doesn't arrive
        this.samplerate = o.samplerate;
        this.player = o.player;
        this.meters = o.meters;
        this.port.onmessage = (e) => {
            if (e.data.portToMainThread) this.initialize(o, e.ports[0]).catch(error => this.port.postMessage({ error: String(error) }));
            else if (e.data.gains) this.gains = e.data.gains;
        };
    }

    async initialize(/**@type {any}*/o, /**@type {MessagePort} */portToMainThread) {
        // Same shared memory as the main thread. The port lets Yuby start its Player worker threads from the main thread.
        this.yuby = await Yuby.load(o.wasm, { memory: o.memory, portToMainThread });
        this.buffers = this.yuby.call.malloc(BUFFERBYTES * 5);
    }

    process(/**@type {Float32Array[][]}*/inputs, /**@type {Float32Array[][]}*/outputs) {
        const out = outputs[0];
        if (!this.yuby) { out[0].fill(0); out[1].fill(0); return true; }
        const call = this.yuby.call, P = Yuby.Parameter, mix = this.buffers + BUFFERBYTES * 4;
        let audio = false;

        if (call.Get(this.player, P.IsStems, 0, 0)) {
            // Separated: the Player outputs 4 stereo stems (0 vocals, 1 drums, 2 bass, 3 other) with the per-stem gains applied.
            for (let n = 0; n < 4; n++) call.Set(this.player, P.GainPercent, this.gains[n], n, 0, 0, 0);
            if (call.Process(this.player, 0, 0, this.buffers, this.samplerate, FRAMES, 4)) {
                const meters = new Float32Array(this.yuby.memory.buffer, this.meters, 4);
                for (let n = 0; n < 4; n++) meters[n] = Math.max(meters[n] * 0.97, call.peak(this.buffers + BUFFERBYTES * n, FRAMES * 2));
                call.addfour(this.buffers, this.buffers + BUFFERBYTES, this.buffers + BUFFERBYTES * 2, this.buffers + BUFFERBYTES * 3, mix, FRAMES * 2);
                // The Player's post-stems pass over the mix (master gain index 4), as in Tau's players.js.
                call.Set(this.player, P.GainPercent, 1, 4, 0, 0, 0);
                call.Process(this.player, mix, 0, mix, this.samplerate, FRAMES + 1000000, 1);
                audio = true;
            }
        } else {
            call.Set(this.player, P.GainPercent, 1, 0, 0, 0, 0);
            audio = call.Process(this.player, 0, 0, mix, this.samplerate, FRAMES, 1);
        }

        if (audio) {
            const buf = new Float32Array(this.yuby.memory.buffer, mix, FRAMES * 2), left = out[0], right = out[1];
            for (let n = 0; n < FRAMES; n++) {
                left[n] = buf[n * 2];
                right[n] = buf[n * 2 + 1];
            }
        } else {
            out[0].fill(0);
            out[1].fill(0);
        }
        return true;
    }
}

registerProcessor("stemsprocessor", StemsProcessor);
