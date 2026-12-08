<p align="center">
  <img src="https://img.shields.io/badge/platforms-macOS%20·%20iOS%20·%20Windows%20·%20Android%20·%20Linux%20·%20Web-FF8C42" alt="Platforms: macOS, iOS, Windows, Android, Linux, Web">
  <img src="https://img.shields.io/badge/architectures-Intel%2064--bit%20·%20ARM64-555555" alt="Architectures: Intel 64-bit and ARM64">
  <a href="#coming-from-superpowered"><img src="https://img.shields.io/badge/Superpowered-compatible-FF8C42" alt="Superpowered compatible, migration path"></a>
  <a href="#licensing"><img src="https://img.shields.io/badge/Evaluation-free-brightgreen" alt="Evaluation license: free"></a>
  <a href="#licensing"><img src="https://img.shields.io/badge/license-Commercial-blue" alt="License: Commercial"></a>
  <a href="https://yuby.com"><img src="https://img.shields.io/badge/website-yuby.com-555555" alt="Website: yuby.com"></a>
  <img src="https://img.shields.io/github/stars/yubyinc/yubysdk?style=flat" alt="GitHub stars">
</p>

# Yuby SDK

**The fastest, lowest-latency audio engine for music, DJ, and audio app developers, made for the AI era.** One API and one sound across macOS, iOS, Windows, Android, Linux, and the web, optimized for 64-bit hardware, Intel and ARM64 alike. Built by Gábor Szántó, cofounder of Superpowered, former Amazon and Splice audio engineer, and SDK dev at Audioshake.

## Benchmarks

These go to eleven. Measured on the same machine, same audio chain, both engines: track load time and callback CPU, Yuby vs Superpowered.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/benchmark-dark.svg">
  <img alt="Yuby benchmark comparison" src="images/benchmark-light.svg">
</picture>

## What's in this repo

- [`android/`](android): Android library and headers.
- [`linux/`](linux): Linux static library and headers.
- [`wasm/`](wasm): JavaScript/WebAssembly library.
- [`windows/`](windows): Windows static library and headers.
- [`yuby.xcframework/`](yuby.xcframework): Framework for Apple platforms: macOS, iOS, iPadOS, tvOS, and visionOS.
- [`io/`](io): The B-side. Open-source, cross-platform audio I/O library for Android, Windows, macOS, and iOS: device selection, channel routing, low-latency audio, WASAPI and ASIO on Windows.

## Hear it

<p align="center">Drop the needle.</p>

<p align="center">
  <a href="https://taudj.com/demo/websrc/djplayer.html"><img src="https://img.shields.io/badge/▶%20Hear%20it%20live-Tau%20DJ%20demo-FF8C42?style=for-the-badge" alt="Hear it live: Tau DJ demo"></a>
</p>

Tau runs the Yuby audio engine in a browser and splits stems in real time. Hear your own track come apart.

<!-- DEMO VIDEO: once the Tau capture exists, drag-and-drop the MP4 into the README editor on github.com and paste the user-attachments URL it gives you in place of the placeholder below. The caption under it is final copy; keep it. -->

> **Placeholder: demo video.** The Tau capture will be embedded here.

<p align="center"><em>Real-time stem separation, on the fly, no offline render, no waiting. Load a track, and the stems are ready before you start playback.</em></p>

## Why Yuby

- **Speed.** Processing runs in real time, out of the way of your UI and your battery.
- **Same audio everywhere.** One API and one sound, the same on every platform.
- **Serious DSP built in.** Player, effects, analysis, recording, decoding, time stretching, pitch shifting, and stem separation inside the player.
- **A way out of Superpowered.** Superpowered apps stop working after July 31, 2027. The compatibility header keeps migration to days of work. See [Coming from Superpowered?](#coming-from-superpowered)

## Built for

- **DJ apps.** Scratching, sync, decks, the full DJ kit. Built for a DJ app.
- **Virtual instruments.** Synths, samplers, and playable apps that can't afford mushy note-to-sound delay.
- **Music & creative apps.** Loopers, DJ tools, karaoke, effects toys: player + FX without reinventing the DSP basement.
- **Stem separation.** On-device, in the Player. Plug in AudioShake, Demucs, or the one you already use.
- **VoIP & comms.** Calls, walkie-talkie, party chat: AEC, dynamics, and clean capture/playback pipelines.
- **VR / AR / spatial.** Immersive apps where audio has to stay locked to motion without torching the CPU.
- **Embedded & automotive.** SBCs, appliances, in-car systems: predictable realtime on ARM64 (and x64 where you still ship it).
- **Streaming & players.** Radio, podcasts, and media apps: every format decoded, time stretching and pitch shifting for catch-up listening.

## Quickstart (web)

Check one, two.

The full wiring (AudioWorklet, shared memory) lives in [`examples/webdemo`](examples/webdemo). The object-level API looks like this. Every call below is from that example:

```js
import { Yuby } from "./wasm/yuby.js";

// Load the engine (WebAssembly build, shared memory)
const yuby = await Yuby.load("./wasm/", { shared: true });
yuby.call.YubyInit(0, 0, 0); // zero keys = time-limited development use; get a license for production

// Create a player and a reverb
const player = yuby.CreateObject(Yuby.ObjectType.Player);
const reverb = yuby.CreateObject(Yuby.ObjectType.Reverb);

// Open a track and play it
await player.Open("song.mp3");
player.Set(Yuby.Parameter.TogglePlayPause, 0);

// Switch the reverb on
reverb.Set(Yuby.Parameter.OnOff, 1);
```

To run the full demo: serve the repo on `localhost` with CORS and COEP headers, then open `examples/webdemo/index.html`.

## API discovery

`yubyinfo.json` enables programmatic API discovery. In C++, you can use `yubyjson.h` to parse it.

## Yuby Examples

- [`examples/androiddemo/`](examples/androiddemo): Android Studio project.
- [`examples/appledemo/`](examples/appledemo): Xcode project.
- [`examples/webdemo/`](examples/webdemo): Web browser demo written in JavaScript.
- [`examples/webdemucs/`](examples/webdemucs): Web browser demo with real-time HTDemucs stem separation in the Player (LiteRT.js on WebGPU), with a speed benchmark. Run `node examples/webdemucs/serve.js`, then open `http://localhost:8080/examples/webdemucs/`.
- [`examples/windemo/`](examples/windemo): Visual Studio project.
- [`examples/separatorexample/`](examples/separatorexample): AudioShake and Demucs separator integration examples, including a HTDemucs model for all Apple platforms, Windows and Linux with an NVIDIA GPU (unzip the models first). Use `examples/separatorexample/export` to use your custom HTDemucs weights.

## Coming from Superpowered?

The remix: your Superpowered code, reissued on Yuby. Include `yubycompat.h` to replace Superpowered classes. It covers most Superpowered audio features. The classes keep their Superpowered names, inside the `SuperpoweredCompat` namespace, and the lifecycles match: create, manage, and destroy objects the way you did with Superpowered.

Every class in `yubycompat.h`:

| Area | Classes |
|---|---|
| Player & analysis | `AdvancedAudioPlayer`, `Analyzer`, `Recorder`, `Decoder`, `AEC` |
| Effects | `Gate`, `Roll`, `Bitcrusher`, `Clipper`, `Limiter`, `Compressor`, `Compressor2`, `Filter`, `ThreeBandEQ`, `Whoosh`, `Flanger`, `Echo`, `Delay`, `Reverb`, `Resampler`, `AutomaticVocalPitchCorrection`, `BandpassFilterbank` |

## Yuby's Freshest Features

| Feature | Base | Pro | Ultra |
|---|---|---|---|
| **Core audio / DSP** | | | |
| FFT | ✓ | ✓ | ✓ |
| Multiplications | ✓ | ✓ | ✓ |
| Interleaving | ✓ | ✓ | ✓ |
| All core ops | ✓ | ✓ | ✓ |
| **Effects** | | | |
| Gate | ✓ | ✓ | ✓ |
| Roll | ✓ | ✓ | ✓ |
| BitCrusher | ✓ | ✓ | ✓ |
| Filter | ✓ | ✓ | ✓ |
| EQ | ✓ | ✓ | ✓ |
| Whoosh | ✓ | ✓ | ✓ |
| Flanger | ✓ | ✓ | ✓ |
| Clipper | ✓ | ✓ | ✓ |
| Delay | ✓ | ✓ | ✓ |
| AEC | ✓ | ✓ | ✓ |
| Reverb | — | ✓ | ✓ |
| Limiter | — | ✓ | ✓ |
| Compressor | — | ✓ | ✓ |
| AutoTune | — | ✓ | ✓ |
| **File formats** | | | |
| WAV | ✓ | ✓ | ✓ |
| AIFF | ✓ | ✓ | ✓ |
| PCM16 in memory | ✓ | ✓ | ✓ |
| MP3 | — | ✓ | ✓ |
| AAC | — | ✓ | ✓ |
| FLAC | — | ✓ | ✓ |
| ALAC | — | ✓ | ✓ |
| **Player** | | | |
| Playback engine | ✓ | ✓ | ✓ |
| Time Stretching | — | ✓ | ✓ |
| Pitch Shifting | — | ✓ | ✓ |
| Any stem separator in Player | — | — | ✓ |
| **Recorder** | | | |
| Recorder | — | ✓ | ✓ |
| **Analysis & DSP** | | | |
| BandpassFilterbank | — | — | ✓ |
| Analyzer | — | — | ✓ |
| TimeStretcher | — | — | ✓ |
| FrequencyDomain | — | — | ✓ |
| Resampler | — | — | ✓ |
| Decoder | — | — | ✓ |

## Licensing

Yuby is commercial software. Two licenses cover every use:

- **Evaluation License:** free, for development and testing, including public beta and TestFlight testing. Up to **100 app installs per Application**. Installs aggregate across platforms, and test installs count. Evaluation keys expire; at the cap or on expiry, the SDK disables usage. No public release on Evaluation.
- **White Label License:** annual fee, unlimited installs, no attribution requirement. Required before any public or commercial release. **One license covers one Application on one Platform.**

Licenses are governed by the [Yuby SDK License Agreement](https://yuby.com/Yuby-SDK-License-Agreement).
Questions, or just feedback? **licensing@yuby.com**.

---

<p align="center"><img src="images/speaker-cone.gif" alt="Speaker cone pumping" width="300"></p>

<p align="center"><strong>Pump up the volume.</strong></p>

<p align="center">(Yuby you and I be me, okay?)</p>
