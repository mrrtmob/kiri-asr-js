# kiri-asr-js

Kiri ASR, the streaming speech recogniser for Khmer, running in the browser. English, Chinese
and Vietnamese work too, each with a model of its own (see [Languages](#languages)).

This is a TypeScript port of the [`kiri_asr`](https://github.com/mrrtmob/kiri-asr) Python package.
The default model is [kiritts/kiri-asr-medium](https://huggingface.co/kiritts/kiri-asr-medium) on Hugging Face.
It runs the same
ONNX model files with [onnxruntime-web](https://www.npmjs.com/package/onnxruntime-web)
(WebAssembly), and does everything else itself: resampling, log-mel features, greedy and
beam search, hotwords, endpointing. On the same audio and settings it gives the same text
as the Python package (see [Parity with Python](#parity-with-python)).

Audio is decoded on the device. Nothing is sent to a server except the request for the
model files.

```js
import { KiriASR } from "kiri-asr-js";

const asr = await KiriASR.load({ model: "/models/kiri-asr/" });
const result = await asr.transcribe(file);        // a File, Blob or ArrayBuffer
console.log(result.text);
```

## Install

The package is not on npm. Build it, then add it to your project from its folder:

```bash
cd kiri-asr-js
pnpm install
pnpm build

cd ../my-app
pnpm add ../kiri-asr-js
```

The only runtime dependency is `onnxruntime-web`.

`pnpm build` writes two things:

| Path | What it is |
|---|---|
| `dist/*.js`, `dist/*.d.ts` | ES modules with type declarations, for use with a bundler (`import … from "kiri-asr-js"`) |
| `dist/browser/` | `kiri-asr.js` (the whole library in one ES module, 112 kB, 39 kB gzipped), `worker.js` (the same for the worker), and onnxruntime-web's `ort-wasm-simd-threaded.wasm` (14.5 MB, 3.8 MB gzipped) and `.mjs` |

Without a bundler, copy `dist/browser/` to your site and import the file:

```html
<script type="module">
  import { KiriASR } from "/kiri-asr/kiri-asr.js";
</script>
```

## Quick start

### Languages

```js
const asr = await KiriASR.load({ language: "en" });      // "km", "en", "zh" or "vi"; "vn" and "Chinese" work too
```

Each language has a folder in the model's repo, laid out like any Kiri ASR model:

```
kiri-asr-medium/
  encoder.onnx, decoder.onnx, joiner.onnx, tokens.txt, …     Khmer (and English), used without `language`
  km/  en/  zh/  vn/                                         one model per language
```

The same works for a folder of your own (`model: "/models/"`), with or without a model at the
top. Only the files of the language asked for are downloaded. A language without a folder uses
the model at the top if its `config.json` lists that language; otherwise loading fails with a
message that says which languages there are.

`await availableLanguages(model?)` lists the languages that have a folder. `asr.language` is the
language in use, and `asr.separator` is what stands between two segments (nothing in Chinese, a
space elsewhere). To switch language, load another recogniser.

### Transcribe a file

```js
import { KiriASR } from "kiri-asr-js";

const asr = await KiriASR.load({
  model: "/models/kiri-asr/",
  onProgress: (p) => console.log(`${p.loadedAll} of ${p.totalAll} bytes`),
});

const result = await asr.transcribe(file);        // wav, mp3, ogg, flac, m4a; any sample rate
console.log(result.text);
console.log(`${result.duration.toFixed(1)} s of audio, ${result.rtf.toFixed(2)}x real time`);
```

`transcribe` also takes samples, with their sample rate:

```js
await asr.transcribe(float32Samples, { sampleRate: 44100 });
await asr.transcribe(audioBuffer.getChannelData(0), { sampleRate: audioBuffer.sampleRate });
```

### Watch the transcript grow

```js
await asr.transcribe(file, { onPartial: (text) => (output.textContent = text) });

// or as an async iterator, fed 0.1 s at a time
for await (const text of asr.streamFile(file)) output.textContent = text;
```

### Live audio

Feed audio as it arrives. Samples are float in [-1, 1] (`Float32Array`) or integer PCM
(`Int16Array`), at any sample rate, as long as it stays the same for the whole stream.

```js
const stream = asr.createStream();

for await (const chunk of audioChunks) {
  const textSoFar = await stream.feed(chunk, 16000);
  console.log(textSoFar);
}

const finalText = await stream.finish();
```

`stream.text`, `stream.partial` (the segment being spoken), `stream.segments` and
`stream.duration` can be read at any time.

### Microphone

```js
import { KiriASR, startMicrophone } from "kiri-asr-js";

const asr = await KiriASR.load({ model: "/models/kiri-asr/", endpointing: true });

startButton.onclick = async () => {
  const mic = await startMicrophone(asr.createStream(), {
    onPartial: (text) => (output.textContent = text),
  });
  stopButton.onclick = async () => (output.textContent = await mic.stop());
};
```

`startMicrophone` asks for the microphone, captures it with an `AudioWorklet` (a
`ScriptProcessorNode` in browsers without one) at the device's own sample rate, and feeds
the stream. Pass `mediaStream` to use an audio stream you already have. Browsers only allow
the microphone on `https://` pages and on `localhost`, and want the first call to come from
a click.

### Off the main thread

Decoding takes about a tenth of real time on one core, in steps of a few tens of
milliseconds. `KiriASRWorker` has the same calls as `KiriASR` and runs the model in a Web
Worker, so the page never stalls:

```js
import { KiriASRWorker, startMicrophone } from "kiri-asr-js";

const asr = await KiriASRWorker.load({ model: "/models/kiri-asr/" });

const result = await asr.transcribe(file, { onPartial: (t) => (output.textContent = t) });

const stream = await asr.createStream();          // a promise here
const mic = await startMicrophone(stream, { onPartial: (t) => (output.textContent = t) });
```

With a bundler that understands `new Worker(new URL("./worker.js", import.meta.url))`
(Vite, webpack 5, Rollup, esbuild with a plugin) nothing else is needed. Otherwise pass the
worker script's URL: `KiriASRWorker.load({ worker: "/kiri-asr/worker.js", … })`.

Audio files are decoded on the page (the Web Audio API does not exist in workers) and the
samples are handed to the worker. Everything except `audio.ts` decoding of non-WAV files and
`microphone.ts` is free of DOM APIs, so `KiriASR` itself also runs inside your own worker
and in Node.

### Hotwords

```js
const asr = await KiriASR.load({
  model: "/models/kiri-asr/",
  decodingMethod: "modified_beam_search",
  hotwords: ["គីរី", "សៀមរាប :6"],            // " :6" gives one entry its own strength
});

// or for one stream only; an empty list switches them off for that stream
const stream = asr.createStream({ hotwords: ["ភ្នំពេញ"], hotwordsScore: 4 });
console.log(stream.skippedHotwords);              // entries with characters the model cannot write
```

Hotwords are normalised the way training text was (lower-cased, punctuation removed) and
need `modified_beam_search`. `hotwords` may also be one string with an entry per line, with
`#` starting a comment: the contents of a Python hotwords file.

### Word timestamps

```js
const result = await asr.transcribe(file, { words: true });
for (const w of result.words) console.log(w.start, w.end, w.text);
// 0.64 1.12 ទូរទស្សន៍
// 1.12 1.6  រាយការណ៍
// 1.6  1.72 ថា

const words = await stream.words();               // a live stream, at any time
const later = await asr.wordsOf(result.segments); // or afterwards, from the segments of a result
```

Khmer is written without spaces between words, so a word splitter decides where each word
ends. One is built in; it is the same code and data as the Python package's, so both give
the same words. Its data file, `khmer_words.json.gz` (1.3 MB), is fetched the first time
words are asked for, from the folder the library's script is in; `khmerWords` sets another
URL. You can call the splitter yourself:

```js
import { loadKhmerWords } from "kiri-asr-js";

const split = await loadKhmerWords();
split("សួស្តីខ្ញុំឈ្មោះគីរី");                     // ["សួស្តី", "ខ្ញុំ", "ឈ្មោះ", "គីរី"]
```

Times are estimates in 40 ms steps, good for subtitles and for highlighting words as they
are spoken. `segment.tokens` has the raw data: every piece of text with the second the
model wrote it. The splitter's weights come from
[khmer-nltk](https://github.com/VietHoang1512/khmer-nltk); see [NOTICE](NOTICE).

### Text helpers

```js
import { normalizeText, cer } from "kiri-asr-js";

normalizeText("សួស្តី។  Hello!");      // 'សួស្តី hello'
cer(reference, hypothesis);            // character error rate in percent, spaces ignored
```

## Options

`KiriASR.load(options)` and `KiriASRWorker.load(options)`:

| Option | Default | Meaning |
|---|---|---|
| `model` | the Hugging Face URL below | a folder URL, or `{ encoder, decoder, joiner, tokens, bpeModel? }` with each file as a URL, `ArrayBuffer`, `Uint8Array` or `Blob` |
| `language` | the model at the top of the folder | `"km"`, `"en"`, `"zh"` or `"vi"`; see [Languages](#languages) |
| `precision` | `"fp32"` | `"int8"` picks `encoder.int8.onnx` etc.: a 68 MB download instead of 252 MB for the default model, slightly less exact |
| `decodingMethod` | `"greedy_search"` | `"modified_beam_search"` is more accurate (4 paths) |
| `blankPenalty` | `0` | higher values drop fewer characters; 1.0 to 2.0 are worth trying with beam search |
| `hotwords` | none | words and phrases to lean towards (needs `modified_beam_search`) |
| `hotwordsScore` | `3` | bonus for a complete hotword: 3 gentle, 6 firm |
| `endpointing` | `false` | split the transcript into timed segments at pauses |
| `endpointSilence` | `1.2` | seconds of silence that end a segment |
| `wordSplitter` | built in | for word timestamps: a function from Khmer text to a list of words; `false` for none (`KiriASRWorker` takes only `false`) |
| `khmerWords` | next to the script | URL or bytes of `khmer_words.json.gz`, the built-in splitter's data |
| `numThreads` | `1` | threads for the neural network; see [Threads](#threads) |
| `onProgress` | none | called while the model downloads: `{ file, url, loaded, total, loadedAll, totalAll }` |
| `fetchOptions` | none | passed to `fetch()` for the model files (headers, credentials) |
| `cache` | `false` | `true` keeps the downloaded files in Cache Storage, so they are not downloaded again |
| `wasmPaths` | next to the script | folder URL of `ort-wasm-simd-threaded.wasm`, if it is not served next to the library's script |
| `ort` | onnxruntime-web (WASM) | another onnxruntime JavaScript package to run on, e.g. `onnxruntime-node` (`KiriASR` only) |
| `worker` | `./worker.js` | the worker script URL or a `Worker` (`KiriASRWorker` only) |

`transcribe(audio, { sampleRate, chunkSeconds = 1.0, onPartial })`,
`streamFile(audio, { sampleRate, chunkSeconds = 0.1 })`,
`createStream({ hotwords, hotwordsScore })`.

Names follow the Python package in camelCase. What differs:

- Calls that run the model return promises: `await stream.feed(…)`, `await stream.finish()`.
- `KiriASR.load()` replaces the constructor, because loading is asynchronous.
- There is no `provider` (the backend is WebAssembly), no `revision` (put it in the model
  URL) and no `hotwords_file` (pass the file's text as `hotwords`).
- Several channels are given as a list of channels (`[left, right]`), as Web Audio has them.

## Hosting the model files

A model folder holds (sizes of the small model, `kiritts/kiri-asr-small`; the default medium one is 252 MB, or 68 MB as int8):

| File | fp32 | int8 |
|---|---|---|
| `encoder.onnx` / `encoder.int8.onnx` | 91.4 MB | 26.6 MB |
| `decoder.onnx` / `decoder.int8.onnx` | 2.1 MB | 0.5 MB |
| `joiner.onnx` / `joiner.int8.onnx` | 1.0 MB | 0.3 MB |
| `tokens.txt` | 7 kB | 7 kB |
| `config.json` (optional: which languages the model knows) | 1 kB | 1 kB |
| `bpe.model` (only fetched for beam search; used by hotwords) | 0.2 MB | 0.2 MB |
| **download** | **90.1 MB** | **26.1 MB** |

Put the folder on any static host and pass its URL as `model`. If it is on another origin,
the host must send `Access-Control-Allow-Origin`. A `Content-Length` header makes
`onProgress` report totals. The files are large: serve them with long-lived cache headers,
or pass `cache: true` to keep them in Cache Storage (they are stored under their URL and
never checked for updates, so change the URL when you change the model).

With no `model`, the files are requested from
`https://huggingface.co/kiritts/kiri-asr-medium/resolve/main/`.

onnxruntime-web also needs its own `ort-wasm-simd-threaded.wasm` (14.5 MB). The single-file
build looks for it next to `kiri-asr.js` / `worker.js`, which is where `pnpm build` puts it.
With a bundler, either let the bundler copy it or set `wasmPaths` to a folder that has it.

Word timestamps need `khmer_words.json.gz` (1.3 MB) in the same way: `pnpm build` puts it
next to the scripts, and `khmerWords` points somewhere else.

## Browser support

- Needs WebAssembly with SIMD, ES2022 and (for `KiriASRWorker`) module workers. By the
  browsers' own release notes that is Chrome and Edge 91+, Firefox 114+ and Safari 16.4+;
  it has only been run in a Chromium browser and in Node.
- Non-WAV files are decoded by the browser (`decodeAudioData`), so the formats are the ones
  the browser plays, and the browser resamples them to 16 kHz. WAV files (PCM 8/16/24/32-bit,
  float 32/64-bit) are read by the library itself and resampled by its own resampler, which
  is what the Python package does for every format.
- The microphone needs `https://` or `localhost`.
- Memory: while loading, the model is held twice (the downloaded bytes and onnxruntime's
  copy). `precision: "int8"` is the choice for phones.
- `int8` is smaller, not faster: in WebAssembly it measured slightly slower than fp32
  (real-time factor 0.089 against 0.079).

### Threads

One thread works on any page and is the default. More than one needs a
[cross-origin isolated](https://developer.mozilla.org/docs/Web/API/Window/crossOriginIsolated)
page (`Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy:
require-corp`); without it onnxruntime-web quietly uses one. Threads are workers, and
`KiriASRWorker` would have to start them from inside its own worker; where the browser does
not allow that, loading gives up after 20 s and starts again on one thread, with a warning
on the console. The model is small, so do not expect much: one int8 clip decoded on the page
with 4 threads at about the speed of 1 (real-time factor 0.083 against 0.089).

## Parity with Python

`pnpm test` compares this library with the Python package on 20 clips (14 Khmer, 6 English,
107 s) using the model `kiri-asr-v4-epoch43-avg3`. The reference outputs are in
`test/fixtures/reference.json`; `scripts/make_fixtures.py` regenerates them.

| What | Result |
|---|---|
| Resampler (44.1 k, 8 k, 48 k, 22.05 k → 16 k; 16 k → 44.1 k) | every sample bit-identical |
| Log-mel features | largest difference 1e-6 (one float32 step) |
| ONNX metadata and input shapes read from the file | identical to what Python's onnxruntime reports |
| Final text, fp32: greedy; greedy with blank penalty 1.0; beam; beam with blank penalty 1.0 and 1.5 | 20 of 20 identical, each |
| 44.1 kHz and 8 kHz input, partial transcripts step by step, int16 and stereo input, endpointing segments and their times | identical |
| Hotwords: token ids, context graph bonuses, 16 decodes, per-stream lists | identical |
| Text normalisation and CER | identical |
| Khmer word splitter, 405 texts | identical words |
| Word timestamps, greedy and beam, 4 clips and a live stream with a pause | same tokens and token times, same words; word times within 0.01 s (rounding) |
| English, Chinese and Vietnamese models, fp32: 23 decodes, greedy and beam, with hotwords and with a pause | same text, tokens, token times, segments and words |
| Final text, int8 | 18 of 20 (greedy) and 19 of 20 (beam, blank penalty 1.0) identical; the others differ by 1 to 4 % of their characters |

The int8 difference comes from onnxruntime, not from the port. The quantised encoder rounds
its activations to 8 bits at run time, and onnxruntime's WebAssembly build does not compute
those operators to the same bits as the native build Python uses (for the same input chunk
the encoder outputs differ by up to 0.09, against 3e-6 for fp32). Given Python's exact
feature values and the native onnxruntime (`onnxruntime-node`), this library's int8 output is
identical to Python's on the clips that differ; `test/int8.test.ts` checks that.

## Development

```bash
pnpm install        # exact versions, from pnpm-lock.yaml
pnpm typecheck
pnpm build
pnpm test           # needs the model: KIRI_ASR_MODEL_DIR=/path/to/model pnpm test
```

The tests run in Node on the same code and the same onnxruntime-web WASM backend as the
browser. `KIRI_ASR_MODELS` is the folder with
the language folders. Tests that need model files are skipped, with a warning, if the folder is not
there. `onnxruntime-node` is a dev dependency used only by the int8 test described above.

To rebuild the reference outputs (needs the Python package and the two FLEURS pickles):

```bash
python scripts/make_fixtures.py --model <model dir> --khmer <test_wav.pkl> --english <test_wav.pkl>
python scripts/make_language_fixtures.py <folder with en, zh and vn>
```

### Demo

```bash
pnpm build
pnpm demo --model /path/to/model        # http://localhost:8791/demo/
```

A page with an audio-file tab and a microphone tab: pick or drop a file and watch the
transcript grow, choose greedy or beam search, blank penalty, hotwords, precision, and see
the audio length, decoding time and real-time factor. "Play it through the microphone path"
feeds the chosen file through the same capture code a microphone uses, for testing without
one. Without `--model` (or `KIRI_ASR_MODEL_DIR`) the page uses the default Hugging Face URL.
`--isolated` sends the headers that allow more than one thread.

`?audio=<url>&run=1` loads and transcribes an audio file straight away, e.g.
`http://localhost:8791/demo/?audio=/test/fixtures/wav/km_0281.wav&run=1`; `language=en`, `method=beam`,
`penalty=1.0`, `precision=int8`, `threads=4` and `worker=0` preset the settings.

### Next.js app

[`../kiri-asr-next`](../kiri-asr-next) is a separate Next.js project built on this library:
a page that recognises files and the microphone in the browser, a route that serves the
model files, and a `POST /api/transcribe` endpoint that runs the same library on the server.

## What is inside

| File | Job |
|---|---|
| `src/model/` | the model implementation, the same split as the Python package's `kiri_asr/model/` |
| `src/model/resample.ts` | converts any sample rate to 16 kHz |
| `src/model/fft.ts`, `src/model/features.ts` | turn audio into 80-band log-mel features |
| `src/model/engine.ts` | runs the three ONNX files chunk by chunk and picks the tokens |
| `src/model/hotwords.ts` | splits hotwords into the model's tokens and matches them during the search |
| `src/model/protobuf.ts`, `src/model/onnx-meta.ts` | read `bpe.model` and the ONNX metadata without a protobuf library |
| `src/model/index.ts` | everything the folder exports, also importable on its own as `kiri-asr-js/model` |
| `src/text.ts` | text normalisation and CER |
| `src/khmer-words.ts`, `src/khmer_words.json.gz` | the Khmer word splitter and its data |
| `src/words.ts` | word timestamps from token times |
| `src/languages.ts` | the languages and their folder names |
| `src/loader.ts` | finds and downloads the model files |
| `src/recognizer.ts` | the public API: `KiriASR`, `Stream` |
| `src/audio.ts`, `src/microphone.ts` | browser audio: file decoding, microphone capture |
| `src/worker.ts`, `src/worker-client.ts` | the Web Worker and `KiriASRWorker` |

## Licence

Apache-2.0, like the Python package. The Khmer word splitter's data comes from khmer-nltk
(Apache-2.0); see [NOTICE](NOTICE).
