// The demo page. Plain JavaScript on top of the bundled library (run `pnpm build` first).
//
// Query parameters, handy for testing: ?audio=<url of an audio file> loads that file,
// ?run=1 transcribes it straight away, and language, model, precision, method, penalty, threads,
// worker=0 preset the settings.
import { DEFAULT_LANGUAGE, DEFAULT_MODEL_URL, LANGUAGES, languageCode, KiriASR, KiriASRWorker, decodeAudio, startMicrophone } from "../dist/browser/kiri-asr.js";

const $ = (id) => document.getElementById(id);
const el = {
  language: $("language"), model: $("model"), precision: $("precision"), threads: $("threads"), method: $("method"), penalty: $("penalty"),
  hotwords: $("hotwords"), hotscore: $("hotscore"), silence: $("silence"), endpointing: $("endpointing"),
  useWorker: $("useWorker"), threadsHint: $("threadsHint"), load: $("load"), progress: $("progress"), modelInfo: $("modelInfo"),
  tabFile: $("tabFile"), tabMic: $("tabMic"), panelFile: $("panelFile"), panelMic: $("panelMic"),
  drop: $("drop"), file: $("file"), fileName: $("fileName"), player: $("player"), transcribe: $("transcribe"), asMic: $("asMic"),
  micStart: $("micStart"), micStop: $("micStop"), transcript: $("transcript"), status: $("status"),
  statAudio: $("statAudio"), statElapsed: $("statElapsed"), statRtf: $("statRtf"), statLoad: $("statLoad"),
};

// the transcript box has a fixed height: keep the newest text in view
function showText(text) {
  el.transcript.textContent = text;
  el.transcript.scrollTop = el.transcript.scrollHeight;
}

let asr = null;          // KiriASR or KiriASRWorker
let asrKey = "";         // the settings it was loaded with
let loading = null;
let audioFile = null;    // Blob
let busy = false;
let mic = null;          // { session, stop }

const status = (text, error = false) => {
  el.status.textContent = text;
  el.status.classList.toggle("error", error);
};
const fmt = (n, digits = 2) => (Number.isFinite(n) ? n.toFixed(digits) : "–");
const megabytes = (n) => `${(n / 1048576).toFixed(1)} MB`;

function settings() {
  return {
    language: el.language.value,
    model: el.model.value.trim() || DEFAULT_MODEL_URL,
    precision: el.precision.value,
    numThreads: Math.max(1, Math.trunc(Number(el.threads.value) || 1)),
    decodingMethod: el.method.value,
    blankPenalty: Number(el.penalty.value) || 0,
    endpointing: el.endpointing.checked,
    endpointSilence: Number(el.silence.value) || 1.2,
    hotwordsScore: Number(el.hotscore.value) || 3,
  };
}

/** Loads the model, or loads it again if a setting that is fixed at load time changed. */
async function ensureModel() {
  const s = settings();
  const worker = el.useWorker.checked;
  const key = JSON.stringify([s, worker]);
  if (asr && key === asrKey) return asr;
  if (loading) await loading.catch(() => {});
  if (asr && key === asrKey) return asr;
  loading = (async () => {
    if (asr) (asr.terminate ? asr.terminate() : await asr.release());
    asr = null;
    el.progress.hidden = false;
    el.progress.removeAttribute("value");
    el.modelInfo.textContent = "Downloading the model…";
    const t0 = performance.now();
    const options = {
      ...s,
      onProgress: (p) => {
        if (p.totalAll > 0) {
          el.progress.max = p.totalAll;
          el.progress.value = p.loadedAll;
        }
        el.modelInfo.textContent = `Downloading the model… ${megabytes(p.loadedAll)}${p.totalAll ? " of " + megabytes(p.totalAll) : ""}`;
        if (p.totalAll > 0 && p.loadedAll >= p.totalAll) el.modelInfo.textContent = `Downloaded ${megabytes(p.totalAll)}. Starting the model…`;
      },
    };
    try {
      asr = worker ? await KiriASRWorker.load(options) : await KiriASR.load(options);
      asrKey = key;
      const seconds = (performance.now() - t0) / 1000;
      el.statLoad.textContent = fmt(seconds, 1);
      el.modelInfo.textContent = `Model ready: ${LANGUAGES[s.language].name}, ${s.precision}, ${s.decodingMethod === "greedy_search" ? "greedy" : "beam search"}` +
        `${s.blankPenalty ? ", blank penalty " + s.blankPenalty : ""}, ${worker ? "in a worker" : "on the page"}.`;
    } catch (e) {
      el.modelInfo.textContent = "The model could not be loaded.";
      throw e;
    } finally {
      el.progress.hidden = true;
      loading = null;
    }
    return asr;
  })();
  return loading;
}

/** A stream with the hotwords from the box. They need beam search; with greedy they are left out. */
async function newStream(recogniser) {
  const lines = el.hotwords.value.split("\n").filter((l) => l.trim());
  if (lines.length && el.method.value !== "modified_beam_search") {
    status("Hotwords need beam search: they are not used with greedy decoding.");
    return recogniser.createStream();
  }
  const stream = await recogniser.createStream({ hotwords: lines, hotwordsScore: Number(el.hotscore.value) || 3 });
  if (stream.skippedHotwords.length) status(`Hotwords the model cannot write were skipped: ${stream.skippedHotwords.join(", ")}`);
  return stream;
}

function showStats(audioSeconds, elapsedSeconds) {
  el.statAudio.textContent = fmt(audioSeconds, 2);
  el.statElapsed.textContent = fmt(elapsedSeconds, 2);
  el.statRtf.textContent = audioSeconds > 0 ? fmt(elapsedSeconds / audioSeconds, 3) : "–";
}

function setBusy(on) {
  busy = on;
  el.transcribe.disabled = on || !audioFile;
  el.asMic.disabled = on || !audioFile;
  el.micStart.disabled = on;
  el.load.disabled = on;
}

// ---- audio file ----------------------------------------------------------------------
function chooseFile(blob, name) {
  audioFile = blob;
  el.fileName.textContent = name;
  el.player.src = URL.createObjectURL(blob);
  el.player.hidden = false;
  el.transcribe.disabled = busy;
  el.asMic.disabled = busy;
}

async function transcribeFile() {
  if (!audioFile || busy) return;
  setBusy(true);
  el.transcript.textContent = "";
  status("");
  try {
    const recogniser = await ensureModel();
    status("Decoding the audio file…");
    const { samples, sampleRate } = await decodeAudio(audioFile);
    const stream = await newStream(recogniser);
    const duration = samples.length / sampleRate;
    const step = Math.max(1, Math.trunc(sampleRate * 0.5));
    status("Recognising…");
    let elapsed = 0;
    for (let i = 0; i < samples.length; i += step) {
      const t0 = performance.now();
      showText(await stream.feed(samples.subarray(i, i + step), sampleRate));
      elapsed += performance.now() - t0;
      showStats(Math.min(duration, (i + step) / sampleRate), elapsed / 1000);
      await new Promise((r) => setTimeout(r, 0));      // let the page paint
    }
    const t0 = performance.now();
    showText(await stream.finish());
    elapsed += performance.now() - t0;
    showStats(duration, elapsed / 1000);
    if (!el.status.textContent.startsWith("Hotwords")) status("Done.");
  } catch (e) {
    console.error(e);
    status(e.message || String(e), true);
  } finally {
    setBusy(false);
  }
}

// ---- microphone ------------------------------------------------------------------------
async function startRecording(mediaStream, audioContext, onReady) {
  if (busy) return;
  setBusy(true);
  el.transcript.textContent = "";
  status("");
  try {
    const recogniser = await ensureModel();
    const stream = await newStream(recogniser);
    const started = performance.now();
    const session = await startMicrophone(stream, {
      mediaStream, audioContext,
      onPartial: (text) => {
        showText(text);
        el.statAudio.textContent = fmt((performance.now() - started) / 1000, 1);
      },
      onError: (e) => status(e.message || String(e), true),
    });
    mic = { session, started };
    el.micStop.disabled = false;
    el.statElapsed.textContent = el.statRtf.textContent = "–";
    status(`Listening (${session.sampleRate} Hz, ${session.mode})…`);
    onReady?.();
  } catch (e) {
    console.error(e);
    status(e.name === "NotAllowedError" ? "The browser did not allow the microphone." : e.message || String(e), true);
    setBusy(false);
  }
}

async function stopRecording() {
  if (!mic) return;
  const { session, started } = mic;
  mic = null;
  el.micStop.disabled = true;
  status("Finishing…");
  try {
    showText(await session.stop());
    el.statAudio.textContent = fmt((performance.now() - started) / 1000, 1);
    status("Done.");
  } catch (e) {
    console.error(e);
    status(e.message || String(e), true);
  } finally {
    setBusy(false);
  }
}

/** Plays the chosen file into the same code path a microphone uses: for testing without one. */
async function playThroughMicrophonePath() {
  if (!audioFile || busy) return;
  const ctx = new AudioContext();
  try {
    const buffer = await ctx.decodeAudioData(await audioFile.arrayBuffer());
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    const destination = ctx.createMediaStreamDestination();
    source.connect(destination);
    source.onended = () => setTimeout(async () => {
      await stopRecording();
      await ctx.close();
    }, 400);
    await startRecording(destination.stream, ctx, () => source.start());
    if (!mic) await ctx.close();
  } catch (e) {
    console.error(e);
    status(e.message || String(e), true);
    await ctx.close().catch(() => {});
  }
}

// ---- wiring ------------------------------------------------------------------------------
function selectTab(file) {
  el.tabFile.setAttribute("aria-selected", String(file));
  el.tabMic.setAttribute("aria-selected", String(!file));
  el.panelFile.hidden = !file;
  el.panelMic.hidden = file;
}
el.tabFile.addEventListener("click", () => selectTab(true));
el.tabMic.addEventListener("click", () => selectTab(false));

el.drop.addEventListener("click", () => el.file.click());
el.drop.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    el.file.click();
  }
});
el.file.addEventListener("change", () => {
  const f = el.file.files[0];
  if (f) {
    chooseFile(f, f.name);
    transcribeFile();
  }
});
for (const type of ["dragenter", "dragover"]) {
  el.drop.addEventListener(type, (e) => {
    e.preventDefault();
    el.drop.classList.add("over");
  });
}
for (const type of ["dragleave", "drop"]) {
  el.drop.addEventListener(type, (e) => {
    e.preventDefault();
    el.drop.classList.remove("over");
  });
}
el.drop.addEventListener("drop", (e) => {
  const f = e.dataTransfer.files[0];
  if (f) {
    chooseFile(f, f.name);
    transcribeFile();
  }
});
el.transcribe.addEventListener("click", transcribeFile);
el.asMic.addEventListener("click", playThroughMicrophonePath);
el.micStart.addEventListener("click", () => startRecording());
el.micStop.addEventListener("click", stopRecording);
el.load.addEventListener("click", async () => {
  setBusy(true);
  try {
    await ensureModel();
    status("");
  } catch (e) {
    console.error(e);
    status(e.message || String(e), true);
  } finally {
    setBusy(false);
  }
});

for (const [code, { name }] of Object.entries(LANGUAGES)) el.language.append(new Option(name, code));
el.language.addEventListener("change", () => {
  el.transcript.lang = el.hotwords.lang = el.language.value;
});

async function init() {
  const params = new URLSearchParams(location.search);
  el.language.value = params.get("language") ? languageCode(params.get("language")) : DEFAULT_LANGUAGE;
  el.language.dispatchEvent(new Event("change"));
  let config = {};
  try {
    const r = await fetch("./config.json");
    if (r.ok) config = await r.json();
  } catch {
    // not served by demo/serve.mjs: use the default model
  }
  el.model.value = params.get("model") || config.model || DEFAULT_MODEL_URL;
  if (params.get("precision")) el.precision.value = params.get("precision");
  if (params.get("method")) el.method.value = params.get("method") === "beam" ? "modified_beam_search" : params.get("method");
  if (params.get("penalty")) el.penalty.value = params.get("penalty");
  if (params.get("threads")) el.threads.value = params.get("threads");
  if (params.get("worker") === "0") el.useWorker.checked = false;
  el.threadsHint.textContent = self.crossOriginIsolated
    ? "This page is cross-origin isolated: more than one thread can be used."
    : "More than one thread needs a cross-origin isolated page (serve.mjs --isolated); here one is used.";
  const audio = params.get("audio");
  if (audio) {
    try {
      const r = await fetch(audio);
      if (!r.ok) throw new Error(`Could not load ${audio}: HTTP ${r.status}`);
      chooseFile(await r.blob(), audio.split("/").pop());
      if (params.get("run") === "1") transcribeFile();
    } catch (e) {
      status(e.message || String(e), true);
    }
  }
}
init();
