"""Write the test fixtures: a few WAV clips and what the Python package gives for them.

    python scripts/make_fixtures.py --model <model dir> --khmer <test_wav.pkl> --english <test_wav.pkl>

The pickles are lists of (id, reference text, float32 waveform at 16 kHz). The clips are
stored as 16-bit WAV, and every Python result is computed from the stored 16-bit audio, so
JavaScript and Python see exactly the same samples.
"""
import argparse
import json
import pickle
import platform
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort

from kiri_asr import KiriASR
from kiri_asr.model.features import fbank
from kiri_asr.model.hotwords import ContextGraph, Tokenizer, build_graph, parse_hotwords
from kiri_asr.model.resample import Resampler
from kiri_asr.text import cer, normalize_text

OUT = Path(__file__).resolve().parent.parent / "test" / "fixtures"


def write_wav(path: Path, pcm: np.ndarray, rate: int) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.astype("<i2").tobytes())


def to_pcm(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x.astype(np.float64) * 32768.0), -32768, 32767).astype(np.int16)


def to_float(pcm: np.ndarray) -> np.ndarray:
    return pcm.astype(np.float32) / 32768.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--khmer", required=True)
    ap.add_argument("--english", required=True)
    ap.add_argument("--num-khmer", type=int, default=14)
    ap.add_argument("--num-english", type=int, default=6)
    args = ap.parse_args()
    model = Path(args.model)
    (OUT / "wav").mkdir(parents=True, exist_ok=True)

    # ---- clips: the shortest ones of each set, to keep the fixtures small ---------------
    clips = []
    for lang, pkl, n in (("km", args.khmer, args.num_khmer), ("en", args.english, args.num_english)):
        with open(pkl, "rb") as f:
            data = pickle.load(f)
        for cid, ref, wav in sorted(data, key=lambda d: (len(d[2]), d[0]))[:n]:
            pcm = to_pcm(wav)
            name = f"{lang}_{int(cid):04d}.wav"
            write_wav(OUT / "wav" / name, pcm, 16000)
            clips.append({"id": int(cid), "lang": lang, "file": name, "ref": ref,
                          "samples": int(len(pcm)), "duration": len(pcm) / 16000, "pcm": pcm})
        del data

    ref: dict = {
        "model": model.name,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "onnxruntime": ort.__version__},
    }

    # ---- final text for several settings -------------------------------------------------
    settings = {
        "greedy_fp32": dict(precision="fp32", decoding_method="greedy_search", blank_penalty=0.0),
        "greedy_bp1_fp32": dict(precision="fp32", decoding_method="greedy_search", blank_penalty=1.0),
        "beam_fp32": dict(precision="fp32", decoding_method="modified_beam_search", blank_penalty=0.0),
        "beam_bp1_fp32": dict(precision="fp32", decoding_method="modified_beam_search", blank_penalty=1.0),
        "beam_bp1.5_fp32": dict(precision="fp32", decoding_method="modified_beam_search", blank_penalty=1.5),
        "greedy_int8": dict(precision="int8", decoding_method="greedy_search", blank_penalty=0.0),
        "beam_bp1_int8": dict(precision="int8", decoding_method="modified_beam_search", blank_penalty=1.0),
    }
    ref["settings"] = settings
    for c in clips:
        c["out"] = {}
    for key, kw in settings.items():
        asr = KiriASR(str(model), **kw)
        for c in clips:
            c["out"][key] = asr.transcribe(to_float(c["pcm"]), sample_rate=16000).text
        print(key, "done", flush=True)

    # ---- features ------------------------------------------------------------------------
    ref["features"] = []
    for c in (clips[0], clips[-1]):
        f = fbank(to_float(c["pcm"]))
        name = c["file"].replace(".wav", ".fbank.f32")
        f.astype("<f4").tofile(OUT / name)
        ref["features"].append({"file": c["file"], "bin": name, "frames": int(f.shape[0])})
    # a very short signal (shorter than one window) and an empty one
    short = to_float(clips[0]["pcm"][8000:8250])
    f = fbank(short)
    f.astype("<f4").tofile(OUT / "short.fbank.f32")
    ref["features_short"] = {"file": clips[0]["file"], "from": 8000, "to": 8250, "bin": "short.fbank.f32", "frames": int(f.shape[0])}

    # features of three whole streams (audio plus the 0.66 s of silence finish() appends). The
    # quantised model is tested with these exact numbers; see test/int8.test.ts for why.
    ref["stream_features"] = []
    by_name = {c["file"]: c for c in clips}
    chosen = [by_name[n] for n in ("km_0299.wav", "en_0315.wav", "en_0270.wav") if n in by_name] or clips[-3:]
    for c in chosen:
        f = fbank(np.concatenate([to_float(c["pcm"]), np.zeros(int(0.66 * 16000), np.float32)]))
        name = c["file"].replace(".wav", ".stream.f32")
        f.astype("<f4").tofile(OUT / name)
        ref["stream_features"].append({"file": c["file"], "bin": name, "frames": int(f.shape[0])})

    # ---- resampler -----------------------------------------------------------------------
    ref["resample"] = []
    src = to_float(clips[0]["pcm"])
    for rate_in, rate_out, n in ((44100, 16000, 44100 * 2), (8000, 16000, 8000 * 2), (48000, 16000, 48000), (22050, 16000, 22050), (16000, 44100, 16000)):
        x = src[:n]
        r = Resampler(rate_in, rate_out)
        y = np.concatenate([r.feed(x), r.flush()])
        name = f"resample_{rate_in}_{rate_out}.f32"
        y.astype("<f4").tofile(OUT / name)
        ref["resample"].append({"file": clips[0]["file"], "rate_in": rate_in, "rate_out": rate_out,
                                "n_in": int(len(x)), "n_out": int(len(y)), "bin": name, "half": r.half})

    # ---- a clip that really is at another sample rate, decoded through the resampler ------
    ref["other_rates"] = []
    for rate in (44100, 8000):
        c = clips[1]
        r = Resampler(16000, rate)
        x = to_float(c["pcm"])
        pcm = to_pcm(np.concatenate([r.feed(x), r.flush()]))
        name = c["file"].replace(".wav", f"_{rate}.wav")
        write_wav(OUT / "wav" / name, pcm, rate)
        entry = {"file": name, "rate": rate, "samples": int(len(pcm)), "out": {}}
        for key in ("greedy_fp32", "beam_bp1_fp32"):
            entry["out"][key] = KiriASR(str(model), **settings[key]).transcribe(to_float(pcm), sample_rate=rate).text
        ref["other_rates"].append(entry)

    # ---- the transcript as it grows (0.1 s pieces), and integer / stereo input ------------
    asr = KiriASR(str(model), **settings["greedy_fp32"])
    c = clips[2]
    x = to_float(c["pcm"])
    stream = asr.create_stream()
    partials, last = [], None
    for i in range(0, len(x), 1600):
        t = stream.feed(x[i:i + 1600], 16000)
        if t != last:
            partials.append(t)
            last = t
    t = stream.finish()
    if t != last:
        partials.append(t)
    ref["partials"] = {"file": c["file"], "chunk_samples": 1600, "setting": "greedy_fp32", "texts": partials}
    ref["int16_input"] = {"file": c["file"], "setting": "greedy_fp32",
                          "text": asr.transcribe(c["pcm"], sample_rate=16000).text}
    stereo = np.stack([x, 0.5 * x], axis=1)
    ref["stereo_input"] = {"file": c["file"], "setting": "greedy_fp32", "right_gain": 0.5,
                           "text": asr.transcribe(stereo, sample_rate=16000).text}

    # ---- endpointing: two clips with a pause between them ---------------------------------
    a, b = clips[3], clips[4]
    gap = 2.0
    joined = np.concatenate([to_float(a["pcm"]), np.zeros(int(gap * 16000), np.float32), to_float(b["pcm"])])
    ref["endpointing"] = []
    for key, silence in (("greedy_fp32", 1.2), ("beam_bp1_fp32", 0.8)):
        asr = KiriASR(str(model), endpointing=True, endpoint_silence=silence, **settings[key])
        res = asr.transcribe(joined, sample_rate=16000, chunk_seconds=0.1)
        ref["endpointing"].append({
            "files": [a["file"], b["file"]], "gap_seconds": gap, "setting": key, "endpoint_silence": silence,
            "chunk_seconds": 0.1, "text": res.text, "duration": res.duration,
            "segments": [{"start": s.start, "end": s.end, "text": s.text} for s in res.segments]})

    # ---- hotwords --------------------------------------------------------------------------
    hot: dict = {}
    words = ["គីរី", "KiriTTS", "សៀមរាប", "ភ្នំពេញ", "kiri tts", "  ព្រះរាជាណាចក្រ កម្ពុជា ", "hello world", "ＡＢＣ",
             "日本", "", "   ", "a", "nyiragongo", "ក", "១២៣", "café"]
    with_bpe = Tokenizer.from_files(model / "tokens.txt", model / "bpe.model")
    without = Tokenizer.from_files(model / "tokens.txt", None)
    hot["tokenizer"] = [{"text": w,
                         "bpe_start": with_bpe.encode(w, True), "bpe_inside": with_bpe.encode(w, False),
                         "tokens_start": without.encode(w, True), "tokens_inside": without.encode(w, False)}
                        for w in words]
    hot["max_len"] = {"bpe": with_bpe.max_len, "tokens": without.max_len}
    lines = ["គីរី", "KiriTTS :2.5", "# a comment", "", "សៀមរាប  # trailing comment", "phrase with :colon inside",
             "bad score :abc", "  spaced   :6  ", "neg :-1.5", "exp :1e1", " :3", "x :"]
    hot["parse"] = {"lines": lines, "default_score": 3.0, "out": [[t, s] for t, s in parse_hotwords(lines, 3.0)]}

    # walk a context graph with a token sequence and record every bonus
    phrases = [("សៀមរាប", 6.0), ("សៀម", 2.0), ("រាបទាប", 4.0), ("ភ្នំពេញ", 3.0), ("ភ្នំ", 5.0), ("kiri", 3.0)]
    graph, skipped = build_graph(phrases, with_bpe, normalize_text)
    sentence = "ខ្ញុំទៅ សៀមរាប និង ភ្នំពេញ សៀមរាបទាប ភ្នំ kiri ki សៀ សៀមរា ភ្នំពេ"
    ids = with_bpe.encode(normalize_text(sentence), True)
    state, bonuses, totals = graph.root, [], []
    for t in ids:
        bonus, state = graph.step(state, t)
        bonuses.append(bonus)
        totals.append(state.total)
    hot["graph_walk"] = {"phrases": [[p, s] for p, s in phrases], "sentence": sentence, "ids": ids,
                         "bonuses": bonuses, "totals": totals, "num_phrases": graph.num_phrases, "skipped": skipped}

    # decodes with hotwords: words taken from each clip's reference text
    hot["decodes"] = []
    beam = settings["beam_bp1_fp32"]
    for c in clips[:6] + clips[-2:]:
        ws = [w for w in normalize_text(c["ref"]).split() if len(w) >= 4]
        ws = sorted(set(ws), key=lambda w: (-len(w), w))[:3] + ["日本語"]
        for score in (3.0, 6.0):
            asr = KiriASR(str(model), hotwords=ws, hotwords_score=score, **beam)
            hot["decodes"].append({"file": c["file"], "hotwords": ws, "hotwords_score": score,
                                   "text": asr.transcribe(to_float(c["pcm"]), sample_rate=16000).text,
                                   "skipped": asr.skipped_hotwords,
                                   "plain": c["out"]["beam_bp1_fp32"]})
    # hotwords given to one stream only, and switched off for one stream
    c = clips[0]
    ws = hot["decodes"][0]["hotwords"]
    asr = KiriASR(str(model), hotwords=ws, hotwords_score=6.0, **beam)
    per_stream = {}
    for name, kw in (("default", {}), ("off", {"hotwords": []}), ("own", {"hotwords": ws[:1] + ["x :9"], "hotwords_score": 4.0})):
        s = asr.create_stream(**kw)
        s.feed(to_float(c["pcm"]), 16000)
        per_stream[name] = s.finish()
    hot["per_stream"] = {"file": c["file"], "hotwords": ws, "hotwords_score": 6.0, "own": ws[:1] + ["x :9"],
                         "own_score": 4.0, "texts": per_stream}
    ref["hotwords"] = hot

    # ---- text ------------------------------------------------------------------------------
    strings = ["សួស្តី ពិភពលោក។", "Hello,   World!", "ខ្ញុំ​ទៅ​ផ្សារ ៕", "école  É", "tab\tand\nnewline",
               "ៗ repetition ៗ", "price: $5 + 3% = ?", "", "   ", "ＡＢＣ　ｄｅｆ", "soft­hyphen ﻿bom", "a\u0085b\u001cc",
               "İstanbul ΣΑΣ", "១២៣ 123", "x\u0000y\u0007z", "emoji 😀 ok", "ក្រុមហ៊ុន «គីរី» (KiriTTS)"]
    strings += [c["ref"] for c in clips[:4]]
    ref["normalize"] = [{"in": s, "out": normalize_text(s)} for s in strings]
    pairs = [("សួស្តី ពិភពលោក", "សួស្តី ពិភពលោក"), ("សួស្តី ពិភពលោក", "សួស្ដី ពិភព"), ("hello world", "helo wrld!"),
             ("abc", ""), ("a", "abcdef"), ("Hello, World", "hello world")]
    pairs += [(c["ref"], c["out"]["greedy_fp32"]) for c in clips]
    ref["cer"] = [{"ref": r, "hyp": h, "cer": cer(r, h)} for r, h in pairs]

    # ---- what onnxruntime reports about the model files -------------------------------------
    ref["onnx"] = {}
    for f in ("encoder.onnx", "encoder.int8.onnx", "decoder.onnx", "decoder.int8.onnx", "joiner.onnx", "joiner.int8.onnx"):
        s = ort.InferenceSession(str(model / f), providers=["CPUExecutionProvider"])
        ref["onnx"][f] = {
            "metadata": s.get_modelmeta().custom_metadata_map,
            "inputs": [{"name": i.name, "shape": i.shape, "type": i.type} for i in s.get_inputs()],
            "outputs": [{"name": o.name, "shape": o.shape, "type": o.type} for o in s.get_outputs()],
        }

    for c in clips:
        del c["pcm"]
    ref["clips"] = clips
    (OUT / "reference.json").write_text(json.dumps(ref, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
