"""English, Chinese and Vietnamese output from the Python package, for test/languages.test.ts
(and kiri-asr-core's tests) to compare with.

    python scripts/make_language_fixtures.py MODELS_DIR [--wav DIR] [--out FILE]

MODELS_DIR has a folder per language (en, zh, vn). Writes test/fixtures/languages_reference.json.
The clips are the Khmer and English ones make_fixtures.py wrote, so the Chinese and Vietnamese
text is nonsense. That does not matter here: the ports have to write the same nonsense.
With --wav, every clip of that folder is used instead (names starting with the language's code).
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from kiri_asr import KiriASR

FIXTURES = Path(__file__).resolve().parent.parent / "test" / "fixtures"
CLIPS = {"en": ["en_0270.wav", "en_0315.wav", "km_0281.wav"], "zh": ["en_0270.wav", "km_0281.wav"],
         "vi": ["en_0270.wav", "km_0281.wav"]}
HOTWORDS = {"en": ["aero smith", "springbok"], "zh": ["你好"], "vi": ["xin chào"]}

# without it the Vietnamese model rightly writes nothing for these clips, and there is nothing to compare
BLANK_PENALTY = {"vi": 5.0}


def read(path):
    return sf.read(str(path), dtype="float32")


def run(job):
    models, wav, language, method, precision, clips, penalty = job
    settings = {"language": language, "decoding_method": method, "precision": precision, "blank_penalty": penalty}
    asr = KiriASR(models, **settings)
    base = {"penalty": penalty, "language": language, "method": method, "precision": precision}
    out = []

    def case(files, stream, feed, **more):
        for x, sr, step in feed:
            for i in range(0, len(x), step):
                stream.feed(x[i:i + step], sr)
        text = stream.finish()
        out.append({**base, "files": files, **more, "text": text,
                    "segments": [[round(s.start, 2), round(s.end, 2), s.text] for s in stream.segments],
                    "tokens": [[p, round(t, 2)] for s in stream.segments for p, t in s.tokens],
                    "words": [[w.text, w.start, w.end] for w in stream.words]})

    for name in clips:
        x, sr = read(wav / name)
        case([name], asr.create_stream(), [(x, sr, sr)])
    if method == "modified_beam_search":
        x, sr = read(wav / clips[0])
        case([clips[0]], asr.create_stream(hotwords=HOTWORDS[language], hotwords_score=6), [(x, sr, sr)],
             hotwords=HOTWORDS[language])
    if len(clips) > 1:                             # two clips with a pause between them, 0.1 s at a time
        asr = KiriASR(models, **settings, endpointing=True)
        (a, sr), (b, _) = read(wav / clips[0]), read(wav / clips[1])
        case(clips[:2], asr.create_stream(), [(x, sr, sr // 10) for x in (a, np.zeros(2 * sr, np.float32), b)],
             endpointing=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("models", type=Path)
    p.add_argument("--wav", type=Path)
    p.add_argument("--out", type=Path, default=FIXTURES / "languages_reference.json")
    a = p.parse_args()
    clips = CLIPS if a.wav is None else {c: sorted(f.name for f in a.wav.glob(c + "*.wav")) for c in CLIPS}
    wav = a.wav or FIXTURES / "wav"
    jobs = [(a.models, wav, language, method, precision, clips[language],
             BLANK_PENALTY.get(language, 0.0) if a.wav is None else 0.0) for language in clips
            for method in ("greedy_search", "modified_beam_search")
            for precision in (("fp32",) if a.wav is None else ("fp32", "int8"))]
    with ProcessPoolExecutor(4) as pool:
        cases = [c for r in pool.map(run, jobs) for c in r]
    a.out.write_text(json.dumps(cases, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(cases), "cases")


if __name__ == "__main__":
    main()
