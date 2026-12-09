"""Word timestamps from the Python package, for test/words.test.ts to compare with.

    python scripts/make_word_fixtures.py MODEL_DIR

Writes test/fixtures/words_reference.json. Uses the wav files that make_fixtures.py wrote.
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from kiri_asr import KiriASR

OUT = Path(__file__).resolve().parent.parent / "test" / "fixtures"
SETTINGS = {"greedy_fp32": "greedy_search", "beam_fp32": "modified_beam_search"}
CLIPS = ["km_0281.wav", "km_0299.wav", "km_0056.wav", "en_0270.wav"]


def words(ws):
    return [[w.text, w.start, w.end] for w in ws]


def main() -> None:
    model = sys.argv[1]
    ref = {"clips": [], "endpointing": {}}
    for key, method in SETTINGS.items():
        asr = KiriASR(model, decoding_method=method)
        for i, name in enumerate(CLIPS):
            r = asr.transcribe(str(OUT / "wav" / name))
            if key == "greedy_fp32":
                ref["clips"].append({"file": name, "out": {}})
            ref["clips"][i]["out"][key] = {"text": r.text, "words": words(r.words),
                                           "tokens": [[p, round(t, 2)] for p, t in r.segments[0].tokens]}
    # two clips with a pause between them, fed 0.1 s at a time with endpointing on
    a, sr = sf.read(str(OUT / "wav" / CLIPS[0]), dtype="float32")
    b, _ = sf.read(str(OUT / "wav" / CLIPS[1]), dtype="float32")
    asr = KiriASR(model, endpointing=True)
    stream = asr.create_stream()
    for x in (a, np.zeros(2 * sr, np.float32), b):
        for i in range(0, len(x), 1600):
            stream.feed(x[i:i + 1600], sr)
    stream.finish()
    ref["endpointing"] = {"files": CLIPS[:2], "silence_seconds": 2, "chunk_samples": 1600, "text": stream.text,
                          "segments": [[round(s.start, 2), round(s.end, 2), s.text] for s in stream.segments],
                          "words": words(stream.words)}
    (OUT / "words_reference.json").write_text(json.dumps(ref, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(ref["clips"]), "clips,", len(ref["endpointing"]["segments"]), "segments,", len(ref["endpointing"]["words"]), "words")


if __name__ == "__main__":
    main()
