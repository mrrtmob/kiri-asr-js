import * as ort from "onnxruntime-web/wasm";
import { describe, expect, it } from "vitest";
import { readOnnxInfo } from "../src/index.js";
import { HAS_MODEL, modelFile, reference } from "./helpers.js";

// how Python's onnxruntime names element types
const PY_TYPE: Record<string, string> = { float32: "tensor(float)", int64: "tensor(int64)" };

describe.skipIf(!HAS_MODEL)("reading ONNX files", () => {
  for (const [file, want] of Object.entries<any>(reference.onnx)) {
    it(`${file}: metadata and shapes as Python's onnxruntime reports them`, () => {
      const info = readOnnxInfo(modelFile(file));
      expect(info.metadata).toEqual(want.metadata);
      expect(info.inputs.map((i) => ({ name: i.name, shape: i.shape, type: PY_TYPE[i.type] }))).toEqual(want.inputs);
      expect(info.outputs.map((i) => ({ name: i.name, shape: i.shape, type: PY_TYPE[i.type] }))).toEqual(want.outputs);
    });
  }

  it("agrees with what onnxruntime-web reports for the encoder inputs", async () => {
    const bytes = modelFile("encoder.int8.onnx");
    const info = readOnnxInfo(bytes);
    ort.env.wasm.numThreads = 1;
    const session = await ort.InferenceSession.create(bytes);
    expect(info.inputs.map((i) => i.name)).toEqual([...session.inputNames]);
    expect(info.outputs.map((i) => i.name)).toEqual([...session.outputNames]);
    const meta = (session as unknown as { inputMetadata?: { name: string; type: string; shape: (number | string)[] }[] }).inputMetadata;
    if (meta) {
      expect(info.inputs).toEqual(meta.map((m) => ({ name: m.name, type: m.type, shape: m.shape })));
    }
    expect((session as unknown as { metadata?: unknown }).metadata).toBeUndefined();   // why the file is parsed by hand
    await session.release();
  });

  it("rejects something that is not an ONNX file", () => {
    expect(() => readOnnxInfo(modelFile("tokens.txt"))).toThrow();
  });
});
