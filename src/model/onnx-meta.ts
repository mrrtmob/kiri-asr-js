/**
 * Reads what the recogniser needs to know about an ONNX file straight from its bytes:
 * the custom metadata (onnxruntime-web does not expose it) and the names, element types
 * and shapes of the graph inputs and outputs.
 *
 * Only the top of the protobuf tree is walked; weights are skipped, not copied.
 */
import { eachField, readString, toSigned } from "./protobuf.js";

export interface OnnxValueInfo {
  name: string;
  /** Element type as onnxruntime-web names it, e.g. "float32", "int64". */
  type: string;
  /** Fixed sizes as numbers, symbolic sizes as their names (e.g. "N"). */
  shape: (number | string)[];
}

export interface OnnxInfo {
  /** ModelProto.metadata_props: the "custom metadata map" of onnxruntime. */
  metadata: Record<string, string>;
  /** Graph inputs that are not weights. */
  inputs: OnnxValueInfo[];
  outputs: OnnxValueInfo[];
}

// TensorProto.DataType -> the name onnxruntime-web uses
const ELEM_TYPES: Record<number, string> = {
  1: "float32", 2: "uint8", 3: "int8", 4: "uint16", 5: "int16", 6: "int32", 7: "int64", 8: "string",
  9: "bool", 10: "float16", 11: "float64", 12: "uint32", 13: "uint64",
};

function valueInfo(buf: Uint8Array, start: number, end: number): OnnxValueInfo {
  const info: OnnxValueInfo = { name: "", type: "", shape: [] };
  eachField(buf, start, end, (f) => {
    if (f.num === 1 && f.wire === 2) info.name = readString(buf, f.start, f.end);
    else if (f.num === 2 && f.wire === 2) {                          // TypeProto type = 2
      eachField(buf, f.start, f.end, (t) => {
        if (t.num !== 1 || t.wire !== 2) return;                     // TypeProto.Tensor tensor_type = 1
        eachField(buf, t.start, t.end, (tt) => {
          if (tt.num === 1 && tt.wire === 0) info.type = ELEM_TYPES[tt.value] ?? `type${tt.value}`;
          else if (tt.num === 2 && tt.wire === 2) {                  // TensorShapeProto shape = 2
            eachField(buf, tt.start, tt.end, (d) => {
              if (d.num !== 1 || d.wire !== 2) return;               // repeated Dimension dim = 1
              let dim: number | string = "";                         // no value and no name: unknown size
              eachField(buf, d.start, d.end, (dd) => {
                if (dd.num === 1 && dd.wire === 0) dim = toSigned(dd.value);            // dim_value
                else if (dd.num === 2 && dd.wire === 2) dim = readString(buf, dd.start, dd.end);   // dim_param
              });
              info.shape.push(dim);
            });
          }
        });
      });
    }
  });
  return info;
}

export function readOnnxInfo(bytes: Uint8Array | ArrayBuffer): OnnxInfo {
  const buf = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const metadata: Record<string, string> = {};
  const inputs: OnnxValueInfo[] = [];
  const outputs: OnnxValueInfo[] = [];
  const weights = new Set<string>();
  let sawGraph = false;
  eachField(buf, 0, buf.length, (f) => {
    if (f.wire !== 2) return;
    if (f.num === 14) {                                              // repeated StringStringEntryProto metadata_props = 14
      let key = "";
      let value = "";
      eachField(buf, f.start, f.end, (m) => {
        if (m.num === 1 && m.wire === 2) key = readString(buf, m.start, m.end);
        else if (m.num === 2 && m.wire === 2) value = readString(buf, m.start, m.end);
      });
      metadata[key] = value;
    } else if (f.num === 7) {                                        // GraphProto graph = 7
      sawGraph = true;
      eachField(buf, f.start, f.end, (g) => {
        if (g.wire !== 2) return;
        if (g.num === 11) inputs.push(valueInfo(buf, g.start, g.end));          // repeated ValueInfoProto input = 11
        else if (g.num === 12) outputs.push(valueInfo(buf, g.start, g.end));    // repeated ValueInfoProto output = 12
        else if (g.num === 5) {                                                 // repeated TensorProto initializer = 5
          eachField(buf, g.start, g.end, (t) => {
            if (t.num === 8 && t.wire === 2) weights.add(readString(buf, t.start, t.end));   // name = 8
          });
        }
      });
    }
  });
  if (!sawGraph) throw new Error("not an ONNX model file (no graph found)");
  // old exports list the weights among the inputs; onnxruntime does not count those
  return { metadata, inputs: inputs.filter((i) => !weights.has(i.name)), outputs };
}
