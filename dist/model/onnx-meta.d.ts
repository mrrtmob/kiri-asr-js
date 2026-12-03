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
export declare function readOnnxInfo(bytes: Uint8Array | ArrayBuffer): OnnxInfo;
//# sourceMappingURL=onnx-meta.d.ts.map