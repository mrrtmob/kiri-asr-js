/** A minimal protobuf reader: enough to walk the fields of a message without a schema. */
export interface Field {
    /** Field number. */
    num: number;
    /** Wire type: 0 varint, 1 fixed 64-bit, 2 length-delimited, 5 fixed 32-bit. */
    wire: number;
    /** Value of a varint field (wire type 0). Exact up to 2^53; larger values lose low bits. */
    value: number;
    /** Start and end offsets of the payload in the buffer (wire types 1, 2 and 5). */
    start: number;
    end: number;
}
/**
 * Calls `visit` for every field of the message stored in buf[start, end).
 * Length-delimited payloads are not copied: the callback gets their offsets.
 */
export declare function eachField(buf: Uint8Array, start: number, end: number, visit: (f: Field) => void): void;
export declare function readString(buf: Uint8Array, start: number, end: number): string;
/** A varint read as a signed 64-bit value (protobuf int64): 2^64 - 1 is -1. */
export declare function toSigned(value: number): number;
//# sourceMappingURL=protobuf.d.ts.map