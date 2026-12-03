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
export function eachField(buf: Uint8Array, start: number, end: number, visit: (f: Field) => void): void {
  let pos = start;
  const f: Field = { num: 0, wire: 0, value: 0, start: 0, end: 0 };
  const varint = (): number => {
    // numbers, not 32-bit integer operations: offsets and lengths can pass 2^31
    let value = 0;
    let scale = 1;
    for (;;) {
      if (pos >= end) throw new Error("protobuf: truncated varint");
      const b = buf[pos++]!;
      value += (b & 0x7f) * scale;
      if (!(b & 0x80)) return value;
      scale *= 128;
    }
  };
  while (pos < end) {
    const key = varint();
    f.num = Math.floor(key / 8);
    f.wire = key % 8;
    f.value = 0;
    if (f.wire === 0) {
      f.value = varint();
      f.start = f.end = pos;
    } else if (f.wire === 1) {
      f.start = pos;
      f.end = pos += 8;
    } else if (f.wire === 2) {
      const n = varint();
      f.start = pos;
      f.end = pos += n;
    } else if (f.wire === 5) {
      f.start = pos;
      f.end = pos += 4;
    } else {
      throw new Error(`protobuf: unsupported wire type ${f.wire}`);
    }
    if (pos > end) throw new Error("protobuf: field runs past the end of the message");
    visit(f);
  }
}

const utf8 = new TextDecoder("utf-8");

export function readString(buf: Uint8Array, start: number, end: number): string {
  return utf8.decode(buf.subarray(start, end));
}

/** A varint read as a signed 64-bit value (protobuf int64): 2^64 - 1 is -1. */
export function toSigned(value: number): number {
  return value >= 2 ** 63 ? value - 2 ** 64 : value;
}
