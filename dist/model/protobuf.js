/** A minimal protobuf reader: enough to walk the fields of a message without a schema. */
/**
 * Calls `visit` for every field of the message stored in buf[start, end).
 * Length-delimited payloads are not copied: the callback gets their offsets.
 */
export function eachField(buf, start, end, visit) {
    let pos = start;
    const f = { num: 0, wire: 0, value: 0, start: 0, end: 0 };
    const varint = () => {
        // numbers, not 32-bit integer operations: offsets and lengths can pass 2^31
        let value = 0;
        let scale = 1;
        for (;;) {
            if (pos >= end)
                throw new Error("protobuf: truncated varint");
            const b = buf[pos++];
            value += (b & 0x7f) * scale;
            if (!(b & 0x80))
                return value;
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
        }
        else if (f.wire === 1) {
            f.start = pos;
            f.end = pos += 8;
        }
        else if (f.wire === 2) {
            const n = varint();
            f.start = pos;
            f.end = pos += n;
        }
        else if (f.wire === 5) {
            f.start = pos;
            f.end = pos += 4;
        }
        else {
            throw new Error(`protobuf: unsupported wire type ${f.wire}`);
        }
        if (pos > end)
            throw new Error("protobuf: field runs past the end of the message");
        visit(f);
    }
}
const utf8 = new TextDecoder("utf-8");
export function readString(buf, start, end) {
    return utf8.decode(buf.subarray(start, end));
}
/** A varint read as a signed 64-bit value (protobuf int64): 2^64 - 1 is -1. */
export function toSigned(value) {
    return value >= 2 ** 63 ? value - 2 ** 64 : value;
}
//# sourceMappingURL=protobuf.js.map