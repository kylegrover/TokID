/**
 * Core encode/decode logic for converting between byte arrays and
 * token-aligned representations using arbitrary alphabets.
 *
 * Uses BigInt for arbitrary-precision base conversion:
 *   bytes (base-256) <-> alphabet indices (base-N)
 */

/** Convert a Uint8Array to a BigInt (big-endian). */
export function bytesToBigInt(bytes: Uint8Array): bigint {
  let result = 0n;
  for (const byte of bytes) {
    result = (result << 8n) | BigInt(byte);
  }
  return result;
}

/** Convert a BigInt back to a Uint8Array of a given byte length (big-endian). */
export function bigIntToBytes(value: bigint, byteLength: number): Uint8Array {
  const bytes = new Uint8Array(byteLength);
  for (let i = byteLength - 1; i >= 0; i--) {
    bytes[i] = Number(value & 0xFFn);
    value >>= 8n;
  }
  return bytes;
}

/**
 * How many symbols from an alphabet of size `alphabetSize` are needed
 * to represent `bitCount` bits of data?
 */
export function symbolCount(bitCount: number, alphabetSize: number): number {
  const bitsPerSymbol = Math.log2(alphabetSize);
  return Math.ceil(bitCount / bitsPerSymbol);
}

/**
 * Encode a byte array into an array of indices into an alphabet of the given size.
 * The output is zero-padded on the left to the expected symbol count.
 */
export function encodeToIndices(
  bytes: Uint8Array,
  alphabetSize: number,
): number[] {
  const base = BigInt(alphabetSize);
  let value = bytesToBigInt(bytes);
  const count = symbolCount(bytes.length * 8, alphabetSize);

  const indices: number[] = [];
  while (value > 0n) {
    indices.push(Number(value % base));
    value /= base;
  }

  // Pad to expected length
  while (indices.length < count) {
    indices.push(0);
  }

  // Indices were collected LSB-first; reverse for MSB-first output
  indices.reverse();
  return indices;
}

/**
 * Decode an array of alphabet indices back into a byte array.
 */
export function decodeFromIndices(
  indices: number[],
  alphabetSize: number,
  byteLength: number,
): Uint8Array {
  const base = BigInt(alphabetSize);
  let value = 0n;
  for (const idx of indices) {
    value = value * base + BigInt(idx);
  }
  return bigIntToBytes(value, byteLength);
}
