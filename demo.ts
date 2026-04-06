/**
 * Quick demo — run with: npx tsx demo.ts
 */
import { generate, fromUuid, toUuid, tokenCost } from "./src/index.js";

console.log("=== TokID demo ===\n");

// --- Token cost comparison ---
console.log("Token cost for 128-bit ID:");
for (const mode of ["words", "dense", "hex"] as const) {
  const cost = tokenCost(128, mode);
  console.log(`  ${mode.padEnd(6)} → ${cost.description}`);
}

console.log();

// --- Generate random IDs ---
console.log("Random 128-bit IDs:");
console.log(`  words: ${generate({ mode: "words" })}`);
console.log(`  dense: ${generate({ mode: "dense" })}`);
console.log(`  hex:   ${generate({ mode: "hex" })}`);

console.log();

// --- UUID roundtrip ---
const uuid = "550e8400-e29b-41d4-a716-446655440000";
console.log(`UUID roundtrip:`);
console.log(`  original:  ${uuid}`);

const wordsId = fromUuid(uuid, { mode: "words" });
console.log(`  as words:  ${wordsId}`);
console.log(`  back:      ${toUuid(wordsId, { mode: "words" })}`);

const denseId = fromUuid(uuid, { mode: "dense" });
console.log(`  as dense:  ${denseId}`);
console.log(`  back:      ${toUuid(denseId, { mode: "dense" })}`);

console.log();

// --- Different bit sizes ---
console.log("Different bit sizes (words mode):");
for (const bits of [64, 128, 256]) {
  const id = generate({ bits, mode: "words" });
  const words = id.split(" ").length;
  console.log(`  ${bits}-bit (${words} words): ${id}`);
}
