/**
 * Dense mode alphabet: 256 PascalCase short words (8 bits per token).
 *
 * Strategy: Each word starts with a capital letter and is 3-4 chars.
 * When concatenated (e.g., "TheFoxRanFar"), most BPE tokenizers will
 * split at the uppercase boundaries because they learned these as
 * space-prefixed lowercase words, not mid-word capitalized fragments.
 *
 * This is EXPERIMENTAL — tokenization depends on the specific model.
 * The words mode is guaranteed to work across all tokenizers.
 *
 * 256 entries = 8 bits per symbol.
 * 128-bit ID = 16 symbols, e.g.: "AceBoxCupDogElfFoxGumHatIceJamKeyLapMapNetOakPan"
 */
export const DENSE_TOKENS: readonly string[] = [
  // --- 3-letter words (most compact) ---
  "Ace", "Act", "Add", "Age", "Aid", "Aim", "Air", "Ale",
  "All", "Ant", "Any", "Ape", "Arc", "Are", "Ark", "Arm",
  "Art", "Ask", "Ate", "Awe", "Axe", "Bad", "Bag", "Ban",
  "Bar", "Bat", "Bay", "Bed", "Bet", "Big", "Bin", "Bit",
  "Bow", "Box", "Boy", "Bud", "Bug", "Bus", "But", "Buy",
  "Cab", "Can", "Cap", "Car", "Cat", "Cop", "Cow", "Cry",
  "Cup", "Cut", "Dam", "Day", "Den", "Dew", "Did", "Dig",
  "Dim", "Dip", "Dog", "Dot", "Dry", "Dub", "Due", "Dug",
  "Dye", "Ear", "Eat", "Egg", "Ego", "Elm", "Emu", "End",
  "Era", "Eve", "Eye", "Fan", "Far", "Fat", "Fax", "Fed",
  "Few", "Fig", "Fin", "Fit", "Fix", "Fly", "Fog", "For",
  "Fox", "Fry", "Fun", "Fur", "Gag", "Gap", "Gas", "Gel",
  "Gem", "Get", "Got", "Gum", "Gun", "Gut", "Guy", "Gym",
  "Had", "Ham", "Has", "Hat", "Hay", "Hen", "Her", "Hid",
  "Him", "Hip", "His", "Hit", "Hog", "Hop", "Hot", "How",
  "Hub", "Hue", "Hug", "Hum", "Hut", "Ice", "Ill", "Imp",
  "Ink", "Inn", "Ion", "Ire", "Ivy", "Jab", "Jam", "Jar",
  "Jaw", "Jay", "Jet", "Job", "Jog", "Joy", "Jug", "Jut",
  "Keg", "Key", "Kid", "Kin", "Kit", "Lab", "Lad", "Lag",
  "Lap", "Law", "Lay", "Led", "Leg", "Len", "Let", "Lid",
  "Lip", "Lit", "Log", "Lot", "Low", "Lug", "Mad", "Man",
  "Map", "Mat", "Max", "May", "Men", "Met", "Mid", "Mix",
  "Mob", "Mod", "Mom", "Mop", "Mow", "Mud", "Mug", "Nap",
  "Net", "New", "Nil", "Nip", "Nit", "Nod", "Nor", "Not",
  "Now", "Nun", "Nut", "Oak", "Oar", "Oat", "Odd", "Off",
  "Oil", "Old", "One", "Opt", "Orb", "Ore", "Our", "Out",
  "Owe", "Owl", "Own", "Pad", "Pan", "Pat", "Paw", "Pay",
  "Pea", "Peg", "Pen", "Per", "Pet", "Pie", "Pig", "Pin",
  "Pit", "Ply", "Pod", "Pop", "Pot", "Pro", "Pub", "Pun",
  "Pup", "Put", "Rag", "Ram", "Ran", "Rap", "Rat", "Raw",
  "Ray", "Red", "Ref", "Rib", "Rid", "Rig", "Rim", "Rip",
  "Rod", "Row", "Rub", "Rug", "Run", "Rut", "Sad", "Sag",
] as const;

// Validate at module load: must be exactly 256
if (DENSE_TOKENS.length !== 256) {
  throw new Error(
    `Dense token list must have exactly 256 entries, got ${DENSE_TOKENS.length}`,
  );
}

/** Lookup map for decoding: token → index */
const DENSE_INDEX = new Map<string, number>();
for (let i = 0; i < DENSE_TOKENS.length; i++) {
  DENSE_INDEX.set(DENSE_TOKENS[i], i);
}

export function denseEncode(indices: number[]): string {
  return indices.map((i) => DENSE_TOKENS[i]).join("");
}

export function denseDecode(encoded: string): number[] {
  // Split on uppercase boundaries: "AceBoxCup" -> ["Ace", "Box", "Cup"]
  const tokens = encoded.match(/[A-Z][a-z]*/g);
  if (!tokens) throw new Error("Invalid dense-encoded string");
  return tokens.map((t) => {
    const idx = DENSE_INDEX.get(t);
    if (idx === undefined) throw new Error(`Unknown dense token: "${t}"`);
    return idx;
  });
}
