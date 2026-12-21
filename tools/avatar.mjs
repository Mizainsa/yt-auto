// Generates Open Peeps (CC0, Pablo Stanley) character SVGs with DiceBear.
// Input (stdin): JSON array of {id, seed, options}
// Output (stdout): JSON object {id: svgString}
import { createAvatar } from '@dicebear/core';
import { openPeeps } from '@dicebear/collection';

const chunks = [];
for await (const c of process.stdin) chunks.push(c);
const items = JSON.parse(Buffer.concat(chunks).toString('utf8') || '[]');

const out = {};
for (const it of items) {
  const opts = { seed: String(it.seed || it.id), ...(it.options || {}) };
  out[it.id] = createAvatar(openPeeps, opts).toString();
}
process.stdout.write(JSON.stringify(out));
