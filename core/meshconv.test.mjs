import { test } from "node:test";
import assert from "node:assert/strict";
import { applyConvention, determinant3, CONVENTIONS } from "./meshconv.js";
import { signedVolume } from "./meshtopo.js";

const TETRA = Float64Array.from([
  0, 0, 0, 0, 1, 0, 1, 0, 0,
  0, 0, 0, 1, 0, 0, 0, 0, 1,
  0, 0, 0, 0, 0, 1, 0, 1, 0,
  1, 0, 0, 0, 1, 0, 0, 0, 1,
]);

test("the identity convention changes nothing", () => {
  const out = applyConvention(TETRA, "raw");
  assert.deepEqual(Array.from(out), Array.from(TETRA));
});

test("a right-handed convention permutes axes and keeps the volume sign", () => {
  const before = signedVolume(TETRA);
  const out = applyConvention(TETRA, "blender");
  assert.equal(determinant3(CONVENTIONS.blender), 1);
  const after = signedVolume(out);
  assert.ok(after > 0, "still outward-wound");
  assert.ok(Math.abs(after - before) < 1e-12, "a rotation preserves volume exactly");
  // (x, y, z) → (x, -z, y). Compared with a tolerance rather than strictly,
  // because negating a zero coordinate yields -0 and Node's strict equal uses
  // Object.is, where 0 and -0 differ.
  const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-12, `${a} ≈ ${b}`);
  close(out[3], TETRA[3]);
  close(out[4], -TETRA[5]);
  close(out[5], TETRA[4]);
});

// ── The forced flip ────────────────────────────────────────────────────────
test("a mirror convention flips winding so faces still point outward", () => {
  const before = signedVolume(TETRA);
  assert.ok(before > 0);
  assert.ok(determinant3(CONVENTIONS.unity) < 0, "unity is left-handed");

  const out = applyConvention(TETRA, "unity");
  const after = signedVolume(out);
  // A mirror negates volume. Reversing vertex order negates it back, so an
  // outward-wound mesh STAYS outward-wound. Skip the flip and the mesh is
  // geometrically right and lit inside-out — the failure this exists to prevent.
  assert.ok(after > 0, `mirrored mesh must stay outward-wound, got ${after}`);
  assert.ok(Math.abs(after - before) < 1e-12);
});

test("without the winding flip a mirror would invert the mesh", () => {
  // The negative control: apply the mirror as a plain per-vertex transform and
  // the volume sign flips, which is exactly what the flip in applyConvention
  // cancels.
  const naive = new Float64Array(TETRA.length);
  for (let i = 0; i < TETRA.length; i += 3) {
    naive[i] = TETRA[i];
    naive[i + 1] = TETRA[i + 1];
    naive[i + 2] = -TETRA[i + 2];
  }
  assert.ok(signedVolume(naive) < 0, "an unflipped mirror inverts the mesh");
});

test("an unknown convention name throws rather than silently passing through", () => {
  assert.throws(() => applyConvention(TETRA, "not-a-convention"), /unknown coordinate convention/);
});

test("every shipped convention is a signed permutation", () => {
  for (const [name, m] of Object.entries(CONVENTIONS)) {
    const d = determinant3(m);
    assert.ok(Math.abs(Math.abs(d) - 1) < 1e-12, `${name} determinant must be ±1, got ${d}`);
    // Exactly one non-zero per row and per column.
    for (let r = 0; r < 3; r++) {
      const row = [m[r * 3], m[r * 3 + 1], m[r * 3 + 2]].filter((v) => v !== 0);
      assert.equal(row.length, 1, `${name} row ${r}`);
      assert.equal(Math.abs(row[0]), 1, `${name} row ${r} entry must be ±1`);
    }
    for (let c = 0; c < 3; c++) {
      const col = [m[c], m[3 + c], m[6 + c]].filter((v) => v !== 0);
      assert.equal(col.length, 1, `${name} column ${c}`);
    }
  }
});
