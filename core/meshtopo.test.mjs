import { test } from "node:test";
import assert from "node:assert/strict";
import {
  edgeCountsWelded,
  signedVolume,
  connectedComponents,
  eulerCharacteristic,
} from "./meshtopo.js";

// A unit tetrahedron, outward-wound. Small enough to reason about by hand:
// 4 vertices, 6 edges, 4 faces ⇒ chi = 2, genus 0.
const TETRA = Float64Array.from([
  0, 0, 0, 0, 1, 0, 1, 0, 0,
  0, 0, 0, 1, 0, 0, 0, 0, 1,
  0, 0, 0, 0, 0, 1, 0, 1, 0,
  1, 0, 0, 0, 1, 0, 0, 0, 1,
]);

const reversed = (tris) => {
  const out = new Float64Array(tris.length);
  for (let i = 0; i + 8 < tris.length; i += 9) {
    out.set(tris.subarray(i, i + 3), i);
    out.set(tris.subarray(i + 6, i + 9), i + 3);
    out.set(tris.subarray(i + 3, i + 6), i + 6);
  }
  return out;
};

test("a closed tetrahedron is watertight with chi = 2", () => {
  const e = edgeCountsWelded(TETRA);
  assert.equal(e.unmatched, 0);
  assert.equal(e.overShared, 0);
  assert.equal(e.totalEdges, 6);
  const { V, E, F, chi } = eulerCharacteristic(TETRA);
  assert.deepEqual({ V, E, F, chi }, { V: 4, E: 6, F: 4, chi: 2 });
});

test("an open mesh reports unmatched edges", () => {
  // Drop one face: the hole leaves a boundary ring of once-used edges.
  const open = TETRA.subarray(0, 27);
  const e = edgeCountsWelded(open);
  assert.equal(e.unmatched, 3, "the three edges bounding the missing face");
});

// ── The #285 guard ─────────────────────────────────────────────────────────
test("signedVolume distinguishes outward from inverted winding", () => {
  const out = signedVolume(TETRA);
  const inv = signedVolume(reversed(TETRA));
  assert.ok(out > 0, "outward-wound is positive");
  assert.ok(inv < 0, "inverted is negative");
  assert.ok(Math.abs(out + inv) < 1e-12, "the two are exact negatives");
  assert.ok(Math.abs(Math.abs(out) - 1 / 6) < 1e-12, "unit tetra volume is 1/6");

  // The point of the guard: an inverted mesh is PERFECTLY watertight and passes
  // every topology check, while rendering inside-out under backface culling.
  // Nothing but the volume sign catches it.
  const e = edgeCountsWelded(reversed(TETRA));
  assert.equal(e.unmatched, 0);
  assert.equal(e.overShared, 0);
});

test("connectedComponents counts disjoint shells", () => {
  assert.equal(connectedComponents(TETRA), 1);
  const shifted = new Float64Array(TETRA.length);
  for (let i = 0; i < TETRA.length; i += 3) {
    shifted[i] = TETRA[i] + 50;
    shifted[i + 1] = TETRA[i + 1];
    shifted[i + 2] = TETRA[i + 2];
  }
  const both = new Float64Array(TETRA.length * 2);
  both.set(TETRA, 0);
  both.set(shifted, TETRA.length);
  assert.equal(connectedComponents(both), 2);
  assert.equal(connectedComponents(new Float64Array(0)), 0);
});

test("edgeCountsWelded returns an object, not out-params", () => {
  // The C++ original is void with three out-parameters. The JS port returns an
  // object — a deliberate signature change, not an incidental one, since every
  // gate in this repo is written against the object form.
  const r = edgeCountsWelded(TETRA);
  assert.deepEqual(Object.keys(r).sort(), ["overShared", "totalEdges", "unmatched"]);
  assert.equal(typeof r.unmatched, "number");
});

test("an over-shared edge is counted, not thrown", () => {
  // Three faces on one edge: non-manifold. It must be REPORTED so a caller can
  // decide, not hard-failed here.
  const fan = Float64Array.from([
    0, 0, 0, 1, 0, 0, 0, 1, 0,
    0, 0, 0, 1, 0, 0, 0, 0, 1,
    0, 0, 0, 1, 0, 0, 0, -1, 0,
  ]);
  const e = edgeCountsWelded(fan);
  assert.equal(e.overShared, 1, "the shared edge is used by three faces");
});
