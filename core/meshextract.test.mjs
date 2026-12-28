import { test } from "node:test";
import assert from "node:assert/strict";
import { extractSurface, MeshExtractError } from "./meshextract.js";
import {
  edgeCountsWelded,
  signedVolume,
  connectedComponents,
  eulerCharacteristic,
} from "./meshtopo.js";
import { weldVertices } from "./meshweld.js";

// Analytic SDFs built directly in JS. No formula is evaluated anywhere in this
// file — the extractor is exercised against surfaces whose genus is KNOWN, so
// correctness is checked rather than eyeballed, and no fourth copy of the op math
// is introduced (the "3-emitter mirror tax" this repo already pays three times).
const BOX = { min: [-1.5, -1.5, -1.5], max: [1.5, 1.5, 1.5] };

function sampler(N, bbox) {
  const sx = (bbox.max[0] - bbox.min[0]) / N;
  const sy = (bbox.max[1] - bbox.min[1]) / N;
  const sz = (bbox.max[2] - bbox.min[2]) / N;
  return (x, y, z) => [bbox.min[0] + x * sx, bbox.min[1] + y * sy, bbox.min[2] + z * sz];
}

const sphereSDF = (r = 1) => (wx, wy, wz) => Math.hypot(wx, wy, wz) - r;
// Torus around the Z axis: genus 1, so it pins that the extractor does not
// silently close a hole.
const torusSDF = (R = 0.9, r = 0.35) => (wx, wy, wz) =>
  Math.hypot(Math.hypot(wx, wy) - R, wz) - r;

function fillFull(N, bbox, sdf) {
  const side = N + 1;
  const w = sampler(N, bbox);
  const g = new Float64Array(side * side * side);
  for (let z = 0; z < side; z++)
    for (let y = 0; y < side; y++)
      for (let x = 0; x < side; x++) g[(z * side + y) * side + x] = sdf(...w(x, y, z));
  return g;
}

function fillSlab(N, bbox, sdf, z0, z1, withHalo) {
  const side = N + 1;
  const w = sampler(N, bbox);
  const layers = z1 - z0 + 1;
  const g = new Float64Array(layers * side * side);
  for (let lz = 0; lz < layers; lz++)
    for (let y = 0; y < side; y++)
      for (let x = 0; x < side; x++)
        g[(lz * side + y) * side + x] = sdf(...w(x, y, z0 + lz));
  let haloRow = null;
  if (withHalo && z0 > 0) {
    haloRow = new Float64Array(side * side);
    for (let y = 0; y < side; y++)
      for (let x = 0; x < side; x++) haloRow[y * side + x] = sdf(...w(x, y, z0 - 1));
  }
  return { grid: g, haloRow };
}

test("sphere extracts watertight, genus 0, outward-wound", () => {
  const N = 32;
  const tris = extractSurface({ grid: fillFull(N, BOX, sphereSDF(1)), N, bbox: BOX, slabZ1: N });
  assert.ok(tris.length > 0);

  const e = edgeCountsWelded(tris);
  // unmatched is a HARD FAIL — an edge used by one triangle is a hole.
  assert.equal(e.unmatched, 0, "watertight: every welded edge shared by exactly two faces");
  // overShared is REPORTED, NOT ASSERTED (plan truth #18): a non-zero count can
  // be a genuine non-manifold join or a measurement artifact, and hard-failing it
  // makes the gate fire on meshes that are fine.
  if (e.overShared !== 0) console.log(`  [report] sphere over-shared edges: ${e.overShared}`);

  // Euler characteristic, not a vibe check. Sphere: chi = 2 - 2g = 2.
  assert.equal(eulerCharacteristic(tris).chi, 2, "sphere is genus 0");
  assert.equal(connectedComponents(tris), 1);

  // #285 guard: an inverted mesh is watertight and passes every edge check while
  // rendering inside-out. Only the sign of the volume catches it.
  const v = signedVolume(tris);
  assert.ok(v > 0, `outward-wound (signed volume ${v} must be positive)`);
  assert.ok(Math.abs(v - (4 / 3) * Math.PI) < 0.1, `volume ≈ 4π/3, got ${v}`);
});

test("torus extracts genus 1 — a hole is not silently closed", () => {
  const N = 48;
  const tris = extractSurface({ grid: fillFull(N, BOX, torusSDF()), N, bbox: BOX, slabZ1: N });
  const e = edgeCountsWelded(tris);
  assert.equal(e.unmatched, 0);
  if (e.overShared !== 0) console.log(`  [report] torus over-shared edges: ${e.overShared}`);
  assert.equal(eulerCharacteristic(tris).chi, 0, "torus is genus 1 (chi = 0)");
  assert.equal(connectedComponents(tris), 1);
  assert.ok(signedVolume(tris) > 0);
});

test("two disjoint spheres are two components", () => {
  const N = 40;
  const bbox = { min: [-2.5, -1.2, -1.2], max: [2.5, 1.2, 1.2] };
  const two = (wx, wy, wz) =>
    Math.min(Math.hypot(wx + 1.2, wy, wz) - 0.6, Math.hypot(wx - 1.2, wy, wz) - 0.6);
  const tris = extractSurface({ grid: fillFull(N, bbox, two), N, bbox, slabZ1: N });
  assert.equal(edgeCountsWelded(tris).unmatched, 0);
  assert.equal(connectedComponents(tris), 2);
});

// ── The seam test D2 depends on ────────────────────────────────────────────
// Surface Nets reads neighbour cells one CELL back in z, so a slab needs a halo
// corner layer below its own range. mandel hit this and fell back to MC33 rather
// than fix it ("Proper fix = per-slab halo row; tracked follow-up"). This is that
// follow-up, and this test is what makes it real rather than asserted.
test("3-slab extraction with halo rows is identical to single-slab", () => {
  const N = 48;
  const sdf = sphereSDF(1);
  // The seam planes must CUT the isosurface, or the test is vacuous and green.
  const cuts = [[0, 16], [16, 32], [32, 48]];
  const zAt = (i) => BOX.min[2] + i * ((BOX.max[2] - BOX.min[2]) / N);
  for (const [, z1] of cuts.slice(0, -1)) {
    assert.ok(Math.abs(zAt(z1)) < 1, `seam at z=${zAt(z1)} must cut the unit sphere`);
  }
  // 3 slabs, not 2: only a MIDDLE slab has a halo below AND a shared corner layer
  // above, which is the configuration every internal seam actually has.
  assert.equal(cuts.length, 3);

  const single = extractSurface({ grid: fillFull(N, BOX, sdf), N, bbox: BOX, slabZ1: N });

  const parts = [];
  for (const [z0, z1] of cuts) {
    const { grid, haloRow } = fillSlab(N, BOX, sdf, z0, z1, true);
    parts.push(
      extractSurface({ grid, haloRow, N, bbox: BOX, slabZ0: z0, slabZ1: z1 }, { allowEmpty: true }),
    );
  }
  const total = parts.reduce((n, p) => n + p.length, 0);
  const cat = new Float64Array(total);
  let o = 0;
  for (const p of parts) { cat.set(p, o); o += p.length; }

  // EXACT equality, not a band. unmatched === 0 catches a MISSING band but is
  // blind to a DUPLICATE one (duplicated coincident quads leave unmatched at 0
  // and land in the deliberately-unasserted over-shared count). Exact equality is
  // what closes that gap, and it is achievable because the absolute-layer
  // convention makes both f64 grids identical integer-for-integer.
  assert.equal(cat.length / 9, single.length / 9, "3-slab triangle count equals single-slab");

  // Concatenate, then weld ONCE. The weld epsilon is derived from maxAbs over the
  // WHOLE soup, so welding slabs independently gives each a different epsilon and
  // a legitimately different post-weld count.
  const wSingle = weldVertices(single);
  const wCat = weldVertices(cat);
  assert.equal(wCat.indices.length, wSingle.indices.length);
  assert.equal(wCat.positions.length, wSingle.positions.length, "welded vertex set matches");

  const e = edgeCountsWelded(cat);
  assert.equal(e.unmatched, 0, "no missing-quad band at any seam");
  assert.equal(e.overShared, 0, "no duplicate band at any seam");
  assert.equal(
    signedVolume(cat).toFixed(9),
    signedVolume(single).toFixed(9),
    "tiling changes no geometry",
  );
});

test("without its halo row a middle slab drops a quad band", () => {
  // The negative control: the same split with the halo withheld must FAIL, or the
  // test above proves nothing about the halo.
  const N = 48;
  const sdf = sphereSDF(1);
  const parts = [];
  for (const [z0, z1] of [[0, 16], [16, 32], [32, 48]]) {
    const { grid } = fillSlab(N, BOX, sdf, z0, z1, false);
    parts.push(
      extractSurface({ grid, haloRow: null, N, bbox: BOX, slabZ0: z0, slabZ1: z1 }, { allowEmpty: true }),
    );
  }
  const total = parts.reduce((n, p) => n + p.length, 0);
  const cat = new Float64Array(total);
  let o = 0;
  for (const p of parts) { cat.set(p, o); o += p.length; }
  assert.ok(edgeCountsWelded(cat).unmatched > 0, "no-halo tiling must leave holes");
});

// ── D10: honest failure, as named errors rather than quiet bad geometry ─────
test("a NaN-poisoned grid fails with DEGENERATE_GRID", () => {
  const N = 16;
  const g = fillFull(N, BOX, sphereSDF(1));
  g[(8 * (N + 1) + 8) * (N + 1) + 8] = NaN;
  assert.throws(
    () => extractSurface({ grid: g, N, bbox: BOX, slabZ1: N }),
    (e) => e instanceof MeshExtractError && e.code === "DEGENERATE_GRID",
  );
});

test("a grid the surface misses fails with EMPTY_SURFACE", () => {
  const N = 16;
  // Sphere of radius 5 inside a box of half-extent 1.5: every corner is outside.
  const g = fillFull(N, BOX, sphereSDF(5));
  assert.throws(
    () => extractSurface({ grid: g, N, bbox: BOX, slabZ1: N }),
    (e) => e instanceof MeshExtractError && e.code === "EMPTY_SURFACE",
  );
  // ...unless the caller says an empty slab is expected, which slab extraction
  // legitimately needs.
  assert.equal(
    extractSurface({ grid: g, N, bbox: BOX, slabZ1: N }, { allowEmpty: true }).length,
    0,
  );
});

test("a short grid fails with BAD_INPUT rather than reading past the end", () => {
  assert.throws(
    () => extractSurface({ grid: new Float64Array(8), N: 16, bbox: BOX, slabZ1: 16 }),
    (e) => e instanceof MeshExtractError && e.code === "BAD_INPUT",
  );
});

// ── The walker's callback contract, fixed at PR-1 rather than retrofitted ───
test("onProgress runs monotonically and shouldCancel aborts", () => {
  const N = 24;
  const g = fillFull(N, BOX, sphereSDF(1));
  const seen = [];
  extractSurface({ grid: g, N, bbox: BOX, slabZ1: N }, { onProgress: (f) => seen.push(f) });
  assert.ok(seen.length > 1);
  assert.equal(seen.at(-1), 1);
  for (let i = 1; i < seen.length; i++) assert.ok(seen[i] >= seen[i - 1]);

  let calls = 0;
  assert.throws(
    () => extractSurface({ grid: g, N, bbox: BOX, slabZ1: N }, { shouldCancel: () => ++calls > 3 }),
    (e) => e instanceof MeshExtractError && e.code === "CANCELLED",
  );
});
