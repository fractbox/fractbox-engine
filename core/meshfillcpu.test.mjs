import { test } from "node:test";
import assert from "node:assert/strict";
import { fillGridCPU, cornerWorld } from "./meshfillcpu.js";
import { makeDE } from "./cpu.js";
import { extractSurface } from "./meshextract.js";
import { edgeCountsWelded, signedVolume, connectedComponents } from "./meshtopo.js";
import { PRESETS } from "./oplist.js";

// A real SHIPPED formula, not an analytic SDF — this is the module whose whole
// job is agreeing with the engine's own DE, so a hand-rolled fixture would prove
// nothing about that.
const MANDELBULB = Object.values(PRESETS).find((p) => p && p.name === "Mandelbulb");
const BOX = { min: [-1.5, -1.5, -1.5], max: [1.5, 1.5, 1.5] };

// Resolution is capped deliberately. makeDE measures 0.5-0.7 us/eval, so 64³
// corners is ~1.1-1.5 s while 256³ would be 8-12 s — and `node --test` runs on
// every PR. Anything heavier belongs in the one-off library sweep (PR-2), not here.
const N = 24;

test("fillGridCPU agrees with makeDE at the same world points", () => {
  const { grid } = fillGridCPU(MANDELBULB, { bbox: BOX, N });
  const de = makeDE(MANDELBULB);
  const side = N + 1;
  for (const [x, y, z] of [[0, 0, 0], [12, 5, 9], [N, N, N], [3, N, 1]]) {
    const [wx, wy, wz] = cornerWorld(BOX, N, x, y, z);
    const got = grid[(z * side + y) * side + x];
    assert.equal(got, de(wx, wy, wz), `corner ${x},${y},${z}`);
  }
});

// ── The world-Z rule the seam argument rests on ────────────────────────────
test("local z 0 maps to ABSOLUTE slabZ0, against an unshifted origin", () => {
  const de = makeDE(MANDELBULB);
  const side = N + 1;
  const z0 = 8, z1 = 16;
  const { grid, haloRow } = fillGridCPU(MANDELBULB, {
    bbox: BOX, N, slabZ0: z0, slabZ1: z1, halo: true,
  });

  // Local layer 0 is absolute layer z0 — NOT a per-slab re-origined zero. Shift
  // the origin per slab instead and every slab moves, which is the failure the
  // whole tiling design exists to prevent.
  const [wx, wy, wz] = cornerWorld(BOX, N, 4, 5, z0);
  assert.equal(grid[(0 * side + 5) * side + 4], de(wx, wy, wz));

  // And the halo sits exactly one layer BELOW, at absolute z0-1.
  const [hx, hy, hz] = cornerWorld(BOX, N, 4, 5, z0 - 1);
  assert.ok(haloRow, "a non-first slab gets a halo");
  assert.equal(haloRow[5 * side + 4], de(hx, hy, hz));
});

test("a slab's shared corner layer is bit-identical to its neighbour's", () => {
  // This is what makes seams exact rather than merely close: the upper corner
  // layer of one slab IS the lower corner layer of the next, evaluated at the
  // same absolute world points.
  const side = N + 1;
  const a = fillGridCPU(MANDELBULB, { bbox: BOX, N, slabZ0: 0, slabZ1: 8 });
  const b = fillGridCPU(MANDELBULB, { bbox: BOX, N, slabZ0: 8, slabZ1: 16 });
  const topOfA = 8 * side * side; // local layer 8 of slab A
  for (let i = 0; i < side * side; i++) {
    assert.equal(a.grid[topOfA + i], b.grid[i], `shared corner ${i}`);
  }
});

test("the first slab gets no halo; later slabs do", () => {
  const first = fillGridCPU(MANDELBULB, { bbox: BOX, N, slabZ0: 0, slabZ1: 8, halo: true });
  assert.equal(first.haloRow, null, "nothing exists below the box floor");
  const later = fillGridCPU(MANDELBULB, { bbox: BOX, N, slabZ0: 8, slabZ1: 16, halo: true });
  assert.ok(later.haloRow instanceof Float64Array);
});

test("a filled grid extracts to a watertight, outward-wound mesh", () => {
  // End to end on a real formula: filler → extractor → gates.
  const { grid } = fillGridCPU(MANDELBULB, { bbox: BOX, N });
  const tris = extractSurface({ grid, N, bbox: BOX, slabZ1: N });
  const e = edgeCountsWelded(tris);
  // unmatched is the HARD FAIL — no holes.
  assert.equal(e.unmatched, 0);
  // over-shared is REPORTED, NOT ASSERTED — and on a real fractal it is NOT zero.
  // Where two surface sheets pass within the weld tolerance they fuse, which is
  // the high-genus class mandel measured at ~18k unmatched on MengerSmt. Hard-
  // failing this would make the gate fire on meshes that are fine, which is
  // exactly why the acceptance asymmetry exists.
  console.log(`  [report] Mandelbulb over-shared edges at N=${N}: ${e.overShared}`);
  assert.equal(connectedComponents(tris), 1);
  assert.ok(signedVolume(tris) > 0, "outward-wound");
});

test("tiled fill + extract equals untiled, on a real formula", () => {
  // The seam test again, but with the engine's DE rather than an analytic SDF —
  // so it covers the filler's world-Z rule as well as the extractor's halo.
  const single = extractSurface(
    { grid: fillGridCPU(MANDELBULB, { bbox: BOX, N }).grid, N, bbox: BOX, slabZ1: N },
  );
  const parts = [];
  for (const [z0, z1] of [[0, 8], [8, 16], [16, N]]) {
    const { grid, haloRow } = fillGridCPU(MANDELBULB, {
      bbox: BOX, N, slabZ0: z0, slabZ1: z1, halo: true,
    });
    parts.push(
      extractSurface({ grid, haloRow, N, bbox: BOX, slabZ0: z0, slabZ1: z1 }, { allowEmpty: true }),
    );
  }
  const total = parts.reduce((n, p) => n + p.length, 0);
  const cat = new Float64Array(total);
  let o = 0;
  for (const p of parts) { cat.set(p, o); o += p.length; }

  assert.equal(cat.length / 9, single.length / 9, "exact triangle-count equality");
  const eCat = edgeCountsWelded(cat);
  const eOne = edgeCountsWelded(single);
  assert.equal(eCat.unmatched, 0, "no missing-quad band at any seam");
  // On a real fractal over-shared is non-zero for reasons that have nothing to do
  // with tiling, so asserting zero here would be wrong. The meaningful claim is
  // that tiling does not CHANGE the topology — which still catches a duplicate
  // seam band, since that would push the count up.
  assert.equal(eCat.overShared, eOne.overShared, "tiling changes no topology");
  assert.equal(eCat.totalEdges, eOne.totalEdges);
  assert.equal(signedVolume(cat).toFixed(9), signedVolume(single).toFixed(9));
});

test("the filler honours cancel and progress", () => {
  const seen = [];
  fillGridCPU(MANDELBULB, { bbox: BOX, N: 8 }, { onProgress: (f) => seen.push(f) });
  assert.equal(seen.at(-1), 1);

  let calls = 0;
  assert.throws(
    () => fillGridCPU(MANDELBULB, { bbox: BOX, N: 8 }, { shouldCancel: () => ++calls > 2 }),
    (e) => e.code === "CANCELLED",
  );
});
