import { test } from "node:test";
import assert from "node:assert/strict";
import { planZSlabs, maxSingleSlabN, SLAB_QUANTUM_DEFAULT } from "./meshslab.js";
import { MESH_STORAGE_BINDING_FLOOR, MESH_GRID_N_FLOOR, MESH_TIER_FINE } from "./limits.js";

const bytesFor = (N, layers) => (N + 1) * (N + 1) * layers * 4;

test("a plan covers [0,N) exactly, contiguously", () => {
  const p = planZSlabs(256, MESH_STORAGE_BINDING_FLOOR, { minSlabs: 4 });
  assert.ok(p.feasible);
  assert.equal(p.slabs[0].z0, 0);
  assert.equal(p.slabs.at(-1).z1, 256);
  for (let i = 1; i < p.slabs.length; i++) {
    assert.equal(p.slabs[i].z0, p.slabs[i - 1].z1, "no gap and no overlap");
  }
});

test("every slab's ALLOCATED bytes fit the limit — halo included", () => {
  const limit = MESH_STORAGE_BINDING_FLOOR;
  const N = 512;
  const p = planZSlabs(N, limit, { haloLayers: 1 });
  assert.ok(p.feasible);
  for (const [i, s] of p.slabs.entries()) {
    // The allocation is vox+1 corner layers, PLUS the halo for every slab after
    // the first. Asserting the planned size instead of the allocated one is how a
    // buffer goes over while the gate stays green (plan C1).
    const layers = s.z1 - s.z0 + 1 + (i === 0 ? 0 : 1);
    assert.ok(bytesFor(N, layers) <= limit, `slab ${i} allocation must fit`);
    assert.ok(bytesFor(N, layers) <= p.maxDeBytesPerSlab, "maxDeBytesPerSlab must bound it");
  }
  assert.ok(p.maxDeBytesPerSlab <= limit);
});

test("internal seams land on the quantum; the last slab may be short", () => {
  const p = planZSlabs(500, MESH_STORAGE_BINDING_FLOOR, { minSlabs: 5 });
  for (const s of p.slabs.slice(0, -1)) {
    assert.equal(s.z1 % SLAB_QUANTUM_DEFAULT, 0, "internal boundary is quantum-aligned");
  }
  assert.equal(p.slabs.at(-1).z1, 500);
});

// ── The boundary the whole tier ladder rests on ────────────────────────────
test("N=321 is single-slab and N=322 tiles, at the 128 MiB default", () => {
  const limit = MESH_STORAGE_BINDING_FLOOR;
  assert.equal(maxSingleSlabN(limit), MESH_GRID_N_FLOOR);
  assert.equal(MESH_GRID_N_FLOOR, 321);

  assert.equal(planZSlabs(321, limit).slabs.length, 1, "N=321 fits one binding");
  assert.ok(planZSlabs(322, limit).slabs.length > 1, "N=322 must tile");

  // 322³·4 = 133,544,992 <= 134,217,728 < 134,793,068 = 323³·4
  assert.ok(322 ** 3 * 4 <= limit);
  assert.ok(323 ** 3 * 4 > limit);
});

test("the Fine tier does not fit a default-limits device", () => {
  // This is the finding that moved chunking onto the critical path: the tier
  // ladder was never checked against WebGPU's default binding size.
  assert.ok(
    (MESH_TIER_FINE + 1) ** 3 * 4 > MESH_STORAGE_BINDING_FLOOR,
    "Fine (384³ = 228 MB) exceeds the 128 MiB default",
  );
  assert.ok(planZSlabs(MESH_TIER_FINE, MESH_STORAGE_BINDING_FLOOR).slabs.length > 1);
});

test("safety SIZES slabs but does NOT decide the split", () => {
  const limit = MESH_STORAGE_BINDING_FLOOR;
  // A porter who applies safety to the DECISION moves this boundary to N=310 and
  // breaks the assertion above. Pin that it does not.
  for (const safety of [0.5, 0.75, 0.9, 1.0]) {
    assert.equal(planZSlabs(321, limit, { safety }).slabs.length, 1, `safety ${safety}`);
  }
  // Once tiling IS needed, safety does change the thickness.
  const loose = planZSlabs(512, limit, { safety: 1.0 }).slabs.length;
  const tight = planZSlabs(512, limit, { safety: 0.5 }).slabs.length;
  assert.ok(tight >= loose, "a smaller safety margin gives thinner (more) slabs");
});

test("the halo raises the feasibility floor from 33 corner layers to 34", () => {
  const side = 1024;
  const cornerLayerBytes = (side + 1) * (side + 1) * 4;
  // Budget exactly 33 corner layers: feasible without a halo, not with one.
  const limit33 = Math.ceil((cornerLayerBytes * 33) / 0.9);
  assert.ok(planZSlabs(side, limit33, { haloLayers: 0 }).feasible);
  assert.equal(planZSlabs(side, limit33, { haloLayers: 1 }).feasible, false);
  // One more layer of budget and the halo fits.
  const limit34 = Math.ceil((cornerLayerBytes * 34) / 0.9);
  assert.ok(planZSlabs(side, limit34, { haloLayers: 1 }).feasible);
});

test("degenerate inputs are infeasible, not silently empty", () => {
  assert.equal(planZSlabs(0, 1000).feasible, false);
  assert.equal(planZSlabs(100, 0).feasible, false);
  assert.equal(planZSlabs(4096, 1024).feasible, false, "a tiny limit cannot hold any slab");
});

test("minSlabs forces tiling independently of the byte limit", () => {
  const huge = 1e12;
  assert.equal(planZSlabs(256, huge).slabs.length, 1);
  assert.ok(planZSlabs(256, huge, { minSlabs: 4 }).slabs.length >= 4);
});
