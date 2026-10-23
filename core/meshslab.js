// Z-slab planning for mesh extraction — how a dense DE grid is partitioned when
// it will not fit in one storage buffer binding.
//
// PORT PROVENANCE (TESSELAVA_MESH_P01_IMPL.md §0). Ported from the mandel repo,
// `apps/vulkan/src/mesh/MeshSlabPlan.{h,cpp}` (original work by this project's
// owner, relicensed MIT for this repo — §0.1). This file CONSUMES the shape of a
// distance-field grid and produces integer ranges; it contains no distance-field
// math and nothing derived from mandel's MB3D-derived renderer core. That is the
// §0 porting seam, satisfied here by construction: this module imports nothing.
//
// The guarantee that matters, and why the arithmetic below is worth porting
// rather than re-deriving: a slab owns voxel layers [z0, z1) and samples CORNER
// layers [z0, z1] — inclusive upper. The shared upper corner layer IS the next
// slab's lower corner layer, and both evaluate it at IDENTICAL absolute world
// points, so the DE agrees exactly and triangles meet across the seam.
//
// `safety` SIZES a slab once tiling is needed; it does NOT decide whether to
// tile. That decision uses the hard `limit`, so a resolution that fits one
// binding stays single-slab. Applying safety to the decision instead moves the
// browser tiling boundary from N=321 to N=310 — a real hazard, since the two
// readings differ for exactly the resolutions this engine cares about.

// A slab boundary must be 32-aligned in mandel because its `block_classify` pass
// works on 32³ blocks. fractbox has no such pass, so the quantum is a parameter
// here rather than a constant — defaulting to 32 keeps behaviour identical to the
// proven implementation while making the inherited number visible (plan D6).
export const SLAB_QUANTUM_DEFAULT = 32;

const alignDown = (v, q) => v - (v % q);

/**
 * Partition [0, N) voxel layers into slabs whose DE grids each fit `limit` bytes.
 *
 * @param {number} N            voxels per axis (corners per axis = N+1)
 * @param {number} limit        max bytes for one slab's DE grid (the GRANTED
 *                              `maxStorageBufferBindingSize`, never an assumed one)
 * @param {object} [opts]
 * @param {number} [opts.safety=0.9]      fraction of `limit` used to SIZE a slab
 *                                        once tiling is needed. NOT the split decision.
 * @param {number} [opts.minSlabs=1]      force at least roughly this many slabs
 * @param {number} [opts.haloLayers=0]    extra corner layers each non-first slab
 *                                        carries below its own range (Surface Nets
 *                                        needs 1 — plan D2/C1)
 * @param {number} [opts.quantum=32]      slab-thickness quantum
 * @returns {{slabs: {z0:number,z1:number}[], maxDeBytesPerSlab:number, feasible:boolean}}
 */
export function planZSlabs(N, limit, opts = {}) {
  const {
    safety = 0.9,
    minSlabs = 1,
    haloLayers = 0,
    quantum = SLAB_QUANTUM_DEFAULT,
  } = opts;

  const plan = { slabs: [], maxDeBytesPerSlab: 0, feasible: true };
  if (!(N > 0) || !(limit > 0)) {
    plan.feasible = false;
    return plan;
  }

  const corners = N + 1;
  // Byte math stays in Number: corners³·4 at N=4096 is ~2.7e11, well inside 2⁵³.
  const deFull = corners * corners * corners * 4;

  // Single-slab fast path. A single slab has NO halo (nothing below it), so
  // haloLayers deliberately does not enter here — which is what keeps the
  // N=321-fits / N=322-tiles boundary identical with and without a halo.
  if (deFull <= limit && minSlabs <= 1) {
    plan.slabs.push({ z0: 0, z1: N });
    plan.maxDeBytesPerSlab = deFull;
    return plan;
  }

  const cornerLayerBytes = corners * corners * 4; // the DIVISOR — halo does not change it
  let maxVox = N;

  if (deFull > limit) {
    const s = Math.min(1, Math.max(1e-9, safety));
    const budget = s * limit;
    const maxCornerLayers = Math.floor(budget / cornerLayerBytes);
    // A slab of `vox` voxel layers needs vox+1 corner layers, plus the halo.
    // The floor is therefore (quantum + 1 + haloLayers): mandel's 33 with no halo,
    // 34 with one. Below it, not even one quantum-thick slab fits.
    if (maxCornerLayers < quantum + 1 + haloLayers) {
      plan.feasible = false;
      return plan;
    }
    // The SUBTRAHEND is what the halo changes (plan C1/M1), not the divisor.
    maxVox = alignDown(maxCornerLayers - 1 - haloLayers, quantum);
  }

  if (minSlabs > 1) {
    const perMin = Math.ceil(N / minSlabs);
    const triCap = Math.max(quantum, alignDown(perMin, quantum));
    maxVox = Math.min(maxVox, triCap);
    // Safe without a budget check only because minSlabs > 1 ⇒ slabVox ≤ ceil(N/2)
    // < N ⇒ slabVox + 1 + halo ≤ N + 1 corner layers, i.e. never above `deFull`.
  }

  if (maxVox < 1) {
    plan.feasible = false;
    return plan;
  }

  for (let z = 0; z < N; ) {
    const vox = Math.min(N - z, maxVox);
    plan.slabs.push({ z0: z, z1: z + vox });
    // Allocation, not just the owned range: vox+1 corner layers, plus the halo
    // for every slab after the first. This is the number callers budget against,
    // so it must be the ALLOCATED size (plan C1 — mandel's :61 omits the halo).
    const halo = z === 0 ? 0 : haloLayers;
    const bytes = cornerLayerBytes * (vox + 1 + halo);
    if (bytes > plan.maxDeBytesPerSlab) plan.maxDeBytesPerSlab = bytes;
    z += vox;
  }
  return plan;
}

/**
 * Largest N whose single-slab DE grid fits `limit` bytes. With the WebGPU default
 * (128 MiB) this is 321 — the number the tier ladder has to respect until a
 * device grants more. See `core/limits.js`, which exports that default as a
 * conservative FLOOR, not as the ceiling.
 */
export function maxSingleSlabN(limit) {
  if (!(limit > 0)) return 0;
  let n = Math.floor(Math.cbrt(limit / 4)) + 2;
  while (n > 0 && (n + 1) * (n + 1) * (n + 1) * 4 > limit) n--;
  return n;
}
