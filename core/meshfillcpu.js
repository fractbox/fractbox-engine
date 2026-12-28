// CPU distance-field grid fill — the ORACLE for mesh extraction.
//
// ⚠ This is a TEST ORACLE, not a shipped no-WebGPU tier. TESSELAVA_MESH_EXPORT.md
// rules a CPU fill out of v1 as "a real feature, not a fallback, and out of scope"
// — and that still holds. Nothing here is offered to a user or wired to any UI.
// It exists so the GPU fill has something to be checked AGAINST, which matters
// here more than it did upstream: mandel has no CPU extraction path at all, every
// one of its extraction tests goes through the GPU, and that absence is precisely
// how its inverted-winding bug (#285) shipped. fractbox cannot test WebGPU
// correctness headlessly (CLAUDE.md), so an oracle is worth more to us than it
// was to them.
//
// NOT a port — mandel has nothing to port here. It composes `core/cpu.js`'s
// existing `makeDE`, so it adds no copy of the op math.
//
// ── The world-Z rule, which is the whole basis of the seam argument ─────────
// A slab's grid covers corner layers [z0, z1] with LOCAL index 0 mapping to
// ABSOLUTE z0, and every sample is taken at
//     worldZ = bbox.min.z + (localZ + z0) * stepZ
// against an UNSHIFTED global bbox.min.z. The halo layer sits one layer lower:
//     worldZ = bbox.min.z + (z0 - 1) * stepZ
// Both sides of a seam therefore evaluate the shared layer at identical absolute
// world points, so the values agree exactly and triangles meet. Shift the origin
// per slab instead and every slab moves — which is the failure this note exists
// to prevent.
import { makeDE } from "./cpu.js";

/**
 * Fill one slab's corner grid (and its halo row) by sampling the formula's DE.
 *
 * @param {object} formula op-list formula
 * @param {object} args
 * @param {{min:number[], max:number[]}} args.bbox world box of the FULL grid
 * @param {number} args.N        voxels per axis (corners per axis = N+1)
 * @param {number} [args.slabZ0=0] absolute first voxel layer this slab owns
 * @param {number} [args.slabZ1]   absolute end, exclusive (default N)
 * @param {boolean} [args.halo=false] also produce the z0-1 corner layer
 * @param {number} [args.iters]  iteration override for makeDE
 * @param {object} [opts]
 * @param {(f:number)=>void} [opts.onProgress]
 * @param {()=>boolean} [opts.shouldCancel]
 * @returns {{grid:Float64Array, haloRow:Float64Array|null, N:number,
 *            slabZ0:number, slabZ1:number, bbox:object}}
 */
export function fillGridCPU(formula, args, opts = {}) {
  const { bbox, N, slabZ0 = 0, slabZ1 = N, halo = false, iters } = args;
  const { onProgress, shouldCancel } = opts;
  const de = makeDE(formula, iters);

  const side = N + 1;
  const plane = side * side;
  const layers = slabZ1 - slabZ0 + 1;
  const grid = new Float64Array(layers * plane);

  const [bx, by, bz] = bbox.min;
  const sx = (bbox.max[0] - bbox.min[0]) / N;
  const sy = (bbox.max[1] - bbox.min[1]) / N;
  const sz = (bbox.max[2] - bbox.min[2]) / N;

  const fillLayer = (absZ, out, off) => {
    const wz = bz + absZ * sz;
    for (let y = 0; y <= N; y++) {
      const wy = by + y * sy;
      for (let x = 0; x <= N; x++) {
        out[off + y * side + x] = de(bx + x * sx, wy, wz);
      }
    }
  };

  // Halo first, so a cancel mid-fill leaves nothing half-consistent.
  let haloRow = null;
  if (halo && slabZ0 > 0) {
    haloRow = new Float64Array(plane);
    fillLayer(slabZ0 - 1, haloRow, 0);
  }

  for (let lz = 0; lz < layers; lz++) {
    if (shouldCancel && shouldCancel()) {
      const e = new Error("grid fill cancelled");
      e.code = "CANCELLED";
      throw e;
    }
    if (onProgress) onProgress(lz / layers);
    fillLayer(slabZ0 + lz, grid, lz * plane);
  }
  if (onProgress) onProgress(1);

  return { grid, haloRow, N, slabZ0, slabZ1, bbox };
}

/**
 * The world position of a corner, exposed so a test can assert the rule above
 * directly rather than infer it from a mesh that happens to look right.
 */
export function cornerWorld(bbox, N, x, y, absZ) {
  return [
    bbox.min[0] + x * ((bbox.max[0] - bbox.min[0]) / N),
    bbox.min[1] + y * ((bbox.max[1] - bbox.min[1]) / N),
    bbox.min[2] + absZ * ((bbox.max[2] - bbox.min[2]) / N),
  ];
}
