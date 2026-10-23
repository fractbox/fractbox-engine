// Surface Nets extraction — dense signed-distance grid → triangle soup.
//
// PORT PROVENANCE (TESSELAVA_MESH_P01_IMPL.md §0). Ported from the mandel repo,
// `apps/vulkan/shaders/glsl/mesh/surface_nets_emit.comp` (original work by this
// project's owner, relicensed MIT — §0.1). This module CONSUMES a distance field
// and emits geometry; it never produces one, which is the §0 seam. It imports
// nothing and evaluates no formula, so it does not become a fourth copy of the
// op math (IDEAS.md's "3-emitter mirror tax").
//
// ── Why Surface Nets rather than Marching Cubes 33 ─────────────────────────
// Watertight by construction either way. SN is ~136 code lines against MC33's
// ~538 and needs no case tables at all, and its one real cost — no sharp-feature
// preservation — is irrelevant for fractals, which have none. It also emits 3–4×
// fewer triangles, which matters directly: a 1M-triangle binary STL is ~50 MB.
//
// ── The halo row, and why it exists ────────────────────────────────────────
// SN emits a quad per sign-changing edge by reading neighbour cells at offsets
// that are all ≤0 in z, reaching back exactly ONE cell — and that neighbour reads
// corners at z-1. So a cell at z touches corner layers [z-1, z+1], and a slab
// owning voxel layers [z0, z1) needs corner layers [z0-1, z1].
//
// mandel hit this and did NOT fix it: it falls back to MC33 whenever the grid is
// tiled, recording "a missing-quad band at every slab seam ... (Proper fix =
// per-slab halo row; tracked follow-up)". This is that follow-up. The halo is
// passed as a SEPARATE array, never folded into `grid`: because every neighbour
// offset is ≤0, each quad has exactly one owning cell, and keeping the halo out
// of `grid` makes the iteration stop naturally at [z0, z1) so the halo layer never
// emits. Folding it in — the obvious "simpler" alternative — silently DOUBLE-emits
// every seam quad, which a watertightness check cannot see (it leaves
// `unmatched === 0` and shows up only in the deliberately-unasserted over-shared
// count).

// Out-of-bounds and non-finite reads both return a far-positive sentinel, so the
// sign-flip detector sees no crossing at a grid edge and a NaN can never poison
// either the sign test or the t = d[a]/(d[a]-d[b]) interpolation.
const SENTINEL = 1.0e6;

// Corner numbering: bit (z<<2)|(y<<1)|x.
const CORNER = [
  [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
  [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
];
const EDGE_A = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3];
const EDGE_B = [1, 2, 3, 0, 5, 6, 7, 4, 4, 5, 6, 7];

/** Named failures, so a caller can tell "nothing there" from "the grid is bad". */
export class MeshExtractError extends Error {
  constructor(code, message) {
    super(message);
    this.name = "MeshExtractError";
    this.code = code;
  }
}

/**
 * @param {object} input
 * @param {Float64Array|Float32Array} input.grid  corner layers [z0, z1] inclusive,
 *        row-major ((z-z0)*(N+1) + y)*(N+1) + x. Local z 0 maps to ABSOLUTE z0.
 * @param {Float64Array|Float32Array|null} [input.haloRow] one corner layer at
 *        absolute z0-1, (N+1)² values. null for the first slab (and for a
 *        single-slab extraction) — the sentinel then supplies the box floor,
 *        which is what keeps a tiled result identical to an untiled one.
 * @param {number} input.N      voxels per axis
 * @param {number} [input.iso=0]
 * @param {{min:number[], max:number[]}} input.bbox world-space box of the FULL grid
 * @param {number} [input.slabZ0=0] absolute first voxel layer this slab owns
 * @param {number} [input.slabZ1]   absolute end (exclusive); defaults to N
 * @param {object} [opts]
 * @param {(f:number)=>void} [opts.onProgress] 0..1
 * @param {()=>boolean} [opts.shouldCancel] return true to abort
 * @param {boolean} [opts.allowEmpty=false] skip the EMPTY_SURFACE check
 * @returns {Float64Array} flat xyz triples, 9 per triangle
 */
export function extractSurface(input, opts = {}) {
  const {
    grid, haloRow = null, N, iso = 0, bbox,
    slabZ0 = 0, slabZ1 = N,
  } = input;
  const { onProgress, shouldCancel, allowEmpty = false } = opts;

  if (!grid || !(N > 0)) throw new MeshExtractError("BAD_INPUT", "grid and N are required");
  if (!bbox || !bbox.min || !bbox.max) throw new MeshExtractError("BAD_INPUT", "bbox {min,max} is required");
  const layers = slabZ1 - slabZ0 + 1;
  const plane = (N + 1) * (N + 1);
  if (grid.length < layers * plane) {
    throw new MeshExtractError("BAD_INPUT", `grid holds ${grid.length} values, need ${layers * plane}`);
  }
  if (haloRow && haloRow.length < plane) {
    throw new MeshExtractError("BAD_INPUT", `haloRow holds ${haloRow.length} values, need ${plane}`);
  }

  // D10 — fail honestly on a degenerate grid rather than emit broken geometry.
  // A too-large or too-distant bounding box produces non-finite DE values; the
  // sentinel above keeps them from producing NaN vertices, but the caller still
  // needs to be told rather than handed a quietly-wrong mesh.
  let nonFinite = 0;
  for (let i = 0; i < grid.length; i++) if (!Number.isFinite(grid[i])) nonFinite++;
  if (nonFinite > 0) {
    throw new MeshExtractError(
      "DEGENERATE_GRID",
      `${nonFinite} of ${grid.length} grid values are not finite — the bounding box is likely too large or too distant for this formula`,
    );
  }

  const [bx, by, bz] = bbox.min;
  const sx = (bbox.max[0] - bbox.min[0]) / N;
  const sy = (bbox.max[1] - bbox.min[1]) / N;
  const sz = (bbox.max[2] - bbox.min[2]) / N;

  // Absolute-corner read. z is an ABSOLUTE corner index; local z 0 ↦ slabZ0.
  // This is the whole basis of the seam argument: both sides of a seam evaluate
  // the shared layer at identical absolute world points, so the values agree.
  function deAt(x, y, z) {
    if (x < 0 || y < 0 || x > N || y > N) return SENTINEL;
    if (haloRow && z === slabZ0 - 1) {
      const v = haloRow[y * (N + 1) + x];
      return Number.isFinite(v) ? v : SENTINEL;
    }
    if (z < slabZ0 || z > slabZ1) return SENTINEL;
    const v = grid[((z - slabZ0) * (N + 1) + y) * (N + 1) + x];
    return Number.isFinite(v) ? v : SENTINEL;
  }

  const d = new Float64Array(8);
  // Returns the cell's dual vertex in world space, or null if no sign change.
  function cellCentroid(cx, cy, cz, out) {
    let sgn = 0;
    for (let c = 0; c < 8; c++) {
      const o = CORNER[c];
      d[c] = deAt(cx + o[0], cy + o[1], cz + o[2]) - iso;
      if (d[c] < 0) sgn |= 1 << c;
    }
    if (sgn === 0 || sgn === 255) return false;

    let ax = 0, ay = 0, az = 0, crossings = 0;
    for (let e = 0; e < 12; e++) {
      const a = EDGE_A[e], b = EDGE_B[e];
      if ((((sgn >> a) & 1) !== 0) === (((sgn >> b) & 1) !== 0)) continue;
      const t = d[a] / (d[a] - d[b]);
      const pa = CORNER[a], pb = CORNER[b];
      ax += pa[0] + (pb[0] - pa[0]) * t;
      ay += pa[1] + (pb[1] - pa[1]) * t;
      az += pa[2] + (pb[2] - pa[2]) * t;
      crossings++;
    }
    if (crossings === 0) return false;
    // Absolute voxel position — cz is already absolute, so no slab-local offset
    // correction is needed (the shader adds boxStep.w because its index is local).
    out[0] = bx + (cx + ax / crossings) * sx;
    out[1] = by + (cy + ay / crossings) * sy;
    out[2] = bz + (cz + az / crossings) * sz;
    return true;
  }

  const tris = [];
  const p0 = new Float64Array(3), p1 = new Float64Array(3);
  const p2 = new Float64Array(3), p3 = new Float64Array(3);

  // Winding (#285): the outward normal points the way DE increases (DE positive
  // outside). With the origin corner INSIDE (d000 < 0) the non-flipped order
  // already gives an outward face, so flip only in the reversed crossing.
  // mandel shipped this inverted once; every face wound inward and viewers with
  // backface culling showed reversed normals. `signedVolume` in meshtopo.js is
  // the guard that catches it.
  const emitQuad = (flip) => {
    if (flip) {
      tris.push(p0[0], p0[1], p0[2], p2[0], p2[1], p2[2], p1[0], p1[1], p1[2]);
      tris.push(p0[0], p0[1], p0[2], p3[0], p3[1], p3[2], p2[0], p2[1], p2[2]);
    } else {
      tris.push(p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], p2[0], p2[1], p2[2]);
      tris.push(p0[0], p0[1], p0[2], p2[0], p2[1], p2[2], p3[0], p3[1], p3[2]);
    }
  };

  const zSpan = Math.max(1, slabZ1 - slabZ0);
  for (let cz = slabZ0; cz < slabZ1; cz++) {
    if (shouldCancel && shouldCancel()) {
      throw new MeshExtractError("CANCELLED", "extraction cancelled");
    }
    if (onProgress) onProgress((cz - slabZ0) / zSpan);
    for (let cy = 0; cy < N; cy++) {
      for (let cx = 0; cx < N; cx++) {
        if (!cellCentroid(cx, cy, cz, p0)) continue;

        const d000 = deAt(cx, cy, cz) - iso;
        const d100 = deAt(cx + 1, cy, cz) - iso;
        const d010 = deAt(cx, cy + 1, cz) - iso;
        const d001 = deAt(cx, cy, cz + 1) - iso;
        const inside000 = d000 < 0;
        const flip = d000 >= 0;

        // +X edge — shared by cell, -(0,1,0), -(0,1,1), -(0,0,1)
        if (inside000 !== d100 < 0) {
          if (cellCentroid(cx, cy - 1, cz, p1) &&
              cellCentroid(cx, cy - 1, cz - 1, p2) &&
              cellCentroid(cx, cy, cz - 1, p3)) emitQuad(flip);
        }
        // +Y edge — shared by cell, -(0,0,1), -(1,0,1), -(1,0,0)
        if (inside000 !== d010 < 0) {
          if (cellCentroid(cx, cy, cz - 1, p1) &&
              cellCentroid(cx - 1, cy, cz - 1, p2) &&
              cellCentroid(cx - 1, cy, cz, p3)) emitQuad(flip);
        }
        // +Z edge — shared by cell, -(1,0,0), -(1,1,0), -(0,1,0). All same z.
        if (inside000 !== d001 < 0) {
          if (cellCentroid(cx - 1, cy, cz, p1) &&
              cellCentroid(cx - 1, cy - 1, cz, p2) &&
              cellCentroid(cx, cy - 1, cz, p3)) emitQuad(flip);
        }
      }
    }
  }
  if (onProgress) onProgress(1);

  // D10 — an empty result is a real outcome (the box misses the surface, or the
  // formula is a thin sheet this path cannot resolve), and it must be SAID rather
  // than written out as a valid-looking empty file.
  if (tris.length === 0 && !allowEmpty) {
    throw new MeshExtractError(
      "EMPTY_SURFACE",
      "no surface crossed this grid — the bounding box may miss the object, or the iso level may be outside its range",
    );
  }
  return Float64Array.from(tris);
}
