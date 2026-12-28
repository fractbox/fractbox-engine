// Triangle soup → indexed mesh, with a scale-adaptive tolerance weld.
//
// PORT PROVENANCE (TESSELAVA_MESH_P01_IMPL.md §0). Ported from the mandel repo,
// `apps/vulkan/src/mesh/MeshWeld.{h,cpp}` (original work by this project's owner,
// relicensed MIT — §0.1). Consumes triangle geometry only; no distance-field
// math, nothing from mandel's MB3D-derived renderer core. §0 seam satisfied by
// construction — this module imports nothing.
//
// ── Why the epsilon scales with coordinate magnitude ────────────────────────
// Marching over a grid, adjacent cells compute the SAME edge crossing
// t = d[a]/(d[a]-d[b]) in a different float order, so shared vertices land ~1 ULP
// apart rather than bit-identical. A float32 ULP is ~1.19e-7·|x|, so any FIXED
// tolerance fails once coordinates grow: at a camera-frame scale of 200 one ULP
// is ~2.4e-5, twenty-four times the historical 1e-6, and shared edges stop
// welding — seam holes (mandel #568). kWeldEpsPerUnit = 5e-7 is ~4 ULPs per unit
// magnitude; at typical fractal scales (maxAbs ≤ 2) it stays at the historical
// 1e-6. Genuinely distinct surface points sit many orders further apart at their
// own scale, so nothing separate fuses.
//
// ⚠ `maxAbs` is a property of THE WHOLE SOUP. Welding slabs independently gives
// each a different epsilon, hence different merges and different degenerate
// drops — so a multi-slab extraction must be CONCATENATED and welded ONCE before
// its triangle count can be compared with a single-slab one (plan PR-1 gate M2).
const WELD_EPS_FLOOR = 1.0e-6;
const WELD_EPS_PER_UNIT = 5.0e-7; // ≈ 4 float32 ULPs per unit magnitude

// Hash-grid cell side == the weld epsilon, so any two points within eps
// (Chebyshev) differ by at most one cell index per axis — which is what makes the
// 27-cell probe exhaustive. mandel's predecessor hashed into a single cell and
// merged only exact-cell matches, so two ~1-ULP copies straddling a cell boundary
// landed in adjacent cells and never merged: a CLOSED MengerSmt reported 22,388
// unmatched edges. The 27-probe drives that to 0.
//
// mandel keys the grid by a packed int64. JS has no cheap exact int64, so this
// port uses a 32-bit Math.imul hash with explicit bucket chaining. That is
// CORRECT, not an approximation: every bucket candidate is re-verified by actual
// distance below, so a hash collision costs a comparison, never a wrong merge.
function cellHash(a, b, c) {
  let h = Math.imul(a | 0, 73856093) ^ Math.imul(b | 0, 19349663) ^ Math.imul(c | 0, 83492791);
  h ^= h >>> 15;
  return h | 0;
}

/**
 * @param {Float64Array|number[]} tris flat xyz triples, 9 numbers per triangle
 * @param {object} [opts]
 * @param {Float64Array|number[]|null} [opts.normals] per-soup-vertex normals, same layout
 * @param {Float64Array|number[]|null} [opts.colors]  per-soup-vertex rgb, same layout
 * @returns {{positions:Float64Array, normals:Float64Array|null, colors:Float64Array|null,
 *            indices:Uint32Array, srcFace:Uint32Array, eps:number}}
 */
export function weldVertices(tris, opts = {}) {
  const { normals = null, colors = null } = opts;
  const triCount = Math.floor(tris.length / 9);

  let maxAbs = 0;
  for (let i = 0; i < triCount * 9; i++) {
    const a = Math.abs(tris[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const eps = Math.max(WELD_EPS_FLOOR, maxAbs * WELD_EPS_PER_UNIT);

  // welded ≈ 0.4–0.5× soup in practice; reserve accordingly.
  const guess = Math.max(8, (triCount * 3) >> 1);
  const px = new Float64Array(guess), py = new Float64Array(guess), pz = new Float64Array(guess);
  let nx = null, ny = null, nz = null;
  if (normals) { nx = new Float64Array(guess); ny = new Float64Array(guess); nz = new Float64Array(guess); }
  let cr = null, cg = null, cb = null;
  if (colors) { cr = new Float64Array(guess); cg = new Float64Array(guess); cb = new Float64Array(guess); }
  let vCount = 0;
  let cap = guess;

  let PX = px, PY = py, PZ = pz, NX = nx, NY = ny, NZ = nz, CR = cr, CG = cg, CB = cb;
  const ensure = () => {
    if (vCount < cap) return;
    const n = cap * 2;
    const g = (src) => { if (!src) return null; const d = new Float64Array(n); d.set(src); return d; };
    PX = g(PX); PY = g(PY); PZ = g(PZ);
    NX = g(NX); NY = g(NY); NZ = g(NZ);
    CR = g(CR); CG = g(CG); CB = g(CB);
    cap = n;
  };

  const grid = new Map(); // hash → array of vertex indices

  function findOrAdd(x, y, z, vni, colIdx) {
    const cx = Math.floor(x / eps), cy = Math.floor(y / eps), cz = Math.floor(z / eps);
    for (let dz = -1; dz <= 1; dz++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const bucket = grid.get(cellHash(cx + dx, cy + dy, cz + dz));
          if (!bucket) continue;
          for (let k = 0; k < bucket.length; k++) {
            const vi = bucket[k];
            if (Math.abs(PX[vi] - x) <= eps && Math.abs(PY[vi] - y) <= eps && Math.abs(PZ[vi] - z) <= eps) {
              // Normals accumulate UNNORMALIZED at the shared vertex, normalized
              // in one pass at the end — that is what makes the weld smooth.
              if (NX && vni >= 0) { NX[vi] += normals[vni]; NY[vi] += normals[vni + 1]; NZ[vi] += normals[vni + 2]; }
              // Colors: take-first, no averaging (matches the reference).
              return vi;
            }
          }
        }
      }
    }
    ensure();
    const vi = vCount++;
    PX[vi] = x; PY[vi] = y; PZ[vi] = z;
    if (NX) { NX[vi] = vni >= 0 ? normals[vni] : 0; NY[vi] = vni >= 0 ? normals[vni + 1] : 0; NZ[vi] = vni >= 0 ? normals[vni + 2] : 0; }
    if (CR) { CR[vi] = colors[colIdx]; CG[vi] = colors[colIdx + 1]; CB[vi] = colors[colIdx + 2]; }
    const key = cellHash(cx, cy, cz);
    const b = grid.get(key);
    if (b) b.push(vi); else grid.set(key, [vi]);
    return vi;
  }

  const idx = [];
  const srcFace = [];
  for (let t = 0; t < triCount; t++) {
    const base = t * 9;
    const a = findOrAdd(tris[base], tris[base + 1], tris[base + 2], normals ? base : -1, base);
    const b = findOrAdd(tris[base + 3], tris[base + 4], tris[base + 5], normals ? base + 3 : -1, base + 3);
    const c = findOrAdd(tris[base + 6], tris[base + 7], tris[base + 8], normals ? base + 6 : -1, base + 6);
    // Degenerate drop (mandel #560): tolerance welding can collapse a sliver to
    // fewer than three unique vertices. The FACE is dropped; its vertices stay in
    // the pool. Consumers correlating welded faces back to soup triangles must go
    // through srcFace — never by index, since indices.length < tris.length here.
    if (a === b || b === c || a === c) continue;
    idx.push(a, b, c);
    srcFace.push(t);
  }

  if (NX) {
    for (let v = 0; v < vCount; v++) {
      const L = Math.hypot(NX[v], NY[v], NZ[v]);
      if (L <= 1e-20) {
        // Cancelling face normals (saddles, MC tie-breakers). A ZERO normal makes
        // Blender/MeshLab disable smooth shading or render the vertex black, so
        // force a unit normal rather than leave it degenerate.
        NX[v] = 0; NY[v] = 0; NZ[v] = 1;
      } else {
        NX[v] /= L; NY[v] /= L; NZ[v] /= L;
      }
    }
  }

  const positions = new Float64Array(vCount * 3);
  for (let v = 0; v < vCount; v++) {
    positions[v * 3] = PX[v]; positions[v * 3 + 1] = PY[v]; positions[v * 3 + 2] = PZ[v];
  }
  let outN = null;
  if (NX) {
    outN = new Float64Array(vCount * 3);
    for (let v = 0; v < vCount; v++) { outN[v * 3] = NX[v]; outN[v * 3 + 1] = NY[v]; outN[v * 3 + 2] = NZ[v]; }
  }
  let outC = null;
  if (CR) {
    outC = new Float64Array(vCount * 3);
    for (let v = 0; v < vCount; v++) { outC[v * 3] = CR[v]; outC[v * 3 + 1] = CG[v]; outC[v * 3 + 2] = CB[v]; }
  }

  return {
    positions,
    normals: outN,
    colors: outC,
    indices: Uint32Array.from(idx),
    srcFace: Uint32Array.from(srcFace),
    eps,
  };
}
