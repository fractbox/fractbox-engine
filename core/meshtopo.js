// Mesh topology gates — the checks that decide whether an extraction is sound.
//
// PORT PROVENANCE (TESSELAVA_MESH_P01_IMPL.md §0). Ported from the mandel repo,
// `apps/vulkan/tests/MeshTopologyChecks.h` (original work by this project's
// owner, relicensed MIT — §0.1). Note the source lives under `tests/`: this is
// the one module in PR-1 that promotes a test helper to a shipped `core/` module,
// because `connectedComponents` is needed at RUNTIME by the print layer
// (TESSELAVA_PRINT_EXPORT.md §4.1), not only by a gate. Consumes triangle
// geometry only; no distance-field math. §0 seam satisfied.
//
// ── Why `edgeCountsWelded` and not a quantised edge count ───────────────────
// The obvious implementation buckets vertex POSITIONS onto a fixed grid (mandel's
// sibling `edgeCounts` uses 1e-5) and counts edges between bucket ids. On dense
// meshes that merges genuinely distinct vertices, glues unrelated edges, and
// inflates the over-shared count by orders of magnitude — a flat, manifold-by-
// construction grid reported thousands of false over-shared at 1e-5, and bit-exact
// counting over-reports unmatched by ~60×. A gate built on it is worse than no
// gate, because it fails on correct meshes.
//
// So this measures the topology of the ARTIFACT THAT SHIPS: run the production
// welder, then count edges as sorted pairs of WELDED INDICES. An earlier mandel
// version snapped with its own nearbyint and silently diverged the day production
// moved to the neighbour-aware tolerance weld. Call the real welder.
//
// ── The acceptance asymmetry, which is deliberate ──────────────────────────
// `unmatched` is a HARD FAIL: an edge used by one triangle is a hole.
// `overShared` is REPORTED, NOT ASSERTED: an edge used by 3+ triangles can be a
// genuine non-manifold join, but can also be a measurement artifact, and hard-
// failing it makes the gate fire on meshes that are fine. Investigate; don't gate.
import { weldVertices } from "./meshweld.js";

/**
 * @param {Float64Array|number[]} tris flat xyz triples, 9 per triangle
 * @returns {{unmatched:number, overShared:number, totalEdges:number}}
 *
 * Returns an object. The C++ original is `void` with three out-parameters; that
 * shape has no reason to survive the port, and the change is deliberate rather
 * than incidental (plan truth #18).
 */
export function edgeCountsWelded(tris) {
  const w = weldVertices(tris);
  const counts = new Map();
  const bump = (a, b) => {
    const key = a < b ? a * 4294967296 + b : b * 4294967296 + a;
    counts.set(key, (counts.get(key) || 0) + 1);
  };
  const idx = w.indices;
  for (let i = 0; i < idx.length; i += 3) {
    bump(idx[i], idx[i + 1]);
    bump(idx[i + 1], idx[i + 2]);
    bump(idx[i], idx[i + 2]);
  }
  let unmatched = 0, overShared = 0;
  for (const c of counts.values()) {
    if (c === 1) unmatched++;
    else if (c > 2) overShared++;
  }
  return { unmatched, overShared, totalEdges: counts.size };
}

/**
 * Signed volume, V = (1/6)·Σ v0·(v1×v2), in f64.
 *
 * This is the orientation guard no topology check can provide. A consistently
 * INVERTED mesh is perfectly watertight, has every edge shared by exactly two
 * triangles, and sails through every gate above — while rendering inside-out
 * under backface culling and confusing every slicer. That is exactly how mandel's
 * reversed-Surface-Nets-winding bug (#285) shipped. Fourteen lines, and it
 * catches the class of bug a rewrite is most likely to introduce.
 *
 * Positive ⇒ outward-wound (counter-clockwise seen from outside).
 */
export function signedVolume(tris) {
  let v = 0;
  for (let i = 0; i + 8 < tris.length; i += 9) {
    const ax = tris[i], ay = tris[i + 1], az = tris[i + 2];
    const bx = tris[i + 3], by = tris[i + 4], bz = tris[i + 5];
    const cx = tris[i + 6], cy = tris[i + 7], cz = tris[i + 8];
    v += ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
  }
  return v / 6;
}

/**
 * Connected components over the WELDED index buffer (union-find, path halving).
 * A watertight genus-0 shell is 1; a nested-shell level-set soup fragments into
 * hundreds. Shipped rather than test-only — the print layer needs it at runtime
 * to find floating islands.
 */
export function connectedComponents(tris) {
  const w = weldVertices(tris);
  const n = w.positions.length / 3;
  if (n === 0) return 0;
  const parent = new Uint32Array(n);
  for (let i = 0; i < n; i++) parent[i] = i;
  const find = (x) => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  const union = (a, b) => {
    const ra = find(a), rb = find(b);
    if (ra !== rb) parent[ra] = rb;
  };
  const idx = w.indices;
  for (let i = 0; i < idx.length; i += 3) {
    union(idx[i], idx[i + 1]);
    union(idx[i + 1], idx[i + 2]);
  }
  // Count only roots that a face actually referenced — welding keeps the vertices
  // of dropped degenerate faces in the pool, and those would otherwise each read
  // as their own component.
  const used = new Uint8Array(n);
  for (let i = 0; i < idx.length; i++) used[idx[i]] = 1;
  const roots = new Set();
  for (let i = 0; i < n; i++) if (used[i]) roots.add(find(i));
  return roots.size;
}

/**
 * Euler characteristic χ = V − E + F over the welded mesh, and the genus it
 * implies for a closed orientable surface (χ = 2 − 2g).
 *
 * Used by PR-1's fixtures so "the sphere came out right" is CHECKED rather than
 * eyeballed: a sphere is genus 0 (χ=2), a torus genus 1 (χ=0).
 */
export function eulerCharacteristic(tris) {
  const w = weldVertices(tris);
  const idx = w.indices;
  const edges = new Set();
  const add = (a, b) => edges.add(a < b ? a * 4294967296 + b : b * 4294967296 + a);
  for (let i = 0; i < idx.length; i += 3) {
    add(idx[i], idx[i + 1]);
    add(idx[i + 1], idx[i + 2]);
    add(idx[i], idx[i + 2]);
  }
  const used = new Uint8Array(w.positions.length / 3);
  for (let i = 0; i < idx.length; i++) used[idx[i]] = 1;
  let V = 0;
  for (let i = 0; i < used.length; i++) if (used[i]) V++;
  const E = edges.size;
  const F = idx.length / 3;
  return { V, E, F, chi: V - E + F };
}
