import { test } from "node:test";
import assert from "node:assert/strict";
import { weldVertices } from "./meshweld.js";

// Two triangles sharing an edge, with the shared vertices offset by `jitter` on
// the second — the shape a grid extractor actually produces, where adjacent cells
// compute the same crossing in a different float order.
function sharedEdge(scale, jitter) {
  const j = jitter;
  return Float64Array.from([
    0, 0, 0, scale, 0, 0, 0, scale, 0,
    scale + j, j, j, 0 + j, scale + j, j, scale, scale, 0,
  ]);
}

test("welds coincident vertices and indexes the mesh", () => {
  const w = weldVertices(sharedEdge(1, 0));
  assert.equal(w.positions.length / 3, 4, "two triangles sharing an edge → 4 vertices");
  assert.equal(w.indices.length, 6);
  assert.equal(w.srcFace.length, 2);
});

// ── The #568 regression: why the epsilon scales with coordinate magnitude ───
test("a ULP-apart seam welds at coordinate scale 200", () => {
  const scale = 200;
  // One float32 ULP at |x|=200 is ~2.4e-5 — twenty-four times the historical
  // fixed 1e-6 tolerance. This is the case where a fixed epsilon stops welding
  // shared edges and leaves seam holes.
  const ulp = 2.4e-5;
  const w = weldVertices(sharedEdge(scale, ulp));
  assert.equal(w.positions.length / 3, 4, "scale-adaptive epsilon still merges the seam");
  assert.ok(w.eps > 1e-6, `epsilon must scale with magnitude, got ${w.eps}`);
  // eps = maxAbs × 5e-7, where maxAbs is the largest coordinate in the SOUP
  // (scale + jitter here, not scale) — compare relatively.
  assert.ok(
    Math.abs(w.eps / ((scale + ulp) * 5e-7) - 1) < 1e-9,
    `eps = maxAbs × 5e-7, got ${w.eps}`,
  );

  // The negative control: a FIXED 1e-6 would not have merged these, which is the
  // whole point of the formula.
  assert.ok(ulp > 1e-6, "the jitter exceeds the old fixed tolerance");
});

test("at small scales the epsilon stays at the historical floor", () => {
  const w = weldVertices(sharedEdge(1, 0));
  assert.equal(w.eps, 1e-6, "maxAbs ≤ 2 keeps eps at the 1e-6 floor");
});

test("genuinely distinct points are not fused", () => {
  const w = weldVertices(sharedEdge(1, 0.1));
  assert.equal(w.positions.length / 3, 6, "0.1 apart is far beyond eps — stays distinct");
});

test("the 27-neighbour probe catches a cell-boundary straddle", () => {
  // Two points either side of a hash-cell boundary, within eps. A single-cell
  // hash misses this; mandel's predecessor left 22,388 unmatched edges on a
  // CLOSED mesh for exactly this reason.
  const eps = 1e-6;
  const onBoundary = eps * 1000; // an exact multiple of the cell side
  const tris = Float64Array.from([
    onBoundary, 0, 0, 1, 0, 0, 0, 1, 0,
    onBoundary - eps * 0.4, 0, 0, 0, 1, 0, 1, 1, 0,
  ]);
  const w = weldVertices(tris);
  const near = [...Array(w.positions.length / 3).keys()].filter(
    (i) => Math.abs(w.positions[i * 3] - onBoundary) <= eps,
  );
  assert.equal(near.length, 1, "the straddling pair merged into one vertex");
});

test("degenerate faces are dropped but their vertices stay in the pool", () => {
  // A sliver that tolerance-welds to fewer than three unique vertices.
  const tris = Float64Array.from([
    0, 0, 0, 1, 0, 0, 1e-12, 0, 0, // collapses: v0 == v2
    0, 0, 0, 1, 0, 0, 0, 1, 0,
  ]);
  const w = weldVertices(tris);
  assert.equal(w.indices.length / 3, 1, "the degenerate face is dropped");
  assert.equal(w.srcFace.length, 1);
  assert.equal(w.srcFace[0], 1, "srcFace maps the kept face back to soup index 1");
  // Correlating welded faces to soup triangles by index would be wrong here —
  // which is exactly why srcFace exists.
});

test("cancelling normals get a unit fallback, never a zero normal", () => {
  const tris = Float64Array.from([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const normals = Float64Array.from([0, 0, 1, 0, 0, 1, 0, 0, 1]);
  const w = weldVertices(tris, { normals });
  for (let i = 0; i < w.normals.length; i += 3) {
    const L = Math.hypot(w.normals[i], w.normals[i + 1], w.normals[i + 2]);
    assert.ok(Math.abs(L - 1) < 1e-12, "every normal is unit length");
  }

  // Opposed normals at a shared vertex cancel to zero; a zero normal makes
  // Blender/MeshLab disable smooth shading or render the vertex black.
  const opposed = Float64Array.from([
    0, 0, 0, 1, 0, 0, 0, 1, 0,
    0, 0, 0, 0, 1, 0, 1, 0, 0,
  ]);
  const oppNormals = Float64Array.from([
    0, 0, 1, 0, 0, 1, 0, 0, 1,
    0, 0, -1, 0, 0, 1, 0, 0, 1,
  ]);
  const w2 = weldVertices(opposed, { normals: oppNormals });
  const L0 = Math.hypot(w2.normals[0], w2.normals[1], w2.normals[2]);
  assert.ok(Math.abs(L0 - 1) < 1e-12, "cancelled normal falls back to unit, not zero");
});

test("colors are take-first, not averaged", () => {
  const tris = sharedEdge(1, 0);
  const colors = new Float64Array(tris.length);
  colors[0] = 1; colors[1] = 0; colors[2] = 0; // first vertex red
  const w = weldVertices(tris, { colors });
  assert.equal(w.colors[0], 1);
  assert.equal(w.colors[1], 0);
});

test("an empty soup welds to an empty mesh rather than throwing", () => {
  const w = weldVertices(new Float64Array(0));
  assert.equal(w.positions.length, 0);
  assert.equal(w.indices.length, 0);
});
