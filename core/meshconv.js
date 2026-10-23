// Coordinate-convention transform for exported meshes.
//
// PORT PROVENANCE (TESSELAVA_MESH_P01_IMPL.md §0). Ported from the mandel repo,
// `apps/vulkan/src/CoordConvention.{h,cpp}` and `src/mesh/MeshConvention.cpp`
// (original work by this project's owner, relicensed MIT — §0.1). Note that
// CoordConvention lives one directory ABOVE mandel's `src/mesh/`, outside the
// directory this port is otherwise scoped to — named explicitly here so it is not
// missed in the §0 checklist. Consumes geometry only; no distance-field math.
//
// A convention is a signed permutation of the axes: six numbers, not a general
// matrix, because that is all any of these targets needs. The native mesh is
// right-handed and outward-wound; a convention whose determinant is negative is a
// mirror, and a mirror REVERSES triangle winding — so the winding flip is not a
// per-target preference, it is forced by det(M) < 0. Getting that wrong produces
// a mesh that is geometrically correct and lit inside-out.

/** Each entry maps a source axis to a signed destination axis. */
export const CONVENTIONS = {
  // Engine-native: identity. Y up, right-handed.
  raw: [1, 0, 0, 0, 1, 0, 0, 0, 1],
  // glTF / Maya: Y up, right-handed — same as native.
  gltf: [1, 0, 0, 0, 1, 0, 0, 0, 1],
  // Blender / most DCC: Z up, right-handed. (x, y, z) → (x, -z, y)
  blender: [1, 0, 0, 0, 0, -1, 0, 1, 0],
  // Unity: Y up, LEFT-handed — det < 0, so winding flips.
  unity: [1, 0, 0, 0, 1, 0, 0, 0, -1],
  // Unreal: Z up, left-handed. (x, y, z) → (x, z, y) with a handedness flip.
  unreal: [1, 0, 0, 0, 0, 1, 0, 1, 0],
};

export function determinant3(m) {
  return (
    m[0] * (m[4] * m[8] - m[5] * m[7]) -
    m[1] * (m[3] * m[8] - m[5] * m[6]) +
    m[2] * (m[3] * m[7] - m[4] * m[6])
  );
}

/**
 * Apply a convention to a triangle soup, flipping winding when det < 0.
 * @param {Float64Array|number[]} tris flat xyz triples, 9 per triangle
 * @param {number[]|string} conv a 9-number matrix or a CONVENTIONS key
 * @returns {Float64Array}
 */
export function applyConvention(tris, conv) {
  const m = typeof conv === "string" ? CONVENTIONS[conv] : conv;
  if (!m) throw new Error(`unknown coordinate convention: ${conv}`);
  const flip = determinant3(m) < 0;
  const out = new Float64Array(tris.length);
  const put = (dst, src) => {
    const x = tris[src], y = tris[src + 1], z = tris[src + 2];
    out[dst] = m[0] * x + m[1] * y + m[2] * z;
    out[dst + 1] = m[3] * x + m[4] * y + m[5] * z;
    out[dst + 2] = m[6] * x + m[7] * y + m[8] * z;
  };
  for (let i = 0; i + 8 < tris.length; i += 9) {
    if (flip) {
      // Reverse vertex order so the transformed face still points outward.
      put(i, i);
      put(i + 3, i + 6);
      put(i + 6, i + 3);
    } else {
      put(i, i);
      put(i + 3, i + 3);
      put(i + 6, i + 6);
    }
  }
  return out;
}
