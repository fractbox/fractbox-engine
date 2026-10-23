// Mesh file writers. PR-1 ships binary STL only; PLY and glTF arrive in PR-4.
//
// PORT PROVENANCE (TESSELAVA_MESH_P01_IMPL.md §0). Ported from the mandel repo,
// `apps/vulkan/src/mesh/StlWriter.cpp` (original work by this project's owner,
// relicensed MIT — §0.1). Consumes geometry only; no distance-field math.
//
// ── What STL is, and what it costs ─────────────────────────────────────────
// A flat triangle soup: 80-byte header, u32 count, then 50 bytes per triangle
// (a normal, three vertices, a 2-byte attribute word). Little-endian; every
// target this engine runs on is little-endian.
//
// Two properties worth stating where the writer lives, because both bite later:
//   - **No units.** Slicers assume millimetres and are occasionally wrong. The
//     print layer (TESSELAVA_PRINT_EXPORT.md §6) recommends 3MF as the primary
//     print target for exactly this reason and keeps STL as the universal
//     fallback.
//   - **Vertices are triplicated**, so 50 bytes/triangle: a 1M-triangle export is
//     ~50 MB. This is the size argument for preferring Surface Nets, which emits
//     3-4x fewer triangles than MC33 for the same surface.

/**
 * @param {Float64Array|number[]} tris flat xyz triples, 9 per triangle
 * @param {object} [opts]
 * @param {string} [opts.header] banner text, truncated to 80 bytes
 * @returns {ArrayBuffer}
 */
export function writeStlBinary(tris, opts = {}) {
  const triCount = Math.floor(tris.length / 9);
  const buf = new ArrayBuffer(84 + triCount * 50);
  const dv = new DataView(buf);
  const bytes = new Uint8Array(buf);

  const banner = opts.header ?? "Binary STL exported by fractbox";
  for (let i = 0; i < banner.length && i < 80; i++) {
    const c = banner.charCodeAt(i);
    bytes[i] = c < 128 ? c : 63; // header is Latin-1; anything else becomes '?'
  }
  dv.setUint32(80, triCount, true);

  let o = 84;
  for (let t = 0; t < triCount; t++) {
    const b = t * 9;
    const ax = tris[b], ay = tris[b + 1], az = tris[b + 2];
    const bx = tris[b + 3], by = tris[b + 4], bz = tris[b + 5];
    const cx = tris[b + 6], cy = tris[b + 7], cz = tris[b + 8];
    // Face normal from the cross product. STL stores one per facet; many readers
    // ignore it and re-derive from winding, but a zero normal upsets some slicers,
    // so a degenerate triangle gets a unit Z rather than (0,0,0).
    const ux = bx - ax, uy = by - ay, uz = bz - az;
    const vx = cx - ax, vy = cy - ay, vz = cz - az;
    let nx = uy * vz - uz * vy;
    let ny = uz * vx - ux * vz;
    let nz = ux * vy - uy * vx;
    const L = Math.hypot(nx, ny, nz);
    if (L > 0) { nx /= L; ny /= L; nz /= L; } else { nx = 0; ny = 0; nz = 1; }

    dv.setFloat32(o, nx, true); dv.setFloat32(o + 4, ny, true); dv.setFloat32(o + 8, nz, true);
    dv.setFloat32(o + 12, ax, true); dv.setFloat32(o + 16, ay, true); dv.setFloat32(o + 20, az, true);
    dv.setFloat32(o + 24, bx, true); dv.setFloat32(o + 28, by, true); dv.setFloat32(o + 32, bz, true);
    dv.setFloat32(o + 36, cx, true); dv.setFloat32(o + 40, cy, true); dv.setFloat32(o + 44, cz, true);
    dv.setUint16(o + 48, 0, true); // attribute byte count — no colour extension
    o += 50;
  }
  return buf;
}

/** Triangle count encoded in an STL buffer, for round-trip checks. */
export function readStlTriangleCount(buf) {
  return new DataView(buf).getUint32(80, true);
}
