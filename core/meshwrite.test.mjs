import { test } from "node:test";
import assert from "node:assert/strict";
import { writeStlBinary, readStlTriangleCount } from "./meshwrite.js";

const TRI = Float64Array.from([0, 0, 0, 1, 0, 0, 0, 1, 0]);

test("binary STL has the documented byte layout", () => {
  const buf = writeStlBinary(TRI);
  // 80-byte header + u32 count + 50 bytes per triangle.
  assert.equal(buf.byteLength, 84 + 50);
  assert.equal(readStlTriangleCount(buf), 1);

  const dv = new DataView(buf);
  // Normal of a CCW triangle in the z=0 plane is +Z.
  assert.ok(Math.abs(dv.getFloat32(84, true) - 0) < 1e-6);
  assert.ok(Math.abs(dv.getFloat32(88, true) - 0) < 1e-6);
  assert.ok(Math.abs(dv.getFloat32(92, true) - 1) < 1e-6, "outward normal is +Z");
  // Then three vertices, then a 2-byte attribute word.
  assert.equal(dv.getFloat32(96, true), 0);
  assert.equal(dv.getFloat32(108, true), 1);
  assert.equal(dv.getUint16(132, true), 0, "no colour extension");
});

test("a reversed triangle gets the opposite facet normal", () => {
  const flipped = Float64Array.from([0, 0, 0, 0, 1, 0, 1, 0, 0]);
  const dv = new DataView(writeStlBinary(flipped));
  assert.ok(dv.getFloat32(92, true) < 0, "winding drives the facet normal");
});

test("a degenerate triangle gets a unit normal, never zero", () => {
  // Collinear points: the cross product is zero. Some slicers choke on a
  // (0,0,0) facet normal, so it falls back to +Z.
  const degenerate = Float64Array.from([0, 0, 0, 1, 0, 0, 2, 0, 0]);
  const dv = new DataView(writeStlBinary(degenerate));
  const n = [dv.getFloat32(84, true), dv.getFloat32(88, true), dv.getFloat32(92, true)];
  assert.ok(Math.abs(Math.hypot(...n) - 1) < 1e-6, "normal is unit length");
});

test("the header is written, truncated, and Latin-1 clean", () => {
  const long = "x".repeat(200);
  const buf = writeStlBinary(TRI, { header: long });
  assert.equal(buf.byteLength, 84 + 50, "a long header does not grow the file");
  const bytes = new Uint8Array(buf, 0, 80);
  assert.equal(bytes[79], 120, "header fills all 80 bytes");

  const uni = writeStlBinary(TRI, { header: "café ☕" });
  const ub = new Uint8Array(uni, 0, 80);
  for (let i = 0; i < 80; i++) assert.ok(ub[i] < 128, "header stays single-byte");
});

test("an empty soup writes a valid zero-triangle file", () => {
  const buf = writeStlBinary(new Float64Array(0));
  assert.equal(buf.byteLength, 84);
  assert.equal(readStlTriangleCount(buf), 0);
});

test("file size is 84 + 50n — the reason a fine export is ~50 MB", () => {
  const n = 1000;
  const many = new Float64Array(n * 9);
  for (let i = 0; i < n; i++) many.set(TRI, i * 9);
  const buf = writeStlBinary(many);
  assert.equal(buf.byteLength, 84 + 50 * n);
  assert.equal(readStlTriangleCount(buf), n);
  // Extrapolated: 1M triangles is ~50 MB, with every vertex stored three times.
  // That is the size argument for Surface Nets over MC33, and for 3MF over STL.
  assert.equal(50 * 1_000_000 + 84, 50_000_084);
});
