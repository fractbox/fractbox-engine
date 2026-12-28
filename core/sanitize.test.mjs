// Zero-tooling guard for the untrusted-input sanitizer. sanitize.js is the funnel
// every share link / dropped PNG / pasted JSON passes through before it reaches
// the renderer, but until now it was only exercised from app/test/*.ts — which
// does NOT travel with the raw-ESM engine (the OSS mirror ships core/ alone).
// These run in plain Node so the hardening is guarded build-lessly.
//
// Run: node --test core/sanitize.test.mjs   (*.test.mjs → not app-served surface)
import assert from "node:assert/strict";
import { test } from "node:test";
import {
  sanitizeFormula,
  sanitizeScene,
  sanitizeHybrid,
  BLANK,
  cleanText,
  MAX_NAME,
  clampParam,
} from "./sanitize.js";
import { MAX_FLAT_OPS, MAX_ITERS } from "./limits.js";
import { HYBRID_MAX_SLOTS } from "./hybridmodel.js";
import { COLOR_MODE_MAX } from "./coloring.js";
import { byKey, OPERATORS } from "./operators.js";
import { makeDE } from "./cpu.js";
import { unpackContainer, decodeFormula, TAG } from "./sharecodec.js";

const flat = (over = {}) => ({
  name: "T",
  ops: [
    { key: "boxFold", values: [1] },
    { key: "scale", values: [2] },
  ],
  camera: { yawDeg: 35, pitchDeg: 22, dist: 14, fovDeg: 42 },
  ...over,
});

test("valid flat formula round-trips its ops and a finite camera", () => {
  const f = sanitizeFormula(flat());
  assert.deepEqual(
    f.ops.map((o) => o.key),
    ["boxFold", "scale"],
  );
  assert.ok(Object.values(f.camera).every((n) => Number.isFinite(n)));
});

test("unknown operator throws (fails closed, never silently drops)", () => {
  assert.throws(
    () => sanitizeFormula(flat({ ops: [{ key: "__nope__", values: [] }] })),
    /unknown operator/,
  );
});

test("garbage camera can't produce a NaN (black-render) camera", () => {
  const f = sanitizeFormula(flat({ camera: { dist: "xxx", fovDeg: null } }));
  assert.ok(Object.values(f.camera).every((n) => Number.isFinite(n)));
  assert.equal(f.camera.dist, BLANK.camera.dist); // defaulted, not NaN
});

test("short juliaC is padded to exactly 3 (no undefined into the Float32Array)", () => {
  const f = sanitizeFormula(flat({ julia: true, juliaC: [1] }));
  assert.deepEqual(f.juliaC, [1, 0, 0]);
});

test("garbage deOption is coerced to the 0..3 range", () => {
  assert.equal(sanitizeFormula(flat({ deOption: "9" })).deOption, 3);
  assert.equal(sanitizeFormula(flat({ deOption: -5 })).deOption, 0);
  assert.equal(sanitizeFormula(flat({ deOption: "abc" })).deOption, 2); // default
});

test("name/note strip control chars (GLSL-export injection) and length-cap", () => {
  const f = sanitizeFormula(
    flat({ name: "line1\n} evil {", note: "x".repeat(500) }),
  );
  assert.ok(!/[\n\r]/.test(f.name), "newline stripped from name");
  assert.equal(f.name, "line1 } evil {");
  assert.ok(f.note.length <= 120);
});

test("flat op-count is capped at MAX_FLAT_OPS (unified to the smaller tier — item 2)", () => {
  const many = Array.from({ length: 1000 }, () => ({
    key: "boxFold",
    values: [1],
  }));
  const f = sanitizeFormula(flat({ ops: many }));
  assert.ok(
    f.ops.length <= MAX_FLAT_OPS,
    `expected ≤${MAX_FLAT_OPS} ops, got ${f.ops.length}`,
  );
});

test("scene: objType clamped, object count capped, coloring mode survives", () => {
  const objs = Array.from({ length: 20 }, () => ({ objType: 99, ops: [] }));
  const f = sanitizeScene({
    ...flat({ ops: [] }),
    objects: objs,
    coloring: { mode: 1 },
  });
  assert.ok(f.objects.length <= 8, "MAX_OBJECTS cap");
  assert.ok(
    f.objects.every((o) => o.objType >= 0 && o.objType <= 6),
    "objType clamped",
  );
  // SCENES.md §Coloring (amends CSG §3.8): Glow/Bands render on scenes via
  // orbit-free signals now, so a shared scene KEEPS its chosen mode.
  assert.equal(f.coloring.mode, 1, "scene coloring mode survives sanitize");
});

test("hybrid: schedule clamps so a,b ≥ 1 and a+b ≤ 12", () => {
  const f = sanitizeHybrid(
    flat({
      hybrid: {
        b: { ops: [{ key: "scale", values: [2] }] },
        schedule: { a: 99, b: 99 },
      },
    }),
  );
  assert.ok(f.hybrid.schedule.a >= 1 && f.hybrid.schedule.b >= 1);
  assert.ok(f.hybrid.schedule.a + f.hybrid.schedule.b <= 12);
});

test("BLANK is a valid, sanitizable empty slate", () => {
  const f = sanitizeFormula({ ...BLANK });
  assert.deepEqual(f.ops, []);
  assert.ok(Object.values(f.camera).every((n) => Number.isFinite(n)));
});

// ── D0 new-form objects (PRIMITIVE_DIFS_D0 §2.4) ────────────────────────────

test("sanitizeScene: new-form shapeId keeps ops (mixed object), registry-clamps params", () => {
  const f = sanitizeScene({
    name: "d0",
    ops: [],
    objects: [
      {
        shapeId: 4, // cylinder: 2 declared params → slots 2/3 must zero
        shapeParams: [99999, -5, 7, 1],
        ops: [{ key: "boxFold", values: [1] }],
        iters: 6,
        addC: true,
      },
    ],
  });
  const o = f.objects[0];
  assert.equal(o.shapeId, 4);
  assert.equal(o.ops.length, 1, "mixed object keeps its chain");
  assert.equal(o.shapeParams[0], 1e4, "clamped to engine max");
  assert.equal(o.shapeParams[1], 1e-4, "positive-size param floored");
  assert.equal(o.shapeParams[2], 0, "undeclared slot zeroed");
  assert.equal(o.shapeParams[3], 0, "undeclared slot zeroed");
  assert.equal(
    o.objType,
    0,
    "mixed presents as objType 0 (conservative alias)",
  );
});

test("sanitizeScene: shapeId clamps to the registry range; iterShape needs a leaf", () => {
  const f = sanitizeScene({
    name: "d0",
    ops: [],
    objects: [
      { shapeId: 240, shapeParams: [1] },
      { shapeId: 0, iterShape: true, ops: [{ key: "scale", values: [2] }] },
    ],
  });
  assert.equal(
    f.objects[0].shapeId,
    240,
    "out-of-registry id PRESERVED (render degrades, re-share intact)",
  );
  assert.deepEqual(
    f.objects[0].shapeParams,
    [1, 0, 0, 0],
    "unknown-leaf params engine-clamped",
  );
  assert.equal(
    f.objects[1].iterShape,
    undefined,
    "iterShape dropped without a leaf",
  );
});

test("sanitizeScene: new-form pure leaf mirrors primParam aliases for evaluate.js", () => {
  const f = sanitizeScene({
    name: "d0",
    ops: [],
    objects: [{ shapeId: 4, shapeParams: [0.5, 0.9] }],
  });
  const o = f.objects[0];
  assert.equal(
    o.objType,
    4,
    "true legacy-range pure leaf presents its shapeId",
  );
  assert.equal(o.primParam, 0.5);
  assert.equal(o.primParam2, 0.9);
});

test("sanitizeScene: legacy objects are untouched by the new branch (pin)", () => {
  const f = sanitizeScene({
    name: "legacy",
    ops: [],
    objects: [{ objType: 2, primParam: 0.5, deOption: 3, julia: true }],
  });
  const o = f.objects[0];
  assert.equal(o.objType, 2);
  assert.equal(
    o.deOption,
    0,
    "legacy primitives still force deOption 0 (wire pin)",
  );
  assert.equal(o.shapeId, undefined, "legacy JSON gains no new fields");
});

// ── #538 hardening: slice-then-map, slot op caps, coloring, registry clamps ──
// Hostile-input set (upgraded from #537's paste-from-AI pre-flight). The rule
// these encode: a formula that is merely OUT OF RANGE is clamped and kept, a
// formula that is STRUCTURALLY wrong (unknown operator, wrong container type)
// still fails closed. Sanitize repairs values; it never invents operators.

test("#538/1 oversized hybrid.slots[] is sliced BEFORE it is mapped", () => {
  // The proof is the throw that does NOT happen: garbage in a slot past the cap
  // can only be silent if that slot was dropped before sanitizeOps ever saw it.
  const slot = () => ({ ops: [{ key: "scale", values: [2] }] });
  const f = sanitizeFormula(
    flat({
      hybrid: {
        slots: [
          slot(),
          slot(),
          slot(),
          { ops: [{ key: "__nope__", values: [] }] }, // past A+3 — never validated
          ...Array.from({ length: 5000 }, slot),
        ],
        schedule: { counts: [1, 1, 1, 1] },
      },
    }),
  );
  assert.equal(f.hybrid.slots.length, HYBRID_MAX_SLOTS - 1, "A + 3 kept");
  assert.equal(f.hybrid.schedule.counts.length, HYBRID_MAX_SLOTS);
});

test("#538/2 per-slot ops are capped exactly like slot A (legacy + N-slot)", () => {
  // absFold takes ZERO params, so a huge slot slips past the MAX_PARAMS check —
  // op COUNT was the ungoverned dimension.
  const many = Array.from({ length: 4000 }, () => ({ key: "absFold" }));
  const legacy = sanitizeFormula(flat({ hybrid: { b: { ops: many } } }));
  assert.equal(legacy.hybrid.b.ops.length, MAX_FLAT_OPS, "slot B capped");

  const n = sanitizeFormula(
    flat({
      hybrid: {
        slots: [{ ops: many }, { ops: many }],
        schedule: { counts: [1, 1, 1] },
      },
    }),
  );
  assert.ok(
    n.hybrid.slots.every((s) => s.ops.length === MAX_FLAT_OPS),
    "every N-slot capped",
  );
});

test("#538/2 an unknown op INSIDE the cap still throws (structural ≠ range)", () => {
  assert.throws(
    () =>
      sanitizeFormula(
        flat({ hybrid: { b: { ops: [{ key: "__nope__", values: [] }] } } }),
      ),
    /unknown operator/,
  );
});

test("#538/3 scene coloring is clamped, not passed through raw", () => {
  const f = sanitizeScene({
    ...flat({ ops: [] }),
    objects: [{ objType: 1 }],
    coloring: {
      mode: 99, // renders as Address on WGSL but Surface on GLSL if unclamped
      stripeFreq: -4,
      iridescence: 12,
      palettePhase: -3,
      colA: [5, -1], // short AND out of gamut
      light: { dir: [0, 0, 0], intensity: 1e9, exposure: -50, ao: NaN },
      palette: {
        on: true,
        stops: [
          ...Array.from({ length: 255 }, () => ({ c: [1, 0, 0], p: 0.5 })),
          { p: 0.5 }, // no `c` — srgbToOklab destructures this and throws
        ],
      },
    },
  });
  const c = f.coloring;
  assert.equal(c.mode, COLOR_MODE_MAX, "mode clamped to the emitter's ceiling");
  assert.equal(c.stripeFreq, 1);
  assert.equal(c.iridescence, 1);
  assert.equal(c.palettePhase, 0);
  assert.equal(c.colA.length, 3, "uniform writers index [0..2] blind");
  assert.ok(c.colA.every((x) => x >= 0 && x <= 1));
  assert.ok(
    Math.hypot(...c.light.dir) > 0.5,
    "a zero light dir would normalize() to NaN in both shaders",
  );
  assert.equal(c.light.intensity, 2.5);
  assert.equal(c.light.exposure, -1);
  assert.equal(c.light.ao, 0.55, "NaN falls back to the default, not through");
  assert.equal(c.palette.stops.length, 8, "decoder never capped the u8 count");
  assert.ok(
    c.palette.stops.every((s) => Array.isArray(s.c) && s.c.length === 3),
    "no stop reaches oklab.js without its color",
  );
});

test("#538/3 coloring sanitize is SHAPE-PRESERVING (byte stability)", () => {
  // The 11 shipped themes carry only these four keys, and encodeColoring keys
  // its defaults off ABSENCE — materializing light/palette here would rewrite
  // every themed link on re-share.
  const theme = { mode: 1, colA: [0.9, 0.5, 0.2], colB: [0.2, 0.6, 0.9], bg: [0, 0, 0] }; // prettier-ignore
  const f = sanitizeScene({
    ...flat({ ops: [] }),
    objects: [{ objType: 1 }],
    coloring: theme,
  });
  assert.deepEqual(f.coloring, theme, "in-range coloring round-trips exactly");
  assert.deepEqual(Object.keys(f.coloring).sort(), ["bg", "colA", "colB", "mode"]); // prettier-ignore

  const empty = sanitizeScene({
    ...flat({ ops: [] }),
    objects: [{ objType: 1 }],
    coloring: "not an object",
  });
  assert.equal(
    empty.coloring,
    undefined,
    "junk coloring is dropped, not faked",
  );
});

test("#720 sub-f32-normal params flush to a true 0 (cross-tier on/off agreement)", () => {
  // Math.fround(1e-300) === 0: the GPU tiers' Float32Array upload delivers
  // exactly 0.0 so their `> 0.0` fold gates read OFF, while the CPU tier
  // compared the f64 value and read ON — the live render showed the unfolded
  // formula while the ASCII fallback / capture settle / evaluate oracle all
  // saw a degenerate collapsed orbit. Flush exactly what f32 flushes.
  const f = sanitizeFormula(
    flat({
      ops: [
        { key: "modFold", values: [1e-300, 2, 0] },
        { key: "mirrorShells", values: [1e-310, 0] },
      ],
    }),
  );
  assert.equal(f.ops[0].values[0], 0, "sub-normal CellX flushes to 0 (off)");
  assert.equal(f.ops[0].values[1], 2, "representable values untouched");
  assert.equal(f.ops[1].values[0], 0, "sub-normal Spacing flushes to 0 (off)");
  // ordinary small-but-normal values survive byte-identically
  const g = sanitizeFormula(
    flat({ ops: [{ key: "modFold", values: [0.05, 0, 0] }] }),
  );
  assert.equal(g.ops[0].values[0], 0.05);
});

test("#538/4 op values clamp (bounded: registry [min,max]; offset: wide bound, #697), never rejected", () => {
  const f = sanitizeFormula(
    flat({
      ops: [
        { key: "scale", values: [1e30] }, // 'bounded' → registry max
        { key: "surfFold", values: [-1e9] }, // 'offset' → wide lower edge (min>0 → 1e-4)
        { key: "translate", values: [1e12, "junk", -1e12] }, // 'offset' → ±100 (never tighter than the registry range)
      ],
    }),
  );
  const p = (k) => byKey(k).params;
  assert.equal(f.ops[0].values[0], p("scale")[0].max);
  assert.equal(f.ops[1].values[0], 1e-4);
  assert.deepEqual(f.ops[2].values, [
    100,
    p("translate")[1].default, // non-numeric → default, as before
    -100,
  ]);
  assert.ok(
    f.ops.every((o) => o.values.every(Number.isFinite)),
    "no inf/NaN survives into the op buffer",
  );
});

test("#538/4 in-range op values are untouched (the clamp is not a quantizer)", () => {
  // Values that ride BETWEEN slider steps must survive — the share codec
  // quantizes to 0.01 on its own; sanitize must not re-grid them.
  const vals = [1.23456789, -0.000123, 3.14159];
  const f = sanitizeFormula(
    flat({ ops: [{ key: "translate", values: vals }] }),
  );
  assert.deepEqual(f.ops[0].values, vals);
});

// ── #697 / F7-19: import clamp split into offset / bounded classes ───────────
// #538 clamped every param to its slider range, which re-shaped pre-#538 saves.
// 'offset' params (additive / positional / angular) now use the wide leaf bound;
// 'bounded' params (multiplicative / power / selector) stay strict, or carry an
// explicit hardMin/hardMax that caps the multiplier.
const sanitizedOps = (ops, over = {}) =>
  sanitizeFormula(
    flat({ ops: ops.map(([key, values]) => ({ key, values })), ...over }),
  ).ops;

test("#697 every registry param declares an explicit clampClass", () => {
  let n = 0;
  for (const o of OPERATORS)
    for (const p of o.params) {
      n++;
      const id = `${o.key}.${p.name}`;
      assert.ok(
        p.clampClass === "offset" || p.clampClass === "bounded",
        `${id} must declare clampClass 'offset' | 'bounded' (got ${p.clampClass})`,
      );
      assert.ok(Number.isFinite(p.min) && Number.isFinite(p.max), id);
      if (p.hardMin !== undefined || p.hardMax !== undefined) {
        assert.equal(
          p.clampClass,
          "bounded",
          `${id}: hard bounds on a non-bounded param`,
        );
        assert.ok(
          (p.hardMin ?? p.min) <= (p.hardMax ?? p.max),
          `${id}: hardMin > hardMax`,
        );
      }
    }
  assert.ok(n > 100, "the registry walk found the params");
});

test("#697 every multiplier driver (W_MUL_K / W_MUL_SCALE / bulb) is 'bounded'", () => {
  // A wide bound on a compounding param re-opens the #538 inf/NaN hole, so the
  // wRule drivers may only widen via an explicit hardMax (the fold radii).
  // The one exception is an additive param that merely lives on a mul_k op:
  // radialInvert's centre only places the inversion point; k = 1/max(|p-c|^2,
  // 1e-6) is floored whatever the centre is. (torusInvert R is NOT one: it
  // scales the z lane by up to td*tRad, so chained ops blow up pos - bounded.)
  const ADDITIVE_ON_MUL_OP = new Set([
    "radialInvert.CenterX",
    "radialInvert.CenterY",
    "radialInvert.CenterZ",
  ]);
  for (const o of OPERATORS) {
    if (o.wRule === "unchanged") continue;
    for (const p of o.params) {
      const id = `${o.key}.${p.name}`;
      if (ADDITIVE_ON_MUL_OP.has(id)) assert.equal(p.clampClass, "offset", id);
      else assert.equal(p.clampClass, "bounded", `${id} drives a multiplier`);
    }
  }
});

test("#697 position-multiplier params on wRule 'unchanged' ops are bounded (pinned)", () => {
  // The registry walk above skips every wRule 'unchanged' op, but several of
  // them still multiply or exponentiate `pos` (they are deApprox ops: the DE
  // bookkeeping is approximate, the orbit growth is real). This list is
  // HAND-MAINTAINED: each entry was confirmed against the op's WGSL body in
  // core/operators.js. A new 'unchanged' op that scales pos needs a row here.
  // Deliberately NOT listed (read, and not position multipliers):
  //   fromCoord  System selector; the cs==4 exp() exponent is pos.x capped at
  //              60 in-shader (no param drives it); Gamma only feeds an angle
  //              (la = cy + cG*cx -> cos/sin, magnitude is exp(min(cx,60))
  //              whatever Gamma is), R is additive (|cR-cx|, +cR). This is the
  //              difference from toCoord.Gamma, which IS listed: there it
  //              multiplies ln r and the product lands in a position lane.
  //   smoothBoxFold.Fold  an additive target (a' blends |a| toward 2*Fold; can
  //              reach ~2*Fold in one step, which is why the offset bound is a
  //              heuristic, see the KNOWN tests); it does not scale pos by a
  //              compounding factor.
  //   mirrorShells        r' <= r everywhere (1-Lipschitz, self-bounding), so
  //                       Spacing / Offset can only contract pos.
  const POSITION_MULTIPLIERS = {
    // t = a * Mul; o = Base * log2(t + sqrt(t*t + 1))
    "asinhWarp.Mul": "t = a * op.p1 scales the input axis",
    "asinhWarp.Base": "o = op.p2 * log2(...) scales the output axis",
    // o = Base * log2(|a * Mul| + 0.01)
    "logWarp.Mul": "log2(abs(a * op.p1) + 0.01) scales the input axis",
    "logWarp.Base": "o = op.p2 * log2(...) scales the output axis",
    // t = a * Mul; o = t * (FixSq - t) (signed parabola)
    "neoSqrWarp.Mul": "t = a * op.p2, then t*(FixSq - t) squares it",
    "neoSqrWarp.FixSq": "o = t * (op.p1 - t) multiplies t by FixSq",
    // s = |a|^Sharpness * Fix; a' = (|a| + (2F - |a|) * s) / (s + 1)
    "smoothBoxFold.Sharpness": "pow(abs(pos), op.p1) exponentiates pos",
    "smoothBoxFold.Fix": "pow(abs(pos), sSh) * op.p2 multiplies it",
    // cs == 4: pos.y = atan2(y, x) - Gamma * lr, lr = log(max(r, 1e-12))
    "toCoord.Gamma":
      "cs==4: atan2(cy,cx) - (cG * lr) multiplies ln r into pos.y",
    // r^N by de Moivre; murl/murl2 gain (1 + c') * zeta, |1 + C|^(2/N) * zeta
    "complexMap.Order": "pow(cmr, cmN) raises the XY radius to Order",
    "complexMap.C":
      "cmA = 1 + cmc / pow(|1 + C|, 2/N) multiplies pos (Variant 1/2)",
  };
  for (const [id, why] of Object.entries(POSITION_MULTIPLIERS)) {
    const [key, name] = id.split(".");
    const op = byKey(key);
    assert.ok(op, `${id}: operator ${key} exists`);
    assert.equal(
      op.wRule,
      "unchanged",
      `${id}: expected a wRule 'unchanged' op`,
    );
    const p = op.params.find((q) => q.name === name);
    assert.ok(p, `${id}: param exists`);
    assert.equal(p.clampClass, "bounded", `${id} (${why}) must be 'bounded'`);
  }
});

test("#697 the reporter's engine-0.4.0 share code loads unchanged", () => {
  // Decoded from the attachment on #697: translate (0,-9,-15.63), cylinderFold
  // FixedRadius 3.85, absOffsetFold OffsetZ -10 — #538 loaded them as
  // (0,-6,-6), 3 and -2, a different fractal.
  const code =
    "AQE0CwzOfoYD9mTIBvwCUKAfBwgBqF8HAwCHDrUYDwHYBBsCbIIGAgHsAhMDAADPDwcDAADoBwIBCAQyAAH60WaATRQNCgiABPgEpA5kwAy8BdAP____AKwC-AoAAP_______wCQAwCEAvQDAQEDTAkAAgADRAAyDAACAQFEADIMAAICAkQAMgwAAwAARAAyDAADAANEADIMAAMBAcgBADIMAAMCAoUBADIMAAMCA0QAMgwAAwIEhQEAMgwJIQG_xw_v13lxSkAhWf7EzQQ3P-JzUvdq6xVAUCW8dEuluA";
  const raw = decodeFormula(unpackContainer(code).sections.get(TAG.FORMULA));
  assert.deepEqual(
    raw.ops.map((o) => [o.key, o.values]),
    [
      ["rotateXZ", [61]],
      ["translate", [0, -9, -15.63]],
      ["surfFold", [3]],
      ["cylinderFold", [0.54, 3.85]],
      ["scale", [1.82]],
      ["absOffsetFold", [0, 0, -10]],
      ["translate", [0, 0, 5]],
    ],
  );
  const f = sanitizeFormula(raw);
  assert.deepEqual(
    f.ops.map((o) => o.values),
    raw.ops.map((o) => o.values),
    "no value moved",
  );
});

test("#697 offset params clamp to the wide bound (±100, never tighter than the registry)", () => {
  const [t, b, a] = sanitizedOps([
    ["translate", [1e12, -1e12, -9]],
    ["boxFold", [1e-9]], // min > 0 → lower edge 1e-4
    ["modFold", [-5, 1e9, 3]], // min = 0 → lower edge 0
  ]);
  assert.deepEqual(t.values, [100, -100, -9]);
  assert.deepEqual(b.values, [1e-4]);
  assert.deepEqual(a.values, [0, 100, 3]);
  // never tighter than the slider range: the angle sliders keep ±180, and an
  // in-slider value between the registry edge and 100 is untouched
  const [r, bx] = sanitizedOps([
    ["rotateXY", [179.5]],
    ["boxFold", [1e9]], // registry max 3 < 100 → upper edge 100
  ]);
  assert.deepEqual(r.values, [179.5]);
  assert.deepEqual(bx.values, [100]);
  const [r2] = sanitizedOps([["rotateXY", [-1e9]]]);
  assert.deepEqual(
    r2.values,
    [-180],
    "min(min,-100) keeps the full angle range",
  );
  // non-finite offsets are rejected to the registry default, not passed on
  const [n] = sanitizedOps([["translate", [NaN, Infinity, "x"]]]);
  assert.deepEqual(
    n.values,
    byKey("translate").params.map((p) => p.default),
  );
});

test("#697 bounded params keep the registry range (scale, power, selectors)", () => {
  const [s, pw, pw2, ax] = sanitizedOps([
    ["scale", [1e4]],
    ["mandelbulbPower", [-1e9]],
    ["mandelbulbPower", [1e9]],
    ["spiralVortex", [1e9, 99]],
  ]);
  assert.equal(s.values[0], byKey("scale").params[0].max);
  assert.equal(pw.values[0], byKey("mandelbulbPower").params[0].min);
  assert.equal(pw2.values[0], byKey("mandelbulbPower").params[0].max);
  assert.deepEqual(ax.values, [2, 2]);
  const [bad] = sanitizedOps([["scale", [NaN]]]);
  assert.equal(bad.values[0], byKey("scale").params[0].default);
});

test("#697 fold radii: MinRadius >= 0.05, FixedRadius capped, real saves kept", () => {
  const cap = { sphereFold: 8, cylinderFold: 8, varyScale: 3.5 };
  for (const [key, max] of Object.entries(cap)) {
    const n = byKey(key).params.length;
    const vals = (a, b) => [a, b, ...Array(n - 2).fill(1)];
    const [lo, hi, ok] = sanitizedOps([
      [key, vals(1e-4, 1e4)],
      [key, vals(-5, 1e9)],
      [key, vals(0.54, 3.4)], // past the slider max (3), inside every cap
    ]);
    assert.equal(lo.values[0], 0.05, `${key} MinRadius floor`);
    assert.equal(lo.values[1], max, `${key} FixedRadius cap`);
    assert.ok(hi.values[0] >= 0.05 && hi.values[1] <= max, key);
    assert.deepEqual(ok.values.slice(0, 2), [0.54, 3.4], `${key} real save`);
  }
  // the reporter's cylinderFold FixedRadius 3.85
  const [rep] = sanitizedOps([["cylinderFold", [0.54, 3.85]]]);
  assert.deepEqual(rep.values, [0.54, 3.85]);
});

// f32-sensitive guard (#697 review). The CPU DE below is f64 and would stay
// finite even if every hardMax were widened to 1e4, so it cannot pin the
// multiplier caps. Two layers: the exact-cap table in the fold-radii test above
// is what catches a SMALL widening (8 -> 9); the overflow-iteration check here
// only catches a large one - the floor of iteration 9 has ~2.5x headroom
// (25 600 -> 65 536 is where f32 w reaches it. 8). The derivative `w` is a f32 on the GPU and compounds by the
// op's per-iteration factor; once it overflows, the DE goes to 0 (r / inf) -
// the failure the caps keep as late as the plan promises. So: take the worst
// factor each multiplier op can reach AFTER the real clamp, emulate w in f32
// (Math.fround) and require the overflow iteration to be no earlier than a
// pinned floor. Widening a hardMax (or moving Scale/Power to 'offset') drops
// the overflow iteration to ~4-10 and fails this.
//   dev (pre-#697, strict registry): sphere/cylinder k 3600 -> overflow at it. 11;
//   varyScale k*vsL 18000 -> it. 10. After: k 25600 -> it. 9 (the plan's
//   accepted "two iterations sooner"); varyScale hardMax 3.5 -> 24500 -> it. 9.
//   (hardMax 8 would give 128000 -> it. 8, worse than the folds; lowered.)
const f32OverflowIter = (factor, cap = 200) => {
  let w = 1;
  for (let i = 1; i <= cap; i++) {
    w = Math.fround(w * Math.fround(factor));
    if (!Number.isFinite(w)) return i;
  }
  return Infinity;
};
const W_FACTOR = {
  sphereFold: (v) => (v[1] / v[0]) ** 2,
  cylinderFold: (v) => (v[1] / v[0]) ** 2,
  // k = fixedR2 / max(minR2, rp), times vsL = max(1, |1 - 2*RPower|)
  varyScale: (v) => (v[1] / v[0]) ** 2 * Math.max(1, Math.abs(1 - 2 * v[2])),
  scale: (v) => Math.abs(v[0]),
};
const OVERFLOW_FLOOR = {
  sphereFold: 9,
  cylinderFold: 9,
  varyScale: 9,
  scale: MAX_ITERS,
};

test("#697 multiplier caps: the worst reachable w factor overflows f32 no sooner than the pinned iteration", () => {
  for (const [key, factor] of Object.entries(W_FACTOR)) {
    const n = byKey(key).params.length;
    // every corner of {-1e12, +1e12}^n, through the real import clamp
    let worst = 0;
    for (let m = 0; m < 1 << n; m++) {
      const values = Array.from({ length: n }, (_, i) =>
        (m >> i) & 1 ? 1e12 : -1e12,
      );
      const [o] = sanitizedOps([[key, values]]);
      worst = Math.max(worst, factor(o.values));
    }
    const it = f32OverflowIter(worst);
    assert.ok(
      it >= OVERFLOW_FLOOR[key],
      `${key}: worst w factor ${worst} overflows f32 at iteration ${it} (< ${OVERFLOW_FLOOR[key]})`,
    );
  }
  // pin the exact worst factors so a quiet widening is visible in review
  assert.equal(f32OverflowIter(25600), 9);
  assert.equal(f32OverflowIter(24500), 9);
  assert.equal(
    f32OverflowIter(128000),
    8,
    "the uncapped varyScale case this guards",
  );
  assert.equal(f32OverflowIter(3600), 11, "dev's fold bound for comparison");
});

// Owner decision 2026-10-26: the 'offset' wide bound is ±100, not ±1e4. The
// bailout runs once per iteration AFTER all ops, so a translate followed by
// mandelbulbPower in the same iteration feeds pow(r, power) with r up to the
// offset's reach. f32 pow(r,16) overflows past r = 256 (2^128): 1e4 gives
// inf -> NaN DE. This models ONE translate then a bulb and nothing more: ±100 is
// a magnitude heuristic, not an overflow guarantee (see the KNOWN tests below
// and docs/spec/FORMULA_JSON.md §3.3).
// Emulates one translate + mandelbulbPower step in f32 (mandelbulbPower's WGSL).
const f32BulbStep = (pos, bp) => {
  const f = Math.fround;
  const [x, y, z] = pos.map(f);
  const br = f(Math.sqrt(f(f(x * x) + f(f(y * y) + f(z * z)))));
  const bth = f(f(Math.acos(Math.max(-1, Math.min(1, f(z / br))))) * bp);
  const bph = f(f(Math.atan2(y, x)) * bp);
  const brn = f(Math.pow(br, bp));
  const w = f(f(f(f(bp * brn) / br) * 1) + 1);
  const bst = f(Math.sin(bth));
  return {
    brn,
    w,
    pos: [
      f(brn * f(bst * f(Math.cos(bph)))),
      f(brn * f(bst * f(Math.sin(bph)))),
      f(brn * f(Math.cos(bth))),
    ],
  };
};

test("#697 a single translate at the bound followed by the max-power bulb stays finite in f32 (single-step model only)", () => {
  const [tr] = sanitizedOps([["translate", [1e12, 1e12, 1e12]]]);
  const [bulb] = sanitizedOps([["mandelbulbPower", [1e9]]]);
  assert.equal(
    bulb.values[0],
    16,
    "the bulb power is capped at its registry max",
  );
  // a unit-ish point pushed to the offset's worst corner, then the bulb
  const pos = [1, 1, 1].map((c, i) => c + tr.values[i]);
  const step = f32BulbStep(pos, bulb.values[0]);
  assert.ok(Number.isFinite(step.brn), `pow(r,16) = ${step.brn}`);
  assert.ok(Number.isFinite(step.w), `w = ${step.w}`);
  assert.ok(step.pos.every(Number.isFinite), `pos = ${step.pos}`);
  // the reporter's own offsets (largest 15.63) are nowhere near the edge
  const rep = f32BulbStep([1 + 0, 1 - 9, 1 - 15.63], 16);
  assert.ok(Number.isFinite(rep.brn) && rep.pos.every(Number.isFinite));
  // and the failure this pins: the old +-1e4 bound overflows the same step
  const old = f32BulbStep(
    [1, 1, 1].map((c) => c + 1e4),
    16,
  );
  assert.ok(!Number.isFinite(old.brn), "at 1e4 pow(r,16) is not finite in f32");
});

test("#697 KNOWN: the offset bound is a heuristic - a chain of translates then bulb16 overflows f32", () => {
  // The single-step test above must NOT be read as "inside +-100 nothing
  // overflows". Two max-offset translates then a power-16 bulb is accepted
  // unchanged (every value is inside its import bound) and still overflows f32
  // in iteration 1 - the same hazard in-range chains already have on dev (four
  // scale(4) then bulb16). The GPU tiers then get a NaN distance (the ray runs
  // its full step budget and paints background); the f64 CPU tier does not
  // overflow. See the "magnitude limit, not an overflow guarantee" sentence in
  // docs/spec/FORMULA_JSON.md §3.3. If a whole-formula guard is ever added,
  // this test is the one to change.
  const chain = [
    ["translate", [100, 100, 100]],
    ["translate", [100, 100, 100]],
    ["mandelbulbPower", [16]],
  ];
  const ops = sanitizedOps(chain);
  assert.deepEqual(
    ops.map((o) => o.values),
    chain.map(([, v]) => v),
    "the chain is accepted unchanged",
  );
  const pos = [1, 1, 1].map((c, i) => c + ops[0].values[i] + ops[1].values[i]);
  const step = f32BulbStep(pos, ops[2].values[0]);
  assert.ok(Math.hypot(...pos) > 256, `r = ${Math.hypot(...pos)} is past 2^8`);
  assert.ok(
    !Number.isFinite(step.brn),
    `pow(r,16) = ${step.brn}: the chain overflows f32 despite the bound`,
  );
});

test("#697 KNOWN: the offset bound is a heuristic - absOffsetFold(-100) then bulb16 overflows f32 in ONE step", () => {
  // absOffsetFold is pos = |pos + off| - off: with off = -100 a unit-ish point
  // lands near 199 per axis (~2x the offset) in a single op, so r ~ 345 > 256
  // and the same-iteration power-16 bulb overflows f32. Every value is inside
  // its import bound and is accepted unchanged; this documents that +-100 is a
  // magnitude heuristic, not an overflow guarantee (see the "magnitude limit,
  // not an overflow guarantee" sentence in docs/spec/FORMULA_JSON.md §3.3).
  const chain = [
    ["absOffsetFold", [-100, -100, -100]],
    ["mandelbulbPower", [16]],
  ];
  const ops = sanitizedOps(chain);
  assert.deepEqual(
    ops.map((o) => o.values),
    chain.map(([, v]) => v),
    "the chain is accepted unchanged",
  );
  const f = Math.fround;
  const off = ops[0].values;
  const pos = [1, 1, 1].map((c, i) => f(f(Math.abs(f(c + off[i]))) - off[i]));
  assert.ok(Math.hypot(...pos) > 256, `r = ${Math.hypot(...pos)} is past 2^8`);
  const step = f32BulbStep(pos, ops[1].values[0]);
  assert.ok(
    !Number.isFinite(step.brn),
    `pow(r,16) = ${step.brn}: one absOffsetFold step overflows f32 despite the bound`,
  );
});

test("#697 a param with no clampClass falls back to the strict registry range", () => {
  const bare = { name: "X", default: 1, min: -4, max: 4 };
  assert.equal(clampParam(1e4, bare), 4);
  assert.equal(clampParam(-1e4, bare), -4);
  assert.equal(clampParam(NaN, bare), 1);
  // hard bounds apply to a bounded (or unclassed) param, never to 'offset'
  const hard = { ...bare, hardMin: -8, hardMax: 8 };
  assert.equal(clampParam(100, hard), 8);
  assert.equal(clampParam(50, { ...bare, clampClass: "offset" }), 50);
  assert.equal(clampParam(1e9, { ...bare, clampClass: "offset" }), 100);
  assert.equal(clampParam(-1e9, { ...bare, clampClass: "offset" }), -100);
  // no finite min/max: the old finite-only coercion
  assert.equal(clampParam(1e9, { name: "Y", default: 2 }), 1e9);
  assert.equal(clampParam("junk", { name: "Y", default: 2 }), 2);
});

test("#697 the clamped extreme formulas still give a finite CPU distance estimate", () => {
  // Complements the f32 overflow guard above (this CPU DE is f64, so it
  // proves finiteness, not the multiplier caps). The reviewer's requirement: not just "the values got clamped" - march the
  // clamped formula's DE (cpu.js, the shader's mirror) and require finite
  // numbers. Worst legal fold (MinRadius 0.05, FixedRadius 8 -> k 25600),
  // scale / power at the registry edge, offsets at the wide bound.
  const extremes = {
    scale: [
      ["boxFold", [1]],
      ["scale", [1e4]],
    ],
    bulb: [["mandelbulbPower", [-1e9]]],
    cylinderFold: [
      ["cylinderFold", [1e-4, 1e4]],
      ["scale", [2]],
    ],
    sphereFold: [
      ["sphereFold", [1e-4, 1e4]],
      ["scale", [-4]],
    ],
    varyScale: [
      ["varyScale", [1e-4, 1e4, 1e9]], // RPower -> 3: vsL = 5, the worst w factor
      ["scale", [2]],
    ],
    varyScaleLow: [
      ["varyScale", [1e-4, 1e4, 1e-9]], // RPower -> 0.2
      ["scale", [2]],
    ],
    offsets: [
      ["translate", [1e12, -1e12, 1e12]],
      ["absOffsetFold", [-1e9, 1e9, -1e9]],
      ["boxFold", [1e9]],
      ["scale", [2]],
    ],
  };
  let seed = 697;
  const rnd = () =>
    ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32) * 2 - 1;
  const pts = [
    [0, 0, 0],
    [0.3, 0.2, 0.1],
    [1, 1, 1],
    [3, -2, 4],
  ];
  for (let i = 0; i < 60; i++) pts.push([rnd() * 6, rnd() * 6, rnd() * 6]);
  for (const [name, ops] of Object.entries(extremes))
    for (const addC of [false, true]) {
      const f = sanitizeFormula(
        flat({
          addC,
          iters: 12,
          ops: ops.map(([key, values]) => ({ key, values })),
        }),
      );
      const de = makeDE(f);
      for (const [x, y, z] of pts) {
        const d = de(x, y, z);
        assert.ok(
          Number.isFinite(d),
          `${name} addC=${addC} DE(${x},${y},${z}) = ${d}`,
        );
      }
    }
});

// ── #935 review round 3: bidi formatting chars are DROPPED, not space-replaced ─
// Round 2 neutralized bidi formatting characters (LRM/RLM, the embedding/
// override and isolate sets) by turning them into a space, same as a control
// char. But LRM/RLM legitimately appear inside ordinary mixed-direction
// (Hebrew/Arabic) names — space-replacing one puts a visible gap into an
// otherwise-valid name, and a library entry's name then differs from itself on
// every reload (Save can no longer match the existing entry, "Updated" always
// misses). cleanText now deletes the bidi set outright while still
// space-replacing the true control-char set (C0/DEL/line separators).
test("#935 cleanText deletes bidi formatting chars rather than space-replacing them", () => {
  // LRM (U+200E) sitting inside an ordinary name, the way it would in
  // legitimate mixed-direction text — deleting it must not insert a gap.
  assert.equal(cleanText("abc\u200Edef", MAX_NAME, "fallback"), "abcdef");
  assert.equal(cleanText("abc\u200Fdef", MAX_NAME, "fallback"), "abcdef");
  // The full embedding/override/isolate sets also disappear with no residue.
  const bidi = "\u202A\u202B\u202C\u202D\u202E\u2066\u2067\u2068\u2069";
  assert.equal(cleanText(`x${bidi}y`, MAX_NAME, "fallback"), "xy");
});

test("#935 cleanText still space-replaces true control chars (unchanged behavior)", () => {
  assert.equal(
    cleanText("Evil\u0000Name\nSecond\u007Fline", MAX_NAME, "fallback"),
    "Evil Name Second line",
  );
});
