// #924 — WebGL2 formula morph + coloring-mode crossfade parity with the
// WebGPU tier (renderer.js writeMorph / colorBlend). Before this the GL tier
// had neither: capturesettle's morph path is keyed on `renderer.writeMorph`
// (absent → the flat path with A), and applyUniforms dropped `colorBlend` on
// the floor — so a Wander melt / timeline crossfade HELD the old frame and
// SNAPPED at the end instead of interpolating.
//
// What this pins, with no GL anywhere (the recording mock, #729):
//   1. OFF-STATE BYTE-IDENTITY — the default build of every shipped preset
//      declares neither splice (the goldens in standalone.test.mjs pin the
//      exact text; this is the tripwire that names the uniform).
//   2. DECL LINT on the new variants (the gldecl.test.mjs rule): every
//      u-identifier the morph / crossfade text references is declared.
//   3. MATH PARITY with the WGSL twin — the blend expressions pinned token
//      for token (the equirect/tinyplanet pattern).
//   4. RENDERER BEHAVIOUR through the real createRendererGL: the morph words
//      land, the midpoint dominant-slot swap is a uniform flip (NO relink),
//      the crossfade is an upward-only look relink whose t=0 upload is the
//      legacy shade, and settleFrame takes the morph path on this tier.
// Run: node --test core/glmorph.test.mjs
import assert from "node:assert/strict";
import { test } from "node:test";
import { readFileSync } from "node:fs";
import { createRendererGL } from "./renderer_gl.js";
import { buildFragGL } from "./shader_gl.js";
import { PRESETS } from "./oplist.js";
import { activeHybridSlots } from "./hybridmodel.js";
import { makeCamera } from "./camera.js";
import { makeRecordingGL } from "./__fixtures__/glmock.mjs";
import { settleFrame, ensureCpu } from "./capturesettle.js";
import { defaultColoring } from "./coloring.js";
import { bailoutFor } from "./renderpolicy.js";
import { OPERATORS } from "./operators.js";

await ensureCpu();

const flat = PRESETS.filter((p) => !p.objects && !p.hybrid);
const hybrids = PRESETS.filter((p) => p.hybrid && !p.objects);
const byName = (n) => PRESETS.find((p) => p.name === n);

// gldecl.test.mjs's lint, verbatim in spirit: referenced-but-undeclared
// u-identifiers in one emitted text.
function undeclaredUniforms(glsl) {
  const declared = new Set();
  for (const stmt of glsl.matchAll(/\buniform\s+\w+\s+([^;]+);/g))
    for (const n of stmt[1].matchAll(/\bu[A-Z]\w*/g)) declared.add(n[0]);
  for (const m of glsl.matchAll(/^\s*(?:float|int|vec[234])\s+(u[A-Z]\w*)\[/gm))
    declared.add(m[1]);
  const bad = new Set();
  for (const ref of glsl.matchAll(/\b(u[A-Z]\w*)\b/g))
    if (!declared.has(ref[1])) bad.add(ref[1]);
  return [...bad];
}

// The same lint for the file-scope `g_*` scratch globals (g_wq, g_seam): an
// op body writes them by the g_wq convention, and the emitter must DECLARE
// the one it writes. Review round 1 (#924) caught exactly this hole: a
// seam-free A melting toward a seam formula emitted iterStepB writing g_seam
// with no declaration — "'g_seam' : undeclared identifier" — and the u-lint
// above could not see it.
function undeclaredGlobals(glsl) {
  const declared = new Set();
  for (const m of glsl.matchAll(/^(?:float|int|vec[234])\s+(g_\w+);/gm))
    declared.add(m[1]);
  const bad = new Set();
  for (const ref of glsl.matchAll(/\b(g_\w+)\b/g))
    if (!declared.has(ref[1])) bad.add(ref[1]);
  return [...bad];
}
const undeclared = (glsl) => [
  ...undeclaredUniforms(glsl),
  ...undeclaredGlobals(glsl),
];

// A guarded build: the only legal throw is the shared-uP[] budget overrun
// (the hybrid guard, #718); anything else is a bug and re-throws.
function buildMorphOrSkip(A, B, variant, label) {
  try {
    return buildFragGL(A.ops, undefined, undefined, {
      morph: { ops: B.ops },
      ...variant,
    });
  } catch (e) {
    assert.match(
      String(e.message),
      /over the WebGL2 uniform budget/,
      `${label}: ${e.message}`,
    );
    return null;
  }
}

const ALL_LOOK = {
  envx: true,
  neon: true,
  aurora: true,
  grade: true,
  thinFilm: true,
  clip: true,
  clipJag: true,
  planet: true,
};

// ── 1. off-state: no splice leaks into the default text ─────────────────────
test("#924 off-state: no preset's default GL text declares uColorX / uMorphT", () => {
  for (const p of PRESETS) {
    if (p.objects) continue; // scene builder has no such option
    const src = p.hybrid
      ? (() => {
          const { slots } = activeHybridSlots(p);
          return buildFragGL(
            slots[0].ops,
            slots.slice(1).map((s) => ({ ops: s.ops })),
          );
        })()
      : buildFragGL(p.ops);
    assert.doesNotMatch(src, /uColorX|uMorphT|iterStepB|albedoForModeXGL/, p.name);
  }
});

// ── 2. decl lint on the new variants ────────────────────────────────────────
// EVERY ordered flat pair (76 × 75 — a Wander step or timeline segment can
// pair any two), both u-identifiers and g_ globals, on the plain morph +
// crossfade shape. Cheap: ~0.5 s for the sweep. Review round 1 found the
// neighbours-only, one-direction predecessor of this test blind to the
// seam-B hole below.
test("#924 decl lint: morph + crossfade declares everything it references, every ordered flat pair", () => {
  let n = 0;
  for (const A of flat)
    for (const B of flat) {
      if (A === B) continue;
      const src = buildMorphOrSkip(A, B, { colorBlend: true }, `${A.name}→${B.name}`);
      if (!src) continue;
      n++;
      assert.deepEqual(undeclared(src), [], `${A.name}→${B.name}`);
    }
  assert.ok(n > 5000, `swept ${n} pairs`);
});

// The full look stack on top (every codegen bit at once) — consecutive pairs
// in BOTH directions, since the look bits don't interact with which side
// carries which op.
test("#924 decl lint: morph + crossfade + every look bit, consecutive flat pairs both ways", () => {
  for (let i = 0; i < flat.length; i++) {
    const A = flat[i];
    const B = flat[(i + 1) % flat.length];
    for (const [X, Y] of [
      [A, B],
      [B, A],
    ]) {
      const src = buildMorphOrSkip(X, Y, { colorBlend: true, ...ALL_LOOK }, `${X.name}→${Y.name}`);
      if (!src) continue;
      assert.deepEqual(undeclared(src), [], `${X.name}→${Y.name}`);
      assert.match(src, /void iterStepB\(/, "B's ops codegen into iterStepB");
      assert.match(src, /uniform vec3 uColorX;/, "morph programs carry the crossfade splice");
    }
  }
});

// The review-round-1 blocker, pinned by name: a seam-FREE A melting toward a
// seam formula (kaleido/zFold/modFold/polyAngleFold/brickFold/hingeFold —
// 16 of the 76 flat presets) emitted iterStepB writing g_seam with no
// declaration, no per-mapDE reset and no march clamp ("'g_seam' :
// undeclared identifier" → the failed-build latch held the old frame for
// the whole melt: the #924 hold-then-snap for those pairs). The reverse
// direction compiled all along (A's ops armed the channel), which is why
// the neighbours-only lint missed it. Now: a seam op on EITHER side arms the
// channel for the whole program — declaration, reset and the band-gated
// clamp — exactly as the WGSL twin resets seamOut in mapDE before it
// dispatches to mapDE_morph.
const seamKeys = new Set(OPERATORS.filter((o) => o.seam).map((o) => o.key));
const usesSeam = (p) => p.ops.some((o) => seamKeys.has(o.key));
const seamPresets = flat.filter(usesSeam);
const plainPresets = flat.filter((p) => !usesSeam(p));
test("#924 seam channel arms for a seam op on EITHER side of the morph pair", () => {
  assert.ok(seamPresets.length >= 10, `seam presets: ${seamPresets.length}`);
  assert.ok(plainPresets.length >= 10, `plain presets: ${plainPresets.length}`);
  const DECL = /^float g_seam;/m;
  const RESET = /float mapDE\(vec3 p_rel\) \{\n  g_seam = 1e30;/;
  const CLAMP = /\(g_seam >= 0\.25 \* d\) \? min\(d, g_seam\) : d;/;
  const armed = (src, label) => {
    assert.match(src, DECL, `${label}: g_seam declared`);
    assert.match(src, RESET, `${label}: g_seam reset per mapDE (before the blend)`);
    assert.match(src, CLAMP, `${label}: the march clamps by the seam bound`);
    assert.deepEqual(undeclared(src), [], label);
  };
  // The named reproducer from the review, then every seam preset as B
  // against every plain preset as A (and the reverse, which always worked).
  const tour = byName("Tourbillon");
  const cookies = byName("Cookies");
  assert.ok(!usesSeam(tour) && usesSeam(cookies), "the reproducer's shape holds");
  armed(buildMorphOrSkip(tour, cookies, { colorBlend: true }, "Tourbillon→Cookies"), "Tourbillon→Cookies");
  let n = 0;
  for (const A of plainPresets)
    for (const B of seamPresets) {
      const ab = buildMorphOrSkip(A, B, {}, `${A.name}→${B.name}`);
      if (ab) armed(ab, `${A.name}→${B.name}`), n++;
      const ba = buildMorphOrSkip(B, A, {}, `${B.name}→${A.name}`);
      if (ba) armed(ba, `${B.name}→${A.name}`), n++;
    }
  assert.ok(n > 1000, `armed ${n} mixed pairs`);
  // …and a seam-free pair emits not one seam token (the #633 off-state).
  const plainA = plainPresets[0];
  const plainB = plainPresets[1];
  const src = buildMorphOrSkip(plainA, plainB, {}, "plain pair");
  assert.ok(src);
  assert.doesNotMatch(src, /g_seam/, `${plainA.name}→${plainB.name}: seam-free`);
});

test("#924 decl lint: the crossfade variant on every flat + hybrid preset", () => {
  for (const p of [...flat, ...hybrids]) {
    const variant = { colorBlend: true, ...ALL_LOOK };
    const src = p.hybrid
      ? (() => {
          const { slots } = activeHybridSlots(p);
          return buildFragGL(
            slots[0].ops,
            slots.slice(1).map((s) => ({ ops: s.ops })),
            undefined,
            variant,
          );
        })()
      : buildFragGL(p.ops, undefined, undefined, variant);
    assert.deepEqual(undeclaredUniforms(src), [], p.name);
    assert.match(src, /albedoForModeXGL\(int\(uColorX\.y \+ 0\.5\), uColorX\.z > 0\.5, p, nrm\.z, t\)/, p.name);
  }
});

test("#924 buildFragGL guards: morph×hybrid and bake×(morph|colorBlend) throw", () => {
  const A = [{ key: "boxFold", values: [1] }];
  const B = [{ key: "scale", values: [2] }];
  assert.throws(
    () => buildFragGL(A, [{ ops: B }], undefined, { morph: { ops: B } }),
    /morph and hybrid are exclusive/,
  );
  const emit = { valueFor: () => null };
  assert.throws(() => buildFragGL(A, undefined, emit, { morph: { ops: B } }), /not bakeable/);
  assert.throws(() => buildFragGL(A, undefined, emit, { colorBlend: true }), /not bakeable/);
});

// ── 3. math parity with the WGSL twin ───────────────────────────────────────
test("#924 math parity: the GLSL blend expressions mirror shader.js mapDE_morph / colorX", () => {
  const wgsl = readFileSync(new URL("./shader.js", import.meta.url), "utf8");
  const A = byName("Mandelbulb");
  const B = byName("Mandelbox");
  const src = buildFragGL(A.ops, undefined, undefined, {
    morph: { ops: B.ops },
    colorBlend: true,
  });
  // DE: d = mix(dA, dB, clamp(t)) − swell — both tiers.
  assert.match(wgsl, /return mix\(dA, dB, clamp\(G\.morphT\.x, 0\.0, 1\.0\)\) - G\.morphX\.x;/);
  assert.match(src, /float morphT\(\) \{ return clamp\(uMorphT, 0\.0, 1\.0\); \}/);
  assert.match(src, /return mix\(morphDE\(p0, false\), morphDE\(p0, true\), morphT\(\)\) - uMorphSwell;/);
  // B's addC gate folds its Julia flag (WGSL: addB = bAddC || juliaB) — on
  // this tier the fold happens at upload (renderer_gl applyUniforms), and the
  // shader reads the LOGICAL side's gate.
  assert.match(wgsl, /let addB = \(\(G\.morphB\.z & 1u\) != 0u\) \|\| juliaB;/);
  assert.match(src, /if \(\(b \? uAddGateB : uAddGate\) == 1\) pos \+= c;/);
  // Orbit metrics: trap / silk / pin / escape blend by t; iridescence is 0;
  // address and painter run A only — arm by arm with the WGSL twin.
  for (const fn of ["morphTrap", "morphSilk", "morphPin", "morphEsc"])
    assert.match(src, new RegExp(`mix\\(${fn}\\(p0, false\\), ${fn}\\(p0, true\\), morphT\\(\\)\\)`), fn);
  assert.match(wgsl, /fn orbitIrid[^]*?if \(G\.morphB\.w != 0u\) \{ return 0\.0; \}/);
  assert.match(src, /float orbitIrid\(vec3 p_rel\) \{ return 0\.0; \}/);
  assert.match(src, /float orbitAddressGL\(vec3 p_rel\) \{\n  vec3 p0 = p_rel \+ uOffset; bool b = false;/);
  // Crossfade: albedo = mix(albedo, albedoForMode(modeB, palOnB), clamp(t)) —
  // gated on t > 0, pre-s2l, both tiers.
  assert.match(wgsl, /if \(G\.colorX\.x > 0\.0\) \{\n\s*albedo = mix\(albedo, albedoForModeX\(G\.colorX\.y, G\.colorX\.z, p, nrm\.z, t\), clamp\(G\.colorX\.x, 0\.0, 1\.0\)\);/);
  const i = src.indexOf("if (uColorX.x > 0.0) albedo = mix(albedo, albedoForModeXGL(");
  assert.ok(i > 0, "GL crossfade mix present");
  assert.ok(src.indexOf("albedo = s2l(albedo);", i) > i, "the mix is pre-s2l (the WGSL twin mixes display-sRGB albedo)");
  // Painter endpoint (#719): a direct-color mode, its own arm in both.
  assert.match(wgsl, /fn albedoForModeX[^]*?if \(mode > 5\.5 && mode < 6\.5\) \{ return orbitPainter\(p\); \}/);
  assert.match(src, /vec3 albedoForModeXGL[^]*?if \(mode == 6\) return orbitPainterGL\(p\);/);
});

// ── 4. renderer behaviour through the real GL renderer (recording mock) ─────
const OPS_A = [{ key: "boxFold", values: [1] }];
const OPS_B = [{ key: "scale", values: [1.8] }];
const OPS_C = [{ key: "sphereFold", values: [0.5, 1] }];
const payload = (over = {}) => ({
  res: [64, 64],
  cam: makeCamera({ yawDeg: 35, pitchDeg: 22, fovDeg: 42, dist: 4 }),
  iters: 12,
  opCount: 1,
  addC: false,
  maxSteps: 128,
  bailout: 64,
  eps: 6e-4,
  deScale: 0.85,
  colA: [0.86, 0.46, 0.18],
  colB: [0.18, 0.62, 0.74],
  bg: [0.07, 0.09, 0.15],
  colorMode: 1,
  stripeFreq: 5,
  deOption: 2,
  julia: false,
  juliaC: [0, 0, 0],
  palette: { on: false },
  light: {},
  objectCount: 0,
  tNear: 0.02,
  tFar: 80,
  sigLo: 0,
  sigSpan: 1,
  colorBlend: null,
  ...over,
});
const MORPH = {
  bOpCount: 1,
  bIters: 9,
  bAddC: false,
  bJulia: true, // folds into the gate (WGSL addB = bAddC || juliaB)
  bJuliaC: [0.25, -0.5, 0.75],
  bDeOption: 0,
  bailB: 1.0e6,
  t: 0.3,
  swell: 0.42,
};
const u = (m, name) => m.rec.uniforms.get(name);
const links = (m) => {
  let n = 0;
  const orig = m.gl.linkProgram;
  m.gl.linkProgram = (...a) => (n++, orig(...a));
  return () => n;
};

test("#924 writeMorph: B's words land; the midpoint slot swap is a uniform flip, not a relink", async () => {
  const m = makeRecordingGL();
  const linkCount = links(m);
  const r = await createRendererGL(m.canvas);
  assert.equal(typeof r.writeMorph, "function", "capturesettle keys the morph path on this");
  r.writeOps(OPS_A);
  r.writeGlobals(payload());
  m.beginDraw();
  r.draw();
  assert.equal(linkCount(), 1, "flat program linked");
  assert.doesNotMatch(m.rec.progSrc, /uMorphT|uColorX/);

  // Melt starts: A → B.
  r.writeMorph(OPS_A, OPS_B);
  r.writeGlobals(payload({ opCount: 1, morph: MORPH }));
  m.beginDraw();
  r.draw();
  assert.equal(linkCount(), 2, "one morph program for the pair");
  assert.match(m.rec.progSrc, /void iterStepB\(/);
  assert.match(m.rec.progSrc, /uniform vec3 uColorX;/, "morph programs force the crossfade splice");
  assert.deepEqual(u(m, "uItersB"), [9]);
  assert.deepEqual(u(m, "uAddGateB"), [1], "bJulia folds into B's addC gate");
  assert.deepEqual(u(m, "uJuliaB"), [1]);
  assert.deepEqual(u(m, "uJcB"), [0.25, -0.5, 0.75]);
  assert.deepEqual(u(m, "uDeOptionB"), [0]);
  assert.deepEqual(u(m, "uBailoutB"), [1.0e6]);
  assert.deepEqual(u(m, "uMorphT"), [Math.fround(0.3)]);
  assert.deepEqual(u(m, "uMorphSwell"), [Math.fround(0.42)]);
  assert.deepEqual(u(m, "uMorphSwap"), [0]);
  assert.deepEqual(u(m, "uColorX"), [0, 0, 0], "no crossfade this frame ⇒ t = 0 (legacy shade)");
  const bulkAB = [...m.rec.bulk];

  // Midpoint: the timeline swaps the dominant slot (formula B, `to` A, t mirrored).
  r.writeMorph(OPS_B, OPS_A);
  r.writeGlobals(payload({ morph: { ...MORPH, t: 0.45 } }));
  m.beginDraw();
  r.draw();
  assert.equal(linkCount(), 2, "the reversed pair rides the SAME program — no mid-melt relink");
  assert.deepEqual(u(m, "uMorphSwap"), [1], "logical A/B → physical slots flipped in the shader");
  assert.deepEqual(u(m, "uMorphT"), [Math.fround(0.45)], "t uploaded as given (the swap is the shader's)");
  assert.deepEqual([...m.rec.bulk], bulkAB, "params packed in PROGRAM order — byte-identical uP[]");

  // A different pair is a different program.
  r.writeMorph(OPS_A, OPS_C);
  r.writeGlobals(payload({ morph: MORPH }));
  m.beginDraw();
  r.draw();
  assert.equal(linkCount(), 3);
  assert.deepEqual(u(m, "uMorphSwap"), [0]);

  // Commit: back to a flat program — the morph words are gone from the upload.
  r.writeOps(OPS_C);
  r.writeGlobals(payload());
  m.beginDraw();
  r.draw();
  assert.equal(linkCount(), 4);
  assert.doesNotMatch(m.rec.progSrc, /iterStepB|uColorX/, "flat rebuild drops both splices");
  assert.equal(u(m, "uMorphT"), undefined);
  assert.equal(u(m, "uColorX"), undefined);
});

test("#924 colorBlend: an upward-only look relink; t=0 under the crossfade program is the legacy shade", async () => {
  const m = makeRecordingGL();
  const linkCount = links(m);
  const r = await createRendererGL(m.canvas);
  r.writeOps(OPS_A);
  r.writeGlobals(payload());
  m.beginDraw();
  r.draw();
  assert.equal(linkCount(), 1);
  assert.equal(u(m, "uColorX"), undefined, "no crossfade ⇒ no upload (the uniform is not declared)");

  // A transition hands over a crossfade one frame in.
  r.writeOps(OPS_A);
  r.writeGlobals(payload({ colorBlend: { t: 0.35, modeB: 3, palOnB: true } }));
  m.beginDraw();
  r.draw();
  assert.equal(linkCount(), 2, "crossfade variant linked (upward)");
  assert.match(m.rec.progSrc, /uniform vec3 uColorX;/);
  assert.deepEqual(u(m, "uColorX"), [Math.fround(0.35), 3, 1], "colorX.xyz = t, modeB, palOnB (renderer.js gF[92..94])");

  // Crossfade over: no relink DOWN, t = 0 renders the legacy shade.
  r.writeOps(OPS_A);
  r.writeGlobals(payload({ colorBlend: null }));
  m.beginDraw();
  r.draw();
  assert.equal(linkCount(), 2, "downgrade waits for the next structural rebuild (the ENVX rule)");
  assert.deepEqual(u(m, "uColorX"), [0, 0, 0]);

  // Next structure: the splice is dropped for free.
  r.writeOps(OPS_B);
  r.writeGlobals(payload());
  m.beginDraw();
  r.draw();
  assert.equal(linkCount(), 3);
  assert.doesNotMatch(m.rec.progSrc, /uColorX/);

  // Hybrid programs take the splice too.
  r.writeHybrid([OPS_A, OPS_B], [1, 1], [false, false]);
  r.writeGlobals(payload({ colorBlend: { t: 0.5, modeB: 2, palOnB: false }, hybrid: { opCounts: [1, 1], counts: [1, 1], addC: [false, false] } }));
  m.beginDraw();
  r.draw();
  assert.match(m.rec.progSrc, /hybStep[^]*uniform vec3 uColorX;|uniform vec3 uColorX;[^]*hybStep/);
  assert.deepEqual(u(m, "uColorX"), [0.5, 2, 0]);
});

test("#924 settleFrame on the GL tier takes the morph path (was: flat A, hold-then-snap)", async () => {
  const m = makeRecordingGL();
  const r = await createRendererGL(m.canvas);
  const A = byName("Mandelbulb");
  const B = byName("Mandelbox");
  const col = defaultColoring();
  const cam = makeCamera({ yawDeg: 0, pitchDeg: 0, fovDeg: 42, dist: 4 });
  const q = { steps: 64, eps: 1e-3 };
  // Settle A flat first (the pre-melt frame), then the melt frame.
  settleFrame(r, A, col, q, [64, 64], cam, {});
  m.beginDraw();
  r.draw();
  assert.doesNotMatch(m.rec.progSrc, /iterStepB/);
  settleFrame(r, A, col, q, [64, 64], cam, {
    morph: { f: B, t: 0.25, swell: 0.1 },
    colorBlend: { t: 0.25, modeB: 2, palOnB: false },
  });
  m.beginDraw();
  r.draw();
  assert.match(m.rec.progSrc, /void iterStepB\(/, "the morph program is live");
  assert.deepEqual(u(m, "uItersB"), [B.iters]);
  assert.deepEqual(u(m, "uBailoutB"), [Math.fround(bailoutFor(B))], "B keeps its OWN escape bound");
  assert.deepEqual(u(m, "uMorphT"), [0.25]);
  assert.deepEqual(u(m, "uMorphSwell"), [Math.fround(0.1)]);
  assert.deepEqual(u(m, "uColorX"), [0.25, 2, 0], "the crossfade rides the same frame");
  assert.deepEqual(u(m, "uIters"), [A.iters], "A stays in the legacy words");
});

test("#924 scene after a crossfade: progBlend resets (no uColorX upload against a scene program)", async () => {
  const m = makeRecordingGL();
  const r = await createRendererGL(m.canvas);
  r.writeOps(OPS_A);
  r.writeGlobals(payload({ colorBlend: { t: 0.5, modeB: 2, palOnB: false } }));
  m.beginDraw();
  r.draw();
  assert.deepEqual(u(m, "uColorX"), [0.5, 2, 0]);
  const cube = byName("Cube Cluster");
  r.writeScene(cube.objects);
  r.writeGlobals(payload({ objectCount: cube.objects.length, iters: 0, colorBlend: null }));
  m.beginDraw();
  r.draw();
  assert.doesNotMatch(m.rec.progSrc, /uColorX/);
  assert.equal(u(m, "uColorX"), undefined, "the scene rebuild reset the latch");
});
