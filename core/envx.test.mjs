// ENVX (backgrounds P5) — starfield / Milky-Way band / zenith color.
//
// The load-bearing invariant: the extension is CODEGEN-gated, not uniform-
// gated. A look with stars/band/zenith all off must emit shader text with NOT
// ONE extension token — that byte-identity is the perf doctrine's "prove it's
// free" standard (the #125 lesson: a never-executing uniform branch still cost
// Mandelbulb +31%). These tests fence the gate on every emitter (WGSL, GLSL
// flat/hybrid/scene, standalone bake), the shared derivation, sanitize, and
// the WGSL⟷GLSL star-math parity.
//
// Run: node --test core/envx.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  buildWGSL,
  ENVX_WORD,
  GLOBALS_WORDS,
  GLOBALS_WORDS_ALLOC,
} from "./shader.js";
import { buildFragGL, buildSceneFragGL } from "./shader_gl.js";
import { deriveFrameParams } from "./frameparams.js";
import { sanitizeColoring } from "./sanitize.js";
import { exportStandaloneGLSL } from "./exportStandalone.js";
import { defaultColoring } from "./coloring.js";
import { wgslMatrix } from "./__fixtures__/featurematrix.mjs";

const ENVX_TOKENS_WGSL = ["starsU", "bandU", "zenU", "starField", "hashE"];
const ENVX_TOKENS_GL = ["uStars", "uBand", "uZenC", "uZenOn", "starField", "hashE"];
const A = [{ key: "boxFold", values: [1] }];
const B = [{ key: "scale", values: [2] }];
const SCENE = [{ shapeId: 1, objType: "sphere", combine: "union" }];

// ── The gate: off emits nothing, on emits everything ─────────────────────────
test("WGSL: default build carries no ENVX token (the free-when-off fence)", () => {
  const src = buildWGSL();
  for (const tok of ENVX_TOKENS_WGSL)
    assert.ok(!src.includes(tok), `default WGSL leaked ${tok}`);
});

test("WGSL: envx build carries the full extension", () => {
  for (const opts of [
    { envx: true },
    { envx: true, ops: [1, 2] },
    { envx: true, scene: true },
    { envx: true, hybrid: true },
  ]) {
    const src = buildWGSL(opts);
    for (const tok of ENVX_TOKENS_WGSL)
      assert.ok(src.includes(tok), `envx WGSL (${JSON.stringify(opts)}) missing ${tok}`);
  }
});

test("GLSL: default builds carry no ENVX token", () => {
  for (const src of [
    buildFragGL([]),
    buildFragGL(A),
    buildFragGL(A, [{ ops: B }]),
    buildSceneFragGL(SCENE),
  ])
    for (const tok of ENVX_TOKENS_GL)
      assert.ok(!src.includes(tok), `default GLSL leaked ${tok}`);
});

test("GLSL: envx builds carry the full extension (flat/hybrid/scene)", () => {
  for (const src of [
    buildFragGL(A, undefined, undefined, { envx: true }),
    buildFragGL(A, [{ ops: B }], undefined, { envx: true }),
    buildSceneFragGL(SCENE, { envx: true }),
  ])
    for (const tok of ENVX_TOKENS_GL)
      assert.ok(src.includes(tok), `envx GLSL missing ${tok}`);
});

// ── Layout constants ─────────────────────────────────────────────────────────
test("globals layout: ENVX tail appends after the base struct", () => {
  assert.equal(GLOBALS_WORDS, 48); // the base struct + post-shader PG size — frozen
  assert.equal(ENVX_WORD, 48); // starsU=48, bandU=49, zenU=50
  // Ceiling = base 48 + 3 ENVX + 2 IMGTEX (#631) + 3 AURORA (P6, 53..55) +
  // 4 CINE GRADE rows (56..59) + 2 CLIP rows (60..61).
  assert.equal(GLOBALS_WORDS_ALLOC, 62);
});

// ── WGSL ⟷ GLSL star-math parity ────────────────────────────────────────────
// The two tiers must place every star identically. Pin the magic constants in
// BOTH bodies; a change to one emitter without the other fails here.
const STAR_MAGIC = [
  "127.1, 311.7, 74.7", // hash basis
  "43758.5453", // hash scale
  "* 0.5 - sOff", // jitter margin (0.25 cells clear of the disc support)
  "* kAng", // pixel-fixed disc sharpness…
  "/ (2.0 *", // …k = H²/(2.0·fov²), σ ≈ 1.0 px at any zoom
  "step(0.3, hashE(cell + 17.3))", // ~30% presence cull — breaks the carpet
  "0.05 + 0.75 * m2 * m2 * m2", // steep magnitude curve, peak 0.8 < bloom threshold
  "* 1.7, 150.0)", // second dust layer: 1.7× density, capped
  "* 0.55", // …at 55% brightness — the depth layer
  "0.0, 0.45", // band smoothstep width
  "0.25 + 1.75 * bandW", // band density lift
  "0.72, 0.78, 1.0", // band haze color
  "cell + 5.19", // temperature hash offset
];
test("star math is pinned identically in WGSL and GLSL", () => {
  const wgsl = buildWGSL({ envx: true });
  const glsl = buildFragGL(A, undefined, undefined, { envx: true });
  for (const magic of STAR_MAGIC) {
    assert.ok(wgsl.includes(magic), `WGSL missing star constant "${magic}"`);
    assert.ok(glsl.includes(magic), `GLSL missing star constant "${magic}"`);
  }
});

// ── Shared derivation ────────────────────────────────────────────────────────
test("deriveFrameParams: all-off look derives envx false with inert words", () => {
  const d = deriveFrameParams({ light: defaultColoring().light });
  assert.equal(d.envx, false);
  assert.equal(d.stars, 0);
  assert.equal(d.band, 0);
  assert.equal(d.zenithOn, 0);
});

test("deriveFrameParams: each macro alone flips envx on", () => {
  assert.equal(deriveFrameParams({ light: { stars: 0.4 } }).envx, true);
  assert.equal(deriveFrameParams({ light: { band: 0.4 } }).envx, true);
  assert.equal(deriveFrameParams({ light: { zenith: [0, 0, 0.1] } }).envx, true);
});

test("deriveFrameParams: density slider maps to the 14..80 cell range", () => {
  assert.equal(deriveFrameParams({ light: { starDensity: 0 } }).starDensity, 14);
  assert.equal(deriveFrameParams({ light: { starDensity: 1 } }).starDensity, 80);
  assert.equal(deriveFrameParams({ light: {} }).starDensity, 47); // default 0.5
});

// ── Sky-blend decoupling ─────────────────────────────────────────────────────
// Field report (2026-08-09): Sky 0.09 crushed the star field to 9% — stars
// must not be hostage to the blend. Each emitter adds the (1 − sky) complement
// of envColor's sky-scaled star term in its miss path.
test("stars decouple from the Sky blend in both emitters", () => {
  const wgsl = buildWGSL({ envx: true });
  assert.ok(
    wgsl.includes("starField(rd) * smoothstep(-0.35, 0.12, rd.z) * (1.0 - clamp(G.env.x, 0.0, 1.0))"),
    "WGSL missing the (1 − sky) star complement",
  );
  const glsl = buildFragGL(A, undefined, undefined, { envx: true });
  assert.ok(
    glsl.includes("starField(rd) * smoothstep(-0.35, 0.12, rd.z) * (1.0 - clamp(uSky, 0.0, 1.0))"),
    "GLSL missing the (1 − sky) star complement",
  );
});

test("deriveFrameParams: band normal is unit and tilt sweeps horizon→overhead", () => {
  const flat = deriveFrameParams({ light: { bandTilt: 0 } }).bandDir;
  const vert = deriveFrameParams({ light: { bandTilt: 1 } }).bandDir;
  assert.deepEqual(flat, [0, 0, 1]); // tilt 0: plane normal +Z (band on the horizon)
  assert.ok(Math.abs(vert[1] - 1) < 1e-12 && Math.abs(vert[2]) < 1e-12); // tilt 1: overhead arc
  for (const n of [flat, vert])
    assert.ok(Math.abs(Math.hypot(...n) - 1) < 1e-12, "band normal not unit");
});

// ── Sanitize (the hostile-wire fence) ────────────────────────────────────────
test("sanitize: ENVX scalars clamp to slider domains, zenith keeps 3 channels", () => {
  const out = sanitizeColoring({
    light: { stars: 99, starDensity: -5, band: 0.5, bandTilt: 2, zenith: [9, -1, 0.5] },
  });
  assert.equal(out.light.stars, 1);
  assert.equal(out.light.starDensity, 0);
  assert.equal(out.light.band, 0.5);
  assert.equal(out.light.bandTilt, 1);
  assert.deepEqual(out.light.zenith, [1, 0, 0.5]);
});

test("sanitize: absent ENVX fields stay absent (shape-preserving)", () => {
  const out = sanitizeColoring({ light: { ambient: 0.2 } });
  for (const k of ["stars", "starDensity", "starSeed", "band", "bandTilt", "zenith"])
    assert.ok(!(k in out.light), `sanitize invented light.${k}`);
});

// ── Standalone export ────────────────────────────────────────────────────────
const FORMULA = { ops: A };
test("standalone export: starred look bakes the ENVX consts", () => {
  const g = exportStandaloneGLSL(FORMULA, {
    light: { stars: 0.6, band: 0.3, zenith: [0.01, 0.02, 0.08] },
  });
  for (const tok of ["const float uStars", "const vec3 uZenC", "starField"])
    assert.ok(g.includes(tok), `starred export missing ${tok}`);
});

test("standalone export: unstarred look emits no ENVX token", () => {
  const g = exportStandaloneGLSL(FORMULA, { light: defaultColoring().light });
  for (const tok of ENVX_TOKENS_GL)
    assert.ok(!g.includes(tok), `unstarred export leaked ${tok}`);
});

// ── #925 star size under the equirect / tiny-planet projections ─────────────
// starField sizes its disc in SCREEN pixels via σ_angle = σ_px · (angular
// span / H). That span is the camera fov (G.res.z / uFov) only under the
// perspective arm; equirect and planet ray generation ignore it, so the star
// line must read each projection's own pixel — while the perspective text
// stays byte for byte (the codegen off-state doctrine). starSpan() is one
// PRIMARY pixel's angular size × H at this fragment: π under equirect; under
// the planet 4K/(1+ρ²), ρ² the fragment's stereographic plane radius² that
// the ray-gen arm writes to the starQ private (review round 2: a frame
// CONSTANT put 11 px / 46 px glows in a 330° sky ring). The population thin
// reads the same span, so stars-per-pixel is the 42° window's everywhere.
const KANG_PERSP_WGSL = "let kAng = fh * fh / (2.0 * G.res.z * G.res.z);";
const KANG_PERSP_GL = "float kAng = uRes.y * uRes.y / (2.0 * uFov * uFov);";
const KANG_SPAN_WGSL = "let span = starSpan();\n  let kAng = fh * fh / (2.0 * span * span);";
const KANG_SPAN_GL = "float span = starSpan();\n  float kAng = uRes.y * uRes.y / (2.0 * span * span);";
const SPAN_EQ_WGSL = "fn starSpan() -> f32 { return 3.141592653589793; }";
const SPAN_EQ_GL = "float starSpan() { return 3.141592653589793; }";
const SPAN_PLANET_WGSL = "fn starSpan() -> f32 { return (4.0 * G.camRight.w) / (1.0 + starQ); }";
const SPAN_PLANET_GL = "float starSpan() { return (4.0 * uPlanetK) / (1.0 + starQ); }";
const STARQ_DECL_WGSL = "var<private> starQ : f32 = 0.0;";
const STARQ_DECL_GL = "float starQ = 0.0;";
const STARQ_WRITE = "starQ = pq;";
// The presence cull: perspective verbatim; the whole-sky arms append the thin
// as a SECOND factor on an independent hash (the 0.3 cull stays byte for byte,
// so the survivors are a subset of the perspective sky's stars).
const LIVE_PERSP_WGSL = "let live = step(0.3, hashE(cell + 17.3));";
const LIVE_PERSP_GL = "float live = step(0.3, hashE(cell + 17.3));";
const LIVE_THIN_WGSL = "let live = step(0.3, hashE(cell + 17.3)) * step(starThin(), hashE(cell + 23.9));";
const LIVE_THIN_GL = "float live = step(0.3, hashE(cell + 17.3)) * step(starThin(), hashE(cell + 23.9));";
const THIN_BODY = "let r = min(1.0, 0.7330382858376184 / starSpan());\n  return 1.0 - r * r;";
const THIN_BODY_GL = "float r = min(1.0, 0.7330382858376184 / starSpan());\n  return 1.0 - r * r;";
const P925_TOKENS = ["starSpan", "starThin", "starQ", "cell + 23.9"];
const GL_SHAPES = (extra) => [
  ["flat", buildFragGL(A, undefined, undefined, { envx: true, ...extra })],
  ["hybrid", buildFragGL(A, [{ ops: B }], undefined, { envx: true, ...extra })],
  ["scene", buildSceneFragGL(SCENE, { envx: true, ...extra })],
];
const ordered = (src, toks, tag) => {
  const at = toks.map((t) => src.indexOf(t));
  assert.ok(
    at.every((i, k) => i >= 0 && (k === 0 || i > at[k - 1])),
    `${tag}: order ${JSON.stringify(toks.map((t, k) => [t, at[k]]))}`,
  );
};

test("#925: perspective stars still read the camera fov, verbatim, across the matrix", () => {
  for (const [name, opts] of wgslMatrix({ except: ["planet", "equirect"] })) {
    const src = buildWGSL({ ...opts, envx: true });
    assert.ok(src.includes(KANG_PERSP_WGSL), `${name}: perspective kAng line changed`);
    assert.ok(src.includes(LIVE_PERSP_WGSL), `${name}: perspective presence cull changed`);
    for (const tok of P925_TOKENS)
      assert.ok(!src.includes(tok), `${name}: perspective text leaked ${tok}`);
  }
  for (const [name, src] of GL_SHAPES({})) {
    assert.ok(src.includes(KANG_PERSP_GL), `GLSL ${name}: perspective kAng line changed`);
    assert.ok(src.includes(LIVE_PERSP_GL), `GLSL ${name}: perspective presence cull changed`);
    for (const tok of P925_TOKENS)
      assert.ok(!src.includes(tok), `GLSL ${name}: perspective text leaked ${tok}`);
  }
});

test("#925: equirect stars size off the 180° vertical span (π), not the perspective fov", () => {
  const w = buildWGSL({ envx: true, equirect: true });
  assert.ok(w.includes(SPAN_EQ_WGSL), "WGSL: no π span");
  assert.ok(w.includes(KANG_SPAN_WGSL), "WGSL: kAng does not read the span");
  assert.ok(!w.includes("G.res.z * G.res.z"), "WGSL: equirect stars still read the fov");
  assert.ok(!w.includes("starQ"), "WGSL: equirect has no fragment magnification to carry");
  for (const [name, src] of GL_SHAPES({ equirect: true })) {
    assert.ok(src.includes(SPAN_EQ_GL), `GLSL ${name}: no π span`);
    assert.ok(src.includes(KANG_SPAN_GL), `GLSL ${name}: kAng does not read the span`);
    assert.ok(!src.includes("uFov * uFov"), `GLSL ${name}: equirect stars still read uFov`);
    assert.ok(!src.includes("starQ"), `GLSL ${name}: equirect has no fragment magnification to carry`);
  }
});

test("#925: planet stars size off the fragment's stereographic magnification (4K/(1+ρ²)), carried by starQ from ray-gen", () => {
  // The ray-gen arm writes starQ = pq (the plane radius²) right after pInv and
  // before rd; starSpan reads 4K/(1+starQ). Declaration order matters on
  // GLSL (no hoisting): the global, then the helper that reads it, then
  // starField, then main's write.
  const w = buildWGSL({ envx: true, planet: true });
  assert.ok(w.includes(SPAN_PLANET_WGSL), "WGSL: span is not the fragment's 4K/(1+ρ²)");
  assert.ok(w.includes(KANG_SPAN_WGSL), "WGSL: kAng does not read the span");
  assert.ok(!w.includes("G.res.z * G.res.z"), "WGSL: planet stars still read the fov");
  assert.ok(!w.includes("atan(G.camRight.w)"), "WGSL: a frame-constant span survives");
  assert.equal(w.split(STARQ_WRITE).length - 1, 1, "WGSL: starQ written once, in ray-gen");
  ordered(w, [STARQ_DECL_WGSL, SPAN_PLANET_WGSL, "fn starField(", "let pInv = 1.0 / (1.0 + pq);", STARQ_WRITE, "var rd = normalize("], "WGSL");
  for (const [name, src] of GL_SHAPES({ planet: true })) {
    assert.ok(src.includes(SPAN_PLANET_GL), `GLSL ${name}: span is not the fragment's 4K/(1+ρ²)`);
    assert.ok(src.includes(KANG_SPAN_GL), `GLSL ${name}: kAng does not read the span`);
    assert.ok(!src.includes("uFov * uFov"), `GLSL ${name}: planet stars still read uFov`);
    assert.ok(!src.includes("atan(uPlanetK)"), `GLSL ${name}: a frame-constant span survives`);
    assert.equal(src.split(STARQ_WRITE).length - 1, 1, `GLSL ${name}: starQ written once, in ray-gen`);
    ordered(
      src,
      ["uniform float uPlanetK;", STARQ_DECL_GL, SPAN_PLANET_GL, "vec3 starField(", "float pInv = 1.0 / (1.0 + pq);", STARQ_WRITE, "vec3 rd = normalize("],
      `GLSL ${name}`,
    );
  }
});

test("#925: whole-sky arms thin the population on an independent hash, helpers declared before use", () => {
  for (const flag of ["planet", "equirect"]) {
    const w = buildWGSL({ envx: true, [flag]: true });
    assert.ok(w.includes(THIN_BODY), `WGSL ${flag}: starThin body changed`);
    assert.ok(w.includes(LIVE_THIN_WGSL), `WGSL ${flag}: presence cull does not apply the thin`);
    assert.ok(!w.includes(LIVE_PERSP_WGSL), `WGSL ${flag}: an unthinned cull line survives`);
    // Declaration order: starSpan before starThin before starLayer (WGSL does
    // not need it, GLSL does — keep the two tiers shaped alike).
    ordered(w, ["fn starSpan()", "fn starThin()", "fn starLayer("], `WGSL ${flag} helper order`);
    for (const [name, src] of GL_SHAPES({ [flag]: true })) {
      assert.ok(src.includes(THIN_BODY_GL), `GLSL ${name}/${flag}: starThin body changed`);
      assert.ok(src.includes(LIVE_THIN_GL), `GLSL ${name}/${flag}: presence cull does not apply the thin`);
      assert.ok(!src.includes(LIVE_PERSP_GL), `GLSL ${name}/${flag}: an unthinned cull line survives`);
      ordered(src, ["float starSpan()", "float starThin()", "vec3 starLayer("], `GLSL ${name}/${flag} helper order (GLSL needs declaration before use)`);
    }
  }
});

test("#925: a projection WITHOUT stars emits no star-span / thin / starQ token (the gate stays free)", () => {
  for (const flag of ["planet", "equirect"]) {
    const w = buildWGSL({ [flag]: true });
    const g = buildFragGL(A, undefined, undefined, { [flag]: true });
    for (const tok of P925_TOKENS) {
      assert.ok(!w.includes(tok), `WGSL ${flag} leaked ${tok}`);
      assert.ok(!g.includes(tok), `GLSL ${flag} leaked ${tok}`);
    }
  }
});

test("#925: star math stays pinned identically in WGSL and GLSL under both projections", () => {
  for (const flag of ["planet", "equirect"]) {
    const wgsl = buildWGSL({ envx: true, [flag]: true });
    const glsl = buildFragGL(A, undefined, undefined, { envx: true, [flag]: true });
    const magic = [...STAR_MAGIC, "0.7330382858376184", "cell + 23.9", "1.0 - r * r"];
    if (flag === "planet") magic.push("(1.0 + starQ)", "starQ = pq;");
    for (const m of magic) {
      assert.ok(wgsl.includes(m), `WGSL ${flag} missing star constant "${m}"`);
      assert.ok(glsl.includes(m), `GLSL ${flag} missing star constant "${m}"`);
    }
  }
});

// The numbers, read FROM the emitted text (not re-typed here): the span
// literal / formula, the thin's reference literal and the thin formula are
// parsed out of the shader and evaluated, so a revert of shader.js /
// shader_gl.js fails these tests and not only the token pins above.
const spanLiteral = (src, fnHead) => {
  const m = new RegExp(fnHead.replace(/[()]/g, "\\$&") + "\\s*\\{\\s*return ([0-9.]+);").exec(src);
  assert.ok(m, `no constant span in ${fnHead}`);
  return Number(m[1]);
};
// The planet span as emitted — (4.0 * K) / (1.0 + starQ) — parsed into its two
// coefficients so a re-typed constant fails here, not just the pin.
const spanPlanetFrom = (src, kName) => {
  const m = new RegExp("return \\(([0-9.]+) \\* " + kName.replace(/\./g, "\\.") + "\\) / \\(([0-9.]+) \\+ starQ\\);").exec(src);
  assert.ok(m, "no planet span formula");
  const [a, b] = [Number(m[1]), Number(m[2])];
  return (K, q) => (a * K) / (b + q);
};
const thinRef = (src) => {
  const m = /min\(1\.0, ([0-9.]+) \/ starSpan\(\)\)/.exec(src);
  assert.ok(m, "no thin reference literal");
  return Number(m[1]);
};
// starThin as emitted: r = min(1, ref/span); threshold = 1 - r²; a cell
// survives when its hash ≥ threshold, i.e. with probability r².
const keepFrom = (src, span) => {
  const r = Math.min(1, thinRef(src) / span);
  return 1 - (1 - r * r);
};
const H925 = 1000;
const FOV42 = (42 * Math.PI) / 180; // the app's default camera (camera.js)
// σ_px of a disc sized off `spanUsed` on a pixel whose real span is
// `realSpan`: σ_angle = 1/√(2·kAng) with kAng = H²/(2·span²).
const sigmaPx925 = (spanUsed, realSpan) =>
  (1 / Math.sqrt(2 * ((H925 * H925) / (2 * spanUsed * spanUsed)))) * (H925 / realSpan);
// Stars per frame pixel ∝ 0.7 · keep · D² · (span/H)² — the 0.3 presence
// cull and D are common to every arm and cancel; `keep` is the thin's
// survival fraction (1 under perspective, which has no thin).
const perPixel925 = (keep, span) => keep * ((span / H925) * (span / H925));
const PERSP_PER_PIXEL = perPixel925(1, FOV42);

test("#925: equirect — the emitted constants put σ at 1 px and the population at the 42° window's stars-per-pixel", () => {
  const w = buildWGSL({ envx: true, equirect: true });
  const g = buildFragGL(A, undefined, undefined, { envx: true, equirect: true });
  for (const [tier, src, head] of [["WGSL", w, "fn starSpan() -> f32"], ["GLSL", g, "float starSpan()"]]) {
    const span = spanLiteral(src, head);
    assert.ok(Math.abs(span - Math.PI) < 1e-12, `${tier}: equirect span literal is not π`);
    assert.ok(Math.abs(thinRef(src) - FOV42) < 1e-12, `${tier}: thin reference is not the 42° camera`);
    assert.ok(Math.abs(sigmaPx925(span, Math.PI) - 1) < 1e-12, `${tier}: σ not 1 px under equirect`);
    assert.ok(sigmaPx925(FOV42, Math.PI) < 0.25, "the bug: a sub-quarter-pixel star under equirect");
    // the thin: a 180° frame shows (π/42°)² ≈ 18× more sky per pixel; the keep
    // fraction cancels it exactly at the equator.
    const keep = keepFrom(src, span);
    assert.ok(Math.abs(keep - (FOV42 / Math.PI) ** 2) < 1e-12, `${tier}: keep fraction ${keep}`);
    assert.ok(Math.abs(perPixel925(keep, span) - PERSP_PER_PIXEL) < 1e-15, `${tier}: stars-per-pixel not the window's`);
    assert.ok(perPixel925(1, span) / PERSP_PER_PIXEL > 17, "without the thin: an 18× carpet");
  }
});

test("#925: planet — σ is 1 px and stars-per-pixel the 42° window's at the pole, the frame edge and a 16:9 corner, 40..330° (review round 2)", () => {
  // The stereographic map as the ray-gen arms emit it: dir = (2u·right +
  // 2v·up + (1−q)·fwd)/(1+q), so the polar angle off +fwd at plane radius ρ is
  // θ(ρ) = acos((1−ρ²)/(1+ρ²)). Its pixel derivative comes from a CENTRAL
  // DIFFERENCE here (on the odd extension θ(−ρ) = −θ(ρ), so it is
  // well-conditioned at the pole too) — independent of the 2/(1+ρ²)
  // identity the shader formula encodes — with ρ = wy·K and wy = 2·px/H.
  const H = H925, W = (H * 16) / 9;
  const theta = (rho) => Math.sign(rho) * Math.acos((1 - rho * rho) / (1 + rho * rho));
  const realSpan = (rho, K) => {
    const h = 1e-4;
    return (((theta(rho + h) - theta(rho - h)) / (2 * h)) * ((2 * K) / H)) * H; // dθ/dpx · H
  };
  const p = buildWGSL({ envx: true, planet: true });
  const pg = buildFragGL(A, undefined, undefined, { envx: true, planet: true });
  for (const [tier, src, span] of [["WGSL", p, spanPlanetFrom(p, "G.camRight.w")], ["GLSL", pg, spanPlanetFrom(pg, "uPlanetK")]]) {
    assert.ok(Math.abs(thinRef(src) - FOV42) < 1e-12, `${tier}: thin reference is not the 42° camera`);
    for (const deg of [40, 90, 180, 270, 330]) {
      const fov = (deg * Math.PI) / 180;
      const K = Math.tan(fov / 4);
      // pole (ρ→0), the frame's vertical edge (|wy| = 1 ⇒ ρ = K), and the
      // 16:9 corner (ρ = K·√(1 + (W/H)²)).
      for (const [where, rho] of [["pole", 0], ["edge", K], ["corner", K * Math.hypot(1, W / H)]]) {
        const real = realSpan(rho, K);
        const used = span(K, rho * rho);
        const s = sigmaPx925(used, real);
        assert.ok(Math.abs(s - 1) < 1e-4, `${tier} ${deg}° ${where}: σ = ${s.toFixed(4)} px, not 1`);
        // The thin reads the same span: the window's stars-per-pixel wherever
        // the pixel covers more sky than the window's, keep-all (never denser
        // than perspective) where the map magnifies past it.
        const keep = keepFrom(src, used);
        const per = perPixel925(keep, real);
        if (real > FOV42) assert.ok(Math.abs(per / PERSP_PER_PIXEL - 1) < 1e-5, `${tier} ${deg}° ${where}: stars-per-pixel not the window's`);
        else {
          assert.equal(keep, 1, `${tier} ${deg}° ${where}: magnified past the window must keep every cell`);
          assert.ok(per < PERSP_PER_PIXEL + 1e-15, `${tier} ${deg}° ${where}: denser than perspective`);
        }
      }
      // The round-2 frame constant (4·atan K, i.e. planetFov) was right only
      // near the pole at 180°: at 330° it put an 11 px glow at the frame edge
      // and a 46 px one in the corner — the finding — and its frame-wide cut
      // left the pole (the whole forward hemisphere in ~40 px) a dust cloud.
      // The pre-fix perspective read (42°) was wrong the other way round as
      // well: a 0.02 px pole and a 5.8 px corner (1.4 px at the edge). No
      // frame constant fits a (1+ρ²)-fold magnification.
      if (deg === 330) {
        const corner = K * Math.hypot(1, W / H);
        const frameSpan = 4 * Math.atan(K);
        assert.ok(sigmaPx925(frameSpan, realSpan(K, K)) > 10, "round-2 constant: edge glow");
        assert.ok(sigmaPx925(frameSpan, realSpan(corner, K)) > 40, "round-2 constant: corner glow");
        assert.ok(sigmaPx925(frameSpan, realSpan(0, K)) < 0.25, "round-2 constant: sub-pixel pole");
        assert.ok(perPixel925(keepFrom(src, frameSpan), realSpan(0, K)) / PERSP_PER_PIXEL > 25, "round-2 constant: the pole dust cloud");
        assert.ok(keepFrom(src, span(K, 0)) < 1e-3, `${tier}: the pole keeps ~0.06%`);
        assert.equal(keepFrom(src, span(K, K * K)), 1, `${tier}: the edge keeps all`);
        assert.ok(sigmaPx925(FOV42, realSpan(0, K)) < 0.05, "pre-fix fov read: sub-pixel pole");
        assert.ok(sigmaPx925(FOV42, realSpan(corner, K)) > 5, "pre-fix fov read: corner glow");
      }
    }
    // starQ's declared initial value (0 = the pole) is what any lookup that
    // never passed through ray-gen sizes to — finite, never a divide by zero.
    assert.ok(Number.isFinite(span(Math.tan((330 / 4 / 180) * Math.PI), 0)));
  }
});
