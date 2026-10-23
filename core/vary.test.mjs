// Zero-tooling test for the metadata jitter + numeric soundness gate.
// Run: node core/vary.test.mjs   (named *.test.mjs so sync skips it)
import assert from 'node:assert/strict';
import { OPERATORS } from './operators.js';
import { PRESETS } from './oplist.js';
import {
  jitterParams,
  isSound,
  soundCandidate,
  framesVisible,
  FRAME_INK_FLOOR,
  TOUCHY,
} from './vary.js';

let pass = 0;
const test = (name, fn) => {
  try { pass++; fn(); } catch (e) { console.error(`✗ ${name}\n  ${e.message}`); process.exitCode = 1; }
};

// A deterministic rng that walks the extremes — worst case for range respect.
const extremes = () => { let i = 0; return () => (i++ % 2 === 0 ? 0 : 1); };

const plainPresets = PRESETS.filter((p) => !p.objects?.length && !p.hybrid);

// ── jitterParams stays inside every op's declared param range ──
test('jittered params respect declared min/max for every operator', () => {
  for (const op of OPERATORS) {
    if (!op.params.length) continue;
    const f = {
      name: 'T',
      ops: [{ key: op.key, values: op.params.map((p) => p.default) }],
    };
    for (const spread of [0.15, 0.5, 1.0]) {
      const j = jitterParams(f, { spread, rng: extremes() });
      j.ops[0].values.forEach((v, i) => {
        const m = op.params[i];
        assert.ok(v >= m.min && v <= m.max, `${op.key}[${i}] = ${v} outside [${m.min}, ${m.max}]`);
      });
    }
  }
});

test('integer-stepped params stay on their step grid', () => {
  const f = { name: 'T', ops: [{ key: 'kaleido', values: [6, 0] }] };
  for (let n = 0; n < 20; n++) {
    const v = jitterParams(f, { spread: 1.0 }).ops[0].values[0];
    assert.equal(v % 1, 0, `kaleido sectors = ${v} is not an integer`);
  }
});

test('jitter does not mutate the source and covers hybrid slot B', () => {
  const f = {
    name: 'T',
    ops: [{ key: 'boxFold', values: [1.0] }],
    hybrid: { schedule: 'alternate', b: { ops: [{ key: 'scale', values: [2.0] }], addC: false } },
  };
  const j = jitterParams(f, { spread: 1.0, rng: () => 1 });
  assert.equal(f.ops[0].values[0], 1.0, 'source op mutated');
  assert.equal(f.hybrid.b.ops[0].values[0], 2.0, 'source hybrid op mutated');
  assert.notEqual(j.ops[0].values[0], 1.0, 'op not jittered');
  assert.notEqual(j.hybrid.b.ops[0].values[0], 2.0, 'hybrid slot-B op not jittered');
});

test('TOUCHY movers are jittered on a shorter leash', () => {
  const f = { name: 'T', ops: [{ key: 'translate', values: [0, 0, 0] }] };
  assert.ok(TOUCHY.has('translate'));
  const j = jitterParams(f, { spread: 1.0, touchyScale: 0.25, rng: () => 1 });
  // The leash is a FRACTION of the param's declared span, so derive the bound
  // from the registry instead of hard-coding it — this used to assert `<= 1.01`
  // off a [-2,2] span, and silently became a no-op check when #538 widened
  // translate to ±6 to cover the Cantor Rotations preset.
  const [p0] = OPERATORS.find((o) => o.key === 'translate').params;
  const leashed = 0.25 * (p0.max - p0.min);
  for (const v of j.ops[0].values)
    assert.ok(Math.abs(v) <= leashed * 1.01, `translate leash broken: ${v} > ${leashed}`);
  // …and the leash must actually BITE: a touchy op moves touchyScale× as far
  // as the same roll would move an untouched one. That relation is what the
  // test is named for, and it holds at any span.
  const loose = jitterParams(f, { spread: 1.0, touchyScale: 1.0, rng: () => 1 });
  assert.ok(
    Math.abs(j.ops[0].values[0]) < Math.abs(loose.ops[0].values[0]),
    'touchyScale did not shorten the nudge',
  );
});

// ── the soundness gate agrees with the shipped catalog ──
test('every plain preset passes isSound', () => {
  for (const p of plainPresets) {
    assert.ok(isSound(p), `"${p.name}" read as unsound — gate would reject a shipped preset`);
  }
});

test('a collapsed IFS (contraction scale) fails isSound', () => {
  // Regression: a preset-seeded roll of Tetra VS with scale 0.01 shipped as a
  // share link that rendered empty. Contracting IFS collapse to a point with
  // escaped=0 — the escape-time "something converged" accept signal must not
  // apply to the ifs family (wobble=1 is the truth there).
  const collapsed = {
    name: 'T',
    addC: false,
    iters: 15,
    deOption: 2,
    ops: [
      { key: 'sierpinskiFold', values: [] },
      { key: 'varyScale', values: [0.76, 0.32, 1.05] },
      { key: 'scale', values: [0.01] },
      { key: 'translate', values: [-0.8, -0.92, -0.95] },
    ],
    camera: { yawDeg: 30, pitchDeg: 20, dist: 8, fovDeg: 42 },
  };
  assert.equal(isSound(collapsed), false, 'collapsed IFS passed the gate');
});

test('a near-unit-scale IFS (space-filling solid) fails isSound', () => {
  // Regression: a preset-seeded roll of Octahedron with scale 2.0 → 1.13
  // shipped as a share link that rendered blank. The sampler honestly reads
  // it as SOLID (wobble 0.30) — the figure balloons to ~|t|·s/(s−1) ≈ 10 and
  // the seed's tuned camera (dist 4.5) sits inside it. The expansion guard
  // (|scaleProduct| ≥ 1.6) rejects the whole degenerate class structurally.
  const drifting = {
    name: 'T',
    addC: false,
    iters: 12,
    deOption: 2,
    ops: [
      { key: 'octaFold', values: [] },
      { key: 'scale', values: [1.13] },
      { key: 'translate', values: [-1.02, 0.27, -0.47] },
    ],
    camera: { yawDeg: 359.2, pitchDeg: -19.1, dist: 4.5, fovDeg: 42 },
  };
  assert.equal(isSound(drifting), false, 'space-filling IFS passed the gate');
});

test('a broken menger lattice (everything escapes) fails isSound', () => {
  // Regression: a preset-seeded roll of Rounded Menger with scale 3 → 4 broke
  // the lattice's scale/translate interlock — every probe sample escapes
  // (escaped = 1.000), yet measure() reports a neutral LOW wobble (0.30) for
  // the empty inner region. The evidence rule (a region may only accept when
  // something in it converged) rejects it.
  const brokenLattice = {
    name: 'T',
    addC: false,
    iters: 9,
    deOption: 2,
    ops: [
      { key: 'menger', values: [0.07] },
      { key: 'scale', values: [4] },
      { key: 'translate', values: [-1.53, -2, -0.28] },
    ],
    camera: { yawDeg: 0, pitchDeg: 0, dist: 8.5, fovDeg: 42 },
  };
  assert.equal(isSound(brokenLattice), false, 'all-escaped lattice passed the gate');
});

test('a bounded-cyclic orbit (all probes escape, real surface) passes isSound', () => {
  // Regression (gate blindspot #4, found when the "Smooth Box" preset gate
  // went red on dev, 2026-07-12): smoothBoxFold re-clamps every iteration
  // while the ball fold + scale(2) push |p| past the bail radius between
  // clamps — every probe orbit reads "escaped" (escaped = 1.000 in EVERY
  // region), yet the DE holds a real surface (region 1.2 coverage ≈ 0.16,
  // wobble ≈ 0.30). Presence must accept rendered mass, not just bounded
  // orbits — else every preset of this orbit class is unrollable/unshippable.
  const smoothBox = {
    name: 'T',
    addC: true,
    iters: 12,
    deOption: 2,
    ops: [
      { key: 'smoothBoxFold', values: [1.0, 6.0, 1.0] },
      { key: 'smoothBallFold', values: [0.25, 4.0, 0.3] },
      { key: 'scale', values: [2.0] },
    ],
  };
  assert.equal(isSound(smoothBox), true, 'bounded-cyclic IFS rejected by the gate');
});

test('empty and mixed-DE formulas fail isSound', () => {
  assert.equal(isSound({ name: 'T', ops: [] }), false, 'empty passed');
  const mixed = {
    name: 'T',
    ops: [
      { key: 'boxFold', values: [1.0] },
      { key: 'sphereFold', values: [0.5, 1.0] },
      { key: 'scale', values: [2.0] },
      { key: 'mandelbulbPower', values: [8.0] },
    ],
  };
  assert.equal(isSound(mixed), false, 'mixed DE passed');
});

// ── the frame gate: isSound scores the formula, framesVisible the frame ──
// Regression: the owner's blank Surprise share (beta b66c667b, 2026-10-04) — a
// seeded "Mandalay Towers" roll whose Fold went to 0 at scale 2.77. Every
// orbit escapes, slowly (region 1.2 reads wobble 0.30 / escaped 0.12 at the
// oracle's 14 shallow iterations), so isSound() accepted it — yet the DE never
// drops below ~0.13 anywhere: no surface, an empty sky from EVERY camera (GPU-
// verified at the roll's own camera, the seed's, and the owner's re-aimed
// one). The owner only got a figure back by changing the OPS (scale 2.55,
// translate y/z), not the camera. The frame probe sees what the oracle can't.
const BLANK_MANDALAY = {
  name: 'T',
  addC: false,
  iters: 16,
  deOption: 2,
  ops: [
    { key: 'mandalayFold', values: [0, 1.36, 0.74] },
    { key: 'scale', values: [2.77] },
    { key: 'translate', values: [-2.36, 0.34, -0.38] },
  ],
  camera: { yawDeg: 68.2, pitchDeg: -89, dist: 10, fovDeg: 42 },
};
test('the blank Mandalay roll passes isSound (the gap) but fails framesVisible (the fix)', () => {
  assert.equal(isSound(BLANK_MANDALAY), true, 'isSound no longer passes it — the pin below is stale');
  assert.equal(framesVisible(BLANK_MANDALAY), false, 'blank roll read as visible from its own camera');
  // From the seed preset's camera and the owner's hand-aimed one too: the
  // figure is absent, not mis-framed.
  for (const camera of [
    { yawDeg: 35, pitchDeg: 22, dist: 10, fovDeg: 42 },
    { yawDeg: 211.9, pitchDeg: -51.3, dist: 6.135, fovDeg: 42, target: [-0.365, -0.606, -1.083] },
  ])
    assert.equal(framesVisible({ ...BLANK_MANDALAY, camera }), false, `visible from ${JSON.stringify(camera)}`);
  // soundCandidate's frame opt-in is what Surprise's seeded path rides.
  assert.equal(soundCandidate(() => BLANK_MANDALAY, () => 'fallback'), BLANK_MANDALAY, 'without frame the oracle alone ships it');
  assert.equal(soundCandidate(() => BLANK_MANDALAY, () => 'fallback', { frame: true }), 'fallback', 'frame gate let the blank roll through');
});

test("the owner's visible repair of the same roll passes the frame gate from any camera", () => {
  const visible = {
    ...BLANK_MANDALAY,
    ops: [
      { key: 'mandalayFold', values: [0, 1.36, 0.74] },
      { key: 'scale', values: [2.55] },
      { key: 'translate', values: [-2.36, 1.74, -0.98] },
    ],
  };
  for (const camera of [
    BLANK_MANDALAY.camera, // the top-down −89° orbit limit, target at the origin
    { yawDeg: 35, pitchDeg: 22, dist: 10, fovDeg: 42 },
  ])
    assert.equal(framesVisible({ ...visible, camera }), true, `repaired ops invisible from ${JSON.stringify(camera)}`);
});

test('every plain and hybrid preset frames visibly at its own camera', () => {
  for (const p of PRESETS.filter((p) => !p.objects?.length)) {
    assert.ok(framesVisible(p), `"${p.name}" read as blank from its own camera — the frame gate would veto a shipped preset`);
  }
});

// #987 review r2: ink is a fraction of the probed frame and the floor was
// measured on a square — a wide stage (landscape phone 2.16, tray open 3.98)
// diluted Tetra VS to 0.011–0.015 and every family draw fell back. The probe
// is the stage's central square now, so every preset must pass at every
// stage shape the app has…
test('every plain and hybrid preset frames visibly at every stage aspect', () => {
  for (const aspect of [0.46, 1, 1.78, 2.16, 3.98])
    for (const p of PRESETS.filter((p) => !p.objects?.length))
      assert.ok(framesVisible(p, { aspect }), `"${p.name}" read as blank at aspect ${aspect}`);
});

// …while a PORTRAIT stage is narrower than the square and must still fail a
// figure that sits off to the side: Mandalay Towers panned 9 units along the
// camera's right axis passes the square probe (0.064) and is out of frame on
// a 0.46 phone (0.000).
test('a figure at the side of the square probe still fails on a portrait phone', () => {
  const side = {
    name: 'T',
    addC: false,
    iters: 14,
    deOption: 2,
    ops: [
      { key: 'mandalayFold', values: [0.5, 1.0, 1.0] },
      { key: 'scale', values: [2.0] },
      { key: 'translate', values: [-1.0, -1.0, 0.0] },
    ],
    camera: { yawDeg: 0, pitchDeg: 22, dist: 30, fovDeg: 42, target: [9, 0, 0] },
  };
  assert.equal(framesVisible(side, { aspect: 1 }), true, 'side figure invisible on the square');
  assert.equal(framesVisible(side, { aspect: 2.16 }), true, 'a wide stage sees the square too');
  assert.equal(framesVisible(side, { aspect: 0.46 }), false, 'side figure passed on a portrait phone');
});

test('framesVisible gives no verdict (true) where the probe cannot see', () => {
  const noCamera = { ...BLANK_MANDALAY, camera: undefined };
  assert.equal(framesVisible(noCamera), true, 'no camera must not veto');
  const scene = { ...BLANK_MANDALAY, objects: [{ objType: 2, primParam: 1 }] };
  assert.equal(framesVisible(scene), true, 'a scene must not veto');
  // The floor is a real knob: the thinnest preset sits ~2× above it.
  assert.ok(FRAME_INK_FLOOR > 0 && FRAME_INK_FLOOR < 0.037, 'ink floor outside the measured band');
});

// ── soundCandidate: accepts a good roll, falls back after bad ones ──
test('soundCandidate returns the first sound draw, or the fallback', () => {
  const good = plainPresets[0];
  const bad = { name: 'T', ops: [] };
  assert.equal(soundCandidate(() => good, () => bad), good);
  let draws = 0;
  const out = soundCandidate(
    () => { draws++; return bad; },
    () => good,
    { attempts: 3 },
  );
  assert.equal(draws, 3, 'attempt budget not honored');
  assert.equal(out, good, 'fallback not used');
});

console.log(`vary: ${pass} tests, ${process.exitCode ? 'FAILURES' : 'all green'}`);
