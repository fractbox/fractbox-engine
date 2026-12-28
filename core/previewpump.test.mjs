// #709 / #710 — pump correctness + export concurrency regression tests.
//
// Two kinds of test here, matching the repo's CI reality ("WGSL is compiled
// nowhere in CI", no GPU, no DOM):
//
//   1. HEADLESS BEHAVIORAL: createPreview boots fine in Node with a tiny
//      window/canvas shim and a forced backend of "none" (no WebGPU, no
//      WebGL2 — the ladder's ASCII rung). Everything that doesn't need a GPU
//      — the camera, frameTo, setCruise's release probe, the #710 render
//      lock, setOffline's drain — is exercised for real. The cruise-release
//      TypeError and the NaN-share-link throw both reproduced under exactly
//      this harness before their fixes.
//
//   2. SOURCE-LEVEL PINS for the pump internals only a live GPU reaches
//      (settle hot-loop predicate, measuredTier epilogue, drewOk error
//      guards, band-abort channels) — the same pinning strategy
//      alphaexport.test.mjs / renderpolicy.test.mjs already use on this file.
//
// Run: node --test core/previewpump.test.mjs
import assert from "node:assert/strict";
import { test, after } from "node:test";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

// ── Headless browser-globals shim (before createPreview is CALLED; the module
// itself is import-safe in Node — clipplane.test.mjs already imports it bare).
// CI's node has NO `navigator` (it landed as a Node global only in v21), so
// stub exactly what createPreview's boot path reads: navigator.maxTouchPoints
// (isTouch/coarseMobile) + userAgent (isMobileClass) + hardwareConcurrency /
// deviceMemory (the capability probe); window.matchMedia / devicePixelRatio /
// addEventListener; rAF. backend:"none" throws before createRenderer, so
// navigator.gpu is never consulted. Every stub is CREATED-only (a real global
// is never replaced) and tracked, then removed in after() — no pollution if
// the runner ever shares a process across test files.
const stubbedGlobals = [];
const stubGlobal = (key, value) => {
  if (globalThis[key] === undefined) {
    globalThis[key] = value;
    stubbedGlobals.push(key);
  }
};
stubGlobal("performance", { now: () => Date.now() });
stubGlobal("navigator", {
  userAgent: "node",
  maxTouchPoints: 0,
  hardwareConcurrency: 4,
  deviceMemory: 0,
});
stubGlobal("window", {});
const stubbedWindowKeys = [];
const stubWindow = (key, value) => {
  if (window[key] === undefined) {
    window[key] = value;
    stubbedWindowKeys.push(key);
  }
};
stubWindow("matchMedia", () => ({ matches: false }));
stubWindow("devicePixelRatio", 1);
stubWindow("addEventListener", () => {});
stubGlobal("requestAnimationFrame", (cb) =>
  setTimeout(() => cb(performance.now()), 0),
);
stubGlobal("cancelAnimationFrame", clearTimeout);
after(() => {
  for (const k of stubbedWindowKeys) delete globalThis.window[k];
  for (const k of stubbedGlobals) delete globalThis[k];
});

const { createPreview } = await import("./preview.js");
const { PRESETS, clone } = await import("./oplist.js");

const bulb = () => clone(PRESETS.find((f) => f.name === "Mandelbulb"));
const makeCanvas = () => ({
  width: 300,
  height: 150,
  clientHeight: 150,
  addEventListener: () => {},
  getBoundingClientRect: () => ({ width: 300, height: 150, left: 0, top: 0 }),
});
const boot = async () => {
  const p = await createPreview(makeCanvas(), { backend: "none" });
  p.setFormula(bulb());
  return p;
};

const src = readFileSync(
  fileURLToPath(new URL("./preview.js", import.meta.url)),
  "utf8",
);

// ── #709 finding 1 — cruise release ─────────────────────────────────────────

test("#709: setCruise(true) then setCruise(false) with a formula loaded does not throw", async () => {
  const p = await boot();
  p.setCruise(true, 1);
  assert.equal(p.cruising(), true);
  // Pre-fix: the release path called surfaceAhead(b.eye, b.fwd) against the
  // PR-4 `(b)` signature — probeFrame read `.eye` off the eye ARRAY and threw
  // "Cannot read properties of undefined (reading 'slice')" on every flight
  // release since 2026-07-31 (reproduced under this exact harness).
  p.setCruise(false);
  assert.equal(p.cruising(), false);
  assert.ok(
    Number.isFinite(p.cam.dist) && p.cam.dist > 0,
    "release leaves a sane camera distance",
  );
  assert.ok(
    p.cam.target.every(Number.isFinite),
    "release leaves a finite orbit target",
  );
});

test("#709: the cruise release re-pin routes through nudgeTarget (D6 bookkeeping), not an absolute target write", () => {
  // The pump's own cruise hit path re-pins via nudgeTarget(roRel + fwd·h);
  // the release must be the same residual-space delta so a deep flight's
  // exact-target (ptTfx) survives instead of being rebased to f64.
  const rel = src.match(
    /cruise = null;[\s\S]{0,1600}?nudgeTarget\(\[\s*b\.roRel\[0\] \+ b\.fwd\[0\] \* h,/,
  );
  assert.ok(rel, "setCruise(false) re-pins through nudgeTarget(roRel + fwd·h)");
});

// ── #709 finding 4 — frameTo screens crafted share-link floats ──────────────

test("#709: frameTo survives non-finite floats in every VIEW field", async () => {
  const p = await boot();
  // Pre-fix: fxFromF64 THROWS on the NaN targetLo (load left half-applied),
  // and a NaN target landed verbatim (every ray NaN → black screen).
  p.frameTo({
    yawDeg: NaN,
    pitchDeg: 22,
    dist: NaN,
    fovDeg: Infinity,
    target: [NaN, 1, 2],
    targetLo: [NaN, 0, 0],
    targetLo2: [Infinity, 0, 0],
  });
  const c = p.camObj();
  for (const k of ["yawDeg", "pitchDeg", "dist", "fovDeg"])
    assert.ok(Number.isFinite(c[k]), `${k} finite after a crafted load`);
  assert.deepEqual(
    p.cam.target,
    [0, 1, 2],
    "non-finite target words default to 0; finite ones survive",
  );
  p.frameTo({ target: [NaN, NaN, NaN], dist: 5 });
  assert.deepEqual(p.cam.target, [0, 0, 0]);
  assert.ok(Number.isFinite(p.cam.dist));
});

test("#709: frameTo's retarget branch re-clamps dist AFTER the target lands", () => {
  // The dist accessor's wall floor carries a max(|target|,1) orbit term for
  // the df64/f32 classes; writing dist before the target evaluated the floor
  // against the PREVIOUS view's orbit scale. The raw value is re-written once
  // the new target (and its ptTfx seed) are in place.
  assert.match(
    src,
    /cam\.target = nextT;[\s\S]{0,2200}?cam\.dist = fin\(c\.dist, 24\);\s*\n\s*ptOrbitKey = "";/,
    "cam.dist must be re-assigned after cam.target/ptTfx in the retarget branch",
  );
});

// ── #463 round 2 — frameTo must cancel a live orbit-glide ──────────────────
// tesselava's view buttons (and, on the same frameTo path, the flagship's
// gallery pick / share load / reset-zoom) call frameTo to SNAP the camera.
// pointerdown already gives a manual grab "this ends any coast" (glide =
// null, just above in this file); frameTo used to give a programmatic load
// no such guarantee — it cleared zoomChase but not glide, so a load that
// landed while a post-flick coast was still decaying got walked off its own
// just-written pose by the very next pump() tick, and cam.orbit's ±89° pitch
// clamp is why a Top snap (pitchDeg: 90) settled at 89 instead. This is the
// #528 lesson one level down: #528 deleted DOM wiring with no test noticing;
// this bug had no test EITHER, and the only thing that caught it was an
// owner-run-local browser probe wired into no CI job, hook, or render-gate
// entry. The source pin lives here; the LIVE behavioral version (glide only
// actually advances inside pump(), and pump() is gated on hasGPU — see
// scheduleDraw — so it needs the WebGPU-stub boot, not the plain backend:
// "none" harness this file's other camera-only tests use) is with the other
// stub-GPU-backed #910 tests below, right after bootGpu is defined.
test("#463: frameTo's fix is source-pinned — the #528 lesson one level down", () => {
  assert.match(
    src,
    /function frameTo\(c\) \{\s*if \(!c\) return;\s*zoomChase = null;[\s\S]{0,900}?glide = null;/,
    "frameTo must cancel any live orbit-glide before writing the new pose",
  );
});

// ── #710 — the render-ownership lock ────────────────────────────────────────

test("#710: render lock is single-owner with token-guarded release", async () => {
  const p = await boot();
  assert.equal(p.renderOwner(), null);
  const t1 = p.tryAcquireRender("test-a");
  assert.ok(t1 != null, "free lock acquires");
  assert.equal(p.renderOwner(), "test-a");
  assert.equal(p.renderInfo().renderOwner, "test-a", "owner on renderInfo");
  assert.equal(p.tryAcquireRender("test-b"), null, "second claimant refused");
  assert.equal(p.releaseRender(t1 + 999), false, "a stale token is a no-op");
  assert.equal(p.renderOwner(), "test-a", "still held after the stale release");
  assert.equal(p.releaseRender(t1), true);
  assert.equal(p.renderOwner(), null);
  const t2 = p.tryAcquireRender("test-c");
  assert.notEqual(t2, t1, "tokens are never reused");
  assert.equal(
    p.releaseRender(t1),
    false,
    "an old token cannot release a newer hold — the #710 stomp, prevented",
  );
  assert.equal(p.renderOwner(), "test-c");
  assert.equal(p.releaseRender(t2), true);
});

test("#710: drainRender resolves immediately when free, and only on release when held", async () => {
  const p = await boot();
  await p.drainRender(); // free — must not hang
  const tok = p.tryAcquireRender("in-flight-frame");
  let drained = false;
  const d = p.drainRender().then(() => {
    drained = true;
  });
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(drained, false, "held — drain must still be pending");
  p.releaseRender(tok);
  await d;
  assert.equal(drained, true);
});

test("#710: setOffline(true) returns a promise that resolves only after the in-flight hold releases", async () => {
  const p = await boot();
  const tok = p.tryAcquireRender("in-flight-frame");
  let drained = false;
  const pr = p.setOffline(true);
  assert.equal(typeof pr?.then, "function", "setOffline returns a thenable");
  assert.equal(p.isOffline(), true, "the offline gate itself flips SYNCHRONOUSLY");
  pr.then(() => {
    drained = true;
  });
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(drained, false, "must not resolve while a frame is in flight");
  p.releaseRender(tok);
  await pr;
  assert.equal(drained, true);
  await p.setOffline(true); // already offline — resolves immediately
  p.setOffline(false);
  assert.equal(p.isOffline(), false);
});

test("#710: beginThumbs/endThumbs ride the lock (owner-tagged, released on end)", async () => {
  const p = await boot();
  await p.beginThumbs();
  assert.equal(p.renderOwner(), "thumbs");
  assert.equal(p.tryAcquireRender("test"), null, "thumb batch excludes others");
  p.endThumbs();
  assert.equal(p.renderOwner(), null);
});

test("#710: `busy` is a mirror — only the lock functions write it", () => {
  // Nine independent `busy = true/false` sites were the defect: any release
  // freed any hold. Post-fix the ONLY assignments live inside
  // tryAcquireRender/releaseRenderToken (plus the declaration).
  assert.equal(
    src.match(/busy = true/g).length,
    1,
    "exactly one `busy = true` (inside tryAcquireRender)",
  );
  assert.equal(
    src.match(/busy = false/g).length,
    2,
    "exactly two `busy = false` (declaration + releaseRenderToken)",
  );
  assert.match(src, /releaseRenderToken\(frameTok\)/, "pump releases by token");
  assert.match(src, /releaseRenderToken\(accumTok\)/, "refine releases by token");
  assert.match(
    src,
    /await acquireRenderExclusive\("still"\)/,
    "stillBlob acquires (drains the pump) instead of stomping",
  );
  assert.match(src, /await acquireRenderExclusive\("still-tiled"\)/);
  assert.match(src, /await acquireRenderExclusive\("capture-frame"\)/);
});

test("#710: setOffline's drain + the band loops' offline aborts are wired", () => {
  assert.match(
    src,
    /return offline && !was \? drainRender\(\) : Promise\.resolve\(\);/,
    "setOffline(true) returns the drain promise",
  );
  // Both banded loops (settle + refine tick) abort on offline AND on the
  // #709 settle-generation channel, so the drain lands within ~one band and
  // a gesture can never be swallowed by the self-restoring quality flag.
  assert.match(
    src,
    /quality !== "full" \|\|\s*offline \|\|\s*settleGen !== frameGen \|\|/,
    "banded settle aborts on offline + settleGen",
  );
  assert.match(
    src,
    /needsDraw \|\|\s*quality !== "full" \|\|\s*offline \|\|\s*settleGen !== tickGen/,
    "banded refine tick aborts on offline + settleGen",
  );
  assert.match(
    src,
    /function bumpInteract\(\) \{\s*quality = "low";\s*settleGen\+\+;/,
    "bumpInteract bumps the generation",
  );
});

// ── #709 finding 2 — settle hot-loop after a fence timeout (source pin: the
// predicate lives mid-pump, unreachable without a GPU) ──────────────────────

test("#709: the coarse-first upgrade predicate excludes settleScaleCap like it excludes governorScale", () => {
  assert.match(
    src,
    /governorScale >= 1 &&[\s\S]{0,900}?settleScaleCap >= 1\s*\n\s*\) \{/,
    "settleScaleCap < 1 must not re-trigger the upgrade settle — the " +
      "post-fence-timeout rAF-cadence settle→upgrade hot-loop",
  );
  // …and the cap RECOVERS after N clean settles instead of persisting for
  // the session (one early watchdog kill no longer means half-res forever).
  assert.match(src, /settleScaleCap = Math\.min\(1, settleScaleCap \* 2\);/);
  assert.match(
    src,
    /function onFenceTimeout\(where\) \{\s*fenceTimeouts\+\+;\s*settleCleanRuns = 0;/,
    "a timeout restarts the clean-run count",
  );
});

// ── #709 finding 3 — measuredTier on the single-dispatch settle path ────────

test("#709: the single-dispatch settle epilogue tags measuredTier (both settle paths agree)", () => {
  const tags = src.match(
    /measuredTier = lastPt \? "pt" : lastDf64 \? "df64" : "f32";/g,
  );
  assert.equal(
    tags?.length,
    2,
    "banded AND single-dispatch epilogues both tag the measurement's tier",
  );
  assert.match(
    src,
    /if \(drewOk && tFull && !settleHung && !renderer\.marchDeferred\?\.\(\)\) \{[\s\S]{0,1200}?measuredTier = lastPt \? "pt" : lastDf64 \? "df64" : "f32";/,
    "the tFull epilogue records the tier alongside lastFullMs",
  );
});

// ── #709 finding 4b — a draw-error frame neither reports drawn nor feeds the
// cost model ────────────────────────────────────────────────────────────────

test('#709: a throwing draw reports skip:"error" and records no settle measurement', () => {
  assert.match(
    src,
    /if \(drewOk\) \{\s*framesDrawn\+\+;[\s\S]{0,200}?setSkip\("drew", framePick\);\s*\} else \{\s*setSkip\("error"\);\s*\}/,
    "framesDrawn/skip:drew only on a completed frame; the catch path says error",
  );
  assert.match(
    src,
    /if \(drewOk && tFull && !settleHung && !renderer\.marchDeferred\?\.\(\)\) \{\s*lastFullMs = dt;/,
    "the cost-model record is gated on drewOk — a 1-5 ms time-to-throw can no " +
      "longer masquerade as the settled cost (the unbanded-giant-dispatch setup)",
  );
});

// ── #709 finding 7 — wall law honors the morph override ─────────────────────

// ── #724 — interactive hot-path perf (source pins: the pump/draw internals
// only a live GPU reaches; the policy-level convergence behavior is tested
// for real in renderpolicy.test.mjs) ────────────────────────────────────────

test("#724: the interactive budget is fed a FULL-RES prediction, decoupled from the just-sized canvas", () => {
  // The oscillator's mechanism was a feedback loop: sizeCanvas had already
  // multiplied the canvas by last frame's q.scale, predictFullMs() read that
  // canvas, and budgetScale applied the candidate scale² a second time.
  assert.match(
    src,
    /predictedFullMs: predictFullMsAtPx\(devicePx\)/,
    "qualityParams feeds the rect-derived devicePx prediction",
  );
  // The px-explicit model must not read canvas state — that was the loop.
  const fn = src.match(/function predictFullMsAtPx\(px\) \{[\s\S]*?\n {2}\}/);
  assert.ok(fn, "predictFullMsAtPx exists");
  assert.ok(
    !/canvas\./.test(fn[0]),
    "predictFullMsAtPx reads no canvas state",
  );
  // …and the unmeasured fallback is FLAT (scaling the boot guess by a canvas
  // ratio would re-import the same feedback).
  assert.match(fn[0], /return UNMEASURED_MS;/);
  // The canvas-px consumers (settle banding, fence timeouts, backpressure)
  // keep their basis via the thin wrapper.
  assert.match(
    src,
    /function predictFullMs\(\) \{\s*return predictFullMsAtPx\(canvas\.width \* canvas\.height\);\s*\}/,
  );
});

test("#724: q.scale rides the renderpolicy ladder — snapped before the snapshot AND in sizeCanvas", () => {
  // Pump: quantized before lastRender records it (lastRender.scale must be
  // exactly the scale the canvas rendered at — the settle cap and the idle
  // upgrade reconstruct full-res cost as lastFullMs / scale²).
  assert.match(
    src,
    /q\.scale = quantizeScale\(q\.scale\);[\s\S]{0,700}?lastRender = \{/,
    "pump snaps q.scale before the diagnostics snapshot",
  );
  // sizeCanvas re-quantizes defensively for any other caller.
  assert.match(
    src,
    /Math\.min\(window\.devicePixelRatio \|\| 1, DPR_CAP\) \* quantizeScale\(scale\)/,
    "sizeCanvas snaps too",
  );
});

test("#724: the settled accum base stands down when refinement cannot run", () => {
  // A measured-heavy formula (liveAccumCap() === 0) settles via renderer.draw
  // — no rgba32float accum allocation, no full-canvas blend — instead of
  // seeding an average that never gets a second sample. Gated on a
  // measurement OF THIS FORMULA so unmeasured first settles keep refining.
  assert.match(
    src,
    /const refineOff =\s*measuredFor === formula && lastFullPx > 0 && liveAccumCap\(\) === 0;/,
    "refineOff requires a measurement of the live formula",
  );
  assert.match(
    src,
    /const wantAccum =\s*quality === "full" &&\s*!autoRotate &&\s*!q\.cheap &&\s*!refineOff &&\s*!!renderer\.drawAccum;/,
    "wantAccum carries the refineOff guard",
  );
  // Both settle shapes must have a non-accum fallthrough for the skip:
  assert.match(
    src,
    /if \(wantAccum\) renderer\.drawAccum\(\{ skipMarch: true \}\);\s*else renderer\.draw\(\{ skipMarch: true \}\);/,
    "banded settle resolves via draw() when accum is off",
  );
  assert.match(
    src,
    /\} else if \(wantAccum\) \{[\s\S]{0,300}?\} else \{\s*renderer\.draw\(\);/,
    "single-dispatch settle falls through to draw() when accum is off",
  );
  // The settled-frame fence (the cost measurement) survives the skip: it is
  // keyed on tFull OR wantAccum, and tFull does not depend on refineOff.
  assert.match(src, /tFull = quality === "full" && !q\.cheap;/);
  assert.match(src, /\} else if \(tFull \|\| wantAccum\) \{/);
});

test("#724: renderThumbTile caches a blankness verdict beside the URL (no app-side re-decode)", () => {
  assert.match(
    src,
    /thumbCacheSet\(key, \{ url, blank: tileBlankVerdict\(\) \}\);/,
    "the verdict is computed at render time from pixels the engine already has",
  );
  assert.match(
    src,
    /const thumbTileBlank = \(p, look, opts\) => \{/,
    "thumbTileBlank is the public read",
  );
  assert.match(src, /\n    thumbTileBlank,/, "exported on the preview object");
  // The verdict must never over-hide: a failed sample (null) reports NOT
  // blank. The pixel rule itself lives in blankverdict.js (node-pinned there);
  // the sampler is shared with the still-export guard below.
  assert.match(
    src,
    /function sampleBlank\(src\) \{\s*try \{[\s\S]*?return classifyBlank\([\s\S]*?\} catch \{\s*return null;\s*\}\s*\}/,
  );
  assert.match(
    src,
    /function tileBlankVerdict\(\) \{[\s\S]*?return sampleBlank\(thumbCanvas\)\?\.uniform \?\? false;\s*\}/,
  );
});

test("beta black-PNG: stillBlob refuses a dead-device / never-presented capture instead of saving it", () => {
  // The ≤4096 still renders into the LIVE canvas (a resize discards the backing
  // store) and toBlob encodes whatever is there. Pin the guard: the device-lost
  // latch is read either side of the capture, the capture is sampled through
  // the shared sampler, all-zero always fails, opaque uniform black fails only
  // beside a GPU signal, and the error names the size + the remedy.
  const body = src.slice(src.indexOf("async function stillBlob("), src.indexOf("async function stillBlobTiled("));
  assert.match(body, /onFence: \(ok\) => \{\s*if \(!ok\) fenceFailed = true;/, "fence timeouts are gathered, not discarded");
  assert.match(body, /if \(deviceLost\) throw failStill\("failed"\);\s*let blob = await new Promise/, "device-lost checked before the capture");
  assert.match(body, /if \(!blob\) throw new Error\("canvas capture returned null"\);\s*if \(deviceLost\) throw failStill\("failed"\);/, "…and after it");
  assert.match(body, /const blank = await sampleBlankBlob\(blob\);/, "the ENCODED capture is decoded and sampled (a 2D read of the WebGPU canvas is all-zero after toBlob)");
  assert.match(src, /async function sampleBlankBlob\(blob\) \{[\s\S]*?createImageBitmap\(blob\)[\s\S]*?return sampleBlank\(bmp\);[\s\S]*?\} catch \{\s*return null;/, "decode failure never blocks a save");
  assert.match(
    body,
    /blank\.allZero \|\|\s*\(blank\.black &&\s*\(deviceLost \|\| fenceFailed \|\| uncapturedErrors > errsBefore\)\)/,
    "all-zero always fails; opaque black only beside a GPU signal (an empty black view still saves)",
  );
  assert.match(body, /`Export at \$\{W\}×\$\{H\} \$\{what\}: \$\{why\} — try a smaller export size`/, "the error names the size and the remedy");
  assert.match(body, /noteDiag\("still-failed", \{/, "the failure lands in the diag ring");
  // The guard is inside the try whose finally restores the live canvas size.
  const guardAt = body.indexOf("const blank = await sampleBlankBlob(blob);");
  const finallyAt = body.indexOf("} finally {\n      canvas.width = prevW;");
  assert.ok(guardAt > 0 && finallyAt > guardAt, "guard runs under the canvas-restoring finally");
});

test("still export: a save larger than the live canvas trims the bundle cache before AND after", () => {
  const body = src.slice(src.indexOf("async function stillBlob("), src.indexOf("async function stillBlobTiled("));
  assert.match(body, /const biggerThanLive = \(prevW, prevH\) => W \* H > prevW \* prevH;/, "keyed on pixel count, not device class");
  assert.match(body, /const n = renderer\.releaseBundles\?\.\(\);/, "optional — the GL tier has no bundle cache");
  assert.match(body, /if \(big\) trimBundles\("before"\);\s*canvas\.width = W;/, "trimmed before the resize");
  assert.match(body, /canvas\.height = prevH;[\s\S]{0,300}?if \(big\) trimBundles\("after"\);\s*releaseRenderToken\(tok\);/, "…and after the restore, still under the finally");
  assert.match(body, /if \(big\) trimBundles\("before-alpha"\);\s*return await stillBlobAlpha/, "the alpha path gets the same room");
});

test("#709: brakeStop/wallHeadroomAt treat a live morph as deep-tier-unavailable", () => {
  assert.match(
    src,
    /const deepTier =\s*!!formula &&\s*!morph &&/,
    "brakeStop: a melt renders the f32 twin, so the hard stop is the f32 one",
  );
  assert.match(
    src,
    /if \(!morph && ptMode !== "off" && ptElig\(formula\)\)/,
    "wallHeadroomAt: pt clause stands down while morph is set",
  );
  assert.match(
    src,
    /!morph && df64Mode !== "off" && df64Eligible\(formula\)/,
    "wallHeadroomAt: df64 clause stands down while morph is set",
  );
});

test("thumb tiles key their warm-up off cheap-frame features (no df64/perturb), and the batch is counted", () => {
  // A tile draws with q.cheap, and writeFrame drops the df64 + perturbation
  // latches on a cheap frame — so the readiness check / warm-up must NOT read
  // the live latches. Deep-zoomed, that read made every "＋ Add a move" tile
  // warm one specialized variant it never drew with (68 compiles per open).
  assert.match(
    src,
    /df64: over && "df64" in over \? over\.df64 : df64Now\(\)/,
    "frameFeatures honours an explicit df64 override (presence-checked)",
  );
  assert.match(
    src,
    /perturb: over && "perturb" in over \? over\.perturb : ptNow\(\)/,
    "…and an explicit perturb override",
  );
  const body = src.slice(src.indexOf("async function renderThumbTile("), src.indexOf("function beginThumbs("));
  const featFn = src.slice(src.indexOf("const thumbTileFeat = "), src.indexOf("async function warmThumbTile("));
  assert.match(
    featFn,
    /frameFeatures\(p, \{\s*coloring: \{ \.\.\.tc, light: policyShadeLight\(\{ cheap: true \}, tc\.light\) \},\s*df64: false,\s*perturb: false,\s*morphF: null,\s*blendModeB: null,\s*planet: false,\s*equirect: false,\s*\}\);/,
    "thumbTileFeat keys off the tile's LOOK (temp) shaded CHEAP like the draw (sreflect off), drops df64/perturb AND matches writeFrame's neutral overrides (planet/equirect/morph/colorBlend) — #933 review round 2",
  );
  assert.match(body, /const tileFeat = \(\) => thumbTileFeat\(p, temp\);/, "renderThumbTile predicts via the shared helper");
  assert.match(body, /!renderer\.marchReadyFor\(tileFeat\(\)\)\) \{\s*const ff = tileFeat\(\);/, "both the check and the warm-up use the tile features");
  assert.doesNotMatch(body, /marchReadyFor\(frameFeatures\(p\)\)/, "the live-latch form is gone");
  assert.match(body, /cheap: true,\s*iterCap,/, "tiles still draw cheap (that is what makes the keying correct)");
  // Telemetry: one `thumbs` diag event per beginThumbs/endThumbs bracket.
  assert.match(src, /function beginThumbs\(\) \{[\s\S]{0,120}?thumbBatchReset\(\);/);
  assert.match(src, /thumbBatchNote\(\);\s*scheduleDraw\(\);\s*\}/, "endThumbs notes the batch before re-arming the pump");
  assert.match(src, /noteDiag\("thumbs", \{\s*tiles: thumbBatch\.tiles,\s*hits: thumbBatch\.hits,\s*compiles: thumbBatch\.compiles,/);
});

test("thumb LITE tier: keyed in the cache, touch-class march budget, finite loose-DE cap", () => {
  assert.match(src, /const thumbKey = \(p, look, opts\) =>\s*JSON\.stringify\(\[[\s\S]{0,400}?!!opts\?\.lite,/, "lite is part of the cache key");
  assert.match(src, /const thumbTileCached = \(p, look, opts\) =>\s*thumbCacheGet\(thumbKey\(p, look, opts\)\)/);
  assert.match(src, /const thumbTileBlank = \(p, look, opts\) => \{\s*const hit = thumbCacheGet\(thumbKey\(p, look, opts\)\);/);
  const body = src.slice(src.indexOf("async function renderThumbTile("), src.indexOf("function beginThumbs("));
  assert.match(body, /const lite = !!opts\?\.lite;/);
  assert.match(body, /\.\.\.\(lite \? \{ dprCap: 1 \} : \{\}\),/, "lite = the touch-class settled budget (140/220 steps)");
  assert.match(body, /hybridLooseDE\(p\)\s*\? lite\s*\? LITE_LOOSE_ITER_CAP\s*: Infinity\s*: 12;/, "a loose base gets a finite cap on lite, Infinity otherwise");
  assert.match(src, /const LITE_LOOSE_ITER_CAP = 24;/);
});

// ── #910 item 4 — prefer the specialized march variant over the general one
// on a slow GPU (docs/rca/rca-issue-910-windows-compile-freeze.md §4.3 step 2)
// SOURCE PINS ONLY: makeCanvas() above has no getContext, so createRenderer()
// throws before ever reaching the WebGPU path and preview falls into the
// GL/ASCII catch (§5.3 step 0's own finding) — a behavioral boot test needs
// the present-path device surface (ctx.configure, createBindGroupLayout,
// createPipelineLayout, samplers, …) that item 5's time-boxed spike is
// explicitly scoped to build. Building that here would be doing item 5's
// work; the seam is pinned at the source-text level instead, same as every
// other GPU-only pump internal in this file.

test("#910 item 4 / W7-4a: the boot-race condition carries !preferSpecialized AND the bootRacePolicy verdict", () => {
  // W7-4a: the tier-only predicate (shouldRaceGeneralAtBoot(capability?.tier))
  // became `bootPolicy.race` — bootRacePolicy(tier, host)'s answer, false on
  // a Windows + WebGPU host for every tier. The !preferSpecialized term stays:
  // a persisted gate or ?slowgpu=1 never races, whatever the host.
  assert.match(
    src,
    /!browseMode &&\s*!preferSpecialized &&\s*renderer\.prewarmGeneralFor &&\s*bootPolicy\.race\s*\)/,
    "a preferSpecialized boot (persisted gate or ?slowgpu=1) never races the general at boot, and the race itself is bootRacePolicy's call",
  );
  assert.doesNotMatch(
    src,
    /shouldRaceGeneralAtBoot\(capability\?\.tier\)/,
    "the pump no longer consults the tier-only predicate directly",
  );
});

test("#910 item 4: opts.preferSpecialized seeds the initial state, read before the boot race", () => {
  assert.match(
    src,
    /let preferSpecialized = !!opts\.preferSpecialized;/,
    "the option is read at construction time, not inside a later method",
  );
  const optsIdx = src.indexOf("let preferSpecialized = !!opts.preferSpecialized;");
  const raceIdx = src.indexOf("renderer.prewarmGeneralFor &&\n        bootPolicy.race");
  assert.ok(
    optsIdx > 0 && raceIdx > optsIdx,
    "opts.preferSpecialized is read BEFORE the boot race runs",
  );
});

test("#910 item 4 / W7-4a: setSlowGpu forwards to the renderer's setPreferSpecialized, and the preview's own flag follows it BOTH ways (never stale) — under R61' (slowGpu || hostSpecialized)", () => {
  assert.match(
    src,
    /setSlowGpu\(flag\) \{\s*slowGpu = !!flag;[\s\S]{0,300}?renderer\?\.setSlowGpu\?\.\(slowGpu \|\| hostSpecialized\);[\s\S]{0,900}?bootSeed = false;[^\n]*\n\s*preferSpecialized = slowGpu \|\| hostSpecialized;\s*renderer\?\.setPreferSpecialized\?\.\(preferSpecialized\);/,
    "setSlowGpu(flag) drives both the renderer's warm-queue gate and the shader-selection flag from one call, symmetrically (opus review #1 finding 8), with the host rule's half OR'd into BOTH (W7-4a, PR #1001 finding 1)",
  );
  // pushRendererState hands the renderer the same OR'd queue flag (R63).
  assert.match(
    src,
    /function pushRendererState\(r\) \{[\s\S]{0,900}?r\.setSlowGpu\?\.\(slowGpu \|\| hostSpecialized\);\s*r\.setPreferSpecialized\?\.\(preferSpecialized\);/,
  );
});

test("W7-4a: the slow-GPU gate's OTHER effects stay tied to slowGpu alone — the thumb skip and the renderer's serial warm queue never read the host rule", () => {
  // Owner Q12: the host rule switches on specialized-first browse ONLY. No
  // placeholder thumbnails, no serial queue, no stamp — those are the
  // measured slow flag's. The skip in renderThumbTile reads `slowGpu`, not
  // preferSpecialized / hostSpecialized; same for renderer.js's queue gate.
  assert.match(
    src,
    /const gated = slowGpu;\s*if \(gated && !opts\?\.userRequested\) \{\s*thumbBatch\.skippedSlow\+\+;\s*return null;\s*\}/,
    "the cold-tile skip is gated by slowGpu (#1000's userRequested exemption included)",
  );
  const thumbBody = src.slice(
    src.indexOf("async function renderThumbTile("),
    src.indexOf("thumbBatch.compiles++"),
  );
  assert.doesNotMatch(
    thumbBody.replace(/\/\/[^\n]*/g, ""), // code only — #1000's comments name preferSpecialized in prose
    /preferSpecialized|hostSpecialized|bootPolicy/,
  );
  // warmThumbTile (every tile surface's pre-await) compiles OUTSIDE the hold
  // under the gate (user-requested only) AND under the host rule (every cold
  // tile, background ones non-urgent) — PR #1001 round 2; only off both does
  // it answer "true at once" and leave the warm to renderThumbTile.
  assert.match(
    src,
    /function thumbTileNeedsWarm\(p, look, opts\) \{[\s\S]{0,500}?const user = opts\?\.userRequested !== false;\s*if \(slowGpu\) return user;[^\n]*\n\s*return hostSpecialized;\s*\}/,
  );
  assert.match(
    src,
    /async function warmThumbTile\(p, look, opts\) \{\s*if \(deviceLost \|\| recovering\) return false;\s*if \(!thumbTileNeedsWarm\(p, look, opts\)\) return true;[\s\S]{0,300}?const w = renderer\.prewarmMarchFor\(thumbTileFeat\(p, temp\), \{ urgent: user \}\);/,
  );
  // …and renderThumbTile's UNGATED branch guards the serial queue (PR #1001
  // round 2): a userRequested tile warms urgently, and a warm that left the
  // variant cold under the host rule returns a placeholder — never the sync build.
  assert.match(
    src,
    /const urgentOpt = opts\?\.userRequested \? \{ urgent: true \} : undefined;[\s\S]{0,400}?if \(hostSpecialized && !renderer\.marchReadyFor\(tileFeat\(\)\)\) \{[\s\S]{0,200}?return null;/,
  );
  const rsrc = readFileSync(
    fileURLToPath(new URL("./renderer.js", import.meta.url)),
    "utf8",
  );
  assert.match(rsrc, /if \(!slowGpu\) return warmStart\(key, run\);/, "the serial warm queue is gated by slowGpu");
  // And every site that derives preferSpecialized spells R61' the same way.
  assert.match(src, /preferSpecialized = slowGpu \|\| hostSpecialized \|\| bootSeed;/, "applyBootPolicy");
  assert.match(src, /preferSpecialized = slowGpu \|\| hostSpecialized;/, "setSlowGpu");
  assert.match(src, /if \(slowGpu \|\| hostSpecialized\) preferSpecialized = true;/, "recoverDevice");
});

// ── #910 item 5 — device-loss recovery: BEHAVIORAL on the stub GPU ───────────
// The step-0 spike (docs/rca/rca-issue-910-windows-compile-freeze.md §5.3
// step 0) found the drawing pump needs only: canvas.getContext("webgpu") →
// { configure(){}, getCurrentTexture: () => ({ createView }) }, clientWidth/
// clientHeight/style on the canvas, and the GPUShaderStage enum beside the
// usage enums rendererdiag.test.mjs already stubs. With that, createPreview
// boots the REAL WebGPU pump in Node against core/__fixtures__/stubgpu.mjs
// and frames ADVANCE — so (a)–(f) below are behavioral, and the source pins
// at the end only guard the orderings a stub cannot observe.
stubGlobal("GPUBufferUsage", {
  STORAGE: 128,
  COPY_DST: 8,
  COPY_SRC: 4,
  UNIFORM: 64,
  MAP_READ: 1,
});
stubGlobal("GPUTextureUsage", {
  COPY_DST: 2,
  TEXTURE_BINDING: 4,
  RENDER_ATTACHMENT: 16,
  COPY_SRC: 1,
});
stubGlobal("GPUMapMode", { READ: 1 });
stubGlobal("GPUShaderStage", { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 });
const { stubGpu } = await import("./__fixtures__/stubgpu.mjs");
const { DEVICE_RECOVER_ATTACH_MS } = await import("./renderpolicy.js");
const { mock } = await import("node:test");

const makeGpuCanvas = () => {
  const ctx = {
    configure() {},
    getCurrentTexture: () => ({ createView: () => ({}) }),
  };
  const c = {
    width: 300,
    height: 150,
    clientWidth: 300,
    clientHeight: 150,
    style: {},
    addEventListener: () => {},
    getBoundingClientRect: () => ({ width: 300, height: 150, left: 0, top: 0 }),
    getContext: (kind) => (kind === "webgpu" ? ctx : null),
  };
  ctx.canvas = c;
  return c;
};
const tick = (ms = 10) => new Promise((r) => setTimeout(r, ms));
const microtasks = () => new Promise((r) => setImmediate(r));
const until = async (pred, ms = 4000) => {
  const t0 = Date.now();
  while (!pred()) {
    if (Date.now() - t0 > ms) return false;
    await tick();
  }
  return true;
};
// A provider whose requestDevice can be HELD: lets a test observe the latched
// state mid-recovery, and drives (f)'s never-resolving attach.
function gatedGpu(s) {
  let held = false;
  let release = null;
  const gpu = {
    ...s.gpu,
    requestAdapter: async () => {
      const a = await s.gpu.requestAdapter();
      if (!a) return a;
      return {
        ...a,
        requestDevice: async () => {
          if (held) await new Promise((r) => (release = r));
          return a.requestDevice();
        },
      };
    },
  };
  return {
    gpu,
    hold() {
      held = true;
    },
    release() {
      held = false;
      release?.();
    },
  };
}
// Every GPU-booted preview keeps a live pump (accum refinement re-arms rAF)
// until it is parked; the file's after() then deletes the rAF stub, so the
// last test below quiesces them all (setOffline gates scheduleDraw).
const booted = [];
async function bootGpu(gpu, extra = {}) {
  const events = [];
  const p = await createPreview(makeGpuCanvas(), {
    gpu,
    onGpuTrouble: (k, d) => events.push({ k, d }),
    onGpuDead: (r) => events.push({ k: "dead", r }),
    // W7-4a — pin the host so the suite reads the same on a Windows dev box
    // (Node's navigator.platform is "Win32" there, and the host rule would
    // otherwise switch the boot race off under every test below), and opt
    // into the rule the way the flagship does. The W7-4a tests override both
    // per case.
    host: { os: "linux" },
    hostRule: true,
    ...extra,
  });
  booted.push(p);
  assert.equal(p.backend, "webgpu", "the stub boots the WebGPU tier");
  p.setFormula(bulb());
  assert.ok(await until(() => p.renderInfo().frames >= 1), "the pump draws on the stub");
  return { p, events };
}
const kinds = (p) => (p.getDiag()?.events ?? []).map((e) => e.kind);

// ── #463 round 2 (behavioral half — see the source pin near the #709 tests
// above for why it's split) — a live orbit-glide must not survive a frameTo
// snap ─────────────────────────────────────────────────────────────────────
// Genuinely needs the WebGPU stub, not the plain backend:"none" harness this
// file's other camera-only tests use: glide only advances inside pump(), and
// scheduleDraw's very first line is `if (!hasGPU || offline || deviceLost)
// return` — under backend:"none", hasGPU is false, so pump() NEVER runs, no
// matter how long a test awaits. (Confirmed empirically while writing this:
// a first draft on the plain harness passed with the #463 fix removed too —
// a false pass for exactly the reason CLAUDE.md's #528 lesson warns about.)
// The stub GPU boots a real hasGPU=true pump (frames provably advance, #910
// item 5's own comment above), so a scheduled draw's glide branch actually
// runs.
test("#463: a live flick-glide does not survive a frameTo snap into the next pump tick", async () => {
  const s = stubGpu("resolve");
  const canvas = makeGpuCanvas();
  const listeners = {};
  canvas.addEventListener = (name, fn) => {
    (listeners[name] ||= []).push(fn);
  };
  canvas.setPointerCapture = () => {};
  canvas.releasePointerCapture = () => {};
  const fire = (name, ev) => (listeners[name] || []).forEach((fn) => fn(ev));

  const p = await createPreview(canvas, { gpu: s.gpu });
  booted.push(p);
  assert.equal(p.hasGPU, true);
  p.setFormula(bulb());
  assert.ok(await until(() => p.renderInfo().frames >= 1), "boots and draws for real");

  // A flick: several fast, large pointermoves — well past GLIDE_MIN_SPEED =
  // 30 °/s (core/gestures.js) even on the first sample, since the velocity
  // tracker primes directly off the first push — then an ABRUPT release with
  // no decelerating tail move. That shape is exactly what core/preview.js's
  // pointerup turns into a `glide`.
  let t = Date.now();
  fire("pointerdown", {
    pointerId: 1,
    clientX: 150,
    clientY: 75,
    buttons: 1,
    timeStamp: t,
  });
  for (let i = 1; i <= 5; i++) {
    t += 5;
    fire("pointermove", {
      pointerId: 1,
      clientX: 150 + i * 30,
      clientY: 75,
      buttons: 1,
      timeStamp: t,
    });
  }
  fire("pointerup", { pointerId: 1, timeStamp: t });

  // Sanity check first: an UNTOUCHED flick keeps coasting on its own — if it
  // didn't (e.g. GLIDE_MIN_SPEED or the sensitivity constant ever changes),
  // the #463 assertion below would pass VACUOUSLY, with nothing live for
  // frameTo to have cancelled.
  const justAfterFlick = p.camObj();
  assert.ok(
    await until(() => p.camObj().yawDeg !== justAfterFlick.yawDeg, 500),
    "an untouched flick keeps coasting — the harness genuinely arms glide",
  );

  // The #463 case itself: a camera load (tesselava's Top button, in spirit)
  // lands WHILE that coast is still decaying.
  p.frameTo({ yawDeg: 0, pitchDeg: 10, dist: 24, fovDeg: 42, target: [0, 0, 0] });
  const snapped = p.camObj();
  assert.equal(snapped.pitchDeg, 10, "frameTo writes the exact snap synchronously");
  assert.equal(snapped.yawDeg, 0);

  // Give every later pump tick a chance to perturb it — glide decays to its
  // `stop` threshold within a few hundred ms at tau=180ms.
  await tick(300);
  const settled = p.camObj();
  assert.equal(
    settled.pitchDeg,
    10,
    "a live coast must not walk the snap off its exact pose on a later pump tick",
  );
  assert.equal(settled.yawDeg, 0, "yaw likewise survives — the coast carried yaw too");
});

// ── #932 — WebGL2 context-loss / per-formula-compile-fault fixtures ────────
// Reuses the shared recording GL mock (glbulkparity.test.mjs's dependency) —
// it already implements the full live-draw surface (link, applyUniforms,
// drawArrays) createRendererGL touches on every pumped frame, so a preview
// booted onto it draws real frames the same way the GPU stub does above.
const { makeRecordingGL } = await import("./__fixtures__/glmock.mjs");
const box = () => clone(PRESETS.find((f) => f.name === "Mandelbox"));
function makeGlCanvas() {
  const { canvas, gl } = makeRecordingGL();
  const listeners = {};
  canvas.addEventListener = (name, fn) => {
    (listeners[name] ||= []).push(fn);
  };
  canvas.clientWidth = 300;
  canvas.clientHeight = 150;
  canvas.style = {};
  canvas.getBoundingClientRect = () => ({ width: 300, height: 150, left: 0, top: 0 });
  const fire = (name, ev = {}) => (listeners[name] || []).forEach((fn) => fn(ev));
  // A per-shader fail switch layered on the recording mock's own compile
  // (which always succeeds): the #932 formula-fault tests need ONE specific
  // link to fail without disturbing an earlier good one.
  const state = { failFrag: false };
  const rawCompile = gl.compileShader;
  gl.compileShader = (sh) => {
    rawCompile(sh);
    if (sh.type === gl.FRAGMENT_SHADER && state.failFrag) sh.ok = false;
  };
  return { canvas, fire, state };
}
async function bootGl(fixture, extra = {}) {
  const events = [];
  const p = await createPreview(fixture.canvas, {
    backend: "webgl2",
    onGpuTrouble: (k, d) => events.push({ k, d }),
    onGpuDead: (r) => events.push({ k: "dead", r }),
    ...extra,
  });
  booted.push(p);
  assert.equal(p.backend, "webgl2", "forced backend attaches the GL tier");
  p.setFormula(bulb());
  assert.ok(await until(() => p.renderInfo().frames >= 1), "the pump draws on the GL mock");
  return { p, events };
}

test("#910 item 5 (a): a lost device is re-created in place — the latch holds through the attach, clears when the fresh device lands, and frames advance", async () => {
  const s = stubGpu("resolve");
  const g = gatedGpu(s);
  const recovered = [];
  const { p, events } = await bootGpu(g.gpu, {
    onGpuRecovered: (n) => recovered.push(n),
  });
  assert.equal(s.devices.length, 1);
  g.hold();
  s.devices[0].resolveLost(
    "unknown",
    "A valid external Instance reference no longer exists.",
  );
  await microtasks();
  const mid = p.renderInfo();
  assert.equal(mid.deviceLost, true, "latched before the classifier — the pump must not submit");
  assert.equal(mid.recovering, true);
  assert.equal(s.devices.length, 1, "requestDevice is held — no fresh device yet");
  assert.equal(recovered.length, 0, "not announced before the attach resolves");
  g.release();
  assert.ok(await until(() => !p.renderInfo().deviceLost), "deviceLost clears once attachWebGPU() resolves");
  assert.equal(s.devices.length, 2, "the fixture minted a fresh device for the recovery");
  assert.deepEqual(recovered, [1], "onGpuRecovered(attempt) fired once, attempt 1");
  const ri = p.renderInfo();
  assert.equal(ri.recoveries, 1);
  assert.equal(ri.recovering, false);
  assert.equal(ri.settleScaleCap, 0.5, "the recovered device's first settle is capped cheap");
  assert.equal(p.hasGPU, true, "no demotion");
  const f1 = ri.frames;
  assert.ok(await until(() => p.renderInfo().frames > f1), "frames advance on the new device");
  const k = kinds(p);
  assert.ok(k.includes("device-recovered"), `device-recovered recorded, got ${JSON.stringify(k)}`);
  assert.ok(!k.includes("device-lost-fallback"), "no demotion event");
  const rec = p.getDiag().events.find((e) => e.kind === "device-recovered");
  assert.equal(rec.detail.attempt, 1);
  assert.equal(rec.detail.reason, "unknown");
  assert.ok(Array.isArray(rec.detail.inFlightCompiles), "carries the compiles parked at the loss");
  assert.ok(Array.isArray(rec.detail.prevCompiles), "carries the old ring's compile tail");
  assert.ok(events.some((e) => e.k === "device-lost"), "the app saw the loss");
  assert.ok(events.some((e) => e.k === "device-recovered"), "…and the recovery");
  assert.ok(!events.some((e) => e.k === "dead"), "onGpuDead never fired");
});

test("#910 item 5 (b): the generation guard — a late event from the OLD device after the swap never reaches the latch", async () => {
  const s = stubGpu("resolve");
  const { p, events } = await bootGpu(s.gpu);
  // Keep the old device's `lost` UNRESOLVED through the swap: its destroy()
  // is made a no-op, and the loss is synthesized through the seam instead
  // (exactly the ?losedevice path). Then, after recovery, fire the old
  // device's lost with a NON-"destroyed" reason — the strongest straggler:
  // without the guard this would latch deviceLost and, at recoveries=1 with
  // ~0 s spacing, DEMOTE the recovered session.
  s.devices[0].destroy = () => {};
  assert.equal(p.simulateDeviceLoss(), true);
  assert.ok(await until(() => !p.renderInfo().deviceLost && s.devices.length === 2));
  assert.equal(p.renderInfo().recoveries, 1);
  s.devices[0].resolveLost("unknown", "straggler from the old device");
  await microtasks();
  await tick(30);
  assert.equal(p.renderInfo().deviceLost, false, "the old device's event is ignored");
  assert.equal(p.hasGPU, true);
  assert.equal(p.renderInfo().recoveries, 1, "no second recovery either");
  assert.ok(!events.some((e) => e.k === "dead"));
  assert.ok(!kinds(p).includes("device-lost-fallback"));
  // And the genuine "destroyed" shape — fired by dispose() on a device whose
  // lost is still pending — lands the same way.
  const s2 = stubGpu("resolve");
  const { p: p2 } = await bootGpu(s2.gpu);
  const rawDestroy = s2.devices[0].destroy;
  let lateDestroy = null;
  s2.devices[0].destroy = () => {
    lateDestroy = rawDestroy; // defer the "destroyed" resolution past the swap
  };
  assert.equal(p2.simulateDeviceLoss(), true);
  assert.ok(await until(() => !p2.renderInfo().deviceLost && s2.devices.length === 2));
  lateDestroy();
  await microtasks();
  assert.equal(p2.renderInfo().deviceLost, false, "'destroyed' from the old device after the swap is ignored");
});

test("#910 item 5 (c): an interactive fence parked before the loss settles after recovery → inFlight drains to 0, never negative (no inFlight reset)", async () => {
  const s = stubGpu("resolve");
  const { p } = await bootGpu(s.gpu);
  // Park every fence the OLD device hands out from here on (boot's settle
  // fences already resolved). Auto-rotate is continuous motion → every frame
  // is the interactive tier, which carries the counted-but-unawaited fence
  // (inFlight++) and never a settle fence that would hold the render lock.
  const parked = [];
  s.devices[0].queue.onSubmittedWorkDone = () =>
    new Promise((_res, rej) => parked.push(rej));
  p.setAutoRotate(true);
  assert.ok(await until(() => p.renderInfo().inFlight >= 1), "an interactive fence is parked");
  const held = p.renderInfo().inFlight;
  assert.ok(held >= 1 && parked.length >= held);
  s.devices[0].resolveLost("unknown", "");
  assert.ok(await until(() => !p.renderInfo().deviceLost && s.devices.length === 2), "recovered");
  assert.equal(p.renderInfo().inFlight, held, "NOT reset by the recovery — the old fences still own their decrements");
  for (const rej of parked) rej(new Error("device lost"));
  await microtasks();
  assert.equal(p.renderInfo().inFlight, 0, "each old fence's done() decremented exactly once");
  const f = p.renderInfo().frames;
  assert.ok(await until(() => p.renderInfo().frames > f), "the backpressure gate is open again");
  assert.ok(p.renderInfo().inFlight >= 0, "never negative");
  p.setAutoRotate(false);
});

test("#910 item 5 (d): a loss under an export (offline) is DEFERRED — no dispose until setOffline(false), then the recovery runs", async () => {
  const s = stubGpu("resolve");
  let destroys = 0;
  const raw = s.devices[0].destroy;
  s.devices[0].destroy = () => {
    destroys++;
    raw();
  };
  const { p, events } = await bootGpu(s.gpu);
  await p.setOffline(true);
  s.devices[0].resolveLost("unknown", "mid-export");
  await microtasks();
  await tick(30);
  assert.equal(p.renderInfo().deviceLost, true, "latched — the export's own deviceLost checks keep working");
  assert.equal(destroys, 0, "no dispose() while offline");
  assert.equal(s.devices.length, 1, "no attach while offline");
  assert.equal(p.renderInfo().recovering, false);
  assert.ok(!events.some((e) => e.k === "dead"), "not demoted either");
  p.setOffline(false);
  assert.ok(await until(() => !p.renderInfo().deviceLost), "the parked recovery runs when the export lets go");
  assert.ok(destroys >= 1, "the old device was disposed");
  assert.equal(s.devices.length, 2);
  assert.equal(p.renderInfo().recoveries, 1);
  assert.ok(kinds(p).includes("device-recovered"));
});

test("#910 item 5 (e): requestAdapter → null on the re-request → device-lost-fallback recorded and the ASCII demotion path taken", async () => {
  const s = stubGpu("resolve");
  const gpu = { ...s.gpu };
  const { p, events } = await bootGpu(gpu);
  gpu.requestAdapter = async () => null; // Chrome refused a new adapter
  s.devices[0].resolveLost("unknown", "GPU connection lost");
  assert.ok(await until(() => events.some((e) => e.k === "dead")), "onGpuDead fired");
  const dead = events.find((e) => e.k === "dead");
  assert.match(dead.r, /^device-lost: unknown — GPU connection lost \(no adapter\)$/);
  assert.equal(p.hasGPU, false, "hasGPU dropped — scheduleDraw no-ops");
  assert.equal(p.renderInfo().deviceLost, true, "the latch stays up on a demote");
  assert.equal(p.renderInfo().recoveries, 0, "a failed attach is not a recovery");
  assert.ok(kinds(p).includes("device-lost-fallback"));
  assert.equal(s.devices.length, 1, "no device was minted");
});

test("#910 item 5 (f): a requestDevice that never resolves → demotion after DEVICE_RECOVER_ATTACH_MS (fake timer)", async () => {
  const s = stubGpu("resolve");
  const g = gatedGpu(s);
  const { p, events } = await bootGpu(g.gpu);
  g.hold(); // never released
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    s.devices[0].resolveLost("unknown", "");
    await microtasks();
    await microtasks();
    assert.equal(p.renderInfo().deviceLost, true);
    assert.equal(p.renderInfo().recovering, true, "the attach is in flight");
    mock.timers.tick(DEVICE_RECOVER_ATTACH_MS - 1);
    await microtasks();
    assert.ok(!events.some((e) => e.k === "dead"), "still waiting one ms short of the budget");
    mock.timers.tick(2);
    await microtasks();
    await microtasks();
    assert.ok(events.some((e) => e.k === "dead"), "demoted once the attach budget is exceeded");
    const dead = events.find((e) => e.k === "dead");
    assert.match(dead.r, /\(no adapter\)$/);
    assert.equal(p.hasGPU, false);
    assert.equal(p.renderInfo().recovering, false);
    assert.equal(p.renderInfo().recoveries, 0);
    assert.ok(kinds(p).includes("device-lost-fallback"));
  } finally {
    mock.timers.reset();
  }
});

test("#910 item 5: bounded — an immediate second loss after a recovery demotes (today's path), with the spacing in the reason", async () => {
  const s = stubGpu("resolve");
  const { p, events } = await bootGpu(s.gpu);
  s.devices[0].resolveLost("unknown", "");
  assert.ok(await until(() => !p.renderInfo().deviceLost && s.devices.length === 2));
  // The seam's second lose(): synthesize on the recovered device.
  assert.equal(p.simulateDeviceLoss(), true);
  await microtasks();
  assert.equal(p.renderInfo().deviceLost, true);
  assert.equal(p.hasGPU, false);
  const dead = events.find((e) => e.k === "dead");
  assert.ok(dead, "onGpuDead fired");
  assert.match(dead.r, /^device-lost: unknown — simulated \(\?losedevice\) \(\d+ s after recovery\)$/);
  assert.ok(kinds(p).includes("device-lost-fallback"));
  assert.equal(p.simulateDeviceLoss(), false, "off the GPU tier the seam reports false");
});

test("#910 item 5: pushRendererState hands a recovered renderer BOTH flags back, and preferSpecialized is never set without the gate", async () => {
  // Gated box: slowGpu was pushed before the loss → the fresh renderer must
  // come up gated AND specialized-first (R63).
  const s = stubGpu("resolve");
  const { p } = await bootGpu(s.gpu);
  p.setSlowGpu(true);
  s.devices[0].resolveLost("unknown", "");
  assert.ok(await until(() => !p.renderInfo().deviceLost && s.devices.length === 2));
  assert.equal(p.slowGpu, true);
  // Ungated box: neither flag moves (R76) — the rebuild is one general
  // recompile, the same as boot.
  const s2 = stubGpu("resolve");
  const { p: p2 } = await bootGpu(s2.gpu);
  s2.devices[0].resolveLost("unknown", "");
  assert.ok(await until(() => !p2.renderInfo().deviceLost && s2.devices.length === 2));
  assert.equal(p2.slowGpu, false);
  // The renderer-side truth for both, pinned at the source: the recovery
  // writes preferSpecialized ONLY under `if (slowGpu || hostSpecialized)`
  // (R61 with W7-4a's one stated exception, the host rule), then re-pushes.
  const body = src.slice(
    src.indexOf("async function recoverDevice("),
    src.indexOf("// Renderer fallback ladder"),
  );
  assert.match(body, /if \(slowGpu \|\| hostSpecialized\) preferSpecialized = true;\s*\n\s*pushRendererState\(renderer\);/);
  assert.doesNotMatch(body.replace(/if \(slowGpu \|\| hostSpecialized\) preferSpecialized = true;/, ""), /preferSpecialized = true/);
});

// ── W7-4a (docs/planning/WINDOWS_COMPILE_1_7.md §4.2, owner Q1/Q12) — the
// host rule, BEHAVIORAL on the stub GPU. The stub adapter ("stub"/"t")
// classifies `medium`, so off the rule the boot hero RACES the general
// (`general:g…` in the compile ring) — which is the control that proves the
// harness can see a race at all. Field evidence this pins (a Windows laptop,
// AMD RDNA3 iGPU, beta 266bee95, two cold runs): boot kicked the hero prewarm
// (4.3 s / 5.1 s) and general:g0 concurrently; the general took 50.8 s /
// 62.6 s; the user's first gallery pick started only when it finished and
// then took 8.7 s / 9.0 s — ~60 s to the first picture of their choosing.
const compileNames = (p) => (p.getDiag()?.compiles ?? []).map((c) => c.name);
const hasGeneral = (p) => compileNames(p).some((n) => n.startsWith("general:"));
// A browse pick: a second FLAT preset, whose general variant is exactly what
// a non-rule session would compile here (prewarmGeneralFor → general:g…).
async function pick(p, f) {
  const before = compileNames(p).length;
  const frames = p.renderInfo().frames;
  p.setFormula(f);
  assert.ok(
    await until(() => compileNames(p).length > before && p.renderInfo().frames > frames),
    "the pick compiled something and the pump drew again",
  );
  return compileNames(p).slice(before);
}

test("W7-4a control: off the rule (Linux/Mac host, medium tier) the boot hero still races the general — the harness sees the race", async () => {
  const s = stubGpu("resolve");
  const { p } = await bootGpu(s.gpu, { host: { os: "mac" } });
  assert.ok(await until(() => hasGeneral(p)), "general:g… raced at boot");
  const cap = p.getCapability();
  assert.equal(cap.host, "mac");
  assert.deepEqual(cap.boot, { race: true, browse: "general", reason: "tier" });
  assert.equal(p.browseStrategy, "general");
  assert.equal(p.slowGpu, false);
  // PR #1001 finding 4: the verdict is NOT a diag note (noteDiag is the
  // trouble channel — it would flag every healthy boot). getCapability() is
  // the read the app's `render: boot=…` line uses.
  assert.equal((p.getDiag()?.events ?? []).some((e) => e.kind === "boot-policy"), false);
});

test("W7-4a: the host rule is OPT-IN — without `hostRule` a Windows + WebGPU host keeps the exact pre-PR verdict (raw-engine consumers unchanged)", async () => {
  // formula-creator, the games, tesselava and the demo never pass hostRule
  // (and never get the app's latch): their boot races by tier and browses
  // general, on every host, exactly as before this PR.
  const s = stubGpu("resolve");
  const { p } = await bootGpu(s.gpu, { host: { os: "windows" }, hostRule: undefined });
  assert.ok(await until(() => hasGeneral(p)), "the tier race runs on Windows without the opt-in");
  assert.equal(p.getCapability().host, "windows", "the host is still recorded for triage");
  assert.deepEqual(p.getCapability().boot, { race: true, browse: "general", reason: "tier" });
  assert.equal(p.browseStrategy, "general");
  assert.equal(p.slowGpu, false);
});

test("W7-4a: Windows + WebGPU — no general at boot, the first browse pick compiles its SPECIALIZED variant right away, no stamp-side effects", async () => {
  const s = stubGpu("resolve");
  const { p, events } = await bootGpu(s.gpu, { host: { os: "windows" } });
  // Boot: the hero's specialized compile only.
  await tick(30); // give a would-be race every chance to appear
  assert.equal(hasGeneral(p), false, `no general:g… at boot — compiles: ${compileNames(p).join(", ")}`);
  assert.ok(compileNames(p).some((n) => n.startsWith("prewarm:")), "the hero's specialized variant compiled");
  const cap = p.getCapability();
  assert.equal(cap.host, "windows");
  assert.equal(cap.tier, "medium", "classifyTier's verdict is untouched by the host rule (beacon)");
  assert.deepEqual(cap.boot, { race: false, browse: "specialized", reason: "host-rule" });
  // Not a trouble event (PR #1001 finding 4): a healthy boot stays quiet.
  assert.equal(events.some((e) => e.k === "boot-policy"), false);
  // Session-only specialized-first browse — WITHOUT the gate (owner Q12).
  assert.equal(p.browseStrategy, "specialized");
  assert.equal(p.slowGpu, false, "the thumb gate / serial queue / stamp side stays off");
  // The first pick: specialized, immediately, and still no general.
  const picked = await pick(p, box());
  assert.ok(picked.length >= 1 && picked.every((n) => n.startsWith("prewarm:")), `pick compiled specialized only: ${picked.join(", ")}`);
  assert.equal(hasGeneral(p), false, "no general:g… after browsing either");
});

test("W7-4a: ?slowgpu=0 (browseStrategy 'general') pins the BROWSE half only — general browse, ungated, and on Windows the boot race stays OFF", async () => {
  // PR #1001 finding 2: the pin must not bring the 51–63 s general race back
  // — `race` is always bootRacePolicy's own verdict. The general is compiled
  // later, by the first browse pick, not raced at boot.
  const s = stubGpu("resolve");
  const { p } = await bootGpu(s.gpu, { host: { os: "windows" }, browseStrategy: "general" });
  await tick(30);
  assert.equal(hasGeneral(p), false, "no general:g… raced at boot under the pin");
  assert.deepEqual(p.getCapability().boot, { race: false, browse: "general", reason: "pinned" });
  assert.equal(p.browseStrategy, "general");
  assert.equal(p.slowGpu, false);
  // General browse: the first pick compiles the general (the pre-rule browse).
  const picked = await pick(p, box());
  assert.ok(picked.some((n) => n.startsWith("general:")), `the pick browsed general: ${picked.join(", ")}`);
  // Off Windows the same pin leaves the tier race in place.
  const s2 = stubGpu("resolve");
  const { p: p2 } = await bootGpu(s2.gpu, { host: { os: "linux" }, browseStrategy: "general" });
  assert.ok(await until(() => hasGeneral(p2)), "tier race on a non-Windows host");
  assert.deepEqual(p2.getCapability().boot, { race: true, browse: "general", reason: "pinned" });
});

test("W7-4a: ?slowgpu=1 (preferSpecialized seed + setSlowGpu(true)) is forced-on on ANY host — and the seed survives the host rule resolving at boot", async () => {
  // A stamped / forced Mac: the seed used to be the only thing keeping the
  // boot race off until the app's latch attached. applyBootPolicy re-derives
  // preferSpecialized when the capability lands — it must keep the seed.
  const s = stubGpu("resolve");
  const { p } = await bootGpu(s.gpu, { host: { os: "mac" }, preferSpecialized: true });
  await tick(30);
  assert.equal(hasGeneral(p), false, "a seeded boot never races, host rule or not");
  assert.equal(p.browseStrategy, "specialized");
  p.setSlowGpu(true); // the latch's attach() push
  assert.equal(p.slowGpu, true);
  assert.equal(p.browseStrategy, "specialized");
  // The same on Windows: gate on, specialized, no general.
  const s2 = stubGpu("resolve");
  const { p: p2 } = await bootGpu(s2.gpu, { host: { os: "windows" }, preferSpecialized: true });
  p2.setSlowGpu(true);
  await tick(30);
  assert.equal(hasGeneral(p2), false);
  assert.equal(p2.slowGpu, true);
  assert.equal(p2.browseStrategy, "specialized");
});

test("W7-4a R61': clearing the gate leaves the host rule's browse half in place; off the rule it clears — and setBrowseStrategy pins either way", async () => {
  const s = stubGpu("resolve");
  const { p } = await bootGpu(s.gpu, { host: { os: "windows" } });
  p.setSlowGpu(true);
  assert.equal(p.browseStrategy, "specialized");
  p.setSlowGpu(false);
  assert.equal(p.slowGpu, false);
  assert.equal(p.browseStrategy, "specialized", "the host rule still holds after the gate clears");
  p.setBrowseStrategy("general");
  assert.equal(p.browseStrategy, "general", "a pin to general overrides the host rule…");
  assert.equal(p.getCapability().boot.reason, "pinned");
  p.setSlowGpu(true);
  assert.equal(p.browseStrategy, "specialized", "…but never the measured gate");
  p.setSlowGpu(false);
  p.setBrowseStrategy(null);
  assert.equal(p.browseStrategy, "specialized", "back to the host's decision");
  assert.equal(p.getCapability().boot.reason, "host-rule");
  // Off the rule: the pre-W7-4a symmetry (opus review #1 finding 8) holds.
  const s2 = stubGpu("resolve");
  const { p: p2 } = await bootGpu(s2.gpu, { host: { os: "linux" } });
  p2.setSlowGpu(true);
  assert.equal(p2.browseStrategy, "specialized");
  p2.setSlowGpu(false);
  assert.equal(p2.browseStrategy, "general");
  p2.setBrowseStrategy("specialized");
  assert.equal(p2.browseStrategy, "specialized");
  // The pin sets the browse half only; `race` stays the policy's verdict (the
  // pump's own `!preferSpecialized` term is what keeps a seeded/pinned boot
  // from racing — pinned at the source above).
  assert.deepEqual(p2.getCapability().boot, { race: true, browse: "specialized", reason: "pinned" });
});

// ── W7-4a, PR #1001 finding 1 — the RENDERER's serial warm queue follows
// `slowGpu || hostSpecialized`; the PREVIEW's thumb cold-skip and the app's
// stamp follow `slowGpu` alone. Manual-mode stub: createRenderPipelineAsync
// parks, so `asyncBuilds.length` is the number of compiles IN FLIGHT. No live
// formula is loaded (the pump never kicks a compile of its own), so the
// counts are absolute — the same posture as slowgpu.test.mjs.
async function bootGpuIdle(gpu, extra = {}) {
  const p = await createPreview(makeGpuCanvas(), {
    gpu,
    host: { os: "linux" },
    hostRule: true,
    ...extra,
  });
  booted.push(p);
  assert.equal(p.backend, "webgpu");
  return p;
}
const flatA = () => clone(PRESETS.find((f) => f.name === "Mandelbox"));
const sceneB = () => clone(PRESETS.find((f) => f.objects?.length));

test("W7-4a: under the host rule warms are SERIALIZED (renderer queue on) while the thumb cold-skip stays OFF (preview gate off) — and off the rule both stay as before", async () => {
  // Host rule: a cold tile COMPILES (no placeholder) …
  const s = stubGpu("manual");
  const p = await bootGpuIdle(s.gpu, { host: { os: "windows" } });
  assert.equal(p.slowGpu, false);
  assert.equal(p.browseStrategy, "specialized");
  const tile = flatA();
  assert.ok(p.needsCompile(tile), "cold");
  await p.beginThumbs();
  const tilePromise = p.renderThumbTile(tile, 16, 16, null);
  tilePromise.catch(() => {});
  await microtasks();
  assert.equal(s.asyncBuilds.length, 1, "the cold tile started its compile — no slowGpu skip under the rule");
  // … and a second warm (the app's background prewarm / a Breed tile) WAITS
  // behind it instead of running concurrently.
  const w2 = p.prewarmFor(sceneB());
  assert.ok(w2, "a second compile was requested");
  w2.catch(() => {});
  await microtasks();
  await tick(10);
  assert.equal(s.asyncBuilds.length, 1, "serialized: the second compile is queued, not in flight");
  s.asyncBuilds[0].resolve();
  assert.ok(await until(() => s.asyncBuilds.length === 2), "the second compile starts once the first settles");
  s.asyncBuilds[1].resolve();
  await tilePromise.catch(() => {}); // the stub has no 2D surface to read a tile back from — only the compile matters here
  await tick(10);
  p.endThumbs();
  assert.equal(p.needsCompile(tile), false, "the tile's variant is WARM — it compiled, it was not skipped (slowgpu.test.mjs pins the skipped case: still cold)");
  // No stamp side: the preview's own gate never moved, so the app's latch
  // (which reads slow-compile notes measured INSIDE the compile, not the queue
  // wait — slowgpu.ts) has nothing new to persist.
  assert.equal(p.slowGpu, false);

  // Control, off the rule: both compiles in flight at once (the #730 posture).
  const s2 = stubGpu("manual");
  const p2 = await bootGpuIdle(s2.gpu, { host: { os: "linux" } });
  await p2.beginThumbs();
  p2.renderThumbTile(flatA(), 16, 16, null).catch(() => {});
  await microtasks();
  p2.prewarmFor(sceneB())?.catch(() => {});
  await microtasks();
  await tick(10);
  assert.equal(s2.asyncBuilds.length, 2, "off the rule the warms run concurrently");
  s2.asyncBuilds.forEach((b) => b.resolve());
  await tick(10);
  p2.endThumbs();

  // Gate cleared on a Windows host: the renderer queue stays serial (hostSpecialized).
  const s3 = stubGpu("manual");
  const p3 = await bootGpuIdle(s3.gpu, { host: { os: "windows" } });
  p3.setSlowGpu(true);
  p3.setSlowGpu(false);
  p3.prewarmFor(flatA())?.catch(() => {});
  p3.prewarmFor(sceneB())?.catch(() => {});
  await microtasks();
  await tick(10);
  assert.equal(s3.asyncBuilds.length, 1, "still serialized after the gate clears under the rule");
  s3.asyncBuilds[0].resolve();
  assert.ok(await until(() => s3.asyncBuilds.length === 2));
  s3.asyncBuilds[1].resolve();
  // A 'general' pin on that host releases the queue (no rule, no gate).
  const s4 = stubGpu("manual");
  const p4 = await bootGpuIdle(s4.gpu, { host: { os: "windows" }, browseStrategy: "general" });
  p4.prewarmFor(flatA())?.catch(() => {});
  p4.prewarmFor(sceneB())?.catch(() => {});
  await microtasks();
  await tick(10);
  assert.equal(s4.asyncBuilds.length, 2, "a general pin: concurrent again");
  s4.asyncBuilds.forEach((b) => b.resolve());
});

// ── W7-4a, PR #1001 round 2 — owner decision "compile in background, pick
// jumps ahead". Tile surfaces pre-warm each cold tile through warmThumbTile
// (NO render lock, background → non-urgent); the renderer's serial queue
// runs them one at a time; a user pick (the pump's URGENT hold) is queued
// AHEAD of the remaining tiles and waits behind at most the one compile
// already running.
const flatC = () => clone(PRESETS.find((f) => f.name === "Cookies"));

test("W7-4a round 2: N cold background tiles drain one at a time with no thumb bracket held, and a pick's urgent warm goes ahead of the remaining tiles", async () => {
  const s = stubGpu("manual");
  const p = await bootGpuIdle(s.gpu, { host: { os: "windows" } });
  const A = flatA(), B = sceneB(), C = flatC(), pickF = bulb();
  for (const f of [A, B, C, pickF]) assert.ok(p.needsCompile(f), `${f.name} is cold`);
  // Three strip tiles ask to be warmed (previewDom's fill: background).
  const wA = p.warmThumbTile(A, null, { userRequested: false });
  const wB = p.warmThumbTile(B, null, { userRequested: false });
  const wC = p.warmThumbTile(C, null, { userRequested: false });
  await microtasks();
  await tick(10);
  assert.equal(s.asyncBuilds.length, 1, "serial: exactly ONE tile compile in flight, two pending");
  assert.notEqual(p.renderOwner(), "thumbs", "warmThumbTile holds no thumb bracket while the compile runs");
  // The user picks a formula: the pump's compile-hold requests it URGENTLY.
  p.setFormula(pickF);
  await tick(20);
  assert.equal(s.asyncBuilds.length, 1, "the pick does not start a concurrent compile either");
  assert.notEqual(p.renderOwner(), "thumbs");
  // The running tile compile lands → the NEXT compile must be the pick's.
  s.asyncBuilds[0].resolve();
  assert.ok(await until(() => s.asyncBuilds.length === 2), "the next compile started");
  s.asyncBuilds[1].resolve();
  assert.ok(await until(() => !p.needsCompile(pickF)), "the pick's variant is warm after the second compile");
  assert.equal(p.needsCompile(B) && p.needsCompile(C), true, "…while the two remaining tiles are still cold: the pick jumped ahead");
  assert.equal(p.needsCompile(A), false, "the tile that was already compiling finished first (at most one ahead of the pick)");
  assert.equal(await wA, true);
  // The strip resumes, still one at a time.
  assert.ok(await until(() => s.asyncBuilds.length === 3));
  await tick(10);
  assert.equal(s.asyncBuilds.length, 3);
  s.asyncBuilds[2].resolve();
  assert.ok(await until(() => s.asyncBuilds.length === 4));
  s.asyncBuilds[3].resolve();
  assert.equal(await wB, true);
  assert.equal(await wC, true);
  assert.equal(p.slowGpu, false, "all of this without the measured gate");
});

test("W7-4a round 2: warmThumbTile — under the measured gate a BACKGROUND tile is true at once with no compile (renderThumbTile's skip stays), a user tile warms urgently; off both it is true at once", async () => {
  // Gate on (no host rule): background → no compile.
  const s = stubGpu("manual");
  const p = await bootGpuIdle(s.gpu, { host: { os: "linux" } });
  p.setSlowGpu(true);
  assert.equal(await p.warmThumbTile(flatA(), null, { userRequested: false }), true);
  assert.equal(s.asyncBuilds.length, 0, "gated background tile: nothing compiled here");
  assert.ok(p.needsCompile(flatA()), "still cold — renderThumbTile will skip it with its placeholder");
  // Gate on: a user tile (Breed's litter) compiles, urgently (the default).
  const wu = p.warmThumbTile(sceneB(), null);
  await microtasks();
  assert.equal(s.asyncBuilds.length, 1, "gated user tile: compiles here, outside the hold");
  s.asyncBuilds[0].resolve();
  assert.equal(await wu, true);
  // Neither gate nor rule: true at once, no compile (renderThumbTile warms inside, as before).
  const s2 = stubGpu("manual");
  const p2 = await bootGpuIdle(s2.gpu, { host: { os: "linux" } });
  assert.equal(await p2.warmThumbTile(flatA(), null, { userRequested: false }), true);
  assert.equal(await p2.warmThumbTile(flatA(), null), true);
  assert.equal(s2.asyncBuilds.length, 0);
});

// ── W7-4a, PR #1001 round 3 — the drain keeps ONE bracket and drops it only
// around a tile that would actually compile. thumbTileNeedsWarm is that
// predicate (synchronous, the same decision warmThumbTile makes), and
// endThumbs({ pause: true }) is the drop: lock released, batch counts kept,
// no `thumbs` note until the drain's real end.
test("W7-4a round 3: thumbTileNeedsWarm — false off the rule and for a gated background tile, true for a gated user tile and for every cold tile under the rule, false once warm", async () => {
  const s = stubGpu("resolve");
  const p = await bootGpuIdle(s.gpu, { host: { os: "linux" } });
  assert.ok(p.needsCompile(flatA()));
  assert.equal(p.thumbTileNeedsWarm(flatA(), null, { userRequested: false }), false, "off the rule: renderThumbTile warms inside, the drain keeps its bracket");
  assert.equal(p.thumbTileNeedsWarm(flatA(), null), false);
  p.setSlowGpu(true);
  assert.equal(p.thumbTileNeedsWarm(flatA(), null, { userRequested: false }), false, "gated background tile: renderThumbTile's skip, no warm");
  assert.equal(p.thumbTileNeedsWarm(flatA(), null), true, "gated user tile (Breed's litter): warms outside the hold");
  const s2 = stubGpu("resolve");
  const p2 = await bootGpuIdle(s2.gpu, { host: { os: "windows" } });
  assert.equal(p2.thumbTileNeedsWarm(flatA(), null, { userRequested: false }), true, "host rule: every cold tile warms outside the hold");
  assert.equal(p2.thumbTileNeedsWarm(flatA(), null), true);
  assert.equal(await p2.warmThumbTile(flatA(), null, { userRequested: false }), true);
  assert.equal(p2.thumbTileNeedsWarm(flatA(), null, { userRequested: false }), false, "warm now: nothing to drop the bracket for");
  assert.equal(p2.thumbTileNeedsWarm(sceneB(), null, { userRequested: false }), true, "the next cold tile still does");
});

test("W7-4a round 4: the two-phase drain's engine half — background warms take no render lock, and a Save can own the renderer while they run", async () => {
  // The app's warm phase is `await warmThumbTile(...)` with no bracket; the
  // engine side of that promise: warmThumbTile never touches the render lock,
  // so an export can claim it mid-warm (on dev a mid-fill Save fails fast with
  // "render busy" — under the two-phase drain it simply runs).
  const s = stubGpu("manual");
  const p = await bootGpuIdle(s.gpu, { host: { os: "windows" } });
  const w = p.warmThumbTile(flatA(), null, { userRequested: false });
  await microtasks();
  assert.equal(s.asyncBuilds.length, 1, "the compile is in flight");
  assert.equal(p.renderOwner(), null, "no lock held during a background warm");
  const tok = p.tryAcquireRender("export");
  assert.notEqual(tok, null, "a Save can take the renderer while the tile compiles");
  p.releaseRender?.(tok);
  s.asyncBuilds[0].resolve();
  assert.equal(await w, true);
});

test("W7-4a: a recovered device on a Windows + WebGPU host comes back specialized-first with the gate still off", async () => {
  const s = stubGpu("resolve");
  const { p } = await bootGpu(s.gpu, { host: { os: "windows" } });
  s.devices[0].resolveLost("unknown", "");
  assert.ok(await until(() => !p.renderInfo().deviceLost && s.devices.length === 2));
  assert.equal(p.slowGpu, false);
  assert.equal(p.browseStrategy, "specialized");
  assert.equal(p.getCapability().boot.reason, "host-rule");
  await tick(30);
  assert.equal(hasGeneral(p), false, "the rebuild compiled no general either");
});

test("#910 item 5: source pins — verdict-driven branch, drain-before-dispose, clear-after-attach, no inFlight reset", () => {
  const body = src.slice(
    src.indexOf("async function recoverDevice("),
    src.indexOf("// Renderer fallback ladder"),
  );
  assert.ok(body.length > 200, "recoverDevice body located");
  // The device-lost branch is verdict-driven.
  assert.match(
    src,
    /function onDeviceLost\(detail, prev\) \{[\s\S]*?deviceLossVerdict\(\{/,
    "the device-lost branch calls deviceLossVerdict",
  );
  assert.match(
    src,
    /if \(v\.action === "ignore"\) \{[\s\S]*?if \(v\.reason !== "destroyed"\) deviceLost = prev;/,
    "ignore restores the prior latch (R25) — except a live-generation 'destroyed', which keeps it (stillfail contract)",
  );
  assert.match(src, /if \(v\.action === "defer"\) \{\s*pendingRecovery = loss;/, "defer parks the loss for setOffline(false)");
  // recoverDevice OWNS the #710 lock across the swap: acquire (waiting out any
  // holder) BEFORE dispose(), release in finally, kick the pump after.
  const lockAt = body.indexOf('tryAcquireRender("recover")');
  const drainAt = body.indexOf("await drainRender();");
  const disposeAt = body.indexOf("old?.dispose?.();");
  assert.ok(lockAt > 0 && drainAt > lockAt && disposeAt > drainAt, "acquire the lock (waiting out holders) before the renderer goes away");
  assert.match(body, /finally \{[\s\S]*?releaseRenderToken\(tok\);[\s\S]*?if \(recovered\) scheduleDraw\(\);/, "released in finally, before the kick");
  // The replacement device dying mid-recovery reaches the re-verdict.
  assert.match(body, /lostDuringRecovery: !!again/, "the post-attach re-verdict sees a loss of the replacement device");
  assert.match(src, /if \(recovering\) \{\s*if \(!destroyed\) recoveryLostAgain = loss;/, "a live-generation loss while recovering marks the recovery failed");
  // Boot's attach in flight → the loss is parked, not recovered.
  assert.match(src, /if \(!booted\) \{\s*if \(!destroyed\) bootLoss = loss;\s*return;/, "a loss during boot's attach is parked");
  assert.match(src, /booted = true;\s*\n\s*if \(backend !== "webgpu"\) \{[\s\S]*?\} else if \(bootLoss\) \{[\s\S]*?onDeviceLost\(parked, deviceLost\);/, "…and re-dispatched once boot's attach settled on WebGPU");
  // A rejected adapter never replaces the session's capability record, and its
  // dispose is behind a generation bump.
  assert.match(body, /rendererGen\+\+;\s*\n\s*try \{\s*r\.dispose\?\.\(\);[\s\S]*?capability = prevCapability;/);
  // Thumbs refuse to draw through a lost/recovering renderer.
  assert.match(src, /if \(deviceLost \|\| recovering\) \{\s*thumbBatch\.skippedLost\+\+;\s*return null;/);
  // deviceLost = false is assigned ONLY in recoverDevice, after attachWebGPU() resolves.
  const clears = src.match(/^\s*deviceLost = false;/gm) || [];
  // Two sites, both named: recoverDevice (after a successful attach) and the
  // boot tail's non-webgpu branch (the tier's latch must not outlive the tier).
  assert.equal(clears.length, 2, "exactly two clear sites in the file");
  const tail = src.slice(src.indexOf("booted = true;"), src.indexOf("// Detect-broken-GL auto-fallback state."));
  assert.match(tail, /if \(backend !== "webgpu"\) \{[\s\S]*?deviceLost = false;/, "the second site is the boot tail's non-webgpu branch");
  const attachAt = body.indexOf("await attachWebGPU({");
  const clearAt = body.indexOf("deviceLost = false;");
  assert.ok(attachAt > 0 && clearAt > attachAt, "cleared after the attach resolved");
  assert.ok(body.indexOf("recoveries++") < clearAt && body.indexOf("recoveries++") > attachAt, "recoveries++ only on a successful attach (R83)");
  // NO inFlight reset (R26).
  assert.doesNotMatch(body, /inFlight\s*=\s*0/, "recoverDevice never resets inFlight");
  assert.match(body, /settleScaleCap = Math\.min\(settleScaleCap, 0\.5\);/, "a cap, not the halving idiom (R75)");
  // Generation guard on the installed handler.
  assert.match(src, /const gen = \+\+rendererGen;[\s\S]*?if \(gen !== rendererGen\) return;/);
  // Boot attaches WITHOUT a timeout; recovery with the constant (R81).
  assert.match(src, /renderer = await attachWebGPU\(\);/);
  assert.match(body, /attachWebGPU\(\{ timeoutMs: DEVICE_RECOVER_ATTACH_MS \}\)/);
  // Streamlines through the PUBLIC setter (R37).
  assert.match(body, /if \(streamOn\) setStreamlinesPublic\(/);
  assert.doesNotMatch(body, /renderer\.setStreamlines\(/);
});

test("#910 item 5: an EXTERNAL destroy of the live device ('destroyed', not ours) keeps the latch up, recovers nothing and demotes nothing — the stillfail/black-PNG contract", async () => {
  // stillfail-probe.mjs wraps requestDevice, then calls destroy() on the real
  // device mid-Save. Before item 5 that latched deviceLost (stillBlob then
  // refused the never-presented capture) and skipped only the demotion. The
  // recovery verdict must not hand that latch back: the device IS gone.
  const s = stubGpu("resolve");
  const { p, events } = await bootGpu(s.gpu);
  const f = p.renderInfo().frames;
  s.devices[0].destroy(); // the stub's destroy resolves lost with "destroyed"
  await microtasks();
  await tick(40);
  assert.equal(p.renderInfo().deviceLost, true, "latched — the pump must not submit to it");
  assert.equal(p.renderInfo().recovering, false, "no recovery for an external destroy");
  assert.equal(s.devices.length, 1, "no fresh device minted");
  assert.equal(p.hasGPU, true, "…and no demotion either (classifyDeviceLoss's rule)");
  assert.ok(!events.some((e) => e.k === "dead"));
  assert.ok(!kinds(p).includes("device-lost-fallback"));
  await tick(40);
  assert.equal(p.renderInfo().frames, f, "no frame drawn on the destroyed device");
});

// A provider whose Nth-and-later minted devices are ALREADY lost when
// requestDevice hands them back (Chrome still restarting the GPU process).
function lostAtMintGpu(s, fromMint) {
  let mints = 0;
  return {
    ...s.gpu,
    requestAdapter: async () => {
      const a = await s.gpu.requestAdapter();
      return {
        ...a,
        requestDevice: async () => {
          const d = await a.requestDevice();
          if (++mints >= fromMint) d.resolveLost("unknown", "died at mint");
          return d;
        },
      };
    },
  };
}

test("#910 item 5 (g): the REPLACEMENT device dies while the recovery is still running → the recovery is marked failed: demote, device-lost-fallback, NO device-recovered", async () => {
  const s = stubGpu("resolve");
  const { p, events } = await bootGpu(lostAtMintGpu(s, 2));
  s.devices[0].resolveLost("unknown", "first loss");
  assert.ok(await until(() => events.some((e) => e.k === "dead")), "onGpuDead fired");
  const ri = p.renderInfo();
  assert.equal(ri.deviceLost, true, "the latch stays up on the dead replacement");
  assert.equal(ri.recovering, false);
  assert.equal(ri.recoveries, 0, "a recovery onto a dead device is not a recovery");
  assert.equal(p.hasGPU, false, "demoted");
  assert.match(events.find((e) => e.k === "dead").r, /died at mint \(lost again during recovery\)$/);
  assert.ok(!events.some((e) => e.k === "device-recovered"), "never announced");
  const k = kinds(p); // `renderer` is still the old (disposed) one — its ring holds the note
  assert.ok(k.includes("device-lost-fallback"));
  assert.ok(!k.includes("device-recovered"));
  assert.equal(s.devices.length, 2, "exactly one re-attach was tried");
  assert.equal(p.renderOwner(), null, "the recovery released the render lock");
});

test("#910 item 5 (h): a loss during BOOT's own attach is parked, not raced — one attach path completes, then the recovery runs", async () => {
  const s = stubGpu("resolve");
  // The pre-minted device is already lost when createPreview wires it.
  s.devices[0].resolveLost("unknown", "lost during boot");
  const events = [];
  const p = await createPreview(makeGpuCanvas(), {
    gpu: s.gpu,
    onGpuTrouble: (k, d) => events.push({ k, d }),
    onGpuDead: (r) => events.push({ k: "dead", r }),
  });
  booted.push(p);
  assert.equal(p.backend, "webgpu", "boot did NOT fall into the GL catch");
  p.setFormula(bulb());
  assert.ok(
    await until(() => !p.renderInfo().deviceLost && s.devices.length === 2),
    "recovered onto a second device once boot's attach had settled",
  );
  assert.equal(p.renderInfo().recoveries, 1);
  assert.equal(p.hasGPU, true);
  assert.ok(!events.some((e) => e.k === "dead"));
  assert.ok(await until(() => p.renderInfo().frames >= 1), "and it draws");
  assert.ok(kinds(p).includes("device-recovered"));
});

test("#910 item 5 (i): the render lock is held across the swap, and a tile requested mid-recovery returns null and caches nothing", async () => {
  const s = stubGpu("resolve");
  const g = gatedGpu(s);
  const { p } = await bootGpu(g.gpu);
  g.hold();
  s.devices[0].resolveLost("unknown", "");
  await microtasks();
  await tick(20);
  assert.equal(p.renderInfo().recovering, true);
  assert.equal(p.renderOwner(), "recover", "the recovery owns the renderer through dispose → attach");
  assert.equal(p.tryAcquireRender("thumbs"), null, "nobody else can claim it");
  const preset = bulb();
  const url = await p.renderThumbTile(preset, 64, 48, null, {});
  assert.equal(url, null, "no tile through a recovery in flight");
  assert.equal(p.thumbTileCached(preset, null, {}), null, "and nothing was cached");
  g.release();
  assert.ok(await until(() => !p.renderInfo().deviceLost));
  // The pump re-acquires the lock as soon as it is kicked, so the owner may
  // already read "pump" here — what must be gone is the recovery's hold.
  assert.notEqual(p.renderOwner(), "recover", "released after the swap");
  assert.equal(p.renderInfo().recoveries, 1);
  const f = p.renderInfo().frames;
  assert.ok(await until(() => p.renderInfo().frames > f), "the pump was kicked after the release");
  assert.ok(await until(() => p.renderOwner() === null), "…and the lock settles free between frames");
});

test("#910 item 5 (j): boot settles on a LOWER rung after a minted-and-lost WebGPU device → the WebGPU-tier latch is cleared, not left gating the other tier", async () => {
  // The shape (opus round 2, finding 1): the pre-minted device is already lost
  // and boot's WebGPU attach THROWS past `device.lost` wiring — here a
  // createBuffer that throws once (globalsBuf is created after the wiring).
  // The loss parks (bootLoss, deviceLost=true), the catch tries the GL rung
  // (createRendererGL throws on this canvas — no webgl2 context, exactly like
  // a real canvas that already held a webgpu context) and boot settles on
  // `none`. Pre-fix, `deviceLost` stayed true on a non-WebGPU backend.
  const s = stubGpu("resolve");
  s.devices[0].resolveLost("unknown", "lost during boot");
  const rawCreateBuffer = s.devices[0].createBuffer;
  let threw = 0;
  s.devices[0].createBuffer = (d) => {
    if (threw++ === 0) throw new Error("simulated attach failure after mint");
    return rawCreateBuffer(d);
  };
  const events = [];
  const p = await createPreview(makeGpuCanvas(), {
    gpu: s.gpu,
    onGpuTrouble: (k, d) => events.push({ k, d }),
    onGpuDead: (r) => events.push({ k: "dead", r }),
  });
  booted.push(p);
  assert.equal(p.backend, "none", "the GL rung cannot attach on this canvas — settled on none");
  assert.equal(p.hasGPU, false);
  assert.ok(events.some((e) => e.k === "device-lost"), "the loss WAS seen during boot");
  assert.equal(p.renderInfo().deviceLost, false, "the WebGPU-tier latch does not outlive the tier");
  assert.equal(p.renderInfo().recovering, false);
  assert.equal(s.devices.length, 1, "no recovery was attempted onto a rung that has no device");
  assert.ok(!events.some((e) => e.k === "dead"), "no demotion either — !hasGPU is the app's own boot path");
  // Source pins for the tail's non-webgpu branch and the round-2 minors.
  assert.match(
    src,
    /booted = true;\s*\n\s*if \(backend !== "webgpu"\) \{[\s\S]*?deviceLost = false;\s*\n\s*bootLoss = null;\s*\n\s*earlyDiag\.length = 0;/,
    "the non-webgpu tail clears the latch, the parked loss and the early ring",
  );
  assert.match(src, /else if \(!booted\) \{\s*earlyDiag\.push\(rec\);\s*if \(earlyDiag\.length > EARLY_DIAG_CAP\) earlyDiag\.shift\(\);/, "earlyDiag is capped and only fed before boot settles");
  assert.match(src, /if \(holder === "recover"\)\s*throw new Error\(\s*"the GPU is being recovered — try again in a few seconds",?\s*\);/, "a Save refused by the recovery gets a readable sentence");
});

// ── #908 (PR #943 review round 1) — the deferred live march's preview side ──
// The renderer's live path draws a STAND-IN while a cold variant compiles
// (renderer.js activeMarch). Three preview.js obligations follow, pinned at
// source level (they only fire on a live GPU):
//   1. exports never inherit the stand-in — accumulateStill awaits the exact
//      variant's async warm, then draws `exact` (drawMarchBand + drawAccum);
//   2. a settle drawn through a stand-in is NOT this formula's measurement —
//      both epilogues gate on !renderer.marchDeferred();
//   3. a landed (or failed) deferred compile repaints one base frame.
test("#908: accumulateStill awaits ensureMarchWarm and draws `exact` on both the band and the resolve", () => {
  assert.match(
    src,
    /async function accumulateStill\(\{[\s\S]{0,1500}?const warm = renderer\.ensureMarchWarm\?\.\(\);\s*if \(warm\) \{\s*await warm;\s*throwIfAborted\(signal\);\s*\}/,
    "the exact variant is awaited (async, cancellable) before the first sample",
  );
  assert.match(
    src,
    /const resolveAccum = \(o\) =>\s*renderer\.drawAccum\(\{ \.\.\.o, exact: true, \.\.\.\(target && \{ target \}\) \}\);/,
    "every resolve (with or without a tile target) is exact",
  );
  assert.match(
    src,
    /renderer\.drawMarchBand\(i, bands, \{ exact: true \}\);\s*await fence\("export-band"\);/,
    "every export band is exact",
  );
  // The pump's own settle bands and resolves stay on the LIVE (deferrable)
  // path — no `exact` there.
  assert.match(src, /renderer\.drawMarchBand\(i, bands\);\s*\/\/ A hung band fence/);
  assert.match(
    src,
    /if \(wantAccum\) renderer\.drawAccum\(\{ skipMarch: true \}\);\s*else renderer\.draw\(\{ skipMarch: true \}\);/,
  );
});

test("#908: a settle drawn through a stand-in records no measurement (both epilogues gate on renderer.marchDeferred)", () => {
  assert.match(
    src,
    /if \(await fencedSettle\("band-composite"\)\) \{\s*bandMs \+= performance\.now\(\) - r0;[\s\S]{0,600}?if \(!renderer\.marchDeferred\?\.\(\)\) \{\s*lastFullMs = bandMs;[\s\S]{0,900}?if \(!upgradeFrame\) observeSettleMs\(bandMs\);\s*\}/,
    "banded epilogue: lastFullMs/measuredFor/noteCleanSettle/observeSettleMs all inside the !marchDeferred gate",
  );
  assert.match(
    src,
    /if \(drewOk && tFull && !settleHung && !renderer\.marchDeferred\?\.\(\)\) \{\s*lastFullMs = dt;/,
    "single-dispatch epilogue gated the same way",
  );
});

test("#908: a deferred compile that settles (landed or failed) repaints one base frame", () => {
  assert.match(
    src,
    /if \(kind === "march-deferred-landed"\) scheduleDraw\(\);/,
    "ok:true picks up the landed variant; ok:false takes the sync build (the renderer never defers a failed key again)",
  );
});

// ── #932 — WebGL2 context loss never demotes past frame 8; a per-formula
// compile fault inside the health window demoted the whole session ─────────

test("#932: an unrestored webglcontextlost demotes to ASCII AFTER GL_HEALTH_WINDOW (frame 8) has passed", async () => {
  const fixture = makeGlCanvas();
  const { p, events } = await bootGl(fixture);
  // Auto-rotate keeps the pump drawing continuously (a settled still stops
  // scheduling new frames) — the ONLY way to reach real frame 9+ on this
  // mock. Pre-fix, preview.js only polled glHealth() while framesDrawn <=
  // GL_HEALTH_WINDOW (8) — past that the poll never ran again, so a context
  // loss here never demoted and the canvas stayed frozen forever.
  p.setAutoRotate(true);
  assert.ok(await until(() => p.renderInfo().frames > 8), "past the 8-frame health window");
  // Stop BEFORE mock timers take over setTimeout: auto-rotate's rAF re-arms
  // on a 0 ms timeout, and ticking a large virtual span with that still live
  // replays thousands of real frames inside one tick() call.
  p.setAutoRotate(false);
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    fixture.fire("webglcontextlost", { preventDefault() {} });
    await microtasks();
    assert.ok(!events.some((e) => e.k === "dead"), "waiting for the bounded restore window");
    assert.equal(p.hasGPU, true);
    mock.timers.tick(DEVICE_RECOVER_ATTACH_MS - 1);
    await microtasks();
    assert.ok(!events.some((e) => e.k === "dead"), "still one ms short of the budget");
    mock.timers.tick(2);
    await microtasks();
    await microtasks();
    assert.ok(events.some((e) => e.k === "dead"), "demoted once the restore budget is exceeded");
    assert.equal(p.hasGPU, false, "hasGPU dropped — scheduleDraw no-ops");
    assert.equal(p.renderInfo().glDead, true);
    const dead = events.find((e) => e.k === "dead");
    assert.match(dead.r, /context lost/);
  } finally {
    mock.timers.reset();
  }
});

test("#932: a webglcontextrestored AFTER frame 8 cancels the pending demotion and the tier keeps working", async () => {
  const fixture = makeGlCanvas();
  const { p, events } = await bootGl(fixture);
  p.setAutoRotate(true);
  assert.ok(await until(() => p.renderInfo().frames > 8), "past the 8-frame health window");
  // Stop BEFORE mock timers take over setTimeout — see the sibling test.
  p.setAutoRotate(false);
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    fixture.fire("webglcontextlost", { preventDefault() {} });
    fixture.fire("webglcontextrestored", {});
    mock.timers.tick(DEVICE_RECOVER_ATTACH_MS + 100);
    await microtasks();
    assert.ok(!events.some((e) => e.k === "dead"), "the restore cancelled the bounded-wait timer");
    assert.equal(p.hasGPU, true);
    assert.equal(p.renderInfo().glDead, false);
  } finally {
    mock.timers.reset();
  }
  // With real timers restored, the pump still draws — the restored context
  // genuinely recovered, not just "not yet demoted".
  p.setAutoRotate(true);
  const f0 = p.renderInfo().frames;
  assert.ok(await until(() => p.renderInfo().frames > f0), "frames keep advancing after the restore");
  p.setAutoRotate(false);
});

test("#932: an unrestored webglcontextlost WITHIN the first 8 frames also demotes (same bounded path, not just the late case)", async () => {
  const fixture = makeGlCanvas();
  const { p, events } = await bootGl(fixture);
  assert.ok(p.renderInfo().frames <= 8, "still inside the health window");
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    fixture.fire("webglcontextlost", { preventDefault() {} });
    mock.timers.tick(DEVICE_RECOVER_ATTACH_MS + 100);
    await microtasks();
    assert.ok(events.some((e) => e.k === "dead"), "demoted");
    assert.equal(p.hasGPU, false);
  } finally {
    mock.timers.reset();
  }
});

test("#932: a webglcontextrestored WITHIN the first 8 frames keeps the tier alive (no double-demotion latch)", async () => {
  const fixture = makeGlCanvas();
  const { p, events } = await bootGl(fixture);
  assert.ok(p.renderInfo().frames <= 8, "still inside the health window");
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    fixture.fire("webglcontextlost", { preventDefault() {} });
    fixture.fire("webglcontextrestored", {});
    mock.timers.tick(DEVICE_RECOVER_ATTACH_MS + 100);
    await microtasks();
    assert.ok(!events.some((e) => e.k === "dead"));
    assert.equal(p.hasGPU, true);
  } finally {
    mock.timers.reset();
  }
});

// #932 review round 1 (major finding) — the two tests above fire
// webglcontextlost and webglcontextrestored back-to-back with no frame
// drawn in between, so the frame-gated GL_HEALTH_WINDOW poll (preview.js's
// per-frame epilogue) never once observed the lost context: it never ran
// against a "webgl2 context lost" verdict, and so never exercised its own
// (buggy, pre-fix) demote-immediately branch. Both tests passed on the
// pre-fix source. This test draws a REAL frame while the context is lost
// but still inside the window, so the poll DOES see the dead verdict before
// any restore — pinning that the poll leaves "webgl2 context lost"
// exclusively to glTrouble's bounded timer instead of racing it.
test("#932: a context loss inside the health window does NOT demote on the very next drawn frame — only glTrouble's bounded timer may demote a context loss", async () => {
  const fixture = makeGlCanvas();
  const { p, events } = await bootGl(fixture);
  const framesAtLoss = p.renderInfo().frames;
  assert.ok(framesAtLoss <= 8, "still inside the health window");
  fixture.fire("webglcontextlost", { preventDefault() {} });
  // Force at least one MORE frame to actually draw while the context reads
  // lost — this is what the frame-gated poll runs on (same technique the
  // "compile fault" tests below use: a fresh formula forces a real draw).
  // The forced frame also lands inside GL_HEALTH_WINDOW.
  p.setFormula(box());
  await tick(30);
  assert.ok(p.renderInfo().frames > framesAtLoss, "a frame drew while the context read lost");
  assert.ok(
    p.renderInfo().frames <= 8,
    "the forced frame is still inside the health window — this is the race the poll must not win",
  );
  assert.ok(
    !events.some((e) => e.k === "dead"),
    "the poll must not demote a context-loss verdict immediately — that's glTrouble's bounded wait to lose",
  );
  assert.equal(p.hasGPU, true, "still alive, pending the bounded window");
  // Now let a clean restore land — the tier must still recover normally.
  fixture.fire("webglcontextrestored", {});
  await tick(30);
  assert.ok(!events.some((e) => e.k === "dead"));
  assert.equal(p.hasGPU, true);
  assert.equal(p.renderInfo().glDead, false);
  const f0 = p.renderInfo().frames;
  p.setFormula(bulb());
  await tick(30);
  assert.ok(p.renderInfo().frames > f0, "frames keep advancing after the restore");
});

// #932 review round 1 (minor finding) — glTrouble's timer used to read
// `renderer?.glHealth?.()` at expiry, which is fragile if a loss ever landed
// before `renderer` is assigned (the listener that calls glTrouble is wired
// inside createRendererGL, before its promise settles). The fix tracks the
// loss locally instead, so the timer no longer depends on `renderer` at all.
// Source pin — guards the dependency from creeping back in.
test("#932: glTrouble's bounded timer does not depend on `renderer` being assigned (tracks the loss locally, not via renderer.glHealth())", () => {
  const body = src.slice(src.indexOf("function glTrouble("), src.indexOf("// Renderer fallback ladder"));
  assert.ok(body.length > 100, "glTrouble located");
  assert.doesNotMatch(
    body,
    /renderer\??\.glHealth/,
    "the timer must not read renderer.glHealth() — renderer may not be assigned yet when a loss lands during boot",
  );
  assert.match(
    body,
    /glContextCurrentlyLost\s*=\s*true;/,
    "the loss is tracked locally off the raw event",
  );
  assert.match(
    body,
    /if \(glContextCurrentlyLost\) demoteGl\("webgl2 context lost"\);/,
    "the timer's expiry checks the local flag, not a renderer read",
  );
});

test("#932: a per-formula compile fault AFTER a good link does not demote the WebGL2 session (everLinked)", async () => {
  const fixture = makeGlCanvas();
  const { p, events } = await bootGl(fixture);
  const framesBefore = p.renderInfo().frames;
  fixture.state.failFrag = true;
  p.setFormula(box()); // a different op signature forces a fresh link attempt
  await tick(30);
  assert.ok(!events.some((e) => e.k === "dead"), "one bad formula must not fall the whole tier to ASCII");
  assert.equal(p.hasGPU, true);
  assert.equal(p.renderInfo().glDead, false);
  // The tier recovers on the next good link (#708) — prove it still draws.
  fixture.state.failFrag = false;
  p.setFormula(bulb());
  assert.ok(await until(() => p.renderInfo().frames > framesBefore), "a later good formula still draws");
});

test("#932: a compile fault before ANYTHING has ever linked is tier-fatal (no everLinked) and still demotes", async () => {
  const fixture = makeGlCanvas();
  fixture.state.failFrag = true; // fails from the very first (boot-deferred) link
  const events = [];
  const p = await createPreview(fixture.canvas, {
    backend: "webgl2",
    onGpuTrouble: (k, d) => events.push({ k, d }),
    onGpuDead: (r) => events.push({ k: "dead", r }),
  });
  booted.push(p);
  assert.equal(p.backend, "webgl2");
  p.setFormula(bulb());
  assert.ok(await until(() => events.some((e) => e.k === "dead")), "the boot-path failure demotes — no everLinked to exempt it");
  assert.equal(p.hasGPU, false);
  const dead = events.find((e) => e.k === "dead");
  assert.match(dead.r, /compile/);
});

// ── W7-0 - pump observation: skip-state log, first hold, boot race ────────────
// docs/planning/WINDOWS_COMPILE_1_7.md section 5.9 (e) + the v1 "no chip at
// all" question: what was the pump doing between a pick and its first frame?
// Observation only - none of it feeds a decision.
test("W7-0: a pick opens a skip-log window that closes on the first drawn frame, with monotonic offsets", async () => {
  const s = stubGpu("resolve");
  const { p } = await bootGpu(s.gpu);
  const log = p.getSkipLog();
  assert.ok(log.length >= 1, "the boot pick opened a window");
  const w = log[0];
  assert.equal(w.entries[0].s, "pick", "a window starts at the pick");
  assert.equal(w.entries[0].at, 0);
  assert.equal(w.entries[w.entries.length - 1].s, "drew", "…and ends at the first drawn frame");
  assert.equal(w.closedAt, w.entries[w.entries.length - 1].at);
  for (let i = 1; i < w.entries.length; i++) {
    assert.ok(w.entries[i].at >= w.entries[i - 1].at, "offsets never go backwards");
    assert.notEqual(w.entries[i].s, w.entries[i - 1].s, "only TRANSITIONS are logged");
  }
  // The compile of the boot hero's specialized variant parks the pump first.
  assert.ok(
    w.entries.some((e) => e.s === "compiling" || e.s === "compile-announce"),
    `the cold-variant hold shows in the window, got ${JSON.stringify(w.entries)}`,
  );
  assert.equal(typeof w.holdAt, "number", "the hold is marked");
  assert.equal(w.holdFrames, 0, "boot hero: no frame had been drawn when the hold began");
  // A later pick opens a fresh window (the previous one is closed).
  const other = clone(PRESETS.find((f) => f.name !== "Mandelbulb"));
  const frames0 = p.renderInfo().frames;
  p.markPick();
  p.setFormula(other);
  assert.ok(await until(() => p.renderInfo().frames > frames0), "the second pick draws");
  const log2 = p.getSkipLog();
  assert.ok(log2.length >= 2, "a second window was opened");
  assert.equal(log2[log2.length - 1].entries[0].s, "pick");
  // Copies, not live references.
  log2[0].entries.length = 0;
  assert.ok(p.getSkipLog()[0].entries.length > 0, "getSkipLog returns copies");
});

test("W7-0: a second pick before any frame stays in the SAME window (a `pick` mark, not a restart); windows are bounded", async () => {
  const s = stubGpu("manual"); // the boot compile parks, so no frame closes the window
  const p = await createPreview(makeGpuCanvas(), { gpu: s.gpu });
  booted.push(p);
  p.setFormula(bulb());
  await tick(30);
  const other = clone(PRESETS.find((f) => f.name !== "Mandelbulb"));
  p.markPick();
  p.setFormula(other);
  await tick(30);
  const log = p.getSkipLog();
  assert.equal(log.length, 1, "one window across both picks");
  assert.equal(log[0].closedAt, undefined, "still open: nothing has drawn");
  assert.equal(log[0].entries.filter((e) => e.s === "pick").length, 2, "the second pick is a mark");
  assert.equal(p.renderInfo().frames, 0);
  assert.equal(p.renderInfo().firstHold.frames, 0, "first hold recorded with zero frames drawn");
  assert.equal(p.renderInfo().firstHold.browse, false, "…as the boot hero, not a browse");
  assert.ok(src.includes("SKIP_WINDOWS = 4") && src.includes("SKIP_ENTRIES = 40"), "bounded ring");
  // Let the parked boot compile land so no probe/pump outlives this test.
  for (const b of s.asyncBuilds) b.resolve();
  await tick(50);
});

test("W7-0 REVIEW blocker: a pick that lands while lastSkip is already `drew` (auto-rotate) still closes its window; a later cold pick gets its own clean window", async () => {
  const s = stubGpu("resolve");
  const { p } = await bootGpu(s.gpu);
  await tick(300);
  p.setAutoRotate(true); // keeps lastSkip on "drew" frame after frame
  await tick(300);
  const f1 = p.renderInfo().frames;
  p.markPick();
  p.setFormula(bulb()); // warm pick while spinning
  assert.ok(await until(() => p.renderInfo().frames > f1 + 3), "frames keep coming while spinning");
  const spinWin = p.getSkipLog().at(-1);
  assert.equal(spinWin.entries[0].s, "pick");
  assert.notEqual(spinWin.closedAt, undefined, "the window CLOSED on `drew` even though lastSkip was already drew");
  p.setAutoRotate(false);
  await tick(500);
  // Spin stopped, accumulation refinement is ticking: nothing may pour into a stale window.
  const open = p.getSkipLog().filter((w) => w.closedAt === undefined);
  assert.equal(open.length, 0, "no window left open to soak up refinement transitions");
  const f2 = p.renderInfo().frames;
  p.markPick();
  p.setFormula(clone(PRESETS.find((f) => f.name !== "Mandelbulb")));
  assert.ok(await until(() => p.renderInfo().frames > f2), "the cold pick draws");
  await tick(50);
  const w = p.getSkipLog().at(-1);
  assert.equal(w.entries.filter((e) => e.s === "pick").length, 1, "its own pick mark");
  assert.notEqual(w.truncated, true);
  assert.ok(w.entries.length < 40);
  assert.notEqual(w.closedAt, undefined);
});

test("W7-0 REVIEW major: the window is seeded with what the pump was doing AT the pick, labelled `was:`", async () => {
  const s = stubGpu("resolve");
  const { p } = await bootGpu(s.gpu);
  await tick(300);
  const at = p.renderInfo().skip;
  assert.ok(at, "the pump has a skip state to report");
  assert.equal(p.renderOwner?.() ?? null, null, "no frame in flight at the pick");
  p.markPick();
  const w = p.getSkipLog().at(-1);
  // `was:` so the seed can never be read as a frame drawn AT the pick (round 2
  // minor: a pick during a spin used to print "pick 0ms › drew 0ms › drew").
  assert.deepEqual(w.entries.slice(0, 2), [
    { s: "pick", at: 0 },
    { s: `was:${at}`, at: 0 },
  ]);
  p.setFormula(bulb());
  await until(() => p.getSkipLog().at(-1).closedAt !== undefined);
});

test("W7-0 REVIEW major: only picks open windows - an edit/playback push (setFormula without markPick) does not", async () => {
  const s = stubGpu("resolve");
  const { p } = await bootGpu(s.gpu);
  await tick(100);
  const before = p.getSkipLog().length;
  const f = p.renderInfo().frames;
  for (let i = 0; i < 8; i++) p.setFormula(clone(PRESETS[i % PRESETS.length]));
  await until(() => p.renderInfo().frames > f);
  assert.equal(p.getSkipLog().length, before, "timeline/scrub/edit pushes never evict real picks from the ring");
  assert.ok(src.includes("markPick: () => skipPick()"));
});

test("W7-0 REVIEW2: a pick during a spin reads `pick › was:drew › drew` (never two drews); the ring stays bounded and every window closes", async () => {
  const s = stubGpu("resolve");
  const { p } = await bootGpu(s.gpu);
  await tick(300);
  const n0 = p.getSkipLog().length;
  p.setFormula(bulb()); // an edit/playback push: no window
  await tick(100);
  assert.equal(p.getSkipLog().length, n0, "a plain setFormula after boot opens no window");
  p.setAutoRotate(true);
  await tick(300);
  assert.equal(p.renderInfo().skip, "drew", "a spin keeps lastSkip on drew");
  const f1 = p.renderInfo().frames;
  p.markPick();
  p.setFormula(bulb());
  assert.ok(await until(() => p.renderInfo().frames > f1 + 5));
  const spin = p.getSkipLog().at(-1);
  assert.equal(spin.entries[0].s, "pick");
  assert.equal(spin.entries[1].s, "was:drew", "the seed is labelled, not a frame");
  assert.equal(spin.entries.at(-1).s, "drew");
  assert.notEqual(spin.closedAt, undefined);
  p.setAutoRotate(false);
  await tick(500);
  for (let i = 0; i < 6; i++) {
    const f = p.renderInfo().frames;
    p.markPick();
    p.setFormula(bulb());
    assert.ok(await until(() => p.renderInfo().frames > f));
    await tick(20);
  }
  const log = p.getSkipLog();
  assert.equal(log.length, 4, "the ring holds SKIP_WINDOWS windows");
  assert.ok(log.every((w) => w.closedAt !== undefined), "every window closed");
  assert.ok(!log.some((w) => w.truncated), "none truncated");
});

test("W7-0 REVIEW3: a pick during an in-flight settle says `was:busy(pump)`, is NOT closed by the OLD formula's frame (`drew-old`), and keeps the pick's own compile hold", async () => {
  const s = stubGpu("manual");
  const p = await createPreview(makeGpuCanvas(), { gpu: s.gpu });
  booted.push(p);
  p.setFormula(bulb());
  await until(() => s.asyncBuilds.length > 0);
  for (const b of s.asyncBuilds) b.resolve();
  assert.ok(await until(() => p.renderInfo().frames >= 1), "the boot hero draws");
  await tick(1500);
  for (const b of s.asyncBuilds) b.resolve();
  await tick(300);
  // Park the pump INSIDE a frame: the next settle's fence never resolves until
  // we say so (the H3 shape - the render token is held while fencedSettle awaits).
  const q = s.device.queue;
  const held = [];
  q.onSubmittedWorkDone = () => new Promise((r) => held.push(r));
  p.setFormula(clone(PRESETS.find((f) => f.name === "Mandelbulb"))); // same features: a full settle, no compile
  assert.ok(await until(() => held.length > 0, 3000), "the old formula's settle is parked on its fence");
  assert.equal(p.renderInfo().skip, "idle-no-draw", "lastSkip is STALE while the frame is in flight");
  const other = clone(PRESETS.find((f) => f.name === "Menger"));
  const windows0 = p.getSkipLog().length;
  p.markPick();
  p.setFormula(other); // cold: needs a compile hold
  await tick(200);
  const during = p.getSkipLog().at(-1);
  assert.equal(p.getSkipLog().length, windows0 + 1, "the pick opened a window");
  assert.deepEqual(during.entries.slice(0, 2), [
    { s: "pick", at: 0 },
    { s: "was:busy(pump)", at: 0 },
  ], "the seed is the in-flight frame, not the stale lastSkip");
  // W7-1a: the pick's hold is announced while the old frame is still parked
  // (it used to wait for the fence) - one mark, nothing else moves.
  assert.deepEqual(during.entries.slice(2).map((e) => e.s), ["announce-busy"], `got ${JSON.stringify(during.entries)}`);
  // Let the OLD formula's frame finish.
  q.onSubmittedWorkDone = async () => {};
  for (const r of held) r();
  await tick(300);
  const w = p.getSkipLog().at(-1);
  const labels = w.entries.map((e) => e.s);
  assert.equal(labels[3], "drew-old", `the old frame's drew is logged as drew-old, got ${JSON.stringify(labels)}`);
  assert.equal(w.closedAt, undefined, "...and does NOT close the window");
  // Already announced, so the free pump goes straight to the compile: no
  // second `compile-announce` frame.
  assert.ok(labels.includes("compiling") && !labels.includes("compile-announce"), `the pick's own hold is inside the window, got ${JSON.stringify(labels)}`);
  assert.equal(typeof w.holdAt, "number", "the hold is marked");
  assert.ok(w.holdAt >= w.entries[3].at, "the pump's own hold began after the old frame finished");
  for (let i = 1; i < w.entries.length; i++) assert.ok(w.entries[i].at >= w.entries[i - 1].at, "monotonic offsets");
  // The pick's compile lands: ITS first frame closes the window.
  for (const b of s.asyncBuilds) b.resolve();
  assert.ok(await until(() => p.getSkipLog().at(-1).closedAt !== undefined), "the pick's own frame closes the window");
  const closed = p.getSkipLog().at(-1);
  assert.equal(closed.entries.at(-1).s, "drew");
  assert.equal(closed.entries.filter((e) => e.s === "drew").length, 1, "exactly one drew (the pick's)");
  assert.equal(p.getSkipLog().length, windows0 + 1, "still the same window");
});

test("W7-0: renderInfo carries bootRaceKicked + preferSpecialized (preview-level state, not renderer notes)", async () => {
  const s = stubGpu("resolve");
  const { p } = await bootGpu(s.gpu);
  const ri = p.renderInfo();
  assert.equal(typeof ri.bootRaceKicked, "boolean");
  assert.equal(ri.preferSpecialized, false);
  assert.ok(ri.firstHold && ri.firstHold.frames === 0 && ri.firstHold.browse === false);
  const s2 = stubGpu("resolve");
  const { p: p2 } = await bootGpu(s2.gpu, { preferSpecialized: true });
  assert.equal(p2.renderInfo().preferSpecialized, true);
  assert.equal(p2.renderInfo().bootRaceKicked, false, "a preferSpecialized boot never races the general");
});

test("W7-0: every lastSkip write goes through setSkip, and the pump's two fences report to compileGap", () => {
  const writes = src.split("\n").filter((l) => /^\s*lastSkip = /.test(l));
  assert.deepEqual(writes.map((l) => l.trim()), ["lastSkip = v;"], "only setSkip assigns lastSkip");
  // The hold marker sits before the announce branch, so a `busy`/announce
  // return can never hide the first hold.
  const hold = src.indexOf("if (!firstHold) firstHold =");
  const announce = src.indexOf("announceHold(ff, false);");
  assert.ok(hold > 0 && announce > hold, "first-hold note precedes the announce branch");
  // Both onSubmittedWorkDone fences (settle + interactive) feed the tracker.
  assert.equal((src.match(/compileGap\.fenceStart\(\)/g) ?? []).length, 2);
  assert.equal((src.match(/compileGap\.fenceEnd\(/g) ?? []).length, 2);
  // A REJECTED fence (device lost) is reported as such, never as a completion.
  assert.equal((src.match(/"rejected"/g) ?? []).length, 2);
});

// ── W7-1a - announce on every path (WINDOWS_COMPILE_1_7.md section 4.1) ───────
// The hold used to be announced only by a FREE pump, after the first frame.
// Two paths got no label at all: a pick or toggle that landed while the render
// token was held (H3 - a settle parked on its fence; the pump is not even
// scheduled then), and anything before the first frame (H1 - the splash).
//
// The harness is W7-0 REVIEW3's: boot on the manual stub, let the hero settle,
// then make the next settle's fence never resolve, so the pump is parked
// INSIDE a frame with the token held. `parkWith` is the formula that settle
// draws - the live, warm formula while parked.
async function bootParked(parkWith) {
  const s = stubGpu("manual");
  const holds = [];
  const p = await createPreview(makeGpuCanvas(), {
    gpu: s.gpu,
    host: { os: "linux" },
    hostRule: true,
    onCompileHold: (...a) => holds.push(a),
  });
  booted.push(p);
  p.setFormula(bulb());
  await until(() => s.asyncBuilds.length > 0);
  for (const b of s.asyncBuilds) b.resolve();
  assert.ok(await until(() => p.renderInfo().frames >= 1), "the boot hero draws");
  await tick(1500);
  for (const b of s.asyncBuilds) b.resolve();
  await tick(300);
  const q = s.device.queue;
  const held = [];
  q.onSubmittedWorkDone = () => new Promise((r) => held.push(r));
  p.setFormula(parkWith ?? bulb()); // same features as the hero: a full settle, no compile
  assert.ok(await until(() => held.length > 0, 3000), "a settle is parked on its fence");
  assert.equal(p.renderOwner(), "pump", "the pump holds the render token");
  const free = () => {
    q.onSubmittedWorkDone = async () => {};
    for (const r of held) r();
  };
  return { s, p, holds, free };
}
const menger = () => clone(PRESETS.find((f) => f.name === "Menger"));

test("W7-1a: the boot hero's hold is announced before the first frame, tagged boot; a later pick's is not", async () => {
  const s = stubGpu("manual"); // the hero's compile parks until the test lands it
  const holds = [];
  const p = await createPreview(makeGpuCanvas(), {
    gpu: s.gpu,
    host: { os: "linux" },
    hostRule: true,
    onCompileHold: (...a) => holds.push(a),
  });
  booted.push(p);
  p.setFormula(bulb());
  assert.ok(await until(() => holds.length > 0), "the hold is announced in boot mode");
  assert.deepEqual(holds, [[true, "formula", { boot: true, busy: false }]]);
  assert.equal(p.renderInfo().frames, 0, "…before any frame was drawn");
  // A second pick during the splash rides the SAME hold (no re-announce).
  p.setFormula(menger());
  await tick(50);
  assert.equal(holds.length, 1, "one hold across both boot picks");
  // The compile lands: the hold releases, then the first frame draws.
  assert.ok(await until(() => {
    for (const b of s.asyncBuilds) b.resolve();
    return p.renderInfo().frames >= 1;
  }), "the first frame draws");
  assert.deepEqual(holds[1], [false], "released once, with no tag");
  assert.equal(holds.length, 2);
  // After the first frame a hold is a browse hold.
  await tick(1500);
  for (const b of s.asyncBuilds) b.resolve();
  await tick(300);
  const n = holds.length;
  p.setFormula(clone(PRESETS.find((f) => f.objects?.length))); // a scene: its own specialized variant, cold
  assert.ok(await until(() => holds.length > n), "the browse pick is announced");
  assert.deepEqual(holds[n], [true, "shape", { boot: false, busy: false }]);
  assert.ok(await until(() => {
    for (const b of s.asyncBuilds) b.resolve();
    return holds.at(-1)[0] === false;
  }), "…and released when its compile lands");
});

test("W7-1a: a cold pick while a settle is parked on its fence is announced on the next tick, not after the fence", async () => {
  const { s, p, holds, free } = await bootParked();
  const n = holds.length;
  const frames = p.renderInfo().frames;
  const compiles = compileNames(p).length;
  p.setFormula(menger()); // cold: needs a compile
  assert.equal(holds.length, n, "never announced from inside the setter (the app is not re-entered)");
  assert.ok(await until(() => holds.length > n, 500), "announced while the token is still held");
  assert.deepEqual(holds[n], [true, "formula", { boot: false, busy: true }]);
  assert.equal(p.renderOwner(), "pump", "the old settle is STILL parked");
  assert.equal(p.renderInfo().frames, frames, "no frame drew in between");
  assert.equal(compileNames(p).length, compiles, "the announce kicks no compile: that waits for a free pump");
  // More edits while parked ride the same hold.
  p.requestDraw();
  p.setColoring(p.getColoring());
  await tick(100);
  assert.equal(holds.length, n + 1, "one announce per hold");
  // The fence resolves: the free pump kicks the compile (no second announce)
  // and releases the hold when it lands.
  free();
  assert.ok(await until(() => {
    for (const b of s.asyncBuilds) b.resolve();
    return holds.at(-1)[0] === false;
  }), "the hold is released when the pick's compile lands");
  assert.equal(holds.length, n + 2, "exactly one announce and one release");
  assert.ok(compileNames(p).length > compiles, "the real compile was kicked by the free pump");
  assert.ok(await until(() => p.renderInfo().frames > frames + 1), "the pick draws");
});

test("W7-1a: a pump that reaches its `busy` return (scheduled before another owner took the token) announces before it bails", async () => {
  const s = stubGpu("manual");
  const holds = [];
  const p = await createPreview(makeGpuCanvas(), {
    gpu: s.gpu,
    host: { os: "linux" },
    hostRule: true,
    onCompileHold: (...a) => holds.push(a),
  });
  booted.push(p);
  p.setFormula(bulb());
  await until(() => s.asyncBuilds.length > 0);
  for (const b of s.asyncBuilds) b.resolve();
  assert.ok(await until(() => p.renderInfo().frames >= 1), "the boot hero draws");
  await tick(1500);
  for (const b of s.asyncBuilds) b.resolve();
  assert.ok(await until(() => p.renderOwner() === null && p.renderInfo().skip !== "drew", 3000), "the pump is idle");
  const n = holds.length;
  p.setFormula(menger()); // free: this schedules a PUMP tick, not the peek
  const tok = p.tryAcquireRender("test"); // …and a Save / thumbnail batch takes the token first
  assert.notEqual(tok, null);
  try {
    assert.ok(await until(() => holds.length > n, 500), "announced from the pump's own busy return");
    assert.deepEqual(holds[n], [true, "formula", { boot: false, busy: true }]);
    assert.equal(p.renderInfo().skip, "busy", "the pump bailed busy");
  } finally {
    p.releaseRender(tok); // hands the pump back (a held token would wedge the quiesce test)
  }
  assert.ok(await until(() => {
    for (const b of s.asyncBuilds) b.resolve();
    return holds.at(-1)[0] === false;
  }), "the free pump compiles and releases");
  assert.equal(holds.length, n + 2);
});

test("W7-1a: the parked announce is a prediction - nothing for a warm pick, and a hold the free pump finds warm is released on its first tick", async () => {
  const { p, holds, free } = await bootParked();
  const n = holds.length;
  // Warm: the same formula again. Parked, needs a frame, needs no compile.
  p.setFormula(bulb());
  await tick(100);
  assert.equal(holds.length, n, "a warm pick announces nothing while parked");
  // Cold, announced - then the user goes back to the warm one before the
  // fence resolves. The pump's own check clears the hold; no compile runs.
  p.setFormula(menger());
  assert.ok(await until(() => holds.length > n, 500));
  assert.equal(holds[n][2].busy, true);
  const compiles = compileNames(p).length;
  p.setFormula(bulb());
  free();
  assert.ok(await until(() => holds.at(-1)[0] === false), "released by the free pump");
  assert.equal(holds.length, n + 2);
  assert.equal(compileNames(p).length, compiles, "nothing was compiled for the abandoned pick");
});

test("W7-1a S17: the parked verdict is memoised per formula / coloring version", async () => {
  // frameFeatures reads formula.hybrid: count those reads to see the verdict
  // being rebuilt (or not) while the pump is parked.
  let reads = 0;
  const f = bulb();
  Object.defineProperty(f, "hybrid", {
    get() {
      reads++;
      return undefined;
    },
    enumerable: true,
    configurable: true,
  });
  const { p, holds, free } = await bootParked(f);
  // createPreview's own 2 s post-boot prewarm nudge reads the features once;
  // let it pass so every read counted below is the parked verdict's.
  await tick(600);
  const n = holds.length;
  const r0 = reads;
  p.requestDraw(); // e.g. an orbit while parked
  await tick(50);
  const r1 = reads;
  assert.ok(r1 > r0, "the first parked tick builds the verdict");
  for (let i = 0; i < 8; i++) {
    p.requestDraw();
    await tick(10);
  }
  assert.equal(reads, r1, "later parked ticks re-read the cached verdict");
  p.setColoring(p.getColoring()); // a coloring push: a new version
  await tick(50);
  const r2 = reads;
  assert.ok(r2 > r1, "a coloring push rebuilds it once");
  p.requestDraw();
  await tick(50);
  assert.equal(reads, r2);
  p.setFormula(f); // a formula push (the app re-pushes one object it edited in place)
  await tick(50);
  assert.ok(reads > r2, "a formula push rebuilds it once");
  assert.equal(holds.length, n, "all warm: nothing was announced");
  free();
  await tick(100);
});

test("W7-1a: source pins - the announce is not browse-gated, the busy return announces first, and the peek is rAF-deferred", () => {
  const code = src.replace(/\/\/[^\n]*/g, ""); // code only - the comments name the old gate
  assert.doesNotMatch(code, /browseMode\s*&&\s*!compileHolding/, "no `browseMode &&` gate on the announce");
  assert.match(code, /if \(!compileHolding\) \{\s*announceHold\(ff, false\);\s*setSkip\("compile-announce"\);/);
  // Before the `busy` return, as the plan words it.
  assert.match(code, /if \(busy \|\| !formula\) \{\s*if \(busy\) announceWhileBusy\(\);\s*setSkip\(busy \? "busy" : "no-formula"\);\s*return;/);
  // The prediction is needsCompile(), behind the version memo.
  assert.match(code, /function announceWhileBusy\(\) \{\s*if \(compileHolding \|\| !needsDraw \|\| !formula\) return;\s*if \(warmAtVersion === featVersion\) return;\s*if \(!needsCompile\(formula\)\) \{\s*warmAtVersion = featVersion;\s*return;\s*\}\s*announceHold\(frameFeatures\(formula\), true\);/);
  // scheduleDraw never announces synchronously: it arms one rAF.
  assert.match(code, /busyPeekArmed = true;\s*requestAnimationFrame\(busyPeek\);/);
  assert.match(code, /\{ boot: !browseMode, busy: parked \}/);
  // Both pushes bump the version; a recovered device forgets the verdict.
  assert.equal((code.match(/featVersion\+\+;/g) ?? []).length, 2, "setFormula + setColoring");
  assert.match(code, /compileHolding = false;\s*warmAtVersion = -1;/);
});

test("#910 item 5: quiesce every stub-booted preview (their pumps must not outlive the rAF stub)", async () => {
  for (const p of booted) await p.setOffline(true);
  await tick(30);
});
