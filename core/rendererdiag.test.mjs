// #730 — runtime hygiene pins for createRenderer's diagnostics + write paths,
// against a stub WebGPU device (no GPU in CI — the streamlines.test.mjs
// precedent). Three contracts:
//
//   1. diag.compiles / diag.events are bounded rings (DIAG_CAP newest kept,
//      shed records counted in diag.dropped) — a browse-heavy tab left open
//      for days must not ratchet memory or grow getDiag() without bound.
//   2. timedPipelineAsync touches NO device error scopes (the scope stack is
//      device-GLOBAL and LIFO; two concurrent compiles holding scopes across
//      their awaits popped each other's, misattributing validation errors),
//      and a rejection is attributed to the compile that actually failed even
//      when concurrent builds settle out of order.
//   3. A writeScene that THROWS (op-cap overflow / unknown op) leaves the
//      frameLeafIds/frameOps variant latch describing the PREVIOUS scene —
//      the one still in the GPU buffers — not the rejected one.
import test from "node:test";
import assert from "node:assert/strict";
import { createRenderer, DIAG_CAP, generalKey } from "./renderer.js";
import { stubGpu } from "./__fixtures__/stubgpu.mjs";
import { createGapTracker } from "./compilegap.js";

// createRenderer reads the WebGPU usage-flag enums off the global; Node has
// none. Values are opaque to the code under test (OR'd into descriptors the
// stub ignores), so any distinct set will do.
globalThis.GPUBufferUsage ??= {
  STORAGE: 128,
  COPY_DST: 8,
  COPY_SRC: 4,
  UNIFORM: 64,
  MAP_READ: 1,
};
globalThis.GPUTextureUsage ??= {
  COPY_DST: 2,
  TEXTURE_BINDING: 4,
  RENDER_ATTACHMENT: 16,
  COPY_SRC: 1,
};
globalThis.GPUMapMode ??= { READ: 1 };

const feat = (over = {}) => ({
  numericDE: false,
  leaves: null,
  coloring: false,
  scene: false,
  hybrid: false,
  morph: false,
  df64: false,
  ops: [],
  ...over,
});

// Sync compiles record their diag entry from popErrorScope().then(...) — one
// microtask late by design. Let those land before asserting.
const settle = () => new Promise((r) => setImmediate(r));

test("#730 diag.compiles/diag.events are bounded rings that keep the newest records", async () => {
  const s = stubGpu("reject");
  const r = await createRenderer(null, { gpu: s.gpu });
  const N = DIAG_CAP + 25;
  // Every prewarm of the same (never-cached — the build always rejects) key
  // records one compile rec + one compile-error event.
  for (let i = 0; i < N; i++) await r.prewarmMarchFor(feat());
  const d = r.getDiag();
  assert.equal(d.compiles.length, DIAG_CAP, "compiles capped at DIAG_CAP");
  assert.equal(d.events.length, DIAG_CAP, "events capped at DIAG_CAP");
  assert.equal(d.dropped.compiles, 25, "shed compile records are counted");
  assert.equal(d.dropped.events, 25, "shed event records are counted");
  // The ring keeps the NEWEST end — the last record is the last failure.
  assert.equal(d.compiles[DIAG_CAP - 1].error, "forced-fail " + N);
  assert.equal(d.compiles[0].error, "forced-fail 26");
  assert.equal(d.events[DIAG_CAP - 1].kind, "compile-error");
  assert.equal(d.events[DIAG_CAP - 1].detail.error, "forced-fail " + N);
});

test("#730 concurrent async compiles: no device error scopes, rejections attributed to the failing compile", async () => {
  const s = stubGpu("manual");
  const r = await createRenderer(null, { gpu: s.gpu });
  const pA = r.prewarmMarchFor(feat({ ops: [1] })); // key 0:1:-
  const pB = r.prewarmMarchFor(feat({ ops: [2] })); // key 0:2:-
  assert.equal(s.asyncBuilds.length, 2, "both builds in flight concurrently");
  // Settle OUT of order: B (started second) succeeds first, then A fails.
  // Under the old device-global scope window this ordering popped A's scope
  // from B's await — the exact misattribution the fix removes.
  s.asyncBuilds[1].resolve();
  await pB;
  s.asyncBuilds[0].reject("bad A shader");
  await pA; // prewarm swallows the rejection after recording it
  const d = r.getDiag();
  const recA = d.compiles.find((c) => c.name === "prewarm:0:1:-");
  const recB = d.compiles.find((c) => c.name === "prewarm:0:2:-");
  assert.ok(recA && recB, "both compiles recorded");
  assert.equal(recB.ok, true, "the succeeding compile reports ok");
  assert.equal(recB.error, undefined, "…and carries no error");
  assert.equal(recA.ok, false, "the failing compile reports the failure");
  assert.match(recA.error, /bad A shader/, "…with ITS OWN message");
  assert.equal(
    s.scopeCalls.length,
    0,
    "the async compile path must not touch device error scopes at all " +
      "(createRenderPipelineAsync reports failure via rejection; a scope " +
      "held across the await interleaves with concurrent compiles)",
  );
});

test("#730 a throwing writeScene leaves the variant latch consistent with the GPU buffers", async () => {
  const s = stubGpu();
  const r = await createRenderer(null, { gpu: s.gpu });
  const tr = { origin: [0, 0, 0], uscale: 1, rot: [0, 0, 0] };
  r.writeScene([{ objType: 1, transform: tr }]); // box → leaf id 1
  const cam = {
    fov: 1,
    dist: 4,
    target: [0, 0, 0],
    basis: () => ({
      eye: [0, 0, 4],
      fwd: [0, 0, -1],
      right: [1, 0, 0],
      up: [0, 1, 0],
    }),
  };
  const payload = {
    res: [8, 8],
    cam,
    iters: 4,
    opCount: 0,
    addC: false,
    maxSteps: 16,
    bailout: 4,
    eps: 1e-3,
    objectCount: 1,
  };
  r.writeGlobals(payload); // latches activeFeat from frameLeafIds/frameOps
  const target = {
    getCurrentTexture: () => ({ width: 8, height: 8, createView: () => ({}) }),
  };
  r.drawTo(target); // sync-compiles the scene's specialized variant
  await settle();
  const variants = () =>
    r.getDiag().compiles.filter((c) => c.name.startsWith("variant:"));
  assert.equal(variants().length, 1);
  assert.match(
    variants()[0].name,
    /:1$/,
    "the variant key carries the box scene's leaf-id set",
  );

  // A scene with a DIFFERENT leaf (sphere → id 2) whose op concat overflows
  // MAX_OPS: writeScene must throw AND must not move the latch.
  const tooMany = Array.from({ length: r.MAX_OPS + 1 }, () => ({
    key: "boxFold",
    values: [1, 0, 0],
  }));
  assert.throws(
    () =>
      r.writeScene([
        { objType: 2, transform: tr },
        { objType: 0, ops: tooMany, transform: tr },
      ]),
    /cap/,
  );

  // Re-latch + redraw: activeFeat must still describe the BOX scene, so the
  // cached variant is reused — no new "variant:" compile. Before the fix,
  // frameLeafIds was assigned ([2]) BEFORE the throwing validation loop, so
  // this draw compiled (and marched) a sphere-leaf variant against buffers
  // still holding the box scene.
  r.writeGlobals(payload);
  r.drawTo(target);
  await settle();
  assert.equal(
    variants().length,
    1,
    "a rejected scene must not re-key the march variant",
  );
});

// ── #910 item 0 — diag record shape (t0/concurrent/bytes) + getInFlightCompiles ──
// docs/rca/rca-issue-910-windows-compile-freeze.md §2.4: additive fields that
// split H-S4 (were compiles concurrent?) from H-S1 (did the case-body volume
// alone explain the time?), and give the device-lost note something to say
// about compiles still parked when the device went away.

test("#910 an async compile record carries numeric t0, concurrent (warmT0.size at start), and bytes (the WGSL length)", async () => {
  const s = stubGpu();
  const r = await createRenderer(null, { gpu: s.gpu });
  await r.prewarmMarchFor(feat({ ops: [1] }));
  const rec = r.getDiag().compiles.find((c) => c.name === "prewarm:0:1:-");
  assert.ok(rec, "compile recorded");
  assert.equal(typeof rec.t0, "number");
  assert.ok(rec.t0 >= 0);
  assert.equal(
    rec.concurrent,
    0,
    "nothing else was parked in createRenderPipelineAsync when this one started",
  );
  assert.equal(
    rec.bytes,
    s.moduleCodeLengths[s.moduleCodeLengths.length - 1],
    "bytes is the length of the WGSL text handed to createShaderModule",
  );
});

test("#910 concurrent counts the OTHER compiles already PARKED (warmT0), not merely queued (marchWarms)", async () => {
  const s = stubGpu("manual");
  const r = await createRenderer(null, { gpu: s.gpu });
  const pA = r.prewarmMarchFor(feat({ ops: [1] })); // key 0:1:- — starts alone
  const pB = r.prewarmMarchFor(feat({ ops: [2] })); // key 0:2:- — starts while A is still parked
  assert.equal(s.asyncBuilds.length, 2, "both builds in flight concurrently");
  s.asyncBuilds[0].resolve();
  await pA;
  s.asyncBuilds[1].resolve();
  await pB;
  const recA = r.getDiag().compiles.find((c) => c.name === "prewarm:0:1:-");
  const recB = r.getDiag().compiles.find((c) => c.name === "prewarm:0:2:-");
  assert.equal(recA.concurrent, 0);
  assert.equal(
    recB.concurrent,
    1,
    "A was already parked (in warmT0) when B's compile started",
  );
});

test("#910 latched (serial, item 2): three queued warms each record concurrent=0 — queued-but-not-started jobs must NOT inflate it", async () => {
  const s = stubGpu("manual");
  const r = await createRenderer(null, { gpu: s.gpu });
  r.setSlowGpu(true);
  // All three are requested (and so added to marchWarms) up front, but the
  // serial queue (item 2) means only ONE is ever truly parked in
  // createRenderPipelineAsync at a time. The bug this guards against: reading
  // marchWarms.size (which already holds all three the instant they're
  // requested) reported concurrent=3 for a session where exactly one compile
  // ran — warmT0.size must read 0 for every one of them.
  const p1 = r.prewarmMarchFor(feat({ ops: [1] }));
  const p2 = r.prewarmMarchFor(feat({ ops: [2] }));
  const p3 = r.prewarmMarchFor(feat({ ops: [3] }));
  assert.equal(
    s.asyncBuilds.length,
    1,
    "only ONE compile has actually started",
  );
  s.asyncBuilds[0].resolve();
  await p1;
  await settle();
  assert.equal(
    s.asyncBuilds.length,
    2,
    "the second starts only once the first settles",
  );
  s.asyncBuilds[1].resolve();
  await p2;
  await settle();
  assert.equal(s.asyncBuilds.length, 3);
  s.asyncBuilds[2].resolve();
  await p3;
  const names = ["prewarm:0:1:-", "prewarm:0:2:-", "prewarm:0:3:-"];
  for (const name of names) {
    const rec = r.getDiag().compiles.find((c) => c.name === name);
    assert.ok(rec, `${name} recorded`);
    assert.equal(
      rec.concurrent,
      0,
      `${name} must read concurrent=0 while gated`,
    );
  }
});

test("#910 warmT0 is keyed uniquely, not by name: two overlapping compiles sharing a name (createSplatCapture, undeduped) don't clobber each other", async () => {
  const s = stubGpu("manual");
  const r = await createRenderer(null, { gpu: s.gpu });
  const feature = feat({ ops: [1] });
  // createSplatCapture has NO marchVariants/marchWarms dedupe — two calls for
  // the SAME feature compile the SAME "capture:<key>" name twice, concurrently.
  const c1 = r.createSplatCapture(feature, 4).catch(() => {});
  const c2 = r.createSplatCapture(feature, 4).catch(() => {});
  assert.equal(
    s.asyncBuilds.length,
    2,
    "both captures started their OWN createRenderPipelineAsync",
  );
  const captureKeys1 = r
    .getInFlightCompiles()
    .filter((c) => c.key.startsWith("capture:"));
  assert.equal(
    captureKeys1.length,
    2,
    "both in-flight compiles are visible despite sharing a diag name",
  );
  s.asyncBuilds[0].resolve();
  await settle();
  const captureKeys2 = r
    .getInFlightCompiles()
    .filter((c) => c.key.startsWith("capture:"));
  assert.equal(
    captureKeys2.length,
    1,
    "settling ONE must not delete the OTHER's still-in-flight entry (the bare-name-key bug)",
  );
  s.asyncBuilds[1].resolve();
  await Promise.allSettled([c1, c2]);
  assert.equal(
    r.getInFlightCompiles().filter((c) => c.key.startsWith("capture:")).length,
    0,
    "both cleared once both settled",
  );
});

test("#910 a sync compile record carries t0 and bytes but NOT concurrent (a sync build blocks — warmT0.size says nothing about it)", async () => {
  const s = stubGpu();
  const r = await createRenderer(null, { gpu: s.gpu });
  const tr = { origin: [0, 0, 0], uscale: 1, rot: [0, 0, 0] };
  r.writeScene([{ objType: 1, transform: tr }]); // box → leaf id 1
  const cam = {
    fov: 1,
    dist: 4,
    target: [0, 0, 0],
    basis: () => ({
      eye: [0, 0, 4],
      fwd: [0, 0, -1],
      right: [1, 0, 0],
      up: [0, 1, 0],
    }),
  };
  const payload = {
    res: [8, 8],
    cam,
    iters: 4,
    opCount: 0,
    addC: false,
    maxSteps: 16,
    bailout: 4,
    eps: 1e-3,
    objectCount: 1,
  };
  r.writeGlobals(payload);
  const target = {
    getCurrentTexture: () => ({ width: 8, height: 8, createView: () => ({}) }),
  };
  r.drawTo(target); // sync-compiles the scene's specialized "variant:" pipeline
  await settle();
  const rec = r.getDiag().compiles.find((c) => c.name.startsWith("variant:"));
  assert.ok(rec);
  assert.equal(typeof rec.t0, "number");
  assert.ok(
    s.moduleCodeLengths.includes(rec.bytes),
    "bytes is the length of a WGSL text actually handed to createShaderModule",
  );
  assert.equal(
    Object.prototype.hasOwnProperty.call(rec, "concurrent"),
    false,
    "sync records never carry concurrent",
  );
});

test("#910 getInFlightCompiles() reports a parked compile with growing ms, and is empty once it settles", async () => {
  const s = stubGpu("manual");
  const r = await createRenderer(null, { gpu: s.gpu });
  const p = r.prewarmMarchFor(feat({ ops: [1] }));
  assert.equal(
    s.asyncBuilds.length,
    1,
    "the compile is parked in createRenderPipelineAsync",
  );
  const first = r.getInFlightCompiles();
  assert.equal(first.length, 1);
  assert.equal(first[0].key, "prewarm:0:1:-");
  assert.ok(first[0].ms >= 0 && Number.isFinite(first[0].ms));
  await new Promise((res) => setTimeout(res, 15));
  const second = r.getInFlightCompiles();
  assert.equal(second.length, 1);
  assert.ok(
    second[0].ms >= first[0].ms,
    "elapsed ms grows while the compile stays parked",
  );
  s.asyncBuilds[0].resolve();
  await p;
  assert.equal(
    r.getInFlightCompiles().length,
    0,
    "settling clears the compile out of getInFlightCompiles()",
  );
});

test("#910 the device-lost note carries inFlightCompiles — triage for what was still parked when the device went away", async () => {
  const s = stubGpu("manual");
  const r = await createRenderer(null, { gpu: s.gpu });
  const p1 = r.prewarmMarchFor(feat({ ops: [1] }));
  const p2 = r.prewarmMarchFor(feat({ ops: [2] }));
  assert.equal(
    s.asyncBuilds.length,
    2,
    "two compiles parked when the device is lost",
  );
  s.loseDevice({
    reason: "unknown",
    message: "A valid external Instance reference no longer exists",
  });
  await settle();
  const ev = r.getDiag().events.find((e) => e.kind === "device-lost");
  assert.ok(ev, "device-lost note recorded");
  assert.equal(ev.detail.reason, "unknown");
  const keys = ev.detail.inFlightCompiles.map((c) => c.key).sort();
  assert.deepEqual(keys, ["prewarm:0:1:-", "prewarm:0:2:-"]);
  for (const c of ev.detail.inFlightCompiles)
    assert.ok(c.ms >= 0 && Number.isFinite(c.ms));
  // Never let the two stall timers/parked promises hold the test process open.
  s.asyncBuilds[0].reject("cleanup");
  s.asyncBuilds[1].reject("cleanup");
  await Promise.allSettled([p1, p2]);
});

// ── #910 item 0 — device.queue.submit wrap (renderer.lastSubmitAt) ─────────
// preview.js's device-lost-fallback note (H-K2: TDR needs a dispatch) reads
// this; pinned here since it had no gate at all.

test("#910 device.queue.submit advances renderer.lastSubmitAt", async () => {
  const s = stubGpu();
  const r = await createRenderer(null, { gpu: s.gpu });
  assert.equal(r.lastSubmitAt, null, "no submit has happened yet");
  s.device.queue.submit([]);
  assert.equal(typeof r.lastSubmitAt, "number");
  assert.ok(r.lastSubmitAt >= 0);
});

test("#910 the submit wrap does not throw when the device has no queue.submit at all", async () => {
  const s = stubGpu();
  delete s.device.queue.submit; // a minimal/headless stub that never got one
  await assert.doesNotReject(createRenderer(null, { gpu: s.gpu }));
});

test("#910 the submit wrap installs at MOST ONCE per device — a second renderer on the same device shares lastSubmitAt, not a fresh null", async () => {
  const s = stubGpu();
  const r1 = await createRenderer(null, { gpu: s.gpu });
  const sharedDevice = s.device; // the one device requestDevice() has minted so far
  const wrappedOnce = sharedDevice.queue.submit;
  // #910 item 4 (R55): stubGpu now mints a FRESH device per requestDevice()
  // call (so a later recovery test doesn't "recover" onto an already-lost
  // one), so forcing a SECOND createRenderer onto the SAME device object —
  // exactly what item 5's device-loss recovery does — needs an adapter that
  // hands the existing device back instead of minting another.
  const reuseGpu = {
    requestAdapter: async () => ({
      isFallbackAdapter: false,
      info: {
        vendor: "stub",
        architecture: "t",
        device: "d",
        description: "x",
      },
      requestDevice: async () => sharedDevice,
    }),
    getPreferredCanvasFormat: () => "rgba8unorm",
  };
  const r2 = await createRenderer(null, { gpu: reuseGpu });
  assert.equal(
    sharedDevice.queue.submit,
    wrappedOnce,
    "the second createRenderer did not wrap submit again",
  );
  sharedDevice.queue.submit([]);
  assert.ok(typeof r1.lastSubmitAt === "number" && r1.lastSubmitAt >= 0);
  assert.equal(
    r1.lastSubmitAt,
    r2.lastSubmitAt,
    "both renderer instances read the SAME device-level timestamp",
  );
});

// ── #910 item 4 — prefer the specialized march variant over the general one
// on a slow GPU (docs/rca/rca-issue-910-windows-compile-freeze.md §4.3 step 1) ──
// Cases (a)-(d) as specified.

const flatCam = {
  fov: 1,
  dist: 4,
  target: [0, 0, 0],
  basis: () => ({
    eye: [0, 0, 4],
    fwd: [0, 0, -1],
    right: [1, 0, 0],
    up: [0, 1, 0],
  }),
};
const flatPayload = () => ({
  res: [8, 8],
  cam: flatCam,
  iters: 4,
  opCount: 0,
  addC: false,
  maxSteps: 16,
  bailout: 4,
  eps: 1e-3,
  objectCount: 0, // flat, not a scene
});
// Latches activeFeat to the FLAT shape feat() above describes (ops:[],
// scene:false, leaves:null, …) so generalKey(activeFeat) === "g0" and
// keyFor(activeFeat) === keyFor(feat()) — required for the sync-fallback
// (activeMarch) cases, which read activeFeat rather than a caller-supplied
// feature object.
function latchFlat(r) {
  r.writeOps([]); // frameOps = [] — matches feat().ops
  r.writeGlobals(flatPayload());
}
const flatTarget = {
  getCurrentTexture: () => ({ width: 8, height: 8, createView: () => ({}) }),
};

test("#910 item 4 sanity: generalKey(feat()) is g0 (the flat/no-seam general)", () => {
  assert.equal(generalKey(feat()), "g0");
});

test("#910 item 4 (a) default (general-first): prewarmGeneralFor(flat) returns a promise keyed general:g0", async () => {
  const s = stubGpu("manual");
  const r = await createRenderer(null, { gpu: s.gpu });
  const p = r.prewarmGeneralFor(feat());
  assert.ok(p instanceof Promise, "a cold general starts a compile, not null");
  assert.equal(s.asyncBuilds.length, 1, "one createRenderPipelineAsync in flight");
  s.asyncBuilds[0].resolve();
  await p;
  const rec = r.getDiag().compiles.find((c) => c.name === "general:g0");
  assert.ok(rec, "recorded as a general: compile");
});

test("#910 item 4 (b) setPreferSpecialized(true): a COLD general returns null; the specialized variant lands and marchReadyFor flips true", async () => {
  const s = stubGpu("manual");
  const r = await createRenderer(null, { gpu: s.gpu });
  r.setPreferSpecialized(true);
  assert.equal(
    r.prewarmGeneralFor(feat()),
    null,
    "a cold general is never started under preferSpecialized",
  );
  assert.equal(s.asyncBuilds.length, 0, "no compile queued for the general");
  assert.equal(r.marchReadyFor(feat()), false);
  const p = r.prewarmMarchFor(feat());
  assert.equal(s.asyncBuilds.length, 1, "the specialized compile started instead");
  s.asyncBuilds[0].resolve();
  await p;
  assert.equal(
    r.marchReadyFor(feat()),
    true,
    "marchReadyFor flips true once the specialized variant lands",
  );
  const rec = r.getDiag().compiles.find((c) => c.name === "prewarm:0:-:-");
  assert.ok(rec, "recorded as a prewarm: (specialized) compile");
  assert.equal(
    r.getDiag().compiles.some((c) => c.name.startsWith("general:")),
    false,
    "no general: compile was ever recorded",
  );
});

test("#910 item 4 (c) a general already warm before the flag flips stays usable via the sync path (activeMarch/drawTo) — no needless recompile", async () => {
  const s = stubGpu("manual");
  const r = await createRenderer(null, { gpu: s.gpu });
  const p = r.prewarmGeneralFor(feat());
  s.asyncBuilds[0].resolve();
  await p;
  r.setPreferSpecialized(true);
  latchFlat(r);
  r.drawTo(flatTarget); // sync path: activeMarch() — must reuse the warm general
  await settle();
  assert.equal(
    s.asyncBuilds.length,
    1,
    "no NEW async compile was queued (still just the one from prewarmGeneralFor above — asyncBuilds never shrinks on resolve)",
  );
  const generalCompiles = r
    .getDiag()
    .compiles.filter((c) => c.name.startsWith("general:"));
  assert.equal(
    generalCompiles.length,
    1,
    "still just the one general compile from before the flag flipped",
  );
  const variantCompiles = r
    .getDiag()
    .compiles.filter((c) => c.name.startsWith("variant:"));
  assert.equal(
    variantCompiles.length,
    0,
    "no specialized sync compile either — the warm general served the frame",
  );
});

test("#910 item 4 (d) a general already IN FLIGHT when the flag flips is joined, not abandoned", async () => {
  const s = stubGpu("manual");
  const r = await createRenderer(null, { gpu: s.gpu });
  const p1 = r.prewarmGeneralFor(feat()); // starts the general compile, still parked
  assert.equal(s.asyncBuilds.length, 1);
  r.setPreferSpecialized(true);
  const p2 = r.prewarmGeneralFor(feat());
  assert.equal(p2, p1, "the in-flight general is joined, not abandoned");
  assert.equal(
    s.asyncBuilds.length,
    1,
    "no specialized compile started while the general is still in flight",
  );
  s.asyncBuilds[0].resolve();
  await p1;
  const compiles = r.getDiag().compiles;
  assert.ok(
    compiles.find((c) => c.name === "general:g0"),
    "the general landed",
  );
  assert.equal(
    compiles.filter((c) => c.name.startsWith("prewarm:")).length,
    0,
    "no prewarm: (specialized) compile was ever requested or recorded",
  );
});

// ── #910 item 4 — the activeMarch() SYNC FALLBACK itself (opus review #1
// finding 2): reached by callers that bypass the pump's compile-hold
// (drawTo/export/thumb sync paths). Nothing above exercises it directly —
// cases (a)-(d) all go through the ASYNC prewarm* entry points.

test("#910 item 4: the sync fallback (activeMarch via drawTo) on a COLD flat formula builds the GENERAL by default (preferSpecialized off)", async () => {
  const s = stubGpu();
  const r = await createRenderer(null, { gpu: s.gpu });
  latchFlat(r); // activeFeat = the flat shape (ops:[], scene:false, …) — no prior prewarm
  r.drawTo(flatTarget); // sync fallback — nothing warm yet
  await settle();
  const compiles = r.getDiag().compiles;
  assert.ok(
    compiles.find((c) => c.name === "general:g0"),
    "default (general-first): the sync fallback built the GENERAL",
  );
  assert.equal(
    compiles.filter((c) => c.name.startsWith("variant:")).length,
    0,
    "no specialized sync build was needed",
  );
});

test("#910 item 4: the sync fallback (activeMarch via drawTo) on a COLD flat formula builds the SPECIALIZED variant when preferSpecialized is on", async () => {
  const s = stubGpu();
  const r = await createRenderer(null, { gpu: s.gpu });
  r.setPreferSpecialized(true);
  latchFlat(r);
  r.drawTo(flatTarget); // sync fallback — must NOT reach for the general
  await settle();
  const compiles = r.getDiag().compiles;
  assert.ok(
    compiles.find((c) => c.name === "variant:0:-:-"),
    "preferSpecialized: the sync fallback built the SPECIALIZED variant (keyFor(feat()) === '0:-:-')",
  );
  assert.equal(
    compiles.filter((c) => c.name.startsWith("general:")).length,
    0,
    "no general: compile was ever recorded",
  );
});

// ── #910 item 5 — dispose() ahead of a device swap ──────────────────────────
test("#910 item 5: dispose() destroys the renderer's own buffers + the device, and is idempotent", async () => {
  const s = stubGpu("resolve");
  const destroyed = [];
  const dev0 = s.device;
  const rawCreateBuffer = dev0.createBuffer;
  dev0.createBuffer = (d) => {
    const b = rawCreateBuffer(d);
    b.destroy = () => destroyed.push("buffer:" + d.size);
    return b;
  };
  let devDestroys = 0;
  const rawDestroy = dev0.destroy;
  dev0.destroy = () => {
    devDestroys++;
    rawDestroy();
  };
  const r = await createRenderer(null, { gpu: s.gpu });
  assert.equal(typeof r.dispose, "function");
  r.dispose();
  assert.ok(destroyed.length >= 6, `the six known buffers are destroyed (got ${destroyed.length})`);
  assert.equal(devDestroys, 1, "device.destroy() called once");
  r.dispose(); // idempotent
  assert.equal(devDestroys, 1, "a second dispose() is a no-op");
  const lost = await dev0.lost;
  assert.equal(
    lost.reason,
    "destroyed",
    "the stub's lost resolves 'destroyed' — the reason the verdict ignores",
  );
});

test("#910 item 5: dispose() never throws — a destroy() that throws on an already-lost object is swallowed", async () => {
  const s = stubGpu("resolve");
  const dev0 = s.device;
  const rawCreateBuffer = dev0.createBuffer;
  dev0.createBuffer = (d) => {
    const b = rawCreateBuffer(d);
    b.destroy = () => {
      throw new Error("Destroyed object");
    };
    return b;
  };
  dev0.destroy = () => {
    throw new Error("device already lost");
  };
  const r = await createRenderer(null, { gpu: s.gpu });
  assert.doesNotThrow(() => r.dispose());
});

// ── #908 — the LIVE path never blocks the main thread on a cold variant ─────
// The pump holds frames on its PREDICTED variant (marchReadyFor); a prediction
// gap (#907's envx) then hit activeMarch()'s SYNC fallback every frame — a
// 7-77 s createRenderPipeline on the main thread. Now a live frame after boot
// draws an already-compiled stand-in, kicks the ASYNC build once, and notes
// `march-deferred-landed` for preview.js to repaint. Offscreen targets and
// boot keep the sync build.

// A live canvas: createRenderer(canvas) configures its "webgpu" context and
// draw() presents into it (drawTo(ctx)) — the `live` path, unlike the
// explicit-target drawTo(flatTarget) the #910 cases above use.
function liveCanvas() {
  const ctx = {
    configure() {},
    getCurrentTexture: () => ({ width: 8, height: 8, createView: () => ({}) }),
  };
  const canvas = { width: 8, height: 8, getContext: () => ctx };
  ctx.canvas = canvas;
  return canvas;
}
// Record the FIRST pipeline every command encoder sets — the march pass
// (encodePasses / drawMarchBand set it before bloom/post). Stub pipelines
// are distinct objects per build, so identity says which variant drew.
function marchPipelines(dev) {
  const seen = [];
  dev.createCommandEncoder = () => {
    let first = true;
    return {
      beginRenderPass: () => ({
        setPipeline(p) {
          if (first) seen.push(p);
          first = false;
        },
        setBindGroup() {},
        setScissorRect() {},
        draw() {},
        end() {},
      }),
      finish: () => ({}),
    };
  };
  return seen;
}
const syncCompiles = (r) => r.getDiag().compiles.filter((c) => c.sync);
const events = (r, kind) =>
  r.getDiag().events.filter((e) => e.kind === kind);
// g0 warm + one live frame drawn on it: the state every browse frame is in.
async function warmLiveG0(s, r) {
  const p = r.prewarmGeneralFor(feat());
  s.asyncBuilds[s.asyncBuilds.length - 1].resolve();
  await p;
  latchFlat(r);
  r.draw();
}

test("#908 a live frame whose variant is COLD draws the last live variant, kicks ONE async build and never calls the sync createRenderPipeline", async () => {
  const s = stubGpu("manual");
  const trouble = [];
  const r = await createRenderer(liveCanvas(), {
    gpu: s.gpu,
    onTrouble: (k, d) => trouble.push([k, d]),
  });
  const seen = marchPipelines(s.device);
  await warmLiveG0(s, r);
  const g0 = seen[0];
  assert.ok(g0, "the warm frame drew the g0 pipeline");
  // The prediction gap: the frame's words carry stars (envx) — generalKey is
  // now g256, which nothing prewarmed (the pump predicted g0).
  r.writeGlobals({ ...flatPayload(), light: { stars: 1 } });
  r.draw();
  r.draw(); // the same miss repeats every frame until the compile lands
  r.drawMarchBand(0, 2); // the banded settle path is live too
  await settle();
  assert.equal(syncCompiles(r).length, 0, "no synchronous pipeline build");
  assert.equal(
    s.asyncBuilds.length,
    2,
    "exactly one async build kicked (g0's + the deferred g256)",
  );
  assert.equal(seen.length, 4);
  assert.ok(
    seen.slice(1).every((p) => p === g0),
    "every missed frame drew the stand-in (the g0 pipeline the live canvas drew last)",
  );
  const miss = events(r, "march-deferred");
  assert.equal(miss.length, 1, "one miss note per key, not one per frame");
  assert.deepEqual(miss[0].detail, { key: "g256", standIn: "g0" });
  assert.equal(
    events(r, "march-deferred-landed").length,
    0,
    "nothing landed yet",
  );
  // The compile lands: the landed note fires (preview.js repaints on it) and
  // the next live frame draws the real variant.
  s.asyncBuilds[1].resolve();
  await settle();
  const landed = events(r, "march-deferred-landed");
  assert.equal(landed.length, 1);
  assert.equal(landed[0].detail.key, "g256");
  assert.equal(landed[0].detail.ok, true);
  assert.ok(
    trouble.some(([k, d]) => k === "march-deferred-landed" && d.ok),
    "the landed note reached onTrouble (preview.js's scheduleDraw hook)",
  );
  assert.equal(
    r.marchReadyFor(feat({ envx: true })),
    true,
    "g256 is warm now",
  );
  r.draw();
  assert.notEqual(seen[4], g0, "the next frame drew the landed g256 pipeline");
  assert.equal(s.asyncBuilds.length, 2, "no further compile");
  assert.equal(syncCompiles(r).length, 0);
});

test("#908 a deferred compile that FAILS is never deferred again: the next live miss takes the sync build (the pre-#908 path), not the stand-in", async () => {
  const s = stubGpu("manual");
  const r = await createRenderer(liveCanvas(), { gpu: s.gpu });
  const seen = marchPipelines(s.device);
  await warmLiveG0(s, r);
  r.writeGlobals({ ...flatPayload(), light: { stars: 1 } });
  r.draw();
  assert.equal(r.marchDeferred(), true, "the miss drew a stand-in");
  s.asyncBuilds[1].reject("forced-fail");
  await settle();
  const landed = events(r, "march-deferred-landed");
  assert.equal(landed.length, 1);
  assert.equal(
    landed[0].detail.ok,
    false,
    "landed:false — the variant is not warm",
  );
  // Review round 1: the failed key used to stay latched as "deferred" for
  // the session — leaving the canvas on liveMarch (by then possibly an
  // unrelated shape) with no path back to a real build. Now: the user moves
  // to a warm variant and back, and the failed key is built SYNC once (the
  // honest pre-#908 outcome for a broken shader) — never async again, never
  // a stand-in again.
  latchFlat(r); // back to g0 (warm)
  r.draw();
  assert.equal(r.marchDeferred(), false);
  r.writeGlobals({ ...flatPayload(), light: { stars: 1 } }); // back to the failed key
  r.draw();
  r.draw();
  await settle();
  assert.equal(
    s.asyncBuilds.length,
    2,
    "the doomed compile was NOT kicked async again",
  );
  assert.equal(syncCompiles(r).length, 1, "one sync build of the failed key");
  assert.equal(syncCompiles(r)[0].name, "general:g256");
  assert.equal(
    events(r, "march-deferred").length,
    1,
    "no second deferral of the failed key",
  );
  assert.equal(r.marchDeferred(), false, "the sync-built variant is exact");
  const [g0, standIn, backG0, built, again] = seen;
  assert.equal(standIn, g0, "the miss drew the g0 stand-in");
  assert.equal(backG0, g0);
  assert.notEqual(built, g0, "the sync build's own pipeline drew");
  assert.equal(again, built, "and is warm from then on (no rebuild)");
  assert.equal(seen.length, 5);
});

test("#911 × #908: a deferred live-frame warm that the gated queue ages out and DROPS is not a failed compile — the next live miss defers again (async), never the sync build", async () => {
  const s = stubGpu("manual");
  const r = await createRenderer(liveCanvas(), { gpu: s.gpu });
  const seen = marchPipelines(s.device);
  await warmLiveG0(s, r);
  const g0 = seen[0];
  r.setSlowGpu(true);
  const busy = r.prewarmMarchFor(feat({ ops: [9] })); // occupies the one slot
  await settle();
  assert.equal(s.asyncBuilds.length, 2);
  // The prediction gap: the live frame wants g256 — deferred, URGENT, but
  // parked behind the in-flight compile.
  r.writeGlobals({ ...flatPayload(), light: { stars: 1 } });
  r.draw();
  assert.equal(r.marchDeferred(), true, "the miss drew a stand-in");
  assert.equal(events(r, "march-deferred").length, 1);
  assert.equal(s.asyncBuilds.length, 2, "g256 is queued, not started");
  // The user browses on: two newer holds age the deferred g256 out of the
  // urgent lane (#911), and speculative warms then push the backlog over
  // WARM_PENDING_MAX — g256, now the oldest speculative entry, is dropped.
  r.prewarmMarchFor(feat({ ops: [1] }), { urgent: true });
  r.prewarmMarchFor(feat({ ops: [2] }), { urgent: true });
  assert.deepEqual(
    events(r, "warm-deescalated").map((e) => e.detail.key),
    ["g256"],
  );
  for (let i = 3; i <= 8; i++) r.prewarmMarchFor(feat({ ops: [i] }));
  assert.deepEqual(
    events(r, "warm-dropped").map((e) => e.detail.key),
    ["g256"],
  );
  await settle();
  const landed = events(r, "march-deferred-landed");
  assert.equal(landed.length, 1);
  assert.equal(landed[0].detail.ok, false, "not warm — it never compiled");
  assert.equal(landed[0].detail.dropped, true, "…because it was DROPPED, not because it failed");
  // preview.js repaints on the landed note; the live canvas still wants
  // g256 (the user is back, or never left). A dropped key is NOT in
  // deferFailed: this miss defers AGAIN — a fresh urgent job, a stand-in
  // frame, no createRenderPipeline on the main thread.
  r.draw();
  assert.equal(r.marchDeferred(), true, "a stand-in again, not the sync build");
  assert.equal(seen[seen.length - 1], g0, "the g0 stand-in drew");
  assert.equal(events(r, "march-deferred").length, 2, "deferred a second time");
  assert.equal(syncCompiles(r).length, 0, "no synchronous pipeline build, ever");
  assert.equal(s.asyncBuilds.length, 2, "still queued (the slot is taken)");
  // The slot frees: g256 — the current hold — is the next compile; it lands
  // and the next live frame draws it.
  s.asyncBuilds[1].resolve();
  await busy;
  await settle();
  assert.equal(s.asyncBuilds.length, 3, "g256 took the slot ahead of the older holds");
  s.asyncBuilds[2].resolve();
  await settle();
  const landed2 = events(r, "march-deferred-landed");
  assert.equal(landed2.length, 2);
  assert.equal(landed2[1].detail.ok, true);
  assert.equal(landed2[1].detail.dropped, undefined);
  assert.ok(r.marchReadyFor(feat({ envx: true })), "g256 is warm now");
  r.draw();
  assert.notEqual(seen[seen.length - 1], g0, "the landed g256 pipeline drew");
  assert.equal(r.marchDeferred(), false);
  assert.equal(syncCompiles(r).length, 0);
});

test("#908 the stand-in prefers a warm SPECIALIZED sibling with the same op-set over the last-drawn general", async () => {
  const s = stubGpu("manual");
  const r = await createRenderer(liveCanvas(), { gpu: s.gpu });
  const p = r.prewarmMarchFor(feat()); // "0:-:-" — same shape, different bits
  s.asyncBuilds[0].resolve();
  await p;
  const seen = marchPipelines(s.device);
  await warmLiveG0(s, r); // the live frame itself drew g0 (general preferred)
  r.writeGlobals({ ...flatPayload(), light: { stars: 1 } }); // needs g256
  r.draw();
  await settle();
  assert.equal(syncCompiles(r).length, 0);
  const miss = events(r, "march-deferred");
  assert.deepEqual(miss[0].detail, { key: "g256", standIn: "0:-:-" });
  assert.notEqual(seen[1], seen[0], "the miss drew the sibling, not g0");
});

test("#908 boot (nothing drawn live yet) and OFFSCREEN targets keep the sync build", async () => {
  const s = stubGpu("manual");
  const r = await createRenderer(liveCanvas(), { gpu: s.gpu });
  latchFlat(r);
  r.draw(); // boot: no live variant to stand in — sync, under the splash, as before
  await settle();
  assert.equal(syncCompiles(r).length, 1, "boot took the sync build");
  assert.equal(syncCompiles(r)[0].name, "general:g0");
  assert.equal(s.asyncBuilds.length, 0);
  // Now live on g0; a thumbnail context with a cold key is NOT the live
  // canvas — its caller awaits the warm first, and a stand-in would bake a
  // wrong thumbnail. Sync build, no deferral.
  r.writeGlobals({ ...flatPayload(), light: { stars: 1 } });
  r.drawTo(flatTarget);
  await settle();
  assert.equal(syncCompiles(r).length, 2);
  assert.equal(syncCompiles(r)[1].name, "general:g256");
  assert.equal(
    s.asyncBuilds.length,
    0,
    "no deferred build for an offscreen target",
  );
  assert.equal(events(r, "march-deferred").length, 0);
});

test("#908 without async pipelines (createRenderPipelineAsync absent) a live miss takes the sync build as before", async () => {
  const s = stubGpu("manual");
  const r = await createRenderer(liveCanvas(), { gpu: s.gpu });
  latchFlat(r);
  r.draw(); // sync boot build → live on g0
  delete s.device.createRenderPipelineAsync;
  r.writeGlobals({ ...flatPayload(), light: { stars: 1 } });
  r.draw();
  await settle();
  assert.equal(
    syncCompiles(r).length,
    2,
    "sync fallback, as on any device without async pipelines",
  );
  assert.equal(events(r, "march-deferred").length, 0);
});

// Review round 1 (PR #943): exports drawn on the live canvas — stillBlob's
// accumulateStill (drawAccum without a tile target, banded drawMarchBand) and
// the tiled plate's bands — went through the live path too and inherited the
// stand-in: a feature-less PNG, or a plate whose tiles mixed two shaders once
// the compile landed mid-export. `exact` keeps them on the exact variant.
test("#908 `exact` draws (an export on the live canvas) never take the stand-in: a cold variant is built SYNC, as before #908", async () => {
  const s = stubGpu("manual");
  const r = await createRenderer(liveCanvas(), { gpu: s.gpu });
  const seen = marchPipelines(s.device);
  await warmLiveG0(s, r);
  const g0 = seen[0];
  r.writeGlobals({ ...flatPayload(), light: { stars: 1 } }); // cold g256
  r.drawMarchBand(0, 2, { exact: true }); // a banded export band
  await settle();
  assert.equal(syncCompiles(r).length, 1, "the band sync-built the variant");
  assert.equal(syncCompiles(r)[0].name, "general:g256");
  assert.equal(s.asyncBuilds.length, 1, "no deferred build (g0's only)");
  assert.equal(events(r, "march-deferred").length, 0);
  assert.notEqual(seen[1], g0, "the band drew the exact variant");
  assert.equal(r.marchDeferred(), false);
  // drawAccum without a target but with `exact` (stillBlob's resolve) — the
  // variant is warm now; it draws it, still no deferral.
  r.drawAccum({ exact: true });
  assert.equal(seen[2], seen[1]);
  assert.equal(events(r, "march-deferred").length, 0);
});

test("#908 drawAccum({exact}) on a cold variant sync-builds (no stand-in); the pump's plain drawAccum still defers", async () => {
  const s = stubGpu("manual");
  const r = await createRenderer(liveCanvas(), { gpu: s.gpu });
  const seen = marchPipelines(s.device);
  await warmLiveG0(s, r);
  r.writeGlobals({ ...flatPayload(), light: { stars: 1 } });
  r.drawAccum({ exact: true });
  await settle();
  assert.equal(syncCompiles(r).length, 1);
  assert.equal(syncCompiles(r)[0].name, "general:g256");
  assert.equal(events(r, "march-deferred").length, 0);
  assert.notEqual(seen[1], seen[0], "drew the exact (sync-built) variant");
  // Contrast, same miss on a fresh renderer: the pump's own drawAccum (no
  // `exact`, no target) defers.
  const s2 = stubGpu("manual");
  const r2 = await createRenderer(liveCanvas(), { gpu: s2.gpu });
  const seen2 = marchPipelines(s2.device);
  await warmLiveG0(s2, r2);
  r2.writeGlobals({ ...flatPayload(), light: { stars: 1 } });
  r2.drawAccum();
  await settle();
  assert.equal(syncCompiles(r2).length, 0, "no sync build");
  assert.equal(s2.asyncBuilds.length, 2, "deferred to an async build");
  assert.equal(events(r2, "march-deferred").length, 1);
  assert.equal(seen2[1], seen2[0], "drew the g0 stand-in");
});

test("#908 ensureMarchWarm(): null when the frame's variant is warm, the async build's promise when it is cold; an `exact` draw after awaiting it needs no sync build", async () => {
  const s = stubGpu("manual");
  const r = await createRenderer(liveCanvas(), { gpu: s.gpu });
  const seen = marchPipelines(s.device);
  await warmLiveG0(s, r);
  assert.equal(r.ensureMarchWarm(), null, "g0 is warm: nothing to await");
  r.writeGlobals({ ...flatPayload(), light: { stars: 1 } }); // cold g256
  const p = r.ensureMarchWarm();
  assert.ok(p && typeof p.then === "function", "a promise while cold");
  assert.equal(s.asyncBuilds.length, 2, "kicked the async build");
  assert.equal(r.ensureMarchWarm(), p, "joined, not re-kicked");
  assert.equal(s.asyncBuilds.length, 2);
  s.asyncBuilds[1].resolve();
  await p;
  assert.equal(r.ensureMarchWarm(), null, "warm now");
  r.drawMarchBand(0, 2, { exact: true });
  r.drawAccum({ exact: true, skipMarch: true });
  await settle();
  assert.equal(syncCompiles(r).length, 0, "the export never sync-built");
  assert.notEqual(seen[1], seen[0], "and drew the exact landed variant");
  assert.equal(events(r, "march-deferred").length, 0, "nothing deferred");
});

test("#908 ensureMarchWarm() returns null without async pipelines (the caller's draw then sync-builds, as before)", async () => {
  const s = stubGpu("manual");
  const r = await createRenderer(liveCanvas(), { gpu: s.gpu });
  latchFlat(r);
  delete s.device.createRenderPipelineAsync;
  assert.equal(r.ensureMarchWarm(), null);
  assert.equal(s.asyncBuilds.length, 0);
});

// Review round 1: a settle drawn through a stand-in timed ANOTHER shader —
// preview.js keeps such a frame out of lastFullMs/measuredFor/observeSettleMs
// via marchDeferred(). It tracks the LIVE canvas only: a thumbnail's or an
// export's march never flips it.
test("#908 marchDeferred() is true exactly while the live canvas draws a stand-in; non-live draws never touch it", async () => {
  const s = stubGpu("manual");
  const r = await createRenderer(liveCanvas(), { gpu: s.gpu });
  await warmLiveG0(s, r);
  assert.equal(r.marchDeferred(), false, "a warm live frame");
  r.writeGlobals({ ...flatPayload(), light: { stars: 1 } });
  r.draw();
  assert.equal(r.marchDeferred(), true, "the live miss drew a stand-in");
  r.drawMarchBand(0, 2);
  assert.equal(r.marchDeferred(), true, "banded settle bands too");
  // A thumbnail context with the same cold key sync-builds it (its own
  // path) and does NOT report as the live canvas's stand-in state.
  r.drawTo(flatTarget);
  await settle();
  assert.equal(syncCompiles(r).length, 1, "the thumbnail sync-built g256");
  assert.equal(r.marchDeferred(), true, "untouched by a non-live draw");
  // g256 is warm now (the thumbnail's build landed it): the next live frame
  // draws the exact variant and the flag clears.
  r.draw();
  assert.equal(r.marchDeferred(), false);
  assert.equal(r.marchReadyFor(feat({ envx: true })), true);
});

test("?slowcompile dev knob: opts.compileDelayMs holds an async compile's resolution; absent = no delay", async () => {
  const DELAY = 120;
  const timed = async (opts) => {
    const s = stubGpu(); // async builds resolve at once
    const r = await createRenderer(null, { gpu: s.gpu, ...opts });
    const t0 = performance.now();
    await r.prewarmMarchFor(feat({ ops: [7] }));
    const wall = performance.now() - t0;
    const rec = r.getDiag().compiles.find((c) => c.name === "prewarm:0:7:-");
    return { wall, rec };
  };
  const fast = await timed({});
  const slow = await timed({ compileDelayMs: DELAY });
  assert.ok(fast.rec?.ok && slow.rec?.ok, "both compiles succeed");
  assert.ok(fast.wall < DELAY, `no knob -> no delay (took ${fast.wall} ms)`);
  assert.ok(slow.wall >= DELAY - 5, `knob -> held ~${DELAY} ms (took ${slow.wall} ms)`);
  assert.ok(
    slow.rec.ms >= DELAY - 5,
    "the recorded compile ms includes the delay, like a slow driver",
  );
  const junk = await timed({ compileDelayMs: "abc" });
  assert.ok(junk.wall < DELAY, "a non-numeric knob is ignored");
});

// ── W7-0 - per-compile paint-gap + fence stats on the compile record ──────────
// docs/planning/WINDOWS_COMPILE_1_7.md section 5.9: the renderer wraps every
// ASYNC compile in compileGap.begin/end (the rAF probe runs only while one is
// parked) and stamps the result on diag.compiles[]. A fake clock + rAF keep the
// numbers exact.
function gapRig() {
  let t = 5000;
  let pending = null;
  const tracker = createGapTracker({
    now: () => t,
    raf: (cb) => ((pending = cb), 1),
    caf: () => (pending = null),
    hidden: () => false,
    watchVisibility: () => () => {},
  });
  return {
    tracker,
    frame(ms) {
      t += ms;
      const cb = pending;
      pending = null;
      cb?.(t);
    },
    get looping() {
      return tracker.looping;
    },
  };
}

test("W7-0 a compile record carries worstGapMs + fence stats; the rAF probe runs only while it is parked", async () => {
  const s = stubGpu("manual");
  const g = gapRig();
  const r = await createRenderer(null, { gpu: s.gpu, compileGap: g.tracker });
  assert.equal(g.looping, false, "no probe before any compile");
  const p = r.prewarmMarchFor(feat({ ops: [1] }));
  assert.equal(s.asyncBuilds.length, 1);
  assert.equal(g.looping, true, "probe starts with the compile");
  const fid = g.tracker.fenceStart();
  g.frame(16);
  g.frame(48000); // the compositor froze for 48 s
  g.tracker.fenceEnd(fid, 47990);
  g.frame(20);
  s.asyncBuilds[0].resolve();
  await p;
  assert.equal(g.looping, false, "probe stops when the compile settles");
  const rec = r.getDiag().compiles.find((c) => c.name === "prewarm:0:1:-");
  assert.ok(rec, "compile recorded");
  assert.equal(rec.worstGapMs, 48000, "no 30 s ceiling");
  assert.equal(rec.hiddenDuring, false);
  assert.equal(rec.fencesStarted, 1);
  assert.equal(rec.fencesResolved, 1);
  assert.equal(rec.fenceTimeouts, 0);
  assert.equal(rec.maxFenceWaitMs, 47990);
});

test("W7-0 sync compiles carry no paint stats (the main thread is blocked inside the call)", async () => {
  const s = stubGpu();
  const g = gapRig();
  const r = await createRenderer(null, { gpu: s.gpu, compileGap: g.tracker });
  const tr = { origin: [0, 0, 0], uscale: 1, rot: [0, 0, 0] };
  r.writeScene([{ objType: 1, transform: tr }]);
  r.writeGlobals({
    res: [8, 8],
    cam: {
      fov: 1,
      dist: 4,
      target: [0, 0, 0],
      basis: () => ({
        eye: [0, 0, 4],
        fwd: [0, 0, -1],
        right: [1, 0, 0],
        up: [0, 1, 0],
      }),
    },
    iters: 4,
    opCount: 0,
    addC: false,
    maxSteps: 16,
    bailout: 4,
    eps: 1e-3,
    objectCount: 1,
  });
  r.drawTo({
    getCurrentTexture: () => ({ width: 8, height: 8, createView: () => ({}) }),
  });
  await settle();
  const rec = r.getDiag().compiles.find((c) => c.sync);
  assert.ok(rec, "a sync compile was recorded");
  assert.equal("worstGapMs" in rec, false);
  assert.equal("fencesStarted" in rec, false);
  assert.equal(g.looping, false);
});

test("W7-0 a device loss releases the probe for compiles that will never settle", async () => {
  const s = stubGpu("manual");
  const g = gapRig();
  const r = await createRenderer(null, { gpu: s.gpu, compileGap: g.tracker });
  const p1 = r.prewarmMarchFor(feat({ ops: [1] }));
  const p2 = r.prewarmMarchFor(feat({ ops: [2] }));
  assert.equal(g.tracker.size, 2);
  assert.equal(g.looping, true);
  s.loseDevice({ reason: "unknown", message: "gone" });
  await settle();
  assert.equal(g.tracker.size, 0, "tracking released on device-lost");
  assert.equal(g.looping, false, "the rAF probe cannot outlive the compiles");
  s.asyncBuilds[0].reject("cleanup");
  s.asyncBuilds[1].reject("cleanup");
  await Promise.allSettled([p1, p2]);
});

test("W7-0 compile tokens are unique ACROSS renderers sharing one tracker (post-recovery collision)", async () => {
  const g = gapRig();
  const s1 = stubGpu("manual");
  const r1 = await createRenderer(null, { gpu: s1.gpu, compileGap: g.tracker });
  const p1 = r1.prewarmMarchFor(feat({ ops: [1] }));
  const s2 = stubGpu("manual");
  const r2 = await createRenderer(null, { gpu: s2.gpu, compileGap: g.tracker });
  const p2 = r2.prewarmMarchFor(feat({ ops: [1] })); // same name, fresh renderer
  assert.equal(g.tracker.size, 2, "two in-flight compiles of the same name stay distinct");
  s1.asyncBuilds[0].resolve();
  await p1;
  assert.equal(g.tracker.size, 1, "the first settling does not end the second's tracking");
  s2.asyncBuilds[0].resolve();
  await p2;
  assert.equal(g.tracker.size, 0);
});
