// #910 — the slow-GPU latch: live thumbnail tiles gated behind it, async
// pipeline warms serialized behind it. Windows/D3D12 field report: four
// 30-77 s createRenderPipelineAsync calls stacked while the user browsed
// un-baked presets on a GPU the app had ALREADY latched slow, and Chrome lost
// the device. Two contracts, both BEHAVIORAL against a stub WebGPU device (the
// rendererdiag.test.mjs stub, extended with a canvas context so createPreview
// boots on its WebGPU rung in Node — no GPU, no DOM):
//
//   1. renderer: once setSlowGpu(true), at most ONE createRenderPipelineAsync
//      is in flight; later warms start only after the earlier one settles,
//      still resolve per key, an URGENT warm (the pump's compile-hold) jumps
//      the pending speculative ones, and a failed compile never wedges the
//      queue. Below the latch the #730 concurrency is unchanged. The renderer
//      never latches ITSELF (a raw-engine consumer that never calls setSlowGpu
//      is never queued), and setSlowGpu(false) clears it. A
//      buildWGSL/createShaderModule throw stays a SYNCHRONOUS throw out of
//      prewarmMarchFor. A compile that never settles releases its slot after
//      WARM_STALL_MS (the stall valve) so the queue cannot wedge.
//   2. preview: with the flag set, renderThumbTile for a COLD tile returns
//      null WITHOUT calling the prewarm functions, and the batch's `thumbs`
//      diag event counts it in `skippedSlow`; a cache hit still returns its
//      URL; the flag forwards to the renderer; the pump's own compile-hold
//      requests its variant urgently.
//
// Every test carries a timeout: the contracts here are "X starts / settles
// after Y", so a regression parks an await instead of failing an assert, and
// the documented gate (`node --test core/*.test.mjs`) sets no timeout of its
// own — without this a broken gate would surface as a hung CI job.
//
// Run: node --test core/slowgpu.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { createRenderer } from "./renderer.js";
import { createGapTracker } from "./compilegap.js";

// W7-0: the renderer feeds a compile paint-gap probe (compilegap.js) that re-arms
// requestAnimationFrame while a compile is parked. This file's rAF stand-in is
// setTimeout(0), which a MOCKED clock treats as always due, so a compile left
// parked by an earlier test would spin the probe inside a later test's
// mock.timers.tick(). The probe is not under test here (compilegap.test.mjs and
// rendererdiag.test.mjs pin it), so every renderer in this file gets one whose
// rAF never fires, injected through createRenderer's opts.compileGap.
const inertGap = () =>
  createGapTracker({
    raf: () => 0,
    caf() {},
    now: () => 0,
    hidden: () => false,
    watchVisibility: () => () => {},
  });

// ── Browser-globals shim (see previewpump.test.mjs / rendererdiag.test.mjs) ──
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
if (globalThis.navigator === undefined)
  globalThis.navigator = {
    userAgent: "node",
    maxTouchPoints: 0,
    hardwareConcurrency: 4,
    deviceMemory: 0,
  };
globalThis.window ??= {};
window.matchMedia ??= () => ({ matches: false });
window.devicePixelRatio ??= 1;
window.addEventListener ??= () => {};
// unref'd: while a boot compile is parked the pump re-arms rAF every frame
// ("compiling" — needsDraw stays set), and that chain must not hold the test
// process open once the assertions are done.
globalThis.requestAnimationFrame ??= (cb) => {
  const t = setTimeout(() => cb(performance.now()), 0);
  t.unref?.();
  return t;
};
globalThis.cancelAnimationFrame ??= clearTimeout;

// Stub WebGPU: createRenderPipelineAsync PARKS ("manual" mode) so a test
// controls exactly when each compile settles — that is what makes "second
// starts only after the first settles" observable. `asyncBuilds` is the
// in-order list of compiles the device has been asked to start.
function stubGpu() {
  const asyncBuilds = [];
  const pipeline = () => ({ getBindGroupLayout: () => ({}) });
  const pass = {
    setPipeline() {},
    setBindGroup() {},
    setScissorRect() {},
    draw() {},
    end() {},
  };
  const device = {
    features: [],
    pushErrorScope() {},
    popErrorScope: () => Promise.resolve(null),
    createShaderModule: (d) => ({ code: d?.code || "" }),
    createRenderPipeline: () => pipeline(),
    createRenderPipelineAsync() {
      let res, rej;
      const p = new Promise((a, b) => ((res = a), (rej = b)));
      asyncBuilds.push({
        resolve: () => res(pipeline()),
        reject: (msg) => rej(new Error(msg)),
      });
      return p;
    },
    createBuffer: (d) => ({
      size: d.size,
      mapAsync: async () => {},
      getMappedRange: () => new ArrayBuffer(d.size),
      unmap() {},
      destroy() {},
    }),
    createTexture: () => ({ createView: () => ({}), destroy() {} }),
    createSampler: () => ({}),
    createBindGroup: () => ({}),
    createCommandEncoder: () => ({
      beginRenderPass: () => pass,
      finish: () => ({}),
      copyTextureToBuffer() {},
    }),
    queue: { writeBuffer() {}, submit() {}, async onSubmittedWorkDone() {} },
    addEventListener() {},
    lost: new Promise(() => {}),
  };
  const adapter = {
    isFallbackAdapter: false,
    info: { vendor: "stub", architecture: "t", device: "d", description: "x" },
    features: [],
    limits: {},
    requestDevice: async () => device,
  };
  return {
    gpu: {
      requestAdapter: async () => adapter,
      getPreferredCanvasFormat: () => "rgba8unorm",
    },
    device,
    asyncBuilds,
  };
}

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
// Let queued .then chains run (the serial queue hands off on microtasks).
const tick = () => new Promise((r) => setImmediate(r));
const T = { timeout: 20_000 };

// ── 1. renderer: the serial warm queue ──────────────────────────────────────

test("#910 below the latch, warms still run concurrently (the #730 posture)", T, async () => {
  const s = stubGpu();
  const r = await createRenderer(null, { gpu: s.gpu, compileGap: inertGap() });
  assert.equal(r.slowGpu, false, "boots un-latched");
  r.prewarmMarchFor(feat({ ops: [1] }));
  r.prewarmMarchFor(feat({ ops: [2] }));
  assert.equal(s.asyncBuilds.length, 2, "both compiles in flight at once");
});

test("#910 latched: the second createRenderPipelineAsync starts only after the first settles", T, async () => {
  const s = stubGpu();
  const r = await createRenderer(null, { gpu: s.gpu, compileGap: inertGap() });
  r.setSlowGpu(true);
  assert.equal(r.slowGpu, true);
  const pA = r.prewarmMarchFor(feat({ ops: [1] })); // prewarm:0:1:-
  const pB = r.prewarmMarchFor(feat({ ops: [2] })); // prewarm:0:2:-
  const pG = r.prewarmGeneralFor(feat()); // general:g0 — same queue
  assert.ok(pA && pB && pG, "each key still gets its own promise");
  await tick();
  assert.equal(s.asyncBuilds.length, 1, "only ONE compile in flight");
  // A repeat request for a queued key dedupes onto its promise (unchanged).
  assert.equal(r.prewarmMarchFor(feat({ ops: [2] })), pB);
  s.asyncBuilds[0].resolve();
  await pA;
  assert.ok(r.marchReadyFor(feat({ ops: [1] })), "A landed as a variant");
  await tick();
  assert.equal(s.asyncBuilds.length, 2, "B started once A settled — not before");
  assert.ok(!r.marchReadyFor(feat({ ops: [2] })), "B still compiling");
  s.asyncBuilds[1].resolve();
  await pB;
  assert.ok(r.marchReadyFor(feat({ ops: [2] })));
  await tick();
  assert.equal(s.asyncBuilds.length, 3, "then the general one");
  s.asyncBuilds[2].resolve();
  await pG;
  assert.ok(r.marchReadyFor(feat()), "general variant landed");
  const names = r.getDiag().compiles.map((c) => c.name);
  assert.deepEqual(
    names,
    ["prewarm:0:1:-", "prewarm:0:2:-", "general:g0"],
    "diag `compiles` records are unchanged in shape and in request order",
  );
});

test("#910 latched: a failed compile does not wedge the warms queued behind it", T, async () => {
  const s = stubGpu();
  const r = await createRenderer(null, { gpu: s.gpu, compileGap: inertGap() });
  r.setSlowGpu(true);
  const pA = r.prewarmMarchFor(feat({ ops: [1] }));
  const pB = r.prewarmMarchFor(feat({ ops: [2] }));
  await tick();
  assert.equal(s.asyncBuilds.length, 1);
  s.asyncBuilds[0].reject("bad A shader");
  await pA; // prewarm swallows the rejection after recording it
  await tick();
  assert.equal(s.asyncBuilds.length, 2, "B started after A failed");
  s.asyncBuilds[1].resolve();
  await pB;
  assert.ok(r.marchReadyFor(feat({ ops: [2] })));
  const recA = r.getDiag().compiles.find((c) => c.name === "prewarm:0:1:-");
  assert.equal(recA.ok, false);
  assert.match(recA.error, /bad A shader/, "the failure stays attributed to A");
  assert.ok(
    !r.marchReadyFor(feat({ ops: [1] })),
    "…and a failed key can be re-requested (its marchWarms entry is gone)",
  );
  assert.ok(r.prewarmMarchFor(feat({ ops: [1] })), "re-request returns a fresh promise");
});

test("#910 latching mid-flight: a new warm waits for the compiles already running", T, async () => {
  const s = stubGpu();
  const r = await createRenderer(null, { gpu: s.gpu, compileGap: inertGap() });
  const pA = r.prewarmMarchFor(feat({ ops: [1] }));
  const pB = r.prewarmMarchFor(feat({ ops: [2] }));
  assert.equal(s.asyncBuilds.length, 2, "two concurrent before the latch");
  r.setSlowGpu(true);
  const pC = r.prewarmMarchFor(feat({ ops: [3] }));
  await tick();
  assert.equal(s.asyncBuilds.length, 2, "C waits for BOTH in-flight compiles");
  s.asyncBuilds[0].resolve();
  await pA;
  await tick();
  assert.equal(s.asyncBuilds.length, 2, "…not just the first");
  s.asyncBuilds[1].resolve();
  await pB;
  await tick();
  assert.equal(s.asyncBuilds.length, 3, "C starts once the GPU is idle");
  s.asyncBuilds[2].resolve();
  await pC;
  assert.ok(r.marchReadyFor(feat({ ops: [3] })));
});

test("#910 the renderer does NOT latch itself on its own >1.5 s slow-compile note", T, async () => {
  // A raw-engine consumer (imposter, the legacy galleries) has no app-side
  // latch and no way to clear one it never asked for — one slow compile
  // there must not turn every cold tile into a blank <img>. The verdict is
  // the consumer's (setSlowGpu); the note keeps firing for whoever listens.
  const s = stubGpu();
  const events = [];
  const r = await createRenderer(null, {
    gpu: s.gpu,
    compileGap: inertGap(),
    onTrouble: (k, d) => events.push([k, d]),
  });
  // Fake the clock across the parked compile: performance.now is what
  // timedPipelineAsync reads either side of the await.
  const realNow = performance.now;
  let offset = 0;
  performance.now = () => realNow.call(performance) + offset;
  try {
    const pA = r.prewarmMarchFor(feat({ ops: [1] }));
    offset = 2000;
    s.asyncBuilds[0].resolve();
    await pA;
  } finally {
    performance.now = realNow;
  }
  assert.ok(
    events.some(([k, d]) => k === "slow-compile" && d.name === "prewarm:0:1:-"),
    "the existing slow-compile note still fires (the app latches off it)",
  );
  assert.equal(r.slowGpu, false, "…but the renderer draws no conclusion");
  r.prewarmMarchFor(feat({ ops: [2] }));
  r.prewarmMarchFor(feat({ ops: [3] }));
  await tick();
  assert.equal(s.asyncBuilds.length, 3, "warms still run concurrently");
});

test("#910 setSlowGpu is a plain setter: false clears it and new warms run concurrently again", T, async () => {
  const s = stubGpu();
  const r = await createRenderer(null, { gpu: s.gpu, compileGap: inertGap() });
  r.setSlowGpu(true);
  assert.equal(r.slowGpu, true);
  r.setSlowGpu(false);
  assert.equal(r.slowGpu, false);
  r.prewarmMarchFor(feat({ ops: [1] }));
  r.prewarmMarchFor(feat({ ops: [2] }));
  assert.equal(s.asyncBuilds.length, 2, "un-latched → concurrent");
});

test("#910 latched: an URGENT warm runs ahead of the speculative ones already pending", T, async () => {
  const s = stubGpu();
  const r = await createRenderer(null, { gpu: s.gpu, compileGap: inertGap() });
  r.setSlowGpu(true);
  const pA = r.prewarmMarchFor(feat({ ops: [1] })); // in flight
  const pB = r.prewarmMarchFor(feat({ ops: [2] })); // pending (Wander / background)
  const pC = r.prewarmMarchFor(feat({ ops: [3] })); // pending
  await tick();
  assert.equal(s.asyncBuilds.length, 1);
  // The user clicks a preset: the pump's compile-hold asks for its variant
  // urgently. It cannot pre-empt A (a createRenderPipelineAsync has no
  // cancel) but it must not wait out B and C.
  const pD = r.prewarmMarchFor(feat({ ops: [4] }), { urgent: true });
  await tick();
  assert.equal(s.asyncBuilds.length, 1, "still one in flight");
  s.asyncBuilds[0].resolve();
  await pA;
  await tick();
  assert.equal(s.asyncBuilds.length, 2, "one started when A settled…");
  s.asyncBuilds[1].resolve();
  await pD;
  assert.ok(r.marchReadyFor(feat({ ops: [4] })), "…and it was D (urgent)");
  assert.ok(!r.marchReadyFor(feat({ ops: [2] })), "B still pending");
  assert.ok(!r.marchReadyFor(feat({ ops: [3] })), "C still pending");
  await tick();
  s.asyncBuilds[2].resolve();
  await pB;
  assert.ok(r.marchReadyFor(feat({ ops: [2] })), "then B in request order");
  await tick();
  s.asyncBuilds[3].resolve();
  await pC;
  assert.ok(r.marchReadyFor(feat({ ops: [3] })));
  assert.deepEqual(
    r.getDiag().compiles.map((c) => c.name),
    ["prewarm:0:1:-", "prewarm:0:4:-", "prewarm:0:2:-", "prewarm:0:3:-"],
    "diag records land in START order (the compile itself is what is timed)",
  );
});

test("#910 latched: re-requesting a PENDING key urgently promotes it (same promise, front of the line)", T, async () => {
  const s = stubGpu();
  const r = await createRenderer(null, { gpu: s.gpu, compileGap: inertGap() });
  r.setSlowGpu(true);
  const pA = r.prewarmMarchFor(feat({ ops: [1] })); // in flight
  const pB = r.prewarmMarchFor(feat({ ops: [2] })); // pending
  const pG = r.prewarmGeneralFor(feat()); // pending — general:g0
  await tick();
  // Wander queued the general variant speculatively; now the user clicks a
  // flat preset and the pump asks for the same key urgently.
  assert.equal(
    r.prewarmGeneralFor(feat(), { urgent: true }),
    pG,
    "dedupes onto the existing promise",
  );
  s.asyncBuilds[0].resolve();
  await pA;
  await tick();
  assert.equal(s.asyncBuilds.length, 2);
  s.asyncBuilds[1].resolve();
  await pG;
  // (marchReadyFor ORs the general key in for a flat feat, so the order is
  // read off the diag `compiles` records — one per SETTLED compile.)
  assert.deepEqual(
    r.getDiag().compiles.map((c) => c.name),
    ["prewarm:0:1:-", "general:g0"],
    "the general variant went before B",
  );
  await tick();
  s.asyncBuilds[2].resolve();
  await pB;
  assert.deepEqual(
    r.getDiag().compiles.map((c) => c.name),
    ["prewarm:0:1:-", "general:g0", "prewarm:0:2:-"],
  );
});

test("#910 latched: a shader-build throw is still a SYNCHRONOUS throw out of prewarmMarchFor", T, async () => {
  const s = stubGpu();
  const r = await createRenderer(null, { gpu: s.gpu, compileGap: inertGap() });
  r.setSlowGpu(true);
  const pA = r.prewarmMarchFor(feat({ ops: [1] })); // occupies the queue
  await tick();
  s.device.createShaderModule = () => {
    throw new Error("module boom");
  };
  assert.throws(
    () => r.prewarmMarchFor(feat({ ops: [2] })),
    /module boom/,
    "text + module are built eagerly; only the pipeline compile is queued",
  );
  assert.equal(s.asyncBuilds.length, 1, "nothing was enqueued for the throw");
  s.asyncBuilds[0].resolve();
  await pA;
  await tick();
  // The queue is intact: the next warm runs.
  s.device.createShaderModule = (d) => ({ code: d?.code || "" });
  r.prewarmMarchFor(feat({ ops: [3] }));
  await tick();
  assert.equal(s.asyncBuilds.length, 2);
});

test("#910 latched: a compile that never settles releases its queue slot after WARM_STALL_MS (stall valve), and the queue is intact after", T, async (t) => {
  // A driver that HANGS the createRenderPipelineAsync promise (the report's
  // Dawn rejected; this is the fragility) must not hold the pump's next
  // compile-hold forever. Only setTimeout is faked: the queue hands off on
  // microtasks / setImmediate (`tick`), which stay real.
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const s = stubGpu();
  const events = [];
  const r = await createRenderer(null, {
    gpu: s.gpu,
    compileGap: inertGap(),
    onTrouble: (k, d) => events.push([k, d]),
  });
  r.setSlowGpu(true);
  const pA = r.prewarmMarchFor(feat({ ops: [1] })); // will hang
  const pB = r.prewarmMarchFor(feat({ ops: [2] })); // pending behind it
  await tick();
  assert.equal(s.asyncBuilds.length, 1);
  t.mock.timers.tick(119_999);
  await tick();
  assert.equal(s.asyncBuilds.length, 1, "under the valve: still waiting on A");
  t.mock.timers.tick(1);
  await tick();
  assert.equal(s.asyncBuilds.length, 2, "at 120 s A's slot is released and B starts");
  const stall = events.find(([k]) => k === "warm-stall");
  assert.ok(stall, "the stall is a diag event");
  assert.equal(stall[1].key, "0:1:-", "named by its variant key");
  // B settles → the queue is idle; C runs at once (the counter did not go
  // negative or stay stuck).
  const pC = r.prewarmMarchFor(feat({ ops: [3] }));
  await tick();
  assert.equal(s.asyncBuilds.length, 2, "C waits for B (one in flight)");
  s.asyncBuilds[1].resolve();
  await pB;
  await tick();
  assert.equal(s.asyncBuilds.length, 3, "C starts when B settles");
  // A finally lands: its own handlers still run (the variant registers) but
  // its slot is NOT released twice — D must wait for C.
  s.asyncBuilds[0].resolve();
  await pA;
  assert.ok(r.marchReadyFor(feat({ ops: [1] })), "a late settle still lands as a variant");
  const pD = r.prewarmMarchFor(feat({ ops: [4] }));
  await tick();
  assert.equal(s.asyncBuilds.length, 3, "D waits: C is still in flight (no double release)");
  s.asyncBuilds[2].resolve();
  await pC;
  await tick();
  assert.equal(s.asyncBuilds.length, 4);
  s.asyncBuilds[3].resolve();
  await pD;
  assert.ok(r.marchReadyFor(feat({ ops: [4] })));
});

test("#910 latched: the pending warm backlog is capped at WARM_PENDING_MAX, dropping the OLDEST non-urgent jobs", T, async () => {
  // Wander enqueues fresh (non-deduping) speculative warms every few seconds
  // and abandons its own WAIT without withdrawing the job — against a drain
  // of one job per 30-77 s compile on a gated box the backlog would otherwise
  // grow without bound, each entry pinning a GPUShaderModule.
  const s = stubGpu();
  const events = [];
  const r = await createRenderer(null, {
    gpu: s.gpu,
    compileGap: inertGap(),
    onTrouble: (k, d) => events.push([k, d]),
  });
  r.setSlowGpu(true);
  const promises = [];
  for (let i = 0; i < 13; i++) {
    promises.push(r.prewarmMarchFor(feat({ ops: [i] })));
  }
  await tick();
  assert.equal(
    s.asyncBuilds.length,
    1,
    "request #0 moved straight to in-flight, the other 12 queued",
  );
  const dropped = events.filter(([k]) => k === "warm-dropped");
  assert.equal(dropped.length, 4, "4 requests landed over the WARM_PENDING_MAX=8 cap");
  assert.deepEqual(
    dropped.map(([, d]) => d.key),
    ["0:1:-", "0:2:-", "0:3:-", "0:4:-"],
    "the OLDEST enqueued are dropped first, not the newest",
  );
  // scheduleWarm's job.reject(new Error("warm-dropped")) IS a real rejection
  // (dropOldestPending), but prewarmMarch's own `.then(success, () => {})`
  // swallows it into a quiet resolve — the SAME convention every other
  // compile failure already uses here (see "a failed compile does not wedge
  // the warms queued behind it" above: `await pA` there doesn't throw
  // either). So the CALLER-facing promise resolves, never throws — a dropped
  // speculative warm reads as "nothing to do yet", not a failed compile.
  for (let i = 1; i <= 4; i++) {
    await promises[i]; // resolves quietly; would throw here if it didn't
  }
  // Requests #5..#12 — exactly the WARM_PENDING_MAX=8 survivors — still drain
  // in their original FIFO order once the GPU is free (the cap dropped only
  // the 4 oldest, nothing out of order).
  const order = [0, 5, 6, 7, 8, 9, 10, 11, 12];
  for (let idx = 0; idx < order.length; idx++) {
    await tick();
    assert.equal(s.asyncBuilds.length, idx + 1, `compile #${idx} in flight`);
    s.asyncBuilds[idx].resolve();
    await promises[order[idx]];
  }
  assert.deepEqual(
    r.getDiag().compiles.map((c) => c.name),
    order.map((i) => `prewarm:0:${i}:-`),
    "exactly the survivors compiled, in FIFO order",
  );
  // A dropped key is not permanently dead: re-requesting it enqueues a fresh
  // job (its marchWarms entry was cleared when the dropped promise settled).
  const rp = r.prewarmMarchFor(feat({ ops: [1] }));
  assert.notEqual(rp, promises[1], "a fresh job, not the old dropped promise");
  await tick();
  assert.equal(
    s.asyncBuilds.length,
    order.length + 1,
    "the dropped key was re-enqueued as new work",
  );
  s.asyncBuilds[order.length].resolve();
  await rp;
  assert.ok(r.marchReadyFor(feat({ ops: [1] })), "…and it can still land as a real variant");
});

// ── #911 — the URGENT lane is bounded and de-escalates ──────────────────────
// WARM_PENDING_MAX only ever dropped NON-urgent jobs, every browse click
// enqueued an urgent one, and `urgent` was permanent: 20 urgent requests
// behind one in-flight compile gave 0 drops and 21 compiles, the GPU still
// compiling formulas the user had left minutes ago. Now at most
// URGENT_PENDING_MAX (2: the current hold + one) pending jobs are urgent; a
// newer hold ages the oldest urgent one back into the speculative lane, where
// the cap drops it like any other.

test("#911 latched: 20 URGENT requests behind one in-flight compile — the queue stays bounded, the OLDEST abandoned holds are dropped, the current hold never", T, async () => {
  const s = stubGpu();
  const events = [];
  const r = await createRenderer(null, {
    gpu: s.gpu,
    compileGap: inertGap(),
    onTrouble: (k, d) => events.push([k, d]),
  });
  r.setSlowGpu(true);
  const busy = r.prewarmMarchFor(feat({ ops: [0] })); // in flight (a slow compiler: parks)
  await tick();
  assert.equal(s.asyncBuilds.length, 1);
  // The user browses 20 cold-keyed presets: the pump's compile-hold requests
  // each URGENTLY, and re-requests the CURRENT one every held frame.
  const holds = [];
  for (let i = 1; i <= 20; i++) {
    holds.push(r.prewarmMarchFor(feat({ ops: [i] }), { urgent: true }));
    r.prewarmMarchFor(feat({ ops: [i] }), { urgent: true }); // the next held frame
    r.prewarmMarchFor(feat({ ops: [i] }), { urgent: true });
  }
  await tick();
  assert.equal(s.asyncBuilds.length, 1, "nothing started behind the in-flight compile");
  const dropped = events.filter(([k]) => k === "warm-dropped").map(([, d]) => d.key);
  const aged = events.filter(([k]) => k === "warm-deescalated").map(([, d]) => d.key);
  assert.equal(dropped.length, 12, "20 holds - WARM_PENDING_MAX survivors = 12 dropped");
  assert.deepEqual(
    dropped,
    Array.from({ length: 12 }, (_, i) => `0:${i + 1}:-`),
    "the OLDEST abandoned holds are dropped first, in browse order",
  );
  assert.deepEqual(
    aged,
    Array.from({ length: 18 }, (_, i) => `0:${i + 1}:-`),
    "every hold but the last two was aged out of the urgent lane, oldest first — " +
      "and re-requesting the CURRENT hold each frame never aged anything",
  );
  for (let i = 1; i <= 12; i++) await holds[i - 1]; // dropped: resolve quietly, never throw
  // Drain: the current hold (20) runs first, then the one before it (19),
  // then the aged-out survivors in the order they were aged (13..18) — a
  // total of 9 compiles, not 21.
  const order = [20, 19, 13, 14, 15, 16, 17, 18];
  s.asyncBuilds[0].resolve();
  await busy;
  for (let idx = 0; idx < order.length; idx++) {
    await tick();
    assert.equal(s.asyncBuilds.length, idx + 2, `compile for hold ${order[idx]} in flight`);
    s.asyncBuilds[idx + 1].resolve();
    await holds[order[idx] - 1];
    assert.ok(r.marchReadyFor(feat({ ops: [order[idx]] })));
  }
  await tick();
  assert.equal(s.asyncBuilds.length, 9, "9 compiles total: the in-flight one + 8 survivors");
  assert.deepEqual(
    r.getDiag().compiles.map((c) => c.name),
    ["prewarm:0:0:-", ...order.map((i) => `prewarm:0:${i}:-`)],
  );
  assert.ok(!r.marchReadyFor(feat({ ops: [1] })), "a dropped hold never compiled");
});

test("#911 latched: coming BACK to an aged-out key re-promotes it to the current hold, aging the other one out", T, async () => {
  const s = stubGpu();
  const events = [];
  const r = await createRenderer(null, {
    gpu: s.gpu,
    compileGap: inertGap(),
    onTrouble: (k, d) => events.push([k, d]),
  });
  r.setSlowGpu(true);
  const busy = r.prewarmMarchFor(feat({ ops: [0] })); // in flight
  await tick();
  const pA = r.prewarmMarchFor(feat({ ops: [1] }), { urgent: true });
  const pB = r.prewarmMarchFor(feat({ ops: [2] }), { urgent: true });
  const pC = r.prewarmMarchFor(feat({ ops: [3] }), { urgent: true }); // ages A out
  const aged = () =>
    events.filter(([k]) => k === "warm-deescalated").map(([, d]) => d.key);
  assert.deepEqual(aged(), ["0:1:-"]);
  // The user goes back to A: the pump re-requests it urgently → the SAME
  // promise (deduped), now the current hold; B is the one aged out.
  assert.equal(r.prewarmMarchFor(feat({ ops: [1] }), { urgent: true }), pA);
  assert.deepEqual(aged(), ["0:1:-", "0:2:-"]);
  assert.equal(
    events.filter(([k]) => k === "warm-dropped").length,
    0,
    "under WARM_PENDING_MAX nothing is dropped — aging alone never drops",
  );
  s.asyncBuilds[0].resolve();
  await busy;
  const order = [
    [1, pA],
    [3, pC],
    [2, pB],
  ];
  for (let idx = 0; idx < order.length; idx++) {
    await tick();
    assert.equal(s.asyncBuilds.length, idx + 2);
    s.asyncBuilds[idx + 1].resolve();
    await order[idx][1];
  }
  assert.deepEqual(
    r.getDiag().compiles.map((c) => c.name),
    ["prewarm:0:0:-", "prewarm:0:1:-", "prewarm:0:3:-", "prewarm:0:2:-"],
    "A (re-promoted) first, then C (still urgent), then B (aged to the speculative lane)",
  );
});

test("#911 latched: the general (browse) variant rides the same lane — an urgent general hold ages a specialized one out, and the mix stays bounded", T, async () => {
  const s = stubGpu();
  const events = [];
  const r = await createRenderer(null, {
    gpu: s.gpu,
    compileGap: inertGap(),
    onTrouble: (k, d) => events.push([k, d]),
  });
  r.setSlowGpu(true);
  r.prewarmMarchFor(feat({ ops: [0] })); // in flight
  await tick();
  r.prewarmMarchFor(feat({ ops: [1] }), { urgent: true });
  r.prewarmMarchFor(feat({ ops: [2] }), { urgent: true });
  r.prewarmGeneralFor(feat(), { urgent: true }); // general:g0, the newest hold
  assert.deepEqual(
    events.filter(([k]) => k === "warm-deescalated").map(([, d]) => d.key),
    ["0:1:-"],
  );
  for (let i = 3; i <= 12; i++) r.prewarmMarchFor(feat({ ops: [i] })); // speculative
  const dropped = events.filter(([k]) => k === "warm-dropped").map(([, d]) => d.key);
  assert.deepEqual(
    dropped,
    ["0:1:-", "0:3:-", "0:4:-", "0:5:-", "0:6:-"],
    "13 requested against the cap of 8: the aged-out hold (the oldest speculative " +
      "entry) goes first, then the oldest speculative warms — never g0 (the " +
      "current hold) nor 0:2:- (the one before it)",
  );
});

test("#911 minor: a same-tick urgent re-request for a JUST-DROPPED key gets a fresh job at once, and the dropped chain's .finally does not clobber it", T, async () => {
  const s = stubGpu();
  const r = await createRenderer(null, { gpu: s.gpu, compileGap: inertGap() });
  r.setSlowGpu(true);
  const busy = r.prewarmMarchFor(feat({ ops: [0] })); // in flight
  await tick();
  const promises = [];
  for (let i = 1; i <= 9; i++) promises.push(r.prewarmMarchFor(feat({ ops: [i] })));
  // 9 speculative pending → key 1 was just dropped (synchronously, in the
  // 9th request). Before #911 its marchWarms entry lived until the dropped
  // chain's `.finally` ran (a microtask later), so a re-request in the SAME
  // tick got the settled dropped promise back and did nothing for a frame.
  const fresh = r.prewarmMarchFor(feat({ ops: [1] }), { urgent: true });
  assert.notEqual(fresh, promises[0], "a fresh job, not the settled dropped promise");
  await tick();
  await tick(); // the dropped chain's .finally has run by now
  assert.equal(
    r.prewarmMarchFor(feat({ ops: [1] }), { urgent: true }),
    fresh,
    "the fresh job is still the registered one — the old .finally left it alone",
  );
  s.asyncBuilds[0].resolve();
  await busy;
  await tick();
  assert.equal(s.asyncBuilds.length, 2, "the fresh (urgent) job runs next");
  s.asyncBuilds[1].resolve();
  await fresh;
  assert.ok(r.marchReadyFor(feat({ ops: [1] })));
  assert.equal(
    r.getDiag().compiles.filter((c) => c.name === "prewarm:0:1:-").length,
    1,
    "compiled exactly once — no duplicate job for the key",
  );
});

test("#910 timedPipelineAsync fires slow-compile-inflight once for a compile still running at 10 s, and still records the real ms when it settles later", T, async (t) => {
  // This is the rAF-independent replacement for the app's old wall-clock wait
  // window (slowgpu.ts waitBegin/waitEnd): the renderer watches its OWN
  // in-flight createRenderPipelineAsync, not a timer armed from inside the
  // pump, so a backgrounded tab cannot dodge it.
  //
  // The clock is FULLY fake (not a real-time-plus-offset patch): under the
  // concurrent `node --test core/*.test.mjs` run, `performance.now()` reads
  // real wall time from a shared process, so a real-plus-offset patch lands
  // a handful of ms late depending on scheduler noise — an exact-ms assert
  // on that was observed flaky (15001/9001 instead of 15000/9000) about 1 run
  // in 3. `now` here only moves when THIS test moves it, in lockstep with the
  // mock setTimeout ticks, so every ms assertion below is exact every run.
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const s = stubGpu();
  const events = [];
  const r = await createRenderer(null, {
    gpu: s.gpu,
    compileGap: inertGap(),
    onTrouble: (k, d) => events.push([k, d]),
  });
  const realNow = performance.now;
  let now = 0;
  performance.now = () => now;
  const advance = (ms) => {
    now += ms;
    t.mock.timers.tick(ms);
  };
  try {
    const pA = r.prewarmMarchFor(feat({ ops: [1] })); // t0 = 0
    await tick();
    assert.equal(s.asyncBuilds.length, 1);
    advance(9_999);
    await tick();
    assert.equal(
      events.filter(([k]) => k === "slow-compile-inflight").length,
      0,
      "not yet at the bar",
    );
    advance(1); // now = 10_000
    await tick();
    const notes = events.filter(([k]) => k === "slow-compile-inflight");
    assert.equal(notes.length, 1, "fires exactly once, at 10 s");
    assert.deepEqual(notes[0][1], { name: "prewarm:0:1:-", ms: 10_000 });
    // The compile finally settles, well past the note — no repeat, and the
    // real elapsed ms still lands in the `compiles` record untouched.
    advance(5_000); // now = 15_000
    s.asyncBuilds[0].resolve();
    await pA;
    assert.equal(
      events.filter(([k]) => k === "slow-compile-inflight").length,
      1,
      "settling does not re-fire the note",
    );
    const rec = r.getDiag().compiles.find((c) => c.name === "prewarm:0:1:-");
    assert.ok(rec, "the compiles record is unaffected");
    assert.equal(rec.ms, 15_000, "the REAL elapsed ms, not the note's 10_000");
  } finally {
    performance.now = realNow;
  }
});

test("#910 timedPipelineAsync emits no in-flight note when the compile settles before the bar", T, async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const s = stubGpu();
  const events = [];
  const r = await createRenderer(null, {
    gpu: s.gpu,
    compileGap: inertGap(),
    onTrouble: (k, d) => events.push([k, d]),
  });
  // Fully fake clock (see the previous test) — no real-time-plus-offset
  // patch, so the exact-ms assert below cannot flake under a concurrent run.
  const realNow = performance.now;
  let now = 0;
  performance.now = () => now;
  const advance = (ms) => {
    now += ms;
    t.mock.timers.tick(ms);
  };
  try {
    const pA = r.prewarmMarchFor(feat({ ops: [1] })); // t0 = 0
    await tick();
    advance(9_000); // now = 9_000
    s.asyncBuilds[0].resolve();
    await pA;
    advance(2_000); // past where the (cleared) timer would have fired
    await tick();
    assert.equal(
      events.filter(([k]) => k === "slow-compile-inflight").length,
      0,
      "settled under the bar: no in-flight note at all",
    );
    const rec = r.getDiag().compiles.find((c) => c.name === "prewarm:0:1:-");
    assert.equal(rec.ms, 9_000);
  } finally {
    performance.now = realNow;
  }
});

// ── 2. preview: the live-thumb gate ─────────────────────────────────────────

const { createPreview } = await import("./preview.js");
const { PRESETS, clone } = await import("./oplist.js");

// Boot createPreview on its WebGPU rung: a canvas whose getContext("webgpu")
// hands back a stub context, and navigator.gpu pointing at the stub provider
// for the duration (restored after — Node ≥ 21 has a real navigator).
async function bootGpuPreview(extra = {}) {
  const s = stubGpu();
  const canvas = {
    width: 300,
    height: 150,
    clientWidth: 300,
    clientHeight: 150,
    addEventListener() {},
    getBoundingClientRect: () => ({ width: 300, height: 150, left: 0, top: 0 }),
    getContext: (kind) =>
      kind === "webgpu"
        ? {
            canvas,
            configure() {},
            getCurrentTexture: () => ({ createView: () => ({}) }),
          }
        : null,
  };
  const hadGpu = Object.prototype.hasOwnProperty.call(navigator, "gpu");
  const prevGpu = navigator.gpu;
  navigator.gpu = s.gpu;
  try {
    const p = await createPreview(canvas, { ...extra });
    assert.equal(p.backend, "webgpu", "the stub boots the WebGPU rung");
    return { p, s };
  } finally {
    if (hadGpu) navigator.gpu = prevGpu;
    else delete navigator.gpu;
  }
}
// No LIVE formula is loaded in these tests: with nothing to draw the pump
// never kicks a compile of its own, so `asyncBuilds` counts exactly what the
// thumb / prewarmFor paths under test start — absolute, race-free counts.
// Two presets with DIFFERENT cold keys: a flat one (rides the general:g0
// variant — every flat preset shares that key, by design) and a scene (no
// general variant → its own specialized key).
const coldTile = () =>
  clone(PRESETS.find((f) => !f.objects && !f.hybrid && f.ops?.length));
const coldTile2 = () => clone(PRESETS.find((f) => f.objects?.length));

test("#910 latched: a COLD tile returns null without calling the prewarm functions, and the batch counts it", T, async () => {
  const { p, s } = await bootGpuPreview();
  const other = coldTile();
  assert.equal(p.slowGpu, false);
  p.setSlowGpu(true);
  assert.equal(p.slowGpu, true, "the preview reports the latch");
  assert.ok(p.needsCompile(other), "the tile's variant is cold");
  await p.beginThumbs();
  const url = await p.renderThumbTile(other, 16, 16, null);
  assert.equal(url, null, "placeholder, not a compile");
  assert.equal(
    s.asyncBuilds.length,
    0,
    "no createRenderPipelineAsync was started for the tile",
  );
  assert.ok(
    p.needsCompile(other),
    "…and the variant is still cold (no warm was kicked)",
  );
  assert.equal(
    p.thumbTileCached(other, null),
    null,
    "nothing was cached for the skipped tile",
  );
  p.endThumbs();
  const ev = p
    .getDiag()
    .events.filter((e) => e.kind === "thumbs")
    .pop();
  assert.ok(
    ev,
    "the batch still emits ONE `thumbs` event even with zero tiles rendered",
  );
  assert.equal(ev.detail.skippedSlow, 1);
  assert.equal(ev.detail.tiles, 0);
  assert.equal(ev.detail.compiles, 0);
  assert.equal(ev.detail.hits, 0);
  assert.equal(
    p.getDiag().compiles.length,
    0,
    "no `compiles` record either — nothing was timed",
  );
});

test("#910 the preview latch forwards to the renderer's warm queue", T, async () => {
  const { p, s } = await bootGpuPreview();
  p.setSlowGpu(true);
  // Two app-side prewarmFor calls (the background queue / Wander shape) for
  // two distinct cold keys: only one compile may be in flight.
  const w1 = p.prewarmFor(coldTile());
  const w2 = p.prewarmFor(coldTile2());
  assert.ok(w1 && w2 && w1 !== w2, "both callers still get their own promise");
  await tick();
  assert.equal(s.asyncBuilds.length, 1, "exactly one compile in flight");
  s.asyncBuilds[0].resolve();
  await w1;
  assert.ok(!p.needsCompile(coldTile()), "the first key landed");
  await tick();
  assert.equal(s.asyncBuilds.length, 2, "the second started only then");
  s.asyncBuilds[1].resolve();
  await w2;
  assert.ok(!p.needsCompile(coldTile2()));
});

// 1.6 soak — a thumb tile's LOOK must key its variant prediction. A tile whose
// look carries a colour mode draws the `4:…` variant while the LIVE coloring is
// Surface (`0:…`); predicting from the live coloring found the warm `0:…` key,
// skipped the gate, and the draw fell through to a SYNCHRONOUS compile (a 4.9 s
// main-thread freeze on a gated box, field dump).
test("1.6 soak latched: a look-carrying tile whose op-set is warm under the LIVE coloring still skips (no sync compile the gate never saw)", T, async () => {
  const { p, s } = await bootGpuPreview();
  const F = clone(PRESETS.find((f) => f.name === "Tourbillon"));
  let syncBuilds = 0;
  const origCRP = s.device.createRenderPipeline;
  s.device.createRenderPipeline = (...a) => (syncBuilds++, origCRP(...a));
  p.setSlowGpu(true);
  const w = p.prewarmFor(F); // the Surface specialized variant (preferSpecialized)
  assert.ok(w, "a cold specialized warm was kicked");
  await tick();
  s.asyncBuilds[0].resolve();
  await w;
  assert.equal(p.needsCompile(F), false, "the live-coloring variant of this op-set is warm");
  const compilesBefore = p.getDiag().compiles.length;
  await p.beginThumbs();
  const url = await p.renderThumbTile(F, 16, 16, { mode: 1 }); // a look with a colour mode
  p.endThumbs();
  assert.equal(url, null, "the look's variant is cold: placeholder, not a render");
  assert.equal(syncBuilds, 0, "zero createRenderPipeline (sync) calls");
  assert.ok(
    p.getDiag().compiles.slice(compilesBefore).every((r) => !r.sync),
    "no sync compile record",
  );
  assert.equal(s.asyncBuilds.length, 1, "…and no second async warm either");
  const ev = p.getDiag().events.filter((e) => e.kind === "thumbs").pop();
  assert.equal(ev.detail.skippedSlow, 1);
  assert.equal(ev.detail.tiles, 0);
});

// 1.6 soak — Breed's litter tiles are USER-requested and a null never retries
// (breedui.ts skips it), so on a gated box they stayed blank forever.
// `opts.userRequested` buys ONE urgent async warm of the tile's exact variant;
// still never a sync compile.
test("1.6 soak latched + userRequested: the cold tile warms its variant URGENTLY (jumps a speculative warm), and never compiles synchronously", T, async () => {
  const { p, s } = await bootGpuPreview();
  let syncBuilds = 0;
  const origCRP = s.device.createRenderPipeline;
  s.device.createRenderPipeline = (...a) => (syncBuilds++, origCRP(...a));
  p.setSlowGpu(true);
  const flat = coldTile();
  const w1 = p.prewarmFor(coldTile2()); // a scene compile occupies the GPU
  await tick();
  assert.equal(s.asyncBuilds.length, 1);
  const spec = clone(PRESETS.find((f) => f.hybrid));
  const w2 = p.prewarmFor(spec); // speculative: queued first
  assert.ok(w2 && p.needsCompile(spec));
  await p.beginThumbs();
  const t = p.renderThumbTile(flat, 16, 16, null, { userRequested: true });
  t.catch(() => {}); // the DOM-less harness cannot complete the draw
  await tick();
  assert.equal(s.asyncBuilds.length, 1, "queued behind the in-flight compile, not started beside it");
  s.asyncBuilds[0].resolve();
  await w1;
  await tick();
  assert.equal(s.asyncBuilds.length, 2, "the GPU took the next job");
  s.asyncBuilds[1].resolve();
  await tick();
  await tick();
  assert.ok(!p.needsCompile(flat), "…and it was the TILE's variant (urgent), not the speculative one");
  assert.ok(p.needsCompile(spec), "the speculative warm is still waiting");
  assert.equal(syncBuilds, 0, "no synchronous createRenderPipeline anywhere");
  assert.ok(p.getDiag().compiles.every((r) => !r.sync), "no sync compile record");
  s.asyncBuilds[2].resolve();
  await w2;
  p.endThumbs();
});

test("1.6 soak latched + userRequested: a warm DROPPED from the pending lane returns null (no sync build, counted skippedSlow)", T, async () => {
  const { p, s } = await bootGpuPreview();
  let syncBuilds = 0;
  const origCRP = s.device.createRenderPipeline;
  s.device.createRenderPipeline = (...a) => (syncBuilds++, origCRP(...a));
  p.setSlowGpu(true);
  const sigs = new Set();
  const picks = [];
  for (const f of PRESETS) {
    if (f.objects?.length || f.hybrid || f.morph || !f.ops?.length) continue;
    const sig = [...new Set(f.ops.map((o) => o.key))].sort().join(",");
    if (sigs.has(sig)) continue;
    sigs.add(sig);
    picks.push(clone(f));
    if (picks.length === 11) break;
  }
  assert.equal(picks.length, 11);
  const busy = p.prewarmFor(coldTile2()); // scene compile occupies the GPU
  await tick();
  assert.equal(s.asyncBuilds.length, 1);
  await p.beginThumbs();
  // Three concurrent user-requested tiles: the third urgent request
  // de-escalates the first (URGENT_PENDING_MAX = 2) to the back of the normal
  // lane, where 8 newer speculative warms then push it over WARM_PENDING_MAX.
  const tiles = picks.slice(0, 3).map((f) => {
    const t = p.renderThumbTile(f, 16, 16, null, { userRequested: true });
    t.catch(() => {});
    return t;
  });
  await tick();
  for (const f of picks.slice(3)) p.prewarmFor(f);
  assert.equal(await tiles[0], null, "the dropped tile is a placeholder, not a sync render");
  assert.ok(p.needsCompile(picks[0]), "its variant never compiled");
  assert.equal(s.asyncBuilds.length, 1, "nothing started behind the in-flight compile");
  assert.equal(syncBuilds, 0, "no synchronous createRenderPipeline");
  p.endThumbs();
  s.asyncBuilds[0].resolve();
  await busy;
  const ev = p.getDiag().events.filter((e) => e.kind === "thumbs").pop();
  assert.equal(ev.detail.skippedSlow, 1);
  assert.equal(ev.detail.compiles, 3, "all three tiles counted their awaited warm");
});

test("#910 un-latched, the same cold tile DOES kick its compile (the gate is the latch, not the tile)", T, async () => {
  const { p, s } = await bootGpuPreview();
  const other = coldTile();
  await p.beginThumbs();
  const t = p.renderThumbTile(other, 16, 16, null);
  let settled = false;
  t.then(
    () => (settled = true),
    () => (settled = true),
  );
  await tick();
  assert.equal(s.asyncBuilds.length, 1, "the tile awaits a real warm");
  assert.equal(settled, false, "…and is still parked on it");
  p.endThumbs();
});

test("#910 latched AFTER a tile's warm is in flight: that tile still finishes its await (only NEW cold tiles skip)", T, async () => {
  const { p, s } = await bootGpuPreview();
  const other = coldTile();
  await p.beginThumbs();
  const t = p.renderThumbTile(other, 16, 16, null);
  await tick();
  assert.equal(s.asyncBuilds.length, 1);
  p.setSlowGpu(true);
  const t2 = p.renderThumbTile(coldTile2(), 16, 16, null);
  assert.equal(await t2, null, "a new cold tile skips");
  assert.equal(s.asyncBuilds.length, 1, "…and starts nothing");
  // The first tile's warm lands; it proceeds past the gate into the draw
  // (which this DOM-less harness cannot complete — it settles either way,
  // rather than being stranded on a warm nobody resolves).
  s.asyncBuilds[0].resolve();
  let settled = false;
  await t.then(
    () => (settled = true),
    () => (settled = true),
  );
  assert.equal(settled, true);
  assert.ok(!p.needsCompile(other), "its variant is warm now");
  p.endThumbs();
});

test("#910 the pump's compile-hold requests its variant URGENTLY: a click is not parked behind a speculative warm", T, async () => {
  const { p, s } = await bootGpuPreview();
  p.setSlowGpu(true);
  const scene = coldTile2(); // specialized key — occupies the GPU
  const flat = coldTile(); // the formula the pump will hold a frame on
  // The pump runs off the rAF shim (a setTimeout 0), so waiting a frame
  // means a macrotask turn, not the microtask `tick` the queue tests use.
  const frame = () => new Promise((r) => setTimeout(r, 5));
  const w1 = p.prewarmFor(scene);
  await tick();
  assert.equal(s.asyncBuilds.length, 1, "the scene compile is in flight");
  // A speculative warm for ANOTHER cold key lands in the pending lane first.
  const spec = clone(PRESETS.find((f) => f.hybrid));
  const w2 = p.prewarmFor(spec);
  assert.ok(w2 && p.needsCompile(spec));
  // Now the user picks the flat preset: the pump holds the frame on its
  // variant and asks for it — urgently.
  p.setFormula(flat);
  p.requestDraw();
  await frame();
  await frame();
  assert.equal(p.renderInfo().skip, "compiling", "the pump is in its compile-hold");
  assert.ok(p.needsCompile(flat), "the pump's variant is still cold");
  assert.equal(s.asyncBuilds.length, 1, "…and nothing else started meanwhile");
  s.asyncBuilds[0].resolve();
  await w1;
  await tick();
  assert.equal(s.asyncBuilds.length, 2, "the GPU took the next job");
  s.asyncBuilds[1].resolve();
  await frame();
  await frame();
  assert.ok(!p.needsCompile(flat), "…and it was the pump's (urgent) variant");
  assert.ok(p.needsCompile(spec), "the speculative warm is still waiting");
  await tick();
  s.asyncBuilds[2].resolve();
  await w2;
  assert.ok(!p.needsCompile(spec));
});

test("#911 browsing 12 cold-keyed presets on a gated box: the pump's ABANDONED holds age out and drop, the current hold is never dropped and lands first", T, async () => {
  const events = [];
  const { p, s } = await bootGpuPreview({
    onGpuTrouble: (k, d) => events.push([k, d]),
  });
  // The latch also sets preferSpecialized (#910 item 4): every flat preset
  // now holds on its OWN specialized key, the issue's "cold-keyed" browse.
  p.setSlowGpu(true);
  const frame = () => new Promise((r) => setTimeout(r, 5));
  const busy = p.prewarmFor(coldTile2()); // a scene compile occupies the GPU
  await tick();
  assert.equal(s.asyncBuilds.length, 1, "the scene compile is in flight");
  // 12 flat presets with pairwise-distinct op-type sets → 12 distinct keys.
  const sigs = new Set();
  const picks = [];
  for (const f of PRESETS) {
    if (f.objects?.length || f.hybrid || f.morph || !f.ops?.length) continue;
    const sig = [...new Set(f.ops.map((o) => o.key))].sort().join(",");
    if (sigs.has(sig)) continue;
    sigs.add(sig);
    picks.push(clone(f));
    if (picks.length === 12) break;
  }
  assert.equal(picks.length, 12);
  for (const f of picks) {
    p.setFormula(f);
    p.requestDraw();
    await frame();
    await frame(); // the hold re-requests its key every held frame
  }
  assert.equal(p.renderInfo().skip, "compiling", "the pump is holding on the last pick");
  assert.equal(s.asyncBuilds.length, 1, "nothing started behind the scene compile");
  const dropped = events.filter(([k]) => k === "warm-dropped");
  const aged = events.filter(([k]) => k === "warm-deescalated");
  assert.equal(aged.length, 10, "every hold but the last two was aged out of the urgent lane");
  assert.equal(dropped.length, 4, "12 holds - 8 (WARM_PENDING_MAX) = 4 dropped");
  const last = picks[11];
  assert.ok(p.needsCompile(last), "the current hold is still cold…");
  s.asyncBuilds[0].resolve();
  await busy;
  await tick();
  assert.equal(s.asyncBuilds.length, 2, "…and its compile is the next one the GPU takes");
  s.asyncBuilds[1].resolve();
  await frame();
  await frame();
  assert.ok(!p.needsCompile(last), "the current hold landed first");
  assert.ok(p.needsCompile(picks[0]), "the first (dropped) hold never compiled");
  assert.ok(p.needsCompile(picks[10]), "the second-newest hold is still queued behind it");
  assert.equal(
    events.filter(([k]) => k === "warm-dropped").length,
    4,
    "resolving compiles drops nothing further",
  );
});

// ── 3. #910 item 0 — createPreview's opts.gpu passthrough ──────────────────
// Every test above boots the WebGPU rung by monkey-patching the GLOBAL
// navigator.gpu because createPreview never forwarded opts.gpu to
// createRenderer (renderer.js:352 already reads it — this is the seam items
// 4-5's `node --test` cases build on, §2.4/R72 of the #910 RCA). This test
// proves the passthrough directly: no navigator.gpu at all, only opts.gpu.
test("#910 createPreview({ gpu }) reaches createRenderer with the injected provider — no navigator.gpu needed", T, async () => {
  const s = stubGpu();
  const canvas = {
    width: 300,
    height: 150,
    clientWidth: 300,
    clientHeight: 150,
    addEventListener() {},
    getBoundingClientRect: () => ({ width: 300, height: 150, left: 0, top: 0 }),
    getContext: (kind) =>
      kind === "webgpu"
        ? {
            canvas,
            configure() {},
            getCurrentTexture: () => ({ createView: () => ({}) }),
          }
        : null,
  };
  const hadGpu = Object.prototype.hasOwnProperty.call(navigator, "gpu");
  const prevGpu = navigator.gpu;
  delete navigator.gpu; // the global provider is ABSENT — only opts.gpu can boot WebGPU here
  try {
    const p = await createPreview(canvas, { gpu: s.gpu });
    assert.equal(
      p.backend,
      "webgpu",
      "opts.gpu alone reached createRenderer and booted the WebGPU rung",
    );
  } finally {
    if (hadGpu) navigator.gpu = prevGpu;
    else delete navigator.gpu;
  }
});
