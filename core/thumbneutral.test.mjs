// #933 — regression: a thumbnail render must not bake LIVE-only view state
// (Tiny Planet / 360° equirect / ortho / a Wander morph / the coloring
// crossfade / the debug overlay) into the thumbnail cache — thumbKey (~L4674)
// fingerprints the FORMULA, not that state, so a tile rendered while any of
// it is live would otherwise poison the cache for every later hit.
//
// core/preview.js's writeFrame(..., neutral) is the ONE guard every
// thumbnail render (renderThumbTile) goes through: neutral=true forces those
// fields to their OFF defaults for that one frame, regardless of what the
// live view is doing, and also skips the touch wall-band cap (which reads
// the LIVE camera, unrelated to the tile being rendered).
//
// Runs the REAL WebGPU renderer against core/__fixtures__/stubgpu.mjs — the
// same "no GPU device, real renderer" harness previewpump.test.mjs's #910
// item 5 block uses — plus a minimal document/ImageData shim for the
// renderToImage → thumbnail-canvas readback renderThumbTile needs, which no
// other Node test in this repo currently stubs.
//
// Run: node --test core/thumbneutral.test.mjs
import assert from "node:assert/strict";
import { test, after } from "node:test";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

// ── Headless browser-globals shim (before createPreview is CALLED) — the
// #910 item 5 subset of previewpump.test.mjs's shim (the minimum the stub-GPU
// pump needs to actually draw), plus document/ImageData for the thumbnail
// readback path. Every stub is CREATED-only (a real global is never
// replaced) and tracked, then removed in after().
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
// renderer.js's renderToImage returns `new ImageData(...)` — a DOM/Canvas
// type, not a Node global.
stubGlobal(
  "ImageData",
  class ImageData {
    constructor(data, width, height) {
      this.data = data;
      this.width = width;
      this.height = height ?? data.length / (4 * width);
    }
  },
);
// The thumbnail path's offscreen scratch canvases (core/preview.js
// thumbScratch/blankScratch) — a 2D context just real enough to round-trip an
// ImageData and answer toDataURL/getImageData. Pixel content is never
// asserted here, only the Globals payload writeFrame sends the renderer.
const makeFakeCanvas = () => {
  let w = 0,
    h = 0;
  const ctx = {
    clearRect() {},
    drawImage() {},
    putImageData() {},
    getImageData: (x, y, cw, ch) => ({
      data: new Uint8ClampedArray(Math.max(0, cw) * Math.max(0, ch) * 4),
    }),
  };
  return {
    get width() {
      return w;
    },
    set width(v) {
      w = v;
    },
    get height() {
      return h;
    },
    set height(v) {
      h = v;
    },
    getContext: () => ctx,
    toDataURL: () => "data:image/png;base64,STUB",
  };
};
stubGlobal("document", {
  createElement: (tag) => {
    if (tag !== "canvas")
      throw new Error(`thumbneutral.test.mjs: unstubbed document.createElement(${tag})`);
    return makeFakeCanvas();
  },
});
after(() => {
  for (const k of stubbedWindowKeys) delete globalThis.window[k];
  for (const k of stubbedGlobals) delete globalThis[k];
});

const { createPreview } = await import("./preview.js");
const { PRESETS, clone } = await import("./oplist.js");
const { stubGpu } = await import("./__fixtures__/stubgpu.mjs");
const { defaultColoring } = await import("./coloring.js");

const bulb = () => clone(PRESETS.find((f) => f.name === "Mandelbulb"));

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
const until = async (pred, ms = 4000) => {
  const t0 = Date.now();
  while (!pred()) {
    if (Date.now() - t0 > ms) return false;
    await new Promise((r) => setTimeout(r, 10));
  }
  return true;
};

// Every GPU-booted preview keeps a live pump until parked; after() below
// offlines them all before the rAF stub is torn down.
const booted = [];
const bootStubs = new WeakMap(); // preview -> its stubGpu, for sync-compile counting
async function bootGpu(extra = {}) {
  const s = stubGpu("resolve");
  // W7-4a — host pinned so a Windows dev box reads the same; `extra` lets a
  // test opt into the host rule (`host: {os:'windows'}, hostRule: true`).
  const p = await createPreview(makeGpuCanvas(), { gpu: s.gpu, host: { os: "linux" }, ...extra });
  booted.push(p);
  bootStubs.set(p, s);
  assert.equal(p.backend, "webgpu", "the stub boots the WebGPU tier");
  // The stub's command encoder (core/__fixtures__/stubgpu.mjs) is scoped to
  // the live draw pump (beginRenderPass/finish) and has no
  // copyTextureToBuffer — renderThumbTile's readback (renderer.js
  // renderToImage) needs one. Patched onto the minted device rather than the
  // shared fixture, so this stays local to this file.
  const dev = s.devices[s.devices.length - 1];
  const origCCE = dev.createCommandEncoder.bind(dev);
  dev.createCommandEncoder = (...a) => {
    const enc = origCCE(...a);
    enc.copyTextureToBuffer = () => {};
    return enc;
  };
  p.setFormula(bulb());
  assert.ok(await until(() => p.renderInfo().frames >= 1), "the pump draws on the stub");
  return p;
}
after(async () => {
  for (const p of booted) await p.setOffline(true);
});

test("#933: a thumbnail render neutralizes a live Tiny Planet / debug-view / color-blend state — thumbKey omits it, so a cache hit would otherwise serve the poisoned pixels", async () => {
  const p = await bootGpu();
  // Pause the live pump so it can't race getLastFrameState() between the
  // tile's render and the assertions below (#710 — setOffline drains any
  // in-flight hold before resolving, and a paused pump never re-arms via
  // scheduleDraw, so nothing else can overwrite lastFrameState afterwards).
  await p.setOffline(true);

  p.setPlanet(60); // TINY PLANET live
  p.setDebugView(2); // debug surface-quality overlay live
  p.setColorBlend({ t: 0.5, modeB: 1, palOnB: false }); // coloring crossfade live
  assert.ok(p.isPlanet(), "tiny planet is live before the tile renders");
  assert.equal(p.getDebugView(), 2, "the debug overlay is live before the tile renders");

  const preset = bulb();
  const url = await p.renderThumbTile(preset, 64, 48, null, {});
  assert.ok(url, "the tile rendered");

  // getLastFrameState() (#291) is exactly the payload the flat path sends
  // renderer.writeGlobals — the ACTUAL uniforms this tile drew with.
  const payload = p.getLastFrameState();
  assert.ok(payload, "the flat path recorded a payload");
  assert.equal(payload.planetK, 0, "tiny planet must not bake into a cached tile");
  assert.equal(payload.debugView, 0, "the debug overlay must not bake into a cached tile");
  assert.equal(payload.colorBlend, null, "the coloring crossfade must not bake into a cached tile");

  // Neutral is a per-frame override, not a state mutation — the live view is
  // untouched by rendering a tile.
  assert.ok(p.isPlanet(), "tiny planet is still live after the tile rendered");
  assert.equal(p.getDebugView(), 2, "the debug overlay is still live after the tile rendered");

  await p.setOffline(false);
});

test("#933: a thumbnail render neutralizes a live 360° equirect / ortho projection too", async () => {
  const p = await bootGpu();
  await p.setOffline(true);

  p.setEquirect(true);
  assert.ok(p.isEquirect(), "360° equirect is live before the tile renders");

  const preset = bulb();
  const url = await p.renderThumbTile(preset, 64, 48, null, {});
  assert.ok(url, "the tile rendered");
  const payload = p.getLastFrameState();
  assert.equal(payload.equirectS, 0, "360° equirect must not bake into a cached tile");
  assert.equal(payload.orthoH, 0, "ortho stays off too");
  assert.ok(p.isEquirect(), "360° equirect is still live after the tile rendered");

  await p.setOffline(false);
});

// ── #933 review round 2 (blocker) — tileFeat() must predict the SAME variant
// the neutral draw below it actually selects. Before this fix, tileFeat()
// dropped df64/perturb but still read the LIVE planet()/equirectOn/morph/
// colorBlend latches, so a tile drawn while any of them was live warmed (or
// found "ready") the LIVE-feature variant, then wrote through a DIFFERENT
// (neutral) variant that was never warmed — activeMarch(false) fell back to
// the synchronous buildGeneral/buildMarchVariant compile the live pump
// exists to avoid (#908/#910, 7-77s on a slow GPU). Observed here as an
// EXTRA createShaderModule call: bootGpu() below already warms the exact
// (non-planet, non-morph) specialized variant `bulb()` draws with, so a
// correctly-predicted tile compiles NOTHING new — moduleCodeLengths must not
// grow. Pre-fix, it grows by (at least) one wasted compile.
test("#933 review round 2 (blocker): a thumb tile while Tiny Planet is live warms/checks the SAME (non-planet) variant it draws — no wasted compile", async () => {
  const s = stubGpu("resolve");
  const p = await createPreview(makeGpuCanvas(), { gpu: s.gpu });
  booted.push(p);
  const dev = s.devices[s.devices.length - 1];
  const origCCE = dev.createCommandEncoder.bind(dev);
  dev.createCommandEncoder = (...a) => {
    const enc = origCCE(...a);
    enc.copyTextureToBuffer = () => {};
    return enc;
  };
  const preset = bulb();
  p.setFormula(preset);
  assert.ok(await until(() => p.renderInfo().frames >= 1), "the pump draws on the stub");
  // Pause the pump so ONLY renderThumbTile's own calls touch marchVariants —
  // a live redraw under Tiny Planet would otherwise warm (or not) the planet
  // variant on its own and mask the mismatch this test targets.
  await p.setOffline(true);
  const baseline = s.moduleCodeLengths.length;

  p.setPlanet(60); // TINY PLANET live — the pump is offline, so this never redraws
  const url = await p.renderThumbTile(bulb(), 64, 48, null, {});
  assert.ok(url, "the tile rendered");
  const payload = p.getLastFrameState();
  assert.equal(payload.planetK, 0, "the tile itself drew neutral (0)");
  assert.equal(
    s.moduleCodeLengths.length,
    baseline,
    "the SAME variant bulb() already warmed at boot must serve this tile — a growth here means the readiness check/warm-up predicted the LIVE (planet) variant instead of the neutral one the draw actually used",
  );

  await p.setOffline(false);
});

// Same mismatch, for a live Wander morph (#933's other named LIVE-only
// state, and the one round 1's review flagged as having NO behavioral
// coverage at all). formulaOpSet(f, morphF) concatenates ops from BOTH
// formulas while a morph is engaged, so a live morph changes the SPECIALIZED
// key's op-set — not just a feature bit — making this an even sharper
// mismatch than planet's.
test("#933 review round 2 (major): a thumb tile while a Wander morph is live warms/checks the SAME (un-morphed) variant it draws — no wasted compile", async () => {
  const s = stubGpu("resolve");
  const p = await createPreview(makeGpuCanvas(), { gpu: s.gpu });
  booted.push(p);
  const dev = s.devices[s.devices.length - 1];
  const origCCE = dev.createCommandEncoder.bind(dev);
  dev.createCommandEncoder = (...a) => {
    const enc = origCCE(...a);
    enc.copyTextureToBuffer = () => {};
    return enc;
  };
  const preset = bulb();
  p.setFormula(preset);
  assert.ok(await until(() => p.renderInfo().frames >= 1), "the pump draws on the stub");
  await p.setOffline(true);
  const baseline = s.moduleCodeLengths.length;

  const morphTarget = clone(PRESETS.find((f) => f.name === "Mandelbox"));
  p.setMorph(morphTarget, 0.5); // Wander morph live — the pump is offline, so this never redraws
  const url = await p.renderThumbTile(bulb(), 64, 48, null, {});
  assert.ok(url, "the tile rendered");
  const payload = p.getLastFrameState();
  assert.ok(payload, "the flat path recorded a payload (the morph branch never calls onFlatPayload)");
  assert.equal(
    s.moduleCodeLengths.length,
    baseline,
    "the SAME variant bulb() already warmed at boot must serve this tile — a growth here means the readiness check/warm-up predicted the LIVE morph's (bigger) op-set instead of the neutral one the draw actually used",
  );

  await p.setOffline(false);
});

// ── 1.6 soak — a tile's LOOK keys its variant prediction. A look carrying a
// colour mode draws the `4:…` variant while the LIVE coloring is Surface
// (`0:…`): predicting from the live coloring said "warm", skipped the warm-up
// and the draw fell through to a SYNCHRONOUS compile (a 4.9 s freeze on a gated
// box — see slowgpu.test.mjs for the gated half). Ungated, the tile must instead
// await ONE async warm, counted, with no sync compile record.
const syncCounter = (p) => {
  const dev = bootStubs.get(p).devices[bootStubs.get(p).devices.length - 1];
  let n = 0;
  const orig = dev.createRenderPipeline;
  dev.createRenderPipeline = (...a) => (n++, orig(...a));
  return () => n;
};
const thumbsEv = (p) => p.getDiag().events.filter((e) => e.kind === "thumbs").pop();
const tourbillon = () => clone(PRESETS.find((f) => f.name === "Tourbillon"));

test("1.6 soak (ungated): a look-carrying tile whose op-set is warm under the LIVE coloring awaits one ASYNC warm instead of sync-compiling", async () => {
  const p = await bootGpu();
  await p.setOffline(true);
  const sync = syncCounter(p);
  const F = tourbillon();
  assert.equal(p.getColoring().mode, 0, "live coloring is Surface");
  await p.prewarmFor(F);
  assert.equal(p.needsCompile(F), false, "the live-coloring variant is warm");
  const syncBefore = sync();
  const compilesBefore = p.getDiag().compiles.length;
  await p.beginThumbs();
  const url = await p.renderThumbTile(F, 16, 16, { mode: 1 });
  p.endThumbs();
  assert.ok(url, "the tile rendered");
  assert.equal(sync() - syncBefore, 0, "no synchronous createRenderPipeline");
  const recs = p.getDiag().compiles.slice(compilesBefore);
  assert.ok(recs.every((r) => !r.sync), "no sync compile record");
  assert.equal(thumbsEv(p).detail.compiles, 1, "one AWAITED async warm, counted");
  assert.equal(recs.length, 1, "exactly one compile record: the look's variant");
  await p.setOffline(false);
});

// ── 1.6 soak — Breed litter tiles on a gated box. `opts.userRequested` swaps
// the skip for one urgent async warm of the tile's exact variant and then
// renders; without it the same tile is still a placeholder.
test("1.6 soak (gated): a userRequested cold tile warms its exact variant asynchronously and RENDERS — no null, no sync compile; without the flag it is still skipped", async () => {
  const p = await bootGpu();
  await p.setOffline(true);
  const sync = syncCounter(p);
  p.setSlowGpu(true);
  const F = tourbillon();
  const look = { mode: 1 };
  const syncBefore = sync();
  const compilesBefore = p.getDiag().compiles.length;

  await p.beginThumbs();
  assert.equal(await p.renderThumbTile(F, 16, 16, look), null, "no flag: still a placeholder");
  p.endThumbs();
  assert.equal(thumbsEv(p).detail.skippedSlow, 1);
  assert.equal(p.getDiag().compiles.length, compilesBefore, "…and nothing compiled");

  await p.beginThumbs();
  const url = await p.renderThumbTile(F, 16, 16, look, { userRequested: true });
  p.endThumbs();
  assert.ok(url, "the user-requested tile rendered (not null)");
  assert.equal(sync() - syncBefore, 0, "no synchronous createRenderPipeline on a gated box");
  const recs = p.getDiag().compiles.slice(compilesBefore);
  assert.equal(recs.length, 1, "exactly one compile: the tile's own specialized variant");
  assert.ok(recs.every((r) => !r.sync), "…and it was async");
  const d = thumbsEv(p).detail;
  assert.equal(d.tiles, 1);
  assert.equal(d.compiles, 1);
  assert.equal(d.skippedSlow, 0);
  assert.equal(p.thumbTileCached(F, look) !== null, true, "cached: a second ask is a hit");
  await p.setOffline(false);
});

// ── W7-4a (PR #1001) — the same Breed path on a Windows + WebGPU host under
// the HOST RULE: preferSpecialized on and the renderer's warm queue SERIAL,
// but the preview's gate OFF (slowGpu false — no stamp, no cold-tile skip).
// Breed first awaits warmThumbTile, then renderThumbTile({userRequested}).
// Under the rule the serial queue is on while the gate is off, so the COMPILE
// must happen in warmThumbTile — OUTSIDE the thumb hold (PR #1001 round 2:
// renderThumbTile's own warm would run under the hold, 8–15 s with the pump
// paused and a Save refused, the very thing #1000 was built to prevent) —
// exactly one urgent async specialized compile, never the general
// (preferSpecialized), never a sync build; renderThumbTile then finds the
// variant warm and compiles nothing. A plain (non-userRequested) cold tile
// ALSO renders: the skip is the measured gate's, not the rule's.
test("W7-4a host rule (ungated, serial warms): warmThumbTile compiles the userRequested tile OUTSIDE the hold (one async specialized warm); renderThumbTile then draws with no compile; a plain cold tile is not skipped", async () => {
  const p = await bootGpu({ host: { os: "windows" }, hostRule: true });
  await p.setOffline(true);
  assert.equal(p.slowGpu, false, "the preview's gate is off");
  assert.equal(p.browseStrategy, "specialized", "the host rule is on");
  assert.equal(p.getCapability().boot.reason, "host-rule");
  const sync = syncCounter(p);
  const F = tourbillon();
  const look = { mode: 1 };
  const compilesBefore = p.getDiag().compiles.length;
  assert.notEqual(p.renderOwner(), "thumbs", "no thumb hold is held while warmThumbTile compiles");
  assert.equal(await p.warmThumbTile(F, look), true, "warmed");
  const warmRecs = p.getDiag().compiles.slice(compilesBefore);
  assert.equal(warmRecs.length, 1, "warmThumbTile itself ran the ONE compile — outside any hold");
  assert.ok(warmRecs.every((x) => !x.sync && !x.name.startsWith("general:")), "async, and never the general");
  // (needsCompile(F) reads the LIVE coloring's variant, not the look's — the
  // proof that the look's variant is warm is the hold compiling nothing below.)
  const r = await runTile(p, F, look, { userRequested: true });
  assert.ok(r.url, "the Breed litter tile rendered");
  assert.equal(r.sync, 0, "no synchronous createRenderPipeline under the serial queue");
  assert.equal(r.recs.length, 0, "nothing compiled under the hold");
  assert.equal(r.ev.compiles, 0);
  assert.equal(r.ev.skippedSlow, 0);
  // A plain cold tile (★ Mine strip, slices) is not a placeholder under the rule.
  const G = clone(PRESETS.find((f) => f.name === "Mandelbox"));
  const r2 = await runTile(p, G, null, undefined);
  assert.ok(r2.url, "a non-userRequested cold tile renders too — no cold-tile skip without the measured gate");
  assert.equal(r2.sync, 0);
  assert.equal(r2.ev.skippedSlow, 0);
  assert.equal(r2.recs.length, 1);
  assert.ok(r2.recs.every((x) => !x.name.startsWith("general:")), "specialized, not the general");
  await p.setOffline(false);
});

// ── 1.6 soak review round 1 (blocker) — the prediction must equal the draw on
// EVERY latch the cheap tile draw changes. A tile draws cheap, and
// shadeLight({cheap}) zeroes reflBounces, so its sreflect latch is OFF -- but
// tileFeat fed the look's (or the live) RAW light to the prediction, which
// turned sreflect ON: one wasted compile of a mirror variant the draw never
// selects, then a SYNC build of the plain one (or, gated and mirror-only, a
// null where a warm plain variant would have rendered). The same hit a
// look-LESS tile whenever the LIVE coloring had mirrors on (pre-existing).
const mirrorLight = () => ({ ...defaultColoring().light, reflBounces: 2 });
const mirrorLook = (extra = {}) => ({ ...extra, light: mirrorLight() });
const runTile = async (p, F, look, opts) => {
  const sync = syncCounter(p);
  const compilesBefore = p.getDiag().compiles.length;
  await p.beginThumbs();
  const url = await p.renderThumbTile(F, 16, 16, look, opts);
  p.endThumbs();
  const recs = p.getDiag().compiles.slice(compilesBefore);
  return { url, sync: sync(), recs, ev: thumbsEv(p).detail };
};
for (const c of [
  // [label, look, gated, userRequested, expect compiles, expect rendered]
  ["gated + userRequested, mode 1 + mirrors", mirrorLook({ mode: 1 }), true, true, 1, true],
  ["gated, no flag, mirrors only (its plain variant is warm)", mirrorLook(), true, false, 0, true],
  ["ungated, mode 1 + mirrors", mirrorLook({ mode: 1 }), false, false, 1, true],
  ["ungated, mirrors only (its plain variant is warm)", mirrorLook(), false, false, 0, true],
  ["gated + userRequested, mode 1 (no mirrors)", { mode: 1 }, true, true, 1, true],
]) {
  const [label, look, gated, user, wantCompiles, wantUrl] = c;
  test(`1.6 soak review (blocker): ${label}: prediction == draw, no wasted compile, 0 sync builds`, async () => {
    const p = await bootGpu();
    await p.setOffline(true);
    const F = tourbillon();
    await p.prewarmFor(F); // the live (Surface, mirror-free) variant of the op-set is warm
    if (gated) p.setSlowGpu(true);
    const r = await runTile(p, F, look, user ? { userRequested: true } : undefined);
    assert.equal(!!r.url, wantUrl, "rendered");
    assert.equal(r.sync, 0, "no synchronous createRenderPipeline");
    assert.ok(r.recs.every((x) => !x.sync), "no sync compile record");
    assert.equal(r.recs.length, wantCompiles, "exactly the compiles the draw needs: no wasted mirror variant");
    assert.equal(r.ev.skippedSlow, 0);
    await p.setOffline(false);
  });
}

test("1.6 soak review (blocker): a COLD look-LESS tile while the LIVE coloring has mirrors on draws the already-warm plain variant -- no wasted mirror-variant compile, no sync build (gated userRequested)", async () => {
  const p = await bootGpu();
  await p.setOffline(true);
  p.setColoring({ ...p.getColoring(), light: mirrorLight() });
  p.setSlowGpu(true);
  const r = await runTile(p, tourbillon(), null, { userRequested: true });
  assert.ok(r.url, "rendered");
  assert.equal(r.sync, 0, "no sync build");
  assert.equal(r.recs.length, 0, "the plain (general) variant is warm: pre-fix the live mirrors made the prediction ask for -- and compile -- the mirror variant the cheap draw never selects");
  assert.ok(r.recs.every((x) => !x.sync));
  await p.setOffline(false);
});

// ── 1.6 soak review (major) -- the slow-GPU warm of a user-requested tile runs
// OUTSIDE the thumb hold: warmThumbTile takes no render lock, so a Save is not
// refused and the live pump is not paused for the 25-55 s compile.
test("1.6 soak review (major): warmThumbTile awaits a gated cold tile's compile WITHOUT owning the renderer", async () => {
  const s = stubGpu("manual");
  const p = await createPreview(makeGpuCanvas(), { gpu: s.gpu });
  booted.push(p);
  const dev = s.devices[s.devices.length - 1];
  const origCCE = dev.createCommandEncoder.bind(dev);
  dev.createCommandEncoder = (...a) => {
    const enc = origCCE(...a);
    enc.copyTextureToBuffer = () => {};
    return enc;
  };
  await p.setOffline(true);
  p.setSlowGpu(true);
  const F = tourbillon();
  const look = { mode: 1 };
  let done = false;
  const w = p.warmThumbTile(F, look).then((ok) => ((done = true), ok));
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(done, false, "parked on the compile");
  assert.equal(s.asyncBuilds.length, 1, "one urgent async warm of the tile's own variant");
  assert.equal(p.renderOwner(), null, "NO render lock is held while it compiles");
  // An export-class claimant is not refused: acquiring the thumbs lock (the
  // same exclusive path Save takes) succeeds immediately.
  await p.beginThumbs();
  assert.equal(p.renderOwner(), "thumbs");
  p.endThumbs();
  s.asyncBuilds[0].resolve();
  assert.equal(await w, true, "warm landed: the tile can draw with no compile");
  const url = await (async () => {
    await p.beginThumbs();
    try {
      return await p.renderThumbTile(F, 16, 16, look, { userRequested: true });
    } finally {
      p.endThumbs();
    }
  })();
  assert.ok(url, "…and then renders under a short hold");
  // Ungated or already warm: resolves true at once, no compile.
  assert.equal(await p.warmThumbTile(F, look), true);
  assert.equal(s.asyncBuilds.length, 1);
  await p.setOffline(false);
});

test("1.6 soak review (major): warmThumbTile resolves false (skip the tile) when the gated warm fails, never a sync build", async () => {
  const s = stubGpu("reject");
  const p = await createPreview(makeGpuCanvas(), { gpu: s.gpu });
  booted.push(p);
  await p.setOffline(true);
  p.setSlowGpu(true);
  assert.equal(await p.warmThumbTile(tourbillon(), { mode: 1 }), false);
  await p.setOffline(false);
});

// ── Source-level pin: the touch wall-band cap (#473) reads the LIVE camera's
// wallHeadroom() — unrelated to whichever camera a thumbnail tile carries —
// so it must be skipped for a neutral frame. isTouch is false in this
// headless harness (navigator.maxTouchPoints: 0), so the behavioral tests
// above can't observe this branch; pinned at the source instead, matching
// previewpump.test.mjs's own strategy for pump internals a stub can't reach.
test("#933 (source pin): renderThumbTile always renders neutral, and the touch wall-band cap only reads LIVE wallHeadroom() for a non-neutral frame", () => {
  const src = readFileSync(fileURLToPath(new URL("./preview.js", import.meta.url)), "utf8");
  const body = src.slice(
    src.indexOf("async function renderThumbTile("),
    src.indexOf("function beginThumbs("),
  );
  assert.match(
    body,
    /writeFrame\(\s*p,\s*\{[\s\S]{0,200}?\},\s*\[W, H\],\s*tileCam,\s*temp,[\s\S]{0,150}?true,[\s\S]{0,150}?\);/,
    "renderThumbTile calls writeFrame with neutral=true",
  );
  assert.match(
    src,
    /if \(!neutral && isTouch && f && !f\.objects && wallHeadroom\(\) < ZOOM_BRAKE_START\)/,
    "writeFrame's touch wall-band cap is gated on !neutral",
  );
});
