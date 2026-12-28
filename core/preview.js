// Shared WebGPU preview controller — the whole render engine both frontends
// use, so they differ ONLY in their formula editor. Owns the renderer, camera,
// coloring, the busy-gated pump with interactive quality tiers, canvas
// orbit/zoom/pinch gestures, auto-rotate, and the GPU side of PNG export +
// preset thumbnails. It builds NO app markup: PNG export renders to a Blob
// (stillBlob) and a thumbnail renders to a data URL (renderThumbTile) — these
// are exposed as raw primitives; the download <a> and the clickable grid are
// each app's own concern (REFACTORING.md #3 / issue #77 — core owns no DOM).
// The only DOM the engine itself touches is its render surface (the canvas) +
// offscreen pixel buffers.
//
// The app feeds it a formula (setFormula) + coloring (setColoring); the editor
// is entirely the app's business. DOM-side chrome (badge text, hints) is left
// to the app via the onFrame / onFrameStart callbacks.

import { createRenderer, lensSample, r2jitter } from "./renderer.js";
// renderer_gl.js (+ its shader_gl.js ≈ 63 KB) is the WebGL2 FALLBACK — only
// reached when WebGPU is unavailable or forced off. Load it lazily so the
// WebGPU-capable majority never pays its download/parse on the boot chunk.
// Dynamic import is legal in raw ESM, so core stays build-less.
import {
  makeCamera,
  MIN_DIST,
  PT_MIN_DIST,
  isContinuousPush,
} from "./camera.js";
import {
  hybridLooseDE,
  df64Eligible,
  ptEligible,
  lambdaHat,
  kStarFor,
} from "./stability.js";
// Perturbation deep zoom (PERTURBATION_ZOOM_IMPL.md PR-4): the reference-
// orbit builder + JS delta kernel (the D8 deep probe) + the BigInt target
// helpers (D6 — past ~×10¹⁶ a re-pinned target exceeds f64).
import {
  buildOrbit,
  deltaDE,
  ptSupported,
  targetToFx,
  fxNudge,
  fxFromF64,
  fxToF64,
} from "./perturb.js";
// The shared frame settle + feature derivation (EXPORT_P1 PR-A): writeFrame /
// frameFeatures below are thin live-state bindings over these — the flat/scene/
// hybrid/morph Globals construction has NO copy in this file anymore.
// ensureCpu: capturesettle.js lazy-loads cpu.js internally (#266) — called
// below, early in createPreview's async boot work.
import { settleFrame, frameFeaturesFor, ensureCpu } from "./capturesettle.js";
import {
  zoomHeadroom,
  zoomMag,
  ptHeadroom,
  F32_QUANTUM,
  DF64_QUANTUM,
} from "./recenter.js";
import { defaultColoring } from "./coloring.js";
import { surfaceHitDist } from "./zoomsurface.js";
import {
  wheelZoomFactor,
  makeVelocityTracker,
  makeGlide,
  GLIDE_MIN_SPEED,
  twoFingerDelta,
} from "./gestures.js";
import { cruiseAdvance } from "./cruise.js";
import { embedChunks } from "./pngmeta.js";
import { classifyBlank } from "./blankverdict.js";
import { compileGap } from "./compilegap.js";
// TILED_EXPORT.md — the tile geometry + off-axis camera window (PR-1) and the
// streaming PNG encoder (PR-2), consumed by stillBlobTiled below.
import {
  tileGrid,
  tileWindow,
  evenDims,
  rowBandBytes,
  TILE_PAD,
  TILE_WINDOW_IDENTITY,
  STILL_PX_CAP_TILED,
} from "./tilegrid.js";
import {
  createPngStream,
  memorySink,
  pngStreamSupported,
} from "./pngstream.js";
// The pure render-policy layer (bailout choice, near/far constants, auto-detail
// law, quality tiers, scene march scale, cheap-tier shading) lives in
// renderpolicy.js — unit-tested in Node; this module feeds it its live state.
// (The settle-path consumers — bailoutFor, sceneDeScale, resolveDeScale,
// unboundedScene, shadeLight, TFAR_UNBOUNDED_MUL — moved with the settle to
// capturesettle.js in PR-A.)
import {
  REF_DIST,
  TNEAR_K,
  TFAR_K,
  ITER_CEIL,
  effectiveIters as policyEffectiveIters,
  qualityParams as policyQualityParams,
  shadeLight as policyShadeLight,
  stillQualityParams,
  resolveStillDims,
  exportSampleCount,
  STILL_PX_CAP,
  classifyTier,
  bootPredictMs,
  shouldRaceGeneralAtBoot,
  bootRacePolicy,
  detectHostOS,
  isMobileClass,
  entryDetailClamp,
  makeEntryClampArm,
  governorInit,
  governorStep,
  GOV_BUDGET_MS,
  GOV_SCALE_FLOOR,
  quantizeScale,
  deviceLossVerdict,
  DEVICE_RECOVER_ATTACH_MS,
} from "./renderpolicy.js";

// Re-export the HUD's magnification reference (M = REF_DIST/dist) — the app
// imports it from here (app/src/main.ts), and it predates renderpolicy.js.
export { REF_DIST };

const D2R = Math.PI / 180;

// TINY PLANET — the stereographic field-of-view range, in DEGREES. Exported so
// the app's slider and this module's clamp cannot disagree about the ends.
//
// The map's plane radius at the frame's vertical half-extent is
// tan(planetFov/4), so 360° is a true singularity (tan 90° = ∞) — the antipode
// is infinitely far out and nothing reaches the frame. MAX stops well short of
// it: at 330° the corner already looks 165° off-axis, which is as close to
// "the whole sphere" as is worth rendering. MIN sits just under a typical
// camera FOV (42°) so the slider's left end is genuinely a mild fisheye rather
// than a crop — at k = tan(fov/2)/2 the projection reproduces the perspective
// view's CENTRE magnification exactly, which for a 42° camera is ~43°.
export const PLANET_FOV_MIN = 40;
export const PLANET_FOV_MAX = 330;
// The default the View pane's toggle turns on with. Picked by MEASUREMENT —
// app/scripts/planet-probe.mjs sweeps the range against real WebGPU frames and
// scores the disc radius and the sky coverage at the frame border. 180 is the
// only value in the sweep that read as a planet on all three shapes tested
// (Mandelbulb disc 0.53, Menger 0.63, Mandelbox 0.72, border sky 1.000 on each
// — 150 already clipped the Mandelbox at edgeSky 0.929).
//
// It is also the one principled point on the scale: at 180 the plane radius is
// tan(45°) = 1, so the horizon — the circle of directions 90° off-axis —
// exactly inscribes the frame. Everything in front of you is inside that
// circle and everything behind you is in the corners, which is precisely the
// little-planet construction.
export const PLANET_FOV_DEFAULT = 180;

// cpu.js is the whole CPU/ASCII render tier (~117KB raw) — not needed for the
// WebGPU boot path itself, only for the zoom-to-surface probe below (getCpuDE).
// A static (or unconditional top-level dynamic) import pinned it in the app's
// boot chunk (#266) — Vite/Rolldown modulepreloads a module-scope `import()`
// right alongside the entry (it can prove it always fires), which is no
// improvement. Wrapping it in a function only reached by an explicit call
// (ensureCpuMod, invoked early in createPreview below) is what actually keeps
// it off the eager/preloaded set.
let _cpuMod = null;
let _cpuModLoading = null;
function ensureCpuMod() {
  if (!_cpuModLoading)
    _cpuModLoading = import("./cpu.js").then((m) => {
      _cpuMod = m;
      return m;
    });
  return _cpuModLoading;
}

// capturedrive.js (the splat GPU-capture view loop) is only reached from
// captureSplatGBuffer below — an explicit, on-demand export action, never on
// the render boot path. Load it on first use instead of statically (#266).
let _capturedriveMod = null;
async function getDriveSplatCapture() {
  if (!_capturedriveMod) _capturedriveMod = await import("./capturedrive.js");
  return _capturedriveMod.driveSplatCapture;
}

// ── World extents (CPU-DE measurement, pure) ────────────────────────────────
//
// Per-axis extents of the RENDERED body — the number a world-sized consumer
// needs (the MRI sweep's amplitude: a plane at ±ext[axis] is fully clear of
// the body, so one sweep period traverses all of it; the Loop Lab defect this
// fixes was a fixed 1.3 that never got past Whorl Citadel's midriff and
// barely nicked Mandelbox at all).
//
// This is the same seam as the streamlines world auto-scale (streamRescale
// below, the R3 Mandelbox lesson), but a STRONGER measurement, because the
// 8-ray inward march is provably insufficient here: on Whorl Citadel the
// centred rays slide through the spiral's gaps and read 0.68 while the
// rendered body reaches ±2.7 (probe census, PR #679 defect pass). A
// clearance guarantee needs volumetric coverage. And a fixed small threshold
// is equally wrong the other way: some DEs are wildly CONSERVATIVE far out
// (spiralVortex reads 0.2 at a true distance of ~1.3), so "d is small" far
// from the body proves nothing — but that same conservatism is what the
// render marches through, so its near-field iso-shell (the visible halo) IS
// the body a clip plane must clear.
//
// So: a coarse-to-fine voxel bbox of the near-field region {d < max(0.02,
// 0.6·h)}, h the current cell edge — each pass shrinks the box around what
// the previous one kept, the h-scaled threshold keeps thin features from
// slipping between samples while it is coarse, and the 0.02 floor stops the
// tightening at the rendered shell. ~180k DE evals worst case (≤ 80 ms on an
// M-class core; measured across the catalog) — cached per formula by the
// worldExtents() preview method, never on the pump.
//
// Returns { r, ext: [x, y, z] } (r = radial bound of the box corners), or
// null when the DE finds nothing inside ±48 (no CPU DE, or a degenerate
// formula) — callers keep their unit-scale fallback.
export function measureWorldExtents(de, { R0 = 48, n = 32, passes = 5 } = {}) {
  if (!de) return null;
  const lo = [-R0, -R0, -R0];
  const hi = [R0, R0, R0];
  try {
    for (let pass = 0; pass < passes; pass++) {
      const h = Math.max(...hi.map((v, a) => (v - lo[a]) / n));
      const tau = Math.max(0.02, 0.6 * h);
      const nlo = [1e9, 1e9, 1e9];
      const nhi = [-1e9, -1e9, -1e9];
      let occ = 0;
      for (let iz = 0; iz <= n; iz++)
        for (let iy = 0; iy <= n; iy++)
          for (let ix = 0; ix <= n; ix++) {
            const x = lo[0] + (ix * (hi[0] - lo[0])) / n;
            const y = lo[1] + (iy * (hi[1] - lo[1])) / n;
            const z = lo[2] + (iz * (hi[2] - lo[2])) / n;
            const d = de(x, y, z);
            if (d < tau) {
              occ++;
              if (x < nlo[0]) nlo[0] = x;
              if (y < nlo[1]) nlo[1] = y;
              if (z < nlo[2]) nlo[2] = z;
              if (x > nhi[0]) nhi[0] = x;
              if (y > nhi[1]) nhi[1] = y;
              if (z > nhi[2]) nhi[2] = z;
            }
          }
      if (!occ) return null;
      let settled = true;
      for (let a = 0; a < 3; a++) {
        const nl = Math.max(lo[a], nlo[a] - h);
        const nh = Math.min(hi[a], nhi[a] + h);
        if (nh - nl < (hi[a] - lo[a]) * 0.95) settled = false;
        lo[a] = nl;
        hi[a] = nh;
      }
      // Box stopped shrinking AND the threshold is at its floor — done early.
      if (settled && tau <= 0.021) break;
    }
  } catch {
    return null; // a DE that throws mid-scan measures nothing
  }
  const ext = [0, 1, 2].map((a) => Math.max(Math.abs(lo[a]), Math.abs(hi[a])));
  return { r: Math.hypot(ext[0], ext[1], ext[2]), ext };
}

// worldExtents() cache — keyed on the formula OBJECT (the app clones on load,
// so an edited formula is a new key; matches getCpuDE's own memo posture).
const _worldExtCache = new WeakMap();

// #906 — stillBlob's alpha path hands its RAW straight-alpha readback (the
// shape: alpha 0 on a sky miss, with the sky's own colour still under it —
// shader.js `return vec4f(skyOut, 0.0)`) and its SKY LAYER (the same frame
// marched with zero steps — every ray a miss, opaque) to an app-side
// `compose(shape, sky)` BEFORE the PNG encode, because the encode
// premultiplies the colour under alpha 0 away. The symmetry fold uses it to
// stamp the folded shape over the UNFOLDED sky. The contract, pinned by
// core/alphaexport.test.mjs: the hook sees the readback objects themselves;
// a truthy result (an ImageData or a canvas-like) is what gets encoded; a
// falsy result, a missing hook, or a throw (reported through onError, never
// fatal) keeps the raw readback. Module-level and exported so the contract
// is testable without a GPU.
export async function composeStill(shape, sky, compose, onError) {
  if (typeof compose !== "function") return shape;
  try {
    const r = await compose(shape, sky);
    return r || shape;
  } catch (e) {
    onError && onError(e);
    return shape;
  }
}

// #906 — the two layers a layered still (stillBlobLayered) composes from, in
// order, over injected render primitives so the sequence is testable without
// a GPU (core/alphaexport.test.mjs): `march(q, layer)` renders the current
// frame at quality q into the caller's target; `read(wantAlpha)` reads that
// target back as { data, blank } (renderer.createTileTarget's read). The SKY
// layer is the same frame with the march budget at ZERO steps — every ray a
// miss — read back opaque; then the shape with the caller's own q, read back
// with the shader's hit/miss alpha. `skyBlank` / `shapeBlank` are the two
// readbacks' all-zero flags (the never-rendered signature; the caller
// decides — a blank SHAPE readback with a sky under it means the shape pass
// wrote nothing, since under alpha 0 it carries the sky's own colour).
export async function stillLayers({ q, W, H, march, read }) {
  const img = (data) => {
    const px = new Uint8ClampedArray(data.buffer, data.byteOffset, data.byteLength);
    return typeof ImageData === "function"
      ? new ImageData(px, W, H)
      : { width: W, height: H, data: px };
  };
  await march({ ...q, steps: 0 }, "sky");
  const skyR = await read(false);
  await march(q, "shape");
  const shapeR = await read(true);
  return {
    shape: img(shapeR.data),
    sky: img(skyR.data),
    skyBlank: !!skyR.blank,
    shapeBlank: !!shapeR.blank,
  };
}

export async function createPreview(canvas, opts = {}) {
  const isTouch = navigator.maxTouchPoints > 0;
  const DPR_CAP = isTouch ? 1.0 : 2.0;
  // #476 — coarse/mobile-class gate for the frame governor + cost-aware entry
  // clamp. Adapter strings are useless (an iPad reports "apple" and classifies
  // "fast"), so key off pointer/touch + UA markers instead (isMobileClass).
  const coarseMobile = isMobileClass({
    maxTouchPoints: navigator.maxTouchPoints || 0,
    coarsePointer: !!(
      typeof window !== "undefined" &&
      window.matchMedia &&
      window.matchMedia("(pointer: coarse)").matches
    ),
    ua: (typeof navigator !== "undefined" && navigator.userAgent) || "",
  });
  // Test/opt-in hook: opts.governorBudgetMs (app threads ?govbudget=<ms>) forces
  // the governor ON at a custom budget so headless verification can trip it on a
  // desktop GPU that would never otherwise qualify as mobile-class.
  const govBudgetOverride = Number.isFinite(opts.governorBudgetMs)
    ? opts.governorBudgetMs
    : null;
  // #476 Part C: latched when the WebGPU device is lost — the pump stops
  // submitting so it can't storm "device mismatch" errors on the dead device.
  let deviceLost = false;
  // #910 item 5 — device-loss RECOVERY (docs/rca/rca-issue-910-windows-
  // compile-freeze.md §5). A lost device used to demote straight to the ASCII
  // tier; now the first loss (and a second one ≥ DEVICE_RECOVER_STABLE_MS
  // later, up to DEVICE_RECOVER_MAX) re-creates the device on the SAME canvas
  // — getContext("webgpu") hands back the same GPUCanvasContext and
  // ctx.configure({ device }) rebinds it — and demotion is the bounded
  // fallback. The pieces:
  //   rendererGen      — generation stamp; attachWebGPU() bumps it and the
  //                      onTrouble it installs returns early when stale, so
  //                      the OLD device's genuine "destroyed" loss (fired by
  //                      dispose()) never reaches the latch, whichever
  //                      microtask order it lands in (R25 — the
  //                      streamlines.js #721 pattern).
  //   currentOnTrouble — the live generation's handler (simulateDeviceLoss).
  //   recovering       — a recovery is running: further loss events are
  //                      ignored by the verdict, and the latch stays up.
  //   recoveries / lastRecoveryAt — the bounds' inputs; advanced ONLY on a
  //                      successful attach (R83).
  //   pendingRecovery  — a loss that arrived while an export held `offline`
  //                      (R32): recovery never starts under an export — the
  //                      export fails through its own deviceLost checks and
  //                      setOffline(false) is where the deferred recovery runs.
  let rendererGen = 0;
  let currentOnTrouble = null;
  let recovering = false;
  let recoveries = 0;
  let lastRecoveryAt = 0;
  let pendingRecovery = null; // { reason, message } | null
  // A loss of the LIVE generation while `recovering` is the REPLACEMENT
  // device dying mid-recovery (the old device's events are dropped by the
  // generation guard, and a `lost` promise resolves once): recorded here so
  // recoverDevice's post-attach re-verdict demotes instead of declaring
  // success on a dead device (opus review #2 finding 1).
  let recoveryLostAgain = null; // { reason, message } | null
  // Boot's own attachWebGPU() is in flight until `booted` flips: a loss that
  // lands then is PARKED (bootLoss) and re-dispatched once boot's attach has
  // installed `renderer` — recovering earlier would race boot's assignment
  // and could even drop into the GL catch on a canvas holding a webgpu
  // context (finding 2).
  let booted = false;
  let bootLoss = null;
  // Diag notes that arrive before any WebGPU ring exists (boot attach in
  // flight) — flushed onto the first ring attachWebGPU() creates.
  const earlyDiag = [];
  const EARLY_DIAG_CAP = 32; // a boot attach notes a handful at most
  // The last payload the PUBLIC setStreamlines() received (merged across
  // calls — the app pushes {on,count,intensity}; a probe may push {on} only),
  // so a recovered renderer can be handed the overlay back through the same
  // public entry point (which re-arms the idle ticker and re-scales the world).
  let lastStreamOpts = null;
  // Old-ring compile records carried onto the recovered renderer's diag
  // (`device-recovered` → prevCompiles), so triage keeps the compile history
  // the swap would otherwise drop.
  const RECOVER_COMPILES_TAIL = 12;
  // #910 — this GPU compiles slowly. The app pushes its session-latched
  // verdict in (app/src/slowgpu.ts — a compile at the SLOW_GPU_GATE_MS bar,
  // or a compile still in flight that has run that long, per the renderer's
  // own `slow-compile-inflight` note) through setSlowGpu; the engine never
  // decides this on its own (a consumer that never calls it is never gated).
  // renderThumbTile reads it to refuse starting/awaiting a variant compile
  // for a cold tile: browsing un-baked presets stacked four 30-77 s compiles
  // into an already-slow GPU process and Chrome lost the device
  // (Windows/D3D12).
  let slowGpu = false;
  // #910 item 4 — prefer the specialized march variant over the shared
  // general one (docs/rca/rca-issue-910-windows-compile-freeze.md §4.2's
  // trade: a small, cacheable per-preset compile instead of one huge,
  // never-caching browse shader). Seeded from opts.preferSpecialized (the
  // persisted rung-2 fact, read BEFORE the boot race below — a method call
  // cannot reach a preview that does not exist yet) and kept in lockstep
  // with setSlowGpu: one variable drives the race gate, the live latch AND
  // the persisted fact.
  let preferSpecialized = !!opts.preferSpecialized;
  // W7-4a (WINDOWS_COMPILE_1_7.md §4.2, owner Q1/Q12) — the HOST rule's half
  // of that flag. `bootPolicy` is renderpolicy.js's bootRacePolicy(tier, host)
  // verdict, resolved the moment the capability record exists (applyBootPolicy
  // below): on a Windows + WebGPU host the boot hero never races the GENERAL
  // and browsing is specialized-first FOR THE SESSION, with the RENDERER's
  // warm queue serial (one compile at a time; the pick's urgent hold jumps
  // ahead) — but with no 14-day stamp and no thumb cold-skip, which stay tied
  // to the measured slow flag above. The R61 invariant ("preferSpecialized is
  // never set without the gate") therefore reads, from here on:
  //
  //     preferSpecialized = slowGpu || hostSpecialized
  //     renderer.setSlowGpu(slowGpu || hostSpecialized)   (the serial queue)
  //
  // at every site that derives them (applyBootPolicy + pushRendererState,
  // setSlowGpu, setBrowseStrategy, recoverDevice). `browsePin` is the
  // consumer's override (opts.browseStrategy / setBrowseStrategy) of the
  // BROWSE half only — the boot race is always bootRacePolicy's own verdict:
  // 'general' (the app passes it for ?slowgpu=0, the OFF switch, and for a
  // ?bake run, which must keep baking every tile from the one general shader)
  // browses general with the queue concurrent again, and on a Windows + WebGPU
  // host STILL does not race the general at boot; 'specialized' forces the
  // rule's browse half (and the serial queue) on any host. null = decide by
  // host. The whole rule is opt-in (opts.hostRule — see applyBootPolicy).
  let browsePin =
    opts.browseStrategy === "specialized" || opts.browseStrategy === "general"
      ? opts.browseStrategy
      : null;
  let bootPolicy = { race: false, browse: "general", reason: "unclassified" };
  let hostSpecialized = false;
  // The persisted seed keeps its say until the app's latch pushes its own
  // verdict (setSlowGpu) — the stamp is a promise that the gate follows at
  // attach, and a re-derivation in between (the host rule resolving at
  // capability time) must not drop it, or a stamped Mac would race its
  // general at boot again. setSlowGpu(flag) retires it, either way (opus
  // review #1 finding 8: the two copies agree, and a setSlowGpu(false) clears).
  let bootSeed = preferSpecialized;
  // Uncaptured WebGPU errors seen so far (the listener below). The still export
  // reads it either side of its render: a validation error that silently
  // dropped every pass is one of the ways a save comes back black.
  let uncapturedErrors = 0;
  // #473 — one-shot latch for the runtime tier demotion (onGpuDead). Shared by
  // the device-lost path below and the dead-GL gate in pump(), so whichever
  // fires first owns the transition and the app is told exactly once.
  let gpuDeadFired = false;
  const onFrame = opts.onFrame || (() => {}); // (ms) after each frame
  const onFrameStart = opts.onFrameStart || (() => {});
  // (active, kind, meta) — fires when the pump HOLDS a frame waiting for a
  // variant to compile, so the app can show a "compiling shader" hint.
  // Announced one frame BEFORE the compile is kicked, so the hint paints before
  // the GPU-process compile starves the compositor. kind ∈ shape|hybrid|morph|
  // formula. onCompileHold(false) when the compile lands and the frame draws.
  // W7-1a (docs/planning/WINDOWS_COMPILE_1_7.md §4.1) — the announce carries
  // meta = { boot, busy }:
  //   boot  no frame has been drawn yet (the boot hero, or a pick made during
  //         the splash). The hold's wall time is the boot's, not a pick's.
  //   busy  announced while the render token was held (announceWhileBusy
  //         below): the compile is kicked only when the pump is free again,
  //         so the hold's wall time includes that wait.
  const onCompileHold = opts.onCompileHold || (() => {});
  let compileHolding = false;
  // W7-1a — the announce-while-busy memo (S17). featVersion bumps on every
  // formula / coloring push; warmAtVersion is the version the live state was
  // last PREDICTED warm at, so a parked pump re-reads that verdict instead of
  // rebuilding frameFeatures on every tick. Only a "warm" verdict is kept: a
  // "cold" one announces the hold, and compileHolding then stops the reads.
  let featVersion = 0;
  let warmAtVersion = -1;
  let busyPeekArmed = false;
  // Fires SYNCHRONOUSLY after each live-canvas submit, before any await — the
  // only moment a WebGPU swap-chain canvas is readable from 2D/drawImage (one
  // task later it reads blank; same lifetime rule as createTileTarget's
  // "WHY NOT read the canvas" note in renderer.js). Consumers must read the
  // canvas inside the callback, not defer to a rAF. Never fires for offline/
  // export/capture draws (resized canvas or offscreen target — not the view).
  let onPresentCb = opts.onPresent || null;
  const firePresent = () => {
    if (!onPresentCb) return;
    try {
      onPresentCb();
    } catch (e) {
      console.error("onPresent:", e);
    }
  };
  // (where, error) when a frame fails. The pump already catches + logs so a
  // throw can't latch it shut, but console-only errors are invisible off-device
  // — a broken tier ran 9 days in production unreported (issue #206). The app
  // hooks this into its render-health beacon.
  const onRenderError = opts.onRenderError || (() => {});

  let renderer = null,
    hasGPU = false,
    backend = "none",
    capability = null; // CAPABILITY_PROBE.md — static machine class, set at boot
  let formula = null;
  // Last globals payload actually sent to the renderer on the FLAT path — the
  // standalone GLSL exporter (#291) reads it so its baked consts are the exact
  // values the on-screen render used (auto-levels sigLo/sigSpan included). Only
  // the flat branch sets it; hybrid/scene leave it stale (the exporter guards
  // those out and forces a fresh flat frame before reading — see getLastFrameState).
  let lastFrameState = null;
  // Formula morph (VIDEO_EXPORT_DRAWER_V2 tier-2 spike): when set, writeFrame
  // blends the current formula's DE toward morph.f by morph.t (WebGPU only —
  // other tiers render formula A). Null = every path exactly as before.
  let morph = null;
  // Coloring-mode crossfade (timeline transitions between views with different
  // color modes / palette toggles): {t, modeB, palOnB} — the shader shades
  // under both modes and mixes. Null = legacy shading. WebGPU only (the GL
  // writer ignores the extra word — those tiers keep the midpoint snap).
  let colorBlend = null;
  // Debug surface-quality overlay (#370, SPIRULAE_LEARNINGS Plan C3): a dev-only
  // heat view of a per-pixel march metric (0 off | 1 step-count | 2 overshoot |
  // 3 ∇DE instability). WebGPU tier ONLY; gated in the UI behind ?diag / the
  // showDiag pref. 0 renders byte-identically to before the field existed.
  let debugView = 0;
  // ORTHOGRAPHIC_VIEWS (#441) — the ortho half-height; 0 = perspective. Lives
  // HERE, as closure state, deliberately NOT on `cam`: the orbit model is a
  // tight {yaw,pitch,dist,fov,target} whose consumers (sharecodec's fixed-width
  // TAG.VIEW, interp's lerp, recenter, the ASCII tier's parallel copy) all break
  // on a new camera field. Keeping it here also means ONE place decides what
  // writeGlobals, stillBlob and the standalone bundles see. Transient by
  // design: not in the #c= share link, not across a formula switch.
  let orthoH = 0;
  // TINY PLANET (IDEAS 2026-08-21 wave) — the stereographic projection's field
  // of view in RADIANS; 0 = off (the plain frustum). Lives here as closure
  // state for exactly the reasons #441 spells out above: the orbit model is a
  // tight {yaw,pitch,dist,fov,target} whose consumers break on a new field,
  // and one place should decide what writeGlobals, stillBlob and the
  // standalone bundles see.
  //
  // TRANSIENCE — matched to ortho in v1, with one deliberate difference:
  //   • NOT in the #c= share link. sharecodec's TAG.VIEW is fixed-width, so a
  //     field there is a codec-version change; ortho took the same call. The
  //     TRADE, stated rather than discovered later: a tiny-planet shot cannot
  //     be shared as a LINK, only as the PNG/video it renders to (which do
  //     carry it — the projection is in the render, not a post-pass).
  //   • Survives a formula/preset switch, and an ORBIT does not clear it —
  //     where ortho drops on the first orbit pixel. That rule exists because
  //     ortho is a snap-to-inspect mode and "reaching for orbit is asking for
  //     3D space back". Tiny planet is the opposite kind of thing: a LOOK you
  //     compose in, and orbiting is how you turn the planet. Dropping it on
  //     drag would make the mode unusable.
  let planetFov = 0;
  // tan(planetFov/4) — the plane radius the frame's vertical half-extent
  // reaches under the stereographic map, i.e. what every tier actually wants
  // (WGSL camRight.w, GL uPlanetK, cpu.js planetK, pixelRay). Derived in ONE
  // place so the four mirrors cannot disagree about the quarter-angle.
  const planetK = () => (planetFov > 0 ? Math.tan(planetFov / 4) : 0);
  // 360° EQUIRECTANGULAR (IDEAS "360°/VR" row, mono v1) — the third answer to
  // "how does a pixel become a ray", and the second arm on tiny planet's
  // seams. On, every frame is the FULL 360×180 lat-long panorama (image
  // centre = camFwd, so orbiting rotates it naturally); saved at a 2:1 size
  // it IS a 360 photo. No parameter at all (the full sphere is the point —
  // a boolean, not an angle), so unlike the planet there is no slider and no
  // remembered value.
  //
  // TRANSIENCE — the planet's rules verbatim, for the planet's reasons: NOT
  // in the #c= share link (a 360 shot travels as the PNG it renders to);
  // survives a formula/preset switch; an ORBIT does not clear it (orbiting is
  // how you look around the panorama). Mutually exclusive with BOTH ortho and
  // planet, enforced in the three setters below.
  let equirectOn = false;
  // π·H/W of the FULL image — the longitude scale every tier wants (WGSL
  // camUp.w; the GL tier derives its own constant, it never tiles; cpu.js
  // divides by its own aspect; pixelRay cancels it). Derived in ONE place so
  // the mirrors cannot disagree — and from the FULL dims, which is what makes
  // a tile render exact: during a tiled export writeFrame sees the TILE's
  // res, so stillBlobTiled parks the plate's dims here first.
  let tiledFullDims = null; // [W, H] while stillBlobTiled is rendering
  const equirectS = (res) => {
    if (!equirectOn) return 0;
    const d = tiledFullDims || res;
    return d && d[0] > 0 ? Math.PI * (d[1] / d[0]) : 0;
  };
  // Zoom-to-surface (§5 navigation): a CPU distance field for the CURRENT
  // formula, built lazily and reused across zoom events, so a scroll/pinch can
  // cheaply probe where the surface is straight ahead. Invalidated whenever the
  // formula changes (setFormula). Null until first needed / on build failure.
  let cpuDE = null,
    cpuDEFor = null;
  let coloring = defaultColoring();
  const cam = makeCamera(
    opts.camera || { yawDeg: 35, pitchDeg: 22, dist: 24, fovDeg: 42 },
  );
  let needsDraw = false,
    scheduled = false,
    offline = false; // video export: while true the live rAF pump is suspended so
  // the offline render loop (captureFrame) fully owns the canvas/device.
  // ── Render-ownership lock (#710) ──────────────────────────────────────────
  // `busy` used to be a bare boolean with nine independent acquire/release
  // sites (pump frames, refine ticks, stills, tiles, thumbs, GL capture). A
  // pump refine frame whose fence resolved DURING a Save then ran its
  // boolean release and unlocked the export's hold — the next pump drew a
  // live-sized jittered sample into the export's canvas/Globals (#710's
  // corrupted-Save shape). `busy` is now a read-only MIRROR of the lock
  // (renderLock != null), written ONLY by tryAcquireRender/releaseRenderToken:
  // a release must present the token its acquire returned, so a stale release
  // is a no-op instead of an unlock. The owner tag rides along for
  // diagnostics (renderOwner()) and for the app-level mutual exclusion the
  // animate/export streams key off it.
  let busy = false; // mirror of (renderLock != null) — hot-path readers only
  let renderLock = null; // { id, owner } while held; null when free
  let renderLockSeq = 0; // token ids — monotonically increasing, never reused
  let renderDrainWaiters = []; // resolvers parked by drainRender()
  function tryAcquireRender(owner) {
    if (renderLock) return null;
    renderLock = { id: ++renderLockSeq, owner: String(owner || "anon") };
    busy = true;
    return renderLock.id;
  }
  function releaseRenderToken(token) {
    if (!renderLock || renderLock.id !== token) return false; // stale/foreign
    renderLock = null;
    busy = false;
    if (renderDrainWaiters.length) {
      const ws = renderDrainWaiters;
      renderDrainWaiters = [];
      for (const w of ws) w();
    }
    return true;
  }
  const renderOwner = () => (renderLock ? renderLock.owner : null);
  // Resolves once nothing holds the render lock — i.e. once any in-flight
  // pump frame's finally has run and released. New PUMP frames cannot start
  // between the resolve and the awaiter's continuation (a rAF macrotask never
  // preempts a microtask), so `await drainRender(); tryAcquireRender(...)` is
  // an atomic handoff for the export paths below.
  function drainRender() {
    if (!renderLock) return Promise.resolve();
    return new Promise((r) => renderDrainWaiters.push(r));
  }
  // Exclusive acquisition for exports/thumbnails: wait out transient PUMP
  // ownership (an in-flight live frame or refine tick), but never wait on
  // another export — two exports interleaved on one canvas is the corruption
  // #710 exists to prevent, so the second claimant fails fast and the caller
  // surfaces it instead of silently mixing frames.
  async function acquireRenderExclusive(owner) {
    for (;;) {
      const tok = tryAcquireRender(owner);
      if (tok != null) return tok;
      const holder = renderOwner();
      if (holder !== "pump" && holder !== "pump-accum") {
        // #910 item 5 — the device swap holds the lock for a few seconds; the
        // app shows this message verbatim in its Save/export catch, so say it
        // the way the device-lost sentences do, not as a lock diagnostic.
        if (holder === "recover")
          throw new Error(
            "the GPU is being recovered — try again in a few seconds",
          );
        throw new Error(
          `render busy: "${holder}" owns the renderer — ${owner} refused`,
        );
      }
      await drainRender();
    }
  }
  let quality = "full",
    moveQuality = "balanced", // #32 — render tier while moving: smooth|balanced|full
    df64Engaged = false, // deep zoom P4 — hysteresis latch (see df64Update)
    df64Mode = "auto", // deep zoom P4 — setDf64 override ('auto' | 'off')
    lastDf64 = false, // what the last written frame actually sent (renderInfo)
    // Perturbation tier (PR-4): its own latch + lever, superseding df64 when
    // both are eligible (impl plan D10). The reference orbit is cached by a
    // (iters, target-generation, formula-signature) key and re-uploaded on
    // any staleness (re-pin, auto-detail boost, formula edit — plan D5).
    // Field report 2026-08-01 (iPad, PR-4 preview): "kills gpu easily" —
    // mobile-class GPUs sit under much tighter compositor watchdogs, and a
    // deep pt settle (512 steps × 50+ iters × the dual-switch kernel) can
    // blow one before the band predictor has a pt-tier measurement. Until
    // the fleet pass (plan PR-5) proves the tier per device class, pt
    // defaults OFF on touch devices — setPt('auto') re-enables for testing,
    // and the tier-tagged predictor below right-sizes the first settle
    // everywhere else.
    ptMode = isTouch ? "off" : "auto", // setPt override ('auto' | 'off')
    ptEngaged = false,
    lastPt = false, // did the last written frame carry the pt variant?
    ptOrbit = null,
    ptOrbitKey = "",
    // #551 — how many times the reference orbit was actually REBUILT this
    // session. D5's law is "at re-pin/boost rate, never per frame", and the
    // only way to see a violation is to count: a flythrough whose rebuild
    // count tracks its frame count is the defect, one that tracks its re-pins
    // is the law. Surfaced on renderInfo beside the other tier diagnostics.
    ptOrbitBuilds = 0,
    lastPtWhy = "", // #551 — which gate clause last denied the pt tier
    ptTfx = null, // BigInt[3] — the exact target (D6); null until first sync
    ptTfxGen = 0, // bumped on every exact nudge/rebase (cache key component)
    ptMirror = null, // the f64 target ptTfx corresponds to (drift detection)
    autoDetail = opts.autoDetail ?? true, // raise iters with zoom depth (§6)
    detailOverride = null, // §6 — manual ABSOLUTE iters set from the Detail slider;
    // one-shot, lets the user drop below auto-detail's floor; cleared on next zoom
    autoRotate = false,
    settleTimer = null,
    // #709 — settle generation counter. The banded settle/refine loops used to
    // abort ONLY on `quality !== "full"`, but bumpInteract's 200 ms settleTimer
    // restores quality to "full" — a gesture whose whole low-window opens and
    // closes inside ONE band fence (worst bands measured ~917 ms) was never
    // observed and the stale settle ground on with pre-gesture Globals. The
    // gen is bumped per interaction and never restored, so the loops compare
    // against the value they started with — a lossless abort channel.
    settleGen = 0,
    spinSpeed = 0.7,
    spinTilt = 0; // 0° = turntable (spin around +Z) … 90° = tumble (around +X)
  // #562 — one-shot arm so the #476 entry clamp setFormula just applied
  // survives the load's own immediately-following frameTo retarget-reset; see
  // makeEntryClampArm's doc in renderpolicy.js for the full sequencing.
  const entryClampArm = makeEntryClampArm();
  // Boot uses the hero's specialized march variant for a fast first paint; once
  // it's on screen we flip to the GENERAL (compile-once, reused) variant for all
  // subsequent formulas so browsing never fires a per-preset compile (renderer
  // prewarmGeneralFor). Flipped true after the first successful draw.
  let browseMode = false;
  // Orbit inertia (§3.3): a glide step-function while coasting after a flick
  // (advanced inside pump — see there), plus the release-velocity tracker fed
  // by the orbit drag. Orbit drags only: pan/pinch never glide (pan inertia at
  // depth flings the user across the structure), nor does reduced-motion.
  let glide = null,
    glideT = 0,
    dragMode = null; // 'orbit' | 'pan' | 'pinch' — what the current drag is doing
  // DE-scaled cruise (§4) — hold-to-fly, advanced in pump like glide. dir +1
  // in / −1 out; the ahead-probe is throttled to every 3rd frame; hasHit
  // routes between asymptotic approach and open-space drift (cruise.js).
  let cruise = null; // { dir, t, tick, hasHit }
  const dragVel = makeVelocityTracker();
  const reducedMotion = () =>
    window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches ?? false;
  // Spin axis from the tilt angle: tilts from vertical (+Z) toward +X.
  const spinAxis = () => [
    Math.sin((spinTilt * Math.PI) / 180),
    0,
    Math.cos((spinTilt * Math.PI) / 180),
  ];

  // ── #910 item 5 — WebGPU attach + device-loss recovery ─────────────────────
  // Every setter-pushed renderer flag, re-applied in ONE place (R63): a fresh
  // renderer starts at slowGpu=false / preferSpecialized=false, and a
  // recovered device that forgot either would rebuild with concurrent warms
  // and ungated cold thumbs — the conditions that just killed it. Called right
  // after createRenderer at boot AND inside attachWebGPU(), so the next flag
  // added here cannot be forgotten on recovery.
  function pushRendererState(r) {
    // W7-4a (PR #1001 review, finding 1) — the RENDERER's flag is the serial
    // warm queue; it takes the gate OR the host rule. Without the boot-race
    // general a Windows box whose specialized compiles land under 10 s (the
    // RDNA3 laptop: 8.7 s / 9.0 s) never measures slow, and its warms — hero
    // + ★ Mine strip tiles + background prewarm + Breed/slices/pick — would
    // run concurrently, #910's exact shape. The PREVIEW's `slowGpu` stays the
    // measured gate alone: no thumb cold-skip, no stamp under the rule.
    r.setSlowGpu?.(slowGpu || hostSpecialized);
    r.setPreferSpecialized?.(preferSpecialized);
  }
  // Capability probe (docs/planning/CAPABILITY_PROBE.md) — classify the MACHINE
  // from the static signals now known (adapter identity + host), the moment the
  // backend is chosen. Zero-cost, OBSERVE-ONLY: the app reports it to /stats so
  // the tier thresholds can be calibrated on the real fleet. Acting on the tier
  // (cheaper boot variant for 'slow', sharper first frame for 'fast') is a
  // separate change through the soak ladder — this slice only measures + exposes.
  // Factored (R68) so a recovered device recomputes from the NEW adapter — the
  // re-request after a GPU-process crash may hand back a different one (WARP).
  function computeCapability(r, be) {
    const ad = r?.getDiag?.()?.adapter ?? null;
    const isSoftware = !!r?.getDiag?.()?.isFallback;
    const cores = navigator.hardwareConcurrency || 0;
    // W7-4a — the host OS beside `cores`: opts.host.os (a test/consumer
    // injection) wins, else renderpolicy.js's detectHostOS over the live
    // navigator (userAgentData where Chromium has it, platform + UA elsewhere).
    const host = opts.host?.os
      ? String(opts.host.os)
      : detectHostOS({
          uaPlatform: navigator.userAgentData?.platform ?? "",
          platform: navigator.platform ?? "",
          ua: navigator.userAgent ?? "",
        });
    return {
      backend: be,
      adapter: ad,
      isSoftware,
      cores,
      host,
      deviceMemory: navigator.deviceMemory || 0,
      dpr: Math.min(window.devicePixelRatio || 1, DPR_CAP),
      tier: classifyTier({
        backend: be,
        vendor: ad?.vendor ?? "",
        architecture: ad?.architecture ?? "",
        description: ad?.description ?? "",
        isSoftware,
        cores,
      }),
      boot: null, // filled by applyBootPolicy — the record is the diag's read
    };
  }
  // W7-4a — resolve the boot-race / browse policy from the capability record
  // and re-derive preferSpecialized under R61' (slowGpu || hostSpecialized).
  // Called wherever `capability` is (re)assigned and by setBrowseStrategy. It
  // only sets the LOCAL flags: the renderer copies are pushed by the caller
  // (pushRendererState — one place, R63) so a recovered device cannot miss
  // them. The host rule is OPT-IN (`opts.hostRule`, passed by the flagship):
  // a raw-engine consumer (formula-creator's 117-tile gallery, the games,
  // tesselava, the demo) keeps the tier-only verdict on every host — it never
  // gets the app's slow-GPU latch either, so a specialized-first session
  // there would be 117 concurrent specialized compiles with no queue.
  // `browsePin` sets ONLY the browse half; `race` is always the policy's own
  // answer — a 'general' pin on a Windows + WebGPU host (the app's ?slowgpu=0)
  // browses general WITHOUT bringing the 51–63 s boot race back.
  function applyBootPolicy() {
    const tier = capability?.tier;
    const policy = opts.hostRule
      ? bootRacePolicy(tier, {
          os: capability?.host ?? "unknown",
          backend: capability?.backend ?? backend,
        })
      : { race: shouldRaceGeneralAtBoot(tier), browse: "general", reason: "tier" };
    bootPolicy = browsePin
      ? { race: policy.race, browse: browsePin, reason: "pinned" }
      : policy;
    if (capability) capability.boot = bootPolicy;
    hostSpecialized = bootPolicy.browse === "specialized";
    preferSpecialized = slowGpu || hostSpecialized || bootSeed;
  }
  // The fresh-adapter software check the post-attach re-verdict reads: the
  // capability probe's isFallback, OR renderer.js's own description-regex
  // note (WARP / SwiftShader / llvmpipe — it already flags those at boot).
  function isSoftwareRenderer(r) {
    const d = r?.getDiag?.();
    if (!d) return false;
    if (d.isFallback) return true;
    return (
      Array.isArray(d.events) &&
      d.events.some((e) => e && e.kind === "software-adapter")
    );
  }
  // #473 — FALL A TIER (today's path, verbatim): the ladder's runtime demotion
  // rung is how a dead WebGL2 tier reaches the ASCII view (the glHealth gate in
  // pump()); the same verdict → the same handler → the app attaches the
  // CPU/ASCII renderer and the user keeps a LIVE view. Also the bounded end of
  // the #910 item 5 recovery: past DEVICE_RECOVER_MAX / inside
  // DEVICE_RECOVER_STABLE_MS / no adapter / a software adapter all land here.
  function demoteDevice(v) {
    // #910 item 0 — the fallback note also carries triage fields nothing here
    // decides on: `skip` (what the pump was doing when the loss landed —
    // H-K2/H-K3 read compile-pile-up vs a stuck dispatch off this), `inFlight`
    // (mirrors renderer.js's own device-lost note), and `msSinceSubmit` (null
    // before the first submit — renderer.js:lastSubmitAt).
    const sinceSubmit =
      renderer?.lastSubmitAt == null
        ? null
        : Math.round(performance.now() - renderer.lastSubmitAt);
    gpuDeadFired = true;
    hasGPU = false; // scheduleDraw() no-ops from here
    noteDiag("device-lost-fallback", {
      reason: v.reason,
      skip: lastSkip,
      inFlight: renderer?.getInFlightCompiles?.() ?? [],
      msSinceSubmit: sinceSubmit,
      recoveries,
    });
    try {
      opts.onGpuDead?.(v.reason);
    } catch {
      /* the app's fallback must never re-enter the pump */
    }
  }
  // The current-generation device-lost branch. `prev` is the latch's value
  // before this event set it (the handler latches FIRST, unconditionally — the
  // pump must not submit to a dead device while the verdict is computed —
  // and an `ignore` verdict hands the prior value back, R25).
  function onDeviceLost(detail, prev) {
    if (gpuDeadFired) return; // already fell a tier — the latch stays up
    const loss = { reason: detail?.reason, message: detail?.message };
    const destroyed = String(loss.reason || "").toLowerCase() === "destroyed";
    // Boot's own attach is still in flight (`renderer` not yet installed):
    // park the loss — boot re-dispatches it once its attach has settled — so
    // a recovery never races boot's `renderer = await attachWebGPU()`. The
    // latch stays up meanwhile.
    if (!booted) {
      if (!destroyed) bootLoss = loss;
      return;
    }
    // A recovery is running and THIS generation's device was lost: the old
    // device's stragglers never get here (generation guard), so this is the
    // replacement dying before the recovery finished. Mark the in-flight
    // recovery failed — its post-attach re-verdict demotes — and keep the
    // latch up. A "destroyed" here is the seam's own destroy of the old
    // device landing before the generation bump (the lock was held): not a
    // new death, ignored with the latch kept.
    if (recovering) {
      if (!destroyed) recoveryLostAgain = loss;
      return;
    }
    const v = deviceLossVerdict({
      ...loss,
      recoveries,
      msSinceRecovery: recoveries
        ? performance.now() - lastRecoveryAt
        : Infinity,
      offline,
    });
    if (v.action === "ignore") {
      // R25: an `ignore` hands the prior latch value back — EXCEPT for a
      // "destroyed" on the LIVE generation. Our own teardowns are dropped
      // before this handler (dispose() runs behind a generation bump, the
      // seam's destroy behind `recovering`, a demoted session behind
      // gpuDeadFired), so a live "destroyed" is an EXTERNAL destroy of a
      // device that is genuinely gone: keep the latch up, exactly as before
      // item 5 (the pump must not submit to it; stillBlob's black-capture
      // refusal and the stillfail probe rely on it), and never demote for it.
      if (v.reason !== "destroyed") deviceLost = prev;
      return;
    }
    if (v.action === "defer") {
      pendingRecovery = loss; // consumed by setOffline(false)
      return;
    }
    if (v.action === "recover") {
      void recoverDevice(loss);
      return;
    }
    demoteDevice(v);
  }
  // Create the WebGPU renderer on `canvas` and wire everything a live device
  // needs: the generation-stamped onTrouble, the setter-pushed flags, the
  // uncapturederror listener, the capability probe. WebGPU-ONLY (R36): the GL
  // fallback lives in boot's catch below and cannot apply to a canvas that
  // already holds a "webgpu" context, so a throw here goes to the recovery
  // verdict as adapterAvailable:false. `timeoutMs` races the attach only when
  // given — recoverDevice passes DEVICE_RECOVER_ATTACH_MS, boot passes
  // nothing (R81): a requestDevice that is merely slow at boot on a loaded GPU
  // process is the #910 population, and today it simply waits.
  async function attachWebGPU({ timeoutMs = 0 } = {}) {
    const gen = ++rendererGen;
    // #476 Part C: renderer.js only NOTES device-lost (it fires onTrouble);
    // nothing stopped the pump, so on the 2026-08-01 iPad the loop kept
    // submitting resources bound to the DEAD device → a 5 ms-later "device
    // mismatch" uncaptured-error storm. Latch the guard here and forward the
    // event to the app so it's logged + toasted, not silent. #477 handles the
    // DIFFERENT watchdog-fence hang (which fires NO device-lost), so this
    // composes rather than overlaps.
    const onTrouble = (kind, detail) => {
      // A previous device's event — its genuine "destroyed" from dispose(),
      // or a straggler after the swap — never reaches the latch.
      if (gen !== rendererGen) return;
      const prev = deviceLost;
      if (kind === "device-lost") {
        deviceLost = true;
        console.error(
          "preview: WebGPU device lost —",
          detail?.reason ?? "unknown",
          detail?.message ?? "",
        );
      }
      try {
        opts.onGpuTrouble?.(kind, detail);
      } catch {
        /* reporting must never break the frame */
      }
      // #908 — a live frame whose variant was cold drew a stand-in while the
      // real one compiled in the background (renderer.js activeMarch); the
      // pump's own prediction still reads "warm", so nothing else would
      // repaint. One base frame now picks up the landed variant. A FAILED
      // compile (ok:false, already in diag as compile-error) repaints too:
      // the renderer never defers that key again, so that frame takes the
      // sync build — the pre-#908 path for a broken shader (validation
      // errors in diag, no picture) — instead of leaving the stand-in, a
      // plausible-looking picture of another variant, on screen.
      if (kind === "march-deferred-landed") scheduleDraw();
      // Fires after the forward above so the diag ring reads in event order.
      if (kind === "device-lost") onDeviceLost(detail, prev);
    };
    const make = createRenderer(canvas, {
      // #910 item 0 — passthrough for a headless/test-injected navigator.gpu
      // provider (renderer.js already reads opts.gpu for the adapter/device
      // stub). No app-visible change: undefined here is exactly what
      // renderer.js falls back to globalThis.navigator?.gpu for.
      gpu: opts.gpu,
      // DEV KNOB ?slowcompile=<ms> (see renderer.js timedPipelineAsync):
      // undefined for every consumer that does not pass it.
      compileDelayMs: opts.compileDelayMs,
      onTrouble,
    });
    let r;
    if (timeoutMs > 0) {
      let timer = 0;
      const timeout = new Promise((_res, rej) => {
        timer = setTimeout(
          () =>
            rej(new Error(`WebGPU re-attach exceeded ${timeoutMs} ms (#910)`)),
          timeoutMs,
        );
      });
      try {
        r = await Promise.race([make, timeout]);
      } catch (e) {
        // A late arrival after the timeout owns a device nobody will draw on:
        // orphan its handler and release it when (if) it lands.
        rendererGen++;
        make.then(
          (late) => late.dispose?.(),
          () => {},
        );
        throw e;
      } finally {
        clearTimeout(timer);
      }
    } else r = await make;
    currentOnTrouble = onTrouble;
    hasGPU = true;
    backend = "webgpu";
    // Surface async WebGPU validation errors (P3) — without this a bad bind
    // group / pipeline silently drops every pass in the submit: black canvas,
    // no exception anywhere. Costs nothing when healthy. Also route to the diag
    // reporter so it's visible on-page (crash triage on Brave/Windows).
    r.device.addEventListener?.("uncapturederror", (e) => {
      const msg = e.error?.message || String(e);
      // #476 Part C: once the device is lost, every in-flight submit trips a
      // "device mismatch" error — don't storm the reporter with them (the pump
      // has already stopped; these are the last queued frames draining).
      if (deviceLost) return;
      uncapturedErrors++;
      console.error("WebGPU uncaptured:", msg);
      try {
        opts.onGpuTrouble?.("uncaptured-error", { message: msg });
      } catch {
        /* reporting must never break the frame */
      }
    });
    capability = computeCapability(r, backend);
    // W7-4a — the host rule is resolved from THIS adapter's record, then the
    // flags go into the renderer. #910 item 4 — pushing the persisted/initial
    // verdict as soon as the renderer exists is what makes a stamped (or
    // Windows + WebGPU) session's very first compile specialized-first; the
    // boot-race gate in the pump is the other half — it must never even try
    // to warm the general. Item 5: the same call hands a recovered renderer
    // both flags back (R63). Nothing awaits between createRenderer resolving
    // and here, so no pump tick can run against an un-pushed renderer.
    applyBootPolicy();
    pushRendererState(r);
    // Notes recorded before any ring existed land on the first one.
    if (earlyDiag.length) {
      const ring = r.getDiag?.();
      if (ring && Array.isArray(ring.events)) ring.events.push(...earlyDiag);
      earlyDiag.length = 0;
    }
    return r;
  }
  // Re-create the device in place after a `recover` verdict. Order matters:
  // drain the #710 render lock (an in-flight pump frame's finally must run
  // before its renderer goes away), snapshot the old diag ring (the new
  // renderer starts an empty one), dispose, attach under the recovery
  // timeout, re-verdict against the adapter that actually came back, then the
  // §5.2 resets — and `deviceLost` clears ONLY after all of that succeeded.
  // What is lost: every compiled march pipeline (the hero recompiles — item 4
  // makes it the specialized one on a gated box); what is free: formula/
  // scene/camera/coloring (writeFrame rewrites per frame). NO `inFlight`
  // reset (R26): the interactive fence's done() decrements it with only a
  // per-frame `settled` guard, so an old-device fence settling after a reset
  // would drive it negative and disable the backpressure gate for the
  // session; a destroyed device's onSubmittedWorkDone() settles → done() →
  // the counter drains to zero by itself.
  async function recoverDevice(loss) {
    if (recovering) return;
    recovering = true;
    recoveryLostAgain = null;
    const attempt = recoveries + 1;
    const old = renderer;
    const prevCapability = capability;
    const oldDiag = old?.getDiag?.();
    const prevCompiles = Array.isArray(oldDiag?.compiles)
      ? oldDiag.compiles.slice(-RECOVER_COMPILES_TAIL)
      : [];
    const inFlightCompiles = old?.getInFlightCompiles?.() ?? [];
    const spacing = () =>
      recoveries ? performance.now() - lastRecoveryAt : Infinity;
    let tok = null;
    let recovered = false;
    try {
      // OWN the renderer for the whole swap (opus review #2 finding 3):
      // drainRender() only waits for the lock to be FREE, and the
      // dispose() → await attachWebGPU() window is lock-free — a beginThumbs
      // claim or a bare renderThumbTile could draw through the disposed
      // renderer. Wait out any holder instead (a Save fails fast on
      // deviceLost; a thumb batch's tiles return null while recovering) and
      // hold the exclusive lock until the new renderer is installed. A
      // pump frame's finally releases into this loop, so an in-flight frame
      // still completes before its renderer goes away. Accepted window: a
      // tiled export holding the lock keeps `recovering` up for one tile's
      // readback budget (mapGuarded) past DEVICE_RECOVER_ATTACH_MS — its
      // mapAsync rejects on the lost device and the loop then proceeds.
      for (;;) {
        tok = tryAcquireRender("recover");
        if (tok != null) break;
        await drainRender();
      }
      // Orphan the old device's handler ahead of the destroy below (belt; the
      // `recovering` branch in onDeviceLost is the braces) — dispose() fires
      // its genuine "destroyed" loss and that must never read as a new event.
      rendererGen++;
      try {
        old?.dispose?.();
      } catch {
        /* the device is already gone — nothing to release */
      }
      let r;
      try {
        r = await attachWebGPU({ timeoutMs: DEVICE_RECOVER_ATTACH_MS });
      } catch (e) {
        console.error("preview: WebGPU re-attach failed —", e?.message || e);
        capability = prevCapability;
        demoteDevice(deviceLossVerdict({ ...loss, adapterAvailable: false }));
        return;
      }
      // Re-verdict against what actually came back. The adapter may not be
      // the one that died (WARP after a GPU-process crash) — a software
      // adapter is disposed and demoted, never drawn on. And the NEW device
      // may already be gone (recoveryLostAgain — finding 1: its `lost` fires
      // once, so declaring success here would park the pump on a dead device
      // for the rest of the session). Runs with the PRE-increment recoveries
      // (R83).
      const again = recoveryLostAgain;
      const v2 = deviceLossVerdict({
        ...(again || loss),
        recoveries,
        msSinceRecovery: spacing(),
        softwareAdapter: isSoftwareRenderer(r),
        lostDuringRecovery: !!again,
      });
      if (v2.action !== "recover") {
        // This dispose fires "destroyed" on what is still the live
        // generation — bump it first so the handler drops that event.
        rendererGen++;
        try {
          r.dispose?.();
        } catch {
          /* best-effort */
        }
        // The rejected adapter's record must not replace the session's.
        capability = prevCapability;
        demoteDevice(v2);
        return;
      }
      renderer = r;
      // §5.2 resets: the settled/accumulated frame and its measurement belong
      // to a device that no longer exists — re-measure coarse-first.
      accumN = -1;
      compileHolding = false;
      warmAtVersion = -1; // W7-1a — a fresh device has nothing warm
      measuredFor = null;
      // A cap, not onFenceTimeout's halving (R75): the same lever, so the
      // recovered device's first settle is cheap.
      settleScaleCap = Math.min(settleScaleCap, 0.5);
      // R61/R76 — the invariant: preferSpecialized is never set without the
      // gate OR the W7-4a host rule (slowGpu || hostSpecialized). A device
      // lost while the latch had gated rebuilds on the cheapest variant, a
      // Windows + WebGPU host keeps its session-only specialized-first browse;
      // a box with neither did not die of compile load and recompiles its
      // general as before.
      if (slowGpu || hostSpecialized) preferSpecialized = true;
      pushRendererState(renderer);
      recoveries++;
      lastRecoveryAt = performance.now();
      ptOrbitKey = ""; // the reference orbit lives in a buffer that is gone — re-upload on the next pt frame
      // Streamlines: through the PUBLIC setter (re-arms streamRaf — streamTick
      // returned without re-arming while deviceLost — and re-scales the world
      // for the renderer that lacks it), NOT renderer.setStreamlines (R37).
      if (streamOn) setStreamlinesPublic({ ...(lastStreamOpts || {}), on: true });
      noteDiag("device-recovered", {
        attempt,
        reason: loss.reason ?? "unknown",
        inFlightCompiles,
        prevCompiles,
      });
      try {
        opts.onGpuRecovered?.(attempt);
      } catch {
        /* the app's re-push must never break the recovery */
      }
      deviceLost = false;
      recovered = true;
    } finally {
      recovering = false;
      // Release BEFORE the kick: scheduleDraw gates on `busy`.
      if (tok != null) releaseRenderToken(tok);
      if (recovered) scheduleDraw();
    }
  }

  // #932 — WebGL2 tier death (any reason: context loss, compile/link/draw
  // fault). Declared ahead of the renderer attach because the bounded
  // context-loss timer below (glTrouble) can fire this from an async GL
  // event at any point in the session — not only from the frame-gated poll
  // further down (GL_HEALTH_WINDOW), which the #932 report showed goes
  // silent past its own first 8 frames.
  let glDead = false;
  function demoteGl(reason) {
    if (glDead) return; // #473/#932 — one demotion per session, either path
    glDead = true;
    hasGPU = false;
    gpuDeadFired = true;
    noteDiag("gl-fallback", { reason });
    try {
      opts.onGpuDead?.(reason);
    } catch {
      /* the app's fallback must never re-enter the pump */
    }
  }
  // #932 — a webglcontextlost not followed by webglcontextrestored within
  // this window demotes the session to ASCII AT ANY FRAME. #708 wired
  // preventDefault so the browser CAN restore the context, but an eviction
  // that never restores (iOS tab suspend/eviction is the field shape) used
  // to leave the canvas frozen forever once framesDrawn passed
  // GL_HEALTH_WINDOW and the poll below stopped running. There is nothing to
  // re-create here (the browser owns the restore, unlike the WebGPU tier's
  // recoverDevice) — this only bounds the WAIT, on the same order of
  // magnitude as the WebGPU tier's re-attach budget (#910 item 5).
  const GL_CONTEXT_RESTORE_MS = DEVICE_RECOVER_ATTACH_MS;
  let glContextLostTimer = null;
  // #932 review round 1 (minor) — tracked from the raw event, NOT read back
  // via `renderer.glHealth()` at the timer's expiry: `renderer` is only
  // assigned once `await createRendererGL(...)` resolves below, and the
  // listener that calls glTrouble is wired INSIDE that call, before it
  // returns. A loss landing in that (vanishingly short, but real) boot
  // window would otherwise expire the timer against an undefined `renderer`,
  // demote nothing, and never re-arm — the canvas would stay frozen exactly
  // like the bug this fix closes. Tracking the loss locally makes the timer
  // self-contained.
  let glContextCurrentlyLost = false;
  function glTrouble(kind, detail) {
    try {
      opts.onGpuTrouble?.(kind, detail);
    } catch {
      /* forwarding must never break the tier */
    }
    if (kind === "webglcontextlost") {
      glContextCurrentlyLost = true;
      // A second loss before the first's timer fired (or a stale restore
      // whose rebuild failed) restarts the SAME bounded wait — never two
      // pending timers racing to double-demote.
      if (glContextLostTimer != null) clearTimeout(glContextLostTimer);
      glContextLostTimer = setTimeout(() => {
        glContextLostTimer = null;
        if (glContextCurrentlyLost) demoteGl("webgl2 context lost");
      }, GL_CONTEXT_RESTORE_MS);
    } else if (kind === "webglcontextrestored" && !detail?.rebuildFailed) {
      // A clean restore recovers the tier (#708) — cancel the pending
      // demotion. A restore whose rebuild itself failed
      // (detail.rebuildFailed) leaves the fault latches up, so the timer
      // must keep running toward demotion instead of being cancelled here.
      glContextCurrentlyLost = false;
      if (glContextLostTimer != null) {
        clearTimeout(glContextLostTimer);
        glContextLostTimer = null;
      }
    }
  }

  // Renderer fallback ladder: WebGPU → WebGL2 → (none → app shows the ASCII view).
  // opts.backend forces a tier for testing: 'webgl2' skips WebGPU; 'ascii'/'none'
  // skips both (so the app falls to the ASCII view even with a GPU present).
  const force = opts.backend;
  try {
    if (force === "webgl2" || force === "ascii" || force === "none")
      throw new Error("forced " + force);
    renderer = await attachWebGPU(); // boot: no timeout (R81)
  } catch (e) {
    if (force !== "ascii" && force !== "none") {
      try {
        const { createRendererGL } = await import("./renderer_gl.js");
        // Give the GL tier the SAME diag hook the WebGPU tier gets (compile/link
        // /context/draw faults → app diag.ts), plus the ?glfail test hook.
        renderer = await createRendererGL(canvas, {
          onTrouble: glTrouble,
          glFail: opts.glFail,
        });
        hasGPU = true;
        backend = "webgl2";
      } catch (e2) {
        console.error("WebGL2 unavailable:", e2?.message || e2);
        hasGPU = false;
      }
    }
    if (!hasGPU && !force) console.warn("WebGPU unavailable:", e?.message || e);
  }
  // #910 item 5 — boot's attach has settled: a loss that landed while it was
  // in flight was parked by onDeviceLost; re-dispatch it now that `renderer`
  // is installed, so it takes the normal verdict path (recover on a first
  // loss) instead of racing boot's own assignment.
  booted = true;
  if (backend !== "webgpu") {
    // Boot settled on a LOWER rung after a WebGPU device had been minted and
    // lost (the attach threw past `device.lost` wiring). `deviceLost` is a
    // WebGPU-tier fact, but scheduleDraw/pump gate on it regardless of
    // backend — left up, the GL rung would draw nothing, with no toast and
    // no ASCII (pre-item-5 this shape demoted). Clear the tier's latch and
    // drop the parked loss: the GL rung is trusted on its own terms — its
    // dead-tier gate (glHealth, #206) still demotes a black GL canvas — and
    // on `none` the app's own !hasGPU boot path already takes the ASCII
    // view. Nothing more can arrive for a ring that will never exist.
    deviceLost = false;
    bootLoss = null;
    earlyDiag.length = 0;
  } else if (bootLoss) {
    // A loss that landed while boot's attach was in flight: re-dispatch it
    // through the normal verdict now that `renderer` is installed.
    const parked = bootLoss;
    bootLoss = null;
    onDeviceLost(parked, deviceLost);
  }
  // Detect-broken-GL auto-fallback state. The WebGL2 tier fails DARK (#206): a
  // dead tier (frag compile/link fail, or a GL error on the first draws) draws
  // BLACK while the pump reports frames advancing + skip:"drew" + impossibly
  // fast ms. glHealth() (pure classifier) is polled for the first few frames;
  // once dead we stop the GPU pump and hand the app the reason so it falls to
  // the ASCII view. `glDead` (declared above, ahead of the renderer attach)
  // guards the transition to fire exactly once, shared with glTrouble's
  // bounded context-loss timer (#932).
  const GL_HEALTH_WINDOW = 8; // poll only the first frames — getError is first-draws-only
  capability = computeCapability(renderer, backend);
  // W7-4a — same verdict as attachWebGPU's (same inputs) on the WebGPU rung;
  // on the GL/none rungs it records `boot` for the diag (never 'host-rule':
  // the rule is WebGPU-only) and the flags stay false — those renderers have
  // no general/specialized split to push. The app's `render: boot=…` diag
  // line reads the verdict off getCapability(); deliberately NOT a noteDiag —
  // that is the trouble channel (onGpuTrouble → "⚠ GPU diagnostics" + a
  // localStorage write on every healthy boot).
  applyBootPolicy();
  // Feature-gated march variants (renderer.js) build lazily on first use. The
  // boot variant is flat + Surface; the pump/tile paths below prewarm whatever
  // variant a frame needs (async) and HOLD the frame until it's ready, so the
  // first shape/color-mode/numeric use is a background compile, not a freeze.
  // Nudge the current formula's variant warm shortly after boot settles, in
  // case the hero itself needs one (e.g. a Glow or scene hero).
  if (renderer?.prewarmMarchFor)
    setTimeout(() => {
      if (formula) renderer.prewarmMarchFor(frameFeatures(formula));
    }, 2000);

  function scheduleDraw() {
    if (!hasGPU || offline || deviceLost) return; // #476 Part C: dead device — don't re-arm
    needsDraw = true;
    if (!scheduled && !busy) {
      scheduled = true;
      requestAnimationFrame(pump);
    } else if (
      busy &&
      !scheduled &&
      !compileHolding &&
      !busyPeekArmed &&
      warmAtVersion !== featVersion
    ) {
      // W7-1a — the render token is held, so no pump is scheduled and none
      // will run until the holder releases (a settle parked on its fence is
      // the H3 shape). Peek on the next rAF instead: see announceWhileBusy.
      busyPeekArmed = true;
      requestAnimationFrame(busyPeek);
    }
  }
  // ── Field streamlines (lab — core/streamlines.js, WebGPU tier only) ───────
  // While the overlay is on, a lightweight rAF ticker keeps the particles
  // moving between REAL frames: renderer.tickStreamlines() re-presents the
  // composed snapshot of the last frame + freshly-advected points, with no
  // march and no accumulation touched. It stands down whenever the pump owns
  // the frame (scheduled/busy — real draws carry the overlay themselves via
  // the renderer's drawTo/drawAccum hook) and while an offline export holds
  // the canvas.
  let streamOn = false;
  let streamRaf = 0;
  // World-scale probe (R3 — the Mandelbox lesson): presets do NOT share a
  // world size. Mandelbox renders at ~9-unit radius (camera dist 24) while
  // Menger/bulbs sit near 1.3, and a fixed spawn/bound world buried every
  // Mandelbox particle deep inside the body — alive but 99.8% occluded
  // (probe census). March the CPU DE inward along 8 rays for the bounding
  // radius and re-size the sim world (spawn shell, bound, shell offset,
  // swirl speed, and the shader-side wscale terms) to match. Best-effort:
  // no CPU DE (rare shapes) keeps the unit-scale defaults.
  //
  // DEEP ZOOM (the PR #656 v1 tail). The object radius alone is the wrong world
  // once the camera is INSIDE the object's bounding ball: at ×10³ the frustum is
  // a thousandth of the shape, the spawn ball still spanned the whole thing, and
  // essentially no particle landed on screen. The sim world therefore tracks the
  // SMALLER of the bounding radius and the frustum half-height at the orbit
  // target — and because particles live in p_rel (residual) space, whose ORIGIN
  // IS the orbit target (camera.js basis: camPos is eye − target), the existing
  // origin-centred spawn is already centred on what the user is looking at. Only
  // the scale was wrong, so only the scale changes — no shader edit, no new
  // uniform, and the emitted sim WGSL is byte-identical to v0.
  //
  // VIEW_K is the headroom that keeps this a DEEP-ZOOM branch only: the camera
  // term has to be well inside the object before it wins, so every whole-object
  // framing (every preset's own camera) still resolves to exactly the radius
  // v0 computed. The probe's per-preset numbers are the check on that.
  const STREAM_VIEW_K = 1.6;
  let streamRadius = 0, // cached bounding radius (the expensive half)
    streamRadiusFor = null, // …and the formula it was probed for
    streamLastScale = 0; // last pushed wscale (change guard for the cheap half)
  // The expensive half: march the CPU DE inward for the formula's bounding
  // radius. Cached per formula — streamRefocus runs per frame and must not.
  function streamProbeRadius() {
    if (streamRadiusFor === formula) return streamRadius;
    streamRadiusFor = formula;
    streamRadius = 0;
    try {
      const de = getCpuDE();
      if (de) {
        let rMax = 0;
        const k3 = 0.5773502691896258;
        const dirs = [
          [1, 0, 0],
          [-1, 0, 0],
          [0, 1, 0],
          [0, -1, 0],
          [0, 0, 1],
          [0, 0, -1],
          [k3, k3, k3],
          [-k3, k3, -k3],
        ];
        for (const dir of dirs) {
          let t = 0;
          for (let i = 0; i < 256 && t < 63.5; i++) {
            const r = 64 - t;
            const d = de(dir[0] * r, dir[1] * r, dir[2] * r);
            if (!(d < 1e9)) break;
            if (d < Math.max(0.005, 0.002 * r)) {
              if (r > rMax) rMax = r;
              break;
            }
            t += Math.max(d * 0.9, 1e-4);
          }
        }
        if (rMax > 0.05) streamRadius = rMax;
      }
    } catch {
      /* scale probe is best-effort; the unit-scale default holds */
    }
    return streamRadius;
  }
  // The formula's own world radius, camera-free — what an OFFLINE export pins
  // the sim world to (see setOffline): a value derived from the live camera
  // would make the same flight render differently depending on where the viewer
  // happened to be standing when they pressed Export.
  function streamObjScale() {
    const r = streamProbeRadius();
    return r > 0.05 ? Math.max(0.2, Math.min(48, r / 1.3)) : 1;
  }
  // The cheap half — pure arithmetic over the cached radius + the live camera,
  // with a change guard so a settled view doesn't re-push a uniform every frame.
  // Only the world multiplier is ever written: every other knob is unit-scale
  // and the shader applies wscale itself, so an explicitly tuned value (UI,
  // probe) can never be clobbered by the auto probe.
  function streamRefocus() {
    if (!streamOn || !renderer.setStreamlines) return;
    const rObj = streamRadius > 0.05 ? streamRadius : 1.3;
    // Frustum half-height at the orbit target — the residual origin, and so the
    // centre of the spawn ball. Under ortho that half-height IS the zoom.
    const viewR =
      orthoH > 0 ? orthoH : Math.max(1e-12, cam.dist * Math.tan(cam.fov / 2));
    const want = Math.min(rObj, viewR * STREAM_VIEW_K);
    const s = Math.max(1e-4, Math.min(48, want / 1.3));
    // 2% deadband: a glide/spin nudges cam.dist every frame and the flow cannot
    // see a change that small anyway.
    if (streamLastScale && Math.abs(s - streamLastScale) <= streamLastScale * 0.02)
      return;
    streamLastScale = s;
    renderer.setStreamlines({ wscale: s });
  }
  // Kept as the name every caller already uses: probe the radius (formula
  // switch / first enable), then size the world to it and the camera.
  function streamRescale() {
    if (!streamOn || !renderer.setStreamlines) return;
    streamProbeRadius();
    streamLastScale = 0; // a new formula always re-pushes
    streamRefocus();
  }
  function streamTick() {
    streamRaf = 0;
    if (!streamOn || !hasGPU || deviceLost) return;
    // Offline export session (#721): stand down WITHOUT re-arming — an export
    // holds the canvas for minutes and the ticker is structurally unable to do
    // any work for its whole duration, so a 60 Hz no-op rAF is pure waste.
    // setOffline(false)'s streamlines bracket re-arms it. busy/scheduled flip
    // many times a second during interaction, so for those the cheap re-armed
    // skip below stays the right tool.
    if (offline) return;
    if (!busy && !scheduled) {
      try {
        streamRefocus(); // follow a zoom that ended while the pump was idle
        renderer.tickStreamlines?.();
      } catch {
        /* a lab overlay must never break the live pump */
      }
    }
    streamRaf = requestAnimationFrame(streamTick);
  }
  // The PUBLIC streamlines entry (returned as `setStreamlines` below, and the
  // one #910 item 5's recovery calls — R37): flips the overlay, (re-)arms the
  // idle ticker, sizes the sim world to THIS fractal. Remembers the merged
  // payload so a recovered renderer gets the same overlay back.
  function setStreamlinesPublic(o) {
    if (!renderer.setStreamlines) return false; // GL/ASCII/headless tier
    if (!renderer.setStreamlines(o || {})) return false;
    lastStreamOpts = { ...(lastStreamOpts || {}), ...(o || {}) };
    streamOn = !!(o && o.on);
    if (streamOn && !streamRaf) streamRaf = requestAnimationFrame(streamTick);
    if (!streamOn && streamRaf) {
      cancelAnimationFrame(streamRaf);
      streamRaf = 0;
    }
    if (streamOn) streamRescale(); // size the sim world to THIS fractal
    // Toggling reconfigures the swap chain (COPY_SRC) — repaint so the
    // overlay (or its absence) lands immediately.
    scheduleDraw();
    return true;
  }
  // Coarse quality while interacting, settle to full once the user pauses.
  function bumpInteract() {
    quality = "low";
    settleGen++; // #709 — abort any in-flight banded settle/refine losslessly
    clearTimeout(settleTimer);
    settleTimer = setTimeout(() => {
      quality = "full";
      scheduleDraw();
    }, 200);
    scheduleDraw();
  }
  // Auto-detail (§6) — policy lives in renderpolicy.js; this wrapper feeds it
  // the live camera depth + the user's autoDetail/Detail-slider state.
  // Single-object and hybrid only; CSG scenes carry per-object iters (§14).
  function effectiveIters(base) {
    return policyEffectiveIters(base, {
      dist: cam.dist,
      autoDetail,
      detailOverride,
    });
  }
  // Does this formula render a shape leaf? Only leaf objects need the
  // leaves-included march variant (renderer.js boots leaf-free). Mirrors
  // normalizeSceneObject's shapeId sources (explicit shapeId · legacy objType
  // 1-6 · boxBase → box) — conservative: over-detection only holds a frame for
  // an already-warmed variant, it never renders wrong.
  // Predict the leaf-id set a scene uses (lever #3 for leaves), so the pump
  // prewarms the SAME specialized variant the draw selects. Mirrors
  // normalizeSceneObject's shapeId sources (explicit shapeId · legacy objType
  // 1-6 · boxBase → box 1). Prediction only — the renderer latches the EXACT set
  // from writeScene, so a mismatch costs a resync, never a wrong render.
  // (formulaLeafIds/formulaOpSet moved to capturesettle.js — EXPORT_P1 PR-A;
  // the closure `morph` read became an explicit parameter there.)
  // The march-variant descriptor a frame of (formula, current coloring) needs —
  // feature flags + the op-set — must mirror renderer.js's per-frame activeFeat
  // latch so the pump prewarms (and holds for) the SAME variant the draw selects.
  // A mismatch only costs an extra prewarm, never correctness.
  // ── Deep zoom P4 (DEEP_ZOOM_DF64.md) — df64 engagement ──
  // Eligibility is static per formula (stability.js df64Eligible: flat +
  // analytic-IFS + all ops twinned); ENGAGEMENT is a continuous per-frame
  // signal with wide hysteresis (engage when headroom < 4 — the wall
  // indicator's "approaching" threshold; release only past 16) so zoom
  // oscillation can't thrash variants. The smooth (drag) tier stays f32 by
  // decision D8 — the pump falls back to the pinned f32 twin, no compile.
  function df64Args() {
    // DISPLAY resolution, never the backing store: the settle budget drops
    // the render scale under load, and a backing-store heightPx INFLATES
    // headroom exactly when the device is struggling — on the 2026-08-01
    // iPad report the budget's 0.36× scale turned the h=3 detail-limit stop
    // into an effective ~1, and the gate "blew past". This is the same bug
    // the HUD fixed in b288e36; it now holds for every consumer of the law
    // (brake, re-pin guards, df64/pt engagement — which also stops
    // flickering with the budget). Headless canvases have no layout
    // (clientHeight 0) → fall back to the backing height as before.
    const hp = Math.round(
      (canvas.clientHeight
        ? canvas.clientHeight * Math.min(window.devicePixelRatio || 1, DPR_CAP)
        : canvas.height) || 1,
    );
    return {
      target: cam.target,
      dist: cam.dist,
      fovDeg: (cam.fov * 180) / Math.PI,
      heightPx: hp,
    };
  }
  // ── Perturbation tier (PERTURBATION_ZOOM_IMPL.md PR-4) ──────────────────
  // Eligibility requires BOTH the registry twin (wgslPt) and the JS orbit
  // stepper — perturb.test.mjs pins the memberships equal (D7).
  const ptElig = (f) => ptEligible(f, ptSupported);
  // The zoom floor this formula can actually use (review M1: FOUR clamp
  // sites share this — cam.zoom calls, cruise, double-click, wheel).
  const ptMinDist = () =>
    ptMode !== "off" && formula && ptElig(formula) ? PT_MIN_DIST : MIN_DIST;
  // Engagement mirrors df64Update: the SAME f32-law headroom signal, engage
  // h < 8 / release h > 32 — pt supersedes df64 when both eligible (D10;
  // df64Update below stands down while the pt latch holds).
  function ptUpdate(f) {
    if (ptMode === "off" || !f || morph || !ptElig(f)) {
      ptEngaged = false;
      return;
    }
    const h = zoomHeadroom(df64Args());
    if (ptEngaged) {
      if (h > 32) ptEngaged = false;
    } else if (h < 8) {
      ptEngaged = true;
    }
  }
  const ptNow = () => ptEngaged;
  // Exact target bookkeeping (D6). cam.target stays plain f64 for every
  // existing consumer; ptTfx carries the sub-f64 truth. nudgeTarget applies
  // a RESIDUAL-SPACE delta to both (each re-pin's delta is f64-exact at its
  // own scale — it is absolute-target assignment that loses bits, review B1).
  function nudgeTarget(delta) {
    if (ptTfx) {
      ptTfx = fxNudge(ptTfx, delta);
      ptTfxGen++;
    }
    cam.target = [
      cam.target[0] + delta[0],
      cam.target[1] + delta[1],
      cam.target[2] + delta[2],
    ];
    ptMirror = cam.target.slice();
  }
  // Any target mutation that bypassed nudgeTarget (pan, orbit reset, a v1
  // share load…) rebases the exact target at f64 precision — correct above
  // ~×10¹⁶, and the fallback below it (a foreign mutation there has no
  // sub-f64 information to preserve anyway).
  function syncTfx() {
    const t = cam.target;
    if (
      !ptTfx ||
      !ptMirror ||
      t[0] !== ptMirror[0] ||
      t[1] !== ptMirror[1] ||
      t[2] !== ptMirror[2]
    ) {
      ptTfx = targetToFx(t);
      ptMirror = t.slice();
      ptTfxGen++;
    }
  }
  // The reference orbit for the CURRENT (formula, effective iters, exact
  // target) — rebuilt + re-uploaded on any staleness (plan D5), and rebuilt
  // SYNCHRONOUSLY here so offline exports can never ride a stale orbit (the
  // df64 stale-latch lesson, plan D9). ~1-3 ms of BigInt per rebuild, at
  // re-pin/boost rate, never per frame.
  function ptOpsSig(f) {
    return JSON.stringify([
      !!f.addC,
      !!f.julia,
      f.juliaC ?? 0,
      (f.ops ?? []).map((o) => [o.key, o.enabled === false ? 0 : 1, o.values]),
    ]);
  }
  function ensurePtOrbit(f, iters) {
    syncTfx();
    const key = iters + "|" + ptTfxGen + "|" + ptOpsSig(f);
    if (ptOrbitKey === key && ptOrbit) return true;
    ptOrbitBuilds++; // #551 — renderInfo diagnostic: re-pin cadence, not per-frame
    try {
      ptOrbit = buildOrbit(f, ptTfx, iters);
    } catch {
      ptOrbit = null; // unsupported shape → the frame falls back to f32/df64
      return false;
    }
    ptOrbitKey = key;
    renderer.writePerturbOrbit(ptOrbit.packed);
    return true;
  }
  // D8 — the depth-aware probe frame: ONE wrapper, four consumers (cruise/
  // zoomAtCenter ahead-probe, burial dEye, double-click, wheel). Past the
  // CPU f64 probe's validity (~×10¹⁴ — and its absolute-eye inputs hit the
  // B1 round trip well before), the probe evaluates the JS delta kernel in
  // RESIDUAL space; the origin the caller marches from switches with it.
  function probeFrame(b) {
    if (
      ptNow() &&
      cam.dist < 1e-12 &&
      formula &&
      ensurePtOrbit(formula, effectiveIters(formula.iters))
    ) {
      const orbit = ptOrbit;
      return {
        o: b.roRel.slice(),
        de: (x, y, z) => deltaDE(orbit, [x, y, z]),
      };
    }
    return { o: b.eye.slice(), de: getCpuDE() };
  }
  function df64Update(f) {
    if (df64Mode === "off" || !f || morph || ptEngaged || !df64Eligible(f)) {
      df64Engaged = false;
      return;
    }
    const h = zoomHeadroom(df64Args());
    // Engage at h < 8 (field-measured: at h≈4.9 the f32 render shows false
    // quantization plates vs the f64 ground truth — artifacts are visible
    // well above the h=1 wall). The k* margin makes k* ≥ 1 exactly below
    // h=8, so the latch and the law agree at the boundary. Release at 32
    // keeps the hysteresis band wide (4×).
    if (df64Engaged) {
      if (h > 32) df64Engaged = false;
    } else if (h < 8) {
      df64Engaged = true;
    }
  }
  // The engagement latch alone. Per-FRAME tier gating happens at the kStar
  // write (writeFrame): cheap interactive frames render the pinned f32 twin,
  // settled frames get df64. This was `&& moveQuality !== "smooth"` — a
  // GLOBAL pref gate that silently disabled df64 EVERYWHERE, settles
  // included, for exactly the slow machines that set the smooth pref (field
  // report 2026-07-31: M1, deep zoom stuck at f32 mush, diag showed a clean
  // full-tier settle with df64:false and no df64 compile ever attempted).
  const df64Now = () => df64Engaged;

  function frameFeatures(f, over) {
    // Thin wrapper binding the LIVE state (morph, df64 zoom latch, colorBlend
    // crossfade) onto the shared derivation (capturesettle.js — PR-A).
    // `over.morphF` (#609) lets needsCompile/prewarmFor key a morph PAIR
    // before setMorph installs it — Wander warms the from→to variant ahead of
    // the melt. Presence-checked, not truthiness: an explicit null must BEAT
    // the live morph (warming the destination's plain post-commit variant
    // while the previous melt's morph is still installed).
    // `over.coloring` (presence-checked): a thumbnail tile draws with its own
    // LOOK (writeFrame's `col`), which can carry a colour mode / light — the
    // prediction must key off THAT, not the live coloring (see renderThumbTile).
    const c = over && "coloring" in over ? over.coloring : coloring;
    return frameFeaturesFor(f, c, {
      morphF: over && "morphF" in over ? over.morphF : (morph?.f ?? null),
      // `over.df64` / `over.perturb` (presence-checked like morphF): a caller
      // that will draw CHEAP (thumbnails) must key its warm-up off the same
      // features writeFrame will select — and writeFrame drops both latches
      // on a cheap frame (kStarFor / perturbFor above). Keying the warm-up
      // off the LIVE latches instead, while deep-zoomed, asked for one
      // specialized df64/perturb variant PER TILE that the tile never used.
      df64: over && "df64" in over ? over.df64 : df64Now(), // latch updated by the pump BEFORE any consumer
      perturb: over && "perturb" in over ? over.perturb : ptNow(), // perturbation tier latch (PR-4) — same contract
      // #933 review round 2 (blocker) — presence-checked like morphF/df64/
      // perturb above: a thumbnail tile's tileFeat() passes blendModeB/
      // planet/equirect: false/null explicitly to match writeFrame's neutral
      // draw, and until this fix these three fields ignored `over` entirely
      // and always read the LIVE latch — so a tile requested while Tiny
      // Planet, 360° equirect or a coloring crossfade was live predicted (and
      // warmed) the LIVE-feature variant while the neutral draw actually used
      // the plain one, wasting a compile and never warming the variant the
      // draw needed (activeMarch(false) then fell back to a synchronous
      // buildGeneral/buildMarchVariant compile).
      blendModeB:
        over && "blendModeB" in over
          ? over.blendModeB
          : colorBlend
            ? colorBlend.modeB
            : null,
      // IMGTEX (#631): mirror renderer.writeGlobals' latch (texture present
      // AND amount > 0 — amount defaults MUST match frameparams.js) so the
      // pump prewarms the texture variant the draw will select. A mismatch
      // never blocks the tab (#908): the live frame draws an already-warm
      // stand-in — a briefly feature-less picture — until the real variant's
      // async compile lands and `march-deferred-landed` repaints. Keep the
      // mirror exact anyway: the stand-in is a wrong render, just a short one.
      envMap:
        !!renderer.hasImgTex?.("env") &&
        (c.light?.envMapAmount ?? 1) > 0,
      surfTex:
        !!renderer.hasImgTex?.("surface") &&
        (c.light?.surfTexAmount ?? 1) > 0,
      // TINY PLANET — mirror writeGlobals' latch so the pump prewarms (and
      // holds for) the variant the draw will select. Without this the toggle
      // would draw through a stand-in until the variant lands (#908 — before
      // it, a synchronous compile on the frame). Presence-checked (see
      // blendModeB above) so a thumbnail tile can pin this OFF regardless of
      // what Tiny Planet is doing live.
      planet: over && "planet" in over ? over.planet : planetK() > 0,
      // 360° EQUIRECT — same prewarm mirror, same reason, same override.
      equirect: over && "equirect" in over ? over.equirect : equirectOn,
    });
  }
  // Quality tiers (#32, deep zoom §6) — policy in renderpolicy.js; wrapper
  // feeds the interaction state + device class + camera depth.
  function qualityParams(f, rect) {
    // devicePx: the unscaled canvas pixel count — feeds the interactive
    // pixel budget (#212) so a 5K display interacts at laptop cost.
    // `rect` is threaded from pump so qualityParams + sizeCanvas share ONE
    // getBoundingClientRect per frame instead of forcing two reflows.
    const r = rect || canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, DPR_CAP);
    const devicePx = r.width * r.height * dpr * dpr;
    return policyQualityParams(f, {
      quality,
      moveQuality,
      isTouch,
      dprCap: DPR_CAP,
      dist: cam.dist,
      devicePx,
      // #724 — predict at FULL resolution (devicePx), never the live canvas.
      // budgetScale multiplies the prediction by s² ITSELF, and the canvas was
      // already sized to last frame's q.scale by sizeCanvas — so a canvas-px
      // prediction counted the scale twice, making the clamp a period-2
      // oscillator (s_N ≈ C / s_{N-1}): drag frames of a heavy formula
      // alternated coarse/full, and every full frame blew the 100 ms
      // interactive budget 4-6× (the #212 never-freeze guarantee held on only
      // half the frames). A full-res prediction is a per-formula constant
      // during a drag, so the clamp converges in one frame.
      predictedFullMs: predictFullMsAtPx(devicePx), // interactive time budget (#212)
    });
  }
  function sizeCanvas(scale, rect) {
    const r = rect || canvas.getBoundingClientRect();
    // #724 belt-and-braces: snap to the renderpolicy scale ladder so a
    // continuously-drifting clamp term can't mint a new canvas size (and a
    // new size-keyed HDR bundle — renderer.js BUNDLES_MAX) every frame.
    // scale 1 is on the ladder, so full-scale settles are byte-identical.
    const dpr =
      Math.min(window.devicePixelRatio || 1, DPR_CAP) * quantizeScale(scale);
    const w = Math.max(1, Math.floor(r.width * dpr)),
      h = Math.max(1, Math.floor(r.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
  }
  // `col` (optional): render THIS frame with an explicit coloring instead of
  // the live one — the thumbnail path's per-tile look. Passed through, never
  // assigned to the module `coloring`: the old temp-swap-and-restore around
  // renderThumbTile's await was a data race — two concurrent tile renders
  // (un-baked ★ Mine/◷ Today strips; the baked-404 renderLive fallback is
  // fire-and-forget per tile) interleaved so the SECOND tile's "previous"
  // snapshot was the FIRST tile's temp, and its guarded restore then parked a
  // TILE'S look as the session coloring — the owner's "same link, sometimes
  // blue sometimes green" (reproduced 2026-08-31: the Vast link's authored
  // blue colA/colB rendered green, byte-stable for the whole session; the
  // deep link's green palette rendered blue).
  // `neutral` (#933): true forces the LIVE-only view state — orthoH,
  // planetK/equirectS (tiny planet / 360°), morph, colorBlend, debugView, and
  // the touch wall-band cap below — off for this one frame, regardless of what
  // the live view is doing. This is the ONE guard every thumbnail render goes
  // through (renderThumbTile, below): thumbKey fingerprints the FORMULA, not
  // this state, so a tile rendered while Tiny Planet / an equirect export /
  // a Wander morph / a debug view is live must not bake that state into the
  // cached PNG — a later cache hit has no way to know it was poisoned.
  function writeFrame(f, q, res, c, col, neutral) {
    // Touch wall-band work cap (#473, iPad field reports #1-#4): parked in
    // the warning band (h < 8) a passively-cooled tablet dies not on ONE
    // frame but on 30-60 s of sustained 300-500 ms near-wall grinding
    // (steps ~314 × iters ~23 measured at each death) until the OS evicts
    // the GPU process. In the band — where the badge already says detail
    // is ending — cap the ray work: the render is coarser, the device
    // survives. Desktop is untouched. Reads the LIVE camera's wallHeadroom(),
    // so a neutral (thumbnail) render — which may carry its own unrelated
    // camera — skips this: the live view's proximity to a wall has nothing to
    // do with the tile being rendered.
    if (!neutral && isTouch && f && !f.objects && wallHeadroom() < ZOOM_BRAKE_START) {
      q = {
        ...q,
        steps: Math.min(q.steps ?? 512, 180),
        iterCap: Math.min(q.iterCap ?? Infinity, (f.iters ?? 12) + 8),
      };
    }
    // Delegates to the SHARED settle (capturesettle.js — EXPORT_P1 PR-A, true
    // delegation: the flat/scene/hybrid/morph Globals construction has no
    // second copy). The live-only state rides the options bag; the headless
    // capture driver calls settleFrame directly with none of it.
    settleFrame(renderer, f, col || coloring, q, res, c || cam, {
      orthoH: neutral ? 0 : orthoH, // #441 — 0 = perspective (the byte-identical path)
      planetK: neutral ? 0 : planetK(), // TINY PLANET — 0 = off (the byte-identical path)
      equirectS: neutral ? 0 : equirectS(res), // 360° EQUIRECT — 0 = off (same contract)
      morph: neutral ? null : morph,
      colorBlend: neutral ? null : colorBlend,
      debugView: neutral ? 0 : debugView, // #370 debug surface-quality overlay (WebGPU tier only)
      effIters: effectiveIters(f.iters),
      // Deep zoom P4 — the flat-path zoom latch. kStar > 0 is BOTH the shader
      // switchover uniform AND the variant-selection latch (activeFeat.df64).
      // df64Eligible re-checked HERE, not just in the pump's df64Update: the
      // offline export paths (stillBlob/captureFrame under setOffline) call
      // writeFrame without a pump, so a timeline that swaps formulas
      // mid-export rides a STALE df64Engaged latch. With a stale latch an
      // ineligible formula would write kStar > 0 and the df64 op switch
      // (casesDf has only twinned ops) would silently SKIP its untwinned ops
      // for the first k* iterations — a structurally wrong frame, not noise.
      // Tier gate is PER-FRAME: cheap frames (smooth/balanced interactive)
      // write kStar 0 and render the pinned f32 twin — that twin is pinned
      // for exactly this fallback — while full-quality frames (every settle,
      // and interaction under the 'full' pref) carry df64. Gating on the
      // moveQuality PREF instead used to kill df64 on settles too.
      kStarFor: (iters) =>
        df64Now() && !q.cheap && df64Eligible(f)
          ? kStarFor(zoomMag(df64Args()), lambdaHat(f), iters)
          : 0,
      // Perturbation tier (PR-4): eligibility re-checked HERE for the same
      // offline-export reason as kStarFor above, and the reference orbit is
      // (re)built + uploaded synchronously before the frame commits to the
      // pt variant — a frame can never render against a stale orbit (D5/D9).
      // Cheap interactive frames stay on the pinned f32 twin, like df64.
      // #551 — the gate records WHICH clause turned the tier away. "pt is off"
      // has four different causes with four different fixes, and none of them
      // is visible in the pixels; renderInfo.ptWhy names the one that fired.
      perturbFor: (iters) => {
        lastPtWhy = !ptNow()
          ? "latch"
          : q.cheap
            ? "cheap"
            : !ptElig(f)
              ? "ineligible"
              : !ensurePtOrbit(f, iters)
                ? "orbit"
                : "";
        return !lastPtWhy;
      },
      onFlatPayload: (payload) => {
        lastDf64 = payload.kStar > 0;
        lastPt = !!payload.perturb;
        lastFrameState = payload; // #291 standalone export reads this exact payload
      },
    });
  }

  // P2 progressive accumulation (RENDER_QUALITY §5): once a settled FULL frame
  // lands and nothing else wants to draw, keep rendering R2-jittered samples
  // into the renderer's running average — free supersampling that converges in
  // a fraction of a second, then the GPU goes fully idle at the cap. Any
  // invalidation funnels through scheduleDraw/bumpInteract (needsDraw), which
  // re-runs the normal draw below — that frame writes with weight 1, replacing
  // the average outright, so there is no stale-ghost state to clear.
  // Adaptive sample budget (post-P4 perf feedback: "everything got sluggish"):
  // a fixed 64-frame cap meant several seconds of pegged GPU after EVERY pause
  // on heavy scenes — and a new drag stalled behind the in-flight heavy frame.
  // Budget by the measured settled-frame cost instead: cheap scenes get many
  // samples (they converge fast anyway), heavy scenes get few, and very heavy
  // scenes skip refinement entirely (the base frame is already the best
  // interactive tradeoff there).
  let lastFullMs = 16; // measured settled-frame GPU+encode time
  // Diagnostics (#): the ACTUAL render tier + march params of the last drawn
  // frame, so the diag report can reveal whether a spin/drag is hitting the
  // cheap interactive tier or accidentally paying full settled cost (shadows +
  // AO + full resolution + full step count). Surfaced via renderInfo().
  let lastRender = null;
  let framesDrawn = 0; // real tier frames drawn this session (0 ⇒ pump never drew)
  // W7-0 diag notes (docs/planning/WINDOWS_COMPILE_1_7.md §5.9 e) — triage only,
  // nothing reads them to decide: the frames drawn the first time the pump held
  // for a cold variant (0 = the canvas never had a picture when the compile
  // began), whether that hold was a browse or the boot hero, and whether the
  // boot hero also raced the GENERAL variant (shouldRaceGeneralAtBoot).
  let firstHold = null;
  let bootRaceKicked = false;
  let lastSkip = null; // why pump last bailed before drawing (or "drew")
  // W7-0 - the pump's lastSkip transitions between a pick (markPick) and the
  // first frame drawn FOR it, with the time spent in each. OBSERVATION ONLY: it
  // answers "why did v1 show no chip at all" (the `busy` return sits before the
  // announce branch). One window opens at a pick and stays open - later picks
  // before a frame just add a `pick` mark - until the pump reports `drew` from
  // a frame that STARTED at or after the newest pick. A frame already in
  // flight at the pick (the OLD formula's settle, parked on its fence) ends
  // with the pick's formula still undrawn: its `drew` is logged as `drew-old`
  // and does not close the window, so the pick's own compile hold that follows
  // is still inside it. The frame stamp is one integer (pickSeq) read at frame
  // start and compared once at `drew`. Bounded: SKIP_WINDOWS windows of at
  // most SKIP_ENTRIES transitions each. Cost: one compare per skip assignment.
  const SKIP_WINDOWS = 4;
  const SKIP_ENTRIES = 40;
  const skipWindows = [];
  let skipWin = null;
  let pickSeq = 0; // bumps on every pick; a frame captures it at its start
  function skipMark(s) {
    if (!skipWin) return;
    const at = Math.round(performance.now() - skipWin.t0);
    if (skipWin.entries.length >= SKIP_ENTRIES && s !== "drew") {
      skipWin.truncated = true;
      return;
    }
    skipWin.entries.push({ s, at });
  }
  // `framePick` rides only on the "drew" write: the pickSeq the frame captured
  // when it started. A frame that started BEFORE the newest pick drew the old
  // formula - log it, keep the window open.
  function setSkip(v, framePick) {
    const changed = v !== lastSkip;
    lastSkip = v;
    if (!skipWin) return;
    if (v === "drew") {
      if (framePick < pickSeq) return skipMark("drew-old");
      // A frame for the pick ALWAYS closes the window - even when lastSkip was
      // already "drew" (auto-rotate, glide, timeline playback keep it there),
      // where the dedupe below would otherwise drop it and leave the window
      // open forever.
      skipMark(v);
      skipWin.closedAt = skipWin.entries[skipWin.entries.length - 1].at;
      skipWin = null;
      return;
    }
    if (changed) skipMark(v);
  }
  // A USER pick opens (or extends) a window. The app calls markPick() on a real
  // formula load (views.pushFormula { pick: true }: gallery, ◷ Today, ★ Mine,
  // Breed, share links, Surprise, Remix, import, LLM paste) - NOT on edits,
  // undo, timeline/scrub/wander/slideshow pushes - so the 4-window ring keeps
  // the pick that matters. The first formula the engine ever sees (the boot
  // hero) opens one on its own.
  function skipPick() {
    pickSeq++;
    if (skipWin) return skipMark("pick");
    skipWin = {
      wall: Date.now(),
      t0: performance.now(),
      framesAtPick: framesDrawn,
      entries: [{ s: "pick", at: 0 }],
    };
    // What the pump was doing AT the pick, labelled `was:` so it cannot be
    // read as a transition that happened after it. A pick made mid-frame (the
    // render token held - the OLD formula's settle parked on its fence, an
    // accum tick, an export) says `was:busy(<owner>)`: that is the H3 shape,
    // and the pump's own `busy` return never reaches setSkip while the token
    // holder is awaiting. Otherwise the pump's last bail reason - `was:drew`
    // during a spin, `was:idle-no-draw` at rest.
    const was = renderLock ? `busy(${renderLock.owner})` : lastSkip;
    if (was) skipWin.entries.push({ s: `was:${was}`, at: 0 });
    skipWindows.push(skipWin);
    if (skipWindows.length > SKIP_WINDOWS) skipWindows.shift();
  }
  function accumCap() {
    if (lastFullMs < 20) return 32;
    if (lastFullMs < 45) return 12;
    if (lastFullMs < 100) return 6;
    return 0;
  }
  // LIVE-only heavy-band refinement (owner repro 3, "Vast Cube" — the v1.4
  // "not sharpening" follow-up). accumCap()'s hard OFF at ≥100 ms was tuned
  // when >100 ms meant a monster scene; a hinge scene at modest zoom measures
  // 100–250 ms settled on an M-series and its authored look then NEVER
  // converges even on an idle machine — permanent silhouette jaggies, the
  // exact "not sharpening" feel. The band refines those scenes anyway, but
  // under three guards that keep the "everything got sluggish" feedback (the
  // reason the budget exists) satisfied:
  //   • few samples (4 — AA converges visibly, then the GPU goes idle),
  //   • TIME-paced at ≤⅓ duty (accumGapUntil below: a 2×lastFullMs idle gap
  //     after each tick, so the compositor and a new drag always have slots —
  //     the rAF-parity pacing alone gave a ~95% duty at these frame costs),
  //   • lens-CENTERED ticks (pure AA, no DOF jitter — the same sample kind
  //     the heavy-export path bakes, so a saved still still matches the live
  //     look in kind; a 4-sample DOF would just be grain).
  //   • BANDED ticks (owner repro 4): when the settle itself needed banding
  //     (settleBands() > 1), each refine sample marches in the SAME scissored
  //     ~60 ms bands with a rAF between and resolves via
  //     drawAccum({skipMarch:true}) — pixel-identical per sample (the
  //     accumulateStill/export path has always run exactly this shape), and
  //     the compositor never sees a submit longer than one band.
  // Ceiling: the first cut of this band stopped at 400 ms because a tick was
  // ONE unbanded submit (a compositor stall at that cost). That left a hole
  // the fourth field report landed in: an iPad-class settle of the owner's
  // own scene measures ~530 ms (M4 at DSF2 measures the same) → refinement
  // permanently OFF → the live view stays a SINGLE full-res sample — the
  // "fuzzy + speckled, greenish at palette transitions" look (1-sample
  // aliasing), which the 24-sample PNG export then clears on the same device
  // (stillBlob accumulates on the live canvas — the owner's "when I was
  // exporting, it cleared up"). With banded ticks the stall objection is
  // gone, so the ceiling now sits just above SETTLE_MS_BUDGET: any settle
  // the resolution policy allows to exist is also allowed to converge.
  // On coarse-pointer devices the #476 governor still shrinks sustained
  // over-budget settles by scale; they refine at the capped scale first and
  // the idle-release (queueIdleUpgrade) then re-settles + re-converges at
  // full scale once the screen is truly idle.
  // Exports/stills deliberately keep reading accumCap() (bakeDOF, sample
  // counts) — their policy and latency are pinned and unchanged.
  // 1600: SETTLE_MS_BUDGET (1200) + prediction-error headroom — the owner's
  // iPad full-scale settles MEASURE 1.36-1.5 s (2026-08-31 field diag, both
  // sessions) on frames the budget PREDICTED under 1200; the ceiling must
  // admit what the budget lets through, or the idle-released full-scale
  // frame sits one sample forever (aliased) while its governed half refined.
  const ACCUM_HEAVY_MS = 1600;
  function liveAccumCap() {
    const c = accumCap();
    if (c > 0) return c;
    return lastFullMs < ACCUM_HEAVY_MS ? 4 : 0;
  }
  // Banded settle (#212): a settled frame that would take seconds of GPU in
  // ONE dispatch starves Chrome's compositor — the whole browser freezes.
  // Predict this frame's cost from the last measured settled frame (scaled by
  // pixel-count change) and split the march into ceil(predicted/100 ms) bands,
  // one submit per band with a rAF between (the pump loop below). A formula
  // whose cost was never measured is assumed HEAVY: banding a cheap scene
  // costs a few frames of settle latency; not banding a heavy one freezes
  // every tab in the browser.
  // Target GPU-ms per band. Each band is a fenced submit with a rAF between, so
  // this bounds how long a single settle chunk can starve the compositor (the
  // cursor). Kept small so even a multi-second settle stays interactive.
  const SETTLE_BAND_MS = 60;
  // Ceiling on band count. This was 16 — which CAPPED a heavy settle: a 5.3 s
  // frame wants ceil(5300/60) ≈ 88 bands but got 16, i.e. ~330 ms/band, and
  // because the center screen-strips carry most of the fractal the worst band
  // hit ~900 ms (measured: 6 stalls, worst 917 ms, on a "Julia Whirl Cage"
  // full settle). Raised so a multi-second frame can actually reach the 60 ms
  // target. Row-banding is non-uniform (dense center strips cost more than
  // empty ones), so the worst band is still a few× the average — a truly
  // several-second settle wants a resolution cap too, not just finer bands.
  const SETTLE_BANDS_MAX = 64;
  // Unmeasured = assume HEAVY (loose-DE presets measure ~1.4 s settled on a
  // laptop canvas): over-banding a cheap scene wastes a few frames of settle
  // latency, under-banding a heavy one freezes the browser. Capability probe
  // Phase 2a (DEFERRED_FORMULA_SWAP.md) seeds this lower ONLY on a confidently
  // fast machine — bootPredictMs() is a pure lookup, still conservative for
  // medium/slow/software/unclassified.
  const UNMEASURED_MS = bootPredictMs(capability?.tier);
  // Heavy-settle resolution cap (#): a full-detail settled frame for a very heavy
  // formula costs SECONDS at full Retina resolution (measured: 5.8 s on a 6.6 Mpx
  // canvas for "Julia Whirl Cage") — banding stops the ONE freeze but can't make
  // 5.8 s of GPU fast. When a formula's MEASURED full-res settle blows this
  // budget, render its settle at reduced resolution (floored so it never drops
  // below 1× effective on a 2× Retina display → stays crisp) instead of the full
  // 2×. Light formulas never measure over budget, so they keep full resolution.
  const SETTLE_MS_BUDGET = 1200;
  const SETTLE_SCALE_FLOOR = 0.5; // 0.5 × 2× DPR = 1× effective — Retina-crisp
  let lastFullPx = 0; // device px lastFullMs was measured at
  let lastFullWork = 0; // steps×iters lastFullMs was measured at (march work)
  let measuredFor = null; // the formula object that measurement belongs to
  // Which precision tier the measurement was taken on. A cross-tier
  // prediction (an f32-measured baseline predicting a pt frame) undercounts
  // by the pt kernel's cost factor — ~1.2-1.8× measured on M-series Metal,
  // unknown-worse on mobile TBDR — which under-bands the FIRST pt settle
  // into exactly the watchdog a weak GPU kills on (the 2026-08-01 iPad
  // field report; same shape as the df64-era "bands undercounted" bug).
  let measuredTier = "f32";
  const PT_COST_GUESS = 2.5; // conservative until a pt-tier sample lands
  // March work the CURRENT settled frame would pay. Cost is ~px·steps·iters,
  // and a per-PIXEL model alone chronically under-predicts during a deep-zoom
  // descent: depth raises steps (200→512) and auto-detail raises iters
  // (19→55+), so a measurement taken shallow lags reality by up to ~7× and
  // the settle cap never catches up (field report: 2 s settles at ×10¹³ with
  // the cap sitting at scale 0.93). Scenes keep iters factor 1 — they aren't
  // recentered, so their per-iteration cost is constant and cancels in the
  // measurement/prediction ratio.
  function marchWorkNow() {
    const qF = policyQualityParams(formula, {
      quality: "full",
      dprCap: DPR_CAP,
      dist: cam.dist,
    });
    const it =
      formula && !formula.objects
        ? Math.min(qF.iterCap ?? Infinity, effectiveIters(formula.iters))
        : 1;
    return qF.steps * Math.max(1, it);
  }
  // Predicted settled-frame cost at an EXPLICIT pixel count and the current
  // march depth — the one model both never-freeze mechanisms key off. The px
  // argument is the point (#724): the interactive time budget must be fed the
  // FULL-RESOLUTION cost (qualityParams passes the rect-derived devicePx),
  // because renderpolicy's budgetScale applies the candidate scale² itself —
  // feeding it the cost at the already-scaled canvas counted the scale twice
  // and turned the clamp into a period-2 oscillator (see qualityParams).
  // Unmeasured formulas return the flat conservative boot guess at ANY px —
  // scaling a guess by a canvas ratio would re-import the same feedback.
  function predictFullMsAtPx(px) {
    if (!(measuredFor === formula && lastFullPx > 0)) return UNMEASURED_MS;
    // Cross-tier guard: predicting a pt frame from a non-pt measurement
    // multiplies in the conservative kernel-cost factor (see measuredTier).
    const tierK = ptNow() && measuredTier !== "pt" ? PT_COST_GUESS : 1;
    return (
      ((lastFullMs * Math.max(1, px)) / lastFullPx) *
      (marchWorkNow() / Math.max(1, lastFullWork)) *
      tierK
    );
  }
  // …and at the CURRENT canvas size — settle banding, fence timeouts and the
  // backpressure gate reason about the frame that is about to be submitted at
  // the size the canvas already has, so they keep the canvas-px basis.
  function predictFullMs() {
    return predictFullMsAtPx(canvas.width * canvas.height);
  }
  // The still path had no AbortSignal at all before the tiled export (§1.12).
  // DOMException('','AbortError') is the platform's own cancel shape, so the app
  // can tell a user cancel from a real failure with the standard `e.name` check
  // rather than a bespoke sentinel.
  function throwIfAborted(signal) {
    if (!signal || !signal.aborted) return;
    throw signal.reason || new DOMException("Export cancelled", "AbortError");
  }
  // Predicted settled-frame cost at an ARBITRARY pixel count rather than the
  // canvas's — the tiled export needs the cost of one TILE before it has
  // resized anything, so the estimate can be shown while the popover is still
  // open (TILED_EXPORT §7 Q4, decided yes). predictFullMs is linear in px by
  // construction, so this is the same prediction re-based, not a second model.
  function predictMsForPx(px) {
    const cur = Math.max(1, canvas.width * canvas.height);
    return predictFullMs() * (Math.max(1, px) / cur);
  }
  // True when predictFullMs is backed by a real measurement of THIS formula.
  // The estimate is worth much less without one (it falls back to a flat boot
  // guess), and the UI says so rather than quoting a fabricated number.
  function haveMeasurement() {
    return measuredFor === formula && lastFullPx > 0;
  }
  function settleBands() {
    if (!renderer.drawMarchBand) return 1; // GL tier: single dispatch as before
    // First pt settle (no pt-tier sample yet): slice as finely as possible
    // regardless of prediction — a wrong guess costs fence overhead; an
    // under-banded first frame costs the GPU process on a weak device.
    if (ptNow() && measuredTier !== "pt") return SETTLE_BANDS_MAX;
    return Math.max(
      1,
      Math.min(SETTLE_BANDS_MAX, Math.ceil(predictFullMs() / SETTLE_BAND_MS)),
    );
  }
  let accumN = -1; // -1 = not accumulating; ≥1 = samples in the average
  let accumStartT = 0; // refinement begins 250 ms after the settled frame
  let accumTick = 0; // refinement draws every OTHER rAF (compositor headroom)
  let accumGapUntil = 0; // heavy-band time pacing (see liveAccumCap) — 0 for light scenes
  // Accumulation-lifecycle diagnostics (the "not sharpening" field class):
  // seeds = settled base frames that armed refinement; draws = refine ticks
  // actually submitted. A healthy idle window seeds ONCE and draws cap−1
  // ticks; seeds growing while idle = a re-settle loop resetting the average
  // (the sharpen probe asserts on these — renderInfo below).
  let accumSeeds = 0;
  let accumDraws = 0;
  // Interactive frames don't fence (see pump) — they pipeline on the GPU. Cap
  // the submits in flight at 2 so a heavy scene can't queue unbounded work
  // (latency + memory) when the GPU runs slower than rAF submits arrive.
  let inFlight = 0;
  // ── Fence watchdog recovery (#460 / #473) ────────────────────────────────
  // A GPU dispatch killed by the platform watchdog fires NO device.lost and NO
  // error — queue.onSubmittedWorkDone() simply never settles (measured 2026-07-30
  // on Chrome/Metal M1 with a multi-second frame; the mobile manifestation #473
  // escalates to device-lost at the f32 wall). The fence then wedges the pump
  // FOREVER: an unresolved SETTLE await holds `busy` (its token release never
  // runs → skip:"busy"), and an unresolved interactive fence never decrements
  // inFlight → the backpressure gate latches skip:"fenced-inflight" on every
  // subsequent frame. Either way the canvas freezes until reload. So race every
  // fence against a generous timeout: on a hang the caller's cleanup still runs
  // and the render policy degrades a tier, so the retry is cheaper instead of
  // re-wedging on the same too-expensive frame.
  let fenceTimeouts = 0; // diagnostics: how many fences the watchdog killed
  // Session multiplier on the SETTLE resolution (≤1). Halved on each fence
  // timeout — the one big cost lever we own without touching the formula (device
  // px, hence GPU cost, scale as scale²) — and it also relaxes SETTLE_SCALE_FLOOR
  // so the settle can go coarser than the normal Retina floor. Persists for the
  // session: the watchdog keeps killing the same frame until it is cheap enough
  // to finish.
  let settleScaleCap = 1;
  // #709 — let the cap RECOVER: "persists for the session" turned one early
  // watchdog kill (a transient stall, an export-band fence) into a permanent
  // half-resolution session. After N consecutive CLEAN settles (honest fence
  // completions with no timeout between), double the cap back toward 1 — a
  // genuinely too-heavy frame re-trips the watchdog and re-halves, so the
  // steady state for a truly fatal frame is still "capped", just probed
  // rarely instead of never.
  let settleCleanRuns = 0;
  const SETTLE_CAP_RECOVER_N = 8;
  function noteCleanSettle() {
    if (settleScaleCap >= 1) return;
    if (++settleCleanRuns >= SETTLE_CAP_RECOVER_N) {
      settleCleanRuns = 0;
      settleScaleCap = Math.min(1, settleScaleCap * 2);
      noteDiag("settle-cap-recover", {
        settleScaleCap: Math.round(settleScaleCap * 100) / 100,
      });
      scheduleDraw(); // one re-settle at the recovered cap
    }
  }
  // ── Per-frame GPU cost governor (#476) ────────────────────────────────────
  // Reactive companion to the fence-timeout recovery above: THAT fires only
  // after a 10 s+ watchdog kill; THIS watches the MEASURED settled-frame time
  // and shrinks the render scale within 2-3 frames once frames SUSTAIN past a
  // budget — so a heavy formula never REACHES the multi-second frame that kills a
  // passively-cooled mobile GPU. The 2026-08-01 iPad death: a full-tier settle
  // held scale 1 at ~950 ms/frame (steps 244 · iters 18 at dist 0.18) for ~7 min
  // — UNDER SETTLE_MS_BUDGET's desktop 1200 ms cap, so settleScaleCap stayed 1
  // and fenceTimeouts stayed 0. governorScale is the shape-preserving lever
  // (device px, hence GPU cost, scale as scale²); the settle-cap math takes the
  // min of it and settleScaleCap. Gated to coarse/mobile devices (a desktop GPU
  // doesn't die from a slow frame — no reason to nerf its heavy settles) unless a
  // test budget forces it on. Pure state machine lives in renderpolicy.js.
  const governorActive = govBudgetOverride != null || coarseMobile;
  const GOV_BUDGET = govBudgetOverride ?? GOV_BUDGET_MS;
  let governor = governorInit();
  let governorScale = 1; // mirror of governor.scale for the pump + renderInfo
  // Fold one HONEST settled-frame measurement into the governor. Interactive
  // frames are unfenced (their dt under-measures GPU) so they are NOT fed —
  // only fenced settled/banded frames, whose dt is real GPU time. On a downshift
  // record it (diag ring + onGpuTrouble → the app's "reduced detail" toast) and
  // reschedule so the now-cheaper frame paints promptly.
  function observeSettleMs(ms) {
    if (!governorActive || !(ms > 0)) return;
    const prev = governorScale;
    governor = governorStep(governor, ms, { budgetMs: GOV_BUDGET });
    governorScale = governor.scale;
    if (governorScale < prev - 1e-6) {
      noteDiag("governor", {
        frameMs: Math.round(ms),
        budgetMs: Math.round(GOV_BUDGET),
        scale: Math.round(governorScale * 100) / 100,
      });
      scheduleDraw();
    }
  }
  // ── Governor idle-release (#476 follow-up; owner field diag 2026-08-31) ──
  // The governor's jurisdiction is INTERACTION: it exists so sustained motion
  // never grinds a passively-cooled GPU at fatal cost. But it capped the IDLE
  // settle too, and — because only settles feed it — the cap never lifted
  // while the user sat still: the owner's iPad converged its accumulation at
  // scale 0.47 into a 2× box, a ~4× linear upscale of converged mush
  // ("render: … scale=0.47 gov=0.4707(active) accum=4/4"). Worse, the one
  // full-scale settle that DID run (1360 ms, banded, harmless) was fed to the
  // governor, which read the quality frame as a perf violation and cut the
  // scale — the loop that makes sharp impossible.
  // Split the jurisdictions: once the governed view has settled AND its
  // refinement has converged (a truly idle screen), ONE ungoverned settle
  // re-renders at the scale the ungoverned policy would pick (full, unless
  // settleScaleCap/SETTLE_MS_BUDGET cap it) — ALWAYS banded (~60 ms submits,
  // rAF between: the compositor stays alive; queueIdleUpgrade requires
  // drawMarchBand, so a tier whose fence is a synchronous gl.finish never
  // takes this path) — and accumulation then converges at the scale the user
  // actually sees. That settle is EXEMPT from observeSettleMs (quality time,
  // not a perf signal; feeding it recreates the loop above). Any interaction
  // renders governed exactly as before — the armed flag is consumed by
  // whatever frame draws next and re-arms only after the next convergence.
  let upgradeArmed = false; // next settled draw may exceed governorScale
  let upgradeTimer = 0;
  // Short: the queue points (below) only fire when the pump is ALREADY
  // quiescent — the settle itself proved a real pause (settleTimer 200 ms +
  // render), so a long extra grace here just reads as "it stops, then
  // sharpens" (owner polish round). The guard this delay buys is rhythmic
  // orbit-pause-orbit input, and a too-eager upgrade there costs at most one
  // ~60 ms band before the abandon check fires.
  const IDLE_UPGRADE_DELAY_MS = 120;
  function ungovernedScaleTarget() {
    // The scale the settle-cap block would pick with governorScale = 1:
    // min(1, settleScaleCap, budgetScale) — same fullResMs estimate as the
    // coarse-first upgrade block (perPx is scale-invariant).
    let budgetScale = 1;
    if (lastRender && lastRender.scale > 0 && lastFullMs > 0) {
      const fullResMs = lastFullMs / (lastRender.scale * lastRender.scale);
      if (fullResMs > SETTLE_MS_BUDGET)
        budgetScale = Math.sqrt(SETTLE_MS_BUDGET / fullResMs);
    }
    return Math.min(1, settleScaleCap, budgetScale);
  }
  // TRUE when the settled frame on screen is governed BELOW the ungoverned
  // target and the upgrade path CAN run — i.e. an idle re-settle at higher
  // scale will follow. The settle bookkeeping consults this too: refining AT
  // THE CAPPED SCALE first would be discarded work (the upgrade re-seeds the
  // average from scratch at the scale the user actually sees), and the owner
  // read that extra stage as "converges, then stops, then sharpens in one
  // step". Skipping it streamlines to settle → upgrade → refine ONCE, at
  // full scale. Tiers that can't upgrade (no drawMarchBand — the WebGL2
  // fallback has no accumulation at all anyway) keep today's behavior.
  function idleUpgradePossible() {
    if (!governorActive || governorScale >= 1) return false;
    if (!renderer?.drawMarchBand) return false; // banded settles only (see above)
    if (offline || deviceLost || !hasGPU) return false;
    const s =
      lastRender && lastRender.tier === "full" && !lastRender.cheap
        ? lastRender.scale
        : 0;
    return s > 0 && s < ungovernedScaleTarget() - 0.01;
  }
  function queueIdleUpgrade() {
    if (upgradeArmed || upgradeTimer) return;
    if (!idleUpgradePossible()) return; // nothing to upgrade (or already there)
    upgradeTimer = setTimeout(() => {
      upgradeTimer = 0;
      // Still truly idle? Any motion/invalidation waives this round — the
      // next convergence re-queues.
      if (
        busy ||
        needsDraw ||
        offline ||
        autoRotate ||
        glide ||
        cruise ||
        zoomChase
      )
        return;
      upgradeArmed = true;
      quality = "full";
      scheduleDraw();
    }, IDLE_UPGRADE_DELAY_MS);
  }
  // Mirror renderer.js note(): append to the SAME diag ring the on-page report
  // reads, and fire onGpuTrouble so the app surfaces it live. Best-effort — the
  // WebGL2/ASCII tiers have no GPU diag object (and their fence is a synchronous
  // gl.finish() that can't hang anyway).
  function noteDiag(kind, detail) {
    try {
      const d = renderer?.getDiag?.();
      const rec = { kind, detail, at: Math.round(performance.now()) };
      if (d && Array.isArray(d.events)) d.events.push(rec);
      // No ring yet and boot's attach still in flight: keep the record for
      // the first WebGPU ring attachWebGPU() creates, so a
      // `device-lost-fallback` noted that early is not lost to triage (#910
      // item 5). Bounded, and never after boot settled (a session on the
      // GL/ASCII rung has no ring to flush onto — the boot tail clears it).
      else if (!booted) {
        earlyDiag.push(rec);
        if (earlyDiag.length > EARLY_DIAG_CAP) earlyDiag.shift();
      }
    } catch {
      /* diag is best-effort */
    }
    try {
      opts.onGpuTrouble?.(kind, detail);
    } catch {
      /* reporting must never break the frame */
    }
  }
  // Generous by design: 4× the predicted settled cost, floored at 10 s. A
  // merely-slow-but-healthy frame must never trip it (a false timeout would
  // needlessly degrade quality and, worse, corrupt the measurement — dt would be
  // the timeout, not GPU time), which is exactly why every release below is
  // token-guarded: a late REAL completion after a timeout must not double-act.
  function fenceTimeoutMs() {
    return Math.max(10000, 4 * predictFullMs());
  }
  function onFenceTimeout(where) {
    fenceTimeouts++;
    settleCleanRuns = 0; // #709 — recovery restarts from the kill
    // Halve the settle resolution (floored well below the Retina floor so a
    // genuinely too-heavy frame keeps getting cheaper each kill).
    settleScaleCap = Math.max(SETTLE_SCALE_FLOOR / 4, settleScaleCap * 0.5);
    noteDiag("fence-timeout", {
      where,
      timeoutMs: Math.round(fenceTimeoutMs()),
      settleScaleCap: Math.round(settleScaleCap * 100) / 100,
      n: fenceTimeouts,
    });
    scheduleDraw(); // RESUME: re-arm the pump so the now-cheaper frame retries
  }
  // Await a settle fence but never hang on it. Resolves true when the GPU
  // signals done (the common case — a REJECTED fence still counts as "done",
  // not a hang) and false when the timeout wins, after recording the timeout and
  // degrading policy. The lost fence promise is left pending (harmless: at most
  // one dangling microtask per kill, a rare event).
  async function fencedSettle(where) {
    let timer = 0;
    const fT0 = performance.now();
    const fId = compileGap.fenceStart(); // W7-0 - observation only (compilegap.js)
    let rejected = false;
    const timeout = new Promise((res) => {
      timer = setTimeout(() => res(false), fenceTimeoutMs());
    });
    const fence = renderer.device.queue.onSubmittedWorkDone().then(
      () => true,
      () => ((rejected = true), true),
    );
    const ok = await Promise.race([fence, timeout]);
    clearTimeout(timer);
    compileGap.fenceEnd(
      fId,
      performance.now() - fT0,
      !ok ? "timeout" : rejected ? "rejected" : "done",
    );
    if (!ok) onFenceTimeout(where);
    return ok;
  }
  // Sample streams (subpixel R2 + P4 golden-ratio lens disk) are imported from
  // renderer.js — ONE source, no hand-mirrored copies to drift.

  // ── W7-1a — the compile-hold announce (WINDOWS_COMPILE_1_7.md §4.1) ────────
  // One place builds the announce so the pump's own hold and the parked one
  // below tag it the same way (see onCompileHold's meta note above).
  function announceHold(ff, parked) {
    compileHolding = true;
    onCompileHold(
      true,
      ff.scene
        ? "shape"
        : ff.hybrid
          ? "hybrid"
          : ff.morph
            ? "morph"
            : "formula",
      { boot: !browseMode, busy: parked },
    );
  }
  // Announce while busy (H3): a pick or a toggle that lands while the render
  // token is held — a settle parked on its fence, a refine tick, a Save, a
  // thumbnail batch — used to get no label until the holder released, because
  // the announce lives in the pump and the pump cannot run. The prediction is
  // the existing needsCompile(); it runs against the latches as the last free
  // pump left them (ptUpdate / df64Update stay the pump's). It is a
  // PREDICTION: the free pump's own check is still the authority — it kicks
  // the compile without a second announce frame, or finds the variant warm
  // and releases the hold (onCompileHold(false)) on its first tick.
  // Memoised per formula / coloring version (S17, see featVersion): the other
  // frameFeatures inputs (morph, crossfade, planet / equirect, the image
  // slots) are not in the key, so a change to one of those alone, made while
  // parked on a state already seen warm, is announced by the free pump as
  // before.
  // Observation: the pick window logs `announce-busy`, and that entry's `at`
  // is the ONLY record of when the label appeared. The W7-0 hold fields are
  // not written here: `skipWin.holdAt` / `holdFrames` and `firstHold` stay
  // the free pump's (its own marchReadyFor check, below), so for a pick
  // announced while parked `holdAt` is when the pump confirmed the hold and
  // kicked the compile — after the wait, not at the label.
  function announceWhileBusy() {
    if (compileHolding || !needsDraw || !formula) return;
    if (warmAtVersion === featVersion) return;
    if (!needsCompile(formula)) {
      warmAtVersion = featVersion;
      return;
    }
    announceHold(frameFeatures(formula), true);
    skipMark("announce-busy");
  }
  // The rAF scheduleDraw arms while the token is held. Deferred, never called
  // from inside a setter: a pick is several pushes (formula, coloring, camera)
  // and the verdict must read the state they leave behind — and the app is
  // never re-entered from its own setFormula call.
  function busyPeek() {
    busyPeekArmed = false;
    if (busy && !deviceLost && !offline) announceWhileBusy();
  }

  async function pump() {
    scheduled = false;
    // #476 Part C: the WebGPU device is gone — STOP submitting. Every draw below
    // creates/binds resources on the dead device and throws "device mismatch"
    // (2026-08-01 iPad: device-lost, then a 5 ms-later error storm as the loop
    // kept pumping). Recovery/reinit is deferred; #477 covers the different
    // watchdog-fence hang (which fires no device-lost at all).
    if (deviceLost) {
      setSkip("device-lost");
      return;
    }
    // Video export: while an offline render owns the canvas, the live pump must
    // not draw — otherwise a queued rAF pump fires during captureFrame's await,
    // resizes + redraws the canvas (spin-advanced, live size) between the frame's
    // draw and its readback, so that frame captures the live view → export flicker.
    if (offline) {
      setSkip("offline");
      return;
    }
    if (autoRotate) {
      cam.spinAround(spinAxis(), spinSpeed);
      // Auto-rotate is continuous MOTION, so it must render in the interactive
      // tier — exactly like a manual drag (bumpInteract) or its inertia (glide
      // below). Without this the spin inherited the last SETTLED quality ("full")
      // and paid full resolution + full march steps + shadow/AO marches on every
      // frame, forever — a heavy formula spun at a few fps even on a strong GPU,
      // and the user's moveQuality pref (smooth/balanced) was silently ignored.
      // moveQuality:"full" still opts back into a full-quality showcase spin.
      quality = "low";
      needsDraw = true;
    }
    // Orbit inertia (§3.3) — the glide advances HERE, inside pump, exactly like
    // autoRotate above: an external rAF loop calling bumpInteract() would
    // double-schedule this async pump between its await and its self-reschedule
    // (double render rate). Glide frames render in the interactive tier
    // (quality low) and hand back a settled full frame when the decay ends.
    if (glide) {
      const now = performance.now();
      const g = glide.step(Math.min(100, now - glideT)); // clamp hidden-tab gaps
      glideT = now;
      cam.orbit(g.dYawDeg, g.dPitchDeg);
      if (g.active) {
        quality = "low";
      } else {
        glide = null;
        quality = "full"; // decay done → this frame IS the settled frame
      }
      needsDraw = true;
    }
    // DE-scaled cruise (§4) — also advanced in pump. Probe the surface ahead
    // every 3rd frame (CPU-DE marches aren't free at 120 Hz); between probes
    // the cached outcome keeps flying. A hit re-pins the pivot on the surface
    // ahead and approaches asymptotically; open space drifts eye+target
    // together at k·dist; no CPU DE at all (CSG scenes, unbuildable formulas)
    // degrades to a plain dolly, exactly like zoomAtCenter's probe miss.
    if (cruise && formula) {
      const now = performance.now();
      const dt = Math.min(100, now - cruise.t);
      cruise.t = now;
      if (cruise.dir > 0 && cruise.tick++ % 3 === 0) {
        const b = cam.basis();
        const h = surfaceAhead(b);
        cruise.hasHit = h != null && h > 0;
        if (cruise.hasHit) {
          // exact re-pin (D6/D11): the delta is residual-space, f64-exact
          nudgeTarget([
            b.roRel[0] + b.fwd[0] * h,
            b.roRel[1] + b.fwd[1] * h,
            b.roRel[2] + b.fwd[2] * h,
          ]);
          cam.dist = h; // eye stays put (|eye − target| = h) — seamless repin
        }
      }
      const s = cruiseAdvance(
        {
          dir: cruise.dir,
          hasHit: cruise.hasHit || getCpuDE() == null,
          dist: cam.dist,
        },
        dt,
      );
      if (s.distFactor !== 1) {
        const nd = Math.max(
          ptMinDist(),
          Math.min(200, cam.dist * s.distFactor),
        );
        // Cruise-in respects the detail-limit gate too (the one zoom path
        // the 2ad0646 brake left unbraked — recorded then as a residual
        // gap): never fly below the wall the badge declares.
        if (!(s.distFactor < 1) || wallHeadroomAt(nd) > brakeStop())
          cam.dist = nd;
      }
      if (s.drift) {
        const b = cam.basis();
        nudgeTarget([
          b.fwd[0] * s.drift,
          b.fwd[1] * s.drift,
          b.fwd[2] * s.drift,
        ]);
      }
      quality = "low";
      needsDraw = true;
    }
    // #464 — eased zoom-in chase. cam.dist and its coupled pivot glide toward
    // the goal a big re-pin set, so a large surface correction no longer snaps
    // the readout. Advanced HERE, like glide/cruise, so the ease rides the same
    // frame budget and never double-schedules. Continuous-motion inputs own the
    // camera outright — drop the chase rather than fight them.
    if (zoomChase && (glide || cruise || autoRotate || !formula)) {
      zoomChase = null;
    } else if (zoomChase) {
      const now = performance.now();
      const dt = Math.min(100, now - zoomChase.t);
      zoomChase.t = now;
      const f = 1 - Math.exp(-dt / ZOOM_EASE_TAU);
      const td = zoomChase.tDelta;
      nudgeTarget([td[0] * f, td[1] * f, td[2] * f]);
      zoomChase.tDelta = [td[0] * (1 - f), td[1] * (1 - f), td[2] * (1 - f)];
      cam.dist += (zoomChase.distGoal - cam.dist) * f;
      const near =
        Math.abs(zoomChase.distGoal - cam.dist) <= zoomChase.distGoal * 0.01 &&
        Math.hypot(...zoomChase.tDelta) <=
          Math.max(cam.dist, ptMinDist()) * 0.01;
      if (near) {
        finishZoomChase(); // land it exactly
        quality = "full"; // this frame IS the settled frame (like glide's tail)
      } else {
        quality = "low";
      }
      needsDraw = true;
    }
    if (busy || !formula) {
      // W7-1a — a pump that does reach here parked (it was scheduled before
      // another owner took the token) announces before it bails.
      if (busy) announceWhileBusy();
      setSkip(busy ? "busy" : "no-formula");
      return;
    }
    // Field streamlines: the sim world follows the camera at depth, and while a
    // drag/glide/cruise owns the frames the idle ticker (which normally does
    // this) has stood down — so re-size here too. Guarded + deadbanded inside;
    // with the overlay off it is one boolean.
    if (streamOn) streamRefocus();
    // Accumulation branch — the third loop-continuation predicate: nothing
    // changed (needsDraw false), a settled base frame is in the average, and
    // the sample cap isn't reached. liveAccumCap, not accumCap: the LIVE view
    // also refines heavy-band scenes (100–400 ms) that exports leave alone.
    if (!needsDraw && accumN >= 1 && accumN < liveAccumCap()) {
      // UI-smoothness guards ("even menu opening feels slow"): refinement is
      // strictly lower priority than EVERYTHING the user does. Start only
      // after 250 ms of true idle (an immediate next interaction never fights
      // it), and draw on every other rAF so the compositor — which needs the
      // same GPU to animate menus — always has free slots between our
      // 40–80 ms frames. Heavy-band scenes additionally pace by TIME
      // (accumGapUntil — a 2×lastFullMs idle gap after each tick): at
      // 100–400 ms per tick the rAF-parity gap alone is a rounding error.
      accumTick++;
      if (
        performance.now() < accumStartT ||
        performance.now() < accumGapUntil ||
        (accumTick & 1) === 1
      ) {
        setSkip("accum-defer");
        scheduled = true;
        requestAnimationFrame(pump);
        return;
      }
      const accumTok = tryAcquireRender("pump-accum"); // #710 — token-guarded
      if (accumTok == null) {
        setSkip("busy");
        return;
      }
      const tickGen = settleGen; // #709 — lossless gesture-abort channel
      const heavyBand = accumCap() === 0; // refining via the band extension only
      const [jx, jy] = r2jitter(accumN);
      // P4: each accumulation sample also gets a lens point (DOF converges
      // with the AA); the golden-ratio disk stream lives renderer-side.
      // Heavy band: lens stays CENTERED — pure AA, the same sample kind the
      // heavy-export path bakes (see liveAccumCap), so live and saved stills
      // keep matching in kind.
      const [lx, ly] = heavyBand ? [0, 0] : lensSample(accumN);
      renderer.writeJitter(jx, jy, 1 / (accumN + 1), lx, ly);
      try {
        // Banded refine tick (owner repro 4 — see liveAccumCap): when the
        // settle itself needed banding, ONE unbanded accum march would be a
        // 100 ms+ compositor stall (#212 class) — the very reason the first
        // cut hard-capped the band at 400 ms and left heavier scenes
        // permanently unrefined. March this sample in the same scissored
        // bands instead (rAF between; abandon on any invalidation — the
        // half-marched HDR is garbage the moment anything changes), then
        // resolve with drawAccum({skipMarch:true}) — pixel-identical per
        // sample: the export path (accumulateStill) has always banded its
        // samples exactly like this. Light scenes keep the single-submit
        // tick unchanged.
        const tickBands = settleBands();
        let tickAborted = false;
        for (let i = 0; i < tickBands && tickBands > 1; i++) {
          if (i) await new Promise((r) => requestAnimationFrame(r));
          // settleGen (#709): a gesture whose whole 200 ms low-window fits
          // inside one band fence restores quality to "full" before this
          // check runs — the gen comparison still sees it. offline (#710):
          // setOffline(true) drains via the lock; aborting here keeps that
          // drain to ≤1 band instead of the tick's whole remainder.
          if (
            needsDraw ||
            quality !== "full" ||
            offline ||
            settleGen !== tickGen
          ) {
            tickAborted = true; // gesture/setter mid-tick — abandon the sample
            break;
          }
          renderer.drawMarchBand(i, tickBands);
          if (!(await fencedSettle("accum-band"))) {
            tickAborted = true; // hung band fence (#460) — recovery rescheduled
            break;
          }
        }
        if (tickAborted) {
          // Abandoned sample: don't blend the partial HDR, don't count it.
          // The pending invalidation redraws a base frame that re-seeds the
          // average (weight 1), so no stale-ghost state survives.
          accumN = -1;
        } else {
          renderer.drawAccum(tickBands > 1 ? { skipMarch: true } : undefined);
          accumDraws++; // lifecycle diagnostics — refine tick submitted
          firePresent(); // refined frame presented — before the fence await
          // Fenced, but watchdog-safe (#460): a hung refine fence would
          // otherwise never reach the token release below (it's outside the try,
          // past the await) and wedge the pump. On timeout, stop
          // accumulating; the recovery reschedules the base frame.
          if (await fencedSettle("accum")) {
            accumN++;
            if (heavyBand)
              accumGapUntil = performance.now() + 2 * lastFullMs; // ≤⅓ duty
          } else accumN = -1;
        }
      } catch (e) {
        console.error("accum:", e);
        onRenderError("accum", e);
        accumN = -1;
      }
      releaseRenderToken(accumTok); // #710 — releases only our own hold
      setSkip("accum-refine");
      if ((needsDraw || (accumN >= 1 && accumN < liveAccumCap())) && !scheduled) {
        scheduled = true;
        requestAnimationFrame(pump);
      } else if (!needsDraw && !scheduled) {
        // Refinement converged (or died) and nothing else wants a frame — the
        // screen is going truly idle: the governed view may now earn its
        // ungoverned settle (no-op unless the governor holds scale < 1).
        queueIdleUpgrade();
      }
      return;
    }
    if (!needsDraw) {
      setSkip("idle-no-draw");
      return;
    }
    // The boot march variant is flat + Surface (renderer.js). A frame that needs
    // a gated feature (a color mode, a scene, a leaf, numeric-DE, hybrid, morph)
    // can't draw until that variant's pipeline exists, and compiling the big
    // variants SYNCHRONOUSLY froze the whole browser for seconds (#222). Kick the
    // async build and HOLD the frame — the previous frame stays on screen and
    // the page keeps breathing; the held frame renders the moment the compile
    // lands. Falls through to the sync compile (activeMarch) only when async
    // pipelines are unsupported (prewarmMarchFor returns null).
    if (formula) {
      ptUpdate(formula); // perturbation tier first — it supersedes df64 (D10)
      df64Update(formula); // deep zoom P4 — BEFORE frameFeatures
    }
    if (
      formula &&
      renderer.marchReadyFor &&
      !renderer.marchReadyFor(frameFeatures(formula))
    ) {
      const ff = frameFeatures(formula);
      if (!firstHold) firstHold = { frames: framesDrawn, browse: !!browseMode };
      if (skipWin && skipWin.holdAt === undefined) {
        skipWin.holdAt = Math.round(performance.now() - skipWin.t0);
        skipWin.holdFrames = framesDrawn;
      }
      // Announce the hold ONE frame before kicking the compile so the app's
      // "compiling" hint paints before the compositor freezes. Next pump kicks
      // the actual compile. W7-1a: at boot too (it used to be browse-only —
      // a pick made during the splash got no label), tagged { boot: true } so
      // the app keeps it on the splash and out of its compile-cost records.
      // A hold already announced while the pump was parked
      // (announceWhileBusy) skips this frame and goes straight to the compile.
      if (!compileHolding) {
        announceHold(ff, false);
        setSkip("compile-announce");
        scheduled = true;
        requestAnimationFrame(pump);
        return;
      }
      // Which shader to compile-and-hold on? BEFORE the first frame the boot hero
      // takes its SPECIALIZED variant (few ops → fast first paint, #271/#273).
      // AFTER that, browsing takes the GENERAL variant for FLAT (compiled once,
      // cached), and the per-formula SPECIALIZED variant for scene/hybrid/morph
      // (prewarmGeneralFor returns null → falls through) — those blobs are too
      // big for Chrome to cache as one general shader, so specialization keeps
      // them small enough to cache and far faster to compile.
      //
      // Phase 2a (DEFERRED_FORMULA_SWAP.md) — on a confidently fast/medium
      // machine, ALSO race the GENERAL variant alongside the boot hero's
      // SPECIALIZED attempt: marchReadyFor already ORs both keys and
      // activeMarch() already prefers general, so if it happens to be
      // disk-cached from a prior session (PR #278), the hero can paint from
      // that instead of waiting out a cold specialized compile — no downside
      // if it isn't (specialized was already the faster cold path). The
      // result is fire-and-forget: it doesn't gate this tick's `warm` check,
      // it just races in the background for a later tick to pick up.
      // Deliberately NOT done for slow/software — see shouldRaceGeneralAtBoot.
      // #910 item 4 — nor for a preferSpecialized boot (a persisted rung-2
      // gate, or ?slowgpu=1): §2.5 measured a 16-core Turing box misclassify
      // as "medium" (shouldRaceGeneralAtBoot true) and race the GENERAL
      // compile at boot anyway, before slowGpu could even latch — the
      // persisted fact exists precisely so the SECOND boot on that box never
      // repeats it. W7-4a — nor on a Windows + WebGPU host, from the FIRST
      // boot: `bootPolicy.race` is bootRacePolicy(tier, host)'s verdict (the
      // tier race elsewhere, never on D3D12 — the 1.6 beta dumps put the
      // first gallery pick ~60 s behind a 51–63 s general that never caches).
      if (
        !browseMode &&
        !preferSpecialized &&
        renderer.prewarmGeneralFor &&
        bootPolicy.race
      ) {
        renderer.prewarmGeneralFor(ff);
        bootRaceKicked = true;
      }
      // `urgent` (#910): this is the frame the user is looking at — on a
      // latched slow GPU the renderer's serial warm queue runs it ahead of
      // any speculative warm (Wander's pair, a background prewarm) still
      // waiting its turn. Below the latch the option is a no-op.
      const URGENT = { urgent: true };
      const warm =
        browseMode && renderer.prewarmGeneralFor
          ? renderer.prewarmGeneralFor(ff, URGENT) ||
            renderer.prewarmMarchFor(ff, URGENT)
          : renderer.prewarmMarchFor(ff, URGENT);
      if (warm) {
        setSkip("compiling");
        scheduled = true;
        requestAnimationFrame(pump); // re-check next frame; needsDraw stays set
        return;
      }
    }
    if (compileHolding) {
      compileHolding = false;
      onCompileHold(false);
    }
    // Backpressure: the GPU is behind — encoding more would only grow the
    // queue. Keep needsDraw and retry next rAF. Heavy formulas (predicted
    // settled cost > 400 ms — their clamped interactive frames still run
    // ~100 ms each) allow only ONE frame in flight, so the compositor is at
    // most one bounded dispatch away from a slot; cheap scenes keep the
    // 2-deep pipeline for full-rate drags.
    if (inFlight >= (predictFullMs() > 400 ? 1 : 2)) {
      setSkip("fenced-inflight");
      scheduled = true;
      requestAnimationFrame(pump);
      return;
    }
    needsDraw = false;
    const frameTok = tryAcquireRender("pump"); // #710 — token-guarded
    if (frameTok == null) {
      // Unreachable via the busy check above (no await between them), but a
      // failed acquire must not swallow the frame: re-arm and bail.
      needsDraw = true;
      setSkip("busy");
      return;
    }
    const frameGen = settleGen; // #709 — lossless gesture-abort channel
    const framePick = pickSeq; // W7-0 - which pick this frame is for (log only)
    onFrameStart();
    let t0 = performance.now();
    let tFull = false;
    let settleHung = false; // a single-dispatch settle fence timed out (#460)
    let drewOk = false; // #709 — false while the try below hasn't completed
    let upgradeFrame = false; // governor idle-release — set once q is known
    // The WHOLE frame — writeFrame (shader link, writeScene overflow, unknown
    // op) as well as draw/submit — is protected: a throw anywhere here used to
    // skip the token release below and latch the pump shut forever
    // (scheduleDraw no-ops while busy → permanently frozen canvas). The finally
    // guarantees busy release; the catch surfaces the cause.
    try {
      const rect = canvas.getBoundingClientRect(); // one reflow, shared below
      const q = qualityParams(formula, rect);
      // Governor idle-release (see queueIdleUpgrade): a one-shot ARMED settled
      // frame renders at the UNGOVERNED scale — quality time on a truly idle
      // screen, banded so no submit exceeds ~60 ms. Interactive/cheap frames
      // never qualify (quality/cheap guard), so motion is governed exactly as
      // before. The flag is consumed by this draw attempt (cleared in the
      // finally) whatever tier it turns out to be.
      upgradeFrame = upgradeArmed && quality === "full" && !q.cheap;
      // #476 governor: cap EVERY tier at the session governor scale. The settled
      // full frame is additionally floored below in the settle-cap block — which
      // includes governorScale in its floor, so it can take a settle BELOW the
      // Retina floor (the killer was a full-res settle) — but interactive/cheap
      // frames skip that block, so apply the cap here for them.
      if (governorScale < 1 && !upgradeFrame)
        q.scale = Math.max(GOV_SCALE_FLOOR, Math.min(q.scale, governorScale));
      // Heavy-settle resolution cap (see SETTLE_MS_BUDGET), coarse-FIRST (§A).
      // Only the SETTLED full-quality frame. UNMEASURED formula ⇒ treat as heavy
      // (cost = Infinity) so the very FIRST settle renders COARSE (the floor)
      // instead of eating a multi-second full frame before we know its cost — a
      // heavy formula's first paint drops from ~4 s to ~1 s. It then measures at
      // that scale (perPx is scale-invariant, so the full-res prediction is
      // stable and the cap converges to the floor rather than oscillating) and,
      // if it turns out UNDER budget, upgrades to full res one settle later (see
      // the tFull block). Light formulas thus end up crisp; heavy ones stay
      // capped at 1× effective on a 2× display.
      if (quality === "full" && !q.cheap) {
        const eff = Math.min(window.devicePixelRatio || 1, DPR_CAP);
        const fullPx = rect.width * eff * rect.height * eff;
        const measured = measuredFor === formula && lastFullPx > 0;
        // px AND march-work aware (see marchWorkNow): a shallow measurement
        // must not under-cap a deep settle whose steps/iters have grown.
        const fullMs = measured
          ? ((lastFullMs / lastFullPx) * fullPx * marchWorkNow()) /
            Math.max(1, lastFullWork)
          : Infinity;
        // Post-fence-timeout degrade (#460/#473): each watchdog kill halves
        // settleScaleCap and RELAXES the floor to match, so the retried settle
        // marches far fewer pixels and can actually finish. When no timeout has
        // fired (settleScaleCap === 1) this is byte-identical to the old cap:
        // budgetScale is the only term < 1, floored at SETTLE_SCALE_FLOOR.
        // #476: governorScale joins settleScaleCap as a min term AND relaxes the
        // floor to match, so a governed settle can drop below the Retina floor —
        // exactly what the iPad needed (the fatal frame was scale 1, under the
        // desktop 1200 ms budget so `over` was false; governorScale is the only
        // term that would have capped it). governorScale === 1 ⇒ byte-identical.
        // Idle-release: an armed upgrade settle drops ONLY the governor term
        // (govTerm 1) — settleScaleCap and the settle budget still apply, so a
        // watchdog-degraded or genuinely over-budget scene never upgrades past
        // what the ungoverned policy would render.
        const govTerm = upgradeFrame ? 1 : governorScale;
        const over = fullMs > SETTLE_MS_BUDGET;
        if (over || settleScaleCap < 1 || govTerm < 1) {
          const floor = Math.min(SETTLE_SCALE_FLOOR, settleScaleCap, govTerm);
          const budgetScale = over ? Math.sqrt(SETTLE_MS_BUDGET / fullMs) : 1;
          q.scale = Math.max(
            floor,
            Math.min(q.scale, budgetScale, settleScaleCap, govTerm),
          );
        }
      }
      // #724 — snap to the scale ladder HERE, before the diagnostics snapshot
      // and sizeCanvas, so lastRender.scale (which reconstructs full-res cost
      // as lastFullMs / scale² — the settle cap, the idle upgrade) records
      // exactly the scale the canvas rendered at. sizeCanvas re-quantizes
      // defensively for any other caller; for this one it's a no-op.
      q.scale = quantizeScale(q.scale);
      // Diagnostics: snapshot the tier this frame actually renders at. `ms` is
      // filled in below once the frame time is measured.
      lastRender = {
        tier: quality, // "full" (settled) | "low" (interactive/moveQuality tier)
        moveQuality, // the user's while-moving pref: smooth|balanced|full
        spin: autoRotate,
        scale: Math.round(q.scale * 100) / 100, // resolution multiplier
        steps: q.steps, // march steps per ray
        iters: formula.objects
          ? 0
          : Math.min(q.iterCap ?? Infinity, effectiveIters(formula.iters)),
        cheap: !!q.cheap, // shadow + AO marches dropped this frame?
        ms: 0,
      };
      sizeCanvas(q.scale, rect);
      writeFrame(formula, q, [canvas.width, canvas.height]);
      t0 = performance.now();
      // Accumulate only from a settled, still, full-quality frame (structural
      // WebGPU-only: the GL renderer has no drawAccum — PR-#55 fallback pattern).
      // #724 — and only when refinement can actually RUN. liveAccumCap() is 0
      // once THIS formula's measured settle cost crosses ACCUM_HEAVY_MS, and
      // the refine loop (accumN < liveAccumCap()) then never takes a single
      // sample — yet the accum base still allocated ensureAccum's rgba32float
      // ping-pong (32 B/px — ~196 MB of VRAM on a 3400×1800 canvas) and ran a
      // full-canvas blend pass, per settle, for an average that never gets a
      // second sample. Fall through to renderer.draw() instead: the base frame
      // is written with weight 1 either way, so the picture is unchanged (post
      // resolves from the rgba16f HDR instead of the rgba32f average — a
      // sub-visible precision difference). Gated on a measurement OF THIS
      // formula so an unmeasured first settle keeps today's behavior (it may
      // measure light and refine immediately off its own base frame).
      const refineOff =
        measuredFor === formula && lastFullPx > 0 && liveAccumCap() === 0;
      const wantAccum =
        quality === "full" &&
        !autoRotate &&
        !q.cheap &&
        !refineOff &&
        !!renderer.drawAccum;
      tFull = quality === "full" && !q.cheap;
      const bands = tFull ? settleBands() : 1;
      if (bands > 1) {
        // Banded settle (#212, see settleBands): one bounded submit per band,
        // fenced, with a rAF between so the compositor gets a slot. A gesture
        // arriving mid-settle flips quality to "low" — abandon the half-built
        // frame (its HDR rows are stale the moment the camera moves); the
        // interactive frames take over and the settle re-runs on the next
        // pause. Cost is measured as the SUM of band fences, not wall time —
        // wall includes our own rAF waits and would poison the accum budget.
        if (wantAccum) renderer.writeJitter(0, 0, 1, 0, 0);
        let bandMs = 0;
        let aborted = false;
        for (let i = 0; i < bands; i++) {
          if (i) await new Promise((r) => requestAnimationFrame(r));
          // A gesture flips quality to "low" — abandon (all settles, as
          // always). An idle-release UPGRADE additionally abandons on ANY
          // invalidation (needsDraw — coloring change, resize, downshift):
          // it is pure quality time with nobody waiting on it, and at 1 s+
          // total it would otherwise hold the change hostage for its whole
          // band walk. Ordinary settles keep finishing under plain
          // needsDraw as before — aborting those on every invalidation is
          // a churn risk this stabilization round doesn't take.
          // settleGen (#709): catches a gesture whose whole low-window fit
          // inside one band fence (quality already restored to "full").
          // offline (#710): a starting export drains within one band.
          if (
            quality !== "full" ||
            offline ||
            settleGen !== frameGen ||
            (upgradeFrame && needsDraw)
          ) {
            aborted = true;
            break;
          }
          const b0 = performance.now();
          renderer.drawMarchBand(i, bands);
          // A hung band fence (#460) aborts the whole settle: recovery has
          // already dropped the scale cap and rescheduled, so the retry re-bands
          // the frame coarser instead of submitting more bands that also hang.
          if (!(await fencedSettle("band"))) {
            aborted = true;
            break;
          }
          bandMs += performance.now() - b0;
        }
        if (aborted) {
          tFull = false; // no honest measurement — don't feed lastFullMs
          accumN = -1;
        } else {
          if (wantAccum) renderer.drawAccum({ skipMarch: true });
          else renderer.draw({ skipMarch: true });
          firePresent(); // banded composite presented — before the fence await
          const r0 = performance.now();
          if (await fencedSettle("band-composite")) {
            bandMs += performance.now() - r0;
            // #908 — a settle whose bands drew a STAND-IN (the formula's own
            // variant still compiling — renderer.marchDeferred) timed another
            // shader: it must not become this formula's measurement (band
            // count, accum budget, governor, settleScaleCap credit all key
            // off it). The landed variant's own settle records instead.
            if (!renderer.marchDeferred?.()) {
              lastFullMs = bandMs;
              lastFullPx = canvas.width * canvas.height;
              lastFullWork = lastRender
                ? lastRender.steps * Math.max(1, lastRender.iters)
                : 0;
              measuredFor = formula;
              measuredTier = lastPt ? "pt" : lastDf64 ? "df64" : "f32";
              noteCleanSettle(); // #709 — settleScaleCap recovery credit
              // #476 governor: honest banded-settle GPU time — but NOT from
              // an idle-release upgrade settle (quality time, not a perf
              // signal: feeding it would read the deliberate full-scale
              // frame as a violation and re-cut the scale — the owner's
              // field loop).
              if (!upgradeFrame) observeSettleMs(bandMs);
            }
            // Don't seed refinement when the idle upgrade is about to redo
            // this frame at a higher scale (idleUpgradePossible — evaluated
            // AFTER observeSettleMs so a downshift on this very measurement
            // counts): capped-scale samples would be thrown away, and the
            // wasted stage is the owner's "converges, stops, then sharpens".
            accumN = wantAccum && !idleUpgradePossible() ? 1 : -1;
            if (accumN === 1) accumSeeds++; // lifecycle diagnostics
            accumStartT = performance.now() + 250;
            accumGapUntil = 0; // fresh settle — heavy-band pacing restarts clean
          } else {
            // Hung composite fence → dt is the timeout, not GPU time; don't
            // poison lastFullMs. Recovery has already rescheduled a coarser one.
            accumN = -1;
          }
        }
        tFull = false; // measurement already recorded from band fences
      } else if (wantAccum) {
        renderer.writeJitter(0, 0, 1, 0, 0); // base sample: pixel center, lens center
        renderer.drawAccum();
        firePresent();
      } else {
        renderer.draw();
        firePresent();
      }
      if (bands > 1) {
        // handled above — banded settle fenced per band and resolved.
      } else if (tFull || wantAccum) {
        // Settled frames keep the fence: `dt` below must be honest GPU time —
        // it feeds lastFullMs, the adaptive accumulation budget. Watchdog-safe
        // (#460): a hung fence here would hold `busy` (released only in the
        // finally, which the await would never reach) → frozen canvas. On
        // timeout, flag it so `dt` (now the timeout, not GPU time) isn't
        // recorded as the settled cost.
        if (!(await fencedSettle("settle"))) settleHung = true;
      } else if (renderer.drawAccum) {
        // Interactive tier (WebGPU — drawAccum is the tier marker, PR-#55
        // pattern): DON'T fence. Fencing every live frame serializes
        // encode → GPU → fence → next rAF, so a heavy scene degrades to
        // seconds-per-update while the page stays "smooth". Let frames
        // pipeline; count them so the gate above caps the queue at 2. The
        // callback also re-kicks the pump — when the gate deferred a frame,
        // needsDraw is still up but nothing may be scheduled.
        //
        // Watchdog-safe (#460): a hung interactive fence would never decrement
        // inFlight → the backpressure gate latches skip:"fenced-inflight" on
        // every later frame. Race it against a timeout and force the decrement.
        // Token-guarded (`settled`): the real completion and the timeout can
        // both fire, but only the first acts — a late real completion after a
        // timeout must NOT double-decrement inFlight.
        inFlight++;
        let settled = false;
        let fenceTimer = 0;
        const fT0 = performance.now();
        const fId = compileGap.fenceStart(); // W7-0 - observation only (compilegap.js)
        const done = (timedOut, rejected) => {
          if (settled) return;
          settled = true;
          compileGap.fenceEnd(
            fId,
            performance.now() - fT0,
            timedOut ? "timeout" : rejected ? "rejected" : "done",
          );
          if (fenceTimer) clearTimeout(fenceTimer);
          inFlight--;
          if (timedOut) onFenceTimeout("interactive");
          if (needsDraw && !scheduled && !busy) {
            scheduled = true;
            requestAnimationFrame(pump);
          }
        };
        renderer.device.queue.onSubmittedWorkDone().then(
          () => done(false, false),
          () => done(false, true),
        );
        fenceTimer = setTimeout(() => done(true), fenceTimeoutMs());
      }
      // WebGL2 interactive frames get NO fence at all: the GL shim's fence is
      // a synchronous gl.finish() (a main-thread block), and GL's swap chain
      // already backpressures unfenced work.
      if (bands <= 1) {
        // (banded settles did their own accum bookkeeping above)
        // A hung settle fence must not seed accumulation from an unfinished
        // base frame (#460) — the recovery will redraw a coarser one. And a
        // governed settle the idle upgrade is about to redo at higher scale
        // doesn't seed either (see the banded twin above; lastFullMs here is
        // one settle stale, which at most mis-skips a seed the upgrade's own
        // re-seed replaces anyway).
        accumN =
          !settleHung && wantAccum && !idleUpgradePossible() ? 1 : -1;
        if (accumN === 1) accumSeeds++; // lifecycle diagnostics
        accumStartT = performance.now() + 250;
        accumGapUntil = 0; // fresh settle — heavy-band pacing restarts clean
      }
      drewOk = true; // #709 — the frame really completed; epilogue may record
    } catch (e) {
      console.error("draw:", e);
      onRenderError("draw", e);
      accumN = -1;
    } finally {
      releaseRenderToken(frameTok); // #710 — releases only our own hold
      // Idle-release: the armed flag is one-shot — consumed by this draw
      // attempt whatever happened (upgrade landed, aborted, or the frame
      // turned out interactive). The next convergence re-queues.
      upgradeArmed = false;
    }
    const dt = performance.now() - t0;
    if (lastRender) lastRender.ms = Math.round(dt); // diagnostics: this frame's cost
    // #709 — a frame whose draw THREW must not report as drawn nor feed the
    // cost model: tFull was set BEFORE the draw call, so the old epilogue
    // recorded dt ≈ time-to-throw (1-5 ms) as the settled cost — the cost
    // model then believed the formula trivially light and the next successful
    // settle ran as one giant unbanded dispatch (#212's freeze shape).
    if (drewOk) {
      framesDrawn++; // diagnostics: a real tier frame reached the GPU
      setSkip("drew", framePick);
    } else {
      setSkip("error");
    }
    // WebGL2 tier health gate: a dead GL tier draws BLACK while the lines above
    // report "drew" with fast ms — exactly the iOS-15 field signature. Ask the
    // pure classifier; on death, stop the GPU pump (hasGPU=false → scheduleDraw
    // no-ops) and hand the app the reason to fall to the ASCII view instead of a
    // permanent black canvas. GL tier only, first few frames only — zero cost on
    // WebGPU and on a healthy GL device. (Context loss past this window is
    // caught separately by glTrouble's bounded timer, #932.)
    if (backend === "webgl2" && !glDead && framesDrawn <= GL_HEALTH_WINDOW) {
      const h = renderer.glHealth?.();
      // #932 — a compile/link fault reached AFTER something has ever linked
      // (h.everLinked) is formula-local: buildGuarded/ensureBuilt latch it
      // against the bad formula alone and the next good link clears it
      // (#708). Only a fault before ANYTHING has ever linked (a tier-fatal
      // boot failure) — or a context/draw fault, which is device-wide, not
      // formula-local — means the TIER itself is dead.
      const formulaLocal =
        h?.everLinked &&
        (h.reason === "gl-compile-fail" || h.reason === "gl-link-fail");
      // #932 review round 1 (major) — "webgl2 context lost" is exempted
      // here too, not just from formulaLocal: a loss that lands inside the
      // first GL_HEALTH_WINDOW frames must get the SAME bounded restore
      // window as a late one. Without this, this poll saw the still-dead
      // verdict on the very next drawn frame and demoted immediately,
      // skipping glTrouble's timer entirely — a context the browser was
      // about to restore (the common case) got thrown away early. glTrouble
      // owns this reason exclusively, at any frame.
      const contextLossPending = h?.reason === "webgl2 context lost";
      if (h?.dead && !formulaLocal && !contextLossPending) demoteGl(h.reason);
    }
    // #908 — !marchDeferred: a settle drawn through a stand-in (the formula's
    // variant still compiling) timed another shader; see the banded twin.
    if (drewOk && tFull && !settleHung && !renderer.marchDeferred?.()) {
      lastFullMs = dt; // feeds the adaptive accumulation budget
      lastFullPx = canvas.width * canvas.height;
      lastFullWork = lastRender
        ? lastRender.steps * Math.max(1, lastRender.iters)
        : 0;
      measuredFor = formula;
      // #709 — tag the measurement with the tier it was taken on. Only the
      // banded path did this; a single-dispatch settle (light frame after a
      // zoom-out) overwrote lastFullMs with an f32 sample while measuredTier
      // still said "pt" — so the next deep dive skipped BOTH first-pt-settle
      // guards (predictFullMs's 2.5× kernel factor and settleBands' max-band
      // slice) and banded the first pt settle from an f32 baseline.
      measuredTier = lastPt ? "pt" : lastDf64 ? "df64" : "f32";
      noteCleanSettle(); // #709 — settleScaleCap recovery credit
      // #476 governor — but never from an idle-release upgrade settle (see
      // the banded twin above: quality time is not a perf signal).
      if (!upgradeFrame) observeSettleMs(dt);
    }
    // Coarse-first upgrade (§A) — runs for BOTH single (tFull) and BANDED settles.
    // A banded settle sets tFull=false but records its OWN lastFullMs/lastFullPx/
    // measuredFor from the band fences (above), so gating this on `if (tFull)`
    // silently skipped it for every settle longer than ~one band (~60 ms) — which
    // is nearly all of them — leaving borderline/light formulas stuck at the coarse
    // floor (measured: M4 Julia pinned at scale 0.5 when full-res was under budget).
    // Gate on the RECORDED measurement instead: a full-quality settle that rendered
    // capped (scale < 1) whose full-res cost is under budget was a light formula
    // rendered needlessly coarse → schedule ONE more settle, which the cap (now
    // measured, under budget → no cap) renders at full resolution. Heavy formulas
    // (full-res cost > budget) fail the check → no re-trigger, no loop; a full-res
    // settle (scale 1) never enters.
    if (
      drewOk && // #709 — an error frame must not re-trigger off stale data
      measuredFor === formula &&
      lastFullPx > 0 &&
      quality === "full" &&
      lastRender &&
      !lastRender.cheap &&
      lastRender.scale < 1 &&
      // #476: don't fight the governor. When it holds scale < 1 the re-settle
      // would render capped again (scale < 1) and re-trigger forever — an
      // upgrade loop the desktop path never hits (its cap only engages when
      // fullResMs > budget, which fails this check). Yield the upgrade to it.
      governorScale >= 1 &&
      // #709 — and don't fight settleScaleCap either: after a fence timeout
      // the cap holds every settle at ≤0.5, so this re-trigger saw scale < 1,
      // fullResMs under budget (light formula) and re-scheduled FOREVER — a
      // rAF-cadence settle→upgrade hot-loop pegging the GPU for the rest of
      // the session. Same exclusion as the governor's; the cap now recovers
      // via noteCleanSettle instead of through this loop.
      settleScaleCap >= 1
    ) {
      const fullResMs = lastFullMs / (lastRender.scale * lastRender.scale);
      if (fullResMs <= SETTLE_MS_BUDGET) {
        needsDraw = true;
        scheduleDraw();
      }
    }
    onFrame(dt);
    // The hero is on screen (specialized, fast). From here every new formula
    // takes the compile-once GENERAL variant so browsing never compiles per
    // preset (the guard above). Only reached after a real draw — held frames
    // return earlier.
    browseMode = true;
    if (
      needsDraw ||
      autoRotate ||
      glide ||
      cruise ||
      zoomChase || // #464 — keep pumping while an eased re-pin is settling
      (accumN >= 1 && accumN < liveAccumCap())
    ) {
      scheduled = true;
      requestAnimationFrame(pump);
    } else if (!scheduled) {
      // Nothing left to pump — a settle with no refinement to run (e.g. cap 0
      // at the governed scale) still earns the idle-release upgrade here.
      queueIdleUpgrade();
    }
  }

  // ── Zoom-to-surface (§5) ──────────────────────────────────────────────────
  // Plain zoom just shrinks cam.dist, moving the eye toward the orbit target —
  // which for an unpanned camera is the object's CENTROID. Zoom in far enough
  // and the eye flies THROUGH the surface into the interior, where every ray
  // hits an interior wall at a near-uniform angle and the frame washes out to a
  // flat colour (the "why does it go single-colour so fast" report). Deep zoom's
  // Shift+drag pan fixes it manually, but nobody discovers that — so plain zoom
  // must Just Work: on zoom IN, glide the orbit target onto the surface point
  // straight ahead, so zoom dollies TOWARD the surface (asymptotically, never
  // through it) instead of toward the centroid.
  // Deep zoom P4 fix (plan PR-3 as-built notes): the probe must march the
  // SAME surface the GPU draws. Auto-detail boosts iters with depth, and the
  // base-iters surface diverges from the boosted one by more than a deep
  // viewport spans (past ~×10⁸ the old probe pinned the pivot onto a surface
  // the render doesn't show — zooming steered into empty space). Memoize on
  // (formula, effective iters) so the probe tracks the boost as it climbs.
  let cpuDEIters = 0;
  const getCpuDE = () => {
    const eff =
      formula && !formula.objects
        ? effectiveIters(formula.iters)
        : (formula?.iters ?? 0);
    if (cpuDEFor === formula && cpuDEIters === eff) return cpuDE;
    cpuDEFor = formula;
    cpuDEIters = eff;
    try {
      cpuDE = formula ? _cpuMod.makeDE(formula, eff || undefined) : null;
    } catch {
      cpuDE = null; // some formula shape cpu.js can't build → fall back to plain zoom
    }
    return cpuDE;
  };
  // Distance from `eye` along `fwd` to the surface straight ahead (null if the
  // ray misses or the eye is already inside) — the probe lives in the pure,
  // unit-tested zoomsurface.js; here we just feed it the current DE and the
  // dist-scaled near/far bounds (matching the shader's tNear/tFar).
  // Depth-aware since PR-4 (plan D8): probeFrame switches the evaluator AND
  // the marching origin to residual space once the pt tier owns the depth.
  const surfaceAhead = (b) => {
    const P = probeFrame(b);
    return surfaceHitDist(
      P.de,
      P.o,
      b.fwd,
      cam.dist * TNEAR_K,
      cam.dist * (TFAR_K * 1.5),
    );
  };
  // ── TINY PLANET framing ───────────────────────────────────────────────────
  // Measured, not guessed (app/scripts/planet-probe.mjs, real WebGPU frames).
  //
  // The projection ALONE cannot make a planet, and this is the arithmetic that
  // says so: under the map a subject of angular radius α fills tan(α/2)/k of
  // the frame's half-height. At a preset's own framing the Mandelbulb subtends
  // about 12°, so every real wrap leaves a marble in an empty sky — the probe
  // measured disc 0.257 at 90°, 0.110 at 180°, 0.026 at 300°, with the whole
  // border sky at every step. Correct rays, wrong picture.
  //
  // A little planet needs α near 60–90°, i.e. the ground filling the hemisphere
  // you are pointing at. That is a CAMERA fact — no ray-gen substitutes for it
  // — so switching the projection on flies the eye down the centre ray to just
  // above the surface, reusing the same zoom-to-surface probe the wheel already
  // marches (§5 navigation). Nothing else about the camera is touched: the
  // orbit target, the angles and the FOV are exactly where they were.
  //
  // It does NOT rewind on switch-off. The camera is the user's, and silently
  // undoing whatever they navigated to WHILE in the mode would be worse than
  // leaving them where they are — the double-click re-pin sets the same
  // precedent (it moves you and does not offer to move you back).
  // The angular radius we are aiming the subject at. 55° is measured, not
  // chosen: below ~45° the sky starts to dominate and the subject reads as a
  // marble; above ~65° the wrap runs off the frame edge and the sky closes
  // (probe: Menger at disc 1.000 / edgeSky 0.115 when an earlier, cruder rule
  // dived too far). 55° lands both the ball-shaped and the lattice presets in
  // the band where the border is all sky and the world still fills the middle.
  const PLANET_TARGET_ALPHA = (55 * Math.PI) / 180;
  const PLANET_ALPHA_MAX = (80 * Math.PI) / 180; // past this, "radius" is meaningless

  // How big is the subject, in ANGLE, from where we stand? This is the quantity
  // the projection actually cares about — disc = tan(alpha/2)/k — and it is not
  // the same thing as "distance to the surface straight ahead". A Menger
  // preset sits 8 units off its nearest on-axis face and STILL fills 65° of
  // sky, because the lattice wraps around the camera; a Mandelbulb at the same
  // relative distance subtends 12°. A rule written on the centre distance
  // cannot tell those apart, and the first one did not: it dived the Menger
  // from 9.0 to 1.3 and buried the camera in it.
  //
  // So: bisect for the widest off-axis angle whose ray still finds a surface.
  // Two azimuths (right and up) rather than one, because a lattice can be open
  // along one axis and solid along the other. Up to ~16 CPU-DE marches, ONCE,
  // on a toggle — the wheel already spends one per 150 ms while you scroll.
  const planetAngularRadius = (b) => {
    const P = probeFrame(b);
    const near = cam.dist * TNEAR_K;
    const far = cam.dist * (TFAR_K * 1.5);
    const hitsAt = (theta) => {
      const c = Math.cos(theta);
      const s2 = Math.sin(theta);
      for (const ax of [b.right, b.up]) {
        const d = [
          c * b.fwd[0] + s2 * ax[0],
          c * b.fwd[1] + s2 * ax[1],
          c * b.fwd[2] + s2 * ax[2],
        ];
        if (surfaceHitDist(P.de, P.o, d, near, far) != null) return true;
      }
      return false;
    };
    if (!hitsAt(0)) return 0; // looking at empty space — nothing to stand on
    if (hitsAt(PLANET_ALPHA_MAX)) return PLANET_ALPHA_MAX;
    let lo = 0;
    let hi = PLANET_ALPHA_MAX;
    for (let i = 0; i < 6; i++) {
      const m = 0.5 * (lo + hi);
      if (hitsAt(m)) lo = m;
      else hi = m;
    }
    return lo;
  };

  const dropToPlanetSurface = () => {
    const b = cam.basis();
    const alpha = planetAngularRadius(b);
    // Nothing framed (empty space ahead), or no CPU DE for this formula shape:
    // DECLINE and leave the camera alone. The projection still turns on — it is
    // then a wide fisheye of whatever is there, which is an honest result.
    if (!(alpha > 0)) return false;
    // Already standing on it (every lattice preset, and anything the user has
    // already zoomed into): moving would only bury the camera. This is the
    // guard that makes the assist safe to run on EVERY switch-on.
    if (alpha >= PLANET_TARGET_ALPHA) return false;
    // Small-object geometry: the subject's effective radius is dist·sin(alpha),
    // so the distance that would present it at the target angle is
    // dist·sin(alpha)/sin(target). Exact for a ball, close enough for the rest
    // — and self-limiting, since alpha >= target already returned above.
    let want = (cam.dist * Math.sin(alpha)) / Math.sin(PLANET_TARGET_ALPHA);
    // …but never THROUGH the surface straight ahead. surfaceAhead is the same
    // probe the wheel anchor uses; leaving 5% of it keeps the eye outside.
    const h = surfaceAhead(b);
    if (h > 0) want = Math.max(want, cam.dist - h * 0.95);
    want = Math.max(ptMinDist(), want);
    if (!(want < cam.dist * 0.999)) return false;
    cam.dist = want;
    return true;
  };

  // One zoom step. On zoom IN, re-pin the orbit target to the surface straight
  // ahead first (keeps the eye exactly put — target = eye + fwd·h, dist = h —
  // so it's visually seamless), THEN apply the factor so the eye moves a
  // fraction of the way toward that surface point. Zoom OUT is left as a plain
  // dolly so backing away never drifts the pivot unexpectedly.
  //
  // The ahead-probe is THROTTLED to one march per 150 ms: this fires per input
  // event (pinch pointermove at 60–120 Hz, keyboard auto-repeat via zoomBy),
  // and surfaceAhead is a full CPU-DE march — the same cost the wheel path
  // already caches (wheelProbe) and cruise already throttles (every 3rd
  // frame). Skipped events stay exact: a hit re-pins the pivot ONTO the
  // surface, so the next zoom-in dollies toward that same point; staleness
  // (e.g. a simultaneous two-finger pan turning the view) is bounded by the
  // 150 ms window because the throttle does NOT slide.
  // Deep zoom — progressive zoom-IN brake at the precision wall (field
  // report 2026-07-31: with df64 ineligible, wheel zoom free-fell to
  // ×2.6·10¹¹ of featureless mush at 1 fps — "feels almost blocked" — the
  // render can't show anything real past the wall, so the ZOOM stops
  // instead). The law is the badge's: headroom vs the wall THIS formula can
  // actually render — the df64 quantum when df64 can engage, f32 otherwise.
  // Zoom-out is never braked; scenes are exempt (no recenter, no law).
  // Braking starts at h = 8 (the measured false-plate onset band, also the
  // df64 engage threshold) and hard-stops just above wall-grade mush.
  const ZOOM_BRAKE_START = 8;
  // The hard stop is FORMULA-CLASS dependent, matching the badge's wall
  // thresholds exactly (field request 2026-08-01: "gate going over the
  // detail limit"). With a deep tier engageable (pt or df64) the wall law
  // already IS that tier's quantum, so stopping at 1.2 sits just above the
  // real wall. Without one (f32-only — including pt-eligible formulas on a
  // pt-dark device), the badge declares "past detail limit" at h ≤ 3 (the
  // measured false-plate onset): stopping at 1.2 left a reachable band
  // (3 → 1.2) that renders only quantization noise — and on mobile GPUs
  // grinds full-tier settles into the compositor watchdog (the iPad
  // device-lost report, #473). Zoom-in now stops where the badge says the
  // detail ends; zoom-out is never braked.
  const brakeStop = () => {
    // #709 — `!morph`: while a melt/morph is set, ptUpdate/df64Update both
    // hard-disengage and the shader renders the f32 twin — so the wall law
    // must grant the F32 wall too, or the brake and dist floor let the
    // camera descend decades past what the frame can actually render
    // (featureless quantization mush at full settle cost — the 2026-07-31
    // brake fix's failure shape, reopened through the morph window).
    const deepTier =
      !!formula &&
      !morph &&
      ((ptMode !== "off" && ptElig(formula)) ||
        (df64Mode !== "off" && df64Eligible(formula)));
    return deepTier ? 1.2 : 3;
  };
  // Headroom against the wall THIS formula can actually render (df64 quantum
  // when df64 can engage, f32 otherwise) — the brake's and the re-pin
  // guards' shared law.
  function wallHeadroom() {
    return wallHeadroomAt(cam.dist);
  }
  // Headroom the camera WOULD have at distance d — the re-pin guards ask
  // this about a candidate distance before accepting it.
  function wallHeadroomAt(d) {
    if (!formula || formula.objects) return Infinity;
    // Perturbation tier (PR-4): its wall is an ABSOLUTE pixel-footprint
    // floor with no |T| term (recenter.js PT_FLOOR) — the |T|-relative
    // quantum laws apply only when pt cannot engage.
    // #709 — `!morph` on both deep-tier clauses: a live melt renders the f32
    // twin (ptUpdate/df64Update's own guards), so the headroom law follows
    // the same selection — see brakeStop.
    if (!morph && ptMode !== "off" && ptElig(formula))
      return ptHeadroom({ ...df64Args(), dist: d });
    const q =
      !morph && df64Mode !== "off" && df64Eligible(formula)
        ? DF64_QUANTUM
        : F32_QUANTUM;
    return zoomHeadroom({ ...df64Args(), dist: d }, q);
  }
  function brakeZoomIn(factor) {
    if (!(factor < 1) || !formula || formula.objects) return factor;
    const h = wallHeadroom();
    if (!(h > 0) || h >= ZOOM_BRAKE_START) return factor;
    if (h <= brakeStop()) return 1; // at the wall: zoom-in is a no-op
    // log-space ease: full speed at the band edge, asymptotically gentle
    // approaching the stop — the "progressively slow down" feel.
    const s =
      Math.log(h / brakeStop()) / Math.log(ZOOM_BRAKE_START / brakeStop());
    return Math.pow(factor, s * s);
  }
  // The deepest dist this formula may reach: the wall distance (headroom ==
  // brakeStop, the SAME law the soft brake stops at), floored at the numeric
  // tier floor. It is the HARD backstop the brake can't be — the brake gates on
  // PRE-zoom headroom, so one oversized step (a big anchored pinch from far out,
  // a stale-resume gesture) computes a goal PAST the wall and eases there. Wall
  // headroom is linear in dist (recenter.js / ptHeadroom), so the wall distance
  // is dist·brakeStop/headroom(dist) — independent of the current dist, exact
  // from any probe. Scenes / pre-formula / no-wall → just the numeric floor.
  // Installed as the camera's distFloor so EVERY cam.dist write is clamped, and
  // reused at the zoom-chase goal so the ease settles AT the wall (not past it,
  // and never stuck below its own clamped goal).
  const wallFloorDist = () => {
    const h = wallHeadroom();
    if (!formula || formula.objects || !(h > 0) || !Number.isFinite(h))
      return ptMinDist();
    return Math.max(ptMinDist(), (cam.dist * brakeStop()) / h);
  };
  cam.distFloor = wallFloorDist;
  // #464 — controlled zoom-IN. A single wheel/pinch/key notch used to write
  // cam.dist the instant it fired, with two failure modes at depth:
  //   1. probe MISS → the eye free-fell toward the centroid, un-anchored, so a
  //      fast trackpad/pinch could descend with no surface feedback ("framing
  //      rides on luck"); the wheel is already ≤ ×1.25/notch (gestures.js) but
  //      pinch/keyboard are unclamped, so an un-anchored notch is now CAPPED.
  //   2. probe HIT after a miss streak → `cam.dist = h` SNAPPED the readout by
  //      orders in one event (the re-pin "lurch"). A jump that big now EASES to
  //      its goal over a few frames (advanced in pump(), like glide/cruise — the
  //      camera-controls rule) instead of snapping. A normal shallow re-pin
  //      (the probe agrees with where we already are) still lands instantly, so
  //      the common gesture is byte-for-byte unchanged.
  const UNANCHORED_MAX = 1.5; // cap effective zoom-IN per un-anchored notch
  const ZOOM_EASE_TAU = 45; // ms — exp-smoothing constant for eased re-pins (~2 frames)
  // A re-pin lands INSTANTLY while the probe distance is within this ratio of
  // the current dist (no visible jump to smooth); outside it the correction is
  // a "big jump" and rides the chase.
  const REPIN_INSTANT_LO = 0.6,
    REPIN_INSTANT_HI = 1.6;
  // Eased zoom-in state: cam.dist glides toward distGoal while the residual
  // pivot delta tDelta drains, both at the same per-frame rate so the EYE moves
  // smoothly forward (target and dist stay coupled — no lurch). Advanced in
  // pump(); any non-zoom camera input finishes it (finishZoomChase).
  let zoomChase = null; // { distGoal, tDelta:[x,y,z], t } | null
  function finishZoomChase() {
    if (!zoomChase) return;
    nudgeTarget(zoomChase.tDelta);
    cam.dist = zoomChase.distGoal;
    zoomChase = null;
  }
  let centerProbeT = 0;
  const zoomAtCenter = (factor) => {
    const braked = brakeZoomIn(factor);
    if (braked === 1) return; // braked to a stop — keep detailOverride intact
    detailOverride = null; // §6 — a zoom hands detail back to auto-detail
    entryClampArm.disarm(); // #562 — a real interactive zoom cancels any pending arm
    // #489 — under ortho, "zoom" is the frustum half-height (orthoH), not
    // camera distance: an orthographic render is BY DEFINITION invariant to
    // eye distance, so every branch below (dolly, anchored eye-march) is
    // silently invisible — the reported "zoom doesn't work in Top/Side/Front,
    // works fine in Perspective". Scale orthoH by the same wall-braked factor
    // instead, center-anchored (cursor-anchoring, like the wheel handler's
    // probe below, is a reasonable follow-up — not required to fix "does
    // nothing at all").
    if (orthoH > 0) {
      orthoH = Math.max(ptMinDist(), orthoH * braked);
      bumpInteract();
      return;
    }
    if (!(braked < 1) || !formula) {
      // Zoom-OUT (or no formula): a plain dolly, never anchored or eased —
      // backing away must stay crisp and immediate (#464: zoom-out is instant).
      finishZoomChase();
      cam.zoom(braked, ptMinDist());
      bumpInteract();
      return;
    }
    const b = cam.basis();
    let anchor = null; // surface distance the eye should approach, or null (miss)
    // At/past the wall the ahead-probe must NOT re-pin: in the dust regime the
    // eye is always within microns of SOME grain, so a re-pin would teleport
    // the readout decades deeper in one event, and past the wall nothing the
    // probe anchors to is real anyway. The probe is a full CPU-DE march, so it
    // is throttled to one per 150 ms (#364/#464).
    const now = performance.now();
    if (now - centerProbeT >= 150 && wallHeadroom() > brakeStop()) {
      centerProbeT = now;
      const h = surfaceAhead(b);
      // A re-pin may only LAND above the wall stop (measured: 5.4e-4 → 3.6e-7
      // in a single burial re-pin at headroom 1.35 — #464's lurch at its worst).
      const landsAboveWall = (d) => wallHeadroomAt(d) > brakeStop();
      if (h != null && h > 0 && landsAboveWall(h)) {
        anchor = h;
      } else if (h == null || !(h > 0)) {
        // Deep zoom P4 burial recovery (#364): a fast zoom can outrun the
        // 150 ms throttle and carry the eye to within the probe's NEAR bound of
        // the surface, from where surfaceAhead's inside-guard returns null on
        // every later call and zoom degrades to a blind dolly INTO the wall.
        // One extra CPU-DE eval detects it — the "re-probe before a big jump"
        // reuse (#464): a surface closer than ~the near plane but still ahead
        // re-pins to the TRUE distance so the asymptotic approach resumes.
        const P = probeFrame(b);
        const dEye = P.de ? P.de(P.o[0], P.o[1], P.o[2]) : null;
        if (
          dEye != null &&
          dEye > 0 &&
          dEye <= cam.dist * TNEAR_K * 4 &&
          landsAboveWall(dEye)
        )
          anchor = dEye;
      }
    }
    if (anchor != null) {
      // Approach the surface point straight ahead. The re-pin delta
      // (roRel + fwd·anchor) moves the pivot onto the surface with the eye put;
      // the factor then dollies the eye a fraction of the way in — goal dist
      // anchor·braked. Delta is residual-space, f64-exact at its own scale (D6).
      const delta = [
        b.roRel[0] + b.fwd[0] * anchor,
        b.roRel[1] + b.fwd[1] * anchor,
        b.roRel[2] + b.fwd[2] * anchor,
      ];
      // Floor the goal at the wall too (not just the numeric tier floor): a
      // large factor when far from the wall (h ≥ START, so brakeZoomIn passed it
      // through) makes anchor·braked land PAST the wall, and the ease would
      // otherwise chase it there. Clamping here also keeps the chase's own goal
      // in agreement with cam.dist's hard clamp, so it settles instead of
      // sticking one clamp above an unreachable goal.
      const goalDist = Math.max(
        wallFloorDist(),
        Math.min(200, anchor * braked),
      );
      const corr = anchor / cam.dist; // how far the probe is from where we are
      if (!zoomChase && corr > REPIN_INSTANT_LO && corr < REPIN_INSTANT_HI) {
        // Small correction (the probe agrees with the current dist) → land it
        // now, exactly as before the ease existed: eye stays put, pivot rides
        // the surface, dist becomes anchor·braked.
        nudgeTarget(delta);
        cam.dist = goalDist;
      } else {
        // Big jump (free-fall recovery / dust regime), or a chase already in
        // flight → ease toward the anchored goal instead of snapping. tDelta is
        // the WHOLE remaining move measured from the current camera, so a fresh
        // probe simply replaces it.
        zoomChase = zoomChase || {
          distGoal: goalDist,
          tDelta: [0, 0, 0],
          t: now,
        };
        zoomChase.tDelta = delta;
        zoomChase.distGoal = goalDist;
      }
    } else {
      // Un-anchored: cap the per-notch step so a fast trackpad/pinch can't
      // free-fall between the throttled surface probes (#464 point 1).
      const cf = Math.max(braked, 1 / UNANCHORED_MAX);
      if (zoomChase)
        zoomChase.distGoal = Math.max(wallFloorDist(), zoomChase.distGoal * cf);
      else cam.dist = Math.max(ptMinDist(), cam.dist * cf);
    }
    bumpInteract();
  };
  // The world-space ray through a client pixel (the shader's ray generation,
  // CPU-side) + the basis it was built from — shared by double-click zoom and
  // the cursor-anchored wheel zoom (§3.2).
  const pixelRay = (clientX, clientY) => {
    const rect = canvas.getBoundingClientRect();
    const ndcX = (2 * (clientX - rect.left)) / (rect.width || 1) - 1;
    const ndcY = 1 - (2 * (clientY - rect.top)) / (rect.height || 1);
    const aspect = (rect.width || 1) / (rect.height || 1);
    const tanF = Math.tan(0.5 * cam.fov);
    const b = cam.basis();
    let rx =
      b.fwd[0] + ndcX * aspect * tanF * b.right[0] + ndcY * tanF * b.up[0];
    let ry =
      b.fwd[1] + ndcX * aspect * tanF * b.right[1] + ndcY * tanF * b.up[1];
    let rz =
      b.fwd[2] + ndcX * aspect * tanF * b.right[2] + ndcY * tanF * b.up[2];
    // TINY PLANET — the fourth copy of the stereographic map (WGSL, GLSL, CPU
    // are the others). This MUST exist for the same reason #441's ortho branch
    // does: double-click repin and the cursor-anchored wheel zoom build their
    // ray here, so leaving it perspective would silently probe a different
    // pixel than the one the user clicked — the wrong feature, no error.
    // Single origin (the eye), so roOfs stays zero.
    // 360° EQUIRECT — the same obligation, one arm earlier (the three
    // projections are exclusive, so order is cosmetic; equirect leads to keep
    // the wide maps together). lon = ndcX·π because the map reads
    // lon = wx·(π/aspect) with wx = ndcX·aspect — the aspect cancels here,
    // exactly as it does for the GL tier's constant.
    if (equirectOn) {
      const lon = ndcX * Math.PI,
        lat = (ndcY * Math.PI) / 2;
      const cl = Math.cos(lat),
        sl = Math.sin(lat);
      const a = cl * Math.sin(lon),
        f = cl * Math.cos(lon);
      const r = [
        a * b.right[0] + sl * b.up[0] + f * b.fwd[0],
        a * b.right[1] + sl * b.up[1] + f * b.fwd[1],
        a * b.right[2] + sl * b.up[2] + f * b.fwd[2],
      ];
      const rl = Math.hypot(r[0], r[1], r[2]) || 1;
      return {
        b,
        ray: [r[0] / rl, r[1] / rl, r[2] / rl],
        ro: b.eye.slice(),
        roOfs: [0, 0, 0],
      };
    }
    if (planetFov > 0) {
      const k = planetK();
      const pu = ndcX * aspect * k,
        pv = ndcY * k;
      const pq = pu * pu + pv * pv;
      const pInv = 1 / (1 + pq);
      const a = 2 * pu * pInv,
        c = 2 * pv * pInv,
        f = (1 - pq) * pInv;
      const r = [
        a * b.right[0] + c * b.up[0] + f * b.fwd[0],
        a * b.right[1] + c * b.up[1] + f * b.fwd[1],
        a * b.right[2] + c * b.up[2] + f * b.fwd[2],
      ];
      const rl = Math.hypot(r[0], r[1], r[2]) || 1;
      return {
        b,
        ray: [r[0] / rl, r[1] / rl, r[2] / rl],
        ro: b.eye.slice(),
        roOfs: [0, 0, 0],
      };
    }
    // #441 — under ortho every pixel has its OWN origin and a shared direction.
    // Callers must use `ro`, not b.eye: marching from the single eye would probe
    // screen-centre wherever the user actually clicked, silently.
    if (orthoH > 0) {
      const sxw = ndcX * aspect * orthoH,
        syw = ndcY * orthoH;
      const roOfs = [
        b.right[0] * sxw + b.up[0] * syw,
        b.right[1] * sxw + b.up[1] * syw,
        b.right[2] * sxw + b.up[2] * syw,
      ];
      const ro = [
        b.eye[0] + roOfs[0],
        b.eye[1] + roOfs[1],
        b.eye[2] + roOfs[2],
      ];
      // roOfs: the origin's offset FROM THE EYE — probe consumers add it to
      // probeFrame's origin so the march works in whichever space (absolute
      // or residual, plan D8) the depth calls for.
      return { b, ray: b.fwd.slice(), ro, roOfs };
    }
    const rl = Math.hypot(rx, ry, rz) || 1;
    return {
      b,
      ray: [rx / rl, ry / rl, rz / rl],
      ro: b.eye.slice(),
      roOfs: [0, 0, 0],
    };
  };
  // Probe the surface along a pixel's ray and re-pin the orbit pivot onto the
  // hit point (eye stays put: target = eye + ray·h ⇒ |eye−target| = h = dist).
  // Returns true on a hit. Double-click only — the off-axis repin ROTATES the
  // view onto the feature, which is that gesture's intent; wheel zoom must
  // stay seamless and uses the translate-along-ray anchor below instead.
  const repinToPixel = (clientX, clientY) => {
    const { b, ray, roOfs } = pixelRay(clientX, clientY);
    const P = probeFrame(b);
    const h = surfaceHitDist(
      P.de,
      // #441: the PER-PIXEL origin — probe-space eye + the pixel offset
      [P.o[0] + roOfs[0], P.o[1] + roOfs[1], P.o[2] + roOfs[2]],
      ray,
      cam.dist * TNEAR_K,
      cam.dist * (TFAR_K * 1.5),
    );
    if (h == null || h <= 0) return false;
    // exact re-pin: newTarget − target = roRel + pixel offset + ray·h
    nudgeTarget([
      b.roRel[0] + roOfs[0] + ray[0] * h,
      b.roRel[1] + roOfs[1] + ray[1] * h,
      b.roRel[2] + roOfs[2] + ray[2] * h,
    ]);
    cam.dist = h;
    return true;
  };
  // Double-click / double-tap to zoom toward the clicked POINT (map-style),
  // reusing the same surface probe but along the ray through the clicked pixel
  // instead of the centre. On a surface hit: recenter the orbit target on that
  // feature AND pull the eye `factor`× closer to it in one step. A miss (clicked
  // empty space) falls back to a plain centre zoom so the gesture never no-ops.
  const zoomToPixel = (clientX, clientY, factor) => {
    factor = brakeZoomIn(factor);
    if (factor === 1) return; // braked to a stop — see zoomAtCenter
    finishZoomChase(); // a double-click owns the pivot — end any eased zoom (#464)
    detailOverride = null; // §6 — see zoomAtCenter
    entryClampArm.disarm(); // #562 — see zoomAtCenter
    const before = cam.dist; // repin overwrites dist with the hit distance
    if (repinToPixel(clientX, clientY)) {
      // Pivot re-pinned on the clicked surface point; zoom by a FIXED factor of
      // the PRIOR distance (not h) — so every double-click is a predictable ~2×,
      // whether you clicked a near or far feature, and the pivot rides the
      // surface (like wheel zoom) so the eye can't cross into it.
      cam.dist = Math.max(ptMinDist(), before * factor);
      bumpInteract();
    } else {
      cam.zoom(factor, ptMinDist()); // clicked empty space → plain zoom, never a dead gesture
      bumpInteract();
    }
  };

  // ── Orbit / zoom / pinch gestures ─────────────────────────────────────────
  const ptrs = new Map();
  canvas.addEventListener("pointerdown", (e) => {
    ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY, t: e.timeStamp });
    glide = null; // grabbing the canvas stops a coast dead (§3.3)
    finishZoomChase(); // a new gesture (orbit/pan/pinch) ends any eased zoom (#464)
    if (ptrs.size === 1) {
      dragVel.reset();
      dragMode = null;
    }
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointerup", (e) => {
    ptrs.delete(e.pointerId);
    canvas.releasePointerCapture?.(e.pointerId);
    // Release of the LAST pointer after an orbit drag: coast if it was a flick
    // (§3.3). Pan/pinch drags and reduced-motion release dead, as today.
    if (ptrs.size === 0) {
      if (
        dragMode === "orbit" &&
        !cruise && // steering releases stop dead — the cruise owns the motion
        dragVel.speed() >= GLIDE_MIN_SPEED &&
        !reducedMotion()
      ) {
        const { vx, vy } = dragVel.velocity();
        glide = makeGlide(vx, vy);
        glideT = performance.now();
        clearTimeout(settleTimer); // pump owns quality until the glide ends
        scheduleDraw();
      }
      dragMode = null;
    }
  });
  // iOS/Safari fires pointercancel (NOT pointerup) when the system steals an
  // active touch — a second finger landing, an edge-swipe, a scroll or OS
  // gesture. Without handling it the pointer stays in `ptrs` and dragMode never
  // resets, so orbit/pan/pinch go dead until reload ("lost focus"). Treat it as a
  // hard release: drop the pointer, no coast (a cancel isn't a flick).
  const cancelPointer = (e) => {
    ptrs.delete(e.pointerId);
    canvas.releasePointerCapture?.(e.pointerId);
    if (ptrs.size === 0) {
      dragMode = null;
      glide = null;
      dragVel.reset();
    }
  };
  canvas.addEventListener("pointercancel", cancelPointer);
  // Screen px → world units in the view plane (2·dist·tan(fov/2) / height), so
  // a pan tracks the surface under the pointer regardless of zoom depth. Shared
  // by Shift+drag and the two-finger pan.
  const panByPixels = (dxPx, dyPx) => {
    finishZoomChase(); // a pan moves the pivot directly — end any eased zoom (#464)
    const rect = canvas.getBoundingClientRect();
    const wPerPxY = (2 * cam.dist * Math.tan(cam.fov / 2)) / (rect.height || 1);
    const wPerPxX = wPerPxY * ((rect.width || 1) / (rect.height || 1));
    cam.pan(-dxPx * wPerPxX, dyPx * wPerPxY);
  };
  canvas.addEventListener("pointermove", (e) => {
    if (!ptrs.has(e.pointerId)) return;
    if (ptrs.size >= 2) {
      // Two fingers = pan + zoom SIMULTANEOUSLY (§3.4, standard map behavior):
      // centroid translation pans the orbit target, pinch distance zooms. This
      // is the only pan touch has (Shift doesn't exist on phones).
      dragMode = "pinch";
      const [a0, b0] = [...ptrs.values()];
      ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY, t: e.timeStamp });
      const [a1, b1] = [...ptrs.values()];
      const g = twoFingerDelta(a0, b0, a1, b1);
      if (g.panX || g.panY) panByPixels(g.panX, g.panY);
      if (g.zoom !== 1) zoomAtCenter(g.zoom);
      else bumpInteract(); // pan-only move still needs the interactive redraw
      return;
    }
    const p = ptrs.get(e.pointerId);
    // Pan the orbit target (deep zoom §5 navigation) — Shift+drag, so it doesn't
    // collide with the default plain-drag orbit. #489 round 4: middle-button
    // drag (`e.buttons & 4`) is the other standard-3D-app pan trigger — check
    // it here too. `buttons` bit 4 is mouse-only (pen tip/eraser and touch
    // contact both report bit 1), so primary-button drag and touch/pen drags
    // are unaffected and still fall through to orbit below. Routing middle-
    // drag to pan (not orbit) also means it does NOT drop orthographic (#441
    // — only ORBIT drops ortho), which is the point: Top/Side/Front views can
    // now be panned with the middle button without losing the ortho projection.
    if (e.shiftKey || (e.buttons & 4) !== 0) {
      dragMode = "pan";
      panByPixels(e.clientX - p.x, e.clientY - p.y);
      ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY, t: e.timeStamp });
      bumpInteract();
      return;
    }
    // Orbit speed scales with zoom (dist): finer when zoomed in, never
    // sluggish. Halved while cruising (§4) — the drag is steering the nose.
    dragMode = "orbit";
    // #441 — reaching for ORBIT is asking for 3D space back, so an orbit drops
    // orthographic. Only orbit: pan, wheel and pinch are inspecting within the
    // projection you chose and keep it. (One-finger drag is orbit, so touch
    // always has this gesture to hand — no need to make pinch revert too.)
    if (orthoH > 0) {
      orthoH = 0;
      scheduleDraw();
    }
    // TINY PLANET is deliberately NOT dropped here — the one place it parts
    // company with ortho. Ortho is a snap-to-inspect mode you should never get
    // stuck in; the planet is a LOOK, and orbiting is how you spin it. The
    // pole rides camFwd, so a drag rotates the planet under you, which is the
    // gesture's whole point. (core/tinyplanet.test.mjs grep-gates this: the
    // orbit branch must clear orthoH and must NOT clear planetFov.)
    // 360° EQUIRECT is kept through an orbit for the same reason — the image
    // centre rides camFwd, so dragging IS looking around the panorama.
    // (core/equirect.test.mjs grep-gates it the same way.)
    const s =
      (cruise ? 0.2 : 0.4) * Math.max(0.4, Math.min(1.3, cam.dist / 18));
    const dx = (e.clientX - p.x) * s,
      dy = (e.clientY - p.y) * s;
    cam.orbit(dx, dy);
    dragVel.push(dx, dy, e.timeStamp - p.t); // release velocity for the glide (§3.3)
    ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY, t: e.timeStamp });
    bumpInteract();
  });
  // Wheel zoom (§3.1/§3.2): delta-proportional factor (trackpads and notched
  // wheels finally agree — see gestures.js), anchored on the CURSOR when
  // zooming in. NO-JUMP anchor: an off-centre pivot repin (à la double-click)
  // would translate the derived eye sideways on the first tick — the orbit eye
  // is target + u(yaw,pitch)·dist, so moving the pivot off the view axis with
  // fixed angles MOVES the eye. Instead, slide the EYE straight down the
  // cursor ray by δ = h·(1−factor) with orientation untouched, which in orbit
  // state is exactly:  target += ray·δ + u·dist·(1−factor);  dist ×= factor
  // (⇒ eye′ = eye + ray·δ — pure translation, seamless, and asymptotic: the
  // remaining ray distance is h·factor > 0, so the eye never crosses in).
  // Zoom OUT stays a plain dolly — backing away must never drift the pivot.
  // The probe is cached per gesture (events < 150 ms apart, cursor within
  // 8 px; h decremented by each δ, which stays exact along one ray) — CPU-DE
  // marches aren't free at trackpad event rates; a MISS is cached too, so
  // empty-space scrolling degrades to the centre probe without re-marching.
  let wheelProbe = null; // { t, x, y, ray, h } — cursor probe; h null = miss
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const factor = wheelZoomFactor(e.deltaY, e.deltaMode, rect.height || 800);
      // #489 — the cursor-anchored eye-march below is perspective-only math
      // (it slides the EYE down the cursor ray, which an ortho render can't
      // see); route ortho straight to zoomAtCenter's orthoH scaling instead
      // of probing for a surface hit it would just have to discard. Skips
      // the CPU-DE probe entirely under ortho, too — it was never going to
      // be used.
      if (orthoH > 0) {
        wheelProbe = null;
        zoomAtCenter(factor);
        return;
      }
      // TINY PLANET — GATED for the same reason, one step further on. The
      // anchored path's whole premise is "slide the EYE down the cursor ray
      // and the point under the cursor does not move", which holds only
      // because a perspective image is a central projection FROM that eye.
      // Under the stereographic map a translation is not a projective map of
      // the image, so the anchor visibly slides — worst at the frame edge,
      // where the ray points sideways or backwards and the "zoom" would strafe
      // the camera instead. So: plain centre dolly, which under this
      // projection is exactly right (getting closer IS how the planet grows),
      // and skip the CPU-DE surface probe that would only be discarded.
      if (planetFov > 0) {
        wheelProbe = null;
        zoomAtCenter(factor);
        return;
      }
      // 360° EQUIRECT — same fork, sharper reason. "Zoom" has NO projection
      // meaning here at all: the frame is always the whole sphere (there is
      // no FOV to crop, deliberately — a cropped pano would no longer be the
      // 360 photo the mode exists to save). So the wheel maps to the one
      // thing that does mean something: a plain centre DOLLY through the
      // world, which moves the viewpoint the panorama is taken from. The
      // cursor-anchored premise fails here even harder than under the planet
      // (half the frame's rays point behind the eye), so the CPU-DE probe is
      // skipped identically.
      if (equirectOn) {
        wheelProbe = null;
        zoomAtCenter(factor);
        return;
      }
      if (factor >= 1 || !formula) {
        wheelProbe = null;
        zoomAtCenter(factor);
        return;
      }
      // Wall stop, checked BEFORE the cursor probe: at the precision wall the
      // brake discards the zoom anyway, and the probe is a full CPU-DE march
      // per wheel event — at depth that march creeps through mush and stalls
      // the MAIN THREAD (the "whole machine sluggish" half of the 2026-07-31
      // report). No zoom ⇒ no probe ⇒ no cost.
      if (brakeZoomIn(factor) === 1) return;
      const now = performance.now();
      const fresh =
        wheelProbe &&
        now - wheelProbe.t < 150 &&
        Math.hypot(e.clientX - wheelProbe.x, e.clientY - wheelProbe.y) < 8;
      if (!fresh) {
        const { b, ray, roOfs } = pixelRay(e.clientX, e.clientY);
        const P = probeFrame(b);
        const h = surfaceHitDist(
          P.de,
          [P.o[0] + roOfs[0], P.o[1] + roOfs[1], P.o[2] + roOfs[2]], // #441 per-pixel origin
          ray,
          cam.dist * TNEAR_K,
          cam.dist * (TFAR_K * 1.5),
        );
        wheelProbe = {
          t: now,
          x: e.clientX,
          y: e.clientY,
          ray,
          h: h != null && h > 0 ? h : null,
        };
      } else {
        wheelProbe.t = now; // sliding window: a continuous scroll keeps the anchor
      }
      if (wheelProbe.h != null) {
        // The cursor found the surface — hand off from any eased center chase
        // (from a prior miss streak) to this seamless per-notch slide (#464).
        finishZoomChase();
        detailOverride = null; // §6 — a zoom hands detail back to auto-detail
        entryClampArm.disarm(); // #562 — see zoomAtCenter
        const k = 1 - factor;
        const delta = wheelProbe.h * k;
        const b = cam.basis();
        const back = cam.dist * k;
        // already delta-form — exact through the BigInt target (D6)
        nudgeTarget([
          wheelProbe.ray[0] * delta - b.fwd[0] * back,
          wheelProbe.ray[1] * delta - b.fwd[1] * back,
          wheelProbe.ray[2] * delta - b.fwd[2] * back,
        ]);
        cam.dist = Math.max(ptMinDist(), cam.dist * factor);
        wheelProbe.h -= delta; // the eye advanced δ along the ray — keep it exact
        bumpInteract();
      } else {
        zoomAtCenter(factor); // cursor over empty space → centre-probe zoom
      }
    },
    { passive: false },
  );
  // Double-click to zoom toward the clicked point (~2× per double-click). Alt/⌥
  // double-click zooms back OUT around the same point, so it's a reversible probe.
  canvas.addEventListener("dblclick", (e) => {
    e.preventDefault();
    zoomToPixel(e.clientX, e.clientY, e.altKey ? 2.0 : 0.5);
  });
  // Resize rides the interactive tier: a live window-drag fires resize per
  // event, and each size change also reallocates the HDR/accum textures — at
  // settled quality that's a full-cost frame per tick. bumpInteract renders
  // them cheap and settles to full 200 ms after the last one.
  window.addEventListener("resize", bumpInteract);
  // App-switch / tab-hide hardening (iPad field report: an out-of-bounds zoom
  // "when switching out or swipe"). Drop ALL in-flight gesture + momentum state
  // the instant we go hidden, so a resume can't replay a stale delta as one
  // oversized step: a pinch computed against pre-hide pointer positions, a flick
  // glide, a hold-to-fly cruise, or an eased zoom-chase carrying a stale goal.
  // (The per-step dt clamps in pump and the dist wall clamp are the deeper
  // backstops; this keeps the gesture layer itself from ever seeing the gap.)
  // ownerDocument, not a bare `document`, so core stays DOM-import-clean.
  canvas.ownerDocument?.addEventListener("visibilitychange", () => {
    if (!canvas.ownerDocument.hidden) return;
    glide = null;
    cruise = null;
    zoomChase = null;
    dragMode = null;
    wheelProbe = null;
    dragVel.reset();
    ptrs.clear();
  });

  // #551 — the SHAPE a camera push is judged against. Op VALUES are
  // deliberately absent: a param-morphing flight moves them every frame and
  // that is a continuous change (the reference orbit keys on values itself, in
  // ptOpsSig, and rebuilds when they move). What must force a retarget is a
  // different shape — another preset, an op added/removed/muted, a scene or
  // hybrid — because that is when "auto-detail from its base" means a
  // different base.
  function deStructSig(f) {
    if (!f) return "";
    return JSON.stringify([
      !!f.objects,
      !!f.hybrid,
      !!f.addC,
      !!f.julia,
      f.deOption ?? 0,
      (f.ops ?? []).map((o) => [o.key, o.enabled === false ? 0 : 1]),
    ]);
  }
  let camPushSig = null; // the shape the LAST push was judged against

  function frameTo(c) {
    if (!c) return;
    zoomChase = null; // a camera load snaps — abandon any eased zoom (#464)
    // #463 — a camera load SNAPS to exactly what `c` says; a coast left over
    // from an orbit-flick released just before the load must not still be
    // live to walk it back off that pose on the next pump() tick. Without
    // this, a tesselava Top/Front/Side snap released mid-coast writes
    // pitch=90 here and then immediately drifts (cam.orbit's ±89° clamp is
    // why it lands at 89, one tick later) — "the button only works every
    // other click" from the outside. pointerdown already nulls glide the
    // same way for the equivalent case (grabbing the canvas stops a coast
    // dead, just above); a programmatic load deserves the same guarantee.
    glide = null;
    // #709 — screen every numeric field for finite (makeCamera does the same
    // at construction, but frameTo writes cam raw): a crafted/corrupt share
    // link's VIEW words otherwise land a NaN target (permanently black render
    // — the wall-floor math and every ray go NaN) or throw mid-load from
    // fxFromF64 on a non-finite targetLo, leaving the load half-applied.
    const fin = (v, d) => (Number.isFinite(v) ? v : d);
    // #551 — classify BEFORE touching cam: the question is about the step FROM
    // where we are TO where `c` asks us to be. A continuation of the same shape
    // and the same view keeps the descent state; anything else is a retarget
    // and resets it exactly as it always did.
    const sig = deStructSig(formula);
    const cont =
      camPushSig === sig &&
      isContinuousPush(
        { dist: cam.dist, fovDeg: cam.fov / D2R, target: cam.target },
        c,
      );
    camPushSig = sig;
    // #562 — consume the arm on THIS call regardless of how it classifies: it
    // was set by the setFormula that immediately precedes every load's first
    // frameTo, so this is that call whether it lands as a retarget (the usual
    // case — a new shape) or, rarely, as a continuation (isContinuousPush can
    // still say yes for two same-shaped formulas). One-shot by construction —
    // leaving it armed past this call would risk it wrongly surviving into a
    // LATER, unrelated retarget.
    const clampSurvives = entryClampArm.consumeSurvives();
    // §6 — fresh camera/formula → auto-detail from its base. EXCEPT: #562 — if
    // setFormula just armed the #476 entry clamp for THIS load, this retarget
    // IS that load's own frameTo, and nulling here is what silently killed the
    // clamp before a single frame rendered. Preserve it exactly this once; a
    // later, unrelated retarget finds the arm already consumed and resets
    // normally, same as always.
    if (!cont && !clampSurvives) detailOverride = null;
    cam.yaw = fin(c.yawDeg, 35) * D2R;
    cam.pitch = fin(c.pitchDeg, 22) * D2R;
    cam.dist = fin(c.dist, 24);
    cam.fov = fin(c.fovDeg, 42) * D2R;
    const nextT = Array.isArray(c.target)
      ? [0, 1, 2].map((i) => fin(c.target[i], 0))
      : [0, 0, 0];
    if (cont) {
      // A continuation moves the pivot through nudgeTarget — the sanctioned
      // residual-space path (D6), f64-exact at its own scale — so the exact
      // target survives the step instead of being rebased, and ptTfxGen bumps
      // ONLY when the pivot actually moved. A step that does not move the pivot
      // at all (a dolly, an orbit, a fov change — the shape of every deep-zoom
      // flythrough) therefore leaves the reference orbit valid, and the frame
      // reuses it. That reuse is the whole of #551.
      const d = [
        nextT[0] - cam.target[0],
        nextT[1] - cam.target[1],
        nextT[2] - cam.target[2],
      ];
      if (d[0] || d[1] || d[2]) nudgeTarget(d);
      return;
    }
    // Pan target (§5) — absent on every existing saved camera, so defaults to
    // the origin (today's implicit behavior, unchanged for all current presets).
    cam.target = nextT;
    // TAG.VIEW v2 (PR-4/D6): sub-f64 target words from a deep share — seed
    // the exact target so the descent resumes from the link's true point.
    if (Array.isArray(c.targetLo)) {
      ptTfx = cam.target.map(
        (hi, i) =>
          fxFromF64(hi) +
          fxFromF64(fin(c.targetLo[i], 0)) + // #709 — fxFromF64 throws on NaN
          fxFromF64(fin(c.targetLo2?.[i], 0)),
      );
      ptMirror = cam.target.slice();
      ptTfxGen++;
    } else {
      ptTfx = null; // v1/preset camera: rebase lazily from cam.target
      ptMirror = null;
    }
    // #709 — re-clamp dist now that the target has landed. The write above
    // ran while cam.target still held the PREVIOUS view's target, and the
    // dist accessor's wall floor (wallFloorDist → zoomHeadroom) carries a
    // max(|target|, 1) orbit term for the df64/f32 classes — so a deep share
    // opened from a panned session was floored ~|oldT|× too shallow (depth
    // not restored) or admitted past its own wall (quantization mush until
    // the next zoom re-clamped). The floor law is dist-invariant
    // (dist·brakeStop/headroom(dist) — see wallFloorDist), so re-writing the
    // raw value here re-clamps against the NEW orbit scale exactly.
    cam.dist = fin(c.dist, 24);
    ptOrbitKey = ""; // any restored camera invalidates the reference orbit
  }
  const camObj = () => {
    const o = {
      yawDeg: cam.yaw / D2R,
      pitchDeg: cam.pitch / D2R,
      dist: cam.dist,
      fovDeg: cam.fov / D2R,
      target: cam.target.slice(),
    };
    // D6: surface the sub-f64 words when the exact target holds more than
    // the f64 mirror (a re-pin below ~×10¹⁶) — TAG.VIEW v2 carries them.
    if (ptTfx) {
      const lo = [0, 1, 2].map((i) =>
        fxToF64(ptTfx[i] - fxFromF64(cam.target[i])),
      );
      if (lo.some((v) => v !== 0)) {
        o.targetLo = lo;
        o.targetLo2 = [0, 1, 2].map((i) =>
          fxToF64(ptTfx[i] - fxFromF64(cam.target[i]) - fxFromF64(lo[i])),
        );
      }
    }
    return o;
  };

  // Splice opts.metadata into a PNG blob (see pngmeta.js) if present, else
  // return it untouched. Shared by stillBlob's normal + alpha (#509) paths so
  // the embed step stays byte-identical between them.
  async function embedMetaIfAny(blob, metadata) {
    if (!metadata || !metadata.length) return blob;
    const bytes = embedChunks(
      new Uint8Array(await blob.arrayBuffer()),
      metadata,
    );
    return new Blob([bytes], { type: "image/png" });
  }

  // #509 (follow-up to #428/#482): the plain single-frame Save's transparent-
  // background path. stillBlob's normal path reads back the PRESENTED WebGPU
  // canvas (canvas.toBlob), but that canvas is configured alphaMode:"opaque"
  // (createRenderer) — the swap-chain forces full opacity on present no matter
  // what the shader writes, so real alpha can never survive that readback.
  // renderToImage is the SAME offscreen mechanism #428/#482 already use for the
  // flythrough's transparent PNG frames (an owned texture, copied back
  // directly — never touches the swap-chain), so this reuses it wholesale
  // instead of teaching the banded/presented-canvas pipeline a second exit.
  // One consequence: no watchdog banding here (#460's fix is presented-canvas-
  // specific) — same tradeoff the flythrough's per-frame alpha export already
  // ships with, not a new risk this feature introduces.
  async function stillBlobAlpha(W, H, opts) {
    // bakeDOF mirrors the normal path's DOF gate (see the comment above
    // STILL_SAMPLES below): a heavy formula that never converges DOF on
    // screen must not bake lens-jittered blur into its transparent still.
    const bakeDOF = accumCap() > 0;
    const STILL_SAMPLES = exportSampleCount({
      heavy: !bakeDOF,
      mode: opts.aaMode || "adaptive",
    });
    writeFrame(
      formula,
      stillQualityParams(formula, (cam && cam.dist) || REF_DIST),
      [W, H],
    );
    // Single offscreen render, no banding — see the tradeoff note above.
    opts.onStart && opts.onStart({ w: W, h: H, bands: 1 });
    const imgData = await renderer.renderToImage(
      W,
      H,
      STILL_SAMPLES,
      true,
      bakeDOF,
    );
    opts.onProgress && opts.onProgress(1);
    const cv = document.createElement("canvas");
    cv.width = W;
    cv.height = H;
    cv.getContext("2d").putImageData(imgData, 0, 0);
    const blob = await new Promise((res) => cv.toBlob(res, "image/png"));
    if (!blob) throw new Error("canvas capture returned null");
    return embedMetaIfAny(blob, opts.metadata);
  }

  // #906 — the LAYERED still: the plain opaque Save's render, delivered to an
  // app-side compositor as two raw readbacks before the PNG encode —
  //   shape  the frame with the shader's hit/miss alpha kept (#428: 0 on a
  //          sky miss, the sky's own colour still under it);
  //   sky    the SAME frame marched with ZERO steps — the loop never runs,
  //          `hit` stays false, lastD stays 1e9 so the soft-hit clause cannot
  //          fire, every ray takes the miss path — so the readback is the
  //          background AS THE SHAPE WOULD HAVE OCCLUDED IT: stars, band,
  //          aurora, image world, fog in-scatter, the same jitter sequence,
  //          the same post pass. Opaque.
  // The symmetry fold stamps the folded shape over the unfolded sky with
  // these (app/src/mandala.ts foldOverSky).
  //
  // WHY NOT stillBlobAlpha's renderToImage (review round 2): that path is
  // unbanded — 24 full-frame marches in one go, no fence between them — and
  // gives up the watchdog protection #212/#460 built into the opaque Save. A
  // fold + starfield is a common look, not an opt-in, so it must not be the
  // path a heavy 4096² save takes. This renders exactly the way the opaque
  // still does — accumulateStill: settleBands() scissored strips, one fenced
  // submit per band, a rAF between — into an OWNED texture (the tiled
  // export's createTileTarget: nothing presents it, so it keeps real alpha
  // and nothing recycles it), and reads that back. No renderer change: the
  // target + read are the tiled export's, the loop is the still's. BOTH
  // layers run the same settleBands() count (review round 3): the sky
  // layer's march is a no-op, but its per-ray sky shading is not — an aurora
  // or a nebula at 4096² is real GPU time per dispatch, and one unbanded
  // 4096² dispatch of it is exactly what #212/#460 banded the still for.
  //
  // The transparent export (#509, opts.alpha) keeps stillBlobAlpha above,
  // byte-identical; only a caller that composes lands here.
  async function stillBlobLayered(W, H, opts) {
    const tok = await acquireRenderExclusive("still-layered"); // #710
    const prevW = canvas.width,
      prevH = canvas.height;
    const big = W * H > prevW * prevH;
    let target = null;
    try {
      if (big) {
        const n = renderer.releaseBundles?.();
        if (n) noteDiag("still-release-bundles", { why: "before-layered", n, w: W, h: H });
      }
      // The canvas is sized to the export (as the opaque still does): the
      // banded march renders into the HDR at the CANVAS size, the resolve
      // into the target at ITS size, and the two must agree; and it is what
      // makes settleBands()/predictFullMs key off the export pixel count.
      canvas.width = W;
      canvas.height = H;
      const q = stillQualityParams(formula, (cam && cam.dist) || REF_DIST);
      // Frozen for both layers (the opaque still's own DOF / sample gates).
      const bakeDOF = accumCap() > 0;
      const STILL_SAMPLES = exportSampleCount({
        heavy: !bakeDOF,
        mode: opts.aaMode || "adaptive",
      });
      const bands = renderer.drawMarchBand ? settleBands() : 1;
      opts.onStart && opts.onStart({ w: W, h: H, bands });
      target = renderer.createTileTarget(W, H);
      // Progress: the sky layer is a small fixed share up front (its march is
      // a no-op, so its wall time is the sky shading alone), the shape the rest.
      const SKY_SHARE = 0.1;
      let fenceFailed = false;
      const errsBefore = uncapturedErrors;
      const { shape, sky, skyBlank, shapeBlank } = await stillLayers({
        q,
        W,
        H,
        march: async (qq, layer) => {
          writeFrame(formula, qq, [W, H]);
          const skyLayer = layer === "sky";
          const total = STILL_SAMPLES * bands;
          let done = 0;
          await accumulateStill({
            bakeDOF,
            samples: STILL_SAMPLES,
            bands, // both layers: the sky's shading is banded too (header)
            target,
            onFence: (ok) => {
              if (!ok) fenceFailed = true;
            },
            onUnit: () => {
              done++;
              const f = done / total;
              opts.onProgress &&
                opts.onProgress(
                  skyLayer ? f * SKY_SHARE : SKY_SHARE + f * (1 - SKY_SHARE),
                );
            },
          });
        },
        read: (wantAlpha) => target.read(0, 0, W, H, wantAlpha),
      });
      opts.onProgress && opts.onProgress(1);
      // The opaque still's blank / dead-device verdict, on BOTH readbacks: an
      // all-zero opaque sky read is the never-rendered signature, and an
      // all-zero shape read means the shape pass wrote nothing — under alpha
      // 0 it carries the sky's own colour, so it is only ever all-zero when
      // the sky read is too (a pure black sky, which hasStillSky never
      // selects) or when the pass never resolved.
      if (deviceLost || skyBlank || shapeBlank) {
        const why = deviceLost
          ? "the WebGPU device was lost mid-render (most likely out of GPU memory at this size)"
          : fenceFailed
            ? "the GPU watchdog killed the render (too heavy at this size)"
            : uncapturedErrors > errsBefore
              ? "a WebGPU error dropped the render"
              : "the GPU produced no pixels";
        noteDiag("still-failed", {
          what: "layered",
          w: W,
          h: H,
          deviceLost,
          fenceFailed,
          skyBlank,
          shapeBlank,
          uncaptured: uncapturedErrors - errsBefore,
        });
        throw new Error(
          `Export at ${W}×${H} failed: ${why} — try a smaller export size`,
        );
      }
      // opts.compose(shape, sky): an opaque app-side compositor over the two
      // raw readbacks, BEFORE the encode (composeStill, top of this file, has
      // the contract). Core stays view-agnostic — the hook is as opaque as
      // downloadStill's postRender. A failed compose encodes the raw shape
      // readback, which the app's hook has already forced opaque.
      const src = await composeStill(shape, sky, opts.compose, (e) =>
        noteDiag("still-compose-failed", { w: W, h: H, msg: String(e) }),
      );
      let blob;
      if (typeof src.toBlob === "function") {
        blob = await new Promise((res) => src.toBlob(res, "image/png"));
      } else if (typeof src.convertToBlob === "function") {
        blob = await src.convertToBlob({ type: "image/png" });
      } else {
        const cv = document.createElement("canvas");
        cv.width = src.width;
        cv.height = src.height;
        cv.getContext("2d").putImageData(src, 0, 0);
        blob = await new Promise((res) => cv.toBlob(res, "image/png"));
      }
      if (!blob) throw new Error("canvas capture returned null");
      return embedMetaIfAny(blob, opts.metadata);
    } finally {
      target && target.destroy();
      canvas.width = prevW;
      canvas.height = prevH;
      if (big) {
        const n = renderer.releaseBundles?.();
        if (n) noteDiag("still-release-bundles", { why: "after-layered", n, w: W, h: H });
      }
      releaseRenderToken(tok); // #710 — releases only our own hold
      scheduleDraw();
    }
  }

  // The banded, fenced export accumulation loop — ONE copy, shared by stillBlob
  // and the dev-only tile probe below. Assumes the canvas is already sized and
  // writeFrame() has run; leaves the pixels in the canvas for the caller to read
  // back. `bands` comes from settleBands() AFTER the resize, so it keys off the
  // export pixel count.
  //
  // Extracted verbatim (#212/#460 behaviour preserved to the letter): a rAF
  // between every band so the compositor keeps a slot, one fence per submit, and
  // the deliberate discarding of the fence result — on a watchdog kill the
  // export keeps going and captures whatever rendered, unlike the live settle
  // loop which aborts. (TILED_EXPORT §2.6 makes surfacing that a PR-2
  // requirement; PR-1 changes nothing about it.)
  // `target` (PR-2): resolve into a caller-owned offscreen texture instead of
  // the swap chain — the tiled export's readback (renderer.createTileTarget).
  // `onFence(ok)` (PR-2): the fence booleans this loop otherwise DISCARDS. At
  // one tile a watchdog kill degrades the whole image and the user sees it; at
  // 80 tiles it degrades one rectangle of a print plate, which is both likelier
  // and far easier to miss (TILED_EXPORT §2.6). The boolean already exists;
  // handing it to the caller costs nothing and the default stays "ignore".
  // `signal`: polled where the loop already yields, so a cancel lands within
  // one band rather than one export.
  async function accumulateStill({
    bakeDOF,
    samples,
    bands,
    onUnit,
    target,
    onFence,
    signal,
  }) {
    // `exact` (#908): an export never draws through the live path's stand-in
    // — a cold variant here (a prediction gap at save time, or export features
    // the live frame never used) would otherwise bake a feature-less PNG or a
    // plate whose tiles mix two shaders. The exact variant is awaited ASYNC
    // first (ensureMarchWarm — the same serial warm queue the pump uses, so
    // the tab never blocks on it either), and the draws then pass `exact` so
    // a residual miss takes the sync build, exactly as before #908.
    const resolveAccum = (o) =>
      renderer.drawAccum({ ...o, exact: true, ...(target && { target }) });
    const fence = async (where) => {
      const ok = await fencedSettle(where);
      onFence && onFence(ok, where);
      return ok;
    };
    if (renderer.drawAccum) {
      const warm = renderer.ensureMarchWarm?.();
      if (warm) {
        await warm;
        throwIfAborted(signal);
      }
      for (let s = 0; s < samples; s++) {
        const first = s === 0;
        const [jx, jy] = first ? [0, 0] : r2jitter(s);
        const [lx, ly] = first || !bakeDOF ? [0, 0] : lensSample(s);
        renderer.writeJitter(jx, jy, first ? 1 : 1 / (s + 1), lx, ly);
        if (bands > 1) {
          for (let i = 0; i < bands; i++) {
            // Yield a rAF between every band (across samples too): the fence
            // alone runs in a microtask and never hands the compositor a slot.
            if (i || s) await new Promise((r) => requestAnimationFrame(r));
            throwIfAborted(signal);
            renderer.drawMarchBand(i, bands, { exact: true });
            await fence("export-band");
            onUnit && onUnit();
          }
          resolveAccum({ skipMarch: true });
          await fence("export-composite");
        } else {
          resolveAccum();
          onUnit && onUnit();
        }
      }
      renderer.writeJitter(0, 0, 0, 0, 0);
      // bands>1 fenced every submit already. bands==1 submitted all 24
      // dispatches unfenced (the original light-save fast path) → one settle
      // before the pixels are readable. Watchdog-safe (#460): a hung fence
      // would never reach the finally that restores canvas size / releases
      // `busy`; on timeout fall through and capture what rendered.
      if (bands === 1) await fence("export");
    } else {
      renderer.draw();
      await fence("export");
    }
  }

  // Render the current view to a high-res PNG Blob (engine side of PNG export;
  // turning it into a download is the app's job). Returns null when there's
  // nothing to render (no GPU / no formula); a failed canvas capture throws
  // (the caller restores nothing — the finally here does). opts.metadata: PNG
  // text chunks (see pngmeta.js) spliced in so the saved image carries the
  // formula/share-URL and can re-open (docs/design/PNG_METADATA.md).
  async function stillBlob(opts = {}) {
    if (!hasGPU || !formula) return null;
    const rect = canvas.getBoundingClientRect();
    // Dimensions come from renderpolicy.resolveStillDims (pure, node-tested):
    //   • opts.{width,height} (the EXPORT size picker) — an explicit override,
    //     BOTH required together, each clamped INDEPENDENTLY to 4096 (so a
    //     4096×4096 square is legal), giving deterministic output sizes that
    //     don't inherit the viewport's shape.
    //   • no override — the legacy path: render at the SAME device resolution
    //     the settled screen uses (dpr, capped — see sizeCanvas/qualityParams),
    //     not a fixed 900px, so the saved PNG stays as crisp as the on-screen
    //     Retina/2x canvas ("saved == what you see"). The 4096 LONG-edge clamp
    //     bounds render time / PNG size on huge/5K displays, where dpr*rect
    //     would otherwise demand a slow 24-sample accumulate at an enormous
    //     pixel count for no visible benefit. This branch is byte-identical to
    //     before the picker existed.
    const dpr = Math.min(window.devicePixelRatio || 1, DPR_CAP);
    const { W, H } = resolveStillDims({
      width: opts.width,
      height: opts.height,
      rectW: rect.width,
      rectH: rect.height,
      dpr,
    });
    // #509: transparent-background export never touches the presented canvas
    // (renderToImage owns its own offscreen texture at W×H) — an entirely
    // separate path, so the normal branch below stays byte-for-byte unchanged
    // when opts.alpha is falsy or the tier can't support it (WebGL2 exposes no
    // renderToImage-with-real-alpha; see stillBlobAlpha's header comment).
    // A save LARGER than the live canvas drops the cached live-size HDR/accum
    // bundle first and the export-size one after (renderer.releaseBundles —
    // its header has the numbers): peak GPU memory becomes export-size only,
    // and nothing export-sized outlives the save. Keyed on pixel count, not
    // device class: a viewport-size save stays byte-for-byte the old path,
    // and the cost on a fast machine is one live-size reallocation on the
    // next settle. The alpha path allocates its own W×H pair inside
    // renderToImage, so it wants the same room.
    const biggerThanLive = (prevW, prevH) => W * H > prevW * prevH;
    const trimBundles = (why) => {
      const n = renderer.releaseBundles?.();
      if (n) noteDiag("still-release-bundles", { why, n, w: W, h: H });
    };
    if (opts.alpha && renderer.renderToImage) {
      // #710 — real acquisition: waits out an in-flight pump frame (the old
      // boolean stomp let that frame's release unlock this export), and
      // refuses if another export owns the renderer.
      const tok = await acquireRenderExclusive("still-alpha");
      const big = biggerThanLive(canvas.width, canvas.height);
      try {
        if (big) trimBundles("before-alpha");
        return await stillBlobAlpha(W, H, opts);
      } finally {
        releaseRenderToken(tok);
        scheduleDraw();
      }
    }
    // #906 — a compositor without the transparent export: the layered still
    // (its header has the why). WebGPU only (createTileTarget); any other
    // tier falls through to the opaque still and the app's Blob-level fold.
    if (
      !opts.alpha &&
      typeof opts.compose === "function" &&
      renderer.createTileTarget &&
      renderer.drawAccum
    ) {
      return await stillBlobLayered(W, H, opts);
    }
    const tok = await acquireRenderExclusive("still"); // #710 — see above
    // Canvas size snapshot AFTER the acquire: a draining pump frame may still
    // resize (sizeCanvas) before it releases, and restoring a pre-drain
    // snapshot would leave the live canvas at a stale scale.
    const prevW = canvas.width,
      prevH = canvas.height;
    const big = biggerThanLive(prevW, prevH);
    try {
      if (big) trimBundles("before");
      canvas.width = W;
      canvas.height = H;
      // Derive the WHOLE march budget from the SETTLED policy (renderpolicy
      // stillQualityParams — steps, eps AND deScale), so the saved PNG marches
      // at the live settled view's EXACT quality ("saved == what you see").
      // The old fixed 220 steps starved loose-DE/approx/unbounded formulas
      // (darker/grainier report); a hand-picked tighter eps (0.0006 vs the
      // settled 0.001) then eroded the silhouette of the deApprox bounded TPMS
      // leaves — see stillQualityParams for the full #281/#282/#283 write-up.
      writeFrame(
        formula,
        stillQualityParams(formula, (cam && cam.dist) || REF_DIST),
        [W, H],
      );
      // P2: PNG stills accumulate 24 jittered samples (offline-grade AA) when
      // the renderer supports it; the GL tier keeps the single-sample draw.
      //
      // DOF (the per-sample lens offsets) is GATED on whether the on-screen
      // SETTLED view actually shows depth-of-field, so "saved PNG == what you
      // see on screen". The live view only converges DOF through the pump's
      // accumulation loop (each accum sample carries lensSample(accumN)), and
      // that loop runs at most accumCap() samples — which is 0 for a heavy
      // formula (lastFullMs ≥ 100 ms; a loose-DE deep-zoom frame is seconds).
      // Such a frame therefore settles on screen to the lens-CENTERED base
      // frame (writeJitter(0,0,1,0,0) in the banded/base path) — crisp, no
      // bokeh. The still USED to bake all 24 lens-jittered samples regardless,
      // so its foreground blurred into DOF blobs the screen never showed (the
      // "saved PNG is blurry" report — NOT the earlier resolution bug). So:
      //   • accumCap() > 0  (light enough that the live view converges DOF)
      //       → keep the lens offsets; the still shows the same bokeh, better
      //         converged. Matches a light formula's on-screen DOF.
      //   • accumCap() == 0 (heavy → live view never accumulates DOF)
      //       → render lens-CENTERED (lens offsets dropped); the 24 samples are
      //         pure sub-pixel AA (r2jitter kept) so the still stays crisp AND
      //         high-AA, matching the on-screen settled frame.
      // accumCap() is read from the last on-screen settled measurement, so it is
      // exactly the live view's own DOF-accumulate decision, not a re-derivation.
      const bakeDOF = accumCap() > 0;
      // Export AA sample count (#save-latency) — renderpolicy owns the decision;
      // `heavy` is the SAME accumCap()==0 signal `bakeDOF` reads, so an adaptive
      // heavy save takes fewer samples (~3× faster) AND those samples are already
      // lens-centered (bakeDOF false) — pure AA, no shape/DOF change. The mode
      // comes in via opts.aaMode (default 'adaptive'), so core stays pref-agnostic.
      const STILL_SAMPLES = exportSampleCount({
        heavy: !bakeDOF,
        mode: opts.aaMode || "adaptive",
      });
      // Banded export (#212 pattern, extended to the still). The 24-sample
      // accumulate is 24 FULL-frame marches; at export resolution each is a
      // multi-second single GPU dispatch, and 24 of them back-to-back with one
      // trailing fence starved Chrome's compositor for the WHOLE save (the
      // "frozen export" report) AND, on a heavy formula, blew the single export
      // fence past its watchdog timeout (~4×predictFullMs) so the save fell
      // through to toBlob mid-render and captured a PARTIAL accumulate (#460).
      // Reuse the live settled path's banding: split EACH sample's march into
      // settleBands() scissored strips (drawMarchBand), one fenced submit per
      // band with a rAF between, then resolve that sample with
      // drawAccum({skipMarch:true}). This is PIXEL-IDENTICAL to the unbanded
      // drawAccum() per sample — the bands are scissored regions of the SAME
      // march pass into the SAME HDR, the skipMarch resolve runs the identical
      // accum/bloom/post, and the accum ping-pong flips exactly once per sample
      // as before — but no single dispatch exceeds one band, so the UI stays
      // alive and each small fence clears the watchdog comfortably. canvas is
      // already W×H, so settleBands()/predictFullMs key off the EXPORT pixel
      // count: light/small saves get bands==1 (the original fast path, kept
      // byte-for-byte) and only heavy/large saves band.
      const exportBands = renderer.drawMarchBand ? settleBands() : 1;
      opts.onStart && opts.onStart({ w: W, h: H, bands: exportBands });
      const totalUnits = STILL_SAMPLES * exportBands;
      let unitsDone = 0;
      // The beta "save produced a black PNG" report (2026-09-07, a low-end
      // tablet, 2800×1575 fine / 2809×1580 black): this path renders into the
      // LIVE canvas, a resize discards its backing store, and toBlob encodes
      // whatever is there — so when the device died (or a watchdog kill /
      // validation error dropped every pass) mid-render, the file was a valid
      // PNG of an unpresented canvas and the app toasted "Saved". The tiled
      // path already refuses an all-zero tile (renderer.js createTileTarget);
      // this is the ≤4096 path's equivalent. Signals gathered here, verdict
      // after the capture below.
      let fenceFailed = false;
      const errsBefore = uncapturedErrors;
      await accumulateStill({
        bakeDOF,
        samples: STILL_SAMPLES,
        bands: exportBands,
        onUnit: () => {
          unitsDone++;
          opts.onProgress && opts.onProgress(unitsDone / totalUnits);
        },
        onFence: (ok) => {
          if (!ok) fenceFailed = true;
        },
      });
      opts.onProgress && opts.onProgress(1);
      const failStill = (what) => {
        const why = deviceLost
          ? "the WebGPU device was lost mid-render (most likely out of GPU memory at this size)"
          : fenceFailed
            ? "the GPU watchdog killed the render (too heavy at this size)"
            : uncapturedErrors > errsBefore
              ? "a WebGPU error dropped the render"
              : "the GPU produced no pixels";
        noteDiag("still-failed", {
          what,
          w: W,
          h: H,
          deviceLost,
          fenceFailed,
          uncaptured: uncapturedErrors - errsBefore,
        });
        return new Error(
          `Export at ${W}×${H} ${what}: ${why} — try a smaller export size`,
        );
      };
      if (deviceLost) throw failStill("failed");
      let blob = await new Promise((res) => canvas.toBlob(res, "image/png"));
      if (!blob) throw new Error("canvas capture returned null");
      if (deviceLost) throw failStill("failed");
      // Blank verdict on the ENCODED capture — decode the blob back and sample
      // that, not the canvas: the file is what the user gets, and a 2D
      // drawImage of the live WebGPU canvas at this point reads all-zero on
      // Chrome/Metal even when the blob is a perfect picture (measured — it
      // would have refused every healthy save). All-zero, alpha included, is the
      // never-presented signature and always a failure; opaque uniform black
      // is refused only alongside a GPU signal, so a deliberately empty black
      // view still saves. A failed decode/sample (null) never blocks a save.
      const blank = await sampleBlankBlob(blob);
      if (
        blank &&
        (blank.allZero ||
          (blank.black &&
            (deviceLost || fenceFailed || uncapturedErrors > errsBefore)))
      )
        throw failStill("came back blank");
      if (opts.metadata && opts.metadata.length) {
        const bytes = embedChunks(
          new Uint8Array(await blob.arrayBuffer()),
          opts.metadata,
        );
        blob = new Blob([bytes], { type: "image/png" });
      }
      return blob;
    } finally {
      canvas.width = prevW;
      canvas.height = prevH;
      // The export-size bundle must not outlive the save (it is the bulk of
      // the memory); the live-size one is re-ensured by the next settle.
      if (big) trimBundles("after");
      releaseRenderToken(tok); // #710 — releases only our own hold
      scheduleDraw();
    }
  }

  // ── TILED HIGH-RES EXPORT (TILED_EXPORT.md §2.3–§2.5, PR-2) ───────────────
  //
  // PNG stills above the 4096 cap — 8K, A0 @300dpi, 24×36in, 16K — by rendering
  // an N×M grid of ≤4096 off-axis sub-frames (PR-1's camera window makes each
  // one reproduce the parent frame's rays EXACTLY) and streaming them into one
  // PNG as they land.
  //
  // THE RULE THIS PATH IS BUILT AROUND: never allocate anything larger than one
  // tile. No full-size canvas, no full-size ImageBitmap, no whole-image RGBA
  // buffer, no second PNG encode, no whole-file re-read for metadata. Peak
  // resident is one row band (≤64 MiB) plus one tile readback — FLAT in the
  // output size. That is what makes every per-engine canvas-area ceiling (§1.9:
  // Firefox ~125 Mpx, iOS Safari 16.8 Mpx) structurally irrelevant instead of a
  // compatibility matrix to probe.
  //
  // Everything that is not a function of the individual ray is decided ONCE,
  // before the loop, and passed down unchanged (§2.2) — above all bakeDOF and
  // STILL_SAMPLES, which read a TIMING measurement and would otherwise let a
  // heavy formula flip between 8 and 24 samples mid-image and put visibly
  // different grain in different tiles.
  //
  // opts:
  //   width, height   requested size; rounded UP to even (§2.3.3) and capped at
  //                   STILL_PX_CAP_TILED. STILL_PX_CAP (4096) is NOT touched —
  //                   the untiled path keeps its own ceiling.
  //   alpha           real transparent background. Free here, unlike the ≤4096
  //                   path: we render into an owned texture, never the
  //                   alphaMode:"opaque" swap chain, so alpha survives readback
  //                   AND keeps the banding/watchdog protection stillBlobAlpha
  //                   has to give up (#509).
  //   aaMode          'adaptive' | 'full' — as stillBlob.
  //   metadata        PNG text chunks, written INLINE after IHDR.
  //   sink            { write, close?, abort? } — the app picks (FS Access →
  //                   OPFS → in-memory); defaults to in-memory.
  //   signal          AbortSignal. Polled between bands and between tiles.
  //   onStart/onProgress/onTile/onRowBand — progress + the watermark hook.
  //
  // Returns { blob, W, H, tiles, degraded, grid }. `blob` is null when the sink
  // wrote straight to disk; `degraded` lists the tiles whose fence hit the
  // watchdog (§2.6) so the app can badge the result instead of shipping a
  // quietly defective plate.
  async function stillBlobTiled(opts = {}) {
    if (!hasGPU || !formula) return null;
    // Hard refusals, all BEFORE anything is allocated or rendered (§2.6). Each
    // is also enforced in the UI, which disables the row with the reason — this
    // is the backstop, not the message the user is meant to hit.
    if (!renderer.createTileTarget)
      throw new Error("Tiled export needs the WebGPU renderer");
    if (coarseMobile) throw new Error("Tiled export needs a desktop GPU");
    if (!pngStreamSupported())
      throw new Error(
        "This browser cannot stream PNG (needs CompressionStream)",
      );

    const { W, H } = evenDims(
      Math.min(STILL_PX_CAP_TILED, Math.max(2, opts.width | 0)),
      Math.min(STILL_PX_CAP_TILED, Math.max(2, opts.height | 0)),
    );
    // pad is TILE_PAD unconditionally. §2.2.1(b) allows pad = 0 when bloom is
    // off, but `bloomOn` is renderer-internal state derived from the coloring,
    // and getting that wrong produces a faint seam only visible on bright edges
    // — the exact failure the apron exists to prevent. ~3–4% extra marched
    // pixels is the right price for an unconditional guarantee.
    const grid = tileGrid(W, H, { pad: TILE_PAD });
    const alpha = !!opts.alpha;
    const sink = opts.sink || memorySink();

    // #710 — real acquisition (see stillBlob): drains an in-flight pump
    // frame, refuses a second concurrent export. Canvas size snapshot AFTER
    // the acquire so a draining frame's resize can't stale it.
    const tok = await acquireRenderExclusive("still-tiled");
    const prevW = canvas.width,
      prevH = canvas.height;
    let target = null;
    let stream = null;
    try {
      throwIfAborted(opts.signal);
      // ONE canvas resize for the whole export (§2.3.2). The bundle cache is
      // keyed "w×h" with two slots, so a per-tile size would evict and
      // reallocate ~44 B/px of GPU textures on every tile; `busy` above keeps
      // the pump from drawing at the on-screen size and evicting it mid-export.
      // Resizing the canvas (rather than passing dimensions around) is also
      // what makes settleBands()/predictFullMs key off the TILE's pixel count,
      // exactly as they key off the export's today.
      canvas.width = grid.tw;
      canvas.height = grid.th;
      // 360° EQUIRECT — writeFrame sees the TILE's res, but the longitude
      // scale must be the PLATE's π·H/W (the tile-local aspect cannot recover
      // the full-image span — see equirectS). Parked for the whole export,
      // cleared in the finally below. A no-op while the projection is off.
      tiledFullDims = [W, H];
      writeFrame(
        formula,
        stillQualityParams(formula, (cam && cam.dist) || REF_DIST),
        [grid.tw, grid.th],
      );
      // Frozen for the whole export (§2.2 / decision 6).
      const bakeDOF = accumCap() > 0;
      const STILL_SAMPLES = exportSampleCount({
        heavy: !bakeDOF,
        mode: opts.aaMode || "adaptive",
      });
      const bands = renderer.drawMarchBand ? settleBands() : 1;
      const total = grid.tiles.length;

      target = renderer.createTileTarget(grid.tw, grid.th);
      stream = await createPngStream({
        W,
        H,
        alpha,
        text: opts.metadata || [],
        sink,
      });

      opts.onStart &&
        opts.onStart({
          w: W,
          h: H,
          bands,
          tiles: total,
          cols: grid.cols,
          rows: grid.rows,
        });

      // One row-band buffer for the WHOLE export, sized to the tallest committed
      // slice; shorter rows use a subarray. Re-allocating per row would churn
      // tens of MB nine to sixteen times over.
      const maxBandH = Math.max(...grid.tiles.map((t) => t.y1 - t.y0));
      const bandBuf = new Uint8Array(W * maxBandH * 4);

      const totalUnits = total * STILL_SAMPLES * bands;
      let unitsDone = 0;
      let done = 0;
      const degraded = [];

      for (let j = 0; j < grid.rows; j++) {
        throwIfAborted(opts.signal);
        const rowTiles = grid.tiles.filter((t) => t.j === j);
        const y0 = rowTiles[0].y0,
          bandH = rowTiles[0].y1 - y0;
        const band = bandBuf.subarray(0, W * bandH * 4);
        band.fill(0);

        for (const t of rowTiles) {
          throwIfAborted(opts.signal);
          // The off-axis window + the tile's absolute rect. tilepx is what keeps
          // the background gradient, the vignette and the dither addressed in
          // PARENT-frame space — without it each tile grows its own vignette and
          // restarts the sky gradient, which is the most visible seam of all.
          renderer.writeTile(tileWindow(t.rx0, t.ry0, grid.tw, grid.th, W, H), [
            t.rx0,
            t.ry0,
            W,
            H,
          ]);
          let ok = true;
          await accumulateStill({
            bakeDOF,
            samples: STILL_SAMPLES,
            bands,
            signal: opts.signal,
            target,
            onFence: (good) => {
              ok = ok && good;
            },
            onUnit: () => {
              unitsDone++;
              opts.onProgress && opts.onProgress(unitsDone / totalUnits);
            },
          });
          if (!ok) degraded.push({ i: t.i, j: t.j });

          // Commit ONLY the committed sub-rect — the apron is rendered and
          // thrown away, which is what makes the crop exact rather than a blend.
          const cw = t.x1 - t.x0,
            ch = t.y1 - t.y0;
          const { data, blank } = await target.read(
            t.x0 - t.rx0,
            t.y0 - t.ry0,
            cw,
            ch,
            alpha,
          );
          // The PR-1 failure signature, kept as a named error. On the OPAQUE
          // path every pixel of a real readback carries alpha 255, so an
          // all-zero buffer can only mean the copy landed nothing — a silently
          // missing rectangle in a print plate is the worst possible outcome.
          // Not applied on the alpha path, where a fully transparent black
          // region is a legitimate render.
          if (blank && !alpha)
            throw new Error(
              `tiled export: tile (${t.i},${t.j}) read back blank`,
            );
          for (let r = 0; r < ch; r++)
            band.set(
              data.subarray(r * cw * 4, (r + 1) * cw * 4),
              ((t.y0 - y0 + r) * W + t.x0) * 4,
            );
          done++;
          opts.onTile &&
            opts.onTile({
              index: done,
              total,
              i: t.i,
              j: t.j,
              x0: t.x0,
              y0: t.y0,
            });
        }

        // The watermark hook (§2.5): composited into the row bands it overlaps,
        // ONCE — not onto a stitched image (there is none) and not per tile
        // (which would repeat it). Core owns no branding, so the app supplies it.
        if (opts.onRowBand) await opts.onRowBand(band, y0, bandH, W, H);
        await stream.writeRows(band, bandH);
      }

      const blob = await stream.finish();
      stream = null;
      return { blob, W, H, tiles: total, degraded, grid };
    } catch (e) {
      // A partial PNG on the user's disk is worse than no PNG: abort unlinks it
      // (FS Access truncates on close, OPFS removes the temp file).
      if (stream) await stream.abort();
      throw e;
    } finally {
      target && target.destroy();
      // Restore the window BEFORE anything can draw again. writeFrame would do
      // it too (every full write restores the identity), but leaving a live
      // renderer holding a tile window is the kind of state a later bug reads.
      renderer.writeTile &&
        renderer.writeTile(TILE_WINDOW_IDENTITY, [0, 0, 0, 0]);
      tiledFullDims = null; // 360° EQUIRECT — back to res-derived scale
      canvas.width = prevW;
      canvas.height = prevH;
      releaseRenderToken(tok); // #710 — releases only our own hold
      scheduleDraw();
    }
  }

  // What the popover needs to answer "how long will this take?" BEFORE the user
  // commits (TILED_EXPORT §7 Q4 — decided yes, with a confirm above ~30 s).
  // Pure read of the same frozen decisions stillBlobTiled will make, so the
  // estimate and the export cannot disagree about tile count or sample count.
  //
  // `measured` is the honest part: predictFullMs falls back to a flat boot guess
  // when this formula has never had a settled frame timed, and an estimate built
  // on that is a guess about a guess. The UI must say so rather than quote a
  // fabricated minute count — a wrong estimate on a heavy formula is worse than
  // none, which is exactly why the spec left this as an open question.
  function tiledExportPlan({ width, height, aaMode } = {}) {
    const { W, H } = evenDims(
      Math.min(STILL_PX_CAP_TILED, Math.max(2, width | 0)),
      Math.min(STILL_PX_CAP_TILED, Math.max(2, height | 0)),
    );
    const grid = tileGrid(W, H, { pad: TILE_PAD });
    const heavy = !(accumCap() > 0);
    const samples = exportSampleCount({ heavy, mode: aaMode || "adaptive" });
    // Band count is decided AFTER the canvas is resized to the tile, so predict
    // it the same way settleBands() will: from the tile's pixel count.
    const tileMs = predictMsForPx(grid.tw * grid.th);
    const bands = renderer.drawMarchBand
      ? Math.max(
          1,
          Math.min(SETTLE_BANDS_MAX, Math.ceil(tileMs / SETTLE_BAND_MS)),
        )
      : 1;
    // Per tile: `samples` full marches of the tile, plus one rAF yield per band
    // per sample (the loop hands the compositor a slot between every band — real
    // wall-clock time, and at 64 bands × 24 samples it is not a rounding error).
    const RAF_MS = 16.7;
    const renderMs = grid.tiles.length * samples * (tileMs + bands * RAF_MS);
    // Filter + deflate, measured at ~25–40 Mpx/s on this machine's Node build.
    const encodeMs = ((W * H) / 25e6) * 1000;
    return {
      W,
      H,
      cols: grid.cols,
      rows: grid.rows,
      tiles: grid.tiles.length,
      tw: grid.tw,
      th: grid.th,
      samples,
      bands,
      ms: renderMs + encodeMs,
      rowBandBytes: rowBandBytes(grid),
      measured: haveMeasurement(),
    };
  }

  // Video export (docs/design/VIDEO_EXPORT.md §7.1) — render ONE frame of the
  // current formula/coloring/camera at a chosen resolution and resolve when the
  // GPU is done, returning an ImageBitmap the caller can feed to a VideoEncoder.
  // Generalizes exportPNG; used by the offline HQ flythrough render. The caller
  // wraps setOffline(true)/(false) around its loop so the live pump stays out of
  // the way (this method draws directly, not via the pump). Restores canvas size
  // each call; does NOT scheduleDraw (the loop owns redraws — see setOffline).
  async function captureFrame(opts = {}) {
    if (!hasGPU || !formula) return null;
    // #345: opts.cam frames a SPECIFIC view offline (e.g. the splat-export's own
    // object-framing) WITHOUT touching the live camera — writeFrame's 4th arg fully
    // overrides the camera. A plain {yawDeg,pitchDeg,dist,fovDeg,target} literal
    // becomes a camera instance here.
    const useCam = opts.cam ? makeCamera(opts.cam) : null;
    const rect = canvas.getBoundingClientRect();
    const H = opts.h || 900;
    const W =
      opts.w || Math.round(H * ((rect.width || 4) / (rect.height || 3)));
    // Derive the march budget from the SETTLED policy (shared with stillBlob —
    // renderpolicy stillQualityParams): the old fixed 220 steps bypassed every
    // policy boost (loose-DE/approx/unbounded scenes exported starved budgets
    // while the live settled view had 320-512 — the "GIF render is still poor"
    // report), and a hand-picked tighter eps eroded the deApprox bounded TPMS
    // leaves' silhouette (#281/#282/#283). steps, eps AND deScale all track the
    // settled view so the exported frame matches what's on screen.
    const quality =
      opts.quality ||
      stillQualityParams(
        formula,
        ((useCam || cam) && (useCam || cam).dist) || REF_DIST,
      );
    // P2: opts.samples > 1 → renderToImage runs N jittered march+accumulate
    // rounds (movie-grade AA, offline so frame time is free).
    const samples = Math.max(1, opts.samples | 0);
    // #710 — the WebGPU path below previously neither checked `busy` nor
    // waited: called while a live banded settle was suspended on a fence it
    // rewrote the shared Globals, and the resumed band loop then marched its
    // remaining bands with the export's camera into the live canvas. Acquire
    // like every export. Callers already wrap setOffline(true) around their
    // loops — which now DRAINS the in-flight frame — so per-frame this is an
    // immediate, contention-free grab; the lock is the backstop, not a wait.
    const tok = await acquireRenderExclusive("capture-frame");
    try {
      writeFrame(formula, quality, [W, H], useCam);
      // WebGPU: render into an OFFSCREEN texture and copy the pixels straight
      // back (renderToImage — the deterministic path the thumbnail gallery
      // uses). Reading back the PRESENTED canvas instead suffers swap-chain
      // double-buffering: the read alternates between buffers, some still
      // holding the uninitialised clear colour → the "green frame" bug in
      // offline export. This never touches the visible canvas, so it also
      // can't flicker the live view.
      if (renderer.renderToImage) {
        // opts.alpha (issue #428): real transparent-background PNG export,
        // WebGPU-tier only — the WebGL2 fallback below always reads back an
        // opaque canvas.
        //
        // Field streamlines (lab): offline frames INHERIT the live toggle — if
        // the overlay is on screen it rides the export, matching stillBlob's
        // WYSIWYG (no extra export UI). The sim advances on the export's
        // VIRTUAL clock: opts.streamDt seconds per captured frame (default
        // 1/30 — the flythrough/GIF frame step), fixed and deterministic, not
        // wall time. Alpha exports stay clean (renderer-side guard too).
        const img = await renderer.renderToImage(
          W,
          H,
          samples,
          !!opts.alpha,
          true, // bakeDOF — the existing-caller default, unchanged
          streamOn && !opts.alpha ? opts.streamDt || 1 / 30 : 0,
        );
        return img ? await createImageBitmap(img) : null;
      }
      // WebGL2 fallback: canvas readback is reliable here
      // (preserveDrawingBuffer), so draw at the target size and grab it;
      // restore live size for one-shot use.
      const prevW = canvas.width,
        prevH = canvas.height;
      try {
        if (canvas.width !== W || canvas.height !== H) {
          canvas.width = W;
          canvas.height = H;
          writeFrame(formula, quality, [W, H], useCam);
        }
        renderer.draw();
        return await createImageBitmap(canvas);
      } finally {
        if (!offline) {
          canvas.width = prevW;
          canvas.height = prevH;
          scheduleDraw();
        }
      }
    } finally {
      releaseRenderToken(tok); // #710 — releases only our own hold
    }
  }

  // Suspend/resume the live rAF pump for an offline export. While offline, the
  // app can setFormula/setColoring/frameTo per frame without triggering live
  // draws; captureFrame renders each frame explicitly. Resuming kicks one draw.
  //
  // #710 — setOffline(true) now returns a Promise that resolves once any
  // in-flight pump frame's finally has run (drainRender). The offline gate
  // was entry-only: the flag stopped NEW pump frames, but a banded settle
  // suspended on a fence resumed after the export had started and marched
  // its remaining bands + composite into the export's canvas/Globals. The
  // flag still flips SYNCHRONOUSLY (scheduleDraw gates immediately, and
  // legacy non-awaiting callers keep their exact ordering); await the return
  // value before the first captureFrame to get the exclusivity guarantee.
  // The band loops also abort on `offline` now, so the drain resolves within
  // ~one band fence, not a whole multi-second settle. setOffline(false)
  // resolves immediately.
  function setOffline(b) {
    const was = offline;
    offline = !!b;
    // Field streamlines (lab): an offline export SESSION is exactly this
    // bracket, so it is where the overlay's deterministic-export contract lives
    // — arm on the way in (reseed + pre-roll happen on the first captured
    // frame), hand the live flow back on the way out.
    if (streamOn && offline !== was) {
      try {
        if (offline) {
          // Pin the sim world to the formula's OWN scale for the export's
          // duration. The live value follows the camera (deep-zoom spawning),
          // and a camera-derived world would make the same flight render
          // differently depending on where the viewer was standing when they
          // pressed Export — the one thing determinism must exclude. The cost
          // is that a deep-zoom flight exports at object scale; the overlay is
          // a lab toy and that is the honest trade.
          renderer.setStreamlines?.({ wscale: streamObjScale() });
          renderer.beginStreamOffline?.(streamSeedKey());
        } else {
          renderer.endStreamOffline?.();
          streamLastScale = 0; // re-push the live camera-aware world
          streamRefocus();
          // #721 — streamTick returned without re-arming when the export
          // started (its offline stand-down); wake the idle ticker back up.
          if (!streamRaf) streamRaf = requestAnimationFrame(streamTick);
        }
      } catch {
        /* a lab overlay must never break an export */
      }
    }
    if (!offline) {
      scheduleDraw();
      // #910 item 5 — a device lost DURING the export was deferred (R32):
      // the export failed through its own deviceLost checks, and this is
      // where the parked recovery runs.
      if (pendingRecovery && !gpuDeadFired) {
        const loss = pendingRecovery;
        pendingRecovery = null;
        void recoverDevice(loss);
      }
    }
    return offline && !was ? drainRender() : Promise.resolve();
  }

  // Read-only offline probe — lets an app-side live animator (the
  // Cross-section "Sweep with Spin" ticker) yield while an offline export
  // owns the canvas: a concurrent setColoring between the export's staging
  // and captureFrame would corrupt that frame. Appended to the API (no
  // existing caller changes shape).
  function isOffline() {
    return offline;
  }

  // The export session key: everything about THIS picture that the particle
  // seed should depend on. Stable string, no clock, no object identity — the
  // same formula loaded twice from a share link must hash the same.
  function streamSeedKey() {
    const f = formula || {};
    const ops = (f.ops || [])
      .map((o) => `${o.key}:${(o.values || []).join(",")}`)
      .join("|");
    return `${f.name || ""}#${f.iters || 0}#${ops}`;
  }

  // Thumbnail dataURL cache, keyed by what actually drives the render (ops +
  // camera + the escape/IFS knobs, AND the scene/hybrid structure — without
  // objects/hybrid a CSG scene and a hybrid formula sharing the same base ops
  // collided in the cache and one showed the other's picture). Lets the SAME
  // formula be tiled in more than one place — e.g. a filtered strip AND an
  // expand-to-grid sheet, or the same preset across category switches — while
  // paying the GPU cost only once.
  //
  // Bounded LRU: the live camera is part of the key (movepicker stamps it so
  // tiles match the stage framing), so every picker open at a fresh orbit angle
  // minted ~41 permanent dataURLs — tens of MB over a long session with
  // auto-spin. Cap comfortably above one gallery + one picker's worth; on a
  // hit, re-insert to refresh recency; on overflow, evict the oldest key.
  const THUMB_CACHE_MAX = 256;
  const thumbCache = new Map(); // key → { url, blank } (see tileBlankVerdict)
  const thumbCacheGet = (key) => {
    const hit = thumbCache.get(key);
    if (hit !== undefined) {
      thumbCache.delete(key);
      thumbCache.set(key, hit); // refresh recency
    }
    return hit;
  };
  const thumbCacheSet = (key, url) => {
    thumbCache.delete(key);
    thumbCache.set(key, url);
    while (thumbCache.size > THUMB_CACHE_MAX)
      thumbCache.delete(thumbCache.keys().next().value);
  };
  const thumbKey = (p, look, opts) =>
    JSON.stringify([
      // LITE tier (opts.lite — the move picker's contextual cards): fewer
      // march steps + a finite loose-DE iteration cap. In the key so a gallery
      // or bake tile of the same formula never serves (or is served) a lite
      // render.
      !!opts?.lite,
      p.ops,
      p.camera,
      p.iters,
      !!p.addC,
      !!p.julia,
      p.juliaC || null,
      p.deOption ?? null,
      p.objects || null,
      p.hybrid || null,
      // Per-tile coloring override (curated preset looks) when given; else
      // the LIVE coloring — a look-less tile (the picker's contextual cards
      // and its "Your fractal now" reference) renders under the current
      // colors, so the fingerprint must carry them or a theme change serves
      // the previous colors from the cache on the next picker open.
      look || coloring,
    ]);
  // Offscreen pixel buffer for reading a rendered tile back to a data URL
  // (renderToImage → ImageData → toDataURL). Reused across tiles; resized to the
  // requested tile size. Not app markup — an engine render target (could be an
  // OffscreenCanvas), so it stays engine-side.
  let thumbCanvas = null,
    thumbCtx = null;
  function thumbScratch(w, h) {
    if (!thumbCanvas) {
      thumbCanvas = document.createElement("canvas");
      thumbCtx = thumbCanvas.getContext("2d");
    }
    if (thumbCanvas.width !== w) thumbCanvas.width = w;
    if (thumbCanvas.height !== h) thumbCanvas.height = h;
    return thumbCtx;
  }
  // #724 — blankness verdict for the tile currently in thumbCanvas, computed
  // AT RENDER TIME from pixels the engine already has: downsample to 12×12
  // (drawImage averages, exactly like the app's old decode path did) and count
  // pixels that stray from the top-left "background" sample. The app used to
  // re-decode the PNG data URL it had just been handed — a fresh <img> decode
  // plus a throwaway canvas PER TILE, serialized inside the beginThumbs window
  // that freezes the live canvas. Cached alongside the URL so cache hits carry
  // the verdict too (a repeat picker open re-decoded every hit). One hoisted
  // scratch, cleared per use (the old path's fresh canvas composited the tile
  // over transparent — cleared gives identical blending). Any failure reports
  // NOT blank: hiding a real tile is worse than showing an empty one.
  let blankScratch = null,
    blankScratchCtx = null;
  // 12×12 downsample of a canvas through a 2D scratch context, classified by
  // blankverdict.js (the pure, node-pinned rule). Null when the sample itself
  // fails (no 2D context, tainted source) — callers decide what null means.
  function sampleBlank(src) {
    try {
      const n = 12;
      if (!blankScratch) {
        blankScratch = document.createElement("canvas");
        blankScratch.width = blankScratch.height = n;
        blankScratchCtx = blankScratch.getContext("2d", {
          willReadFrequently: true,
        });
      }
      if (!blankScratchCtx) return null;
      blankScratchCtx.clearRect(0, 0, n, n);
      blankScratchCtx.drawImage(src, 0, 0, n, n);
      return classifyBlank(blankScratchCtx.getImageData(0, 0, n, n).data);
    } catch {
      return null;
    }
  }
  async function sampleBlankBlob(blob) {
    let bmp = null;
    try {
      bmp = await createImageBitmap(blob);
      return sampleBlank(bmp);
    } catch {
      return null;
    } finally {
      bmp?.close?.();
    }
  }
  function tileBlankVerdict() {
    // <3 of 144 pixels stray from the background → empty; a failed sample is
    // NOT blank (hiding a real tile is worse than showing an empty one).
    return sampleBlank(thumbCanvas)?.uniform ?? false;
  }
  // Engine side of thumbnails (the caller builds the grid markup itself):
  //   thumbTileCached — cache lookup only, no GPU (instant tiles).
  //   renderThumbTile — render ONE preset to an offscreen texture and read it
  //     straight back (renderToImage) — deterministic, so a tile never shows a
  //     stale/other preset (the canvas-present race that made e.g. Slab Box show
  //     the Pseudo-Kleinian picture). Full MARCH quality (deScale 0.5) so thin/
  //     complex surfaces don't render holey, but CHEAP SHADING (no shadow/AO
  //     marches) — at tile size the depth cues are invisible and the P1 marches
  //     made gallery loads sluggish. Caches by fingerprint.
  //   beginThumbs/endThumbs — the caller brackets a batch of misses so the live
  //     pump stays paused across the whole grid (one busy window, one settle).
  const thumbTileCached = (p, look, opts) =>
    thumbCacheGet(thumbKey(p, look, opts))?.url || null;
  // #724 — the cached blankness verdict (see tileBlankVerdict): true =
  // effectively empty, false = has content, null = tile not in the cache.
  // Callers (the move picker's empty-card pruning) read this instead of
  // decoding the data URL to ask the same question of the same pixels.
  const thumbTileBlank = (p, look, opts) => {
    const hit = thumbCacheGet(thumbKey(p, look, opts));
    return hit ? hit.blank : null;
  };
  // Per-batch thumbnail telemetry. The tablet "＋ Add a move freezes" report
  // could not be split between compile-bound and march-bound from the existing
  // rings — nothing counted tiles. Reset by beginThumbs, noted by endThumbs as
  // ONE `thumbs` diag event: tiles rendered, cache hits, variant warm-ups
  // awaited, cold tiles skipped because the GPU was already latched slow
  // (#910 — placeholders, no compile), total/worst ms per rendered tile.
  const thumbBatch = {
    tiles: 0,
    hits: 0,
    compiles: 0,
    skippedSlow: 0,
    skippedLost: 0, // #910 item 5 — tiles refused on a lost device / mid-recovery
    ms: 0,
    worstMs: 0,
  };
  function thumbBatchReset() {
    thumbBatch.tiles = thumbBatch.hits = thumbBatch.compiles = 0;
    thumbBatch.skippedSlow = thumbBatch.skippedLost = 0;
    thumbBatch.ms = thumbBatch.worstMs = 0;
  }
  function thumbBatchNote() {
    if (
      !thumbBatch.tiles &&
      !thumbBatch.hits &&
      !thumbBatch.skippedSlow &&
      !thumbBatch.skippedLost
    )
      return;
    noteDiag("thumbs", {
      tiles: thumbBatch.tiles,
      hits: thumbBatch.hits,
      compiles: thumbBatch.compiles,
      skippedSlow: thumbBatch.skippedSlow,
      skippedLost: thumbBatch.skippedLost,
      ms: Math.round(thumbBatch.ms),
      worstMs: Math.round(thumbBatch.worstMs),
    });
    thumbBatchReset();
  }
  // opts.lite — the picker's contextual cards (68 per open, each a cheap
  // one-off): the touch-class settled budget (dprCap 1 → 140 / 220 steps
  // instead of 200 / 320 — the same {steps, deScale} law the live view uses
  // on a phone, so nothing here is a new quality axis) and a FINITE iteration
  // cap for a loose-DE base (the gallery's Infinity lets a loose user formula
  // march every tile at its full auto-detail count). The deep-zoom depth
  // multiplier stays: it is what keeps a zoomed tile from missing the surface
  // and being pruned as "blank". Gallery + bake tiles never pass it.
  const LITE_LOOSE_ITER_CAP = 24;
  // The tile's LOOK as writeFrame's `col`: built from the live coloring with
  // palette cycling forced off unless the look carries its own palette. Pure
  // (never assigned to the module `coloring` -- see renderThumbTile).
  const thumbTileLook = (look) =>
    look
      ? {
          ...coloring,
          palette: { ...(coloring.palette || {}), on: false },
          ...look,
        }
      : null;
  // The march-variant features a tile's draw will actually select: renderThumbTile
  // and warmThumbTile both key off THIS, so prediction == draw. Everything the
  // neutral, CHEAP draw changes before the variant latch is mirrored here:
  //   - coloring: the tile's look (`temp`), else the live one;
  //   - light: shadeLight({cheap:true}) zeroes shadow/ao/reflBounces on the
  //     draw (q.cheap), so the sreflect latch is OFF -- predicting the look's
  //     raw light asked for the mirror variant the draw never selects (one
  //     wasted compile, then a sync build of the plain one). It is the ONLY
  //     latch shadeLight touches (frameparams derives the rest from fields
  //     it leaves alone);
  //   - df64/perturb/morph/blendModeB/planet/equirect: neutralised by
  //     writeFrame(..., neutral=true) and the cheap-frame tier gates.
  const thumbTileFeat = (p, temp) => {
    const tc = temp || coloring;
    return frameFeatures(p, {
      coloring: { ...tc, light: policyShadeLight({ cheap: true }, tc.light) },
      df64: false,
      perturb: false,
      morphF: null,
      blendModeB: null,
      planet: false,
      equirect: false,
    });
  };
  // warmThumbTile(p, look, opts) -- a tile's compile, split out so a caller can
  // await it OUTSIDE the thumb hold: renderThumbTile's own warm runs under the
  // caller's beginThumbs exclusive lock, which refuses a Save and pauses the
  // live pump for as long as the compile takes (8-55 s on the field boxes).
  // This takes NO render lock. Every tile surface (previewDom's fill, Breed,
  // slices, the move picker) calls it first and takes the hold only to draw
  // and read back. Resolves true when the tile can be drawn without a compile
  // -- already warm, or the engine wants renderThumbTile to decide (below);
  // false when the warm was dropped / failed / the device died, i.e. the tile
  // must be skipped (a draw would take the sync build the queue exists to
  // prevent).
  //
  // Which compiles run here (W7-4a, PR #1001 round 2 -- owner decision
  // "compile in background, pick jumps ahead"):
  //   * measured gate (slowGpu): ONLY a user-requested tile (Breed's litter,
  //     `opts.userRequested` !== false, the default) warms, urgently; a
  //     background tile returns true at once WITHOUT compiling -- renderThumbTile
  //     then skips it with its null placeholder, exactly as before (#910).
  //   * host rule (hostSpecialized, gate off): EVERY cold tile warms here, so
  //     the renderer's serial queue is drained outside any hold. A background
  //     tile (strip, parents grid, slices, picker) is NON-urgent: the user's
  //     pick (the pump's urgent hold) goes to the front of the queue and waits
  //     behind at most the one tile compile already running, and background
  //     warms never take URGENT_PENDING_MAX slots from picks. Dropped by
  //     WARM_PENDING_MAX -> false -> placeholder (rare, accepted).
  //   * neither: true at once -- an ungated cold tile warms inside
  //     renderThumbTile as it always did (concurrent, cheap on those boxes).
  //
  // thumbTileNeedsWarm(p, look, opts) is the same decision as a synchronous
  // predicate: "would warmThumbTile(p, look, opts) actually compile?" A tile
  // drain (previewDom.ts fillThumbnailGrid, slicesrow, movepicker — PR #1001
  // round 4) runs TWO phases under the host rule: first every such tile is
  // warmed with NO bracket held, then the batch draws under ONE bracket exactly
  // as before. Off the host rule and on a gated box every tile answers false,
  // so there is no warm phase and the drain is byte-for-byte what it was —
  // the live pump is re-kicked (endThumbs → scheduleDraw → a fresh base frame,
  // the accumulation thrown away) once per drain, never once per tile.
  function thumbTileNeedsWarm(p, look, opts) {
    if (!renderer.marchReadyFor) return false;
    if (deviceLost || recovering) return false;
    if (renderer.marchReadyFor(thumbTileFeat(p, thumbTileLook(look)))) return false;
    const user = opts?.userRequested !== false;
    if (slowGpu) return user; // gated: only a user-requested tile warms; a background tile is renderThumbTile's skip
    return hostSpecialized;
  }
  async function warmThumbTile(p, look, opts) {
    if (deviceLost || recovering) return false;
    if (!thumbTileNeedsWarm(p, look, opts)) return true;
    const temp = thumbTileLook(look);
    const user = opts?.userRequested !== false;
    const w = renderer.prewarmMarchFor(thumbTileFeat(p, temp), { urgent: user });
    if (w) await w;
    if (deviceLost || recovering) return false;
    return renderer.marchReadyFor(thumbTileFeat(p, temp));
  }
  async function renderThumbTile(p, W, H, look, opts) {
    const lite = !!opts?.lite;
    const key = thumbKey(p, look, opts);
    const hit = thumbCacheGet(key);
    if (hit) {
      thumbBatch.hits++;
      return hit.url;
    }
    // #910 item 5 — no tile through a lost device or a recovery in flight.
    // This path takes no render lock and marchReadyFor still reads true on
    // a disposed renderer (dispose() keeps marchVariants), so without this a
    // tile requested during the swap drew through dead resources, burst
    // uncaptured errors (arming stillBlob's refusal for the next Save) and
    // cached a black blank:true tile for the session. null → the caller keeps
    // its placeholder; counted per batch like skippedSlow.
    if (deviceLost || recovering) {
      thumbBatch.skippedLost++;
      return null;
    }
    const t0 = performance.now();
    // Per-tile coloring override (curated preset looks): built HERE and passed
    // straight through writeFrame's `col` parameter — NEVER assigned to the
    // module `coloring`. The old swap-and-restore around the await below was a
    // data race that could park a tile's look as the session coloring (see
    // writeFrame's header — the "same link, sometimes blue sometimes green"
    // field report). Palette cycling is forced off first so the look's flat
    // colors are what the tile shows — unless the look itself carries a
    // palette (a saved formula's colors).
    const temp = thumbTileLook(look);
    // A tile whose preset needs a gated march variant (numeric-DE, a scene/leaf,
    // a color mode, …) must not trigger that variant's SYNC compile — that was
    // the "opening + Add a move freezes the browser" report. Await the async
    // build instead: this tile (and the serialized drain behind it) arrives once
    // the background compile lands.
    // A tile draws cheap (q.cheap below), and a cheap frame never engages the
    // df64 / perturbation tiers (writeFrame's kStarFor / perturbFor gates) —
    // so the readiness check and the warm-up must key off the same features,
    // NOT the live zoom latches. With the latches in, a deep-zoomed live view
    // made every contextual tile of "＋ Add a move" warm a distinct
    // specialized variant (generalKey is null for df64/perturb, so the warm
    // fell to prewarmMarchFor, whose key carries the op-list): 68 compiles
    // for 68 tiles, none of which the tiles then drew with.
    // #933 review round 2 (blocker) — tileFeat must predict the SAME variant
    // the neutral draw below actually selects. writeFrame(..., neutral=true)
    // zeroes planetK/equirectS/morph/colorBlend for this one frame regardless
    // of what the live view is doing, but until this fix tileFeat still read
    // the LIVE planet()/equirectOn/morph/colorBlend latches — so a tile drawn
    // while Tiny Planet, 360° equirect, a Wander morph or a color crossfade
    // was live warmed (or found "ready") the LIVE-feature variant, then drew
    // a DIFFERENT (neutral) variant that was never warmed. marchReadyFor(ff)
    // came back true for the wrong key, or the warm-up compiled the wrong
    // one; either way activeMarch(false) fell through to the synchronous
    // buildGeneral/buildMarchVariant path renderer.js's live pump exists to
    // avoid (the #908/#910 main-thread compile freeze, 7-77s).
    // The same holds for the tile's LOOK (coloring mode / light): the draw
    // below passes `temp` as writeFrame's `col`, so tileFeat must read `temp`
    // too -- AND the cheap-shaded light the draw actually uses (see
    // thumbTileFeat). A look carrying a colour mode predicted the LIVE (Surface) key `0:…`
    // -- warm -- while the draw needed `4:…` (cold), and fell through to the
    // synchronous build (a 4.9 s main-thread freeze on a slow-gated box).
    const tileFeat = () => thumbTileFeat(p, temp);
    if (renderer.marchReadyFor && !renderer.marchReadyFor(tileFeat())) {
      const ff = tileFeat();
      // #910 — on a GPU already proven slow, a cold tile neither starts nor
      // awaits a compile: null, and the caller keeps its placeholder. The
      // cache hit above and an already-warm variant (marchReadyFor true —
      // this branch not taken) still render. Counted per batch so a diag dump
      // can tell "browsing was cheap" from "browsing was starved".
      // `opts.userRequested` (breed's litter): the user asked for THESE tiles
      // and a null never retries, so they stay blank forever. Such a tile
      // awaits ONE urgent async warm of its exact specialized variant instead
      // (never the general: preferSpecialized skips it on a gated box) — still
      // never a sync compile: if the warm is dropped / fails, null below.
      const gated = slowGpu;
      if (gated && !opts?.userRequested) {
        thumbBatch.skippedSlow++;
        return null;
      }
      thumbBatch.compiles++;
      if (gated) {
        const w = renderer.prewarmMarchFor(ff, { urgent: true });
        if (w) await w;
        // A warm dropped from the pending lane (WARM_DROPPED), a failed compile
        // or no async pipelines leaves the variant cold; drawing now would take
        // activeMarch(false)'s synchronous build on a box proven too slow for
        // one. The await is tens of seconds: the device may also have died.
        if (deviceLost || recovering) {
          thumbBatch.skippedLost++;
          return null;
        }
        if (!renderer.marchReadyFor(tileFeat())) {
          thumbBatch.skippedSlow++;
          return null;
        }
      } else {
        // Thumbnails ride the GENERAL (compile-once, reused) variant, NOT a
        // per-preset specialized compile — otherwise browsing a category
        // recompiles a shader per tile (scenes ~40 s each on Pascal/D3D12: the
        // "creates thumbnails" freeze). One general flat + one general scene shader
        // now serve every tile of that kind (built-in tiles are baked and skip this
        // entirely; ★ Mine and any un-baked tile still land here).
        // W7-4a — under the host rule (hostSpecialized, gate off) the general
        // is skipped (preferSpecialized) and the renderer's warm queue is
        // SERIAL: a user-requested tile (Breed's litter) warms urgently so the
        // queue's cap can never drop it behind speculative warms (urgent is a
        // no-op below the renderer's latch — promoteWarm finds nothing
        // pending), and a warm that was still dropped / failed leaves the
        // variant cold — drawing then would take the SYNC build the serial
        // queue exists to prevent, so the tile is a placeholder instead.
        const urgentOpt = opts?.userRequested ? { urgent: true } : undefined;
        const warm =
          (renderer.prewarmGeneralFor && renderer.prewarmGeneralFor(ff, urgentOpt)) ||
          renderer.prewarmMarchFor(ff, urgentOpt);
        if (warm) await warm;
        if (hostSpecialized && !renderer.marchReadyFor(tileFeat())) {
          if (deviceLost || recovering) thumbBatch.skippedLost++;
          else thumbBatch.skippedSlow++;
          return null;
        }
      }
    }
    const s2d = thumbScratch(W, H);
    {
      const tileCam = makeCamera(p.camera);
      // A LOOSE analytic DE (scale < 2 — stability.js looseDE/#14) over-
      // estimates distance: the default march (steps 200, deScale 0.5) flies
      // past the (often thin) surface and the tile comes back solid black —
      // the same failure the live full-quality tier already guards against
      // (renderpolicy.js qualityParams). Route through it here too instead of
      // hardcoding the non-loose numbers, so a loose preset gets the tighter
      // step/more steps it needs. quality:"full"/moveQuality:"full" selects
      // that tier unconditionally (a tile is never "interactive").
      const q = policyQualityParams(p, {
        quality: "full",
        moveQuality: "full",
        dist: tileCam.dist,
        ...(lite ? { dprCap: 1 } : {}),
      });
      // iterCap 12: at tile size (~168 px) detail past ~12 iterations is
      // sub-pixel FOR A WELL-CONVERGED formula, but a loose-DE formula (scale
      // < 2) hasn't converged yet at 12 — the orbit's |w| is still small, so
      // r/|w| is a bad distance bound and the march above misses the surface
      // entirely (issue #228: Icokaletra_Jolie/Katica, scale 1.16, went solid
      // black at iterCap 12 even with the march fix above). Only a loose
      // formula pays the extra iterations; the common case keeps the cap.
      const baseCap = hybridLooseDE(p)
        ? lite
          ? LITE_LOOSE_ITER_CAP
          : Infinity
        : 12;
      // #829 — cap at the count THIS preset's own camera earns. writeFrame's
      // effIters reads the LIVE camera's depth (a hero parked at dist 5 is +2
      // auto-detail octaves), which has nothing to do with the tile's framing:
      // a 4-iteration ćilim plate baked under a zoomed-in hero came back as a
      // 6-iteration filled field, and a different hero on the next bake gave a
      // different tile. The tile must show what picking the preset renders,
      // and that is the preset's camera. Scenes carry per-object iters (the
      // formula-level count is meaningless there) and keep the plain cap.
      const iterCap = p.objects?.length
        ? baseCap
        : Math.min(
            baseCap,
            policyEffectiveIters(p.iters, {
              dist: tileCam.dist,
              autoDetail,
              detailOverride,
            }),
          );
      writeFrame(
        p,
        {
          steps: q.steps,
          eps: q.eps,
          deScale: q.deScale,
          cheap: true,
          iterCap,
        },
        [W, H],
        tileCam,
        temp, // per-tile look — threaded, not swapped (see above)
        true, // #933 — neutral: never bake live projection/morph/debug state
      );
      s2d.putImageData(await renderer.renderToImage(W, H), 0, 0);
    }
    const url = thumbCanvas.toDataURL("image/png");
    thumbCacheSet(key, { url, blank: tileBlankVerdict() });
    const dt = performance.now() - t0;
    thumbBatch.tiles++;
    thumbBatch.ms += dt;
    if (dt > thumbBatch.worstMs) thumbBatch.worstMs = dt;
    return url;
  }
  // #710 — the thumb batch bracket rides the render lock like every export.
  // beginThumbs stays callable without await (existing app callers), but now
  // returns a promise that resolves once the batch actually owns the
  // renderer; a claim that loses to a running EXPORT quietly renders the
  // batch unbracketed (the pre-#710 posture) instead of rejecting into a
  // fire-and-forget caller.
  let thumbsTok = null;
  let thumbsClaim = null; // in-flight beginThumbs acquisition
  function beginThumbs() {
    if (thumbsTok != null || thumbsClaim) return thumbsClaim || Promise.resolve();
    thumbBatchReset();
    thumbsClaim = acquireRenderExclusive("thumbs").then(
      (tok) => {
        thumbsClaim = null;
        thumbsTok = tok;
      },
      () => {
        thumbsClaim = null; // an export owns the renderer — run unbracketed
      },
    );
    return thumbsClaim;
  }
  function endThumbs() {
    if (thumbsClaim) {
      // The batch ended before the claim landed — release it on arrival.
      thumbsClaim.then(() => endThumbs());
      return;
    }
    if (thumbsTok != null) {
      releaseRenderToken(thumbsTok);
      thumbsTok = null;
    }
    thumbBatchNote();
    scheduleDraw();
  }

  // Does `formula` still need a march-variant compile? (true ⇒ selecting or
  // precompiling it would hit the GPU). Lets the app's idle background compile
  // queue peek without kicking a compile, so it can paint a hint first.
  // `over` (#609): optional frameFeatures override — `{morphF}` keys a morph
  // pair (or, with an explicit null, the plain variant) independent of the
  // live setMorph state.
  function needsCompile(formula, over) {
    return !!(
      hasGPU &&
      formula &&
      renderer.marchReadyFor &&
      !renderer.marchReadyFor(frameFeatures(formula, over))
    );
  }
  // Prewarm the march variant `formula` will use — general for FLAT, specialized
  // for scene/hybrid/morph (prewarmGeneralFor returns null → falls through).
  // Returns the in-flight compile promise, or null if already warm / unsupported.
  // Powers the app's idle background compile queue: per-scene compiles spread
  // across the time the user spends looking around instead of hitting on every
  // gallery click. The user's actual selection still compiles on-demand (the pump
  // hold path) — this just warms ahead. Wander (#609) passes `over.morphF` to
  // warm the from→to morph variants BEFORE starting a melt, so the pump never
  // holds mid-ambience on "Compiling morph shader…".
  function prewarmFor(formula, over) {
    if (!needsCompile(formula, over)) return null;
    const ff = frameFeatures(formula, over);
    return (
      (renderer.prewarmGeneralFor && renderer.prewarmGeneralFor(ff)) ||
      renderer.prewarmMarchFor(ff)
    );
  }

  // §S2 GPU splat G-buffer capture (docs/planning/UE_SPLAT_S2_IMPL.md §3.2 +
  // SPLAT_STREAMING_REDUCE §6) — thin wrapper since EXPORT_P1 PR-B: settle,
  // then delegate the whole view loop to core/capturedrive.js (shared with the
  // headless CLI — its return contract, incl. the {noPipeline} sentinel and
  // bare-null cancel/zero-hit, is documented THERE). The APP wraps this in
  // setOffline(true)/(false), like the video exporter wraps captureFrame, so no
  // live frame interleaves and rewrites Globals mid-capture.
  async function captureSplatGBuffer(opts) {
    if (!hasGPU || !renderer.createSplatCapture) return null;
    const { formula, iters, res = 256 } = opts;
    // 1. Settle Globals/ops/objects with the still policy + the EXPLICIT iters
    //    (threaded via itersOverride, not re-derived — §3.2 iters box). This also
    //    latches the feature signature createSplatCapture compiles for. Camera
    //    words are written but unused by fsCapture (ortho rays come from CaptureU).
    //    Direct settleFrame with NO live bag — the capture is a still of the
    //    FORMULA, so the live morph/colorBlend/df64-latch state (and the
    //    lastFrameState tap) deliberately doesn't apply; this is byte-for-byte
    //    the settle the headless CLI runs (PR-B parity by construction).
    settleFrame(
      renderer,
      formula,
      coloring,
      {
        ...stillQualityParams(formula, (cam && cam.dist) || REF_DIST),
        itersOverride: iters,
      },
      [res, res],
      cam,
    );
    // 2–5. The drive: capture-offset override (+ its OWN capK df64 decision),
    //    pipeline compile, per-view render → streaming reduce.
    const driveSplatCapture = await getDriveSplatCapture();
    return driveSplatCapture(renderer, formula, coloring, opts);
  }

  // Kick off cpu.js now (getCpuDE's makeDE + capturesettle's signalRange) —
  // after the GPU adapter negotiation + shader compiles above, which take
  // longer, so this mostly just confirms it's already in. Await here, once,
  // so createPreview's caller never sees a "not loaded yet" window: behavior
  // is identical to the old static import, just off the boot chunk's
  // parse/eval (#266).
  await Promise.all([ensureCpuMod(), ensureCpu()]);

  return {
    // Live getter (not a boot-time snapshot): a mid-session WebGL2 death flips
    // this false so views.hasGPU() and the hasGPU-gated app paths (save, camera
    // carry-back) see the demotion, not a stale `true`.
    get hasGPU() {
      return hasGPU;
    },
    backend,
    getCapability: () => capability, // CAPABILITY_PROBE.md — static machine class

    needsCompile,
    prewarmFor,
    // #910 — the slow-GPU flag. The app owns the verdict (app/src/slowgpu.ts,
    // the SLOW_GPU_GATE_MS rung) and pushes it here; the engine forwards it
    // to the renderer's serial warm queue and reads it in renderThumbTile. A
    // plain setter: the app's own latch is one-way per session, but a
    // consumer may clear it (cold tiles render again, new warms run
    // concurrently again).
    setSlowGpu(flag) {
      slowGpu = !!flag;
      // W7-4a — the renderer's serial queue stays on under the host rule
      // after a setSlowGpu(false) (pushRendererState's note).
      renderer?.setSlowGpu?.(slowGpu || hostSpecialized);
      // #910 item 4 — the live gate flips the browse selection too: one
      // call drives both the renderer's thumb/warm-queue gate and its
      // shader choice (§4.3 step 2). The app's own latch only ever calls
      // this with true (one-way per session), but the local variable and
      // the renderer's copy must agree either way — opus review #1 finding
      // 8: a stale `if (slowGpu) preferSpecialized = true;` left the two
      // able to disagree after a setSlowGpu(false) (preferSpecialized
      // stuck true locally while the renderer's own flag cleared). W7-4a:
      // `|| hostSpecialized` — clearing the gate on a Windows + WebGPU host
      // leaves the session-only specialized-first browse in place (R61').
      bootSeed = false; // the latch's own verdict supersedes the persisted seed
      preferSpecialized = slowGpu || hostSpecialized;
      renderer?.setPreferSpecialized?.(preferSpecialized);
    },
    get slowGpu() {
      return slowGpu;
    },
    // W7-4a — the browse strategy, SEPARATE from the slow-GPU gate: pins the
    // post-boot variant choice for this session without touching the thumb
    // cold-skip or the app's 14-day stamp (the renderer's serial warm queue
    // follows `slowGpu || hostSpecialized`, so a 'specialized' pin serializes
    // warms like the host rule does). 'specialized' / 'general' override the
    // host rule's browse half only — the boot race stays the policy's own
    // verdict; anything else returns the decision to bootRacePolicy(tier,
    // host). Cannot un-race a boot that already kicked the general (there is
    // no compile-cancel API) — the pre-boot form is opts.browseStrategy. The
    // getter reports the EFFECTIVE strategy, gate included: 'specialized'
    // whenever preferSpecialized is on.
    setBrowseStrategy(strategy) {
      browsePin =
        strategy === "specialized" || strategy === "general" ? strategy : null;
      applyBootPolicy();
      if (renderer) pushRendererState(renderer);
    },
    get browseStrategy() {
      return preferSpecialized ? "specialized" : "general";
    },
    // #910 item 5 — test seam (app: ?losedevice → window.__fractboxLose, the
    // devicelost-probe): synthesize a NON-"destroyed" loss of the live device
    // through the current generation's own handler, then destroy the real
    // device so its resources genuinely die. The destroy's own "destroyed"
    // loss is ignored by the verdict (recovering) and, after the swap, by the
    // generation guard. Needed because a bare device.destroy() reads as our
    // own teardown and is ignored. Returns false off the WebGPU tier.
    simulateDeviceLoss() {
      if (backend !== "webgpu" || !hasGPU || !renderer?.device) return false;
      if (!currentOnTrouble) return false;
      const dev = renderer.device;
      currentOnTrouble("device-lost", {
        reason: "unknown",
        message: "simulated (?losedevice)",
      });
      try {
        dev.destroy?.();
      } catch {
        /* already gone */
      }
      return true;
    },
    // GPU diagnostics (adapter, per-variant compile timings, device-lost /
    // validation events) — null on the WebGL2/ASCII tiers.
    getDiag: () => renderer?.getDiag?.() ?? { backend, adapter: null },
    // #910 item 0 — triage only, forwarded from the renderer: compiles still
    // parked in createRenderPipelineAsync right now, `{ key, ms }[]`. Empty
    // (not null) on the WebGL2/ASCII tiers, matching getDiag's fallback shape.
    getInFlightCompiles: () => renderer?.getInFlightCompiles?.() ?? [],
    // W7-0 - the pump's skip-state transitions per pick-to-first-frame window
    // (newest last), as copies: [{ wall, framesAtPick, holdAt?, holdFrames?,
    // closedAt?, truncated?, entries: [{ s, at }] }]. `at` is ms since the pick.
    // Entry labels: `pick`; `was:<state>` (at 0 - what the pump was doing AT
    // the pick, `was:busy(<token owner>)` when a frame was in flight); the
    // pump's skip states; `announce-busy` (W7-1a - the hold was announced
    // while the render token was held: the label's time); `drew-old` (a frame
    // that started before the pick finished - the old formula, the window
    // stays open); `drew` (the pick's first frame - closes it). A window with
    // no closedAt is still open. `holdAt` is when the FREE pump first found
    // the variant cold: for an `announce-busy` pick that is the compile kick,
    // later than the label.
    markPick: () => skipPick(),
    getSkipLog: () =>
      skipWindows.map((w) => ({ ...w, entries: w.entries.map((e) => ({ ...e })) })),
    // #291 standalone export — the globals payload from the last FLAT frame (null
    // until a flat frame has rendered). The exporter forces a fresh frame first.
    getLastFrameState: () => lastFrameState,
    // #441 — set the orthographic half-height (0 = perspective). Transient
    // inspection state: an orbit clears it, and it is never encoded in a share
    // link or carried across a formula switch.
    setOrtho(h) {
      const v = Number.isFinite(h) && h > 0 ? h : 0;
      if (v === orthoH) return;
      orthoH = v;
      if (v > 0) planetFov = 0; // one projection at a time (see setPlanet)
      if (v > 0) equirectOn = false; // …the exclusion is three-way now
      scheduleDraw();
    },
    isOrtho: () => orthoH > 0,
    // The ortho half-height itself (0 = perspective): the app's Iso chip stores
    // and restores it, because an ortho view's wheel zoom scales THIS alone and
    // dist·tan(fov/2) cannot recover it. Read-only; touches no render path.
    getOrtho: () => orthoH,
    // TINY PLANET — set the stereographic field of view in DEGREES; 0 (or any
    // non-finite/≤0 value) turns it off and restores the frustum. Clamped to
    // PLANET_FOV_MIN..MAX: 360 is the true degenerate (tan(90°) = ∞, the
    // antipode never reaches the frame), so the top of the range stops short.
    //
    // MUTUAL EXCLUSION with #441 ortho is enforced HERE, in the setters, not
    // in the UI — they are two answers to "how does a pixel become a ray" and
    // only one can win. That also means tesselava's Top/Front/Side buttons
    // clear the planet for free, without knowing it exists.
    // `frame` (the app passes it on SWITCH-ON only, never on a slider drag)
    // additionally flies the eye down to the surface — see the framing note at
    // dropToPlanetSurface for why the projection needs that to read as a
    // planet at all, and why it is one-way.
    setPlanet(fovDeg, { frame = false } = {}) {
      const d = Number.isFinite(fovDeg) ? fovDeg : 0;
      const v =
        d > 0
          ? (Math.min(PLANET_FOV_MAX, Math.max(PLANET_FOV_MIN, d)) * Math.PI) /
            180
          : 0;
      if (v === planetFov) return;
      planetFov = v;
      if (v > 0) {
        orthoH = 0; // one projection at a time
        equirectOn = false; // …three-way (see setEquirect)
        if (frame) dropToPlanetSurface();
      }
      scheduleDraw();
    },
    isPlanet: () => planetFov > 0,
    // Degrees, 0 when off — the inverse of setPlanet, for the UI readout.
    getPlanet: () => (planetFov > 0 ? (planetFov * 180) / Math.PI : 0),
    // 360° EQUIRECT — switch the full 360×180 lat-long projection on/off. A
    // boolean, deliberately: the full sphere IS the feature (a saved 2:1
    // frame is a 360 photo), so there is no angle to set and nothing to
    // remember across an off/on cycle.
    //
    // The MUTUAL EXCLUSION is three-way and lives HERE in the setters (the
    // setOrtho/setPlanet note): each of the three clears the other two, so
    // any caller — the View pane, tesselava's Top/Front/Side, the probe —
    // gets one live projection without knowing the others exist.
    //
    // `frame` (the app passes it on SWITCH-ON only) reuses the tiny planet's
    // dropToPlanetSurface: the IDEAS carry-forward note predicted every
    // wide-field mode meets the same wall ("a correct map still renders a
    // marble in an empty sky"), and it does — a panorama taken from a
    // preset's framing distance is a small blob at image centre. The same
    // measured assist (present the subject at ~55°, decline when it already
    // fills the view or nothing is framed) is exactly what "stand where the
    // 360 photo is worth taking" means, so it is reused rather than re-tuned.
    setEquirect(on, { frame = false } = {}) {
      const v = !!on;
      if (v === equirectOn) return;
      equirectOn = v;
      if (v) {
        orthoH = 0; // one projection at a time
        planetFov = 0;
        if (frame) dropToPlanetSurface();
      }
      scheduleDraw();
    },
    isEquirect: () => equirectOn,
    cam,
    isTouch,
    camObj,
    frameTo,
    bumpInteract,
    setFormula(f) {
      const isNew = f !== formula;
      // W7-0 diag window (observation only): only the boot hero opens one here;
      // later picks arrive through markPick().
      if (isNew && f && !skipWin && !skipWindows.length) skipPick();
      formula = f;
      featVersion++; // W7-1a — every push: the app also re-pushes one object it edited in place
      cpuDE = cpuDEFor = null; // invalidate the zoom-to-surface distance field
      // Field streamlines: the sim world is sized per formula (R3 — Mandelbox
      // renders ~7× larger than a bulb); re-probe on every switch while on.
      if (streamOn && isNew) streamRescale();
      // #562 — a fresh setFormula call always starts a clean slate for the arm:
      // a load that doesn't (re-)clamp must not let a PRIOR load's stale arm
      // survive into this one's frameTo.
      entryClampArm.disarm();
      // #476 cost-aware entry clamp: a heavy formula freshly loaded/imported/
      // preset-applied on a coarse/mobile device gets its STARTING detail
      // clamped so the FIRST (unmeasured) settle can't be fatal — the governor
      // above is reactive (needs 2-3 frames), this protects the very first paint.
      // Only lowers, single-object only (detailOverride is single-object); the
      // user can still drag Detail up, and any zoom hands detail to auto-detail.
      // #562 — every load path (preset/share/import/Surprise/Remix/Wander) calls
      // frameTo (directly or via a camera tween) immediately after this, and
      // that call classifies as a retarget (new shape) and used to unconditionally
      // null detailOverride right back out — so the clamp set here never survived
      // to a single rendered frame. Arming here tells frameTo's retarget branch
      // to preserve (not null) the value we just set, exactly once.
      if (isNew && coarseMobile && f && !f.objects) {
        const clamp = entryDetailClamp(f, { coarseMobile: true });
        if (clamp != null) {
          detailOverride = clamp;
          entryClampArm.arm();
          noteDiag("entry-clamp", { iters: clamp, base: f.iters ?? null });
        }
      }
      scheduleDraw();
    },
    // Formula-morph spike: blend the CURRENT formula's DE toward `f` by t
    // (0 = pure current … 1 = pure f). Pass null to switch it off. WebGPU
    // only, plain formulas only — writeFrame falls back to the normal path
    // otherwise. Both live drawing and captureFrame/renderToImage honor it
    // (they share writeFrame).
    // `swell` = PEAK mid-blend dilation in world units (default 0): the engine
    // shapes it as swell·4t(1−t) — zero at both endpoints, so t=0/t=1 stay
    // exact — to counteract the level-set erosion ("waist") where the two
    // fields don't overlap.
    setMorph(f, t = 0, swell = 0) {
      const tc = Math.max(0, Math.min(1, t));
      morph = f ? { f, t: tc, swell: swell * 4 * tc * (1 - tc) } : null;
      scheduleDraw();
    },
    // Coloring-mode crossfade: b = {t, modeB, palOnB} or null (off). Enums
    // (color mode, palette toggle) can't lerp — the shader shades under both
    // views' modes and mixes by t instead of snapping at the midpoint.
    setColorBlend(b) {
      colorBlend = b || null;
      scheduleDraw();
    },
    // Debug surface-quality overlay (#370) — dev diagnostic, WebGPU tier only.
    // n: 0 off | 1 march step-count heat | 2 overshoot/bracket | 3 ∇DE
    // instability | 4 fold membrane (#633 — the seam sheets; the mode-4 branch
    // is codegen-gated on seam ops, so on a seam-free formula the shader has
    // no case for it and the overlay falls through to mode 3's ∇DE view).
    // Remaps a per-pixel march metric to a heat ramp instead of shading, so
    // discontinuity / precision hot-spots are visible (spirulae's red cue). The
    // UI exposes this only when the GPU diagnostics panel is up (?diag / showDiag).
    setDebugView(n) {
      debugView = Math.max(0, Math.min(4, Math.round(Number(n) || 0)));
      scheduleDraw();
    },
    getDebugView: () => debugView,
    getFormula() {
      return formula;
    },
    setColoring(c) {
      coloring = c;
      featVersion++; // W7-1a — see setFormula
      scheduleDraw();
    },
    getColoring() {
      return coloring;
    },
    // IMGTEX (#631) — upload/clear a user image: slot "env" (equirect
    // environment map) or "surface" (triplanar surface tile); img is an
    // ImageBitmap (decode-capped by the app — envmap.js fitImageDims) or null
    // to clear. WebGPU tier ONLY: on WebGL2 the feature joins the documented
    // reduced set (no accum AA / DOF / bloom — app/src/main.ts §tiled-export
    // gate) and renderer_gl has no setEnvImage, so this is a silent no-op
    // there, exactly like the CPU/ASCII tier. The image itself never rides a
    // share link or PNG metadata ("settings yes, pixels no" — #631); only the
    // sliders travel, so a shared look opens with the image slot empty and
    // the codegen latch off (byte-identical shader).
    setEnvImage(slot, img) {
      if (!renderer.setEnvImage) return; // GL/ASCII tier — feature off
      renderer.setEnvImage(slot, img);
      // A swapped image invalidates the settled/accumulated frame exactly like
      // a light-slider edit: re-enter the interactive tier, then re-settle.
      bumpInteract();
    },
    hasEnvImage: (slot) => !!renderer.hasImgTex?.(slot),
    // Field streamlines (lab — core/streamlines.js): luminous particles
    // advected along the current formula's DE gradient, composited over the
    // render. WebGPU tier ONLY (the accepted scope divergence — no WebGL2/CPU
    // mirror): returns false on the other tiers so the app can leave the
    // control dark. o = { on, count, intensity } (plus tuning knobs the
    // controller clamps). Off by default; zero cost until first enabled.
    setStreamlines: setStreamlinesPublic,
    // Streamlines pipeline states + captured failures (null off the WebGPU
    // tier / before first enable) — the probe and diag read this.
    streamlinesInfo: () => renderer.streamlinesInfo?.() ?? null,
    // Per-axis world extents of the CURRENT formula's rendered body
    // (measureWorldExtents above — the MRI sweep's amplitude source), or
    // null when the CPU DE can't measure it. Cached per formula object: the
    // scan is ~tens of ms, fine on an export click, never per frame.
    worldExtents() {
      const f = formula;
      if (!f) return null;
      let e = _worldExtCache.get(f);
      if (e === undefined) {
        e = measureWorldExtents(getCpuDE());
        _worldExtCache.set(f, e);
      }
      return e;
    },
    // Probe-only particle census (GPU readback) — the tuning probe's "where
    // did the particles go" instrument.
    streamlinesStats: async () =>
      renderer.streamlinesStats ? renderer.streamlinesStats() : null,
    setAutoRotate(b) {
      autoRotate = b;
      // Spin stopped → settle back to a full-detail frame (the interactive tier
      // the spin rendered in leaves the canvas at reduced resolution otherwise).
      if (!b) quality = "full";
      scheduleDraw();
    },
    setSpinSpeed(degPerFrame) {
      spinSpeed = degPerFrame;
      if (autoRotate) scheduleDraw();
    },
    setSpinTilt(deg) {
      spinTilt = deg;
      if (autoRotate) scheduleDraw();
    },
    // Deep zoom P4 — df64 override: 'auto' (default, hysteresis-engaged) or
    // 'off' (pin f32 — the A/B lever the ladder harness and a future pref
    // use; PR-4 may surface it). Off also releases the engagement latch.
    setDf64(mode) {
      df64Mode = mode === "off" ? "off" : "auto";
      if (df64Mode === "off") df64Engaged = false;
      scheduleDraw();
    },
    // Perturbation tier A/B lever (PR-4) — same contract as setDf64.
    setPt(mode) {
      ptMode = mode === "off" ? "off" : "auto";
      if (ptMode === "off") ptEngaged = false;
      scheduleDraw();
    },
    // #32 — render quality while moving: 'smooth' | 'balanced' | 'full'.
    setMoveQuality(mode) {
      moveQuality = mode === "full" || mode === "smooth" ? mode : "balanced";
      scheduleDraw();
    },
    // Auto-detail (§6) — raise iterations with zoom. Off restores the base count.
    setAutoDetail(b) {
      autoDetail = !!b;
      scheduleDraw();
    },
    getAutoDetail: () => autoDetail,
    // Manual Detail override (§6) — set the ABSOLUTE effective iteration count
    // from the slider, bypassing auto-detail's zoom boost so the user can go
    // below its floor (base + boost). Pass null to clear. One-shot: any zoom
    // (zoomAtCenter/zoomToPixel) and camera loads (frameTo) clear it, handing
    // detail back to auto-detail — see §6.
    setDetailOverride(n) {
      entryClampArm.disarm(); // #562 — a manual write cancels any pending arm
      detailOverride =
        n == null ? null : Math.min(ITER_CEIL, Math.max(2, Math.round(n)));
      scheduleDraw();
    },
    // The iteration count actually being rendered right now (base + zoom boost) —
    // lets the HUD show "Detail N" so the auto-raise is visible, not magic. Scenes
    // (per-object iters) report 0, matching their writeGlobals.
    currentIters: () =>
      formula && !formula.objects ? effectiveIters(formula.iters) : 0,
    // Diagnostics (#): the actual render tier + march params of the last drawn
    // frame, PLUS why the pump last bailed and how many frames it has drawn.
    // Feeds the diag report's `render=…` line: `frames:0 skip:"compiling"` means
    // no GPU frame ever drew (and why); a real spin frame shows its tier + ms so
    // a slow spin/drag reveals exactly what it paid for instead of us guessing.
    renderInfo: () => ({
      frames: framesDrawn,
      firstHold, // W7-0 — { frames, browse } at the first compile hold, else null
      bootRaceKicked, // W7-0 — the boot hero also raced the general compile
      preferSpecialized, // W7-0 — specialized-first browse is on (persisted gate / latch, or W7-4a's host rule / browse pin — `boot.reason` on getCapability() says which)
      glDead, // WebGL2 tier died (black-canvas class) → app fell to ASCII
      df64: lastDf64, // deep zoom P4 — did the last written frame engage df64?
      perturb: lastPt, // pt tier (PR-4) — did the last frame ride the delta variant?
      ptOrbitBuilds, // #551 — reference-orbit rebuilds this session (re-pin cadence)
      ptWhy: lastPtWhy, // #551 — '' when engaged, else latch|cheap|ineligible|orbit
      ptEligible: !!(formula && ptElig(formula)),
      // Whether the tier is allowed to engage AT ALL on this device/session
      // (touch defaults off until the fleet pass). The HUD must gate its
      // wall law on this, not eligibility alone — an eligible formula on a
      // pt-dark device is still f32/df64-walled (2026-08-01 iPad report #2:
      // the badge stayed silent through a wall-regime grind).
      ptAvailable: ptMode !== "off",
      skip: lastSkip,
      renderOwner: renderOwner(), // #710 — who holds the render lock (null free)
      autoRotate,
      cw: canvas.width, // GPU canvas backing store (300×150 ⇒ never sized/drawn)
      ch: canvas.height,
      inFlight,
      // Fence watchdog recovery (#460/#473): count of watchdog-killed fences
      // recovered this session, and the current session settle-resolution cap
      // (1 = never tripped). Nonzero fenceTimeouts with frames still advancing =
      // the recovery working; a permanently high inFlight would be the old wedge.
      fenceTimeouts,
      settleScaleCap,
      // Per-frame cost governor (#476): the session render-scale cap driven by
      // MEASURED settled ms (1 = never tripped), whether it's armed on this
      // device, and its budget. governorScale < 1 with frames advancing = the
      // governor holding a heavy formula under budget instead of grinding fatal.
      governorScale,
      governorActive,
      governorBudgetMs: GOV_BUDGET,
      lastFullMs, // last MEASURED settled-frame GPU time — what the governor keys off
      deviceLost,
      // #910 item 5 — device-loss recovery: successful in-place device
      // re-creations this session, and whether one is running right now.
      recoveries,
      recovering,
      // P2 refinement lifecycle (the "not sharpening" field class): current
      // sample count (−1 idle), the cap the LIVE pump refines toward, and the
      // session seed/tick totals. Healthy idle: accumN pinned at the cap,
      // seeds stable; seeds growing while untouched = a re-settle loop is
      // resetting the average (never converges); draws never moving with
      // accumN ≥ 1 = refinement armed but starved. The sharpen probe asserts
      // convergence from these.
      accumN,
      accumCapNow: liveAccumCap(),
      accumSeeds,
      accumDraws,
      last: lastRender,
    }),
    requestDraw: scheduleDraw,
    zoom(factor) {
      zoomAtCenter(factor);
    },
    // Keyboard nudges (§3.5) — the app drives whichever tier is visible through
    // these three (plus zoomBy) instead of reaching into cam directly. The
    // ASCII view exposes the same trio.
    orbitBy(dxDeg, dyDeg) {
      glide = null; // a deliberate nudge stops a coast
      finishZoomChase(); // an orbit changes fwd — end any eased zoom (#464)
      cam.orbit(dxDeg, dyDeg);
      bumpInteract();
    },
    panPx(dxPx, dyPx) {
      panByPixels(dxPx, dyPx);
      bumpInteract();
    },
    zoomBy(factor) {
      zoomAtCenter(factor);
    },
    // DE-scaled cruise (§4): hold-to-fly. dir +1 = in, −1 = back out. On
    // release, one final probe-and-repin leaves the user orbiting whatever
    // they flew up to; a miss keeps target/dist untouched (void orbit is
    // accepted — double-click or the zoom-HUD reset recover, never a silent
    // dist snap that would teleport the eye).
    setCruise(on, dir = 1) {
      if (!on) {
        if (!cruise) return;
        cruise = null;
        if (formula) {
          // #709 — surfaceAhead takes the BASIS since the PR-4 signature
          // change (`(b) => probeFrame(b)…`); this call site was missed, so
          // every release threw TypeError inside the keyup handler (probe
          // read `b.eye` off the eye array) — the re-pin never happened and
          // the canvas stayed on the last low-res cruise frame. The re-pin
          // now routes through nudgeTarget with the residual-space delta
          // (roRel + fwd·h — exactly the pump's cruise hit path), so the D6
          // exact-target bookkeeping survives deep flights instead of being
          // rebased by an absolute `cam.target =` write.
          const b = cam.basis();
          const h = surfaceAhead(b);
          if (h != null && h > 0) {
            nudgeTarget([
              b.roRel[0] + b.fwd[0] * h,
              b.roRel[1] + b.fwd[1] * h,
              b.roRel[2] + b.fwd[2] * h,
            ]);
            cam.dist = h; // eye stays put (|eye − target| = h) — seamless
          }
        }
        quality = "full";
        needsDraw = true;
        scheduleDraw();
        return;
      }
      const d = dir < 0 ? -1 : 1;
      if (cruise && cruise.dir === d) return; // key auto-repeat
      cruise = { dir: d, t: performance.now(), tick: 0, hasHit: false };
      glide = null;
      zoomChase = null; // cruise owns the motion — abandon any eased zoom (#464)
      detailOverride = null; // continuous zoom — hand detail back to auto (§6)
      entryClampArm.disarm(); // #562 — see zoomAtCenter
      clearTimeout(settleTimer); // pump owns quality while cruising
      scheduleDraw();
    },
    cruising: () => !!cruise,
    // Runtime (re)binding of the live-present hook (see firePresent above) —
    // settable so a lazily-initialized consumer (e.g. a view overlay) can
    // attach without owning the createPreview options.
    setOnPresent(cb) {
      onPresentCb = cb || null;
    },
    captureFrame,
    captureSplatGBuffer,
    setOffline,
    isOffline,
    // ── #710 — render-ownership lock (app-level mutual exclusion) ─────────
    // The primitive the app's export/record/animate entry points key off so a
    // still Save, a motion export, Record and the thumbnail batch can never
    // interleave on the one canvas/Globals. Contract:
    //   tryAcquireRender(owner) → token (number) or null when already held.
    //     `owner` is a short diagnostic tag ("still", "motion-export", …).
    //     Sync try-acquire: it does NOT wait out an in-flight pump frame —
    //     callers that want that do `await drainRender()` first (a rAF
    //     macrotask can't preempt the microtask, so the handoff is atomic).
    //   releaseRender(token) → boolean. Releases ONLY when the token matches
    //     the live hold (a stale release is a no-op, returns false) and then
    //     kicks the pump if a frame invalidated while the lock was held.
    //   renderOwner() → the current owner tag, or null when free. The pump's
    //     own transient holds show as "pump"/"pump-accum"; export holds as
    //     the tag their caller passed. Also surfaced on renderInfo().
    //   drainRender() → Promise resolving once nothing holds the lock (i.e.
    //     the in-flight frame's finally has run). Resolves immediately when
    //     free.
    // Core's own export paths (stillBlob/stillBlobTiled/captureFrame/thumbs)
    // acquire through the same lock, so an app-side hold excludes them too —
    // a second claimant gets an exception, never silent interleaving.
    tryAcquireRender,
    releaseRender(token) {
      const ok = releaseRenderToken(token);
      // A frame invalidated while the app held the lock parked in needsDraw
      // (scheduleDraw gates on busy) — hand the pump back.
      if (ok && needsDraw && !offline) scheduleDraw();
      return ok;
    },
    renderOwner,
    drainRender,
    // Render primitives (issue #77 — core owns no DOM): the engine renders
    // pixels only. stillBlob → a PNG Blob (app turns it into a download);
    // thumbTileCached/renderThumbTile/beginThumbs/endThumbs → the thumbnail
    // grid's per-tile pixels (app builds + owns the grid markup).
    stillBlob,
    stillBlobTiled, // TILED_EXPORT PR-2 — >4096 via an N×M tile grid
    tiledExportPlan, // grid + time estimate for the picker, before committing
    thumbTileCached,
    thumbTileBlank, // #724 — cached blankness verdict, no app-side re-decode
    renderThumbTile,
    warmThumbTile, // slow-GPU / host rule: await a tile's compile OUTSIDE the thumb hold
    thumbTileNeedsWarm, // W7-4a round 3: "would warmThumbTile compile?" — the drain drops its hold only then
    beginThumbs,
    endThumbs,
  };
}
