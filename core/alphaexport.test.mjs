// #428 item 2 — transparent-background PNG export (WebGPU tier only). CI has
// no GPU context ("WGSL is compiled nowhere in CI"), so this is a source-level
// regression pinning the exact alpha contract instead of a rendered-pixel
// check: a true miss (empty sky) writes alpha 0, a hit stays fully opaque
// (including the confidence-faded "soft hit" grazing case, which shares the
// same hit-path return), the post pass carries the HDR alpha through instead
// of re-hardcoding 1.0, and the readback in renderer.js/preview.js forces
// alpha back to fully opaque for every caller that hasn't explicitly opted
// in — so this feature can't silently change any EXISTING captureFrame
// consumer (thumbnails, mp4 frames, splat capture, etc.).
//
// Run: node --test core/alphaexport.test.mjs
import assert from "node:assert/strict";
import { test } from "node:test";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { buildWGSL, buildPostWGSL } from "./shader.js";

test("#428: a true miss (sky ray) writes alpha 0 in the generated march shader", () => {
  const src = buildWGSL({});
  assert.match(
    src,
    /return vec4f\(skyOut, 0\.0\);/,
    "miss path must write alpha 0 so renderToImage can expose real transparency",
  );
});

test("#428: the hit-surface return is untouched — still fully opaque", () => {
  const src = buildWGSL({});
  assert.match(
    src,
    /return vec4f\(max\(col, vec3f\(0\.0\)\), 1\.0\);.*linear HDR out/,
    "hit pixels (including soft/grazing hits, which share this return) must stay alpha 1",
  );
});

test("#428: the post pass carries the HDR sample's alpha through, not a hardcoded 1.0", () => {
  const src = buildPostWGSL();
  assert.match(src, /let hdrSample = textureLoad\(hdr, vec2i\(pos\.xy\), 0\);/);
  assert.match(src, /return vec4f\(o, hdrSample\.a\);/);
  assert.doesNotMatch(
    src,
    /return vec4f\(o, 1\.0\);/,
    "post pass must not silently re-opaque the alpha the march pass computed",
  );
});

test("#428: renderToImage forces alpha back to opaque unless the caller opts in", () => {
  const src = readFileSync(
    fileURLToPath(new URL("./renderer.js", import.meta.url)),
    "utf8",
  );
  assert.match(
    src,
    // overlayDt (Field streamlines lab, PR #656) trails the original list; its
    // 0 default means every existing caller keeps a byte-identical frame.
    /async function renderToImage\(\s*W,\s*H,\s*samples = 1,\s*wantAlpha = false,\s*bakeDOF = true,[\s\S]{0,900}?overlayDt = 0,?\s*\)/,
    "wantAlpha must default to false — existing callers (0-arg/3-arg) stay opaque",
  );
  // The streamlines overlay must never leak into an alpha export (additive
  // glow has no coverage — it would silently vanish on re-composite).
  assert.match(
    src,
    /if \(overlayDt > 0 && !wantAlpha && stream\?\.on\)/,
    "the offline overlay composite must be gated on overlayDt AND !wantAlpha",
  );
  assert.match(
    src,
    /out\[d \+ 3\] = wantAlpha \? src\[s \+ 3\] : 255;/,
    "the readback must gate real alpha behind wantAlpha, forcing 255 otherwise",
  );
});

test("#428: preview.js's captureFrame threads opts.alpha into renderToImage", () => {
  const src = readFileSync(
    fileURLToPath(new URL("./preview.js", import.meta.url)),
    "utf8",
  );
  // The call grew the streamlines overlayDt tail arg (PR #656) — the alpha
  // threading is unchanged, and the overlay arg itself re-guards on
  // !opts.alpha so a transparent capture can never carry the overlay.
  assert.match(
    src,
    /renderer\.renderToImage\(\s*W,\s*H,\s*samples,\s*!!opts\.alpha,/,
  );
  assert.match(
    src,
    /streamOn && !opts\.alpha \? opts\.streamDt \|\| 1 \/ 30 : 0,/,
    "offline overlay frames must inherit the live toggle, on a fixed virtual dt",
  );
});

// #509 — Plain Save PNG snapshot: the flythrough/animate drawer's transparent
// export (#428/#482) was scoped to that drawer only; stillBlob (the plain
// single-frame Save) had no alpha option at all. Same source-level pinning
// strategy as the #428 tests above (no GPU in CI).
test("#509: renderToImage's bakeDOF param defaults true and gates the per-sample lens jitter", () => {
  const src = readFileSync(
    fileURLToPath(new URL("./renderer.js", import.meta.url)),
    "utf8",
  );
  assert.match(
    src,
    /const \[lx, ly\] = i === 0 \|\| !bakeDOF \? \[0, 0\] : lensSample\(i\);/,
    "a sample past the first must drop its lens offset when bakeDOF is false, " +
      "matching stillBlob's own DOF-convergence gate",
  );
});

test("#509: stillBlob's alpha branch reuses renderToImage instead of the presented-canvas readback", () => {
  const src = readFileSync(
    fileURLToPath(new URL("./preview.js", import.meta.url)),
    "utf8",
  );
  assert.match(
    src,
    /if \(opts\.alpha && renderer\.renderToImage\) \{/,
    "stillBlob must route opts.alpha through renderToImage — canvas.toBlob() on " +
      'the presented (alphaMode:"opaque") canvas can never carry real alpha',
  );
  assert.match(
    src,
    /renderer\.renderToImage\(\s*W,\s*H,\s*STILL_SAMPLES,\s*true,\s*bakeDOF,?\s*\)/,
    "the alpha path must pass its own bakeDOF-gated STILL_SAMPLES + wantAlpha:true",
  );
});

test("#509: stillBlobAlpha still embeds opts.metadata (the PNG must re-open like every other save)", () => {
  const src = readFileSync(
    fileURLToPath(new URL("./preview.js", import.meta.url)),
    "utf8",
  );
  assert.match(
    src,
    /return embedMetaIfAny\(blob, opts\.metadata\);/,
    "a transparent save must still carry the #c= formula/share-URL metadata",
  );
});

// ── #906: the sky-static fold's compose hook ────────────────────────────────
// The symmetry fold keeps the sky still behind the folded shape by composing
// from TWO raw readbacks before the PNG encode: the straight-alpha shape and
// a sky layer. composeStill and stillLayers are the module-level contracts
// (behavioural, over injected primitives — no GPU); the routing pin below is
// the wiring only a live GPU reaches.

test("#906: composeStill hands the hook the readback objects themselves and encodes what it returns", async () => {
  const { composeStill } = await import("./preview.js");
  const shape = { width: 2, height: 1, data: new Uint8ClampedArray(8) };
  const sky = { width: 2, height: 1, data: new Uint8ClampedArray(8) };
  const canvas = { width: 2, height: 1, convertToBlob: async () => null };
  const seen = [];
  const out = await composeStill(
    shape,
    sky,
    async (s, k) => {
      seen.push(s, k);
      return canvas;
    },
    () => assert.fail("no error to report"),
  );
  assert.equal(
    seen[0],
    shape,
    "the hook sees the RAW shape readback (identity, no copy)",
  );
  assert.equal(seen[1], sky, "…and the sky layer");
  assert.equal(out, canvas, "a truthy result is what gets encoded");
});

test("#906: composeStill keeps the raw readback when the hook is absent, returns nothing, or throws", async () => {
  const { composeStill } = await import("./preview.js");
  const shape = { width: 1, height: 1, data: new Uint8ClampedArray(4) };
  assert.equal(
    await composeStill(shape, null, undefined),
    shape,
    "no hook → raw",
  );
  assert.equal(
    await composeStill(shape, null, async () => null),
    shape,
    "null → raw",
  );
  assert.equal(
    await composeStill(shape, null, async () => undefined),
    shape,
    "undefined → raw",
  );
  const errors = [];
  const boom = new Error("compose blew up");
  assert.equal(
    await composeStill(
      shape,
      null,
      async () => {
        throw boom;
      },
      (e) => errors.push(e),
    ),
    shape,
    "a throw → raw, never fatal",
  );
  assert.deepEqual(errors, [boom], "…and the throw is reported, once");
  assert.equal(
    await composeStill(shape, null, async () => {
      throw boom;
    }),
    shape,
    "a throw with no reporter is still not fatal",
  );
});

test("#906: stillLayers marches the SKY layer with a ZERO step budget (opaque), then the shape with the caller's own budget (alpha)", async () => {
  // The layered still (stillBlobLayered) renders the same frame twice into an
  // owned tile target: first with steps 0 — the march loop never runs, `hit`
  // stays false, every ray takes the miss path, so the readback is the
  // background as the shape would have occluded it — read back opaque; then
  // with the real budget, read back with the shader's hit/miss alpha. The
  // sequence is the contract, over injected render primitives (no GPU).
  const { stillLayers } = await import("./preview.js");
  const q = { steps: 314, eps: 0.001, deScale: 0.85, scale: 1, cheap: false };
  const log = [];
  const r = await stillLayers({
    q,
    W: 2,
    H: 1,
    march: async (qq, layer) => {
      log.push(["march", qq, layer]);
    },
    read: async (wantAlpha) => {
      log.push(["read", wantAlpha]);
      return { data: new Uint8Array(8).fill(wantAlpha ? 7 : 9), blank: false };
    },
  });
  assert.deepEqual(
    log.map((e) => (e[0] === "march" ? `march:${e[2]}` : `read:${e[1]}`)),
    ["march:sky", "read:false", "march:shape", "read:true"],
    "sky layer first (opaque read), shape second (alpha read)",
  );
  assert.equal(
    log[0][1].steps,
    0,
    "the sky layer marches with a ZERO step budget",
  );
  assert.deepEqual(
    { ...log[0][1], steps: q.steps },
    q,
    "…and every other quality knob (eps, deScale, scale) exactly as the shape's",
  );
  assert.equal(
    log[2][1],
    q,
    "the shape marches with the caller's own q — the real budget is restored",
  );
  assert.equal(r.sky.width, 2);
  assert.equal(r.sky.height, 1);
  assert.equal(r.sky.data[0], 9, "the sky layer is the opaque readback");
  assert.equal(r.shape.data[0], 7, "the shape is the alpha readback");
  assert.equal(r.skyBlank, false);
  assert.equal(r.shapeBlank, false);
});

test("#906: stillLayers reports a blank readback of EITHER layer instead of composing over nothing", async () => {
  const { stillLayers } = await import("./preview.js");
  const r = await stillLayers({
    q: { steps: 100 },
    W: 1,
    H: 1,
    march: async () => {},
    read: async (wantAlpha) => ({ data: new Uint8Array(4), blank: !wantAlpha }),
  });
  assert.equal(
    r.skyBlank,
    true,
    "an all-zero OPAQUE readback is the never-rendered signature",
  );
  assert.equal(r.shapeBlank, false);
  // Review round 3: the verdict must see the SHAPE readback too — under alpha
  // 0 it carries the sky's own colour, so an all-zero shape read with a
  // non-blank sky means the shape pass never resolved.
  const r2 = await stillLayers({
    q: { steps: 100 },
    W: 1,
    H: 1,
    march: async () => {},
    read: async (wantAlpha) => ({ data: new Uint8Array(4), blank: wantAlpha }),
  });
  assert.equal(r2.skyBlank, false);
  assert.equal(r2.shapeBlank, true, "a blank shape readback is reported on its own");
  const src = readFileSync(
    fileURLToPath(new URL("./preview.js", import.meta.url)),
    "utf8",
  );
  const layered = src.slice(
    src.indexOf("async function stillBlobLayered("),
    src.indexOf("async function accumulateStill("),
  );
  assert.match(
    layered,
    /if \(deviceLost \|\| skyBlank \|\| shapeBlank\)/,
    "the layered still fails on a blank readback of EITHER layer",
  );
});

test("#906: stillBlob routes a compose-only caller to the layered (banded, owned-target) still; the transparent export stays on renderToImage", () => {
  // The transparent export (#509, opts.alpha) keeps its unbanded renderToImage
  // path untouched; a caller that composes (opts.compose, no alpha) takes the
  // layered path, which renders through accumulateStill into a tile target —
  // the same banded, fenced, watchdog-safe loop the opaque still uses — so a
  // heavy 4096² fold+sky Save never gives up #212/#460's protection.
  const src = readFileSync(
    fileURLToPath(new URL("./preview.js", import.meta.url)),
    "utf8",
  );
  const alphaAt = src.indexOf("async function stillBlobAlpha(");
  const alphaFn = src.slice(alphaAt, src.indexOf("\n  }\n", alphaAt));
  assert.doesNotMatch(
    alphaFn,
    /compose/,
    "stillBlobAlpha knows nothing of compose (#509 path untouched)",
  );
  const layered = src.slice(
    src.indexOf("async function stillBlobLayered("),
    src.indexOf("async function accumulateStill("),
  );
  assert.match(
    layered,
    /renderer\.createTileTarget\(W, H\)/,
    "renders into an owned target",
  );
  assert.match(
    layered,
    /await accumulateStill\(\{/,
    "…through the banded, fenced export loop",
  );
  assert.match(layered, /settleBands\(\)/, "…with the export-size band count");
  // Review round 3: the SKY layer is banded too — its march is a no-op but
  // its per-ray sky shading (aurora, nebula) is not, and an unbanded 4096²
  // dispatch of it is what #212/#460 banded the still against.
  assert.match(
    layered,
    /bands, \/\/ both layers/,
    "both layers run the same settleBands() count",
  );
  assert.doesNotMatch(
    layered,
    /bands: skyLayer \? 1 : bands/,
    "the sky layer must not run unbanded",
  );
  assert.match(
    layered,
    /await stillLayers\(\{/,
    "…in the stillLayers sequence pinned above",
  );
  assert.match(
    layered,
    /await composeStill\(/,
    "…and composes before the encode",
  );
  assert.match(layered, /return embedMetaIfAny\(blob, opts\.metadata\);/);
  const at = src.indexOf("async function stillBlob(opts = {})");
  const dispatch = src.slice(at, at + 8000);
  assert.match(
    dispatch,
    /if \(opts\.alpha && renderer\.renderToImage\)/,
    "alpha → renderToImage, as before",
  );
  assert.match(
    dispatch,
    /!opts\.alpha &&\s*typeof opts\.compose === "function" &&\s*renderer\.createTileTarget/,
    "compose without alpha → the layered path, WebGPU only",
  );
  // And the march loop really is a no-op at ctrl.w = 0: the soft-hit clause
  // needs lastD below the hit shell, and lastD starts at 1e9.
  const shader = readFileSync(
    fileURLToPath(new URL("./shader.js", import.meta.url)),
    "utf8",
  );
  assert.match(shader, /let maxSteps = G\.ctrl\.w;/);
  assert.match(shader, /var lastD = 1e9;/);
  assert.match(
    shader,
    /if \(!hit && steps >= maxSteps && lastD < eps \* t \* 8\.0\)/,
  );
});
