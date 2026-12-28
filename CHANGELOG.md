# Changelog

All notable changes to the **Fractbox Engine** are documented here. The engine
is versioned [semver](https://semver.org)-style; the canonical version lives in
[`core/version.js`](core/version.js).

- **MAJOR** — breaking change to the op-list JSON, operator keys, or public API
- **MINOR** — new operators or render backends, backward-compatible
- **PATCH** — render-correctness / bug fixes, no API change

This is a one-way mirror; entries track the engine surface (`core/` + demo), not
the private app that builds on it.

## 0.10.0 — 2026-12-22

The engine as it ships in Fractbox 1.7: a read-only orthographic accessor, the
compile-hold announce on two more paths, a per-parameter import clamp that
lets older saves with values past a slider load as saved (within a wide bound),
and FORMULA_JSON v2. No
operator was added, removed or renumbered (68 operators, same keys, ids and
parameter names as 0.9.0; each parameter object gains a `clampClass`, and three
a `hardMax`), no export was removed, and `buildWGSL` text is byte-identical for
every preset (117, the same catalogue as 0.9.0). What a default consumer sees:
saved formulas whose values sit past a slider but inside the new import bound
now load as saved instead of clamped, and `validate` no longer reports an
`out-of-range` warning for such a value (`translate (0, -9, -15.63)` gave two
in 0.9.0 and gives none); `validate` reports `SPEC_VERSION` `"2"`; and, only if
it wires `onCompileHold`, a "compiling" announce at boot and while the renderer
is busy, with a third argument.

### Added

- **`preview.getOrtho()`** (`core/preview.js`) — a read-only accessor for the
  orthographic half-height (`0` = perspective), the counterpart of the existing
  `isOrtho()`. An ortho view's wheel zoom scales that half-height alone, so a
  caller that stores and restores a camera cannot recover it from
  `dist·tan(fov/2)`. It reads one local and touches no render path: no shader
  text, uniform or bind-group layout changes.

### Changed

- **`onCompileHold` is announced on two more paths, and its announce carries a
  third argument** (`core/preview.js`). The callback is now
  `onCompileHold(active, kind, meta)`, with `meta = { boot, busy }` on the
  announce and nothing on the release (`onCompileHold(false)`), as before.
  - **At boot.** The hold for the first formula used to be silent (the
    announce was skipped until a frame had been drawn); it is announced now,
    with `meta.boot === true`, one animation frame before its compile is
    kicked. A consumer that shows a "compiling" hint from this callback will
    now show it during boot too. To keep the 0.9.0 behaviour, read
    `meta?.boot` on the announce and ignore the matching release as well. The
    release carries no `meta`, so `meta.boot` throws there (inside the render
    pump, which then stops drawing until something requests another draw), and a
    bare `meta?.boot` check would still pass on a release 0.9.0 never sent for
    that hold:

    ```js
    let skipRelease = false;
    const preview = await createPreview(canvas, {
      onCompileHold(active, kind, meta) {
        if (active) {
          skipRelease = !!meta?.boot;
          if (!skipRelease) showHint(kind);
        } else if (skipRelease) skipRelease = false;
        else hideHint();
      },
    });
    ```

    One difference remains: a formula picked before the first frame has finished
    is also tagged `boot`, so this hides a hint that 0.9.0 would have shown.
  - **While the render token is held.** A `setFormula` / `setColoring` that
    needs a new variant while a frame, a still or a thumbnail batch owns the
    renderer used to be announced only when the owner released. It is now
    announced on the next animation frame, with `meta.busy === true`: from a
    `requestAnimationFrame` armed by the push, or from the pump's own `busy`
    return when a pump was already scheduled. The compile itself still starts
    when the pump is free, so a busy hold lasts as long as the owner does — a
    whole Save or thumbnail batch, not one frame — before its compile even
    begins; do not read its duration as a compile time. The announce is a
    prediction (`needsCompile()`): if the variant turns out to be warm, the
    hold is released without a compile. The verdict is cached per
    `setFormula` / `setColoring` call, so a parked pump does not rebuild it on
    every tick. The pick-to-frame log (`getSkipLog()`) marks it
    `announce-busy`.

  A two-argument handler keeps working. No shader text, uniform or bind-group
  layout changes: the emitted WGSL is byte-identical to 0.9.0 for all 117
  presets (specialized and general variants, default and heavy coloring).

- **`validate` accepts the `fractbox` extension namespace** (`core/validate.js`).
  FORMULA_JSON v2 (`docs/spec/FORMULA_JSON.md` §10.1) reserves one first-party
  top-level key, `fractbox`, for the Fractbox app's "everything" export (the
  scene's share container and its look). The validator no longer warns that it
  is "dropped on import" on any document shape. `sanitizeFormula` still rebuilds
  from known fields and drops the key (its import clamp changes separately,
  under Fixed), so a consumer that imports through the engine never sees it;
  `opListJSON` /
  `stripForExport` are unchanged.
  `SPEC_VERSION` is now `"2"`.

### Fixed

- **Saved formulas with out-of-slider values load as saved, within a wide
  bound** (#697).
  0.5.0's import clamp (#538) pulled every operator parameter to its slider
  range, so a formula saved before it with `translate (0, -9, -15.63)`,
  `cylinderFold` FixedRadius 3.85 or `absOffsetFold` -10 loaded as a different
  fractal. Every operator parameter now declares a `clampClass` in the registry
  (`core/operators.js`): `"offset"` parameters (additive, positional, angular)
  clamp only at a wide bound that is never tighter than the registry range
  (±100: lower edge 10⁻⁴ / 0 / min(`min`, −100) by the registry `min`, upper
  edge max(`max`, 100) — a magnitude heuristic, not an overflow guarantee: it
  only makes f32 overflow before the bailout hard to reach by accident);
  `"bounded"` parameters (scale, powers, selectors, every multiplier
  driver) keep the registry range, or an explicit `hardMin` / `hardMax` — the
  `sphereFold` / `cylinderFold` `FixedRadius` now admit up to 8 (with
  `MinRadius` >= 0.05, k <= 25 600) and `varyScale`'s up to 3.5 (its w
  factor is k times up to 5). A parameter with no `clampClass` falls
  back to the strict range. `core/sanitize.js` exports `clampParam` and
  `paramBounds` / `OFFSET_WIDE`. Past the bound a value is still clamped:
  `scale` 4.5, `mandelbulbPower` 20 and `translate` −150 load as 4, 16 and
  −100. The validator's `out-of-range` warning follows the import bound: a value
  past the slider but inside it (`translate (0, -9, -15.63)`: two warnings in
  0.9.0, none now) is no longer reported. Past it the warning gives the import
  limit, and the slider range too where the two differ. Producers are still asked to stay within
  `min` … `max` (`docs/spec/FORMULA_JSON.md` §3.3); the wide bound is a
  tolerance for reading old documents. No operator, key, id or emitted shader text
  changed; each parameter object in `OPERATORS` gains the `clampClass` field,
  and those three `FixedRadius` parameters a `hardMax`.

### Tests

- `core/isoprojection.test.mjs` (Tiny Planet / 360° suspend and restore around
  an orthographic view, against the GPU stub), and extensions to the
  preview-pump (compile-hold announce), sanitize (import clamp classes) and
  validate suites.

## 0.9.0 — 2026-10-23

The engine as it ships in Fractbox 1.6: mesh-extraction building blocks, WebGL2
formula-morph and coloring-crossfade parity, in-place WebGPU device recovery,
a slow-compile policy layer, and eight new presets. The op-list JSON is
unchanged and no operator was added, removed or renumbered (68 operators, same
keys, ids and parameter names as 0.8.0); no export was removed. Share links
gain one reserved section tag. Emitted shader text for existing formulas is
unchanged except in one case, below.

### Changed

- **Share codec: `TAG.SYMMETRY = 0x0f` is reserved** (`core/sharecodec.js`);
  the next free id is `0x10`. The engine itself does not read or write the
  section: it is the app layer's carrier for the Symmetry fold of a plain
  formula. A decoder built on 0.8.0 skips the unknown tag by container length
  and renders the unfolded formula. Every existing tag value is unchanged, and
  a link that carries no fold is byte-identical to before.
- **`ByteWriter.zigzag` saturates** to the int32 range (`core/sharecodec.js`).
  It used to wrap an out-of-range value to an unrelated int32, so a very large
  typed magnitude decoded as a different number; it now decodes at the
  boundary. In-range values encode as before.
- **Emitted shader text: one case changed** (`core/shader.js`,
  `core/shader_gl.js`). With the ENVX star environment on *and* the TINY PLANET
  or 360° EQUIRECT projection on, the star disc is sized to one primary pixel
  of that projection and the whole-sky star population is thinned to the 42°
  window's stars-per-pixel (`starSpan` / `starThin` in the emitted source).
  Those scenes render differently, deliberately: the disc used to be sized
  from the perspective fov, which these projections ignore (sub-pixel dots
  under equirect). Every other
  combination emits byte-identical text. This was checked by hashing
  `buildWGSL` for the 109 presets that exist in both 0.8.0 and 0.9.0 and
  `buildFragGL` for the 68 flat ones across seven option sets (plain, envx,
  planet, planet+envx, equirect, equirect+envx, and a combined
  neon/aurora/grade/thin-film/clip set): only the planet+envx and
  equirect+envx sets differ. The `core/__fixtures__/frag_*.glsl` goldens did
  not change.
- **Live frames no longer block on a cold compile** (`core/renderer.js`,
  `core/preview.js`). Once a frame has been drawn live, a frame whose march
  variant is not yet compiled starts the compile asynchronously and draws an
  already-compiled stand-in (the picture is briefly missing the unpredicted
  feature) instead of building the pipeline synchronously. The renderer gains
  `ensureMarchWarm()` and `marchDeferred()`, and `march-deferred` /
  `march-deferred-landed` diag events; the preview repaints when the variant
  lands. Boot still waits on the sync build, thumbnails keep the sync build,
  and exports (`stillBlob`, tiled stills, `drawAccum` / `drawMarchBand` with
  the new `exact` option) await the exact variant and never draw a stand-in.
  The emitted shader text is not affected.
- **WebGPU device loss is recovered in place** (`core/preview.js`,
  `core/renderpolicy.js`, `core/renderer.js`). A non-"destroyed" loss used to
  fall straight to the ASCII tier through `onGpuDead`. The preview now
  re-creates the device on the same canvas, at most `DEVICE_RECOVER_MAX` (2)
  times per session and only when the previous recovery is at least
  `DEVICE_RECOVER_STABLE_MS` (120 s) old, with the re-attach bounded by
  `DEVICE_RECOVER_ATTACH_MS` (15 s). A software adapter (WARP / SwiftShader), no
  adapter, a second loss during recovery or an exhausted budget still demote
  to ASCII and call `onGpuDead`. A recovery is deferred while an export holds
  the render lock. New `createPreview` option `onGpuRecovered(attempt)`;
  `createRenderer` returns `dispose()`; the pure verdict is exported as
  `deviceLossVerdict`.
- **`renderThumbTile` can return `null`** (`core/preview.js`) when the device
  is lost or recovering, or, if the consumer has called `setSlowGpu(true)`,
  for a cold tile whose variant is not compiled. The caller keeps its
  placeholder. `publish/engine/previewDom.js` (the demo's grid filler) now
  skips a `null` instead of setting `src="null"`.
- **Thumbnail tiles are neutral** (`core/preview.js`). A tile render forces the
  live-only view state off (orthographic height, tiny planet, 360°, formula
  morph, coloring crossfade, debug view, the touch wall-band cap), so a tile
  rendered while one of those is active no longer caches it. The iteration
  count is capped at what the preset's own camera earns rather than the live
  camera's auto-detail, which matters on the 4-iteration Ćilim presets.
- **Surprise rejects blank frames** (`core/random.js`, `core/vary.js`). The
  seeded half of `randomFormula` (the preset-seeded draws) now also requires a visible figure from the
  roll's own camera (`framesVisible`, a 40×20 CPU march), because the numeric
  oracle alone passed rolls that rendered an empty sky. `randomFormula` takes
  `{ aspect }` so the probe frames for the stage's aspect. The recipe half is
  unchanged.
- **Formula names and notes drop bidi controls** (`core/sanitize.js`,
  `core/validate.js`). `sanitizeFormula` removes the Unicode bidirectional
  formatting characters (LRM/RLM, LRE/RLE/PDF/LRO/RLO, LRI/RLI/FSI/PDI) from
  `name` and `note`; they were zero-width and could make a displayed name lie
  about its content. `validate` reports them under the existing
  `control-chars` warning, whose message is reworded. `SPEC_VERSION` is
  unchanged. `core/glslImport.js` and `core/validate.js` now take the 60
  character name cap from `sanitize.MAX_NAME` (same value).
- **`brickFold` help text** (`core/operators.js`): the blurb and the `CellX`
  tip now explain that tiling the axis a Menger-style stack escapes along
  (X) makes every orbit bounded and the picture goes solid. Text only; no
  parameter, range or default changed.
- **`core/exportjob.js`**: `format` accepts `"stl"` beside `"ply"` and `"spz"`.
  The engine only validates the value; see the mesh modules below.
- `makeDE`'s single-orbit closure moved to `cpuorbit.js` as `makeOrbitDE`
  (`core/cpu.js` delegates to it unchanged), so the generator gate can march
  the same closure without importing the render tier.

### Added

- **Eight Ćilim presets** (`core/oplist.js`): Kornjača, Đul, Krst s kukama,
  Češalj, Grana, Sofra, Kutija and Zvezda. The catalogue goes from 109 to 117
  formulas. Each is an ordinary op-list built from existing operators: a thin-Z
  Julia formula at 3-4 iterations, framed top-down. The app ships the Ćilim
  weaving feature as a preview behind `?cilim=1`; the engine adds only these
  formulas.
- **Mesh-extraction modules**, all pure and GPU-free, and not imported by any
  other engine module: `core/meshextract.js` (`extractSurface`, `MeshExtractError`;
  Surface Nets over a dense signed-distance grid, with a halo row so slabs meet
  without gaps), `core/meshslab.js` (`planZSlabs`, `maxSingleSlabN`,
  `SLAB_QUANTUM_DEFAULT`), `core/meshweld.js` (`weldVertices`),
  `core/meshtopo.js` (`edgeCountsWelded`, `signedVolume`,
  `connectedComponents`, `eulerCharacteristic`), `core/meshconv.js`
  (`CONVENTIONS`, `determinant3`, `applyConvention`), `core/meshwrite.js`
  (`writeStlBinary`, `readStlTriangleCount`) and `core/meshfillcpu.js`
  (`fillGridCPU`, `cornerWorld`; a CPU oracle built on `makeDE` for testing a
  GPU fill, not a shipped render tier). `core/limits.js` gains
  `MESH_TIER_DRAFT` / `MESH_TIER_STANDARD` / `MESH_TIER_FINE` (128 / 256 / 384
  voxels per axis), `MESH_STORAGE_BINDING_FLOOR` and `MESH_GRID_N_FLOOR`. There
  is no GPU grid fill in `core/`; nothing in the renderers calls these.
- **WebGL2 formula morph and coloring-mode crossfade**
  (`core/renderer_gl.js`, `core/shader_gl.js`). The WebGL2 renderer gains
  `writeMorph(opsA, opsB)`, the GLSL twin of the WebGPU morph: a convex blend
  of the two distance fields, keyed by the pair's op sequences so the
  timeline's midpoint swap does not relink. `buildFragGL` gains the options
  `morph: { ops }` and `colorBlend`, with `UNIFORM_TABLE_MORPH` and
  `UNIFORM_TABLE_COLORX` exported; both throw if combined with `emit`
  (a transition is not an artifact). `core/capturesettle.js` already keyed
  the morph path on the renderer having `writeMorph` (WebGPU only); the WebGL2
  renderer now has one. On the WebGL2 tier a timeline or
  Wander transition now blends where it used to hold the old formula and
  coloring mode and then snap; the CPU/ASCII tier still hard-cuts. Programs
  built without the options are byte-identical. A morph pair whose B side
  contains a seam op arms the seam channel for the whole program.
- **Slow-compile policy** (`core/renderer.js`, `core/preview.js`,
  `core/renderpolicy.js`). The serializing policy is opt-in: a consumer that
  calls none of the setters or options below keeps 0.8.0's parallel warm
  queueing. Some of it is always on, for every consumer:
  `createRenderer` wraps `device.queue.submit` once per device (to stamp
  `lastSubmitAt`); compile records carry the new fields listed under
  Diagnostics; every async compile runs the `compileGap` paint-gap probe and,
  past 10 s, emits `slow-compile-inflight`; every warm arms a 120 s timer that
  emits `warm-stall`; and the #908 stand-in draw (above) changes which variant
  a live frame uses while a compile is in flight. A consumer with `onTrouble`
  / `onGpuTrouble` wired will see the two new events.
  - `renderer.setSlowGpu(flag)` serializes async pipeline warms: one at a time,
    the compile a frame is waiting on jumps the queue (`urgent`, at most 2
    urgent at once), pending speculative warms are capped at 8 (oldest
    dropped), and a compile that never settles releases its slot after 120 s.
    `prewarmMarchFor` / `prewarmGeneralFor` take `{ urgent }`.
    `renderer.setPreferSpecialized(on)` makes a cold browse build the
    per-preset variant instead of the shared general one.
  - `preview.setSlowGpu(flag)` / `slowGpu`, `setBrowseStrategy(strategy)` /
    `browseStrategy`, and the `createPreview` options `preferSpecialized`,
    `browseStrategy` (`"specialized"` | `"general"`), `hostRule` and `host`
    (`host.os` overrides `detectHostOS`; a test/consumer injection). With
    `hostRule`, `bootRacePolicy(tier, { os, backend })` makes a Windows +
    WebGPU host skip the boot-time race of the general variant and browse
    specialized-first for the session; `detectHostOS` classifies the host.
    `getCapability()` gains `host` and `boot`.
  - `warmThumbTile(p, look, opts)` and `thumbTileNeedsWarm(p, look, opts)` let
    a tile drain await a tile's compile outside the thumbnail hold.
  - Diagnostics: compile records gain `t0`, `concurrent`, `bytes` and the
    paint-gap fields from the new `core/compilegap.js` (`createGapTracker`,
    the shared `compileGap`); `getInFlightCompiles()` (on both the renderer and the
    object `createPreview` returns), `lastSubmitAt` (renderer only),
    `markPick()` and `getSkipLog()` (the `createPreview` object only); new diag
    events
    `slow-compile-inflight`, `warm-stall`, `warm-deescalated`,
    `warm-dropped` and `device-recovered`; the `device-lost` and
    `device-lost-fallback` events carry in-flight compiles and
    `msSinceSubmit`. `createRenderer` accepts `compileDelayMs` (a dev knob that
    holds each async compile) and `compileGap` (injectable); `createPreview`
    accepts `compileDelayMs` and `gpu` (a `navigator.gpu`-like provider).
    `generalFeat` / `generalKey` are exported from
    `core/renderer.js`. `preview.simulateDeviceLoss()` is a test seam.
- **Layered stills** (`core/preview.js`). `stillBlob` accepts
  `compose(shape, sky)`: the shape readback (alpha 0 on a miss) and a zero-step
  sky readback of the same frame go to the caller before the PNG encode, so a
  compositor can stamp a transformed shape over the untransformed sky. A falsy
  result, a missing hook or a throw falls back to the raw shape. WebGPU only,
  banded and fenced like the opaque still, and trimming the HDR/accumulation
  bundle cache either side of the save when the still is larger than the live
  canvas, as the opaque save does; the transparent export is unchanged. `composeStill` and `stillLayers` are exported for testing.
- **Frame probe** (`core/evaluate.js`, `core/vary.js`).
  `evaluate.frameCoverage(formula, { cols, rows, aspect, floor })` returns the
  hit fraction of a CPU march from the formula's own camera (or `null` when it
  has no verdict: no camera, a scene, an unsupported op). `vary.framesVisible`
  wraps it against `FRAME_INK_FLOOR` (0.02), and `soundCandidate` takes
  `{ frame, aspect }`.
- `sanitize.cleanText` and `sanitize.MAX_NAME` are exported.

### Fixed

- **WebGL2 context loss** (`core/preview.js`). A `webglcontextlost` that is not
  followed by a restore within 15 s now demotes to ASCII at any frame; before,
  the check ran only for the first few frames and a late eviction left the
  canvas frozen. A compile or link fault after something has already linked is
  treated as local to that formula and no longer counts against the tier.
- **Camera loads** (`core/preview.js`): `frameTo` cancels a leftover orbit
  coast, so a snapped pose is no longer walked off by the next frame.

### Tests

- `core/slowgpu.test.mjs`, `core/thumbneutral.test.mjs`,
  `core/compilegap.test.mjs`, `core/glmorph.test.mjs`, seven `core/mesh*.test.mjs`
  files, and extensions to the preview-pump, renderer-diag, render-policy,
  alpha-export, sharecodec, sanitize, vary and ENVX suites, with a GPU stub in
  `core/__fixtures__/stubgpu.mjs`.

## 0.8.0 — 2026-10-01

The engine as it ships in Fractbox 1.5: a hardening release with a few
additive APIs and one share-codec tag move. No operator keys were added or
removed and the op-list JSON is unchanged. Some formulas do render
differently, deliberately — see the emitter pass below.

### Changed

- **Share codec: `TAG.SHAPES2` moved from `0x0c` to `0x0e`**
  (`core/sharecodec.js`). It was cut at `0x0c` alongside `HYBRID_N`, and the
  two collided. Links encoded from now on carry `0x0e`. A decoder built on
  0.7.0 skips the new tag by container length, so it renders such a scene with
  its leaf-overflow params (sp4..sp7) at their defaults. To read *older* links,
  treat a `0x0c` section as `SHAPES2` when an `OBJECTS` section is present, and
  as `HYBRID_N` otherwise.
- **`unpackContainer` is first-wins on a duplicate tag** (was last-wins). Real
  encoders never write a tag twice, so no genuine link changes; a crafted
  trailing section can no longer shadow the real one.
- **Exports refuse to interleave.** `stillBlob`, `stillBlobTiled` and
  `captureFrame` take a render-ownership token. An export that overlaps another
  export, or starts while a thumbnail batch is running, now throws
  `render busy: … refused` instead of sharing the renderer mid-frame. A
  thumbnail batch that starts while an export holds the lock does not throw:
  it renders unbracketed. `beginThumbs()` now returns a Promise (it returned
  nothing in 0.7.0).
- **Emitter pass** (`core/operators.js`, `core/shader.js`, plus `cpu.js`,
  `cpuorbit.js`, `shader_gl.js`, `renderer_gl.js`) — seam terms and
  desktop-GLSL bodies for `kaleido`, `zFold`, `polyAngleFold` and `brickFold`,
  and stricter DE-family resolution: a non-Julia `addC`, or muted ops, can now
  resolve to a different family (a non-Julia `addC` forces "standard").
  Formulas that hit these cases render differently, which is the fix; emitted
  shader text changed for them (the `core/__fixtures__/frag_*.glsl` goldens
  were regenerated).
- **Return values that changed with it:** `sanitizeFormula` flushes parameter
  values below the f32 minimum to 0 (`core/sanitize.js`); scene-object
  `deOption` resolves through `effectiveDeOption` (`core/sceneobj.js`).
  In `core/stability.js`, `lambdaHat` now models `scaleDrift` and treats
  `cylinderFold` like `sphereFold`; `looseDE` and `stability()` count a
  bounding fold only when it is active; `stability()` returns
  `family: "scene"` (or `"mixed"`) per object for formulas with `objects`; and
  `stands` / `hybridDeFamily` ignore muted slots. `core/vary.js`'s
  `soundCandidate` uses the hybrid DE family and the per-slot scale product,
  which changes Surprise output for some hybrid seeds.

### Added

- **Render ownership on the preview** — `createPreview()` gains
  `tryAcquireRender`, `releaseRender`, `renderOwner`, `drainRender` and
  `thumbTileBlank`.
- `library.renameFormula`, `blankverdict.classifyBlank`,
  `renderpolicy.quantizeScale` / `SCALE_QUANTUM`, `limits.MAX_MARCH_STEPS`,
  `renderer.DIAG_CAP`, `streamlines.STREAM_PREROLL_CHUNK`.

### Fixed

- **WebGL2 fault handling** (`core/renderer_gl.js`) — a failed compile no
  longer drags the whole session to ASCII: health is recoverable, compiles
  don't storm, and a lost context takes the restore path.
- **Preview pump correctness** (`core/preview.js`).
- **Interactive hot path** — the render-scale oscillator is gone, the no-op
  accumulation base is skipped, tile blankness is cached.
- **Runtime hygiene** — bounded diagnostic rings, scope-free async compiles, a
  staged `writeScene` latch, a stoppable freeze watchdog.
- **Streamlines lifecycle** — GPU teardown on toggle-off, deterministic export
  pre-roll, fenced submits.
- **Environment-variant prediction** (`core/capturesettle.js`) — changing an
  environment parameter no longer forces a synchronous compile.
- **Stills refuse a dead device or a blank capture** instead of encoding a
  black PNG; a still larger than the live canvas trims the HDR/accumulation
  cache on either side of the save.
- **Thumbnail tiles** — lazy fill that yields between tiles, a slow-GPU lite
  tier, and no deep-zoom variant warmed per tile.
- **The library is no longer re-parsed on every read** (`core/library.js`
  memo).

### Security

- **Share-link decode** — the COLORING / VIEW / OBJECTS sections pass the same
  sanitizers as the rest of the link; the wire and bit ledgers carry
  executable uniqueness gates.
- **PNG text chunks** are bounded on decode, and a formula name is neutralized
  before it reaches exported GLSL.

### Tests

- Cross-tier uniform-pack parity, a self-maintaining codegen feature matrix,
  and a GL renderer-vs-emitter gate.

## 0.7.0 — 2026-09-01

Every render feature below is **codegen-gated**: its off state emits
byte-identical shader text (never a uniform-gated dead branch), so existing
formulas pay exactly nothing.

### Added

- **Five new operators** (`core/operators.js`) — operator count is now **68**
  (was 63): `mirrorShells` (nested concentric mirror shells — a bounding
  fold, like `sphereFold`), `spiralVortex` (logarithmic spiral wind around an
  axis, DE-charged), `wallpaperFold` / `spaceGroupFold` (crystallographic
  reflection chambers — a 2-D wallpaper tile in x,y and a full 3-D
  space-group cell), and `hingeFold` (an angled cut-plane fold that reports
  its tear through the new seam channel).
- **Seam channel** (`core/operators.js`, all three march tiers) — ops whose
  folds tear space (`hingeFold`, `modFold`) report a running-min tear
  distance and the march clamps its step against it — floored at d/4 and
  band-gated so it only brakes where the bound is actionable — so fold
  membranes render instead of being stepped through. Formulas without seam
  ops emit seam-free shader text, byte-identical to before.
- **`city` shape leaf** (`core/leaves.js`) — a procedural building lattice;
  the first leaf to spend the objAux lane below. Leaf count is now **59**.
- **objAux overflow lane** (`core/limits.js`, `core/sharecodec.js`) — a
  shape leaf can now declare up to **eight** numeric params (was 4),
  mirroring 0.6.0's opAux lane: overflow rides a pay-per-use storage lane
  (WGSL) / a second uniform array (GLSL) that fat-leaf-free scenes never
  declare. The share codec gains the sibling tag `SHAPES2`; old decoders
  skip it by container length, and ≤4-param scenes' links stay
  byte-identical.
- **Neon emissive** (`core/shader.js`, both shader tiers) — an HDR emissive
  term driven by the coloring signal: albedo × gain × signal², bright enough
  to cross the bloom threshold and halo through the existing bloom
  composite. Flat formulas in v1.
- **Aurora / nebula backgrounds** (ENVX P6, both shader tiers) — colored fbm
  sky behind the fractal: aurora curtains plus nebula clouds, composited
  behind the surface and animatable like the 0.6.0 ENVX macros.
- **Thin-film interference material** (both shader tiers) — angle-driven
  spectral sheen (phase ∝ cos(view, normal)), the soap-bubble / beetle-shell
  look; its bands sweep as the camera orbits. Flat formulas in v1.
- **CINE grade post-pass** (`core/shader.js buildPostWGSL({grade})`, GLSL
  export included) — a data-driven display-referred color transform
  (S-curve, shadow-weighted saturation, split-tone, duotone, per-look
  vignette) applied post-tonemap; looks are parameter sets, never emitter
  forks, and `grade: false` emits the previous post shader byte-for-byte.
- **Self-reflection** (`core/shader.js buildWGSL({sreflect})`, WebGPU) —
  marched mirror bounces: the fragment loop re-marches the reflected ray
  from each hit, Fresnel-weighted, with one shared shading body serving
  every bounce.
- **User environment map + triplanar surface texture** (`core/envmap.js`
  new, WebGPU) — a user equirect image replaces the procedural sky
  (background, IBL ambient, and reflections all see it), and a repeat-tiled
  image blends over the albedo via sharpened triplanar projection.
  `core/envmap.js` carries the pure math (size budget, blend weights),
  pinned against the emitted WGSL.
- **Tiny-planet + 360° equirect projections** (both shader tiers) — two new
  ray generators: an inverse-stereographic "little planet" that folds the
  sphere of directions into a disc, and a mono 360×180 lat-long emitter
  whose saved 2:1 frame is a 360 photo (tile-exact, so it composes with the
  tiled export). Mutually exclusive with each other and with orthographic;
  `preview.setPlanet(fovDeg)` / `preview.setEquirect(on)`.
- **Clipping plane + jagged cut** (all three march tiers) — a world-space
  plane cuts the fractal open as a CSG intersection inside the march itself
  (the plane term is exact, so the clipped march is precisely as DE-safe as
  the plain one); rays landing on the plane inside the solid shade a flat
  cross-section face from the interior coloring signal. The jagged variant
  erodes the cut with static world-space value noise under a Lipschitz
  correction that keeps the term a valid lower bound.
- **Field streamlines** (`core/streamlines.js`, new — WebGPU only) —
  luminous particles advected along the distance field's gradient by a
  compute pass that reuses the emitted march DE verbatim (the module text is
  sliced at `mapDE`, never hand-copied), composited additively over the
  frame. Deterministic offline exports reseed and pre-roll the field from a
  caller-supplied key. `preview.setStreamlines(o)` reports `false` on the
  other tiers.
- **`preview.setOnPresent(cb)`** — a synchronous same-task present hook,
  fired after each live presenting draw before any await: the one moment a
  WebGPU swap-chain canvas is readable from 2D `drawImage`. Offline /
  export / capture draws never fire it; unset cost is one null check.
- **Seven new presets** — the catalogue is now **109** (was 102), including
  a showcase wave for the new operators (Whorl Citadel, Hinged Bastion,
  City Blocks, Bravais Cage, Jewel Wallpaper, …).

### Changed

- **Idle refinement converges heavy scenes** (`core/preview.js`,
  `core/renderer.js`) — refine ticks now march in the settle's own scissored
  ~60 ms bands (no more single-submit compositor stalls), the refinement
  ceiling admits any settle the resolution policy allows to exist, and a
  governed view that has settled runs one ungoverned banded upgrade so idle
  frames land at the resolution the user actually sees — the perf governor
  no longer punishes quality time as a perf violation.
- **Per-op DE audit** (`core/deaudit.test.mjs`, new) — every operator's
  declared derivative rule is now gated against its true Jacobian
  (Lipschitz / operator-norm analysis, exact and approximate tiers), so a
  DE overstatement fails the suite instead of piercing surfaces at render
  time.
- **Standalone GLSL bake** (`core/exportStandalone.js`) — exports carry the
  neon / aurora / thin-film surfaces when the look uses them, uploading
  exactly what the live GL tier uploads.
- Internal: the `Globals` uniform grew per-variant tail rows (ENVX at 48,
  image textures, aurora, grade, clip — allocation ceiling 62 vec4s, with a
  written ledger in `core/shader.js`); variants not using a tail carry it as
  dormant padding, and every legacy variant's struct is unchanged.

### Fixed

- **Palette phase and iridescence were exact no-ops on WebGPU** — the
  renderer's uniform pack read a hand-retyped subset of its argument bag
  that omitted both names, so the values silently defaulted; WebGL2 passed
  the whole payload and was correct all along. The payload now flows whole,
  and the handoff shape is pinned by test (`core/uniformbag.test.mjs`).
- **Auto-levels revived on WebGPU** — the other casualty of the same
  dropped-payload bug: the flagship tier discarded the computed signal range
  and drew the raw color signal while WebGL2 and CPU normalized. The tiers
  now pack the identical range and agree.
- **`varyScale` / `twist` / `cylinderFold` DE declarations** — the audit
  above caught all three overstating their derivative: `varyScale` now
  charges its exact non-conformal Jacobian (Vary Box resolves at high
  RPower), and `twist` / `cylinderFold` are reclassified approximate-DE
  (×0.5 step, ×2 budget) — pierced-surface renders resolve on every tier.
- **WebGL2 fat-leaf scene compile** — the scene fragment emitter omitted
  the objAux uniform declaration its own leaf call sites referenced, so
  every scene carrying an 8-param leaf failed to compile on the GL tier
  (`core/shader_gl.js`, `core/renderer_gl.js`; uses-implies-declares is now
  pinned in the emitted text).
- **Thumbnail-coloring race** — two concurrent thumbnail renders could park
  a thumbnail's look as the session coloring (every later frame rendered in
  a random tile's colors until reload). The tile look is now threaded
  through the render call, never swapped through shared state.

## 0.6.0 — 2026-08-20

### Added

- **opAux overflow lane** (`core/uniformPack.js`) — an operator can now
  declare up to **six** numeric params: params beyond the packed inline slots
  ride a per-op auxiliary uniform lane, backward-compatible with every
  existing formula and share link.
- **`ruckerBulb`** (`core/operators.js`) — a trig bulb with its two spin
  angles powered independently, a squashable pole and a choice of four angle
  flavors; the first operator to spend the opAux lane. Operator count is now
  **63**.
- **`bulbAxis` split powers** — gains `ThetaMul`/`PhiMul` on the opAux lane,
  so one op now holds the trig-bulb family's whole axis × convention ×
  split-power cross.
- **ENVX backgrounds** (`core/coloring.js`, both shader tiers) — a starfield
  (`stars`/`starDensity`/`starSeed`), a Milky-Way-style band
  (`band`/`bandTilt`), and an optional `zenith` color replacing the fixed sky
  gradient's zenith. All continuous macros, so they animate.
- **Eight new presets** — the catalogue is now **102** (was 94), including a
  six-preset category-balance wave.

### Changed

- **Fallback-ladder resilience** (`core/renderpolicy.js`, `core/renderer.js`)
  — a lost WebGPU device now falls down the render ladder instead of
  freezing; watchdog-hung buffer maps time out and recover the way hung
  fences already did; the detail governor's entry clamp survives the
  post-load reframe.
- **Deep-zoom flythroughs reach the perturbation tier** (`core/preview.js`,
  `core/perturb.js`) — continuous camera pushes preserve the
  extended-precision reference orbit instead of resetting it.
- **Splat capture** (`core/splatcapture.js`) — close-up crops march at the
  crop's own iteration count, and `onSurface`'s r0 is floored against the
  capture epsilon, so deep captures verify.

### Fixed

- **GLSL parity: kaleido `Mirror` mode** was dead under WebGL2
  (string-vs-number param compare).
- **Hex grid leaf** — the cell lattice was rhombic, not hexagonal.
- **Heart / stairs leaves** — heart upright, flat stair treads, floored
  plateau.
- **Orthographic zoom** — wheel/pinch/keyboard zoom now actually zooms under
  an orthographic camera.

## 0.5.0 — 2026-08-07

### Added

- **Twenty-one new operators** (`core/operators.js`), all backward-compatible —
  operator count is now **62** (was 41): `riemannBulb`, `kleinPolyMap`,
  `magnetXYZ`, `magnetXYZAbs`, `makinTri`, `makinFuzzy`, `polygonFold`,
  `toCoord`/`fromCoord` (curvilinear frame-change pair, incl. log-polar),
  `gnarl2D`, `gnarl3D`, `asinhWarp`, `logWarp`, `neoSqrWarp`, `sinShear`,
  `smoothBoxFold`, `smoothBallFold`, `torusInvert`, `mandalayFold`,
  `brickFold`, `complexMap` (parametrized Möbius/Cayley-family map).
- **N-slot hybrids** (`core/hybridmodel.js`, new) — a hybrid formula can now
  interleave up to **four** op-list slots on a repeating schedule (was two).
  `hybridSlots(f)` is the single canonical reader for both the legacy 2-slot
  shape and the new `slots[]` shape, so every consumer (sanitize, the share
  codec, `vary.js`'s jitter, DE-family resolution) reads one implementation.
- **Tiled/off-axis export** (`core/tilegrid.js`, new) — pure camera-window math
  for splitting a render into seam-exact tiles at an arbitrary target
  resolution (poster/print-size stills), independent of any GPU or DOM so it's
  unit-testable without a renderer.
- **Perturbation deep zoom** (`core/perturb.js`, new) — an extended-precision
  (BigInt fixed-point) reference orbit plus an f32 delta kernel that lets the
  GPU march a small residual around the reference instead of losing precision
  directly, pushing usable zoom depth well past the existing df64 tier.
- **Formula JSON v1 — a normative interchange spec** (`docs/spec/FORMULA_JSON.md`,
  new). Every Export/Import surface reads and writes this documented shape
  (flat / scene / hybrid), including which conditions are hard errors versus
  silent, warned repairs (clamping, truncation, padding).
- **`core/validate.js`** (new) — the spec above in executable, zero-dependency
  form: `validate(doc)` never throws and never parses text, and predicts
  exactly what the importer (`sanitize.js`) will accept — asserted equivalent
  to it over the full preset catalogue plus a generated mutation corpus.

### Changed

- Import hardening: several caps moved from "validate then discard" to
  "discard then validate" (truncate-then-validate, applied uniformly across
  flat ops, scene objects/counts, and hybrid slots/counts) — content past a
  cap is now dropped unread rather than inspected first.
- WebGL2 fallback tier fitted to the GLES minimum uniform budget (std140 UBO
  packing) after regressing to non-functional on minimum-spec devices.

## 0.4.0 — 2026-07-06

### Added

- **Nine new operators** (`core/operators.js`), all backward-compatible —
  operator count is now **41** (was 32):
  - `varyScale` — radial-power sphere fold (Amazing-Surf-style scale variation).
  - `bristorBrot` — Bristorbrot triplex square, the first **numeric-DE** map.
  - `newtonTri2` / `newtonTri3` — Newton triplex z² / z³ iterations.
  - `msltoeSym3` — Msltoe Sym z² symmetric bulb (with a sign-rule variant param).
  - `sphericalTwoStage` — two-angle spherical bulb power.
  - `boxBulb` — box-fold-flavored bulb power.
  - `slonoBrot2` — SlonoBrot triplex map.
  - `scaleDrift` — per-iteration drifting scale (Amazing Surf `Scale_vary`).
- **Numeric finite-difference DE path** — escape-time maps with no analytic
  derivative (the triplex `bulb_numeric` family above) get their distance
  estimate from a finite-difference gradient instead of a tracked `w`.
  `operators.js` exports `isNumericDE(formula)` and `effectiveDeOption(formula)`
  (numeric formulas resolve to `deOption 3`); `shader.js buildWGSL({numericDE})`
  emits the finite-difference gradient only when a formula needs it. Present on
  every backend (WebGPU / WebGL2 / CPU).
- **Formula variation + a soundness oracle** (`core/vary.js`, new) — the engine
  side of "Surprise / Remix": `jitterParams(formula, {spread})` nudges every op
  within its declared operator range; `isSound(formula)` scores a candidate on
  the CPU (via `evaluate.measure`, over a probe-region ladder) and rejects the
  degenerate rolls that render blank (collapsed / space-filling / all-escaping
  IFS); `soundCandidate(make, fallback)` is the generate-and-test loop.
  `core/random.js`'s `randomFormula()` (Surprise) now draws across the full
  operator set through this gate. **`core/evaluate.js` now ships** (it was
  previously omitted as game-only) because the generator depends on its
  `measure` / `surfaceLean`.
- **Camera navigation** (`core/gestures.js`, `core/cruise.js`, both new; wired
  through `preview.js`): cursor-anchored delta-proportional **wheel zoom**,
  **orbit inertia** (flick to coast, exponential decay), **two-finger pan +
  pinch-zoom** on touch, and **DE-scaled cruise** — hold to fly into the
  fractal, the step size scaling with the distance-estimate so the approach
  never overshoots the surface.
- **Demo: live ASCII mode.** With neither WebGPU nor WebGL2 available the demo
  no longer dead-ends on an error card — it runs the same presets through the
  CPU backend (`core/cpu.js`) as live, spinning, drag-orbitable colored ASCII
  (the diagnostic note stays, as a corner card). Force it on any machine with
  `?ascii=1`. README gains a "render fractals as text" section (node ANSI
  one-liner + HTML embed).

### Changed

- **Engine core owns no DOM** (#77). `preview.js` is now a pure render
  controller — PNG export returns a `Blob` and thumbnails render to data URLs;
  the download `<a>` and the clickable thumbnail grid moved to
  `core/preview-dom.js`, a thin glue layer. Callers of `exportPNG` /
  `renderThumbnails` are unchanged.
- Flat-formula operator cap unified to **64** on every backend for cross-tier
  parity (`core/limits.js` single-sources the capacity caps).
- Operator count is now **41** (was 32).

## 0.3.0 — 2026-07-03

### Added

- **Offline frame capture** (`preview.captureFrame({w, h, quality})` →
  `ImageBitmap`, plus `preview.setOffline(on)`): renders one frame at a chosen
  size into an **offscreen texture** and reads it back deterministically
  (`renderer.renderToImage`) — never the presented swap-chain canvas, whose
  double-buffered readback alternates stale/uninitialized frames. `setOffline`
  suspends the live pump so an offline render loop owns the device. Powers the
  app's video/GIF export; useful for any headless frame capture.
- **Formula morph** (`preview.setMorph(target, t, swell)` — WebGPU only):
  blends two plain formulas' distance fields, `d = mix(dA, dB, t)` — a convex
  blend of two 1-Lipschitz bounds is itself a valid bound, so sphere tracing
  stays safe. Each orbit runs with its **own bailout** (sharing one overflows
  a power-8 escape orbit's derivative in f32). `swell` is a peak mid-blend
  dilation (still DE-safe) that counteracts level-set erosion where the two
  fields don't overlap. Orbit-trap and escape-band coloring blend the metrics
  of **both** formulas, so the surface pattern morphs continuously too.
  Backends without the morph writer (WebGL2/CPU) render the current formula
  unchanged — the fallback is structural, not policed.
- **Coloring-mode crossfade** (`preview.setColorBlend({t, modeB, palOnB})` —
  WebGPU only): shades under two color modes / palette toggles and mixes the
  albedos, for callers interpolating between looks whose mode enums can't
  lerp. Off (null) → the legacy shade path, byte-identical.

### Changed

- WGSL `Globals` uniform grew 320 → 384 bytes (four new vec4 words:
  `morphB`/`morphT`/`morphX`/`colorX`). Internal layout only; all zero ⇒
  every legacy path renders byte-identically.
- Security/correctness hardening pass across `sanitize.js`, `sharecodec.js`,
  `exporter.js`, `glslImport.js`, and `renderer_gl.js` (input validation and
  bounds discipline; no API change).

### Fixed

- Hybrid deScale tightened for escape-slot + fold-only-slot combinations that
  could overstep the surface (`stability.js`, with regression tests).

## 0.2.1 — 2026-07-02

### Fixed

- Dual-set `objects` + `hybrid` formulas now dispatch **objects-first on every
  tier**: `preview.js` `writeFrame` (feeding both GPU backends) flipped to
  match `sanitize.js`/`cpu.js`, and `cpu.js`'s hybrid coloring branch gained
  the same objects-first gate. Behavior change only for malformed input — the
  op-list format forbids carrying both. An `objects: []` + `hybrid` formula no
  longer falls through to `writeScene([])` (an uncaught throw in the render
  loop).

## 0.2.0 — 2026-06-29

### Added

- **Seven new operators** (`core/operators.js`), all backward-compatible:
  - `menger` — smoothed Menger fold with signed-smoothness modes (rounded/organic edges).
  - `polyAngleFold` — N-fold polar angle fold (symmetry / angle / mirror).
  - `cylinderFold` — radius-bounded cylindrical fold (DE-tracked, `w ×k`).
  - `radialInvert` — spherical inversion about a shiftable center.
  - `bulbAxis` — Mandelbulb power around a selectable axis.
  - `hexFold` — hexagonal plane fold.
  - `absXYZ` — per-axis absolute-value fold (independent X/Y/Z toggles).
- **WebGL2 renderer backend** (`renderer_gl.js` + `shader_gl.js`) — a full-parity
  fallback below WebGPU, so the engine renders where WebGPU is unavailable.
- **CPU / colored-ASCII renderer** (`cpu.js`) — a GPU-free last-resort backend
  (also opt-in for testing), aligned to the GPU camera/aspect.
- `core/version.js` — the engine version constant (this file's source of truth).

### Changed

- **BREAKING:** the `roundMenger` operator key was renamed to **`menger`**. Op-lists
  that serialized `roundMenger` must be updated to `menger`. (Pre-1.0; called out
  rather than forcing a major.)
- Operator count is now **32** (was 25).

### Fixed

- **Color correctness:** albedo is now linearized from sRGB before lighting, so the
  render matches the GUI swatches. ([#6])
- Octahedral fold ships a working **Octahedron** preset; documented that `octaFold`
  needs a following Scale + Translate to render. ([#7])
- `evaluate.js` now gates the `+c` term on `addC || julia`, matching the renderer.

## 0.1.0 — 2026-06-26

Initial public release of the mirror: the operator-IR engine (`core/`), the
standalone WebGPU demo, the guided tour, and the tutorial. 25 operators.

[#6]: https://github.com/fractbox/fractbox-engine/issues/6
[#7]: https://github.com/fractbox/fractbox-engine/issues/7
