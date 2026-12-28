// Tiny Planet / 360° projections and the camera: suspend/restore sequences.
//
// Runs the REAL WebGPU preview against core/__fixtures__/stubgpu.mjs (the same
// "no GPU device, real renderer" harness as thumbneutral.test.mjs), with no
// mocks of the setters. These sequences are the ones a host UI makes when it
// suspends and restores a projection around an orthographic view
// (setOrtho(h > 0) clears Tiny Planet / 360°; restoring turns it back on).
//
// What is pinned about core:
//   • switching Tiny Planet / 360° on with {frame:true} from a far framing
//     dives the eye toward the surface (dropToPlanetSurface);
//   • KNOWN (current behaviour, not a promise): setting the SAME value again
//     with {frame:true} does not re-frame — setPlanet / setEquirect return
//     early on an unchanged value, before the dive;
//   • frameTo(camera), then switch-on: the projection dives from the camera
//     that just landed;
//   • switch-on, then frameTo(camera): the framed camera wins and the
//     projection stays on;
//   • setOrtho(0) leaves an active Planet / 360° projection on.
//
// Run: node --test core/isoprojection.test.mjs
import assert from "node:assert/strict";
import { test, after } from "node:test";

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
stubGlobal("requestAnimationFrame", (cb) => setTimeout(() => cb(performance.now()), 0));
stubGlobal("cancelAnimationFrame", clearTimeout);
stubGlobal("GPUBufferUsage", { STORAGE: 128, COPY_DST: 8, COPY_SRC: 4, UNIFORM: 64, MAP_READ: 1 });
stubGlobal("GPUTextureUsage", {
  COPY_DST: 2,
  TEXTURE_BINDING: 4,
  RENDER_ATTACHMENT: 16,
  COPY_SRC: 1,
});
stubGlobal("GPUMapMode", { READ: 1 });
stubGlobal("GPUShaderStage", { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 });
after(() => {
  for (const k of stubbedWindowKeys) delete globalThis.window[k];
  for (const k of stubbedGlobals) delete globalThis[k];
});

const { createPreview } = await import("./preview.js");
const { PRESETS, clone } = await import("./oplist.js");
const { stubGpu } = await import("./__fixtures__/stubgpu.mjs");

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
const booted = [];
after(async () => {
  for (const p of booted) await p.setOffline(true);
});
async function boot() {
  const s = stubGpu("resolve");
  const p = await createPreview(makeGpuCanvas(), { gpu: s.gpu, host: { os: "linux" } });
  booted.push(p);
  assert.equal(p.backend, "webgpu", "the stub boots the WebGPU tier");
  p.setFormula(bulb());
  assert.ok(await until(() => p.renderInfo().frames >= 1), "the pump draws on the stub");
  return p;
}

const FAR = { yawDeg: 20, pitchDeg: 15, dist: 12, fovDeg: 42, target: [0, 0, 0] };
const ANGLED = { yawDeg: 45, pitchDeg: 35.264, fovDeg: 42, target: [0, 0, 0] };
const orthoHalfHeight = (dist) => dist * Math.tan((42 * Math.PI) / 360);

// The two projections, as a host switches them on ({frame:true} = a switch-on that frames).
const PROJECTIONS = [
  ["Tiny Planet", (p) => p.setPlanet(215, { frame: true }), (p) => p.isPlanet()],
  ["360°", (p) => p.setEquirect(true, { frame: true }), (p) => p.isEquirect()],
];

for (const [name, on, isOn] of PROJECTIONS) {
  test(`${name}: switching on from a far framing dives the eye`, async () => {
    const p = await boot();
    p.frameTo({ ...FAR });
    on(p);
    assert.ok(isOn(p));
    assert.ok(p.camObj().dist < FAR.dist * 0.5, `dived: ${p.camObj().dist}`);
  });

  test(`KNOWN: ${name}: setting the same value again with {frame:true} does not re-frame`, async () => {
    const p = await boot();
    p.frameTo({ ...FAR });
    on(p); // dives
    p.frameTo({ ...FAR }); // the camera is moved back out…
    // KNOWN: current behaviour, not a promise. A future change may make this
    // re-dive, at which point this test should be updated.
    on(p); // …and the same setter is called again at the same value
    assert.equal(p.camObj().dist, FAR.dist, "no re-dive on an unchanged value");
  });

  test(`${name}: frameTo then switch-on — the projection dives from the camera that just landed`, async () => {
    const p = await boot();
    p.frameTo({ ...FAR });
    on(p);
    // An orthographic view clears the projection.
    p.frameTo({ ...ANGLED, dist: p.camObj().dist });
    p.setOrtho(orthoHalfHeight(p.camObj().dist));
    assert.ok(!isOn(p), "ortho cleared the projection");
    // The camera is then moved to a different far framing.
    const next = { ...FAR, dist: 14 };
    // Perspective again: the camera lands first, then the projection goes on.
    p.frameTo({ ...next });
    p.setOrtho(0);
    on(p);
    assert.ok(isOn(p));
    assert.ok(p.camObj().dist < next.dist * 0.5, `dived from the new framing: ${p.camObj().dist}`);
  });

  test(`${name}: switch-on then frameTo — the framed camera wins and the projection stays on`, async () => {
    const p = await boot();
    p.frameTo({ ...FAR });
    on(p);
    const stored = p.camObj();
    p.frameTo({ ...ANGLED, dist: stored.dist });
    p.setOrtho(orthoHalfHeight(stored.dist));
    assert.ok(!isOn(p));
    // The projection goes on first (dives from the current camera), THEN the
    // earlier camera is written over it.
    on(p);
    assert.ok(isOn(p));
    p.frameTo({ ...stored });
    p.setOrtho(0); // must not clear the projection
    assert.ok(isOn(p), "setOrtho(0) leaves the restored projection alone");
    const after = p.camObj();
    assert.equal(after.dist, stored.dist);
    assert.equal(after.yawDeg, stored.yawDeg);
    assert.equal(after.pitchDeg, stored.pitchDeg);
  });
}
