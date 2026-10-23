// A stub navigator.gpu provider, just deep enough for the headless-renderer
// boot path (canvas === null + opts.gpu — the EXPORT_P1 PR-A contract) plus
// the compile/draw machinery core/rendererdiag.test.mjs exercises. Extracted
// from rendererdiag.test.mjs's local stubGpu (#910 item 4,
// docs/rca/rca-issue-910-windows-compile-freeze.md §4.3 step 1) so a fresh
// device can be minted per requestDevice() call: the old singleton handed
// back the SAME device object every time, so once its `lost` had resolved, a
// recovery test would "recover" onto a device that is already lost. Each
// minted device now carries its own unresolved `lost`.
//
//   asyncMode "resolve" — createRenderPipelineAsync resolves (default)
//   asyncMode "reject"  — rejects with a numbered "forced-fail N" error
//   asyncMode "manual"  — parks; the test settles each build via s.asyncBuilds
export function stubGpu(asyncMode = "resolve") {
  const scopeCalls = []; // "push" / "pop", in device-call order
  const asyncBuilds = []; // manual-mode deferred controls
  const moduleCodeLengths = []; // #910 item 0 — createShaderModule({code}) call order, for pinning `bytes`
  const devices = []; // every device minted so far, oldest first
  let rejectN = 0;
  const pipeline = () => ({ getBindGroupLayout: () => ({}) });
  const pass = {
    setPipeline() {},
    setBindGroup() {},
    setScissorRect() {},
    draw() {},
    end() {},
  };
  const makeDevice = () => {
    // #910 item 0 — a controllable device.lost, resolved on demand (renderer.js
    // only wires a device-lost note when device.lost is actually thenable —
    // most tests in this file never touch it, so leaving it unresolved
    // forever is harmless).
    let fire;
    const lost = new Promise((res) => (fire = res));
    const dev = {
      features: [],
      pushErrorScope: () => scopeCalls.push("push"),
      popErrorScope: () => {
        scopeCalls.push("pop");
        return Promise.resolve(null);
      },
      createShaderModule: (d) => {
        moduleCodeLengths.push((d?.code || "").length);
        return { code: d?.code || "" };
      },
      createRenderPipeline: () => pipeline(),
      createRenderPipelineAsync() {
        if (asyncMode === "manual") {
          let res, rej;
          const p = new Promise((a, b) => ((res = a), (rej = b)));
          asyncBuilds.push({
            resolve: () => res(pipeline()),
            reject: (msg) => rej(new Error(msg)),
          });
          return p;
        }
        if (asyncMode === "reject")
          return Promise.reject(new Error("forced-fail " + ++rejectN));
        return Promise.resolve(pipeline());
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
      }),
      queue: { writeBuffer() {}, submit() {}, async onSubmittedWorkDone() {} },
      lost,
      resolveLost: (reason = "unknown", message = "") =>
        fire({ reason, message }),
      destroy() {
        dev.resolveLost("destroyed", "device.destroy()");
      },
    };
    devices.push(dev);
    return dev;
  };
  // Pre-mint the device the FIRST requestDevice() call hands back, so a test
  // that mutates the stub (e.g. deleting queue.submit) BEFORE calling
  // createRenderer — createRenderer calls requestDevice() itself — has
  // something to mutate; every call AFTER the first mints a genuinely fresh
  // device (a real adapter.requestDevice() never hands back the same GPUDevice
  // twice either).
  let nextDevice = makeDevice();
  const adapter = {
    isFallbackAdapter: false,
    info: { vendor: "stub", architecture: "t", device: "d", description: "x" },
    requestDevice: async () => {
      const d = nextDevice ?? makeDevice();
      nextDevice = null;
      return d;
    },
  };
  return {
    gpu: {
      requestAdapter: async () => adapter,
      getPreferredCanvasFormat: () => "rgba8unorm",
    },
    // "the current device" — the one the renderer is on NOW (the most
    // recently minted one). Existing single-device tests read this exactly
    // as they did against the old singleton.
    get device() {
      return devices[devices.length - 1];
    },
    devices,
    scopeCalls,
    asyncBuilds,
    moduleCodeLengths,
    // Back-compat with the old singleton-device call shape: resolves the
    // CURRENT device's lost. A test targeting an OLDER device after a swap
    // uses s.devices[i].resolveLost()/.destroy() directly instead.
    loseDevice: (info = {}) =>
      devices[devices.length - 1].resolveLost(info.reason, info.message),
  };
}
