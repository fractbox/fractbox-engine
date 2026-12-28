// Compile paint-gap tracker (W7-0, docs/planning/WINDOWS_COMPILE_1_7.md §5.9).
//
// The question: while a shader compile is in flight, does the page still paint,
// and does GPU work submitted meanwhile still complete? On D3D12 a long
// createRenderPipelineAsync can starve Chrome's shared compositor
// (docs/webgpu-compile-freezes.md); nothing we draw is seen until the compile
// lands. Per compile this records:
//
//   worstGapMs         longest gap between requestAnimationFrame callbacks while
//                      the compile was parked. NO ceiling: a 48 s freeze is a
//                      48 s number (the diag freeze watchdog drops gaps >= 30 s
//                      as "slept tab" and would throw exactly this away).
//   hiddenDuring       the tab was hidden, or visibilitychange fired, at some
//                      point in the span - so a backgrounded tab is told apart
//                      from a freeze.
//   worstVisibleGapMs  the longest gap over intervals that were visible
//                      throughout (== worstGapMs unless hiddenDuring).
//   fencesStarted / fencesResolved / fenceTimeouts / fencesRejected /
//   fencesPending / maxFenceWaitMs
//                      the pump's own settle / interactive fences
//                      (queue.onSubmittedWorkDone) that started, completed,
//                      were watchdog-killed or rejected (device lost) while the
//                      compile was in flight, how many were STILL parked when
//                      the compile settled, and the longest wait. rAF only
//                      proves the DOM compositor runs; this says whether
//                      submitted WebGPU work completes (the W7-11 decision
//                      metric). No GPU work is added - preview.js reports the
//                      fences it already awaits (fenceStart returns an id that
//                      fenceEnd takes back).
//                      A fence that STARTED before the compile counts too and
//                      its wait includes the pre-compile part. maxFenceWaitMs
//                      folds in the age of the OLDEST still-pending fence at
//                      end(): a 19 s stall whose fence never resolved before
//                      the compile did reads ~19 s, not 0.
//
// COST: there is NO permanent rAF loop. The loop starts when the first compile
// begins and is cancelled the moment the last one ends (renderer.js calls
// begin/end around exactly the span `warmT0` is non-empty). With no compile in
// flight this module schedules nothing and holds no listener.
//
// MEASURE: each tracked compile keeps an `edge` - the last moment the page was
// known to be alive for it (its own begin, then each rAF tick). Every tick
// closes the interval (tick - edge) for every active compile; end() closes the
// trailing interval (now - edge), so a freeze that lasts until the compile
// resolves is still counted even though no rAF fires before the loop stops.
//
// Pure ES module, no deps, no globals read at import time: every environment
// hook is injectable, so the Node tests drive it with a fake clock and a fake
// rAF. `compileGap` (below) is the shared instance the renderer, the pump and
// the app's diag panel use.

/**
 * @param {object} [env]
 * @param {(cb: (t: number) => void) => any} [env.raf]            default: globalThis.requestAnimationFrame
 * @param {(id: any) => void} [env.caf]                           default: globalThis.cancelAnimationFrame
 * @param {() => number} [env.now]                                default: performance.now (same timebase as rAF timestamps)
 * @param {() => boolean} [env.hidden]                            default: document.hidden
 * @param {(cb: () => void) => (() => void)} [env.watchVisibility] default: document visibilitychange; returns an unsubscribe
 */
export function createGapTracker(env = {}) {
  const g = globalThis;
  // Resolved at CALL time (not import time) so a late-installed rAF is honored.
  const hasRaf = () => !!env.raf || typeof g.requestAnimationFrame === "function";
  const raf = (cb) => (env.raf ?? ((c) => g.requestAnimationFrame(c)))(cb);
  const caf = (id) => (env.caf ?? ((i) => g.cancelAnimationFrame?.(i)))(id);
  const now = env.now ?? (() => g.performance.now());
  const hidden = env.hidden ?? (() => !!g.document?.hidden);
  const watchVisibility =
    env.watchVisibility ??
    ((cb) => {
      const d = g.document;
      if (!d?.addEventListener) return () => {};
      d.addEventListener("visibilitychange", cb);
      return () => d.removeEventListener("visibilitychange", cb);
    });

  // token -> per-compile accumulator (see begin()).
  const active = new Map();
  const listeners = new Set();
  // Fences parked right now, whether or not a compile is in flight: id -> start.
  // Bounded in practice: both pump sites arm a watchdog that always calls
  // fenceEnd (timeout) eventually.
  const pendingFences = new Map();
  let fenceSeq = 0;
  let rafId = null;
  let unwatch = null;

  const emit = (fn, ...args) => {
    for (const l of listeners) {
      try {
        l[fn]?.(...args);
      } catch {
        /* a diagnostics listener must never break a compile */
      }
    }
  };

  // Close the interval (t - c.edge) for one compile.
  function close(c, t, hiddenNow) {
    const gap = Math.max(0, Math.round(t - c.edge));
    if (gap > c.worst) c.worst = gap;
    if (!c.edgeTainted && !hiddenNow && gap > c.worstClean) c.worstClean = gap;
    c.measured = true;
    c.edge = t;
    c.edgeTainted = hiddenNow;
  }

  function tick(t) {
    rafId = null;
    if (!active.size) return;
    if (!hasRaf()) return stopLoop(); // the host took rAF away (teardown): end quietly
    const h = hidden();
    for (const c of active.values()) {
      if (h) c.hiddenDuring = true;
      close(c, t, h);
    }
    rafId = raf(tick);
  }

  function onVisibility() {
    // The interval spanning a visibility change says nothing about painting:
    // mark every in-progress interval so it cannot count as a clean gap.
    for (const c of active.values()) {
      c.hiddenDuring = true;
      c.edgeTainted = true;
    }
  }

  function startLoop() {
    if (rafId !== null || !hasRaf()) return;
    unwatch = watchVisibility(onVisibility);
    rafId = raf(tick);
  }

  function stopLoop() {
    if (rafId !== null) caf(rafId);
    rafId = null;
    if (unwatch) unwatch();
    unwatch = null;
  }

  return {
    /** A compile entered flight. `token` must be unique per compile. */
    begin(token, name) {
      if (active.has(token)) return;
      const h = hidden();
      active.set(token, {
        name,
        edge: now(),
        edgeTainted: h,
        hiddenDuring: h,
        measured: false,
        worst: 0,
        worstClean: 0,
        fStarted: 0,
        fResolved: 0,
        fTimeouts: 0,
        fRejected: 0,
        fMaxWait: 0,
      });
      if (active.size === 1) startLoop();
      emit("begin", name, token);
    },
    /**
     * The compile settled (or its device was lost). Returns its measurements
     * (see the header), or undefined for an unknown token - end() is
     * idempotent. `worstGapMs` / `worstVisibleGapMs` are absent when nothing
     * could be measured (no rAF in this environment).
     */
    end(token) {
      const c = active.get(token);
      if (!c) return undefined;
      active.delete(token);
      if (hasRaf()) {
        const h = hidden();
        if (h) c.hiddenDuring = true;
        close(c, now(), h);
      }
      if (!active.size) stopLoop();
      // Fences still parked as the compile settles: their wait so far counts.
      let oldest = 0;
      const t = now();
      for (const start of pendingFences.values()) oldest = Math.max(oldest, t - start);
      const out = {
        hiddenDuring: c.hiddenDuring,
        fencesStarted: c.fStarted,
        fencesResolved: c.fResolved,
        fenceTimeouts: c.fTimeouts,
        fencesRejected: c.fRejected,
        fencesPending: pendingFences.size,
        maxFenceWaitMs: Math.round(Math.max(c.fMaxWait, oldest)),
      };
      if (pendingFences.size) out.oldestPendingFenceMs = Math.round(oldest);
      if (c.measured) {
        out.worstGapMs = c.worst;
        out.worstVisibleGapMs = c.worstClean;
      }
      emit("end", c.name, out, token);
      return out;
    },
    /** The pump started awaiting a queue fence. Returns an id for fenceEnd(). */
    fenceStart() {
      const id = ++fenceSeq;
      pendingFences.set(id, now());
      for (const c of active.values()) c.fStarted++;
      return id;
    },
    /**
     * That fence ended after `waitMs`. `outcome`: "done" (the GPU completed it,
     * the default), "timeout" (the pump's watchdog killed it) or "rejected"
     * (onSubmittedWorkDone rejected - a lost device; NOT a completion).
     */
    fenceEnd(id, waitMs, outcome = "done") {
      pendingFences.delete(id);
      for (const c of active.values()) {
        if (outcome === "timeout") c.fTimeouts++;
        else if (outcome === "rejected") c.fRejected++;
        else c.fResolved++;
        if (waitMs > c.fMaxWait) c.fMaxWait = waitMs;
      }
    },
    /** Compiles currently tracked (the rAF loop runs iff this is > 0). */
    get size() {
      return active.size;
    },
    /** Whether the rAF loop is scheduled right now (tests, cost proof). */
    get looping() {
      return rafId !== null;
    },
    /**
     * Observe the tracker: `{ begin(name, token), end(name, result, token) }`,
     * either optional. The app persists its in-flight marks off these.
     * Returns an unsubscribe.
     */
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
}

/** The shared instance: renderer.js / preview.js feed it; app/src/diag.ts listens. */
export const compileGap = createGapTracker();
