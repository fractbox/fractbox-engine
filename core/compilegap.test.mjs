// W7-0 - the compile paint-gap tracker (core/compilegap.js), driven with a fake
// clock, a fake rAF and a fake visibility source: no browser, no GPU.
//
// Pins: (1) NO rAF loop exists unless a compile is in flight, (2) the worst
// rAF gap per compile has NO 30 s ceiling, (3) a hidden tab is told apart from
// a freeze, (4) GPU fences resolved / timed out / still parked while a compile
// ran are counted per compile, (5) overlapping compiles share one loop and
// each reports only its own span.
import test from "node:test";
import assert from "node:assert/strict";
import { createGapTracker } from "./compilegap.js";

function rig() {
  let t = 1000;
  let isHidden = false;
  let pending = null; // the single outstanding rAF callback
  let scheduled = 0;
  let cancelled = 0;
  let visCb = null;
  const tracker = createGapTracker({
    now: () => t,
    raf: (cb) => {
      scheduled++;
      pending = cb;
      return scheduled;
    },
    caf: () => {
      cancelled++;
      pending = null;
    },
    hidden: () => isHidden,
    watchVisibility: (cb) => {
      visCb = cb;
      return () => {
        visCb = null;
      };
    },
  });
  return {
    tracker,
    advance: (ms) => (t += ms),
    // Advance the clock then deliver one rAF callback (if one is scheduled).
    frame: (ms) => {
      t += ms;
      const cb = pending;
      pending = null;
      cb?.(t);
    },
    setHidden: (h) => {
      isHidden = h;
      visCb?.();
    },
    get hasPending() {
      return pending !== null;
    },
    get scheduled() {
      return scheduled;
    },
    get watching() {
      return visCb !== null;
    },
  };
}

test("no rAF loop and no visibility listener unless a compile is in flight", () => {
  const r = rig();
  assert.equal(r.tracker.size, 0);
  assert.equal(r.tracker.looping, false);
  assert.equal(r.hasPending, false);
  assert.equal(r.scheduled, 0, "constructing/idling schedules nothing");
  r.tracker.begin("a#1", "general:g0");
  assert.equal(r.tracker.looping, true, "loop starts on the first begin");
  assert.equal(r.watching, true);
  r.frame(16);
  r.tracker.end("a#1");
  assert.equal(r.tracker.looping, false, "loop stops on the last end");
  assert.equal(r.hasPending, false, "the pending rAF was cancelled");
  assert.equal(r.watching, false, "visibility listener removed");
  const s = r.scheduled;
  r.frame(16);
  assert.equal(r.scheduled, s, "nothing reschedules after the compile ended");
});

test("a healthy compile reports small gaps; the worst interval wins", () => {
  const r = rig();
  r.tracker.begin("a#1", "variant:x");
  r.frame(16);
  r.frame(17);
  r.frame(40);
  r.frame(16);
  r.advance(5); // compile resolves 5 ms after the last frame
  const out = r.tracker.end("a#1");
  assert.equal(out.worstGapMs, 40);
  assert.equal(out.worstVisibleGapMs, 40);
  assert.equal(out.hiddenDuring, false);
});

test("a freeze longer than 30 s is kept - no ceiling (the diag watchdog drops these)", () => {
  const r = rig();
  r.tracker.begin("a#1", "general:g256");
  r.frame(16);
  r.frame(48000); // 48 s with no paint
  r.frame(16);
  const out = r.tracker.end("a#1");
  assert.equal(out.worstGapMs, 48000);
  assert.equal(out.worstVisibleGapMs, 48000);
});

test("a freeze that lasts until the compile resolves is counted (trailing interval)", () => {
  const r = rig();
  r.tracker.begin("a#1", "general:g256");
  r.frame(16);
  r.advance(61000); // compositor frozen to the end; no rAF fired
  const out = r.tracker.end("a#1");
  assert.equal(out.worstGapMs, 61000);
});

test("a compile that ends before any frame measures begin->end", () => {
  const r = rig();
  r.tracker.begin("a#1", "variant:y");
  r.advance(7);
  assert.equal(r.tracker.end("a#1").worstGapMs, 7);
});

test("a hidden tab is flagged, and its dead interval is excluded from worstVisibleGapMs", () => {
  const r = rig();
  r.tracker.begin("a#1", "general:g0");
  r.frame(16);
  r.frame(16);
  r.advance(20000);
  r.setHidden(true); // user switched tabs 20 s in
  r.advance(30000); // no rAF while hidden
  r.setHidden(false);
  r.frame(16); // first frame after returning: a 50 s gap that is NOT a freeze
  r.frame(24);
  const out = r.tracker.end("a#1");
  assert.equal(out.hiddenDuring, true);
  assert.equal(out.worstGapMs, 50016, "the raw worst keeps the tainted interval");
  assert.equal(out.worstVisibleGapMs, 24, "…and the visible-only worst excludes it");
});

test("a compile that began while hidden is flagged hiddenDuring", () => {
  const r = rig();
  r.setHidden(true);
  r.tracker.begin("a#1", "prewarm:1");
  r.setHidden(false);
  r.frame(16);
  assert.equal(r.tracker.end("a#1").hiddenDuring, true);
});

test("a tick that fires while hidden does not count as a paint", () => {
  const r = rig();
  r.tracker.begin("a#1", "prewarm:2");
  r.setHidden(true);
  r.frame(900); // some engines still fire one rAF while hidden
  r.setHidden(false);
  r.frame(16); // spans the visibility change: tainted
  r.frame(16); // first clean interval
  const out = r.tracker.end("a#1");
  assert.equal(out.hiddenDuring, true);
  assert.equal(out.worstVisibleGapMs, 16);
  assert.equal(out.worstGapMs, 900);
});

test("overlapping compiles share ONE loop; each reports only its own span; the loop outlives the first end", () => {
  const r = rig();
  r.tracker.begin("a#1", "general:g0");
  r.frame(100); // a#1 sees 100
  r.tracker.begin("b#2", "variant:z"); // b begins mid-run
  assert.equal(r.tracker.size, 2);
  const before = r.scheduled;
  r.frame(30);
  r.frame(30);
  const a = r.tracker.end("a#1");
  assert.equal(r.tracker.looping, true, "loop keeps running for b");
  r.frame(500);
  const b = r.tracker.end("b#2");
  assert.equal(r.tracker.looping, false);
  assert.ok(r.scheduled > before);
  assert.equal(a.worstGapMs, 100);
  assert.equal(b.worstGapMs, 500, "b never saw a#1's 100 ms interval, only its own 30/30/500");
});

test("end() is idempotent and unknown tokens return undefined", () => {
  const r = rig();
  assert.equal(r.tracker.end("nope"), undefined);
  r.tracker.begin("a#1", "x");
  assert.ok(r.tracker.end("a#1"));
  assert.equal(r.tracker.end("a#1"), undefined);
  assert.equal(r.tracker.looping, false);
});

test("with no rAF in the environment nothing is measured and nothing loops", () => {
  let t = 0;
  const saved = globalThis.requestAnimationFrame;
  delete globalThis.requestAnimationFrame;
  try {
    const tr = createGapTracker({ now: () => t, hidden: () => false });
    tr.begin("a#1", "x");
    assert.equal(tr.looping, false);
    t = 99;
    const out = tr.end("a#1");
    assert.equal(out.worstGapMs, undefined, "no rAF: gap unmeasurable, not 0");
    assert.equal(out.worstVisibleGapMs, undefined);
  } finally {
    if (saved) globalThis.requestAnimationFrame = saved;
  }
});

test("fences: resolved, timed-out, rejected, still-parked and max wait are counted per compile in flight", () => {
  const r = rig();
  const f0 = r.tracker.fenceStart(); // no compile in flight: counts nowhere
  r.tracker.fenceEnd(f0, 5);
  r.tracker.begin("a#1", "general:g256");
  const f1 = r.tracker.fenceStart();
  r.tracker.fenceEnd(f1, 12, "done");
  const f2 = r.tracker.fenceStart();
  r.tracker.fenceEnd(f2, 10000, "timeout"); // watchdog-killed
  const f3 = r.tracker.fenceStart();
  r.tracker.fenceEnd(f3, 80, "rejected"); // device lost: NOT a completion
  r.tracker.fenceStart(); // parked, never ends before the compile does
  const f5 = r.tracker.fenceStart();
  r.tracker.fenceEnd(f5, 4500.4, "done");
  const out = r.tracker.end("a#1");
  assert.equal(out.fencesStarted, 5);
  assert.equal(out.fencesResolved, 2);
  assert.equal(out.fenceTimeouts, 1);
  assert.equal(out.fencesRejected, 1, "a rejected fence is counted apart from resolved");
  assert.equal(out.fencesPending, 1);
  assert.equal(out.maxFenceWaitMs, 10000);
});

test("a fence still parked when the compile settles contributes its age to maxFenceWaitMs (a 19 s stall is not 0)", () => {
  const r = rig();
  r.tracker.begin("a#1", "variant:z");
  const quick = r.tracker.fenceStart();
  r.advance(50);
  r.tracker.fenceEnd(quick, 50);
  r.tracker.fenceStart(); // the GPU stalls: this one never resolves
  r.frame(19000);
  const out = r.tracker.end("a#1");
  assert.equal(out.fencesResolved, 1);
  assert.equal(out.fencesPending, 1);
  assert.equal(out.oldestPendingFenceMs, 19000);
  assert.equal(out.maxFenceWaitMs, 19000, "not the 50 ms of the fence that did resolve");
});

test("a fence that ends later no longer counts as pending for the next compile", () => {
  const r = rig();
  r.tracker.begin("a#1", "a");
  const f = r.tracker.fenceStart();
  r.advance(100);
  const a = r.tracker.end("a#1");
  assert.equal(a.fencesPending, 1);
  r.tracker.fenceEnd(f, 100);
  r.tracker.begin("b#2", "b");
  const b = r.tracker.end("b#2");
  assert.equal(b.fencesPending, 0);
  assert.equal(b.oldestPendingFenceMs, undefined);
});

test("fence counts go to every compile in flight, and not to one that already ended", () => {
  const r = rig();
  r.tracker.begin("a#1", "a");
  r.tracker.begin("b#2", "b");
  const f1 = r.tracker.fenceStart();
  r.tracker.fenceEnd(f1, 30);
  const a = r.tracker.end("a#1");
  const f2 = r.tracker.fenceStart();
  r.tracker.fenceEnd(f2, 70);
  const b = r.tracker.end("b#2");
  assert.equal(a.fencesResolved, 1);
  assert.equal(a.maxFenceWaitMs, 30);
  assert.equal(b.fencesResolved, 2);
  assert.equal(b.maxFenceWaitMs, 70);
});

test("subscribe: begin/end are delivered, a throwing listener cannot break a compile, unsubscribe works", () => {
  const r = rig();
  const seen = [];
  const off = r.tracker.subscribe({
    begin: (name, token) => seen.push(["begin", name, token]),
    end: (name, res, token) => seen.push(["end", name, res.hiddenDuring, token]),
  });
  r.tracker.subscribe({
    begin() {
      throw new Error("boom");
    },
  });
  r.tracker.begin("a#1", "general:g0");
  r.tracker.end("a#1");
  assert.deepEqual(seen, [
    ["begin", "general:g0", "a#1"],
    ["end", "general:g0", false, "a#1"],
  ]);
  off();
  r.tracker.begin("b#2", "x");
  r.tracker.end("b#2");
  assert.equal(seen.length, 2, "unsubscribed");
});
