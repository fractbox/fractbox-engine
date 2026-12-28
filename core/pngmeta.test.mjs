// Zero-tooling test for the PNG text-chunk read/write. Run: node core/pngmeta.test.mjs
// (Named *.test.mjs so it stays out of the apps' served `core/*.js` surface —
// the test stays at the source of truth, never shipped into an app's core copy.)
import assert from 'node:assert/strict';
import { embedChunks, readChunks, readText, crc32 } from './pngmeta.js';
import { exportGLSL } from './shader.js'; // #716: prove the title can't escape the export
import { cleanText, MAX_NAME, sanitizeFormula } from './sanitize.js'; // #935
import { packContainer, unpackContainer, encodeFormula, decodeFormula, TAG } from './sharecodec.js'; // #935

let pass = 0;
const test = (name, fn) => {
  try {
    fn();
    pass++;
  } catch (e) {
    console.error(`✗ ${name}\n  ${e.message}`);
    process.exitCode = 1;
  }
};

const SIG = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
const concat = (...arrs) => {
  const out = new Uint8Array(arrs.reduce((n, a) => n + a.length, 0));
  let o = 0;
  for (const a of arrs) { out.set(a, o); o += a.length; }
  return out;
};

// Build a chunk INDEPENDENTLY of the module (readers don't verify CRC, so a
// placeholder crc is fine for base fixtures).
function rawChunk(type, data = new Uint8Array(0), crc = 0) {
  const t = new TextEncoder().encode(type);
  const out = new Uint8Array(4 + 4 + data.length + 4);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, data.length, false);
  out.set(t, 4);
  out.set(data, 8);
  dv.setUint32(8 + data.length, crc, false);
  return out;
}
// A minimal, structurally-valid PNG: sig + IHDR + IDAT + IEND.
const basePng = () => concat(
  new Uint8Array(SIG),
  rawChunk('IHDR', new Uint8Array(13)),
  rawChunk('IDAT', new Uint8Array([1, 2, 3, 4])),
  rawChunk('IEND'),
);

// First byte offset of a 4-char chunk type in the stream (test data has no
// collisions, so a plain scan is fine).
function indexOfType(png, type) {
  const t = new TextEncoder().encode(type);
  outer: for (let i = 0; i + t.length <= png.length; i++) {
    for (let j = 0; j < t.length; j++) if (png[i + j] !== t[j]) continue outer;
    return i;
  }
  return -1;
}

// Hand-built iTXt data payload (independent of the module's writer), so the
// reader is tested against a chunk it did not itself produce.
function itxtData(keyword, text) {
  const kw = new TextEncoder().encode(keyword);
  const val = new TextEncoder().encode(text);
  const d = new Uint8Array(kw.length + 1 + 2 + 1 + 1 + val.length); // kw \0 flag method lang\0 trans\0 text
  let o = 0;
  d.set(kw, o); o += kw.length + 1; // keyword + \0
  d[o++] = 0; // compression flag: uncompressed
  d[o++] = 0; // compression method
  o += 1;     // empty langTag + \0
  o += 1;     // empty translatedKeyword + \0
  d.set(val, o);
  return d;
}

// ── CRC known vector ────────────────────────────────────────────────────────
test('crc32 matches the well-known empty-IEND vector (0xAE426082)', () => {
  assert.equal(crc32(new TextEncoder().encode('IEND')), 0xae426082);
});

// ── round-trips ─────────────────────────────────────────────────────────────
test('embedChunks → readText round-trips a tEXt value', () => {
  const url = 'https://fractbox.com/#c=ABC-_123';
  const png = embedChunks(basePng(), [{ type: 'tEXt', keyword: 'Fractbox', text: url }]);
  assert.equal(readText(png, 'Fractbox'), url);
});

test('embedChunks → readText round-trips a UTF-8 iTXt value', () => {
  const name = 'Wörld ★ bulb — café';
  const png = embedChunks(basePng(), [{ type: 'iTXt', keyword: 'Title', text: name }]);
  assert.equal(readText(png, 'Title'), name);
});

test('readText finds a keyword written across BOTH tEXt and iTXt (the app usage)', () => {
  const png = embedChunks(basePng(), [
    { type: 'tEXt', keyword: 'Software', text: 'Fractbox (engine 0.2.0)' },
    { type: 'tEXt', keyword: 'Fractbox', text: 'https://fractbox.com/#c=Z' },
    { type: 'iTXt', keyword: 'Title', text: 'My Formula' },
  ]);
  assert.equal(readText(png, 'Software'), 'Fractbox (engine 0.2.0)');
  assert.equal(readText(png, 'Fractbox'), 'https://fractbox.com/#c=Z');
  assert.equal(readText(png, 'Title'), 'My Formula'); // iTXt — a tEXt-only reader fails here
});

// A tEXt-only readText would fail this: the Title lives in a hand-built iTXt
// chunk the module never wrote itself.
test('readText reads a hand-constructed iTXt chunk (not our own output)', () => {
  const png = concat(
    new Uint8Array(SIG),
    rawChunk('IHDR', new Uint8Array(13)),
    rawChunk('iTXt', itxtData('Title', 'héllo ★')),
    rawChunk('IEND'),
  );
  assert.equal(readText(png, 'Title'), 'héllo ★');
});

test('unknown keyword reads null', () => {
  const png = embedChunks(basePng(), [{ type: 'tEXt', keyword: 'Fractbox', text: 'x' }]);
  assert.equal(readText(png, 'Nope'), null);
});

// ── structure preserved ─────────────────────────────────────────────────────
test('embedded image keeps the PNG signature and ends with IEND', () => {
  const png = embedChunks(basePng(), [{ type: 'tEXt', keyword: 'Fractbox', text: 'x' }]);
  for (let i = 0; i < 8; i++) assert.equal(png[i], SIG[i]);
  const tail = new TextDecoder().decode(png.subarray(png.length - 8, png.length - 4));
  assert.equal(tail, 'IEND');
  const kinds = readChunks(png).map((c) => c.keyword);
  assert.deepEqual(kinds, ['Fractbox']);
});

test('text chunk is inserted BEFORE the first IDAT (reader compatibility)', () => {
  const png = embedChunks(basePng(), [{ type: 'tEXt', keyword: 'Fractbox', text: 'x' }]);
  const t = indexOfType(png, 'tEXt');
  const idat = indexOfType(png, 'IDAT');
  assert.ok(t > 0 && idat > 0 && t < idat, `tEXt(${t}) must precede IDAT(${idat})`);
});

// ── untrusted-input contract: never throw ───────────────────────────────────
test('readChunks on non-PNG returns [] (no throw)', () => {
  assert.deepEqual(readChunks(new Uint8Array([1, 2, 3])), []);
  assert.deepEqual(readChunks(new Uint8Array(0)), []);
  assert.equal(readText(new Uint8Array([9, 9, 9]), 'Fractbox'), null);
});

test('readChunks on a truncated PNG returns cleanly (no throw)', () => {
  const png = embedChunks(basePng(), [{ type: 'tEXt', keyword: 'Fractbox', text: 'hello' }]);
  const cut = png.subarray(0, 20); // sig + partial IHDR
  assert.deepEqual(readChunks(cut), []);
});

// ── embed contract: bad input throws ────────────────────────────────────────
test('embedChunks throws on a bad signature', () => {
  assert.throws(() => embedChunks(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]), []));
});

test('embedChunks rejects an out-of-range keyword', () => {
  assert.throws(() => embedChunks(basePng(), [{ type: 'tEXt', keyword: '', text: 'x' }]));
  assert.throws(() => embedChunks(basePng(), [{ type: 'tEXt', keyword: ' lead', text: 'x' }]));
});

// ── #716: a hostile PNG Title must not escape the exported-GLSL comment ──────
// openFormulaPng assigns a PNG's Title chunk straight to formula.name, and a
// flat formula is never re-sanitized on load, so a newline in the title used to
// break out of the `// JIT formula:` comment and become attacker-controlled
// shader source in an exported .glsl. pngmeta stays a faithful reader; the
// exporter now neutralizes comment-breaking sequences at the emit site.
test('a PNG Title with newlines / "*/" cannot break out of the exported GLSL comment (#716)', () => {
  const payload = 'Evil\n*/\nvoid pwned(){ gl_FragColor = vec4(1.0); } //';
  const png = embedChunks(basePng(), [
    { type: 'tEXt', keyword: 'Fractbox', text: 'https://fractbox.com/#c=Z' },
    { type: 'iTXt', keyword: 'Title', text: payload },
  ]);
  // Faithful read: the reader returns the title verbatim (else the test would
  // pass for the wrong reason — because the payload was silently mangled here).
  assert.equal(readText(png, 'Title'), payload);

  const name = readText(png, 'Title');
  const glsl = exportGLSL({ name, addC: false, deOption: 2, ops: [{ key: 'scale', values: [2] }] });
  // The injected tokens must never reach code position: no line carrying the
  // payload may sit OUTSIDE a `//` comment.
  const leaked = glsl
    .split('\n')
    .filter((l) => l.includes('void pwned') && !l.trimStart().startsWith('//'));
  assert.deepEqual(leaked, [], `payload escaped the comment: ${JSON.stringify(leaked)}`);
  // Preserved (neutralized, not dropped) on the header line, and no surviving
  // block-comment terminator anywhere in the emitted source.
  assert.match(glsl, /\/\/ JIT formula: Evil/);
  assert.ok(!glsl.includes('*/'), 'a "*/" survived into the exported GLSL');
});

// ── #716: text-chunk decode is bounded (no unbounded allocation) ─────────────
test('an oversized text chunk is skipped on its declared length; later small chunks still read (#716)', () => {
  // A 1 MB tEXt value — far past any metadata we author. Pre-fix this decoded
  // char-by-char before the keyword was even checked (a 128 MB chunk → ~1 GB
  // heap + a frozen main thread). The buffer here IS the "file already in
  // memory"; the fix is that we never build the *string* for it, and the walk
  // continues so a legitimate chunk placed AFTER the hostile one still reads.
  const bigData = concat(
    new TextEncoder().encode('Bulk'), new Uint8Array([0]), new Uint8Array(1024 * 1024),
  );
  const smallData = concat(
    new TextEncoder().encode('Fractbox'), new Uint8Array([0]),
    new TextEncoder().encode('https://fractbox.com/#c=Z'),
  );
  const png = concat(
    new Uint8Array(SIG),
    rawChunk('IHDR', new Uint8Array(13)),
    rawChunk('tEXt', bigData),   // hostile — skipped without decoding
    rawChunk('tEXt', smallData), // legit — AFTER the hostile one
    rawChunk('IDAT', new Uint8Array([1, 2, 3, 4])),
    rawChunk('IEND'),
  );
  assert.deepEqual(readChunks(png).map((c) => c.keyword), ['Fractbox']);
  assert.equal(readText(png, 'Bulk'), null);
  assert.equal(readText(png, 'Fractbox'), 'https://fractbox.com/#c=Z');
});

test('cumulative text past the total budget stops decoding (#716)', () => {
  // Six ~60 KB chunks: each under the per-chunk cap, but together past the
  // file-wide budget, so the later ones are skipped rather than decoded.
  const filler = (kw) =>
    concat(new TextEncoder().encode(kw), new Uint8Array([0]), new Uint8Array(60 * 1024));
  const png = concat(
    new Uint8Array(SIG),
    rawChunk('IHDR', new Uint8Array(13)),
    rawChunk('tEXt', filler('t0')), rawChunk('tEXt', filler('t1')),
    rawChunk('tEXt', filler('t2')), rawChunk('tEXt', filler('t3')),
    rawChunk('tEXt', filler('t4')), rawChunk('tEXt', filler('t5')),
    rawChunk('IEND'),
  );
  const n = readChunks(png).length;
  assert.ok(n >= 1 && n < 6, `budget should cut decoding off partway, got ${n}`);
});

// ── #935: cap and clean the embedded Title before it becomes formula.name ────
// #735 (above) closed the exported-GLSL injection at the EMIT site and bounded
// the chunk's byte length; the remaining gap (#716's acceptance item 2) is that
// openFormulaPng still assigns the raw Title to formula.name with no cap or
// cleaning of its own — pngmeta stays a faithful reader (readText returns the
// chunk verbatim, asserted below), so the fence belongs at the assignment
// site, via the same `cleanText`/`MAX_NAME` every other formula name goes
// through (core/sanitize.js sanitizeFlat).

test('an over-long PNG title is capped at MAX_NAME (#935)', () => {
  const payload = 'A'.repeat(5000);
  const png = embedChunks(basePng(), [{ type: 'iTXt', keyword: 'Title', text: payload }]);
  // Faithful read first — the reader itself carries no length policy.
  assert.equal(readText(png, 'Title'), payload);
  const cleaned = cleanText(readText(png, 'Title'), MAX_NAME, 'fallback');
  assert.equal(cleaned.length, MAX_NAME);
  assert.equal(cleaned, payload.slice(0, MAX_NAME));
});

test('control characters (incl. NUL and DEL and embedded newlines) in a PNG title are neutralized to spaces (#935)', () => {
  // Escape sequences rather than literal bytes — a raw NUL/DEL in the source
  // makes tools (grep, `file`, some diff viewers) treat this file as binary.
  const payload = 'Evil\u0000Name\nSecond\u007Fline';
  const png = embedChunks(basePng(), [{ type: 'iTXt', keyword: 'Title', text: payload }]);
  const cleaned = cleanText(readText(png, 'Title'), MAX_NAME, 'fallback');
  for (let i = 0; i < cleaned.length; i++) {
    const c = cleaned.charCodeAt(i);
    assert.ok(
      !(c < 0x20 || c === 0x7f || c === 0x2028 || c === 0x2029),
      `control char 0x${c.toString(16)} survived cleaning`,
    );
  }
  assert.equal(cleaned, 'Evil Name Second line');
});

test('bidi formatting characters (override + isolate) in a PNG title are neutralized alongside control chars (#935)', () => {
  // U+202E RIGHT-TO-LEFT OVERRIDE and U+2066 LEFT-TO-RIGHT ISOLATE — text-
  // direction spoofing chars ("Trojan Source" style), zero-width so a naive
  // control-char-only fence would let them through unnoticed: the DISPLAYED
  // name would lie about its own content even though no visible glyph moved.
  // Escape sequences (not literal chars) so this file stays plain-text greppable.
  const payload = ('\u202Eevil\u0000name\ntail\u2066x').repeat(10);
  const png = embedChunks(basePng(), [{ type: 'iTXt', keyword: 'Title', text: payload }]);
  const cleaned = cleanText(readText(png, 'Title'), MAX_NAME, 'fallback');
  assert.ok(cleaned.length <= MAX_NAME, `title not capped: ${cleaned.length} chars`);
  assert.ok(!cleaned.includes('\u0000'), 'NUL survived cleaning');
  assert.ok(!cleaned.includes('\n'), 'newline survived cleaning');
  assert.ok(!cleaned.includes('\u202E'), 'RIGHT-TO-LEFT OVERRIDE survived cleaning');
  assert.ok(!cleaned.includes('\u2066'), 'LEFT-TO-RIGHT ISOLATE survived cleaning');
});

test('an otherwise-valid PNG (legit share + a normal Title) still imports its formula, and a normal name is byte-identical after cleaning (#935)', () => {
  const formula = {
    name: 'placeholder', // FORMULA section carries no name — decodeShare regenerates one
    addC: false,
    deOption: 2,
    iters: 12,
    ops: [
      { key: 'boxFold', values: [1.4] },
      { key: 'scale', values: [2] },
    ],
    camera: { yawDeg: 10, pitchDeg: 5, dist: 12, fovDeg: 40 },
  };
  const hash = '#c=' + packContainer([{ tag: TAG.FORMULA, bytes: encodeFormula(formula) }]);
  const title = 'My Cool Formula';
  const png = embedChunks(basePng(), [
    { type: 'tEXt', keyword: 'Fractbox', text: `https://fractbox.com/${hash}` },
    { type: 'iTXt', keyword: 'Title', text: title },
  ]);

  // The formula itself still decodes + sanitizes cleanly (unaffected by the
  // title cleaning, which is a separate assignment on a separate chunk).
  const url = readText(png, 'Fractbox');
  const embeddedHash = new URL(url).hash;
  const c = new URLSearchParams(embeddedHash.replace(/^#/, '')).get('c');
  const { sections } = unpackContainer(c);
  const decoded = sanitizeFormula(decodeFormula(sections.get(TAG.FORMULA)));
  assert.deepEqual(
    decoded.ops.map((o) => o.key),
    ['boxFold', 'scale'],
  );

  // A normal, in-budget title round-trips byte-identical through cleanText —
  // the #935 fix must not mangle legit names.
  const cleaned = cleanText(readText(png, 'Title'), MAX_NAME, decoded.name);
  assert.equal(cleaned, title);
});

console.log(`pngmeta: ${pass} passed`);
