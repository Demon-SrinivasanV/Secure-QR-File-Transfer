// Checks our byte, crypto and compression code against Node's own (zlib, OpenSSL).
'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const zlib = require('node:zlib');
const { SQ, random } = require('./helpers.js');

const same = (a, b, message) => assert.ok(Buffer.from(a).equals(Buffer.from(b)), message);

test('UTF-8 matches Node, including emoji and broken surrogates', () => {
  for (const s of ['', 'plain', 'naïve café', '日本語', '📦 file 🧪.txt', 'bad \ud800 half', '\udc00', '\ud83d']) {
    same(SQ.utf8Encode(s), Buffer.from(s, 'utf8'), JSON.stringify(s));
    assert.equal(SQ.utf8Decode(SQ.utf8Encode(s)), Buffer.from(s, 'utf8').toString('utf8'));
  }
});

test('CRC-32 matches zlib, whole and in pieces', () => {
  const rnd = random(1);
  for (const n of [0, 1, 9, 1000]) {
    const b = rnd.bytes(n);
    assert.equal(SQ.crc32(b), zlib.crc32(b));
    assert.equal(SQ.crc32(b.subarray(n >> 1), SQ.crc32(b.subarray(0, n >> 1))), zlib.crc32(b));
  }
});

test('Base41 round-trips, stays in the QR alphabet and rejects junk', () => {
  const rnd = random(2);
  for (let n = 0; n < 300; n++) {
    const b = rnd.bytes(n), text = SQ.base41Encode(b);
    assert.match(text, /^[0-9A-Z$*\-./]*$/);
    assert.equal(text.length, (n >> 1) * 3 + (n & 1) * 2);
    same(SQ.base41Decode(text), b);
  }
  same(SQ.base41Decode(SQ.base41Encode(new Uint8Array(9999).fill(255))), new Uint8Array(9999).fill(255));
  for (const bad of ['0', '0000', 'ab0', '0 0', '///', '//', '%00', '\u0130\u0130\u0130']) assert.equal(SQ.base41Decode(bad), null, bad);
});

test('Base32 round-trips and forgives handwriting', () => {
  const rnd = random(3);
  for (let n = 0; n < 40; n++) {
    const b = rnd.bytes(n);
    same(SQ.base32Decode(SQ.base32Encode(b)), b);
  }
  same(SQ.base32Decode('10-l0 oi'), SQ.base32Decode('101001'));
  assert.equal(SQ.base32Decode('U'), null);
});

test('SHA-256, HMAC and PBKDF2 match OpenSSL', () => {
  const rnd = random(4);
  for (const n of [0, 1, 55, 56, 63, 64, 65, 119, 120, 1000, 100000]) {
    const b = rnd.bytes(n);
    same(SQ.sha256(b), crypto.createHash('sha256').update(b).digest(), 'length ' + n);
    const pieces = new SQ.Sha256();
    for (let i = 0; i < n;) { const step = 1 + rnd.int(200); pieces.update(b.subarray(i, i + step)); i += step; }
    same(pieces.digest(), crypto.createHash('sha256').update(b).digest(), 'pieces of ' + n);
    for (const k of [0, 5, 64, 65, 200]) {
      const key = rnd.bytes(k);
      same(SQ.hmac(key, [b.subarray(0, n >> 1), b.subarray(n >> 1)]), crypto.createHmac('sha256', key).update(b).digest());
    }
  }
  for (const [password, iterations] of [['', 1], ['pässwörd', 2], ['x'.repeat(100), 1001], ['correct horse', 20000]]) {
    const salt = rnd.bytes(8), key = new SQ.Pbkdf2(SQ.utf8Encode(password), salt, iterations);
    while (!key.step(777));
    same(key.key(), crypto.pbkdf2Sync(password, salt, iterations, 32, 'sha256'));
  }
});

test('a password gives the same keys with the PBKDF2 of the browser, without it, and if it fails', async t => {
  const salt = random(6).bytes(8), real = Object.getOwnPropertyDescriptor(globalThis, 'crypto');
  t.after(() => Object.defineProperty(globalThis, 'crypto', real));
  const keysWith = subtle => {
    Object.defineProperty(globalThis, 'crypto', { value: { subtle }, configurable: true });
    return new Promise(done => SQ.deriveKeys('pässwörd', salt, 30000, () => {}, done));
  };
  let used = 0;
  const theirs = await keysWith({
    importKey: (...a) => crypto.webcrypto.subtle.importKey(...a),
    deriveBits: (...a) => { used++; return crypto.webcrypto.subtle.deriveBits(...a); }
  });
  assert.equal(used, 1);
  const seal = keys => Buffer.concat(Object.values(keys.box.encrypt(new Uint8Array(12), new Uint8Array(9), new Uint8Array(0))));
  for (const subtle of [undefined, { importKey: () => Promise.reject(new Error('not here')) }]) {
    const ours = await keysWith(subtle);
    same(ours.nonce, theirs.nonce);
    same(seal(ours), seal(theirs));
  }
});

test('AES-256-GCM matches OpenSSL and refuses anything altered', () => {
  const rnd = random(5);
  for (let i = 0; i < 300; i++) {
    const key = rnd.bytes(32), nonce = rnd.bytes(12), extra = rnd.bytes(rnd.int(40)), data = rnd.bytes(i < 100 ? i : rnd.int(5000));
    const box = new SQ.Aes256Gcm(key).encrypt(nonce, data, extra);
    const ref = crypto.createCipheriv('aes-256-gcm', key, nonce).setAAD(extra);
    same(box.data, Buffer.concat([ref.update(data), ref.final()]));
    same(box.tag, ref.getAuthTag());
    same(new SQ.Aes256Gcm(key).decrypt(nonce, box.data, box.tag, extra), data);
    const target = [box.data, box.tag, extra, nonce, key].filter(b => b.length)[rnd.int(4)];
    target[rnd.int(target.length)] ^= 1 << rnd.int(8);
    assert.equal(new SQ.Aes256Gcm(key).decrypt(nonce, box.data, box.tag, extra), null);
  }
});

// Data with very different statistics, to reach every branch of the compressor.
function samples() {
  const rnd = random(6), list = [];
  const words = Array.from({ length: 500 }, () => Buffer.from(rnd.bytes(1 + rnd.int(9))).toString('hex'));
  const text = n => Buffer.from(Array.from({ length: n }, () => words[Math.floor(rnd.float() ** 3 * 500)]).join(' '));
  for (const n of [0, 1, 15, 16, 17, 100, 5000, 262144]) {
    list.push(rnd.bytes(n), new Uint8Array(n), rnd.bytes(n).map(v => v & 3), rnd.bytes(n).map(v => v < 250 ? 65 : v));
  }
  for (const n of [5, 50, 3000, 40000]) list.push(text(n));
  // Fibonacci-like counts force Huffman codes past the 15-bit limit.
  const skewed = [];
  for (let s = 0, a = 1, b = 1; s < 24; s++, [a, b] = [b, a + b]) for (let i = 0; i < a; i++) skewed.push(s * 7);
  list.push(Uint8Array.from(rnd.shuffle(skewed)));
  // Repeats at the far edge of the 32 KB window.
  for (const gap of [32766, 32767, 32768, 32769]) { const b = rnd.bytes(70000); b.copyWithin(gap, 0, 3000); b.fill(0, 40000); list.push(b); }
  return list;
}

test('deflate output is read by zlib, and is close to zlib in size', () => {
  let ours = 0, theirs = 0;
  for (const data of samples()) {
    const packed = SQ.deflate(data);
    if (!packed) continue;
    same(zlib.inflateRawSync(packed), data, 'length ' + data.length);
    same(SQ.inflate(packed, data.length), data);
    ours += packed.length;
    theirs += zlib.deflateRawSync(data).length;
  }
  assert.ok(ours < theirs * 1.05, `ours ${ours}, zlib ${theirs}`);
});

test('inflate reads everything zlib can produce', () => {
  for (const data of samples()) {
    for (const level of [0, 1, 6, 9]) for (const strategy of [0, 2, 3, 4]) {
      same(SQ.inflate(zlib.deflateRawSync(data, { level, strategy }), data.length), data);
    }
  }
});

test('inflate throws on damaged data and never hangs', () => {
  const rnd = random(7), data = Buffer.from('some text that repeats, some text that repeats '.repeat(50));
  const packed = zlib.deflateRawSync(data);
  let threw = 0;
  for (let i = 0; i < 3000; i++) {
    const bad = Uint8Array.from(packed);
    bad[rnd.int(bad.length)] ^= 1 << rnd.int(8);
    try { SQ.inflate(bad, data.length); } catch { threw++; }
  }
  assert.ok(threw > 1000);
  assert.throws(() => SQ.inflate(packed.subarray(0, 20), data.length));
  assert.throws(() => SQ.inflate(packed, data.length - 1));
  assert.throws(() => SQ.inflate(packed, data.length + 1));
});
