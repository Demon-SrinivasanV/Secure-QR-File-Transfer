/*
 * SHA-256, HMAC, PBKDF2 and AES-256-GCM.
 *
 * These are the standard algorithms, written out in full because the browser's own
 * crypto.subtle is missing in old browsers and on pages served over plain http.
 * test/core.test.js checks every one of them against Node's OpenSSL.
 */
(function (root) {
  'use strict';
  var SQ = root.SQ = root.SQ || {};

  // ---- SHA-256 ----

  var K = new Int32Array([
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
  ]);
  var INITIAL = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
  var W = new Int32Array(64);

  // One round over the 16 words the caller has put in W.
  function compress(h) {
    var i, x, y;
    for (i = 16; i < 64; i++) {
      x = W[i - 15];
      y = W[i - 2];
      W[i] = (x >>> 7 ^ x << 25 ^ x >>> 18 ^ x << 14 ^ x >>> 3) + W[i - 7] +
             (y >>> 17 ^ y << 15 ^ y >>> 19 ^ y << 13 ^ y >>> 10) + W[i - 16] | 0;
    }
    var a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], k = h[7];
    for (i = 0; i < 64; i++) {
      x = k + (e >>> 6 ^ e << 26 ^ e >>> 11 ^ e << 21 ^ e >>> 25 ^ e << 7) + (g ^ e & (f ^ g)) + K[i] + W[i] | 0;
      y = (a >>> 2 ^ a << 30 ^ a >>> 13 ^ a << 19 ^ a >>> 22 ^ a << 10) + (a & b | c & (a | b)) | 0;
      k = g; g = f; f = e;
      e = d + x | 0;
      d = c; c = b; b = a;
      a = x + y | 0;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += k;
  }

  function Sha256() {
    this.h = new Int32Array(INITIAL);
    this.pending = new Uint8Array(64);
    this.fill = 0;
    this.length = 0;
  }

  Sha256.prototype.update = function (data) {
    var i = 0, pending = this.pending;
    this.length += data.length;
    if (this.fill) {
      while (this.fill < 64 && i < data.length) pending[this.fill++] = data[i++];
      if (this.fill < 64) return this;
      this.block(pending, 0);
      this.fill = 0;
    }
    for (; i + 64 <= data.length; i += 64) this.block(data, i);
    while (i < data.length) pending[this.fill++] = data[i++];
    return this;
  };

  Sha256.prototype.block = function (data, p) {
    for (var i = 0; i < 16; i++, p += 4) {
      W[i] = data[p] << 24 | data[p + 1] << 16 | data[p + 2] << 8 | data[p + 3];
    }
    compress(this.h);
  };

  Sha256.prototype.digest = function () {
    var length = this.length, tail = new Uint8Array(this.fill < 56 ? 64 - this.fill : 128 - this.fill);
    tail[0] = 0x80;
    SQ.putU32(tail, tail.length - 8, Math.floor(length / 0x20000000));
    SQ.putU32(tail, tail.length - 4, length << 3);
    this.update(tail);
    return wordsToBytes(this.h);
  };

  function wordsToBytes(words) {
    var out = new Uint8Array(words.length * 4);
    for (var i = 0; i < words.length; i++) SQ.putU32(out, i * 4, words[i]);
    return out;
  }

  function sha256(data) {
    return new Sha256().update(data).digest();
  }

  // ---- HMAC and PBKDF2 ----

  function hmacStart(key, pad) {
    if (key.length > 64) key = sha256(key);
    var block = new Uint8Array(64);
    for (var i = 0; i < 64; i++) block[i] = (i < key.length ? key[i] : 0) ^ pad;
    return new Sha256().update(block);
  }

  // `parts` is an array of byte arrays, hashed as if joined together.
  function hmac(key, parts) {
    var inner = hmacStart(key, 0x36);
    for (var i = 0; i < parts.length; i++) inner.update(parts[i]);
    return hmacStart(key, 0x5c).update(inner.digest()).digest();
  }

  /*
   * PBKDF2-HMAC-SHA256 for a 32-byte key. Deliberately slow, so it runs in steps and
   * the page can stay responsive:  while (!p.step(20000)) ...;  key = p.key()
   */
  function Pbkdf2(password, salt, iterations) {
    this.inner = hmacStart(password, 0x36).h;
    this.outer = hmacStart(password, 0x5c).h;
    var first = hmac(password, [salt, new Uint8Array([0, 0, 0, 1])]);
    this.u = new Int32Array(8);
    for (var i = 0; i < 8; i++) this.u[i] = SQ.getU32(first, i * 4);
    this.t = new Int32Array(this.u);
    this.left = iterations - 1;
  }

  Pbkdf2.prototype.step = function (count) {
    var u = this.u, t = this.t, h = new Int32Array(8), i;
    // Both halves of the HMAC hash 32 bytes that follow one 64-byte block.
    function half(start, from) {
      h.set(start);
      for (i = 0; i < 8; i++) W[i] = from[i];
      W[8] = 0x80000000;
      for (i = 9; i < 15; i++) W[i] = 0;
      W[15] = 768;
      compress(h);
    }
    for (; count > 0 && this.left > 0; count--, this.left--) {
      half(this.inner, u);
      u.set(h);
      half(this.outer, u);
      u.set(h);
      for (i = 0; i < 8; i++) t[i] ^= u[i];
    }
    return this.left === 0;
  };

  Pbkdf2.prototype.key = function () {
    return wordsToBytes(this.t);
  };

  // ---- AES-256 ----

  var SBOX = new Uint8Array(256);
  var T0 = new Int32Array(256), T1 = new Int32Array(256), T2 = new Int32Array(256), T3 = new Int32Array(256);
  (function () {
    var p = 1, q = 1;
    do { // p runs through every nonzero field element, q through its inverse
      p = p ^ p << 1 & 255 ^ (p & 128 ? 0x1b : 0);
      q ^= q << 1; q ^= q << 2; q ^= q << 4; q &= 255;
      if (q & 128) q ^= 9;
      SBOX[p] = q ^ (q << 1 | q >> 7) & 255 ^ (q << 2 | q >> 6) & 255 ^ (q << 3 | q >> 5) & 255 ^ (q << 4 | q >> 4) & 255 ^ 0x63;
    } while (p !== 1);
    SBOX[0] = 0x63;
    for (var i = 0; i < 256; i++) {
      var s = SBOX[i], s2 = s << 1 ^ (s & 128 ? 0x11b : 0);
      var t = s2 << 24 | s << 16 | s << 8 | s ^ s2;
      T0[i] = t;
      T1[i] = t >>> 8 | t << 24;
      T2[i] = t >>> 16 | t << 16;
      T3[i] = t >>> 24 | t << 8;
    }
  })();

  function expandKey(key) {
    var w = new Int32Array(60), rcon = 1, i, t;
    for (i = 0; i < 8; i++) w[i] = SQ.getU32(key, i * 4);
    for (; i < 60; i++) {
      t = w[i - 1];
      if (i % 8 === 0) {
        t = t << 8 | t >>> 24;
      }
      if (i % 4 === 0) {
        t = SBOX[t >>> 24] << 24 | SBOX[t >>> 16 & 255] << 16 | SBOX[t >>> 8 & 255] << 8 | SBOX[t & 255];
      }
      if (i % 8 === 0) {
        t ^= rcon << 24;
        rcon = rcon << 1 ^ (rcon & 128 ? 0x11b : 0);
      }
      w[i] = w[i - 8] ^ t;
    }
    return w;
  }

  function encryptBlock(w, a, b, c, d, out) {
    a ^= w[0]; b ^= w[1]; c ^= w[2]; d ^= w[3];
    for (var i = 4; i < 56; i += 4) {
      var e = T0[a >>> 24] ^ T1[b >>> 16 & 255] ^ T2[c >>> 8 & 255] ^ T3[d & 255] ^ w[i];
      var f = T0[b >>> 24] ^ T1[c >>> 16 & 255] ^ T2[d >>> 8 & 255] ^ T3[a & 255] ^ w[i + 1];
      var g = T0[c >>> 24] ^ T1[d >>> 16 & 255] ^ T2[a >>> 8 & 255] ^ T3[b & 255] ^ w[i + 2];
      d = T0[d >>> 24] ^ T1[a >>> 16 & 255] ^ T2[b >>> 8 & 255] ^ T3[c & 255] ^ w[i + 3];
      a = e; b = f; c = g;
    }
    out[0] = (SBOX[a >>> 24] << 24 | SBOX[b >>> 16 & 255] << 16 | SBOX[c >>> 8 & 255] << 8 | SBOX[d & 255]) ^ w[56];
    out[1] = (SBOX[b >>> 24] << 24 | SBOX[c >>> 16 & 255] << 16 | SBOX[d >>> 8 & 255] << 8 | SBOX[a & 255]) ^ w[57];
    out[2] = (SBOX[c >>> 24] << 24 | SBOX[d >>> 16 & 255] << 16 | SBOX[a >>> 8 & 255] << 8 | SBOX[b & 255]) ^ w[58];
    out[3] = (SBOX[d >>> 24] << 24 | SBOX[a >>> 16 & 255] << 16 | SBOX[b >>> 8 & 255] << 8 | SBOX[c & 255]) ^ w[59];
  }

  // ---- GCM ----

  // What the 4 bits shifted out of the low end fold back into the high end.
  var FOLD = [0x0000, 0x1c20, 0x3840, 0x2460, 0x7080, 0x6ca0, 0x48c0, 0x54e0,
              0xe100, 0xfd20, 0xd940, 0xc560, 0x9180, 0x8da0, 0xa9c0, 0xb5e0];

  function Aes256Gcm(key) {
    this.w = expandKey(key);
    var h = new Int32Array(4), m = this.m = new Int32Array(64), i, j, k;
    encryptBlock(this.w, 0, 0, 0, 0, h);
    // m[4 * n] holds n * H for every 4-bit n (bit 3 is the lowest power).
    m.set(h, 32);
    for (i = 4; i > 0; i >>= 1) {
      var low = h[3] & 1;
      h[3] = h[3] >>> 1 | h[2] << 31;
      h[2] = h[2] >>> 1 | h[1] << 31;
      h[1] = h[1] >>> 1 | h[0] << 31;
      h[0] = h[0] >>> 1 ^ (low ? 0xe1000000 : 0);
      m.set(h, i * 4);
    }
    for (i = 2; i < 16; i *= 2) {
      for (j = 1; j < i; j++) {
        for (k = 0; k < 4; k++) m[(i + j) * 4 + k] = m[i * 4 + k] ^ m[j * 4 + k];
      }
    }
  }

  // Folds `data`, zero-padded to whole blocks, into the running hash y.
  Aes256Gcm.prototype.ghash = function (y, data) {
    var m = this.m, y0 = y[0], y1 = y[1], y2 = y[2], y3 = y[3], n = data.length;
    for (var p = 0; p < n; p += 16) {
      if (p + 16 <= n) {
        y0 ^= data[p] << 24 | data[p + 1] << 16 | data[p + 2] << 8 | data[p + 3];
        y1 ^= data[p + 4] << 24 | data[p + 5] << 16 | data[p + 6] << 8 | data[p + 7];
        y2 ^= data[p + 8] << 24 | data[p + 9] << 16 | data[p + 10] << 8 | data[p + 11];
        y3 ^= data[p + 12] << 24 | data[p + 13] << 16 | data[p + 14] << 8 | data[p + 15];
      } else {
        for (var q = p; q < n; q++) {
          var v = data[q] << 24 - (q - p & 3) * 8, word = q - p >> 2;
          if (word === 0) y0 ^= v; else if (word === 1) y1 ^= v; else if (word === 2) y2 ^= v; else y3 ^= v;
        }
      }
      var z0 = 0, z1 = 0, z2 = 0, z3 = 0;
      for (var i = 0; i < 32; i++) {
        var from = i < 8 ? y3 : i < 16 ? y2 : i < 24 ? y1 : y0;
        var t = (from >>> (i & 7) * 4 & 15) * 4, out = z3 & 15;
        z3 = (z3 >>> 4 | z2 << 28) ^ m[t + 3];
        z2 = (z2 >>> 4 | z1 << 28) ^ m[t + 2];
        z1 = (z1 >>> 4 | z0 << 28) ^ m[t + 1];
        z0 = z0 >>> 4 ^ FOLD[out] << 16 ^ m[t];
      }
      y0 = z0; y1 = z1; y2 = z2; y3 = z3;
    }
    y[0] = y0; y[1] = y1; y[2] = y2; y[3] = y3;
  };

  Aes256Gcm.prototype.counterMode = function (nonce, data) {
    var n0 = SQ.getU32(nonce, 0), n1 = SQ.getU32(nonce, 4), n2 = SQ.getU32(nonce, 8);
    var out = new Uint8Array(data.length), k = new Int32Array(4), whole = data.length & ~15, p = 0, c = 2;
    for (; p < whole; p += 16, c++) {
      encryptBlock(this.w, n0, n1, n2, c, k);
      var a = k[0], b = k[1], d = k[2], e = k[3];
      out[p] = data[p] ^ a >>> 24; out[p + 1] = data[p + 1] ^ a >>> 16;
      out[p + 2] = data[p + 2] ^ a >>> 8; out[p + 3] = data[p + 3] ^ a;
      out[p + 4] = data[p + 4] ^ b >>> 24; out[p + 5] = data[p + 5] ^ b >>> 16;
      out[p + 6] = data[p + 6] ^ b >>> 8; out[p + 7] = data[p + 7] ^ b;
      out[p + 8] = data[p + 8] ^ d >>> 24; out[p + 9] = data[p + 9] ^ d >>> 16;
      out[p + 10] = data[p + 10] ^ d >>> 8; out[p + 11] = data[p + 11] ^ d;
      out[p + 12] = data[p + 12] ^ e >>> 24; out[p + 13] = data[p + 13] ^ e >>> 16;
      out[p + 14] = data[p + 14] ^ e >>> 8; out[p + 15] = data[p + 15] ^ e;
    }
    if (p < data.length) {
      encryptBlock(this.w, n0, n1, n2, c, k);
      for (; p < data.length; p++) out[p] = data[p] ^ k[p >> 2 & 3] >>> 24 - (p & 3) * 8;
    }
    return out;
  };

  Aes256Gcm.prototype.tag = function (nonce, ciphertext, extra) {
    var y = new Int32Array(4), k = new Int32Array(4), lengths = new Uint8Array(16);
    this.ghash(y, extra);
    this.ghash(y, ciphertext);
    SQ.putU32(lengths, 4, extra.length * 8);
    SQ.putU32(lengths, 8, Math.floor(ciphertext.length / 0x20000000));
    SQ.putU32(lengths, 12, ciphertext.length << 3);
    this.ghash(y, lengths);
    encryptBlock(this.w, SQ.getU32(nonce, 0), SQ.getU32(nonce, 4), SQ.getU32(nonce, 8), 1, k);
    for (var i = 0; i < 4; i++) y[i] ^= k[i];
    return wordsToBytes(y);
  };

  // `extra` is authenticated but not encrypted. Returns { data, tag }.
  Aes256Gcm.prototype.encrypt = function (nonce, data, extra) {
    var out = this.counterMode(nonce, data);
    return { data: out, tag: this.tag(nonce, out, extra) };
  };

  // Returns null if the key is wrong or anything was altered.
  Aes256Gcm.prototype.decrypt = function (nonce, data, tag, extra) {
    var expected = this.tag(nonce, data, extra), diff = 0;
    for (var i = 0; i < 16; i++) diff |= expected[i] ^ tag[i];
    return diff ? null : this.counterMode(nonce, data);
  };

  SQ.Sha256 = Sha256;
  SQ.sha256 = sha256;
  SQ.hmac = hmac;
  SQ.Pbkdf2 = Pbkdf2;
  SQ.Aes256Gcm = Aes256Gcm;
})(typeof self !== 'undefined' ? self : globalThis);
