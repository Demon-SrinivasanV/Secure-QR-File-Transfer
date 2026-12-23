/*
 * Arithmetic in the finite field GF(256) that QR codes use for error correction.
 * The spare codes in transport.js use the same field.
 */
(function (root) {
  'use strict';
  var SQ = root.SQ = root.SQ || {};

  var EXP = new Uint8Array(512), LOG = new Uint8Array(256), PRODUCT = new Uint8Array(65536);
  for (var i = 0, x = 1; i < 255; i++) {
    EXP[i] = EXP[i + 255] = x;
    LOG[x] = i;
    x = x << 1 ^ (x & 128 ? 0x11d : 0);
  }
  for (var a = 1; a < 256; a++) {
    for (var b = 1; b < 256; b++) PRODUCT[a << 8 | b] = EXP[LOG[a] + LOG[b]];
  }

  SQ.gf = {
    exp: EXP,
    log: LOG,
    product: PRODUCT, // product[a << 8 | b]
    inverse: function (v) { return EXP[255 - LOG[v]]; },

    // target += factor * source, element by element
    addProduct: function (target, source, factor) {
      if (!factor) return;
      for (var i = 0, row = factor << 8, n = target.length; i < n; i++) target[i] ^= PRODUCT[row | source[i]];
    }
  };
})(typeof self !== 'undefined' ? self : globalThis);
