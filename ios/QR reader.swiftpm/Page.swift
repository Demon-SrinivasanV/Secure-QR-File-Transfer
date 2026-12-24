// The page qr-reader.html. build.js writes this file, so do not change it here.

let page = #"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="X-UA-Compatible" content="IE=edge"> <!-- or Internet Explorer imitates version 7 on company networks -->
<!-- This line makes the browser refuse every network connection from this page. -->
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline' blob:; worker-src blob:; style-src 'unsafe-inline'; img-src data: blob:; media-src blob:; form-action 'none'; base-uri 'none'">
<meta name="color-scheme" content="only light">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>QR reader</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 7 7'%3E%3Cpath fill='%23fff' d='M0 0h7v7H0z'/%3E%3Cpath fill='%2300944a' d='M0 0h7v7H0zM1 1v5h5V1zM2 2h3v3H2z' fill-rule='evenodd'/%3E%3C/svg%3E">
<style>
html, body { margin: 0; }
/* The same signal flag colours as the maker, plus green for "got it". The black frame
   around the picture is the signal: it turns green once a whole screen has been read. */
.qrr {
  --navy: #0b3b84; --pale: #dbe3ef; --green: #00944a; --amber: #ffb81c; --red: #e4002b; --quiet: #3c4654;
  --signs: Bahnschrift, "DIN Alternate", "Roboto Condensed", "Arial Narrow", Arial, sans-serif;
  color-scheme: only light; color: #000; background: #fff; min-height: 100vh; padding: 32px 4vw 60px; padding: 32px clamp(16px, 4vw, 64px) 60px;
  font: 17px/1.5 "Segoe UI", "Helvetica Neue", "Noto Sans", Arial, sans-serif;
}
.qrr, .qrr * { box-sizing: border-box; }
.qrr [hidden] { display: none !important; }
.qrr h1, .qrr h2, .qrr button, .qrr label, .qrr summary, .qrr .qrr-say { font-family: var(--signs); font-weight: 600; }
.qrr h1 { font-size: clamp(28px, 3.6vw, 50px); line-height: 1.05; letter-spacing: -0.5px; margin: 0 0 12px; text-wrap: balance; }
.qrr h2 { font-size: 26px; line-height: 1.2; margin: 0; overflow-wrap: anywhere; }
.qrr p { margin: 0 0 12px; }
.qrr-name { font: 600 20px var(--signs); margin-bottom: 24px; }
.qrr-mark { display: inline-block; width: 26px; height: 26px; border: 4px solid var(--green); padding: 4px; vertical-align: -5px; margin-right: 10px; }
.qrr-mark i { display: block; width: 10px; height: 10px; background: var(--green); }

.qrr button { font-size: 19px; line-height: 1; min-height: 46px; padding: 0 18px; border: 2px solid var(--navy); border-radius: 0; background: #fff; color: var(--navy); cursor: pointer; }
.qrr button:hover { background: #e4edfb; }
.qrr button.qrr-main { background: var(--navy); color: #fff; }
.qrr button.qrr-main:hover { background: #072a61; }
.qrr button.qrr-small { font-size: 16px; min-height: 36px; padding: 0 12px; }
.qrr input, .qrr select, .qrr textarea { font: inherit; color: #000; background: #fff; border: 2px solid #000; border-radius: 0; padding: 7px 10px; }
.qrr button:focus-visible, .qrr input:focus-visible, .qrr select:focus-visible, .qrr textarea:focus-visible, .qrr summary:focus-visible { outline: 4px solid var(--amber); outline-offset: 2px; }

.qrr-desk { display: grid; grid-template-columns: minmax(0, 1.5fr) minmax(320px, 1fr); gap: 32px clamp(24px, 4vw, 64px); align-items: start; }

/* The contrast themes of Windows replace all colours. Where the colour is the message, it has to stay. */
.qrr-view, .qrr-bar, .qrr-key i { forced-color-adjust: none; }
.qrr-view { position: relative; aspect-ratio: 16 / 9; border: 16px solid #000; background: #fff; color: #000; transition: border-color .15s; }
.qrr-view.qrr-on { background: #000; }
.qrr-view[data-light=part] { border-color: var(--amber); }
.qrr-view[data-light=read] { border-color: var(--green); }
.qrr-view.qrr-over { border-color: var(--navy); background: #e4edfb; }
.qrr-view canvas { position: absolute; top: 0; left: 0; width: 100%; height: 100%; }
.qrr-flash { position: absolute; top: 0; right: 0; bottom: 0; left: 0; border: 44px solid var(--green); opacity: 0; pointer-events: none; }
.qrr-invite { display: flex; flex-direction: column; justify-content: center; height: 100%; padding: 20px 4vw; padding: 20px clamp(16px, 4vw, 56px); overflow: auto; }
.qrr-invite p { max-width: 36em; }
.qrr:not(.qrr-phone) .qrr-touch, .qrr-phone .qrr-mouse { display: none; }
.qrr-row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }

.qrr-say { font-size: clamp(22px, 2.4vw, 32px); line-height: 1.2; min-height: 1.2em; margin: 16px 0 14px !important; }
.qrr-tools { margin-bottom: 16px; }
.qrr-tools label { font-size: 17px; display: flex; align-items: center; gap: 8px; }
.qrr-tools input[type=checkbox] { width: 18px; height: 18px; accent-color: var(--navy); }
.qrr-tools select { max-width: 15em; }

.qrr-files { list-style: none; margin: 0 0 20px; padding: 0; max-height: 380px; overflow: auto; }
.qrr-files li { display: flex; flex-wrap: wrap; gap: 2px 16px; padding: 7px 0; border-top: 2px solid var(--pale); align-items: baseline; }
.qrr-files span:first-child { flex: 1 1 12em; overflow-wrap: anywhere; }
.qrr-files .qrr-bad { flex-basis: 100%; }
.qrr details { margin-bottom: 14px; }
.qrr summary { cursor: pointer; font-size: 17px; }
.qrr textarea { display: block; width: 100%; height: 110px; margin: 8px 0; font-size: 16px; }

.qrr-note { font-size: 15px; color: var(--quiet); }
.qrr-bad { border-left: 8px solid var(--red); padding: 4px 0 4px 12px; }

.qrr-card { margin-bottom: 36px; }
.qrr-card.qrr-done { border-left: 16px solid var(--green); padding-left: 20px; }
.qrr-bar { height: 14px; background: var(--pale); margin: 12px 0 8px; }
.qrr-bar i { display: block; height: 100%; width: 0; background: var(--navy); }
.qrr-map { display: block; width: 100%; margin-bottom: 6px; touch-action: pan-y; }
.qrr-key { display: flex; flex-wrap: wrap; gap: 0 16px; font-size: 14px; color: var(--quiet); margin-bottom: 14px !important; }
.qrr-key i { display: inline-block; width: 11px; height: 11px; margin-right: 5px; }
.qrr-list { font: 600 24px/1.35 var(--signs); overflow-wrap: anywhere; margin-bottom: 6px !important; }
.qrr-code { font: 600 18px/1.4 var(--signs); overflow-wrap: anywhere; }
.qrr-card form { margin: 14px 0; }
.qrr-card form label { display: block; margin-bottom: 4px; }
.qrr-card form input { flex: 1 1 10em; min-width: 0; height: 46px; }

@media (max-width: 900px) {
  .qrr { padding-top: 16px; }
  .qrr-name { margin-bottom: 14px; }
  .qrr-desk { grid-template-columns: minmax(0, 1fr); }
  .qrr-view { border-width: 12px; }
  .qrr-view:not(.qrr-on) { aspect-ratio: auto; padding: 12px 0; }
  .qrr-files { max-height: 132px; } /* leaves room for the received files below */
  .qrr-view.qrr-on { aspect-ratio: var(--shape, 1.78); max-height: 62vh; margin: 0 auto; }
}
/* Browsers from before 2021 know neither aspect-ratio nor gaps in a row. */
@supports not (aspect-ratio: 1) {
  .qrr-view.qrr-on { height: 56vw; max-height: 62vh; }
  .qrr-row > * { margin: 0 10px 10px 0; }
  .qrr-card { margin-top: 30px; }
}
/* A phone on its side: the whole picture, and everything there is to press next to it. */
@media (max-height: 500px) and (orientation: landscape) {
  .qrr { padding-top: 10px; }
  .qrr-watching .qrr-name { display: none; }
  .qrr-watching .qrr-desk > section:first-child { display: grid; grid-template-columns: minmax(0, 1fr) minmax(180px, 26%); gap: 0 16px; align-content: start; }
  .qrr-watching .qrr-desk > section:first-child > * { grid-column: 2; }
  .qrr-watching .qrr-desk > section:first-child > .qrr-view { grid-column: 1; grid-row: 1 / span 6; margin: 0; aspect-ratio: auto; max-height: none; height: calc(100vh - 20px); height: calc(100svh - 20px); }
}
</style>
</head>
<body>
<div id="reader"><noscript>This page needs JavaScript. It runs entirely on this device.</noscript></div>
<script>
/*
 * Byte helpers: UTF-8, CRC-32, and the two text encodings used inside QR codes.
 *
 * Every file that ends up in qr-maker.html is plain ES5 and avoids newer browser
 * APIs, because browsers on air-gapped machines are often old.
 */
(function (root) {
  'use strict';
  var SQ = root.SQ = root.SQ || {};

  function concat(parts) {
    var length = 0, i;
    for (i = 0; i < parts.length; i++) length += parts[i].length;
    var out = new Uint8Array(length);
    for (i = 0, length = 0; i < parts.length; i++) {
      out.set(parts[i], length);
      length += parts[i].length;
    }
    return out;
  }

  function utf8Encode(text) {
    var out = [];
    for (var i = 0; i < text.length; i++) {
      var c = text.charCodeAt(i);
      if (c >= 0xd800 && c < 0xe000) {
        var next = c < 0xdc00 && i + 1 < text.length ? text.charCodeAt(i + 1) : 0;
        if (next >= 0xdc00 && next < 0xe000) {
          c = 0x10000 + ((c - 0xd800) << 10) + (next - 0xdc00);
          i++;
        } else {
          c = 0xfffd; // half of a surrogate pair on its own
        }
      }
      if (c < 0x80) out.push(c);
      else if (c < 0x800) out.push(0xc0 | c >> 6, 0x80 | c & 63);
      else if (c < 0x10000) out.push(0xe0 | c >> 12, 0x80 | c >> 6 & 63, 0x80 | c & 63);
      else out.push(0xf0 | c >> 18, 0x80 | c >> 12 & 63, 0x80 | c >> 6 & 63, 0x80 | c & 63);
    }
    return new Uint8Array(out);
  }

  // Only used on data that utf8Encode produced and a checksum has already vouched for.
  function utf8Decode(bytes) {
    var out = '';
    for (var i = 0; i < bytes.length;) {
      var c = bytes[i++];
      if (c >= 0xf0) c = (c & 7) << 18 | (bytes[i++] & 63) << 12 | (bytes[i++] & 63) << 6 | bytes[i++] & 63;
      else if (c >= 0xe0) c = (c & 15) << 12 | (bytes[i++] & 63) << 6 | bytes[i++] & 63;
      else if (c >= 0xc0) c = (c & 31) << 6 | bytes[i++] & 63;
      if (c >= 0x10000) {
        c -= 0x10000;
        out += String.fromCharCode(0xd800 + (c >> 10), 0xdc00 + (c & 1023));
      } else {
        out += String.fromCharCode(c);
      }
    }
    return out;
  }

  function putU32(bytes, offset, value) {
    bytes[offset] = value >>> 24;
    bytes[offset + 1] = value >>> 16;
    bytes[offset + 2] = value >>> 8;
    bytes[offset + 3] = value;
  }

  function getU32(bytes, offset) {
    return (bytes[offset] << 24 | bytes[offset + 1] << 16 | bytes[offset + 2] << 8 | bytes[offset + 3]) >>> 0;
  }

  function toHex(bytes) {
    var out = '';
    for (var i = 0; i < bytes.length; i++) out += (bytes[i] < 16 ? '0' : '') + bytes[i].toString(16);
    return out;
  }

  var CRC = new Int32Array(256);
  for (var n = 0; n < 256; n++) {
    var r = n;
    for (var bit = 0; bit < 8; bit++) r = r & 1 ? r >>> 1 ^ 0xedb88320 : r >>> 1;
    CRC[n] = r;
  }

  // Pass a previous result as `seed` to continue over several pieces.
  function crc32(bytes, seed) {
    var c = ~(seed || 0);
    for (var i = 0; i < bytes.length; i++) c = CRC[(c ^ bytes[i]) & 255] ^ c >>> 8;
    return ~c >>> 0;
  }

  /*
   * Base41: 2 bytes become 3 characters. All 41 characters belong to the QR
   * "alphanumeric" set, which packs them at 5.5 bits each, so this costs 3% over raw
   * bytes. In return every code is plain text that any scanner app can read out intact.
   * Space, % and + are left out because apps like to trim or decode them.
   */
  var B41 = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ$*-./';
  var B41_CODE = [], B41_VALUE = new Int8Array(128);
  for (n = 0; n < 128; n++) B41_VALUE[n] = -1;
  for (n = 0; n < 41; n++) {
    B41_CODE.push(B41.charCodeAt(n));
    B41_VALUE[B41.charCodeAt(n)] = n;
  }

  function base41Encode(bytes) {
    var out = '', codes = [], i, v;
    for (i = 0; i + 1 < bytes.length; i += 2) {
      v = bytes[i] << 8 | bytes[i + 1];
      codes.push(B41_CODE[v % 41], B41_CODE[(v / 41 | 0) % 41], B41_CODE[v / 1681 | 0]);
      if (codes.length > 6000) {
        out += String.fromCharCode.apply(null, codes);
        codes = [];
      }
    }
    if (i < bytes.length) codes.push(B41_CODE[bytes[i] % 41], B41_CODE[bytes[i] / 41 | 0]);
    return out + String.fromCharCode.apply(null, codes);
  }

  function base41Digit(text, i) {
    var code = text.charCodeAt(i);
    return code < 128 ? B41_VALUE[code] : -1;
  }

  // Returns null if the text is not valid Base41.
  function base41Decode(text) {
    var tail = text.length % 3;
    if (tail === 1) return null;
    var out = new Uint8Array((text.length - tail) / 3 * 2 + (tail ? 1 : 0));
    for (var i = 0, o = 0; i < text.length; i += 3) {
      var last = i + 2 >= text.length;
      var a = base41Digit(text, i), b = base41Digit(text, i + 1), c = last ? 0 : base41Digit(text, i + 2);
      var v = a + b * 41 + c * 1681;
      if (a < 0 || b < 0 || c < 0 || v > (last ? 255 : 65535)) return null;
      if (!last) out[o++] = v >> 8;
      out[o++] = v;
    }
    return out;
  }

  // Crockford Base32: no I, L, O or U, so codes survive being read and typed by hand.
  var B32 = '0123456789ABCDEFGHJKMNPQRSTVWXYZ';

  function base32Encode(bytes) {
    var out = '', buffer = 0, bits = 0;
    for (var i = 0; i < bytes.length; i++) {
      buffer = buffer << 8 | bytes[i];
      for (bits += 8; bits >= 5; bits -= 5) out += B32.charAt(buffer >> bits - 5 & 31);
      buffer &= (1 << bits) - 1;
    }
    return bits ? out + B32.charAt(buffer << 5 - bits & 31) : out;
  }

  // Forgives lower case, dashes, spaces, and O/I/L typed for 0/1/1. Null if invalid.
  function base32Decode(text) {
    text = text.toUpperCase().replace(/[\s-]/g, '').replace(/O/g, '0').replace(/[IL]/g, '1');
    var out = [], buffer = 0, bits = 0;
    for (var i = 0; i < text.length; i++) {
      var v = B32.indexOf(text.charAt(i));
      if (v < 0) return null;
      buffer = buffer << 5 | v;
      bits += 5;
      if (bits >= 8) {
        bits -= 8;
        out.push(buffer >> bits);
        buffer &= (1 << bits) - 1;
      }
    }
    return new Uint8Array(out);
  }

  SQ.concat = concat;
  SQ.utf8Encode = utf8Encode;
  SQ.utf8Decode = utf8Decode;
  SQ.putU32 = putU32;
  SQ.getU32 = getU32;
  SQ.toHex = toHex;
  SQ.crc32 = crc32;
  SQ.base41Encode = base41Encode;
  SQ.base41Decode = base41Decode;
  SQ.base32Encode = base32Encode;
  SQ.base32Decode = base32Decode;
})(typeof self !== 'undefined' ? self : globalThis);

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

/*
 * Compression: raw DEFLATE (RFC 1951), the format inside zip and gzip.
 * deflate() and inflate() both work on one block of the file at a time.
 */
(function (root) {
  'use strict';
  var SQ = root.SQ = root.SQ || {};

  var CODE_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
  var LEN_BASE = new Uint16Array(29), LEN_EXTRA = new Uint8Array(29);
  var DIST_BASE = new Uint16Array(30), DIST_EXTRA = new Uint8Array(30);
  var LEN_SYMBOL = new Uint8Array(259), DIST_SYMBOL = new Uint8Array(512);

  (function () {
    var i, j, base;
    for (i = 0, base = 3; i < 28; i++) {
      LEN_EXTRA[i] = i < 8 ? 0 : (i >> 2) - 1;
      LEN_BASE[i] = base;
      for (j = 0; j < 1 << LEN_EXTRA[i]; j++) LEN_SYMBOL[base++] = i;
    }
    LEN_BASE[28] = 258; // the longest match has a symbol of its own
    LEN_SYMBOL[258] = 28;
    for (i = 0, base = 1; i < 30; i++) {
      DIST_EXTRA[i] = i < 4 ? 0 : (i >> 1) - 1;
      DIST_BASE[i] = base;
      for (j = 0; j < 1 << DIST_EXTRA[i]; j++, base++) {
        // Direct lookup for distances up to 256, then in steps of 128.
        if (base <= 256) DIST_SYMBOL[base - 1] = i;
        else DIST_SYMBOL[256 + (base - 1 >> 7)] = i;
      }
    }
  })();

  function distSymbol(distance) {
    return distance <= 256 ? DIST_SYMBOL[distance - 1] : DIST_SYMBOL[256 + (distance - 1 >> 7)];
  }

  // ---- Huffman codes ----

  // Code lengths for the given symbol counts, none longer than `limit`.
  function codeLengths(counts, limit) {
    var lengths = new Uint8Array(counts.length), leaves = [], i;
    for (i = 0; i < counts.length; i++) if (counts[i]) leaves.push(i);
    if (leaves.length < 2) {
      // A code needs two symbols to be complete, so pad with an unused one.
      lengths[leaves.length ? leaves[0] : 0] = 1;
      lengths[leaves.length && leaves[0] === 0 ? 1 : 0] = 1;
      return lengths;
    }
    leaves.sort(function (a, b) { return counts[a] - counts[b] || a - b; });

    // Leaves arrive sorted and merged nodes are created in order, so two queues do.
    var n = leaves.length, weight = [], parent = [], leaf = 0, node = n, next;
    for (i = 0; i < n; i++) weight.push(counts[leaves[i]]);
    function smallest() {
      return leaf < n && (node >= next || weight[leaf] <= weight[node]) ? leaf++ : node++;
    }
    for (next = n; next < 2 * n - 1; next++) {
      var a = smallest(), b = smallest();
      weight.push(weight[a] + weight[b]);
      parent[a] = parent[b] = next;
    }
    var depth = [], perLength = [];
    for (i = 0; i <= limit; i++) perLength.push(0);
    depth[2 * n - 2] = 0;
    for (i = 2 * n - 3; i >= 0; i--) {
      depth[i] = depth[parent[i]] + 1;
      if (i < n) perLength[Math.min(depth[i], limit)]++;
    }

    // Cutting codes down to the limit can oversubscribe the tree. Repair it.
    var used = 0;
    for (i = 1; i <= limit; i++) used += perLength[i] << limit - i;
    for (; used > 1 << limit; used--) {
      perLength[limit]--;
      for (i = limit - 1; !perLength[i]; i--);
      perLength[i]--;
      perLength[i + 1] += 2;
    }
    for (i = 0, next = limit; i < n; i++) { // rarest symbols take the longest codes
      while (!perLength[next]) next--;
      perLength[next]--;
      lengths[leaves[i]] = next;
    }
    return lengths;
  }

  // Canonical codes, bit-reversed because DEFLATE sends them from the top bit down.
  function codesFor(lengths) {
    var codes = new Uint16Array(lengths.length), count = new Uint16Array(16), next = new Uint16Array(16), i, j;
    for (i = 0; i < lengths.length; i++) count[lengths[i]]++;
    count[0] = 0;
    for (i = 1; i < 16; i++) next[i] = next[i - 1] + count[i - 1] << 1;
    for (i = 0; i < lengths.length; i++) {
      var code = next[lengths[i]]++, reversed = 0;
      for (j = 0; j < lengths[i]; j++) reversed = reversed << 1 | code >> j & 1;
      codes[i] = reversed;
    }
    return codes;
  }

  // ---- Compression ----

  var HASH = 1 << 15, WINDOW = 32768, MAX_CHAIN = 64, GOOD_LENGTH = 64, TOKENS = 1 << 15;
  var head = null, prev = null, tokens = null;

  // Returns null when compressing would not make the data smaller.
  function deflate(input) {
    var n = input.length;
    if (n < 16) return null;
    if (!head) {
      head = new Int32Array(HASH);
      prev = new Int32Array(WINDOW);
      tokens = new Int32Array(TOKENS);
    }
    var i;
    for (i = 0; i < HASH; i++) head[i] = -1;

    var out = new Uint8Array(n), size = 0, hold = 0, held = 0, full = false;
    function put(value, bits) {
      hold |= value << held;
      held += bits;
      while (held >= 8) {
        if (size >= n) { full = true; held = 0; return; }
        out[size++] = hold;
        hold >>>= 8;
        held -= 8;
      }
    }

    var litCounts = new Uint32Array(286), distCounts = new Uint32Array(30), tokenCount = 0;
    function flush(last) {
      litCounts[256] = 1;
      var lit = codeLengths(litCounts, 15), dist = codeLengths(distCounts, 15);
      var litEnd = 286, distEnd = 30, t;
      while (!lit[litEnd - 1]) litEnd--;
      while (!dist[distEnd - 1]) distEnd--;

      // The code lengths are themselves run-length coded and Huffman coded.
      var all = [], runs = [], runCounts = new Uint32Array(19);
      for (t = 0; t < litEnd; t++) all.push(lit[t]);
      for (t = 0; t < distEnd; t++) all.push(dist[t]);
      for (t = 0; t < all.length;) {
        var value = all[t], run = 1;
        while (t + run < all.length && all[t + run] === value) run++;
        t += run;
        if (value) { runs.push([value, 0, 0]); runCounts[value]++; run--; }
        while (run >= 3) {
          var take = Math.min(run, value ? 6 : 138);
          var symbol = value ? 16 : take < 11 ? 17 : 18;
          runs.push([symbol, take - (symbol === 18 ? 11 : 3), symbol === 16 ? 2 : symbol === 17 ? 3 : 7]);
          runCounts[symbol]++;
          run -= take;
        }
        for (; run > 0; run--) { runs.push([value, 0, 0]); runCounts[value]++; }
      }
      var runLengths = codeLengths(runCounts, 7), runCodes = codesFor(runLengths), orderEnd = 19;
      while (!runLengths[CODE_ORDER[orderEnd - 1]]) orderEnd--;

      put(last ? 5 : 4, 3); // dynamic Huffman block
      put(litEnd - 257, 5);
      put(distEnd - 1, 5);
      put(orderEnd - 4, 4);
      for (t = 0; t < orderEnd; t++) put(runLengths[CODE_ORDER[t]], 3);
      for (t = 0; t < runs.length; t++) {
        put(runCodes[runs[t][0]], runLengths[runs[t][0]]);
        if (runs[t][2]) put(runs[t][1], runs[t][2]);
      }

      var litCodes = codesFor(lit), distCodes = codesFor(dist);
      for (t = 0; t < tokenCount && !full; t++) {
        var token = tokens[t];
        if (token < 256) {
          put(litCodes[token], lit[token]);
        } else {
          var length = token >>> 16, distance = token & 0xffff;
          var ls = LEN_SYMBOL[length], ds = distSymbol(distance);
          put(litCodes[257 + ls], lit[257 + ls]);
          if (LEN_EXTRA[ls]) put(length - LEN_BASE[ls], LEN_EXTRA[ls]);
          put(distCodes[ds], dist[ds]);
          if (DIST_EXTRA[ds]) put(distance - DIST_BASE[ds], DIST_EXTRA[ds]);
        }
      }
      put(litCodes[256], lit[256]);
      litCounts = new Uint32Array(286);
      distCounts = new Uint32Array(30);
      tokenCount = 0;
    }

    var matchAt = 0; // set by longestMatch
    function longestMatch(at, best) {
      var max = Math.min(258, n - at), oldest = at - WINDOW, chain = MAX_CHAIN;
      if (max <= best) return best;
      var candidate = head[(input[at] << 10 ^ input[at + 1] << 5 ^ input[at + 2]) & HASH - 1];
      while (candidate > oldest && candidate >= 0 && chain--) {
        if (input[candidate + best] === input[at + best] && input[candidate] === input[at]) {
          var length = 0;
          while (length < max && input[candidate + length] === input[at + length]) length++;
          if (length > best) {
            best = length;
            matchAt = candidate;
            if (best >= GOOD_LENGTH || best === max) break;
          }
        }
        candidate = prev[candidate & WINDOW - 1];
      }
      return best;
    }
    function remember(at) {
      if (at + 2 >= n) return;
      var h = (input[at] << 10 ^ input[at + 1] << 5 ^ input[at + 2]) & HASH - 1;
      prev[at & WINDOW - 1] = head[h];
      head[h] = at;
    }

    for (i = 0; i < n && !full;) {
      var length = i + 2 < n ? longestMatch(i, 2) : 2, from = matchAt;
      remember(i);
      // A longer match may start one byte later. If so, send this byte on its own.
      if (length > 2 && length < GOOD_LENGTH && i + 3 < n && longestMatch(i + 1, length) > length) length = 2;
      if (length > 2) {
        tokens[tokenCount++] = length << 16 | i - from;
        litCounts[257 + LEN_SYMBOL[length]]++;
        distCounts[distSymbol(i - from)]++;
        for (var end = i + length; ++i < end;) remember(i);
      } else {
        tokens[tokenCount++] = input[i];
        litCounts[input[i++]]++;
      }
      if (tokenCount === TOKENS) flush(i === n);
    }
    if (tokenCount || i < n) flush(true);
    if (held) put(0, 8 - held);
    return full || size >= n ? null : out.subarray(0, size);
  }

  // ---- Decompression ----

  // A table indexed by the next `bits` bits, giving symbol << 4 | code length.
  function decodeTable(lengths) {
    var bits = 1, i, used = 0;
    for (i = 0; i < lengths.length; i++) {
      if (lengths[i] > bits) bits = lengths[i];
      if (lengths[i]) used += 32768 >> lengths[i];
    }
    if (used > 32768) throw new Error('bad compressed data');
    var table = new Uint16Array(1 << bits), codes = codesFor(lengths);
    for (i = 0; i < lengths.length; i++) {
      if (!lengths[i]) continue;
      for (var at = codes[i]; at < table.length; at += 1 << lengths[i]) table[at] = i << 4 | lengths[i];
    }
    return { table: table, bits: bits };
  }

  var fixedLit = null, fixedDist = null;

  // `length` is the exact size of the original data. Throws if the input is damaged.
  function inflate(input, length) {
    var out = new Uint8Array(length), o = 0, p = 0, hold = 0, held = 0;
    function fail() { throw new Error('bad compressed data'); }
    function need(bits) {
      while (held < bits) {
        if (p >= input.length + 4) fail(); // a few bytes of overrun are normal at the end
        hold |= (p < input.length ? input[p] : 0) << held;
        p++;
        held += 8;
      }
    }
    function take(bits) {
      need(bits);
      var v = hold & (1 << bits) - 1;
      hold >>>= bits;
      held -= bits;
      return v;
    }
    function symbol(code) {
      need(code.bits);
      var entry = code.table[hold & code.table.length - 1], bits = entry & 15;
      if (!bits) fail();
      hold >>>= bits;
      held -= bits;
      return entry >> 4;
    }

    for (var last = 0; !last;) {
      last = take(1);
      var type = take(2), lit, dist, i;
      if (type === 0) {
        take(held & 7);
        var size = take(16);
        if ((size ^ take(16)) !== 0xffff) fail();
        p -= held >> 3; // give back whole bytes read ahead
        hold = held = 0;
        if (p + size > input.length || o + size > length) fail();
        out.set(input.subarray(p, p + size), o);
        p += size;
        o += size;
        continue;
      }
      if (type === 1) {
        if (!fixedLit) {
          var fixed = [];
          for (i = 0; i < 288; i++) fixed.push(i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8);
          fixedLit = decodeTable(fixed);
          for (i = 0; i < 30; i++) fixed[i] = 5;
          fixedDist = decodeTable(fixed.slice(0, 30));
        }
        lit = fixedLit;
        dist = fixedDist;
      } else if (type === 2) {
        var litEnd = take(5) + 257, distEnd = take(5) + 1, orderEnd = take(4) + 4;
        var runLengths = new Uint8Array(19), all = new Uint8Array(litEnd + distEnd);
        for (i = 0; i < orderEnd; i++) runLengths[CODE_ORDER[i]] = take(3);
        var runCode = decodeTable(runLengths);
        for (i = 0; i < all.length;) {
          var s = symbol(runCode);
          if (s < 16) { all[i++] = s; continue; }
          if (s === 16 && !i) fail();
          var value = s === 16 ? all[i - 1] : 0;
          var repeat = s === 16 ? 3 + take(2) : s === 17 ? 3 + take(3) : 11 + take(7);
          if (i + repeat > all.length) fail();
          while (repeat--) all[i++] = value;
        }
        lit = decodeTable(all.subarray(0, litEnd));
        dist = decodeTable(all.subarray(litEnd));
      } else {
        fail();
      }

      for (;;) {
        var v = symbol(lit);
        if (v < 256) {
          if (o >= length) fail();
          out[o++] = v;
          continue;
        }
        if (v === 256) break;
        if (v > 285) fail();
        var run = LEN_BASE[v - 257] + take(LEN_EXTRA[v - 257]);
        var d = symbol(dist);
        if (d > 29) fail();
        var back = DIST_BASE[d] + take(DIST_EXTRA[d]);
        if (back > o || o + run > length) fail();
        for (; run > 0; run--, o++) out[o] = out[o - back];
      }
    }
    if (o !== length) fail();
    return out;
  }

  SQ.deflate = deflate;
  SQ.inflate = inflate;
})(typeof self !== 'undefined' ? self : globalThis);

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

/*
 * From a stream of bytes to numbered codes, and back.
 *
 * The stream is cut into equal chunks, one per code. Chunks are collected into groups
 * of up to 128, and every group gets some spare codes. A group can be rebuilt from as
 * many of its codes as it has chunks, no matter which, so a few unreadable codes cost
 * nothing.
 *
 * Codes are numbered 1, 2, 3 ... in the order they are shown. Neighbours belong to
 * different groups (16 take turns), so when the camera loses focus for a second the
 * loss is spread thinly enough for the spares to cover it.
 *
 * Each code is a line of plain text:
 *
 *   SQ2:<number>/<total>:<spare>:<place><places><screen>:<transfer id>:<Base41 data>
 *
 *   spare          spare codes per group
 *   place, places  "24" means second of four codes on that screen (base 36 digits)
 *   screen         one digit that changes from screen to screen, so that a picture taken
 *                  halfway through a change is not mistaken for a complete screen
 *   data           the chunk, then the CRC-32 of everything before it
 */
(function (root) {
  'use strict';
  var SQ = root.SQ = root.SQ || {};
  var gf = SQ.gf;

  var GROUP = 128, TURNS = 16, PREFIX = 'SQ2:';

  // ---- Numbering ----

  // Everything about the numbering follows from the total and the spares per group.
  function Layout(total, spare) {
    this.total = total;
    this.spare = spare;
    this.groups = Math.ceil(total / (GROUP + spare));
    this.chunks = total - this.groups * spare;
    this.small = Math.floor(this.chunks / this.groups);
    this.large = this.chunks - this.small * this.groups; // this many groups hold one more
  }

  Layout.forChunks = function (chunks, spare) {
    return new Layout(chunks + Math.ceil(chunks / GROUP) * spare, spare);
  };

  // Spare codes per group, given as a percentage of the group.
  Layout.spareFor = function (chunks, percent) {
    return Math.round(Math.ceil(chunks / Math.ceil(chunks / GROUP)) * percent / 100);
  };

  Layout.prototype.valid = function () {
    return this.total >= 1 && this.spare <= GROUP && this.chunks >= 1 &&
           Math.ceil(this.chunks / GROUP) === this.groups;
  };

  // How many chunks group g holds, and the index of its first one.
  Layout.prototype.size = function (g) {
    return this.small + (g < this.large ? 1 : 0);
  };
  Layout.prototype.firstChunk = function (g) {
    return g * this.small + Math.min(g, this.large);
  };

  // The number of the first code of the run that group g takes turns in.
  Layout.prototype.runStart = function (g) {
    var first = g - g % TURNS;
    return this.firstChunk(first) + first * this.spare + 1;
  };
  Layout.prototype.runGroups = function (g) {
    var first = g - g % TURNS;
    return Math.min(TURNS, this.groups - first);
  };

  // Part 0 .. size-1 of a group is data, the parts after that are spares.
  Layout.prototype.number = function (g, part) {
    return this.runStart(g) + part * this.runGroups(g) + g % TURNS;
  };

  Layout.prototype.locate = function (number) {
    var run = Math.floor((number - 1) / (TURNS * (this.small + 1 + this.spare)));
    while ((run + 1) * TURNS < this.groups && this.runStart((run + 1) * TURNS) <= number) run++;
    var offset = number - this.runStart(run * TURNS), width = this.runGroups(run * TURNS);
    return { group: run * TURNS + offset % width, part: Math.floor(offset / width) };
  };

  // ---- Spare codes (a Cauchy Reed-Solomon erasure code) ----

  function weight(spare, part) {
    return gf.inverse(255 - spare ^ part);
  }

  // `data` is a whole group: its chunks one after the other.
  function spareChunk(data, chunkSize, spare) {
    var out = new Uint8Array(chunkSize);
    for (var part = 0; part * chunkSize < data.length; part++) {
      gf.addProduct(out, data.subarray(part * chunkSize, (part + 1) * chunkSize), weight(spare, part));
    }
    return out;
  }

  // Rebuilds a group from any `size` of its parts. parts[i] is undefined if missing.
  // Returns null if there are too few.
  function rebuild(parts, size, chunkSize) {
    var out = new Uint8Array(size * chunkSize), lost = [], rows = [], i, j, k;
    for (i = 0; i < size; i++) {
      if (parts[i]) out.set(parts[i], i * chunkSize);
      else lost.push(i);
    }
    for (i = size; rows.length < lost.length; i++) {
      if (i >= parts.length) return null;
      if (!parts[i]) continue;
      // Take the known chunks out of this spare. What is left depends on lost ones only.
      var sum = new Uint8Array(parts[i]), factors = [];
      for (j = 0; j < size; j++) {
        if (parts[j]) gf.addProduct(sum, parts[j], weight(i - size, j));
      }
      for (j = 0; j < lost.length; j++) factors.push(weight(i - size, lost[j]));
      rows.push({ sum: sum, factors: new Uint8Array(factors) });
    }
    // Gauss-Jordan elimination. Every square piece of a Cauchy matrix is invertible
    // and stays so while eliminating, so the pivots are never zero.
    for (i = 0; i < lost.length; i++) {
      var pivot = rows[i], scale = gf.inverse(pivot.factors[i]) << 8;
      for (k = 0; k < chunkSize; k++) pivot.sum[k] = gf.product[scale | pivot.sum[k]];
      for (k = 0; k < lost.length; k++) pivot.factors[k] = gf.product[scale | pivot.factors[k]];
      for (j = 0; j < lost.length; j++) {
        if (j === i) continue;
        var factor = rows[j].factors[i];
        gf.addProduct(rows[j].sum, pivot.sum, factor);
        gf.addProduct(rows[j].factors, pivot.factors, factor);
      }
    }
    for (i = 0; i < lost.length; i++) out.set(rows[i].sum, lost[i] * chunkSize);
    return out;
  }

  // ---- The text of one code ----

  function ascii(text) {
    var out = new Uint8Array(text.length);
    for (var i = 0; i < text.length; i++) out[i] = text.charCodeAt(i);
    return out;
  }

  // f: { number, total, spare, place, places, screen, id, data }
  function frameText(f) {
    var head = PREFIX + f.number + '/' + f.total + ':' + f.spare + ':' +
               (f.place.toString(36) + f.places.toString(36) + (f.screen % 36).toString(36)).toUpperCase() + ':' + f.id + ':';
    var body = new Uint8Array(f.data.length + 4);
    body.set(f.data);
    SQ.putU32(body, f.data.length, SQ.crc32(f.data, SQ.crc32(ascii(head))));
    return head + SQ.base41Encode(body);
  }

  var FRAME = /^(SQ2:([1-9]\d{0,7})\/([1-9]\d{0,7}):(\d{1,3}):([1-9A-Z])([1-9A-Z])([0-9A-Z]):([0-9A-HJKMNP-TV-Z]{16}):)([0-9A-Z$*\-.\/]{8,})$/;

  // Returns null for anything that is not an intact code of ours.
  function parseFrame(text) {
    var m = FRAME.exec(text);
    if (!m) return null;
    var body = SQ.base41Decode(m[9]);
    if (!body || body.length < 5) return null;
    var data = body.subarray(0, body.length - 4);
    if (SQ.crc32(data, SQ.crc32(ascii(m[1]))) !== SQ.getU32(body, body.length - 4)) return null;
    var f = {
      number: +m[2], total: +m[3], spare: +m[4],
      place: parseInt(m[5], 36), places: parseInt(m[6], 36), screen: parseInt(m[7], 36), id: m[8], data: data
    };
    return f.number <= f.total && f.place <= f.places && new Layout(f.total, f.spare).valid() ? f : null;
  }

  // Finds codes in text from another scanner app, whatever it put between them.
  function parseFrames(text) {
    // Looks for more than the prefix, because a transfer id may end in "SQ2" as well.
    var out = [], pieces = text.split(/SQ2:(?=[\d\s]+\/[\d\s]+:)/);
    for (var i = 1; i < pieces.length; i++) {
      // A code ends at the first character that cannot be part of one.
      var words = pieces[i].slice(0, 9999).replace(/[^0-9A-Z$*\-.\/:\s][\s\S]*$/, '').split(/\s+/);
      // Mostly it is the first word. But some apps wrap long lines, and some add the time.
      for (var n = 0, code = PREFIX, f = null; !f && n < words.length; n++) f = parseFrame(code += words[n]);
      if (f) out.push(f);
    }
    return out;
  }

  // Everything in a code except the data, for numbers of `digits` digits.
  function headLength(digits, spareDigits) {
    return 28 + 2 * digits + spareDigits;
  }

  // Characters needed for codes that carry `chunkSize` bytes each.
  function charsNeeded(layout, chunkSize) {
    var bytes = chunkSize + 4;
    return headLength(String(layout.total).length, String(layout.spare).length) + (bytes >> 1) * 3 + (bytes & 1) * 2;
  }

  /*
   * Splits `length` bytes over codes of at most `chars` characters. Chunks are evened
   * out, so the last code is not a nearly empty one. Null if `chars` is hopelessly low.
   */
  function plan(length, chars, sparePercent) {
    for (var digits = 1; digits < 9; digits++) {
      var room = chars - headLength(digits, 3);
      var size = Math.floor(room / 3) * 2 + (room % 3 === 2 ? 1 : 0) - 4;
      if (size < 1) break;
      var chunks = Math.ceil(length / size);
      var layout = Layout.forChunks(chunks, Layout.spareFor(chunks, sparePercent));
      if (String(layout.total).length <= digits) {
        return { layout: layout, chunkSize: Math.ceil(length / chunks) };
      }
    }
    return null;
  }

  // ---- Lists of numbers, as typed by people ----

  // "3, 7-9" -> [[3, 3], [7, 9]]. Null if it cannot be read or is out of range.
  function parseRanges(text, total) {
    var out = [], items = text.replace(/\s*[-\u2013\u2014]\s*/g, '-').split(/[\s,;]+/);
    for (var i = 0; i < items.length; i++) {
      if (!items[i]) continue;
      var m = /^#?(\d+)(?:-#?(\d+))?$/.exec(items[i]);
      if (!m) return null;
      var from = +m[1], to = m[2] ? +m[2] : from;
      if (from < 1 || to < from || to > total) return null;
      out.push([from, to]);
    }
    out.sort(function (a, b) { return a[0] - b[0]; });
    for (i = 1; i < out.length;) {
      if (out[i][0] <= out[i - 1][1] + 1) {
        out[i - 1][1] = Math.max(out[i - 1][1], out[i][1]);
        out.splice(i, 1);
      } else {
        i++;
      }
    }
    return out.length ? out : null;
  }

  function formatRanges(ranges) {
    var out = [];
    for (var i = 0; i < ranges.length; i++) {
      out.push(ranges[i][0] === ranges[i][1] ? '' + ranges[i][0] : ranges[i][0] + '-' + ranges[i][1]);
    }
    return out.join(', ');
  }

  SQ.Layout = Layout;
  SQ.spareChunk = spareChunk;
  SQ.rebuild = rebuild;
  SQ.frameText = frameText;
  SQ.parseFrame = parseFrame;
  SQ.parseFrames = parseFrames;
  SQ.charsNeeded = charsNeeded;
  SQ.plan = plan;
  SQ.parseRanges = parseRanges;
  SQ.formatRanges = formatRanges;
})(typeof self !== 'undefined' ? self : globalThis);

/*
 * From a file to the stream of bytes that goes into the codes, and the keys for it.
 *
 * The stream is a 5-byte head followed by records:
 *
 *   head      0 = plain or 1 = encrypted, then the PBKDF2 iteration count (4 bytes)
 *   record 0  JSON with the file's name, size, SHA-256 and block size
 *   record n  the nth block of the file, compressed if that makes it smaller
 *
 *   plain record      length and flag (4), CRC-32 (4), body
 *   encrypted record  length and flag (4), nonce (12), tag (16), AES-256-GCM body
 *
 * Because each block is packed on its own, any part of the stream can be produced on
 * demand. A file of many gigabytes is never held in memory.
 *
 * The transfer id is 10 bytes. Encrypted: the 8-byte PBKDF2 salt, then a 2-byte check.
 * Plain: the first 10 bytes of the digest that check is taken from. The same file gives
 * the same codes again (for the same salt), so an interrupted transfer can be resumed.
 */
(function (root) {
  'use strict';
  var SQ = root.SQ = root.SQ || {};

  var BLOCK = 262144, HEAD = 5, PACKED = 0x80000000;

  // PBKDF2 rounds for new transfers. The count travels with the file, so it can be raised.
  SQ.passwordRounds = 600000;

  // Like setTimeout(work, 0), except that browsers do not slow it down in background tabs.
  function soon(work) {
    if (typeof MessageChannel === 'undefined') {
      setTimeout(work, 0);
      return;
    }
    var channel = new MessageChannel();
    channel.port1.onmessage = function () {
      channel.port1.close();
      work();
    };
    channel.port2.postMessage(0);
  }

  // ---- Keys ----

  /*
   * Runs PBKDF2 and calls done(master key). The browser's own version gives the same result
   * as ours, and is hundreds of times faster where scripts are not compiled for safety.
   * Ours runs in short steps so the page stays alive.
   */
  function stretch(password, salt, iterations, progress, done) {
    function ourselves() {
      var work = new SQ.Pbkdf2(password, salt, iterations);
      (function next() {
        if (work.step(20000)) {
          done(work.key());
          return;
        }
        progress(1 - work.left / iterations);
        soon(next);
      })();
    }
    var subtle = root.crypto && root.crypto.subtle;
    progress(0);
    if (!subtle) {
      ourselves();
      return;
    }
    subtle.importKey('raw', password, { name: 'PBKDF2' }, false, ['deriveBits']).then(function (key) {
      return subtle.deriveBits({ name: 'PBKDF2', hash: 'SHA-256', salt: salt, iterations: iterations }, key, 256);
    }).then(function (bits) { done(new Uint8Array(bits)); }, ourselves);
  }

  /*
   * Turns a password into keys and calls done(keys).
   * keys.box encrypts; keys.nonce derives each nonce from the data it protects. A
   * nonce can then only repeat for identical data, even when a salt is used again.
   */
  function deriveKeys(password, salt, iterations, progress, done) {
    if (password.normalize) password = password.normalize('NFC');
    stretch(SQ.utf8Encode(password), salt, iterations, progress, function (master) {
      done({
        box: new SQ.Aes256Gcm(SQ.hmac(master, [SQ.utf8Encode('SQ2 encrypt')])),
        nonce: SQ.hmac(master, [SQ.utf8Encode('SQ2 nonce')])
      });
    });
  }

  // ---- Records ----

  // The record's position and length are authenticated, so records cannot be swapped.
  function recordLabel(index, lengthAndFlag) {
    var label = new Uint8Array(8);
    SQ.putU32(label, 0, index);
    SQ.putU32(label, 4, lengthAndFlag);
    return label;
  }

  function sealRecord(keys, index, body, packed) {
    var label = recordLabel(index, body.length + (packed ? PACKED : 0)), check;
    if (!keys) {
      check = new Uint8Array(4);
      SQ.putU32(check, 0, SQ.crc32(body, SQ.crc32(label)));
      return SQ.concat([label.subarray(4), check, body]);
    }
    var nonce = SQ.hmac(keys.nonce, [label, body]).subarray(0, 12);
    var sealed = keys.box.encrypt(nonce, body, label);
    return SQ.concat([label.subarray(4), nonce, sealed.tag, sealed.data]);
  }

  function recordOverhead(encrypted) {
    return encrypted ? 32 : 8;
  }

  // Returns { body, packed }, or null if the key is wrong or the record is damaged.
  function openRecord(keys, index, record) {
    var lengthAndFlag = SQ.getU32(record, 0), label = recordLabel(index, lengthAndFlag), body;
    if (keys) {
      body = keys.box.decrypt(record.subarray(4, 16), record.subarray(32), record.subarray(16, 32), label);
    } else {
      body = record.subarray(8);
      if (SQ.crc32(body, SQ.crc32(label)) !== SQ.getU32(record, 4)) body = null;
    }
    return body && { body: body, packed: lengthAndFlag >= PACKED };
  }

  function streamHead(iterations) {
    var head = new Uint8Array(HEAD);
    head[0] = iterations ? 1 : 0;
    SQ.putU32(head, 1, iterations);
    return head;
  }

  // ---- The file as a stream ----

  function readBlob(blob, start, end, done) {
    var reader = new FileReader();
    reader.onload = function () { done(null, new Uint8Array(reader.result)); };
    reader.onerror = function () { done(new Error('The file can no longer be read. Was it moved or changed?')); };
    reader.readAsArrayBuffer(blob.slice(start, end));
  }

  /*
   * Reads the whole file once to learn its checksum and how well each block packs.
   *
   *   options   { name, password, salt }: password '' means no encryption, salt is only
   *             given to repeat an earlier transfer
   *   progress  called with (0..1, 'key' or 'file')
   *   done      called with (error) or (null, stream)
   *
   * Returns a function that cancels the work.
   */
  function openStream(blob, options, progress, done) {
    var cancelled = false, salt = null, rounds = SQ.passwordRounds;

    function start(keys) {
      var hash = new SQ.Sha256(), count = Math.ceil(blob.size / BLOCK);
      var ends = [], total = 0; // where each block's record ends, counted from record 1
      (function next(i) {
        if (cancelled) return;
        if (i === count) {
          finish(keys, hash, ends, total);
          return;
        }
        progress(i / count, 'file');
        readBlob(blob, i * BLOCK, Math.min(blob.size, (i + 1) * BLOCK), function (error, raw) {
          if (cancelled) return;
          if (error) { done(error); return; }
          hash.update(raw);
          var packed = SQ.deflate(raw);
          total += recordOverhead(!!keys) + (packed || raw).length;
          ends.push(total);
          next(i + 1);
        });
      })(0);
    }

    function finish(keys, hash, ends, total) {
      var head = streamHead(keys ? rounds : 0);
      var about = SQ.utf8Encode(JSON.stringify({
        name: options.name, size: blob.size, sha256: SQ.toHex(hash.digest()), block: BLOCK
      }));
      var first = SQ.concat([head, sealRecord(keys, 0, about, false)]);
      var length = first.length + total, lengthBytes = new Uint8Array(8);
      SQ.putU32(lengthBytes, 0, Math.floor(length / 0x100000000));
      SQ.putU32(lengthBytes, 4, length % 0x100000000);
      var digest = SQ.sha256(SQ.concat([first, lengthBytes]));
      var id = keys ? SQ.concat([salt, digest.subarray(0, 2)]) : digest.subarray(0, 10);
      done(null, new Stream(blob, keys, first, ends, length, SQ.base32Encode(id)));
    }

    if (options.password) {
      salt = options.salt;
      if (!salt) {
        salt = new Uint8Array(8);
        (root.crypto || root.msCrypto).getRandomValues(salt);
      }
      deriveKeys(options.password, salt, rounds, function (part) {
        if (!cancelled) progress(part, 'key');
      }, function (keys) {
        if (!cancelled) start(keys);
      });
    } else {
      start(null);
    }
    return function () { cancelled = true; };
  }

  function Stream(blob, keys, first, ends, length, id) {
    this.blob = blob;
    this.keys = keys;
    this.first = first;
    this.ends = ends;
    this.length = length;
    this.id = id;
    this.cached = -1;
    this.cache = null;
  }

  // Calls done(error, bytes). Anything past the end of the stream reads as zeros.
  Stream.prototype.read = function (start, length, done) {
    var out = new Uint8Array(length), self = this, base = this.first.length;
    if (start < base) out.set(this.first.subarray(start, start + length));

    // Find the first record that reaches past `start`.
    var low = 0, high = this.ends.length;
    while (low < high) {
      var middle = low + high >> 1;
      if (base + this.ends[middle] <= start) low = middle + 1;
      else high = middle;
    }
    (function next(i) {
      var from = i ? base + self.ends[i - 1] : base;
      if (i >= self.ends.length || from >= start + length) {
        done(null, out);
        return;
      }
      self.record(i, function (error, record) {
        if (error) { done(error); return; }
        var skip = Math.max(0, start - from), at = from + skip - start;
        out.set(record.subarray(skip, skip + length - at), at);
        next(i + 1);
      });
    })(low);
  };

  // Makes the record of block i, the same way every time. Keeps the last one.
  Stream.prototype.record = function (i, done) {
    var self = this, length = this.ends[i] - (i ? this.ends[i - 1] : 0);
    if (this.cached === i) {
      done(null, this.cache);
      return;
    }
    readBlob(this.blob, i * BLOCK, Math.min(this.blob.size, (i + 1) * BLOCK), function (error, raw) {
      if (error) { done(error); return; }
      var stored = length === recordOverhead(!!self.keys) + raw.length;
      var record = sealRecord(self.keys, i + 1, stored ? raw : SQ.deflate(raw) || raw, !stored);
      if (record.length !== length) {
        done(new Error('The file changed while it was being sent. Please start again.'));
        return;
      }
      self.cached = i;
      self.cache = record;
      done(null, record);
    });
  };

  SQ.soon = soon;
  SQ.deriveKeys = deriveKeys;
  SQ.sealRecord = sealRecord;
  SQ.openRecord = openRecord;
  SQ.recordOverhead = recordOverhead;
  SQ.openStream = openStream;
})(typeof self !== 'undefined' ? self : globalThis);

/*
 * One file on its way out. This is the whole maker except for drawing on the screen,
 * and the part to call when building it into another application:
 *
 *   SQ.openTransfer(file, options, progress, function (error, transfer) {
 *     transfer.load([1, 2], function (error) {
 *       var text = transfer.text(1, 1, 2, 0);       // code 1, first of 2 on screen 0
 *       var qr = SQ.qrEncode(text, version, 'L');   // { size, modules }
 *     });
 *   });
 */
(function (root) {
  'use strict';
  var SQ = root.SQ = root.SQ || {};

  var KEEP = 64; // groups held in memory, at most 23 MB
  var MOST = 99999999; // codes in one transfer

  /*
   *   file      a File or Blob
   *   options   name      file name to send along
   *             password  '' to send without encryption
   *             chars     characters per code, from SQ.qrCapacity
   *             spare     spare codes, in percent
   *             resume    resume code of an earlier transfer, to get the same codes again
   *                       (chars and spare are then ignored)
   *   progress  called with (0..1, 'key' or 'file') while the file is read through
   *   done      called with (error) or (null, transfer)
   *
   * Returns a function that cancels the work.
   */
  function openTransfer(file, options, progress, done) {
    var earlier = null;
    if (options.resume) {
      earlier = parseResumeCode(options.resume);
      if (!earlier) {
        done(new Error('That resume code is incomplete or mistyped.'));
        return function () {};
      }
    }
    return SQ.openStream(file, {
      name: options.name,
      password: options.password,
      salt: earlier && SQ.base32Decode(earlier.id).subarray(0, 8)
    }, progress, function (error, stream) {
      if (error) { done(error); return; }
      if (earlier && stream.id !== earlier.id) {
        done(new Error('This does not match the earlier transfer. Choose the same file and enter the same password.'));
        return;
      }
      var plan = earlier ? {
        chunkSize: earlier.chunkSize,
        layout: SQ.Layout.forChunks(Math.ceil(stream.length / earlier.chunkSize), earlier.spare)
      } : SQ.plan(stream.length, options.chars, options.spare);
      if (plan && plan.layout.total <= MOST) done(null, new Transfer(stream, plan));
      else done(new Error('The file is too large for codes of this size.'));
    });
  }

  function Transfer(stream, plan) {
    this.id = stream.id;
    this.length = stream.length;
    this.layout = plan.layout;
    this.total = plan.layout.total;
    this.chunkSize = plan.chunkSize;
    this.chars = SQ.charsNeeded(plan.layout, plan.chunkSize); // what the QR code must hold
    this.resumeCode = resumeCode(stream.id, plan.chunkSize, plan.layout.spare);
    this.stream = stream;
    this.groups = {};
    this.recent = [];  // group numbers, the longest unused first
    this.waiting = []; // { group, done } still to be read, one at a time
    this.reading = false;
  }

  // Gets the data behind some code numbers ready for text(). Calls done(error), at
  // once if everything is there already.
  Transfer.prototype.load = function (numbers, done) {
    var self = this, need = [], i;
    for (i = 0; i < numbers.length; i++) {
      var g = this.layout.locate(numbers[i]).group;
      if (need.indexOf(g) < 0) need.push(g);
    }
    (function next(i) {
      if (i === need.length) { done(null); return; }
      self.loadGroup(need[i], function (error) {
        if (error) done(error);
        else next(i + 1);
      });
    })(0);
  };

  Transfer.prototype.loadGroup = function (g, done) {
    var at = this.recent.indexOf(g);
    if (at >= 0) {
      this.recent.push(this.recent.splice(at, 1)[0]);
      done(null);
      return;
    }
    this.waiting.push({ group: g, done: done });
    this.readNext();
  };

  Transfer.prototype.readNext = function () {
    if (this.reading || !this.waiting.length) return;
    var self = this, job = this.waiting.shift(), g = job.group, layout = this.layout;
    this.reading = true;
    function finish(error) {
      self.reading = false;
      job.done(error); // may well ask for the next group
      self.readNext();
    }
    if (this.groups[g]) { finish(null); return; } // asked for twice
    this.stream.read(layout.firstChunk(g) * this.chunkSize, layout.size(g) * this.chunkSize, function (error, data) {
      if (!error) {
        self.groups[g] = data;
        self.recent.push(g);
        if (self.recent.length > KEEP) delete self.groups[self.recent.shift()];
      }
      finish(error);
    });
  };

  // The same file cut into codes of another size. Nothing has to be read again, but the
  // numbering changes, so the reader treats it as a new transfer. Null if too small.
  Transfer.prototype.replan = function (chars, spare) {
    var plan = SQ.plan(this.length, chars, spare);
    return plan && plan.layout.total <= MOST ? new Transfer(this.stream, plan) : null;
  };

  // The text for one code, shown as number `place` of `places` on its screen. Screens
  // are numbered in the order they are shown.
  // Null if load() has not been called for it, or too long ago.
  Transfer.prototype.text = function (number, place, places, screen) {
    var at = this.layout.locate(number), data = this.groups[at.group], size = this.layout.size(at.group);
    if (!data) return null;
    return SQ.frameText({
      number: number, total: this.total, spare: this.layout.spare, place: place, places: places, screen: screen, id: this.id,
      data: at.part < size ? data.subarray(at.part * this.chunkSize, (at.part + 1) * this.chunkSize)
                           : SQ.spareChunk(data, this.chunkSize, at.part - size)
    });
  };

  /*
   * Which of the places on the screen a code should take: `i` says which of the codes on
   * that screen it is, and `screen` and `pass` which screen in which pass. All count from 0,
   * and so do the places, row by row.
   *
   * It is another place on every screen and in every pass. If part of the screen can never
   * be read, because of a reflection or because the camera does not see it all, that costs
   * each group of codes only a few, and the next pass shows them somewhere else: one row
   * and one column further on.
   */
  function placeOnScreen(i, screen, pass, columns, rows) {
    var further = columns > 1 ? columns + 1 : 1; // in a single column there is only the next row
    return (i + screen + pass * further) % (columns * rows);
  }

  // ---- Resume codes: transfer id, chunk size, spares ----

  function resumeCode(id, chunkSize, spare) {
    return id.replace(/(.{4})/g, '$1-') + chunkSize + '-' + spare;
  }

  function parseResumeCode(text) {
    var m = /^((?:[^-]*-){4,})(\d{1,4})-(\d{1,3})$/.exec(text.replace(/\s+/g, ''));
    var id = m && SQ.base32Decode(m[1]);
    if (!id || id.length !== 10 || +m[2] < 1 || +m[3] > 128) return null;
    return { id: SQ.base32Encode(id), chunkSize: +m[2], spare: +m[3] };
  }

  SQ.openTransfer = openTransfer;
  SQ.placeOnScreen = placeOnScreen;
  SQ.resumeCode = resumeCode;
})(typeof self !== 'undefined' ? self : globalThis);

/*
 * The reverse of container.js: turns the received stream back into the file, one block
 * at a time, and checks everything on the way. Runs in the reader only.
 */
(function (root) {
  'use strict';
  const SQ = root.SQ = root.SQ || {};

  const HEAD = 5, MOST_ITERATIONS = 1e7;

  // Part of the stream arrived damaged. `start` and `end` say where.
  class DamagedError extends Error {
    constructor(start, end) {
      super('Some of the received data is damaged.');
      this.start = start;
      this.end = end;
    }
  }
  class PasswordError extends Error {}

  /*
   *   read      async (start, length) => bytes of the stream
   *   id        the transfer id
   *   password  '' if none was given
   *   progress  called with 0..1 while the key is being worked out
   *
   * Resolves to { name, size, sha256, blocks }, where blocks() gives out the file piece
   * by piece and throws at the end if the checksum is wrong. Throws PasswordError if a
   * password is needed or wrong.
   */
  async function openSealed(read, id, password, progress = () => {}) {
    const head = await read(0, HEAD), encrypted = head[0] === 1;
    if (head[0] > 1) throw new Error('These codes were made by a newer version of the QR maker.');
    let keys = null;
    if (encrypted) {
      const iterations = SQ.getU32(head, 1);
      if (iterations < 1 || iterations > MOST_ITERATIONS) throw new DamagedError(0, HEAD);
      if (!password) throw new PasswordError('This file is encrypted. Enter the password.');
      const salt = SQ.base32Decode(id).subarray(0, 8);
      keys = await new Promise(done => SQ.deriveKeys(password, salt, iterations, progress, done));
    }

    let position = HEAD, index = 0;
    // Opens the record at `position`. Resolves to null if it is not what was sealed.
    async function next(mostBytes) {
      const start = position, overhead = SQ.recordOverhead(encrypted);
      const length = SQ.getU32(await read(start, 4), 0) & 0x7fffffff;
      if (length > mostBytes) throw new DamagedError(start, start + 4);
      position = start + overhead + length;
      return SQ.openRecord(keys, index++, await read(start, overhead + length));
    }

    const header = await next(1 << 20), first = position;
    if (!header) throw encrypted ? new PasswordError('Wrong password.') : new DamagedError(HEAD, first);
    const about = JSON.parse(SQ.utf8Decode(header.body));
    return {
      name: about.name, size: about.size, sha256: about.sha256,
      async *blocks() {
        const hash = new SQ.Sha256();
        position = first;
        index = 1;
        for (let done = 0; done < about.size;) {
          const length = Math.min(about.block, about.size - done), start = position;
          const record = await next(length);
          let data = null;
          try {
            data = record && (record.packed ? SQ.inflate(record.body, length) : record.body);
          } catch {}
          if (!data || data.length !== length) throw new DamagedError(start, position);
          hash.update(data);
          done += length;
          yield data;
        }
        if (SQ.toHex(hash.digest()) !== about.sha256) {
          throw new Error('The file does not match its checksum. It was probably changed while it was being sent.');
        }
      }
    };
  }

  SQ.openSealed = openSealed;
  SQ.DamagedError = DamagedError;
  SQ.PasswordError = PasswordError;
})(typeof self !== 'undefined' ? self : globalThis);

/*
 * One file on its way in: collects codes in any order, knows when a group can be rebuilt
 * from them, and what is still missing.
 *
 * The data itself is handed to a store (see store.js). Only the latest groups stay in
 * memory, so files of many gigabytes work, even if a first recording has gaps everywhere.
 */
(function (root) {
  'use strict';
  const SQ = root.SQ = root.SQ || {};

  const KEEP = 64; // unfinished groups held in memory, at most 24 MB
  const FLUSH = 2000; // codes to collect before they are stored, if nobody calls flush()

  const keyOf = f => [f.id, f.total, f.spare, f.data.length].join('/');

  class Incoming {
    // From the first code received.
    static begin(frame, store) {
      const { id, total, spare } = frame, about = { key: keyOf(frame), id, total, spare, chunkSize: frame.data.length, started: Date.now() };
      store.putTransfer(about);
      return new Incoming(about, store);
    }

    // `about` comes from begin(), or from store.load() to go on after a break.
    constructor(about, store) {
      Object.assign(this, { store, key: about.key, id: about.id, total: about.total, spare: about.spare, chunkSize: about.chunkSize, started: about.started });
      this.layout = new SQ.Layout(this.total, this.spare);
      this.seen = new Uint8Array(this.total + 1); // 1 for every number received
      this.have = new Uint16Array(this.layout.groups); // how many parts of each group that makes
      this.ready = new Uint8Array(this.layout.groups); // 1 for every group with enough of them
      this.count = this.readyCount = 0;
      this.parts = new Map(); // group -> the parts of it that are in memory
      this.unsaved = new Map(); // group -> [[part, data]] that the store does not have yet
      this.unsavedCount = 0;
      for (const g of about.groups || []) {
        for (let part = 0; part < this.layout.size(g) + this.spare; part++) this.mark(g, part);
      }
      for (const [g, part] of about.parts || []) this.mark(g, part);
    }

    // Notes that a part was received. Returns false if it already was.
    mark(group, part) {
      const number = this.layout.number(group, part);
      if (this.seen[number]) return false;
      this.seen[number] = 1;
      this.count++;
      if (++this.have[group] === this.layout.size(group)) {
        this.ready[group] = 1;
        this.readyCount++;
      }
      return true;
    }

    get complete() {
      return this.readyCount === this.layout.groups;
    }

    // Data that can already be used, as a fraction of the whole.
    get fraction() {
      return 1 - this.shortfall() / this.layout.chunks;
    }

    // Returns true if the code was new.
    add({ number, data }) {
      const { group, part } = this.layout.locate(number), needed = !this.ready[group];
      if (!this.mark(group, part)) return false;
      if (!needed) return true; // a spare for a group that is complete without it

      if (!this.parts.has(group)) this.parts.set(group, []);
      if (!this.unsaved.has(group)) this.unsaved.set(group, []);
      this.parts.get(group)[part] = data;
      this.unsaved.get(group).push([part, data]);
      this.unsavedCount++;
      if (this.ready[group]) this.finish(group);
      if (this.unsavedCount >= FLUSH) this.flush();
      return true;
    }

    // Stores a group that has just become complete. If some of its parts are no longer in
    // memory it stays in parts, and read() puts it together.
    finish(group) {
      const whole = SQ.rebuild(this.parts.get(group), this.layout.size(group), this.chunkSize), parts = this.unsaved.get(group);
      if (whole) this.store.putGroup(this.key, group, whole);
      else this.store.putParts(this.key, [[group, parts]]);
      this.parts.delete(group);
      this.unsaved.delete(group);
      this.unsavedCount -= parts.length;
    }

    // Stores the codes of unfinished groups.
    flush() {
      if (this.unsaved.size) this.store.putParts(this.key, [...this.unsaved]);
      this.unsaved.clear();
      this.unsavedCount = 0;
      for (const group of this.parts.keys()) { // the longest known first
        if (this.parts.size <= KEEP) break;
        this.parts.delete(group);
      }
    }

    // The groups that take turns with each other, and the numbers from start to end - 1
    // of their codes. Number n belongs to group g + (n - start) % width.
    * runs() {
      const { layout } = this;
      for (let g = 0, width; g < layout.groups; g += width) {
        width = layout.runGroups(g);
        yield { g, width, start: layout.runStart(g), end: g + width < layout.groups ? layout.runStart(g + width) : this.total + 1 };
      }
    }

    // What became of each code, from 1 to total: 0 not come by yet, 1 read, 2 no longer
    // needed, 3 missed.
    states() {
      const out = this.seen.slice(), last = out.lastIndexOf(1);
      for (const { g, width, start, end } of this.runs()) {
        for (let n = start; n < end; n++) if (!out[n]) out[n] = this.ready[g + (n - start) % width] ? 2 : n < last ? 3 : 0;
      }
      return out;
    }

    // How many more codes are needed, at best.
    shortfall() {
      let n = 0;
      for (let g = 0; g < this.layout.groups; g++) if (!this.ready[g]) n += this.layout.size(g) - this.have[g];
      return n;
    }

    /*
     * The numbers worth showing again, as [from, to] ranges: every missing code of every
     * incomplete group. With more than `most` ranges the nearest ones are joined, so the
     * list stays short enough to type.
     */
    missing(most = Infinity) {
      const { seen, ready } = this, ranges = [];
      const add = (from, to) => {
        const last = ranges[ranges.length - 1];
        if (last && last[1] === from - 1) last[1] = to;
        else ranges.push([from, to]);
      };
      for (const { g, width, start, end } of this.runs()) {
        if (!ready.subarray(g, g + width).includes(0)) continue;
        if (!seen.subarray(start, end).includes(1)) add(start, end - 1);
        else for (let n = start; n < end; n++) if (!seen[n] && !ready[g + (n - start) % width]) add(n, n);
      }
      if (ranges.length <= most) return ranges;
      const gaps = ranges.slice(1).map((r, i) => ({ i: i + 1, gap: r[0] - ranges[i][1] })).sort((a, b) => b.gap - a.gap);
      const breaks = new Set(gaps.slice(0, most - 1).map(g => g.i)), out = [];
      ranges.forEach((r, i) => {
        if (!i || breaks.has(i)) out.push([r[0], r[1]]);
        else out[out.length - 1][1] = r[1];
      });
      return out;
    }

    // Reads from the received stream. Only for parts whose groups are complete.
    async read(start, length) {
      const out = new Uint8Array(length), { layout, chunkSize } = this;
      for (let done = 0; done < length;) {
        const chunk = Math.floor((start + done) / chunkSize);
        if (chunk >= layout.chunks) throw new SQ.DamagedError(start, start + length);
        const g = this.groupOfChunk(chunk);
        if (!this.ready[g]) throw new Error('Not received yet');
        if (this.cachedGroup !== g) {
          this.cache = await this.group(g);
          this.cachedGroup = g;
        }
        // Another tab, or the browser itself, may have deleted it.
        if (!this.cache) throw new SQ.DamagedError(start + done, start + done + 1);
        const offset = start + done - layout.firstChunk(g) * chunkSize;
        const piece = this.cache.subarray(offset, offset + length - done);
        out.set(piece, done);
        done += piece.length;
      }
      return out;
    }

    // The data of a complete group, or null if the store has lost it.
    async group(g) {
      return await this.store.getGroup(this.key, g) ||
             SQ.rebuild(await this.store.getParts(this.key, g), this.layout.size(g), this.chunkSize);
    }

    groupOfChunk(chunk) {
      const { small, large } = this.layout, inLarge = large * (small + 1);
      return chunk < inLarge ? Math.floor(chunk / (small + 1)) : large + Math.floor((chunk - inLarge) / small);
    }

    // Forgets the groups holding these bytes of the stream, so they are scanned again.
    discard(start, end) {
      const last = Math.min(this.layout.chunks - 1, Math.floor((end - 1) / this.chunkSize));
      this.cachedGroup = undefined;
      for (let g = this.groupOfChunk(Math.floor(start / this.chunkSize)); g <= this.groupOfChunk(last); g++) {
        this.store.dropGroup(this.key, g);
        this.parts.delete(g);
        this.unsavedCount -= (this.unsaved.get(g) || []).length;
        this.unsaved.delete(g);
        this.readyCount -= this.ready[g];
        this.ready[g] = this.have[g] = 0;
        for (let part = 0; part < this.layout.size(g) + this.spare; part++) {
          const n = this.layout.number(g, part);
          this.count -= this.seen[n];
          this.seen[n] = 0;
        }
      }
    }
  }

  SQ.Incoming = Incoming;
  SQ.incomingKey = keyOf;
})(typeof self !== 'undefined' ? self : globalThis);

/*
 * Where received data is kept until the file is complete.
 *
 * Normally that is the browser's own database on this computer (IndexedDB), so nothing
 * is lost when the page is closed or crashes halfway through a long transfer, and large
 * files need not fit in memory. If the browser does not allow it, memory has to do.
 *
 * A group of codes is kept in parts, one for each code, or as a whole once it is complete.
 * Lists of parts look like [[group, [[part, data], ...]], ...].
 */
(function (root) {
  'use strict';
  const SQ = root.SQ = root.SQ || {};

  class MemoryStore {
    constructor() {
      this.groups = new Map(); // key/group -> data
      this.parts = new Map(); // key/group -> array of data
    }
    async load() { return []; }
    putTransfer() {}
    putParts(key, list) {
      for (const [group, parts] of list) {
        const name = key + '/' + group;
        if (!this.parts.has(name)) this.parts.set(name, []);
        for (const [part, data] of parts) this.parts.get(name)[part] = data;
      }
    }
    putGroup(key, group, bytes) {
      this.dropGroup(key, group);
      this.groups.set(key + '/' + group, bytes);
    }
    async getGroup(key, group) { return this.groups.get(key + '/' + group); }
    async getParts(key, group) { return (this.parts.get(key + '/' + group) || []).slice(); }
    dropGroup(key, group) {
      this.groups.delete(key + '/' + group);
      this.parts.delete(key + '/' + group);
    }
    remove(key) {
      for (const map of [this.groups, this.parts]) {
        for (const name of map.keys()) if (name.startsWith(key + '/')) map.delete(name);
      }
    }
  }

  const settled = request => new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
  // Every key that starts with these values.
  const under = (...start) => IDBKeyRange.bound(start, [...start, []]);

  class DiskStore {
    // `failed` is called when something cannot be written, most likely because the disk
    // is full. Whatever that was stays in memory, so the transfer can still go on.
    static async open(failed) {
      const request = indexedDB.open('qr-reader', 1);
      request.onupgradeneeded = () => {
        const db = request.result;
        db.createObjectStore('transfers', { keyPath: 'key' });
        db.createObjectStore('groups'); // [transfer key, group] -> data of a complete group
        db.createObjectStore('parts'); // [transfer key, group, part] -> data of one code
      };
      // On a slow and busy computer this may take a minute. Some versions of Safari never answer.
      const tooLate = new Promise((resolve, reject) => setTimeout(reject, 120000, new Error('The database does not answer')));
      const store = new DiskStore();
      store.db = await Promise.race([settled(request), tooLate]);
      store.failed = failed;
      store.memory = new MemoryStore();
      store.writing = new MemoryStore();
      return store;
    }

    // Runs work(...object stores). What cannot be written goes to otherwise().
    write(names, work, otherwise = () => {}) {
      return new Promise(resolve => {
        const fail = error => {
          otherwise();
          this.failed(error);
          resolve();
        };
        try {
          const transaction = this.db.transaction(names, 'readwrite');
          transaction.oncomplete = resolve;
          transaction.onabort = () => fail(transaction.error);
          work(...names.map(name => transaction.objectStore(name)));
          if (transaction.commit) transaction.commit(); // or it would be lost if the page is being closed
        } catch (error) { // the browser has closed the database
          fail(error);
        }
      });
    }

    // Resolves to the results of the requests that ask(object store) makes. Undefined if
    // the database is no longer there.
    async read(name, ask) {
      let store;
      try {
        store = this.db.transaction([name]).objectStore(name);
      } catch {
        return [];
      }
      return Promise.all(ask(store).map(settled));
    }

    // Everything from earlier visits, in the form that Incoming takes.
    async load() {
      const [transfers] = await this.read('transfers', store => [store.getAll()]), out = [];
      for (const about of transfers) {
        out.push({ ...about, groups: (await this.keys('groups', about.key)).map(([group]) => group), parts: await this.keys('parts', about.key) });
      }
      return out;
    }

    // What follows the transfer key in all keys of that transfer. There may be millions, so
    // this gets them in portions.
    async keys(name, key, portion = 20000) {
      const out = [];
      for (let after = [key]; after;) {
        const range = IDBKeyRange.bound(after, [key, []], true), [some] = await this.read(name, store => [store.getAllKeys(range, portion)]);
        for (const [, ...rest] of some) out.push(rest);
        after = some.length === portion && some[portion - 1];
      }
      return out;
    }

    putTransfer(about) {
      return this.write(['transfers'], transfers => transfers.put(about));
    }
    putParts(key, list) {
      return this.write(['parts'], store => {
        for (const [group, parts] of list) for (const [part, data] of parts) store.put(data, [key, group, part]);
      }, () => this.memory.putParts(key, list));
    }
    async putGroup(key, group, bytes) {
      this.writing.putGroup(key, group, bytes);
      await this.write(['groups', 'parts'], (groups, parts) => {
        groups.put(bytes, [key, group]);
        parts.delete(under(key, group));
      }, () => this.memory.putGroup(key, group, bytes));
      this.writing.dropGroup(key, group);
    }
    // Some disks take seconds to write, so a group can be had before that is done. Memory
    // comes last in these two: it is where data ends up if writing it fails, and the
    // database answers only after it has written everything from before the question.
    async getGroup(key, group) {
      const early = await this.writing.getGroup(key, group);
      if (early) return early;
      const [bytes] = await this.read('groups', store => [store.get([key, group])]);
      return bytes || this.memory.getGroup(key, group);
    }
    async getParts(key, group) {
      const range = under(key, group), [keys = [], data] = await this.read('parts', store => [store.getAllKeys(range), store.getAll(range)]);
      const out = await this.memory.getParts(key, group);
      keys.forEach(([, , part], i) => { out[part] = data[i]; });
      return out;
    }
    dropGroup(key, group) {
      this.memory.dropGroup(key, group);
      this.writing.dropGroup(key, group);
      return this.write(['groups', 'parts'], (groups, parts) => {
        groups.delete([key, group]);
        parts.delete(under(key, group));
      });
    }
    remove(key) {
      this.memory.remove(key);
      this.writing.remove(key);
      return this.write(['transfers', 'groups', 'parts'], (transfers, groups, parts) => {
        transfers.delete(key);
        groups.delete(under(key));
        parts.delete(under(key));
      });
    }
  }

  SQ.MemoryStore = MemoryStore;
  SQ.DiskStore = DiskStore;
})(typeof self !== 'undefined' ? self : globalThis);

/*
 * What the QR standard (ISO/IEC 18004) fixes for every code of a given version:
 * sizes, the positions of all modules, and how data is divided into blocks.
 * Shared by the encoder and the decoder. "Version" is the standard's word for size:
 * version 1 is 21x21 modules, version 40 is 177x177.
 */
(function (root) {
  'use strict';
  var SQ = root.SQ = root.SQ || {};

  // Error correction bytes per block, and number of blocks, for versions 1 to 40.
  var CHECK_BYTES = {
    L: [7, 10, 15, 20, 26, 18, 20, 24, 30, 18, 20, 24, 26, 30, 22, 24, 28, 30, 28, 28,
        28, 28, 30, 30, 26, 28, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30],
    M: [10, 16, 26, 18, 24, 16, 18, 22, 22, 26, 30, 22, 22, 24, 24, 28, 28, 26, 26, 26,
        26, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28],
    Q: [13, 22, 18, 26, 18, 24, 18, 22, 20, 24, 28, 26, 24, 20, 30, 24, 28, 28, 26, 30,
        28, 30, 30, 30, 30, 28, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30],
    H: [17, 28, 22, 16, 22, 28, 26, 26, 24, 28, 24, 28, 22, 24, 24, 30, 28, 28, 26, 28,
        30, 24, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30]
  };
  var BLOCKS = {
    L: [1, 1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 4, 6, 6, 6, 6, 7, 8,
        8, 9, 9, 10, 12, 12, 12, 13, 14, 15, 16, 17, 18, 19, 19, 20, 21, 22, 24, 25],
    M: [1, 1, 1, 2, 2, 4, 4, 4, 5, 5, 5, 8, 9, 9, 10, 10, 11, 13, 14, 16,
        17, 17, 18, 20, 21, 23, 25, 26, 28, 29, 31, 33, 35, 37, 38, 40, 43, 45, 47, 49],
    Q: [1, 1, 2, 2, 4, 4, 6, 6, 8, 8, 8, 10, 12, 16, 12, 17, 16, 18, 21, 20,
        23, 23, 25, 27, 29, 34, 34, 35, 38, 40, 43, 45, 48, 51, 53, 56, 59, 62, 65, 68],
    H: [1, 1, 2, 4, 4, 4, 5, 6, 8, 8, 11, 11, 16, 16, 18, 16, 19, 21, 25, 25,
        25, 34, 30, 32, 35, 37, 40, 42, 45, 48, 51, 54, 57, 60, 63, 66, 70, 74, 77, 81]
  };
  var LEVEL_BITS = { L: 1, M: 0, Q: 3, H: 2 };

  var MASKS = [
    function (x, y) { return (x + y) % 2; },
    function (x, y) { return y % 2; },
    function (x, y) { return x % 3; },
    function (x, y) { return (x + y) % 3; },
    function (x, y) { return ((x / 3 | 0) + (y / 2 | 0)) % 2; },
    function (x, y) { return x * y % 2 + x * y % 3; },
    function (x, y) { return (x * y % 2 + x * y % 3) % 2; },
    function (x, y) { return ((x + y) % 2 + x * y % 3) % 2; }
  ]; // a module is flipped where these give 0

  function alignmentPositions(version) {
    if (version === 1) return [];
    var count = (version / 7 | 0) + 2, out = [6];
    var step = version === 32 ? 26 : Math.ceil((version * 4 + 4) / (count * 2 - 2)) * 2;
    for (var i = count - 2; i >= 0; i--) out.push(version * 4 + 10 - i * step);
    return out;
  }

  // Appends the check bits of a BCH code to `value`.
  function withCheckBits(value, checkBits, generator) {
    var rest = value;
    for (var i = 0; i < checkBits; i++) rest = rest << 1 ^ (rest >> checkBits - 1) * generator;
    return value << checkBits | rest;
  }

  function formatBits(level, mask) {
    return withCheckBits(LEVEL_BITS[level] << 3 | mask, 10, 0x537) ^ 0x5412;
  }
  function versionBits(version) {
    return withCheckBits(version, 12, 0x1f25);
  }

  /*
   * The fixed parts of a version, built once:
   *   base      every module that never changes (1 = dark), row by row
   *   path      where each data bit goes, in order
   *   format    where bit i of the two copies of the format information goes
   *   version   likewise for the version information (version 7 and up)
   */
  var layouts = [];
  function qrLayout(version) {
    if (layouts[version]) return layouts[version];
    var size = version * 4 + 17, base = new Uint8Array(size * size), taken = new Uint8Array(size * size);
    var x, y, i, j;
    function set(x, y, dark) {
      base[y * size + x] = dark ? 1 : 0;
      taken[y * size + x] = 1;
    }
    for (i = 0; i < size; i++) {
      set(6, i, i % 2 === 0);
      set(i, 6, i % 2 === 0);
    }
    [[3, 3], [size - 4, 3], [3, size - 4]].forEach(function (c) {
      for (y = -4; y <= 4; y++) for (x = -4; x <= 4; x++) {
        var ring = Math.max(Math.abs(x), Math.abs(y)), px = c[0] + x, py = c[1] + y;
        if (px >= 0 && py >= 0 && px < size && py < size) set(px, py, ring !== 2 && ring !== 4);
      }
    });
    var align = alignmentPositions(version), last = align.length - 1;
    for (i = 0; i <= last; i++) for (j = 0; j <= last; j++) {
      if (i === 0 && j === 0 || i === 0 && j === last || i === last && j === 0) continue;
      for (y = -2; y <= 2; y++) for (x = -2; x <= 2; x++) {
        set(align[i] + x, align[j] + y, Math.max(Math.abs(x), Math.abs(y)) !== 1);
      }
    }
    set(8, size - 8, true);

    var format = [[], []], versions = [[], []];
    for (i = 0; i < 15; i++) {
      format[0].push(i < 6 ? i * size + 8 : i < 8 ? (i + 1) * size + 8 : 8 * size + (i === 8 ? 7 : 14 - i));
      format[1].push(i < 8 ? 8 * size + size - 1 - i : (size - 15 + i) * size + 8);
      taken[format[0][i]] = taken[format[1][i]] = 1;
    }
    for (i = 0; version >= 7 && i < 18; i++) {
      x = size - 11 + i % 3;
      y = i / 3 | 0;
      versions[0].push(y * size + x);
      versions[1].push(x * size + y);
      taken[y * size + x] = taken[x * size + y] = 1;
      base[y * size + x] = base[x * size + y] = versionBits(version) >> i & 1;
    }

    // Data runs in two-module columns from the right edge, up and down in turn.
    var path = [];
    for (var right = size - 1; right > 0; right -= 2) {
      if (right === 6) right = 5;
      for (i = 0; i < size; i++) {
        y = (right + 1 & 2) === 0 ? size - 1 - i : i;
        if (!taken[y * size + right]) path.push(y * size + right);
        if (!taken[y * size + right - 1]) path.push(y * size + right - 1);
      }
    }
    return layouts[version] = {
      version: version, size: size, base: base, path: new Uint16Array(path),
      format: format, versionInfo: versions, align: align, masks: []
    };
  }

  // The mask pattern as one bit per data module, in path order.
  function maskBits(layout, mask) {
    if (!layout.masks[mask]) {
      var bits = new Uint8Array(layout.path.length);
      for (var i = 0; i < bits.length; i++) {
        bits[i] = MASKS[mask](layout.path[i] % layout.size, layout.path[i] / layout.size | 0) ? 0 : 1;
      }
      layout.masks[mask] = bits;
    }
    return layout.masks[mask];
  }

  // How the bytes of a code divide into blocks. The first `short` blocks have
  // `dataBytes` data bytes, the others one more.
  function blockPlan(version, level) {
    var total = qrLayout(version).path.length >> 3;
    var count = BLOCKS[level][version - 1], check = CHECK_BYTES[level][version - 1];
    return {
      total: total, count: count, check: check,
      short: count - total % count,
      dataBytes: Math.floor(total / count) - check,
      allData: total - count * check
    };
  }

  function countBits(version) {
    return version < 10 ? 9 : version < 27 ? 11 : 13;
  }

  // How many characters (of the 45 that QR calls alphanumeric) fit in a code.
  function qrCapacity(version, level) {
    var bits = blockPlan(version, level).allData * 8 - 4 - countBits(version);
    return Math.floor(bits / 11) * 2 + (bits % 11 >= 6 ? 1 : 0);
  }

  SQ.ALPHANUMERIC = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:';
  SQ.qrLayout = qrLayout;
  SQ.qrCapacity = qrCapacity;
  SQ.qr = { maskBits: maskBits, blockPlan: blockPlan, countBits: countBits, formatBits: formatBits, versionBits: versionBits };
})(typeof self !== 'undefined' ? self : globalThis);

/*
 * QR code reader for camera pictures: finds every code in an image and reads it.
 *
 *   1. threshold      split the image into dark and light
 *   2. findFinders    look for the square corner marks
 *   3. findTriples    combine three marks into a possible code
 *   4. fitGrid        work out where every module lies, following perspective and lens
 *                     distortion by locking on to the small alignment marks inside
 *   5. sampleGrid     read the brightness of every module
 *   6. readModules    decide dark or light, undo blur if needed, correct errors
 *
 * Runs in the reader only, so unlike the other files it uses modern JavaScript.
 *
 * An image is { data, width, height } with one byte per pixel, 0 being black. Points
 * are continuous: pixel (3, 5) covers x from 3 to 4 and y from 5 to 6. Module (0, 0) of
 * a code likewise covers 0 to 1, so its centre is at 0.5.
 */
(function (root) {
  'use strict';
  const SQ = root.SQ = root.SQ || {};
  const gf = SQ.gf, qr = SQ.qr;

  // ---- Images ----

  function halve(img) {
    const w = img.width >> 1, h = img.height >> 1, from = img.data, out = new Uint8Array(w * h);
    for (let y = 0, o = 0; y < h; y++) {
      for (let x = 0, a = 2 * y * img.width, b = a + img.width; x < w; x++, a += 2, b += 2) {
        out[o++] = from[a] + from[a + 1] + from[b] + from[b + 1] + 2 >> 2;
      }
    }
    return { data: out, width: w, height: h };
  }

  // Brightness between pixels, by bilinear interpolation.
  function at(img, x, y) {
    x -= 0.5;
    y -= 0.5;
    const w = img.width, d = img.data;
    if (x < 0) x = 0; else if (x > w - 1.001) x = w - 1.001;
    if (y < 0) y = 0; else if (y > img.height - 1.001) y = img.height - 1.001;
    const x0 = x | 0, y0 = y | 0, i = y0 * w + x0;
    x -= x0;
    y -= y0;
    const top = d[i] + (d[i + 1] - d[i]) * x, low = d[i + w] + (d[i + w + 1] - d[i + w]) * x;
    return top + (low - top) * y;
  }

  // ---- 1. Threshold ----

  /*
   * Marks the dark pixels: those below a limit that follows the light across the image.
   * There are two ways to set it, each looking at an area an eighth of the image wide:
   *
   *   extremes  halfway between the darkest and lightest spot. Exact even in a blurred
   *             picture, where it keeps the thin rings of a finder pattern apart.
   *   averages  halfway between the average dark and average light pixel. Holds up when
   *             a black screen edge or a reflection would throw the extremes off.
   */
  function threshold(img, averages) {
    const w = img.width, h = img.height, d = img.data, cols = w + 7 >> 3, rows = h + 7 >> 3;
    const reach = Math.max(2, Math.min(w, h) >> 7), dark = new Uint8Array(w * h);
    const limit = averages ? averageLimits(img, cols, rows, reach) : extremeLimits(img, cols, rows, reach);
    for (let y = 0, i = 0; y < h; y++) {
      for (let x = 0, r = (y >> 3) * cols; x < w; x++, i++) dark[i] = d[i] < limit[r + (x >> 3)] ? 1 : 0;
    }
    return dark;
  }

  // One limit for every block of 8x8 pixels.
  function extremeLimits(img, cols, rows, reach) {
    const w = img.width, h = img.height, d = img.data;
    let low = new Float32Array(cols * rows).fill(255), high = new Float32Array(cols * rows);
    for (let y = 0; y + 1 < h; y += 2) {
      for (let x = 0, i = y * w, r = (y >> 3) * cols; x + 1 < w; x += 2, i += 2) {
        const v = (d[i] + d[i + 1] + d[i + w] + d[i + w + 1]) / 4, b = r + (x >> 3); // average out noise
        if (v < low[b]) low[b] = v;
        if (v > high[b]) high[b] = v;
      }
    }
    // Spread the extremes over the neighbourhood, first along rows, then along columns.
    // The window is cut at multiples of its width. Running extremes from each cut, in
    // both directions, then give the extreme of any window from just two values.
    const wide = 2 * reach + 1, line = new Float32Array(Math.max(cols, rows) + 4 * wide), up = line.slice(), down = line.slice();
    function spread(from, pick, start) {
      const out = Float32Array.from(from);
      for (const [lines, length, next, step] of [[rows, cols, cols, 1], [cols, rows, 1, cols]]) {
        const end = Math.ceil((length + 2 * reach) / wide) * wide;
        line.fill(start, 0, end);
        for (let n = 0; n < lines; n++) {
          for (let i = 0, o = n * next; i < length; i++, o += step) line[reach + i] = out[o];
          for (let i = 0; i < end; i++) up[i] = i % wide ? pick(up[i - 1], line[i]) : line[i];
          for (let i = end - 1; i >= 0; i--) down[i] = i % wide === wide - 1 ? line[i] : pick(down[i + 1], line[i]);
          for (let i = 0, o = n * next; i < length; i++, o += step) out[o] = pick(down[i], up[i + 2 * reach]);
        }
      }
      return out;
    }
    low = spread(low, Math.min, 255);
    high = spread(high, Math.max, 0);
    // Where there is far less contrast than elsewhere, there is only noise.
    let most = 0;
    for (let i = 0; i < low.length; i++) most = Math.max(most, high[i] - low[i]);
    return low.map((v, i) => high[i] - v < Math.max(8, most * 0.15) ? 0 : (v + high[i]) / 2);
  }

  function averageLimits(img, cols, rows, reach) {
    const w = img.width, h = img.height, d = img.data, stride = cols + 1, limit = new Float32Array(cols * rows);
    // Running totals over the blocks, of all pixels and of those below the limit, so
    // that the total of any rectangle takes four lookups.
    const [allSum, allCount, lowSum, lowCount] = [0, 1, 2, 3].map(() => new Float64Array(stride * (rows + 1)));
    function addUp(sumTo, countTo, below) {
      const sum = new Uint32Array(cols), count = new Uint32Array(cols);
      for (let r = 0; r < rows; r++) {
        sum.fill(0);
        count.fill(0);
        for (let y = r * 8, end = Math.min(h, y + 8); y < end; y++) {
          for (let x = 0, i = y * w; x < w; x++, i++) {
            const c = x >> 3;
            if (!below || d[i] < limit[r * cols + c]) { sum[c] += d[i]; count[c]++; }
          }
        }
        for (let c = 0, s = 0, n = 0, o = (r + 1) * stride + 1; c < cols; c++, o++) {
          sumTo[o] = sumTo[o - stride] + (s += sum[c]);
          countTo[o] = countTo[o - stride] + (n += count[c]);
        }
      }
    }
    function setLimits(formula) {
      for (let r = 0, o = 0; r < rows; r++) {
        const top = Math.max(0, r - reach) * stride, bottom = Math.min(rows, r + reach + 1) * stride;
        for (let c = 0; c < cols; c++, o++) {
          const left = Math.max(0, c - reach), right = Math.min(cols, c + reach + 1);
          limit[o] = formula(t => t[bottom + right] - t[top + right] - t[bottom + left] + t[top + left]);
        }
      }
    }
    addUp(allSum, allCount, false);
    setLimits(around => around(allSum) / around(allCount));
    addUp(lowSum, lowCount, true);
    setLimits(around => {
      const count = around(allCount), low = around(lowSum), lows = around(lowCount);
      const darkest = low / lows, lightest = (around(allSum) - low) / (count - lows);
      return lightest - darkest > 8 ? (darkest + lightest) / 2 : 0;
    });
    return limit;
  }

  // ---- 2. Finder patterns ----

  // The mark looks like dark:light:dark:light:dark = 1:1:3:1:1 along any line through
  // its centre. Returns the size of one module, or 0. Glare and blur make all dark runs
  // longer or shorter together, so this compares sums of a dark and a light run.
  function moduleSize(a, b, c, d, e) {
    const m = (a + e + 2 * (b + c + d)) / 12, slack = m * 0.5 + 0.8;
    return Math.abs(a + b - 2 * m) < slack && Math.abs(d + e - 2 * m) < slack &&
           Math.abs(b + c - 4 * m) < slack * 1.3 && Math.abs(c + d - 4 * m) < slack * 1.3 &&
           c > m * 1.6 && Math.min(a, b, d, e) > m * 0.25 ? m : 0;
  }

  const SMALLEST = 1.7; // pixels per module, below which nothing can be read

  function findFinders(dark, width, height) {
    const found = [];

    // Measures the five runs along a line through dark pixel (x, y).
    // Returns { size, shift }: module size and distance to the true centre, in steps.
    function cross(x, y, dx, dy) {
      const runs = [0, 0, 0, 0, 0, 0];
      for (let side = 0; side < 2; side++, dx = -dx, dy = -dy) {
        let px = x, py = y;
        for (let part = 0; part < 3; part++) {
          let n = 0;
          for (; px >= 0 && py >= 0 && px < width && py < height && dark[py * width + px] === (part === 1 ? 0 : 1); n++) {
            px += dx;
            py += dy;
          }
          if (!n) return null;
          runs[side * 3 + part] = n;
        }
      }
      const size = moduleSize(runs[2], runs[1], runs[0] + runs[3] - 1, runs[4], runs[5]);
      return size ? { size, shift: (runs[0] - runs[3]) / 2 } : null;
    }

    function check(x, y) {
      for (const f of found) {
        if (Math.abs(f.x - x) < f.size * 1.5 && Math.abs(f.y - y) < f.size * 1.5) return;
      }
      x |= 0;
      const down = cross(x, y, 0, 1);
      if (!down) return;
      const cy = Math.round(y + down.shift), over = cross(x, cy, 1, 0);
      if (!over || over.size > down.size * 2 || down.size > over.size * 2) return;
      const cx = Math.round(x + over.shift);
      if (!cross(cx, cy, 1, 1) || !cross(cx, cy, 1, -1)) return;
      const size = (over.size + down.size) / 2;
      if (size >= SMALLEST) found.push({ x: x + 0.5 + over.shift, y: y + 0.5 + down.shift, size });
    }

    for (let y = 1; y < height; y += 2) {
      let a = 0, b = 0, c = 0, d = 0, run = 0, color = 0;
      for (let x = 0, i = y * width; x < width; x++, i++) {
        if (dark[i] === color) {
          run++;
          continue;
        }
        if (color && a && moduleSize(a, b, c, d, run)) check(x - run - d - c / 2, y);
        a = b; b = c; c = d; d = run;
        run = 1;
        color ^= 1;
      }
    }
    return found;
  }

  // ---- 3. Triples ----

  // Pairs up marks that could be the corners of one code, most plausible first.
  function findTriples(finders) {
    const out = [];
    for (const corner of finders) {
      for (let i = 0; i < finders.length; i++) {
        const p = finders[i];
        if (p === corner) continue;
        const px = p.x - corner.x, py = p.y - corner.y, pl = Math.hypot(px, py);
        for (let j = i + 1; j < finders.length; j++) {
          const q = finders[j];
          if (q === corner) continue;
          const big = Math.max(corner.size, p.size, q.size), little = Math.min(corner.size, p.size, q.size);
          if (big > little * 1.6) continue;
          const qx = q.x - corner.x, qy = q.y - corner.y, ql = Math.hypot(qx, qy);
          const cosine = Math.abs(px * qx + py * qy) / (pl * ql), uneven = Math.abs(pl - ql) / Math.max(pl, ql);
          if (cosine > 0.4 || uneven > 0.4) continue;
          // Straight lines cut a tilted mark at a slant, which makes it look bigger.
          const slant = Math.max(Math.abs(px), Math.abs(py)) / pl;
          const across = (pl + ql) / 2 / ((corner.size + p.size + q.size) / 3 * slant);
          if (across < 11 || across > 200) continue;
          const right = px * qy - py * qx > 0;
          out.push({
            corner, right: right ? p : q, below: right ? q : p,
            across, score: cosine + uneven + (big / little - 1) / 2 + across / 2000
          });
        }
      }
    }
    return out.sort((a, b) => a.score - b.score);
  }

  // ---- Linear algebra ----

  // Solves the n x n system in `m`, given as rows of n + 1 numbers. False if singular.
  function solve(m, n) {
    const w = n + 1;
    for (let i = 0; i < n; i++) {
      let best = i;
      for (let r = i + 1; r < n; r++) if (Math.abs(m[r * w + i]) > Math.abs(m[best * w + i])) best = r;
      if (Math.abs(m[best * w + i]) < 1e-12) return false;
      for (let c = i; c < w; c++) {
        const t = m[i * w + c];
        m[i * w + c] = m[best * w + c];
        m[best * w + c] = t;
      }
      for (let r = 0; r < n; r++) {
        if (r === i) continue;
        const f = m[r * w + i] / m[i * w + i];
        if (f) for (let c = i; c < w; c++) m[r * w + c] -= f * m[i * w + c];
      }
    }
    for (let i = 0; i < n; i++) m[i * w + n] /= m[i * w + i];
    return true;
  }

  // Adds one equation, row . unknowns = value, to a least-squares system.
  function addEquation(m, n, row, value, weight) {
    for (let i = 0; i < n; i++) {
      const f = row[i] * weight;
      if (!f) continue;
      for (let j = 0; j < n; j++) m[i * (n + 1) + j] += f * row[j];
      m[i * (n + 1) + n] += f * value;
    }
  }

  // Least-squares perspective transform. points: [x, y, X, Y, weight] maps (x, y) to
  // (X, Y). Returns the 9 matrix entries or null.
  function fitPerspective(points) {
    let cx = 0, cy = 0, CX = 0, CY = 0, spread = 0, SPREAD = 0;
    for (const p of points) { cx += p[0]; cy += p[1]; CX += p[2]; CY += p[3]; }
    const n = points.length;
    cx /= n; cy /= n; CX /= n; CY /= n;
    for (const p of points) {
      spread += Math.hypot(p[0] - cx, p[1] - cy);
      SPREAD += Math.hypot(p[2] - CX, p[3] - CY);
    }
    const s = n / spread, S = n / SPREAD, m = new Float64Array(72), row = new Float64Array(8);
    for (const p of points) {
      const x = (p[0] - cx) * s, y = (p[1] - cy) * s, X = (p[2] - CX) * S, Y = (p[3] - CY) * S;
      row.set([x, y, 1, 0, 0, 0, -X * x, -X * y]);
      addEquation(m, 8, row, X, p[4]);
      row.set([0, 0, 0, x, y, 1, -Y * x, -Y * y]);
      addEquation(m, 8, row, Y, p[4]);
    }
    if (!solve(m, 8)) return null;
    const h = i => m[i * 9 + 8], out = new Float64Array(9);
    // Undo the scaling that kept the numbers well behaved.
    const g = h(6) * s, k = h(7) * s, one = 1 - g * cx - k * cy;
    const a = h(0) * s, b = h(1) * s, c = h(2) - a * cx - b * cy;
    const d = h(3) * s, e = h(4) * s, f = h(5) - d * cx - e * cy;
    out.set([a / S + CX * g, b / S + CX * k, c / S + CX * one, d / S + CY * g, e / S + CY * k, f / S + CY * one, g, k, one]);
    return out;
  }

  function project(h, x, y) {
    const w = h[6] * x + h[7] * y + h[8];
    return [(h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w];
  }

  // ---- Locking on to a known mark ----

  /*
   * A mark made of square rings, slightly blurred, as a list of sample points with the
   * brightness expected there. `align` shifts, and optionally stretches and turns, a
   * frame until the image matches (Gauss-Newton, with derivatives taken from the mark
   * so they are known in advance and free of noise).
   *
   * A frame is { x, y, ax, ay, bx, by }: a centre and the image vectors of one module
   * to the right and one module down.
   */
  function makeMark(reach, brightness, stretch) {
    const points = [], n = stretch ? 8 : 4;
    const level = (u, v) => brightness(Math.max(Math.abs(u), Math.abs(v)));
    for (let v = -reach + 1 / 6; v < reach; v += 1 / 3) {
      for (let u = -reach + 1 / 6; u < reach; u += 1 / 3) {
        const du = (level(u + 0.05, v) - level(u - 0.05, v)) * 10, dv = (level(u, v + 0.05) - level(u, v - 0.05)) * 10;
        points.push({ u, v, row: stretch ? [1, level(u, v), du, dv, du * u, du * v, dv * u, dv * v] : [1, level(u, v), du, dv] });
      }
    }
    // The left-hand side of the least-squares system never changes, so invert it once.
    const inverse = [];
    for (let i = 0; i < n; i++) {
      const m = new Float64Array(n * (n + 1));
      for (const p of points) addEquation(m, n, p.row, 0, 1);
      m[i * (n + 1) + n] = 1;
      solve(m, n);
      inverse.push(Array.from({ length: n }, (_, r) => m[r * (n + 1) + n]));
    }

    return function align(img, frame, rounds) {
      const sums = new Float64Array(n), t = new Float64Array(n);
      let total = 0, squares = 0;
      for (let round = 0; ; round++) {
        sums.fill(0);
        total = squares = 0;
        for (const p of points) {
          const value = at(img, frame.x + p.u * frame.ax + p.v * frame.bx, frame.y + p.u * frame.ay + p.v * frame.by);
          total += value;
          squares += value * value;
          for (let i = 0; i < n; i++) sums[i] += p.row[i] * value;
        }
        for (let i = 0; i < n; i++) {
          t[i] = 0;
          for (let j = 0; j < n; j++) t[i] += inverse[i][j] * sums[j];
        }
        const contrast = t[1];
        if (contrast < 4) return null;
        if (round === rounds) {
          // How much of what we see the mark explains, from 0 to 1.
          let explained = 0;
          for (let i = 0; i < n; i++) explained += t[i] * sums[i];
          const mean = total * total / points.length;
          return { dark: t[0], light: t[0] + contrast, match: (explained - mean) / (squares - mean + 1e-9) };
        }
        const limit = v => Math.max(-0.5, Math.min(0.5, v / contrast));
        const du = limit(t[2]), dv = limit(t[3]), { ax, ay, bx, by } = frame;
        frame.x -= du * ax + dv * bx;
        frame.y -= du * ay + dv * by;
        if (stretch) {
          const uu = limit(t[4]) / 2, uv = limit(t[5]) / 2, vu = limit(t[6]) / 2, vv = limit(t[7]) / 2;
          frame.ax -= uu * ax + vu * bx;
          frame.ay -= uu * ay + vu * by;
          frame.bx -= uv * ax + vv * bx;
          frame.by -= uv * ay + vv * by;
        }
      }
    };
  }

  const ramp = v => Math.max(0, Math.min(1, v));
  // Rings change at 1.5, 2.5 and 3.5 modules from the centre of a finder pattern,
  // and at 0.5 and 1.5 modules in an alignment pattern.
  const alignFinder = makeMark(4.4, r => r < 2 ? ramp(r - 1) : r < 3 ? ramp(3 - r) : ramp(r - 3), true);
  const alignMark = makeMark(2.3, r => r < 1 ? ramp(r) : ramp(2 - r), false);

  // Looks for an alignment pattern up to `reach` modules around the frame's centre.
  function findAlignment(img, frame, reach) {
    let best = 0.5, bu = 0, bv = 0;
    for (let v = -reach; v <= reach; v += 0.5) {
      for (let u = -reach; u <= reach; u += 0.5) {
        let all = 0, light = 0, squares = 0;
        for (let j = -2; j <= 2; j++) {
          for (let i = -2; i <= 2; i++) {
            const value = at(img, frame.x + (u + i) * frame.ax + (v + j) * frame.bx, frame.y + (u + i) * frame.ay + (v + j) * frame.by);
            all += value;
            squares += value * value;
            if (i * i <= 1 && j * j <= 1 && (i || j)) light += value;
          }
        }
        // Correlation with the ideal pattern of 8 light modules among 25.
        const spread = squares - all * all / 25;
        const score = (light - all * 8 / 25) / Math.sqrt(spread * 5.44 + 1) - (Math.abs(u) + Math.abs(v)) * 0.02;
        if (score > best) { best = score; bu = u; bv = v; }
      }
    }
    if (best === 0.5) return false;
    frame.x += bu * frame.ax + bv * frame.bx;
    frame.y += bu * frame.ay + bv * frame.by;
    const { x, y } = frame, fit = alignMark(img, frame, 3);
    const moved = Math.hypot(frame.x - x, frame.y - y), unit = Math.hypot(frame.ax, frame.ay);
    return !!fit && fit.match > 0.4 && moved < unit;
  }

  // ---- 4. The grid ----

  /*
   * How clearly dark and light alternate along the lines that connect the three marks:
   * 1 is perfect, and marks that do not belong together end up near 0. Blur lowers it
   * too. Only looks at both ends of the lines, where the marks still tell exactly where
   * the modules are.
   */
  function timing(img, [corner, right, below], across) {
    const reach = Math.min(16, Math.floor((across - 8) / 2) + 1);
    let sum = 0, squares = 0, count = 0;
    for (const [f, u, v, du, dv] of [[corner, 5, 3, 1, 0], [right, -5, 3, -1, 0], [corner, 3, 5, 0, 1], [below, 3, -5, 0, -1]]) {
      const line = [];
      for (let i = 0; i < reach; i++) {
        const x = u + i * du, y = v + i * dv;
        line.push(at(img, f.x + x * f.ax + y * f.bx, f.y + x * f.ay + y * f.by));
      }
      for (let i = 1; i < reach - 1; i++) {
        const step = (line[i] - (line[i - 1] + line[i + 1]) / 2) * (i & 1 ? 1 : -1);
        sum += step;
        squares += step * step;
        count++;
      }
    }
    return sum / Math.sqrt(count * squares + 1);
  }

  // Locks on to the three marks of a triple. Returns null if they do not hold up.
  function fitFinders(img, triple, scale) {
    const { corner, right, below, across } = triple, frames = [];
    const unit = v => v / across / scale;
    for (const f of [corner, right, below]) {
      const frame = {
        x: f.x / scale, y: f.y / scale,
        ax: unit(right.x - corner.x), ay: unit(right.y - corner.y),
        bx: unit(below.x - corner.x), by: unit(below.y - corner.y)
      };
      const fit = alignFinder(img, frame, 6);
      if (!fit || fit.match < 0.5) return null;
      frames.push(Object.assign(frame, fit));
    }
    return frames;
  }

  // How many modules `to` lies from `from`, measured with the frame's own vectors.
  function modulesBetween(frame, from, to) {
    const dx = to.x - from.x, dy = to.y - from.y, area = frame.ax * frame.by - frame.ay * frame.bx;
    return [(dx * frame.by - dy * frame.bx) / area, (dy * frame.ax - dx * frame.ay) / area];
  }

  // Candidate versions, best first.
  function guessVersions(img, frames) {
    const [corner, right, below] = frames;
    const width = (modulesBetween(corner, corner, right)[0] + modulesBetween(right, corner, right)[0]) / 2;
    const height = (modulesBetween(corner, corner, below)[1] + modulesBetween(below, corner, below)[1]) / 2;
    const guess = ((width + height) / 2 - 10) / 4;
    if (!(guess > 0.4 && guess < 45)) return [];
    if (guess > 5.5) {
      // Versions 7 and up state their number next to two of the finder patterns.
      let best = 0, bestScore = 0;
      for (let v = 7; v <= 40; v++) {
        if (Math.abs(v - guess) > 1.5 + guess * 0.12) continue;
        const bits = qr.versionBits(v);
        let score = 0;
        for (const f of [right, below]) {
          const middle = (f.dark + f.light) / 2;
          let sum = 0;
          for (let i = 0; i < 18; i++) {
            const near = i % 3 - 7, along = (i / 3 | 0) - 3, u = f === right ? near : along, w = f === right ? along : near;
            const value = (middle - at(img, f.x + u * f.ax + w * f.bx, f.y + u * f.ay + w * f.by)) / (f.light - f.dark) * 2;
            sum += Math.max(-1, Math.min(1, value)) * (bits >> i & 1 ? 1 : -1);
          }
          score = Math.max(score, sum);
        }
        if (score > bestScore) { bestScore = score; best = v; }
      }
      if (bestScore > 6) return [best];
      if (guess > 8) return [];
    }
    const near = Math.max(1, Math.min(40, Math.round(guess))), other = guess > near ? near + 1 : near - 1;
    return other >= 1 && other <= 40 ? [near, other] : [near];
  }

  // Finds where every module lies: a perspective transform plus small corrections at
  // the alignment patterns, which take care of lens distortion and curved screens.
  function fitGrid(img, frames, version) {
    const layout = SQ.qrLayout(version), size = layout.size, align = layout.align, n = align.length;
    const points = [], centres = [[3.5, 3.5], [size - 3.5, 3.5], [3.5, size - 3.5]];
    frames.forEach((f, i) => {
      for (const [u, v] of [[-3, -3], [3, -3], [-3, 3], [3, 3]]) {
        points.push([centres[i][0] + u, centres[i][1] + v, f.x + u * f.ax + v * f.bx, f.y + u * f.ay + v * f.by, 1]);
      }
    });
    let h = fitPerspective(points);
    if (!h) return null;

    // offsets[j * n + i]: how far the pattern at (align[i], align[j]) is from where h says.
    const seen = new Array(n * n).fill(null), order = [];
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const x = align[i] + 0.5, y = align[j] + 0.5;
      const f = i === 0 && j === 0 ? 0 : i === n - 1 && j === 0 ? 1 : i === 0 && j === n - 1 ? 2 : -1;
      if (f >= 0) {
        const u = x - centres[f][0], v = y - centres[f][1], frame = frames[f];
        seen[j * n + i] = [frame.x + u * frame.ax + v * frame.bx, frame.y + u * frame.ay + v * frame.by];
      } else {
        order.push({ i, j, x, y, distance: Math.min(...centres.map(c => Math.hypot(c[0] - x, c[1] - y))) });
      }
    }
    // Work outwards from the finder patterns, so each search starts from close by.
    order.sort((a, b) => a.distance - b.distance);
    for (const node of order) {
      const [x, y] = project(h, node.x, node.y), [xr, yr] = project(h, node.x + 1, node.y), [xd, yd] = project(h, node.x, node.y + 1);
      const frame = { x, y, ax: xr - x, ay: yr - y, bx: xd - x, by: yd - y };
      // Expect the same error here as at the patterns already found around it.
      let ox = 0, oy = 0, count = 0;
      for (let j = Math.max(0, node.j - 1); j <= Math.min(n - 1, node.j + 1); j++) {
        for (let i = Math.max(0, node.i - 1); i <= Math.min(n - 1, node.i + 1); i++) {
          const s = seen[j * n + i];
          if (!s) continue;
          const [px, py] = project(h, align[i] + 0.5, align[j] + 0.5);
          ox += s[0] - px;
          oy += s[1] - py;
          count++;
        }
      }
      if (count) { frame.x += ox / count; frame.y += oy / count; }
      if (!findAlignment(img, frame, n === 2 ? 3 : 2)) continue;
      seen[node.j * n + node.i] = [frame.x, frame.y];
      points.push([node.x, node.y, frame.x, frame.y, 2]);
      h = fitPerspective(points) || h;
    }

    const shift = new Float64Array(n * n * 2);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const s = seen[j * n + i];
      if (!s) continue;
      const [px, py] = project(h, align[i] + 0.5, align[j] + 0.5);
      shift[(j * n + i) * 2] = s[0] - px;
      shift[(j * n + i) * 2 + 1] = s[1] - py;
    }
    // Patterns that were not found take the average of their neighbours.
    for (let pass = 0; pass < n; pass++) {
      for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
        if (seen[j * n + i]) continue;
        let ox = 0, oy = 0, count = 0;
        for (const [di, dj] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          if (i + di < 0 || j + dj < 0 || i + di >= n || j + dj >= n) continue;
          ox += shift[((j + dj) * n + i + di) * 2];
          oy += shift[((j + dj) * n + i + di) * 2 + 1];
          count++;
        }
        shift[(j * n + i) * 2] = ox / count;
        shift[(j * n + i) * 2 + 1] = oy / count;
      }
    }
    return { h, shift, layout };
  }

  // ---- 5. Sampling ----

  function sampleGrid(img, grid) {
    const { h, shift, layout } = grid, { size, align } = layout, n = align.length, out = new Float32Array(size * size);
    // Which pair of alignment columns each module lies between, and how far along.
    const cell = new Uint8Array(size), part = new Float32Array(size);
    for (let i = 0, c = 0; n && i < size; i++) {
      while (c < n - 2 && i > align[c + 1]) c++;
      cell[i] = c;
      part[i] = Math.max(0, Math.min(1, (i - align[c]) / (align[c + 1] - align[c])));
    }
    for (let y = 0, o = 0; y < size; y++) {
      for (let x = 0; x < size; x++, o++) {
        const w = h[6] * (x + 0.5) + h[7] * (y + 0.5) + h[8];
        let X = (h[0] * (x + 0.5) + h[1] * (y + 0.5) + h[2]) / w, Y = (h[3] * (x + 0.5) + h[4] * (y + 0.5) + h[5]) / w;
        if (n) {
          const a = (cell[y] * n + cell[x]) * 2, b = a + 2 * n, u = part[x], v = part[y];
          X += (shift[a] * (1 - u) + shift[a + 2] * u) * (1 - v) + (shift[b] * (1 - u) + shift[b + 2] * u) * v;
          Y += (shift[a + 1] * (1 - u) + shift[a + 3] * u) * (1 - v) + (shift[b + 1] * (1 - u) + shift[b + 3] * u) * v;
        }
        out[o] = at(img, X, Y);
      }
    }
    return out;
  }

  // ---- 6. From brightness to text ----

  // Average of `values` over a square of modules around each one, counting only modules
  // where `weights` is 1 (or all, if null).
  function localAverage(values, weights, size, reach) {
    const w = size + 1, sums = new Float64Array(w * w), counts = new Float64Array(w * w), out = new Float32Array(size * size);
    for (let y = 0, i = 0; y < size; y++) {
      for (let x = 0, sum = 0, count = 0; x < size; x++, i++) {
        const weight = weights ? weights[i] : 1;
        sum += values[i] * weight;
        count += weight;
        sums[(y + 1) * w + x + 1] = sums[y * w + x + 1] + sum;
        counts[(y + 1) * w + x + 1] = counts[y * w + x + 1] + count;
      }
    }
    const all = sums[w * w - 1] / Math.max(1, counts[w * w - 1]);
    for (let y = 0, i = 0; y < size; y++) {
      const top = Math.max(0, y - reach) * w, low = Math.min(size, y + reach + 1) * w;
      for (let x = 0; x < size; x++, i++) {
        const left = Math.max(0, x - reach), right = Math.min(size, x + reach + 1);
        const count = counts[low + right] - counts[top + right] - counts[low + left] + counts[top + left];
        out[i] = count ? (sums[low + right] - sums[top + right] - sums[low + left] + sums[top + left]) / count : all;
      }
    }
    return out;
  }

  // Turns brightness into darkness: about +1 for dark modules and -1 for light ones,
  // judged against the dark and light modules nearby.
  function judge(samples, size, reach) {
    const middle = localAverage(samples, null, size, reach), n = samples.length;
    const isDark = new Uint8Array(n), isLight = new Uint8Array(n), out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      isDark[i] = samples[i] < middle[i] ? 1 : 0;
      isLight[i] = 1 - isDark[i];
    }
    const dark = localAverage(samples, isDark, size, reach), light = localAverage(samples, isLight, size, reach);
    for (let i = 0; i < n; i++) {
      out[i] = (light[i] + dark[i] - 2 * samples[i]) / Math.max(2, light[i] - dark[i]);
    }
    return out;
  }

  /*
   * Undoes blur. When the picture is soft, each module's brightness has some of its
   * neighbours mixed in. With most modules already judged correctly, we can measure how
   * much each of the 8 neighbours leaks in, subtract that, and judge again.
   */
  function unblur(darkness, size, rounds) {
    const n = 10, around = [0, -1, 1, -size, size, -size - 1, -size + 1, size - 1, size + 1];
    const out = Float32Array.from(darkness), bit = new Int8Array(size * size), row = new Float64Array(n);
    for (let round = 0; round < rounds; round++) {
      for (let i = 0; i < out.length; i++) bit[i] = out[i] > 0 ? 1 : -1;
      const m = new Float64Array(n * (n + 1));
      row[9] = 1;
      for (let y = 1; y < size - 1; y++) {
        for (let x = 1 + y % 2, i = y * size + x; x < size - 1; x += 2, i += 2) {
          for (let k = 0; k < 9; k++) row[k] = bit[i + around[k]];
          for (let a = 0; a < n; a++) {
            const f = row[a];
            for (let b = a; b < n; b++) m[a * 11 + b] += f * row[b];
            m[a * 11 + 10] += f * darkness[i];
          }
        }
      }
      for (let a = 0; a < n; a++) for (let b = 0; b < a; b++) m[a * 11 + b] = m[b * 11 + a];
      if (!solve(m, n)) return null;
      const leak = Array.from({ length: n }, (_, k) => m[k * 11 + 10]);
      if (leak[0] < 0.1) return null;
      for (let y = 0, i = 0; y < size; y++) {
        for (let x = 0; x < size; x++, i++) {
          let value = darkness[i] - leak[9];
          const inside = x > 0 && y > 0 && x < size - 1 && y < size - 1;
          for (let k = 1; k < 9; k++) {
            value -= leak[k] * (inside ? bit[i + around[k]] : edge(x, y, k));
          }
          out[i] = value / leak[0];
        }
      }
    }
    return out;

    // The k-th neighbour of a module on the border. The quiet zone outside is light.
    function edge(x, y, k) {
      const dx = [0, -1, 1, 0, 0, -1, 1, -1, 1][k], dy = [0, 0, 0, -1, 1, -1, -1, 1, 1][k];
      const nx = x + dx, ny = y + dy;
      return nx < 0 || ny < 0 || nx >= size || ny >= size ? -1 : bit[ny * size + nx];
    }
  }

  // Corrects one block in place (Berlekamp-Massey, Chien search, Forney). `erased`
  // lists positions known to be doubtful. Returns false if there are too many errors.
  function correct(block, check, erased) {
    const n = block.length, product = gf.product, syndromes = new Uint8Array(check);
    let any = 0;
    for (let i = 0; i < check; i++) {
      let s = 0;
      for (let j = 0, row = gf.exp[i] << 8; j < n; j++) s = product[row | s] ^ block[j];
      syndromes[i] = s;
      any |= s;
    }
    if (!any) return true;

    // Start from a locator that already contains the erased positions.
    let locator = new Uint8Array(check + 1), previous, size = erased.length;
    locator[0] = 1;
    erased.forEach((position, k) => {
      const root = gf.exp[n - 1 - position] << 8;
      for (let i = k + 1; i > 0; i--) locator[i] ^= product[root | locator[i - 1]];
    });
    previous = locator.slice();
    for (let r = size, gap = 1, last = 1; r < check; r++) {
      let d = 0;
      for (let i = 0; i <= size; i++) d ^= product[locator[i] << 8 | syndromes[r - i]];
      if (!d) { gap++; continue; }
      const factor = product[d << 8 | gf.inverse(last)] << 8, old = locator.slice();
      for (let i = 0; i + gap <= check; i++) locator[i + gap] ^= product[factor | previous[i]];
      if (2 * size <= r + erased.length) {
        size = r + 1 + erased.length - size;
        previous = old;
        last = d;
        gap = 1;
      } else {
        gap++;
      }
    }
    if (2 * size - erased.length > check) return false;

    const evaluator = new Uint8Array(check);
    for (let i = 0; i < check; i++) {
      for (let j = 0; j <= Math.min(i, size); j++) evaluator[i] ^= product[locator[j] << 8 | syndromes[i - j]];
    }
    let found = 0;
    for (let j = 0; j < n; j++) {
      const power = n - 1 - j, inverse = (255 - power) % 255;
      let value = 0, slope = 0;
      for (let i = 0; i <= size; i++) {
        const term = product[locator[i] << 8 | gf.exp[inverse * i % 255]];
        value ^= term;
        if (i & 1) slope ^= term;
      }
      if (value) continue;
      found++;
      let top = 0;
      for (let i = 0; i < check; i++) top ^= product[evaluator[i] << 8 | gf.exp[inverse * i % 255]];
      if (!slope) return false;
      block[j] ^= product[top << 8 | gf.inverse(slope)];
    }
    return found === size;
  }

  // Reads the text out of the corrected bytes. Null if it is not well-formed.
  function readText(bytes, version) {
    let p = 0, out = '';
    const end = bytes.length * 8;
    const take = n => {
      let v = 0;
      for (; n > 0; n--, p++) v = v << 1 | bytes[p >> 3] >> 7 - (p & 7) & 1;
      return v;
    };
    while (p + 4 <= end) {
      const mode = take(4);
      if (mode === 0) break;
      if (mode === 2) {
        const count = take(qr.countBits(version));
        if (p + (count >> 1) * 11 + (count & 1) * 6 > end) return null;
        for (let i = 0; i + 1 < count; i += 2) {
          const v = take(11);
          if (v >= 2025) return null;
          out += SQ.ALPHANUMERIC[v / 45 | 0] + SQ.ALPHANUMERIC[v % 45];
        }
        if (count & 1) {
          const v = take(6);
          if (v >= 45) return null;
          out += SQ.ALPHANUMERIC[v];
        }
      } else if (mode === 4) { // bytes: codes made by something else, reported as foreign
        const count = take(version < 10 ? 8 : 16);
        if (p + count * 8 > end) return null;
        for (let i = 0; i < count; i++) out += String.fromCharCode(take(8));
      } else {
        return null;
      }
    }
    return out;
  }

  // Tries to read a judged grid. Returns { text, level } or null.
  function readModules(darkness, layout) {
    const { version, size, path } = layout;
    // Both copies of the format information, compared with all 32 valid ones.
    let level = 'L', mask = 0, best = -Infinity;
    for (const l of 'LMQH') for (let m = 0; m < 8; m++) {
      const bits = qr.formatBits(l, m);
      let score = 0;
      for (let i = 0; i < 15; i++) {
        const sign = bits >> i & 1 ? 1 : -1;
        for (const copy of layout.format) score += Math.max(-1, Math.min(1, darkness[copy[i]])) * sign;
      }
      if (score > best) { best = score; level = l; mask = m; }
    }
    if (best < 12) return null;

    const plan = qr.blockPlan(version, level), flip = qr.maskBits(layout, mask);
    const bytes = new Uint8Array(plan.total), trust = new Float32Array(plan.total);
    for (let i = 0; i < plan.total; i++) {
      let byte = 0, least = 9;
      for (let b = i * 8; b < i * 8 + 8; b++) {
        const d = darkness[path[b]];
        byte = byte << 1 | (d > 0 ? 1 : 0) ^ flip[b];
        least = Math.min(least, Math.abs(d));
      }
      bytes[i] = byte;
      trust[i] = least;
    }

    const data = new Uint8Array(plan.allData);
    for (let b = 0, start = 0; b < plan.count; b++) {
      const length = plan.dataBytes + (b < plan.short ? 0 : 1), where = [];
      for (let i = 0; i < length; i++) {
        where.push(i < plan.dataBytes ? i * plan.count + b : plan.dataBytes * plan.count + b - plan.short);
      }
      for (let i = 0; i < plan.check; i++) where.push(plan.allData + i * plan.count + b);
      let block = Uint8Array.from(where, i => bytes[i]);
      if (!correct(block, plan.check, [])) {
        // Declare the least certain bytes unknown. That is cheaper to repair than an
        // error, so up to twice as much damage can be undone if we guess right.
        const doubtful = where.map((_, i) => i).sort((x, y) => trust[where[x]] - trust[where[y]]);
        let done = false;
        for (let e = 4; !done && e <= plan.check - 6; e += 4) {
          block = Uint8Array.from(where, i => bytes[i]);
          done = correct(block, plan.check, doubtful.slice(0, e));
        }
        if (!done) return null;
      }
      data.set(block.subarray(0, length), start);
      start += length;
    }
    const text = readText(data, version);
    return text === null ? null : { text, level };
  }

  // ---- All together ----

  // Tries to read the code that three marks may belong to. Gives up early if its timing
  // is below `least`.
  function readTriple(levels, triple, accept, least) {
    // Sample where a module is 4 to 8 pixels wide: enough detail, and less noise.
    const unit = Math.hypot(triple.right.x - triple.corner.x, triple.right.y - triple.corner.y) / triple.across;
    let l = 0;
    while (l + 1 < levels.length && unit / (2 << l) >= 4) l++;
    const img = levels[l], scale = 1 << l, frames = fitFinders(img, triple, scale);
    if (!frames) return null;
    const result = { corners: null, text: null, unit, timing: timing(img, frames, triple.across) };
    if (result.timing < least) return null;
    for (const version of guessVersions(img, frames)) {
      const grid = fitGrid(img, frames, version);
      if (!grid) continue;
      const { layout } = grid, size = layout.size, samples = sampleGrid(img, grid);
      result.corners = [[0, 0], [size, 0], [size, size], [0, size]].map(([x, y]) => project(grid.h, x, y).map(v => v * scale));
      for (const reach of [7, 4, 14]) {
        const plain = judge(samples, size, reach);
        for (const method of ['plain', 'unblurred']) {
          if (method === 'unblurred' && result.timing > 0.95) break; // it is sharp already
          const darkness = method === 'plain' ? plain : unblur(plain, size, 3);
          const read = darkness && readModules(darkness, layout);
          if (read && accept(read.text)) return Object.assign(result, read, { version });
        }
      }
    }
    return result.corners ? result : null;
  }

  // True if a point lies within the four corners of a code.
  function inside(point, corners) {
    const sides = corners.map(([x, y], i) => {
      const [u, v] = corners[(i + 1) % 4];
      return (u - x) * (point.y - y) > (v - y) * (point.x - x);
    });
    return sides.every(s => s === sides[0]);
  }

  /*
   * Finds and reads every code in an image.
   *
   *   accept(text)   can turn down a text (say, on a wrong checksum), which makes the
   *                  decoder try harder on that code
   *   enough(texts)  is asked after each look at the image. The first look finds nearly
   *                  everything, and further ones take time, so say when to stop.
   *
   * Returns [{ text, version, level, corners }]. corners are the code's four corners in
   * the image. If nothing could be read but there clearly is a code, the list holds one
   * entry with a text of null.
   */
  function qrDecode(img, { accept = () => true, enough = () => true } = {}) {
    const levels = [img];
    while (Math.min(levels[levels.length - 1].width, levels[levels.length - 1].height) > 400) levels.push(halve(levels[levels.length - 1]));
    let start = levels.findIndex(l => l.width * l.height < 2.6e6);
    if (start < 0) start = levels.length - 1;

    const read = [], failed = []; // failed: the marks of codes that were tried in vain
    let unread = null;
    for (const [l, averages] of [[start, false], [start, true], [start - 1, false], [start + 1, false]]) {
      // Codes that are on a screen together have the same size. If the ones already read
      // were large enough to be found with ease, another size would not show any more.
      if (!levels[l] || l !== start && read.some(r => r.unit >= 2.3 * (1 << start))) continue;
      const { width, height } = levels[l], scale = 1 << l;
      let finders = findFinders(threshold(levels[l], averages), width, height);
      for (const f of finders) { f.x *= scale; f.y *= scale; f.size *= scale; }
      finders = finders.filter(f => !read.some(r => inside(f, r.corners)));
      const triples = findTriples(finders), used = new Set();
      let failures = 0;
      // Start with the marks that clearly belong together. Blur can make that hard to
      // tell, but it is much the same everywhere, so the codes already read show what
      // timing to expect of the others.
      for (const clear of [0.4, 0]) {
        const expected = read.length ? Math.min(...read.map(r => r.timing)) / 2 : 0;
        if (!clear && expected > 0.4) break;
        for (const triple of triples) {
          const marks = [triple.corner, triple.right, triple.below];
          if (marks.some(f => used.has(f))) continue;
          // Finding the same marks again in another way would lead to the same result.
          if (failed.some(others => marks.every((f, i) => Math.hypot(f.x - others[i].x, f.y - others[i].y) < f.size))) continue;
          const result = readTriple(levels, triple, accept, Math.max(clear, expected));
          if (result && result.text !== null) {
            read.push(result);
            marks.forEach(f => used.add(f));
          } else if (result || !clear) {
            unread = unread || result;
            failed.push(marks);
            if (++failures > 50) break;
          }
        }
        if (read.length && enough(read.map(r => r.text))) return read;
      }
    }
    return read.length ? read : unread ? [unread] : [];
  }

  // The same for a picture that may be a mirror image, as some webcam programs save it.
  function qrDecodeMirrored(img, options) {
    const { data, width, height } = img, flipped = new Uint8Array(data.length);
    for (let y = 0; y < height; y++) for (let x = 0, a = y * width, b = a + width - 1; x < width; x++) flipped[a + x] = data[b - x];
    return qrDecode({ data: flipped, width, height }, options).map(code => ({ ...code, corners: code.corners.map(([x, y]) => [width - x, y]) }));
  }

  SQ.qrDecode = qrDecode;
  SQ.qrDecodeMirrored = qrDecodeMirrored;
  SQ.qrParts = { threshold, findFinders, findTriples, correct, halve, inside };
})(typeof self !== 'undefined' ? self : globalThis);

/*
 * Finds the video frames inside an MP4 or MOV file, the formats that phones and screen
 * recorders write, so they can be handed to the browser's video decoder directly. That
 * is several times faster than playing the video, and no frame is ever skipped.
 */
(function (root) {
  'use strict';
  const SQ = root.SQ = root.SQ || {};

  async function readPart(file, start, length) {
    return new DataView(await file.slice(start, start + length).arrayBuffer());
  }

  const nameAt = (view, at) => String.fromCharCode(view.getUint8(at), view.getUint8(at + 1), view.getUint8(at + 2), view.getUint8(at + 3));

  // Lists the boxes in part of a view: [{ name, start, end }] of their contents.
  function boxes(view, start, end) {
    const out = [];
    for (let at = start; at + 8 <= end;) {
      let size = view.getUint32(at), head = 8;
      if (size === 1) { size = Number(view.getBigUint64(at + 8)); head = 16; }
      if (size === 0) size = end - at;
      if (size < head || at + size > end) break;
      out.push({ name: nameAt(view, at + 4), start: at + head, end: at + size });
      at += size;
    }
    return out;
  }

  function find(view, box, ...names) {
    for (const name of names) {
      box = box && boxes(view, box.start, box.end).find(b => b.name === name);
    }
    return box;
  }

  // The codec name and setup data the decoder wants, from the sample description.
  function codecOf(view, stsd) {
    const entry = boxes(view, stsd.start + 8, stsd.end)[0];
    if (!entry) return null;
    const inner = { start: entry.start + 78, end: entry.end }, bytes = box => new Uint8Array(view.buffer, box.start, box.end - box.start);
    const hex = v => v.toString(16).padStart(2, '0');
    const avc = find(view, inner, 'avcC'), hevc = find(view, inner, 'hvcC');
    if (avc) {
      const c = bytes(avc);
      return { codec: 'avc1.' + hex(c[1]) + hex(c[2]) + hex(c[3]), description: c.slice() };
    }
    if (hevc) {
      const c = bytes(hevc);
      let flags = view.getUint32(hevc.start + 2), reversed = 0;
      for (let i = 0; i < 32; i++, flags >>>= 1) reversed = (reversed << 1 | flags & 1) >>> 0;
      let limits = Array.from(c.subarray(6, 12), hex);
      while (limits.length && limits[limits.length - 1] === '00') limits.pop();
      return {
        codec: ['hvc1', ['', 'A', 'B', 'C'][c[1] >> 6] + (c[1] & 31), reversed.toString(16), (c[1] & 32 ? 'H' : 'L') + c[12], ...limits].join('.'),
        description: c.slice()
      };
    }
    return null;
  }

  /*
   * Returns { config, samples, duration }: config for a VideoDecoder, and for every
   * frame its offset, size, time (microseconds) and whether it stands on its own.
   * Null if the file is of another kind, in which case the browser has to play it.
   */
  async function openMovie(file) {
    let moov = null;
    for (let at = 0; at + 16 <= file.size && !moov;) {
      const head = await readPart(file, at, 16);
      let size = head.getUint32(0);
      if (size === 1) size = Number(head.getBigUint64(8));
      if (size === 0) size = file.size - at;
      if (size < 8 || !/^[\w ]{4}$/.test(nameAt(head, 4))) return null;
      if (nameAt(head, 4) === 'moov') moov = { at, size };
      at += size;
    }
    if (!moov || moov.size > 2e8) return null;
    const view = await readPart(file, moov.at, moov.size), top = boxes(view, 0, view.byteLength)[0];

    for (const track of boxes(view, top.start, top.end).filter(b => b.name === 'trak')) {
      const media = find(view, track, 'mdia'), handler = find(view, media, 'hdlr'), header = find(view, media, 'mdhd');
      if (!handler || !header || nameAt(view, handler.start + 8) !== 'vide') continue;
      const table = find(view, media, 'minf', 'stbl'), part = name => find(view, table, name);
      const stsd = part('stsd'), stts = part('stts'), stsc = part('stsc'), stsz = part('stsz'), stss = part('stss'), ctts = part('ctts');
      const stco = part('stco'), co64 = part('co64');
      const config = stsd && codecOf(view, stsd);
      if (!config || !stts || !stsc || !stsz || !(stco || co64)) return null;
      const u32 = at => view.getUint32(at), scale = u32(header.start + (view.getUint8(header.start) ? 20 : 12));

      const count = u32(stsz.start + 8), same = u32(stsz.start + 4), samples = [];
      if (!count) return null; // the frames are listed elsewhere (a "fragmented" file)
      if (count > 5e6 || !same && count * 4 > stsz.end - stsz.start) return null; // the list is damaged
      for (let i = 0; i < count; i++) samples.push({ offset: 0, size: same || u32(stsz.start + 12 + i * 4), time: 0, key: !stss });
      for (let i = 0; stss && i < u32(stss.start + 4); i++) samples[u32(stss.start + 8 + i * 4) - 1].key = true;

      for (let i = 0, n = 0, time = 0; i < u32(stts.start + 4); i++) {
        for (let k = u32(stts.start + 8 + i * 8); k > 0 && n < count; k--, n++) {
          samples[n].time = time;
          time += u32(stts.start + 12 + i * 8);
        }
      }
      for (let i = 0, n = 0; ctts && i < u32(ctts.start + 4); i++) {
        for (let k = u32(ctts.start + 8 + i * 8); k > 0 && n < count; k--, n++) samples[n].time += view.getInt32(ctts.start + 12 + i * 8);
      }
      for (const s of samples) s.time = Math.round(s.time / scale * 1e6);

      const chunks = u32((stco || co64).start + 4), runs = u32(stsc.start + 4);
      for (let chunk = 1, run = 0, n = 0; chunk <= chunks && n < count; chunk++) {
        while (run + 1 < runs && u32(stsc.start + 8 + (run + 1) * 12) <= chunk) run++;
        let offset = stco ? u32(stco.start + 4 + chunk * 4) : Number(view.getBigUint64(co64.start + chunk * 8));
        for (let k = u32(stsc.start + 12 + run * 12); k > 0 && n < count; k--, n++) {
          samples[n].offset = offset;
          offset += samples[n].size;
        }
      }
      return { config, samples };
    }
    return null;
  }

  // Reads frames from the file, several megabytes at a time.
  function sampleReader(file) {
    let start = 0, bytes = new Uint8Array(0);
    return async sample => {
      if (sample.offset < start || sample.offset + sample.size > start + bytes.length) {
        start = sample.offset;
        bytes = new Uint8Array(await file.slice(start, start + Math.max(sample.size, 1 << 23)).arrayBuffer());
      }
      return bytes.subarray(sample.offset - start, sample.offset - start + sample.size);
    };
  }

  SQ.openMovie = openMovie;
  SQ.sampleReader = sampleReader;
})(typeof self !== 'undefined' ? self : globalThis);

/*
 * Where pictures come from: image files, cameras, and videos frame by frame.
 *
 * A picture is { data, width, height } with one gray byte per pixel. Files give out items
 * { picture, time, draw }. draw(context, x, y, width, height) shows the original, and works
 * only until the next item is asked for. time runs from 0 to 1, or is null if unknown.
 */
(function (root) {
  'use strict';
  const SQ = root.SQ = root.SQ || {};

  const LARGEST = 4096; // pixels on the long side. Bigger photos are scaled down.
  const SPACING = 28000; // microseconds between frames used, about 35 per second

  // Some browsers hide pictures from pages, for example Tor Browser and LibreWolf. They return
  // noise instead, and without this check it would look as if there were no codes.
  function checkCanvas() {
    const context = document.createElement('canvas').getContext('2d');
    context.fillStyle = '#fff';
    context.fillRect(0, 0, 8, 1);
    const { data } = context.getImageData(0, 0, 16, 1);
    for (let i = 0; i < 16; i++) {
      if (Math.abs(data[i * 4] - (i < 8 ? 255 : 0)) > 60) throw new Error('This browser hides the content of pictures from pages, so no code can be read. Allow it for this page in the address bar, or use another browser.');
    }
  }

  let canvas = null;
  // The slow way that always works: draws the source, then looks at the pixels.
  function capture(source, width, height) {
    const scale = Math.min(1, LARGEST / Math.max(width, height));
    width = Math.max(1, Math.round(width * scale));
    height = Math.max(1, Math.round(height * scale));
    if (!canvas) {
      checkCanvas();
      canvas = document.createElement('canvas');
    }
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const context = canvas.getContext('2d', { willReadFrequently: true });
    context.imageSmoothingQuality = 'high';
    context.fillStyle = '#fff'; // behind transparent images
    context.fillRect(0, 0, width, height);
    context.drawImage(source, 0, 0, width, height);
    return SQ.toGray(context.getImageData(0, 0, width, height));
  }

  async function* imagePictures(file) {
    let bitmap;
    try {
      bitmap = await createImageBitmap(file);
    } catch {
      throw new Error(/hei[cf]/i.test(file.type + file.name)
        ? 'This browser cannot open HEIC photos. Use Safari, or convert the photo to JPEG.'
        : 'This browser cannot open this file.');
    }
    try {
      yield { picture: capture(bitmap, bitmap.width, bitmap.height), time: 0, draw: (context, ...place) => context.drawImage(bitmap, ...place) };
    } finally {
      bitmap.close();
    }
  }

  // The brightness part of a video frame, if possible without a detour through RGB.
  async function captureFrame(frame) {
    if (/^(I420A?|I422|I444|NV12)$/.test(frame.format)) {
      try {
        const { width, height } = frame.visibleRect || { width: frame.codedWidth, height: frame.codedHeight };
        const bytes = new Uint8Array(frame.allocationSize()), [plane] = await frame.copyTo(bytes), data = new Uint8Array(width * height);
        for (let y = 0; y < height; y++) data.set(bytes.subarray(plane.offset + y * plane.stride, plane.offset + y * plane.stride + width), y * width);
        return { data, width, height };
      } catch {
        // Not every browser can do this with every frame.
      }
    }
    return capture(frame, frame.displayWidth, frame.displayHeight);
  }

  // What a playing <video> shows right now.
  async function captureVideo(video) {
    if (root.VideoFrame) {
      let frame = null;
      try {
        frame = new VideoFrame(video);
        return await captureFrame(frame);
      } catch {
        // Not every browser can do this with every video.
      } finally {
        if (frame) frame.close();
      }
    }
    return capture(video, video.videoWidth, video.videoHeight);
  }

  // Waits for a promise, but not forever: with films they cannot play, some browsers just fall
  // silent. The time while the page is hidden does not count, because then they may pause.
  async function unlessSilent(promise) {
    let timer, seconds = 30;
    const silence = new Promise((resolve, reject) => {
      timer = setInterval(() => {
        if (!document.hidden && !seconds--) reject(new Error('This browser does not get any further with this video. Try another browser, or film again.'));
      }, 1000);
    });
    try {
      return await Promise.race([promise, silence]);
    } finally {
      clearInterval(timer);
    }
  }

  const HEVC = 'This film is in the HEVC format, which this browser cannot play. Open it on the phone that made it, or in another browser. Or film again in H.264: on an iPhone choose Settings, Camera, Formats, Most Compatible; on other phones turn off HEVC in the camera app.';
  const CANNOT_PLAY = {
    hvc1: HEVC,
    hev1: HEVC,
    avc1: 'This browser cannot play this H.264 film, or the file is damaged. Try another browser, for example Chrome. On Linux, Firefox needs the package "ffmpeg" for such films.'
  };

  // The frames of a video. The next one is only prepared once the caller asks for it, so
  // memory use stays flat however long the video is.
  async function* moviePictures(file) {
    let movie = null, problem = 'This browser cannot open this file. If it is a video, try another browser or convert it to MP4 (H.264).';
    try {
      movie = await SQ.openMovie(file);
      if (movie) {
        problem = CANNOT_PLAY[movie.config.codec.slice(0, 4)] || problem;
        if (!root.VideoDecoder || !(await VideoDecoder.isConfigSupported(movie.config)).supported) movie = null;
      }
    } catch {
      movie = null;
    }
    let done = 0;
    if (movie) {
      try {
        for await (const item of decodedPictures(file, movie)) {
          done = item.time;
          yield item;
        }
        return;
      } catch (error) {
        console.warn('Direct decoding failed, playing the video instead:', error);
      }
    }
    yield* playedPictures(file, done, problem);
  }

  async function* decodedPictures(file, { config, samples }) {
    const frames = [], read = SQ.sampleReader(file), last = samples.reduce((t, s) => Math.max(t, s.time), 1);
    let failure = null, finished = false, wake = () => {};
    const decoder = new VideoDecoder({
      output: frame => { frames.push(frame); wake(); },
      error: error => { failure = error; wake(); }
    });
    decoder.ondequeue = () => wake();
    decoder.configure(config);
    try {
      let next = samples.findIndex(s => s.key), previous = -Infinity;
      if (next < 0) throw new Error('The video has no starting point');
      while (!failure) {
        if (frames.length) {
          const frame = frames.shift();
          try {
            if (frame.timestamp - previous < SPACING && frame.timestamp >= previous) continue;
            previous = frame.timestamp;
            yield {
              picture: await captureFrame(frame), time: Math.min(1, frame.timestamp / last),
              draw: (context, ...place) => context.drawImage(frame, ...place)
            };
          } finally {
            frame.close(); // the decoder has few of these and stalls without them
          }
        } else if (next < samples.length && decoder.decodeQueueSize < 12) {
          const sample = samples[next++], data = await read(sample);
          decoder.decode(new EncodedVideoChunk({ type: sample.key ? 'key' : 'delta', timestamp: sample.time, data }));
          if (next === samples.length) decoder.flush().then(() => { finished = true; wake(); }, error => { failure = failure || error; wake(); });
        } else if (finished) {
          return;
        } else {
          await unlessSilent(new Promise(resolve => { wake = resolve; }));
        }
      }
      throw failure;
    } finally {
      frames.forEach(frame => frame.close());
      if (decoder.state !== 'closed') decoder.close();
    }
  }

  // The slow way, for every other kind of video: play it and look at each frame.
  async function* playedPictures(file, from, problem) {
    const video = document.createElement('video'), url = URL.createObjectURL(file);
    let seen = from > 0;
    // Until this event, or until the video breaks. Then the event never comes.
    const until = event => unlessSilent(new Promise(resolve => { video['on' + event] = video.onerror = resolve; })).catch(() => {});
    try {
      video.muted = true;
      video.playsInline = true;
      video.src = url;
      await until('loadedmetadata');
      if (!video.videoWidth) throw new Error(problem); // some browsers then play just the sound
      const length = Number.isFinite(video.duration) ? video.duration : 0;
      if (from && length) {
        video.currentTime = from * length;
        await until('seeked');
      }
      for (;;) {
        // Firefox knows the size even of films that it cannot play, and gives up later.
        if (video.error) throw new Error(seen ? 'The video stopped playing halfway. The file may be damaged.' : problem);
        if (video.readyState > 1) { // phones have no picture before the video is played
          seen = true;
          yield {
            picture: await captureVideo(video), time: length ? Math.min(1, video.currentTime / length) : null,
            draw: (context, ...place) => context.drawImage(video, ...place)
          };
        }
        if (video.ended) return;
        await advance(video);
      }
    } finally {
      video.removeAttribute('src');
      video.load();
      URL.revokeObjectURL(url);
    }
  }

  // Lets a video run until the next frame is on, and holds it there. While the page is hidden,
  // browsers show it no frames but let the video run on, so it has to wait.
  async function advance(video) {
    let run;
    const refused = new Promise((resolve, reject) => {
      run = () => {
        if (document.hidden) video.pause();
        else video.play().catch(error => {
          if (error.name === 'NotAllowedError') reject(new Error('This browser does not let the page play the video. Allow it in the settings of the browser, or on an iPhone turn off Low Power Mode. Then open the file again.'));
        });
      };
    });
    const frame = nextFrame(video);
    document.addEventListener('visibilitychange', run);
    run();
    try {
      await unlessSilent(Promise.race([frame, refused]));
    } finally {
      document.removeEventListener('visibilitychange', run);
      video.pause();
    }
  }

  // Resolves to true at the next new frame, or to false when the video is over.
  function nextFrame(video) {
    return new Promise(resolve => {
      const time = video.currentTime;
      if (video.error) resolve(false);
      video.onended = video.onerror = () => resolve(false);
      if (video.requestVideoFrameCallback) {
        video.requestVideoFrameCallback(() => resolve(true));
      } else {
        const look = () => video.currentTime > time + 0.02 ? resolve(true) : requestAnimationFrame(look);
        requestAnimationFrame(look);
      }
    });
  }

  // Whether livePictures keeps going while the page is covered by another window.
  const readsHidden = !!root.MediaStreamTrackProcessor;

  // What a camera or a shared window shows, always the latest picture. `video` plays the
  // stream, for browsers that do not give out its frames any other way.
  async function* livePictures(stream, video) {
    if (!readsHidden) {
      while (await nextFrame(video)) yield await captureVideo(video);
      return;
    }
    const frames = new MediaStreamTrackProcessor({ track: stream.getVideoTracks()[0] }).readable.getReader();
    try {
      for (let next; !(next = await frames.read()).done;) {
        const picture = await captureFrame(next.value);
        next.value.close(); // at once, because a camera has only a few of these
        yield picture;
      }
    } finally {
      frames.cancel().catch(() => {});
    }
  }

  Object.assign(SQ, { imagePictures, moviePictures, livePictures, readsHidden });
})(typeof self !== 'undefined' ? self : globalThis);

/*
 * Reads the codes in pictures on several processor cores at once.
 */
(function (root) {
  'use strict';
  const SQ = root.SQ = root.SQ || {};

  // ---- One picture (runs in a worker) ----

  // One byte per pixel, from four in RGBA order.
  function toGray({ data, width, height }) {
    if (data.length === width * height) return { data, width, height };
    const gray = new Uint8Array(width * height);
    for (let i = 0, p = 0; i < gray.length; i++, p += 4) gray[i] = data[p] * 77 + data[p + 1] * 150 + data[p + 2] * 29 >> 8;
    return { data: gray, width, height };
  }

  /*
   * Returns a list of { corners, frame, foreign }. frame is what parseFrame gives, or
   * null for a code that could not be read. foreign means it is some other QR code.
   */
  function readPicture(picture) {
    const gray = toGray(picture);
    let foreign = false;
    const options = {
      accept(text) {
        if (SQ.parseFrame(text)) return true;
        if (!text.startsWith('SQ2:')) foreign = true;
        return false;
      },
      enough: texts => isWholeScreen(texts.map(SQ.parseFrame))
    };
    let codes = SQ.qrDecode(gray, options);
    if (codes.length && codes[0].text === null && !foreign) {
      const mirrored = SQ.qrDecodeMirrored(gray, options);
      if (mirrored.length && mirrored[0].text !== null) codes = mirrored;
    }
    return codes.map(({ text, corners }) => ({ corners, frame: text && SQ.parseFrame(text), foreign: !text && foreign }));
  }

  // One odd picture must not stop the rest.
  function readSafely(picture) {
    try {
      return readPicture(picture);
    } catch (error) {
      console.error(error);
      return [];
    }
  }

  function runWorker() {
    root.onmessage = event => root.postMessage(readSafely(event.data));
  }

  // ---- Screens ----

  // The same for all codes that were on the screen together.
  const screenOf = frame => [frame.id, frame.total, frame.places, frame.screen].join('/');

  // True if these codes include everything there was on some screen.
  function isWholeScreen(frames) {
    const places = new Map();
    return frames.some(frame => {
      const screen = screenOf(frame);
      if (!places.has(screen)) places.set(screen, new Set());
      return places.get(screen).add(frame.place).size === frame.places;
    });
  }

  // Follows a live picture and tells when all codes on the screen in view were read,
  // even if it took several pictures to get them all.
  class ScreenWatch {
    constructor() {
      this.codes = new Map(); // place -> code, for the screen in view
    }

    see(frames) {
      const fresh = frames.find(frame => screenOf(frame) !== this.screen);
      if (fresh) {
        this.screen = screenOf(fresh);
        this.places = fresh.places;
        this.codes.clear();
      }
      for (const frame of frames) if (screenOf(frame) === this.screen) this.codes.set(frame.place, frame);
    }

    get whole() {
      return this.codes.size > 0 && this.codes.size === this.places;
    }
  }

  // ---- A pool of workers ----

  // The source text of the script this file is part of, for the workers to run as well.
  const script = root.document && document.currentScript;
  const library = script && (script.src ? `importScripts(${JSON.stringify(script.src)});` : script.textContent);

  class Readers {
    constructor(count) {
      this.count = count;
      this.waiting = []; // { picture, resolve }
      this.idle = [];
      this.workers = [];
      try {
        if (!library) throw new Error('The source text for the workers is not available');
        const url = URL.createObjectURL(new Blob([library, '\nSQ.runWorker();'], { type: 'text/javascript' }));
        while (this.workers.length < count) this.hire(new Worker(url));
      } catch (error) {
        this.workAlone(error);
      }
    }

    hire(worker) {
      worker.onmessage = ({ data }) => {
        const { resolve } = worker.job;
        worker.job = null;
        this.idle.push(worker);
        this.assign();
        resolve(data);
      };
      worker.onerror = event => this.workAlone(event.message);
      this.workers.push(worker);
      this.idle.push(worker);
    }

    // Without workers everything is read right here. Slower, and the page may stutter.
    workAlone(reason) {
      console.warn('Reading without workers:', reason);
      const jobs = this.workers.map(worker => worker.job).filter(Boolean);
      for (const worker of this.workers) worker.onmessage = worker.onerror = null;
      this.workers = [];
      this.idle = [];
      this.count = 1;
      const here = { postMessage: picture => setTimeout(() => here.onmessage({ data: readSafely(picture) })) };
      this.hire(here);
      this.waiting.unshift(...jobs);
      this.assign();
    }

    read(picture) {
      return new Promise(resolve => {
        this.waiting.push({ picture, resolve });
        this.assign();
      });
    }

    assign() {
      while (this.idle.length && this.waiting.length) {
        const worker = this.idle.pop();
        worker.job = this.waiting.shift();
        worker.postMessage(worker.job.picture);
      }
    }
  }

  // ---- Recordings ----

  // The screen that a picture shows completely, or null.
  function wholeScreen(codes) {
    const frames = codes.map(code => code.frame).filter(Boolean), { frame } = codes.find(c => c.frame) || {};
    if (!frame) return null;
    const same = frames.filter(f => screenOf(f) === screenOf(frame)), numbers = same.map(f => f.number);
    return isWholeScreen(same) ? { name: screenOf(frame), index: frame.screen, first: Math.min(...numbers), last: Math.max(...numbers) } : null;
  }

  // True if two complete screens are the same one, or if b was shown right after a.
  function nothingBetween(a, b) {
    return a.name === b.name && a.first === b.first ||
           (b.index - a.index + 36) % 36 === 1 && b.first === a.last + 1;
  }

  /*
   * Reads the pictures of a recording. Each screen of codes is in several of them, so most
   * are not needed: pictures are read far apart at first, and those between two complete
   * screens that belong next to each other are skipped. All others are read.
   *
   * An item is { picture, ... }. `found(codes, item)` is called for each one that is read.
   */
  class RecordingReader {
    constructor(readers, found) {
      this.readers = readers;
      this.found = found;
      this.items = []; // in order: waiting, being read, or read and complete
      this.tried = []; // the order numbers of pictures that are being or have been read
      this.order = 0;
      this.most = readers.count * 3 + 1;
      this.wake = () => {};
    }

    // Takes the next picture. Resolves when it is time for another.
    async offer(item) {
      this.items.push(Object.assign(item, { order: this.order++, begun: false, screen: null }));
      this.work();
      while (this.items.length >= this.most) await this.progress();
    }

    async finish() {
      this.ended = true;
      this.work();
      while (this.items.some(item => !item.screen)) await this.progress();
    }

    progress() {
      return new Promise(resolve => { this.wake = resolve; });
    }

    // The waiting picture that is farthest from all others that were tried.
    next() {
      let best = null, farthest = 0;
      for (const item of this.items) {
        if (item.begun) continue;
        const distance = Math.min(99, ...this.tried.map(order => Math.abs(order - item.order)));
        if (distance > farthest) { farthest = distance; best = item; }
      }
      // While there are more to come, those nearby may well turn out not to be needed.
      return farthest >= 3 || this.ended || this.items.length >= this.most ? best : null;
    }

    work() {
      for (let item; this.readers.idle.length && (item = this.next());) this.read(item);
    }

    async read(item) {
      item.begun = true;
      this.tried.push(item.order);
      const codes = await this.readers.read(item.picture);
      item.screen = wholeScreen(codes);
      if (item.screen) this.skip();
      else this.items.splice(this.items.indexOf(item), 1);
      this.tried = this.tried.filter(order => this.items.length && order > this.items[0].order - 3);
      this.found(codes, item);
      this.work();
      this.wake();
    }

    // Drops the pictures that cannot show anything new.
    skip() {
      const keep = [];
      let last = -1; // where in `keep` the last complete screen is
      for (const item of this.items) {
        if (item.screen) {
          if (last >= 0 && nothingBetween(keep[last].screen, item.screen)) {
            keep.splice(last + 1, Infinity, ...keep.slice(last + 1).filter(other => other.begun));
          }
          // Only the latest complete screen matters for what follows it.
          if (last === keep.length - 1 && last >= 0) keep.pop();
          last = keep.length;
        }
        keep.push(item);
      }
      this.items = keep;
    }
  }

  // ---- Live pictures ----

  const ACROSS = 96, DOWN = 54;

  /*
   * Remembers what the last complete screen looked like, so that a live picture need not
   * be read over and over while the same screen stays on.
   */
  class Familiar {
    // The brightness of a picture at a grid of points.
    look({ data, width, height }) {
      const out = new Uint8Array(ACROSS * DOWN);
      for (let y = 0, o = 0; y < DOWN; y++) {
        const row = ((y + 0.5) * height / DOWN | 0) * width;
        for (let x = 0; x < ACROSS; x++) out[o++] = data[row + ((x + 0.5) * width / ACROSS | 0)];
      }
      return out;
    }

    // `codes` were read in this picture, and they are all there was on the screen.
    learn(picture, codes) {
      this.print = this.look(picture);
      const sorted = Uint8Array.from(this.print).sort(), contrast = sorted[sorted.length * 0.95 | 0] - sorted[sorted.length * 0.05 | 0];
      this.limit = Math.max(12, contrast / 4);
      // For every code, the points of the grid that lie in it.
      this.areas = codes.map(({ corners }) => {
        const area = [];
        for (let i = 0; i < this.print.length; i++) {
          const x = (i % ACROSS + 0.5) * picture.width / ACROSS, y = (Math.floor(i / ACROSS) + 0.5) * picture.height / DOWN;
          if (SQ.qrParts.inside({ x, y }, corners)) area.push(i);
        }
        return area;
      });
    }

    // In every code, no more than a fifth of the points may have changed. Going on to the
    // next screen changes nearly half of them.
    knows(picture) {
      if (!this.print) return false;
      const print = this.look(picture);
      return this.areas.every(area => {
        let changed = 0;
        for (const i of area) if (Math.abs(print[i] - this.print[i]) > this.limit) changed++;
        return area.length > 20 && changed <= area.length * 0.2;
      });
    }
  }

  Object.assign(SQ, { toGray, readPicture, runWorker, Readers, ScreenWatch, RecordingReader, Familiar, wholeScreen });
})(typeof self !== 'undefined' ? self : globalThis);

/*
 * The reader's user interface.
 *
 *   SQ.mountReader(element)   shows the whole reader inside an element
 */
(function (root) {
  'use strict';
  const SQ = root.SQ = root.SQ || {};

  const COLOURS = ['#dbe3ef', '#0b3b84', '#8fa9d0', '#e4002b']; // for Incoming.states()
  const GREEN = '#00d26a', AMBER = '#ffb81c'; // outlines around codes, on top of the picture

  const PAGE = `
    <div class="qrr-name"><span class="qrr-mark"><i></i></span>QR reader</div>
    <div class="qrr-desk">
      <section>
        <div class="qrr-view" data-id="view">
          <canvas data-id="picture" hidden></canvas>
          <div class="qrr-flash" data-id="flash"></div>
          <div class="qrr-invite" data-id="invite">
            <h1>Turn QR codes back into a file</h1>
            <p>Point a camera at the QR maker's screen, or <span class="qrr-mouse">drop a recording of it here</span><span class="qrr-touch">open a recording of it</span>. Videos, photos and screenshots all work.
              Everything stays on this device.</p>
            <div class="qrr-row">
              <button type="button" class="qrr-main" data-id="camera">Start camera</button>
              <button type="button" data-id="open">Open files</button>
              <button type="button" data-id="window">Watch a window</button>
            </div>
          </div>
        </div>
        <p class="qrr-say" data-id="say" role="status"></p>
        <div class="qrr-row qrr-tools" data-id="tools" hidden>
          <button type="button" data-id="stop">Stop</button>
          <button type="button" data-id="more">Open files</button>
          <label data-id="cameras-label">Camera <select data-id="cameras"></select></label>
          <label data-id="sound-label"><input type="checkbox" data-id="sound" checked> Beep</label>
        </div>
        <input type="file" data-id="files" multiple hidden accept="video/*,image/*,.mkv,.mov,.txt,.csv" aria-label="Files">
        <p class="qrr-bad" data-id="trouble" role="alert" hidden></p>
        <ul class="qrr-files" data-id="list"></ul>
        <details>
          <summary>Paste text from another scanner app</summary>
          <textarea data-id="text" aria-label="Scanned text" placeholder="SQ2:1/240:12:&hellip;" spellcheck="false"></textarea>
          <button type="button" class="qrr-small" data-id="use">Use this text</button>
        </details>
      </section>
      <section data-id="cards"><p class="qrr-note" data-id="empty">Files appear here as soon as the first of their codes is read.</p></section>
    </div>`;

  const CARD = `
    <h2 data-id="name"></h2>
    <div class="qrr-bar"><i data-id="done"></i></div>
    <p data-id="progress"></p>
    <form data-id="form" hidden>
      <label>Password</label>
      <div class="qrr-row"><input type="password" data-id="password" autocomplete="off" aria-label="Password"><button>Unlock</button></div>
      <p class="qrr-note" data-id="locked"></p>
    </form>
    <p class="qrr-bad" data-id="problem" role="alert" hidden></p>
    <div data-id="unfinished">
      <canvas class="qrr-map" data-id="map" role="img" aria-label="Which codes have been read"></canvas>
      <p class="qrr-key" data-id="key"></p>
      <div data-id="wanted">
        <p data-id="need"></p>
        <p class="qrr-list" data-id="missing"></p>
        <p class="qrr-note">Type these numbers into "Show only" on the QR maker to see just these codes again.</p>
      </div>
      <details><summary>The QR maker was closed?</summary>
        <p class="qrr-note">Choose "Continue an earlier transfer" there, pick the same file and password, and enter this resume code:</p>
        <p class="qrr-code" data-id="resume"></p></details>
    </div>
    <div class="qrr-row"><button type="button" class="qrr-main" data-id="save" hidden>Save file</button>
      <button type="button" class="qrr-small" data-id="remove">Remove</button></div>`;

  const KEY = [[1, 'read'], [2, 'not needed'], [3, 'missed'], [0, 'not seen yet']]
    .map(([state, text]) => `<span><i style="background:${COLOURS[state]}"></i>${text}</span>`).join('');

  const count = (n, thing) => `${n.toLocaleString('en')} ${thing}${n === 1 ? '' : 's'}`;

  function fileSize(bytes) {
    if (bytes < 1000) return count(bytes, 'byte');
    const units = ['KB', 'MB', 'GB', 'TB'];
    let i = -1;
    do { bytes /= 1000; i++; } while (bytes >= 999.5 && i < 3);
    return (bytes < 10 ? bytes.toFixed(1) : Math.round(bytes)) + ' ' + units[i];
  }

  // Most systems cannot store names of more than 255 bytes, and browsers add a few while saving.
  function shortName(name) {
    const [ending] = /\.[^.]{1,15}$/.exec(name) || [''], letters = [...name.slice(0, name.length - ending.length)].slice(0, 200);
    while (SQ.utf8Encode(letters.join('') + ending).length > 200) letters.pop();
    return letters.join('') + ending;
  }

  // Programs on Windows, for example PowerShell, may save text as UTF-16. It starts with a mark of two bytes.
  async function readText(file) {
    const bytes = new Uint8Array(await new Response(file).arrayBuffer()), mark = bytes[0] << 8 | bytes[1];
    return new TextDecoder(mark === 0xfffe ? 'utf-16le' : mark === 0xfeff ? 'utf-16be' : 'utf-8').decode(bytes);
  }

  // Gives a finished file to the browser. Resolves to false if it was not saved after all.
  // The apps for phones put their own way here, because only browsers have downloads.
  SQ.saveFile = async (file, name) => {
    // On the home screen of an iPhone there are no downloads either, but there is a share sheet.
    if (navigator.standalone && navigator.canShare) {
      const files = [new File([file], name, { type: file.type })];
      try {
        if (navigator.canShare({ files })) {
          await navigator.share({ files });
          return true;
        }
      } catch (error) {
        if (error.name === 'AbortError') return false;
      }
    }
    const link = document.createElement('a'), url = URL.createObjectURL(file);
    link.href = url;
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
    return true;
  };

  let saving = null; // the file being saved. The apps can only deal with one at a time.

  function build(element, markup) {
    element.innerHTML = markup;
    const ui = {};
    for (const part of element.querySelectorAll('[data-id]')) ui[part.dataset.id] = part;
    return ui;
  }
  function tell(element, text) {
    if (element.textContent !== text) element.textContent = text;
    element.hidden = !text;
  }

  // ---- One file on its way in ----

  class Card {
    constructor(incoming, store, removed) {
      Object.assign(this, { incoming, store, password: '', about: null, file: null, locked: false, busy: false });
      this.element = document.createElement('article');
      this.element.className = 'qrr-card';
      const ui = this.ui = build(this.element, CARD);
      ui.key.innerHTML = KEY;
      ui.resume.textContent = SQ.resumeCode(incoming.id, incoming.chunkSize, incoming.spare);
      ui.form.onsubmit = event => {
        event.preventDefault();
        this.password = ui.password.value;
        this.locked = false;
        this.update();
      };
      ui.save.onclick = () => this.save();
      ui.remove.onclick = () => {
        // Received data cannot be brought back, so ask before throwing it away.
        if (this.file && this.saved || ui.remove.dataset.sure) {
          this.gone = true;
          removed(this);
        } else {
          ui.remove.dataset.sure = 'yes';
          ui.remove.textContent = 'Really remove?';
          setTimeout(() => {
            delete ui.remove.dataset.sure;
            ui.remove.textContent = 'Remove';
          }, 4000);
        }
      };
      ui.map.onpointermove = ui.map.onpointerdown = event => this.explain(event);
      ui.map.onpointerleave = () => { ui.key.innerHTML = KEY; };
      this.update();
    }

    get name() {
      if (!this.about) return this.locked ? 'Encrypted file' : 'Incoming file';
      // Only a plain file name, whatever the other side made of it.
      const name = this.about.name.replace(/[\0-\x1f\x7f\u202a-\u202e\u2066-\u2069]/g, '').split(/[\\/]/).pop();
      return /[^.\s]/.test(name) ? shortName(name) : 'file';
    }

    // Shows how things stand, and does the next step if everything for it is there.
    update() {
      if (this.gone) return;
      this.advance();
      const { ui, incoming, about } = this, short = incoming.shortfall();
      tell(ui.name, this.name + (about ? ` (${fileSize(about.size)})` : ''));
      this.element.classList.toggle('qrr-done', !!this.file);
      ui.form.hidden = !this.locked;
      ui.unfinished.hidden = incoming.complete;
      ui.save.hidden = !this.file;
      ui.done.style.width = (this.checking === undefined ? incoming.fraction : this.checking) * 100 + '%';
      tell(ui.progress, this.file ? 'Complete. Every byte was checked.'
        : this.checking !== undefined ? 'Checking the file'
        : incoming.complete ? 'All codes are in'
        : `${incoming.count.toLocaleString('en')} of ${count(incoming.total, 'code')} read`);
      if (!incoming.complete) {
        const missing = incoming.missing(12);
        tell(ui.missing, SQ.formatRanges(missing));
        tell(ui.need, short === missing.reduce((n, [from, to]) => n + to - from + 1, 0) ? 'Still needed' : `Still needed: at least ${short.toLocaleString('en')} of these`);
        this.drawMap();
      }
    }

    async advance() {
      const { incoming } = this;
      if (this.busy || this.file || this.locked || this.failed || !(this.about ? incoming.complete : incoming.ready[0])) return;
      this.busy = true;
      try {
        if (!this.about) {
          const progress = part => tell(this.ui.locked, part < 1 ? 'Turning the password into a key' : '');
          this.about = await SQ.openSealed((start, length) => incoming.read(start, length), incoming.id, this.password, progress);
        } else {
          await this.check();
        }
        tell(this.ui.problem, '');
      } catch (error) {
        if (error instanceof SQ.PasswordError) {
          this.locked = true;
          tell(this.ui.locked, error.message);
        } else if (error instanceof SQ.DamagedError) {
          incoming.discard(error.start, error.end);
          this.about = null;
          tell(this.ui.problem, 'Some of the codes arrived damaged and are needed again.');
        } else {
          this.failed = true;
          tell(this.ui.problem, error.message);
        }
      }
      this.checking = undefined;
      this.busy = false;
      this.update();
    }

    // Puts the file together and compares it with the checksum from the other side.
    async check() {
      const large = []; // blobs of a few megabytes, which the browser may keep on disk
      let small = [], held = 0, done = 0, rested = performance.now();
      this.checking = 0;
      for await (const block of this.about.blocks()) {
        small.push(block);
        held += block.length;
        done += block.length;
        if (held > 8e6) {
          large.push(new Blob(small));
          small = [];
          held = 0;
        }
        if (performance.now() - rested > 40) {
          this.checking = done / this.about.size;
          this.ui.done.style.width = this.checking * 100 + '%';
          await new Promise(SQ.soon); // lets the page redraw
          rested = performance.now();
        }
      }
      this.file = new Blob([...large, ...small], { type: 'application/octet-stream' });
    }

    async save() {
      const button = this.ui.save;
      button.disabled = true;
      button.textContent = 'Saving';
      while (saving) await saving;
      saving = SQ.saveFile(this.file, this.name).catch(error => console.error(error));
      if (await saving) this.saved = true;
      saving = null;
      button.textContent = 'Save file';
      button.disabled = false;
    }

    // One tile for every code, with its number if there is room. If there are very many,
    // one tile stands for several codes.
    drawMap() {
      const canvas = this.ui.map, { total } = this.incoming, states = this.incoming.states();
      const width = canvas.clientWidth, ratio = root.devicePixelRatio || 1;
      if (!width) return;
      const named = total <= 200, across = named ? 36 : Math.max(6, Math.min(14, Math.floor(Math.sqrt(width * 170 / total)))), down = named ? 24 : across;
      const columns = Math.floor(width / across), each = Math.ceil(total / (columns * Math.floor(170 / down))) || 1, step = named ? 1 : each;
      const rows = Math.ceil(total / step / columns);
      this.grid = { across, down, columns, step, states };
      canvas.width = width * ratio;
      canvas.height = rows * down * ratio;
      canvas.style.height = rows * down + 'px';
      const context = canvas.getContext('2d');
      context.scale(ratio, ratio);
      context.textAlign = 'center';
      context.textBaseline = 'middle';
      context.font = '600 13px Bahnschrift, "DIN Alternate", Arial, sans-serif';
      for (let i = 0; i * step < total; i++) {
        const tally = [0, 0, 0, 0], x = i % columns * across, y = Math.floor(i / columns) * down;
        for (let n = i * step + 1; n <= Math.min(total, (i + 1) * step); n++) tally[states[n]]++;
        const state = tally[3] ? 3 : tally[0] ? 0 : tally[1] ? 1 : 2;
        context.fillStyle = COLOURS[state];
        context.fillRect(x, y, across - (across > 8 ? 2 : 1), down - (down > 8 ? 2 : 1));
        if (state === 0 && tally[1]) { // partly there
          context.globalAlpha = tally[1] / step;
          context.fillStyle = COLOURS[1];
          context.fillRect(x, y, across - (across > 8 ? 2 : 1), down - (down > 8 ? 2 : 1));
          context.globalAlpha = 1;
        }
        if (named) {
          context.fillStyle = state === 0 || state === 2 ? '#000' : '#fff';
          context.fillText(i + 1, x + across / 2 - 1, y + down / 2);
        }
      }
    }

    // Says which code the pointer is on.
    explain(event) {
      if (!this.grid) return;
      const { across, down, columns, step, states } = this.grid, column = Math.floor(event.offsetX / across);
      const from = (Math.floor(event.offsetY / down) * columns + column) * step + 1, to = Math.min(this.incoming.total, from + step - 1);
      if (column >= columns || from > this.incoming.total || from < 1) return;
      const lost = states.subarray(from, to + 1).reduce((n, s) => n + (s === 3), 0);
      this.ui.key.textContent = step === 1 ? `Code ${from}: ${['not seen yet', 'read', 'not needed', 'missed'][states[from]]}`
        : `Codes ${from} to ${to}: ${lost ? lost + ' missed' : states.subarray(from, to + 1).includes(0) ? 'not all seen yet' : 'nothing missing'}`;
    }
  }

  // ---- The page ----

  function mountReader(element) {
    const page = document.createElement('div');
    page.className = 'qrr';
    const ui = build(page, PAGE);
    // Either will do, because some phones with a pen claim to have one of the two.
    const onPhone = root.matchMedia('(pointer: coarse), (pointer: fine) and (hover: none)').matches; // the second one means a pen
    page.classList.toggle('qrr-phone', onPhone);
    element.textContent = '';
    element.appendChild(page);

    const readers = new SQ.Readers(Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 2) - 1)));
    const cards = new Map(); // transfer key -> card
    let ignored = new Set(), store = null, changed = new Set();
    let lasting = true; // false once something is only in memory

    const trouble = text => tell(ui.trouble, text);
    const say = text => tell(ui.say, text);

    // ---- Receiving ----

    const ready = (async () => {
      try {
        store = await SQ.DiskStore.open(error => {
          console.warn('Could not store what was read:', error);
          lasting = false;
          trouble('The browser has no room left to store what was read. It is kept in memory instead, so do not close this page before the file is complete and saved.');
        });
        for (const about of (await store.load()).sort((a, b) => a.started - b.started)) addCard(new SQ.Incoming(about, store));
      } catch (error) {
        console.warn('No lasting storage:', error);
        store = new SQ.MemoryStore();
        lasting = false;
        trouble('This browser does not let the page store anything, so keep it open until the file is complete and saved.');
      }
    })();

    function addCard(incoming) {
      const card = new Card(incoming, store, () => {
        cards.delete(incoming.key);
        ignored.add(incoming.key); // its codes may still be in view
        familiar = new SQ.Familiar();
        store.remove(incoming.key);
        card.element.remove();
        ui.empty.hidden = cards.size > 0;
      });
      cards.set(incoming.key, card);
      ui.cards.prepend(card.element);
      ui.empty.hidden = true;
      card.update();
      return card;
    }

    // Takes codes that were read. Returns the cards they belong to.
    function receive(frames) {
      const touched = new Set();
      for (const frame of frames) {
        const key = SQ.incomingKey(frame);
        if (ignored.has(key)) continue;
        if (!cards.has(key)) {
          addCard(SQ.Incoming.begin(frame, store));
          checkRoom(frame.total * frame.data.length);
        }
        const card = cards.get(key), before = card.incoming.complete;
        if (card.incoming.add(frame)) changed.add(card);
        if (!before && card.incoming.complete) finished(card);
        touched.add(card);
      }
      return touched;
    }

    // Whether nothing more is needed for any of these files.
    const complete = cards => [...cards].every(card => card.incoming.complete);

    // Large files take a long time to film, so warn at the start if they will not fit.
    async function checkRoom(size) {
      try {
        navigator.storage.persist(); // asks the browser not to clear them out by itself
        const { quota, usage } = await navigator.storage.estimate();
        if (size > quota - usage) trouble(`This file needs ${fileSize(size)}, but the browser only has room for ${fileSize(quota - usage)}. Free up some space on this device before you go on.`);
      } catch { /* not every browser tells */ }
    }

    function finished(card) {
      card.update();
      beep(1320, 0.25);
    }

    // Redrawing for every single code would be a waste.
    (function refresh() {
      const start = performance.now();
      for (const card of changed) card.update();
      changed.clear();
      setTimeout(refresh, Math.max(250, (performance.now() - start) * 5));
    })();

    const flush = () => { for (const card of cards.values()) card.incoming.flush(); };
    setInterval(flush, 1000);
    addEventListener('pagehide', flush);
    document.addEventListener('visibilitychange', flush);
    addEventListener('resize', () => cards.forEach(card => card.update()));

    // ---- The picture, and the light around it ----

    const context = ui.picture.getContext('2d');
    let shown = null; // the item on display
    let spot = null; // where on the canvas it is
    let shape = 0;

    function draw(item, width, height) {
      const ratio = root.devicePixelRatio || 1, w = Math.round(ui.picture.clientWidth * ratio), h = Math.round(ui.picture.clientHeight * ratio);
      if (ui.picture.width !== w || ui.picture.height !== h) Object.assign(ui.picture, { width: w, height: h });
      if (shape !== width / height) ui.view.style.setProperty('--shape', shape = width / height);
      const scale = Math.min(w / width, h / height);
      spot = { x: (w - width * scale) / 2, y: (h - height * scale) / 2, width: width * scale, height: height * scale, line: 4 * ratio };
      context.clearRect(0, 0, w, h);
      item.draw(context, spot.x, spot.y, spot.width, spot.height);
      shown = item;
    }

    // Made of thin rectangles, because stroke() wipes out the rest of the picture on some
    // versions of Android.
    function outline(codes, { width, height }) {
      const { line } = spot;
      for (const { corners, frame } of codes) {
        context.fillStyle = frame ? GREEN : AMBER;
        const points = corners.map(([x, y]) => [spot.x + x / width * spot.width, spot.y + y / height * spot.height]);
        points.forEach(([x, y], i) => {
          const [toX, toY] = points[(i + 1) % points.length], length = Math.hypot(toX - x, toY - y) || 1;
          const across = (toX - x) / length, down = (toY - y) / length;
          context.setTransform(across, down, -down, across, x, y);
          context.fillRect(-line / 2, -line / 2, length + line, line);
        });
      }
      context.setTransform(1, 0, 0, 1, 0, 0);
    }

    function viewing(on) {
      ui.invite.hidden = on;
      ui.picture.hidden = ui.tools.hidden = !on;
      ui.stop.hidden = ui['sound-label'].hidden = !live;
      ui['cameras-label'].hidden = !live || ui.cameras.options.length < 2;
      ui.view.classList.toggle('qrr-on', on);
      page.classList.toggle('qrr-watching', on);
      if (!on) light('');
    }

    const light = state => { ui.view.dataset.light = state; };

    let audio = null;
    // Safari only allows sound that was turned on while the user pressed something.
    function allowSound() {
      try {
        audio = audio || new AudioContext();
        audio.resume();
      } catch { /* silence will do */ }
    }

    function beep(pitch, seconds) {
      if (!ui.sound.checked) return;
      allowSound();
      try {
        const tone = audio.createOscillator(), volume = audio.createGain(), now = audio.currentTime;
        tone.frequency.value = pitch;
        volume.gain.setValueAtTime(0.15, now);
        volume.gain.exponentialRampToValueAtTime(0.001, now + seconds);
        tone.connect(volume).connect(audio.destination);
        tone.start(now);
        tone.stop(now + seconds);
      } catch { /* silence will do */ }
    }

    // ---- Live: a camera, or a window on this computer ----

    let live = null; // { stream, video, isCamera, silentSince }
    let turn = 0; // goes up with every start and stop, so that whatever comes too late is noticed
    let familiar = null; // the last screen that was read completely, which needs no second look

    async function start(getStream, isCamera) {
      const mine = ++turn;
      say(isCamera ? 'Waiting for the camera' : ''); // the browser may ask first, and some cameras take seconds
      release();
      trouble('');
      try {
        const stream = await getStream(), video = document.createElement('video'); // at once, or browsers refuse to share a window
        await ready;
        if (mine !== turn) {
          stream.getTracks().forEach(track => track.stop());
          return;
        }
        const session = live = { stream, video, isCamera, silentSince: performance.now() + 6000 }; // some cameras need a while at first
        if (rest()) return;
        stream.getVideoTracks()[0].onended = () => { if (live === session) stop(); };
        video.muted = true;
        video.playsInline = true;
        video.srcObject = stream;
        await video.play();
        if (mine !== turn) return;
        viewing(true);
        say('Looking for QR codes');
        await watch(session);
      } catch (error) {
        if (mine !== turn) return;
        stop();
        trouble({
          NotAllowedError: 'The camera or window may not be used. Allow it in the browser or in the settings of this device, then try again.',
          NotFoundError: 'There is no camera on this device.',
          OverconstrainedError: 'This camera is no longer there. Start again to use another one.',
          NotReadableError: 'Another program or app is using the camera. Close it, then try again.'
        }[error.name] || (/^This browser/.test(error.message) ? '' : 'This did not start: ') + error.message);
      }
    }

    function release() {
      if (live) live.stream.getTracks().forEach(track => track.stop());
      live = null;
    }

    function stop() {
      turn++;
      restarts = 0;
      release();
      viewing(working);
      say('');
    }

    function startCamera(id) {
      return start(async () => {
        if (!navigator.mediaDevices) throw new Error('browsers only allow cameras on pages opened from a file or over https.');
        const video = { width: { ideal: 3840 }, height: { ideal: 2160 }, frameRate: { ideal: 30 }, ...(id ? { deviceId: { exact: id } } : { facingMode: 'environment' }) };
        const stream = await navigator.mediaDevices.getUserMedia({ video }), [track] = stream.getVideoTracks();
        track.applyConstraints({ advanced: [{ focusMode: 'continuous' }] }).catch(() => {});
        const cameras = (await navigator.mediaDevices.enumerateDevices()).filter(device => device.kind === 'videoinput');
        ui.cameras.textContent = '';
        cameras.forEach((camera, i) => ui.cameras.add(new Option(camera.label || 'Camera ' + (i + 1), camera.deviceId)));
        ui.cameras.value = track.getSettings().deviceId;
        return stream;
      }, true);
    }

    // On a busy computer a camera may fall silent while the browser still says that it is
    // running. Starting it again helps. This is only for cameras, because a window sends no
    // pictures either for as long as nothing in it changes.
    let restarts = 0; // in a row, without any picture in between
    setInterval(() => {
      if (!live || !live.isCamera) return;
      if (document.hidden && !SQ.readsHidden) live.silentSince = performance.now();
      const silent = performance.now() - live.silentSince;
      if (silent < 2000) return;
      light(''); // what it said last may no longer be true
      say('Waiting for the camera');
      if (silent < 4000) return;
      if (restarts < 3) startCamera(ui.cameras.value);
      else trouble('The camera sends no pictures. Close other programs or apps, then start it again.');
      restarts++;
    }, 1000);

    async function watch(session) {
      const { stream, video } = session, screen = new SQ.ScreenWatch();
      familiar = new SQ.Familiar();
      let newest = -1; // the order number of the latest picture that was read
      let inView = null; // what was found in it: { codes, picture, at }
      let last = '', wholeAt = -1e9, running = false; // about the last screen that was read completely
      let known = null; // shows again what was shown for the screen that is familiar

      function found(codes, picture, order) {
        if (live !== session) return;
        const frames = codes.map(code => code.frame).filter(Boolean), now = performance.now(), touched = receive(frames);
        if (order < newest) return; // overtaken by a later picture
        newest = order;
        inView = { codes, picture, at: now };
        screen.see(frames);

        if (frames.length && !touched.size) {
          light('');
          say('You removed this file. To receive it after all, stop and start again.');
        } else if (frames.length && screen.whole) {
          if (last !== screen.screen) { // a new screen, completely read
            running = now - wholeAt < 900; // the maker is playing rather than being stepped through
            last = screen.screen;
            wholeAt = now;
            flashOnce(!running);
          }
          const numbers = [...screen.codes.values()].map(frame => frame.number).sort((a, b) => a - b), end = numbers[numbers.length - 1];
          const which = numbers.length === 1 ? `Code ${end}` : `Codes ${numbers[0]} to ${end}`;
          const show = () => {
            light('read');
            say(complete(touched) ? 'All codes are in. You can stop.' : running ? `Reading along: ${which.toLowerCase()}` : `${which} read. Show the next.`);
          };
          show();
          if (SQ.wholeScreen(codes)) {
            familiar.learn(picture, codes);
            known = () => {
              inView = { codes, picture, at: performance.now() };
              show();
            };
          }
        } else if (frames.length && complete(touched)) { // what is missing on this screen is not needed
          light('read');
          say('All codes are in. You can stop.');
        } else if (!(running && now - wholeAt < 900)) { // no flicker while the maker is playing
          light(codes.length ? 'part' : '');
          say(frames.length ? `${screen.codes.size} of ${screen.places} codes on this screen read. Hold still.`
            : !codes.length ? 'Looking for QR codes'
            : codes[0].foreign ? 'This QR code is not from the QR maker.'
            : 'There is a QR code, but the picture is not clear enough. Move closer or hold still.');
        }
      }

      (function redraw() {
        if (live !== session) return;
        if (video.videoWidth) {
          draw({ draw: (target, ...place) => target.drawImage(video, ...place) }, video.videoWidth, video.videoHeight);
          if (inView && performance.now() - inView.at < 400) outline(inView.codes, inView.picture);
        }
        requestAnimationFrame(redraw);
      })();

      keepAwake();
      let order = 0, free = null;
      for await (const picture of SQ.livePictures(stream, video)) {
        if (live !== session) return;
        session.silentSince = Infinity;
        if (restarts > 3) trouble(''); // it was said to send nothing
        restarts = 0;
        if (familiar.knows(picture)) {
          known();
        } else {
          const number = order++, reading = readers.read(picture).then(codes => found(codes, picture, number));
          // With every worker busy, wait for one instead of piling up pictures.
          free = free ? Promise.race([free, reading]) : reading;
          if (!readers.idle.length) await free;
          if (readers.idle.length) free = null;
        }
        session.silentSince = performance.now(); // from here on it waits for the camera
      }
    }

    // A phone that shows another app does not point at the codes either, so its camera is
    // turned off meanwhile. A computer goes on, because there another window may be in front.
    let paused = false;
    function rest() {
      if (!onPhone || !document.hidden || !live) return false;
      paused = true;
      stop();
      return true;
    }
    document.addEventListener('visibilitychange', () => {
      if (!document.hidden && paused) {
        paused = false;
        startCamera(ui.cameras.value);
      } else if (!rest() && document.hidden && live && !SQ.readsHidden) {
        trouble('This browser only looks at the camera while this page is visible. Codes shown in the meantime were missed.');
      }
    });

    // Never more than two flashes a second, for the sake of people with epilepsy.
    let flashedAt = -1e9;
    function flashOnce(sound) {
      const now = performance.now();
      if (now - flashedAt < 500) return;
      flashedAt = now;
      ui.flash.animate({ opacity: [0.85, 0] }, { duration: 450, easing: 'ease-in' });
      if (sound) beep(880, 0.12);
    }

    let awake = null;
    async function keepAwake() {
      try {
        if (!awake && navigator.wakeLock) {
          awake = await navigator.wakeLock.request('screen');
          awake.onrelease = () => { awake = null; };
          if (!live) awake.release();
        }
      } catch { /* not essential */ }
    }

    // ---- Files ----

    const queue = [];
    let working = false;

    async function openFiles(files, note) {
      ignored = new Set();
      trouble(note);
      for (const file of files) {
        const row = document.createElement('li'), name = document.createElement('span'), status = document.createElement('span');
        name.textContent = file.name || 'Pasted picture';
        status.textContent = 'Waiting';
        row.append(name, status);
        ui.list.append(row);
        queue.push({ file, status, row, numbers: new Set(), cards: new Set(), unclear: 0, foreign: 0 });
      }
      await ready;
      if (working) return;
      working = true;
      while (queue.length) {
        const job = queue.shift();
        try {
          await readFile(job);
        } catch (error) {
          job.status.textContent = error.message;
          job.status.className = 'qrr-bad';
        }
      }
      working = false;
      if (!live) viewing(false);
    }

    function took(job, codes) {
      const frames = codes.map(code => code.frame).filter(Boolean);
      receive(frames).forEach(card => job.cards.add(card));
      for (const frame of frames) job.numbers.add(SQ.incomingKey(frame) + '#' + frame.number);
      if (codes.length && !frames.length) job[codes[0].foreign ? 'foreign' : 'unclear']++;
      return frames;
    }

    function finish(job) {
      const { numbers, unclear, foreign, status } = job;
      status.textContent = numbers.size ? count(numbers.size, 'code') + ' read'
        : unclear ? 'There are QR codes, but none is clear enough to read. Film from closer, or choose bigger codes in the QR maker.'
        : foreign ? 'These QR codes are not from the QR maker.' : 'No QR codes found';
      status.className = numbers.size ? '' : 'qrr-bad';
    }

    async function readFile(job) {
      const { file, status } = job, name = file.name || '';
      if (/^text\//.test(file.type) || /\.(txt|csv|tsv)$/i.test(name)) {
        took(job, SQ.parseFrames(await readText(file)).map(frame => ({ frame })));
        finish(job);
        return;
      }
      if (!live) viewing(true);
      status.textContent = 'Reading';

      if (/^image\//.test(file.type) || /\.(png|jpe?g|webp|gif|bmp|hei[cf]|avif|tiff?)$/i.test(name)) {
        for await (const item of SQ.imagePictures(file)) {
          if (!live) draw(item, item.picture.width, item.picture.height);
          const reading = readers.read(item.picture).then(codes => {
            const frames = took(job, codes);
            finish(job);
            if (!live) {
              light(frames.length ? 'read' : codes.length ? 'part' : '');
              if (shown === item) outline(codes, item.picture);
            }
          });
          if (readers.waiting.length || !queue.length) await reading;
        }
        return;
      }

      let drawnAt = 0;
      const halt = document.createElement('button');
      Object.assign(halt, { type: 'button', className: 'qrr-small', textContent: 'Stop', onclick: () => { job.stopped = true; } });
      job.row.append(halt);
      try {
        const recording = new SQ.RecordingReader(readers, (codes, item) => {
          const frames = took(job, codes);
          if (live) return;
          light(frames.length ? 'read' : codes.length ? 'part' : '');
          if (shown === item) outline(codes, item.picture);
        });
        for await (const item of SQ.moviePictures(file)) {
          if (job.stopped) break;
          const part = item.time === null ? 'Reading' : Math.floor(item.time * 100) + '%';
          if (!live && performance.now() - drawnAt > 120) {
            drawnAt = performance.now();
            draw(item, item.picture.width, item.picture.height);
            const all = job.cards.size && complete(job.cards);
            say((all ? 'All codes are in. Still reading ' : 'Reading ') + name + (item.time === null ? '' : ', ' + part));
          }
          status.textContent = `${part}, ${count(job.numbers.size, 'code')} read`;
          await recording.offer(item);
        }
        await recording.finish();
      } finally {
        halt.remove();
        if (!live) say('');
      }
      finish(job);
    }

    // ---- Buttons ----

    ui.camera.onclick = () => {
      allowSound();
      ignored = new Set();
      startCamera();
    };
    ui.cameras.onchange = () => startCamera(ui.cameras.value);
    ui.window.hidden = onPhone || !(navigator.mediaDevices && navigator.mediaDevices.getDisplayMedia);
    ui.window.onclick = () => {
      allowSound();
      ignored = new Set();
      start(async () => {
        ui.cameras.textContent = '';
        return navigator.mediaDevices.getDisplayMedia({ video: { frameRate: 30 } });
      });
    };
    ui.stop.onclick = stop;
    ui.open.onclick = ui.more.onclick = () => ui.files.click();
    ui.files.onchange = () => {
      openFiles([...ui.files.files], '');
      ui.files.value = ''; // so the same file can be chosen again
    };
    page.ondragover = event => {
      event.preventDefault();
      ui.view.classList.add('qrr-over');
    };
    page.ondragleave = event => { if (!page.contains(event.relatedTarget)) ui.view.classList.remove('qrr-over'); };
    page.ondrop = event => {
      event.preventDefault();
      ui.view.classList.remove('qrr-over');
      const isFolder = [...event.dataTransfer.items].filter(item => item.kind === 'file').map(item => (item.webkitGetAsEntry() || {}).isDirectory);
      const files = [...event.dataTransfer.files].filter((file, i) => !isFolder[i]);
      openFiles(files, isFolder.includes(true) ? 'Folders cannot be opened. Drop the files inside instead.' : '');
    };
    async function useText(text) {
      await ready;
      ignored = new Set();
      const frames = SQ.parseFrames(text);
      receive(frames);
      say(frames.length ? count(frames.length, 'code') + ' taken from the text' : 'There are no codes from the QR maker in this text.');
      return frames.length > 0;
    }
    ui.use.onclick = async () => { if (await useText(ui.text.value)) ui.text.value = ''; };
    document.addEventListener('paste', event => {
      if (/^(INPUT|TEXTAREA)$/.test(event.target.tagName)) return;
      const files = [...event.clipboardData.files], text = event.clipboardData.getData('text');
      if (files.length) openFiles(files, '');
      else if (text) useText(text);
    });
    addEventListener('beforeunload', event => {
      if (!lasting && [...cards.values()].some(card => !card.saved)) event.returnValue = true; // asks before closing
    });
  }

  SQ.mountReader = mountReader;
})(typeof self !== 'undefined' ? self : globalThis);
if (self.document) SQ.mountReader(document.getElementById('reader')); // workers run this script too
</script>
<script>
// Very old browsers stop at the script above.
if (!document.querySelector('.qrr')) document.getElementById('reader').innerHTML =
  '<h1>QR reader</h1><p>This browser is too old for this page. Please update it, or open the page in a current Chrome, Edge, Firefox or Safari.</p>';
</script>
</body>
</html>

"""#
