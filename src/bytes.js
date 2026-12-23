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
