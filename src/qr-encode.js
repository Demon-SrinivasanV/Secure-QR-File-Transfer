/*
 * QR code generator. Handles upper-case text only, which is all this tool needs.
 */
(function (root) {
  'use strict';
  var SQ = root.SQ = root.SQ || {};
  var gf = SQ.gf, qr = SQ.qr;

  var VALUE = {};
  for (var v = 0; v < 45; v++) VALUE[SQ.ALPHANUMERIC.charCodeAt(v)] = v;

  function dataBytes(text, version, room) {
    var out = new Uint8Array(room), size = 0, hold = 0, held = 0, i;
    function put(value, bits) {
      hold = hold << bits | value;
      for (held += bits; held >= 8; held -= 8) out[size++] = hold >> held - 8;
      hold &= (1 << held) - 1;
    }
    put(2, 4); // alphanumeric mode
    put(text.length, qr.countBits(version));
    for (i = 0; i + 1 < text.length; i += 2) {
      put(VALUE[text.charCodeAt(i)] * 45 + VALUE[text.charCodeAt(i + 1)], 11);
    }
    if (i < text.length) put(VALUE[text.charCodeAt(i)], 6);
    put(0, Math.min(4, room * 8 - size * 8 - held)); // end mark
    if (held) put(0, 8 - held);
    for (i = 0; size < room; i++) out[size++] = i % 2 ? 0x11 : 0xec;
    return out;
  }

  var generators = {};
  function generator(degree) {
    if (!generators[degree]) {
      var g = new Uint8Array(degree); // leading coefficient 1 is left out
      g[degree - 1] = 1;
      for (var i = 0; i < degree; i++) {
        for (var j = 0; j < degree; j++) {
          g[j] = gf.product[g[j] << 8 | gf.exp[i]] ^ (j + 1 < degree ? g[j + 1] : 0);
        }
      }
      generators[degree] = g;
    }
    return generators[degree];
  }

  // Adds the error correction bytes and interleaves the blocks.
  function withCheckBytes(data, plan) {
    var out = new Uint8Array(plan.total), g = generator(plan.check), rest = new Uint8Array(plan.check);
    for (var b = 0, start = 0; b < plan.count; b++) {
      var length = plan.dataBytes + (b < plan.short ? 0 : 1), i, j;
      for (j = 0; j < plan.check; j++) rest[j] = 0;
      for (i = 0; i < length; i++) {
        var byte = data[start + i], row = (byte ^ rest[0]) << 8;
        for (j = 0; j < plan.check - 1; j++) rest[j] = rest[j + 1] ^ gf.product[row | g[j]];
        rest[j] = gf.product[row | g[j]];
        // The extra byte of the longer blocks comes after all the regular columns.
        out[i < plan.dataBytes ? i * plan.count + b : plan.dataBytes * plan.count + b - plan.short] = byte;
      }
      for (j = 0; j < plan.check; j++) out[plan.allData + j * plan.count + b] = rest[j];
      start += length;
    }
    return out;
  }

  // The standard's score for how hard a pattern is to scan. Lower is better.
  function penalty(modules, size) {
    var score = 0, dark = 0, i, x, y;
    for (i = 0; i < modules.length; i++) dark += modules[i];
    for (var turn = 0; turn < 2; turn++) {
      var along = turn ? size : 1, across = turn ? 1 : size;
      for (y = 0; y < size; y++) {
        var run = 0, last = -1, recent = 0;
        for (x = 0, i = y * across; x < size + 4; x++, i += along) {
          var m = x < size ? modules[i] : 0;
          if (x < size) {
            if (m === last) {
              run++;
              if (run === 5) score += 3;
              else if (run > 5) score++;
            } else {
              last = m;
              run = 1;
            }
          }
          // Four light modules next to something that looks like a finder pattern.
          recent = (recent << 1 | m) & 0x7ff;
          if (recent === 0x5d0 || recent === 0x05d) score += 40;
        }
      }
    }
    for (y = 1; y < size; y++) {
      for (x = 1, i = y * size + 1; x < size; x++, i++) {
        var sum = modules[i] + modules[i - 1] + modules[i - size] + modules[i - size - 1];
        if (sum === 0 || sum === 4) score += 3;
      }
    }
    return score + Math.floor(Math.abs(dark * 20 - modules.length * 10) / modules.length) * 10;
  }

  /*
   * Returns { size, modules } where modules[y * size + x] is 1 for dark, or null if
   * the text does not fit. `mask` 0-7 picks a mask pattern. Leave it out to try all
   * eight and take the best, which takes longer.
   */
  function qrEncode(text, version, level, mask) {
    if (text.length > SQ.qrCapacity(version, level)) return null;
    var layout = SQ.qrLayout(version), size = layout.size, path = layout.path, i;
    var plan = qr.blockPlan(version, level);
    var bytes = withCheckBytes(dataBytes(text, version, plan.allData), plan);

    function build(mask) {
      var modules = new Uint8Array(layout.base), flip = qr.maskBits(layout, mask);
      for (i = 0; i < path.length; i++) {
        modules[path[i]] = (i >> 3 < bytes.length ? bytes[i >> 3] >> 7 - (i & 7) & 1 : 0) ^ flip[i];
      }
      var format = qr.formatBits(level, mask);
      for (i = 0; i < 15; i++) {
        modules[layout.format[0][i]] = modules[layout.format[1][i]] = format >> i & 1;
      }
      return modules;
    }

    if (mask !== undefined) return { size: size, modules: build(mask), mask: mask };
    var best = null, bestScore = Infinity, bestMask = 0;
    for (var m = 0; m < 8; m++) {
      var modules = build(m), score = penalty(modules, size);
      if (score < bestScore) {
        best = modules;
        bestScore = score;
        bestMask = m;
      }
    }
    return { size: size, modules: best, mask: bestMask };
  }

  SQ.qrEncode = qrEncode;
})(typeof self !== 'undefined' ? self : globalThis);
