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
