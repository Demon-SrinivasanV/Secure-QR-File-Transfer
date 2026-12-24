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
