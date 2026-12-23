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
