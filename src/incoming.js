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
