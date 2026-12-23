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
