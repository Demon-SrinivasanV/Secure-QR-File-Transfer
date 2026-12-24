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
