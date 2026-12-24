// Finding the frames in MP4 and MOV files. The files are put together here by hand.
'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { SQ, random } = require('./helpers.js');

const u32 = (...list) => Buffer.concat(list.map(n => { const b = Buffer.alloc(4); b.writeUInt32BE(n >>> 0); return b; }));
const box = (name, ...parts) => { const body = Buffer.concat(parts); return Buffer.concat([u32(body.length + 8), Buffer.from(name, 'latin1'), body]); };
const table = (name, ...numbers) => box(name, u32(0, ...numbers));

const AVCC = Buffer.from([1, 0x64, 0x00, 0x28, 0xff, 0xe0, 0]);
const HVCC = Buffer.from([1, 0x01, 0x60, 0, 0, 0, 0xb0, 0, 0, 0, 0, 0, 93, 0xf0, 0]);

// Six frames in three chunks of 2, 2 and 2, with one reordered pair and two key frames.
const SIZES = [500, 40, 30, 600, 50, 20];
function movie({ codec = box('avcC', AVCC), long = false, moovFirst = false, soundFirst = false } = {}) {
  const chunks = [Buffer.alloc(540, 1), Buffer.alloc(630, 2), Buffer.alloc(70, 3)], gap = Buffer.alloc(100, 9); // sound in between
  const mdat = box('mdat', chunks[0], gap, chunks[1], gap, chunks[2]);
  const moovAt = start => {
    const at = [start, start + 640, start + 1370];
    const offsets = long ? box('co64', u32(0, 3), ...at.map(n => u32(0, n))) : table('stco', 3, ...at);
    const entry = box('avc1', Buffer.alloc(78), codec);
    const stbl = box('stbl', box('stsd', u32(0, 1), entry), table('stts', 2, 4, 20, 2, 40), table('ctts', 3, 1, 0, 1, 20, 4, -20),
      table('stss', 2, 1, 4), table('stsc', 1, 1, 2, 1), table('stsz', 0, 6, ...SIZES), offsets);
    const track = type => box('trak', box('tkhd', Buffer.alloc(84)), box('mdia', box('mdhd', u32(0, 0, 0, 600, 0, 0)),
      box('hdlr', u32(0, 0), Buffer.from(type), Buffer.alloc(13)), box('minf', type === 'vide' ? stbl : box('stbl'))));
    return box('moov', box('mvhd', Buffer.alloc(100)), ...(soundFirst ? [track('soun')] : []), track('vide'));
  };
  const ftyp = box('ftyp', Buffer.from('qt  \0\0\0\0qt  ')), size = moovAt(0).length;
  return moovFirst ? Buffer.concat([ftyp, moovAt(ftyp.length + size + 8), mdat]) : Buffer.concat([ftyp, mdat, moovAt(ftyp.length + 8)]);
}

test('frames are found with their place, time and kind', async () => {
  for (const options of [{}, { long: true }, { moovFirst: true }, { soundFirst: true }]) {
    const bytes = movie(options), file = new Blob([bytes]), { config, samples } = await SQ.openMovie(file);
    assert.equal(config.codec, 'avc1.640028');
    assert.ok(Buffer.from(config.description).equals(AVCC));
    assert.deepEqual(samples.map(s => s.size), SIZES);
    assert.deepEqual(samples.map(s => s.key), [true, false, false, true, false, false]);
    assert.deepEqual(samples.map(s => Math.round(s.time / 1e6 * 600)), [0, 40, 20, 40, 60, 100]);
    const read = SQ.sampleReader(file), kinds = [];
    for (const sample of samples) kinds.push([...new Set(await read(sample))].join());
    assert.deepEqual(kinds, ['1', '1', '2', '2', '3', '3'], JSON.stringify(options));
  }
});

test('HEVC, as iPhones record it, gets the right codec name', async () => {
  const { config } = await SQ.openMovie(new Blob([movie({ codec: box('hvcC', HVCC) })]));
  assert.equal(config.codec, 'hvc1.1.6.L93.b0');
});

test('other and damaged files are turned down without harm', async () => {
  const rnd = random(1), good = movie();
  assert.equal(await SQ.openMovie(new Blob([])), null);
  assert.equal(await SQ.openMovie(new Blob([rnd.bytes(5000)])), null);
  assert.equal(await SQ.openMovie(new Blob([movie({ codec: box('vpcC', Buffer.alloc(8)) })])), null);
  const greedy = Buffer.from(good), at = greedy.indexOf('stsz') + 8; // says that it has four billion frames
  for (const size of [0, 1]) {
    greedy.writeUInt32BE(size, at);
    greedy.writeUInt32BE(0xffffffff, at + 4);
    assert.equal(await SQ.openMovie(new Blob([greedy])), null);
  }
  for (let i = 0; i < 300; i++) {
    const bad = Buffer.from(good);
    for (let k = 0; k < 3; k++) bad[rnd.int(bad.length)] = rnd.int(256);
    await SQ.openMovie(new Blob([rnd.int(2) ? bad : bad.subarray(0, rnd.int(bad.length))])).catch(error => assert.ok(error instanceof Error)); // must end, one way or the other
  }
});
