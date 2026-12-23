// QR codes as pictures: drawing them, photographing them badly, and reading them back.
'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { SQ, random } = require('./helpers.js');
const { paint, photograph } = require('./camera.js');

const someText = (rnd, length) => Array.from({ length }, () => SQ.ALPHANUMERIC[rnd.int(45)]).join('');
const readAll = (picture, texts) => SQ.qrDecode(picture, { accept: t => texts.includes(t), enough: got => got.length >= texts.length })
  .map(code => code.text).filter(Boolean).sort();
const flat = screen => ({ data: screen.data, width: screen.width, height: screen.height });

// A screen of codes as the maker would show it, starting with number `first`.
function screenOf(count, version, { first = 1, screen = 0, seed = 1, columns } = {}) {
  const rnd = random(seed), size = (Math.floor((SQ.qrCapacity(version, 'L') - 40) / 3) * 2) - 4, frames = [];
  for (let i = 0; i < count; i++) {
    frames.push(SQ.frameText({ number: first + i, total: 500, spare: 5, place: i + 1, places: count, screen, id: '0123456789ABCDEF', data: rnd.bytes(size) }));
  }
  return { texts: frames, screen: paint(frames.map(t => SQ.qrEncode(t, version, 'L')), 5, columns) };
}

test('every version and level holds its full capacity and reads back', () => {
  const rnd = random(1);
  for (let version = 1; version <= 40; version++) {
    for (const level of 'LMQH') {
      const text = someText(rnd, SQ.qrCapacity(version, level)), code = SQ.qrEncode(text, version, level, rnd.int(8));
      assert.equal(code.size, version * 4 + 17);
      assert.deepEqual(readAll(flat(paint([code], 3)), [text]), [text], `version ${version}-${level}`);
      assert.equal(SQ.qrEncode(text + 'A', version, level), null);
    }
  }
});

test('the best mask is chosen when none is given', () => {
  const text = someText(random(2), 200), codes = [0, 1, 2, 3, 4, 5, 6, 7].map(mask => SQ.qrEncode(text, 8, 'L', mask));
  const best = SQ.qrEncode(text, 8, 'L');
  assert.deepEqual(best.modules, codes[best.mask].modules);
});

test('damage up to the limit of each level is repaired', () => {
  const rnd = random(3);
  for (const [version, level] of [[5, 'L'], [10, 'M'], [20, 'Q'], [14, 'H'], [40, 'L']]) {
    const text = someText(rnd, SQ.qrCapacity(version, level)), code = SQ.qrEncode(text, version, level);
    const plan = SQ.qr.blockPlan(version, level), { path } = SQ.qrLayout(version);
    // Spoil as many bytes of the first block as can be corrected.
    for (let i = 0; i < plan.check >> 1; i++) for (let b = 0; b < 8; b++) code.modules[path[i * plan.count * 8 + b]] ^= rnd.int(2);
    assert.deepEqual(readAll(flat(paint([code], 4)), [text]), [text], `version ${version}-${level}`);
  }
});

const photos = {
  'a steady phone': { fill: 0.93, tilt: 4, pan: -3, roll: 1.5, blur: 1.1, noise: 5, lens: 0.02, shade: 0.15, jpeg: 50 },
  'a crooked phone': { fill: 0.75, tilt: 22, pan: 15, roll: -12, blur: 0.8, noise: 6 },
  'upside down': { fill: 0.9, roll: 180, blur: 1, noise: 5 },
  'a dark room': { fill: 0.9, dark: 8, light: 60, noise: 4, blur: 0.8 },
  'a lamp reflected in the screen': { fill: 0.9, dark: 25, light: 190, glare: [0.45, 0.4, 0.09, 110], blur: 1, noise: 5 },
  'heavy compression': { fill: 0.95, blur: 0.7, noise: 3, jpeg: 15 }
};
for (const [name, options] of Object.entries(photos)) {
  test(`a whole screen is read by ${name}`, () => {
    for (const [count, version, columns] of [[8, 14, 4], [2, 25, 2]]) {
      const { texts, screen } = screenOf(count, version, { columns }), picture = photograph(screen, options, 7);
      assert.deepEqual(readAll(picture, texts), [...texts].sort(), `${count} codes of version ${version}`);
    }
  });
}

test('pictures without codes, or with other codes, do no harm', () => {
  const rnd = random(4), width = 900, height = 600;
  const noise = { data: rnd.bytes(width * height), width, height }, blank = { data: new Uint8Array(width * height).fill(200), width, height };
  assert.deepEqual(SQ.readPicture(noise).filter(code => code.frame), []);
  assert.deepEqual(SQ.readPicture(blank), []);
  assert.deepEqual(SQ.readPicture({ data: new Uint8Array(1), width: 1, height: 1 }), []);
  const other = SQ.readPicture(flat(paint([SQ.qrEncode('HTTPS://EXAMPLE.COM', 3, 'M')], 5)));
  assert.deepEqual(other.map(code => [code.frame, code.foreign]), [[null, true]]);
});

test('mirrored pictures and colour pictures are read too', () => {
  const { texts, screen } = screenOf(4, 12, { columns: 2 }), { data, width, height } = photograph(screen, { width: 1000, height: 1000, fill: 0.9, blur: 0.8, noise: 4 });
  const mirrored = new Uint8Array(data.length), colour = new Uint8Array(data.length * 4);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) mirrored[y * width + x] = data[y * width + width - 1 - x];
  data.forEach((v, i) => colour.set([v, v, v, 255], i * 4));
  for (const picture of [mirrored, colour]) {
    const codes = SQ.readPicture({ data: picture, width, height });
    assert.deepEqual(codes.map(code => code.frame.number).sort(), [1, 2, 3, 4]);
    for (const { frame } of codes) assert.deepEqual(frame, SQ.parseFrame(texts[frame.number - 1]));
  }
});

test('corners are reported where the code is', () => {
  const code = SQ.qrEncode('CORNERS', 2, 'L'), [found] = SQ.qrDecode(flat(paint([code], 10)));
  [[40, 40], [290, 40], [290, 290], [40, 290]].forEach(([x, y], i) => {
    assert.ok(Math.hypot(found.corners[i][0] - x, found.corners[i][1] - y) < 5, String(found.corners[i]));
  });
});

// ---- Screens and recordings ----

test('a screen counts as read only when all of its own codes are in', () => {
  const frames = (first, screen) => screenOf(4, 5, { first, screen }).texts.map(SQ.parseFrame), a = frames(1, 0), b = frames(5, 1);
  const watch = new SQ.ScreenWatch();
  watch.see([a[0], a[2]]);
  assert.equal(watch.whole, false);
  watch.see([a[1], a[3]]);
  assert.equal(watch.whole, true);
  watch.see([b[0], b[1], a[2], a[3]]); // half of the display already shows the next screen
  assert.equal(watch.whole, false);
  watch.see([b[2]]);
  watch.see([b[3]]);
  assert.equal(watch.whole, true);
});

// Pretends to read: the pictures say themselves what is on them.
function pretend(count) {
  const readers = { count, idle: Array(count).fill(0), reads: 0 };
  readers.read = async picture => {
    readers.idle.pop();
    readers.reads++;
    await new Promise(resolve => setTimeout(resolve, picture.slow));
    readers.idle.push(0);
    return picture.codes;
  };
  return readers;
}

test('no screen of a recording is ever skipped, at any speed', async () => {
  const rnd = random(5), many = 45, places = 3;
  const codes = s => Array.from({ length: places }, (_, i) => ({ frame: { id: 'X', total: many * places, number: s * places + i + 1, place: i + 1, places, screen: s % 36 } }));
  for (const hold of [1, 2, 3, 4, 8]) for (const count of [1, 4, 7]) {
    const readers = pretend(count), seen = new Set(), pictures = [];
    for (let s = 0; s < many * 2; s++) { // twice through, so it also wraps around
      for (let i = 0; i < hold; i++) {
        const now = codes(s % many), before = codes((s + many - 1) % many), cut = rnd.int(places + 1);
        // With several pictures per screen, the first may be caught halfway through the change.
        pictures.push({ slow: rnd.int(3), codes: hold > 1 && i === 0 && s ? now.slice(0, cut).concat(before.slice(cut)) : now });
      }
    }
    const recording = new SQ.RecordingReader(readers, read => read.forEach(({ frame }) => seen.add(frame.number)));
    for (const picture of pictures) await recording.offer({ picture });
    await recording.finish();
    assert.equal(seen.size, many * places, `${hold} pictures per screen, ${count} workers`);
    if (hold === 8 && count > 1) assert.ok(readers.reads < pictures.length / 2, `${readers.reads} of ${pictures.length} read`);
  }
});

test('a live picture is read again as soon as any of its codes changes', () => {
  const one = screenOf(6, 10, { columns: 3 }), two = screenOf(6, 10, { columns: 3, first: 7, screen: 1, seed: 2 });
  const options = { fill: 0.5, blur: 0.8, noise: 6 }, first = photograph(one.screen, options, 1), familiar = new SQ.Familiar();
  assert.equal(familiar.knows(first), false);
  familiar.learn(first, SQ.readPicture(first));
  assert.equal(familiar.knows(photograph(one.screen, options, 2)), true);
  assert.equal(familiar.knows(photograph(two.screen, options, 3)), false);
  const half = { ...one.screen, data: Uint8Array.from(two.screen.data) }; // the lower half has not changed yet
  half.data.set(one.screen.data.subarray(half.data.length >> 1), half.data.length >> 1);
  assert.equal(familiar.knows(photograph(half, options, 4)), false);
});
