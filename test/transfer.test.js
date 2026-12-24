// The way from a file to the text of its codes and back, without any QR pictures.
'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const { SQ, random } = require('./helpers.js');

SQ.passwordRounds = 1000; // the real 600,000 would make these tests crawl

const open = (data, options) => new Promise((resolve, reject) => SQ.openTransfer(new Blob([data]), {
  name: 'file.bin', password: '', chars: SQ.qrCapacity(10, 'L'), spare: 10, ...options
}, () => {}, (error, transfer) => error ? reject(error) : resolve(transfer)));
const texts = async (transfer, numbers) => {
  const out = [];
  for (const n of numbers) {
    await new Promise((resolve, reject) => transfer.load([n], error => error ? reject(error) : resolve()));
    out.push(transfer.text(n, 1, 1, n));
  }
  return out;
};
const upTo = n => Array.from({ length: n }, (_, i) => i + 1);

async function receive(list, password = '') {
  let incoming = null;
  for (const text of list) {
    const frame = SQ.parseFrame(text);
    assert.ok(frame, 'unreadable code: ' + text.slice(0, 60));
    incoming ||= SQ.Incoming.begin(frame, new SQ.MemoryStore());
    incoming.add(frame);
  }
  if (!incoming.complete) return { incoming };
  const file = await SQ.openSealed((a, n) => incoming.read(a, n), incoming.id, password), parts = [];
  for await (const block of file.blocks()) parts.push(block);
  return { incoming, name: file.name, size: file.size, data: Buffer.concat(parts) };
}
const compressible = (rnd, n) => rnd.bytes(n).map(v => 97 + v % 5);

test('numbering is one-to-one and survives being rebuilt from the total', () => {
  for (const chunks of [1, 2, 5, 127, 128, 129, 500, 2048, 2049, 2500, 40000]) {
    for (const percent of [0, 10, 50, 100]) {
      const layout = SQ.Layout.forChunks(chunks, SQ.Layout.spareFor(chunks, percent));
      const again = new SQ.Layout(layout.total, layout.spare);
      assert.ok(again.valid());
      assert.deepEqual({ ...again }, { ...layout });
      const seen = new Set();
      let next = 0;
      for (let g = 0; g < layout.groups; g++) {
        assert.equal(layout.firstChunk(g), next);
        next += layout.size(g);
        for (let part = 0; part < layout.size(g) + layout.spare; part++) {
          const n = layout.number(g, part);
          seen.add(n);
          assert.deepEqual(layout.locate(n), { group: g, part });
        }
      }
      assert.equal(next, chunks);
      assert.equal(seen.size, layout.total);
      assert.equal(Math.min(...[...seen].slice(0, 50000)) >= 1 && seen.has(1) && seen.has(layout.total), true);
    }
  }
});

test('any codes of a group rebuild it, as long as there are enough', () => {
  const rnd = random(1);
  for (const [size, spare] of [[1, 1], [2, 1], [5, 5], [40, 4], [128, 13], [128, 128]]) {
    const chunk = 50, data = rnd.bytes(size * chunk), parts = [];
    for (let i = 0; i < size; i++) parts.push(data.subarray(i * chunk, (i + 1) * chunk));
    for (let i = 0; i < spare; i++) parts.push(SQ.spareChunk(data, chunk, i));
    for (let round = 0; round < 20; round++) {
      const some = parts.slice();
      rnd.shuffle(upTo(size + spare)).slice(0, spare).forEach(n => { some[n - 1] = undefined; });
      assert.ok(Buffer.from(SQ.rebuild(some, size, chunk)).equals(Buffer.from(data)));
      some[some.findIndex(p => p)] = undefined;
      assert.equal(SQ.rebuild(some, size, chunk), null);
    }
  }
});

test('files of every size arrive intact, plain and encrypted', async () => {
  const rnd = random(2);
  for (const size of [0, 1, 100, 5000, 262143, 262144, 262145, 700000]) {
    for (const password of ['', 'pä55 wörd']) {
      const data = size === 700000 ? compressible(rnd, size) : rnd.bytes(size);
      const transfer = await open(data, { password, name: 'naïve 📦.bin' });
      const got = await receive(rnd.shuffle(await texts(transfer, upTo(transfer.total))), password);
      assert.ok(got.data.equals(Buffer.from(data)), `size ${size}`);
      assert.deepEqual([got.name, got.size], ['naïve 📦.bin', size]);
    }
  }
});

test('spares cover a burst of lost codes', async () => {
  const rnd = random(3), data = rnd.bytes(600000);
  const transfer = await open(data, {}), all = await texts(transfer, upTo(transfer.total));
  assert.ok(transfer.layout.groups >= 16);
  const lost = all.slice(0, 700).concat(all.slice(700 + 16 * transfer.layout.spare));
  assert.ok((await receive(lost)).data.equals(Buffer.from(data)));
});

test('missing codes are listed by number, and sending just those completes the file', async () => {
  const rnd = random(4), data = rnd.bytes(9000), transfer = await open(data, { spare: 0 });
  const all = await texts(transfer, upTo(transfer.total)), gone = [3, 7, 8, 9, transfer.total];
  const { incoming } = await receive(all.filter((_, i) => !gone.includes(i + 1)));
  assert.equal(SQ.formatRanges(incoming.missing()), `3, 7-9, ${transfer.total}`);
  assert.equal(SQ.formatRanges(incoming.missing(2)), `3-9, ${transfer.total}`);
  assert.equal(incoming.shortfall(), 5);
  for (const n of gone) incoming.add(SQ.parseFrame(all[n - 1]));
  assert.ok(incoming.complete && !incoming.missing().length);
});

test('the list of missing codes is enough, whatever was lost', async () => {
  const rnd = random(5), data = rnd.bytes(900000), transfer = await open(data, {});
  const all = (await texts(transfer, upTo(transfer.total))).map(SQ.parseFrame);
  for (const loss of [0.02, 0.15, 0.6]) for (const most of [Infinity, 5]) {
    const incoming = SQ.Incoming.begin(all[0], new SQ.MemoryStore());
    for (const f of all) if (rnd.float() > loss) incoming.add(f);
    for (const [from, to] of incoming.missing(most)) for (let n = from; n <= to; n++) incoming.add(all[n - 1]);
    assert.ok(incoming.complete, `loss ${loss}`);
  }
});

test('the same file gives the same codes again', async () => {
  const data = random(6).bytes(20000);
  const a = await open(data, {}), b = await open(data, {});
  assert.deepEqual(await texts(a, [1, 5, a.total]), await texts(b, [1, 5, b.total]));
  // Encrypted transfers use a new salt each time, unless they are being resumed.
  const c = await open(data, { password: 'secret' }), d = await open(data, { password: 'secret' });
  assert.notEqual(c.id, d.id);
  const code = SQ.resumeCode(c.id, c.chunkSize, c.layout.spare);
  const e = await open(data, { password: 'secret', resume: ' ' + code.toLowerCase(), chars: 999, spare: 50 });
  assert.deepEqual(await texts(c, upTo(c.total)), await texts(e, upTo(e.total)));
  await assert.rejects(open(data, { password: 'Secret', resume: code }), /does not match/);
  await assert.rejects(open(data.subarray(1), { password: 'secret', resume: code }), /does not match/);
  await assert.rejects(open(data, { password: 'secret', resume: code.slice(0, 12) }), /incomplete/);
});

test('codes can be loaded in any order, and each group is read only once', async () => {
  const transfer = await open(random(12).bytes(700000), {}), reads = [], { stream } = transfer;
  assert.ok(transfer.layout.groups > 16);
  transfer.stream = { read(start, length, done) { reads.push(start); stream.read(start, length, done); } };
  const load = numbers => new Promise((resolve, reject) => transfer.load(numbers, error => error ? reject(error) : resolve()));
  await Promise.all([load(upTo(transfer.total)), load([5, 1, transfer.total]), load(upTo(200))]);
  assert.equal(reads.length, transfer.layout.groups);
  assert.ok(upTo(transfer.total).every(n => SQ.parseFrame(transfer.text(n, 1, 1, 0)).number === n));
});

test('a wrong password is reported as such', async () => {
  const transfer = await open(Buffer.from('hello'), { password: 'right' }), list = await texts(transfer, upTo(transfer.total));
  await assert.rejects(receive(list, 'wrong'), SQ.PasswordError);
  await assert.rejects(receive(list, ''), SQ.PasswordError);
  assert.equal((await receive(list, 'right')).data.toString(), 'hello');
});

test('nothing readable is left in encrypted codes', async () => {
  const secret = 'attack at dawn '.repeat(3), transfer = await open(Buffer.from(secret), { password: 'x', name: 'secret-plan.txt' });
  const raw = Buffer.concat((await texts(transfer, upTo(transfer.total))).map(t => Buffer.from(SQ.parseFrame(t).data)));
  for (const word of ['attack', 'secret', 'name', crypto.createHash('sha256').update(secret).digest('hex').slice(0, 8)]) assert.ok(!raw.includes(word));
});

test('damaged data is noticed, located and can be scanned again', async () => {
  for (const password of ['', 'pw']) {
    const data = random(8).bytes(600000), transfer = await open(data, { password });
    const all = (await texts(transfer, upTo(transfer.total))).map(SQ.parseFrame), incoming = SQ.Incoming.begin(all[0], new SQ.MemoryStore());
    all.forEach(f => incoming.add(f));
    const bad = Math.floor(transfer.layout.groups * 0.7);
    (await incoming.store.getGroup(incoming.key, bad))[500] ^= 1;
    const read = async () => {
      const file = await SQ.openSealed((a, n) => incoming.read(a, n), incoming.id, password), parts = [];
      for await (const b of file.blocks()) parts.push(b);
      return Buffer.concat(parts);
    };
    const error = await read().then(() => null, e => e);
    assert.ok(error instanceof SQ.DamagedError);
    incoming.discard(error.start, error.end);
    assert.ok(!incoming.complete);
    for (const [from, to] of incoming.missing()) for (let n = from; n <= to; n++) incoming.add(all[n - 1]);
    assert.ok((await read()).equals(Buffer.from(data)));
  }
});

// What a page finds when it is opened again. (The real database only exists in browsers.)
function reopen(store) {
  const groups = [], parts = [], numberOf = name => +name.slice(name.lastIndexOf('/') + 1);
  for (const name of store.groups.keys()) groups.push(numberOf(name));
  for (const [name, list] of store.parts) list.forEach((_, part) => parts.push([numberOf(name), part]));
  return new SQ.Incoming({ ...store.about, groups, parts }, store);
}
function rememberingStore() {
  const store = new SQ.MemoryStore();
  store.putTransfer = about => { store.about = about; };
  return store;
}
async function contentOf(incoming) {
  const file = await SQ.openSealed((a, n) => incoming.read(a, n), incoming.id, ''), blocks = [];
  for await (const block of file.blocks()) blocks.push(block);
  return Buffer.concat(blocks);
}

test('a transfer goes on after the page was closed', async () => {
  const rnd = random(11), data = rnd.bytes(400000), transfer = await open(data, {}), store = rememberingStore();
  const all = rnd.shuffle((await texts(transfer, upTo(transfer.total))).map(SQ.parseFrame));
  let incoming = SQ.Incoming.begin(all[0], store);
  all.forEach((frame, i) => {
    incoming.add(frame);
    if (i % 100 === 99) {
      incoming.flush();
      const again = reopen(store);
      assert.equal(again.shortfall(), incoming.shortfall());
      assert.deepEqual(again.missing(), incoming.missing());
      incoming = again;
    }
  });
  assert.ok(incoming.complete);
  assert.ok((await contentOf(incoming)).equals(Buffer.from(data)));
});

test('only a few unfinished groups are held in memory', async () => {
  const rnd = random(13), data = rnd.bytes(600000), transfer = await open(data, { chars: 120 }), store = rememberingStore();
  const all = rnd.shuffle((await texts(transfer, upTo(transfer.total))).map(SQ.parseFrame)), incoming = SQ.Incoming.begin(all[0], store);
  assert.ok(transfer.layout.groups > 90);
  let most = 0;
  for (const frame of all) { // in this order, all groups are unfinished for most of the time
    incoming.add(frame);
    if (!incoming.unsavedCount) most = Math.max(most, incoming.parts.size);
  }
  assert.equal(most, 64);
  assert.ok(incoming.complete && !incoming.parts.size && !incoming.unsaved.size && !incoming.unsavedCount);
  assert.ok((await contentOf(incoming)).equals(Buffer.from(data)));
  // Damage in a group that is stored in parts is found and repaired like any other.
  const [name, parts] = [...store.parts].find(([, list]) => list[3]), g = +name.slice(name.lastIndexOf('/') + 1);
  parts[3] = parts[3].map(b => b ^ 1);
  const again = reopen(store), error = await contentOf(again).then(() => null, e => e);
  assert.ok(error instanceof SQ.DamagedError);
  again.discard(error.start, error.end);
  assert.ok(!again.ready[g] && !again.complete);
  const wanted = new Set(again.missing().flatMap(([from, to]) => upTo(to - from + 1).map(n => from + n - 1)));
  all.filter(frame => wanted.has(frame.number)).forEach(frame => again.add(frame));
  assert.ok((await contentOf(again)).equals(Buffer.from(data)));
});

test('two pages that each read half of the codes make a whole', async () => {
  const data = random(14).bytes(100000), transfer = await open(data, {}), store = rememberingStore();
  const all = (await texts(transfer, upTo(transfer.total))).map(SQ.parseFrame);
  const pages = [SQ.Incoming.begin(all[0], store), SQ.Incoming.begin(all[0], store)];
  all.forEach((frame, i) => pages[i % 2].add(frame));
  for (const page of pages) {
    assert.ok(!page.complete);
    page.flush();
  }
  const incoming = reopen(store);
  assert.ok(incoming.complete);
  assert.ok((await contentOf(incoming)).equals(Buffer.from(data)));
});

test('every code has another place on the screen in the next pass, and no two share one', () => {
  for (let columns = 1; columns <= 12; columns++) {
    for (let rows = columns === 1 ? 2 : 1; rows <= 12; rows++) {
      const all = pass => upTo(columns * rows).map(n => SQ.placeOnScreen(n - 1, 3, pass, columns, rows)), first = all(0), second = all(1);
      assert.equal(new Set(first).size, first.length);
      assert.ok(first.every((place, i) => place !== second[i]), `${columns} x ${rows}`);
    }
  }
});

test('part of the screen can stay unreadable, that only costs another pass or two', () => {
  const areas = { spot: (x, y) => x === 1 && y === 0, row: (x, y) => y === 0, column: x => x === 0, corner: (x, y) => x < 2 && y < 2 };
  for (const [columns, rows] of [[4, 2], [5, 3], [6, 3], [7, 3], [8, 4], [7, 5]]) {
    for (const [name, covers] of Object.entries(areas)) {
      for (const chunks of [100, 700, 2040, 5000]) {
        const layout = SQ.Layout.forChunks(chunks, SQ.Layout.spareFor(chunks, 10)), places = columns * rows, seen = new Set();
        const needed = Array.from({ length: layout.groups }, (_, g) => layout.size(g));
        let passes = 0;
        for (; needed.some(n => n > 0) && passes < 9; passes++) {
          for (let i = 0; i < layout.total; i++) {
            const place = SQ.placeOnScreen(i % places, Math.floor(i / places), passes, columns, rows);
            if (seen.has(i) || covers(place % columns, Math.floor(place / columns))) continue;
            seen.add(i);
            needed[layout.locate(i + 1).group]--;
          }
        }
        assert.ok(passes <= (name === 'spot' ? 2 : 3), `${name} of ${columns} x ${rows}, ${layout.total} codes: ${passes} passes`);
      }
    }
  }
});

test('codes read by other scanner apps can be pasted, whatever is around them', async () => {
  const transfer = await open(random(9).bytes(3000), {}), all = await texts(transfer, upTo(transfer.total));
  const numbers = t => SQ.parseFrames(t).map(f => f.number);
  assert.deepEqual(numbers(all.join('\n')), upTo(transfer.total));
  assert.deepEqual(numbers(all.map(t => `"${t}",2026-12-23 10:11:12,QR_CODE`).join('\r\n')), upTo(transfer.total));
  assert.deepEqual(numbers(all.map(t => 'QR-Code:' + t).join('\n')), upTo(transfer.total));
  assert.deepEqual(numbers(all.map(t => t.replace(/(.{76})/g, '$1\n')).join('\n\n')), upTo(transfer.total));
  assert.deepEqual(numbers(all.map(t => t.replace(/(.{76})/g, '$1\n') + '\n12:30 23/12/2026').join('\n')), upTo(transfer.total));
  const unlucky = SQ.frameText({ number: 7, total: 9, spare: 1, place: 1, places: 1, screen: 0, id: '0123456789ABCSQ2', data: random(1).bytes(50) });
  assert.deepEqual(numbers([unlucky, unlucky].join(' ')), [7, 7]);
  assert.deepEqual(numbers('nothing here SQ2: or SQ2:1/2:3'), []);
});

test('any change to a code is detected', async () => {
  const rnd = random(10), transfer = await open(rnd.bytes(500), {}), [text] = await texts(transfer, [1]);
  const alphabet = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ$*-./:';
  for (let i = 0; i < text.length; i++) {
    const c = alphabet[rnd.int(alphabet.length)];
    if (c !== text[i]) assert.equal(SQ.parseFrame(text.slice(0, i) + c + text.slice(i + 1)), null, `position ${i}`);
  }
});

test('typed lists of numbers', () => {
  assert.deepEqual(SQ.parseRanges('17, 23-25', 30), [[17, 17], [23, 25]]);
  assert.deepEqual(SQ.parseRanges(' #4 2 – 3;9,,4-6 ', 30), [[2, 6], [9, 9]]);
  for (const bad of ['', ' , ', '0', '31', '5-3', '1-31', 'x', '3-', '1.5']) assert.equal(SQ.parseRanges(bad, 30), null, bad);
});
