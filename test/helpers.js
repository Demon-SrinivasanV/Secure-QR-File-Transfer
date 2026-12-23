'use strict';
for (const file of ['bytes', 'crypto', 'deflate', 'gf256', 'transport', 'container', 'transfer', 'qr-common',
  'qr-encode', 'qr-decode', 'unseal', 'incoming', 'store', 'readers', 'mp4']) require('../src/' + file + '.js');

// The one browser class that Node does not have.
globalThis.FileReader ||= class {
  readAsArrayBuffer(blob) {
    blob.arrayBuffer().then(b => { this.result = b; this.onload(); }, () => this.onerror());
  }
};

// Small seeded generator, so a failing test fails the same way every time.
function random(seed) {
  let s = seed;
  const float = () => {
    s = s + 0x6d2b79f5 | 0;
    let t = Math.imul(s ^ s >>> 15, 1 | s);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
  const int = n => Math.floor(float() * n);
  const bytes = n => {
    const b = new Uint8Array(n);
    for (let i = 0; i < n; i++) b[i] = int(256);
    return b;
  };
  const gauss = () => Math.sqrt(-2 * Math.log(1 - float())) * Math.cos(2 * Math.PI * float());
  const shuffle = list => {
    for (let i = list.length - 1; i > 0; i--) {
      const j = int(i + 1);
      [list[i], list[j]] = [list[j], list[i]];
    }
    return list;
  };
  return { float, int, bytes, gauss, shuffle };
}

module.exports = { SQ: globalThis.SQ, random };
