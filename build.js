// Puts the files in src/ together into the two pages:  node build.js
// The pages in this repository are already built. This is only needed after a change.
'use strict';
const fs = require('node:fs');
const path = require('node:path');

const read = name => fs.readFileSync(path.join(__dirname, 'src', name), 'utf8');

function include(name) {
  const text = read(name);
  if (/<\/(script|style)/i.test(text)) throw new Error(name + ' would end the block it is put into');
  return text.trim();
}

for (const page of ['maker', 'reader']) {
  const html = read(page + '.html').replace(/^\/\* include: (.*?) \*\/$/gm, (_, names) => names.split(' ').map(include).join('\n\n'));
  fs.writeFileSync(path.join(__dirname, `qr-${page}.html`), html);
  console.log(`qr-${page}.html  ${Math.round(html.length / 1000)} KB`);
}
