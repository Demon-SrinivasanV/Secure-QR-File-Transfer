// Puts the files in src/ together into the two pages, and the reader into its apps:  node build.js
// Everything in this repository is already built. This is only needed after a change.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const { createHash } = require('node:crypto');

const read = name => fs.readFileSync(path.join(__dirname, name), 'utf8');

function write(name, text) {
  fs.writeFileSync(path.join(__dirname, name), text);
  console.log(`${name}  ${Math.ceil(text.length / 1000)} KB`);
}

// Like String.replace, but it is an error if there is nothing to replace.
function swap(text, old, fresh) {
  if (text.split(old).length !== 2) throw new Error('Expected exactly once: ' + old);
  return text.replace(old, () => fresh);
}

function include(name) {
  const text = read('src/' + name);
  if (/<\/(script|style)/i.test(text)) throw new Error(name + ' would end the block it is put into');
  return text.trim();
}

const page = name => read(`src/${name}.html`).replace(/^\/\* include: (.*?) \*\/$/gm, (_, names) => names.split(' ').map(include).join('\n\n'));

write('qr-maker.html', page('maker'));
const reader = page('reader');
write('qr-reader.html', reader);

// ---- The app for iPhone and iPad has the page in its source code ----

if (/"""#|\\#/.test(reader)) throw new Error('The page would end the Swift text it is put into');
write('ios/QR reader.swiftpm/Page.swift', `// The page qr-reader.html. build.js writes this file, so do not change it here.\n\nlet page = #"""\n${reader}\n"""#\n`);

// ---- The web app: the same page, plus what it takes to put it on a home screen ----

let app = swap(reader, "worker-src blob:;", "worker-src blob: 'self'; manifest-src 'self';");
app = swap(app, 'img-src data: blob:;', "img-src data: blob: 'self';");
app = swap(app, '<!-- This line makes the browser refuse every network connection from this page. -->',
  '<!-- This line makes the browser refuse every network connection from this page, except for its own files. -->');
app = swap(app, '<title>QR reader</title>', `<title>QR reader</title>
<link rel="manifest" href="manifest.webmanifest">
<link rel="apple-touch-icon" href="icon-180.png">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-title" content="QR reader">
<meta name="theme-color" content="#ffffff">`);
app = swap(app, '</body>', `<script>
// Keeps the page on the device, so that it also opens without a connection.
if (navigator.serviceWorker) navigator.serviceWorker.register('sw.js');
</script>
</body>`);
write('web-app/index.html', app);

const hash = createHash('sha256').update(app).update(read('src/web-app.js')).update(read('web-app/manifest.webmanifest'));
for (const size of [180, 192, 512]) hash.update(fs.readFileSync(path.join(__dirname, `web-app/icon-${size}.png`)));
write('web-app/sw.js', swap(read('src/web-app.js'), 'VERSION', hash.digest('hex').slice(0, 12)));
