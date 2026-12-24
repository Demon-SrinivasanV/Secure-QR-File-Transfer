/*
 * Keeps the web app on the device, so that it also opens without a connection. It only ever
 * fetches the files listed here, from the place it came from itself.
 */
'use strict';
const CACHE = 'qr-reader-615c59eacb17'; // build.js puts in a new version whenever a file has changed
const FILES = ['./', 'manifest.webmanifest', 'icon-180.png', 'icon-192.png', 'icon-512.png'];

addEventListener('install', event => {
  skipWaiting();
  event.waitUntil(caches.open(CACHE).then(cache => cache.addAll(FILES.map(file => new Request(file, { cache: 'reload' })))));
});

addEventListener('activate', event => {
  // Other pages may keep things in the same place, so only remove what is ours.
  event.waitUntil(caches.keys().then(names => Promise.all(
    names.filter(name => name.startsWith('qr-reader-') && name !== CACHE).map(name => caches.delete(name)))));
});

addEventListener('fetch', event => {
  const { request } = event;
  event.respondWith(caches.match(request.mode === 'navigate' ? './' : request, { cacheName: CACHE }).then(kept => kept || fetch(request)));
});
