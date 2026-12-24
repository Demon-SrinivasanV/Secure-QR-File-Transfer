/*
 * Where received data is kept until the file is complete.
 *
 * Normally that is the browser's own database on this computer (IndexedDB), so nothing
 * is lost when the page is closed or crashes halfway through a long transfer, and large
 * files need not fit in memory. If the browser does not allow it, memory has to do.
 *
 * A group of codes is kept in parts, one for each code, or as a whole once it is complete.
 * Lists of parts look like [[group, [[part, data], ...]], ...].
 */
(function (root) {
  'use strict';
  const SQ = root.SQ = root.SQ || {};

  class MemoryStore {
    constructor() {
      this.groups = new Map(); // key/group -> data
      this.parts = new Map(); // key/group -> array of data
    }
    async load() { return []; }
    putTransfer() {}
    putParts(key, list) {
      for (const [group, parts] of list) {
        const name = key + '/' + group;
        if (!this.parts.has(name)) this.parts.set(name, []);
        for (const [part, data] of parts) this.parts.get(name)[part] = data;
      }
    }
    putGroup(key, group, bytes) {
      this.dropGroup(key, group);
      this.groups.set(key + '/' + group, bytes);
    }
    async getGroup(key, group) { return this.groups.get(key + '/' + group); }
    async getParts(key, group) { return (this.parts.get(key + '/' + group) || []).slice(); }
    dropGroup(key, group) {
      this.groups.delete(key + '/' + group);
      this.parts.delete(key + '/' + group);
    }
    remove(key) {
      for (const map of [this.groups, this.parts]) {
        for (const name of map.keys()) if (name.startsWith(key + '/')) map.delete(name);
      }
    }
  }

  const settled = request => new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
  // Every key that starts with these values.
  const under = (...start) => IDBKeyRange.bound(start, [...start, []]);

  class DiskStore {
    // `failed` is called when something cannot be written, most likely because the disk
    // is full. Whatever that was stays in memory, so the transfer can still go on.
    static async open(failed) {
      const request = indexedDB.open('qr-reader', 1);
      request.onupgradeneeded = () => {
        const db = request.result;
        db.createObjectStore('transfers', { keyPath: 'key' });
        db.createObjectStore('groups'); // [transfer key, group] -> data of a complete group
        db.createObjectStore('parts'); // [transfer key, group, part] -> data of one code
      };
      // On a slow and busy computer this may take a minute. Some versions of Safari never answer.
      const tooLate = new Promise((resolve, reject) => setTimeout(reject, 120000, new Error('The database does not answer')));
      const store = new DiskStore();
      store.db = await Promise.race([settled(request), tooLate]);
      store.failed = failed;
      store.memory = new MemoryStore();
      store.writing = new MemoryStore();
      return store;
    }

    // Runs work(...object stores). What cannot be written goes to otherwise().
    write(names, work, otherwise = () => {}) {
      return new Promise(resolve => {
        const fail = error => {
          otherwise();
          this.failed(error);
          resolve();
        };
        try {
          const transaction = this.db.transaction(names, 'readwrite');
          transaction.oncomplete = resolve;
          transaction.onabort = () => fail(transaction.error);
          work(...names.map(name => transaction.objectStore(name)));
          if (transaction.commit) transaction.commit(); // or it would be lost if the page is being closed
        } catch (error) { // the browser has closed the database
          fail(error);
        }
      });
    }

    // Resolves to the results of the requests that ask(object store) makes. Undefined if
    // the database is no longer there.
    async read(name, ask) {
      let store;
      try {
        store = this.db.transaction([name]).objectStore(name);
      } catch {
        return [];
      }
      return Promise.all(ask(store).map(settled));
    }

    // Everything from earlier visits, in the form that Incoming takes.
    async load() {
      const [transfers] = await this.read('transfers', store => [store.getAll()]), out = [];
      for (const about of transfers) {
        out.push({ ...about, groups: (await this.keys('groups', about.key)).map(([group]) => group), parts: await this.keys('parts', about.key) });
      }
      return out;
    }

    // What follows the transfer key in all keys of that transfer. There may be millions, so
    // this gets them in portions.
    async keys(name, key, portion = 20000) {
      const out = [];
      for (let after = [key]; after;) {
        const range = IDBKeyRange.bound(after, [key, []], true), [some] = await this.read(name, store => [store.getAllKeys(range, portion)]);
        for (const [, ...rest] of some) out.push(rest);
        after = some.length === portion && some[portion - 1];
      }
      return out;
    }

    putTransfer(about) {
      return this.write(['transfers'], transfers => transfers.put(about));
    }
    putParts(key, list) {
      return this.write(['parts'], store => {
        for (const [group, parts] of list) for (const [part, data] of parts) store.put(data, [key, group, part]);
      }, () => this.memory.putParts(key, list));
    }
    async putGroup(key, group, bytes) {
      this.writing.putGroup(key, group, bytes);
      await this.write(['groups', 'parts'], (groups, parts) => {
        groups.put(bytes, [key, group]);
        parts.delete(under(key, group));
      }, () => this.memory.putGroup(key, group, bytes));
      this.writing.dropGroup(key, group);
    }
    // Some disks take seconds to write, so a group can be had before that is done. Memory
    // comes last in these two: it is where data ends up if writing it fails, and the
    // database answers only after it has written everything from before the question.
    async getGroup(key, group) {
      const early = await this.writing.getGroup(key, group);
      if (early) return early;
      const [bytes] = await this.read('groups', store => [store.get([key, group])]);
      return bytes || this.memory.getGroup(key, group);
    }
    async getParts(key, group) {
      const range = under(key, group), [keys = [], data] = await this.read('parts', store => [store.getAllKeys(range), store.getAll(range)]);
      const out = await this.memory.getParts(key, group);
      keys.forEach(([, , part], i) => { out[part] = data[i]; });
      return out;
    }
    dropGroup(key, group) {
      this.memory.dropGroup(key, group);
      this.writing.dropGroup(key, group);
      return this.write(['groups', 'parts'], (groups, parts) => {
        groups.delete([key, group]);
        parts.delete(under(key, group));
      });
    }
    remove(key) {
      this.memory.remove(key);
      this.writing.remove(key);
      return this.write(['transfers', 'groups', 'parts'], (transfers, groups, parts) => {
        transfers.delete(key);
        groups.delete(under(key));
        parts.delete(under(key));
      });
    }
  }

  SQ.MemoryStore = MemoryStore;
  SQ.DiskStore = DiskStore;
})(typeof self !== 'undefined' ? self : globalThis);
