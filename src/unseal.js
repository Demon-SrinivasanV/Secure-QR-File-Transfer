/*
 * The reverse of container.js: turns the received stream back into the file, one block
 * at a time, and checks everything on the way. Runs in the reader only.
 */
(function (root) {
  'use strict';
  const SQ = root.SQ = root.SQ || {};

  const HEAD = 5, MOST_ITERATIONS = 1e7;

  // Part of the stream arrived damaged. `start` and `end` say where.
  class DamagedError extends Error {
    constructor(start, end) {
      super('Some of the received data is damaged.');
      this.start = start;
      this.end = end;
    }
  }
  class PasswordError extends Error {}

  /*
   *   read      async (start, length) => bytes of the stream
   *   id        the transfer id
   *   password  '' if none was given
   *   progress  called with 0..1 while the key is being worked out
   *
   * Resolves to { name, size, sha256, blocks }, where blocks() gives out the file piece
   * by piece and throws at the end if the checksum is wrong. Throws PasswordError if a
   * password is needed or wrong.
   */
  async function openSealed(read, id, password, progress = () => {}) {
    const head = await read(0, HEAD), encrypted = head[0] === 1;
    if (head[0] > 1) throw new Error('These codes were made by a newer version of the QR maker.');
    let keys = null;
    if (encrypted) {
      const iterations = SQ.getU32(head, 1);
      if (iterations < 1 || iterations > MOST_ITERATIONS) throw new DamagedError(0, HEAD);
      if (!password) throw new PasswordError('This file is encrypted. Enter the password.');
      const salt = SQ.base32Decode(id).subarray(0, 8);
      keys = await new Promise(done => SQ.deriveKeys(password, salt, iterations, progress, done));
    }

    let position = HEAD, index = 0;
    // Opens the record at `position`. Resolves to null if it is not what was sealed.
    async function next(mostBytes) {
      const start = position, overhead = SQ.recordOverhead(encrypted);
      const length = SQ.getU32(await read(start, 4), 0) & 0x7fffffff;
      if (length > mostBytes) throw new DamagedError(start, start + 4);
      position = start + overhead + length;
      return SQ.openRecord(keys, index++, await read(start, overhead + length));
    }

    const header = await next(1 << 20), first = position;
    if (!header) throw encrypted ? new PasswordError('Wrong password.') : new DamagedError(HEAD, first);
    const about = JSON.parse(SQ.utf8Decode(header.body));
    return {
      name: about.name, size: about.size, sha256: about.sha256,
      async *blocks() {
        const hash = new SQ.Sha256();
        position = first;
        index = 1;
        for (let done = 0; done < about.size;) {
          const length = Math.min(about.block, about.size - done), start = position;
          const record = await next(length);
          let data = null;
          try {
            data = record && (record.packed ? SQ.inflate(record.body, length) : record.body);
          } catch {}
          if (!data || data.length !== length) throw new DamagedError(start, position);
          hash.update(data);
          done += length;
          yield data;
        }
        if (SQ.toHex(hash.digest()) !== about.sha256) {
          throw new Error('The file does not match its checksum. It was probably changed while it was being sent.');
        }
      }
    };
  }

  SQ.openSealed = openSealed;
  SQ.DamagedError = DamagedError;
  SQ.PasswordError = PasswordError;
})(typeof self !== 'undefined' ? self : globalThis);
