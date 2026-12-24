/*
 * From a file to the stream of bytes that goes into the codes, and the keys for it.
 *
 * The stream is a 5-byte head followed by records:
 *
 *   head      0 = plain or 1 = encrypted, then the PBKDF2 iteration count (4 bytes)
 *   record 0  JSON with the file's name, size, SHA-256 and block size
 *   record n  the nth block of the file, compressed if that makes it smaller
 *
 *   plain record      length and flag (4), CRC-32 (4), body
 *   encrypted record  length and flag (4), nonce (12), tag (16), AES-256-GCM body
 *
 * Because each block is packed on its own, any part of the stream can be produced on
 * demand. A file of many gigabytes is never held in memory.
 *
 * The transfer id is 10 bytes. Encrypted: the 8-byte PBKDF2 salt, then a 2-byte check.
 * Plain: the first 10 bytes of the digest that check is taken from. The same file gives
 * the same codes again (for the same salt), so an interrupted transfer can be resumed.
 */
(function (root) {
  'use strict';
  var SQ = root.SQ = root.SQ || {};

  var BLOCK = 262144, HEAD = 5, PACKED = 0x80000000;

  // PBKDF2 rounds for new transfers. The count travels with the file, so it can be raised.
  SQ.passwordRounds = 600000;

  // Like setTimeout(work, 0), except that browsers do not slow it down in background tabs.
  function soon(work) {
    if (typeof MessageChannel === 'undefined') {
      setTimeout(work, 0);
      return;
    }
    var channel = new MessageChannel();
    channel.port1.onmessage = function () {
      channel.port1.close();
      work();
    };
    channel.port2.postMessage(0);
  }

  // ---- Keys ----

  /*
   * Runs PBKDF2 and calls done(master key). The browser's own version gives the same result
   * as ours, and is hundreds of times faster where scripts are not compiled for safety.
   * Ours runs in short steps so the page stays alive.
   */
  function stretch(password, salt, iterations, progress, done) {
    function ourselves() {
      var work = new SQ.Pbkdf2(password, salt, iterations);
      (function next() {
        if (work.step(20000)) {
          done(work.key());
          return;
        }
        progress(1 - work.left / iterations);
        soon(next);
      })();
    }
    var subtle = root.crypto && root.crypto.subtle;
    progress(0);
    if (!subtle) {
      ourselves();
      return;
    }
    subtle.importKey('raw', password, { name: 'PBKDF2' }, false, ['deriveBits']).then(function (key) {
      return subtle.deriveBits({ name: 'PBKDF2', hash: 'SHA-256', salt: salt, iterations: iterations }, key, 256);
    }).then(function (bits) { done(new Uint8Array(bits)); }, ourselves);
  }

  /*
   * Turns a password into keys and calls done(keys).
   * keys.box encrypts; keys.nonce derives each nonce from the data it protects. A
   * nonce can then only repeat for identical data, even when a salt is used again.
   */
  function deriveKeys(password, salt, iterations, progress, done) {
    if (password.normalize) password = password.normalize('NFC');
    stretch(SQ.utf8Encode(password), salt, iterations, progress, function (master) {
      done({
        box: new SQ.Aes256Gcm(SQ.hmac(master, [SQ.utf8Encode('SQ2 encrypt')])),
        nonce: SQ.hmac(master, [SQ.utf8Encode('SQ2 nonce')])
      });
    });
  }

  // ---- Records ----

  // The record's position and length are authenticated, so records cannot be swapped.
  function recordLabel(index, lengthAndFlag) {
    var label = new Uint8Array(8);
    SQ.putU32(label, 0, index);
    SQ.putU32(label, 4, lengthAndFlag);
    return label;
  }

  function sealRecord(keys, index, body, packed) {
    var label = recordLabel(index, body.length + (packed ? PACKED : 0)), check;
    if (!keys) {
      check = new Uint8Array(4);
      SQ.putU32(check, 0, SQ.crc32(body, SQ.crc32(label)));
      return SQ.concat([label.subarray(4), check, body]);
    }
    var nonce = SQ.hmac(keys.nonce, [label, body]).subarray(0, 12);
    var sealed = keys.box.encrypt(nonce, body, label);
    return SQ.concat([label.subarray(4), nonce, sealed.tag, sealed.data]);
  }

  function recordOverhead(encrypted) {
    return encrypted ? 32 : 8;
  }

  // Returns { body, packed }, or null if the key is wrong or the record is damaged.
  function openRecord(keys, index, record) {
    var lengthAndFlag = SQ.getU32(record, 0), label = recordLabel(index, lengthAndFlag), body;
    if (keys) {
      body = keys.box.decrypt(record.subarray(4, 16), record.subarray(32), record.subarray(16, 32), label);
    } else {
      body = record.subarray(8);
      if (SQ.crc32(body, SQ.crc32(label)) !== SQ.getU32(record, 4)) body = null;
    }
    return body && { body: body, packed: lengthAndFlag >= PACKED };
  }

  function streamHead(iterations) {
    var head = new Uint8Array(HEAD);
    head[0] = iterations ? 1 : 0;
    SQ.putU32(head, 1, iterations);
    return head;
  }

  // ---- The file as a stream ----

  function readBlob(blob, start, end, done) {
    var reader = new FileReader();
    reader.onload = function () { done(null, new Uint8Array(reader.result)); };
    reader.onerror = function () { done(new Error('The file can no longer be read. Was it moved or changed?')); };
    reader.readAsArrayBuffer(blob.slice(start, end));
  }

  /*
   * Reads the whole file once to learn its checksum and how well each block packs.
   *
   *   options   { name, password, salt }: password '' means no encryption, salt is only
   *             given to repeat an earlier transfer
   *   progress  called with (0..1, 'key' or 'file')
   *   done      called with (error) or (null, stream)
   *
   * Returns a function that cancels the work.
   */
  function openStream(blob, options, progress, done) {
    var cancelled = false, salt = null, rounds = SQ.passwordRounds;

    function start(keys) {
      var hash = new SQ.Sha256(), count = Math.ceil(blob.size / BLOCK);
      var ends = [], total = 0; // where each block's record ends, counted from record 1
      (function next(i) {
        if (cancelled) return;
        if (i === count) {
          finish(keys, hash, ends, total);
          return;
        }
        progress(i / count, 'file');
        readBlob(blob, i * BLOCK, Math.min(blob.size, (i + 1) * BLOCK), function (error, raw) {
          if (cancelled) return;
          if (error) { done(error); return; }
          hash.update(raw);
          var packed = SQ.deflate(raw);
          total += recordOverhead(!!keys) + (packed || raw).length;
          ends.push(total);
          next(i + 1);
        });
      })(0);
    }

    function finish(keys, hash, ends, total) {
      var head = streamHead(keys ? rounds : 0);
      var about = SQ.utf8Encode(JSON.stringify({
        name: options.name, size: blob.size, sha256: SQ.toHex(hash.digest()), block: BLOCK
      }));
      var first = SQ.concat([head, sealRecord(keys, 0, about, false)]);
      var length = first.length + total, lengthBytes = new Uint8Array(8);
      SQ.putU32(lengthBytes, 0, Math.floor(length / 0x100000000));
      SQ.putU32(lengthBytes, 4, length % 0x100000000);
      var digest = SQ.sha256(SQ.concat([first, lengthBytes]));
      var id = keys ? SQ.concat([salt, digest.subarray(0, 2)]) : digest.subarray(0, 10);
      done(null, new Stream(blob, keys, first, ends, length, SQ.base32Encode(id)));
    }

    if (options.password) {
      salt = options.salt;
      if (!salt) {
        salt = new Uint8Array(8);
        (root.crypto || root.msCrypto).getRandomValues(salt);
      }
      deriveKeys(options.password, salt, rounds, function (part) {
        if (!cancelled) progress(part, 'key');
      }, function (keys) {
        if (!cancelled) start(keys);
      });
    } else {
      start(null);
    }
    return function () { cancelled = true; };
  }

  function Stream(blob, keys, first, ends, length, id) {
    this.blob = blob;
    this.keys = keys;
    this.first = first;
    this.ends = ends;
    this.length = length;
    this.id = id;
    this.cached = -1;
    this.cache = null;
  }

  // Calls done(error, bytes). Anything past the end of the stream reads as zeros.
  Stream.prototype.read = function (start, length, done) {
    var out = new Uint8Array(length), self = this, base = this.first.length;
    if (start < base) out.set(this.first.subarray(start, start + length));

    // Find the first record that reaches past `start`.
    var low = 0, high = this.ends.length;
    while (low < high) {
      var middle = low + high >> 1;
      if (base + this.ends[middle] <= start) low = middle + 1;
      else high = middle;
    }
    (function next(i) {
      var from = i ? base + self.ends[i - 1] : base;
      if (i >= self.ends.length || from >= start + length) {
        done(null, out);
        return;
      }
      self.record(i, function (error, record) {
        if (error) { done(error); return; }
        var skip = Math.max(0, start - from), at = from + skip - start;
        out.set(record.subarray(skip, skip + length - at), at);
        next(i + 1);
      });
    })(low);
  };

  // Makes the record of block i, the same way every time. Keeps the last one.
  Stream.prototype.record = function (i, done) {
    var self = this, length = this.ends[i] - (i ? this.ends[i - 1] : 0);
    if (this.cached === i) {
      done(null, this.cache);
      return;
    }
    readBlob(this.blob, i * BLOCK, Math.min(this.blob.size, (i + 1) * BLOCK), function (error, raw) {
      if (error) { done(error); return; }
      var stored = length === recordOverhead(!!self.keys) + raw.length;
      var record = sealRecord(self.keys, i + 1, stored ? raw : SQ.deflate(raw) || raw, !stored);
      if (record.length !== length) {
        done(new Error('The file changed while it was being sent. Please start again.'));
        return;
      }
      self.cached = i;
      self.cache = record;
      done(null, record);
    });
  };

  SQ.soon = soon;
  SQ.deriveKeys = deriveKeys;
  SQ.sealRecord = sealRecord;
  SQ.openRecord = openRecord;
  SQ.recordOverhead = recordOverhead;
  SQ.openStream = openStream;
})(typeof self !== 'undefined' ? self : globalThis);
