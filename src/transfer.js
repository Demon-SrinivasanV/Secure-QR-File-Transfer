/*
 * One file on its way out. This is the whole maker except for drawing on the screen,
 * and the part to call when building it into another application:
 *
 *   SQ.openTransfer(file, options, progress, function (error, transfer) {
 *     transfer.load([1, 2], function (error) {
 *       var text = transfer.text(1, 1, 2, 0);       // code 1, first of 2 on screen 0
 *       var qr = SQ.qrEncode(text, version, 'L');   // { size, modules }
 *     });
 *   });
 */
(function (root) {
  'use strict';
  var SQ = root.SQ = root.SQ || {};

  var KEEP = 64; // groups held in memory, at most 23 MB
  var MOST = 99999999; // codes in one transfer

  /*
   *   file      a File or Blob
   *   options   name      file name to send along
   *             password  '' to send without encryption
   *             chars     characters per code, from SQ.qrCapacity
   *             spare     spare codes, in percent
   *             resume    resume code of an earlier transfer, to get the same codes again
   *                       (chars and spare are then ignored)
   *   progress  called with (0..1, 'key' or 'file') while the file is read through
   *   done      called with (error) or (null, transfer)
   *
   * Returns a function that cancels the work.
   */
  function openTransfer(file, options, progress, done) {
    var earlier = null;
    if (options.resume) {
      earlier = parseResumeCode(options.resume);
      if (!earlier) {
        done(new Error('That resume code is incomplete or mistyped.'));
        return function () {};
      }
    }
    return SQ.openStream(file, {
      name: options.name,
      password: options.password,
      salt: earlier && SQ.base32Decode(earlier.id).subarray(0, 8)
    }, progress, function (error, stream) {
      if (error) { done(error); return; }
      if (earlier && stream.id !== earlier.id) {
        done(new Error('This does not match the earlier transfer. Choose the same file and enter the same password.'));
        return;
      }
      var plan = earlier ? {
        chunkSize: earlier.chunkSize,
        layout: SQ.Layout.forChunks(Math.ceil(stream.length / earlier.chunkSize), earlier.spare)
      } : SQ.plan(stream.length, options.chars, options.spare);
      if (plan && plan.layout.total <= MOST) done(null, new Transfer(stream, plan));
      else done(new Error('The file is too large for codes of this size.'));
    });
  }

  function Transfer(stream, plan) {
    this.id = stream.id;
    this.length = stream.length;
    this.layout = plan.layout;
    this.total = plan.layout.total;
    this.chunkSize = plan.chunkSize;
    this.chars = SQ.charsNeeded(plan.layout, plan.chunkSize); // what the QR code must hold
    this.resumeCode = resumeCode(stream.id, plan.chunkSize, plan.layout.spare);
    this.stream = stream;
    this.groups = {};
    this.recent = [];  // group numbers, the longest unused first
    this.waiting = []; // { group, done } still to be read, one at a time
    this.reading = false;
  }

  // Gets the data behind some code numbers ready for text(). Calls done(error), at
  // once if everything is there already.
  Transfer.prototype.load = function (numbers, done) {
    var self = this, need = [], i;
    for (i = 0; i < numbers.length; i++) {
      var g = this.layout.locate(numbers[i]).group;
      if (need.indexOf(g) < 0) need.push(g);
    }
    (function next(i) {
      if (i === need.length) { done(null); return; }
      self.loadGroup(need[i], function (error) {
        if (error) done(error);
        else next(i + 1);
      });
    })(0);
  };

  Transfer.prototype.loadGroup = function (g, done) {
    var at = this.recent.indexOf(g);
    if (at >= 0) {
      this.recent.push(this.recent.splice(at, 1)[0]);
      done(null);
      return;
    }
    this.waiting.push({ group: g, done: done });
    this.readNext();
  };

  Transfer.prototype.readNext = function () {
    if (this.reading || !this.waiting.length) return;
    var self = this, job = this.waiting.shift(), g = job.group, layout = this.layout;
    this.reading = true;
    function finish(error) {
      self.reading = false;
      job.done(error); // may well ask for the next group
      self.readNext();
    }
    if (this.groups[g]) { finish(null); return; } // asked for twice
    this.stream.read(layout.firstChunk(g) * this.chunkSize, layout.size(g) * this.chunkSize, function (error, data) {
      if (!error) {
        self.groups[g] = data;
        self.recent.push(g);
        if (self.recent.length > KEEP) delete self.groups[self.recent.shift()];
      }
      finish(error);
    });
  };

  // The same file cut into codes of another size. Nothing has to be read again, but the
  // numbering changes, so the reader treats it as a new transfer. Null if too small.
  Transfer.prototype.replan = function (chars, spare) {
    var plan = SQ.plan(this.length, chars, spare);
    return plan && plan.layout.total <= MOST ? new Transfer(this.stream, plan) : null;
  };

  // The text for one code, shown as number `place` of `places` on its screen. Screens
  // are numbered in the order they are shown.
  // Null if load() has not been called for it, or too long ago.
  Transfer.prototype.text = function (number, place, places, screen) {
    var at = this.layout.locate(number), data = this.groups[at.group], size = this.layout.size(at.group);
    if (!data) return null;
    return SQ.frameText({
      number: number, total: this.total, spare: this.layout.spare, place: place, places: places, screen: screen, id: this.id,
      data: at.part < size ? data.subarray(at.part * this.chunkSize, (at.part + 1) * this.chunkSize)
                           : SQ.spareChunk(data, this.chunkSize, at.part - size)
    });
  };

  /*
   * Which of the places on the screen a code should take: `i` says which of the codes on
   * that screen it is, and `screen` and `pass` which screen in which pass. All count from 0,
   * and so do the places, row by row.
   *
   * It is another place on every screen and in every pass. If part of the screen can never
   * be read, because of a reflection or because the camera does not see it all, that costs
   * each group of codes only a few, and the next pass shows them somewhere else: one row
   * and one column further on.
   */
  function placeOnScreen(i, screen, pass, columns, rows) {
    var further = columns > 1 ? columns + 1 : 1; // in a single column there is only the next row
    return (i + screen + pass * further) % (columns * rows);
  }

  // ---- Resume codes: transfer id, chunk size, spares ----

  function resumeCode(id, chunkSize, spare) {
    return id.replace(/(.{4})/g, '$1-') + chunkSize + '-' + spare;
  }

  function parseResumeCode(text) {
    var m = /^((?:[^-]*-){4,})(\d{1,4})-(\d{1,3})$/.exec(text.replace(/\s+/g, ''));
    var id = m && SQ.base32Decode(m[1]);
    if (!id || id.length !== 10 || +m[2] < 1 || +m[3] > 128) return null;
    return { id: SQ.base32Encode(id), chunkSize: +m[2], spare: +m[3] };
  }

  SQ.openTransfer = openTransfer;
  SQ.placeOnScreen = placeOnScreen;
  SQ.resumeCode = resumeCode;
})(typeof self !== 'undefined' ? self : globalThis);
