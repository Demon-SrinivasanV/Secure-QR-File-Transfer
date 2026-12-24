/*
 * The maker's user interface: choose a file, then play its codes on the screen.
 *
 *   SQ.mountMaker(element)         shows the whole maker inside an element
 *   SQ.mountMaker(element, file)   the same, with a File or Blob already chosen
 *
 * Both return a function that takes the maker away again.
 */
(function (root) {
  'use strict';
  var SQ = root.SQ = root.SQ || {}, document = root.document;

  /*
   * What each way of recording can take. `lines` is the height of the picture it records.
   * A module (the small squares that codes are made of) should be about 5 pixels wide in
   * there, which is twice what the reader needs in good conditions. A screen recorder
   * sees the pixels of the screen itself, and 3 of those per module are plenty.
   * `speed` is how many screens to show per second.
   */
  var CAPTURES = {
    phone: { lines: 1080, speed: 6 },
    sharp: { lines: 2160, speed: 8 },
    recorder: { speed: 8 }
  };
  var SPEEDS = [0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15];
  var LEVEL = 'L', GAP = 4, BAR = 64, MOST_CODES = 35;

  var SETUP =
    '<div class="qrm-name"><span class="qrm-mark"><i></i></span>QR maker</div>' +
    '<div class="qrm-setup"><div class="qrm-form">' +
      '<h1>Turn a file into QR codes</h1>' +
      '<p>The codes play on this screen. Film them, and the QR reader on your own device puts the file back together. ' +
        'The maker itself never connects to anything.</p>' +
      '<div class="qrm-field"><div class="qrm-label">File</div>' +
        '<div class="qrm-drop" data-id="drop"><span data-id="filename">Choose a file, or drop it here</span>' +
        '<input type="file" data-id="file" aria-label="File"></div></div>' +
      '<div class="qrm-field"><label for="qrm-password">Password</label>' +
        '<div class="qrm-password"><input type="password" id="qrm-password" data-id="password" autocomplete="new-password">' +
        '<button type="button" data-id="reveal">Show</button></div>' +
        '<p class="qrm-note">Encrypts the file and its name. Leave it empty to send the file as it is.</p></div>' +
      '<fieldset class="qrm-field"><legend>What will record this screen?</legend>' +
        '<label class="qrm-choice"><input type="radio" name="qrm-capture" value="phone" checked><span>Phone or webcam' +
          '<small>Hold it sideways, so the codes fill the picture</small></span><b data-id="time-phone"></b></label>' +
        '<label class="qrm-choice"><input type="radio" name="qrm-capture" value="sharp"><span>Phone filming in 4K' +
          '<small>On a stand. Smaller codes, so more of them</small></span><b data-id="time-sharp"></b></label>' +
        '<label class="qrm-choice"><input type="radio" name="qrm-capture" value="recorder"><span>Screen recorder or screenshots' +
          '<small>Captures the screen directly, at full size</small></span><b data-id="time-recorder"></b></label>' +
      '</fieldset>' +
      '<div class="qrm-field" data-id="resume-field" hidden><label for="qrm-resume">Resume code</label>' +
        '<input type="text" id="qrm-resume" data-id="resume" autocomplete="off" spellcheck="false" size="30">' +
        '<p class="qrm-note">The reader shows it next to an unfinished transfer. Choose the same file and password as before, ' +
          'and the codes come out the same.</p></div>' +
      '<div class="qrm-error" data-id="error" role="alert" hidden></div>' +
      '<div data-id="working" hidden><div class="qrm-progress"><i data-id="done"></i></div><p data-id="doing"></p>' +
        '<button type="button" data-id="cancel">Cancel</button></div>' +
      '<div data-id="ready"><p><button type="button" class="qrm-main" data-id="make" disabled>Make QR codes</button></p>' +
        '<p><button type="button" class="qrm-link" data-id="continue">Continue an earlier transfer</button></p></div>' +
    '</div><div class="qrm-preview"><canvas data-id="preview" aria-hidden="true"></canvas><p data-id="estimate"></p></div></div>';

  var STAGE =
    '<canvas data-id="screen" role="img" aria-label="QR codes"></canvas>' +
    '<div class="qrm-bar" data-id="bar">' +
      '<div class="qrm-more" data-id="more" hidden>' +
        '<label>Codes per screen<select data-id="count"></select></label>' +
        '<label>Spare codes<select data-id="spare"><option value="0">None</option><option value="10">10%</option>' +
          '<option value="25">25%</option><option value="50">50%</option><option value="100">100%</option></select></label>' +
        '<div class="qrm-row"><button type="button" data-id="bigger">Bigger codes</button><button type="button" data-id="smaller">Smaller codes</button></div>' +
        '<p>Use bigger codes if the reader struggles. Changing the size or the spares changes the numbering, so the reader starts over.</p>' +
        '<p data-id="about"></p>' +
        '<p>Resume code<br><code data-id="code"></code></p>' +
      '</div>' +
      '<div class="qrm-error" data-id="problem" role="alert" hidden></div>' +
      '<div class="qrm-numbers" data-id="numbers"></div>' +
      '<button type="button" data-id="back" title="Previous (left arrow)">Back</button>' +
      '<button type="button" class="qrm-main" data-id="play" title="Space bar">Play</button>' +
      '<button type="button" data-id="next" title="Next (right arrow)">Next</button>' +
      '<label>Per second<select data-id="speed"></select></label>' +
      '<label>Show only<input type="text" class="qrm-only" data-id="only" placeholder="17, 23-25" autocomplete="off" spellcheck="false"></label>' +
      '<button type="button" data-id="all" hidden>Show all</button>' +
      '<span class="qrm-gap"></span>' +
      '<button type="button" data-id="settings">Settings</button>' +
      '<button type="button" data-id="full">Full screen</button>' +
      '<button type="button" data-id="close">Close</button>' +
    '</div>';

  // ---- Small helpers ----

  function pixelRatio() {
    return root.devicePixelRatio || 1;
  }

  // Without the scrollbar of the page behind. On a Mac it floats above the page, but on
  // Windows and Linux it takes some of the width and would cover the outermost codes.
  function windowWidth() {
    return document.documentElement.clientWidth || root.innerWidth;
  }

  function group(n) { // 1234567 -> 1,234,567
    return String(n).replace(/\B(?=(\d{3})+$)/g, ',');
  }

  function fileSize(bytes) {
    if (bytes < 1000) return bytes + ' bytes';
    var units = ['KB', 'MB', 'GB', 'TB'], i = -1;
    do { bytes /= 1000; i++; } while (bytes >= 999.5 && i < 3);
    return (bytes < 10 ? bytes.toFixed(1) : Math.round(bytes)) + ' ' + units[i];
  }

  function duration(seconds) {
    if (seconds < 1.5) return '1 second';
    if (seconds < 90) return Math.round(seconds) + ' seconds';
    if (seconds < 5400) return Math.round(seconds / 60) + ' minutes';
    return (seconds / 3600).toFixed(1) + ' hours';
  }

  function versionFor(chars) {
    for (var v = 1; v <= 40; v++) if (SQ.qrCapacity(v, LEVEL) >= chars) return v;
    return 0;
  }

  // The size of a module on the screen, in pixels, that suits a way of recording. If the
  // window nearly fills the screen, whoever films it will take in the whole screen.
  function moduleSize(capture) {
    var height = root.innerHeight, filmed = Math.max(height, Math.min(root.screen.height, height * 1.2));
    return capture.lines ? Math.max(3, Math.round(filmed * pixelRatio() * 5 / capture.lines)) : 3;
  }

  /*
   * Finds the arrangement of codes that shows the most data at a time.
   *
   *   width, height  space available, in screen pixels
   *   least          how large a module must be, in pixels
   *   version        a fixed QR version, or 0 to choose one
   *   count          a fixed number of codes per screen, or 0 to choose
   *
   * Returns { version, columns, rows, scale }, scale being the size of a module.
   */
  function arrange(width, height, least, version, count) {
    var best = null, bestScore = -Infinity;
    for (var v = version || 8; v <= (version || 40); v++) {
      var cell = v * 4 + 17 + GAP;
      for (var rows = 1; rows <= MOST_CODES; rows++) {
        for (var columns = 1; rows * columns <= MOST_CODES; columns++) {
          var scale = Math.floor(Math.min(width / (columns * cell + GAP), height / (rows * cell + GAP)));
          if (scale < 1) break;
          if (count && rows * columns !== count) continue;
          // Slightly prefer small codes: if one cannot be read, less is lost.
          var data = rows * columns * SQ.qrCapacity(v, LEVEL) * (1 - v * 0.01);
          var score = scale >= least ? data + scale : scale - 1e6;
          if (score > bestScore) {
            bestScore = score;
            best = { version: v, columns: columns, rows: rows, scale: scale };
          }
        }
      }
    }
    // Too many codes for the screen, or a screen smaller than a single code.
    return best || (count ? arrange(width, height, least, version, 0) : { version: version || 8, columns: 1, rows: 1, scale: 1 });
  }

  // Paints codes ({ size, modules }, or null for an empty place) with one pixel per module.
  function paintCodes(canvas, codes, grid) {
    var cell = grid.version * 4 + 17 + GAP, width = grid.columns * cell + GAP, height = grid.rows * cell + GAP;
    canvas.width = width;
    canvas.height = height;
    var context = canvas.getContext('2d'), image = context.createImageData(width, height), data = image.data, i;
    for (i = 0; i < data.length; i++) data[i] = 255;
    for (var n = 0; n < codes.length; n++) {
      var code = codes[n];
      if (!code) continue;
      var left = n % grid.columns * cell + GAP, top = Math.floor(n / grid.columns) * cell + GAP;
      for (var y = 0, m = 0; y < code.size; y++) {
        for (var x = 0, o = ((top + y) * width + left) * 4; x < code.size; x++, m++, o += 4) {
          if (code.modules[m]) data[o] = data[o + 1] = data[o + 2] = 0;
        }
      }
    }
    context.putImageData(image, 0, 0);
  }

  // Copies a painted canvas onto another at a whole number of pixels per module.
  function enlarge(from, to, scale) {
    to.width = from.width * scale;
    to.height = from.height * scale;
    var context = to.getContext('2d');
    context.imageSmoothingEnabled = context.mozImageSmoothingEnabled = context.webkitImageSmoothingEnabled = context.msImageSmoothingEnabled = false;
    context.drawImage(from, 0, 0, to.width, to.height);
  }

  // ---- The maker ----

  function mountMaker(element, givenFile) {
    var setup = document.createElement('div'), stage = document.createElement('div'), ui = {};
    var file = null, capture = 'phone', cancelWork = null;

    setup.className = 'qrm';
    setup.innerHTML = SETUP;
    stage.className = 'qrm-stage';
    stage.innerHTML = STAGE;
    stage.hidden = true;
    setup.appendChild(stage);
    element.innerHTML = '';
    element.appendChild(setup);
    var named = setup.querySelectorAll('[data-id]');
    for (var i = 0; i < named.length; i++) ui[named[i].getAttribute('data-id')] = named[i];

    var outside = []; // listeners on things that outlive the maker
    function on(target, type, handler) {
      target.addEventListener(type, handler, false);
      if (target === root || target === document) outside.push([target, type, handler]);
    }
    function fail(where, message) {
      where.textContent = message || '';
      where.hidden = !message;
    }

    // ---- Choosing a file ----

    // How codes would be arranged on this screen, for one of the CAPTURES.
    function suggest(name) {
      var ratio = pixelRatio();
      return arrange(Math.floor(windowWidth() * ratio), Math.floor((root.innerHeight - BAR) * ratio), moduleSize(CAPTURES[name]), 0, 0);
    }

    function choose(chosen) {
      file = chosen;
      ui.filename.textContent = file.name ? file.name + ' (' + fileSize(file.size) + ')' : fileSize(file.size);
      ui.drop.className = 'qrm-drop qrm-chosen';
      ui.make.disabled = false;
      fail(ui.error);
      estimate();
    }

    // How long one pass of a file takes that does not compress. '' if it has too many codes.
    function passTime(name, grid, bytes) {
      var plan = SQ.plan(bytes, SQ.qrCapacity(grid.version, LEVEL), 10);
      return plan ? duration(Math.ceil(plan.layout.total / (grid.rows * grid.columns)) / CAPTURES[name].speed) : '';
    }

    function estimate() {
      var name, grid;
      for (name in CAPTURES) {
        grid = suggest(name);
        ui['time-' + name].textContent = file ? passTime(name, grid, file.size + 300) : '';
      }
      grid = suggest(capture);
      var count = grid.rows * grid.columns, codes = [], sample = 'QR MAKER ', time = file && passTime(capture, grid, file.size + 300);
      while (sample.length < SQ.qrCapacity(grid.version, LEVEL)) sample += (sample.length * 7919 % 2027).toString(36).toUpperCase();
      for (var n = 0; n < count; n++) {
        codes.push(SQ.qrEncode((n + sample).slice(0, SQ.qrCapacity(grid.version, LEVEL)), grid.version, LEVEL, n % 8));
      }
      var small = document.createElement('canvas');
      paintCodes(small, codes, grid);
      enlarge(small, ui.preview, 3);
      ui.estimate.textContent = (count === 1 ? 'One code' : count + ' codes') + ' at a time, ' + CAPTURES[capture].speed + ' times a second.' +
        (time ? ' This file takes at most ' + time + ', less if it compresses well.' : file ? ' This file is too large for them.' : '') +
        ' Nothing moves until you press Play, so there is time to aim the camera.';
    }

    on(ui.file, 'click', function () { ui.file.value = ''; }); // so a file that was changed can be chosen again
    on(ui.file, 'change', function () {
      if (ui.file.files.length) choose(ui.file.files[0]);
    });
    on(ui.file, 'focus', function () { ui.drop.className += ' qrm-focus'; });
    on(ui.file, 'blur', function () { ui.drop.className = ui.drop.className.replace(' qrm-focus', ''); });
    on(setup, 'dragover', function (event) {
      event.preventDefault();
      if (ui.drop.className.indexOf('qrm-over') < 0) ui.drop.className += ' qrm-over';
    });
    on(setup, 'dragleave', function () { ui.drop.className = ui.drop.className.replace(' qrm-over', ''); });
    on(setup, 'drop', function (event) {
      event.preventDefault();
      ui.drop.className = ui.drop.className.replace(' qrm-over', '');
      var dropped = event.dataTransfer.files, item = event.dataTransfer.items && event.dataTransfer.items[0];
      var entry = item && item.webkitGetAsEntry && item.webkitGetAsEntry();
      if (!stage.hidden || cancelWork || !dropped.length) return;
      if (dropped.length > 1) fail(ui.error, 'One file at a time, please. To send several, zip them into one first.');
      else if (entry && entry.isDirectory) fail(ui.error, 'That is a folder. Zip it first, then choose the zip file.');
      else choose(dropped[0]);
    });
    on(ui.reveal, 'click', function () {
      var hidden = ui.password.type === 'password';
      ui.password.type = hidden ? 'text' : 'password';
      ui.reveal.textContent = hidden ? 'Hide' : 'Show';
    });
    var radios = setup.querySelectorAll('[name=qrm-capture]');
    function pickCapture() {
      capture = this.value;
      estimate();
    }
    for (i = 0; i < radios.length; i++) on(radios[i], 'change', pickCapture);
    on(ui['continue'], 'click', function () {
      ui['resume-field'].hidden = !ui['resume-field'].hidden;
      if (ui['resume-field'].hidden) ui.resume.value = '';
      else ui.resume.focus();
    });

    // ---- Preparing it ----

    function working(state) {
      ui.working.hidden = !state;
      ui.ready.hidden = state;
      ui.file.disabled = ui.password.disabled = ui.resume.disabled = state;
    }

    on(ui.make, 'click', function () {
      var grid = suggest(capture), resume = ui.resume.value.replace(/\s+/g, '');
      fail(ui.error);
      working(true);
      cancelWork = SQ.openTransfer(file, {
        name: file.name || 'file',
        password: ui.password.value,
        chars: SQ.qrCapacity(grid.version, LEVEL),
        spare: 10,
        resume: resume
      }, function (part, what) {
        ui.done.style.width = Math.round(part * 100) + '%';
        ui.doing.textContent = what === 'key' ? 'Turning the password into a key' : 'Reading and compressing the file';
      }, function (error, transfer) {
        cancelWork = null;
        working(false);
        if (error) fail(ui.error, error.message);
        else openStage(transfer, !!resume);
      });
    });
    on(ui.cancel, 'click', function () {
      if (cancelWork) cancelWork();
      cancelWork = null;
      working(false);
    });

    // ---- Playing it ----

    var transfer = null, version = 0, grid = null, count = 0, spare = 10;
    var extra = 0; // pixels per module more than suggested, from "Bigger codes"
    var list = [], length = 0; // ranges of numbers to show, and how many that is
    var position = 0, playing = false, due = 0, pass = 1, awake = null;
    var ahead = null; // the next screen, painted in advance

    for (i = 0; i < SPEEDS.length; i++) ui.speed.add(new Option(SPEEDS[i], SPEEDS[i]));

    // The number at a position in the list of what to show.
    function numberAt(index) {
      for (var r = 0; r < list.length; r++) {
        var size = list[r][1] - list[r][0] + 1;
        if (index < size) return list[r][0] + index;
        index -= size;
      }
      return 0;
    }

    function numbersFrom(index, most) {
      var out = [];
      for (; out.length < most && index < length; index++) out.push(numberAt(index));
      return out;
    }

    // How large modules have to be in the window as it is now.
    function least() {
      return Math.max(2, moduleSize(CAPTURES[capture]) + extra);
    }

    function openStage(opened, resumed) {
      count = extra = 0;
      if (resumed) { // with as many spare codes as last time
        for (var i = 0; i < ui.spare.options.length; i++) {
          if (SQ.Layout.spareFor(opened.layout.chunks, +ui.spare.options[i].value) === opened.layout.spare) spare = +ui.spare.options[i].value;
        }
      }
      ui.speed.value = CAPTURES[capture].speed;
      stage.hidden = false;
      reserve(opened.total);
      // Only now is it known how much room the controls take.
      use(!resumed && opened.replan(SQ.qrCapacity(fit(0, least(), 0).version, LEVEL), spare) || opened);
      ui.play.focus();
    }

    // Keeps the controls from moving about when the numbers next to them grow.
    function reserve(total) {
      ui.numbers.style.minWidth = 0;
      label(group(total) + '\u2013' + group(total), ' of ' + group(total) + ', pass 9');
      ui.numbers.style.minWidth = ui.numbers.offsetWidth + 'px';
      label('\u00a0', '\u00a0'); // nothing to say until the first codes are painted
    }

    function label(numbers, rest) {
      ui.numbers.innerHTML = '';
      ui.numbers.appendChild(document.createTextNode(numbers));
      var small = document.createElement('small');
      small.appendChild(document.createTextNode(rest));
      ui.numbers.appendChild(small);
    }

    // Starts showing a transfer from its first code.
    function use(opened) {
      transfer = opened;
      version = versionFor(transfer.chars);
      var options = [1, 2, 3, 4, 6, 8, 9, 10, 12, 15, 18, 20, 24, 28, 30, 35];
      ui.count.options.length = 0;
      ui.count.add(new Option('Automatic', 0));
      for (var n = 0; n < options.length; n++) ui.count.add(new Option(options[n], options[n]));
      ui.count.value = count;
      ui.spare.value = spare;
      ui.only.value = '';
      reserve(transfer.total);
      showOnly([[1, transfer.total]]);
      ui.code.textContent = transfer.resumeCode;
    }

    function showOnly(ranges) {
      list = ranges;
      length = 0;
      for (var r = 0; r < list.length; r++) length += list[r][1] - list[r][0] + 1;
      ui.all.hidden = length === transfer.total;
      position = 0;
      pass = 1;
      layOut();
    }

    // The arrangement of `count` codes (0 for the best number) of one version (or the best).
    function fit(version, least, count) {
      var ratio = pixelRatio(), height = root.innerHeight - Math.max(BAR, ui.bar.offsetHeight);
      return arrange(Math.floor(windowWidth() * ratio), Math.floor(height * ratio), least, version, count);
    }

    function layOut() {
      if (stage.hidden) return;
      var size = least();
      fail(ui.problem);
      for (var i = 1; i < ui.count.options.length; i++) {
        // Modules of a single pixel are too small for any camera.
        ui.count.options[i].disabled = fit(version, size, +ui.count.options[i].value).scale < 2;
      }
      grid = fit(version, size, count);
      if (!count && grid.scale < size) {
        fail(ui.problem, 'The codes do not fit here at a size that a camera reads well. Make the window larger, or use a larger screen.');
        grid = fit(version, size, count); // the message takes some room
      }
      ahead = null;
      show();
    }

    // Loads and paints the screen that starts at `index`, then calls ready(screen).
    function paint(index, pass, ready) {
      var places = grid.rows * grid.columns, screen = Math.floor(index / places);
      var numbers = numbersFrom(index, places), forGrid = grid, forTransfer = transfer;
      transfer.load(numbers, function (error) {
        if (grid !== forGrid || transfer !== forTransfer) return; // changed meanwhile
        if (error) {
          pause();
          fail(ui.problem, error.message);
          return;
        }
        var codes = [], canvas = document.createElement('canvas');
        for (var n = 0; n < numbers.length; n++) {
          // The data looks random, so one mask is as good as another. Taking a different one
          // in each pass makes a code that was hard to read look different the next time.
          codes[SQ.placeOnScreen(n, screen, pass - 1, grid.columns, grid.rows)] =
            SQ.qrEncode(transfer.text(numbers[n], n + 1, numbers.length, screen), version, LEVEL, (numbers[n] + pass) % 8);
        }
        paintCodes(canvas, codes, grid);
        ready({ index: index, numbers: numbers, canvas: canvas });
      });
    }

    function show() {
      if (ahead && ahead.index === position) display(ahead);
      else paint(position, pass, display);
    }

    function display(screen) {
      if (screen.index !== position) return;
      var ratio = pixelRatio(), canvas = ui.screen, numbers = screen.numbers, last = numbers[numbers.length - 1];
      enlarge(screen.canvas, canvas, grid.scale);
      canvas.style.width = canvas.width / ratio + 'px';
      canvas.style.height = canvas.height / ratio + 'px';
      // Whole screen pixels, or the browser would blur the edges.
      canvas.style.left = Math.max(0, Math.floor((windowWidth() * ratio - canvas.width) / 2)) / ratio + 'px';
      canvas.style.top = Math.max(0, Math.floor(((root.innerHeight - ui.bar.offsetHeight) * ratio - canvas.height) / 2)) / ratio + 'px';
      var text = numbers.length === 1 ? group(last) : last - numbers[0] === numbers.length - 1
        ? group(numbers[0]) + '\u2013' + group(last) : group(numbers[0]) + ' \u2026 ' + group(last);
      label(text, ' of ' + group(transfer.total) + (pass > 1 ? ', pass ' + pass : ''));
      describe();
      ahead = null;
      paint(following(1), pass + (startsOver(1) ? 1 : 0), function (next) { ahead = next; });
      transfer.load(numbersFrom(position + grid.rows * grid.columns, 200), function () {});
    }

    function describe() {
      var places = grid.rows * grid.columns, screens = Math.ceil(length / places);
      ui.about.textContent = group(transfer.total) + (transfer.total === 1 ? ' code' : ' codes') + ' of ' + (version * 4 + 17) + ' \u00d7 ' + (version * 4 + 17) +
        ' modules, ' + places + ' at a time. One pass takes ' + duration(screens / ui.speed.value) + '.';
    }

    // Where the screen `steps` further on starts. Runs around at both ends.
    function following(steps) {
      var places = grid.rows * grid.columns, screens = Math.ceil(length / places);
      return ((Math.floor(position / places) + steps) % screens + screens) % screens * places;
    }

    // Whether going on by `steps` leads back to the start. A single screen just stays on.
    function startsOver(steps) {
      return steps > 0 && following(steps) <= position && length > grid.rows * grid.columns;
    }

    function move(steps) {
      if (startsOver(steps)) pass++;
      position = following(steps);
      show();
    }

    function tick(now) {
      if (!playing) return;
      if (now >= due - 4 && ahead) {
        var period = 1000 / ui.speed.value;
        due = Math.max(due + period, now + period / 2);
        move(1);
      }
      root.requestAnimationFrame(tick);
    }

    function play() {
      if (playing) return;
      playing = true;
      ui.play.textContent = 'Pause';
      ui.more.hidden = true;
      fail(ui.problem);
      due = 0;
      root.requestAnimationFrame(function (now) {
        due = now + 1000 / ui.speed.value;
        tick(now);
      });
      stayAwake();
    }

    function pause() {
      playing = false;
      ui.play.textContent = 'Play';
      if (awake) awake.release();
      awake = null;
    }

    // Stops the display from going dark, where the browser allows it.
    function stayAwake() {
      if (!root.navigator.wakeLock || awake) return;
      root.navigator.wakeLock.request('screen').then(function (lock) {
        awake = lock;
        if (!playing) pause();
      }, function () {});
    }
    on(document, 'visibilitychange', function () {
      awake = null; // the browser has let go of it
      if (playing && !document.hidden) stayAwake();
    });

    // Other sizes mean new numbers, so everything starts over.
    function replan(more) {
      if (more < 0 && least() === 2) return;
      extra += more;
      var changed = transfer.replan(SQ.qrCapacity(fit(0, least(), count).version, LEVEL), spare);
      if (!changed) return;
      pause();
      use(changed);
    }

    function applyOnly() {
      var text = ui.only.value, ranges = SQ.parseRanges(text, transfer.total);
      if (!text.replace(/\s/g, '')) ranges = [[1, transfer.total]];
      if (!ranges) {
        fail(ui.problem, 'Type numbers from 1 to ' + group(transfer.total) + ', like 17, 23-25');
        return;
      }
      showOnly(ranges);
    }

    on(ui.play, 'click', function () { if (playing) pause(); else play(); });
    on(ui.next, 'click', function () { pause(); move(1); });
    on(ui.back, 'click', function () { pause(); move(-1); });
    on(ui.speed, 'change', describe);
    on(ui.only, 'change', applyOnly);
    on(ui.only, 'keydown', function (event) {
      if (event.keyCode === 13) ui.only.blur(); // counts as a change in every browser, and the space bar plays again
    });
    on(ui.all, 'click', function () { ui.only.value = ''; applyOnly(); });
    on(ui.settings, 'click', function () { ui.more.hidden = !ui.more.hidden; });
    on(ui.count, 'change', function () { count = +ui.count.value; position = 0; layOut(); });
    on(ui.spare, 'change', function () { spare = +ui.spare.value; replan(0); });
    on(ui.bigger, 'click', function () { replan(1); });
    on(ui.smaller, 'click', function () { replan(-1); });
    on(ui.close, 'click', function () {
      pause();
      leaveFullScreen();
      stage.hidden = true;
      transfer = null;
    });
    function leaveFullScreen() {
      var exit = document.exitFullscreen || document.webkitExitFullscreen || document.mozCancelFullScreen || document.msExitFullscreen;
      if (exit && (document.fullscreenElement || document.webkitFullscreenElement || document.mozFullScreenElement || document.msFullscreenElement)) exit.call(document);
    }
    on(ui.full, 'click', function () {
      var enter = stage.requestFullscreen || stage.webkitRequestFullscreen || stage.mozRequestFullScreen || stage.msRequestFullscreen;
      if (document.fullscreenElement || document.webkitFullscreenElement || document.mozFullScreenElement || document.msFullscreenElement) leaveFullScreen();
      else if (enter) enter.call(stage);
    });
    on(document, 'keydown', function (event) {
      var tag = event.target.tagName;
      if (stage.hidden || tag === 'INPUT' || tag === 'SELECT') return;
      if (event.keyCode === 32) { if (playing) pause(); else play(); }
      else if (event.keyCode === 37) { pause(); move(-1); }
      else if (event.keyCode === 39) { pause(); move(1); }
      else return;
      event.preventDefault();
    });
    on(root, 'resize', function () {
      if (!stage.hidden) {
        position = Math.min(position, Math.max(0, length - 1));
        layOut();
      } else {
        estimate();
      }
    });

    estimate();
    if (givenFile) choose(givenFile);

    return function () {
      if (cancelWork) cancelWork();
      pause();
      for (var i = 0; i < outside.length; i++) outside[i][0].removeEventListener(outside[i][1], outside[i][2], false);
      element.innerHTML = '';
    };
  }

  SQ.mountMaker = mountMaker;
})(typeof self !== 'undefined' ? self : globalThis);
