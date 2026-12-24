/*
 * The reader's user interface.
 *
 *   SQ.mountReader(element)   shows the whole reader inside an element
 */
(function (root) {
  'use strict';
  const SQ = root.SQ = root.SQ || {};

  const COLOURS = ['#dbe3ef', '#0b3b84', '#8fa9d0', '#e4002b']; // for Incoming.states()
  const GREEN = '#00d26a', AMBER = '#ffb81c'; // outlines around codes, on top of the picture

  const PAGE = `
    <div class="qrr-name"><span class="qrr-mark"><i></i></span>QR reader</div>
    <div class="qrr-desk">
      <section>
        <div class="qrr-view" data-id="view">
          <canvas data-id="picture" hidden></canvas>
          <div class="qrr-flash" data-id="flash"></div>
          <div class="qrr-invite" data-id="invite">
            <h1>Turn QR codes back into a file</h1>
            <p>Point a camera at the QR maker's screen, or <span class="qrr-mouse">drop a recording of it here</span><span class="qrr-touch">open a recording of it</span>. Videos, photos and screenshots all work.
              Everything stays on this device.</p>
            <div class="qrr-row">
              <button type="button" class="qrr-main" data-id="camera">Start camera</button>
              <button type="button" data-id="open">Open files</button>
              <button type="button" data-id="window">Watch a window</button>
            </div>
          </div>
        </div>
        <p class="qrr-say" data-id="say" role="status"></p>
        <div class="qrr-row qrr-tools" data-id="tools" hidden>
          <button type="button" data-id="stop">Stop</button>
          <button type="button" data-id="more">Open files</button>
          <label data-id="cameras-label">Camera <select data-id="cameras"></select></label>
          <label data-id="sound-label"><input type="checkbox" data-id="sound" checked> Beep</label>
        </div>
        <input type="file" data-id="files" multiple hidden accept="video/*,image/*,.mkv,.mov,.txt,.csv" aria-label="Files">
        <p class="qrr-bad" data-id="trouble" role="alert" hidden></p>
        <ul class="qrr-files" data-id="list"></ul>
        <details>
          <summary>Paste text from another scanner app</summary>
          <textarea data-id="text" aria-label="Scanned text" placeholder="SQ2:1/240:12:&hellip;" spellcheck="false"></textarea>
          <button type="button" class="qrr-small" data-id="use">Use this text</button>
        </details>
      </section>
      <section data-id="cards"><p class="qrr-note" data-id="empty">Files appear here as soon as the first of their codes is read.</p></section>
    </div>`;

  const CARD = `
    <h2 data-id="name"></h2>
    <div class="qrr-bar"><i data-id="done"></i></div>
    <p data-id="progress"></p>
    <form data-id="form" hidden>
      <label>Password</label>
      <div class="qrr-row"><input type="password" data-id="password" autocomplete="off" aria-label="Password"><button>Unlock</button></div>
      <p class="qrr-note" data-id="locked"></p>
    </form>
    <p class="qrr-bad" data-id="problem" role="alert" hidden></p>
    <div data-id="unfinished">
      <canvas class="qrr-map" data-id="map" role="img" aria-label="Which codes have been read"></canvas>
      <p class="qrr-key" data-id="key"></p>
      <div data-id="wanted">
        <p data-id="need"></p>
        <p class="qrr-list" data-id="missing"></p>
        <p class="qrr-note">Type these numbers into "Show only" on the QR maker to see just these codes again.</p>
      </div>
      <details><summary>The QR maker was closed?</summary>
        <p class="qrr-note">Choose "Continue an earlier transfer" there, pick the same file and password, and enter this resume code:</p>
        <p class="qrr-code" data-id="resume"></p></details>
    </div>
    <div class="qrr-row"><button type="button" class="qrr-main" data-id="save" hidden>Save file</button>
      <button type="button" class="qrr-small" data-id="remove">Remove</button></div>`;

  const KEY = [[1, 'read'], [2, 'not needed'], [3, 'missed'], [0, 'not seen yet']]
    .map(([state, text]) => `<span><i style="background:${COLOURS[state]}"></i>${text}</span>`).join('');

  const count = (n, thing) => `${n.toLocaleString('en')} ${thing}${n === 1 ? '' : 's'}`;

  function fileSize(bytes) {
    if (bytes < 1000) return count(bytes, 'byte');
    const units = ['KB', 'MB', 'GB', 'TB'];
    let i = -1;
    do { bytes /= 1000; i++; } while (bytes >= 999.5 && i < 3);
    return (bytes < 10 ? bytes.toFixed(1) : Math.round(bytes)) + ' ' + units[i];
  }

  // Most systems cannot store names of more than 255 bytes, and browsers add a few while saving.
  function shortName(name) {
    const [ending] = /\.[^.]{1,15}$/.exec(name) || [''], letters = [...name.slice(0, name.length - ending.length)].slice(0, 200);
    while (SQ.utf8Encode(letters.join('') + ending).length > 200) letters.pop();
    return letters.join('') + ending;
  }

  // Programs on Windows, for example PowerShell, may save text as UTF-16. It starts with a mark of two bytes.
  async function readText(file) {
    const bytes = new Uint8Array(await new Response(file).arrayBuffer()), mark = bytes[0] << 8 | bytes[1];
    return new TextDecoder(mark === 0xfffe ? 'utf-16le' : mark === 0xfeff ? 'utf-16be' : 'utf-8').decode(bytes);
  }

  // Gives a finished file to the browser. Resolves to false if it was not saved after all.
  // The apps for phones put their own way here, because only browsers have downloads.
  SQ.saveFile = async (file, name) => {
    // On the home screen of an iPhone there are no downloads either, but there is a share sheet.
    if (navigator.standalone && navigator.canShare) {
      const files = [new File([file], name, { type: file.type })];
      try {
        if (navigator.canShare({ files })) {
          await navigator.share({ files });
          return true;
        }
      } catch (error) {
        if (error.name === 'AbortError') return false;
      }
    }
    const link = document.createElement('a'), url = URL.createObjectURL(file);
    link.href = url;
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
    return true;
  };

  let saving = null; // the file being saved. The apps can only deal with one at a time.

  function build(element, markup) {
    element.innerHTML = markup;
    const ui = {};
    for (const part of element.querySelectorAll('[data-id]')) ui[part.dataset.id] = part;
    return ui;
  }
  function tell(element, text) {
    if (element.textContent !== text) element.textContent = text;
    element.hidden = !text;
  }

  // ---- One file on its way in ----

  class Card {
    constructor(incoming, store, removed) {
      Object.assign(this, { incoming, store, password: '', about: null, file: null, locked: false, busy: false });
      this.element = document.createElement('article');
      this.element.className = 'qrr-card';
      const ui = this.ui = build(this.element, CARD);
      ui.key.innerHTML = KEY;
      ui.resume.textContent = SQ.resumeCode(incoming.id, incoming.chunkSize, incoming.spare);
      ui.form.onsubmit = event => {
        event.preventDefault();
        this.password = ui.password.value;
        this.locked = false;
        this.update();
      };
      ui.save.onclick = () => this.save();
      ui.remove.onclick = () => {
        // Received data cannot be brought back, so ask before throwing it away.
        if (this.file && this.saved || ui.remove.dataset.sure) {
          this.gone = true;
          removed(this);
        } else {
          ui.remove.dataset.sure = 'yes';
          ui.remove.textContent = 'Really remove?';
          setTimeout(() => {
            delete ui.remove.dataset.sure;
            ui.remove.textContent = 'Remove';
          }, 4000);
        }
      };
      ui.map.onpointermove = ui.map.onpointerdown = event => this.explain(event);
      ui.map.onpointerleave = () => { ui.key.innerHTML = KEY; };
      this.update();
    }

    get name() {
      if (!this.about) return this.locked ? 'Encrypted file' : 'Incoming file';
      // Only a plain file name, whatever the other side made of it.
      const name = this.about.name.replace(/[\0-\x1f\x7f\u202a-\u202e\u2066-\u2069]/g, '').split(/[\\/]/).pop();
      return /[^.\s]/.test(name) ? shortName(name) : 'file';
    }

    // Shows how things stand, and does the next step if everything for it is there.
    update() {
      if (this.gone) return;
      this.advance();
      const { ui, incoming, about } = this, short = incoming.shortfall();
      tell(ui.name, this.name + (about ? ` (${fileSize(about.size)})` : ''));
      this.element.classList.toggle('qrr-done', !!this.file);
      ui.form.hidden = !this.locked;
      ui.unfinished.hidden = incoming.complete;
      ui.save.hidden = !this.file;
      ui.done.style.width = (this.checking === undefined ? incoming.fraction : this.checking) * 100 + '%';
      tell(ui.progress, this.file ? 'Complete. Every byte was checked.'
        : this.checking !== undefined ? 'Checking the file'
        : incoming.complete ? 'All codes are in'
        : `${incoming.count.toLocaleString('en')} of ${count(incoming.total, 'code')} read`);
      if (!incoming.complete) {
        const missing = incoming.missing(12);
        tell(ui.missing, SQ.formatRanges(missing));
        tell(ui.need, short === missing.reduce((n, [from, to]) => n + to - from + 1, 0) ? 'Still needed' : `Still needed: at least ${short.toLocaleString('en')} of these`);
        this.drawMap();
      }
    }

    async advance() {
      const { incoming } = this;
      if (this.busy || this.file || this.locked || this.failed || !(this.about ? incoming.complete : incoming.ready[0])) return;
      this.busy = true;
      try {
        if (!this.about) {
          const progress = part => tell(this.ui.locked, part < 1 ? 'Turning the password into a key' : '');
          this.about = await SQ.openSealed((start, length) => incoming.read(start, length), incoming.id, this.password, progress);
        } else {
          await this.check();
        }
        tell(this.ui.problem, '');
      } catch (error) {
        if (error instanceof SQ.PasswordError) {
          this.locked = true;
          tell(this.ui.locked, error.message);
        } else if (error instanceof SQ.DamagedError) {
          incoming.discard(error.start, error.end);
          this.about = null;
          tell(this.ui.problem, 'Some of the codes arrived damaged and are needed again.');
        } else {
          this.failed = true;
          tell(this.ui.problem, error.message);
        }
      }
      this.checking = undefined;
      this.busy = false;
      this.update();
    }

    // Puts the file together and compares it with the checksum from the other side.
    async check() {
      const large = []; // blobs of a few megabytes, which the browser may keep on disk
      let small = [], held = 0, done = 0, rested = performance.now();
      this.checking = 0;
      for await (const block of this.about.blocks()) {
        small.push(block);
        held += block.length;
        done += block.length;
        if (held > 8e6) {
          large.push(new Blob(small));
          small = [];
          held = 0;
        }
        if (performance.now() - rested > 40) {
          this.checking = done / this.about.size;
          this.ui.done.style.width = this.checking * 100 + '%';
          await new Promise(SQ.soon); // lets the page redraw
          rested = performance.now();
        }
      }
      this.file = new Blob([...large, ...small], { type: 'application/octet-stream' });
    }

    async save() {
      const button = this.ui.save;
      button.disabled = true;
      button.textContent = 'Saving';
      while (saving) await saving;
      saving = SQ.saveFile(this.file, this.name).catch(error => console.error(error));
      if (await saving) this.saved = true;
      saving = null;
      button.textContent = 'Save file';
      button.disabled = false;
    }

    // One tile for every code, with its number if there is room. If there are very many,
    // one tile stands for several codes.
    drawMap() {
      const canvas = this.ui.map, { total } = this.incoming, states = this.incoming.states();
      const width = canvas.clientWidth, ratio = root.devicePixelRatio || 1;
      if (!width) return;
      const named = total <= 200, across = named ? 36 : Math.max(6, Math.min(14, Math.floor(Math.sqrt(width * 170 / total)))), down = named ? 24 : across;
      const columns = Math.floor(width / across), each = Math.ceil(total / (columns * Math.floor(170 / down))) || 1, step = named ? 1 : each;
      const rows = Math.ceil(total / step / columns);
      this.grid = { across, down, columns, step, states };
      canvas.width = width * ratio;
      canvas.height = rows * down * ratio;
      canvas.style.height = rows * down + 'px';
      const context = canvas.getContext('2d');
      context.scale(ratio, ratio);
      context.textAlign = 'center';
      context.textBaseline = 'middle';
      context.font = '600 13px Bahnschrift, "DIN Alternate", Arial, sans-serif';
      for (let i = 0; i * step < total; i++) {
        const tally = [0, 0, 0, 0], x = i % columns * across, y = Math.floor(i / columns) * down;
        for (let n = i * step + 1; n <= Math.min(total, (i + 1) * step); n++) tally[states[n]]++;
        const state = tally[3] ? 3 : tally[0] ? 0 : tally[1] ? 1 : 2;
        context.fillStyle = COLOURS[state];
        context.fillRect(x, y, across - (across > 8 ? 2 : 1), down - (down > 8 ? 2 : 1));
        if (state === 0 && tally[1]) { // partly there
          context.globalAlpha = tally[1] / step;
          context.fillStyle = COLOURS[1];
          context.fillRect(x, y, across - (across > 8 ? 2 : 1), down - (down > 8 ? 2 : 1));
          context.globalAlpha = 1;
        }
        if (named) {
          context.fillStyle = state === 0 || state === 2 ? '#000' : '#fff';
          context.fillText(i + 1, x + across / 2 - 1, y + down / 2);
        }
      }
    }

    // Says which code the pointer is on.
    explain(event) {
      if (!this.grid) return;
      const { across, down, columns, step, states } = this.grid, column = Math.floor(event.offsetX / across);
      const from = (Math.floor(event.offsetY / down) * columns + column) * step + 1, to = Math.min(this.incoming.total, from + step - 1);
      if (column >= columns || from > this.incoming.total || from < 1) return;
      const lost = states.subarray(from, to + 1).reduce((n, s) => n + (s === 3), 0);
      this.ui.key.textContent = step === 1 ? `Code ${from}: ${['not seen yet', 'read', 'not needed', 'missed'][states[from]]}`
        : `Codes ${from} to ${to}: ${lost ? lost + ' missed' : states.subarray(from, to + 1).includes(0) ? 'not all seen yet' : 'nothing missing'}`;
    }
  }

  // ---- The page ----

  function mountReader(element) {
    const page = document.createElement('div');
    page.className = 'qrr';
    const ui = build(page, PAGE);
    // Either will do, because some phones with a pen claim to have one of the two.
    const onPhone = root.matchMedia('(pointer: coarse), (pointer: fine) and (hover: none)').matches; // the second one means a pen
    page.classList.toggle('qrr-phone', onPhone);
    element.textContent = '';
    element.appendChild(page);

    const readers = new SQ.Readers(Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 2) - 1)));
    const cards = new Map(); // transfer key -> card
    let ignored = new Set(), store = null, changed = new Set();
    let lasting = true; // false once something is only in memory

    const trouble = text => tell(ui.trouble, text);
    const say = text => tell(ui.say, text);

    // ---- Receiving ----

    const ready = (async () => {
      try {
        store = await SQ.DiskStore.open(error => {
          console.warn('Could not store what was read:', error);
          lasting = false;
          trouble('The browser has no room left to store what was read. It is kept in memory instead, so do not close this page before the file is complete and saved.');
        });
        for (const about of (await store.load()).sort((a, b) => a.started - b.started)) addCard(new SQ.Incoming(about, store));
      } catch (error) {
        console.warn('No lasting storage:', error);
        store = new SQ.MemoryStore();
        lasting = false;
        trouble('This browser does not let the page store anything, so keep it open until the file is complete and saved.');
      }
    })();

    function addCard(incoming) {
      const card = new Card(incoming, store, () => {
        cards.delete(incoming.key);
        ignored.add(incoming.key); // its codes may still be in view
        familiar = new SQ.Familiar();
        store.remove(incoming.key);
        card.element.remove();
        ui.empty.hidden = cards.size > 0;
      });
      cards.set(incoming.key, card);
      ui.cards.prepend(card.element);
      ui.empty.hidden = true;
      card.update();
      return card;
    }

    // Takes codes that were read. Returns the cards they belong to.
    function receive(frames) {
      const touched = new Set();
      for (const frame of frames) {
        const key = SQ.incomingKey(frame);
        if (ignored.has(key)) continue;
        if (!cards.has(key)) {
          addCard(SQ.Incoming.begin(frame, store));
          checkRoom(frame.total * frame.data.length);
        }
        const card = cards.get(key), before = card.incoming.complete;
        if (card.incoming.add(frame)) changed.add(card);
        if (!before && card.incoming.complete) finished(card);
        touched.add(card);
      }
      return touched;
    }

    // Whether nothing more is needed for any of these files.
    const complete = cards => [...cards].every(card => card.incoming.complete);

    // Large files take a long time to film, so warn at the start if they will not fit.
    async function checkRoom(size) {
      try {
        navigator.storage.persist(); // asks the browser not to clear them out by itself
        const { quota, usage } = await navigator.storage.estimate();
        if (size > quota - usage) trouble(`This file needs ${fileSize(size)}, but the browser only has room for ${fileSize(quota - usage)}. Free up some space on this device before you go on.`);
      } catch { /* not every browser tells */ }
    }

    function finished(card) {
      card.update();
      beep(1320, 0.25);
    }

    // Redrawing for every single code would be a waste.
    (function refresh() {
      const start = performance.now();
      for (const card of changed) card.update();
      changed.clear();
      setTimeout(refresh, Math.max(250, (performance.now() - start) * 5));
    })();

    const flush = () => { for (const card of cards.values()) card.incoming.flush(); };
    setInterval(flush, 1000);
    addEventListener('pagehide', flush);
    document.addEventListener('visibilitychange', flush);
    addEventListener('resize', () => cards.forEach(card => card.update()));

    // ---- The picture, and the light around it ----

    const context = ui.picture.getContext('2d');
    let shown = null; // the item on display
    let spot = null; // where on the canvas it is
    let shape = 0;

    function draw(item, width, height) {
      const ratio = root.devicePixelRatio || 1, w = Math.round(ui.picture.clientWidth * ratio), h = Math.round(ui.picture.clientHeight * ratio);
      if (ui.picture.width !== w || ui.picture.height !== h) Object.assign(ui.picture, { width: w, height: h });
      if (shape !== width / height) ui.view.style.setProperty('--shape', shape = width / height);
      const scale = Math.min(w / width, h / height);
      spot = { x: (w - width * scale) / 2, y: (h - height * scale) / 2, width: width * scale, height: height * scale, line: 4 * ratio };
      context.clearRect(0, 0, w, h);
      item.draw(context, spot.x, spot.y, spot.width, spot.height);
      shown = item;
    }

    // Made of thin rectangles, because stroke() wipes out the rest of the picture on some
    // versions of Android.
    function outline(codes, { width, height }) {
      const { line } = spot;
      for (const { corners, frame } of codes) {
        context.fillStyle = frame ? GREEN : AMBER;
        const points = corners.map(([x, y]) => [spot.x + x / width * spot.width, spot.y + y / height * spot.height]);
        points.forEach(([x, y], i) => {
          const [toX, toY] = points[(i + 1) % points.length], length = Math.hypot(toX - x, toY - y) || 1;
          const across = (toX - x) / length, down = (toY - y) / length;
          context.setTransform(across, down, -down, across, x, y);
          context.fillRect(-line / 2, -line / 2, length + line, line);
        });
      }
      context.setTransform(1, 0, 0, 1, 0, 0);
    }

    function viewing(on) {
      ui.invite.hidden = on;
      ui.picture.hidden = ui.tools.hidden = !on;
      ui.stop.hidden = ui['sound-label'].hidden = !live;
      ui['cameras-label'].hidden = !live || ui.cameras.options.length < 2;
      ui.view.classList.toggle('qrr-on', on);
      page.classList.toggle('qrr-watching', on);
      if (!on) light('');
    }

    const light = state => { ui.view.dataset.light = state; };

    let audio = null;
    // Safari only allows sound that was turned on while the user pressed something.
    function allowSound() {
      try {
        audio = audio || new AudioContext();
        audio.resume();
      } catch { /* silence will do */ }
    }

    function beep(pitch, seconds) {
      if (!ui.sound.checked) return;
      allowSound();
      try {
        const tone = audio.createOscillator(), volume = audio.createGain(), now = audio.currentTime;
        tone.frequency.value = pitch;
        volume.gain.setValueAtTime(0.15, now);
        volume.gain.exponentialRampToValueAtTime(0.001, now + seconds);
        tone.connect(volume).connect(audio.destination);
        tone.start(now);
        tone.stop(now + seconds);
      } catch { /* silence will do */ }
    }

    // ---- Live: a camera, or a window on this computer ----

    let live = null; // { stream, video, isCamera, silentSince }
    let turn = 0; // goes up with every start and stop, so that whatever comes too late is noticed
    let familiar = null; // the last screen that was read completely, which needs no second look

    async function start(getStream, isCamera) {
      const mine = ++turn;
      say(isCamera ? 'Waiting for the camera' : ''); // the browser may ask first, and some cameras take seconds
      release();
      trouble('');
      try {
        const stream = await getStream(), video = document.createElement('video'); // at once, or browsers refuse to share a window
        await ready;
        if (mine !== turn) {
          stream.getTracks().forEach(track => track.stop());
          return;
        }
        const session = live = { stream, video, isCamera, silentSince: performance.now() + 6000 }; // some cameras need a while at first
        if (rest()) return;
        stream.getVideoTracks()[0].onended = () => { if (live === session) stop(); };
        video.muted = true;
        video.playsInline = true;
        video.srcObject = stream;
        await video.play();
        if (mine !== turn) return;
        viewing(true);
        say('Looking for QR codes');
        await watch(session);
      } catch (error) {
        if (mine !== turn) return;
        stop();
        trouble({
          NotAllowedError: 'The camera or window may not be used. Allow it in the browser or in the settings of this device, then try again.',
          NotFoundError: 'There is no camera on this device.',
          OverconstrainedError: 'This camera is no longer there. Start again to use another one.',
          NotReadableError: 'Another program or app is using the camera. Close it, then try again.'
        }[error.name] || (/^This browser/.test(error.message) ? '' : 'This did not start: ') + error.message);
      }
    }

    function release() {
      if (live) live.stream.getTracks().forEach(track => track.stop());
      live = null;
    }

    function stop() {
      turn++;
      restarts = 0;
      release();
      viewing(working);
      say('');
    }

    function startCamera(id) {
      return start(async () => {
        if (!navigator.mediaDevices) throw new Error('browsers only allow cameras on pages opened from a file or over https.');
        const video = { width: { ideal: 3840 }, height: { ideal: 2160 }, frameRate: { ideal: 30 }, ...(id ? { deviceId: { exact: id } } : { facingMode: 'environment' }) };
        const stream = await navigator.mediaDevices.getUserMedia({ video }), [track] = stream.getVideoTracks();
        track.applyConstraints({ advanced: [{ focusMode: 'continuous' }] }).catch(() => {});
        const cameras = (await navigator.mediaDevices.enumerateDevices()).filter(device => device.kind === 'videoinput');
        ui.cameras.textContent = '';
        cameras.forEach((camera, i) => ui.cameras.add(new Option(camera.label || 'Camera ' + (i + 1), camera.deviceId)));
        ui.cameras.value = track.getSettings().deviceId;
        return stream;
      }, true);
    }

    // On a busy computer a camera may fall silent while the browser still says that it is
    // running. Starting it again helps. This is only for cameras, because a window sends no
    // pictures either for as long as nothing in it changes.
    let restarts = 0; // in a row, without any picture in between
    setInterval(() => {
      if (!live || !live.isCamera) return;
      if (document.hidden && !SQ.readsHidden) live.silentSince = performance.now();
      const silent = performance.now() - live.silentSince;
      if (silent < 2000) return;
      light(''); // what it said last may no longer be true
      say('Waiting for the camera');
      if (silent < 4000) return;
      if (restarts < 3) startCamera(ui.cameras.value);
      else trouble('The camera sends no pictures. Close other programs or apps, then start it again.');
      restarts++;
    }, 1000);

    async function watch(session) {
      const { stream, video } = session, screen = new SQ.ScreenWatch();
      familiar = new SQ.Familiar();
      let newest = -1; // the order number of the latest picture that was read
      let inView = null; // what was found in it: { codes, picture, at }
      let last = '', wholeAt = -1e9, running = false; // about the last screen that was read completely
      let known = null; // shows again what was shown for the screen that is familiar

      function found(codes, picture, order) {
        if (live !== session) return;
        const frames = codes.map(code => code.frame).filter(Boolean), now = performance.now(), touched = receive(frames);
        if (order < newest) return; // overtaken by a later picture
        newest = order;
        inView = { codes, picture, at: now };
        screen.see(frames);

        if (frames.length && !touched.size) {
          light('');
          say('You removed this file. To receive it after all, stop and start again.');
        } else if (frames.length && screen.whole) {
          if (last !== screen.screen) { // a new screen, completely read
            running = now - wholeAt < 900; // the maker is playing rather than being stepped through
            last = screen.screen;
            wholeAt = now;
            flashOnce(!running);
          }
          const numbers = [...screen.codes.values()].map(frame => frame.number).sort((a, b) => a - b), end = numbers[numbers.length - 1];
          const which = numbers.length === 1 ? `Code ${end}` : `Codes ${numbers[0]} to ${end}`;
          const show = () => {
            light('read');
            say(complete(touched) ? 'All codes are in. You can stop.' : running ? `Reading along: ${which.toLowerCase()}` : `${which} read. Show the next.`);
          };
          show();
          if (SQ.wholeScreen(codes)) {
            familiar.learn(picture, codes);
            known = () => {
              inView = { codes, picture, at: performance.now() };
              show();
            };
          }
        } else if (frames.length && complete(touched)) { // what is missing on this screen is not needed
          light('read');
          say('All codes are in. You can stop.');
        } else if (!(running && now - wholeAt < 900)) { // no flicker while the maker is playing
          light(codes.length ? 'part' : '');
          say(frames.length ? `${screen.codes.size} of ${screen.places} codes on this screen read. Hold still.`
            : !codes.length ? 'Looking for QR codes'
            : codes[0].foreign ? 'This QR code is not from the QR maker.'
            : 'There is a QR code, but the picture is not clear enough. Move closer or hold still.');
        }
      }

      (function redraw() {
        if (live !== session) return;
        if (video.videoWidth) {
          draw({ draw: (target, ...place) => target.drawImage(video, ...place) }, video.videoWidth, video.videoHeight);
          if (inView && performance.now() - inView.at < 400) outline(inView.codes, inView.picture);
        }
        requestAnimationFrame(redraw);
      })();

      keepAwake();
      let order = 0, free = null;
      for await (const picture of SQ.livePictures(stream, video)) {
        if (live !== session) return;
        session.silentSince = Infinity;
        if (restarts > 3) trouble(''); // it was said to send nothing
        restarts = 0;
        if (familiar.knows(picture)) {
          known();
        } else {
          const number = order++, reading = readers.read(picture).then(codes => found(codes, picture, number));
          // With every worker busy, wait for one instead of piling up pictures.
          free = free ? Promise.race([free, reading]) : reading;
          if (!readers.idle.length) await free;
          if (readers.idle.length) free = null;
        }
        session.silentSince = performance.now(); // from here on it waits for the camera
      }
    }

    // A phone that shows another app does not point at the codes either, so its camera is
    // turned off meanwhile. A computer goes on, because there another window may be in front.
    let paused = false;
    function rest() {
      if (!onPhone || !document.hidden || !live) return false;
      paused = true;
      stop();
      return true;
    }
    document.addEventListener('visibilitychange', () => {
      if (!document.hidden && paused) {
        paused = false;
        startCamera(ui.cameras.value);
      } else if (!rest() && document.hidden && live && !SQ.readsHidden) {
        trouble('This browser only looks at the camera while this page is visible. Codes shown in the meantime were missed.');
      }
    });

    // Never more than two flashes a second, for the sake of people with epilepsy.
    let flashedAt = -1e9;
    function flashOnce(sound) {
      const now = performance.now();
      if (now - flashedAt < 500) return;
      flashedAt = now;
      ui.flash.animate({ opacity: [0.85, 0] }, { duration: 450, easing: 'ease-in' });
      if (sound) beep(880, 0.12);
    }

    let awake = null;
    async function keepAwake() {
      try {
        if (!awake && navigator.wakeLock) {
          awake = await navigator.wakeLock.request('screen');
          awake.onrelease = () => { awake = null; };
          if (!live) awake.release();
        }
      } catch { /* not essential */ }
    }

    // ---- Files ----

    const queue = [];
    let working = false;

    async function openFiles(files, note) {
      ignored = new Set();
      trouble(note);
      for (const file of files) {
        const row = document.createElement('li'), name = document.createElement('span'), status = document.createElement('span');
        name.textContent = file.name || 'Pasted picture';
        status.textContent = 'Waiting';
        row.append(name, status);
        ui.list.append(row);
        queue.push({ file, status, row, numbers: new Set(), cards: new Set(), unclear: 0, foreign: 0 });
      }
      await ready;
      if (working) return;
      working = true;
      while (queue.length) {
        const job = queue.shift();
        try {
          await readFile(job);
        } catch (error) {
          job.status.textContent = error.message;
          job.status.className = 'qrr-bad';
        }
      }
      working = false;
      if (!live) viewing(false);
    }

    function took(job, codes) {
      const frames = codes.map(code => code.frame).filter(Boolean);
      receive(frames).forEach(card => job.cards.add(card));
      for (const frame of frames) job.numbers.add(SQ.incomingKey(frame) + '#' + frame.number);
      if (codes.length && !frames.length) job[codes[0].foreign ? 'foreign' : 'unclear']++;
      return frames;
    }

    function finish(job) {
      const { numbers, unclear, foreign, status } = job;
      status.textContent = numbers.size ? count(numbers.size, 'code') + ' read'
        : unclear ? 'There are QR codes, but none is clear enough to read. Film from closer, or choose bigger codes in the QR maker.'
        : foreign ? 'These QR codes are not from the QR maker.' : 'No QR codes found';
      status.className = numbers.size ? '' : 'qrr-bad';
    }

    async function readFile(job) {
      const { file, status } = job, name = file.name || '';
      if (/^text\//.test(file.type) || /\.(txt|csv|tsv)$/i.test(name)) {
        took(job, SQ.parseFrames(await readText(file)).map(frame => ({ frame })));
        finish(job);
        return;
      }
      if (!live) viewing(true);
      status.textContent = 'Reading';

      if (/^image\//.test(file.type) || /\.(png|jpe?g|webp|gif|bmp|hei[cf]|avif|tiff?)$/i.test(name)) {
        for await (const item of SQ.imagePictures(file)) {
          if (!live) draw(item, item.picture.width, item.picture.height);
          const reading = readers.read(item.picture).then(codes => {
            const frames = took(job, codes);
            finish(job);
            if (!live) {
              light(frames.length ? 'read' : codes.length ? 'part' : '');
              if (shown === item) outline(codes, item.picture);
            }
          });
          if (readers.waiting.length || !queue.length) await reading;
        }
        return;
      }

      let drawnAt = 0;
      const halt = document.createElement('button');
      Object.assign(halt, { type: 'button', className: 'qrr-small', textContent: 'Stop', onclick: () => { job.stopped = true; } });
      job.row.append(halt);
      try {
        const recording = new SQ.RecordingReader(readers, (codes, item) => {
          const frames = took(job, codes);
          if (live) return;
          light(frames.length ? 'read' : codes.length ? 'part' : '');
          if (shown === item) outline(codes, item.picture);
        });
        for await (const item of SQ.moviePictures(file)) {
          if (job.stopped) break;
          const part = item.time === null ? 'Reading' : Math.floor(item.time * 100) + '%';
          if (!live && performance.now() - drawnAt > 120) {
            drawnAt = performance.now();
            draw(item, item.picture.width, item.picture.height);
            const all = job.cards.size && complete(job.cards);
            say((all ? 'All codes are in. Still reading ' : 'Reading ') + name + (item.time === null ? '' : ', ' + part));
          }
          status.textContent = `${part}, ${count(job.numbers.size, 'code')} read`;
          await recording.offer(item);
        }
        await recording.finish();
      } finally {
        halt.remove();
        if (!live) say('');
      }
      finish(job);
    }

    // ---- Buttons ----

    ui.camera.onclick = () => {
      allowSound();
      ignored = new Set();
      startCamera();
    };
    ui.cameras.onchange = () => startCamera(ui.cameras.value);
    ui.window.hidden = onPhone || !(navigator.mediaDevices && navigator.mediaDevices.getDisplayMedia);
    ui.window.onclick = () => {
      allowSound();
      ignored = new Set();
      start(async () => {
        ui.cameras.textContent = '';
        return navigator.mediaDevices.getDisplayMedia({ video: { frameRate: 30 } });
      });
    };
    ui.stop.onclick = stop;
    ui.open.onclick = ui.more.onclick = () => ui.files.click();
    ui.files.onchange = () => {
      openFiles([...ui.files.files], '');
      ui.files.value = ''; // so the same file can be chosen again
    };
    page.ondragover = event => {
      event.preventDefault();
      ui.view.classList.add('qrr-over');
    };
    page.ondragleave = event => { if (!page.contains(event.relatedTarget)) ui.view.classList.remove('qrr-over'); };
    page.ondrop = event => {
      event.preventDefault();
      ui.view.classList.remove('qrr-over');
      const isFolder = [...event.dataTransfer.items].filter(item => item.kind === 'file').map(item => (item.webkitGetAsEntry() || {}).isDirectory);
      const files = [...event.dataTransfer.files].filter((file, i) => !isFolder[i]);
      openFiles(files, isFolder.includes(true) ? 'Folders cannot be opened. Drop the files inside instead.' : '');
    };
    async function useText(text) {
      await ready;
      ignored = new Set();
      const frames = SQ.parseFrames(text);
      receive(frames);
      say(frames.length ? count(frames.length, 'code') + ' taken from the text' : 'There are no codes from the QR maker in this text.');
      return frames.length > 0;
    }
    ui.use.onclick = async () => { if (await useText(ui.text.value)) ui.text.value = ''; };
    document.addEventListener('paste', event => {
      if (/^(INPUT|TEXTAREA)$/.test(event.target.tagName)) return;
      const files = [...event.clipboardData.files], text = event.clipboardData.getData('text');
      if (files.length) openFiles(files, '');
      else if (text) useText(text);
    });
    addEventListener('beforeunload', event => {
      if (!lasting && [...cards.values()].some(card => !card.saved)) event.returnValue = true; // asks before closing
    });
  }

  SQ.mountReader = mountReader;
})(typeof self !== 'undefined' ? self : globalThis);
