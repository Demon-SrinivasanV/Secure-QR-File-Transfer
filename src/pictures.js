/*
 * Where pictures come from: image files, cameras, and videos frame by frame.
 *
 * A picture is { data, width, height } with one gray byte per pixel. Files give out items
 * { picture, time, draw }. draw(context, x, y, width, height) shows the original, and works
 * only until the next item is asked for. time runs from 0 to 1, or is null if unknown.
 */
(function (root) {
  'use strict';
  const SQ = root.SQ = root.SQ || {};

  const LARGEST = 4096; // pixels on the long side. Bigger photos are scaled down.
  const SPACING = 28000; // microseconds between frames used, about 35 per second

  // Some browsers hide pictures from pages, for example Tor Browser and LibreWolf. They return
  // noise instead, and without this check it would look as if there were no codes.
  function checkCanvas() {
    const context = document.createElement('canvas').getContext('2d');
    context.fillStyle = '#fff';
    context.fillRect(0, 0, 8, 1);
    const { data } = context.getImageData(0, 0, 16, 1);
    for (let i = 0; i < 16; i++) {
      if (Math.abs(data[i * 4] - (i < 8 ? 255 : 0)) > 60) throw new Error('This browser hides the content of pictures from pages, so no code can be read. Allow it for this page in the address bar, or use another browser.');
    }
  }

  let canvas = null;
  // The slow way that always works: draws the source, then looks at the pixels.
  function capture(source, width, height) {
    const scale = Math.min(1, LARGEST / Math.max(width, height));
    width = Math.max(1, Math.round(width * scale));
    height = Math.max(1, Math.round(height * scale));
    if (!canvas) {
      checkCanvas();
      canvas = document.createElement('canvas');
    }
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const context = canvas.getContext('2d', { willReadFrequently: true });
    context.imageSmoothingQuality = 'high';
    context.fillStyle = '#fff'; // behind transparent images
    context.fillRect(0, 0, width, height);
    context.drawImage(source, 0, 0, width, height);
    return SQ.toGray(context.getImageData(0, 0, width, height));
  }

  async function* imagePictures(file) {
    let bitmap;
    try {
      bitmap = await createImageBitmap(file);
    } catch {
      throw new Error(/hei[cf]/i.test(file.type + file.name)
        ? 'This browser cannot open HEIC photos. Use Safari, or convert the photo to JPEG.'
        : 'This browser cannot open this file.');
    }
    try {
      yield { picture: capture(bitmap, bitmap.width, bitmap.height), time: 0, draw: (context, ...place) => context.drawImage(bitmap, ...place) };
    } finally {
      bitmap.close();
    }
  }

  // The brightness part of a video frame, if possible without a detour through RGB.
  async function captureFrame(frame) {
    if (/^(I420A?|I422|I444|NV12)$/.test(frame.format)) {
      try {
        const { width, height } = frame.visibleRect || { width: frame.codedWidth, height: frame.codedHeight };
        const bytes = new Uint8Array(frame.allocationSize()), [plane] = await frame.copyTo(bytes), data = new Uint8Array(width * height);
        for (let y = 0; y < height; y++) data.set(bytes.subarray(plane.offset + y * plane.stride, plane.offset + y * plane.stride + width), y * width);
        return { data, width, height };
      } catch {
        // Not every browser can do this with every frame.
      }
    }
    return capture(frame, frame.displayWidth, frame.displayHeight);
  }

  // What a playing <video> shows right now.
  async function captureVideo(video) {
    if (root.VideoFrame) {
      let frame = null;
      try {
        frame = new VideoFrame(video);
        return await captureFrame(frame);
      } catch {
        // Not every browser can do this with every video.
      } finally {
        if (frame) frame.close();
      }
    }
    return capture(video, video.videoWidth, video.videoHeight);
  }

  // Waits for a promise, but not forever: with films they cannot play, some browsers just fall
  // silent. The time while the page is hidden does not count, because then they may pause.
  async function unlessSilent(promise) {
    let timer, seconds = 30;
    const silence = new Promise((resolve, reject) => {
      timer = setInterval(() => {
        if (!document.hidden && !seconds--) reject(new Error('This browser does not get any further with this video. Try another browser, or film again.'));
      }, 1000);
    });
    try {
      return await Promise.race([promise, silence]);
    } finally {
      clearInterval(timer);
    }
  }

  const HEVC = 'This film is in the HEVC format, which this browser cannot play. Open it on the phone that made it, or in another browser. Or film again in H.264: on an iPhone choose Settings, Camera, Formats, Most Compatible; on other phones turn off HEVC in the camera app.';
  const CANNOT_PLAY = {
    hvc1: HEVC,
    hev1: HEVC,
    avc1: 'This browser cannot play this H.264 film, or the file is damaged. Try another browser, for example Chrome. On Linux, Firefox needs the package "ffmpeg" for such films.'
  };

  // The frames of a video. The next one is only prepared once the caller asks for it, so
  // memory use stays flat however long the video is.
  async function* moviePictures(file) {
    let movie = null, problem = 'This browser cannot open this file. If it is a video, try another browser or convert it to MP4 (H.264).';
    try {
      movie = await SQ.openMovie(file);
      if (movie) {
        problem = CANNOT_PLAY[movie.config.codec.slice(0, 4)] || problem;
        if (!root.VideoDecoder || !(await VideoDecoder.isConfigSupported(movie.config)).supported) movie = null;
      }
    } catch {
      movie = null;
    }
    let done = 0;
    if (movie) {
      try {
        for await (const item of decodedPictures(file, movie)) {
          done = item.time;
          yield item;
        }
        return;
      } catch (error) {
        console.warn('Direct decoding failed, playing the video instead:', error);
      }
    }
    yield* playedPictures(file, done, problem);
  }

  async function* decodedPictures(file, { config, samples }) {
    const frames = [], read = SQ.sampleReader(file), last = samples.reduce((t, s) => Math.max(t, s.time), 1);
    let failure = null, finished = false, wake = () => {};
    const decoder = new VideoDecoder({
      output: frame => { frames.push(frame); wake(); },
      error: error => { failure = error; wake(); }
    });
    decoder.ondequeue = () => wake();
    decoder.configure(config);
    try {
      let next = samples.findIndex(s => s.key), previous = -Infinity;
      if (next < 0) throw new Error('The video has no starting point');
      while (!failure) {
        if (frames.length) {
          const frame = frames.shift();
          try {
            if (frame.timestamp - previous < SPACING && frame.timestamp >= previous) continue;
            previous = frame.timestamp;
            yield {
              picture: await captureFrame(frame), time: Math.min(1, frame.timestamp / last),
              draw: (context, ...place) => context.drawImage(frame, ...place)
            };
          } finally {
            frame.close(); // the decoder has few of these and stalls without them
          }
        } else if (next < samples.length && decoder.decodeQueueSize < 12) {
          const sample = samples[next++], data = await read(sample);
          decoder.decode(new EncodedVideoChunk({ type: sample.key ? 'key' : 'delta', timestamp: sample.time, data }));
          if (next === samples.length) decoder.flush().then(() => { finished = true; wake(); }, error => { failure = failure || error; wake(); });
        } else if (finished) {
          return;
        } else {
          await unlessSilent(new Promise(resolve => { wake = resolve; }));
        }
      }
      throw failure;
    } finally {
      frames.forEach(frame => frame.close());
      if (decoder.state !== 'closed') decoder.close();
    }
  }

  // The slow way, for every other kind of video: play it and look at each frame.
  async function* playedPictures(file, from, problem) {
    const video = document.createElement('video'), url = URL.createObjectURL(file);
    let seen = from > 0;
    // Until this event, or until the video breaks. Then the event never comes.
    const until = event => unlessSilent(new Promise(resolve => { video['on' + event] = video.onerror = resolve; })).catch(() => {});
    try {
      video.muted = true;
      video.playsInline = true;
      video.src = url;
      await until('loadedmetadata');
      if (!video.videoWidth) throw new Error(problem); // some browsers then play just the sound
      const length = Number.isFinite(video.duration) ? video.duration : 0;
      if (from && length) {
        video.currentTime = from * length;
        await until('seeked');
      }
      for (;;) {
        // Firefox knows the size even of films that it cannot play, and gives up later.
        if (video.error) throw new Error(seen ? 'The video stopped playing halfway. The file may be damaged.' : problem);
        if (video.readyState > 1) { // phones have no picture before the video is played
          seen = true;
          yield {
            picture: await captureVideo(video), time: length ? Math.min(1, video.currentTime / length) : null,
            draw: (context, ...place) => context.drawImage(video, ...place)
          };
        }
        if (video.ended) return;
        await advance(video);
      }
    } finally {
      video.removeAttribute('src');
      video.load();
      URL.revokeObjectURL(url);
    }
  }

  // Lets a video run until the next frame is on, and holds it there. While the page is hidden,
  // browsers show it no frames but let the video run on, so it has to wait.
  async function advance(video) {
    let run;
    const refused = new Promise((resolve, reject) => {
      run = () => {
        if (document.hidden) video.pause();
        else video.play().catch(error => {
          if (error.name === 'NotAllowedError') reject(new Error('This browser does not let the page play the video. Allow it in the settings of the browser, or on an iPhone turn off Low Power Mode. Then open the file again.'));
        });
      };
    });
    const frame = nextFrame(video);
    document.addEventListener('visibilitychange', run);
    run();
    try {
      await unlessSilent(Promise.race([frame, refused]));
    } finally {
      document.removeEventListener('visibilitychange', run);
      video.pause();
    }
  }

  // Resolves to true at the next new frame, or to false when the video is over.
  function nextFrame(video) {
    return new Promise(resolve => {
      const time = video.currentTime;
      if (video.error) resolve(false);
      video.onended = video.onerror = () => resolve(false);
      if (video.requestVideoFrameCallback) {
        video.requestVideoFrameCallback(() => resolve(true));
      } else {
        const look = () => video.currentTime > time + 0.02 ? resolve(true) : requestAnimationFrame(look);
        requestAnimationFrame(look);
      }
    });
  }

  // Whether livePictures keeps going while the page is covered by another window.
  const readsHidden = !!root.MediaStreamTrackProcessor;

  // What a camera or a shared window shows, always the latest picture. `video` plays the
  // stream, for browsers that do not give out its frames any other way.
  async function* livePictures(stream, video) {
    if (!readsHidden) {
      while (await nextFrame(video)) yield await captureVideo(video);
      return;
    }
    const frames = new MediaStreamTrackProcessor({ track: stream.getVideoTracks()[0] }).readable.getReader();
    try {
      for (let next; !(next = await frames.read()).done;) {
        const picture = await captureFrame(next.value);
        next.value.close(); // at once, because a camera has only a few of these
        yield picture;
      }
    } finally {
      frames.cancel().catch(() => {});
    }
  }

  Object.assign(SQ, { imagePictures, moviePictures, livePictures, readsHidden });
})(typeof self !== 'undefined' ? self : globalThis);
