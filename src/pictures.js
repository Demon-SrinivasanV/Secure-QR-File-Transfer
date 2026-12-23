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

  let canvas = null;
  // The slow way that always works: draws the source, then looks at the pixels.
  function capture(source, width, height) {
    const scale = Math.min(1, LARGEST / Math.max(width, height));
    width = Math.max(1, Math.round(width * scale));
    height = Math.max(1, Math.round(height * scale));
    if (!canvas) canvas = document.createElement('canvas');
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

  // The frames of a video. The next one is only prepared once the caller asks for it, so
  // memory use stays flat however long the video is.
  async function* moviePictures(file) {
    let movie = null;
    try {
      movie = root.VideoDecoder ? await SQ.openMovie(file) : null;
      if (movie && !(await VideoDecoder.isConfigSupported(movie.config)).supported) movie = null;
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
    yield* playedPictures(file, done);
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
          await new Promise(resolve => { wake = resolve; });
        }
      }
      throw failure;
    } finally {
      frames.forEach(frame => frame.close());
      if (decoder.state !== 'closed') decoder.close();
    }
  }

  // The slow way, for every other kind of video: play it and look at each frame.
  async function* playedPictures(file, from) {
    const video = document.createElement('video'), url = URL.createObjectURL(file);
    try {
      video.muted = true;
      video.playsInline = true;
      video.src = url;
      await new Promise((resolve, reject) => {
        video.onloadeddata = resolve;
        video.onerror = () => reject(new Error('This browser cannot open this file. If it is a video, try another browser or convert it to MP4 (H.264).'));
      });
      const length = Number.isFinite(video.duration) ? video.duration : 0;
      if (from && length) {
        video.currentTime = from * length;
        await new Promise(resolve => { video.onseeked = resolve; });
      }
      for (;;) {
        yield {
          picture: await captureVideo(video), time: length ? Math.min(1, video.currentTime / length) : null,
          draw: (context, ...place) => context.drawImage(video, ...place)
        };
        if (video.ended) return;
        // Run until the next frame is on, then hold still while it is being read.
        const frame = nextFrame(video);
        await video.play();
        const more = await frame;
        if (more) video.pause();
        else if (video.error) throw new Error('The video stopped playing halfway. The file may be damaged.');
      }
    } finally {
      video.removeAttribute('src');
      video.load();
      URL.revokeObjectURL(url);
    }
  }

  // Resolves to true at the next new frame, or to false when the video is over.
  function nextFrame(video) {
    return new Promise(resolve => {
      const time = video.currentTime;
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
