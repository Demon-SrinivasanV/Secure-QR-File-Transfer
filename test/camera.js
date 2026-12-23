// A pretend camera: takes a gray image of a screen and returns what a phone would see.
'use strict';
const { random } = require('./helpers.js');

// Paints QR codes in a grid, `scale` pixels per module, 4 light modules around each.
function paint(codes, scale, columns = codes.length) {
  const cell = codes[0].size + 4, rows = Math.ceil(codes.length / columns);
  const width = (columns * cell + 4) * scale, height = (rows * cell + 4) * scale;
  const data = new Uint8Array(width * height).fill(255);
  codes.forEach((code, n) => {
    const x0 = (n % columns * cell + 4) * scale, y0 = (Math.floor(n / columns) * cell + 4) * scale;
    for (let y = 0; y < code.size * scale; y++) {
      for (let x = 0; x < code.size * scale; x++) {
        if (code.modules[Math.floor(y / scale) * code.size + Math.floor(x / scale)]) data[(y0 + y) * width + x0 + x] = 0;
      }
    }
  });
  return { data, width, height };
}

/*
 * width, height  size of the photo
 * fill           how much of the photo's height (or width) the screen takes up
 * roll, tilt, pan  rotation in degrees: in the image plane, and leaning back or sideways
 * lens           barrel (+) or pincushion (-) distortion at the corners, as a fraction
 * blur           Gaussian blur in photo pixels
 * noise          standard deviation of sensor noise, 0-255
 * dark, light    how bright black and white come out
 * shade          how much darker one side is than the other, 0-1
 * glare          a lamp reflected in the screen: [x, y, radius (all 0-1), brightness]
 * jpeg           compression quality 1-100, 0 for none
 */
function photograph(screen, options, seed = 1) {
  const o = Object.assign({ width: 1920, height: 1080, fill: 0.9, roll: 0, tilt: 0, pan: 0, lens: 0, blur: 0, noise: 0, dark: 25, light: 225, shade: 0, glare: null, jpeg: 0, dx: 0, dy: 0 }, options);
  const { width: w, height: h } = o, rnd = random(seed), rad = Math.PI / 180;
  const size = Math.max(screen.width / w, screen.height / h), distance = 2.2;
  // Rows of the rotation matrix, roll then pan then tilt.
  const [cr, sr, ct, st, cp, sp] = [o.roll, o.tilt, o.pan].flatMap(a => [Math.cos(a * rad), Math.sin(a * rad)]);
  const r1 = [cp * cr, st * sp * cr + ct * sr, -ct * sp * cr + st * sr], r2 = [-cp * sr, -st * sp * sr + ct * cr, ct * sp * sr + st * cr];
  const f = o.fill / size * distance; // photo pixels per unit, screen units being its own pixels / (w or h)
  const unit = Math.max(w, h);
  // Homography from screen pixels (centred) to photo pixels (centred), then inverted.
  const H = [f * r1[0], f * r2[0], o.dx * distance * unit, f * r1[1], f * r2[1], o.dy * distance * unit, r1[2] / unit / size, r2[2] / unit / size, distance];
  const [a, b, c, d, e, g, p, q, s] = H;
  const inv = [e * s - g * q, c * q - b * s, b * g - c * e, g * p - d * s, a * s - c * p, c * d - a * g, d * q - e * p, b * p - a * q, a * e - b * d];
  const out = new Float32Array(w * h), corner = Math.hypot(w, h) / 2, sub = 3;
  for (let y = 0, i = 0; y < h; y++) {
    for (let x = 0; x < w; x++, i++) {
      let sum = 0;
      for (let k = 0; k < sub * sub; k++) {
        let u = x + (k % sub + 0.5) / sub - w / 2, v = y + (Math.floor(k / sub) + 0.5) / sub - h / 2;
        const bend = 1 + o.lens * (u * u + v * v) / (corner * corner);
        u *= bend; v *= bend;
        const z = inv[6] * u + inv[7] * v + inv[8];
        const X = Math.floor((inv[0] * u + inv[1] * v + inv[2]) / z + screen.width / 2);
        const Y = Math.floor((inv[3] * u + inv[4] * v + inv[5]) / z + screen.height / 2);
        sum += X >= 0 && Y >= 0 && X < screen.width && Y < screen.height ? screen.data[Y * screen.width + X] : 60; // desk
      }
      out[i] = sum / (sub * sub);
    }
  }
  if (o.blur) gaussian(out, w, h, o.blur);
  for (let y = 0, i = 0; y < h; y++) {
    for (let x = 0; x < w; x++, i++) {
      const level = o.dark + out[i] / 255 * (o.light - o.dark);
      out[i] = level * (1 - o.shade * (x / w * 0.7 + y / h * 0.3)) + (o.noise ? rnd.gauss() * o.noise : 0);
      if (o.glare) out[i] += o.glare[3] * Math.exp(-((x / w - o.glare[0]) ** 2 + (y / h - o.glare[1]) ** 2 * (h / w) ** 2) / o.glare[2] ** 2);
      out[i] = Math.max(0, Math.min(255, out[i]));
    }
  }
  if (o.jpeg) compress(out, w, h, o.jpeg);
  return { data: Uint8ClampedArray.from(out), width: w, height: h };
}

function gaussian(img, w, h, sigma) {
  const reach = Math.ceil(sigma * 3), kernel = Array.from({ length: reach * 2 + 1 }, (_, i) => Math.exp(-((i - reach) ** 2) / (2 * sigma * sigma)));
  const total = kernel.reduce((a, b) => a + b), line = new Float32Array(Math.max(w, h) + 2 * reach);
  for (const [count, length, step, stride] of [[h, w, 1, w], [w, h, w, 1]]) {
    for (let n = 0; n < count; n++) {
      for (let i = 0; i < length + 2 * reach; i++) line[i] = img[n * stride + Math.max(0, Math.min(length - 1, i - reach)) * step];
      for (let i = 0; i < length; i++) {
        let sum = 0;
        for (let k = 0; k < kernel.length; k++) sum += line[i + k] * kernel[k];
        img[n * stride + i * step] = sum / total;
      }
    }
  }
}

// Rounds 8x8 blocks the way JPEG and video codecs do.
function compress(img, w, h, quality) {
  const table = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99];
  const scale = quality < 50 ? 50 / quality : 2 - quality / 50, cosine = [];
  for (let u = 0; u < 8; u++) for (let x = 0; x < 8; x++) cosine.push((u ? 0.5 : Math.SQRT1_2 / 2 * 1) * Math.cos((2 * x + 1) * u * Math.PI / 16));
  const a = new Float32Array(64), b = new Float32Array(64);
  for (let by = 0; by + 8 <= h; by += 8) for (let bx = 0; bx + 8 <= w; bx += 8) {
    for (let y = 0; y < 8; y++) for (let u = 0; u < 8; u++) {
      let s = 0;
      for (let x = 0; x < 8; x++) s += (img[(by + y) * w + bx + x] - 128) * cosine[u * 8 + x];
      a[y * 8 + u] = s;
    }
    for (let v = 0; v < 8; v++) for (let u = 0; u < 8; u++) {
      let s = 0;
      for (let y = 0; y < 8; y++) s += a[y * 8 + u] * cosine[v * 8 + y];
      const q = Math.max(1, table[v * 8 + u] * scale);
      b[v * 8 + u] = Math.round(s / q) * q;
    }
    for (let v = 0; v < 8; v++) for (let x = 0; x < 8; x++) {
      let s = 0;
      for (let u = 0; u < 8; u++) s += b[v * 8 + u] * cosine[u * 8 + x];
      a[v * 8 + x] = s;
    }
    for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) {
      let s = 0;
      for (let v = 0; v < 8; v++) s += a[v * 8 + x] * cosine[v * 8 + y];
      img[(by + y) * w + bx + x] = s + 128;
    }
  }
}

module.exports = { paint, photograph };
