/*
 * QR code reader for camera pictures: finds every code in an image and reads it.
 *
 *   1. threshold      split the image into dark and light
 *   2. findFinders    look for the square corner marks
 *   3. findTriples    combine three marks into a possible code
 *   4. fitGrid        work out where every module lies, following perspective and lens
 *                     distortion by locking on to the small alignment marks inside
 *   5. sampleGrid     read the brightness of every module
 *   6. readModules    decide dark or light, undo blur if needed, correct errors
 *
 * Runs in the reader only, so unlike the other files it uses modern JavaScript.
 *
 * An image is { data, width, height } with one byte per pixel, 0 being black. Points
 * are continuous: pixel (3, 5) covers x from 3 to 4 and y from 5 to 6. Module (0, 0) of
 * a code likewise covers 0 to 1, so its centre is at 0.5.
 */
(function (root) {
  'use strict';
  const SQ = root.SQ = root.SQ || {};
  const gf = SQ.gf, qr = SQ.qr;

  // ---- Images ----

  function halve(img) {
    const w = img.width >> 1, h = img.height >> 1, from = img.data, out = new Uint8Array(w * h);
    for (let y = 0, o = 0; y < h; y++) {
      for (let x = 0, a = 2 * y * img.width, b = a + img.width; x < w; x++, a += 2, b += 2) {
        out[o++] = from[a] + from[a + 1] + from[b] + from[b + 1] + 2 >> 2;
      }
    }
    return { data: out, width: w, height: h };
  }

  // Brightness between pixels, by bilinear interpolation.
  function at(img, x, y) {
    x -= 0.5;
    y -= 0.5;
    const w = img.width, d = img.data;
    if (x < 0) x = 0; else if (x > w - 1.001) x = w - 1.001;
    if (y < 0) y = 0; else if (y > img.height - 1.001) y = img.height - 1.001;
    const x0 = x | 0, y0 = y | 0, i = y0 * w + x0;
    x -= x0;
    y -= y0;
    const top = d[i] + (d[i + 1] - d[i]) * x, low = d[i + w] + (d[i + w + 1] - d[i + w]) * x;
    return top + (low - top) * y;
  }

  // ---- 1. Threshold ----

  /*
   * Marks the dark pixels: those below a limit that follows the light across the image.
   * There are two ways to set it, each looking at an area an eighth of the image wide:
   *
   *   extremes  halfway between the darkest and lightest spot. Exact even in a blurred
   *             picture, where it keeps the thin rings of a finder pattern apart.
   *   averages  halfway between the average dark and average light pixel. Holds up when
   *             a black screen edge or a reflection would throw the extremes off.
   */
  function threshold(img, averages) {
    const w = img.width, h = img.height, d = img.data, cols = w + 7 >> 3, rows = h + 7 >> 3;
    const reach = Math.max(2, Math.min(w, h) >> 7), dark = new Uint8Array(w * h);
    const limit = averages ? averageLimits(img, cols, rows, reach) : extremeLimits(img, cols, rows, reach);
    for (let y = 0, i = 0; y < h; y++) {
      for (let x = 0, r = (y >> 3) * cols; x < w; x++, i++) dark[i] = d[i] < limit[r + (x >> 3)] ? 1 : 0;
    }
    return dark;
  }

  // One limit for every block of 8x8 pixels.
  function extremeLimits(img, cols, rows, reach) {
    const w = img.width, h = img.height, d = img.data;
    let low = new Float32Array(cols * rows).fill(255), high = new Float32Array(cols * rows);
    for (let y = 0; y + 1 < h; y += 2) {
      for (let x = 0, i = y * w, r = (y >> 3) * cols; x + 1 < w; x += 2, i += 2) {
        const v = (d[i] + d[i + 1] + d[i + w] + d[i + w + 1]) / 4, b = r + (x >> 3); // average out noise
        if (v < low[b]) low[b] = v;
        if (v > high[b]) high[b] = v;
      }
    }
    // Spread the extremes over the neighbourhood, first along rows, then along columns.
    // The window is cut at multiples of its width. Running extremes from each cut, in
    // both directions, then give the extreme of any window from just two values.
    const wide = 2 * reach + 1, line = new Float32Array(Math.max(cols, rows) + 4 * wide), up = line.slice(), down = line.slice();
    function spread(from, pick, start) {
      const out = Float32Array.from(from);
      for (const [lines, length, next, step] of [[rows, cols, cols, 1], [cols, rows, 1, cols]]) {
        const end = Math.ceil((length + 2 * reach) / wide) * wide;
        line.fill(start, 0, end);
        for (let n = 0; n < lines; n++) {
          for (let i = 0, o = n * next; i < length; i++, o += step) line[reach + i] = out[o];
          for (let i = 0; i < end; i++) up[i] = i % wide ? pick(up[i - 1], line[i]) : line[i];
          for (let i = end - 1; i >= 0; i--) down[i] = i % wide === wide - 1 ? line[i] : pick(down[i + 1], line[i]);
          for (let i = 0, o = n * next; i < length; i++, o += step) out[o] = pick(down[i], up[i + 2 * reach]);
        }
      }
      return out;
    }
    low = spread(low, Math.min, 255);
    high = spread(high, Math.max, 0);
    // Where there is far less contrast than elsewhere, there is only noise.
    let most = 0;
    for (let i = 0; i < low.length; i++) most = Math.max(most, high[i] - low[i]);
    return low.map((v, i) => high[i] - v < Math.max(8, most * 0.15) ? 0 : (v + high[i]) / 2);
  }

  function averageLimits(img, cols, rows, reach) {
    const w = img.width, h = img.height, d = img.data, stride = cols + 1, limit = new Float32Array(cols * rows);
    // Running totals over the blocks, of all pixels and of those below the limit, so
    // that the total of any rectangle takes four lookups.
    const [allSum, allCount, lowSum, lowCount] = [0, 1, 2, 3].map(() => new Float64Array(stride * (rows + 1)));
    function addUp(sumTo, countTo, below) {
      const sum = new Uint32Array(cols), count = new Uint32Array(cols);
      for (let r = 0; r < rows; r++) {
        sum.fill(0);
        count.fill(0);
        for (let y = r * 8, end = Math.min(h, y + 8); y < end; y++) {
          for (let x = 0, i = y * w; x < w; x++, i++) {
            const c = x >> 3;
            if (!below || d[i] < limit[r * cols + c]) { sum[c] += d[i]; count[c]++; }
          }
        }
        for (let c = 0, s = 0, n = 0, o = (r + 1) * stride + 1; c < cols; c++, o++) {
          sumTo[o] = sumTo[o - stride] + (s += sum[c]);
          countTo[o] = countTo[o - stride] + (n += count[c]);
        }
      }
    }
    function setLimits(formula) {
      for (let r = 0, o = 0; r < rows; r++) {
        const top = Math.max(0, r - reach) * stride, bottom = Math.min(rows, r + reach + 1) * stride;
        for (let c = 0; c < cols; c++, o++) {
          const left = Math.max(0, c - reach), right = Math.min(cols, c + reach + 1);
          limit[o] = formula(t => t[bottom + right] - t[top + right] - t[bottom + left] + t[top + left]);
        }
      }
    }
    addUp(allSum, allCount, false);
    setLimits(around => around(allSum) / around(allCount));
    addUp(lowSum, lowCount, true);
    setLimits(around => {
      const count = around(allCount), low = around(lowSum), lows = around(lowCount);
      const darkest = low / lows, lightest = (around(allSum) - low) / (count - lows);
      return lightest - darkest > 8 ? (darkest + lightest) / 2 : 0;
    });
    return limit;
  }

  // ---- 2. Finder patterns ----

  // The mark looks like dark:light:dark:light:dark = 1:1:3:1:1 along any line through
  // its centre. Returns the size of one module, or 0. Glare and blur make all dark runs
  // longer or shorter together, so this compares sums of a dark and a light run.
  function moduleSize(a, b, c, d, e) {
    const m = (a + e + 2 * (b + c + d)) / 12, slack = m * 0.5 + 0.8;
    return Math.abs(a + b - 2 * m) < slack && Math.abs(d + e - 2 * m) < slack &&
           Math.abs(b + c - 4 * m) < slack * 1.3 && Math.abs(c + d - 4 * m) < slack * 1.3 &&
           c > m * 1.6 && Math.min(a, b, d, e) > m * 0.25 ? m : 0;
  }

  const SMALLEST = 1.7; // pixels per module, below which nothing can be read

  function findFinders(dark, width, height) {
    const found = [];

    // Measures the five runs along a line through dark pixel (x, y).
    // Returns { size, shift }: module size and distance to the true centre, in steps.
    function cross(x, y, dx, dy) {
      const runs = [0, 0, 0, 0, 0, 0];
      for (let side = 0; side < 2; side++, dx = -dx, dy = -dy) {
        let px = x, py = y;
        for (let part = 0; part < 3; part++) {
          let n = 0;
          for (; px >= 0 && py >= 0 && px < width && py < height && dark[py * width + px] === (part === 1 ? 0 : 1); n++) {
            px += dx;
            py += dy;
          }
          if (!n) return null;
          runs[side * 3 + part] = n;
        }
      }
      const size = moduleSize(runs[2], runs[1], runs[0] + runs[3] - 1, runs[4], runs[5]);
      return size ? { size, shift: (runs[0] - runs[3]) / 2 } : null;
    }

    function check(x, y) {
      for (const f of found) {
        if (Math.abs(f.x - x) < f.size * 1.5 && Math.abs(f.y - y) < f.size * 1.5) return;
      }
      x |= 0;
      const down = cross(x, y, 0, 1);
      if (!down) return;
      const cy = Math.round(y + down.shift), over = cross(x, cy, 1, 0);
      if (!over || over.size > down.size * 2 || down.size > over.size * 2) return;
      const cx = Math.round(x + over.shift);
      if (!cross(cx, cy, 1, 1) || !cross(cx, cy, 1, -1)) return;
      const size = (over.size + down.size) / 2;
      if (size >= SMALLEST) found.push({ x: x + 0.5 + over.shift, y: y + 0.5 + down.shift, size });
    }

    for (let y = 1; y < height; y += 2) {
      let a = 0, b = 0, c = 0, d = 0, run = 0, color = 0;
      for (let x = 0, i = y * width; x < width; x++, i++) {
        if (dark[i] === color) {
          run++;
          continue;
        }
        if (color && a && moduleSize(a, b, c, d, run)) check(x - run - d - c / 2, y);
        a = b; b = c; c = d; d = run;
        run = 1;
        color ^= 1;
      }
    }
    return found;
  }

  // ---- 3. Triples ----

  // Pairs up marks that could be the corners of one code, most plausible first.
  function findTriples(finders) {
    const out = [];
    for (const corner of finders) {
      for (let i = 0; i < finders.length; i++) {
        const p = finders[i];
        if (p === corner) continue;
        const px = p.x - corner.x, py = p.y - corner.y, pl = Math.hypot(px, py);
        for (let j = i + 1; j < finders.length; j++) {
          const q = finders[j];
          if (q === corner) continue;
          const big = Math.max(corner.size, p.size, q.size), little = Math.min(corner.size, p.size, q.size);
          if (big > little * 1.6) continue;
          const qx = q.x - corner.x, qy = q.y - corner.y, ql = Math.hypot(qx, qy);
          const cosine = Math.abs(px * qx + py * qy) / (pl * ql), uneven = Math.abs(pl - ql) / Math.max(pl, ql);
          if (cosine > 0.4 || uneven > 0.4) continue;
          // Straight lines cut a tilted mark at a slant, which makes it look bigger.
          const slant = Math.max(Math.abs(px), Math.abs(py)) / pl;
          const across = (pl + ql) / 2 / ((corner.size + p.size + q.size) / 3 * slant);
          if (across < 11 || across > 200) continue;
          const right = px * qy - py * qx > 0;
          out.push({
            corner, right: right ? p : q, below: right ? q : p,
            across, score: cosine + uneven + (big / little - 1) / 2 + across / 2000
          });
        }
      }
    }
    return out.sort((a, b) => a.score - b.score);
  }

  // ---- Linear algebra ----

  // Solves the n x n system in `m`, given as rows of n + 1 numbers. False if singular.
  function solve(m, n) {
    const w = n + 1;
    for (let i = 0; i < n; i++) {
      let best = i;
      for (let r = i + 1; r < n; r++) if (Math.abs(m[r * w + i]) > Math.abs(m[best * w + i])) best = r;
      if (Math.abs(m[best * w + i]) < 1e-12) return false;
      for (let c = i; c < w; c++) {
        const t = m[i * w + c];
        m[i * w + c] = m[best * w + c];
        m[best * w + c] = t;
      }
      for (let r = 0; r < n; r++) {
        if (r === i) continue;
        const f = m[r * w + i] / m[i * w + i];
        if (f) for (let c = i; c < w; c++) m[r * w + c] -= f * m[i * w + c];
      }
    }
    for (let i = 0; i < n; i++) m[i * w + n] /= m[i * w + i];
    return true;
  }

  // Adds one equation, row . unknowns = value, to a least-squares system.
  function addEquation(m, n, row, value, weight) {
    for (let i = 0; i < n; i++) {
      const f = row[i] * weight;
      if (!f) continue;
      for (let j = 0; j < n; j++) m[i * (n + 1) + j] += f * row[j];
      m[i * (n + 1) + n] += f * value;
    }
  }

  // Least-squares perspective transform. points: [x, y, X, Y, weight] maps (x, y) to
  // (X, Y). Returns the 9 matrix entries or null.
  function fitPerspective(points) {
    let cx = 0, cy = 0, CX = 0, CY = 0, spread = 0, SPREAD = 0;
    for (const p of points) { cx += p[0]; cy += p[1]; CX += p[2]; CY += p[3]; }
    const n = points.length;
    cx /= n; cy /= n; CX /= n; CY /= n;
    for (const p of points) {
      spread += Math.hypot(p[0] - cx, p[1] - cy);
      SPREAD += Math.hypot(p[2] - CX, p[3] - CY);
    }
    const s = n / spread, S = n / SPREAD, m = new Float64Array(72), row = new Float64Array(8);
    for (const p of points) {
      const x = (p[0] - cx) * s, y = (p[1] - cy) * s, X = (p[2] - CX) * S, Y = (p[3] - CY) * S;
      row.set([x, y, 1, 0, 0, 0, -X * x, -X * y]);
      addEquation(m, 8, row, X, p[4]);
      row.set([0, 0, 0, x, y, 1, -Y * x, -Y * y]);
      addEquation(m, 8, row, Y, p[4]);
    }
    if (!solve(m, 8)) return null;
    const h = i => m[i * 9 + 8], out = new Float64Array(9);
    // Undo the scaling that kept the numbers well behaved.
    const g = h(6) * s, k = h(7) * s, one = 1 - g * cx - k * cy;
    const a = h(0) * s, b = h(1) * s, c = h(2) - a * cx - b * cy;
    const d = h(3) * s, e = h(4) * s, f = h(5) - d * cx - e * cy;
    out.set([a / S + CX * g, b / S + CX * k, c / S + CX * one, d / S + CY * g, e / S + CY * k, f / S + CY * one, g, k, one]);
    return out;
  }

  function project(h, x, y) {
    const w = h[6] * x + h[7] * y + h[8];
    return [(h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w];
  }

  // ---- Locking on to a known mark ----

  /*
   * A mark made of square rings, slightly blurred, as a list of sample points with the
   * brightness expected there. `align` shifts, and optionally stretches and turns, a
   * frame until the image matches (Gauss-Newton, with derivatives taken from the mark
   * so they are known in advance and free of noise).
   *
   * A frame is { x, y, ax, ay, bx, by }: a centre and the image vectors of one module
   * to the right and one module down.
   */
  function makeMark(reach, brightness, stretch) {
    const points = [], n = stretch ? 8 : 4;
    const level = (u, v) => brightness(Math.max(Math.abs(u), Math.abs(v)));
    for (let v = -reach + 1 / 6; v < reach; v += 1 / 3) {
      for (let u = -reach + 1 / 6; u < reach; u += 1 / 3) {
        const du = (level(u + 0.05, v) - level(u - 0.05, v)) * 10, dv = (level(u, v + 0.05) - level(u, v - 0.05)) * 10;
        points.push({ u, v, row: stretch ? [1, level(u, v), du, dv, du * u, du * v, dv * u, dv * v] : [1, level(u, v), du, dv] });
      }
    }
    // The left-hand side of the least-squares system never changes, so invert it once.
    const inverse = [];
    for (let i = 0; i < n; i++) {
      const m = new Float64Array(n * (n + 1));
      for (const p of points) addEquation(m, n, p.row, 0, 1);
      m[i * (n + 1) + n] = 1;
      solve(m, n);
      inverse.push(Array.from({ length: n }, (_, r) => m[r * (n + 1) + n]));
    }

    return function align(img, frame, rounds) {
      const sums = new Float64Array(n), t = new Float64Array(n);
      let total = 0, squares = 0;
      for (let round = 0; ; round++) {
        sums.fill(0);
        total = squares = 0;
        for (const p of points) {
          const value = at(img, frame.x + p.u * frame.ax + p.v * frame.bx, frame.y + p.u * frame.ay + p.v * frame.by);
          total += value;
          squares += value * value;
          for (let i = 0; i < n; i++) sums[i] += p.row[i] * value;
        }
        for (let i = 0; i < n; i++) {
          t[i] = 0;
          for (let j = 0; j < n; j++) t[i] += inverse[i][j] * sums[j];
        }
        const contrast = t[1];
        if (contrast < 4) return null;
        if (round === rounds) {
          // How much of what we see the mark explains, from 0 to 1.
          let explained = 0;
          for (let i = 0; i < n; i++) explained += t[i] * sums[i];
          const mean = total * total / points.length;
          return { dark: t[0], light: t[0] + contrast, match: (explained - mean) / (squares - mean + 1e-9) };
        }
        const limit = v => Math.max(-0.5, Math.min(0.5, v / contrast));
        const du = limit(t[2]), dv = limit(t[3]), { ax, ay, bx, by } = frame;
        frame.x -= du * ax + dv * bx;
        frame.y -= du * ay + dv * by;
        if (stretch) {
          const uu = limit(t[4]) / 2, uv = limit(t[5]) / 2, vu = limit(t[6]) / 2, vv = limit(t[7]) / 2;
          frame.ax -= uu * ax + vu * bx;
          frame.ay -= uu * ay + vu * by;
          frame.bx -= uv * ax + vv * bx;
          frame.by -= uv * ay + vv * by;
        }
      }
    };
  }

  const ramp = v => Math.max(0, Math.min(1, v));
  // Rings change at 1.5, 2.5 and 3.5 modules from the centre of a finder pattern,
  // and at 0.5 and 1.5 modules in an alignment pattern.
  const alignFinder = makeMark(4.4, r => r < 2 ? ramp(r - 1) : r < 3 ? ramp(3 - r) : ramp(r - 3), true);
  const alignMark = makeMark(2.3, r => r < 1 ? ramp(r) : ramp(2 - r), false);

  // Looks for an alignment pattern up to `reach` modules around the frame's centre.
  function findAlignment(img, frame, reach) {
    let best = 0.5, bu = 0, bv = 0;
    for (let v = -reach; v <= reach; v += 0.5) {
      for (let u = -reach; u <= reach; u += 0.5) {
        let all = 0, light = 0, squares = 0;
        for (let j = -2; j <= 2; j++) {
          for (let i = -2; i <= 2; i++) {
            const value = at(img, frame.x + (u + i) * frame.ax + (v + j) * frame.bx, frame.y + (u + i) * frame.ay + (v + j) * frame.by);
            all += value;
            squares += value * value;
            if (i * i <= 1 && j * j <= 1 && (i || j)) light += value;
          }
        }
        // Correlation with the ideal pattern of 8 light modules among 25.
        const spread = squares - all * all / 25;
        const score = (light - all * 8 / 25) / Math.sqrt(spread * 5.44 + 1) - (Math.abs(u) + Math.abs(v)) * 0.02;
        if (score > best) { best = score; bu = u; bv = v; }
      }
    }
    if (best === 0.5) return false;
    frame.x += bu * frame.ax + bv * frame.bx;
    frame.y += bu * frame.ay + bv * frame.by;
    const { x, y } = frame, fit = alignMark(img, frame, 3);
    const moved = Math.hypot(frame.x - x, frame.y - y), unit = Math.hypot(frame.ax, frame.ay);
    return !!fit && fit.match > 0.4 && moved < unit;
  }

  // ---- 4. The grid ----

  /*
   * How clearly dark and light alternate along the lines that connect the three marks:
   * 1 is perfect, and marks that do not belong together end up near 0. Blur lowers it
   * too. Only looks at both ends of the lines, where the marks still tell exactly where
   * the modules are.
   */
  function timing(img, [corner, right, below], across) {
    const reach = Math.min(16, Math.floor((across - 8) / 2) + 1);
    let sum = 0, squares = 0, count = 0;
    for (const [f, u, v, du, dv] of [[corner, 5, 3, 1, 0], [right, -5, 3, -1, 0], [corner, 3, 5, 0, 1], [below, 3, -5, 0, -1]]) {
      const line = [];
      for (let i = 0; i < reach; i++) {
        const x = u + i * du, y = v + i * dv;
        line.push(at(img, f.x + x * f.ax + y * f.bx, f.y + x * f.ay + y * f.by));
      }
      for (let i = 1; i < reach - 1; i++) {
        const step = (line[i] - (line[i - 1] + line[i + 1]) / 2) * (i & 1 ? 1 : -1);
        sum += step;
        squares += step * step;
        count++;
      }
    }
    return sum / Math.sqrt(count * squares + 1);
  }

  // Locks on to the three marks of a triple. Returns null if they do not hold up.
  function fitFinders(img, triple, scale) {
    const { corner, right, below, across } = triple, frames = [];
    const unit = v => v / across / scale;
    for (const f of [corner, right, below]) {
      const frame = {
        x: f.x / scale, y: f.y / scale,
        ax: unit(right.x - corner.x), ay: unit(right.y - corner.y),
        bx: unit(below.x - corner.x), by: unit(below.y - corner.y)
      };
      const fit = alignFinder(img, frame, 6);
      if (!fit || fit.match < 0.5) return null;
      frames.push(Object.assign(frame, fit));
    }
    return frames;
  }

  // How many modules `to` lies from `from`, measured with the frame's own vectors.
  function modulesBetween(frame, from, to) {
    const dx = to.x - from.x, dy = to.y - from.y, area = frame.ax * frame.by - frame.ay * frame.bx;
    return [(dx * frame.by - dy * frame.bx) / area, (dy * frame.ax - dx * frame.ay) / area];
  }

  // Candidate versions, best first.
  function guessVersions(img, frames) {
    const [corner, right, below] = frames;
    const width = (modulesBetween(corner, corner, right)[0] + modulesBetween(right, corner, right)[0]) / 2;
    const height = (modulesBetween(corner, corner, below)[1] + modulesBetween(below, corner, below)[1]) / 2;
    const guess = ((width + height) / 2 - 10) / 4;
    if (!(guess > 0.4 && guess < 45)) return [];
    if (guess > 5.5) {
      // Versions 7 and up state their number next to two of the finder patterns.
      let best = 0, bestScore = 0;
      for (let v = 7; v <= 40; v++) {
        if (Math.abs(v - guess) > 1.5 + guess * 0.12) continue;
        const bits = qr.versionBits(v);
        let score = 0;
        for (const f of [right, below]) {
          const middle = (f.dark + f.light) / 2;
          let sum = 0;
          for (let i = 0; i < 18; i++) {
            const near = i % 3 - 7, along = (i / 3 | 0) - 3, u = f === right ? near : along, w = f === right ? along : near;
            const value = (middle - at(img, f.x + u * f.ax + w * f.bx, f.y + u * f.ay + w * f.by)) / (f.light - f.dark) * 2;
            sum += Math.max(-1, Math.min(1, value)) * (bits >> i & 1 ? 1 : -1);
          }
          score = Math.max(score, sum);
        }
        if (score > bestScore) { bestScore = score; best = v; }
      }
      if (bestScore > 6) return [best];
      if (guess > 8) return [];
    }
    const near = Math.max(1, Math.min(40, Math.round(guess))), other = guess > near ? near + 1 : near - 1;
    return other >= 1 && other <= 40 ? [near, other] : [near];
  }

  // Finds where every module lies: a perspective transform plus small corrections at
  // the alignment patterns, which take care of lens distortion and curved screens.
  function fitGrid(img, frames, version) {
    const layout = SQ.qrLayout(version), size = layout.size, align = layout.align, n = align.length;
    const points = [], centres = [[3.5, 3.5], [size - 3.5, 3.5], [3.5, size - 3.5]];
    frames.forEach((f, i) => {
      for (const [u, v] of [[-3, -3], [3, -3], [-3, 3], [3, 3]]) {
        points.push([centres[i][0] + u, centres[i][1] + v, f.x + u * f.ax + v * f.bx, f.y + u * f.ay + v * f.by, 1]);
      }
    });
    let h = fitPerspective(points);
    if (!h) return null;

    // offsets[j * n + i]: how far the pattern at (align[i], align[j]) is from where h says.
    const seen = new Array(n * n).fill(null), order = [];
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const x = align[i] + 0.5, y = align[j] + 0.5;
      const f = i === 0 && j === 0 ? 0 : i === n - 1 && j === 0 ? 1 : i === 0 && j === n - 1 ? 2 : -1;
      if (f >= 0) {
        const u = x - centres[f][0], v = y - centres[f][1], frame = frames[f];
        seen[j * n + i] = [frame.x + u * frame.ax + v * frame.bx, frame.y + u * frame.ay + v * frame.by];
      } else {
        order.push({ i, j, x, y, distance: Math.min(...centres.map(c => Math.hypot(c[0] - x, c[1] - y))) });
      }
    }
    // Work outwards from the finder patterns, so each search starts from close by.
    order.sort((a, b) => a.distance - b.distance);
    for (const node of order) {
      const [x, y] = project(h, node.x, node.y), [xr, yr] = project(h, node.x + 1, node.y), [xd, yd] = project(h, node.x, node.y + 1);
      const frame = { x, y, ax: xr - x, ay: yr - y, bx: xd - x, by: yd - y };
      // Expect the same error here as at the patterns already found around it.
      let ox = 0, oy = 0, count = 0;
      for (let j = Math.max(0, node.j - 1); j <= Math.min(n - 1, node.j + 1); j++) {
        for (let i = Math.max(0, node.i - 1); i <= Math.min(n - 1, node.i + 1); i++) {
          const s = seen[j * n + i];
          if (!s) continue;
          const [px, py] = project(h, align[i] + 0.5, align[j] + 0.5);
          ox += s[0] - px;
          oy += s[1] - py;
          count++;
        }
      }
      if (count) { frame.x += ox / count; frame.y += oy / count; }
      if (!findAlignment(img, frame, n === 2 ? 3 : 2)) continue;
      seen[node.j * n + node.i] = [frame.x, frame.y];
      points.push([node.x, node.y, frame.x, frame.y, 2]);
      h = fitPerspective(points) || h;
    }

    const shift = new Float64Array(n * n * 2);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const s = seen[j * n + i];
      if (!s) continue;
      const [px, py] = project(h, align[i] + 0.5, align[j] + 0.5);
      shift[(j * n + i) * 2] = s[0] - px;
      shift[(j * n + i) * 2 + 1] = s[1] - py;
    }
    // Patterns that were not found take the average of their neighbours.
    for (let pass = 0; pass < n; pass++) {
      for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
        if (seen[j * n + i]) continue;
        let ox = 0, oy = 0, count = 0;
        for (const [di, dj] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          if (i + di < 0 || j + dj < 0 || i + di >= n || j + dj >= n) continue;
          ox += shift[((j + dj) * n + i + di) * 2];
          oy += shift[((j + dj) * n + i + di) * 2 + 1];
          count++;
        }
        shift[(j * n + i) * 2] = ox / count;
        shift[(j * n + i) * 2 + 1] = oy / count;
      }
    }
    return { h, shift, layout };
  }

  // ---- 5. Sampling ----

  function sampleGrid(img, grid) {
    const { h, shift, layout } = grid, { size, align } = layout, n = align.length, out = new Float32Array(size * size);
    // Which pair of alignment columns each module lies between, and how far along.
    const cell = new Uint8Array(size), part = new Float32Array(size);
    for (let i = 0, c = 0; n && i < size; i++) {
      while (c < n - 2 && i > align[c + 1]) c++;
      cell[i] = c;
      part[i] = Math.max(0, Math.min(1, (i - align[c]) / (align[c + 1] - align[c])));
    }
    for (let y = 0, o = 0; y < size; y++) {
      for (let x = 0; x < size; x++, o++) {
        const w = h[6] * (x + 0.5) + h[7] * (y + 0.5) + h[8];
        let X = (h[0] * (x + 0.5) + h[1] * (y + 0.5) + h[2]) / w, Y = (h[3] * (x + 0.5) + h[4] * (y + 0.5) + h[5]) / w;
        if (n) {
          const a = (cell[y] * n + cell[x]) * 2, b = a + 2 * n, u = part[x], v = part[y];
          X += (shift[a] * (1 - u) + shift[a + 2] * u) * (1 - v) + (shift[b] * (1 - u) + shift[b + 2] * u) * v;
          Y += (shift[a + 1] * (1 - u) + shift[a + 3] * u) * (1 - v) + (shift[b + 1] * (1 - u) + shift[b + 3] * u) * v;
        }
        out[o] = at(img, X, Y);
      }
    }
    return out;
  }

  // ---- 6. From brightness to text ----

  // Average of `values` over a square of modules around each one, counting only modules
  // where `weights` is 1 (or all, if null).
  function localAverage(values, weights, size, reach) {
    const w = size + 1, sums = new Float64Array(w * w), counts = new Float64Array(w * w), out = new Float32Array(size * size);
    for (let y = 0, i = 0; y < size; y++) {
      for (let x = 0, sum = 0, count = 0; x < size; x++, i++) {
        const weight = weights ? weights[i] : 1;
        sum += values[i] * weight;
        count += weight;
        sums[(y + 1) * w + x + 1] = sums[y * w + x + 1] + sum;
        counts[(y + 1) * w + x + 1] = counts[y * w + x + 1] + count;
      }
    }
    const all = sums[w * w - 1] / Math.max(1, counts[w * w - 1]);
    for (let y = 0, i = 0; y < size; y++) {
      const top = Math.max(0, y - reach) * w, low = Math.min(size, y + reach + 1) * w;
      for (let x = 0; x < size; x++, i++) {
        const left = Math.max(0, x - reach), right = Math.min(size, x + reach + 1);
        const count = counts[low + right] - counts[top + right] - counts[low + left] + counts[top + left];
        out[i] = count ? (sums[low + right] - sums[top + right] - sums[low + left] + sums[top + left]) / count : all;
      }
    }
    return out;
  }

  // Turns brightness into darkness: about +1 for dark modules and -1 for light ones,
  // judged against the dark and light modules nearby.
  function judge(samples, size, reach) {
    const middle = localAverage(samples, null, size, reach), n = samples.length;
    const isDark = new Uint8Array(n), isLight = new Uint8Array(n), out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      isDark[i] = samples[i] < middle[i] ? 1 : 0;
      isLight[i] = 1 - isDark[i];
    }
    const dark = localAverage(samples, isDark, size, reach), light = localAverage(samples, isLight, size, reach);
    for (let i = 0; i < n; i++) {
      out[i] = (light[i] + dark[i] - 2 * samples[i]) / Math.max(2, light[i] - dark[i]);
    }
    return out;
  }

  /*
   * Undoes blur. When the picture is soft, each module's brightness has some of its
   * neighbours mixed in. With most modules already judged correctly, we can measure how
   * much each of the 8 neighbours leaks in, subtract that, and judge again.
   */
  function unblur(darkness, size, rounds) {
    const n = 10, around = [0, -1, 1, -size, size, -size - 1, -size + 1, size - 1, size + 1];
    const out = Float32Array.from(darkness), bit = new Int8Array(size * size), row = new Float64Array(n);
    for (let round = 0; round < rounds; round++) {
      for (let i = 0; i < out.length; i++) bit[i] = out[i] > 0 ? 1 : -1;
      const m = new Float64Array(n * (n + 1));
      row[9] = 1;
      for (let y = 1; y < size - 1; y++) {
        for (let x = 1 + y % 2, i = y * size + x; x < size - 1; x += 2, i += 2) {
          for (let k = 0; k < 9; k++) row[k] = bit[i + around[k]];
          for (let a = 0; a < n; a++) {
            const f = row[a];
            for (let b = a; b < n; b++) m[a * 11 + b] += f * row[b];
            m[a * 11 + 10] += f * darkness[i];
          }
        }
      }
      for (let a = 0; a < n; a++) for (let b = 0; b < a; b++) m[a * 11 + b] = m[b * 11 + a];
      if (!solve(m, n)) return null;
      const leak = Array.from({ length: n }, (_, k) => m[k * 11 + 10]);
      if (leak[0] < 0.1) return null;
      for (let y = 0, i = 0; y < size; y++) {
        for (let x = 0; x < size; x++, i++) {
          let value = darkness[i] - leak[9];
          const inside = x > 0 && y > 0 && x < size - 1 && y < size - 1;
          for (let k = 1; k < 9; k++) {
            value -= leak[k] * (inside ? bit[i + around[k]] : edge(x, y, k));
          }
          out[i] = value / leak[0];
        }
      }
    }
    return out;

    // The k-th neighbour of a module on the border. The quiet zone outside is light.
    function edge(x, y, k) {
      const dx = [0, -1, 1, 0, 0, -1, 1, -1, 1][k], dy = [0, 0, 0, -1, 1, -1, -1, 1, 1][k];
      const nx = x + dx, ny = y + dy;
      return nx < 0 || ny < 0 || nx >= size || ny >= size ? -1 : bit[ny * size + nx];
    }
  }

  // Corrects one block in place (Berlekamp-Massey, Chien search, Forney). `erased`
  // lists positions known to be doubtful. Returns false if there are too many errors.
  function correct(block, check, erased) {
    const n = block.length, product = gf.product, syndromes = new Uint8Array(check);
    let any = 0;
    for (let i = 0; i < check; i++) {
      let s = 0;
      for (let j = 0, row = gf.exp[i] << 8; j < n; j++) s = product[row | s] ^ block[j];
      syndromes[i] = s;
      any |= s;
    }
    if (!any) return true;

    // Start from a locator that already contains the erased positions.
    let locator = new Uint8Array(check + 1), previous, size = erased.length;
    locator[0] = 1;
    erased.forEach((position, k) => {
      const root = gf.exp[n - 1 - position] << 8;
      for (let i = k + 1; i > 0; i--) locator[i] ^= product[root | locator[i - 1]];
    });
    previous = locator.slice();
    for (let r = size, gap = 1, last = 1; r < check; r++) {
      let d = 0;
      for (let i = 0; i <= size; i++) d ^= product[locator[i] << 8 | syndromes[r - i]];
      if (!d) { gap++; continue; }
      const factor = product[d << 8 | gf.inverse(last)] << 8, old = locator.slice();
      for (let i = 0; i + gap <= check; i++) locator[i + gap] ^= product[factor | previous[i]];
      if (2 * size <= r + erased.length) {
        size = r + 1 + erased.length - size;
        previous = old;
        last = d;
        gap = 1;
      } else {
        gap++;
      }
    }
    if (2 * size - erased.length > check) return false;

    const evaluator = new Uint8Array(check);
    for (let i = 0; i < check; i++) {
      for (let j = 0; j <= Math.min(i, size); j++) evaluator[i] ^= product[locator[j] << 8 | syndromes[i - j]];
    }
    let found = 0;
    for (let j = 0; j < n; j++) {
      const power = n - 1 - j, inverse = (255 - power) % 255;
      let value = 0, slope = 0;
      for (let i = 0; i <= size; i++) {
        const term = product[locator[i] << 8 | gf.exp[inverse * i % 255]];
        value ^= term;
        if (i & 1) slope ^= term;
      }
      if (value) continue;
      found++;
      let top = 0;
      for (let i = 0; i < check; i++) top ^= product[evaluator[i] << 8 | gf.exp[inverse * i % 255]];
      if (!slope) return false;
      block[j] ^= product[top << 8 | gf.inverse(slope)];
    }
    return found === size;
  }

  // Reads the text out of the corrected bytes. Null if it is not well-formed.
  function readText(bytes, version) {
    let p = 0, out = '';
    const end = bytes.length * 8;
    const take = n => {
      let v = 0;
      for (; n > 0; n--, p++) v = v << 1 | bytes[p >> 3] >> 7 - (p & 7) & 1;
      return v;
    };
    while (p + 4 <= end) {
      const mode = take(4);
      if (mode === 0) break;
      if (mode === 2) {
        const count = take(qr.countBits(version));
        if (p + (count >> 1) * 11 + (count & 1) * 6 > end) return null;
        for (let i = 0; i + 1 < count; i += 2) {
          const v = take(11);
          if (v >= 2025) return null;
          out += SQ.ALPHANUMERIC[v / 45 | 0] + SQ.ALPHANUMERIC[v % 45];
        }
        if (count & 1) {
          const v = take(6);
          if (v >= 45) return null;
          out += SQ.ALPHANUMERIC[v];
        }
      } else if (mode === 4) { // bytes: codes made by something else, reported as foreign
        const count = take(version < 10 ? 8 : 16);
        if (p + count * 8 > end) return null;
        for (let i = 0; i < count; i++) out += String.fromCharCode(take(8));
      } else {
        return null;
      }
    }
    return out;
  }

  // Tries to read a judged grid. Returns { text, level } or null.
  function readModules(darkness, layout) {
    const { version, size, path } = layout;
    // Both copies of the format information, compared with all 32 valid ones.
    let level = 'L', mask = 0, best = -Infinity;
    for (const l of 'LMQH') for (let m = 0; m < 8; m++) {
      const bits = qr.formatBits(l, m);
      let score = 0;
      for (let i = 0; i < 15; i++) {
        const sign = bits >> i & 1 ? 1 : -1;
        for (const copy of layout.format) score += Math.max(-1, Math.min(1, darkness[copy[i]])) * sign;
      }
      if (score > best) { best = score; level = l; mask = m; }
    }
    if (best < 12) return null;

    const plan = qr.blockPlan(version, level), flip = qr.maskBits(layout, mask);
    const bytes = new Uint8Array(plan.total), trust = new Float32Array(plan.total);
    for (let i = 0; i < plan.total; i++) {
      let byte = 0, least = 9;
      for (let b = i * 8; b < i * 8 + 8; b++) {
        const d = darkness[path[b]];
        byte = byte << 1 | (d > 0 ? 1 : 0) ^ flip[b];
        least = Math.min(least, Math.abs(d));
      }
      bytes[i] = byte;
      trust[i] = least;
    }

    const data = new Uint8Array(plan.allData);
    for (let b = 0, start = 0; b < plan.count; b++) {
      const length = plan.dataBytes + (b < plan.short ? 0 : 1), where = [];
      for (let i = 0; i < length; i++) {
        where.push(i < plan.dataBytes ? i * plan.count + b : plan.dataBytes * plan.count + b - plan.short);
      }
      for (let i = 0; i < plan.check; i++) where.push(plan.allData + i * plan.count + b);
      let block = Uint8Array.from(where, i => bytes[i]);
      if (!correct(block, plan.check, [])) {
        // Declare the least certain bytes unknown. That is cheaper to repair than an
        // error, so up to twice as much damage can be undone if we guess right.
        const doubtful = where.map((_, i) => i).sort((x, y) => trust[where[x]] - trust[where[y]]);
        let done = false;
        for (let e = 4; !done && e <= plan.check - 6; e += 4) {
          block = Uint8Array.from(where, i => bytes[i]);
          done = correct(block, plan.check, doubtful.slice(0, e));
        }
        if (!done) return null;
      }
      data.set(block.subarray(0, length), start);
      start += length;
    }
    const text = readText(data, version);
    return text === null ? null : { text, level };
  }

  // ---- All together ----

  // Tries to read the code that three marks may belong to. Gives up early if its timing
  // is below `least`.
  function readTriple(levels, triple, accept, least) {
    // Sample where a module is 4 to 8 pixels wide: enough detail, and less noise.
    const unit = Math.hypot(triple.right.x - triple.corner.x, triple.right.y - triple.corner.y) / triple.across;
    let l = 0;
    while (l + 1 < levels.length && unit / (2 << l) >= 4) l++;
    const img = levels[l], scale = 1 << l, frames = fitFinders(img, triple, scale);
    if (!frames) return null;
    const result = { corners: null, text: null, unit, timing: timing(img, frames, triple.across) };
    if (result.timing < least) return null;
    for (const version of guessVersions(img, frames)) {
      const grid = fitGrid(img, frames, version);
      if (!grid) continue;
      const { layout } = grid, size = layout.size, samples = sampleGrid(img, grid);
      result.corners = [[0, 0], [size, 0], [size, size], [0, size]].map(([x, y]) => project(grid.h, x, y).map(v => v * scale));
      for (const reach of [7, 4, 14]) {
        const plain = judge(samples, size, reach);
        for (const method of ['plain', 'unblurred']) {
          if (method === 'unblurred' && result.timing > 0.95) break; // it is sharp already
          const darkness = method === 'plain' ? plain : unblur(plain, size, 3);
          const read = darkness && readModules(darkness, layout);
          if (read && accept(read.text)) return Object.assign(result, read, { version });
        }
      }
    }
    return result.corners ? result : null;
  }

  // True if a point lies within the four corners of a code.
  function inside(point, corners) {
    const sides = corners.map(([x, y], i) => {
      const [u, v] = corners[(i + 1) % 4];
      return (u - x) * (point.y - y) > (v - y) * (point.x - x);
    });
    return sides.every(s => s === sides[0]);
  }

  /*
   * Finds and reads every code in an image.
   *
   *   accept(text)   can turn down a text (say, on a wrong checksum), which makes the
   *                  decoder try harder on that code
   *   enough(texts)  is asked after each look at the image. The first look finds nearly
   *                  everything, and further ones take time, so say when to stop.
   *
   * Returns [{ text, version, level, corners }]. corners are the code's four corners in
   * the image. If nothing could be read but there clearly is a code, the list holds one
   * entry with a text of null.
   */
  function qrDecode(img, { accept = () => true, enough = () => true } = {}) {
    const levels = [img];
    while (Math.min(levels[levels.length - 1].width, levels[levels.length - 1].height) > 400) levels.push(halve(levels[levels.length - 1]));
    let start = levels.findIndex(l => l.width * l.height < 2.6e6);
    if (start < 0) start = levels.length - 1;

    const read = [], failed = []; // failed: the marks of codes that were tried in vain
    let unread = null;
    for (const [l, averages] of [[start, false], [start, true], [start - 1, false], [start + 1, false]]) {
      // Codes that are on a screen together have the same size. If the ones already read
      // were large enough to be found with ease, another size would not show any more.
      if (!levels[l] || l !== start && read.some(r => r.unit >= 2.3 * (1 << start))) continue;
      const { width, height } = levels[l], scale = 1 << l;
      let finders = findFinders(threshold(levels[l], averages), width, height);
      for (const f of finders) { f.x *= scale; f.y *= scale; f.size *= scale; }
      finders = finders.filter(f => !read.some(r => inside(f, r.corners)));
      const triples = findTriples(finders), used = new Set();
      let failures = 0;
      // Start with the marks that clearly belong together. Blur can make that hard to
      // tell, but it is much the same everywhere, so the codes already read show what
      // timing to expect of the others.
      for (const clear of [0.4, 0]) {
        const expected = read.length ? Math.min(...read.map(r => r.timing)) / 2 : 0;
        if (!clear && expected > 0.4) break;
        for (const triple of triples) {
          const marks = [triple.corner, triple.right, triple.below];
          if (marks.some(f => used.has(f))) continue;
          // Finding the same marks again in another way would lead to the same result.
          if (failed.some(others => marks.every((f, i) => Math.hypot(f.x - others[i].x, f.y - others[i].y) < f.size))) continue;
          const result = readTriple(levels, triple, accept, Math.max(clear, expected));
          if (result && result.text !== null) {
            read.push(result);
            marks.forEach(f => used.add(f));
          } else if (result || !clear) {
            unread = unread || result;
            failed.push(marks);
            if (++failures > 50) break;
          }
        }
        if (read.length && enough(read.map(r => r.text))) return read;
      }
    }
    return read.length ? read : unread ? [unread] : [];
  }

  // The same for a picture that may be a mirror image, as some webcam programs save it.
  function qrDecodeMirrored(img, options) {
    const { data, width, height } = img, flipped = new Uint8Array(data.length);
    for (let y = 0; y < height; y++) for (let x = 0, a = y * width, b = a + width - 1; x < width; x++) flipped[a + x] = data[b - x];
    return qrDecode({ data: flipped, width, height }, options).map(code => ({ ...code, corners: code.corners.map(([x, y]) => [width - x, y]) }));
  }

  SQ.qrDecode = qrDecode;
  SQ.qrDecodeMirrored = qrDecodeMirrored;
  SQ.qrParts = { threshold, findFinders, findTriples, correct, halve, inside };
})(typeof self !== 'undefined' ? self : globalThis);
