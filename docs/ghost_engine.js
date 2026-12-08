(() => {
  "use strict";

  const IMG_H = 96;
  const IMG_W = 144;

  class GhostEngine {
    constructor() {
      this.weights = {};
      this.manifest = null;
      this.data = null;
      this.ready = false;
    }

    async init() {
      const [manifestRes, weightsRes, dataRes] = await Promise.all([
        fetch("./assets/weights_manifest.json"),
        fetch("./assets/weights.bin"),
        fetch("./assets/static_data.json"),
      ]);
      if (!manifestRes.ok || !weightsRes.ok || !dataRes.ok) {
        throw new Error("Failed to load GHOST static model assets.");
      }

      this.manifest = await manifestRes.json();
      const buffer = await weightsRes.arrayBuffer();
      this.data = await dataRes.json();

      for (const [name, meta] of Object.entries(this.manifest)) {
        const count = meta.length / 4;
        this.weights[name] = new Float32Array(buffer, meta.offset, count);
      }
      this.ready = true;
      return this.data;
    }

    // -------------------------------------------------------------------------
    // 1. Six-Stage Otsu Signature Preprocessing
    // -------------------------------------------------------------------------
    normalizeFromCanvas(canvas) {
      const w = canvas.width;
      const h = canvas.height;
      const ctx = canvas.getContext("2d");
      const imgData = ctx.getImageData(0, 0, w, h).data;
      return this._normalizeRGBA(imgData, w, h);
    }

    normalizeFromDataUrl(dataUrl) {
      return new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => {
          const c = document.createElement("canvas");
          c.width = img.naturalWidth || img.width || 144;
          c.height = img.naturalHeight || img.height || 96;
          const ctx = c.getContext("2d");
          ctx.fillStyle = "#ffffff";
          ctx.fillRect(0, 0, c.width, c.height);
          ctx.drawImage(img, 0, 0);
          const data = ctx.getImageData(0, 0, c.width, c.height).data;
          resolve(this._normalizeRGBA(data, c.width, c.height));
        };
        img.onerror = () => reject(new Error("Could not decode signature image."));
        img.src = dataUrl;
      });
    }

    _normalizeRGBA(rgba, w, h) {
      const n = w * h;
      const gray = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const idx = i * 4;
        const a = rgba[idx + 3] / 255.0;
        const r = rgba[idx] * a + 255.0 * (1.0 - a);
        const g = rgba[idx + 1] * a + 255.0 * (1.0 - a);
        const b = rgba[idx + 2] * a + 255.0 * (1.0 - a);
        gray[i] = Math.min(1.0, Math.max(0.0, (0.299 * r + 0.587 * g + 0.114 * b) / 255.0));
      }

      // Detect ink polarity via border median
      const border = [];
      for (let x = 0; x < w; x++) {
        border.push(gray[x], gray[(h - 1) * w + x]);
      }
      for (let y = 0; y < h; y++) {
        border.push(gray[y * w], gray[y * w + (w - 1)]);
      }
      border.sort((a, b) => a - b);
      const bgMed = border[Math.floor(border.length / 2)] || 1.0;

      const inkRaw = new Float32Array(n);
      let minV = 1.0;
      let maxV = 0.0;
      for (let i = 0; i < n; i++) {
        const v = bgMed < 0.5 ? gray[i] : 1.0 - gray[i];
        inkRaw[i] = v;
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }

      if (maxV - minV < 0.05) {
        return new Float32Array(IMG_H * IMG_W);
      }

      const thresh = this._otsuThreshold(inkRaw);
      const floor = Math.max(0.08, thresh * 0.65);

      const mask = new Uint8Array(n);
      let anyMask = false;
      for (let i = 0; i < n; i++) {
        if (inkRaw[i] > floor) {
          mask[i] = 1;
          anyMask = true;
        }
      }
      if (!anyMask) return new Float32Array(IMG_H * IMG_W);

      // 2x2 morphological binary opening
      const eroded = new Uint8Array(n);
      for (let y = 0; y < h - 1; y++) {
        for (let x = 0; x < w - 1; x++) {
          const idx = y * w + x;
          if (mask[idx] && mask[idx + 1] && mask[idx + w] && mask[idx + w + 1]) {
            eroded[idx] = 1;
          }
        }
      }
      const opened = new Uint8Array(n);
      let anyOpened = false;
      for (let y = 0; y < h - 1; y++) {
        for (let x = 0; x < w - 1; x++) {
          const idx = y * w + x;
          if (eroded[idx]) {
            opened[idx] = 1;
            opened[idx + 1] = 1;
            opened[idx + w] = 1;
            opened[idx + w + 1] = 1;
            anyOpened = true;
          }
        }
      }
      const finalMask = anyOpened ? opened : mask;

      const ink = new Float32Array(n);
      const denom = Math.max(1.0 - floor, 1e-5);
      let y0 = h, y1 = -1, x0 = w, x1 = -1;
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const i = y * w + x;
          if (finalMask[i]) {
            const val = Math.min(1.0, Math.max(0.0, (inkRaw[i] - floor) / denom));
            ink[i] = val;
            if (val > 0.08) {
              if (y < y0) y0 = y;
              if (y > y1) y1 = y;
              if (x < x0) x0 = x;
              if (x > x1) x1 = x;
            }
          }
        }
      }
      if (y1 < y0 || x1 < x0) return new Float32Array(IMG_H * IMG_W);

      const ch = y1 - y0 + 1;
      const cw = x1 - x0 + 1;
      const padding = 8;
      const availH = IMG_H - 2 * padding;
      const availW = IMG_W - 2 * padding;
      const scale = Math.min(availH / ch, availW / cw);
      const newH = Math.max(1, Math.round(ch * scale));
      const newW = Math.max(1, Math.round(cw * scale));

      // Bilinear resize of cropped region
      const resized = new Float32Array(newH * newW);
      let peak = 0.0;
      for (let ny = 0; ny < newH; ny++) {
        const sy = ((ny + 0.5) * ch) / newH - 0.5;
        const iy0 = Math.max(0, Math.min(ch - 1, Math.floor(sy)));
        const iy1 = Math.max(0, Math.min(ch - 1, iy0 + 1));
        const fy = Math.max(0, Math.min(1, sy - iy0));
        for (let nx = 0; nx < newW; nx++) {
          const sx = ((nx + 0.5) * cw) / newW - 0.5;
          const ix0 = Math.max(0, Math.min(cw - 1, Math.floor(sx)));
          const ix1 = Math.max(0, Math.min(cw - 1, ix0 + 1));
          const fx = Math.max(0, Math.min(1, sx - ix0));

          const v00 = ink[(y0 + iy0) * w + (x0 + ix0)];
          const v01 = ink[(y0 + iy0) * w + (x0 + ix1)];
          const v10 = ink[(y0 + iy1) * w + (x0 + ix0)];
          const v11 = ink[(y0 + iy1) * w + (x0 + ix1)];
          const val = (v00 * (1 - fx) + v01 * fx) * (1 - fy) + (v10 * (1 - fx) + v11 * fx) * fy;
          resized[ny * newW + nx] = val;
          if (val > peak) peak = val;
        }
      }

      const canvas = new Float32Array(IMG_H * IMG_W);
      const offY = Math.floor((IMG_H - newH) / 2);
      const offX = Math.floor((IMG_W - newW) / 2);
      for (let ny = 0; ny < newH; ny++) {
        for (let nx = 0; nx < newW; nx++) {
          let v = resized[ny * newW + nx];
          if (peak > 1e-4) v = Math.min(1.0, v / peak);
          canvas[(offY + ny) * IMG_W + (offX + nx)] = v;
        }
      }
      return canvas;
    }

    _otsuThreshold(arr) {
      const hist = new Float64Array(256);
      for (let i = 0; i < arr.length; i++) {
        const b = Math.min(255, Math.max(0, Math.floor(arr[i] * 255.0)));
        hist[b] += 1;
      }
      const total = arr.length;
      if (total === 0) return 0.5;

      let sumAll = 0;
      for (let b = 0; b < 256; b++) sumAll += ((b + 0.5) / 256.0) * hist[b];

      let w1 = 0;
      let sum1 = 0;
      let maxVar = 0;
      let best = 0.5;
      for (let b = 0; b < 255; b++) {
        w1 += hist[b];
        if (w1 === 0) continue;
        const w2 = total - w1;
        if (w2 === 0) break;
        const center = (b + 0.5) / 256.0;
        sum1 += center * hist[b];
        const m1 = sum1 / w1;
        const m2 = (sumAll - sum1) / w2;
        const bv = w1 * w2 * (m1 - m2) * (m1 - m2);
        if (bv > maxVar) {
          maxVar = bv;
          best = center;
        }
      }
      return best;
    }

    maxSignal(ink) {
      let m = 0;
      for (let i = 0; i < ink.length; i++) if (ink[i] > m) m = ink[i];
      return m;
    }

    // -------------------------------------------------------------------------
    // 2. ResNet-SE Siamese Encoder Forward Pass (Folded Conv+BN)
    // -------------------------------------------------------------------------
    _conv2d(x, h, w, cin, wName, bName, cout, kh, kw, stride, padTop, padLeft, relu = false) {
      const W = this.weights[wName];
      const B = this.weights[bName];
      const hOut = Math.ceil(h / stride);
      const wOut = Math.ceil(w / stride);
      const out = new Float32Array(hOut * wOut * cout);

      for (let oy = 0; oy < hOut; oy++) {
        const iyBase = oy * stride - padTop;
        for (let ox = 0; ox < wOut; ox++) {
          const ixBase = ox * stride - padLeft;
          const outBase = (oy * wOut + ox) * cout;
          for (let oc = 0; oc < cout; oc++) {
            let acc = B[oc];
            const wOcBase = oc * kh * kw * cin;
            for (let ky = 0; ky < kh; ky++) {
              const iy = iyBase + ky;
              if (iy < 0 || iy >= h) continue;
              const wKyBase = wOcBase + ky * kw * cin;
              for (let kx = 0; kx < kw; kx++) {
                const ix = ixBase + kx;
                if (ix < 0 || ix >= w) continue;
                const xBase = (iy * w + ix) * cin;
                const wKxBase = wKyBase + kx * cin;
                for (let ic = 0; ic < cin; ic++) {
                  acc += x[xBase + ic] * W[wKxBase + ic];
                }
              }
            }
            out[outBase + oc] = relu ? (acc > 0 ? acc : 0) : acc;
          }
        }
      }
      return { data: out, h: hOut, w: wOut, c: cout };
    }

    _maxPool2x2(x, h, w, c) {
      const hOut = Math.floor(h / 2);
      const wOut = Math.floor(w / 2);
      const out = new Float32Array(hOut * wOut * c);
      for (let oy = 0; oy < hOut; oy++) {
        const iy0 = oy * 2;
        const iy1 = iy0 + 1;
        for (let ox = 0; ox < wOut; ox++) {
          const ix0 = ox * 2;
          const ix1 = ix0 + 1;
          const b00 = (iy0 * w + ix0) * c;
          const b01 = (iy0 * w + ix1) * c;
          const b10 = (iy1 * w + ix0) * c;
          const b11 = (iy1 * w + ix1) * c;
          const outB = (oy * wOut + ox) * c;
          for (let k = 0; k < c; k++) {
            let m = x[b00 + k];
            if (x[b01 + k] > m) m = x[b01 + k];
            if (x[b10 + k] > m) m = x[b10 + k];
            if (x[b11 + k] > m) m = x[b11 + k];
            out[outB + k] = m;
          }
        }
      }
      return { data: out, h: hOut, w: wOut, c };
    }

    _dense(x, wName, bName, outDim, inDim, relu = false) {
      const W = this.weights[wName];
      const B = this.weights[bName];
      const out = new Float32Array(outDim);
      for (let o = 0; o < outDim; o++) {
        let acc = B[o];
        const wBase = o * inDim;
        for (let i = 0; i < inDim; i++) {
          acc += W[wBase + i] * x[i];
        }
        out[o] = relu ? (acc > 0 ? acc : 0) : acc;
      }
      return out;
    }

    _seBlock(xObj, prefix, cin, cout) {
      const { data: x, h, w } = xObj;
      const shortcut =
        cin !== cout
          ? this._conv2d(x, h, w, cin, `${prefix}_proj_w`, `${prefix}_proj_b`, cout, 1, 1, 1, 0, 0, false).data
          : x;

      const c1 = this._conv2d(x, h, w, cin, `${prefix}_c1_w`, `${prefix}_c1_b`, cout, 3, 3, 1, 1, 1, true);
      const c2 = this._conv2d(c1.data, h, w, cout, `${prefix}_c2_w`, `${prefix}_c2_b`, cout, 3, 3, 1, 1, 1, false);

      // Squeeze-and-Excitation
      const hw = h * w;
      const gap = new Float32Array(cout);
      for (let i = 0; i < hw; i++) {
        const base = i * cout;
        for (let c = 0; c < cout; c++) gap[c] += c2.data[base + c];
      }
      for (let c = 0; c < cout; c++) gap[c] /= hw;

      const seDim = Math.max(4, Math.floor(cout / 8));
      const se1 = this._dense(gap, `${prefix}_se1_w`, `${prefix}_se1_b`, seDim, cout, true);
      const se2 = this._dense(se1, `${prefix}_se2_w`, `${prefix}_se2_b`, cout, seDim, false);
      for (let c = 0; c < cout; c++) se2[c] = 1.0 / (1.0 + Math.exp(-se2[c]));

      const out = new Float32Array(hw * cout);
      for (let i = 0; i < hw; i++) {
        const base = i * cout;
        for (let c = 0; c < cout; c++) {
          const val = shortcut[base + c] + c2.data[base + c] * se2[c];
          out[base + c] = val > 0 ? val : 0;
        }
      }
      return { data: out, h, w, c: cout };
    }

    forwardEncoder(inkNorm) {
      const stem = this._conv2d(inkNorm, IMG_H, IMG_W, 1, "stem_w", "stem_b", 20, 5, 5, 2, 1, 1, true);
      const se1 = this._seBlock(stem, "b1", 20, 28);
      const p1 = this._maxPool2x2(se1.data, se1.h, se1.w, se1.c);
      const se2 = this._seBlock(p1, "b2", 28, 48);
      const p2 = this._maxPool2x2(se2.data, se2.h, se2.w, se2.c);
      const lastConv = this._seBlock(p2, "b3", 48, 72);

      const hw = lastConv.h * lastConv.w;
      const C = lastConv.c;
      const gap = new Float32Array(C);
      const gmp = new Float32Array(C);
      gmp.fill(-1e9);

      for (let i = 0; i < hw; i++) {
        const base = i * C;
        for (let c = 0; c < C; c++) {
          const v = lastConv.data[base + c];
          gap[c] += v;
          if (v > gmp[c]) gmp[c] = v;
        }
      }
      const feat = new Float32Array(C * 2);
      for (let c = 0; c < C; c++) {
        feat[c] = gap[c] / hw;
        feat[C + c] = gmp[c];
      }

      const fc1 = this._dense(feat, "fc_proj_w", "fc_proj_b", 160, 144, true);
      const z = this._dense(fc1, "raw_emb_w", "raw_emb_b", 128, 160, false);

      let sq = 0.0;
      for (let i = 0; i < 128; i++) sq += z[i] * z[i];
      const norm = Math.sqrt(Math.max(sq, 1e-7));
      const emb = new Float32Array(128);
      for (let i = 0; i < 128; i++) emb[i] = z[i] / norm;

      return {
        emb,
        norm,
        fc1,
        lastConv,
        activations: {
          stem_relu: stem,
          res_se_1_out: se1,
          res_se_2_out: se2,
          last_conv: lastConv,
        },
      };
    }

    // -------------------------------------------------------------------------
    // 3. Analytic Siamese Grad-CAM + Colormap Overlays
    // -------------------------------------------------------------------------
    computeSiameseGradCAM(outRef, outProbe, mode = "divergence") {
      const e1 = outRef.emb;
      const e2 = outProbe.emb;
      const gE1 = new Float32Array(128);
      const gE2 = new Float32Array(128);

      if (mode === "similarity") {
        for (let i = 0; i < 128; i++) {
          gE1[i] = e2[i];
          gE2[i] = e1[i];
        }
      } else {
        let sq = 0;
        for (let i = 0; i < 128; i++) {
          const d = e1[i] - e2[i];
          sq += d * d;
        }
        const dist = Math.sqrt(Math.max(sq, 1e-7));
        for (let i = 0; i < 128; i++) {
          const g = (e1[i] - e2[i]) / dist;
          gE1[i] = g;
          gE2[i] = -g;
        }
      }

      return [this._camOne(outRef, gE1), this._camOne(outProbe, gE2)];
    }

    _camOne(outD, gE) {
      const e = outD.emb;
      let dot = 0;
      for (let i = 0; i < 128; i++) dot += e[i] * gE[i];
      const gZ = new Float32Array(128);
      for (let i = 0; i < 128; i++) gZ[i] = (gE[i] - dot * e[i]) / outD.norm;

      const Wemb = this.weights.raw_emb_w;
      const gFc1 = new Float32Array(160);
      for (let o = 0; o < 128; o++) {
        const go = gZ[o];
        const row = o * 160;
        for (let i = 0; i < 160; i++) gFc1[i] += Wemb[row + i] * go;
      }

      const gPre = new Float32Array(160);
      for (let i = 0; i < 160; i++) gPre[i] = outD.fc1[i] > 0 ? gFc1[i] : 0;

      const Wfc = this.weights.fc_proj_w;
      const gFeat = new Float32Array(144);
      for (let o = 0; o < 160; o++) {
        const go = gPre[o];
        const row = o * 144;
        for (let i = 0; i < 144; i++) gFeat[i] += Wfc[row + i] * go;
      }

      const { data: convData, h, w, c } = outD.lastConv;
      const nPix = h * w;
      const camW = new Float32Array(c);
      for (let k = 0; k < c; k++) camW[k] = (gFeat[k] + gFeat[c + k]) / nPix;

      const camLow = new Float32Array(nPix);
      let peak = 0;
      for (let i = 0; i < nPix; i++) {
        let sum = 0;
        const base = i * c;
        for (let k = 0; k < c; k++) sum += convData[base + k] * camW[k];
        const val = sum > 0 ? sum : 0;
        camLow[i] = val;
        if (val > peak) peak = val;
      }

      if (peak > 1e-7) {
        for (let i = 0; i < nPix; i++) camLow[i] /= peak;
      }

      // Quantize to 0..255 like PIL before bilinear upsample to (96, 144)
      const qLow = new Float32Array(nPix);
      for (let i = 0; i < nPix; i++) {
        qLow[i] = Math.round(Math.min(1, Math.max(0, camLow[i])) * 255) / 255.0;
      }

      const up = new Float32Array(IMG_H * IMG_W);
      for (let ny = 0; ny < IMG_H; ny++) {
        const sy = ((ny + 0.5) * h) / IMG_H - 0.5;
        const iy0 = Math.max(0, Math.min(h - 1, Math.floor(sy)));
        const iy1 = Math.max(0, Math.min(h - 1, iy0 + 1));
        const fy = Math.max(0, Math.min(1, sy - iy0));
        for (let nx = 0; nx < IMG_W; nx++) {
          const sx = ((nx + 0.5) * w) / IMG_W - 0.5;
          const ix0 = Math.max(0, Math.min(w - 1, Math.floor(sx)));
          const ix1 = Math.max(0, Math.min(w - 1, ix0 + 1));
          const fx = Math.max(0, Math.min(1, sx - ix0));

          const v00 = qLow[iy0 * w + ix0];
          const v01 = qLow[iy0 * w + ix1];
          const v10 = qLow[iy1 * w + ix0];
          const v11 = qLow[iy1 * w + ix1];
          up[ny * IMG_W + nx] =
            (v00 * (1 - fx) + v01 * fx) * (1 - fy) + (v10 * (1 - fx) + v11 * fx) * fy;
        }
      }
      return up;
    }

    renderGradcamDataUrl(inkNorm, camNorm, mode = "divergence") {
      const lut = this.data.luts[mode === "divergence" ? "inferno" : "viridis"];
      const c = document.createElement("canvas");
      c.width = IMG_W;
      c.height = IMG_H;
      const ctx = c.getContext("2d");
      const imgData = ctx.createImageData(IMG_W, IMG_H);
      const px = imgData.data;

      for (let i = 0; i < IMG_H * IMG_W; i++) {
        const cam = Math.min(1, Math.max(0, camNorm[i]));
        const ink = Math.min(1, Math.max(0, inkNorm[i]));
        const lutIdx = Math.min(255, Math.max(0, Math.round(cam * 255)));
        const [hr, hg, hb] = lut[lutIdx];
        const alpha = 0.18 + 0.72 * cam;

        const br = 16.0 * (1 - alpha) + hr * alpha;
        const bg = 16.0 * (1 - alpha) + hg * alpha;
        const bb = 16.0 * (1 - alpha) + hb * alpha;

        const wInk = 0.65 * ink;
        const idx = i * 4;
        px[idx] = Math.min(255, Math.round(br * (1 - wInk) + 245.0 * wInk));
        px[idx + 1] = Math.min(255, Math.round(bg * (1 - wInk) + 250.0 * wInk));
        px[idx + 2] = Math.min(255, Math.round(bb * (1 - wInk) + 255.0 * wInk));
        px[idx + 3] = 255;
      }
      ctx.putImageData(imgData, 0, 0);
      return c.toDataURL("image/png");
    }

    renderInkOverlayDataUrl(refNorm, probeNorm) {
      const c = document.createElement("canvas");
      c.width = IMG_W;
      c.height = IMG_H;
      const ctx = c.getContext("2d");
      const imgData = ctx.createImageData(IMG_W, IMG_H);
      const px = imgData.data;

      for (let i = 0; i < IMG_H * IMG_W; i++) {
        const r = Math.min(1, Math.max(0, refNorm[i]));
        const p = Math.min(1, Math.max(0, probeNorm[i]));
        const ov = Math.min(r, p);
        const onlyR = Math.max(0, r - ov);
        const onlyP = Math.max(0, p - ov);

        const idx = i * 4;
        px[idx] = Math.min(255, Math.round(18 + ov * 100 + onlyR * 230 + onlyP * 225));
        px[idx + 1] = Math.min(255, Math.round(18 + ov * 225 + onlyR * 150 + onlyP * 60));
        px[idx + 2] = Math.min(255, Math.round(18 + ov * 235 + onlyR * 30 + onlyP * 80));
        px[idx + 3] = 255;
      }
      ctx.putImageData(imgData, 0, 0);
      return c.toDataURL("image/png");
    }

    normInkToDataUrl(inkNorm) {
      const c = document.createElement("canvas");
      c.width = IMG_W;
      c.height = IMG_H;
      const ctx = c.getContext("2d");
      const imgData = ctx.createImageData(IMG_W, IMG_H);
      const px = imgData.data;
      for (let i = 0; i < IMG_H * IMG_W; i++) {
        const g = Math.min(255, Math.max(0, Math.round((1 - Math.min(1, Math.max(0, inkNorm[i]))) * 255)));
        const idx = i * 4;
        px[idx] = g;
        px[idx + 1] = g;
        px[idx + 2] = g;
        px[idx + 3] = 255;
      }
      ctx.putImageData(imgData, 0, 0);
      return c.toDataURL("image/png");
    }

    renderTopFeatureMaps(actObj, maxChannels = 12) {
      const { data, h, w, c } = actObj;
      const nPix = h * w;
      const energies = new Array(c);
      for (let ch = 0; ch < c; ch++) energies[ch] = { ch, e: 0 };
      for (let i = 0; i < nPix; i++) {
        const base = i * c;
        for (let ch = 0; ch < c; ch++) {
          const v = data[base + ch];
          energies[ch].e += v * v;
        }
      }
      energies.sort((a, b) => b.e - a.e);
      const top = energies.slice(0, maxChannels);
      const lut = this.data.luts.magma;

      return top.map((item, rankIdx) => {
        const ch = item.ch;
        let lo = Infinity;
        let hi = -Infinity;
        for (let i = 0; i < nPix; i++) {
          const v = data[i * c + ch];
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
        const span = hi - lo;

        const cnv = document.createElement("canvas");
        cnv.width = w;
        cnv.height = h;
        const ctx = cnv.getContext("2d");
        const imgData = ctx.createImageData(w, h);
        const px = imgData.data;
        for (let i = 0; i < nPix; i++) {
          const norm = span > 1e-7 ? (data[i * c + ch] - lo) / span : 0;
          const [r, g, b] = lut[Math.min(255, Math.max(0, Math.round(norm * 255)))];
          const idx = i * 4;
          px[idx] = r;
          px[idx + 1] = g;
          px[idx + 2] = b;
          px[idx + 3] = 255;
        }
        ctx.putImageData(imgData, 0, 0);

        const outCnv = document.createElement("canvas");
        outCnv.width = IMG_W;
        outCnv.height = IMG_H;
        const outCtx = outCnv.getContext("2d");
        outCtx.imageSmoothingEnabled = true;
        outCtx.drawImage(cnv, 0, 0, IMG_W, IMG_H);

        return { rank: rankIdx + 1, image_url: outCnv.toDataURL("image/png") };
      });
    }

    // -------------------------------------------------------------------------
    // 4. Classical Graphometric Telemetry
    // -------------------------------------------------------------------------
    extractGraphometrics(inkNorm) {
      const n = IMG_H * IMG_W;
      const mask = new Uint8Array(n);
      let count = 0;
      let yMin = IMG_H, yMax = -1, xMin = IMG_W, xMax = -1;

      for (let y = 0; y < IMG_H; y++) {
        for (let x = 0; x < IMG_W; x++) {
          const i = y * IMG_W + x;
          if (inkNorm[i] > 0.15) {
            mask[i] = 1;
            count++;
            if (y < yMin) yMin = y;
            if (y > yMax) yMax = y;
            if (x < xMin) xMin = x;
            if (x > xMax) xMax = x;
          }
        }
      }

      if (count < 4) {
        return {
          inkDensity: 0,
          aspectRatio: 1,
          slantDeg: 0,
          components: 0,
          huLog: new Float64Array(7),
        };
      }

      const density = count / n;
      const aspectRatio = Math.max(1, xMax - xMin + 1) / Math.max(1, yMax - yMin + 1);

      // Sobel gradients
      const gx = new Float32Array(n);
      const gy = new Float32Array(n);
      const mag = new Float32Array(n);
      for (let y = 1; y < IMG_H - 1; y++) {
        for (let x = 1; x < IMG_W - 1; x++) {
          const i = y * IMG_W + x;
          const sx =
            -inkNorm[(y - 1) * IMG_W + (x - 1)] +
            inkNorm[(y - 1) * IMG_W + (x + 1)] -
            2 * inkNorm[y * IMG_W + (x - 1)] +
            2 * inkNorm[y * IMG_W + (x + 1)] -
            inkNorm[(y + 1) * IMG_W + (x - 1)] +
            inkNorm[(y + 1) * IMG_W + (x + 1)];
          const sy =
            -inkNorm[(y - 1) * IMG_W + (x - 1)] -
            2 * inkNorm[(y - 1) * IMG_W + x] -
            inkNorm[(y - 1) * IMG_W + (x + 1)] +
            inkNorm[(y + 1) * IMG_W + (x - 1)] +
            2 * inkNorm[(y + 1) * IMG_W + x] +
            inkNorm[(y + 1) * IMG_W + (x + 1)];
          gx[i] = sx;
          gy[i] = sy;
          mag[i] = Math.hypot(sx, sy);
        }
      }
      const sortedMag = Float32Array.from(mag).sort();
      const p85 = sortedMag[Math.floor(sortedMag.length * 0.85)];
      let sumTx = 0, sumTy = 0, strongCount = 0;
      for (let i = 0; i < n; i++) {
        if (mag[i] > p85) {
          let tx = -gy[i];
          let ty = gx[i];
          if (ty < 0) {
            tx = -tx;
            ty = -ty;
          }
          sumTx += tx;
          sumTy += ty;
          strongCount++;
        }
      }
      const slantDeg = strongCount
        ? (Math.atan2(sumTx / strongCount, sumTy / strongCount + 1e-8) * 180) / Math.PI
        : 0;

      // Connected components (4-connectivity BFS)
      const visited = new Uint8Array(n);
      let components = 0;
      const queue = new Int32Array(n);
      for (let i = 0; i < n; i++) {
        if (!mask[i] || visited[i]) continue;
        components++;
        let head = 0, tail = 0;
        queue[tail++] = i;
        visited[i] = 1;
        while (head < tail) {
          const cur = queue[head++];
          const cy = Math.floor(cur / IMG_W);
          const cx = cur % IMG_W;
          if (cy > 0 && mask[cur - IMG_W] && !visited[cur - IMG_W]) {
            visited[cur - IMG_W] = 1;
            queue[tail++] = cur - IMG_W;
          }
          if (cy + 1 < IMG_H && mask[cur + IMG_W] && !visited[cur + IMG_W]) {
            visited[cur + IMG_W] = 1;
            queue[tail++] = cur + IMG_W;
          }
          if (cx > 0 && mask[cur - 1] && !visited[cur - 1]) {
            visited[cur - 1] = 1;
            queue[tail++] = cur - 1;
          }
          if (cx + 1 < IMG_W && mask[cur + 1] && !visited[cur + 1]) {
            visited[cur + 1] = 1;
            queue[tail++] = cur + 1;
          }
        }
      }

      return {
        inkDensity: density,
        aspectRatio,
        slantDeg,
        components,
        huLog: this._computeHuMoments(inkNorm),
      };
    }

    _computeHuMoments(img) {
      let total = 0, sx = 0, sy = 0;
      for (let y = 0; y < IMG_H; y++) {
        for (let x = 0; x < IMG_W; x++) {
          const v = img[y * IMG_W + x];
          total += v;
          sx += x * v;
          sy += y * v;
        }
      }
      if (total <= 1e-6) return new Float64Array(7);
      const xc = sx / total;
      const yc = sy / total;

      let m20 = 0, m02 = 0, m11 = 0, m30 = 0, m12 = 0, m21 = 0, m03 = 0;
      for (let y = 0; y < IMG_H; y++) {
        const dy = y - yc;
        const dy2 = dy * dy;
        for (let x = 0; x < IMG_W; x++) {
          const v = img[y * IMG_W + x];
          if (v === 0) continue;
          const dx = x - xc;
          const dx2 = dx * dx;
          m20 += dx2 * v;
          m02 += dy2 * v;
          m11 += dx * dy * v;
          m30 += dx2 * dx * v;
          m12 += dx * dy2 * v;
          m21 += dx2 * dy * v;
          m03 += dy2 * dy * v;
        }
      }
      const d2 = Math.pow(total, 2.0);
      const d25 = Math.pow(total, 2.5);
      const n20 = m20 / d2, n02 = m02 / d2, n11 = m11 / d2;
      const n30 = m30 / d25, n12 = m12 / d25, n21 = m21 / d25, n03 = m03 / d25;

      const h1 = n20 + n02;
      const h2 = (n20 - n02) ** 2 + 4 * n11 ** 2;
      const h3 = (n30 - 3 * n12) ** 2 + (3 * n21 - n03) ** 2;
      const h4 = (n30 + n12) ** 2 + (n21 + n03) ** 2;
      const h5 =
        (n30 - 3 * n12) * (n30 + n12) * ((n30 + n12) ** 2 - 3 * (n21 + n03) ** 2) +
        (3 * n21 - n03) * (n21 + n03) * (3 * (n30 + n12) ** 2 - (n21 + n03) ** 2);
      const h6 = (n20 - n02) * ((n30 + n12) ** 2 - (n21 + n03) ** 2) + 4 * n11 * (n30 + n12) * (n21 + n03);
      const h7 =
        (3 * n21 - n03) * (n30 + n12) * ((n30 + n12) ** 2 - 3 * (n21 + n03) ** 2) -
        (n30 - 3 * n12) * (n21 + n03) * (3 * (n30 + n12) ** 2 - (n21 + n03) ** 2);

      const raw = [h1, h2, h3, h4, h5, h6, h7];
      const out = new Float64Array(7);
      for (let i = 0; i < 7; i++) {
        const val = raw[i];
        const sgn = val > 0 ? 1 : val < 0 ? -1 : 0;
        const logged = -sgn * Math.log10(Math.max(Math.abs(val), 1e-18));
        out[i] = Number.isFinite(logged) ? logged : 0;
      }
      return out;
    }

    // -------------------------------------------------------------------------
    // 5. Biometric Metrics, Confidence & PCA Projection
    // -------------------------------------------------------------------------
    l2Distance(e1, e2) {
      let sq = 0;
      for (let i = 0; i < 128; i++) {
        const d = e1[i] - e2[i];
        sq += d * d;
      }
      return Math.sqrt(sq);
    }

    cosineSim(e1, e2) {
      let dot = 0;
      for (let i = 0; i < 128; i++) dot += e1[i] * e2[i];
      return dot;
    }

    distanceToConfidence(distance, threshold, steepness = 4.5) {
      const scale = Math.max(0.12, threshold);
      const z = Math.min(20, Math.max(-20, (steepness * (threshold - distance)) / scale));
      return (100.0 / (1.0 + Math.exp(-z)));
    }

    evaluateAtThreshold(tau) {
      const dists = this.data.eval.distances;
      const yVal = this.data.eval.y_val;
      let tp = 0, tn = 0, fp = 0, fn = 0;
      for (let i = 0; i < dists.length; i++) {
        const pred = dists[i] <= tau ? 1 : 0;
        const truth = yVal[i];
        if (truth === 1 && pred === 1) tp++;
        else if (truth === 0 && pred === 0) tn++;
        else if (truth === 0 && pred === 1) fp++;
        else fn++;
      }
      const total = Math.max(1, tp + tn + fp + fn);
      const far = fp / Math.max(1, fp + tn);
      const frr = fn / Math.max(1, fn + tp);
      const acc = (tp + tn) / total;
      const prec = tp / Math.max(1, tp + fp);
      const rec = tp / Math.max(1, tp + fn);
      const f1 = (2 * prec * rec) / Math.max(1e-9, prec + rec);
      return { accuracy: acc, far, frr, precision: prec, recall: rec, f1, tp, tn, fp, fn };
    }

    projectPCA(emb) {
      const mean = this.data.pca.mean;
      const comps = this.data.pca.components;
      let x = 0, y = 0;
      for (let i = 0; i < 128; i++) {
        const centered = emb[i] - mean[i];
        x += centered * comps[0][i];
        y += centered * comps[1][i];
      }
      return [x, y];
    }
  }

  window.GhostEngine = GhostEngine;
})();
