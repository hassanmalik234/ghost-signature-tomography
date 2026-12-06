(() => {
  "use strict";

  const PALETTE = {
    bg: "#0b111b",
    surface: "#111a28",
    surfaceAlt: "#172234",
    border: "#243248",
    grid: "#1d2a3d",
    text: "#e2e8f0",
    muted: "#8da0ba",
    accent: "#22d3ee",
    genuine: "#10b981",
    warn: "#f59e0b",
    forged: "#f43f5e",
  };

  const CLUSTER_COLORS = [
    "#22d3ee",
    "#10b981",
    "#f59e0b",
    "#a78bfa",
    "#fb7185",
    "#38bdf8",
    "#34d399",
    "#fbbf24",
  ];

  // ---------------------------------------------------------------------------
  // SignaturePad: velocity-modulated freehand drawing + image loading
  // ---------------------------------------------------------------------------
  class SignaturePad {
    constructor(canvas) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.strokes = [];
      this.currentStroke = [];
      this.loadedImg = null;
      this.drawing = false;
      this.lastPt = null;
      this.lastTs = 0;

      this._initSurface();
      this._bindEvents();
    }

    _initSurface() {
      const { ctx, canvas } = this;
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
    }

    _bindEvents() {
      const getPos = (e) => {
        const rect = this.canvas.getBoundingClientRect();
        const scaleX = this.canvas.width / Math.max(1, rect.width);
        const scaleY = this.canvas.height / Math.max(1, rect.height);
        return {
          x: (e.clientX - rect.left) * scaleX,
          y: (e.clientY - rect.top) * scaleY,
        };
      };

      this.canvas.addEventListener("pointerdown", (e) => {
        if (e.button !== 0 && e.pointerType === "mouse") return;
        e.preventDefault();
        this.canvas.setPointerCapture(e.pointerId);
        this.loadedImg = null;
        this.drawing = true;
        const pt = getPos(e);
        this.lastPt = pt;
        this.lastTs = performance.now();
        this.currentStroke = [{ x: pt.x, y: pt.y, w: 3.2 }];
        this.redraw();
      });

      this.canvas.addEventListener("pointermove", (e) => {
        if (!this.drawing) return;
        const pt = getPos(e);
        const now = performance.now();
        const dt = Math.max(1, now - this.lastTs);
        const dist = Math.hypot(pt.x - this.lastPt.x, pt.y - this.lastPt.y);
        const vel = dist / dt;
        const width = Math.max(1.8, Math.min(4.8, 4.2 - vel * 1.1));
        this.currentStroke.push({ x: pt.x, y: pt.y, w: width });
        this.lastPt = pt;
        this.lastTs = now;
        this.redraw();
      });

      const endStroke = () => {
        if (!this.drawing) return;
        this.drawing = false;
        if (this.currentStroke.length > 0) {
          this.strokes.push(this.currentStroke);
          this.currentStroke = [];
        }
        this.redraw();
      };

      this.canvas.addEventListener("pointerup", endStroke);
      this.canvas.addEventListener("pointercancel", endStroke);
    }

    hasInk() {
      return this.strokes.length > 0 || this.loadedImg !== null;
    }

    clear() {
      this.strokes = [];
      this.currentStroke = [];
      this.loadedImg = null;
      this.drawing = false;
      this._initSurface();
    }

    undo() {
      if (this.strokes.length > 0) {
        this.strokes.pop();
        this.redraw();
      } else if (this.loadedImg !== null) {
        this.loadedImg = null;
        this._initSurface();
      }
    }

    loadImageDataUrl(url) {
      return new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => {
          this.strokes = [];
          this.currentStroke = [];
          this.loadedImg = img;
          this.redraw();
          resolve();
        };
        img.onerror = () => reject(new Error("Could not load image into canvas."));
        img.src = url;
      });
    }

    redraw() {
      const { ctx, canvas } = this;
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      if (this.loadedImg) {
        const pad = 12;
        const availW = canvas.width - pad * 2;
        const availH = canvas.height - pad * 2;
        const scale = Math.min(availW / this.loadedImg.width, availH / this.loadedImg.height);
        const drawW = this.loadedImg.width * scale;
        const drawH = this.loadedImg.height * scale;
        const dx = (canvas.width - drawW) / 2;
        const dy = (canvas.height - drawH) / 2;
        ctx.drawImage(this.loadedImg, dx, dy, drawW, drawH);
      }

      const drawStrokeList = (stroke) => {
        if (stroke.length === 0) return;
        ctx.strokeStyle = "#0f172a";
        ctx.fillStyle = "#0f172a";
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        if (stroke.length === 1) {
          ctx.beginPath();
          ctx.arc(stroke[0].x, stroke[0].y, stroke[0].w * 0.5, 0, Math.PI * 2);
          ctx.fill();
          return;
        }
        for (let i = 0; i < stroke.length - 1; i++) {
          const p0 = stroke[i];
          const p1 = stroke[i + 1];
          ctx.lineWidth = 0.5 * (p0.w + p1.w);
          ctx.beginPath();
          ctx.moveTo(p0.x, p0.y);
          ctx.lineTo(p1.x, p1.y);
          ctx.stroke();
        }
      };

      for (const s of this.strokes) drawStrokeList(s);
      if (this.currentStroke.length > 0) drawStrokeList(this.currentStroke);
    }

    toDataURL() {
      return this.canvas.toDataURL("image/png");
    }
  }

  // ---------------------------------------------------------------------------
  // Utilities & Toast
  // ---------------------------------------------------------------------------
  function showToast(message, type = "info") {
    const container = document.getElementById("toast-container");
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = message;
    container.appendChild(el);
    setTimeout(() => {
      el.remove();
    }, 3600);
  }

  async function apiJson(url, options = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || `Request failed (${res.status})`);
    }
    return data;
  }

  function readFileAsDataUrl(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(new Error("Could not read selected file."));
      reader.readAsDataURL(file);
    });
  }

  function prepHighDpiCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(300, Math.round(rect.width || 520));
    const h = Math.max(240, Math.round(rect.height || 310));
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  // ---------------------------------------------------------------------------
  // Custom High-DPI Canvas Plotters
  // ---------------------------------------------------------------------------
  function drawAxesFrame(ctx, w, h, pad, xlabel, ylabel) {
    ctx.fillStyle = PALETTE.bg;
    ctx.fillRect(0, 0, w, h);

    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    ctx.strokeStyle = PALETTE.grid;
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    for (let i = 0; i <= 4; i++) {
      const gx = pad.left + (pw * i) / 4;
      const gy = pad.top + (ph * i) / 4;
      ctx.beginPath();
      ctx.moveTo(gx, pad.top);
      ctx.lineTo(gx, pad.top + ph);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(pad.left, gy);
      ctx.lineTo(pad.left + pw, gy);
      ctx.stroke();
    }
    ctx.setLineDash([]);

    ctx.strokeStyle = PALETTE.border;
    ctx.strokeRect(pad.left, pad.top, pw, ph);

    ctx.fillStyle = PALETTE.muted;
    ctx.font = "11px Segoe UI, sans-serif";
    ctx.textAlign = "center";
    if (xlabel) ctx.fillText(xlabel, pad.left + pw / 2, h - 8);
    if (ylabel) {
      ctx.save();
      ctx.translate(14, pad.top + ph / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText(ylabel, 0, 0);
      ctx.restore();
    }
    return { pw, ph };
  }

  function drawPcaPlot(canvas, pca) {
    const { ctx, w, h } = prepHighDpiCanvas(canvas);
    const pad = { left: 48, right: 18, top: 18, bottom: 36 };
    const vr = pca?.explained_variance_ratio || [0, 0];
    const xlabel = `PC 1 (${(vr[0] * 100).toFixed(1)}% var)`;
    const ylabel = `PC 2 (${(vr[1] * 100).toFixed(1)}% var)`;
    const { pw, ph } = drawAxesFrame(ctx, w, h, pad, xlabel, ylabel);

    const allPts = [];
    for (const p of pca?.background || []) allPts.push(p);
    for (const s of pca?.signers || []) {
      for (const p of s.points || []) allPts.push(p);
    }
    if (pca?.last_pair) {
      allPts.push(pca.last_pair.ref, pca.last_pair.probe);
    }

    if (allPts.length === 0) {
      ctx.fillStyle = PALETTE.muted;
      ctx.textAlign = "center";
      ctx.fillText("No PCA embeddings available", w / 2, h / 2);
      return;
    }

    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const [x, y] of allPts) {
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    const dx = Math.max(0.1, maxX - minX) * 0.12;
    const dy = Math.max(0.1, maxY - minY) * 0.12;
    minX -= dx; maxX += dx; minY -= dy; maxY += dy;

    const toPx = ([x, y]) => [
      pad.left + ((x - minX) / (maxX - minX)) * pw,
      pad.top + ph - ((y - minY) / (maxY - minY)) * ph,
    ];

    // Background validation cloud
    ctx.fillStyle = "rgba(100, 116, 139, 0.35)";
    for (const p of pca.background || []) {
      const [px, py] = toPx(p);
      ctx.beginPath();
      ctx.arc(px, py, 2.7, 0, Math.PI * 2);
      ctx.fill();
    }

    // Enrolled signers
    (pca.signers || []).forEach((s, idx) => {
      const col = CLUSTER_COLORS[idx % CLUSTER_COLORS.length];
      ctx.fillStyle = col;
      ctx.strokeStyle = "#0b111b";
      ctx.lineWidth = 1.1;
      for (const p of s.points || []) {
        const [px, py] = toPx(p);
        ctx.beginPath();
        ctx.arc(px, py, 4.6, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
      if (s.centroid) {
        const [cx, cy] = toPx(s.centroid);
        ctx.fillStyle = col;
        ctx.font = "bold 11px Segoe UI, sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(s.display_name.split(" ")[0], cx + 6, cy - 5);
      }
    });

    // Latest verified pair overlay
    if (pca.last_pair) {
      const [rx, ry] = toPx(pca.last_pair.ref);
      const [px, py] = toPx(pca.last_pair.probe);
      ctx.strokeStyle = "#f8fafc";
      ctx.lineWidth = 1.6;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(rx, ry);
      ctx.lineTo(px, py);
      ctx.stroke();
      ctx.setLineDash([]);

      const drawDiamond = (x, y, fill, label) => {
        ctx.fillStyle = fill;
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.moveTo(x, y - 7);
        ctx.lineTo(x + 7, y);
        ctx.lineTo(x, y + 7);
        ctx.lineTo(x - 7, y);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = "#f8fafc";
        ctx.font = "bold 10.5px Segoe UI, sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(label, x + 9, y + 3);
      };
      drawDiamond(rx, ry, PALETTE.genuine, "Ref");
      drawDiamond(px, py, PALETTE.forged, `Probe (d=${pca.last_pair.distance.toFixed(2)})`);
    }
  }

  function drawDistanceHistogram(canvas, distributions, tau, liveDist) {
    const { ctx, w, h } = prepHighDpiCanvas(canvas);
    const pad = { left: 48, right: 18, top: 24, bottom: 36 };
    const { pw, ph } = drawAxesFrame(ctx, w, h, pad, "Euclidean Distance ||f(x1) - f(x2)||2", "Pair Density");

    const g = distributions?.genuine || [];
    const s = distributions?.skilled_forgery || [];
    const r = distributions?.random_forgery || [];
    const all = [...g, ...s, ...r];
    if (all.length === 0) {
      ctx.fillStyle = PALETTE.muted;
      ctx.textAlign = "center";
      ctx.fillText("No validation distribution cache", w / 2, h / 2);
      return;
    }

    const maxD = Math.max(1.8, ...all, tau + 0.1);
    const nBins = 24;
    const binW = maxD / nBins;

    const toHist = (arr) => {
      const counts = new Array(nBins).fill(0);
      if (!arr.length) return counts;
      for (const v of arr) {
        const b = Math.min(nBins - 1, Math.max(0, Math.floor(v / binW)));
        counts[b] += 1;
      }
      const norm = arr.length * binW;
      return counts.map((c) => c / norm);
    };

    const hg = toHist(g);
    const hs = toHist(s);
    const hr = toHist(r);
    const maxY = Math.max(0.5, ...hg, ...hs, ...hr) * 1.12;

    const drawSeries = (hist, color) => {
      ctx.fillStyle = color;
      for (let i = 0; i < nBins; i++) {
        const val = hist[i];
        if (val <= 0) continue;
        const bx = pad.left + (i / nBins) * pw;
        const bw = pw / nBins - 1;
        const bh = (val / maxY) * ph;
        ctx.fillRect(bx, pad.top + ph - bh, Math.max(1, bw), bh);
      }
    };

    drawSeries(hg, "rgba(16, 185, 129, 0.58)");
    drawSeries(hs, "rgba(245, 158, 11, 0.52)");
    drawSeries(hr, "rgba(244, 63, 94, 0.44)");

    // X tick labels
    ctx.fillStyle = PALETTE.muted;
    ctx.font = "10.5px Segoe UI, sans-serif";
    ctx.textAlign = "center";
    for (let i = 0; i <= 4; i++) {
      const val = (maxD * i) / 4;
      ctx.fillText(val.toFixed(2), pad.left + (pw * i) / 4, pad.top + ph + 14);
    }

    // Threshold line
    const tx = pad.left + (Math.min(maxD, tau) / maxD) * pw;
    ctx.strokeStyle = PALETTE.accent;
    ctx.lineWidth = 2.2;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(tx, pad.top);
    ctx.lineTo(tx, pad.top + ph);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = PALETTE.accent;
    ctx.font = "bold 11px Segoe UI, sans-serif";
    ctx.textAlign = tx > pad.left + pw * 0.72 ? "right" : "left";
    ctx.fillText(`τ=${tau.toFixed(3)}`, tx + (tx > pad.left + pw * 0.72 ? -5 : 5), pad.top + 14);

    if (typeof liveDist === "number") {
      const lx = pad.left + (Math.min(maxD, liveDist) / maxD) * pw;
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.6;
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(lx, pad.top);
      ctx.lineTo(lx, pad.top + ph);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(`d=${liveDist.toFixed(2)}`, lx + 4, pad.top + 28);
    }

    // Compact legend top-right
    const items = [
      ["Genuine", PALETTE.genuine],
      ["Skilled", PALETTE.warn],
      ["Random", PALETTE.forged],
    ];
    let lx = pad.left + pw - 8;
    ctx.textAlign = "right";
    ctx.font = "11px Segoe UI, sans-serif";
    items.slice().reverse().forEach(([lbl, col]) => {
      ctx.fillStyle = col;
      ctx.fillText(`■ ${lbl}`, lx, pad.top + 13);
      lx -= 64;
    });
  }

  function drawRocPlot(canvas, roc, metrics) {
    const { ctx, w, h } = prepHighDpiCanvas(canvas);
    const pad = { left: 48, right: 18, top: 18, bottom: 36 };
    const { pw, ph } = drawAxesFrame(ctx, w, h, pad, "False Acceptance Rate (FPR)", "True Acceptance Rate (TPR)");

    const fpr = roc?.fpr || [];
    const tpr = roc?.tpr || [];
    if (!fpr.length) return;

    // Diagonal random reference
    ctx.strokeStyle = "#475569";
    ctx.lineWidth = 1;
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    ctx.moveTo(pad.left, pad.top + ph);
    ctx.lineTo(pad.left + pw, pad.top);
    ctx.stroke();
    ctx.setLineDash([]);

    // ROC Curve
    ctx.strokeStyle = PALETTE.accent;
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    fpr.forEach((x, idx) => {
      const px = pad.left + x * pw;
      const py = pad.top + (1 - tpr[idx]) * ph;
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();

    // EER Point
    if (typeof metrics?.eer === "number") {
      const ex = pad.left + metrics.eer * pw;
      const ey = pad.top + metrics.eer * ph;
      ctx.fillStyle = PALETTE.warn;
      ctx.beginPath();
      ctx.arc(ex, ey, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = PALETTE.text;
      ctx.font = "bold 11px Segoe UI, sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(`AUC = ${metrics.roc_auc.toFixed(4)} | EER = ${(metrics.eer * 100).toFixed(2)}%`, pad.left + 10, pad.top + ph - 12);
    }
  }

  function drawConfusionMatrix(canvas, metrics, tau) {
    const { ctx, w, h } = prepHighDpiCanvas(canvas);
    ctx.fillStyle = PALETTE.bg;
    ctx.fillRect(0, 0, w, h);
    if (!metrics || typeof metrics.tp !== "number") return;

    const pad = { left: 78, right: 20, top: 34, bottom: 42 };
    const cw = (w - pad.left - pad.right) / 2;
    const ch = (h - pad.top - pad.bottom) / 2;
    const cells = [
      [metrics.tn, metrics.fp],
      [metrics.fn, metrics.tp],
    ];
    const maxVal = Math.max(1, metrics.tn, metrics.fp, metrics.fn, metrics.tp);

    ctx.fillStyle = PALETTE.text;
    ctx.font = "bold 12px Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(`Threshold τ = ${tau.toFixed(3)}`, w / 2, 19);

    for (let r = 0; r < 2; r++) {
      for (let c = 0; c < 2; c++) {
        const val = cells[r][c];
        const intensity = val / maxVal;
        const x = pad.left + c * cw;
        const y = pad.top + r * ch;
        const isDiag = r === c;
        ctx.fillStyle = isDiag
          ? `rgba(16, 185, 129, ${0.18 + 0.58 * intensity})`
          : `rgba(244, 63, 94, ${0.15 + 0.58 * intensity})`;
        ctx.fillRect(x + 2, y + 2, cw - 4, ch - 4);
        ctx.strokeStyle = PALETTE.border;
        ctx.strokeRect(x + 2, y + 2, cw - 4, ch - 4);

        ctx.fillStyle = "#f8fafc";
        ctx.font = "bold 20px Segoe UI, sans-serif";
        ctx.fillText(String(val), x + cw / 2, y + ch / 2 + 7);
      }
    }

    ctx.fillStyle = PALETTE.muted;
    ctx.font = "11.5px Segoe UI, sans-serif";
    ctx.fillText("Pred Forged", pad.left + cw / 2, h - 14);
    ctx.fillText("Pred Genuine", pad.left + 1.5 * cw, h - 14);

    ctx.textAlign = "right";
    ctx.fillText("True Forged", pad.left - 8, pad.top + ch / 2 + 4);
    ctx.fillText("True Genuine", pad.left - 8, pad.top + 1.5 * ch + 4);
  }

  function drawHistoryPlot(canvas, history) {
    const { ctx, w, h } = prepHighDpiCanvas(canvas);
    const pad = { left: 48, right: 18, top: 24, bottom: 36 };
    const { pw, ph } = drawAxesFrame(ctx, w, h, pad, "Training Epoch", "Metric Value");
    if (!history || !history.length) {
      ctx.fillStyle = PALETTE.muted;
      ctx.textAlign = "center";
      ctx.fillText("No training history available", w / 2, h / 2);
      return;
    }

    const n = history.length;
    const xAt = (idx) => pad.left + (n === 1 ? pw / 2 : (idx / (n - 1)) * pw);
    const drawLine = (key, color, label, labelX) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.1;
      ctx.beginPath();
      history.forEach((rec, i) => {
        const y = pad.top + (1 - Math.min(1, Math.max(0, rec[key] || 0))) * ph;
        const x = xAt(i);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.font = "bold 11px Segoe UI, sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(`— ${label}`, labelX, pad.top + 13);
    };

    drawLine("val_auc", PALETTE.genuine, "Val AUC", pad.left + 8);
    drawLine("val_eer", PALETTE.warn, "Val EER", pad.left + 86);
    drawLine("loss", PALETTE.accent, "Train Loss", pad.left + 162);

    ctx.fillStyle = PALETTE.muted;
    ctx.font = "10.5px Segoe UI, sans-serif";
    ctx.textAlign = "center";
    history.forEach((rec, i) => {
      if (n <= 10 || i % 2 === 0 || i === n - 1) {
        ctx.fillText(String(Math.round(rec.epoch)), xAt(i), pad.top + ph + 14);
      }
    });
  }

  // ---------------------------------------------------------------------------
  // App Controller
  // ---------------------------------------------------------------------------
  const state = {
    vaultSigners: [],
    analytics: null,
    enrollSamples: [],
    lastVerifyResult: null,
  };

  let padRef, padProbe, padIdentify, padEnroll;

  function initTabs() {
    const buttons = document.querySelectorAll(".tab-btn");
    const panels = document.querySelectorAll(".tab-panel");
    buttons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        buttons.forEach((b) => {
          b.classList.toggle("active", b === btn);
          b.setAttribute("aria-selected", b === btn ? "true" : "false");
        });
        panels.forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));

        if (target === "latent" || target === "inspect") {
          loadAnalytics();
        }
      });
    });
  }

  async function refreshHealth() {
    const h = await apiJson("/api/health");
    document.getElementById("pill-backbone").textContent = h.backbone;
    document.getElementById("pill-auc").textContent = h.roc_auc ? h.roc_auc.toFixed(4) : "—";
    document.getElementById("pill-eer").textContent = h.eer ? `${(h.eer * 100).toFixed(2)}%` : "—";
    document.getElementById("pill-tau").textContent = h.threshold.toFixed(3);

    const slider = document.getElementById("tau-slider");
    slider.value = String(Math.round(h.threshold * 100));
    document.getElementById("slider-tau-label").textContent = `τ = ${h.threshold.toFixed(3)}`;
  }

  async function refreshVault() {
    const data = await apiJson("/api/vault");
    state.vaultSigners = data.signers || [];

    const verifySel = document.getElementById("verify-vault-select");
    const fmapSel = document.getElementById("fmap-signer-select");
    const prevVerify = verifySel.value;
    const prevFmap = fmapSel.value;

    verifySel.innerHTML = "";
    fmapSel.innerHTML = "";
    for (const s of state.vaultSigners) {
      const opt1 = document.createElement("option");
      opt1.value = s.signer_id;
      opt1.textContent = `${s.display_name} (${s.num_samples} samples)`;
      verifySel.appendChild(opt1);

      const opt2 = document.createElement("option");
      opt2.value = s.signer_id;
      opt2.textContent = s.display_name;
      fmapSel.appendChild(opt2);
    }
    if (prevVerify && state.vaultSigners.some((s) => s.signer_id === prevVerify)) verifySel.value = prevVerify;
    if (prevFmap && state.vaultSigners.some((s) => s.signer_id === prevFmap)) fmapSel.value = prevFmap;

    renderVaultGallery();
  }

  function renderVaultGallery() {
    const gallery = document.getElementById("signer-gallery");
    document.getElementById("vault-count-label").textContent = `${state.vaultSigners.length} enrolled signers`;
    gallery.innerHTML = "";

    if (!state.vaultSigners.length) {
      gallery.innerHTML = '<p class="muted">No signers enrolled yet.</p>';
      return;
    }

    for (const s of state.vaultSigners) {
      const card = document.createElement("div");
      card.className = "signer-card";
      card.innerHTML = `
        <img class="signer-thumb" src="${s.thumbnail_url}" alt="${s.display_name}" />
        <div class="signer-meta">
          <h4>${s.display_name}</h4>
          <p>${s.note || "Enrolled signatory"} · ${s.num_samples} samples</p>
        </div>
        <div class="signer-actions">
          <button class="btn btn-sm" data-action="send" data-id="${s.signer_id}">Send to Verifier</button>
          <button class="btn btn-sm btn-danger" data-action="delete" data-id="${s.signer_id}">Delete</button>
        </div>
      `;
      card.querySelector('[data-action="send"]').addEventListener("click", async () => {
        document.getElementById("verify-vault-select").value = s.signer_id;
        await loadVaultSampleIntoPad(s.signer_id, "reference", padRef);
        await loadVaultSampleIntoPad(s.signer_id, "genuine", padProbe);
        document.querySelector('.tab-btn[data-tab="verify"]').click();
        await runVerification();
      });
      card.querySelector('[data-action="delete"]').addEventListener("click", async () => {
        try {
          await apiJson(`/api/vault/${encodeURIComponent(s.signer_id)}`, { method: "DELETE" });
          showToast(`Deleted signer "${s.display_name}".`, "success");
          await refreshVault();
          await refreshHealth();
        } catch (err) {
          showToast(err.message, "error");
        }
      });
      gallery.appendChild(card);
    }
  }

  async function loadVaultSampleIntoPad(signerId, kind, pad) {
    if (!signerId) return;
    const data = await apiJson(`/api/vault/${encodeURIComponent(signerId)}/sample/${kind}`);
    await pad.loadImageDataUrl(data.image_data_url);
  }

  async function runVerification() {
    if (!padRef.hasInk() || !padProbe.hasInk()) {
      showToast("Please draw or load both a Reference and a Probe signature.", "error");
      return;
    }

    const btn = document.getElementById("btn-run-verify");
    const spinner = document.getElementById("verify-spinner");
    btn.disabled = true;
    spinner.classList.remove("hidden");

    try {
      const mode = document.getElementById("select-cam-mode").value;
      const res = await apiJson("/api/verify", {
        method: "POST",
        body: JSON.stringify({
          reference_image: padRef.toDataURL(),
          probe_image: padProbe.toDataURL(),
          gradcam_mode: mode,
        }),
      });
      state.lastVerifyResult = res;
      renderVerificationResult(res);
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
      spinner.classList.add("hidden");
    }
  }

  function renderVerificationResult(res) {
    const verdictCard = document.getElementById("kpi-verdict-card");
    verdictCard.classList.remove("verdict-genuine", "verdict-borderline", "verdict-forged");
    verdictCard.classList.add(`verdict-${res.status}`);

    const colorClass =
      res.status === "genuine"
        ? "text-genuine"
        : res.status === "borderline"
        ? "text-warn"
        : "text-forged";

    const vEl = document.getElementById("kpi-verdict");
    vEl.textContent = res.verdict;
    vEl.className = `kpi-value ${colorClass}`;
    document.getElementById("kpi-verdict-sub").textContent = res.subtitle;

    const cEl = document.getElementById("kpi-conf");
    cEl.textContent = `${res.confidence.toFixed(1)}%`;
    cEl.className = `kpi-value ${colorClass}`;
    document.getElementById("kpi-conf-sub").textContent = "Genuine likelihood";

    document.getElementById("kpi-dist").textContent = res.distance.toFixed(3);
    document.getElementById("kpi-dist-sub").textContent = `Cosine sim: ${res.cosine_similarity.toFixed(3)}`;

    document.getElementById("kpi-thresh").textContent = res.threshold.toFixed(3);
    document.getElementById("kpi-thresh-sub").textContent = `Backbone: ${res.backbone}`;

    document.getElementById("img-cam-ref").src = res.cam_ref_url;
    document.getElementById("img-cam-probe").src = res.cam_probe_url;
    document.getElementById("img-ink-overlay").src = res.ink_overlay_url;

    const t = res.telemetry;
    const rows = [
      ["Ink Density", `${t.ink_density_ref.toFixed(1)}%`, `${t.ink_density_probe.toFixed(1)}%`],
      ["Aspect Ratio (W/H)", t.aspect_ratio_ref.toFixed(2), t.aspect_ratio_probe.toFixed(2)],
      ["Dominant Slant", `${t.slant_deg_ref >= 0 ? "+" : ""}${t.slant_deg_ref.toFixed(1)}°`, `${t.slant_deg_probe >= 0 ? "+" : ""}${t.slant_deg_probe.toFixed(1)}°`],
      ["Stroke Components", String(t.components_ref), String(t.components_probe)],
      ["Hu Shape Delta", "0.00 (baseline)", t.hu_delta.toFixed(2)],
    ];
    const tbody = document.getElementById("telemetry-tbody");
    tbody.innerHTML = rows
      .map((r) => `<tr><td>${r[0]}</td><td>${r[1]}</td><td>${r[2]}</td></tr>`)
      .join("");
  }

  async function runIdentify() {
    if (!padIdentify.hasInk()) {
      showToast("Draw or upload a probe signature to identify.", "error");
      return;
    }
    try {
      const res = await apiJson("/api/vault/identify", {
        method: "POST",
        body: JSON.stringify({ probe_image: padIdentify.toDataURL() }),
      });
      const tbody = document.getElementById("identify-tbody");
      if (!res.hits.length) {
        tbody.innerHTML = '<tr><td colspan="6" class="muted center">Vault is empty.</td></tr>';
        return;
      }
      tbody.innerHTML = res.hits
        .map(
          (h, idx) => `
          <tr>
            <td>#${idx + 1}</td>
            <td><strong>${h.display_name}</strong></td>
            <td>${h.min_distance.toFixed(3)}</td>
            <td>${h.mean_distance.toFixed(3)}</td>
            <td>
              <div class="conf-bar-wrap">
                <div class="conf-bar"><div class="conf-bar-fill" style="width:${Math.min(100, h.confidence).toFixed(0)}%"></div></div>
                <span>${h.confidence.toFixed(1)}%</span>
              </div>
            </td>
            <td><span class="badge ${h.is_match ? "badge-green" : "badge-red"}">${h.is_match ? "MATCH" : "REJECT"}</span></td>
          </tr>
        `
        )
        .join("");
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  function renderEnrollTray() {
    const tray = document.getElementById("enroll-tray");
    if (!state.enrollSamples.length) {
      tray.innerHTML = '<span class="muted">No samples queued yet (draw or upload above).</span>';
      return;
    }
    tray.innerHTML = "";
    state.enrollSamples.forEach((url, idx) => {
      const wrap = document.createElement("div");
      wrap.className = "tray-item";
      wrap.innerHTML = `<img src="${url}" alt="Sample ${idx + 1}" /><button class="tray-remove" title="Remove">×</button>`;
      wrap.querySelector(".tray-remove").addEventListener("click", () => {
        state.enrollSamples.splice(idx, 1);
        renderEnrollTray();
      });
      tray.appendChild(wrap);
    });
  }

  async function loadAnalytics(overrideTau = null) {
    try {
      const query = overrideTau !== null ? `?threshold=${overrideTau.toFixed(3)}` : "";
      const data = await apiJson(`/api/analytics${query}`);
      state.analytics = data;

      const m = data.metrics || {};
      const tau = data.config.threshold;

      document.getElementById("latent-tau").textContent = tau.toFixed(3);
      if (typeof m.accuracy === "number") {
        document.getElementById("latent-acc").textContent = `${(m.accuracy * 100).toFixed(1)}%`;
        document.getElementById("latent-f1").textContent = `F1: ${m.f1.toFixed(3)}`;
        document.getElementById("latent-far").textContent = `${(m.far * 100).toFixed(1)}%`;
        document.getElementById("latent-fp").textContent = `FP: ${m.fp} forgeries`;
        document.getElementById("latent-frr").textContent = `${(m.frr * 100).toFixed(1)}%`;
        document.getElementById("latent-fn").textContent = `FN: ${m.fn} genuine`;
      }

      if (typeof m.roc_auc === "number") {
        document.getElementById("inspect-auc").textContent = m.roc_auc.toFixed(4);
        document.getElementById("inspect-auc-sub").textContent = `Acc @ τ: ${(m.accuracy * 100).toFixed(1)}%`;
        document.getElementById("inspect-eer").textContent = `${(m.eer * 100).toFixed(2)}%`;
        document.getElementById("inspect-eer-sub").textContent = `EER τ = ${m.eer_threshold.toFixed(3)}`;
      }
      document.getElementById("inspect-params").textContent = data.config.total_params.toLocaleString();
      document.getElementById("inspect-layers-sub").textContent = `${data.config.num_layers} layers (shared)`;
      document.getElementById("inspect-backbone").textContent = data.config.backbone;
      document.getElementById("inspect-loss-sub").textContent = `${data.config.embedding_dim}-D | ${data.config.loss_type}`;

      // Layer table
      const layersTbody = document.getElementById("layers-tbody");
      layersTbody.innerHTML = (data.layers || [])
        .map(
          (l) => `
          <tr>
            <td><code>${l.name}</code></td>
            <td>${l.type}</td>
            <td>${l.output_shape}</td>
            <td>${l.params.toLocaleString()}</td>
          </tr>
        `
        )
        .join("");

      // Inspectable layer options
      const layerSel = document.getElementById("fmap-layer-select");
      const prevLayer = layerSel.value;
      layerSel.innerHTML = "";
      for (const name of data.inspectable_layers || []) {
        const opt = document.createElement("option");
        opt.value = name;
        opt.textContent = name;
        layerSel.appendChild(opt);
      }
      if (prevLayer && (data.inspectable_layers || []).includes(prevLayer)) {
        layerSel.value = prevLayer;
      } else if ((data.inspectable_layers || []).includes("last_conv")) {
        layerSel.value = "last_conv";
      }

      drawPcaPlot(document.getElementById("plot-pca"), data.pca);
      drawDistanceHistogram(
        document.getElementById("plot-dist"),
        data.distributions,
        tau,
        state.lastVerifyResult?.distance
      );
      drawRocPlot(document.getElementById("plot-roc"), data.roc_curve, m);
      drawConfusionMatrix(document.getElementById("plot-cm"), m, tau);
      drawHistoryPlot(document.getElementById("plot-history"), data.training_history);

      if (state.vaultSigners.length && layerSel.value && !document.getElementById("fmap-grid").children.length) {
        await loadFeatureMaps();
      }
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function loadFeatureMaps() {
    const sid = document.getElementById("fmap-signer-select").value;
    const layer = document.getElementById("fmap-layer-select").value;
    if (!sid || !layer) return;

    try {
      const data = await apiJson(
        `/api/feature-maps?signer_id=${encodeURIComponent(sid)}&layer=${encodeURIComponent(layer)}`
      );
      document.getElementById("fmap-input-preview").src = data.input_preview_url;
      document.getElementById("fmap-meta-title").textContent = `${data.display_name} — ${data.layer}`;
      document.getElementById("fmap-meta-sub").textContent = `Activation tensor: ${data.shape[0]} × ${data.shape[1]} × ${data.shape[2]} (showing top ${data.maps.length} active filters)`;

      const grid = document.getElementById("fmap-grid");
      grid.innerHTML = data.maps
        .map(
          (m) => `
          <div class="fmap-tile">
            <img src="${m.image_url}" alt="Filter #${m.rank}" />
            <span>Filter #${m.rank}</span>
          </div>
        `
        )
        .join("");
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  function wireFileUpload(inputId, pad, onLoaded = null) {
    document.getElementById(inputId).addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      try {
        const url = await readFileAsDataUrl(file);
        await pad.loadImageDataUrl(url);
        if (onLoaded) onLoaded(url);
      } catch (err) {
        showToast(err.message, "error");
      } finally {
        e.target.value = "";
      }
    });
  }

  // ---------------------------------------------------------------------------
  // Boot
  // ---------------------------------------------------------------------------
  document.addEventListener("DOMContentLoaded", async () => {
    initTabs();

    padRef = new SignaturePad(document.getElementById("canvas-ref"));
    padProbe = new SignaturePad(document.getElementById("canvas-probe"));
    padIdentify = new SignaturePad(document.getElementById("canvas-identify"));
    padEnroll = new SignaturePad(document.getElementById("canvas-enroll"));

    // Tab 1 actions
    document.getElementById("btn-ref-undo").addEventListener("click", () => padRef.undo());
    document.getElementById("btn-ref-clear").addEventListener("click", () => padRef.clear());
    document.getElementById("btn-probe-undo").addEventListener("click", () => padProbe.undo());
    document.getElementById("btn-probe-clear").addEventListener("click", () => padProbe.clear());
    wireFileUpload("file-ref", padRef);
    wireFileUpload("file-probe", padProbe);

    document.getElementById("btn-load-vault-ref").addEventListener("click", async () => {
      const sid = document.getElementById("verify-vault-select").value;
      await loadVaultSampleIntoPad(sid, "reference", padRef);
    });
    document.getElementById("btn-demo-genuine").addEventListener("click", async () => {
      const sid = document.getElementById("verify-vault-select").value;
      await loadVaultSampleIntoPad(sid, "genuine", padProbe);
    });
    document.getElementById("btn-demo-forgery").addEventListener("click", async () => {
      const sid = document.getElementById("verify-vault-select").value;
      await loadVaultSampleIntoPad(sid, "forgery", padProbe);
    });

    document.getElementById("btn-run-verify").addEventListener("click", runVerification);
    document.getElementById("select-cam-mode").addEventListener("change", () => {
      if (padRef.hasInk() && padProbe.hasInk()) runVerification();
    });

    // Tab 2 actions
    document.getElementById("btn-id-undo").addEventListener("click", () => padIdentify.undo());
    document.getElementById("btn-id-clear").addEventListener("click", () => padIdentify.clear());
    wireFileUpload("file-identify", padIdentify);
    document.getElementById("btn-id-demo-forgery").addEventListener("click", async () => {
      if (!state.vaultSigners.length) return;
      await loadVaultSampleIntoPad(state.vaultSigners[0].signer_id, "forgery", padIdentify);
    });
    document.getElementById("btn-run-identify").addEventListener("click", runIdentify);

    document.getElementById("btn-enroll-undo").addEventListener("click", () => padEnroll.undo());
    document.getElementById("btn-enroll-clear").addEventListener("click", () => padEnroll.clear());
    wireFileUpload("file-enroll", padEnroll);
    document.getElementById("btn-add-sample").addEventListener("click", () => {
      if (!padEnroll.hasInk()) {
        showToast("Draw or upload a signature sample first.", "error");
        return;
      }
      if (state.enrollSamples.length >= 6) {
        showToast("Maximum of 6 samples per enrollment.", "error");
        return;
      }
      state.enrollSamples.push(padEnroll.toDataURL());
      padEnroll.clear();
      renderEnrollTray();
    });
    document.getElementById("btn-enroll-submit").addEventListener("click", async () => {
      const name = document.getElementById("enroll-name").value.trim();
      const note = document.getElementById("enroll-note").value.trim();
      if (!name) {
        showToast("Enter a signer display name.", "error");
        return;
      }
      if (!state.enrollSamples.length && padEnroll.hasInk()) {
        state.enrollSamples.push(padEnroll.toDataURL());
        padEnroll.clear();
      }
      if (!state.enrollSamples.length) {
        showToast("Add at least one signature sample to enroll.", "error");
        return;
      }
      try {
        const res = await apiJson("/api/vault/enroll", {
          method: "POST",
          body: JSON.stringify({
            display_name: name,
            note,
            samples: state.enrollSamples,
          }),
        });
        state.enrollSamples = [];
        renderEnrollTray();
        document.getElementById("enroll-name").value = "";
        document.getElementById("enroll-note").value = "";
        showToast(`Enrolled "${res.signer.display_name}" into biometric vault.`, "success");
        await refreshVault();
        await refreshHealth();
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    // Tab 3 slider
    let sliderTimer = null;
    document.getElementById("tau-slider").addEventListener("input", (e) => {
      const tau = Number(e.target.value) / 100;
      document.getElementById("slider-tau-label").textContent = `τ = ${tau.toFixed(3)}`;
      clearTimeout(sliderTimer);
      sliderTimer = setTimeout(() => loadAnalytics(tau), 120);
    });
    document.getElementById("btn-apply-tau").addEventListener("click", async () => {
      const tau = Number(document.getElementById("tau-slider").value) / 100;
      try {
        await apiJson("/api/threshold", {
          method: "POST",
          body: JSON.stringify({ threshold: tau }),
        });
        await refreshHealth();
        showToast(`Active threshold updated to τ = ${tau.toFixed(3)}.`, "success");
        if (padRef.hasInk() && padProbe.hasInk()) {
          await runVerification();
        }
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    // Tab 4 feature map button
    document.getElementById("btn-inspect-fmaps").addEventListener("click", loadFeatureMaps);

    // Resize redraw for charts
    window.addEventListener("resize", () => {
      if (state.analytics) {
        const tau = state.analytics.config.threshold;
        drawPcaPlot(document.getElementById("plot-pca"), state.analytics.pca);
        drawDistanceHistogram(
          document.getElementById("plot-dist"),
          state.analytics.distributions,
          tau,
          state.lastVerifyResult?.distance
        );
        drawRocPlot(document.getElementById("plot-roc"), state.analytics.roc_curve, state.analytics.metrics);
        drawConfusionMatrix(document.getElementById("plot-cm"), state.analytics.metrics, tau);
        drawHistoryPlot(document.getElementById("plot-history"), state.analytics.training_history);
      }
    });

    // Initial bootstrap & automatic demo verification
    try {
      await refreshHealth();
      await refreshVault();
      if (state.vaultSigners.length > 0) {
        const sid = state.vaultSigners[0].signer_id;
        await loadVaultSampleIntoPad(sid, "reference", padRef);
        await loadVaultSampleIntoPad(sid, "genuine", padProbe);
        await runVerification();
      }
    } catch (err) {
      showToast(`Startup error: ${err.message}`, "error");
    }
  });
})();
