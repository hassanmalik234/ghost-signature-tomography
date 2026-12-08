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

  const LS_CUSTOM_KEY = "ghost_vault_custom_v1";
  const LS_DELETED_KEY = "ghost_vault_deleted_v1";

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
      this.loadedDataUrl = null;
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
        this.loadedDataUrl = null;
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
      this.loadedDataUrl = null;
      this.drawing = false;
      this._initSurface();
    }

    undo() {
      if (this.strokes.length > 0) {
        this.strokes.pop();
        this.redraw();
      } else if (this.loadedImg !== null) {
        this.loadedImg = null;
        this.loadedDataUrl = null;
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
          this.loadedDataUrl = url;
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
    setTimeout(() => el.remove(), 3600);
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

  function slugify(name) {
    return (
      name
        .trim()
        .toLowerCase()
        .replace(/[^a-z0-9_-]+/g, "_")
        .replace(/^_+|_+$/g, "") || "signer"
    );
  }

  // ---------------------------------------------------------------------------
  // High-DPI Canvas Plotters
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

  function drawPcaPlot(canvas, pca, signers2D, lastPair) {
    const { ctx, w, h } = prepHighDpiCanvas(canvas);
    const pad = { left: 48, right: 18, top: 18, bottom: 36 };
    const vr = pca?.explained_variance_ratio || [0, 0];
    const xlabel = `PC 1 (${(vr[0] * 100).toFixed(1)}% var)`;
    const ylabel = `PC 2 (${(vr[1] * 100).toFixed(1)}% var)`;
    const { pw, ph } = drawAxesFrame(ctx, w, h, pad, xlabel, ylabel);

    const allPts = [...(pca?.background || [])];
    for (const s of signers2D) {
      for (const p of s.points) allPts.push(p);
    }
    if (lastPair) allPts.push(lastPair.ref, lastPair.probe);

    if (!allPts.length) return;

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

    ctx.fillStyle = "rgba(100, 116, 139, 0.35)";
    for (const p of pca.background || []) {
      const [px, py] = toPx(p);
      ctx.beginPath();
      ctx.arc(px, py, 2.7, 0, Math.PI * 2);
      ctx.fill();
    }

    signers2D.forEach((s, idx) => {
      const col = CLUSTER_COLORS[idx % CLUSTER_COLORS.length];
      ctx.fillStyle = col;
      ctx.strokeStyle = "#0b111b";
      ctx.lineWidth = 1.1;
      for (const p of s.points) {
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

    if (lastPair) {
      const [rx, ry] = toPx(lastPair.ref);
      const [px, py] = toPx(lastPair.probe);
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
      drawDiamond(px, py, PALETTE.forged, `Probe (d=${lastPair.distance.toFixed(2)})`);
    }
  }

  function drawDistanceHistogram(canvas, evalData, tau, liveDist) {
    const { ctx, w, h } = prepHighDpiCanvas(canvas);
    const pad = { left: 48, right: 18, top: 24, bottom: 36 };
    const { pw, ph } = drawAxesFrame(ctx, w, h, pad, "Euclidean Distance ||f(x1) - f(x2)||2", "Pair Density");

    const dists = evalData.distances;
    const ptypes = evalData.pair_types;
    const g = [], s = [], r = [];
    for (let i = 0; i < dists.length; i++) {
      if (ptypes[i] === 1) g.push(dists[i]);
      else if (ptypes[i] === 0) s.push(dists[i]);
      else r.push(dists[i]);
    }
    const maxD = Math.max(1.8, ...dists, tau + 0.1);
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

    const hg = toHist(g), hs = toHist(s), hr = toHist(r);
    const maxY = Math.max(0.5, ...hg, ...hs, ...hr) * 1.12;

    const drawSeries = (hist, color) => {
      ctx.fillStyle = color;
      for (let i = 0; i < nBins; i++) {
        if (hist[i] <= 0) continue;
        const bx = pad.left + (i / nBins) * pw;
        const bw = pw / nBins - 1;
        const bh = (hist[i] / maxY) * ph;
        ctx.fillRect(bx, pad.top + ph - bh, Math.max(1, bw), bh);
      }
    };

    drawSeries(hg, "rgba(16, 185, 129, 0.58)");
    drawSeries(hs, "rgba(245, 158, 11, 0.52)");
    drawSeries(hr, "rgba(244, 63, 94, 0.44)");

    ctx.fillStyle = PALETTE.muted;
    ctx.font = "10.5px Segoe UI, sans-serif";
    ctx.textAlign = "center";
    for (let i = 0; i <= 4; i++) {
      ctx.fillText(((maxD * i) / 4).toFixed(2), pad.left + (pw * i) / 4, pad.top + ph + 14);
    }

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

    let legX = pad.left + pw - 8;
    ctx.textAlign = "right";
    ctx.font = "11px Segoe UI, sans-serif";
    [
      ["Random", PALETTE.forged],
      ["Skilled", PALETTE.warn],
      ["Genuine", PALETTE.genuine],
    ].forEach(([lbl, col]) => {
      ctx.fillStyle = col;
      ctx.fillText(`■ ${lbl}`, legX, pad.top + 13);
      legX -= 64;
    });
  }

  function drawRocPlot(canvas, roc, evalData) {
    const { ctx, w, h } = prepHighDpiCanvas(canvas);
    const pad = { left: 48, right: 18, top: 18, bottom: 36 };
    const { pw, ph } = drawAxesFrame(ctx, w, h, pad, "False Acceptance Rate (FPR)", "True Acceptance Rate (TPR)");

    const fpr = roc?.fpr || [];
    const tpr = roc?.tpr || [];
    if (!fpr.length) return;

    ctx.strokeStyle = "#475569";
    ctx.lineWidth = 1;
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    ctx.moveTo(pad.left, pad.top + ph);
    ctx.lineTo(pad.left + pw, pad.top);
    ctx.stroke();
    ctx.setLineDash([]);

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

    const ex = pad.left + evalData.eer * pw;
    const ey = pad.top + evalData.eer * ph;
    ctx.fillStyle = PALETTE.warn;
    ctx.beginPath();
    ctx.arc(ex, ey, 5.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = PALETTE.text;
    ctx.font = "bold 11px Segoe UI, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(
      `AUC = ${evalData.roc_auc.toFixed(4)} | EER = ${(evalData.eer * 100).toFixed(2)}%`,
      pad.left + 10,
      pad.top + ph - 12
    );
  }

  function drawConfusionMatrix(canvas, stats, tau) {
    const { ctx, w, h } = prepHighDpiCanvas(canvas);
    ctx.fillStyle = PALETTE.bg;
    ctx.fillRect(0, 0, w, h);

    const pad = { left: 78, right: 20, top: 34, bottom: 42 };
    const cw = (w - pad.left - pad.right) / 2;
    const ch = (h - pad.top - pad.bottom) / 2;
    const cells = [
      [stats.tn, stats.fp],
      [stats.fn, stats.tp],
    ];
    const maxVal = Math.max(1, stats.tn, stats.fp, stats.fn, stats.tp);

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
        ctx.fillStyle =
          r === c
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
    if (!history || !history.length) return;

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
    history.forEach((rec, i) => ctx.fillText(String(Math.round(rec.epoch)), xAt(i), pad.top + ph + 14));
  }

  // ---------------------------------------------------------------------------
  // App Controller (100% Client-Side)
  // ---------------------------------------------------------------------------
  const engine = new window.GhostEngine();
  const state = {
    threshold: 0.1778,
    sliderTau: 0.1778,
    vaultSigners: [],
    enrollSamples: [],
    lastPair: null,
    lastVerifyCache: null,
  };

  let padRef, padProbe, padIdentify, padEnroll;

  function loadVaultFromDataAndStorage() {
    const deleted = new Set(JSON.parse(localStorage.getItem(LS_DELETED_KEY) || "[]"));
    const custom = JSON.parse(localStorage.getItem(LS_CUSTOM_KEY) || "[]");
    const seeded = (engine.data.vault || []).filter((s) => !deleted.has(s.signer_id));
    state.vaultSigners = [...seeded, ...custom];
  }

  function saveCustomSigners() {
    const baseIds = new Set((engine.data.vault || []).map((s) => s.signer_id));
    const custom = state.vaultSigners.filter((s) => !baseIds.has(s.signer_id));
    localStorage.setItem(LS_CUSTOM_KEY, JSON.stringify(custom));
  }

  function refreshHeaderPills() {
    const cfg = engine.data.config;
    const ev = engine.data.eval;
    document.getElementById("pill-runtime").textContent = "In-Browser ResNet-SE";
    document.getElementById("pill-backbone").textContent = cfg.backbone;
    document.getElementById("pill-auc").textContent = ev.roc_auc.toFixed(4);
    document.getElementById("pill-eer").textContent = `${(ev.eer * 100).toFixed(2)}%`;
    document.getElementById("pill-tau").textContent = state.threshold.toFixed(3);
  }

  function refreshVaultUI() {
    const verifySel = document.getElementById("verify-vault-select");
    const fmapSel = document.getElementById("fmap-signer-select");
    const prevVerify = verifySel.value;
    const prevFmap = fmapSel.value;

    verifySel.innerHTML = "";
    fmapSel.innerHTML = "";
    for (const s of state.vaultSigners) {
      const o1 = document.createElement("option");
      o1.value = s.signer_id;
      o1.textContent = `${s.display_name} (${s.samples.length} samples)`;
      verifySel.appendChild(o1);

      const o2 = document.createElement("option");
      o2.value = s.signer_id;
      o2.textContent = s.display_name;
      fmapSel.appendChild(o2);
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
      gallery.innerHTML = '<p class="muted">No signers enrolled. Click "Reset Demo Vault" or enroll below.</p>';
      return;
    }

    for (const s of state.vaultSigners) {
      const card = document.createElement("div");
      card.className = "signer-card";
      card.innerHTML = `
        <img class="signer-thumb" src="${s.samples[0]}" alt="${s.display_name}" />
        <div class="signer-meta">
          <h4>${s.display_name}</h4>
          <p>${s.note || "Enrolled signatory"} · ${s.samples.length} samples</p>
        </div>
        <div class="signer-actions">
          <button class="btn btn-sm" data-action="send">Send to Verifier</button>
          <button class="btn btn-sm btn-danger" data-action="delete">Delete</button>
        </div>
      `;
      card.querySelector('[data-action="send"]').addEventListener("click", async () => {
        document.getElementById("verify-vault-select").value = s.signer_id;
        await loadSignerSample(s.signer_id, "reference", padRef);
        await loadSignerSample(s.signer_id, "genuine", padProbe);
        document.querySelector('.tab-btn[data-tab="verify"]').click();
        await runVerification();
      });
      card.querySelector('[data-action="delete"]').addEventListener("click", () => {
        const baseIds = new Set((engine.data.vault || []).map((x) => x.signer_id));
        if (baseIds.has(s.signer_id)) {
          const deleted = new Set(JSON.parse(localStorage.getItem(LS_DELETED_KEY) || "[]"));
          deleted.add(s.signer_id);
          localStorage.setItem(LS_DELETED_KEY, JSON.stringify([...deleted]));
        }
        state.vaultSigners = state.vaultSigners.filter((x) => x.signer_id !== s.signer_id);
        saveCustomSigners();
        refreshVaultUI();
        showToast(`Deleted signer "${s.display_name}".`, "success");
      });
      gallery.appendChild(card);
    }
  }

  async function loadSignerSample(signerId, kind, pad) {
    const signer = state.vaultSigners.find((s) => s.signer_id === signerId);
    if (!signer || !signer.samples.length) return;
    let url = signer.samples[0];
    if (kind === "genuine") {
      url = signer.samples.length > 1 ? signer.samples[1] : signer.samples[0];
    } else if (kind === "forgery") {
      if (signer.forgery_url) {
        url = signer.forgery_url;
      } else {
        const other = state.vaultSigners.find((s) => s.signer_id !== signer.signer_id && s.samples.length);
        if (other) url = other.samples[0];
      }
    }
    await pad.loadImageDataUrl(url);
  }

  function renderGradcamFromCache() {
    const c = state.lastVerifyCache;
    if (!c) return;
    const mode = document.getElementById("select-cam-mode").value;
    const [camRef, camProbe] = engine.computeSiameseGradCAM(c.outRef, c.outProbe, mode);
    document.getElementById("img-cam-ref").src = engine.renderGradcamDataUrl(c.refNorm, camRef, mode);
    document.getElementById("img-cam-probe").src = engine.renderGradcamDataUrl(c.probeNorm, camProbe, mode);
  }

  async function runVerification() {
    if (!engine.ready) return;
    if (!padRef.hasInk() || !padProbe.hasInk()) {
      showToast("Please draw or load both a Reference and a Probe signature.", "error");
      return;
    }

    const btn = document.getElementById("btn-run-verify");
    const spinner = document.getElementById("verify-spinner");
    btn.disabled = true;
    spinner.classList.remove("hidden");

    // Yield one frame so spinner paints cleanly before Float32Array conv pass
    await new Promise((r) => setTimeout(r, 15));

    try {
      const refNorm =
        !padRef.strokes.length && padRef.loadedDataUrl
          ? await engine.normalizeFromDataUrl(padRef.loadedDataUrl)
          : engine.normalizeFromCanvas(padRef.canvas);
      const probeNorm =
        !padProbe.strokes.length && padProbe.loadedDataUrl
          ? await engine.normalizeFromDataUrl(padProbe.loadedDataUrl)
          : engine.normalizeFromCanvas(padProbe.canvas);
      if (engine.maxSignal(refNorm) < 0.05 || engine.maxSignal(probeNorm) < 0.05) {
        showToast("Detected ink signal is too faint or blank.", "error");
        return;
      }

      const outRef = engine.forwardEncoder(refNorm);
      const outProbe = engine.forwardEncoder(probeNorm);
      const dist = engine.l2Distance(outRef.emb, outProbe.emb);
      const cosSim = engine.cosineSim(outRef.emb, outProbe.emb);
      const tau = state.threshold;
      const conf = engine.distanceToConfidence(dist, tau);

      const band = Math.max(0.035, 0.08 * tau);
      let verdict, status, subtitle;
      if (dist <= tau - band) {
        verdict = "GENUINE MATCH";
        status = "genuine";
        subtitle = "Within authentic biometric manifold";
      } else if (dist <= tau + band) {
        verdict = "BORDERLINE";
        status = "borderline";
        subtitle = "Near decision boundary — review Grad-CAM";
      } else {
        verdict = "FORGERY DETECTED";
        status = "forged";
        subtitle = "Exceeds calibrated divergence threshold";
      }

      state.lastVerifyCache = { refNorm, probeNorm, outRef, outProbe, dist };
      state.lastPair = {
        ref: engine.projectPCA(outRef.emb),
        probe: engine.projectPCA(outProbe.emb),
        distance: dist,
      };

      const verdictCard = document.getElementById("kpi-verdict-card");
      verdictCard.classList.remove("verdict-genuine", "verdict-borderline", "verdict-forged");
      verdictCard.classList.add(`verdict-${status}`);

      const colorClass =
        status === "genuine" ? "text-genuine" : status === "borderline" ? "text-warn" : "text-forged";
      const vEl = document.getElementById("kpi-verdict");
      vEl.textContent = verdict;
      vEl.className = `kpi-value ${colorClass}`;
      document.getElementById("kpi-verdict-sub").textContent = subtitle;

      const cEl = document.getElementById("kpi-conf");
      cEl.textContent = `${conf.toFixed(1)}%`;
      cEl.className = `kpi-value ${colorClass}`;
      document.getElementById("kpi-conf-sub").textContent = "Genuine likelihood";

      document.getElementById("kpi-dist").textContent = dist.toFixed(3);
      document.getElementById("kpi-dist-sub").textContent = `Cosine sim: ${cosSim.toFixed(3)}`;

      document.getElementById("kpi-thresh").textContent = tau.toFixed(3);
      document.getElementById("kpi-thresh-sub").textContent = `Backbone: ${engine.data.config.backbone}`;

      renderGradcamFromCache();
      document.getElementById("img-ink-overlay").src = engine.renderInkOverlayDataUrl(refNorm, probeNorm);

      const gRef = engine.extractGraphometrics(refNorm);
      const gProbe = engine.extractGraphometrics(probeNorm);
      let huSq = 0;
      for (let i = 0; i < 7; i++) huSq += (gRef.huLog[i] - gProbe.huLog[i]) ** 2;
      const huDelta = Math.sqrt(huSq);

      const rows = [
        ["Ink Density", `${(gRef.inkDensity * 100).toFixed(1)}%`, `${(gProbe.inkDensity * 100).toFixed(1)}%`],
        ["Aspect Ratio (W/H)", gRef.aspectRatio.toFixed(2), gProbe.aspectRatio.toFixed(2)],
        [
          "Dominant Slant",
          `${gRef.slantDeg >= 0 ? "+" : ""}${gRef.slantDeg.toFixed(1)}°`,
          `${gProbe.slantDeg >= 0 ? "+" : ""}${gProbe.slantDeg.toFixed(1)}°`,
        ],
        ["Stroke Components", String(gRef.components), String(gProbe.components)],
        ["Hu Shape Delta", "0.00 (baseline)", huDelta.toFixed(2)],
      ];
      document.getElementById("telemetry-tbody").innerHTML = rows
        .map((r) => `<tr><td>${r[0]}</td><td>${r[1]}</td><td>${r[2]}</td></tr>`)
        .join("");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
      spinner.classList.add("hidden");
    }
  }

  async function runIdentify() {
    if (!engine.ready) return;
    if (!padIdentify.hasInk()) {
      showToast("Draw or upload a probe signature to identify.", "error");
      return;
    }
    const probeNorm =
      !padIdentify.strokes.length && padIdentify.loadedDataUrl
        ? await engine.normalizeFromDataUrl(padIdentify.loadedDataUrl)
        : engine.normalizeFromCanvas(padIdentify.canvas);
    if (engine.maxSignal(probeNorm) < 0.05) {
      showToast("Detected ink signal is too faint.", "error");
      return;
    }
    const probeEmb = engine.forwardEncoder(probeNorm).emb;
    const tau = state.threshold;

    const hits = state.vaultSigners
      .map((s) => {
        const dists = s.embeddings.map((e) => engine.l2Distance(e, probeEmb));
        const minD = Math.min(...dists);
        const meanD = dists.reduce((a, b) => a + b, 0) / Math.max(1, dists.length);
        return {
          display_name: s.display_name,
          min_distance: minD,
          mean_distance: meanD,
          confidence: engine.distanceToConfidence(minD, tau),
          is_match: minD <= tau,
        };
      })
      .sort((a, b) => a.min_distance - b.min_distance);

    const tbody = document.getElementById("identify-tbody");
    if (!hits.length) {
      tbody.innerHTML = '<tr><td colspan="6" class="muted center">Vault is empty.</td></tr>';
      return;
    }
    tbody.innerHTML = hits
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

  function renderAnalytics(tau = state.sliderTau) {
    if (!engine.ready) return;
    const cfg = engine.data.config;
    const ev = engine.data.eval;
    const stats = engine.evaluateAtThreshold(tau);

    document.getElementById("latent-tau").textContent = tau.toFixed(3);
    document.getElementById("latent-acc").textContent = `${(stats.accuracy * 100).toFixed(1)}%`;
    document.getElementById("latent-f1").textContent = `F1: ${stats.f1.toFixed(3)}`;
    document.getElementById("latent-far").textContent = `${(stats.far * 100).toFixed(1)}%`;
    document.getElementById("latent-fp").textContent = `FP: ${stats.fp} forgeries`;
    document.getElementById("latent-frr").textContent = `${(stats.frr * 100).toFixed(1)}%`;
    document.getElementById("latent-fn").textContent = `FN: ${stats.fn} genuine`;

    document.getElementById("inspect-auc").textContent = ev.roc_auc.toFixed(4);
    document.getElementById("inspect-auc-sub").textContent = `Acc @ τ: ${(stats.accuracy * 100).toFixed(1)}%`;
    document.getElementById("inspect-eer").textContent = `${(ev.eer * 100).toFixed(2)}%`;
    document.getElementById("inspect-eer-sub").textContent = `EER τ = ${ev.eer_threshold.toFixed(3)}`;
    document.getElementById("inspect-params").textContent = cfg.total_params.toLocaleString();
    document.getElementById("inspect-layers-sub").textContent = `${cfg.num_layers} layers (shared)`;
    document.getElementById("inspect-backbone").textContent = cfg.backbone;
    document.getElementById("inspect-loss-sub").textContent = `${cfg.embedding_dim}-D | ${cfg.loss_type}`;

    const layersTbody = document.getElementById("layers-tbody");
    if (!layersTbody.children.length) {
      layersTbody.innerHTML = (engine.data.layers || [])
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
    }

    const layerSel = document.getElementById("fmap-layer-select");
    if (!layerSel.options.length) {
      for (const name of engine.data.inspectable_layers || []) {
        const opt = document.createElement("option");
        opt.value = name;
        opt.textContent = name;
        layerSel.appendChild(opt);
      }
      layerSel.value = "last_conv";
    }

    const signers2D = state.vaultSigners.map((s) => {
      const pts = s.embeddings.map((e) => engine.projectPCA(e));
      const cx = pts.reduce((a, p) => a + p[0], 0) / Math.max(1, pts.length);
      const cy = pts.reduce((a, p) => a + p[1], 0) / Math.max(1, pts.length);
      return { display_name: s.display_name, points: pts, centroid: [cx, cy] };
    });

    drawPcaPlot(document.getElementById("plot-pca"), engine.data.pca, signers2D, state.lastPair);
    drawDistanceHistogram(document.getElementById("plot-dist"), ev, tau, state.lastVerifyCache?.dist);
    drawRocPlot(document.getElementById("plot-roc"), ev.roc_curve, ev);
    drawConfusionMatrix(document.getElementById("plot-cm"), stats, tau);
    drawHistoryPlot(document.getElementById("plot-history"), engine.data.training_history);

    if (state.vaultSigners.length && !document.getElementById("fmap-grid").children.length) {
      inspectFeatureMaps();
    }
  }

  async function inspectFeatureMaps() {
    const sid = document.getElementById("fmap-signer-select").value;
    const layer = document.getElementById("fmap-layer-select").value;
    const signer = state.vaultSigners.find((s) => s.signer_id === sid);
    if (!signer || !signer.samples.length || !layer) return;

    const norm = await engine.normalizeFromDataUrl(signer.samples[0]);
    const out = engine.forwardEncoder(norm);
    const act = out.activations[layer];
    if (!act) return;

    const maps = engine.renderTopFeatureMaps(act, 12);
    document.getElementById("fmap-input-preview").src = engine.normInkToDataUrl(norm);
    document.getElementById("fmap-meta-title").textContent = `${signer.display_name} — ${layer}`;
    document.getElementById("fmap-meta-sub").textContent = `Activation tensor: ${act.h} × ${act.w} × ${act.c} (showing top ${maps.length} active filters)`;

    document.getElementById("fmap-grid").innerHTML = maps
      .map(
        (m) => `
        <div class="fmap-tile">
          <img src="${m.image_url}" alt="Filter #${m.rank}" />
          <span>Filter #${m.rank}</span>
        </div>
      `
      )
      .join("");
  }

  function wireFileUpload(inputId, pad) {
    document.getElementById(inputId).addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      try {
        const url = await readFileAsDataUrl(file);
        await pad.loadImageDataUrl(url);
      } catch (err) {
        showToast(err.message, "error");
      } finally {
        e.target.value = "";
      }
    });
  }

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
        if (target === "latent" || target === "inspect") renderAnalytics(state.sliderTau);
      });
    });
  }

  document.addEventListener("DOMContentLoaded", async () => {
    initTabs();
    padRef = new SignaturePad(document.getElementById("canvas-ref"));
    padProbe = new SignaturePad(document.getElementById("canvas-probe"));
    padIdentify = new SignaturePad(document.getElementById("canvas-identify"));
    padEnroll = new SignaturePad(document.getElementById("canvas-enroll"));

    document.getElementById("btn-ref-undo").addEventListener("click", () => padRef.undo());
    document.getElementById("btn-ref-clear").addEventListener("click", () => padRef.clear());
    document.getElementById("btn-probe-undo").addEventListener("click", () => padProbe.undo());
    document.getElementById("btn-probe-clear").addEventListener("click", () => padProbe.clear());
    wireFileUpload("file-ref", padRef);
    wireFileUpload("file-probe", padProbe);

    document.getElementById("btn-load-vault-ref").addEventListener("click", async () => {
      await loadSignerSample(document.getElementById("verify-vault-select").value, "reference", padRef);
    });
    document.getElementById("btn-demo-genuine").addEventListener("click", async () => {
      await loadSignerSample(document.getElementById("verify-vault-select").value, "genuine", padProbe);
    });
    document.getElementById("btn-demo-forgery").addEventListener("click", async () => {
      await loadSignerSample(document.getElementById("verify-vault-select").value, "forgery", padProbe);
    });
    document.getElementById("btn-run-verify").addEventListener("click", runVerification);
    document.getElementById("select-cam-mode").addEventListener("change", renderGradcamFromCache);

    document.getElementById("btn-id-undo").addEventListener("click", () => padIdentify.undo());
    document.getElementById("btn-id-clear").addEventListener("click", () => padIdentify.clear());
    wireFileUpload("file-identify", padIdentify);
    document.getElementById("btn-id-demo-forgery").addEventListener("click", async () => {
      if (state.vaultSigners.length) await loadSignerSample(state.vaultSigners[0].signer_id, "forgery", padIdentify);
    });
    document.getElementById("btn-run-identify").addEventListener("click", runIdentify);

    document.getElementById("btn-reset-vault").addEventListener("click", () => {
      localStorage.removeItem(LS_CUSTOM_KEY);
      localStorage.removeItem(LS_DELETED_KEY);
      loadVaultFromDataAndStorage();
      refreshVaultUI();
      showToast("Demonstration vault restored.", "success");
    });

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

      const normSamples = [];
      const previewUrls = [];
      const embs = [];
      for (const sUrl of state.enrollSamples) {
        const norm = await engine.normalizeFromDataUrl(sUrl);
        if (engine.maxSignal(norm) < 0.05) {
          showToast("One queued sample has insufficient ink.", "error");
          return;
        }
        normSamples.push(norm);
        previewUrls.push(engine.normInkToDataUrl(norm));
        embs.push(Array.from(engine.forwardEncoder(norm).emb));
      }

      const baseSlug = slugify(name);
      let sid = baseSlug;
      let idx = 2;
      while (state.vaultSigners.some((s) => s.signer_id === sid)) {
        sid = `${baseSlug}_${idx++}`;
      }
      state.vaultSigners.push({
        signer_id: sid,
        display_name: name,
        note,
        created_at: new Date().toISOString().slice(0, 16).replace("T", " "),
        samples: previewUrls,
        forgery_url: "",
        embeddings: embs,
      });
      saveCustomSigners();
      state.enrollSamples = [];
      renderEnrollTray();
      document.getElementById("enroll-name").value = "";
      document.getElementById("enroll-note").value = "";
      refreshVaultUI();
      showToast(`Enrolled "${name}" into browser vault.`, "success");
    });

    document.getElementById("tau-slider").addEventListener("input", (e) => {
      const tau = Number(e.target.value) / 100;
      state.sliderTau = tau;
      document.getElementById("slider-tau-label").textContent = `τ = ${tau.toFixed(3)}`;
      renderAnalytics(tau);
    });
    document.getElementById("btn-apply-tau").addEventListener("click", async () => {
      state.threshold = state.sliderTau;
      refreshHeaderPills();
      showToast(`Active threshold updated to τ = ${state.threshold.toFixed(3)}.`, "success");
      if (padRef.hasInk() && padProbe.hasInk()) await runVerification();
    });

    document.getElementById("btn-inspect-fmaps").addEventListener("click", inspectFeatureMaps);
    window.addEventListener("resize", () => {
      if (engine.ready) renderAnalytics(state.sliderTau);
    });

    try {
      await engine.init();
      state.threshold = Number(engine.data.config.threshold);
      state.sliderTau = state.threshold;
      document.getElementById("tau-slider").value = String(Math.round(state.threshold * 100));
      document.getElementById("slider-tau-label").textContent = `τ = ${state.threshold.toFixed(3)}`;

      refreshHeaderPills();
      loadVaultFromDataAndStorage();
      refreshVaultUI();

      if (state.vaultSigners.length) {
        const preferred =
          state.vaultSigners.find((s) => s.signer_id === "dr_sana_farooq") || state.vaultSigners[0];
        document.getElementById("verify-vault-select").value = preferred.signer_id;
        await loadSignerSample(preferred.signer_id, "reference", padRef);
        await loadSignerSample(preferred.signer_id, "genuine", padProbe);
        await runVerification();
      }
    } catch (err) {
      document.getElementById("pill-runtime").textContent = "Load Error";
      showToast(`Startup error: ${err.message}`, "error");
    }
  });
})();
