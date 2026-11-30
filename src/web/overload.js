/* =====================================================================
   MENTAL OVERLOAD  --  lyrics style for YTKaraokeUnlimited

   Everything on the web platform that makes a party louder, all at once:
   Canvas 2D scenes, CSS 3D / blend modes / filters, SVG displacement
   filters, Web Audio analysis (bands, RMS, spectral centroid + flux,
   beat tracking, BPM estimate, drop / build-up detection), lyric
   analysis (chorus detection, held notes, duet voices, keyword emojis),
   confetti, fireworks, lasers, shockwaves, screen shake, glitches ...

   Nothing is scripted to a timeline: scenes, lasers, per-line and
   per-word effects, hue jumps and "chaos events" are drawn at random and
   are re-rolled by the music itself (beats, drops, chorus starts).

   Safety: flashes are capped at 3/s unless "Hard strobe" is enabled,
   prefers-reduced-motion switches flashing / shaking / glitching off, and
   the lyrics stay readable (mirror / roll only hit the background layers).
   ===================================================================== */
(() => {
  "use strict";

  const TAU = Math.PI * 2;
  const NB = 96;   // spectrum bars used by the scenes

  const rnd = (a = 1, b) => (b === undefined ? Math.random() * a : a + Math.random() * (b - a));
  const rint = (a, b) => Math.floor(rnd(a, b + 1));
  const pick = (arr) => arr[Math.floor(Math.random() * arr.length)];
  const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
  const lerp = (a, b, k) => a + (b - a) * k;
  const ema = (prev, val, tau, dt) => prev + (val - prev) * (1 - Math.exp(-dt / tau));
  const hsla = (h, s, l, a = 1) => `hsla(${Math.round(((h % 360) + 360) % 360)},${s}%,${l}%,${a})`;
  const hashStr = (s) => {
    let h = 2166136261;
    for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
    return h >>> 0;
  };

  const SCENES = ["tunnel", "kaleido", "floor", "sunburst", "ribbons", "warp",
    "plasma", "rain", "spiro", "city", "hex", "orbit"];
  const CALM_SCENES = ["plasma", "ribbons", "warp", "city", "orbit", "spiro", "hex"];
  const LINE_FX = ["bounce", "wobble", "slam", "flip", "wave", "jelly", "shake", "drift", "neon", "pop"];

  const BANNERS = {
    drop: ["DROP!", "BOOOM!", "💥 DROP 💥", "WUB WUB", "JETZT!", "ABRISS!"],
    chorus: ["SING!", "ALLE MIT!", "REFRAIN!", "LAUTER!", "MITSINGEN!", "🎤 CHORUS 🎤"],
    build: ["BUILD…", "GLEICH…", "HOLD ON…", "GLEICH KNALLT'S"],
    hype: ["YEAH!", "WOW!", "PARTY!!", "MEHR!", "NOCH MAL!", "GÖNN DIR!", "🔥🔥🔥", "FEIER DAS!", "UNFASSBAR!", "HANDS UP!"],
    finale: ["FINALE!", "LETZTE RUNDE!", "ALLES GEBEN!"],
    pause: ["PAUSE… 👀", "LUFT HOLEN", "SHHH…"],
    solo: ["SOLO!", "INSTRUMENTAL!", "TANZEN!", "🎸 SOLO 🎸", "GENIESSEN!"]
  };

  const KEYWORD_EMOJI = [
    [/love|liebe|heart|herz|baby|kiss|küss|schatz/i, ["❤️", "💘", "😍", "💋"]],
    [/fire|burn|feuer|flame|hot\b|heiß|brenn/i, ["🔥", "🌶️", "☄️"]],
    [/night|nacht|moon|mond|dark|dunkel|midnight/i, ["🌙", "🌃", "🦇", "✨"]],
    [/danc|tanz|groove|party|feier|club|disco/i, ["💃", "🕺", "🪩", "🎉"]],
    [/\bsun|sonne|summer|sommer|light|licht|shine|scheint/i, ["☀️", "🌞", "😎", "🌴"]],
    [/stars?\b|stern|sky|himmel|heaven|dream|traum|universe/i, ["⭐", "🌟", "💫", "🌌"]],
    [/cry\b|crying|cried|tear|träne|sad\b|weinen|pain|schmerz|broken|lonely|allein/i, ["😭", "💔", "🥀", "🌧️"]],
    [/rain|regen|water|wasser|\bsea\b|meer|ocean|wave|welle/i, ["🌧️", "🌊", "💧", "🐳"]],
    [/money|geld|gold|rich|cash|diamond|reich/i, ["💰", "💎", "🤑", "👑"]],
    [/beer|bier|drink|wine|wein|shot|cheers|prost|vodka/i, ["🍻", "🍷", "🥂", "🍸"]],
    [/sing(?:s|ing)?\b|song|music|musik|voice|stimme|\bmic\b|lied|melod/i, ["🎤", "🎶", "🎸", "🎧"]],
    [/free|frei|fly|flieg|wing|flügel|bird|vogel/i, ["🦅", "🕊️", "🚀"]],
    [/crazy|wild|verrückt|\bmad\b|scream|shout|schrei|insane/i, ["🤪", "🤯", "🦄", "⚡"]],
    [/queen|king|könig|girl|mädchen|princess|boy\b/i, ["👑", "💅", "😎"]],
    [/\bcar\b|drive|road|straße|fahr|ride|highway|auto/i, ["🚗", "🏎️", "🛣️"]],
    [/christmas|weihnacht|snow|schnee|winter|kalt|cold/i, ["❄️", "⛄", "🎄"]],
    [/dog|hund|cat\b|katze|animal|tier/i, ["🐶", "🐱", "🦄"]],
    [/home|zuhause|heim|house|haus/i, ["🏠", "🛋️"]],
    [/hands?\b|clap|klatsch/i, ["👏", "🙌"]]
  ];
  // match at the START of a word only ("missing" must not count as "sing", "chandelier" not as "hand")
  KEYWORD_EMOJI.forEach((e) => { e[0] = new RegExp(`(?:^|[^\\p{L}])(?:${e[0].source})`, "iu"); });
  const GENERIC_EMOJI = ["🎉", "🎊", "🪩", "🔥", "💥", "⚡", "🎶", "🎤", "✨", "🌈", "🦄", "🍻", "🕺", "💃",
    "🤩", "🥳", "🎸", "🥁", "🎹", "🎷", "🎺", "👏", "🙌", "💫", "🌟", "🍾", "🧨", "🎆", "👽", "🚀"];
  const EMOJI_FONT = "\"Apple Color Emoji\",\"Segoe UI Emoji\",\"Noto Color Emoji\",sans-serif";

  // ---------------------------------------------------------------------
  // scene parameters (re-rolled every time a scene starts)
  // ---------------------------------------------------------------------
  function sceneParams(name) {
    switch (name) {
      case "tunnel": return { fade: 0.4, sides: rint(3, 8), twist: rnd(-1.6, 1.6), rot: rnd(TAU), z: 0 };
      case "kaleido": return { fade: 0.5, n: pick([6, 8, 10, 12, 16]), spin: rnd(-0.4, 0.4) };
      case "floor": return { fade: 1, cols: rint(12, 22), rows: 12 };
      case "sunburst": return { fade: 0.6, n: rint(10, 36), spin: rnd(-0.5, 0.5), step: rnd(10, 60) };
      case "ribbons": return { fade: 0.35, n: rint(4, 8) };
      case "warp": return { fade: 0.3, stars: Array.from({ length: 240 }, () => ({ x: rnd(-1, 1), y: rnd(-1, 1), z: rnd(0.05, 1) })) };
      case "plasma": return { fade: 0.7, n: rint(5, 9), seed: rnd(100) };
      case "rain": return { fade: 1, cols: [], fs: 0 };
      case "spiro": return { fade: 0.45, k: pick([3, 5, 7, 2.5, 4.5, 6.5, 8]) };
      case "city": return { fade: 1 };
      case "hex": return { fade: 0.6, speed: rnd(0.8, 2.2) };
      case "orbit": return { fade: 0.5, poly: rint(3, 8), dots: rint(5, 12) };
      default: return { fade: 0.5 };
    }
  }

  // ---------------------------------------------------------------------
  // the scenes (all draw with the helpers of the OverloadFX instance: this)
  // ---------------------------------------------------------------------
  const SCENE_DRAW = {
    tunnel(c, w, h, now, dt, S) {
      const cx = w / 2, cy = h / 2, R = Math.hypot(w, h) / 2;
      S.z += dt * (0.3 + this.f.bass * 1.4 + this.pulse * 0.6);
      S.rot += dt * 0.2;
      const rings = 22;
      for (let i = 0; i < rings; i++) {
        const z = ((i / rings) + S.z) % 1;
        const r = Math.pow(z, 2.3) * R * 1.1;
        const rot = S.rot + z * S.twist;
        c.beginPath();
        for (let k = 0; k <= S.sides; k++) {
          const a = rot + (k / S.sides) * TAU;
          const x = cx + Math.cos(a) * r;
          const y = cy + Math.sin(a) * r * (0.82 + 0.18 * Math.sin(now + i));
          if (k) c.lineTo(x, y); else c.moveTo(x, y);
        }
        c.strokeStyle = this.col(i * 12 + z * 90, 95, 58, 0.15 + z * 0.6);
        c.lineWidth = 1 + z * z * (8 + this.f.bass * 18);
        c.stroke();
      }
    },

    kaleido(c, w, h, now, dt, S) {
      const R = Math.min(w, h) * 0.5, N = S.n, nb = 40;
      c.save();
      c.translate(w / 2, h / 2);
      c.rotate(now * S.spin + this.pulse * 0.05);
      for (let k = 0; k < N; k++) {
        c.save();
        c.rotate((k / N) * TAU);
        if (k & 1) c.scale(1, -1);
        for (let i = 0; i < nb; i++) {
          const v = this.bar[Math.min(NB - 1, Math.floor((i * NB) / nb / 1.1))];
          const x = (i / nb) * R * 1.05;
          const y = v * R * 0.42 * (0.4 + i / nb);
          c.strokeStyle = this.col(i * 5 + k * 8, 95, 50 + v * 20, 0.35 + v * 0.5);
          c.lineWidth = 2 + v * 6;
          c.beginPath(); c.moveTo(x, 0); c.lineTo(x * 0.92, y); c.stroke();
          if (v > 0.55) {
            c.fillStyle = this.col(i * 5 + 120, 100, 75, 0.8);
            c.beginPath(); c.arc(x * 0.92, y, 2 + v * 6, 0, TAU); c.fill();
          }
        }
        c.restore();
      }
      c.restore();
    },

    floor(c, w, h, now, dt, S) {
      const hor = h * 0.4, rows = S.rows, cols = S.cols;
      const ph = now * (this.bpm || 124) / 60;
      for (let r = rows - 1; r >= 0; r--) {
        const p0 = r / rows, p1 = (r + 1) / rows;
        const y0 = hor + p0 * p0 * (h - hor), y1 = hor + p1 * p1 * (h - hor);
        const s0 = 0.06 + p0 * p0 * 1.5, s1 = 0.06 + p1 * p1 * 1.5;
        for (let col = 0; col < cols; col++) {
          const u0 = (col / cols) * 2 - 1, u1 = ((col + 1) / cols) * 2 - 1;
          const lit = Math.max(0, Math.sin(col * 0.9 + r * 1.3 + ph * Math.PI) * 0.5 + 0.5 - 0.35 +
            this.bar[(col * 3 + r * 2) % NB] * 0.6);
          c.fillStyle = this.col(col * 14 + r * 22, 90, 35 + lit * 40, 0.08 + lit * 0.55);
          c.beginPath();
          c.moveTo(w / 2 + (u0 * w * s0) / 2, y0); c.lineTo(w / 2 + (u1 * w * s0) / 2, y0);
          c.lineTo(w / 2 + (u1 * w * s1) / 2, y1); c.lineTo(w / 2 + (u0 * w * s1) / 2, y1);
          c.closePath(); c.fill();
        }
      }
      // mirror ball + light flecks sweeping the room
      const br = Math.min(w, h) * 0.07 * (1 + this.pulse * 0.12), bx = w / 2, by = h * 0.13;
      c.save();
      c.globalCompositeOperation = "source-over";
      const g = c.createRadialGradient(bx - br * 0.3, by - br * 0.3, br * 0.1, bx, by, br);
      g.addColorStop(0, "rgba(255,255,255,0.95)"); g.addColorStop(1, "rgba(120,120,150,0.85)");
      c.fillStyle = g; c.beginPath(); c.arc(bx, by, br, 0, TAU); c.fill();
      c.strokeStyle = "rgba(0,0,0,0.25)"; c.lineWidth = 1;
      for (let i = -3; i <= 3; i++) {
        c.beginPath(); c.ellipse(bx, by, br, Math.abs(i) * br / 3.2 + 1, 0, 0, TAU); c.stroke();
        c.beginPath(); c.ellipse(bx, by, Math.abs(i) * br / 3.2 + 1, br, 0, 0, TAU); c.stroke();
      }
      c.restore();
      for (let j = 0; j < 46; j++) {
        const a = now * 0.5 + (j * TAU) / 46;
        const d = 0.18 + (((j * 37) % 10) / 10) * 0.55;
        const x = w / 2 + Math.cos(a) * w * d, y = h * 0.3 + Math.sin(a * 1.3 + j) * h * 0.25 * d + h * 0.15;
        c.fillStyle = this.col(j * 20, 90, 80, 0.5 + this.pulse * 0.4);
        c.beginPath(); c.arc(x, y, 2 + this.f.treble * 7, 0, TAU); c.fill();
      }
    },

    sunburst(c, w, h, now, dt, S) {
      const cx = w / 2, cy = h * 0.55, R = Math.hypot(w, h), n = S.n, a0 = now * S.spin;
      for (let i = 0; i < n; i += 2) {
        const a = a0 + (i / n) * TAU, b = a0 + ((i + 1) / n) * TAU;
        c.fillStyle = this.col(i * S.step, 95, 55, 0.1 + this.pulse * 0.2 + this.f.bass * 0.15);
        c.beginPath(); c.moveTo(cx, cy); c.arc(cx, cy, R, a, b); c.closePath(); c.fill();
      }
      const r = Math.min(w, h) * (0.12 + this.f.bass * 0.12);
      const g = c.createRadialGradient(cx, cy, 0, cx, cy, r * 2);
      g.addColorStop(0, this.col(30, 100, 85, 0.9)); g.addColorStop(0.4, this.col(0, 100, 60, 0.5));
      g.addColorStop(1, this.col(0, 100, 50, 0));
      c.fillStyle = g; c.beginPath(); c.arc(cx, cy, r * 2, 0, TAU); c.fill();
    },

    ribbons(c, w, h, now, dt, S) {
      c.lineCap = "round"; c.lineJoin = "round";
      for (let j = 0; j < S.n; j++) {
        c.beginPath();
        for (let x = 0; x <= w; x += Math.max(4, w / 220)) {
          const v = this.wave(x / w);
          const y = h * (0.25 + (j / S.n) * 0.5) + v * h * (0.16 + j * 0.012) +
            Math.sin(x * 0.01 + now * (1 + j * 0.4) + j) * h * 0.03 * (0.3 + this.f.bass);
          if (x === 0) c.moveTo(x, y); else c.lineTo(x, y);
        }
        c.strokeStyle = this.col(j * 50, 100, 62, 0.8);
        c.lineWidth = Math.max(1, 2 + this.f.bass * 8 - j * 0.5);
        c.stroke();
      }
    },

    warp(c, w, h, now, dt, S) {
      const cx = w / 2, cy = h / 2, sp = (0.25 + this.f.rms * 3 + this.pulse * 0.8) * dt;
      c.lineCap = "round";
      for (const s of S.stars) {
        const px = s.x / s.z, py = s.y / s.z;
        s.z -= sp;
        const X = cx + (s.x / Math.max(0.03, s.z)) * w * 0.35, Y = cy + (s.y / Math.max(0.03, s.z)) * h * 0.35;
        if (s.z <= 0.03 || X < 0 || X > w || Y < 0 || Y > h) { s.x = rnd(-1, 1); s.y = rnd(-1, 1); s.z = 1; continue; }
        c.strokeStyle = this.col(s.x * 60 + s.y * 40, 90, 70, Math.min(1, 0.2 + (1 - s.z)));
        c.lineWidth = 0.6 + (1 - s.z) * 3.5;
        c.beginPath(); c.moveTo(cx + px * w * 0.35, cy + py * h * 0.35); c.lineTo(X, Y); c.stroke();
      }
    },

    plasma(c, w, h, now, dt, S) {
      const m = Math.min(w, h);
      for (let k = 0; k < S.n; k++) {
        const t = now * (0.25 + k * 0.07) + S.seed + k * 2.1;
        const x = w / 2 + Math.sin(t * 1.3 + k) * w * 0.38, y = h / 2 + Math.cos(t * 0.9 + k * 1.7) * h * 0.36;
        const v = this.bar[(k * 9) % NB];
        const r = Math.max(4, m * (0.22 + v * 0.4 + this.pulse * 0.08));
        const g = c.createRadialGradient(x, y, 0, x, y, r);
        g.addColorStop(0, this.col(k * 47, 100, 58, 0.6)); g.addColorStop(1, this.col(k * 47, 100, 50, 0));
        c.fillStyle = g; c.fillRect(x - r, y - r, r * 2, r * 2);
      }
    },

    rain(c, w, h, now, dt, S) {
      const fs = Math.max(14, Math.round(w / 46));
      if (S.fs !== fs) {
        S.fs = fs;
        S.cols = Array.from({ length: Math.ceil(w / fs) }, () => ({ y: rnd(-h, 0) / fs, v: rnd(10, 26) }));
      }
      c.font = `${fs}px monospace`; c.textAlign = "center";
      const chars = this.glyphs(), nc = chars.length, tail = 14, slot = Math.floor(now * 6);
      S.cols.forEach((col, i) => {
        col.y += col.v * dt * (0.6 + this.f.rms * 2 + this.pulse);
        if (col.y * fs > h + fs * (tail + 2)) { col.y = rnd(-20, 0); col.v = rnd(10, 26); }
        const row0 = Math.floor(col.y);
        for (let k = 0; k < tail; k++) {
          const row = row0 - k, y = (row + 1) * fs;
          if (y < 0 || y > h + fs) continue;
          const hs = ((i * 73856093) ^ (row * 19349663) ^ (k < 2 ? slot * 83492791 : 0)) >>> 0;
          const ch = chars[hs % nc];
          if (k === 0) c.fillStyle = "rgba(255,255,255,0.95)";
          else c.fillStyle = this.col(i * 5, 95, 62, 0.85 * (1 - k / tail));
          c.fillText(ch, i * fs + fs / 2, y);
        }
      });
    },

    spiro(c, w, h, now, dt, S) {
      const cx = w / 2, cy = h / 2;
      const R = Math.min(w, h) * 0.46 * (0.75 + this.f.bass * 0.4 + this.pulse * 0.1);
      const turns = S.k % 1 ? 2 : 1;
      for (let L = 0; L < 3; L++) {
        const k = S.k + L * 0.5 + this.f.centroid * 2;
        const rot = now * (0.2 + L * 0.15) * (L & 1 ? -1 : 1);
        c.beginPath();
        for (let a = 0; a <= TAU * turns; a += 0.025) {
          const r = R * Math.cos(k * a) * (1 - L * 0.18);
          const x = cx + r * Math.cos(a + rot), y = cy + r * Math.sin(a + rot);
          if (a) c.lineTo(x, y); else c.moveTo(x, y);
        }
        c.strokeStyle = this.col(L * 70, 95, 60, 0.7);
        c.lineWidth = 1.5 + this.f.mid * 5;
        c.stroke();
      }
    },

    city(c, w, h, now) {
      c.globalCompositeOperation = "source-over";
      const g = c.createLinearGradient(0, 0, 0, h);
      g.addColorStop(0, this.col(200, 80, 12, 0.85)); g.addColorStop(0.7, this.col(300, 90, 30, 0.6));
      g.addColorStop(1, this.col(30, 100, 45, 0.5));
      c.fillStyle = g; c.fillRect(0, 0, w, h);
      const mr = Math.min(w, h) * 0.09;
      c.fillStyle = "rgba(255,250,220,0.9)"; c.beginPath(); c.arc(w * 0.8, h * 0.22, mr * (1 + this.pulse * 0.05), 0, TAU); c.fill();
      const nb = 36, bw = w / nb;
      for (let i = 0; i < nb; i++) {
        const v = this.bar[Math.min(NB - 1, Math.floor((i * NB) / nb * 0.9))];
        const bh = h * (0.12 + v * 0.55), x = i * bw, y = h - bh;
        c.fillStyle = this.col(220 + i * 3, 50, 10 + v * 10, 1);
        c.fillRect(x + 1, y, bw - 2, bh);
        const ww = Math.max(3, bw * 0.16), wr = Math.floor(bh / (ww * 2.2));
        for (let r = 0; r < wr; r++) {
          for (let k = 0; k < 3; k++) {
            const hs = ((i * 7 + r * 13 + k * 5 + Math.floor(now * (1 + v * 3))) * 2654435761) >>> 0;
            if (hs % 7 < 3) {
              c.fillStyle = this.col(60 + (hs % 80), 90, 70, 0.9);
              c.fillRect(x + bw * (0.18 + k * 0.27), y + r * ww * 2.2 + ww * 0.6, ww, ww * 1.3);
            }
          }
        }
      }
    },

    hex(c, w, h, now, dt, S) {
      const s = Math.min(w, h) / 12, hh = (s * Math.sqrt(3)) / 2, cx = w / 2, cy = h / 2;
      const ph = now * S.speed;
      for (let col = -1; col * s * 1.5 < w + s; col++) {
        for (let row = -1; row * hh * 2 < h + hh * 2; row++) {
          const x = col * s * 1.5, y = row * hh * 2 + (col & 1 ? hh : 0);
          const d = Math.hypot(x - cx, y - cy) / s;
          const v = Math.max(0, Math.sin(d * 1.1 - ph * 3 + this.pulse)) * (0.25 + this.f.bass * 0.9);
          if (v < 0.04) continue;
          c.beginPath();
          for (let k = 0; k < 6; k++) {
            const a = (k / 6) * TAU;
            const px = x + Math.cos(a) * s * 0.9, py = y + Math.sin(a) * s * 0.9;
            if (k) c.lineTo(px, py); else c.moveTo(px, py);
          }
          c.closePath();
          c.fillStyle = this.col(d * 22, 95, 55, Math.min(0.7, v * 0.5));
          c.fill();
          c.strokeStyle = this.col(d * 22 + 30, 100, 75, Math.min(0.9, v));
          c.lineWidth = 1.5; c.stroke();
        }
      }
    },

    orbit(c, w, h, now, dt, S) {
      const cx = w / 2, cy = h / 2, m = Math.min(w, h), r0 = m * 0.17 * (1 + this.pulse * 0.12), nb = 96;
      for (let i = 0; i < nb; i++) {
        const a = (i / nb) * TAU + now * 0.15;
        const bi = i < nb / 2 ? i : nb - 1 - i;
        const v = this.bar[Math.min(NB - 1, Math.floor((bi / (nb / 2)) * NB * 0.8))];
        const len = m * 0.3 * v;
        c.strokeStyle = this.col(i * 3.75, 95, 62, 0.8);
        c.lineWidth = m * 0.006 + v * 3;
        c.beginPath();
        c.moveTo(cx + Math.cos(a) * r0, cy + Math.sin(a) * r0);
        c.lineTo(cx + Math.cos(a) * (r0 + len), cy + Math.sin(a) * (r0 + len));
        c.stroke();
      }
      c.beginPath();
      for (let k = 0; k <= S.poly; k++) {
        const a = (k / S.poly) * TAU - now * 0.6;
        const x = cx + Math.cos(a) * r0 * 0.8, y = cy + Math.sin(a) * r0 * 0.8;
        if (k) c.lineTo(x, y); else c.moveTo(x, y);
      }
      c.strokeStyle = this.col(180, 100, 75, 0.9); c.lineWidth = 3; c.stroke();
      for (let d = 0; d < S.dots; d++) {
        const a = now * (0.6 + d * 0.05) * (d & 1 ? -1 : 1) + d;
        const rr = r0 * (1.9 + 0.25 * Math.sin(now + d) + this.pulse * 0.2);
        c.fillStyle = this.col(d * 35, 100, 70, 0.9);
        c.beginPath(); c.arc(cx + Math.cos(a) * rr, cy + Math.sin(a) * rr * 0.8, m * 0.012 + this.f.treble * 8, 0, TAU); c.fill();
      }
    }
  };

  // =====================================================================
  class OverloadFX {
    constructor(app) {
      this.app = app;
      this.host = app.visualizerEl;
      this.bgCanvas = app.canvas;
      this.bg = app.canvasCtx;
      this.active = false;
      this.L = 1;
      this.q = 1;
      this.W = 0;
      this.H = 0;
      this.sz = 1;
      this.reduced = !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
      this.turb = document.getElementById("ov-turb");
      this.disp = document.getElementById("ov-disp");
      this.buildLayers();
      this.resetState();
      this.bindPointer();
    }

    // ------------------------------------------------------------ setup
    buildLayers() {
      const mk = (cls, tag = "div") => {
        const el = document.createElement(tag);
        el.className = `ov-layer ${cls}`;
        el.setAttribute("aria-hidden", "true");
        return el;
      };
      this.aurora = mk("ov-aurora");
      this.rays = mk("ov-rays");
      this.rays.appendChild(document.createElement("i"));
      this.host.insertBefore(this.aurora, this.bgCanvas);
      this.host.insertBefore(this.rays, this.bgCanvas);

      this.scan = mk("ov-scan");
      this.vignette = mk("ov-vignette");
      this.fgCanvas = mk("ov-fg", "canvas");
      this.flashEl = mk("ov-flash");
      this.bannerEl = mk("ov-banner");
      this.hud = mk("ov-hud");
      this.ticker = mk("ov-ticker");
      this.tickerInner = document.createElement("span");
      this.ticker.appendChild(this.tickerInner);
      this.host.append(this.scan, this.vignette, this.fgCanvas, this.flashEl, this.bannerEl, this.hud, this.ticker);
      this.fg = this.fgCanvas.getContext("2d");
      this.viewport = this.app.lyricsContainer;
    }

    resetState() {
      this.f = { sub: 0, bass: 0, lowmid: 0, mid: 0, highmid: 0, treble: 0, rms: 0, centroid: 0.2, flux: 0 };
      this.bar = new Float32Array(NB);
      this.fq = null; this.wv = null; this.prevFq = null; this.analyserRef = null;
      this.prevBass = 0; this.bAvg = 0.25; this.fAvg = 0.05;
      this.rmsS = 0; this.rmsL = 0.1; this.quietT = 0; this.calm = false;
      this.cS = 0.2; this.cL = 0.2; this.riser = 0; this.riserBanner = false;
      this.lastBeat = -9; this.lastHit = -9; this.lastDrop = -99; this.lastVirtual = -9;
      this.ibis = []; this.bpm = 0; this.bpmTarget = 0; this.bpmConf = 0;
      this.beatN = 0; this.pulse = 0; this.shake = 0; this.dropK = 0;
      this.now = 0; this.lastMs = 0;
      this.sc = null; this.sc2 = null; this.sceneBeats = 0; this.sceneT0 = 0;
      this.parts = []; this.rings = []; this.held = new Set(); this.timers = [];
      this.hue = rnd(360); this.hueBoost = 0; this.seedHue = this.hue;
      this.laser = null;
      this.nextEvent = 6; this.lastEvents = [];
      this.lastBanner = -9; this.lastFlash = -9; this.lastEmoji = -9; this.lastFirework = -9;
      this.glitchT = 0; this.glitchTick = 0;
      this.trackKey = null; this.trackT0 = 0; this.bLow = undefined; this.finale = false;
      this.analyzed = null; this.fxName = ""; this.fxLineEl = null; this.lastPrimary = -2;
      this.lastChorus = false; this.chorusK = 0; this.wfx = 0; this.lastLineFx = [];
      this.glyphPool = ["♪", "♫", "♬", "★", "✦", "ｱ", "ｲ", "ｳ", "ｴ", "ｵ", "0", "1"];
      this.ch = { bass: 0.4, bright: 0.2, energy: 0.3 }; this.focus = null; this.lastGhost = -9; this.lastBoom = -9; this.gapFor = -1;
      this.maxParts = 700; this.lite = false; this.frameAvg = 0.016; this.lastQ = 0; this.hudT = 0; this.idleDone = true;
      this.playing = false; this.lastPtr = 0; this.clsSet = new Set();
      this.mode = "GROOVE";
    }

    syncSettings() {
      const s = this.app.settings;
      this.textOn = s.ovText !== false;
      this.host.classList.toggle("ov-notext", !this.textOn);
      this.L = clamp((Number(s.ovLevel) || 5) / 5, 0.2, 1);
      this.shakeOn = s.ovShake !== false && !this.reduced;
      this.strobeOn = !!s.ovStrobe && !this.reduced;
    }

    setActive(on) {
      on = !!on;
      if (on === this.active) return;
      this.active = on;
      if (on) {
        this.resetState();
        this.syncSettings();
        this.applyAnalyser();
        this.ticker.classList.remove("is-hidden");
      } else {
        this.cleanup();
      }
    }

    applyAnalyser() {
      const an = this.app._analyser;
      if (!an) return;
      if (an.fftSize !== 2048) an.fftSize = 2048;
      an.smoothingTimeConstant = 0.55;
      this.fq = new Uint8Array(an.frequencyBinCount);
      this.wv = new Uint8Array(an.fftSize);
      this.prevFq = new Uint8Array(an.frequencyBinCount);
      this.analyserRef = an;
    }

    cleanup() {
      const an = this.app._analyser;
      if (an) { an.fftSize = 512; an.smoothingTimeConstant = 0.78; }
      this.analyserRef = null;
      this.idle(true);
      this.clearClasses();
      this.host.classList.remove("ov-lite");
      this.viewport.classList.remove("ov-glitching");
      if (this.disp) this.disp.setAttribute("scale", "0");
      this.parts.length = 0; this.rings.length = 0; this.held.clear(); this.timers.length = 0;
      if (this.fxLineEl) this.fxLineEl.classList.remove(this.fxName, "ov-chorus");
      this.fxLineEl = null;
      if (this.bg) this.bg.clearRect(0, 0, this.bgCanvas.width, this.bgCanvas.height);
      this.host.style.setProperty("--energy", "0");
    }

    bindPointer() {
      const toCanvas = (e) => {
        const hr = this.host.getBoundingClientRect();
        return [((e.clientX - hr.left) * this.W) / Math.max(1, hr.width), ((e.clientY - hr.top) * this.H) / Math.max(1, hr.height)];
      };
      this.host.addEventListener("pointermove", (e) => {
        if (!this.active || !this.playing || !this.W) return;
        if (e.target.closest && e.target.closest(".settings-popover,button")) return;
        const t = performance.now();
        if (t - this.lastPtr < 26) return;
        this.lastPtr = t;
        const [x, y] = toCanvas(e);
        this.burst(x, y, 2, this.hue + rnd(80), 90, 0.7);
      });
      this.host.addEventListener("pointerdown", (e) => {
        if (!this.active || !this.playing || !this.W) return;
        if (e.target.closest && e.target.closest(".settings-popover,button,.lyric-line,.word-span,input,select,textarea")) return;
        const [x, y] = toCanvas(e);
        this.explode(x, y, rnd(360));
        this.burst(x, y, 30, rnd(360), 420, 1.2);
        this.shake = Math.min(2, this.shake + 0.4);
      });
    }

    // ------------------------------------------------------------ helpers
    col(off, s = 95, l = 60, a = 1) { return hsla(this.hue + off, s, l, a); }

    wave(x) {
      if (this.wv) return (this.wv[Math.min(this.wv.length - 1, Math.floor(x * (this.wv.length - 1)))] - 128) / 128;
      return Math.sin(x * 18 + this.now * 3) * 0.3 * (0.4 + this.f.bass) + Math.sin(x * 7 - this.now * 2) * 0.2;
    }

    glyphs() { return this.glyphPool; }

    later(delay, fn) { this.timers.push({ at: this.now + delay, fn }); }

    room(n = 1) { return this.parts.length + n < this.maxParts; }

    cls(name, secs) {
      this.host.classList.add(name);
      this.clsSet.add(name);
      this.later(secs, () => { this.host.classList.remove(name); this.clsSet.delete(name); });
    }

    clearClasses() {
      this.clsSet.forEach((n) => this.host.classList.remove(n));
      this.clsSet.clear();
    }

    canFlash() {
      const gap = this.strobeOn ? 0.12 : 0.34;
      return !this.reduced && this.now - this.lastFlash >= gap;
    }

    flash(color, a) {
      if (!this.canFlash()) return false;
      this.lastFlash = this.now;
      const el = this.flashEl;
      el.style.transition = "none";
      el.style.background = color;
      el.style.opacity = String(this.strobeOn ? a : Math.min(a, 0.45));
      void el.offsetWidth;
      el.style.transition = "opacity 0.28s ease-out";
      el.style.opacity = "0";
      return true;
    }

    glitch(dur) {
      if (this.reduced) return;
      this.glitchT = Math.max(this.glitchT, dur);
      this.viewport.classList.add("ov-glitching");
    }

    showBanner(kind, text) {
      if (!this.textOn) return;
      if (this.now - this.lastBanner < 1.3) return;
      this.lastBanner = this.now;
      const txt = text || pick(BANNERS[kind] || BANNERS.hype);
      const el = this.bannerEl;
      el.textContent = txt;
      el.dataset.size = txt.length > 14 ? "s" : "l";
      el.style.top = `${rnd(5, 28)}%`;
      el.style.left = `${rnd(28, 72)}%`;
      el.style.setProperty("--rot", `${rnd(-10, 10).toFixed(1)}deg`);
      el.style.setProperty("--bh", String(Math.round(rnd(360))));
      el.classList.remove("go");
      void el.offsetWidth;
      el.classList.add("go");
    }

    emojiFor(text) {
      const hit = KEYWORD_EMOJI.find(([re]) => re.test(text));
      return hit ? pick(hit[1]) : pick(GENERIC_EMOJI);
    }

    // ------------------------------------------------------------ analysis
    analyze(now, dt) {
      const an = this.app._analyser, f = this.f;
      let raw;
      if (an && this.fq && this.analyserRef === an) {
        an.getByteFrequencyData(this.fq);
        an.getByteTimeDomainData(this.wv);
        const sr = (this.app._audioCtx && this.app._audioCtx.sampleRate) || 44100;
        const binHz = sr / an.fftSize, n = this.fq.length, fq = this.fq;
        const band = (a, b) => {
          const i0 = Math.max(1, Math.floor(a / binHz));
          const i1 = Math.min(n - 1, Math.max(i0 + 1, Math.ceil(b / binHz)));
          let s = 0;
          for (let i = i0; i < i1; i++) s += fq[i];
          return s / (i1 - i0) / 255;
        };
        raw = { sub: band(20, 60), bass: band(60, 160), lowmid: band(160, 500), mid: band(500, 2000), highmid: band(2000, 6000), treble: band(6000, 14000) };
        let sq = 0;
        for (let i = 0; i < this.wv.length; i += 2) { const v = (this.wv[i] - 128) / 128; sq += v * v; }
        raw.rms = Math.sqrt(sq / (this.wv.length / 2)) * 2.2;
        const nTop = Math.max(8, Math.min(n - 1, Math.floor(8000 / binHz)));
        let num = 0, den = 0, flux = 0;
        for (let i = 1; i < nTop; i++) {
          const v = fq[i]; num += i * v; den += v;
          const d = v - this.prevFq[i]; if (d > 0) flux += d;
        }
        raw.centroid = den > 0 ? num / den / nTop : 0.1;
        raw.flux = (flux / (nTop * 255)) * 6;
        this.prevFq.set(fq);
        // log-spaced bars with peak-hold
        for (let i = 0; i < NB; i++) {
          const f0 = 35 * Math.pow(14000 / 35, i / NB), f1 = 35 * Math.pow(14000 / 35, (i + 1) / NB);
          const i0 = Math.min(n - 1, Math.floor(f0 / binHz)), i1 = Math.min(n - 1, Math.max(i0, Math.floor(f1 / binHz)));
          let m = 0;
          for (let k = i0; k <= i1; k++) if (fq[k] > m) m = fq[k];
          const v = Math.pow(m / 255, 1.6);
          this.bar[i] = Math.max(v, this.bar[i] * Math.exp(-dt * 7));
        }
      } else {
        // no analyser (Web Audio blocked): simulate a 124 bpm groove so the style still lives
        const ph = (now * 124) / 60, kick = Math.exp(-(ph % 1) * 6), hat = Math.exp(-((ph + 0.5) % 1) * 10);
        raw = {
          sub: 0.2 + 0.6 * kick, bass: 0.25 + 0.7 * kick, lowmid: 0.3 + 0.1 * Math.sin(now * 1.7),
          mid: 0.35 + 0.2 * Math.sin(now * 2.3), highmid: 0.2 + 0.3 * hat, treble: 0.15 + 0.3 * hat,
          rms: 0.3 + 0.25 * kick, centroid: 0.2 + 0.1 * Math.sin(now * 0.3), flux: hat * 0.5
        };
        for (let i = 0; i < NB; i++) {
          const v = (0.5 * kick * (1 - i / NB) + 0.3 * Math.abs(Math.sin(now * 3 + i * 0.4)) * (1 - (i / NB) * 0.6)) * 0.9;
          this.bar[i] = Math.max(v, this.bar[i] * Math.exp(-dt * 7));
        }
      }
      const decay = Math.exp(-dt * 5);
      f.sub = Math.max(raw.sub, f.sub * decay);
      f.bass = Math.max(raw.bass, f.bass * decay);
      f.lowmid = Math.max(raw.lowmid, f.lowmid * decay);
      f.mid = Math.max(raw.mid, f.mid * decay);
      f.highmid = Math.max(raw.highmid, f.highmid * decay);
      f.treble = Math.max(raw.treble, f.treble * decay);
      f.rms = ema(f.rms, raw.rms, 0.05, dt);
      f.centroid = ema(f.centroid, raw.centroid, 0.1, dt);
      f.flux = raw.flux;
      this.rawBass = raw.bass;
    }

    detect(now, dt) {
      const f = this.f;
      // slow "character of the music" (used to weight scenes): bassy / bright / energetic
      this.ch.bass = ema(this.ch.bass, f.bass, 3, dt);
      this.ch.bright = ema(this.ch.bright, f.centroid, 3, dt);
      this.ch.energy = ema(this.ch.energy, f.rms, 3, dt);
      this.bAvg = ema(this.bAvg, f.bass, 0.7, dt);
      this.fAvg = ema(this.fAvg, f.flux, 0.7, dt);
      this.rmsS = ema(this.rmsS, f.rms, 0.12, dt);
      this.rmsL = ema(this.rmsL, f.rms, 3.5, dt);
      this.cS = ema(this.cS, f.centroid, 0.5, dt);
      this.cL = ema(this.cL, f.centroid, 3, dt);

      // --- kick / beat
      // valley tracker: drops to the raw level at once, creeps back up slowly,
      // so a kick = a clear rise above the last valley (works for long sub-bass too)
      this.bLow = Math.min(this.rawBass, (this.bLow === undefined ? this.rawBass : this.bLow) + dt * 0.6);
      const rising = this.rawBass > this.prevBass + 0.004;
      if (rising && this.rawBass > 0.22 && this.rawBass - this.bLow > 0.1 + this.bAvg * 0.12 && now - this.lastBeat > 0.22) {
        this.bLow = this.rawBass * 0.9;
        this.pushIbi(now - this.lastBeat);
        this.lastBeat = now;
        this.onBeat(false);
      } else if (this.bpm && this.bpmConf > 0.35 && f.rms > 0.05) {
        const period = 60 / this.bpm;
        if (now - this.lastBeat > period * 1.2 && now - this.lastVirtual > period * 0.9) {
          this.lastVirtual = now;
          this.onBeat(true);
        }
      }
      this.prevBass = this.rawBass;
      if (this.bpmTarget) this.bpm = this.bpm ? lerp(this.bpm, this.bpmTarget, 0.05) : this.bpmTarget;

      // --- snare / hats / any onset
      if (f.flux > this.fAvg * 1.7 + 0.03 && now - this.lastHit > 0.15) {
        this.lastHit = now;
        this.onHit();
      }

      // --- build-up / breakdown / drop
      if (this.rmsS < this.rmsL * 0.62) this.quietT += dt; else this.quietT = Math.max(0, this.quietT - dt * 2);
      this.calm = this.quietT > 0.8;
      const risingBright = this.cS - this.cL > 0.025;
      const wasRiser = this.riser > 0.5;
      this.riser = ema(this.riser, (this.calm || this.quietT > 0.4) && risingBright ? 1 : 0, 0.4, dt);
      if (!wasRiser && this.riser > 0.5 && now - this.lastDrop > 4) this.showBanner("build");
      const warm = now - this.trackT0 > 4;
      if (warm && this.quietT > 1.2 && this.rmsS > this.rmsL * 1.45 && f.bass > 0.45 && now - this.lastDrop > 6) {
        this.onDrop();
      } else if (warm && f.bass > 0.85 && this.bAvg < 0.35 && now - this.lastDrop > 10) {
        this.onDrop();
      }
      if (this.calm && this.quietT > 2.5 && now - this.lastBanner > 6) this.showBanner("pause");
    }

    pushIbi(ibi) {
      if (ibi < 0.28 || ibi > 1.3) return;
      this.ibis.push(ibi);
      if (this.ibis.length > 24) this.ibis.shift();
      if (this.ibis.length < 6) return;
      const bins = new Map();
      for (const v of this.ibis) {
        let b = 60 / v;
        while (b < 75) b *= 2;
        while (b > 170) b /= 2;
        const k = Math.round(b / 2) * 2;
        bins.set(k, (bins.get(k) || 0) + 1);
      }
      let best = 0, bk = 0;
      bins.forEach((n, k) => {
        const s = n + (bins.get(k - 2) || 0) * 0.5 + (bins.get(k + 2) || 0) * 0.5;
        if (s > best) { best = s; bk = k; }
      });
      this.bpmTarget = bk;
      this.bpmConf = best / this.ibis.length;
    }

    // ------------------------------------------------------------ musical events
    onBeat(virtual) {
      this.pulse = 1;
      this.beatN++;
      this.sceneBeats--;
      this.spawnRing(virtual ? 0.6 : 1);
      if (!virtual) this.shake = Math.min(1.6, this.shake + (0.25 + this.f.bass * 0.6) * (0.5 + this.L * 0.5));
      if (this.beatN % 4 === 0) this.onBar();
      if (this.beatN % 16 === 0 && Math.random() < 0.5 * (0.5 + this.L)) this.showBanner("hype");
      if (this.sceneBeats <= 0 && this.beatN % 4 === 0) this.newScene();   // swap on the downbeat of a bar
      if (!virtual && this.chorusK > 0.5 && Math.random() < 0.5) this.cannon(Math.random() < 0.5 ? -1 : 1, 0.5);
    }

    onBar() {
      const L = this.L, hype = 1 + this.chorusK * 0.6;
      if (Math.random() < 0.35 * hype) this.laserChange();
      if (Math.random() < 0.3 * hype) this.hueBoost += rnd(30, 120);
      if (Math.random() < 0.28 * hype * (0.4 + L)) this.emoji();
      if (Math.random() < 0.2 * hype * L) this.cannon(Math.random() < 0.5 ? -1 : 1, 0.6);
      if (Math.random() < 0.25 * L) this.flash(this.col(rnd(360), 100, 70), 0.35);
      if (Math.random() < 0.12 * hype * L) this.glitch(0.25);
    }

    onHit() {
      const L = this.L;
      if (this.now - this.lastFirework > (this.finale ? 0.5 : 1.6) / (0.4 + L) &&
        (this.f.highmid > 0.3 || this.chorusK > 0.5) && Math.random() < 0.5) {
        this.lastFirework = this.now;
        this.firework();
      }
      if (this.W && Math.random() < 0.4 * L && this.room(8)) {
        this.burst(rnd(this.W), rnd(this.H * 0.2, this.H * 0.9), 6, this.hue + rnd(120), 160, 0.8);
      }
    }

    onDrop() {
      this.lastDrop = this.now;
      this.dropK = 1;
      this.shake = 2;
      this.hueBoost += rnd(70, 180);
      this.newScene();
      this.laserChange();
      this.cannon(-1, 1.3); this.cannon(1, 1.3);
      this.flash("#ffffff", 0.7);
      this.showBanner("drop");
      this.glitch(0.4);
      for (let k = 0; k < 6; k++) this.later(0.12 * k, () => this.firework());
      for (let k = 0; k < 3; k++) this.later(0.15 * k, () => this.spawnRing(1.6));
    }

    onChorusStart() {
      this.showBanner("chorus");
      this.cannon(-1, 1); this.cannon(1, 1);
      this.flash(this.col(40, 100, 75), 0.4);
      this.laserChange();
      this.hueBoost += rnd(60, 140);
      if (Math.random() < 0.6) this.newScene();
    }

    onTrack(tr) {
      this.bpm = 0; this.bpmTarget = 0; this.bpmConf = 0; this.ibis = []; this.trackT0 = this.now;
      this.rmsL = 0.1; this.quietT = 0; this.finale = false; this.chorusK = 0;
      const title = tr && tr.title ? String(tr.title) : "";
      const artist = tr && tr.artist ? String(tr.artist) : "";
      this.seedHue = hashStr(`${artist}|${title}`) % 360;
      this.hue = this.seedHue;
      const base = `★ ${artist || "KARAOKE"} ★ ${title || "PARTY"} ★ MENTAL OVERLOAD `;
      const half = base.repeat(3);
      this.tickerInner.textContent = half + half;
      this.tickerInner.style.animationDuration = `${Math.max(14, Math.round(base.length * 0.55))}s`;
      if (title) {
        this.lastBanner = -9;
        this.showBanner("now", title.toUpperCase().slice(0, 30));
      }
    }

    // ------------------------------------------------------------ scenes
    sceneWeight(n) {
      const c = this.ch, bpm = this.bpm || 110;
      const bass = clamp((c.bass - 0.35) / 0.4, 0, 1), bright = clamp((c.bright - 0.12) / 0.2, 0, 1);
      const calm = this.calm ? 1 : clamp(1 - c.energy * 2.2, 0, 1);
      const fast = clamp((bpm - 110) / 50, 0, 1), slow = clamp((105 - bpm) / 30, 0, 1), cho = this.chorusK;
      switch (n) {
        case "tunnel": return 1 + 2 * bass + fast;
        case "floor": return 1 + 1.5 * bass + (bpm > 105 && bpm < 135 ? 1 : 0);
        case "sunburst": return 1 + 2.5 * cho + 0.5 * bass;
        case "kaleido": return 1 + 2 * bright + 1.5 * cho;
        case "warp": return 1 + 2 * fast + bright;
        case "ribbons": return 1 + 2 * calm + 0.5 * slow;
        case "plasma": return 1 + 2 * calm + slow;
        case "rain": return 1 + 1.5 * bright + fast;
        case "spiro": return 1 + calm + bright;
        case "city": return 1 + 1.5 * calm + 1.5 * slow;
        case "hex": return 1 + 1.5 * bass + 0.5 * cho;
        case "orbit": return 1 + bass + calm;
        default: return 1;
      }
    }

    pickWeighted(pool) {
      if (!pool.length) return pick(SCENES);
      const w = pool.map((n) => this.sceneWeight(n));
      let r = Math.random() * w.reduce((x, y) => x + y, 0);
      for (let i = 0; i < pool.length; i++) { r -= w[i]; if (r <= 0) return pool[i]; }
      return pool[pool.length - 1];
    }

    newScene(force) {
      const prev = this.sc && this.sc.name;
      let pool = SCENES.filter((n) => n !== prev && !(this.sc2 && n === this.sc2.name));
      if (this.calm) pool = pool.filter((n) => CALM_SCENES.includes(n));
      const name = force && SCENES.includes(force) ? force : this.pickWeighted(pool);
      this.sc = { name, ...sceneParams(name) };
      const rest = pool.filter((n) => n !== name);
      if (rest.length && Math.random() < 0.45 * this.L) {
        const other = this.pickWeighted(rest);
        this.sc2 = { name: other, alpha: rnd(0.35, 0.6), ...sceneParams(other) };
      } else {
        this.sc2 = null;
      }
      this.sceneBeats = rint(6, 22);
      this.sceneT0 = this.now;
    }

    laserChange() {
      this.laser = {
        mode: pick(["fan", "cross", "curtain", "spin", "scissor", "focus", "focus", "focus"]),
        n: rint(3, 9), speed: rnd(0.4, 1.6) * (Math.random() < 0.5 ? 1 : -1),
        width: rnd(1.5, 4), hueStep: rnd(10, 60)
      };
    }

    spawnRing(power = 1, x, y) {
      if (this.rings.length > 14) this.rings.shift();
      this.rings.push({ r: 0, v: rnd(0.5, 0.9) * power, hue: rnd(360), w: rnd(2, 8) * power, life: 1, sq: Math.random() < 0.25, cx: x, cy: y });
    }

    drawEdges(c, w, h, now) {
      const nb = 64, bw = w / nb;
      for (let i = 0; i < nb; i++) {
        const v = this.bar[Math.floor((i * NB) / nb)];
        const bh = Math.pow(v, 1.3) * h * 0.16;
        c.fillStyle = this.col(i * 5 + now * 20, 95, 60, 0.55);
        c.fillRect(i * bw + bw * 0.12, h - bh, bw * 0.76, bh);
        c.fillRect(i * bw + bw * 0.12, 0, bw * 0.76, bh * 0.6);
      }
    }

    drawRings(c, w, h, dt) {
      const cx = w / 2, cy = h / 2, m = Math.min(w, h);
      for (let i = this.rings.length - 1; i >= 0; i--) {
        const r = this.rings[i];
        r.r += m * 0.9 * r.v * dt;
        r.life -= dt * 0.8;
        if (r.life <= 0) { this.rings.splice(i, 1); continue; }
        c.strokeStyle = this.col(r.hue, 100, 65, r.life * 0.7);
        c.lineWidth = r.w * this.sz * r.life;
        const rx = r.cx === undefined ? cx : r.cx, ry = r.cy === undefined ? cy : r.cy;
        c.beginPath();
        if (r.sq) c.rect(rx - r.r, ry - r.r, r.r * 2, r.r * 2); else c.arc(rx, ry, r.r, 0, TAU);
        c.stroke();
      }
    }

    drawLasers(c, w, h, now) {
      const Lz = this.laser;
      if (!Lz) return;
      const inten = clamp(0.18 + this.f.rms * 1.6 + this.pulse * 0.4, 0, 1) * (this.calm ? 0.5 : 1);
      const len = Math.hypot(w, h) * 1.2;
      const ph = now * Lz.speed * (this.bpm ? this.bpm / 120 : 1);
      const beam = (x, y, ang, i) => {
        const ex = x + Math.cos(ang) * len, ey = y + Math.sin(ang) * len;
        c.strokeStyle = this.col(i * Lz.hueStep, 100, 65, 0.1 * inten);
        c.lineWidth = Lz.width * 6 * this.sz;
        c.beginPath(); c.moveTo(x, y); c.lineTo(ex, ey); c.stroke();
        c.strokeStyle = this.col(i * Lz.hueStep + 20, 100, 85, 0.75 * inten);
        c.lineWidth = Lz.width * this.sz;
        c.stroke();
      };
      const n = Lz.n;
      switch (Lz.mode) {
        case "fan":
          for (let i = 0; i < n; i++) beam(w * ((i + 0.5) / n), h, -Math.PI / 2 + Math.sin(ph + i * 0.7) * 0.9 + (i - (n - 1) / 2) * 0.12, i);
          break;
        case "cross":
          for (let i = 0; i < n; i++) {
            const left = !(i & 1), s = Math.sin(ph + i) * 0.5 + 0.5;
            beam(left ? 0 : w, 0, left ? 0.2 + s * 1.2 : Math.PI - 0.2 - s * 1.2, i);
          }
          break;
        case "curtain":
          for (let i = 0; i < n * 2; i++) beam(w * ((i + 0.5) / (n * 2)), 0, Math.PI / 2 + Math.sin(ph + i * 0.4) * 0.35, i);
          break;
        case "spin":
          for (let i = 0; i < n; i++) beam(w / 2, h / 2, ph + (i / n) * TAU, i);
          break;
        case "focus": {
          // every beam aims at the word that is being sung right now
          const F = this.focus;
          if (!F) { for (let i = 0; i < n; i++) beam(w * ((i + 0.5) / n), h, -Math.PI / 2 + Math.sin(ph + i * 0.7) * 0.9, i); break; }
          const org = [[0, h], [w, h], [0, 0], [w, 0], [w / 2, h], [w / 2, 0]];
          const m = Math.min(Math.max(3, n), org.length);
          for (let i = 0; i < m; i++) beam(org[i][0], org[i][1], Math.atan2(F.y - org[i][1], F.x - org[i][0]) + Math.sin(ph * 2 + i) * 0.03, i);
          break;
        }
        default: {
          const s = Math.sin(ph) * 0.5 + 0.5;
          for (let i = 0; i < n; i++) {
            beam(0, h, -0.2 - s * 1.1 - i * 0.06, i);
            beam(w, h, -Math.PI + 0.2 + s * 1.1 + i * 0.06, i + 3);
          }
        }
      }
    }

    drawBackground(dt, now) {
      const c = this.bg, w = this.W, h = this.H;
      c.globalAlpha = 1; c.lineCap = "butt"; c.lineJoin = "miter"; c.textAlign = "start";
      const S = this.sc;
      // Full clear every frame: additive ("lighter") drawing on top of a fading canvas
      // never drains (8-bit alpha rounding + steady-state sum) and washes out to white.
      c.globalCompositeOperation = "source-over";
      c.clearRect(0, 0, w, h);
      c.globalCompositeOperation = "lighter";
      if (S) {
        if (S.name === "city") c.globalCompositeOperation = "source-over";
        SCENE_DRAW[S.name].call(this, c, w, h, now, dt, S);
        c.globalCompositeOperation = "lighter";
      }
      if (this.sc2) {
        c.globalAlpha = this.sc2.alpha;
        SCENE_DRAW[this.sc2.name].call(this, c, w, h, now + 7, dt, this.sc2);
        c.globalAlpha = 1;
        c.globalCompositeOperation = "lighter";
      }
      const F = this.focus;
      if (F) {
        F.life -= dt * (this.held.size ? 0.2 : 1.4);
        if (F.life <= 0) this.focus = null;
        else {
          // sized by the pane (not the window height) and kept dim: it sits right behind the text
          const r = Math.min(w, h) * (0.1 + 0.1 * F.power) * (0.7 + 0.3 * F.life) * (1 + this.pulse * 0.15);
          const g = c.createRadialGradient(F.x, F.y, 0, F.x, F.y, r);
          g.addColorStop(0, this.col(F.hue - this.hue, 100, 58, 0.32 * F.life));
          g.addColorStop(1, this.col(F.hue - this.hue, 100, 50, 0));
          c.fillStyle = g; c.fillRect(F.x - r, F.y - r, r * 2, r * 2);
        }
      }
      this.drawRings(c, w, h, dt);
      this.drawLasers(c, w, h, now);
      this.drawEdges(c, w, h, now);
      c.globalCompositeOperation = "source-over";
    }

    // ------------------------------------------------------------ particles
    burst(x, y, n, hue, speed, size = 1) {
      const sz = this.sz;
      n = Math.round(n * this.q);
      for (let i = 0; i < n && this.room(); i++) {
        const a = rnd(TAU), sp = rnd(0.25, 1) * speed * sz;
        this.parts.push({
          k: "spark", x, y, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp - 40 * sz, g: 260 * sz,
          life: rnd(0.45, 1), max: 1, r: rnd(1.5, 3.5) * sz * size, hue: hue + rnd(-25, 25)
        });
      }
    }

    cannon(side, power = 1) {
      const sz = this.sz;
      const n = Math.round(46 * power * this.q * (0.5 + this.L));
      const x = side < 0 ? 0 : this.W, y = this.H;
      for (let i = 0; i < n && this.room(); i++) {
        let ang = rnd(-1.4, -0.6);
        if (side > 0) ang = Math.PI - ang;
        const sp = rnd(500, 1100) * sz;
        this.parts.push({
          k: "conf", x, y, vx: Math.cos(ang) * sp, vy: Math.sin(ang) * sp, rot: rnd(TAU), vr: rnd(-9, 9),
          flip: rnd(TAU), vf: rnd(4, 12), w: rnd(6, 14) * sz, h: rnd(4, 9) * sz, hue: rnd(360), life: rnd(2.5, 4.5)
        });
      }
    }

    confettiRain(n) {
      const sz = this.sz;
      n = Math.round(n * this.q);
      for (let i = 0; i < n && this.room(); i++) {
        this.parts.push({
          k: "conf", x: rnd(this.W), y: -10, vx: rnd(-60, 60) * sz, vy: rnd(80, 220) * sz, rot: rnd(TAU), vr: rnd(-6, 6),
          flip: rnd(TAU), vf: rnd(4, 10), w: rnd(6, 12) * sz, h: rnd(4, 8) * sz, hue: rnd(360), life: rnd(3, 5)
        });
      }
    }

    confettiStorm(secs) {
      for (let k = 0; k < secs * 5; k++) this.later(k / 5, () => this.confettiRain(Math.round(14 * (0.5 + this.L))));
    }

    emoji(text) {
      if (!this.W || !this.room()) return;
      const sz = this.sz;
      this.parts.push({
        k: "emoji", ch: this.emojiFor(text || ""), x: rnd(this.W * 0.05, this.W * 0.95), y: this.H + 40 * sz,
        vy: -rnd(70, 170) * sz, ph: rnd(TAU), sw: rnd(20, 60) * sz, size: rnd(34, 84) * sz, life: rnd(2.4, 4), max: 4
      });
    }

    emojiRain(secs) {
      for (let k = 0; k < secs * 6; k++) this.later(k / 6, () => this.emoji());
    }

    firework() {
      if (!this.W || !this.room(2)) return;
      const sz = this.sz;
      this.parts.push({
        k: "rocket", x: rnd(this.W * 0.1, this.W * 0.9), y: this.H, vx: rnd(-40, 40) * sz, vy: -rnd(520, 820) * sz,
        life: 2, hue: rnd(360), tr: 0
      });
    }

    ghost(text, x, y, power) {
      if (!this.room()) return;
      this.lastGhost = this.now;
      this.parts.push({ k: "text", ch: text.toUpperCase().slice(0, 14), x, y, size: clamp(this.H * 0.09 * power, 36, 190),
        life: 0.9, max: 0.9, hue: this.hue + rnd(-30, 30) });
    }

    salvo(n) { for (let k = 0; k < n; k++) this.later(k * 0.22, () => this.firework()); }

    explode(x, y, hue) {
      const type = pick(["peony", "ring", "heart", "star", "willow", "double"]);
      const n = Math.round((type === "ring" || type === "heart" || type === "star" ? 46 : 70) * this.q * (0.5 + this.L * 0.5));
      const sz = this.sz;
      for (let i = 0; i < n && this.room(); i++) {
        const a = (i / n) * TAU;
        let vx, vy, sp = (160 + rnd(0, 60)) * sz, g = 70 * sz;
        if (type === "peony") {
          const a2 = rnd(TAU); sp = rnd(60, 300) * sz; vx = Math.cos(a2) * sp; vy = Math.sin(a2) * sp;
        } else if (type === "ring" || type === "double") {
          const k = type === "double" && i % 2 ? 0.55 : 1;
          vx = Math.cos(a) * sp * k; vy = Math.sin(a) * sp * k;
        } else if (type === "heart") {
          vx = 16 * Math.pow(Math.sin(a), 3) * 10 * sz;
          vy = -(13 * Math.cos(a) - 5 * Math.cos(2 * a) - 2 * Math.cos(3 * a) - Math.cos(4 * a)) * 10 * sz;
        } else if (type === "star") {
          const k = 0.65 + 0.35 * Math.cos(5 * a);
          vx = Math.cos(a) * sp * k * 1.2; vy = Math.sin(a) * sp * k * 1.2;
        } else {
          sp = rnd(80, 200) * sz; g = 160 * sz; vx = Math.cos(a) * sp; vy = Math.sin(a) * sp;
        }
        this.parts.push({
          k: "spark", x, y, vx, vy, g, life: rnd(0.9, 1.6), max: 1.6, r: rnd(1.5, 3) * sz,
          hue: hue + (type === "double" && i % 2 ? 150 : 0) + rnd(-12, 12), trail: true
        });
      }
      this.shake = Math.min(2, this.shake + 0.15);
      this.spawnRing(0.5);
    }

    updateParticles(dt) {
      const fg = this.fg, sz = this.sz, now = this.now;
      fg.clearRect(0, 0, this.W, this.H);
      fg.textAlign = "center"; fg.textBaseline = "middle";
      const arr = this.parts;
      let j = 0;
      for (let i = 0; i < arr.length; i++) {
        const p = arr[i];
        p.life -= dt;
        if (p.life <= 0) continue;
        if (p.k === "conf") {
          p.vy += 520 * sz * dt; p.vx *= Math.exp(-dt * 0.8); p.vy *= Math.exp(-dt * 0.9);
          p.x += p.vx * dt; p.y += p.vy * dt; p.rot += p.vr * dt; p.flip += p.vf * dt;
          if (p.y > this.H + 30) continue;
          fg.globalCompositeOperation = "source-over";
          fg.save(); fg.translate(p.x, p.y); fg.rotate(p.rot); fg.scale(1, Math.cos(p.flip));
          fg.fillStyle = hsla(p.hue, 95, 60, Math.min(1, p.life));
          fg.fillRect(-p.w / 2, -p.h / 2, p.w, p.h);
          fg.restore();
        } else if (p.k === "spark") {
          p.vy += p.g * dt; p.vx *= Math.exp(-dt * 0.6);
          p.x += p.vx * dt; p.y += p.vy * dt;
          const a = clamp(p.life / p.max, 0, 1);
          fg.globalCompositeOperation = "lighter";
          fg.strokeStyle = hsla(p.hue, 100, 70, a);
          fg.lineWidth = Math.max(0.5, p.r * (p.trail ? 1 : 1.6) * a + 0.4);
          fg.lineCap = "round";
          fg.beginPath(); fg.moveTo(p.x - p.vx * 0.03, p.y - p.vy * 0.03); fg.lineTo(p.x, p.y); fg.stroke();
        } else if (p.k === "rocket") {
          p.vy += 180 * sz * dt; p.x += p.vx * dt; p.y += p.vy * dt;
          p.tr += dt;
          if (p.tr > 0.02 && this.room()) {
            p.tr = 0;
            this.parts.push({ k: "spark", x: p.x, y: p.y, vx: rnd(-20, 20), vy: rnd(20, 60), g: 80 * sz, life: 0.5, max: 0.5, r: 2 * sz, hue: p.hue + 30 });
          }
          fg.globalCompositeOperation = "lighter";
          fg.fillStyle = hsla(p.hue, 100, 85, 1);
          fg.beginPath(); fg.arc(p.x, p.y, 3 * sz, 0, TAU); fg.fill();
          if (p.vy > -60 * sz || p.y < this.H * 0.12) { this.explode(p.x, p.y, p.hue); continue; }
        } else if (p.k === "text") {
          const t = 1 - p.life / p.max;
          fg.globalCompositeOperation = "lighter";
          fg.save();
          fg.translate(p.x, p.y - t * 60 * sz);
          fg.scale(1 + t * 1.6, 1 + t * 1.6);
          fg.font = `900 ${Math.round(p.size)}px Inter, "Segoe UI", sans-serif`;
          fg.lineJoin = "round";
          fg.strokeStyle = hsla(p.hue, 100, 72, (1 - t) * 0.8);
          fg.lineWidth = 3 * sz;
          fg.strokeText(p.ch, 0, 0);
          fg.fillStyle = hsla(p.hue, 100, 65, (1 - t) * 0.22);
          fg.fillText(p.ch, 0, 0);
          fg.restore();
        } else if (p.k === "emoji") {
          p.y += p.vy * dt; p.x += Math.sin(now * 2 + p.ph) * p.sw * dt;
          if (p.y < -p.size) continue;
          fg.globalCompositeOperation = "source-over";
          fg.globalAlpha = clamp(Math.min(p.life * 1.5, 1), 0, 1);
          fg.font = `${Math.round(p.size * (1 + this.pulse * 0.2))}px ${EMOJI_FONT}`;
          fg.fillText(p.ch, p.x, p.y);
          fg.globalAlpha = 1;
        }
        arr[j++] = p;
      }
      arr.length = j;
      fg.globalCompositeOperation = "source-over";
    }

    // ------------------------------------------------------------ lyrics hooks
    analyzeLines(lines) {
      const counts = new Map();
      const norm = (l) => l.words.concat(l.bgWords).map((w) => w.element.textContent).join(" ").toLowerCase().replace(/[^\p{L}\p{N}]+/gu, "");
      lines.forEach((l) => {
        l._ovNorm = norm(l);
        if (l._ovNorm.length >= 8) counts.set(l._ovNorm, (counts.get(l._ovNorm) || 0) + 1);
      });
      const norms = lines.map((l) => l._ovNorm);
      const repeated = norms.map((n) => n.length >= 8 && counts.get(n) >= 2);
      // a chorus comes back as a *sequence* (this line and its neighbour repeat together),
      // or is one hook line that is sung three or more times
      const comesBack = (i) => norms.some((n, j) => j !== i && n === norms[i] &&
        ((i + 1 < norms.length && j + 1 < norms.length && repeated[i + 1] && norms[i + 1] === norms[j + 1]) ||
         (i > 0 && j > 0 && repeated[i - 1] && norms[i - 1] === norms[j - 1])));
      lines.forEach((l, i) => {
        const isChorus = repeated[i] && (comesBack(i) || counts.get(norms[i]) >= 3);
        const dur = Math.max(0.2, l.endTime - l.startTime);
        const all = l.words.concat(l.bgWords);
        l._ov = { chorus: !!isChorus, wps: all.length / dur, text: all.map((w) => w.element.textContent).join(" ") };
        all.forEach((w, i) => {
          w.element.style.setProperty("--wi", String(i));
          w.element.classList.toggle("ov-held", w.end - w.start > 0.85);
          w._ovLast = i === l.words.length - 1;
          w._ovChorus = l._ov.chorus;
        });
      });
      this.analyzed = lines;
      this.gapFor = -1; this.lastPrimary = -2; this.lastChorus = false; this.chorusK = 0;
      this.focus = null; this.held.clear();
    }

    pickLineFx(line) {
      const o = line._ov, bpm = this.bpm || 110;
      let pool;
      if (o.chorus) pool = ["slam", "pop", "bounce", "jelly", "wave"];
      else if (o.wps > 3 || bpm > 145) pool = ["shake", "bounce", "jelly", "wobble", "pop"];
      else if (o.wps < 1.4 || bpm < 95) pool = ["drift", "neon", "wave", "flip"];
      else pool = LINE_FX;
      pool = pool.filter((n) => !this.lastLineFx.includes(`ovfx-${n}`));
      if (!pool.length) pool = LINE_FX;
      return `ovfx-${pick(pool)}`;
    }

    onLayout(lines, primary, secondary, active, finished) {
      if (!this.active) return;
      if (this.analyzed !== lines) this.analyzeLines(lines);
      const line = lines[primary];
      if (!line || !line._ov) {
        if (this.fxLineEl) this.fxLineEl.classList.remove(this.fxName, "ov-chorus");
        this.fxLineEl = null; this.lastChorus = false;
        return;
      }
      if (this.fxLineEl !== line.element) {        // a new line: pick its effect from its own properties
        if (this.fxLineEl) this.fxLineEl.classList.remove(this.fxName, "ov-chorus");
        const name = this.pickLineFx(line);
        this.lastLineFx.push(name);
        if (this.lastLineFx.length > 3) this.lastLineFx.shift();
        this.fxName = name;
        this.fxLineEl = line.element;
        line.element.classList.add(name);
      }
      const chorus = line._ov.chorus;
      line.element.classList.toggle("ov-chorus", chorus);
      this.glyphPool = Array.from(line._ov.text.replace(/\s+/g, "")).slice(0, 40).concat(["♪", "♫", "★", "ｱ", "ｲ", "0", "1"]);
      if (primary !== this.lastPrimary) {
        this.lastPrimary = primary;
        if (chorus && !this.lastChorus) this.onChorusStart();
        else if (!chorus && this.lastChorus) this.onChorusEnd();
        this.lastChorus = chorus;
        if (this.playing && !finished) {
          const kw = KEYWORD_EMOJI.some(([re]) => re.test(line._ov.text));
          if ((kw || Math.random() < 0.3 * this.L) && this.now - this.lastEmoji > 1.2) {
            this.lastEmoji = this.now;
            const n = kw ? rint(1, 3) : 1;
            for (let i = 0; i < n; i++) this.later(i * 0.18, () => this.emoji(line._ov.text));
          }
          if (line.voice === "all") { this.cannon(-1, 0.5); this.cannon(1, 0.5); }
          if (line._ov.wps > 3.2) this.glitch(0.2);
        }
      }
      // instrumental break: the line before is over and the next one is still far away
      if (finished && this.playing && this.gapFor !== primary) {
        const gap = line.startTime - this.app.audio.currentTime;
        if (gap > 3) { this.gapFor = primary; this.onGap(gap); }
      }
    }

    onChorusEnd() {
      this.hueBoost += rnd(40, 100);
      this.newScene();
      this.laserChange();
    }

    onGap(sec) {
      this.showBanner("solo");
      this.newScene(pick(["kaleido", "tunnel", "floor", "sunburst"]));
      this.laserChange();
      this.cannon(-1, 0.8); this.cannon(1, 0.8);
      this.emojiRain(Math.min(4, sec * 0.5));
      this.salvo(rint(3, 6));
      this.sceneBeats = 16;
    }

    onWordLive(word, live) {
      if (!this.active) return;
      if (!live) { this.held.delete(word); return; }
      const el = word.element, f = this.f;
      const dur = word.end - word.start;
      const text = (el.textContent || "").trim();
      const onBeat = this.now - this.lastBeat < 0.1 || this.now - this.lastVirtual < 0.1;
      // what is the music doing right now? -> choose the word effect accordingly
      const bassy = f.bass + f.sub * 0.5, bright = f.highmid + f.treble, mid = f.mid + f.lowmid * 0.5;
      let pool;
      if (word._ovLast && word._ovChorus) pool = [5, 0, 2];
      else if (dur < 0.22) pool = [4, 0, 4];
      else if (bassy > bright && bassy > mid && f.bass > 0.4) pool = onBeat ? [0, 2, 5] : [2, 5];
      else if (bright > bassy && bright > mid * 0.8) pool = [4, 1, 3];
      else if (mid > bassy) pool = [7, 6, 0];
      else pool = [0, 1, 2, 3, 5, 6, 7];
      el.dataset.fx = String(pick(pool));
      const power = clamp(0.7 + f.rms * 1.2 + (onBeat ? 0.5 : 0) + (word._ovChorus ? 0.3 : 0) + Math.min(0.4, dur * 0.3), 0.6, 2.2);
      el.style.setProperty("--pw", power.toFixed(2));
      if (!this.W || !this.playing) return;
      const r = el.getBoundingClientRect(), hr = this.hr || this.host.getBoundingClientRect();
      const x = ((r.left + r.width / 2 - hr.left) * this.W) / Math.max(1, hr.width);
      const y = ((r.top + r.height / 2 - hr.top) * this.H) / Math.max(1, hr.height);
      const bgw = el.classList.contains("bg-word");
      const hue = bgw ? this.hue + 150 : this.hue + rnd(60);
      this.focus = { x, y, power, life: 1, hue };
      this.burst(x, y, Math.round((6 + 8 * this.L) * power), hue, 240, bgw ? 0.8 : 1);
      if (onBeat) { this.spawnRing(0.5 + power * 0.3, x, y); this.shake = Math.min(2, this.shake + 0.15); }
      if (dur > 0.85) this.held.add(word);
      const big = dur > 0.85 || /[!?]/.test(text) || (word._ovLast && word._ovChorus) || (onBeat && text.length >= 7 && word._ovChorus);
      if (big && !bgw && this.now - this.lastGhost > 0.7) {
        this.ghost(text, x, y, power);
        this.shake = Math.min(2, this.shake + 0.3);
        this.spawnRing(0.8, x, y);
      }
      // end of a chorus line: fireworks go off right at the last word
      if (word._ovLast && word._ovChorus && this.now - this.lastBoom > 1) { this.lastBoom = this.now; this.explode(x, y, hue); }
      if (this.now - this.lastEmoji > 1.1 && Math.random() < 0.18 * this.L && KEYWORD_EMOJI.some(([re]) => re.test(text))) {
        this.lastEmoji = this.now;
        this.emoji(text);
      }
    }

    // ------------------------------------------------------------ per-frame
    idle(force) {
      if (this.idleDone && !force) return;
      this.idleDone = true;
      this.playing = false;
      if (this.bg) this.bg.clearRect(0, 0, this.bgCanvas.width, this.bgCanvas.height);
      if (this.fg) this.fg.clearRect(0, 0, this.fgCanvas.width, this.fgCanvas.height);
      this.parts.length = 0;
      this.held.clear();
      this.focus = null;
      this.clearClasses();
      this.timers.length = 0;
      const st = this.host.style;
      ["--energy", "--sx", "--sy", "--rot", "--zoom", "--zoomT", "--ab", "--ov-beat", "--ov-cent", "--ov-treble", "--ov-rms"].forEach((k) => st.removeProperty(k));
      this.hud.textContent = "";
    }

    frame(audioT, playing) {
      if (!this.active) return;
      const nowMs = performance.now();
      let dtRaw = this.lastMs ? (nowMs - this.lastMs) / 1000 : 0.016;
      this.lastMs = nowMs;
      if (!playing) { this.idle(); return; }
      if (dtRaw > 1) dtRaw = 0.016;               // tab was hidden / resumed
      const dt = clamp(dtRaw, 0.001, 0.1);        // animation step (capped)
      this.idleDone = false;
      this.playing = true;
      this.now += dtRaw;                          // detector clock stays real time
      const now = this.now, app = this.app;

      // adaptive quality (keeps weak machines usable)
      this.frameAvg = ema(this.frameAvg, dtRaw, 1.5, dt);
      if (now - this.lastQ > 1) {
        if (this.frameAvg > 0.028 && this.q > 0.4) { this.q -= 0.1; this.lastQ = now; }
        else if (this.frameAvg < 0.019 && this.q < 1) { this.q = Math.min(1, this.q + 0.05); this.lastQ = now; }
        // still slow at minimum particle budget -> drop the heaviest CSS layers (blur / blend modes)
        const lite = this.q <= 0.4 && this.frameAvg > 0.034;
        if (lite !== this.lite) { this.lite = lite; this.host.classList.toggle("ov-lite", lite); }
      }
      this.maxParts = Math.round(700 * this.q * (0.5 + this.L));

      const an = app._analyser;
      if (an && this.analyserRef !== an) this.applyAnalyser();
      const { w, h } = app.resizeVisualCanvas();
      if (this.fgCanvas.width !== w || this.fgCanvas.height !== h) { this.fgCanvas.width = w; this.fgCanvas.height = h; }
      this.W = w; this.H = h; this.sz = h / 700;
      this.hr = this.host.getBoundingClientRect();

      // track change
      const tr = app.queue && app.queue[app.currentTrackIndex];
      const key = tr ? (tr.id || `${tr.artist || ""}|${tr.title || ""}`) : "";
      if (key !== this.trackKey) { this.trackKey = key; this.onTrack(tr); }

      const dur = app.audio.duration;
      const fin = Number.isFinite(dur) && dur > 60 && dur - app.audio.currentTime < 18;
      if (fin && !this.finale) { this.finale = true; this.showBanner("finale"); this.salvo(8); this.cannon(-1, 1.4); this.cannon(1, 1.4); }
      if (!fin) this.finale = false;

      if (!this.sc) { this.newScene(); this.laserChange(); }
      this.analyze(now, dt);
      this.detect(now, dt);
      // fallback for music without a clear kick (ballads, acoustic): swap scenes on a timer
      if (this.f.rms > 0.05 && now - (this.sceneT0 || 0) > (this.bpmConf > 0.3 ? 40 : 14)) this.newScene();
      this.chorusK = ema(this.chorusK, this.lastChorus ? 1 : 0, 0.6, dt);

      // timers + chaos events
      if (this.timers.length) {
        const due = this.timers.filter((t) => t.at <= now);
        if (due.length) { this.timers = this.timers.filter((t) => t.at > now); due.forEach((t) => t.fn()); }
      }
      if (now >= this.nextEvent) {
        this.runEvent();
        this.nextEvent = now + rnd(4, 11) / (0.4 + this.L * 0.8) / (1 + this.chorusK * 0.5);
      }

      // palette
      this.hue += dt * (14 + (this.bpm || 120) * 0.12 + this.f.rms * 60);
      const step = this.hueBoost * (1 - Math.exp(-dt * 3));
      this.hue += step; this.hueBoost -= step;
      this.hue = ((this.hue % 360) + 360) % 360;

      // decay + shake model
      this.pulse = Math.max(0, this.pulse - dt * 3.2);
      this.dropK = Math.max(0, this.dropK - dt * 1.6);
      this.shake *= Math.exp(-dt * 9);
      const sk = this.shakeOn ? this.shake : 0;
      const hs = this.host.style;
      hs.setProperty("--energy", clamp(this.f.bass, 0, 1).toFixed(3));
      hs.setProperty("--ov-hue", this.hue.toFixed(1));
      hs.setProperty("--ov-beat", this.pulse.toFixed(3));
      hs.setProperty("--ov-bpm", String(Math.round(clamp(this.bpm || 110, 70, 180))));
      hs.setProperty("--sx", `${((Math.random() - 0.5) * sk * 14).toFixed(2)}px`);
      hs.setProperty("--sy", `${((Math.random() - 0.5) * sk * 14).toFixed(2)}px`);
      hs.setProperty("--rot", `${((Math.random() - 0.5) * sk * 1.2).toFixed(3)}deg`);
      const zoomOn = this.shakeOn ? 1 : 0.3;
      hs.setProperty("--zoom", (1 + (this.pulse * 0.035 + this.dropK * 0.12) * zoomOn).toFixed(4));
      hs.setProperty("--zoomT", (1 + (this.pulse * 0.014 + this.dropK * 0.05) * zoomOn).toFixed(4));
      hs.setProperty("--ov-cent", clamp(this.f.centroid * 2.5, 0, 1).toFixed(3));
      hs.setProperty("--ov-treble", clamp(this.f.treble + this.f.highmid * 0.5, 0, 1).toFixed(3));
      hs.setProperty("--ov-rms", clamp(this.f.rms, 0, 1).toFixed(3));
      hs.setProperty("--ab", (this.f.treble * 3 + this.pulse * 2 + (this.host.classList.contains("ov-ev-split") ? 7 : 0)).toFixed(2));

      // glitch filter animation
      if (this.glitchT > 0) {
        this.glitchT -= dt;
        this.glitchTick -= dt;
        if (this.glitchTick <= 0 && this.turb && this.disp) {
          this.glitchTick = 0.06;
          this.turb.setAttribute("baseFrequency", `0 ${rnd(0.02, 0.6).toFixed(3)}`);
          this.turb.setAttribute("seed", String(rint(1, 999)));
          this.disp.setAttribute("scale", String(rint(10, 60)));
        }
        if (this.glitchT <= 0) {
          this.viewport.classList.remove("ov-glitching");
          if (this.disp) this.disp.setAttribute("scale", "0");
        }
      }

      // held notes keep spraying
      this.held.forEach((wd) => {
        const r = wd.element.getBoundingClientRect(), hr = this.hr;
        const x = ((r.left + r.width / 2 - hr.left) * this.W) / Math.max(1, hr.width);
        const y = ((r.top - hr.top) * this.H) / Math.max(1, hr.height);
        this.focus = { x, y: y + (r.height * this.H) / (2 * Math.max(1, hr.height)), power: 1.2, life: 1, hue: this.hue };
        if (this.room()) {
          this.parts.push({ k: "spark", x: x + rnd(-r.width / 2, r.width / 2), y, vx: rnd(-30, 30), vy: -rnd(80, 220) * this.sz, g: 120 * this.sz,
            life: rnd(0.5, 1), max: 1, r: rnd(1.5, 3) * this.sz, hue: this.hue + rnd(-40, 40) });
        }
      });

      if (this.app.settings.reactiveBg) {
        this.drawBackground(dt, now);
        this.updateParticles(dt);
      } else if (this.parts.length || this.focus) {
        this.parts.length = 0; this.focus = null;   // nothing draws them, so do not let them pile up
      }

      // HUD
      this.hudT -= dt;
      if (this.hudT <= 0) {
        this.hudT = 0.12;
        this.mode = this.finale ? "FINALE" : (now - this.lastDrop < 3 ? "DROP" : this.riser > 0.5 ? "BUILD" : this.calm ? "BREAK" : this.chorusK > 0.5 ? "CHORUS" : "GROOVE");
        const lvl = Math.min(8, Math.round(this.f.rms * 9));
        this.hud.textContent = `♪ ${this.bpm ? Math.round(this.bpm) : "--"} BPM · ${this.mode} · ${"▮".repeat(lvl)}${"▯".repeat(8 - lvl)}`;
      }
      void audioT;
    }

    runEvent() {
      const L = this.L;
      const calm = this.reduced;
      const events = [
        ["mirror", () => { if (!calm) this.cls("ov-ev-mirror", 2.2); }],
        ["roll", () => { if (!calm) this.cls("ov-ev-roll", 1.3); }],
        ["tilt", () => { if (!calm) this.cls("ov-ev-tilt", 2.4); }],
        ["mono", () => this.cls("ov-ev-mono", 1.1)],
        ["invert", () => { if (this.canFlash()) { this.lastFlash = this.now; this.cls("ov-ev-invert", 0.16); } }],
        ["glitch", () => this.glitch(0.5)],
        ["split", () => this.cls("ov-ev-split", 0.9)],
        ["confetti", () => this.confettiStorm(3)],
        ["emojirain", () => this.emojiRain(4)],
        ["fireworks", () => this.salvo(rint(3, 7))],
        ["lasers", () => this.laserChange()],
        ["scene", () => this.newScene()],
        ["rainbow", () => { this.hueBoost += 360; }],
        ["zoom", () => { this.dropK = Math.max(this.dropK, 0.7); }],
        ["strobe", () => { const gap = this.strobeOn ? 0.12 : 0.34; for (let k = 0; k < 4; k++) this.later(k * gap * 1.05, () => this.flash(this.col(rnd(360), 100, 75), 0.5)); }]
      ].filter(([n]) => !this.lastEvents.includes(n));
      const [name, fn] = pick(events);
      this.lastEvents.push(name);
      if (this.lastEvents.length > 4) this.lastEvents.shift();
      fn();
      if (L > 0.7 && Math.random() < 0.35) this.later(rnd(0.2, 1), () => pick(events)[1]());
    }
  }

  OverloadFX.keywordRules = KEYWORD_EMOJI;   // exposed for tests
  window.OverloadFX = OverloadFX;
})();
