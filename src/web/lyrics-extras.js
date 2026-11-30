// Lyric display extras for KaraokeApp (loaded after script.js, which they extend):
//   * line placement  - anchor position, context lines, spacing, max width, transition speed
//   * romanisation    - "Force Romanisation": Latin reading alongside or in place of the original script
//   * letter-by-letter - per-character highlighting interpolated inside each word's timing
//   * persistence     - UI settings stored by the backend (survives restarts and port changes)
//
// Everything here only reads `this.settings` and re-renders through the existing
// parseAndRenderLyrics()/syncStep(), so the player, queue and Overload effects keep working as before.
(() => {
  const P = KaraokeApp.prototype;
  const API = () => `${location.origin}/api`;
  const log = (level, cat, msg) => { if (window.appLog) window.appLog.event(level, cat, msg); };

  // Defaults mirror backend/ui_settings.py (the backend validates again; these keep the UI usable offline).
  const EXTRA_DEFAULTS = {
    lineAnchor: 50, lineContextBefore: null, lineContextAfter: null, lineSpacing: 1, lineMaxWidth: 100,
    lineTransitionMs: 400, forceRomanization: false, romanizationMode: "alongside",
    letterSync: false, letterSyncStyle: "glide",
    separator: "local:primary", searchMode: "top", sidebarCollapsed: false, logLevel: "INFO", logVerbose: false,
  };
  const PERSISTED = [
    "speed", "pitch", "lyricsMode", "lyricsAutoscroll", "lyricsStyle", "showBackground", "reactiveBg",
    "accuracyTier", "vocalsAudible", "vocalVolume", "ovLevel", "ovShake", "ovText", "ovStrobe",
    ...Object.keys(EXTRA_DEFAULTS),
  ];
  const LAYOUT_KEYS = ["lineAnchor", "lineContextBefore", "lineContextAfter", "lineSpacing", "lineMaxWidth", "lineTransitionMs"];

  const num = (v, lo, hi, dflt, integer = false) => {
    const n = Number(v);
    if (v === null || v === "" || !Number.isFinite(n)) return dflt;
    const c = Math.min(hi, Math.max(lo, n));
    return integer ? Math.round(c) : c;
  };
  const ctxNum = (v) => (v === null || v === undefined || v === "" ? null : num(v, 0, 10, null, true));

  P.EXTRA_DEFAULTS = EXTRA_DEFAULTS;

  // ------------------------------------------------------------------ settings
  P.initLyricsExtras = function initLyricsExtras() {
    this.settings = { ...EXTRA_DEFAULTS, ...this.settings };
    this.normalizeExtraSettings();
    this._romCache = new Map();          // word -> romanisation | null (null = backend could not romanise it)
    this._romFetch = null;
    this._romInfo = null;                // backend status {available, backends, japanese_readings}
    this._scrollAnim = null;
    this._hydrated = false;
    this._saveTimer = null;

    const $ = (id) => document.getElementById(id);
    this.layoutEls = {
      anchor: $("lyrics-line-anchor"), before: $("lyrics-ctx-before"), after: $("lyrics-ctx-after"),
      spacing: $("lyrics-line-spacing"), maxWidth: $("lyrics-line-width"), transition: $("lyrics-line-transition"),
      reset: $("btn-reset-layout"),
    };
    this.romEls = { force: $("lyrics-force-rom"), mode: $("lyrics-rom-mode"), status: $("lyrics-rom-status") };
    this.letterEls = { on: $("lyrics-letter-sync"), style: $("lyrics-letter-style") };

    const L = this.layoutEls;
    const bind = (el, fn) => el && el.addEventListener("input", fn);
    bind(L.anchor, () => this.setLayout({ lineAnchor: L.anchor.value }));
    bind(L.spacing, () => this.setLayout({ lineSpacing: L.spacing.value }));
    bind(L.maxWidth, () => this.setLayout({ lineMaxWidth: L.maxWidth.value }));
    bind(L.transition, () => this.setLayout({ lineTransitionMs: L.transition.value }));
    bind(L.before, () => this.setLayout({ lineContextBefore: L.before.value }));
    bind(L.after, () => this.setLayout({ lineContextAfter: L.after.value }));
    if (L.reset) L.reset.addEventListener("click", () => {
      const reset = {};
      LAYOUT_KEYS.forEach((k) => { reset[k] = EXTRA_DEFAULTS[k]; });
      this.setLayout(reset);
    });

    if (this.romEls.force) this.romEls.force.addEventListener("change", () => {
      this.settings.forceRomanization = this.romEls.force.checked;
      this.saveSettings();
      log("INFO", "lyrics", `Force romanisation ${this.settings.forceRomanization ? "on" : "off"} (${this.settings.romanizationMode})`);
      this.syncExtraControls();
      this.refreshLyricsDisplay();
    });
    if (this.romEls.mode) this.romEls.mode.addEventListener("change", () => {
      this.settings.romanizationMode = this.romEls.mode.value;
      this.saveSettings();
      this.refreshLyricsDisplay();
    });
    if (this.letterEls.on) this.letterEls.on.addEventListener("change", () => {
      this.settings.letterSync = this.letterEls.on.checked;
      this.saveSettings();
      log("INFO", "lyrics", `Letter-by-letter sync ${this.settings.letterSync ? "on" : "off"} (${this.settings.letterSyncStyle})`);
      this.syncExtraControls();
      this.refreshLyricsDisplay();
    });
    if (this.letterEls.style) this.letterEls.style.addEventListener("change", () => {
      this.settings.letterSyncStyle = this.letterEls.style.value;
      this.saveSettings();
      this.refreshLyricsDisplay();
    });

    if (this.separatorSelect) this.separatorSelect.addEventListener("change", () => {
      this.settings.separator = this.separatorSelect.value;
      this.saveSettings();
    });
    this.initPlaybackLogging();
    window.addEventListener("resize", () => this.applyLineLayout());
    window.addEventListener("pagehide", () => this.flushBackendSave());
    this.syncExtraControls();
  };

  P.normalizeExtraSettings = function normalizeExtraSettings() {
    const s = this.settings;
    s.lineAnchor = num(s.lineAnchor, 10, 90, 50, true);
    s.lineContextBefore = ctxNum(s.lineContextBefore);
    s.lineContextAfter = ctxNum(s.lineContextAfter);
    s.lineSpacing = num(s.lineSpacing, 0.4, 2.5, 1);
    s.lineMaxWidth = num(s.lineMaxWidth, 40, 100, 100, true);
    s.lineTransitionMs = num(s.lineTransitionMs, 0, 1500, 400, true);
    s.forceRomanization = s.forceRomanization === true;
    if (!["alongside", "replace"].includes(s.romanizationMode)) s.romanizationMode = "alongside";
    s.letterSync = s.letterSync === true;
    if (!["glide", "snap"].includes(s.letterSyncStyle)) s.letterSyncStyle = "glide";
    if (typeof s.separator !== "string" || !s.separator || s.separator.length > 200) s.separator = "local:primary";
    if (!["top", "title", "artist"].includes(s.searchMode)) s.searchMode = "top";
    s.sidebarCollapsed = s.sidebarCollapsed === true;
    if (!["DEBUG", "INFO", "WARN", "ERROR"].includes(s.logLevel)) s.logLevel = "INFO";
    s.logVerbose = s.logVerbose === true;
  };

  P.syncExtraControls = function syncExtraControls() {
    const s = this.settings, L = this.layoutEls;
    if (!L) return;
    const set = (el, v) => { if (el && el !== document.activeElement) el.value = v; };
    set(L.anchor, s.lineAnchor); set(L.spacing, s.lineSpacing); set(L.maxWidth, s.lineMaxWidth);
    set(L.transition, s.lineTransitionMs);
    set(L.before, s.lineContextBefore === null ? "" : s.lineContextBefore);
    set(L.after, s.lineContextAfter === null ? "" : s.lineContextAfter);
    const out = (id, text) => { const e = document.getElementById(id); if (e) e.textContent = text; };
    out("lyrics-line-anchor-value", s.lineAnchor === 50 ? "default" : `${s.lineAnchor}%`);
    out("lyrics-line-spacing-value", `${s.lineSpacing.toFixed(2)}×`);
    out("lyrics-line-width-value", `${s.lineMaxWidth}%`);
    out("lyrics-line-transition-value", s.lineTransitionMs === 0 ? "instant" : `${s.lineTransitionMs} ms`);
    if (this.romEls.force) this.romEls.force.checked = s.forceRomanization;
    if (this.romEls.mode) { this.romEls.mode.value = s.romanizationMode; this.romEls.mode.disabled = !s.forceRomanization; }
    if (this.letterEls.on) this.letterEls.on.checked = s.letterSync;
    if (this.letterEls.style) { this.letterEls.style.value = s.letterSyncStyle; this.letterEls.style.disabled = !s.letterSync; }
    this.renderRomStatus();
  };

  P.setLayout = function setLayout(patch) {
    Object.assign(this.settings, patch);
    this.normalizeExtraSettings();
    this.saveSettings();
    this.syncExtraControls();
    this.applyLineLayout();
    this._layoutKey = "";            // context window / classes are recomputed on the next frame
    this.syncStep();
  };

  P.hasLayoutOverride = function hasLayoutOverride() {
    const s = this.settings;
    return s.lineContextBefore !== null || s.lineContextAfter !== null;
  };

  // ------------------------------------------------------------------ line placement
  // CSS variables on the lyric area; features.css turns them into margins, widths, transitions
  // and the vertical shift of the stage layouts. (Streaming positions lines by scrolling instead.)
  P.applyLineLayout = function applyLineLayout() {
    const el = this.lyricsContainer, s = this.settings;
    if (!el) return;
    el.style.setProperty("--line-gap", String(s.lineSpacing));
    el.style.setProperty("--line-max-width", `${s.lineMaxWidth}%`);
    if (s.lineTransitionMs === 400) el.style.removeProperty("--line-ms");
    else el.style.setProperty("--line-ms", `${s.lineTransitionMs}ms`);
    const shift = ((s.lineAnchor - 50) / 100) * el.clientHeight;
    el.style.setProperty("--anchor-shift", `${Math.round(shift)}px`);
    el.style.scrollBehavior = "auto";       // scrolling is animated in JS (duration is a setting)
  };

  // Lines shown around the current one. null before/after = the style's own default
  // (stage: this line + the next one; streaming: every line).
  P.contextWindow = function contextWindow(stageMode) {
    const s = this.settings;
    const before = s.lineContextBefore === null ? (stageMode ? 0 : Infinity) : s.lineContextBefore;
    const after = s.lineContextAfter === null ? (stageMode ? 1 : Infinity) : s.lineContextAfter;
    return { before, after, custom: this.hasLayoutOverride() };
  };

  P.scrollLineToAnchor = function scrollLineToAnchor(lineEl) {
    const box = this.lyricsContainer;
    if (!box || !lineEl) return;
    const anchor = this.settings.lineAnchor / 100;
    const center = lineEl.offsetTop + lineEl.offsetHeight / 2;
    const target = Math.max(0, Math.min(box.scrollHeight - box.clientHeight, center - box.clientHeight * anchor));
    const duration = this.settings.lineTransitionMs;
    if (this._scrollAnim) { cancelAnimationFrame(this._scrollAnim.id); this._scrollAnim = null; }
    const from = box.scrollTop;
    if (duration <= 0 || Math.abs(target - from) < 2) { box.scrollTop = target; return; }
    const t0 = performance.now();
    const anim = { id: 0 };
    const step = (now) => {
      const k = Math.min(1, (now - t0) / duration);
      const eased = 1 - Math.pow(1 - k, 3);                          // ease-out cubic
      box.scrollTop = from + (target - from) * eased;
      if (k < 1) anim.id = requestAnimationFrame(step); else this._scrollAnim = null;
    };
    anim.id = requestAnimationFrame(step);
    this._scrollAnim = anim;
  };

  // ------------------------------------------------------------------ romanisation
  const NEEDS_ROM = /[^\u0000-ɏḀ-ỿ\s\d\p{P}\p{S}]/u;
  P.wordNeedsRomanization = function wordNeedsRomanization(text) {
    return NEEDS_ROM.test(String(text || ""));
  };

  P.romOf = function romOf(w) {
    if (!w) return null;
    if (w.rom) return w.rom;
    const cached = this._romCache && this._romCache.get(w.word);
    return cached || null;
  };

  // The text a main/bg word shows (the aligned token itself is never changed).
  P.shownWord = function shownWord(w) {
    if (this.settings.forceRomanization && this.settings.romanizationMode === "replace") return this.romOf(w) || w.word;
    return w.word;
  };

  // Words that still lack a romanisation (edited lyrics, estimated words, files without `rom`).
  P.ensureRomanization = async function ensureRomanization() {
    if (!this.settings.forceRomanization) return;
    const pending = new Set();
    (this.rawLyricsLines || []).forEach((line) => {
      const collect = (w) => {
        if (w && !w.rom && this.wordNeedsRomanization(w.word) && !this._romCache.has(w.word)) pending.add(w.word);
      };
      line.words.forEach(collect);
      line.bg.forEach(collect);
      if (!line.words.length && !line.bg.length) String(line.text || "").split(/\s+/).forEach((t) => collect({ word: t }));
    });
    if (!pending.size) { this.renderRomStatus(); return; }
    try {
      const res = await fetch(`${API()}/romanize`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ words: [...pending] }),
      });
      const data = await res.json();
      this._romInfo = { available: data.available, backends: data.backends, japanese_readings: data.japanese_readings };
      let got = 0;
      pending.forEach((w) => {
        const rom = data.map && data.map[w];
        this._romCache.set(w, rom || null);
        if (rom) got += 1;
      });
      if (got) this.refreshLyricsDisplay(true);
      if (got < pending.size) {
        log("WARN", "lyrics", `Romanisation: ${pending.size - got} of ${pending.size} word(s) have no romanisation ` +
          `(engines: ${(data.backends || []).join(", ") || "none installed"}); showing the original script for them.`);
      }
    } catch (err) {
      log("ERROR", "fetch", `Romanisation request failed: ${err.message || err}`);
    }
    this.renderRomStatus();
  };

  P.renderRomStatus = function renderRomStatus() {
    const el = this.romEls && this.romEls.status;
    if (!el) return;
    const track = this.queue && this.queue[this.currentTrackIndex];
    const rom = track && track.processing && track.processing.romanization;
    const info = this._romInfo || (rom && { available: rom.available, backends: rom.backends });
    el.classList.remove("is-warn");
    if (!this.settings.forceRomanization) { el.textContent = "Off: lyrics show their original script."; return; }
    if (info && info.available === false) {
      el.textContent = "No romanisation engine installed (pykakasi / uroman / unidecode). Original script is shown.";
      el.classList.add("is-warn");
    } else if (info && info.backends) {
      el.textContent = `Engines: ${info.backends.join(", ")}${info.japanese_readings ? "" : " (install pykakasi for Japanese readings)"}`;
    } else {
      el.textContent = "On: non-Latin lyrics get a Latin reading.";
    }
  };

  // ------------------------------------------------------------------ letter-by-letter
  const segmenter = typeof Intl !== "undefined" && Intl.Segmenter ? new Intl.Segmenter(undefined, { granularity: "grapheme" }) : null;
  const graphemes = (text) => (segmenter ? Array.from(segmenter.segment(text), (s) => s.segment) : Array.from(text));

  // Relative sung length of a character: vowels are held longer than consonants, punctuation barely counts.
  const letterWeight = (ch) => {
    if (!/[\p{L}\p{N}]/u.test(ch)) return 0.3;
    if (/[aeiouyàáâãäåæèéêëìíîïòóôõöøùúûüœ]/i.test(ch)) return 1.4;
    if (/[぀-ヿ㐀-鿿가-힯]/.test(ch)) return 1.6;      // one syllable-block per character
    return 1;
  };

  // Character timing for one word. Uses real `chars` timestamps from the payload when they exist and
  // match the displayed text, otherwise spreads the word's own start/end over its characters.
  P.letterTimings = function letterTimings(w, shown) {
    const chars = graphemes(shown);
    if (!chars.length || !(w.end > w.start)) return null;
    const real = Array.isArray(w.chars) && shown === w.word && w.chars.length === chars.length &&
      w.chars.every((c) => Number.isFinite(Number(c.start)) && Number.isFinite(Number(c.end)));
    if (real) return chars.map((ch, i) => ({ ch, start: Number(w.chars[i].start), end: Number(w.chars[i].end) }));
    const weights = chars.map(letterWeight);
    const total = weights.reduce((a, b) => a + b, 0) || 1;
    let cursor = w.start;
    const span = w.end - w.start;
    return chars.map((ch, i) => {
      const d = (span * weights[i]) / total;
      const t = { ch, start: cursor, end: cursor + d };
      cursor += d;
      return t;
    });
  };

  // Fills `span` with the word text; returns the letter list when letter sync applies, else null.
  P.fillWordSpan = function fillWordSpan(span, w, shown, trailingSpace) {
    const letterMode = this.settings.letterSync && this.settings.lyricsMode === "word";
    const timings = letterMode ? this.letterTimings(w, shown) : null;
    if (!timings || timings.length < 2) {
      span.textContent = trailingSpace ? `${shown} ` : shown;       // word-level fallback
      return null;
    }
    span.classList.add("has-letters");
    const frag = document.createDocumentFragment();
    const letters = timings.map((t) => {
      const el = document.createElement("span");
      el.className = "letter";
      el.textContent = t.ch;
      frag.appendChild(el);
      return { element: el, start: t.start, end: t.end, _p: -1 };
    });
    if (trailingSpace) frag.appendChild(document.createTextNode(" "));
    span.appendChild(frag);
    return letters;
  };

  const setLetter = (l, p) => {
    if (Math.abs(p - l._p) >= 1 || (p === 0) !== (l._p === 0) || (p === 100) !== (l._p === 100)) {
      l._p = p;
      l.element.style.setProperty("--progress", `${p.toFixed(0)}%`);
    }
  };

  // Called from syncStep for every word; cheap unless the word is currently being sung.
  P.updateLetters = function updateLetters(word, lyricTime, wordProgress) {
    const letters = word.letters;
    if (wordProgress <= 0 || wordProgress >= 100) {
      const target = wordProgress >= 100 ? 100 : 0;
      if (word._lp === target) return;                      // already settled: no DOM work
      for (let i = 0; i < letters.length; i++) setLetter(letters[i], target);
      word._lp = target;
      return;
    }
    word._lp = -1;
    const snap = this.settings.letterSyncStyle === "snap";
    for (let i = 0; i < letters.length; i++) {
      const l = letters[i];
      let p;
      if (snap) p = lyricTime >= l.start ? 100 : 0;
      else if (lyricTime >= l.end) p = 100;
      else if (lyricTime <= l.start) p = 0;
      else p = ((lyricTime - l.start) / Math.max(0.001, l.end - l.start)) * 100;
      setLetter(l, p);
    }
  };

  // ------------------------------------------------------------------ playback events -> program log
  P.initPlaybackLogging = function initPlaybackLogging() {
    const a = this.audio;
    const who = () => {
      const t = this.queue[this.currentTrackIndex];
      return t ? `"${t.artist} - ${t.title}"` : "(no track)";
    };
    const ERRORS = { 1: "aborted", 2: "network error", 3: "decode error", 4: "source not supported / file missing" };
    a.addEventListener("loadedmetadata", () => log("INFO", "playback", `Audio ready ${who()}, ${this.formatTime(a.duration)} long`));
    a.addEventListener("play", () => log("INFO", "playback", `Playing ${who()} from ${this.formatTime(a.currentTime)}`));
    a.addEventListener("pause", () => { if (!a.ended) log("INFO", "playback", `Paused ${who()} at ${this.formatTime(a.currentTime)}`); });
    a.addEventListener("ended", () => log("INFO", "playback", `Finished ${who()}`));
    a.addEventListener("seeked", () => log("DEBUG", "playback", `Seek to ${this.formatTime(a.currentTime)}`));
    a.addEventListener("waiting", () => log("WARN", "playback", `Buffering ${who()} at ${this.formatTime(a.currentTime)}`));
    a.addEventListener("stalled", () => log("WARN", "fetch", `Audio download stalled for ${who()}`));
    a.addEventListener("error", () => {
      const code = a.error ? a.error.code : 0;
      if (!a.getAttribute("src")) return;
      log("ERROR", "playback", `Audio failed for ${who()}: ${ERRORS[code] || "unknown error"}`);
      this.showToast(`Could not play this track (${ERRORS[code] || "unknown error"}).`, "error");
    });
    this.vocalAudio.addEventListener("error", () => {
      if (this.vocalAudio.getAttribute("src")) log("WARN", "playback", `Vocal stem could not be loaded for ${who()}`);
    });
  };

  // ------------------------------------------------------------------ re-render
  P.refreshLyricsDisplay = function refreshLyricsDisplay(fromRomFetch = false) {
    const track = this.queue && this.queue[this.currentTrackIndex];
    if (!track || !track.lyrics) return;
    const mode = this.settings.lyricsMode;
    this.parseAndRenderLyrics(track.lyrics, { skipRomFetch: fromRomFetch });
    this.settings.lyricsMode = mode;
    this._layoutKey = "";
    this.syncStep();
  };

  // ------------------------------------------------------------------ persistence
  P.persistableSettings = function persistableSettings() {
    const out = {};
    PERSISTED.forEach((k) => { out[k] = this.settings[k]; });
    return out;
  };

  P.queueBackendSave = function queueBackendSave() {
    if (!this._hydrated) return;               // never overwrite stored values with defaults before they loaded
    clearTimeout(this._saveTimer);
    this._saveTimer = setTimeout(() => this.flushBackendSave(), 400);
  };

  P.flushBackendSave = function flushBackendSave() {
    if (!this._hydrated || !this._saveTimer) return;
    clearTimeout(this._saveTimer);
    this._saveTimer = null;
    const body = JSON.stringify({ settings: this.persistableSettings() });
    try {
      fetch(`${API()}/ui-settings`, { method: "POST", headers: { "Content-Type": "application/json" }, body, keepalive: true })
        .catch(() => {});
    } catch (err) { /* settings persistence is best-effort */ }
  };

  // Backend settings win; on the very first run (nothing stored yet) the browser's old localStorage
  // values are adopted and pushed to the backend once.
  P.hydrateSettingsFromBackend = async function hydrateSettingsFromBackend() {
    try {
      const res = await fetch(`${API()}/ui-settings`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (data.romanization) this._romInfo = data.romanization;
      if (data.stored) {
        const keep = this.settings.lyricsOffsetMs;
        this.settings = { ...this.settings, ...data.settings };
        this.settings.lyricsOffsetMs = keep;
      }
      this.normalizeExtraSettings();
      this._hydrated = true;
      if (!data.stored) { this._saveTimer = true; this.flushBackendSave(); }     // migrate localStorage once
      this.applyHydratedSettings();
      log("INFO", "settings", data.stored ? "Settings restored from config/settings.json" : "No stored settings yet; saved the current ones as defaults");
    } catch (err) {
      this._hydrated = true;                  // backend unreachable: keep working with localStorage values
      log("WARN", "settings", `Could not load stored settings (${err.message || err}); using this browser's copy.`);
    }
  };

  P.applyHydratedSettings = function applyHydratedSettings() {
    const s = this.settings;
    if (this.accuracySlider) this.renderAccuracyTier();
    this.applyVocalSettings();
    this.applyPlaybackSettings(false);
    this.modeTabs.forEach((tab) => {
      const active = tab.dataset.mode === s.searchMode;
      tab.classList.toggle("active", active);
      tab.setAttribute("aria-selected", active ? "true" : "false");
    });
    this.searchMode = s.searchMode;
    this.updateSearchPlaceholder();
    this.setSidebarCollapsed(!!s.sidebarCollapsed, false);
    this.applyLineLayout();
    this.syncExtraControls();
    this.applyLyricsSettings();
    if (window.logPanel) window.logPanel.applySettings(s);
    this.refreshLyricsDisplay();
  };
})();
