const API_BASE = `${location.origin}/api`;          // same server that served this page, whatever port it got
setInterval(() => fetch(`${API_BASE}/ping`).catch(() => {}), 5000);   // lets the app notice a closed browser tab
const SETTINGS_KEY = "ytkaraoke-unlimited.ui-settings.v1";
const SIDEBAR_KEY = "ytkaraoke-unlimited.sidebar-collapsed";

class KaraokeApp {
  constructor() {
    this.audio = new Audio();
    this.audio.preload = "auto";
    // Optional second element: the separated vocal stem, mixed back in when "Hear vocals" is on.
    this.vocalAudio = new Audio();
    this.vocalAudio.preload = "auto";
    this.audio.preservesPitch = true;
    this.audio.webkitPreservesPitch = true;

    this.lyricsContainer = document.getElementById("lyrics-container");
    this.lyricsData = [];
    this.rawLyricsLines = [];
    this.lyricsSource = "";
    this.activeLineIndex = -1;
    this.animationFrameId = null;
    this.userSeeking = false;
    this._layoutKey = "";
    this._audioCtx = null;
    this._analyser = null;
    this._canvasDirty = false;

    this.queue = [];
    this.currentTrackIndex = -1;
    this.searchResults = [];
    this.viewMode = "queue";

    // Search mode: "top" (combined best-guess, default), "title" (title-only),
    // or "artist" (resolve an artist channel, possibly via disambiguation,
    // then browse their songs).
    this.searchMode = "top";
    this.currentSearchView = "tracks"; // "tracks" | "candidates" -- which sidebar list is showing
    this.lastArtistCandidates = null;  // kept around so a "songs" view can offer a Back row
    this.viewingArtist = null;         // {id, name, thumbnail} when browsing one artist's songs
    // "Load more" / infinite scroll for the search list
    this.searchPaging = { query: "", mode: "top", page: 0, hasMore: false, loading: false, failed: false, token: 0 };
    this._karaokeQueue = [];           // per-row karaoke checks, a few at a time
    this._karaokeActive = 0;

    this.settings = {
      speed: 1,
      pitch: 0,
      lyricsOffsetMs: 0,
      lyricsMode: "word",
      lyricsAutoscroll: true,
      lyricsStyle: "stage",
      showBackground: true,
      reactiveBg: true,
      accuracyTier: 1,         // 0 Fast, 1 Balanced, 2 Maximum Accuracy
      vocalsAudible: false,    // play the separated vocal stem along with the instrumental
      vocalVolume: 0.5,
      ovLevel: 5,
      ovShake: true,
      ovText: true,
      ovStrobe: false
    };

    this.initDOM();
    this._ov = typeof window.OverloadFX === "function" ? new window.OverloadFX(this) : null;
    this.loadSavedSettings();
    this.initEventListeners();
    this.initLyricsExtras();          // lyrics-extras.js: line placement, romanisation, letter sync, persistence
    this.applySidebarState();
    this.applyPlaybackSettings();
    this.applyLyricsSettings();
    // Stored settings (config/settings.json) win over this browser's copy; the separator list is
    // loaded afterwards so the saved separator can be selected.
    this.hydrateSettingsFromBackend().finally(() => this.loadSeparatorOptions());
  }

  initDOM() {
    this.appContainer = document.getElementById("app-container");
    this.sidebar = document.getElementById("sidebar");

    this.searchInput = document.getElementById("search-input");
    this.modeTabs = Array.from(document.querySelectorAll(".mode-tab"));
    this.separatorSelect = document.getElementById("separator-select");
    this.accuracySlider = document.getElementById("accuracy-slider");
    this.accuracyLabel = document.getElementById("accuracy-label-text");
    this.sidebarTitle = document.getElementById("sidebar-title");
    this.sidebarSubtitle = document.getElementById("sidebar-subtitle");
    this.itemCount = document.getElementById("item-count");
    this.emptyState = document.getElementById("empty-state");
    this.emptyTitle = document.getElementById("empty-title");
    this.emptyDesc = document.getElementById("empty-desc");
    this.itemsList = document.getElementById("items-list");
    this.searchBtn = document.getElementById("search-btn");
    this.btnToggleView = document.getElementById("btn-toggle-view");
    this.btnToggleSidebar = document.getElementById("btn-toggle-sidebar");
    this.sidebarToggleIcon = document.getElementById("sidebar-toggle-icon");

    this.btnPlay = document.getElementById("btn-play");
    this.btnNext = document.getElementById("btn-next");
    this.btnPrev = document.getElementById("btn-prev");
    this.playIcon = document.getElementById("play-icon");
    this.timeDisplay = document.getElementById("time-display");
    this.progressCurrent = document.getElementById("progress-current");
    this.progressTotal = document.getElementById("progress-total");
    this.progressSeek = document.getElementById("progress-seek");

    this.trackTitle = document.getElementById("track-title");
    this.trackArtist = document.getElementById("track-artist");

    this.btnLyricsSettings = document.getElementById("btn-lyrics-settings");
    this.lyricsSettingsPanel = document.getElementById("lyrics-settings-panel");
    this.btnCloseLyricsSettings = document.getElementById("btn-close-lyrics-settings");
    this.lyricsDisplayMode = document.getElementById("lyrics-display-mode");
    this.lyricsOffset = document.getElementById("lyrics-offset");
    this.lyricsAutoscroll = document.getElementById("lyrics-autoscroll");
    this.lyricsStyleSelect = document.getElementById("lyrics-style");
    this.lyricsShowBg = document.getElementById("lyrics-show-bg");
    this.lyricsReactive = document.getElementById("lyrics-reactive");
    this.lyricsOvLevel = document.getElementById("lyrics-ov-level");
    this.lyricsOvLevelValue = document.getElementById("ov-level-value");
    this.lyricsOvShake = document.getElementById("lyrics-ov-shake");
    this.lyricsOvStrobe = document.getElementById("lyrics-ov-strobe");
    this.lyricsOvText = document.getElementById("lyrics-ov-text");
    this.btnRefetchLyrics = document.getElementById("btn-refetch-lyrics");
    this.lyricsProviderSelect = document.getElementById("lyrics-provider-select");
    this.countdownEl = document.getElementById("lyrics-countdown");
    this.visualizerEl = document.querySelector(".visualizer-container");
    this.canvas = document.getElementById("karaoke-canvas");
    this.canvasCtx = this.canvas ? this.canvas.getContext("2d") : null;
    this.lyricsSourceEl = document.getElementById("lyrics-source");
    this.lyricsEditor = document.getElementById("lyrics-editor");
    this.lyricsEditorCount = document.getElementById("lyrics-editor-count");
    this.lyricsEditorStatus = document.getElementById("lyrics-editor-status");
    this.btnApplyLyrics = document.getElementById("btn-apply-lyrics");
    this.btnRevertLyrics = document.getElementById("btn-revert-lyrics");

    this.btnSettings = document.getElementById("btn-settings");
    this.playbackSettingsPanel = document.getElementById("playback-settings-panel");
    this.btnClosePlaybackSettings = document.getElementById("btn-close-playback-settings");
    this.playbackSpeed = document.getElementById("playback-speed");
    this.speedValue = document.getElementById("speed-value");
    this.playbackPitch = document.getElementById("playback-pitch");
    this.pitchValue = document.getElementById("pitch-value");
    this.btnResetPlayback = document.getElementById("btn-reset-playback");
  }

  initEventListeners() {
    this.searchBtn.addEventListener("click", () => this.executeSearch());
    this.setupVocalMirror();
    this.loadProviderOptions();

    if (this.accuracySlider) {
      this.renderAccuracyTier();
      this.accuracySlider.addEventListener("input", () => {
        this.settings.accuracyTier = Number(this.accuracySlider.value);
        this.renderAccuracyTier();
        this.saveSettings();
      });
    }

    this.searchInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        this.executeSearch();
      }
    });

    this.btnToggleView.addEventListener("click", () => {
      // queue <-> search as before; from the Library tab it goes back to the queue
      this.setSidebarView(this.viewMode === "queue" ? "search" : "queue");
    });

    this.modeTabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        this.searchMode = tab.dataset.mode;
        this.settings.searchMode = this.searchMode;
        this.saveSettings();
        this.modeTabs.forEach((t) => {
          const active = t === tab;
          t.classList.toggle("active", active);
          t.setAttribute("aria-selected", active ? "true" : "false");
        });
        this.updateSearchPlaceholder();
      });
    });

    this.btnToggleSidebar.addEventListener("click", () => this.toggleSidebar());

    // Infinite scroll backstop (the IntersectionObserver in renderLoadMoreRow is the primary trigger):
    // near the bottom of the search list, fetch the next page.
    this.itemsList.addEventListener("scroll", () => {
      const l = this.itemsList;
      if (l.scrollHeight - l.scrollTop - l.clientHeight < 300) this.loadMoreResults(false);
    }, { passive: true });

    this.btnPlay.addEventListener("click", () => this.togglePlay());
    this.btnNext.addEventListener("click", () => this.playNextTrack());
    this.btnPrev.addEventListener("click", () => this.playPreviousTrack());

    this.progressSeek.addEventListener("pointerdown", () => {
      this.userSeeking = true;
    });

    this.progressSeek.addEventListener("pointerup", () => {
      this.userSeeking = false;
      this.seekFromProgressControl();
    });

    this.progressSeek.addEventListener("input", () => {
      this.seekFromProgressControl();
    });

    this.audio.addEventListener("loadedmetadata", () => this.updateProgressBar());
    this.audio.addEventListener("durationchange", () => this.updateProgressBar());
    this.audio.addEventListener("timeupdate", () => this.updateProgressBar());

    this.audio.addEventListener("play", () => {
      this.ensureAudioGraph();
      this.updatePlayIcon(true);
      this.startSyncLoop();
    });

    this.audio.addEventListener("pause", () => {
      this.updatePlayIcon(false);
      this.stopSyncLoop();
      this.syncStep();
    });

    this.audio.addEventListener("seeking", () => this.syncStep());

    this.audio.addEventListener("ended", () => {
      this.stopSyncLoop();
      this.syncStep();
      this.playNextTrack();
    });

    this.btnLyricsSettings.addEventListener("click", (e) => {
      e.stopPropagation();
      this.togglePopover("lyrics");
    });

    this.btnSettings.addEventListener("click", (e) => {
      e.stopPropagation();
      this.togglePopover("playback");
    });

    this.btnCloseLyricsSettings.addEventListener("click", () => this.closePopover("lyrics"));
    this.btnClosePlaybackSettings.addEventListener("click", () => this.closePopover("playback"));

    this.lyricsDisplayMode.addEventListener("change", () => {
      this.settings.lyricsMode = this.lyricsDisplayMode.value;
      this.saveSettings();
      this.applyLyricsSettings();
      if (this.settings.letterSync) this.refreshLyricsDisplay();   // letters are only built in word-sync mode
    });

    this.lyricsOffset.addEventListener("input", () => {
      const value = Number(this.lyricsOffset.value);
      this.settings.lyricsOffsetMs = Number.isFinite(value) ? value : 0;
      this.lyricsOffset.value = this.settings.lyricsOffsetMs;
      this.saveSettings();
      this.saveTrackOffset();
      this._layoutKey = "";
      this.syncStep();
    });

    this.lyricsStyleSelect.addEventListener("change", () => {
      this.settings.lyricsStyle = this.lyricsStyleSelect.value;
      this.saveSettings();
      this.applyLyricsSettings();
    });

    this.lyricsOvLevel.addEventListener("input", () => {
      this.settings.ovLevel = this.clamp(Number(this.lyricsOvLevel.value) || 5, 1, 5);
      this.lyricsOvLevelValue.textContent = String(this.settings.ovLevel);
      this.saveSettings();
      if (this._ov) this._ov.syncSettings();
    });
    this.lyricsOvShake.addEventListener("change", () => {
      this.settings.ovShake = this.lyricsOvShake.checked;
      this.saveSettings();
      if (this._ov) this._ov.syncSettings();
    });
    this.lyricsOvText.addEventListener("change", () => {
      this.settings.ovText = this.lyricsOvText.checked;
      this.saveSettings();
      if (this._ov) this._ov.syncSettings();
    });
    this.lyricsOvStrobe.addEventListener("change", () => {
      this.settings.ovStrobe = this.lyricsOvStrobe.checked;
      this.saveSettings();
      if (this._ov) this._ov.syncSettings();
    });

    this.lyricsShowBg.addEventListener("change", () => {
      this.settings.showBackground = this.lyricsShowBg.checked;
      this.saveSettings();
      this.applyLyricsSettings();
    });

    this.lyricsReactive.addEventListener("change", () => {
      this.settings.reactiveBg = this.lyricsReactive.checked;
      this.saveSettings();
      this.applyLyricsSettings();
    });

    this.btnRefetchLyrics.addEventListener("click", () => this.refetchLyrics());

    window.addEventListener("resize", () => { if (this.canvas) this.resizeVisualCanvas(); });

    this.lyricsAutoscroll.addEventListener("change", () => {
      this.settings.lyricsAutoscroll = this.lyricsAutoscroll.checked;
      this.saveSettings();
    });

    this.btnApplyLyrics.addEventListener("click", () => this.applyEditedLyrics());
    this.btnRevertLyrics.addEventListener("click", () => this.revertEditedLyrics());

    this.playbackSpeed.addEventListener("input", () => {
      this.settings.speed = this.clamp(Number(this.playbackSpeed.value), 0.5, 1.5);
      this.saveSettings();
      this.applyPlaybackSettings();
    });

    this.playbackPitch.addEventListener("input", () => {
      this.settings.pitch = this.clamp(Number(this.playbackPitch.value), -12, 12);
      this.saveSettings();
      this.applyPlaybackSettings();
    });

    this.btnResetPlayback.addEventListener("click", () => {
      this.settings.speed = 1;
      this.settings.pitch = 0;
      this.saveSettings();
      this.applyPlaybackSettings();
    });

    document.addEventListener("click", (e) => {
      if (!e.target.closest("#lyrics-settings-panel, #btn-lyrics-settings")) {
        this.closePopover("lyrics");
      }
      if (!e.target.closest("#playback-settings-panel, #btn-settings")) {
        this.closePopover("playback");
      }
    });

    document.addEventListener("keydown", (e) => {
      if (e.target.matches("input, textarea, select")) return;
      if (e.key === " " && this.audio.src) {
        e.preventDefault();
        this.togglePlay();
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        this.seekBy(-5);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        this.seekBy(5);
      }
    });
  }

  // ---- vocal stem playback (Settings -> Playback) ----
  setupVocalMirror() {
    const m = this.audio, v = this.vocalAudio;
    const active = () => this.settings.vocalsAudible && !!v.getAttribute("src");
    m.addEventListener("play", () => {
      if (!active()) return;
      v.currentTime = m.currentTime;
      v.play().catch(() => { /* needs a user gesture once; the play button counts */ });
    });
    m.addEventListener("pause", () => v.pause());
    m.addEventListener("ended", () => v.pause());
    m.addEventListener("seeking", () => { if (v.getAttribute("src")) v.currentTime = m.currentTime; });
    m.addEventListener("ratechange", () => { v.playbackRate = m.playbackRate; });
    m.addEventListener("timeupdate", () => {
      if (active() && !v.paused && Math.abs(v.currentTime - m.currentTime) > 0.15) v.currentTime = m.currentTime;
    });
    this.applyVocalSettings();
  }

  applyVocalSettings() {
    const v = this.vocalAudio;
    v.volume = this.clamp(Number(this.settings.vocalVolume) || 0, 0, 1);
    v.muted = !this.settings.vocalsAudible;
    if (!v.getAttribute("src")) return;
    if (this.settings.vocalsAudible && !this.audio.paused) {
      v.currentTime = this.audio.currentTime;
      v.playbackRate = this.audio.playbackRate;
      v.play().catch(() => {});
    } else {
      v.pause();
    }
  }

  setVocalsAudible(on) {
    this.settings.vocalsAudible = !!on;
    this.saveSettings();
    this.applyVocalSettings();
  }

  setVocalVolume(value) {
    this.settings.vocalVolume = this.clamp(Number(value) || 0, 0, 1);
    this.saveSettings();
    this.applyVocalSettings();
  }

  setAccuracyTier(tier) {
    this.settings.accuracyTier = this.clamp(Math.round(Number(tier)), 0, 2);
    this.saveSettings();
    if (this.accuracySlider) this.renderAccuracyTier();
  }

  static get ACCURACY_LABELS() {
    return ["Fast", "Balanced", "Maximum Accuracy"];
  }

  renderAccuracyTier() {
    const tier = this.settings.accuracyTier;
    this.accuracySlider.value = String(tier);
    this.accuracyLabel.textContent = this.constructor.ACCURACY_LABELS[tier] || "Balanced";
  }

  clamp(value, min, max) {
    return Math.min(max, Math.max(min, value));
  }

  // Titles come from YouTube and may contain "<", "&" or quotes: never put them into innerHTML raw.
  esc(value) {
    const map = { "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" };
    return String(value ?? "").replace(/[&<>"']/g, (c) => map[c]);
  }

  loadSavedSettings() {
    try {
      const saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}");
      if (saved && typeof saved === "object") {
        this.settings = { ...this.settings, ...saved };
      }
    } catch (err) {
      console.warn("Could not restore UI settings:", err);
    }

    this.settings.speed = this.clamp(Number(this.settings.speed) || 1, 0.5, 1.5);
    this.settings.pitch = this.clamp(Number(this.settings.pitch) || 0, -12, 12);
    this.settings.lyricsOffsetMs = Number(this.settings.lyricsOffsetMs) || 0;
    if (!["word", "line", "plain", "off"].includes(this.settings.lyricsMode)) {
      this.settings.lyricsMode = "word";
    }
    this.settings.lyricsAutoscroll = this.settings.lyricsAutoscroll !== false;
    if (!["stage", "party", "overload", "stream"].includes(this.settings.lyricsStyle)) {
      this.settings.lyricsStyle = "stage";
    }
    this.settings.accuracyTier = this.clamp(Math.round(Number(this.settings.accuracyTier)), 0, 2);
    if (Number.isNaN(this.settings.accuracyTier)) this.settings.accuracyTier = 1;
    this.settings.ovLevel = this.clamp(Number(this.settings.ovLevel) || 5, 1, 5);
    this.settings.ovShake = this.settings.ovShake !== false;
    this.settings.ovText = this.settings.ovText !== false;
    this.settings.ovStrobe = this.settings.ovStrobe === true;
    this.settings.showBackground = this.settings.showBackground !== false;
    this.settings.reactiveBg = this.settings.reactiveBg !== false;
    this.settings.lyricsOffsetMs = 0;   // offsets are remembered per track now
  }

  saveSettings() {
    try {
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(this.settings));
    } catch (err) {
      // Settings persistence is optional; never block playback.
    }
    this.queueBackendSave();          // the durable copy (config/settings.json)
  }

  applySidebarState() {
    let collapsed = false;
    try {
      collapsed = localStorage.getItem(SIDEBAR_KEY) === "1";
    } catch (err) {
      // Ignore storage failures.
    }
    this.setSidebarCollapsed(collapsed, false);
  }

  toggleSidebar() {
    const collapsed = !this.appContainer.classList.contains("sidebar-collapsed");
    this.setSidebarCollapsed(collapsed, true);
  }

  setSidebarCollapsed(collapsed, persist) {
    this.appContainer.classList.toggle("sidebar-collapsed", collapsed);
    this.btnToggleSidebar.setAttribute("aria-expanded", String(!collapsed));
    this.btnToggleSidebar.title = collapsed
      ? "Show queue and search panel"
      : "Hide queue and search panel";
    this.btnToggleSidebar.setAttribute("aria-label", this.btnToggleSidebar.title);

    if (this.sidebarToggleIcon) {
      this.sidebarToggleIcon.innerHTML = collapsed
        ? '<path d="M10 6l6 6-6 6"/>'
        : '<path d="M14 6l-6 6 6 6"/>';
    }

    if (persist) {
      try {
        localStorage.setItem(SIDEBAR_KEY, collapsed ? "1" : "0");
      } catch (err) {
        // Ignore storage failures.
      }
      this.settings.sidebarCollapsed = collapsed;
      this.saveSettings();
    }
  }

  togglePopover(which) {
    const panel = which === "lyrics" ? this.lyricsSettingsPanel : this.playbackSettingsPanel;
    const button = which === "lyrics" ? this.btnLyricsSettings : this.btnSettings;
    const open = panel.classList.contains("hidden");

    this.closePopover(which === "lyrics" ? "playback" : "lyrics");
    panel.classList.toggle("hidden", !open);
    button.setAttribute("aria-expanded", String(open));
  }

  closePopover(which) {
    const panel = which === "lyrics" ? this.lyricsSettingsPanel : this.playbackSettingsPanel;
    const button = which === "lyrics" ? this.btnLyricsSettings : this.btnSettings;
    panel.classList.add("hidden");
    button.setAttribute("aria-expanded", "false");
  }

  applyPlaybackSettings(save = true) {
    this.playbackSpeed.value = this.settings.speed;
    this.playbackPitch.value = this.settings.pitch;
    this.speedValue.textContent = `${this.settings.speed.toFixed(2)}×`;
    this.pitchValue.textContent = `${this.settings.pitch > 0 ? "+" : ""}${this.settings.pitch} st`;

    /*
     * Native HTML media exposes one playback-rate axis. With pitch at 0,
     * preservesPitch keeps tempo and pitch independent for speed changes.
     * When a pitch offset is requested, the browser's native transform is
     * used; the resulting media currentTime is still the single sync clock,
     * so lyrics remain locked to exactly what is heard.
     */
    const pitchFactor = Math.pow(2, this.settings.pitch / 12);
    const effectiveRate = this.settings.pitch === 0
      ? this.settings.speed
      : this.settings.speed * pitchFactor;

    const preservePitch = this.settings.pitch === 0;
    try {
      this.audio.preservesPitch = preservePitch;
      this.audio.webkitPreservesPitch = preservePitch;
      this.audio.mozPreservesPitch = preservePitch;
      this.vocalAudio.preservesPitch = preservePitch;
      this.vocalAudio.webkitPreservesPitch = preservePitch;
    } catch (err) {
      // Some embedded webviews expose only one of these vendor properties.
    }

    if (Number.isFinite(effectiveRate) && effectiveRate > 0) {
      this.audio.playbackRate = effectiveRate;
    }

    if (save) {
      this.saveSettings();
    }

    this.syncStep();
  }

  applyLyricsSettings() {
    this.lyricsDisplayMode.value = this.settings.lyricsMode;
    this.lyricsOffset.value = this.settings.lyricsOffsetMs;
    this.lyricsAutoscroll.checked = this.settings.lyricsAutoscroll;
    this.lyricsStyleSelect.value = this.settings.lyricsStyle;
    this.lyricsShowBg.checked = this.settings.showBackground;
    this.lyricsReactive.checked = this.settings.reactiveBg;
    this.lyricsOvLevel.value = this.settings.ovLevel;
    this.lyricsOvLevelValue.textContent = String(this.settings.ovLevel);
    this.lyricsOvShake.checked = this.settings.ovShake;
    this.lyricsOvStrobe.checked = this.settings.ovStrobe;
    this.lyricsOvText.checked = this.settings.ovText;
    this.lyricsSettingsPanel.dataset.style = this.settings.lyricsStyle;
    if (this._ov) {
      this._ov.syncSettings();
      this._ov.setActive(this.settings.lyricsStyle === "overload");
    }
    this.lyricsContainer.dataset.mode = this.settings.lyricsMode;
    this.lyricsContainer.dataset.style = this.settings.lyricsStyle;
    this.visualizerEl.dataset.style = this.settings.lyricsStyle;
    this.visualizerEl.classList.toggle("hide-bg-vocals", !this.settings.showBackground);
    if (this.applyLineLayout) this.applyLineLayout();
    this._layoutKey = "";
    this.syncStep();
  }

  trackOffsetKey() {
    const track = this.queue[this.currentTrackIndex];
    if (!track) return "";
    return `ytkaraoke-offset:${track.id || `${track.artist || ""}|${track.title || ""}`}`;
  }

  saveTrackOffset() {
    const key = this.trackOffsetKey();
    if (!key) return;
    try { localStorage.setItem(key, String(this.settings.lyricsOffsetMs)); } catch (err) { /* optional */ }
  }

  loadTrackOffset() {
    const key = this.trackOffsetKey();
    let value = 0;
    try {
      const stored = key ? Number(localStorage.getItem(key)) : 0;
      value = Number.isFinite(stored) ? stored : 0;
    } catch (err) { /* optional */ }
    this.settings.lyricsOffsetMs = value;
    this.lyricsOffset.value = this.settings.lyricsOffsetMs;
  }

  summarizeAttempts(processing) {
    const attempts = (processing && processing.lyrics_attempts) || [];
    if (!attempts.length) return "";
    const mark = { accepted: "✓", rejected: "✗", low_score: "✗", no_result: "–", unavailable: "–", error: "!" };
    return "Tried: " + attempts.map((a) => `${a.provider} ${mark[a.status] || ""}`).join(", ");
  }

  async loadProviderOptions() {
    if (!this.lyricsProviderSelect) return;
    try {
      const data = await (await fetch(`${API_BASE}/settings`)).json();
      const current = this.lyricsProviderSelect.value || "auto";
      this.lyricsProviderSelect.innerHTML = '<option value="auto">Auto (Settings order)</option>' +
        data.lyrics_providers.map((p) => `<option value="${p.id}">${p.label}${p.needs_login ? " (login needed)" : ""}</option>`).join("");
      this.lyricsProviderSelect.value = [...this.lyricsProviderSelect.options].some((o) => o.value === current) ? current : "auto";
    } catch (err) { /* settings endpoint not reachable yet */ }
  }

  async refetchLyrics() {
    const track = this.queue[this.currentTrackIndex];
    if (!track) return;
    const original = this.btnRefetchLyrics.textContent;
    this.btnRefetchLyrics.disabled = true;
    this.btnRefetchLyrics.textContent = "Searching...";
    try {
      const response = await fetch(`${API_BASE}/refetch-lyrics`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          url: track.url,
          artist: track.artist,
          title: track.title,
          duration_seconds: track.duration_seconds,
          separator_selection: track.separator_selection,
          is_existing_karaoke: !!track.is_existing_karaoke,
          accuracy_tier: this.settings.accuracyTier,
          original_url: track.original_url || null,
          provider: this.lyricsProviderSelect ? this.lyricsProviderSelect.value : "auto",
          force_romanization: !!this.settings.forceRomanization
        })
      });
      if (!response.ok) {
        const failure = await response.json().catch(() => ({}));
        throw new Error(failure.error || "Lyrics search failed");
      }
      track.lyrics = await response.json();
      this.clearLyricsOverride();
      this.parseAndRenderLyrics(track.lyrics);
      this.updateLyricsEditorState(`Loaded from ${track.lyrics.source || "no source"}. ${this.summarizeAttempts(track.lyrics.processing)}`);
    } catch (err) {
      console.error(err);
      window.appLog && window.appLog.error("fetch", `Lyrics refetch failed: ${err.message || err}`);
      this.updateLyricsEditorState(err.message || "Lyrics search failed");
    } finally {
      this.btnRefetchLyrics.disabled = false;
      this.btnRefetchLyrics.textContent = original;
    }
  }

  async loadSeparatorOptions() {
    try {
      const response = await fetch(`${API_BASE}/separators`);
      if (!response.ok) throw new Error("Could not load separator options");

      const payload = await response.json();
      const previousValue = this.settings.separator || this.separatorSelect.value;
      this.separatorSelect.innerHTML = "";

      const grouped = new Map();
      (payload.options || []).forEach((option) => {
        const groupName = option.source === "local"
          ? "Offline / Bundled"
          : "Official audio-separator";
        if (!grouped.has(groupName)) grouped.set(groupName, []);
        grouped.get(groupName).push(option);
      });

      grouped.forEach((options, groupName) => {
        const group = document.createElement("optgroup");
        group.label = groupName;

        options.forEach((option) => {
          const item = document.createElement("option");
          item.value = option.id;
          item.textContent = option.label;
          item.title = option.description || "";
          item.disabled = option.available === false;
          group.appendChild(item);
        });

        this.separatorSelect.appendChild(group);
      });

      if ([...this.separatorSelect.options].some((option) => option.value === previousValue)) {
        this.separatorSelect.value = previousValue;
      } else {
        this.separatorSelect.value = payload.default || "local:primary";
      }

      if (!payload.official_available) {
        this.separatorSelect.title =
          "Primary (Offline) is available. Official audio-separator choices require the optional package.";
      } else {
        this.separatorSelect.title =
          "Choose the bundled offline model or an official audio-separator model/ensemble. Official choices download on first use.";
      }
    } catch (err) {
      console.warn("Separator option discovery failed; keeping bundled primary:", err);
      this.separatorSelect.innerHTML =
        '<option value="local:primary">Primary (Offline)</option>';
    }
  }

  selectedSeparatorLabel() {
    const option = this.separatorSelect.options[this.separatorSelect.selectedIndex];
    return option ? option.textContent : "Primary (Offline)";
  }

  updateSearchPlaceholder() {
    const placeholders = {
      top: "Search songs, artists or YouTube...",
      title: "Search by song title...",
      artist: "Search for an artist...",
    };
    this.searchInput.placeholder = placeholders[this.searchMode] || placeholders.top;
  }

  renderCurrentSearchView() {
    if (this.currentSearchView === "candidates") {
      this.renderArtistCandidates(this.lastArtistCandidates || []);
    } else {
      this.renderSearchResults(this.searchResults);
    }
  }

  executeSearch() {
    const query = this.searchInput.value.trim();
    if (query.length > 0) {
      this.viewMode = "search";
      this.syncSidebarTabs();
      window.appLog && window.appLog.info("fetch", `Search (${this.searchMode}): "${query}"`);
      this.triggerSearch(query);
    }
  }

  async triggerSearch(query) {
    try {
      this.emptyTitle.textContent = "Searching...";
      this.emptyDesc.textContent = this.searchMode === "artist"
        ? "Looking up matching artists..."
        : "Finding tracks & pre-existing karaoke versions.";
      this.emptyState.classList.remove("hidden");
      this.itemsList.classList.add("hidden");
      // A fresh top-level search invalidates whatever artist-disambiguation
      // context we might have had -- only selectArtistCandidate() (picking a
      // candidate from that list) should carry it forward.
      this.lastArtistCandidates = null;
      this.viewingArtist = null;
      const token = ++this.searchPaging.token;
      Object.assign(this.searchPaging, { query, mode: this.searchMode, page: 0, hasMore: false, loading: false, failed: false });

      const response = await fetch(
        `${API_BASE}/search?q=${encodeURIComponent(query)}&mode=${this.searchMode}`
      );
      if (!response.ok) throw new Error("Backend search request failed");

      const payload = await response.json();
      if (token !== this.searchPaging.token) return;          // a newer search replaced this one
      this.handleSearchPayload(payload, "Try searching with different artist or track names.");
    } catch (err) {
      console.error("Search error:", err);
      this.emptyTitle.textContent = "Search failed";
      this.emptyDesc.textContent = "Ensure backend server is active (restart the program if this stays)";
    }
  }

  handleSearchPayload(payload, noResultsHint) {
    if (payload && payload.type === "candidates") {
      this.currentSearchView = "candidates";
      this.renderArtistCandidates(payload.candidates || []);
      return;
    }

    this.currentSearchView = "tracks";
    this.searchResults = (payload && payload.tracks) || [];
    this.viewingArtist = (payload && payload.artist) || null;
    this.searchPaging.page = (payload && payload.page) || 0;
    this.searchPaging.hasMore = !!(payload && payload.has_more);
    this.searchPaging.failed = false;
    this.itemCount.textContent = this.searchResults.length;

    if (this.searchResults.length === 0) {
      this.emptyTitle.textContent = "No results found";
      this.emptyDesc.textContent = noResultsHint || "No songs found for this artist.";
      this.emptyState.classList.remove("hidden");
      this.itemsList.classList.add("hidden");
    } else {
      this.emptyState.classList.add("hidden");
      this.itemsList.classList.remove("hidden");
      this.renderSearchResults(this.searchResults);
    }
  }

  renderArtistCandidates(candidates) {
    this.lastArtistCandidates = candidates;
    this.syncSidebarTabs();
    this.sidebarTitle.textContent = "Select an artist";
    this.itemCount.textContent = candidates.length;
    this.itemsList.innerHTML = "";

    if (!candidates.length) {
      this.sidebarSubtitle.textContent = "No matching artists found";
      this.emptyTitle.textContent = "No matching artists";
      this.emptyDesc.textContent = "Try a different spelling, or use Top Search instead.";
      this.emptyState.classList.remove("hidden");
      this.itemsList.classList.add("hidden");
      return;
    }

    this.sidebarSubtitle.textContent = "Multiple matching artists found -- pick one";
    this.emptyState.classList.add("hidden");
    this.itemsList.classList.remove("hidden");

    candidates.forEach((candidate) => {
      const card = document.createElement("li");
      card.className = "artist-candidate-card";

      if (candidate.thumbnail) {
        const img = document.createElement("img");
        img.src = candidate.thumbnail;
        img.alt = "";
        card.appendChild(img);
      }

      const details = document.createElement("div");
      details.innerHTML = `
        <div style="color: #ffffff; font-weight: 600; font-size: 14px;">${this.esc(candidate.name)}</div>
        <div style="color: #aaaaaa; font-size: 12px; margin-top: 2px;">${this.esc(candidate.subscribers || "YouTube Music artist")}</div>
      `;
      card.appendChild(details);

      card.addEventListener("click", () => this.selectArtistCandidate(candidate));
      this.itemsList.appendChild(card);
    });
  }

  async selectArtistCandidate(candidate) {
    try {
      this.emptyTitle.textContent = "Loading songs...";
      this.emptyDesc.textContent = `Fetching ${candidate.name}'s catalog.`;
      this.emptyState.classList.remove("hidden");
      this.itemsList.classList.add("hidden");

      const token = ++this.searchPaging.token;
      Object.assign(this.searchPaging, { page: 0, hasMore: false, loading: false, failed: false });
      const response = await fetch(
        `${API_BASE}/artist-songs?channel_id=${encodeURIComponent(candidate.id)}`
      );
      if (!response.ok) throw new Error("Artist songs request failed");

      const payload = await response.json();
      if (token !== this.searchPaging.token) return;
      // Backfill the name/thumbnail the user actually clicked, in case the
      // backend didn't have them handy for a directly-picked channel id.
      if (payload && payload.artist && !payload.artist.name) {
        payload.artist.name = candidate.name;
        payload.artist.thumbnail = candidate.thumbnail;
      }
      this.handleSearchPayload(payload, `No songs found for ${candidate.name}.`);
    } catch (err) {
      console.error("Artist songs error:", err);
      this.emptyTitle.textContent = "Couldn't load songs";
      this.emptyDesc.textContent = "Ensure backend server is active (restart the program if this stays)";
    }
  }

  renderSearchResults(results) {
    const artistName = this.viewingArtist && this.viewingArtist.name;
    this.syncSidebarTabs();
    this.sidebarTitle.textContent = artistName ? `Songs by ${artistName}` : "Search Results";
    this.sidebarSubtitle.textContent = artistName
      ? "From this artist's YouTube Music catalog"
      : "YouTube Music matches";
    this.itemCount.textContent = results.length;
    this.itemsList.innerHTML = "";

    // Only offer a way back if we actually came from a disambiguation step
    // with more than one option -- an auto-resolved single-artist match has
    // nothing to go "back" to.
    if (this.viewingArtist && this.lastArtistCandidates && this.lastArtistCandidates.length > 1) {
      const backRow = document.createElement("li");
      backRow.className = "artist-back-row";
      backRow.textContent = "\u2190 Back to artist results";
      backRow.addEventListener("click", () => {
        this.currentSearchView = "candidates";
        this.renderArtistCandidates(this.lastArtistCandidates);
      });
      this.itemsList.appendChild(backRow);
    }

    results.forEach((item) => this.itemsList.appendChild(this.buildResultCard(item)));
    this.renderLoadMoreRow();
  }

  buildResultCard(item) {
    const card = document.createElement("li");
    card.className = "result-card";
    card.style.display = "flex";
    card.style.alignItems = "center";
    card.style.justifyContent = "space-between";
    card.style.padding = "10px 14px";
    card.style.marginBottom = "8px";
    card.style.backgroundColor = "#1e1e1e";
    card.style.borderRadius = "8px";

    const leftBlock = document.createElement("div");
    leftBlock.style.display = "flex";
    leftBlock.style.alignItems = "center";
    leftBlock.style.gap = "12px";
    leftBlock.style.minWidth = "0";

    if (item.thumbnail) {
      const img = document.createElement("img");
      img.src = item.thumbnail;
      img.loading = "lazy";
      img.alt = "";
      img.addEventListener("error", () => { img.style.visibility = "hidden"; }, { once: true });
      img.style.width = "48px";
      img.style.height = "48px";
      img.style.borderRadius = "4px";
      img.style.objectFit = "cover";
      img.style.flexShrink = "0";
      leftBlock.appendChild(img);
    }

    const details = document.createElement("div");
    details.className = "search-result-details";
    details.style.minWidth = "0";
    const ready = item.is_generated
      ? ' <span class="result-badge-local" title="Already generated on this computer">Ready</span>' : "";
    details.innerHTML = `
      <div class="result-title" style="color: #ffffff; font-weight: 600; font-size: 14px;" title="${this.esc(item.title)}">${this.esc(item.title)}${ready}</div>
      <div style="color: #aaaaaa; font-size: 12px; margin-top: 2px;">${this.esc(item.artist)}</div>
      <div style="color: #777777; font-size: 11px; margin-top: 2px;">${this.esc(item.duration || "YouTube")}</div>
    `;
    leftBlock.appendChild(details);

    // Split button: Generate / Play / Refetch (see splitbutton.js, songSplitButton())
    const btn = this.songSplitButton(item).el;

    card.appendChild(leftBlock);
    card.appendChild(btn);
    this.maybeCheckKaraoke(item, card);
    return card;
  }

  // ---- "load more" at the bottom of the search list (infinite scroll + a button fallback) ----
  renderLoadMoreRow() {
    if (this._loadMoreRow && this._loadMoreRow.isConnected) this._loadMoreRow.remove();
    this._loadMoreRow = null;
    const pg = this.searchPaging;
    if (!pg.hasMore && !pg.failed) {
      if (this.searchResults.length >= 10) {
        const end = document.createElement("li");
        end.className = "load-more-row is-end";
        end.textContent = "No more results";
        this.itemsList.appendChild(end);
        this._loadMoreRow = end;
      }
      return;
    }
    const row = document.createElement("li");
    row.className = "load-more-row";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "secondary-btn load-more-btn";
    btn.textContent = pg.loading ? "Loading more..." : (pg.failed ? "Couldn't load more - try again" : "Load more results");
    btn.disabled = pg.loading;
    btn.addEventListener("click", () => this.loadMoreResults(true));
    row.appendChild(btn);
    this.itemsList.appendChild(row);
    this._loadMoreRow = row;
    this.observeLoadMore(row);
  }

  observeLoadMore(row) {
    if (!("IntersectionObserver" in window)) return;
    if (!this._loadMoreObserver) {
      this._loadMoreObserver = new IntersectionObserver((entries) => {
        if (entries.some((e) => e.isIntersecting)) this.loadMoreResults(false);
      }, { root: this.itemsList, rootMargin: "0px 0px 240px 0px" });
    }
    this._loadMoreObserver.disconnect();
    this._loadMoreObserver.observe(row);
  }

  // `manual`: the button was clicked (also retries after a failure; scrolling does not).
  async loadMoreResults(manual) {
    const pg = this.searchPaging;
    if (pg.loading || this.viewMode !== "search" || this.currentSearchView !== "tracks") return;
    if (!pg.hasMore || (pg.failed && !manual)) return;
    pg.loading = true;
    pg.failed = false;
    this.renderLoadMoreRow();
    const token = pg.token;
    const next = pg.page + 1;
    const url = this.viewingArtist && this.viewingArtist.id
      ? `${API_BASE}/artist-songs?channel_id=${encodeURIComponent(this.viewingArtist.id)}&page=${next}`
      : `${API_BASE}/search?q=${encodeURIComponent(pg.query)}&mode=${encodeURIComponent(pg.mode)}&page=${next}`;
    try {
      const response = await fetch(url);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const payload = await response.json();
      if (token !== pg.token) return;                         // the user started another search meanwhile
      const known = new Set(this.searchResults.map((r) => r.id));
      const fresh = (payload.tracks || []).filter((t) => !known.has(t.id));
      pg.page = next;
      pg.hasMore = !!payload.has_more && fresh.length > 0;
      this.searchResults.push(...fresh);
      this.itemCount.textContent = this.searchResults.length;
      if (this._loadMoreRow && this._loadMoreRow.isConnected) this._loadMoreRow.remove();
      fresh.forEach((item) => this.itemsList.appendChild(this.buildResultCard(item)));
      window.appLog && window.appLog.info("fetch", `Search page ${next + 1}: ${fresh.length} more result(s)`);
    } catch (err) {
      if (token !== pg.token) return;
      pg.failed = true;
      window.appLog && window.appLog.warn("fetch", `Loading more results failed: ${err.message || err}`);
    } finally {
      if (token === pg.token) {
        pg.loading = false;
        if (this.viewMode === "search" && this.currentSearchView === "tracks") this.renderLoadMoreRow();
      }
    }
  }

  /**
   * Progressive enrichment: /api/search deliberately does NOT check karaoke
   * availability for most rows inline anymore (that used to mean up to
   * ~15-20 extra YouTube searches before the FIRST result appeared). Instead
   * each row checks for itself, right after it's already on screen, and
   * upgrades its own button in place when a pre-made karaoke version turns
   * up -- the list is interactive immediately and rows individually get
   * faster/better as their checks resolve, instead of the whole list
   * blocking on all of them up front.
   */
  maybeCheckKaraoke(item, card) {
    if (!item.karaoke_check_pending || item._karaokeQueued) return;
    item._karaokeQueued = true;
    this._karaokeQueue.push(() => this.runKaraokeCheck(item, card));
    this.pumpKaraokeChecks();
  }

  // Every check costs YouTube searches: run 3 at a time instead of one per row all at once.
  pumpKaraokeChecks() {
    while (this._karaokeActive < 3 && this._karaokeQueue.length) {
      const task = this._karaokeQueue.shift();
      this._karaokeActive++;
      Promise.resolve()
        .then(task)
        .catch(() => {})
        .finally(() => {
          this._karaokeActive--;
          this.pumpKaraokeChecks();
        });
    }
  }

  runKaraokeCheck(item, card) {
    item._karaokeQueued = false;
    if (!card.isConnected) return null;                      // the list was replaced meanwhile
    const durationParam = item.duration_seconds ? `&duration=${encodeURIComponent(item.duration_seconds)}` : "";
    return fetch(`${API_BASE}/karaoke-check?artist=${encodeURIComponent(item.artist)}&title=${encodeURIComponent(item.title)}${durationParam}&tier=${this.settings.accuracyTier}`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        item.karaoke_check_pending = false;
        if (!data || !data.found) return;
        item.original_url = item.original_url || item.url;   // keep the studio track for verification
        item.url = data.url;
        item.action = "play";
        item.is_existing_karaoke = true;
        item.karaoke_kind = data.kind;
        this.refreshResultCard(card, item);
      })
      .catch(() => {
        item.karaoke_check_pending = false;
      });
  }

  refreshResultCard(card, item) {
    if (!card.isConnected) return; // the list may have re-rendered since the check started
    if (item._split) item._split.refresh();      // the "karaoke found" highlight lives in the split button
    const details = card.querySelector(".search-result-details");
    if (details && !details.querySelector(".result-badge-karaoke")) {
      const badge = document.createElement("div");
      badge.className = "result-badge-karaoke";
      badge.textContent = "Karaoke version found";
      details.appendChild(badge);
    }
  }

  // ---- split button helpers (Generate / Play / Refetch) --------------------------------
  songKey(artist, title) {
    return `${String(artist || "").trim().toLowerCase()}|${String(title || "").trim().toLowerCase()}`;
  }

  findQueueTrack(item) {
    const key = this.songKey(item.artist, item.title);
    const sel = item.separator_selection || null;
    return this.queue.find((t) => this.songKey(t.artist, t.title) === key &&
      (!sel || !t.separator_selection || t.separator_selection === sel)) || null;
  }

  // What each action may do right now. `primary` is what the main half of the button does.
  songActionState(item) {
    const existing = this.findQueueTrack(item);
    const working = !!item._busy || (!!existing && existing.status === "processing");
    const ready = !!existing && existing.status === "ready";
    const playable = ready || !!item.is_generated;
    const disabled = {};
    if (!playable) disabled.play = "Not generated yet. Use Generate first.";
    return {
      primary: playable ? "play" : "generate",
      busy: working, busyLabel: "Working...", busyReason: "This song is being processed.",
      disabled,
      hot: !!item.is_existing_karaoke && !playable,        // a ready-made karaoke version was found
    };
  }

  songSplitButton(item, extraActions) {
    const sb = window.SplitButton.create({
      actions: [
        { id: "generate", label: "Generate", hint: "Download, separate and fetch lyrics (reuses a local copy)" },
        { id: "play", label: "Play", hint: "Play the ready song without regenerating" },
        { id: "refetch", label: "Refetch", hint: "Skip the local copy and fetch the lyrics fresh" },
      ],
      getState: () => this.songActionState(item),
      onSelect: (action) => this.runSongAction(action, item),
    });
    item._split = sb;
    this._splits = this._splits || new Set();
    this._splits.add(sb);
    return sb;
  }

  refreshSplitButtons() {
    (this._splits || new Set()).forEach((sb) => {
      if (!sb.el.isConnected) this._splits.delete(sb);
      else sb.refresh();
    });
  }

  runSongAction(action, item) {
    if (action === "play") return this.playSongItem(item);
    return this.handleSongAction(item, { mode: action === "refetch" ? "refetch" : "generate" });
  }

  // Play: never starts the pipeline. Resumes/starts a ready queue entry, or loads the local copy.
  async playSongItem(item) {
    const existing = this.findQueueTrack(item);
    if (existing && existing.status === "ready") {
      const index = this.queue.indexOf(existing);
      if (index === this.currentTrackIndex) {
        if (this.audio.paused) this.audio.play().catch((err) => console.warn("Playback could not start:", err));
        window.appLog && window.appLog.info("playback", `Resume: ${existing.artist} - ${existing.title}`);
      } else {
        this.playTrackAtIndex(index);
      }
      return;
    }
    if (item.is_generated && this.library) return this.library.playLocal(item);
    this.showToast("Nothing to play yet. Use Generate first.", "warn");
  }

  async handleSongAction(item, opts = {}) {
    const refetch = opts.mode === "refetch";
    const existing = this.findQueueTrack(item);
    if (item._busy || (existing && existing.status === "processing")) {
      this.showToast("This song is already being processed.", "warn");
      return;
    }
    item._busy = true;
    const separatorSelection = item.separator_selection || this.separatorSelect.value || "local:primary";
    const separatorLabel = item.separator_label || this.selectedSeparatorLabel();
    this.emptyTitle.textContent = "Processing Track...";
    this.emptyDesc.textContent = item.is_existing_karaoke
      ? "Downloading existing karaoke track & fetching lyrics..."
      : `Separating stems & aligning lyrics (${separatorLabel})`;

    // Re-use the queue entry of the same song (Refetch / second Generate) instead of adding a duplicate.
    const { _busy, _split, ...plain } = item;
    const previousStatus = existing ? existing.status : null;
    let queuedTrack = existing;
    if (queuedTrack) {
      queuedTrack.status = "processing";
      queuedTrack.error = null;
    } else {
      queuedTrack = {
        ...plain,
        status: "processing",
        separator_selection: separatorSelection,
        separator_label: item.is_existing_karaoke ? "Existing Karaoke" : separatorLabel,
      };
      this.queue.push(queuedTrack);
    }
    this.renderQueueView({ keepView: true });
    this.refreshSplitButtons();
    const label = `${item.artist} - ${item.title}`;
    window.appLog && window.appLog.info("generation", `${refetch ? "Refetch" : "Generate"} requested for "${label}" ` +
      `(quality ${this.constructor.ACCURACY_LABELS[this.settings.accuracyTier]}, ${separatorLabel})`);

    try {
      const response = await fetch(`${API_BASE}/process`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          url: item.url || (queuedTrack && queuedTrack.url) || "local://library",
          artist: item.artist,
          title: item.title,
          duration_seconds: item.duration_seconds,
          separator_selection: separatorSelection,
          is_existing_karaoke: !!item.is_existing_karaoke,
          accuracy_tier: this.settings.accuracyTier,
          original_url: item.original_url || null,
          force_romanization: !!this.settings.forceRomanization,
          force_refresh: refetch
        })
      });

      if (!response.ok) {
        const failure = await response.json().catch(() => ({}));
        throw new Error(failure.error || "Processing failed");
      }

      const processedData = await response.json();
      queuedTrack.status = "ready";
      queuedTrack.audio_url = `${API_BASE}/audio?path=${encodeURIComponent(processedData.tracks.instrumental)}`;
      queuedTrack.vocal_url = processedData.tracks.vocal
        ? `${API_BASE}/audio?path=${encodeURIComponent(processedData.tracks.vocal)}` : null;
      queuedTrack.lyrics = processedData.lyrics;
      queuedTrack.processing = processedData.processing || null;
      queuedTrack.separator_selection = processedData.separator_selection || separatorSelection;
      queuedTrack.separator_label = processedData.separator_label || separatorLabel;
      queuedTrack.is_generated = true;
      item.is_generated = true;
      window.appLog && window.appLog.info("generation", `${refetch ? "Refetch" : "Generate"} finished for "${label}" ` +
        `(${processedData.processing && processedData.processing.cached ? "from local copy" : "fresh"}, ` +
        `lyrics: ${(processedData.lyrics && processedData.lyrics.source) || "none"})`);

      const index = this.queue.indexOf(queuedTrack);
      if (this.currentTrackIndex === -1) {
        this.playTrackAtIndex(index);
      } else if (index === this.currentTrackIndex) {
        // the song that is playing got fresh lyrics: swap them in without restarting the audio
        this.clearLyricsOverride();
        this.parseAndRenderLyrics(queuedTrack.lyrics);
        this.renderQueueView({ keepView: true });
      } else {
        this.renderQueueView({ keepView: true });
        this.showToast(`"${item.title}" is ready - it's waiting in your queue.`);
      }
    } catch (err) {
      console.error("Processing launch failed:", err);
      window.appLog && window.appLog.error("generation", `${refetch ? "Refetch" : "Generate"} failed for "${label}": ${err.message || err}`);
      if (previousStatus === "ready") {
        queuedTrack.status = "ready";                   // the old copy is still fine; just report the failure
        this.showToast(`${refetch ? "Refetch" : "Generate"} failed: ${err.message || "Processing failed"}`, "error");
      } else {
        queuedTrack.status = "error";
        queuedTrack.error = err.message || "Processing failed";
      }
      this.renderQueueView({ keepView: true });
    } finally {
      item._busy = false;
      this.refreshSplitButtons();
    }
  }

  renderQueueView(opts = {}) {
    // Background updates (a song finished, playback moved on) must not yank the user out of
    // the Library / Search tab they are looking at.
    if (opts.keepView && this.viewMode === "library") {
      if (this.library) this.library.refreshStates();
      return;
    }
    this.viewMode = "queue";
    this.syncSidebarTabs();
    this.sidebarTitle.textContent = "Queue";
    this.sidebarSubtitle.textContent = "Your upcoming songs";
    this.itemCount.textContent = this.queue.length;

    if (this.queue.length === 0) {
      this.emptyTitle.textContent = "Queue is empty";
      this.emptyDesc.textContent = "Search for a song to fill this window.";
      this.emptyState.classList.remove("hidden");
      this.itemsList.classList.add("hidden");
    } else {
      this.emptyState.classList.add("hidden");
      this.itemsList.classList.remove("hidden");
      this.itemsList.innerHTML = "";

      this.queue.forEach((item, index) => {
        const card = document.createElement("li");
        card.style.display = "flex";
        card.style.alignItems = "center";
        card.style.justifyContent = "space-between";
        card.style.padding = "10px 14px";
        card.style.marginBottom = "8px";
        card.style.backgroundColor = index === this.currentTrackIndex ? "#2c3e50" : "#1e1e1e";
        card.style.borderRadius = "8px";

        const separatorText = item.separator_label ? ` • ${item.separator_label}` : "";
        const statusText = item.error || `${item.status || "queued"}${separatorText}`;
        card.innerHTML = `
          <div>
            <div style="color: #ffffff; font-weight: 600; font-size: 14px;">${this.esc(item.title)}</div>
            <div style="color: #aaaaaa; font-size: 12px; margin-top: 2px;">${this.esc(item.artist)}</div>
          </div>
          <span style="font-size: 11px; padding: 4px 8px; border-radius: 4px; background: #333; color: #fff; max-width: 46%; text-align: right;">
            ${this.esc(statusText)}
          </span>
        `;

        card.addEventListener("click", () => {
          if (item.status === "ready") this.playTrackAtIndex(index);
        });

        this.itemsList.appendChild(card);
      });
    }
  }

  playTrackAtIndex(index) {
    if (index < 0 || index >= this.queue.length) return;

    this.stopSyncLoop();
    this.audio.pause();
    this.vocalAudio.pause();
    this.currentTrackIndex = index;
    const track = this.queue[index];

    this.trackTitle.textContent = track.title;
    this.trackArtist.textContent = track.artist;
    this.activeLineIndex = -1;
    this.loadTrackOffset();

    if (track.audio_url) {
      this.audio.src = track.audio_url;
      this.audio.currentTime = 0;
      this.audio.load();
      if (track.vocal_url) {
        this.vocalAudio.src = track.vocal_url;
        this.vocalAudio.load();
      } else {
        this.vocalAudio.removeAttribute("src");
      }

      this.progressSeek.value = 0;
      this.progressSeek.max = 0;
      this.progressSeek.disabled = true;
      this.progressCurrent.textContent = "00:00";
      this.progressTotal.textContent = "00:00";
      this.timeDisplay.textContent = "00:00 / 00:00";

      this.parseAndRenderLyrics(track.lyrics);
      this.applyPlaybackSettings(false);
      window.appLog && window.appLog.info("playback", `Loading "${track.artist} - ${track.title}"` +
        `${track.from_library ? " (local library)" : ""}`);
      this.audio.play().catch((err) => {
        console.warn("Autoplay was blocked; use the Play button to start:", err);
        window.appLog && window.appLog.warn("playback", `Autoplay blocked for "${track.title}": press Play`);
      });
    } else {
      window.appLog && window.appLog.warn("playback", `"${track.title}" has no audio to play`);
    }

    this.renderQueueView({ keepView: true });
  }

  togglePlay() {
    if (!this.audio.src) return;
    if (this.audio.paused) {
      this.audio.play().catch((err) => {
        console.warn("Playback could not start:", err);
      });
    } else {
      this.audio.pause();
    }
  }

  playNextTrack() {
    if (this.currentTrackIndex + 1 < this.queue.length) {
      this.playTrackAtIndex(this.currentTrackIndex + 1);
    }
  }

  playPreviousTrack() {
    if (this.currentTrackIndex - 1 >= 0) {
      this.playTrackAtIndex(this.currentTrackIndex - 1);
    }
  }

  seekFromProgressControl() {
    const duration = this.getDuration();
    if (!duration || !Number.isFinite(duration)) return;

    const target = this.clamp(Number(this.progressSeek.value), 0, duration);
    try {
      this.audio.currentTime = target;
    } catch (err) {
      return;
    }

    this.updateProgressBar();
    this.syncStep();
  }

  seekBy(deltaSeconds) {
    const duration = this.getDuration();
    if (!duration) return;
    const current = Number.isFinite(this.audio.currentTime) ? this.audio.currentTime : 0;
    this.audio.currentTime = this.clamp(current + deltaSeconds, 0, duration);
    this.updateProgressBar();
    this.syncStep();
  }

  seekToLine(index) {
    const line = this.lyricsData[index];
    if (!line || !Number.isFinite(line.startTime)) return;
    const target = line.startTime + (this.settings.lyricsOffsetMs / 1000);
    this.seekTo(target);
  }

  seekToWord(word) {
    if (!word || !Number.isFinite(word.start)) return;
    const target = word.start + (this.settings.lyricsOffsetMs / 1000);
    this.seekTo(target);
  }

  seekTo(seconds) {
    const duration = this.getDuration();
    const safeSeconds = Number.isFinite(seconds) ? seconds : 0;
    this.audio.currentTime = duration ? this.clamp(safeSeconds, 0, duration) : Math.max(0, safeSeconds);
    this.updateProgressBar();
    this.syncStep();
  }

  getDuration() {
    return Number.isFinite(this.audio.duration) && this.audio.duration > 0 ? this.audio.duration : 0;
  }

  formatTime(seconds) {
    if (!Number.isFinite(seconds) || seconds < 0) return "00:00";
    const totalSeconds = Math.floor(seconds);
    const hours = Math.floor(totalSeconds / 3600);
    const minutes = Math.floor((totalSeconds % 3600) / 60);
    const secs = totalSeconds % 60;

    if (hours > 0) {
      return `${hours}:${minutes.toString().padStart(2, "0")}:${secs.toString().padStart(2, "0")}`;
    }
    return `${minutes}:${secs.toString().padStart(2, "0")}`;
  }

  updateProgressBar() {
    const duration = this.getDuration();
    const current = Number.isFinite(this.audio.currentTime) && this.audio.currentTime >= 0
      ? this.audio.currentTime
      : 0;

    if (!duration) {
      this.progressSeek.disabled = true;
      this.progressSeek.max = 0;
      this.progressSeek.value = 0;
      this.progressSeek.style.setProperty("--progress", "0%");
      this.progressCurrent.textContent = this.formatTime(current);
      this.progressTotal.textContent = "00:00";
      this.timeDisplay.textContent = `${this.formatTime(current)} / 00:00`;
      return;
    }

    const safeCurrent = this.clamp(current, 0, duration);
    const pct = (safeCurrent / duration) * 100;

    this.progressSeek.disabled = false;
    this.progressSeek.max = duration;
    if (!this.userSeeking) {
      this.progressSeek.value = safeCurrent;
    }
    this.progressSeek.style.setProperty("--progress", `${pct}%`);

    const currentLabel = this.formatTime(safeCurrent);
    const totalLabel = this.formatTime(duration);

    this.progressCurrent.textContent = currentLabel;
    this.progressTotal.textContent = totalLabel;
    this.timeDisplay.textContent = `${currentLabel} / ${totalLabel}`;
  }

  updatePlayIcon(isPlaying) {
    if (isPlaying) {
      this.playIcon.innerHTML = `<path d="M6 19h4V5H6v14zm8-14v14h4V5h-4z"/>`;
      this.btnPlay.title = "Pause";
      this.btnPlay.setAttribute("aria-label", "Pause");
    } else {
      this.playIcon.innerHTML = `<path d="M8 5v14l11-7z"/>`;
      this.btnPlay.title = "Play";
      this.btnPlay.setAttribute("aria-label", "Play");
    }
  }

  lyricsOverrideKey() {
    const track = this.queue[this.currentTrackIndex];
    if (!track) return "";
    const identity = track.id || `${track.artist || ""}|${track.title || ""}`;
    return `ytkaraoke-lyrics:${identity}`;
  }

  loadLyricsOverride(lines) {
    const key = this.lyricsOverrideKey();
    if (!key) return lines;

    try {
      const stored = JSON.parse(localStorage.getItem(key) || "null");
      if (!Array.isArray(stored) || stored.length !== lines.length) {
        return lines;
      }

      return lines.map((line, index) => {
        const text = typeof stored[index] === "string" ? stored[index] : line.text;
        // Edited text no longer matches the timed words -> re-estimate them.
        return text === line.text ? line : { ...line, text, words: [], bg: [], edited: true };
      });
    } catch (err) {
      return lines;
    }
  }

  saveLyricsOverride(lines) {
    const key = this.lyricsOverrideKey();
    if (!key) return;

    try {
      localStorage.setItem(key, JSON.stringify(lines.map((line) => line.text)));
    } catch (err) {
      // Lyrics persistence is optional.
    }
  }

  clearLyricsOverride() {
    const key = this.lyricsOverrideKey();
    if (!key) return;
    try {
      localStorage.removeItem(key);
    } catch (err) {
      // Ignore storage failures.
    }
  }

  // ---------------------------------------------------------------------
  // Lyrics rendering
  // ---------------------------------------------------------------------

  // Rough sung length of a word (syllable groups + a little for length) --
  // used only when the backend could not supply real word timing.
  wordWeight(word) {
    if (/[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]/.test(word)) {
      return Math.max(1, (word.match(/[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]/g) || []).length);
    }
    const letters = word.replace(/[^\p{L}\p{N}]/gu, "");
    if (!letters) return 0.5;
    const groups = (letters.match(/[aeiouyäöüàáâãåæèéêëìíîïòóôõøùúûœ]+/gi) || []).length;
    return Math.max(1, groups) + 0.12 * letters.length;
  }

  estimateWords(text, start, end, nextStart) {
    const tokens = String(text || "").split(/\s+/).filter(Boolean);
    if (!tokens.length) return [];
    const weights = tokens.map((t) => this.wordWeight(t));
    const total = weights.reduce((a, b) => a + b, 0);
    const natural = Math.max(0.8, total * 0.3);
    let available = null;
    [end, nextStart].forEach((c) => {
      if (Number.isFinite(c) && c > start) {
        available = available === null ? c - start : Math.min(available, c - start);
      }
    });
    let span = available === null ? natural : Math.min(natural, available);
    span = Math.max(span, 0.2 * tokens.length);
    let cursor = start;
    return tokens.map((token, i) => {
      const dur = (span * weights[i]) / total;
      const w = { word: token, start: cursor, end: cursor + dur, estimated: true };
      cursor += dur;
      return w;
    });
  }

  // "(ooh yeah)" inside a lead line -> background vocal words.
  partitionBackground(words) {
    const lead = [];
    const back = [];
    let depth = 0;
    words.forEach((w) => {
      const opens = (w.word.match(/[(\[]/g) || []).length;
      const closes = (w.word.match(/[)\]]/g) || []).length;
      const inside = depth > 0 || opens > 0;
      depth = Math.max(0, depth + opens - closes);
      const clean = w.word.replace(/[()\[\]]/g, "");
      if (!clean) return;
      (inside ? back : lead).push({ ...w, word: clean });
    });
    return { lead, back };
  }

  normalizeWordList(list) {
    if (!Array.isArray(list)) return [];
    return list
      .map((w) => ({
        word: String(w.word ?? w.text ?? "").trim(),
        start: Number(w.start),
        end: Number(w.end),
        estimated: w.confidence === 0 || w.estimated === true,
        noSpace: w.sp === false || w.noSpace === true,
        rom: typeof w.rom === "string" && w.rom.trim() ? w.rom.trim() : null,    // Latin reading (backend)
        chars: Array.isArray(w.chars) ? w.chars : null                           // optional per-character timing
      }))
      .filter((w) => w.word && Number.isFinite(w.start) && Number.isFinite(w.end));
  }

  parseAndRenderLyrics(lyricsPayload, opts = {}) {
    this.lyricsContainer.innerHTML = "";
    this.lyricsData = [];
    this.rawLyricsLines = [];
    this.activeLineIndex = -1;
    this._layoutKey = "";
    this.countdownEl.classList.add("hidden");

    if (!lyricsPayload) {
      this.lyricsSource = "";
      this.updateLyricsEditorState();
      this.applyLyricsSettings();
      return;
    }

    let lines = [];
    let alignments = [];

    if (Array.isArray(lyricsPayload)) {
      lines = lyricsPayload;
    } else {
      lines = Array.isArray(lyricsPayload.lyrics) ? lyricsPayload.lyrics : [];
      alignments = Array.isArray(lyricsPayload.alignments) ? lyricsPayload.alignments : [];
    }

    this.lyricsSource = Array.isArray(lyricsPayload)
      ? "lyrics payload"
      : (lyricsPayload.source || "lyrics pipeline");

    this.rawLyricsLines = this.loadLyricsOverride(
      lines
        .filter((line) => line && typeof line.text === "string")
        .map((line) => ({
          time: Number.isFinite(Number(line.time)) ? Number(line.time) : 0,
          end: Number.isFinite(Number(line.end)) ? Number(line.end) : null,
          text: line.text,
          agent: line.agent || null,
          words: this.normalizeWordList(line.words),
          bg: this.normalizeWordList(Array.isArray(line.bg) ? line.bg : (line.bg && line.bg.words)),
          edited: !!line.edited
        }))
    );

    const voices = new Map();   // singer tag -> "a" | "b" | "all"
    let alignmentIdx = 0;

    this.lyricsData = this.rawLyricsLines.map((line, lIdx) => {
      const nextLine = this.rawLyricsLines[lIdx + 1];
      const nextTime = nextLine ? nextLine.time : null;

      let mainWords = line.words;
      let bgWords = line.bg;

      if (!mainWords.length && !bgWords.length) {
        // Legacy cache (flat alignment list) before falling back to estimation.
        const tokens = line.text.split(/\s+/).filter(Boolean);
        const legacy = alignments.slice(alignmentIdx, alignmentIdx + tokens.length);
        const legacyOk = !line.edited && tokens.length > 0 && legacy.length === tokens.length &&
          legacy.every((a, i) => a && a.word && a.word.trim().toLowerCase() === tokens[i].toLowerCase() &&
            Number.isFinite(Number(a.start)) && Number.isFinite(Number(a.end)));
        let all;
        if (legacyOk) {
          all = legacy.map((a) => ({ word: a.word.trim(), start: Number(a.start), end: Number(a.end) }));
          alignmentIdx += tokens.length;
        } else {
          all = this.estimateWords(line.text, line.time, line.end, nextTime);
        }
        const split = this.partitionBackground(all);
        mainWords = split.lead;
        bgWords = split.back;
      }

      let voice = "a";
      if (line.agent) {
        if (/^v1\d{3}/.test(line.agent) || /group|all|chorus/i.test(line.agent)) {
          voice = "all";
        } else {
          if (!voices.has(line.agent)) voices.set(line.agent, voices.size === 0 ? "a" : "b");
          voice = voices.get(line.agent);
        }
      }

      const lineEl = document.createElement("div");
      lineEl.className = "lyric-line";
      lineEl.dataset.index = lIdx;
      lineEl.dataset.voice = voice;
      lineEl.addEventListener("click", (e) => {
        if (e.target.closest(".word-span")) return;
        this.seekToLine(lIdx);
      });

      // asRom: build the Latin-reading row (alongside mode) -- same tokens and timing as the original words
      const makeWords = (list, parent, extraClass, asRom = false) => list.map((w) => {
        const span = document.createElement("span");
        span.className = "word-span" + (extraClass ? ` ${extraClass}` : "");
        const shown = asRom ? (this.romOf(w) || w.word) : this.shownWord(w);
        const letters = this.fillWordSpan(span, w, shown, !w.noSpace);   // letters = null -> whole-word highlight
        span.addEventListener("click", (e) => {
          e.stopPropagation();
          this.seekToWord(w);
        });
        parent.appendChild(span);
        return { element: span, start: w.start, end: w.end, _p: -1, _live: false, letters, _lp: -2 };
      });

      let mainEl = null;
      let bgEl = null;
      let words = [];
      let bgList = [];
      let romList = [];
      if (mainWords.length) {
        mainEl = document.createElement("div");
        mainEl.className = "lyric-main";
        lineEl.appendChild(mainEl);
        words = makeWords(mainWords, mainEl);
        if (this.settings.forceRomanization && this.settings.romanizationMode === "alongside" &&
            mainWords.some((w) => this.romOf(w))) {
          const romEl = document.createElement("div");
          romEl.className = "lyric-rom";
          lineEl.appendChild(romEl);
          romList = makeWords(mainWords, romEl, "rom-word", true);
        }
      }
      if (bgWords.length) {
        bgEl = document.createElement("div");
        bgEl.className = "lyric-bg";
        lineEl.appendChild(bgEl);
        bgList = makeWords(bgWords, bgEl, "bg-word");
      }
      if (!mainEl && !bgEl) lineEl.classList.add("lyric-empty");
      if (!mainEl && bgEl) lineEl.classList.add("bg-only");

      const everyWord = mainWords.concat(bgWords);
      const firstStart = everyWord.length ? Math.min(...everyWord.map((w) => w.start)) : line.time;
      const lastEnd = everyWord.length ? Math.max(...everyWord.map((w) => w.end)) : (line.end ?? line.time + 3);

      this.lyricsContainer.appendChild(lineEl);

      return {
        element: lineEl,
        mainEl,
        bgEl,
        startTime: Math.min(line.time, firstStart),
        endTime: Math.max(lastEnd, line.end ?? 0) > (nextTime ?? Infinity)
          ? Math.max(lastEnd, Math.min(line.end ?? lastEnd, nextTime))
          : Math.max(lastEnd, line.end ?? lastEnd),
        voice,
        words,
        bgWords: bgList,
        romWords: romList,
        hasBg: bgList.length > 0
      };
    });

    this.renderLyricsEditor();
    this.lyricsSourceEl.textContent = this.lyricsSource || "Unknown source";
    this.applyLyricsSettings();

    if (!opts.skipRomFetch) {
      const wordCount = this.lyricsData.reduce((n, l) => n + l.words.length + l.bgWords.length, 0);
      window.appLog && window.appLog.info("playback", `Lyrics ready: ${this.lyricsData.length} line(s), ${wordCount} word(s) ` +
        `from ${this.lyricsSource || "unknown"}` +
        `${this.settings.letterSync ? ", letter-by-letter" : ""}${this.settings.forceRomanization ? ", romanised" : ""}`);
      this.ensureRomanization();         // words without a backend reading (edited / estimated lyrics)
      this.renderRomStatus();
    }
  }

  renderLyricsEditor() {
    this.lyricsEditor.value = this.rawLyricsLines.map((line) => line.text).join("\n");
    this.updateLyricsEditorState();
  }

  updateLyricsEditorState(status = "") {
    const count = this.rawLyricsLines.length;
    this.lyricsEditorCount.textContent = `${count} ${count === 1 ? "line" : "lines"}`;
    this.lyricsEditor.disabled = count === 0;
    this.btnApplyLyrics.disabled = count === 0;
    this.btnRevertLyrics.disabled = count === 0;
    this.lyricsSourceEl.textContent = this.lyricsSource || "No source loaded";
    this.lyricsEditorStatus.textContent = status;
  }

  applyEditedLyrics() {
    if (!this.rawLyricsLines.length) return;

    const editedLines = this.lyricsEditor.value.replace(/\r\n/g, "\n").split("\n");
    if (editedLines.length !== this.rawLyricsLines.length) {
      this.updateLyricsEditorState(
        `Keep exactly ${this.rawLyricsLines.length} lines so their existing timings stay attached.`
      );
      return;
    }

    const newLines = this.rawLyricsLines.map((line, index) => (
      editedLines[index] === line.text
        ? line
        : { ...line, text: editedLines[index], words: [], bg: [], edited: true }
    ));

    this.saveLyricsOverride(newLines);

    const track = this.queue[this.currentTrackIndex];
    if (track && track.lyrics && !Array.isArray(track.lyrics)) {
      track.lyrics = {
        ...track.lyrics,
        lyrics: newLines
      };
    }

    const mode = this.settings.lyricsMode;
    this.parseAndRenderLyrics({
      lyrics: newLines,
      source: this.lyricsSource || "custom"
    });
    this.settings.lyricsMode = mode;
    this.applyLyricsSettings();
    this.updateLyricsEditorState("Lyrics applied to the current track.");
  }

  revertEditedLyrics() {
    this.clearLyricsOverride();

    const track = this.queue[this.currentTrackIndex];
    if (track && track.lyrics) {
      this.parseAndRenderLyrics(track.lyrics);
      this.updateLyricsEditorState("Original lyrics restored.");
    } else {
      this.renderLyricsEditor();
      this.updateLyricsEditorState("Nothing to restore.");
    }
  }

  startSyncLoop() {
    this.stopSyncLoop();

    const update = () => {
      this.syncStep();
      this.animationFrameId = requestAnimationFrame(update);
    };

    this.animationFrameId = requestAnimationFrame(update);
  }

  stopSyncLoop() {
    if (this.animationFrameId) {
      cancelAnimationFrame(this.animationFrameId);
      this.animationFrameId = null;
    }
  }

  syncStep() {
    const currentTime = Number.isFinite(this.audio.currentTime) ? this.audio.currentTime : 0;
    const lyricTime = currentTime - (this.settings.lyricsOffsetMs / 1000);

    this.drawVisuals(currentTime);

    if (!this.lyricsData.length) return;

    const mode = this.settings.lyricsMode;
    const style = this.settings.lyricsStyle;
    const showWordProgress = mode === "word";
    const lines = this.lyricsData;
    const ov = style === "overload" ? this._ov : null;

    // --- word-level progress (DOM writes only when the value actually changed)
    const setProgress = (word, isRom) => {
      let progress = 0;
      if (showWordProgress) {
        if (lyricTime >= word.end) progress = 100;
        else if (lyricTime > word.start) progress = ((lyricTime - word.start) / Math.max(0.001, word.end - word.start)) * 100;
      }
      progress = this.clamp(progress, 0, 100);
      if (word.letters) this.updateLetters(word, lyricTime, progress);     // letter-by-letter (cheap when idle)
      if (Math.abs(progress - word._p) >= 0.5 || (progress === 0) !== (word._p === 0) || (progress === 100) !== (word._p === 100)) {
        word._p = progress;
        word.element.style.setProperty("--progress", `${progress.toFixed(1)}%`);
      }
      const live = showWordProgress && progress > 0 && progress < 100;
      if (live !== word._live) {
        word._live = live;
        word.element.classList.toggle("is-live", live);
        if (ov && !isRom) ov.onWordLive(word, live);
      }
      if (ov && !isRom && (progress >= 100) !== !!word._done) {
        word._done = progress >= 100;
        word.element.classList.toggle("ov-done", word._done);
      }
    };
    for (const line of lines) {
      line.words.forEach((w) => setProgress(w, false));
      line.bgWords.forEach((w) => setProgress(w, false));
      if (line.romWords.length) line.romWords.forEach((w) => setProgress(w, true));
    }

    // --- which line is current: last line that has started
    let active = -1;
    let lo = 0;
    let hi = lines.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (lines[mid].startTime <= lyricTime) { active = mid; lo = mid + 1; } else { hi = mid - 1; }
    }
    const finished = active >= 0 && lyricTime > lines[active].endTime + 1.2;
    const stageMode = style === "stage" || style === "party" || style === "overload";
    const showBg = this.settings.showBackground;

    const st = this.settings;
    const layoutKey = `${style}|${mode}|${showBg}|${active}|${finished}|${st.lineContextBefore}|${st.lineContextAfter}|${st.lineAnchor}`;
    if (layoutKey !== this._layoutKey) {
      this._layoutKey = layoutKey;
      this.lyricsContainer.dataset.style = style;
      this.visualizerEl.dataset.style = style;

      const primary = finished ? active + 1 : Math.max(active, 0);
      const secondary = primary + 1;
      // Line placement: how many lines stay visible around the current one (default = classic layout)
      const win = this.contextWindow(stageMode);
      const centre = stageMode ? primary : Math.max(active, 0);
      const wide = win.before > 0 || win.after > 1;

      lines.forEach((line, i) => {
        const el = line.element;
        const inWindow = i >= centre - win.before && i <= centre + win.after;
        el.classList.toggle("active", i === active && !finished);
        el.classList.toggle("past", i < active || (i === active && finished));
        el.classList.toggle("is-primary", stageMode && i === primary);
        el.classList.toggle("is-secondary", stageMode && i === secondary);
        el.classList.toggle("is-context", stageMode && inWindow && i !== primary && i !== secondary);
        el.classList.toggle("stage-hidden", stageMode && !inWindow);
        el.classList.toggle("ctx-far", !stageMode && win.custom && !inWindow);
        el.classList.toggle("is-waiting", stageMode && i === primary && (finished || active < 0));
        // the 2-slot alternation (even/odd order) only makes sense for the classic two-line stage
        el.style.order = stageMode && !wide ? String(i % 2) : "";
        el.classList.toggle("no-bg", !showBg);
      });

      if (ov) ov.onLayout(lines, primary, secondary, active, finished);

      if (!stageMode && this.settings.lyricsAutoscroll && mode !== "off" && active >= 0 && lines[active]) {
        this.scrollLineToAnchor(lines[active].element);
      }
      this.activeLineIndex = active;
    }

    this.updateCountdown(lyricTime, active, stageMode && mode !== "off");
  }

  // 3-2-1 dots before the first line and before every long instrumental break.
  updateCountdown(lyricTime, active, enabled) {
    const lines = this.lyricsData;
    const nextIdx = active + 1;
    let show = false;
    let remaining = 0;
    if (enabled && nextIdx < lines.length) {
      const nextStart = lines[nextIdx].startTime;
      const prevEnd = active >= 0 ? lines[active].endTime : 0;
      remaining = nextStart - lyricTime;
      const gap = nextStart - prevEnd;
      show = gap >= 5.5 && lyricTime >= prevEnd && remaining > 0.05 && remaining <= 4;
    }
    if (!show) {
      if (!this.countdownEl.classList.contains("hidden")) this.countdownEl.classList.add("hidden");
      return;
    }
    this.countdownEl.classList.remove("hidden");
    const dots = Math.min(3, Math.ceil(remaining));
    Array.from(this.countdownEl.children).forEach((dot, i) => dot.classList.toggle("on", i < dots));
    this.countdownEl.style.setProperty("--beat", (1 - (remaining % 1)).toFixed(2));
  }

  // ---------------------------------------------------------------------
  // Music-reactive background (Web Audio analyser on the playing track)
  // ---------------------------------------------------------------------
  ensureAudioGraph() {
    if (this._audioCtx || this._audioGraphFailed) {
      if (this._audioCtx && this._audioCtx.state === "suspended") this._audioCtx.resume().catch(() => {});
      return;
    }
    let source = null;
    try {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) throw new Error("Web Audio not available");
      const ctx = new Ctx();
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 512;
      analyser.smoothingTimeConstant = 0.78;
      source = ctx.createMediaElementSource(this.audio);
      source.connect(analyser);
      analyser.connect(ctx.destination);
      this._audioCtx = ctx;
      this._analyser = analyser;
      this._freq = new Uint8Array(analyser.frequencyBinCount);
    } catch (err) {
      console.warn("Reactive visuals unavailable:", err);
      this._audioGraphFailed = true;
      // never leave the element silenced because the graph was half-built
      try { if (source) source.connect(source.context.destination); } catch (e) { /* ignore */ }
    }
  }

  resizeVisualCanvas() {
    const rect = this.visualizerEl.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(1, Math.round(rect.width * dpr));
    const h = Math.max(1, Math.round(rect.height * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    return { w, h, dpr };
  }

  drawVisuals(currentTime) {
    const style = this.settings.lyricsStyle;
    const ctx = this.canvasCtx;
    if (!ctx) return;
    if (style === "overload" && this._ov) {
      this._ov.frame(currentTime, !this.audio.paused);
      return;
    }
    const active = this.settings.reactiveBg && style !== "stream" && this._analyser && !this.audio.paused;
    if (!active) {
      if (this._canvasDirty) {
        ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
        this._canvasDirty = false;
      }
      this.visualizerEl.style.setProperty("--energy", "0");
      return;
    }

    const { w, h } = this.resizeVisualCanvas();
    this._analyser.getByteFrequencyData(this._freq);
    const bins = this._freq.length;
    const avg = (from, to) => {
      let sum = 0;
      for (let i = from; i < to; i++) sum += this._freq[i];
      return sum / Math.max(1, to - from) / 255;
    };
    const bass = avg(1, 7);
    const mid = avg(7, Math.floor(bins * 0.3));
    this._energy = Math.max(bass, (this._energy || 0) * 0.9);
    const energy = this._energy;
    this.visualizerEl.style.setProperty("--energy", energy.toFixed(3));

    ctx.clearRect(0, 0, w, h);
    this._canvasDirty = true;
    const hue = (currentTime * 18) % 360;

    // pulsing glow
    const radius = Math.min(w, h) * (0.35 + energy * 0.35);
    const glow = ctx.createRadialGradient(w / 2, h * 0.55, 0, w / 2, h * 0.55, radius * 1.6);
    glow.addColorStop(0, `hsla(${hue}, 90%, 60%, ${0.12 + energy * 0.28})`);
    glow.addColorStop(1, "hsla(0, 0%, 0%, 0)");
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, w, h);

    // mirrored equaliser along the bottom edge
    const barCount = style === "party" ? 56 : 36;
    const step = Math.max(1, Math.floor((bins * 0.7) / barCount));
    const barW = w / barCount;
    for (let i = 0; i < barCount; i++) {
      const v = this._freq[i * step] / 255;
      const barH = Math.pow(v, 1.4) * h * (style === "party" ? 0.28 : 0.16);
      ctx.fillStyle = `hsla(${(hue + i * 4) % 360}, 90%, 62%, ${style === "party" ? 0.5 : 0.28})`;
      ctx.fillRect(i * barW + barW * 0.15, h - barH, barW * 0.7, barH);
    }

    // party: sparks launched on beats
    if (style === "party") {
      this._sparks = this._sparks || [];
      if (bass > 0.62 && bass - (this._lastBass || 0) > 0.06 && this._sparks.length < 90) {
        for (let i = 0; i < 6; i++) {
          this._sparks.push({
            x: Math.random() * w, y: h, vx: (Math.random() - 0.5) * 2.5,
            vy: -(2 + Math.random() * 5) * (h / 700), life: 1, hue: (hue + Math.random() * 90) % 360,
            r: (2 + Math.random() * 4) * (h / 700)
          });
        }
      }
      this._lastBass = bass;
      this._sparks = this._sparks.filter((s) => s.life > 0);
      this._sparks.forEach((s) => {
        s.x += s.vx; s.y += s.vy; s.life -= 0.012;
        ctx.fillStyle = `hsla(${s.hue}, 95%, 70%, ${Math.max(0, s.life) * 0.8})`;
        ctx.beginPath();
        ctx.arc(s.x, s.y, s.r, 0, Math.PI * 2);
        ctx.fill();
      });
    }
    void mid;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  window.app = new KaraokeApp();
});