const API_BASE = "http://127.0.0.1:8000/api";
const SETTINGS_KEY = "ytkaraoke-unlimited.ui-settings.v1";
const SIDEBAR_KEY = "ytkaraoke-unlimited.sidebar-collapsed";

class KaraokeApp {
  constructor() {
    this.audio = new Audio();
    this.audio.preload = "auto";
    this.audio.preservesPitch = true;
    this.audio.webkitPreservesPitch = true;

    this.lyricsContainer = document.getElementById("lyrics-container");
    this.lyricsData = [];
    this.rawLyricsLines = [];
    this.lyricsSource = "";
    this.activeLineIndex = -1;
    this.animationFrameId = null;
    this.userSeeking = false;

    this.queue = [];
    this.currentTrackIndex = -1;
    this.searchResults = [];
    this.viewMode = "queue";

    this.settings = {
      speed: 1,
      pitch: 0,
      lyricsOffsetMs: 0,
      lyricsMode: "word",
      lyricsAutoscroll: true
    };

    this.initDOM();
    this.loadSavedSettings();
    this.initEventListeners();
    this.applySidebarState();
    this.applyPlaybackSettings();
    this.applyLyricsSettings();
    this.loadSeparatorOptions();
  }

  initDOM() {
    this.appContainer = document.getElementById("app-container");
    this.sidebar = document.getElementById("sidebar");

    this.searchInput = document.getElementById("search-input");
    this.separatorSelect = document.getElementById("separator-select");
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

    this.searchInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        this.executeSearch();
      }
    });

    this.btnToggleView.addEventListener("click", () => {
      this.viewMode = this.viewMode === "queue" ? "search" : "queue";
      if (this.viewMode === "queue") {
        this.renderQueueView();
      } else {
        this.renderSearchResults(this.searchResults);
      }
    });

    this.btnToggleSidebar.addEventListener("click", () => this.toggleSidebar());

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
    });

    this.lyricsOffset.addEventListener("input", () => {
      const value = Number(this.lyricsOffset.value);
      this.settings.lyricsOffsetMs = Number.isFinite(value) ? Math.max(-50000, Math.min(50000, value)) : 0;
      this.lyricsOffset.value = this.settings.lyricsOffsetMs;
      this.saveSettings();
      this.syncStep();
    });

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

  clamp(value, min, max) {
    return Math.min(max, Math.max(min, value));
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
    this.settings.lyricsOffsetMs = this.clamp(Number(this.settings.lyricsOffsetMs) || 0, -5000, 5000);
    if (!["word", "line", "plain", "off"].includes(this.settings.lyricsMode)) {
      this.settings.lyricsMode = "word";
    }
    this.settings.lyricsAutoscroll = this.settings.lyricsAutoscroll !== false;
  }

  saveSettings() {
    try {
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(this.settings));
    } catch (err) {
      // Settings persistence is optional; never block playback.
    }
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
    this.lyricsContainer.dataset.mode = this.settings.lyricsMode;
    this.syncStep();
  }

  async loadSeparatorOptions() {
    try {
      const response = await fetch(`${API_BASE}/separators`);
      if (!response.ok) throw new Error("Could not load separator options");

      const payload = await response.json();
      const previousValue = this.separatorSelect.value;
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

  executeSearch() {
    const query = this.searchInput.value.trim();
    if (query.length > 0) {
      this.viewMode = "search";
      this.triggerSearch(query);
    }
  }

  async triggerSearch(query) {
    try {
      this.emptyTitle.textContent = "Searching...";
      this.emptyDesc.textContent = "Finding tracks & pre-existing karaoke versions.";
      this.emptyState.classList.remove("hidden");
      this.itemsList.classList.add("hidden");

      const response = await fetch(`${API_BASE}/search?q=${encodeURIComponent(query)}`);
      if (!response.ok) throw new Error("Backend search request failed");

      this.searchResults = await response.json();
      this.itemCount.textContent = this.searchResults.length;

      if (!this.searchResults || this.searchResults.length === 0) {
        this.emptyTitle.textContent = "No results found";
        this.emptyDesc.textContent = "Try searching with different artist or track names.";
        this.emptyState.classList.remove("hidden");
        this.itemsList.classList.add("hidden");
      } else {
        this.emptyState.classList.add("hidden");
        this.itemsList.classList.remove("hidden");
        this.renderSearchResults(this.searchResults);
      }
    } catch (err) {
      console.error("Search error:", err);
      this.emptyTitle.textContent = "Search failed";
      this.emptyDesc.textContent = "Ensure backend server is active at 127.0.0.1:8000";
    }
  }

  renderSearchResults(results) {
    this.sidebarTitle.textContent = "Search Results";
    this.sidebarSubtitle.textContent = "YouTube Music matches";
    this.itemCount.textContent = results.length;
    this.itemsList.innerHTML = "";

    results.forEach((item) => {
      const card = document.createElement("li");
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

      if (item.thumbnail) {
        const img = document.createElement("img");
        img.src = item.thumbnail;
        img.style.width = "48px";
        img.style.height = "48px";
        img.style.borderRadius = "4px";
        img.style.objectFit = "cover";
        leftBlock.appendChild(img);
      }

      const details = document.createElement("div");
      details.innerHTML = `
        <div style="color: #ffffff; font-weight: 600; font-size: 14px;">${item.title}</div>
        <div style="color: #aaaaaa; font-size: 12px; margin-top: 2px;">${item.artist}</div>
        <div style="color: #777777; font-size: 11px; margin-top: 2px;">${item.duration || "YouTube"}</div>
      `;
      leftBlock.appendChild(details);

      const btn = document.createElement("button");
      btn.style.padding = "8px 16px";
      btn.style.borderRadius = "6px";
      btn.style.border = "none";
      btn.style.cursor = "pointer";
      btn.style.fontWeight = "bold";

      if (item.action === "play") {
        btn.textContent = "Play";
        btn.style.backgroundColor = "#2e7d32";
        btn.style.color = "#ffffff";
      } else {
        btn.textContent = "Queue";
        btn.style.backgroundColor = "#3d3d3d";
        btn.style.color = "#ffffff";
      }

      btn.addEventListener("click", () => this.handleSongAction(item));

      card.appendChild(leftBlock);
      card.appendChild(btn);
      this.itemsList.appendChild(card);
    });
  }

  async handleSongAction(item) {
    const separatorSelection = this.separatorSelect.value || "local:primary";
    const separatorLabel = this.selectedSeparatorLabel();
    this.emptyTitle.textContent = "Processing Track...";
    this.emptyDesc.textContent = item.is_existing_karaoke
      ? "Downloading existing karaoke track & fetching lyrics..."
      : `Separating stems & aligning lyrics (${separatorLabel})`;

    const queuedTrack = {
      ...item,
      status: "processing",
      separator_selection: separatorSelection,
      separator_label: item.is_existing_karaoke ? "Existing Karaoke" : separatorLabel,
    };
    this.queue.push(queuedTrack);
    this.renderQueueView();

    try {
      const response = await fetch(`${API_BASE}/process`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          url: item.url,
          artist: item.artist,
          title: item.title,
          duration_seconds: item.duration_seconds,
          separator_selection: separatorSelection,
          is_existing_karaoke: !!item.is_existing_karaoke
        })
      });

      if (!response.ok) throw new Error("Processing failed");

      const processedData = await response.json();
      queuedTrack.status = "ready";
      queuedTrack.audio_url = `${API_BASE}/audio?path=${encodeURIComponent(processedData.tracks.instrumental)}`;
      queuedTrack.lyrics = processedData.lyrics;
      queuedTrack.separator_selection = processedData.separator_selection || separatorSelection;
      queuedTrack.separator_label = processedData.separator_label || separatorLabel;

      if (this.currentTrackIndex === -1) {
        this.playTrackAtIndex(this.queue.length - 1);
      } else {
        this.renderQueueView();
      }
    } catch (err) {
      console.error("Processing launch failed:", err);
      queuedTrack.status = "error";
      queuedTrack.error = err.message || "Processing failed";
      this.renderQueueView();
    }
  }

  renderQueueView() {
    this.viewMode = "queue";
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
            <div style="color: #ffffff; font-weight: 600; font-size: 14px;">${item.title}</div>
            <div style="color: #aaaaaa; font-size: 12px; margin-top: 2px;">${item.artist}</div>
          </div>
          <span style="font-size: 11px; padding: 4px 8px; border-radius: 4px; background: #333; color: #fff; max-width: 46%; text-align: right;">
            ${statusText}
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
    this.currentTrackIndex = index;
    const track = this.queue[index];

    this.trackTitle.textContent = track.title;
    this.trackArtist.textContent = track.artist;
    this.activeLineIndex = -1;

    if (track.audio_url) {
      this.audio.src = track.audio_url;
      this.audio.currentTime = 0;
      this.audio.load();

      this.progressSeek.value = 0;
      this.progressSeek.max = 0;
      this.progressSeek.disabled = true;
      this.progressCurrent.textContent = "00:00";
      this.progressTotal.textContent = "00:00";
      this.timeDisplay.textContent = "00:00 / 00:00";

      this.parseAndRenderLyrics(track.lyrics);
      this.applyPlaybackSettings(false);
      this.audio.play().catch((err) => {
        console.warn("Autoplay was blocked; use the Play button to start:", err);
      });
    }

    this.renderQueueView();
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

      return lines.map((line, index) => ({
        ...line,
        text: typeof stored[index] === "string" ? stored[index] : line.text
      }));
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

  parseAndRenderLyrics(lyricsPayload) {
    this.lyricsContainer.innerHTML = "";
    this.lyricsData = [];
    this.rawLyricsLines = [];
    this.activeLineIndex = -1;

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
          text: line.text,
          words: Array.isArray(line.words)
            ? line.words.map((word) => ({
                word: word.word ?? word.text ?? "",
                start: Number(word.start),
                end: Number(word.end)
              }))
            : []
        }))
    );

    let alignmentIdx = 0;

    this.lyricsData = this.rawLyricsLines.map((line, lIdx) => {
      const lineEl = document.createElement("div");
      lineEl.className = "lyric-line";
      lineEl.dataset.index = lIdx;

      lineEl.addEventListener("click", (e) => {
        if (e.target.closest(".word-span")) return;
        this.seekToLine(lIdx);
      });

      const wordsArray = line.text.split(/\s+/).filter(Boolean);
      const nextLineTime = this.rawLyricsLines[lIdx + 1]
        ? this.rawLyricsLines[lIdx + 1].time
        : line.time + 4.0;
      const lineDuration = Math.max(1.0, nextLineTime - line.time);
      const wordDuration = lineDuration / Math.max(1, wordsArray.length);
      const ownWords = line.words;
      const hasOwnWordTiming = ownWords.length === wordsArray.length &&
        ownWords.every((word) => Number.isFinite(word.start) && Number.isFinite(word.end));

      const words = wordsArray.map((wordText, wIdx) => {
        const span = document.createElement("span");
        span.className = "word-span";
        span.textContent = `${wordText} `;

        let wordTiming;
        if (hasOwnWordTiming) {
          wordTiming = ownWords[wIdx];
        } else {
          const legacyTiming = alignments[alignmentIdx];
          if (
            legacyTiming &&
            legacyTiming.word &&
            legacyTiming.word.trim().toLowerCase() === wordText.trim().toLowerCase() &&
            Number.isFinite(Number(legacyTiming.start)) &&
            Number.isFinite(Number(legacyTiming.end))
          ) {
            wordTiming = {
              start: Number(legacyTiming.start),
              end: Number(legacyTiming.end)
            };
            alignmentIdx++;
          } else {
            const start = line.time + wIdx * wordDuration;
            const end = start + wordDuration;
            wordTiming = { start, end };
          }
        }

        span.addEventListener("click", (e) => {
          e.stopPropagation();
          this.seekToWord(wordTiming);
        });

        lineEl.appendChild(span);

        return {
          element: span,
          start: wordTiming.start,
          end: wordTiming.end
        };
      });

      this.lyricsContainer.appendChild(lineEl);

      return {
        element: lineEl,
        startTime: line.time,
        words
      };
    });

    this.renderLyricsEditor();
    this.lyricsSourceEl.textContent = this.lyricsSource || "Unknown source";
    this.applyLyricsSettings();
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

    const newLines = this.rawLyricsLines.map((line, index) => ({
      ...line,
      text: editedLines[index]
    }));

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

    if (!this.lyricsData.length) return;

    const mode = this.settings.lyricsMode;
    const showWordProgress = mode === "word";

    this.lyricsData.forEach((line) => {
      line.words.forEach((word) => {
        let progress = 0;
        if (showWordProgress) {
          if (lyricTime >= word.end) {
            progress = 100;
          } else if (lyricTime > word.start) {
            progress = ((lyricTime - word.start) / Math.max(0.001, word.end - word.start)) * 100;
          }
        }

        word.element.style.setProperty(
          "--progress",
          `${this.clamp(progress, 0, 100)}%`
        );
      });
    });

    let newActiveIndex = -1;
    for (let i = 0; i < this.lyricsData.length; i++) {
      if (lyricTime >= this.lyricsData[i].startTime) {
        newActiveIndex = i;
      } else {
        break;
      }
    }

    if (newActiveIndex !== this.activeLineIndex) {
      if (this.activeLineIndex !== -1 && this.lyricsData[this.activeLineIndex]) {
        this.lyricsData[this.activeLineIndex].element.classList.remove("active");
      }

      if (newActiveIndex !== -1 && this.lyricsData[newActiveIndex]) {
        const activeEl = this.lyricsData[newActiveIndex].element;
        activeEl.classList.add("active");

        if (this.settings.lyricsAutoscroll && mode !== "off") {
          activeEl.scrollIntoView({ behavior: "smooth", block: "center" });
        }
      }

      this.activeLineIndex = newActiveIndex;
    }
  }
}

document.addEventListener("DOMContentLoaded", () => {
  window.app = new KaraokeApp();
});
