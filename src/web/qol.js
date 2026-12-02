// Quality-of-life extras for KaraokeApp (loaded after script.js / library.js, which they extend):
//   * keyboard shortcuts (press "?" for the list) with an on-screen display for live changes
//   * lyrics offset nudging ([ / ] / \) -- fix a song's sync while it plays
//   * master volume (Up / Down), fullscreen lyrics (F), hear-vocals toggle (V), next/previous (N / P)
//   * OS media keys + media overlay (Media Session API) and the song in the window title
//   * search history (recent searches as suggestions in the search box)
//   * queue editing: remove a song, play a song next
(() => {
  const P = KaraokeApp.prototype;
  const HISTORY_KEY = "ytkaraoke-unlimited.search-history";
  const HISTORY_MAX = 15;
  const OFFSET_STEP_MS = 50;
  const log = (level, cat, msg) => { if (window.appLog) window.appLog.event(level, cat, msg); };

  // ------------------------------------------------------------------ on-screen display
  // One element that is updated in place: holding "]" must not stack twenty toasts.
  P.osd = function osd(text) {
    let el = document.getElementById("qol-osd");
    if (!el) {
      el = document.createElement("div");
      el.id = "qol-osd";
      el.setAttribute("aria-live", "polite");
      (this.visualizerEl || document.body).appendChild(el);
    }
    el.textContent = text;
    el.classList.add("visible");
    clearTimeout(this._osdTimer);
    this._osdTimer = setTimeout(() => el.classList.remove("visible"), 1300);
  };

  // ------------------------------------------------------------------ lyrics offset
  P.setLyricsOffset = function setLyricsOffset(ms) {
    const value = Math.round(Number(ms) || 0);
    this.settings.lyricsOffsetMs = value;
    this.lyricsOffset.value = value;
    this.saveSettings();
    this.saveTrackOffset();
    this._layoutKey = "";
    this.syncStep();
    const sign = value > 0 ? "+" : "";
    this.osd(`Lyrics offset ${sign}${value} ms${value === 0 ? "" : value > 0 ? " (later)" : " (earlier)"}`);
  };

  P.nudgeLyricsOffset = function nudgeLyricsOffset(deltaMs) {
    this.setLyricsOffset((Number(this.settings.lyricsOffsetMs) || 0) + deltaMs);
  };

  // small -/+ buttons next to the Realignment field
  P.initOffsetButtons = function initOffsetButtons() {
    const field = this.lyricsOffset && this.lyricsOffset.parentElement;
    if (!field || field.querySelector(".offset-nudge")) return;
    const mk = (label, delta, title) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "offset-nudge";
      b.textContent = label;
      b.title = title;
      b.addEventListener("click", (e) => { e.preventDefault(); this.nudgeLyricsOffset(delta); });
      return b;
    };
    field.insertBefore(mk("−", -OFFSET_STEP_MS, "Lyrics 50 ms earlier ( [ )"), this.lyricsOffset);
    field.appendChild(mk("+", OFFSET_STEP_MS, "Lyrics 50 ms later ( ] )"));
  };

  // ------------------------------------------------------------------ volume
  P.applyMasterVolume = function applyMasterVolume() {
    const v = this.clamp(Number(this.settings.masterVolume ?? 1), 0, 1);
    this.settings.masterVolume = v;
    this.audio.volume = v;
  };

  P.changeVolume = function changeVolume(delta) {
    this.settings.masterVolume = this.clamp(Math.round(((Number(this.settings.masterVolume ?? 1)) + delta) * 100) / 100, 0, 1);
    this.applyMasterVolume();
    this.saveSettings();
    this.osd(`Volume ${Math.round(this.settings.masterVolume * 100)}%`);
  };

  // ------------------------------------------------------------------ fullscreen lyrics
  P.toggleFullscreen = function toggleFullscreen() {
    const target = this.visualizerEl || document.documentElement;
    if (document.fullscreenElement) {
      document.exitFullscreen().catch(() => {});
    } else if (target.requestFullscreen) {
      target.requestFullscreen().catch((err) => this.showToast(`Fullscreen unavailable: ${err.message || err}`, "warn"));
    }
  };

  // ------------------------------------------------------------------ shortcut help
  const SHORTCUTS = [
    ["Space", "Play / pause"],
    ["← / →", "Seek 5 s back / forward"],
    ["↑ / ↓", "Volume up / down"],
    ["N / P", "Next / previous song in the queue"],
    ["[ / ]", "Lyrics 50 ms earlier / later (Shift: 250 ms)"],
    ["\\", "Reset the lyrics offset"],
    ["V", "Hear vocals on / off"],
    ["F", "Fullscreen lyrics"],
    ["/ or Ctrl+K", "Search"],
    ["Ctrl+Shift+L", "Program log"],
    ["?", "This list"],
  ];

  P.toggleShortcutHelp = function toggleShortcutHelp(force) {
    let el = document.getElementById("qol-help");
    if (!el) {
      el = document.createElement("div");
      el.id = "qol-help";
      el.className = "qol-help hidden";
      el.setAttribute("role", "dialog");
      el.setAttribute("aria-label", "Keyboard shortcuts");
      el.innerHTML = `<div class="qol-help-card"><h3>Keyboard shortcuts</h3><dl>${
        SHORTCUTS.map(([k, d]) => `<dt><kbd>${this.esc(k)}</kbd></dt><dd>${this.esc(d)}</dd>`).join("")
      }</dl><button type="button" class="secondary-btn qol-help-close">Close</button></div>`;
      el.addEventListener("click", (e) => {
        if (e.target === el || e.target.closest(".qol-help-close")) this.toggleShortcutHelp(false);
      });
      document.body.appendChild(el);
    }
    const open = force === undefined ? el.classList.contains("hidden") : force;
    el.classList.toggle("hidden", !open);
  };

  P.initShortcuts = function initShortcuts() {
    document.addEventListener("keydown", (e) => {
      const typing = e.target.matches && e.target.matches("input, textarea, select, [contenteditable='true']");
      if ((e.ctrlKey || e.metaKey) && !e.shiftKey && (e.key === "k" || e.key === "K")) {
        e.preventDefault();
        this.focusSearch();
        return;
      }
      if (e.key === "Escape") {
        this.toggleShortcutHelp(false);
        return;
      }
      if (typing || e.ctrlKey || e.metaKey || e.altKey) return;
      let handled = true;
      switch (e.key) {
        case "/": this.focusSearch(); break;
        case "?": this.toggleShortcutHelp(); break;
        case "n": case "N": this.playNextTrack(); break;
        case "p": case "P": this.playPreviousTrack(); break;
        case "[": case "{": this.nudgeLyricsOffset(-(e.shiftKey ? 5 : 1) * OFFSET_STEP_MS); break;
        case "]": case "}": this.nudgeLyricsOffset((e.shiftKey ? 5 : 1) * OFFSET_STEP_MS); break;
        case "\\": this.setLyricsOffset(0); break;
        case "ArrowUp": this.changeVolume(0.05); break;
        case "ArrowDown": this.changeVolume(-0.05); break;
        case "v": case "V":
          this.setVocalsAudible(!this.settings.vocalsAudible);
          this.osd(`Hear vocals: ${this.settings.vocalsAudible ? "on" : "off"}`);
          break;
        case "f": case "F": this.toggleFullscreen(); break;
        default: handled = false;
      }
      if (handled) e.preventDefault();
    });
  };

  P.focusSearch = function focusSearch() {
    if (this.appContainer.classList.contains("sidebar-collapsed")) this.setSidebarCollapsed(false, true);
    this.searchInput.focus();
    this.searchInput.select();
  };

  // ------------------------------------------------------------------ search history
  P.loadSearchHistory = function loadSearchHistory() {
    try {
      const list = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
      return Array.isArray(list) ? list.filter((q) => typeof q === "string").slice(0, HISTORY_MAX) : [];
    } catch (err) {
      return [];
    }
  };

  P.renderSearchHistory = function renderSearchHistory() {
    let list = document.getElementById("search-history");
    if (!list) {
      list = document.createElement("datalist");
      list.id = "search-history";
      document.body.appendChild(list);
      this.searchInput.setAttribute("list", "search-history");
    }
    list.innerHTML = this.loadSearchHistory().map((q) => `<option value="${this.esc(q)}"></option>`).join("");
  };

  P.rememberSearch = function rememberSearch(query) {
    const q = String(query || "").trim();
    if (!q) return;
    const next = [q, ...this.loadSearchHistory().filter((x) => x.toLowerCase() !== q.toLowerCase())].slice(0, HISTORY_MAX);
    try { localStorage.setItem(HISTORY_KEY, JSON.stringify(next)); } catch (err) { /* optional */ }
    this.renderSearchHistory();
  };

  const baseExecuteSearch = P.executeSearch;
  P.executeSearch = function executeSearch() {
    this.rememberSearch(this.searchInput.value);
    return baseExecuteSearch.call(this);
  };

  // ------------------------------------------------------------------ media session + title
  P.updateMediaSession = function updateMediaSession() {
    const track = this.queue[this.currentTrackIndex];
    document.title = track ? `${track.title} – ${track.artist} · YTKaraoke Unlimited` : "YTKaraoke Unlimited";
    if (!("mediaSession" in navigator) || !track) return;
    try {
      navigator.mediaSession.metadata = new MediaMetadata({
        title: track.title || "",
        artist: track.artist || "",
        album: "YTKaraoke Unlimited",
        artwork: track.thumbnail ? [{ src: track.thumbnail, sizes: "512x512" }] : [],
      });
    } catch (err) { /* older webviews */ }
  };

  P.initMediaSession = function initMediaSession() {
    if (!("mediaSession" in navigator)) return;
    const on = (action, fn) => { try { navigator.mediaSession.setActionHandler(action, fn); } catch (err) { /* unsupported */ } };
    on("play", () => this.audio.src && this.audio.play().catch(() => {}));
    on("pause", () => this.audio.pause());
    on("nexttrack", () => this.playNextTrack());
    on("previoustrack", () => this.playPreviousTrack());
    on("seekbackward", (d) => this.seekBy(-((d && d.seekOffset) || 5)));
    on("seekforward", (d) => this.seekBy((d && d.seekOffset) || 5));
    on("seekto", (d) => { if (d && Number.isFinite(d.seekTime)) this.seekTo(d.seekTime); });
    this.audio.addEventListener("play", () => { navigator.mediaSession.playbackState = "playing"; });
    this.audio.addEventListener("pause", () => { navigator.mediaSession.playbackState = "paused"; });
  };

  const basePlayTrackAtIndex = P.playTrackAtIndex;
  P.playTrackAtIndex = function playTrackAtIndex(index) {
    const out = basePlayTrackAtIndex.call(this, index);
    this.applyMasterVolume();
    this.updateMediaSession();
    return out;
  };

  // ------------------------------------------------------------------ queue editing
  P.removeFromQueue = function removeFromQueue(index) {
    const track = this.queue[index];
    if (!track) return;
    if (track.status === "processing") {
      this.showToast("This song is still being processed.", "warn");
      return;
    }
    if (index === this.currentTrackIndex) {
      this.showToast("This song is playing. Skip it first, then remove it.", "warn");
      return;
    }
    this.queue.splice(index, 1);
    if (index < this.currentTrackIndex) this.currentTrackIndex -= 1;
    log("INFO", "playback", `Removed "${track.artist} - ${track.title}" from the queue`);
    this.renderQueueView({ keepView: true });
    this.refreshSplitButtons();
  };

  P.playNextInQueue = function playNextInQueue(index) {
    const target = this.currentTrackIndex + 1;
    if (index === this.currentTrackIndex || index === target || !this.queue[index]) return;
    const [track] = this.queue.splice(index, 1);
    const insertAt = index < target ? target - 1 : target;
    this.queue.splice(insertAt, 0, track);
    if (index < this.currentTrackIndex) this.currentTrackIndex -= 1;
    this.renderQueueView({ keepView: true });
    this.showToast(`"${track.title}" plays next.`);
  };

  const baseRenderQueueView = P.renderQueueView;
  P.renderQueueView = function renderQueueView(opts = {}) {
    const out = baseRenderQueueView.call(this, opts);
    if (this.viewMode !== "queue") return out;
    Array.from(this.itemsList.children).forEach((card, index) => {
      if (!this.queue[index] || card.querySelector(".queue-actions")) return;
      const actions = document.createElement("div");
      actions.className = "queue-actions";
      const mk = (label, title, fn) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "queue-action-btn";
        b.textContent = label;
        b.title = title;
        b.setAttribute("aria-label", title);
        b.addEventListener("click", (e) => { e.stopPropagation(); fn(); });
        return b;
      };
      if (index !== this.currentTrackIndex && index !== this.currentTrackIndex + 1) {
        actions.appendChild(mk("⤴", "Play next", () => this.playNextInQueue(index)));
      }
      if (index !== this.currentTrackIndex) {
        actions.appendChild(mk("×", "Remove from queue", () => this.removeFromQueue(index)));
      }
      if (actions.children.length) card.appendChild(actions);
    });
    return out;
  };

  // ------------------------------------------------------------------ boot
  const boot = () => {
    const app = window.app;
    if (!app) return;
    app.initShortcuts();
    app.initMediaSession();
    app.initOffsetButtons();
    app.renderSearchHistory();
    app.applyMasterVolume();
    const helpBtn = document.getElementById("btn-shortcuts");
    if (helpBtn) helpBtn.addEventListener("click", () => app.toggleShortcutHelp());
  };
  if (window.app) boot();
  else document.addEventListener("DOMContentLoaded", () => setTimeout(boot, 0));
})();
