// Sidebar tabs (Queue / Search / Library), the Library of locally generated songs, and a tiny
// toast helper. Extends KaraokeApp (script.js) without touching its search/queue code paths.
(() => {
  const P = KaraokeApp.prototype;
  const API = () => `${location.origin}/api`;
  const log = (level, cat, msg) => { if (window.appLog) window.appLog.event(level, cat, msg); };
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  // ------------------------------------------------------------------ toast
  P.showToast = function showToast(message, level = "info") {
    let host = document.getElementById("toast-host");
    if (!host) {
      host = document.createElement("div");
      host.id = "toast-host";
      host.setAttribute("aria-live", "polite");
      document.body.appendChild(host);
    }
    const el = document.createElement("div");
    el.className = `toast toast-${level}`;
    el.textContent = message;
    host.appendChild(el);
    setTimeout(() => el.classList.add("leaving"), level === "error" ? 6000 : 3500);
    setTimeout(() => el.remove(), level === "error" ? 6400 : 3900);
  };

  // ------------------------------------------------------------------ tabs
  P.syncSidebarTabs = function syncSidebarTabs() {
    const view = this.viewMode === "library" ? "library" : (this.viewMode === "search" ? "search" : "queue");
    document.querySelectorAll("#sidebar-tabs [data-view]").forEach((b) => {
      const on = b.dataset.view === view;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
    const bar = document.getElementById("library-toolbar");
    if (bar) bar.classList.toggle("hidden", view !== "library");
    if (this.btnToggleView) this.btnToggleView.classList.toggle("hidden", view === "library");
  };

  P.setSidebarView = function setSidebarView(view) {
    if (this.appContainer.classList.contains("sidebar-collapsed")) this.setSidebarCollapsed(false, true);
    if (view === "library") {
      this.viewMode = "library";
      this.syncSidebarTabs();
      this.library.show();
    } else if (view === "search") {
      this.viewMode = "search";
      this.renderCurrentSearchView();
      this.syncSidebarTabs();
    } else {
      this.viewMode = "queue";
      this.renderQueueView();          // also re-syncs the tabs
    }
  };

  // ------------------------------------------------------------------ library
  class LibraryPanel {
    constructor(app) {
      this.app = app;
      this.songs = [];
      this.filter = "";
      this.loaded = false;
      this.loading = false;
      this.token = 0;                  // ignores answers of superseded scans (refresh while refreshing)
      this.filterEl = document.getElementById("library-filter");
      this.refreshBtn = document.getElementById("library-refresh");
      if (this.filterEl) this.filterEl.addEventListener("input", () => { this.filter = this.filterEl.value.trim().toLowerCase(); this.render(); });
      if (this.refreshBtn) this.refreshBtn.addEventListener("click", () => this.refresh(true));
    }

    show() {
      this.render();
      this.refresh(false);
    }

    async refresh(manual) {
      const token = ++this.token;
      this.loading = true;
      if (this.refreshBtn) { this.refreshBtn.disabled = true; this.refreshBtn.textContent = "Scanning..."; }
      try {
        const res = await fetch(`${API()}/library`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        if (token !== this.token) return;
        this.songs = Array.isArray(data.songs) ? data.songs : [];
        this.loaded = true;
        this.error = null;
        if (manual) log("INFO", "library", `Library refreshed: ${this.songs.length} local song(s)`);
      } catch (err) {
        if (token !== this.token) return;
        this.error = err.message || String(err);
        log("ERROR", "library", `Could not list local songs: ${this.error}`);
      } finally {
        if (token === this.token) {
          this.loading = false;
          if (this.refreshBtn) { this.refreshBtn.disabled = false; this.refreshBtn.textContent = "Refresh"; }
          if (this.app.viewMode === "library") this.render();
        }
      }
    }

    // queue state changed (a song finished / started): update buttons without a rescan
    refreshStates() {
      this.app.refreshSplitButtons();
      if (this.app.viewMode === "library") this.markPlaying();
    }

    item(entry) {
      return {
        library_id: entry.id,
        url: entry.source_url || "",
        artist: entry.artist, title: entry.title,
        is_generated: true,
        is_existing_karaoke: !!entry.is_existing_karaoke,
        separator_selection: entry.separator_selection,
        separator_label: entry.is_existing_karaoke ? "Existing Karaoke" : entry.separator_label,
      };
    }

    visibleSongs() {
      if (!this.filter) return this.songs;
      return this.songs.filter((s) => `${s.title} ${s.artist} ${(s.scripts || []).join(" ")} ${s.variant || ""}`.toLowerCase().includes(this.filter));
    }

    fmtDate(seconds) {
      if (!seconds) return "unknown";
      return new Date(seconds * 1000).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
    }

    fmtSize(bytes) {
      if (!bytes) return "";
      return bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.max(1, Math.round(bytes / 1e6))} MB`;
    }

    badges(entry) {
      const out = [];
      if (!entry.has_lyrics) out.push(["no lyrics", "warn"]);
      else out.push([entry.word_synced ? "word-synced" : "line-synced", ""]);
      if (entry.is_existing_karaoke) out.push(["karaoke upload", ""]);
      else if (entry.variant) out.push([entry.separator_label || entry.variant, ""]);
      if (entry.language) out.push([entry.language, ""]);
      if (entry.romanization === "needed") out.push(["romanisation available", "info"]);
      if (entry.accuracy_tier !== null && entry.accuracy_tier !== undefined) {
        out.push([this.app.constructor.ACCURACY_LABELS[entry.accuracy_tier] || "", ""]);
      }
      return out.filter(([t]) => t).map(([t, c]) => `<span class="lib-badge ${c}">${esc(t)}</span>`).join("");
    }

    render() {
      const app = this.app;
      app.viewMode = "library";
      app.sidebarTitle.textContent = "Local songs";
      app.sidebarSubtitle.textContent = "Already generated on this computer";
      const shown = this.visibleSongs();
      app.itemCount.textContent = this.filter ? `${shown.length}/${this.songs.length}` : String(this.songs.length);
      app.itemsList.innerHTML = "";

      if (this.error && !this.songs.length) {
        app.emptyTitle.textContent = "Could not read the library";
        app.emptyDesc.textContent = this.error;
      } else if (!this.loaded) {
        app.emptyTitle.textContent = "Scanning...";
        app.emptyDesc.textContent = "Looking for generated songs.";
      } else if (!this.songs.length) {
        app.emptyTitle.textContent = "No local songs yet";
        app.emptyDesc.textContent = "Songs you generate show up here and can be replayed instantly.";
      } else if (!shown.length) {
        app.emptyTitle.textContent = "No match";
        app.emptyDesc.textContent = "No local song matches this filter.";
      }
      const empty = !shown.length;
      app.emptyState.classList.toggle("hidden", !empty);
      app.itemsList.classList.toggle("hidden", empty);
      if (empty) return;

      shown.forEach((entry) => {
        const li = document.createElement("li");
        li.className = "lib-row";
        li.dataset.id = entry.id;
        const item = this.item(entry);
        li.innerHTML = `
          <div class="lib-main">
            <div class="lib-title">${esc(entry.title)}<span class="lib-playing hidden" title="Loaded in the player">&#9654;</span></div>
            <div class="lib-artist">${esc(entry.artist || "Unknown artist")}</div>
            <div class="lib-meta">Modified ${esc(this.fmtDate(entry.modified))}${entry.size_bytes ? ` &middot; ${esc(this.fmtSize(entry.size_bytes))}` : ""}</div>
            <div class="lib-badges">${this.badges(entry)}</div>
          </div>
          <div class="lib-actions"></div>`;
        const actions = li.querySelector(".lib-actions");
        actions.appendChild(app.songSplitButton(item).el);
        const del = document.createElement("button");
        del.type = "button"; del.className = "icon-btn lib-delete";
        del.title = "Delete this local song (audio + lyrics files)";
        del.setAttribute("aria-label", `Delete ${entry.title}`);
        del.innerHTML = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18M8 6V4h8v2M6 6l1 14h10l1-14M10 10v6M14 10v6"/></svg>';
        del.addEventListener("click", (e) => { e.stopPropagation(); this.confirmDelete(entry, li, del); });
        actions.appendChild(del);
        li.addEventListener("dblclick", () => app.runSongAction("play", item));
        app.itemsList.appendChild(li);
      });
      this.markPlaying();
    }

    markPlaying() {
      const app = this.app;
      const current = app.queue[app.currentTrackIndex];
      document.querySelectorAll("#items-list .lib-row").forEach((row) => {
        const entry = this.songs.find((s) => s.id === row.dataset.id);
        const on = !!(current && entry && app.songKey(current.artist, current.title) === app.songKey(entry.artist, entry.title) &&
          (!current.separator_selection || current.separator_selection === entry.separator_selection));
        row.classList.toggle("is-current", on);
        const mark = row.querySelector(".lib-playing");
        if (mark) mark.classList.toggle("hidden", !on);
      });
    }

    confirmDelete(entry, li, button) {
      // inline two-step confirmation (window.confirm is unreliable inside embedded webviews)
      if (button.dataset.armed !== "1") {
        button.dataset.armed = "1";
        button.classList.add("armed");
        button.title = "Click again to delete";
        setTimeout(() => { button.dataset.armed = ""; button.classList.remove("armed"); button.title = "Delete this local song (audio + lyrics files)"; }, 3500);
        return;
      }
      this.remove(entry, li);
    }

    async remove(entry, li) {
      const app = this.app;
      const playing = app.queue.findIndex((t) => app.songKey(t.artist, t.title) === app.songKey(entry.artist, entry.title) &&
        (!t.separator_selection || t.separator_selection === entry.separator_selection));
      if (playing >= 0 && playing === app.currentTrackIndex && !app.audio.paused) {
        app.showToast("Pause or skip this song before deleting it.", "warn");
        return;
      }
      li.classList.add("is-removing");
      try {
        const res = await fetch(`${API()}/library/delete`, {
          method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id: entry.id }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
        this.songs = this.songs.filter((s) => s.id !== entry.id);
        if (playing >= 0) {                                     // stale queue entry: its files are gone
          const t = app.queue[playing];
          t.status = "error"; t.error = "Deleted from the library"; t.audio_url = null; t.is_generated = false;
        }
        app.showToast(`Deleted "${entry.title}".`, "info");
        log("INFO", "library", `Deleted "${entry.artist} - ${entry.title}" from the library`);
        this.render();
        app.refreshSplitButtons();
      } catch (err) {
        li.classList.remove("is-removing");
        log("ERROR", "library", `Delete failed for "${entry.title}": ${err.message || err}`);
        app.showToast(`Could not delete: ${err.message || err}`, "error");
      }
    }
  }

  // Loads a local song (from the Library or a search row that is already generated) into the
  // queue and plays it. No pipeline work: files and lyrics come straight from disk.
  LibraryPanel.prototype.playLocal = async function playLocal(item) {
    const app = this.app;
    const key = app.songKey(item.artist, item.title);
    const params = item.library_id
      ? `id=${encodeURIComponent(item.library_id)}`
      : `artist=${encodeURIComponent(item.artist)}&title=${encodeURIComponent(item.title)}`;
    if (item._busy) return;
    item._busy = true;
    app.refreshSplitButtons();
    try {
      const res = await fetch(`${API()}/library/load?${params}`);
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      const track = {
        id: `local-${data.entry ? data.entry.id : key}`,
        artist: data.artist, title: data.title, url: data.source_url || "",
        status: "ready", from_library: true, is_generated: true,
        is_existing_karaoke: !!data.is_existing_karaoke,
        separator_selection: data.separator_selection, separator_label: data.separator_label,
        audio_url: `${API()}/audio?path=${encodeURIComponent(data.tracks.instrumental)}`,
        vocal_url: data.tracks.vocal ? `${API()}/audio?path=${encodeURIComponent(data.tracks.vocal)}` : null,
        lyrics: data.lyrics, processing: data.processing,
        thumbnail: item.thumbnail || "", duration_seconds: item.duration_seconds,
      };
      if (data.warning) app.showToast(data.warning, "warn");
      const existing = app.findQueueTrack({ artist: track.artist, title: track.title, separator_selection: track.separator_selection });
      let index;
      if (existing && existing.status !== "processing") {
        Object.assign(existing, track, { id: existing.id || track.id });
        index = app.queue.indexOf(existing);
      } else {
        app.queue.push(track);
        index = app.queue.length - 1;
      }
      app.playTrackAtIndex(index);
    } catch (err) {
      log("ERROR", "library", `Could not play local song "${item.title}": ${err.message || err}`);
      app.showToast(`Could not load this song: ${err.message || err}`, "error");
      if (item.library_id) this.refresh(false);                 // the files may have been removed outside the app
    } finally {
      item._busy = false;
      app.refreshSplitButtons();
    }
  };

  document.addEventListener("DOMContentLoaded", () => {
    const app = window.app;
    if (!app) return;
    app.library = new LibraryPanel(app);
    document.querySelectorAll("#sidebar-tabs [data-view]").forEach((b) => {
      b.addEventListener("click", () => app.setSidebarView(b.dataset.view));
    });
    app.syncSidebarTabs();
  });
})();
