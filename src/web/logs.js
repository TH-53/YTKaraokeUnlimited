// In-app program log: client-side event helper (window.appLog) + the log drawer.
//
// Server entries come from GET /api/logs (a ring buffer fed by the Python logging tree: generation
// requests, cache hits/misses, sync, cleanup, ...). Playback / fetch events that only the browser
// sees are posted back with POST /api/logs so they appear in the same timeline (and in app.log).
(() => {
  const API = `${location.origin}/api`;
  const LEVELS = ["DEBUG", "INFO", "WARN", "ERROR"];
  const RANK = { DEBUG: 0, INFO: 1, WARN: 2, ERROR: 3 };
  const MAX_ROWS = 3000;

  // -------------------------------------------------------------------- client events
  const recent = new Map();
  const appLog = {
    verbose: false,
    event(level, cat, msg) {
      level = LEVELS.includes(level) ? level : "INFO";
      if (level === "DEBUG" && !appLog.verbose) return;
      const key = `${level}|${cat}|${msg}`;
      const now = Date.now();
      if (recent.has(key) && now - recent.get(key) < 1500) return;      // collapse event storms
      recent.set(key, now);
      if (recent.size > 200) recent.clear();
      try {
        fetch(`${API}/logs`, {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ level, cat, msg: String(msg).slice(0, 1000) }), keepalive: true,
        }).catch(() => {});
      } catch (err) { /* logging must never break the app */ }
    },
    debug: (cat, msg) => appLog.event("DEBUG", cat, msg),
    info: (cat, msg) => appLog.event("INFO", cat, msg),
    warn: (cat, msg) => appLog.event("WARN", cat, msg),
    error: (cat, msg) => appLog.event("ERROR", cat, msg),
  };
  window.appLog = appLog;

  window.addEventListener("error", (e) => appLog.error("app", `Script error: ${e.message} (${(e.filename || "").split("/").pop()}:${e.lineno})`));
  window.addEventListener("unhandledrejection", (e) => appLog.error("app", `Unhandled promise rejection: ${(e.reason && e.reason.message) || e.reason}`));

  // -------------------------------------------------------------------- drawer
  const $ = (id) => document.getElementById(id);
  const pad = (n, w = 2) => String(n).padStart(w, "0");
  const fmtTime = (ms) => {
    const d = new Date(ms);
    return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}.${pad(d.getMilliseconds(), 3)}`;
  };
  const fmtFull = (ms) => {
    const d = new Date(ms);
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${fmtTime(ms)}`;
  };

  const state = {
    rows: [], lastId: 0, epoch: null, timer: null, open: false, unread: 0,
    level: "INFO", cat: "all", text: "", follow: true, verbose: false, categories: [],
  };

  function persistPrefs() {
    const app = window.app;
    if (!app || !app.settings) return;
    app.settings.logLevel = state.level;
    app.settings.logVerbose = state.verbose;
    app.saveSettings();
  }

  function visible(row) {
    if (RANK[row.level] < RANK[state.level]) return false;
    if (state.cat !== "all" && row.cat !== state.cat) return false;
    if (state.text && !(`${row.msg} ${row.cat}`).toLowerCase().includes(state.text)) return false;
    return true;
  }

  function rowEl(row) {
    const el = document.createElement("div");
    el.className = `log-row lvl-${row.level.toLowerCase()}`;
    el.dataset.id = row.id;
    const t = document.createElement("span"); t.className = "log-time"; t.textContent = fmtTime(row.ts); t.title = fmtFull(row.ts);
    const l = document.createElement("span"); l.className = "log-level"; l.textContent = row.level;
    const c = document.createElement("span"); c.className = "log-cat"; c.textContent = row.cat;
    const m = document.createElement("span"); m.className = "log-msg"; m.textContent = row.msg;
    el.append(t, l, c, m);
    return el;
  }

  function renderAll() {
    const list = $("log-list");
    if (!list) return;
    list.textContent = "";
    const frag = document.createDocumentFragment();
    const shown = state.rows.filter(visible);
    shown.forEach((r) => frag.appendChild(rowEl(r)));
    list.appendChild(frag);
    $("log-empty").classList.toggle("hidden", shown.length > 0);
    $("log-count").textContent = `${shown.length} / ${state.rows.length} entries`;
    if (state.follow) list.scrollTop = list.scrollHeight;
  }

  function appendRows(rows) {
    const list = $("log-list");
    state.rows.push(...rows);
    if (state.rows.length > MAX_ROWS) state.rows.splice(0, state.rows.length - MAX_ROWS);
    if (!list || !state.open) return;
    const shown = rows.filter(visible);
    if (shown.length) {
      const frag = document.createDocumentFragment();
      shown.forEach((r) => frag.appendChild(rowEl(r)));
      list.appendChild(frag);
      while (list.childElementCount > MAX_ROWS) list.firstElementChild.remove();
      $("log-empty").classList.add("hidden");
    }
    $("log-count").textContent = `${list.childElementCount} / ${state.rows.length} entries`;
    if (state.follow) list.scrollTop = list.scrollHeight;
  }

  function updateBadge() {
    const badge = $("log-badge");
    if (!badge) return;
    badge.textContent = state.unread > 99 ? "99+" : String(state.unread);
    badge.classList.toggle("hidden", state.unread === 0);
  }

  async function poll() {
    clearTimeout(state.timer);
    try {
      const res = await fetch(`${API}/logs?since=${state.lastId}&level=DEBUG&limit=1000`);
      const data = await res.json();
      if (state.epoch !== null && data.epoch !== state.epoch) {          // log was cleared elsewhere
        state.rows = []; state.lastId = 0; state.epoch = data.epoch;
        if (state.open) renderAll();
        return schedule();
      }
      state.epoch = data.epoch;
      state.verbose = !!data.verbose;
      appLog.verbose = state.verbose;
      if (data.categories && !state.categories.length) { state.categories = data.categories; fillCategories(); }
      if (data.entries.length) {
        state.lastId = data.entries[data.entries.length - 1].id;
        if (!state.open) state.unread += data.entries.filter((e) => RANK[e.level] >= RANK.WARN).length;
        appendRows(data.entries);
      }
      if ($("log-verbose")) $("log-verbose").checked = state.verbose;
      updateBadge();
    } catch (err) { /* server busy or restarting; try again */ }
    schedule();
  }

  function schedule() {
    clearTimeout(state.timer);
    state.timer = setTimeout(poll, state.open ? 1200 : 4000);
  }

  function fillCategories() {
    const sel = $("log-cat");
    if (!sel) return;
    sel.innerHTML = '<option value="all">All categories</option>' +
      state.categories.map((c) => `<option value="${c}">${c}</option>`).join("");
    sel.value = state.cat;
  }

  function currentText() {
    return state.rows.filter(visible).map((r) => `${fmtFull(r.ts)} [${r.level.padEnd(5)}] [${r.cat}] ${r.msg}`).join("\n");
  }

  async function copyLogs() {
    const text = currentText();
    const note = $("log-note");
    try {
      await navigator.clipboard.writeText(text);
    } catch (err) {
      const ta = document.createElement("textarea");           // webviews without the async clipboard API
      ta.value = text; ta.style.position = "fixed"; ta.style.opacity = "0";
      document.body.appendChild(ta); ta.select();
      try { document.execCommand("copy"); } finally { ta.remove(); }
    }
    note.textContent = `Copied ${state.rows.filter(visible).length} entries.`;
  }

  function exportLogs() {
    // Server-side export keeps every buffered entry; the filter is passed along.
    const url = `${API}/logs/export?level=${state.level}${state.cat !== "all" ? `&cat=${state.cat}` : ""}`;
    const a = document.createElement("a");
    a.href = url; a.download = "ytkaraoke-program-log.txt";
    document.body.appendChild(a); a.click(); a.remove();
    $("log-note").textContent = "Export started. If nothing downloads in this window, use Copy or \"Open log folder\" (app.log).";
  }

  async function clearLogs() {
    try {
      await fetch(`${API}/logs/clear`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    } catch (err) { /* ignore */ }
    state.rows = []; state.unread = 0; updateBadge();
    state.lastId = 0;
    state.epoch = null;                  // adopt the new epoch on the next poll
    renderAll();
    $("log-note").textContent = "Log cleared.";
    poll();
  }

  async function post(path, body) {
    const res = await fetch(`${API}${path}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
    return res.json().catch(() => ({}));
  }

  function build() {
    const drawer = $("log-drawer");
    if (!drawer || drawer.dataset.built) return;
    drawer.dataset.built = "1";
    drawer.innerHTML = `
      <div class="log-head">
        <strong>Program log</strong>
        <span class="log-count" id="log-count">0 entries</span>
        <button class="popover-close" id="log-close" aria-label="Close log">×</button>
      </div>
      <div class="log-toolbar">
        <label class="log-field"><span>Level</span>
          <select id="log-level" class="settings-select">
            <option value="DEBUG">DEBUG+</option><option value="INFO">INFO+</option>
            <option value="WARN">WARN+</option><option value="ERROR">ERROR</option>
          </select></label>
        <label class="log-field"><span>Category</span>
          <select id="log-cat" class="settings-select"><option value="all">All categories</option></select></label>
        <input id="log-text" class="log-search" type="search" placeholder="Filter text..." autocomplete="off">
      </div>
      <div class="log-toolbar">
        <button class="secondary-btn" id="log-copy">Copy</button>
        <button class="secondary-btn" id="log-export">Export</button>
        <button class="secondary-btn" id="log-clear">Clear</button>
        <button class="secondary-btn" id="log-clean" title="Delete leftover downloads in content/generated/_raw_temp now">Clean temp</button>
        <button class="secondary-btn" id="log-folder" title="app.log keeps the persistent copy of this log">Open log folder</button>
      </div>
      <div class="log-toolbar log-checks">
        <label class="checkbox-row"><input type="checkbox" id="log-follow" checked><span>Follow newest</span></label>
        <label class="checkbox-row" title="Also record DEBUG details (HTTP/audio fetches, library scans, settings saves)"><input type="checkbox" id="log-verbose"><span>Verbose (DEBUG)</span></label>
      </div>
      <div class="log-list" id="log-list" role="log" aria-live="off" tabindex="0"></div>
      <div class="log-empty hidden" id="log-empty">No entries at this level yet.</div>
      <div class="log-foot" id="log-note" aria-live="polite"></div>`;

    $("log-close").addEventListener("click", close);
    $("log-level").addEventListener("change", (e) => { state.level = e.target.value; renderAll(); persistPrefs(); });
    $("log-cat").addEventListener("change", (e) => { state.cat = e.target.value; renderAll(); });
    $("log-text").addEventListener("input", (e) => { state.text = e.target.value.trim().toLowerCase(); renderAll(); });
    $("log-copy").addEventListener("click", copyLogs);
    $("log-export").addEventListener("click", exportLogs);
    $("log-clear").addEventListener("click", clearLogs);
    $("log-clean").addEventListener("click", async () => {
      const r = await post("/cleanup");
      $("log-note").textContent = r.error ? r.error : `Temp cleanup: ${r.files || 0} file(s) removed.`;
      poll();
    });
    $("log-folder").addEventListener("click", () => post("/setup/open-logs"));
    $("log-follow").addEventListener("change", (e) => { state.follow = e.target.checked; if (state.follow) renderAll(); });
    $("log-verbose").addEventListener("change", async (e) => {
      state.verbose = e.target.checked; appLog.verbose = state.verbose;
      await post("/logs/verbose", { on: state.verbose });
      persistPrefs(); poll();
    });
    $("log-list").addEventListener("scroll", () => {
      const l = $("log-list");
      const atEnd = l.scrollHeight - l.scrollTop - l.clientHeight < 24;
      if (!atEnd && state.follow) { state.follow = false; $("log-follow").checked = false; }
    });
    $("log-level").value = state.level;
    fillCategories();
  }

  function open() {
    build();
    state.open = true;
    state.unread = 0; updateBadge();
    $("log-drawer").classList.remove("hidden");
    $("btn-logs").setAttribute("aria-expanded", "true");
    renderAll();
    poll();
  }

  function close() {
    state.open = false;
    $("log-drawer").classList.add("hidden");
    $("btn-logs").setAttribute("aria-expanded", "false");
    schedule();
  }

  // Applied once the persisted UI settings arrive (see KaraokeApp.hydrateSettingsFromBackend)
  window.logPanel = {
    open, close,
    toggle: () => (state.open ? close() : open()),
    applySettings(s) {
      if (!s) return;
      if (LEVELS.includes(s.logLevel)) state.level = s.logLevel;
      if (typeof s.logVerbose === "boolean" && s.logVerbose !== state.verbose) {
        state.verbose = s.logVerbose; appLog.verbose = s.logVerbose;
        post("/logs/verbose", { on: s.logVerbose }).catch(() => {});
      }
      const sel = $("log-level"); if (sel) sel.value = state.level;
      const v = $("log-verbose"); if (v) v.checked = state.verbose;
    },
  };

  document.addEventListener("DOMContentLoaded", () => {
    build();
    $("btn-logs").addEventListener("click", (e) => { e.stopPropagation(); window.logPanel.toggle(); });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && state.open && !e.target.matches("input, select")) close();
      if (e.ctrlKey && e.shiftKey && (e.key === "L" || e.key === "l")) { e.preventDefault(); window.logPanel.toggle(); }
    });
    appLog.info("app", `UI loaded (${navigator.userAgent.split(") ").pop().slice(0, 60)})`);
    poll();
  });
})();
