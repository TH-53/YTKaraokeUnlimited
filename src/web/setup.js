// Settings dialog: playback (hear vocals), lyrics provider order, quality, transcription model,
// optional add-ons (one-click install), accounts (Spotify) and the basics check.
// Server settings live behind /api/settings, setup state behind /api/setup/* and /api/spotify/*;
// playback settings belong to the player (window.app). Strings follow the browser language (de/en).
(() => {
  const T = {
    de: {
      title: "Einstellungen", close: "Schließen",
      playback: "Wiedergabe", hearVocals: "Vocals mithören",
      hearVocalsHelp: "Spielt die abgetrennte Gesangsspur leise zur Instrumentalspur mit (bei Karaoke-Uploads gibt es keine Gesangsspur).",
      vocalVolume: "Lautstärke der Vocals",
      lyrics: "Lyrics-Quellen", lyricsHelp: "Reihenfolge, in der Quellen bevorzugt werden. Abgewählte Quellen werden nicht gefragt. Für einen einzelnen Song kannst du im Lyrics-Menü eine bestimmte Quelle erzwingen.",
      preferWord: "Wortgenaue Lyrics immer vorziehen", preferWordHelp: "Hat keine Quelle Wort-Timing, wird das Timing lokal aus dem Gesang berechnet (KI-Ausrichtung) – du bekommst also immer wortgenaue Lyrics.",
      wordBadge: "wortgenau", lineBadge: "Zeile", resetOrder: "Empfohlene Reihenfolge", needsLogin: "Login nötig", up: "Nach oben", down: "Nach unten",
      quality: "Qualität", qualityHelp: "Fast = schnell, Balanced = Standard, Maximum Accuracy = prüft zusätzlich gegen das Original-Studio-Audio und gegen eine Transkription des Gesangs.",
      fast: "Fast", balanced: "Balanced", maximum: "Maximum Accuracy",
      aligner: "Wort-Ausrichtung", alignerHelp: "Welche Engine wortgenaue Zeiten für Zeilen-Lyrics berechnet. Automatisch = MMS zuerst (im Test gegen von Menschen getimte Lyrics am genauesten), installierte Singstimmen-Aligner (SOFA, HubertFA) übernehmen Zeilen, die MMS nicht schafft.",
      alignerAuto: "Automatisch (empfohlen)", alignerSofa: "SOFA zuerst", alignerHubert: "HubertFA zuerst", notInstalled: "nicht installiert",
      transcription: "Transkription", transcriptionHelp: "Whisper-Modell für Transkription und die Prüfung der Lyrics gegen das Audio. Weitere Modelle installierst du unter Zusatzmodule.",
      core: "Grundlagen", coreHint: "Wird beim Start automatisch eingerichtet.",
      packages: "Python-Pakete", ffmpeg: "ffmpeg", sepModel: "Stimmtrennungs-Modell",
      system: "Dieser Computer", python: "Python", gpu: "Grafikkarte",
      noGpu: "keine unterstützte Grafikkarte erkannt",
      accel: "Beschleunigung (Stimmtrennung)", accelCpu: "nur Prozessor (langsamer)",
      freeDisk: "Freier Speicher", folder: "Programmordner", openLogs: "Logdateien öffnen",
      ok: "bereit", missing: "fehlt", repair: "Fehlendes jetzt installieren", repairing: "Installiere ...",
      addons: "Zusatzmodule", addonsHint: "Optional. Ein Klick lädt und richtet alles ein, danach wird es automatisch genutzt.",
      install: "Installieren", remove: "Entfernen", installed: "Installiert", failed: "Fehlgeschlagen", retry: "Erneut versuchen", license: "Lizenz",
      accounts: "Konten", spotify: "Spotify", spConnect: "Mit Spotify verbinden", spDisconnect: "Trennen",
      spOn: "Verbunden – Spotify-Lyrics werden genutzt.", spOff: "Nicht verbunden.", spWaiting: "Bitte im geöffneten Fenster anmelden ...",
      spManual: "Stattdessen Cookie (sp_dc) manuell einfügen", spSave: "Speichern",
      spHint: "Du meldest dich direkt bei Spotify an; hier wird nur das Sitzungs-Cookie auf diesem Computer gespeichert.",
    },
    en: {
      title: "Settings", close: "Close",
      playback: "Playback", hearVocals: "Hear vocals",
      hearVocalsHelp: "Plays the separated vocal stem quietly along with the instrumental (karaoke uploads have no vocal stem).",
      vocalVolume: "Vocal volume",
      lyrics: "Lyrics sources", lyricsHelp: "Order in which sources are preferred. Unticked sources are not asked. For a single song you can force one source in the lyrics menu.",
      preferWord: "Always prefer word-synced lyrics", preferWordHelp: "If no source has word timing, it is computed locally from the vocals (AI alignment) – so you always end up with word-synced lyrics.",
      wordBadge: "word-synced", lineBadge: "line", resetOrder: "Recommended order", needsLogin: "login needed", up: "Move up", down: "Move down",
      quality: "Quality", qualityHelp: "Fast = quick, Balanced = default, Maximum Accuracy = also verifies against the original studio audio and against a transcript of the singing.",
      fast: "Fast", balanced: "Balanced", maximum: "Maximum Accuracy",
      aligner: "Word alignment", alignerHelp: "Which engine computes word timing for line-synced lyrics. Automatic = MMS first (most accurate in our test against human-timed lyrics); installed singing aligners (SOFA, HubertFA) take over lines MMS cannot place.",
      alignerAuto: "Automatic (recommended)", alignerSofa: "SOFA first", alignerHubert: "HubertFA first", notInstalled: "not installed",
      transcription: "Transcription", transcriptionHelp: "Whisper model for transcription and for checking lyrics against the audio. Install more models under Add-ons.",
      core: "Basics", coreHint: "Set up automatically at startup.",
      packages: "Python packages", ffmpeg: "ffmpeg", sepModel: "Vocal separation model",
      system: "This computer", python: "Python", gpu: "Graphics card",
      noGpu: "no supported graphics card found",
      accel: "Acceleration (vocal separation)", accelCpu: "CPU only (slower)",
      freeDisk: "Free disk space", folder: "Program folder", openLogs: "Open log files",
      ok: "ready", missing: "missing", repair: "Install what is missing", repairing: "Installing ...",
      addons: "Add-ons", addonsHint: "Optional. One click downloads and configures everything; it is then used automatically.",
      install: "Install", remove: "Remove", installed: "Installed", failed: "Failed", retry: "Retry", license: "License",
      accounts: "Accounts", spotify: "Spotify", spConnect: "Connect Spotify", spDisconnect: "Disconnect",
      spOn: "Connected – Spotify lyrics are used.", spOff: "Not connected.", spWaiting: "Please sign in in the window that opened ...",
      spManual: "Paste the sp_dc cookie manually instead", spSave: "Save",
      spHint: "You sign in directly on Spotify; only the session cookie is stored on this computer.",
    },
  };
  const lang = (navigator.language || "en").toLowerCase().startsWith("de") ? "de" : "en";
  const t = (k) => T[lang][k] || k;
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  let timer = null;
  let status = null;     // /api/setup/status
  let prefs = null;      // /api/settings
  let lastSignature = "";

  async function api(path, body) {
    const res = await fetch(`${API_BASE}${path}`, body === undefined ? {} : {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    return res.json();
  }

  const app = () => window.app;

  function coreRow(label, ok, extra = "") {
    return `<div class="setup-row"><span>${esc(label)}${extra}</span>` +
      `<span class="${ok ? "setup-ok" : "setup-bad"}">${ok ? "✓ " + t("ok") : "✗ " + t("missing")}</span></div>`;
  }

  function systemRows() {
    const sys = status && status.system;
    if (!sys) return "";
    const row = (k, v) => `<div class="setup-meta"><b>${t(k)}:</b> ${esc(v)}</div>`;
    return `<div style="margin-top:8px">${row("python", sys.python)}${row("gpu", sys.gpu || t("noGpu"))}${row("accel", sys.accelerator === "CPU" ? t("accelCpu") : sys.accelerator)}` +
      `${sys.free_gb >= 0 ? row("freeDisk", sys.free_gb + " GB") : ""}${row("folder", sys.root)}</div>`;
  }

  function componentCard(c) {
    const busy = c.state === "installing";
    const meta = [c.size, c.license ? `${t("license")}: ${c.license}` : ""].filter(Boolean).join(" · ");
    let action = "";
    if (c.state === "installed") action = `<button class="btn-search" data-act="remove" data-id="${c.id}">${t("remove")}</button>`;
    else if (c.state === "not_installed" || c.state === "failed")
      action = `<button class="btn-search" data-act="install" data-id="${c.id}">${c.state === "failed" ? t("retry") : t("install")}</button>`;
    const badge = c.state === "installed" ? `<span class="setup-ok">✓ ${t("installed")}</span>` : "";
    return `<div class="setup-card ${c.state === "unavailable" ? "unavailable" : ""}">
      <div class="setup-row"><div><div class="setup-title">${esc(c.title)} ${badge}</div>
        <div class="setup-desc">${esc(c.description)}</div></div>${action}</div>
      ${meta ? `<div class="setup-meta">${esc(meta)}</div>` : ""}
      ${c.state === "unavailable" ? `<div class="setup-meta">${esc(c.reason)}</div>` : ""}
      ${busy ? `<div class="setup-bar"><div style="width:${Math.round(c.fraction * 100)}%"></div></div><div class="setup-meta">${esc(c.message)}</div>` : ""}
      ${c.state === "failed" ? `<div class="setup-error">${t("failed")}: ${esc(c.error)}</div>` : ""}
    </div>`;
  }

  function playbackSection() {
    const a = app();
    const on = a && a.settings.vocalsAudible;
    const vol = a ? Math.round((a.settings.vocalVolume ?? 0.5) * 100) : 50;
    return `<div class="setup-section"><h3>${t("playback")}</h3><div class="setup-card">
      <label class="setup-row"><span><span class="setup-title">${t("hearVocals")}</span>
        <div class="setup-desc">${t("hearVocalsHelp")}</div></span>
        <input type="checkbox" id="opt-vocals" ${on ? "checked" : ""}></label>
      <label class="setup-row" style="margin-top:8px"><span class="setup-desc">${t("vocalVolume")}</span>
        <input type="range" id="opt-vocal-volume" min="0" max="100" value="${vol}" style="width:55%"></label>
    </div></div>`;
  }

  function lyricsSection() {
    if (!prefs) return "";
    const rows = prefs.lyrics_providers.map((p, i, all) => `
      <div class="setup-row" style="padding:3px 0">
        <label style="display:flex;gap:8px;align-items:center"><input type="checkbox" data-act="prov-toggle" data-id="${p.id}" ${p.enabled ? "checked" : ""}>
          <span>${esc(p.label)}${p.needs_login ? ` <span class="setup-meta">(${t("needsLogin")})</span>` : ""}
            <span class="setup-meta" style="margin-left:6px;opacity:${p.word_sync ? 1 : 0.6}">${p.word_sync ? "● " + t("wordBadge") : "○ " + t("lineBadge")}</span></span></label>
        <span>
          <button class="icon-btn" data-act="prov-up" data-id="${p.id}" title="${t("up")}" ${i === 0 ? "disabled" : ""}>▲</button>
          <button class="icon-btn" data-act="prov-down" data-id="${p.id}" title="${t("down")}" ${i === all.length - 1 ? "disabled" : ""}>▼</button>
        </span></div>`).join("");
    return `<div class="setup-section"><h3>${t("lyrics")}</h3><div class="setup-card">
      <div class="setup-desc" style="margin-bottom:6px">${t("lyricsHelp")}</div>${rows}
      <div style="margin-top:6px"><button class="secondary-btn" data-act="prov-reset">${t("resetOrder")}</button></div>
      <label class="setup-row" style="margin-top:8px"><span><span class="setup-title">${t("preferWord")}</span>
        <div class="setup-desc">${t("preferWordHelp")}</div></span>
        <input type="checkbox" id="opt-prefer-word" ${prefs.prefer_word_synced ? "checked" : ""}></label>
    </div></div>`;
  }

  function qualitySection() {
    const a = app();
    const tier = a ? a.settings.accuracyTier : 1;
    const names = [t("fast"), t("balanced"), t("maximum")];
    return `<div class="setup-section"><h3>${t("quality")}</h3><div class="setup-card">
      <div class="setup-row"><span class="setup-title" id="opt-tier-label">${names[tier]}</span>
        <input type="range" id="opt-tier" min="0" max="2" step="1" value="${tier}" style="width:55%"></div>
      <div class="setup-desc" style="margin-top:6px">${t("qualityHelp")}</div></div></div>`;
  }

  function alignerSection() {
    if (!prefs || !prefs.aligners) return "";
    const label = { auto: t("alignerAuto"), sofa: t("alignerSofa"), hubertfa: t("alignerHubert") };
    const opts = prefs.aligners.map((a) =>
      `<option value="${a.id}" ${a.id === prefs.preferred_aligner ? "selected" : ""} ${a.installed ? "" : "disabled"}>${esc(label[a.id] || a.id)}${a.installed ? "" : ` (${t("notInstalled")})`}</option>`).join("");
    return `<div class="setup-section"><h3>${t("aligner")}</h3><div class="setup-card">
      <select id="opt-aligner" class="settings-select" style="width:100%">${opts}</select>
      <div class="setup-desc" style="margin-top:6px">${t("alignerHelp")}</div></div></div>`;
  }

  function transcriptionSection() {
    if (!prefs) return "";
    const opts = prefs.transcription_models.map((m) =>
      `<option value="${m.id}" ${m.id === prefs.transcription_model ? "selected" : ""}>${esc(m.label)}</option>`).join("");
    return `<div class="setup-section"><h3>${t("transcription")}</h3><div class="setup-card">
      <select id="opt-model" class="settings-select" style="width:100%">${opts}</select>
      <div class="setup-desc" style="margin-top:6px">${t("transcriptionHelp")}</div></div></div>`;
  }

  function render() {
    if (!status) return;
    const signature = JSON.stringify([status, prefs]);
    const active = document.activeElement;
    if (signature === lastSignature || (active && $("setup-dialog").contains(active) && /INPUT|SELECT|TEXTAREA/.test(active.tagName))) return;
    lastSignature = signature;
    const core = status.core, rep = status.repair || {};
    const coreOk = core.packages.ok && core.ffmpeg.ok && core.separator_model.ok;
    const sp = status.spotify;
    const spLine = sp.state === "waiting" ? t("spWaiting") : sp.connected ? t("spOn") : t("spOff");
    $("setup-dialog").innerHTML = `
      <div class="setup-head"><h2>${t("title")}</h2><button class="popover-close" data-act="close" aria-label="${t("close")}">×</button></div>
      ${playbackSection()}${lyricsSection()}${qualitySection()}${alignerSection()}${transcriptionSection()}

      <div class="setup-section"><h3>${t("addons")}</h3><div class="setup-note" style="margin-bottom:8px">${t("addonsHint")}</div>
        ${status.components.map(componentCard).join("")}</div>

      <div class="setup-section"><h3>${t("accounts")}</h3>
        <div class="setup-card"><div class="setup-row"><div><div class="setup-title">${t("spotify")}</div>
          <div class="setup-desc ${sp.connected ? "setup-ok" : ""}">${esc(spLine)}</div>
          ${sp.state === "failed" ? `<div class="setup-error">${esc(sp.message)}</div>` : ""}</div>
          ${sp.connected ? `<button class="btn-search" data-act="sp-disconnect">${t("spDisconnect")}</button>`
                         : `<button class="btn-search" data-act="sp-connect" ${sp.state === "waiting" ? "disabled" : ""}>${t("spConnect")}</button>`}</div>
          <div class="setup-meta">${t("spHint")}</div>
          <details><summary>${t("spManual")}</summary><input type="text" id="sp-manual" placeholder="sp_dc ..." autocomplete="off">
            <div style="margin-top:6px"><button class="btn-search" data-act="sp-manual">${t("spSave")}</button></div></details>
        </div></div>

      <div class="setup-section"><h3>${t("core")}</h3>
        <div class="setup-card">
          ${coreRow(t("packages"), core.packages.ok, core.packages.ok ? "" : ` <span class="setup-meta">(${esc((core.packages.missing || []).join(", "))})</span>`)}
          ${coreRow(t("ffmpeg"), core.ffmpeg.ok)}
          ${coreRow(t("sepModel"), core.separator_model.ok)}
          <div class="setup-meta">${t("coreHint")}</div>
          ${systemRows()}
          ${coreOk ? "" : `<div style="margin-top:8px"><button class="btn-search" data-act="repair" ${rep.state === "running" ? "disabled" : ""}>${rep.state === "running" ? t("repairing") : t("repair")}</button></div>`}
          ${rep.state === "running" ? `<div class="setup-bar"><div style="width:${Math.round((rep.fraction || 0) * 100)}%"></div></div><div class="setup-meta">${esc(rep.message)}</div>` : ""}
          ${rep.state === "failed" ? `<div class="setup-error">${esc(rep.error)}</div>` : ""}
          <div style="margin-top:8px"><button class="secondary-btn" data-act="open-logs">${t("openLogs")}</button></div>
        </div></div>`;
  }

  async function refresh(force = false) {
    try {
      [status, prefs] = await Promise.all([api("/setup/status"), api("/settings")]);
      if (force) lastSignature = "";
      render();
    } catch (e) { /* server busy; try again */ }
    const active = status && (status.components.some((c) => c.state === "installing") ||
      (status.repair && status.repair.state === "running") || (status.spotify && status.spotify.state === "waiting"));
    clearTimeout(timer);
    if (!$("setup-modal").classList.contains("hidden")) timer = setTimeout(refresh, active ? 1000 : 4000);
  }

  function open() { $("setup-modal").classList.remove("hidden"); refresh(true); }
  function close() { $("setup-modal").classList.add("hidden"); clearTimeout(timer); }

  async function saveProviders(order, disabled) {
    const body = {};
    if (order) body.lyrics_provider_order = order;
    if (disabled) body.lyrics_providers_disabled = disabled;
    prefs = await api("/settings", body);
    if (app()) app().loadProviderOptions();
    await refresh(true);
  }

  document.addEventListener("DOMContentLoaded", () => {
    $("btn-setup").addEventListener("click", open);

    $("setup-modal").addEventListener("click", async (e) => {
      if (e.target === $("setup-modal")) return close();
      const btn = e.target.closest("[data-act]");
      if (!btn || btn.tagName === "INPUT") return;
      const act = btn.dataset.act, id = btn.dataset.id;
      const ids = prefs ? prefs.lyrics_providers.map((p) => p.id) : [];
      if (act === "close") return close();
      if (act === "install") await api("/setup/install", { id });
      else if (act === "remove") await api("/setup/remove", { id });
      else if (act === "repair") await api("/setup/repair", {});
      else if (act === "open-logs") await api("/setup/open-logs", {});
      else if (act === "sp-connect") await api("/spotify/connect", {});
      else if (act === "sp-disconnect") { await api("/spotify/disconnect", {}); if (app()) app().loadProviderOptions(); }
      else if (act === "sp-manual") { await api("/spotify/manual", { sp_dc: $("sp-manual").value }); if (app()) app().loadProviderOptions(); }
      else if (act === "prov-reset") { return saveProviders(prefs.recommended_order.slice(), null); }
      else if (act === "prov-up" || act === "prov-down") {
        const i = ids.indexOf(id), j = act === "prov-up" ? i - 1 : i + 1;
        if (i >= 0 && j >= 0 && j < ids.length) { [ids[i], ids[j]] = [ids[j], ids[i]]; return saveProviders(ids, null); }
        return;
      }
      refresh(true);
    });

    $("setup-modal").addEventListener("change", async (e) => {
      const el = e.target;
      if (el.id === "opt-vocals" && app()) app().setVocalsAudible(el.checked);
      else if (el.id === "opt-prefer-word") { prefs = await api("/settings", { prefer_word_synced: el.checked }); }
      else if (el.id === "opt-model") { prefs = await api("/settings", { transcription_model: el.value }); }
      else if (el.id === "opt-aligner") { prefs = await api("/settings", { preferred_aligner: el.value }); }
      else if (el.dataset && el.dataset.act === "prov-toggle") {
        const disabled = prefs.lyrics_providers.filter((p) => (p.id === el.dataset.id ? !el.checked : !p.enabled)).map((p) => p.id);
        saveProviders(null, disabled);
      }
    });

    $("setup-modal").addEventListener("input", (e) => {
      const el = e.target;
      if (el.id === "opt-vocal-volume" && app()) app().setVocalVolume(Number(el.value) / 100);
      else if (el.id === "opt-tier" && app()) {
        app().setAccuracyTier(Number(el.value));
        $("opt-tier-label").textContent = [t("fast"), t("balanced"), t("maximum")][Number(el.value)];
      }
    });

    document.addEventListener("keydown", (e) => { if (e.key === "Escape") close(); });
  });
})();
