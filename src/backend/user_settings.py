# src/backend/user_settings.py
"""User settings that the backend itself needs (the Settings dialog edits these):
lyrics provider order / enabled providers, word-sync preference, transcription model.
Stored in config/settings.json next to the Spotify cookie."""
from typing import List, Optional

from .lyrics.pipeline import PROVIDER_LABELS, LyricsPrefs, effective_order
from .pipeline_config import LYRICS_ORDER_VERSION, PROVIDERS_FULL, RECOMMENDED_ORDER, WORD_SYNC_SOURCES
from .setup.components import get_manager
from .setup.store import settings, spotify_cookie

WHISPER_COMPONENTS = ("whisper-large-v3-turbo", "whisper-large-v3", "whisper-distil-large-v3")
# Which engine aligns line-synced lyrics. "auto" = MMS-CTC first (most accurate in our word-timing
# benchmark against human-timed lyrics), installed singing aligners fill the lines it cannot place.
ALIGNER_CHOICES = ("auto", "sofa", "hubertfa")


def _migrate_order() -> None:
    """Sources added after the user saved an order (LyricsPlus, Unison) would otherwise be appended at
    the very end and lose every tie. Slot each missing one in right after BetterLyrics -- another
    Apple-Music-grade word-timing source -- once per version bump. Customised orders are kept."""
    stored = settings.get("lyrics_provider_order")
    if not stored or settings.get("lyrics_order_version", 1) >= LYRICS_ORDER_VERSION:
        return
    order = [n for n in stored if n in PROVIDER_LABELS]
    for name in PROVIDERS_FULL:
        if name in order:
            continue
        anchor = order.index("betterlyric") + 1 if name in ("lyricsplus", "unison") and "betterlyric" in order else len(order)
        order.insert(anchor, name)
    settings.set("lyrics_provider_order", order)
    settings.set("lyrics_order_version", LYRICS_ORDER_VERSION)


def lyrics_prefs(forced_provider: Optional[str] = None) -> LyricsPrefs:
    _migrate_order()
    order = settings.get("lyrics_provider_order") or None
    disabled = {d for d in (settings.get("lyrics_providers_disabled") or []) if d in PROVIDER_LABELS}
    return LyricsPrefs(order=order, disabled=disabled,
                       prefer_word_synced=bool(settings.get("prefer_word_synced", True)),
                       forced_provider=forced_provider if forced_provider in PROVIDER_LABELS else None)


def transcription_model_path() -> Optional[str]:
    """Local folder of the chosen Whisper model, or None for the automatic choice
    (also when the chosen model is no longer installed)."""
    choice = settings.get("transcription_model", "auto")
    if choice in WHISPER_COMPONENTS:
        rt = get_manager().runtime(choice)
        if rt:
            return rt["model_path"]
    return None


def preferred_aligner() -> str:
    choice = settings.get("preferred_aligner", "auto")
    return choice if choice in ALIGNER_CHOICES else "auto"


def payload() -> dict:
    prefs = lyrics_prefs()
    connected = bool(spotify_cookie())
    providers = [{"id": n, "label": PROVIDER_LABELS[n], "enabled": n not in prefs.disabled,
                  "needs_login": n == "spotify" and not connected,
                  "word_sync": n in WORD_SYNC_SOURCES}
                 for n in effective_order(prefs)]
    mgr = get_manager()
    models = [{"id": "auto", "label": "Automatisch (nach freiem GPU-Speicher)"}]
    labels = {c.id: c.title for c in mgr.components.values()}
    models += [{"id": cid, "label": labels[cid]} for cid in WHISPER_COMPONENTS
               if cid in labels and mgr.runtime(cid)]
    choice = settings.get("transcription_model", "auto")
    if choice not in {m["id"] for m in models}:
        choice = "auto"
    return {"lyrics_providers": providers, "prefer_word_synced": prefs.prefer_word_synced,
            "recommended_order": list(RECOMMENDED_ORDER),
            "transcription_models": models, "transcription_model": choice,
            "aligners": [{"id": a, "installed": a == "auto" or bool(mgr.runtime(a))} for a in ALIGNER_CHOICES],
            "preferred_aligner": preferred_aligner()}


def update(data: dict) -> List[str]:
    """Validate and store; returns the keys that changed. Unknown keys are ignored."""
    changed = []
    if "lyrics_provider_order" in data and isinstance(data["lyrics_provider_order"], list):
        order = [n for n in data["lyrics_provider_order"] if n in PROVIDER_LABELS]
        order += [n for n in PROVIDER_LABELS if n not in order]
        settings.set("lyrics_provider_order", order)
        settings.set("lyrics_order_version", LYRICS_ORDER_VERSION)
        changed.append("lyrics_provider_order")
    if "lyrics_providers_disabled" in data and isinstance(data["lyrics_providers_disabled"], list):
        settings.set("lyrics_providers_disabled", sorted({n for n in data["lyrics_providers_disabled"] if n in PROVIDER_LABELS}))
        changed.append("lyrics_providers_disabled")
    if "prefer_word_synced" in data:
        settings.set("prefer_word_synced", bool(data["prefer_word_synced"]))
        changed.append("prefer_word_synced")
    if "transcription_model" in data and (data["transcription_model"] == "auto" or data["transcription_model"] in WHISPER_COMPONENTS):
        settings.set("transcription_model", data["transcription_model"])
        changed.append("transcription_model")
    if data.get("preferred_aligner") in ALIGNER_CHOICES:
        settings.set("preferred_aligner", data["preferred_aligner"])
        changed.append("preferred_aligner")
    return changed
