"""ASGI-entrypoint för produktionshosting (t.ex. Render, Railway, Fly.io, Docker)."""

from __future__ import annotations

import logging
import os
import threading

from dotenv import load_dotenv

from .data_fetcher import sync_positions, sync_seasons
from .db import load_game_logs
from .web import create_app

load_dotenv()
logger = logging.getLogger("nba_modell.asgi")


def _bootstrap_if_empty() -> None:
    """Synkar NBA-data i bakgrunden om molnservern startar med en tom databas."""
    if os.getenv("DISABLE_AUTO_SYNC", "").strip() in ("1", "true", "yes"):
        return
    try:
        logs = load_game_logs()
        if not logs.empty:
            return
        logger.info("Tom databas upptäckt — startar automatisk synk i bakgrunden...")

        def _worker() -> None:
            try:
                counts = sync_seasons(include_previous=True)
                pos_n = sync_positions()
                logger.info("Auto-synk klar: %s | positioner=%s", counts, pos_n)
            except Exception as exc:  # pragma: no cover - network dependent
                logger.warning("Auto-synk misslyckades: %s", exc)

        threading.Thread(target=_worker, daemon=True, name="nba-auto-sync").start()
    except Exception as exc:
        logger.warning("Kunde inte kontrollera databas vid start: %s", exc)


app = create_app()
_bootstrap_if_empty()
