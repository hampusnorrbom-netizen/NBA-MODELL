"""Lokalt webbgränssnitt (FastAPI) för NBA betting-modellen."""

from __future__ import annotations

import base64
import ctypes
import functools
import gc
import os
import secrets
import threading
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .backtest import run_walk_forward_backtest
from .config import (
    ALL_MARKETS,
    DB_PATH,
    DEFAULT_BANKROLL,
    DEFAULT_BOOKMAKERS,
    DEFAULT_KELLY_FRACTION,
    DEFAULT_MAX_STAKE_PCT,
    DEFAULT_MIN_EV_PCT,
    DEFAULT_ODDS_CSV,
    DEFAULT_SIMULATIONS,
    SUPPORTED_BOOKMAKERS,
    normalize_bookmaker,
    normalize_market,
    normalize_player_name,
)
from .data_fetcher import sync_positions, sync_seasons
from .db import (
    delete_bet,
    insert_bet,
    load_game_logs,
    load_player_pos_map,
    load_tracked_bets,
    save_odds_snapshots,
    settle_bet,
)
from .lineups import canonicalize_lineups, fetch_rotowire_lineups
from .ev import devig_multiplicative, expected_value, fair_odds_from_probs, fractional_kelly, implied_probability, scan_for_value
from .features import compute_defense_vs_position, compute_team_context, estimate_league_rate_correlation
from .live_context import (
    auto_settle_pending_bets,
    estimate_absence_adjustment,
    fetch_injury_report,
    fetch_current_slate,
    fetch_todays_games,
    group_dtd_players_by_team,
    group_out_players_by_team,
)
from .model import project_player
from .odds_sources import (
    fetch_odds_api_io_props,
    fetch_the_odds_api_props,
    fetch_unibet_se_props,
    load_odds_csv,
    odds_df_to_snapshots,
    resolve_matchup_from_logs,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ProjectRequest(BaseModel):
    player_name: str
    opp_abbr: str
    is_home: int = 1
    game_date: str | None = None
    minutes_override: float | None = None
    usage_bump: float = 1.0
    absent_teammates: list[str] = []
    market: str | None = "PRA"
    line: float | None = None
    book_odds: dict[str, float] = {}
    side: str = "over"
    n_sims: int = DEFAULT_SIMULATIONS


class OddsQuoteIn(BaseModel):
    player_name: str
    opp_abbr: str
    is_home: int = 1
    market: str
    line: float
    bookmaker: str
    over_odds: float | None = None
    under_odds: float | None = None


class ScanRequest(BaseModel):
    source: str = "csv"  # "csv" | "unibet" | "odds-api-io" | "odds-api" | "inline"
    quotes: list[OddsQuoteIn] = []
    save_csv: bool = False
    with_injuries: bool = True
    bankroll: float = DEFAULT_BANKROLL
    kelly_fraction: float = DEFAULT_KELLY_FRACTION
    min_ev_pct: float = 0.05
    n_sims: int = 3000
    quality_mode: bool = True
    max_per_player: int = 1
    max_picks: int = 30


class LogBetRequest(BaseModel):
    player_name: str
    market: str
    side: str
    line: float
    bookmaker: str
    odds: float
    stake: float
    model_prob: float | None = None
    game_date: str | None = None


class SettleBetRequest(BaseModel):
    actual_stat: float
    closing_odds: float | None = None


class SyncRequest(BaseModel):
    include_previous: bool = True


def create_app(db_path: Path | str = DB_PATH) -> FastAPI:
    app = FastAPI(title="NBA Betting-modell", version="0.2.0")
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    # Render-instansen har bara 512 MB: kör max ETT tungt anrop åt gången (skanning, backtest,
    # projektion, synk) så flera användare/flikar inte stapplar kopior av all data i minnet.
    heavy_lock = threading.Lock()

    def _serialized(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with heavy_lock:
                try:
                    return fn(*args, **kwargs)
                finally:
                    gc.collect()
                    try:
                        ctypes.CDLL("libc.so.6").malloc_trim(0)  # ger tillbaka minne till OS (Linux)
                    except Exception:
                        pass

        return wrapper

    # Enkel cache i minnet så flera användare / 0.1 CPU inte läser SQLite eller överbelastar API:er i onödan
    ttl_cache: dict[str, tuple[float, Any]] = {}
    db_cache: dict[str, Any] = {"logs": None, "pos_map": None, "loaded_at": 0.0}

    def _get_logs(force: bool = False) -> pd.DataFrame:
        now = time.monotonic()
        if force or db_cache["logs"] is None or (now - db_cache["loaded_at"]) > 600.0:
            db_cache["logs"] = load_game_logs(db_path)
            db_cache["pos_map"] = load_player_pos_map(db_path)
            db_cache["loaded_at"] = now
        return db_cache["logs"]

    def _get_pos_map() -> dict[int, str]:
        if db_cache["pos_map"] is None:
            _get_logs()
        return db_cache["pos_map"] or {}

    def _cache_get(key: str, max_age_s: float) -> Any | None:
        item = ttl_cache.get(key)
        if not item:
            return None
        ts, val = item
        if (time.monotonic() - ts) > max_age_s:
            ttl_cache.pop(key, None)
            return None
        return val

    def _cache_set(key: str, val: Any) -> None:
        ttl_cache[key] = (time.monotonic(), val)

    # Valfritt lösenord via miljövariabel APP_PASSWORD (öppen som standard)
    app_password = os.getenv("APP_PASSWORD", "").strip()
    if app_password:

        @app.middleware("http")
        async def basic_auth_middleware(request: Request, call_next):
            if request.url.path == "/health":
                return await call_next(request)
            auth = request.headers.get("Authorization", "")
            if auth.startswith("Basic "):
                try:
                    decoded = base64.b64decode(auth[6:]).decode("utf-8")
                    _, _, pwd = decoded.partition(":")
                    if secrets.compare_digest(pwd, app_password):
                        return await call_next(request)
                except Exception:
                    pass
            return JSONResponse(
                status_code=401,
                content={"detail": "Lösenord krävs."},
                headers={"WWW-Authenticate": 'Basic realm="NBA-modell"'},
            )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        logs = _get_logs()
        pos_map = _get_pos_map()
        seasons = sorted(logs["season"].unique().tolist()) if not logs.empty else []
        min_date = logs["game_date"].min().strftime("%Y-%m-%d") if not logs.empty else None
        max_date = logs["game_date"].max().strftime("%Y-%m-%d") if not logs.empty else None
        return {
            "game_log_rows": int(len(logs)),
            "seasons": seasons,
            "date_range": [min_date, max_date],
            "positions_cached": len(pos_map),
            "bookmakers": SUPPORTED_BOOKMAKERS,
            "markets": list(ALL_MARKETS),
            "has_odds_api_key": bool(os.getenv("ODDS_API_KEY", "").strip()),
            "has_odds_api_io_key": bool(os.getenv("ODDS_API_IO_KEY", "").strip()),
            "unibet_se_live_enabled": True,
        }

    @app.get("/api/players")
    def list_players() -> dict[str, Any]:
        logs = _get_logs()
        pos_map = _get_pos_map()
        if logs.empty:
            return {"players": []}
        latest = logs.sort_values("game_date").groupby("player_id", as_index=False).last()
        games_cnt = logs.groupby("player_id").size().to_dict()
        avg_min = logs.groupby("player_id")["min"].mean().to_dict()
        players = []
        for _, r in latest.iterrows():
            pid = int(r["player_id"])
            if games_cnt.get(pid, 0) < 3:
                continue
            players.append(
                {
                    "player_id": pid,
                    "player_name": str(r["player_name"]),
                    "team_abbr": str(r["team_abbr"]),
                    "pos_group": pos_map.get(pid, "F"),
                    "games": int(games_cnt[pid]),
                    "avg_min": round(float(avg_min[pid]), 1),
                }
            )
        players.sort(key=lambda p: p["avg_min"], reverse=True)
        return {"players": players}

    @app.get("/api/live/slate")
    def live_slate(date: str | None = Query(default=None), force: bool = Query(default=False)) -> dict[str, Any]:
        cache_key = f"slate:{date or 'today'}"
        if not force:
            cached = _cache_get(cache_key, max_age_s=180.0)
            if cached is not None:
                return cached
        errors: list[str] = []
        games_data: list[dict] = []
        injuries_data: list[dict] = []
        try:
            games = fetch_todays_games(target_date=date) if date else fetch_current_slate()
            games_data = [asdict(g) for g in games]
        except Exception as exc:
            errors.append(f"Kunde inte hämta matcher: {exc}")

        try:
            injuries = fetch_injury_report()
            injuries_data = [asdict(i) for i in injuries]
        except Exception as exc:
            errors.append(f"Kunde inte hämta skaderapport: {exc}")

        result = {"games": games_data, "injuries": injuries_data, "errors": errors}
        if games_data or injuries_data:
            _cache_set(cache_key, result)
        return result

    @app.post("/api/project")
    @_serialized
    def api_project(req: ProjectRequest) -> dict[str, Any]:
        logs = _get_logs()
        if logs.empty:
            raise HTTPException(status_code=400, detail="Ingen NBA-data i databasen. Synka data först.")
        pos_map = _get_pos_map()
        gdate = req.game_date or datetime.now().strftime("%Y-%m-%d")

        # Ta reda på spelarens lag för skadejustering
        p_norm = normalize_player_name(req.player_name)
        p_rows = logs[logs["player_name"].map(normalize_player_name) == p_norm]
        team_abbr = str(p_rows.sort_values("game_date")["team_abbr"].iloc[-1]) if not p_rows.empty else ""

        inj_adj = None
        if team_abbr and req.absent_teammates:
            inj_adj = estimate_absence_adjustment(
                game_logs=logs,
                player_name=req.player_name,
                team_abbr=team_abbr,
                absent_teammates=req.absent_teammates,
                as_of_date=gdate,
            )

        try:
            proj = project_player(
                game_logs=logs,
                player_name=req.player_name,
                opp_abbr=req.opp_abbr,
                game_date=gdate,
                is_home=req.is_home,
                n_sims=req.n_sims,
                minutes_override=req.minutes_override,
                usage_bump=req.usage_bump,
                pos_map=pos_map,
                injury_adjustment=inj_adj,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        if proj is None:
            raise HTTPException(status_code=404, detail=f"Saknar tillräcklig historik för {req.player_name!r}.")

        markets_out = []
        for m in ALL_MARKETS:
            arr = proj.samples[m]
            p25, p50, p75 = np.percentile(arr, [25, 50, 75])
            markets_out.append(
                {
                    "market": m,
                    "mean": round(proj.means[m], 2),
                    "std": round(proj.stds[m], 2),
                    "p25": round(float(p25), 1),
                    "median": round(float(p50), 1),
                    "p75": round(float(p75), 1),
                }
            )

        ev_calc = None
        if req.line is not None and req.market:
            mkt = normalize_market(req.market)
            p_over = proj.prob_over(mkt, req.line)
            p_under = proj.prob_under(mkt, req.line)
            p_push = proj.prob_push(mkt, req.line)
            side = req.side.lower()
            win_p = p_over if side == "over" else p_under
            book_rows = []
            for bk, odds_val in req.book_odds.items():
                if odds_val and odds_val > 1.0:
                    ev_v = expected_value(win_p, odds_val, push_prob=p_push)
                    k_pct = fractional_kelly(win_p, odds_val, push_prob=p_push)
                    book_rows.append(
                        {
                            "bookmaker": SUPPORTED_BOOKMAKERS.get(normalize_bookmaker(bk), bk),
                            "odds": odds_val,
                            "ev_pct": round(ev_v * 100.0, 2),
                            "kelly_pct": round(k_pct * 100.0, 2),
                            "implied_prob": round(implied_probability(odds_val) * 100.0, 1),
                        }
                    )
            book_rows.sort(key=lambda r: r["odds"], reverse=True)
            ev_calc = {
                "market": mkt,
                "line": req.line,
                "side": side.upper(),
                "p_over": round(p_over * 100.0, 1),
                "p_under": round(p_under * 100.0, 1),
                "p_push": round(p_push * 100.0, 1),
                "fair_over": round(fair_odds_from_probs(p_over, p_push), 2),
                "fair_under": round(fair_odds_from_probs(p_under, p_push), 2),
                "books": book_rows,
            }

        return {
            "player_name": proj.player_name,
            "team_abbr": proj.team_abbr,
            "opp_abbr": proj.opp_abbr,
            "pos_group": proj.pos_group,
            "is_home": proj.is_home,
            "is_b2b": proj.is_b2b,
            "games_played": proj.games_played,
            "min_proj": round(proj.min_proj, 1),
            "applied_min_bump": proj.applied_min_bump,
            "applied_pts_mult": proj.applied_pts_mult,
            "dvp_factors": proj.dvp_factors,
            "injury_notes": proj.injury_notes,
            "markets": markets_out,
            "ev_calc": ev_calc,
        }

    @app.get("/api/odds/csv")
    def get_csv_odds() -> dict[str, Any]:
        if not DEFAULT_ODDS_CSV.exists():
            return {"rows": []}
        df = load_odds_csv(DEFAULT_ODDS_CSV)
        rows = []
        for _, r in df.iterrows():
            rows.append(
                {
                    "player_name": str(r["player_name"]),
                    "opp_abbr": str(r.get("opp_abbr", "")),
                    "is_home": int(r.get("is_home", 1)),
                    "market": str(r["market"]),
                    "line": float(r["line"]),
                    "bookmaker": str(r["bookmaker"]),
                    "over_odds": float(r["over_odds"]) if pd.notna(r.get("over_odds")) else None,
                    "under_odds": float(r["under_odds"]) if pd.notna(r.get("under_odds")) else None,
                }
            )
        return {"rows": rows}

    @app.post("/api/scan")
    @_serialized
    def api_scan(req: ScanRequest) -> dict[str, Any]:
        scan_key = "scan:" + req.model_dump_json()
        cached_scan = _cache_get(scan_key, max_age_s=120.0)
        if cached_scan is not None:
            return cached_scan
        for k in [k for k in ttl_cache if k.startswith("scan:")]:
            ttl_cache.pop(k, None)  # behåll bara senaste skanningen i minnet
        result = _run_scan(req)
        _cache_set(scan_key, result)
        return result

    def _run_scan(req: ScanRequest) -> dict[str, Any]:
        logs = _get_logs()
        if logs.empty:
            raise HTTPException(status_code=400, detail="Ingen NBA-data i databasen.")
        pos_map = _get_pos_map()
        gdate = datetime.now().strftime("%Y-%m-%d")

        meta: dict[str, Any] = {"source": req.source, "quality_mode": bool(req.quality_mode)}
        if req.source == "unibet":
            cached_u = _cache_get("unibet_se_props", max_age_s=120.0)
            if cached_u is not None:
                odds_df, fetch_meta = cached_u
                odds_df = odds_df.copy()
                meta.update(fetch_meta)
                meta["cached"] = True
            else:
                try:
                    odds_df, fetch_meta = fetch_unibet_se_props()
                    odds_df = resolve_matchup_from_logs(odds_df, logs)
                    _cache_set("unibet_se_props", (odds_df, fetch_meta))
                    meta.update(fetch_meta)
                except Exception as exc:
                    raise HTTPException(status_code=502, detail=f"Kunde inte hämta Unibet SE odds: {exc}")
        elif req.source == "odds-api-io":
            try:
                odds_df, fetch_meta = fetch_odds_api_io_props()
                odds_df = resolve_matchup_from_logs(odds_df, logs)
                meta.update(fetch_meta)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc))
        elif req.source == "odds-api":
            try:
                odds_df, fetch_meta = fetch_the_odds_api_props()
                odds_df = resolve_matchup_from_logs(odds_df, logs)
                meta.update(fetch_meta)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc))
        elif req.source == "inline":
            if not req.quotes:
                raise HTTPException(status_code=400, detail="Inga oddsrader inskickade.")
            odds_df = pd.DataFrame(
                [
                    {
                        "game_date": gdate,
                        "player_name": q.player_name,
                        "opp_abbr": q.opp_abbr.upper(),
                        "is_home": q.is_home,
                        "market": normalize_market(q.market),
                        "line": q.line,
                        "bookmaker": normalize_bookmaker(q.bookmaker),
                        "over_odds": q.over_odds,
                        "under_odds": q.under_odds,
                        "minutes_override": None,
                        "usage_bump": 1.0,
                    }
                    for q in req.quotes
                ]
            )
            if req.save_csv:
                DEFAULT_ODDS_CSV.parent.mkdir(parents=True, exist_ok=True)
                odds_df.to_csv(DEFAULT_ODDS_CSV, index=False)
        else:
            if not DEFAULT_ODDS_CSV.exists():
                raise HTTPException(status_code=404, detail=f"Hittade inte {DEFAULT_ODDS_CSV}.")
            odds_df = load_odds_csv(DEFAULT_ODDS_CSV)

        if not odds_df.empty:
            save_odds_snapshots(odds_df_to_snapshots(odds_df, source=req.source), db_path=db_path)

        out_by_team: dict[str, list[str]] | None = None
        dtd_by_team: dict[str, list[str]] | None = None
        if req.with_injuries:
            try:
                cached_inj = _cache_get("injuries_raw", max_age_s=180.0)
                if cached_inj is None:
                    cached_inj = fetch_injury_report()
                    _cache_set("injuries_raw", cached_inj)
                out_by_team = group_out_players_by_team(cached_inj)
                dtd_by_team = group_dtd_players_by_team(cached_inj)
                meta["injuries_loaded"] = sum(len(v) for v in out_by_team.values())
                meta["dtd_loaded"] = sum(len(v) for v in dtd_by_team.values())
            except Exception:
                meta["injuries_loaded"] = 0

        lineups = None
        try:
            lineups = _cache_get("rotowire_lineups", max_age_s=300.0)
            if lineups is None:
                lineups = fetch_rotowire_lineups()
                _cache_set("rotowire_lineups", lineups)
            lineups = canonicalize_lineups(lineups, logs["player_name"].dropna().unique())
            meta["lineups_loaded"] = len(lineups)
            meta["lineups_confirmed"] = sum(1 for lu in lineups.values() if lu.confirmed)
            # Lägg in Rotowires Out/Ques i skadelistorna (utöver ESPN), utan dubbletter
            out_by_team = {k: list(v) for k, v in (out_by_team or {}).items()}
            dtd_by_team = {k: list(v) for k, v in (dtd_by_team or {}).items()}
            for team, lu in (lineups.items() if req.with_injuries else []):
                have_out = {normalize_player_name(n) for n in out_by_team.get(team, [])}
                for n in lu.out:
                    if normalize_player_name(n) not in have_out:
                        out_by_team.setdefault(team, []).append(n)
                have_dtd = {normalize_player_name(n) for n in dtd_by_team.get(team, [])}
                for n, _st in lu.questionable:
                    if normalize_player_name(n) not in have_dtd and normalize_player_name(n) not in have_out:
                        dtd_by_team.setdefault(team, []).append(n)
        except Exception:
            lineups = None
            meta["lineups_loaded"] = 0

        bets, warnings = scan_for_value(
            game_logs=logs,
            odds_df=odds_df,
            game_date=gdate,
            bankroll=req.bankroll,
            kelly_fraction=req.kelly_fraction,
            max_stake_pct=DEFAULT_MAX_STAKE_PCT,
            min_ev_pct=req.min_ev_pct,
            allowed_books=DEFAULT_BOOKMAKERS,
            n_sims=req.n_sims,
            pos_map=pos_map,
            out_by_team=out_by_team,
            dtd_by_team=dtd_by_team,
            shrink_to_market=req.quality_mode,
            max_per_player=req.max_per_player if req.quality_mode else None,
            min_games_filter=6 if req.quality_mode else 0,
            min_minutes_filter=16.0 if req.quality_mode else 0.0,
            lineups=lineups,
        )
        if req.quality_mode and req.max_picks > 0:
            # Max 3 spel per match (sorterat bäst först) så listan täcker alla matcher, sedan topp N.
            per_game: dict[frozenset, int] = {}
            picked = []
            for b in bets:
                gk = frozenset((str(b.team), str(b.opp)))
                if per_game.get(gk, 0) >= 3:
                    continue
                per_game[gk] = per_game.get(gk, 0) + 1
                picked.append(b)
            bets = picked[: req.max_picks]

        # Skicka även tillbaka råa oddsrader (begränsat) så användaren kan fylla i andra bolag
        preview_quotes = []
        if not odds_df.empty:
            for _, r in odds_df.head(150).iterrows():
                preview_quotes.append(
                    {
                        "player_name": str(r["player_name"]),
                        "opp_abbr": str(r.get("opp_abbr", "")),
                        "is_home": int(r.get("is_home", 1)),
                        "market": str(r["market"]),
                        "line": float(r["line"]),
                        "bookmaker": str(r["bookmaker"]),
                        "over_odds": float(r["over_odds"]) if pd.notna(r.get("over_odds")) else None,
                        "under_odds": float(r["under_odds"]) if pd.notna(r.get("under_odds")) else None,
                    }
                )

        return {
            "meta": meta,
            "warnings": warnings[:15],
            "bets": [
                {
                    **asdict(b),
                    "model_prob_pct": round(b.model_prob * 100.0, 1),
                    "raw_ev_pct_display": round(b.raw_ev_pct * 100.0, 2),
                    "ev_pct_display": round(b.ev_pct * 100.0, 2),
                    "edge_pct_display": round(b.edge_pct * 100.0, 2),
                    "kelly_pct_display": round(b.kelly_pct * 100.0, 2),
                }
                for b in bets
            ],
            "quotes_count": int(len(odds_df)),
            "preview_quotes": preview_quotes,
        }

    @app.get("/api/backtest")
    @_serialized
    def api_backtest(days: int = 15, max_players: int = 40, use_dvp: bool = True) -> dict[str, Any]:
        bt_key = f"backtest:{days}:{max_players}:{use_dvp}"
        cached_bt = _cache_get(bt_key, max_age_s=1800.0)
        if cached_bt is not None:
            return cached_bt
        logs = _get_logs()
        if logs.empty:
            raise HTTPException(status_code=400, detail="Ingen NBA-data i databasen.")
        pos_map = _get_pos_map() if use_dvp else None
        detail, metrics = run_walk_forward_backtest(
            game_logs=logs,
            min_player_games=8,
            max_eval_dates=days,
            max_players_per_date=max_players,
            n_sims=1200,
            pos_map=pos_map,
        )
        result_bt = {
            "n_obs": int(len(detail)),
            "used_dvp": bool(pos_map),
            "metrics": [asdict(m) for m in metrics],
        }
        _cache_set(bt_key, result_bt)
        return result_bt

    @app.get("/api/bets")
    def get_bets(auto_settle: bool = Query(default=True)) -> dict[str, Any]:
        auto_summary = None
        if auto_settle and _cache_get("auto_settle_run", max_age_s=300.0) is None:
            try:
                auto_summary = auto_settle_pending_bets(db_path=db_path)
                _cache_set("auto_settle_run", True)
            except Exception:
                auto_summary = None

        df = load_tracked_bets(db_path)
        if df.empty:
            return {
                "summary": {"total": 0, "settled": 0, "staked": 0, "profit": 0, "roi": 0, "clv": None},
                "bets": [],
                "auto_settle": auto_summary,
            }
        # Räkna bara avgjorda spel (win/loss/push) i omsättning & ROI; void (DNP) återbetalas
        settled = df[df["result"].isin(["win", "loss", "push"])]
        staked = float(settled["stake"].sum()) if not settled.empty else 0.0
        profit = float(settled["profit"].sum()) if not settled.empty else 0.0
        roi = (profit / staked * 100.0) if staked > 0 else 0.0
        clv_df = df[df["closing_odds"].notna() & (df["closing_odds"] > 1.0)]
        clv = float(((clv_df["odds"] / clv_df["closing_odds"]) - 1.0).mean() * 100.0) if not clv_df.empty else None

        bets = []
        for _, r in df.iterrows():
            bets.append(
                {
                    "id": int(r["id"]),
                    "game_date": str(r["game_date"]),
                    "player_name": str(r["player_name"]),
                    "market": str(r["market"]),
                    "side": str(r["side"]).upper(),
                    "line": float(r["line"]),
                    "bookmaker": SUPPORTED_BOOKMAKERS.get(str(r["bookmaker"]), str(r["bookmaker"])),
                    "odds": float(r["odds"]),
                    "closing_odds": float(r["closing_odds"]) if pd.notna(r["closing_odds"]) else None,
                    "stake": float(r["stake"]),
                    "actual_stat": float(r["actual_stat"]) if pd.notna(r["actual_stat"]) else None,
                    "result": str(r["result"]),
                    "profit": float(r["profit"]) if pd.notna(r["profit"]) else None,
                }
            )
        return {
            "summary": {
                "total": int(len(df)),
                "settled": int(len(settled)),
                "staked": round(staked, 0),
                "profit": round(profit, 2),
                "roi": round(roi, 2),
                "clv": round(clv, 2) if clv is not None else None,
            },
            "bets": bets,
            "auto_settle": auto_summary,
        }

    @app.post("/api/bets/auto-settle")
    def api_auto_settle(recheck: bool = Query(default=False)) -> dict[str, Any]:
        result = auto_settle_pending_bets(db_path=db_path, recheck_settled=recheck)
        _cache_set("auto_settle_run", True)
        return result

    @app.delete("/api/bets/{bet_id}")
    def api_delete_bet(bet_id: int) -> dict[str, Any]:
        ok = delete_bet(bet_id, db_path=db_path)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Hittade inget spel med id={bet_id}")
        return {"deleted": bet_id}

    @app.post("/api/bets")
    def api_log_bet(req: LogBetRequest) -> dict[str, Any]:
        ev_pct = None
        fair = None
        if req.model_prob and 0 < req.model_prob < 1:
            ev_pct = expected_value(req.model_prob, req.odds)
            fair = fair_odds_from_probs(req.model_prob)
        bet_id = insert_bet(
            {
                "placed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "game_date": req.game_date or datetime.now().strftime("%Y-%m-%d"),
                "player_name": req.player_name,
                "market": normalize_market(req.market),
                "side": req.side.lower(),
                "line": req.line,
                "bookmaker": normalize_bookmaker(req.bookmaker),
                "odds": req.odds,
                "model_prob": req.model_prob,
                "fair_odds": round(fair, 3) if fair else None,
                "ev_pct": ev_pct,
                "stake": req.stake,
                "closing_odds": None,
                "actual_stat": None,
                "result": "pending",
                "profit": None,
            },
            db_path=db_path,
        )
        return {"id": bet_id}

    @app.post("/api/bets/{bet_id}/settle")
    def api_settle_bet(bet_id: int, req: SettleBetRequest) -> dict[str, Any]:
        try:
            updated = settle_bet(bet_id, actual_stat=req.actual_stat, closing_odds=req.closing_odds, db_path=db_path)
            return {"bet": updated}
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/sync")
    @_serialized
    def api_sync(req: SyncRequest) -> dict[str, Any]:
        try:
            counts = sync_seasons(db_path=db_path, include_previous=req.include_previous)
            pos_count = sync_positions(db_path=db_path)
            _get_logs(force=True)
            return {"seasons_synced": counts, "positions_synced": pos_count}
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Synk misslyckades: {exc}")

    return app
