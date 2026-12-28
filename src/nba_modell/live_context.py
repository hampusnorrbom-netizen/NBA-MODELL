"""Live-kontext: dagens NBA-matcher, skaderapport (ESPN) & on/off skade-bumps."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

from .config import normalize_player_name
from .odds_sources import NBA_TEAM_NAME_TO_ABBR

ESPN_ABBR_MAP: dict[str, str] = {
    "GS": "GSW",
    "NO": "NOP",
    "NY": "NYK",
    "SA": "SAS",
    "UTAH": "UTA",
    "WSH": "WAS",
}


def normalize_espn_team_abbr(raw: str) -> str:
    abbr = str(raw or "").strip().upper()
    return ESPN_ABBR_MAP.get(abbr, abbr)


@dataclass
class ScheduledGame:
    event_id: str
    game_date: str
    commence_utc: str
    home_team: str
    away_team: str
    home_name: str
    away_name: str
    status: str


@dataclass
class InjuryEntry:
    team_abbr: str
    player_name: str
    status: str
    comment: str
    updated: str

    @property
    def is_out(self) -> bool:
        s = self.status.strip().lower()
        return s in ("out", "suspension", "suspended", "inactive")


@dataclass
class InjuryAdjustment:
    minutes_bump: float = 0.0
    pts_mult: float = 1.0
    reb_mult: float = 1.0
    ast_mult: float = 1.0
    missing_teammates: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def fetch_todays_games(
    target_date: date | str | None = None,
    timeout: int = 12,
) -> list[ScheduledGame]:
    """Hämtar NBA-matcher från ESPN:s publika scoreboard API."""
    params: dict[str, str] = {}
    if target_date is not None:
        if isinstance(target_date, str):
            d_str = target_date.replace("-", "")
        else:
            d_str = target_date.strftime("%Y%m%d")
        params["dates"] = d_str

    resp = requests.get(
        "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard",
        params=params,
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()

    games: list[ScheduledGame] = []
    for ev in payload.get("events", []):
        comps = ev.get("competitions", [])
        if not comps:
            continue
        competitors = comps[0].get("competitors", [])
        home = next((c for c in competitors if c.get("homeAway") == "home"), None)
        away = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if not home or not away:
            continue
        date_iso = str(ev.get("date", ""))
        status_text = (
            ev.get("status", {}).get("type", {}).get("shortDetail")
            or ev.get("status", {}).get("type", {}).get("description")
            or ""
        )
        games.append(
            ScheduledGame(
                event_id=str(ev.get("id", "")),
                game_date=date_iso[:10],
                commence_utc=date_iso,
                home_team=normalize_espn_team_abbr(home["team"].get("abbreviation", "")),
                away_team=normalize_espn_team_abbr(away["team"].get("abbreviation", "")),
                home_name=str(home["team"].get("displayName", "")),
                away_name=str(away["team"].get("displayName", "")),
                status=str(status_text),
            )
        )
    return games


def fetch_current_slate(timeout: int = 12) -> list[ScheduledGame]:
    """Dagens/nattens omgång: ej färdigspelade matcher som startar inom 12 h efter nästa tip-off.

    ESPN:s standard-scoreboard visar fortfarande gårdagens spelade matcher på svensk förmiddag,
    så vi hämtar USA-datum för idag + imorgon och filtrerar bort `Final`.
    """
    from datetime import timedelta
    from zoneinfo import ZoneInfo

    today_et = datetime.now(ZoneInfo("America/New_York")).date()
    by_id: dict[str, ScheduledGame] = {}
    for d in (today_et - timedelta(days=1), today_et, today_et + timedelta(days=1)):
        try:
            for g in fetch_todays_games(target_date=d, timeout=timeout):
                by_id[g.event_id] = g
        except Exception:
            continue

    def _start(g: ScheduledGame):
        try:
            return datetime.fromisoformat(g.commence_utc.replace("Z", "+00:00"))
        except ValueError:
            return None

    now = datetime.now(timezone.utc)
    open_games = [
        g for g in by_id.values()
        if not g.status.strip().lower().startswith(("final", "postponed", "canceled", "cancelled"))
        and _start(g) is not None
        and _start(g) > now - timedelta(hours=4)
    ]
    upcoming = [_start(g) for g in open_games if _start(g) >= now]
    if upcoming:
        cutoff = min(upcoming) + timedelta(hours=12)
        open_games = [g for g in open_games if _start(g) <= cutoff]
    open_games.sort(key=lambda g: g.commence_utc)
    return open_games


def fetch_injury_report(timeout: int = 12) -> list[InjuryEntry]:
    """Hämtar aktuell skaderapport för alla 30 NBA-lag från ESPN:s publika API."""
    resp = requests.get(
        "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries",
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()

    entries: list[InjuryEntry] = []
    for team_block in payload.get("injuries", []):
        team_name = str(team_block.get("displayName", "")).strip()
        team_abbr = NBA_TEAM_NAME_TO_ABBR.get(team_name, "")
        for inj in team_block.get("injuries", []):
            athlete = inj.get("athlete", {}) or {}
            name = str(athlete.get("displayName", "")).strip()
            if not name:
                continue
            status = str(inj.get("status", "")).strip()
            comment = str(inj.get("shortComment") or inj.get("longComment") or "").strip()
            updated = str(inj.get("date") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
            entries.append(
                InjuryEntry(
                    team_abbr=team_abbr,
                    player_name=name,
                    status=status,
                    comment=comment,
                    updated=updated,
                )
            )
    return entries


def group_out_players_by_team(injuries: list[InjuryEntry], include_dtd: bool = False) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for inj in injuries:
        if not inj.team_abbr:
            continue
        is_dtd = inj.status.strip().lower() in ("day-to-day", "questionable", "doubtful")
        if inj.is_out or (include_dtd and is_dtd):
            grouped.setdefault(inj.team_abbr, []).append(inj.player_name)
    return grouped


def group_dtd_players_by_team(injuries: list[InjuryEntry]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for inj in injuries:
        if not inj.team_abbr:
            continue
        if inj.status.strip().lower() in ("day-to-day", "questionable", "doubtful"):
            grouped.setdefault(inj.team_abbr, []).append(inj.player_name)
    return grouped


def estimate_opponent_def_adjustment(
    game_logs: pd.DataFrame,
    opp_abbr: str,
    opp_out_players: list[str],
    as_of_date: str | pd.Timestamp | None = None,
) -> tuple[float, list[str]]:
    """Beräknar skadejustering av motståndarlagets Defensive Rating (on/off för frånvarande starters).

    Returnerar (def_pts_multiplier, notes). >1.0 betyder sämre försvar (mer poäng insläppta).
    """
    if game_logs.empty or not opp_abbr or not opp_out_players:
        return 1.0, []

    df = game_logs if pd.api.types.is_datetime64_any_dtype(game_logs["game_date"]) else game_logs.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["game_date"]):
        df["game_date"] = pd.to_datetime(df["game_date"])
    if as_of_date is not None:
        df = df[df["game_date"] < pd.Timestamp(as_of_date)]

    opp = opp_abbr.strip().upper()
    opp_games_rows = df[df["team_abbr"] == opp]
    if opp_games_rows.empty:
        return 1.0, []

    max_date = df["game_date"].max()
    recent_cutoff = max_date - pd.Timedelta(days=120)
    opp_recent = opp_games_rows[opp_games_rows["game_date"] >= recent_cutoff]
    if opp_recent.empty:
        return 1.0, []

    # Bara färska frånvaron (spelat i någon av lagets senaste 5 matcher) justerar defensiv rating!
    recent_5_gids = set(
        opp_recent[["game_id", "game_date"]].drop_duplicates().sort_values("game_date").tail(5)["game_id"]
    )
    all_opp_gids = set(opp_recent["game_id"].unique())
    if len(all_opp_gids) < 6:
        return 1.0, []

    # Räkna poäng som motståndarlaget (opp) släppt till per match
    allowed_by_game = (
        df[(df["opp_abbr"] == opp) & (df["game_id"].isin(all_opp_gids))]
        .groupby("game_id")["pts"]
        .sum()
    )
    if len(allowed_by_game) < 6:
        return 1.0, []

    opp_norm = opp_recent["player_name"].map(normalize_player_name)
    total_delta = 0.0
    notes: list[str] = []

    for mate_raw in opp_out_players:
        m_norm = normalize_player_name(mate_raw)
        if not m_norm:
            continue
        m_df = opp_recent[(opp_norm == m_norm) & (opp_recent["min"] >= 6.0)]
        if len(m_df) < 3:
            continue
        recent_played = len(set(m_df["game_id"]) & recent_5_gids)
        if recent_played == 0:
            continue
        avg_min = float(m_df["min"].mean())
        if avg_min < 20.0:
            continue
        freshness = float(recent_played / max(1, len(recent_5_gids)))

        mate_gids = set(m_df["game_id"])
        with_pts = allowed_by_game[allowed_by_game.index.isin(mate_gids)]
        without_pts = allowed_by_game[~allowed_by_game.index.isin(mate_gids)]

        # On/off defensiv skillnad (släpper laget in fler poäng utan spelaren?)
        if len(with_pts) >= 4 and len(without_pts) >= 3:
            raw_diff = (float(without_pts.mean()) / max(90.0, float(with_pts.mean()))) - 1.0
            w = float(min(0.45, len(without_pts) / (len(without_pts) + 8.0)))
            delta = float(np.clip(raw_diff * w, -0.04, 0.05)) * freshness
            if abs(delta) >= 0.008:
                total_delta += delta
                name_disp = str(m_df["player_name"].iloc[-1])
                notes.append(f"Motst. DefRtg {delta * 100:+.1f}% ({name_disp} OUT)")

    mult = float(np.clip(1.0 + total_delta, 0.94, 1.08))
    return mult, notes


def fetch_completed_player_stats_espn(
    dates: list[str],
    timeout: int = 12,
) -> dict[str, list[dict]]:
    """Hämtar boxscore-stats (PTS, REB, AST, MIN, DNP) från färdigspelade NBA-matcher via ESPN.

    Returnerar dict: normalize_player_name(namn) -> lista av {game_date, did_not_play, min, pts, reb, ast}.
    """
    session = requests.Session()
    by_player: dict[str, list[dict]] = {}
    seen_events: set[str] = set()

    for d_raw in sorted({d.replace("-", "")[:8] for d in dates if d}):
        resp = session.get(
            "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard",
            params={"dates": d_raw},
            timeout=timeout,
        )
        if not resp.ok:
            continue
        for ev in resp.json().get("events", []):
            eid = str(ev.get("id", ""))
            if not eid or eid in seen_events:
                continue
            completed = bool(ev.get("status", {}).get("type", {}).get("completed", False))
            if not completed:
                continue
            seen_events.add(eid)
            gdate = str(ev.get("date", ""))[:10]
            s_resp = session.get(
                "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary",
                params={"event": eid},
                timeout=timeout,
            )
            if not s_resp.ok:
                continue
            for team_block in s_resp.json().get("boxscore", {}).get("players", []):
                stat_groups = team_block.get("statistics", [])
                if not stat_groups:
                    continue
                sg = stat_groups[0]
                labels = [str(x).upper() for x in sg.get("labels", [])]
                idx_min = labels.index("MIN") if "MIN" in labels else -1
                idx_pts = labels.index("PTS") if "PTS" in labels else -1
                idx_reb = labels.index("REB") if "REB" in labels else -1
                idx_ast = labels.index("AST") if "AST" in labels else -1
                if idx_pts < 0 or idx_reb < 0 or idx_ast < 0:
                    continue

                for ath in sg.get("athletes", []):
                    name = str((ath.get("athlete") or {}).get("displayName", "")).strip()
                    if not name:
                        continue
                    dnp = bool(ath.get("didNotPlay", False))
                    stats = ath.get("stats") or []

                    def _num(i: int) -> float:
                        if i < 0 or i >= len(stats):
                            return 0.0
                        try:
                            return float(str(stats[i]).split(":")[0])
                        except ValueError:
                            return 0.0

                    entry = {
                        "event_id": eid,
                        "commence_utc": str(ev.get("date", "")),
                        "game_date": gdate,
                        "espn_date": f"{d_raw[:4]}-{d_raw[4:6]}-{d_raw[6:8]}",
                        "did_not_play": dnp,
                        "min": 0.0 if dnp else _num(idx_min),
                        "pts": 0.0 if dnp else _num(idx_pts),
                        "reb": 0.0 if dnp else _num(idx_reb),
                        "ast": 0.0 if dnp else _num(idx_ast),
                    }
                    by_player.setdefault(normalize_player_name(name), []).append(entry)

    return by_player


def _parse_utc(value: object) -> datetime | None:
    """Tolkar '2026-12-24T00:00Z' / '2026-12-24T00:00:00Z' / ISO med offset till UTC-datetime."""
    text = str(value or "").strip()
    if not text or text.lower() == "nan":
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def pick_game_for_bet(entries: list[dict], placed_at: object, bet_date: date) -> dict | None:
    """Väljer rätt färdigspelad match för ett spel.

    Regel: första matchen som startar EFTER att spelet loggades (spel läggs före tip-off).
    Fallback (saknad/ogiltig loggtid, eller spelet loggat efter matchen): match vars ESPN-datum
    (USA-datum) är exakt spelets datum. Aldrig 'närmaste dag +-1', eftersom det kan ta gårdagens match
    medan kvällens match inte är färdigspelad än.
    """
    placed = _parse_utc(placed_at)
    if placed is not None:
        tolerance = timedelta(minutes=5)
        horizon = timedelta(hours=48)
        later = []
        for e in entries:
            c = _parse_utc(e.get("commence_utc"))
            if c is not None and placed - tolerance <= c <= placed + horizon:
                later.append((c, e))
        if later:
            later.sort(key=lambda x: x[0])
            return later[0][1]
    exact = [e for e in entries if str(e.get("espn_date", ""))[:10] == bet_date.isoformat()]
    if exact:
        exact.sort(key=lambda e: str(e.get("commence_utc", "")))
        return exact[0]
    return None


def auto_settle_pending_bets(
    db_path: str | object | None = None,
    stats_fetcher=None,
    recheck_settled: bool = False,
) -> dict:
    """Rättar automatiskt väntande spel mot färdigspelade ESPN-boxscores.

    recheck_settled=True räknar om även redan rättade spel med samma (korrekta) matchregel,
    rättar de som blev fel och sätter tillbaka spel till väntande om deras match inte är färdigspelad.
    """
    from .config import DB_PATH, MARKET_COMPONENTS
    from .db import load_tracked_bets, reset_bet, settle_bet, void_bet

    empty = {"checked": 0, "settled": 0, "voided": 0, "still_pending": 0, "corrected": 0, "reset": 0, "details": []}
    target_db = db_path or DB_PATH
    df = load_tracked_bets(db_path=target_db)
    if df.empty:
        return empty

    todo = df if recheck_settled else df[df["result"] == "pending"]
    if todo.empty:
        return empty

    # Datumfönster (-1, 0, +1 dag) runt varje spels datum (täcker US/SV tidszoner)
    date_candidates: set[str] = set()
    today_dt = date.today()
    for g_str in todo["game_date"].dropna().unique():
        try:
            gd = date.fromisoformat(str(g_str)[:10])
        except ValueError:
            continue
        for delta in (-1, 0, 1):
            d_cand = gd + timedelta(days=delta)
            if d_cand <= today_dt + timedelta(days=1):
                date_candidates.add(d_cand.strftime("%Y-%m-%d"))

    fetcher = stats_fetcher or fetch_completed_player_stats_espn
    stats_by_player = fetcher(sorted(date_candidates))

    settled_cnt = voided_cnt = corrected_cnt = reset_cnt = 0
    newly_settled_from_pending = 0
    details: list[dict] = []

    for _, row in todo.iterrows():
        bet_id = int(row["id"])
        was_result = str(row["result"])
        p_norm = normalize_player_name(str(row["player_name"]))
        market = str(row["market"]).upper()
        try:
            bet_dt = date.fromisoformat(str(row["game_date"])[:10])
        except ValueError:
            continue

        entries = stats_by_player.get(p_norm, [])
        if not entries:
            continue

        game_stat = pick_game_for_bet(entries, row.get("placed_at"), bet_dt)
        if game_stat is None:
            # Spelarens rätta match är inte färdigspelad. Var spelet rättat mot en annan match: återställ.
            if was_result != "pending":
                reset_bet(bet_id, db_path=target_db)
                reset_cnt += 1
                details.append({"id": bet_id, "player": str(row["player_name"]), "result": "reset", "was": was_result})
            continue

        if game_stat["did_not_play"] or game_stat["min"] <= 0:
            if was_result != "void":
                void_bet(bet_id, db_path=target_db)
                voided_cnt += 1
                if was_result == "pending":
                    newly_settled_from_pending += 1
                else:
                    corrected_cnt += 1
                details.append({"id": bet_id, "player": str(row["player_name"]), "result": "void", "was": was_result})
            continue

        comps = MARKET_COMPONENTS.get(market, ())
        if not comps:
            continue
        actual_val = sum(float(game_stat[c.lower()]) for c in comps)
        if was_result != "pending":
            old_actual = row.get("actual_stat")
            if pd.notna(old_actual) and abs(float(old_actual) - actual_val) < 1e-9:
                continue  # redan korrekt
        updated = settle_bet(bet_id, actual_stat=actual_val, db_path=target_db)
        if was_result == "pending":
            settled_cnt += 1
            newly_settled_from_pending += 1
        else:
            corrected_cnt += 1
        details.append(
            {
                "id": bet_id,
                "player": str(row["player_name"]),
                "market": market,
                "actual": actual_val,
                "result": updated["result"],
                "was": was_result,
                "profit": updated["profit"],
            }
        )

    still_pending = int((df["result"] == "pending").sum()) + reset_cnt - newly_settled_from_pending
    return {
        "checked": int(len(todo)),
        "settled": settled_cnt,
        "voided": voided_cnt,
        "corrected": corrected_cnt,
        "reset": reset_cnt,
        "still_pending": still_pending,
        "details": details,
    }


def estimate_absence_adjustment(
    game_logs: pd.DataFrame,
    player_name: str,
    team_abbr: str,
    absent_teammates: list[str],
    as_of_date: str | pd.Timestamp | None = None,
) -> InjuryAdjustment:
    """Beräknar data-driven minut- och usage-bump när lagkamrater är Out.

    Kombinerar spelarens faktiska on/off-splittar (strikt före as_of_date) med
    en försiktig rollbaserad prior baserad på den saknade spelarens minuter & snitt.
    """
    adj = InjuryAdjustment()
    if game_logs.empty or not absent_teammates:
        return adj

    df = game_logs.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    if as_of_date is not None:
        df = df[df["game_date"] < pd.Timestamp(as_of_date)]

    norm_col = df["player_name"].map(normalize_player_name)
    p_norm = normalize_player_name(player_name)
    p_df = df[(norm_col == p_norm) & (df["min"] >= 6.0)].copy()
    if len(p_df) < 5:
        return adj

    team_df = df[df["team_abbr"] == team_abbr.upper()]
    if team_df.empty:
        return adj

    team_norm = team_df["player_name"].map(normalize_player_name)
    player_game_ids = set(p_df["game_id"])

    # Hitta lagets senaste 5 matcher — skade-bump ska ENDAST appliceras för *nya* skador
    # som inte redan är inprisade i spelarens rullande EWMA-minuter/produktion!
    recent_team_games = (
        team_df[["game_id", "game_date"]]
        .drop_duplicates()
        .sort_values("game_date")
        .tail(5)
    )
    recent_5_gids = set(recent_team_games["game_id"])
    # Använd även bara senaste ~120 dagar för on/off-jämförelse (undviker föråldrad roll/säsong)
    max_date = df["game_date"].max()
    recent_window_cutoff = max_date - pd.Timedelta(days=120)

    total_min_bump = 0.0
    total_pts_delta = 0.0
    total_reb_delta = 0.0
    total_ast_delta = 0.0

    for mate_raw in absent_teammates:
        m_norm = normalize_player_name(mate_raw)
        if not m_norm or m_norm == p_norm:
            continue
        m_df = team_df[(team_norm == m_norm) & (team_df["min"] >= 6.0) & (team_df["game_date"] >= recent_window_cutoff)]
        if len(m_df) < 3:
            continue

        # Hur "färsk" är frånvaron? Om spelaren redan missat alla senaste 5 lagmatcherna
        # är frånvaron redan inprisad i lagkamraternas rullande snitt!
        recent_played = len(set(m_df["game_id"]) & recent_5_gids)
        if recent_played == 0:
            continue
        freshness = float(recent_played / max(1, len(recent_5_gids)))

        # Bara lagkamrater med relevant rotation (>= 18 min i snitt) ger bump
        mate_min = float(m_df["min"].mean())
        if mate_min < 18.0:
            continue
        mate_pts = float(m_df["pts"].mean())
        mate_ast = float(m_df["ast"].mean())
        mate_reb = float(m_df["reb"].mean())
        mate_display = str(m_df["player_name"].iloc[-1])

        # Försiktig rollbaserad prior (skalad med freshness!)
        player_min = float(p_df["min"].tail(10).mean())
        min_share = float(np.clip(mate_min / 34.0, 0.35, 1.10))
        headroom = float(np.clip((38.0 - player_min) / 14.0, 0.15, 1.0))
        prior_min_bump = 2.4 * min_share * headroom
        prior_pts_delta = float(np.clip((mate_pts / 110.0) * 0.30, 0.0, 0.07))
        prior_reb_delta = float(np.clip((mate_reb / 44.0) * 0.22, 0.0, 0.05))
        prior_ast_delta = float(np.clip((mate_ast / 26.0) * 0.25, 0.0, 0.06))

        # Empirisk on/off-splitt inom senaste fönstret
        p_same_team = p_df[(p_df["team_abbr"] == team_abbr.upper()) & (p_df["game_date"] >= recent_window_cutoff)]
        mate_games = set(m_df["game_id"]) & player_game_ids
        without_df = p_same_team[~p_same_team["game_id"].isin(mate_games)]
        with_df = p_same_team[p_same_team["game_id"].isin(mate_games)]
        n_wo = len(without_df)
        n_wi = len(with_df)

        if n_wo >= 4 and n_wi >= 4:
            w_emp = float(min(0.45, n_wo / (n_wo + 10.0)))
            emp_min_diff = float(np.clip(without_df["min"].mean() - with_df["min"].mean(), -2.0, 4.0))
            emp_pts = float(
                np.clip(
                    ((without_df["pts"] / without_df["min"]).mean() / max(0.05, (with_df["pts"] / with_df["min"]).mean())) - 1.0,
                    -0.08,
                    0.12,
                )
            )
            emp_reb = float(
                np.clip(
                    ((without_df["reb"] / without_df["min"]).mean() / max(0.02, (with_df["reb"] / with_df["min"]).mean())) - 1.0,
                    -0.08,
                    0.10,
                )
            )
            emp_ast = float(
                np.clip(
                    ((without_df["ast"] / without_df["min"]).mean() / max(0.02, (with_df["ast"] / with_df["min"]).mean())) - 1.0,
                    -0.08,
                    0.12,
                )
            )
            m_bump = ((1.0 - w_emp) * prior_min_bump + w_emp * emp_min_diff) * freshness
            p_delta = ((1.0 - w_emp) * prior_pts_delta + w_emp * emp_pts) * freshness
            r_delta = ((1.0 - w_emp) * prior_reb_delta + w_emp * emp_reb) * freshness
            a_delta = ((1.0 - w_emp) * prior_ast_delta + w_emp * emp_ast) * freshness
            note_src = f"on/off n={n_wo}/{n_wi}, färskhet {recent_played}/5"
        else:
            m_bump = prior_min_bump * freshness
            p_delta = prior_pts_delta * freshness
            r_delta = prior_reb_delta * freshness
            a_delta = prior_ast_delta * freshness
            note_src = f"prior {mate_min:.0f} min/m, färskhet {recent_played}/5"

        total_min_bump += m_bump
        total_pts_delta += p_delta
        total_reb_delta += r_delta
        total_ast_delta += a_delta
        adj.missing_teammates.append(mate_display)
        adj.notes.append(
            f"{mate_display} OUT → {m_bump:+.1f} min, PTS {p_delta * 100:+.1f}%, "
            f"REB {r_delta * 100:+.1f}%, AST {a_delta * 100:+.1f}% ({note_src})"
        )

    # Säkra tak så multipla skador inte stackar orimligt
    adj.minutes_bump = float(np.clip(total_min_bump, -2.0, 4.0))
    adj.pts_mult = float(np.clip(1.0 + total_pts_delta, 0.95, 1.10))
    adj.reb_mult = float(np.clip(1.0 + total_reb_delta, 0.95, 1.08))
    adj.ast_mult = float(np.clip(1.0 + total_ast_delta, 0.95, 1.10))
    return adj
