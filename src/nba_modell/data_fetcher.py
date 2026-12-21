"""Hämtar NBA game logs via nba_api (plus syntetisk demodata för offline-test)."""

from __future__ import annotations

import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DB_PATH, current_nba_season, previous_nba_season
from .db import upsert_game_logs, upsert_player_profiles


def normalize_pos_group(raw_pos: object) -> str:
    """Normaliserar NBA-positioner (t.ex. 'G-F', 'C-F') till 'G', 'F' eller 'C'."""
    text = str(raw_pos or "").strip().upper()
    if not text:
        return "F"
    first = text.split("-")[0].strip()
    if first.startswith("G"):
        return "G"
    if first.startswith("C"):
        return "C"
    return "F"


def _parse_minutes(val: object) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    text = str(val).strip()
    if not text:
        return 0.0
    if ":" in text:
        parts = text.split(":")
        try:
            return float(parts[0]) + float(parts[1]) / 60.0
        except ValueError:
            return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def _parse_matchup(matchup: str) -> tuple[str, int]:
    text = str(matchup).strip()
    if "vs." in text:
        parts = text.split("vs.")
        return parts[-1].strip(), 1
    if "@" in text:
        parts = text.split("@")
        return parts[-1].strip(), 0
    return "", 0


def normalize_league_game_log(raw: pd.DataFrame, season: str) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame()
    parsed = raw["MATCHUP"].apply(_parse_matchup)
    df = pd.DataFrame(
        {
            "game_id": raw["GAME_ID"].astype(str),
            "player_id": raw["PLAYER_ID"].astype(int),
            "player_name": raw["PLAYER_NAME"].astype(str).str.strip(),
            "team_abbr": raw["TEAM_ABBREVIATION"].astype(str).str.strip(),
            "opp_abbr": [p[0] for p in parsed],
            "game_date": pd.to_datetime(raw["GAME_DATE"]).dt.strftime("%Y-%m-%d"),
            "season": season,
            "is_home": [p[1] for p in parsed],
            "wl": raw.get("WL", "").fillna("").astype(str),
            "min": raw["MIN"].apply(_parse_minutes).round(2),
            "pts": pd.to_numeric(raw["PTS"], errors="coerce").fillna(0.0),
            "reb": pd.to_numeric(raw["REB"], errors="coerce").fillna(0.0),
            "ast": pd.to_numeric(raw["AST"], errors="coerce").fillna(0.0),
            "fga": pd.to_numeric(raw.get("FGA", 0), errors="coerce").fillna(0.0),
            "fta": pd.to_numeric(raw.get("FTA", 0), errors="coerce").fillna(0.0),
            "oreb": pd.to_numeric(raw.get("OREB", 0), errors="coerce").fillna(0.0),
            "dreb": pd.to_numeric(raw.get("DREB", 0), errors="coerce").fillna(0.0),
            "tov": pd.to_numeric(raw.get("TOV", 0), errors="coerce").fillna(0.0),
            "fg3m": pd.to_numeric(raw.get("FG3M", 0), errors="coerce").fillna(0.0),
        }
    )
    return df[df["min"] > 0].reset_index(drop=True)


def fetch_season_game_logs(
    season: str,
    season_type: str = "Regular Season",
    retries: int = 3,
    timeout: int = 45,
) -> pd.DataFrame:
    """Hämtar en hel säsongs spelarloggar med ett API-anrop via nba_api."""
    from nba_api.stats.endpoints import leaguegamelog

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            endpoint = leaguegamelog.LeagueGameLog(
                season=season,
                season_type_all_star=season_type,
                player_or_team_abbreviation="P",
                timeout=timeout,
            )
            raw = endpoint.get_data_frames()[0]
            return normalize_league_game_log(raw, season=season)
        except Exception as exc:  # pragma: no cover - network dependent
            last_err = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(
        f"Kunde inte hämta NBA game logs för {season} efter {retries} försök: {last_err}"
    )


def sync_seasons(
    seasons: list[str] | None = None,
    db_path: Path | str = DB_PATH,
    include_previous: bool = True,
) -> dict[str, int]:
    if seasons is None:
        curr = current_nba_season()
        seasons = [previous_nba_season(curr), curr] if include_previous else [curr]
    counts: dict[str, int] = {}
    for season in seasons:
        df = fetch_season_game_logs(season)
        counts[season] = upsert_game_logs(df, db_path=db_path)
    return counts


def fetch_player_positions(
    season: str | None = None,
    retries: int = 3,
    timeout: int = 30,
) -> pd.DataFrame:
    """Hämtar spelarpositioner (G/F/C) för hela ligan via nba_api PlayerIndex."""
    from nba_api.stats.endpoints import playerindex

    target_season = season or current_nba_season()
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            raw = playerindex.PlayerIndex(season=target_season, timeout=timeout).get_data_frames()[0]
            now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            full_name = (
                raw["PLAYER_FIRST_NAME"].fillna("").astype(str).str.strip()
                + " "
                + raw["PLAYER_LAST_NAME"].fillna("").astype(str).str.strip()
            ).str.strip()
            pos_raw = raw["POSITION"].fillna("").astype(str).str.strip()
            return pd.DataFrame(
                {
                    "player_id": raw["PERSON_ID"].astype(int),
                    "player_name": full_name,
                    "team_abbr": raw["TEAM_ABBREVIATION"].fillna("").astype(str).str.strip(),
                    "position_raw": pos_raw,
                    "pos_group": pos_raw.apply(normalize_pos_group),
                    "updated_at": now,
                }
            )
        except Exception as exc:  # pragma: no cover - network dependent
            last_err = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Kunde inte hämta spelarpositioner för {target_season}: {last_err}")


def sync_positions(season: str | None = None, db_path: Path | str = DB_PATH) -> int:
    df = fetch_player_positions(season=season)
    return upsert_player_profiles(df, db_path=db_path)


def generate_demo_profiles() -> pd.DataFrame:
    """Skapar positionsprofiler för spelarna i demodata."""
    pos_data = [
        (2544, "LeBron James", "LAL", "F", "F"),
        (203076, "Anthony Davis", "LAL", "F-C", "F"),
        (1628369, "Jayson Tatum", "BOS", "F-G", "F"),
        (1627759, "Jaylen Brown", "BOS", "G-F", "G"),
        (203999, "Nikola Jokic", "DEN", "C", "C"),
        (1627750, "Jamal Murray", "DEN", "G", "G"),
        (203507, "Giannis Antetokounmpo", "MIL", "F", "F"),
        (203081, "Damian Lillard", "MIL", "G", "G"),
        (1626164, "Devin Booker", "PHX", "G", "G"),
        (201142, "Kevin Durant", "PHX", "F", "F"),
        (1629029, "Luka Doncic", "DAL", "F-G", "F"),
        (202681, "Kyrie Irving", "DAL", "G", "G"),
        (1628973, "Jalen Brunson", "NYK", "G", "G"),
        (1626157, "Karl-Anthony Towns", "NYK", "C-F", "C"),
        (1628983, "Shai Gilgeous-Alexander", "OKC", "G", "G"),
        (1631114, "Jalen Williams", "OKC", "G-F", "G"),
    ]
    return pd.DataFrame(
        pos_data,
        columns=["player_id", "player_name", "team_abbr", "position_raw", "pos_group"],
    ).assign(updated_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))


def generate_demo_game_logs(seed: int = 42, n_games_per_team: int = 45) -> pd.DataFrame:
    """Skapar realistisk syntetisk NBA-demodata för offline-testning och demo."""
    rng = np.random.default_rng(seed)
    season = current_nba_season()
    teams = [
        ("LAL", 1.03, 1.00, 1.02),
        ("BOS", 0.99, 0.94, 0.96),
        ("DEN", 0.98, 0.98, 1.01),
        ("MIL", 1.02, 1.01, 1.00),
        ("PHX", 1.00, 1.04, 1.03),
        ("DAL", 1.01, 1.02, 0.99),
        ("NYK", 0.95, 0.95, 0.95),
        ("OKC", 1.02, 0.92, 0.94),
    ]
    # (player_id, name, team, base_min, min_sd, ppm, rpm, apm)
    players = [
        (2544, "LeBron James", "LAL", 34.5, 3.2, 0.72, 0.22, 0.24),
        (203076, "Anthony Davis", "LAL", 35.0, 3.5, 0.74, 0.34, 0.10),
        (1628369, "Jayson Tatum", "BOS", 36.0, 3.0, 0.76, 0.24, 0.14),
        (1627759, "Jaylen Brown", "BOS", 34.0, 3.3, 0.68, 0.16, 0.11),
        (203999, "Nikola Jokic", "DEN", 35.5, 2.8, 0.78, 0.35, 0.27),
        (1627750, "Jamal Murray", "DEN", 33.0, 3.6, 0.64, 0.12, 0.19),
        (203507, "Giannis Antetokounmpo", "MIL", 34.5, 3.4, 0.88, 0.34, 0.18),
        (203081, "Damian Lillard", "MIL", 35.0, 3.0, 0.73, 0.12, 0.21),
        (1626164, "Devin Booker", "PHX", 35.5, 3.0, 0.75, 0.13, 0.19),
        (201142, "Kevin Durant", "PHX", 35.0, 3.2, 0.77, 0.19, 0.14),
        (1629029, "Luka Doncic", "DAL", 36.5, 3.1, 0.84, 0.24, 0.26),
        (202681, "Kyrie Irving", "DAL", 34.5, 3.4, 0.72, 0.14, 0.15),
        (1628973, "Jalen Brunson", "NYK", 35.0, 3.0, 0.78, 0.11, 0.21),
        (1626157, "Karl-Anthony Towns", "NYK", 33.5, 3.5, 0.68, 0.33, 0.09),
        (1628983, "Shai Gilgeous-Alexander", "OKC", 34.0, 3.0, 0.89, 0.16, 0.19),
        (1631114, "Jalen Williams", "OKC", 32.5, 3.5, 0.64, 0.16, 0.16),
    ]
    team_info = {t[0]: {"pace": t[1], "def_pts": t[2], "def_ra": t[3]} for t in teams}
    team_abbrs = [t[0] for t in teams]
    roster = {t: [p for p in players if p[2] == t] for t in team_abbrs}

    start = date.today() - timedelta(days=n_games_per_team * 2)
    rows: list[dict] = []
    game_num = 1
    for day_idx in range(n_games_per_team * 2):
        gdate = start + timedelta(days=day_idx)
        # Skip occasional rest days
        order = rng.permutation(team_abbrs)
        for i in range(0, len(order), 2):
            home, away = order[i], order[i + 1]
            gid = f"DEMO{game_num:06d}"
            game_num += 1
            pace_factor = 0.5 * (team_info[home]["pace"] + team_info[away]["pace"])
            game_tempo_shock = rng.normal(1.0, 0.05)

            for team, opp, is_home in ((home, away, 1), (away, home, 0)):
                home_bump = 1.02 if is_home else 0.98
                opp_def_pts = team_info[opp]["def_pts"]
                opp_def_ra = team_info[opp]["def_ra"]
                for pid, name, _, base_min, min_sd, ppm, rpm, apm in roster[team]:
                    minutes = float(np.clip(rng.normal(base_min, min_sd), 16.0, 44.0))
                    # Korrelerad produktionschock (fångar matchbild)
                    cov = np.array([[1.0, 0.25, 0.28], [0.25, 1.0, 0.20], [0.28, 0.20, 1.0]])
                    z = rng.multivariate_normal([0.0, 0.0, 0.0], cov)
                    lam_pts = max(1.0, minutes * ppm * pace_factor * game_tempo_shock * opp_def_pts * home_bump * np.exp(0.14 * z[0]))
                    lam_reb = max(0.5, minutes * rpm * pace_factor * game_tempo_shock * opp_def_ra * np.exp(0.18 * z[1]))
                    lam_ast = max(0.5, minutes * apm * pace_factor * game_tempo_shock * opp_def_ra * home_bump * np.exp(0.20 * z[2]))
                    pts = int(rng.poisson(lam_pts))
                    reb = int(rng.poisson(lam_reb))
                    ast = int(rng.poisson(lam_ast))
                    oreb = int(round(reb * 0.24))
                    fga = max(1, int(round(pts * 0.72)))
                    fta = max(0, int(round(pts * 0.24)))
                    tov = int(rng.poisson(max(0.5, ast * 0.35 + 1.0)))
                    fg3m = int(rng.poisson(max(0.2, pts * 0.09)))
                    rows.append(
                        {
                            "game_id": gid,
                            "player_id": pid,
                            "player_name": name,
                            "team_abbr": team,
                            "opp_abbr": opp,
                            "game_date": gdate.strftime("%Y-%m-%d"),
                            "season": season,
                            "is_home": is_home,
                            "wl": "W" if is_home else "L",
                            "min": round(minutes, 1),
                            "pts": float(pts),
                            "reb": float(reb),
                            "ast": float(ast),
                            "fga": float(fga),
                            "fta": float(fta),
                            "oreb": float(oreb),
                            "dreb": float(reb - oreb),
                            "tov": float(tov),
                            "fg3m": float(fg3m),
                        }
                    )
    return pd.DataFrame(rows)
