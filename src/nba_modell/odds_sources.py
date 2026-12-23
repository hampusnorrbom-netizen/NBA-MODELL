"""Oddskällor: CSV-import (Bet365, Betsson, Unibet, BetMGM) & The Odds API v4."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from .config import (
    DEFAULT_BOOKMAKERS,
    MARKET_TO_ODDS_API,
    ODDS_API_MARKET_MAP,
    SHARP_REFERENCE_BOOKS,
    normalize_bookmaker,
    normalize_market,
    normalize_player_name,
)

CSV_COLUMNS = [
    "game_date",
    "player_name",
    "opp_abbr",
    "is_home",
    "market",
    "line",
    "bookmaker",
    "over_odds",
    "under_odds",
    "minutes_override",
    "usage_bump",
]

# Mappning från The Odds API team names -> NBA team abbreviations
NBA_TEAM_NAME_TO_ABBR: dict[str, str] = {
    "Atlanta Hawks": "ATL",
    "Boston Celtics": "BOS",
    "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA",
    "Chicago Bulls": "CHI",
    "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL",
    "Denver Nuggets": "DEN",
    "Detroit Pistons": "DET",
    "Golden State Warriors": "GSW",
    "Houston Rockets": "HOU",
    "Indiana Pacers": "IND",
    "Los Angeles Clippers": "LAC",
    "LA Clippers": "LAC",
    "Los Angeles Lakers": "LAL",
    "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA",
    "Milwaukee Bucks": "MIL",
    "Minnesota Timberwolves": "MIN",
    "New Orleans Pelicans": "NOP",
    "New York Knicks": "NYK",
    "Oklahoma City Thunder": "OKC",
    "Orlando Magic": "ORL",
    "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHX",
    "Portland Trail Blazers": "POR",
    "Sacramento Kings": "SAC",
    "San Antonio Spurs": "SAS",
    "Toronto Raptors": "TOR",
    "Utah Jazz": "UTA",
    "Washington Wizards": "WAS",
}


def load_odds_csv(csv_path: Path | str) -> pd.DataFrame:
    """Läser CSV med prop-odds från Bet365, Betsson, Unibet, BetMGM (m.fl.)."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Hittade inte oddsfilen: {path}")

    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    required = {"player_name", "market", "line", "bookmaker"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Odds-CSV saknar kolumner: {sorted(missing)}")

    out = pd.DataFrame()
    out["game_date"] = df["game_date"].fillna("") if "game_date" in df.columns else ""
    out["player_name"] = df["player_name"].astype(str).str.strip()
    out["opp_abbr"] = df["opp_abbr"].fillna("").astype(str).str.strip().str.upper() if "opp_abbr" in df.columns else ""
    out["is_home"] = pd.to_numeric(df["is_home"], errors="coerce").fillna(1).astype(int) if "is_home" in df.columns else 1
    out["market"] = df["market"].astype(str).apply(normalize_market)
    out["line"] = pd.to_numeric(df["line"], errors="coerce")
    out["bookmaker"] = df["bookmaker"].astype(str).apply(normalize_bookmaker)
    out["over_odds"] = pd.to_numeric(df["over_odds"], errors="coerce") if "over_odds" in df.columns else pd.NA
    out["under_odds"] = pd.to_numeric(df["under_odds"], errors="coerce") if "under_odds" in df.columns else pd.NA
    out["minutes_override"] = (
        pd.to_numeric(df["minutes_override"], errors="coerce") if "minutes_override" in df.columns else pd.NA
    )
    out["usage_bump"] = (
        pd.to_numeric(df["usage_bump"], errors="coerce").fillna(1.0) if "usage_bump" in df.columns else 1.0
    )
    out = out[out["line"].notna()].reset_index(drop=True)
    return out


def odds_df_to_snapshots(odds_df: pd.DataFrame, source: str) -> list[dict]:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows: list[dict] = []
    for _, r in odds_df.iterrows():
        rows.append(
            {
                "captured_at": now,
                "game_date": str(r.get("game_date", "") or ""),
                "event_label": str(r.get("opp_abbr", "") or ""),
                "player_name": str(r["player_name"]),
                "market": str(r["market"]),
                "line": float(r["line"]),
                "bookmaker": str(r["bookmaker"]),
                "over_odds": float(r["over_odds"]) if pd.notna(r.get("over_odds")) else None,
                "under_odds": float(r["under_odds"]) if pd.notna(r.get("under_odds")) else None,
                "source": source,
            }
        )
    return rows


def fetch_the_odds_api_props(
    api_key: str | None = None,
    markets: tuple[str, ...] = tuple(MARKET_TO_ODDS_API.keys()),
    regions: str | None = None,
    bookmakers: tuple[str, ...] = DEFAULT_BOOKMAKERS + SHARP_REFERENCE_BOOKS,
    max_events: int = 12,
    timeout: int = 20,
) -> tuple[pd.DataFrame, dict]:
    """Hämtar NBA player props från The Odds API v4 (event-level endpoint).

    Obs: Player props täcks främst av US-bolag (t.ex. betmgm, draftkings, fanduel).
    Betsson/Unibet/Bet365 i Sverige saknas ofta på EU-props i The Odds API.
    """
    key = api_key or os.getenv("ODDS_API_KEY", "").strip()
    if not key:
        raise ValueError("ODDS_API_KEY saknas. Lägg till den i .env eller använd CSV-import.")

    base = "https://api.the-odds-api.com/v4/sports/basketball_nba"
    events_resp = requests.get(f"{base}/events", params={"apiKey": key}, timeout=timeout)
    events_resp.raise_for_status()
    events = events_resp.json()[:max_events]

    reg = regions or os.getenv("ODDS_API_REGIONS", "us,eu")
    api_markets = [MARKET_TO_ODDS_API.get(m, m) for m in markets]
    markets_param = ",".join(api_markets)
    books_param = ",".join(sorted({normalize_bookmaker(b) for b in bookmakers}))

    rows_by_key: dict[tuple, dict] = {}
    remaining_quota = events_resp.headers.get("x-requests-remaining")

    for ev in events:
        event_id = ev["id"]
        home_abbr = NBA_TEAM_NAME_TO_ABBR.get(ev.get("home_team", ""), "")
        away_abbr = NBA_TEAM_NAME_TO_ABBR.get(ev.get("away_team", ""), "")
        commence = str(ev.get("commence_time", ""))[:10]
        params = {
            "apiKey": key,
            "regions": reg,
            "markets": markets_param,
            "oddsFormat": "decimal",
            "bookmakers": books_param,
        }
        resp = requests.get(f"{base}/events/{event_id}/odds", params=params, timeout=timeout)
        if resp.status_code == 422:
            # Ingen prop-täckning för just denna marknad/region på matchen
            continue
        resp.raise_for_status()
        remaining_quota = resp.headers.get("x-requests-remaining", remaining_quota)
        payload = resp.json()

        for bm in payload.get("bookmakers", []):
            book_key = normalize_bookmaker(bm.get("key", ""))
            for mkt in bm.get("markets", []):
                mkey = ODDS_API_MARKET_MAP.get(mkt.get("key", ""))
                if not mkey:
                    continue
                for oc in mkt.get("outcomes", []):
                    player = str(oc.get("description", "")).strip()
                    point = oc.get("point")
                    side = str(oc.get("name", "")).strip().lower()
                    price = oc.get("price")
                    if not player or point is None or side not in ("over", "under") or price is None:
                        continue
                    k = (commence, player, mkey, float(point), book_key)
                    if k not in rows_by_key:
                        rows_by_key[k] = {
                            "game_date": commence,
                            "player_name": player,
                            "opp_abbr": away_abbr,  # Förfinas vid behov mot spelarens nuvarande lag
                            "home_team_abbr": home_abbr,
                            "away_team_abbr": away_abbr,
                            "is_home": 1,
                            "market": mkey,
                            "line": float(point),
                            "bookmaker": book_key,
                            "over_odds": None,
                            "under_odds": None,
                            "minutes_override": None,
                            "usage_bump": 1.0,
                        }
                    rows_by_key[k][f"{side}_odds"] = float(price)

    meta = {
        "events_queried": len(events),
        "rows_found": len(rows_by_key),
        "requests_remaining": remaining_quota,
    }
    return pd.DataFrame(list(rows_by_key.values())), meta


def resolve_matchup_from_logs(odds_df: pd.DataFrame, game_logs: pd.DataFrame) -> pd.DataFrame:
    """Sätter rätt opp_abbr och is_home för API-odds genom att matcha spelarens senaste lag."""
    if odds_df.empty or game_logs.empty:
        return odds_df
    if "home_team_abbr" not in odds_df.columns or "away_team_abbr" not in odds_df.columns:
        return odds_df

    latest_team = (
        game_logs.sort_values("game_date")
        .groupby(game_logs["player_name"].map(normalize_player_name))["team_abbr"]
        .last()
        .to_dict()
    )
    out = odds_df.copy()
    opps: list[str] = []
    homes: list[int] = []
    for _, row in out.iterrows():
        home_abbr = str(row.get("home_team_abbr", "") or "").upper()
        away_abbr = str(row.get("away_team_abbr", "") or "").upper()
        team = latest_team.get(normalize_player_name(str(row["player_name"])), "")
        if team and team == home_abbr:
            opps.append(away_abbr)
            homes.append(1)
        elif team and team == away_abbr:
            opps.append(home_abbr)
            homes.append(0)
        else:
            opps.append(str(row.get("opp_abbr", "") or away_abbr))
            homes.append(int(row.get("is_home", 1)))
    out["opp_abbr"] = opps
    out["is_home"] = homes
    return out


KAMBI_UNIBET_SE_BASE = "https://eu-offering-api.kambicdn.com/offering/v2018/ubse"

# Exakta svenska marknadsetiketter i Unibet SE:s publika Kambi offering JSON
KAMBI_PLAYER_PROP_MAP: dict[str, str] = {
    "poäng gjorda av spelaren - inklusive förlängning": "PTS",
    "returer av spelaren - inklusive förlängning": "REB",
    "assistanser från spelaren - inklusive förlängning": "AST",
    "poäng, returer och assistanser från spelaren - inklusive förlängning": "PRA",
    "poäng och returer gjorda av spelaren - inklusive förlängning": "PR",
    "poäng och assistanser gjorda av spelaren - inklusive förlängning": "PA",
    "returer och assistanser för spelaren - inklusive förlängning": "RA",
}

ODDS_API_IO_MARKET_MAP: dict[str, str] = {
    "Player Points": "PTS",
    "Player Rebounds": "REB",
    "Player Assists": "AST",
    "Player Points + Rebounds + Assists": "PRA",
    "Player Points + Rebounds": "PR",
    "Player Points + Assists": "PA",
    "Player Rebounds + Assists": "RA",
    "player_points": "PTS",
    "player_rebounds": "REB",
    "player_assists": "AST",
    "player_points_rebounds_assists": "PRA",
    "player_points_rebounds": "PR",
    "player_points_assists": "PA",
    "player_rebounds_assists": "RA",
}


def fetch_unibet_se_props(
    max_events: int = 16,
    timeout: int = 15,
) -> tuple[pd.DataFrame, dict]:
    """Hämtar LIVE NBA player props gratis från Unibet Sverige (Kambi public JSON).

    Returnerar alla 7 marknader: PTS, REB, AST, PRA, PR, PA, RA.
    Ingen inloggning, API-nyckel eller anti-bot-kringgående används.
    """
    list_url = f"{KAMBI_UNIBET_SE_BASE}/listView/basketball/nba.json"
    session = requests.Session()
    resp = session.get(
        list_url,
        params={"lang": "sv_SE", "market": "SE", "useCombined": "true"},
        timeout=timeout,
    )
    resp.raise_for_status()
    events_raw = resp.json().get("events", [])

    # Bara dagens/nattens omgång: matcher som startar inom 12 h efter nästa matchstart.
    def _start_dt(item: dict) -> datetime | None:
        ev = item.get("event", {})
        if str(ev.get("state", "NOT_STARTED")).upper() != "NOT_STARTED":
            return None
        try:
            return datetime.fromisoformat(str(ev.get("start", "")).replace("Z", "+00:00"))
        except ValueError:
            return None

    starts = [d for d in (_start_dt(i) for i in events_raw) if d is not None]
    if starts:
        cutoff = min(starts) + timedelta(hours=12)
        events_raw = [i for i in events_raw if (d := _start_dt(i)) is not None and d <= cutoff]
    events_raw = events_raw[:max_events]

    rows_by_key: dict[tuple, dict] = {}
    events_with_props = 0

    for item in events_raw:
        ev = item.get("event", {})
        event_id = ev.get("id")
        if not event_id:
            continue
        # Bara pre-match (hoppa över live/avslutade matcher så listan inte hoppar av live-odds!)
        if str(ev.get("state", "NOT_STARTED")).upper() != "NOT_STARTED":
            continue
        # Bara riktiga matcher (hoppa över långtidsspel/vinnarspel)
        home_name = str(ev.get("homeName", "")).strip()
        away_name = str(ev.get("awayName", "")).strip()
        if not home_name or not away_name:
            continue

        home_abbr = NBA_TEAM_NAME_TO_ABBR.get(home_name, "")
        away_abbr = NBA_TEAM_NAME_TO_ABBR.get(away_name, "")
        gdate = str(ev.get("start", ""))[:10]

        # Hämta Unibets egna match-total (O/U) och handicap (spread) för blowout-risk & implied team points!
        home_spread: float | None = None
        game_total: float | None = None
        for bo in item.get("betOffers", []):
            c_lbl = str(bo.get("criterion", {}).get("label", "")).strip().lower()
            if "handicap" in c_lbl and "inklusive förlängning" in c_lbl:
                for oc in bo.get("outcomes", []):
                    if str(oc.get("participant", "")).strip() == home_name or str(oc.get("label", "")).strip() == home_name:
                        if oc.get("line") is not None:
                            home_spread = float(oc["line"]) / 1000.0
                            break
            elif c_lbl == "antal poäng - inklusive förlängning":
                for oc in bo.get("outcomes", []):
                    if oc.get("line") is not None:
                        game_total = float(oc["line"]) / 1000.0
                        break

        ev_resp = session.get(
            f"{KAMBI_UNIBET_SE_BASE}/betoffer/event/{event_id}.json",
            params={"lang": "sv_SE", "market": "SE"},
            timeout=timeout,
        )
        if not ev_resp.ok:
            continue
        offers = ev_resp.json().get("betOffers", [])
        found_this_event = False

        for offer in offers:
            if offer.get("suspended"):
                continue
            label_raw = str(offer.get("criterion", {}).get("label", "")).strip().lower()
            market = KAMBI_PLAYER_PROP_MAP.get(label_raw)
            if not market:
                continue
            for oc in offer.get("outcomes", []):
                participant = str(oc.get("participant", "")).strip()
                side_raw = str(oc.get("label", "")).strip().lower()
                line_raw = oc.get("line")
                odds_raw = oc.get("odds")
                if not participant or line_raw is None or odds_raw is None:
                    continue
                if side_raw in ("över", "over"):
                    side = "over"
                elif side_raw == "under":
                    side = "under"
                else:
                    continue

                line = round(float(line_raw) / 1000.0, 1)
                odds = round(float(odds_raw) / 1000.0, 3)
                if odds <= 1.0:
                    continue
                found_this_event = True
                k = (gdate, participant, market, line, "unibet")
                if k not in rows_by_key:
                    rows_by_key[k] = {
                        "game_date": gdate,
                        "player_name": participant,
                        "opp_abbr": away_abbr,
                        "home_team_abbr": home_abbr,
                        "away_team_abbr": away_abbr,
                        "home_spread": home_spread,
                        "game_total": game_total,
                        "is_home": 1,
                        "market": market,
                        "line": line,
                        "bookmaker": "unibet",
                        "over_odds": None,
                        "under_odds": None,
                        "minutes_override": None,
                        "usage_bump": 1.0,
                    }
                rows_by_key[k][f"{side}_odds"] = odds

        if found_this_event:
            events_with_props += 1

    meta = {
        "source": "unibet_se_kambi",
        "events_queried": len(events_raw),
        "events_with_props": events_with_props,
        "rows_found": len(rows_by_key),
    }
    return pd.DataFrame(list(rows_by_key.values())), meta


def fetch_odds_api_io_props(
    api_key: str | None = None,
    bookmakers: tuple[str, ...] = ("Bet365", "Betsson", "BetMGM SE", "Unibet SE"),
    max_events: int = 12,
    timeout: int = 20,
) -> tuple[pd.DataFrame, dict]:
    """Hämtar NBA player props från Odds-API.io (kräver ODDS_API_IO_KEY i .env).

    Täcker ofta Bet365, BetMGM och Unibet (samt ev. Betsson beroende på abonnemang).
    """
    key = api_key or os.getenv("ODDS_API_IO_KEY", "").strip()
    if not key:
        raise ValueError("ODDS_API_IO_KEY saknas. Lägg till den i .env för Odds-API.io.")

    base = "https://api.odds-api.io/v3"
    ev_resp = requests.get(
        f"{base}/events",
        params={"apiKey": key, "sport": "basketball", "league": "nba"},
        timeout=timeout,
    )
    ev_resp.raise_for_status()
    events = ev_resp.json()[:max_events]

    rows_by_key: dict[tuple, dict] = {}
    bm_param = ",".join(bookmakers)

    for ev in events:
        eid = ev.get("id")
        if not eid:
            continue
        home_abbr = NBA_TEAM_NAME_TO_ABBR.get(str(ev.get("home", "")), "")
        away_abbr = NBA_TEAM_NAME_TO_ABBR.get(str(ev.get("away", "")), "")
        gdate = str(ev.get("date", ""))[:10]

        resp = requests.get(
            f"{base}/odds",
            params={"apiKey": key, "eventId": eid, "bookmakers": bm_param},
            timeout=timeout,
        )
        if not resp.ok:
            continue
        payload = resp.json()
        for book_name, markets_list in (payload.get("bookmakers") or {}).items():
            book_key = normalize_bookmaker(book_name)
            for mkt in markets_list or []:
                m_raw = str(mkt.get("name", "")).strip()
                mkey = ODDS_API_IO_MARKET_MAP.get(m_raw)
                if not mkey:
                    continue
                for oc in mkt.get("odds") or []:
                    player = str(oc.get("label") or oc.get("player") or "").strip()
                    hdp = oc.get("hdp")
                    if not player or hdp is None:
                        continue
                    line = float(hdp)
                    over_v = oc.get("over")
                    under_v = oc.get("under")
                    k = (gdate, player, mkey, line, book_key)
                    if k not in rows_by_key:
                        rows_by_key[k] = {
                            "game_date": gdate,
                            "player_name": player,
                            "opp_abbr": away_abbr,
                            "home_team_abbr": home_abbr,
                            "away_team_abbr": away_abbr,
                            "is_home": 1,
                            "market": mkey,
                            "line": line,
                            "bookmaker": book_key,
                            "over_odds": None,
                            "under_odds": None,
                            "minutes_override": None,
                            "usage_bump": 1.0,
                        }
                    if over_v is not None:
                        rows_by_key[k]["over_odds"] = float(over_v)
                    if under_v is not None:
                        rows_by_key[k]["under_odds"] = float(under_v)

    meta = {
        "source": "odds_api_io",
        "events_queried": len(events),
        "rows_found": len(rows_by_key),
    }
    return pd.DataFrame(list(rows_by_key.values())), meta


def write_sample_odds_csv(path: Path | str, game_date: str | None = None) -> Path:
    """Skriver en färdig exempelmall för CSV-import med Bet365, Betsson, Unibet & BetMGM."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gdate = game_date or datetime.now().strftime("%Y-%m-%d")
    sample = pd.DataFrame(
        [
            {"game_date": gdate, "player_name": "Nikola Jokic", "opp_abbr": "PHX", "is_home": 1, "market": "PRA", "line": 49.5, "bookmaker": "Bet365", "over_odds": 1.86, "under_odds": 1.86, "minutes_override": "", "usage_bump": 1.0},
            {"game_date": gdate, "player_name": "Nikola Jokic", "opp_abbr": "PHX", "is_home": 1, "market": "PRA", "line": 49.5, "bookmaker": "Betsson", "over_odds": 1.92, "under_odds": 1.82, "minutes_override": "", "usage_bump": 1.0},
            {"game_date": gdate, "player_name": "Nikola Jokic", "opp_abbr": "PHX", "is_home": 1, "market": "PRA", "line": 49.5, "bookmaker": "Unibet", "over_odds": 1.88, "under_odds": 1.88, "minutes_override": "", "usage_bump": 1.0},
            {"game_date": gdate, "player_name": "Nikola Jokic", "opp_abbr": "PHX", "is_home": 1, "market": "PRA", "line": 49.5, "bookmaker": "BetMGM", "over_odds": 1.95, "under_odds": 1.80, "minutes_override": "", "usage_bump": 1.0},
            {"game_date": gdate, "player_name": "Luka Doncic", "opp_abbr": "LAL", "is_home": 0, "market": "PTS", "line": 30.5, "bookmaker": "Bet365", "over_odds": 1.90, "under_odds": 1.85, "minutes_override": "", "usage_bump": 1.0},
            {"game_date": gdate, "player_name": "Luka Doncic", "opp_abbr": "LAL", "is_home": 0, "market": "PTS", "line": 30.5, "bookmaker": "Betsson", "over_odds": 1.95, "under_odds": 1.80, "minutes_override": "", "usage_bump": 1.0},
            {"game_date": gdate, "player_name": "Jayson Tatum", "opp_abbr": "NYK", "is_home": 1, "market": "REB", "line": 8.5, "bookmaker": "Unibet", "over_odds": 1.91, "under_odds": 1.83, "minutes_override": "", "usage_bump": 1.0},
            {"game_date": gdate, "player_name": "LeBron James", "opp_abbr": "DAL", "is_home": 1, "market": "AST", "line": 7.5, "bookmaker": "BetMGM", "over_odds": 1.96, "under_odds": 1.78, "minutes_override": "", "usage_bump": 1.0},
            {"game_date": gdate, "player_name": "Shai Gilgeous-Alexander", "opp_abbr": "MIL", "is_home": 1, "market": "PA", "line": 36.5, "bookmaker": "Betsson", "over_odds": 1.93, "under_odds": 1.82, "minutes_override": "", "usage_bump": 1.0},
            {"game_date": gdate, "player_name": "Giannis Antetokounmpo", "opp_abbr": "OKC", "is_home": 0, "market": "PR", "line": 42.5, "bookmaker": "Bet365", "over_odds": 1.90, "under_odds": 1.85, "minutes_override": "", "usage_bump": 1.0},
        ]
    )
    sample.to_csv(out_path, index=False)
    return out_path
