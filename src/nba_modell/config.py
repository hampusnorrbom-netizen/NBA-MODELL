"""Konfiguration för marknader, spelbolag, sökvägar och modellparametrar."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import unicodedata

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "nba_modell.db"
DEFAULT_ODDS_CSV = DATA_DIR / "odds_input.csv"

# Stödda spelmarknader: enskilda + kombinerade
BASE_MARKETS = ("PTS", "REB", "AST")
COMBO_MARKETS = ("PRA", "PR", "PA", "RA")
ALL_MARKETS = BASE_MARKETS + COMBO_MARKETS

MARKET_COMPONENTS: dict[str, tuple[str, ...]] = {
    "PTS": ("PTS",),
    "REB": ("REB",),
    "AST": ("AST",),
    "PRA": ("PTS", "REB", "AST"),
    "PR": ("PTS", "REB"),
    "PA": ("PTS", "AST"),
    "RA": ("REB", "AST"),
}

MARKET_LABELS_SV: dict[str, str] = {
    "PTS": "Poäng",
    "REB": "Returer",
    "AST": "Assists",
    "PRA": "Poäng + Returer + Assists",
    "PR": "Poäng + Returer",
    "PA": "Poäng + Assists",
    "RA": "Returer + Assists",
}

# Mappning till The Odds API v4 market keys (event-level player props endpoint)
ODDS_API_MARKET_MAP: dict[str, str] = {
    "player_points": "PTS",
    "player_rebounds": "REB",
    "player_assists": "AST",
    "player_points_rebounds_assists": "PRA",
    "player_points_rebounds": "PR",
    "player_points_assists": "PA",
    "player_rebounds_assists": "RA",
}
MARKET_TO_ODDS_API: dict[str, str] = {v: k for k, v in ODDS_API_MARKET_MAP.items()}

# Användarens valda spelbolag (kanoniska nycklar + visningsnamn)
SUPPORTED_BOOKMAKERS: dict[str, str] = {
    "bet365": "Bet365",
    "betsson": "Betsson",
    "unibet": "Unibet",
    "betmgm": "BetMGM",
}

BOOKMAKER_ALIASES: dict[str, str] = {
    "bet365": "bet365",
    "bet 365": "bet365",
    "betsson": "betsson",
    "bettson": "betsson",
    "unibet": "unibet",
    "unibet_eu": "unibet",
    "unibet_uk": "unibet",
    "unibet_se": "unibet",
    "unibet se": "unibet",
    "betmgm": "betmgm",
    "bet mgm": "betmgm",
    "betmgm.se": "betmgm",
    "betmgm se": "betmgm",
    "pinnacle": "pinnacle",
    "draftkings": "draftkings",
    "fanduel": "fanduel",
}

DEFAULT_BOOKMAKERS = ("bet365", "betsson", "unibet", "betmgm")
SHARP_REFERENCE_BOOKS = ("pinnacle",)

# Standardmodell-parametrar
DEFAULT_SIMULATIONS = 10_000
DEFAULT_BANKROLL = 10_000.0
DEFAULT_KELLY_FRACTION = 0.25
DEFAULT_MAX_STAKE_PCT = 0.03
DEFAULT_MIN_EV_PCT = 0.03


def current_nba_season(today: date | None = None) -> str:
    """Returnerar aktuell NBA-säsong i nba_api-format, t.ex. '2026-27'."""
    d = today or date.today()
    start_year = d.year if d.month >= 10 else d.year - 1
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def previous_nba_season(season: str) -> str:
    """Returnerar föregående NBA-säsong givet t.ex. '2026-27' -> '2025-26'."""
    start_year = int(season.split("-")[0]) - 1
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def normalize_player_name(raw: str) -> str:
    """Normaliserar spelarnamn utan diakritiska tecken (t.ex. 'Nikola Jokić' -> 'nikola jokic')."""
    text = unicodedata.normalize("NFKD", str(raw).strip().lower())
    ascii_text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return " ".join(ascii_text.split())


def normalize_bookmaker(raw: str) -> str:
    """Normaliserar spelbolagsnamn (inkl. vanliga stavningar som 'bettson')."""
    key = raw.strip().lower()
    return BOOKMAKER_ALIASES.get(key, key)


def normalize_market(raw: str) -> str:
    """Normaliserar marknadsnamn till PTS/REB/AST/PRA/PR/PA/RA."""
    key = raw.strip().lower()
    if key in ODDS_API_MARKET_MAP:
        return ODDS_API_MARKET_MAP[key]
    aliases = {
        "pts": "PTS",
        "points": "PTS",
        "poäng": "PTS",
        "poang": "PTS",
        "reb": "REB",
        "rebounds": "REB",
        "returer": "REB",
        "ast": "AST",
        "assists": "AST",
        "assist": "AST",
        "pra": "PRA",
        "pts+reb+ast": "PRA",
        "pr": "PR",
        "pts+reb": "PR",
        "pa": "PA",
        "pts+ast": "PA",
        "ra": "RA",
        "reb+ast": "RA",
    }
    if key in aliases:
        return aliases[key]
    upper = raw.strip().upper()
    if upper in ALL_MARKETS:
        return upper
    raise ValueError(f"Okänd marknad: {raw!r}. Tillåtna: {', '.join(ALL_MARKETS)}")
